"""Keep the shared sort order, gathers and segment reductions in native storage."""
import ctypes as c

import numpy as np
import pyarrow as pa

from . import _ffi as f, primitives
from ._context import execution_route


def retain_values(context, chunked, lifetime):
    """Keep the native values storage alive for subsequent primitive calls."""
    column, buffer = c.c_void_p(), c.c_void_p()
    context.check(context.lib.ma_chunked_get_chunk(chunked, 0, c.byref(column)))
    try:
        status = context.lib.ma_column_get_values_buffer(column, c.byref(buffer))
        if status == f.ENOTSUP:
            return None
        context.check(status)
        lifetime.callback(context.lib.ma_buffer_release, buffer.value)
        return buffer.value
    finally:
        context.release("column", column.value)


def _view(handle, length, width):
    return f.FixedWidthView(c.sizeof(f.FixedWidthView), f.RUNTIME_ABI_VERSION,
                            handle, None, 0, 0, length, width, 0)


def _out(call, op, *args):
    handle = c.c_void_p()
    call.check(op(call.handle, *args, call.mode, c.byref(handle)))
    call.keep(handle.value)
    return handle.value


def _gather(call, values, order):
    return _out(call, call.lib.ma_cpu_gather, c.byref(values), c.byref(order))


def measure_view(call, column, buffer):
    """Use the retained snapshot directly, or copy the logical slice and validity."""
    width = column.type.bit_width // 8
    if buffer:
        return _view(buffer, len(column), width)
    dtype = np.dtype(column.type.to_pandas_dtype())
    values = np.frombuffer(column.buffers()[1], dtype, count=len(column), offset=column.offset * width)
    valid = column.is_valid().to_numpy(zero_copy_only=False) if column.null_count else None
    return call.view(values, valid)


def segment_statistics(call, column, buffer, bounds, positions, restore, requested):
    """Compute both statistics over the same groups and detached measure."""
    view = measure_view(call, column, buffer)
    results = {op: f.FixedWidthResult() for op in requested}
    outputs = [c.byref(results[op]) if op in results else None for op in ("median", "std")]
    order = c.byref(positions) if positions is not None else None
    call.check(call.lib.ma_cpu_segment_median_stddev(call.handle, c.byref(bounds), order, c.byref(view),
                                                     f.CPU, *outputs))
    for result in results.values():
        call.keep(result.values, result.validity)
    arrays = {}
    for op, result in results.items():
        values = call.read(result.values, np.float64)[restore]
        valid = call.read_validity(result.validity, result.length)
        arrays[op] = pa.array(values, mask=None if valid is None else ~valid[restore])
    return arrays


def two_key_statistics(context, execution, keys, physical, measure, column, requested, specs, buffers):
    """Keep dense key pairs and their measure together through the Metal radix passes."""
    native = getattr(context.lib, "ma_group_layout_codes2", None)
    if native is None or not context.metal or execution_route(context, execution) != f.GPU:
        return None
    rows = len(column)
    if rows < 8192 or any(k.type != pa.int32() for k in physical):
        return None
    if not all(buffers.get(name) for name in (*keys, measure)):
        return None

    # A full scan is only needed if the kernel rejects the prefix estimate.
    # Viewing signed keys as unsigned also sends negatives to the general path.
    codes = [k.to_numpy().view(np.uint32) for k in physical]
    bounds = [int(k[:1024].max()) + 1 for k in codes]
    limit = min(1 << 20, rows)
    if bounds[0] * bounds[1] > limit:
        return None
    views = [_view(buffers[k], rows, 4) for k in keys]
    views.append(_view(buffers[measure], rows, column.type.bit_width // 8))
    values, offsets, first = c.c_void_p(), c.c_void_p(), c.c_void_p()
    with primitives._Call(context, execution) as call:
        def layout(cards):
            return native(call.handle, *(c.byref(v) for v in views), *cards, call.mode,
                          c.byref(values), c.byref(offsets), c.byref(first))

        status = layout(bounds)
        if status == f.EINVAL:
            exact = [int(k.max()) + 1 for k in codes]
            if exact[0] * exact[1] > limit:
                return None
            if exact != bounds:
                status = layout(exact)
        if status == f.ENOTSUP:
            return None
        call.check(status)
        call.keep(values.value, offsets.value, first.value)
        representatives = call.read(first, np.uint32)
        restore = np.argsort(representatives, kind="stable")
        segments = _view(offsets.value, len(representatives) + 1, 8)
        results = segment_statistics(call, column, values.value, segments, None, restore, requested)
        return representatives[restore], [results[op] for _, op in specs.values()]


def single_reductions(context, execution, key, key_name, snapshots, specs, buffers):
    """Return first representatives and aggregate arrays for a non-null fixed-width key."""
    n = len(key)
    if not n or key.null_count or any(col.null_count or col.num_chunks != 1 for col in snapshots.values()):
        return None
    values = {name: col.chunk(0).to_numpy() for name, col in snapshots.items()}
    for array in values.values():
        if array.dtype == np.float64 and np.isnan(array).any():
            return None
    # Four-byte radix keys group signed numbers correctly in either unsigned
    # or signed key order. The final result is always in first-observed order.
    keys = key.to_numpy().astype(np.int32, copy=False).view(np.uint32)
    bits = max(1, int(keys.max()).bit_length())
    with primitives._Call(context, execution) as call:
        sorted_keys = f.SortPairsResult()
        key_buf = buffers.get(key_name) if key.type.bit_width == 32 else None
        key_view = _view(key_buf, n, 4) if key_buf else call.view(keys)
        call.check(call.lib.ma_cpu_sort_pairs(call.handle, c.byref(key_view), None, bits, call.mode,
                                             c.byref(sorted_keys)))
        call.keep(sorted_keys.keys, sorted_keys.values)
        key_view = _view(sorted_keys.keys, n, 4)
        order = _view(sorted_keys.values, n, 8)
        bounds = _out(call, call.lib.ma_cpu_segment_boundaries, c.byref(key_view))
        offsets = call.read(bounds, np.uint64)
        ngroups = len(offsets) - 1
        group_starts = _view(bounds, ngroups, 8)
        first_handle = _gather(call, order, group_starts)
        first = call.read(first_handle, np.uint64)
        restore = np.argsort(first, kind="stable")
        counts = np.diff(offsets).astype(np.int64)[restore]
        boundaries = _view(bounds, ngroups + 1, 8)
        reduced = {}
        arrays = []
        for name, op in specs.values():
            if op == "size":
                arrays.append(pa.array(counts))
                continue
            if name not in reduced:
                array = values[name]
                # Release this measure's input and sorted buffer before the
                # next measure. Bounds and sort positions remain resident.
                with primitives._Call(context, execution) as stage:
                    buf = buffers.get(name)
                    original = _view(buf, n, array.dtype.itemsize) if buf else stage.view(array)
                    sorted_measure = _gather(stage, original, order)
                    ordered = _view(sorted_measure, n, array.dtype.itemsize)
                    floating = array.dtype == np.float64
                    kind = f.VALUE_FLOAT64 if floating else f.VALUE_INT32
                    opts = f.SegmentReduceOptions(c.sizeof(f.SegmentReduceOptions), f.RUNTIME_ABI_VERSION,
                                                  f.SEGMENT_SUM, kind, 0)
                    result = f.FixedWidthResult()
                    stage.check(stage.lib.ma_cpu_segment_reduce(stage.handle, c.byref(boundaries), c.byref(ordered),
                                c.byref(opts), f.CPU if floating else stage.mode, c.byref(result)))
                    stage.keep(result.values, result.validity)
                    reduced[name] = stage.read(result.values, np.float64 if floating else np.int64)[restore]
            totals = reduced[name]
            arrays.append(pa.array(totals / counts if op == "mean" else totals))
        return first[restore], arrays
