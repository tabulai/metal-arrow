"""Fused dense-key grouping over the same native snapshots as the segmented path."""
import ctypes as c

import numpy as np
import pyarrow as pa

from . import _ffi as f
from ._context import execution_route
from ._segment_native import _view

# Native records are indexed by integer key. Zero count marks an absent key.
_SLOT = np.dtype([("first", "=u4"), ("count", "=u4"), ("a", "=i8"), ("b", "=i8"), ("x", "=f8")])


def fused_reductions(context, execution, key, key_name, snapshots, specs, buffers):
    lib = context.lib
    native = getattr(lib, "ma_group_reduce_i32x2_f64", None)
    if native is None or not context.metal or execution_route(context, execution) != f.GPU:
        return None
    if not len(key) or key.type != pa.int32() or not buffers.get(key_name):
        return None
    summed = list(dict.fromkeys(name for name, op in specs.values() if op != "size"))
    if len(summed) != 3 or not all(buffers.get(name) for name in summed):
        return None
    integers = [name for name in summed if snapshots[name].type == pa.int32()]
    floats = [name for name in summed if snapshots[name].type == pa.float64()]
    if len(integers) != 2 or len(floats) != 1:
        return None
    # The kernel validates every key before it publishes a result. A small
    # prefix usually predicts the domain and saves a full CPU memory pass.
    # If a later value exceeds the guess, retry using the exact snapshot bound.
    keys = key.to_numpy().view(np.uint32)
    sample_max = int(keys[:1024].max())
    limit = min(1 << 20, max(256, len(keys)))
    if sample_max >= limit:
        return None
    cardinality = min(1 << sample_max.bit_length(), limit)
    ordered = [*integers, *floats]
    rows = len(key)
    views = [_view(buffers[name], rows, width)
             for name, width in zip([key_name, *ordered], (4, 4, 4, 8))]
    handle = c.c_void_p()

    def run(bound):
        return native(context.handle, *(c.byref(v) for v in views), bound, f.GPU, c.byref(handle))

    status = run(cardinality)
    if status == f.EINVAL:
        exact = int(keys.max()) + 1
        if exact > limit:
            return None
        if exact > cardinality:
            cardinality = exact
            status = run(cardinality)
    if status == f.ENOTSUP:
        return None
    context.check(status)
    try:
        address, size = c.c_void_p(), c.c_uint64()
        context.check(lib.ma_buffer_data(handle, c.byref(address), c.byref(size)))
        if size.value != cardinality * _SLOT.itemsize:
            raise RuntimeError("Unexpected size of grouped reduction output")
        slots = np.frombuffer(pa.foreign_buffer(address.value, size.value), dtype=_SLOT)
        # Each representative is unique. Sort its position alone and recover
        # the corresponding group code from the captured keys. This avoids an
        # indirect sort and a row-by-row copy of structured records.
        representatives = slots["first"][slots["count"] != 0]
        representatives.sort()
        codes = keys[representatives]
        totals = {name: slots[field][codes] for name, field in zip(ordered, ("a", "b", "x"))}
        need_counts = any(op != "sum" for _, op in specs.values())
        counts = slots["count"][codes].astype(np.int64) if need_counts else None
    finally:
        lib.ma_buffer_release(handle)
    arrays = []
    for name, op in specs.values():
        if op == "size":
            values = counts
        else:
            total = totals[name]
            values = total / counts if op == "mean" else total
        arrays.append(pa.array(values))
    return representatives, arrays
