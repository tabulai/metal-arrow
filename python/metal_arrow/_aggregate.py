"""Grouped reductions over stable, fixed-width native sort permutations."""
import ctypes as c
from collections.abc import Mapping
from contextlib import ExitStack

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from . import _ffi as f, _residency, primitives
from ._context import NativeError, execution_route, get_context
from ._pandas_segment import project_pandas
from ._fused_group import fused_reductions
from ._segment_native import retain_values, segment_statistics, single_reductions, two_key_statistics
from .relational import _category_codes, _index, _table


def _group_keys(by):
    keys = [by] if isinstance(by, str) else list(by) if isinstance(by, (list, tuple)) else []
    if not keys or not all(isinstance(k, str) for k in keys) or len(set(keys)) != len(keys):
        raise ValueError("by must contain one or more distinct column names")
    return keys


def _spec(by, aggregates):
    keys = _group_keys(by)
    if not isinstance(aggregates, Mapping) or not aggregates:
        raise ValueError("aggregates must map output names to (column, operation) pairs")
    specs = {}
    for name, pair in aggregates.items():
        if (not isinstance(name, str) or name in keys or not isinstance(pair, (tuple, list)) or len(pair) != 2
                or not isinstance(pair[0], str) or pair[1] not in ("sum", "mean", "size", "median", "std")):
            raise ValueError("each aggregate needs a distinct output name and a (column, sum/mean/size/median/std) pair")
        specs[name] = tuple(pair)
    return keys, specs


def _one(column):
    return column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()


def _snapshot(context, column, capture=None):
    handle, _ = _residency.acquire(context, column)
    try:
        if capture is not None and column.num_chunks == 1 and not column.null_count:
            capture(handle)
        return context.export_chunked(handle, column.type)
    finally:
        context.release("chunked", handle)


def _physical_key(context, column, capture=None):
    if column.type == pa.int32():
        return _one(_snapshot(context, column, capture)), None
    dictionary = pa.types.is_dictionary(column.type)
    if dictionary:
        label_type = column.type.value_type
    else:
        label_type = column.type
    if not (pa.types.is_string(label_type) or pa.types.is_large_string(label_type)
            or (dictionary and pa.types.is_null(label_type))):
        raise TypeError("group keys must be int32, strings, or string dictionaries")
    # The grouping kernel consumes integer codes. Importing the complete
    # dictionary tree would validate and copy every code through the generic
    # dictionary importer before copying that same key's physical leaf.
    encoded = column if dictionary else pc.dictionary_encode(_snapshot(context, column))
    detached = []
    for chunk in encoded.chunks:
        # Validate the detached labels that will actually be returned. Their
        # source buffers can change during the much larger row-code snapshot.
        chunk.dictionary.validate(full=True)
        labels = pa.concat_arrays([chunk.dictionary])
        labels.validate(full=True)
        detached.append(pa.DictionaryArray.from_arrays(chunk.indices, labels,
                                                       ordered=encoded.type.ordered, safe=False))
    codes, labels = _category_codes(pa.chunked_array(detached, type=encoded.type))
    physical = _one(_snapshot(context, codes, capture))
    limits = pc.min_max(physical).as_py()
    low, high = limits["min"], limits["max"]
    if low is not None and (low < 0 or high >= len(labels)):
        raise NativeError(f.EINVAL, "categorical code outside declared domain")
    return physical, labels


def _group_source(table, keys, measures):
    projected = project_pandas(table, keys, measures)
    source = projected if projected is not None else _table(table)
    if len(source) >= 1 << 32:
        raise NativeError(f.ENOTSUP, "grouped reductions support fewer than 2**32 rows")
    selected = {name: source.column(_index(source, name)) for name in dict.fromkeys(keys + measures)}
    for name in measures:
        if selected[name].type not in (pa.int32(), pa.float64()):
            raise TypeError("measures must be int32 or float64")
    return source, selected


def _group_snapshots(context, selected, keys, measures, retain, lifetime):
    buffers = {}

    def capture(name):
        if name in retain and hasattr(context.lib, "ma_column_get_values_buffer"):
            def save(chunked):
                buffers[name] = retain_values(context, chunked, lifetime)
            return save
        return None

    key_data = [_physical_key(context, selected[name], capture(name)) for name in keys]
    key_lookup = dict(zip(keys, key_data))
    snapshots = {name: pa.chunked_array([key_lookup[name][0]]) if name in key_lookup
                 else _snapshot(context, selected[name], capture(name)) for name in measures}
    return key_data, snapshots, buffers


def _numpy_data(array):
    dtype = np.dtype(array.type.to_pandas_dtype())
    if not len(array):
        return np.empty(0, dtype=dtype)
    return np.frombuffer(array.buffers()[1], dtype=dtype, count=len(array), offset=dtype.itemsize * array.offset)


def _packed_words(keys, keep):
    # Pack normalized keys into as few words as their observed ranges need.
    # Unsigned subtraction handles signed int32 domains spanning both extremes.
    parts, current, width = [], [], 0
    for key in keys:
        values = _numpy_data(key)
        if keep is not None:
            values = values[keep]
        low, high = int(values.min()), int(values.max())
        bits = max(1, (high - low).bit_length())
        if width + bits > 64:
            parts.append((current, width))
            current, width = [], 0
        current.append((values, low, bits))
        width += bits
    parts.append((current, width))
    words = []
    for parts_of_word, width in parts:
        dtype = np.uint32 if width <= 32 else np.uint64
        packed = None
        for values, low, bits in parts_of_word:
            if packed is None:
                packed = values.astype(dtype, copy=True)
                if low:
                    np.subtract(packed, dtype(low % (1 << (packed.itemsize * 8))), out=packed)
            else:
                np.left_shift(packed, bits, out=packed)
                if low:
                    shifted = values.astype(np.uint32)
                    np.subtract(shifted, np.uint32(low % (1 << 32)), out=shifted)
                    np.bitwise_or(packed, shifted, out=packed)
                else:
                    # The range starts at zero. An unsigned view lets NumPy
                    # widen inside the ufunc instead of allocating N words.
                    np.bitwise_or(packed, values.view(f"u{values.itemsize}"), out=packed)
        words.append((packed, width))
    return words


def _native_view(call, handle, dtype):
    """Borrow a read-only result buffer within the owning primitive call."""
    address, size = c.c_void_p(), c.c_uint64()
    call.check(call.lib.ma_buffer_data(handle, c.byref(address), c.byref(size)))
    return np.frombuffer(pa.foreign_buffer(address.value, size.value), dtype=dtype)


def _primary_partition(words, context, execution):
    primary, bits = words[0]
    with primitives._Call(context, execution) as call:
        out = f.SortPairsResult()
        call.check(call.lib.ma_cpu_sort_pairs(call.handle, c.byref(call.view(primary)), None, bits, call.mode, c.byref(out)))
        call.keep(out.keys, out.values)
        sorted_keys = _native_view(call, out.keys, primary.dtype)
        positions = _native_view(call, out.values, np.uint64)
        equal = sorted_keys[:-1] == sorted_keys[1:]
        if len(words) > 1 and equal.any():
            # A sparse collection of two-row prefix collisions needs only
            # exact comparisons of the remaining words. More complicated
            # collisions trigger a stable sort of the complete tuple.
            if np.count_nonzero(equal) > max(32, len(primary) // 64) or np.any(equal[:-1] & equal[1:]):
                return None, equal
            ties = np.flatnonzero(equal)
            for suffix, _ in words[1:]:
                equal[ties] &= suffix[positions[ties]] == suffix[positions[ties + 1]]
        if not equal.any():
            return None, None
        return positions.astype(np.uint32), equal


def _group_order(keys, keep, rows, context, execution):
    """Return a stable sort permutation and group offsets, or None for all singletons."""
    if rows == 0:
        return None, None
    words = _packed_words(keys, keep)
    order, equal = _primary_partition(words, context, execution)
    if equal is None:
        return None, None
    if order is None:
        # Stable least-significant-word first sorting keeps source order
        # within equal tuples. Every word participates in group equality.
        for word, bits in reversed(words):
            key = word if order is None else word[order]
            perm = primitives.sort_positions(key, key_bits=bits, position_width=4, context=context, execution=execution)
            order = perm if order is None else order[perm]
        equal.fill(True)
        for word, _ in words:
            sorted_word = word[order]
            equal &= sorted_word[:-1] == sorted_word[1:]
        if not equal.any():
            return None, None
    offsets = np.empty(rows - np.count_nonzero(equal) + 1, dtype=np.uint64)
    offsets[0], offsets[-1] = 0, rows
    offsets[1:-1] = np.flatnonzero(~equal) + 1
    return order if keep is None else keep[order], offsets


def _take(array, positions):
    return array if positions is None else pc.take(array, pa.array(positions))


def _observed_groups(physical, context, execution):
    valid = None
    for column in physical:
        if column.null_count:
            mask = column.is_valid().to_numpy(zero_copy_only=False)
            valid = mask if valid is None else valid & mask
    keep = None if valid is None else np.flatnonzero(valid).astype(np.uint32)
    rows = len(physical[0]) if keep is None else len(keep)
    order, offsets = _group_order(physical, keep, rows, context, execution)
    if order is None:
        return keep, None, None, None
    first = order[offsets[:-1]]
    restore = np.argsort(first, kind="stable")
    return first[restore], order, offsets, restore


def _result_key(source_type, physical, labels, representatives):
    selected = _take(physical, representatives)
    if labels is None:
        return selected
    if pa.types.is_dictionary(source_type):
        # _physical_key checked all non-null codes on the detached input.
        return pa.DictionaryArray.from_arrays(selected, labels, ordered=source_type.ordered, safe=False)
    return pc.take(labels, selected)


def _result_keys(source, keys, key_data, representatives):
    arrays = [_result_key(source.schema.field(name).type, col, labels, representatives)
              for name, (col, labels) in zip(keys, key_data)]
    fields = [source.schema.field(name).with_type(array.type).with_nullable(False)
              for name, array in zip(keys, arrays)]
    return arrays, fields


def _singleton_result(array, representatives, op):
    if op == "std":
        return pa.nulls(len(array) if representatives is None else len(representatives), type=pa.float64())
    values = _take(array, representatives)
    if values.type == pa.float64():
        missing = pc.is_nan(values)
        if pc.any(missing).as_py():
            values = pc.if_else(missing, pa.scalar(None, type=pa.float64()), values)
    if op == "sum":
        if values.null_count:
            values = pc.fill_null(values, 0)
        return values if values.type == pa.float64() else values.cast(pa.int64())
    return values.cast(pa.float64())


def _reduce(array, order, offsets, restore, counts, context, execution):
    values = _numpy_data(array)[order]
    valid = array.is_valid().to_numpy(zero_copy_only=False)[order] if array.null_count else None
    if array.type == pa.float64():
        nan = np.isnan(values)
        if nan.any():
            valid = ~nan if valid is None else valid & ~nan
    totals, _ = primitives.segment_reduce(offsets, values, valid=valid, context=context,
                                          execution="cpu" if array.type == pa.float64() else execution)
    if valid is not None:
        counts = np.add.reduceat(valid, offsets[:-1].astype(np.intp), dtype=np.int64)[restore]
    return totals[restore], counts


def group_aggregate(table, by, aggregates, *, execution=None, output="arrow"):
    """Aggregate observed key tuples in first-appearance order.

    Supply a key name or list of names and a mapping from output names to
    (column, operation) pairs. Operations are sum, mean, size, median and std.
    Keys may be signed int32, strings or string dictionaries. Measures are
    int32 or float64. Rows with a missing key are dropped. Reductions skip
    nulls and NaNs independently. Size counts all rows in the group.
    An all-missing sum is zero and an all-missing mean is null.
    Median is exact, averaging the middle pair for even counts. Std is the
    sample standard deviation (ddof=1), null for fewer than two observations.
    All-missing medians are null. Median, std and mean return float64.
    Integer sums widen to int64. Both routes support fewer than 2**32 rows.
    For dense nonnegative int32 keys, Metal can fuse
    the counts and two int32 sums when a float64 sum or mean is also needed.
    Float64 sums use the original positional reduction tree on the CPU.
    The CPU gathers each group's observations once for median and std.
    Choose output="pandas" for a
    DataFrame or keep the default Arrow Table.
    """
    if output not in ("arrow", "pandas"):
        raise ValueError("output must be 'arrow' or 'pandas'")
    keys, specs = _spec(by, aggregates)
    stats = {}
    for name, op in specs.values():
        if op in ("median", "std"):
            stats.setdefault(name, set()).add(op)
    paired_stats = len(keys) == 2 and len(stats) == 1 and all(op in ("median", "std") for _, op in specs.values())
    measures = list(dict.fromkeys(name for name, _ in specs.values()))
    source, selected = _group_source(table, keys, measures)
    context = get_context()
    execution_route(context, execution)
    if stats and not hasattr(context.lib, "ma_cpu_segment_median_stddev"):
        raise NativeError(f.ENOTSUP, "grouped median and std require a native library with segment statistics")
    with context.lock, ExitStack() as lifetime:
        retain = selected if len(keys) == 1 or paired_stats else stats
        key_data, snapshots, buffers = _group_snapshots(context, selected, keys, measures, retain, lifetime)
        physical = [column for column, _ in key_data]
        direct = None
        if len(keys) == 1 and not stats:
            args = (context, execution, physical[0], keys[0], snapshots, specs, buffers)
            direct = fused_reductions(*args)
            if direct is None:
                direct = single_reductions(*args)
        elif paired_stats:
            name, requested = next(iter(stats.items()))
            direct = two_key_statistics(context, execution, keys, physical, name, snapshots[name],
                                        requested, specs, buffers)
        if direct is not None:
            representatives, aggregates = direct
            groups, fields = _result_keys(source, keys, key_data, representatives)
            fields.extend(pa.field(out, array.type, nullable=op in ("mean", "median", "std"))
                          for (out, (_, op)), array in zip(specs.items(), aggregates))
            return _finish(source, fields, [*groups, *aggregates], output)
        representatives, order, offsets, restore = _observed_groups(physical, context, execution)
        if order is None:
            rows = len(source) if representatives is None else len(representatives)
            counts = np.ones(rows, dtype=np.int64) if any(op == "size" for _, op in specs.values()) else None
        else:
            counts = np.diff(offsets).astype(np.int64)[restore]
        arrays, fields = _result_keys(source, keys, key_data, representatives)
        statistics = {}
        if stats and order is not None:
            with primitives._Call(context, "cpu") as groups:
                bounds, positions = groups.view(offsets), groups.view(order)
                for name, requested in stats.items():
                    with primitives._Call(context, "cpu") as measure:
                        statistics[name] = segment_statistics(measure, _one(snapshots[name]), buffers.get(name),
                                                              bounds, positions, restore, requested)
        reduced = {}
        for out, (name, op) in specs.items():
            if op == "size":
                result = pa.array(counts)
            elif order is None:
                result = _singleton_result(_one(snapshots[name]), representatives, op)
            elif op in ("median", "std"):
                result = statistics[name][op]
            else:
                if name not in reduced:
                    reduced[name] = _reduce(_one(snapshots[name]), order, offsets, restore, counts, context, execution)
                sums, n = reduced[name]
                if op == "sum":
                    result = pa.array(sums)
                else:
                    means = np.zeros(len(n), dtype=np.float64)
                    np.divide(sums, n, out=means, where=n != 0)
                    result = pa.array(means, mask=n == 0)
            arrays.append(result)
            fields.append(pa.field(out, result.type, nullable=op in ("mean", "median", "std")))
    return _finish(source, fields, arrays, output)


def _finish(source, fields, arrays, output):
    if output == "pandas":
        import pandas as pd
        columns = {}
        for field, array in zip(fields, arrays):
            if pa.types.is_dictionary(array.type):
                labels = array.dictionary
                index = (pd.Index(pd.array(labels, dtype=pd.Index([""]).dtype)) if len(labels)
                         else pd.Index([], dtype=object))
                # Group codes are validated against the detached dictionary
                # before selection. Keep labels encoded at output cardinality.
                columns[field.name] = pd.Categorical.from_codes(
                    array.indices.to_numpy(), categories=index, ordered=array.type.ordered, validate=False)
            else:
                columns[field.name] = array.to_pandas()
        # Native views are read-only. The returned frame owns writable columns.
        return pd.DataFrame(columns, copy=True)
    metadata = dict(source.schema.metadata or {})
    metadata.pop(b"pandas", None)
    return pa.Table.from_arrays(arrays, schema=pa.schema(fields, metadata=metadata or None))
