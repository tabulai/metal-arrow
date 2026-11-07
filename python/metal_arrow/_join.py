"""Unique-right joins with native key matching and eager payload gathering."""
import ctypes as c
from contextlib import ExitStack
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from . import _ffi as f
from ._context import NativeError, execution_route, get_context
from .relational import _acquire, _category_codes, _table

_RANGE = "int32 build key outside declared dense domain"


def _source(value):
    pd = sys.modules.get("pandas")
    if pd is not None and isinstance(value, pd.DataFrame):
        if value.columns.nlevels != 1:
            raise ValueError("join columns must have one level")
        return value, list(value.columns)
    table = _table(value)
    return table, table.column_names


def _column(source, name):
    if isinstance(source, pa.Table):
        return source[name]
    array = pa.array(source[name])
    return array if isinstance(array, pa.ChunkedArray) else pa.chunked_array([array])


def _string_type(dtype):
    value = dtype.value_type if pa.types.is_dictionary(dtype) else dtype
    return pa.types.is_string(value) or pa.types.is_large_string(value)


def _encoded(column):
    encoded = column if pa.types.is_dictionary(column.type) else pc.dictionary_encode(column)
    encoded.validate(full=True)
    if encoded.type.index_type not in (pa.int8(), pa.int16(), pa.int32()):
        encoded = encoded.cast(pa.dictionary(pa.int32(), encoded.type.value_type, encoded.type.ordered))
    codes, labels = _category_codes(encoded)
    # Category indexes can alias their producer. Match against detached labels.
    labels = pa.concat_arrays([labels]).cast(pa.large_string())
    return codes.cast(pa.int32()), labels


def _keys(left, right):
    integers = (pa.int32(), pa.int64())
    if left.type in integers and right.type in integers:
        dtype = pa.int32() if left.type == right.type == pa.int32() else pa.int64()
        return left.cast(dtype), right.cast(dtype)
    if not (_string_type(left.type) and _string_type(right.type)):
        raise TypeError("join keys must both be int32/int64, or strings/string categoricals")
    build, labels = _encoded(right)
    if len(labels) >= 1 << 31:
        raise NativeError(f.ENOTSUP, "join dictionary exceeds the int32 code domain")
    absent = len(labels)
    if pa.types.is_dictionary(left.type):
        codes, left_labels = _encoded(left)
        mapping = pc.fill_null(pc.index_in(left_labels, value_set=labels), absent)
        probe = pc.take(mapping, codes)
    else:
        probe = pc.index_in(left.cast(pa.large_string()), value_set=labels)
        probe = pc.fill_null(probe, absent)
        if left.null_count:
            probe = pc.if_else(pc.is_null(left), pa.scalar(None, pa.int32()), probe)
    return probe, build


def _lookup(context, probe, build, route):
    narrow = getattr(context.lib, "ma_chunked_left_lookup_i32", None)
    use_narrow = narrow is not None and probe.type == build.type == pa.int32()
    if not use_narrow:
        probe, build = probe.cast(pa.int64()), build.cast(pa.int64())
    with ExitStack() as resources:
        left = _acquire(context, resources, probe)
        right = _acquire(context, resources, build)
        out = c.c_void_p()
        if use_narrow:
            cardinality = min(2 * len(build) + 1, 1 << 31)
            status = narrow(context.handle, left, right, cardinality, route, c.byref(out))
            if status == f.ENOTSUP:
                try:
                    context.check(status)
                except NativeError as error:
                    if not str(error).endswith(": " + _RANGE):
                        raise
                # Retry from the imported snapshots, including their nulls.
                probe = context.export_chunked(left, pa.int32()).cast(pa.int64())
                build = context.export_chunked(right, pa.int32()).cast(pa.int64())
                left = _acquire(context, resources, probe)
                right = _acquire(context, resources, build)
                use_narrow = False
            else:
                context.check(status)
        if not use_narrow:
            context.check(context.lib.ma_chunked_left_lookup_i64(context.handle, left, right,
                                                                 route, c.byref(out)))
        resources.callback(context.release, "column", out.value)
        return context.export_column(out.value)


def _names(left, right, on, suffixes):
    if any(not isinstance(name, str) for name in (*left, *right)):
        raise TypeError("join columns must have string names")
    if len(set(left)) != len(left) or len(set(right)) != len(right):
        raise ValueError("join columns must have unique names")
    if not isinstance(on, str):
        raise TypeError("on must be a single column name")
    if on not in left or on not in right:
        raise KeyError(on)
    if (not isinstance(suffixes, (list, tuple)) or len(suffixes) != 2
            or any(s is not None and not isinstance(s, str) for s in suffixes)):
        raise ValueError("suffixes must be two strings or None")
    payloads = [name for name in right if name != on]
    overlap = set(left) & set(payloads)
    lhs = [name + (suffixes[0] or "") if name in overlap else name for name in left]
    rhs = [name + (suffixes[1] or "") if name in overlap else name for name in payloads]
    if len(set(lhs + rhs)) != len(lhs + rhs):
        raise ValueError("suffixes produce duplicate output column names")
    return payloads, lhs, rhs


def _pandas_join(left, right, payloads, names, left_rows, right_rows, missing):
    import pandas as pd

    selected = left.copy(deep=False) if left_rows is None else left.take(left_rows)
    selected = selected.reset_index(drop=True)
    selected.columns = names[:len(left.columns)]
    gathered = {out: right[name].array.take(right_rows, allow_fill=missing)
                for name, out in zip(payloads, names[len(left.columns):])}
    values = pd.DataFrame(gathered, index=pd.RangeIndex(len(right_rows)), copy=False)
    return pd.concat([selected, values], axis=1)


def _arrow_join(left, right, payloads, names, left_rows, positions):
    if not isinstance(left, pa.Table):
        left = pa.Table.from_pandas(left, preserve_index=False)
    if not isinstance(right, pa.Table):
        right = pa.Table.from_pandas(right, preserve_index=False)
    selected = left if left_rows is None else left.take(pa.array(left_rows))
    gathered = right.select(payloads).take(positions)
    fields = [field.with_name(name) for field, name in zip(left.schema, names[:len(left.columns)])]
    fields += [right.schema.field(source).with_name(name).with_nullable(True)
               for source, name in zip(payloads, names[len(left.columns):])]
    metadata = dict(left.schema.metadata or {})
    metadata.pop(b"pandas", None)
    return pa.Table.from_arrays([*selected.columns, *gathered.columns],
                                schema=pa.schema(fields, metadata=metadata or None))


def join_unique(left, right, on, *, how="inner", suffixes=("_x", "_y"),
                execution=None, output="arrow"):
    """Join on one integer or string key with unique right keys.

    Accept pandas frames, Arrow tables or Arrow table streams. Choose inner
    or left joining. Null keys match null keys. Repeated right keys, including
    repeated nulls, raise NativeError with ENOTSUP. The result follows left
    row order, with overlapping payload names suffixed and the key kept once.
    Key and payload categories retain their source dictionaries, including
    when the two sides use different categories. Integer keys may mix int32
    and int64. Floating and composite keys are outside this API's domain.

    Each call imports fresh key snapshots. Metal or CPU computes matching
    row positions, and pandas or Arrow gathers all payloads on the CPU.
    output="pandas" returns a DataFrame with a fresh RangeIndex. A left join
    can share its left payload storage, as ordinary pandas/Arrow operations do.
    """
    if how not in ("inner", "left"):
        raise ValueError("how must be 'inner' or 'left'")
    if output not in ("arrow", "pandas"):
        raise ValueError("output must be 'arrow' or 'pandas'")
    left, left_names = _source(left)
    right, right_names = _source(right)
    payloads, lhs, rhs = _names(left_names, right_names, on, suffixes)
    if len(left) >= 1 << 32 or len(right) >= 1 << 32:
        raise NativeError(f.ENOTSUP, "joins support fewer than 2**32 rows per side")
    context = get_context()
    route = execution_route(context, execution)
    with context.lock:
        probe, build = _keys(_column(left, on), _column(right, on))
        positions = _lookup(context, probe, build, route)
    rows = np.empty(0, dtype=np.int64)
    if len(positions):
        rows = np.frombuffer(positions.buffers()[1], dtype=np.int64, count=len(positions),
                             offset=positions.offset * 8)
    left_rows = np.flatnonzero(rows >= 0) if how == "inner" and positions.null_count else None
    if left_rows is not None:
        positions = positions.take(pa.array(left_rows))
        rows = rows[left_rows]
    names = lhs + rhs
    if output == "pandas" and not isinstance(left, pa.Table) and not isinstance(right, pa.Table):
        return _pandas_join(left, right, payloads, names, left_rows, rows, positions.null_count != 0)
    result = _arrow_join(left, right, payloads, names, left_rows, positions)
    return result.to_pandas() if output == "pandas" else result
