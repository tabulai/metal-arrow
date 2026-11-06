"""Explicit filter, unique-key left join and grouped sum over Arrow tables."""

import ctypes as c
from contextlib import ExitStack
from numbers import Integral

import pyarrow as pa

from . import _ffi as f, _residency
from ._context import NativeError, execution_route, get_context

__all__ = ["filter_where", "left_join_unique", "group_sum"]

_COMPARISONS = {"==": 0, "!=": 1, "<": 2, "<=": 3, ">": 4, ">=": 5}


def _table(source):
    if isinstance(source, pa.Table):
        return source
    if not hasattr(source, "__arrow_c_stream__"):
        raise TypeError("expected a pyarrow.Table or an Arrow table stream producer")
    with pa.RecordBatchReader.from_stream(source) as reader:
        return reader.read_all()


def _index(table, name):
    if not isinstance(name, str):
        raise TypeError("column names must be strings")
    matches = table.schema.get_all_field_indices(name)
    if not matches:
        raise KeyError(name)
    if len(matches) > 1:
        raise ValueError(f"ambiguous column name {name!r}")
    return matches[0]


def _int64_column(table, name):
    column = table.column(_index(table, name))
    if column.type != pa.int64():
        raise TypeError(f"column {name!r} must have int64 type, got {column.type}")
    return column


def _native(context, name):
    operation = getattr(context.lib, name, None)
    if operation is None:
        raise NativeError(f.ENOTSUP, f"the loaded native library does not provide {name}")
    return operation


def _acquire(context, resources, column, *, execution=None):
    handle, _ = _residency.acquire(context, column, execution=execution)
    resources.callback(context.release, "chunked", handle)
    return handle


def _predicate(dtype, op, value):
    if not pa.types.is_integer(dtype):
        raise TypeError(f"predicate column must have integer type, got {dtype}")
    if not isinstance(op, str) or op not in _COMPARISONS:
        raise ValueError("op must be one of ==, !=, <, <=, >, >=")
    if isinstance(value, pa.Scalar) and pa.types.is_integer(value.type):
        value = value.as_py()
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("value must be a non-null integer scalar")
    scalar = int(value)
    if pa.types.is_signed_integer(dtype):
        minimum = -(1 << (dtype.bit_width - 1))
        maximum = (1 << (dtype.bit_width - 1)) - 1
    else:
        minimum, maximum = 0, (1 << dtype.bit_width) - 1
    if not minimum <= scalar <= maximum:
        raise OverflowError(f"value {scalar} is outside the range of {dtype}")
    return f.PredicateOptions(c.sizeof(f.PredicateOptions), f.ARROW_ABI_VERSION, _COMPARISONS[op], 0,
                              c.c_uint64(scalar).value)


def filter_where(table, column, op, value, *, execution=None):
    """Return rows passing an integer scalar comparison in input order.

    Null predicate values drop their rows. Supported operators are ==, !=, <,
    <=, > and >=. All payload columns must support the selected native route.
    The result retains the input schema and metadata.
    """
    table = _table(table)
    index = _index(table, column)
    predicate = _predicate(table.schema.field(index).type, op, value)
    context = get_context()
    route = execution_route(context, execution)
    native = _native(context, "ma_table_filter_where")
    with context.lock, ExitStack() as resources:
        columns = [_acquire(context, resources, data) for data in table.columns]
        source = context.table_create(columns, table.num_rows)
        resources.callback(context.release, "table", source)
        output = c.c_void_p()
        context.check(native(context.handle, source, index, c.byref(predicate), route, c.byref(output)))
        resources.callback(context.release, "table", output.value)

        arrays = []
        for i, field in enumerate(table.schema):
            selected = c.c_void_p()
            context.check(context.lib.ma_table_get_column(output, i, c.byref(selected)))
            try:
                arrays.append(_residency.export(context, selected.value, field.type))
            finally:
                context.release("chunked", selected.value)
        return pa.Table.from_arrays(arrays, schema=table.schema)


def _try_left_gather(context, native, probe_handle, build_handle, payload):
    # The established path checks uniqueness before importing the payload.
    # Retry in that order if acquiring the payload early fails, or if it
    # leaves too little room for the fused operation's working set.
    with ExitStack() as resources:
        try:
            values = _acquire(context, resources, payload)
        except NativeError:
            return None
        out = c.c_void_p()
        try:
            context.check(native(context.handle, probe_handle, build_handle, values, f.GPU, c.byref(out)))
            resources.callback(context.release, "column", out.value)
            return context.export_column(out.value)
        except NativeError as error:
            if error.status != f.EOOM:
                raise
            return None


def left_join_unique(left, right, on, *, execution=None):
    """Left-join two equally named int64 keys while preserving left row order.

    Right keys must be unique, including null (which matches a left null).
    Duplicate right keys raise NativeError with ENOTSUP. Left columns retain
    their buffers. Right payloads are gathered with nulls for unmatched keys.
    Overlapping payload names are rejected.
    """
    left, right = _table(left), _table(right)
    probe, build = _int64_column(left, on), _int64_column(right, on)
    right_fields = [field for field in right.schema if field.name != on]
    names = left.column_names + [field.name for field in right_fields]
    if len(set(names)) != len(names):
        raise ValueError("left and right payload columns must have unique, non-overlapping names")

    context = get_context()
    route = execution_route(context, execution)
    lookup = _native(context, "ma_chunked_left_lookup_i64")
    with context.lock, ExitStack() as resources:
        probe_handle = _acquire(context, resources, probe)
        build_handle = _acquire(context, resources, build)
        if route == f.GPU and len(right_fields) == 1 and right_fields[0].type == pa.int64():
            native = getattr(context.lib, "ma_chunked_left_gather_i64", None)
            if native is not None:
                field = right_fields[0]
                data = _try_left_gather(context, native, probe_handle, build_handle, right.column(field.name))
                if data is not None:
                    return left.append_column(field.with_nullable(True), data)
        positions = c.c_void_p()
        context.check(lookup(context.handle, probe_handle, build_handle, route, c.byref(positions)))
        indices = context.wrap_column(positions.value)  # consumes the lookup's column
        resources.callback(context.release, "chunked", indices)

        result = left
        for field in right_fields:
            with ExitStack() as payload:
                values = _acquire(context, payload, right.column(field.name))
                gathered = context.chunked_take(values, indices, route)
                payload.callback(context.release, "chunked", gathered)
                data = _residency.export(context, gathered, field.type)
            result = result.append_column(field.with_nullable(True), data)
        return result


def group_sum(table, by, value, *, overflow="checked", execution=None):
    """Sum one int64 value by an int64 key, keeping first-observed group order.

    Null keys are dropped. Null values are skipped and an all-null group sums
    to zero. Checked overflow raises NativeError. 'wrap' returns the signed
    int64 two's-complement result. The key and sum keep their input names.
    """
    table = _table(table)
    keys, values = _int64_column(table, by), _int64_column(table, value)
    if by == value:
        raise ValueError("group key and value must have different names")
    if overflow not in ("checked", "wrap"):
        raise ValueError("overflow must be 'checked' or 'wrap'")
    context = get_context()
    route = execution_route(context, execution)
    native = _native(context, "ma_chunked_group_sum_i64")
    mode = f.OVERFLOW_CHECKED if overflow == "checked" else f.OVERFLOW_WRAP
    options = f.GroupSumOptions(c.sizeof(f.GroupSumOptions), f.ARROW_ABI_VERSION, mode, 0)
    with context.lock, ExitStack() as resources:
        key_handle = _acquire(context, resources, keys)
        value_handle = _acquire(context, resources, values)
        distinct, sums = c.c_void_p(), c.c_void_p()
        context.check(native(context.handle, key_handle, value_handle, c.byref(options), route,
                             c.byref(distinct), c.byref(sums)))
        resources.callback(context.release, "column", distinct.value)
        resources.callback(context.release, "column", sums.value)
        fields = [table.schema.field(name).with_nullable(False) for name in (by, value)]
        arrays = [context.export_column(distinct.value), context.export_column(sums.value)]
        return pa.Table.from_arrays(arrays, schema=pa.schema(fields))
