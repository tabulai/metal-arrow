"""Polars zero-copy bridges, relational operators, IO source, and namespace plugin via Metal Arrow.

``take``, ``filter`` and ``filter_where`` select rows of numeric Series
and DataFrames. ``filter_count`` returns the number of rows kept by a Boolean
mask for any eager Series or DataFrame. ``count_where`` counts matches directly
from an integer column. Use ``prepare_count_where`` to reuse a key snapshot.

``cum_sum`` and ``rank`` return the running sums and the ranks of an integer
Series. They compute straight from the Series' buffers (ADR 0022), as do
``count_where``, ``filter_where`` and a ``project`` of
``if_else(column <cmp> integer, column, column)`` with ``execution="cpu"`` or
``"auto"`` on single-chunk columns without nulls.

Phase 6 adds zero-copy Arrow PyCapsule bridges (``from_polars``, ``to_polars``),
relational table operators (``project``, ``with_columns``, ``filter_expr``,
``count_expr``, ``group_aggregate``, ``join``, ``sort_by``, ``top_k``), the
Polars lazy IO source ``scan_metal`` with column and slice pushdown, and the
``df.ma`` / ``s.ma`` / ``lf.ma`` custom Polars namespaces.
"""

from collections.abc import Mapping, Sequence
from contextlib import ExitStack, nullcontext
import ctypes as c
import inspect
import json
from numbers import Integral, Real
import os
import threading
import warnings
from weakref import finalize

import polars as pl
import pyarrow as pa

import metal_arrow as ma
from . import _ffi, _host, relational
from ._context import get_context
from ._polars_engine import MetalEngine

__all__ = [
    "MetalEngine",
    "PreparedCountWhere",
    "count_expr",
    "count_where",
    "cum_sum",
    "filter",
    "filter_count",
    "filter_expr",
    "filter_where",
    "from_polars",
    "fused_star_agg",
    "group_aggregate",
    "join",
    "prepare_count_where",
    "project",
    "rank",
    "register_plugin",
    "scan_metal",
    "sort_by",
    "take",
    "to_polars",
    "top_k",
    "with_columns",
]

_INTEGER_BITS = {pl.Int8: 8, pl.Int16: 16, pl.Int32: 32, pl.Int64: 64,
                 pl.UInt8: 8, pl.UInt16: 16, pl.UInt32: 32, pl.UInt64: 64}
_INTEGERS = frozenset(_INTEGER_BITS)
_NUMERIC = _INTEGERS | frozenset((pl.Float32, pl.Float64))
_EXECUTIONS = (None, "cpu", "gpu", "auto")
_COMPARISONS = {"==": 0, "!=": 1, "<": 2, "<=": 3, ">": 4, ">=": 5}  # ma_compare_op
_POLARS_CMP_OPS = {
    "Eq": ("==", "=="),
    "NotEq": ("!=", "!="),
    "Lt": ("<", ">"),
    "LtEq": ("<=", ">="),
    "Gt": (">", "<"),
    "GtEq": (">=", "<="),
}
_MISSING = object()


def _borrow(context):
    """Borrow a live native context without serializing concurrent callers."""
    borrow = getattr(context, "borrow", None)
    return borrow() if borrow is not None else nullcontext(context.handle)


def _check_execution(execution):
    if execution not in _EXECUTIONS:
        raise ValueError("execution must be None, 'cpu', 'gpu' or 'auto'")


def _check_input(values, execution):
    _check_execution(execution)
    if not isinstance(values, (pl.Series, pl.DataFrame)):
        raise TypeError("values must be a Polars Series or DataFrame")


def _check_dataframe(df, execution):
    _check_execution(execution)
    if not isinstance(df, pl.DataFrame):
        raise TypeError("df must be a Polars DataFrame")


def _values(values, execution):
    _check_input(values, execution)
    columns = [values] if isinstance(values, pl.Series) else values.get_columns()
    for column in columns:
        if column.dtype not in _NUMERIC:
            raise TypeError(f"unsupported dtype {column.dtype} for column {column.name!r}; "
                            "expected an 8-64 bit integer or a 32/64 bit float")
    return columns


def _series(arg, name, allowed, empty_dtype):
    series = arg if isinstance(arg, pl.Series) else pl.Series(name, arg)
    # Polars infers Null for empty/all-null sequences. They have an unambiguous
    # meaning in this API; preserve explicitly typed non-null inputs instead.
    if series.dtype == pl.Null:
        series = series.cast(empty_dtype)
    if series.dtype not in allowed:
        raise TypeError(f"{name} must have {'integer' if name == 'indices' else 'Boolean'} dtype")
    return series


def _indices(indices, length):
    indices = _series(indices, "indices", _INTEGERS, pl.Int64)
    low, high = indices.min(), indices.max()  # nulls are ignored
    if low is not None and (low < -length or high >= length):
        raise pl.exceptions.OutOfBoundsError("gather indices are out of bounds")
    if low is not None and low < 0:
        # Arrow take rejects negatives, whereas Polars counts them from the end.
        # Bounds have already been checked, so widening and addition are safe.
        signed = indices.cast(pl.Int64)
        indices = pl.select(pl.when(signed < 0).then(signed + length)
                            .otherwise(signed).alias(indices.name)).to_series()
    return indices


def _mask(mask, length):
    mask = _series(mask, "mask", frozenset((pl.Boolean,)), pl.Boolean)
    if len(mask) not in (1, length):
        raise pl.exceptions.ShapeError(f"filter's length: {len(mask)} differs from that of the series: {length}")
    return mask


def _convert(column, selection, op, execution):
    # The PyCapsule path preserves chunks. Always snapshot: Polars may wrap a
    # mutable NumPy buffer, so the residency cache cannot assume it is immutable.
    context = get_context()
    arrow_values = pa.chunked_array(column)
    with _borrow(context):
        values, _ = context.import_chunked(arrow_values)
        try:
            selector, _ = context.import_chunked(selection)
            try:
                if op == "take":
                    out = context.chunked_take(values, selector, ma._execution(context, execution))
                else:
                    out = context.chunked_filter(values, selector, ma._execution(context, execution), _ffi.DROP)
            finally:
                context.release("chunked", selector)
        finally:
            context.release("chunked", values)
        try:
            result = context.export_chunked(out, arrow_values.type)
        finally:
            context.release("chunked", out)
    return pl.from_arrow(result, rechunk=False).rename(column.name)


def _table_select(columns, selection, op, execution):
    """Snapshot each column once and apply a shared selector or predicate."""
    context = get_context()
    arrow_columns = [pa.chunked_array(column) for column in columns]
    results = []
    if op == "filter_where" and not hasattr(context.lib, "ma_table_filter_where"):
        raise ma.NativeError(_ffi.ENOTSUP, "filter_where requires a library built with integer predicate support")
    with _borrow(context):
        handles, table, selector, output = [], None, None, None
        try:
            for column in arrow_columns:
                handle, _ = context.import_chunked(column)
                handles.append(handle)
            table = context.table_create(handles, len(columns[0]))
            result_handle = c.c_void_p()
            route = ma._execution(context, execution)
            if op == "filter_where":
                column, options = selection
                status = context.lib.ma_table_filter_where(context.handle, table, column, c.byref(options),
                                                           route, c.byref(result_handle))
            else:
                selector, _ = context.import_chunked(selection)
                if op == "take":
                    status = context.lib.ma_table_take(context.handle, table, selector, route, c.byref(result_handle))
                else:
                    status = context.lib.ma_table_filter(context.handle, table, selector, _ffi.DROP, route,
                                                        c.byref(result_handle))
            context.check(status)
            output = result_handle.value
            for index, arrow_column in enumerate(arrow_columns):
                chunked = c.c_void_p()
                context.check(context.lib.ma_table_get_column(output, index, c.byref(chunked)))
                try:
                    results.append(context.export_chunked(chunked.value, arrow_column.type))
                finally:
                    context.release("chunked", chunked.value)
        finally:
            context.release("table", output)
            context.release("chunked", selector)
            context.release("table", table)
            for handle in handles:
                context.release("chunked", handle)
    return [pl.from_arrow(result, rechunk=False).rename(column.name)
            for column, result in zip(columns, results)]


def _select(values, columns, selection, op, execution):
    if isinstance(values, pl.Series):
        return _convert(columns[0], selection, op, execution)
    return pl.DataFrame(_table_select(columns, selection, op, execution))


def take(values, indices, *, execution=None):
    """Gather rows by integer position, with Polars negative/null semantics.

    Values must be a numeric Polars Series or DataFrame; indices must be an
    integer Series or a sequence of integers/None. Out-of-range indices raise
    ``polars.exceptions.OutOfBoundsError``. ``execution=None`` uses Metal when
    available, else CPU; explicit ``gpu`` fails if it cannot run on Metal.
    """
    columns = _values(values, execution)
    indices = _indices(indices, len(values))
    if not columns:
        return values[indices]  # Polars owns the zero-column shape semantics.
    arrow_indices = pa.chunked_array(indices)
    return _select(values, columns, arrow_indices, "take", execution)


def filter(values, mask, *, execution=None):
    """Keep rows where a Boolean Series/sequence is true; nulls are dropped.

    A length-one mask broadcasts as in Polars and is handled by Polars when
    its length differs from the input. Other masks must match the row count.
    """
    columns = _values(values, execution)
    mask = _mask(mask, len(values))
    if len(mask) == 1 and len(values) != 1:
        return values.filter(mask)
    if not columns:
        return values.filter(mask)
    arrow_mask = pa.chunked_array(mask)
    return _select(values, columns, arrow_mask, "filter", execution)


def filter_count(values, mask, *, execution=None):
    """Return the number of rows kept by an eager Boolean Series or sequence.

    True keeps a row and false or null drops it. A length-one mask broadcasts
    across the input. Only the row count of ``values`` and the mask are read,
    so any Series or DataFrame payload dtype is supported.
    """
    _check_input(values, execution)
    length = len(values)
    mask = _mask(mask, length)
    count = _count_chunked(mask, "filter_count", execution)
    return count * length if len(mask) == 1 else count


def _count_function(context, operation):
    native = getattr(context.lib, f"ma_chunked_{operation}", None)
    if native is None:
        support = operation.replace("_", " ")
        raise ma.NativeError(_ffi.ENOTSUP, f"{operation} requires a library built with {support} support")
    return native


def _native_count(context, native, handle, route, *options):
    count = c.c_uint64()
    context.check(native(context.handle, handle, *options, route, c.byref(count)))
    return count.value


def _count_chunked(column, operation, execution, *options):
    context = get_context()
    native = _count_function(context, operation)
    arrow_column = pa.chunked_array(column)
    with _borrow(context):
        handle, _ = context.import_chunked(arrow_column)
        try:
            return _native_count(context, native, handle, ma._execution(context, execution), *options)
        finally:
            context.release("chunked", handle)


def _predicate_key(values, column):
    is_series = isinstance(values, pl.Series)
    if is_series and column is None:
        column = values.name
    if not isinstance(column, str):
        raise TypeError("column must be a column name (or None for a Series)")
    if is_series:
        if column != values.name:
            raise pl.exceptions.ColumnNotFoundError(column)
        key = values
    else:
        key = values.get_column(column)
    dtype = key.dtype
    if dtype not in _INTEGERS:
        raise TypeError(f"predicate column {column!r} must have an integer dtype, got {dtype}")
    return key


def _integer_scalar(dtype, value):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("value must be an integer scalar")
    scalar = int(value)
    bits = _INTEGER_BITS[dtype]
    if dtype.is_signed_integer():
        minimum, maximum = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    else:
        minimum, maximum = 0, (1 << bits) - 1
    if not minimum <= scalar <= maximum:
        raise OverflowError(f"value {scalar} is outside the range of {dtype}")
    return scalar


def _predicate_options(dtype, op, value):
    if not isinstance(op, str) or op not in _COMPARISONS:
        raise ValueError("op must be one of ==, !=, <, <=, >, >=")
    scalar = _integer_scalar(dtype, value)
    return _ffi.PredicateOptions(c.sizeof(_ffi.PredicateOptions), _ffi.ARROW_ABI_VERSION, _COMPARISONS[op], 0,
                                 c.c_uint64(scalar).value)


def _host_route(execution):
    """Whether a call may use a fused host route (ADR 0022): CPU and AUTO, on a library that has them."""
    return execution in ("cpu", "auto") and _host.available(get_context())


def _single_chunk(column):
    """The only Arrow chunk of a Series, or None when it has several or none."""
    chunked = pa.chunked_array(column)
    return chunked.chunk(0) if chunked.num_chunks == 1 else None


def _host_count_where(key, options):
    """The count straight from the key's buffers, or None when a chunk is not eligible."""
    context = get_context()
    total, count = 0, c.c_uint64()
    with _borrow(context) as context_handle:
        for chunk in pa.chunked_array(key).chunks:
            view = _host.view(chunk)
            if view is None:
                return None
            context.check(context.lib.ma_host_count_where(context_handle, c.byref(view), c.byref(options),
                                                          _ffi.CPU, c.byref(count)))
            total += count.value
    return total


def _host_filter_where(columns, index, options):
    """The filtered columns straight from their buffers, or None when a column is not eligible."""
    arrays = [_single_chunk(column) for column in columns]
    if any(array is None for array in arrays):
        return None
    key = _host.view(arrays[index])
    views = [_host.view(array, validity=False) for array in arrays]
    if key is not None and views[index] is None:
        # Rows with a null key are dropped, so the key needs no validity as a payload.
        views[index] = _ffi.HostView.from_buffer_copy(key)
        views[index].validity, views[index].validity_bit_offset = None, 0
    if key is None or any(view is None for view in views):
        return None
    context = get_context()
    outputs, rows = (c.c_void_p * len(views))(), c.c_uint64()
    with _borrow(context) as context_handle:
        context.check(context.lib.ma_host_filter_where(context_handle, c.byref(key),
                                                       (_ffi.HostView * len(views))(*views), len(views),
                                                       c.byref(options), _ffi.CPU, outputs, c.byref(rows)))
    handles, results = list(outputs), []
    try:
        for position, (column, array) in enumerate(zip(columns, arrays)):
            handle, handles[position] = handles[position], None  # to_arrow owns it from here
            result = _host.to_arrow(context, handle, array.type, rows.value)
            results.append(pl.from_arrow(result).rename(column.name))
    finally:
        for handle in handles:
            if handle:
                context.lib.ma_buffer_release(handle)
    return results


_FLIPPED = {"==": "==", "!=": "!=", "<": ">", "<=": ">=", ">": "<", ">=": "<="}


def _column_name(node):
    if isinstance(node, tuple) and len(node) == 2 and node[0] == "col" and isinstance(node[1], str):
        return node[1]
    return None


def _integer_literal(node):
    if isinstance(node, tuple) and len(node) == 2 and node[0] == "lit":
        node = node[1]
    return node if isinstance(node, Integral) and not isinstance(node, bool) else None


def _host_select_plan(expr_map):
    """(output, key, op, value, then, else) per expression when each is
    ``if_else(column <cmp> integer, column, column)``; None otherwise."""
    plan = []
    for name, expr in expr_map.items():
        ast = expr._ast if isinstance(expr, relational.Expr) else expr
        if not (isinstance(ast, tuple) and len(ast) == 4 and ast[0] == "if_else"):
            return None
        condition = ast[1]
        if not (isinstance(condition, tuple) and len(condition) == 3 and condition[0] in _COMPARISONS):
            return None
        op, left, right = condition
        key, value = _column_name(left), _integer_literal(right)
        if key is None or value is None:
            key, value, op = _column_name(right), _integer_literal(left), _FLIPPED[op]
        chosen, other = _column_name(ast[2]), _column_name(ast[3])
        if None in (key, value, chosen, other):
            return None
        plan.append((name, key, op, value, chosen, other))
    return plan


def _host_project(df, plan):
    """Evaluate a select plan straight from the frame's buffers, or None when a column is not eligible."""
    context = get_context()
    arrays, calls = {}, []
    for name, key, op, value, chosen, other in plan:
        for column in (key, chosen, other):
            if column not in arrays:
                arrays[column] = _single_chunk(df.get_column(column))
        key_dtype = df.schema[key]
        if (key_dtype not in _INTEGERS or df.schema[chosen] != df.schema[other]
                or df.schema[chosen] not in _NUMERIC or None in (arrays[key], arrays[chosen], arrays[other])):
            return None
        # The projection DAG types integer literals as Int64 and requires an
        # explicit cast to compare them with a UInt64 column.
        if key_dtype == pl.UInt64:
            return None
        try:
            options = _predicate_options(key_dtype, op, value)
        except (TypeError, ValueError, OverflowError):
            return None  # the expression route decides what an out-of-range literal means
        views = [_host.view(arrays[column], validity=False) for column in (key, chosen, other)]
        if any(view is None for view in views):
            return None
        calls.append((name, options, views, arrays[chosen]))
    results = []
    with _borrow(context) as context_handle:
        for name, options, views, chosen in calls:
            out = c.c_void_p()
            context.check(context.lib.ma_host_select_where(context_handle, *(c.byref(view) for view in views),
                                                           c.byref(options), _ffi.CPU, c.byref(out)))
            results.append(pl.from_arrow(_host.to_arrow(context, out.value, chosen.type, len(chosen))).rename(name))
    return pl.DataFrame(results)


_CUM_SUM = frozenset((pl.Int32, pl.Int64, pl.UInt32, pl.UInt64))


def cum_sum(values, *, execution=None):
    """Running sums of an integer Series, like ``Series.cum_sum``.

    Takes Int32, Int64, UInt32 and UInt64 without nulls and returns the same
    dtype. Sums wrap on overflow, as they do in Polars. The sums are computed
    on the host straight from the Series' buffer, so ``execution="gpu"`` is
    not supported.
    """
    _check_execution(execution)
    if not isinstance(values, pl.Series):
        raise TypeError("values must be a Polars Series")
    if values.dtype not in _CUM_SUM:
        raise TypeError(f"unsupported dtype {values.dtype}; expected a 32 or 64 bit integer")
    if values.null_count():
        raise TypeError("cum_sum does not take nulls")
    context = get_context()
    if execution == "gpu" or not _host.available(context):
        raise ma.NativeError(_ffi.ENOTSUP, "cum_sum runs on the host and needs a library with host routes")
    array = _single_chunk(values)
    if array is None:
        array = pa.chunked_array(values.rechunk()).combine_chunks()
    view = _host.view(array, validity=False)
    if view is None:
        raise ma.NativeError(_ffi.ENOTSUP, "cum_sum cannot read this column's buffers")
    options = _ffi.HostScanOptions(c.sizeof(_ffi.HostScanOptions), _ffi.ARROW_ABI_VERSION, _ffi.OVERFLOW_WRAP)
    out = c.c_void_p()
    with _borrow(context) as context_handle:
        context.check(context.lib.ma_host_cum_sum(context_handle, c.byref(view), c.byref(options), _ffi.CPU,
                                                  c.byref(out)))
    return pl.from_arrow(_host.to_arrow(context, out.value, array.type, len(array))).rename(values.name)


_RANK_METHODS = {"average": _ffi.RANK_AVERAGE, "min": _ffi.RANK_MIN, "max": _ffi.RANK_MAX,
                 "dense": _ffi.RANK_DENSE, "ordinal": _ffi.RANK_ORDINAL}
_RANK_ROUTES = {None: _ffi.AUTO, "auto": _ffi.AUTO, "cpu": _ffi.CPU, "gpu": _ffi.GPU}


def rank(values, method="average", *, execution=None):
    """Ascending ranks of an integer Series, like ``Series.rank``.

    ``method`` is ``"average"`` (a Float64 result), ``"min"``, ``"max"``,
    ``"dense"`` or ``"ordinal"`` (index-typed results). Takes 8 to 64 bit
    integers without nulls. Keys that span at most 65,536 values are counted
    and other keys are sorted, both on the host's cores by default.
    ``execution="gpu"`` sorts on the GPU whatever the keys, and the default
    falls back to it for keys spread too unevenly for the host's sort.
    ``execution="cpu"`` uses no GPU.
    """
    _check_execution(execution)
    if not isinstance(values, pl.Series):
        raise TypeError("values must be a Polars Series")
    if method not in _RANK_METHODS:
        raise ValueError("method must be one of average, min, max, dense, ordinal")
    if values.dtype not in _INTEGERS:
        raise TypeError(f"unsupported dtype {values.dtype}; expected an 8-64 bit integer")
    if values.null_count():
        raise TypeError("rank does not take nulls")
    context = get_context()
    if not hasattr(context.lib, "ma_host_rank"):
        raise ma.NativeError(_ffi.ENOTSUP, "rank needs a library with host routes")
    array = _single_chunk(values)
    if array is None:
        array = pa.chunked_array(values.rechunk()).combine_chunks()
    view = _host.view(array, validity=False)
    if view is None:
        raise ma.NativeError(_ffi.ENOTSUP, "rank cannot read this column's buffers")
    options = _ffi.HostRankOptions(c.sizeof(_ffi.HostRankOptions), _ffi.ARROW_ABI_VERSION, _RANK_METHODS[method])
    out = c.c_void_p()
    with _borrow(context) as context_handle:
        context.check(context.lib.ma_host_rank(context_handle, c.byref(view), c.byref(options),
                                               _RANK_ROUTES[execution], c.byref(out)))
    kind = pa.float64() if method == "average" else pa.uint32()
    result = pl.from_arrow(_host.to_arrow(context, out.value, kind, len(array))).rename(values.name)
    return result if method == "average" else result.cast(pl.get_index_type())


def fused_star_agg(fact, dim, *, on="customer_id", amount="amount", region="region_id", threshold=0):
    """Filter Int64 amounts above a threshold, left-join a dimension and aggregate on Metal.

    Non-null dimension keys must be unique. Unmatched keys and null regions
    share a group. Returns region, rows, valid and revenue in first-seen
    order, with Polars index counts and wrapping Int64 sums.
    """
    if not isinstance(fact, pl.DataFrame) or not isinstance(dim, pl.DataFrame):
        raise TypeError("star inputs must be eager Polars DataFrames")
    if not all(isinstance(name, str) for name in (on, amount, region)):
        raise TypeError("on, amount and region must be column names")
    if region in ("rows", "valid", "revenue"):
        raise pl.exceptions.DuplicateError(f"duplicate output column {region!r}")
    columns = (fact.get_column(on), fact.get_column(amount), dim.get_column(on), dim.get_column(region))
    for column in columns:
        if column.dtype != pl.Int64:
            raise TypeError(f"column {column.name!r} must have Polars Int64 dtype")
    threshold = _integer_scalar(pl.Int64, threshold)
    context = get_context()
    if not context.metal:
        raise ma.NativeError(_ffi.ENOTSUP, "fused_star_agg requires a Metal context")
    native = relational._native(context, "ma_chunked_fused_star_i64")
    index_type = pl.get_index_type()
    with context.borrow() as ctx_handle, ExitStack() as resources:
        inputs = [relational._acquire_by_buffer(context, resources, pa.chunked_array(column)) for column in columns]
        outputs = [c.c_void_p() for _ in range(4)]
        context.check(native(ctx_handle, *inputs, threshold, *(c.byref(out) for out in outputs)))
        for out in outputs:
            resources.callback(context.release, "column", out.value)
        result = []
        for name, out in zip((region, "rows", "valid", "revenue"), outputs):
            column = pl.from_arrow(context.export_column(out.value), rechunk=False)
            if name in ("rows", "valid") and column.dtype != index_type:
                column = column.cast(index_type)
            result.append(column.rename(name))
        return pl.DataFrame(result)


def filter_where(values, column, op, value, *, execution=None):
    """Filter a numeric Series or DataFrame by comparing one integer column.

    Supply a column name (or ``None`` for the Series itself), one of ``==``,
    ``!=``, ``<``, ``<=``, ``>`` or ``>=``, and an integer scalar within the
    column's range. Rows with a null in the predicate column are dropped.
    For example, ``filter_where(frame, "amount", ">", 0, execution="gpu")``
    returns every column of the matching rows, in input order.
    """
    columns = _values(values, execution)
    key = _predicate_key(values, column)
    options = _predicate_options(key.dtype, op, value)
    is_series = isinstance(values, pl.Series)
    index = 0 if is_series else values.get_column_index(key.name)
    result = _host_filter_where(columns, index, options) if _host_route(execution) else None
    if result is None:
        result = _table_select(columns, (index, options), "filter_where", execution)
    return result[0] if is_series else pl.DataFrame(result)


def count_where(values, column, op, value, *, execution=None):
    """Count matches for an integer comparison, skipping null predicate values.

    Pass an eager DataFrame and column name, or a Series and its name or
    ``None``. The operators and in-range integer scalars match ``filter_where``.
    Only the predicate column is snapshotted, so other columns can have any
    dtype. For example, ``count_where(frame, "amount", ">", 0)`` returns a
    Python integer.
    """
    _check_input(values, execution)
    key = _predicate_key(values, column)
    options = _predicate_options(key.dtype, op, value)
    if _host_route(execution):
        total = _host_count_where(key, options)
        if total is not None:
            return total
    return _count_chunked(key, "count_where", execution, c.byref(options))


def _release_prepared_key(context, handle):
    # A child process must never touch the parent's GPU or release inherited
    # handles. ma_chunked_release is thread-safe and retains its own context
    # reference until release, even after Context.close().
    if context.pid == os.getpid():
        context.release("chunked", handle)


def _witnessed_buffer(buffer, offset, length, owners):
    """Create a zero-copy Arrow view pinned to the exact bytes allocation."""
    if buffer is None or offset + length > buffer.size:
        raise ma.NativeError(_ffi.ENOTSUP, "missing integer key buffer for zero-copy import")
    start = buffer.address + offset
    for owner, base in owners:
        if base <= start and start + length <= base + len(owner):
            return pa.foreign_buffer(start, length, base=owner), (base, len(owner))
    raise ma.NativeError(_ffi.ENOTSUP, "key buffer is outside the supplied immutable owners")


def _import_prepared_key(context, key, mode, owner, execution):
    if mode not in ("snapshot", "auto", "zero_copy"):
        raise ValueError("import_mode must be 'snapshot', 'auto', or 'zero_copy'")
    owners = () if owner is None else (owner,)
    if type(owner) is tuple:
        owners = owner
    if any(type(item) is not bytes for item in owners):
        raise TypeError("immutable_owner must be bytes or a tuple of bytes")
    if mode == "zero_copy" and not owners:
        raise ValueError("zero-copy import requires an immutable_owner")
    supported = context.metal and hasattr(context.lib, "ma_column_import_integer_nocopy")
    if mode == "zero_copy" and not supported:
        raise ma.NativeError(_ffi.ENOTSUP, "zero-copy integer import requires a supported Metal library")

    def snapshot(array, field):
        return context.import_array(array, field, execution=execution)

    if mode == "snapshot" or not supported or not owners:
        if execution == _ffi.GPU and hasattr(context.lib, "ma_column_import_for_execution"):
            handle, copied = context.import_chunked(key, import_array=snapshot)
        else:
            handle, copied = context.import_chunked(key)
        return handle, copied, 0

    # Polars and Arrow may expose a mutable NumPy allocation as a read-only
    # view. Only exact built-in bytes with matching addresses prove ownership.
    allocations = [(item, pa.py_buffer(item).address) for item in owners]
    borrowed = 0

    def import_chunk(array, field):
        nonlocal borrowed
        if not len(array):
            return snapshot(array, field)
        width = array.type.bit_width // 8
        valid, values = array.buffers()
        try:
            data, data_bounds = _witnessed_buffer(values, array.offset * width, len(array) * width, allocations)
            bitmap, bitmap_bounds = None, (None, 0)
            if valid is not None:
                if array.offset % 8:
                    raise ma.NativeError(_ffi.ENOTSUP, "zero-copy import requires byte-aligned validity")
                bitmap, bitmap_bounds = _witnessed_buffer(valid, array.offset // 8, (len(array) + 7) // 8,
                                                          allocations)
            # The consumed Arrow root now owns the witnesses, including when a
            # producer supplied a foreign pointer without retaining its owner.
            alias = pa.Array.from_buffers(array.type, len(array), [bitmap, data], null_count=array.null_count)
            handle, copied = context.import_array(alias, field, immutable_bounds=(*data_bounds, *bitmap_bounds),
                                                  execution=execution)
        except ma.NativeError as error:
            if mode == "auto" and error.status == _ffi.ENOTSUP:
                return snapshot(array, field)
            raise
        borrowed += len(array) * width + ((len(array) + 7) // 8 if array.null_count else 0)
        return handle, copied

    handle, copied = context.import_chunked(key, import_array=import_chunk)
    return handle, copied, borrowed


class PreparedCountWhere:
    """An owned integer key snapshot for repeated synchronous scalar counts.

    Use a ``with`` block or call ``close()`` to release the native key.
    Each instance can be used only in the process that prepared it.
    """

    def __init__(self, values, column, *, execution=None, import_mode="snapshot", immutable_owner=None):
        _check_input(values, execution)
        key = _predicate_key(values, column)
        self._dtype = key.dtype
        self._lock = threading.RLock()
        context = self._context = get_context()
        self._native = _count_function(context, "count_where")
        self._route = ma._execution(context, execution)
        if self._route == _ffi.GPU and not context.metal:
            raise ma.NativeError(_ffi.ENOTSUP, "preparing a GPU count requires a Metal context")
        arrow_key = pa.chunked_array(key)
        if context.handle is None:
            raise RuntimeError("cannot prepare a count in a closed context")
        with _borrow(context):
            if context.handle is None:
                raise RuntimeError("cannot prepare a count in a closed context")
            self._handle, self._copied_bytes, self._zero_copy_bytes = _import_prepared_key(
                context, arrow_key, import_mode, immutable_owner, self._route)
            try:
                self._finalizer = finalize(self, _release_prepared_key, context, self._handle)
            except BaseException:
                context.release("chunked", self._handle)
                raise

    @property
    def copied_bytes(self):
        """Logical bytes copied by the native importer during preparation."""
        return self._copied_bytes

    @property
    def zero_copy_bytes(self):
        """Logical values and validity bytes imported with the guarded Metal path."""
        return self._zero_copy_bytes

    def _check_open(self):
        if self._context.pid != os.getpid():
            raise RuntimeError("cannot use a prepared count key in another process")
        if not self._finalizer.alive or self._context.handle is None:
            raise RuntimeError("prepared count key is closed")

    def count_where(self, op, value):
        """Count valid key rows satisfying the given integer comparison."""
        self._check_open()
        options = _predicate_options(self._dtype, op, value)
        with self._lock, _borrow(self._context):
            self._check_open()  # close may have run before the lock was acquired
            return _native_count(self._context, self._native, self._handle, self._route, c.byref(options))

    def close(self):
        """Release the native key. Repeated calls are safe."""
        with self._lock:
            self._finalizer()

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __copy__(self):
        raise TypeError("a prepared count key cannot be copied")

    def __deepcopy__(self, memo):
        raise TypeError("a prepared count key cannot be copied")


def prepare_count_where(values, column, *, execution=None, import_mode="snapshot", immutable_owner=None):
    """Snapshot one integer key and bind the execution mode for subsequent counts.

    Accepts a DataFrame and column name, or a Series and its name or ``None``.
    The default ``import_mode="snapshot"`` snapshots the source. On Metal,
    ``import_mode="zero_copy"`` accepts buffers contained in a supplied
    immutable ``bytes`` allocation, such as the original uncompressed IPC
    bytes behind an Arrow-backed frame. Supply the bytes as ``immutable_owner``,
    or a tuple if the values and validity have different owners. The enclosing
    VM pages must fit inside those allocations. ``import_mode="auto"`` tries
    the same checked path and snapshots ineligible chunks. Inspect
    ``key.copied_bytes`` and ``key.zero_copy_bytes`` after preparation.

    Each ``key.count_where(op, value)`` reads the prepared data. For example::

        with prepare_count_where(frame, "amount", execution="gpu") as key:
            positive = key.count_where(">", 0)
            large = key.count_where(">=", 100)
    """
    return PreparedCountWhere(values, column, execution=execution, import_mode=import_mode,
                              immutable_owner=immutable_owner)


# -- Phase 6: Zero-Copy Bridges & Full Relational Operators -------------------


class _StreamOnlyView:
    """Expose only __arrow_c_stream__ so Polars preserves multi-chunk Column layout zero-copy."""

    __slots__ = ("_obj",)

    def __init__(self, obj):
        self._obj = obj

    def __arrow_c_stream__(self, requested_schema=None):
        return self._obj.__arrow_c_stream__(requested_schema)


def _polars_to_compat_arrow(data):
    """Export Polars view-backed types (String/Binary/Categorical) as standard Arrow layouts, keeping chunks."""
    compat = pl.CompatLevel.oldest()
    if isinstance(data, pl.DataFrame):
        return data.to_arrow(compat_level=compat)
    if isinstance(data, pl.Series):
        chunks = data.get_chunks()
        if len(chunks) <= 1:
            return data.to_arrow(compat_level=compat)
        arrow_chunks = [ch.to_arrow(compat_level=compat) for ch in chunks]
        return pa.chunked_array(arrow_chunks, type=arrow_chunks[0].type)
    raise TypeError("data must be a Polars DataFrame or Series")


def from_polars(data, *, context=None, execution=None):
    """Import a Polars DataFrame or Series into a resident Metal Arrow Table or Column."""
    _check_execution(execution)
    from ._table import Column, Table, column as _make_column, from_arrow as _table_from_arrow, from_polars as _table_from_polars

    if isinstance(data, (Table, Column)):
        return data
    if not isinstance(data, (pl.DataFrame, pl.Series)):
        raise TypeError("data must be a Polars DataFrame or Series")
    try:
        out = _table_from_polars(data, context=context, execution=execution)
    except ma.NativeError as err:
        if err.status != _ffi.ENOTSUP:
            raise
        arrow_obj = _polars_to_compat_arrow(data)
        if isinstance(data, pl.Series):
            return _make_column(arrow_obj, name=data.name or "", context=context, execution=execution)
        return _table_from_arrow(arrow_obj, context=context, execution=execution)
    if isinstance(data, pl.Series) and isinstance(out, Column):
        target_name = data.name or ""
        if getattr(out, "name", "") != target_name:
            if hasattr(out, "rename"):
                out = out.rename(target_name)
            else:
                out = _make_column(out, name=target_name, context=context, execution=execution)
    return out


def to_polars(data, *, rechunk=False):
    """Export a Metal Arrow Table or Column to a Polars DataFrame or Series via Arrow PyCapsules."""
    from ._table import Column, Table

    if isinstance(data, Table):
        if getattr(data, "num_columns", 1) == 0:
            return pl.DataFrame()
        out = pl.DataFrame(data)
        return out.rechunk() if rechunk else out
    if isinstance(data, Column):
        target_name = getattr(data, "name", "") or ""
        if getattr(data, "num_chunks", 1) > 1 and not rechunk:
            out = pl.Series(target_name, _StreamOnlyView(data))
        else:
            try:
                out = pl.Series(target_name, data)
            except Exception:
                out = pl.Series(target_name, _StreamOnlyView(data))
        if out.name != target_name:
            out = out.rename(target_name)
        return out.rechunk() if rechunk else out
    if isinstance(data, pl.DataFrame):
        return data.rechunk() if rechunk else data
    if isinstance(data, pl.Series):
        return data.rechunk() if rechunk else data
    if isinstance(data, (pa.Table, pa.RecordBatch, pa.Array, pa.ChunkedArray)):
        return pl.from_arrow(data, rechunk=rechunk)
    raise TypeError("data must be a Metal Arrow Table or Column")


def _run_relational(execution, fn):
    try:
        return fn(execution)
    except ma.NativeError as err:
        if execution is None and err.status == _ffi.ENOTSUP:
            return fn("auto")
        raise


def _normalize_expr_mapping(expressions, named_exprs):
    merged = {}
    if expressions is not None:
        if isinstance(expressions, Mapping):
            merged.update(expressions)
        elif isinstance(expressions, str):
            merged[expressions] = expressions
        elif isinstance(expressions, Sequence):
            for item in expressions:
                if isinstance(item, str):
                    merged[item] = item
                elif (isinstance(item, relational.Expr) and isinstance(item._ast, tuple)
                      and len(item._ast) == 2 and item._ast[0] == "col" and isinstance(item._ast[1], str)):
                    merged[item._ast[1]] = item
                else:
                    raise TypeError(f"unsupported positional projection entry {item!r}")
        else:
            raise ValueError("expressions must be a mapping or sequence of column expressions")
    merged.update(named_exprs)
    if not merged:
        raise ValueError("expressions must be a non-empty mapping from output names to expressions")
    if any(not isinstance(k, str) for k in merged):
        raise TypeError("projected output column names must be strings")
    return merged


def _collect_expr_columns(expr, out_names):
    if isinstance(expr, relational.Expr):
        expr = expr._ast
    if isinstance(expr, str):
        if expr not in out_names:
            out_names.append(expr)
        return
    if isinstance(expr, (bool, Integral, Real)):
        return
    if not isinstance(expr, (tuple, list)) or not expr:
        raise TypeError(f"unsupported expression node {expr!r}")
    tag = expr[0]
    if tag == "col" and len(expr) == 2 and isinstance(expr[1], str):
        if expr[1] not in out_names:
            out_names.append(expr[1])
        return
    if tag == "lit" and len(expr) == 2:
        val = expr[1]
        if isinstance(val, (bool, Integral, Real)) and not isinstance(val, str):
            return
        raise TypeError("literal expression requires a bool, int or float scalar")
    if tag == "if_else" and len(expr) == 4:
        _collect_expr_columns(expr[1], out_names)
        _collect_expr_columns(expr[2], out_names)
        _collect_expr_columns(expr[3], out_names)
        return
    if tag == "coalesce" and len(expr) == 3:
        _collect_expr_columns(expr[1], out_names)
        _collect_expr_columns(expr[2], out_names)
        return
    if isinstance(tag, str) and tag in relational._UNARY_OPS and len(expr) == 2:
        _collect_expr_columns(expr[1], out_names)
        return
    if isinstance(tag, str) and tag in relational._BINARY_OPS and len(expr) == 3:
        _collect_expr_columns(expr[1], out_names)
        _collect_expr_columns(expr[2], out_names)
        return
    if len(expr) == 3 and isinstance(expr[1], str) and expr[1] in relational._BINARY_OPS:
        _collect_expr_columns(expr[0], out_names)
        _collect_expr_columns(expr[2], out_names)
        return
    raise ValueError(f"unrecognized expression specification {expr!r}")


def _as_ma_expr(predicate):
    if isinstance(predicate, relational.Expr):
        return predicate
    return relational.Expr(relational._unwrap_expr(predicate))


def _ensure_columns_exist(df_columns, needed):
    col_set = set(df_columns)
    for name in needed:
        if name not in col_set:
            raise pl.exceptions.ColumnNotFoundError(name)


def _zero_col_table(num_rows):
    from ._table import Table

    ctx = get_context()
    with _borrow(ctx):
        handle = ctx.table_create([], int(num_rows))
    try:
        return Table._from_handle(ctx, handle) if hasattr(Table, "_from_handle") else Table(handle, context=ctx)
    except Exception:
        ctx.release("table", handle)
        raise


def project(df, expressions=None, *, overflow="checked", execution=None, **named_exprs):
    """Evaluate a DAG of Metal Arrow expressions over a Polars DataFrame."""
    _check_dataframe(df, execution)
    relational._project_options(overflow)
    expr_map = _normalize_expr_mapping(expressions, named_exprs)
    ref_cols = []
    for expr in expr_map.values():
        _collect_expr_columns(expr, ref_cols)
    _ensure_columns_exist(df.columns, ref_cols)
    if ref_cols and _host_route(execution):
        plan = _host_select_plan(expr_map)
        result = _host_project(df, plan) if plan else None
        if result is not None:
            return result

    def _exec(mode):
        if ref_cols:
            tbl = from_polars(df.select(ref_cols), execution=mode)
            out_tbl = tbl.project(expr_map, overflow=overflow, execution=mode)
            return to_polars(out_tbl)
        if df.width > 0:
            # Scalar-only projection: pass one light column or zero-col table to preserve df.height.
            pa_tbl = df.select(df.columns[:1]).to_arrow(compat_level=pl.CompatLevel.oldest())
            return pl.from_arrow(ma.project(pa_tbl, expr_map, overflow=overflow, execution=mode))
        empty_pa = pa.Table.from_pydict({}, schema=pa.schema([]))
        return pl.from_arrow(ma.project(empty_pa, expr_map, overflow=overflow, execution=mode))

    return _run_relational(execution, _exec)


def with_columns(df, expressions=None, *, overflow="checked", execution=None, **named_exprs):
    """Compute new or replacement columns in Metal while preserving unreferenced Polars columns zero-copy."""
    _check_dataframe(df, execution)
    computed = project(df, expressions, overflow=overflow, execution=execution, **named_exprs)
    if df.width == 0:
        return computed
    return df.with_columns([computed.get_column(name) for name in computed.columns])


def filter_expr(df, predicate, *, null_selection="drop", overflow="checked", execution=None):
    """Filter a Polars DataFrame by a Boolean Metal Arrow expression."""
    _check_dataframe(df, execution)
    if null_selection not in ("drop", "emit_null"):
        raise ValueError("null_selection must be 'drop' or 'emit_null'")
    relational._project_options(overflow)
    pred = _as_ma_expr(predicate)
    ref_cols = []
    _collect_expr_columns(pred, ref_cols)
    _ensure_columns_exist(df.columns, ref_cols)

    def _exec(mode):
        tbl = from_polars(df, execution=mode)
        if hasattr(tbl, "filter_expr"):
            out_tbl = tbl.filter_expr(pred, null_selection=null_selection, overflow=overflow, execution=mode)
        else:
            out_tbl = tbl.filter(pred, null_selection=null_selection, overflow=overflow, execution=mode)
        return to_polars(out_tbl)

    return _run_relational(execution, _exec)


def count_expr(df, predicate, *, overflow="checked", execution=None):
    """Count rows in a Polars DataFrame where a Boolean Metal Arrow expression is valid true."""
    _check_dataframe(df, execution)
    relational._project_options(overflow)
    pred = _as_ma_expr(predicate)
    ref_cols = []
    _collect_expr_columns(pred, ref_cols)
    _ensure_columns_exist(df.columns, ref_cols)

    def _exec(mode):
        if ref_cols:
            tbl = from_polars(df.select(ref_cols), execution=mode)
            sig = inspect.signature(tbl.count)
            kwargs = {"execution": mode}
            if "overflow" in sig.parameters:
                kwargs["overflow"] = overflow
            elif overflow != "checked":
                return ma.count_expr(tbl, pred, overflow=overflow, execution=mode)
            return int(tbl.count(pred, **kwargs))
        if df.width > 0:
            pa_tbl = df.select(df.columns[:1]).to_arrow(compat_level=pl.CompatLevel.oldest())
            return int(ma.count_expr(pa_tbl, pred, overflow=overflow, execution=mode))
        return 0

    return _run_relational(execution, _exec)


def _normalize_aggregates(aggregates, named_aggregates):
    merged = {}
    if aggregates is not None:
        if not isinstance(aggregates, Mapping):
            raise ValueError("aggregates must map output names to (column, operation) or (x, y, operation) specs")
        merged.update(aggregates)
    merged.update(named_aggregates)
    if not merged:
        raise ValueError("aggregates must map output names to (column, operation) or (x, y, operation) specs")
    return merged


def group_aggregate(df, by, aggregates=None, *, order="first", drop_null_keys=True,
                    overflow="checked", float_equivalence="numeric", max_cardinality=0,
                    execution=None, **named_aggregates):
    """Grouped or global aggregation on a Polars DataFrame via Metal Arrow."""
    from ._aggregate import _group_keys, _parse_aggregates

    _check_dataframe(df, execution)
    agg_map = _normalize_aggregates(aggregates, named_aggregates)
    keys = _group_keys(by)
    if by is not None and not keys:
        raise ValueError("by must contain one or more distinct column names, or None for global aggregation")
    _, measures, checked_only = _parse_aggregates(keys, agg_map)
    needed = list(dict.fromkeys((*keys, *measures, *checked_only)))
    _ensure_columns_exist(df.columns, needed)
    proj_cols = list(dict.fromkeys((*keys, *measures)))

    def _exec(mode):
        if proj_cols:
            tbl = from_polars(df.select(proj_cols), execution=mode)
            gb_sig = inspect.signature(tbl.groupby)
            all_opts = {
                "order": order,
                "drop_null_keys": drop_null_keys,
                "overflow": overflow,
                "float_equivalence": float_equivalence,
                "max_cardinality": max_cardinality,
                "execution": mode,
            }
            gb_kwargs = {k: v for k, v in all_opts.items() if k in gb_sig.parameters}
            gb = tbl.groupby(*keys, **gb_kwargs)
            agg_sig = inspect.signature(gb.agg)
            agg_kwargs = {k: v for k, v in all_opts.items() if k in agg_sig.parameters}
            out_tbl = gb.agg(agg_map, **agg_kwargs)
            return to_polars(out_tbl)
        # Global COUNT_ALL with no measure columns: preserve exact df.height even on 0-column frames.
        if df.width > 0:
            pa_tbl = df.select(df.columns[:1]).to_arrow(compat_level=pl.CompatLevel.oldest())
        else:
            pa_tbl = _zero_col_table(df.height)
        return pl.from_arrow(
            ma.group_aggregate(
                pa_tbl, None, agg_map, order=order, drop_null_keys=drop_null_keys,
                overflow=overflow, float_equivalence=float_equivalence,
                max_cardinality=max_cardinality, execution=mode,
            )
        )

    return _run_relational(execution, _exec)


def join(left, right, on, *, right_on=None, how="inner", null_keys="never",
         uniqueness="any", suffixes=("_x", "_y"), max_output_rows=0, execution=None):
    """Equi-join two Polars DataFrames (or resident Metal Arrow Tables) via Metal Arrow."""
    _check_execution(execution)
    from ._table import Table

    if isinstance(left, pl.LazyFrame):
        left = left.collect()
    if isinstance(right, pl.LazyFrame):
        right = right.collect()
    if not isinstance(left, (pl.DataFrame, Table)) or not isinstance(right, (pl.DataFrame, Table)):
        raise TypeError("left and right must be Polars DataFrames or Metal Arrow Tables")

    def _exec(mode):
        l_tbl = left if isinstance(left, Table) else from_polars(left, execution=mode)
        r_tbl = right if isinstance(right, Table) else from_polars(right, execution=mode)
        out_tbl = l_tbl.join(
            r_tbl,
            on=on,
            right_on=right_on,
            how=how,
            null_keys=null_keys,
            uniqueness=uniqueness,
            suffixes=suffixes,
            max_output_rows=max_output_rows,
            execution=mode,
        )
        return to_polars(out_tbl)

    return _run_relational(execution, _exec)


def _invoke_table_sort(tbl, keys, asc_list, *, nulls_first, execution):
    sig = inspect.signature(tbl.sort_by)
    by_arg = keys[0] if len(keys) == 1 else keys
    asc_arg = asc_list[0] if len(asc_list) == 1 else asc_list
    kwargs = {"execution": execution}
    if "ascending" in sig.parameters:
        kwargs["ascending"] = asc_arg
    elif "descending" in sig.parameters:
        kwargs["descending"] = [not a for a in asc_list] if len(asc_list) > 1 else (not asc_list[0])
    if "nulls_first" in sig.parameters:
        kwargs["nulls_first"] = nulls_first
    elif "nulls_last" in sig.parameters:
        kwargs["nulls_last"] = not nulls_first
    elif "nulls" in sig.parameters:
        kwargs["nulls"] = "first" if nulls_first else "last"
    return tbl.sort_by(by_arg, **kwargs)


def sort_by(data, by=None, *, descending=False, nulls_last=True, execution=None):
    """Stable sort of a Polars DataFrame or Series via Metal Arrow."""
    _check_execution(execution)
    if not isinstance(nulls_last, bool):
        raise TypeError("nulls_last must be a bool")

    if isinstance(data, pl.Series):
        if by is not None:
            if not isinstance(by, str):
                raise TypeError("by must be None or the Series name")
            if by != data.name:
                raise pl.exceptions.ColumnNotFoundError(by)
        if isinstance(descending, bool):
            desc = descending
        elif isinstance(descending, (list, tuple)) and len(descending) == 1 and isinstance(descending[0], bool):
            desc = descending[0]
        else:
            raise TypeError("descending must be a bool for Series sort")
        tmp_name = "__ma_series_sort__"
        tmp_df = data.to_frame(tmp_name)

        def _exec_series(mode):
            tbl = from_polars(tmp_df, execution=mode)
            sorted_tbl = _invoke_table_sort(tbl, [tmp_name], [not desc], nulls_first=not nulls_last, execution=mode)
            return to_polars(sorted_tbl).get_column(tmp_name).rename(data.name)

        return _run_relational(execution, _exec_series)

    if isinstance(data, pl.DataFrame):
        if data.width == 0:
            if by is not None and by != [] and by != ():
                raise pl.exceptions.ColumnNotFoundError(str(by))
            return data.clone()
        if by is None:
            keys = list(data.columns)
        elif isinstance(by, str):
            keys = [by]
        elif isinstance(by, Sequence):
            keys = list(by)
        else:
            raise TypeError("by must be a column name or sequence of column names")
        if not keys:
            raise ValueError("by must specify at least one column")
        if any(not isinstance(k, str) for k in keys):
            raise TypeError("sort column names must be strings")
        _ensure_columns_exist(data.columns, keys)

        if isinstance(descending, bool):
            asc_list = [not descending] * len(keys)
        elif isinstance(descending, Sequence) and not isinstance(descending, (str, bytes)):
            if any(not isinstance(d, bool) for d in descending):
                raise TypeError("descending entries must be bool")
            if len(descending) != len(keys):
                raise ValueError(f"descending length ({len(descending)}) must match by length ({len(keys)})")
            asc_list = [not d for d in descending]
        else:
            raise TypeError("descending must be a bool or sequence of bools")

        def _exec_df(mode):
            tbl = from_polars(data, execution=mode)
            sorted_tbl = _invoke_table_sort(tbl, keys, asc_list, nulls_first=not nulls_last, execution=mode)
            return to_polars(sorted_tbl)

        return _run_relational(execution, _exec_df)

    raise TypeError("data must be a Polars DataFrame or Series")


def top_k(df, k, order_by, *, by=None, group_order="first", nulls="last",
          float_equivalence="numeric", drop_null_keys=True, drop_null_order=True,
          max_cardinality=0, execution=None):
    """Select up to k ordered rows globally or per group on a Polars DataFrame."""
    _check_dataframe(df, execution)

    def _exec(mode):
        tbl = from_polars(df, execution=mode)
        out_tbl = tbl.top_k(
            k,
            order_by,
            by=by,
            group_order=group_order,
            nulls=nulls,
            float_equivalence=float_equivalence,
            drop_null_keys=drop_null_keys,
            drop_null_order=drop_null_order,
            max_cardinality=max_cardinality,
            execution=mode,
        )
        return to_polars(out_tbl)

    return _run_relational(execution, _exec)


# -- Polars IO Source Plugin (scan_metal) -------------------------------------


def _extract_polars_int(node):
    if not isinstance(node, dict) or "Literal" not in node:
        return None
    lit = node["Literal"]
    if not isinstance(lit, dict):
        return None
    if "Dyn" in lit and isinstance(lit["Dyn"], dict) and "Int" in lit["Dyn"]:
        return int(lit["Dyn"]["Int"])
    for key in ("Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64", "Int128"):
        if key in lit and isinstance(lit[key], int):
            return int(lit[key])
    return None


def _try_parse_int_comparison(predicate, pa_schema):
    """Parse a simple Polars integer-column scalar comparison (e.g. pl.col('v') > 10) when exact."""
    try:
        raw = predicate.meta.serialize(format="json")
        tree = json.loads(raw)
    except Exception:
        return None
    bin_node = tree.get("BinaryExpr") if isinstance(tree, dict) else None
    if not isinstance(bin_node, dict):
        return None
    op_tag = bin_node.get("op")
    if op_tag not in _POLARS_CMP_OPS:
        return None
    lhs, rhs = bin_node.get("left"), bin_node.get("right")
    col_name, scalar, cmp_op = None, None, None
    if isinstance(lhs, dict) and isinstance(lhs.get("Column"), str):
        val = _extract_polars_int(rhs)
        if val is not None:
            col_name, scalar, cmp_op = lhs["Column"], val, _POLARS_CMP_OPS[op_tag][0]
    elif isinstance(rhs, dict) and isinstance(rhs.get("Column"), str):
        val = _extract_polars_int(lhs)
        if val is not None:
            col_name, scalar, cmp_op = rhs["Column"], val, _POLARS_CMP_OPS[op_tag][1]
    if col_name is None:
        return None
    idx = pa_schema.get_field_index(col_name)
    if idx < 0:
        return None
    dtype = pa_schema.field(idx).type
    if not pa.types.is_integer(dtype):
        return None
    if pa.types.is_signed_integer(dtype):
        lo, hi = -(1 << (dtype.bit_width - 1)), (1 << (dtype.bit_width - 1)) - 1
    else:
        lo, hi = 0, (1 << dtype.bit_width) - 1
    if not (lo <= scalar <= hi):
        return None
    return col_name, cmp_op, scalar


def _materialize_dataset_or_table(obj, execution):
    from ._table import Table, table as _make_table

    if isinstance(obj, Table):
        return obj
    if hasattr(obj, "to_table"):
        sig = inspect.signature(obj.to_table)
        if "execution" in sig.parameters:
            return obj.to_table(execution=execution)
        return obj.to_table()
    return _make_table(obj, execution=execution)


def scan_metal(source, *, execution=None):
    """Create a Polars LazyFrame backed by a Metal Arrow Table, Dataset, DataFrame, or Arrow Table.

    Pushes column projection (``with_columns``), pre-filter row slicing
    (``n_rows``), and eligible integer predicates directly into Metal before
    exporting batches zero-copy into Polars' streaming/lazy engine.
    """
    _check_execution(execution)
    from polars.io.plugins import register_io_source
    from ._dataset import Dataset
    from ._table import Table, from_arrow as _table_from_arrow

    if isinstance(source, pl.DataFrame):
        pl_schema = source.schema
        base = from_polars(source, execution=execution)
    elif isinstance(source, pa.Table):
        pl_schema = pl.DataFrame(pa.Table.from_batches([], schema=source.schema)).schema
        base = _table_from_arrow(source, execution=execution)
    elif isinstance(source, (Table, Dataset)):
        pl_schema = pl.DataFrame(pa.Table.from_batches([], schema=source.schema)).schema
        base = source
    else:
        raise TypeError("source must be a Metal Arrow Table or Dataset, Polars DataFrame, or PyArrow Table")

    def _io_source(with_columns, predicate, n_rows, batch_size):
        cur = base
        # 1. Column projection pushdown in Metal / Dataset before materializing unprojected columns.
        if with_columns is not None:
            if len(with_columns) == 0:
                yield pl.DataFrame()
                return
            cur = cur.select(*with_columns)

        # 2. Slice pushdown (Polars passes n_rows only for pre-predicate row limits).
        if n_rows is not None:
            if hasattr(cur, "head"):
                cur = cur.head(n_rows)
            else:
                cur = _materialize_dataset_or_table(cur, execution).head(n_rows)

        # 3.Predicate pushdown for exact integer comparisons on Dataset/Table, else post-filter batch.
        pushed_predicate = False
        if predicate is not None:
            parsed = _try_parse_int_comparison(predicate, cur.schema)
            if parsed is not None:
                col_name, cmp_op, scalar = parsed
                try:
                    if isinstance(cur, Dataset):
                        op_fn = {
                            "==": lambda e, v: e == v,
                            "!=": lambda e, v: e != v,
                            "<": lambda e, v: e < v,
                            "<=": lambda e, v: e <= v,
                            ">": lambda e, v: e > v,
                            ">=": lambda e, v: e >= v,
                        }[cmp_op]
                        cur = cur.filter(op_fn(ma.col(col_name), scalar))
                        pushed_predicate = True
                    else:
                        cur = _run_relational(
                            execution,
                            lambda mode: cur.filter_where(col_name, cmp_op, scalar, execution=mode),
                        )
                        pushed_predicate = True
                except ma.NativeError:
                    pushed_predicate = False

        tbl = _materialize_dataset_or_table(cur, execution)
        batch = to_polars(tbl)
        if predicate is not None and not pushed_predicate:
            batch = batch.filter(predicate)

        if batch_size is not None and batch_size > 0 and len(batch) > batch_size:
            for start in range(0, len(batch), batch_size):
                yield batch.slice(start, batch_size)
        else:
            yield batch

    return register_io_source(_io_source, schema=pl_schema)


# -- Polars Custom Namespaces (df.ma, s.ma, lf.ma) ----------------------------


class _DataFrameMetalNamespace:
    """Custom Polars DataFrame namespace registered as ``df.ma``."""

    def __init__(self, df):
        self._df = df

    def to_metal(self, *, context=None, execution=None):
        return from_polars(self._df, context=context, execution=execution)

    def project(self, expressions=None, *, overflow="checked", execution=None, **named_exprs):
        return project(self._df, expressions, overflow=overflow, execution=execution, **named_exprs)

    def with_columns(self, expressions=None, *, overflow="checked", execution=None, **named_exprs):
        return with_columns(self._df, expressions, overflow=overflow, execution=execution, **named_exprs)

    def filter(self, mask_or_predicate, *, null_selection="drop", overflow="checked", execution=None):
        if isinstance(mask_or_predicate, relational.Expr):
            return filter_expr(self._df, mask_or_predicate, null_selection=null_selection,
                               overflow=overflow, execution=execution)
        return filter(self._df, mask_or_predicate, execution=execution)

    def filter_expr(self, predicate, *, null_selection="drop", overflow="checked", execution=None):
        return filter_expr(self._df, predicate, null_selection=null_selection,
                           overflow=overflow, execution=execution)

    def filter_where(self, column, op, value, *, execution=None):
        return filter_where(self._df, column, op, value, execution=execution)

    def count_expr(self, predicate, *, overflow="checked", execution=None):
        return count_expr(self._df, predicate, overflow=overflow, execution=execution)

    def count_where(self, column, op, value, *, execution=None):
        return count_where(self._df, column, op, value, execution=execution)

    def group_aggregate(self, by, aggregates=None, *, order="first", drop_null_keys=True,
                        overflow="checked", float_equivalence="numeric", max_cardinality=0,
                        execution=None, **named_aggregates):
        return group_aggregate(
            self._df,
            by,
            aggregates,
            order=order,
            drop_null_keys=drop_null_keys,
            overflow=overflow,
            float_equivalence=float_equivalence,
            max_cardinality=max_cardinality,
            execution=execution,
            **named_aggregates,
        )

    def join(self, right, on, *, right_on=None, how="inner", null_keys="never",
             uniqueness="any", suffixes=("_x", "_y"), max_output_rows=0, execution=None):
        return join(
            self._df,
            right,
            on,
            right_on=right_on,
            how=how,
            null_keys=null_keys,
            uniqueness=uniqueness,
            suffixes=suffixes,
            max_output_rows=max_output_rows,
            execution=execution,
        )

    def sort_by(self, by=None, *, descending=False, nulls_last=True, execution=None):
        return sort_by(self._df, by=by, descending=descending, nulls_last=nulls_last, execution=execution)

    def top_k(self, k, order_by, *, by=None, group_order="first", nulls="last",
              float_equivalence="numeric", drop_null_keys=True, drop_null_order=True,
              max_cardinality=0, execution=None):
        return top_k(
            self._df,
            k,
            order_by,
            by=by,
            group_order=group_order,
            nulls=nulls,
            float_equivalence=float_equivalence,
            drop_null_keys=drop_null_keys,
            drop_null_order=drop_null_order,
            max_cardinality=max_cardinality,
            execution=execution,
        )

    def take(self, indices, *, execution=None):
        return take(self._df, indices, execution=execution)


class _SeriesMetalNamespace:
    """Custom Polars Series namespace registered as ``s.ma``."""

    def __init__(self, series):
        self._s = series

    def to_metal(self, *, context=None, execution=None):
        return from_polars(self._s, context=context, execution=execution)

    def take(self, indices, *, execution=None):
        return take(self._s, indices, execution=execution)

    def filter(self, mask, *, execution=None):
        return filter(self._s, mask, execution=execution)

    def filter_where(self, op_or_column, value_or_op, value=_MISSING, *, execution=None):
        if value is _MISSING:
            return filter_where(self._s, None, op_or_column, value_or_op, execution=execution)
        return filter_where(self._s, op_or_column, value_or_op, value, execution=execution)

    def count_where(self, op_or_column, value_or_op, value=_MISSING, *, execution=None):
        if value is _MISSING:
            return count_where(self._s, None, op_or_column, value_or_op, execution=execution)
        return count_where(self._s, op_or_column, value_or_op, value, execution=execution)

    def cum_sum(self, *, execution=None):
        return cum_sum(self._s, execution=execution)

    def rank(self, method="average", *, execution=None):
        return rank(self._s, method, execution=execution)

    def sort(self, descending=False, *, nulls_last=True, execution=None):
        return sort_by(self._s, descending=descending, nulls_last=nulls_last, execution=execution)

    def to_dlpack(self, *, metal=False, context=None, execution=None):
        col = self.to_metal(context=context, execution=execution)
        if getattr(col, "num_chunks", 1) != 1:
            col = col.combine_chunks(execution=execution)
        return col.metal_dlpack() if metal else col


class _LazyFrameMetalNamespace:
    """Custom Polars LazyFrame namespace registered as ``lf.ma``."""

    def __init__(self, lf):
        self._lf = lf

    def collect_metal(self, *, context=None, execution=None, **collect_kwargs):
        df = self._lf.collect(**collect_kwargs)
        return from_polars(df, context=context, execution=execution)

    def group_aggregate(self, by, aggregates=None, *, order="first", drop_null_keys=True,
                        overflow="checked", float_equivalence="numeric", max_cardinality=0,
                        execution=None, **named_aggregates):
        from ._aggregate import _group_keys, _parse_aggregates

        agg_map = _normalize_aggregates(aggregates, named_aggregates)
        keys = _group_keys(by)
        if by is not None and not keys:
            raise ValueError("by must contain one or more distinct column names, or None for global aggregation")
        _, measures, checked_only = _parse_aggregates(keys, agg_map)
        needed = list(dict.fromkeys((*keys, *measures, *checked_only)))
        lf = self._lf.select(needed) if needed else self._lf
        return group_aggregate(
            lf.collect(),
            by,
            agg_map,
            order=order,
            drop_null_keys=drop_null_keys,
            overflow=overflow,
            float_equivalence=float_equivalence,
            max_cardinality=max_cardinality,
            execution=execution,
        )

    def join(self, right, on, *, right_on=None, how="inner", null_keys="never",
             uniqueness="any", suffixes=("_x", "_y"), max_output_rows=0, execution=None):
        left_df = self._lf.collect()
        if isinstance(right, pl.LazyFrame):
            right = right.collect()
        return join(
            left_df,
            right,
            on,
            right_on=right_on,
            how=how,
            null_keys=null_keys,
            uniqueness=uniqueness,
            suffixes=suffixes,
            max_output_rows=max_output_rows,
            execution=execution,
        )

    def top_k(self, k, order_by, *, by=None, group_order="first", nulls="last",
              float_equivalence="numeric", drop_null_keys=True, drop_null_order=True,
              max_cardinality=0, execution=None):
        return top_k(
            self._lf.collect(),
            k,
            order_by,
            by=by,
            group_order=group_order,
            nulls=nulls,
            float_equivalence=float_equivalence,
            drop_null_keys=drop_null_keys,
            drop_null_order=drop_null_order,
            max_cardinality=max_cardinality,
            execution=execution,
        )


def register_plugin(name="ma"):
    """Register Metal Arrow custom namespaces on Polars DataFrame, Series, and LazyFrame."""
    if not isinstance(name, str) or not name:
        raise ValueError("plugin namespace name must be a non-empty string")
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*overriding existing custom namespace.*",
            category=UserWarning,
        )
        pl.api.register_dataframe_namespace(name)(_DataFrameMetalNamespace)
        pl.api.register_series_namespace(name)(_SeriesMetalNamespace)
        pl.api.register_lazyframe_namespace(name)(_LazyFrameMetalNamespace)


register_plugin("ma")
