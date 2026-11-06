"""Shared row count, valid count and sum for an eager Polars group-by."""

import ctypes as c
from contextlib import ExitStack
from dataclasses import dataclass

import polars as pl
import pyarrow as pa

from . import _ffi as f
from ._context import NativeError, execution_route, get_context
from .relational import _acquire, _native


@dataclass(frozen=True)
class Aggregate:
    """An aggregate operation, optional input column and optional output name.

    Use ``Aggregate("len")`` for the group size and ``Aggregate("count", col)``
    or ``Aggregate("sum", col)`` for a measure. Defaults follow Polars naming.
    """

    op: str
    column: str | None = None
    alias: str | None = None

    def __post_init__(self):
        if self.op not in ("len", "count", "sum"):
            raise ValueError("op must be 'len', 'count' or 'sum'")
        if self.op == "len" and self.column is not None:
            raise ValueError("'len' takes no input column")
        if self.op != "len" and not isinstance(self.column, str):
            raise TypeError("'count' and 'sum' require an input column name")
        if self.alias is not None and not isinstance(self.alias, str):
            raise TypeError("alias must be a column name")


def group_agg(frame, by, aggs, *, execution=None):
    """Group an eager frame by one Int64 key, including its nulls, in first-seen order.

    ``by`` is a name or a one-element list/tuple of names. Supply Aggregate
    objects in the desired output column order. All count and sum operations
    in one call must use the same Int64 measure. A group's len includes all
    its rows, count skips null measures, and an all-null group sums to zero.
    Int64 sums wrap on overflow. Empty input produces zero groups.

    None selects Metal when available, otherwise CPU. Explicit "cpu", "gpu"
    and "auto" use the same execution policy as the other adapter functions.
    """
    if not isinstance(frame, pl.DataFrame):
        raise TypeError("frame must be an eager Polars DataFrame")
    if isinstance(by, (list, tuple)) and len(by) == 1:
        by = by[0]
    if not isinstance(by, str):
        raise TypeError("by must name one Int64 grouping column")
    if execution not in (None, "auto", "cpu", "gpu"):
        raise ValueError("execution must be None, 'cpu', 'gpu' or 'auto'")

    outputs = {by: "key"}
    measure = None
    for agg in aggs:
        if not isinstance(agg, Aggregate):
            raise TypeError("aggs must contain Aggregate objects")
        if agg.column is not None:
            if measure is not None and agg.column != measure:
                raise ValueError("group_agg supports one measure column per call")
            measure = agg.column
        name = agg.alias
        if name is None:
            name = "len" if agg.op == "len" else agg.column
        if name in outputs:
            raise pl.exceptions.DuplicateError(f"duplicate output column {name!r}")
        outputs[name] = agg.op

    keys = frame.get_column(by)
    values = keys if measure is None or measure == by else frame.get_column(measure)
    if keys.dtype != pl.Int64 or values.dtype != pl.Int64:
        raise TypeError("grouping key and measure must have Polars Int64 dtype")

    context = get_context()
    route = execution_route(context, execution)
    if route == f.GPU and not context.metal:
        raise NativeError(f.ENOTSUP, "a GPU group_agg requires a Metal context")
    native = _native(context, "ma_chunked_group_stats_i64")
    options = f.GroupSumOptions(c.sizeof(f.GroupSumOptions), f.ARROW_ABI_VERSION, f.OVERFLOW_WRAP, 0)
    with context.lock, ExitStack() as resources:
        key_handle = _acquire(context, resources, pa.chunked_array(keys))
        value_handle = key_handle if values is keys else _acquire(context, resources, pa.chunked_array(values))
        arguments = (key_handle, value_handle, c.byref(options), route)
        return _run_group_stats(context, resources, native, arguments, outputs)


def _run_group_stats(context, resources, native, arguments, outputs):
    """Call a native operation returning the four owned group-stat columns."""
    handles = {op: c.c_void_p() for op in ("key", "len", "count", "sum")}
    context.check(native(context.handle, *arguments, *(c.byref(handle) for handle in handles.values())))
    for handle in handles.values():
        resources.callback(context.release, "column", handle.value)
    columns = {}
    for op in dict.fromkeys(outputs.values()):
        column = pl.from_arrow(context.export_column(handles[op].value), rechunk=False)
        if op in ("len", "count") and column.dtype != pl.get_index_type():
            column = column.cast(pl.get_index_type())
        columns[op] = column
    return pl.DataFrame([columns[op].rename(name) for name, op in outputs.items()])
