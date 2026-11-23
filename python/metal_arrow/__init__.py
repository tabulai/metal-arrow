"""metal-arrow: Arrow-compatible Metal execution on Apple Silicon.

Explicit operations on Arrow tables and arrays. ``metal_arrow.pandas``
routes eligible pandas operations and ``metal_arrow.polars.MetalEngine``
executes supported lazy Polars queries.
"""
import numpy as np
import pyarrow as pa

from . import _ffi
from ._context import NativeError, execution_route as _execution, get_context
from .relational import (
    Expr,
    _borrow_context,
    coalesce,
    col,
    count_expr,
    filter_expr,
    filter_where,
    group_max_minus_min,
    group_sum,
    group_top_two,
    if_else,
    left_join_unique,
    lit,
    project,
    top_k,
)
from ._aggregate import group_aggregate, group_corr_squared
from ._join import join, join_unique
from ._table import (
    BufferInfo,
    Column,
    GroupBy,
    Table,
    column,
    from_arrow,
    from_dlpack,
    from_pandas,
    from_polars,
    table,
)

__version__ = "0.1.0.dev0"
__all__ = [
    "BufferInfo",
    "Column",
    "Table",
    "GroupBy",
    "Dataset",
    "DatasetGroupBy",
    "column",
    "table",
    "from_arrow",
    "from_polars",
    "from_pandas",
    "from_dlpack",
    "dataset",
    "Expr",
    "col",
    "lit",
    "if_else",
    "coalesce",
    "take",
    "filter",
    "sort_indices",
    "project",
    "filter_expr",
    "count_expr",
    "top_k",
    "group_aggregate",
    "join",
    "filter_where",
    "left_join_unique",
    "group_sum",
    "group_top_two",
    "group_max_minus_min",
    "group_corr_squared",
    "join_unique",
    "NativeError",
    "get_context",
    "__version__",
]


def __getattr__(name):
    # Opening a file-backed dataset pulls in PyArrow's dataset scanner. Keep
    # that startup cost out of queries on already materialized frames.
    if name in ("Dataset", "DatasetGroupBy", "dataset"):
        from ._dataset import Dataset, DatasetGroupBy, dataset
        globals().update(Dataset=Dataset, DatasetGroupBy=DatasetGroupBy, dataset=dataset)
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))


def _chunked(values):
    if isinstance(values, pa.ChunkedArray):
        return values
    if isinstance(values, pa.Array):
        return pa.chunked_array([values])
    if isinstance(values, Column):
        return values.to_arrow(chunked=True)
    return pa.chunked_array([pa.array(values)])


def take(values, indices, execution=None):
    """Arrow take: values[indices] with null indices producing nulls."""
    from . import _residency
    values, indices = _chunked(values), _chunked(indices)
    context = get_context()
    with _borrow_context(context):
        v, _ = _residency.acquire(context, values)
        i = None
        try:
            i, _ = context.import_chunked(indices)
            out = context.chunked_take(v, i, _execution(context, execution))
        finally:
            context.release("chunked", i)
            context.release("chunked", v)
        try:
            return _residency.export(context, out, values.type)
        finally:
            context.release("chunked", out)


def filter(values, mask, null_selection="drop", execution=None):
    """Arrow filter with a Boolean mask; null mask entries drop or emit null."""
    from . import _residency
    values, mask = _chunked(values), _chunked(mask)
    context = get_context()
    with _borrow_context(context):
        v, _ = _residency.acquire(context, values)
        m = None
        try:
            m, _ = context.import_chunked(mask)
            out = context.chunked_filter(v, m, _execution(context, execution),
                                         _ffi.DROP if null_selection == "drop" else _ffi.EMIT_NULL)
        finally:
            context.release("chunked", m)
            context.release("chunked", v)
        try:
            return _residency.export(context, out, values.type)
        finally:
            context.release("chunked", out)


def sort_indices(values, ascending=True, nulls_first=False, execution=None):
    """Stable sort permutation (PyArrow 20 null/NaN rules) as NumPy intp."""
    from . import _residency
    from .pandas._patch import _positions
    values = _chunked(values)
    context = get_context()
    with _borrow_context(context):
        v, _ = _residency.acquire(context, values)
        try:
            col_h = context.chunked_sort_indices(v, ascending, nulls_first, _execution(context, execution))
        finally:
            context.release("chunked", v)
        return np.asarray(_positions(context, context.wrap_column(col_h)))
