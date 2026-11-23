"""metal-arrow: Arrow-compatible Metal execution on Apple Silicon.

Explicit operations on Arrow tables and arrays. ``metal_arrow.pandas``
routes eligible pandas operations and ``metal_arrow.polars.MetalEngine``
executes supported lazy Polars queries.
"""
# Resolve optional dependencies and native wrappers only when used. Keeping the
# package entry point light lets prepare_polars overlap its imports with native
# initialization without changing ordinary operation dispatch.
_EXPORTS = {
    "np": ("numpy", None), "pa": ("pyarrow", None),
    "_ffi": ("metal_arrow._ffi", None),
    "NativeError": ("metal_arrow._context", "NativeError"),
    "get_context": ("metal_arrow._context", "get_context"),
    "_execution": ("metal_arrow._context", "execution_route"),
    "filter_where": ("metal_arrow.relational", "filter_where"),
    "left_join_unique": ("metal_arrow.relational", "left_join_unique"),
    "group_sum": ("metal_arrow.relational", "group_sum"),
    "prepare_polars": ("metal_arrow._startup", "prepare_polars"),
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    module, attribute = _EXPORTS[name]
    value = import_module(module)
    if attribute is not None:
        value = getattr(value, attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | _EXPORTS.keys())

__version__ = "0.1.0.dev0"
__all__ = ["take", "filter", "sort_indices", "filter_where", "left_join_unique", "group_sum",
           "NativeError", "get_context", "__version__", "prepare_polars"]


def _chunked(values):
    import pyarrow as pa
    if isinstance(values, pa.ChunkedArray):
        return values
    if isinstance(values, pa.Array):
        return pa.chunked_array([values])
    return pa.chunked_array([pa.array(values)])


def take(values, indices, execution=None):
    """Arrow take: values[indices] with null indices producing nulls."""
    from . import _residency
    from ._context import get_context, execution_route as _execution
    values, indices = _chunked(values), _chunked(indices)
    context = get_context()
    with context.lock:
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
    from ._context import get_context, execution_route as _execution
    from . import _ffi
    values, mask = _chunked(values), _chunked(mask)
    context = get_context()
    with context.lock:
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
    from ._context import get_context, execution_route as _execution
    import numpy as np
    from .pandas._patch import _positions
    values = _chunked(values)
    context = get_context()
    with context.lock:
        v, _ = _residency.acquire(context, values)
        try:
            column = context.chunked_sort_indices(v, ascending, nulls_first, _execution(context, execution))
        finally:
            context.release("chunked", v)
        return np.asarray(_positions(context, context.wrap_column(column)))
