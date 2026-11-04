"""metal-arrow: Arrow-compatible Metal execution on Apple Silicon.

Explicit API over pa.ChunkedArray values (results are pa.ChunkedArray or
NumPy positions); ``metal_arrow.pandas`` provides transparent pandas routing.
"""
import numpy as np
import pyarrow as pa

from . import _ffi
from ._context import NativeError, get_context

__version__ = "0.1.0.dev0"
__all__ = ["take", "filter", "sort_indices", "NativeError", "get_context", "__version__"]

_EXECUTION = {"gpu": _ffi.GPU, "cpu": _ffi.CPU, "auto": _ffi.AUTO}


def _chunked(values):
    if isinstance(values, pa.ChunkedArray):
        return values
    if isinstance(values, pa.Array):
        return pa.chunked_array([values])
    return pa.chunked_array([pa.array(values)])


def _execution(context, execution):
    if execution is None:
        return _ffi.GPU if context.metal else _ffi.CPU
    return _EXECUTION[execution]


def take(values, indices, execution=None):
    """Arrow take: values[indices] with null indices producing nulls."""
    from . import _residency
    values, indices = _chunked(values), _chunked(indices)
    context = get_context()
    with context.lock:
        v, _ = _residency.acquire(context, values)
        i, _ = context.import_chunked(indices)
        try:
            out = context.chunked_take(v, i, _execution(context, execution))
        finally:
            context.release("chunked", i)
            context.release("chunked", v)
        try:
            return context.export_chunked(out, values.type)
        finally:
            context.release("chunked", out)


def filter(values, mask, null_selection="drop", execution=None):
    """Arrow filter with a Boolean mask; null mask entries drop or emit null."""
    from . import _residency
    values, mask = _chunked(values), _chunked(mask)
    context = get_context()
    with context.lock:
        v, _ = _residency.acquire(context, values)
        m, _ = context.import_chunked(mask)
        try:
            out = context.chunked_filter(v, m, _execution(context, execution),
                                         _ffi.DROP if null_selection == "drop" else _ffi.EMIT_NULL)
        finally:
            context.release("chunked", m)
            context.release("chunked", v)
        try:
            return context.export_chunked(out, values.type)
        finally:
            context.release("chunked", out)


def sort_indices(values, ascending=True, nulls_first=False, execution=None):
    """Stable sort permutation (PyArrow 20 null/NaN rules) as NumPy intp."""
    from . import _residency
    from .pandas._patch import _positions, _wrap_column
    values = _chunked(values)
    context = get_context()
    with context.lock:
        v, _ = _residency.acquire(context, values)
        try:
            column = context.chunked_sort_indices(v, ascending, nulls_first, _execution(context, execution))
        finally:
            context.release("chunked", v)
        return np.asarray(_positions(context, _wrap_column(context, column)))
