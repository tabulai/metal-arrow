"""Patches pandas' Arrow-backed arrays so supported row operations run natively.

Patched entry points (pandas 2.2+ and 3.x):

- ``ArrowExtensionArray.take``: iloc/loc/reindex with positions, DataFrame
  boolean filtering (pandas turns the mask into positions) and the gather after
  sorting.
- ``ArrowExtensionArray.__getitem__`` with a NumPy Boolean mask: Series
  boolean filtering.
- ``ArrowExtensionArray.argsort``: Series and single-key DataFrame sorting.
- ``pandas.core.sorting.lexsort_indexer`` (and the name bound in
  ``pandas.core.frame``): multi-key DataFrame sorting.

Every patch checks its preconditions and otherwise calls the saved original,
so unsupported dtypes, options and small inputs keep PyArrow's exact behaviour.
"""
import threading

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .. import _ffi, _residency
from .._context import NativeError, get_context
from . import _routing as r

_originals = {}
_install_lock = threading.Lock()


# -- dtype guards ------------------------------------------------------------
def _fixed_width(t):
    return (pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_boolean(t)
            or pa.types.is_decimal(t) or pa.types.is_fixed_size_binary(t) or pa.types.is_null(t)
            or (pa.types.is_temporal(t) and not pa.types.is_interval(t)))


def _movable(t):
    """Types whose take/filter run on the native GPU route."""
    if isinstance(t, pa.ExtensionType):
        return False
    if pa.types.is_dictionary(t):
        return pa.types.is_integer(t.index_type)
    return _fixed_width(t)


def _sortable(t):
    """Types whose sort_indices run on the native GPU route."""
    if isinstance(t, pa.ExtensionType):
        return False
    return (pa.types.is_integer(t) or pa.types.is_boolean(t) or pa.types.is_decimal(t)
            or (pa.types.is_floating(t) and not pa.types.is_float16(t))
            or (pa.types.is_temporal(t) and not pa.types.is_interval(t)))


# -- routing helpers -----------------------------------------------------------
def _execution(context):
    if r.config.execution is not None:
        return r.config.execution
    return _ffi.GPU if context.metal else _ffi.CPU


def _borrow(context):
    borrow = getattr(context, "borrow", None)
    return borrow() if borrow is not None else context.lock


def _wrap_arrow_array(instance, pa_chunked):
    maker = getattr(instance, "_from_pyarrow_array", None)
    return maker(pa_chunked) if maker is not None else type(instance)(pa_chunked)


def _gate(op, rows, pa_type, type_check):
    """None when op should run natively, otherwise the fallback reason."""
    reason = r.fallback_reason(op, rows)
    if reason:
        return reason
    if not type_check(pa_type):
        return f"type {pa_type}"
    return None


def _run(op, native, fallback):
    """Run native(); on a native error fall back unless strict."""
    try:
        with r.bypass():
            result = native()
    except (NativeError, OSError) as error:
        if (isinstance(error, NativeError) and error.status == _ffi.EINVAL
                and str(error).endswith(": Arrow null count disagrees with bitmap")):
            # A writable bitmap can change after Arrow caches its null_count.
            # Only the original pandas operation can decide which representation
            # to use. Its nested take/filter calls must see the same inputs.
            with r.bypass():
                return _fallback(op, "changed Arrow validity bitmap", fallback)
        if r.config.strict:
            raise
        r.record(op, "fallback", f"native error: {error}")
        return fallback()
    r.record(op, "native")
    return result


def _fallback(op, reason, original):
    r.record(op, "fallback", reason)
    return original()


def _export(context, handle, pa_type):
    """Native chunked result -> pa.ChunkedArray, kept resident for later calls."""
    try:
        return _residency.export(context, handle, pa_type)
    finally:
        context.release("chunked", handle)


# -- patched methods -------------------------------------------------------------
def _take(self, indices, allow_fill=False, fill_value=None):
    original = lambda: _originals["take"](self, indices, allow_fill=allow_fill, fill_value=fill_value)
    data = self._pa_array
    n = len(data)
    reason = _gate("take", max(n, np.size(indices)), data.type, _movable)
    if reason:
        return _fallback("take", reason, original)
    indices_array = np.asanyarray(indices)
    if indices_array.ndim != 1 or indices_array.dtype.kind not in "iu" or n == 0:
        return _fallback("take", "indices shape/dtype", original)
    if indices_array.size == 0:
        return _fallback("take", "empty indices", original)
    low, high = indices_array.min(), indices_array.max()
    if high >= n:
        return original()  # raises pandas' IndexError
    mask = None
    if allow_fill:
        if low < 0:
            if low < -1:
                return original()  # raises pandas' ValueError
            from pandas import isna
            if not isna(fill_value):
                return _fallback("take", "non-null fill_value", original)
            mask = indices_array < 0
            indices_array = np.where(mask, 0, indices_array)
    elif low < 0:
        if low < -n:
            return original()  # PyArrow raises for out-of-range positions
        indices_array = np.where(indices_array < 0, indices_array + n, indices_array)

    def native():
        context = get_context()
        with _borrow(context):
            values, _ = _residency.acquire(context, data)
            positions = None
            try:
                array = pa.array(np.ascontiguousarray(indices_array, dtype=np.int64), mask=mask)
                positions, _ = context.import_chunked(pa.chunked_array([array]))
                handle = context.chunked_take(values, positions, _execution(context))
            finally:
                context.release("chunked", positions)
                context.release("chunked", values)
            return _wrap_arrow_array(self, _export(context, handle, data.type))

    return _run("take", native, original)


def _getitem(self, item):
    if not (isinstance(item, np.ndarray) and item.dtype == np.bool_ and item.ndim == 1):
        return _originals["getitem"](self, item)
    original = lambda: _originals["getitem"](self, item)
    data = self._pa_array
    if len(item) != len(data) or len(item) == 0:
        return original()
    reason = _gate("filter", len(data), data.type, _movable)
    if reason:
        return _fallback("filter", reason, original)

    def native():
        context = get_context()
        with _borrow(context):
            values, _ = _residency.acquire(context, data)
            selection = None
            try:
                selection, _ = context.import_chunked(pa.chunked_array([pa.array(item, type=pa.bool_())]))
                handle = context.chunked_filter(values, selection, _execution(context))
            finally:
                context.release("chunked", selection)
                context.release("chunked", values)
            return _wrap_arrow_array(self, _export(context, handle, data.type))

    return _run("filter", native, original)


def _argsort(self, *, ascending=True, kind="quicksort", na_position="last", **kwargs):
    original = lambda: _originals["argsort"](self, ascending=ascending, kind=kind, na_position=na_position,
                                             **kwargs)
    data = self._pa_array
    if na_position not in ("first", "last") or any(
        k not in ("axis", "order", "stable")
        or (k == "axis" and v not in (-1, 0, None))
        or (k == "order" and v is not None)
        for k, v in kwargs.items()
    ):
        return original()
    reason = _gate("argsort", len(data), data.type, _sortable)
    if reason:
        return _fallback("argsort", reason, original)

    def native():
        context = get_context()
        with _borrow(context):
            values, _ = _residency.acquire(context, data)
            try:
                column = context.chunked_sort_indices(values, bool(ascending), na_position == "first",
                                                      _execution(context))
            finally:
                context.release("chunked", values)
            return _positions(context, context.wrap_column(column))

    return _run("argsort", native, original)


def _positions(context, handle):
    """Native chunked uint64 sort permutation -> NumPy intp positions (consumes handle)."""
    try:
        positions = context.export_chunked(handle)
    finally:
        context.release("chunked", handle)
    return positions.to_numpy().astype(np.intp, copy=False)


def _mixed_zero_signs(column):
    """True when a float column holds both -0.0 and +0.0.

    pandas orders multi-key sorts through Categorical codes, whose categories
    come from Arrow hashing (-0.0 and +0.0 distinct) but must be unique under
    pandas' own engine (-0.0 == +0.0), so pandas raises ValueError there."""
    zeros = column.filter(pc.equal(column, pa.scalar(0, column.type)))
    if len(zeros) < 2:
        return False
    signs = np.signbit(zeros.to_numpy())
    return bool(signs.any()) and not bool(signs.all())


def _arrow_key(k):
    from pandas.core.arrays.arrow.array import ArrowExtensionArray
    from pandas.core.construction import extract_array
    values = extract_array(k, extract_numpy=False)
    return values._pa_array if isinstance(values, ArrowExtensionArray) else None


def _lexsort_indexer(keys, orders=None, na_position="last", key=None, codes_given=False):
    original = lambda: _originals["lexsort"](keys, orders=orders, na_position=na_position, key=key,
                                             codes_given=codes_given)
    if key is not None or codes_given or na_position not in ("first", "last") or not keys:
        return original()
    columns = [_arrow_key(k) for k in keys]
    if any(column is None for column in columns):
        return _fallback("lexsort", "non-Arrow key", original)
    rows = len(columns[0])
    if any(len(column) != rows for column in columns):
        return original()
    for column in columns:
        reason = _gate("lexsort", rows, column.type, _sortable)
        if reason:
            return _fallback("lexsort", reason, original)
        # pandas orders keys through Categorical codes; keep NaN and the
        # signed-zero pair (which makes pandas raise) on its path.
        if pa.types.is_floating(column.type):
            if pc.any(pc.is_nan(column)).as_py():
                return _fallback("lexsort", "float key with NaN", original)
            if _mixed_zero_signs(column):
                return _fallback("lexsort", "float key with -0.0 and +0.0", original)
    if isinstance(orders, bool):
        ascending = [orders] * len(columns)
    elif orders is None:
        ascending = [True] * len(columns)
    else:
        ascending = [bool(order) for order in orders]
        if len(ascending) != len(columns):
            return original()

    def native():
        context = get_context()
        with _borrow(context):
            handles = []
            try:
                for column in columns:
                    handles.append(_residency.acquire(context, column)[0])
                table = context.table_create(handles, rows)
            finally:
                for handle in handles:
                    context.release("chunked", handle)
            try:
                column = context.table_sort_indices(table, ascending, na_position == "first",
                                                    _execution(context))
            finally:
                context.release("table", table)
            return _positions(context, context.wrap_column(column))

    return _run("lexsort", native, original)


# -- installation ----------------------------------------------------------------
def _signatures_compatible(array, sorting):
    """Verify the 4 kept entry points match expected pandas 2.2+/3.x signatures."""
    import inspect

    signatures = (
        (array, "take", "pandas.core.arrays.arrow.array",
         "(self, indices, allow_fill=False, fill_value=None)"),
        (array, "__getitem__", "pandas.core.arrays.arrow.array", "(self, item)"),
        (array, "argsort", "pandas.core.arrays.arrow.array",
         "(self, *, ascending=True, kind='quicksort', na_position='last', **kwargs)"),
        (sorting, "lexsort_indexer", "pandas.core.sorting",
         "(keys, orders=None, na_position='last', key=None, codes_given=False)"),
    )
    for owner, name, module, expected in signatures:
        original = getattr(owner, name, None)
        if getattr(original, "__globals__", {}).get("__name__") != module:
            return False
        try:
            signature = inspect.signature(original, follow_wrapped=False)
            params = [p.replace(annotation=inspect.Parameter.empty) for p in signature.parameters.values()]
        except (TypeError, ValueError):
            return False
        if str(inspect.Signature(params)) != expected:
            return False
    return True


def install():
    """Install the patches once; enable/disable only flips config.enabled."""
    with _install_lock:
        if _originals:
            return
        import pandas.core.frame as frame
        import pandas.core.sorting as sorting
        from pandas.core.arrays.arrow.array import ArrowExtensionArray
        if not _signatures_compatible(ArrowExtensionArray, sorting):
            return
        _originals.update(take=ArrowExtensionArray.take, getitem=ArrowExtensionArray.__getitem__,
                          argsort=ArrowExtensionArray.argsort, lexsort=sorting.lexsort_indexer)
        ArrowExtensionArray.take = _take
        ArrowExtensionArray.__getitem__ = _getitem
        ArrowExtensionArray.argsort = _argsort
        sorting.lexsort_indexer = _lexsort_indexer
        if getattr(frame, "lexsort_indexer", None) is _originals["lexsort"]:
            frame.lexsort_indexer = _lexsort_indexer


def uninstall():
    """Restore pandas' original methods (only call when no other thread is using pandas)."""
    with _install_lock:
        if not _originals:
            return
        import pandas.core.frame as frame
        import pandas.core.sorting as sorting
        from pandas.core.arrays.arrow.array import ArrowExtensionArray
        ArrowExtensionArray.take = _originals["take"]
        ArrowExtensionArray.__getitem__ = _originals["getitem"]
        ArrowExtensionArray.argsort = _originals["argsort"]
        sorting.lexsort_indexer = _originals["lexsort"]
        if getattr(frame, "lexsort_indexer", None) is _lexsort_indexer:
            frame.lexsort_indexer = _originals["lexsort"]
        _originals.clear()
