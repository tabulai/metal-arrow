"""Patches pandas so supported row operations run natively.

Selections run natively on Arrow-backed arrays. Sorting also runs natively on
pandas' default NumPy-backed integer, float, Boolean and datetime-like columns.

Patched entry points (pandas 2.2+ and 3.x):

- ``ArrowExtensionArray.take``: iloc/loc/reindex with positions, DataFrame
  boolean filtering (pandas turns the mask into positions) and the gather after
  sorting.
- ``ArrowExtensionArray.__getitem__`` with a NumPy Boolean mask: Series
  boolean filtering.
- ``ArrowExtensionArray.argsort``: Series and single-key DataFrame sorting.
- ``pandas.core.sorting.lexsort_indexer`` (and the name bound in
  ``pandas.core.frame``): multi-key DataFrame sorting, for Arrow-backed and
  NumPy-backed keys.
- ``pandas.core.sorting.nargsort`` (and the names pandas modules bound from
  it): single-key sorting of NumPy-backed, masked and datetime-like values.
  The native sort is stable, so rows with equal keys keep their original
  order for every ``kind``.

Accelerator mode (``install()``) adds hooks on private pandas internals, on
tested pandas versions only (ADR 0012):

- ``pandas.core.array_algos.take._take_nd_ndarray``: the gather behind
  ``take``, ``iloc``, Boolean filtering, reindexing and the reordering after a
  sort or merge, for NumPy-backed arrays. Large gathers run pandas' own kernel
  on slices of the positions in several threads.
- ``pandas.core.reshape.merge.get_join_indexers``: the key matching of
  ``merge`` and ``join``, for one integer or datetime key whose right values
  are unique, through the native lookup.
- ``pandas.core.algorithms.factorize``: the group codes of a sorted
  ``groupby``, for integer keys in a narrow range, by counting in several
  threads instead of hashing and sorting.

Every patch checks its preconditions and otherwise calls the saved original,
so unsupported dtypes, options and small inputs keep PyArrow's exact behaviour.
"""
import os
import sys
import threading
import time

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
    started = time.perf_counter()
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
        return _fallback(op, f"native error: {error}", fallback)
    r.record(op, "native", seconds=time.perf_counter() - started)
    return result


def _fallback(op, reason, original):
    """Run pandas' original, counted and timed as a call that stayed on pandas."""
    started = time.perf_counter()
    try:
        return original()
    finally:
        r.record(op, "fallback", reason, seconds=time.perf_counter() - started)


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


def _numpy_sort_key(values, mask=None):
    """A 1-D NumPy sort key as an Arrow array whose nulls are pandas' missing rows.

    Returns (array, None), or (None, reason) when pandas must sort it. `mask`
    marks the missing rows of a masked or datetime-like array, as pandas passes
    it to nargsort. In a plain float array NaN is missing, as it is for pandas.
    """
    dtype = values.dtype
    if values.ndim != 1 or not dtype.isnative:
        return None, f"type {dtype}"
    if dtype.kind in "mM":
        if mask is None:
            mask = np.isnat(values)
        values = values.view("i8")
    elif dtype.type in (np.float32, np.float64):
        nan = np.isnan(values)
        if mask is None:
            mask = nan
        elif nan.any() and not mask[nan].all():
            # Beside a mask, NaN is a value that NumPy orders after the numbers.
            return None, "float key with NaN beside a mask"
    elif dtype.kind not in "iub":
        return None, f"type {dtype}"
    if mask is not None and not mask.any():
        mask = None
    return pa.chunked_array([pa.array(values, mask=mask)]), None


def _key_values(k):
    """What holds a lexsort key: (Arrow column, True), (NumPy array, False) or (None, reason)."""
    from pandas.core.arrays.arrow.array import ArrowExtensionArray
    from pandas.core.construction import extract_array
    values = extract_array(k, extract_numpy=True)
    if isinstance(values, ArrowExtensionArray):
        return values._pa_array, True
    if isinstance(values, np.ndarray):
        return values, False
    # DatetimeArray and TimedeltaArray keep their instants in _ndarray.
    backing = getattr(values, "_ndarray", None)
    if isinstance(backing, np.ndarray) and backing.dtype.kind in "mM":
        return backing, False
    return None, f"type {getattr(values, 'dtype', type(values).__name__)}"


_KEY_SAMPLE = 1024


def _many_distinct(values):
    """True when nearly every value in a strided sample of a NumPy key is distinct.

    pandas sorts several keys through per-key categories. That is fast while
    every key has few distinct values, where it beats the native sort below a
    few million rows, and many times slower once one key has tens of thousands.
    1,000 distinct values among 1,024 sampled correspond to about 20,000 in the
    whole key.
    """
    sample = values[::max(len(values) // _KEY_SAMPLE, 1)][:_KEY_SAMPLE]
    return len(np.unique(sample)) * 128 >= len(sample) * 125


def _lexsort_indexer(keys, orders=None, na_position="last", key=None, codes_given=False):
    original = lambda: _originals["lexsort"](keys, orders=orders, na_position=na_position, key=key,
                                             codes_given=codes_given)
    if key is not None or codes_given or na_position not in ("first", "last") or not keys:
        return original()
    held = [_key_values(k) for k in keys]
    from_arrow = [source is True for _, source in held]
    op = "lexsort" if all(from_arrow) else "numpy_lexsort"
    rows = next((len(values) for values, _ in held if values is not None), 0)
    reason = r.fallback_reason(op, rows)
    if reason:
        return _fallback(op, reason, original)
    # A zero threshold asks for every supported sort to run natively.
    if op == "numpy_lexsort" and r.config.min_rows[op] > 0 and not any(
            _many_distinct(values) for (values, _), arrow_backed in zip(held, from_arrow)
            if values is not None and not arrow_backed):
        return _fallback(op, "few distinct key values", original)
    columns = []
    for (values, source), arrow_backed in zip(held, from_arrow):
        if values is None:
            return _fallback(op, source, original)
        if len(values) != rows:
            return original()
        column, reason = (values, None) if arrow_backed else _numpy_sort_key(values)
        if column is None:
            return _fallback(op, reason, original)
        if not _sortable(column.type):
            return _fallback(op, f"type {column.type}", original)
        # pandas orders keys through Categorical codes. For Arrow-backed floats
        # keep NaN and the signed-zero pair (which makes pandas raise) on its
        # path. In a NumPy-backed key NaN is missing and the zeros are equal.
        if arrow_backed and pa.types.is_floating(column.type):
            if pc.any(pc.is_nan(column)).as_py():
                return _fallback(op, "float key with NaN", original)
            if _mixed_zero_signs(column):
                return _fallback(op, "float key with -0.0 and +0.0", original)
        columns.append(column)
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
                for column, arrow_backed in zip(columns, from_arrow):
                    # Only pandas' own Arrow arrays outlive the call, so only
                    # they are worth keeping resident.
                    handles.append((_residency.acquire(context, column) if arrow_backed
                                    else context.import_chunked(column))[0])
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

    return _run(op, native, original)


_SORT_KINDS = (None, "quicksort", "mergesort", "heapsort", "stable")


def _nargsort(items, kind="quicksort", ascending=True, na_position="last", key=None, mask=None):
    original = lambda: _originals["nargsort"](items, kind=kind, ascending=ascending, na_position=na_position,
                                              key=key, mask=mask)
    from pandas.core.dtypes.generic import ABCMultiIndex, ABCRangeIndex
    if isinstance(items, (ABCRangeIndex, ABCMultiIndex)):
        return original()
    values = items if isinstance(items, np.ndarray) else getattr(items, "_values", None)
    # Extension arrays reach their own argsort, which comes back here with the
    # NumPy values and a mask for masked and datetime-like arrays.
    if (key is not None or not isinstance(values, np.ndarray) or values.ndim != 1 or len(values) == 0
            or na_position not in ("first", "last") or kind not in _SORT_KINDS
            or not isinstance(ascending, (bool, np.bool_))
            or (mask is not None and (not isinstance(mask, np.ndarray) or mask.shape != values.shape
                                      or mask.dtype != np.bool_))):
        return original()
    reason = r.fallback_reason("numpy_argsort", len(values))
    if reason:
        return _fallback("numpy_argsort", reason, original)
    column, reason = _numpy_sort_key(values, mask)
    if column is None:
        return _fallback("numpy_argsort", reason, original)

    def native():
        context = get_context()
        with _borrow(context):
            handle = None
            try:
                handle, _ = context.import_chunked(column)
                positions = context.chunked_sort_indices(handle, bool(ascending), na_position == "first",
                                                         _execution(context))
            finally:
                context.release("chunked", handle)
            return _positions(context, context.wrap_column(positions))

    return _run("numpy_argsort", native, original)


# -- accelerator mode: gathers on NumPy-backed arrays (ADR 0012) -------------------
_TESTED_PANDAS = ("3.0.",)  # releases the private hooks below were verified against
_GATHER_KERNELS = {1: "i1", 2: "i2", 4: "i4", 8: "i8"}
_gather_pool = None


def _gather_workers():
    # Gathers are bound by memory, and efficiency cores slow them down.
    return max(1, min(16, (os.cpu_count() or 1) * 3 // 4))


def _pool():
    global _gather_pool
    if _gather_pool is None:
        with _install_lock:
            if _gather_pool is None:
                from concurrent.futures import ThreadPoolExecutor
                _gather_pool = ThreadPoolExecutor(_gather_workers(), thread_name_prefix="metal-arrow-gather")
    return _gather_pool


def _forget_pool():
    global _gather_pool
    _gather_pool = None  # its threads do not exist in a forked child


os.register_at_fork(after_in_child=_forget_pool)


# Fewest rows worth handing to another thread in the merge and group-key
# passes. Below it the hand-off costs more than the thread saves.
_THREAD_ROWS = 1 << 17


def _split(count, least=1):
    """`count` items as consecutive spans, one per thread, each at least `least` long."""
    step = max(-(-count // _gather_workers()), least)
    return [(start, min(start + step, count)) for start in range(0, count, step)]


def _spread(work, spans):
    """work(span) for every span, on the pool's threads when there are several."""
    if len(spans) == 1:
        return [work(spans[0])]
    return list(_pool().map(work, spans))


def _take_nd_ndarray(arr, indexer, axis, fill_value, allow_fill):
    """pandas' gather for NumPy arrays, run on slices of the positions in several threads.

    Each thread calls pandas' own kernel, which releases the interpreter lock,
    so the gathered values are exactly pandas'. Without missing positions the
    kernel runs on same-width integers. With them pandas' own fill runs on each
    slice, and the result has the dtype pandas promotes to. Small gathers stay
    on pandas' single call.
    """
    original = _originals["numpy_take"]
    config = r.config
    if (indexer is None or not config.enabled or "numpy_take" not in config.operations
            or type(arr) is not np.ndarray or arr.ndim not in (1, 2) or axis != arr.ndim - 1
            or type(indexer) is not np.ndarray or indexer.dtype != np.intp or indexer.ndim != 1):
        return original(arr, indexer, axis, fill_value, allow_fill)
    count, columns = len(indexer), (arr.shape[0] if arr.ndim == 2 else 1)
    dtype = arr.dtype
    if (count * columns < config.min_rows["numpy_take"] or count == 0 or dtype.kind not in "biufcmM"
            or dtype.itemsize not in _GATHER_KERNELS or not dtype.isnative):
        return original(arr, indexer, axis, fill_value, allow_fill)
    call = lambda: original(arr, indexer, axis, fill_value, allow_fill)
    pool, spans = _pool(), _split(count)
    # -1 asks pandas to fill a missing row, which can change the result dtype.
    fills = allow_fill and any(pool.map(lambda span: bool(indexer[span[0]:span[1]].min() < 0), spans))
    if fills:
        from pandas.core.dtypes.cast import maybe_promote
        filled_dtype, _ = maybe_promote(dtype, fill_value)
        if filled_dtype.hasobject:
            return _fallback("numpy_take", "missing positions fill to object", call)
        # Each thread lets pandas fill its slice. A slice with no missing row
        # comes back in the source dtype and is cast on assignment, as pandas
        # casts every value when it fills.
        kernel, source, fill, out_dtype = None, arr, (fill_value, True), filled_dtype
    else:
        kernel = _GATHER_KERNELS[dtype.itemsize]
        source, fill, out_dtype = arr.view(kernel), (0, False), dtype

    def gather():
        if arr.ndim == 1:
            out = np.empty(count, dtype=out_dtype)
            target = out.view(kernel) if kernel else out

            def work(span):
                target[span[0]:span[1]] = original(source, indexer[span[0]:span[1]], 0, *fill)

            list(pool.map(work, spans))
            return out
        if columns > 1 and arr.flags.f_contiguous:
            # pandas gathers such a block through its transpose and returns the transpose.
            flipped = np.empty((count, columns), dtype=out_dtype)
            target, rows = (flipped.view(kernel) if kernel else flipped), source.T

            def work(span):
                target[span[0]:span[1]] = original(rows, indexer[span[0]:span[1]], 0, *fill)

            list(pool.map(work, spans))
            return flipped.T
        out = np.empty((columns, count), dtype=out_dtype)
        target = out.view(kernel) if kernel else out

        def work(task):
            row, (start, stop) = task
            target[row, start:stop] = original(source[row], indexer[start:stop], 0, *fill)

        list(pool.map(work, [(row, span) for row in range(columns) for span in spans]))
        return out

    return _run("numpy_take", gather, call)


# -- accelerator mode: merge key matching (ADR 0012) --------------------------------
def _join_key(values):
    """A merge key as int64 values, or None when pandas must match it."""
    from pandas.core.construction import extract_array
    values = extract_array(values, extract_numpy=True)
    if type(values) is not np.ndarray:
        # DatetimeArray and TimedeltaArray keep their instants in _ndarray.
        values = getattr(values, "_ndarray", None)
        if type(values) is not np.ndarray or values.dtype.kind not in "mM":
            return None
    dtype = values.dtype
    if values.ndim != 1 or not dtype.isnative:
        return None
    if dtype.kind in "mM":
        return values.view("i8")
    if dtype.kind == "i" or (dtype.kind == "u" and dtype.itemsize < 8):
        return values if dtype == np.int64 else values.astype(np.int64)
    return None


def _same_sorted_keys(left, right):
    """True when both sides probably hold the same increasing keys.

    pandas recognizes such keys and joins them without matching anything. A
    strided sample decides here. When it is wrong pandas still joins the keys,
    only more slowly than the native lookup would.
    """
    if len(left) != len(right):
        return False
    step = max(len(left) // _KEY_SAMPLE, 1)
    ours, theirs = left[::step], right[::step]
    return bool(left[-1] == right[-1] and np.array_equal(ours, theirs) and (ours[1:] > ours[:-1]).all())


def _matched_rows(found):
    """(left positions, right positions) of the rows whose key was found, or None when all were.

    `found` holds, for every left row, its position on the right or -1.
    """
    spans = _split(len(found), _THREAD_ROWS)
    if min(_spread(lambda span: int(found[span[0]:span[1]].min()), spans)) >= 0:
        return None
    kept = _spread(lambda span: np.flatnonzero(found[span[0]:span[1]] >= 0), spans)
    firsts = [sum(len(piece) for piece in kept[:index]) for index in range(len(kept) + 1)]
    left, right = np.empty(firsts[-1], dtype=np.intp), np.empty(firsts[-1], dtype=np.intp)

    def fill(index):
        (start, stop), piece = spans[index], kept[index]
        np.add(piece, start, out=left[firsts[index]:firsts[index + 1]])
        right[firsts[index]:firsts[index + 1]] = found[start:stop][piece]

    _spread(fill, range(len(spans)))
    return left, right


def _get_join_indexers(left_keys, right_keys, sort=False, how="inner"):
    """pandas' join positions for one integer or datetime key whose right values are unique.

    The native lookup returns, for every left row in order, the position of its
    key on the right or -1. That is pandas' left join, and its inner join once
    the unmatched rows are dropped. Right keys that repeat go back to pandas.
    """
    original = lambda: _originals["numpy_join"](left_keys, right_keys, sort=sort, how=how)
    config = r.config
    if (not config.enabled or "numpy_join" not in config.operations or sort or how not in ("inner", "left")
            or len(left_keys) != 1 or len(right_keys) != 1 or r.active()):
        return original()
    left_rows, right_rows = len(left_keys[0]), len(right_keys[0])
    if not left_rows or not right_rows or left_rows + right_rows < config.min_rows["numpy_join"]:
        return original()
    if getattr(left_keys[0], "dtype", None) != getattr(right_keys[0], "dtype", None):
        # pandas converts keys of different types before it compares them.
        return _fallback("numpy_join", "key types differ", original)
    left, right = _join_key(left_keys[0]), _join_key(right_keys[0])
    if left is None or right is None:
        return _fallback("numpy_join", f"key type {getattr(left_keys[0], 'dtype', type(left_keys[0]).__name__)}",
                         original)
    if _same_sorted_keys(left, right):
        return _fallback("numpy_join", "same sorted keys on both sides", original)
    started = time.perf_counter()
    try:
        with r.bypass():
            from pandas._libs.lib import is_range_indexer

            from .. import _join
            context = get_context()
            with _borrow(context):
                found = _join._lookup(context, pa.chunked_array([pa.array(left)]),
                                      pa.chunked_array([pa.array(right)]), _execution(context))
            # For every left row its position on the right, or -1.
            found = np.frombuffer(found.buffers()[1], dtype=np.intp, count=len(found), offset=found.offset * 8)
            kept = _matched_rows(found) if how == "inner" else None
            if kept is not None:
                left_indexer, right_indexer = kept
            else:
                # pandas gets its own writable copy.
                left_indexer, right_indexer = None, np.empty(left_rows, dtype=np.intp)

                def copy(span):
                    right_indexer[span[0]:span[1]] = found[span[0]:span[1]]

                _spread(copy, _split(left_rows, _THREAD_ROWS))
            if is_range_indexer(right_indexer, right_rows):
                right_indexer = None
    except NativeError as error:
        if error.status == _ffi.ENOTSUP:
            return _fallback("numpy_join", "right keys repeat", original)
        if config.strict:
            raise
        return _fallback("numpy_join", f"native error: {error}", original)
    r.record("numpy_join", "native", seconds=time.perf_counter() - started)
    return left_indexer, right_indexer


# -- accelerator mode: group keys (ADR 0012) -----------------------------------------
# Rows a thread encodes at a time. The threads take turns at the interpreter
# work around each block, so smaller blocks make them wait for one another.
_KEY_BLOCK = 1 << 18
_TABLE_PIECE = 1 << 18  # entries of the value table worth a thread of their own
_INT32_MAX = np.iinfo(np.int32).max


def _factorize(values, sort=False, use_na_sentinel=True, size_hint=None):
    """pandas' sorted factorize for integer keys that lie in a narrow range.

    A group-by turns each key into codes that index its sorted distinct values.
    pandas hashes the key and then sorts what it found. When the values span no
    more than twice the row count, a table with one entry per possible value
    gives the same codes and distinct values without hashing or sorting: mark
    the values that occur, number the marked entries in order, and look every
    row's value up. Each pass runs in several threads.
    """
    original = _originals["numpy_factorize"]
    config = r.config
    if (not sort or type(values) is not np.ndarray or values.ndim != 1 or not config.enabled
            or "numpy_factorize" not in config.operations or len(values) < max(config.min_rows["numpy_factorize"], 1)):
        return original(values, sort=sort, use_na_sentinel=use_na_sentinel, size_hint=size_hint)
    dtype = values.dtype
    if not dtype.isnative or not (dtype.kind == "i" or (dtype.kind == "u" and dtype.itemsize < 8)):
        return original(values, sort=sort, use_na_sentinel=use_na_sentinel, size_hint=size_hint)
    call = lambda: original(values, sort=sort, use_na_sentinel=use_na_sentinel, size_hint=size_hint)
    count = len(values)
    spans = _split(count, _THREAD_ROWS)
    bounds = _spread(lambda span: (int(values[span[0]:span[1]].min()), int(values[span[0]:span[1]].max())), spans)
    low, high = min(bound[0] for bound in bounds), max(bound[1] for bound in bounds)
    extent = high - low + 1
    if extent > 2 * count:
        return _fallback("numpy_factorize", "key range too wide", call)

    def encode():
        present = np.zeros(extent, dtype=np.bool_)
        if low == 0 and dtype == np.intp:
            entries = lambda start, stop: values[start:stop]
        else:
            entries = lambda start, stop: np.subtract(values[start:stop], low, dtype=np.intp)

        def mark(span):
            for start in range(span[0], span[1], _KEY_BLOCK):
                at = entries(start, min(start + _KEY_BLOCK, span[1]))
                # Reading first keeps the threads from contending for entries
                # that are already marked. Two threads may still mark the same
                # entry; both write True.
                seen = present[at]
                if not seen.all():
                    present[at[~seen]] = True

        _spread(mark, spans)
        pieces = _split(extent, _TABLE_PIECE)
        found = _spread(lambda piece: int(np.count_nonzero(present[piece[0]:piece[1]])), pieces)
        firsts = [sum(found[:index]) for index in range(len(found) + 1)]
        uniques = np.empty(firsts[-1], dtype=dtype)
        # rank[value - low] is the code of a value that occurs.
        rank = np.empty(extent, dtype=np.int32 if firsts[-1] <= _INT32_MAX else np.intp)

        def number(index):
            start, stop = pieces[index]
            np.cumsum(present[start:stop], dtype=rank.dtype, out=rank[start:stop])
            rank[start:stop] += firsts[index] - 1
            uniques[firsts[index]:firsts[index + 1]] = np.flatnonzero(present[start:stop]) + (start + low)

        _spread(number, range(len(pieces)))
        codes = np.empty(count, dtype=np.intp)

        def look_up(span):
            for start in range(span[0], span[1], _KEY_BLOCK):
                stop = min(start + _KEY_BLOCK, span[1])
                codes[start:stop] = rank[entries(start, stop)]

        _spread(look_up, spans)
        return codes, uniques

    return _run("numpy_factorize", encode, call)


# -- installation ----------------------------------------------------------------
def _signatures_compatible(array, sorting):
    """Verify the 4 kept entry points match expected pandas 2.2+/3.x signatures."""
    signatures = (
        (array, "take", "pandas.core.arrays.arrow.array",
         "(self, indices, allow_fill=False, fill_value=None)"),
        (array, "__getitem__", "pandas.core.arrays.arrow.array", "(self, item)"),
        (array, "argsort", "pandas.core.arrays.arrow.array",
         "(self, *, ascending=True, kind='quicksort', na_position='last', **kwargs)"),
        (sorting, "lexsort_indexer", "pandas.core.sorting",
         "(keys, orders=None, na_position='last', key=None, codes_given=False)"),
    )
    return all(_signature_is(owner, name, module, expected) for owner, name, module, expected in signatures)


def _signature_is(owner, name, module, expected):
    import inspect

    original = getattr(owner, name, None)
    if getattr(original, "__globals__", {}).get("__name__") != module:
        return False
    try:
        signature = inspect.signature(original, follow_wrapped=False)
        params = [p.replace(annotation=inspect.Parameter.empty) for p in signature.parameters.values()]
    except (TypeError, ValueError):
        return False
    return str(inspect.Signature(params)) == expected


def _rebind(name, old, new):
    """Point every loaded pandas module that imported `old` under `name` at `new`."""
    for module_name, module in list(sys.modules.items()):
        if (module is not None and (module_name == "pandas" or module_name.startswith("pandas."))
                and getattr(module, name, None) is old):
            setattr(module, name, new)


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
        # pandas modules call nargsort through the names they imported.
        if _signature_is(sorting, "nargsort", "pandas.core.sorting",
                         "(items, kind='quicksort', ascending=True, na_position='last', key=None, mask=None)"):
            _originals["nargsort"] = sorting.nargsort
            _rebind("nargsort", sorting.nargsort, _nargsort)


def install_accelerator():
    """Install the hooks only accelerator mode uses, on a tested pandas version (ADR 0012)."""
    with _install_lock:
        if not _originals or "numpy_take" in _originals:
            return
        import pandas
        import pandas.core.array_algos.take as take
        if not pandas.__version__.startswith(_TESTED_PANDAS):
            return
        if _signature_is(take, "_take_nd_ndarray", "pandas.core.array_algos.take",
                         "(arr, indexer, axis, fill_value, allow_fill)"):
            _originals["numpy_take"] = take._take_nd_ndarray
            take._take_nd_ndarray = _take_nd_ndarray
        import pandas.core.reshape.merge as merge
        if _signature_is(merge, "get_join_indexers", "pandas.core.reshape.merge",
                         "(left_keys, right_keys, sort=False, how='inner')"):
            _originals["numpy_join"] = merge.get_join_indexers
            _rebind("get_join_indexers", merge.get_join_indexers, _get_join_indexers)
        import pandas.core.algorithms as algorithms
        if _signature_is(algorithms, "factorize", "pandas.core.algorithms",
                         "(values, sort=False, use_na_sentinel=True, size_hint=None)"):
            _originals["numpy_factorize"] = algorithms.factorize
            _rebind("factorize", algorithms.factorize, _factorize)


def accelerator_operations():
    """The accelerator-mode operations whose hooks are in place."""
    return [op for op in r.ACCELERATOR_OPERATIONS if op in _originals]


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
        if "nargsort" in _originals:
            _rebind("nargsort", _nargsort, _originals["nargsort"])
        if "numpy_take" in _originals:
            import pandas.core.array_algos.take as take
            take._take_nd_ndarray = _originals["numpy_take"]
        if "numpy_join" in _originals:
            _rebind("get_join_indexers", _get_join_indexers, _originals["numpy_join"])
        if "numpy_factorize" in _originals:
            _rebind("factorize", _factorize, _originals["numpy_factorize"])
        _originals.clear()
