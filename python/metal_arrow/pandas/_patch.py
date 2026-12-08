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
  on tiles of the block, one per thread.
- ``pandas.core.reshape.merge.get_join_indexers``: the key matching of
  ``merge`` on one integer or datetime column whose right values are unique,
  through the native lookup. pandas does not call it for a left join on the
  right frame's index, which ``DataFrame.join`` does by default, or for a join
  of two indexes.
- ``pandas.core.algorithms.factorize``: the group codes of a sorted
  ``groupby``, for integer keys in a narrow range, by counting in several
  threads instead of hashing and sorting.

Every patch checks its preconditions and otherwise calls the saved original,
so unsupported dtypes, options and small inputs keep PyArrow's exact behaviour.
The originals stay saved after ``uninstall()``, so a patched function that
code bound to a name while it was installed still runs pandas' original.
"""
import itertools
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

_originals = {}  # name -> pandas' function, kept after uninstall() for names bound while installed
_installed = set()  # names whose patch is in place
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


class _Declined(Exception):
    """Raised inside a native route when pandas must run the call after all."""


class _PoolClosed(_Declined):
    """The thread pool takes no more work: the interpreter is shutting down."""

    def __init__(self):
        super().__init__("thread pool shut down")


def _run(op, native, fallback):
    """Run native(); on a native error fall back unless strict.

    native() raises _Declined when it finds that pandas must run the call,
    for example when the interpreter is shutting down and the thread pool
    takes no more work. That falls back in strict mode as well."""
    started = time.perf_counter()
    try:
        with r.bypass():
            result = native()
    except _Declined as declined:
        return _fallback(op, str(declined), fallback)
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
    # A short indexer does little gather work, even if importing the source is expensive.
    reason = _gate("take", np.size(indices), data.type, _movable)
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


def _numpy_sortable(values):
    dtype = values.dtype
    return (values.ndim == 1 and dtype.isnative
            and (dtype.kind in "iubmM" or dtype.type in (np.float32, np.float64)))


def _numpy_sort_key(values, mask=None):
    """A 1-D NumPy sort key as an Arrow array whose nulls are pandas' missing rows.

    Returns (array, None), or (None, reason) when pandas must sort it. `mask`
    marks the missing rows of a masked or datetime-like array, as pandas passes
    it to nargsort. In a plain float array NaN is missing, as it is for pandas.
    """
    dtype = values.dtype
    if not _numpy_sortable(values):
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
    # np.unique sorts its sample. pandas can order mixed object keys (e.g. ints
    # and strings) that NumPy cannot compare, so check all key types first.
    for values, source in held:
        if values is None:
            return _fallback(op, source, original)
        if source is False and not _numpy_sortable(values):
            return _fallback(op, f"type {values.dtype}", original)
    # A zero threshold asks for every supported sort to run natively.
    if op == "numpy_lexsort" and r.config.min_rows[op] > 0 and not any(
            _many_distinct(values) for values, arrow_backed in held if not arrow_backed):
        return _fallback(op, "few distinct key values", original)
    columns = []
    for values, arrow_backed in held:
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
# Least work, in gathered elements, worth a thread of its own. Waking a
# thread and handing it a tile has a fixed cost, and the threads contend for
# the pages of the new result. On the M1 Ultra, tiles of 65,536 elements made
# 600,000-element gathers from wide frames slower than pandas' single call,
# and tiles of 262,144 gained less on tall frames than 131,072 did.
_GATHER_TASK = 1 << 17
# Fewest positions in a tile of a block with several columns before the block
# is split by columns as well: a thread walks its columns with its positions
# in cache.
_GATHER_SPAN = 1 << 12
# A Fortran-ordered block gathers each position as one contiguous row of its
# transpose, which pandas copies at memory speed when the row is wide. A
# position counts as at most this many elements of work, so that short,
# very wide blocks (64 rows of 10,000 columns) stay on pandas' single call.
_ROW_WEIGHT = 1 << 10
# A fill that changes the dtype runs pandas' one-dimensional kernel once per
# column of a tile, and the threads take turns at the interpreter lock between
# calls. Short calls made such fills up to four times slower than pandas'
# single call on the M1 Ultra. A block of several columns therefore needs this
# many positions, and its tiles span at least _FILL_SPAN of them.
_FILL_ROWS = 1 << 15
_FILL_SPAN = 1 << 16
_gather_pool = None
_take_kernel = None  # pandas' kernel lookup, pandas.core.array_algos.take._get_take_nd_function
_kernels_1d = frozenset()  # (source dtype, result dtype) pairs pandas gathers with a 1-D kernel of its own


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


def _after_fork_in_child():
    global _install_lock
    _forget_pool()
    # Another thread may have held the lock when the process forked.
    _install_lock = threading.Lock()


os.register_at_fork(after_in_child=_after_fork_in_child)


# Fewest rows worth handing to another thread in the merge and group-key
# passes. Below it the hand-off costs more than the thread saves.
_THREAD_ROWS = 1 << 17


def _split(count, least=1):
    """`count` items as consecutive spans, one per thread, each at least `least` long."""
    step = max(-(-count // _gather_workers()), least)
    return [(start, min(start + step, count)) for start in range(0, count, step)]


def _cut(total, parts):
    """[0, total) as `parts` consecutive ranges of nearly equal length."""
    return [(total * part // parts, total * (part + 1) // parts) for part in range(parts)]


def _spread(work, items):
    """[work(item) for item in items], shared by the calling thread and the pool's threads.

    Every thread takes the next item until none is left, the calling thread
    included, and the calling thread then waits only for items that another
    thread has started. On a busy machine, where the pool's threads may start
    late, it therefore does the work itself rather than wait for them. When
    the pool takes no work at all, as during interpreter shutdown (atexit
    handlers, threads still running after the main thread ended), it raises
    _PoolClosed, so that the caller falls back to pandas.
    """
    items = list(items)
    count = len(items)
    if count <= 1:
        return [work(item) for item in items]
    results, errors = [None] * count, []
    claims, finished = itertools.count(), itertools.count(1)  # next() is atomic under the GIL
    done = threading.Event()

    def drain():
        for index in claims:
            if index >= count:
                return
            try:
                results[index] = work(items[index])
            except Exception as error:  # raised in the calling thread below
                errors.append(error)
            finally:
                if next(finished) == count:
                    done.set()

    helpers = 0
    try:
        pool = _pool()
        for _ in range(min(count, _gather_workers()) - 1):
            pool.submit(drain)
            helpers += 1
    except RuntimeError as error:
        if not helpers:
            raise _PoolClosed() from error
    drain()
    done.wait()
    if errors:
        raise errors[0]
    return results


def _gather_tiles(count, columns, transposed, span=None):
    """How a gather of `count` positions from `columns` columns splits between threads.

    Returns one ((first column, end column), (first position, end position))
    tile per thread, or None when the gather is too small for two threads.
    A block with several columns in C order is split into spans of positions
    while they stay long, then into bands of columns as well. A wide, short
    block is therefore split by columns, and each thread makes one call of
    pandas' kernel whatever the block's width. One-dimensional arrays and
    Fortran-ordered blocks are split into spans of positions. `span` is the
    fewest positions a span of a block with several columns gets
    (_GATHER_SPAN by default).
    """
    work = count * (min(columns, _ROW_WEIGHT) if transposed else columns)
    tasks = min(_gather_workers(), work // _GATHER_TASK)
    if transposed or columns == 1:
        spans, bands = min(tasks, count), 1
    else:
        spans = max(min(tasks, count // (span or _GATHER_SPAN)), 1)
        bands = max(min(columns, tasks // spans), 1)
    if spans * bands < 2:
        return None
    return [(band, span) for band in _cut(columns, bands) for span in _cut(count, spans)]


def _any_negative(indexer):
    """True when the positions hold -1, which asks pandas to fill a missing row."""
    if len(indexer) < 2 * _THREAD_ROWS:
        return bool(indexer.min() < 0)
    return min(_spread(lambda span: int(indexer[span[0]:span[1]].min()), _split(len(indexer), _THREAD_ROWS))) < 0


def _take_nd_ndarray(arr, indexer, axis, fill_value, allow_fill):
    """pandas' gather for NumPy arrays, run on tiles of the block in several threads.

    Each thread runs pandas' own kernel once for its tile, a span of the
    positions in a band of the block's columns, and the kernel writes straight
    into the result. Without missing positions the kernel copies same-width
    integers. With missing positions (-1) it fills them as pandas does: with
    pandas' kernel for the source dtype when the fill keeps the dtype, and with
    its one-dimensional kernel row by row when the fill changes it (NaN for
    integers), because its two-dimensional kernels hold the interpreter lock
    then. Gathers too small to split and fills that pandas runs another way
    stay on pandas' single call.
    """
    original = _originals["numpy_take"]
    config = r.config
    if (indexer is None or "numpy_take" not in _installed or not r.routing()
            or "numpy_take" not in config.operations
            or type(arr) is not np.ndarray or arr.ndim not in (1, 2) or axis != arr.ndim - 1
            or type(indexer) is not np.ndarray or indexer.dtype != np.intp or indexer.ndim != 1):
        return original(arr, indexer, axis, fill_value, allow_fill)
    count, columns = len(indexer), (arr.shape[0] if arr.ndim == 2 else 1)
    dtype = arr.dtype
    if (count * columns < config.min_rows["numpy_take"] or count == 0 or dtype.kind not in "biufcmM"
            or dtype.itemsize not in _GATHER_KERNELS or not dtype.isnative):
        return original(arr, indexer, axis, fill_value, allow_fill)
    call = lambda: original(arr, indexer, axis, fill_value, allow_fill)
    # pandas gathers a Fortran-ordered block through its transpose and returns the transpose.
    transposed = columns > 1 and arr.flags.f_contiguous
    # The fill is decided first: when pandas must run the call, deciding that
    # costs less than splitting the work.
    out_dtype, fill, missing = dtype, 0, False
    if allow_fill:
        try:
            missing = _any_negative(indexer)
        except _PoolClosed as closed:
            return _fallback("numpy_take", str(closed), call)
        if missing:
            from pandas.core.dtypes.cast import maybe_promote
            out_dtype, fill = maybe_promote(dtype, fill_value)
            if out_dtype.hasobject:
                return _fallback("numpy_take", "missing positions fill to object", call)
            if out_dtype != dtype and (transposed or (columns > 1 and count < _FILL_ROWS)
                                       or (dtype.name, out_dtype.name) not in _kernels_1d):
                return _fallback("numpy_take", f"missing positions turn {dtype.name} into {out_dtype.name}", call)
    promote = out_dtype != dtype
    tiles = _gather_tiles(count, columns, transposed, _FILL_SPAN if promote else None)
    if tiles is None:
        return _fallback("numpy_take", "too small to split between threads", call)

    def gather():
        # Without missing positions the kernel copies same-width integers.
        values = arr if missing else arr.view(_GATHER_KERNELS[dtype.itemsize])
        if transposed:
            out = np.empty((count, columns), dtype=out_dtype)
            values = values.T
        else:
            out = np.empty((columns, count) if arr.ndim == 2 else count, dtype=out_dtype)
        target = out.view(values.dtype) if out_dtype == dtype else out
        one = _take_kernel(1, values.dtype, target.dtype)
        two = _take_kernel(2, values.dtype, target.dtype, axis=0 if transposed else 1)

        def work(tile):
            (first, end), (start, stop) = tile
            positions = indexer[start:stop]
            if transposed:
                two(values, positions, target[start:stop], fill)
            elif arr.ndim == 1:
                one(values, positions, target[start:stop], fill)
            elif end - first == 1 or promote:
                for row in range(first, end):
                    one(values[row], positions, target[row, start:stop], fill)
            else:
                two(values[first:end], positions, target[first:end, start:stop], fill)

        _spread(work, tiles)
        return out.T if transposed else out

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
    if ("numpy_join" not in _installed or not r.routing() or "numpy_join" not in config.operations or sort
            or how not in ("inner", "left") or len(left_keys) != 1 or len(right_keys) != 1 or r.active()):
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

    def match():
        from pandas._libs.lib import is_range_indexer

        from .. import _join
        context = get_context()
        try:
            with _borrow(context):
                found = _join._lookup(context, pa.chunked_array([pa.array(left)]),
                                      pa.chunked_array([pa.array(right)]), _execution(context))
        except NativeError as error:
            if error.status == _ffi.ENOTSUP:
                raise _Declined("right keys repeat") from None
            raise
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
        return left_indexer, right_indexer

    return _run("numpy_join", match, original)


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
    if (not sort or type(values) is not np.ndarray or values.ndim != 1 or "numpy_factorize" not in _installed
            or not r.routing() or "numpy_factorize" not in config.operations
            or len(values) < max(config.min_rows["numpy_factorize"], 1)):
        return original(values, sort=sort, use_na_sentinel=use_na_sentinel, size_hint=size_hint)
    dtype = values.dtype
    if not dtype.isnative or not (dtype.kind == "i" or (dtype.kind == "u" and dtype.itemsize < 8)):
        return original(values, sort=sort, use_na_sentinel=use_na_sentinel, size_hint=size_hint)
    call = lambda: original(values, sort=sort, use_na_sentinel=use_na_sentinel, size_hint=size_hint)
    count = len(values)
    spans = _split(count, _THREAD_ROWS)

    def encode():
        bounds = _spread(lambda span: (int(values[span[0]:span[1]].min()), int(values[span[0]:span[1]].max())),
                         spans)
        low, high = min(bound[0] for bound in bounds), max(bound[1] for bound in bounds)
        extent = high - low + 1
        if extent > 2 * count:
            raise _Declined("key range too wide")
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


# -- accelerator mode: groupby agg & multi-key group compression (H8, ADR 0012) ------
_GROUPBY_INT_KINDS = frozenset(("i", "u"))
_GROUPBY_OPS = frozenset(("sum", "mean", "min", "max"))
_GROUPBY_FLOAT_MINMAX = frozenset(("min", "max"))
_GROUPBY_FLOAT_KAHAN = frozenset(("sum", "mean"))
_GROUPBY_KAHAN_MIN_ROWS = 1 << 17
_GROUPBY_KAHAN_MIN_GROUPS = 256
_GROUPBY_KAHAN_MAX_COLS = 64
_INT64_BOUND = 1 << 62


def _compress_group_index(group_index, sort=True):
    """Accelerate pandas multi-key compress_group_index via parallel counting or GPU factorize."""
    original = _originals["numpy_group_compress"]
    config = r.config
    if (not sort or type(group_index) is not np.ndarray or group_index.ndim != 1
            or "numpy_group_compress" not in _installed
            or not r.routing() or "numpy_group_compress" not in config.operations
            or r.active()
            or group_index.dtype != np.dtype(np.int64)
            or not group_index.flags.c_contiguous
            or len(group_index) < max(config.min_rows["numpy_group_compress"], 1)
            or len(group_index) >= (1 << 32)):
        return original(group_index, sort=sort)
    call = lambda: original(group_index, sort=sort)
    count = len(group_index)
    spans = _split(count, _THREAD_ROWS)

    def compress():
        bounds = _spread(lambda span: (int(group_index[span[0]:span[1]].min()),
                                       int(group_index[span[0]:span[1]].max())), spans)
        low, high = min(b[0] for b in bounds), max(b[1] for b in bounds)
        if low < -1:
            raise _Declined("group_index contains value < -1")
        if high == -1:
            return np.full(count, -1, dtype=np.int64), np.empty(0, dtype=np.int64)
        extent = high - low + 1
        # Narrow range: parallel counting pass (same cache-friendly strategy as _factorize).
        if extent <= 2 * count:
            present = np.zeros(extent, dtype=np.bool_)
            if low == 0:
                entries = lambda start, stop: group_index[start:stop]
            else:
                entries = lambda start, stop: np.subtract(group_index[start:stop], low, dtype=np.intp)

            def mark(span):
                for start in range(span[0], span[1], _KEY_BLOCK):
                    at = entries(start, min(start + _KEY_BLOCK, span[1]))
                    seen = present[at]
                    if not seen.all():
                        present[at[~seen]] = True

            _spread(mark, spans)
            has_neg = 1 if (low == -1 and bool(present[0])) else 0
            pieces = _split(extent, _TABLE_PIECE)
            found = _spread(lambda piece: int(np.count_nonzero(present[piece[0]:piece[1]])), pieces)
            firsts = [sum(found[:i]) for i in range(len(found) + 1)]
            uniques = np.empty(firsts[-1], dtype=np.int64)
            rank = np.empty(extent, dtype=np.int32 if firsts[-1] <= _INT32_MAX else np.int64)

            def number(index):
                start, stop = pieces[index]
                np.cumsum(present[start:stop], dtype=rank.dtype, out=rank[start:stop])
                rank[start:stop] += firsts[index] - 1 - has_neg
                uniques[firsts[index]:firsts[index + 1]] = np.flatnonzero(present[start:stop]) + (start + low)

            _spread(number, range(len(pieces)))
            codes = np.empty(count, dtype=np.int64)

            def look_up(span):
                for start in range(span[0], span[1], _KEY_BLOCK):
                    stop = min(start + _KEY_BLOCK, span[1])
                    codes[start:stop] = rank[entries(start, stop)]

            _spread(look_up, spans)
            obs = uniques[1:].copy() if has_neg else uniques
            return codes, obs

        # Wide range (e.g. multi-key cartesian product > 2*N): native GPU/parallel factorize.
        import ctypes as c
        context = get_context()
        fn = getattr(context.lib, "ma_column_factorize", None)
        if fn is None:
            raise _Declined("ma_column_factorize unavailable")
        route = _execution(context)
        opts = _ffi.FactorizeOptions(
            struct_size=c.sizeof(_ffi.FactorizeOptions),
            abi_version=_ffi.ARROW_ABI_VERSION,
            order=_ffi.FACTORIZE_SORTED,
            null_policy=_ffi.NULLS_SENTINEL,
            float_equivalence=_ffi.EQUIVALENCE_NUMERIC,
            flags=0,
        )
        res = _ffi.FactorizeResult()
        arr = pa.array(group_index, type=pa.int64(), from_pandas=False)
        with _borrow(context) as ctx_h:
            col_h, _ = context.import_array(arr, pa.field("", pa.int64(), nullable=False))
            try:
                context.check(fn(ctx_h or context.handle, col_h, c.byref(opts), route, c.byref(res)))
            except NativeError as err:
                if err.status in (_ffi.ENOTSUP, _ffi.EOOM, _ffi.EOVERFLOW):
                    raise _Declined(str(err)) from None
                raise
            finally:
                context.release("column", col_h)
            try:
                codes_pa = context.export_column(res.codes)
                uniques_pa = context.export_column(res.uniques)
            finally:
                if res.codes:
                    context.release("column", res.codes)
                if res.uniques:
                    context.release("column", res.uniques)
                if res.representatives:
                    context.release("column", res.representatives)
        raw_codes = codes_pa.to_numpy(zero_copy_only=True)
        raw_obs = uniques_pa.to_numpy(zero_copy_only=True)
        has_neg = 1 if (low == -1 and len(raw_obs) > 0 and raw_obs[0] == -1) else 0
        codes = np.empty(count, dtype=np.int64)

        def copy_codes(span):
            if has_neg:
                np.subtract(raw_codes[span[0]:span[1]], 1, out=codes[span[0]:span[1]], dtype=np.int64)
            else:
                codes[span[0]:span[1]] = raw_codes[span[0]:span[1]]

        _spread(copy_codes, spans)
        obs = np.array(raw_obs[1:] if has_neg else raw_obs, dtype=np.int64, copy=True)
        return codes, obs

    return _run("numpy_group_compress", compress, call)


def _groupby_cython_operation(self, kind, values, how, axis, min_count=-1, **kwargs):
    """Accelerate BaseGrouper._cython_operation for exact numeric sum/mean/min/max via native engine."""
    original = _originals["numpy_groupby_agg"]
    call = lambda: original(self, kind, values, how, axis, min_count=min_count, **kwargs)
    config = r.config
    if (kind != "aggregate" or how not in _GROUPBY_OPS
            or "numpy_groupby_agg" not in _installed
            or not r.routing() or "numpy_groupby_agg" not in config.operations
            or r.active()
            or type(values) is not np.ndarray):
        return call()
    dtype = values.dtype
    if not dtype.isnative:
        return call()
    is_int = dtype.kind in _GROUPBY_INT_KINDS
    is_float = dtype.kind == "f" and dtype.itemsize in (4, 8)
    if is_float and how in _GROUPBY_FLOAT_KAHAN:
        if isinstance(min_count, bool) or not isinstance(min_count, (int, np.integer)):
            return call()
        mc = int(min_count)
        if how == "mean":
            if mc != -1:
                return call()
        elif mc < -_INT64_BOUND or mc > _INT64_BOUND:
            return call()
        skipna = True
        for k, v in kwargs.items():
            if k == "skipna" and isinstance(v, (bool, np.bool_)):
                skipna = bool(v)
            elif k in ("mask", "result_mask") and v is None:
                continue
            elif k == "initial" and how == "sum" and type(v) is int and v == 0:
                continue
            else:
                return call()
        if values.ndim == 1 and axis == 0 and values.flags.c_contiguous:
            is_2d = False
            ncols = 1
            n_rows = values.shape[0]
            col_stride = 0
            row_stride = 1
        elif (values.ndim == 2 and axis == 1
              and 1 <= values.shape[0] <= _GROUPBY_KAHAN_MAX_COLS
              and (values.flags.c_contiguous or values.flags.f_contiguous)):
            is_2d = True
            ncols = values.shape[0]
            n_rows = values.shape[1]
            if values.flags.c_contiguous:
                col_stride = n_rows
                row_stride = 1
            else:
                col_stride = 1
                row_stride = ncols
        else:
            return call()
        min_rows = config.min_rows["numpy_groupby_agg"]
        if n_rows == 0 or n_rows >= (1 << 32):
            return call()
        if min_rows > 0 and n_rows < max(min_rows, _GROUPBY_KAHAN_MIN_ROWS):
            return call()
        comp_ids = self.ids
        ngroups = int(self.ngroups)
        if (type(comp_ids) is not np.ndarray or comp_ids.ndim != 1 or len(comp_ids) != n_rows
                or not comp_ids.flags.c_contiguous or not comp_ids.dtype.isnative
                or comp_ids.dtype not in (np.dtype(np.int64), np.dtype(np.int32))
                or ngroups <= 0 or ngroups >= (1 << 31)):
            return call()
        if min_rows > 0 and ngroups < _GROUPBY_KAHAN_MIN_GROUPS:
            return call()

        def run_float_kahan():
            context = get_context()
            raw = getattr(getattr(context, "_native", None), "raw", None)
            fn = getattr(raw, "pandas_groupby_kahan_exact", None)
            if fn is None:
                raise _Declined("pandas_groupby_kahan_exact unavailable")
            out = np.empty((ncols, ngroups) if is_2d else ngroups, dtype=dtype, order="C")
            st = fn(
                comp_ids.ctypes.data, comp_ids.dtype.itemsize,
                values.ctypes.data, out.ctypes.data,
                n_rows, ngroups, ncols,
                col_stride, row_stride, ngroups if is_2d else 0,
                1 if dtype.itemsize == 4 else 0,
                1 if how == "mean" else 0,
                1 if skipna else 0,
                mc,
            )
            if st != _ffi.OK:
                raise _Declined(f"pandas_groupby_kahan_exact status {st}")
            return out

        return _run("numpy_groupby_agg", run_float_kahan, call)

    if min_count > 0:
        return call()
    if kwargs and kwargs != {"skipna": True}:
        return call()
    if is_int:
        # uint64 sum/mean can exceed signed int64; keep uint64 strictly on min/max or stock pandas.
        if dtype == np.dtype(np.uint64) and how in ("sum", "mean"):
            return call()
    elif is_float:
        if how not in _GROUPBY_FLOAT_MINMAX:
            return call()
    else:
        return call()

    if values.ndim == 1 and axis == 0:
        n_rows = values.shape[0]
        col_arrays = [values] if values.flags.c_contiguous else None
        is_2d = False
    elif values.ndim == 2 and axis == 1 and 1 <= values.shape[0] <= 16 and values.flags.c_contiguous:
        n_rows = values.shape[1]
        col_arrays = [values[i] for i in range(values.shape[0])]
        is_2d = True
    else:
        return call()

    if col_arrays is None or n_rows < max(config.min_rows["numpy_groupby_agg"], 1) or n_rows >= (1 << 32):
        return call()
    comp_ids = self.ids
    ngroups = int(self.ngroups)
    if (type(comp_ids) is not np.ndarray or comp_ids.ndim != 1 or len(comp_ids) != n_rows
            or ngroups <= 0 or ngroups >= (1 << 31)):
        return call()

    def run_agg():
        from .._aggregate import group_aggregate
        context = get_context()
        route = _execution(context)
        exec_name = "gpu" if route == _ffi.GPU else ("cpu" if route == _ffi.CPU else "auto")
        if comp_ids.dtype == np.dtype(np.int32):
            codes_i32 = comp_ids
        else:
            codes_i32 = comp_ids.astype(np.int32, copy=True)
        has_na = bool(getattr(self, "has_dropped_na", False))
        mask = (codes_i32 < 0) if has_na else None
        key_arr = pa.array(codes_i32, mask=mask, type=pa.int32(), from_pandas=False)
        cols = {"__k": key_arr}
        agg_specs = {}
        for i, arr in enumerate(col_arrays):
            cname = f"__v{i}"
            cols[cname] = pa.array(arr, from_pandas=False)
            agg_specs[f"__o{i}"] = (cname, how)
        # Integer sum in pandas wraps modulo dtype width; integer mean checks int64 overflow -> fallback.
        overflow = "wrap" if (is_int and how == "sum") else "checked"
        try:
            tbl = group_aggregate(
                pa.table(cols), "__k", agg_specs,
                order="sorted", drop_null_keys=True,
                overflow=overflow, float_equivalence="numeric",
                max_cardinality=ngroups, execution=exec_name, output="arrow",
            )
        except NativeError as err:
            if err.status in (_ffi.ENOTSUP, _ffi.EOOM, _ffi.EOVERFLOW):
                raise _Declined(str(err)) from None
            raise

        out_keys = tbl.column(0).combine_chunks().to_numpy(zero_copy_only=False)
        dense_exact = (len(out_keys) == ngroups)
        if not dense_exact and is_int and how in ("min", "max"):
            raise _Declined("unobserved integer groups in min/max")
        if how == "mean":
            out_dtype = np.dtype(np.float64)
        elif is_int and how == "sum":
            out_dtype = np.dtype(np.uint64 if dtype.kind == "u" else np.int64)
        else:
            out_dtype = dtype
        fill_val = np.nan if (how == "mean" or is_float) else 0
        results = []
        for i in range(len(col_arrays)):
            col_pa = tbl.column(1 + i).combine_chunks()
            if is_float and col_pa.null_count:
                col_pa = pc.fill_null(col_pa, pa.scalar(np.nan, type=col_pa.type))
            elif how == "mean" and col_pa.null_count:
                col_pa = pc.fill_null(col_pa, pa.scalar(np.nan, type=pa.float64()))
            elif col_pa.null_count:
                raise _Declined("unexpected null in integer group aggregate")
            vals_np = col_pa.to_numpy(zero_copy_only=False)
            if is_int and how == "sum" and dtype.kind == "u" and vals_np.dtype == np.dtype(np.int64):
                vals_np = vals_np.view(np.uint64)
            if dense_exact:
                results.append(np.array(vals_np, dtype=out_dtype, copy=True))
            else:
                buf = np.full(ngroups, fill_val, dtype=out_dtype)
                buf[out_keys] = vals_np.astype(out_dtype, copy=False)
                results.append(buf)
        stacked = np.ascontiguousarray(np.vstack(results)) if is_2d else results[0]
        if is_int and how == "sum" and dtype.itemsize < 8:
            # Match pandas 3.0 maybe_downcast_to_dtype: restore narrow int dtype iff all sums fit.
            info = np.iinfo(dtype)
            if stacked.size == 0 or (int(stacked.min()) >= info.min and int(stacked.max()) <= info.max):
                stacked = stacked.astype(dtype, copy=False)
        return stacked

    return _run("numpy_groupby_agg", run_agg, call)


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
        if _installed:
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
        _installed.update(("take", "getitem", "argsort", "lexsort"))
        # pandas modules call nargsort through the names they imported.
        if _signature_is(sorting, "nargsort", "pandas.core.sorting",
                         "(items, kind='quicksort', ascending=True, na_position='last', key=None, mask=None)"):
            _originals["nargsort"] = sorting.nargsort
            _rebind("nargsort", sorting.nargsort, _nargsort)
            _installed.add("nargsort")


def install_accelerator():
    """Install the hooks only accelerator mode uses, on a tested pandas version (ADR 0012)."""
    global _take_kernel, _kernels_1d
    with _install_lock:
        if not _installed:
            return
        import pandas
        if not pandas.__version__.startswith(_TESTED_PANDAS):
            return
        import pandas.core.array_algos.take as take
        if ("numpy_take" not in _installed
                and _signature_is(take, "_take_nd_ndarray", "pandas.core.array_algos.take",
                                  "(arr, indexer, axis, fill_value, allow_fill)")
                and _signature_is(take, "_get_take_nd_function", "pandas.core.array_algos.take",
                                  "(ndim, arr_dtype, out_dtype, axis=0, mask_info=None)")):
            _take_kernel = take._get_take_nd_function
            _kernels_1d = frozenset(getattr(take, "_take_1d_dict", ()))
            _originals["numpy_take"] = take._take_nd_ndarray
            take._take_nd_ndarray = _take_nd_ndarray
            _installed.add("numpy_take")
        import pandas.core.reshape.merge as merge
        if "numpy_join" not in _installed and _signature_is(merge, "get_join_indexers", "pandas.core.reshape.merge",
                                                            "(left_keys, right_keys, sort=False, how='inner')"):
            _originals["numpy_join"] = merge.get_join_indexers
            _rebind("get_join_indexers", merge.get_join_indexers, _get_join_indexers)
            _installed.add("numpy_join")
        import pandas.core.algorithms as algorithms
        if "numpy_factorize" not in _installed and _signature_is(
                algorithms, "factorize", "pandas.core.algorithms",
                "(values, sort=False, use_na_sentinel=True, size_hint=None)"):
            _originals["numpy_factorize"] = algorithms.factorize
            _rebind("factorize", algorithms.factorize, _factorize)
            _installed.add("numpy_factorize")
        import pandas.core.groupby.ops as groupby_ops
        if "numpy_groupby_agg" not in _installed and _signature_is(
                groupby_ops.BaseGrouper, "_cython_operation", "pandas.core.groupby.ops",
                "(self, kind, values, how, axis, min_count=-1, **kwargs)"):
            _originals["numpy_groupby_agg"] = groupby_ops.BaseGrouper._cython_operation
            groupby_ops.BaseGrouper._cython_operation = _groupby_cython_operation
            _installed.add("numpy_groupby_agg")
        import pandas.core.sorting as sorting
        if "numpy_group_compress" not in _installed and _signature_is(
                sorting, "compress_group_index", "pandas.core.sorting",
                "(group_index, sort=True)"):
            _originals["numpy_group_compress"] = sorting.compress_group_index
            _rebind("compress_group_index", sorting.compress_group_index, _compress_group_index)
            _installed.add("numpy_group_compress")


def accelerator_operations():
    """The accelerator-mode operations whose hooks are in place."""
    return [op for op in r.ACCELERATOR_OPERATIONS if op in _installed]


def uninstall():
    """Restore pandas' original methods (only call when no other thread is using pandas).

    The originals stay saved, so a patched function that code bound to a name
    while it was installed keeps running pandas' original."""
    with _install_lock:
        if not _installed:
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
        if "nargsort" in _installed:
            _rebind("nargsort", _nargsort, _originals["nargsort"])
        if "numpy_take" in _installed:
            import pandas.core.array_algos.take as take
            take._take_nd_ndarray = _originals["numpy_take"]
        if "numpy_join" in _installed:
            _rebind("get_join_indexers", _get_join_indexers, _originals["numpy_join"])
        if "numpy_factorize" in _installed:
            _rebind("factorize", _factorize, _originals["numpy_factorize"])
        if "numpy_groupby_agg" in _installed:
            import pandas.core.groupby.ops as groupby_ops
            groupby_ops.BaseGrouper._cython_operation = _originals["numpy_groupby_agg"]
        if "numpy_group_compress" in _installed:
            _rebind("compress_group_index", _compress_group_index, _originals["numpy_group_compress"])
        _installed.clear()
