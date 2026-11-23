"""Polars lazy execution and explicit selection, joins and aggregates via Metal Arrow.

``take``, ``filter`` and ``filter_where`` select rows of numeric Series
and DataFrames. ``filter_count`` returns the number of rows kept by a Boolean
mask for any eager Series or DataFrame. ``count_where`` counts matches directly
from an integer column. Use ``prepare_count_where`` to reuse a key snapshot.
"""

import ctypes as c
from contextlib import ExitStack
from numbers import Integral
import os
from weakref import finalize

import polars as pl
import pyarrow as pa

import metal_arrow as ma
from . import _ffi, _residency
from ._context import get_context
from ._polars_group_stats import _run_group_stats
from .relational import _acquire, _native


_INTEGER_BITS = {pl.Int8: 8, pl.Int16: 16, pl.Int32: 32, pl.Int64: 64,
                 pl.UInt8: 8, pl.UInt16: 16, pl.UInt32: 32, pl.UInt64: 64}
_INTEGERS = frozenset(_INTEGER_BITS)
_NUMERIC = _INTEGERS | frozenset((pl.Float32, pl.Float64))
_EXECUTIONS = (None, "cpu", "gpu", "auto")
_COMPARISONS = {"==": 0, "!=": 1, "<": 2, "<=": 3, ">": 4, ">=": 5}  # ma_compare_op


def _check_input(values, execution):
    if execution not in _EXECUTIONS:
        raise ValueError("execution must be None, 'cpu', 'gpu' or 'auto'")
    if not isinstance(values, (pl.Series, pl.DataFrame)):
        raise TypeError("values must be a Polars Series or DataFrame")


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
    with context.lock:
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
    with context.lock:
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
    with context.lock:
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


def _star_columns(frame, key, value):
    if not isinstance(frame, pl.DataFrame):
        raise TypeError("star inputs must be eager Polars DataFrames")
    if not isinstance(key, str) or not isinstance(value, str):
        raise TypeError("on, amount and region must be column names")
    columns = (frame.get_column(key), frame.get_column(value))
    for column in columns:
        if column.dtype != pl.Int64:
            raise TypeError(f"column {column.name!r} must have Polars Int64 dtype")
    return columns


def _star_outputs(region):
    if region in ("rows", "valid", "revenue"):
        raise pl.exceptions.DuplicateError(f"duplicate output column {region!r}")
    return {region: "key", "rows": "len", "valid": "count", "revenue": "sum"}


def _snapshot_column(context, resources, column, *, copy_always=False):
    try:
        handle, copied = context.snapshot_i64_for_gpu(column)
    except ma.NativeError as error:
        if error.status not in (_ffi.ENOTSUP, _ffi.EOOM):
            raise
        # Prepared dimensions must isolate recognized native exports too.
        # Per-chunk snapshots also fit when a packed column needs more capacity.
        handle, copied = _residency.acquire(context, column, execution=_ffi.GPU, copy_always=copy_always)
    else:
        # This private counter measures fact imports in the cold query harness.
        _residency.record_import(copied, direct_snapshot=not copy_always)
    resources.callback(context.release, "chunked", handle)
    return handle, copied


def _star_handles(context, resources, columns, *, import_mode="snapshot", immutable_owner=None, snapshot_facts=False):
    allocations = _integer_witnesses(context, import_mode, immutable_owner)
    if not allocations:
        if snapshot_facts and hasattr(context.lib, "ma_chunked_snapshot_i64_for_gpu"):
            return [_snapshot_column(context, resources, pa.chunked_array(column))[0] for column in columns]
        return [_acquire(context, resources, pa.chunked_array(column), execution=_ffi.GPU) for column in columns]

    handles = []
    for column in columns:
        handle, copied, borrowed = _import_integer_chunks(context, pa.chunked_array(column), import_mode,
                                                          allocations, execution=_ffi.GPU)
        resources.callback(context.release, "chunked", handle)
        _residency.record_import(copied, borrowed)
        handles.append(handle)
    return handles


def fused_star_agg(fact, dim, *, on="customer_id", amount="amount", region="region_id", threshold=0):
    """Filter fact rows by amount > threshold, left join their region and group on Metal.

    The shared join key, fact amount and dimension region must be Int64. Null
    amounts are filtered out. Non-null dimension keys must be unique, including
    unused keys. Null keys never match. Unmatched rows and matched null regions
    share one group. The result columns are the region, rows, valid and revenue
    in first-selected-row order. Counts use Polars' index dtype and Int64
    revenue wraps on overflow. Only the four input columns are imported.
    """
    columns = (*_star_columns(fact, on, amount), *_star_columns(dim, on, region))
    outputs = _star_outputs(region)
    threshold = _integer_scalar(pl.Int64, threshold)
    context = get_context()
    if not context.metal:
        raise ma.NativeError(_ffi.ENOTSUP, "fused_star_agg requires a Metal context")
    native = _native(context, "ma_chunked_fused_star_i64")
    with context.lock, ExitStack() as resources:
        handles = _star_handles(context, resources, columns)
        return _run_group_stats(context, resources, native, (*handles, threshold), outputs)


class PreparedDimension:
    """A private snapshot of two Int64 dimension columns and their validated Metal lookup.

    A handle serves multiple fact frames in its creating process. Use a with
    block or close() to release it. Changes to the source dimension are visible
    only to subsequently prepared handles.
    """

    def __init__(self, dim, *, on="customer_id", region="region_id"):
        columns = _star_columns(dim, on, region)
        self._outputs = _star_outputs(region)
        self._on = on
        self._context = context = get_context()
        if not context.metal:
            raise ma.NativeError(_ffi.ENOTSUP, "prepare_dimension requires a Metal context")
        prepare = _native(context, "ma_prepare_dimension_i64")
        self._query = _native(context, "ma_chunked_fused_star_prepared_i64")
        _native(context, "ma_prepared_dimension_release")
        with context.lock, ExitStack() as resources:
            if context.handle is None:
                raise RuntimeError("cannot prepare a dimension in a closed context")
            inputs = []
            self._copied_bytes = 0
            for column in columns:
                arrow = pa.chunked_array(column)
                if hasattr(context.lib, "ma_chunked_snapshot_i64_for_gpu"):
                    handle, copied = _snapshot_column(context, resources, arrow, copy_always=True)
                else:
                    handle, copied = _residency.acquire(context, arrow, execution=_ffi.GPU, copy_always=True)
                    resources.callback(context.release, "chunked", handle)
                inputs.append(handle)
                self._copied_bytes += copied
            prepared = c.c_void_p()
            context.check(prepare(context.handle, *inputs, c.byref(prepared)))
            self._handle = prepared.value
            try:
                self._finalizer = finalize(self, _release_prepared, context, "prepared_dimension", self._handle)
            except BaseException:
                context.release("prepared_dimension", self._handle)
                raise

    @property
    def copied_bytes(self):
        """Logical bytes copied into the two private dimension columns."""
        return self._copied_bytes

    def _check_open(self):
        if self._context.pid != os.getpid():
            raise RuntimeError("cannot use a prepared dimension in another process")
        if not self._finalizer.alive or self._context.handle is None:
            raise RuntimeError("prepared dimension is closed")
        if get_context() is not self._context:
            raise RuntimeError("prepared dimension belongs to another context")

    def fused_star_agg(self, fact, *, amount="amount", threshold=0, import_mode="snapshot", immutable_owner=None):
        """Filter, join and group fresh facts using the prepared dimension.

        The default uses the validating snapshot importer. With
        ``import_mode="zero_copy"``, supply the original built-in bytes or tuple
        of bytes backing the fact key, amount and any validity bitmaps as
        ``immutable_owner``. Only witnessed, Metal-wrappable chunks qualify.
        Page-rounded spans must fit inside their owners, and nullable chunks
        need byte-aligned validity with zero unused tail bits. Strict import
        raises NativeError for unsupported chunks. With ``"auto"``, eligible
        chunks are borrowed and other chunks use the normal importer.
        """
        self._check_open()
        columns = _star_columns(fact, self._on, amount)
        threshold = _integer_scalar(pl.Int64, threshold)
        context = self._context
        with context.lock, ExitStack() as resources:
            self._check_open()
            handles = _star_handles(context, resources, columns, import_mode=import_mode,
                                    immutable_owner=immutable_owner, snapshot_facts=True)
            return _run_group_stats(context, resources, self._query, (*handles, self._handle, threshold), self._outputs)

    def close(self):
        """Release the prepared lookup and snapshots. Repeated calls are safe."""
        self._finalizer()

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __reduce__(self):
        raise TypeError("a prepared dimension cannot be copied or pickled")


def prepare_dimension(dim, *, on="customer_id", region="region_id"):
    """Prepare a unique-key dimension once for repeated Metal fused star queries.

    Null dimension keys never match. Duplicate non-null keys fail preparation.
    Only the named Int64 columns are imported. Each subsequent call to
    dimension.fused_star_agg(fact, amount=..., threshold=...) imports just the
    fact key and amount. Group ordering, null handling and sums match fused_star_agg.
    """
    return PreparedDimension(dim, on=on, region=region)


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
    return _count_chunked(key, "count_where", execution, c.byref(options))


def _release_prepared(context, kind, handle):
    # A child process must neither touch the parent's GPU nor acquire a lock
    # that another thread might have held at fork. The native handle keeps
    # its context alive until release, even after Context.close().
    if context.pid == os.getpid():
        with context.lock:
            context.release(kind, handle)


def _witnessed_buffer(buffer, offset, length, owners):
    """Create a zero-copy Arrow view pinned to the exact bytes allocation."""
    if buffer is None or offset + length > buffer.size:
        raise ma.NativeError(_ffi.ENOTSUP, "missing integer key buffer for zero-copy import")
    start = buffer.address + offset
    for owner, base in owners:
        if base <= start and start + length <= base + len(owner):
            return pa.foreign_buffer(start, length, base=owner), (base, len(owner))
    raise ma.NativeError(_ffi.ENOTSUP, "key buffer is outside the supplied immutable owners")


def _integer_witnesses(context, mode, owner):
    """Only exact Python bytes can witness a Metal borrow, including its rounded pages."""
    if mode not in ("snapshot", "auto", "zero_copy"):
        raise ValueError("import_mode must be 'snapshot', 'auto', or 'zero_copy'")
    owners = () if owner is None else (owner,)
    if type(owner) is tuple:
        owners = owner
    if any(type(item) is not bytes for item in owners):
        raise TypeError("immutable_owner must be bytes or a tuple of bytes")
    if mode == "zero_copy" and not owners:
        raise ValueError("zero-copy import requires an immutable_owner")
    if mode == "snapshot" or not owners:
        return ()
    if not context.metal or not hasattr(context.lib, "ma_column_import_integer_nocopy"):
        if mode == "zero_copy":
            raise ma.NativeError(_ffi.ENOTSUP, "zero-copy integer import requires a supported Metal library")
        return ()
    return tuple((item, pa.py_buffer(item).address) for item in owners)


def _import_integer_chunks(context, key, mode, allocations, *, execution=None):
    def snapshot(array, field):
        return context.import_array(array, field, execution=execution)

    if not allocations:
        handle, copied = context.import_chunked(key)
        return handle, copied, 0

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
        context = self._context = get_context()
        self._native = _count_function(context, "count_where")
        self._route = ma._execution(context, execution)
        if self._route == _ffi.GPU and not context.metal:
            raise ma.NativeError(_ffi.ENOTSUP, "preparing a GPU count requires a Metal context")
        arrow_key = pa.chunked_array(key)
        with context.lock:
            if context.handle is None:
                raise RuntimeError("cannot prepare a count in a closed context")
            witnesses = _integer_witnesses(context, import_mode, immutable_owner)
            self._handle, self._copied_bytes, self._zero_copy_bytes = _import_integer_chunks(
                context, arrow_key, import_mode, witnesses)
            try:
                self._finalizer = finalize(self, _release_prepared, context, "chunked", self._handle)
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
        with self._context.lock:
            self._check_open()  # close may have run before the lock was acquired
            return _native_count(self._context, self._native, self._handle, self._route, c.byref(options))

    def count_where_many(self, predicates):
        """Count up to 1024 (operator, integer) pairs in one pass over this snapshot.

        Return a tuple in input order, including a count for each duplicate.
        Null keys contribute zero to every count. An empty batch returns ().
        """
        self._check_open()
        native = _count_function(self._context, "count_where_many")
        options = []
        for pair in predicates:
            if len(options) == _ffi.COUNT_WHERE_MAX_PREDICATES:
                raise ValueError(f"at most {_ffi.COUNT_WHERE_MAX_PREDICATES} predicates are supported per batch")
            op, value = pair
            options.append(c.pointer(_predicate_options(self._dtype, op, value)))
        pointers = (c.POINTER(_ffi.PredicateOptions) * len(options))(*options)
        counts = (c.c_uint64 * len(options))()
        with self._context.lock:
            self._check_open()
            self._context.check(native(self._context.handle, self._handle, pointers, len(options), self._route, counts))
        return tuple(counts)

    def close(self):
        """Release the native key. Repeated calls are safe."""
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


# Keep optional relational APIs lazy for callers of the prepared fused path.
# Returning the original objects preserves signatures, identity and pickling.
def __getattr__(name):
    if name == "MetalEngine":
        from ._polars_engine import MetalEngine
        globals()[name] = MetalEngine
        return MetalEngine
    if name in ("Aggregate", "group_agg"):
        from ._polars_group import Aggregate, group_agg
        globals().update(Aggregate=Aggregate, group_agg=group_agg)
        return globals()[name]
    if name == "join":
        from ._polars_join import join
        globals()[name] = join
        return join
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {"Aggregate", "group_agg", "join", "MetalEngine"})


# Preserve the names previously available through import *.
__all__ = [name for name in globals() if not name.startswith("_")] + ["Aggregate", "group_agg", "join", "MetalEngine"]
