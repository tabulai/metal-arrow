"""Explicit relational operations over Arrow tables and table streams."""

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
from contextlib import ExitStack, nullcontext
from numbers import Integral, Real
import os
import struct
import sys
import threading
import weakref

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from . import _ffi as f, _residency
from ._context import NativeError, execution_route, get_context


def _borrow_context(context):
    borrow = getattr(context, "borrow", None)
    return borrow() if borrow is not None else nullcontext(getattr(context, "handle", None))


def _use_native_fn(context, *c_names):
    use_fn = getattr(context, "use_native", None)
    return bool(use_fn is not None and use_fn(*c_names))


def _resident_table_cls():
    from ._table import Table
    return Table

__all__ = [
    "Expr",
    "col",
    "lit",
    "if_else",
    "coalesce",
    "project",
    "filter_expr",
    "count_expr",
    "top_k",
    "filter_where",
    "left_join_unique",
    "group_sum",
    "group_top_two",
    "group_max_minus_min",
]

_COMPARISONS = {"==": 0, "!=": 1, "<": 2, "<=": 3, ">": 4, ">=": 5}

_UNARY_OPS = {
    "neg": f.EXPR_NEG,
    "-": f.EXPR_NEG,
    "not": f.EXPR_NOT,
    "~": f.EXPR_NOT,
    "is_null": f.EXPR_IS_NULL,
    "is_valid": f.EXPR_IS_VALID,
    "cast_bool": f.EXPR_CAST_BOOL,
    "cast_int32": f.EXPR_CAST_INT32,
    "cast_int64": f.EXPR_CAST_INT64,
    "cast_float32": f.EXPR_CAST_FLOAT32,
    "cast_float64": f.EXPR_CAST_FLOAT64,
}

_BINARY_OPS = {
    "+": f.EXPR_ADD,
    "add": f.EXPR_ADD,
    "-": f.EXPR_SUB,
    "sub": f.EXPR_SUB,
    "*": f.EXPR_MUL,
    "mul": f.EXPR_MUL,
    "/": f.EXPR_DIV,
    "div": f.EXPR_DIV,
    "==": f.EXPR_EQ,
    "eq": f.EXPR_EQ,
    "!=": f.EXPR_NE,
    "ne": f.EXPR_NE,
    "<": f.EXPR_LT,
    "lt": f.EXPR_LT,
    "<=": f.EXPR_LE,
    "le": f.EXPR_LE,
    ">": f.EXPR_GT,
    "gt": f.EXPR_GT,
    ">=": f.EXPR_GE,
    "ge": f.EXPR_GE,
    "&": f.EXPR_AND,
    "and": f.EXPR_AND,
    "|": f.EXPR_OR,
    "or": f.EXPR_OR,
}

_OUTPUT_MODES = ("arrow", "pandas", "metal", "table")


def _unwrap_expr(value):
    if isinstance(value, Expr):
        return value._ast
    if isinstance(value, str):
        return ("col", value)
    if isinstance(value, (bool, Integral, Real)):
        return ("lit", value)
    if isinstance(value, (tuple, list)):
        return value
    raise TypeError(f"unsupported expression operand {value!r}")


class Expr:
    """Composable vectorized expression node for project, filter_expr and count_expr."""

    __slots__ = ("_ast", "_name")

    def __init__(self, ast, name=None):
        self._ast = ast
        self._name = name

    def __repr__(self):
        if self._name is not None:
            return f"Expr({self._ast!r}, name={self._name!r})"
        return f"Expr({self._ast!r})"

    def alias(self, name):
        if not isinstance(name, str):
            raise TypeError("alias name must be a string")
        return Expr(self._ast, name=name)

    def __bool__(self):
        raise TypeError("cannot convert Expr to Python bool; use '&', '|' or '~'")

    def __neg__(self):
        return Expr(("neg", self._ast))

    def __invert__(self):
        return Expr(("not", self._ast))

    def __add__(self, other):
        return Expr(("+", self._ast, _unwrap_expr(other)))

    def __radd__(self, other):
        return Expr(("+", _unwrap_expr(other), self._ast))

    def __sub__(self, other):
        return Expr(("-", self._ast, _unwrap_expr(other)))

    def __rsub__(self, other):
        return Expr(("-", _unwrap_expr(other), self._ast))

    def __mul__(self, other):
        return Expr(("*", self._ast, _unwrap_expr(other)))

    def __rmul__(self, other):
        return Expr(("*", _unwrap_expr(other), self._ast))

    def __truediv__(self, other):
        return Expr(("/", self._ast, _unwrap_expr(other)))

    def __rtruediv__(self, other):
        return Expr(("/", _unwrap_expr(other), self._ast))

    def __eq__(self, other):
        return Expr(("==", self._ast, _unwrap_expr(other)))

    def __ne__(self, other):
        return Expr(("!=", self._ast, _unwrap_expr(other)))

    def eq(self, other):
        return Expr(("==", self._ast, _unwrap_expr(other)))

    def ne(self, other):
        return Expr(("!=", self._ast, _unwrap_expr(other)))

    def __lt__(self, other):
        return Expr(("<", self._ast, _unwrap_expr(other)))

    def __le__(self, other):
        return Expr(("<=", self._ast, _unwrap_expr(other)))

    def __gt__(self, other):
        return Expr((">", self._ast, _unwrap_expr(other)))

    def __ge__(self, other):
        return Expr((">=", self._ast, _unwrap_expr(other)))

    def __and__(self, other):
        return Expr(("&", self._ast, _unwrap_expr(other)))

    def __rand__(self, other):
        return Expr(("&", _unwrap_expr(other), self._ast))

    def __or__(self, other):
        return Expr(("|", self._ast, _unwrap_expr(other)))

    def __ror__(self, other):
        return Expr(("|", _unwrap_expr(other), self._ast))

    def is_null(self):
        return Expr(("is_null", self._ast))

    def is_valid(self):
        return Expr(("is_valid", self._ast))

    def cast_bool(self):
        return Expr(("cast_bool", self._ast))

    def cast_int32(self):
        return Expr(("cast_int32", self._ast))

    def cast_int64(self):
        return Expr(("cast_int64", self._ast))

    def cast_float32(self):
        return Expr(("cast_float32", self._ast))

    def cast_float64(self):
        return Expr(("cast_float64", self._ast))


def col(name):
    """Reference an input table column by name."""
    if not isinstance(name, str):
        raise TypeError("column names must be strings")
    return Expr(("col", name))


def lit(value):
    """Wrap a Python bool, int or float literal for expression evaluation."""
    if not isinstance(value, (bool, Integral, Real)) or isinstance(value, str):
        raise TypeError("literal expression requires a bool, int or float scalar")
    return Expr(("lit", value))


def if_else(condition, then_value, else_value):
    """Select then_value when condition is true, else_value when false, or null when condition is null."""
    return Expr(("if_else", _unwrap_expr(condition), _unwrap_expr(then_value), _unwrap_expr(else_value)))


def coalesce(primary, fallback, *more):
    """Return the first valid (non-null) operand from left to right."""
    acc = ("coalesce", _unwrap_expr(primary), _unwrap_expr(fallback))
    for item in more:
        acc = ("coalesce", acc, _unwrap_expr(item))
    return Expr(acc)


def _table(source):
    if isinstance(source, pa.Table):
        return source
    pd = sys.modules.get("pandas")
    if pd is not None and isinstance(source, pd.DataFrame):
        return pa.Table.from_pandas(source, preserve_index=False)
    if not hasattr(source, "__arrow_c_stream__"):
        raise TypeError("expected a pyarrow.Table or an Arrow table stream producer")
    with pa.RecordBatchReader.from_stream(source) as reader:
        return reader.read_all()


def _arrow_table_only(source):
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


_residency_sig_index = {}
_residency_sig_registered = -1
_nonnull_aliases = {}  # (context, id(owner), meta_key) -> (weakref, native_handle, nbytes)
_pool_lock = threading.Lock()
_code_pool = None
_PAR_CODE_MIN_ROWS = 1 << 20
_PAR_CODE_WORKERS = min(8, os.cpu_count() or 1)
_DEFAULT_STR_DTYPE_CACHE = {}


def _is_pandas_cow(pd):
    try:
        return int(pd.__version__.split(".", 1)[0]) >= 3
    except (AttributeError, ValueError):
        return False


def _default_pandas_str_dtype(pd):
    key = id(pd)
    dtype = _DEFAULT_STR_DTYPE_CACHE.get(key)
    if dtype is None:
        dtype = pd.Index([""]).dtype
        _DEFAULT_STR_DTYPE_CACHE[key] = dtype
    return dtype


def _make_categorical_dtype_fast(pd, index, ordered):
    fast = getattr(pd.CategoricalDtype, "_from_fastpath", None)
    if fast is not None:
        return fast(index, ordered=ordered)
    return pd.CategoricalDtype(index, ordered=ordered)


def _make_str_index_fast(pd, labels):
    arr = pd.array(labels, dtype=_default_pandas_str_dtype(pd))
    simple = getattr(pd.Index, "_simple_new", None)
    if simple is not None:
        return simple(arr)
    return pd.Index(arr)


def _ensure_writable_numpy(arr):
    """Return a writable NumPy array, copying read-only buffers in parallel when large."""
    if not isinstance(arr, np.ndarray) or arr.flags.writeable:
        return arr
    n = len(arr)
    if arr.ndim != 1 or arr.nbytes < (4 << 20) or _PAR_CODE_WORKERS <= 1:
        return arr.copy()
    global _code_pool
    with _pool_lock:
        if _code_pool is None:
            _code_pool = ThreadPoolExecutor(max_workers=_PAR_CODE_WORKERS)
        pool = _code_pool
    out = np.empty_like(arr)
    workers = _PAR_CODE_WORKERS
    step = (n + workers - 1) // workers

    def _copy_slice(b, e):
        out[b:e] = arr[b:e]

    futs = [pool.submit(_copy_slice, i, min(i + step, n)) for i in range(0, n, step)]
    for fut in futs:
        fut.result()
    return out


def _has_negative_code(codes):
    """Parallel GIL-free check for any negative categorical code (-1 / invalid)."""
    n = len(codes)
    if not n:
        return False
    if n < _PAR_CODE_MIN_ROWS or _PAR_CODE_WORKERS <= 1:
        return bool(codes.min() < 0)
    global _code_pool
    with _pool_lock:
        if _code_pool is None:
            _code_pool = ThreadPoolExecutor(max_workers=_PAR_CODE_WORKERS)
        pool = _code_pool
    workers = _PAR_CODE_WORKERS
    step = (n + workers - 1) // workers
    futures = [pool.submit(lambda s: int(s.min()) < 0, codes[i:min(i + step, n)])
               for i in range(0, n, step)]
    return any(fut.result() for fut in futures)


def _array_buffer_signature(arr):
    """Exact structural + (addr, size) signature for a leaf or dictionary Arrow Array."""
    if arr.type.num_fields > 0:
        return None
    bufs = []
    for b in arr.buffers():
        if b is None:
            bufs.append(None)
        elif b.size > 0 and b.address == 0:
            return None
        else:
            bufs.append((b.address, b.size))
    dict_sig = None
    if pa.types.is_dictionary(arr.type):
        dict_sig = _array_buffer_signature(arr.dictionary)
        if dict_sig is None:
            return None
    return (arr.type, arr.offset, len(arr), arr.null_count, tuple(bufs), dict_sig)


def _chunked_buffer_signature(column):
    """Exact structural + (addr, size) signature for Arrow ChunkedArray chunks."""
    sig_chunks = []
    for ch in column.chunks:
        csig = _array_buffer_signature(ch)
        if csig is None:
            return None
        sig_chunks.append(csig)
    return (column.type, len(column), column.null_count, tuple(sig_chunks))


def _release_alias_handle(context, handle):
    if context.pid == os.getpid():
        context.release("chunked", handle)


def _forget_nonnull_alias(alias_key, dead_ref):
    with _residency._lock:
        entry = _nonnull_aliases.get(alias_key)
        if entry is not None and entry[0] is dead_ref:
            _, handle, _ = _nonnull_aliases.pop(alias_key)
            _release_alias_handle(alias_key[0], handle)


def _lookup_live_resident(context, column, *, count_hit=False):
    """Find and retain a live immutable _residency entry matching `column` by id or buffer."""
    global _residency_sig_registered
    _residency._check_context(context)
    with _residency._lock:
        _residency._trim(_residency._budget())
        direct_key = (context, id(column))
        entry = _residency._entries.get(direct_key)
        if entry is not None and entry[0]() is column:
            _residency._entries.move_to_end(direct_key)
            context.lib.ma_chunked_retain(entry[1])
            if count_hit:
                _residency.stats["hits"] += 1
                _residency.stats["native_hit_bytes"] += entry[2]
            return direct_key, column, entry[1], entry[2]
        if not _residency._entries:
            _residency_sig_index.clear()
            return None
        try:
            sig = _chunked_buffer_signature(column)
        except Exception:
            return None
        if sig is None:
            return None
        sig_key = (context, sig)
        res_key = _residency_sig_index.get(sig_key)
        if res_key is not None:
            entry = _residency._entries.get(res_key)
            owner = entry[0]() if entry is not None else None
            if owner is not None and _chunked_buffer_signature(owner) == sig:
                _residency._entries.move_to_end(res_key)
                context.lib.ma_chunked_retain(entry[1])
                if count_hit:
                    _residency.stats["hits"] += 1
                    _residency.stats["native_hit_bytes"] += entry[2]
                return res_key, owner, entry[1], entry[2]
            _residency_sig_index.pop(sig_key, None)
        reg_count = _residency.stats["registered"]
        if reg_count != _residency_sig_registered:
            _residency_sig_index.clear()
            for k, (wref, _, _) in list(_residency._entries.items()):
                owner = wref()
                if owner is None:
                    continue
                try:
                    osig = _chunked_buffer_signature(owner)
                except Exception:
                    continue
                if osig is not None:
                    _residency_sig_index[(k[0], osig)] = k
            _residency_sig_registered = reg_count
            res_key = _residency_sig_index.get(sig_key)
            if res_key is not None:
                entry = _residency._entries.get(res_key)
                owner = entry[0]() if entry is not None else None
                if owner is not None and _chunked_buffer_signature(owner) == sig:
                    _residency._entries.move_to_end(res_key)
                    context.lib.ma_chunked_retain(entry[1])
                    if count_hit:
                        _residency.stats["hits"] += 1
                        _residency.stats["native_hit_bytes"] += entry[2]
                    return res_key, owner, entry[1], entry[2]
        return None


def _after_fork_relational():
    global _residency_sig_index, _residency_sig_registered, _nonnull_aliases, _pool_lock, _code_pool
    _residency_sig_index = {}
    _residency_sig_registered = -1
    _nonnull_aliases = {}
    _pool_lock = threading.Lock()
    _code_pool = None


os.register_at_fork(after_in_child=_after_fork_relational)


def _acquire(context, resources, column):
    handle, _ = _residency.acquire(context, column)
    resources.callback(context.release, "chunked", handle)
    return handle


def _acquire_by_buffer(context, resources, column):
    """Acquire `column`, safely hitting live immutable native exports across ephemeral wrappers."""
    found = _lookup_live_resident(context, column, count_hit=True)
    if found is not None:
        _, _, handle, _ = found
        resources.callback(context.release, "chunked", handle)
        return handle
    return _acquire(context, resources, column)


def _acquire_with_field(context, resources, column, field):
    if field.nullable:
        return _acquire(context, resources, column)
    meta_key = tuple(sorted(field.metadata.items())) if field.metadata else ()
    found = _lookup_live_resident(context, column)
    if found is not None:
        res_key, owner, res_handle, nbytes = found
        alias_key = (context, res_key[1], meta_key)
        try:
            with _residency._lock:
                cached = _nonnull_aliases.get(alias_key)
                if cached is not None and cached[0]() is owner and res_key in _residency._entries:
                    context.lib.ma_chunked_retain(cached[1])
                    _residency.stats["hits"] += 1
                    _residency.stats["native_hit_bytes"] += cached[2]
                    resources.callback(context.release, "chunked", cached[1])
                    return cached[1]
            # Reuse exact resident handle directly if its schema is already non-nullable w/ matching metadata.
            sc = f.ArrowSchema()
            context.check(context.lib.ma_chunked_export_schema(res_handle, c.byref(sc)))
            try:
                res_field = pa.Field._import_from_c(c.addressof(sc))
            finally:
                f.release_export(sc)
            if not res_field.nullable and (res_field.metadata or None) == (field.metadata or None):
                with _residency._lock:
                    _residency.stats["hits"] += 1
                    _residency.stats["native_hit_bytes"] += nbytes
                resources.callback(context.release, "chunked", res_handle)
                res_handle = None
                return found[2]
        finally:
            if res_handle is not None:
                context.release("chunked", res_handle)

    target_field = pa.field("", column.type, nullable=False, metadata=field.metadata)
    chunks = []
    try:
        for chunk in column.chunks:
            ch_handle, _ = context.import_array(chunk, target_field)
            chunks.append(ch_handle)
        schema_c = f.ArrowSchema()
        target_field._export_to_c(c.addressof(schema_c))
        out = c.c_void_p()
        try:
            context.check(context.lib.ma_chunked_create(
                context.handle, c.byref(schema_c),
                (c.c_void_p * max(len(chunks), 1))(*chunks), len(chunks), c.byref(out)))
        finally:
            f.release_export(schema_c)
    finally:
        for ch_handle in chunks:
            context.release("column", ch_handle)
    if found is not None:
        res_key, owner, _, nbytes = found
        alias_key = (context, res_key[1], meta_key)
        with _residency._lock:
            if res_key in _residency._entries and alias_key not in _nonnull_aliases:
                ref = weakref.ref(owner, lambda dead, ak=alias_key: _forget_nonnull_alias(ak, dead))
                context.lib.ma_chunked_retain(out.value)
                _nonnull_aliases[alias_key] = (ref, out.value, nbytes)
    resources.callback(context.release, "chunked", out.value)
    return out.value


def _expr_node(op, lhs=-1, rhs=-1, scalar_bits=0):
    return f.ExprNode(
        struct_size=c.sizeof(f.ExprNode),
        abi_version=f.ARROW_ABI_VERSION,
        op=op,
        flags=0,
        lhs=lhs,
        rhs=rhs,
        scalar_bits=scalar_bits,
    )


def _named_table(context, resources, handles, names, num_rows):
    """Create a native table over acquired handles and assign distinct column names zero-copy."""
    unnamed = context.table_create(handles, num_rows)
    resources.callback(context.release, "table", unnamed)
    if not handles:
        return unnamed
    n = len(handles)
    nodes = (f.ExprNode * n)(*(_expr_node(f.EXPR_COLUMN, lhs=i) for i in range(n)))
    opts = f.ProjectOptions(
        struct_size=c.sizeof(f.ProjectOptions),
        abi_version=f.ARROW_ABI_VERSION,
        overflow_mode=f.OVERFLOW_CHECKED,
        flags=0,
    )
    ctx_h = context._active_handle() if hasattr(context, "_active_handle") else context.handle
    if _use_native_fn(context, "ma_table_project"):
        st, err, named_h = context._native.table_project(
            ctx_h, unnamed, bytes(nodes), list(range(n)), list(names), bytes(opts), f.CPU
        )
        context._raise_status(st, err)
        resources.callback(context.release, "table", named_h)
        return named_h
    roots = (c.c_int64 * n)(*range(n))
    encoded_names = [name.encode() for name in names]
    c_names = (c.c_char_p * n)(*encoded_names)
    named = c.c_void_p()
    context.check(context.lib.ma_table_project(
        ctx_h, unnamed, nodes, n, roots, c_names, n, c.byref(opts), f.CPU, c.byref(named)))
    resources.callback(context.release, "table", named.value)
    return named.value


def _export_native_table(context, handle, metadata=None):
    if _use_native_fn(context, "ma_table_export_schema"):
        st, err, s_cap = context._native.export_table_schema_capsule(handle)
        context._raise_status(st, err)
        native_schema = pa.Schema._import_from_c_capsule(s_cap)
    else:
        schema_c = f.ArrowSchema()
        context.check(context.lib.ma_table_export_schema(handle, c.byref(schema_c)))
        try:
            native_schema = pa.Schema._import_from_c(c.addressof(schema_c))
        finally:
            f.release_export(schema_c)
    if metadata is not None:
        native_schema = native_schema.with_metadata(metadata)
    return _export_table(context, handle, native_schema)


def _export_table(context, handle, schema):
    arrays = []
    use_get_col = _use_native_fn(context, "ma_table_get_column")
    for i, field in enumerate(schema):
        if use_get_col:
            st, err, col_h = context._native.table_get_column(handle, i)
            context._raise_status(st, err)
        else:
            selected = c.c_void_p()
            context.check(context.lib.ma_table_get_column(handle, i, c.byref(selected)))
            col_h = selected.value
        try:
            arrays.append(_residency.export(context, col_h, field.type))
        finally:
            context.release("chunked", col_h)
    return pa.Table.from_arrays(arrays, schema=schema)


def _table_column_array(context, table_handle, col_index):
    chunked = c.c_void_p()
    context.check(context.lib.ma_table_get_column(table_handle, col_index, c.byref(chunked)))
    try:
        chunk = c.c_void_p()
        context.check(context.lib.ma_chunked_get_chunk(chunked.value, 0, c.byref(chunk)))
        try:
            return context.export_column(chunk.value)
        finally:
            context.release("column", chunk.value)
    finally:
        context.release("chunked", chunked.value)


def _label_snapshot(pd, categories, ordered, output):
    """Snapshot pandas categorical string labels and verify uniqueness/non-null."""
    dtype = categories.dtype
    if isinstance(dtype, pd.StringDtype) and dtype.storage.startswith("pyarrow"):
        array = pa.array(categories)
        labels = pa.concat_arrays(array.chunks if isinstance(array, pa.ChunkedArray) else [array])
        if labels.null_count:
            raise ValueError("category labels must be distinct and non-null")
        # Skip O(G) string hash re-validation on large validated pandas Indexes
        # (CategoricalDtype populates _cache['is_unique'] on construction); always
        # validate small (< 1024) labels to catch adversarial raw bytearray mutation.
        cached_unique = (len(labels) >= 1024
                         and getattr(categories, "_cache", {}).get("is_unique") is True)
        if not cached_unique and len(labels.unique()) != len(labels):
            raise ValueError("category labels must be distinct and non-null")
        if output == "pandas":
            index = _make_str_index_fast(pd, labels)
            return _make_categorical_dtype_fast(pd, index, ordered=ordered)
        return labels
    objects = categories.to_numpy(dtype=object, copy=True)
    if pd.api.types.infer_dtype(objects, skipna=True) != "string":
        return None
    labels = pa.array(pd.Index(objects, dtype=dtype))
    if labels.null_count or len(labels.unique()) != len(labels):
        raise ValueError("category labels must be distinct and non-null")
    if output == "pandas":
        return _make_categorical_dtype_fast(pd, pd.Index(objects), ordered=ordered)
    return labels


def _category_codes(column):
    dtype = column.type
    widths = (pa.int8(), pa.int16(), pa.int32())
    if not pa.types.is_dictionary(dtype) or dtype.index_type not in widths:
        raise TypeError("categorical grouping requires dictionary keys with signed int8, int16 or int32 indices")
    chunks = column.chunks
    dictionaries = [chunk.dictionary for chunk in chunks]
    first = dictionaries[0] if chunks else pa.array([], type=dtype.value_type)
    shared = all(d.equals(first) for d in dictionaries[1:])
    if not shared and dtype.ordered:
        raise ValueError("ordered categorical chunks must share the same dictionary")
    for labels in ([first] if shared else dictionaries):
        if labels.null_count or len(labels.unique()) != len(labels):
            raise ValueError("category labels must be distinct and non-null")
    if shared:
        if len(first) > 1 << 31:
            raise ValueError("categorical dictionary exceeds the signed int32 index domain")
        return pa.chunked_array([chunk.indices for chunk in chunks], type=dtype.index_type), first

    labels = pc.unique(pa.chunked_array(dictionaries))
    width = next((w for w in widths if w.bit_width >= dtype.index_type.bit_width
                  and len(labels) <= 1 << (w.bit_width - 1)), None)
    if width is None:
        raise ValueError("unified categorical dictionary exceeds the signed int32 index domain")
    codes = []
    for chunk in chunks:
        mapping = pc.index_in(chunk.dictionary, value_set=labels).cast(width)
        codes.append(pc.take(mapping, chunk.indices))
    return pa.chunked_array(codes, type=width), labels


# -- ABI v1: project, filter_expr, count_expr ---------------------------------

def _compile_expr(expr, col_slot, nodes, memo):
    def emit(op, lhs=-1, rhs=-1, scalar_bits=0):
        key = (op, lhs, rhs, scalar_bits)
        if key in memo:
            return memo[key]
        idx = len(nodes)
        nodes.append(_expr_node(op, lhs=lhs, rhs=rhs, scalar_bits=scalar_bits))
        memo[key] = idx
        return idx

    if isinstance(expr, Expr):
        expr = expr._ast
    if isinstance(expr, str):
        return emit(f.EXPR_COLUMN, lhs=col_slot(expr))
    if isinstance(expr, bool):
        return emit(f.EXPR_SCALAR_BOOL, scalar_bits=1 if expr else 0)
    if isinstance(expr, Integral):
        return emit(f.EXPR_SCALAR_INT64, scalar_bits=c.c_uint64(int(expr)).value)
    if isinstance(expr, Real):
        bits = struct.unpack("<Q", struct.pack("<d", float(expr)))[0]
        return emit(f.EXPR_SCALAR_FLOAT64, scalar_bits=bits)
    if not isinstance(expr, (tuple, list)) or not expr:
        raise TypeError(f"unsupported expression node {expr!r}")
    tag = expr[0]
    if tag == "col" and len(expr) == 2 and isinstance(expr[1], str):
        return emit(f.EXPR_COLUMN, lhs=col_slot(expr[1]))
    if tag == "lit" and len(expr) == 2:
        val = expr[1]
        if isinstance(val, (bool, Integral, Real)) and not isinstance(val, str):
            return _compile_expr(val, col_slot, nodes, memo)
        raise TypeError("literal expression requires a bool, int or float scalar")
    if tag == "if_else" and len(expr) == 4:
        cond = _compile_expr(expr[1], col_slot, nodes, memo)
        then_idx = _compile_expr(expr[2], col_slot, nodes, memo)
        else_idx = _compile_expr(expr[3], col_slot, nodes, memo)
        return emit(f.EXPR_IF_ELSE, lhs=cond, rhs=then_idx, scalar_bits=else_idx)
    if tag == "coalesce" and len(expr) == 3:
        lhs = _compile_expr(expr[1], col_slot, nodes, memo)
        rhs = _compile_expr(expr[2], col_slot, nodes, memo)
        return emit(f.EXPR_COALESCE, lhs=lhs, rhs=rhs)
    if isinstance(tag, str) and tag in _UNARY_OPS and len(expr) == 2:
        child = _compile_expr(expr[1], col_slot, nodes, memo)
        return emit(_UNARY_OPS[tag], lhs=child)
    if isinstance(tag, str) and tag in _BINARY_OPS and len(expr) == 3:
        lhs = _compile_expr(expr[1], col_slot, nodes, memo)
        rhs = _compile_expr(expr[2], col_slot, nodes, memo)
        return emit(_BINARY_OPS[tag], lhs=lhs, rhs=rhs)
    if len(expr) == 3 and isinstance(expr[1], str) and expr[1] in _BINARY_OPS:
        lhs = _compile_expr(expr[0], col_slot, nodes, memo)
        rhs = _compile_expr(expr[2], col_slot, nodes, memo)
        return emit(_BINARY_OPS[expr[1]], lhs=lhs, rhs=rhs)
    raise ValueError(f"unrecognized expression specification {expr!r}")


def _project_options(overflow):
    if overflow not in ("checked", "wrap"):
        raise ValueError("overflow must be 'checked' or 'wrap'")
    return f.ProjectOptions(
        struct_size=c.sizeof(f.ProjectOptions),
        abi_version=f.ARROW_ABI_VERSION,
        overflow_mode=f.OVERFLOW_CHECKED if overflow == "checked" else f.OVERFLOW_WRAP,
        flags=0,
    )


def project(table, expressions, *, overflow="checked", execution=None, output="arrow"):
    """Evaluate a DAG of column/scalar expressions into a projected table."""
    if output not in _OUTPUT_MODES:
        raise ValueError("output must be 'arrow', 'pandas', 'metal' or 'table'")
    opts = _project_options(overflow)
    if not isinstance(expressions, Mapping) or not expressions:
        raise ValueError("expressions must be a non-empty mapping from output names to expressions")
    out_names = list(expressions.keys())
    if any(not isinstance(name, str) for name in out_names):
        raise TypeError("projected output column names must be strings")

    ResidentTable = _resident_table_cls()
    if isinstance(table, ResidentTable):
        res_tbl = table.project(expressions, overflow=overflow, execution=execution)
        if output in ("metal", "table"):
            return res_tbl
        return res_tbl.to_pandas() if output == "pandas" else res_tbl.to_arrow()

    source = _table(table)
    if output in ("metal", "table"):
        meta = dict(source.schema.metadata or {})
        meta.pop(b"pandas", None)
        clean_src = source.replace_schema_metadata(meta or None)
        return ResidentTable._from_arrow_table(get_context(), clean_src).project(
            expressions, overflow=overflow, execution=execution
        )

    referenced = {}

    def col_slot(name):
        if name not in referenced:
            _index(source, name)
            referenced[name] = len(referenced)
        return referenced[name]

    nodes, roots, memo = [], [], {}
    for name in out_names:
        roots.append(_compile_expr(expressions[name], col_slot, nodes, memo))

    context = get_context()
    route = execution_route(context, execution)
    native = _native(context, "ma_table_project")
    with _borrow_context(context) as ctx_h, ExitStack() as resources:
        ctx_handle = ctx_h or context.handle
        ref_names = list(referenced.keys())
        handles = [_acquire(context, resources, source.column(_index(source, nm))) for nm in ref_names]
        in_table = context.table_create(handles, source.num_rows)
        resources.callback(context.release, "table", in_table)
        c_nodes = (f.ExprNode * len(nodes))(*nodes)
        if _use_native_fn(context, "ma_table_project"):
            st, err, out_h_val = context._native.table_project(
                ctx_handle, in_table, bytes(c_nodes), roots, out_names, bytes(opts), route
            )
            context._raise_status(st, err)
        else:
            c_roots = (c.c_int64 * len(roots))(*roots)
            enc_names = [nm.encode() for nm in out_names]
            c_names = (c.c_char_p * len(enc_names))(*enc_names)
            out_handle = c.c_void_p()
            context.check(native(ctx_handle, in_table, c_nodes, len(nodes), c_roots, c_names, len(roots),
                                 c.byref(opts), route, c.byref(out_handle)))
            out_h_val = out_handle.value
        resources.callback(context.release, "table", out_h_val)
        meta = dict(source.schema.metadata or {})
        meta.pop(b"pandas", None)
        result = _export_native_table(context, out_h_val, meta or None)
    return result.to_pandas() if output == "pandas" else result


def filter_expr(table, predicate, *, null_selection="drop", overflow="checked", execution=None, output="arrow"):
    """Filter a table by a Boolean expression without materializing an intermediate GPU mask."""
    if output not in _OUTPUT_MODES:
        raise ValueError("output must be 'arrow', 'pandas', 'metal' or 'table'")
    if null_selection not in ("drop", "emit_null"):
        raise ValueError("null_selection must be 'drop' or 'emit_null'")
    opts = _project_options(overflow)

    ResidentTable = _resident_table_cls()
    if isinstance(table, ResidentTable):
        res_tbl = table._filter_expr(
            predicate, null_selection=null_selection, overflow=overflow, execution=execution
        )
        if output in ("metal", "table"):
            return res_tbl
        return res_tbl.to_pandas() if output == "pandas" else res_tbl.to_arrow()

    from_arrow_table = isinstance(table, pa.Table)
    source = _table(table)
    if output in ("metal", "table"):
        if not from_arrow_table:
            meta = dict(source.schema.metadata or {})
            meta.pop(b"pandas", None)
            source = source.replace_schema_metadata(meta or None)
        return ResidentTable._from_arrow_table(get_context(), source)._filter_expr(
            predicate, null_selection=null_selection, overflow=overflow, execution=execution
        )

    nodes, memo = [], {}
    pred_root = _compile_expr(predicate, lambda name: _index(source, name), nodes, memo)

    mode = f.DROP if null_selection == "drop" else f.EMIT_NULL
    preserve_nonnull = (mode == f.EMIT_NULL) and not all(field.nullable for field in source.schema)
    context = get_context()
    route = execution_route(context, execution)
    native = _native(context, "ma_table_filter_expr")
    with _borrow_context(context) as ctx_h, ExitStack() as resources:
        ctx_handle = ctx_h or context.handle
        if preserve_nonnull:
            columns = [_acquire_with_field(context, resources, col_data, field)
                       for field, col_data in zip(source.schema, source.columns)]
        else:
            columns = [_acquire(context, resources, col_data) for col_data in source.columns]
        in_table = context.table_create(columns, source.num_rows)
        resources.callback(context.release, "table", in_table)
        c_nodes = (f.ExprNode * len(nodes))(*nodes)
        if _use_native_fn(context, "ma_table_filter_expr"):
            st, err, out_h_val = context._native.table_filter_expr(
                ctx_handle, in_table, bytes(c_nodes), pred_root, mode, bytes(opts), route
            )
            context._raise_status(st, err)
        else:
            out_handle = c.c_void_p()
            context.check(native(ctx_handle, in_table, c_nodes, len(nodes), pred_root, mode,
                                 c.byref(opts), route, c.byref(out_handle)))
            out_h_val = out_handle.value
        resources.callback(context.release, "table", out_h_val)
        if from_arrow_table:
            out_schema = source.schema
        else:
            meta = dict(source.schema.metadata or {})
            meta.pop(b"pandas", None)
            out_schema = source.schema.with_metadata(meta or None)
        result = _export_table(context, out_h_val, out_schema)
    return result.to_pandas() if output == "pandas" else result


def count_expr(table, predicate, *, overflow="checked", execution=None):
    """Count rows where a Boolean expression evaluates to valid true."""
    opts = _project_options(overflow)
    ResidentTable = _resident_table_cls()
    if isinstance(table, ResidentTable):
        return table._count_expr(predicate, overflow=overflow, execution=execution)

    source = _table(table)

    referenced = {}

    def col_slot(name):
        if name not in referenced:
            _index(source, name)
            referenced[name] = len(referenced)
        return referenced[name]

    nodes, memo = [], {}
    pred_root = _compile_expr(predicate, col_slot, nodes, memo)

    context = get_context()
    route = execution_route(context, execution)
    native = _native(context, "ma_table_count_expr")
    with _borrow_context(context) as ctx_h, ExitStack() as resources:
        ctx_handle = ctx_h or context.handle
        ref_names = list(referenced.keys())
        handles = [_acquire(context, resources, source.column(_index(source, nm))) for nm in ref_names]
        in_table = context.table_create(handles, source.num_rows)
        resources.callback(context.release, "table", in_table)
        c_nodes = (f.ExprNode * len(nodes))(*nodes)
        if _use_native_fn(context, "ma_table_count_expr"):
            st, err, cnt = context._native.table_count_expr(
                ctx_handle, in_table, bytes(c_nodes), pred_root, bytes(opts), route
            )
            context._raise_status(st, err)
            return int(cnt)
        out_count = c.c_uint64(0)
        context.check(native(ctx_handle, in_table, c_nodes, len(nodes), pred_root,
                             c.byref(opts), route, c.byref(out_count)))
        return int(out_count.value)


# -- ABI v1: top_k & group_top_two --------------------------------------------

def _parse_order_keys(source_names, order_by):
    items = [order_by] if isinstance(order_by, str) or (
        isinstance(order_by, tuple) and len(order_by) == 2 and isinstance(order_by[0], str)
        and (isinstance(order_by[1], bool) or order_by[1] in ("asc", "desc", "ascending", "descending"))
    ) else list(order_by)
    if not items:
        raise ValueError("order_by must specify at least one column")
    parsed = []
    for item in items:
        if isinstance(item, str):
            col, desc = item, False
        elif isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[0], str):
            col, direction = item
            if isinstance(direction, bool):
                desc = not direction
            elif direction in ("asc", "ascending"):
                desc = False
            elif direction in ("desc", "descending"):
                desc = True
            else:
                raise ValueError(f"invalid sort direction {direction!r}")
        else:
            raise TypeError(f"invalid order_by entry {item!r}")
        if col not in source_names:
            raise KeyError(col)
        parsed.append((source_names.index(col), f.DESCENDING if desc else f.ASCENDING))
    return parsed


def top_k(table, k, order_by, *, by=None, drop_null_keys=True, drop_null_order=True,
          group_order="sorted", nulls="last", float_equivalence="numeric",
          max_cardinality=0, execution=None, output="arrow"):
    """Return up to k ordered rows globally or per observed group."""
    if output not in _OUTPUT_MODES:
        raise ValueError("output must be 'arrow', 'pandas', 'metal' or 'table'")
    if isinstance(k, bool) or not isinstance(k, Integral) or k < 0:
        raise ValueError("k must be a non-negative integer")
    if group_order not in ("first", "sorted"):
        raise ValueError("group_order must be 'first' or 'sorted'")
    if nulls not in ("first", "last"):
        raise ValueError("nulls must be 'first' or 'last'")
    if float_equivalence not in ("bitwise", "numeric"):
        raise ValueError("float_equivalence must be 'bitwise' or 'numeric'")

    ResidentTable = _resident_table_cls()
    if isinstance(table, ResidentTable):
        res_tbl = table.top_k(
            k, order_by, by=by, group_order=group_order, nulls=nulls,
            float_equivalence=float_equivalence, drop_null_keys=drop_null_keys,
            drop_null_order=drop_null_order, max_cardinality=max_cardinality, execution=execution,
        )
        if output in ("metal", "table"):
            return res_tbl
        return res_tbl.to_pandas() if output == "pandas" else res_tbl.to_arrow()

    source = _table(table)
    if output in ("metal", "table"):
        meta = dict(source.schema.metadata or {})
        meta.pop(b"pandas", None)
        clean_src = source.replace_schema_metadata(meta or None)
        return ResidentTable._from_arrow_table(get_context(), clean_src).top_k(
            k, order_by, by=by, group_order=group_order, nulls=nulls,
            float_equivalence=float_equivalence, drop_null_keys=drop_null_keys,
            drop_null_order=drop_null_order, max_cardinality=max_cardinality, execution=execution,
        )

    group_names = [] if by is None else ([by] if isinstance(by, str) else list(by))
    group_indices = [_index(source, nm) for nm in group_names]
    if len(set(group_indices)) != len(group_indices):
        raise ValueError("by must contain distinct column names")
    col_names = [field.name for field in source.schema]
    if len(set(col_names)) != len(col_names):
        raise ValueError("table columns must have distinct names")
    order_specs = _parse_order_keys(col_names, order_by)

    flags = (f.GROUP_DROP_NULL_KEYS if drop_null_keys else 0) | (f.TOP_K_DROP_NULL_ORDER if drop_null_order else 0)
    opts = f.TopKOptions(
        struct_size=c.sizeof(f.TopKOptions),
        abi_version=f.ARROW_ABI_VERSION,
        group_order=f.FACTORIZE_FIRST if group_order == "first" else f.FACTORIZE_SORTED,
        null_placement=f.AT_START if nulls == "first" else f.AT_END,
        float_equivalence=f.EQUIVALENCE_NUMERIC if float_equivalence == "numeric" else f.EQUIVALENCE_BITWISE,
        flags=flags,
        k=int(k),
        max_cardinality=int(max_cardinality),
    )
    context = get_context()
    route = execution_route(context, execution)
    native = _native(context, "ma_table_top_k")
    with _borrow_context(context) as ctx_h, ExitStack() as resources:
        ctx_handle = ctx_h or context.handle
        handles = [_acquire(context, resources, col) for col in source.columns]
        in_table = _named_table(context, resources, handles, col_names, source.num_rows)
        if _use_native_fn(context, "ma_table_top_k"):
            st, err, out_h_val = context._native.table_top_k(
                ctx_handle, in_table, group_indices, order_specs, bytes(opts), route
            )
            context._raise_status(st, err)
        else:
            c_groups = (c.c_int64 * max(len(group_indices), 1))(*group_indices) if group_indices else None
            c_orders = (f.SortKey * len(order_specs))(*(f.SortKey(idx, direction, 0) for idx, direction in order_specs))
            out_handle = c.c_void_p()
            context.check(native(ctx_handle, in_table, c_groups, len(group_indices),
                                 c_orders, len(order_specs), c.byref(opts), route, c.byref(out_handle)))
            out_h_val = out_handle.value
        resources.callback(context.release, "table", out_h_val)
        meta = dict(source.schema.metadata or {})
        meta.pop(b"pandas", None)
        schema = source.schema.with_metadata(meta or None)
        result = _export_table(context, out_h_val, schema)
    return result.to_pandas() if output == "pandas" else result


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


def filter_where(table, column, op, value, *, execution=None, output="arrow"):
    """Return rows passing an integer scalar comparison in input order.

    Null predicate values drop their rows. Supported operators are ==, !=, <,
    <=, > and >=. All payload columns must support the selected native route.
    The result retains the input schema and metadata.
    """
    if output not in _OUTPUT_MODES:
        raise ValueError("output must be 'arrow', 'pandas', 'metal' or 'table'")
    ResidentTable = _resident_table_cls()
    if isinstance(table, ResidentTable):
        res_tbl = table.filter_where(column, op, value, execution=execution)
        if output in ("metal", "table"):
            return res_tbl
        return res_tbl.to_pandas() if output == "pandas" else res_tbl.to_arrow()

    table = _arrow_table_only(table)
    if output in ("metal", "table"):
        return ResidentTable._from_arrow_table(get_context(), table).filter_where(
            column, op, value, execution=execution
        )

    index = _index(table, column)
    predicate = _predicate(table.schema.field(index).type, op, value)
    context = get_context()
    route = execution_route(context, execution)
    native = _native(context, "ma_table_filter_where")
    with _borrow_context(context) as ctx_h, ExitStack() as resources:
        ctx_handle = ctx_h or context.handle
        columns = [_acquire(context, resources, data) for data in table.columns]
        source = context.table_create(columns, table.num_rows)
        resources.callback(context.release, "table", source)
        if _use_native_fn(context, "ma_table_filter_where"):
            st, err, out_h_val = context._native.table_filter_where(
                ctx_handle, source, index, bytes(predicate), route
            )
            context._raise_status(st, err)
        else:
            out_handle = c.c_void_p()
            context.check(native(ctx_handle, source, index, c.byref(predicate), route, c.byref(out_handle)))
            out_h_val = out_handle.value
        resources.callback(context.release, "table", out_h_val)
        result = _export_table(context, out_h_val, table.schema)
    return result.to_pandas() if output == "pandas" else result


def _int32_group_bound(keys, cardinality):
    if cardinality is None:
        largest = pc.max(keys).as_py()
        cardinality = max(1, largest + 1) if largest is not None else 1
    if isinstance(cardinality, bool) or not isinstance(cardinality, Integral) or not 1 <= cardinality <= 1 << 20:
        raise ValueError("cardinality must be an integer from 1 through 1,048,576")
    return int(cardinality)


def _pandas_top_two_inputs(frame, by, value, cardinality):
    pd = sys.modules.get("pandas")
    if pd is None or type(frame) is not pd.DataFrame or frame.attrs:
        return None
    if (frame.columns.nlevels != 1 or not frame.columns.is_unique
            or not all(isinstance(name, str) and name in frame.columns for name in (by, value))):
        return None
    if by == value:
        raise ValueError("group key and value must have different names")
    key, measure = frame[by], frame[value]
    if key.dtype != np.dtype("int32") or measure.dtype != np.dtype("float64"):
        return None
    codes = key.to_numpy(copy=False)
    values = measure.to_numpy(copy=False)
    projected = pa.table({by: pa.array(codes), value: pa.array(values, from_pandas=False)})
    if cardinality is None:
        cardinality = max(1, int(codes.max()) + 1) if len(codes) else 1
    return projected, cardinality


def group_top_two(table, by, value, *, cardinality=None, execution=None, output="arrow"):
    """Return up to two (key, value) rows per group, by ascending key and descending value."""
    if output not in ("arrow", "pandas"):
        raise ValueError("output must be 'arrow' or 'pandas'")
    projected = _pandas_top_two_inputs(table, by, value, cardinality)
    if projected is None:
        table = _table(table)
    else:
        table, cardinality = projected
    key_index, value_index = _index(table, by), _index(table, value)
    if key_index == value_index:
        raise ValueError("group key and value must have different names")
    keys, values = table.column(key_index), table.column(value_index)
    if keys.type != pa.int32() or values.type != pa.float64():
        raise TypeError("group_top_two requires an int32 key and a float64 value")
    if table.num_rows >= 1 << 32:
        raise NativeError(f.ENOTSUP, "group_top_two supports fewer than 2**32 rows")
    cardinality = _int32_group_bound(keys, cardinality)
    metadata = dict(table.schema.metadata or {})
    metadata.pop(b"pandas", None)
    schema = pa.schema([table.schema.field(i).with_nullable(False) for i in (key_index, value_index)],
                       metadata=metadata or None)
    context = get_context()
    route = execution_route(context, execution)
    native = _native(context, "ma_table_top_k")
    opts = f.TopKOptions(
        struct_size=c.sizeof(f.TopKOptions),
        abi_version=f.ARROW_ABI_VERSION,
        group_order=f.FACTORIZE_SORTED,
        null_placement=f.AT_END,
        float_equivalence=f.EQUIVALENCE_NUMERIC,
        flags=f.GROUP_DROP_NULL_KEYS | f.TOP_K_DROP_NULL_ORDER,
        k=2,
        max_cardinality=cardinality,
    )
    group_col = c.c_int64(0)
    order_col = f.SortKey(1, f.DESCENDING, 0)
    with _borrow_context(context), ExitStack() as resources:
        key_handle = _acquire(context, resources, keys)
        value_handle = _acquire(context, resources, values)
        source = _named_table(context, resources, [key_handle, value_handle], [by, value], table.num_rows)
        out = c.c_void_p()
        context.check(native(context.handle, source, c.byref(group_col), 1,
                             c.byref(order_col), 1, c.byref(opts), route, c.byref(out)))
        resources.callback(context.release, "table", out.value)
        result = _export_table(context, out.value, schema)
    return result.to_pandas() if output == "pandas" else result


# -- left_join_unique (lowered onto ma_table_join / ma_table_join_indexers) ---

def _try_fused_left_join(context, probe_handle, probe_len, build_handle, build_len, payload):
    with ExitStack() as resources:
        try:
            values = _acquire(context, resources, payload)
        except NativeError:
            return None
        left_table = _named_table(context, resources, [probe_handle], ["__k"], probe_len)
        right_table = _named_table(context, resources, [build_handle, values], ["__k", "__v"], build_len)
        lk, rk = c.c_int64(0), c.c_int64(0)
        opts = f.JoinOptions(
            struct_size=c.sizeof(f.JoinOptions),
            abi_version=f.ARROW_ABI_VERSION,
            kind=f.JOIN_LEFT,
            null_keys=f.NULL_KEYS_MATCH,
            uniqueness=f.JOIN_BUILD_UNIQUE,
            flags=0,
            max_output_rows=0,
        )
        out = c.c_void_p()
        try:
            context.check(context.lib.ma_table_join(
                context.handle, left_table, right_table, c.byref(lk), c.byref(rk), 1,
                b"_x", b"_y", c.byref(opts), f.GPU, c.byref(out)))
            resources.callback(context.release, "table", out.value)
            return _table_column_array(context, out.value, 1)
        except NativeError as error:
            if error.status != f.EOOM:
                raise
            return None


def left_join_unique(left, right, on, *, execution=None):
    """Left-join two equally named int64 keys while preserving left row order."""
    left, right = _arrow_table_only(left), _arrow_table_only(right)
    probe, build = _int64_column(left, on), _int64_column(right, on)
    right_fields = [field for field in right.schema if field.name != on]
    names = left.column_names + [field.name for field in right_fields]
    if len(set(names)) != len(names):
        raise ValueError("left and right payload columns must have unique, non-overlapping names")

    context = get_context()
    route = execution_route(context, execution)
    lookup = _native(context, "ma_table_join_indexers")
    with _borrow_context(context), ExitStack() as resources:
        probe_handle = _acquire(context, resources, probe)
        build_handle = _acquire(context, resources, build)
        if (route == f.GPU and len(right_fields) == 1 and right_fields[0].type == pa.int64()
                and getattr(context.lib, "ma_table_join", None) is not None):
            field = right_fields[0]
            data = _try_fused_left_join(context, probe_handle, left.num_rows,
                                        build_handle, right.num_rows, right.column(field.name))
            if data is not None:
                return left.append_column(field.with_nullable(True), data)

        left_table = context.table_create([probe_handle], left.num_rows)
        resources.callback(context.release, "table", left_table)
        right_table = context.table_create([build_handle], right.num_rows)
        resources.callback(context.release, "table", right_table)
        key_idx = c.c_int64(0)
        opts = f.JoinOptions(
            struct_size=c.sizeof(f.JoinOptions),
            abi_version=f.ARROW_ABI_VERSION,
            kind=f.JOIN_LEFT,
            null_keys=f.NULL_KEYS_MATCH,
            uniqueness=f.JOIN_BUILD_UNIQUE,
            flags=0,
            max_output_rows=0,
        )
        idx_out = f.JoinIndexersResult()
        context.check(lookup(context.handle, left_table, right_table, c.byref(key_idx), c.byref(key_idx), 1,
                             c.byref(opts), route, c.byref(idx_out)))
        if idx_out.left_indices:
            context.release("column", idx_out.left_indices)
        indices = context.wrap_column(idx_out.right_indices)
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


# -- group_max_minus_min (lowered onto ma_table_group_aggregate + ma_table_project) --

def _pandas_range_inputs(frame, by, high, low, cardinality, output):
    pd = sys.modules.get("pandas")
    if pd is None or type(frame) is not pd.DataFrame or frame.columns.nlevels != 1 or not frame.columns.is_unique:
        return None
    if not all(isinstance(name, str) and name in frame.columns for name in (by, high, low)):
        return None
    key, a, b = frame[by], frame[high], frame[low]
    if (not isinstance(key, pd.Series) or not isinstance(key.dtype, pd.CategoricalDtype)
            or a.dtype != np.dtype("int32") or b.dtype != np.dtype("int32")):
        return None
    if cardinality is not None:
        raise ValueError("cardinality can only be supplied for integer group codes")
    categories = key.array.categories
    codes = key.array.codes
    if not len(categories):
        if np.any(codes != -1):
            raise NativeError(f.EINVAL, "categorical code outside empty dictionary")
        return None
    if categories.dtype != np.dtype("O") and not isinstance(categories.dtype, pd.StringDtype):
        return None
    if len(categories) > 1 << 20:
        raise ValueError("cardinality must be an integer from 1 through 1,048,576")
    if len(frame) >= 1 << 32:
        raise NativeError(f.ENOTSUP, "group_max_minus_min supports fewer than 2**32 rows")

    dictionary = _label_snapshot(pd, categories, key.dtype.ordered, output)
    if dictionary is None:
        return None
    mask = codes == -1 if _has_negative_code(codes) else None
    key_array = pa.array(codes, mask=mask, type=pa.int32())
    maxima = pa.chunked_array([pa.array(a.to_numpy(copy=False))])
    minima = maxima if high == low else pa.chunked_array([pa.array(b.to_numpy(copy=False))])
    return pa.chunked_array([key_array]), maxima, minima, dictionary, codes.dtype, key.dtype.ordered


def _group_range_arrays(context, key_handle, max_handle, min_handle, rows, cardinality, route, *, as_numpy=False):
    agg_fn = _native(context, "ma_table_group_aggregate")
    with ExitStack() as resources:
        same_measure = max_handle == min_handle
        handles = [key_handle, max_handle] if same_measure else [key_handle, max_handle, min_handle]
        names = ["__k", "__m0"] if same_measure else ["__k", "__m0", "__m1"]
        source = _named_table(context, resources, handles, names, rows)
        key_idx = c.c_int64(0)
        aggs = (f.AggSpec * 2)(
            f.AggSpec(struct_size=c.sizeof(f.AggSpec), abi_version=f.ARROW_ABI_VERSION,
                      op=f.AGG_MAX, flags=0, column=1, aux_column=-1),
            f.AggSpec(struct_size=c.sizeof(f.AggSpec), abi_version=f.ARROW_ABI_VERSION,
                      op=f.AGG_MIN, flags=0, column=1 if same_measure else 2, aux_column=-1),
        )
        agg_names = (c.c_char_p * 2)(b"__max", b"__min")
        agg_opts = f.GroupAggregateOptions(
            struct_size=c.sizeof(f.GroupAggregateOptions),
            abi_version=f.ARROW_ABI_VERSION,
            order=f.FACTORIZE_SORTED,
            overflow_mode=f.OVERFLOW_CHECKED,
            float_equivalence=f.EQUIVALENCE_NUMERIC,
            flags=f.GROUP_DROP_NULL_KEYS,
            max_cardinality=cardinality,
        )
        grouped = c.c_void_p()
        context.check(agg_fn(context.handle, source, c.byref(key_idx), 1, aggs, agg_names, 2,
                             c.byref(agg_opts), route, c.byref(grouped)))
        resources.callback(context.release, "table", grouped.value)

        # H1 (Q7): subtract the <=1M-row int32 max/min arrays directly on CPU
        # instead of launching a second GPU ma_table_project command buffer.
        # int64(int32_max) - int64(int32_min) = 2^32 - 1 never overflows int64.
        codes = _table_column_array(context, grouped.value, 0)
        max_col = _table_column_array(context, grouped.value, 1)
        min_col = _table_column_array(context, grouped.value, 2)
        if max_col.null_count == 0 and min_col.null_count == 0:
            if len(codes) == 0:
                diff_np = np.empty(0, dtype=np.int64)
            else:
                diff_np = max_col.to_numpy(zero_copy_only=True).astype(np.int64)
                diff_np -= min_col.to_numpy(zero_copy_only=True)
            return codes, (diff_np if as_numpy else pa.array(diff_np, type=pa.int64()))
        diffs = pc.subtract(pc.cast(max_col, pa.int64()), pc.cast(min_col, pa.int64()))
        return codes, (diffs.to_pandas() if as_numpy else diffs)


def group_max_minus_min(table, by, max_value, min_value, *, result_name="max_minus_min",
                        cardinality=None, execution=None, output="arrow"):
    """Compute max(max_value) - min(min_value) for each observed non-null key."""
    if output not in ("arrow", "pandas"):
        raise ValueError("output must be 'arrow' or 'pandas'")
    if not isinstance(result_name, str) or result_name == by:
        raise ValueError("result_name must be a string distinct from the group key")
    direct = _pandas_range_inputs(table, by, max_value, min_value, cardinality, output)
    if direct is not None:
        keys, maxima, minima, dictionary, index_dtype, ordered = direct
        context = get_context()
        route = execution_route(context, execution)
        with _borrow_context(context), ExitStack() as resources:
            key_handle = _acquire(context, resources, keys)
            max_handle = _acquire(context, resources, maxima)
            min_handle = max_handle if minima is maxima else _acquire(context, resources, minima)
            if output == "pandas":
                codes, diffs = _group_range_arrays(context, key_handle, max_handle, min_handle,
                                                   len(keys), len(dictionary.categories), route, as_numpy=True)
                pd = sys.modules["pandas"]
                codes_w = _ensure_writable_numpy(codes.to_numpy())
                groups = pd.Categorical.from_codes(codes_w, dtype=dictionary, validate=False)
                return pd.DataFrame({by: groups, result_name: diffs}, copy=False)
            codes, diffs = _group_range_arrays(context, key_handle, max_handle, min_handle,
                                               len(keys), len(dictionary), route)
            dtype = pa.dictionary(pa.from_numpy_dtype(index_dtype), dictionary.type, ordered=ordered)
            dict_keys = pa.DictionaryArray.from_arrays(codes.cast(dtype.index_type), dictionary, ordered=ordered)
            schema = pa.schema([pa.field(by, dtype, nullable=False), pa.field(result_name, pa.int64())])
            return pa.Table.from_arrays([dict_keys, diffs], schema=schema)

    table = _table(table)
    key_index = _index(table, by)
    max_index, min_index = _index(table, max_value), _index(table, min_value)
    maxima, minima = table.column(max_index), table.column(min_index)
    if maxima.type != pa.int32() or minima.type != pa.int32():
        raise TypeError("group_max_minus_min requires two int32 measure columns")
    if table.num_rows >= 1 << 32:
        raise NativeError(f.ENOTSUP, "group_max_minus_min supports fewer than 2**32 rows")
    key_field = table.schema.field(key_index)
    keys = table.column(key_index)
    dictionary = None
    if keys.type != pa.int32():
        if cardinality is not None:
            raise ValueError("cardinality can only be supplied for integer group codes")
        if pa.types.is_string(keys.type) or pa.types.is_large_string(keys.type):
            keys = pc.dictionary_encode(keys)
        elif not pa.types.is_dictionary(keys.type):
            raise TypeError("group_max_minus_min requires a string, categorical or int32 key")
        keys, dictionary = _category_codes(keys)
        cardinality = max(1, len(dictionary))
        if pa.types.is_dictionary(key_field.type):
            key_field = key_field.with_type(pa.dictionary(keys.type, dictionary.type, ordered=key_field.type.ordered))
    bound = _int32_group_bound(keys, cardinality)
    context = get_context()
    route = execution_route(context, execution)
    metadata = dict(table.schema.metadata or {})
    metadata.pop(b"pandas", None)
    with _borrow_context(context), ExitStack() as resources:
        key_handle = _acquire(context, resources, keys if keys.type == pa.int32() else keys.cast(pa.int32()))
        max_handle = _acquire(context, resources, maxima)
        min_handle = max_handle if max_index == min_index else _acquire(context, resources, minima)
        codes, diffs = _group_range_arrays(context, key_handle, max_handle, min_handle,
                                           table.num_rows, bound, route)
        if pa.types.is_dictionary(key_field.type):
            out_keys = pa.DictionaryArray.from_arrays(codes.cast(key_field.type.index_type), dictionary,
                                                      ordered=key_field.type.ordered)
        elif dictionary is not None:
            out_keys = pc.take(dictionary, codes)
        else:
            out_keys = codes
        schema = pa.schema([key_field.with_nullable(False), pa.field(result_name, pa.int64())],
                           metadata=metadata or None)
        result = pa.Table.from_arrays([out_keys, diffs], schema=schema)
    return result.to_pandas() if output == "pandas" else result


# -- group_sum (lowered onto ma_table_group_aggregate) ------------------------

def _pandas_sum_inputs(frame, by, value, output):
    pd = sys.modules.get("pandas")
    if (pd is None or type(frame) is not pd.DataFrame or frame.columns.nlevels != 1 or
            not frame.columns.is_unique or not all(name in frame.columns for name in (*by, value))):
        return None
    if frame[value].dtype != np.dtype("int32"):
        return None
    keys = [frame[name].array for name in by]
    if not all(isinstance(key, pd.Categorical) for key in keys):
        return None
    if any(key.categories.dtype != np.dtype("O") and not isinstance(key.categories.dtype, pd.StringDtype)
           for key in keys):
        return None
    if len(frame) >= 1 << 32:
        raise NativeError(f.ENOTSUP, "categorical group sum supports fewer than 2**32 rows")

    cards, raw_lengths, codes, labels = [], [], [], []
    for key in keys:
        raw = key.codes
        low = int(raw.min()) if raw.size else 0
        raw_lengths.append(len(key.categories))
        cards.append(max(1, len(key.categories)))
        if not len(key.categories):
            if np.any(raw != -1):
                raise NativeError(f.EINVAL, "categorical code outside empty dictionary")
            dictionary = (pd.CategoricalDtype(pd.Index([], dtype=object), ordered=key.ordered)
                          if output == "pandas" else pa.array(key.categories))
        else:
            dictionary = _label_snapshot(pd, key.categories, key.ordered, output)
            if dictionary is None:
                return None
        mask = raw == -1 if low < 0 else None
        codes.append(pa.chunked_array([pa.array(raw, mask=mask)]))
        labels.append(dictionary)
    values = pa.chunked_array([pa.array(frame[value].to_numpy(copy=False))])
    return codes, cards, raw_lengths, labels, [key.ordered for key in keys], values


def _run_native_group_sum(key_columns, values, max_card, overflow, execution):
    context = get_context()
    route = execution_route(context, execution)
    native = _native(context, "ma_table_group_aggregate")
    mode = f.OVERFLOW_CHECKED if overflow == "checked" else f.OVERFLOW_WRAP
    num_keys = len(key_columns)
    with _borrow_context(context), ExitStack() as resources:
        key_handles = [_acquire(context, resources, col) for col in key_columns]
        val_handle = _acquire(context, resources, values)
        if isinstance(max_card, list):
            for h, limit in zip(key_handles, max_card):
                snap = context.export_chunked(h)
                if len(snap) > snap.null_count:
                    if limit == 0:
                        raise NativeError(f.EINVAL, "categorical code outside empty dictionary")
                    bounds = pc.min_max(snap).as_py()
                    if bounds["min"] < 0 or bounds["max"] >= limit:
                        raise NativeError(f.EINVAL, "categorical code outside declared domain")
            card_opt = max(1, max_card[0]) if num_keys == 1 else 0
        else:
            card_opt = int(max_card)
        names = [*(f"__k{i}" for i in range(num_keys)), "__v"]
        source = _named_table(context, resources, [*key_handles, val_handle], names, len(values))
        c_keys = (c.c_int64 * num_keys)(*range(num_keys))
        agg = f.AggSpec(
            struct_size=c.sizeof(f.AggSpec),
            abi_version=f.ARROW_ABI_VERSION,
            op=f.AGG_SUM,
            flags=0,
            column=num_keys,
            aux_column=-1,
        )
        agg_name = c.c_char_p(b"__sum")
        opts = f.GroupAggregateOptions(
            struct_size=c.sizeof(f.GroupAggregateOptions),
            abi_version=f.ARROW_ABI_VERSION,
            order=f.FACTORIZE_FIRST,
            overflow_mode=mode,
            float_equivalence=f.EQUIVALENCE_NUMERIC,
            flags=f.GROUP_DROP_NULL_KEYS,
            max_cardinality=card_opt,
        )
        out = c.c_void_p()
        context.check(native(context.handle, source, c_keys, num_keys, c.byref(agg),
                             c.byref(agg_name), 1, c.byref(opts), route, c.byref(out)))
        resources.callback(context.release, "table", out.value)
        return [_table_column_array(context, out.value, i) for i in range(num_keys + 1)]


def _group_sum_categories(table, by, value, overflow, execution, output, direct):
    if direct is not None:
        codes, _, raw_lengths, labels, ordered, values = direct
        *indices, sums = _run_native_group_sum(codes, values, raw_lengths, overflow, execution)
        if output == "pandas":
            pd = sys.modules["pandas"]
            cols = {name: pd.Categorical.from_codes(idx.to_numpy(), dtype=dtype)
                    for name, idx, dtype in zip(by, indices, labels)}
            cols[value] = sums.to_pandas()
            return pd.DataFrame(cols, copy=True)
        arrays = [pa.DictionaryArray.from_arrays(idx, dictionary, ordered=order)
                  for idx, dictionary, order in zip(indices, labels, ordered)]
        arrays.append(sums)
        fields = [pa.field(name, array.type, nullable=False) for name, array in zip((*by, value), arrays)]
        return pa.Table.from_arrays(arrays, schema=pa.schema(fields))

    key_columns = [table.column(_index(table, name)) for name in by]
    values = table.column(_index(table, value))
    if values.type != pa.int32():
        raise TypeError("categorical group_sum requires an int32 value column")
    if table.num_rows >= 1 << 32:
        raise NativeError(f.ENOTSUP, "categorical group sum supports fewer than 2^32 rows")
    pairs = [_category_codes(key) for key in key_columns]
    codes, dictionaries = zip(*pairs)
    raw_lengths = [len(dictionary) for dictionary in dictionaries]
    *group_codes, sums = _run_native_group_sum(codes, values, raw_lengths, overflow, execution)
    if len(by) == 1:
        dictionaries = [pa.concat_arrays([dictionaries[0]])]
    arrays = [pa.DictionaryArray.from_arrays(indices, labels, ordered=column.type.ordered)
              for indices, labels, column in zip(group_codes, dictionaries, key_columns)]
    arrays.append(sums)
    fields = [table.schema.field(name).with_type(array.type).with_nullable(False)
              for name, array in zip((*by, value), arrays)]
    metadata = dict(table.schema.metadata or {})
    metadata.pop(b"pandas", None)
    result = pa.Table.from_arrays(arrays, schema=pa.schema(fields, metadata=metadata or None))
    return result.to_pandas() if output == "pandas" else result


_HOST_CODE_PA_TO_NP = {
    pa.int8(): (np.dtype("int8"), 1),
    pa.int16(): (np.dtype("int16"), 2),
    pa.int32(): (np.dtype("int32"), 4),
}


def _try_host_single_code_group_sum(table, by_name, value_name, execution, output):
    """S1d: ADR-0022 parallel host single-code group_sum for non-resident mutable foreign arrays.

    Activates strictly under `execution="auto"` (including default `None` when resolved to AUTO).
    Resident Metal tables and explicit `execution="gpu"` / `"cpu"` keep the native snapshot route.
    """
    if isinstance(table, _resident_table_cls()):
        return None
    context = get_context()
    if execution_route(context, execution) != f.AUTO:
        return None
    if context._native is None or not hasattr(context._native.raw, "host_group_sum_codes_i32"):
        return None

    pd = sys.modules.get("pandas")
    if (pd is not None and type(table) is pd.DataFrame and table.columns.nlevels == 1 and
            table.columns.is_unique and by_name in table.columns and value_name in table.columns):
        if table[value_name].dtype != np.dtype("int32"):
            return None
        key = table[by_name].array
        if not isinstance(key, pd.Categorical):
            return None
        if key.categories.dtype != np.dtype("O") and not isinstance(key.categories.dtype, pd.StringDtype):
            return None
        n_rows = len(table)
        if n_rows >= 1 << 32:
            raise NativeError(f.ENOTSUP, "categorical group sum supports fewer than 2**32 rows")
        raw = key.codes
        vals = table[value_name].to_numpy(copy=False)
        if raw.dtype not in (np.dtype("int8"), np.dtype("int16"), np.dtype("int32")):
            return None
        if not (raw.flags.c_contiguous and vals.flags.c_contiguous):
            return None
        card = len(key.categories)
        if card > 65536 or (card > 4096 and n_rows < card):
            return None
        if card == 0:
            dictionary = (pd.CategoricalDtype(pd.Index([], dtype=object), ordered=key.ordered)
                          if output == "pandas" else pa.array(key.categories))
        else:
            dictionary = _label_snapshot(pd, key.categories, key.ordered, output)
            if dictionary is None:
                return None
        if n_rows == 0:
            codes_np = np.empty(0, dtype=raw.dtype)
            sums_np = np.empty(0, dtype=np.int64)
        else:
            st, codes_b, sums_b = context._native.raw.host_group_sum_codes_i32(
                int(raw.ctypes.data), int(vals.ctypes.data), n_rows, card, int(raw.itemsize),
                1, 0, 0, 0, 0,
            )
            if st == f.EINVAL:
                msg = "categorical code outside empty dictionary" if card == 0 else "categorical code outside declared domain"
                raise NativeError(f.EINVAL, msg)
            if st != f.OK:
                return None
            codes_np = np.frombuffer(codes_b, dtype=raw.dtype).copy()
            sums_np = np.frombuffer(sums_b, dtype=np.int64).copy()
        if output == "pandas":
            cols = {
                by_name: pd.Categorical.from_codes(codes_np, dtype=dictionary),
                value_name: sums_np,
            }
            return pd.DataFrame(cols, copy=False)
        idx_arr = pa.array(codes_np)
        dict_arr = pa.DictionaryArray.from_arrays(idx_arr, dictionary, ordered=key.ordered)
        sum_arr = pa.array(sums_np, type=pa.int64())
        fields = [
            pa.field(by_name, dict_arr.type, nullable=False),
            pa.field(value_name, sum_arr.type, nullable=False),
        ]
        return pa.Table.from_arrays([dict_arr, sum_arr], schema=pa.schema(fields))

    if isinstance(table, pa.Table):
        k_idx = table.schema.get_field_index(by_name)
        v_idx = table.schema.get_field_index(value_name)
        if k_idx < 0 or v_idx < 0:
            return None
        kcol = table.column(k_idx)
        vcol = table.column(v_idx)
        if not pa.types.is_dictionary(kcol.type) or vcol.type != pa.int32():
            return None
        dt_info = _HOST_CODE_PA_TO_NP.get(kcol.type.index_type)
        if dt_info is None or kcol.num_chunks != 1 or vcol.num_chunks != 1:
            return None
        n_rows = table.num_rows
        if n_rows >= 1 << 32:
            raise NativeError(f.ENOTSUP, "categorical group sum supports fewer than 2^32 rows")
        kc = kcol.chunk(0)
        vc = vcol.chunk(0)
        idx_arr = kc.indices
        # Keep resident Metal-exported tables on the GPU r8_w1 route.
        if (_lookup_live_resident(context, kcol) is not None or
                _lookup_live_resident(context, vcol) is not None or
                _lookup_live_resident(context, pa.chunked_array([idx_arr])) is not None):
            return None
        labels = kc.dictionary
        card = len(labels)
        if card > 65536 or (card > 4096 and n_rows < card):
            return None
        if labels.null_count or len(labels.unique()) != card:
            raise ValueError("category labels must be distinct and non-null")
        np_dt, code_width = dt_info
        if n_rows == 0:
            codes_np = np.empty(0, dtype=np_dt)
            sums_np = np.empty(0, dtype=np.int64)
        else:
            k_bufs = idx_arr.buffers()
            v_bufs = vc.buffers()
            k_data = k_bufs[1] if len(k_bufs) > 1 else None
            v_data = v_bufs[1] if len(v_bufs) > 1 else None
            if (k_data is None or v_data is None or not k_data.address or not v_data.address or
                    not getattr(k_data, "is_cpu", True) or not getattr(v_data, "is_cpu", True)):
                return None
            if (k_data.size < (idx_arr.offset + n_rows) * code_width or
                    v_data.size < (vc.offset + n_rows) * 4):
                return None
            k_valid_addr = 0
            k_bit_off = 0
            if idx_arr.null_count > 0:
                kv = k_bufs[0]
                if (kv is None or not kv.address or not getattr(kv, "is_cpu", True) or
                        kv.size < (idx_arr.offset + n_rows + 7) // 8):
                    return None
                k_valid_addr = int(kv.address)
                k_bit_off = int(idx_arr.offset)
            v_valid_addr = 0
            v_bit_off = 0
            if vc.null_count > 0:
                vv = v_bufs[0]
                if (vv is None or not vv.address or not getattr(vv, "is_cpu", True) or
                        vv.size < (vc.offset + n_rows + 7) // 8):
                    return None
                v_valid_addr = int(vv.address)
                v_bit_off = int(vc.offset)
            st, codes_b, sums_b = context._native.raw.host_group_sum_codes_i32(
                int(k_data.address + idx_arr.offset * code_width),
                int(v_data.address + vc.offset * 4),
                n_rows, card, code_width, 0,
                k_valid_addr, k_bit_off, v_valid_addr, v_bit_off,
            )
            if st == f.EINVAL:
                msg = "categorical code outside empty dictionary" if card == 0 else "categorical code outside declared domain"
                raise NativeError(f.EINVAL, msg)
            if st != f.OK:
                return None
            codes_np = np.frombuffer(codes_b, dtype=np_dt).copy()
            sums_np = np.frombuffer(sums_b, dtype=np.int64).copy()
        labels_copy = pa.concat_arrays([labels])
        out_dict = pa.DictionaryArray.from_arrays(
            pa.array(codes_np, type=kcol.type.index_type), labels_copy, ordered=kcol.type.ordered
        )
        out_sums = pa.array(sums_np, type=pa.int64())
        fields = [
            table.schema.field(k_idx).with_type(out_dict.type).with_nullable(False),
            table.schema.field(v_idx).with_type(out_sums.type).with_nullable(False),
        ]
        metadata = dict(table.schema.metadata or {})
        metadata.pop(b"pandas", None)
        result = pa.Table.from_arrays([out_dict, out_sums], schema=pa.schema(fields, metadata=metadata or None))
        return result.to_pandas() if output == "pandas" else result

    return None


def group_sum(table, by, value, *, overflow="checked", execution=None, output="arrow"):
    """Sum by an int64 key or one or two categorical keys, in first-observed order."""
    if output not in ("arrow", "pandas"):
        raise ValueError("output must be 'arrow' or 'pandas'")
    if overflow not in ("checked", "wrap"):
        raise ValueError("overflow must be 'checked' or 'wrap'")
    pair = isinstance(by, (list, tuple))
    names = by if pair else (by,)
    if pair and (len(names) != 2 or not all(isinstance(name, str) for name in names)):
        raise ValueError("by must specify two categorical column names")
    if not isinstance(value, str) or not all(isinstance(name, str) for name in names):
        raise TypeError("column names must be strings")
    if len(set([*names, value])) != len(names) + 1:
        raise ValueError("group keys and value must have different names")
    if not pair:
        fast = _try_host_single_code_group_sum(table, by, value, execution, output)
        if fast is not None:
            return fast
    direct = _pandas_sum_inputs(table, names, value, output)
    if direct is not None:
        return _group_sum_categories(table, names, value, overflow, execution, output, direct)
    table = _table(table)
    if pair or pa.types.is_dictionary(table.column(_index(table, by)).type):
        return _group_sum_categories(table, names, value, overflow, execution, output, None)
    keys, values = _int64_column(table, by), _int64_column(table, value)
    arrays = _run_native_group_sum([keys], values, 0, overflow, execution)
    fields = [table.schema.field(name).with_nullable(False) for name in (by, value)]
    result = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
    return result.to_pandas() if output == "pandas" else result
