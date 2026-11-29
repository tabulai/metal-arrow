"""The process-wide native context and PyArrow <-> native conversion.

One context is created lazily on first use: Metal storage when the library and
device support it, CPU storage otherwise. Native calls retain the context via
``borrow()`` and release the GIL when ``_ma_native`` is bound. The context is
released at interpreter exit; Arrow arrays already exported to PyArrow stay
valid afterwards (exports own their storage independently of the context).
"""
import atexit
import ctypes as c
import os
import threading

import pyarrow as pa

from . import _ffi as f, _native


def execution_route(context, execution):
    if execution is None:
        return f.GPU if context.metal else f.CPU
    return {"cpu": f.CPU, "gpu": f.GPU, "auto": f.AUTO}[execution]


class NativeError(RuntimeError):
    def __init__(self, status, message):
        super().__init__(f"metal-arrow status {status}: {message}")
        self.status = status


def _default_memory_limit():
    if os.environ.get("MA_MEMORY_LIMIT"):
        return int(os.environ["MA_MEMORY_LIMIT"])
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 4
    except (ValueError, OSError):
        return 8 << 30


_borrow_tls = threading.local()


def _thread_borrows():
    pid = os.getpid()
    if getattr(_borrow_tls, "pid", None) != pid:
        _borrow_tls.pid = pid
        _borrow_tls.borrows = {}
    return _borrow_tls.borrows


class _ContextBorrow:
    """Thread-safe context handle lease retaining ma_context* without serializing native execution."""

    __slots__ = ("_ctx", "_key", "_entered")

    def __init__(self, ctx):
        self._ctx = ctx
        self._key = id(ctx)
        self._entered = False

    def __enter__(self):
        ctx = self._ctx
        borrows = _thread_borrows()
        entry = borrows.get(self._key)
        if entry is not None:
            entry[1] += 1
            self._entered = True
            return entry[0]
        # Check before taking the lock: another thread may have held an
        # inherited context's lock when this process forked.
        if ctx.pid != os.getpid():
            raise NativeError(f.ESTATE, "inherited context is unusable after fork")
        with ctx.lock:
            handle = ctx.handle
            if not handle:
                raise NativeError(f.ESTATE, "context is closed")
            if ctx.use_native("ma_context_retain", "ma_context_release"):
                native = ctx._native
                native.retain_handle(_native.HANDLE_CONTEXT, handle)
            else:
                native = None
                retain = getattr(ctx.lib, "ma_context_retain", None)
                if retain is not None:
                    retain(handle)
        borrows[self._key] = [handle, 1, native]
        self._entered = True
        return handle

    def __exit__(self, *_):
        if not self._entered:
            return
        self._entered = False
        borrows = _thread_borrows()
        entry = borrows.get(self._key)
        if entry is None:
            return
        entry[1] -= 1
        if entry[1] <= 0:
            handle, _, native = borrows.pop(self._key)
            ctx = self._ctx
            if handle and ctx.pid == os.getpid():
                if native is not None:
                    native.release_handle(_native.HANDLE_CONTEXT, handle)
                else:
                    release = getattr(ctx.lib, "ma_context_release", None)
                    if release is not None:
                        release(handle)


class Context:
    """A native context plus typed helpers. Handles returned by the helpers
    belong to the caller, who releases them with ``release``."""

    def __init__(self, lib=None, storage=None, memory_limit=None):
        self.lib = lib if lib is not None else f.load()
        if lib is None and isinstance(self.lib, c.CDLL):
            self._default_lib = self.lib
            self._cfunc_type = type(self.lib.ma_status_message)
            lib_name = getattr(self.lib, "_name", None)
            self._native = _native.bind(lib_name or f.library_path())
        else:
            self._default_lib = None
            self._cfunc_type = None
            self._native = None
        self.lock = threading.RLock()
        self.pid = os.getpid()
        self.handle = None
        limit = memory_limit or _default_memory_limit()
        kinds = [storage] if storage else [f.METAL_STORAGE, f.CPU_STORAGE]
        for kind in kinds:
            # A core built without Metal accepts a Metal-storage context but
            # cannot allocate in it, so the automatic choice probes first.
            if storage is None and kind == f.METAL_STORAGE and not self._metal_allocates(limit):
                continue
            options = f.Options(c.sizeof(f.Options), 1, kind, 0, limit, 0)
            handle = c.c_void_p()
            if self.lib.ma_context_create(c.byref(options), c.byref(handle)) == 0:
                self.handle, self.storage = handle.value, kind
                break
        if self.handle is None:
            raise NativeError(-1, "ma_context_create failed for every storage kind")
        self.metal = self.storage == f.METAL_STORAGE

    def _metal_allocates(self, limit):
        """Probes a Metal allocation in a throwaway context, so the context
        kept afterwards starts with no counters, cache or peak."""
        options = f.Options(c.sizeof(f.Options), 1, f.METAL_STORAGE, 0, limit, 0)
        probe = c.c_void_p()
        if self.lib.ma_context_create(c.byref(options), c.byref(probe)) != 0:
            return False
        try:
            buffer = c.c_void_p()
            status = self.lib.ma_buffer_zeros(probe.value, 8, c.byref(buffer))
            if buffer.value:
                self.lib.ma_buffer_release(buffer.value)
            return status == 0
        finally:
            self.lib.ma_context_release(probe.value)

    def use_native(self, *fn_names):
        native = getattr(self, "_native", None)
        if native is None or getattr(self, "_default_lib", None) is not self.lib:
            return False
        cfunc_type = getattr(self, "_cfunc_type", None)
        if cfunc_type is None:
            return False
        lib = self.lib
        for name in fn_names:
            if type(getattr(lib, name, None)) is not cfunc_type:
                return False
        return True

    def borrow(self):
        """Retain ``ma_context*`` for concurrent native execution without holding ``self.lock``."""
        return _ContextBorrow(self)

    def _active_handle(self):
        entry = _thread_borrows().get(id(self))
        if entry is not None:
            return entry[0]
        return self.handle

    # -- status ----------------------------------------------------------
    def _raise_status(self, status, message=""):
        if status:
            if isinstance(message, bytes):
                message = message.decode(errors="replace")
            if not message:
                ctx_h = self._active_handle()
                if ctx_h and self.pid == os.getpid():
                    text = c.create_string_buffer(1024)
                    self.lib.ma_context_error_copy(ctx_h, text, len(text))
                    message = text.value.decode(errors="replace")
            if not message:
                raw = self.lib.ma_status_message(status)
                message = raw.decode(errors="replace") if isinstance(raw, bytes) else (raw or "")
            raise NativeError(status, message)

    def check(self, status):
        self._raise_status(status)

    def counters(self):
        with self.borrow() as ctx_h:
            if self.use_native("ma_context_execution_info"):
                st, err, info_dict = self._native.context_execution_info(ctx_h)
                self._raise_status(st, err)
                return info_dict
            info = f.ExecutionInfo(c.sizeof(f.ExecutionInfo), 1)
            self.check(self.lib.ma_context_execution_info(ctx_h, c.byref(info)))
            return {name: getattr(info, name) for name, _ in f.ExecutionInfo._fields_
                    if name not in ("struct_size", "abi_version", "reserved")}

    def release(self, kind, handle):
        if handle:
            if self.use_native(f"ma_{kind}_release"):
                self._native.release_handle(kind, handle)
            else:
                getattr(self.lib, f"ma_{kind}_release")(handle)

    def close(self):
        if os.getpid() != self.pid:
            # Another process's context: never wait on its inherited lock
            # or release its handle.
            self.handle = None
            return
        with self.lock:
            handle = self.handle
            self.handle = None
            if handle is not None:
                if self.use_native("ma_context_release"):
                    self._native.release_handle(_native.HANDLE_CONTEXT, handle)
                else:
                    self.lib.ma_context_release(handle)

    # -- PyArrow -> native ------------------------------------------------
    def import_array(self, array, field, *, immutable_bounds=None):
        """Import one pa.Array and return (column handle, copied bytes).

        For the strict integer import the Arrow owner must pin both immutable
        allocations. Bounds are (values base, size, validity base, size).
        """
        with self.borrow() as ctx_h:
            if immutable_bounds is None and self.use_native("ma_column_import", "ma_column_get_info"):
                schema_cap = field.__arrow_c_schema__()
                _, array_cap = array.__arrow_c_array__()
                st, err, payload = self._native.import_column_capsules_with_copied(ctx_h, schema_cap, array_cap)
                self._raise_status(st, err)
                return payload
            exported, schema = f.ArrowArray(), f.ArrowSchema()
            handle = c.c_void_p()
            try:
                array._export_to_c(c.addressof(exported))
                field._export_to_c(c.addressof(schema))
                if immutable_bounds is None:
                    self.check(self.lib.ma_column_import(ctx_h, c.byref(exported), c.byref(schema),
                                                         None, c.byref(handle)))
                else:
                    self.check(self.lib.ma_column_import_integer_nocopy(ctx_h, c.byref(exported), c.byref(schema),
                                                                        *immutable_bounds, c.byref(handle)))
            finally:
                f.release_export(exported)
                f.release_export(schema)
            info = f.ColumnInfo(c.sizeof(f.ColumnInfo), 1)
            self.lib.ma_column_get_info(handle.value, c.byref(info))
            return handle.value, info.copied_bytes

    def import_chunked(self, chunked, *, import_array=None):
        """pa.ChunkedArray -> (chunked handle, copied bytes)."""
        with self.borrow() as ctx_h:
            if (import_array is None
                    and "import_array" not in self.__dict__
                    and type(self).import_array is Context.import_array
                    and hasattr(chunked, "__arrow_c_stream__")
                    and self.use_native("ma_chunked_import_stream", "ma_chunked_get_info",
                                        "ma_chunked_get_chunk", "ma_column_get_info", "ma_column_release")):
                stream_cap = chunked.__arrow_c_stream__()
                st, err, payload = self._native.import_chunked_stream_with_copied(ctx_h, stream_cap)
                self._raise_status(st, err)
                return payload
            field = pa.field("", chunked.type)
            if import_array is None:
                import_array = self.import_array
            chunks, copied = [], 0
            try:
                for chunk in chunked.chunks:
                    handle, nbytes = import_array(chunk, field)
                    chunks.append(handle)
                    copied += nbytes
                if self.use_native("ma_chunked_create"):
                    schema_cap = field.__arrow_c_schema__()
                    st, err, out_h = self._native.chunked_create(ctx_h, schema_cap, chunks)
                    self._raise_status(st, err)
                    return out_h, copied
                schema = f.ArrowSchema()
                field._export_to_c(c.addressof(schema))
                out = c.c_void_p()
                try:
                    self.check(self.lib.ma_chunked_create(ctx_h, c.byref(schema),
                                                          (c.c_void_p * max(len(chunks), 1))(*chunks),
                                                          len(chunks), c.byref(out)))
                finally:
                    f.release_export(schema)
            finally:
                for handle in chunks:  # the chunked collection retains its chunks
                    self.release("column", handle)
            return out.value, copied

    def table_create(self, chunked_handles, num_rows):
        """A table over already-imported chunked columns (fields must match exactly,
        so the columns' own unnamed fields are reused)."""
        with self.borrow() as ctx_h:
            if self.use_native("ma_chunked_export_schema", "ma_table_create"):
                st, err, tbl_h = self._native.table_create(ctx_h, None, chunked_handles, num_rows)
                self._raise_status(st, err)
                return tbl_h
            fields = []
            for handle in chunked_handles:
                schema = f.ArrowSchema()
                self.check(self.lib.ma_chunked_export_schema(handle, c.byref(schema)))
                try:
                    fields.append(pa.Field._import_from_c(c.addressof(schema)))
                finally:
                    f.release_export(schema)
            schema = f.ArrowSchema()
            pa.schema(fields)._export_to_c(c.addressof(schema))
            out = c.c_void_p()
            try:
                self.check(self.lib.ma_table_create(ctx_h, c.byref(schema),
                                                    (c.c_void_p * len(chunked_handles))(*chunked_handles),
                                                    len(chunked_handles), num_rows, c.byref(out)))
            finally:
                f.release_export(schema)
            return out.value

    # -- native -> PyArrow ------------------------------------------------
    def wrap_column(self, column):
        """Consume one native column and return a caller-owned, one-chunk collection."""
        with self.borrow() as ctx_h:
            if self.use_native("ma_column_export_schema", "ma_chunked_create", "ma_column_release"):
                try:
                    st, err, out_h = self._native.chunked_create(ctx_h, None, (column,))
                    self._raise_status(st, err)
                    return out_h
                finally:
                    self.release("column", column)
            schema = f.ArrowSchema()
            out = c.c_void_p()
            try:
                self.check(self.lib.ma_column_export_schema(column, c.byref(schema)))
                self.check(self.lib.ma_chunked_create(ctx_h, c.byref(schema),
                                                      (c.c_void_p * 1)(column), 1, c.byref(out)))
            finally:
                f.release_export(schema)
                self.release("column", column)
            return out.value

    def export_column(self, handle):
        if self.use_native("ma_column_export"):
            st, err, caps = self._native.export_column_array_capsules(handle)
            self._raise_status(st, err)
            schema_cap, array_cap = caps
            return pa.Array._import_from_c_capsule(schema_cap, array_cap)
        array, schema = f.ArrowArray(), f.ArrowSchema()
        self.check(self.lib.ma_column_export(handle, c.byref(array), c.byref(schema)))
        try:
            field = pa.Field._import_from_c(c.addressof(schema))
            return pa.Array._import_from_c(c.addressof(array), field.type)
        finally:
            f.release_export(array)
            f.release_export(schema)

    def export_chunked(self, handle, type=None):
        if ("export_column" not in self.__dict__
                and self.__class__.export_column is Context.export_column
                and self.use_native("ma_chunked_export_stream")):
            st, err, stream_cap = self._native.export_chunked_stream_capsule(handle)
            self._raise_status(st, err)
            result = pa.ChunkedArray._import_from_c_capsule(stream_cap)
            if type is not None and result.type != type:
                return pa.chunked_array(result.chunks, type=type)
            return result
        info = f.ChunkedInfo(c.sizeof(f.ChunkedInfo), 1)
        self.check(self.lib.ma_chunked_get_info(handle, c.byref(info)))
        if type is None:
            schema = f.ArrowSchema()
            self.check(self.lib.ma_chunked_export_schema(handle, c.byref(schema)))
            try:
                type = pa.Field._import_from_c(c.addressof(schema)).type
            finally:
                f.release_export(schema)
        chunks = []
        for index in range(info.num_chunks):
            chunk = c.c_void_p()
            self.check(self.lib.ma_chunked_get_chunk(handle, index, c.byref(chunk)))
            try:
                chunks.append(self.export_column(chunk.value))
            finally:
                self.release("column", chunk.value)
        return pa.chunked_array(chunks, type=type)

    # -- operations (return new native handles) ---------------------------
    def chunked_take(self, values, indices, execution):
        with self.borrow() as ctx_h:
            if self.use_native("ma_chunked_take"):
                st, err, out_h = self._native.chunked_take(ctx_h, values, indices, execution)
                self._raise_status(st, err)
                return out_h
            out = c.c_void_p()
            self.check(self.lib.ma_chunked_take(ctx_h, values, indices, execution, c.byref(out)))
            return out.value

    def chunked_filter(self, values, selection, execution, null_selection=f.DROP):
        with self.borrow() as ctx_h:
            if self.use_native("ma_chunked_filter"):
                st, err, out_h = self._native.chunked_filter(ctx_h, values, selection, null_selection, execution)
                self._raise_status(st, err)
                return out_h
            out = c.c_void_p()
            self.check(self.lib.ma_chunked_filter(ctx_h, values, selection, null_selection, execution,
                                                  c.byref(out)))
            return out.value

    def chunked_sort_indices(self, values, ascending, nulls_first, execution):
        order = f.ASCENDING if ascending else f.DESCENDING
        placement = f.AT_START if nulls_first else f.AT_END
        with self.borrow() as ctx_h:
            if self.use_native("ma_chunked_sort_indices"):
                st, err, out_h = self._native.chunked_sort_indices(ctx_h, values, order, placement, execution)
                self._raise_status(st, err)
                return out_h
            out = c.c_void_p()
            self.check(self.lib.ma_chunked_sort_indices(ctx_h, values, order, placement, execution, c.byref(out)))
            return out.value

    def table_sort_indices(self, table, ascending, nulls_first, execution):
        keys = (f.SortKey * len(ascending))(*(SortKeyFor(i, a) for i, a in enumerate(ascending)))
        placement = f.AT_START if nulls_first else f.AT_END
        with self.borrow() as ctx_h:
            if self.use_native("ma_table_sort_indices"):
                st, err, out_h = self._native.table_sort_indices(ctx_h, table, bytes(keys), placement, execution)
                self._raise_status(st, err)
                return out_h
            out = c.c_void_p()
            self.check(self.lib.ma_table_sort_indices(ctx_h, table, keys, len(ascending),
                                                      placement, execution, c.byref(out)))
            return out.value


def SortKeyFor(column, ascending):
    return f.SortKey(column, f.ASCENDING if ascending else f.DESCENDING, 0)


_lock = threading.Lock()
_context = None


def get_context():
    """The shared context, created on first use (and again after a fork).

    A forked child gets a CPU-storage context: the native library never
    initializes Metal in a process that forked without exec.
    """
    global _context
    with _lock:
        if _context is None or _context.pid != os.getpid():
            # A context inherited through fork must not be used or released.
            _context = Context()
        return _context


def _after_fork_in_child():
    # Another thread may have held the lock at fork, for example while
    # creating the first context; the child would wait for it forever.
    global _lock
    _lock = threading.Lock()


os.register_at_fork(after_in_child=_after_fork_in_child)


def _close():
    global _context
    from . import _residency
    _residency.clear()
    if _context is not None:
        _context.close()
        _context = None


atexit.register(_close)
