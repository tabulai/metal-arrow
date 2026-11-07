"""The process-wide native context and PyArrow <-> native conversion.

One context is created lazily on first use: Metal storage when the library and
device support it, CPU storage otherwise. Every native call made through it is
serialized by one lock. The context is released at interpreter exit; Arrow
arrays already exported to PyArrow stay valid afterwards (exports own their
storage independently of the context).
"""
import atexit
import ctypes as c
import os
import threading

import pyarrow as pa

from . import _ffi as f


def execution_route(context, execution):
    if execution is None:
        return f.GPU if context.metal else f.CPU
    return {"cpu": f.CPU, "gpu": f.GPU, "auto": f.AUTO}[execution]


class NativeError(RuntimeError):
    def __init__(self, status, message):
        super().__init__(f"metal-arrow status {status}: {message}")
        self.status = status


from ._startup import default_memory_limit as _default_memory_limit


class Context:
    """A native context plus typed helpers. Handles returned by the helpers
    belong to the caller, who releases them with ``release``."""

    def __init__(self, lib=None, storage=None, memory_limit=None, *, _metal_ready=False):
        self.pid = os.getpid()
        self.lock = threading.RLock()
        # A persistent output slot owns the handle even if Ctrl-C is raised
        # immediately after the native creator returns.
        self._handle_slot = c.c_void_p()
        self.lib = lib if lib is not None else f.load()
        self._slot_release = getattr(self.lib, "ma_context_release_slot", None)
        self._buffer_slot_release = getattr(self.lib, "ma_buffer_release_slot", None)
        limit = memory_limit or _default_memory_limit()
        kinds = [storage] if storage else [f.METAL_STORAGE, f.CPU_STORAGE]
        try:
            for kind in kinds:
                if (storage is None and kind == f.METAL_STORAGE and not _metal_ready
                        and not self._metal_allocates(limit)):
                    continue
                options = f.Options(c.sizeof(f.Options), 1, kind, 0, limit, 0)
                if self.lib.ma_context_create(c.byref(options), c.byref(self._handle_slot)) == 0:
                    self.storage = kind
                    break
            if self.handle is None:
                raise NativeError(-1, "ma_context_create failed for every storage kind")
            self.metal = self.storage == f.METAL_STORAGE
        except BaseException:
            self.close()
            raise

    @property
    def handle(self):
        return self._handle_slot.value

    @handle.setter
    def handle(self, value):
        self._handle_slot.value = value

    def __del__(self):
        # Covers interruption after construction but before the shared context
        # can publish its reference. Never release an inherited process owner.
        try:
            self.close()
        except BaseException:
            pass

    def _release_context_slot(self, slot):
        self._release_owned_slot(slot, self._slot_release, self.lib.ma_context_release)

    def _release_buffer_slot(self, slot):
        self._release_owned_slot(slot, self._buffer_slot_release, self.lib.ma_buffer_release)

    def _release_owned_slot(self, slot, release_slot, legacy_release):
        if not slot.value:
            return
        if os.getpid() != self.pid:
            slot.value = None
            return
        if release_slot is None:
            # Older libraries have only a void release. Detach before invoking
            # it so a signal at return cannot cause a second release.
            handle, slot.value = slot.value, None
            legacy_release(handle)
            return
        interrupted = None
        while slot.value:
            try:
                status = release_slot(c.byref(slot))
            except KeyboardInterrupt as error:
                interrupted = interrupted or error
                continue
            if status:
                raise NativeError(status, "native ownership slot release failed")
        if interrupted is not None:
            raise interrupted

    def _metal_allocates(self, limit):
        """Probe in temporary owners so the kept context has zero counters."""
        options = f.Options(c.sizeof(f.Options), 1, f.METAL_STORAGE, 0, limit, 0)
        probe, buffer = c.c_void_p(), c.c_void_p()
        try:
            if self.lib.ma_context_create(c.byref(options), c.byref(probe)) != 0:
                return False
            return self.lib.ma_buffer_zeros(probe.value, 8, c.byref(buffer)) == 0
        finally:
            try:
                self._release_buffer_slot(buffer)
            finally:
                self._release_context_slot(probe)

    # -- status ----------------------------------------------------------
    def check(self, status):
        if status:
            text = c.create_string_buffer(1024)
            self.lib.ma_context_error_copy(self.handle, text, len(text))
            message = text.value.decode(errors="replace") or self.lib.ma_status_message(status).decode()
            raise NativeError(status, message)

    def counters(self):
        info = f.ExecutionInfo(c.sizeof(f.ExecutionInfo), 1)
        self.check(self.lib.ma_context_execution_info(self.handle, c.byref(info)))
        return {name: getattr(info, name) for name, _ in f.ExecutionInfo._fields_
                if name not in ("struct_size", "abi_version", "reserved")}

    def release(self, kind, handle):
        if handle:
            getattr(self.lib, f"ma_{kind}_release")(handle)

    def close(self):
        # An inherited RLock may be held by a parent thread that no longer
        # exists. Forget the inherited owner before touching any Python lock.
        if os.getpid() != self.pid:
            self._handle_slot.value = None
            return
        with self.lock:
            self._release_context_slot(self._handle_slot)

    # -- PyArrow -> native ------------------------------------------------
    def import_array(self, array, field, *, immutable_bounds=None, execution=None, copy_always=False):
        """Import one pa.Array and return (column handle, copied bytes).

        For the strict integer import the Arrow owner must pin both immutable
        allocations. Bounds are (values base, size, validity base, size).
        """
        options = None
        if copy_always:
            if immutable_bounds is not None:
                raise ValueError("a private snapshot cannot borrow immutable buffers")
            # This call imports one array. Force independent values and validity
            # even if the input points into a recognized native export.
            options = c.byref(f.ArrowImportOptions(c.sizeof(f.ArrowImportOptions), f.ARROW_ABI_VERSION,
                                                   f.COPY_ALWAYS, 0, 1, len(array)))
        exported, schema = f.ArrowArray(), f.ArrowSchema()
        handle = c.c_void_p()
        try:
            array._export_to_c(c.addressof(exported))
            field._export_to_c(c.addressof(schema))
            if immutable_bounds is None and execution == f.GPU and hasattr(self.lib, "ma_column_import_for_execution"):
                self.check(self.lib.ma_column_import_for_execution(self.handle, c.byref(exported), c.byref(schema),
                                                                   options, execution, c.byref(handle)))
            elif immutable_bounds is None:
                self.check(self.lib.ma_column_import(self.handle, c.byref(exported), c.byref(schema),
                                                     options, c.byref(handle)))
            else:
                self.check(self.lib.ma_column_import_integer_nocopy(self.handle, c.byref(exported), c.byref(schema),
                                                                    *immutable_bounds, c.byref(handle)))
        finally:
            f.release_export(exported)
            f.release_export(schema)
        info = f.ColumnInfo(c.sizeof(f.ColumnInfo), 1)
        self.lib.ma_column_get_info(handle.value, c.byref(info))
        return handle.value, info.copied_bytes

    def import_chunked(self, chunked, *, import_array=None):
        """pa.ChunkedArray -> (chunked handle, copied bytes)."""
        field = pa.field("", chunked.type)
        if import_array is None:
            import_array = self.import_array
        chunks, copied = [], 0
        try:
            for chunk in chunked.chunks:
                handle, nbytes = import_array(chunk, field)
                chunks.append(handle)
                copied += nbytes
            schema = f.ArrowSchema()
            field._export_to_c(c.addressof(schema))
            out = c.c_void_p()
            try:
                self.check(self.lib.ma_chunked_create(self.handle, c.byref(schema),
                                                      (c.c_void_p * max(len(chunks), 1))(*chunks),
                                                      len(chunks), c.byref(out)))
            finally:
                f.release_export(schema)
        finally:
            for handle in chunks:  # the chunked collection retains its chunks
                self.release("column", handle)
        return out.value, copied

    def snapshot_i64_for_gpu(self, chunked):
        """Snapshot all chunks of a fact column in one synchronous, borrowing C call."""
        chunks = (f.ArrowArray * chunked.num_chunks)()
        schema = f.ArrowSchema()
        out, copied = c.c_void_p(), c.c_uint64()
        try:
            pa.field("", chunked.type)._export_to_c(c.addressof(schema))
            for array, descriptor in zip(chunked.iterchunks(), chunks, strict=True):
                array._export_to_c(c.addressof(descriptor))
            self.check(self.lib.ma_chunked_snapshot_i64_for_gpu(self.handle, c.byref(schema), chunks, len(chunks),
                                                                c.byref(out), c.byref(copied)))
        finally:
            for descriptor in chunks:
                f.release_export(descriptor)
            f.release_export(schema)
        return out.value, copied.value

    def table_create(self, chunked_handles, num_rows):
        """A table over already-imported chunked columns (fields must match exactly,
        so the columns' own unnamed fields are reused)."""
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
            self.check(self.lib.ma_table_create(self.handle, c.byref(schema),
                                                (c.c_void_p * len(chunked_handles))(*chunked_handles),
                                                len(chunked_handles), num_rows, c.byref(out)))
        finally:
            f.release_export(schema)
        return out.value

    # -- native -> PyArrow ------------------------------------------------
    def wrap_column(self, column):
        """Consume one native column and return a caller-owned, one-chunk collection."""
        schema = f.ArrowSchema()
        out = c.c_void_p()
        try:
            self.check(self.lib.ma_column_export_schema(column, c.byref(schema)))
            self.check(self.lib.ma_chunked_create(self.handle, c.byref(schema),
                                                  (c.c_void_p * 1)(column), 1, c.byref(out)))
        finally:
            f.release_export(schema)
            self.release("column", column)
        return out.value

    def export_column(self, handle):
        array, schema = f.ArrowArray(), f.ArrowSchema()
        self.check(self.lib.ma_column_export(handle, c.byref(array), c.byref(schema)))
        try:
            field = pa.Field._import_from_c(c.addressof(schema))
            return pa.Array._import_from_c(c.addressof(array), field.type)
        finally:
            f.release_export(array)
            f.release_export(schema)

    def export_chunked(self, handle, type=None):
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
        out = c.c_void_p()
        self.check(self.lib.ma_chunked_take(self.handle, values, indices, execution, c.byref(out)))
        return out.value

    def chunked_filter(self, values, selection, execution, null_selection=f.DROP):
        out = c.c_void_p()
        self.check(self.lib.ma_chunked_filter(self.handle, values, selection, null_selection, execution,
                                              c.byref(out)))
        return out.value

    def chunked_sort_indices(self, values, ascending, nulls_first, execution):
        out = c.c_void_p()
        self.check(self.lib.ma_chunked_sort_indices(self.handle, values,
                                                    f.ASCENDING if ascending else f.DESCENDING,
                                                    f.AT_START if nulls_first else f.AT_END, execution,
                                                    c.byref(out)))
        return out.value

    def table_sort_indices(self, table, ascending, nulls_first, execution):
        keys = (f.SortKey * len(ascending))(*(SortKeyFor(i, a) for i, a in enumerate(ascending)))
        out = c.c_void_p()
        self.check(self.lib.ma_table_sort_indices(self.handle, table, keys, len(ascending),
                                                  f.AT_START if nulls_first else f.AT_END, execution,
                                                  c.byref(out)))
        return out.value


def SortKeyFor(column, ascending):
    return f.SortKey(column, f.ASCENDING if ascending else f.DESCENDING, 0)


_lock = threading.Lock()
_context = None


def _after_fork():
    global _lock
    # A thread holding this Python lock does not survive in the child. Native
    # process guards still decide whether a newly requested operation is valid.
    _lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _get_context(*, library=None, metal_ready=False):
    global _context
    with _lock:
        if _context is None or _context.pid != os.getpid() or _context.handle is None:
            arguments = {"lib": f.load(_library=library)} if library is not None else {}
            if metal_ready:
                arguments["_metal_ready"] = True
            _context = Context(**arguments)
        return _context


def get_context():
    """The shared context, created on first use (and again after a fork)."""
    return _get_context()


def _close():
    global _context
    from . import _residency
    _residency.clear()
    if _context is not None:
        _context.close()
        _context = None


atexit.register(_close)
