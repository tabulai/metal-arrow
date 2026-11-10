"""First-class Metal-resident Column, Table, and GroupBy with Arrow PyCapsule,
Arrow C Device, and DLPack (v0.8 & v1.0) zero-copy protocols."""

from collections import namedtuple
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
import ctypes as c
from numbers import Integral
import os
import sys
import weakref

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from . import _ffi as f
from ._aggregate import (
    _BINARY_AGGS,
    _UNARY_AGGS,
    _arrow_dictionary_to_categorical,
    _finish as _finish_agg,
    _group_keys,
    _parse_aggregates,
)
from ._context import NativeError, execution_route, get_context
from ._join import _JOIN_KINDS, _NULL_MODES, _UNIQUENESS_MODES
from .relational import (
    Expr,
    _BINARY_OPS,
    _UNARY_OPS,
    _borrow_context,
    _compile_expr,
    _expr_node,
    _index,
    _named_table,
    _native,
    _parse_order_keys,
    _predicate,
    _project_options,
)

__all__ = [
    "BufferInfo",
    "Column",
    "Table",
    "GroupBy",
    "column",
    "table",
    "from_arrow",
    "from_polars",
    "from_pandas",
    "from_dlpack",
]

BufferInfo = namedtuple(
    "BufferInfo",
    ("storage_kind", "host_address", "metal_buffer_address", "byte_offset", "byte_length"),
)

# Arrow C Device constants (https://arrow.apache.org/docs/format/CDeviceDataInterface.html)
ARROW_DEVICE_CPU = 1
ARROW_DEVICE_METAL = 8

# DLPack device & dtype constants
KDL_CPU = 1
KDL_METAL = 8
KDL_INT = 0
KDL_UINT = 1
KDL_FLOAT = 2
DLPACK_FLAG_READ_ONLY = 1
DLPACK_FLAG_IS_COPIED = 2


class _UnsupportedDeviceError(BufferError, NotImplementedError):
    """Raised when Metal device export is requested on a CPU-only context."""


# ---------------------------------------------------------------------------
# Private CPython C-API bindings for the ctypes fallback path
# ---------------------------------------------------------------------------

_py = c.PyDLL(None)
_py_raw = c.PyDLL(None)
_libc = c.CDLL(None)

_PyCapsule_New = _py.PyCapsule_New
_PyCapsule_New.argtypes = [c.c_void_p, c.c_char_p, c.c_void_p]
_PyCapsule_New.restype = c.py_object

_PyCapsule_GetPointer = _py.PyCapsule_GetPointer
_PyCapsule_GetPointer.argtypes = [c.py_object, c.c_char_p]
_PyCapsule_GetPointer.restype = c.c_void_p

_PyCapsule_GetName = _py.PyCapsule_GetName
_PyCapsule_GetName.argtypes = [c.py_object]
_PyCapsule_GetName.restype = c.c_char_p

_PyCapsule_SetName = _py.PyCapsule_SetName
_PyCapsule_SetName.argtypes = [c.py_object, c.c_char_p]
_PyCapsule_SetName.restype = c.c_int

_PyCapsule_GetPointer_Raw = _py_raw.PyCapsule_GetPointer
_PyCapsule_GetPointer_Raw.argtypes = [c.c_void_p, c.c_char_p]
_PyCapsule_GetPointer_Raw.restype = c.c_void_p

_PyCapsule_IsValid_Raw = _py_raw.PyCapsule_IsValid
_PyCapsule_IsValid_Raw.argtypes = [c.c_void_p, c.c_char_p]
_PyCapsule_IsValid_Raw.restype = c.c_int

_PyErr_GetRaisedException_Raw = _py_raw.PyErr_GetRaisedException
_PyErr_GetRaisedException_Raw.argtypes = []
_PyErr_GetRaisedException_Raw.restype = c.c_void_p

_Py_DecRef_Raw = _py_raw.Py_DecRef
_Py_DecRef_Raw.argtypes = [c.c_void_p]
_Py_DecRef_Raw.restype = None

_PyMem_RawCalloc = _libc.calloc
_PyMem_RawCalloc.argtypes = [c.c_size_t, c.c_size_t]
_PyMem_RawCalloc.restype = c.c_void_p

_PyMem_RawFree = _libc.free
_PyMem_RawFree.argtypes = [c.c_void_p]
_PyMem_RawFree.restype = None

# Capsule name byte constants (must stay alive at module scope)
_CAP_ARROW_SCHEMA = b"arrow_schema"
_CAP_ARROW_ARRAY = b"arrow_array"
_CAP_ARROW_STREAM = b"arrow_array_stream"
_CAP_ARROW_DEVICE_ARRAY = b"arrow_device_array"
_CAP_DLTENSOR = b"dltensor"
_CAP_USED_DLTENSOR = b"used_dltensor"
_CAP_DLTENSOR_VER = b"dltensor_versioned"
_CAP_USED_DLTENSOR_VER = b"used_dltensor_versioned"


class _ArrowDeviceArray(c.Structure):
    _fields_ = [
        ("array", f.ArrowArray),
        ("device_id", c.c_int64),
        ("device_type", c.c_int32),
        ("sync_event", c.c_void_p),
        ("reserved", c.c_int64 * 3),
    ]


assert c.sizeof(_ArrowDeviceArray) == 128


class _DLDevice(c.Structure):
    _fields_ = [("device_type", c.c_int32), ("device_id", c.c_int32)]


class _DLDataType(c.Structure):
    _fields_ = [("code", c.c_uint8), ("bits", c.c_uint8), ("lanes", c.c_uint16)]


class _DLTensor(c.Structure):
    _fields_ = [
        ("data", c.c_void_p),
        ("device", _DLDevice),
        ("ndim", c.c_int32),
        ("dtype", _DLDataType),
        ("shape", c.POINTER(c.c_int64)),
        ("strides", c.POINTER(c.c_int64)),
        ("byte_offset", c.c_uint64),
    ]


class _DLPackVersion(c.Structure):
    _fields_ = [("major", c.c_uint32), ("minor", c.c_uint32)]


class _DLManagedTensor(c.Structure):
    _fields_ = [
        ("dl_tensor", _DLTensor),
        ("manager_ctx", c.c_void_p),
        ("deleter", c.c_void_p),
    ]


class _DLManagedTensorVersioned(c.Structure):
    _fields_ = [
        ("version", _DLPackVersion),
        ("manager_ctx", c.c_void_p),
        ("deleter", c.c_void_p),
        ("flags", c.c_uint64),
        ("dl_tensor", _DLTensor),
    ]


class _DLPackLegacyBlock(c.Structure):
    _fields_ = [
        ("managed", _DLManagedTensor),
        ("shape", c.c_int64 * 1),
        ("strides", c.c_int64 * 1),
        ("view_release", c.c_void_p),
        ("view_owner", c.c_void_p),
        ("arrow_array", f.ArrowArray),
        ("pid", c.c_int64),
    ]


class _DLPackVersionedBlock(c.Structure):
    _fields_ = [
        ("managed", _DLManagedTensorVersioned),
        ("shape", c.c_int64 * 1),
        ("strides", c.c_int64 * 1),
        ("view_release", c.c_void_p),
        ("view_owner", c.c_void_p),
        ("arrow_array", f.ArrowArray),
        ("pid", c.c_int64),
    ]


# IMPORTANT: Use c_void_p (not py_object) for PyCapsule_Destructor so ctypes
# never resurrects a 0-refcount capsule via Py_INCREF/Py_DECREF during tp_dealloc!
_CAPSULE_DTOR_TYPE = c.CFUNCTYPE(None, c.c_void_p)
_DLPACK_DELETER_TYPE = c.CFUNCTYPE(None, c.c_void_p)


def _bind_dtors():
    cast = c.cast
    ArrowSchema_p = c.POINTER(f.ArrowSchema)
    ArrowArray_p = c.POINTER(f.ArrowArray)
    ArrowStream_p = c.POINTER(f.ArrowArrayStream)
    ArrowDevArray_p = c.POINTER(_ArrowDeviceArray)
    LegacyBlock_p = c.POINTER(_DLPackLegacyBlock)
    VerBlock_p = c.POINTER(_DLPackVersionedBlock)
    owner_cb_t = c.CFUNCTYPE(None, c.c_void_p)
    getpid = os.getpid
    release_export = f.release_export
    get_exc = _PyErr_GetRaisedException_Raw
    dec_ref = _Py_DecRef_Raw
    is_valid = _PyCapsule_IsValid_Raw
    get_ptr = _PyCapsule_GetPointer_Raw
    raw_free = _PyMem_RawFree
    cap_schema = _CAP_ARROW_SCHEMA
    cap_array = _CAP_ARROW_ARRAY
    cap_stream = _CAP_ARROW_STREAM
    cap_dev = _CAP_ARROW_DEVICE_ARRAY
    cap_dlt = _CAP_DLTENSOR
    cap_dlt_ver = _CAP_DLTENSOR_VER

    @_CAPSULE_DTOR_TYPE
    def schema_dtor(cap_raw):
        saved = get_exc()
        try:
            if cap_raw and is_valid(cap_raw, cap_schema):
                ptr = get_ptr(cap_raw, cap_schema)
                if ptr:
                    sc = cast(ptr, ArrowSchema_p)
                    release_export(sc.contents)
                    raw_free(ptr)
        finally:
            if saved:
                dec_ref(saved)

    @_CAPSULE_DTOR_TYPE
    def array_dtor(cap_raw):
        saved = get_exc()
        try:
            if cap_raw and is_valid(cap_raw, cap_array):
                ptr = get_ptr(cap_raw, cap_array)
                if ptr:
                    arr = cast(ptr, ArrowArray_p)
                    release_export(arr.contents)
                    raw_free(ptr)
        finally:
            if saved:
                dec_ref(saved)

    @_CAPSULE_DTOR_TYPE
    def stream_dtor(cap_raw):
        saved = get_exc()
        try:
            if cap_raw and is_valid(cap_raw, cap_stream):
                ptr = get_ptr(cap_raw, cap_stream)
                if ptr:
                    st = cast(ptr, ArrowStream_p)
                    release_export(st.contents)
                    raw_free(ptr)
        finally:
            if saved:
                dec_ref(saved)

    @_CAPSULE_DTOR_TYPE
    def dev_array_dtor(cap_raw):
        saved = get_exc()
        try:
            if cap_raw and is_valid(cap_raw, cap_dev):
                ptr = get_ptr(cap_raw, cap_dev)
                if ptr:
                    dev = cast(ptr, ArrowDevArray_p)
                    release_export(dev.contents.array)
                    raw_free(ptr)
        finally:
            if saved:
                dec_ref(saved)

    def free_dlpack_contents(blk):
        if getpid() == blk.pid:
            if blk.view_release:
                owner_cb_t(blk.view_release)(blk.view_owner)
                blk.view_release = None
            release_export(blk.arrow_array)

    @_DLPACK_DELETER_TYPE
    def legacy_deleter(ptr):
        if ptr:
            blk = cast(ptr, LegacyBlock_p).contents
            free_dlpack_contents(blk)
            raw_free(ptr)

    @_DLPACK_DELETER_TYPE
    def ver_deleter(ptr):
        if ptr:
            blk = cast(ptr, VerBlock_p).contents
            free_dlpack_contents(blk)
            raw_free(ptr)

    @_CAPSULE_DTOR_TYPE
    def legacy_cap_dtor(cap_raw):
        saved = get_exc()
        try:
            if cap_raw and is_valid(cap_raw, cap_dlt):
                ptr = get_ptr(cap_raw, cap_dlt)
                if ptr:
                    legacy_deleter(ptr)
        finally:
            if saved:
                dec_ref(saved)

    @_CAPSULE_DTOR_TYPE
    def ver_cap_dtor(cap_raw):
        saved = get_exc()
        try:
            if cap_raw and is_valid(cap_raw, cap_dlt_ver):
                ptr = get_ptr(cap_raw, cap_dlt_ver)
                if ptr:
                    ver_deleter(ptr)
        finally:
            if saved:
                dec_ref(saved)

    return (
        schema_dtor,
        array_dtor,
        stream_dtor,
        dev_array_dtor,
        legacy_deleter,
        ver_deleter,
        legacy_cap_dtor,
        ver_cap_dtor,
    )


(
    _arrow_schema_cap_dtor,
    _arrow_array_cap_dtor,
    _arrow_stream_cap_dtor,
    _arrow_device_array_cap_dtor,
    _dlpack_legacy_deleter,
    _dlpack_versioned_deleter,
    _dlpack_legacy_cap_dtor,
    _dlpack_versioned_cap_dtor,
) = _bind_dtors()


# ---------------------------------------------------------------------------
# Native bridge helpers & fork-safe handle cleanup
# ---------------------------------------------------------------------------

def _release_native_handle(context, kind, handle, pid, getpid=os.getpid):
    if handle and getpid() == pid:
        context.release(kind, handle)


def _use_native(context, *c_fn_names) -> bool:
    use_fn = getattr(context, "use_native", None)
    return bool(use_fn is not None and use_fn(*c_fn_names))


def _active_ctx_handle(context):
    active = getattr(context, "_active_handle", None)
    return active() if active is not None else context.handle


# ---------------------------------------------------------------------------
# Low-level capsule export/import with _ma_native fast path + ctypes fallback
# ---------------------------------------------------------------------------

def _export_col_schema_capsule(context, col_h):
    if _use_native(context, "ma_column_export_schema"):
        st, err, cap = context._native.export_column_schema_capsule(col_h)
        context._raise_status(st, err)
        return cap
    ptr = _PyMem_RawCalloc(1, c.sizeof(f.ArrowSchema))
    if not ptr:
        raise MemoryError("failed to allocate ArrowSchema")
    try:
        sc = c.cast(ptr, c.POINTER(f.ArrowSchema))
        context.check(context.lib.ma_column_export_schema(col_h, sc))
        return _PyCapsule_New(ptr, _CAP_ARROW_SCHEMA, c.cast(_arrow_schema_cap_dtor, c.c_void_p))
    except BaseException:
        _PyMem_RawFree(ptr)
        raise


def _export_col_array_capsules(context, col_h):
    if _use_native(context, "ma_column_export"):
        st, err, pair = context._native.export_column_array_capsules(col_h)
        context._raise_status(st, err)
        return pair
    s_ptr = _PyMem_RawCalloc(1, c.sizeof(f.ArrowSchema))
    a_ptr = _PyMem_RawCalloc(1, c.sizeof(f.ArrowArray))
    if not s_ptr or not a_ptr:
        if s_ptr:
            _PyMem_RawFree(s_ptr)
        if a_ptr:
            _PyMem_RawFree(a_ptr)
        raise MemoryError("failed to allocate Arrow export structs")
    sc = c.cast(s_ptr, c.POINTER(f.ArrowSchema))
    arr = c.cast(a_ptr, c.POINTER(f.ArrowArray))
    try:
        context.check(context.lib.ma_column_export(col_h, arr, sc))
    except BaseException:
        _PyMem_RawFree(s_ptr)
        _PyMem_RawFree(a_ptr)
        raise
    try:
        s_cap = _PyCapsule_New(s_ptr, _CAP_ARROW_SCHEMA, c.cast(_arrow_schema_cap_dtor, c.c_void_p))
    except BaseException:
        f.release_export(sc.contents)
        _PyMem_RawFree(s_ptr)
        f.release_export(arr.contents)
        _PyMem_RawFree(a_ptr)
        raise
    try:
        a_cap = _PyCapsule_New(a_ptr, _CAP_ARROW_ARRAY, c.cast(_arrow_array_cap_dtor, c.c_void_p))
    except BaseException:
        f.release_export(arr.contents)
        _PyMem_RawFree(a_ptr)
        raise
    return s_cap, a_cap


def _export_col_device_capsules(context, col_h, device_type, device_id):
    if _use_native(context, "ma_column_export"):
        st, err, pair = context._native.export_column_device_capsules(col_h, int(device_type), int(device_id))
        context._raise_status(st, err)
        return pair
    s_ptr = _PyMem_RawCalloc(1, c.sizeof(f.ArrowSchema))
    d_ptr = _PyMem_RawCalloc(1, c.sizeof(_ArrowDeviceArray))
    if not s_ptr or not d_ptr:
        if s_ptr:
            _PyMem_RawFree(s_ptr)
        if d_ptr:
            _PyMem_RawFree(d_ptr)
        raise MemoryError("failed to allocate ArrowDeviceArray export structs")
    sc = c.cast(s_ptr, c.POINTER(f.ArrowSchema))
    dev = c.cast(d_ptr, c.POINTER(_ArrowDeviceArray))
    try:
        context.check(context.lib.ma_column_export(col_h, c.byref(dev.contents.array), sc))
        dev.contents.device_id = int(device_id)
        dev.contents.device_type = int(device_type)
        dev.contents.sync_event = None
    except BaseException:
        _PyMem_RawFree(s_ptr)
        _PyMem_RawFree(d_ptr)
        raise
    try:
        s_cap = _PyCapsule_New(s_ptr, _CAP_ARROW_SCHEMA, c.cast(_arrow_schema_cap_dtor, c.c_void_p))
    except BaseException:
        f.release_export(sc.contents)
        _PyMem_RawFree(s_ptr)
        f.release_export(dev.contents.array)
        _PyMem_RawFree(d_ptr)
        raise
    try:
        d_cap = _PyCapsule_New(d_ptr, _CAP_ARROW_DEVICE_ARRAY, c.cast(_arrow_device_array_cap_dtor, c.c_void_p))
    except BaseException:
        f.release_export(dev.contents.array)
        _PyMem_RawFree(d_ptr)
        raise
    return s_cap, d_cap


def _export_chunked_schema_capsule(context, chunked_h):
    if _use_native(context, "ma_chunked_export_schema"):
        st, err, cap = context._native.export_chunked_schema_capsule(chunked_h)
        context._raise_status(st, err)
        return cap
    ptr = _PyMem_RawCalloc(1, c.sizeof(f.ArrowSchema))
    if not ptr:
        raise MemoryError("failed to allocate ArrowSchema")
    try:
        sc = c.cast(ptr, c.POINTER(f.ArrowSchema))
        context.check(context.lib.ma_chunked_export_schema(chunked_h, sc))
        return _PyCapsule_New(ptr, _CAP_ARROW_SCHEMA, c.cast(_arrow_schema_cap_dtor, c.c_void_p))
    except BaseException:
        _PyMem_RawFree(ptr)
        raise


def _export_chunked_stream_capsule(context, chunked_h):
    if _use_native(context, "ma_chunked_export_stream"):
        st, err, cap = context._native.export_chunked_stream_capsule(chunked_h)
        context._raise_status(st, err)
        return cap
    ptr = _PyMem_RawCalloc(1, c.sizeof(f.ArrowArrayStream))
    if not ptr:
        raise MemoryError("failed to allocate ArrowArrayStream")
    try:
        st = c.cast(ptr, c.POINTER(f.ArrowArrayStream))
        context.check(context.lib.ma_chunked_export_stream(chunked_h, st))
        return _PyCapsule_New(ptr, _CAP_ARROW_STREAM, c.cast(_arrow_stream_cap_dtor, c.c_void_p))
    except BaseException:
        _PyMem_RawFree(ptr)
        raise


def _export_table_schema_capsule(context, tbl_h):
    if _use_native(context, "ma_table_export_schema"):
        st, err, cap = context._native.export_table_schema_capsule(tbl_h)
        context._raise_status(st, err)
        return cap
    ptr = _PyMem_RawCalloc(1, c.sizeof(f.ArrowSchema))
    if not ptr:
        raise MemoryError("failed to allocate ArrowSchema")
    try:
        sc = c.cast(ptr, c.POINTER(f.ArrowSchema))
        context.check(context.lib.ma_table_export_schema(tbl_h, sc))
        return _PyCapsule_New(ptr, _CAP_ARROW_SCHEMA, c.cast(_arrow_schema_cap_dtor, c.c_void_p))
    except BaseException:
        _PyMem_RawFree(ptr)
        raise


def _export_table_stream_capsule(context, tbl_h):
    if _use_native(context, "ma_table_export_stream"):
        st, err, cap = context._native.export_table_stream_capsule(tbl_h)
        context._raise_status(st, err)
        return cap
    ptr = _PyMem_RawCalloc(1, c.sizeof(f.ArrowArrayStream))
    if not ptr:
        raise MemoryError("failed to allocate ArrowArrayStream")
    try:
        st = c.cast(ptr, c.POINTER(f.ArrowArrayStream))
        context.check(context.lib.ma_table_export_stream(tbl_h, st))
        return _PyCapsule_New(ptr, _CAP_ARROW_STREAM, c.cast(_arrow_stream_cap_dtor, c.c_void_p))
    except BaseException:
        _PyMem_RawFree(ptr)
        raise


def _import_table_stream_capsule(context, stream_cap):
    ctx_h = _active_ctx_handle(context)
    if _use_native(context, "ma_table_import_stream"):
        st, err, tbl_h = context._native.import_table_stream_capsule(ctx_h, stream_cap)
        context._raise_status(st, err)
        return tbl_h
    ptr = _PyCapsule_GetPointer(stream_cap, _CAP_ARROW_STREAM)
    st = c.cast(ptr, c.POINTER(f.ArrowArrayStream))
    out = c.c_void_p()
    try:
        context.check(context.lib.ma_table_import_stream(ctx_h, st, None, c.byref(out)))
    finally:
        f.release_export(st.contents)
    return out.value


def _import_chunked_stream_capsule(context, stream_cap):
    ctx_h = _active_ctx_handle(context)
    if _use_native(context, "ma_chunked_import_stream"):
        st, err, ch_h = context._native.import_chunked_stream_capsule(ctx_h, stream_cap)
        context._raise_status(st, err)
        return ch_h
    ptr = _PyCapsule_GetPointer(stream_cap, _CAP_ARROW_STREAM)
    st = c.cast(ptr, c.POINTER(f.ArrowArrayStream))
    out = c.c_void_p()
    try:
        context.check(context.lib.ma_chunked_import_stream(ctx_h, st, None, c.byref(out)))
    finally:
        f.release_export(st.contents)
    return out.value


def _import_column_capsules(context, schema_cap, array_cap):
    ctx_h = _active_ctx_handle(context)
    if _use_native(context, "ma_column_import"):
        st, err, col_h = context._native.import_column_capsules(ctx_h, schema_cap, array_cap)
        context._raise_status(st, err)
        return col_h
    s_ptr = _PyCapsule_GetPointer(schema_cap, _CAP_ARROW_SCHEMA)
    a_ptr = _PyCapsule_GetPointer(array_cap, _CAP_ARROW_ARRAY)
    sc = c.cast(s_ptr, c.POINTER(f.ArrowSchema))
    arr = c.cast(a_ptr, c.POINTER(f.ArrowArray))
    out = c.c_void_p()
    try:
        context.check(context.lib.ma_column_import(ctx_h, arr, sc, None, c.byref(out)))
    finally:
        f.release_export(arr.contents)
        f.release_export(sc.contents)
    return out.value


def _get_table_info(context, tbl_h):
    if _use_native(context, "ma_table_get_info"):
        st, err, info = context._native.table_info(tbl_h)
        context._raise_status(st, err)
        return int(info[0]), int(info[1]), int(info[2])
    info = f.TableInfo(c.sizeof(f.TableInfo), f.ARROW_ABI_VERSION)
    context.check(context.lib.ma_table_get_info(tbl_h, c.byref(info)))
    return int(info.num_rows), int(info.num_columns), int(info.num_ranges)


def _get_chunked_info(context, chunked_h):
    if _use_native(context, "ma_chunked_get_info"):
        st, err, info = context._native.chunked_info(chunked_h)
        context._raise_status(st, err)
        return int(info[0]), int(info[1])
    info = f.ChunkedInfo(c.sizeof(f.ChunkedInfo), f.ARROW_ABI_VERSION)
    context.check(context.lib.ma_chunked_get_info(chunked_h, c.byref(info)))
    return int(info.length), int(info.num_chunks)


def _get_column_info(context, col_h):
    if _use_native(context, "ma_column_get_info"):
        st, err, info = context._native.column_info(col_h)
        context._raise_status(st, err)
        return int(info[0]), int(info[1])
    info = f.ColumnInfo(c.sizeof(f.ColumnInfo), f.ARROW_ABI_VERSION)
    context.check(context.lib.ma_column_get_info(col_h, c.byref(info)))
    return int(info.length), int(info.null_count)


def _table_get_column_handle(context, tbl_h, idx):
    if _use_native(context, "ma_table_get_column"):
        st, err, ch_h = context._native.table_get_column(tbl_h, int(idx))
        context._raise_status(st, err)
        return ch_h
    out = c.c_void_p()
    context.check(context.lib.ma_table_get_column(tbl_h, int(idx), c.byref(out)))
    return out.value


def _chunked_get_chunk_handle(context, ch_h, idx):
    if _use_native(context, "ma_chunked_get_chunk"):
        st, err, col_h = context._native.chunked_get_chunk(ch_h, int(idx))
        context._raise_status(st, err)
        return col_h
    out = c.c_void_p()
    context.check(context.lib.ma_chunked_get_chunk(ch_h, int(idx), c.byref(out)))
    return out.value


def _dlpack_dtype(pa_type):
    if isinstance(pa_type, pa.ExtensionType):
        raise BufferError(f"extension type {pa_type} cannot be exported via DLPack")
    if pa.types.is_signed_integer(pa_type):
        return KDL_INT, pa_type.bit_width
    if pa.types.is_unsigned_integer(pa_type):
        return KDL_UINT, pa_type.bit_width
    if pa.types.is_floating(pa_type):
        return KDL_FLOAT, pa_type.bit_width
    raise BufferError(f"Column of type {pa_type} cannot be exported via DLPack")


def _export_dlpack_ctypes(context, col_h, dtype_code, dtype_bits, length, target_device_type, versioned, force_copy):
    is_copied = bool(force_copy)
    buf_h = c.c_void_p()
    view = f.BufferView()
    exported_arr = f.ArrowArray()
    exported_sc = f.ArrowSchema()
    data_ptr = 0
    byte_offset = 0
    nbytes = int(length) * (int(dtype_bits) // 8)
    ctx_h = _active_ctx_handle(context)

    try:
        if force_copy:
            # Read host bytes and allocate a fresh native buffer in context
            src_arr, src_sc = f.ArrowArray(), f.ArrowSchema()
            context.check(context.lib.ma_column_export(col_h, c.byref(src_arr), c.byref(src_sc)))
            try:
                src_addr = src_arr.buffers[1] if (nbytes and src_arr.n_buffers >= 2 and src_arr.buffers) else None
                if src_addr and src_arr.offset:
                    src_addr = int(src_addr) + int(src_arr.offset) * (int(dtype_bits) // 8)
                context.check(context.lib.ma_buffer_copy_from_host(ctx_h, src_addr, nbytes, c.byref(buf_h)))
            finally:
                f.release_export(src_arr)
                f.release_export(src_sc)
            d_addr, d_len = c.c_void_p(), c.c_uint64()
            context.check(context.lib.ma_buffer_data(buf_h.value, c.byref(d_addr), c.byref(d_len)))
            context.check(context.lib.ma_buffer_export(buf_h.value, c.byref(view)))
        else:
            status = context.lib.ma_column_get_values_buffer(col_h, c.byref(buf_h))
            if status == f.OK:
                d_addr, d_len = c.c_void_p(), c.c_uint64()
                context.check(context.lib.ma_buffer_data(buf_h.value, c.byref(d_addr), c.byref(d_len)))
                context.check(context.lib.ma_buffer_export(buf_h.value, c.byref(view)))
            elif nbytes == 0 and (target_device_type == KDL_CPU or context.metal):
                data_ptr = 0
                byte_offset = 0
            elif target_device_type == KDL_CPU:
                context.check(context.lib.ma_column_export(col_h, c.byref(exported_arr), c.byref(exported_sc)))
                f.release_export(exported_sc)
                raw_val = exported_arr.buffers[1] if (exported_arr.n_buffers >= 2 and exported_arr.buffers) else None
                data_ptr = (int(raw_val) + int(exported_arr.offset) * (int(dtype_bits) // 8)) if raw_val else 0
                byte_offset = 0
            else:
                raise BufferError("Column values buffer does not own a contiguous Metal allocation; pass copy=True")

        if view.release:
            if target_device_type == KDL_METAL:
                if view.kind != f.METAL_STORAGE or not view.metal_buffer:
                    raise BufferError("Metal DLPack export requires Metal-backed storage")
                data_ptr = int(view.metal_buffer)
                byte_offset = int(view.byte_offset)
            else:
                data_ptr = (int(view.host_base) + int(view.byte_offset)) if view.host_base else 0
                byte_offset = 0
    except BaseException:
        f.release_view(view)
        f.release_export(exported_arr)
        f.release_export(exported_sc)
        raise
    finally:
        if buf_h.value:
            context.lib.ma_buffer_release(buf_h.value)

    blk_cls = _DLPackVersionedBlock if versioned else _DLPackLegacyBlock
    ptr = _PyMem_RawCalloc(1, c.sizeof(blk_cls))
    if not ptr:
        f.release_view(view)
        f.release_export(exported_arr)
        raise MemoryError("failed to allocate DLPack tensor descriptor")

    blk = c.cast(ptr, c.POINTER(blk_cls)).contents
    blk.shape[0] = int(length)
    blk.strides[0] = 1
    blk.pid = os.getpid()
    if view.release:
        blk.view_release = view.release
        blk.view_owner = view.owner
        view.release = None
    if exported_arr.release:
        c.memmove(c.addressof(blk.arrow_array), c.addressof(exported_arr), c.sizeof(f.ArrowArray))
        exported_arr.release = None

    dlt = blk.managed.dl_tensor
    dlt.data = data_ptr or None
    dlt.device.device_type = int(target_device_type)
    dlt.device.device_id = 0
    dlt.ndim = 1
    dlt.dtype.code = int(dtype_code)
    dlt.dtype.bits = int(dtype_bits)
    dlt.dtype.lanes = 1
    dlt.shape = c.cast(blk.shape, c.POINTER(c.c_int64))
    dlt.strides = c.cast(blk.strides, c.POINTER(c.c_int64))
    dlt.byte_offset = int(byte_offset)

    if versioned:
        blk.managed.version.major = 1
        blk.managed.version.minor = 0
        blk.managed.manager_ctx = ptr
        blk.managed.deleter = c.cast(_dlpack_versioned_deleter, c.c_void_p)
        blk.managed.flags = DLPACK_FLAG_IS_COPIED if is_copied else DLPACK_FLAG_READ_ONLY
        try:
            return _PyCapsule_New(ptr, _CAP_DLTENSOR_VER, c.cast(_dlpack_versioned_cap_dtor, c.c_void_p))
        except BaseException:
            _dlpack_versioned_deleter(ptr)
            raise
    else:
        blk.managed.manager_ctx = ptr
        blk.managed.deleter = c.cast(_dlpack_legacy_deleter, c.c_void_p)
        try:
            return _PyCapsule_New(ptr, _CAP_DLTENSOR, c.cast(_dlpack_legacy_cap_dtor, c.c_void_p))
        except BaseException:
            _dlpack_legacy_deleter(ptr)
            raise


# ---------------------------------------------------------------------------
# Device & DLPack lightweight adapters
# ---------------------------------------------------------------------------

class _MetalDeviceArrayAdapter:
    """Adapter exposing Arrow C Device capsules with ARROW_DEVICE_METAL (8)."""

    __slots__ = ("_col",)

    def __init__(self, col):
        self._col = col

    def __arrow_c_schema__(self):
        return self._col.__arrow_c_schema__()

    def __arrow_c_device_array__(self, requested_schema=None, **kwargs):
        for k, v in kwargs.items():
            if v is not None:
                raise NotImplementedError(f"unsupported keyword argument {k}={v!r}")
        return self._col.export_device_array("metal", requested_schema=requested_schema)


class _MetalDLPackAdapter:
    """Adapter exposing DLPack tensors directly on kDLMetal (8, 0) MTL::Buffer*."""

    __slots__ = ("_col",)

    def __init__(self, col):
        self._col = col

    def __dlpack_device__(self):
        return (KDL_METAL, 0)

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        target = (KDL_METAL, 0) if dl_device is None else dl_device
        return self._col.__dlpack__(
            stream=stream, max_version=max_version, dl_device=target, copy=copy
        )


# ---------------------------------------------------------------------------
# First-Class Resident Column
# ---------------------------------------------------------------------------

class Column:
    """Immutable column resident in a metal-arrow Context (Metal shared or CPU memory)."""

    def __init__(self, context, chunked_handle, *, field=None, single_col_handle=None):
        self._context = context
        self._chunked = chunked_handle
        self._finalizer = weakref.finalize(
            self, _release_native_handle, context, "chunked", chunked_handle, context.pid
        )
        self._single_col = single_col_handle
        self._single_finalizer = (
            weakref.finalize(
                self, _release_native_handle, context, "column", single_col_handle, context.pid
            )
            if single_col_handle
            else None
        )
        if field is None:
            s_cap = _export_chunked_schema_capsule(context, chunked_handle)
            field = pa.Field._import_from_c_capsule(s_cap)
        self._field = field
        self._length = None
        self._num_chunks = None
        self._null_count = None

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    @classmethod
    def _from_chunked(cls, context, chunked_handle, *, field=None, single_col_handle=None):
        return cls(context, chunked_handle, field=field, single_col_handle=single_col_handle)

    @classmethod
    def _from_single_column(cls, context, col_handle, *, name=None, field=None):
        """Take ownership of col_handle and wrap in a 1-chunk Column."""
        try:
            if field is not None and name is not None and field.name != name:
                field = field.with_name(name)
            with _borrow_context(context) as ctx_h:
                ctx_handle = ctx_h or _active_ctx_handle(context)
                s_cap = _export_col_schema_capsule(context, col_handle)
                cur_field = pa.Field._import_from_c_capsule(s_cap)
                target_name = name if name is not None else (field.name if field is not None else cur_field.name)
                if _use_native(context, "ma_column_export_schema", "ma_chunked_create"):
                    st, err, ch_val = context._native.chunked_create(ctx_handle, None, (col_handle,))
                    context._raise_status(st, err)
                else:
                    sc2 = f.ArrowSchema()
                    context.check(context.lib.ma_column_export_schema(col_handle, c.byref(sc2)))
                    out_ch = c.c_void_p()
                    try:
                        context.check(
                            context.lib.ma_chunked_create(
                                ctx_handle, c.byref(sc2), (c.c_void_p * 1)(col_handle), 1, c.byref(out_ch)
                            )
                        )
                    finally:
                        f.release_export(sc2)
                    ch_val = out_ch.value

                if cur_field.name == target_name:
                    res_col = cls(context, ch_val, field=cur_field, single_col_handle=col_handle)
                    col_handle = None
                    return res_col
                else:
                    context.release("column", col_handle)
                    col_handle = None
                    tmp = cls(context, ch_val, field=cur_field)
                    return tmp.rename(target_name)
        except BaseException:
            if col_handle:
                context.release("column", col_handle)
            raise

    def _ensure_info(self):
        if self._length is None:
            with _borrow_context(self._context):
                self._length, self._num_chunks = _get_chunked_info(self._context, self._chunked)

    def _get_or_combine_single_col(self, execution=None):
        """Return a borrowed ma_column* handle (valid while the returned owner Column lives)."""
        self._ensure_info()
        if self._single_col is not None:
            return self._single_col, self
        if self._num_chunks == 1:
            with _borrow_context(self._context):
                ch_h = _chunked_get_chunk_handle(self._context, self._chunked, 0)
            self._single_col = ch_h
            self._single_finalizer = weakref.finalize(
                self, _release_native_handle, self._context, "column", ch_h, self._context.pid
            )
            return self._single_col, self
        try:
            combined = self.combine_chunks(execution=execution)
        except NativeError as err:
            if err.status == f.ENOTSUP and pa.types.is_dictionary(self._field.type):
                ca = pa.ChunkedArray._import_from_c_capsule(self.__arrow_c_stream__()).unify_dictionaries()
                arr = ca.combine_chunks()
                unified_field = self._field.with_type(arr.type)
                col_h, _ = self._context.import_array(arr, unified_field)
                combined = Column._from_single_column(self._context, col_h, field=unified_field)
            else:
                raise
        col_h, _ = combined._get_or_combine_single_col()
        return col_h, combined

    @property
    def name(self) -> str:
        return self._field.name

    @property
    def type(self) -> pa.DataType:
        return self._field.type

    @property
    def dtype(self) -> pa.DataType:
        return self._field.type

    @property
    def field(self) -> pa.Field:
        return self._field

    @property
    def context(self):
        return self._context

    @property
    def is_metal_resident(self) -> bool:
        return bool(self._context.metal)

    @property
    def length(self) -> int:
        self._ensure_info()
        return self._length

    def __len__(self) -> int:
        return self.length

    @property
    def num_chunks(self) -> int:
        self._ensure_info()
        return self._num_chunks

    @property
    def null_count(self) -> int:
        if self._null_count is None:
            self._ensure_info()
            if self._length == 0 or self._num_chunks == 0:
                self._null_count = 0
            elif self._num_chunks == 1:
                col_h, _ = self._get_or_combine_single_col()
                with _borrow_context(self._context):
                    _, nc = _get_column_info(self._context, col_h)
                self._null_count = nc
            else:
                total = 0
                with _borrow_context(self._context):
                    for idx in range(self._num_chunks):
                        ch_h = _chunked_get_chunk_handle(self._context, self._chunked, idx)
                        try:
                            _, nc = _get_column_info(self._context, ch_h)
                            total += nc
                        finally:
                            self._context.release("column", ch_h)
                self._null_count = total
        return self._null_count

    def rename(self, name: str) -> "Column":
        if not isinstance(name, str):
            raise TypeError("column name must be a string")
        if name == self.name:
            return self
        with _borrow_context(self._context) as ctx_h, ExitStack() as stack:
            ctx_handle = ctx_h or _active_ctx_handle(self._context)
            if _use_native(self._context, "ma_table_create"):
                s_cap = pa.schema([self._field]).__arrow_c_schema__()
                st, err, tbl_val = self._context._native.table_create(
                    ctx_handle, s_cap, (self._chunked,), self.length
                )
                self._context._raise_status(st, err)
            else:
                sc = f.ArrowSchema()
                pa.schema([self._field])._export_to_c(c.addressof(sc))
                tbl_h = c.c_void_p()
                try:
                    self._context.check(
                        self._context.lib.ma_table_create(
                            ctx_handle,
                            c.byref(sc),
                            (c.c_void_p * 1)(self._chunked),
                            1,
                            self.length,
                            c.byref(tbl_h),
                        )
                    )
                finally:
                    f.release_export(sc)
                tbl_val = tbl_h.value
            stack.callback(self._context.release, "table", tbl_val)

            node = (f.ExprNode * 1)(_expr_node(f.EXPR_COLUMN, lhs=0))
            opts = _project_options("checked")
            if _use_native(self._context, "ma_table_project"):
                st, err, proj_val = self._context._native.table_project(
                    ctx_handle, tbl_val, bytes(node), [0], [name], bytes(opts), f.CPU
                )
                self._context._raise_status(st, err)
            else:
                root = (c.c_int64 * 1)(0)
                enc = name.encode()
                c_names = (c.c_char_p * 1)(enc)
                proj_h = c.c_void_p()
                self._context.check(
                    self._context.lib.ma_table_project(
                        ctx_handle, tbl_val, node, 1, root, c_names, 1,
                        c.byref(opts), f.CPU, c.byref(proj_h),
                    )
                )
                proj_val = proj_h.value
            stack.callback(self._context.release, "table", proj_val)
            out_ch = _table_get_column_handle(self._context, proj_val, 0)
            return Column(self._context, out_ch, field=self._field.with_name(name))

    # -- Arrow PyCapsule & Device Protocols -----------------------------------

    def __arrow_c_schema__(self):
        with _borrow_context(self._context):
            return _export_chunked_schema_capsule(self._context, self._chunked)

    def __arrow_c_array__(self, requested_schema=None):
        if requested_schema is not None:
            req_field = pa.Field._import_from_c_capsule(requested_schema)
            if not req_field.equals(self._field, check_metadata=True):
                if req_field.type == self._field.type and (req_field.nullable or self.null_count == 0):
                    return self.to_arrow(chunked=False).__arrow_c_array__(
                        requested_schema=req_field.__arrow_c_schema__()
                    )
                try:
                    casted = self.to_arrow(chunked=False).cast(req_field.type)
                    if not req_field.nullable and casted.null_count > 0:
                        raise NotImplementedError("cannot export nullable data as non-nullable requested_schema")
                    return casted.__arrow_c_array__(requested_schema=req_field.__arrow_c_schema__())
                except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError) as exc:
                    raise NotImplementedError(f"cannot cast {self.type} to {req_field.type}") from exc
        col_h, _owner = self._get_or_combine_single_col()
        with _borrow_context(self._context):
            return _export_col_array_capsules(self._context, col_h)

    def __arrow_c_stream__(self, requested_schema=None):
        if requested_schema is not None:
            req_field = pa.Field._import_from_c_capsule(requested_schema)
            if not req_field.equals(self._field, check_metadata=True):
                try:
                    return self.to_arrow(chunked=True).__arrow_c_stream__(
                        requested_schema=req_field.__arrow_c_schema__()
                    )
                except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError) as exc:
                    raise NotImplementedError(f"cannot cast stream {self.type} to {req_field.type}") from exc
        with _borrow_context(self._context):
            return _export_chunked_stream_capsule(self._context, self._chunked)

    def __arrow_c_device_array__(self, requested_schema=None, **kwargs):
        for k, v in kwargs.items():
            if v is not None:
                raise NotImplementedError(f"unsupported keyword argument {k}={v!r}")
        return self.export_device_array("cpu", requested_schema=requested_schema)

    def export_device_array(self, device="metal", *, requested_schema=None):
        if device == "metal":
            if not self._context.metal:
                raise _UnsupportedDeviceError("Metal device array export requires a Metal-backed Context")
            dev_type, dev_id = ARROW_DEVICE_METAL, 0
        elif device == "cpu":
            dev_type, dev_id = ARROW_DEVICE_CPU, -1
        else:
            raise ValueError("device must be 'metal' or 'cpu'")

        if requested_schema is not None:
            req_field = pa.Field._import_from_c_capsule(requested_schema)
            if not req_field.equals(self._field, check_metadata=True):
                if device == "cpu":
                    try:
                        return self.to_arrow(chunked=False).__arrow_c_device_array__(
                            requested_schema=req_field.__arrow_c_schema__()
                        )
                    except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError) as exc:
                        raise NotImplementedError(f"cannot cast {self.type} to {req_field.type}") from exc
                try:
                    cast_arr = self.to_arrow(chunked=False).cast(req_field.type)
                except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError) as exc:
                    raise NotImplementedError(f"cannot cast {self.type} to {req_field.type}") from exc
                cast_col = column(cast_arr, name=req_field.name, context=self._context)
                col_h, _owner = cast_col._get_or_combine_single_col()
                with _borrow_context(self._context):
                    return _export_col_device_capsules(self._context, col_h, dev_type, dev_id)

        col_h, _owner = self._get_or_combine_single_col()
        with _borrow_context(self._context):
            return _export_col_device_capsules(self._context, col_h, dev_type, dev_id)

    def metal_device_array(self) -> _MetalDeviceArrayAdapter:
        if not self._context.metal:
            raise _UnsupportedDeviceError("metal_device_array() requires a Metal-backed Context")
        return _MetalDeviceArrayAdapter(self)

    # -- DLPack Protocol (v0.8 & v1.0) & Raw Metal Buffer Interop -------------

    def __dlpack_device__(self) -> tuple[int, int]:
        return (KDL_CPU, 0)

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        if stream is not None:
            raise BufferError("stream is not supported for synchronous Metal/CPU buffers")
        dtype_code, dtype_bits = _dlpack_dtype(self.type)
        if self.null_count > 0:
            raise BufferError("cannot export Column with nulls via DLPack")

        if dl_device is None:
            target_device_type = KDL_CPU
        elif isinstance(dl_device, tuple) and len(dl_device) == 2:
            dev_type, dev_id = int(dl_device[0]), int(dl_device[1])
            if (dev_type, dev_id) == (KDL_CPU, 0):
                target_device_type = KDL_CPU
            elif (dev_type, dev_id) == (KDL_METAL, 0):
                if not self._context.metal:
                    raise BufferError("Metal DLPack export requires a Metal-backed Context")
                target_device_type = KDL_METAL
            else:
                raise BufferError(f"unsupported dl_device {dl_device!r}")
        else:
            raise BufferError(f"invalid dl_device {dl_device!r}")

        self._ensure_info()
        target_col = self
        if self._num_chunks > 1:
            if copy is False:
                raise BufferError("cannot export multi-chunk Column zero-copy without combining")
            target_col = self.combine_chunks()

        col_h, _owner = target_col._get_or_combine_single_col()
        versioned = bool(max_version is not None and tuple(max_version) >= (1, 0))
        force_copy = bool(copy is True)

        with _borrow_context(self._context) as ctx_h:
            ctx_handle = ctx_h or _active_ctx_handle(self._context)
            if _use_native(
                self._context,
                "ma_column_get_values_buffer",
                "ma_column_get_info",
                "ma_buffer_data",
                "ma_buffer_export",
                "ma_buffer_release",
            ):
                c_flag = -1 if copy is None else (1 if copy else 0)
                st, err, cap = self._context._native.export_column_dlpack(
                    ctx_handle,
                    col_h,
                    int(dtype_code),
                    int(dtype_bits),
                    int(target_col.length),
                    int(target_device_type),
                    1 if versioned else 0,
                    c_flag,
                    1 if self._context.metal else 0,
                )
                if st == f.OK:
                    return cap
                if st == f.EOOM:
                    raise MemoryError(err or "out of memory exporting DLPack tensor")
                if target_device_type == KDL_METAL and copy is False:
                    raise BufferError(err or "cannot export Column to Metal DLPack with copy=False")

            try:
                return _export_dlpack_ctypes(
                    self._context,
                    col_h,
                    dtype_code,
                    dtype_bits,
                    target_col.length,
                    target_device_type,
                    versioned,
                    force_copy,
                )
            except BufferError:
                if copy is None and not force_copy:
                    return _export_dlpack_ctypes(
                        self._context,
                        col_h,
                        dtype_code,
                        dtype_bits,
                        target_col.length,
                        target_device_type,
                        versioned,
                        True,
                    )
                raise

    def metal_dlpack(self) -> _MetalDLPackAdapter:
        if not self._context.metal:
            raise _UnsupportedDeviceError("metal_dlpack() requires a Metal-backed Context")
        return _MetalDLPackAdapter(self)

    def metal_buffer_view(self) -> BufferInfo:
        _dlpack_dtype(self.type)
        if self.null_count > 0:
            raise BufferError("metal_buffer_view() requires a non-null numeric Column")
        self._ensure_info()
        if self._num_chunks != 1:
            if self._length == 0:
                col_h, _owner = self._get_or_combine_single_col()
            else:
                raise BufferError("metal_buffer_view() requires a single-chunk Column; call combine_chunks() first")
        else:
            col_h, _owner = self._get_or_combine_single_col()

        with _borrow_context(self._context):
            if _use_native(
                self._context,
                "ma_column_get_values_buffer",
                "ma_buffer_data",
                "ma_buffer_export",
                "ma_buffer_release",
            ):
                st, err, info = self._context._native.column_buffer_info(col_h)
                if st == f.OK:
                    return BufferInfo(*info)
                if self._length == 0:
                    return BufferInfo(int(self._context.storage), 0, 0, 0, 0)
                raise BufferError(err or "Column values do not reside in a single owned native buffer")

            buf_h = c.c_void_p()
            status = self._context.lib.ma_column_get_values_buffer(col_h, c.byref(buf_h))
            if status != f.OK:
                if self._length == 0:
                    return BufferInfo(int(self._context.storage), 0, 0, 0, 0)
                raise BufferError("Column values do not reside in a single owned native buffer")
            view = f.BufferView()
            try:
                d_addr, d_len = c.c_void_p(), c.c_uint64()
                self._context.check(self._context.lib.ma_buffer_data(buf_h.value, c.byref(d_addr), c.byref(d_len)))
                self._context.check(self._context.lib.ma_buffer_export(buf_h.value, c.byref(view)))
                host_addr = int(view.host_base) if view.host_base else 0
                metal_addr = int(view.metal_buffer) if view.metal_buffer else 0
                return BufferInfo(
                    int(view.kind),
                    host_addr,
                    metal_addr,
                    int(view.byte_offset),
                    int(view.byte_length),
                )
            finally:
                f.release_view(view)
                self._context.lib.ma_buffer_release(buf_h.value)

    # -- Column Operations & Exporters ----------------------------------------

    def combine_chunks(self, execution=None) -> "Column":
        self._ensure_info()
        if self._num_chunks == 1:
            return self
        route = f.AUTO if execution is None else execution_route(self._context, execution)
        with _borrow_context(self._context) as ctx_h:
            ctx_handle = ctx_h or _active_ctx_handle(self._context)
            if _use_native(self._context, "ma_chunked_combine"):
                st, err, col_h = self._context._native.chunked_combine(ctx_handle, self._chunked, route)
                self._context._raise_status(st, err)
            else:
                out = c.c_void_p()
                self._context.check(
                    self._context.lib.ma_chunked_combine(ctx_handle, self._chunked, route, c.byref(out))
                )
                col_h = out.value
        return Column._from_single_column(self._context, col_h, field=self._field)

    def take(self, indices, *, null_selection="emit_null", execution=None) -> "Column":
        if null_selection not in ("emit_null", "drop"):
            raise ValueError("null_selection must be 'emit_null' or 'drop'")
        idx_col = _as_selector_column(indices, self._context, kind="indices")
        if null_selection == "drop" and idx_col.null_count > 0:
            valid_arr = pc.drop_null(idx_col.to_arrow(chunked=True))
            idx_col = column(valid_arr, context=self._context)
        with _borrow_context(self._context):
            route = execution_route(self._context, execution)
            try:
                out_h = self._context.chunked_take(self._chunked, idx_col._chunked, route)
            except NativeError as err:
                if execution is None and err.status == f.ENOTSUP:
                    out_h = self._context.chunked_take(self._chunked, idx_col._chunked, f.CPU)
                else:
                    raise
        out_field = self._field.with_nullable(True) if (null_selection == "emit_null" and idx_col.null_count > 0) else self._field
        return Column(self._context, out_h, field=out_field)

    def filter(self, mask, *, null_selection="drop", execution=None) -> "Column":
        if null_selection not in ("drop", "emit_null"):
            raise ValueError("null_selection must be 'drop' or 'emit_null'")
        mask_col = _as_selector_column(mask, self._context, kind="mask")
        mode = f.DROP if null_selection == "drop" else f.EMIT_NULL
        with _borrow_context(self._context):
            route = execution_route(self._context, execution)
            try:
                out_h = self._context.chunked_filter(self._chunked, mask_col._chunked, route, mode)
            except NativeError as err:
                if execution is None and err.status == f.ENOTSUP:
                    out_h = self._context.chunked_filter(self._chunked, mask_col._chunked, f.CPU, mode)
                else:
                    raise
        out_field = self._field.with_nullable(True) if (mode == f.EMIT_NULL and mask_col.null_count > 0) else self._field
        return Column(self._context, out_h, field=out_field)

    def sort_indices(self, *, ascending=True, nulls="last", execution=None) -> "Column":
        if nulls not in ("first", "last"):
            raise ValueError("nulls must be 'first' or 'last'")
        nulls_first = nulls == "first"
        with _borrow_context(self._context):
            route = execution_route(self._context, execution)
            try:
                col_h = self._context.chunked_sort_indices(self._chunked, bool(ascending), nulls_first, route)
            except NativeError as err:
                if execution is None and err.status == f.ENOTSUP:
                    col_h = self._context.chunked_sort_indices(self._chunked, bool(ascending), nulls_first, f.CPU)
                else:
                    raise
        return Column._from_single_column(self._context, col_h, name=self.name)

    def slice(self, offset: int, length: int = None) -> "Column":
        if offset < 0:
            raise ValueError("slice offset must be non-negative")
        n = self.length
        start = min(int(offset), n)
        stop = n if length is None else min(n, start + max(0, int(length)))
        if length is not None and length < 0:
            raise ValueError("slice length must be non-negative")
        if start == 0 and stop == n:
            return self
        idx = pa.array(np.arange(start, stop, dtype=np.int64), type=pa.int64())
        return self.take(idx)

    def head(self, n: int = 5) -> "Column":
        if n < 0:
            raise ValueError("n must be non-negative")
        return self.slice(0, int(n))

    def to_arrow(self, chunked: bool = False):
        if chunked:
            return pa.ChunkedArray._import_from_c_capsule(self.__arrow_c_stream__())
        s_cap, a_cap = self.__arrow_c_array__()
        return pa.Array._import_from_c_capsule(s_cap, a_cap)

    def to_polars(self):
        import polars as pl
        s = pl.Series(self)
        return s.rename(self.name) if s.name != self.name else s

    def to_pandas(self, *, types_mapper=None, arrow_dtypes: bool = False):
        import pandas as pd

        if types_mapper is not None:
            arr = self.to_arrow(chunked=True)
            s = arr.to_pandas(types_mapper=types_mapper)
            if self.name:
                s.name = self.name
            return s
        if arrow_dtypes:
            from . import _residency

            with _borrow_context(self._context):
                pa_ca = _residency.export(self._context, self._chunked, self.type)
            return pd.Series(
                pd.arrays.ArrowExtensionArray(pa_ca),
                name=self.name if self.name else None,
                copy=False,
            )
        arr = self.to_arrow(chunked=True)
        if pa.types.is_dictionary(self.type):
            cat = _arrow_dictionary_to_categorical(arr, pd)
            return pd.Series(cat, name=self.name if self.name else None)
        s = arr.to_pandas()
        if self.name:
            s.name = self.name
        return s

    def to_numpy(self, zero_copy_only: bool = False) -> np.ndarray:
        try:
            if self.null_count == 0:
                _dlpack_dtype(self.type)
                if self.num_chunks == 1:
                    return np.from_dlpack(self)
                if not zero_copy_only:
                    return np.from_dlpack(self.combine_chunks())
        except BufferError:
            pass
        return self.to_arrow(chunked=False).to_numpy(zero_copy_only=zero_copy_only)

    def to_pylist(self) -> list:
        return self.to_arrow(chunked=True).to_pylist()

    def __repr__(self) -> str:
        dev = "metal" if self.is_metal_resident else "cpu"
        return (
            f"Column(name={self.name!r}, type={self.type}, length={self.length}, "
            f"chunks={self.num_chunks}, device={dev!r})"
        )


# ---------------------------------------------------------------------------
# First-Class Resident GroupBy & Table
# ---------------------------------------------------------------------------

def _normalize_agg_mapping(aggregates, named_aggregates, table_schema=None, key_names=()):
    merged = {}
    if aggregates is not None:
        if not isinstance(aggregates, Mapping):
            raise TypeError("aggregates must be a mapping from output names to aggregate specs")
        for out_name, spec in aggregates.items():
            if isinstance(spec, str) and spec in _UNARY_AGGS:
                col_ref = "*" if _UNARY_AGGS[spec] == f.AGG_COUNT_ALL else out_name
                merged[out_name] = (col_ref, spec)
            else:
                merged[out_name] = spec
    for out_name, spec in named_aggregates.items():
        if isinstance(spec, str) and spec in _UNARY_AGGS:
            col_ref = "*" if _UNARY_AGGS[spec] == f.AGG_COUNT_ALL else out_name
            merged[out_name] = (col_ref, spec)
        else:
            merged[out_name] = spec
    return merged


class GroupBy:
    """Grouped aggregation builder over a resident metal-arrow Table."""

    def __init__(
        self,
        table_obj: "Table",
        by,
        *,
        order="first",
        drop_null_keys=True,
        overflow="checked",
        float_equivalence="numeric",
        max_cardinality=0,
        execution=None,
    ):
        if order not in ("first", "sorted"):
            raise ValueError("order must be 'first' or 'sorted'")
        if overflow not in ("checked", "wrap"):
            raise ValueError("overflow must be 'checked' or 'wrap'")
        if float_equivalence not in ("bitwise", "numeric"):
            raise ValueError("float_equivalence must be 'bitwise' or 'numeric'")
        self._table = table_obj
        self._keys = _group_keys(by)
        for k in self._keys:
            _index(table_obj, k)
        self._order = order
        self._drop_null_keys = bool(drop_null_keys)
        self._overflow = overflow
        self._float_equivalence = float_equivalence
        self._max_cardinality = int(max_cardinality)
        self._execution = execution

    def agg(self, aggregates=None, *, execution=None, **named_aggregates) -> "Table":
        merged = _normalize_agg_mapping(aggregates, named_aggregates, self._table.schema, self._keys)
        specs, measures, checked_only = _parse_aggregates(self._keys, merged)
        return self._table._group_aggregate_specs(
            self._keys,
            specs,
            measures,
            checked_only,
            order=self._order,
            drop_null_keys=self._drop_null_keys,
            overflow=self._overflow,
            float_equivalence=self._float_equivalence,
            max_cardinality=self._max_cardinality,
            execution=self._execution if execution is None else execution,
        )

    def _default_measure_cols(self, cols, *, numeric_only=True):
        if len(cols) == 1 and isinstance(cols[0], (list, tuple)):
            cols = tuple(cols[0])
        if cols:
            return list(cols)
        key_set = set(self._keys)
        chosen = []
        for field in self._table.schema:
            if field.name in key_set:
                continue
            t = field.type
            if numeric_only:
                if pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_boolean(t):
                    chosen.append(field.name)
            else:
                chosen.append(field.name)
        if not chosen:
            raise ValueError("no eligible measure columns available for aggregation")
        return chosen

    def sum(self, *cols) -> "Table":
        targets = self._default_measure_cols(cols, numeric_only=True)
        return self.agg({c: (c, "sum") for c in targets})

    def mean(self, *cols) -> "Table":
        targets = self._default_measure_cols(cols, numeric_only=True)
        return self.agg({c: (c, "mean") for c in targets})

    def min(self, *cols) -> "Table":
        targets = self._default_measure_cols(cols, numeric_only=False)
        return self.agg({c: (c, "min") for c in targets})

    def max(self, *cols) -> "Table":
        targets = self._default_measure_cols(cols, numeric_only=False)
        return self.agg({c: (c, "max") for c in targets})

    def count(self, *cols) -> "Table":
        if len(cols) == 1 and isinstance(cols[0], (list, tuple)):
            cols = tuple(cols[0])
        if cols:
            return self.agg({c: (c, "count") for c in cols})
        out_name = "count"
        key_set = set(self._keys)
        suffix = 1
        while out_name in key_set:
            out_name = f"count_{suffix}"
            suffix += 1
        return self.agg({out_name: ("*", "count_all")})

    def __repr__(self) -> str:
        return f"GroupBy(keys={self._keys!r}, order={self._order!r})"


def _is_expr_like(obj):
    if isinstance(obj, Expr):
        return True
    if isinstance(obj, tuple) and obj:
        if isinstance(obj[0], str) and (obj[0] in ("col", "lit", "if_else", "coalesce") or obj[0] in _UNARY_OPS or obj[0] in _BINARY_OPS):
            return True
        if len(obj) == 3 and isinstance(obj[1], str) and obj[1] in _BINARY_OPS:
            return True
    return False


def _parse_select_items(cols_or_exprs, named_exprs):
    if len(cols_or_exprs) == 1 and isinstance(cols_or_exprs[0], Mapping) and not named_exprs:
        return dict(cols_or_exprs[0])
    if len(cols_or_exprs) == 1 and isinstance(cols_or_exprs[0], (list, tuple)) and not _is_expr_like(cols_or_exprs[0]):
        cols_or_exprs = tuple(cols_or_exprs[0])

    mapping = {}
    for item in cols_or_exprs:
        if isinstance(item, str):
            mapping[item] = item
        elif isinstance(item, Expr):
            if item._name is not None:
                out_nm = item._name
            elif isinstance(item._ast, tuple) and len(item._ast) == 2 and item._ast[0] == "col":
                out_nm = item._ast[1]
            else:
                raise ValueError(
                    "computed positional Expr in select() requires .alias(name) or keyword syntax name=expr"
                )
            if out_nm in mapping:
                raise ValueError(f"duplicate output column name {out_nm!r}")
            mapping[out_nm] = item
        elif _is_expr_like(item):
            if isinstance(item, tuple) and len(item) == 2 and item[0] == "col" and isinstance(item[1], str):
                mapping[item[1]] = item
            else:
                raise ValueError("tuple expression in select() requires keyword syntax name=expr")
        else:
            raise TypeError(f"unsupported select argument {item!r}")

    for k, v in named_exprs.items():
        if k in mapping:
            raise ValueError(f"duplicate output column name {k!r}")
        mapping[k] = v
    if not mapping:
        raise ValueError("select() requires at least one column or expression")
    return mapping


def _parse_with_columns_items(exprs_args, named_exprs):
    merged = {}
    items = list(exprs_args)
    if len(items) == 1 and items[0] is None:
        items = []
    elif len(items) == 1 and isinstance(items[0], Mapping):
        merged.update(items[0])
        items = []
    elif len(items) == 1 and isinstance(items[0], (list, tuple)) and not _is_expr_like(items[0]):
        items = list(items[0])

    for item in items:
        if isinstance(item, Mapping):
            merged.update(item)
        elif isinstance(item, Expr) and item._name is not None:
            merged[item._name] = item
        elif isinstance(item, Column) and item.name:
            merged[item.name] = item
        else:
            raise ValueError("positional arguments in with_columns() must be aliased Expr, named Column, or Mapping")
    merged.update(named_exprs)
    if any(not isinstance(k, str) for k in merged):
        raise TypeError("column names in with_columns() must be strings")
    return merged


def _is_pure_passthrough(expr):
    if isinstance(expr, str):
        return True
    if isinstance(expr, Expr):
        expr = expr._ast
    return isinstance(expr, tuple) and len(expr) == 2 and expr[0] == "col" and isinstance(expr[1], str)


class Table:
    """Immutable relational table resident in Metal shared or CPU memory."""

    def __init__(self, context, handle, *, schema=None):
        self._context = context
        self._handle = handle
        self._finalizer = weakref.finalize(
            self, _release_native_handle, context, "table", handle, context.pid
        )
        self._schema = schema
        self._info = None

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    @classmethod
    def _from_handle(cls, context, handle, *, schema=None):
        return cls(context, handle, schema=schema)

    @classmethod
    def _from_stream_capsule(cls, context, stream_cap):
        with _borrow_context(context):
            tbl_h = _import_table_stream_capsule(context, stream_cap)
        return cls(context, tbl_h)

    @classmethod
    def _empty_columns_table(cls, context, num_rows: int, schema=None):
        target_schema = schema if schema is not None else pa.schema([])
        with _borrow_context(context) as ctx_h:
            ctx_handle = ctx_h or _active_ctx_handle(context)
            if _use_native(context, "ma_table_create"):
                s_cap = target_schema.__arrow_c_schema__()
                st, err, out_val = context._native.table_create(ctx_handle, s_cap, (), int(num_rows))
                context._raise_status(st, err)
            else:
                sc = f.ArrowSchema()
                target_schema._export_to_c(c.addressof(sc))
                out = c.c_void_p()
                try:
                    context.check(
                        context.lib.ma_table_create(ctx_handle, c.byref(sc), None, 0, int(num_rows), c.byref(out))
                    )
                finally:
                    f.release_export(sc)
                out_val = out.value
        return cls(context, out_val, schema=target_schema)

    @classmethod
    def _from_arrow_table(cls, context, pa_tbl: pa.Table):
        if pa_tbl.num_columns == 0:
            return cls._empty_columns_table(context, pa_tbl.num_rows, schema=pa_tbl.schema)
        return cls._from_stream_capsule(context, pa_tbl.__arrow_c_stream__())

    def _with_root_metadata(self, metadata) -> "Table":
        new_schema = self.schema.with_metadata(metadata)
        if new_schema.equals(self.schema, check_metadata=True):
            return self
        with _borrow_context(self._context) as ctx_h, ExitStack() as stack:
            ctx_handle = ctx_h or _active_ctx_handle(self._context)
            col_handles = []
            for idx in range(self.num_columns):
                ch_h = _table_get_column_handle(self._context, self._handle, idx)
                stack.callback(self._context.release, "chunked", ch_h)
                col_handles.append(ch_h)
            if _use_native(self._context, "ma_table_create"):
                s_cap = new_schema.__arrow_c_schema__()
                st, err, out_val = self._context._native.table_create(
                    ctx_handle, s_cap, col_handles, self.num_rows
                )
                self._context._raise_status(st, err)
            else:
                sc = f.ArrowSchema()
                new_schema._export_to_c(c.addressof(sc))
                out = c.c_void_p()
                try:
                    c_cols = (c.c_void_p * max(len(col_handles), 1))(*col_handles) if col_handles else None
                    self._context.check(
                        self._context.lib.ma_table_create(
                            ctx_handle, c.byref(sc), c_cols, len(col_handles), self.num_rows, c.byref(out)
                        )
                    )
                finally:
                    f.release_export(sc)
                out_val = out.value
            return Table(self._context, out_val, schema=new_schema)

    def _ensure_info(self):
        if self._info is None:
            with _borrow_context(self._context):
                self._info = _get_table_info(self._context, self._handle)

    @property
    def context(self):
        return self._context

    @property
    def is_metal_resident(self) -> bool:
        return bool(self._context.metal)

    @property
    def num_rows(self) -> int:
        self._ensure_info()
        return self._info[0]

    def __len__(self) -> int:
        return self.num_rows

    @property
    def num_columns(self) -> int:
        self._ensure_info()
        return self._info[1]

    @property
    def num_ranges(self) -> int:
        self._ensure_info()
        return self._info[2]

    @property
    def shape(self) -> tuple[int, int]:
        self._ensure_info()
        return (self._info[0], self._info[1])

    @property
    def schema(self) -> pa.Schema:
        if self._schema is None:
            s_cap = self.__arrow_c_schema__()
            self._schema = pa.Schema._import_from_c_capsule(s_cap)
        return self._schema

    @property
    def column_names(self) -> list[str]:
        return [field.name for field in self.schema]

    def column(self, name_or_idx) -> Column:
        if isinstance(name_or_idx, str):
            idx = _index(self, name_or_idx)
        elif isinstance(name_or_idx, Integral) and not isinstance(name_or_idx, bool):
            idx = int(name_or_idx)
            ncols = self.num_columns
            if idx < 0:
                idx += ncols
            if not 0 <= idx < ncols:
                raise IndexError(f"column index {name_or_idx} out of range for {ncols} columns")
        else:
            raise TypeError("column selector must be a column name or integer index")

        with _borrow_context(self._context):
            ch_h = _table_get_column_handle(self._context, self._handle, idx)
        return Column(self._context, ch_h, field=self.schema.field(idx))

    @property
    def columns(self) -> list[Column]:
        return [self.column(i) for i in range(self.num_columns)]

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.column_names

    def __getitem__(self, key):
        if isinstance(key, (str, Integral)) and not isinstance(key, bool):
            return self.column(key)
        if isinstance(key, slice):
            start, stop, step = key.indices(self.num_rows)
            if step == 1:
                return self.slice(start, max(0, stop - start))
            return self.take(pa.array(np.arange(start, stop, step, dtype=np.int64), type=pa.int64()))
        if isinstance(key, (list, tuple)) and key and all(isinstance(k, str) for k in key):
            return self.select(*key)
        return self.filter(key)

    # -- Arrow PyCapsule Protocol ---------------------------------------------

    def __arrow_c_schema__(self):
        with _borrow_context(self._context):
            return _export_table_schema_capsule(self._context, self._handle)

    def __arrow_c_stream__(self, requested_schema=None):
        if requested_schema is not None:
            req_schema = pa.Schema._import_from_c_capsule(requested_schema)
            if not req_schema.equals(self.schema, check_metadata=True):
                try:
                    return self.to_arrow().__arrow_c_stream__(requested_schema=req_schema.__arrow_c_schema__())
                except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError) as exc:
                    raise NotImplementedError(f"cannot cast Table to requested schema {req_schema}") from exc
        with _borrow_context(self._context):
            return _export_table_stream_capsule(self._context, self._handle)

    # -- Native-Resident Relational Pipeline Methods --------------------------

    def project(self, expressions=None, *, overflow="checked", execution=None, **named_exprs) -> "Table":
        opts = _project_options(overflow)
        merged = {}
        if expressions is not None:
            if not isinstance(expressions, Mapping):
                raise ValueError("expressions must be a mapping from output names to expressions")
            merged.update(expressions)
        merged.update(named_exprs)
        if not merged:
            raise ValueError("expressions must be a non-empty mapping from output names to expressions")
        out_names = list(merged.keys())
        if any(not isinstance(name, str) for name in out_names):
            raise TypeError("projected output column names must be strings")
        if len(set(out_names)) != len(out_names):
            raise ValueError("projected output column names must be distinct")

        nodes, roots, memo = [], [], {}
        for name in out_names:
            roots.append(_compile_expr(merged[name], lambda nm: _index(self, nm), nodes, memo))

        all_passthrough = all(_is_pure_passthrough(e) for e in merged.values())
        route = f.CPU if (all_passthrough and execution is None) else execution_route(self._context, execution)
        native = _native(self._context, "ma_table_project")
        c_nodes = (f.ExprNode * len(nodes))(*nodes)
        with _borrow_context(self._context) as ctx_h:
            ctx_handle = ctx_h or _active_ctx_handle(self._context)
            if _use_native(self._context, "ma_table_project"):
                st, err, out_val = self._context._native.table_project(
                    ctx_handle, self._handle, bytes(c_nodes), roots, out_names, bytes(opts), route
                )
                self._context._raise_status(st, err)
            else:
                c_roots = (c.c_int64 * len(roots))(*roots)
                enc_names = [nm.encode() for nm in out_names]
                c_names = (c.c_char_p * len(enc_names))(*enc_names)
                out_h = c.c_void_p()
                self._context.check(
                    native(
                        ctx_handle, self._handle, c_nodes, len(nodes),
                        c_roots, c_names, len(roots), c.byref(opts), route, c.byref(out_h),
                    )
                )
                out_val = out_h.value
        return Table(self._context, out_val)

    def select(self, *cols_or_exprs, **named_exprs) -> "Table":
        mapping = _parse_select_items(cols_or_exprs, named_exprs)
        return self.project(mapping)

    def with_columns(self, *expressions, overflow="checked", execution=None, **named_exprs) -> "Table":
        merged = _parse_with_columns_items(expressions, named_exprs)
        if not merged:
            return self

        expr_map = {}
        col_map = {}
        for name, val in merged.items():
            if (
                isinstance(val, (Column, pa.Array, pa.ChunkedArray, np.ndarray, list))
                or hasattr(val, "__arrow_c_array__")
                or hasattr(val, "__arrow_c_stream__")
            ):
                c_obj = column(val, name=name, context=self._context)
                if len(c_obj) != self.num_rows:
                    raise ValueError(f"column {name!r} has length {len(c_obj)}, expected {self.num_rows}")
                col_map[name] = c_obj.rename(name)
            else:
                expr_map[name] = val

        computed_tbl = self.project(expr_map, overflow=overflow, execution=execution) if expr_map else None

        existing_names = self.column_names
        if len(set(existing_names)) != len(existing_names):
            raise ValueError("with_columns() requires distinct existing column names")
        final_order = list(existing_names)
        for name in merged:
            if name not in existing_names:
                final_order.append(name)

        with _borrow_context(self._context) as ctx_h, ExitStack() as stack:
            ctx_handle = ctx_h or _active_ctx_handle(self._context)
            out_fields = []
            out_handles = []
            for name in final_order:
                if name in col_map:
                    c_obj = col_map[name]
                    if _use_native(self._context, "ma_chunked_retain"):
                        self._context._native.retain_handle("chunked", c_obj._chunked)
                    else:
                        self._context.lib.ma_chunked_retain(c_obj._chunked)
                    stack.callback(self._context.release, "chunked", c_obj._chunked)
                    out_handles.append(c_obj._chunked)
                    out_fields.append(c_obj.field)
                elif name in expr_map:
                    c_idx = _index(computed_tbl, name)
                    ch_val = _table_get_column_handle(self._context, computed_tbl._handle, c_idx)
                    stack.callback(self._context.release, "chunked", ch_val)
                    out_handles.append(ch_val)
                    out_fields.append(computed_tbl.schema.field(c_idx))
                else:
                    s_idx = _index(self, name)
                    ch_val = _table_get_column_handle(self._context, self._handle, s_idx)
                    stack.callback(self._context.release, "chunked", ch_val)
                    out_handles.append(ch_val)
                    out_fields.append(self.schema.field(s_idx))

            new_schema = pa.schema(out_fields, metadata=self.schema.metadata)
            if _use_native(self._context, "ma_table_create"):
                s_cap = new_schema.__arrow_c_schema__()
                st, err, out_tbl_val = self._context._native.table_create(
                    ctx_handle, s_cap, out_handles, self.num_rows
                )
                self._context._raise_status(st, err)
            else:
                sc = f.ArrowSchema()
                new_schema._export_to_c(c.addressof(sc))
                out_tbl = c.c_void_p()
                try:
                    self._context.check(
                        self._context.lib.ma_table_create(
                            ctx_handle,
                            c.byref(sc),
                            (c.c_void_p * len(out_handles))(*out_handles),
                            len(out_handles),
                            self.num_rows,
                            c.byref(out_tbl),
                        )
                    )
                finally:
                    f.release_export(sc)
                out_tbl_val = out_tbl.value
            return Table(self._context, out_tbl_val, schema=new_schema)

    def _filter_expr(self, predicate, *, null_selection="drop", overflow="checked", execution=None) -> "Table":
        if null_selection not in ("drop", "emit_null"):
            raise ValueError("null_selection must be 'drop' or 'emit_null'")
        opts = _project_options(overflow)
        nodes, memo = [], {}
        pred_root = _compile_expr(predicate, lambda nm: _index(self, nm), nodes, memo)
        mode = f.DROP if null_selection == "drop" else f.EMIT_NULL
        route = execution_route(self._context, execution)
        native = _native(self._context, "ma_table_filter_expr")
        c_nodes = (f.ExprNode * len(nodes))(*nodes)
        with _borrow_context(self._context) as ctx_h:
            ctx_handle = ctx_h or _active_ctx_handle(self._context)

            def _run(exec_route):
                if _use_native(self._context, "ma_table_filter_expr"):
                    st, err, h_val = self._context._native.table_filter_expr(
                        ctx_handle, self._handle, bytes(c_nodes), pred_root, mode, bytes(opts), exec_route
                    )
                    self._context._raise_status(st, err)
                    return h_val
                out_h = c.c_void_p()
                self._context.check(
                    native(
                        ctx_handle, self._handle, c_nodes, len(nodes),
                        pred_root, mode, c.byref(opts), exec_route, c.byref(out_h),
                    )
                )
                return out_h.value

            try:
                out_val = _run(route)
            except NativeError as err:
                if execution is None and err.status == f.ENOTSUP:
                    out_val = _run(f.CPU)
                else:
                    raise
        return Table(self._context, out_val)

    def _count_expr(self, predicate, *, overflow="checked", execution=None) -> int:
        opts = _project_options(overflow)
        nodes, memo = [], {}
        pred_root = _compile_expr(predicate, lambda nm: _index(self, nm), nodes, memo)
        route = execution_route(self._context, execution)
        native = _native(self._context, "ma_table_count_expr")
        c_nodes = (f.ExprNode * len(nodes))(*nodes)
        with _borrow_context(self._context) as ctx_h:
            ctx_handle = ctx_h or _active_ctx_handle(self._context)
            if _use_native(self._context, "ma_table_count_expr"):
                st, err, cnt = self._context._native.table_count_expr(
                    ctx_handle, self._handle, bytes(c_nodes), pred_root, bytes(opts), route
                )
                self._context._raise_status(st, err)
                return int(cnt)
            out_cnt = c.c_uint64(0)
            self._context.check(
                native(
                    ctx_handle, self._handle, c_nodes, len(nodes),
                    pred_root, c.byref(opts), route, c.byref(out_cnt),
                )
            )
        return int(out_cnt.value)

    def filter(self, predicate, *, null_selection="drop", overflow="checked", execution=None) -> "Table":
        if _is_expr_like(predicate):
            return self._filter_expr(
                predicate, null_selection=null_selection, overflow=overflow, execution=execution
            )
        if null_selection not in ("drop", "emit_null"):
            raise ValueError("null_selection must be 'drop' or 'emit_null'")
        mask_col = _as_selector_column(predicate, self._context, kind="mask")
        mode = f.DROP if null_selection == "drop" else f.EMIT_NULL
        route = execution_route(self._context, execution)
        with _borrow_context(self._context) as ctx_h:
            ctx_handle = ctx_h or _active_ctx_handle(self._context)

            def _run(exec_route):
                if _use_native(self._context, "ma_table_filter"):
                    st, err, h_val = self._context._native.table_filter(
                        ctx_handle, self._handle, mask_col._chunked, mode, exec_route
                    )
                    self._context._raise_status(st, err)
                    return h_val
                out = c.c_void_p()
                self._context.check(
                    self._context.lib.ma_table_filter(
                        ctx_handle, self._handle, mask_col._chunked, mode, exec_route, c.byref(out)
                    )
                )
                return out.value

            try:
                out_h = _run(route)
            except NativeError as err:
                if execution is None and err.status == f.ENOTSUP:
                    out_h = _run(f.CPU)
                else:
                    raise
        return Table(self._context, out_h)

    def filter_where(self, column_name, op, value, *, execution=None) -> "Table":
        idx = _index(self, column_name)
        pred = _predicate(self.schema.field(idx).type, op, value)
        route = execution_route(self._context, execution)
        native = _native(self._context, "ma_table_filter_where")
        with _borrow_context(self._context) as ctx_h:
            ctx_handle = ctx_h or _active_ctx_handle(self._context)

            def _run(exec_route):
                if _use_native(self._context, "ma_table_filter_where"):
                    st, err, h_val = self._context._native.table_filter_where(
                        ctx_handle, self._handle, idx, bytes(pred), exec_route
                    )
                    self._context._raise_status(st, err)
                    return h_val
                out_h = c.c_void_p()
                self._context.check(
                    native(ctx_handle, self._handle, idx, c.byref(pred), exec_route, c.byref(out_h))
                )
                return out_h.value

            try:
                out_val = _run(route)
            except NativeError as err:
                if execution is None and err.status == f.ENOTSUP:
                    out_val = _run(f.CPU)
                else:
                    raise
        return Table(self._context, out_val, schema=self.schema)

    def join(
        self,
        other,
        on,
        *,
        right_on=None,
        how="inner",
        null_keys="never",
        uniqueness="any",
        suffixes=("_x", "_y"),
        max_output_rows=0,
        execution=None,
    ) -> "Table":
        if how not in _JOIN_KINDS:
            raise ValueError("how must be 'inner', 'left', 'semi' or 'anti'")
        if null_keys not in _NULL_MODES:
            raise ValueError("null_keys must be 'match' or 'never'")
        if uniqueness not in _UNIQUENESS_MODES:
            raise ValueError("uniqueness must be 'any' or 'build_unique'")
        if (
            not isinstance(suffixes, (list, tuple))
            or len(suffixes) != 2
            or any(s is not None and not isinstance(s, str) for s in suffixes)
        ):
            raise ValueError("suffixes must be two strings or None")

        lhs_keys = [on] if isinstance(on, str) else list(on)
        rhs_keys = lhs_keys if right_on is None else ([right_on] if isinstance(right_on, str) else list(right_on))
        if not lhs_keys or len(lhs_keys) != len(rhs_keys):
            raise ValueError("on and right_on must specify the same positive number of key columns")

        rhs = other if (isinstance(other, Table) and other._context is self._context) else table(other, context=self._context)
        left_names = self.column_names
        right_names = rhs.column_names
        if len(set(left_names)) != len(left_names) or len(set(right_names)) != len(right_names):
            raise ValueError("join tables must have unique column names")
        lk_indices = [_index(self, nm) for nm in lhs_keys]
        rk_indices = [_index(rhs, nm) for nm in rhs_keys]
        if len(set(lk_indices)) != len(lk_indices) or len(set(rk_indices)) != len(rk_indices):
            raise ValueError("join key columns must be distinct on each side")

        opts = f.JoinOptions(
            struct_size=c.sizeof(f.JoinOptions),
            abi_version=f.ARROW_ABI_VERSION,
            kind=_JOIN_KINDS[how],
            null_keys=_NULL_MODES[null_keys],
            uniqueness=_UNIQUENESS_MODES[uniqueness],
            flags=0,
            max_output_rows=int(max_output_rows),
        )
        route = execution_route(self._context, execution)
        native = _native(self._context, "ma_table_join")
        lsuf = (suffixes[0] or "").encode()
        rsuf = (suffixes[1] or "").encode()
        with _borrow_context(self._context) as ctx_h:
            ctx_handle = ctx_h or _active_ctx_handle(self._context)

            def _run(exec_route):
                if _use_native(self._context, "ma_table_join"):
                    st, err, h_val = self._context._native.table_join(
                        ctx_handle, self._handle, rhs._handle, lk_indices, rk_indices, lsuf, rsuf, bytes(opts), exec_route
                    )
                    self._context._raise_status(st, err)
                    return h_val
                c_lk = (c.c_int64 * len(lk_indices))(*lk_indices)
                c_rk = (c.c_int64 * len(rk_indices))(*rk_indices)
                out_h = c.c_void_p()
                self._context.check(
                    native(
                        ctx_handle, self._handle, rhs._handle,
                        c_lk, c_rk, len(lk_indices), lsuf, rsuf, c.byref(opts), exec_route, c.byref(out_h),
                    )
                )
                return out_h.value

            try:
                out_val = _run(route)
            except NativeError as err:
                if execution is None and err.status == f.ENOTSUP:
                    out_val = _run(f.CPU)
                else:
                    raise
        return Table(self._context, out_val)

    def groupby(
        self,
        *by,
        order="first",
        drop_null_keys=True,
        overflow="checked",
        float_equivalence="numeric",
        max_cardinality=0,
        execution=None,
    ) -> GroupBy:
        if not by or by == (None,):
            by_arg = None
        elif len(by) == 1 and isinstance(by[0], (list, tuple, str)):
            by_arg = by[0]
        else:
            by_arg = list(by)
        return GroupBy(
            self,
            by_arg,
            order=order,
            drop_null_keys=drop_null_keys,
            overflow=overflow,
            float_equivalence=float_equivalence,
            max_cardinality=max_cardinality,
            execution=execution,
        )

    def _group_aggregate_specs(
        self,
        keys,
        specs,
        measures,
        checked_only,
        *,
        order="first",
        drop_null_keys=True,
        overflow="checked",
        float_equivalence="numeric",
        max_cardinality=0,
        execution=None,
    ) -> "Table":
        for name in checked_only:
            _index(self, name)
        col_names = list(dict.fromkeys((*keys, *measures)))
        for name in col_names:
            _index(self, name)

        route = execution_route(self._context, execution)
        native = _native(self._context, "ma_table_group_aggregate")
        opts = f.GroupAggregateOptions(
            struct_size=c.sizeof(f.GroupAggregateOptions),
            abi_version=f.ARROW_ABI_VERSION,
            order=f.FACTORIZE_FIRST if order == "first" else f.FACTORIZE_SORTED,
            overflow_mode=f.OVERFLOW_CHECKED if overflow == "checked" else f.OVERFLOW_WRAP,
            float_equivalence=f.EQUIVALENCE_NUMERIC if float_equivalence == "numeric" else f.EQUIVALENCE_BITWISE,
            flags=f.GROUP_DROP_NULL_KEYS if drop_null_keys else 0,
            max_cardinality=int(max_cardinality),
        )
        agg_names = [out_name for out_name, _, _, _ in specs]

        all_names = self.column_names
        unique_schema = len(set(all_names)) == len(all_names)

        with _borrow_context(self._context) as ctx_h, ExitStack() as resources:
            ctx_handle = ctx_h or _active_ctx_handle(self._context)
            if unique_schema:
                in_table = self._handle
                slot_of = {name: _index(self, name) for name in col_names}
            elif col_names:
                handles = []
                for name in col_names:
                    ch_val = _table_get_column_handle(self._context, self._handle, _index(self, name))
                    resources.callback(self._context.release, "chunked", ch_val)
                    handles.append(ch_val)
                in_table = _named_table(self._context, resources, handles, col_names, self.num_rows)
                slot_of = {name: i for i, name in enumerate(col_names)}
            else:
                in_table = self._context.table_create([], self.num_rows)
                resources.callback(self._context.release, "table", in_table)
                slot_of = {}

            key_slots = [slot_of[k] for k in keys]
            c_aggs = (f.AggSpec * len(specs))(*(
                f.AggSpec(
                    struct_size=c.sizeof(f.AggSpec),
                    abi_version=f.ARROW_ABI_VERSION,
                    op=op_code,
                    flags=0,
                    column=-1 if col_x is None else slot_of[col_x],
                    aux_column=-1 if col_y is None else slot_of[col_y],
                )
                for _, op_code, col_x, col_y in specs
            ))

            def _run(exec_route):
                if _use_native(self._context, "ma_table_group_aggregate"):
                    st, err, h_val = self._context._native.table_group_aggregate(
                        ctx_handle, in_table, key_slots, bytes(c_aggs) if specs else b"",
                        agg_names, bytes(opts), exec_route,
                    )
                    self._context._raise_status(st, err)
                    return h_val
                c_keys = (c.c_int64 * len(key_slots))(*key_slots) if key_slots else None
                enc_names = [nm.encode() for nm in agg_names]
                c_names = (c.c_char_p * len(enc_names))(*enc_names)
                out_h = c.c_void_p()
                self._context.check(
                    native(
                        ctx_handle, in_table, c_keys, len(key_slots),
                        c_aggs, c_names, len(specs), c.byref(opts), exec_route, c.byref(out_h),
                    )
                )
                return out_h.value

            try:
                out_val = _run(route)
            except NativeError as err:
                if execution is None and err.status == f.ENOTSUP:
                    out_val = _run(f.CPU)
                else:
                    raise
            res_tbl = Table(self._context, out_val)
            if not unique_schema and self.schema.metadata:
                res_tbl = res_tbl._with_root_metadata(self.schema.metadata)
            return res_tbl

    def sort_by(self, by, *, ascending=True, nulls="last", execution=None) -> "Table":
        if nulls not in ("first", "last"):
            raise ValueError("nulls must be 'first' or 'last'")
        null_place = f.AT_START if nulls == "first" else f.AT_END

        # Support str, list[str], or list[(col, 'asc'|'desc'|bool)]
        if isinstance(by, str) or (
            isinstance(by, tuple) and len(by) == 2 and isinstance(by[0], str)
            and (isinstance(by[1], bool) or by[1] in ("asc", "desc", "ascending", "descending"))
        ):
            items = [by]
        else:
            items = list(by)
        if not items:
            raise ValueError("by must specify at least one sort column")

        if isinstance(ascending, bool):
            asc_flags = [ascending] * len(items)
        else:
            asc_flags = [bool(a) for a in ascending]
            if len(asc_flags) != len(items):
                raise ValueError("ascending sequence length must match by")

        sort_keys = []
        for item, default_asc in zip(items, asc_flags):
            if isinstance(item, str):
                col_idx = _index(self, item)
                order_dir = f.ASCENDING if default_asc else f.DESCENDING
            elif isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[0], str):
                col_idx = _index(self, item[0])
                direction = item[1]
                if isinstance(direction, bool):
                    order_dir = f.ASCENDING if direction else f.DESCENDING
                elif direction in ("asc", "ascending"):
                    order_dir = f.ASCENDING
                elif direction in ("desc", "descending"):
                    order_dir = f.DESCENDING
                else:
                    raise ValueError(f"invalid sort direction {direction!r}")
            else:
                raise TypeError(f"invalid sort key {item!r}")
            sort_keys.append(f.SortKey(col_idx, order_dir, 0))

        c_keys = (f.SortKey * len(sort_keys))(*sort_keys)
        route = execution_route(self._context, execution)

        with _borrow_context(self._context) as ctx_h, ExitStack() as stack:
            ctx_handle = ctx_h or _active_ctx_handle(self._context)

            def _run_sort(exec_route):
                if _use_native(self._context, "ma_table_sort_indices"):
                    st, err, col_val = self._context._native.table_sort_indices(
                        ctx_handle, self._handle, bytes(c_keys), null_place, exec_route
                    )
                    self._context._raise_status(st, err)
                    return col_val
                idx_col_h = c.c_void_p()
                self._context.check(
                    self._context.lib.ma_table_sort_indices(
                        ctx_handle, self._handle, c_keys, len(sort_keys),
                        null_place, exec_route, c.byref(idx_col_h),
                    )
                )
                return idx_col_h.value

            try:
                idx_col_val = _run_sort(route)
            except NativeError as err:
                if execution is None and err.status == f.ENOTSUP:
                    idx_col_val = _run_sort(f.CPU)
                else:
                    raise
            idx_chunked_h = self._context.wrap_column(idx_col_val)
            stack.callback(self._context.release, "chunked", idx_chunked_h)

            def _run_take(exec_route):
                if _use_native(self._context, "ma_table_take"):
                    st, err, t_val = self._context._native.table_take(
                        ctx_handle, self._handle, idx_chunked_h, exec_route
                    )
                    self._context._raise_status(st, err)
                    return t_val
                out_h = c.c_void_p()
                self._context.check(
                    self._context.lib.ma_table_take(
                        ctx_handle, self._handle, idx_chunked_h, exec_route, c.byref(out_h)
                    )
                )
                return out_h.value

            try:
                out_val = _run_take(route)
            except NativeError as err:
                if execution is None and err.status == f.ENOTSUP:
                    out_val = _run_take(f.CPU)
                else:
                    raise
            return Table(self._context, out_val, schema=self.schema)

    def top_k(
        self,
        k,
        order_by,
        *,
        by=None,
        group_order="first",
        nulls="last",
        float_equivalence="numeric",
        drop_null_keys=True,
        drop_null_order=True,
        max_cardinality=0,
        execution=None,
    ) -> "Table":
        if isinstance(k, bool) or not isinstance(k, Integral) or k < 0:
            raise ValueError("k must be a non-negative integer")
        if group_order not in ("first", "sorted"):
            raise ValueError("group_order must be 'first' or 'sorted'")
        if nulls not in ("first", "last"):
            raise ValueError("nulls must be 'first' or 'last'")
        if float_equivalence not in ("bitwise", "numeric"):
            raise ValueError("float_equivalence must be 'bitwise' or 'numeric'")

        col_names = self.column_names
        if len(set(col_names)) != len(col_names):
            raise ValueError("table columns must have distinct names")
        group_names = [] if by is None else ([by] if isinstance(by, str) else list(by))
        group_indices = [_index(self, nm) for nm in group_names]
        if len(set(group_indices)) != len(group_indices):
            raise ValueError("by must contain distinct column names")
        order_specs = _parse_order_keys(col_names, order_by)

        flags = (f.GROUP_DROP_NULL_KEYS if drop_null_keys else 0) | (
            f.TOP_K_DROP_NULL_ORDER if drop_null_order else 0
        )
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
        route = execution_route(self._context, execution)
        native = _native(self._context, "ma_table_top_k")
        with _borrow_context(self._context) as ctx_h:
            ctx_handle = ctx_h or _active_ctx_handle(self._context)
            if _use_native(self._context, "ma_table_top_k"):
                st, err, out_val = self._context._native.table_top_k(
                    ctx_handle, self._handle, group_indices, order_specs, bytes(opts), route
                )
                self._context._raise_status(st, err)
            else:
                c_groups = (c.c_int64 * max(len(group_indices), 1))(*group_indices) if group_indices else None
                c_orders = (f.SortKey * len(order_specs))(*(f.SortKey(idx, direction, 0) for idx, direction in order_specs))
                out_h = c.c_void_p()
                self._context.check(
                    native(
                        ctx_handle, self._handle, c_groups, len(group_indices),
                        c_orders, len(order_specs), c.byref(opts), route, c.byref(out_h),
                    )
                )
                out_val = out_h.value
        return Table(self._context, out_val, schema=self.schema)

    def take(self, indices, *, null_selection="emit_null", execution=None) -> "Table":
        if null_selection not in ("emit_null", "drop"):
            raise ValueError("null_selection must be 'emit_null' or 'drop'")
        idx_col = _as_selector_column(indices, self._context, kind="indices")
        if null_selection == "drop" and idx_col.null_count > 0:
            valid_arr = pc.drop_null(idx_col.to_arrow(chunked=True))
            idx_col = column(valid_arr, context=self._context)
        route = execution_route(self._context, execution)
        with _borrow_context(self._context) as ctx_h:
            ctx_handle = ctx_h or _active_ctx_handle(self._context)

            def _run(exec_route):
                if _use_native(self._context, "ma_table_take"):
                    st, err, h_val = self._context._native.table_take(
                        ctx_handle, self._handle, idx_col._chunked, exec_route
                    )
                    self._context._raise_status(st, err)
                    return h_val
                out = c.c_void_p()
                self._context.check(
                    self._context.lib.ma_table_take(
                        ctx_handle, self._handle, idx_col._chunked, exec_route, c.byref(out)
                    )
                )
                return out.value

            try:
                out_h = _run(route)
            except NativeError as err:
                if execution is None and err.status == f.ENOTSUP:
                    out_h = _run(f.CPU)
                else:
                    raise
        return Table(self._context, out_h)

    def slice(self, offset: int, length: int = None) -> "Table":
        if offset < 0:
            raise ValueError("slice offset must be non-negative")
        if length is not None and length < 0:
            raise ValueError("slice length must be non-negative")
        n = self.num_rows
        start = min(int(offset), n)
        stop = n if length is None else min(n, start + int(length))
        if start == 0 and stop == n:
            return self
        if self.num_columns == 0:
            return Table._empty_columns_table(self._context, stop - start, schema=self.schema)
        idx = pa.array(np.arange(start, stop, dtype=np.int64), type=pa.int64())
        return self.take(idx)

    def head(self, n: int = 5) -> "Table":
        if n < 0:
            raise ValueError("n must be non-negative")
        return self.slice(0, int(n))

    def combine_chunks(self, execution=None) -> "Table":
        route = f.AUTO if execution is None else execution_route(self._context, execution)
        with _borrow_context(self._context) as ctx_h:
            ctx_handle = ctx_h or _active_ctx_handle(self._context)
            if _use_native(self._context, "ma_table_combine"):
                st, err, out_h = self._context._native.table_combine(ctx_handle, self._handle, route)
                self._context._raise_status(st, err)
            else:
                out = c.c_void_p()
                self._context.check(
                    self._context.lib.ma_table_combine(ctx_handle, self._handle, route, c.byref(out))
                )
                out_h = out.value
        return Table(self._context, out_h, schema=self.schema)

    def count(self, predicate=None, *, overflow="checked", execution=None) -> int:
        if predicate is None:
            return self.num_rows
        if _is_expr_like(predicate):
            return self._count_expr(predicate, overflow=overflow, execution=execution)
        mask_col = _as_selector_column(predicate, self._context, kind="mask")
        route = execution_route(self._context, execution)
        with _borrow_context(self._context) as ctx_h:
            ctx_handle = ctx_h or _active_ctx_handle(self._context)

            def _run(exec_route):
                if _use_native(self._context, "ma_chunked_filter_count"):
                    st, err, cnt = self._context._native.chunked_filter_count(
                        ctx_handle, mask_col._chunked, exec_route
                    )
                    self._context._raise_status(st, err)
                    return int(cnt)
                out_cnt = c.c_uint64(0)
                self._context.check(
                    self._context.lib.ma_chunked_filter_count(
                        ctx_handle, mask_col._chunked, exec_route, c.byref(out_cnt)
                    )
                )
                return int(out_cnt.value)

            try:
                return _run(route)
            except NativeError as err:
                if execution is None and err.status == f.ENOTSUP:
                    return _run(f.CPU)
                raise

    # -- Exporters ------------------------------------------------------------

    def to_arrow(self) -> pa.Table:
        if self.num_columns == 0 and self.num_rows > 0:
            with pa.RecordBatchReader.from_stream(self) as reader:
                return reader.read_all()
        if hasattr(pa, "table"):
            try:
                return pa.table(self)
            except TypeError:
                pass
        with pa.RecordBatchReader.from_stream(self) as reader:
            return reader.read_all()

    def to_polars(self, *, rechunk: bool = False):
        import polars as pl
        df = pl.DataFrame(self)
        return df.rechunk() if rechunk else df

    def to_pandas(self, *, types_mapper=None, arrow_dtypes: bool = False):
        import pandas as pd

        if self.num_columns == 0:
            return pd.DataFrame(index=pd.RangeIndex(self.num_rows))
        if types_mapper is not None:
            pa_tbl = self.to_arrow()
            if len(set(pa_tbl.schema.names)) != pa_tbl.num_columns:
                idx = pd.RangeIndex(pa_tbl.num_rows)
                return pd.concat(
                    [
                        pa_tbl.column(i)
                        .to_pandas(types_mapper=types_mapper)
                        .set_axis(idx)
                        .rename(pa_tbl.schema.field(i).name)
                        for i in range(pa_tbl.num_columns)
                    ],
                    axis=1,
                )
            return pa_tbl.to_pandas(types_mapper=types_mapper)
        if arrow_dtypes:
            from . import _residency

            schema = self.schema
            names = [field.name for field in schema]
            ext_cols = []
            with _borrow_context(self._context):
                for idx, field in enumerate(schema):
                    ch_h = _table_get_column_handle(self._context, self._handle, idx)
                    try:
                        pa_ca = _residency.export(self._context, ch_h, field.type)
                    finally:
                        self._context.release("chunked", ch_h)
                    ext_cols.append((field.name, pd.arrays.ArrowExtensionArray(pa_ca)))

            ridx = pd.RangeIndex(self.num_rows)
            if len(set(names)) != len(names):
                return pd.concat(
                    [pd.Series(arr, index=ridx, name=nm, copy=False) for nm, arr in ext_cols],
                    axis=1,
                )
            return pd.DataFrame(dict(ext_cols), index=ridx, copy=False)
        return _finish_agg(self.to_arrow(), "pandas")

    def to_pydict(self) -> dict:
        return self.to_arrow().to_pydict()

    def __repr__(self) -> str:
        dev = "metal" if self.is_metal_resident else "cpu"
        cols_preview = ", ".join(f"{fd.name}: {fd.type}" for fd in list(self.schema)[:8])
        if self.num_columns > 8:
            cols_preview += f", ... (+{self.num_columns - 8} more)"
        return (
            f"Table(rows={self.num_rows}, columns={self.num_columns}, "
            f"device={dev!r}, schema=[{cols_preview}])"
        )


# ---------------------------------------------------------------------------
# Constructors & Ecosystem Bridges
# ---------------------------------------------------------------------------

def _as_selector_column(selector, context, *, kind: str) -> Column:
    if isinstance(selector, Column):
        col_obj = selector if selector._context is context else column(selector, context=context)
    else:
        col_obj = column(selector, context=context)

    if pa.types.is_null(col_obj.type):
        empty_t = pa.int64() if kind == "indices" else pa.bool_()
        col_obj = column(pa.array([None] * len(col_obj), type=empty_t), context=context)

    if kind == "indices":
        if not pa.types.is_integer(col_obj.type):
            raise TypeError(f"take indices must have an integer type, got {col_obj.type}")
    else:
        if not pa.types.is_boolean(col_obj.type):
            raise TypeError(f"filter mask must have boolean type, got {col_obj.type}")
    return col_obj


def _polars_dtype_needs_compat(pl_mod, dt) -> bool:
    if dt in (pl_mod.String, pl_mod.Binary) or dt == pl_mod.Categorical:
        return True
    cat_types = tuple(t for t in (getattr(pl_mod, "Categorical", None), getattr(pl_mod, "Enum", None)) if isinstance(t, type))
    if cat_types and isinstance(dt, cat_types):
        return True
    inner = getattr(dt, "inner", None)
    if inner is not None:
        return _polars_dtype_needs_compat(pl_mod, inner)
    fields = getattr(dt, "fields", None)
    if fields is not None:
        return any(_polars_dtype_needs_compat(pl_mod, fd.dtype) for fd in fields)
    return False


def _reinterpret_unsigned_dict_chunked(chunked: pa.ChunkedArray) -> pa.ChunkedArray:
    if not pa.types.is_dictionary(chunked.type) or not pa.types.is_unsigned_integer(chunked.type.index_type):
        return chunked
    idx_type = chunked.type.index_type
    max_dict_len = max((len(ch.dictionary) for ch in chunked.chunks), default=0)
    if idx_type == pa.uint32() and max_dict_len < (1 << 31):
        signed_t, zero_copy = pa.int32(), True
    elif idx_type == pa.uint16():
        signed_t, zero_copy = (pa.int16(), True) if max_dict_len <= (1 << 15) else (pa.int32(), False)
    elif idx_type == pa.uint8():
        signed_t, zero_copy = (pa.int8(), True) if max_dict_len <= (1 << 7) else (pa.int16(), False)
    else:
        return chunked

    if not chunked.chunks:
        target_dt = pa.dictionary(signed_t, chunked.type.value_type, ordered=chunked.type.ordered)
        return pa.chunked_array([], type=target_dt)

    fixed_chunks = []
    for ch in chunked.chunks:
        idx = ch.indices
        if zero_copy:
            re_idx = pa.Array.from_buffers(
                signed_t, len(idx), idx.buffers(), null_count=idx.null_count, offset=idx.offset
            )
        else:
            re_idx = idx.cast(signed_t)
        fixed_chunks.append(pa.DictionaryArray.from_arrays(re_idx, ch.dictionary, ordered=ch.type.ordered))
    return pa.chunked_array(fixed_chunks, type=fixed_chunks[0].type)


def _normalize_arrow_chunked_compat(chunked: pa.ChunkedArray) -> pa.ChunkedArray:
    if hasattr(pa.types, "is_string_view") and pa.types.is_string_view(chunked.type):
        return chunked.cast(pa.large_string())
    if hasattr(pa.types, "is_binary_view") and pa.types.is_binary_view(chunked.type):
        return chunked.cast(pa.large_binary())
    return _reinterpret_unsigned_dict_chunked(chunked)


def _normalize_arrow_table_dicts(at: pa.Table) -> pa.Table:
    changed = False
    new_cols = []
    new_fields = []
    for i, field in enumerate(at.schema):
        col_data = at.column(i)
        fixed = _normalize_arrow_chunked_compat(col_data)
        if fixed.type != col_data.type:
            changed = True
            new_fields.append(pa.field(field.name, fixed.type, nullable=field.nullable, metadata=field.metadata))
        else:
            new_fields.append(field)
        new_cols.append(fixed)
    if not changed:
        return at
    return pa.Table.from_arrays(new_cols, schema=pa.schema(new_fields, metadata=at.schema.metadata))


def from_polars(source, *, context=None, execution=None):
    """Import a Polars DataFrame, LazyFrame, or Series into resident Metal/CPU memory."""
    import polars as pl

    ctx = context if context is not None else get_context()
    if isinstance(source, pl.LazyFrame):
        source = source.collect()

    if isinstance(source, pl.DataFrame):
        if source.width == 0:
            return Table._empty_columns_table(ctx, source.height)
        if not any(_polars_dtype_needs_compat(pl, dt) for dt in source.dtypes):
            return Table._from_stream_capsule(ctx, source.__arrow_c_stream__())
        at = source.to_arrow(compat_level=pl.CompatLevel.oldest())
        at = _normalize_arrow_table_dicts(at)
        return Table._from_arrow_table(ctx, at)

    if isinstance(source, pl.Series):
        col_name = source.name or ""
        if not _polars_dtype_needs_compat(pl, source.dtype):
            with _borrow_context(ctx):
                ch_h = _import_chunked_stream_capsule(ctx, source.__arrow_c_stream__())
            col_obj = Column(ctx, ch_h)
            return col_obj.rename(col_name) if col_obj.name != col_name else col_obj
        at = source.to_frame().to_arrow(compat_level=pl.CompatLevel.oldest())
        at = _normalize_arrow_table_dicts(at)
        return Table._from_arrow_table(ctx, at).column(0)

    raise TypeError(f"expected a Polars DataFrame, LazyFrame or Series, got {type(source).__name__}")


def from_pandas(df, *, preserve_index: bool | None = False, context=None, execution=None):
    """Import a pandas DataFrame or Series into resident Metal/CPU memory."""
    import pandas as pd
    from . import _residency

    if preserve_index is not None and not isinstance(preserve_index, bool):
        raise TypeError("preserve_index must be True, False, or None")

    ctx = context if context is not None else get_context()
    if isinstance(df, pd.DataFrame):
        no_index = preserve_index is False or (
            preserve_index is None
            and isinstance(df.index, pd.RangeIndex)
            and df.index.name is None
        )
        ncols = len(df.columns)
        if ncols == 0 and no_index:
            return Table._empty_columns_table(ctx, len(df))

        eff_preserve = (
            True
            if (
                preserve_index is None
                and isinstance(df.index, pd.RangeIndex)
                and df.index.name is not None
            )
            else preserve_index
        )

        if ncols > 0 and no_index:
            series_cols = [df.iloc[:, i] for i in range(ncols)]
            if all(isinstance(s.array, pd.arrays.ArrowExtensionArray) for s in series_cols):
                cols = []
                fields = []
                for col_label, s in zip(df.columns, series_cols):
                    col_name = str(col_label)
                    raw_ca = s.array._pa_array
                    if isinstance(raw_ca, pa.Array):
                        raw_ca = pa.chunked_array([raw_ca])
                    pa_ca = _normalize_arrow_chunked_compat(raw_ca)
                    with _borrow_context(ctx):
                        ch_h, _ = _residency.acquire(ctx, pa_ca)
                    c_obj = Column(ctx, ch_h)
                    if c_obj.name != col_name:
                        c_obj = c_obj.rename(col_name)
                        actual_field = pa.Field._import_from_c_capsule(c_obj.__arrow_c_schema__())
                    else:
                        actual_field = c_obj.field
                    cols.append(c_obj)
                    fields.append(actual_field)
                schema = pa.schema(fields)
                with _borrow_context(ctx) as ctx_h:
                    ctx_handle = ctx_h or _active_ctx_handle(ctx)
                    if _use_native(ctx, "ma_table_create"):
                        s_cap = schema.__arrow_c_schema__()
                        st, err, out_val = ctx._native.table_create(
                            ctx_handle, s_cap, [c_obj._chunked for c_obj in cols], len(df)
                        )
                        ctx._raise_status(st, err)
                    else:
                        sc = f.ArrowSchema()
                        schema._export_to_c(c.addressof(sc))
                        out = c.c_void_p()
                        try:
                            c_handles = (c.c_void_p * len(cols))(*(c_obj._chunked for c_obj in cols))
                            ctx.check(
                                ctx.lib.ma_table_create(
                                    ctx_handle, c.byref(sc), c_handles, len(cols), len(df), c.byref(out)
                                )
                            )
                        finally:
                            f.release_export(sc)
                        out_val = out.value
                return Table(ctx, out_val, schema=schema)

        if ncols > 0 and not df.columns.is_unique:
            pa_cols = []
            pa_fields = []
            for i in range(ncols):
                col_name = str(df.columns[i])
                s = df.iloc[:, i]
                if isinstance(s.array, pd.arrays.ArrowExtensionArray):
                    raw_ca = s.array._pa_array
                    ca = raw_ca if isinstance(raw_ca, pa.ChunkedArray) else pa.chunked_array([raw_ca])
                else:
                    sub_at = pa.Table.from_pandas(s.to_frame(name="__col__"), preserve_index=False)
                    ca = sub_at.column(0)
                ca = _normalize_arrow_chunked_compat(ca)
                pa_cols.append(ca)
                pa_fields.append(pa.field(col_name, ca.type))
            if not no_index:
                idx_at = pa.Table.from_pandas(df.iloc[:, :0], preserve_index=eff_preserve)
                for j, idx_field in enumerate(idx_at.schema):
                    idx_ca = _normalize_arrow_chunked_compat(idx_at.column(j))
                    pa_cols.append(idx_ca)
                    pa_fields.append(pa.field(idx_field.name, idx_ca.type))
            at = pa.Table.from_arrays(pa_cols, schema=pa.schema(pa_fields))
            return Table._from_arrow_table(ctx, at)

        at = pa.Table.from_pandas(df, preserve_index=eff_preserve)
        if at.num_columns == 0:
            return Table._empty_columns_table(ctx, len(df))
        meta = dict(at.schema.metadata or {})
        meta.pop(b"pandas", None)
        at = _normalize_arrow_table_dicts(at.replace_schema_metadata(meta or None))
        return Table._from_arrow_table(ctx, at)

    if isinstance(df, pd.Series):
        nm = str(df.name) if df.name is not None else ""
        if isinstance(df.array, pd.arrays.ArrowExtensionArray):
            raw_ca = df.array._pa_array
            if isinstance(raw_ca, pa.Array):
                raw_ca = pa.chunked_array([raw_ca])
            pa_ca = _normalize_arrow_chunked_compat(raw_ca)
            with _borrow_context(ctx):
                ch_h, _ = _residency.acquire(ctx, pa_ca)
            col_obj = Column(ctx, ch_h)
            return col_obj.rename(nm) if col_obj.name != nm else col_obj
        arr = pa.Array.from_pandas(df)
        if isinstance(arr, pa.ChunkedArray):
            arr = _normalize_arrow_chunked_compat(arr)
        elif isinstance(arr, pa.Array):
            if hasattr(pa.types, "is_string_view") and pa.types.is_string_view(arr.type):
                arr = arr.cast(pa.large_string())
            elif hasattr(pa.types, "is_binary_view") and pa.types.is_binary_view(arr.type):
                arr = arr.cast(pa.large_binary())
        return column(arr, name=nm, context=ctx)

    raise TypeError(f"expected a pandas DataFrame or Series, got {type(df).__name__}")


def _import_raw_metal_dlpack_to_numpy(ext_tensor) -> np.ndarray:
    """Fallback reader for raw kDLMetal DLPack capsules via Apple Silicon unified memory [MTLBuffer contents]."""
    cap = ext_tensor.__dlpack__()
    cap_name = _PyCapsule_GetName(cap)
    if cap_name == _CAP_DLTENSOR_VER:
        ptr = _PyCapsule_GetPointer(cap, _CAP_DLTENSOR_VER)
        mv = c.cast(ptr, c.POINTER(_DLManagedTensorVersioned)).contents
        dlt = mv.dl_tensor
        deleter_ptr = mv.deleter
        _PyCapsule_SetName(cap, _CAP_USED_DLTENSOR_VER)
    elif cap_name == _CAP_DLTENSOR:
        ptr = _PyCapsule_GetPointer(cap, _CAP_DLTENSOR)
        ml = c.cast(ptr, c.POINTER(_DLManagedTensor)).contents
        dlt = ml.dl_tensor
        deleter_ptr = ml.deleter
        _PyCapsule_SetName(cap, _CAP_USED_DLTENSOR)
    else:
        raise BufferError(f"unexpected DLPack capsule name {cap_name!r}")

    try:
        if dlt.ndim != 1 or int(dlt.dtype.lanes) != 1:
            raise ValueError("from_dlpack requires a 1D non-vectorized tensor")
        code, bits = int(dlt.dtype.code), int(dlt.dtype.bits)
        dt_map = {
            (KDL_INT, 8): np.int8, (KDL_INT, 16): np.int16, (KDL_INT, 32): np.int32, (KDL_INT, 64): np.int64,
            (KDL_UINT, 8): np.uint8, (KDL_UINT, 16): np.uint16, (KDL_UINT, 32): np.uint32, (KDL_UINT, 64): np.uint64,
            (KDL_FLOAT, 16): np.float16, (KDL_FLOAT, 32): np.float32, (KDL_FLOAT, 64): np.float64,
        }
        if (code, bits) not in dt_map:
            raise BufferError(f"unsupported DLPack dtype (code={code}, bits={bits})")
        np_dt = np.dtype(dt_map[(code, bits)])
        n = int(dlt.shape[0])
        stride = 1 if not dlt.strides else int(dlt.strides[0])
        if n == 0:
            return np.empty(0, dtype=np_dt)
        if int(dlt.device.device_type) == KDL_METAL:
            objc = c.CDLL("/usr/lib/libobjc.A.dylib")
            objc.sel_registerName.argtypes = [c.c_char_p]
            objc.sel_registerName.restype = c.c_void_p
            msg_send = c.CFUNCTYPE(c.c_void_p, c.c_void_p, c.c_void_p)(("objc_msgSend", objc))
            base = msg_send(dlt.data, objc.sel_registerName(b"contents"))
            if not base:
                raise BufferError("MTLBuffer contents returned NULL; buffer is not CPU-accessible")
            addr = int(base) + int(dlt.byte_offset)
        elif int(dlt.device.device_type) == KDL_CPU:
            addr = int(dlt.data) + int(dlt.byte_offset)
        else:
            raise BufferError(f"unsupported DLPack device_type {dlt.device.device_type}")

        span_elems = (n - 1) * stride + 1
        if stride <= 0:
            raise BufferError("from_dlpack requires positive stride")
        raw = (c.c_ubyte * (span_elems * np_dt.itemsize)).from_address(addr)
        view = np.frombuffer(raw, dtype=np_dt, count=span_elems)[::stride]
        return np.array(view, copy=True)
    finally:
        if deleter_ptr:
            c.CFUNCTYPE(None, c.c_void_p)(deleter_ptr)(ptr)


def from_dlpack(ext_tensor, *, name: str = "", context=None) -> Column:
    """Import a 1D DLPack tensor (CPU or Apple Silicon Metal/MPS/MLX) into a resident Column."""
    ctx = context if context is not None else get_context()
    if isinstance(ext_tensor, _MetalDLPackAdapter):
        ext_tensor = ext_tensor._col
    if isinstance(ext_tensor, Column):
        col_obj = ext_tensor if ext_tensor._context is ctx else column(ext_tensor, context=ctx)
        return col_obj.rename(name) if name and col_obj.name != name else col_obj
    if not hasattr(ext_tensor, "__dlpack__"):
        raise TypeError(f"object of type {type(ext_tensor).__name__} does not implement __dlpack__")

    arr = None
    try:
        arr = np.from_dlpack(ext_tensor)
    except (RuntimeError, BufferError):
        try:
            arr = np.from_dlpack(ext_tensor, device="cpu", copy=True)
        except (RuntimeError, BufferError, TypeError):
            mod_name = type(ext_tensor).__module__
            if mod_name.startswith("mlx"):
                mx = sys.modules.get("mlx.core")
                if mx is not None:
                    mx.eval(ext_tensor)
                arr = np.asarray(ext_tensor)
            else:
                arr = _import_raw_metal_dlpack_to_numpy(ext_tensor)

    if arr.ndim != 1:
        raise ValueError(f"from_dlpack requires a 1D tensor, got {arr.ndim}D shape {arr.shape}")
    if arr.dtype == np.dtype(bool):
        raise BufferError("boolean DLPack tensors are not supported; use Arrow boolean arrays directly")
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    pa_arr = pa.array(arr, from_pandas=False)
    return column(pa_arr, name=name, context=ctx)


def column(source, *, name: str = "", context=None, execution=None) -> Column:
    """Construct a resident Column from an Arrow Array/ChunkedArray, Polars/pandas Series, NumPy array, or sequence."""
    ctx = context if context is not None else get_context()
    if isinstance(source, Column):
        col_obj = source if source._context is ctx else Column(
            ctx, _import_chunked_stream_capsule(ctx, source.__arrow_c_stream__()), field=source.field
        )
        return col_obj.rename(name) if (name and col_obj.name != name) else col_obj

    pl = sys.modules.get("polars")
    if pl is not None and isinstance(source, pl.Series):
        col_obj = from_polars(source, context=ctx, execution=execution)
        return col_obj.rename(name) if (name and col_obj.name != name) else col_obj

    pd = sys.modules.get("pandas")
    if pd is not None and isinstance(source, pd.Series):
        col_obj = from_pandas(source, context=ctx, execution=execution)
        return col_obj.rename(name) if (name and col_obj.name != name) else col_obj

    if isinstance(source, pa.Array):
        if pa.types.is_dictionary(source.type) and pa.types.is_unsigned_integer(source.type.index_type):
            fixed_ch = _reinterpret_unsigned_dict_chunked(pa.chunked_array([source]))
            source = fixed_ch.chunk(0)
        field = pa.field(name or "", source.type)
        s_cap, a_cap = source.__arrow_c_array__()
        if name:
            # Export field with explicit name so native schema carries it directly
            with _borrow_context(ctx):
                col_h, _ = ctx.import_array(source, field)
            return Column._from_single_column(ctx, col_h, field=field)
        with _borrow_context(ctx):
            col_h = _import_column_capsules(ctx, s_cap, a_cap)
        return Column._from_single_column(ctx, col_h, field=field)

    if isinstance(source, pa.ChunkedArray):
        source = _reinterpret_unsigned_dict_chunked(source)
        field = pa.field(name or "", source.type)
        with _borrow_context(ctx):
            ch_h = _import_chunked_stream_capsule(ctx, source.__arrow_c_stream__())
        col_obj = Column(ctx, ch_h, field=pa.field("", source.type))
        return col_obj.rename(name) if name else col_obj

    if hasattr(source, "__arrow_c_array__"):
        s_cap, a_cap = source.__arrow_c_array__()
        with _borrow_context(ctx):
            col_h = _import_column_capsules(ctx, s_cap, a_cap)
        col_obj = Column._from_single_column(ctx, col_h)
        return col_obj.rename(name) if (name and col_obj.name != name) else col_obj

    if hasattr(source, "__arrow_c_stream__"):
        with _borrow_context(ctx):
            ch_h = _import_chunked_stream_capsule(ctx, source.__arrow_c_stream__())
        col_obj = Column(ctx, ch_h)
        return col_obj.rename(name) if (name and col_obj.name != name) else col_obj

    if isinstance(source, np.ndarray):
        if source.ndim != 1:
            raise ValueError(f"Column requires a 1D array, got {source.ndim}D")
        pa_arr = pa.array(source, from_pandas=False)
        return column(pa_arr, name=name, context=ctx)

    pa_arr = pa.array(source)
    return column(pa_arr, name=name, context=ctx)


def table(source, *, preserve_index: bool | None = False, context=None, execution=None) -> Table:
    """Construct a resident Table from an Arrow Table/RecordBatch, dict of columns, Polars/pandas DataFrame, or stream."""
    ctx = context if context is not None else get_context()
    if isinstance(source, Table):
        if source._context is ctx:
            return source
        return Table._from_stream_capsule(ctx, source.__arrow_c_stream__())

    # Lazy Dataset support without top-level circular import
    if type(source).__name__ == "Dataset" and hasattr(source, "collect"):
        tbl = source.collect()
        return tbl if tbl._context is ctx else Table._from_stream_capsule(ctx, tbl.__arrow_c_stream__())

    if isinstance(source, pa.Table):
        return Table._from_arrow_table(ctx, _normalize_arrow_table_dicts(source))

    if isinstance(source, pa.RecordBatch):
        return Table._from_arrow_table(ctx, _normalize_arrow_table_dicts(pa.Table.from_batches([source])))

    pl = sys.modules.get("polars")
    if pl is not None and isinstance(source, (pl.DataFrame, pl.LazyFrame)):
        return from_polars(source, context=ctx, execution=execution)

    pd = sys.modules.get("pandas")
    if pd is not None and isinstance(source, pd.DataFrame):
        return from_pandas(source, preserve_index=preserve_index, context=ctx, execution=execution)

    if isinstance(source, Mapping):
        if not source:
            return Table._empty_columns_table(ctx, 0)
        cols = []
        fields = []
        expected_rows = None
        for k, v in source.items():
            if not isinstance(k, str):
                raise TypeError("table column names must be strings")
            c_obj = column(v, name=k, context=ctx, execution=execution).rename(k)
            if expected_rows is None:
                expected_rows = len(c_obj)
            elif len(c_obj) != expected_rows:
                raise ValueError(f"column {k!r} has length {len(c_obj)}, expected {expected_rows}")
            cols.append(c_obj)
            fields.append(c_obj.field)
        schema = pa.schema(fields)
        with _borrow_context(ctx) as ctx_h:
            ctx_handle = ctx_h or _active_ctx_handle(ctx)
            if _use_native(ctx, "ma_table_create"):
                s_cap = schema.__arrow_c_schema__()
                st, err, out_val = ctx._native.table_create(
                    ctx_handle, s_cap, [c_obj._chunked for c_obj in cols], expected_rows
                )
                ctx._raise_status(st, err)
            else:
                sc = f.ArrowSchema()
                schema._export_to_c(c.addressof(sc))
                out = c.c_void_p()
                try:
                    c_handles = (c.c_void_p * len(cols))(*(c_obj._chunked for c_obj in cols))
                    ctx.check(ctx.lib.ma_table_create(ctx_handle, c.byref(sc), c_handles, len(cols), expected_rows, c.byref(out)))
                finally:
                    f.release_export(sc)
                out_val = out.value
        return Table(ctx, out_val, schema=schema)

    if hasattr(source, "__arrow_c_stream__"):
        return Table._from_stream_capsule(ctx, source.__arrow_c_stream__())

    if hasattr(source, "__arrow_c_array__"):
        s_cap, a_cap = source.__arrow_c_array__()
        batch = pa.RecordBatch._import_from_c_capsule(s_cap, a_cap)
        return Table._from_arrow_table(ctx, _normalize_arrow_table_dicts(pa.Table.from_batches([batch])))

    raise TypeError(f"unsupported table source of type {type(source).__name__}")


def _peek_stream_is_struct(stream_cap) -> bool:
    ptr = _PyCapsule_GetPointer(stream_cap, _CAP_ARROW_STREAM)
    st = c.cast(ptr, c.POINTER(f.ArrowArrayStream))
    if not st.contents.get_schema:
        return False
    sc = f.ArrowSchema()
    get_sc = c.CFUNCTYPE(c.c_int, c.POINTER(f.ArrowArrayStream), c.POINTER(f.ArrowSchema))(st.contents.get_schema)
    rc = get_sc(st, c.byref(sc))
    if rc != 0:
        return False
    try:
        return sc.format == b"+s"
    finally:
        f.release_export(sc)


def from_arrow(source, *, preserve_index: bool | None = False, context=None, execution=None):
    """Import an Arrow/Polars/pandas/PyCapsule object as a resident Table or Column."""
    ctx = context if context is not None else get_context()
    if isinstance(source, Table):
        return table(source, context=ctx, execution=execution)
    if isinstance(source, Column):
        return column(source, context=ctx, execution=execution)
    if isinstance(source, (pa.Table, pa.RecordBatch, Mapping)):
        return table(source, context=ctx, execution=execution)
    if isinstance(source, (pa.Array, pa.ChunkedArray)):
        return column(source, context=ctx, execution=execution)

    pl = sys.modules.get("polars")
    if pl is not None and isinstance(source, (pl.DataFrame, pl.LazyFrame, pl.Series)):
        return from_polars(source, context=ctx, execution=execution)

    pd = sys.modules.get("pandas")
    if pd is not None and isinstance(source, (pd.DataFrame, pd.Series)):
        return from_pandas(source, preserve_index=preserve_index, context=ctx, execution=execution)

    if hasattr(source, "__arrow_c_array__"):
        s_cap, a_cap = source.__arrow_c_array__()
        # Inspect schema format before importing to distinguish RecordBatch (+s) vs Array
        s_ptr = _PyCapsule_GetPointer(s_cap, _CAP_ARROW_SCHEMA)
        sc = c.cast(s_ptr, c.POINTER(f.ArrowSchema))
        is_struct = (sc.contents.format == b"+s") and (sc.contents.name is None or sc.contents.name == b"")
        if is_struct and not isinstance(source, pa.StructArray):
            batch = pa.RecordBatch._import_from_c_capsule(s_cap, a_cap)
            return Table._from_arrow_table(ctx, _normalize_arrow_table_dicts(pa.Table.from_batches([batch])))
        with _borrow_context(ctx):
            col_h = _import_column_capsules(ctx, s_cap, a_cap)
        return Column._from_single_column(ctx, col_h)

    if hasattr(source, "__arrow_c_stream__"):
        stream_cap = source.__arrow_c_stream__()
        if _peek_stream_is_struct(stream_cap):
            return Table._from_stream_capsule(ctx, stream_cap)
        with _borrow_context(ctx):
            ch_h = _import_chunked_stream_capsule(ctx, stream_cap)
        return Column(ctx, ch_h)

    raise TypeError(f"expected an Arrow table, array, dict or PyCapsule producer, got {type(source).__name__}")
