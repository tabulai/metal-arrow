"""ctypes declarations for the libmetalarrow C ABI (``include/ma_runtime.h``,
``include/ma_arrow.h``).

This is the single source of the Python-side struct layouts and function
signatures; the benchmarks and examples import them from here.
"""
import ctypes as c
import os
from pathlib import Path

CPU, GPU, AUTO = 1, 2, 3                      # ma_execution
CPU_STORAGE, METAL_STORAGE = 1, 2             # ma_storage_kind
DROP, EMIT_NULL = 0, 1                        # ma_null_selection
ASCENDING, DESCENDING = 0, 1                  # ma_sort_order
AT_END, AT_START = 0, 1                       # ma_null_placement


class Options(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("storage_kind", c.c_uint32),
                ("flags", c.c_uint32), ("memory_limit_bytes", c.c_uint64), ("external", c.c_uint64),
                ("reserved", c.c_uint64 * 2)]


class ExecutionInfo(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("gpu_operations", c.c_uint64),
                ("gpu_command_buffers", c.c_uint64), ("gpu_dispatches", c.c_uint64), ("gpu_time_ns", c.c_uint64),
                ("native_allocations", c.c_uint64), ("cached_reuses", c.c_uint64), ("reserved", c.c_uint64 * 2)]


class ColumnInfo(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("length", c.c_int64),
                ("null_count", c.c_int64), ("offset", c.c_int64), ("copied_bytes", c.c_uint64),
                ("owned_capacity_bytes", c.c_uint64), ("normalized_empty_arrays", c.c_uint64)]


class ChunkedInfo(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("length", c.c_int64),
                ("num_chunks", c.c_int64)]


class TableInfo(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("num_rows", c.c_int64),
                ("num_columns", c.c_int64), ("num_ranges", c.c_int64)]


class SortKey(c.Structure):
    _fields_ = [("column", c.c_int64), ("order", c.c_uint32), ("reserved", c.c_uint32)]


class ArrowSchema(c.Structure):
    pass


class ArrowArray(c.Structure):
    pass


ArrowSchema._fields_ = [("format", c.c_char_p), ("name", c.c_char_p), ("metadata", c.c_void_p), ("flags", c.c_int64),
                        ("n_children", c.c_int64), ("children", c.POINTER(c.POINTER(ArrowSchema))),
                        ("dictionary", c.POINTER(ArrowSchema)), ("release", c.c_void_p), ("private_data", c.c_void_p)]
ArrowArray._fields_ = [("length", c.c_int64), ("null_count", c.c_int64), ("offset", c.c_int64),
                       ("n_buffers", c.c_int64), ("n_children", c.c_int64), ("buffers", c.POINTER(c.c_void_p)),
                       ("children", c.POINTER(c.POINTER(ArrowArray))), ("dictionary", c.POINTER(ArrowArray)),
                       ("release", c.c_void_p), ("private_data", c.c_void_p)]


class ArrowArrayStream(c.Structure):
    _fields_ = [(name, c.c_void_p) for name in
                ("get_schema", "get_next", "get_last_error", "release", "private_data")]


def release_export(value):
    """Release an Arrow C struct whose release callback is still set."""
    if value.release:
        c.CFUNCTYPE(None, c.POINTER(type(value)))(value.release)(c.byref(value))


_PACKAGE_LIB = Path(__file__).resolve().parent / "lib" / "libmetalarrow.dylib"
_CHECKOUT_LIB = Path(__file__).resolve().parents[2] / ".build" / "s1" / "libmetalarrow.dylib"


def library_path():
    """MA_LIBRARY (or the older MA_S1_LIBRARY), then the installed copy, then a checkout build."""
    for variable in ("MA_LIBRARY", "MA_S1_LIBRARY"):
        if os.environ.get(variable):
            return Path(os.environ[variable])
    for candidate in (_PACKAGE_LIB, _CHECKOUT_LIB):
        if candidate.exists():
            return candidate
    raise OSError("libmetalarrow.dylib not found; install metal-arrow, build .build/s1 or set MA_LIBRARY")


def load(path=None):
    lib = c.CDLL(str(path or library_path()))
    p, v = c.POINTER, c.c_void_p
    signatures = {
        "ma_context_create": [p(Options), p(v)],
        "ma_context_execution_info": [v, p(ExecutionInfo)],
        "ma_context_error_copy": [v, c.c_char_p, c.c_uint64],
        "ma_context_trim": [v],
        "ma_column_import": [v, p(ArrowArray), p(ArrowSchema), v, p(v)],
        "ma_column_export": [v, p(ArrowArray), p(ArrowSchema)],
        "ma_column_export_schema": [v, p(ArrowSchema)],
        "ma_column_get_info": [v, p(ColumnInfo)],
        "ma_chunked_create": [v, p(ArrowSchema), p(v), c.c_int64, p(v)],
        "ma_chunked_get_info": [v, p(ChunkedInfo)],
        "ma_chunked_get_chunk": [v, c.c_int64, p(v)],
        "ma_chunked_export_schema": [v, p(ArrowSchema)],
        "ma_table_create": [v, p(ArrowSchema), p(v), c.c_int64, c.c_int64, p(v)],
        "ma_table_get_info": [v, p(TableInfo)],
        "ma_table_get_column": [v, c.c_int64, p(v)],
        "ma_table_export_stream": [v, p(ArrowArrayStream)],
        "ma_column_take": [v, v, v, c.c_int, p(v)],
        "ma_column_filter": [v, v, v, c.c_uint32, c.c_int, p(v)],
        "ma_chunked_take": [v, v, v, c.c_int, p(v)],
        "ma_chunked_filter": [v, v, v, c.c_uint32, c.c_int, p(v)],
        "ma_chunked_combine": [v, v, c.c_int, p(v)],
        "ma_table_take": [v, v, v, c.c_int, p(v)],
        "ma_table_filter": [v, v, v, c.c_uint32, c.c_int, p(v)],
        "ma_table_combine": [v, v, c.c_int, p(v)],
        "ma_column_sort_indices": [v, v, c.c_uint32, c.c_uint32, c.c_int, p(v)],
        "ma_chunked_sort_indices": [v, v, c.c_uint32, c.c_uint32, c.c_int, p(v)],
        "ma_table_sort_indices": [v, v, p(SortKey), c.c_int64, c.c_uint32, c.c_int, p(v)],
        "ma_chunked_invert_permutation": [v, v, c.c_int, p(v)],
    }
    for name, arguments in signatures.items():
        function = getattr(lib, name)
        function.argtypes, function.restype = arguments, c.c_int
    for name in ("ma_context_release", "ma_column_release", "ma_chunked_release", "ma_table_release",
                 "ma_column_retain", "ma_chunked_retain", "ma_table_retain"):
        function = getattr(lib, name)
        function.argtypes, function.restype = [v], None
    lib.ma_status_message.argtypes, lib.ma_status_message.restype = [c.c_int], c.c_char_p
    return lib
