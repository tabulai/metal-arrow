"""Dynamic loader and typed bridge for the ABI3 ``_ma_native`` C++ extension."""

from __future__ import annotations

import ctypes as c
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import sys
import sysconfig
import threading
from types import ModuleType

from . import _ffi as f

HANDLE_CONTEXT = 1
HANDLE_BUFFER = 2
HANDLE_COLUMN = 3
HANDLE_CHUNKED = 4
HANDLE_TABLE = 5
HANDLE_WRITABLE_BUFFER = 6

HANDLE_KINDS = {
    "context": HANDLE_CONTEXT,
    "buffer": HANDLE_BUFFER,
    "column": HANDLE_COLUMN,
    "chunked": HANDLE_CHUNKED,
    "table": HANDLE_TABLE,
    "writable_buffer": HANDLE_WRITABLE_BUFFER,
}

_lock = threading.Lock()
_ext_module: ModuleType | None = None
_bridges: dict[str, "NativeBridge"] = {}
_chip_cache: str | None = None


def _after_fork_in_child() -> None:
    # Another thread may have held the lock at fork. The loaded extension and
    # its bridges stay valid in the child.
    global _lock
    _lock = threading.Lock()


os.register_at_fork(after_in_child=_after_fork_in_child)


def _candidate_dirs(hint_lib_path: Path | str | None = None) -> list[Path]:
    dirs: list[Path] = []

    def _add(p: Path) -> None:
        if p not in dirs:
            dirs.append(p)

    if hint_lib_path is not None:
        try:
            _add(Path(hint_lib_path).resolve().parent)
        except OSError:
            pass
    try:
        _add(f.library_path().resolve().parent)
    except OSError:
        pass
    pkg_dir = Path(__file__).resolve().parent
    _add(pkg_dir)
    _add(pkg_dir.parents[1] / ".build" / "s1")
    return dirs


def _find_extension_so(hint_lib_path: Path | str | None = None) -> Path | None:
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    preferred_names = ["_ma_native.abi3.so", f"_ma_native{ext_suffix}", "_ma_native.so"]
    for directory in _candidate_dirs(hint_lib_path):
        if not directory.is_dir():
            continue
        for name in preferred_names:
            candidate = directory / name
            if candidate.is_file():
                return candidate
        for candidate in sorted(directory.glob("_ma_native*.so")):
            if candidate.is_file():
                return candidate
    return None


def load_extension(hint_lib_path: Path | str | None = None) -> ModuleType | None:
    """Load and cache the ``_ma_native`` ABI3 extension module if available."""
    global _ext_module
    if _ext_module is not None:
        return _ext_module
    with _lock:
        if _ext_module is not None:
            return _ext_module
        so_path = _find_extension_so(hint_lib_path)
        if so_path is None:
            return None
        try:
            loader = importlib.machinery.ExtensionFileLoader("_ma_native", str(so_path))
            spec = importlib.util.spec_from_file_location("_ma_native", str(so_path), loader=loader)
            if spec is None or spec.loader is None:
                return None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _ext_module = module
            return _ext_module
        except (ImportError, OSError):
            return None


def available() -> bool:
    """Return True when the compiled ``_ma_native`` extension is loadable."""
    return load_extension() is not None


def _ctypes_cpu_brand_string() -> str:
    if sys.platform != "darwin":
        return ""
    try:
        libc = c.CDLL("/usr/lib/libSystem.B.dylib")
        sysctlbyname = libc.sysctlbyname
        sysctlbyname.argtypes = [c.c_char_p, c.c_void_p, c.POINTER(c.c_size_t), c.c_void_p, c.c_size_t]
        sysctlbyname.restype = c.c_int
        buf = c.create_string_buffer(256)
        size = c.c_size_t(len(buf) - 1)
        if sysctlbyname(b"machdep.cpu.brand_string", buf, c.byref(size), None, 0) != 0:
            return ""
        return buf.value.decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def cpu_brand_string() -> str:
    """Return the Apple Silicon CPU brand string via C ``sysctlbyname`` (zero subprocesses)."""
    global _chip_cache
    ext = load_extension()
    if ext is not None:
        chip = ext.cpu_brand_string()
        _chip_cache = chip
        return chip
    if _chip_cache is not None:
        return _chip_cache
    _chip_cache = _ctypes_cpu_brand_string()
    return _chip_cache


def _resolve_kind(kind: int | str) -> int:
    if isinstance(kind, int):
        return kind
    try:
        return HANDLE_KINDS[kind]
    except KeyError as exc:
        raise ValueError(f"unknown native handle kind {kind!r}") from exc


class NativeBridge:
    """Bound ``_ma_native`` library wrapper releasing the GIL across native calls."""

    __slots__ = ("raw", "lib_id", "path")

    def __init__(self, raw: ModuleType, lib_id: int, path: Path):
        self.raw = raw
        self.lib_id = lib_id
        self.path = path

    # -- Handle lifecycle & metadata ---------------------------------------
    def retain_handle(self, kind: int | str, handle: int | None) -> None:
        if handle:
            self.raw.retain_handle(self.lib_id, _resolve_kind(kind), handle)

    def release_handle(self, kind: int | str, handle: int | None) -> None:
        if handle:
            self.raw.release_handle(self.lib_id, _resolve_kind(kind), handle)

    def context_memory_info(self, ctx_h: int):
        return self.raw.context_memory_info(self.lib_id, ctx_h)

    def context_execution_info(self, ctx_h: int):
        return self.raw.context_execution_info(self.lib_id, ctx_h)

    def context_cache_limit(self, ctx_h: int):
        return self.raw.context_cache_limit(self.lib_id, ctx_h)

    def context_set_cache_limit(self, ctx_h: int, nbytes: int):
        return self.raw.context_set_cache_limit(self.lib_id, ctx_h, nbytes)

    def context_trim(self, ctx_h: int):
        return self.raw.context_trim(self.lib_id, ctx_h)

    def column_info(self, col_h: int):
        return self.raw.column_info(self.lib_id, col_h)

    def chunked_info(self, ch_h: int):
        return self.raw.chunked_info(self.lib_id, ch_h)

    def table_info(self, tbl_h: int):
        return self.raw.table_info(self.lib_id, tbl_h)

    def table_get_column(self, tbl_h: int, idx: int):
        return self.raw.table_get_column(self.lib_id, tbl_h, idx)

    def chunked_get_chunk(self, ch_h: int, idx: int):
        return self.raw.chunked_get_chunk(self.lib_id, ch_h, idx)

    def chunked_chunk_offset(self, ch_h: int, idx: int):
        return self.raw.chunked_chunk_offset(self.lib_id, ch_h, idx)

    def table_get_range(self, tbl_h: int, idx: int, num_cols: int = -1):
        return self.raw.table_get_range(self.lib_id, tbl_h, idx, num_cols)

    def chunked_create(self, ctx_h: int, schema_cap_or_addr, col_handles):
        return self.raw.chunked_create(self.lib_id, ctx_h, schema_cap_or_addr, col_handles)

    def table_create(self, ctx_h: int, schema_cap_or_addr, chunked_handles, num_rows: int = -1):
        return self.raw.table_create(self.lib_id, ctx_h, schema_cap_or_addr, chunked_handles, num_rows)

    # -- Arrow C Data / Stream / Device capsules ---------------------------
    def import_column_capsules(self, ctx_h: int, schema_cap, array_cap, copy_policy: int = 0):
        return self.raw.import_column_capsules(self.lib_id, ctx_h, schema_cap, array_cap, copy_policy)

    def import_column_capsules_with_copied(self, ctx_h: int, schema_cap, array_cap, copy_policy: int = 0):
        return self.raw.import_column_capsules_with_copied(self.lib_id, ctx_h, schema_cap, array_cap, copy_policy)

    def import_chunked_stream_capsule(self, ctx_h: int, stream_cap, copy_policy: int = 0):
        return self.raw.import_chunked_stream_capsule(self.lib_id, ctx_h, stream_cap, copy_policy)

    def import_chunked_stream_with_copied(self, ctx_h: int, stream_cap, copy_policy: int = 0):
        return self.raw.import_chunked_stream_with_copied(self.lib_id, ctx_h, stream_cap, copy_policy)

    def import_table_stream_capsule(self, ctx_h: int, stream_cap, copy_policy: int = 0):
        return self.raw.import_table_stream_capsule(self.lib_id, ctx_h, stream_cap, copy_policy)

    def export_column_schema_capsule(self, col_h: int):
        return self.raw.export_column_schema_capsule(self.lib_id, col_h)

    def export_column_array_capsules(self, col_h: int):
        return self.raw.export_column_array_capsules(self.lib_id, col_h)

    def export_column_device_capsules(self, col_h: int, device_type: int = 1, device_id: int = -1):
        return self.raw.export_column_device_capsules(self.lib_id, col_h, device_type, device_id)

    def export_chunked_schema_capsule(self, ch_h: int):
        return self.raw.export_chunked_schema_capsule(self.lib_id, ch_h)

    def export_chunked_stream_capsule(self, ch_h: int):
        return self.raw.export_chunked_stream_capsule(self.lib_id, ch_h)

    def export_table_schema_capsule(self, tbl_h: int):
        return self.raw.export_table_schema_capsule(self.lib_id, tbl_h)

    def export_table_stream_capsule(self, tbl_h: int):
        return self.raw.export_table_stream_capsule(self.lib_id, tbl_h)

    # -- DLPack & Buffer inspection ----------------------------------------
    def export_column_dlpack(self, ctx_h: int, col_h: int, dtype_code: int, dtype_bits: int,
                             length: int, target_device_type: int, versioned: int, copy_flag: int,
                             ctx_is_metal: int = -1):
        return self.raw.export_column_dlpack(
            self.lib_id, ctx_h, col_h, dtype_code, dtype_bits,
            length, target_device_type, versioned, copy_flag, ctx_is_metal,
        )

    def column_buffer_info(self, col_h: int):
        return self.raw.column_buffer_info(self.lib_id, col_h)

    def buffer_zeros(self, ctx_h: int, nbytes: int):
        return self.raw.buffer_zeros(self.lib_id, ctx_h, nbytes)

    def buffer_copy_from_host(self, ctx_h: int, src_addr: int, nbytes: int):
        return self.raw.buffer_copy_from_host(self.lib_id, ctx_h, src_addr, nbytes)

    def buffer_data(self, buf_h: int):
        return self.raw.buffer_data(self.lib_id, buf_h)

    def buffer_copy_to_host(self, buf_h: int, dst_addr: int, nbytes: int):
        return self.raw.buffer_copy_to_host(self.lib_id, buf_h, dst_addr, nbytes)

    def writable_buffer_data(self, wb_h: int):
        return self.raw.writable_buffer_data(self.lib_id, wb_h)

    # -- Columnar & Table operations ---------------------------------------
    def chunked_combine(self, ctx_h: int, ch_h: int, execution: int):
        return self.raw.chunked_combine(self.lib_id, ctx_h, ch_h, execution)

    def table_combine(self, ctx_h: int, tbl_h: int, execution: int):
        return self.raw.table_combine(self.lib_id, ctx_h, tbl_h, execution)

    def column_take(self, ctx_h: int, val_h: int, idx_h: int, execution: int):
        return self.raw.column_take(self.lib_id, ctx_h, val_h, idx_h, execution)

    def column_filter(self, ctx_h: int, val_h: int, sel_h: int, null_selection: int, execution: int):
        return self.raw.column_filter(self.lib_id, ctx_h, val_h, sel_h, null_selection, execution)

    def column_sort_indices(self, ctx_h: int, col_h: int, order: int, null_placement: int, execution: int):
        return self.raw.column_sort_indices(self.lib_id, ctx_h, col_h, order, null_placement, execution)

    def column_invert_permutation(self, ctx_h: int, col_h: int, execution: int):
        return self.raw.column_invert_permutation(self.lib_id, ctx_h, col_h, execution)

    def chunked_invert_permutation(self, ctx_h: int, ch_h: int, execution: int):
        return self.raw.chunked_invert_permutation(self.lib_id, ctx_h, ch_h, execution)

    def chunked_take(self, ctx_h: int, val_h: int, idx_h: int, execution: int):
        return self.raw.chunked_take(self.lib_id, ctx_h, val_h, idx_h, execution)

    def chunked_filter(self, ctx_h: int, val_h: int, sel_h: int, null_selection: int, execution: int):
        return self.raw.chunked_filter(self.lib_id, ctx_h, val_h, sel_h, null_selection, execution)

    def chunked_filter_count(self, ctx_h: int, sel_h: int, execution: int):
        return self.raw.chunked_filter_count(self.lib_id, ctx_h, sel_h, execution)

    def chunked_count_where(self, ctx_h: int, key_h: int, *args):
        return self.raw.chunked_count_where(self.lib_id, ctx_h, key_h, *args)

    def chunked_sort_indices(self, ctx_h: int, ch_h: int, order: int, null_placement: int, execution: int):
        return self.raw.chunked_sort_indices(self.lib_id, ctx_h, ch_h, order, null_placement, execution)

    def table_take(self, ctx_h: int, tbl_h: int, idx_h: int, execution: int):
        return self.raw.table_take(self.lib_id, ctx_h, tbl_h, idx_h, execution)

    def table_filter(self, ctx_h: int, tbl_h: int, sel_h: int, null_selection: int, execution: int):
        return self.raw.table_filter(self.lib_id, ctx_h, tbl_h, sel_h, null_selection, execution)

    def table_filter_where(self, ctx_h: int, tbl_h: int, col_idx: int, *args):
        return self.raw.table_filter_where(self.lib_id, ctx_h, tbl_h, col_idx, *args)

    def table_sort_indices(self, ctx_h: int, tbl_h: int, *args):
        return self.raw.table_sort_indices(self.lib_id, ctx_h, tbl_h, *args)

    def table_project(self, ctx_h: int, tbl_h: int, *args):
        return self.raw.table_project(self.lib_id, ctx_h, tbl_h, *args)

    def table_filter_expr(self, ctx_h: int, tbl_h: int, *args):
        return self.raw.table_filter_expr(self.lib_id, ctx_h, tbl_h, *args)

    def table_count_expr(self, ctx_h: int, tbl_h: int, *args):
        return self.raw.table_count_expr(self.lib_id, ctx_h, tbl_h, *args)

    def table_top_k(self, ctx_h: int, tbl_h: int, *args):
        return self.raw.table_top_k(self.lib_id, ctx_h, tbl_h, *args)

    def table_group_aggregate(self, ctx_h: int, tbl_h: int, *args):
        return self.raw.table_group_aggregate(self.lib_id, ctx_h, tbl_h, *args)

    def table_join(self, ctx_h: int, left_h: int, right_h: int, *args):
        return self.raw.table_join(self.lib_id, ctx_h, left_h, right_h, *args)

    def table_join_indexers(self, ctx_h: int, left_h: int, right_h: int, *args):
        return self.raw.table_join_indexers(self.lib_id, ctx_h, left_h, right_h, *args)

    def table_join_writable(self, ctx_h: int, left_h: int, right_h: int,
                            left_keys, right_keys, left_suffix, right_suffix,
                            opts, execution: int, num_leases: int, want_schema: int = 0):
        return self.raw.table_join_writable(
            self.lib_id, ctx_h, left_h, right_h,
            left_keys, right_keys, left_suffix, right_suffix,
            opts, execution, num_leases, want_schema,
        )

    # -- Factorize & Dictionary operations ---------------------------------
    def column_factorize(self, ctx_h: int, col_h: int, opts, execution: int):
        return self.raw.column_factorize(self.lib_id, ctx_h, col_h, opts, execution)

    def chunked_factorize(self, ctx_h: int, ch_h: int, opts, execution: int):
        return self.raw.chunked_factorize(self.lib_id, ctx_h, ch_h, opts, execution)

    def table_factorize(self, ctx_h: int, tbl_h: int, cols, opts, execution: int):
        return self.raw.table_factorize(self.lib_id, ctx_h, tbl_h, cols, opts, execution)

    def column_dictionary_encode(self, ctx_h: int, col_h: int, opts, execution: int):
        return self.raw.column_dictionary_encode(self.lib_id, ctx_h, col_h, opts, execution)

    def chunked_dictionary_encode(self, ctx_h: int, ch_h: int, opts, execution: int):
        return self.raw.chunked_dictionary_encode(self.lib_id, ctx_h, ch_h, opts, execution)

    def table_dictionary_encode(self, ctx_h: int, tbl_h: int, cols, opts, execution: int):
        return self.raw.table_dictionary_encode(self.lib_id, ctx_h, tbl_h, cols, opts, execution)

    def column_dictionary_decode(self, ctx_h: int, col_h: int, execution: int):
        return self.raw.column_dictionary_decode(self.lib_id, ctx_h, col_h, execution)

    def chunked_dictionary_decode(self, ctx_h: int, ch_h: int, execution: int):
        return self.raw.chunked_dictionary_decode(self.lib_id, ctx_h, ch_h, execution)

    def table_dictionary_decode(self, ctx_h: int, tbl_h: int, cols, execution: int):
        return self.raw.table_dictionary_decode(self.lib_id, ctx_h, tbl_h, cols, execution)

    # -- Raw runtime primitives (ma_cpu_*) ---------------------------------
    def cpu_take(self, ctx_h: int, values_view, indices_view, execution: int):
        return self.raw.cpu_take(self.lib_id, ctx_h, values_view, indices_view, execution)

    def cpu_exclusive_scan_u64(self, ctx_h: int, values_buf_h: int, byte_offset: int,
                               length: int, include_total: int, execution: int):
        return self.raw.cpu_exclusive_scan_u64(
            self.lib_id, ctx_h, values_buf_h, byte_offset, length, include_total, execution,
        )

    def cpu_sort_pairs(self, ctx_h: int, keys_view, values_view, key_bits: int, execution: int):
        return self.raw.cpu_sort_pairs(self.lib_id, ctx_h, keys_view, values_view, key_bits, execution)

    def cpu_invert_permutation(self, ctx_h: int, perm_view, execution: int):
        return self.raw.cpu_invert_permutation(self.lib_id, ctx_h, perm_view, execution)

    def cpu_histogram(self, ctx_h: int, keys_view, bins: int, count_width: int, execution: int):
        return self.raw.cpu_histogram(self.lib_id, ctx_h, keys_view, bins, count_width, execution)

    def cpu_sort_positions(self, ctx_h: int, keys_view, key_bits: int, order: int,
                           position_width: int, execution: int):
        return self.raw.cpu_sort_positions(
            self.lib_id, ctx_h, keys_view, key_bits, order, position_width, execution,
        )

    def cpu_gather(self, ctx_h: int, values_view, indices_view, execution: int):
        return self.raw.cpu_gather(self.lib_id, ctx_h, values_view, indices_view, execution)

    def cpu_symmetrize_coo(self, ctx_h: int, rows_view, cols_view, values_view,
                           vertices: int, max_entries: int, id_width: int, execution: int):
        return self.raw.cpu_symmetrize_coo(
            self.lib_id, ctx_h, rows_view, cols_view, values_view,
            vertices, max_entries, id_width, execution,
        )

    def cpu_coo_to_csr(self, ctx_h: int, rows_view, cols_view, values_view, opts, execution: int):
        return self.raw.cpu_coo_to_csr(
            self.lib_id, ctx_h, rows_view, cols_view, values_view, opts, execution,
        )

    def cpu_segment_boundaries(self, ctx_h: int, keys_view, execution: int):
        return self.raw.cpu_segment_boundaries(self.lib_id, ctx_h, keys_view, execution)

    def cpu_segment_reduce(self, ctx_h: int, offsets_view, values_view, opts, execution: int):
        return self.raw.cpu_segment_reduce(
            self.lib_id, ctx_h, offsets_view, values_view, opts, execution,
        )


def bind(lib_path: Path | str) -> NativeBridge | None:
    """Bind ``libmetalarrow.dylib`` at ``lib_path`` via ``_ma_native``, or return None."""
    try:
        resolved = Path(lib_path).resolve()
    except OSError:
        return None
    key = str(resolved)
    with _lock:
        cached = _bridges.get(key)
        if cached is not None:
            return cached
    ext = load_extension(resolved)
    if ext is None:
        return None
    try:
        lib_id = ext.bind_library(key)
    except OSError:
        return None
    with _lock:
        cached = _bridges.get(key)
        if cached is None:
            cached = NativeBridge(ext, lib_id, resolved)
            _bridges[key] = cached
        return cached
