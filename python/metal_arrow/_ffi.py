"""ctypes declarations for the libmetalarrow C ABI (``include/ma.h``,
``include/ma_runtime.h``, ``include/ma_arrow.h``).

These are the package's struct layouts and function signatures, used by the
explicit API, ``metal_arrow.primitives`` and the pandas drop-in. Every exported
``ma_`` function is bound by ``load()``; tests/s1/test_abi_coverage.py checks
that, every argument type against the header prototypes and every struct
layout. Some tests and benchmarks keep private copies (docs/s1/abi-conventions.md).
"""
import ctypes as c
import os
from pathlib import Path

CPU, GPU, AUTO = 1, 2, 3                      # ma_execution
CPU_STORAGE, METAL_STORAGE = 1, 2             # ma_storage_kind
DROP, EMIT_NULL = 0, 1                        # ma_null_selection
ASCENDING, DESCENDING = 0, 1                  # ma_sort_order
AT_END, AT_START = 0, 1                       # ma_null_placement
OK, EINVAL, ENOTSUP, EOVERFLOW, EOOM, ETIMEOUT, EBACKEND, ESTATE = range(8)  # ma_status
BUFFER_ABI_VERSION = RUNTIME_ABI_VERSION = ARROW_ABI_VERSION = 1
POISON_UNWRITTEN = 1                          # MA_CONTEXT_POISON_UNWRITTEN
BUFFER_HOST_READABLE, BUFFER_IMMUTABLE, BUFFER_PRODUCER_COMPLETE = 1, 2, 4  # ma_buffer_view.flags
COPY_AUTO, COPY_NEVER, COPY_ALWAYS = 0, 1, 2  # ma_copy_policy
SEGMENT_SUM, SEGMENT_MIN, SEGMENT_MAX = 0, 1, 2  # ma_segment_op
COMPARE_EQ, COMPARE_NE, COMPARE_LT, COMPARE_LE, COMPARE_GT, COMPARE_GE = range(6)  # ma_compare_op
OVERFLOW_CHECKED, OVERFLOW_WRAP = 0, 1        # ma_overflow_mode
HOST_SIGNED, HOST_UNSIGNED, HOST_FLOAT = 0, 1, 2  # ma_host_class
RANK_AVERAGE, RANK_MIN, RANK_MAX, RANK_DENSE, RANK_ORDINAL = range(5)  # ma_rank_method
NULL_KEYS_MATCH, NULL_KEYS_NEVER = 0, 1       # ma_null_keys
VALUE_INT32, VALUE_INT64, VALUE_UINT32, VALUE_UINT64, VALUE_FLOAT32, VALUE_FLOAT64 = 1, 2, 3, 4, 5, 6  # ma_value_type
FACTORIZE_FIRST, FACTORIZE_SORTED = 0, 1      # ma_factorize_order
NULLS_MASK, NULLS_SENTINEL, NULLS_ENCODE = 0, 1, 2  # ma_factorize_nulls
EQUIVALENCE_BITWISE, EQUIVALENCE_NUMERIC = 0, 1  # ma_float_equivalence

# ma_expr_op
(
    EXPR_COLUMN,
    EXPR_SCALAR_INT64,
    EXPR_SCALAR_FLOAT64,
    EXPR_NEG,
    EXPR_NOT,
    EXPR_IS_NULL,
    EXPR_CAST_INT64,
    EXPR_CAST_FLOAT64,
    EXPR_ADD,
    EXPR_SUB,
    EXPR_MUL,
    EXPR_DIV,
    EXPR_EQ,
    EXPR_NE,
    EXPR_LT,
    EXPR_LE,
    EXPR_GT,
    EXPR_GE,
    EXPR_AND,
    EXPR_OR,
    EXPR_SCALAR_BOOL,
    EXPR_IS_VALID,
    EXPR_CAST_BOOL,
    EXPR_CAST_INT32,
    EXPR_CAST_FLOAT32,
    EXPR_IF_ELSE,
    EXPR_COALESCE,
) = range(27)

# Shared group/top-k flags
GROUP_DROP_NULL_KEYS = 1                      # MA_GROUP_DROP_NULL_KEYS
TOP_K_DROP_NULL_ORDER = 2                     # MA_TOP_K_DROP_NULL_ORDER
GROUP_RELAXED_FP = 1 << 2                     # MA_GROUP_RELAXED_FP (abi_version == 2)
GROUP_UNORDERED_FP = 1 << 3                   # MA_GROUP_UNORDERED_FP (abi_version == 2)
GROUP_AGGREGATE_ABI_VERSION_2 = 2


def group_aggregate_fp_options(fp_mode="exact"):
    """Return (abi_version, extra_flags) for ma_group_aggregate_options."""
    if fp_mode == "exact":
        return ARROW_ABI_VERSION, 0
    if fp_mode == "relaxed":
        return GROUP_AGGREGATE_ABI_VERSION_2, GROUP_RELAXED_FP
    if fp_mode == "unordered":
        return GROUP_AGGREGATE_ABI_VERSION_2, GROUP_RELAXED_FP | GROUP_UNORDERED_FP
    raise ValueError("fp_mode must be 'exact', 'relaxed' or 'unordered'")

# ma_agg_op
(
    AGG_COUNT_ALL,
    AGG_COUNT_VALID,
    AGG_SUM,
    AGG_MIN,
    AGG_MAX,
    AGG_MEAN,
    AGG_VAR_SAMP,
    AGG_STD_SAMP,
    AGG_MEDIAN,
    AGG_COV_SAMP,
    AGG_CORR,
    AGG_REGR_R2,
    AGG_FIRST,
    AGG_LAST,
) = range(14)

# ma_join_kind, ma_join_uniqueness and ma_join_flags
JOIN_INNER, JOIN_LEFT, JOIN_SEMI, JOIN_ANTI = range(4)
JOIN_BUILD_ANY, JOIN_BUILD_UNIQUE = 0, 1
JOIN_WRITABLE_RIGHT_INDEXER = 1


class Options(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("storage_kind", c.c_uint32),
                ("flags", c.c_uint32), ("memory_limit_bytes", c.c_uint64), ("external", c.c_uint64),
                ("reserved", c.c_uint64 * 2)]


class ExecutionInfo(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("gpu_operations", c.c_uint64),
                ("gpu_command_buffers", c.c_uint64), ("gpu_dispatches", c.c_uint64), ("gpu_time_ns", c.c_uint64),
                ("native_allocations", c.c_uint64), ("cached_reuses", c.c_uint64), ("host_wait_ns", c.c_uint64),
                ("host_fill_bytes", c.c_uint64)]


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


class PredicateOptions(c.Structure):  # ma_predicate_options, ma_arrow.h
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("op", c.c_uint32),
                ("flags", c.c_uint32), ("scalar_bits", c.c_uint64), ("reserved", c.c_uint64 * 2)]


class HostView(c.Structure):  # ma_host_view, ma_arrow.h
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("values", c.c_void_p),
                ("validity", c.c_void_p), ("validity_bit_offset", c.c_uint64), ("length", c.c_uint64),
                ("byte_width", c.c_uint32), ("value_class", c.c_uint32), ("reserved", c.c_uint64)]


class HostScanOptions(c.Structure):  # ma_host_scan_options, ma_arrow.h
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("overflow", c.c_uint32),
                ("flags", c.c_uint32), ("reserved", c.c_uint64 * 2)]


class HostRankOptions(c.Structure):  # ma_host_rank_options, ma_arrow.h
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("method", c.c_uint32),
                ("flags", c.c_uint32), ("reserved", c.c_uint64 * 2)]


class ExprNode(c.Structure):  # ma_expr_node, ma_arrow.h
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("op", c.c_uint32),
                ("flags", c.c_uint32), ("lhs", c.c_int64), ("rhs", c.c_int64),
                ("scalar_bits", c.c_uint64), ("reserved", c.c_uint64 * 2)]


class ProjectOptions(c.Structure):  # ma_project_options, ma_arrow.h
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("overflow_mode", c.c_uint32),
                ("flags", c.c_uint32), ("reserved", c.c_uint64 * 2)]


class TopKOptions(c.Structure):  # ma_top_k_options, ma_arrow.h
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("group_order", c.c_uint32),
                ("null_placement", c.c_uint32), ("float_equivalence", c.c_uint32), ("flags", c.c_uint32),
                ("k", c.c_int64), ("max_cardinality", c.c_uint64), ("reserved", c.c_uint64 * 2)]


class AggSpec(c.Structure):  # ma_agg_spec, ma_arrow.h
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("op", c.c_uint32),
                ("flags", c.c_uint32), ("column", c.c_int64), ("aux_column", c.c_int64),
                ("reserved", c.c_uint64 * 2)]


class GroupAggregateOptions(c.Structure):  # ma_group_aggregate_options, ma_arrow.h
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("order", c.c_uint32),
                ("overflow_mode", c.c_uint32), ("float_equivalence", c.c_uint32), ("flags", c.c_uint32),
                ("max_cardinality", c.c_uint64), ("reserved", c.c_uint64 * 2)]


class JoinOptions(c.Structure):  # ma_join_options, ma_arrow.h
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("kind", c.c_uint32),
                ("null_keys", c.c_uint32), ("uniqueness", c.c_uint32), ("flags", c.c_uint32),
                ("max_output_rows", c.c_uint64), ("reserved", c.c_uint64 * 2)]


class JoinIndexersResult(c.Structure):  # ma_join_indexers_result, ma_arrow.h; handles are ma_column*
    _fields_ = [("left_indices", c.c_void_p), ("right_indices", c.c_void_p), ("num_rows", c.c_int64)]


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


class BufferView(c.Structure):  # ma_buffer_view, ma.h; retain/release are ma_owner_callback(owner)
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("kind", c.c_uint32), ("flags", c.c_uint32),
                ("allocation_id", c.c_uint64), ("device_id", c.c_uint64), ("host_base", c.c_void_p),
                ("metal_buffer", c.c_void_p), ("byte_offset", c.c_uint64), ("byte_length", c.c_uint64),
                ("capacity", c.c_uint64), ("owner", c.c_void_p), ("retain", c.c_void_p), ("release", c.c_void_p),
                ("completion_event", c.c_void_p), ("completion_value", c.c_uint64), ("reserved", c.c_uint64 * 2)]


class MemoryInfo(c.Structure):  # ma_memory_info, ma_runtime.h
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("limit_bytes", c.c_uint64),
                ("owned_bytes", c.c_uint64), ("borrowed_bytes", c.c_uint64), ("reserved_bytes", c.c_uint64),
                ("cached_bytes", c.c_uint64), ("scratch_bytes", c.c_uint64), ("external_bytes", c.c_uint64),
                ("total_bytes", c.c_uint64), ("peak_bytes", c.c_uint64), ("allocation_count", c.c_uint64),
                ("external_accounting_complete", c.c_uint32), ("reserved", c.c_uint32)]


class ImportResult(c.Structure):  # ma_import_result, ma_runtime.h (ma_buffer_import)
    _fields_ = [("buffer", c.c_void_p), ("copied_bytes", c.c_uint64), ("borrowed_bytes", c.c_uint64)]


class FixedWidthView(c.Structure):  # ma_fixed_width_view, ma_runtime.h
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("values", c.c_void_p),
                ("validity", c.c_void_p), ("values_offset", c.c_uint64), ("validity_bit_offset", c.c_uint64),
                ("length", c.c_uint64), ("byte_width", c.c_uint32), ("reserved", c.c_uint32)]


class FixedWidthResult(c.Structure):  # ma_fixed_width_result, ma_runtime.h
    _fields_ = [("values", c.c_void_p), ("validity", c.c_void_p), ("length", c.c_uint64), ("null_count", c.c_uint64)]


class SortPairsResult(c.Structure):  # ma_sort_pairs_result, ma_runtime.h
    _fields_ = [("keys", c.c_void_p), ("values", c.c_void_p), ("length", c.c_uint64)]


class CooResult(c.Structure):  # ma_coo_result, ma_runtime.h
    _fields_ = [("rows", c.c_void_p), ("columns", c.c_void_p), ("values", c.c_void_p), ("ids", c.c_void_p),
                ("entries", c.c_uint64)]


class CooToCsrOptions(c.Structure):  # ma_coo_to_csr_options, ma_runtime.h
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("num_rows", c.c_uint64),
                ("num_columns", c.c_uint64), ("offset_width", c.c_uint32), ("position_width", c.c_uint32),
                ("flags", c.c_uint32), ("reserved0", c.c_uint32), ("reserved", c.c_uint64 * 2)]


class CsrResult(c.Structure):  # ma_csr_result, ma_runtime.h
    _fields_ = [("offsets", c.c_void_p), ("columns", c.c_void_p), ("values", c.c_void_p), ("positions", c.c_void_p),
                ("entries", c.c_uint64)]


class SegmentReduceOptions(c.Structure):  # ma_segment_reduce_options, ma_runtime.h
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("op", c.c_uint32),
                ("value_type", c.c_uint32), ("min_count", c.c_uint64), ("flags", c.c_uint32),
                ("reserved0", c.c_uint32), ("reserved", c.c_uint64 * 2)]


class ArrowImportOptions(c.Structure):  # ma_arrow_import_options, ma_arrow.h
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("copy_policy", c.c_uint32),
                ("flags", c.c_uint32), ("max_chunks", c.c_uint64), ("max_rows", c.c_int64),
                ("reserved", c.c_uint64 * 2)]


class FactorizeOptions(c.Structure):  # ma_factorize_options, ma_arrow.h
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("order", c.c_uint32),
                ("null_policy", c.c_uint32), ("float_equivalence", c.c_uint32), ("flags", c.c_uint32),
                ("reserved", c.c_uint64 * 2)]


class FactorizeResult(c.Structure):  # ma_factorize_result, ma_arrow.h; handles are ma_column*
    _fields_ = [("codes", c.c_void_p), ("uniques", c.c_void_p), ("representatives", c.c_void_p),
                ("num_uniques", c.c_int64)]


class TableFactorizeResult(c.Structure):  # ma_table_factorize_result, ma_arrow.h; uniques is an ma_table*
    _fields_ = [("codes", c.c_void_p), ("uniques", c.c_void_p), ("representatives", c.c_void_p),
                ("num_uniques", c.c_int64)]


# Sizes of the C layouts (LP64: 8-byte pointers, natural alignment), so a field
# added, dropped or retyped here without the header changing fails at import.
for _struct, _size in ((Options, 48), (ExecutionInfo, 72), (ColumnInfo, 56), (ChunkedInfo, 24), (TableInfo, 32),
                       (SortKey, 16), (PredicateOptions, 40), (ExprNode, 56), (ProjectOptions, 32),
                       (TopKOptions, 56), (AggSpec, 48), (GroupAggregateOptions, 48),
                       (JoinOptions, 48), (JoinIndexersResult, 24),
                       (ArrowSchema, 72), (ArrowArray, 80), (ArrowArrayStream, 40),
                       (BufferView, 128), (MemoryInfo, 96), (ImportResult, 24), (FixedWidthView, 56),
                       (FixedWidthResult, 32), (SortPairsResult, 24), (CooResult, 40), (CooToCsrOptions, 56),
                       (CsrResult, 40), (SegmentReduceOptions, 48), (ArrowImportOptions, 48),
                       (FactorizeOptions, 40), (FactorizeResult, 32), (TableFactorizeResult, 32)):
    assert c.sizeof(_struct) == _size, f"{_struct.__name__} is {c.sizeof(_struct)} bytes, the C layout {_size}"
del _struct, _size


def release_export(value):
    """Release an Arrow C struct whose release callback is still set."""
    if value.release:
        c.CFUNCTYPE(None, c.POINTER(type(value)))(value.release)(c.byref(value))


def release_view(view):
    """Release the owner reference an ma_buffer_export descriptor carries, then
    clear its callback so the same struct cannot release twice."""
    if view.release:
        c.CFUNCTYPE(None, c.c_void_p)(view.release)(view.owner)
        view.release = None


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
        "ma_column_import": [v, p(ArrowArray), p(ArrowSchema), p(ArrowImportOptions), p(v)],
        "ma_column_import_integer_nocopy": [v, p(ArrowArray), p(ArrowSchema),
                                            v, c.c_uint64, v, c.c_uint64, p(v)],
        "ma_column_import_fixed_nocopy": [v, p(ArrowArray), p(ArrowSchema),
                                          v, c.c_uint64, v, c.c_uint64, p(v)],
        "ma_column_import_fixed_nocopy_for_execution": [v, p(ArrowArray), p(ArrowSchema),
                                                        v, c.c_uint64, v, c.c_uint64, c.c_int, p(v)],
        "ma_column_export": [v, p(ArrowArray), p(ArrowSchema)],
        "ma_column_export_schema": [v, p(ArrowSchema)],
        "ma_column_get_info": [v, p(ColumnInfo)],
        "ma_column_get_values_buffer": [v, p(v)],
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
        "ma_chunked_filter_count": [v, v, c.c_int, p(c.c_uint64)],
        "ma_chunked_combine": [v, v, c.c_int, p(v)],
        "ma_table_take": [v, v, v, c.c_int, p(v)],
        "ma_table_filter": [v, v, v, c.c_uint32, c.c_int, p(v)],
        "ma_table_filter_where": [v, v, c.c_int64, p(PredicateOptions), c.c_int, p(v)],
        "ma_chunked_count_where": [v, v, p(PredicateOptions), c.c_int, p(c.c_uint64)],
        "ma_table_combine": [v, v, c.c_int, p(v)],
        "ma_writable_buffer_data": [v, p(v), p(c.c_uint64)],
        "ma_column_sort_indices": [v, v, c.c_uint32, c.c_uint32, c.c_int, p(v)],
        "ma_chunked_sort_indices": [v, v, c.c_uint32, c.c_uint32, c.c_int, p(v)],
        "ma_table_sort_indices": [v, v, p(SortKey), c.c_int64, c.c_uint32, c.c_int, p(v)],
        "ma_chunked_invert_permutation": [v, v, c.c_int, p(v)],
        # ma.h: buffer descriptors and checked arithmetic.
        "ma_buffer_validate": [p(BufferView), c.c_uint64],
        "ma_checked_add": [c.c_uint64, c.c_uint64, p(c.c_uint64)],
        "ma_checked_mul": [c.c_uint64, c.c_uint64, p(c.c_uint64)],
        # ma_runtime.h: context memory and cache, owned buffers.
        "ma_context_memory_info": [v, p(MemoryInfo)],
        "ma_context_cache_limit": [v, p(c.c_uint64)],
        "ma_context_set_cache_limit": [v, c.c_uint64],
        "ma_buffer_zeros": [v, c.c_uint64, p(v)],
        "ma_buffer_copy_from_host": [v, v, c.c_uint64, p(v)],
        "ma_buffer_data": [v, p(v), p(c.c_uint64)],
        "ma_buffer_slice": [v, c.c_uint64, c.c_uint64, p(v)],
        "ma_buffer_import": [v, p(BufferView), c.c_int, p(ImportResult)],
        "ma_buffer_export": [v, p(BufferView)],
        # ma_runtime.h: raw primitives (wrapped by metal_arrow.primitives).
        "ma_cpu_take": [v, p(FixedWidthView), p(FixedWidthView), c.c_int, p(FixedWidthResult)],
        "ma_cpu_exclusive_scan_u64": [v, v, c.c_uint64, c.c_uint64, c.c_uint32, c.c_int, p(v)],
        "ma_cpu_sort_pairs": [v, p(FixedWidthView), p(FixedWidthView), c.c_uint32, c.c_int, p(SortPairsResult)],
        "ma_cpu_invert_permutation": [v, p(FixedWidthView), c.c_int, p(v)],
        "ma_cpu_histogram": [v, p(FixedWidthView), c.c_uint64, c.c_uint32, c.c_int, p(v)],
        "ma_cpu_sort_positions": [v, p(FixedWidthView), c.c_uint32, c.c_uint32, c.c_uint32, c.c_int, p(v)],
        "ma_cpu_gather": [v, p(FixedWidthView), p(FixedWidthView), c.c_int, p(v)],
        "ma_cpu_symmetrize_coo": [v, p(FixedWidthView), p(FixedWidthView), p(FixedWidthView), c.c_uint64, c.c_uint64,
                                  c.c_uint32, c.c_int, p(CooResult)],
        "ma_cpu_coo_to_csr": [v, p(FixedWidthView), p(FixedWidthView), p(FixedWidthView), p(CooToCsrOptions), c.c_int,
                              p(CsrResult)],
        "ma_cpu_segment_boundaries": [v, p(FixedWidthView), c.c_int, p(v)],
        "ma_cpu_segment_reduce": [v, p(FixedWidthView), p(FixedWidthView), p(SegmentReduceOptions), c.c_int,
                                  p(FixedWidthResult)],
        # ma_arrow.h: streams, ranges, schema and permutation.
        "ma_chunked_chunk_offset": [v, c.c_int64, p(c.c_int64)],
        "ma_chunked_export_stream": [v, p(ArrowArrayStream)],
        "ma_chunked_import_stream": [v, p(ArrowArrayStream), p(ArrowImportOptions), p(v)],
        "ma_table_export_schema": [v, p(ArrowSchema)],
        "ma_table_get_range": [v, c.c_int64, p(c.c_int64), p(c.c_int64), p(c.c_int64), p(c.c_int64)],
        "ma_table_import_stream": [v, p(ArrowArrayStream), p(ArrowImportOptions), p(v)],
        "ma_column_invert_permutation": [v, v, c.c_int, p(v)],
        # ma_arrow.h: factorization and dictionary encoding.
        "ma_column_factorize": [v, v, p(FactorizeOptions), c.c_int, p(FactorizeResult)],
        "ma_chunked_factorize": [v, v, p(FactorizeOptions), c.c_int, p(FactorizeResult)],
        "ma_table_factorize": [v, v, p(c.c_int64), c.c_int64, p(FactorizeOptions), c.c_int, p(TableFactorizeResult)],
        "ma_column_dictionary_encode": [v, v, p(FactorizeOptions), c.c_int, p(v)],
        "ma_chunked_dictionary_encode": [v, v, p(FactorizeOptions), c.c_int, p(v)],
        "ma_table_dictionary_encode": [v, v, p(c.c_int64), c.c_int64, p(FactorizeOptions), c.c_int, p(v)],
        "ma_column_dictionary_decode": [v, v, c.c_int, p(v)],
        "ma_chunked_dictionary_decode": [v, v, c.c_int, p(v)],
        "ma_table_dictionary_decode": [v, v, p(c.c_int64), c.c_int64, c.c_int, p(v)],
        # ma_arrow.h: ABI v1 relational table operators (project, filter_expr, count_expr, top_k, group_aggregate, join).
        "ma_table_project": [v, v, p(ExprNode), c.c_int64, p(c.c_int64), p(c.c_char_p),
                             c.c_int64, p(ProjectOptions), c.c_int, p(v)],
        "ma_table_filter_expr": [v, v, p(ExprNode), c.c_int64, c.c_int64, c.c_uint32,
                                 p(ProjectOptions), c.c_int, p(v)],
        "ma_table_count_expr": [v, v, p(ExprNode), c.c_int64, c.c_int64,
                                p(ProjectOptions), c.c_int, p(c.c_uint64)],
        "ma_table_top_k": [v, v, p(c.c_int64), c.c_int64, p(SortKey), c.c_int64,
                           p(TopKOptions), c.c_int, p(v)],
        "ma_table_group_aggregate": [v, v, p(c.c_int64), c.c_int64, p(AggSpec), p(c.c_char_p),
                                     c.c_int64, p(GroupAggregateOptions), c.c_int, p(v)],
        "ma_table_join_indexers": [v, v, v, p(c.c_int64), p(c.c_int64), c.c_int64,
                                   p(JoinOptions), c.c_int, p(JoinIndexersResult)],
        "ma_table_join": [v, v, v, p(c.c_int64), p(c.c_int64), c.c_int64,
                          c.c_char_p, c.c_char_p, p(JoinOptions), c.c_int, p(v)],
        "ma_table_join_writable": [v, v, v, p(c.c_int64), p(c.c_int64), c.c_int64,
                                   c.c_char_p, c.c_char_p, p(JoinOptions), c.c_int,
                                   p(ArrowSchema), p(v), c.c_int64, p(c.c_int64)],
        # ma_arrow.h: ABI v1 fused expression sinks (S3).
        "ma_table_filter_project": [v, v, p(ExprNode), c.c_int64, c.c_int64, c.c_uint32,
                                    p(c.c_int64), p(c.c_char_p), c.c_int64, p(ProjectOptions), c.c_int, p(v)],
        "ma_table_filter_aggregate": [v, v, p(ExprNode), c.c_int64, c.c_int64,
                                      p(c.c_int64), p(c.c_char_p), c.c_int64,
                                      p(AggSpec), p(c.c_char_p), c.c_int64,
                                      p(ProjectOptions), p(GroupAggregateOptions), c.c_int, p(v)],
        "ma_table_star_expr_aggregate": [v, v, v, c.c_int64, c.c_int64, c.c_int64, c.c_char_p,
                                         p(ExprNode), c.c_int64, c.c_int64,
                                         p(AggSpec), p(c.c_char_p), c.c_int64,
                                         p(JoinOptions), p(ProjectOptions), p(GroupAggregateOptions), c.c_int, p(v)],
    }
    if hasattr(lib, "ma_host_count_where"):  # fused ingestion (ADR 0022)
        signatures.update({
            "ma_host_count_where": [v, p(HostView), p(PredicateOptions), c.c_int, p(c.c_uint64)],
            "ma_host_select_where": [v, p(HostView), p(HostView), p(HostView), p(PredicateOptions), c.c_int, p(v)],
            "ma_host_filter_where": [v, p(HostView), p(HostView), c.c_uint64, p(PredicateOptions), c.c_int, p(v),
                                     p(c.c_uint64)],
            "ma_host_cum_sum": [v, p(HostView), p(HostScanOptions), c.c_int, p(v)],
            "ma_host_rank": [v, p(HostView), p(HostRankOptions), c.c_int, p(v)],
        })
    if hasattr(lib, "ma_column_import_for_execution"):
        signatures["ma_column_import_for_execution"] = [v, p(ArrowArray), p(ArrowSchema), v, c.c_int, p(v)]
    if hasattr(lib, "ma_column_import_integer_nocopy_for_execution"):
        signatures["ma_column_import_integer_nocopy_for_execution"] = [
            v, p(ArrowArray), p(ArrowSchema), v, c.c_uint64, v, c.c_uint64, c.c_int, p(v)]
    if hasattr(lib, "ma_chunked_fused_star_i64"):
        signatures["ma_chunked_fused_star_i64"] = [v, v, v, v, v, c.c_int64, p(v), p(v), p(v), p(v)]
    for name, arguments in signatures.items():
        function = getattr(lib, name)
        function.argtypes, function.restype = arguments, c.c_int
    for name in ("ma_context_release", "ma_column_release", "ma_chunked_release", "ma_table_release",
                 "ma_column_retain", "ma_chunked_retain", "ma_table_retain",
                 "ma_context_retain", "ma_buffer_retain", "ma_buffer_release",
                 "ma_writable_buffer_retain", "ma_writable_buffer_release"):
        function = getattr(lib, name)
        function.argtypes, function.restype = [v], None
    lib.ma_status_message.argtypes, lib.ma_status_message.restype = [c.c_int], c.c_char_p
    return lib
