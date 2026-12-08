/* Public C ABI layout, pinned at compile time: the size and alignment of every
 * struct in ma.h, ma_runtime.h and ma_arrow.h (plus the Arrow C data interface
 * structs ma_arrow.h includes) and the offset, size and type of every field, as
 * a C11 consumer compiles them; then the enumerator values, enum sizes and ABI
 * macros the ctypes bindings mirror. An accidental change fails the build. An
 * intended one bumps the struct's abi_version, follows
 * docs/s1/abi-conventions.md and updates this file. Values are for LP64
 * targets (arm64 macOS); the program itself does nothing. */
#include "ma_arrow.h"

#include <stddef.h>

_Static_assert(sizeof(void*) == 8 && sizeof(long) == 8 && sizeof(int) == 4, "layouts are pinned for LP64 targets");

/* Field types that need a single name to appear in a _Generic association. */
typedef uint64_t pin_u64x2[2];
typedef void (*pin_schema_release)(struct ArrowSchema*);
typedef void (*pin_array_release)(struct ArrowArray*);
typedef int (*pin_stream_get_schema)(struct ArrowArrayStream*, struct ArrowSchema*);
typedef int (*pin_stream_get_next)(struct ArrowArrayStream*, struct ArrowArray*);
typedef const char* (*pin_stream_get_last_error)(struct ArrowArrayStream*);
typedef void (*pin_stream_release)(struct ArrowArrayStream*);

#define PIN_STRUCT(T, bytes) _Static_assert(sizeof(T) == (bytes) && _Alignof(T) == 8, #T " changed size or alignment")
/* Offset and size in bytes, and the exact declared type C (signedness and
 * pointee included), of T.field. */
#define PIN(T, field, offset, bytes, C)                                                  \
    _Static_assert(offsetof(T, field) == (offset), #T "." #field " moved");             \
    _Static_assert(sizeof(((T*)0)->field) == (bytes), #T "." #field " changed size");   \
    _Static_assert(_Generic(&((T*)0)->field, C*: 1, default: 0), #T "." #field " changed type")

/* ma.h */
PIN_STRUCT(ma_buffer_view, 128);
PIN(ma_buffer_view, struct_size, 0, 4, uint32_t);
PIN(ma_buffer_view, abi_version, 4, 4, uint32_t);
PIN(ma_buffer_view, kind, 8, 4, uint32_t);
PIN(ma_buffer_view, flags, 12, 4, uint32_t);
PIN(ma_buffer_view, allocation_id, 16, 8, uint64_t);
PIN(ma_buffer_view, device_id, 24, 8, uint64_t);
PIN(ma_buffer_view, host_base, 32, 8, void*);
PIN(ma_buffer_view, metal_buffer, 40, 8, void*);
PIN(ma_buffer_view, byte_offset, 48, 8, uint64_t);
PIN(ma_buffer_view, byte_length, 56, 8, uint64_t);
PIN(ma_buffer_view, capacity, 64, 8, uint64_t);
PIN(ma_buffer_view, owner, 72, 8, void*);
PIN(ma_buffer_view, retain, 80, 8, ma_owner_callback);
PIN(ma_buffer_view, release, 88, 8, ma_owner_callback);
PIN(ma_buffer_view, completion_event, 96, 8, void*);
PIN(ma_buffer_view, completion_value, 104, 8, uint64_t);
PIN(ma_buffer_view, reserved, 112, 16, pin_u64x2);

/* ma_runtime.h */
PIN_STRUCT(ma_context_options, 48);
PIN(ma_context_options, struct_size, 0, 4, uint32_t);
PIN(ma_context_options, abi_version, 4, 4, uint32_t);
PIN(ma_context_options, storage_kind, 8, 4, uint32_t);
PIN(ma_context_options, flags, 12, 4, uint32_t);
PIN(ma_context_options, memory_limit_bytes, 16, 8, uint64_t);
PIN(ma_context_options, external_reservation_bytes, 24, 8, uint64_t);
PIN(ma_context_options, reserved, 32, 16, pin_u64x2);

PIN_STRUCT(ma_memory_info, 96);
PIN(ma_memory_info, struct_size, 0, 4, uint32_t);
PIN(ma_memory_info, abi_version, 4, 4, uint32_t);
PIN(ma_memory_info, limit_bytes, 8, 8, uint64_t);
PIN(ma_memory_info, owned_bytes, 16, 8, uint64_t);
PIN(ma_memory_info, borrowed_bytes, 24, 8, uint64_t);
PIN(ma_memory_info, reserved_bytes, 32, 8, uint64_t);
PIN(ma_memory_info, cached_bytes, 40, 8, uint64_t);
PIN(ma_memory_info, scratch_bytes, 48, 8, uint64_t);
PIN(ma_memory_info, external_bytes, 56, 8, uint64_t);
PIN(ma_memory_info, total_bytes, 64, 8, uint64_t);
PIN(ma_memory_info, peak_bytes, 72, 8, uint64_t);
PIN(ma_memory_info, allocation_count, 80, 8, uint64_t);
PIN(ma_memory_info, external_accounting_complete, 88, 4, uint32_t);
PIN(ma_memory_info, reserved, 92, 4, uint32_t);

PIN_STRUCT(ma_import_result, 24);
PIN(ma_import_result, buffer, 0, 8, ma_buffer*);
PIN(ma_import_result, copied_bytes, 8, 8, uint64_t);
PIN(ma_import_result, borrowed_bytes, 16, 8, uint64_t);

/* X0 named the two trailing words (formerly reserved[2]); the layout is unchanged. */
PIN_STRUCT(ma_execution_info, 72);
PIN(ma_execution_info, struct_size, 0, 4, uint32_t);
PIN(ma_execution_info, abi_version, 4, 4, uint32_t);
PIN(ma_execution_info, gpu_operations, 8, 8, uint64_t);
PIN(ma_execution_info, gpu_command_buffers, 16, 8, uint64_t);
PIN(ma_execution_info, gpu_dispatches, 24, 8, uint64_t);
PIN(ma_execution_info, gpu_time_ns, 32, 8, uint64_t);
PIN(ma_execution_info, native_allocations, 40, 8, uint64_t);
PIN(ma_execution_info, cached_reuses, 48, 8, uint64_t);
PIN(ma_execution_info, host_wait_ns, 56, 8, uint64_t);
PIN(ma_execution_info, host_fill_bytes, 64, 8, uint64_t);

PIN_STRUCT(ma_fixed_width_view, 56);
PIN(ma_fixed_width_view, struct_size, 0, 4, uint32_t);
PIN(ma_fixed_width_view, abi_version, 4, 4, uint32_t);
PIN(ma_fixed_width_view, values, 8, 8, ma_buffer*);
PIN(ma_fixed_width_view, validity, 16, 8, ma_buffer*);
PIN(ma_fixed_width_view, values_offset, 24, 8, uint64_t);
PIN(ma_fixed_width_view, validity_bit_offset, 32, 8, uint64_t);
PIN(ma_fixed_width_view, length, 40, 8, uint64_t);
PIN(ma_fixed_width_view, byte_width, 48, 4, uint32_t);
PIN(ma_fixed_width_view, reserved, 52, 4, uint32_t);

PIN_STRUCT(ma_fixed_width_result, 32);
PIN(ma_fixed_width_result, values, 0, 8, ma_buffer*);
PIN(ma_fixed_width_result, validity, 8, 8, ma_buffer*);
PIN(ma_fixed_width_result, length, 16, 8, uint64_t);
PIN(ma_fixed_width_result, null_count, 24, 8, uint64_t);

PIN_STRUCT(ma_sort_pairs_result, 24);
PIN(ma_sort_pairs_result, keys, 0, 8, ma_buffer*);
PIN(ma_sort_pairs_result, values, 8, 8, ma_buffer*);
PIN(ma_sort_pairs_result, length, 16, 8, uint64_t);

PIN_STRUCT(ma_coo_result, 40);
PIN(ma_coo_result, rows, 0, 8, ma_buffer*);
PIN(ma_coo_result, columns, 8, 8, ma_buffer*);
PIN(ma_coo_result, values, 16, 8, ma_buffer*);
PIN(ma_coo_result, ids, 24, 8, ma_buffer*);
PIN(ma_coo_result, entries, 32, 8, uint64_t);

PIN_STRUCT(ma_coo_to_csr_options, 56);
PIN(ma_coo_to_csr_options, struct_size, 0, 4, uint32_t);
PIN(ma_coo_to_csr_options, abi_version, 4, 4, uint32_t);
PIN(ma_coo_to_csr_options, num_rows, 8, 8, uint64_t);
PIN(ma_coo_to_csr_options, num_columns, 16, 8, uint64_t);
PIN(ma_coo_to_csr_options, offset_width, 24, 4, uint32_t);
PIN(ma_coo_to_csr_options, position_width, 28, 4, uint32_t);
PIN(ma_coo_to_csr_options, flags, 32, 4, uint32_t);
PIN(ma_coo_to_csr_options, reserved0, 36, 4, uint32_t);
PIN(ma_coo_to_csr_options, reserved, 40, 16, pin_u64x2);

PIN_STRUCT(ma_csr_result, 40);
PIN(ma_csr_result, offsets, 0, 8, ma_buffer*);
PIN(ma_csr_result, columns, 8, 8, ma_buffer*);
PIN(ma_csr_result, values, 16, 8, ma_buffer*);
PIN(ma_csr_result, positions, 24, 8, ma_buffer*);
PIN(ma_csr_result, entries, 32, 8, uint64_t);

PIN_STRUCT(ma_segment_reduce_options, 48);
PIN(ma_segment_reduce_options, struct_size, 0, 4, uint32_t);
PIN(ma_segment_reduce_options, abi_version, 4, 4, uint32_t);
PIN(ma_segment_reduce_options, op, 8, 4, uint32_t);
PIN(ma_segment_reduce_options, value_type, 12, 4, uint32_t);
PIN(ma_segment_reduce_options, min_count, 16, 8, uint64_t);
PIN(ma_segment_reduce_options, flags, 24, 4, uint32_t);
PIN(ma_segment_reduce_options, reserved0, 28, 4, uint32_t);
PIN(ma_segment_reduce_options, reserved, 32, 16, pin_u64x2);

/* ma_arrow.h */
PIN_STRUCT(ma_arrow_import_options, 48);
PIN(ma_arrow_import_options, struct_size, 0, 4, uint32_t);
PIN(ma_arrow_import_options, abi_version, 4, 4, uint32_t);
PIN(ma_arrow_import_options, copy_policy, 8, 4, uint32_t);
PIN(ma_arrow_import_options, flags, 12, 4, uint32_t);
PIN(ma_arrow_import_options, max_chunks, 16, 8, uint64_t);
PIN(ma_arrow_import_options, max_rows, 24, 8, int64_t);
PIN(ma_arrow_import_options, reserved, 32, 16, pin_u64x2);

PIN_STRUCT(ma_column_info, 56);
PIN(ma_column_info, struct_size, 0, 4, uint32_t);
PIN(ma_column_info, abi_version, 4, 4, uint32_t);
PIN(ma_column_info, length, 8, 8, int64_t);
PIN(ma_column_info, null_count, 16, 8, int64_t);
PIN(ma_column_info, offset, 24, 8, int64_t);
PIN(ma_column_info, copied_bytes, 32, 8, uint64_t);
PIN(ma_column_info, owned_capacity_bytes, 40, 8, uint64_t);
PIN(ma_column_info, normalized_empty_arrays, 48, 8, uint64_t);

PIN_STRUCT(ma_chunked_info, 24);
PIN(ma_chunked_info, struct_size, 0, 4, uint32_t);
PIN(ma_chunked_info, abi_version, 4, 4, uint32_t);
PIN(ma_chunked_info, length, 8, 8, int64_t);
PIN(ma_chunked_info, num_chunks, 16, 8, int64_t);

PIN_STRUCT(ma_table_info, 32);
PIN(ma_table_info, struct_size, 0, 4, uint32_t);
PIN(ma_table_info, abi_version, 4, 4, uint32_t);
PIN(ma_table_info, num_rows, 8, 8, int64_t);
PIN(ma_table_info, num_columns, 16, 8, int64_t);
PIN(ma_table_info, num_ranges, 24, 8, int64_t);

PIN_STRUCT(ma_predicate_options, 40);
PIN(ma_predicate_options, struct_size, 0, 4, uint32_t);
PIN(ma_predicate_options, abi_version, 4, 4, uint32_t);
PIN(ma_predicate_options, op, 8, 4, uint32_t);
PIN(ma_predicate_options, flags, 12, 4, uint32_t);
PIN(ma_predicate_options, scalar_bits, 16, 8, uint64_t);
PIN(ma_predicate_options, reserved, 24, 16, pin_u64x2);

PIN_STRUCT(ma_host_view, 56);
PIN(ma_host_view, struct_size, 0, 4, uint32_t);
PIN(ma_host_view, abi_version, 4, 4, uint32_t);
PIN(ma_host_view, values, 8, 8, const void*);
PIN(ma_host_view, validity, 16, 8, const void*);
PIN(ma_host_view, validity_bit_offset, 24, 8, uint64_t);
PIN(ma_host_view, length, 32, 8, uint64_t);
PIN(ma_host_view, byte_width, 40, 4, uint32_t);
PIN(ma_host_view, value_class, 44, 4, uint32_t);
PIN(ma_host_view, reserved, 48, 8, uint64_t);

PIN_STRUCT(ma_host_scan_options, 32);
PIN(ma_host_scan_options, struct_size, 0, 4, uint32_t);
PIN(ma_host_scan_options, abi_version, 4, 4, uint32_t);
PIN(ma_host_scan_options, overflow, 8, 4, uint32_t);
PIN(ma_host_scan_options, flags, 12, 4, uint32_t);
PIN(ma_host_scan_options, reserved, 16, 16, pin_u64x2);

PIN_STRUCT(ma_host_rank_options, 32);
PIN(ma_host_rank_options, struct_size, 0, 4, uint32_t);
PIN(ma_host_rank_options, abi_version, 4, 4, uint32_t);
PIN(ma_host_rank_options, method, 8, 4, uint32_t);
PIN(ma_host_rank_options, flags, 12, 4, uint32_t);
PIN(ma_host_rank_options, reserved, 16, 16, pin_u64x2);

PIN_STRUCT(ma_expr_node, 56);
PIN(ma_expr_node, struct_size, 0, 4, uint32_t);
PIN(ma_expr_node, abi_version, 4, 4, uint32_t);
PIN(ma_expr_node, op, 8, 4, uint32_t);
PIN(ma_expr_node, flags, 12, 4, uint32_t);
PIN(ma_expr_node, lhs, 16, 8, int64_t);
PIN(ma_expr_node, rhs, 24, 8, int64_t);
PIN(ma_expr_node, scalar_bits, 32, 8, uint64_t);
PIN(ma_expr_node, reserved, 40, 16, pin_u64x2);

PIN_STRUCT(ma_project_options, 32);
PIN(ma_project_options, struct_size, 0, 4, uint32_t);
PIN(ma_project_options, abi_version, 4, 4, uint32_t);
PIN(ma_project_options, overflow_mode, 8, 4, uint32_t);
PIN(ma_project_options, flags, 12, 4, uint32_t);
PIN(ma_project_options, reserved, 16, 16, pin_u64x2);

PIN_STRUCT(ma_top_k_options, 56);
PIN(ma_top_k_options, struct_size, 0, 4, uint32_t);
PIN(ma_top_k_options, abi_version, 4, 4, uint32_t);
PIN(ma_top_k_options, group_order, 8, 4, uint32_t);
PIN(ma_top_k_options, null_placement, 12, 4, uint32_t);
PIN(ma_top_k_options, float_equivalence, 16, 4, uint32_t);
PIN(ma_top_k_options, flags, 20, 4, uint32_t);
PIN(ma_top_k_options, k, 24, 8, int64_t);
PIN(ma_top_k_options, max_cardinality, 32, 8, uint64_t);
PIN(ma_top_k_options, reserved, 40, 16, pin_u64x2);

PIN_STRUCT(ma_agg_spec, 48);
PIN(ma_agg_spec, struct_size, 0, 4, uint32_t);
PIN(ma_agg_spec, abi_version, 4, 4, uint32_t);
PIN(ma_agg_spec, op, 8, 4, uint32_t);
PIN(ma_agg_spec, flags, 12, 4, uint32_t);
PIN(ma_agg_spec, column, 16, 8, int64_t);
PIN(ma_agg_spec, aux_column, 24, 8, int64_t);
PIN(ma_agg_spec, reserved, 32, 16, pin_u64x2);

PIN_STRUCT(ma_group_aggregate_options, 48);
PIN(ma_group_aggregate_options, struct_size, 0, 4, uint32_t);
PIN(ma_group_aggregate_options, abi_version, 4, 4, uint32_t);
PIN(ma_group_aggregate_options, order, 8, 4, uint32_t);
PIN(ma_group_aggregate_options, overflow_mode, 12, 4, uint32_t);
PIN(ma_group_aggregate_options, float_equivalence, 16, 4, uint32_t);
PIN(ma_group_aggregate_options, flags, 20, 4, uint32_t);
PIN(ma_group_aggregate_options, max_cardinality, 24, 8, uint64_t);
PIN(ma_group_aggregate_options, reserved, 32, 16, pin_u64x2);

PIN_STRUCT(ma_join_options, 48);
PIN(ma_join_options, struct_size, 0, 4, uint32_t);
PIN(ma_join_options, abi_version, 4, 4, uint32_t);
PIN(ma_join_options, kind, 8, 4, uint32_t);
PIN(ma_join_options, null_keys, 12, 4, uint32_t);
PIN(ma_join_options, uniqueness, 16, 4, uint32_t);
PIN(ma_join_options, flags, 20, 4, uint32_t);
PIN(ma_join_options, max_output_rows, 24, 8, uint64_t);
PIN(ma_join_options, reserved, 32, 16, pin_u64x2);

PIN_STRUCT(ma_join_indexers_result, 24);
PIN(ma_join_indexers_result, left_indices, 0, 8, ma_column*);
PIN(ma_join_indexers_result, right_indices, 8, 8, ma_column*);
PIN(ma_join_indexers_result, num_rows, 16, 8, int64_t);

PIN_STRUCT(ma_sort_key, 16);
PIN(ma_sort_key, column, 0, 8, int64_t);
PIN(ma_sort_key, order, 8, 4, uint32_t);
PIN(ma_sort_key, reserved, 12, 4, uint32_t);

PIN_STRUCT(ma_factorize_options, 40);
PIN(ma_factorize_options, struct_size, 0, 4, uint32_t);
PIN(ma_factorize_options, abi_version, 4, 4, uint32_t);
PIN(ma_factorize_options, order, 8, 4, uint32_t);
PIN(ma_factorize_options, null_policy, 12, 4, uint32_t);
PIN(ma_factorize_options, float_equivalence, 16, 4, uint32_t);
PIN(ma_factorize_options, flags, 20, 4, uint32_t);
PIN(ma_factorize_options, reserved, 24, 16, pin_u64x2);

PIN_STRUCT(ma_factorize_result, 32);
PIN(ma_factorize_result, codes, 0, 8, ma_column*);
PIN(ma_factorize_result, uniques, 8, 8, ma_column*);
PIN(ma_factorize_result, representatives, 16, 8, ma_column*);
PIN(ma_factorize_result, num_uniques, 24, 8, int64_t);

PIN_STRUCT(ma_table_factorize_result, 32);
PIN(ma_table_factorize_result, codes, 0, 8, ma_column*);
PIN(ma_table_factorize_result, uniques, 8, 8, ma_table*);
PIN(ma_table_factorize_result, representatives, 16, 8, ma_column*);
PIN(ma_table_factorize_result, num_uniques, 24, 8, int64_t);

/* ma/arrow_c_abi.h: the Arrow C data and stream interfaces, fixed by the Arrow
 * specification; a drift here breaks every producer and consumer. */
PIN_STRUCT(struct ArrowSchema, 72);
PIN(struct ArrowSchema, format, 0, 8, const char*);
PIN(struct ArrowSchema, name, 8, 8, const char*);
PIN(struct ArrowSchema, metadata, 16, 8, const char*);
PIN(struct ArrowSchema, flags, 24, 8, int64_t);
PIN(struct ArrowSchema, n_children, 32, 8, int64_t);
PIN(struct ArrowSchema, children, 40, 8, struct ArrowSchema**);
PIN(struct ArrowSchema, dictionary, 48, 8, struct ArrowSchema*);
PIN(struct ArrowSchema, release, 56, 8, pin_schema_release);
PIN(struct ArrowSchema, private_data, 64, 8, void*);

PIN_STRUCT(struct ArrowArray, 80);
PIN(struct ArrowArray, length, 0, 8, int64_t);
PIN(struct ArrowArray, null_count, 8, 8, int64_t);
PIN(struct ArrowArray, offset, 16, 8, int64_t);
PIN(struct ArrowArray, n_buffers, 24, 8, int64_t);
PIN(struct ArrowArray, n_children, 32, 8, int64_t);
PIN(struct ArrowArray, buffers, 40, 8, const void**);
PIN(struct ArrowArray, children, 48, 8, struct ArrowArray**);
PIN(struct ArrowArray, dictionary, 56, 8, struct ArrowArray*);
PIN(struct ArrowArray, release, 64, 8, pin_array_release);
PIN(struct ArrowArray, private_data, 72, 8, void*);

PIN_STRUCT(struct ArrowArrayStream, 40);
PIN(struct ArrowArrayStream, get_schema, 0, 8, pin_stream_get_schema);
PIN(struct ArrowArrayStream, get_next, 8, 8, pin_stream_get_next);
PIN(struct ArrowArrayStream, get_last_error, 16, 8, pin_stream_get_last_error);
PIN(struct ArrowArrayStream, release, 24, 8, pin_stream_release);
PIN(struct ArrowArrayStream, private_data, 32, 8, void*);

/* Enumerations travel as int-sized arguments (ma_status, ma_execution,
 * ma_copy_policy) or as uint32_t fields holding these values. */
#define PIN_ENUM(T) _Static_assert(sizeof(T) == 4 && _Alignof(T) == 4, #T " is not int-sized")
#define PIN_VALUE(name, value) _Static_assert((name) == (value), #name " changed value")
PIN_ENUM(ma_status);
PIN_ENUM(ma_buffer_kind);
PIN_ENUM(ma_copy_policy);
PIN_ENUM(ma_execution);
PIN_ENUM(ma_sort_order);
PIN_ENUM(ma_segment_op);
PIN_ENUM(ma_value_type);
PIN_ENUM(ma_null_selection);
PIN_ENUM(ma_compare_op);
PIN_ENUM(ma_overflow_mode);
PIN_ENUM(ma_host_class);
PIN_ENUM(ma_rank_method);
PIN_ENUM(ma_null_placement);
PIN_ENUM(ma_factorize_order);
PIN_ENUM(ma_factorize_nulls);
PIN_ENUM(ma_float_equivalence);
PIN_ENUM(ma_null_keys);
PIN_ENUM(ma_expr_op);
PIN_ENUM(ma_agg_op);
PIN_ENUM(ma_join_kind);
PIN_ENUM(ma_join_uniqueness);
PIN_ENUM(ma_join_flags);
_Static_assert(sizeof(ma_owner_callback) == 8, "ma_owner_callback changed size");

PIN_VALUE(MA_BUFFER_ABI_VERSION, 1u);
PIN_VALUE(MA_RUNTIME_ABI_VERSION, 1u);
PIN_VALUE(MA_ARROW_ABI_VERSION, 1u);
PIN_VALUE(MA_ARROW_MAX_CHUNKS, 1048576u);
PIN_VALUE(MA_OVERFLOW_CHECKED, 0);
PIN_VALUE(MA_OVERFLOW_WRAP, 1);
PIN_VALUE(MA_NULL_KEYS_MATCH, 0);
PIN_VALUE(MA_NULL_KEYS_NEVER, 1);
PIN_VALUE(MA_OK, 0);
PIN_VALUE(MA_EINVAL, 1);
PIN_VALUE(MA_ENOTSUP, 2);
PIN_VALUE(MA_EOVERFLOW, 3);
PIN_VALUE(MA_EOOM, 4);
PIN_VALUE(MA_ETIMEOUT, 5);
PIN_VALUE(MA_EBACKEND, 6);
PIN_VALUE(MA_ESTATE, 7);
PIN_VALUE(MA_BUFFER_CPU, 1);
PIN_VALUE(MA_BUFFER_METAL, 2);
PIN_VALUE(MA_BUFFER_HOST_READABLE, 1u);
PIN_VALUE(MA_BUFFER_IMMUTABLE, 2u);
PIN_VALUE(MA_BUFFER_PRODUCER_COMPLETE, 4u);
PIN_VALUE(MA_CONTEXT_POISON_UNWRITTEN, 1u);
PIN_VALUE(MA_COPY_AUTO, 0);
PIN_VALUE(MA_COPY_NEVER, 1);
PIN_VALUE(MA_COPY_ALWAYS, 2);
PIN_VALUE(MA_EXECUTION_CPU, 1);
PIN_VALUE(MA_EXECUTION_GPU, 2);
PIN_VALUE(MA_EXECUTION_AUTO, 3);
PIN_VALUE(MA_SORT_ASCENDING, 0);
PIN_VALUE(MA_SORT_DESCENDING, 1);
PIN_VALUE(MA_SEGMENT_SUM, 0);
PIN_VALUE(MA_SEGMENT_MIN, 1);
PIN_VALUE(MA_SEGMENT_MAX, 2);
PIN_VALUE(MA_VALUE_INT32, 1);
PIN_VALUE(MA_VALUE_INT64, 2);
PIN_VALUE(MA_VALUE_UINT32, 3);
PIN_VALUE(MA_VALUE_UINT64, 4);
PIN_VALUE(MA_VALUE_FLOAT32, 5);
PIN_VALUE(MA_VALUE_FLOAT64, 6);
PIN_VALUE(MA_NULL_SELECTION_DROP, 0);
PIN_VALUE(MA_NULL_SELECTION_EMIT_NULL, 1);
PIN_VALUE(MA_COMPARE_EQ, 0);
PIN_VALUE(MA_COMPARE_NE, 1);
PIN_VALUE(MA_COMPARE_LT, 2);
PIN_VALUE(MA_COMPARE_LE, 3);
PIN_VALUE(MA_COMPARE_GT, 4);
PIN_VALUE(MA_COMPARE_GE, 5);
PIN_VALUE(MA_HOST_SIGNED, 0);
PIN_VALUE(MA_HOST_UNSIGNED, 1);
PIN_VALUE(MA_HOST_FLOAT, 2);
PIN_VALUE(MA_RANK_AVERAGE, 0);
PIN_VALUE(MA_RANK_MIN, 1);
PIN_VALUE(MA_RANK_MAX, 2);
PIN_VALUE(MA_RANK_DENSE, 3);
PIN_VALUE(MA_RANK_ORDINAL, 4);
PIN_VALUE(MA_NULLS_AT_END, 0);
PIN_VALUE(MA_NULLS_AT_START, 1);
PIN_VALUE(MA_FACTORIZE_FIRST, 0);
PIN_VALUE(MA_FACTORIZE_SORTED, 1);
PIN_VALUE(MA_FACTORIZE_NULLS_MASK, 0);
PIN_VALUE(MA_FACTORIZE_NULLS_SENTINEL, 1);
PIN_VALUE(MA_FACTORIZE_NULLS_ENCODE, 2);
PIN_VALUE(MA_FLOAT_EQUIVALENCE_BITWISE, 0);
PIN_VALUE(MA_FLOAT_EQUIVALENCE_NUMERIC, 1);
PIN_VALUE(MA_EXPR_COLUMN, 0);
PIN_VALUE(MA_EXPR_SCALAR_INT64, 1);
PIN_VALUE(MA_EXPR_SCALAR_FLOAT64, 2);
PIN_VALUE(MA_EXPR_NEG, 3);
PIN_VALUE(MA_EXPR_NOT, 4);
PIN_VALUE(MA_EXPR_IS_NULL, 5);
PIN_VALUE(MA_EXPR_CAST_INT64, 6);
PIN_VALUE(MA_EXPR_CAST_FLOAT64, 7);
PIN_VALUE(MA_EXPR_ADD, 8);
PIN_VALUE(MA_EXPR_SUB, 9);
PIN_VALUE(MA_EXPR_MUL, 10);
PIN_VALUE(MA_EXPR_DIV, 11);
PIN_VALUE(MA_EXPR_EQ, 12);
PIN_VALUE(MA_EXPR_NE, 13);
PIN_VALUE(MA_EXPR_LT, 14);
PIN_VALUE(MA_EXPR_LE, 15);
PIN_VALUE(MA_EXPR_GT, 16);
PIN_VALUE(MA_EXPR_GE, 17);
PIN_VALUE(MA_EXPR_AND, 18);
PIN_VALUE(MA_EXPR_OR, 19);
PIN_VALUE(MA_EXPR_SCALAR_BOOL, 20);
PIN_VALUE(MA_EXPR_IS_VALID, 21);
PIN_VALUE(MA_EXPR_CAST_BOOL, 22);
PIN_VALUE(MA_EXPR_CAST_INT32, 23);
PIN_VALUE(MA_EXPR_CAST_FLOAT32, 24);
PIN_VALUE(MA_EXPR_IF_ELSE, 25);
PIN_VALUE(MA_EXPR_COALESCE, 26);
PIN_VALUE(MA_GROUP_DROP_NULL_KEYS, 1u);
PIN_VALUE(MA_TOP_K_DROP_NULL_ORDER, 2u);
PIN_VALUE(MA_GROUP_RELAXED_FP, 4u);
PIN_VALUE(MA_GROUP_UNORDERED_FP, 8u);
PIN_VALUE(MA_AGG_COUNT_ALL, 0);
PIN_VALUE(MA_AGG_COUNT_VALID, 1);
PIN_VALUE(MA_AGG_SUM, 2);
PIN_VALUE(MA_AGG_MIN, 3);
PIN_VALUE(MA_AGG_MAX, 4);
PIN_VALUE(MA_AGG_MEAN, 5);
PIN_VALUE(MA_AGG_VAR_SAMP, 6);
PIN_VALUE(MA_AGG_STD_SAMP, 7);
PIN_VALUE(MA_AGG_MEDIAN, 8);
PIN_VALUE(MA_AGG_COV_SAMP, 9);
PIN_VALUE(MA_AGG_CORR, 10);
PIN_VALUE(MA_AGG_REGR_R2, 11);
PIN_VALUE(MA_AGG_FIRST, 12);
PIN_VALUE(MA_AGG_LAST, 13);
PIN_VALUE(MA_JOIN_INNER, 0);
PIN_VALUE(MA_JOIN_LEFT, 1);
PIN_VALUE(MA_JOIN_SEMI, 2);
PIN_VALUE(MA_JOIN_ANTI, 3);
PIN_VALUE(MA_JOIN_BUILD_ANY, 0);
PIN_VALUE(MA_JOIN_BUILD_UNIQUE, 1);
PIN_VALUE(MA_JOIN_WRITABLE_RIGHT_INDEXER, 1u);
PIN_VALUE(ARROW_FLAG_DICTIONARY_ORDERED, 1);
PIN_VALUE(ARROW_FLAG_NULLABLE, 2);
PIN_VALUE(ARROW_FLAG_MAP_KEYS_SORTED, 4);

/* Additive C ABI v1 fused expression sink prototypes (S3). */
typedef ma_status (*pin_table_filter_project)(ma_context*, const ma_table*, const ma_expr_node*, int64_t,
                                              int64_t, uint32_t, const int64_t*, const char* const*, int64_t,
                                              const ma_project_options*, ma_execution, ma_table**);
typedef ma_status (*pin_table_filter_aggregate)(ma_context*, const ma_table*, const ma_expr_node*, int64_t,
                                                int64_t, const int64_t*, const char* const*, int64_t,
                                                const ma_agg_spec*, const char* const*, int64_t,
                                                const ma_project_options*, const ma_group_aggregate_options*,
                                                ma_execution, ma_table**);
typedef ma_status (*pin_table_star_expr_aggregate)(ma_context*, const ma_table*, const ma_table*,
                                                   int64_t, int64_t, int64_t, const char*,
                                                   const ma_expr_node*, int64_t, int64_t,
                                                   const ma_agg_spec*, const char* const*, int64_t,
                                                   const ma_join_options*, const ma_project_options*,
                                                   const ma_group_aggregate_options*, ma_execution, ma_table**);
_Static_assert(_Generic(&ma_table_filter_project, pin_table_filter_project: 1, default: 0),
               "ma_table_filter_project signature changed");
_Static_assert(_Generic(&ma_table_filter_aggregate, pin_table_filter_aggregate: 1, default: 0),
               "ma_table_filter_aggregate signature changed");
_Static_assert(_Generic(&ma_table_star_expr_aggregate, pin_table_star_expr_aggregate: 1, default: 0),
               "ma_table_star_expr_aggregate signature changed");

int main(void) { return 0; }
