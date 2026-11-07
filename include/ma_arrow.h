#ifndef MA_ARROW_H
#define MA_ARROW_H
#include "ma_runtime.h"
#include "ma_policy.h"
#include "ma/arrow_c_abi.h"
#ifdef __cplusplus
extern "C" {
#endif


typedef struct ma_column ma_column;
typedef struct ma_chunked_column ma_chunked_column;
typedef struct ma_table ma_table;
typedef struct ma_writable_buffer ma_writable_buffer;
#define MA_ARROW_ABI_VERSION 1u
#define MA_ARROW_MAX_CHUNKS 1048576u

typedef struct ma_arrow_import_options {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t copy_policy; /* AUTO: retain own exports, snapshot the rest; ALWAYS:
                           * snapshot all; NEVER: own unmodified exports only,
                           * otherwise MA_ENOTSUP */
    uint32_t flags;       /* zero */
    uint64_t max_chunks;  /* stream bound incl. empties; cannot raise MA_ARROW_MAX_CHUNKS */
    int64_t max_rows;     /* stream/array bound, zero allows only empty input */
    uint64_t reserved[2];
} ma_arrow_import_options;
/* NULL options: AUTO, max_chunks=1048576, max_rows=INT64_MAX. */
typedef struct ma_column_info {
    uint32_t struct_size;
    uint32_t abi_version;
    int64_t length;
    int64_t null_count;
    int64_t offset; /* zero: snapshots normalize all logical offsets */
    uint64_t copied_bytes; /* initialized logical output buffer bytes, including rebased
                            * offsets/bitmaps; retained own-export buffers count zero */
    uint64_t owned_capacity_bytes; /* padded payload capacity across the complete array tree,
                                    * retained native-owned buffers included, foreign no-copy
                                    * registrations excluded (tracked as borrowed bytes) */
    uint64_t normalized_empty_arrays;
} ma_column_info;
typedef struct ma_chunked_info {
    uint32_t struct_size;
    uint32_t abi_version;
    int64_t length;
    int64_t num_chunks;
} ma_chunked_info;

/* Import a completed, host-readable Arrow C array/schema. Every referenced
 * pointer must be valid for its declared layout and stable for the call.
 * Success consumes BOTH input roots: release becomes NULL and producer owners
 * are released on this calling thread. Failure leaves both inputs and *out
 * unchanged. No C++ exception escapes. Snapshots normalize offsets recursively,
 * including empty sliced arrays, without flattening nested/dictionary layouts.
 * Own exports: a buffer whose normalized bytes are exactly a live exported buffer
 * of this context (same start and length) is shared, not copied, and not charged
 * again. That holds whoever wraps the export, e.g. a PyArrow re-export with its
 * own release callback. Recognition is per buffer and recursive. Other contexts,
 * consumer slices (offset or shorter length) and substituted buffers fail the
 * match and are snapshotted. Every array is fully validated either way.
 * Source allocation sizes are absent from Arrow C: configure external memory
 * headroom for foreign inputs; memory_info does not claim their complete size.
 * Native output payload capacities are reserved atomically. Schema/control
 * allocations are bounded but not counted as payload capacity.
 * Producer release callbacks must not throw.
 */
ma_status ma_column_import(ma_context*, struct ArrowArray*, struct ArrowSchema*,
                           const ma_arrow_import_options*, ma_column** out);
/* Strict Metal no-copy import for plain integer keys. The producer guarantees
 * both witnessed allocations are host-readable, immutable, and live through
 * release of the supplied ArrowArray. A read-only view of mutable storage
 * does not satisfy this contract. Each complete Metal page span must lie
 * within its respective allocation and one VM region. Validity is optional.
 * Successful import moves both roots. The array release callback must be
 * thread-safe: Metal may finish retaining its backing after a handle release.
 * Failure leaves roots and
 * out untouched; MA_ENOTSUP means the layout cannot be wrapped safely. */
ma_status ma_column_import_integer_nocopy(ma_context*, struct ArrowArray*, struct ArrowSchema*,
                                        const void* values_base, uint64_t values_capacity,
                                        const void* validity_base, uint64_t validity_capacity, ma_column** out);
void ma_column_retain(ma_column*);
void ma_column_release(ma_column*);
ma_status ma_column_get_info(const ma_column*, ma_column_info* out);
/* Retain the immutable values buffer of a plain non-null integer or floating
 * point column. Only a complete native-owned allocation with the exact logical
 * value span is eligible. MA_ENOTSUP for foreign backing, subspans, empty
 * columns without a payload, nulls, dictionaries, extensions or other types.
 * The buffer outlives the column and context handles. Release it with
 * ma_buffer_release. Any failure leaves *out unchanged. */
ma_status ma_column_get_values_buffer(const ma_column*, ma_buffer** out);
/* Both outputs must be zero initialized or released. Each success returns new
 * independent Arrow owners; array and schema can be moved/released separately.
 * They outlive every original column/context handle. Never free the consumer's
 * root struct in a release callback; only its producer-owned children/state.
 */
ma_status ma_column_export(const ma_column*, struct ArrowArray* out_array,
                           struct ArrowSchema* out_schema);
ma_status ma_column_export_schema(const ma_column*, struct ArrowSchema* out);

/* Construct a retained collection, preserving order/empty chunks. Schema is
 * borrowed only during this call and must exactly match every chunk, including
 * metadata. All chunks must belong to context. Zero chunks still have a schema.
 * The collection never concatenates payloads or unifies dictionaries.
 * At most MA_ARROW_MAX_CHUNKS chunks are admitted (including empty chunks).
 */
ma_status ma_chunked_create(ma_context*, const struct ArrowSchema*, ma_column* const* chunks,
                            int64_t num_chunks, ma_chunked_column** out);
void ma_chunked_retain(ma_chunked_column*);
void ma_chunked_release(ma_chunked_column*);
ma_status ma_chunked_get_info(const ma_chunked_column*, ma_chunked_info* out);
ma_status ma_chunked_get_chunk(const ma_chunked_column*, int64_t index, ma_column** out);
/* index in [0, num_chunks]; the last entry is the total row count. */
ma_status ma_chunked_chunk_offset(const ma_chunked_column*, int64_t index, int64_t* out);
ma_status ma_chunked_export_schema(const ma_chunked_column*, struct ArrowSchema* out);
/* Callbacks on one stream must be serialized by the caller. Independent
 * exported streams have independent cursors and may be consumed concurrently. */
ma_status ma_chunked_export_stream(const ma_chunked_column*, struct ArrowArrayStream* out);
/* Incrementally import caller-owned stream into a materialized collection,
 * chunk by chunk under ma_column_import's copy policy (own exports retained).
 * Caller retains/release()s the stream. Input advances on both success/failure;
 * never assume rewind. Independently returned schemas/arrays are always released.
 * max_chunks/max_rows and the context budget bound accumulated output. A single
 * producer batch can allocate before get_next returns; external headroom must
 * cover that producer. Failure publishes no partial collection.
 */
ma_status ma_chunked_import_stream(ma_context*, struct ArrowArrayStream*,
                                   const ma_arrow_import_options*, ma_chunked_column** out);

/* Schema-preserving selection. Outputs reuse the values schema exactly: format,
 * names, flags, binary metadata, children and dictionary types. Every layout
 * admitted by import is supported, recursively; selected rows keep their order.
 * Each output node's own null slots have zero fixed-width/Boolean payload and
 * empty variable-width segments; children under a null parent keep the selected
 * child slots (null when introduced by the selection). Dictionaries are retained
 * from the input, never copied or unified. All inputs must belong to context.
 * Invalid indices/selections are rejected before any output allocation.
 * Row-selection scratch is charged to context while the call runs; each output
 * array tree is then reserved atomically. Introducing a null into a root field
 * without ARROW_FLAG_NULLABLE returns MA_EINVAL; existing source nulls propagate.
 * CPU and AUTO select the native CPU path. GPU runs Metal kernels for null,
 * Boolean, fixed-width and struct trees (dictionary codes included) with results
 * equal to the CPU path, accounting and retained dictionaries included; it
 * returns MA_ENOTSUP for other layouts, non-Metal storage, 2^32 or more rows and
 * unaligned offsets. Index and selection data are checked on the GPU.
 */
/* Values for null_selection; passed as uint32_t so any caller value is defined. */
typedef enum ma_null_selection {
    MA_NULL_SELECTION_DROP = 0,     /* null selection rows produce no output row */
    MA_NULL_SELECTION_EMIT_NULL = 1 /* null selection rows produce a null row */
} ma_null_selection;
/* Indices are a non-dictionary signed/unsigned 8-64 bit integer column. Null
 * indices produce null rows; negative or out-of-range indices return MA_EINVAL.
 * 32-bit offsets that would overflow return MA_EOVERFLOW before allocation. */
ma_status ma_column_take(ma_context*, const ma_column* values, const ma_column* indices,
                         ma_execution, ma_column** out);
/* Selection is a Boolean column with exactly as many rows as values. */
ma_status ma_column_filter(ma_context*, const ma_column* values, const ma_column* selection,
                           uint32_t null_selection, ma_execution, ma_column** out);
/* Indices address logical rows across all value chunks. The output has one
 * chunk per indices chunk, including empty chunks. An output chunk drawing on
 * value chunks with different dictionaries returns MA_ENOTSUP unless those
 * dictionaries are byte-identical; unification is a separate operation.
 * Output chunks are admitted one at a time; failure publishes no partial result. */
ma_status ma_chunked_take(ma_context*, const ma_chunked_column* values,
                          const ma_chunked_column* indices, ma_execution,
                          ma_chunked_column** out);
/* Selection chunking may differ from values chunking. The output has one chunk
 * per values chunk, including empty results, and keeps that chunk's dictionary.
 * Output chunks are admitted one at a time; failure publishes no partial result. */
ma_status ma_chunked_filter(ma_context*, const ma_chunked_column* values,
                            const ma_chunked_column* selection, uint32_t null_selection,
                            ma_execution, ma_chunked_column** out);
/* Cardinality of a DROP-null filter. Count true, valid bits in a Boolean
 * selection and return zero for an empty collection. Only the mask is needed.
 * On failure the caller's scalar is untouched. */
ma_status ma_chunked_filter_count(ma_context*, const ma_chunked_column* selection,
                                  ma_execution, uint64_t* out);
/* Explicit coalescing: one owned chunk holding every row, in order. The copy
 * is reported through ma_column_info.copied_bytes; dictionaries follow the
 * ma_chunked_take rule. A zero-chunk collection yields one empty chunk. */
ma_status ma_chunked_combine(ma_context*, const ma_chunked_column* values, ma_execution,
                             ma_column** out);

/* A table is a struct-format root schema ("+s", carrying table metadata), one
 * retained chunked column per root field and an explicit row count. Column
 * chunk boundaries are independent. Aligned ranges are the nonempty intervals
 * between the union of all column chunk boundaries: each lies inside exactly
 * one chunk of every column. At most MA_ARROW_MAX_CHUNKS ranges are admitted;
 * the boundary list is a control allocation outside payload counters. */
typedef struct ma_table_info {
    uint32_t struct_size;
    uint32_t abi_version;
    int64_t num_rows;
    int64_t num_columns;
    int64_t num_ranges;
} ma_table_info;
/* Schema is borrowed for the call; its fields must exactly match the columns,
 * in order. Every column needs num_rows rows; with zero columns, num_rows alone
 * defines the rows. Columns must belong to context and are retained. */
ma_status ma_table_create(ma_context*, const struct ArrowSchema* schema,
                          ma_chunked_column* const* columns, int64_t num_columns,
                          int64_t num_rows, ma_table** out);
void ma_table_retain(ma_table*);
void ma_table_release(ma_table*);
ma_status ma_table_get_info(const ma_table*, ma_table_info* out);
/* Returns a new reference to the table's own column handle. */
ma_status ma_table_get_column(const ma_table*, int64_t index, ma_chunked_column** out);
ma_status ma_table_export_schema(const ma_table*, struct ArrowSchema* out);
/* Aligned range index covers rows [*start, *start + *length). chunks and
 * chunk_offsets are NULL or hold num_columns entries: the chunk of each column
 * containing the range and the range's first row within that chunk. */
ma_status ma_table_get_range(const ma_table*, int64_t index, int64_t* start, int64_t* length,
                             int64_t* chunks, int64_t* chunk_offsets);
/* One record batch per aligned range, without copying: each batch child is an
 * Arrow C offset view of an existing chunk and shares its buffers. Empty ranges
 * are never emitted, so a zero-row table yields only end of stream. Batches and
 * the stream outlive the table; serialize callbacks on one stream. */
ma_status ma_table_export_stream(const ma_table*, struct ArrowArrayStream* out);
/* Import a record batch stream (struct schema, batches without null rows) with
 * ma_column_import's per-chunk copy policy.
 * Columns are chunked by batch. Stream ownership/limits follow
 * ma_chunked_import_stream. */
ma_status ma_table_import_stream(ma_context*, struct ArrowArrayStream*,
                                 const ma_arrow_import_options*, ma_table** out);
/* Table selection applies the chunked rules to every column. Take output has one
 * chunk per indices chunk in every column; filter output keeps each column's own
 * chunks. A null index or emitted null adds a null to every column, so it
 * returns MA_EINVAL if any field lacks ARROW_FLAG_NULLABLE. Failure in any
 * column publishes no table. */
ma_status ma_table_take(ma_context*, const ma_table*, const ma_chunked_column* indices,
                        ma_execution, ma_table** out);
ma_status ma_table_filter(ma_context*, const ma_table*, const ma_chunked_column* selection,
                          uint32_t null_selection, ma_execution, ma_table** out);
/* Compare a plain 8/16/32/64-bit integer field with a scalar, dropping null
 * predicate rows. Output order, schema and per-column chunking follow filter.
 * scalar_bits is the in-range scalar widened to uint64_t (signed negatives
 * are sign-extended). An invalid index or scalar returns MA_EINVAL; unknown
 * options or an unsupported predicate type return MA_ENOTSUP. Forced GPU uses the same
 * payload layouts and row limits as ma_table_filter. */
typedef struct ma_predicate_options {
    uint32_t struct_size;
    uint32_t abi_version;   /* MA_ARROW_ABI_VERSION */
    uint32_t op;            /* ma_compare_op */
    uint32_t flags;         /* zero */
    uint64_t scalar_bits;
    uint64_t reserved[2];   /* zero */
} ma_predicate_options;
ma_status ma_table_filter_where(ma_context*, const ma_table*, int64_t column,
                                const ma_predicate_options*, ma_execution, ma_table** out);

/* For each int64 probe key return its matching build row, in probe order.
 * Null matches null. The entire build column must be unique (including null)
 * even for an empty probe; duplicates return MA_ENOTSUP. An unmatched row
 * has a null validity bit and -1 in its int64 value slot. The GPU supports
 * fewer than 2^32 rows per side. Checking uniqueness needs budgeted scratch. */
ma_status ma_chunked_left_lookup_i64(ma_context*, const ma_chunked_column* probe,
                                     const ma_chunked_column* build, ma_execution, ma_column** out);

/* Dense-domain int32 version of the unique lookup, with the same nullable
 * int64 positions and null-key equality. All non-null build keys must be in
 * [0, cardinality); probes outside it are unmatched. cardinality must be
 * positive and at most 2*build_rows+1. Unsupported domains, including a build
 * key outside the declared range, return MA_ENOTSUP without output. Both
 * routes require fewer than 2^32 rows per side and check all build keys,
 * even with no probe rows. Duplicate build keys also return MA_ENOTSUP. */
ma_status ma_chunked_left_lookup_i32(ma_context*, const ma_chunked_column* probe,
                                     const ma_chunked_column* build, uint32_t cardinality,
                                     ma_execution, ma_column** out);

/* Stable unique-right inner join with a fused fixed-width payload gather.
 * Keys obey the int32 lookup contract above, including null-key equality and
 * full-build uniqueness checks when probe is empty. Each payload has the row
 * count of probe (side 0) or build (side 1). Payloads must be plain, non-null
 * fixed-width arrays of 1, 2, 4 or 8 bytes; floating payload bits are preserved.
 * At most 32 payloads are accepted, in output order. The result has one owned
 * chunk per field with the payload's schema, and follows original probe order.
 * Only MA_EXECUTION_GPU is supported. Unsupported payloads/routes return
 * MA_ENOTSUP; malformed pointers, side values or row counts return MA_EINVAL.
 * Failure publishes no output. All inputs must remain alive for the call. */
ma_status ma_chunked_inner_gather_i32(ma_context*, const ma_chunked_column* probe,
                                      const ma_chunked_column* build, uint32_t cardinality,
                                      const ma_chunked_column* const* payloads, const uint32_t* sides,
                                      uint32_t num_payloads, ma_execution, ma_table** out);

/* Writable ownership variant of the same fused inner join. The GPU finishes
 * before return. out_buffers has num_payloads writable slots; success gives
 * each slot one independent retained lease and sets out_rows. Failure leaves
 * every slot and out_rows unchanged. These output locations must not overlap.
 * A zero-payload join permits NULL slots.
 * Each lease owns a distinct result allocation, never published through the
 * immutable column/Arrow APIs, and pins its context and budget until release.
 * Consumers may read/write the returned logical bytes while retaining a lease;
 * they must synchronize their own access. Keeping one column does not retain
 * other output columns. Retain/release are thread-safe. Inherited leases are
 * unusable after fork (including release), like all other native handles.
 * No schema is exported: physical types and widths are those of the payloads.
 * Empty columns have a valid lease with a NULL data pointer and zero bytes.
 * No lease may be cast to an immutable ma_buffer or ma_column handle. */
ma_status ma_chunked_inner_gather_i32_writable(ma_context*, const ma_chunked_column* probe,
                                               const ma_chunked_column* build, uint32_t cardinality,
                                               const ma_chunked_column* const* payloads, const uint32_t* sides,
                                               uint32_t num_payloads, ma_execution, uint64_t* out_rows,
                                               ma_writable_buffer** out_buffers);
void ma_writable_buffer_retain(ma_writable_buffer*);
void ma_writable_buffer_release(ma_writable_buffer*);
/* Both outputs are required, must not overlap and are unchanged on failure. The pointer is valid
 * until the last retained lease is released, even after the caller releases
 * its original context and inputs. Padding beyond bytes must not be accessed. */
ma_status ma_writable_buffer_data(const ma_writable_buffer*, void** data, uint64_t* bytes);

/* Unique left lookup with one int64 payload aligned by row to build. Returns
 * an unnamed nullable int64 column in probe order. Unmatched rows and null
 * payloads produce nulls. The same full-build uniqueness and null-key rules
 * apply as for ma_chunked_left_lookup_i64. Output is published on success. */
ma_status ma_chunked_left_gather_i64(ma_context*, const ma_chunked_column* probe,
                                     const ma_chunked_column* build, const ma_chunked_column* payload,
                                     ma_execution, ma_column** out);

typedef struct ma_group_sum_options {
    uint32_t struct_size;
    uint32_t abi_version;    /* MA_ARROW_ABI_VERSION */
    uint32_t overflow_mode;  /* ma_overflow_mode */
    uint32_t flags;          /* zero */
    uint64_t reserved[2];    /* zero */
} ma_group_sum_options;
/* Equal-length int64 inputs, independently chunked. Emit one non-null key
 * and sum in first-observed order, dropping null keys and skipping null
 * values. An observed all-null group sums to zero. CHECKED tests the final
 * mathematical sum for int64 overflow; WRAP returns its low 64 bits. Both
 * output locations must be distinct and are written only on success.
 * Group discovery needs budgeted scratch and can return MA_EOOM before
 * an overflow is known. The GPU supports fewer than 2^32 input rows. */
ma_status ma_chunked_group_sum_i64(ma_context*, const ma_chunked_column* keys,
                                   const ma_chunked_column* values, const ma_group_sum_options*,
                                   ma_execution, ma_column** group_keys, ma_column** sums);

/* Group two categorical code columns and sum signed int32 values without
 * materializing a composite key. The inputs have equal lengths and independent
 * chunk boundaries. Each key uses plain int8, int16 or int32 codes. The
 * payload is plain int32. Each code column must use
 * one consistent dictionary across its chunks. card0 and card1 are positive
 * and their product is at most MA_GROUP_CODES2_MAX_PAIRS. Both routes support
 * fewer than 2^32 rows, so every signed int32 sum fits int64 exactly.
 * A non-null code outside [0, cardinality) is MA_EINVAL, even if its partner
 * is null. Rows with a null key are dropped and null values are skipped.
 * A group with only null values sums to zero. The outputs are the observed
 * code pairs in their input types and first-occurrence order, and their
 * non-null int64 sums.
 * Output locations must be distinct; failure publishes none of them.
 * Unsupported types, cardinalities or row counts return MA_ENOTSUP. */
#define MA_GROUP_CODES2_MAX_PAIRS 65536u
ma_status ma_chunked_group_sum_codes2_i32(ma_context*, const ma_chunked_column* key0,
                                         const ma_chunked_column* key1, const ma_chunked_column* values,
                                         uint32_t card0, uint32_t card1, ma_execution,
                                         ma_column** group_key0, ma_column** group_key1, ma_column** sums);

/* Sum int32 values by a single bounded signed int8/int16/int32 code. Emit
 * observed non-null keys in first-appearance order, in the input key width,
 * and their exact int64 sums. Null values contribute zero. Every non-null
 * code must be in [0, cardinality), even beside a null value (MA_EINVAL).
 * Chunks may be independent. Supports 1..256 categories and fewer than 2^32
 * rows. Publish both distinct output locations only on success. */
#define MA_GROUP_CODE_MAX_GROUPS 256u
ma_status ma_chunked_group_sum_codes_i32(ma_context*, const ma_chunked_column* keys,
                                        const ma_chunked_column* values, uint32_t cardinality, ma_execution,
                                        ma_column** group_keys, ma_column** sums);

/* Return the zero-based uint64 positions of up to two rows per observed key.
 * Groups appear in ascending key order. Within a group, larger values win
 * and ties keep earlier rows. Signed zeros tie, and infinities participate.
 * Skip null keys, null values and NaNs. Every non-null key must be in
 * [0, cardinality), including keys paired with a null or NaN (MA_EINVAL).
 * The independently chunked inputs must have equal lengths, with plain
 * int32 keys and binary64 values. Both routes support fewer than 2^32 rows
 * and cardinality from 1 through MA_GROUP_TOP2_MAX_GROUPS (inclusive).
 * Unsupported types, cardinalities or row counts return MA_ENOTSUP.
 * Scratch is charged to the context budget. Publish the output only on success. */
#define MA_GROUP_TOP2_MAX_GROUPS 1048576u
ma_status ma_chunked_group_top2_positions_f64(ma_context*, const ma_chunked_column* keys,
                                             const ma_chunked_column* values, uint32_t cardinality,
                                             ma_execution, ma_column** positions);

/* For each observed non-null key, subtract min(min_values) from max(max_values)
 * in int64. Ignore nulls independently in the two value columns. Emit a null
 * difference when either column has no valid value for the group. Outputs are
 * the ascending observed int32 keys and their nullable int64 differences.
 * All three inputs must be plain int32, equally long and independently chunked.
 * A non-null key outside [0, cardinality) returns MA_EINVAL, including rows
 * with two missing values. Both routes support fewer than 2^32 rows and
 * cardinality from 1 through MA_GROUP_MAX_MINUS_MIN_MAX_GROUPS, inclusive.
 * Unsupported types, cardinalities and row counts return MA_ENOTSUP.
 * Scratch is charged to the context. Output locations must be distinct and
 * are written only on success. */
#define MA_GROUP_MAX_MINUS_MIN_MAX_GROUPS 1048576u
ma_status ma_chunked_group_max_minus_min_i32(ma_context*, const ma_chunked_column* keys,
                                            const ma_chunked_column* max_values, const ma_chunked_column* min_values,
                                            uint32_t cardinality, ma_execution,
                                            ma_column** group_keys, ma_column** differences);

/* Count valid key rows satisfying the same integer comparison. Only the key
 * column is needed; empty inputs return zero. Output is published on success.
 * The forced GPU route supports fewer than 2^32 rows. */
ma_status ma_chunked_count_where(ma_context*, const ma_chunked_column* key,
                                 const ma_predicate_options*, ma_execution, uint64_t* out);
/* Count multiple predicates on the same key in one pass. predicates points
 * to num_predicates individually versioned options, and out to that many
 * uint64_t slots in the same order. Both arrays may be NULL when the count
 * is zero. Larger batches return MA_ENOTSUP. No counts are written on error. */
#define MA_COUNT_WHERE_MAX_PREDICATES 1024u
ma_status ma_chunked_count_where_many(ma_context*, const ma_chunked_column* key,
                                      const ma_predicate_options* const* predicates, int64_t num_predicates,
                                      ma_execution, uint64_t* out);
/* Explicitly coalesce every column into one chunk, reporting each copy. */
ma_status ma_table_combine(ma_context*, const ma_table*, ma_execution, ma_table** out);

/* Stable sort_indices, pinned to PyArrow 20's comparator. The result is a
 * non-nullable uint64 column of logical row positions; equal keys keep input
 * order. Null placement is independent of direction, and NaN always sits
 * between nulls and values; -0 and +0 tie. Strings and binaries compare
 * bytewise (shorter prefix first). Dictionary keys sort by value: entries are
 * ranked ascending with NaN above every value, then ranks follow the order.
 * Chunks with different dictionaries are ranked together. Integer, Boolean,
 * float32/64, decimal and temporal keys (not intervals) use a stable LSD radix
 * sort of byte-normalized records; variable-width and fixed binary keys use a
 * stable merge sort. Float16, nested, union and extension-typed keys return
 * MA_ENOTSUP. Scratch is charged to context while the call runs. CPU and AUTO
 * run natively. GPU sorts numeric, temporal, decimal, Boolean, dictionary and
 * null keys with Metal kernels and CPU-equal results; string and binary keys,
 * fixed-size included, return MA_ENOTSUP there. order takes ma_sort_order
 * (ma_runtime.h) and null_placement the enum below. */
typedef enum ma_null_placement { MA_NULLS_AT_END = 0, MA_NULLS_AT_START = 1 } ma_null_placement;
ma_status ma_column_sort_indices(ma_context*, const ma_column*, uint32_t order,
                                 uint32_t null_placement, ma_execution, ma_column** out);
ma_status ma_chunked_sort_indices(ma_context*, const ma_chunked_column*, uint32_t order,
                                  uint32_t null_placement, ma_execution, ma_column** out);
/* Lexicographic by keys, first most significant; one null placement for all. */
typedef struct ma_sort_key {
    int64_t column;  /* table column index */
    uint32_t order;  /* MA_SORT_ASCENDING or MA_SORT_DESCENDING */
    uint32_t reserved; /* zero */
} ma_sort_key;
ma_status ma_table_sort_indices(ma_context*, const ma_table*, const ma_sort_key* keys, int64_t num_keys,
                                uint32_t null_placement, ma_execution, ma_column** out);
/* Inverse permutation of an integer index column (signed/unsigned 8-64 bit,
 * non-dictionary): out[indices[i]] = i, typed like indices, one row per index
 * row. Null indices are skipped and unwritten rows are null. A negative,
 * out-of-range or repeated index returns MA_EINVAL before output allocation;
 * PyArrow 20 lets the last duplicate win instead. A type too narrow for the
 * positions returns MA_EOVERFLOW. Chunked indices give global positions. GPU
 * execution needs Metal storage and returns the CPU's results and errors. */
ma_status ma_column_invert_permutation(ma_context*, const ma_column* indices, ma_execution,
                                       ma_column** out);
ma_status ma_chunked_invert_permutation(ma_context*, const ma_chunked_column* indices, ma_execution,
                                        ma_column** out);

/* Factorization and dictionary encoding group rows by sorting, not hashing,
 * so no fingerprint or hash-table cardinality cap applies. Rows share a code
 * when every key value is equal. Equality is storage identity, as in PyArrow
 * 20 hashing (-0 and +0 differ, so do NaN payloads), except float keys under
 * MA_FLOAT_EQUIVALENCE_NUMERIC: -0 equals +0 and every NaN is missing, as for
 * pandas numpy floats. MA_FACTORIZE_FIRST numbers values by first occurrence,
 * globally across chunks. MA_FACTORIZE_SORTED follows the sort_indices
 * comparator ascending, NaN then missing last; distinct values that tie under
 * it (signed zeros, NaN payloads) keep first-occurrence order. Missing rows get
 * a null code (MASK), -1 (SENTINEL), or form one more value (ENCODE).
 * Keys may be integer, Boolean, float32/64, decimal, temporal, interval (first
 * order only), string, binary, fixed binary or null-typed. Dictionary keys must
 * be decoded first (unification is separate); float16, nested and extension
 * keys return MA_ENOTSUP. All checks precede any reservation; scratch is
 * charged to context while the call runs. GPU returns MA_ENOTSUP. */
typedef enum ma_factorize_order { MA_FACTORIZE_FIRST = 0, MA_FACTORIZE_SORTED = 1 } ma_factorize_order;
typedef enum ma_factorize_nulls {
    MA_FACTORIZE_NULLS_MASK = 0, MA_FACTORIZE_NULLS_SENTINEL = 1, MA_FACTORIZE_NULLS_ENCODE = 2
} ma_factorize_nulls;
typedef enum ma_float_equivalence {
    MA_FLOAT_EQUIVALENCE_BITWISE = 0, MA_FLOAT_EQUIVALENCE_NUMERIC = 1
} ma_float_equivalence;
typedef struct ma_factorize_options {
    uint32_t struct_size;
    uint32_t abi_version;       /* MA_ARROW_ABI_VERSION */
    uint32_t order;             /* ma_factorize_order */
    uint32_t null_policy;       /* ma_factorize_nulls */
    uint32_t float_equivalence; /* ma_float_equivalence */
    uint32_t flags;             /* zero */
    uint64_t reserved[2];       /* zero */
} ma_factorize_options;
/* NULL options: FIRST, MASK and BITWISE, the PyArrow dictionary_encode defaults. */
typedef struct ma_factorize_result {
    ma_column* codes;           /* int64 code per row; null (MASK) or -1 (SENTINEL) if missing */
    ma_column* uniques;         /* one row per code, in code order, keeping the key's field */
    ma_column* representatives; /* uint64 first-occurrence row of each unique, in code order */
    int64_t num_uniques;
} ma_factorize_result;
ma_status ma_column_factorize(ma_context*, const ma_column*, const ma_factorize_options*, ma_execution,
                              ma_factorize_result* out);
/* Codes and representatives are global row positions. A collection of two
 * columns' chunks factorizes them jointly, as for graph endpoint IDs. */
ma_status ma_chunked_factorize(ma_context*, const ma_chunked_column*, const ma_factorize_options*,
                               ma_execution, ma_factorize_result* out);
/* Groups rows by every listed column (distinct, at least one); a row is missing
 * when any of its keys is. Uniques is a table of the listed fields, with no
 * root metadata. */
typedef struct ma_table_factorize_result {
    ma_column* codes;
    ma_table* uniques;
    ma_column* representatives;
    int64_t num_uniques;
} ma_table_factorize_result;
ma_status ma_table_factorize(ma_context*, const ma_table*, const int64_t* columns, int64_t num_columns,
                             const ma_factorize_options*, ma_execution, ma_table_factorize_result* out);
/* PyArrow dictionary_encode: int32 indices into a dictionary of the uniques,
 * under MASK or ENCODE (SENTINEL returns MA_EINVAL). The field keeps its name,
 * flags and metadata; the dictionary value field is anonymous and nullable.
 * Pinned to PyArrow 20, a non-empty null-typed input gets a one-entry null
 * dictionary even under MASK. More than INT32_MAX entries return MA_EOVERFLOW
 * before output allocation. An already dictionary-encoded input is returned
 * unchanged under FIRST, as by PyArrow; SORTED re-encoding returns MA_ENOTSUP. */
ma_status ma_column_dictionary_encode(ma_context*, const ma_column*, const ma_factorize_options*,
                                      ma_execution, ma_column** out);
/* One output chunk per input chunk, including empty chunks, all sharing one
 * dictionary built across every chunk. PyArrow 20 drops empty chunks. */
ma_status ma_chunked_dictionary_encode(ma_context*, const ma_chunked_column*, const ma_factorize_options*,
                                       ma_execution, ma_chunked_column** out);
/* Encodes the listed columns (distinct, at least one); other columns are shared. */
ma_status ma_table_dictionary_encode(ma_context*, const ma_table*, const int64_t* columns, int64_t num_columns,
                                     const ma_factorize_options*, ma_execution, ma_table** out);
/* Decode to the dictionary's value type: a take of each chunk's own dictionary
 * by its indices. The field keeps its name and nullability, and both its own
 * metadata and the value type's (such as extension metadata). Non-dictionary
 * input returns MA_EINVAL. */
ma_status ma_column_dictionary_decode(ma_context*, const ma_column*, ma_execution, ma_column** out);
ma_status ma_chunked_dictionary_decode(ma_context*, const ma_chunked_column*, ma_execution,
                                       ma_chunked_column** out);
ma_status ma_table_dictionary_decode(ma_context*, const ma_table*, const int64_t* columns, int64_t num_columns,
                                     ma_execution, ma_table** out);

#ifdef __cplusplus
}
#endif
#endif
