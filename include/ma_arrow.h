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
/* Same import contract. MA_EXECUTION_GPU allows a dedicated host copy policy
 * for plain integer values destined for Metal storage. */
ma_status ma_column_import_for_execution(ma_context*, struct ArrowArray*, struct ArrowSchema*,
                                         const ma_arrow_import_options*, ma_execution, ma_column** out);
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
/* Same ownership and validation rules. MA_EXECUTION_GPU also permits a
 * best-effort residency request for the imported pages during preparation. */
ma_status ma_column_import_integer_nocopy_for_execution(ma_context*, struct ArrowArray*, struct ArrowSchema*,
                                        const void* values_base, uint64_t values_capacity,
                                        const void* validity_base, uint64_t validity_capacity,
                                        ma_execution, ma_column** out);
/* Strict Metal no-copy import for plain fixed-width and Boolean columns
 * (non-dictionary, non-extension). Same immutable-owner witness contract as
 * ma_column_import_integer_nocopy: neither writeable=False views nor POSIX
 * MAP_PRIVATE mappings alone prove immutability; the producer witness covering
 * the complete page-rounded span in one readable VM region is mandatory.
 * FixedSizeBinary requires alignment 1; other fixed types require natural
 * element alignment. Boolean values require offset % 8 == 0 and zero unused
 * trailing bits. */
ma_status ma_column_import_fixed_nocopy(ma_context*, struct ArrowArray*, struct ArrowSchema*,
                                        const void* values_base, uint64_t values_capacity,
                                        const void* validity_base, uint64_t validity_capacity, ma_column** out);
/* Same ownership and validation rules. MA_EXECUTION_GPU also permits a
 * best-effort residency request bounded by the runtime slot and byte caps. */
ma_status ma_column_import_fixed_nocopy_for_execution(ma_context*, struct ArrowArray*, struct ArrowSchema*,
                                        const void* values_base, uint64_t values_capacity,
                                        const void* validity_base, uint64_t validity_capacity,
                                        ma_execution, ma_column** out);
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

/* Count valid key rows satisfying the same integer comparison. Only the key
 * column is needed; empty inputs return zero. Output is published on success.
 * The forced GPU route supports fewer than 2^32 rows. */
ma_status ma_chunked_count_where(ma_context*, const ma_chunked_column* key,
                                 const ma_predicate_options*, ma_execution, uint64_t* out);

/* Fused ingestion (ADR 0022): synchronous host routes that compute from
 * caller memory what the matching route would compute from a fresh snapshot
 * of the same bytes, without importing one. Every referenced byte must be
 * readable and stable until the synchronous return, as for
 * ma_buffer_copy_from_host. Nothing of an input is retained, wrapped or
 * cached. Outputs are owned buffers of the context, published on success.
 * values holds length * byte_width bytes (widths 1, 2, 4 and 8; floats 4 and
 * 8). validity, when not NULL, is an LSB-first bitmap whose bit
 * validity_bit_offset belongs to row zero. The count, select, filter, and
 * running sum run on the host under CPU and AUTO and return MA_ENOTSUP under
 * GPU. See ma_host_rank for rank's execution modes. */
typedef enum ma_host_class { MA_HOST_SIGNED = 0, MA_HOST_UNSIGNED = 1, MA_HOST_FLOAT = 2 } ma_host_class;
typedef struct ma_host_view {
    uint32_t struct_size;
    uint32_t abi_version;         /* MA_ARROW_ABI_VERSION */
    const void* values;
    const void* validity;
    uint64_t validity_bit_offset;
    uint64_t length;              /* rows */
    uint32_t byte_width;
    uint32_t value_class;         /* ma_host_class */
    uint64_t reserved;            /* zero */
} ma_host_view;
/* Count the valid key rows that satisfy an integer comparison: the operators,
 * scalar rule and result of ma_chunked_count_where. The key is read once. */
ma_status ma_host_count_where(ma_context*, const ma_host_view* key, const ma_predicate_options*,
                              ma_execution, uint64_t* out);
/* out[i] = when_true[i] where key[i] satisfies the comparison, else
 * when_false[i], with exact bits. The views share one length and the two
 * value views one width; out holds length * width bytes. No view may carry
 * validity (MA_ENOTSUP). Each input is read once. */
ma_status ma_host_select_where(ma_context*, const ma_host_view* key, const ma_host_view* when_true,
                               const ma_host_view* when_false, const ma_predicate_options*,
                               ma_execution, ma_buffer** out);
/* The rows whose key is valid and satisfies the comparison, from each of
 * num_columns columns of the key's length, in input order with exact bits.
 * out_columns receives num_columns buffers of *out_rows * width bytes and is
 * unchanged on failure. Columns may not carry validity (MA_ENOTSUP); the key
 * may. The comparison reads the key once. Columns are read once as payload,
 * so a key that is also listed as a column is read twice. Scratch is one bit
 * per row, rounded up to whole 64-bit words. At least one column is required. */
ma_status ma_host_filter_where(ma_context*, const ma_host_view* key, const ma_host_view* columns,
                               uint64_t num_columns, const ma_predicate_options*, ma_execution,
                               ma_buffer** out_columns, uint64_t* out_rows);
/* Inclusive running sums of 4- or 8-byte integers in their own width, without
 * validity. The input is read twice: once for the totals of its pieces and
 * once for the sums. */
typedef struct ma_host_scan_options {
    uint32_t struct_size;
    uint32_t abi_version;   /* MA_ARROW_ABI_VERSION */
    uint32_t overflow;      /* ma_overflow_mode; MA_OVERFLOW_WRAP only */
    uint32_t flags;         /* zero */
    uint64_t reserved[2];   /* zero */
} ma_host_scan_options;
ma_status ma_host_cum_sum(ma_context*, const ma_host_view* values, const ma_host_scan_options*,
                          ma_execution, ma_buffer** out);
/* Ascending ranks of integer keys without validity, as Polars' Series.rank
 * assigns them. MIN, MAX, DENSE and ORDINAL give length uint32 values and
 * AVERAGE length float64 values. Equal keys share a rank except under
 * ORDINAL, which ranks them in row order. length must be below 2^32 - 1.
 * Keys spanning at most 65536 values are counted on the host. Other keys are
 * sorted. Under AUTO and CPU the host sorts them itself, in buckets that fit
 * a core's cache. Keys spread too unevenly for that, and all keys under
 * MA_EXECUTION_GPU, are sorted with ma_cpu_sort_pairs,
 * ma_cpu_invert_permutation and ma_cpu_gather: on the GPU under GPU, and
 * under AUTO in a Metal-storage context (falling back to the CPU on
 * MA_ENOTSUP), and on the CPU otherwise. The keys are read up to four times
 * and the keys of rows that tie on their leading bits once more; a caller
 * that writes to them meanwhile may get MA_EINVAL. Scratch is charged while
 * the call runs. */
typedef enum ma_rank_method {
    MA_RANK_AVERAGE = 0, MA_RANK_MIN = 1, MA_RANK_MAX = 2, MA_RANK_DENSE = 3, MA_RANK_ORDINAL = 4
} ma_rank_method;
typedef struct ma_host_rank_options {
    uint32_t struct_size;
    uint32_t abi_version;   /* MA_ARROW_ABI_VERSION */
    uint32_t method;        /* ma_rank_method */
    uint32_t flags;         /* zero */
    uint64_t reserved[2];   /* zero */
} ma_host_rank_options;
ma_status ma_host_rank(ma_context*, const ma_host_view* keys, const ma_host_rank_options*,
                       ma_execution, ma_buffer** out);
/* Explicitly coalesce every column into one chunk, reporting each copy. */
ma_status ma_table_combine(ma_context*, const ma_table*, ma_execution, ma_table** out);

/* Private, mutable native output lease for zero-copy consumers (e.g. NumPy/pandas).
 * Each lease owns a distinct completed allocation, never published through the
 * immutable column/Arrow APIs, and pins its context and budget until release.
 * Retain/release are thread-safe. Inherited leases are unusable after fork.
 * Empty columns have a valid lease with a NULL data pointer and zero bytes. */
void ma_writable_buffer_retain(ma_writable_buffer*);
void ma_writable_buffer_release(ma_writable_buffer*);
/* Both outputs are required, must not overlap and are unchanged on failure. The pointer is valid
 * until the last retained lease is released, even after the caller releases
 * its original context and inputs. Padding beyond bytes must not be accessed. */
ma_status ma_writable_buffer_data(const ma_writable_buffer*, void** data, uint64_t* bytes);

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

/* Vectorized column projection and expression filtering over a flat DAG of
 * expression nodes. Every child index (lhs, rhs, and scalar_bits for IF_ELSE)
 * must reference an earlier node (< node index), except MA_EXPR_COLUMN where
 * lhs names an input column in [0, num_columns) and rhs is -1. Unused lhs/rhs
 * fields must be -1; scalar_bits is zero except on SCALAR_* literal nodes
 * (SCALAR_BOOL requires 0 or 1) and MA_EXPR_IF_ELSE (where scalar_bits holds
 * the else-branch node index). Active DAG nodes evaluate eagerly per row; use
 * MA_OVERFLOW_WRAP when guarding integer division with IF_ELSE or COALESCE.
 * Output names in ma_table_project must be non-NULL and distinct; root schema
 * metadata is preserved. Null inputs propagate per row except MA_EXPR_IS_NULL
 * and MA_EXPR_IS_VALID (always non-null bool), Three-Valued Kleene MA_EXPR_AND
 * and MA_EXPR_OR, MA_EXPR_IF_ELSE (null when condition or selected branch is
 * null), and MA_EXPR_COALESCE (first valid operand). Integer arithmetic and
 * integer casts honor overflow_mode; division by zero returns MA_EINVAL in
 * CHECKED mode and emits null in WRAP mode. */
typedef enum ma_expr_op {
    MA_EXPR_COLUMN = 0,
    MA_EXPR_SCALAR_INT64 = 1,
    MA_EXPR_SCALAR_FLOAT64 = 2,
    MA_EXPR_NEG = 3,
    MA_EXPR_NOT = 4,
    MA_EXPR_IS_NULL = 5,
    MA_EXPR_CAST_INT64 = 6,
    MA_EXPR_CAST_FLOAT64 = 7,
    MA_EXPR_ADD = 8,
    MA_EXPR_SUB = 9,
    MA_EXPR_MUL = 10,
    MA_EXPR_DIV = 11,
    MA_EXPR_EQ = 12,
    MA_EXPR_NE = 13,
    MA_EXPR_LT = 14,
    MA_EXPR_LE = 15,
    MA_EXPR_GT = 16,
    MA_EXPR_GE = 17,
    MA_EXPR_AND = 18,
    MA_EXPR_OR = 19,
    MA_EXPR_SCALAR_BOOL = 20,
    MA_EXPR_IS_VALID = 21,
    MA_EXPR_CAST_BOOL = 22,
    MA_EXPR_CAST_INT32 = 23,
    MA_EXPR_CAST_FLOAT32 = 24,
    MA_EXPR_IF_ELSE = 25,
    MA_EXPR_COALESCE = 26
} ma_expr_op;
typedef struct ma_expr_node {
    uint32_t struct_size;
    uint32_t abi_version; /* MA_ARROW_ABI_VERSION */
    uint32_t op;          /* ma_expr_op */
    uint32_t flags;       /* zero */
    int64_t lhs;          /* input column index or left/condition child node, else -1 */
    int64_t rhs;          /* right/then child node, else -1 */
    uint64_t scalar_bits; /* literal bits for SCALAR_* ops, else-node index for IF_ELSE, else zero */
    uint64_t reserved[2]; /* zero */
} ma_expr_node;
typedef struct ma_project_options {
    uint32_t struct_size;
    uint32_t abi_version;   /* MA_ARROW_ABI_VERSION */
    uint32_t overflow_mode; /* ma_overflow_mode */
    uint32_t flags;         /* zero */
    uint64_t reserved[2];   /* zero */
} ma_project_options;
ma_status ma_table_project(ma_context*, const ma_table*, const ma_expr_node* nodes, int64_t num_nodes,
                           const int64_t* output_nodes, const char* const* output_names,
                           int64_t num_outputs, const ma_project_options*, ma_execution, ma_table** out);
/* Filter a table by a Boolean expression node in nodes[predicate_node] without
 * materializing an intermediate mask column on GPU. Output order, schema,
 * null_selection rules and per-column chunking match ma_table_filter. */
ma_status ma_table_filter_expr(ma_context*, const ma_table*, const ma_expr_node* nodes, int64_t num_nodes,
                               int64_t predicate_node, uint32_t null_selection, const ma_project_options*,
                               ma_execution, ma_table** out);
/* Count rows where nodes[predicate_node] evaluates to valid true, dropping null
 * predicate results. Empty tables return zero. */
ma_status ma_table_count_expr(ma_context*, const ma_table*, const ma_expr_node* nodes, int64_t num_nodes,
                              int64_t predicate_node, const ma_project_options*, ma_execution, uint64_t* out);

/* Shared group/order flags for ma_table_top_k and ma_table_group_aggregate.
 * MA_GROUP_RELAXED_FP and MA_GROUP_UNORDERED_FP require
 * ma_group_aggregate_options.abi_version == 2 (ADR 0023). */
enum {
    MA_GROUP_DROP_NULL_KEYS = 1u,
    MA_TOP_K_DROP_NULL_ORDER = 2u,
    MA_GROUP_RELAXED_FP = 1u << 2,
    MA_GROUP_UNORDERED_FP = 1u << 3
};

/* Global (num_group_keys == 0) or grouped (num_group_keys >= 1) stable Top-K
 * selection ordered by order_keys (at least one). Ties preserve input row
 * order. When MA_GROUP_DROP_NULL_KEYS is set, rows with any null group key
 * (or NaN float key under MA_FLOAT_EQUIVALENCE_NUMERIC) are excluded. When
 * MA_TOP_K_DROP_NULL_ORDER is set, rows with any null order key (or NaN float
 * order key under MA_FLOAT_EQUIVALENCE_NUMERIC) are excluded before ranking.
 * When max_cardinality > 0 with a single non-dictionary integer group key,
 * valid keys must lie in [0, max_cardinality) (else MA_EINVAL). */
typedef struct ma_top_k_options {
    uint32_t struct_size;
    uint32_t abi_version;       /* MA_ARROW_ABI_VERSION */
    uint32_t group_order;       /* ma_factorize_order */
    uint32_t null_placement;    /* ma_null_placement */
    uint32_t float_equivalence; /* ma_float_equivalence */
    uint32_t flags;             /* subset of MA_GROUP_DROP_NULL_KEYS | MA_TOP_K_DROP_NULL_ORDER */
    int64_t k;                  /* >= 0 */
    uint64_t max_cardinality;   /* 0 for unbounded, or explicit [0, max_cardinality) domain */
    uint64_t reserved[2];       /* zero */
} ma_top_k_options;
ma_status ma_table_top_k(ma_context*, const ma_table*, const int64_t* group_keys, int64_t num_group_keys,
                         const ma_sort_key* order_keys, int64_t num_order_keys,
                         const ma_top_k_options*, ma_execution, ma_table** out);

/* GPU-only filter -> left lookup -> grouped statistics. All four inputs are
 * independently chunked, nullable, plain int64 columns in the given context.
 * fact_keys and amount must have equal length, as must dim_keys and region.
 * Both the fact and dimension lengths must be fewer than 2^32 rows.
 * Keep fact rows with a non-null amount strictly greater than threshold, then
 * look up their fact key in dim_keys. Null keys never match. Every non-null
 * dimension key must be unique, including keys unused by the surviving facts:
 * duplicates return MA_ENOTSUP. Repeated null dimension keys are allowed.
 * Group by the looked-up region in first-surviving-fact order. Unmatched rows
 * and matched null regions share one null group. Return int64 region,
 * uint32 row count, uint32 non-null amount count, and int64 amount sum (wrap
 * modulo 2^64). No qualifying rows yields four typed, empty columns.
 * All four output locations must be distinct and are written only on success. */
ma_status ma_chunked_fused_star_i64(ma_context*, const ma_chunked_column* fact_keys,
                                    const ma_chunked_column* amount, const ma_chunked_column* dim_keys,
                                    const ma_chunked_column* region, int64_t threshold,
                                    ma_column** group_keys, ma_column** row_counts,
                                    ma_column** valid_counts, ma_column** sums);
/* Grouped (num_keys >= 1) or whole-table (num_keys == 0, emitting 1 row)
 * relational aggregation. Key columns must be distinct; output columns are the
 * group keys (preserving field names, dictionary types and field metadata)
 * followed by num_aggs aggregate columns named by agg_names (all output column
 * names must be distinct). For MA_AGG_COUNT_ALL, column and aux_column must be
 * -1; for binary ops (COV_SAMP, CORR, REGR_R2), both column and aux_column name
 * input columns; for all other ops, column names an input column and aux_column
 * must be -1. When max_cardinality > 0 with a single non-dictionary integer
 * key, valid keys must lie in [0, max_cardinality) (else MA_EINVAL). */
typedef enum ma_agg_op {
    MA_AGG_COUNT_ALL = 0,
    MA_AGG_COUNT_VALID = 1,
    MA_AGG_SUM = 2,
    MA_AGG_MIN = 3,
    MA_AGG_MAX = 4,
    MA_AGG_MEAN = 5,
    MA_AGG_VAR_SAMP = 6,
    MA_AGG_STD_SAMP = 7,
    MA_AGG_MEDIAN = 8,
    MA_AGG_COV_SAMP = 9,
    MA_AGG_CORR = 10,
    MA_AGG_REGR_R2 = 11,
    MA_AGG_FIRST = 12,
    MA_AGG_LAST = 13
} ma_agg_op;
typedef struct ma_agg_spec {
    uint32_t struct_size;
    uint32_t abi_version; /* MA_ARROW_ABI_VERSION */
    uint32_t op;          /* ma_agg_op */
    uint32_t flags;       /* zero */
    int64_t column;       /* input column index, or -1 for COUNT_ALL */
    int64_t aux_column;   /* second input column index for binary aggs, else -1 */
    uint64_t reserved[2]; /* zero */
} ma_agg_spec;
typedef struct ma_group_aggregate_options {
    uint32_t struct_size;
    uint32_t abi_version;       /* 1 (MA_ARROW_ABI_VERSION, exact FP) or 2 (opt-in FP flags, ADR 0023) */
    uint32_t order;             /* ma_factorize_order */
    uint32_t overflow_mode;     /* ma_overflow_mode */
    uint32_t float_equivalence; /* ma_float_equivalence */
    uint32_t flags;             /* v1: subset of MA_GROUP_DROP_NULL_KEYS; v2: also MA_GROUP_RELAXED_FP | MA_GROUP_UNORDERED_FP */
    uint64_t max_cardinality;   /* 0 for unbounded, or explicit [0, max_cardinality) domain */
    uint64_t reserved[2];       /* zero */
} ma_group_aggregate_options;
ma_status ma_table_group_aggregate(ma_context*, const ma_table*, const int64_t* keys, int64_t num_keys,
                                   const ma_agg_spec* aggs, const char* const* agg_names, int64_t num_aggs,
                                   const ma_group_aggregate_options*, ma_execution, ma_table** out);

/* Relational equi-join indexers, materialized table join, and private writable
 * join output leases. Key lists must be non-empty, equal-length, distinct per
 * side, and compatible per key pair. When uniqueness is MA_JOIN_BUILD_UNIQUE,
 * duplicate active right keys return MA_ENOTSUP. In ma_table_join_indexers:
 * - SEMI and ANTI return non-null int64 left_indices and right_indices == NULL;
 * - LEFT with MA_JOIN_BUILD_UNIQUE preserves left row order 1-to-1, setting
 *   left_indices == NULL and returning int64 right_indices (nullable when
 *   unmatched rows exist, with -1 stored in unmatched payload slots);
 * - all other INNER and LEFT joins return both int64 left_indices and
 *   right_indices (nullable with -1 on unmatched LEFT rows).
 * In ma_table_join and ma_table_join_writable, SEMI and ANTI emit left's schema
 * and columns; INNER and LEFT emit all left columns followed by non-key right
 * columns, applying left_suffix / right_suffix (empty string allowed when no
 * collision exists) to colliding names; collided names that remain duplicate
 * return MA_EINVAL. When MA_JOIN_WRITABLE_RIGHT_INDEXER is set (valid only on
 * ma_table_join_writable with MA_JOIN_LEFT, MA_JOIN_BUILD_UNIQUE and
 * num_leases == 1; returns MA_EINVAL on ma_table_join and
 * ma_table_join_indexers), payload columns and suffixes are ignored and
 * out_leases[0] receives a private int64 right-indexer buffer of left.num_rows
 * entries (-1 for unmatched rows) without allocating a validity bitmap. */
typedef enum ma_join_kind {
    MA_JOIN_INNER = 0,
    MA_JOIN_LEFT = 1,
    MA_JOIN_SEMI = 2,
    MA_JOIN_ANTI = 3
} ma_join_kind;
typedef enum ma_join_uniqueness {
    MA_JOIN_BUILD_ANY = 0,
    MA_JOIN_BUILD_UNIQUE = 1
} ma_join_uniqueness;
typedef enum ma_join_flags {
    MA_JOIN_WRITABLE_RIGHT_INDEXER = 1u << 0
} ma_join_flags;
typedef struct ma_join_options {
    uint32_t struct_size;
    uint32_t abi_version;     /* MA_ARROW_ABI_VERSION */
    uint32_t kind;            /* ma_join_kind */
    uint32_t null_keys;       /* ma_null_keys */
    uint32_t uniqueness;      /* ma_join_uniqueness */
    uint32_t flags;           /* 0 or MA_JOIN_WRITABLE_RIGHT_INDEXER */
    uint64_t max_output_rows; /* 0 for unbounded, else MA_EOVERFLOW above limit */
    uint64_t reserved[2];     /* zero */
} ma_join_options;
typedef struct ma_join_indexers_result {
    ma_column* left_indices;
    ma_column* right_indices;
    int64_t num_rows;
} ma_join_indexers_result;
ma_status ma_table_join_indexers(ma_context*, const ma_table* left, const ma_table* right,
                                 const int64_t* left_keys, const int64_t* right_keys, int64_t num_keys,
                                 const ma_join_options*, ma_execution, ma_join_indexers_result* out);
ma_status ma_table_join(ma_context*, const ma_table* left, const ma_table* right,
                        const int64_t* left_keys, const int64_t* right_keys, int64_t num_keys,
                        const char* left_suffix, const char* right_suffix,
                        const ma_join_options*, ma_execution, ma_table** out);
ma_status ma_table_join_writable(ma_context*, const ma_table* left, const ma_table* right,
                                 const int64_t* left_keys, const int64_t* right_keys, int64_t num_keys,
                                 const char* left_suffix, const char* right_suffix,
                                 const ma_join_options*, ma_execution,
                                 struct ArrowSchema* out_schema, ma_writable_buffer** out_leases,
                                 int64_t num_leases, int64_t* out_num_rows);

/* ---- Additive C ABI v1 fused expression sinks (S3) ------------------------ */

/* Fused filter -> project over a flat DAG of ma_expr_node values. Evaluates
 * nodes[predicate_node] (Boolean) on every input row; semantics, error/overflow
 * precedence, null_selection (DROP / EMIT_NULL), and output schemas/names match
 * ma_table_filter_expr followed by ma_table_project on the filtered table. */
ma_status ma_table_filter_project(ma_context*, const ma_table*, const ma_expr_node* nodes, int64_t num_nodes,
                                  int64_t predicate_node, uint32_t null_selection,
                                  const int64_t* output_nodes, const char* const* output_names,
                                  int64_t num_outputs, const ma_project_options*,
                                  ma_execution, ma_table** out);

/* Fused optional filter (predicate_node == -1 for unfiltered, else Boolean node
 * with DROP null semantics) -> computed key/value projection -> global
 * (num_keys == 0, emitting 1 row) or grouped (num_keys >= 1) aggregation.
 * aggs[i].column and aux_column reference node indices in nodes[0..num_nodes)
 * (or -1 where unused, e.g. COUNT_ALL). Output column names (key_names followed
 * by agg_names) must be non-NULL and distinct. Semantics and error precedence
 * match ma_table_filter_expr (DROP) -> ma_table_project -> ma_table_group_aggregate. */
ma_status ma_table_filter_aggregate(ma_context*, const ma_table*, const ma_expr_node* nodes, int64_t num_nodes,
                                    int64_t predicate_node,
                                    const int64_t* key_nodes, const char* const* key_names, int64_t num_keys,
                                    const ma_agg_spec* aggs, const char* const* agg_names, int64_t num_aggs,
                                    const ma_project_options* expr_options,
                                    const ma_group_aggregate_options* agg_options,
                                    ma_execution, ma_table** out);

/* Fused optional fact filter (predicate_node == -1 or Boolean node referencing
 * only fact columns [0, fact.num_columns)) -> unique-right equi-join
 * (MA_JOIN_INNER or MA_JOIN_LEFT, MA_JOIN_BUILD_UNIQUE) -> grouped aggregation
 * by dim[dim_region_column] (named region_name). Inside nodes, MA_EXPR_COLUMN
 * with lhs in [0, F) references fact column lhs, and lhs in [F, F + D)
 * references dim column lhs - F (allowed only in aggregate expressions, reading
 * NULL on unmatched LEFT join rows). aggs[i].column and aux_column reference
 * node indices in nodes[0..num_nodes) (or -1 for COUNT_ALL). Duplicate active
 * dim keys return MA_ENOTSUP (even when fact is empty). */
ma_status ma_table_star_expr_aggregate(ma_context*, const ma_table* fact, const ma_table* dim,
                                       int64_t fact_key_column, int64_t dim_key_column,
                                       int64_t dim_region_column, const char* region_name,
                                       const ma_expr_node* nodes, int64_t num_nodes,
                                       int64_t predicate_node,
                                       const ma_agg_spec* aggs, const char* const* agg_names, int64_t num_aggs,
                                       const ma_join_options* join_options,
                                       const ma_project_options* expr_options,
                                       const ma_group_aggregate_options* agg_options,
                                       ma_execution, ma_table** out);

#ifdef __cplusplus
}
#endif
#endif
