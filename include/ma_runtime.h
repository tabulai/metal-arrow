#ifndef MA_RUNTIME_H
#define MA_RUNTIME_H
#include "ma.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Experimental S1 ABI: synchronous immutable storage, native CPU operations and
 * forced-GPU routes for the raw primitives, not a complete Arrow/column adapter.
 * Functions returning status leave public outputs unchanged on failure.
 * Retain/release are thread-safe; callers keep handles alive during each call.
 * Inherited handles are unusable after fork (including release); use exec/spawn.
 */
#define MA_RUNTIME_ABI_VERSION 1u
typedef struct ma_context ma_context;
typedef struct ma_buffer ma_buffer;
typedef enum ma_copy_policy {
    MA_COPY_AUTO = 0, MA_COPY_NEVER = 1, MA_COPY_ALWAYS = 2
} ma_copy_policy;
typedef enum ma_execution {
    MA_EXECUTION_CPU = 1, MA_EXECUTION_GPU = 2, MA_EXECUTION_AUTO = 3
} ma_execution;

/* Context flag: storage that native producers promise to overwrite completely
 * is filled with 0xA5 bytes rather than left uninitialized, so tests can detect
 * output a producer failed to write. Padding is zero either way. */
#define MA_CONTEXT_POISON_UNWRITTEN 1u

typedef struct ma_context_options {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t storage_kind; /* MA_BUFFER_CPU or MA_BUFFER_METAL; no eager device */
    uint32_t flags;        /* MA_CONTEXT_* bits; other bits are invalid */
    uint64_t memory_limit_bytes;
    uint64_t external_reservation_bytes;
    uint64_t reserved[2];
} ma_context_options;

typedef struct ma_memory_info {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t limit_bytes;
    uint64_t owned_bytes;       /* physical padded capacities, unique live allocations */
    uint64_t borrowed_bytes;    /* unique declared foreign capacities */
    uint64_t reserved_bytes;    /* pending output/scratch reservations */
    uint64_t cached_bytes;      /* idle Metal storage kept for reuse (see cache below) */
    uint64_t scratch_bytes;     /* subset of owned/reserved, not additive; not yet tracked */
    uint64_t external_bytes;    /* configured conservative headroom */
    uint64_t total_bytes;       /* owned + borrowed + reserved + cached + external */
    uint64_t peak_bytes;
    uint64_t allocation_count;  /* live allocations; cached storage excluded */
    uint32_t external_accounting_complete; /* zero: foreign heaps not intercepted */
    uint32_t reserved;
} ma_memory_info;

typedef struct ma_import_result {
    ma_buffer* buffer;          /* one retained reference on success */
    uint64_t copied_bytes;      /* actual payload copy; padding is separate */
    uint64_t borrowed_bytes;    /* full source capacity retained by result */
} ma_import_result;

ma_status ma_context_create(const ma_context_options*, ma_context** out);
void ma_context_retain(ma_context*);
void ma_context_release(ma_context*);
/* Initialize out.struct_size and out.abi_version before calling. */
ma_status ma_context_memory_info(ma_context*, ma_memory_info* out);
/* Copy the context's latest diagnostic, including NUL; insufficient capacity
 * returns MA_EINVAL without modifying destination. Not a thread-local history. */
ma_status ma_context_error_copy(ma_context*, char* destination, uint64_t capacity);
/* Monotonic per-context counters, so callers and tests can assert which route
 * ran and where storage came from. gpu_operations counts completed GPU
 * primitive calls; command buffers, dispatches and GPU time (summed
 * GPUStartTime..GPUEndTime) include work that later failed a check.
 * native_allocations counts new CPU or Metal allocations, cached_reuses owned
 * buffers served from the cache. host_wait_ns sums the host time from each
 * command buffer's commit until its wait returned (submission, GPU work and
 * wake-up), so host_wait_ns - gpu_time_ns approximates per-buffer overhead.
 * host_fill_bytes counts bytes storage zero-filled on the host when it handed
 * out a new or reused buffer (whole buffers for zeroed storage, padding
 * otherwise; poisoning excluded). Fills a route makes itself later, such as
 * clearing scratch between checks, are not counted.
 * Initialize struct_size and abi_version. */
typedef struct ma_execution_info {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t gpu_operations;
    uint64_t gpu_command_buffers;
    uint64_t gpu_dispatches;
    uint64_t gpu_time_ns;
    uint64_t native_allocations;
    uint64_t cached_reuses;
    uint64_t host_wait_ns;    /* formerly reserved[0]; the layout is unchanged */
    uint64_t host_fill_bytes; /* formerly reserved[1] */
} ma_execution_info;
ma_status ma_context_execution_info(ma_context*, ma_execution_info* out);

/* Buffer cache. A Metal-storage context keeps owned storage released by its
 * last reference (handle, slice or export) for reuse by a later allocation of
 * the same page-rounded capacity, most recently cached first. Reused storage
 * reads like new storage, under a new allocation ID. On checkout, large owned
 * buffers with explicit VM evidence of paged-out contents may discard those
 * dead contents before normal initialization; live handles, slices and exports
 * are never eligible.
 * Full cached capacities stay charged (cached_bytes) until reused or evicted,
 * least recently cached first: when an admission needs room, when the cache
 * exceeds its limit and when a Metal allocation fails. Admission precedes reuse,
 * so under budget pressure a reservation may evict storage it could have reused.
 * The automatic limit starts at a quarter of
 * (memory_limit_bytes - external_reservation_bytes).
 * Successful owned allocations grow it to the observed owned + cached bytes,
 * at most half that available budget; borrowed bytes and pending reservations
 * do not grow it. set_cache_limit fixes an explicit limit for this context,
 * disabling automatic growth; 0 disables caching. trim frees idle storage
 * without changing the limit or its automatic/explicit mode. Releasing the
 * last context handle frees the cache. CPU storage never
 * caches: its limit is 0 and a nonzero limit returns MA_ENOTSUP. */
ma_status ma_context_cache_limit(ma_context*, uint64_t* out);
ma_status ma_context_set_cache_limit(ma_context*, uint64_t bytes); /* shrinking evicts */
ma_status ma_context_trim(ma_context*); /* frees all cached storage */
const char* ma_status_message(ma_status);

/* Owned storage has 64-byte alignment and zeroed padding from its logical end
 * to its capacity, at least 64 bytes. CPU capacity rounds to 64; Metal capacity rounds
 * to the host VM page size and verifies native allocatedSize fits that charge.
 * Admission charges the rounded capacity. Inputs
 * to copy_from_host must be readable and stable until the synchronous return. */
ma_status ma_buffer_zeros(ma_context*, uint64_t bytes, ma_buffer** out);
ma_status ma_buffer_copy_from_host(ma_context*, const void*, uint64_t bytes, ma_buffer** out);
void ma_buffer_retain(ma_buffer*);
void ma_buffer_release(ma_buffer*);
ma_status ma_buffer_data(const ma_buffer*, const void** data, uint64_t* bytes);
ma_status ma_buffer_slice(const ma_buffer*, uint64_t offset, uint64_t length, ma_buffer** out);
/* Import copies descriptor fields; caller retains its own reference. First
 * slice admits ready CPU descriptors only. Never-copy requires IMMUTABLE and
 * CPU destination storage. Auto borrows eligible CPU inputs, otherwise copies.
 * Snapshot reads require the caller's no-concurrent-write agreement. Foreign
 * Metal descriptors, events and unknown device conventions reject explicitly.
 * Source owner is retained during copying; temporary source capacity and output
 * capacity must both fit admission. No pointer validity is inferred from flags. */
ma_status ma_buffer_import(ma_context*, const ma_buffer_view*, ma_copy_policy, ma_import_result* out);
/* Export acquires one owner reference. Release it exactly once through the
 * returned descriptor's callback. Exported bytes remain immutable by contract.
 * Slice tails are not padding: consumers must obey byte_length exactly. */
ma_status ma_buffer_export(const ma_buffer*, ma_buffer_view* out);

/* Execution for the raw primitives below: CPU and AUTO run natively on the CPU
 * (AUTO has no measured GPU routing yet). GPU forces the Metal route and never
 * falls back: it needs a Metal-storage context, element-aligned value offsets
 * and fewer than 2^32 rows, otherwise MA_ENOTSUP (always in CPU-only builds).
 * Both routes return identical results, statuses and messages, reject inputs
 * before reserving outputs and complete before return. GPU scratch is Metal
 * storage charged to the context while the call runs. */

/* Fixed-width storage view; no logical-type or schema/extension reinterpretation.
 * Accepted widths: 1,2,4,8,16. values_offset is a byte offset into values.
 * Validity is optional (NULL means all valid); bit zero is the least-significant
 * bit. Empty views may have NULL values only with values_offset=0.
 * Scalar host reads may be unaligned. */
typedef struct ma_fixed_width_view {
    uint32_t struct_size;
    uint32_t abi_version;
    ma_buffer* values;
    ma_buffer* validity;
    uint64_t values_offset;
    uint64_t validity_bit_offset;
    uint64_t length;
    uint32_t byte_width;
    uint32_t reserved;
} ma_fixed_width_view;
typedef struct ma_fixed_width_result {
    ma_buffer* values;
    ma_buffer* validity; /* owned bitmap; NULL when all output rows valid */
    uint64_t length;
    uint64_t null_count;
} ma_fixed_width_result;
/* Indices use signed int64 storage (byte_width=8). Negative/out-of-range valid
 * indices fail; null index rows produce null output. Payload movement is exact
 * even for fp64/NaN bits. Null payload and unused output bitmap bits are zero.
 * Input buffers must belong to the supplied context so input allocations join
 * its budget. Import a CPU descriptor explicitly to admit another context's
 * storage; there is no hidden rebinding or uncharged cross-context input. */
ma_status ma_cpu_take(ma_context*, const ma_fixed_width_view* values,
                      const ma_fixed_width_view* indices, ma_execution,
                      ma_fixed_width_result* out);
/* Uint64 input storage, checked total and prefixes. Output contains n uint64
 * prefixes, or n+1 when include_total=1; empty include_total returns [0].
 * Input must belong to the supplied context. Overflow fails without publishing
 * a result, including final-total overflow. */
ma_status ma_cpu_exclusive_scan_u64(ma_context*, const ma_buffer* values,
                                   uint64_t byte_offset, uint64_t length,
                                   uint32_t include_total, ma_execution,
                                   ma_buffer** out);
/* Stable LSD radix sort of unsigned integer keys (byte_width 4 or 8, no
 * validity) by their low key_bits bits; a key with a higher bit set returns
 * MA_EINVAL before allocation. Values (optional; widths 1,2,4,8,16; no
 * validity; same length) move with their keys exactly. NULL values instead
 * yields the sorting permutation as uint64 source positions. Equal keys keep
 * input order. CPU charges one scratch copy of keys and values while the call
 * runs; GPU charges digit counts, plus that copy when two or more digit passes
 * run. Inputs must belong to context. */
typedef struct ma_sort_pairs_result {
    ma_buffer* keys;   /* sorted keys, input width */
    ma_buffer* values; /* moved values, or uint64 source positions */
    uint64_t length;
} ma_sort_pairs_result;
ma_status ma_cpu_sort_pairs(ma_context*, const ma_fixed_width_view* keys,
                            const ma_fixed_width_view* values, uint32_t key_bits,
                            ma_execution, ma_sort_pairs_result* out);
/* Inverse of a complete permutation p of [0, length) in unsigned 4- or 8-byte
 * storage without validity: out[p[i]] = i in the same width. An out-of-range or
 * repeated entry returns MA_EINVAL before output allocation; a charged bitmap
 * records seen positions. */
ma_status ma_cpu_invert_permutation(ma_context*, const ma_fixed_width_view* permutation,
                                    ma_execution, ma_buffer** out);

/* Construction and segment primitives (ADR 0006). Views carry no validity unless
 * stated; checks run in this order: output pointer, execution mode, views in
 * argument order with their scalar options, options structs, data-independent
 * sizes (MA_EOVERFLOW), GPU capability (MA_ENOTSUP), data checks in sequential
 * scan order (MA_EINVAL), data-dependent limits (MA_EOVERFLOW), reservation. */
typedef enum ma_sort_order { MA_SORT_ASCENDING = 0, MA_SORT_DESCENDING = 1 } ma_sort_order;

/* out[b] = number of keys equal to b, for `bins` counts in count_width (4 or 8)
 * unsigned storage; keys are unsigned 4/8-byte integers. count_width 4 needs
 * keys->length <= UINT32_MAX. A key >= bins returns MA_EINVAL; bins = 0 admits
 * only empty keys. CPU: no scratch. GPU: a flag word; atomic adds into the
 * zeroed output. */
ma_status ma_cpu_histogram(ma_context*, const ma_fixed_width_view* keys, uint64_t bins,
                           uint32_t count_width, ma_execution, ma_buffer** out);

/* Stable source positions of unsigned 4/8-byte keys by their low key_bits bits,
 * in ma_sort_order; equal keys keep input order in both orders, so DESCENDING
 * equals std::stable_sort with a > b. position_width 4 (keys->length <= 2^32)
 * or 8. A key with a higher bit set returns MA_EINVAL. CPU charges a key copy,
 * one key and one position scratch; GPU charges the sort_pairs scratch with a
 * sorted key copy. */
ma_status ma_cpu_sort_positions(ma_context*, const ma_fixed_width_view* keys, uint32_t key_bits,
                                uint32_t order, uint32_t position_width, ma_execution,
                                ma_buffer** out);

/* out[i] = values[indices[i]], exact bits, for values of width 1-16 and
 * unsigned 4/8-byte indices. An index >= values->length returns MA_EINVAL. CPU:
 * no scratch. GPU: a flag word. */
ma_status ma_cpu_gather(ma_context*, const ma_fixed_width_view* values,
                        const ma_fixed_width_view* indices, ma_execution, ma_buffer** out);

typedef struct ma_coo_result {
    ma_buffer* rows;    /* entries, input width */
    ma_buffer* columns; /* entries, input width */
    ma_buffer* values;  /* entries, values width; NULL without values */
    ma_buffer* ids;     /* entries, id_width: input row of each entry, nondecreasing */
    uint64_t entries;
} ma_coo_result;
/* Per input row i in order: (rows[i], columns[i]), then (columns[i], rows[i]) if
 * they differ. rows and columns: unsigned 4/8 bytes, equal width and length;
 * values optional (width 1-16, same length), copied to both entries. id_width 4
 * needs length <= 2^32. GPU needs 2 * length <= UINT32_MAX. Every endpoint must
 * be < vertices (MA_EINVAL); then entries > max_entries returns MA_EOVERFLOW
 * (UINT64_MAX: no limit). CPU: no scratch. GPU: an endpoint flag and a
 * self-loop count, read before any other scratch exists; then one count per 256
 * rows, its scan and the scan's tile sums. */
ma_status ma_cpu_symmetrize_coo(ma_context*, const ma_fixed_width_view* rows,
                                const ma_fixed_width_view* columns,
                                const ma_fixed_width_view* values, uint64_t vertices,
                                uint64_t max_entries, uint32_t id_width, ma_execution,
                                ma_coo_result* out);

typedef struct ma_coo_to_csr_options {
    uint32_t struct_size;
    uint32_t abi_version;    /* MA_RUNTIME_ABI_VERSION */
    uint64_t num_rows;       /* every row key < num_rows */
    uint64_t num_columns;    /* every column < num_columns */
    uint32_t offset_width;   /* 4 or 8 */
    uint32_t position_width; /* 0 (none), 4 or 8 */
    uint32_t flags;          /* zero */
    uint32_t reserved0;      /* zero */
    uint64_t reserved[2];    /* zero */
} ma_coo_to_csr_options;
typedef struct ma_csr_result {
    ma_buffer* offsets;   /* num_rows + 1 entries, offset_width */
    ma_buffer* columns;   /* entries, columns width */
    ma_buffer* values;    /* entries, values width; NULL without values */
    ma_buffer* positions; /* entries: input row of each slot; NULL for width 0 */
    uint64_t entries;
} ma_csr_result;
/* Slots group entries by row key ascending and keep input order within a row
 * (duplicates and self-loops kept): exactly a sequential counting fill. rows and
 * columns: unsigned 4/8 bytes (widths may differ), equal length; values optional
 * (width 1-16) moved exactly. offset_width 4 needs entries <= UINT32_MAX;
 * position_width 4 needs entries <= 2^32. Data checks report what a sequential
 * scan meets first, row key before column within an entry. A CSC is the same
 * call with views and counts swapped. CPU: num_rows + 1 uint64 cursors. GPU:
 * num_rows < 2^32; scratch: two first-failure words; num_rows uint64 row counts
 * with their scan's flag word and tile sums, plus a num_rows + 1 uint64 scan when
 * offset_width is 4; and a stable radix order of the row keys over the bits of num_rows - 1:
 * digit counts and a flag word, a sorted key copy, 256 uint64 offsets per 4096
 * entries with their scan's sums, 4-byte positions when position_width is 0
 * (otherwise the positions are the output), and a key and a position ping-pong
 * copy when two or more digit passes run. */
ma_status ma_cpu_coo_to_csr(ma_context*, const ma_fixed_width_view* rows,
                            const ma_fixed_width_view* columns,
                            const ma_fixed_width_view* values,
                            const ma_coo_to_csr_options*, ma_execution, ma_csr_result* out);

/* Start of each maximal run of byte-identical adjacent keys (widths 1-16), then
 * keys->length: runs + 1 uint64 entries; empty keys give [0]. NaN payloads and
 * signed zeros are distinct. CPU: no scratch. GPU: a flag word, one count per
 * 256 rows, its scan and the scan's tile sums; the run count is read back
 * before the output exists. */
ma_status ma_cpu_segment_boundaries(ma_context*, const ma_fixed_width_view* keys,
                                    ma_execution, ma_buffer** out);

typedef enum ma_segment_op { MA_SEGMENT_SUM = 0, MA_SEGMENT_MIN = 1, MA_SEGMENT_MAX = 2 } ma_segment_op;
typedef enum ma_value_type {
    MA_VALUE_INT32 = 1, MA_VALUE_INT64 = 2, MA_VALUE_UINT32 = 3, MA_VALUE_UINT64 = 4,
    MA_VALUE_FLOAT32 = 5, MA_VALUE_FLOAT64 = 6
} ma_value_type;
typedef struct ma_segment_reduce_options {
    uint32_t struct_size;
    uint32_t abi_version; /* MA_RUNTIME_ABI_VERSION */
    uint32_t op;          /* ma_segment_op */
    uint32_t value_type;  /* ma_value_type; its width must equal values->byte_width */
    uint64_t min_count;   /* fewer valid values -> null; SUM with 0: an empty sum is zero */
    uint32_t flags;       /* zero */
    uint32_t reserved0;   /* zero */
    uint64_t reserved[2]; /* zero */
} ma_segment_reduce_options;
/* Segment s reduces the valid values in [offsets[s], offsets[s+1]). offsets:
 * unsigned 4/8 bytes, at least one entry, nondecreasing, last <= values->length;
 * values outside [offsets[0], last) are not read. Values may have validity.
 * MIN/MAX of no valid value is null; otherwise fewer than min_count valid values
 * is null. Results: SUM of signed -> int64, unsigned -> uint64, float32 ->
 * float32, float64 -> float64; MIN/MAX keep the value type. Integer SUM returns
 * MA_EOVERFLOW iff the exact sum of some non-null segment lies outside the
 * result type (a null segment publishes no sum). Float SUM: blocks of 64
 * positions from each segment's first offset, each -0.0 plus its valid values
 * left to right, combined pairwise level by level (node j = node 2j + node
 * 2j+1, an odd last node carried); NaN results are the canonical quiet NaN.
 * Float MIN/MAX: MA_ENOTSUP. Null rows have zero payload; validity is NULL when
 * no row is null. CPU: no scratch. GPU: integer types only (float returns
 * MA_ENOTSUP); values->length and offsets->length < 2^32; scratch: a flag word
 * and a widest-segment word, one uint64 block count per segment and its scan,
 * per 64-value block a 16-byte partial, a 4-byte valid count and a 4-byte
 * owner, and one uint64 null count per 256 segments. The overflow check needs
 * those partials, so under a budget that admits the output but not this scratch
 * the GPU route can return MA_EOOM where the CPU route returns MA_EOVERFLOW. */
ma_status ma_cpu_segment_reduce(ma_context*, const ma_fixed_width_view* offsets,
                                const ma_fixed_width_view* values,
                                const ma_segment_reduce_options*, ma_execution,
                                ma_fixed_width_result* out);

/* Native CPU finisher for a grouped row order. offsets and optional positions
 * are unsigned 4/8-byte views without validity. Each nondecreasing offset
 * pair selects positions in [begin,end); NULL positions selects source rows
 * directly. Only positions in this interval must index a source row; rows may
 * repeat. Source width 4 denotes int32, width 8 denotes float64. Nulls and
 * NaNs are skipped. At least one distinct output is required, both float64.
 * Median is null with no observations; its even case averages the two middle
 * values, with negative zero ordered before positive zero. Sample stddev uses
 * n-1 and is null for fewer than two observations. An infinite observation
 * in a defined stddev or opposite infinities in a median midpoint produce a
 * valid quiet NaN. Missing outputs have zero payload. Only CPU/AUTO execute
 * the finisher; callers may compute the positions and offsets on the GPU. */
ma_status ma_cpu_segment_median_stddev(ma_context*, const ma_fixed_width_view* offsets,
                                      const ma_fixed_width_view* positions, const ma_fixed_width_view* values,
                                      ma_execution, ma_fixed_width_result* median, ma_fixed_width_result* stddev);

/* Squared Pearson correlation by segment. Offsets and optional positions
 * have the same unsigned widths, interval and repetition semantics as
 * ma_cpu_segment_median_stddev. The two signed int32 views must have
 * equal lengths. Source and selected row counts must each be < 2^32.
 * Skip a pair if either value is null. Return float64, null for fewer
 * than two complete pairs or a constant coordinate. Moments and centered
 * covariance/variance numerators are exact. CPU/AUTO execution only. */
ma_status ma_cpu_segment_corr_squared_i32(ma_context*, const ma_fixed_width_view* offsets,
                                         const ma_fixed_width_view* positions, const ma_fixed_width_view* x,
                                         const ma_fixed_width_view* y, ma_execution, ma_fixed_width_result* out);

/* Stable GPU grouping of 4/8-byte payloads by two nonnegative int32 codes.
 * Inputs have equal lengths < 2^32, no validity, and element-aligned offsets.
 * Both domains are positive, with product <= 2^20. Every key must be in its
 * declared domain; payload bits (including NaNs) move unchanged. In ascending
 * tuple order, return the reordered payload, G+1 uint64 segment offsets and G
 * uint32 first source rows for the observed groups. Empty input yields [0]
 * offsets. The three output handles must be distinct. Forced GPU execution
 * on Metal is required. CPU/AUTO and unsupported domains return MA_ENOTSUP. */
ma_status ma_group_layout_codes2(ma_context*, const ma_fixed_width_view* key0, const ma_fixed_width_view* key1,
                                const ma_fixed_width_view* values, uint32_t cardinality0, uint32_t cardinality1,
                                ma_execution, ma_buffer** ordered_values, ma_buffer** offsets,
                                ma_buffer** representatives);

/* Squared Pearson correlation of two int32 measures grouped by two bounded
 * integer codes. key0 uses signed 1/2/4-byte storage; key1, x and y use
 * signed 4-byte storage. All inputs are aligned, non-null and equally long,
 * with fewer than 2^32 rows. Both domains must be positive, product <= 2^20.
 * A key outside its declared domain returns MA_EINVAL. In ascending tuple
 * order, return one uint32 first source row and one float64 result for each
 * observed group. Results are null for n < 2 or either constant measure.
 * All int32 inputs are supported: integer moments and their centered
 * numerators are exact, with rounding only in the final binary64 ratio.
 * Requires forced GPU execution on Metal. Outputs must be disjoint. */
ma_status ma_group_corr_squared_i32(ma_context*, const ma_fixed_width_view* key0, const ma_fixed_width_view* key1,
                                   const ma_fixed_width_view* x, const ma_fixed_width_view* y,
                                   uint32_t cardinality0, uint32_t cardinality1, ma_execution,
                                   ma_buffer** first_rows, ma_fixed_width_result* r2);

/* One slot per nonnegative group code. For an observed group, first is its
 * zero-based first source row. Vacant slots have zero in every field. */
typedef struct ma_group_reduce_slot {
    uint32_t first, count;
    int64_t sum_a, sum_b;
    double sum_v;
} ma_group_reduce_slot;
/* Fused grouped reductions over contiguous all-valid int32 keys, two int32
 * measures and one float64 measure. All four views have equal length < 2^32.
 * cardinality is in [1, 2^20]. A key outside the domain returns MA_EINVAL.
 * NaN input or a validity bitmap returns MA_ENOTSUP. Binary64 sums follow
 * the same 64-position tree as ma_cpu_segment_reduce, in original row order
 * within each group. Infinities and signed zeros retain IEEE semantics.
 * The forced GPU route uses a stable partition and native CPU binary64
 * reduction. Other execution modes return MA_ENOTSUP. The returned buffer
 * contains cardinality slots and belongs to the caller. */
ma_status ma_group_reduce_i32x2_f64(ma_context*, const ma_fixed_width_view* keys,
                                    const ma_fixed_width_view* a, const ma_fixed_width_view* b,
                                    const ma_fixed_width_view* v, uint32_t cardinality,
                                    ma_execution, ma_buffer** slots);

#ifdef __cplusplus
}
#endif
#endif
