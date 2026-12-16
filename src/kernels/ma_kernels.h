// ma_kernels.h - the kernel <-> host contract for metal-arrow GPU routes.
//
// Included by Metal Shading Language kernels and by C++ host code. It is the
// single source of truth for parameter structs (bound with setBytes at buffer
// 0), buffer binding tables, threadgroup geometry and error flags.
//
// Rules: fixed-width fields only, 8-byte fields first, every struct a multiple
// of 8 bytes; host static_asserts check sizes. Buffers bind at their allocation
// start, and element/bit offsets travel in the parameters, so binding offsets
// never need Metal-specific alignment. Change kernels and host together.
#ifndef MA_KERNELS_H
#define MA_KERNELS_H

#ifdef __METAL_VERSION__
typedef ulong ma_u64;
typedef uint ma_u32;
typedef device const uchar* ma_address; // a Metal 3 GPU address written by the host
typedef device uchar* ma_mutable_address;
#else
#include <cstdint>
typedef uint64_t ma_u64;
typedef uint32_t ma_u32;
typedef uint64_t ma_address;
typedef uint64_t ma_mutable_address;
#endif

// Every kernel runs 256-thread threadgroups of eight 32-lane SIMD groups. The
// host refuses a pipeline whose execution width or capacity differs.
#define MA_GPU_THREADS 256u
#define MA_GPU_SIMD_WIDTH 32u
#define MA_GPU_SIMD_GROUPS (MA_GPU_THREADS / MA_GPU_SIMD_WIDTH)

// Scan tiles: each thread owns 4 consecutive elements.
#define MA_SCAN_ITEMS 4u
#define MA_SCAN_TILE (MA_GPU_THREADS * MA_SCAN_ITEMS)

// Radix tiles: 16 rounds of one element per thread, 8-bit digits.
#define MA_RADIX_ROUNDS 16u
#define MA_RADIX_TILE (MA_GPU_THREADS * MA_RADIX_ROUNDS)
#define MA_RADIX_BUCKETS 256u
#define MA_RADIX_MAX_DIGITS 8u

// Bits of the error word at flags[0].
#define MA_GPU_ERROR_OVERFLOW 1u
#define MA_GPU_ERROR_RANGE 2u
#define MA_GPU_ERROR_REPEAT 4u
#define MA_GPU_ERROR_KEY_BITS 8u
#define MA_GPU_ERROR_ORDER 16u

// Scan (ulong values). Bindings:
//   reduce:   1 input values, 2 tile sums (tiles + 1), 3 flags
//   partials: 1 tile sums (in place; [tiles] receives the total), 2 flags
//   apply:    1 input values, 2 scanned tile sums, 3 output
struct MAScanParams {
    ma_u64 count;        // input elements
    ma_u64 input_offset; // first input element within the bound buffer
    ma_u64 tiles;        // ceil(count / MA_SCAN_TILE)
    ma_u32 include_total;
    ma_u32 reserved;
};

// Take (int64 indices). Bindings:
//   check:    1 indices, 2 index validity, 3 value validity, 4 per-threadgroup null counts, 5 flags
//   gather:   1 indices, 2 index validity, 3 value validity, 4 values, 5 output values
//   validity: 1 indices, 2 index validity, 3 value validity, 4 output validity words
struct MATakeParams {
    ma_u64 rows;               // output rows (indices length)
    ma_u64 source_rows;        // values length
    ma_u64 index_offset;       // first index element
    ma_u64 index_validity_bit; // first index validity bit
    ma_u64 value_offset;       // first value element
    ma_u64 value_validity_bit; // first value validity bit
    ma_u32 has_index_validity;
    ma_u32 has_value_validity;
};

// Radix sort. Bindings:
//   global histogram: 1 keys, 2 digit counts [MAX_DIGITS][256] (atomic), 3 flags;
//                     any grid size, threadgroups stride over the tiles
//   tile histogram:   1 keys, 2 tile counts [256][tiles] (digit-major)
//   scatter:          1 keys, 2 values, 3 digit-major tile offsets, 4 output keys, 5 output values
//   copy:             1 source, 2 destination;  iota: 1 destination
// Digits are XORed with flip (0, or 255 for a stable descending order).
struct MARadixParams {
    ma_u64 count;
    ma_u64 key_offset;   // first key element of the bound key buffer
    ma_u64 value_offset; // first value element of the bound value buffer
    ma_u32 tiles;        // ceil(count / MA_RADIX_TILE)
    ma_u32 shift;        // bit position of the current digit
    ma_u32 key_bits;     // significant key bits
    ma_u32 digits;       // digits counted by the global histogram
    ma_u32 iota_values;  // nonzero: values are the source positions themselves
    ma_u32 flip;
};

// Narrowing of scanned counts: 1 ulong input (from input_offset), 2 uint output.
// Uses MAScanParams.count and input_offset.

// Construction primitives (ADR 0006). Compactions count entries per 256-row
// tile, scan the tile totals (scan kernels, with the total), and recompute
// each row's place in its tile.
//
// Histogram: check: 1 keys, 2 flags; count: 1 keys, 2 counts (atomic uint
// words; an 8-byte count adds to its low word).
struct MAHistogramParams {
    ma_u64 count;
    ma_u64 key_offset;
    ma_u64 bins;
    ma_u32 stride; // uint words per count: 1 or 2
    ma_u32 reserved;
};

// Gather by unsigned indices: check: 1 indices, 2 flags; gather: 1 indices,
// 2 values, 3 output.
struct MAIndexGatherParams {
    ma_u64 count;
    ma_u64 index_offset;
    ma_u64 value_offset;
    ma_u64 source_rows;
};

// COO symmetrization: check: 1 rows, 2 columns, 3 flags (flags[1]: self-loops);
// count: 1 rows, 2 columns, 3 tile totals; emit:
// 1 rows, 2 columns, 3 scanned tile totals, 4 out rows, 5 out columns, 6 ids;
// values: 1 rows, 2 columns, 3 scanned tile totals, 4 values, 5 out values.
struct MASymmetrizeParams {
    ma_u64 count; // input rows
    ma_u64 row_offset;
    ma_u64 column_offset;
    ma_u64 value_offset;
    ma_u64 vertices;
};

// CSR checks: 1 rows, 2 columns, 3 first failing row and first failing column
// (atomic min; hosts initialize them to ~0u).
struct MACsrParams {
    ma_u64 count;
    ma_u64 row_offset;
    ma_u64 column_offset;
    ma_u64 num_rows;
    ma_u64 num_columns;
};

// Segment boundaries: count: 1 keys, 2 tile totals; emit: 1 keys, 2 scanned
// tile totals, 3 ulong starts.
struct MABoundaryParams {
    ma_u64 count;
    ma_u64 key_offset;
};

// Integer segment reductions over 64-value blocks. Bindings:
//   order:    1 offsets, 2 flags
//   blocks:   1 offsets, 2 ulong blocks per segment, 3 most blocks in a segment (atomic max)
//   partial:  1 offsets, 2 scanned block starts (segments + 1), 3 values, 4 validity, 5 ulong2 partials,
//             6 uint valid counts, 7 uint segment of each block
//   level:    1 scanned block starts, 2 partials, 3 valid counts, 4 segment of each block
//   check:    1 scanned block starts, 2 partials, 3 valid counts, 4 ulong nulls per 256 segments, 5 flags
//   write:    1 scanned block starts, 2 partials, 3 valid counts, 4 output values
//   validity: 1 scanned block starts, 2 valid counts, 3 output validity words
// A partial holds a 128-bit two's-complement sum (x low, y high), or a min or
// max sign-extended into x.
#define MA_SEGMENT_SUM_OP 0u
#define MA_SEGMENT_MIN_OP 1u
#define MA_SEGMENT_MAX_OP 2u
struct MASegmentParams {
    ma_u64 segments;
    ma_u64 offsets_offset; // first offsets element
    ma_u64 value_offset;   // first value element
    ma_u64 validity_bit;   // first value validity bit
    ma_u64 blocks;         // 64-value blocks over every segment
    ma_u64 min_count;
    ma_u32 op;
    ma_u32 has_validity;
    ma_u32 stride; // level: distance to the right node, in blocks
    ma_u32 reserved;
};

// Permutation inversion. Bindings:
//   check:   1 permutation, 2 seen bitmap words (atomic), 3 flags; flags[1]
//            receives the first out-of-range row (the host sets it to ~0u)
//   scatter: 1 permutation, 2 output
struct MAPermuteParams {
    ma_u64 count;  // permutation length, which bounds its entries
    ma_u64 rows;   // leading rows to check: count, or a prefix
    ma_u64 offset; // first permutation element
};

// Column kernels read chunked columns through chunk tables: one entry per
// nonempty chunk, ordered by first row, so a kernel finds any logical row's
// chunk by binary search. Addresses are GPU addresses of the chunk's buffer
// bytes for row 0 (bit-packed buffers: the byte holding row 0's bit); validity
// is 0 when every row is valid. Hosts make every addressed buffer resident.
struct MAChunk {
    ma_address values;
    ma_address validity;
    ma_u64 first; // first logical row (filter_count: first packed word)
    ma_u64 rows;
    ma_u64 base;  // dictionary sort keys: rank of this chunk's dictionary entry 0
    ma_u64 reserved;
};

// First rows failing a check, by kind; hosts initialize them to ~0u.
#define MA_FIRST_NULL 0u     // a null index into a root without nulls
#define MA_FIRST_NEGATIVE 1u
#define MA_FIRST_OUTSIDE 2u
#define MA_FIRST_COUNT 3u

// Column take. Bindings: check: 1 index chunk table, 2 int64 global indices
// out (-1: null), 3 first error rows; track (dictionary columns): 1 index chunk
// table, 2 value chunk table, 3 global indices, 4 per index chunk: first valid
// row, 5 per index chunk and value chunk: referenced flags.
struct MAColumnTakeParams {
    ma_u64 rows;  // index rows across index chunks
    ma_u64 total; // logical value rows
    ma_u32 index_chunks;
    ma_u32 value_chunks;
    ma_u32 nullable; // null indices emit null rows; otherwise they fail
    ma_u32 reserved;
};

// Gather of one column node by int64 global indices (negative: null) through
// a chunk table. Bindings: 1 indices (unused for identity), 2 chunk table,
// 3 output: values, bit words, or per-threadgroup null counts.
struct MAGatherParams {
    ma_u64 rows;         // output rows
    ma_u64 index_offset; // first index element; for identity, the first source row
    ma_u64 width;        // value bytes (byte gather)
    ma_u32 chunks;
    ma_u32 identity;     // source row = index_offset + row
    ma_u32 values;       // bit gather: 1 Boolean values (set and valid), 0 validity
    ma_u32 reserved;
};

// Filter selection over logical rows. Bindings: flags: 1 selection chunk
// table, 2 ulong flags; compact: 1 selection chunk table, 2 scanned flags,
// 3 int64 global indices out (-1: emitted null). For one selection chunk,
// word_counts: 1 selection table, 2 uint selected words, 3 ulong word counts;
// word_compact: 1 selection table, 2 selected words, 3 scanned word counts,
// 4 int64 global indices out; direct scatter and validity fragments:
// 1 selection table, 2 value table, 3 selected words, 4 scanned word counts,
// 5 output values or zero-initialized atomic uint validity words.
// The host bounds every mask read by rows.
struct MAFilterParams {
    ma_u64 rows;
    ma_u32 chunks;
    ma_u32 emit_nulls;
};

// Single-chunk fixed-width filter: 1 mask table, 2 selected words,
// 3 word counts, 4 one MAChunk per output column, 5 per-threadgroup null
// counts in tile-major order. At most four output columns. Four-column direct
// scatter: 1 mask table, 2 four value chunks (base is the byte width),
// 3 selected words, 4 scanned word counts, 5-8 fixed-width output buffers.
struct MAFilterFusedParams {
    ma_u64 rows;
    ma_u32 columns;
    ma_u32 emit_nulls;
};

// One fixed-width source chunk, with every selected payload known valid:
// 1 column's chunk table, 2 global selection words, 3 scanned word counts,
// 4 this chunk's output values. output_base is its first global output rank.
struct MAFilterChunkParams {
    ma_u64 output_base;
    ma_u32 chunk;
    ma_u32 reserved;
};

// Sort records of one key, in logical row order: value words, then the class
// byte as the most significant, split into 4- or 8-byte radix keys. Bindings:
// 1 chunk table, 2 classes present (atomic bits), 3 ranks (dictionary keys),
// 4.. segment outputs, least significant first.
#define MA_TRANSFORM_UNSIGNED 0u
#define MA_TRANSFORM_SIGNED 1u
#define MA_TRANSFORM_FLOAT 2u
#define MA_TRANSFORM_BOOLEAN 3u
#define MA_SORT_MAX_SEGMENTS 5u
struct MASortEncodeParams {
    ma_u64 rows;
    ma_u32 chunks;
    ma_u32 transform;
    ma_u32 descending;
    ma_u32 compact; // dictionary: ranks below 2^32 share one key with the class
    ma_u32 value_class;
    ma_u32 nan_class;
    ma_u32 null_class;
    ma_u32 reserved;
};

// Column permutation inversion. Bindings: check: 1 index chunk table, 2 seen
// words (atomic), 3 repeat flag and first error rows, 4 per-threadgroup null
// indices; scatter: 1 index chunk table, 2 output values (index width).
struct MAInvertParams {
    ma_u64 rows;  // index rows
    ma_u64 limit; // rows checked: rows, or a prefix
    ma_u32 chunks;
    ma_u32 reserved;
};

// Integer predicate: same bindings as ma_filter_word_counts_nulls. When
// columns == 0 only the selection words and their counts are written.
#define MA_PRED_EQ 0u
#define MA_PRED_NE 1u
#define MA_PRED_LT 2u
#define MA_PRED_LE 3u
#define MA_PRED_GT 4u
#define MA_PRED_GE 5u
struct MAPredicateParams {
    ma_u64 rows;
    ma_u64 scalar;
    ma_u32 chunks;
    ma_u32 columns;
    ma_u32 op;
    ma_u32 reserved;
};

// AND of simple terms over single-chunk columns into a packed selection with
// no nulls. Bindings: 1 one MAChunk per input, 2 uint words (32 rows each).
// A term with a null operand fails, as SQL drops null predicates.
#define MA_CONJ_MAX_INPUTS 8u
#define MA_CONJ_MAX_TERMS 8u
#define MA_CONJ_SCALAR 0xFFFFFFFFu // rhs: compare with the term's scalar
#define MA_CONJ_VALID 16u          // op: the lhs value is valid
#define MA_CONJ_TRUE 17u           // op: the lhs Boolean is valid and true
#define MA_CONJ_FALSE 18u          // op: the lhs Boolean is valid and false
// Input kinds: signed and unsigned integers of 1, 2 and 4 bytes, int64,
// bit-packed Boolean, or none when a term only reads validity.
#define MA_CONJ_I8 0u
#define MA_CONJ_U8 1u
#define MA_CONJ_I16 2u
#define MA_CONJ_U16 3u
#define MA_CONJ_I32 4u
#define MA_CONJ_U32 5u
#define MA_CONJ_I64 6u
#define MA_CONJ_BOOL 7u
#define MA_CONJ_NONE 255u
struct MAConjunctionTerm {
    ma_u64 scalar; // sign-extended literal when rhs == MA_CONJ_SCALAR
    ma_u32 op;     // MA_PRED_* or MA_CONJ_VALID/TRUE/FALSE
    ma_u32 lhs;    // input index
    ma_u32 rhs;    // input index or MA_CONJ_SCALAR
    ma_u32 reserved;
};
struct MAConjunctionParams {
    ma_u64 rows;
    ma_u32 num_inputs;
    ma_u32 num_terms;
    ma_u32 kinds[MA_CONJ_MAX_INPUTS];
    MAConjunctionTerm terms[MA_CONJ_MAX_TERMS];
};

// Count true, valid Boolean mask bits. Bindings: 1 mask chunk table ordered
// by each chunk's first packed word, 2 zero-initialized atomic uint result.
struct MAFilterCountParams {
    ma_u64 words;    // sum of ceil(rows / unit) over chunks (usually 32 rows per unit)
    ma_u32 chunks;   // nonempty chunks
    ma_u32 groups;   // threadgroups in the grid-stride reduction
};

// Bindings as for filter_count. Each SIMD group compares one 32-row word
// of integer keys at a time, accumulating its count directly.
struct MAPredicateCountParams {
    MAFilterCountParams work;
    ma_u64 scalar;
    ma_u32 op;
    ma_u32 reserved;
};

// Vectorized projection node evaluation over MAChunk tables.
// Bindings: 1 lhs chunk table, 2 rhs chunk table, 3 out values (or bool words),
// 4 out validity bytes, 5 atomic uint[2] {error_flags, null_count}.
struct MAProjectParams {
    ma_u64 rows;
    ma_u64 scalar_bits;
    ma_u32 op;
    ma_u32 lhs_chunks;
    ma_u32 rhs_chunks;
    ma_u32 lhs_type;
    ma_u32 rhs_type;
    ma_u32 out_type;
    ma_u32 overflow_mode;
    ma_u32 reserved;
};

// Descriptor-driven filter null counting over arbitrary column counts and
// multi-chunk inputs. Bindings: 1 mask chunk table, 2 selected words,
// 3 MAFilterNullColumn descriptors, 4 tile-major uint null counts.
struct MAFilterNullColumn {
    ma_address chunks;
    ma_u32 count;
    ma_u32 reserved;
};
struct MAFilterNullParams {
    ma_u64 rows;
    ma_u32 tiles;
    ma_u32 columns;
    ma_u32 mask_chunks;
    ma_u32 emit_nulls;
};

// Descriptor-driven multi-column filter scatter and multi-chunk single-column
// scatter / validity fragments.
struct MAFilterScatterColumn {
    ma_address chunks;
    ma_mutable_address output;
    ma_u64 reserved;
    ma_u32 count;
    ma_u32 width;
};
struct MAFilterScatterParams {
    ma_u64 rows;
    ma_u32 mask_chunks;
    ma_u32 chunks;
    ma_u32 emit_nulls;
    ma_u32 columns;
};

// Variable-width binary and list segment length gather, offset write, byte
// copy, and child index expansion.
struct MASegmentGatherParams {
    ma_u64 rows;
    ma_u64 index_offset;
    ma_u32 chunks;
    ma_u32 identity;
};

// Packed multi-key sort encoding for consecutive narrow keys (<= 64 total bits).
#define MA_SORT_PACK_MAX_FIELDS 16u
struct MASortPackField {
    ma_address chunks;
    ma_address ranks;
    ma_u32 count;
    ma_u32 shift;
    ma_u32 value_bits;
    ma_u32 flags;
};
struct MASortPackParams {
    ma_u64 rows;
    ma_u32 field_count;
    ma_u32 reserved;
    MASortPackField fields[MA_SORT_PACK_MAX_FIELDS];
};

// Extended radix sort params supporting a full 64-bit flip_mask (eliminating
// ma_sort_encode_w{4,8} on single-chunk non-null integers), optional fused
// predicted-digit uint32 tile histogram output (for ma_radix_global_d0_k{4,8},
// `shift` selects the predicted digit index d_pred in [0, digits)), final-pass
// key write omission, and `out_offset` for skewed sub-range MSD CB3 scatter.
#define MA_RADIX_FLAG_IOTA_VALUES 1u
#define MA_RADIX_FLAG_WRITE_KEYS 2u
#define MA_RADIX_FLAG_WRITE_D0 4u
struct MARadixExtParams {
    ma_u64 count;
    ma_u64 key_offset;
    ma_u64 value_offset;
    ma_u64 flip_mask;
    ma_u32 tiles;
    ma_u32 shift;
    ma_u32 key_bits;
    ma_u32 digits;
    ma_u32 flags;
    ma_u32 out_offset;
};

// 2-level hierarchical 8b+8b MSD GPU radix sort with indirect Pass 2b split
// and in-threadgroup 4-bit local LSD (S6). Indirect argument words live in a
// single 80-byte buffer at 16-byte stride (each initialized to {init, 1, 1}).
#define MA_MSD_TASK_SRC_B 1u
#define MA_MSD_FLAG_WRITE_KEYS 1u
#define MA_MSD_IND_COPY 0u
#define MA_MSD_IND_256 4u
#define MA_MSD_IND_1K 8u
#define MA_MSD_IND_MID 12u
#define MA_MSD_IND_HUGE 16u
#define MA_MSD_IND_WORDS 20u
#define MA_MSD_MAX_HUGE 65536u
struct MAMsdTask {
    ma_u32 base;
    ma_u32 count;
    ma_u32 flags;    // bit 0 (MA_MSD_TASK_SRC_B): 1 = buffer B, 0 = buffer A
    ma_u32 reserved; // L2 sub-bucket slot (b * 256 + d2) for work_mid
};
struct MAMsdTile {
    ma_u32 bucket;  // L1 bucket index [0, 255]
    ma_u32 base;    // first row in buffer A
    ma_u32 count;   // rows in tile (<= 4096 for l2_tiles, <= 8192 for l2_small)
    ma_u32 t_local; // tile index inside L1 bucket [0, num_tiles)
};
struct MAMsdBucketMeta {
    ma_u32 begin;      // first row of L1 bucket in buffer A/B
    ma_u32 count;      // total rows in L1 bucket
    ma_u32 first_tile; // first tile index in tile-major l2_tile_counts
    ma_u32 num_tiles;  // number of 4096-row tiles (0 if handled outside tiled Pass 2)
};
struct MAMsdParams {
    ma_u64 flip_mask;
    ma_u32 shift;      // Pass 2 digit shift (d2 * 8)
    ma_u32 flags;      // MA_MSD_FLAG_WRITE_KEYS
    ma_u32 tile_count; // number of tiles for direct Pass 2 dispatches
    ma_u32 max_copy;   // capacity of work_copy ring
    ma_u32 max_256;    // capacity of work_256 ring
    ma_u32 max_1k;     // capacity of work_1k ring
    ma_u32 max_mid;    // capacity of work_mid ring
    ma_u32 max_huge;   // capacity of work_huge ring (<= 65536)
};

// Multi-column fixed-width gather with optional inline simd_ballot validity.
// Bindings: 1 indices (unused for identity), 2 MAGatherColumn descriptors.
struct MAGatherColumn {
    ma_address chunks;
    ma_mutable_address values_out;
    ma_mutable_address validity_out; // 0 when output column has no nulls
    ma_u32 count;
    ma_u32 width; // 1, 2, 4, 8 or 16
};
struct MAGatherMultiParams {
    ma_u64 rows;
    ma_u64 index_offset;
    ma_u32 columns;
    ma_u32 identity;
};

// Multi-column null counting over shared indices (up to 4 columns per tile group).
// Bindings: 1 indices, 2 MAFilterNullColumn descriptors, 3 tile-major uint null counts.
struct MAGatherNullParams {
    ma_u64 rows;
    ma_u64 index_offset;
    ma_u32 tiles;
    ma_u32 columns;
    ma_u32 identity;
    ma_u32 reserved;
};

// Fused CSR batch-1 preparation: endpoint range check + radix global histograms
// + guarded row counts in a single pass over rows and columns.
struct MACsrPrepParams {
    ma_u64 count;
    ma_u64 row_offset;
    ma_u64 column_offset;
    ma_u64 num_rows;
    ma_u64 num_columns;
    ma_u32 tiles;
    ma_u32 key_bits;
    ma_u32 digits;
    ma_u32 count_stride; // 1 (uint32 counts) or 2 (uint64 counts)
};

// Fused COO symmetrization emit + payload values scatter.
struct MASymmetrizeValuesParams {
    ma_u64 count;
    ma_u64 row_offset;
    ma_u64 column_offset;
    ma_u64 value_offset;
    ma_u64 vertices;
    ma_u32 value_width;
    ma_u32 reserved;
};

#endif
