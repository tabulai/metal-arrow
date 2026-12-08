#ifndef MA_RELATIONAL_JOIN_H
#define MA_RELATIONAL_JOIN_H
#include "ma_kernels.h"

// Bindings following params at index 0:
//   build_dense:    1 build chunk table, 2 zeroed uint slots, 3 flags + null row
//   check_sorted:   1 build chunk table, 2 uint64 sorted row positions, 3 flags
//   probe:          1 probe chunk table, 2 build chunk table, 3 dense/sorted
//                   index, 4 int64 positions, 5 zeroed uint null count
//   validity:       1 int64 positions, 2 byte-packed Arrow validity
//   gather:         1 probe, 2 build, 3 index, 4 payload chunk table,
//                   5 int64 values, 6 byte-packed validity, 7 zeroed null count
struct MALeftLookupParams {
    ma_u64 probe_rows;
    ma_u64 build_rows;
    ma_u64 dense_slots;
    ma_u32 probe_chunks;
    ma_u32 build_chunks;
    ma_u32 null_row_plus_one; // zero when build has no null (or match_nulls == 0)
    ma_u32 sorted;            // 0: uint32 dense slots, 1: uint64 sorted positions
    ma_u32 payload_chunks;
    ma_u32 key_width;
    ma_u32 match_nulls;       // 1: MA_NULL_KEYS_MATCH, 0: MA_NULL_KEYS_NEVER
    ma_u32 build_nulls;       // null build rows placed at end when sorted == 1
};
#ifndef __METAL_VERSION__
static_assert(sizeof(MALeftLookupParams) == 56);
#endif

// Fused star bindings: 1 fact key, 2 amount, 3 dimension key, 4 region
// (all chunk tables), 5 validated dimension index, 6 group slots, 7 retry.
// Retry word 0 is nonzero when the slots could not hold every group. The dense
// kernel follows it with MA_STAR_SKETCH zeroed HyperLogLog registers recording
// the regions it rejected, from which the host sizes the hash table once.
#define MA_STAR_TILE (MA_GPU_THREADS * 16u)
#define MA_STAR_DENSE_SLOTS 512u
#define MA_STAR_SKETCH_BITS 10u
#define MA_STAR_SKETCH (1u << MA_STAR_SKETCH_BITS)
// State bits written by ma_star_build_dense alongside MA_GPU_ERROR_* (bits 0..4).
#define MA_STAR_DIM_HAS_OUTSIDE 0x100u
#define MA_STAR_DIM_HAS_DENSE   0x200u
// Per-entry bit-31 tag for 1-hop dense dimension index (valid when dims < 2^31):
//   0                                    : empty slot
//   bit 31 = 1, bit 30 = 0               : matched row with null region
//   bit 31 = 1, bit 30 = 1, bits 29..0   : matched row with inline region in [0, 2^30)
//   bit 31 = 0 (nonzero)                 : dim row + 1 fallback (region < 0 or >= 2^30)
#define MA_STAR_TAG_INLINE 0x80000000u
#define MA_STAR_TAG_VALID  0x40000000u
#define MA_STAR_TAG_MASK   0x3fffffffu
struct MAFusedStarParams {
    MALeftLookupParams lookup;
    ma_u64 threshold_bits;
    ma_u32 amount_chunks, region_chunks, slots, probe_limit;
};
#ifdef __METAL_VERSION__
using ma_star_word = metal::atomic_uint;
#else
using ma_star_word = uint32_t;
#endif
struct MAStarLocalSlot {
    ma_star_word first_inv; // zero iff empty, otherwise inverted first fact row
    ma_star_word rows, lo, hi;
};
struct MAStarSlot {
    ma_star_word owner;     // sparse route: inline tagged region (bit 31=1) or dim row + 1
    ma_star_word first_inv; // zero iff empty, otherwise inverted first fact row
    ma_star_word rows, lo, hi;
};
#ifndef __METAL_VERSION__
static_assert(sizeof(MAFusedStarParams) == 80);
static_assert(sizeof(MAStarLocalSlot) == 16);
static_assert(sizeof(MAStarSlot) == 20);
#endif

// Multi-payload unique LEFT lookup gather (Arrow validity or writable pandas sentinel fill).
#define MA_LOOKUP_FILL_ARROW     0u
#define MA_LOOKUP_FILL_MINUS_ONE 1u
#define MA_LOOKUP_FILL_NAN       2u
#define MA_LOOKUP_FILL_SINT_F64  3u
#define MA_LOOKUP_FILL_UINT_F64  4u
struct MALookupGatherParams {
    MALeftLookupParams lookup;
    ma_u32 columns;
    ma_u32 count_unmatched;
};
struct MALookupGatherColumn {
    ma_address chunks;
#ifdef __METAL_VERSION__
    device uchar* values;
    device uchar* validity;
#else
    ma_u64 values;
    ma_u64 validity;
#endif
    ma_u32 count;
    ma_u32 width;
    ma_u32 fill_mode;
    ma_u32 has_validity;
};
struct MANarrowParams {
    ma_u64 rows;
    ma_u32 width;
    ma_u32 reserved;
};
#ifndef __METAL_VERSION__
static_assert(sizeof(MALookupGatherParams) == 64);
static_assert(sizeof(MALookupGatherColumn) == 40);
static_assert(sizeof(MANarrowParams) == 16);
#endif

struct MAInnerGatherParams {
    MALeftLookupParams lookup;
    ma_u32 columns;
    ma_u32 packed_stride;
    ma_address packed;
};
struct MAInnerGatherColumn {
    ma_address chunks;
#ifdef __METAL_VERSION__
    device uchar* output;
#else
    ma_u64 output;
#endif
    ma_u32 count;
    ma_u32 width;
    ma_u32 side;
    ma_u32 packed_offset;
};
#ifndef __METAL_VERSION__
static_assert(sizeof(MAInnerGatherParams) == 72);
static_assert(sizeof(MAInnerGatherColumn) == 32);
#endif

// Kind codes matching ma_join_kind in include/ma_arrow.h.
#define MA_JOIN_KIND_INNER 0u
#define MA_JOIN_KIND_LEFT  1u
#define MA_JOIN_KIND_SEMI  2u
#define MA_JOIN_KIND_ANTI  3u

// Open-addressed 64-bit hash-bucket multimap + CSR probe/expand.
// Each slot in `table` is 4 uint32 words: {owner_row_plus_1, key_lo, key_hi, count}.
// Slots [0, slots) hold valid keys (slots is a power of two >= 2 * build_rows);
// slot [slots] is the dedicated NULL bucket when match_nulls != 0.
struct MAMultimapParams {
    ma_u64 probe_rows;
    ma_u64 build_rows;
    ma_u64 out_rows;
    ma_u64 slots;
    ma_u32 probe_chunks;
    ma_u32 build_chunks;
    ma_u32 key_width;
    ma_u32 kind;
    ma_u32 match_nulls;
    ma_u32 write_slots;
    ma_u32 write_validity;
    ma_u32 unique_buckets; // 1 when max_bucket_count == 1 (read owner - 1 directly from table)
};
#ifndef __METAL_VERSION__
static_assert(sizeof(MAMultimapParams) == 64);
#endif

// Key transform tags for GPU key packing and sorted equivalence coding.
#define MA_JOIN_KEY_UNSIGNED 0u
#define MA_JOIN_KEY_SIGNED   1u
#define MA_JOIN_KEY_FLOAT    2u
#define MA_JOIN_KEY_BOOLEAN  3u
#define MA_JOIN_KEY_NULL     4u

struct MAJoinKeyField {
    ma_address chunks;
    ma_u32 count;
    ma_u32 width;
    ma_u32 transform;
    ma_u32 bit_offset;
    ma_u32 value_bits;
    ma_u32 has_null_bit;
    ma_u32 null_bit_offset;
    ma_u32 reserved;
};
struct MAJoinPackKeysParams {
    ma_u64 rows;
    ma_u32 num_keys;
    ma_u32 match_nulls;
    ma_u32 write_validity;
    ma_u32 reserved;
};
struct MAJoinEquivParams {
    ma_u64 total_rows;
    ma_u64 left_rows;
    ma_u32 num_keys;
    ma_u32 match_nulls;
};
#ifndef __METAL_VERSION__
static_assert(sizeof(MAJoinKeyField) == 40);
static_assert(sizeof(MAJoinPackKeysParams) == 24);
static_assert(sizeof(MAJoinEquivParams) == 24);
#endif

// Compaction of unique-lookup int64 positions (-1 sentinel) into INNER/SEMI/ANTI
// indexers, plus identity iota and general fixed-width writable lease gathers.
struct MALookupCompactParams {
    ma_u64 probe_rows;
    ma_u32 want_match;
    ma_u32 write_right;
};
struct MAWritableGatherParams {
    ma_u64 rows;
    ma_u32 columns;
    ma_u32 has_left_indices;
};
#ifndef __METAL_VERSION__
static_assert(sizeof(MALookupCompactParams) == 16);
static_assert(sizeof(MAWritableGatherParams) == 16);
#endif
#endif
