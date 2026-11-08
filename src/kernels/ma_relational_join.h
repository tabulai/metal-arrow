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
// Membership reuses this layout, but dense index is a bitset and null_row_plus_one
// is Boolean: build binds 1 build, 2 atomic uint bitset, 3 flags + any null;
// probe binds 1 probe, 2 build, 3 bitset/sorted positions, 4 Boolean value bitmap.
// Speculative dense probe binds 1 probe, 2 bitset, 3 completed build state,
// 4 Boolean value bitmap; a range flag invalidates the private attempt.
struct MALeftLookupParams {
    ma_u64 probe_rows;
    ma_u64 build_rows;
    ma_u32 probe_chunks;
    ma_u32 build_chunks;
    ma_u32 null_row_plus_one; // zero when nulls cannot match
    ma_u32 sorted_rows;       // 0: dense slots; otherwise size of the sorted non-null prefix
    ma_u32 payload_chunks;
    ma_u32 nulls_equal;
};
// Fused star bindings: 1 fact key, 2 amount, 3 dimension key, 4 region
// (all chunk tables), 5 validated dimension index, 6 group slots, 7 retry.
#define MA_STAR_TILE (MA_GPU_THREADS * 16u)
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
struct MAStarSlot {
    ma_star_word owner;     // sparse route: a dimension row + 1, pointing to its immutable region
    ma_star_word first_inv; // zero iff empty, otherwise inverted first fact row
    ma_star_word rows, lo, hi;
};
#ifndef __METAL_VERSION__
static_assert(sizeof(MAFusedStarParams) == 64);
static_assert(sizeof(MAStarSlot) == 20);
static_assert(sizeof(MALeftLookupParams) == 40);
#endif
#endif
