#ifndef MA_RELATIONAL_GROUP_H
#define MA_RELATIONAL_GROUP_H
#include "ma_kernels.h"

// Bindings 1/2: key/value MAChunk tables. 3: zeroed group table. 4: retry flag.
// A counted table has slots + 1 MAGroupSlots (last is the null key), followed
// by one MAGroupCounts for each slot. A sum-only table has just slots MAGroupSlots.
// The low-cardinality kernel handles one row tile per threadgroup. The general
// route claims slots by a row id so neither 64-bit atomics nor locks are needed.
#define MA_GROUP_TILE (MA_GPU_THREADS * 16u)
struct MAGroupSumParams {
    ma_u32 rows, key_chunks, value_chunks, slots;
    ma_u32 probe_limit, with_counts;
};
#ifdef __METAL_VERSION__
using ma_group_word = metal::atomic_uint;
#else
using ma_group_word = uint32_t;
#endif
struct MAGroupSlot {
    ma_group_word owner;        // general route: a representative row + 1
    ma_group_word first_inv;    // ~first row; zero iff group absent
    ma_group_word lo, mid, hi; // exact signed 96-bit sum for fewer than 2^32 inputs
};
struct MAGroupCounts {
    ma_group_word rows, valid;
};
#ifndef __METAL_VERSION__
static_assert(sizeof(MAGroupCounts) == 8);
static_assert(sizeof(MAGroupSumParams) == 24);
static_assert(sizeof(MAGroupSlot) == 20);
#endif
#endif
