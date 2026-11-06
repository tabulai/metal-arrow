#ifndef MA_GROUP_TOP2_H
#define MA_GROUP_TOP2_H
#include "ma_kernels.h"

// Prefix and row selection: 1/2 are key and value MAChunk tables, 3 the
// zero-initialized slots, 4 a bounds-error word. Count binds slots and tile
// counts; emit binds slots, scanned tile offsets and the final uint64 positions.
struct MAGroupTop2Params {
    ma_u32 rows, cardinality, key_chunks, value_chunks;
};
#ifdef __METAL_VERSION__
using ma_top2_word = metal::atomic_uint;
#else
using ma_top2_word = uint32_t;
#endif
struct MAGroupTop2Slot {
    ma_top2_word high0, high1; // top two high words of the numeric ranks, with multiplicity
    ma_top2_word row0, row1;   // top two distinct row positions, one-based; zero is empty
};
#ifndef __METAL_VERSION__
static_assert(sizeof(MAGroupTop2Params) == 16);
static_assert(sizeof(MAGroupTop2Slot) == 16);
#endif
#endif
