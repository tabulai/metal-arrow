#ifndef MA_GROUP_RANGE_H
#define MA_GROUP_RANGE_H
#include "ma_kernels.h"

// Update binds key, maximum and minimum MAChunk tables, slots and a bounds
// flag (buffers 1..5). Counts binds slots and packed 64-bit counts (21-bit
// observed, null_max and null_min fields). Emit binds slots, scanned counts,
// group keys, maxima and minima. Validity binds emitted keys, scanned counts,
// maxima validity and minima validity.
struct MAGroupRangeParams {
    ma_u32 rows, cardinality, key_chunks, max_chunks;
    ma_u32 min_chunks, out_count, want_max, want_min;
};
#ifdef __METAL_VERSION__
using ma_range_word = metal::atomic_uint;
#else
using ma_range_word = uint32_t;
#endif
struct MAGroupRangeSlot {
    ma_range_word maximum, minimum; // larger unsigned rank wins for both extrema
    ma_range_word flags;            // observed empty row or a valid zero rank
};
#ifndef __METAL_VERSION__
static_assert(sizeof(MAGroupRangeParams) == 32);
static_assert(sizeof(MAGroupRangeSlot) == 12);
#endif
#endif
