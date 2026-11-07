#ifndef MA_GROUP_LAYOUT_H
#define MA_GROUP_LAYOUT_H
#include "ma_kernels.h"

// pack: key0, key1, packed keys, domain slots, invalid code flag.
// starts: sorted packed keys, domain slots.
struct MAGroupLayoutParams {
    ma_u64 rows, key0_offset, key1_offset;
    ma_u32 cardinality0, cardinality1;
};
#ifndef __METAL_VERSION__
static_assert(sizeof(MAGroupLayoutParams) == 32);
#endif
#endif
