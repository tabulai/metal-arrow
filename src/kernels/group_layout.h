#ifndef MA_GROUP_LAYOUT_H
#define MA_GROUP_LAYOUT_H
#include "ma_kernels.h"

#define MA_GROUP_LAYOUT_TG_COUNT_MAX   1024u
#define MA_GROUP_LAYOUT_TG_SCATTER_MAX 512u

struct MAGroupLayoutParams {
    ma_u64 rows, key0_offset, key1_offset, value_offset;
    ma_u32 cardinality0, cardinality1, domain, reserved;
};
#ifndef __METAL_VERSION__
static_assert(sizeof(MAGroupLayoutParams) == 48);
#endif
#endif
