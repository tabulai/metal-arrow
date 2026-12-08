#ifndef MA_GROUP_CORRELATION_H
#define MA_GROUP_CORRELATION_H
#include "ma_kernels.h"

// Direct threadgroup correlation table cap: 240 * 60 B = 14,400 B <= 16,384 B
// (leaves 1,984 B headroom under MTL_SHADER_VALIDATION=1).
#define MA_GROUP_CORR_TG_MAX_SLOTS 240u

struct MAGroupCorrParams {
    ma_u64 rows, key0_offset, key1_offset, x_offset, y_offset;
    ma_u32 cardinality0, cardinality1, domain, replicas;
    ma_u32 grid_groups, slot_words;
};
#ifndef __METAL_VERSION__
static_assert(sizeof(MAGroupCorrParams) == 64);
#endif
#endif
