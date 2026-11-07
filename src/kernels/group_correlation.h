#ifndef MA_GROUP_CORRELATION_H
#define MA_GROUP_CORRELATION_H
#include "ma_kernels.h"

// Buffers 1–6: key0, key1, x, y, domain slots, invalid-code flag.
struct MAGroupCorrParams {
    ma_u64 rows, key0_offset, key1_offset, x_offset, y_offset;
    ma_u32 cardinality0, cardinality1;
};
#ifndef __METAL_VERSION__
static_assert(sizeof(MAGroupCorrParams) == 48);
#endif
#endif
