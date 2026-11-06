#ifndef MA_DENSE_GROUP_REDUCE_H
#define MA_DENSE_GROUP_REDUCE_H
#include "ma_kernels.h"

struct MADenseReduceParams {
    ma_u64 rows, keys_offset, a_offset, b_offset, v_offset;
    ma_u32 tiles, cardinality, tiles_per_slice, shift;
};
#ifndef __METAL_VERSION__
static_assert(sizeof(MADenseReduceParams) == 56);
#endif
#endif
