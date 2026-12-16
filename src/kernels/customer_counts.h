#pragma once
#include "ma_kernels.h"

// Order pass: customer keys, packed exclusion bits, counts, error.
// Customer pass: dense customer keys, counts, distribution, error.
// Both passes use one uint32 counter per key or histogram bucket.
struct MACustomerCountParams {
    ma_u32 orders;
    ma_u32 customers;
};

#define MA_CUSTOMER_BUCKETS MA_GPU_THREADS
#define MA_CUSTOMER_TILE (8u * MA_GPU_THREADS)
