#pragma once
#include "ma_kernels.h"

// Inputs 1..7 are day, two category codes, units, price, discount and tax.
// Output 8 holds one subtotal per SIMD group and category. Buffer 9 is
// a range error word. A rejected input repeats on the general plan.
struct MAPriceParams {
    ma_u32 rows;
    ma_u32 cutoff_bits;
};
#define MA_PRICE_CATEGORIES 6u
#define MA_PRICE_ROUNDS 32u
struct MAPriceTotal {
    ma_u64 discounted, charge, price;
    ma_u32 units, discount, count, reserved;
};

// Filtered sum of price times discount. Inputs 1..4 are day, discount,
// quantity and price. Output 5 contains one subtotal per SIMD group.
struct MADiscountParams {
    ma_u32 rows, first_day_bits, end_day_bits, min_rate, max_rate, units_limit_bits;
};
#define MA_DISCOUNT_ROUNDS 16u
struct MADiscountTotal {
    ma_u64 revenue;
    ma_u32 count, invalid;
};
