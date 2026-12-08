#pragma once

#include "ma/detail/storage.hpp"

namespace ma::detail::cpu {
void segment_median_stddev(ma_context* ctx, const ma_fixed_width_view& offsets,
                           const ma_fixed_width_view* positions, const ma_fixed_width_view& values,
                           ma_fixed_width_result* median, ma_fixed_width_result* stddev,
                           ma_fixed_width_result* variance = nullptr, bool relaxed_fp = false);

void segment_binary_i32(ma_context* ctx, const ma_fixed_width_view& offsets,
                        const ma_fixed_width_view* positions, const ma_fixed_width_view& x,
                        const ma_fixed_width_view& y, uint32_t op, ma_fixed_width_result* out);
} // namespace ma::detail::cpu
