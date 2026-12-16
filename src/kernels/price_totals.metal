#include <metal_stdlib>
#include "price_totals.h"
using namespace metal;

// A SIMD group processes at most 1024 rows. Split sums before the SIMD
// reduction to keep all lane additions in range on 32-bit SIMD hardware.
inline ulong2 price_sum(ulong2 value) {
    uint2 lo = simd_sum(uint2(value) & 0x3ffffffu);
    uint2 hi = simd_sum(uint2(value >> 26));
    return ulong2(lo) + (ulong2(hi) << 26);
}

kernel void ma_price_totals(constant MAPriceParams& p [[buffer(0)]],
                            device const int* day [[buffer(1)]],
                            device const int* category [[buffer(2)]],
                            device const int* status [[buffer(3)]],
                            device const ulong* units [[buffer(4)]],
                            device const ulong* price [[buffer(5)]],
                            device const ulong* discount [[buffer(6)]],
                            device const ulong* tax [[buffer(7)]],
                            device MAPriceTotal* parts [[buffer(8)]],
                            device atomic_uint* error [[buffer(9)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint4 narrow[MA_PRICE_CATEGORIES] = {};
    ulong2 wide[MA_PRICE_CATEGORIES] = {};
    uint invalid = 0;
    const uint start = group * (MA_GPU_THREADS * MA_PRICE_ROUNDS) + tid;
    for (uint r = 0; r < MA_PRICE_ROUNDS; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows || day[i] > as_type<int>(p.cutoff_bits)) continue;
        const uint a = uint(category[i]), b = uint(status[i]);
        const ulong q = units[i], v = price[i], d = discount[i], t = tax[i];
        // Input bounds ensure v * (100 - d) fits in a uint and charge
        // fits in 40 bits. Unsigned comparisons also reject negative data.
        invalid |= uint(a >= 3 || b >= 2 || q > 4194303ul || v > 42949672ul || d > 100 || t > 100);
        const uint code = 2 * a + b;
        const uint net = uint(v) * (100u - uint(d));
        const ulong gross = ulong(net) * (100u + uint(t));
        #pragma clang loop unroll(full)
        for (uint k = 0; k < MA_PRICE_CATEGORIES; ++k) {
            if (code == k) {
                narrow[k] += uint4(uint(q), uint(v), uint(d), 1);
                wide[k] += ulong2(net, gross);
            }
        }
    }
    if (invalid) atomic_store_explicit(error, 1u, memory_order_relaxed);
    const uint base = (group * MA_GPU_SIMD_GROUPS + simd) * MA_PRICE_CATEGORIES;
    for (uint k = 0; k < MA_PRICE_CATEGORIES; ++k) {
        // 32 prices fit in one lane, but the combined sum needs 36 bits.
        const uint3 n = simd_sum(narrow[k].xzw);
        const ulong2 w = price_sum(wide[k]);
        const uint upper = simd_sum(narrow[k].y >> 26);
        const uint lower = simd_sum(narrow[k].y & 0x3ffffffu);
        if (lane == 0)
            parts[base + k] = {w.x, w.y, ulong(lower) + (ulong(upper) << 26), n.x, n.y, n.z, 0};
    }
}

kernel void ma_discount_total(constant MADiscountParams& p [[buffer(0)]],
                              device const int* day [[buffer(1)]],
                              device const long* discount [[buffer(2)]],
                              device const long* units [[buffer(3)]],
                              device const ulong* price [[buffer(4)]],
                              device MADiscountTotal* parts [[buffer(5)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint start = group * (MA_GPU_THREADS * MA_DISCOUNT_ROUNDS) + tid;
    ulong total = 0;
    uint count = 0, invalid = 0;
    // Test the date first. The other columns only matter inside the window.
    for (uint r = 0; r < MA_DISCOUNT_ROUNDS; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows || day[i] < as_type<int>(p.first_day_bits) || day[i] >= as_type<int>(p.end_day_bits))
            continue;
        const long d = discount[i];
        if (d < long(p.min_rate) || d > long(p.max_rate) || units[i] >= as_type<int>(p.units_limit_bits))
            continue;
        // Negative and wider prices are handled by the general expression plan.
        const ulong v = price[i];
        invalid |= uint(v > 0xfffffffful);
        total += ulong(uint(v)) * uint(d);
        ++count;
    }
    // 16 products of a 32-bit price and a 16-bit rate fit in 52 bits.
    // Both halves can therefore be summed over 32 lanes without overflow.
    const uint4 sums = simd_sum(uint4(uint(total) & 0x3ffffffu, uint(total >> 26), count, invalid));
    if (lane == 0)
        parts[group * MA_GPU_SIMD_GROUPS + simd] = {
            ulong(sums.x) + (ulong(sums.y) << 26), sums.z, sums.w};
}
