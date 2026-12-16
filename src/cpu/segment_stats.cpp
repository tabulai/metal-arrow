// Independent groups can be reduced in parallel once their row order is known.
#include "ma/detail/segment_stats.hpp"
#include "ma/detail/sort.hpp"
#include "ma/detail/views.hpp"
#include "ma/detail/correlation.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <thread>
#include <type_traits>
#include <vector>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace ma::detail::cpu {
namespace {
constexpr unsigned max_lanes = 32;
constexpr double quiet_nan = std::bit_cast<double>(uint64_t{0x7ff8000000000000});

ValidatedView index_view(ma_context* ctx, const ma_fixed_width_view* input) {
    auto view = plain_view(ctx, input, "segment indices cannot have validity");
    if (input->byte_width != 4 && input->byte_width != 8)
        throw Error(MA_EINVAL, "segment indices require unsigned 4- or 8-byte storage");
    return view;
}

template<class T> T at(const uint8_t* base, uint64_t row) {
    T value;
    std::memcpy(&value, base + row * sizeof(T), sizeof(T));
    return value;
}

[[gnu::always_inline]] inline uint64_t float_to_ordered(double x) noexcept {
    const uint64_t b = std::bit_cast<uint64_t>(x);
    constexpr uint64_t sign = uint64_t{1} << 63;
    return (b & sign) ? ~b : (b ^ sign);
}

[[gnu::always_inline]] inline double ordered_to_float(uint64_t u) noexcept {
    constexpr uint64_t sign = uint64_t{1} << 63;
    const uint64_t b = (u & sign) ? (u ^ sign) : ~u;
    return std::bit_cast<double>(b);
}

[[gnu::always_inline]] inline uint64_t load_u64(const uint8_t* raw, uint64_t idx) noexcept {
    uint64_t v;
    std::memcpy(&v, raw + idx * sizeof(uint64_t), sizeof(uint64_t));
    return v;
}

[[gnu::always_inline]] inline void store_u64(uint8_t* raw, uint64_t idx, uint64_t v) noexcept {
    std::memcpy(raw + idx * sizeof(uint64_t), &v, sizeof(uint64_t));
}

double median_of(double* values, uint64_t count) {
    // NaNs are already absent. float_to_ordered preserves exact IEEE-754 order
    // including -0.0 (0x7fff...ffff) < +0.0 (0x8000...0000).
    if (count == 1) return values[0];
    if (count == 2) {
        const uint64_t u0 = float_to_ordered(values[0]);
        const uint64_t u1 = float_to_ordered(values[1]);
        const double lower = ordered_to_float(std::min(u0, u1));
        const double upper = ordered_to_float(std::max(u0, u1));
        const double result = std::midpoint(lower, upper);
        return std::isnan(result) ? quiet_nan : result;
    }
    const uint64_t mid = count / 2;
    const bool even = (count % 2) == 0;
    if (count < 256) {
        uint64_t buf[256];
        for (uint64_t i = 0; i < count; ++i) buf[i] = float_to_ordered(values[i]);
        std::nth_element(buf, buf + mid, buf + count);
        const double upper = ordered_to_float(buf[mid]);
        if (!even) return upper;
        const double lower = ordered_to_float(*std::max_element(buf, buf + mid));
        const double result = std::midpoint(lower, upper);
        return std::isnan(result) ? quiet_nan : result;
    }

    auto* raw = reinterpret_cast<uint8_t*>(values);
    for (uint64_t i = 0; i < count; ++i) store_u64(raw, i, float_to_ordered(values[i]));

    uint64_t cur_n = count;
    uint64_t k = mid;
    uint64_t prev_val = 0;
    uint64_t hi_val = 0;
    bool have_prev = false;
    bool found_hi = false;
    int shift = 56;

    for (; shift >= 0 && cur_n >= 64; shift -= 8) {
        if (k == 0) {
            uint64_t mn = load_u64(raw, 0);
            for (uint64_t i = 1; i < cur_n; ++i) mn = std::min(mn, load_u64(raw, i));
            hi_val = mn;
            found_hi = true;
            break;
        }
        if (k == cur_n - 1 && (!even || have_prev)) {
            uint64_t mx = load_u64(raw, 0);
            for (uint64_t i = 1; i < cur_n; ++i) mx = std::max(mx, load_u64(raw, i));
            hi_val = mx;
            found_hi = true;
            break;
        }
        uint64_t hist[256]{};
        if (cur_n >= 1024) {
            uint64_t h1[256]{}, h2[256]{}, h3[256]{};
            uint64_t i = 0;
            for (; i + 4 <= cur_n; i += 4) {
                ++hist[(load_u64(raw, i) >> shift) & 0xFFu];
                ++h1[(load_u64(raw, i + 1) >> shift) & 0xFFu];
                ++h2[(load_u64(raw, i + 2) >> shift) & 0xFFu];
                ++h3[(load_u64(raw, i + 3) >> shift) & 0xFFu];
            }
            for (; i < cur_n; ++i) ++hist[(load_u64(raw, i) >> shift) & 0xFFu];
            for (unsigned d = 0; d < 256; ++d) hist[d] += h1[d] + h2[d] + h3[d];
        } else {
            for (uint64_t i = 0; i < cur_n; ++i) ++hist[(load_u64(raw, i) >> shift) & 0xFFu];
        }
        uint64_t prefix = 0;
        unsigned b = 0;
        for (; b < 256; ++b) {
            if (prefix + hist[b] > k) break;
            prefix += hist[b];
        }
        if (hist[b] == cur_n) continue;
        uint64_t write = 0;
        if (even && !have_prev && k == prefix) {
            unsigned pb = b - 1;
            while (hist[pb] == 0) --pb;
            uint64_t max_below = 0;
            for (uint64_t i = 0; i < cur_n; ++i) {
                const uint64_t u = load_u64(raw, i);
                const unsigned d = static_cast<unsigned>((u >> shift) & 0xFFu);
                if (d == b) store_u64(raw, write++, u);
                else if (d == pb && u > max_below) max_below = u;
            }
            prev_val = max_below;
            have_prev = true;
        } else {
            for (uint64_t i = 0; i < cur_n; ++i) {
                const uint64_t u = load_u64(raw, i);
                if (((u >> shift) & 0xFFu) == b) store_u64(raw, write++, u);
            }
        }
        cur_n = write;
        k -= prefix;
    }

    if (!found_hi) {
        if (shift < 0) {
            hi_val = load_u64(raw, 0);
            if (even && !have_prev) prev_val = hi_val;
        } else {
            uint64_t tail[64];
            for (uint64_t i = 0; i < cur_n; ++i) tail[i] = load_u64(raw, i);
            std::nth_element(tail, tail + k, tail + cur_n);
            hi_val = tail[k];
            if (even && !have_prev) prev_val = *std::max_element(tail, tail + k);
        }
    }

    const double upper = ordered_to_float(hi_val);
    if (!even) return upper;
    const double lower = ordered_to_float(prev_val);
    const double result = std::midpoint(lower, upper);
    return std::isnan(result) ? quiet_nan : result;
}

template<class Term> double compensated_sum(uint64_t count, Term term) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    double total = 0, error = 0;
    for (uint64_t i = 0; i < count; ++i) {
        const double adjusted = term(i) - error;
        const double next = total + adjusted;
        error = (next - total) - adjusted;
        total = next;
    }
    return total;
}

[[gnu::always_inline]] inline void neumaier_add(double& sum, double& comp, double x) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const double t = sum + x;
    if (std::abs(sum) >= std::abs(x)) comp += (sum - t) + x;
    else comp += (x - t) + sum;
    sum = t;
}

#if defined(__aarch64__) || defined(__ARM_NEON)
[[gnu::always_inline]] inline void kahan_neon_step(float64x2_t& s, float64x2_t& c, float64x2_t x) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const float64x2_t y = vsubq_f64(x, c);
    const float64x2_t t = vaddq_f64(s, y);
    c = vsubq_f64(vsubq_f64(t, s), y);
    s = t;
}
#endif

// FP-A1 (ADR 0023): deterministic 4x2 (8-lane) NEON Kahan summation with
// fp contract disabled and Neumaier lane reduction.
double relaxed_sum_shifted(const double* values, uint64_t count, double center) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    double s_arr[8]{}, c_arr[8]{};
    uint64_t i = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
    const float64x2_t vcenter = vdupq_n_f64(center);
    float64x2_t s0 = vdupq_n_f64(0.0), c0 = vdupq_n_f64(0.0);
    float64x2_t s1 = vdupq_n_f64(0.0), c1 = vdupq_n_f64(0.0);
    float64x2_t s2 = vdupq_n_f64(0.0), c2 = vdupq_n_f64(0.0);
    float64x2_t s3 = vdupq_n_f64(0.0), c3 = vdupq_n_f64(0.0);
    for (; i + 8 <= count; i += 8) {
        kahan_neon_step(s0, c0, vsubq_f64(vld1q_f64(values + i + 0), vcenter));
        kahan_neon_step(s1, c1, vsubq_f64(vld1q_f64(values + i + 2), vcenter));
        kahan_neon_step(s2, c2, vsubq_f64(vld1q_f64(values + i + 4), vcenter));
        kahan_neon_step(s3, c3, vsubq_f64(vld1q_f64(values + i + 6), vcenter));
    }
    vst1q_f64(s_arr + 0, s0); vst1q_f64(c_arr + 0, c0);
    vst1q_f64(s_arr + 2, s1); vst1q_f64(c_arr + 2, c1);
    vst1q_f64(s_arr + 4, s2); vst1q_f64(c_arr + 4, c2);
    vst1q_f64(s_arr + 6, s3); vst1q_f64(c_arr + 6, c3);
#else
    for (; i + 8 <= count; i += 8) {
        for (int k = 0; k < 8; ++k) {
            const double y = (values[i + k] - center) - c_arr[k];
            const double t = s_arr[k] + y;
            c_arr[k] = (t - s_arr[k]) - y;
            s_arr[k] = t;
        }
    }
#endif
    double total = 0.0, comp = 0.0;
    for (int k = 0; k < 8; ++k) neumaier_add(total, comp, s_arr[k]);
    for (int k = 0; k < 8; ++k) neumaier_add(total, comp, -c_arr[k]);
    for (; i < count; ++i) neumaier_add(total, comp, values[i] - center);
    return total + comp;
}

double relaxed_sum_sq_shifted(const double* values, uint64_t count, double center, double mean) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    double s_arr[8]{}, c_arr[8]{};
    uint64_t i = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
    const float64x2_t vcenter = vdupq_n_f64(center);
    const float64x2_t vmean = vdupq_n_f64(mean);
    float64x2_t s0 = vdupq_n_f64(0.0), c0 = vdupq_n_f64(0.0);
    float64x2_t s1 = vdupq_n_f64(0.0), c1 = vdupq_n_f64(0.0);
    float64x2_t s2 = vdupq_n_f64(0.0), c2 = vdupq_n_f64(0.0);
    float64x2_t s3 = vdupq_n_f64(0.0), c3 = vdupq_n_f64(0.0);
    for (; i + 8 <= count; i += 8) {
        const float64x2_t r0 = vsubq_f64(vsubq_f64(vld1q_f64(values + i + 0), vcenter), vmean);
        const float64x2_t r1 = vsubq_f64(vsubq_f64(vld1q_f64(values + i + 2), vcenter), vmean);
        const float64x2_t r2 = vsubq_f64(vsubq_f64(vld1q_f64(values + i + 4), vcenter), vmean);
        const float64x2_t r3 = vsubq_f64(vsubq_f64(vld1q_f64(values + i + 6), vcenter), vmean);
        kahan_neon_step(s0, c0, vmulq_f64(r0, r0));
        kahan_neon_step(s1, c1, vmulq_f64(r1, r1));
        kahan_neon_step(s2, c2, vmulq_f64(r2, r2));
        kahan_neon_step(s3, c3, vmulq_f64(r3, r3));
    }
    vst1q_f64(s_arr + 0, s0); vst1q_f64(c_arr + 0, c0);
    vst1q_f64(s_arr + 2, s1); vst1q_f64(c_arr + 2, c1);
    vst1q_f64(s_arr + 4, s2); vst1q_f64(c_arr + 4, c2);
    vst1q_f64(s_arr + 6, s3); vst1q_f64(c_arr + 6, c3);
#else
    for (; i + 8 <= count; i += 8) {
        for (int k = 0; k < 8; ++k) {
            const double r = (values[i + k] - center) - mean;
            const double y = (r * r) - c_arr[k];
            const double t = s_arr[k] + y;
            c_arr[k] = (t - s_arr[k]) - y;
            s_arr[k] = t;
        }
    }
#endif
    double total = 0.0, comp = 0.0;
    for (int k = 0; k < 8; ++k) neumaier_add(total, comp, s_arr[k]);
    for (int k = 0; k < 8; ++k) neumaier_add(total, comp, -c_arr[k]);
    for (; i < count; ++i) {
        const double r = (values[i] - center) - mean;
        neumaier_add(total, comp, r * r);
    }
    const double sum = total + comp;
    return sum < 0.0 ? 0.0 : sum;
}

double relaxed_sum_scaled(const double* values, uint64_t count, double center, double scale) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    double s_arr[8]{}, c_arr[8]{};
    uint64_t i = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
    const float64x2_t vcenter = vdupq_n_f64(center);
    const float64x2_t vscale = vdupq_n_f64(scale);
    float64x2_t s0 = vdupq_n_f64(0.0), c0 = vdupq_n_f64(0.0);
    float64x2_t s1 = vdupq_n_f64(0.0), c1 = vdupq_n_f64(0.0);
    float64x2_t s2 = vdupq_n_f64(0.0), c2 = vdupq_n_f64(0.0);
    float64x2_t s3 = vdupq_n_f64(0.0), c3 = vdupq_n_f64(0.0);
    for (; i + 8 <= count; i += 8) {
        kahan_neon_step(s0, c0, vdivq_f64(vsubq_f64(vld1q_f64(values + i + 0), vcenter), vscale));
        kahan_neon_step(s1, c1, vdivq_f64(vsubq_f64(vld1q_f64(values + i + 2), vcenter), vscale));
        kahan_neon_step(s2, c2, vdivq_f64(vsubq_f64(vld1q_f64(values + i + 4), vcenter), vscale));
        kahan_neon_step(s3, c3, vdivq_f64(vsubq_f64(vld1q_f64(values + i + 6), vcenter), vscale));
    }
    vst1q_f64(s_arr + 0, s0); vst1q_f64(c_arr + 0, c0);
    vst1q_f64(s_arr + 2, s1); vst1q_f64(c_arr + 2, c1);
    vst1q_f64(s_arr + 4, s2); vst1q_f64(c_arr + 4, c2);
    vst1q_f64(s_arr + 6, s3); vst1q_f64(c_arr + 6, c3);
#else
    for (; i + 8 <= count; i += 8) {
        for (int k = 0; k < 8; ++k) {
            const double y = (values[i + k] - center) / scale - c_arr[k];
            const double t = s_arr[k] + y;
            c_arr[k] = (t - s_arr[k]) - y;
            s_arr[k] = t;
        }
    }
#endif
    double total = 0.0, comp = 0.0;
    for (int k = 0; k < 8; ++k) neumaier_add(total, comp, s_arr[k]);
    for (int k = 0; k < 8; ++k) neumaier_add(total, comp, -c_arr[k]);
    for (; i < count; ++i) neumaier_add(total, comp, (values[i] - center) / scale);
    return total + comp;
}

double relaxed_sum_sq_scaled(const double* values, uint64_t count, double center, double scale, double mean) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    double s_arr[8]{}, c_arr[8]{};
    uint64_t i = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
    const float64x2_t vcenter = vdupq_n_f64(center);
    const float64x2_t vscale = vdupq_n_f64(scale);
    const float64x2_t vmean = vdupq_n_f64(mean);
    float64x2_t s0 = vdupq_n_f64(0.0), c0 = vdupq_n_f64(0.0);
    float64x2_t s1 = vdupq_n_f64(0.0), c1 = vdupq_n_f64(0.0);
    float64x2_t s2 = vdupq_n_f64(0.0), c2 = vdupq_n_f64(0.0);
    float64x2_t s3 = vdupq_n_f64(0.0), c3 = vdupq_n_f64(0.0);
    for (; i + 8 <= count; i += 8) {
        const float64x2_t r0 = vsubq_f64(vdivq_f64(vsubq_f64(vld1q_f64(values + i + 0), vcenter), vscale), vmean);
        const float64x2_t r1 = vsubq_f64(vdivq_f64(vsubq_f64(vld1q_f64(values + i + 2), vcenter), vscale), vmean);
        const float64x2_t r2 = vsubq_f64(vdivq_f64(vsubq_f64(vld1q_f64(values + i + 4), vcenter), vscale), vmean);
        const float64x2_t r3 = vsubq_f64(vdivq_f64(vsubq_f64(vld1q_f64(values + i + 6), vcenter), vscale), vmean);
        kahan_neon_step(s0, c0, vmulq_f64(r0, r0));
        kahan_neon_step(s1, c1, vmulq_f64(r1, r1));
        kahan_neon_step(s2, c2, vmulq_f64(r2, r2));
        kahan_neon_step(s3, c3, vmulq_f64(r3, r3));
    }
    vst1q_f64(s_arr + 0, s0); vst1q_f64(c_arr + 0, c0);
    vst1q_f64(s_arr + 2, s1); vst1q_f64(c_arr + 2, c1);
    vst1q_f64(s_arr + 4, s2); vst1q_f64(c_arr + 4, c2);
    vst1q_f64(s_arr + 6, s3); vst1q_f64(c_arr + 6, c3);
#else
    for (; i + 8 <= count; i += 8) {
        for (int k = 0; k < 8; ++k) {
            const double r = (values[i + k] - center) / scale - mean;
            const double y = (r * r) - c_arr[k];
            const double t = s_arr[k] + y;
            c_arr[k] = (t - s_arr[k]) - y;
            s_arr[k] = t;
        }
    }
#endif
    double total = 0.0, comp = 0.0;
    for (int k = 0; k < 8; ++k) neumaier_add(total, comp, s_arr[k]);
    for (int k = 0; k < 8; ++k) neumaier_add(total, comp, -c_arr[k]);
    for (; i < count; ++i) {
        const double r = (values[i] - center) / scale - mean;
        neumaier_add(total, comp, r * r);
    }
    const double sum = total + comp;
    return sum < 0.0 ? 0.0 : sum;
}

std::pair<double, double> sample_spread_relaxed(const double* values, uint64_t count, double low, double high) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!std::isfinite(low) || !std::isfinite(high)) return {quiet_nan, quiet_nan};
    if (low == high) return {0., 0.};
    const double center = std::midpoint(low, high);
    const double spread = std::max(high - center, center - low);
    if (!(spread > 0x1p400 || spread < 0x1p-400)) {
        const double mean = relaxed_sum_shifted(values, count, center) / static_cast<double>(count);
        const double norm_var = relaxed_sum_sq_shifted(values, count, center, mean) / static_cast<double>(count - 1);
        return {std::sqrt(norm_var), norm_var};
    }
    const double scale = spread;
    const double mean = relaxed_sum_scaled(values, count, center, scale) / static_cast<double>(count);
    const double norm_var = relaxed_sum_sq_scaled(values, count, center, scale, mean) / static_cast<double>(count - 1);
    const double sd = scale * std::sqrt(norm_var);
    const double var = (scale * scale) * norm_var;
    return {sd, var};
}

// FP-A3 (ADR 0023): exact unsigned __int128 moments for int32 (n <= UINT32_MAX).
// Signed __int128 overflows at n = 2^32-1, d = 2^32-1; unsigned __int128 bounds
// n * xx < 2^126 and sx^2 < 2^126 with exact non-negative difference by Cauchy-Schwarz.
std::pair<double, double> sample_spread_i32_moments(uint64_t n, int64_t sx, unsigned __int128 xx) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (n < 2) return {0., 0.};
    const unsigned __int128 abs_sx =
        sx < 0 ? (static_cast<unsigned __int128>(-(sx + 1)) + 1u)
               : static_cast<unsigned __int128>(sx);
    const unsigned __int128 num = static_cast<unsigned __int128>(n) * xx - abs_sx * abs_sx;
    if (num == 0) return {0., 0.};
    const unsigned __int128 den = static_cast<unsigned __int128>(n) * static_cast<unsigned __int128>(n - 1);
    const double var = static_cast<double>(num) / static_cast<double>(den);
    return {std::sqrt(var), var};
}

std::pair<double, double> sample_spread(const double* values, uint64_t count, double low, double high) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!std::isfinite(low) || !std::isfinite(high)) return {quiet_nan, quiet_nan};
    if (low == high) return {0., 0.};
    // A shifted two-pass mean retains the spread of closely spaced values at
    // large offsets. For extreme magnitudes normalize BEFORE squaring, so a
    // representable deviation can survive even if its variance cannot.
    const double center = std::midpoint(low, high);
    const double spread = std::max(high - center, center - low);
    if (!(spread > 0x1p400 || spread < 0x1p-400)) {
        // Bit-exact fast path for scale == 1.0 (eliminates 2 fdivs/row).
        const double mean = compensated_sum(count, [&](uint64_t i) { return values[i] - center; }) /
                            static_cast<double>(count);
        const double norm_var = compensated_sum(count, [&](uint64_t i) {
            const double residual = (values[i] - center) - mean;
            return residual * residual;
        }) / static_cast<double>(count - 1);
        return {std::sqrt(norm_var), norm_var};
    }
    const double scale = spread;
    const auto delta = [&](uint64_t i) { return (values[i] - center) / scale; };
    const double mean = compensated_sum(count, delta) / static_cast<double>(count);
    const auto square = [&](uint64_t i) {
        const double residual = delta(i) - mean;
        return residual * residual;
    };
    const double norm_var = compensated_sum(count, square) / static_cast<double>(count - 1);
    const double sd = scale * std::sqrt(norm_var);
    const double var = (scale * scale) * norm_var;
    return {sd, var};
}

struct GroupSize {
    uint64_t len = 0;
    uint64_t group = 0;
};

struct WorkerSlot {
    uint64_t scratch_offset = 0;
    uint64_t large_group = UINT64_MAX;
};

unsigned lane_count(uint64_t rows, uint64_t groups) {
    return static_cast<unsigned>(std::max<uint64_t>(1, std::min({rows / 8192 + 1, groups,
            uint64_t(max_lanes), uint64_t(std::thread::hardware_concurrency())})));
}

template<class F> void parallel_lanes(unsigned lanes, F& run) {
    if (lanes == 1) {
        run(0);
        return;
    }
#ifdef __APPLE__
    dispatch_apply_f(lanes, static_cast<dispatch_queue_t>(nullptr), &run,
                     [](void* fn, size_t i) { (*static_cast<F*>(fn))(i); });
#else
    std::array<std::jthread, max_lanes - 1> threads;
    for (unsigned i = 1; i < lanes; ++i) threads[i - 1] = std::jthread([&run, i] { run(i); });
    run(0);
#endif
}

struct Output {
    ma_fixed_width_result* destination;
    BufferPtr values, validity;
    uint64_t nulls = 0;

    static BufferPtr buffer(ma_context* ctx, uint64_t bytes, Fill fill) {
        auto capacity = reserve(ctx, padded_capacity(bytes, ctx));
        return allocate_reserved(ctx, capacity, bytes, fill);
    }

    Output(ma_context* ctx, ma_fixed_width_result* dest, uint64_t groups) : destination(dest) {
        if (dest) values = buffer(ctx, multiply(groups, 8, "segment output size overflow"), Fill::unfilled);
    }
    double* data() const { return values ? reinterpret_cast<double*>(mutable_data(values.get())) : nullptr; }

    void mask(ma_context* ctx, uint64_t groups, const uint8_t* observations, uint8_t required) {
        if (!destination) return;
        for (uint64_t i = 0; i < groups; ++i) nulls += observations[i] < required;
        if (!nulls) return;
        validity = buffer(ctx, bitmap_bytes(groups), Fill::zero);
        auto* bits = mutable_data(validity.get());
        for (uint64_t i = 0; i < groups; ++i)
            if (observations[i] >= required) set_bit(bits, i);
    }
    void publish(uint64_t groups) {
        if (destination) *destination = {values.release(), validity.release(), groups, nulls};
    }
};
} // namespace

void segment_median_stddev(ma_context* ctx, const ma_fixed_width_view& offsets,
                           const ma_fixed_width_view* positions, const ma_fixed_width_view& values,
                           ma_fixed_width_result* median, ma_fixed_width_result* stddev,
                           ma_fixed_width_result* variance, bool relaxed_fp) {
    if (!median && !stddev && !variance)
        throw Error(MA_EINVAL, "request at least one segment result");
    const auto bounds = index_view(ctx, &offsets);
    const auto order = positions ? index_view(ctx, positions) : ValidatedView{};
    const auto source = validate(ctx, &values, false);
    if (values.byte_width != 4 && values.byte_width != 8)
        throw Error(MA_EINVAL, "segment statistics require int32 or float64 values");
    if (!offsets.length) throw Error(MA_EINVAL, "segment offsets need at least one entry");
    const auto offset = [&](uint64_t i) { return unsigned_at(bounds.value(i), offsets.byte_width); };
    const uint64_t groups = offsets.length - 1;
    const uint64_t first = offset(0), stop = offset(groups);
    if (stop < first || stop > (positions ? positions->length : values.length))
        throw Error(MA_EINVAL, "segment offsets exceed the row order or decrease");

    const uint64_t total_rows = stop - first;
    const auto lanes = lane_count(total_rows, groups);
    // Track the `lanes` largest groups so total scratch is bounded by the sum
    // of the top-`lanes` group lengths (<= total_rows) while dynamic workers
    // smoothly balance across heterogeneous P+E cores.
    std::array<GroupSize, max_lanes> top{};
    const uint64_t target_rows = lanes <= 1
        ? total_rows
        : std::clamp<uint64_t>(total_rows / (uint64_t(lanes) * 16), 4096, 262144);
    std::vector<uint64_t> chunk_starts;
    if (groups > 0) {
        chunk_starts.reserve(lanes <= 1 ? 2 : static_cast<size_t>(std::min<uint64_t>(groups, total_rows / target_rows + 8)));
        chunk_starts.push_back(0);
    }
    uint64_t last = first;
    uint64_t chunk_rows = 0;
    for (uint64_t g = 0; g < groups; ++g) {
        const uint64_t end = offset(g + 1);
        if (end < last || end > stop) throw Error(MA_EINVAL, "segment offsets decrease");
        const uint64_t len = end - last;
        last = end;
        if (len > top[lanes - 1].len) {
            unsigned pos = lanes - 1;
            while (pos > 0 && len > top[pos - 1].len) {
                top[pos] = top[pos - 1];
                --pos;
            }
            top[pos] = {len, g};
        }
        if (lanes > 1) {
            chunk_rows += len;
            if (chunk_rows >= target_rows && g + 1 < groups) {
                chunk_starts.push_back(g + 1);
                chunk_rows = 0;
            }
        }
    }
    if (groups > 0) chunk_starts.push_back(groups);
    const uint64_t num_chunks = groups > 0 ? static_cast<uint64_t>(chunk_starts.size() - 1) : 0;

    const uint64_t normal_cap = top[lanes - 1].len;
    std::array<WorkerSlot, max_lanes> slots{};
    uint64_t scratch_size = 0;
    for (unsigned w = 0; w < lanes; ++w) {
        slots[w].scratch_offset = scratch_size;
        scratch_size += top[w].len;
        if (top[w].len > normal_cap) slots[w].large_group = top[w].group;
    }

    Output med(ctx, median, groups), sd(ctx, stddev, groups), vr(ctx, variance, groups);
    auto* medians = med.data();
    auto* deviations = sd.data();
    auto* variances = vr.data();
    const bool need_spread = deviations != nullptr || variances != nullptr;
    UninitializedScratch<uint8_t> observations(ctx, groups);
    {
        UninitializedScratch<double> scratch(ctx, scratch_size);
        std::atomic<uint64_t> next_chunk{0};
        std::atomic<bool> bad_position{false};
        const uint8_t* src_base = source.base();
        const bool has_validity = source.description->validity != nullptr;

        const auto reduce = [&]<class T, bool Direct, bool HasValid, class Position>(T, Position position) {
            auto process_group = [&](double* work, uint64_t group, uint64_t begin, uint64_t end) -> bool {
                uint64_t n = 0;
                double low = std::numeric_limits<double>::infinity(), high = -low;
                const bool use_i32_moments =
                    std::is_same_v<T, int32_t> && relaxed_fp && need_spread && (end - begin) <= UINT32_MAX;
                int64_t sx = 0;
                unsigned __int128 xx = 0;
                if constexpr (Direct && !HasValid) {
                    const uint64_t len = end - begin;
                    if constexpr (std::is_same_v<T, int32_t>) {
                        n = len;
                        if (use_i32_moments) {
                            if (medians) {
                                for (uint64_t i = 0; i < len; ++i) {
                                    const int32_t v = at<int32_t>(src_base, begin + i);
                                    const int64_t v64 = static_cast<int64_t>(v);
                                    work[i] = static_cast<double>(v);
                                    sx += v64;
                                    xx += static_cast<uint64_t>(v64 * v64);
                                }
                            } else {
                                for (uint64_t i = 0; i < len; ++i) {
                                    const int64_t v64 = static_cast<int64_t>(at<int32_t>(src_base, begin + i));
                                    sx += v64;
                                    xx += static_cast<uint64_t>(v64 * v64);
                                }
                            }
                        } else if (need_spread && len > 0) {
                            int32_t ilo = std::numeric_limits<int32_t>::max();
                            int32_t ihi = std::numeric_limits<int32_t>::lowest();
                            for (uint64_t i = 0; i < len; ++i) {
                                const int32_t v = at<int32_t>(src_base, begin + i);
                                work[i] = static_cast<double>(v);
                                if (v < ilo) ilo = v;
                                if (v > ihi) ihi = v;
                            }
                            low = static_cast<double>(ilo);
                            high = static_cast<double>(ihi);
                        } else {
                            for (uint64_t i = 0; i < len; ++i)
                                work[i] = static_cast<double>(at<int32_t>(src_base, begin + i));
                        }
                    } else {
                        if (need_spread) {
                            for (uint64_t i = begin; i < end; ++i) {
                                const double x = at<double>(src_base, i);
                                if (std::isnan(x)) continue;
                                work[n++] = x;
                                low = std::min(low, x);
                                high = std::max(high, x);
                            }
                        } else {
                            for (uint64_t i = begin; i < end; ++i) {
                                const double x = at<double>(src_base, i);
                                if (std::isnan(x)) continue;
                                work[n++] = x;
                            }
                        }
                    }
                } else {
                    for (uint64_t i = begin; i < end; ++i) {
                        const uint64_t row = Direct ? i : position(i);
                        if constexpr (!Direct) {
                            if (row >= values.length) {
                                bad_position.store(true, std::memory_order_relaxed);
                                return false;
                            }
                        }
                        if constexpr (HasValid) {
                            if (!source.valid(row)) continue;
                        }
                        if constexpr (std::is_same_v<T, int32_t>) {
                            const int32_t v = at<int32_t>(src_base, row);
                            if (use_i32_moments) {
                                const int64_t v64 = static_cast<int64_t>(v);
                                if (medians) work[n] = static_cast<double>(v);
                                ++n;
                                sx += v64;
                                xx += static_cast<uint64_t>(v64 * v64);
                                continue;
                            }
                            const double x = static_cast<double>(v);
                            work[n++] = x;
                            if (need_spread) {
                                low = std::min(low, x);
                                high = std::max(high, x);
                            }
                        } else {
                            const double x = at<double>(src_base, row);
                            if (std::isnan(x)) continue;
                            work[n++] = x;
                            if (need_spread) {
                                low = std::min(low, x);
                                high = std::max(high, x);
                            }
                        }
                    }
                }
                observations[group] = static_cast<uint8_t>(std::min<uint64_t>(n, 2));
                if (need_spread) {
                    const auto [s, v] = n < 2
                        ? std::pair{0., 0.}
                        : (use_i32_moments
                               ? sample_spread_i32_moments(n, sx, xx)
                               : (relaxed_fp ? sample_spread_relaxed(work, n, low, high)
                                             : sample_spread(work, n, low, high)));
                    if (deviations) deviations[group] = s;
                    if (variances) variances[group] = v;
                }
                if (medians) medians[group] = n ? median_of(work, n) : 0;
                return true;
            };

            auto run = [&](size_t worker) {
                const auto& slot = slots[worker];
                double* work = scratch_size ? scratch.data() + slot.scratch_offset : nullptr;
                if (slot.large_group != UINT64_MAX) {
                    if (bad_position.load(std::memory_order_relaxed)) return;
                    const uint64_t g = slot.large_group;
                    if (!process_group(work, g, offset(g), offset(g + 1))) return;
                }
                for (;;) {
                    if (bad_position.load(std::memory_order_relaxed)) return;
                    const uint64_t c = next_chunk.fetch_add(1, std::memory_order_relaxed);
                    if (c >= num_chunks) break;
                    const uint64_t g_begin = chunk_starts[c];
                    const uint64_t g_end = chunk_starts[c + 1];
                    uint64_t begin = offset(g_begin);
                    for (uint64_t group = g_begin; group < g_end; ++group) {
                        const uint64_t end = offset(group + 1);
                        if (end - begin <= normal_cap) {
                            if (!process_group(work, group, begin, end)) return;
                        }
                        begin = end;
                    }
                }
            };
            parallel_lanes(lanes, run);
        };
        const auto dispatch_valid = [&]<class T, bool Direct>(T tag, auto position) {
            if (has_validity) reduce.template operator()<T, Direct, true>(tag, position);
            else reduce.template operator()<T, Direct, false>(tag, position);
        };
        const auto typed = [&]<bool Direct>(auto position) {
            if (values.byte_width == 4) dispatch_valid.template operator()<int32_t, Direct>(int32_t{}, position);
            else dispatch_valid.template operator()<double, Direct>(double{}, position);
        };
        if (!positions) typed.template operator()<true>([](uint64_t i) { return i; });
        else if (positions->byte_width == 4) typed.template operator()<false>([&](uint64_t i) { return at<uint32_t>(order.base(), i); });
        else typed.template operator()<false>([&](uint64_t i) { return at<uint64_t>(order.base(), i); });
        if (bad_position.load(std::memory_order_relaxed))
            throw Error(MA_EINVAL, "segment position exceeds input rows");
    }
    med.mask(ctx, groups, observations.data(), 1);
    sd.mask(ctx, groups, observations.data(), 2);
    vr.mask(ctx, groups, observations.data(), 2);
    med.publish(groups);
    sd.publish(groups);
    vr.publish(groups);
}

void segment_binary_i32(ma_context* ctx, const ma_fixed_width_view& offsets,
                        const ma_fixed_width_view* positions, const ma_fixed_width_view& x,
                        const ma_fixed_width_view& y, uint32_t op, ma_fixed_width_result* out) {
    if (!out) throw Error(MA_EINVAL, "missing segment binary output");
    const auto bounds = index_view(ctx, &offsets);
    const auto order = positions ? index_view(ctx, positions) : ValidatedView{};
    const auto xs = validate(ctx, &x, false), ys = validate(ctx, &y, false);
    if (x.byte_width != 4 || y.byte_width != 4 || x.length != y.length)
        throw Error(MA_EINVAL, "segment correlation requires two equally long int32 views");
    if (!offsets.length) throw Error(MA_EINVAL, "segment offsets need at least one entry");

    const auto offset = [&](uint64_t i) { return unsigned_at(bounds.value(i), offsets.byte_width); };
    const uint64_t groups = offsets.length - 1, first = offset(0), stop = offset(groups);
    if (stop < first || stop > (positions ? positions->length : x.length))
        throw Error(MA_EINVAL, "segment offsets exceed the row order or decrease");
    if (x.length > UINT32_MAX || stop - first > UINT32_MAX)
        throw Error(MA_ENOTSUP, "segment correlation supports fewer than 2^32 rows");
    const uint64_t total_rows = stop - first;
    const auto lanes = lane_count(total_rows, groups);
    const uint64_t target_rows = lanes <= 1
        ? total_rows
        : std::clamp<uint64_t>(total_rows / (uint64_t(lanes) * 16), 4096, 262144);
    std::vector<uint64_t> chunk_starts;
    if (groups > 0) {
        chunk_starts.reserve(lanes <= 1 ? 2 : static_cast<size_t>(std::min<uint64_t>(groups, total_rows / target_rows + 8)));
        chunk_starts.push_back(0);
    }
    uint64_t previous = first;
    uint64_t chunk_rows = 0;
    for (uint64_t g = 0; g < groups; ++g) {
        const uint64_t end = offset(g + 1);
        if (end < previous || end > stop) throw Error(MA_EINVAL, "segment offsets decrease");
        chunk_rows += end - previous;
        previous = end;
        if (lanes > 1 && chunk_rows >= target_rows && g + 1 < groups) {
            chunk_starts.push_back(g + 1);
            chunk_rows = 0;
        }
    }
    if (groups > 0) chunk_starts.push_back(groups);
    const uint64_t num_chunks = groups > 0 ? static_cast<uint64_t>(chunk_starts.size() - 1) : 0;

    Output result(ctx, out, groups);
    double* scores = result.data();
    UninitializedScratch<uint8_t> valid(ctx, groups);
    std::atomic<uint64_t> next_chunk{0};
    std::atomic<bool> bad_position{false};
    const uint8_t* x_base = xs.base();
    const uint8_t* y_base = ys.base();
    const bool any_valid = xs.description->validity != nullptr || ys.description->validity != nullptr;
    const auto reduce = [&]<bool Direct>(auto position) {
        auto run = [&](size_t) {
            for (;;) {
                if (bad_position.load(std::memory_order_relaxed)) return;
                const uint64_t c = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (c >= num_chunks) break;
                const uint64_t g_begin = chunk_starts[c];
                const uint64_t g_end = chunk_starts[c + 1];
                uint64_t begin = offset(g_begin);
                for (uint64_t g = g_begin; g < g_end; ++g) {
                    IntegerMoments moments;
                    const uint64_t end = offset(g + 1);
                    if constexpr (Direct) {
                        if (!any_valid) {
                            for (uint64_t i = begin; i < end; ++i)
                                moments.add(at<int32_t>(x_base, i), at<int32_t>(y_base, i));
                        } else {
                            for (uint64_t i = begin; i < end; ++i)
                                if (xs.valid(i) && ys.valid(i))
                                    moments.add(at<int32_t>(x_base, i), at<int32_t>(y_base, i));
                        }
                    } else {
                        for (uint64_t i = begin; i < end; ++i) {
                            const uint64_t row = position(i);
                            if (row >= x.length) {
                                bad_position.store(true, std::memory_order_relaxed);
                                return;
                            }
                            if (!any_valid || (xs.valid(row) && ys.valid(row)))
                                moments.add(at<int32_t>(x_base, row), at<int32_t>(y_base, row));
                        }
                    }
                    begin = end;
                    const auto val = moments.evaluate(op);
                    valid[g] = val.has_value();
                    scores[g] = val.value_or(0.);
                }
            }
        };
        parallel_lanes(lanes, run);
    };
    if (!positions) reduce.template operator()<true>([](uint64_t i) { return i; });
    else if (positions->byte_width == 4) reduce.template operator()<false>([&](uint64_t i) { return at<uint32_t>(order.base(), i); });
    else reduce.template operator()<false>([&](uint64_t i) { return at<uint64_t>(order.base(), i); });
    if (bad_position.load(std::memory_order_relaxed))
        throw Error(MA_EINVAL, "segment position exceeds input rows");
    result.mask(ctx, groups, valid.data(), 1);
    result.publish(groups);
}
} // namespace ma::detail::cpu
