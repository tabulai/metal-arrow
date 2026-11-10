#pragma once

#include "ma_arrow.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace ma::detail {
// For n < 2^32 int32 pairs, first and product sums fit in 64 and 96
// signed bits. Each centered numerator term (n*Sxy, Sx*Sy, etc.) has
// magnitude <= n^2 * 2^62 < 2^126, so their difference fits in __int128.
struct IntegerMoments {
    uint32_t n = 0;
    int64_t sx = 0, sy = 0;
    __int128 xx = 0, yy = 0, xy = 0;

    void add(int32_t x, int32_t y) {
        ++n;
        sx += x;
        sy += y;
        xx += int64_t{x} * x;
        yy += int64_t{y} * y;
        xy += int64_t{x} * y;
    }

    // Convert only AFTER the exact differences; the final ratio's two products
    // fit the double exponent range but need not fit in a 128-bit integer.
    std::optional<double> evaluate(uint32_t op) const {
        if (n < 2) return std::nullopt;
        const double num_cov = static_cast<double>(n * xy - __int128{sx} * sy);
        if (op == MA_AGG_COV_SAMP) {
            return num_cov / (static_cast<double>(n) * static_cast<double>(n - 1));
        }
        const __int128 vx = n * xx - __int128{sx} * sx;
        const __int128 vy = n * yy - __int128{sy} * sy;
        if (vx == 0 || vy == 0) return std::nullopt;
        const double denom_sq = static_cast<double>(vx) * static_cast<double>(vy);
        if (op == MA_AGG_CORR) {
            return std::clamp(num_cov / std::sqrt(denom_sq), -1., 1.);
        }
        return std::min(1., (num_cov * num_cov) / denom_sq);
    }

    double squared_correlation() const {
        const auto val = evaluate(MA_AGG_REGR_R2);
        return val.has_value() ? *val : -1.;
    }
};

namespace detail_corr {
struct U256 {
    uint64_t w[4]{0, 0, 0, 0};
};

inline void add_u128(U256& acc, unsigned __int128 v) {
    unsigned __int128 c = static_cast<unsigned __int128>(acc.w[0]) + static_cast<uint64_t>(v);
    acc.w[0] = static_cast<uint64_t>(c);
    c = (c >> 64) + acc.w[1] + static_cast<uint64_t>(v >> 64);
    acc.w[1] = static_cast<uint64_t>(c);
    c = (c >> 64) + acc.w[2];
    acc.w[2] = static_cast<uint64_t>(c);
    acc.w[3] += static_cast<uint64_t>(c >> 64);
}

inline U256 mul_u128(unsigned __int128 a, unsigned __int128 b) {
    const uint64_t a0 = static_cast<uint64_t>(a), a1 = static_cast<uint64_t>(a >> 64);
    const uint64_t b0 = static_cast<uint64_t>(b), b1 = static_cast<uint64_t>(b >> 64);
    U256 r{};
    const unsigned __int128 p00 = static_cast<unsigned __int128>(a0) * b0;
    const unsigned __int128 p01 = static_cast<unsigned __int128>(a0) * b1;
    const unsigned __int128 p10 = static_cast<unsigned __int128>(a1) * b0;
    const unsigned __int128 p11 = static_cast<unsigned __int128>(a1) * b1;
    r.w[0] = static_cast<uint64_t>(p00);
    unsigned __int128 mid = (p00 >> 64) + static_cast<uint64_t>(p01) + static_cast<uint64_t>(p10);
    r.w[1] = static_cast<uint64_t>(mid);
    unsigned __int128 hi = (mid >> 64) + (p01 >> 64) + (p10 >> 64) + static_cast<uint64_t>(p11);
    r.w[2] = static_cast<uint64_t>(hi);
    r.w[3] = static_cast<uint64_t>(hi >> 64) + static_cast<uint64_t>(p11 >> 64);
    return r;
}

inline int cmp_u256(const U256& a, const U256& b) {
    for (int i = 3; i >= 0; --i) {
        if (a.w[i] != b.w[i]) return a.w[i] < b.w[i] ? -1 : 1;
    }
    return 0;
}

inline U256 sub_u256(const U256& a, const U256& b) {
    U256 r{};
    unsigned __int128 borrow = 0;
    for (int i = 0; i < 4; ++i) {
        const unsigned __int128 sub = static_cast<unsigned __int128>(b.w[i]) + borrow;
        r.w[i] = a.w[i] - static_cast<uint64_t>(sub);
        borrow = (a.w[i] < static_cast<uint64_t>(sub)) || (borrow && static_cast<uint64_t>(sub) == 0) ? 1 : 0;
    }
    return r;
}

inline U256 add_u256(const U256& a, const U256& b) {
    U256 r{};
    unsigned __int128 carry = 0;
    for (int i = 0; i < 4; ++i) {
        const unsigned __int128 sum = static_cast<unsigned __int128>(a.w[i]) + b.w[i] + carry;
        r.w[i] = static_cast<uint64_t>(sum);
        carry = sum >> 64;
    }
    return r;
}

struct S256 {
    bool neg = false;
    U256 mag{};
};

inline S256 from_s128(__int128 v) {
    S256 r{};
    if (v < 0) {
        r.neg = true;
        const unsigned __int128 u = ~static_cast<unsigned __int128>(v) + 1u;
        r.mag.w[0] = static_cast<uint64_t>(u);
        r.mag.w[1] = static_cast<uint64_t>(u >> 64);
    } else {
        const auto u = static_cast<unsigned __int128>(v);
        r.mag.w[0] = static_cast<uint64_t>(u);
        r.mag.w[1] = static_cast<uint64_t>(u >> 64);
    }
    return r;
}

inline void add_s256(S256& a, const S256& b) {
    if (a.neg == b.neg) {
        a.mag = add_u256(a.mag, b.mag);
    } else if (cmp_u256(a.mag, b.mag) >= 0) {
        a.mag = sub_u256(a.mag, b.mag);
    } else {
        a.mag = sub_u256(b.mag, a.mag);
        a.neg = b.neg;
    }
}

inline S256 mul_s128(__int128 a, __int128 b) {
    const bool neg = (a < 0) != (b < 0);
    const unsigned __int128 ua = a < 0 ? (~static_cast<unsigned __int128>(a) + 1u) : static_cast<unsigned __int128>(a);
    const unsigned __int128 ub = b < 0 ? (~static_cast<unsigned __int128>(b) + 1u) : static_cast<unsigned __int128>(b);
    return {neg, mul_u128(ua, ub)};
}

inline double to_double(const S256& s) {
    int top = 3;
    while (top >= 0 && s.mag.w[top] == 0) --top;
    if (top < 0) return 0.;
    double v = std::ldexp(static_cast<double>(s.mag.w[top]), top * 64);
    if (top >= 1) {
        // Combine top two 64-bit limbs accurately via bit_width shift so all 53
        // mantissa bits are exact.
        const int lz = std::countl_zero(s.mag.w[top]);
        const unsigned __int128 hi128 = (static_cast<unsigned __int128>(s.mag.w[top]) << 64) | s.mag.w[top - 1];
        const unsigned __int128 shifted = lz < 64 ? (hi128 >> (64 - lz)) : hi128;
        v = std::ldexp(static_cast<double>(shifted), (top - 1) * 64 + (64 - lz));
    }
    return s.neg ? -v : v;
}
} // namespace detail_corr

// Scale-invariant, cancellation-safe bivariate moments for float64 pairs.
inline std::optional<double> evaluate_float_bivariate(const std::vector<double>& xs,
                                                      const std::vector<double>& ys,
                                                      uint32_t op) {
    const size_t n = xs.size();
    if (n < 2) return std::nullopt;
    double max_ax = 0., max_ay = 0.;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(xs[i]) || !std::isfinite(ys[i])) {
            return std::bit_cast<double>(uint64_t{0x7ff8000000000000});
        }
        max_ax = std::max(max_ax, std::abs(xs[i]));
        max_ay = std::max(max_ay, std::abs(ys[i]));
    }
    if (op != MA_AGG_COV_SAMP && (max_ax == 0. || max_ay == 0.)) {
        return std::nullopt;
    }

    int exp_x = 0, exp_y = 0;
    if (max_ax > 0.) (void)std::frexp(max_ax, &exp_x);
    if (max_ay > 0.) (void)std::frexp(max_ay, &exp_y);

    const double x0 = std::ldexp(xs[0], -exp_x);
    const double y0 = std::ldexp(ys[0], -exp_y);
    double sum_dx = 0., err_dx = 0., sum_dy = 0., err_dy = 0.;
    for (size_t i = 0; i < n; ++i) {
        const double ux = (std::ldexp(xs[i], -exp_x) - x0) - err_dx;
        const double tx = sum_dx + ux;
        err_dx = (tx - sum_dx) - ux;
        sum_dx = tx;

        const double uy = (std::ldexp(ys[i], -exp_y) - y0) - err_dy;
        const double ty = sum_dy + uy;
        err_dy = (ty - sum_dy) - uy;
        sum_dy = ty;
    }
    const double mx = sum_dx / static_cast<double>(n);
    const double my = sum_dy / static_cast<double>(n);

    double xx = 0., err_xx = 0., yy = 0., err_yy = 0., xy = 0., err_xy = 0.;
    for (size_t i = 0; i < n; ++i) {
        const double dx = (std::ldexp(xs[i], -exp_x) - x0) - mx;
        const double dy = (std::ldexp(ys[i], -exp_y) - y0) - my;

        const double ux = (dx * dx) - err_xx;
        const double tx = xx + ux;
        err_xx = (tx - xx) - ux;
        xx = tx;

        const double uy = (dy * dy) - err_yy;
        const double ty = yy + uy;
        err_yy = (ty - yy) - uy;
        yy = ty;

        const double uxy = (dx * dy) - err_xy;
        const double txy = xy + uxy;
        err_xy = (txy - xy) - uxy;
        xy = txy;
    }

    if (op == MA_AGG_COV_SAMP) {
        const double cov = (xy + err_xy) / static_cast<double>(n - 1);
        return std::ldexp(std::ldexp(cov, exp_x), exp_y);
    }
    const double vxx = xx + err_xx;
    const double vyy = yy + err_yy;
    const double vxy = xy + err_xy;
    if (vxx <= 0. || vyy <= 0.) return std::nullopt;

    double r2 = (vxy * vxy) / (vxx * vyy);
    // Near-orthogonal coordinates can cancel in floating-point centering;
    // recompute using exact scaled integer coordinates when exponents fit.
    if (r2 <= std::numeric_limits<double>::epsilon()) {
        int min_ex = 0, min_ey = 0;
        bool has_x = false, has_y = false;
        for (size_t i = 0; i < n; ++i) {
            const double sx = std::ldexp(xs[i], -exp_x);
            const double sy = std::ldexp(ys[i], -exp_y);
            if (sx != 0.) {
                int e = 0;
                (void)std::frexp(sx, &e);
                min_ex = has_x ? std::min(min_ex, e) : e;
                has_x = true;
            }
            if (sy != 0.) {
                int e = 0;
                (void)std::frexp(sy, &e);
                min_ey = has_y ? std::min(min_ey, e) : e;
                has_y = true;
            }
        }
        const int shift_x = std::max(0, 53 - min_ex);
        const int shift_y = std::max(0, 53 - min_ey);
        if (shift_x <= 62 && shift_y <= 62) {
            __int128 isx = 0, isy = 0;
            detail_corr::U256 ixx{}, iyy{};
            detail_corr::S256 ixy{};
            for (size_t i = 0; i < n; ++i) {
                const auto ix = static_cast<int64_t>(std::ldexp(xs[i], -exp_x + shift_x));
                const auto iy = static_cast<int64_t>(std::ldexp(ys[i], -exp_y + shift_y));
                isx += ix;
                isy += iy;
                detail_corr::add_u128(ixx, static_cast<unsigned __int128>(__int128{ix} * ix));
                detail_corr::add_u128(iyy, static_cast<unsigned __int128>(__int128{iy} * iy));
                detail_corr::add_s256(ixy, detail_corr::from_s128(__int128{ix} * iy));
            }
            // Compute n * ixy - isx * isy, n * ixx - isx^2, n * iyy - isy^2 in 256-bit exact arithmetic.
            const auto un = static_cast<unsigned __int128>(n);
            auto scale_u256 = [&](const detail_corr::U256& u) {
                const unsigned __int128 lo = (static_cast<unsigned __int128>(u.w[1]) << 64) | u.w[0];
                const unsigned __int128 hi = (static_cast<unsigned __int128>(u.w[3]) << 64) | u.w[2];
                detail_corr::U256 res = detail_corr::mul_u128(lo, un);
                const detail_corr::U256 top = detail_corr::mul_u128(hi, un);
                detail_corr::U256 shifted_top{{0, 0, top.w[0], top.w[1]}};
                return detail_corr::add_u256(res, shifted_top);
            };
            detail_corr::S256 cov_num{ixy.neg, scale_u256(ixy.mag)};
            detail_corr::S256 neg_prod = detail_corr::mul_s128(-isx, isy);
            detail_corr::add_s256(cov_num, neg_prod);

            const detail_corr::U256 n_xx = scale_u256(ixx);
            const detail_corr::U256 sx_sq = detail_corr::mul_s128(isx, isx).mag;
            const detail_corr::U256 n_yy = scale_u256(iyy);
            const detail_corr::U256 sy_sq = detail_corr::mul_s128(isy, isy).mag;
            const detail_corr::U256 var_x = detail_corr::sub_u256(n_xx, sx_sq);
            const detail_corr::U256 var_y = detail_corr::sub_u256(n_yy, sy_sq);
            const double dvx = detail_corr::to_double({false, var_x});
            const double dvy = detail_corr::to_double({false, var_y});
            if (dvx == 0. || dvy == 0.) return std::nullopt;
            const double dcov = detail_corr::to_double(cov_num);
            if (op == MA_AGG_CORR) {
                return std::clamp(dcov / std::sqrt(dvx * dvy), -1., 1.);
            }
            return std::clamp((dcov * dcov) / (dvx * dvy), 0., 1.);
        }
    }

    if (op == MA_AGG_CORR) {
        return std::clamp(vxy / std::sqrt(vxx * vyy), -1., 1.);
    }
    return std::clamp(r2, 0., 1.);
}
} // namespace ma::detail
