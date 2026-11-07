#pragma once

#include <algorithm>
#include <cstdint>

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

    // Return a negative sentinel for null. Convert only AFTER the exact
    // differences; the final ratio's two products fit the double exponent
    // range but need not fit in a 128-bit integer.
    double squared_correlation() const {
        if (n < 2) return -1;
        const __int128 vx = n * xx - __int128{sx} * sx;
        const __int128 vy = n * yy - __int128{sy} * sy;
        if (vx == 0 || vy == 0) return -1;
        const double cov = static_cast<double>(n * xy - __int128{sx} * sy);
        return std::min(1., (cov * cov) / (static_cast<double>(vx) * static_cast<double>(vy)));
    }
};
} // namespace ma::detail
