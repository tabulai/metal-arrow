#pragma once
#include "ma/detail/gpu.hpp"

#include <algorithm>

namespace ma::detail {
// Sorted integer thresholds partition the key domain into alternating open
// intervals and exact matches. Bin 2*i is the interval below threshold i
// and bin 2*i+1 is equality; the last bin holds everything above the last
// threshold. Flipping the sign bit orders sign-extended signed keys as uint64.
struct PredicateBins {
    uint64_t flip;
    std::vector<uint64_t> thresholds;

    PredicateBins(const std::vector<gpu::IntegerPredicate>& predicates, bool is_signed)
        : flip(is_signed ? uint64_t{1} << 63 : 0) {
        thresholds.reserve(predicates.size());
        for (const auto& predicate : predicates) thresholds.push_back(predicate.scalar ^ flip);
        std::sort(thresholds.begin(), thresholds.end());
        thresholds.erase(std::unique(thresholds.begin(), thresholds.end()), thresholds.end());
    }

    // prefix[i] counts valid rows in bins [0, i), including the final total.
    void write_counts(const std::vector<gpu::IntegerPredicate>& predicates,
                      const std::vector<uint64_t>& prefix, uint64_t* out) const {
        for (size_t i = 0; i < predicates.size(); ++i) {
            const auto& predicate = predicates[i];
            const auto cut = std::lower_bound(thresholds.begin(), thresholds.end(), predicate.scalar ^ flip);
            const size_t slot = 2 * static_cast<size_t>(cut - thresholds.begin());
            const uint64_t less = prefix[slot + 1], less_equal = prefix[slot + 2];
            switch (predicate.op) {
            case MA_COMPARE_EQ: out[i] = less_equal - less; break;
            case MA_COMPARE_NE: out[i] = prefix.back() - (less_equal - less); break;
            case MA_COMPARE_LT: out[i] = less; break;
            case MA_COMPARE_LE: out[i] = less_equal; break;
            case MA_COMPARE_GT: out[i] = prefix.back() - less_equal; break;
            case MA_COMPARE_GE: out[i] = prefix.back() - less; break;
            }
        }
    }
};
} // namespace ma::detail
