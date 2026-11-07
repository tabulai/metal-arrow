#pragma once
#include "ma/detail/column.hpp"

#include <utility>

namespace ma::detail::relational {
// A zero first position denotes a vacant slot. Live positions are one-based.
struct Group {
    uint64_t first;
    int64_t key;
    __int128_t sum;
};
// Extended state for counts; keep the legacy sum's scratch size unchanged.
struct GroupStats {
    uint64_t first;
    int64_t key;
    __int128_t sum;
    uint64_t rows, valid;
};
struct GroupStatsOutput { ColumnPtr keys, rows, valid, sums; };
using GroupOutput = std::pair<ColumnPtr, ColumnPtr>;
// Both aggregates use the same final overflow, stable order and output accounting.
GroupOutput finish_groups(ma_context*, const ChunkedView& keys, const ChunkedView& values,
                          Group* groups, uint64_t count, bool checked);
// null_first is the one-based first position of the null group (zero if absent).
GroupStatsOutput finish_group_stats(ma_context*, const ChunkedView& keys, const ChunkedView& values,
                                    GroupStats* groups, uint64_t count, uint64_t null_first, bool checked);
}
namespace ma::detail::gpu {
struct StarDimension;
std::shared_ptr<const StarDimension> prepare_star_dimension(ma_context*, const ChunkedView& dim_keys,
                                                            const ChunkedView& region);
relational::GroupStatsOutput fused_star_prepared_i64(ma_context*, const ChunkedView& fact_keys,
                                                     const ChunkedView& amount, const ChunkedView& region,
                                                     const StarDimension&, int64_t threshold);
relational::GroupStatsOutput fused_star_i64(ma_context*, const ChunkedView& fact_keys,
                                            const ChunkedView& amount, const ChunkedView& dim_keys,
                                            const ChunkedView& region, int64_t threshold);
relational::GroupStatsOutput group_stats_i64(ma_context*, const ChunkedView&, const ChunkedView&, bool checked);
std::pair<ColumnPtr, ColumnPtr> group_sum_i64(ma_context*, const ChunkedView&, const ChunkedView&, bool checked);
}
