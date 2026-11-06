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
using GroupOutput = std::pair<ColumnPtr, ColumnPtr>;
// Both aggregates use the same final overflow, stable order and output accounting.
GroupOutput finish_groups(ma_context*, const ChunkedView& keys, const ChunkedView& values,
                          Group* groups, uint64_t count, bool checked);
}
namespace ma::detail::gpu {
std::pair<ColumnPtr, ColumnPtr> group_sum_i64(ma_context*, const ChunkedView&, const ChunkedView&, bool checked);
}
