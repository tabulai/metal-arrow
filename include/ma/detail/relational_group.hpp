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
struct CodePairOutput {
    ColumnPtr first, second, sums;
};
// Group.key is the flattened dense slot, Group.first is one-based.
CodePairOutput finish_code_pairs(ma_context*, const ChunkedView& key0, const ChunkedView& key1,
                                 Group* groups, uint64_t count, uint32_t card1);
// Both aggregates use the same final overflow, stable order and output accounting.
GroupOutput finish_groups(ma_context*, const ChunkedView& keys, const ChunkedView& values,
                          Group* groups, uint64_t count, bool checked);
ColumnPtr finish_top2_positions(ma_context*, BufferPtr positions, uint64_t count);
GroupOutput finish_group_max_minus_min_i32(ma_context*, const ChunkedView& keys, BufferPtr codes,
                                          BufferPtr differences, BufferPtr validity, uint64_t count, uint64_t nulls);
}
namespace ma::detail::gpu {
relational::GroupOutput group_sum_codes_i32(ma_context*, const ChunkedView&, const ChunkedView&, uint32_t);
std::pair<ColumnPtr, ColumnPtr> group_sum_i64(ma_context*, const ChunkedView&, const ChunkedView&, bool checked);
relational::CodePairOutput group_sum_codes2_i32(ma_context*, const ChunkedView& key0, const ChunkedView& key1,
                                               const ChunkedView& values, uint32_t card0, uint32_t card1);
ColumnPtr group_top2_positions_f64(ma_context*, const ChunkedView& keys, const ChunkedView& values,
                                   uint32_t cardinality);
relational::GroupOutput group_max_minus_min_i32(ma_context*, const ChunkedView& keys, const ChunkedView& max_values,
                                               const ChunkedView& min_values, uint32_t cardinality);
}
