#pragma once
#include "ma/detail/column.hpp"

#include <string_view>
#include <utility>
#include <vector>

namespace ma::detail {
bool extension(const Schema&);
} // namespace ma::detail

namespace ma::detail::relational {
// A zero first position denotes a vacant slot. Live positions are one-based.
struct Group {
    uint64_t first;
    int64_t key;
    __int128_t sum;
    bool is_null = false;
};
using GroupOutput = std::pair<ColumnPtr, ColumnPtr>;
struct CodePairOutput {
    ColumnPtr first, second, sums;
};
struct ExtremaOutput {
    ColumnPtr keys;
    ColumnPtr maxima;
    ColumnPtr minima;
};
struct GroupReduceSlot {
    uint32_t first, count;
    int64_t sum_a, sum_b;
    double sum_v;
};
// Group.key is the flattened dense slot, Group.first is one-based.
CodePairOutput finish_code_pairs(ma_context*, const ChunkedView& key0, const ChunkedView& key1,
                                 Group* groups, uint64_t count, uint32_t card1);
// Both aggregates use the same final overflow, stable order and output accounting.
GroupOutput finish_groups(ma_context*, const ChunkedView& keys, const ChunkedView& values,
                          Group* groups, uint64_t count, bool checked);
ColumnPtr finish_top2_positions(ma_context*, BufferPtr positions, uint64_t count);
ExtremaOutput finish_group_extrema_i32(ma_context*, const ChunkedView& keys, BufferPtr codes,
                                       BufferPtr max_vals, BufferPtr max_valid, uint64_t max_nulls, bool want_max,
                                       BufferPtr min_vals, BufferPtr min_valid, uint64_t min_nulls, bool want_min,
                                       uint64_t count);
} // namespace ma::detail::relational

namespace ma::detail::gpu {
struct OrderedLayout {
    BufferPtr values, offsets, representatives;
};
struct FactorizeBuffers {
    ColumnPtr codes, representatives;
    std::shared_ptr<const ArrayData> positions;
    uint64_t uniques = 0;
};
struct GroupCsrBuffers {
    BufferPtr offsets, positions;
    uint64_t active_rows = 0;
};

inline bool can_factorize_schema(const Schema& schema) {
    if (schema.dictionary || extension(schema)) return false;
    const std::string_view fmt = schema.format;
    const uint64_t w = schema.layout.byte_width;
    switch (schema.layout.kind) {
    case LayoutKind::Null:
    case LayoutKind::Boolean:
        return true;
    case LayoutKind::Fixed:
        if (w != 1 && w != 2 && w != 4 && w != 8 && w != 16 && w != 32) return false;
        if (fmt.size() == 1)
            return std::string_view("cCsSiIlLfg").find(fmt[0]) != std::string_view::npos;
        if (fmt.starts_with("w:") || fmt.starts_with("ti")) return false;
        return fmt.starts_with("d:") || fmt.starts_with("t");
    default:
        return false;
    }
}

relational::GroupOutput group_sum_codes_i32(ma_context*, const ChunkedView&, const ChunkedView&, uint32_t);
std::pair<ColumnPtr, ColumnPtr> group_sum_i64(ma_context*, const ChunkedView&, const ChunkedView&, bool checked,
                                              bool drop_null_keys);
inline std::pair<ColumnPtr, ColumnPtr> group_sum_i64(ma_context* ctx, const ChunkedView& keys,
                                                     const ChunkedView& values, bool checked) {
    return group_sum_i64(ctx, keys, values, checked, true);
}
relational::CodePairOutput group_sum_codes2_i32(ma_context*, const ChunkedView& key0, const ChunkedView& key1,
                                                const ChunkedView& values, uint32_t card0, uint32_t card1);
ColumnPtr group_top2_positions_f64(ma_context*, const ChunkedView& keys, const ChunkedView& values,
                                   uint32_t cardinality);
relational::ExtremaOutput group_extrema_i32(ma_context*, const ChunkedView& keys, const ChunkedView* max_values,
                                            const ChunkedView* min_values, uint32_t cardinality);
BufferPtr dense_reduce(ma_context*, const ma_fixed_width_view& keys, const ma_fixed_width_view& a,
                       const ma_fixed_width_view& b, const ma_fixed_width_view& v, uint32_t cardinality,
                       const uint8_t* key_data, const uint8_t* value_data);
OrderedLayout ordered_layout(ma_context*, const ma_fixed_width_view& a, const ma_fixed_width_view& b,
                             const ma_fixed_width_view& v, uint32_t card0, uint32_t card1);
void correlate(ma_context*, const ma_fixed_width_view& k0, const ma_fixed_width_view& k1,
               const ma_fixed_width_view& x, const ma_fixed_width_view& y, uint32_t card0, uint32_t card1,
               uint32_t op, BufferPtr& first_rows, ma_fixed_width_result& result);
FactorizeBuffers factorize_table(ma_context*, const std::vector<const ChunkedView*>& columns, uint64_t count,
                                 const ma_factorize_options& options);
GroupCsrBuffers build_group_csr(ma_context*, const ma_buffer* codes, uint64_t rows, uint64_t num_groups);
ColumnPtr eval_group_agg_gpu(ma_context*, const ChunkedView* col, std::shared_ptr<const Schema> out_schema,
                             uint32_t op, bool checked, bool skip_nan, uint64_t source_rows, uint64_t num_groups,
                             const ma_buffer* seg_offsets, const ma_buffer* seg_positions, uint64_t active_rows);
} // namespace ma::detail::gpu

