#pragma once
#include "ma/detail/column.hpp"
#include "ma/detail/keys.hpp"

#include <optional>
#include <vector>

namespace ma::detail::gpu {
// Either build positions (-1 in unmatched slots), or gathered int64 values
// (zero in null slots). The optional bitmap follows Arrow bit order.
struct LookupBuffers {
    BufferPtr values, validity;
    uint64_t nulls = 0;
};
inline constexpr const char* duplicate_lookup_key = "left lookup requires unique build keys";
inline constexpr const char* bounded_lookup_key = "int32 build key outside declared dense domain";

LookupBuffers left_lookup_i64(ma_context*, const ChunkedView& probe, const ChunkedView& build,
                              const ChunkedView* payload = nullptr, bool match_nulls = true);
LookupBuffers left_lookup_i64(ma_context*, const ChunkedView& probe, const ChunkedView& build,
                              const ChunkedView* payload, bool match_nulls, bool need_validity,
                              uint64_t dense_slots_override = 0);
LookupBuffers left_lookup_i32(ma_context*, const ChunkedView& probe, const ChunkedView& build,
                              uint32_t cardinality, bool match_nulls = true);
LookupBuffers left_lookup_i32(ma_context*, const ChunkedView& probe, const ChunkedView& build,
                              uint32_t cardinality, bool match_nulls, bool need_validity);

struct StarOutput {
    ColumnPtr keys, rows, valid, sums;
};
StarOutput fused_star_i64(ma_context*, const ChunkedView& fact_keys, const ChunkedView& amount,
                          const ChunkedView& dim_keys, const ChunkedView& region, int64_t threshold);

struct InnerGatherBuffers {
    uint64_t rows = 0;
    std::vector<BufferPtr> values;
};
InnerGatherBuffers inner_gather_i32(ma_context*, const ChunkedView& probe, const ChunkedView& build,
                                    uint32_t cardinality, const std::vector<ChunkedView>& payloads,
                                    const uint32_t* sides, bool match_nulls = true);

struct MultimapJoinBuffers {
    BufferPtr left_indices;
    BufferPtr right_indices;
    BufferPtr right_validity;
    uint64_t rows = 0;
    uint64_t right_nulls = 0;
};
MultimapJoinBuffers multimap_join(ma_context*, const ChunkedView& probe, const ChunkedView& build,
                                  uint32_t width, uint32_t kind, bool match_nulls,
                                  uint64_t max_output_rows);

struct PackedJoinKeyPair {
    ChunkedPtr left, right;
};
std::optional<PackedJoinKeyPair> try_pack_join_keys(ma_context*, const std::vector<ChunkedView>& left_cols,
                                                    const std::vector<ChunkedView>& right_cols,
                                                    uint64_t left_rows, uint64_t right_rows,
                                                    bool match_nulls);

struct EquivJoinKeys {
    ChunkedPtr left, right;
    uint64_t uniques = 0;
};
EquivJoinKeys equiv_join_keys(ma_context*, std::vector<Key>& combined_keys,
                              uint64_t left_rows, uint64_t right_rows, bool match_nulls);

struct CompactIndexersBuffers {
    BufferPtr left_indices;
    BufferPtr right_indices;
};
CompactIndexersBuffers compact_unique_lookup(ma_context*, const ma_buffer* positions,
                                             uint64_t probe_rows, uint64_t out_rows,
                                             bool want_match, bool write_right);
BufferPtr iota_i64(ma_context*, uint64_t rows);

void gather_writable_fixed(ma_context*, const std::vector<ChunkedView>& cols,
                           const std::vector<uint32_t>& sides,
                           const ma_buffer* left_indices, const ma_buffer* right_indices,
                           uint64_t out_rows, const std::vector<ma_buffer*>& outputs);
} // namespace ma::detail::gpu
