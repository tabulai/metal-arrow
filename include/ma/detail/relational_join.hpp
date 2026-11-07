#pragma once
#include "ma/detail/column.hpp"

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
                              const ChunkedView* payload = nullptr);
LookupBuffers left_lookup_i32(ma_context*, const ChunkedView& probe, const ChunkedView& build, uint32_t cardinality);
struct InnerGatherBuffers {
    uint64_t rows = 0;
    std::vector<BufferPtr> values;
};
InnerGatherBuffers inner_gather_i32(ma_context*, const ChunkedView& probe, const ChunkedView& build,
                                    uint32_t cardinality, const std::vector<ChunkedView>& payloads,
                                    const uint32_t* sides);
} // namespace ma::detail::gpu
