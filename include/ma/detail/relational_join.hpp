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
LookupBuffers left_lookup_i64(ma_context*, const ChunkedView& probe, const ChunkedView& build,
                              bool nulls_equal, const ChunkedView* payload = nullptr);
// Nonnullable Arrow Boolean values, packed in probe order; duplicate build keys are allowed.
BufferPtr membership_i64(ma_context*, const ChunkedView& probe, const ChunkedView& build, bool nulls_equal);
} // namespace ma::detail::gpu
