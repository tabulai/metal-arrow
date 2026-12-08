#pragma once
// Internal header exposing Wave 1 native uint32 scans, extended radix passes
// (uint32 offsets, 64-bit flip_mask, fused digit-0 tile histogram, omitted
// final keys, inline u32->u64 widening), internal u32 sort indices, and
// MA_ASSERT_INTERNAL-guarded unchecked column gathers without editing
// gpu_internal.hpp.
#include "gpu_internal.hpp"

#include <cstdint>
#include <vector>

namespace ma::detail::gpu {

// ---- native uint32 exclusive scan (gpu_construction.cpp) --------------------

struct ScanU32 {
    MAScanParams params{};
    BufferPtr sums; // (tiles + 1) * uint32_t
};
ScanU32 prepare_scan_u32(ma_context* context, uint64_t count, bool include_total = true);
void encode_scan_u32_reduce(Batch& batch, ma_context* context, const ScanU32& scan, Binding input, Binding flags);
void encode_scan_u32_apply(Batch& batch, ma_context* context, const ScanU32& scan, Binding input, Binding output);
void encode_scan_u32(Batch& batch, ma_context* context, const ScanU32& scan, Binding input, Binding output,
                     Binding flags);

// ---- extended uint32-offset radix passes (gpu_primitives.cpp) ---------------

void encode_global_histograms_ext(Batch& batch, Binding keys, uint32_t key_width, const MARadixExtParams& params,
                                  Binding histogram, Binding flags, const Binding* tile_d0 = nullptr);

struct RadixExtBuffers {
    Binding source_keys;
    Binding source_values;          // unread when params.flags & MA_RADIX_FLAG_IOTA_VALUES
    const ma_buffer* target_keys;   // may be nullptr when write_final_keys is false
    const ma_buffer* target_values;
    const ma_buffer* scratch_keys;   // null with fewer than two passes
    const ma_buffer* scratch_values; // null with fewer than two passes
    Binding counts;                  // 256 * tiles * uint32_t
    Binding sums;                    // (scan.tiles + 1) * uint32_t
    Binding scan_flags;
    bool write_final_keys = true;
    bool widen_final_u64 = false; // input values are u32 (or iota); final pass writes u64
    bool has_tile_d0 = false;     // `counts` already holds digit-0 tile counts for pass 0
};

void encode_radix_passes_u32(Batch& batch, ma_context* context, const MARadixExtParams& params, uint32_t key_width,
                             uint32_t value_width, const std::vector<uint32_t>& digits,
                             const RadixExtBuffers& buffers);

// ---- internal assertions & unchecked gather (gpu_columns.cpp) ---------------

// True when MA_ASSERT_INTERNAL=1 is present in the environment (ADR 0009).
bool internal_assertions_enabled() noexcept;

// Unchecked multi-column gather by int64 global indices (-1 for null when
// `indices_may_be_null` is true). When MA_ASSERT_INTERNAL=1, validates every
// index against [0, source_rows) and throws MA_EBACKEND on violation.
std::vector<ArrayPtr> gather_unchecked(ma_context* context, const std::vector<ChunkedView>& columns,
                                       uint64_t source_rows, const ma_buffer* indices, uint64_t index_offset,
                                       uint64_t out_rows, bool indices_may_be_null);

// Stable sort returning uint32 source row indices (rows <= UINT32_MAX).
BufferPtr sort_indices_u32(ma_context* context, std::vector<Key>& keys, uint64_t count, uint32_t null_placement);

} // namespace ma::detail::gpu
