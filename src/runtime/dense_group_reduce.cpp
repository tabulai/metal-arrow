#include "dense_group_float.hpp"
#include "gpu_internal.hpp"
#include "gpu_scan_u32.hpp"
#include "ma/detail/parallel.hpp"
#include "ma/detail/relational_group.hpp"
#include "ma/detail/views.hpp"
#include "../kernels/dense_group_reduce.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>

namespace ma::detail::gpu {
static_assert(sizeof(relational::GroupReduceSlot) == 32 &&
              offsetof(relational::GroupReduceSlot, sum_v) == 24);

BufferPtr dense_reduce(ma_context* ctx, const ma_fixed_width_view& k, const ma_fixed_width_view& a,
                       const ma_fixed_width_view& b, const ma_fixed_width_view& v, uint32_t cardinality,
                       const uint8_t* key_data, const uint8_t* value_data) {
    require_gpu(ctx, k.length);
    auto slots = allocate(ctx, uint64_t{cardinality} * sizeof(relational::GroupReduceSlot),
                          k.length ? Fill::device_zero : Fill::zero);
    if (!k.length) {
        record_gpu(ctx, 1, 0, 0, 0);
        return slots;
    }
    const bool has_v = (v.values != nullptr) || (value_data != nullptr);
    const auto tiles = static_cast<uint32_t>(groups(k.length, MA_RADIX_TILE));
    const bool small = cardinality <= MA_RADIX_BUCKETS;
    // Keep each CPU slice on whole GPU histogram tiles. The GPU's per-slice
    // group counts give the CPU each key's exact source-order ordinal.
    const auto desired = std::clamp<uint64_t>(k.length / 131072, 1, 64);
    const auto tiles_per_slice = static_cast<uint32_t>(groups(tiles, desired));
    const auto slices = static_cast<uint32_t>(groups(tiles, tiles_per_slice));
    const auto shift = std::max<uint32_t>(8, std::bit_width(cardinality - 1)) - 8;
    const uint64_t v_off = v.values ? element_offset(v.values, ctx, v.values_offset, 8) : 0;
    const MADenseReduceParams p{k.length, element_offset(k.values, ctx, k.values_offset, 4),
                                element_offset(a.values, ctx, a.values_offset, 4),
                                element_offset(b.values, ctx, b.values_offset, 4),
                                v_off, tiles, cardinality, tiles_per_slice, shift};
    const uint64_t entries = uint64_t{tiles} * MA_RADIX_BUCKETS;
    auto flags = scratch(ctx, sizeof(uint32_t), Fill::device_zero);
    auto out = bind_new(slots, ctx);
    auto flag = bind_new(flags, ctx);
    BufferPtr bucket_keys, bucket_values, offsets, slice_counts;
    if (small && has_v) {
        slice_counts = scratch(ctx, uint64_t{slices} * cardinality * sizeof(uint32_t), Fill::device_zero);
    }
    {
        BufferPtr counts;
        std::optional<ScanU32> scan;
        if (!small && has_v) {
            counts = scratch(ctx, entries * sizeof(uint32_t), Fill::scratch_uninitialized);
            offsets = scratch(ctx, (entries + 1) * sizeof(uint32_t), Fill::scratch_uninitialized);
            bucket_keys = scratch(ctx, k.length * 4, Fill::scratch_uninitialized);
            bucket_values = scratch(ctx, k.length * 8, Fill::scratch_uninitialized);
            scan.emplace(prepare_scan_u32(ctx, entries, true));
        }
        Batch batch(ctx);
        if (small) {
            if (has_v) {
                batch.dispatch("ma_dense_reduce_small", p,
                               {bind(k.values, ctx), bind(a.values, ctx), bind(b.values, ctx),
                                out, flag, bind_new(slice_counts, ctx)}, tiles);
            } else {
                batch.dispatch("ma_dense_reduce_small_nov", p,
                               {bind(k.values, ctx), bind(a.values, ctx), bind(b.values, ctx),
                                out, flag}, tiles);
            }
        } else if (has_v) {
            batch.dispatch("ma_dense_reduce_large", p,
                           {bind(k.values, ctx), bind(a.values, ctx), bind(b.values, ctx),
                            out, bind_new(counts, ctx), flag}, tiles);
            encode_scan_u32(batch, ctx, *scan, bind_new(counts, ctx), bind_new(offsets, ctx), flag);
            const MARadixExtParams radix{k.length, p.keys_offset, p.v_offset, 0ull, tiles, shift, 8, 1,
                                         MA_RADIX_FLAG_WRITE_KEYS, 0u};
            batch.dispatch("ma_radix_scatter_u32_k4_v8", radix,
                           {bind(k.values, ctx), bind(v.values, ctx), bind_new(offsets, ctx),
                            bind_new(bucket_keys, ctx), bind_new(bucket_values, ctx)}, tiles);
        } else {
            batch.dispatch("ma_dense_reduce_large_nov", p,
                           {bind(k.values, ctx), bind(a.values, ctx), bind(b.values, ctx),
                            out, flag}, tiles);
        }
        batch.commit_and_wait();
    }
    const uint32_t status = word(flags, ctx);
    if (status & 1u) throw Error(MA_EINVAL, "group key outside declared domain");
    auto* result = reinterpret_cast<relational::GroupReduceSlot*>(mutable_data(slots.get()));
    if (!has_v) {
        parallel::parallel_for(cardinality, 32768, [&](unsigned, uint64_t begin, uint64_t end) {
            for (uint64_t code = begin; code < end; ++code) {
                if (result[code].count) result[code].first = ~result[code].first;
            }
        });
    } else if (small) {
        finish_small_dense_float_sums(ctx, reinterpret_cast<const int32_t*>(key_data),
                                      reinterpret_cast<const double*>(value_data), static_cast<uint32_t>(k.length),
                                      cardinality, result,
                                      reinterpret_cast<const uint32_t*>(read(slice_counts.get(), ctx).data),
                                      slices, tiles_per_slice * MA_RADIX_TILE);
    } else {
        std::array<uint32_t, MA_RADIX_BUCKETS + 1> starts;
        const auto* prefixes = reinterpret_cast<const uint32_t*>(read(offsets.get(), ctx).data);
        for (size_t j = 0; j < starts.size(); ++j) starts[j] = prefixes[j * tiles];
        offsets.reset();
        finish_dense_float_sums(ctx, reinterpret_cast<const int32_t*>(read(bucket_keys.get(), ctx).data),
                                reinterpret_cast<const double*>(read(bucket_values.get(), ctx).data),
                                starts.data(), MA_RADIX_BUCKETS, cardinality, result);
    }
    record_gpu(ctx, 1, 0, 0, 0);
    return slots;
}
} // namespace ma::detail::gpu
