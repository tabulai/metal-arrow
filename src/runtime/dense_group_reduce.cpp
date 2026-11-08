#include "ma/detail/views.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>

#ifdef MA_ENABLE_METAL
#include "dense_group_float.hpp"
#include "gpu_internal.hpp"
#include "../kernels/dense_group_reduce.h"

namespace ma::detail::gpu {
namespace {
static_assert(sizeof(ma_group_reduce_slot) == 32 && offsetof(ma_group_reduce_slot, sum_v) == 24);

BufferPtr dense_reduce(ma_context* ctx, const ma_fixed_width_view& k, const ma_fixed_width_view& a,
                       const ma_fixed_width_view& b, const ma_fixed_width_view& v, uint32_t cardinality,
                       const uint8_t* key_data, const uint8_t* value_data) {
    require_gpu(ctx, k.length);
    auto slots = allocate(ctx, uint64_t{cardinality} * sizeof(ma_group_reduce_slot), Fill::zero);
    if (!k.length) {
        record_gpu(ctx, 1, 0, 0, 0);
        return slots;
    }
    const auto tiles = static_cast<uint32_t>(groups(k.length, MA_RADIX_TILE));
    const bool small = cardinality <= MA_RADIX_BUCKETS;
    // Keep each CPU slice on whole GPU histogram tiles. The GPU's per-slice
    // group counts give the CPU each key's exact source-order ordinal.
    const auto desired = std::clamp<uint64_t>(k.length / 131072, 1, 64);
    const auto tiles_per_slice = static_cast<uint32_t>(groups(tiles, desired));
    const auto slices = static_cast<uint32_t>(groups(tiles, tiles_per_slice));
    const auto shift = std::max<uint32_t>(8, std::bit_width(cardinality - 1)) - 8;
    const MADenseReduceParams p{k.length, element_offset(k.values, ctx, k.values_offset, 4),
                                element_offset(a.values, ctx, a.values_offset, 4),
                                element_offset(b.values, ctx, b.values_offset, 4),
                                element_offset(v.values, ctx, v.values_offset, 8), tiles, cardinality,
                                tiles_per_slice, shift};
    const uint64_t entries = uint64_t{tiles} * MA_RADIX_BUCKETS;
    auto flags = allocate(ctx, sizeof(uint32_t), Fill::zero);
    auto out = bind_new(slots, ctx);
    auto flag = bind_new(flags, ctx);
    BufferPtr bucket_keys, bucket_values, offsets, slice_counts;
    if (small) slice_counts = allocate(ctx, uint64_t{slices} * cardinality * sizeof(uint32_t), Fill::zero);
    {
        BufferPtr counts;
        std::optional<Scan> scan;
        if (!small) {
            counts = allocate(ctx, entries * 8, Fill::unfilled);
            offsets = allocate(ctx, (entries + 1) * 8, Fill::unfilled);
            bucket_keys = allocate(ctx, k.length * 4, Fill::unfilled);
            bucket_values = allocate(ctx, k.length * 8, Fill::unfilled);
            scan.emplace(prepare_scan(ctx, entries));
        }
        Batch batch(ctx);
        if (small) {
            // The host already visits every float for the exact block tree.
            // Keep that snapshot off the GPU resource list and validate its
            // input bits in the same host pass instead of reading it twice.
            batch.dispatch("ma_dense_reduce_small", p,
                           {bind(k.values, ctx), bind(a.values, ctx), bind(b.values, ctx),
                            out, flag, bind_new(slice_counts, ctx)}, tiles);
        } else {
            batch.dispatch("ma_dense_reduce_large", p,
                           {bind(k.values, ctx), bind(a.values, ctx), bind(b.values, ctx), bind(v.values, ctx),
                            out, bind_new(counts, ctx), flag, flag}, tiles);
        }
        if (!small) {
            // The highest occupied byte partitions into contiguous group-code ranges.
            // All 32 key bits and all float payload bits follow one stable scatter.
            encode_scan(batch, ctx, *scan, bind_new(counts, ctx), bind_new(offsets, ctx), flag);
            const MARadixParams radix{k.length, p.keys_offset, p.v_offset, tiles, shift, 8, 1, 0, 0};
            batch.dispatch("ma_radix_scatter_k4_v8", radix,
                           {bind(k.values, ctx), bind(v.values, ctx), bind_new(offsets, ctx),
                            bind_new(bucket_keys, ctx), bind_new(bucket_values, ctx)}, tiles);
        }
        batch.dispatch("ma_dense_reduce_finish", p, {out}, groups(cardinality, MA_GPU_THREADS));
        batch.commit_and_wait();
    }
    const uint32_t status = word(flags, ctx);
    if (status & 1u) throw Error(MA_EINVAL, "group key outside declared domain");
    if (status & 2u) throw Error(MA_ENOTSUP, "dense grouped reduction requires non-NaN float inputs");
    auto* result = reinterpret_cast<ma_group_reduce_slot*>(mutable_data(slots.get()));
    if (small) {
        finish_small_dense_float_sums(ctx, reinterpret_cast<const int32_t*>(key_data),
                                      reinterpret_cast<const double*>(value_data), static_cast<uint32_t>(k.length),
                                      cardinality, result,
                                      reinterpret_cast<const uint32_t*>(read(slice_counts.get(), ctx).data),
                                      slices, tiles_per_slice * MA_RADIX_TILE);
    } else {
        std::array<uint32_t, MA_RADIX_BUCKETS + 1> starts;
        const auto* prefixes = reinterpret_cast<const uint64_t*>(read(offsets.get(), ctx).data);
        for (size_t j = 0; j < starts.size(); ++j) starts[j] = static_cast<uint32_t>(prefixes[j * tiles]);
        offsets.reset();
        finish_dense_float_sums(ctx, reinterpret_cast<const int32_t*>(read(bucket_keys.get(), ctx).data),
                                reinterpret_cast<const double*>(read(bucket_values.get(), ctx).data),
                                starts.data(), MA_RADIX_BUCKETS, cardinality, result);
    }
    record_gpu(ctx, 1, 0, 0, 0);
    return slots;
}
} // namespace
} // namespace ma::detail::gpu
#endif

extern "C" ma_status ma_group_reduce_i32x2_f64(ma_context* ctx, const ma_fixed_width_view* keys,
                                               const ma_fixed_width_view* a, const ma_fixed_width_view* b,
                                               const ma_fixed_width_view* v, uint32_t cardinality,
                                               ma_execution execution, ma_buffer** slots) {
    using namespace ma::detail;
    return api(ctx, [&] {
        if (!slots) throw Error(MA_EINVAL, "missing grouped reduction output");
        const std::array<const ma_fixed_width_view*, 4> views{keys, a, b, v};
        std::array<cpu::ValidatedView, 4> validated{};
        for (size_t i = 0; i < views.size(); ++i) {
            validated[i] = cpu::validate(ctx, views[i], false);
            if (views[i]->byte_width != (i == 3 ? 8 : 4) || views[i]->length != keys->length)
                throw Error(MA_EINVAL, "grouped reduction inputs have inconsistent widths or lengths");
            if (views[i]->validity)
                throw Error(MA_ENOTSUP, "dense grouped reduction requires all-valid inputs");
        }
        if (!cardinality || cardinality > (1u << 20) || keys->length > UINT32_MAX)
            throw Error(MA_ENOTSUP, "dense grouped reduction exceeds its supported domain or row count");
        if (!cpu::gpu_route(execution)) throw Error(MA_ENOTSUP, "dense grouped reduction requires GPU execution");
#ifdef MA_ENABLE_METAL
        auto result = gpu::dense_reduce(ctx, *keys, *a, *b, *v, cardinality, validated[0].base(), validated[3].base());
        *slots = result.release();
#else
        throw Error(MA_ENOTSUP, "GPU execution is disabled in this build");
#endif
    });
}
