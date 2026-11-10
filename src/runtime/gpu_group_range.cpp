#include "gpu_internal.hpp"
#include "ma/detail/relational_group.hpp"
#include "../kernels/group_range.h"

#include <cstring>

namespace ma::detail::gpu {
relational::ExtremaOutput group_extrema_i32(ma_context* context, const ChunkedView& keys,
                                            const ChunkedView* maxima, const ChunkedView* minima,
                                            uint32_t cardinality) {
    const bool want_max = maxima != nullptr;
    const bool want_min = minima != nullptr;
    const auto rows = static_cast<uint64_t>(keys.offsets->back());
    require_gpu(context, rows);
    if (!rows) {
        auto result = relational::finish_group_extrema_i32(context, keys, nullptr, nullptr, nullptr, 0, want_max,
                                                           nullptr, nullptr, 0, want_min, 0);
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    const uint64_t code_groups = groups(cardinality, MA_GPU_THREADS);
    auto slots = scratch(context, uint64_t{cardinality} * sizeof(MAGroupRangeSlot), Fill::device_zero);
    auto starts = scratch(context, (uint64_t{cardinality} + 1) * sizeof(uint64_t), Fill::device_unfilled);
    MAGroupRangeParams params{static_cast<uint32_t>(rows), cardinality, 0, 0, 0, 0,
                              uint32_t(want_max), uint32_t(want_min)};
    {
        std::vector<MTL::Buffer*> resources;
        const auto k = make_table(context, arrays_of(*keys.chunks), keys.offsets->data(), 4, resources);
        Table a, b;
        if (want_max) a = make_table(context, arrays_of(*maxima->chunks), maxima->offsets->data(), 4, resources);
        if (want_min) b = make_table(context, arrays_of(*minima->chunks), minima->offsets->data(), 4, resources);
        params.key_chunks = k.count;
        params.max_chunks = a.count;
        params.min_chunks = b.count;
        const bool contiguous = k.count == 1 && !k.validity &&
                                (!want_max || (a.count == 1 && !a.validity)) &&
                                (!want_min || (b.count == 1 && !b.validity));
        const auto counts = scratch(context, uint64_t{cardinality} * sizeof(uint64_t), Fill::device_unfilled);
        const auto scan = prepare_scan(context, cardinality);
        const auto error = scratch(context, sizeof(uint32_t), Fill::device_zero);
        const auto table = bind_new(slots, context);
        const auto flag = bind_new(error, context);
        const auto k_bind = bind_new(k.entries, context);
        const auto a_bind = want_max ? bind_new(a.entries, context) : k_bind;
        const auto b_bind = want_min ? bind_new(b.entries, context) : k_bind;
        Batch batch(context);
        batch.use(resources);
        batch.dispatch(contiguous ? "ma_group_range_contiguous" : "ma_group_range_chunked", params,
                       {k_bind, a_bind, b_bind, table, flag}, groups(rows, MA_GPU_THREADS));
        batch.dispatch("ma_group_range_counts", params, {table, bind_new(counts, context)}, code_groups);
        encode_scan(batch, context, scan, bind_new(counts, context), bind_new(starts, context), flag);
        batch.commit_and_wait();
        if (word(error, context)) throw Error(MA_EINVAL, "categorical code outside declared domain");
    }

    uint64_t packed;
    std::memcpy(&packed, read(starts.get(), context).data + uint64_t{cardinality} * sizeof(uint64_t), sizeof(packed));
    constexpr uint64_t mask21 = (1ull << 21) - 1ull;
    const auto count = static_cast<uint32_t>(packed & mask21);
    const auto nulls_max = static_cast<uint32_t>((packed >> 21) & mask21);
    const auto nulls_min = static_cast<uint32_t>((packed >> 42) & mask21);
    BufferPtr out_keys, out_max, valid_max, out_min, valid_min;
    if (count) {
        params.out_count = count;
        const auto bmp = cpu::bitmap_bytes(count);
        auto buffers = outputs(context,
                               std::array{uint64_t{count} * 4, uint64_t{count} * 4, bmp, uint64_t{count} * 4, bmp},
                               std::array{true, want_max, want_max && nulls_max != 0,
                                          want_min, want_min && nulls_min != 0},
                               Fill::device_unfilled);
        out_keys = std::move(buffers[0]);
        out_max = std::move(buffers[1]);
        valid_max = std::move(buffers[2]);
        out_min = std::move(buffers[3]);
        valid_min = std::move(buffers[4]);
        Batch batch(context);
        const auto prefix = bind_new(starts, context);
        const auto k_out = bind_new(out_keys, context);
        batch.dispatch("ma_group_range_emit", params,
                       {bind_new(slots, context), prefix, k_out,
                        want_max ? bind_new(out_max, context) : k_out,
                        want_min ? bind_new(out_min, context) : k_out},
                       code_groups);
        if ((want_max && nulls_max) || (want_min && nulls_min)) {
            MAGroupRangeParams vparams = params;
            vparams.want_max = uint32_t(want_max && nulls_max != 0);
            vparams.want_min = uint32_t(want_min && nulls_min != 0);
            batch.dispatch("ma_group_range_validity", vparams,
                           {k_out, prefix,
                            vparams.want_max ? bind_new(valid_max, context) : k_out,
                            vparams.want_min ? bind_new(valid_min, context) : k_out},
                           groups(bmp, MA_GPU_THREADS));
        }
        batch.commit_async({out_keys.get(), out_max.get(), valid_max.get(), out_min.get(), valid_min.get()});
    }
    auto result = relational::finish_group_extrema_i32(context, keys, std::move(out_keys),
                                                       std::move(out_max), std::move(valid_max), nulls_max, want_max,
                                                       std::move(out_min), std::move(valid_min), nulls_min, want_min,
                                                       count);
    record_gpu(context, 1, 0, 0, 0);
    return result;
}
} // namespace ma::detail::gpu
