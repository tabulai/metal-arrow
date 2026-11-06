#include "gpu_internal.hpp"
#include "ma/detail/relational_group.hpp"
#include "../kernels/group_range.h"

#include <cstring>

namespace ma::detail::gpu {
relational::GroupOutput group_max_minus_min_i32(ma_context* context, const ChunkedView& keys,
                                                const ChunkedView& maxima, const ChunkedView& minima,
                                                uint32_t cardinality) {
    const auto rows = static_cast<uint64_t>(keys.offsets->back());
    require_gpu(context, rows);
    if (!rows) {
        auto result = relational::finish_group_max_minus_min_i32(context, keys, nullptr, nullptr, nullptr, 0, 0);
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    const uint64_t code_groups = groups(cardinality, MA_GPU_THREADS);
    auto slots = allocate(context, uint64_t{cardinality} * sizeof(MAGroupRangeSlot), Fill::zero);
    auto starts = allocate(context, (uint64_t{cardinality} + 1) * sizeof(uint64_t), Fill::unfilled);
    MAGroupRangeParams params{static_cast<uint32_t>(rows), cardinality, 0, 0, 0, 0};
    {
        std::vector<MTL::Buffer*> resources;
        const auto k = make_table(context, arrays_of(*keys.chunks), keys.offsets->data(), 4, resources);
        const auto a = make_table(context, arrays_of(*maxima.chunks), maxima.offsets->data(), 4, resources);
        const auto b = make_table(context, arrays_of(*minima.chunks), minima.offsets->data(), 4, resources);
        params.key_chunks = k.count;
        params.max_chunks = a.count;
        params.min_chunks = b.count;
        const bool contiguous = k.count == 1 && a.count == 1 && b.count == 1 && !k.validity && !a.validity && !b.validity;
        const auto counts = allocate(context, uint64_t{cardinality} * sizeof(uint64_t), Fill::unfilled);
        const auto scan = prepare_scan(context, cardinality);
        const auto error = allocate(context, sizeof(uint32_t), Fill::zero);
        const auto table = bind_new(slots, context);
        const auto flag = bind_new(error, context);
        Batch batch(context);
        batch.use(resources);
        batch.dispatch(contiguous ? "ma_group_range_contiguous" : "ma_group_range_chunked", params,
                       {bind_new(k.entries, context), bind_new(a.entries, context), bind_new(b.entries, context),
                        table, flag}, groups(rows, MA_GPU_THREADS));
        batch.dispatch("ma_group_range_counts", params, {table, bind_new(counts, context)}, code_groups);
        encode_scan(batch, context, scan, bind_new(counts, context), bind_new(starts, context), flag);
        batch.commit_and_wait();
        if (word(error, context)) throw Error(MA_EINVAL, "categorical code outside declared domain");
    }

    uint64_t packed;
    std::memcpy(&packed, read(starts.get(), context).data + uint64_t{cardinality} * sizeof(uint64_t), sizeof(packed));
    const uint32_t count = static_cast<uint32_t>(packed);
    const uint32_t nulls = static_cast<uint32_t>(packed >> 32);
    BufferPtr out_keys, differences, validity;
    if (count) {
        params.out_count = count;
        auto buffers = outputs(context, std::array{uint64_t{count} * 4, uint64_t{count} * 8, cpu::bitmap_bytes(count)},
                               std::array{true, true, nulls != 0}, Fill::unfilled);
        out_keys = std::move(buffers[0]);
        differences = std::move(buffers[1]);
        validity = std::move(buffers[2]);
        Batch batch(context);
        const auto prefix = bind_new(starts, context);
        batch.dispatch("ma_group_range_emit", params, {bind_new(slots, context), prefix, bind_new(out_keys, context),
                       bind_new(differences, context)}, code_groups);
        if (nulls) {
            batch.dispatch("ma_group_range_validity", params, {bind_new(out_keys, context), prefix, bind_new(validity, context)},
                           groups(cpu::bitmap_bytes(count), MA_GPU_THREADS));
        }
        batch.commit_and_wait();
    }
    auto result = relational::finish_group_max_minus_min_i32(context, keys, std::move(out_keys), std::move(differences),
                                                              std::move(validity), count, nulls);
    record_gpu(context, 1, 0, 0, 0);
    return result;
}
} // namespace ma::detail::gpu
