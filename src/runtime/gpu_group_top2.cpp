#include "gpu_internal.hpp"
#include "ma/detail/relational_group.hpp"
#include "../kernels/group_top2.h"

#include <cstring>

namespace ma::detail::gpu {
ColumnPtr group_top2_positions_f64(ma_context* context, const ChunkedView& keys, const ChunkedView& values,
                                   uint32_t cardinality) {
    const auto rows = static_cast<uint64_t>(keys.offsets->back());
    require_gpu(context, rows);
    if (!rows) {
        auto result = relational::finish_top2_positions(context, nullptr, 0);
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    const auto row_groups = groups(rows, MA_GPU_THREADS);
    const auto tiles = groups(cardinality, MA_GPU_THREADS);
    auto slots = scratch(context, uint64_t{cardinality} * sizeof(MAGroupTop2Slot), Fill::device_zero);
    auto starts = scratch(context, (tiles + 1) * sizeof(uint64_t), Fill::device_unfilled);
    MAGroupTop2Params params{static_cast<uint32_t>(rows), cardinality, 0, 0};
    {
        std::vector<MTL::Buffer*> resources;
        const auto key_table = make_table(context, arrays_of(*keys.chunks), keys.offsets->data(), 4, resources);
        const auto value_table = make_table(context, arrays_of(*values.chunks), values.offsets->data(), 8, resources);
        params.key_chunks = key_table.count;
        params.value_chunks = value_table.count;
        const bool contiguous = key_table.count == 1 && value_table.count == 1 &&
                                !key_table.validity && !value_table.validity;
        const auto totals = scratch(context, tiles * sizeof(uint64_t), Fill::device_unfilled);
        const auto scan = prepare_scan(context, tiles);
        const auto error = scratch(context, sizeof(uint32_t), Fill::device_zero);
        const auto flag = bind_new(error, context);
        const auto table = bind_new(slots, context);
        const std::initializer_list<Binding> input = {bind_new(key_table.entries, context),
                                                      bind_new(value_table.entries, context), table, flag};
        Batch batch(context);
        batch.use(resources);
        batch.dispatch(contiguous ? "ma_top2_prefix_contiguous" : "ma_top2_prefix_chunked", params, input, row_groups);
        batch.dispatch(contiguous ? "ma_top2_rows_contiguous" : "ma_top2_rows_chunked", params, input, row_groups);
        batch.dispatch("ma_top2_tile_counts", params, {table, bind_new(totals, context)}, tiles);
        encode_scan(batch, context, scan, bind_new(totals, context), bind_new(starts, context), flag);
        batch.commit_and_wait();
        if (word(error, context)) throw Error(MA_EINVAL, "categorical code outside declared domain");
    }
    uint64_t count;
    std::memcpy(&count, read(starts.get(), context).data + tiles * sizeof(uint64_t), sizeof(count));
    BufferPtr positions;
    if (count) {
        positions = allocate(context, count * sizeof(uint64_t), Fill::device_unfilled);
        Batch emit(context);
        emit.dispatch("ma_top2_emit", params, {bind_new(slots, context), bind_new(starts, context),
                      bind_new(positions, context)}, tiles);
        emit.commit_async({positions.get()});
    }
    auto result = relational::finish_top2_positions(context, std::move(positions), count);
    record_gpu(context, 1, 0, 0, 0);
    return result;
}
} // namespace ma::detail::gpu
