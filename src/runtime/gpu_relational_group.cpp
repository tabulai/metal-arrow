#include "gpu_internal.hpp"
#include "ma/detail/relational_group.hpp"
#include "ma/detail/keys.hpp"
#include "../kernels/relational_group.h"

#include <bit>
#include <type_traits>

namespace ma::detail::gpu {
namespace {
template<bool WithCounts>
auto group_i64(ma_context* context, const ChunkedView& keys, const ChunkedView& values, bool checked) {
    using Group = std::conditional_t<WithCounts, relational::GroupStats, relational::Group>;
    auto finish = [&](Group* groups, uint64_t n, uint64_t null_first) {
        if constexpr (WithCounts)
            return relational::finish_group_stats(context, keys, values, groups, n, null_first, checked);
        else
            return relational::finish_groups(context, keys, values, groups, n, checked);
    };
    const auto rows = static_cast<uint64_t>(keys.offsets->back());
    require_gpu(context, rows);
    if (!rows) {
        auto out = finish(nullptr, 0, 0);
        record_gpu(context, 1, 0, 0, 0);
        return out;
    }

    std::vector<MTL::Buffer*> resources;
    auto key_table = make_table(context, arrays_of(*keys.chunks), keys.offsets->data(), 8, resources);
    auto value_table = make_table(context, arrays_of(*values.chunks), values.offsets->data(), 8, resources);
    // A dense 256-key group array is small and handles the P2 workload. If any
    // key falls outside it, re-run the *whole* input through a sparse hash.
    // Grow only when probe limits are reached. Discard partial counts on retry.
    const uint64_t maximum = std::bit_ceil(std::min<uint64_t>(2 * rows, uint64_t{1} << 31));
    uint32_t slots = MA_GPU_THREADS;
    bool dense = true;
    BufferPtr table;
    for (;;) {
        const uint64_t cells = uint64_t(slots) + WithCounts;
        const auto bytes = cells * (sizeof(MAGroupSlot) + (WithCounts ? sizeof(MAGroupCounts) : 0));
        table = allocate(context, bytes, Fill::zero);
        auto retry = allocate(context, sizeof(uint32_t), Fill::zero);
        const MAGroupSumParams params{static_cast<uint32_t>(rows), key_table.count, value_table.count, slots,
                                      slots >= maximum ? slots : std::min(slots, 64u), WithCounts};
        Batch batch(context);
        batch.use(resources);
        const char* dense_kernel = WithCounts ? "ma_group_stats_i64_dense" : "ma_group_i64_dense";
        batch.dispatch(dense ? dense_kernel : "ma_group_i64_hash", params,
                       {bind_new(key_table.entries, context), bind_new(value_table.entries, context),
                        bind_new(table, context), bind_new(retry, context)},
                       groups(rows, dense ? MA_GROUP_TILE : MA_GPU_THREADS));
        batch.commit_and_wait();
        if (!word(retry, context)) break;
        table.reset();
        if (!dense && slots == maximum) throw Error(MA_ENOTSUP, "group hash exceeds Metal slot limit");
        slots = static_cast<uint32_t>(std::min(maximum, dense ? uint64_t{512} : uint64_t(slots) * 4));
        dense = false;
    }

    const auto* cells = reinterpret_cast<const MAGroupSlot*>(read(table.get(), context).data);
    const uint32_t cell_count = slots + WithCounts;
    const auto* counts = reinterpret_cast<const MAGroupCounts*>(cells + cell_count);
    uint64_t count = 0;
    for (uint32_t slot = 0; slot < cell_count; ++slot) count += cells[slot].first_inv != 0;
    Scratch<Group> packed(context, count);
    const auto input = rows_of(keys);
    Cursor cursor(context, input);
    uint64_t output = 0, null_first = 0;
    for (uint32_t slot = 0; slot < cell_count; ++slot) {
        const auto& cell = cells[slot];
        if (!cell.first_inv) continue;
        const uint32_t first = ~cell.first_inv;
        int64_t id = slot;
        if (WithCounts && slot == slots) {
            id = 0; // The output bitmap carries nullness independently of every Int64 value.
            null_first = uint64_t(first) + 1;
        } else if (!dense) {
            const auto key = cursor.at(first);
            id = signed_value(key.values + 8 * key.row, 8);
        }
        const uint64_t low = (uint64_t(cell.mid) << 32) | cell.lo;
        const __int128_t high = std::bit_cast<int32_t>(cell.hi);
        Group& group = packed[output++];
        group.first = uint64_t(first) + 1;
        group.key = id;
        group.sum = high * (__int128_t{1} << 64) + low;
        if constexpr (WithCounts) {
            group.rows = counts[slot].rows;
            group.valid = counts[slot].valid;
        }
    }
    table.reset();
    auto result = finish(packed.data(), count, null_first);
    record_gpu(context, 1, 0, 0, 0);
    return result;
}
} // namespace

std::pair<ColumnPtr, ColumnPtr> group_sum_i64(ma_context* context, const ChunkedView& keys,
                                              const ChunkedView& values, bool checked) {
    return group_i64<false>(context, keys, values, checked);
}

relational::GroupStatsOutput group_stats_i64(ma_context* context, const ChunkedView& keys,
                                             const ChunkedView& values, bool checked) {
    return group_i64<true>(context, keys, values, checked);
}
} // namespace ma::detail::gpu
