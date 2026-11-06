#include "gpu_internal.hpp"
#include "ma/detail/relational_group.hpp"
#include "ma/detail/keys.hpp"
#include "../kernels/relational_group.h"

#include <bit>

namespace ma::detail::gpu {
std::pair<ColumnPtr, ColumnPtr> group_sum_i64(ma_context* context, const ChunkedView& keys,
                                              const ChunkedView& values, bool checked) {
    const auto rows = static_cast<uint64_t>(keys.offsets->back());
    require_gpu(context, rows);
    if (!rows) {
        auto out = relational::finish_groups(context, keys, values, nullptr, 0, checked);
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
        table = allocate(context, uint64_t(slots) * sizeof(MAGroupSlot), Fill::zero);
        auto retry = allocate(context, sizeof(uint32_t), Fill::zero);
        const MAGroupSumParams params{static_cast<uint32_t>(rows), key_table.count, value_table.count, slots,
                                      slots >= maximum ? slots : std::min(slots, 64u), 0};
        Batch batch(context);
        batch.use(resources);
        batch.dispatch(dense ? "ma_group_i64_dense" : "ma_group_i64_hash", params,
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
    uint64_t count = 0;
    for (uint32_t slot = 0; slot < slots; ++slot) count += cells[slot].first_inv != 0;
    Scratch<relational::Group> packed(context, count);
    const auto input = rows_of(keys);
    Cursor cursor(context, input);
    uint64_t output = 0;
    for (uint32_t slot = 0; slot < slots; ++slot) {
        const auto& cell = cells[slot];
        if (!cell.first_inv) continue;
        const uint32_t first = ~cell.first_inv;
        int64_t id = slot;
        if (!dense) {
            const auto key = cursor.at(first);
            id = signed_value(key.values + 8 * key.row, 8);
        }
        const uint64_t low = (uint64_t(cell.mid) << 32) | cell.lo;
        const __int128_t high = std::bit_cast<int32_t>(cell.hi);
        packed[output++] = {uint64_t(first) + 1, id, high * (__int128_t{1} << 64) + low};
    }
    table.reset();
    auto result = relational::finish_groups(context, keys, values, packed.data(), count, checked);
    record_gpu(context, 1, 0, 0, 0);
    return result;
}
} // namespace ma::detail::gpu
