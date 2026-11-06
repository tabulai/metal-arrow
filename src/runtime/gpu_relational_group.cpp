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

relational::GroupOutput group_sum_codes_i32(ma_context* context, const ChunkedView& keys, const ChunkedView& values,
                                            uint32_t cardinality) {
    static_assert(MA_GROUP_CODE_MAX_GROUPS <= MA_GPU_THREADS);
    const uint64_t rows = static_cast<uint64_t>(keys.offsets->back());
    require_gpu(context, rows);
    if (!rows) {
        auto result = relational::finish_groups(context, keys, values, nullptr, 0, false);
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    const auto width = static_cast<uint32_t>(keys.schema->layout.byte_width);
    auto slots = allocate(context, uint64_t{cardinality} * sizeof(MACodePairSlot), Fill::zero);
    {
        std::vector<MTL::Buffer*> resources;
        const auto k = make_table(context, arrays_of(*keys.chunks), keys.offsets->data(), width, resources);
        const auto v = make_table(context, arrays_of(*values.chunks), values.offsets->data(), 4, resources);
        const auto error = allocate(context, sizeof(uint32_t), Fill::zero);
        const MACodeSumParams params{static_cast<uint32_t>(rows), cardinality, k.count, v.count, width, 0};
        const bool contiguous = k.count == 1 && v.count == 1 && !k.validity && !v.validity;
        const auto name = contiguous ? kernel("ma_single_code_sum_w", width) : "ma_single_code_sum_chunked";
        Batch batch(context);
        batch.use(resources);
        batch.dispatch(name.c_str(), params, {bind_new(k.entries, context), bind_new(v.entries, context),
                       bind_new(slots, context), bind_new(error, context)}, groups(rows, MA_GROUP_TILE));
        batch.commit_and_wait();
        if (word(error, context)) throw Error(MA_EINVAL, "categorical code outside declared domain");
    }
    const auto* cells = reinterpret_cast<const MACodePairSlot*>(read(slots.get(), context).data);
    Scratch<relational::Group> found(context, cardinality);
    uint32_t used = 0;
    for (uint32_t code = 0; code < cardinality; ++code) {
        const auto& cell = cells[code];
        if (!cell.first_inv) continue;
        const uint64_t bits = (uint64_t{cell.hi} << 32) | cell.lo;
        found[used++] = {uint64_t{~cell.first_inv} + 1, code, std::bit_cast<int64_t>(bits)};
    }
    slots.reset();
    auto result = relational::finish_groups(context, keys, values, found.data(), used, false);
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

relational::CodePairOutput group_sum_codes2_i32(ma_context* context, const ChunkedView& key0, const ChunkedView& key1,
                                                const ChunkedView& values, uint32_t card0, uint32_t card1) {
    const auto rows = static_cast<uint64_t>(values.offsets->back());
    require_gpu(context, rows);
    if (rows == 0) {
        auto result = relational::finish_code_pairs(context, key0, key1, nullptr, 0, card1);
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }

    const auto width0 = static_cast<uint32_t>(key0.schema->layout.byte_width);
    const auto width1 = static_cast<uint32_t>(key1.schema->layout.byte_width);
    // The public wrapper has bounded the product and checked the key/value types.
    const uint32_t slots = card0 * card1;
    auto table = allocate(context, uint64_t{slots} * sizeof(MACodePairSlot), Fill::zero);
    {
        std::vector<MTL::Buffer*> resources;
        const auto a = make_table(context, arrays_of(*key0.chunks), key0.offsets->data(), width0, resources);
        const auto b = make_table(context, arrays_of(*key1.chunks), key1.offsets->data(), width1, resources);
        const auto v = make_table(context, arrays_of(*values.chunks), values.offsets->data(), 4, resources);
        auto error = allocate(context, sizeof(uint32_t), Fill::zero);
        const MACodePairParams params{static_cast<uint32_t>(rows), card0, card1, a.count, b.count, v.count,
                                      width0, width1};
        const bool contiguous = a.count == 1 && b.count == 1 && v.count == 1 && width0 == width1 &&
                                !a.validity && !b.validity && !v.validity;
        const auto name = contiguous ? kernel("ma_code_pair_sum_w", width0) : "ma_code_pair_sum_general";
        Batch batch(context);
        batch.use(resources);
        batch.dispatch(name.c_str(), params, {bind_new(a.entries, context), bind_new(b.entries, context),
                       bind_new(v.entries, context), bind_new(table, context), bind_new(error, context)},
                       groups(rows, MA_GPU_THREADS));
        batch.commit_and_wait();
        if (word(error, context)) throw Error(MA_EINVAL, "categorical code outside declared domain");
    }

    const auto* cells = reinterpret_cast<const MACodePairSlot*>(read(table.get(), context).data);
    uint32_t count = 0;
    for (uint32_t slot = 0; slot < slots; ++slot) count += cells[slot].first_inv != 0;
    Scratch<relational::Group> groups_found(context, count);
    uint32_t output = 0;
    for (uint32_t slot = 0; slot < slots; ++slot) {
        const auto& cell = cells[slot];
        if (!cell.first_inv) continue;
        const uint64_t bits = (uint64_t{cell.hi} << 32) | cell.lo;
        groups_found[output++] = {uint64_t{~cell.first_inv} + 1, slot, std::bit_cast<int64_t>(bits)};
    }
    table.reset();
    auto result = relational::finish_code_pairs(context, key0, key1, groups_found.data(), count, card1);
    record_gpu(context, 1, 0, 0, 0);
    return result;
}
} // namespace ma::detail::gpu
