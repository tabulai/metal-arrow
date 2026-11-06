#include "ma/detail/relational_group.hpp"
#include "ma/detail/keys.hpp"
#include "ma/detail/options.hpp"

#include <bit>

namespace ma::detail::relational {

GroupOutput finish_groups(ma_context* context, const ChunkedView& keys, const ChunkedView& values,
                          Group* groups, uint64_t count, bool checked) {
    for (uint64_t i = 0; checked && i < count; ++i) {
        if (groups[i].sum < INT64_MIN || groups[i].sum > INT64_MAX)
            throw Error(MA_EOVERFLOW, "int64 grouped sum overflow");
    }
    BufferPtr key_buffer, sum_buffer;
    if (count) {
        std::sort(groups, groups + count, [](const Group& a, const Group& b) { return a.first < b.first; });
        const auto bytes = cpu::multiply(count, sizeof(int64_t), "group output size overflow");
        const auto capacity = cpu::multiply(padded_capacity(bytes, context), 2, "group output capacity overflow");
        auto reservation = reserve(context, capacity);
        key_buffer = allocate_reserved(context, reservation, bytes, Fill::unfilled);
        sum_buffer = allocate_reserved(context, reservation, bytes, Fill::unfilled);
        auto* out_keys = reinterpret_cast<int64_t*>(mutable_data(key_buffer.get()));
        auto* out_sums = reinterpret_cast<uint64_t*>(mutable_data(sum_buffer.get()));
        for (uint64_t i = 0; i < count; ++i) {
            out_keys[i] = groups[i].key;
            out_sums[i] = static_cast<uint64_t>(groups[i].sum);
        }
    }
    return {make_column(context, result_array(context, keys.schema, count, 0, nullptr, std::move(key_buffer))),
            make_column(context, result_array(context, values.schema, count, 0, nullptr, std::move(sum_buffer)))};
}

namespace {
// The host reference uses its own integer hash and exact signed 128-bit sums.
// The table grows with observed groups and charges both sides of a resize.
uint64_t slot_for(Group* table, uint64_t capacity, int64_t key) {
    uint64_t hash = std::bit_cast<uint64_t>(key);
    hash = (hash ^ (hash >> 30)) * 0xbf58476d1ce4e5b9ULL;
    hash = (hash ^ (hash >> 27)) * 0x94d049bb133111ebULL;
    uint64_t slot = (hash ^ (hash >> 31)) & (capacity - 1);
    while (table[slot].first && table[slot].key != key) slot = (slot + 1) & (capacity - 1);
    return slot;
}

GroupOutput cpu_groups(ma_context* context, const ChunkedView& keys, const ChunkedView& values, bool checked) {
    const auto key_rows = rows_of(keys), value_rows = rows_of(values);
    Cursor key_cursor(context, key_rows), value_cursor(context, value_rows);
    uint64_t capacity = 0, used = 0;
    std::unique_ptr<Scratch<Group>> table;
    for (uint64_t row = 0; row < key_rows.length(); ++row) {
        const auto key = key_cursor.at(row);
        if (key.null()) continue;
        const auto id = signed_value(key.values + 8 * key.row, 8);
        uint64_t slot = capacity ? slot_for(table->data(), capacity, id) : 0;
        if (!capacity || (!(*table)[slot].first && used >= capacity - capacity / 4)) {
            const auto next = capacity ? cpu::multiply(capacity, 2, "group table size overflow") : 8;
            auto larger = std::make_unique<Scratch<Group>>(context, next);
            for (uint64_t i = 0; i < capacity; ++i) {
                const Group& group = (*table)[i];
                if (group.first) (*larger)[slot_for(larger->data(), next, group.key)] = group;
            }
            capacity = next;
            table = std::move(larger);
            slot = slot_for(table->data(), capacity, id);
        }
        Group& group = (*table)[slot];
        if (!group.first) {
            group = {row + 1, id, 0};
            ++used;
        }
        const auto value = value_cursor.at(row);
        if (!value.null()) group.sum += signed_value(value.values + 8 * value.row, 8);
    }
    uint64_t output = 0;
    for (uint64_t i = 0; i < capacity; ++i)
        if ((*table)[i].first) (*table)[output++] = (*table)[i];
    return finish_groups(context, keys, values, table ? table->data() : nullptr, used, checked);
}
} // namespace
} // namespace ma::detail::relational

extern "C" ma_status ma_chunked_group_sum_i64(ma_context* context, const ma_chunked_column* keys,
                                               const ma_chunked_column* values, const ma_group_sum_options* options,
                                               ma_execution execution, ma_column** group_keys, ma_column** sums) {
    using namespace ma::detail;
    return api(context, [&] {
        if (!group_keys || !sums || group_keys == sums)
            throw Error(MA_EINVAL, "group sum requires two distinct output locations");
        const bool gpu = cpu::gpu_route(execution);
        const auto key_view = chunked_data(keys, context), value_view = chunked_data(values, context);
        const auto& opts = checked_options(options, MA_ARROW_ABI_VERSION);
        if (opts.overflow_mode > MA_OVERFLOW_WRAP) throw Error(MA_ENOTSUP, "unsupported group sum overflow mode");
        for (const auto* schema : {key_view.schema.get(), value_view.schema.get()})
            if (schema->format != "l" || schema->dictionary || extension(*schema))
                throw Error(MA_ENOTSUP, "group sum requires plain int64 keys and values");
        if (key_view.offsets->back() != value_view.offsets->back())
            throw Error(MA_EINVAL, "group key and value lengths differ");
        const bool checked = opts.overflow_mode == MA_OVERFLOW_CHECKED;
        auto result = gpu ? gpu::group_sum_i64(context, key_view, value_view, checked)
                          : relational::cpu_groups(context, key_view, value_view, checked);
        *group_keys = result.first.release();
        *sums = result.second.release();
    });
}
