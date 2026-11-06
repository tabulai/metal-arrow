#include "ma/detail/relational_group.hpp"
#include "ma/detail/keys.hpp"
#include "ma/detail/options.hpp"

#include <bit>
#include <cmath>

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
        const auto width = keys.schema->layout.byte_width;
        const auto key_bytes = cpu::multiply(count, width, "group key output size overflow");
        const auto sum_bytes = cpu::multiply(count, sizeof(int64_t), "group sum output size overflow");
        const auto capacity = cpu::add(padded_capacity(key_bytes, context), padded_capacity(sum_bytes, context),
                                       "group output capacity overflow");
        auto reservation = reserve(context, capacity);
        key_buffer = allocate_reserved(context, reservation, key_bytes, Fill::unfilled);
        sum_buffer = allocate_reserved(context, reservation, sum_bytes, Fill::unfilled);
        auto* out_keys = mutable_data(key_buffer.get());
        auto* out_sums = reinterpret_cast<uint64_t*>(mutable_data(sum_buffer.get()));
        for (uint64_t i = 0; i < count; ++i) {
            // Observed keys always fit their source width; Arrow is little-endian.
            std::memcpy(out_keys + i * width, &groups[i].key, width);
            out_sums[i] = static_cast<uint64_t>(groups[i].sum);
        }
    }
    auto sum_type = values.schema;
    if (sum_type->format != "l") {
        auto widened = std::make_shared<Schema>(*sum_type);
        widened->format = "l";
        widened->layout = {LayoutKind::Fixed, sizeof(int64_t)};
        sum_type = std::move(widened);
    }
    return {make_column(context, result_array(context, keys.schema, count, 0, nullptr, std::move(key_buffer))),
            make_column(context, result_array(context, std::move(sum_type), count, 0, nullptr, std::move(sum_buffer)))};
}

namespace {
// Each result code is an observed input code, so narrowing to that key's
// original signed width is exact. memcpy also permits unaligned buffer views.
void store_code(uint8_t* dest, uint64_t width, uint64_t index, uint32_t code) {
    std::memcpy(dest + index * width, &code, width);
}

void require_code_type(const ChunkedView& key) {
    const Schema& type = *key.schema;
    if ((type.format != "c" && type.format != "s" && type.format != "i") ||
        type.dictionary || extension(type))
        throw Error(MA_ENOTSUP, "categorical group keys require plain int8, int16 or int32 codes");
}

int64_t code_at(const Located& row, uint64_t width, uint32_t cardinality) {
    if (row.null()) return -1;
    const auto code = signed_value(row.values + row.row * width, width);
    if (code < 0 || static_cast<uint64_t>(code) >= cardinality)
        throw Error(MA_EINVAL, "categorical code outside declared domain");
    return code;
}
} // namespace

CodePairOutput finish_code_pairs(ma_context* context, const ChunkedView& key0, const ChunkedView& key1,
                                 Group* groups, uint64_t count, uint32_t card1) {
    BufferPtr first, second, sums;
    if (count) {
        std::sort(groups, groups + count, [](const Group& a, const Group& b) { return a.first < b.first; });
        const uint64_t w0 = key0.schema->layout.byte_width, w1 = key1.schema->layout.byte_width;
        // count <= MA_GROUP_CODES2_MAX_PAIRS, widths <= 8.
        const uint64_t n0 = count * w0, n1 = count * w1, ns = count * sizeof(int64_t);
        auto reservation = reserve(context, padded_capacity(n0, context) + padded_capacity(n1, context) +
                                             padded_capacity(ns, context));
        first = allocate_reserved(context, reservation, n0, Fill::unfilled);
        second = allocate_reserved(context, reservation, n1, Fill::unfilled);
        sums = allocate_reserved(context, reservation, ns, Fill::unfilled);
        auto* a = mutable_data(first.get());
        auto* b = mutable_data(second.get());
        auto* totals = reinterpret_cast<int64_t*>(mutable_data(sums.get()));
        for (uint64_t i = 0; i < count; ++i) {
            const auto slot = static_cast<uint32_t>(groups[i].key);
            store_code(a, w0, i, slot / card1);
            store_code(b, w1, i, slot % card1);
            totals[i] = static_cast<int64_t>(groups[i].sum);
        }
    }
    auto sum_schema = std::make_shared<Schema>();
    sum_schema->format = "l";
    sum_schema->layout = {LayoutKind::Fixed, sizeof(int64_t)};
    return {make_column(context, result_array(context, key0.schema, count, 0, nullptr, std::move(first))),
            make_column(context, result_array(context, key1.schema, count, 0, nullptr, std::move(second))),
            make_column(context, result_array(context, std::move(sum_schema), count, 0, nullptr, std::move(sums)))};
}

ColumnPtr finish_top2_positions(ma_context* context, BufferPtr positions, uint64_t count) {
    Schema type;
    type.format = "L";
    type.layout = {LayoutKind::Fixed, sizeof(uint64_t)};
    return make_column(context, result_array(context, result_schema(type, 0), count, 0, nullptr, std::move(positions)));
}

GroupOutput finish_group_max_minus_min_i32(ma_context* context, const ChunkedView& keys, BufferPtr codes,
                                          BufferPtr differences, BufferPtr validity, uint64_t count, uint64_t nulls) {
    auto key_schema = std::make_shared<Schema>(*keys.schema);
    key_schema->flags &= ~ARROW_FLAG_NULLABLE;
    Schema type;
    type.format = "l";
    type.layout = {LayoutKind::Fixed, sizeof(int64_t)};
    return {make_column(context, result_array(context, std::move(key_schema), count, 0, nullptr, std::move(codes))),
            make_column(context, result_array(context, result_schema(type, ARROW_FLAG_NULLABLE), count, nulls,
                                              std::move(validity), std::move(differences)))};
}

namespace {
GroupOutput cpu_group_max_minus_min(ma_context* context, const ChunkedView& keys, const ChunkedView& max_values,
                                    const ChunkedView& min_values, uint32_t cardinality) {
    const auto rows = rows_of(keys), rows_a = rows_of(max_values), rows_b = rows_of(min_values);
    if (!rows.length()) return finish_group_max_minus_min_i32(context, keys, nullptr, nullptr, nullptr, 0, 0);
    struct Extrema {
        int32_t maximum = INT32_MIN, minimum = INT32_MAX;
        bool seen = false, has_max = false, has_min = false;
    };
    Scratch<Extrema> slots(context, cardinality);
    Cursor key_cursor(context, rows), max_cursor(context, rows_a), min_cursor(context, rows_b);
    for (uint64_t row = 0; row < rows.length(); ++row) {
        const auto code = code_at(key_cursor.at(row), sizeof(int32_t), cardinality);
        if (code < 0) continue;
        auto& slot = slots[code];
        slot.seen = true;
        const auto a = max_cursor.at(row), b = min_cursor.at(row);
        if (!a.null()) {
            int32_t value;
            std::memcpy(&value, a.values + a.row * sizeof(value), sizeof(value));
            slot.maximum = std::max(slot.maximum, value);
            slot.has_max = true;
        }
        if (!b.null()) {
            int32_t value;
            std::memcpy(&value, b.values + b.row * sizeof(value), sizeof(value));
            slot.minimum = std::min(slot.minimum, value);
            slot.has_min = true;
        }
    }
    uint64_t count = 0, nulls = 0;
    for (uint32_t code = 0; code < cardinality; ++code) {
        const auto& slot = slots[code];
        if (slot.seen) {
            ++count;
            nulls += !slot.has_max || !slot.has_min;
        }
    }
    if (!count) return finish_group_max_minus_min_i32(context, keys, nullptr, nullptr, nullptr, 0, 0);
    const auto key_bytes = count * sizeof(int32_t), diff_bytes = count * sizeof(int64_t);
    const auto bitmap_bytes = nulls ? cpu::bitmap_bytes(count) : 0;
    auto reservation = reserve(context, padded_capacity(key_bytes, context) + padded_capacity(diff_bytes, context) +
                                        (bitmap_bytes ? padded_capacity(bitmap_bytes, context) : 0));
    auto codes = allocate_reserved(context, reservation, key_bytes, Fill::unfilled);
    auto differences = allocate_reserved(context, reservation, diff_bytes, Fill::unfilled);
    BufferPtr validity;
    if (bitmap_bytes) validity = allocate_reserved(context, reservation, bitmap_bytes, Fill::zero);
    auto* out_keys = reinterpret_cast<int32_t*>(mutable_data(codes.get()));
    auto* out_diffs = reinterpret_cast<int64_t*>(mutable_data(differences.get()));
    auto* bits = validity ? mutable_data(validity.get()) : nullptr;
    uint64_t out = 0;
    for (uint32_t code = 0; code < cardinality; ++code) {
        const auto& slot = slots[code];
        if (!slot.seen) continue;
        out_keys[out] = static_cast<int32_t>(code);
        const bool valid = slot.has_max && slot.has_min;
        out_diffs[out] = valid ? int64_t{slot.maximum} - slot.minimum : 0;
        if (bits && valid) cpu::set_bit(bits, out);
        ++out;
    }
    return finish_group_max_minus_min_i32(context, keys, std::move(codes), std::move(differences),
                                         std::move(validity), count, nulls);
}

ColumnPtr cpu_top2_positions(ma_context* context, const ChunkedView& keys, const ChunkedView& values,
                             uint32_t cardinality) {
    const auto key_rows = rows_of(keys), value_rows = rows_of(values);
    if (!key_rows.length()) return finish_top2_positions(context, nullptr, 0);
    struct Winners {
        double best, next;
        uint32_t first, second;  // One-based positions; zero means vacant.
    };
    Scratch<Winners> winners(context, cardinality);
    Cursor key_cursor(context, key_rows), value_cursor(context, value_rows);
    uint64_t count = 0;
    for (uint64_t row = 0; row < key_rows.length(); ++row) {
        const auto key = code_at(key_cursor.at(row), sizeof(int32_t), cardinality);
        if (key < 0) continue;
        const auto value = value_cursor.at(row);
        if (value.null()) continue;
        double amount;
        std::memcpy(&amount, value.values + value.row * sizeof(amount), sizeof(amount));
        if (std::isnan(amount)) continue;
        auto& group = winners[key];
        const auto position = static_cast<uint32_t>(row + 1);
        if (!group.first || amount > group.best) {
            count += !group.second;
            group = {amount, group.best, position, group.first};
        } else if (!group.second || amount > group.next) {
            count += !group.second;
            group.next = amount;
            group.second = position;
        }
    }
    if (!count) return finish_top2_positions(context, nullptr, 0);
    const auto bytes = count * sizeof(uint64_t); // count <= 2 * cardinality
    auto reservation = reserve(context, padded_capacity(bytes, context));
    auto output = allocate_reserved(context, reservation, bytes, Fill::unfilled);
    auto* position = reinterpret_cast<uint64_t*>(mutable_data(output.get()));
    for (uint32_t key = 0; key < cardinality; ++key) {
        const auto& group = winners[key];
        if (group.first) *position++ = group.first - 1;
        if (group.second) *position++ = group.second - 1;
    }
    return finish_top2_positions(context, std::move(output), count);
}

GroupOutput cpu_single_code(ma_context* context, const ChunkedView& keys, const ChunkedView& values,
                            uint32_t cardinality) {
    const auto key_rows = rows_of(keys), value_rows = rows_of(values);
    if (!key_rows.length()) return finish_groups(context, keys, values, nullptr, 0, false);
    Cursor key_cursor(context, key_rows), value_cursor(context, value_rows);
    Scratch<Group> table(context, cardinality);
    for (uint64_t row = 0; row < key_rows.length(); ++row) {
        const auto code = code_at(key_cursor.at(row), keys.schema->layout.byte_width, cardinality);
        if (code < 0) continue;
        Group& group = table[code];
        if (!group.first) group = {row + 1, code, 0};
        const auto value = value_cursor.at(row);
        if (!value.null()) group.sum += signed_value(value.values + 4 * value.row, 4);
    }
    uint32_t used = 0;
    for (uint32_t code = 0; code < cardinality; ++code)
        if (table[code].first) table[used++] = table[code];
    return finish_groups(context, keys, values, table.data(), used, false);
}

CodePairOutput cpu_code_pairs(ma_context* context, const ChunkedView& key0, const ChunkedView& key1,
                              const ChunkedView& values, uint32_t card0, uint32_t card1) {
    const auto rows0 = rows_of(key0), rows1 = rows_of(key1), rowsv = rows_of(values);
    if (!rows0.length()) return finish_code_pairs(context, key0, key1, nullptr, 0, card1);
    Cursor cursor0(context, rows0), cursor1(context, rows1), cursorv(context, rowsv);
    const uint64_t w0 = key0.schema->layout.byte_width, w1 = key1.schema->layout.byte_width;
    const uint32_t slots = card0 * card1;
    Scratch<Group> table(context, slots);
    for (uint64_t row = 0; row < rows0.length(); ++row) {
        const auto a = code_at(cursor0.at(row), w0, card0);
        const auto b = code_at(cursor1.at(row), w1, card1);
        if (a < 0 || b < 0) continue;
        const auto slot = a * card1 + b;
        Group& group = table[slot];
        if (!group.first) group = {row + 1, slot, 0};
        const auto value = cursorv.at(row);
        if (!value.null()) group.sum += signed_value(value.values + 4 * value.row, 4);
    }
    uint64_t used = 0;
    for (uint32_t slot = 0; slot < slots; ++slot)
        if (table[slot].first) table[used++] = table[slot];
    return finish_code_pairs(context, key0, key1, table.data(), used, card1);
}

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

extern "C" ma_status ma_chunked_group_max_minus_min_i32(ma_context* context, const ma_chunked_column* keys,
        const ma_chunked_column* max_values, const ma_chunked_column* min_values, uint32_t cardinality,
        ma_execution execution, ma_column** group_keys, ma_column** differences) {
    using namespace ma::detail;
    return api(context, [&] {
        if (!group_keys || !differences || group_keys == differences)
            throw Error(MA_EINVAL, "group max minus min requires two distinct output locations");
        const bool gpu = cpu::gpu_route(execution);
        const auto k = chunked_data(keys, context), a = chunked_data(max_values, context),
                   b = chunked_data(min_values, context);
        for (const auto* schema : {k.schema.get(), a.schema.get(), b.schema.get()})
            if (schema->format != "i" || schema->dictionary || extension(*schema))
                throw Error(MA_ENOTSUP, "group max minus min requires plain int32 keys and values");
        if (k.offsets->back() != a.offsets->back() || k.offsets->back() != b.offsets->back())
            throw Error(MA_EINVAL, "group max minus min key and value lengths differ");
        if (!cardinality || cardinality > MA_GROUP_MAX_MINUS_MIN_MAX_GROUPS)
            throw Error(MA_ENOTSUP, "group max minus min requires cardinality from 1 to 1048576");
        if (k.offsets->back() > UINT32_MAX)
            throw Error(MA_ENOTSUP, "group max minus min supports fewer than 2^32 rows");
        auto result = gpu ? gpu::group_max_minus_min_i32(context, k, a, b, cardinality)
                          : relational::cpu_group_max_minus_min(context, k, a, b, cardinality);
        *group_keys = result.first.release();
        *differences = result.second.release();
    });
}

extern "C" ma_status ma_chunked_group_top2_positions_f64(ma_context* context, const ma_chunked_column* keys,
        const ma_chunked_column* values, uint32_t cardinality, ma_execution execution, ma_column** positions) {
    using namespace ma::detail;
    return api(context, [&] {
        if (!positions) throw Error(MA_EINVAL, "group top two requires an output location");
        const bool gpu = cpu::gpu_route(execution);
        const auto k = chunked_data(keys, context), v = chunked_data(values, context);
        if (k.schema->format != "i" || k.schema->dictionary || extension(*k.schema) ||
            v.schema->format != "g" || v.schema->dictionary || extension(*v.schema))
            throw Error(MA_ENOTSUP, "group top two requires plain int32 keys and float64 values");
        if (k.offsets->back() != v.offsets->back())
            throw Error(MA_EINVAL, "group top two key and value lengths differ");
        if (!cardinality || cardinality > MA_GROUP_TOP2_MAX_GROUPS)
            throw Error(MA_ENOTSUP, "group top two requires cardinality from 1 to 1048576");
        if (k.offsets->back() > UINT32_MAX)
            throw Error(MA_ENOTSUP, "group top two supports fewer than 2^32 rows");
        auto result = gpu ? gpu::group_top2_positions_f64(context, k, v, cardinality)
                          : relational::cpu_top2_positions(context, k, v, cardinality);
        *positions = result.release();
    });
}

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

extern "C" ma_status ma_chunked_group_sum_codes2_i32(ma_context* context, const ma_chunked_column* key0,
        const ma_chunked_column* key1, const ma_chunked_column* values, uint32_t card0, uint32_t card1,
        ma_execution execution, ma_column** group_key0, ma_column** group_key1, ma_column** sums) {
    using namespace ma::detail;
    return api(context, [&] {
        if (!group_key0 || !group_key1 || !sums || group_key0 == group_key1 || group_key0 == sums || group_key1 == sums)
            throw Error(MA_EINVAL, "categorical group sum requires three distinct output locations");
        const bool gpu = cpu::gpu_route(execution);
        const auto a = chunked_data(key0, context), b = chunked_data(key1, context), v = chunked_data(values, context);
        relational::require_code_type(a);
        relational::require_code_type(b);
        if (v.schema->format != "i" || v.schema->dictionary || extension(*v.schema))
            throw Error(MA_ENOTSUP, "categorical group sum requires plain int32 values");
        if (a.offsets->back() != b.offsets->back() || a.offsets->back() != v.offsets->back())
            throw Error(MA_EINVAL, "categorical group key and value lengths differ");
        if (!card0 || !card1 || uint64_t(card0) * card1 > MA_GROUP_CODES2_MAX_PAIRS)
            throw Error(MA_ENOTSUP, "categorical group domain requires 1 to 65536 pairs");
        if (a.offsets->back() > UINT32_MAX)
            throw Error(MA_ENOTSUP, "categorical group sum supports fewer than 2^32 rows");
        auto result = gpu ? gpu::group_sum_codes2_i32(context, a, b, v, card0, card1)
                          : relational::cpu_code_pairs(context, a, b, v, card0, card1);
        *group_key0 = result.first.release();
        *group_key1 = result.second.release();
        *sums = result.sums.release();
    });
}

extern "C" ma_status ma_chunked_group_sum_codes_i32(ma_context* context, const ma_chunked_column* keys,
        const ma_chunked_column* values, uint32_t cardinality, ma_execution execution,
        ma_column** group_keys, ma_column** sums) {
    using namespace ma::detail;
    return api(context, [&] {
        if (!group_keys || !sums || group_keys == sums)
            throw Error(MA_EINVAL, "single-code group sum requires two distinct output locations");
        const bool gpu = cpu::gpu_route(execution);
        const auto k = chunked_data(keys, context), v = chunked_data(values, context);
        relational::require_code_type(k);
        if (v.schema->format != "i" || v.schema->dictionary || extension(*v.schema))
            throw Error(MA_ENOTSUP, "single-code group sum requires plain int32 values");
        if (k.offsets->back() != v.offsets->back())
            throw Error(MA_EINVAL, "single-code group sum key and value lengths differ");
        if (!cardinality || cardinality > MA_GROUP_CODE_MAX_GROUPS || k.offsets->back() > UINT32_MAX)
            throw Error(MA_ENOTSUP, "single-code group sum supports 1 to 256 categories and fewer than 2^32 rows");
        auto result = gpu ? gpu::group_sum_codes_i32(context, k, v, cardinality)
                          : relational::cpu_single_code(context, k, v, cardinality);
        *group_keys = result.first.release();
        *sums = result.second.release();
    });
}
