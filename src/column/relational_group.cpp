#include "ma/detail/relational_group.hpp"
#include "ma/detail/keys.hpp"
#include "ma/detail/options.hpp"

#include <bit>
#include <type_traits>
#include <unistd.h>

namespace ma::detail::relational {
namespace {
template<class State>
GroupOutput finish_key_sums(ma_context* context, const ChunkedView& keys, const ChunkedView& values,
                            State* groups, uint64_t count, uint64_t null_first, bool checked) {
    for (uint64_t i = 0; checked && i < count; ++i) {
        if (groups[i].sum < INT64_MIN || groups[i].sum > INT64_MAX)
            throw Error(MA_EOVERFLOW, "int64 grouped sum overflow");
    }
    BufferPtr key_buffer, sum_buffer, validity;
    if (count) {
        std::sort(groups, groups + count, [](const State& a, const State& b) { return a.first < b.first; });
        const auto bytes = cpu::multiply(count, sizeof(int64_t), "group output size overflow");
        auto capacity = cpu::multiply(padded_capacity(bytes, context), 2, "group output capacity overflow");
        const auto mask_bytes = null_first ? cpu::bitmap_bytes(count) : 0;
        if (mask_bytes) capacity = cpu::add(capacity, padded_capacity(mask_bytes, context), "group output capacity overflow");
        auto reservation = reserve(context, capacity);
        key_buffer = allocate_reserved(context, reservation, bytes, Fill::unfilled);
        sum_buffer = allocate_reserved(context, reservation, bytes, Fill::unfilled);
        if (mask_bytes) validity = allocate_reserved(context, reservation, mask_bytes, Fill::zero);
        auto* bits = validity ? mutable_data(validity.get()) : nullptr;
        auto* out_keys = reinterpret_cast<int64_t*>(mutable_data(key_buffer.get()));
        auto* out_sums = reinterpret_cast<uint64_t*>(mutable_data(sum_buffer.get()));
        for (uint64_t i = 0; i < count; ++i) {
            out_keys[i] = groups[i].key;
            out_sums[i] = static_cast<uint64_t>(groups[i].sum);
            if (bits && groups[i].first != null_first) cpu::set_bit(bits, i);
        }
    }
    auto key_schema = keys.schema;
    if (null_first && !(key_schema->flags & ARROW_FLAG_NULLABLE)) {
        auto nullable = std::make_shared<Schema>(*key_schema);
        nullable->flags |= ARROW_FLAG_NULLABLE;
        key_schema = std::move(nullable);
    }
    auto key_array = result_array(context, key_schema, count, null_first != 0, std::move(validity), std::move(key_buffer));
    return {make_column(context, std::move(key_array)),
            make_column(context, result_array(context, values.schema, count, 0, nullptr, std::move(sum_buffer)))};
}
} // namespace

GroupOutput finish_groups(ma_context* context, const ChunkedView& keys, const ChunkedView& values,
                          Group* groups, uint64_t count, bool checked) {
    return finish_key_sums(context, keys, values, groups, count, 0, checked);
}

GroupStatsOutput finish_group_stats(ma_context* context, const ChunkedView& keys, const ChunkedView& values,
                                   GroupStats* groups, uint64_t count, uint64_t null_first, bool checked) {
    for (uint64_t i = 0; i < count; ++i)
        if (groups[i].rows > UINT32_MAX) throw Error(MA_EOVERFLOW, "uint32 group row count overflow");

    // This also sorts the shared state into the order required by every output.
    auto [group_keys, sums] = finish_key_sums(context, keys, values, groups, count, null_first, checked);
    BufferPtr row_buffer, valid_buffer;
    if (count) {
        const auto bytes = cpu::multiply(count, sizeof(uint32_t), "group count output size overflow");
        auto reservation = reserve(context, cpu::multiply(padded_capacity(bytes, context), 2, "group count capacity overflow"));
        row_buffer = allocate_reserved(context, reservation, bytes, Fill::unfilled);
        valid_buffer = allocate_reserved(context, reservation, bytes, Fill::unfilled);
        auto* rows = reinterpret_cast<uint32_t*>(mutable_data(row_buffer.get()));
        auto* valid = reinterpret_cast<uint32_t*>(mutable_data(valid_buffer.get()));
        for (uint64_t i = 0; i < count; ++i) {
            rows[i] = static_cast<uint32_t>(groups[i].rows);
            valid[i] = static_cast<uint32_t>(groups[i].valid);
        }
    }
    Schema count_type;
    count_type.format = "I";
    count_type.layout = {LayoutKind::Fixed, sizeof(uint32_t)};
    auto schema = result_schema(count_type, 0);
    return {std::move(group_keys),
            make_column(context, result_array(context, schema, count, 0, nullptr, std::move(row_buffer))),
            make_column(context, result_array(context, schema, count, 0, nullptr, std::move(valid_buffer))),
            std::move(sums)};
}

namespace {
// The host reference uses its own integer hash and exact signed 128-bit sums.
// The table grows with observed groups and charges both sides of a resize.
template<class State>
uint64_t slot_for(const State* table, uint64_t capacity, int64_t key) {
    uint64_t hash = std::bit_cast<uint64_t>(key);
    hash = (hash ^ (hash >> 30)) * 0xbf58476d1ce4e5b9ULL;
    hash = (hash ^ (hash >> 27)) * 0x94d049bb133111ebULL;
    uint64_t slot = (hash ^ (hash >> 31)) & (capacity - 1);
    while (table[slot].first && table[slot].key != key) slot = (slot + 1) & (capacity - 1);
    return slot;
}

template<class State>
auto cpu_groups(ma_context* context, const ChunkedView& keys, const ChunkedView& values, bool checked) {
    constexpr bool with_counts = std::is_same_v<State, GroupStats>;
    const auto key_rows = rows_of(keys), value_rows = rows_of(values);
    Cursor key_cursor(context, key_rows), value_cursor(context, value_rows);
    uint64_t capacity = 0, used = 0;
    std::unique_ptr<Scratch<State>> table;
    State null_group{};
    for (uint64_t row = 0; row < key_rows.length(); ++row) {
        const auto key = key_cursor.at(row);
        State* group;
        if (key.null()) {
            if constexpr (!with_counts) continue;
            group = &null_group; // every int64 remains available as a real key
        } else {
            const auto id = signed_value(key.values + 8 * key.row, 8);
            uint64_t slot = capacity ? slot_for(table->data(), capacity, id) : 0;
            if (!capacity || (!(*table)[slot].first && used >= capacity - capacity / 4)) {
                const auto next = capacity ? cpu::multiply(capacity, 2, "group table size overflow") : 8;
                auto larger = std::make_unique<Scratch<State>>(context, next);
                for (uint64_t i = 0; i < capacity; ++i) {
                    const State& old = (*table)[i];
                    if (old.first) (*larger)[slot_for(larger->data(), next, old.key)] = old;
                }
                capacity = next;
                table = std::move(larger);
                slot = slot_for(table->data(), capacity, id);
            }
            group = &(*table)[slot];
            if (!group->first) {
                group->key = id;
                ++used;
            }
        }
        if (!group->first) group->first = row + 1;
        if constexpr (with_counts) ++group->rows;
        const auto value = value_cursor.at(row);
        if (!value.null()) {
            if constexpr (with_counts) ++group->valid;
            group->sum += signed_value(value.values + 8 * value.row, 8);
        }
    }
    uint64_t output = 0;
    for (uint64_t i = 0; i < capacity; ++i)
        if ((*table)[i].first) (*table)[output++] = (*table)[i];
    if constexpr (with_counts) {
        // Compact into the same allocation. The 75% load limit leaves room
        // for the null group. All-null input needs no hash table at all.
        if (null_group.first && table) (*table)[output] = null_group;
        return finish_group_stats(context, keys, values, table ? table->data() : &null_group,
                                  output + (null_group.first != 0), null_group.first, checked);
    } else {
        return finish_groups(context, keys, values, table ? table->data() : nullptr, output, checked);
    }
}

struct GroupInputs {
    bool gpu;
    ChunkedView keys, values;
    bool checked;
};

bool plain_i64(const ChunkedView& view) {
    const Schema& schema = *view.schema;
    return schema.format == "l" && !schema.dictionary && !extension(schema);
}

void require_star_i64(std::initializer_list<const ChunkedView*> inputs) {
    for (const auto* input : inputs)
        if (!plain_i64(*input)) throw Error(MA_ENOTSUP, "fused star requires plain int64 inputs");
}
void require_fact_length(const ChunkedView& keys, const ChunkedView& amount) {
    if (keys.offsets->back() != amount.offsets->back()) throw Error(MA_EINVAL, "fact key and amount lengths differ");
}
void require_dim_length(const ChunkedView& keys, const ChunkedView& region) {
    if (keys.offsets->back() != region.offsets->back()) throw Error(MA_EINVAL, "dimension key and region lengths differ");
}

void validate_stats_outputs(ma_column** keys, ma_column** rows, ma_column** valid, ma_column** sums) {
    ma_column** outputs[] = {keys, rows, valid, sums};
    for (auto out : outputs)
        if (!out || std::count(std::begin(outputs), std::end(outputs), out) != 1)
            throw Error(MA_EINVAL, "group stats requires four distinct output locations");
}

void publish_stats(GroupStatsOutput result, ma_column** keys, ma_column** rows, ma_column** valid, ma_column** sums) {
    *keys = result.keys.release();
    *rows = result.rows.release();
    *valid = result.valid.release();
    *sums = result.sums.release();
}

GroupInputs group_inputs(ma_context* context, const ma_chunked_column* keys, const ma_chunked_column* values,
                         const ma_group_sum_options* options, ma_execution execution) {
    const bool gpu = cpu::gpu_route(execution);
    auto key_view = chunked_data(keys, context), value_view = chunked_data(values, context);
    const auto& opts = checked_options(options, MA_ARROW_ABI_VERSION);
    if (opts.overflow_mode > MA_OVERFLOW_WRAP) throw Error(MA_ENOTSUP, "unsupported group sum overflow mode");
    if (!plain_i64(key_view) || !plain_i64(value_view))
        throw Error(MA_ENOTSUP, "group sum requires plain int64 keys and values");
    if (key_view.offsets->back() != value_view.offsets->back())
        throw Error(MA_EINVAL, "group key and value lengths differ");
    return {gpu, std::move(key_view), std::move(value_view), opts.overflow_mode == MA_OVERFLOW_CHECKED};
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
        const auto in = relational::group_inputs(context, keys, values, options, execution);
        auto result = in.gpu ? gpu::group_sum_i64(context, in.keys, in.values, in.checked)
                             : relational::cpu_groups<relational::Group>(context, in.keys, in.values, in.checked);
        *group_keys = result.first.release();
        *sums = result.second.release();
    });
}

extern "C" ma_status ma_chunked_group_stats_i64(ma_context* context, const ma_chunked_column* keys,
                                                 const ma_chunked_column* values, const ma_group_sum_options* options,
                                                 ma_execution execution, ma_column** group_keys, ma_column** row_counts,
                                                 ma_column** valid_counts, ma_column** sums) {
    using namespace ma::detail;
    return api(context, [&] {
        relational::validate_stats_outputs(group_keys, row_counts, valid_counts, sums);
        const auto in = relational::group_inputs(context, keys, values, options, execution);
        auto result = in.gpu ? gpu::group_stats_i64(context, in.keys, in.values, in.checked)
                             : relational::cpu_groups<relational::GroupStats>(context, in.keys, in.values, in.checked);
        relational::publish_stats(std::move(result), group_keys, row_counts, valid_counts, sums);
    });
}

extern "C" ma_status ma_chunked_fused_star_i64(ma_context* context, const ma_chunked_column* fact_keys,
                                               const ma_chunked_column* amount, const ma_chunked_column* dim_keys,
                                               const ma_chunked_column* region, int64_t threshold,
                                               ma_column** group_keys, ma_column** row_counts,
                                               ma_column** valid_counts, ma_column** sums) {
    using namespace ma::detail;
    return api(context, [&] {
        relational::validate_stats_outputs(group_keys, row_counts, valid_counts, sums);
        const auto facts = chunked_data(fact_keys, context), amounts = chunked_data(amount, context);
        const auto dims = chunked_data(dim_keys, context), regions = chunked_data(region, context);
        relational::require_star_i64({&facts, &amounts, &dims, &regions});
        relational::require_fact_length(facts, amounts);
        relational::require_dim_length(dims, regions);
        auto result = gpu::fused_star_i64(context, facts, amounts, dims, regions, threshold);
        relational::publish_stats(std::move(result), group_keys, row_counts, valid_counts, sums);
    });
}

struct ma_prepared_dimension {
    pid_t pid = getpid();
    ma_context* context; // kept alive by the retained columns
    ma::detail::ChunkedPtr keys, region;
    // Destroy GPU state before the column handles backing its resource references.
    std::shared_ptr<const ma::detail::gpu::StarDimension> index;

    ma_prepared_dimension(ma_context* ctx, const ma_chunked_column* dim_keys, const ma_chunked_column* regions,
                          std::shared_ptr<const ma::detail::gpu::StarDimension> prepared)
        : context(ctx), keys(const_cast<ma_chunked_column*>(dim_keys)), region(const_cast<ma_chunked_column*>(regions)),
          index(std::move(prepared)) {
        ma_chunked_retain(keys.get());
        ma_chunked_retain(region.get());
    }
};

extern "C" ma_status ma_prepare_dimension_i64(ma_context* context, const ma_chunked_column* dim_keys,
                                              const ma_chunked_column* region, ma_prepared_dimension** out) {
    using namespace ma::detail;
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "missing prepared dimension output");
        const auto dims = chunked_data(dim_keys, context), regions = chunked_data(region, context);
        relational::require_star_i64({&dims, &regions});
        relational::require_dim_length(dims, regions);
        auto index = gpu::prepare_star_dimension(context, dims, regions);
        *out = new ma_prepared_dimension(context, dim_keys, region, std::move(index));
    });
}

extern "C" void ma_prepared_dimension_release(ma_prepared_dimension* dimension) {
    if (dimension && dimension->pid == getpid()) delete dimension;
}

extern "C" ma_status ma_chunked_fused_star_prepared_i64(ma_context* context, const ma_chunked_column* fact_keys,
                                                        const ma_chunked_column* amount,
                                                        const ma_prepared_dimension* dimension, int64_t threshold,
                                                        ma_column** group_keys, ma_column** row_counts,
                                                        ma_column** valid_counts, ma_column** sums) {
    using namespace ma::detail;
    return api(context, [&] {
        relational::validate_stats_outputs(group_keys, row_counts, valid_counts, sums);
        if (!dimension) throw Error(MA_EINVAL, "missing prepared dimension");
        if (dimension->pid != getpid()) throw Error(MA_ESTATE, "inherited prepared dimension is unusable after fork");
        if (dimension->context != context) throw Error(MA_EINVAL, "prepared dimension belongs to another context");
        const auto facts = chunked_data(fact_keys, context), amounts = chunked_data(amount, context);
        relational::require_star_i64({&facts, &amounts});
        relational::require_fact_length(facts, amounts);
        const auto regions = chunked_data(dimension->region.get(), context);
        auto result = gpu::fused_star_prepared_i64(context, facts, amounts, regions, *dimension->index, threshold);
        relational::publish_stats(std::move(result), group_keys, row_counts, valid_counts, sums);
    });
}
