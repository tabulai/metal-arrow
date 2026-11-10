#include "ma/detail/gpu.hpp"
#include "ma/detail/keys.hpp"
#include "ma/detail/policy.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <string_view>

// Stable sort_indices over columns, chunks and tables, plus permutation
// inversion. Each key stably reorders a shared permutation, least significant
// key first. Fixed-width keys become byte-normalized records for the radix
// sort; variable-width keys use a stable merge sort over byte views.
namespace {
using namespace ma::detail;
using cpu::add;
using cpu::multiply;

void check_execution(ma_execution execution) {
    if (execution != MA_EXECUTION_CPU && execution != MA_EXECUTION_GPU && execution != MA_EXECUTION_AUTO)
        throw Error(MA_EINVAL, "invalid execution mode");
}

void check_options(uint32_t order, uint32_t placement) {
    if (order != MA_SORT_ASCENDING && order != MA_SORT_DESCENDING) throw Error(MA_EINVAL, "invalid sort order");
    if (placement != MA_NULLS_AT_END && placement != MA_NULLS_AT_START)
        throw Error(MA_EINVAL, "invalid null placement");
}

ColumnPtr finish_sort_output(ma_context* context, uint64_t count, BufferPtr output) {
    Schema type;
    type.format = "L";
    type.layout = {LayoutKind::Fixed, 8};
    return make_column(context, result_array(context, result_schema(type, 0), count, 0, nullptr, std::move(output)));
}

ColumnPtr sort_indices(ma_context* context, std::vector<Key>& keys, uint64_t count, uint32_t placement,
                       ma_execution execution, const policy::Workload& workload) {
    const bool has_bytes = std::any_of(keys.begin(), keys.end(), [](const Key& k) { return k.spec.kind == Kind::Bytes; });
    if (policy::resolve_execution(context, execution, workload) && !(execution == MA_EXECUTION_AUTO && has_bytes)) {
        try {
            return finish_sort_output(context, count, gpu::sort_indices(context, keys, count, placement));
        } catch (const Error& err) {
            if (!policy::should_fallback_to_cpu(execution, err)) throw;
        }
    }
    const auto classes = classes_for(placement);
    // Rank dictionaries first: everything that can be rejected is checked by now.
    std::vector<std::unique_ptr<DictionaryRanks>> ranks;
    for (auto& key : keys) {
        key.ranks = nullptr;
        if (key.spec.kind == Kind::Dictionary) {
            ranks.push_back(rank_dictionaries(context, key.rows, *key.schema));
            key.ranks = ranks.back().get();
        }
    }
    BufferPtr output;
    const uint64_t bytes = multiply(count, sizeof(uint64_t), "sort indices size overflow");
    if (bytes) {
        auto reservation = reserve(context, padded_capacity(bytes, context));
        output = allocate_reserved(context, reservation, bytes, Fill::unfilled);
    }
    // Owned storage is 64-byte aligned and holds no other objects.
    auto* permutation = output ? reinterpret_cast<uint64_t*>(mutable_data(output.get())) : nullptr;
    if (permutation) {
        parallel::parallel_for(count, 32768, [&](unsigned, uint64_t begin, uint64_t end) {
            std::iota(permutation + begin, permutation + end, begin);
        });
    }
    UninitializedScratch<uint64_t> scratch(context, count);
    for (auto key = keys.rbegin(); key != keys.rend(); ++key)
        sort_by(context, *key, classes, permutation, scratch.data(), count, nullptr);
    return finish_sort_output(context, count, std::move(output));
}

ColumnPtr invert(ma_context* context, const Rows& rows, const Schema& schema, ma_execution execution,
                 const policy::Workload& workload) {
    const std::string_view format = schema.format;
    if (schema.layout.kind != LayoutKind::Fixed || schema.dictionary || format.size() != 1 ||
        std::string_view("cCsSiIlL").find(format[0]) == std::string_view::npos)
        throw Error(MA_EINVAL, "permutation inversion requires a non-dictionary integer column");
    const uint64_t width = schema.layout.byte_width, count = rows.length();
    const bool is_signed = format[0] >= 'a';
    const uint64_t largest = is_signed
        ? (uint64_t{1} << (width * 8 - 1)) - 1
        : (width == 8 ? std::numeric_limits<uint64_t>::max() : (uint64_t{1} << (width * 8)) - 1);
    if (count && count - 1 > largest) throw Error(MA_EOVERFLOW, "index type is too narrow for the inverse permutation");
    if (policy::resolve_execution(context, execution, workload)) {
        try {
            auto inverted = gpu::invert_permutation(context, rows, schema);
            return make_column(context, result_array(context, result_schema(schema, ARROW_FLAG_NULLABLE), count,
                                                     inverted.nulls, std::move(inverted.validity),
                                                     std::move(inverted.values)));
        } catch (const Error& err) {
            if (!policy::should_fallback_to_cpu(execution, err)) throw;
        }
    }
    const ResolvedRows resolved(context, rows);
    auto position = [&](const Located& at) {
        const uint8_t* bytes = at.values + at.row * width;
        if (is_signed && signed_value(bytes, width) < 0) throw Error(MA_EINVAL, "permutation index is negative");
        const uint64_t value = unsigned_value(bytes, width);
        if (value >= count) throw Error(MA_EINVAL, "permutation index is outside the logical rows");
        return value;
    };
    Scratch<uint8_t> seen(context, cpu::bitmap_bytes(count));
    uint64_t written = 0;
    for (uint64_t row = 0; row < count; ++row) {
        const auto at = resolved.at(row);
        if (at.null()) continue;
        const auto target = position(at);
        if (cpu::bit(seen.data(), target)) throw Error(MA_EINVAL, "permutation repeats an index");
        cpu::set_bit(seen.data(), target);
        ++written;
    }
    const uint64_t nulls = count - written, bytes = multiply(count, width, "inversion output size overflow");
    const uint64_t validity_bytes = nulls ? cpu::bitmap_bytes(count) : 0;
    uint64_t capacity = bytes ? padded_capacity(bytes, context) : 0;
    if (validity_bytes) capacity = add(capacity, padded_capacity(validity_bytes, context), "inversion capacity overflow");
    auto reservation = reserve(context, capacity);
    BufferPtr values, validity;
    if (bytes) values = allocate_reserved(context, reservation, bytes, nulls ? Fill::zero : Fill::unfilled);
    if (validity_bytes) {
        validity = allocate_reserved(context, reservation, validity_bytes, Fill::unfilled);
        std::memcpy(mutable_data(validity.get()), seen.data(), static_cast<size_t>(validity_bytes));
    }
    uint8_t* out_values = values ? mutable_data(values.get()) : nullptr;
    for (uint64_t row = 0; row < count; ++row) {
        const auto at = resolved.at(row);
        if (!at.null()) std::memcpy(out_values + position(at) * width, &row, static_cast<size_t>(width));
    }
    return make_column(context, result_array(context, result_schema(schema, ARROW_FLAG_NULLABLE), count, nulls,
                                             std::move(validity), std::move(values)));
}

} // namespace

extern "C" {
ma_status ma_column_sort_indices(ma_context* context, const ma_column* column, uint32_t order,
                                 uint32_t null_placement, ma_execution execution, ma_column** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "sort output pointer is null");
        check_execution(execution);
        check_options(order, null_placement);
        const SingleRows source(column_data(column, context));
        std::vector<Key> keys{{source.rows(), spec_of(*source.data->schema), source.data->schema.get(),
                               order == MA_SORT_DESCENDING}};
        const auto count = static_cast<uint64_t>(source.data->length);
        policy::Workload workload{policy::OpKind::Sort, count, 0, 1};
        policy::inspect_array(*source.data, workload);
        *out = sort_indices(context, keys, count, null_placement, execution, workload).release();
    });
}
ma_status ma_chunked_sort_indices(ma_context* context, const ma_chunked_column* column, uint32_t order,
                                  uint32_t null_placement, ma_execution execution, ma_column** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "sort output pointer is null");
        check_execution(execution);
        check_options(order, null_placement);
        const auto source = chunked_data(column, context);
        std::vector<Key> keys{{rows_of(source), spec_of(*source.schema), source.schema.get(), order == MA_SORT_DESCENDING}};
        const uint64_t count = rows_of(source).length();
        policy::Workload workload{policy::OpKind::Sort, count, 0, 1};
        policy::inspect_chunked(source, workload);
        *out = sort_indices(context, keys, count, null_placement, execution, workload).release();
    });
}
ma_status ma_table_sort_indices(ma_context* context, const ma_table* table, const ma_sort_key* sort_keys,
                                int64_t num_keys, uint32_t null_placement, ma_execution execution, ma_column** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "sort output pointer is null");
        check_execution(execution);
        check_options(MA_SORT_ASCENDING, null_placement);
        if (num_keys <= 0 || !sort_keys) throw Error(MA_EINVAL, "table sort requires one or more keys");
        const auto source = table_data(table, context);
        if (static_cast<uint64_t>(num_keys) > schema_max_nodes) throw Error(MA_EINVAL, "too many table sort keys");
        const auto count = static_cast<uint64_t>(source.rows);
        policy::Workload workload{policy::OpKind::Sort, count, 0, static_cast<uint32_t>(num_keys)};
        std::vector<Key> keys;
        keys.reserve(static_cast<size_t>(num_keys));
        for (int64_t index = 0; index < num_keys; ++index) {
            const auto& sort_key = sort_keys[index];
            if (sort_key.column < 0 || static_cast<uint64_t>(sort_key.column) >= source.columns.size())
                throw Error(MA_EINVAL, "sort key column outside table");
            if (sort_key.reserved) throw Error(MA_EINVAL, "sort key reserved field must be zero");
            check_options(sort_key.order, null_placement);
            const auto& column = source.columns[static_cast<size_t>(sort_key.column)];
            keys.push_back({rows_of(column), spec_of(*column.schema), column.schema.get(),
                            sort_key.order == MA_SORT_DESCENDING});
            policy::inspect_chunked(column, workload);
        }
        *out = sort_indices(context, keys, count, null_placement, execution, workload).release();
    });
}
ma_status ma_column_invert_permutation(ma_context* context, const ma_column* indices, ma_execution execution,
                                       ma_column** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "inversion output pointer is null");
        check_execution(execution);
        const SingleRows source(column_data(indices, context));
        const auto count = static_cast<uint64_t>(source.data->length);
        policy::Workload workload{policy::OpKind::Select, count, 0, 1};
        policy::inspect_array(*source.data, workload);
        *out = invert(context, source.rows(), *source.data->schema, execution, workload).release();
    });
}
ma_status ma_chunked_invert_permutation(ma_context* context, const ma_chunked_column* indices,
                                        ma_execution execution, ma_column** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "inversion output pointer is null");
        check_execution(execution);
        const auto source = chunked_data(indices, context);
        const uint64_t count = rows_of(source).length();
        policy::Workload workload{policy::OpKind::Select, count, 0, 1};
        policy::inspect_chunked(source, workload);
        *out = invert(context, rows_of(source), *source.schema, execution, workload).release();
    });
}
} // extern "C"
