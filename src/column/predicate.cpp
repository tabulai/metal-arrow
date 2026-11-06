#include "selection_internal.hpp"
#include "ma/detail/options.hpp"
#include "ma/detail/predicate_bins.hpp"

#include <functional>
#include <numeric>
#include <type_traits>

namespace {
using namespace ma::detail;
using namespace ma::detail::selection;

// Select the comparison once per call, outside the inner CPU loops.
template<class F> void with_comparator(uint32_t op, F&& run) {
    switch (op) {
    case MA_COMPARE_EQ: return run(std::equal_to<>{});
    case MA_COMPARE_NE: return run(std::not_equal_to<>{});
    case MA_COMPARE_LT: return run(std::less<>{});
    case MA_COMPARE_LE: return run(std::less_equal<>{});
    case MA_COMPARE_GT: return run(std::greater<>{});
    default: return run(std::greater_equal<>{}); // checked below
    }
}

const ma_predicate_options& checked_comparison(const ma_predicate_options* options) {
    const auto& opts = checked_options(options, MA_ARROW_ABI_VERSION);
    if (opts.op > MA_COMPARE_GE) throw Error(MA_ENOTSUP, "unknown integer comparison operator");
    return opts;
}

template<class F> void with_integer_key(const ChunkedView& key, F&& run) {
    if (!integer_storage(*key.schema) || extension(*key.schema))
        throw Error(MA_ENOTSUP, "predicate requires a plain integer column");
    visit_integer_type(key.schema->layout.byte_width, key.schema->format[0] >= 'a', run);
}

template<class T> T checked_scalar(uint64_t bits) {
    const auto scalar = static_cast<T>(bits);
    if (static_cast<uint64_t>(scalar) != bits)
        throw Error(MA_EINVAL, "predicate scalar is outside the column type's range");
    return scalar;
}

template<class F> void with_predicate(const ChunkedView& key, const ma_predicate_options* options, F&& run) {
    const auto& opts = checked_comparison(options);
    with_integer_key(key, [&](auto zero) { run(opts, checked_scalar<decltype(zero)>(opts.scalar_bits)); });
}

template<class T> T value_at(const uint8_t* values, uint64_t row) {
    T value;
    std::memcpy(&value, values + row * sizeof(T), sizeof(T));
    return value;
}

// The CPU reference builds one budgeted bitmap for all payload columns. Append
// across chunk boundaries, including those in the middle of a bitmap byte.
template<class T, class Compare> OneChunk cpu_predicate_mask(ma_context* context, const ChunkedView& key,
                                                             T scalar, Compare compare) {
    const auto length = chunks_of(key).rows();
    const auto bytes = cpu::bitmap_bytes(length);
    BufferPtr values;
    if (bytes) {
        auto charge = reserve(context, padded_capacity(bytes, context));
        values = allocate_reserved(context, charge, bytes, Fill::unfilled);
        cpu::BitWriter writer(mutable_data(values.get()));
        for (const auto& chunk : *key.chunks) {
            const auto rows = rows_of(context, *chunk);
            const auto size = static_cast<uint64_t>(chunk->length);
            for (uint64_t first = 0; first < size; first += 64) {
                const auto count = static_cast<unsigned>(std::min<uint64_t>(64, size - first));
                uint64_t chosen = 0;
                for (unsigned lane = 0; lane < count; ++lane) {
                    chosen |= uint64_t(compare(value_at<T>(rows.values, first + lane), scalar)) << lane;
                }
                if (rows.validity) chosen &= cpu::load_bits(rows.validity, first, count);
                writer.append(chosen, count);
            }
        }
        writer.finish();
    }
    auto schema = std::make_shared<Schema>();
    schema->format = "b";
    schema->layout.kind = LayoutKind::Boolean;
    return OneChunk(result_array(context, std::move(schema), length, 0, nullptr, std::move(values)));
}

template<class T, class Compare> uint64_t cpu_predicate_count(ma_context* context, const ChunkedView& key,
                                                              T scalar, Compare compare) {
    uint64_t count = 0;
    for (const auto& chunk : *key.chunks) {
        if (chunk->null_count == chunk->length) continue; // includes empty chunks
        const auto rows = rows_of(context, *chunk);
        const auto length = static_cast<uint64_t>(chunk->length);
        if (rows.validity) {
            for (uint64_t row = 0; row < length; ++row)
                count += static_cast<unsigned>(cpu::bit(rows.validity, row)) & compare(value_at<T>(rows.values, row), scalar);
        } else {
            for (uint64_t row = 0; row < length; ++row)
                count += compare(value_at<T>(rows.values, row), scalar);
        }
    }
    return count;
}

template<class T> void cpu_batch_count(ma_context* context, const ChunkedView& key,
                                       const std::vector<gpu::IntegerPredicate>& predicates, uint64_t* out) {
    if (predicates.empty() || !chunks_of(key).rows()) return;
    const PredicateBins plan(predicates, std::is_signed_v<T>);
    const size_t slots = 2 * plan.thresholds.size() + 2;
    auto charge = reserve(context, slots * sizeof(uint64_t));
    std::vector<uint64_t> prefix(slots);
    for (const auto& chunk : *key.chunks) {
        if (chunk->null_count == chunk->length) continue;
        const auto rows = rows_of(context, *chunk);
        for (uint64_t row = 0; row < static_cast<uint64_t>(chunk->length); ++row) {
            if (rows.validity && !cpu::bit(rows.validity, row)) continue;
            const uint64_t value = static_cast<uint64_t>(value_at<T>(rows.values, row)) ^ plan.flip;
            const auto cut = std::lower_bound(plan.thresholds.begin(), plan.thresholds.end(), value);
            const size_t slot = 2 * static_cast<size_t>(cut - plan.thresholds.begin());
            const bool equal = cut != plan.thresholds.end() && *cut == value;
            ++prefix[1 + slot + equal]; // slot zero is the empty prefix
        }
    }
    std::partial_sum(prefix.begin(), prefix.end(), prefix.begin());
    plan.write_counts(predicates, prefix, out);
}
} // namespace

extern "C" ma_status ma_table_filter_where(ma_context* context, const ma_table* table, int64_t column,
                                const ma_predicate_options* options, ma_execution execution, ma_table** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "filter_where output pointer is null");
        const bool on_gpu = cpu::gpu_route(execution);
        const auto source = table_data(table, context);
        if (column < 0 || static_cast<uint64_t>(column) >= source.columns.size())
            throw Error(MA_EINVAL, "predicate column index is out of range");
        const auto& key = source.columns[static_cast<size_t>(column)];
        with_predicate(key, options, [&](const auto& opts, auto scalar) {
            if (on_gpu) {
                const gpu::IntegerPredicate predicate{opts.op, opts.scalar_bits};
                *out = filter_table(context, source, key, MA_NULL_SELECTION_DROP, true, &predicate).release();
            } else {
                with_comparator(opts.op, [&](auto compare) {
                    const auto mask = cpu_predicate_mask(context, key, scalar, compare);
                    *out = filter_table(context, source, mask.view(), MA_NULL_SELECTION_DROP, false).release();
                });
            }
        });
    });
}

extern "C" ma_status ma_chunked_count_where(ma_context* context, const ma_chunked_column* column,
                                const ma_predicate_options* options, ma_execution execution, uint64_t* out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "count_where output pointer is null");
        const bool on_gpu = cpu::gpu_route(execution);
        const auto key = chunked_data(column, context);
        with_predicate(key, options, [&](const auto& opts, auto scalar) {
            if (on_gpu)
                *out = gpu::count_where(context, key, {opts.op, opts.scalar_bits});
            else
                with_comparator(opts.op, [&](auto compare) { *out = cpu_predicate_count(context, key, scalar, compare); });
        });
    });
}

extern "C" ma_status ma_chunked_count_where_many(ma_context* context, const ma_chunked_column* column,
                                const ma_predicate_options* const* options, int64_t count,
                                ma_execution execution, uint64_t* out) {
    return api(context, [&] {
        if (count < 0) throw Error(MA_EINVAL, "negative predicate count");
        if (count > MA_COUNT_WHERE_MAX_PREDICATES) throw Error(MA_ENOTSUP, "too many predicates in count batch");
        if (count && (!options || !out)) throw Error(MA_EINVAL, "missing count batch predicates or output");
        const bool on_gpu = cpu::gpu_route(execution);
        const auto key = chunked_data(column, context);
        with_integer_key(key, [&](auto zero) {
            using T = decltype(zero);
            std::vector<gpu::IntegerPredicate> predicates;
            predicates.reserve(static_cast<size_t>(count));
            for (int64_t i = 0; i < count; ++i) {
                const auto& opts = checked_comparison(options[i]);
                predicates.push_back({opts.op, static_cast<uint64_t>(checked_scalar<T>(opts.scalar_bits))});
            }
            // Publish only after option validation, all allocations and GPU completion.
            std::vector<uint64_t> results(predicates.size());
            if (on_gpu) gpu::count_where_many(context, key, predicates, results.data());
            else cpu_batch_count<T>(context, key, predicates, results.data());
            if (count) std::copy(results.begin(), results.end(), out);
        });
    });
}
