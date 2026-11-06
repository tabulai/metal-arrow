#include "gpu_internal.hpp"
#include "ma/detail/predicate_bins.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

namespace ma::detail::gpu {
namespace {
struct CountInput {
    Table table;
    MAFilterCountParams work;
    std::vector<MTL::Buffer*> resources;
};

CountInput count_input(ma_context* context, const ChunkedView& input, bool integers, uint32_t unit_rows = 32) {
    // Index the chunk table by local work units. Each unit belongs to one
    // physical bitmap, including when a chunk ends in the middle of a byte.
    uint64_t words = 0;
    std::vector<int64_t> first_word;
    first_word.reserve(input.chunks->size());
    for (const auto& chunk : *input.chunks) {
        first_word.push_back(static_cast<int64_t>(words));
        words += groups(static_cast<uint64_t>(chunk->length), unit_rows);
    }
    CountInput source;
    source.table = make_table(context, arrays_of(*input.chunks), first_word.data(),
                              integers ? alignment(*input.schema) : 1, source.resources);
    // Bound contention on the single output atomic. The exact total fits a
    // uint32 because require_gpu capped the number of logical input rows.
    const uint64_t words_per_group = integers ? MA_GPU_SIMD_GROUPS : MA_GPU_THREADS;
    const auto num_groups = static_cast<uint32_t>(std::min(groups(words, words_per_group), histogram_groups));
    source.work = {words, source.table.count, num_groups};
    return source;
}

uint64_t count_matches(ma_context* context, const ChunkedView& input, const IntegerPredicate* predicate) {
    const auto rows = static_cast<uint64_t>(input.offsets->back());
    require_gpu(context, rows);
    if (!rows) {
        record_gpu(context, 1, 0, 0, 0);
        return 0;
    }
    const auto source = count_input(context, input, predicate != nullptr);
    auto result = allocate(context, sizeof(uint32_t), Fill::zero);
    Batch batch(context);
    batch.use(source.resources);
    const std::initializer_list<Binding> buffers{bind_new(source.table.entries, context), bind_new(result, context)};
    if (predicate) {
        const MAPredicateCountParams comparison{source.work, predicate->scalar, predicate->op, 0};
        const std::string name = "ma_count_where_" + input.schema->format;
        batch.dispatch(name.c_str(), comparison, buffers, source.work.groups);
    } else {
        batch.dispatch("ma_filter_count", source.work, buffers, source.work.groups);
    }
    batch.commit_and_wait();
    const uint64_t count = word(result, context);
    record_gpu(context, 1, 0, 0, 0);
    return count;
}
} // namespace

uint64_t filter_count(ma_context* context, const ChunkedView& mask) {
    return count_matches(context, mask, nullptr);
}
uint64_t count_where(ma_context* context, const ChunkedView& key, const IntegerPredicate& predicate) {
    return count_matches(context, key, &predicate);
}

void count_where_many(ma_context* context, const ChunkedView& key, const std::vector<IntegerPredicate>& predicates,
                      uint64_t* out) {
    static_assert(MA_COUNT_WHERE_MAX_PREDICATES == MA_PREDICATE_MAX_THRESHOLDS);
    if (predicates.size() == 1) {
        *out = count_where(context, key, predicates.front());
        return;
    }
    const auto rows = static_cast<uint64_t>(key.offsets->back());
    require_gpu(context, rows);
    if (!rows || predicates.empty()) {
        std::fill_n(out, predicates.size(), uint64_t{0});
        record_gpu(context, 1, 0, 0, 0);
        return;
    }
    const bool small = predicates.size() <= MA_INLINE_PREDICATES;
    const auto source = count_input(context, key, true, small ? MA_COUNT_SIMD_ROWS : 32u);
    Batch batch(context);
    batch.use(source.resources);
    if (small) {
        MAInlinePredicateParams params{};
        params.work = source.work;
        params.count = static_cast<uint32_t>(predicates.size());
        // Canonicalize six operators to equality or an inclusive upper bound.
        // The prepared column has an exact null count for every physical chunk.
        uint64_t valid = rows;
        for (const auto& chunk : *key.chunks) valid -= static_cast<uint64_t>(chunk->null_count);
        const auto bits = key.schema->layout.byte_width * 8;
        const uint64_t minimum = key.schema->format[0] >= 'a' ? UINT64_MAX << (bits - 1) : 0;
        uint32_t complement = 0;
        for (size_t i = 0; i < predicates.size(); ++i) {
            const auto [op, scalar] = predicates[i];
            const bool strict = op == MA_COMPARE_LT || op == MA_COMPARE_GE;
            params.scalars[i] = scalar - uint64_t(strict);
            if (op == MA_COMPARE_EQ || op == MA_COMPARE_NE) params.equality |= 1u << i;
            bool invert = op == MA_COMPARE_NE || op == MA_COMPARE_GT || op == MA_COMPARE_GE;
            // At the type minimum, subtracting one wraps to its maximum. The
            // inclusive comparison then matches every valid row, so reverse it.
            if (strict && scalar == minimum) invert = !invert;
            if (invert) complement |= 1u << i;
        }
        auto result = allocate(context, predicates.size() * sizeof(uint32_t), Fill::zero);
        const std::string name = "ma_count_many_small_" + key.schema->format;
        batch.dispatch(name.c_str(), params, {bind_new(source.table.entries, context), bind_new(result, context)},
                       source.work.groups);
        batch.commit_and_wait();
        const auto* counts = read(result.get(), context).data;
        for (size_t i = 0; i < predicates.size(); ++i) {
            uint32_t count;
            std::memcpy(&count, counts + i * sizeof(count), sizeof(count));
            out[i] = (complement & (1u << i)) ? valid - count : count;
        }
    } else {
        const PredicateBins bins(predicates, key.schema->format[0] >= 'a');
        const auto distinct = static_cast<uint32_t>(bins.thresholds.size());
        const MAPredicateBinsParams params{source.work, bins.flip, distinct, std::bit_floor(distinct)};
        const auto bytes = distinct * sizeof(uint64_t);
        auto thresholds = allocate(context, bytes, Fill::unfilled);
        std::memcpy(mutable_data(thresholds.get()), bins.thresholds.data(), bytes);
        const auto bin_count = 2 * distinct + 1;
        auto result = allocate(context, bin_count * sizeof(uint32_t), Fill::zero);
        const std::string name = "ma_count_many_bins_" + key.schema->format;
        batch.dispatch(name.c_str(), params, {bind_new(source.table.entries, context), bind_new(thresholds, context),
                                              bind_new(result, context)}, source.work.groups);
        batch.commit_and_wait();
        const auto* counts = read(result.get(), context).data;
        std::vector<uint64_t> prefix(bin_count + 1);
        for (uint32_t bin = 0; bin < bin_count; ++bin) {
            uint32_t count;
            std::memcpy(&count, counts + bin * sizeof(count), sizeof(count));
            prefix[bin + 1] = prefix[bin] + count;
        }
        bins.write_counts(predicates, prefix, out);
    }
    record_gpu(context, 1, 0, 0, 0);
}
} // namespace ma::detail::gpu
