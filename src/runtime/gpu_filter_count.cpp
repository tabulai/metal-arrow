#include "gpu_internal.hpp"

#include <algorithm>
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
    auto result = scratch(context, sizeof(uint32_t), Fill::zero);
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
} // namespace ma::detail::gpu
