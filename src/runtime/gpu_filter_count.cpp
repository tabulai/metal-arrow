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

static_assert(conj_max_inputs == MA_CONJ_MAX_INPUTS && conj_max_terms == MA_CONJ_MAX_TERMS &&
              conj_scalar == MA_CONJ_SCALAR && conj_valid == MA_CONJ_VALID && conj_true == MA_CONJ_TRUE &&
              conj_false == MA_CONJ_FALSE && conj_i8 == MA_CONJ_I8 && conj_u8 == MA_CONJ_U8 &&
              conj_i16 == MA_CONJ_I16 && conj_u16 == MA_CONJ_U16 && conj_i32 == MA_CONJ_I32 &&
              conj_u32 == MA_CONJ_U32 && conj_i64 == MA_CONJ_I64 && conj_bool == MA_CONJ_BOOL &&
              conj_none == MA_CONJ_NONE && sizeof(MAConjunctionTerm) == 24 && sizeof(MAConjunctionParams) == 240,
              "conjunction constants and layouts must match MSL");

BufferPtr conjunction_mask(ma_context* context, const std::vector<ChunkedView>& inputs,
                           const std::vector<uint32_t>& kinds, const std::vector<ConjunctionTerm>& terms,
                           uint64_t rows) {
    require_gpu(context, rows);
    if (inputs.empty() || inputs.size() > MA_CONJ_MAX_INPUTS || kinds.size() != inputs.size() || terms.empty() ||
        terms.size() > MA_CONJ_MAX_TERMS)
        throw Error(MA_EINVAL, "invalid conjunction plan");
    const uint64_t words = groups(rows, MA_GPU_SIMD_WIDTH);
    auto mask = allocate(context, std::max<uint64_t>(words, 1) * sizeof(uint32_t), Fill::unfilled);
    if (!rows) {
        record_gpu(context, 1, 0, 0, 0);
        return mask;
    }
    MAConjunctionParams params{};
    params.rows = rows;
    params.num_inputs = static_cast<uint32_t>(inputs.size());
    params.num_terms = static_cast<uint32_t>(terms.size());
    std::vector<MTL::Buffer*> resources;
    std::vector<MAChunk> entries;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto& input = inputs[i];
        if (static_cast<uint64_t>(input.offsets->back()) != rows)
            throw Error(MA_EINVAL, "conjunction input length differs from the table");
        // Validity-only inputs may have any layout; never read their values.
        const uint64_t align = kinds[i] == MA_CONJ_NONE || kinds[i] == MA_CONJ_BOOL ? 1 : alignment(*input.schema);
        const auto table = make_table(context, arrays_of(*input.chunks), input.offsets->data(), align, resources);
        if (table.count != 1) throw Error(MA_ENOTSUP, "conjunction inputs need one nonempty chunk");
        MAChunk entry{};
        std::memcpy(&entry, read(table.entries.get(), context).data, sizeof(entry));
        entries.push_back(entry);
        params.kinds[i] = kinds[i];
    }
    for (size_t t = 0; t < terms.size(); ++t) {
        const auto& term = terms[t];
        if (term.lhs >= inputs.size() || (term.rhs != MA_CONJ_SCALAR && term.rhs >= inputs.size()))
            throw Error(MA_EINVAL, "conjunction term refers to a missing input");
        params.terms[t] = {term.scalar, term.op, term.lhs, term.rhs, 0};
    }
    auto table = allocate_scratch(context, entries.size() * sizeof(MAChunk), Fill::unfilled);
    std::memcpy(mutable_data(table.get()), entries.data(), entries.size() * sizeof(MAChunk));
    Batch batch(context);
    batch.use(resources);
    batch.dispatch("ma_conjunction_words", params, {bind_new(table, context), bind_new(mask, context)},
                   groups(words, MA_GPU_THREADS));
    batch.commit_and_wait();
    record_gpu(context, 1, 0, 0, 0);
    return mask;
}

uint64_t filter_count(ma_context* context, const ChunkedView& mask) {
    return count_matches(context, mask, nullptr);
}
uint64_t count_where(ma_context* context, const ChunkedView& key, const IntegerPredicate& predicate) {
    return count_matches(context, key, &predicate);
}
} // namespace ma::detail::gpu
