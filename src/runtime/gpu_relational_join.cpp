#include "gpu_internal.hpp"
#include "../kernels/ma_relational_join.h"
#include "ma/detail/relational_join.hpp"

namespace ma::detail::gpu {
namespace {
BufferPtr build_index(ma_context* context, const ChunkedView& build, const Table& table,
                      const std::vector<MTL::Buffer*>& resources, MALeftLookupParams& params) {
    // The dense domain is the ordinary shuffled dimension [0, build_rows).
    // A one-word dummy is bound but never indexed for an empty build side.
    auto index = allocate(context, sizeof(uint32_t) * std::max<uint64_t>(1, params.build_rows), Fill::zero);
    if (!params.build_rows) return index;
    auto state = allocate(context, 2 * sizeof(uint32_t), Fill::zero); // flags, null row + 1
    const auto group_count = groups(params.build_rows, MA_GPU_THREADS);
    {
        Batch batch(context);
        batch.use(resources);
        batch.dispatch("ma_lookup_build_dense", params,
                       {bind_new(table.entries, context), bind_new(index, context), bind_new(state, context)},
                       group_count);
        batch.commit_and_wait();
    }
    const auto flags = word(state, context);
    if (flags & MA_GPU_ERROR_REPEAT) throw Error(MA_ENOTSUP, duplicate_lookup_key);
    params.null_row_plus_one = word(state, context, 1);
    if (!(flags & MA_GPU_ERROR_RANGE)) return index;

    // Arbitrary signed/sparse values: reuse the stable GPU sort rather than
    // reserving storage proportional to a possibly 2^64-wide key range.
    index.reset();
    // Out-of-domain non-null keys triggered sorting, so this prefix is nonempty.
    params.sorted_rows = static_cast<uint32_t>(params.build_rows);
    for (const auto& chunk : *build.chunks) params.sorted_rows -= static_cast<uint32_t>(chunk->null_count);
    std::vector<Key> keys{{rows_of(build), spec_of(*build.schema), build.schema.get()}};
    index = sort_indices(context, keys, params.build_rows, MA_NULLS_AT_END);
    Batch check(context);
    check.use(resources);
    check.dispatch("ma_lookup_check_sorted", params,
                   {bind_new(table.entries, context), bind_new(index, context), bind_new(state, context)},
                   group_count);
    check.commit_and_wait();
    if (word(state, context) & MA_GPU_ERROR_REPEAT) throw Error(MA_ENOTSUP, duplicate_lookup_key);
    return index;
}
} // namespace

LookupBuffers left_lookup_i64(ma_context* context, const ChunkedView& probe, const ChunkedView& build,
                              bool nulls_equal, const ChunkedView* payload) {
    const uint64_t probe_rows = probe.offsets->back(), build_rows = build.offsets->back();
    require_gpu(context, std::max(probe_rows, build_rows));
    LookupBuffers result;
    if (!probe_rows && !build_rows) {
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    std::vector<MTL::Buffer*> resources;
    const auto build_table = make_table(context, arrays_of(*build.chunks), build.offsets->data(), 8, resources);
    MALeftLookupParams params{probe_rows, build_rows, 0, build_table.count, 0, 0, 0, nulls_equal};
    auto index = build_index(context, build, build_table, resources, params);
    if (probe_rows) {
        // The build passed uniqueness, so exactly one output slot per probe.
        const auto probe_table = make_table(context, arrays_of(*probe.chunks), probe.offsets->data(), 8, resources);
        params.probe_chunks = probe_table.count;
        result.values = allocate(context, probe_rows * sizeof(int64_t), Fill::unfilled);
        auto null_count = allocate(context, sizeof(uint32_t), Fill::zero);
        Table payload_table;
        if (payload) {
            payload_table = make_table(context, arrays_of(*payload->chunks), payload->offsets->data(), 8, resources);
            params.payload_chunks = payload_table.count;
            // The probe writes values and packed validity together. Only
            // publish the bitmap if the reduction found a missing value.
            result.validity = allocate(context, cpu::bitmap_bytes(probe_rows), Fill::unfilled);
        }
        {
            Batch batch(context);
            batch.use(resources);
            const auto probe_entries = bind_new(probe_table.entries, context);
            const auto build_entries = bind_new(build_table.entries, context);
            const auto lookup = bind_new(index, context);
            const auto output = bind_new(result.values, context);
            const auto count = bind_new(null_count, context);
            if (payload)
                batch.dispatch("ma_lookup_gather_i64", params,
                               {probe_entries, build_entries, lookup, bind_new(payload_table.entries, context),
                                output, bind_new(result.validity, context), count}, groups(probe_rows, MA_GPU_THREADS));
            else
                batch.dispatch("ma_lookup_probe", params, {probe_entries, build_entries, lookup, output, count},
                               groups(probe_rows, MA_GPU_THREADS));
            batch.commit_and_wait();
        }
        result.nulls = word(null_count, context);
    }
    index.reset();
    if (payload && !result.nulls) result.validity.reset();
    if (!payload && result.nulls) {
        const auto bytes = cpu::bitmap_bytes(probe_rows);
        result.validity = allocate(context, bytes, Fill::unfilled);
        Batch batch(context);
        batch.dispatch("ma_lookup_validity", params, {bind_new(result.values, context), bind_new(result.validity, context)},
                       groups(bytes, MA_GPU_THREADS));
        batch.commit_and_wait();
    }
    record_gpu(context, 1, 0, 0, 0);
    return result;
}
} // namespace ma::detail::gpu
