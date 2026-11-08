#include "gpu_internal.hpp"
#include "../kernels/ma_relational_join.h"
#include "ma/detail/relational_join.hpp"
#include "ma/detail/relational_group.hpp"

#include <bit>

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

BufferPtr membership_i64(ma_context* context, const ChunkedView& probe, const ChunkedView& build, bool nulls_equal) {
    const uint64_t probe_rows = probe.offsets->back(), build_rows = build.offsets->back();
    require_gpu(context, std::max(probe_rows, build_rows));
    if (!probe_rows) {
        record_gpu(context, 1, 0, 0, 0);
        return {};
    }
    std::vector<MTL::Buffer*> resources;
    const auto build_table = make_table(context, arrays_of(*build.chunks), build.offsets->data(), 8, resources);
    MALeftLookupParams params{probe_rows, build_rows, 0, build_table.count, 0, 0, 0, nulls_equal};
    // One bit per possible dense key; a dummy word is bound for an empty build.
    auto index = allocate(context, sizeof(uint32_t) * std::max<uint64_t>(1, (build_rows + 31) / 32), Fill::zero);
    if (build_rows) {
        const auto build_resource_count = resources.size();
        {
            auto state = allocate(context, 2 * sizeof(uint32_t), Fill::zero); // range flags, any matching null
            const auto probe_table = make_table(context, arrays_of(*probe.chunks), probe.offsets->data(), 8, resources);
            params.probe_chunks = probe_table.count;
            auto result = allocate(context, cpu::bitmap_bytes(probe_rows), Fill::unfilled);
            Batch batch(context);
            batch.use(resources);
            batch.dispatch("ma_membership_build_dense", params,
                           {bind_new(build_table.entries, context), bind_new(index, context), bind_new(state, context)},
                           groups(build_rows, MA_GPU_THREADS));
            // Batch uses a serial encoder and tracked buffers: the probe sees
            // completed build writes without a host round trip for its state.
            batch.dispatch("ma_membership_probe_dense", params,
                           {bind_new(probe_table.entries, context), bind_new(index, context),
                            bind_new(state, context), bind_new(result, context)}, groups(probe_rows, MA_GPU_THREADS));
            batch.commit_and_wait();
            params.null_row_plus_one = word(state, context, 1);
            if (!(word(state, context) & MA_GPU_ERROR_RANGE)) {
                record_gpu(context, 1, 0, 0, 0);
                return result;
            }
            // A sparse build invalidates the entire speculative result. Its
            // result, probe descriptors and state die before sort scratch lives.
        }
        resources.resize(build_resource_count);
        // Full signed domains reuse the GPU sorter and binary search.
        // Duplicates need neither rejection nor compaction for membership.
        index.reset();
        params.sorted_rows = static_cast<uint32_t>(build_rows);
        for (const auto& chunk : *build.chunks) params.sorted_rows -= static_cast<uint32_t>(chunk->null_count);
        std::vector<Key> keys{{rows_of(build), spec_of(*build.schema), build.schema.get()}};
        index = sort_indices(context, keys, build_rows, MA_NULLS_AT_END);
    }
    const auto probe_table = make_table(context, arrays_of(*probe.chunks), probe.offsets->data(), 8, resources);
    params.probe_chunks = probe_table.count;
    auto result = allocate(context, cpu::bitmap_bytes(probe_rows), Fill::unfilled);
    Batch batch(context);
    batch.use(resources);
    batch.dispatch("ma_membership_probe", params,
                   {bind_new(probe_table.entries, context), bind_new(build_table.entries, context),
                    bind_new(index, context), bind_new(result, context)}, groups(probe_rows, MA_GPU_THREADS));
    batch.commit_and_wait();
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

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

namespace {
Table star_chunks(ma_context* context, const ChunkedView& view, std::vector<MTL::Buffer*>& resources) {
    return make_table(context, arrays_of(*view.chunks), view.offsets->data(), 8, resources);
}
} // namespace

struct StarDimension {
    // These indirect resources belong to the input chunks retained by the
    // prepared handle (or held by the caller for the one-shot path).
    std::vector<MTL::Buffer*> resources;
    Table keys;
    MALeftLookupParams lookup;
    BufferPtr index;
    Table regions;

    StarDimension(ma_context* context, const ChunkedView& dim_keys)
        : keys(star_chunks(context, dim_keys, resources)),
          lookup{0, static_cast<uint64_t>(dim_keys.offsets->back()), 0, keys.count, 0, 0, 0, 0},
          index(build_index(context, dim_keys, keys, resources, lookup)) {}
};

std::shared_ptr<const StarDimension> prepare_star_dimension(ma_context* context, const ChunkedView& dim_keys,
                                                            const ChunkedView& region) {
    const auto rows = dim_keys.offsets->back();
    require_gpu(context, rows, rows ? "ma_lookup_build_dense" : nullptr);
    auto dimension = std::make_shared<StarDimension>(context, dim_keys);
    dimension->regions = star_chunks(context, region, dimension->resources);
    record_gpu(context, 1, 0, 0, 0);
    return dimension;
}

namespace {
struct StarGroups {
    BufferPtr table;
    uint32_t slots = MA_GPU_THREADS;
    bool dense = true;
};

StarGroups scan_star(ma_context* context, const ChunkedView& fact_keys, const ChunkedView& amount,
                     const ChunkedView& region, const StarDimension& dimension, int64_t threshold) {
    const uint64_t facts = fact_keys.offsets->back(), dims = dimension.lookup.build_rows;
    if (!facts) return {};

    // Fact bindings and retry state never modify a reusable dimension.
    auto resources = dimension.resources;
    const auto key_table = star_chunks(context, fact_keys, resources);
    const auto amount_table = star_chunks(context, amount, resources);
    // One-shot calls create the region table only for nonempty facts, after
    // the fact tables, preserving the original validation and budget order.
    Table temporary_regions;
    if (!dimension.regions.entries) temporary_regions = star_chunks(context, region, resources);
    const auto& region_table = dimension.regions.entries ? dimension.regions : temporary_regions;
    auto lookup = dimension.lookup;
    lookup.probe_rows = facts;
    lookup.probe_chunks = key_table.count;
    StarGroups result;
    // Only matched dimension rows can introduce a non-null region.
    const uint64_t maximum = std::bit_ceil(std::min<uint64_t>(2 * std::min(facts, dims), uint64_t{1} << 31));
    for (;;) {
        result.table = allocate(context, (uint64_t(result.slots) + 1) * sizeof(MAStarSlot), Fill::zero);
        auto retry = allocate(context, sizeof(uint32_t), Fill::zero);
        const auto probe_limit = result.slots >= maximum ? result.slots : std::min(result.slots, 64u);
        const MAFusedStarParams params{lookup, std::bit_cast<uint64_t>(threshold), amount_table.count,
                                       region_table.count, result.slots, probe_limit};
        Batch batch(context);
        batch.use(resources);
        batch.dispatch(result.dense ? "ma_star_i64_dense" : "ma_star_i64_sparse", params,
                       {bind_new(key_table.entries, context), bind_new(amount_table.entries, context),
                        bind_new(dimension.keys.entries, context), bind_new(region_table.entries, context),
                        bind_new(dimension.index, context), bind_new(result.table, context), bind_new(retry, context)},
                       groups(facts, result.dense ? MA_STAR_TILE : MA_GPU_THREADS));
        batch.commit_and_wait();
        if (!word(retry, context)) break;
        result.table.reset(); // never keep partial sums across a retry
        if (!result.dense && result.slots == maximum) throw Error(MA_ENOTSUP, "fused star hash exceeds Metal slot limit");
        result.slots = static_cast<uint32_t>(std::min(maximum, result.dense ? uint64_t{512} : uint64_t(result.slots) * 4));
        result.dense = false;
    }
    return result;
}

relational::GroupStatsOutput finish_star(ma_context* context, const ChunkedView& region, const ChunkedView& amount,
                                         StarGroups groups) {
    if (!groups.table) {
        auto result = relational::finish_group_stats(context, region, amount, nullptr, 0, 0, false);
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    const auto* cells = reinterpret_cast<const MAStarSlot*>(read(groups.table.get(), context).data);
    uint64_t count = 0;
    for (uint32_t slot = 0; slot <= groups.slots; ++slot) count += cells[slot].first_inv != 0;
    Scratch<relational::GroupStats> packed(context, count);
    const auto region_rows = rows_of(region);
    Cursor cursor(context, region_rows);
    uint64_t written = 0, null_first = 0;
    for (uint32_t slot = 0; slot <= groups.slots; ++slot) {
        const auto& cell = cells[slot];
        if (!cell.first_inv) continue;
        const uint64_t first = uint64_t(~cell.first_inv) + 1;
        int64_t key = slot;
        if (slot == groups.slots) {
            key = 0;
            null_first = first;
        } else if (!groups.dense) {
            const auto witness = cursor.at(cell.owner - 1);
            key = signed_value(witness.values + 8 * witness.row, 8);
        }
        const uint64_t sum = (uint64_t(cell.hi) << 32) | cell.lo;
        // Every counted row passed a signed comparison against its non-null amount.
        packed[written++] = {first, key, std::bit_cast<int64_t>(sum), cell.rows, cell.rows};
    }
    groups.table.reset();
    auto result = relational::finish_group_stats(context, region, amount, packed.data(), count, null_first, false);
    record_gpu(context, 1, 0, 0, 0);
    return result;
}
} // namespace

relational::GroupStatsOutput fused_star_i64(ma_context* context, const ChunkedView& fact_keys,
                                            const ChunkedView& amount, const ChunkedView& dim_keys,
                                            const ChunkedView& region, int64_t threshold) {
    require_gpu(context, std::max(fact_keys.offsets->back(), dim_keys.offsets->back()));
    StarGroups groups;
    {
        // Validate the complete dimension even for an empty fact input.
        StarDimension dimension(context, dim_keys);
        groups = scan_star(context, fact_keys, amount, region, dimension, threshold);
        dimension.keys.entries.reset(); // match the one-shot buffer cache release order
    } // release the index before allocating grouped outputs
    return finish_star(context, region, amount, std::move(groups));
}

relational::GroupStatsOutput fused_star_prepared_i64(ma_context* context, const ChunkedView& fact_keys,
                                                     const ChunkedView& amount, const ChunkedView& region,
                                                     const StarDimension& dimension, int64_t threshold) {
    require_gpu(context, fact_keys.offsets->back());
    return finish_star(context, region, amount, scan_star(context, fact_keys, amount, region, dimension, threshold));
}
} // namespace ma::detail::gpu
