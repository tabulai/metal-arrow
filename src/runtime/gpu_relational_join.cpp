#include "gpu_internal.hpp"
#include "../kernels/ma_relational_join.h"
#include "ma/detail/relational_join.hpp"

#include <algorithm>
#include <cstring>

namespace ma::detail::gpu {
namespace {
BufferPtr build_index(ma_context* context, const ChunkedView& build, const Table& table,
                      const std::vector<MTL::Buffer*>& resources, MALeftLookupParams& params) {
    // Int64 lookup tries the ordinary shuffled dimension [0, build_rows).
    // The int32 entry point supplies a bounded domain that may contain holes.
    // A one-word dummy is bound but never indexed for an empty build side.
    auto index = allocate(context, sizeof(uint32_t) * std::max<uint64_t>(1, params.dense_slots), Fill::zero);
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
    if (params.key_width == 4) throw Error(MA_ENOTSUP, bounded_lookup_key);

    // Arbitrary signed/sparse values: reuse the stable GPU sort rather than
    // reserving storage proportional to a possibly 2^64-wide key range.
    index.reset();
    params.sorted = 1;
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
LookupBuffers left_lookup(ma_context* context, const ChunkedView& probe, const ChunkedView& build,
                           const ChunkedView* payload, uint32_t width, uint64_t dense_slots) {
    const uint64_t probe_rows = probe.offsets->back(), build_rows = build.offsets->back();
    require_gpu(context, std::max(probe_rows, build_rows));
    LookupBuffers result;
    if (!probe_rows && !build_rows) {
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    std::vector<MTL::Buffer*> resources;
    const auto build_table = make_table(context, arrays_of(*build.chunks), build.offsets->data(), width, resources);
    MALeftLookupParams params{probe_rows, build_rows, dense_slots, 0, build_table.count, 0, 0, 0, width};
    auto index = build_index(context, build, build_table, resources, params);
    if (probe_rows) {
        // The build passed uniqueness, so exactly one output slot per probe.
        const auto probe_table = make_table(context, arrays_of(*probe.chunks), probe.offsets->data(), width, resources);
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
} // namespace

LookupBuffers left_lookup_i64(ma_context* context, const ChunkedView& probe, const ChunkedView& build,
                              const ChunkedView* payload) {
    return left_lookup(context, probe, build, payload, 8, build.offsets->back());
}

LookupBuffers left_lookup_i32(ma_context* context, const ChunkedView& probe, const ChunkedView& build,
                              uint32_t cardinality) {
    return left_lookup(context, probe, build, nullptr, 4, cardinality);
}

InnerGatherBuffers inner_gather_i32(ma_context* context, const ChunkedView& probe, const ChunkedView& build,
                                    uint32_t cardinality, const std::vector<ChunkedView>& payloads,
                                    const uint32_t* sides) {
    const uint64_t probe_rows = probe.offsets->back(), build_rows = build.offsets->back();
    require_gpu(context, std::max(probe_rows, build_rows));
    InnerGatherBuffers result;
    result.values.resize(payloads.size());
    std::vector<MTL::Buffer*> resources;
    const auto build_table = make_table(context, arrays_of(*build.chunks), build.offsets->data(), 4, resources);
    MALeftLookupParams params{probe_rows, build_rows, cardinality, 0, build_table.count, 0, 0, 0, 4};
    // The complete RHS is validated before any output allocation, even when
    // the probe is empty. An invalid dense domain never reaches a probe.
    auto index = build_index(context, build, build_table, resources, params);
    if (!probe_rows || !build_rows) {
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    const auto probe_table = make_table(context, arrays_of(*probe.chunks), probe.offsets->data(), 4, resources);
    params.probe_chunks = probe_table.count;
    const uint64_t words = groups(probe_rows, 32);
    auto selected = allocate(context, words * sizeof(uint32_t), Fill::unfilled);
    auto offsets = allocate(context, (words + 1) * sizeof(uint64_t), Fill::unfilled);
    {
        auto counts = allocate(context, words * sizeof(uint64_t), Fill::unfilled);
        auto flags = allocate(context, sizeof(uint32_t), Fill::zero);
        const auto scan = prepare_scan(context, words);
        Batch batch(context);
        batch.use(resources);
        batch.dispatch("ma_inner_gather_count", params,
                       {bind_new(probe_table.entries, context), bind_new(build_table.entries, context),
                        bind_new(index, context), bind_new(selected, context), bind_new(counts, context)},
                       groups(probe_rows, MA_GPU_THREADS));
        encode_scan(batch, context, scan, bind_new(counts, context), bind_new(offsets, context), bind_new(flags, context));
        batch.commit_and_wait();
        if (word(flags, context)) throw Error(MA_EBACKEND, "fused inner gather scan overflow");
        std::memcpy(&result.rows, read(offsets.get(), context).data + words * sizeof(uint64_t), sizeof(result.rows));
        if (result.rows > probe_rows) throw Error(MA_EBACKEND, "fused inner gather selected count exceeds probe rows");
    }
    if (!result.rows || payloads.empty()) {
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }

    // Reserve all result storage together. Inputs, descriptors and the dense
    // index remain owned until the one batched gather has completed.
    uint64_t capacity = 0;
    std::vector<uint64_t> sizes;
    for (const auto& payload : payloads) {
        const auto bytes = cpu::multiply(result.rows, payload.schema->layout.byte_width, "inner gather size overflow");
        sizes.push_back(bytes);
        capacity = cpu::add(capacity, padded_capacity(bytes, context), "inner gather capacity overflow");
    }
    auto reservation = reserve(context, capacity);
    std::vector<Table> tables;
    std::vector<MAInnerGatherColumn> descriptors;
    std::vector<MTL::Buffer*> written;
    for (size_t column = 0; column < payloads.size(); ++column) {
        const auto& payload = payloads[column];
        const auto width = payload.schema->layout.byte_width;
        tables.push_back(make_table(context, arrays_of(*payload.chunks), payload.offsets->data(), width, resources));
        const auto& table = tables.back();
        resources.push_back(resource(table.entries.get(), context));
        result.values[column] = allocate_reserved(context, reservation, sizes[column], Fill::unfilled);
        written.push_back(resource(result.values[column].get(), context));
        descriptors.push_back({address(table.entries.get(), context), address(result.values[column].get(), context),
                               table.count, static_cast<uint32_t>(width), sides[column], 0});
    }
    auto columns = allocate(context, descriptors.size() * sizeof(MAInnerGatherColumn), Fill::unfilled);

    // Large random RHS gathers otherwise fetch a cache line per column. Pack
    // three or more fields into naturally aligned records when at least half
    // a build side's worth of rows will be gathered. Small/sparse joins keep
    // the direct column route. Width-descending layout needs only tail padding
    // (23 physical bytes become a 24-byte record, 25 become 32).
    BufferPtr packed;
    uint32_t packed_stride = 0;
    std::vector<size_t> right_columns;
    for (size_t column = 0; column < payloads.size(); ++column)
        if (sides[column]) right_columns.push_back(column);
    if (build_rows >= (uint64_t{1} << 20) && result.rows >= (build_rows + 1) / 2 && right_columns.size() >= 3) {
        std::stable_sort(right_columns.begin(), right_columns.end(), [&](size_t a, size_t b) {
            return descriptors[a].width > descriptors[b].width;
        });
        auto packed_descriptors = descriptors;
        uint32_t bytes = 0;
        for (const auto column : right_columns) {
            packed_descriptors[column].packed_offset = bytes;
            bytes += descriptors[column].width;
        }
        const uint32_t stride = (bytes + 7u) & ~7u;
        // All mandatory inputs, tables, outputs and descriptors already fit.
        // Failure of optional scratch allocation cannot turn that valid join
        // into an OOM: leave every direct-gather descriptor unchanged.
        try {
            packed = allocate(context, cpu::multiply(build_rows, stride, "inner gather record size overflow"),
                              Fill::unfilled);
        } catch (const Error& error) {
            if (error.status != MA_EOOM) throw;
        }
        if (packed) {
            descriptors = std::move(packed_descriptors);
            packed_stride = stride;
        }
    }
    std::memcpy(mutable_data(columns.get()), descriptors.data(), descriptors.size() * sizeof(MAInnerGatherColumn));
    {
        Batch batch(context);
        batch.use(resources);
        batch.use(written, MTL::ResourceUsageWrite);
        const MAInnerGatherParams gather{params, static_cast<uint32_t>(payloads.size()), packed_stride,
                                         packed ? address(packed.get(), context) : 0};
        if (packed) {
            batch.use({resource(packed.get(), context)}, MTL::ResourceUsageRead | MTL::ResourceUsageWrite);
            batch.dispatch("ma_inner_gather_pack", gather,
                           {bind_new(columns, context), bind_new(packed, context)}, groups(build_rows, MA_GPU_THREADS));
        }
        batch.dispatch("ma_inner_gather_payloads", gather,
                       {bind_new(probe_table.entries, context), bind_new(build_table.entries, context),
                        bind_new(index, context), bind_new(selected, context), bind_new(offsets, context),
                        bind_new(columns, context)}, groups(probe_rows, MA_GPU_THREADS));
        batch.commit_and_wait();
    }
    record_gpu(context, 1, 0, 0, 0);
    return result;
}
} // namespace ma::detail::gpu
