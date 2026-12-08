#include "gpu_group_detail.hpp"
#include "gpu_internal.hpp"
#include "ma/detail/parallel.hpp"
#include "ma/detail/relational_group.hpp"
#include "ma/detail/sort.hpp"
#include "../kernels/group_top2.h"

#include <algorithm>
#include <array>
#include <cstring>

namespace ma::detail::gpu {
namespace {
struct FirstTop2Entry {
    uint32_t first_row;
    uint32_t row0;
    uint32_t row1;
};

void sort_first_entries(ma_context* context, FirstTop2Entry* data, uint64_t n) {
    if (n <= 1) return;
    if (n < 4096) {
        std::sort(data, data + n, [](const FirstTop2Entry& a, const FirstTop2Entry& b) {
            return a.first_row < b.first_row;
        });
        return;
    }
    UninitializedScratch<FirstTop2Entry> tmp(context, n);
    FirstTop2Entry* src = data;
    FirstTop2Entry* dst = tmp.data();
    for (uint32_t shift = 0; shift < 32; shift += 8) {
        std::array<uint64_t, 256> hist{};
        for (uint64_t i = 0; i < n; ++i) ++hist[(src[i].first_row >> shift) & 0xffu];
        bool constant = false;
        for (uint32_t b = 0; b < 256; ++b) {
            if (hist[b] == n) {
                constant = true;
                break;
            }
        }
        if (constant) continue;
        uint64_t acc = 0;
        for (uint32_t b = 0; b < 256; ++b) {
            const uint64_t c = hist[b];
            hist[b] = acc;
            acc += c;
        }
        for (uint64_t i = 0; i < n; ++i) {
            dst[hist[(src[i].first_row >> shift) & 0xffu]++] = src[i];
        }
        std::swap(src, dst);
    }
    if (src != data) std::memcpy(data, src, static_cast<size_t>(n * sizeof(FirstTop2Entry)));
}
} // namespace

ColumnPtr group_top2_positions_f64_ordered(ma_context* context, const ChunkedView& keys, const ChunkedView& values,
                                           uint32_t cardinality, bool first_order) {
    const auto rows = static_cast<uint64_t>(keys.offsets->back());
    require_gpu(context, rows);
    if (!rows) {
        auto result = relational::finish_top2_positions(context, nullptr, 0);
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    const auto row_groups = groups(rows, MA_GPU_THREADS);
    const auto tiles = groups(cardinality, MA_GPU_THREADS);
    auto slots = scratch(context, uint64_t{cardinality} * sizeof(MAGroupTop2Slot), Fill::device_zero);
    MAGroupTop2Params params{static_cast<uint32_t>(rows), cardinality, 0, 0};

    if (first_order) {
        auto first_inv = scratch(context, uint64_t{cardinality} * sizeof(uint32_t), Fill::device_zero);
        {
            std::vector<MTL::Buffer*> resources;
            const auto key_table = make_table(context, arrays_of(*keys.chunks), keys.offsets->data(), 4, resources);
            const auto value_table = make_table(context, arrays_of(*values.chunks), values.offsets->data(), 8, resources);
            params.key_chunks = key_table.count;
            params.value_chunks = value_table.count;
            const bool contiguous = key_table.count == 1 && value_table.count == 1 &&
                                    !key_table.validity && !value_table.validity;
            const auto error = scratch(context, sizeof(uint32_t), Fill::device_zero);
            const Binding kb = bind_new(key_table.entries, context);
            const Binding vb = bind_new(value_table.entries, context);
            const Binding tb = bind_new(slots, context);
            const Binding fb = bind_new(error, context);
            const Binding first_b = bind_new(first_inv, context);
            Batch batch(context);
            batch.use(resources);
            batch.dispatch(contiguous ? "ma_top2_prefix_first_contiguous" : "ma_top2_prefix_first_chunked",
                           params, {kb, vb, tb, fb, first_b}, row_groups);
            batch.dispatch(contiguous ? "ma_top2_rows_contiguous" : "ma_top2_rows_chunked",
                           params, {kb, vb, tb, fb}, row_groups);
            batch.commit_and_wait();
            if (word(error, context)) throw Error(MA_EINVAL, "categorical code outside declared domain");
        }
        const auto* slot_ptr = reinterpret_cast<const MAGroupTop2Slot*>(read(slots.get(), context).data);
        const auto* inv_ptr = reinterpret_cast<const uint32_t*>(read(first_inv.get(), context).data);
        const unsigned lanes = parallel::choose_lanes(cardinality, 32768);
        std::array<uint64_t, parallel::max_lanes> lane_groups{};
        std::array<uint64_t, parallel::max_lanes> lane_rows{};
        parallel::run_lanes(lanes, [&](unsigned lane) {
            const uint64_t begin = (uint64_t(lane) * cardinality) / lanes;
            const uint64_t end = (uint64_t(lane + 1) * cardinality) / lanes;
            uint64_t g = 0, r = 0;
            for (uint64_t c = begin; c < end; ++c) {
                if (slot_ptr[c].row0) {
                    ++g;
                    r += 1u + uint64_t(slot_ptr[c].row1 != 0);
                }
            }
            lane_groups[lane] = g;
            lane_rows[lane] = r;
        });
        std::array<uint64_t, parallel::max_lanes> lane_off{};
        uint64_t active_groups = 0, total_rows = 0;
        for (unsigned l = 0; l < lanes; ++l) {
            lane_off[l] = active_groups;
            active_groups += lane_groups[l];
            total_rows += lane_rows[l];
        }
        if (!total_rows) {
            auto result = relational::finish_top2_positions(context, nullptr, 0);
            record_gpu(context, 1, 0, 0, 0);
            return result;
        }
        UninitializedScratch<FirstTop2Entry> active(context, active_groups);
        FirstTop2Entry* active_ptr = active.data();
        parallel::run_lanes(lanes, [&](unsigned lane) {
            const uint64_t begin = (uint64_t(lane) * cardinality) / lanes;
            const uint64_t end = (uint64_t(lane + 1) * cardinality) / lanes;
            uint64_t dst = lane_off[lane];
            for (uint64_t c = begin; c < end; ++c) {
                const uint32_t r0 = slot_ptr[c].row0;
                if (r0) {
                    active_ptr[dst++] = {~inv_ptr[c], r0, slot_ptr[c].row1};
                }
            }
        });
        first_inv.reset();
        slots.reset();

        sort_first_entries(context, active_ptr, active_groups);
        auto positions = allocate(context, total_rows * sizeof(uint64_t), Fill::unfilled);
        auto* out = reinterpret_cast<uint64_t*>(mutable_data(positions.get()));
        if (active_groups < 65536) {
            uint64_t pos = 0;
            for (uint64_t i = 0; i < active_groups; ++i) {
                out[pos++] = uint64_t(active_ptr[i].row0 - 1u);
                if (active_ptr[i].row1) out[pos++] = uint64_t(active_ptr[i].row1 - 1u);
            }
        } else {
            const unsigned elanes = parallel::choose_lanes(active_groups, 32768);
            std::array<uint64_t, parallel::max_lanes> e_counts{};
            parallel::run_lanes(elanes, [&](unsigned lane) {
                const uint64_t begin = (uint64_t(lane) * active_groups) / elanes;
                const uint64_t end = (uint64_t(lane + 1) * active_groups) / elanes;
                uint64_t cnt = 0;
                for (uint64_t i = begin; i < end; ++i) cnt += 1u + uint64_t(active_ptr[i].row1 != 0);
                e_counts[lane] = cnt;
            });
            std::array<uint64_t, parallel::max_lanes> e_off{};
            uint64_t acc = 0;
            for (unsigned l = 0; l < elanes; ++l) {
                e_off[l] = acc;
                acc += e_counts[l];
            }
            parallel::run_lanes(elanes, [&](unsigned lane) {
                const uint64_t begin = (uint64_t(lane) * active_groups) / elanes;
                const uint64_t end = (uint64_t(lane + 1) * active_groups) / elanes;
                uint64_t pos = e_off[lane];
                for (uint64_t i = begin; i < end; ++i) {
                    out[pos++] = uint64_t(active_ptr[i].row0 - 1u);
                    if (active_ptr[i].row1) out[pos++] = uint64_t(active_ptr[i].row1 - 1u);
                }
            });
        }
        auto result = relational::finish_top2_positions(context, std::move(positions), total_rows);
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }

    auto starts = scratch(context, (tiles + 1) * sizeof(uint64_t), Fill::device_unfilled);
    {
        std::vector<MTL::Buffer*> resources;
        const auto key_table = make_table(context, arrays_of(*keys.chunks), keys.offsets->data(), 4, resources);
        const auto value_table = make_table(context, arrays_of(*values.chunks), values.offsets->data(), 8, resources);
        params.key_chunks = key_table.count;
        params.value_chunks = value_table.count;
        const bool contiguous = key_table.count == 1 && value_table.count == 1 &&
                                !key_table.validity && !value_table.validity;
        const auto totals = scratch(context, tiles * sizeof(uint64_t), Fill::device_unfilled);
        const auto scan = prepare_scan(context, tiles);
        const auto error = scratch(context, sizeof(uint32_t), Fill::device_zero);
        const auto flag = bind_new(error, context);
        const auto table = bind_new(slots, context);
        const std::initializer_list<Binding> input = {bind_new(key_table.entries, context),
                                                      bind_new(value_table.entries, context), table, flag};
        Batch batch(context);
        batch.use(resources);
        batch.dispatch(contiguous ? "ma_top2_prefix_contiguous" : "ma_top2_prefix_chunked", params, input, row_groups);
        batch.dispatch(contiguous ? "ma_top2_rows_contiguous" : "ma_top2_rows_chunked", params, input, row_groups);
        batch.dispatch("ma_top2_tile_counts", params, {table, bind_new(totals, context)}, tiles);
        encode_scan(batch, context, scan, bind_new(totals, context), bind_new(starts, context), flag);
        batch.commit_and_wait();
        if (word(error, context)) throw Error(MA_EINVAL, "categorical code outside declared domain");
    }
    uint64_t count;
    std::memcpy(&count, read(starts.get(), context).data + tiles * sizeof(uint64_t), sizeof(count));
    BufferPtr positions;
    if (count) {
        positions = allocate(context, count * sizeof(uint64_t), Fill::device_unfilled);
        Batch emit(context);
        emit.dispatch("ma_top2_emit", params, {bind_new(slots, context), bind_new(starts, context),
                      bind_new(positions, context)}, tiles);
        emit.commit_async({positions.get()});
    }
    auto result = relational::finish_top2_positions(context, std::move(positions), count);
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

ColumnPtr group_top2_positions_f64(ma_context* context, const ChunkedView& keys, const ChunkedView& values,
                                   uint32_t cardinality) {
    return group_top2_positions_f64_ordered(context, keys, values, cardinality, false);
}
} // namespace ma::detail::gpu
