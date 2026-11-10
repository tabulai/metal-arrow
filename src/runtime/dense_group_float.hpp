#pragma once

#include "ma/detail/relational_group.hpp"
#include "ma/detail/sort.hpp"
#include "ma_runtime.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <dispatch/dispatch.h>

namespace ma::detail {
namespace grouped_float {

inline uint32_t blocks(uint32_t count) { return count / 64 + (count % 64 != 0); }

inline double finish(double* sums, uint32_t count) {
    for (auto n = blocks(count); n > 1; n = n / 2 + n % 2) {
        for (uint32_t i = 0; i < n / 2; ++i) sums[i] = sums[2 * i] + sums[2 * i + 1];
        if (n % 2) sums[n / 2] = sums[n - 1];
    }
    return std::isnan(sums[0]) ? std::bit_cast<double>(uint64_t{0x7ff8000000000000}) : sums[0];
}

struct Cursor { uint32_t start, consumed; };
} // namespace grouped_float

// The GPU stably partitions consecutive ranges of keys and validates all keys.
// Groups in distinct buckets can be evaluated concurrently. High-cardinality
// buckets keep only a cursor and one double per 64 values (rounded up) for
// each group, avoiding a full permutation or a second gather.
inline void finish_dense_float_sums(ma_context* ctx, const int32_t* keys, const double* values,
                                    const uint32_t* offsets, uint32_t buckets, uint32_t cardinality,
                                    relational::GroupReduceSlot* slots) {
    using namespace grouped_float;
    const uint32_t stride = std::bit_ceil((cardinality + buckets - 1) / buckets);
    const uint32_t mask = stride - 1;
    Scratch<double> partial_storage(ctx, uint64_t(offsets[buckets]) / 64 + uint64_t(buckets) * stride);
    Scratch<Cursor> cursor_storage(ctx, cardinality);
    auto* partials = partial_storage.data();
    auto* cursors = cursor_storage.data();

    dispatch_apply(std::min(buckets, cardinality), static_cast<dispatch_queue_t>(nullptr), ^(size_t bucket) {
        const uint32_t lo = offsets[bucket], hi = offsets[bucket + 1];
        if (hi == lo) return;
        // Per-bucket upper bound: floor(rows/64) plus the number of keys.
        auto* sums = partials + lo / 64 + bucket * stride;
        const uint32_t base = static_cast<uint32_t>(bucket) * stride;
        const uint32_t groups = std::min(stride, cardinality - base);
        auto* lane = cursors + base;
        uint32_t used = 0;
        for (uint32_t k = 0; k < groups; ++k) {
            lane[k] = {used, 0};
            used += blocks(slots[base + k].count);
        }
        std::fill_n(sums, used, -0.);
        for (uint32_t row = lo; row < hi; ++row) {
            auto& group = lane[static_cast<uint32_t>(keys[row]) & mask];
            sums[group.start + (group.consumed++ / 64)] += values[row];
        }
        for (uint32_t k = 0; k < groups; ++k) {
            auto& slot = slots[base + k];
            if (slot.count) slot.sum_v = finish(sums + lane[k].start, slot.count);
        }
    });
}

// Small domains fit a worker's per-key state in cache. Per-slice GPU
// histograms give each worker its first row ordinal for every key.
// A worker owns every 64-row block that begins in its slice; if it begins in
// someone else's block, save those leading values to append in source order.
inline void finish_small_dense_float_sums(ma_context* ctx, const int32_t* keys, const double* values,
                                          uint32_t rows, uint32_t cardinality, relational::GroupReduceSlot* slots,
                                          const uint32_t* slice_counts, uint32_t slices, uint32_t rows_per_slice) {
    using namespace grouped_float;
    struct State {
        uint32_t start, next, head_end, head_offset, block_base;
    };
    Scratch<State> states(ctx, uint64_t(slices) * cardinality);
    auto* all = states.data();
    uint32_t total_blocks = 0, total_heads = 0;
    for (uint32_t k = 0; k < cardinality; ++k) {
        uint32_t start = 0;
        for (uint32_t slice = 0; slice < slices; ++slice) {
            auto& state = all[slice * cardinality + k];
            const auto count = slice_counts[slice * cardinality + k];
            const auto head = start % 64 ? std::min(64 - start % 64, count) : 0;
            state.start = state.next = start;
            state.head_end = start + head;
            state.head_offset = total_heads;
            state.block_base = total_blocks;
            total_heads += head;
            start += count;
        }
        if (start != slots[k].count) throw Error(MA_ESTATE, "dense group count mismatch");
        total_blocks += blocks(start);
    }
    Scratch<double> partial_storage(ctx, total_blocks), head_storage(ctx, total_heads);
    auto* partials = partial_storage.data();
    auto* heads = head_storage.data();
    std::fill_n(partials, total_blocks, -0.);
    std::atomic<bool> input_nan{false};
    auto* input_nan_flag = &input_nan;
    dispatch_apply(slices, static_cast<dispatch_queue_t>(nullptr), ^(size_t slice) {
        auto* state = all + slice * cardinality;
        const auto lo = uint64_t(rows_per_slice) * slice;
        const auto hi = std::min<uint64_t>(rows, lo + rows_per_slice);
        bool slice_nan = false;
        for (auto i = lo; i < hi; ++i) {
            const double value = values[i];
            // Classify input bits before arithmetic, including signaling NaNs.
            // Infinity cancellation in a valid sum is handled by finish().
            if ((std::bit_cast<uint64_t>(value) & 0x7fffffffffffffffull) > 0x7ff0000000000000ull) {
                slice_nan = true;
                continue;
            }
            auto& group = state[keys[i]];
            const auto pos = group.next++;
            if (pos < group.head_end) heads[group.head_offset + (pos - group.start)] = value;
            else partials[group.block_base + pos / 64] += value;
        }
        if (slice_nan) input_nan_flag->store(true, std::memory_order_relaxed);
    });
    // Do not unwind through a dispatch block or use incomplete head storage.
    if (input_nan.load(std::memory_order_relaxed))
        throw Error(MA_ENOTSUP, "dense grouped reduction requires non-NaN float inputs");
    dispatch_apply(cardinality, static_cast<dispatch_queue_t>(nullptr), ^(size_t k) {
        if (!slots[k].count) return;
        auto* sums = partials + all[k].block_base;
        for (uint32_t slice = 0; slice < slices; ++slice) {
            const auto& state = all[slice * cardinality + k];
            if (state.start == state.head_end) continue;
            double& block = sums[state.start / 64];
            for (uint32_t pos = state.start; pos < state.head_end; ++pos)
                block += heads[state.head_offset + (pos - state.start)];
        }
        slots[k].sum_v = finish(sums, slots[k].count);
    });
}
} // namespace ma::detail
