#pragma once

#include "ma/detail/parallel.hpp"
#include "ma/detail/relational_group.hpp"
#include "ma/detail/sort.hpp"
#include "ma_runtime.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

namespace ma::detail {
namespace grouped_float {

inline uint32_t blocks(uint32_t count) { return count / 64 + (count % 64 != 0); }

inline double finish(double* sums, uint32_t count) {
    for (auto n = blocks(count); n > 1; n = n / 2 + n % 2) {
        const uint32_t pairs = n / 2;
        uint32_t i = 0;
#if defined(__ARM_NEON)
        for (; i + 2 <= pairs; i += 2) {
            const float64x2_t p0 = vld1q_f64(sums + 2 * i);
            const float64x2_t p1 = vld1q_f64(sums + 2 * i + 2);
            vst1q_f64(sums + i, vpaddq_f64(p0, p1));
        }
#endif
        for (; i < pairs; ++i) sums[i] = sums[2 * i] + sums[2 * i + 1];
        if (n % 2) sums[pairs] = sums[n - 1];
    }
    return std::isnan(sums[0]) ? std::bit_cast<double>(uint64_t{0x7ff8000000000000}) : sums[0];
}

// 16 B per group in the active bucket (4,096 * 16 B = 64 KiB, fits L1D on both
// Apple Silicon P- and E-cores). `acc` MUST be initialized and reset to -0.0
// (not +0.0) so all-(-0.0) 64-row blocks stay -0.0 and (-0.0)+(+0.0)==+0.0.
struct Cursor {
    double acc;
    uint32_t start;
    uint32_t consumed;
};
} // namespace grouped_float

// The GPU stably partitions consecutive ranges of keys and validates all keys.
// Groups in distinct buckets are evaluated concurrently with dynamic work
// stealing across heterogeneous P/E cores. Each worker keeps an L1D-sized
// uninitialized cursor array with an inline `-0.0` double accumulator that
// flushes to `sums` only once per 64 rows (plus partial tail before finish()).
// Also checks for input NaNs (deferred from `ma_dense_reduce_large`) and
// inverts `~first` to the 0-based first row in place.
inline void finish_dense_float_sums(ma_context* ctx, const int32_t* keys, const double* values,
                                    const uint32_t* offsets, uint32_t buckets, uint32_t cardinality,
                                    relational::GroupReduceSlot* slots) {
    using namespace grouped_float;
    const uint32_t active_buckets = std::min(buckets, cardinality);
    if (!active_buckets) return;
    const uint32_t stride = std::bit_ceil((cardinality + buckets - 1) / buckets);
    const uint32_t mask = stride - 1;

    std::vector<uint32_t> bucket_used(active_buckets, 0);
    parallel::parallel_for(active_buckets, 4, [&](unsigned, uint64_t begin, uint64_t end) {
        for (uint64_t b = begin; b < end; ++b) {
            if (offsets[b + 1] == offsets[b]) continue;
            const uint32_t base = static_cast<uint32_t>(b) * stride;
            const uint32_t groups = std::min(stride, cardinality - base);
            uint32_t used = 0;
            for (uint32_t k = 0; k < groups; ++k) used += blocks(slots[base + k].count);
            bucket_used[b] = used;
        }
    });

    uint32_t max_used = 0;
    uint64_t total_used = 0;
    std::vector<uint64_t> bucket_off(active_buckets, 0);
    for (uint32_t b = 0; b < active_buckets; ++b) {
        bucket_off[b] = total_used;
        total_used += bucket_used[b];
        if (bucket_used[b] > max_used) max_used = bucket_used[b];
    }
    if (!total_used) return;

    const unsigned workers = std::min<unsigned>(parallel::hardware_lanes(), active_buckets);
    const bool use_worker_pool = uint64_t(workers) * max_used <= total_used;
    const uint64_t partial_elems = use_worker_pool ? uint64_t(workers) * max_used : total_used;
    UninitializedScratch<double> partial_storage(ctx, partial_elems);
    UninitializedScratch<Cursor> cursor_storage(ctx, uint64_t(workers) * stride);
    double* const partials = partial_storage.data();
    Cursor* const cursors = cursor_storage.data();

    std::atomic<uint32_t> next_bucket{0};
    std::atomic<bool> input_nan{false};
    parallel::run_lanes(workers, [&](unsigned worker) {
        Cursor* const lane = cursors + uint64_t(worker) * stride;
        double* const worker_sums = use_worker_pool ? (partials + uint64_t(worker) * max_used) : nullptr;
        while (true) {
            if (input_nan.load(std::memory_order_relaxed)) return;
            const uint32_t bucket = next_bucket.fetch_add(1u, std::memory_order_relaxed);
            if (bucket >= active_buckets) return;
            const uint32_t lo = offsets[bucket], hi = offsets[bucket + 1];
            if (hi == lo) continue;
            double* const sums = use_worker_pool ? worker_sums : (partials + bucket_off[bucket]);
            const uint32_t base = bucket * stride;
            const uint32_t groups = std::min(stride, cardinality - base);
            uint32_t used = 0;
            for (uint32_t k = 0; k < groups; ++k) {
                lane[k] = {-0.0, used, 0u};
                used += blocks(slots[base + k].count);
            }
            bool bucket_nan = false;
            for (uint32_t row = lo; row < hi; ++row) {
                const double val = values[row];
                if ((std::bit_cast<uint64_t>(val) & 0x7fffffffffffffffull) > 0x7ff0000000000000ull) {
                    bucket_nan = true;
                    break;
                }
                Cursor& g = lane[static_cast<uint32_t>(keys[row]) & mask];
                const double s = g.acc + val;
                const uint32_t next = g.consumed + 1u;
                if ((next & 63u) == 0u) {
                    sums[g.start + (g.consumed >> 6)] = s;
                    g.acc = -0.0;
                } else {
                    g.acc = s;
                }
                g.consumed = next;
            }
            if (bucket_nan) {
                input_nan.store(true, std::memory_order_relaxed);
                return;
            }
            for (uint32_t k = 0; k < groups; ++k) {
                auto& slot = slots[base + k];
                if (!slot.count) continue;
                slot.first = ~slot.first;
                const Cursor& g = lane[k];
                if ((g.consumed & 63u) != 0u) sums[g.start + (g.consumed >> 6)] = g.acc;
                slot.sum_v = finish(sums + g.start, slot.count);
            }
        }
    });
    if (input_nan.load(std::memory_order_relaxed))
        throw Error(MA_ENOTSUP, "dense grouped reduction requires non-NaN float inputs");
}

// Small domains fit a worker's per-key state in cache. Per-slice GPU
// histograms give each worker its first row ordinal for every key.
// A worker owns every 64-row block that begins in its slice, keeping an inline
// `-0.0` double accumulator and preserving exact cross-slice 64-row block
// boundaries; leading values belonging to an earlier slice's block are saved
// in `heads` and appended in exact source order before `finish()`.
inline void finish_small_dense_float_sums(ma_context* ctx, const int32_t* keys, const double* values,
                                          uint32_t rows, uint32_t cardinality, relational::GroupReduceSlot* slots,
                                          const uint32_t* slice_counts, uint32_t slices, uint32_t rows_per_slice) {
    using namespace grouped_float;
    struct State {
        double acc;
        uint32_t start, next, head_end, head_offset, block_base;
    };
    UninitializedScratch<State> states(ctx, uint64_t(slices) * cardinality);
    State* const all = states.data();
    uint32_t total_blocks = 0, total_heads = 0;
    for (uint32_t k = 0; k < cardinality; ++k) {
        uint32_t start = 0;
        for (uint32_t slice = 0; slice < slices; ++slice) {
            State& state = all[uint64_t(slice) * cardinality + k];
            const auto count = slice_counts[uint64_t(slice) * cardinality + k];
            const auto head = start % 64 ? std::min(64 - start % 64, count) : 0;
            state.acc = -0.0;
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
    UninitializedScratch<double> partial_storage(ctx, total_blocks);
    UninitializedScratch<double> head_storage(ctx, total_heads);
    double* const partials = partial_storage.data();
    double* const heads = head_storage.data();
    std::atomic<bool> input_nan{false};
    const unsigned slice_workers = std::min<unsigned>(parallel::hardware_lanes(), std::max<uint32_t>(1u, slices));
    std::atomic<uint32_t> next_slice{0};
    parallel::run_lanes(slice_workers, [&](unsigned) {
        while (true) {
            if (input_nan.load(std::memory_order_relaxed)) return;
            const uint32_t slice = next_slice.fetch_add(1u, std::memory_order_relaxed);
            if (slice >= slices) return;
            State* const state = all + uint64_t(slice) * cardinality;
            const auto lo = uint64_t(rows_per_slice) * slice;
            const auto hi = std::min<uint64_t>(rows, lo + rows_per_slice);
            bool slice_nan = false;
            for (auto i = lo; i < hi; ++i) {
                const double value = values[i];
                // Classify input bits before arithmetic, including signaling NaNs.
                // Infinity cancellation in a valid sum is handled by finish().
                if ((std::bit_cast<uint64_t>(value) & 0x7fffffffffffffffull) > 0x7ff0000000000000ull) {
                    slice_nan = true;
                    break;
                }
                State& group = state[keys[i]];
                const uint32_t pos = group.next++;
                if (pos < group.head_end) {
                    heads[group.head_offset + (pos - group.start)] = value;
                } else {
                    const double s = group.acc + value;
                    if (((pos + 1u) & 63u) == 0u) {
                        partials[group.block_base + (pos >> 6)] = s;
                        group.acc = -0.0;
                    } else {
                        group.acc = s;
                    }
                }
            }
            if (slice_nan) {
                input_nan.store(true, std::memory_order_relaxed);
                return;
            }
            for (uint32_t k = 0; k < cardinality; ++k) {
                const State& group = state[k];
                if (group.next > group.head_end && (group.next & 63u) != 0u) {
                    partials[group.block_base + ((group.next - 1u) >> 6)] = group.acc;
                }
            }
        }
    });
    if (input_nan.load(std::memory_order_relaxed))
        throw Error(MA_ENOTSUP, "dense grouped reduction requires non-NaN float inputs");
    parallel::parallel_for(cardinality, 1, [&](unsigned, uint64_t begin, uint64_t end) {
        for (uint64_t k = begin; k < end; ++k) {
            if (!slots[k].count) continue;
            slots[k].first = ~slots[k].first;
            double* const sums = partials + all[k].block_base;
            for (uint32_t slice = 0; slice < slices; ++slice) {
                const State& state = all[uint64_t(slice) * cardinality + k];
                if (state.start == state.head_end) continue;
                double& block = sums[state.start >> 6];
                for (uint32_t pos = state.start; pos < state.head_end; ++pos)
                    block += heads[state.head_offset + (pos - state.start)];
            }
            slots[k].sum_v = finish(sums, slots[k].count);
        }
    });
}
} // namespace ma::detail
