#pragma once
// Private internal declarations shared among group-by, dense-reduce, layout,
// correlation, and top-k source files (avoids modifying shared headers).
#include "ma/detail/relational_group.hpp"
#include "ma/detail/storage.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#if defined(MA_ENABLE_METAL) && MA_ENABLE_METAL
#include "metal_device.hpp"
#endif

namespace ma::detail::gpu {

#if defined(MA_ENABLE_METAL) && MA_ENABLE_METAL
// Apple9+ (M3/M4) L2 handles replicated atomic tables up to 8 MiB comfortably;
// Apple7/8 (M1/M2) stay within 2 MiB for parity without L2 thrashing.
inline uint64_t gpu_atomic_table_budget_bytes() {
    static const uint64_t budget = []() -> uint64_t {
        const auto& dev = shared_device();
        if (dev && dev->device && dev->device->supportsFamily(MTL::GPUFamilyApple9)) {
            return 8ull << 20;
        }
        return 2ull << 20;
    }();
    return budget;
}

// 1-pass count + atomic-cursor scatter for order-invariant `median`-only
// grouped stats (skips radix sort; preserves exact representatives/offsets).
OrderedLayout ordered_layout_unordered(ma_context* ctx, const ma_fixed_width_view& a, const ma_fixed_width_view& b,
                                       const ma_fixed_width_view& v, uint32_t card0, uint32_t card1);

// GPU grouped top-2 positions with optional first-occurrence group ordering.
// Records `first_inv[code] = max(~row)` BEFORE null/NaN order filtering so
// groups whose earliest row has a null/NaN order value still keep exact rank.
ColumnPtr group_top2_positions_f64_ordered(ma_context* ctx, const ChunkedView& keys, const ChunkedView& values,
                                           uint32_t cardinality, bool first_order);

// Direct GPU hash/dense group sum supporting i8/i16/i32/i64 values inline
// (drops the intermediate `project_stages` i8/i16/i32 -> i64 widen pass).
std::pair<ColumnPtr, ColumnPtr> group_sum_i64_inline(ma_context* ctx, const ChunkedView& keys,
                                                     const ChunkedView& values, bool checked, bool drop_null_keys);

// Fused factorize -> CSR for general GPU group_aggregate (C2): retains
// `sorted_rows` from key sorting instead of running a second `coo_to_csr`
// radix sort. Aggregations execute in sorted `run_id` order (each segment's
// source rows are strictly ascending from stable LSD sort) and permute only
// the tiny `uniques`-element output when `MA_FACTORIZE_FIRST` is requested.
struct FactorizeCsrBuffers {
    BufferPtr seg_offsets;     // uint64[uniques + 1] in run_id order
    BufferPtr seg_positions;   // uint64[active_rows] ascending source row per run
    BufferPtr representatives; // uint64[uniques] source row of each run (first/min row)
    BufferPtr first_perm;      // optional uint64[uniques]: output_idx -> run_id (MA_FACTORIZE_FIRST)
    uint64_t uniques = 0;
    uint64_t active_rows = 0;
    bool all_singleton_identity = false; // true when uniques == count, missing == 0, order == FIRST
};

FactorizeCsrBuffers factorize_to_csr(ma_context* ctx, const std::vector<const ChunkedView*>& columns, uint64_t count,
                                     const ma_factorize_options& options, bool allow_singleton_identity = false);

// Shared state reused across multiple aggregations over the same CSR partition
// (caches gathered per-column payloads and shared segment block descriptors).
struct GroupAggCache {
    struct CachedColumn {
        const ChunkedView* col = nullptr;
        uint32_t byte_width = 0;
        bool has_validity = false;
        BufferPtr values;   // byte_width[active_rows] (for 1/2/4/8B fixed payloads)
        BufferPtr validity; // optional uint8[bitmap_bytes(active_rows)]
    };
    BufferPtr block_starts_64;
    BufferPtr block_counts_64;
    uint64_t total_blocks_64 = 0;
    uint32_t widest_block_64 = 0;
    bool has_blocks_64 = false;
    std::vector<CachedColumn> cols;
};

ColumnPtr eval_group_agg_gpu_cached(ma_context* ctx, const ChunkedView* col, std::shared_ptr<const Schema> out_schema,
                                    uint32_t op, bool checked, bool skip_nan, uint64_t source_rows,
                                    uint64_t num_groups, const ma_buffer* seg_offsets, const ma_buffer* seg_positions,
                                    uint64_t active_rows, GroupAggCache& cache);

// Direct multi-agg GPU hash aggregation (S2): supports single integer/code keys
// with up to 8 COUNT_ALL/COUNT_VALID/SUM(int)/MIN/MAX aggregations in 2 CBs
// (HLL sketch + single wait-free atomic_uint hash pass, G <= 2M). Returns nullopt
// to fall back seamlessly to factorize_to_csr when unsupported, high-cardinality,
// or under tight memory headroom.
struct HashMultiAggSpec {
    const ChunkedView* column = nullptr;
    std::shared_ptr<const Schema> out_schema;
    uint32_t op = 0; // MA_AGG_*
};
struct HashMultiResult {
    ColumnPtr key_col;
    std::vector<ColumnPtr> agg_cols;
    uint64_t num_groups = 0;
};
std::optional<HashMultiResult> try_group_hash_multi(ma_context* ctx, const ChunkedView& key_col,
                                                    const std::vector<HashMultiAggSpec>& aggs,
                                                    uint64_t rows, bool sorted_order, bool drop_null_keys,
                                                    bool checked_overflow, bool skip_nan);

// Permute `G`-row GPU columns by `uint64[G]` indices (used for tiny G-row
// `MA_FACTORIZE_FIRST` reorder after evaluating aggregations in `run_id` order).
std::vector<ColumnPtr> permute_group_columns_gpu(ma_context* ctx, const std::vector<ColumnPtr>& columns,
                                                 const ma_buffer* perm_u64, uint64_t num_groups);

#else
inline OrderedLayout ordered_layout_unordered(ma_context*, const ma_fixed_width_view&, const ma_fixed_width_view&,
                                              const ma_fixed_width_view&, uint32_t, uint32_t) {
    throw Error(MA_ENOTSUP, "GPU execution is disabled in this build");
}
inline ColumnPtr group_top2_positions_f64_ordered(ma_context*, const ChunkedView&, const ChunkedView&, uint32_t, bool) {
    throw Error(MA_ENOTSUP, "GPU execution is disabled in this build");
}
inline std::pair<ColumnPtr, ColumnPtr> group_sum_i64_inline(ma_context*, const ChunkedView&, const ChunkedView&, bool,
                                                            bool) {
    throw Error(MA_ENOTSUP, "GPU execution is disabled in this build");
}
struct FactorizeCsrBuffers {
    BufferPtr seg_offsets, seg_positions, representatives, first_perm;
    uint64_t uniques = 0, active_rows = 0;
    bool all_singleton_identity = false;
};
inline FactorizeCsrBuffers factorize_to_csr(ma_context*, const std::vector<const ChunkedView*>&, uint64_t,
                                            const ma_factorize_options&, bool = false) {
    throw Error(MA_ENOTSUP, "GPU execution is disabled in this build");
}
struct GroupAggCache {};
inline ColumnPtr eval_group_agg_gpu_cached(ma_context*, const ChunkedView*, std::shared_ptr<const Schema>, uint32_t,
                                           bool, bool, uint64_t, uint64_t, const ma_buffer*, const ma_buffer*, uint64_t,
                                           GroupAggCache&) {
    throw Error(MA_ENOTSUP, "GPU execution is disabled in this build");
}
struct HashMultiAggSpec {
    const ChunkedView* column = nullptr;
    std::shared_ptr<const Schema> out_schema;
    uint32_t op = 0;
};
struct HashMultiResult {
    ColumnPtr key_col;
    std::vector<ColumnPtr> agg_cols;
    uint64_t num_groups = 0;
};
inline std::optional<HashMultiResult> try_group_hash_multi(ma_context*, const ChunkedView&,
                                                           const std::vector<HashMultiAggSpec>&,
                                                           uint64_t, bool, bool, bool, bool) {
    return std::nullopt;
}
inline std::vector<ColumnPtr> permute_group_columns_gpu(ma_context*, const std::vector<ColumnPtr>&, const ma_buffer*,
                                                        uint64_t) {
    throw Error(MA_ENOTSUP, "GPU execution is disabled in this build");
}
#endif

} // namespace ma::detail::gpu
