// Exact fixed-point sales reductions. Projected columns are supplied in
// the order defined in price_totals.h.
#include "../kernels/price_totals.h"
#include "../runtime/gpu_support.hpp"
#include "ma/detail/keys.hpp"

#include <array>
#include <string_view>

namespace ma::parquet_scan {
using namespace ma::detail;

static_assert(sizeof(MAPriceParams) == 8 && sizeof(MAPriceTotal) == 40);
static_assert(sizeof(MADiscountParams) == 24 && sizeof(MADiscountTotal) == 16);
static_assert(MA_DISCOUNT_ROUNDS == 16 && MA_GPU_SIMD_WIDTH == 32);

namespace {
std::vector<gpu::Binding> price_bindings(ma_context* ctx, const TableView& src, std::string_view formats) {
    if (src.columns.size() != formats.size() || !src.rows)
        throw Error(MA_ENOTSUP, "unexpected price input shape");
    gpu::require_gpu(ctx, src.rows);
    std::vector<gpu::Binding> bindings;
    for (size_t i = 0; i < src.columns.size(); ++i) {
        const auto& col = src.columns[i];
        if (col.schema->format != formats.substr(i, 1) || col.schema->dictionary ||
            extension(*col.schema) || col.chunks->size() != 1 || col.chunks->front()->null_count)
            throw Error(MA_ENOTSUP, "expected contiguous non-null integer columns");
        const auto* buf = col.chunks->front()->buffers.at(1).get();
        if (gpu::element_offset(buf, ctx, 0, col.schema->layout.byte_width) != 0)
            throw Error(MA_ENOTSUP, "expected zero-offset price columns");
        bindings.push_back(gpu::bind(buf, ctx));
    }
    return bindings;
}
} // namespace

extern "C" ma_status metal_arrow_price_totals(ma_context* ctx, const ma_table* table, int32_t cutoff,
                                             int64_t* out, uint32_t capacity) {
    return api(ctx, [&] {
        const auto src = table_data(table, ctx);
        constexpr size_t measures = 6;
        if (!out || capacity != measures * MA_PRICE_CATEGORIES || src.columns.size() != 7)
            throw Error(MA_EINVAL, "invalid price total request");
        auto bindings = price_bindings(ctx, src, "iiillll");
        const uint64_t groups = gpu::groups(src.rows, MA_GPU_THREADS * MA_PRICE_ROUNDS);
        const uint64_t buckets = groups * MA_GPU_SIMD_GROUPS * MA_PRICE_CATEGORIES;
        auto parts = gpu::scratch(ctx, buckets * sizeof(MAPriceTotal), Fill::unfilled);
        auto error = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        bindings.push_back(gpu::bind_new(parts, ctx));
        bindings.push_back(gpu::bind_new(error, ctx));
        const MAPriceParams params{static_cast<uint32_t>(src.rows), static_cast<uint32_t>(cutoff)};
        gpu::Batch batch(ctx);
        batch.dispatch("ma_price_totals", params, bindings, groups);
        batch.commit_and_wait();
        if (gpu::word(error, ctx)) throw Error(MA_ENOTSUP, "price data outside fast path bounds");

        const auto* records = reinterpret_cast<const MAPriceTotal*>(read(parts.get(), ctx).data);
        // The per-SIMD subtotals are exact. The final charge can exceed
        // 64 bits even if every row was within range.
        std::array<std::array<__uint128_t, measures>, MA_PRICE_CATEGORIES> totals{};
        for (uint64_t i = 0; i < buckets; ++i) {
            auto& sum = totals[i % MA_PRICE_CATEGORIES];
            const auto& r = records[i];
            sum[0] += r.units;
            sum[1] += r.price;
            sum[2] += r.discounted;
            sum[3] += r.charge;
            sum[4] += r.discount;
            sum[5] += r.count;
        }
        for (const auto& sums : totals)
            for (const auto value : sums) {
                if (value > INT64_MAX) throw Error(MA_EOVERFLOW, "price total exceeds int64");
                *out++ = static_cast<int64_t>(value);
            }
        record_gpu(ctx, 1, 0, 0, 0);
    });
}

extern "C" ma_status metal_arrow_discount_total(ma_context* ctx, const ma_table* table,
                                               int32_t first_day, int32_t end_day, int32_t min_rate,
                                               int32_t max_rate, int32_t units_limit,
                                               int64_t* revenue, uint32_t* count) {
    return api(ctx, [&] {
        if (!revenue || !count) throw Error(MA_EINVAL, "missing discount result");
        if (min_rate < 0 || max_rate > UINT16_MAX || min_rate > max_rate)
            throw Error(MA_ENOTSUP, "discount interval outside fast path bounds");
        const auto src = table_data(table, ctx);
        auto bindings = price_bindings(ctx, src, "illl");
        const auto groups = gpu::groups(src.rows, MA_GPU_THREADS * MA_DISCOUNT_ROUNDS);
        const auto buckets = groups * MA_GPU_SIMD_GROUPS;
        auto parts = gpu::scratch(ctx, buckets * sizeof(MADiscountTotal), Fill::unfilled);
        bindings.push_back(gpu::bind_new(parts, ctx));
        const MADiscountParams params{static_cast<uint32_t>(src.rows), static_cast<uint32_t>(first_day),
                                      static_cast<uint32_t>(end_day), static_cast<uint32_t>(min_rate),
                                      static_cast<uint32_t>(max_rate), static_cast<uint32_t>(units_limit)};
        gpu::Batch batch(ctx);
        batch.dispatch("ma_discount_total", params, bindings, groups);
        batch.commit_and_wait();

        const auto* records = reinterpret_cast<const MADiscountTotal*>(read(parts.get(), ctx).data);
        __uint128_t total = 0;
        uint32_t selected = 0;
        for (uint64_t i = 0; i < buckets; ++i) {
            if (records[i].invalid) throw Error(MA_ENOTSUP, "price outside fast path bounds");
            total += records[i].revenue;
            selected += records[i].count;
        }
        if (total > INT64_MAX) throw Error(MA_EOVERFLOW, "discount total exceeds int64");
        *revenue = static_cast<int64_t>(total);
        *count = selected;
        record_gpu(ctx, 1, 0, 0, 0);
    });
}
} // namespace ma::parquet_scan
