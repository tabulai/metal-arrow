// A dense, 1-based customer key allows a count array to replace the left
// join. Both the order keys and the customer domain are checked on device.
#include "../kernels/customer_counts.h"
#include "../runtime/gpu_support.hpp"
#include "ma/detail/keys.hpp"

#include <cstring>

namespace ma::parquet_scan {
using namespace ma::detail;

static_assert(sizeof(MACustomerCountParams) == 8);

extern "C" ma_status metal_arrow_customer_counts(ma_context* ctx, const ma_table* orders,
                                                 const ma_table* customers, uint32_t* out, uint32_t capacity) {
    return api(ctx, [&] {
        const auto facts = table_data(orders, ctx);
        const auto keys = table_data(customers, ctx);
        if (!out || capacity != MA_CUSTOMER_BUCKETS || facts.columns.size() != 2 || keys.columns.size() != 1)
            throw Error(MA_EINVAL, "invalid customer count request");
        if (!facts.rows || !keys.rows) throw Error(MA_ENOTSUP, "empty customer count input");
        gpu::require_gpu(ctx, facts.rows);
        gpu::require_gpu(ctx, keys.rows);
        auto input = [&](const ChunkedView& col, const char* format) {
            if (col.schema->format != format || col.schema->dictionary || extension(*col.schema) ||
                col.chunks->size() != 1 || col.chunks->front()->null_count)
                throw Error(MA_ENOTSUP, "expected contiguous non-null customer count columns");
            const auto* buffer = col.chunks->front()->buffers.at(1).get();
            if (gpu::element_offset(buffer, ctx, 0, 1) != 0)
                throw Error(MA_ENOTSUP, "expected zero-offset customer count columns");
            return gpu::bind(buffer, ctx);
        };
        const auto fk = input(facts.columns[0], "l");
        const auto excluded = input(facts.columns[1], "b");
        const auto pk = input(keys.columns[0], "l");
        const MACustomerCountParams p{static_cast<uint32_t>(facts.rows), static_cast<uint32_t>(keys.rows)};
        auto counts = gpu::scratch(ctx, sizeof(uint32_t) * p.customers, Fill::zero);
        auto dist = gpu::scratch(ctx, sizeof(uint32_t) * capacity, Fill::zero);
        auto error = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        gpu::Batch batch(ctx);
        batch.dispatch("ma_customer_counts", p,
                       {fk, excluded, gpu::bind_new(counts, ctx), gpu::bind_new(error, ctx)},
                       gpu::groups(p.orders, MA_GPU_THREADS));
        batch.dispatch("ma_customer_distribution", p,
                       {pk, gpu::bind_new(counts, ctx), gpu::bind_new(dist, ctx), gpu::bind_new(error, ctx)},
                       gpu::groups(p.customers, MA_CUSTOMER_TILE));
        batch.commit_and_wait();
        if (gpu::word(error, ctx)) throw Error(MA_ENOTSUP, "customer keys or counts outside dense domain");
        std::memcpy(out, read(dist.get(), ctx).data, sizeof(uint32_t) * capacity);
        record_gpu(ctx, 1, 0, 0, 0);
    });
}
} // namespace ma::parquet_scan
