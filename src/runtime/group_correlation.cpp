#include "ma/detail/views.hpp"

#ifdef MA_ENABLE_METAL
#include "ma/detail/correlation.hpp"
#include "gpu_support.hpp"
#include "../kernels/group_correlation.h"

#include <algorithm>
#include <bit>

namespace ma::detail::gpu {
namespace {
struct Slot {
    uint32_t count, first_inverse;
    uint32_t sx[2], sy[2], xx[3], yy[3], xy[3];
};
static_assert(sizeof(Slot) == 60);

int64_t signed_sum(const uint32_t* limbs) {
    return std::bit_cast<int64_t>((uint64_t(limbs[1]) << 32) | limbs[0]);
}

__int128 product_sum(const uint32_t* limbs) {
    const uint64_t low = (uint64_t(limbs[1]) << 32) | limbs[0];
    const auto top = std::bit_cast<int32_t>(limbs[2]);
    return __int128(top) * (__int128{1} << 64) + low;
}

void correlate(ma_context* ctx, const ma_fixed_width_view& k0, const ma_fixed_width_view& k1,
               const ma_fixed_width_view& x, const ma_fixed_width_view& y, uint32_t card0, uint32_t card1,
               ma_buffer** first_rows, ma_fixed_width_result* result) {
    require_gpu(ctx, k0.length);
    BufferPtr cells;
    const Slot* slots = nullptr;
    const uint32_t domain = k0.length ? card0 * card1 : 0;
    uint64_t observed = 0;
    if (domain) {
        const MAGroupCorrParams params{k0.length, element_offset(k0.values, ctx, k0.values_offset, k0.byte_width),
            element_offset(k1.values, ctx, k1.values_offset, 4), element_offset(x.values, ctx, x.values_offset, 4),
            element_offset(y.values, ctx, y.values_offset, 4), card0, card1};
        cells = allocate(ctx, uint64_t(domain) * sizeof(Slot), Fill::zero);
        auto flag = allocate(ctx, sizeof(uint32_t), Fill::zero);
        Batch batch(ctx);
        batch.dispatch(kernel("ma_group_corr_w", k0.byte_width).c_str(), params, {bind(k0.values, ctx),
                       bind(k1.values, ctx), bind(x.values, ctx), bind(y.values, ctx), bind_new(cells, ctx),
                       bind_new(flag, ctx)}, groups(k0.length, MA_GPU_THREADS));
        batch.commit_and_wait();
        if (word(flag, ctx)) throw Error(MA_EINVAL, "group key outside declared domain");
        slots = reinterpret_cast<const Slot*>(read(cells.get(), ctx).data);
        observed = static_cast<uint64_t>(std::count_if(slots, slots + domain, [](const Slot& s) { return s.count; }));
    }

    auto reps = allocate(ctx, observed * sizeof(uint32_t), Fill::unfilled);
    auto values = allocate(ctx, observed * sizeof(double), Fill::unfilled);
    auto* first = reinterpret_cast<uint32_t*>(mutable_data(reps.get()));
    auto* scores = reinterpret_cast<double*>(mutable_data(values.get()));
    uint64_t next = 0, nulls = 0;
    for (uint32_t key = 0; key < domain; ++key) {
        const auto& slot = slots[key];
        if (!slot.count) continue;
        first[next] = ~slot.first_inverse;
        const IntegerMoments moments{slot.count, signed_sum(slot.sx), signed_sum(slot.sy),
                                     product_sum(slot.xx), product_sum(slot.yy), product_sum(slot.xy)};
        scores[next] = moments.squared_correlation();
        nulls += scores[next] < 0;
        ++next;
    }
    cells.reset();
    BufferPtr validity;
    if (nulls) {
        validity = allocate(ctx, cpu::bitmap_bytes(observed), Fill::zero);
        auto* bits = mutable_data(validity.get());
        for (uint64_t i = 0; i < observed; ++i) {
            if (scores[i] < 0) scores[i] = 0;
            else cpu::set_bit(bits, i);
        }
    }
    *first_rows = reps.release();
    *result = {values.release(), validity.release(), observed, nulls};
    record_gpu(ctx, 1, 0, 0, 0);
}
} // namespace
} // namespace ma::detail::gpu
#endif

extern "C" ma_status ma_group_corr_squared_i32(ma_context* ctx, const ma_fixed_width_view* k0,
                                               const ma_fixed_width_view* k1, const ma_fixed_width_view* x,
                                               const ma_fixed_width_view* y, uint32_t card0, uint32_t card1,
                                               ma_execution mode, ma_buffer** first, ma_fixed_width_result* r2) {
    using namespace ma::detail;
    return api(ctx, [&] {
        const auto a = reinterpret_cast<uintptr_t>(first), b = reinterpret_cast<uintptr_t>(r2);
        if (!first || !r2 || (a < b ? b - a < sizeof(*first) : a - b < sizeof(*r2)))
            throw Error(MA_EINVAL, "require two disjoint grouped correlation outputs");
        const bool gpu = cpu::gpu_route(mode);
        for (const auto* view : {k0, k1, x, y}) {
            cpu::validate(ctx, view, false);
            if (view->validity) throw Error(MA_ENOTSUP, "grouped correlation requires all-valid inputs");
        }
        if ((k0->byte_width != 1 && k0->byte_width != 2 && k0->byte_width != 4) ||
            k1->byte_width != 4 || x->byte_width != 4 || y->byte_width != 4 ||
            k1->length != k0->length || x->length != k0->length || y->length != k0->length)
            throw Error(MA_EINVAL, "grouped correlation inputs have inconsistent widths or lengths");
        if (!card0 || !card1 || uint64_t(card0) * card1 > (1u << 20) || k0->length > UINT32_MAX)
            throw Error(MA_ENOTSUP, "grouped correlation exceeds its supported domain or row count");
        if (!gpu) throw Error(MA_ENOTSUP, "grouped correlation requires forced GPU execution");
#ifdef MA_ENABLE_METAL
        gpu::correlate(ctx, *k0, *k1, *x, *y, card0, card1, first, r2);
#else
        throw Error(MA_ENOTSUP, "GPU execution is disabled in this build");
#endif
    });
}
