#include "gpu_support.hpp"
#include "ma/detail/correlation.hpp"
#include "ma/detail/relational_group.hpp"
#include "ma/detail/sort.hpp"
#include "ma/detail/views.hpp"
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
} // namespace

void correlate(ma_context* ctx, const ma_fixed_width_view& k0, const ma_fixed_width_view& k1,
               const ma_fixed_width_view& x, const ma_fixed_width_view& y, uint32_t card0, uint32_t card1,
               uint32_t op, BufferPtr& first_rows, ma_fixed_width_result& result) {
    require_gpu(ctx, k0.length);
    BufferPtr cells;
    const Slot* slots = nullptr;
    const uint32_t domain = k0.length ? card0 * card1 : 0;
    uint64_t observed = 0;
    if (domain) {
        const MAGroupCorrParams params{k0.length, element_offset(k0.values, ctx, k0.values_offset, k0.byte_width),
            element_offset(k1.values, ctx, k1.values_offset, 4), element_offset(x.values, ctx, x.values_offset, 4),
            element_offset(y.values, ctx, y.values_offset, 4), card0, card1};
        cells = scratch(ctx, uint64_t(domain) * sizeof(Slot), Fill::device_zero);
        auto flag = scratch(ctx, sizeof(uint32_t), Fill::device_zero);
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
    Scratch<uint8_t> valid_flags(ctx, observed);
    auto* first = reinterpret_cast<uint32_t*>(mutable_data(reps.get()));
    auto* scores = reinterpret_cast<double*>(mutable_data(values.get()));
    uint64_t next = 0, nulls = 0;
    for (uint32_t key = 0; key < domain; ++key) {
        const auto& slot = slots[key];
        if (!slot.count) continue;
        first[next] = ~slot.first_inverse;
        const IntegerMoments moments{slot.count, signed_sum(slot.sx), signed_sum(slot.sy),
                                     product_sum(slot.xx), product_sum(slot.yy), product_sum(slot.xy)};
        const auto eval = moments.evaluate(op);
        valid_flags.data()[next] = eval.has_value();
        scores[next] = eval.value_or(0.);
        nulls += !eval.has_value();
        ++next;
    }
    cells.reset();
    BufferPtr validity;
    if (nulls) {
        validity = allocate(ctx, cpu::bitmap_bytes(observed), Fill::zero);
        auto* bits = mutable_data(validity.get());
        for (uint64_t i = 0; i < observed; ++i) {
            if (valid_flags.data()[i]) cpu::set_bit(bits, i);
        }
    }
    first_rows = std::move(reps);
    result = {values.release(), validity.release(), observed, nulls};
    record_gpu(ctx, 1, 0, 0, 0);
}
} // namespace ma::detail::gpu
