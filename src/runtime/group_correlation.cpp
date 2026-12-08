#include "gpu_group_detail.hpp"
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
    uint32_t pad;
};
static_assert(sizeof(Slot) == 64);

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
    const uint32_t* raw_slots = nullptr;
    uint32_t slot_words = 16u;
    const uint32_t domain = k0.length ? card0 * card1 : 0;
    uint64_t observed = 0;
    if (domain) {
        const bool use_tg = domain <= MA_GROUP_CORR_TG_MAX_SLOTS;
        uint32_t replicas = 1u;
        const uint64_t full_grid = groups(k0.length, MA_GPU_THREADS);
        const uint64_t headroom = available_headroom_bytes(ctx);
        if (!use_tg && domain <= 65536u && k0.length >= uint64_t(domain) * 16) {
            const uint64_t rep_bytes = uint64_t(domain) * sizeof(Slot);
            const uint64_t hw_budget = gpu_atomic_table_budget_bytes();
            const uint64_t safe_budget = std::min(hw_budget, headroom / 4);
            const uint64_t max_r = std::min<uint64_t>({16u, safe_budget / rep_bytes, full_grid});
            replicas = static_cast<uint32_t>(std::max<uint64_t>(1u, max_r));
        }
        // Keep 64 B (16-word) cache-line-aligned slots normally; fall back to
        // compact 60 B (15-word) layout only when a tight context budget cannot
        // fit 64 B * domain (e.g. 65,536 * 64 = 4 MiB exact inside a 4 MiB cap).
        if (!use_tg && replicas == 1u && headroom < uint64_t(domain) * sizeof(Slot) + 65536u) {
            slot_words = 15u;
        }
        const uint64_t grid_groups = use_tg
            ? std::max<uint64_t>(1u, std::min<uint64_t>(groups(k0.length, MA_GPU_THREADS * 8), 2048u))
            : full_grid;
        const MAGroupCorrParams params{k0.length, element_offset(k0.values, ctx, k0.values_offset, k0.byte_width),
                                       element_offset(k1.values, ctx, k1.values_offset, 4),
                                       element_offset(x.values, ctx, x.values_offset, 4),
                                       element_offset(y.values, ctx, y.values_offset, 4),
                                       card0, card1, domain, replicas, static_cast<uint32_t>(grid_groups),
                                       slot_words};
        const uint64_t slot_bytes = uint64_t(slot_words) * sizeof(uint32_t);
        cells = scratch(ctx, uint64_t(replicas) * uint64_t(domain) * slot_bytes, Fill::device_zero);
        auto flag = scratch(ctx, sizeof(uint32_t), Fill::device_zero);
        Batch batch(ctx);
        const std::string kname = kernel(use_tg ? "ma_group_corr_tg_w" : "ma_group_corr_w", k0.byte_width);
        batch.dispatch(kname.c_str(), params,
                       {bind(k0.values, ctx), bind(k1.values, ctx), bind(x.values, ctx), bind(y.values, ctx),
                        bind_new(cells, ctx), bind_new(flag, ctx)},
                       grid_groups);
        if (replicas > 1u) {
            batch.dispatch("ma_group_corr_merge", params, {bind_new(cells, ctx)}, groups(domain, MA_GPU_THREADS));
        }
        batch.commit_and_wait();
        if (word(flag, ctx)) throw Error(MA_EINVAL, "group key outside declared domain");
        raw_slots = reinterpret_cast<const uint32_t*>(read(cells.get(), ctx).data);
        for (uint32_t key = 0; key < domain; ++key) {
            if (raw_slots[uint64_t(key) * slot_words] != 0u) ++observed;
        }
    }

    auto reps = allocate(ctx, observed * sizeof(uint32_t), Fill::unfilled);
    auto values = allocate(ctx, observed * sizeof(double), Fill::unfilled);
    UninitializedScratch<uint8_t> valid_flags(ctx, observed);
    auto* first = reinterpret_cast<uint32_t*>(mutable_data(reps.get()));
    auto* scores = reinterpret_cast<double*>(mutable_data(values.get()));
    uint64_t next = 0, nulls = 0;
    for (uint32_t key = 0; key < domain; ++key) {
        const uint32_t* s = raw_slots + uint64_t(key) * slot_words;
        if (!s[0]) continue;
        first[next] = ~s[1];
        const IntegerMoments moments{s[0], signed_sum(s + 2), signed_sum(s + 4),
                                     product_sum(s + 6), product_sum(s + 9), product_sum(s + 12)};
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
