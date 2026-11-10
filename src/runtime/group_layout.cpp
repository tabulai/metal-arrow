#include "gpu_internal.hpp"
#include "ma/detail/relational_group.hpp"
#include "ma/detail/views.hpp"
#include "../kernels/group_layout.h"

#include <algorithm>
#include <bit>

namespace ma::detail::gpu {
namespace {
struct Slot { uint32_t first_inverse, start; };
static_assert(sizeof(Slot) == 8);
} // namespace

OrderedLayout ordered_layout(ma_context* ctx, const ma_fixed_width_view& a, const ma_fixed_width_view& b,
                             const ma_fixed_width_view& v, uint32_t card0, uint32_t card1) {
    const uint64_t rows = a.length;
    require_gpu(ctx, rows);
    if (!rows) {
        OrderedLayout empty{allocate(ctx, 0, Fill::zero), allocate(ctx, 8, Fill::zero), allocate(ctx, 0, Fill::zero)};
        record_gpu(ctx, 1, 0, 0, 0);
        return empty;
    }
    const MAGroupLayoutParams p{rows, element_offset(a.values, ctx, a.values_offset, 4),
                                element_offset(b.values, ctx, b.values_offset, 4), card0, card1};
    // Check the payload's alignment before launching work on the keys.
    element_offset(v.values, ctx, v.values_offset, v.byte_width);
    const uint32_t domain = card0 * card1;
    const uint64_t tiles = groups(rows, MA_GPU_THREADS);
    auto packed = scratch(ctx, rows * sizeof(uint32_t), Fill::device_unfilled);
    auto cells = scratch(ctx, uint64_t(domain) * sizeof(Slot), Fill::device_zero);
    {
        auto flag = scratch(ctx, sizeof(uint32_t), Fill::device_zero);
        Batch batch(ctx);
        batch.dispatch("ma_group_layout_pack", p, {bind(a.values, ctx), bind(b.values, ctx), bind_new(packed, ctx),
                       bind_new(cells, ctx), bind_new(flag, ctx)}, tiles);
        batch.commit_and_wait();
        if (word(flag, ctx)) throw Error(MA_EINVAL, "group key outside declared domain");
    }

    const auto* slots = reinterpret_cast<const Slot*>(read(cells.get(), ctx).data);
    const auto observed = static_cast<uint64_t>(std::count_if(slots, slots + domain,
                                             [](const Slot& slot) { return slot.first_inverse != 0; }));
    auto boundaries = allocate(ctx, (observed + 1) * sizeof(uint64_t), Fill::unfilled);
    auto representatives = allocate(ctx, observed * sizeof(uint32_t), Fill::unfilled);
    ma_sort_pairs_result sorted{};
    const ma_fixed_width_view keys{sizeof(ma_fixed_width_view), MA_RUNTIME_ABI_VERSION, packed.get(), nullptr,
                                   0, 0, rows, sizeof(uint32_t), 0};
    sort_pairs(ctx, keys, &v, std::max<uint32_t>(1, std::bit_width(domain - 1)), sorted);
    BufferPtr sorted_keys(sorted.keys), ordered_values(sorted.values);
    packed.reset();
    {
        Batch batch(ctx);
        batch.dispatch("ma_group_layout_starts", p, {bind_new(sorted_keys, ctx), bind_new(cells, ctx)}, tiles);
        batch.commit_and_wait();
    }
    auto* starts = reinterpret_cast<uint64_t*>(mutable_data(boundaries.get()));
    auto* reps = reinterpret_cast<uint32_t*>(mutable_data(representatives.get()));
    uint64_t group = 0;
    for (uint32_t key = 0; key < domain; ++key) {
        if (!slots[key].first_inverse) continue;
        starts[group] = slots[key].start;
        reps[group++] = ~slots[key].first_inverse;
    }
    starts[group] = rows;
    return {std::move(ordered_values), std::move(boundaries), std::move(representatives)};
}
} // namespace ma::detail::gpu
