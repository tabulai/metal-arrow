#include "ma/detail/views.hpp"

#ifdef MA_ENABLE_METAL
#include "gpu_internal.hpp"
#include "../kernels/group_layout.h"

#include <algorithm>
#include <bit>

namespace ma::detail::gpu {
namespace {
struct Slot { uint32_t first_inverse, start; };
static_assert(sizeof(Slot) == 8);

struct Layout { BufferPtr values, offsets, representatives; };

Layout ordered_layout(ma_context* ctx, const ma_fixed_width_view& a, const ma_fixed_width_view& b,
                      const ma_fixed_width_view& v, uint32_t card0, uint32_t card1) {
    const uint64_t rows = a.length;
    require_gpu(ctx, rows);
    if (!rows) {
        Layout empty{allocate(ctx, 0, Fill::zero), allocate(ctx, 8, Fill::zero), allocate(ctx, 0, Fill::zero)};
        record_gpu(ctx, 1, 0, 0, 0);
        return empty;
    }
    const MAGroupLayoutParams p{rows, element_offset(a.values, ctx, a.values_offset, 4),
                                element_offset(b.values, ctx, b.values_offset, 4), card0, card1};
    // Check the payload's alignment before launching work on the keys.
    element_offset(v.values, ctx, v.values_offset, v.byte_width);
    const uint32_t domain = card0 * card1;
    const uint64_t tiles = groups(rows, MA_GPU_THREADS);
    auto packed = allocate(ctx, rows * sizeof(uint32_t), Fill::unfilled);
    auto cells = allocate(ctx, uint64_t(domain) * sizeof(Slot), Fill::zero);
    {
        auto flag = allocate(ctx, sizeof(uint32_t), Fill::zero);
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
    // The existing stable radix carries the payload bits through every pass.
    // This logical GPU operation supplies the operation count for the layout;
    // command and dispatch counters already include our own two batches.
    sort_pairs(ctx, keys, &v, std::max<uint32_t>(1, std::bit_width(domain - 1)), sorted);
    BufferPtr sorted_keys(sorted.keys), ordered_values(sorted.values);
    packed.reset();
    {
        Batch batch(ctx);
        batch.dispatch("ma_group_layout_starts", p, {bind_new(sorted_keys, ctx), bind_new(cells, ctx)}, tiles);
        batch.commit_and_wait();
    }
    // Only the bounded domain is read on the CPU. One GPU thread wrote the
    // unique boundary for each observed tuple; no full-size row array crosses.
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
} // namespace
} // namespace ma::detail::gpu
#endif

extern "C" ma_status ma_group_layout_codes2(ma_context* ctx, const ma_fixed_width_view* key0,
                                            const ma_fixed_width_view* key1, const ma_fixed_width_view* values,
                                            uint32_t card0, uint32_t card1, ma_execution mode,
                                            ma_buffer** ordered, ma_buffer** offsets, ma_buffer** first) {
    using namespace ma::detail;
    return api(ctx, [&] {
        if (!ordered || !offsets || !first || ordered == offsets || ordered == first || offsets == first)
            throw Error(MA_EINVAL, "require three distinct group layout outputs");
        const bool gpu = cpu::gpu_route(mode);
        for (const auto* input : {key0, key1, values}) {
            cpu::validate(ctx, input, false);
            if (input->validity) throw Error(MA_ENOTSUP, "group layout requires all-valid views");
        }
        if (key0->byte_width != 4 || key1->byte_width != 4 || (values->byte_width != 4 && values->byte_width != 8) ||
            key0->length != key1->length || key0->length != values->length)
            throw Error(MA_EINVAL, "group layout inputs have inconsistent widths or lengths");
        if (!card0 || !card1 || uint64_t(card0) * card1 > (1u << 20) || key0->length > UINT32_MAX)
            throw Error(MA_ENOTSUP, "group layout exceeds its supported domain or row count");
        if (!gpu) throw Error(MA_ENOTSUP, "group layout requires forced GPU execution");
#ifdef MA_ENABLE_METAL
        auto output = gpu::ordered_layout(ctx, *key0, *key1, *values, card0, card1);
        *ordered = output.values.release();
        *offsets = output.offsets.release();
        *first = output.representatives.release();
#else
        throw Error(MA_ENOTSUP, "GPU execution is disabled in this build");
#endif
    });
}
