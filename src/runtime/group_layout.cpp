#include "gpu_group_detail.hpp"
#include "gpu_internal.hpp"
#include "ma/detail/relational_group.hpp"
#include "ma/detail/views.hpp"
#include "../kernels/group_layout.h"

#include <algorithm>
#include <bit>
#include <cstring>

namespace ma::detail::gpu {
namespace {
struct Slot {
    uint32_t first_inverse;
    uint32_t count;
};
static_assert(sizeof(Slot) == 8);
} // namespace

// Strictly stable layout preserving source order within every group (required
// for bit-exact sequential Kahan summation in std/var). Fuses pack+count and
// radix global histogram into CB1 and derives segment boundaries directly from
// per-key counts (eliminating ma_group_layout_starts and cutting 4 -> 2 CBs).
OrderedLayout ordered_layout(ma_context* ctx, const ma_fixed_width_view& a, const ma_fixed_width_view& b,
                             const ma_fixed_width_view& v, uint32_t card0, uint32_t card1) {
    const uint64_t rows = a.length;
    require_gpu(ctx, rows);
    if (!rows) {
        OrderedLayout empty{allocate(ctx, 0, Fill::zero), allocate(ctx, 8, Fill::zero), allocate(ctx, 0, Fill::zero)};
        record_gpu(ctx, 1, 0, 0, 0);
        return empty;
    }
    const uint64_t v_off = element_offset(v.values, ctx, v.values_offset, v.byte_width);
    const uint32_t domain = card0 * card1;
    const MAGroupLayoutParams p{rows, element_offset(a.values, ctx, a.values_offset, 4),
                                element_offset(b.values, ctx, b.values_offset, 4), v_off, card0, card1, domain, 0u};
    const uint64_t tiles = groups(rows, MA_GPU_THREADS);
    const uint32_t key_bits = std::max<uint32_t>(1u, static_cast<uint32_t>(std::bit_width(domain - 1u)));
    const uint32_t digits = (key_bits + 7u) / 8u;
    const uint64_t rtiles = groups(rows, MA_RADIX_TILE);
    const bool direct_radix = (v.byte_width == 4 || v.byte_width == 8);

    auto packed = scratch(ctx, rows * sizeof(uint32_t), Fill::device_unfilled);
    auto cells = scratch(ctx, uint64_t(domain) * sizeof(Slot), Fill::device_zero);
    BufferPtr histogram;
    MARadixParams rparams{};
    rparams.count = rows;
    rparams.key_offset = 0;
    rparams.value_offset = v_off;
    rparams.tiles = static_cast<uint32_t>(rtiles);
    rparams.shift = 0;
    rparams.key_bits = key_bits;
    rparams.digits = digits;
    rparams.iota_values = 0;
    rparams.flip = 0;
    {
        auto flag = scratch(ctx, sizeof(uint32_t), Fill::device_zero);
        BufferPtr hist_flag;
        if (direct_radix) {
            histogram = scratch(ctx, MA_RADIX_MAX_DIGITS * MA_RADIX_BUCKETS * sizeof(uint32_t), Fill::device_zero);
            hist_flag = scratch(ctx, sizeof(uint32_t), Fill::device_zero);
        }
        Batch batch(ctx);
        const char* pack_kernel = (domain <= MA_GROUP_LAYOUT_TG_COUNT_MAX)
            ? "ma_group_layout_pack_tg" : "ma_group_layout_pack";
        batch.dispatch(pack_kernel, p,
                       {bind(a.values, ctx), bind(b.values, ctx), bind_new(packed, ctx),
                        bind_new(cells, ctx), bind_new(flag, ctx)},
                       tiles);
        if (direct_radix) {
            encode_global_histograms(batch, bind_new(packed, ctx), sizeof(uint32_t), rparams,
                                     bind_new(histogram, ctx), bind_new(hist_flag, ctx));
        }
        batch.commit_and_wait();
        if (word(flag, ctx)) throw Error(MA_EINVAL, "group key outside declared domain");
    }

    const auto* slots = reinterpret_cast<const Slot*>(read(cells.get(), ctx).data);
    uint64_t observed = 0;
    for (uint32_t key = 0; key < domain; ++key) {
        if (slots[key].count) ++observed;
    }
    auto boundaries = allocate(ctx, (observed + 1) * sizeof(uint64_t), Fill::unfilled);
    auto representatives = allocate(ctx, observed * sizeof(uint32_t), Fill::unfilled);
    auto* starts = reinterpret_cast<uint64_t*>(mutable_data(boundaries.get()));
    auto* reps = reinterpret_cast<uint32_t*>(mutable_data(representatives.get()));
    uint64_t group = 0, running = 0;
    for (uint32_t key = 0; key < domain; ++key) {
        const uint32_t c = slots[key].count;
        if (!c) continue;
        starts[group] = running;
        reps[group++] = ~slots[key].first_inverse;
        running += c;
    }
    starts[group] = rows;
    cells.reset();

    if (!direct_radix) {
        ma_sort_pairs_result sorted{};
        const ma_fixed_width_view keys{sizeof(ma_fixed_width_view), MA_RUNTIME_ABI_VERSION, packed.get(), nullptr,
                                       0, 0, rows, sizeof(uint32_t), 0};
        sort_pairs(ctx, keys, &v, key_bits, sorted);
        BufferPtr sorted_keys(sorted.keys), ordered_values(sorted.values);
        return {std::move(ordered_values), std::move(boundaries), std::move(representatives)};
    }

    const auto pass_digits = radix_pass_digits(histogram, ctx, rows, digits);
    histogram.reset();
    const uint64_t val_bytes = rows * v.byte_width;
    auto ordered_values = allocate(ctx, val_bytes, Fill::device_unfilled);
    if (pass_digits.empty()) {
        packed.reset();
        Batch batch(ctx);
        const char* copy_kernel = (v.byte_width == 4) ? "ma_group_layout_copy_w4" : "ma_group_layout_copy_w8";
        batch.dispatch(copy_kernel, p, {bind(v.values, ctx), bind_new(ordered_values, ctx)}, tiles);
        batch.commit_and_wait();
    } else {
        auto target_keys = scratch(ctx, rows * sizeof(uint32_t), Fill::device_unfilled);
        BufferPtr scratch_keys, scratch_values;
        if (pass_digits.size() > 1) {
            scratch_keys = scratch(ctx, rows * sizeof(uint32_t), Fill::device_unfilled);
            scratch_values = scratch(ctx, val_bytes, Fill::device_unfilled);
        }
        const MAScanParams scan = radix_offset_scan(rtiles);
        auto counts = scratch(ctx, scan.count * sizeof(uint64_t), Fill::device_unfilled);
        auto sums = scratch(ctx, (scan.tiles + 1) * sizeof(uint64_t), Fill::device_unfilled);
        auto scan_flags = scratch(ctx, sizeof(uint32_t), Fill::device_zero);
        Batch batch(ctx);
        RadixBuffers rb{bind_new(packed, ctx), bind(v.values, ctx),
                        target_keys.get(), ordered_values.get(),
                        scratch_keys ? scratch_keys.get() : nullptr,
                        scratch_values ? scratch_values.get() : nullptr,
                        bind_new(counts, ctx), bind_new(sums, ctx), bind_new(scan_flags, ctx)};
        encode_radix_passes(batch, ctx, rparams, sizeof(uint32_t), static_cast<uint32_t>(v.byte_width),
                            pass_digits, rb);
        batch.commit_and_wait();
    }
    record_gpu(ctx, 1, 0, 0, 0);
    return {std::move(ordered_values), std::move(boundaries), std::move(representatives)};
}

// 1-pass count + atomic-cursor scatter for order-invariant `median`-only stats.
// Drops packed[N] and the full multi-pass radix sort completely (2 dispatches).
OrderedLayout ordered_layout_unordered(ma_context* ctx, const ma_fixed_width_view& a, const ma_fixed_width_view& b,
                                       const ma_fixed_width_view& v, uint32_t card0, uint32_t card1) {
    if (v.byte_width != 4 && v.byte_width != 8) {
        return ordered_layout(ctx, a, b, v, card0, card1);
    }
    const uint64_t rows = a.length;
    require_gpu(ctx, rows);
    if (!rows) {
        OrderedLayout empty{allocate(ctx, 0, Fill::zero), allocate(ctx, 8, Fill::zero), allocate(ctx, 0, Fill::zero)};
        record_gpu(ctx, 1, 0, 0, 0);
        return empty;
    }
    const uint64_t v_off = element_offset(v.values, ctx, v.values_offset, v.byte_width);
    const uint32_t domain = card0 * card1;
    const MAGroupLayoutParams p{rows, element_offset(a.values, ctx, a.values_offset, 4),
                                element_offset(b.values, ctx, b.values_offset, 4), v_off, card0, card1, domain, 0u};
    const uint64_t tiles = groups(rows, MA_GPU_THREADS);

    auto cells = scratch(ctx, uint64_t(domain) * sizeof(Slot), Fill::device_zero);
    {
        auto flag = scratch(ctx, sizeof(uint32_t), Fill::device_zero);
        Batch batch(ctx);
        const char* count_kernel = (domain <= MA_GROUP_LAYOUT_TG_COUNT_MAX)
            ? "ma_group_layout_count_tg" : "ma_group_layout_count";
        batch.dispatch(count_kernel, p,
                       {bind(a.values, ctx), bind(b.values, ctx), bind_new(cells, ctx), bind_new(flag, ctx)},
                       tiles);
        batch.commit_and_wait();
        if (word(flag, ctx)) throw Error(MA_EINVAL, "group key outside declared domain");
    }

    const auto* slots = reinterpret_cast<const Slot*>(read(cells.get(), ctx).data);
    uint64_t observed = 0;
    for (uint32_t key = 0; key < domain; ++key) {
        if (slots[key].count) ++observed;
    }
    auto boundaries = allocate(ctx, (observed + 1) * sizeof(uint64_t), Fill::unfilled);
    auto representatives = allocate(ctx, observed * sizeof(uint32_t), Fill::unfilled);
    auto ordered_values = allocate(ctx, rows * v.byte_width, Fill::device_unfilled);

    auto* starts = reinterpret_cast<uint64_t*>(mutable_data(boundaries.get()));
    auto* reps = reinterpret_cast<uint32_t*>(mutable_data(representatives.get()));
    if (observed == 1) {
        for (uint32_t key = 0; key < domain; ++key) {
            if (!slots[key].count) continue;
            starts[0] = 0;
            reps[0] = ~slots[key].first_inverse;
            break;
        }
        starts[1] = rows;
        cells.reset();
        Batch batch(ctx);
        const char* copy_kernel = (v.byte_width == 4) ? "ma_group_layout_copy_w4" : "ma_group_layout_copy_w8";
        batch.dispatch(copy_kernel, p, {bind(v.values, ctx), bind_new(ordered_values, ctx)}, tiles);
        batch.commit_and_wait();
        record_gpu(ctx, 1, 0, 0, 0);
        return {std::move(ordered_values), std::move(boundaries), std::move(representatives)};
    }

    auto cursors = allocate_scratch(ctx, uint64_t(domain) * sizeof(uint32_t), Fill::unfilled);
    auto* cursor_ptr = reinterpret_cast<uint32_t*>(mutable_data(cursors.get()));
    uint64_t group = 0, running = 0;
    for (uint32_t key = 0; key < domain; ++key) {
        const uint32_t c = slots[key].count;
        cursor_ptr[key] = static_cast<uint32_t>(running);
        if (!c) continue;
        starts[group] = running;
        reps[group++] = ~slots[key].first_inverse;
        running += c;
    }
    starts[group] = rows;
    cells.reset();

    {
        Batch batch(ctx);
        const bool use_tg = domain <= MA_GROUP_LAYOUT_TG_SCATTER_MAX;
        const char* scatter_kernel = (v.byte_width == 4)
            ? (use_tg ? "ma_group_layout_scatter_tg_w4" : "ma_group_layout_scatter_w4")
            : (use_tg ? "ma_group_layout_scatter_tg_w8" : "ma_group_layout_scatter_w8");
        batch.dispatch(scatter_kernel, p,
                       {bind(a.values, ctx), bind(b.values, ctx), bind(v.values, ctx),
                        bind_new(cursors, ctx), bind_new(ordered_values, ctx)},
                       tiles);
        batch.commit_and_wait();
    }
    record_gpu(ctx, 1, 0, 0, 0);
    return {std::move(ordered_values), std::move(boundaries), std::move(representatives)};
}
} // namespace ma::detail::gpu
