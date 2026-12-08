#include "gpu_group_detail.hpp"
#include "gpu_internal.hpp"
#include "gpu_scan_u32.hpp"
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

    auto packed = scratch(ctx, rows * sizeof(uint32_t), Fill::scratch_uninitialized);
    auto cells = scratch(ctx, uint64_t(domain) * sizeof(Slot), Fill::device_zero);
    const MAScanParams rscan = radix_offset_scan(rtiles);
    BufferPtr histogram, counts;
    MARadixExtParams ext_params{};
    ext_params.count = rows;
    ext_params.key_offset = 0;
    ext_params.value_offset = v_off;
    ext_params.flip_mask = 0ull;
    ext_params.tiles = static_cast<uint32_t>(rtiles);
    ext_params.shift = 0;
    ext_params.key_bits = key_bits;
    ext_params.digits = digits;
    ext_params.flags = 0u;
    bool has_tile_d0 = false;
    {
        auto flag = scratch(ctx, sizeof(uint32_t), Fill::device_zero);
        BufferPtr hist_flag;
        if (direct_radix) {
            histogram = scratch(ctx, digits * MA_RADIX_BUCKETS * sizeof(uint32_t), Fill::device_zero);
            hist_flag = scratch(ctx, sizeof(uint32_t), Fill::device_zero);
            try {
                counts = scratch(ctx, rscan.count * sizeof(uint32_t), Fill::scratch_uninitialized);
                has_tile_d0 = true;
            } catch (const Error& err) {
                if (err.status != MA_EOOM) throw;
            }
        }
        Batch batch(ctx);
        const char* pack_kernel = (domain <= MA_GROUP_LAYOUT_TG_COUNT_MAX)
            ? "ma_group_layout_pack_tg" : "ma_group_layout_pack";
        batch.dispatch(pack_kernel, p,
                       {bind(a.values, ctx), bind(b.values, ctx), bind_new(packed, ctx),
                        bind_new(cells, ctx), bind_new(flag, ctx)},
                       tiles);
        if (direct_radix) {
            const Binding d0_bind = has_tile_d0 ? bind_new(counts, ctx) : Binding{};
            encode_global_histograms_ext(batch, bind_new(packed, ctx), sizeof(uint32_t), ext_params,
                                         bind_new(histogram, ctx), bind_new(hist_flag, ctx),
                                         has_tile_d0 ? &d0_bind : nullptr);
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
        counts.reset();
        Batch batch(ctx);
        const char* copy_kernel = (v.byte_width == 4) ? "ma_group_layout_copy_w4" : "ma_group_layout_copy_w8";
        batch.dispatch(copy_kernel, p, {bind(v.values, ctx), bind_new(ordered_values, ctx)}, tiles);
        batch.commit_and_wait();
    } else {
        BufferPtr target_keys, scratch_keys, scratch_values;
        if (pass_digits.size() > 2) {
            target_keys = scratch(ctx, rows * sizeof(uint32_t), Fill::scratch_uninitialized);
        }
        if (pass_digits.size() > 1) {
            scratch_keys = scratch(ctx, rows * sizeof(uint32_t), Fill::scratch_uninitialized);
            scratch_values = scratch(ctx, val_bytes, Fill::scratch_uninitialized);
        }
        if (!counts) counts = scratch(ctx, rscan.count * sizeof(uint32_t), Fill::scratch_uninitialized);
        auto sums = scratch(ctx, (rscan.tiles + 1) * sizeof(uint32_t), Fill::scratch_uninitialized);
        auto scan_flags = scratch(ctx, sizeof(uint32_t), Fill::device_zero);
        Batch batch(ctx);
        RadixExtBuffers rb{bind_new(packed, ctx), bind(v.values, ctx),
                           target_keys.get(), ordered_values.get(),
                           scratch_keys.get(), scratch_values.get(),
                           bind_new(counts, ctx), bind_new(sums, ctx), bind_new(scan_flags, ctx),
                           false, false, has_tile_d0};
        encode_radix_passes_u32(batch, ctx, ext_params, sizeof(uint32_t), static_cast<uint32_t>(v.byte_width),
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
