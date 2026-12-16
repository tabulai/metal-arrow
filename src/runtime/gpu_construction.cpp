#include "gpu_scan_u32.hpp"
#include "ma/detail/views.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <string>
#include <vector>

// Forced-GPU construction and segment routes (ADR 0006). Each runs its data
// checks on the GPU, reads their flags after completion, and only then
// reserves outputs, so rejections, statuses and messages match the native CPU
// routes. Scratch is Metal storage charged to the context while the call runs.
namespace ma::detail::gpu {
using cpu::multiply;

namespace {
uint64_t expand_flip_mask(uint32_t flip, uint32_t key_width) noexcept {
    const uint32_t b = flip & 255u;
    const uint32_t f4 = b | (b << 8) | (b << 16) | (b << 24);
    return key_width == 4 ? uint64_t{f4} : (uint64_t{f4} | (uint64_t{f4} << 32));
}
// The element offset of a view's first value; 0 for an empty view without values.
uint64_t first(const ma_fixed_width_view& view, ma_context* context) {
    return view.values ? element_offset(view.values, context, view.values_offset, view.byte_width) : 0;
}
} // namespace

// ---- helpers shared through gpu_internal.hpp & gpu_scan_u32.hpp ------------

Scan prepare_scan(ma_context* context, uint64_t count) {
    const MAScanParams params{count, 0, groups(count, MA_SCAN_TILE), 1, 0};
    return {params, scratch(context, multiply(params.tiles + 1, sizeof(uint64_t), "scan scratch size overflow"),
                            Fill::device_unfilled)};
}
void encode_scan(Batch& batch, ma_context* context, const Scan& scan, Binding input, Binding output, Binding flags) {
    const Binding sums = bind_new(scan.sums, context);
    batch.dispatch("ma_scan_u64_reduce", scan.params, {input, sums, flags}, scan.params.tiles);
    batch.dispatch("ma_scan_u64_partials", scan.params, {sums, flags}, 1);
    batch.dispatch("ma_scan_u64_apply", scan.params, {input, sums, output}, scan.params.tiles);
}

ScanU32 prepare_scan_u32(ma_context* context, uint64_t count, bool include_total) {
    const MAScanParams params{count, 0, groups(count, MA_SCAN_TILE), include_total ? 1u : 0u, 0};
    return {params, scratch(context, multiply(params.tiles + 1, sizeof(uint32_t), "scan scratch size overflow"),
                            Fill::scratch_uninitialized)};
}
void encode_scan_u32_reduce(Batch& batch, ma_context* context, const ScanU32& scan, Binding input, Binding flags) {
    const Binding sums = bind_new(scan.sums, context);
    batch.dispatch("ma_scan_u32_reduce", scan.params, {input, sums, flags}, scan.params.tiles);
    if (scan.params.tiles) batch.dispatch("ma_scan_u32_partials", scan.params, {sums, flags}, 1);
}
void encode_scan_u32_apply(Batch& batch, ma_context* context, const ScanU32& scan, Binding input, Binding output) {
    batch.dispatch("ma_scan_u32_apply", scan.params, {input, bind_new(scan.sums, context), output}, scan.params.tiles);
}
void encode_scan_u32(Batch& batch, ma_context* context, const ScanU32& scan, Binding input, Binding output,
                     Binding flags) {
    const Binding sums = bind_new(scan.sums, context);
    batch.dispatch("ma_scan_u32_reduce", scan.params, {input, sums, flags}, scan.params.tiles);
    batch.dispatch("ma_scan_u32_partials", scan.params, {sums, flags}, 1);
    batch.dispatch("ma_scan_u32_apply", scan.params, {input, sums, output}, scan.params.tiles);
}

// Stable source positions (position_width 4 or 8) of `count` keys by their
// low key_bits bits, digits XORed with flip. Uses uint32 tile offsets, internal
// uint32 positions (inline u32->u64 widening on final pass when position_width
// == 8), and omits final_keys writes.
bool try_run_msd_sort_u32(Batch& batch, ma_context* context, const MARadixExtParams& params, uint32_t key_width,
                          uint32_t value_width, const std::vector<uint32_t>& passes, const uint32_t* hist_dtop,
                          const uint32_t* hist_d2, Binding source_keys, Binding source_values,
                          const ma_buffer* target_keys, const ma_buffer* target_values, const ma_buffer* key_buf_a,
                          const ma_buffer* key_buf_b, const ma_buffer* pos_buf_a, const ma_buffer* pos_buf_b_existing,
                          Binding offsets, Binding sums, Binding scan_flags, bool write_final_keys,
                          bool widen_final_u64, bool has_tile_dtop, bool commit_cb3_async,
                          const std::vector<const ma_buffer*>& async_outputs);

BufferPtr radix_order(ma_context* context, Binding keys, uint64_t key_offset, uint32_t key_width, uint32_t key_bits,
                      uint32_t flip, uint32_t position_width, uint64_t count) {
    const uint64_t tiles = groups(count, MA_RADIX_TILE);
    const uint32_t digits = (key_bits + 7) / 8;
    const MARadixExtParams ext_params{
        count, key_offset, 0, expand_flip_mask(flip, key_width), static_cast<uint32_t>(tiles), 0, key_bits, digits,
        MA_RADIX_FLAG_IOTA_VALUES, 0u};
    auto histogram = scratch(context, digits * MA_RADIX_BUCKETS * sizeof(uint32_t), Fill::device_zero);
    auto flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
    {
        Batch batch(context);
        encode_global_histograms_ext(batch, keys, key_width, ext_params, bind_new(histogram, context),
                                     bind_new(flags, context));
        batch.commit_and_wait();
    }
    if (word(flags, context) & MA_GPU_ERROR_KEY_BITS) throw Error(MA_EINVAL, "sort key has bits above key_bits");
    const auto passes = radix_pass_digits(histogram, context, count, digits);
    std::array<uint32_t, MA_RADIX_BUCKETS> hist_dtop{};
    std::array<uint32_t, MA_RADIX_BUCKETS> hist_d2{};
    if (!passes.empty()) {
        const uint8_t* hdata = read(histogram.get(), context).data;
        std::memcpy(hist_dtop.data(),
                    hdata + uint64_t{passes.back()} * MA_RADIX_BUCKETS * sizeof(uint32_t),
                    hist_dtop.size() * sizeof(uint32_t));
        if (passes.size() >= 2u) {
            std::memcpy(hist_d2.data(),
                        hdata + uint64_t{passes[passes.size() - 2u]} * MA_RADIX_BUCKETS * sizeof(uint32_t),
                        hist_d2.size() * sizeof(uint32_t));
        }
    }
    histogram.reset();
    const uint64_t key_bytes = multiply(count, key_width, "sort scratch size overflow");
    const uint64_t position_bytes = multiply(count, position_width, "sort output size overflow");
    if (passes.empty()) { // every digit shared: the input order stands
        auto result = allocate(context, position_bytes, Fill::device_unfilled);
        const MARadixParams legacy{count, key_offset, 0, static_cast<uint32_t>(tiles), 0, key_bits, digits, 1, flip};
        Batch batch(context);
        batch.dispatch(position_width == 4 ? "ma_iota_u32" : "ma_iota_u64", legacy, {bind_new(result, context)},
                       groups(count, MA_GPU_THREADS));
        batch.commit_async({result.get()});
        return result;
    }
    const MAScanParams scan = radix_offset_scan(tiles);
    auto offsets = scratch(context, multiply(scan.count, sizeof(uint32_t), "sort scratch size overflow"),
                           Fill::scratch_uninitialized);
    auto offset_sums = scratch(context, multiply(scan.tiles + 1, sizeof(uint32_t), "sort scratch size overflow"),
                               Fill::scratch_uninitialized);
    BufferPtr final_keys, key_scratch, position_scratch;
    if (passes.size() > 2) final_keys = scratch(context, key_bytes, Fill::scratch_uninitialized);
    if (passes.size() > 1) {
        key_scratch = scratch(context, key_bytes, Fill::scratch_uninitialized);
        position_scratch = scratch(context, multiply(count, sizeof(uint32_t), "sort scratch size overflow"),
                                   Fill::scratch_uninitialized);
    }
    auto result = allocate(context, position_bytes, Fill::device_unfilled);
    {
        Batch batch(context);
        const Binding scan_flags = bind_new(flags, context);
        const bool used_msd = try_run_msd_sort_u32(
            batch, context, ext_params, key_width, sizeof(uint32_t), passes, hist_dtop.data(),
            passes.size() >= 2u ? hist_d2.data() : nullptr, keys, scan_flags, nullptr, result.get(), final_keys.get(),
            key_scratch.get(), position_scratch.get(), nullptr, bind_new(offsets, context),
            bind_new(offset_sums, context), scan_flags, false, position_width == 8, false, true, {result.get()});
        if (!used_msd) {
            encode_radix_passes_u32(
                batch, context, ext_params, key_width, sizeof(uint32_t), passes,
                {keys, scan_flags, final_keys.get(), result.get(), key_scratch.get(), position_scratch.get(),
                 bind_new(offsets, context), bind_new(offset_sums, context), scan_flags, false, position_width == 8,
                 false});
            batch.commit_async({result.get()});
        }
    }
    return result;
}

void encode_gather(Batch& batch, const MAIndexGatherParams& params, uint32_t index_width, uint32_t value_width,
                   Binding indices, Binding values, Binding output) {
    const std::string name = kernel("ma_gather_i", index_width) + kernel("_w", value_width);
    batch.dispatch(name.c_str(), params, {indices, values, output}, groups(params.count, MA_GPU_THREADS));
}

BufferPtr histogram(ma_context* context, const ma_fixed_width_view& keys, uint64_t bins, uint32_t count_width) {
    const uint64_t count = keys.length, width = keys.byte_width;
    require_gpu(context, count);
    const uint64_t bytes = multiply(bins, count_width, "histogram output size overflow");
    const MAHistogramParams params{count, first(keys, context), bins, count_width / 4, 0};
    if (!count) {
        auto result = allocate(context, bytes, Fill::zero);
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    auto flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
    const auto run_check_only = [&] {
        Batch batch(context);
        batch.dispatch(kernel("ma_histogram_check_k", width).c_str(), params,
                       {bind(keys.values, context), bind_new(flags, context)}, groups(count, MA_GPU_THREADS));
        batch.commit_and_wait();
        if (word(flags, context) & MA_GPU_ERROR_RANGE)
            throw Error(MA_EINVAL, "histogram key is outside the bin count");
    };
    if (!bins) {
        run_check_only();
        throw Error(MA_EINVAL, "histogram key is outside the bin count");
    }
    BufferPtr result;
    try {
        result = allocate(context, bytes, Fill::device_zero);
    } catch (const Error& err) {
        if (err.status != MA_EOOM) throw;
        result.reset();
        run_check_only();
        throw;
    }
    {
        Batch batch(context);
        if (bins <= 2048u) {
            const uint64_t grid = std::min<uint64_t>(groups(count, MA_RADIX_TILE), histogram_groups);
            batch.dispatch(kernel("ma_histogram_check_count_tg_k", width).c_str(), params,
                           {bind(keys.values, context), bind_new(result, context), bind_new(flags, context)}, grid);
        } else {
            batch.dispatch(kernel("ma_histogram_check_count_k", width).c_str(), params,
                           {bind(keys.values, context), bind_new(result, context), bind_new(flags, context)},
                           groups(count, MA_GPU_THREADS));
        }
        batch.commit_and_wait();
    }
    if (word(flags, context) & MA_GPU_ERROR_RANGE) {
        result.reset();
        throw Error(MA_EINVAL, "histogram key is outside the bin count");
    }
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

BufferPtr positions(ma_context* context, const ma_fixed_width_view& keys, uint32_t key_bits, bool descending,
                    uint32_t position_width) {
    const uint64_t count = keys.length;
    require_gpu(context, count);
    const uint64_t offset = first(keys, context);
    BufferPtr result = count ? radix_order(context, bind(keys.values, context), offset, keys.byte_width, key_bits,
                                           descending ? 0xFF : 0, position_width, count)
                             : allocate(context, 0, Fill::zero);
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

BufferPtr gather(ma_context* context, const ma_fixed_width_view& values, const ma_fixed_width_view& indices) {
    const uint64_t count = indices.length;
    require_gpu(context, count);
    const uint64_t bytes = multiply(count, values.byte_width, "gather output size overflow");
    const MAIndexGatherParams params{count, first(indices, context), first(values, context), values.length};
    if (!count) {
        auto result = allocate(context, bytes, Fill::unfilled);
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    auto flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
    const auto run_check_only = [&] {
        Batch batch(context);
        batch.dispatch(kernel("ma_gather_check_i", indices.byte_width).c_str(), params,
                       {bind(indices.values, context), bind_new(flags, context)}, groups(count, MA_GPU_THREADS));
        batch.commit_and_wait();
        if (word(flags, context) & MA_GPU_ERROR_RANGE)
            throw Error(MA_EINVAL, "gather index is outside the source range");
    };
    if (values.length == 0 || !values.values) {
        run_check_only();
        throw Error(MA_EINVAL, "gather index is outside the source range");
    }
    BufferPtr result;
    try {
        result = allocate(context, bytes, Fill::device_unfilled);
    } catch (const Error& err) {
        if (err.status != MA_EOOM) throw;
        result.reset();
        run_check_only();
        throw;
    }
    {
        Batch batch(context);
        const std::string name = kernel("ma_gather_check_i", indices.byte_width) + kernel("_w", values.byte_width);
        batch.dispatch(name.c_str(), params,
                       {bind(indices.values, context), bind(values.values, context), bind_new(result, context),
                        bind_new(flags, context)},
                       groups(count, MA_GPU_THREADS));
        batch.commit_and_wait();
    }
    if (word(flags, context) & MA_GPU_ERROR_RANGE) {
        result.reset();
        throw Error(MA_EINVAL, "gather index is outside the source range");
    }
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

void symmetrize_coo(ma_context* context, const ma_fixed_width_view& rows, const ma_fixed_width_view& columns,
                    const ma_fixed_width_view* values, uint64_t vertices, uint64_t max_entries, uint32_t id_width,
                    ma_coo_result& out) {
    const uint64_t length = rows.length, width = rows.byte_width;
    require_gpu(context, multiply(length, 2, "symmetrized entry count overflow"));
    const uint64_t value_width = values ? values->byte_width : 0;
    const MASymmetrizeParams params{length, first(rows, context), first(columns, context),
                                    values ? first(*values, context) : 0, vertices};
    const uint64_t tiles = groups(length, MA_GPU_THREADS);
    // Fused Batch 1: endpoint check + self-loop count + uint32 tile totals +
    // native u32 exclusive scan; tight budgets surface data errors before OOM.
    BufferPtr starts;
    uint64_t entries = 0;
    if (length) {
        auto flags = scratch(context, 2 * sizeof(uint32_t), Fill::device_zero);
        const Binding source = bind(rows.values, context), target = bind(columns.values, context);
        const Binding flag_word = bind_new(flags, context);
        BufferPtr totals, scan_flags;
        ScanU32 scan{};
        try {
            totals = scratch(context, multiply(tiles, sizeof(uint32_t), "symmetrize scratch size overflow"),
                             Fill::scratch_uninitialized);
            starts = scratch(context, multiply(tiles + 1, sizeof(uint32_t), "symmetrize scratch size overflow"),
                             Fill::scratch_uninitialized);
            scan_flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
            scan = prepare_scan_u32(context, tiles, true);
        } catch (const Error& error) {
            if (error.status != MA_EOOM) throw;
            Batch check_batch(context);
            check_batch.dispatch(kernel("ma_symmetrize_check_e", width).c_str(), params,
                                 {source, target, flag_word}, tiles);
            check_batch.commit_and_wait();
            if (word(flags, context) & MA_GPU_ERROR_RANGE)
                throw Error(MA_EINVAL, "edge endpoint is outside the vertex count");
            const uint64_t needed = 2 * length - word(flags, context, 1);
            if (needed > max_entries) throw Error(MA_EOVERFLOW, "symmetrized entry count exceeds max_entries");
            throw;
        }
        Batch batch(context);
        const Binding tile_totals = bind_new(totals, context);
        batch.dispatch(kernel("ma_symmetrize_check_count_e", width).c_str(), params,
                       {source, target, flag_word, tile_totals}, tiles);
        encode_scan_u32(batch, context, scan, tile_totals, bind_new(starts, context), bind_new(scan_flags, context));
        batch.commit_and_wait();
        if (word(flags, context) & MA_GPU_ERROR_RANGE)
            throw Error(MA_EINVAL, "edge endpoint is outside the vertex count");
        entries = 2 * length - word(flags, context, 1);
    }
    if (entries > max_entries) throw Error(MA_EOVERFLOW, "symmetrized entry count exceeds max_entries");
    if (length && word(starts, context, tiles) != entries)
        throw Error(MA_EBACKEND, "symmetrized entry counts disagree");
    auto [out_rows, out_columns, out_values, out_ids] = outputs<4>(
        context, {entries * width, entries * width, entries * value_width, entries * id_width},
        {true, true, values != nullptr, true}, entries ? Fill::device_unfilled : Fill::unfilled);
    if (entries) {
        Batch batch(context);
        const Binding source = bind(rows.values, context), target = bind(columns.values, context);
        const Binding scanned = bind_new(starts, context);
        if (values) {
            const MASymmetrizeValuesParams vp{params.count, params.row_offset, params.column_offset,
                                              params.value_offset, params.vertices,
                                              static_cast<uint32_t>(value_width), 0u};
            const std::string emit = kernel("ma_symmetrize_emit_values_e", width) + kernel("_d", id_width);
            batch.dispatch(emit.c_str(), vp,
                           {source, target, scanned, bind_new(out_rows, context), bind_new(out_columns, context),
                            bind_new(out_ids, context), bind(values->values, context),
                            bind_new(out_values, context)},
                           tiles);
        } else {
            const std::string emit = kernel("ma_symmetrize_emit_e", width) + kernel("_d", id_width);
            batch.dispatch(emit.c_str(), params,
                           {source, target, scanned, bind_new(out_rows, context), bind_new(out_columns, context),
                            bind_new(out_ids, context)},
                           tiles);
        }
        batch.commit_async({out_rows.get(), out_columns.get(), out_values.get(), out_ids.get()});
    }
    out = {out_rows.release(), out_columns.release(), out_values.release(), out_ids.release(), entries};
    record_gpu(context, 1, 0, 0, 0);
}

void coo_to_csr(ma_context* context, const ma_fixed_width_view& rows, const ma_fixed_width_view& columns,
                const ma_fixed_width_view* values, const ma_coo_to_csr_options& options, ma_csr_result& out) {
    const uint64_t entries = rows.length, num_rows = options.num_rows, offset_count = num_rows + 1;
    require_gpu(context, std::max(entries, num_rows));
    const uint64_t row_offset = first(rows, context), column_offset = first(columns, context);
    const uint64_t value_offset = values ? first(*values, context) : 0;
    const uint32_t offset_width = options.offset_width, position_width = options.position_width;
    const uint64_t value_width = values ? values->byte_width : 0;
    if (entries == 0) {
        auto [out_offsets, out_columns, out_values, out_positions] =
            outputs<4>(context, {offset_count * offset_width, 0, 0, 0},
                       {true, true, values != nullptr, position_width != 0}, Fill::zero);
        out = {out_offsets.release(), out_columns.release(), out_values.release(), out_positions.release(), 0};
        record_gpu(context, 1, 0, 0, 0);
        return;
    }

    const MACsrParams csr_params{entries, row_offset, column_offset, num_rows, options.num_columns};
    const Binding row_keys = bind(rows.values, context), col_vals = bind(columns.values, context);
    const std::string check = kernel("ma_csr_check_r", rows.byte_width) + kernel("_c", columns.byte_width);
    auto failures = scratch(context, 2 * sizeof(uint32_t), Fill::scratch_uninitialized);
    const auto check_failures = [&] {
        const uint32_t bad_row = word(failures, context, 0), bad_column = word(failures, context, 1);
        if (bad_row != UINT32_MAX && bad_row <= bad_column)
            throw Error(MA_EINVAL, "CSR row key is outside the row count");
        if (bad_column != UINT32_MAX) throw Error(MA_EINVAL, "CSR column is outside the column count");
    };
    const auto run_check_only = [&] {
        Batch check_batch(context);
        check_batch.fill(failures.get(), 0, 2 * sizeof(uint32_t), 0xff);
        check_batch.dispatch(check.c_str(), csr_params, {row_keys, col_vals, bind_new(failures, context)},
                             groups(entries, MA_GPU_THREADS));
        check_batch.commit_and_wait();
        check_failures();
    };
    if (num_rows == 0 || options.num_columns == 0) {
        run_check_only();
        throw Error(MA_EBACKEND, "CSR range check missed empty row or column space");
    }

    // Fused Batch 1 (C8): single pass over rows & columns runs range check +
    // radix global digit histograms + guarded row counts (3R -> 1R), then scans
    // directly into out_offsets (native u32 scan for offset_width == 4!).
    const uint32_t key_bits = std::max<uint32_t>(1, static_cast<uint32_t>(std::bit_width(num_rows - 1)));
    const uint64_t tiles = groups(entries, MA_RADIX_TILE);
    const uint32_t digits = (key_bits + 7) / 8;
    const bool off_u32 = (offset_width == 4);
    const MACsrPrepParams prep_params{entries, row_offset, column_offset, num_rows, options.num_columns,
                                      static_cast<uint32_t>(tiles), key_bits, digits, off_u32 ? 1u : 2u};
    const std::string prep_kernel = kernel("ma_csr_prep_r", rows.byte_width) + kernel("_c", columns.byte_width);

    BufferPtr histogram, hist_flags, scan_flags, counts, out_offsets;
    Scan scan64{};
    ScanU32 scan32{};
    try {
        histogram = scratch(context, digits * MA_RADIX_BUCKETS * sizeof(uint32_t), Fill::device_zero);
        hist_flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
        scan_flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
        counts = scratch(context, multiply(num_rows, offset_width, "CSR scratch size overflow"), Fill::device_zero);
        if (off_u32) scan32 = prepare_scan_u32(context, num_rows, true);
        else scan64 = prepare_scan(context, num_rows);
        out_offsets = allocate(context, multiply(offset_count, offset_width, "CSR offsets size overflow"),
                               Fill::device_unfilled);
    } catch (const Error& error) {
        if (error.status != MA_EOOM) throw;
        run_check_only();
        throw;
    }
    {
        Batch batch(context);
        batch.fill(failures.get(), 0, 2 * sizeof(uint32_t), 0xff);
        const Binding row_counts = bind_new(counts, context);
        batch.dispatch(prep_kernel.c_str(), prep_params,
                       {row_keys, col_vals, bind_new(failures, context), bind_new(histogram, context),
                        bind_new(hist_flags, context), row_counts},
                       std::min<uint64_t>(tiles, histogram_groups));
        if (off_u32)
            encode_scan_u32(batch, context, scan32, row_counts, bind_new(out_offsets, context),
                            bind_new(scan_flags, context));
        else
            encode_scan(batch, context, scan64, row_counts, bind_new(out_offsets, context),
                        bind_new(scan_flags, context));
        batch.commit_and_wait();
    }
    check_failures();
    if (word(hist_flags, context) & MA_GPU_ERROR_KEY_BITS)
        throw Error(MA_EBACKEND, "CSR row key exceeded checked bit width");
    const auto passes = radix_pass_digits(histogram, context, entries, digits);
    failures.reset();
    histogram.reset();
    hist_flags.reset();
    counts.reset();
    scan64 = {};
    scan32 = {};

    const uint32_t index_width = position_width ? position_width : 4;
    const uint64_t key_bytes = multiply(entries, rows.byte_width, "sort scratch size overflow");
    const uint64_t index_bytes = multiply(entries, index_width, "sort output size overflow");
    BufferPtr offsets, offset_sums, final_keys, key_scratch, position_scratch;
    if (!passes.empty()) {
        const MAScanParams rscan = radix_offset_scan(tiles);
        offsets = scratch(context, multiply(rscan.count, sizeof(uint32_t), "sort scratch size overflow"),
                          Fill::scratch_uninitialized);
        offset_sums = scratch(context, multiply(rscan.tiles + 1, sizeof(uint32_t), "sort scratch size overflow"),
                              Fill::scratch_uninitialized);
        if (passes.size() > 2) final_keys = scratch(context, key_bytes, Fill::scratch_uninitialized);
        if (passes.size() > 1) {
            key_scratch = scratch(context, key_bytes, Fill::scratch_uninitialized);
            position_scratch = scratch(context, multiply(entries, sizeof(uint32_t), "sort scratch size overflow"),
                                       Fill::scratch_uninitialized);
        }
    }
    BufferPtr scratch_order;
    if (!position_width) scratch_order = scratch(context, index_bytes, Fill::scratch_uninitialized);
    auto [out_columns, out_values, out_positions] =
        outputs<3>(context, {entries * columns.byte_width, entries * value_width, index_bytes},
                   {true, values != nullptr, position_width != 0}, Fill::device_unfilled);
    ma_buffer* order_buf = position_width ? out_positions.get() : scratch_order.get();
    {
        Batch batch(context);
        const Binding slots = position_width ? bind_new(out_positions, context) : bind_new(scratch_order, context);
        if (passes.empty()) {
            const MARadixParams legacy{entries, row_offset, 0, static_cast<uint32_t>(tiles), 0, key_bits, digits, 1, 0};
            batch.dispatch(index_width == 4 ? "ma_iota_u32" : "ma_iota_u64", legacy, {slots},
                           groups(entries, MA_GPU_THREADS));
        } else {
            const MARadixExtParams ext_params{entries, row_offset, 0, 0ull, static_cast<uint32_t>(tiles), 0,
                                              key_bits, digits, MA_RADIX_FLAG_IOTA_VALUES, 0u};
            const Binding rflags = bind_new(scan_flags, context);
            encode_radix_passes_u32(
                batch, context, ext_params, rows.byte_width, sizeof(uint32_t), passes,
                {row_keys, rflags, final_keys.get(), order_buf, key_scratch.get(), position_scratch.get(),
                 bind_new(offsets, context), bind_new(offset_sums, context), rflags, false, index_width == 8, false});
        }
        encode_gather(batch, {entries, 0, column_offset, entries}, index_width, columns.byte_width, slots, col_vals,
                      bind_new(out_columns, context));
        if (values)
            encode_gather(batch, {entries, 0, value_offset, entries}, index_width, values->byte_width, slots,
                          bind(values->values, context), bind_new(out_values, context));
        batch.commit_async({out_columns.get(), out_values.get(), out_positions.get()});
    }
    out = {out_offsets.release(), out_columns.release(), out_values.release(), out_positions.release(), entries};
    record_gpu(context, 1, 0, 0, 0);
}

BufferPtr segment_boundaries(ma_context* context, const ma_fixed_width_view& keys) {
    const uint64_t count = keys.length, width = keys.byte_width;
    require_gpu(context, count);
    const MABoundaryParams params{count, first(keys, context)};
    if (count == 0) {
        auto result = allocate(context, sizeof(uint64_t), Fill::zero);
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    const uint64_t tiles = groups(count, MA_GPU_THREADS);
    const uint64_t bit_words = groups(count, 32);
    auto flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
    auto boundary_bits = scratch(context, multiply(bit_words, sizeof(uint32_t), "boundary scratch size overflow"),
                                 Fill::scratch_uninitialized);
    auto totals = scratch(context, multiply(tiles, sizeof(uint32_t), "boundary scratch size overflow"),
                          Fill::scratch_uninitialized);
    auto starts = scratch(context, multiply(tiles + 1, sizeof(uint32_t), "boundary scratch size overflow"),
                          Fill::scratch_uninitialized);
    const ScanU32 scan = prepare_scan_u32(context, tiles, true);
    const Binding source = bind(keys.values, context);
    {
        Batch batch(context);
        const Binding tile_totals = bind_new(totals, context);
        batch.dispatch(kernel("ma_boundary_count_w", width).c_str(), params,
                       {source, tile_totals, bind_new(boundary_bits, context)}, tiles);
        encode_scan_u32(batch, context, scan, tile_totals, bind_new(starts, context), bind_new(flags, context));
        batch.commit_and_wait();
    }
    const uint64_t runs = word(starts, context, tiles);
    totals.reset();
    flags.reset();
    auto result = allocate(context, multiply(runs + 1, sizeof(uint64_t), "boundary output size overflow"),
                           Fill::device_unfilled);
    {
        Batch batch(context);
        batch.dispatch("ma_boundary_emit_bits", params,
                       {bind_new(boundary_bits, context), bind_new(starts, context), bind_new(result, context)},
                       tiles);
        batch.commit_async({result.get()});
    }
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

namespace {
const char* type_suffix(uint32_t type) {
    switch (type) {
    case MA_VALUE_INT32: return "i4";
    case MA_VALUE_INT64: return "i8";
    case MA_VALUE_UINT32: return "u4";
    case MA_VALUE_FLOAT32: return "f4";
    default: return "u8";
    }
}
} // namespace

void segment_reduce(ma_context* context, const ma_fixed_width_view& offsets, const ma_fixed_width_view& values,
                    const ma_segment_reduce_options& options, ma_fixed_width_result& out) {
    const uint64_t segments = offsets.length - 1;
    require_gpu(context, std::max(values.length, offsets.length));
    const uint32_t type = options.value_type;
    if (type == MA_VALUE_FLOAT64)
        throw Error(MA_ENOTSUP, "GPU segment reductions do not support float64 values");
    if (type == MA_VALUE_FLOAT32 && options.op != MA_SEGMENT_SUM)
        throw Error(MA_ENOTSUP, "segment min and max do not support floating values");
    const bool f32 = type == MA_VALUE_FLOAT32;
    const bool sum = options.op == MA_SEGMENT_SUM;
    const uint64_t result_width = (sum && !f32) ? sizeof(uint64_t) : values.byte_width;
    MASegmentParams params{segments, first(offsets, context), first(values, context),
                           values.validity ? bit_offset(values.validity, context, values.validity_bit_offset) : 0,
                           0, options.min_count, options.op, values.validity ? 1u : 0u, 0, 0};
    const auto check_last_offset = [&] {
        const uint64_t last = cpu::unsigned_at(read(offsets.values, context).data + offsets.values_offset +
                                                   segments * offsets.byte_width,
                                               offsets.byte_width);
        if (last > values.length) throw Error(MA_EINVAL, "segment offsets exceed the values");
    };
    if (segments == 0) {
        check_last_offset();
        auto [result_values, result_validity] = outputs<2>(context, {0, 0}, {true, false}, Fill::unfilled);
        out = {result_values.release(), result_validity.release(), 0, 0};
        record_gpu(context, 1, 0, 0, 0);
        return;
    }

    const Binding bounds = bind(offsets.values, context);
    auto flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
    const Binding flag_word = bind_new(flags, context);

    // Fused Batch 1 (C8): monotonicity check + uint32 64-value block counts +
    // native u32 exclusive scan; tight budgets surface order/range errors first.
    BufferPtr starts, most, partials, counts, owners, nulls;
    const uint64_t segment_tiles = groups(segments, MA_GPU_THREADS);
    {
        BufferPtr block_counts, scan_flags;
        ScanU32 scan{};
        try {
            starts = scratch(context, multiply(segments + 1, sizeof(uint32_t), "segment scratch size overflow"),
                             Fill::scratch_uninitialized);
            most = scratch(context, sizeof(uint32_t), Fill::device_zero);
            block_counts = scratch(context, multiply(segments, sizeof(uint32_t), "segment scratch size overflow"),
                                   Fill::scratch_uninitialized);
            scan_flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
            scan = prepare_scan_u32(context, segments, true);
        } catch (const Error& error) {
            if (error.status != MA_EOOM) throw;
            Batch check_batch(context);
            check_batch.dispatch(kernel("ma_segment_order_o", offsets.byte_width).c_str(), params,
                                 {bounds, flag_word}, segment_tiles);
            check_batch.commit_and_wait();
            if (word(flags, context) & MA_GPU_ERROR_ORDER) throw Error(MA_EINVAL, "segment offsets decrease");
            check_last_offset();
            throw;
        }
        Batch batch(context);
        const Binding blocks = bind_new(block_counts, context);
        batch.dispatch(kernel("ma_segment_order_blocks_o", offsets.byte_width).c_str(), params,
                       {bounds, blocks, bind_new(most, context), flag_word}, segment_tiles);
        encode_scan_u32(batch, context, scan, blocks, bind_new(starts, context), bind_new(scan_flags, context));
        batch.commit_and_wait();
    }
    if (word(flags, context) & MA_GPU_ERROR_ORDER) throw Error(MA_EINVAL, "segment offsets decrease");
    check_last_offset();

    params.blocks = word(starts, context, segments);
    const uint32_t widest = word(most, context);
    most.reset();
    if (params.blocks) {
        const uint64_t partial_bytes = f32 ? sizeof(float) : 2 * sizeof(uint64_t);
        partials = scratch(context, multiply(params.blocks, partial_bytes, "segment scratch size overflow"),
                           Fill::scratch_uninitialized);
        counts = scratch(context, multiply(params.blocks, sizeof(uint32_t), "segment scratch size overflow"),
                         Fill::scratch_uninitialized);
        owners = scratch(context, multiply(params.blocks, sizeof(uint32_t), "segment scratch size overflow"),
                         Fill::scratch_uninitialized);
    }
    nulls = scratch(context, multiply(segment_tiles, sizeof(uint64_t), "segment scratch size overflow"),
                    Fill::scratch_uninitialized);
    {
        Batch batch(context);
        const Binding block_starts = bind_new(starts, context);
        const Binding partial_values = partials ? bind_new(partials, context) : flag_word;
        const Binding valid_counts = counts ? bind_new(counts, context) : flag_word;
        if (params.blocks) {
            const Binding block_owners = bind_new(owners, context);
            const std::string partial = kernel("ma_segment_partial_o", offsets.byte_width) + "_" + type_suffix(type);
            batch.dispatch(partial.c_str(), params,
                           {bounds, block_starts, bind(values.values, context),
                            values.validity ? bind(values.validity, context) : flag_word, partial_values,
                            valid_counts, block_owners},
                           groups(params.blocks, MA_GPU_SIMD_GROUPS));
            const std::string level = std::string("ma_segment_level_") + type_suffix(type);
            const std::string tree = std::string("ma_segment_level_tree256_") + type_suffix(type);
            for (uint64_t stride = 1; stride < widest;) {
                MASegmentParams step = params;
                step.stride = static_cast<uint32_t>(stride);
                if (stride * 2 >= widest) {
                    batch.dispatch(level.c_str(), step, {block_starts, partial_values, valid_counts, block_owners},
                                   groups(params.blocks, MA_GPU_THREADS));
                    break;
                }
                batch.dispatch(tree.c_str(), step, {block_starts, partial_values, valid_counts, block_owners},
                               groups(params.blocks, uint64_t{MA_GPU_THREADS} * stride));
                stride *= MA_GPU_THREADS;
            }
        }
        if (f32) {
            batch.dispatch("ma_segment_check_f4", params,
                           {block_starts, valid_counts, bind_new(nulls, context)}, segment_tiles);
        } else {
            const std::string check = std::string("ma_segment_check_") + type_suffix(type);
            batch.dispatch(check.c_str(), params,
                           {block_starts, partial_values, valid_counts, bind_new(nulls, context), flag_word},
                           segment_tiles);
        }
        batch.commit_and_wait();
        if (!f32 && (word(flags, context) & MA_GPU_ERROR_OVERFLOW))
            throw Error(MA_EOVERFLOW, "segment sum overflows its result type");
    }
    owners.reset();
    uint64_t null_count = 0;
    {
        const uint8_t* null_bytes = read(nulls.get(), context).data; // hoisted out of tile loop (Q11)
        for (uint64_t tile = 0; tile < segment_tiles; ++tile) {
            uint64_t tile_nulls = 0;
            std::memcpy(&tile_nulls, null_bytes + tile * sizeof(tile_nulls), sizeof(tile_nulls));
            null_count += tile_nulls;
        }
    }
    nulls.reset();
    const uint64_t validity_bytes = null_count ? cpu::bitmap_bytes(segments) : 0;
    auto [result_values, result_validity] = outputs<2>(
        context, {multiply(segments, result_width, "segment output size overflow"), validity_bytes},
        {true, null_count != 0}, Fill::device_unfilled);
    {
        Batch batch(context);
        const Binding block_starts = bind_new(starts, context);
        const Binding partial_values = partials ? bind_new(partials, context) : flag_word;
        const Binding valid_counts = counts ? bind_new(counts, context) : flag_word;
        if (result_validity) {
            const std::string write_v = (sum && !f32) ? std::string("ma_segment_write_valid_sum")
                                                      : std::string("ma_segment_write_valid_") + type_suffix(type);
            batch.dispatch(write_v.c_str(), params,
                           {block_starts, partial_values, valid_counts, bind_new(result_values, context),
                            bind_new(result_validity, context)},
                           segment_tiles);
        } else {
            const std::string write = (sum && !f32) ? std::string("ma_segment_write_sum")
                                                    : std::string("ma_segment_write_") + type_suffix(type);
            batch.dispatch(write.c_str(), params,
                           {block_starts, partial_values, valid_counts, bind_new(result_values, context)},
                           segment_tiles);
        }
        batch.commit_async({result_values.get(), result_validity.get()});
    }
    out = {result_values.release(), result_validity.release(), segments, null_count};
    record_gpu(context, 1, 0, 0, 0);
}
} // namespace ma::detail::gpu
