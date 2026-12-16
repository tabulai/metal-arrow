#include "gpu_scan_u32.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// Forced-GPU routes. Each runs its data checks on the GPU, reads their flags
// after completion, and only then reserves and fills outputs, so rejections,
// statuses and messages match the native CPU routes. Scratch is Metal storage
// charged to the context while the call runs.
namespace ma::detail::gpu {
using cpu::add;
using cpu::multiply;

static_assert(sizeof(MARadixExtParams) == 56 && sizeof(MAGatherColumn) == 32 &&
              sizeof(MAGatherMultiParams) == 24 && sizeof(MAGatherNullParams) == 32 &&
              sizeof(MACsrPrepParams) == 56 && sizeof(MASymmetrizeValuesParams) == 48,
              "extended kernel parameter sizes must match MSL");

void require_gpu(ma_context* context, uint64_t rows) {
    if (storage_kind(context) != MA_BUFFER_METAL)
        throw Error(MA_ENOTSUP, "GPU execution requires a Metal-storage context");
    if (rows > UINT32_MAX) throw Error(MA_ENOTSUP, "GPU routes support fewer than 2^32 rows");
    require_runtime();
}
uint64_t element_offset(const ma_buffer* buffer, ma_context* context, uint64_t byte_offset, uint64_t width) {
    const uint64_t bytes = add(device_view(buffer, context).offset, byte_offset, "GPU element offset overflow");
    if (bytes % width) throw Error(MA_ENOTSUP, "GPU routes require element-aligned value offsets");
    return bytes / width;
}
uint64_t bit_offset(const ma_buffer* buffer, ma_context* context, uint64_t bit) {
    return add(multiply(device_view(buffer, context).offset, 8, "GPU validity offset overflow"), bit,
               "GPU validity offset overflow");
}
BufferPtr allocate(ma_context* context, uint64_t bytes, Fill fill) {
    auto reservation = reserve(context, padded_capacity(bytes, context));
    return allocate_reserved(context, reservation, bytes, device_fill(fill));
}
BufferPtr scratch(ma_context* context, uint64_t bytes, Fill fill) {
    // Internal GPU scratch is never exported; skip trailing-pad zero blits when
    // context poisoning is off (poisoned contexts still fill 0xA5 + zero pad).
    if (fill == Fill::unfilled || fill == Fill::device_unfilled || fill == Fill::scratch_uninitialized)
        return allocate_scratch(context, bytes, Fill::scratch_uninitialized);
    return allocate_scratch(context, bytes, device_fill(fill));
}
Binding bind_new(const ma_buffer* buffer, ma_context* context) {
    const auto view = device_view(buffer, context);
    if (is_scratch_slice(buffer)) {
        if (view.offset % 256 != 0) throw Error(MA_EBACKEND, "scratch GPU slice is not 256-byte aligned");
        return {static_cast<MTL::Buffer*>(view.resource), view.offset, buffer};
    }
    if (view.offset != 0) throw Error(MA_EBACKEND, "new GPU buffer does not start its resource");
    return {static_cast<MTL::Buffer*>(view.resource), 0, buffer};
}
uint32_t word(const ma_buffer* buffer, ma_context* context, uint64_t index) {
    uint32_t value;
    std::memcpy(&value, read(buffer, context).data + index * sizeof(value), sizeof(value));
    return value;
}

void take(ma_context* context, const ma_fixed_width_view& values, const ma_fixed_width_view& indices,
          ma_fixed_width_result& out) {
    const uint64_t rows = indices.length, width = values.byte_width;
    require_gpu(context, rows);
    const uint64_t output_bytes = multiply(rows, width, "take output size overflow");
    if (rows == 0) {
        auto result = allocate(context, 0, Fill::zero);
        out = {result.release(), nullptr, 0, 0};
        record_gpu(context, 1, 0, 0, 0);
        return;
    }

    MATakeParams params{};
    params.rows = rows;
    params.source_rows = values.length;
    params.index_offset = element_offset(indices.values, context, indices.values_offset, sizeof(int64_t));
    if (values.values) params.value_offset = element_offset(values.values, context, values.values_offset, width);
    params.has_index_validity = indices.validity != nullptr;
    params.has_value_validity = values.validity != nullptr;
    if (indices.validity)
        params.index_validity_bit = bit_offset(indices.validity, context, indices.validity_bit_offset);
    if (values.validity)
        params.value_validity_bit = bit_offset(values.validity, context, values.validity_bit_offset);

    const uint64_t tiles = groups(rows, MA_GPU_THREADS);
    auto flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
    const Binding none = bind_new(flags, context); // stands in for absent optional buffers; never read
    const Binding index_values = bind(indices.values, context);
    const Binding source = values.values ? bind(values.values, context) : none;
    if (!indices.validity && !values.validity) {
        // S4b: exact input-sized non-null output written speculatively in 1 CB.
        BufferPtr result_values;
        try {
            result_values = allocate(context, output_bytes, Fill::device_unfilled);
        } catch (const Error& err) {
            if (err.status != MA_EOOM) throw;
            result_values.reset();
            try {
                auto null_counts = scratch(context, multiply(tiles, sizeof(uint32_t), "take scratch size overflow"),
                                           Fill::unfilled);
                Batch batch(context);
                batch.dispatch("ma_take_check", params,
                               {index_values, none, none, bind_new(null_counts, context), none}, tiles);
                batch.commit_and_wait();
                if (word(flags, context) & MA_GPU_ERROR_RANGE)
                    throw Error(MA_EINVAL, "take index is negative or outside the logical source range");
            } catch (const Error& check_err) {
                if (check_err.status == MA_EOOM) throw err;
                throw;
            }
            throw;
        }
        {
            Batch batch(context);
            batch.dispatch(kernel("ma_take_check_gather_w", width).c_str(), params,
                           {index_values, source, bind_new(result_values, context), none}, tiles);
            batch.commit_and_wait();
        }
        if (word(flags, context) & MA_GPU_ERROR_RANGE) {
            result_values.reset();
            throw Error(MA_EINVAL, "take index is negative or outside the logical source range");
        }
        out = {result_values.release(), nullptr, rows, 0};
        record_gpu(context, 1, 0, 0, 0);
        return;
    }

    auto null_counts = scratch(context, multiply(tiles, sizeof(uint32_t), "take scratch size overflow"), Fill::unfilled);
    const Binding index_validity = indices.validity ? bind(indices.validity, context) : none;
    const Binding value_validity = values.validity ? bind(values.validity, context) : none;
    {
        Batch batch(context);
        batch.dispatch("ma_take_check", params,
                       {index_values, index_validity, value_validity, bind_new(null_counts, context), none}, tiles);
        batch.commit_and_wait();
    }
    if (word(flags, context) & MA_GPU_ERROR_RANGE)
        throw Error(MA_EINVAL, "take index is negative or outside the logical source range");
    uint64_t null_count = 0;
    const uint8_t* counts = read(null_counts.get(), context).data;
    for (uint64_t tile = 0; tile < tiles; ++tile) {
        uint32_t nulls;
        std::memcpy(&nulls, counts + tile * sizeof(nulls), sizeof(nulls));
        null_count += nulls;
    }
    null_counts.reset();

    const uint64_t validity_bytes = null_count != 0 ? cpu::bitmap_bytes(rows) : 0;
    uint64_t capacity = padded_capacity(output_bytes, context);
    if (null_count != 0)
        capacity = add(capacity, padded_capacity(validity_bytes, context), "take combined output capacity overflow");
    auto reservation = reserve(context, capacity);
    auto result_values = allocate_reserved(context, reservation, output_bytes, Fill::device_unfilled);
    BufferPtr result_validity;
    if (null_count != 0) result_validity = allocate_reserved(context, reservation, validity_bytes, Fill::device_unfilled);
    {
        Batch batch(context);
        if (result_validity) {
            batch.dispatch(kernel("ma_take_gather_valid_w", width).c_str(), params,
                           {index_values, index_validity, value_validity, source, bind_new(result_values, context),
                            bind_new(result_validity, context)},
                           tiles);
            batch.commit_async({result_values.get(), result_validity.get()});
        } else {
            batch.dispatch(kernel("ma_take_gather_w", width).c_str(), params,
                           {index_values, index_validity, value_validity, source, bind_new(result_values, context)},
                           tiles);
            batch.commit_async({result_values.get()});
        }
    }
    out = {result_values.release(), result_validity.release(), rows, null_count};
    record_gpu(context, 1, 0, 0, 0);
}

BufferPtr exclusive_scan_u64(ma_context* context, const ma_buffer* values, uint64_t byte_offset, uint64_t length,
                             bool include_total) {
    require_gpu(context, length);
    const uint64_t output_bytes = multiply(add(length, include_total, "scan output length overflow"),
                                           sizeof(uint64_t), "scan output size overflow");
    if (length == 0) { // [] or [0], from zeroed storage
        auto result = allocate(context, output_bytes, Fill::zero);
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    const MAScanParams params{length, element_offset(values, context, byte_offset, sizeof(uint64_t)),
                              groups(length, MA_SCAN_TILE), include_total ? 1u : 0u, 0};
    auto sums = scratch(context, multiply(params.tiles + 1, sizeof(uint64_t), "scan scratch size overflow"),
                        Fill::unfilled);
    auto flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
    const Binding input = bind(values, context);
    BufferPtr result;
    try {
        result = allocate(context, output_bytes, Fill::device_unfilled);
    } catch (const Error& err) {
        if (err.status != MA_EOOM) throw;
        result.reset();
        Batch batch(context);
        batch.dispatch("ma_scan_u64_reduce", params, {input, bind_new(sums, context), bind_new(flags, context)},
                       params.tiles);
        batch.dispatch("ma_scan_u64_partials", params, {bind_new(sums, context), bind_new(flags, context)}, 1);
        batch.commit_and_wait();
        if (word(flags, context) & MA_GPU_ERROR_OVERFLOW) throw Error(MA_EOVERFLOW, "uint64 scan total overflow");
        throw;
    }
    {
        Batch batch(context);
        batch.dispatch("ma_scan_u64_reduce", params, {input, bind_new(sums, context), bind_new(flags, context)},
                       params.tiles);
        batch.dispatch("ma_scan_u64_partials", params, {bind_new(sums, context), bind_new(flags, context)}, 1);
        batch.dispatch("ma_scan_u64_apply", params, {input, bind_new(sums, context), bind_new(result, context)},
                       params.tiles);
        batch.commit_and_wait();
    }
    if (word(flags, context) & MA_GPU_ERROR_OVERFLOW) {
        result.reset();
        throw Error(MA_EOVERFLOW, "uint64 scan total overflow");
    }
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

// ---- LSD radix passes (shared through gpu_internal.hpp & gpu_scan_u32.hpp) --

void encode_global_histograms(Batch& batch, Binding keys, uint32_t key_width, const MARadixParams& params,
                              Binding histogram, Binding flags) {
    batch.dispatch(kernel("ma_radix_global_k", key_width).c_str(), params, {keys, histogram, flags},
                   std::min<uint64_t>(params.tiles, histogram_groups));
}

void encode_global_histograms_ext(Batch& batch, Binding keys, uint32_t key_width, const MARadixExtParams& params,
                                  Binding histogram, Binding flags, const Binding* tile_d0) {
    const uint64_t grid = std::min<uint64_t>(params.tiles, histogram_groups);
    if (tile_d0) {
        batch.dispatch(kernel("ma_radix_global_d0_k", key_width).c_str(), params,
                       {keys, histogram, flags, *tile_d0}, grid);
    } else {
        batch.dispatch(kernel("ma_radix_global_ext_k", key_width).c_str(), params, {keys, histogram, flags}, grid);
    }
}

std::vector<uint32_t> radix_pass_digits(const BufferPtr& histogram, ma_context* context, uint64_t count,
                                        uint32_t digits) {
    const uint8_t* counts = read(histogram.get(), context).data; // one host view, not one per bucket
    std::vector<uint32_t> passes;
    for (uint32_t digit = 0; digit < digits; ++digit) {
        bool shared = false;
        for (uint32_t bucket = 0; bucket < MA_RADIX_BUCKETS && !shared; ++bucket) {
            uint32_t keys;
            std::memcpy(&keys, counts + (uint64_t{digit} * MA_RADIX_BUCKETS + bucket) * sizeof(keys), sizeof(keys));
            shared = keys == count;
        }
        if (!shared) passes.push_back(digit);
    }
    return passes;
}

MAScanParams radix_offset_scan(uint64_t tiles) {
    const uint64_t offset_count = MA_RADIX_BUCKETS * tiles;
    return {offset_count, 0, groups(offset_count, MA_SCAN_TILE), 0, 0};
}

void encode_radix_passes(Batch& batch, ma_context* context, const MARadixParams& params, uint32_t key_width,
                         uint32_t value_width, const std::vector<uint32_t>& digits, const RadixBuffers& buffers) {
    if (digits.size() > 1 && (!buffers.scratch_keys || !buffers.scratch_values))
        throw Error(MA_EBACKEND, "internal radix sort has no ping-pong scratch");
    const MAScanParams scan = radix_offset_scan(params.tiles);
    const std::string tile_kernel = kernel("ma_radix_tile_k", key_width);
    const std::string scatter = kernel("ma_radix_scatter_k", key_width) + kernel("_v", value_width);
    const Binding counts = buffers.counts, sums = buffers.sums, scan_flags = buffers.scan_flags;
    Binding source_keys = buffers.source_keys, source_values = buffers.source_values;
    MARadixParams step = params;
    for (size_t pass = 0; pass < digits.size(); ++pass) {
        // Ping-pong so that the last pass writes the targets.
        const bool last = (digits.size() - 1 - pass) % 2 == 0;
        const Binding target_keys = bind_new(last ? buffers.target_keys : buffers.scratch_keys, context);
        const Binding target_values = bind_new(last ? buffers.target_values : buffers.scratch_values, context);
        step.shift = digits[pass] * 8;
        batch.dispatch(tile_kernel.c_str(), step, {source_keys, counts}, params.tiles);
        batch.dispatch("ma_scan_u64_reduce", scan, {counts, sums, scan_flags}, scan.tiles);
        batch.dispatch("ma_scan_u64_partials", scan, {sums, scan_flags}, 1);
        batch.dispatch("ma_scan_u64_apply", scan, {counts, sums, counts}, scan.tiles);
        batch.dispatch(scatter.c_str(), step, {source_keys, source_values, counts, target_keys, target_values},
                       params.tiles);
        source_keys = target_keys;
        source_values = target_values;
        step.key_offset = step.value_offset = 0;
        step.iota_values = 0;
    }
}

void encode_radix_passes_u32(Batch& batch, ma_context* context, const MARadixExtParams& params, uint32_t key_width,
                             uint32_t value_width, const std::vector<uint32_t>& digits,
                             const RadixExtBuffers& buffers) {
    if (digits.size() > 1 && (!buffers.scratch_keys || !buffers.scratch_values))
        throw Error(MA_EBACKEND, "internal radix sort has no ping-pong scratch");
    if ((buffers.write_final_keys || digits.size() > 2) && !buffers.target_keys)
        throw Error(MA_EBACKEND, "internal radix sort has no target key buffer");
    const MAScanParams scan = radix_offset_scan(params.tiles);
    const std::string tile_kernel = kernel("ma_radix_tile_u32_k", key_width);
    const std::string scatter_full = kernel("ma_radix_scatter_u32_k", key_width) + kernel("_v", value_width);
    const std::string scatter_nokey = kernel("ma_radix_scatter_u32_nokey_k", key_width) + kernel("_v", value_width);
    const std::string scatter_widen = kernel("ma_radix_scatter_u32_widen_k", key_width);
    const Binding counts = buffers.counts, sums = buffers.sums, scan_flags = buffers.scan_flags;
    Binding source_keys = buffers.source_keys, source_values = buffers.source_values;
    MARadixExtParams step = params;
    for (size_t pass = 0; pass < digits.size(); ++pass) {
        const bool is_final = (pass + 1 == digits.size());
        const bool use_target = ((digits.size() - 1 - pass) % 2 == 0);
        const bool write_keys = !is_final || buffers.write_final_keys;
        const bool widen = is_final && buffers.widen_final_u64;
        const Binding target_keys =
            write_keys ? bind_new(use_target ? buffers.target_keys : buffers.scratch_keys, context) : scan_flags;
        const Binding target_values = bind_new(use_target ? buffers.target_values : buffers.scratch_values, context);
        step.shift = digits[pass] * 8;
        if (!(pass == 0 && buffers.has_tile_d0 && digits[0] == params.shift)) {
            batch.dispatch(tile_kernel.c_str(), step, {source_keys, counts}, params.tiles);
        }
        batch.dispatch("ma_scan_u32_reduce", scan, {counts, sums, scan_flags}, scan.tiles);
        batch.dispatch("ma_scan_u32_partials", scan, {sums, scan_flags}, 1);
        batch.dispatch("ma_scan_u32_apply", scan, {counts, sums, counts}, scan.tiles);
        const std::string& scatter_name = widen ? scatter_widen : (write_keys ? scatter_full : scatter_nokey);
        batch.dispatch(scatter_name.c_str(), step, {source_keys, source_values, counts, target_keys, target_values},
                       params.tiles);
        source_keys = target_keys;
        source_values = target_values;
        step.key_offset = step.value_offset = params.out_offset;
        step.flags &= ~MA_RADIX_FLAG_IOTA_VALUES;
    }
}

// ---- S6: 2-level 8b+8b + indirect Pass 2b MSD sort --------------------------

static_assert(sizeof(MAMsdTask) == 16 && sizeof(MAMsdTile) == 16 && sizeof(MAMsdBucketMeta) == 16 &&
                  sizeof(MAMsdParams) == 40,
              "MSD kernel parameter sizes must match MSL");

constexpr uint32_t kMsdMaxHugePerBucketTasks = 16u;

bool msd_predict_dtop(uint64_t count, uint32_t key_width, uint32_t total_digits) noexcept {
    if (count < 262144ull || count > (1ull << 30)) return false;
    return key_width == 8u ? (count <= (48ull << 20) ? total_digits >= 4u : total_digits >= 5u)
                           : (total_digits == 4u && count <= (32ull << 20));
}

bool msd_admitted(uint64_t count, uint32_t key_width, size_t active_digits, const uint32_t* hist_dtop,
                  const uint32_t* hist_d2) noexcept {
    if (!hist_dtop || !hist_d2 || !msd_predict_dtop(count, key_width, static_cast<uint32_t>(active_digits)))
        return false;
    auto hist_stats = [](const uint32_t* h) noexcept {
        uint32_t non_empty = 0;
        uint32_t max_cnt = 0;
        double sum_sq = 0.0;
        for (uint32_t b = 0; b < MA_RADIX_BUCKETS; ++b) {
            const uint32_t c = h[b];
            if (c != 0u) {
                ++non_empty;
                if (c > max_cnt) max_cnt = c;
                const double dc = static_cast<double>(c);
                sum_sq += dc * dc;
            }
        }
        return std::tuple{non_empty, max_cnt, sum_sq};
    };
    const auto [ne1, max1, sq1] = hist_stats(hist_dtop);
    const auto [ne2, max2, sq2] = hist_stats(hist_d2);
    if (ne1 < 32u || max1 > count / 4u) return false;
    if (ne2 < 32u || max2 > count / 4u) return false;
    // Estimate expected weighted L2 sub-bucket size count / (N_eff(d_top) * N_eff(d2))
    // under marginal independence; reject when it exceeds Pass 2b's 16,384-row work_mid cap
    // (e.g. packed low-cardinality multi-key slices that would spill into CB3 work_huge).
    const double dcount = static_cast<double>(count);
    const double est_weighted_l2 = (sq1 / dcount) * (sq2 / dcount) / dcount;
    constexpr double kMsdMidCap = 16384.0;
    if (est_weighted_l2 > kMsdMidCap) return false;
    // Fast 1-multiply guard against single/few hot d_top or d2 buckets (e.g. bimodal 10%
    // hot bucket at 64M) whose marginal independent L2 cells exceed Pass 2b's 16,384-row
    // work_mid cap, which would otherwise trigger CB3 full-array LSD after a wasted MSD pass.
    // Soft cap 15,360 (~8 sigma below 16,384) absorbs Poisson fluctuations near the cutoff.
    constexpr double kMsdMidSoftCap = 15360.0;
    const double huge_thresh = kMsdMidSoftCap * dcount;
    if (static_cast<double>(max1) * static_cast<double>(max2) > huge_thresh) {
        uint32_t est_huge = 0u;
        for (uint32_t b1 = 0; b1 < MA_RADIX_BUCKETS; ++b1) {
            const double c1 = static_cast<double>(hist_dtop[b1]);
            if (c1 <= kMsdMidSoftCap) continue;
            for (uint32_t b2 = 0; b2 < MA_RADIX_BUCKETS; ++b2) {
                if (c1 * static_cast<double>(hist_d2[b2]) > huge_thresh) {
                    if (++est_huge > kMsdMaxHugePerBucketTasks) return false;
                }
            }
        }
    }
    return true;
}

bool try_run_msd_sort_u32(Batch& batch, ma_context* context, const MARadixExtParams& params, uint32_t key_width,
                          uint32_t value_width, const std::vector<uint32_t>& passes, const uint32_t* hist_dtop,
                          const uint32_t* hist_d2, Binding source_keys, Binding source_values,
                          const ma_buffer* target_keys, const ma_buffer* target_values, const ma_buffer* key_buf_a,
                          const ma_buffer* key_buf_b, const ma_buffer* pos_buf_a, const ma_buffer* pos_buf_b_existing,
                          Binding offsets, Binding sums, Binding scan_flags, bool write_final_keys,
                          bool widen_final_u64, bool has_tile_dtop, bool commit_cb3_async,
                          const std::vector<const ma_buffer*>& async_outputs) {
    if (!msd_admitted(params.count, key_width, passes.size(), hist_dtop, hist_d2)) return false;
    if (widen_final_u64 && (value_width != sizeof(uint32_t) || write_final_keys)) return false;
    if (!key_buf_a || !pos_buf_a || !target_values || (write_final_keys && !target_keys)) return false;

    const uint64_t count = params.count;
    const uint32_t d_top = passes.back();
    const uint32_t d2 = passes[passes.size() - 2];

    std::array<MAMsdBucketMeta, MA_RADIX_BUCKETS> metas{};
    std::vector<MAMsdTask> init_256;
    std::vector<MAMsdTask> init_1k;
    std::vector<MAMsdTile> l2_small;
    std::vector<MAMsdTile> l2_tiles;
    uint32_t running = 0;
    uint32_t total_l2_tiles = 0;
    for (uint32_t b = 0; b < MA_RADIX_BUCKETS; ++b) {
        const uint32_t c = hist_dtop[b];
        if (c == 0u) continue;
        if (c <= 256u) {
            init_256.push_back({running, c, 0u, 0u});
        } else if (c <= 1024u) {
            init_1k.push_back({running, c, 0u, 0u});
        } else if (c <= 8192u) {
            l2_small.push_back({b, running, c, 0u});
        } else {
            const uint32_t nt = static_cast<uint32_t>(groups(c, MA_RADIX_TILE));
            metas[b] = {running, c, total_l2_tiles, nt};
            for (uint32_t t = 0; t < nt; ++t) {
                const uint32_t off = t * MA_RADIX_TILE;
                l2_tiles.push_back({b, running + off, std::min<uint32_t>(MA_RADIX_TILE, c - off), t});
            }
            total_l2_tiles += nt;
        }
        running += c;
    }
    if (uint64_t{running} != count) return false;

    const bool need_l2 = !l2_small.empty() || !l2_tiles.empty();
    const uint64_t ring_cap = std::min<uint64_t>(count, 65536ull + count / 256ull);
    const uint64_t max_copy = need_l2 ? ring_cap : 1ull;
    const uint64_t max_256 = need_l2 ? ring_cap : std::max<uint64_t>(1ull, init_256.size());
    const uint64_t max_1k = need_l2
                                ? std::min<uint64_t>(ring_cap, std::max<uint64_t>(256ull, count / 257ull + 256ull))
                                : std::max<uint64_t>(1ull, init_1k.size());
    const uint64_t max_mid = need_l2 ? std::max<uint64_t>(1ull, std::min<uint64_t>(65536ull, count / 1025ull)) : 1ull;
    const uint64_t max_huge = need_l2 ? uint64_t{MA_MSD_MAX_HUGE} : 1ull;

    // Allocate all extra MSD scratch before encoding any dispatch; MA_EOOM
    // unwinds cleanly with zero bytes held and falls back to LSD.
    BufferPtr owned_key_b, owned_pos_b, owned_l2_counts, sub_bits;
    BufferPtr work_256, work_copy, work_1k, work_huge, work_mid, ind_args;
    BufferPtr meta_buf, tiles_buf, small_buf;
    try {
        if (need_l2 && !key_buf_b) {
            owned_key_b = scratch(context, multiply(count, key_width, "sort scratch size overflow"),
                                  Fill::scratch_uninitialized);
        }
        if (need_l2 && !pos_buf_b_existing) {
            owned_pos_b = scratch(context, multiply(count, value_width, "sort scratch size overflow"),
                                  Fill::scratch_uninitialized);
        }
        if (total_l2_tiles > params.tiles) {
            owned_l2_counts = scratch(context,
                                      multiply(uint64_t{total_l2_tiles} * MA_RADIX_BUCKETS, sizeof(uint32_t),
                                               "sort scratch size overflow"),
                                      Fill::scratch_uninitialized);
        }
        if (need_l2) {
            // 65,536 * uint4 (1.0 MiB <= 2 MiB Apple7 atomic cap), zero-initialized via blit.
            sub_bits = scratch(context, uint64_t{MA_RADIX_BUCKETS} * MA_RADIX_BUCKETS * 4u * sizeof(uint32_t),
                               Fill::device_zero);
        }
        work_256 = scratch(context, multiply(max_256, sizeof(MAMsdTask), "sort scratch size overflow"),
                           Fill::scratch_uninitialized);
        work_copy = scratch(context, multiply(max_copy, sizeof(MAMsdTask), "sort scratch size overflow"),
                            Fill::scratch_uninitialized);
        work_1k = scratch(context, multiply(max_1k, sizeof(MAMsdTask), "sort scratch size overflow"),
                          Fill::scratch_uninitialized);
        work_huge = scratch(context, multiply(max_huge, sizeof(MAMsdTask), "sort scratch size overflow"),
                            Fill::scratch_uninitialized);
        work_mid = scratch(context, multiply(max_mid, sizeof(MAMsdTask), "sort scratch size overflow"),
                           Fill::scratch_uninitialized);
        ind_args = scratch(context, MA_MSD_IND_WORDS * sizeof(uint32_t), Fill::scratch_uninitialized);
        if (!l2_tiles.empty()) {
            meta_buf = scratch(context, metas.size() * sizeof(MAMsdBucketMeta), Fill::scratch_uninitialized);
            tiles_buf = scratch(context, multiply(l2_tiles.size(), sizeof(MAMsdTile), "sort scratch size overflow"),
                                Fill::scratch_uninitialized);
        }
        if (!l2_small.empty()) {
            small_buf = scratch(context, multiply(l2_small.size(), sizeof(MAMsdTile), "sort scratch size overflow"),
                                Fill::scratch_uninitialized);
        }
    } catch (const Error& err) {
        if (err.status != MA_EOOM) throw;
        return false;
    }

    uint32_t ind_init[MA_MSD_IND_WORDS] = {
        0u, 1u, 1u, 0u,
        static_cast<uint32_t>(init_256.size()), 1u, 1u, 0u,
        static_cast<uint32_t>(init_1k.size()), 1u, 1u, 0u,
        0u, 1u, 1u, 0u,
        0u, 1u, 1u, 0u,
    };
    std::memcpy(mutable_data(ind_args.get()), ind_init, sizeof(ind_init));
    if (!init_256.empty())
        std::memcpy(mutable_data(work_256.get()), init_256.data(), init_256.size() * sizeof(MAMsdTask));
    if (!init_1k.empty())
        std::memcpy(mutable_data(work_1k.get()), init_1k.data(), init_1k.size() * sizeof(MAMsdTask));
    if (!l2_tiles.empty()) {
        std::memcpy(mutable_data(meta_buf.get()), metas.data(), metas.size() * sizeof(MAMsdBucketMeta));
        std::memcpy(mutable_data(tiles_buf.get()), l2_tiles.data(), l2_tiles.size() * sizeof(MAMsdTile));
    }
    if (!l2_small.empty()) {
        std::memcpy(mutable_data(small_buf.get()), l2_small.data(), l2_small.size() * sizeof(MAMsdTile));
    }

    const ma_buffer* kb_ptr = need_l2 ? (key_buf_b ? key_buf_b : owned_key_b.get()) : key_buf_a;
    const ma_buffer* pb_ptr = need_l2 ? (pos_buf_b_existing ? pos_buf_b_existing : owned_pos_b.get()) : pos_buf_a;
    const Binding ka = bind_new(key_buf_a, context);
    const Binding kb = bind_new(kb_ptr, context);
    const Binding pa = bind_new(pos_buf_a, context);
    const Binding pb = bind_new(pb_ptr, context);
    const Binding out_k = write_final_keys ? bind_new(target_keys, context) : ka;
    const Binding out_v = bind_new(target_values, context);
    const Binding ind_b = bind_new(ind_args, context);
    const Binding wc = bind_new(work_copy, context);
    const Binding w256 = bind_new(work_256, context);
    const Binding w1k = bind_new(work_1k, context);
    const Binding wmid = bind_new(work_mid, context);
    const Binding whuge = bind_new(work_huge, context);

    // Pass 1 (d_top -> keys_a, pos_a).
    MARadixExtParams p1 = params;
    p1.shift = d_top * 8u;
    p1.out_offset = 0u;
    if (!has_tile_dtop) {
        batch.dispatch(kernel("ma_radix_tile_u32_k", key_width).c_str(), p1, {source_keys, offsets}, params.tiles);
    }
    const MAScanParams scan = radix_offset_scan(params.tiles);
    batch.dispatch("ma_scan_u32_reduce", scan, {offsets, sums, scan_flags}, scan.tiles);
    batch.dispatch("ma_scan_u32_partials", scan, {sums, scan_flags}, 1);
    batch.dispatch("ma_scan_u32_apply", scan, {offsets, sums, offsets}, scan.tiles);
    const std::string p1_scatter = kernel("ma_radix_scatter_u32_k", key_width) + kernel("_v", value_width);
    batch.dispatch(p1_scatter.c_str(), p1, {source_keys, source_values, offsets, ka, pa}, params.tiles);

    // Pass 2 (d2 -> keys_b, pos_b), tiled by ascending L1 bucket b for L2 residency.
    MAMsdParams mp{params.flip_mask,
                   d2 * 8u,
                   write_final_keys ? MA_MSD_FLAG_WRITE_KEYS : 0u,
                   0u,
                   static_cast<uint32_t>(max_copy),
                   static_cast<uint32_t>(max_256),
                   static_cast<uint32_t>(max_1k),
                   static_cast<uint32_t>(max_mid),
                   static_cast<uint32_t>(max_huge)};
    if (!l2_small.empty()) {
        mp.tile_count = static_cast<uint32_t>(l2_small.size());
        const std::string stg = kernel("ma_msd_l2_single_tg_k", key_width) + kernel("_v", value_width);
        batch.dispatch(stg.c_str(), mp,
                       {ka, pa, bind_new(small_buf, context), bind_new(sub_bits, context), kb, pb, ind_b, wc, w256,
                        w1k, wmid, whuge},
                       mp.tile_count);
    }
    if (!l2_tiles.empty()) {
        mp.tile_count = static_cast<uint32_t>(l2_tiles.size());
        const Binding l2c = owned_l2_counts ? bind_new(owned_l2_counts, context) : offsets;
        const Binding tb = bind_new(tiles_buf, context);
        const Binding mb = bind_new(meta_buf, context);
        const Binding sb = bind_new(sub_bits, context);
        batch.dispatch(kernel("ma_msd_l2_tile_k", key_width).c_str(), mp, {ka, tb, mb, l2c, sb}, mp.tile_count);
        batch.dispatch("ma_msd_l2_scan", mp, {mb, l2c, sb, ind_b, wc, w256, w1k, wmid, whuge}, MA_RADIX_BUCKETS);
        const std::string l2s = kernel("ma_msd_l2_scatter_k", key_width) + kernel("_v", value_width);
        batch.dispatch(l2s.c_str(), mp, {ka, pa, tb, mb, l2c, kb, pb}, mp.tile_count);
    }

    // Pass 2b (indirect): split mid buckets (1025..16384) B -> A.
    if (need_l2) {
        const std::string mid = kernel("ma_msd_split_mid_k", key_width) + kernel("_v", value_width);
        batch.dispatch_indirect(mid.c_str(), mp,
                                {kb, pb, bind_new(sub_bits, context), wmid, ka, pa, ind_b, wc, w256, w1k, whuge},
                                ind_b, uint64_t{MA_MSD_IND_MID} * sizeof(uint32_t));
    }

    // Pass 3 (indirect): coalesced copy for constant sub-buckets + 4-bit in-TG local LSD.
    const std::string vsuf = widen_final_u64 ? std::string("_widen") : kernel("_v", value_width);
    if (need_l2) {
        batch.dispatch_indirect((kernel("ma_msd_copy_const_k", key_width) + vsuf).c_str(), mp,
                                {wc, ka, pa, kb, pb, out_k, out_v}, ind_b,
                                uint64_t{MA_MSD_IND_COPY} * sizeof(uint32_t));
    }
    if (need_l2 || !init_256.empty()) {
        batch.dispatch_indirect((kernel("ma_msd_local_k", key_width) + "_256" + vsuf).c_str(), mp,
                                {w256, ka, pa, kb, pb, out_k, out_v}, ind_b,
                                uint64_t{MA_MSD_IND_256} * sizeof(uint32_t));
    }
    if (need_l2 || !init_1k.empty()) {
        batch.dispatch_indirect((kernel("ma_msd_local_k", key_width) + "_1k" + vsuf).c_str(), mp,
                                {w1k, ka, pa, kb, pb, out_k, out_v}, ind_b,
                                uint64_t{MA_MSD_IND_1K} * sizeof(uint32_t));
    }

    if (!need_l2) {
        if (commit_cb3_async) batch.commit_async(async_outputs);
        else batch.commit_and_wait();
        return true;
    }

    batch.commit_and_wait();
    const uint32_t huge_cnt = word(ind_args, context, MA_MSD_IND_HUGE);
    if (huge_cnt == 0u) return true;

    // CB3: adversarial prefix skew fallback.
    // When many buckets spill to work_huge (e.g. correlated (d_top, d2) bypassing marginal
    // histograms), avoid launching O(huge_cnt * remaining_passes) tiny per-bucket LSD loops:
    // (kb, pb) holds all l2_small/l2_tiles rows untouched by Pass 2b/Pass 3, so copying the
    // <= 256 small L1 buckets (init_256 + init_1k) from (ka, pa) into (kb, pb) in one dispatch
    // lets a single full-array LSD over `passes` complete in <= 5 * D + 1 dispatches.
    const bool can_full_lsd = (kb_ptr != key_buf_a) && (pb_ptr != pos_buf_a) &&
                              (kb_ptr != target_keys) && (pb_ptr != target_values) &&
                              (key_buf_a != target_keys) && (pos_buf_a != target_values);
    const bool use_full_lsd = (huge_cnt > kMsdMaxHugePerBucketTasks) && can_full_lsd;
    if (!use_full_lsd && huge_cnt > max_huge) throw Error(MA_EBACKEND, "internal MSD huge-bucket ring overflow");

    sub_bits.reset();
    owned_l2_counts.reset();
    meta_buf.reset();
    tiles_buf.reset();
    small_buf.reset();
    work_256.reset();
    work_1k.reset();
    work_mid.reset();
    ind_args.reset();

    Batch cb3(context);
    if (use_full_lsd) {
        work_huge.reset();
        std::vector<MAMsdTask> init_tasks;
        init_tasks.reserve(init_256.size() + init_1k.size());
        init_tasks.insert(init_tasks.end(), init_256.begin(), init_256.end());
        init_tasks.insert(init_tasks.end(), init_1k.begin(), init_1k.end());
        if (!init_tasks.empty()) {
            std::memcpy(mutable_data(work_copy.get()), init_tasks.data(), init_tasks.size() * sizeof(MAMsdTask));
            MAMsdParams cp = mp;
            cp.flags = MA_MSD_FLAG_WRITE_KEYS;
            cp.max_copy = static_cast<uint32_t>(init_tasks.size());
            const std::string cpy_name = kernel("ma_msd_copy_const_k", key_width) + kernel("_v", value_width);
            cb3.dispatch(cpy_name.c_str(), cp, {wc, ka, pa, ka, pa, kb, pb}, init_tasks.size());
        } else {
            work_copy.reset();
        }
        const bool odd_passes = (passes.size() % 2u) == 1u;
        const ma_buffer* lsd_tgt_k = write_final_keys ? target_keys : (odd_passes ? key_buf_a : kb_ptr);
        const ma_buffer* lsd_scr_k = write_final_keys ? key_buf_a : (odd_passes ? kb_ptr : key_buf_a);
        const MARadixExtParams fp{count, 0u, 0u, params.flip_mask, params.tiles, 0u,
                                  params.key_bits, params.digits,
                                  write_final_keys ? MA_RADIX_FLAG_WRITE_KEYS : 0u, 0u};
        encode_radix_passes_u32(cb3, context, fp, key_width, value_width, passes,
                                {kb, pb, lsd_tgt_k, target_values, lsd_scr_k, pos_buf_a, offsets, sums, scan_flags,
                                 write_final_keys, widen_final_u64, false});
    } else {
        work_copy.reset();
        std::vector<MAMsdTask> huge_tasks(huge_cnt);
        std::memcpy(huge_tasks.data(), read(work_huge.get(), context).data, uint64_t{huge_cnt} * sizeof(MAMsdTask));
        work_huge.reset();

        const std::vector<uint32_t> pre_passes(passes.begin(), passes.end() - 3);
        const std::vector<uint32_t> last_pass{passes[passes.size() - 3]};
        const bool pre_odd = (pre_passes.size() % 2u) == 1u;
        for (const auto& task : huge_tasks) {
            if (task.count == 0u) continue;
            const bool src_is_b = (task.flags & MA_MSD_TASK_SRC_B) != 0u;
            const ma_buffer* src_k = src_is_b ? kb_ptr : key_buf_a;
            const ma_buffer* src_p = src_is_b ? pb_ptr : pos_buf_a;
            const ma_buffer* oth_k = src_is_b ? key_buf_a : kb_ptr;
            const ma_buffer* oth_p = src_is_b ? pos_buf_a : pb_ptr;
            const uint32_t sub_tiles = static_cast<uint32_t>(groups(task.count, MA_RADIX_TILE));
            MARadixExtParams sp{task.count, task.base, task.base, params.flip_mask, sub_tiles, 0u,
                                params.key_bits, params.digits, MA_RADIX_FLAG_WRITE_KEYS, task.base};
            const ma_buffer* mid_tgt_k = pre_odd ? oth_k : src_k;
            const ma_buffer* mid_tgt_p = pre_odd ? oth_p : src_p;
            const ma_buffer* mid_scr_k = pre_odd ? src_k : oth_k;
            const ma_buffer* mid_scr_p = pre_odd ? src_p : oth_p;
            if (!pre_passes.empty()) {
                encode_radix_passes_u32(cb3, context, sp, key_width, value_width, pre_passes,
                                        {bind_new(src_k, context), bind_new(src_p, context), mid_tgt_k, mid_tgt_p,
                                         mid_scr_k, mid_scr_p, offsets, sums, scan_flags, true, false, false});
            } else {
                mid_tgt_k = src_k;
                mid_tgt_p = src_p;
            }
            sp.flags = write_final_keys ? MA_RADIX_FLAG_WRITE_KEYS : 0u;
            encode_radix_passes_u32(cb3, context, sp, key_width, value_width, last_pass,
                                    {bind_new(mid_tgt_k, context), bind_new(mid_tgt_p, context), target_keys,
                                     target_values, nullptr, nullptr, offsets, sums, scan_flags, write_final_keys,
                                     widen_final_u64, false});
        }
    }
    if (commit_cb3_async) cb3.commit_async(async_outputs);
    else cb3.commit_and_wait();
    return true;
}

// ---- sorting ----------------------------------------------------------------

void sort_pairs(ma_context* context, const ma_fixed_width_view& keys, const ma_fixed_width_view* values,
                uint32_t key_bits, ma_sort_pairs_result& out) {
    const uint64_t count = keys.length, key_width = keys.byte_width;
    const uint64_t value_width = values ? values->byte_width : sizeof(uint64_t);
    require_gpu(context, count);
    const uint64_t key_bytes = multiply(count, key_width, "sort key size overflow");
    const uint64_t value_bytes = multiply(count, value_width, "sort value size overflow");
    if (count == 0) {
        auto reservation = reserve(context, add(padded_capacity(0, context), padded_capacity(0, context),
                                                "sort output capacity overflow"));
        auto sorted_keys = allocate_reserved(context, reservation, 0, Fill::device_zero);
        auto sorted_values = allocate_reserved(context, reservation, 0, Fill::device_zero);
        out = {sorted_keys.release(), sorted_values.release(), 0};
        record_gpu(context, 1, 0, 0, 0);
        return;
    }

    const uint64_t tiles = groups(count, MA_RADIX_TILE);
    const uint32_t digits = (key_bits + 7) / 8;
    const uint64_t k_off = element_offset(keys.values, context, keys.values_offset, key_width);
    const uint64_t v_off = values ? element_offset(values->values, context, values->values_offset, value_width) : 0;
    const MARadixExtParams ext_params{
        count, k_off, v_off, 0ull, static_cast<uint32_t>(tiles), 0, key_bits, digits,
        (values ? 0u : MA_RADIX_FLAG_IOTA_VALUES) | MA_RADIX_FLAG_WRITE_KEYS, 0u};
    auto histogram = scratch(context, digits * MA_RADIX_BUCKETS * sizeof(uint32_t), Fill::zero);
    auto flags = scratch(context, sizeof(uint32_t), Fill::zero);
    const Binding input_keys = bind(keys.values, context);
    // Without values the first pass writes source positions and never reads this.
    const Binding input_values = values ? bind(values->values, context) : bind_new(flags, context);
    {
        Batch batch(context);
        encode_global_histograms_ext(batch, input_keys, static_cast<uint32_t>(key_width), ext_params,
                                     bind_new(histogram, context), bind_new(flags, context));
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

    const MAScanParams scan = radix_offset_scan(tiles);
    BufferPtr offsets, offset_sums, key_scratch, value_scratch;
    if (!passes.empty()) {
        offsets = scratch(context, multiply(scan.count, sizeof(uint32_t), "sort scratch size overflow"),
                          Fill::unfilled);
        offset_sums = scratch(context, multiply(scan.tiles + 1, sizeof(uint32_t), "sort scratch size overflow"),
                              Fill::unfilled);
    }
    if (passes.size() > 1) {
        key_scratch = scratch(context, key_bytes, Fill::unfilled);
        value_scratch = scratch(context, value_bytes, Fill::unfilled);
    }
    auto reservation = reserve(context, add(padded_capacity(key_bytes, context), padded_capacity(value_bytes, context),
                                            "sort output capacity overflow"));
    auto sorted_keys = allocate_reserved(context, reservation, key_bytes, Fill::device_unfilled);
    auto sorted_values = allocate_reserved(context, reservation, value_bytes, Fill::device_unfilled);
    {
        Batch batch(context);
        const Binding output_keys = bind_new(sorted_keys, context), output_values = bind_new(sorted_values, context);
        bool used_msd = false;
        if (passes.empty()) {
            const MARadixParams legacy{count, k_off, v_off, static_cast<uint32_t>(tiles), 0, key_bits, digits,
                                       values ? 0u : 1u, 0};
            MARadixParams copy = legacy;
            copy.value_offset = k_off;
            batch.dispatch(kernel("ma_copy_w", key_width).c_str(), copy, {input_keys, output_keys},
                           groups(count, MA_GPU_THREADS));
            if (values)
                batch.dispatch(kernel("ma_copy_w", value_width).c_str(), legacy, {input_values, output_values},
                               groups(count, MA_GPU_THREADS));
            else
                batch.dispatch("ma_iota_u64", legacy, {output_values}, groups(count, MA_GPU_THREADS));
        } else {
            used_msd = try_run_msd_sort_u32(
                batch, context, ext_params, static_cast<uint32_t>(key_width), static_cast<uint32_t>(value_width),
                passes, hist_dtop.data(), passes.size() >= 2u ? hist_d2.data() : nullptr, input_keys, input_values,
                sorted_keys.get(), sorted_values.get(), key_scratch.get(), nullptr, value_scratch.get(), nullptr,
                bind_new(offsets, context), bind_new(offset_sums, context), bind_new(flags, context), true, false,
                false, true, {sorted_keys.get(), sorted_values.get()});
            if (!used_msd) {
                encode_radix_passes_u32(
                    batch, context, ext_params, static_cast<uint32_t>(key_width), static_cast<uint32_t>(value_width),
                    passes,
                    {input_keys, input_values, sorted_keys.get(), sorted_values.get(), key_scratch.get(),
                     value_scratch.get(), bind_new(offsets, context), bind_new(offset_sums, context),
                     bind_new(flags, context), true, false, false});
            }
        }
        if (!used_msd) batch.commit_async({sorted_keys.get(), sorted_values.get()});
    }
    out = {sorted_keys.release(), sorted_values.release(), count};
    record_gpu(context, 1, 0, 0, 0);
}

void sort_positions(ma_context* context, const ma_buffer* keys, uint32_t key_width, uint32_t key_bits,
                    BufferPtr& positions, uint64_t count) {
    if (!count) return;
    const uint64_t tiles = groups(count, MA_RADIX_TILE);
    const uint32_t digits = (key_bits + 7) / 8;
    BufferPtr gathered;
    if (positions) gathered = scratch(context, multiply(count, key_width, "sort scratch size overflow"), Fill::unfilled);
    const ma_buffer* source = positions ? gathered.get() : keys;
    auto histogram = scratch(context, digits * MA_RADIX_BUCKETS * sizeof(uint32_t), Fill::zero);
    auto flags = scratch(context, sizeof(uint32_t), Fill::zero);
    const bool from_iota = !positions;
    const MARadixExtParams ext_params{
        count, 0, 0, 0ull, static_cast<uint32_t>(tiles), 0, key_bits, digits,
        from_iota ? MA_RADIX_FLAG_IOTA_VALUES : 0u, 0u};
    {
        Batch batch(context);
        if (positions) {
            MATakeParams take{};
            take.rows = take.source_rows = count;
            batch.dispatch(kernel("ma_take_gather_w", key_width).c_str(), take,
                           {bind_new(positions, context), bind_new(flags, context), bind_new(flags, context),
                            bind_new(keys, context), bind_new(gathered, context)},
                           groups(count, MA_GPU_THREADS));
        }
        encode_global_histograms_ext(batch, bind_new(source, context), key_width, ext_params,
                                     bind_new(histogram, context), bind_new(flags, context));
        batch.commit_and_wait();
    }
    if (word(flags, context) & MA_GPU_ERROR_KEY_BITS) throw Error(MA_EBACKEND, "internal sort key exceeds its bits");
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
    if (passes.empty()) return; // every digit shared: the order stands

    const MAScanParams scan = radix_offset_scan(tiles);
    auto offsets = scratch(context, multiply(scan.count, sizeof(uint32_t), "sort scratch size overflow"),
                           Fill::unfilled);
    auto offset_sums = scratch(context, multiply(scan.tiles + 1, sizeof(uint32_t), "sort scratch size overflow"),
                               Fill::unfilled);
    const uint64_t key_bytes = multiply(count, key_width, "sort scratch size overflow");
    const uint32_t internal_val_width = from_iota ? sizeof(uint32_t) : sizeof(uint64_t);
    const uint64_t internal_val_bytes = multiply(count, internal_val_width, "sort scratch size overflow");
    const uint64_t position_bytes = multiply(count, sizeof(uint64_t), "sort output size overflow");
    BufferPtr final_keys, key_scratch, value_scratch;
    if (passes.size() > 2) final_keys = scratch(context, key_bytes, Fill::unfilled);
    if (passes.size() > 1) {
        key_scratch = scratch(context, key_bytes, Fill::unfilled);
        value_scratch = scratch(context, internal_val_bytes, Fill::unfilled);
    }
    auto sorted = allocate(context, position_bytes, Fill::unfilled);
    {
        Batch batch(context);
        const Binding scan_flags = bind_new(flags, context);
        const Binding src_k = bind_new(source, context);
        const Binding src_v = positions ? bind_new(positions, context) : scan_flags;
        const bool used_msd = try_run_msd_sort_u32(
            batch, context, ext_params, key_width, internal_val_width, passes, hist_dtop.data(),
            passes.size() >= 2u ? hist_d2.data() : nullptr, src_k, src_v, nullptr, sorted.get(), final_keys.get(),
            key_scratch.get(), value_scratch.get(), nullptr, bind_new(offsets, context),
            bind_new(offset_sums, context), scan_flags, false, from_iota, false, true, {sorted.get()});
        if (!used_msd) {
            encode_radix_passes_u32(
                batch, context, ext_params, key_width, internal_val_width, passes,
                {src_k, src_v, final_keys.get(), sorted.get(), key_scratch.get(), value_scratch.get(),
                 bind_new(offsets, context), bind_new(offset_sums, context), scan_flags, false, from_iota, false});
            batch.commit_async({sorted.get()});
        }
    }
    positions = std::move(sorted);
}

BufferPtr invert_permutation(ma_context* context, const ma_fixed_width_view& permutation) {
    const uint64_t count = permutation.length, width = permutation.byte_width;
    require_gpu(context, count);
    const uint64_t bytes = multiply(count, width, "inversion output size overflow");
    if (count == 0) {
        auto result = allocate(context, 0, Fill::zero);
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    const MAPermuteParams params{count, count,
                                 element_offset(permutation.values, context, permutation.values_offset, width)};
    const uint64_t seen_bytes = multiply(groups(count, 32), sizeof(uint32_t), "inversion scratch size overflow");
    // Each check initializes both on the GPU via blit fills.
    auto seen = scratch(context, seen_bytes, Fill::unfilled);
    auto flags = scratch(context, 2 * sizeof(uint32_t), Fill::unfilled);
    const Binding source = bind(permutation.values, context);
    const std::string check = kernel("ma_invert_check_w", width);
    const auto run_check = [&](uint64_t rows) {
        MAPermuteParams step = params;
        step.rows = rows;
        Batch batch(context);
        batch.fill(flags.get(), 0, sizeof(uint32_t), 0x00);
        batch.fill(flags.get(), sizeof(uint32_t), sizeof(uint32_t), 0xff);
        batch.fill(seen.get(), 0, seen_bytes, 0x00);
        batch.dispatch(check.c_str(), step, {source, bind_new(seen, context), bind_new(flags, context)},
                       groups(rows, MA_GPU_THREADS));
        batch.commit_and_wait();
        return std::pair{word(flags, context), word(flags, context, 1)};
    };
    const auto throw_if_invalid = [&](uint32_t errors, uint32_t first_out_of_range) {
        if (!errors) return;
        bool repeat = (errors & MA_GPU_ERROR_REPEAT) != 0;
        if (repeat && (errors & MA_GPU_ERROR_RANGE))
            repeat = first_out_of_range > 0 && (run_check(first_out_of_range).first & MA_GPU_ERROR_REPEAT) != 0;
        throw Error(MA_EINVAL, repeat ? "permutation repeats an entry" : "permutation entry is outside its length");
    };
    BufferPtr result;
    try {
        result = allocate(context, bytes, Fill::device_unfilled);
    } catch (const Error& err) {
        if (err.status != MA_EOOM) throw;
        result.reset();
        const auto [errors, first_out_of_range] = run_check(count);
        throw_if_invalid(errors, first_out_of_range);
        throw;
    }
    {
        Batch batch(context);
        batch.fill(flags.get(), 0, sizeof(uint32_t), 0x00);
        batch.fill(flags.get(), sizeof(uint32_t), sizeof(uint32_t), 0xff);
        batch.fill(seen.get(), 0, seen_bytes, 0x00);
        batch.dispatch(kernel("ma_invert_check_scatter_w", width).c_str(), params,
                       {source, bind_new(seen, context), bind_new(flags, context), bind_new(result, context)},
                       groups(count, MA_GPU_THREADS));
        batch.commit_and_wait();
    }
    const uint32_t errors = word(flags, context);
    const uint32_t first_out_of_range = word(flags, context, 1);
    if (errors) {
        result.reset();
        throw_if_invalid(errors, first_out_of_range);
    }
    record_gpu(context, 1, 0, 0, 0);
    return result;
}
} // namespace ma::detail::gpu
