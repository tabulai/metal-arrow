#include "gpu_scan_u32.hpp"

#include <algorithm>
#include <cstring>
#include <string>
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
    auto flags = scratch(context, sizeof(uint32_t), Fill::zero);
    auto null_counts = scratch(context, multiply(tiles, sizeof(uint32_t), "take scratch size overflow"), Fill::unfilled);
    const Binding none = bind_new(flags, context); // stands in for absent optional buffers; never read
    const Binding index_values = bind(indices.values, context);
    const Binding index_validity = indices.validity ? bind(indices.validity, context) : none;
    const Binding value_validity = values.validity ? bind(values.validity, context) : none;
    const Binding source = values.values ? bind(values.values, context) : none;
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
        } else {
            batch.dispatch(kernel("ma_take_gather_w", width).c_str(), params,
                           {index_values, index_validity, value_validity, source, bind_new(result_values, context)},
                           tiles);
        }
        batch.commit_and_wait();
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
    auto flags = scratch(context, sizeof(uint32_t), Fill::zero);
    const Binding input = bind(values, context);
    {
        Batch batch(context);
        batch.dispatch("ma_scan_u64_reduce", params, {input, bind_new(sums, context), bind_new(flags, context)},
                       params.tiles);
        batch.dispatch("ma_scan_u64_partials", params, {bind_new(sums, context), bind_new(flags, context)}, 1);
        batch.commit_and_wait();
    }
    if (word(flags, context) & MA_GPU_ERROR_OVERFLOW) throw Error(MA_EOVERFLOW, "uint64 scan total overflow");
    auto result = allocate(context, output_bytes, Fill::unfilled);
    {
        Batch batch(context);
        batch.dispatch("ma_scan_u64_apply", params, {input, bind_new(sums, context), bind_new(result, context)},
                       params.tiles);
        batch.commit_and_wait();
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
        if (!(pass == 0 && buffers.has_tile_d0 && digits[0] == 0u)) {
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
        step.key_offset = step.value_offset = 0;
        step.flags &= ~MA_RADIX_FLAG_IOTA_VALUES;
    }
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
            encode_radix_passes_u32(
                batch, context, ext_params, static_cast<uint32_t>(key_width), static_cast<uint32_t>(value_width),
                passes,
                {input_keys, input_values, sorted_keys.get(), sorted_values.get(), key_scratch.get(),
                 value_scratch.get(), bind_new(offsets, context), bind_new(offset_sums, context),
                 bind_new(flags, context), true, false, false});
        }
        batch.commit_and_wait();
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
        encode_radix_passes_u32(
            batch, context, ext_params, key_width, internal_val_width, passes,
            {bind_new(source, context), positions ? bind_new(positions, context) : scan_flags,
             final_keys.get(), sorted.get(), key_scratch.get(), value_scratch.get(),
             bind_new(offsets, context), bind_new(offset_sums, context), scan_flags, false, from_iota, false});
        batch.commit_and_wait();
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
    const auto [errors, first_out_of_range] = run_check(count);
    if (errors) {
        bool repeat = (errors & MA_GPU_ERROR_REPEAT) != 0;
        if (repeat && (errors & MA_GPU_ERROR_RANGE))
            repeat = (run_check(first_out_of_range).first & MA_GPU_ERROR_REPEAT) != 0;
        throw Error(MA_EINVAL, repeat ? "permutation repeats an entry" : "permutation entry is outside its length");
    }
    seen.reset();
    auto result = allocate(context, bytes, Fill::unfilled);
    {
        Batch batch(context);
        batch.dispatch(kernel("ma_invert_scatter_w", width).c_str(), params, {source, bind_new(result, context)},
                       groups(count, MA_GPU_THREADS));
        batch.commit_and_wait();
    }
    record_gpu(context, 1, 0, 0, 0);
    return result;
}
} // namespace ma::detail::gpu
