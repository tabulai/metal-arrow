#include "gpu_support.hpp"
#include "ma/detail/gpu.hpp"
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
uint64_t u64(const BufferPtr& buffer, ma_context* context, uint64_t index) {
    uint64_t value;
    std::memcpy(&value, read(buffer.get(), context).data + index * sizeof(value), sizeof(value));
    return value;
}
// The element offset of a view's first value; 0 for an empty view without values.
uint64_t first(const ma_fixed_width_view& view, ma_context* context) {
    return view.values ? element_offset(view.values, context, view.values_offset, view.byte_width) : 0;
}
// Reserves the summed capacities of the present outputs, then allocates each.
template<size_t N> std::array<BufferPtr, N> outputs(ma_context* context, const std::array<uint64_t, N>& bytes,
                                                    const std::array<bool, N>& present, Fill fill) {
    uint64_t capacity = 0;
    for (size_t index = 0; index < N; ++index)
        if (present[index])
            capacity = cpu::add(capacity, padded_capacity(bytes[index], context), "output capacity overflow");
    auto reservation = reserve(context, capacity);
    std::array<BufferPtr, N> result;
    for (size_t index = 0; index < N; ++index)
        if (present[index]) result[index] = allocate_reserved(context, reservation, bytes[index], fill);
    return result;
}
// An exclusive scan of `count` ulong values with their total (count + 1
// outputs), encoded into a batch; its tile sums are scratch.
struct Scan {
    MAScanParams params;
    BufferPtr sums;
};
Scan prepare_scan(ma_context* context, uint64_t count) {
    const MAScanParams params{count, 0, groups(count, MA_SCAN_TILE), 1, 0};
    return {params, allocate(context, multiply(params.tiles + 1, sizeof(uint64_t), "scan scratch size overflow"),
                             Fill::unfilled)};
}
void encode_scan(Batch& batch, ma_context* context, const Scan& scan, Binding input, Binding output, Binding flags) {
    const Binding sums = bind_new(scan.sums, context);
    batch.dispatch("ma_scan_u64_reduce", scan.params, {input, sums, flags}, scan.params.tiles);
    batch.dispatch("ma_scan_u64_partials", scan.params, {sums, flags}, 1);
    batch.dispatch("ma_scan_u64_apply", scan.params, {input, sums, output}, scan.params.tiles);
}

// Stable source positions (position_width 4 or 8) of `count` keys by their
// low key_bits bits, digits XORed with flip. A key with a higher bit set
// returns MA_EINVAL before the output is reserved. Scratch: digit counts, a
// sorted key copy, 256 tile offsets per 4096 keys, and a key and position
// ping-pong copy when two or more digit passes run.
BufferPtr radix_order(ma_context* context, Binding keys, uint64_t key_offset, uint32_t key_width, uint32_t key_bits,
                      uint32_t flip, uint32_t position_width, uint64_t count) {
    const uint64_t tiles = groups(count, MA_RADIX_TILE);
    const uint32_t digits = (key_bits + 7) / 8;
    const MARadixParams params{count, key_offset, 0, static_cast<uint32_t>(tiles), 0, key_bits, digits, 1, flip};
    auto histogram = allocate(context, MA_RADIX_MAX_DIGITS * MA_RADIX_BUCKETS * sizeof(uint32_t), Fill::zero);
    auto flags = allocate(context, sizeof(uint32_t), Fill::zero);
    {
        Batch batch(context);
        batch.dispatch(kernel("ma_radix_global_k", key_width).c_str(), params,
                       {keys, bind_new(histogram, context), bind_new(flags, context)},
                       std::min(tiles, histogram_groups));
        batch.commit_and_wait();
    }
    if (word(flags, context) & MA_GPU_ERROR_KEY_BITS) throw Error(MA_EINVAL, "sort key has bits above key_bits");
    // A digit shared by every key would scatter in place: skip its pass.
    std::vector<uint32_t> passes;
    for (uint32_t digit = 0; digit < digits; ++digit) {
        bool shared = false;
        for (uint32_t bucket = 0; bucket < MA_RADIX_BUCKETS && !shared; ++bucket)
            shared = word(histogram, context, digit * MA_RADIX_BUCKETS + bucket) == count;
        if (!shared) passes.push_back(digit);
    }
    histogram.reset();
    const uint64_t key_bytes = multiply(count, key_width, "sort scratch size overflow");
    const uint64_t position_bytes = multiply(count, position_width, "sort output size overflow");
    if (passes.empty()) { // every digit shared: the input order stands
        auto result = allocate(context, position_bytes, Fill::unfilled);
        Batch batch(context);
        batch.dispatch(position_width == 4 ? "ma_iota_u32" : "ma_iota_u64", params, {bind_new(result, context)},
                       groups(count, MA_GPU_THREADS));
        batch.commit_and_wait();
        return result;
    }
    const uint64_t offset_count = MA_RADIX_BUCKETS * tiles;
    const MAScanParams scan{offset_count, 0, groups(offset_count, MA_SCAN_TILE), 0, 0};
    auto offsets = allocate(context, multiply(offset_count, sizeof(uint64_t), "sort scratch size overflow"),
                            Fill::unfilled);
    auto offset_sums = allocate(context, multiply(scan.tiles + 1, sizeof(uint64_t), "sort scratch size overflow"),
                                Fill::unfilled);
    auto final_keys = allocate(context, key_bytes, Fill::unfilled);
    BufferPtr key_scratch, position_scratch;
    if (passes.size() > 1) {
        key_scratch = allocate(context, key_bytes, Fill::unfilled);
        position_scratch = allocate(context, position_bytes, Fill::unfilled);
    }
    auto result = allocate(context, position_bytes, Fill::unfilled);
    {
        Batch batch(context);
        const std::string tile_kernel = kernel("ma_radix_tile_k", key_width);
        const std::string scatter = kernel("ma_radix_scatter_k", key_width) + kernel("_v", position_width);
        const Binding counts = bind_new(offsets, context), sums = bind_new(offset_sums, context);
        const Binding scan_flags = bind_new(flags, context);
        Binding source_keys = keys, source_positions = scan_flags; // the first pass writes iota: never read
        MARadixParams step = params;
        for (size_t pass = 0; pass < passes.size(); ++pass) {
            // Ping-pong so that the last pass writes the result.
            const bool last = (passes.size() - 1 - pass) % 2 == 0;
            const Binding target_keys = bind_new(last ? final_keys : key_scratch, context);
            const Binding target_positions = bind_new(last ? result : position_scratch, context);
            step.shift = passes[pass] * 8;
            batch.dispatch(tile_kernel.c_str(), step, {source_keys, counts}, tiles);
            batch.dispatch("ma_scan_u64_reduce", scan, {counts, sums, scan_flags}, scan.tiles);
            batch.dispatch("ma_scan_u64_partials", scan, {sums, scan_flags}, 1);
            batch.dispatch("ma_scan_u64_apply", scan, {counts, sums, counts}, scan.tiles);
            batch.dispatch(scatter.c_str(), step,
                           {source_keys, source_positions, counts, target_keys, target_positions}, tiles);
            source_keys = target_keys;
            source_positions = target_positions;
            step.key_offset = 0;
            step.iota_values = 0;
        }
        batch.commit_and_wait();
    }
    return result;
}

// Dispatches a gather of `count` values by unsigned indices; the caller
// checked the indices.
void encode_gather(Batch& batch, const MAIndexGatherParams& params, uint32_t index_width, uint32_t value_width,
                   Binding indices, Binding values, Binding output) {
    const std::string name = kernel("ma_gather_i", index_width) + kernel("_w", value_width);
    batch.dispatch(name.c_str(), params, {indices, values, output}, groups(params.count, MA_GPU_THREADS));
}
} // namespace

BufferPtr histogram(ma_context* context, const ma_fixed_width_view& keys, uint64_t bins, uint32_t count_width) {
    const uint64_t count = keys.length, width = keys.byte_width;
    require_gpu(context, count);
    const uint64_t bytes = multiply(bins, count_width, "histogram output size overflow");
    const MAHistogramParams params{count, first(keys, context), bins, count_width / 4, 0};
    if (count) {
        auto flags = allocate(context, sizeof(uint32_t), Fill::zero);
        Batch batch(context);
        batch.dispatch(kernel("ma_histogram_check_k", width).c_str(), params,
                       {bind(keys.values, context), bind_new(flags, context)}, groups(count, MA_GPU_THREADS));
        batch.commit_and_wait();
        if (word(flags, context) & MA_GPU_ERROR_RANGE) throw Error(MA_EINVAL, "histogram key is outside the bin count");
    }
    auto result = allocate(context, bytes, Fill::zero); // atomic adds need zeroed counts
    if (count) {
        Batch batch(context);
        batch.dispatch(kernel("ma_histogram_count_k", width).c_str(), params,
                       {bind(keys.values, context), bind_new(result, context)}, groups(count, MA_GPU_THREADS));
        batch.commit_and_wait();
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
    if (count) {
        auto flags = allocate(context, sizeof(uint32_t), Fill::zero);
        Batch batch(context);
        batch.dispatch(kernel("ma_gather_check_i", indices.byte_width).c_str(), params,
                       {bind(indices.values, context), bind_new(flags, context)}, groups(count, MA_GPU_THREADS));
        batch.commit_and_wait();
        if (word(flags, context) & MA_GPU_ERROR_RANGE) throw Error(MA_EINVAL, "gather index is outside the source range");
    }
    auto result = allocate(context, bytes, Fill::unfilled);
    if (count) { // in-range indices imply values
        Batch batch(context);
        encode_gather(batch, params, indices.byte_width, values.byte_width, bind(indices.values, context),
                      bind(values.values, context), bind_new(result, context));
        batch.commit_and_wait();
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
    // Endpoints and the entry limit are checked from two words, before any
    // tile-sized scratch exists; 2 * length < 2^32 bounds the self-loops.
    auto flags = allocate(context, 2 * sizeof(uint32_t), Fill::zero);
    const Binding flag_word = bind_new(flags, context);
    if (length) {
        Batch batch(context);
        batch.dispatch(kernel("ma_symmetrize_check_e", width).c_str(), params,
                       {bind(rows.values, context), bind(columns.values, context), flag_word},
                       groups(length, MA_GPU_THREADS));
        batch.commit_and_wait();
        if (word(flags, context) & MA_GPU_ERROR_RANGE)
            throw Error(MA_EINVAL, "edge endpoint is outside the vertex count");
    }
    const uint64_t entries = 2 * length - word(flags, context, 1);
    if (entries > max_entries) throw Error(MA_EOVERFLOW, "symmetrized entry count exceeds max_entries");
    // Each tile's entry count, scanned into its first output slot.
    BufferPtr starts;
    if (length) {
        auto totals = allocate(context, multiply(tiles, sizeof(uint64_t), "symmetrize scratch size overflow"),
                               Fill::unfilled);
        starts = allocate(context, multiply(tiles + 1, sizeof(uint64_t), "symmetrize scratch size overflow"),
                          Fill::unfilled);
        const Scan scan = prepare_scan(context, tiles);
        Batch batch(context);
        const Binding tile_totals = bind_new(totals, context);
        batch.dispatch(kernel("ma_symmetrize_count_e", width).c_str(), params,
                       {bind(rows.values, context), bind(columns.values, context), tile_totals}, tiles);
        encode_scan(batch, context, scan, tile_totals, bind_new(starts, context), flag_word);
        batch.commit_and_wait();
        if (u64(starts, context, tiles) != entries) throw Error(MA_EBACKEND, "symmetrized entry counts disagree");
    }
    auto [out_rows, out_columns, out_values, out_ids] = outputs<4>(
        context, {entries * width, entries * width, entries * value_width, entries * id_width},
        {true, true, values != nullptr, true}, Fill::unfilled);
    if (entries) {
        Batch batch(context);
        const Binding source = bind(rows.values, context), target = bind(columns.values, context);
        const Binding scanned = bind_new(starts, context);
        const std::string emit = kernel("ma_symmetrize_emit_e", width) + kernel("_d", id_width);
        batch.dispatch(emit.c_str(), params,
                       {source, target, scanned, bind_new(out_rows, context), bind_new(out_columns, context),
                        bind_new(out_ids, context)},
                       tiles);
        if (values) {
            const std::string copy = kernel("ma_symmetrize_values_e", width) + kernel("_w", value_width);
            batch.dispatch(copy.c_str(), params,
                           {source, target, scanned, bind(values->values, context), bind_new(out_values, context)},
                           tiles);
        }
        batch.commit_and_wait();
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
    if (entries) {
        const MACsrParams params{entries, row_offset, column_offset, num_rows, options.num_columns};
        auto failures = allocate(context, 2 * sizeof(uint32_t), Fill::unfilled);
        const uint32_t none[2] = {UINT32_MAX, UINT32_MAX};
        std::memcpy(mutable_data(failures.get()), none, sizeof(none));
        Batch batch(context);
        const std::string check = kernel("ma_csr_check_r", rows.byte_width) + kernel("_c", columns.byte_width);
        batch.dispatch(check.c_str(), params,
                       {bind(rows.values, context), bind(columns.values, context), bind_new(failures, context)},
                       groups(entries, MA_GPU_THREADS));
        batch.commit_and_wait();
        const uint32_t bad_row = word(failures, context, 0), bad_column = word(failures, context, 1);
        if (bad_row != UINT32_MAX && bad_row <= bad_column)
            throw Error(MA_EINVAL, "CSR row key is outside the row count");
        if (bad_column != UINT32_MAX) throw Error(MA_EINVAL, "CSR column is outside the column count");
    }
    if (entries == 0) { // every offset is zero
        auto [out_offsets, out_columns, out_values, out_positions] =
            outputs<4>(context, {offset_count * offset_width, 0, 0, 0},
                       {true, true, values != nullptr, position_width != 0}, Fill::zero);
        out = {out_offsets.release(), out_columns.release(), out_values.release(), out_positions.release(), 0};
        record_gpu(context, 1, 0, 0, 0);
        return;
    }

    // Slot order: a stable radix order of the row keys over the bits that
    // num_rows - 1 needs; the keys were checked against num_rows.
    const Binding row_keys = bind(rows.values, context);
    const uint32_t key_bits = std::max<uint32_t>(1, static_cast<uint32_t>(std::bit_width(num_rows - 1)));
    BufferPtr order = radix_order(context, row_keys, row_offset, rows.byte_width, key_bits, 0,
                                  position_width ? position_width : 4, entries);
    // Offsets: row counts (8-byte, zeroed for atomic adds), scanned with the
    // total, narrowed when offsets are 4-byte.
    auto counts = allocate(context, multiply(num_rows, sizeof(uint64_t), "CSR scratch size overflow"), Fill::zero);
    auto flags = allocate(context, sizeof(uint32_t), Fill::zero);
    const Scan scan = prepare_scan(context, num_rows);
    BufferPtr scanned;
    if (offset_width == 4)
        scanned = allocate(context, multiply(offset_count, sizeof(uint64_t), "CSR scratch size overflow"),
                           Fill::unfilled);
    auto [out_offsets, out_columns, out_values] =
        outputs<3>(context, {offset_count * offset_width, entries * columns.byte_width, entries * value_width},
                   {true, true, values != nullptr}, Fill::unfilled);
    {
        Batch batch(context);
        const MAHistogramParams histogram{entries, row_offset, num_rows, 2, 0};
        const Binding row_counts = bind_new(counts, context);
        batch.dispatch(kernel("ma_histogram_count_k", rows.byte_width).c_str(), histogram, {row_keys, row_counts},
                       groups(entries, MA_GPU_THREADS));
        const Binding offsets = bind_new(offset_width == 4 ? scanned : out_offsets, context);
        encode_scan(batch, context, scan, row_counts, offsets, bind_new(flags, context));
        if (offset_width == 4) {
            const MAScanParams narrow{offset_count, 0, 0, 0, 0};
            batch.dispatch("ma_narrow_u64_u32", narrow, {offsets, bind_new(out_offsets, context)},
                           groups(offset_count, MA_GPU_THREADS));
        }
        const uint32_t index_width = position_width ? position_width : 4;
        const Binding slots = bind_new(order, context);
        encode_gather(batch, {entries, 0, column_offset, entries}, index_width, columns.byte_width, slots,
                      bind(columns.values, context), bind_new(out_columns, context));
        if (values)
            encode_gather(batch, {entries, 0, value_offset, entries}, index_width, values->byte_width, slots,
                          bind(values->values, context), bind_new(out_values, context));
        batch.commit_and_wait();
    }
    if (!position_width) order.reset();
    out = {out_offsets.release(), out_columns.release(), out_values.release(), order.release(), entries};
    record_gpu(context, 1, 0, 0, 0);
}

BufferPtr segment_boundaries(ma_context* context, const ma_fixed_width_view& keys) {
    const uint64_t count = keys.length, width = keys.byte_width;
    require_gpu(context, count);
    const MABoundaryParams params{count, first(keys, context)};
    if (count == 0) { // [0]
        auto result = allocate(context, sizeof(uint64_t), Fill::zero);
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    const uint64_t tiles = groups(count, MA_GPU_THREADS);
    auto flags = allocate(context, sizeof(uint32_t), Fill::zero);
    auto totals = allocate(context, multiply(tiles, sizeof(uint64_t), "boundary scratch size overflow"),
                           Fill::unfilled);
    auto starts = allocate(context, multiply(tiles + 1, sizeof(uint64_t), "boundary scratch size overflow"),
                           Fill::unfilled);
    const Scan scan = prepare_scan(context, tiles);
    const Binding source = bind(keys.values, context);
    {
        Batch batch(context);
        const Binding tile_totals = bind_new(totals, context);
        batch.dispatch(kernel("ma_boundary_count_w", width).c_str(), params, {source, tile_totals}, tiles);
        encode_scan(batch, context, scan, tile_totals, bind_new(starts, context), bind_new(flags, context));
        batch.commit_and_wait();
    }
    const uint64_t runs = u64(starts, context, tiles);
    totals.reset();
    auto result = allocate(context, multiply(runs + 1, sizeof(uint64_t), "boundary output size overflow"),
                           Fill::unfilled);
    {
        Batch batch(context);
        batch.dispatch(kernel("ma_boundary_emit_w", width).c_str(), params,
                       {source, bind_new(starts, context), bind_new(result, context)}, tiles);
        batch.commit_and_wait();
    }
    std::memcpy(mutable_data(result.get()) + runs * sizeof(uint64_t), &count, sizeof(count));
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

namespace {
const char* type_suffix(uint32_t type) {
    switch (type) {
    case MA_VALUE_INT32: return "i4";
    case MA_VALUE_INT64: return "i8";
    case MA_VALUE_UINT32: return "u4";
    default: return "u8";
    }
}
} // namespace

void segment_reduce(ma_context* context, const ma_fixed_width_view& offsets, const ma_fixed_width_view& values,
                    const ma_segment_reduce_options& options, ma_fixed_width_result& out) {
    const uint64_t segments = offsets.length - 1;
    require_gpu(context, std::max(values.length, offsets.length));
    const uint32_t type = options.value_type;
    if (type == MA_VALUE_FLOAT32 || type == MA_VALUE_FLOAT64)
        throw Error(MA_ENOTSUP, "GPU segment reductions support integer values");
    const bool sum = options.op == MA_SEGMENT_SUM;
    const uint64_t result_width = sum ? sizeof(uint64_t) : values.byte_width;
    MASegmentParams params{segments, first(offsets, context), first(values, context),
                           values.validity ? bit_offset(values.validity, context, values.validity_bit_offset) : 0,
                           0, options.min_count, options.op, values.validity ? 1u : 0u, 0, 0};
    const Binding bounds = bind(offsets.values, context);
    auto flags = allocate(context, sizeof(uint32_t), Fill::zero);
    const Binding flag_word = bind_new(flags, context);

    // Offsets never decrease (GPU), and the last is within the values (host),
    // before any per-segment scratch exists.
    if (segments) {
        Batch batch(context);
        batch.dispatch(kernel("ma_segment_order_o", offsets.byte_width).c_str(), params, {bounds, flag_word},
                       groups(segments, MA_GPU_THREADS));
        batch.commit_and_wait();
        if (word(flags, context) & MA_GPU_ERROR_ORDER) throw Error(MA_EINVAL, "segment offsets decrease");
    }
    const uint64_t last = cpu::unsigned_at(read(offsets.values, context).data + offsets.values_offset +
                                               segments * offsets.byte_width,
                                           offsets.byte_width);
    if (last > values.length) throw Error(MA_EINVAL, "segment offsets exceed the values");

    // Block counts per segment and their scan (block starts), then per block
    // a partial and a valid count, combined pairwise level by level within
    // each segment. The overflow flag needs these partials: it is read after
    // they are reserved.
    BufferPtr starts, most, partials, counts, owners, nulls;
    const uint64_t segment_tiles = groups(segments, MA_GPU_THREADS);
    if (segments) {
        starts = allocate(context, multiply(segments + 1, sizeof(uint64_t), "segment scratch size overflow"),
                          Fill::unfilled);
        most = allocate(context, sizeof(uint32_t), Fill::zero);
        {
            auto block_counts = allocate(context, multiply(segments, sizeof(uint64_t), "segment scratch size overflow"),
                                         Fill::unfilled);
            const Scan scan = prepare_scan(context, segments);
            Batch batch(context);
            const Binding blocks = bind_new(block_counts, context);
            batch.dispatch(kernel("ma_segment_blocks_o", offsets.byte_width).c_str(), params,
                           {bounds, blocks, bind_new(most, context)}, groups(segments, MA_GPU_THREADS));
            encode_scan(batch, context, scan, blocks, bind_new(starts, context), flag_word);
            batch.commit_and_wait();
        }
        params.blocks = u64(starts, context, segments);
        const uint32_t widest = word(most, context);
        if (params.blocks) {
            partials = allocate(context, multiply(params.blocks, 2 * sizeof(uint64_t), "segment scratch size overflow"),
                                Fill::unfilled);
            counts = allocate(context, multiply(params.blocks, sizeof(uint32_t), "segment scratch size overflow"),
                              Fill::unfilled);
            owners = allocate(context, multiply(params.blocks, sizeof(uint32_t), "segment scratch size overflow"),
                              Fill::unfilled);
        }
        nulls = allocate(context, multiply(segment_tiles, sizeof(uint64_t), "segment scratch size overflow"),
                         Fill::unfilled);
        Batch batch(context);
        const Binding block_starts = bind_new(starts, context);
        // Segments without blocks read neither partials nor counts.
        const Binding partial_values = partials ? bind_new(partials, context) : flag_word;
        const Binding valid_counts = counts ? bind_new(counts, context) : flag_word;
        if (params.blocks) {
            const Binding block_owners = bind_new(owners, context);
            const std::string partial = kernel("ma_segment_partial_o", offsets.byte_width) + "_" + type_suffix(type);
            batch.dispatch(partial.c_str(), params,
                           {bounds, block_starts, bind(values.values, context),
                            values.validity ? bind(values.validity, context) : flag_word, partial_values,
                            valid_counts, block_owners},
                           groups(params.blocks, MA_GPU_THREADS));
            const std::string level = std::string("ma_segment_level_") + type_suffix(type);
            for (uint32_t stride = 1; stride < widest; stride *= 2) {
                MASegmentParams step = params;
                step.stride = stride;
                batch.dispatch(level.c_str(), step, {block_starts, partial_values, valid_counts, block_owners},
                               groups(params.blocks, MA_GPU_THREADS));
            }
        }
        const std::string check = std::string("ma_segment_check_") + type_suffix(type);
        batch.dispatch(check.c_str(), params,
                       {block_starts, partial_values, valid_counts, bind_new(nulls, context), flag_word},
                       segment_tiles);
        batch.commit_and_wait();
        if (word(flags, context) & MA_GPU_ERROR_OVERFLOW)
            throw Error(MA_EOVERFLOW, "segment sum overflows its result type");
    }
    uint64_t null_count = 0;
    for (uint64_t tile = 0; tile < segment_tiles; ++tile) null_count += u64(nulls, context, tile);
    const uint64_t validity_bytes = null_count ? cpu::bitmap_bytes(segments) : 0;
    auto [result_values, result_validity] = outputs<2>(
        context, {multiply(segments, result_width, "segment output size overflow"), validity_bytes},
        {true, null_count != 0}, Fill::unfilled);
    if (segments) {
        Batch batch(context);
        const Binding block_starts = bind_new(starts, context);
        const Binding partial_values = partials ? bind_new(partials, context) : flag_word;
        const Binding valid_counts = counts ? bind_new(counts, context) : flag_word;
        const std::string write = sum ? std::string("ma_segment_write_sum")
                                      : std::string("ma_segment_write_") + type_suffix(type);
        batch.dispatch(write.c_str(), params,
                       {block_starts, partial_values, valid_counts, bind_new(result_values, context)},
                       segment_tiles);
        if (result_validity)
            batch.dispatch("ma_segment_validity", params,
                           {block_starts, valid_counts, bind_new(result_validity, context)},
                           groups(groups(segments, 32), MA_GPU_THREADS));
        batch.commit_and_wait();
    }
    out = {result_values.release(), result_validity.release(), segments, null_count};
    record_gpu(context, 1, 0, 0, 0);
}
} // namespace ma::detail::gpu
