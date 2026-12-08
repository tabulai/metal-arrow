#pragma once
// Internal seam for composite GPU routes (ADR 0009). The column, construction
// and primitive routes share these helpers, so a new route
// (src/runtime/gpu_<family>.cpp) can encode several phases into one Batch
// instead of chaining public routes. Not an ABI: every helper keeps the checks
// and allocation order of the route it was taken from, and the routes that use
// them stay byte-identical.
#include "gpu_support.hpp"
#include "ma/detail/gpu.hpp"

#include <array>
#include <cstddef>
#include <functional>
#include <optional>
#include <vector>

namespace ma::detail::gpu {

// ---- chunk tables (gpu_columns.cpp) ------------------------------------------

struct Table {
    BufferPtr entries;          // MAChunk per nonempty chunk; one zero entry when none
    uint32_t count = 0;
    std::vector<size_t> chunks; // entry -> chunk position
    bool validity = false;      // some chunk has a validity bitmap
};
// arrays[i] is a node's array in chunk i, whose first logical row is first[i].
// Buffers read through the table join resources.
Table make_table(ma_context* context, const std::vector<const ArrayData*>& arrays, const int64_t* first,
                 uint64_t alignment, std::vector<MTL::Buffer*>& resources,
                 const std::function<uint64_t(const ArrayData&)>& base = {});
std::vector<const ArrayData*> arrays_of(const std::vector<ArrayPtr>& chunks);

// Layouts the selection routes read and write: null, Boolean, fixed-width and
// struct (dictionary codes included).
bool selectable(const Schema& schema);
bool has_dictionary(const Schema& schema);
// Typed gathers need element alignment; other widths copy bytes.
uint64_t alignment(const Schema& schema);
void require_selectable(const std::vector<ChunkedView>& columns);

// A column node's chunks, built once per column; struct children follow.
struct Node {
    std::shared_ptr<const Schema> schema;
    std::vector<const ArrayData*> arrays; // per chunk
    Table table;
    std::vector<Node> children;
};
Node make_node(ma_context* context, std::shared_ptr<const Schema> schema, std::vector<const ArrayData*> arrays,
               const int64_t* first, std::vector<MTL::Buffer*>& resources);
Node column_node(ma_context* context, const ChunkedView& column, std::vector<MTL::Buffer*>& resources);

// ---- host-planned outputs (gpu_columns.cpp; ADR 0005) ------------------------

// The rows of one output array: global source rows by index (-1: null), or
// the identity from offset.
struct Segment {
    const ma_buffer* indices = nullptr;
    uint64_t offset = 0, rows = 0;
    bool nulls = false;             // may hold null indices
    std::vector<size_t> referenced; // source chunks of selected rows, the first selected first
    std::optional<size_t> fallback; // the chunk supplying a dictionary when none is referenced
};

// The CPU planner's node for one output array, filled in phases: null counts
// on the GPU, then sizes and accounting, then buffers and gathers.
struct Out {
    const Node* node = nullptr;
    uint64_t length = 0, nulls = 0;
    BufferPtr counts; // per-threadgroup null counts
    std::vector<uint64_t> bytes;
    std::vector<BufferPtr> buffers;
    std::vector<Out> children;
    ArrayPtr dictionary, empty_dictionary;
    uint64_t copied = 0, allocated = 0, retained = 0, empty_arrays = 0;
};
// Phase 1: dispatches the per-threadgroup null counts of a segment.
void count(Out& out, const Node& node, const Segment& segment, Batch& batch, ma_context* context);
// Phase 2, after the batch completed: the dictionary, sizes and accounting
// exactly as the CPU planner computes them, then one reservation per tree.
void retain_dictionary(Out& out, const Segment& segment, ma_context* context);
void plan(Out& out, const Segment& segment, ma_context* context);
void allocate_outputs(Out& out, Reservation& reservation, ma_context* context);
void reserve_and_allocate(Out& out, ma_context* context);
// Phase 3: dispatches the gathers that write every logical byte.
void fill(const Out& out, const Segment& segment, Batch& batch, ma_context* context);
ArrayPtr build(Out& out, ma_context* context);
// Plans, reserves and fills outputs[column][segment] after their null counts
// were dispatched in an earlier batch, in the CPU builders' order.
std::vector<std::vector<ArrayPtr>> materialize(ma_context* context, std::vector<std::vector<Out>>& outs,
                                               const std::vector<std::vector<Segment>>& segments,
                                               const std::vector<MTL::Buffer*>& resources);

// ---- sort records (gpu_columns.cpp) -------------------------------------------

// One radix key of a record, least significant first.
struct Encoded {
    BufferPtr keys;
    uint32_t width, bits;
};
struct EncodedKey {
    std::vector<Encoded> slices;
    BufferPtr present;
    bool class_key = false;
};
// Writes a key's records on the GPU, as the CPU's byte-normalized records split
// into 4- or 8-byte radix keys. A class key is dropped when only one class occurs.
EncodedKey encode_into(ma_context* context, Batch& batch, std::vector<MTL::Buffer*>& resources,
                       std::vector<BufferPtr>& temporaries, const Key& key, const Classes& classes, uint64_t count);
std::vector<Encoded> encode(ma_context* context, const Key& key, const Classes& classes, uint64_t count);

// ---- scans and outputs (gpu_construction.cpp) ---------------------------------

// Reserves the summed capacities of the present outputs, then allocates each.
template<size_t N> std::array<BufferPtr, N> outputs(ma_context* context, const std::array<uint64_t, N>& bytes,
                                                    const std::array<bool, N>& present, Fill fill) {
    uint64_t capacity = 0;
    for (size_t index = 0; index < N; ++index)
        if (present[index])
            capacity = cpu::add(capacity, padded_capacity(bytes[index], context), "output capacity overflow");
    auto reservation = reserve(context, capacity);
    const Fill mode = device_fill(fill);
    std::array<BufferPtr, N> result;
    for (size_t index = 0; index < N; ++index)
        if (present[index]) result[index] = allocate_reserved(context, reservation, bytes[index], mode);
    return result;
}
// An exclusive scan of `count` ulong values with their total (count + 1
// outputs), encoded into a batch; its tile sums are scratch.
struct Scan {
    MAScanParams params;
    BufferPtr sums;
};
Scan prepare_scan(ma_context* context, uint64_t count);
void encode_scan(Batch& batch, ma_context* context, const Scan& scan, Binding input, Binding output, Binding flags);
// Dispatches a gather of `count` values by unsigned indices; the caller
// checked the indices.
void encode_gather(Batch& batch, const MAIndexGatherParams& params, uint32_t index_width, uint32_t value_width,
                   Binding indices, Binding values, Binding output);
// Stable source positions (position_width 4 or 8) of `count` keys by their low
// key_bits bits, digits XORed with flip. See gpu_construction.cpp.
BufferPtr radix_order(ma_context* context, Binding keys, uint64_t key_offset, uint32_t key_width, uint32_t key_bits,
                      uint32_t flip, uint32_t position_width, uint64_t count);

// ---- LSD radix passes (gpu_primitives.cpp) --------------------------------------

// Phase 1 of a radix sort: every digit's global histogram over `keys`, which
// does not depend on row order, plus the KEY_BITS check, into `batch`.
void encode_global_histograms(Batch& batch, Binding keys, uint32_t key_width, const MARadixParams& params,
                              Binding histogram, Binding flags);
// After the batch completed: the digits to sort, least significant first. A
// digit whose 256 buckets put every key in one bucket would scatter in place,
// so its pass is skipped.
std::vector<uint32_t> radix_pass_digits(const BufferPtr& histogram, ma_context* context, uint64_t count,
                                        uint32_t digits);
// The in-place scan of a pass's digit-major tile counts (256 per tile); its
// count sizes the counts buffer and its tiles + 1 the sums buffer.
MAScanParams radix_offset_scan(uint64_t tiles);
// The buffers of a radix sort's passes. Keys and values ping-pong through the
// scratch copies (needed only with two or more passes) so that the last pass
// writes the targets; counts and sums hold the digit-major tile offsets.
struct RadixBuffers {
    Binding source_keys, source_values; // source_values is never read when params.iota_values is set
    const ma_buffer* target_keys;
    const ma_buffer* target_values;
    const ma_buffer* scratch_keys;      // null with fewer than two passes
    const ma_buffer* scratch_values;
    Binding counts, sums, scan_flags;
};
// Phase 2: encodes, per digit, tile counts, their scan into scatter offsets and
// the stable scatter. After the first pass the sources are new buffers bound at
// their start and carry real values, so offsets and the iota flag reset.
void encode_radix_passes(Batch& batch, ma_context* context, const MARadixParams& params, uint32_t key_width,
                         uint32_t value_width, const std::vector<uint32_t>& digits, const RadixBuffers& buffers);

// ---- fused expression filter (gpu_project.cpp) -------------------------------

struct PreparedExprFilter {
    BufferPtr all_chunks;
    BufferPtr status_buf;
    std::vector<BufferPtr> temp_buffers;
    bool has_status = false;
    bool check_null_emit = false;
};
PreparedExprFilter encode_expr_filter_words(ma_context* context, uint64_t rows, uint32_t mode, bool nullable_root,
                                            const ExprFilterPlan& expr, const BufferPtr& selected_words,
                                            const BufferPtr& flags, const BufferPtr& mask_validity, Batch& batch,
                                            const BufferPtr* inline_null_cols = nullptr,
                                            const BufferPtr* inline_null_counts = nullptr,
                                            uint32_t inline_null_col_count = 0);
void check_expr_filter_status(ma_context* context, const PreparedExprFilter& prepared);
} // namespace ma::detail::gpu
