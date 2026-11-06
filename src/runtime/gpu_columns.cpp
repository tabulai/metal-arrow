#include "gpu_internal.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <functional>
#include <optional>

// Column, chunk and table GPU routes. Kernels read columns through chunk
// tables (MAChunk), so one dispatch covers any number of chunks. Each route
// mirrors its CPU builder: data checks and per-node null counts run on the GPU
// first; outputs are then sized and reserved as the CPU planner would, filled
// by gathers and assembled with the same layout, dictionaries and accounting.
// Chunk tables, the planner and the record encoder are declared in
// gpu_internal.hpp so that composite routes can reuse them.
namespace ma::detail::gpu {
using cpu::add;
using cpu::multiply;

static_assert(MA_COMPARE_EQ == MA_PRED_EQ && MA_COMPARE_NE == MA_PRED_NE && MA_COMPARE_LT == MA_PRED_LT &&
              MA_COMPARE_LE == MA_PRED_LE && MA_COMPARE_GT == MA_PRED_GT && MA_COMPARE_GE == MA_PRED_GE,
              "Metal predicate operators must match the public ABI");

// ---- chunk tables -----------------------------------------------------------

Table make_table(ma_context* context, const std::vector<const ArrayData*>& arrays, const int64_t* first,
                 uint64_t alignment, std::vector<MTL::Buffer*>& resources,
                 const std::function<uint64_t(const ArrayData&)>& base) {
    Table table;
    std::vector<MAChunk> entries;
    for (size_t index = 0; index < arrays.size(); ++index) {
        const ArrayData& array = *arrays[index];
        if (!array.length) continue;
        MAChunk entry{};
        entry.first = static_cast<uint64_t>(first[index]);
        entry.rows = static_cast<uint64_t>(array.length);
        if (array.buffers.size() > 1 && array.buffers[1]) {
            const ma_buffer* values = array.buffers[1].get();
            if (device_view(values, context).offset % alignment)
                throw Error(MA_ENOTSUP, "GPU routes require element-aligned value offsets");
            entry.values = address(values, context);
            resources.push_back(resource(values, context));
        }
        if (!array.buffers.empty() && array.buffers[0]) {
            entry.validity = address(array.buffers[0].get(), context);
            resources.push_back(resource(array.buffers[0].get(), context));
            table.validity = true;
        }
        if (base) entry.base = base(array);
        entries.push_back(entry);
        table.chunks.push_back(index);
    }
    table.count = static_cast<uint32_t>(entries.size());
    table.entries = allocate(context, std::max<uint64_t>(entries.size(), 1) * sizeof(MAChunk), Fill::zero);
    if (!entries.empty())
        std::memcpy(mutable_data(table.entries.get()), entries.data(), entries.size() * sizeof(MAChunk));
    return table;
}
std::vector<const ArrayData*> arrays_of(const std::vector<ArrayPtr>& chunks) {
    std::vector<const ArrayData*> result;
    result.reserve(chunks.size());
    for (const auto& chunk : chunks) result.push_back(chunk.get());
    return result;
}

// ---- selection ----------------------------------------------------------------

const char* const selection_layouts = "GPU selection supports fixed-width, Boolean, null and struct columns";

bool selectable(const Schema& schema) {
    switch (schema.layout.kind) {
    case LayoutKind::Null:
    case LayoutKind::Boolean:
    case LayoutKind::Fixed: return true;
    case LayoutKind::Struct:
        return std::all_of(schema.children.begin(), schema.children.end(),
                           [](const auto& child) { return selectable(*child); });
    default: return false;
    }
}
bool has_dictionary(const Schema& schema) {
    return schema.dictionary || std::any_of(schema.children.begin(), schema.children.end(),
                                            [](const auto& child) { return has_dictionary(*child); });
}
// Typed gathers need element alignment; other widths copy bytes.
uint64_t alignment(const Schema& schema) {
    const uint64_t width = schema.layout.byte_width;
    if (schema.layout.kind != LayoutKind::Fixed) return 1;
    return width == 2 || width == 4 || width == 8 || width == 16 ? width : 1;
}

Node make_node(ma_context* context, std::shared_ptr<const Schema> schema, std::vector<const ArrayData*> arrays,
               const int64_t* first, std::vector<MTL::Buffer*>& resources) {
    Node node;
    node.schema = std::move(schema);
    if (node.schema->layout.kind != LayoutKind::Null)
        node.table = make_table(context, arrays, first, alignment(*node.schema), resources);
    if (node.schema->layout.kind == LayoutKind::Struct)
        for (size_t child = 0; child < node.schema->children.size(); ++child) {
            std::vector<const ArrayData*> parts;
            parts.reserve(arrays.size());
            for (const auto* array : arrays) parts.push_back(array->children[child].get());
            node.children.push_back(make_node(context, node.schema->children[child], std::move(parts), first, resources));
        }
    node.arrays = std::move(arrays);
    return node;
}
Node column_node(ma_context* context, const ChunkedView& column, std::vector<MTL::Buffer*>& resources) {
    return make_node(context, column.schema, arrays_of(*column.chunks), column.offsets->data(), resources);
}

// ---- host-planned outputs -----------------------------------------------------

namespace {
MAGatherParams gather_params(const Segment& segment, const Node& node) {
    MAGatherParams params{};
    params.rows = segment.rows;
    params.index_offset = segment.offset;
    params.width = node.schema->layout.byte_width;
    params.chunks = node.table.count;
    params.identity = segment.indices ? 0 : 1;
    return params;
}
Binding index_binding(const Segment& segment, const Node& node, ma_context* context) {
    return bind_new(segment.indices ? segment.indices : node.table.entries.get(), context); // identity: unread
}
} // namespace

void count(Out& out, const Node& node, const Segment& segment, Batch& batch, ma_context* context) {
    out.node = &node;
    out.length = segment.rows;
    if (node.schema->layout.kind == LayoutKind::Null) {
        out.nulls = segment.rows;
    } else if (segment.rows && (segment.nulls || node.table.validity)) {
        const uint64_t tiles = groups(segment.rows, MA_GPU_THREADS);
        out.counts = allocate(context, multiply(tiles, sizeof(uint32_t), "selection scratch size overflow"),
                              Fill::unfilled);
        batch.dispatch("ma_count_nulls", gather_params(segment, node),
                       {index_binding(segment, node, context), bind_new(node.table.entries, context),
                        bind_new(out.counts, context)},
                       tiles);
    }
    out.children.resize(node.children.size());
    for (size_t child = 0; child < node.children.size(); ++child)
        count(out.children[child], node.children[child], segment, batch, context);
}

void retain_dictionary(Out& out, const Segment& segment, ma_context* context) {
    const Node& node = *out.node;
    for (const size_t chunk : segment.referenced) {
        const auto& dictionary = node.arrays[chunk]->dictionary;
        if (!dictionary) throw Error(MA_EBACKEND, "internal dictionary array has no dictionary");
        if (!out.dictionary) out.dictionary = dictionary;
        else if (dictionary != out.dictionary && !identical_array(context, *out.dictionary, *dictionary))
            throw Error(MA_ENOTSUP, "selected rows use different dictionaries; unify them explicitly first");
    }
    if (!out.dictionary && segment.fallback) out.dictionary = node.arrays[*segment.fallback]->dictionary;
    if (!out.dictionary) out.empty_dictionary = empty_array(context, node.schema->dictionary);
}

// Sizes and accounting exactly as the CPU planner computes them.
void plan(Out& out, const Segment& segment, ma_context* context) {
    const auto& layout = out.node->schema->layout;
    if (out.counts) {
        const uint8_t* counts = read(out.counts.get(), context).data;
        for (uint64_t tile = 0; tile < groups(out.length, MA_GPU_THREADS); ++tile) {
            uint32_t nulls;
            std::memcpy(&nulls, counts + tile * sizeof(nulls), sizeof(nulls));
            out.nulls += nulls;
        }
        out.counts.reset();
    }
    const uint64_t validity = layout.kind != LayoutKind::Null && out.nulls ? cpu::bitmap_bytes(out.length) : 0;
    switch (layout.kind) {
    case LayoutKind::Null: break;
    case LayoutKind::Boolean: out.bytes = {validity, cpu::bitmap_bytes(out.length)}; break;
    case LayoutKind::Fixed:
        out.bytes = {validity, multiply(out.length, layout.byte_width, "fixed-width output size overflow")};
        break;
    default: out.bytes = {validity}; break; // struct
    }
    for (auto& child : out.children) plan(child, segment, context);
    if (out.node->schema->dictionary) retain_dictionary(out, segment, context);
    for (const auto bytes : out.bytes) {
        if (!bytes) continue;
        out.copied = add(out.copied, bytes, "selection copied byte overflow");
        out.allocated = add(out.allocated, padded_capacity(bytes, context), "selection capacity overflow");
    }
    out.empty_arrays = out.length == 0;
    for (const auto& child : out.children) {
        out.copied = add(out.copied, child.copied, "selection copied byte overflow");
        out.allocated = add(out.allocated, child.allocated, "selection capacity overflow");
        out.retained = add(out.retained, child.retained, "selection capacity overflow");
        out.empty_arrays = add(out.empty_arrays, child.empty_arrays, "selection node count overflow");
    }
    // An empty dictionary is built and charged on its own; it holds no rows.
    if (const auto& empty = out.empty_dictionary) {
        out.copied = add(out.copied, empty->copied_bytes, "selection copied byte overflow");
        out.retained = add(out.retained, empty->owned_capacity_bytes, "selection capacity overflow");
        out.empty_arrays = add(out.empty_arrays, empty->normalized_empty_arrays, "selection node count overflow");
    }
    if (out.dictionary)
        out.retained = add(out.retained, out.dictionary->owned_capacity_bytes, "selection capacity overflow");
}

// Gathers write every logical byte, so outputs are unfilled.
void allocate_outputs(Out& out, Reservation& reservation, ma_context* context) {
    out.buffers.resize(out.bytes.size());
    for (size_t slot = 0; slot < out.bytes.size(); ++slot)
        if (out.bytes[slot]) out.buffers[slot] = allocate_reserved(context, reservation, out.bytes[slot], Fill::unfilled);
    for (auto& child : out.children) allocate_outputs(child, reservation, context);
}
void reserve_and_allocate(Out& out, ma_context* context) {
    auto reservation = reserve(context, out.allocated);
    allocate_outputs(out, reservation, context);
}

namespace {
// Direct-filter validity fragments atomically OR into a zero bitmap. The
// remaining fixed-width output is completely overwritten by scatter.
void reserve_filter_scatter(Out& out, ma_context* context) {
    auto reservation = reserve(context, out.allocated);
    out.buffers.resize(out.bytes.size());
    for (size_t slot = 0; slot < out.bytes.size(); ++slot)
        if (out.bytes[slot])
            out.buffers[slot] = allocate_reserved(context, reservation, out.bytes[slot],
                                                  slot == 0 ? Fill::zero : Fill::unfilled);
}
} // namespace

void fill(const Out& out, const Segment& segment, Batch& batch, ma_context* context) {
    const Node& node = *out.node;
    if (!out.length || node.schema->layout.kind == LayoutKind::Null) return; // null rows have no buffers
    const auto params = gather_params(segment, node);
    const Binding indices = index_binding(segment, node, context), table = bind_new(node.table.entries, context);
    const uint64_t words = groups(groups(out.length, 32), MA_GPU_THREADS);
    if (!out.buffers.empty() && out.buffers[0]) {
        auto validity = params;
        validity.values = 0;
        batch.dispatch("ma_gather_bits", validity, {indices, table, bind_new(out.buffers[0], context)}, words);
    }
    const auto& layout = node.schema->layout;
    if (layout.kind == LayoutKind::Boolean) {
        auto values = params;
        values.values = 1;
        batch.dispatch("ma_gather_bits", values, {indices, table, bind_new(out.buffers[1], context)}, words);
    } else if (layout.kind == LayoutKind::Fixed && out.buffers[1]) { // zero-width values have no buffer
        const uint64_t width = layout.byte_width;
        const bool typed = width == 1 || width == 2 || width == 4 || width == 8 || width == 16;
        batch.dispatch(typed ? kernel("ma_gather_w", width).c_str() : "ma_gather_bytes", params,
                       {indices, table, bind_new(out.buffers[1], context)}, groups(out.length, MA_GPU_THREADS));
    }
    for (const auto& child : out.children) fill(child, segment, batch, context);
}

ArrayPtr build(Out& out, ma_context* context) {
    auto result = std::make_shared<ArrayData>();
    result->schema = out.node->schema;
    result->length = static_cast<int64_t>(out.length);
    result->null_count = static_cast<int64_t>(out.nulls);
    result->copied_bytes = out.copied;
    result->owned_capacity_bytes = add(out.allocated, out.retained, "selection capacity overflow");
    result->normalized_empty_arrays = out.empty_arrays;
    result->buffers.reserve(out.buffers.size());
    for (auto& buffer : out.buffers) result->buffers.emplace_back(std::move(buffer));
    for (auto& child : out.children) result->children.push_back(build(child, context));
    result->dictionary = out.dictionary ? out.dictionary : out.empty_dictionary;
    return result;
}

// Plans, reserves and fills outputs[column][segment] after their null counts
// were dispatched in an earlier batch. Columns and segments are admitted in
// the CPU builders' order, so their failures surface in the same order.
std::vector<std::vector<ArrayPtr>> materialize(ma_context* context, std::vector<std::vector<Out>>& outs,
                                               const std::vector<std::vector<Segment>>& segments,
                                               const std::vector<MTL::Buffer*>& resources) {
    for (size_t column = 0; column < outs.size(); ++column)
        for (size_t segment = 0; segment < outs[column].size(); ++segment) {
            plan(outs[column][segment], segments[column][segment], context);
            reserve_and_allocate(outs[column][segment], context);
        }
    {
        Batch batch(context);
        batch.use(resources);
        for (size_t column = 0; column < outs.size(); ++column)
            for (size_t segment = 0; segment < outs[column].size(); ++segment)
                fill(outs[column][segment], segments[column][segment], batch, context);
        batch.commit_and_wait();
    }
    std::vector<std::vector<ArrayPtr>> result(outs.size());
    for (size_t column = 0; column < outs.size(); ++column)
        for (auto& out : outs[column]) result[column].push_back(build(out, context));
    return result;
}

void require_selectable(const std::vector<ChunkedView>& columns) {
    for (const auto& column : columns)
        if (!selectable(*column.schema)) throw Error(MA_ENOTSUP, selection_layouts);
}
namespace {
// The chunk holding a logical row, skipping empty chunks, as the CPU finds it.
size_t chunk_of(const ChunkedView& column, uint64_t row) {
    const auto& offsets = *column.offsets;
    return static_cast<size_t>(std::upper_bound(offsets.begin(), offsets.end(), static_cast<int64_t>(row)) -
                               offsets.begin() - 1);
}
int64_t global_at(const BufferPtr& indices, ma_context* context, uint64_t row) {
    int64_t value;
    std::memcpy(&value, read(indices.get(), context).data + row * sizeof(value), sizeof(value));
    return value;
}
uint64_t position_at(const BufferPtr& positions, ma_context* context, uint64_t row) {
    uint64_t value;
    std::memcpy(&value, read(positions.get(), context).data + row * sizeof(value), sizeof(value));
    return value;
}

// Rank at a values-chunk boundary, even when it splits a selection word.
uint64_t filter_prefix(const BufferPtr& positions, const BufferPtr& words, ma_context* context,
                       uint64_t row, uint64_t rows, uint64_t selected) {
    if (!row) return 0;
    if (row == rows) return selected;
    if (!words) return position_at(positions, context, row);
    const uint32_t bits = static_cast<uint32_t>(row % 32);
    const uint32_t prior = bits ? word(words, context, row / 32) & ((1u << bits) - 1u) : 0u;
    return position_at(positions, context, row / 32) + std::popcount(prior);
}

bool can_scatter_valid_chunks(const ChunkedView& column, const ChunkedView& predicate) {
    const auto& layout = column.schema->layout;
    if (layout.kind != LayoutKind::Fixed || column.schema->dictionary) return false;
    const auto width = layout.byte_width;
    if (width != 1 && width != 2 && width != 4 && width != 8 && width != 16) return false;
    // A scalar predicate always drops its null rows. Other columns need an
    // independent proof before omitting the validity bitmap and null checks.
    return column.chunks == predicate.chunks ||
           std::all_of(column.chunks->begin(), column.chunks->end(), [](const auto& a) { return !a->null_count; });
}

Filtered scatter_valid_chunks(ma_context* context, const std::vector<ChunkedView>& columns,
                              const std::vector<Node>& nodes, const std::vector<MTL::Buffer*>& resources,
                              const BufferPtr& words, const BufferPtr& positions, uint64_t rows, uint64_t selected) {
    Filtered result;
    result.rows = selected;
    result.columns.resize(columns.size());
    Batch batch(context);
    batch.use(resources);
    for (size_t column = 0; column < columns.size(); ++column) {
        const auto& values = columns[column];
        const auto& node = nodes[column];
        const auto shader = kernel("ma_filter_chunk_scatter_w", values.schema->layout.byte_width);
        uint32_t entry = 0; // chunk tables omit empty inputs; Arrow outputs retain them
        uint64_t begin = 0;
        for (size_t chunk = 0; chunk < values.chunks->size(); ++chunk) {
            const uint64_t end = filter_prefix(positions, words, context, (*values.offsets)[chunk + 1], rows, selected);
            const auto source_rows = node.arrays[chunk]->length;
            Out out;
            out.node = &node;
            out.length = end - begin;
            plan(out, {}, context);
            reserve_and_allocate(out, context);
            if (out.length) {
                const MAFilterChunkParams step{begin, entry, 0};
                batch.dispatch(shader.c_str(), step,
                               {bind_new(node.table.entries, context), bind_new(words, context),
                                bind_new(positions, context), bind_new(out.buffers[1], context)},
                               groups(source_rows, MA_GPU_THREADS));
            }
            result.columns[column].push_back(build(out, context));
            if (source_rows) ++entry;
            begin = end;
        }
    }
    batch.commit_and_wait();
    record_gpu(context, 1, 0, 0, 0);
    return result;
}
} // namespace

std::vector<std::vector<ArrayPtr>> take(ma_context* context, const std::vector<ChunkedView>& columns, uint64_t rows,
                                       const ChunkedView& indices, bool nullable) {
    const uint64_t index_rows = static_cast<uint64_t>(indices.offsets->back());
    require_gpu(context, std::max(index_rows, rows));
    require_selectable(columns);
    std::vector<MTL::Buffer*> resources;
    const Table index_table = make_table(context, arrays_of(*indices.chunks), indices.offsets->data(),
                                         indices.schema->layout.byte_width, resources);
    std::vector<Node> nodes;
    nodes.reserve(columns.size());
    for (const auto& column : columns) nodes.push_back(column_node(context, column, resources));

    const MAColumnTakeParams params{index_rows, rows, index_table.count, 0, nullable ? 1u : 0u, 0};
    auto global = allocate(context, multiply(std::max<uint64_t>(index_rows, 1), sizeof(int64_t), "take scratch size overflow"),
                           Fill::unfilled);
    auto first = allocate(context, MA_FIRST_COUNT * sizeof(uint32_t), Fill::unfilled);
    std::memset(mutable_data(first.get()), 0xff, MA_FIRST_COUNT * sizeof(uint32_t));
    // Dictionary columns: per index chunk, its first valid row and referenced chunks.
    struct Tracking {
        BufferPtr first_valid, referenced;
        uint32_t chunks = 0;
    };
    std::vector<std::optional<Tracking>> tracking(columns.size());
    const size_t segment_count = indices.chunks->size();
    std::vector<std::vector<Segment>> segments(columns.size(), std::vector<Segment>(segment_count));
    std::vector<std::vector<Out>> outs(columns.size());
    for (auto& column : outs) column.resize(segment_count);
    {
        Batch batch(context);
        batch.use(resources);
        const Binding index_entries = bind_new(index_table.entries, context);
        batch.dispatch((std::string("ma_column_take_check_") + indices.schema->format[0]).c_str(), params,
                       {index_entries, bind_new(global, context), bind_new(first, context)},
                       groups(index_rows, MA_GPU_THREADS));
        for (size_t column = 0; column < columns.size(); ++column) {
            if (!has_dictionary(*columns[column].schema)) continue;
            auto& track = tracking[column].emplace();
            track.chunks = nodes[column].table.count;
            const uint64_t entries = std::max<uint64_t>(index_table.count, 1);
            track.first_valid = allocate(context, entries * sizeof(uint32_t), Fill::unfilled);
            std::memset(mutable_data(track.first_valid.get()), 0xff, entries * sizeof(uint32_t));
            track.referenced = allocate(
                context, multiply(multiply(entries, std::max<uint32_t>(track.chunks, 1), "take scratch size overflow"),
                                  sizeof(uint32_t), "take scratch size overflow"),
                Fill::zero);
            auto step = params;
            step.value_chunks = track.chunks;
            batch.dispatch("ma_column_take_track", step,
                           {index_entries, bind_new(nodes[column].table.entries, context), bind_new(global, context),
                            bind_new(track.first_valid, context), bind_new(track.referenced, context)},
                           groups(index_rows, MA_GPU_THREADS));
        }
        for (size_t column = 0; column < columns.size(); ++column)
            for (size_t chunk = 0; chunk < segment_count; ++chunk) {
                const auto& array = *(*indices.chunks)[chunk];
                auto& segment = segments[column][chunk];
                segment.indices = global.get();
                segment.offset = static_cast<uint64_t>((*indices.offsets)[chunk]);
                segment.rows = static_cast<uint64_t>(array.length);
                segment.nulls = !array.buffers.empty() && array.buffers[0];
                if (!columns[column].chunks->empty()) segment.fallback = 0;
                count(outs[column][chunk], nodes[column], segment, batch, context);
            }
        batch.commit_and_wait();
    }
    // A sequential scan stops at the first failing row, whatever the failure.
    const uint32_t null_row = word(first, context, MA_FIRST_NULL), negative = word(first, context, MA_FIRST_NEGATIVE);
    const uint32_t outside = word(first, context, MA_FIRST_OUTSIDE);
    const uint32_t failed = std::min({null_row, negative, outside});
    if (failed != UINT32_MAX) {
        if (failed == null_row) throw Error(MA_EINVAL, "null take index would add a null to a non-nullable root field");
        if (failed == negative) throw Error(MA_EINVAL, "take index is negative");
        throw Error(MA_EINVAL, "take index is outside the logical values range");
    }
    // Index chunk entries: nonempty chunks, in order.
    std::vector<std::optional<uint32_t>> entry_of(segment_count);
    for (uint32_t entry = 0; entry < index_table.count; ++entry) entry_of[index_table.chunks[entry]] = entry;
    for (size_t column = 0; column < columns.size(); ++column) {
        if (!tracking[column]) continue;
        const auto& track = *tracking[column];
        const uint8_t* referenced = read(track.referenced.get(), context).data;
        for (size_t chunk = 0; chunk < segment_count; ++chunk) {
            if (!entry_of[chunk]) continue;
            const uint32_t entry = *entry_of[chunk];
            const uint32_t row = word(track.first_valid, context, entry);
            if (row == UINT32_MAX) continue; // every index null: the fallback decides
            auto& segment = segments[column][chunk];
            segment.referenced.push_back(chunk_of(columns[column], static_cast<uint64_t>(global_at(global, context, row))));
            for (uint32_t source = 0; source < track.chunks; ++source) {
                uint32_t flag;
                std::memcpy(&flag, referenced + (uint64_t{entry} * track.chunks + source) * sizeof(flag), sizeof(flag));
                const size_t position = nodes[column].table.chunks[source];
                if (flag && position != segment.referenced.front()) segment.referenced.push_back(position);
            }
        }
    }
    auto result = materialize(context, outs, segments, resources);
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

Filtered filter(ma_context* context, const std::vector<ChunkedView>& columns, const ChunkedView& selection,
                uint32_t mode, const IntegerPredicate* predicate) {
    const uint64_t rows = static_cast<uint64_t>(selection.offsets->back());
    require_gpu(context, rows);
    require_selectable(columns);
    std::vector<MTL::Buffer*> resources;
    const Table chosen = make_table(context, arrays_of(*selection.chunks), selection.offsets->data(),
                                    predicate ? alignment(*selection.schema) : 1, resources);
    std::vector<Node> nodes;
    nodes.reserve(columns.size());
    for (const auto& column : columns) nodes.push_back(column_node(context, column, resources));
    const bool emit = mode == MA_NULL_SELECTION_EMIT_NULL;
    const MAFilterParams params{rows, chosen.count, emit ? 1u : 0u};

    // A single chunk per column has boundaries only at 0 and rows. For that
    // common case, scan popcounts of 32-bit mask words rather than expanding
    // the mask to one 64-bit flag and position per input row.
    const bool single_outputs = !columns.empty() &&
        std::all_of(columns.begin(), columns.end(), [](const auto& col) { return col.chunks->size() == 1; });
    const bool packed = rows && (predicate || (single_outputs && selection.chunks->size() == 1));
    const uint64_t scan_count = packed ? groups(rows, 32) : rows;
    const uint64_t flag_bytes = multiply(std::max<uint64_t>(scan_count, 1), sizeof(uint64_t), "filter scratch size overflow");
    auto flags = allocate(context, flag_bytes, Fill::unfilled);
    BufferPtr selected_words;
    if (packed) selected_words = allocate(context, multiply(scan_count, sizeof(uint32_t), "filter scratch size overflow"),
                                         Fill::unfilled);
    // The scan writes every entry plus the total, including in the packed case.
    // With no rows it dispatches nothing, so the host writes the zero total.
    auto positions = allocate(context, add(flag_bytes, sizeof(uint64_t), "filter scratch size overflow"),
                              Fill::unfilled);
    if (rows == 0) {
        const uint64_t zero = 0;
        std::memcpy(mutable_data(positions.get()), &zero, sizeof(zero));
    }
    const MAScanParams scan{scan_count, 0, groups(scan_count, MA_SCAN_TILE), 1, 0};
    auto sums = allocate(context, multiply(scan.tiles + 1, sizeof(uint64_t), "filter scratch size overflow"),
                         Fill::unfilled);
    auto scan_flags = allocate(context, sizeof(uint32_t), Fill::zero);
    // Prototype the two-batch route for up to four single-chunk fixed-width
    // columns without dictionaries. Other layouts retain the existing path.
    bool fused = packed && single_outputs && columns.size() <= 4 &&
        std::all_of(columns.begin(), columns.end(), [](const auto& col) {
            return col.schema->layout.kind == LayoutKind::Fixed && !col.schema->dictionary;
        });
    const uint64_t null_tiles = groups(scan_count, MA_GPU_THREADS);
    BufferPtr fused_columns, fused_null_counts;
    if (fused) {
        try {
            fused_columns = allocate(context, multiply(columns.size(), sizeof(MAChunk), "filter scratch size overflow"),
                                     Fill::unfilled);
            fused_null_counts = allocate(context, multiply(multiply(null_tiles, columns.size(), "filter scratch size overflow"),
                                                           sizeof(uint32_t), "filter scratch size overflow"),
                                         Fill::unfilled);
            auto* entries = mutable_data(fused_columns.get());
            for (size_t column = 0; column < columns.size(); ++column)
                std::memcpy(entries + column * sizeof(MAChunk), read(nodes[column].table.entries.get(), context).data,
                            sizeof(MAChunk));
        } catch (const Error& error) {
            if (error.status != MA_EOOM) throw;
            // The extra count scratch is optional: try the established route
            // rather than rejecting an input it may admit under a tight budget.
            fused_columns.reset();
            fused_null_counts.reset();
            fused = false;
        }
    }
    {
        Batch batch(context);
        batch.use(resources);
        const Binding table = bind_new(chosen.entries, context), flag_values = bind_new(flags, context);
        if (predicate && rows) {
            const MAPredicateParams step{rows, predicate->scalar, chosen.count,
                                         fused ? static_cast<uint32_t>(columns.size()) : 0u, predicate->op, 0};
            const std::string name = "ma_predicate_words_" + selection.schema->format;
            // The same shader with columns=0 only writes words and counts.
            batch.dispatch(name.c_str(), step,
                           {table, bind_new(selected_words, context), flag_values,
                            fused ? bind_new(fused_columns, context) : table,
                            fused ? bind_new(fused_null_counts, context) : flag_values},
                           null_tiles);
        } else if (fused) {
            const MAFilterFusedParams fused_params{rows, static_cast<uint32_t>(columns.size()), emit ? 1u : 0u};
            batch.dispatch("ma_filter_word_counts_nulls", fused_params,
                           {table, bind_new(selected_words, context), flag_values, bind_new(fused_columns, context),
                            bind_new(fused_null_counts, context)}, groups(scan_count, MA_GPU_THREADS));
        } else if (packed)
            batch.dispatch("ma_filter_word_counts", params, {table, bind_new(selected_words, context), flag_values},
                           groups(scan_count, MA_GPU_THREADS));
        else
            batch.dispatch("ma_filter_flags", params, {table, flag_values}, groups(rows, MA_GPU_THREADS));
        batch.dispatch("ma_scan_u64_reduce", scan, {flag_values, bind_new(sums, context), bind_new(scan_flags, context)},
                       scan.tiles);
        if (rows) batch.dispatch("ma_scan_u64_partials", scan, {bind_new(sums, context), bind_new(scan_flags, context)}, 1);
        batch.dispatch("ma_scan_u64_apply", scan, {flag_values, bind_new(sums, context), bind_new(positions, context)},
                       scan.tiles);
        batch.commit_and_wait();
    }
    const uint64_t selected = position_at(positions, context, scan_count);
    if (predicate && packed && !single_outputs && !emit &&
        std::all_of(columns.begin(), columns.end(), [&](const auto& col) { return can_scatter_valid_chunks(col, selection); }))
        return scatter_valid_chunks(context, columns, nodes, resources, selected_words, positions, rows, selected);
    // Direct scatter writes fixed-width outputs straight from the selected
    // input rows, so it needs no per-selected-row global-position buffer.
    const bool scatter = fused && std::all_of(columns.begin(), columns.end(), [](const auto& col) {
        const auto width = col.schema->layout.byte_width;
        return width == 1 || width == 2 || width == 4 || width == 8 || width == 16;
    });
    BufferPtr global;
    if (!scatter)
        global = allocate(context, multiply(std::max<uint64_t>(selected, 1), sizeof(int64_t), "filter scratch size overflow"),
                          Fill::unfilled);
    // One output array per values chunk, from that chunk's selected rows.
    std::vector<std::vector<Segment>> segments(columns.size());
    std::vector<std::vector<Out>> outs(columns.size());
    if (fused) {
        const auto* null_counts = read(fused_null_counts.get(), context).data;
        for (size_t column = 0; column < columns.size(); ++column) {
            segments[column].resize(1);
            outs[column].resize(1);
            auto& segment = segments[column][0];
            segment.indices = global.get();
            segment.rows = selected;
            segment.nulls = emit && chosen.validity;
            segment.fallback = 0;
            auto& out = outs[column][0];
            out.node = &nodes[column];
            out.length = selected;
            for (uint64_t tile = 0; tile < null_tiles; ++tile) {
                uint32_t value;
                std::memcpy(&value, null_counts + (tile * columns.size() + column) * sizeof(value), sizeof(value));
                out.nulls += value;
            }
            if (out.nulls > selected) throw Error(MA_EBACKEND, "filter null count exceeds selected rows");
        }
        fused_null_counts.reset();
        fused_columns.reset();
        // Exact selected and null counts are now known; reserve every output in
        // the same column order as the existing host planner.
        for (size_t column = 0; column < columns.size(); ++column) {
            plan(outs[column][0], segments[column][0], context);
            if (scatter) reserve_filter_scatter(outs[column][0], context);
            else reserve_and_allocate(outs[column][0], context);
        }
        // Four output columns can share each row's rank calculation. This
        // descriptor is optional: on a tight budget use independent scatters.
        BufferPtr scatter_columns;
        if (scatter && columns.size() == 4 && selected) {
            try {
                scatter_columns = allocate(context, 4 * sizeof(MAChunk), Fill::unfilled);
                auto* entries = mutable_data(scatter_columns.get());
                for (size_t column = 0; column < columns.size(); ++column) {
                    MAChunk entry{};
                    std::memcpy(&entry, read(nodes[column].table.entries.get(), context).data, sizeof(entry));
                    entry.base = nodes[column].schema->layout.byte_width;
                    std::memcpy(entries + column * sizeof(entry), &entry, sizeof(entry));
                }
            } catch (const Error& error) {
                if (error.status != MA_EOOM) throw;
                scatter_columns.reset();
            }
        }
        {
            Batch batch(context);
            batch.use(resources);
            if (scatter) {
                for (size_t column = 0; column < columns.size(); ++column) {
                    auto& out = outs[column][0];
                    if (!out.length) continue;
                    const auto table = bind_new(nodes[column].table.entries, context);
                    if (out.buffers[0])
                        batch.dispatch("ma_filter_validity_fragments", params,
                                       {bind_new(chosen.entries, context), table, bind_new(selected_words, context),
                                        bind_new(positions, context), bind_new(out.buffers[0], context)},
                                       groups(scan_count, MA_GPU_THREADS));
                    if (!scatter_columns)
                        batch.dispatch(kernel("ma_filter_scatter_w", nodes[column].schema->layout.byte_width).c_str(), params,
                                       {bind_new(chosen.entries, context), table, bind_new(selected_words, context),
                                        bind_new(positions, context), bind_new(out.buffers[1], context)},
                                       groups(rows, MA_GPU_THREADS));
                }
                if (scatter_columns) {
                    const MAFilterFusedParams fused_params{rows, 4, emit ? 1u : 0u};
                    batch.dispatch("ma_filter_scatter_four", fused_params,
                                   {bind_new(chosen.entries, context), bind_new(scatter_columns, context),
                                    bind_new(selected_words, context), bind_new(positions, context),
                                    bind_new(outs[0][0].buffers[1], context), bind_new(outs[1][0].buffers[1], context),
                                    bind_new(outs[2][0].buffers[1], context), bind_new(outs[3][0].buffers[1], context)},
                                   groups(rows, MA_GPU_THREADS));
                }
            } else {
                batch.dispatch("ma_filter_word_compact", params,
                               {bind_new(chosen.entries, context), bind_new(selected_words, context),
                                bind_new(positions, context), bind_new(global, context)}, groups(rows, MA_GPU_THREADS));
                for (size_t column = 0; column < columns.size(); ++column)
                    fill(outs[column][0], segments[column][0], batch, context);
            }
            batch.commit_and_wait();
        }
        Filtered result;
        result.rows = selected;
        result.columns.resize(columns.size());
        for (size_t column = 0; column < columns.size(); ++column)
            result.columns[column].push_back(build(outs[column][0], context));
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    {
        Batch batch(context);
        batch.use(resources);
        if (packed)
            batch.dispatch("ma_filter_word_compact", params,
                           {bind_new(chosen.entries, context), bind_new(selected_words, context),
                            bind_new(positions, context), bind_new(global, context)}, groups(rows, MA_GPU_THREADS));
        else
            batch.dispatch("ma_filter_compact", params,
                           {bind_new(chosen.entries, context), bind_new(positions, context), bind_new(global, context)},
                           groups(rows, MA_GPU_THREADS));
        for (size_t column = 0; column < columns.size(); ++column) {
            const auto& offsets = *columns[column].offsets;
            const size_t chunks = columns[column].chunks->size();
            segments[column].resize(chunks);
            outs[column].resize(chunks);
            uint64_t begin = 0;
            for (size_t chunk = 0; chunk < chunks; ++chunk) {
                auto& segment = segments[column][chunk];
                const uint64_t end = filter_prefix(positions, selected_words, context, offsets[chunk + 1], rows, selected);
                segment.indices = global.get();
                segment.offset = begin;
                segment.rows = end - begin;
                segment.nulls = emit && chosen.validity;
                segment.fallback = chunk;
                count(outs[column][chunk], nodes[column], segment, batch, context);
                begin = end;
            }
        }
        batch.commit_and_wait();
    }
    Filtered result{materialize(context, outs, segments, resources), selected};
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

std::vector<ArrayPtr> combine(ma_context* context, const std::vector<ChunkedView>& columns) {
    uint64_t rows = 0;
    for (const auto& column : columns) rows = std::max(rows, static_cast<uint64_t>(column.offsets->back()));
    require_gpu(context, rows);
    require_selectable(columns);
    std::vector<MTL::Buffer*> resources;
    std::vector<Node> nodes;
    nodes.reserve(columns.size());
    for (const auto& column : columns) nodes.push_back(column_node(context, column, resources));
    std::vector<std::vector<Segment>> segments(columns.size(), std::vector<Segment>(1));
    std::vector<std::vector<Out>> outs(columns.size());
    for (auto& column : outs) column.resize(1);
    {
        Batch batch(context);
        batch.use(resources);
        for (size_t column = 0; column < columns.size(); ++column) {
            // Every row in order: each nonempty chunk is referenced, the first first.
            auto& segment = segments[column][0];
            segment.rows = static_cast<uint64_t>(columns[column].offsets->back());
            for (size_t chunk = 0; chunk < columns[column].chunks->size(); ++chunk)
                if ((*columns[column].chunks)[chunk]->length) segment.referenced.push_back(chunk);
            if (!columns[column].chunks->empty()) segment.fallback = 0;
            count(outs[column][0], nodes[column], segment, batch, context);
        }
        batch.commit_and_wait();
    }
    auto arrays = materialize(context, outs, segments, resources);
    std::vector<ArrayPtr> result;
    for (auto& column : arrays) result.push_back(std::move(column[0]));
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

// ---- sorting ------------------------------------------------------------------

// Byte-normalized CPU records split into 4- or 8-byte radix keys, written on
// the GPU; a class key is dropped when only one class occurs.
std::vector<Encoded> encode(ma_context* context, const Key& key, const Classes& classes, uint64_t count) {
    std::vector<MTL::Buffer*> resources;
    std::vector<const ArrayData*> arrays(key.rows.count);
    for (size_t chunk = 0; chunk < key.rows.count; ++chunk) arrays[chunk] = key.rows.chunks[chunk].get();
    MASortEncodeParams params{};
    params.rows = count;
    params.descending = key.descending ? 1 : 0;
    params.value_class = classes.value;
    params.nan_class = classes.nan;
    params.null_class = classes.null;
    std::string name;
    std::vector<std::pair<uint32_t, uint32_t>> layout; // (key width, key bits), least significant first
    bool class_key = false;
    uint64_t align = 1;
    BufferPtr ranks;
    std::function<uint64_t(const ArrayData&)> base;
    if (key.spec.kind == Kind::Dictionary) {
        uint64_t entries = 0;
        for (const auto& [dictionary, first] : key.ranks->base)
            entries = std::max(entries, first + static_cast<uint64_t>(dictionary->length));
        params.compact = entries <= (uint64_t{1} << 32) ? 1 : 0;
        ranks = allocate(context, multiply(std::max<uint64_t>(entries, 1), sizeof(uint64_t), "sort scratch size overflow"),
                         Fill::zero);
        if (entries) std::memcpy(mutable_data(ranks.get()), key.ranks->ranks->data(), entries * sizeof(uint64_t));
        base = [&](const ArrayData& array) { return key.ranks->base.at(array.dictionary.get()); };
        name = std::string("ma_sort_encode_dictionary_") + key.schema->format[0];
        align = key.schema->layout.byte_width;
        if (params.compact) {
            layout = {{8, 40}};
        } else {
            layout = {{8, 64}, {4, 8}};
            class_key = true;
        }
    } else {
        const uint64_t width = key.spec.width;
        params.transform = key.spec.transform == Transform::Signed  ? MA_TRANSFORM_SIGNED
                           : key.spec.transform == Transform::Float ? MA_TRANSFORM_FLOAT
                           : key.spec.transform == Transform::Boolean ? MA_TRANSFORM_BOOLEAN
                                                                       : MA_TRANSFORM_UNSIGNED;
        align = key.spec.transform == Transform::Boolean ? 1 : std::min<uint64_t>(width, 8);
        switch (width) {
        case 1: layout = {{4, 16}}; break;
        case 2: layout = {{4, 24}}; break;
        case 4: layout = {{8, 40}}; break;
        case 8: layout = {{8, 64}, {4, 8}}; break;
        case 16: layout = {{8, 64}, {8, 64}, {4, 8}}; break;
        case 32: layout = {{8, 64}, {8, 64}, {8, 64}, {8, 64}, {4, 8}}; break;
        default: throw Error(MA_EBACKEND, "internal sort key width has no GPU record");
        }
        class_key = width >= 8;
        name = kernel("ma_sort_encode_w", width);
    }
    const Table table = make_table(context, arrays, key.rows.offsets, align, resources, base);
    params.chunks = table.count;
    auto present = allocate(context, sizeof(uint32_t), Fill::zero);
    std::vector<Encoded> result;
    for (const auto& [width, bits] : layout)
        result.push_back({allocate(context, multiply(count, width, "sort scratch size overflow"), Fill::unfilled), width, bits});
    {
        std::vector<Binding> bindings{bind_new(table.entries, context), bind_new(present, context),
                                      bind_new(ranks ? ranks : present, context)};
        for (const auto& encoded : result) bindings.push_back(bind_new(encoded.keys, context));
        if (ranks && params.compact) bindings.push_back(bind_new(present, context)); // class keys: unused
        Batch batch(context);
        batch.use(resources);
        batch.dispatch(name.c_str(), params, bindings, groups(count, MA_GPU_THREADS));
        batch.commit_and_wait();
    }
    if (class_key && std::popcount(word(present, context)) <= 1) result.pop_back(); // a constant class orders nothing
    return result;
}

BufferPtr sort_indices(ma_context* context, std::vector<Key>& keys, uint64_t count, uint32_t null_placement) {
    require_gpu(context, count);
    for (const auto& key : keys)
        if (key.spec.kind == Kind::Bytes) // strings and binaries, fixed-size binaries included
            throw Error(MA_ENOTSUP, "GPU sort supports numeric, temporal, decimal, Boolean, dictionary and null keys");
    const auto classes = classes_for(null_placement);
    std::vector<std::unique_ptr<DictionaryRanks>> ranks;
    for (auto& key : keys)
        if (key.spec.kind == Kind::Dictionary) {
            ranks.push_back(rank_dictionaries(context, key.rows, *key.schema));
            key.ranks = ranks.back().get();
        }
    // Least significant key first, each a stable reordering of the positions.
    BufferPtr positions;
    for (auto key = keys.rbegin(); key != keys.rend() && count; ++key) {
        if (key->spec.kind == Kind::Null) continue; // all ties
        for (const auto& encoded : encode(context, *key, classes, count))
            sort_positions(context, encoded.keys.get(), encoded.width, encoded.bits, positions, count);
    }
    if (!positions && count) {
        positions = allocate(context, multiply(count, sizeof(uint64_t), "sort indices size overflow"), Fill::unfilled);
        const MARadixParams params{count, 0, 0, 0, 0, 0, 0, 1, 0};
        Batch batch(context);
        batch.dispatch("ma_iota_u64", params, {bind_new(positions, context)}, groups(count, MA_GPU_THREADS));
        batch.commit_and_wait();
    }
    record_gpu(context, 1, 0, 0, 0);
    return positions;
}

// ---- inversion ----------------------------------------------------------------

Inverted invert_permutation(ma_context* context, const Rows& rows, const Schema& schema) {
    const uint64_t count = rows.length(), width = schema.layout.byte_width;
    require_gpu(context, count);
    std::vector<MTL::Buffer*> resources;
    std::vector<const ArrayData*> arrays(rows.count);
    for (size_t chunk = 0; chunk < rows.count; ++chunk) arrays[chunk] = rows.chunks[chunk].get();
    const Table table = make_table(context, arrays, rows.offsets, width, resources);
    const uint64_t seen_bytes = multiply(std::max<uint64_t>(groups(count, 32), 1), sizeof(uint32_t),
                                         "inversion scratch size overflow");
    auto seen = allocate(context, seen_bytes, Fill::zero); // the first check starts from this empty bitmap
    auto errors = allocate(context, MA_FIRST_COUNT * sizeof(uint32_t), Fill::unfilled);
    auto null_counts = allocate(context, multiply(std::max<uint64_t>(groups(count, MA_GPU_THREADS), 1),
                                                  sizeof(uint32_t), "inversion scratch size overflow"),
                                Fill::unfilled);
    const std::string check_kernel = std::string("ma_invert_rows_check_") + schema.format[0];
    // Checks rows [0, limit): the repeat flag and the first negative and
    // out-of-range rows. A re-check clears the bitmap the first one set.
    bool clear = false;
    const auto check = [&](uint64_t limit) {
        const uint32_t initial[MA_FIRST_COUNT] = {0, UINT32_MAX, UINT32_MAX};
        std::memcpy(mutable_data(errors.get()), initial, sizeof(initial));
        if (clear) std::memset(mutable_data(seen.get()), 0, static_cast<size_t>(seen_bytes));
        clear = true;
        const MAInvertParams params{count, limit, table.count, 0};
        Batch batch(context);
        batch.use(resources);
        batch.dispatch(check_kernel.c_str(), params,
                       {bind_new(table.entries, context), bind_new(seen, context), bind_new(errors, context),
                        bind_new(null_counts, context)},
                       groups(limit, MA_GPU_THREADS));
        batch.commit_and_wait();
        return std::array<uint32_t, 3>{word(errors, context, 0), word(errors, context, MA_FIRST_NEGATIVE),
                                       word(errors, context, MA_FIRST_OUTSIDE)};
    };
    const auto [flags, negative, outside] = check(count);
    uint64_t nulls = 0;
    {
        const uint8_t* counts = read(null_counts.get(), context).data; // one host view, not one per tile
        for (uint64_t tile = 0; tile < groups(count, MA_GPU_THREADS); ++tile) {
            uint32_t tile_nulls;
            std::memcpy(&tile_nulls, counts + tile * sizeof(tile_nulls), sizeof(tile_nulls));
            nulls += tile_nulls;
        }
    }
    const uint32_t failed = std::min(negative, outside);
    if ((flags & MA_GPU_ERROR_REPEAT) || failed != UINT32_MAX) {
        // Rows before the first out-of-range entry repeat one another exactly
        // when checking only those rows finds a repeat.
        bool repeat = (flags & MA_GPU_ERROR_REPEAT) != 0;
        if (repeat && failed != UINT32_MAX) repeat = (check(failed)[0] & MA_GPU_ERROR_REPEAT) != 0;
        if (repeat) throw Error(MA_EINVAL, "permutation repeats an index");
        throw Error(MA_EINVAL, failed == negative ? "permutation index is negative"
                                                  : "permutation index is outside the logical rows");
    }
    // Unwritten rows are null with a zero payload; the seen bitmap is their validity.
    const uint64_t bytes = multiply(count, width, "inversion output size overflow");
    const uint64_t validity_bytes = nulls ? cpu::bitmap_bytes(count) : 0;
    uint64_t capacity = bytes ? padded_capacity(bytes, context) : 0;
    if (validity_bytes) capacity = add(capacity, padded_capacity(validity_bytes, context), "inversion capacity overflow");
    auto reservation = reserve(context, capacity);
    Inverted result{};
    result.nulls = nulls;
    if (bytes) result.values = allocate_reserved(context, reservation, bytes, nulls ? Fill::zero : Fill::unfilled);
    if (validity_bytes) {
        result.validity = allocate_reserved(context, reservation, validity_bytes, Fill::unfilled);
        std::memcpy(mutable_data(result.validity.get()), read(seen.get(), context).data,
                    static_cast<size_t>(validity_bytes));
    }
    if (count) {
        const MAInvertParams params{count, count, table.count, 0};
        Batch batch(context);
        batch.use(resources);
        batch.dispatch(kernel("ma_invert_rows_scatter_w", width).c_str(), params,
                       {bind_new(table.entries, context), bind_new(result.values, context)},
                       groups(count, MA_GPU_THREADS));
        batch.commit_and_wait();
    }
    record_gpu(context, 1, 0, 0, 0);
    return result;
}
} // namespace ma::detail::gpu
