#include "gpu_scan_u32.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <unordered_map>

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
static_assert(sizeof(MAFilterNullColumn) == 16 && sizeof(MAFilterNullParams) == 24 &&
              sizeof(MAFilterScatterColumn) == 32 && sizeof(MAFilterScatterParams) == 24 &&
              sizeof(MASegmentGatherParams) == 24 && sizeof(MASortPackField) == 32 &&
              sizeof(MASortPackParams) == 528,
              "Phase 3 kernel parameter and descriptor sizes must match MSL");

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
    table.entries = allocate_scratch(context, std::max<uint64_t>(entries.size(), 1) * sizeof(MAChunk), Fill::unfilled);
    if (!entries.empty()) {
        std::memcpy(mutable_data(table.entries.get()), entries.data(), entries.size() * sizeof(MAChunk));
    } else {
        const MAChunk empty{};
        std::memcpy(mutable_data(table.entries.get()), &empty, sizeof(empty));
    }
    return table;
}
std::vector<const ArrayData*> arrays_of(const std::vector<ArrayPtr>& chunks) {
    std::vector<const ArrayData*> result;
    result.reserve(chunks.size());
    for (const auto& chunk : chunks) result.push_back(chunk.get());
    return result;
}

// ---- selection ----------------------------------------------------------------

const char* const selection_layouts =
    "GPU selection supports fixed-width, binary, Boolean, null, list and struct columns";

bool selectable(const Schema& schema) {
    switch (schema.layout.kind) {
    case LayoutKind::Null:
    case LayoutKind::Boolean:
    case LayoutKind::Fixed:
    case LayoutKind::Binary: return true;
    case LayoutKind::List:
        return schema.children.size() == 1 && selectable(*schema.children[0]);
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
// Typed gathers and offset tables need element alignment; other widths copy bytes.
uint64_t alignment(const Schema& schema) {
    if (schema.layout.kind == LayoutKind::Binary || schema.layout.kind == LayoutKind::List)
        return schema.layout.offset_width;
    const uint64_t width = schema.layout.byte_width;
    if (schema.layout.kind != LayoutKind::Fixed) return 1;
    return width == 2 || width == 4 || width == 8 || width == 16 ? width : 1;
}

namespace {
bool has_direct_dictionary(const Schema& schema) {
    if (schema.dictionary) return true;
    if (schema.layout.kind != LayoutKind::Struct) return false;
    return std::any_of(schema.children.begin(), schema.children.end(),
                       [](const auto& child) { return has_direct_dictionary(*child); });
}
bool has_segments(const Schema& schema) {
    if (schema.layout.kind == LayoutKind::Binary || schema.layout.kind == LayoutKind::List) return true;
    return std::any_of(schema.children.begin(), schema.children.end(),
                       [](const auto& child) { return has_segments(*child); });
}
Table make_node_table(ma_context* context, const Schema& schema, const std::vector<const ArrayData*>& arrays,
                      const int64_t* first, const int64_t* child_first, std::vector<MTL::Buffer*>& resources) {
    Table table;
    const uint64_t align = alignment(schema);
    std::vector<MAChunk> entries;
    for (size_t index = 0; index < arrays.size(); ++index) {
        const ArrayData& array = *arrays[index];
        if (!array.length) continue;
        MAChunk entry{};
        entry.first = static_cast<uint64_t>(first[index]);
        entry.rows = static_cast<uint64_t>(array.length);
        if (array.buffers.size() > 1 && array.buffers[1]) {
            const ma_buffer* values = array.buffers[1].get();
            if (device_view(values, context).offset % align)
                throw Error(MA_ENOTSUP, "GPU routes require element-aligned value offsets");
            entry.values = address(values, context);
            resources.push_back(resource(values, context));
        }
        if (!array.buffers.empty() && array.buffers[0]) {
            entry.validity = address(array.buffers[0].get(), context);
            resources.push_back(resource(array.buffers[0].get(), context));
            table.validity = true;
        }
        if (schema.layout.kind == LayoutKind::Binary && array.buffers.size() > 2 && array.buffers[2]) {
            entry.reserved = address(array.buffers[2].get(), context);
            resources.push_back(resource(array.buffers[2].get(), context));
        } else if (schema.layout.kind == LayoutKind::List && child_first) {
            entry.reserved = static_cast<uint64_t>(child_first[index]);
        }
        entries.push_back(entry);
        table.chunks.push_back(index);
    }
    table.count = static_cast<uint32_t>(entries.size());
    table.entries = allocate_scratch(context, std::max<uint64_t>(entries.size(), 1) * sizeof(MAChunk), Fill::unfilled);
    if (!entries.empty()) {
        std::memcpy(mutable_data(table.entries.get()), entries.data(), entries.size() * sizeof(MAChunk));
    } else {
        const MAChunk empty{};
        std::memcpy(mutable_data(table.entries.get()), &empty, sizeof(empty));
    }
    return table;
}
} // namespace

Node make_node(ma_context* context, std::shared_ptr<const Schema> schema, std::vector<const ArrayData*> arrays,
               const int64_t* first, std::vector<MTL::Buffer*>& resources) {
    Node node;
    node.schema = std::move(schema);
    const auto kind = node.schema->layout.kind;
    if (kind == LayoutKind::List) {
        std::vector<int64_t> child_first(arrays.size() + 1, 0);
        std::vector<const ArrayData*> parts;
        parts.reserve(arrays.size());
        for (size_t i = 0; i < arrays.size(); ++i) {
            const ArrayData* child = arrays[i]->children[0].get();
            parts.push_back(child);
            child_first[i + 1] = static_cast<int64_t>(
                add(static_cast<uint64_t>(child_first[i]), static_cast<uint64_t>(child->length),
                    "list child row offset overflow"));
        }
        node.table = make_node_table(context, *node.schema, arrays, first, child_first.data(), resources);
        node.children.push_back(
            make_node(context, node.schema->children[0], std::move(parts), child_first.data(), resources));
    } else {
        if (kind != LayoutKind::Null)
            node.table = make_node_table(context, *node.schema, arrays, first, nullptr, resources);
        if (kind == LayoutKind::Struct)
            for (size_t child = 0; child < node.schema->children.size(); ++child) {
                std::vector<const ArrayData*> parts;
                parts.reserve(arrays.size());
                for (const auto* array : arrays) parts.push_back(array->children[child].get());
                node.children.push_back(
                    make_node(context, node.schema->children[child], std::move(parts), first, resources));
            }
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
// The chunk holding a logical row, skipping empty chunks, as the CPU finds it.
size_t chunk_of(const ChunkedView& column, uint64_t row) {
    const auto& offsets = *column.offsets;
    return static_cast<size_t>(std::upper_bound(offsets.begin(), offsets.end(), static_cast<int64_t>(row)) -
                               offsets.begin() - 1);
}
} // namespace

void count(Out& out, const Node& node, const Segment& segment, Batch& batch, ma_context* context) {
    out.node = &node;
    out.length = segment.rows;
    const bool source_nulls = node.table.validity &&
        std::any_of(node.arrays.begin(), node.arrays.end(),
                    [](const ArrayData* array) { return array && array->length && array->null_count != 0; });
    if (node.schema->layout.kind == LayoutKind::Null) {
        out.nulls = segment.rows;
    } else if (segment.rows && (segment.nulls || source_nulls)) {
        const uint64_t tiles = groups(segment.rows, MA_GPU_THREADS);
        out.counts = scratch(context, multiply(tiles, sizeof(uint32_t), "selection scratch size overflow"),
                             Fill::unfilled);
        batch.dispatch("ma_count_nulls", gather_params(segment, node),
                       {index_binding(segment, node, context), bind_new(node.table.entries, context),
                        bind_new(out.counts, context)},
                       tiles);
    }
    if (node.schema->layout.kind == LayoutKind::Struct) {
        out.children.resize(node.children.size());
        for (size_t child = 0; child < node.children.size(); ++child)
            count(out.children[child], node.children[child], segment, batch, context);
    } else if (node.schema->layout.kind == LayoutKind::List) {
        out.children.resize(1);
        out.children[0].node = &node.children[0];
    }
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

namespace {
struct SegState {
    BufferPtr lengths;
    Scan scan;
    ScanU32 scan_u32;
    bool is_u32 = false;
    bool deferred_apply = false; // Binary: scan apply writes directly into out.buffers[1]
    BufferPtr scanned_offsets;   // List only (needed during expand before output allocation)
    uint64_t total = 0;
    BufferPtr child_indices;
    Segment child_segment;
};
using SegStateMap = std::unordered_map<const Out*, SegState>;

void init_empty_out_tree(Out& out, const Node& node) {
    out.node = &node;
    out.length = 0;
    out.nulls = 0;
    out.children.resize(node.children.size());
    for (size_t i = 0; i < node.children.size(); ++i)
        init_empty_out_tree(out.children[i], node.children[i]);
}

void collect_segment_level(Out& out, const Segment& seg,
                           std::vector<std::pair<Out*, const Segment*>>& level_nodes) {
    const auto kind = out.node->schema->layout.kind;
    if (kind == LayoutKind::Binary || kind == LayoutKind::List) {
        level_nodes.emplace_back(&out, &seg);
    } else if (kind == LayoutKind::Struct) {
        for (auto& child : out.children) collect_segment_level(child, seg, level_nodes);
    }
}

void prepare_segment_trees(ma_context* context,
                           std::vector<std::pair<Out*, const Segment*>> frontier,
                           const std::vector<MTL::Buffer*>& resources,
                           SegStateMap& seg_states) {
    while (!frontier.empty()) {
        std::vector<std::pair<Out*, const Segment*>> level_nodes;
        for (const auto& [out, seg] : frontier) collect_segment_level(*out, *seg, level_nodes);
        if (level_nodes.empty()) break;

        bool any_nonempty = false;
        for (const auto& [out, seg] : level_nodes) {
            seg_states.try_emplace(out);
            if (out->length > 0) any_nonempty = true;
        }
        if (any_nonempty) {
            auto scan_flags_u32 = scratch(context, sizeof(uint32_t), Fill::zero);
            auto scan_flags_u64 = scratch(context, sizeof(uint32_t), Fill::zero);
            {
                Batch scan_batch(context);
                scan_batch.use(resources);
                for (const auto& [out, seg] : level_nodes) {
                    if (!out->length) continue;
                    auto& st = seg_states.at(out);
                    const auto kind = out->node->schema->layout.kind;
                    const uint32_t off_w = out->node->schema->layout.offset_width;
                    st.is_u32 = (off_w == 4);
                    st.deferred_apply = (kind == LayoutKind::Binary);
                    const MASegmentGatherParams gp{out->length, seg->offset, out->node->table.count,
                                                   seg->indices ? 0u : 1u};
                    if (st.is_u32) {
                        st.lengths = scratch(context,
                                             multiply(out->length, sizeof(uint32_t), "selection scratch size overflow"),
                                             Fill::unfilled);
                        st.scan_u32 = prepare_scan_u32(context, out->length, true);
                        scan_batch.dispatch("ma_segment_lengths_o4_u32", gp,
                                            {index_binding(*seg, *out->node, context),
                                             bind_new(out->node->table.entries, context),
                                             bind_new(st.lengths, context)},
                                            groups(out->length, MA_GPU_THREADS));
                        if (st.deferred_apply) {
                            encode_scan_u32_reduce(scan_batch, context, st.scan_u32, bind_new(st.lengths, context),
                                                   bind_new(scan_flags_u32, context));
                        } else {
                            st.scanned_offsets = scratch(
                                context,
                                multiply(add(out->length, 1, "offset count overflow"), sizeof(uint32_t),
                                         "selection scratch size overflow"),
                                Fill::unfilled);
                            encode_scan_u32(scan_batch, context, st.scan_u32, bind_new(st.lengths, context),
                                            bind_new(st.scanned_offsets, context), bind_new(scan_flags_u32, context));
                        }
                    } else {
                        st.lengths = scratch(context,
                                             multiply(out->length, sizeof(uint64_t), "selection scratch size overflow"),
                                             Fill::unfilled);
                        st.scan = prepare_scan(context, out->length);
                        scan_batch.dispatch("ma_segment_lengths_o8", gp,
                                            {index_binding(*seg, *out->node, context),
                                             bind_new(out->node->table.entries, context),
                                             bind_new(st.lengths, context)},
                                            groups(out->length, MA_GPU_THREADS));
                        if (st.deferred_apply) {
                            const Binding sums = bind_new(st.scan.sums, context);
                            const Binding sf = bind_new(scan_flags_u64, context);
                            scan_batch.dispatch("ma_scan_u64_reduce", st.scan.params,
                                                {bind_new(st.lengths, context), sums, sf}, st.scan.params.tiles);
                            scan_batch.dispatch("ma_scan_u64_partials", st.scan.params, {sums, sf}, 1);
                        } else {
                            st.scanned_offsets = scratch(
                                context,
                                multiply(add(out->length, 1, "offset count overflow"), sizeof(uint64_t),
                                         "selection scratch size overflow"),
                                Fill::unfilled);
                            encode_scan(scan_batch, context, st.scan, bind_new(st.lengths, context),
                                        bind_new(st.scanned_offsets, context), bind_new(scan_flags_u64, context));
                        }
                    }
                }
                scan_batch.commit_and_wait();
            }
            if (word(scan_flags_u64, context) & MA_GPU_ERROR_OVERFLOW)
                throw Error(MA_EOVERFLOW, "selected segment size overflow");
            if (word(scan_flags_u32, context) & MA_GPU_ERROR_OVERFLOW)
                throw Error(MA_EOVERFLOW, "selected values exceed 32-bit Arrow offsets");
            for (const auto& [out, seg] : level_nodes) {
                if (!out->length) continue;
                auto& st = seg_states.at(out);
                if (st.is_u32) {
                    st.total = st.deferred_apply ? word(st.scan_u32.sums, context, st.scan_u32.params.tiles)
                                                 : word(st.scanned_offsets, context, out->length);
                    if (!st.deferred_apply) {
                        st.lengths.reset();
                        st.scan_u32.sums.reset();
                    }
                } else {
                    st.total = st.deferred_apply ? position_at(st.scan.sums, context, st.scan.params.tiles)
                                                 : position_at(st.scanned_offsets, context, out->length);
                    if (!st.deferred_apply) {
                        st.lengths.reset();
                        st.scan.sums.reset();
                    }
                }
                const uint32_t off_w = out->node->schema->layout.offset_width;
                if (off_w == 4 && st.total > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
                    throw Error(MA_EOVERFLOW, "selected values exceed 32-bit Arrow offsets");
                if (st.total > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
                    throw Error(MA_EOVERFLOW, "selected values exceed 64-bit Arrow offsets");
                if (out->node->schema->layout.kind == LayoutKind::List && st.total > 0)
                    require_gpu(context, st.total);
            }
        }

        struct ChildDictTrack {
            Out* list_out = nullptr;
            BufferPtr dummy_index, first_valid, referenced;
            uint32_t chunks = 0;
        };
        std::vector<ChildDictTrack> tracks;
        std::vector<std::pair<Out*, const Segment*>> next_frontier;
        bool any_child_expand = false;
        for (const auto& [out, seg] : level_nodes) {
            if (out->node->schema->layout.kind != LayoutKind::List) continue;
            auto& st = seg_states.at(out);
            st.child_segment.fallback = seg->fallback;
            if (st.total == 0) {
                st.child_segment.rows = 0;
                st.child_segment.nulls = false;
                init_empty_out_tree(out->children[0], out->node->children[0]);
                next_frontier.emplace_back(&out->children[0], &st.child_segment);
            } else {
                any_child_expand = true;
            }
        }
        if (any_child_expand) {
            {
                Batch child_batch(context);
                child_batch.use(resources);
                for (const auto& [out, seg] : level_nodes) {
                    if (out->node->schema->layout.kind != LayoutKind::List) continue;
                    auto& st = seg_states.at(out);
                    if (st.total == 0) continue;
                    const uint32_t off_w = out->node->schema->layout.offset_width;
                    st.child_indices = scratch(
                        context, multiply(st.total, sizeof(int64_t), "selection scratch size overflow"), Fill::unfilled);
                    const MASegmentGatherParams ep{out->length, seg->offset, out->node->table.count,
                                                   seg->indices ? 0u : 1u};
                    child_batch.dispatch(off_w == 4 ? "ma_list_expand_indices_o4" : "ma_list_expand_indices_o8", ep,
                                         {index_binding(*seg, *out->node, context),
                                          bind_new(out->node->table.entries, context),
                                          bind_new(st.scanned_offsets, context), bind_new(st.child_indices, context)},
                                         groups(out->length, MA_GPU_SIMD_GROUPS));
                    st.child_segment.indices = st.child_indices.get();
                    st.child_segment.offset = 0;
                    st.child_segment.rows = st.total;
                    st.child_segment.nulls = false;
                    const Node& child_node = out->node->children[0];
                    count(out->children[0], child_node, st.child_segment, child_batch, context);
                    if (has_direct_dictionary(*child_node.schema)) {
                        ChildDictTrack tr;
                        tr.list_out = out;
                        tr.chunks = child_node.table.count;
                        tr.dummy_index = allocate_scratch(context, sizeof(MAChunk), Fill::unfilled);
                        const MAChunk idx_entry{0, 0, 0, st.total, 0, 0};
                        std::memcpy(mutable_data(tr.dummy_index.get()), &idx_entry, sizeof(idx_entry));
                        tr.first_valid = scratch(context, sizeof(uint32_t), Fill::unfilled);
                        child_batch.fill(tr.first_valid.get(), 0, sizeof(uint32_t), 0xff);
                        tr.referenced = scratch(
                            context,
                            multiply(std::max<uint32_t>(tr.chunks, 1), sizeof(uint32_t),
                                     "selection scratch size overflow"),
                            Fill::zero);
                        const MAColumnTakeParams tp{st.total, 0, 1u, tr.chunks, 0u, 0u};
                        child_batch.dispatch(
                            "ma_column_take_track", tp,
                            {bind_new(tr.dummy_index, context), bind_new(child_node.table.entries, context),
                             bind_new(st.child_indices, context), bind_new(tr.first_valid, context),
                             bind_new(tr.referenced, context)},
                            groups(st.total, MA_GPU_THREADS));
                        tracks.push_back(std::move(tr));
                    }
                    next_frontier.emplace_back(&out->children[0], &st.child_segment);
                }
                child_batch.commit_and_wait();
            }
            for (const auto& tr : tracks) {
                const uint32_t row0 = word(tr.first_valid, context, 0);
                if (row0 == UINT32_MAX || tr.chunks == 0) continue;
                auto& st = seg_states.at(tr.list_out);
                const Node& child_node = tr.list_out->node->children[0];
                const uint64_t g0 = static_cast<uint64_t>(global_at(st.child_indices, context, row0));
                const auto* chunk_bytes = read(child_node.table.entries.get(), context).data;
                size_t first_pos = child_node.table.chunks[0];
                for (uint32_t s = 0; s < tr.chunks; ++s) {
                    MAChunk entry{};
                    std::memcpy(&entry, chunk_bytes + s * sizeof(entry), sizeof(entry));
                    if (g0 >= entry.first && g0 < entry.first + entry.rows) {
                        first_pos = child_node.table.chunks[s];
                        break;
                    }
                }
                st.child_segment.referenced.push_back(first_pos);
                const uint8_t* ref_bytes = read(tr.referenced.get(), context).data;
                for (uint32_t s = 0; s < tr.chunks; ++s) {
                    uint32_t flag = 0;
                    std::memcpy(&flag, ref_bytes + s * sizeof(flag), sizeof(flag));
                    const size_t pos = child_node.table.chunks[s];
                    if (flag && pos != first_pos) st.child_segment.referenced.push_back(pos);
                }
            }
        }
        frontier = std::move(next_frontier);
    }
}

void plan_tree(Out& out, const Segment& segment, const SegStateMap* seg_states, ma_context* context) {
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
    case LayoutKind::Binary: {
        const auto& st = seg_states->at(&out);
        const uint64_t offset_bytes = multiply(add(out.length, 1, "offset count overflow"), layout.offset_width,
                                               "offset buffer size overflow");
        out.bytes = {validity, offset_bytes, st.total};
        break;
    }
    case LayoutKind::List: {
        const auto& st = seg_states->at(&out);
        const uint64_t offset_bytes = multiply(add(out.length, 1, "offset count overflow"), layout.offset_width,
                                               "offset buffer size overflow");
        out.bytes = {validity, offset_bytes};
        plan_tree(out.children[0], st.child_segment, seg_states, context);
        break;
    }
    default:
        out.bytes = {validity};
        for (auto& child : out.children) plan_tree(child, segment, seg_states, context);
        break;
    }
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

void fill_tree(const Out& out, const Segment& segment, const SegStateMap* seg_states, Batch& batch,
               ma_context* context) {
    const Node& node = *out.node;
    if (!out.length || node.schema->layout.kind == LayoutKind::Null) return; // null rows have no buffers
    const auto params = gather_params(segment, node);
    const Binding indices = index_binding(segment, node, context), table = bind_new(node.table.entries, context);
    const uint64_t row_groups = groups(out.length, MA_GPU_THREADS);
    const auto& layout = node.schema->layout;
    const uint64_t width = layout.byte_width;
    const bool typed_fixed = layout.kind == LayoutKind::Fixed &&
                             (width == 1 || width == 2 || width == 4 || width == 8 || width == 16);
    const bool has_out_validity = !out.buffers.empty() && out.buffers[0];
    if (typed_fixed && out.buffers[1]) {
        if (has_out_validity) {
            batch.dispatch(kernel("ma_gather_valid_w", width).c_str(), params,
                           {indices, table, bind_new(out.buffers[1], context), bind_new(out.buffers[0], context)},
                           row_groups);
        } else {
            batch.dispatch(kernel("ma_gather_w", width).c_str(), params,
                           {indices, table, bind_new(out.buffers[1], context)}, row_groups);
        }
        return;
    }
    if (has_out_validity) {
        auto validity = params;
        validity.values = 0;
        batch.dispatch("ma_gather_bits", validity, {indices, table, bind_new(out.buffers[0], context)}, row_groups);
    }
    if (layout.kind == LayoutKind::Boolean) {
        auto values = params;
        values.values = 1;
        batch.dispatch("ma_gather_bits", values, {indices, table, bind_new(out.buffers[1], context)}, row_groups);
    } else if (layout.kind == LayoutKind::Fixed && out.buffers[1]) { // non-power-of-two width
        batch.dispatch("ma_gather_bytes", params, {indices, table, bind_new(out.buffers[1], context)}, row_groups);
    } else if (layout.kind == LayoutKind::Binary) {
        const auto& st = seg_states->at(&out);
        const uint32_t off_w = layout.offset_width;
        const Binding out_off = bind_new(out.buffers[1], context);
        // Direct scan apply into out.buffers[1]: eliminates scanned_offsets + write_offsets!
        if (st.is_u32) {
            encode_scan_u32_apply(batch, context, st.scan_u32, bind_new(st.lengths, context), out_off);
        } else {
            batch.dispatch("ma_scan_u64_apply", st.scan.params,
                           {bind_new(st.lengths, context), bind_new(st.scan.sums, context), out_off},
                           st.scan.params.tiles);
        }
        if (st.total > 0 && out.buffers.size() > 2 && out.buffers[2]) {
            const MASegmentGatherParams cp{out.length, segment.offset, node.table.count, segment.indices ? 0u : 1u};
            const uint64_t avg_len = st.total / out.length;
            const char* copy_kernel = nullptr;
            uint64_t copy_grid = 0;
            if (avg_len <= 16) {
                copy_kernel = off_w == 4 ? "ma_binary_copy_l1_o4" : "ma_binary_copy_l1_o8";
                copy_grid = groups(out.length, MA_GPU_THREADS);
            } else if (avg_len <= 128) {
                copy_kernel = off_w == 4 ? "ma_binary_copy_l4_o4" : "ma_binary_copy_l4_o8";
                copy_grid = groups(out.length, MA_GPU_THREADS / 4u);
            } else {
                copy_kernel = off_w == 4 ? "ma_binary_copy_o4" : "ma_binary_copy_o8";
                copy_grid = groups(out.length, MA_GPU_SIMD_GROUPS);
            }
            // Concurrent materialize() batches must order scan apply -> out_off read.
            batch.barrier();
            batch.dispatch(copy_kernel, cp, {indices, table, out_off, bind_new(out.buffers[2], context)}, copy_grid);
        }
    } else if (layout.kind == LayoutKind::List) {
        const auto& st = seg_states->at(&out);
        const uint32_t off_w = layout.offset_width;
        if (off_w == 4) {
            const MARadixParams cp{out.length + 1, 0, 0, 0, 0, 0, 0, 0, 0};
            batch.dispatch("ma_copy_w4", cp,
                           {bind_new(st.scanned_offsets, context), bind_new(out.buffers[1], context)},
                           groups(out.length + 1, MA_GPU_THREADS));
        } else {
            const MASegmentGatherParams wp{out.length + 1, 0, 0, 0};
            batch.dispatch("ma_write_offsets_o8", wp,
                           {bind_new(st.scanned_offsets, context), bind_new(out.buffers[1], context)},
                           groups(out.length + 1, MA_GPU_THREADS));
        }
        fill_tree(out.children[0], st.child_segment, seg_states, batch, context);
        return;
    }
    for (const auto& child : out.children) fill_tree(child, segment, seg_states, batch, context);
}
} // namespace

// Sizes and accounting exactly as the CPU planner computes them.
void plan(Out& out, const Segment& segment, ma_context* context) {
    plan_tree(out, segment, nullptr, context);
}

// Gathers write every logical byte, so outputs are unfilled (except the 0
// initial offset of a length-0 binary or list array, zeroed on device).
void allocate_outputs(Out& out, Reservation& reservation, ma_context* context) {
    const auto kind = out.node->schema->layout.kind;
    out.buffers.resize(out.bytes.size());
    for (size_t slot = 0; slot < out.bytes.size(); ++slot) {
        if (!out.bytes[slot]) continue;
        const bool zero_empty_offset =
            out.length == 0 && slot == 1 && (kind == LayoutKind::Binary || kind == LayoutKind::List);
        out.buffers[slot] = allocate_reserved(
            context, reservation, out.bytes[slot],
            zero_empty_offset ? Fill::device_zero : Fill::device_unfilled);
    }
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
                                                  slot == 0 ? Fill::device_zero : Fill::device_unfilled);
}
void collect_out_buffers(const Out& out, std::vector<const ma_buffer*>& target) {
    for (const auto& buffer : out.buffers)
        if (buffer) target.push_back(buffer.get());
    for (const auto& child : out.children) collect_out_buffers(child, target);
}
} // namespace

void fill(const Out& out, const Segment& segment, Batch& batch, ma_context* context) {
    fill_tree(out, segment, nullptr, batch, context);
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
    SegStateMap seg_states;
    std::vector<std::pair<Out*, const Segment*>> frontier;
    for (size_t column = 0; column < outs.size(); ++column)
        for (size_t segment = 0; segment < outs[column].size(); ++segment)
            if (has_segments(*outs[column][segment].node->schema))
                frontier.emplace_back(&outs[column][segment], &segments[column][segment]);
    if (!frontier.empty()) prepare_segment_trees(context, std::move(frontier), resources, seg_states);

    std::vector<const ma_buffer*> async_outputs;
    for (size_t column = 0; column < outs.size(); ++column)
        for (size_t segment = 0; segment < outs[column].size(); ++segment) {
            plan_tree(outs[column][segment], segments[column][segment], &seg_states, context);
            reserve_and_allocate(outs[column][segment], context);
            collect_out_buffers(outs[column][segment], async_outputs);
        }
    {
        Batch batch(context, true); // independent column/chunk outputs overlap concurrently
        batch.use(resources);
        std::vector<BufferPtr> desc_temps;
        // Fuse >= 2 typed fixed-width columns sharing the same segment into one
        // ma_gather_columns_valid dispatch (reads each index once + inline ballot validity).
        std::vector<std::vector<uint8_t>> handled(outs.size());
        for (size_t c = 0; c < outs.size(); ++c) handled[c].assign(outs[c].size(), 0);
        auto is_multi_fixed = [](const Out& out) {
            if (!out.length || out.buffers.size() < 2 || !out.buffers[1]) return false;
            const auto& l = out.node->schema->layout;
            if (l.kind != LayoutKind::Fixed) return false;
            return l.byte_width == 1 || l.byte_width == 2 || l.byte_width == 4 || l.byte_width == 8 ||
                   l.byte_width == 16;
        };
        if (outs.size() >= 2) {
            const size_t seg_count = outs[0].size();
            const bool uniform_segs = std::all_of(outs.begin(), outs.end(),
                                                  [&](const auto& v) { return v.size() == seg_count; });
            if (uniform_segs) {
                for (size_t s = 0; s < seg_count; ++s) {
                    const Segment& ref_seg = segments[0][s];
                    if (!ref_seg.rows) continue;
                    std::vector<size_t> cols;
                    for (size_t c = 0; c < outs.size(); ++c) {
                        const Segment& seg = segments[c][s];
                        if (seg.indices == ref_seg.indices && seg.offset == ref_seg.offset &&
                            seg.rows == ref_seg.rows && is_multi_fixed(outs[c][s])) {
                            cols.push_back(c);
                        }
                    }
                    if (cols.size() < 2) continue;
                    try {
                        uint64_t chunk_entries = 0;
                        for (size_t c : cols)
                            chunk_entries = add(chunk_entries, std::max<uint32_t>(outs[c][s].node->table.count, 1),
                                                "gather scratch size overflow");
                        const uint64_t desc_bytes =
                            multiply(cols.size(), sizeof(MAGatherColumn), "gather scratch size overflow");
                        const uint64_t chunk_bytes =
                            multiply(chunk_entries, sizeof(MAChunk), "gather scratch size overflow");
                        auto desc_buf = allocate_scratch(
                            context, add(desc_bytes, chunk_bytes, "gather scratch size overflow"), Fill::unfilled);
                        auto* base_ptr = mutable_data(desc_buf.get());
                        const uint64_t base_addr = address(desc_buf.get(), context);
                        uint64_t cur_off = desc_bytes;
                        std::vector<MTL::Buffer*> written;
                        written.reserve(cols.size() * 2);
                        for (size_t i = 0; i < cols.size(); ++i) {
                            const Out& o = outs[cols[i]][s];
                            const uint32_t cnt = o.node->table.count;
                            const uint64_t copy_bytes = std::max<uint32_t>(cnt, 1) * sizeof(MAChunk);
                            std::memcpy(base_ptr + cur_off, read(o.node->table.entries.get(), context).data,
                                        copy_bytes);
                            const auto* val_buf = o.buffers[1].get();
                            const auto* vld_buf = o.buffers[0] ? o.buffers[0].get() : nullptr;
                            const MAGatherColumn d{base_addr + cur_off, address(val_buf, context),
                                                   vld_buf ? address(vld_buf, context) : 0ull, cnt,
                                                   static_cast<uint32_t>(o.node->schema->layout.byte_width)};
                            std::memcpy(base_ptr + i * sizeof(d), &d, sizeof(d));
                            written.push_back(resource(val_buf, context));
                            if (vld_buf) written.push_back(resource(vld_buf, context));
                            cur_off += copy_bytes;
                        }
                        batch.use({resource(desc_buf.get(), context)}, MTL::ResourceUsageRead);
                        batch.use(written, MTL::ResourceUsageWrite);
                        const MAGatherMultiParams mp{ref_seg.rows, ref_seg.offset, static_cast<uint32_t>(cols.size()),
                                                     ref_seg.indices ? 0u : 1u};
                        const Binding idx_bind = ref_seg.indices ? bind_new(ref_seg.indices, context)
                                                                 : bind_new(desc_buf, context);
                        batch.dispatch("ma_gather_columns_valid", mp, {idx_bind, bind_new(desc_buf, context)},
                                       groups(ref_seg.rows, MA_GPU_THREADS));
                        desc_temps.push_back(std::move(desc_buf));
                        for (size_t c : cols) handled[c][s] = 1;
                    } catch (const Error& error) {
                        if (error.status != MA_EOOM) throw;
                    }
                }
            }
        }
        for (size_t column = 0; column < outs.size(); ++column)
            for (size_t segment = 0; segment < outs[column].size(); ++segment)
                if (!handled[column][segment])
                    fill_tree(outs[column][segment], segments[column][segment], &seg_states, batch, context);
        batch.commit_async(async_outputs);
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

bool can_scatter_valid_chunks(const ChunkedView& column, const ChunkedView* predicate) {
    const auto& layout = column.schema->layout;
    if (layout.kind != LayoutKind::Fixed || column.schema->dictionary) return false;
    const auto width = layout.byte_width;
    if (width != 1 && width != 2 && width != 4 && width != 8 && width != 16) return false;
    // A scalar predicate always drops its null rows. Other columns need an
    // independent proof before omitting the validity bitmap and null checks.
    return (predicate && column.chunks == predicate->chunks) ||
           std::all_of(column.chunks->begin(), column.chunks->end(), [](const auto& a) { return !a->null_count; });
}

Filtered scatter_valid_chunks(ma_context* context, const std::vector<ChunkedView>& columns,
                              const std::vector<Node>& nodes, const std::vector<MTL::Buffer*>& resources,
                              const BufferPtr& words, const BufferPtr& positions, uint64_t rows, uint64_t selected) {
    Filtered result;
    result.rows = selected;
    result.columns.resize(columns.size());
    std::vector<const ma_buffer*> async_outputs;
    Batch batch(context, true); // disjoint chunk output buffers overlap concurrently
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
            collect_out_buffers(out, async_outputs);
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
    batch.commit_async(async_outputs);
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

Filtered filter_impl(ma_context* context, const std::vector<ChunkedView>& columns, uint64_t rows,
                     const ChunkedView* selection, uint32_t mode, const IntegerPredicate* predicate,
                     const ExprFilterPlan* expr, bool nullable_root) {
    require_gpu(context, rows);
    require_selectable(columns);
    const bool emit = mode == MA_NULL_SELECTION_EMIT_NULL;
    std::vector<MTL::Buffer*> resources;
    Table chosen;
    BufferPtr mask_valid_buf;
    if (expr) {
        chosen.entries = allocate_scratch(context, sizeof(MAChunk), Fill::zero);
        if (rows && emit && expr->can_be_null && nullable_root) {
            mask_valid_buf = scratch(context, cpu::bitmap_bytes(rows), Fill::unfilled);
            resources.push_back(resource(mask_valid_buf.get(), context));
            MAChunk entry{};
            entry.first = 0;
            entry.rows = rows;
            entry.validity = address(mask_valid_buf.get(), context);
            std::memcpy(mutable_data(chosen.entries.get()), &entry, sizeof(entry));
            chosen.count = 1;
            chosen.validity = true;
        }
    } else {
        chosen = make_table(context, arrays_of(*selection->chunks), selection->offsets->data(),
                            predicate ? alignment(*selection->schema) : 1, resources);
    }
    std::vector<Node> nodes;
    nodes.reserve(columns.size());
    for (const auto& column : columns) nodes.push_back(column_node(context, column, resources));
    const MAFilterParams params{rows, chosen.count, emit ? 1u : 0u};

    // Scan popcounts of 32-bit mask words (even across multi-chunk masks and
    // multi-chunk output columns) rather than expanding to 64-bit per-row flags (Q9).
    const bool single_outputs = !columns.empty() &&
        std::all_of(columns.begin(), columns.end(), [](const auto& col) { return col.chunks->size() == 1; });
    const bool packed = rows != 0;
    const uint64_t scan_count = packed ? groups(rows, 32) : rows;
    const uint64_t flag_bytes = multiply(std::max<uint64_t>(scan_count, 1), sizeof(uint64_t), "filter scratch size overflow");
    auto flags = scratch(context, flag_bytes, Fill::unfilled);
    BufferPtr selected_words;
    if (packed) selected_words = scratch(context, multiply(scan_count, sizeof(uint32_t), "filter scratch size overflow"),
                                         Fill::unfilled);
    // The scan writes every entry plus the total, including in the packed case.
    // With no rows it dispatches nothing, so the host writes the zero total.
    auto positions = scratch(context, add(flag_bytes, sizeof(uint64_t), "filter scratch size overflow"),
                             Fill::unfilled);
    if (rows == 0) {
        const uint64_t zero = 0;
        std::memcpy(mutable_data(positions.get()), &zero, sizeof(zero));
    }
    const MAScanParams scan{scan_count, 0, groups(scan_count, MA_SCAN_TILE), 1, 0};
    auto sums = scratch(context, multiply(scan.tiles + 1, sizeof(uint64_t), "filter scratch size overflow"),
                        Fill::unfilled);
    auto scan_flags = scratch(context, sizeof(uint32_t), Fill::zero);
    // Two-batch route for any number of single-output fixed-width columns
    // without dictionaries (plus Boolean/Null columns on expression filters).
    // Other layouts retain the three-batch path.
    bool fused = packed && single_outputs &&
        std::all_of(columns.begin(), columns.end(), [&](const auto& col) {
            if (col.schema->dictionary) return false;
            const auto kind = col.schema->layout.kind;
            if (kind == LayoutKind::Fixed) return true;
            return expr != nullptr && (kind == LayoutKind::Boolean || kind == LayoutKind::Null);
        });
    const bool mask_emits_nulls = !predicate && emit && chosen.validity;
    std::vector<size_t> nullable_cols;
    if (fused) {
        for (size_t c = 0; c < columns.size(); ++c) {
            if (columns[c].schema->layout.kind == LayoutKind::Null) continue;
            const bool col_has_nulls = nodes[c].table.validity &&
                std::any_of(nodes[c].arrays.begin(), nodes[c].arrays.end(),
                            [](const ArrayData* a) { return a && a->length && a->null_count != 0; });
            if (mask_emits_nulls || col_has_nulls) nullable_cols.push_back(c);
        }
    }
    const size_t M = nullable_cols.size();
    const bool inline_nulls = M >= 1 && M <= 4 && chosen.count <= 1 &&
        std::all_of(nullable_cols.begin(), nullable_cols.end(),
                    [&](size_t c) { return nodes[c].table.count <= 1; });
    const bool expr_inline_nulls = expr != nullptr && inline_nulls;
    const uint64_t null_tiles = groups(scan_count, MA_GPU_THREADS);
    BufferPtr fused_columns, fused_null_counts;
    std::vector<MTL::Buffer*> null_tile_resources;
    if (fused && M > 0) {
        try {
            const uint64_t desc_bytes = inline_nulls
                                            ? multiply(M, sizeof(MAChunk), "filter scratch size overflow")
                                            : multiply(M, sizeof(MAFilterNullColumn), "filter scratch size overflow");
            fused_columns = allocate_scratch(context, desc_bytes, Fill::unfilled);
            if (expr_inline_nulls) {
                fused_null_counts = scratch(context, multiply(M, sizeof(uint32_t), "filter scratch size overflow"),
                                            Fill::device_zero);
            } else {
                fused_null_counts = scratch(context, multiply(multiply(null_tiles, M, "filter scratch size overflow"),
                                                              sizeof(uint32_t), "filter scratch size overflow"),
                                            Fill::unfilled);
            }
            auto* entries = mutable_data(fused_columns.get());
            if (inline_nulls) {
                for (size_t m = 0; m < M; ++m) {
                    const size_t col = nullable_cols[m];
                    std::memcpy(entries + m * sizeof(MAChunk), read(nodes[col].table.entries.get(), context).data,
                                sizeof(MAChunk));
                }
            } else {
                null_tile_resources.reserve(M);
                for (size_t m = 0; m < M; ++m) {
                    const size_t col = nullable_cols[m];
                    const MAFilterNullColumn desc{address(nodes[col].table.entries.get(), context),
                                                  nodes[col].table.count, 0};
                    std::memcpy(entries + m * sizeof(desc), &desc, sizeof(desc));
                    null_tile_resources.push_back(resource(nodes[col].table.entries.get(), context));
                }
            }
        } catch (const Error& error) {
            if (error.status != MA_EOOM) throw;
            // The extra count scratch is optional: try the established route
            // rather than rejecting an input it may admit under a tight budget.
            fused_columns.reset();
            fused_null_counts.reset();
            null_tile_resources.clear();
            fused = false;
        }
    }
    PreparedExprFilter expr_prep;
    {
        Batch batch(context);
        batch.use(resources);
        if (!null_tile_resources.empty()) batch.use(null_tile_resources, MTL::ResourceUsageRead);
        const Binding table = bind_new(chosen.entries, context), flag_values = bind_new(flags, context);
        if (expr) {
            if (rows)
                expr_prep = encode_expr_filter_words(
                    context, rows, mode, nullable_root, *expr, selected_words, flags, mask_valid_buf, batch,
                    (fused && expr_inline_nulls) ? &fused_columns : nullptr,
                    (fused && expr_inline_nulls) ? &fused_null_counts : nullptr,
                    (fused && expr_inline_nulls) ? static_cast<uint32_t>(M) : 0u);
        } else if (predicate && rows) {
            const uint32_t inline_m = (fused && inline_nulls) ? static_cast<uint32_t>(M) : 0u;
            const MAPredicateParams step{rows, predicate->scalar, chosen.count, inline_m, predicate->op, 0};
            const std::string name = "ma_predicate_words_" + selection->schema->format;
            // The same shader with columns=0 only writes words and counts.
            batch.dispatch(name.c_str(), step,
                           {table, bind_new(selected_words, context), flag_values,
                            inline_m ? bind_new(fused_columns, context) : table,
                            inline_m ? bind_new(fused_null_counts, context) : flag_values},
                           null_tiles);
        } else if (fused && inline_nulls) {
            const MAFilterFusedParams fused_params{rows, static_cast<uint32_t>(M), emit ? 1u : 0u};
            batch.dispatch("ma_filter_word_counts_nulls", fused_params,
                           {table, bind_new(selected_words, context), flag_values, bind_new(fused_columns, context),
                            bind_new(fused_null_counts, context)}, groups(scan_count, MA_GPU_THREADS));
        } else if (packed)
            batch.dispatch("ma_filter_word_counts", params, {table, bind_new(selected_words, context), flag_values},
                           groups(scan_count, MA_GPU_THREADS));
        else
            batch.dispatch("ma_filter_flags", params, {table, flag_values}, groups(rows, MA_GPU_THREADS));
        if (fused && M > 0 && !inline_nulls && rows) {
            const MAFilterNullParams null_params{rows, static_cast<uint32_t>(null_tiles), static_cast<uint32_t>(M),
                                                 chosen.count, mask_emits_nulls ? 1u : 0u};
            batch.dispatch("ma_filter_null_tiles", null_params,
                           {table, bind_new(selected_words, context), bind_new(fused_columns, context),
                            bind_new(fused_null_counts, context)},
                           multiply(null_tiles, groups(M, 4), "filter grid size overflow"));
        }
        batch.dispatch("ma_scan_u64_reduce", scan, {flag_values, bind_new(sums, context), bind_new(scan_flags, context)},
                       scan.tiles);
        if (rows) batch.dispatch("ma_scan_u64_partials", scan, {bind_new(sums, context), bind_new(scan_flags, context)}, 1);
        batch.dispatch("ma_scan_u64_apply", scan, {flag_values, bind_new(sums, context), bind_new(positions, context)},
                       scan.tiles);
        batch.commit_and_wait();
    }
    if (expr && rows) check_expr_filter_status(context, expr_prep);
    const uint64_t selected = position_at(positions, context, scan_count);
    if (expr && columns.empty()) {
        record_gpu(context, 1, 0, 0, 0);
        return {{}, selected};
    }
    if ((predicate || expr != nullptr) && packed && !single_outputs && !emit && !columns.empty() &&
        std::all_of(columns.begin(), columns.end(),
                    [&](const auto& col) { return can_scatter_valid_chunks(col, predicate ? selection : nullptr); }))
        return scatter_valid_chunks(context, columns, nodes, resources, selected_words, positions, rows, selected);
    // Direct scatter writes fixed-width outputs straight from the selected
    // input rows, so it needs no per-selected-row global-position buffer.
    const bool scatter = fused && std::all_of(columns.begin(), columns.end(), [](const auto& col) {
        if (col.schema->layout.kind != LayoutKind::Fixed) return false;
        const auto width = col.schema->layout.byte_width;
        return width == 1 || width == 2 || width == 4 || width == 8 || width == 16;
    });
    BufferPtr global;
    if (!scatter)
        global = scratch(context, multiply(std::max<uint64_t>(selected, 1), sizeof(int64_t), "filter scratch size overflow"),
                         Fill::unfilled);
    // One output array per values chunk, from that chunk's selected rows.
    std::vector<std::vector<Segment>> segments(columns.size());
    std::vector<std::vector<Out>> outs(columns.size());
    if (fused) {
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
            out.nulls = columns[column].schema->layout.kind == LayoutKind::Null ? selected : 0;
        }
        if (M > 0) {
            const auto* null_counts = read(fused_null_counts.get(), context).data;
            if (expr_inline_nulls) {
                for (size_t m = 0; m < M; ++m) {
                    uint32_t value;
                    std::memcpy(&value, null_counts + m * sizeof(value), sizeof(value));
                    outs[nullable_cols[m]][0].nulls += value;
                }
            } else {
                for (uint64_t tile = 0; tile < null_tiles; ++tile) {
                    for (size_t m = 0; m < M; ++m) {
                        uint32_t value;
                        std::memcpy(&value, null_counts + (tile * M + m) * sizeof(value), sizeof(value));
                        outs[nullable_cols[m]][0].nulls += value;
                    }
                }
            }
            for (size_t m = 0; m < M; ++m) {
                if (outs[nullable_cols[m]][0].nulls > selected)
                    throw Error(MA_EBACKEND, "filter null count exceeds selected rows");
            }
        }
        fused_null_counts.reset();
        fused_columns.reset();
        // Exact selected and null counts are now known; reserve every output in
        // the same column order as the existing host planner.
        std::vector<const ma_buffer*> async_outputs;
        for (size_t column = 0; column < columns.size(); ++column) {
            plan(outs[column][0], segments[column][0], context);
            if (scatter) reserve_filter_scatter(outs[column][0], context);
            else reserve_and_allocate(outs[column][0], context);
            collect_out_buffers(outs[column][0], async_outputs);
        }
        // Two or more output columns share each row's rank calculation via
        // descriptors (Q9). Optional: on a tight budget use per-column scatters.
        BufferPtr scatter_columns;
        std::vector<MTL::Buffer*> written_outputs;
        if (scatter && columns.size() >= 2 && selected) {
            try {
                uint64_t chunk_entries = 0;
                for (size_t c = 0; c < columns.size(); ++c)
                    chunk_entries = add(chunk_entries, std::max<uint32_t>(nodes[c].table.count, 1),
                                        "filter scratch size overflow");
                const uint64_t desc_bytes =
                    multiply(columns.size(), sizeof(MAFilterScatterColumn), "filter scratch size overflow");
                const uint64_t chunk_bytes =
                    multiply(chunk_entries, sizeof(MAChunk), "filter scratch size overflow");
                scatter_columns = allocate_scratch(
                    context, add(desc_bytes, chunk_bytes, "filter scratch size overflow"), Fill::unfilled);
                auto* base_ptr = mutable_data(scatter_columns.get());
                const uint64_t base_addr = address(scatter_columns.get(), context);
                uint64_t cur_chunk_off = desc_bytes;
                written_outputs.reserve(columns.size());
                for (size_t c = 0; c < columns.size(); ++c) {
                    const uint32_t cnt = nodes[c].table.count;
                    const uint64_t copy_bytes = std::max<uint32_t>(cnt, 1) * sizeof(MAChunk);
                    std::memcpy(base_ptr + cur_chunk_off, read(nodes[c].table.entries.get(), context).data, copy_bytes);
                    const auto* out_buf = outs[c][0].buffers[1].get();
                    const MAFilterScatterColumn desc{base_addr + cur_chunk_off, address(out_buf, context), 0, cnt,
                                                     static_cast<uint32_t>(nodes[c].schema->layout.byte_width)};
                    std::memcpy(base_ptr + c * sizeof(desc), &desc, sizeof(desc));
                    written_outputs.push_back(resource(out_buf, context));
                    cur_chunk_off += copy_bytes;
                }
            } catch (const Error& error) {
                if (error.status != MA_EOOM) throw;
                scatter_columns.reset();
                written_outputs.clear();
            }
        }
        {
            Batch batch(context, true);
            batch.use(resources);
            if (scatter) {
                if (scatter_columns) {
                    batch.use({resource(scatter_columns.get(), context)}, MTL::ResourceUsageRead);
                    batch.use(written_outputs, MTL::ResourceUsageWrite);
                }
                for (size_t column = 0; column < columns.size(); ++column) {
                    auto& out = outs[column][0];
                    if (!out.length) continue;
                    const auto table = bind_new(nodes[column].table.entries, context);
                    const MAFilterScatterParams col_params{rows, chosen.count, nodes[column].table.count,
                                                           emit ? 1u : 0u, 0u};
                    if (out.buffers[0])
                        batch.dispatch("ma_filter_validity_fragments", col_params,
                                       {bind_new(chosen.entries, context), table, bind_new(selected_words, context),
                                        bind_new(positions, context), bind_new(out.buffers[0], context)},
                                       groups(scan_count, MA_GPU_THREADS));
                    if (!scatter_columns)
                        batch.dispatch(kernel("ma_filter_scatter_w", nodes[column].schema->layout.byte_width).c_str(),
                                       col_params,
                                       {bind_new(chosen.entries, context), table, bind_new(selected_words, context),
                                        bind_new(positions, context), bind_new(out.buffers[1], context)},
                                       groups(rows, MA_GPU_THREADS));
                }
                if (scatter_columns) {
                    const MAFilterScatterParams scatter_params{
                        rows, chosen.count, 0u, emit ? 1u : 0u, static_cast<uint32_t>(columns.size())};
                    batch.dispatch("ma_filter_scatter_columns", scatter_params,
                                   {bind_new(chosen.entries, context), bind_new(scatter_columns, context),
                                    bind_new(selected_words, context), bind_new(positions, context)},
                                   groups(rows, MA_GPU_THREADS));
                }
            } else {
                batch.dispatch("ma_filter_word_compact", params,
                               {bind_new(chosen.entries, context), bind_new(selected_words, context),
                                bind_new(positions, context), bind_new(global, context)}, groups(rows, MA_GPU_THREADS));
                batch.barrier();
                for (size_t column = 0; column < columns.size(); ++column)
                    fill(outs[column][0], segments[column][0], batch, context);
            }
            batch.commit_async(async_outputs);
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
        Batch batch(context, true);
        batch.use(resources);
        if (packed)
            batch.dispatch("ma_filter_word_compact", params,
                           {bind_new(chosen.entries, context), bind_new(selected_words, context),
                            bind_new(positions, context), bind_new(global, context)}, groups(rows, MA_GPU_THREADS));
        else
            batch.dispatch("ma_filter_compact", params,
                           {bind_new(chosen.entries, context), bind_new(positions, context), bind_new(global, context)},
                           groups(rows, MA_GPU_THREADS));
        batch.barrier();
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
struct MultiNullJob {
    std::vector<Out*> targets;
    BufferPtr descs;
    BufferPtr counts;
    uint64_t tiles = 0;
};

void dispatch_segment_nulls(std::vector<std::vector<Out>>& outs, const std::vector<Node>& nodes,
                            const std::vector<std::vector<Segment>>& segments, size_t chunk, Batch& batch,
                            ma_context* context, std::vector<MultiNullJob>& multi_jobs) {
    if (outs.empty()) return;
    const Segment& ref_seg = segments[0][chunk];
    std::vector<size_t> nullable;
    for (size_t c = 0; c < outs.size(); ++c) {
        Out& out = outs[c][chunk];
        const Node& node = nodes[c];
        out.node = &node;
        out.length = ref_seg.rows;
        const auto kind = node.schema->layout.kind;
        if (kind == LayoutKind::Null) {
            out.nulls = ref_seg.rows;
            continue;
        }
        const bool source_nulls = node.table.validity &&
            std::any_of(node.arrays.begin(), node.arrays.end(),
                        [](const ArrayData* a) { return a && a->length && a->null_count != 0; });
        if (ref_seg.rows && (ref_seg.nulls || source_nulls)) nullable.push_back(c);
        if (kind == LayoutKind::Struct) {
            out.children.resize(node.children.size());
            for (size_t child = 0; child < node.children.size(); ++child)
                count(out.children[child], node.children[child], segments[c][chunk], batch, context);
        } else if (kind == LayoutKind::List) {
            out.children.resize(1);
            out.children[0].node = &node.children[0];
        }
    }
    if (nullable.size() >= 2) {
        try {
            MultiNullJob job;
            job.tiles = groups(ref_seg.rows, MA_GPU_THREADS);
            const size_t M = nullable.size();
            job.descs = allocate_scratch(context, multiply(M, sizeof(MAFilterNullColumn), "null scratch overflow"),
                                         Fill::unfilled);
            job.counts = scratch(context, multiply(multiply(job.tiles, M, "null scratch overflow"), sizeof(uint32_t),
                                                   "null scratch overflow"),
                                 Fill::unfilled);
            auto* ptr = mutable_data(job.descs.get());
            std::vector<MTL::Buffer*> tbl_res;
            tbl_res.reserve(M);
            job.targets.reserve(M);
            for (size_t m = 0; m < M; ++m) {
                const size_t c = nullable[m];
                const MAFilterNullColumn d{address(nodes[c].table.entries.get(), context), nodes[c].table.count, 0};
                std::memcpy(ptr + m * sizeof(d), &d, sizeof(d));
                tbl_res.push_back(resource(nodes[c].table.entries.get(), context));
                job.targets.push_back(&outs[c][chunk]);
            }
            batch.use(tbl_res, MTL::ResourceUsageRead);
            const MAGatherNullParams np{ref_seg.rows, ref_seg.offset, static_cast<uint32_t>(job.tiles),
                                        static_cast<uint32_t>(M), ref_seg.indices ? 0u : 1u, 0u};
            const Binding idx_bind = ref_seg.indices ? bind_new(ref_seg.indices, context)
                                                     : bind_new(job.descs, context);
            batch.dispatch("ma_count_nulls_multi", np, {idx_bind, bind_new(job.descs, context), bind_new(job.counts, context)},
                           multiply(job.tiles, groups(M, 4), "null count grid overflow"));
            multi_jobs.push_back(std::move(job));
            return;
        } catch (const Error& error) {
            if (error.status != MA_EOOM) throw;
        }
    }
    for (size_t c : nullable) {
        Out& out = outs[c][chunk];
        const Node& node = nodes[c];
        const uint64_t tiles = groups(ref_seg.rows, MA_GPU_THREADS);
        out.counts = scratch(context, multiply(tiles, sizeof(uint32_t), "selection scratch size overflow"),
                             Fill::unfilled);
        batch.dispatch("ma_count_nulls", gather_params(segments[c][chunk], node),
                       {index_binding(segments[c][chunk], node, context), bind_new(node.table.entries, context),
                        bind_new(out.counts, context)},
                       tiles);
    }
}

void finish_multi_null_jobs(std::vector<MultiNullJob>& jobs, ma_context* context) {
    for (auto& job : jobs) {
        const size_t M = job.targets.size();
        const uint8_t* data = read(job.counts.get(), context).data;
        for (uint64_t tile = 0; tile < job.tiles; ++tile) {
            for (size_t m = 0; m < M; ++m) {
                uint32_t v = 0;
                std::memcpy(&v, data + (tile * M + m) * sizeof(v), sizeof(v));
                job.targets[m]->nulls += v;
            }
        }
        job.counts.reset();
        job.descs.reset();
    }
    jobs.clear();
}
} // namespace

bool internal_assertions_enabled() noexcept {
    const char* value = std::getenv("MA_ASSERT_INTERNAL");
    return value && value[0] == '1' && value[1] == '\0';
}

std::vector<ArrayPtr> gather_unchecked(ma_context* context, const std::vector<ChunkedView>& columns,
                                       uint64_t source_rows, const ma_buffer* indices, uint64_t index_offset,
                                       uint64_t out_rows, bool indices_may_be_null) {
    require_gpu(context, std::max(out_rows, source_rows));
    require_selectable(columns);
    std::vector<MTL::Buffer*> resources;
    std::vector<Node> nodes;
    nodes.reserve(columns.size());
    for (const auto& column : columns) nodes.push_back(column_node(context, column, resources));

    std::vector<std::vector<Segment>> segments(columns.size(), std::vector<Segment>(1));
    std::vector<std::vector<Out>> outs(columns.size());
    for (size_t c = 0; c < columns.size(); ++c) {
        outs[c].resize(1);
        auto& seg = segments[c][0];
        seg.indices = indices;
        seg.offset = index_offset;
        seg.rows = out_rows;
        seg.nulls = indices_may_be_null;
        if (!columns[c].chunks->empty()) seg.fallback = 0;
    }

    const bool check_internal = internal_assertions_enabled() && out_rows > 0 && indices != nullptr;
    const bool need_null_batch = check_internal || (out_rows > 0 && std::any_of(nodes.begin(), nodes.end(), [&](const Node& n) {
        if (n.schema->layout.kind == LayoutKind::Null) return false;
        if (indices_may_be_null) return true;
        return n.table.validity && std::any_of(n.arrays.begin(), n.arrays.end(),
                                               [](const ArrayData* a) { return a && a->length && a->null_count != 0; });
    }));
    if (need_null_batch) {
        BufferPtr bad_flag;
        std::vector<MultiNullJob> multi_jobs;
        {
            Batch batch(context);
            batch.use(resources);
            if (check_internal) {
                bad_flag = scratch(context, sizeof(uint32_t), Fill::zero);
                const MAColumnTakeParams cp{out_rows, source_rows, 0, 0, indices_may_be_null ? 1u : 0u, 0};
                const auto view = device_view(indices, context);
                const Binding idx_bind{static_cast<MTL::Buffer*>(view.resource),
                                       view.offset + index_offset * sizeof(int64_t), indices};
                batch.dispatch("ma_check_internal_indices", cp, {idx_bind, bind_new(bad_flag, context)},
                               groups(out_rows, MA_GPU_THREADS));
            }
            dispatch_segment_nulls(outs, nodes, segments, 0, batch, context, multi_jobs);
            batch.commit_and_wait();
        }
        if (bad_flag && (word(bad_flag, context) & MA_GPU_ERROR_RANGE))
            throw Error(MA_EBACKEND, "internal gather_unchecked index out of range");
        finish_multi_null_jobs(multi_jobs, context);
    } else {
        for (size_t c = 0; c < columns.size(); ++c) {
            outs[c][0].node = &nodes[c];
            outs[c][0].length = out_rows;
            outs[c][0].nulls = nodes[c].schema->layout.kind == LayoutKind::Null ? out_rows : 0;
        }
    }
    auto mat = materialize(context, outs, segments, resources);
    std::vector<ArrayPtr> result;
    result.reserve(mat.size());
    for (auto& col : mat) result.push_back(std::move(col[0]));
    return result;
}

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
    auto global = scratch(context, multiply(std::max<uint64_t>(index_rows, 1), sizeof(int64_t), "take scratch size overflow"),
                          Fill::unfilled);
    auto first = scratch(context, MA_FIRST_COUNT * sizeof(uint32_t), Fill::unfilled);
    struct Tracking {
        BufferPtr first_valid, referenced;
        uint32_t chunks = 0;
    };
    std::vector<std::optional<Tracking>> tracking(columns.size());
    const size_t segment_count = indices.chunks->size();
    std::vector<std::vector<Segment>> segments(columns.size(), std::vector<Segment>(segment_count));
    std::vector<std::vector<Out>> outs(columns.size());
    for (auto& column : outs) column.resize(segment_count);

    const auto throw_if_failed = [&] {
        // A sequential scan stops at the first failing row, whatever the failure.
        const uint32_t null_row = word(first, context, MA_FIRST_NULL), negative = word(first, context, MA_FIRST_NEGATIVE);
        const uint32_t outside = word(first, context, MA_FIRST_OUTSIDE);
        const uint32_t failed = std::min({null_row, negative, outside});
        if (failed != UINT32_MAX) {
            if (failed == null_row) throw Error(MA_EINVAL, "null take index would add a null to a non-nullable root field");
            if (failed == negative) throw Error(MA_EINVAL, "take index is negative");
            throw Error(MA_EINVAL, "take index is outside the logical values range");
        }
    };

    const bool indices_non_null = !index_table.validity &&
        std::all_of(indices.chunks->begin(), indices.chunks->end(), [](const ArrayPtr& a) {
            return a->null_count == 0 && (a->buffers.empty() || !a->buffers[0]);
        });
    bool non_null_fixed_bool = index_rows > 0 && !columns.empty() && indices_non_null;
    for (size_t c = 0; non_null_fixed_bool && c < columns.size(); ++c) {
        const auto& sc = *columns[c].schema;
        const auto kind = sc.layout.kind;
        if (sc.dictionary || (kind != LayoutKind::Fixed && kind != LayoutKind::Boolean) || nodes[c].table.validity) {
            non_null_fixed_bool = false;
            break;
        }
        for (const auto& a : *columns[c].chunks) {
            if (a->null_count != 0 || (!a->buffers.empty() && a->buffers[0])) {
                non_null_fixed_bool = false;
                break;
            }
        }
    }
    if (non_null_fixed_bool) {
        const std::string check_name = std::string("ma_column_take_check_") + indices.schema->format[0];
        const Binding index_entries = bind_new(index_table.entries, context);
        auto clear_outputs = [&] {
            for (auto& col_outs : outs)
                for (auto& o : col_outs) o.buffers.clear();
        };
        for (size_t chunk = 0; chunk < segment_count; ++chunk) {
            const auto& array = *(*indices.chunks)[chunk];
            for (size_t column = 0; column < columns.size(); ++column) {
                auto& segment = segments[column][chunk];
                segment.indices = global.get();
                segment.offset = static_cast<uint64_t>((*indices.offsets)[chunk]);
                segment.rows = static_cast<uint64_t>(array.length);
                segment.nulls = false;
                if (!columns[column].chunks->empty()) segment.fallback = 0;
                Out& out = outs[column][chunk];
                out.node = &nodes[column];
                out.length = segment.rows;
                out.nulls = 0;
            }
        }
        try {
            for (size_t column = 0; column < columns.size(); ++column) {
                for (size_t chunk = 0; chunk < segment_count; ++chunk) {
                    plan(outs[column][chunk], segments[column][chunk], context);
                    reserve_and_allocate(outs[column][chunk], context);
                }
            }
        } catch (const Error& err) {
            if (err.status != MA_EOOM) throw;
            clear_outputs();
            Batch batch(context);
            batch.use(resources);
            batch.fill(first.get(), 0, MA_FIRST_COUNT * sizeof(uint32_t), 0xff);
            batch.dispatch(check_name.c_str(), params,
                           {index_entries, bind_new(global, context), bind_new(first, context)},
                           groups(index_rows, MA_GPU_THREADS));
            batch.commit_and_wait();
            throw_if_failed();
            throw;
        }
        {
            Batch batch(context);
            batch.use(resources);
            batch.fill(first.get(), 0, MA_FIRST_COUNT * sizeof(uint32_t), 0xff);
            batch.dispatch(check_name.c_str(), params,
                           {index_entries, bind_new(global, context), bind_new(first, context)},
                           groups(index_rows, MA_GPU_THREADS));
            std::vector<BufferPtr> desc_temps;
            std::vector<std::vector<uint8_t>> handled(columns.size(), std::vector<uint8_t>(segment_count, 0));
            auto is_multi_fixed = [](const Out& o) {
                if (!o.length || o.buffers.size() < 2 || !o.buffers[1]) return false;
                const auto& l = o.node->schema->layout;
                return l.kind == LayoutKind::Fixed &&
                       (l.byte_width == 1 || l.byte_width == 2 || l.byte_width == 4 || l.byte_width == 8 ||
                        l.byte_width == 16);
            };
            if (columns.size() >= 2) {
                for (size_t s = 0; s < segment_count; ++s) {
                    const Segment& ref_seg = segments[0][s];
                    if (!ref_seg.rows) continue;
                    std::vector<size_t> cols;
                    for (size_t c = 0; c < columns.size(); ++c)
                        if (is_multi_fixed(outs[c][s])) cols.push_back(c);
                    if (cols.size() < 2) continue;
                    try {
                        uint64_t chunk_entries = 0;
                        for (size_t c : cols)
                            chunk_entries = add(chunk_entries, std::max<uint32_t>(outs[c][s].node->table.count, 1),
                                                "gather scratch size overflow");
                        const uint64_t desc_bytes =
                            multiply(cols.size(), sizeof(MAGatherColumn), "gather scratch size overflow");
                        const uint64_t chunk_bytes =
                            multiply(chunk_entries, sizeof(MAChunk), "gather scratch size overflow");
                        auto desc_buf = allocate_scratch(
                            context, add(desc_bytes, chunk_bytes, "gather scratch size overflow"), Fill::unfilled);
                        auto* base_ptr = mutable_data(desc_buf.get());
                        const uint64_t base_addr = address(desc_buf.get(), context);
                        uint64_t cur_off = desc_bytes;
                        std::vector<MTL::Buffer*> written;
                        written.reserve(cols.size());
                        for (size_t i = 0; i < cols.size(); ++i) {
                            const Out& o = outs[cols[i]][s];
                            const uint32_t cnt = o.node->table.count;
                            const uint64_t copy_bytes = std::max<uint32_t>(cnt, 1) * sizeof(MAChunk);
                            std::memcpy(base_ptr + cur_off, read(o.node->table.entries.get(), context).data,
                                        copy_bytes);
                            const auto* val_buf = o.buffers[1].get();
                            const MAGatherColumn d{base_addr + cur_off, address(val_buf, context), 0ull, cnt,
                                                   static_cast<uint32_t>(o.node->schema->layout.byte_width)};
                            std::memcpy(base_ptr + i * sizeof(d), &d, sizeof(d));
                            written.push_back(resource(val_buf, context));
                            cur_off += copy_bytes;
                        }
                        batch.use({resource(desc_buf.get(), context)}, MTL::ResourceUsageRead);
                        batch.use(written, MTL::ResourceUsageWrite);
                        const MAGatherMultiParams mp{ref_seg.rows, ref_seg.offset, static_cast<uint32_t>(cols.size()),
                                                     0u};
                        batch.dispatch("ma_gather_columns_valid", mp,
                                       {bind_new(ref_seg.indices, context), bind_new(desc_buf, context)},
                                       groups(ref_seg.rows, MA_GPU_THREADS));
                        desc_temps.push_back(std::move(desc_buf));
                        for (size_t c : cols) handled[c][s] = 1;
                    } catch (const Error& err) {
                        if (err.status != MA_EOOM) throw;
                    }
                }
            }
            for (size_t column = 0; column < columns.size(); ++column)
                for (size_t chunk = 0; chunk < segment_count; ++chunk)
                    if (!handled[column][chunk]) fill(outs[column][chunk], segments[column][chunk], batch, context);
            batch.commit_and_wait();
        }
        try {
            throw_if_failed();
        } catch (...) {
            clear_outputs();
            throw;
        }
        std::vector<std::vector<ArrayPtr>> result(columns.size());
        for (size_t column = 0; column < columns.size(); ++column) {
            result[column].reserve(segment_count);
            for (size_t chunk = 0; chunk < segment_count; ++chunk)
                result[column].push_back(build(outs[column][chunk], context));
        }
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }

    std::vector<MultiNullJob> multi_jobs;
    {
        Batch batch(context);
        batch.use(resources);
        batch.fill(first.get(), 0, MA_FIRST_COUNT * sizeof(uint32_t), 0xff);
        const Binding index_entries = bind_new(index_table.entries, context);
        batch.dispatch((std::string("ma_column_take_check_") + indices.schema->format[0]).c_str(), params,
                       {index_entries, bind_new(global, context), bind_new(first, context)},
                       groups(index_rows, MA_GPU_THREADS));
        for (size_t column = 0; column < columns.size(); ++column) {
            if (!has_direct_dictionary(*columns[column].schema)) continue;
            auto& track = tracking[column].emplace();
            track.chunks = nodes[column].table.count;
            const uint64_t entries = std::max<uint64_t>(index_table.count, 1);
            track.first_valid = scratch(context, entries * sizeof(uint32_t), Fill::unfilled);
            batch.fill(track.first_valid.get(), 0, entries * sizeof(uint32_t), 0xff);
            track.referenced = scratch(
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
        for (size_t chunk = 0; chunk < segment_count; ++chunk) {
            const auto& array = *(*indices.chunks)[chunk];
            for (size_t column = 0; column < columns.size(); ++column) {
                auto& segment = segments[column][chunk];
                segment.indices = global.get();
                segment.offset = static_cast<uint64_t>((*indices.offsets)[chunk]);
                segment.rows = static_cast<uint64_t>(array.length);
                segment.nulls = !array.buffers.empty() && array.buffers[0];
                if (!columns[column].chunks->empty()) segment.fallback = 0;
            }
            dispatch_segment_nulls(outs, nodes, segments, chunk, batch, context, multi_jobs);
        }
        batch.commit_and_wait();
    }
    finish_multi_null_jobs(multi_jobs, context);
    throw_if_failed();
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
    return filter_impl(context, columns, rows, &selection, mode, predicate, nullptr, true);
}

Filtered filter_expr(ma_context* context, const std::vector<ChunkedView>& columns, uint64_t rows, uint32_t mode,
                     bool nullable_root, const ExprFilterPlan& expr) {
    return filter_impl(context, columns, rows, nullptr, mode, nullptr, &expr, nullable_root);
}

namespace {
void plan_combine_nulls(Out& out, const Node& node, uint64_t rows) {
    out.node = &node;
    out.length = rows;
    if (node.schema->layout.kind == LayoutKind::Null) {
        out.nulls = rows;
    } else {
        uint64_t total_nulls = 0;
        for (const ArrayData* array : node.arrays) {
            if (!array || !array->length) continue;
            if (array->null_count < 0 || array->null_count > array->length)
                throw Error(MA_EBACKEND, "internal chunk array has invalid null count");
            total_nulls = add(total_nulls, static_cast<uint64_t>(array->null_count), "combine null count overflow");
        }
        if (total_nulls > rows) throw Error(MA_EBACKEND, "combine null count exceeds logical rows");
        out.nulls = total_nulls;
    }
    if (node.schema->layout.kind == LayoutKind::Struct) {
        out.children.resize(node.children.size());
        for (size_t child = 0; child < node.children.size(); ++child)
            plan_combine_nulls(out.children[child], node.children[child], rows);
    } else if (node.schema->layout.kind == LayoutKind::List) {
        out.children.resize(1);
        out.children[0].node = &node.children[0];
    }
}
} // namespace

std::vector<ArrayPtr> combine(ma_context* context, const std::vector<ChunkedView>& columns) {
    uint64_t rows = 0;
    for (const auto& column : columns) rows = std::max(rows, static_cast<uint64_t>(column.offsets->back()));
    require_gpu(context, rows);
    require_selectable(columns);
    std::vector<MTL::Buffer*> resources;
    std::vector<Node> nodes;
    nodes.reserve(columns.size());
    for (const auto& column : columns) nodes.push_back(column_node(context, column, resources));
    std::vector<Segment> segments(columns.size());
    std::vector<Out> outs(columns.size());
    std::vector<const ma_buffer*> async_outputs;
    SegStateMap seg_states;
    std::vector<std::pair<Out*, const Segment*>> frontier;
    for (size_t column = 0; column < columns.size(); ++column) {
        // Every row in order: each nonempty chunk is referenced, the first first.
        auto& segment = segments[column];
        segment.rows = static_cast<uint64_t>(columns[column].offsets->back());
        for (size_t chunk = 0; chunk < columns[column].chunks->size(); ++chunk)
            if ((*columns[column].chunks)[chunk]->length) segment.referenced.push_back(chunk);
        if (!columns[column].chunks->empty()) segment.fallback = 0;
        plan_combine_nulls(outs[column], nodes[column], segment.rows);
        if (has_segments(*columns[column].schema))
            frontier.emplace_back(&outs[column], &segments[column]);
    }
    if (!frontier.empty()) prepare_segment_trees(context, std::move(frontier), resources, seg_states);
    for (size_t column = 0; column < columns.size(); ++column) {
        plan_tree(outs[column], segments[column], &seg_states, context);
        reserve_and_allocate(outs[column], context);
        collect_out_buffers(outs[column], async_outputs);
    }
    {
        Batch batch(context);
        batch.use(resources);
        for (size_t column = 0; column < columns.size(); ++column)
            fill_tree(outs[column], segments[column], &seg_states, batch, context);
        batch.commit_async(async_outputs);
    }
    std::vector<ArrayPtr> result;
    result.reserve(columns.size());
    for (size_t column = 0; column < columns.size(); ++column) result.push_back(build(outs[column], context));
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

// ---- sorting ------------------------------------------------------------------

namespace {
bool key_has_nulls(const Key& key) noexcept {
    for (size_t chunk = 0; chunk < key.rows.count; ++chunk) {
        const ArrayData& array = *key.rows.chunks[chunk];
        if (array.length && !array.buffers.empty() && array.buffers[0] && array.null_count != 0) return true;
    }
    return false;
}
struct DirectIntKey {
    const ma_buffer* buffer = nullptr;
    uint64_t offset = 0;
    uint64_t flip_mask = 0;
    uint32_t width = 0;
};
// Single nonempty chunk of non-null 4- or 8-byte integers can be sorted
// straight from the input buffer via MARadixExtParams.flip_mask, skipping
// ma_sort_encode_w{4,8} and its scratch buffer completely (C3).
std::optional<DirectIntKey> try_direct_int_key(ma_context* context, const Key& key, uint64_t count) {
    if (key.spec.kind != Kind::Fixed) return std::nullopt;
    if (key.spec.width != 4 && key.spec.width != 8) return std::nullopt;
    if (key.spec.transform != Transform::Signed && key.spec.transform != Transform::Unsigned) return std::nullopt;
    const ArrayData* sole = nullptr;
    for (size_t chunk = 0; chunk < key.rows.count; ++chunk) {
        const ArrayData& arr = *key.rows.chunks[chunk];
        if (!arr.length) continue;
        if (sole) return std::nullopt;
        sole = &arr;
    }
    if (!sole || static_cast<uint64_t>(sole->length) != count) return std::nullopt;
    if (!sole->buffers.empty() && sole->buffers[0] && sole->null_count != 0) return std::nullopt;
    if (sole->buffers.size() < 2 || !sole->buffers[1]) return std::nullopt;
    const uint32_t w = static_cast<uint32_t>(key.spec.width);
    const ma_buffer* buf = sole->buffers[1].get();
    const uint64_t elem_off = element_offset(buf, context, 0, w);
    const bool is_signed = (key.spec.transform == Transform::Signed);
    uint64_t flip = 0;
    if (w == 4) {
        uint32_t f = is_signed ? 0x80000000u : 0u;
        if (key.descending) f = ~f;
        flip = f;
    } else {
        uint64_t f = is_signed ? (uint64_t{1} << 63) : 0ull;
        if (key.descending) f = ~f;
        flip = f;
    }
    return DirectIntKey{buf, elem_off, flip, w};
}
} // namespace

// Byte-normalized CPU records split into 4- or 8-byte radix keys, written on
// the GPU; a class key is dropped when only one class occurs.
EncodedKey encode_into(ma_context* context, Batch& batch, std::vector<MTL::Buffer*>& resources,
                       std::vector<BufferPtr>& temporaries, const Key& key, const Classes& classes, uint64_t count) {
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
    bool dict_u32 = false;
    uint64_t align = 1;
    BufferPtr ranks;
    std::function<uint64_t(const ArrayData&)> base;
    if (key.spec.kind == Kind::Dictionary) {
        uint64_t entries = 0;
        for (const auto& [dictionary, first] : key.ranks->base)
            entries = std::max(entries, first + static_cast<uint64_t>(dictionary->length));
        dict_u32 = entries <= 0xfffffffdull;
        params.compact = (!dict_u32 && entries <= (uint64_t{1} << 32)) ? 1 : 0;
        params.reserved = dict_u32 ? static_cast<uint32_t>(entries) : 0u;
        ranks = allocate_scratch(context,
                                 multiply(std::max<uint64_t>(entries, 1), sizeof(uint64_t), "sort scratch size overflow"),
                                 Fill::unfilled);
        if (entries) {
            std::memcpy(mutable_data(ranks.get()), key.ranks->ranks->data(), entries * sizeof(uint64_t));
        } else {
            const uint64_t zero = 0;
            std::memcpy(mutable_data(ranks.get()), &zero, sizeof(zero));
        }
        base = [&](const ArrayData& array) { return key.ranks->base.at(array.dictionary.get()); };
        align = key.schema->layout.byte_width;
        if (dict_u32) {
            name = std::string("ma_sort_encode_dictionary_u32_") + key.schema->format[0];
            const uint32_t bits =
                entries == 0 ? 1u : std::max<uint32_t>(1u, static_cast<uint32_t>(std::bit_width(entries + 1)));
            layout = {{4, bits}};
        } else if (params.compact) {
            name = std::string("ma_sort_encode_dictionary_") + key.schema->format[0];
            layout = {{8, 40}};
        } else {
            name = std::string("ma_sort_encode_dictionary_") + key.schema->format[0];
            layout = {{8, 64}, {4, 8}};
            class_key = true;
        }
    } else {
        const uint64_t width = key.spec.width;
        const bool nullable = key_has_nulls(key);
        params.transform = key.spec.transform == Transform::Signed  ? MA_TRANSFORM_SIGNED
                           : key.spec.transform == Transform::Float ? MA_TRANSFORM_FLOAT
                           : key.spec.transform == Transform::Boolean ? MA_TRANSFORM_BOOLEAN
                                                                      : MA_TRANSFORM_UNSIGNED;
        align = key.spec.transform == Transform::Boolean ? 1 : std::min<uint64_t>(width, 8);
        if (width == 4 && key.spec.transform == Transform::Float) {
            layout = {{4, 32}};
            name = "ma_sort_encode_f4";
        } else if (width == 4 && !nullable &&
                   (key.spec.transform == Transform::Signed || key.spec.transform == Transform::Unsigned)) {
            layout = {{4, 32}};
            name = "ma_sort_encode_w4_u32";
        } else if (width == 8 && key.spec.transform == Transform::Float) {
            layout = {{8, 64}};
            name = "ma_sort_encode_f8";
        } else if (width == 8 && !nullable &&
                   (key.spec.transform == Transform::Signed || key.spec.transform == Transform::Unsigned)) {
            layout = {{8, 64}};
            name = "ma_sort_encode_w8_noclass";
        } else {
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
    }
    Table table = make_table(context, arrays, key.rows.offsets, align, resources, base);
    params.chunks = table.count;
    auto present = scratch(context, sizeof(uint32_t), Fill::zero);
    std::vector<Encoded> result;
    result.reserve(layout.size());
    for (const auto& [width, bits] : layout)
        result.push_back({scratch(context, multiply(count, width, "sort scratch size overflow"), Fill::unfilled), width, bits});
    std::vector<Binding> bindings{bind_new(table.entries, context), bind_new(present, context),
                                  bind_new(ranks ? ranks : present, context)};
    for (const auto& encoded : result) bindings.push_back(bind_new(encoded.keys, context));
    if (ranks && params.compact && !dict_u32) bindings.push_back(bind_new(present, context));
    batch.dispatch(name.c_str(), params, bindings, groups(count, MA_GPU_THREADS));
    temporaries.push_back(std::move(table.entries));
    if (ranks) temporaries.push_back(std::move(ranks));
    return {std::move(result), std::move(present), class_key};
}

std::vector<Encoded> encode(ma_context* context, const Key& key, const Classes& classes, uint64_t count) {
    std::vector<MTL::Buffer*> resources;
    std::vector<BufferPtr> temporaries;
    EncodedKey encoded;
    {
        Batch batch(context);
        encoded = encode_into(context, batch, resources, temporaries, key, classes, count);
        batch.use(resources);
        batch.commit_and_wait();
    }
    if (encoded.class_key && std::popcount(word(encoded.present, context)) <= 1)
        encoded.slices.pop_back(); // a constant class orders nothing
    return std::move(encoded.slices);
}

namespace {
struct NarrowPackSpec {
    uint32_t value_bits = 0;
    uint32_t class_bits = 0;
    uint32_t width = 0;
    uint32_t transform = MA_TRANSFORM_UNSIGNED;
    bool is_dict = false;
    bool signed_code = false;
    uint64_t dict_entries = 0;
    uint32_t total_bits() const noexcept { return value_bits + class_bits; }
};

std::optional<NarrowPackSpec> narrow_pack_spec(const Key& key) {
    if (key.floats != FloatMode::Order) return std::nullopt;
    bool has_nulls = false;
    for (size_t chunk = 0; chunk < key.rows.count; ++chunk) {
        const ArrayData& array = *key.rows.chunks[chunk];
        if (array.length && !array.buffers.empty() && array.buffers[0] && array.null_count != 0) {
            has_nulls = true;
            break;
        }
    }
    NarrowPackSpec spec{};
    if (key.spec.kind == Kind::Dictionary) {
        uint64_t entries = 0;
        for (const auto& [dictionary, first] : key.ranks->base)
            entries = std::max(entries, first + static_cast<uint64_t>(dictionary->length));
        if (entries > (uint64_t{1} << 32)) return std::nullopt;
        spec.value_bits = std::max<uint32_t>(1u, static_cast<uint32_t>(std::bit_width(entries > 1 ? entries - 1 : 0ull)));
        spec.class_bits = 2u;
        spec.width = key.schema->layout.byte_width;
        spec.is_dict = true;
        spec.signed_code = key.schema->format[0] >= 'a';
        spec.dict_entries = entries;
        return spec;
    }
    if (key.spec.kind != Kind::Fixed) return std::nullopt;
    if (key.spec.transform == Transform::Boolean) {
        spec.value_bits = 1u;
        spec.class_bits = has_nulls ? 1u : 0u;
        spec.width = 1u;
        spec.transform = MA_TRANSFORM_BOOLEAN;
        return spec;
    }
    if (key.spec.width != 1 && key.spec.width != 2 && key.spec.width != 4) return std::nullopt;
    spec.width = static_cast<uint32_t>(key.spec.width);
    spec.value_bits = spec.width * 8u;
    spec.transform = key.spec.transform == Transform::Signed  ? MA_TRANSFORM_SIGNED
                     : key.spec.transform == Transform::Float ? MA_TRANSFORM_FLOAT
                                                              : MA_TRANSFORM_UNSIGNED;
    spec.class_bits = (key.spec.transform == Transform::Float) ? (spec.width == 4u ? 0u : 2u)
                                                               : (has_nulls ? 1u : 0u);
    return spec;
}

Encoded encode_packed_into(ma_context* context, Batch& batch, std::vector<MTL::Buffer*>& resources,
                           std::vector<BufferPtr>& temporaries, const Key* const* group_keys,
                           const NarrowPackSpec* specs, size_t field_count, const Classes& classes, uint64_t count) {
    MASortPackParams params{};
    params.rows = count;
    params.field_count = static_cast<uint32_t>(field_count);
    uint32_t shift = 0;
    for (size_t f = 0; f < field_count; ++f) {
        const Key& key = *group_keys[f];
        const NarrowPackSpec& spec = specs[f];
        std::vector<const ArrayData*> arrays(key.rows.count);
        for (size_t chunk = 0; chunk < key.rows.count; ++chunk) arrays[chunk] = key.rows.chunks[chunk].get();
        BufferPtr ranks;
        std::function<uint64_t(const ArrayData&)> base;
        uint64_t align = 1;
        if (spec.is_dict) {
            ranks = allocate_scratch(
                context,
                multiply(std::max<uint64_t>(spec.dict_entries, 1), sizeof(uint64_t), "sort scratch size overflow"),
                Fill::unfilled);
            if (spec.dict_entries) {
                std::memcpy(mutable_data(ranks.get()), key.ranks->ranks->data(), spec.dict_entries * sizeof(uint64_t));
            } else {
                const uint64_t zero = 0;
                std::memcpy(mutable_data(ranks.get()), &zero, sizeof(zero));
            }
            base = [&](const ArrayData& array) { return key.ranks->base.at(array.dictionary.get()); };
            align = spec.width;
        } else {
            align = spec.transform == MA_TRANSFORM_BOOLEAN ? 1 : spec.width;
        }
        Table table = make_table(context, arrays, key.rows.offsets, align, resources, base);
        resources.push_back(resource(table.entries.get(), context));
        if (ranks) resources.push_back(resource(ranks.get(), context));

        uint32_t v_cls = classes.value;
        uint32_t nan_cls = classes.nan;
        uint32_t n_cls = classes.null;
        if (spec.class_bits == 1u) {
            v_cls = classes.value > classes.null ? 1u : 0u;
            nan_cls = 0u;
            n_cls = classes.null > classes.value ? 1u : 0u;
        } else if (spec.class_bits == 0u && !(spec.transform == MA_TRANSFORM_FLOAT && spec.width == 4u)) {
            v_cls = nan_cls = n_cls = 0u;
        }
        const uint32_t flags = (spec.class_bits & 0x3u) | ((spec.width & 0xfu) << 2) |
                               ((spec.transform & 0x3u) << 6) | ((key.descending ? 1u : 0u) << 8) |
                               ((spec.is_dict ? 1u : 0u) << 9) | ((spec.signed_code ? 1u : 0u) << 10) |
                               ((v_cls & 0x3u) << 12) | ((nan_cls & 0x3u) << 14) | ((n_cls & 0x3u) << 16);
        params.fields[f] = MASortPackField{address(table.entries.get(), context),
                                           ranks ? address(ranks.get(), context) : 0ull,
                                           table.count,
                                           shift,
                                           spec.value_bits,
                                           flags};
        shift += spec.total_bits();
        temporaries.push_back(std::move(table.entries));
        if (ranks) temporaries.push_back(std::move(ranks));
    }
    auto keys = scratch(context, multiply(count, sizeof(uint64_t), "sort scratch size overflow"), Fill::unfilled);
    batch.dispatch("ma_sort_encode_packed_u64", params, {bind_new(keys, context)}, groups(count, MA_GPU_THREADS));
    return {std::move(keys), 8u, shift};
}
} // namespace

bool msd_predict_dtop(uint64_t count, uint32_t key_width, uint32_t total_digits) noexcept;
bool msd_admitted(uint64_t count, uint32_t key_width, size_t active_digits, const uint32_t* hist_dtop,
                  const uint32_t* hist_d2) noexcept;
bool try_run_msd_sort_u32(Batch& batch, ma_context* context, const MARadixExtParams& params, uint32_t key_width,
                          uint32_t value_width, const std::vector<uint32_t>& passes, const uint32_t* hist_dtop,
                          const uint32_t* hist_d2, Binding source_keys, Binding source_values,
                          const ma_buffer* target_keys, const ma_buffer* target_values, const ma_buffer* key_buf_a,
                          const ma_buffer* key_buf_b, const ma_buffer* pos_buf_a, const ma_buffer* pos_buf_b_existing,
                          Binding offsets, Binding sums, Binding scan_flags, bool write_final_keys,
                          bool widen_final_u64, bool has_tile_dtop, bool commit_cb3_async,
                          const std::vector<const ma_buffer*>& async_outputs);

namespace {
BufferPtr sort_indices_impl(ma_context* context, std::vector<Key>& keys, uint64_t count, uint32_t null_placement,
                            bool widen_u64) {
    require_gpu(context, count);
    for (const auto& key : keys)
        if (key.spec.kind == Kind::Bytes)
            throw Error(MA_ENOTSUP, "GPU sort supports numeric, temporal, decimal, Boolean, dictionary and null keys");
    const auto classes = classes_for(null_placement);
    std::vector<std::unique_ptr<DictionaryRanks>> ranks;
    for (auto& key : keys)
        if (key.spec.kind == Kind::Dictionary) {
            ranks.push_back(rank_dictionaries(context, key.rows, *key.schema));
            key.ranks = ranks.back().get();
        }
    if (!count) {
        record_gpu(context, 1, 0, 0, 0);
        return nullptr;
    }

    const uint32_t out_pos_width = widen_u64 ? sizeof(uint64_t) : sizeof(uint32_t);
    const char* iota_kernel = widen_u64 ? "ma_iota_u64" : "ma_iota_u32";

    std::vector<const Key*> active_keys;
    active_keys.reserve(keys.size());
    for (auto key = keys.rbegin(); key != keys.rend(); ++key)
        if (key->spec.kind != Kind::Null) active_keys.push_back(&*key);

    if (active_keys.empty()) {
        auto positions = allocate(context, multiply(count, out_pos_width, "sort indices size overflow"), Fill::unfilled);
        const MARadixParams params{count, 0, 0, 0, 0, 0, 0, 1, 0};
        Batch batch(context);
        batch.dispatch(iota_kernel, params, {bind_new(positions, context)}, groups(count, MA_GPU_THREADS));
        batch.commit_async({positions.get()});
        record_gpu(context, 1, 0, 0, 0);
        return positions;
    }

    // Fused two-batch sort (C1 + C3):
    // - Direct flip_mask bypasses ma_sort_encode_w{4,8} on single-chunk non-null ints.
    // - Native uint32 keys (k4_v4) for non-null i32, nullable f32, and dicts <= 2^32 - 3.
    // - Fused digit-0 tile histogram on slice 0 eliminates pass-0 ma_radix_tile.
    // - Internal uint32 positions throughout; widens u32->u64 inline on final pass.
    // - Omits final_keys writes on every slice.
    try {
        struct SlicePlan {
            Encoded slice;
            const ma_buffer* raw_keys = nullptr; // non-null when bypassing encode_into via flip_mask
            uint64_t key_offset = 0;
            uint64_t flip_mask = 0;
            BufferPtr histogram;
            BufferPtr present;
            bool is_class_key = false;
            bool prefer_msd_dpred = true;
            bool has_dpred = false;
            uint32_t d_pred = 0;
            uint32_t digits = 0;
            std::vector<uint32_t> passes;
            std::array<uint32_t, MA_RADIX_BUCKETS> hist_dtop{};
            std::array<uint32_t, MA_RADIX_BUCKETS> hist_d2{};
        };
        const uint64_t tiles = groups(count, MA_RADIX_TILE);
        const MAScanParams scan = radix_offset_scan(tiles);
        auto offsets = scratch(context, multiply(scan.count, sizeof(uint32_t), "sort scratch size overflow"),
                               Fill::unfilled);
        auto offset_sums = scratch(context, multiply(scan.tiles + 1, sizeof(uint32_t), "sort scratch size overflow"),
                                   Fill::unfilled);
        auto scan_flags = scratch(context, sizeof(uint32_t), Fill::zero);
        const Binding offsets_bind = bind_new(offsets, context);

        // S5a: concurrent batch1 split into encode loop -> barrier() -> hist loop
        // so independent columns encode and histogram concurrently without race.
        Batch batch1(context, true);
        std::vector<MTL::Buffer*> resources;
        std::vector<BufferPtr> temporaries;
        std::vector<SlicePlan> plans;
        auto hist_flags = scratch(context, sizeof(uint32_t), Fill::zero);
        uint32_t max_key_width = 4;
        size_t max_possible_passes = 1;

        for (size_t i = 0; i < active_keys.size();) {
            std::array<NarrowPackSpec, MA_SORT_PACK_MAX_FIELDS> pack_specs{};
            size_t pack_count = 0;
            uint32_t packed_bits = 0;
            if (const auto s0 = narrow_pack_spec(*active_keys[i]); s0 && s0->total_bits() <= 64u) {
                pack_specs[0] = *s0;
                pack_count = 1;
                packed_bits = s0->total_bits();
                while (i + pack_count < active_keys.size() && pack_count < MA_SORT_PACK_MAX_FIELDS) {
                    const auto sn = narrow_pack_spec(*active_keys[i + pack_count]);
                    if (!sn || packed_bits + sn->total_bits() > 64u) break;
                    pack_specs[pack_count] = *sn;
                    packed_bits += sn->total_bits();
                    ++pack_count;
                }
            }
            if (pack_count >= 2) {
                Encoded slice = encode_packed_into(context, batch1, resources, temporaries, &active_keys[i],
                                                   pack_specs.data(), pack_count, classes, count);
                max_key_width = std::max(max_key_width, slice.width);
                const uint32_t digits = (slice.bits + 7) / 8;
                max_possible_passes = std::max<size_t>(max_possible_passes, digits);
                plans.push_back(
                    {std::move(slice), nullptr, 0, 0, BufferPtr{}, BufferPtr{}, false, false, false, 0, digits, {}, {},
                     {}});
                i += pack_count;
                continue;
            }
            if (const auto direct = try_direct_int_key(context, *active_keys[i], count)) {
                max_key_width = std::max(max_key_width, direct->width);
                const uint32_t bits = direct->width * 8u;
                const uint32_t digits = direct->width;
                max_possible_passes = std::max<size_t>(max_possible_passes, digits);
                plans.push_back({{BufferPtr{}, direct->width, bits},
                                 direct->buffer,
                                 direct->offset,
                                 direct->flip_mask,
                                 BufferPtr{},
                                 BufferPtr{},
                                 false,
                                 true,
                                 false,
                                 0,
                                 digits,
                                 {},
                                 {},
                                 {}});
                ++i;
                continue;
            }
            EncodedKey encoded = encode_into(context, batch1, resources, temporaries, *active_keys[i], classes, count);
            for (size_t idx = 0; idx < encoded.slices.size(); ++idx) {
                auto& slice = encoded.slices[idx];
                max_key_width = std::max(max_key_width, slice.width);
                const uint32_t digits = (slice.bits + 7) / 8;
                max_possible_passes = std::max<size_t>(max_possible_passes, digits);
                const bool is_ck = encoded.class_key && (idx + 1 == encoded.slices.size());
                // Real-world floats cluster in a few exponent buckets in their top byte,
                // so predict digit 0 (LSD) to avoid an extra ma_radix_tile pass when MSD declines.
                const bool prefer_dtop = (active_keys[i]->spec.transform != Transform::Float);
                plans.push_back({std::move(slice),
                                 nullptr,
                                 0,
                                 0,
                                 BufferPtr{},
                                 is_ck ? std::move(encoded.present) : BufferPtr{},
                                 is_ck,
                                 prefer_dtop,
                                 false,
                                 0,
                                 digits,
                                 {},
                                 {},
                                 {}});
                if (!is_ck && idx + 1 == encoded.slices.size() && encoded.present)
                    temporaries.push_back(std::move(encoded.present));
            }
            ++i;
        }

        batch1.barrier();
        const Binding hist_flag_bind = bind_new(hist_flags, context);
        for (size_t idx = 0; idx < plans.size(); ++idx) {
            auto& plan = plans[idx];
            const bool emit_dpred = (idx == 0);
            const uint32_t d_pred =
                (emit_dpred && plan.prefer_msd_dpred && msd_predict_dtop(count, plan.slice.width, plan.digits))
                    ? (plan.digits - 1u)
                    : 0u;
            plan.has_dpred = emit_dpred;
            plan.d_pred = d_pred;
            plan.histogram = scratch(context, plan.digits * MA_RADIX_BUCKETS * sizeof(uint32_t), Fill::zero);
            const Binding key_bind =
                plan.raw_keys ? bind(plan.raw_keys, context) : bind_new(plan.slice.keys, context);
            const MARadixExtParams hparams{count,
                                           plan.key_offset,
                                           0,
                                           plan.flip_mask,
                                           static_cast<uint32_t>(tiles),
                                           d_pred,
                                           plan.slice.bits,
                                           plan.digits,
                                           emit_dpred ? MA_RADIX_FLAG_WRITE_D0 : 0u,
                                           0u};
            encode_global_histograms_ext(batch1, key_bind, plan.slice.width, hparams,
                                         bind_new(plan.histogram, context), hist_flag_bind,
                                         emit_dpred ? &offsets_bind : nullptr);
        }

        const uint64_t max_key_bytes = multiply(count, max_key_width, "sort scratch size overflow");
        const uint64_t internal_pos_bytes = multiply(count, sizeof(uint32_t), "sort scratch size overflow");
        const uint64_t out_pos_bytes = multiply(count, out_pos_width, "sort indices size overflow");
        BufferPtr key_buf_a, key_buf_b, pos_tmp;
        if (plans.size() > 1 || max_possible_passes > 1) {
            key_buf_a = scratch(context, max_key_bytes, Fill::unfilled);
            pos_tmp = scratch(context, internal_pos_bytes, Fill::unfilled);
        }
        if (plans.size() > 1 || max_possible_passes > 2) {
            key_buf_b = scratch(context, max_key_bytes, Fill::unfilled);
        }
        auto pos_out = allocate(context, out_pos_bytes, Fill::unfilled);

        batch1.use(resources);
        batch1.commit_and_wait();

        if (word(hist_flags, context) & MA_GPU_ERROR_KEY_BITS)
            throw Error(MA_EBACKEND, "internal sort key exceeds its bits");
        temporaries.clear();
        hist_flags.reset();

        std::vector<SlicePlan> active;
        active.reserve(plans.size());
        for (auto& plan : plans) {
            if (plan.is_class_key && std::popcount(word(plan.present, context)) <= 1) continue;
            plan.present.reset();
            plan.passes = radix_pass_digits(plan.histogram, context, count, plan.digits);
            if (!plan.passes.empty()) {
                const uint8_t* hdata = read(plan.histogram.get(), context).data;
                std::memcpy(plan.hist_dtop.data(),
                            hdata + uint64_t{plan.passes.back()} * MA_RADIX_BUCKETS * sizeof(uint32_t),
                            plan.hist_dtop.size() * sizeof(uint32_t));
                if (plan.passes.size() >= 2u) {
                    std::memcpy(plan.hist_d2.data(),
                                hdata + uint64_t{plan.passes[plan.passes.size() - 2u]} * MA_RADIX_BUCKETS *
                                            sizeof(uint32_t),
                                plan.hist_d2.size() * sizeof(uint32_t));
                }
            }
            plan.histogram.reset();
            if (!plan.passes.empty()) active.push_back(std::move(plan));
        }
        plans.clear();

        size_t total_passes = 0;
        for (const auto& item : active) total_passes += item.passes.size();

        if (total_passes == 0) {
            offsets.reset();
            offset_sums.reset();
            scan_flags.reset();
            key_buf_a.reset();
            key_buf_b.reset();
            pos_tmp.reset();
            const MARadixParams params{count, 0, 0, 0, 0, 0, 0, 1, 0};
            Batch batch2(context);
            batch2.dispatch(iota_kernel, params, {bind_new(pos_out, context)}, groups(count, MA_GPU_THREADS));
            batch2.commit_async({pos_out.get()});
            record_gpu(context, 1, 0, 0, 0);
            return pos_out;
        }

        if (total_passes == 1) {
            pos_tmp.reset();
            key_buf_a.reset();
            key_buf_b.reset();
        } else if (active.size() == 1 && total_passes == 2) {
            key_buf_b.reset();
        }

        {
            std::optional<Batch> batch2;
            bool batch2_has_work = false;
            auto ensure_batch = [&]() -> Batch& {
                if (!batch2) batch2.emplace(context);
                batch2_has_work = true;
                return *batch2;
            };
            const Binding flag_bind = bind_new(scan_flags, context);
            const Binding sums_bind = bind_new(offset_sums, context);
            BufferPtr msd_pos_extra;
            size_t done_passes = 0;
            const ma_buffer* cur_pos = nullptr;
            for (size_t m = 0; m < active.size(); ++m) {
                const auto& item = active[m];
                const size_t pass_count = item.passes.size();
                const bool is_last_slice = (m + 1 == active.size());
                const bool ends_in_out = ((total_passes - 1 - (done_passes + pass_count - 1)) % 2 == 0);
                const ma_buffer* target_pos = ends_in_out ? pos_out.get() : pos_tmp.get();
                const ma_buffer* scratch_pos =
                    pass_count > 1 ? (ends_in_out ? pos_tmp.get() : pos_out.get()) : nullptr;

                Binding source_keys;
                uint64_t src_key_offset = 0;
                const ma_buffer* target_keys = nullptr;
                const ma_buffer* scratch_keys = nullptr;
                if (m == 0) {
                    source_keys = item.raw_keys ? bind(item.raw_keys, context) : bind_new(item.slice.keys, context);
                    src_key_offset = item.key_offset;
                    if (pass_count == 2) {
                        scratch_keys = key_buf_a.get();
                    } else if (pass_count > 2) {
                        target_keys = key_buf_a.get();
                        scratch_keys = key_buf_b.get();
                    }
                } else {
                    const Binding orig_keys =
                        item.raw_keys ? bind(item.raw_keys, context) : bind_new(item.slice.keys, context);
                    const MAIndexGatherParams gp{count, 0, item.key_offset, count};
                    encode_gather(ensure_batch(), gp, sizeof(uint32_t), item.slice.width, bind_new(cur_pos, context),
                                  orig_keys, bind_new(key_buf_a, context));
                    source_keys = bind_new(key_buf_a, context);
                    src_key_offset = 0;
                    if (pass_count == 2) {
                        scratch_keys = key_buf_b.get();
                    } else if (pass_count > 2) {
                        if (pass_count % 2 == 1) {
                            target_keys = key_buf_b.get();
                            scratch_keys = key_buf_a.get();
                        } else {
                            target_keys = key_buf_a.get();
                            scratch_keys = key_buf_b.get();
                        }
                    }
                }
                const uint32_t pred_shift = (m == 0 && item.has_dpred) ? item.d_pred : 0u;
                const MARadixExtParams rparams{count, src_key_offset, 0, item.flip_mask,
                                               static_cast<uint32_t>(tiles), pred_shift, item.slice.bits, item.digits,
                                               m == 0 ? MA_RADIX_FLAG_IOTA_VALUES : 0u, 0u};
                const Binding src_vals = m == 0 ? flag_bind : bind_new(cur_pos, context);
                bool used_msd = false;
                const uint32_t* h_d2 = pass_count >= 2u ? item.hist_d2.data() : nullptr;
                if (msd_admitted(count, item.slice.width, pass_count, item.hist_dtop.data(), h_d2)) {
                    bool have_pos_extra = (msd_pos_extra != nullptr);
                    if (!have_pos_extra) {
                        try {
                            msd_pos_extra = scratch(context, internal_pos_bytes, Fill::scratch_uninitialized);
                            have_pos_extra = true;
                        } catch (const Error& err) {
                            if (err.status != MA_EOOM) throw;
                        }
                    }
                    if (have_pos_extra) {
                        const ma_buffer* msd_key_a = (m == 0) ? key_buf_a.get() : key_buf_b.get();
                        const ma_buffer* msd_key_b = (m == 0) ? key_buf_b.get() : key_buf_a.get();
                        const ma_buffer* other_pos = (target_pos == pos_out.get()) ? pos_tmp.get() : pos_out.get();
                        const ma_buffer* msd_pos_a = (cur_pos == other_pos) ? msd_pos_extra.get() : other_pos;
                        const ma_buffer* msd_pos_b = (cur_pos == other_pos) ? other_pos : msd_pos_extra.get();
                        const bool has_dtop = (m == 0 && item.has_dpred && item.passes.back() == item.d_pred);
                        used_msd = try_run_msd_sort_u32(
                            ensure_batch(), context, rparams, item.slice.width, sizeof(uint32_t), item.passes,
                            item.hist_dtop.data(), h_d2, source_keys, src_vals, nullptr, target_pos, msd_key_a,
                            msd_key_b, msd_pos_a, msd_pos_b, offsets_bind, sums_bind, flag_bind, false,
                            is_last_slice && widen_u64, has_dtop, is_last_slice, {pos_out.get()});
                        if (used_msd) {
                            batch2.reset();
                            batch2_has_work = false;
                        } else {
                            msd_pos_extra.reset();
                        }
                    }
                }
                if (!used_msd) {
                    const bool has_d0 = (m == 0 && item.has_dpred && item.passes[0] == item.d_pred);
                    encode_radix_passes_u32(
                        ensure_batch(), context, rparams, item.slice.width, sizeof(uint32_t), item.passes,
                        {source_keys, src_vals, target_keys, target_pos, scratch_keys, scratch_pos, offsets_bind,
                         sums_bind, flag_bind, false, is_last_slice && widen_u64, has_d0});
                }
                cur_pos = target_pos;
                done_passes += pass_count;
            }
            if (batch2 && batch2_has_work) batch2->commit_async({pos_out.get()});
        }
        record_gpu(context, 1, 0, 0, 0);
        return pos_out;
    } catch (const Error& error) {
        if (error.status != MA_EOOM) throw;
    }

    // Tight-budget fallback: encode and sort one key at a time.
    BufferPtr positions;
    for (const Key* key : active_keys) {
        for (const auto& encoded : encode(context, *key, classes, count))
            sort_positions(context, encoded.keys.get(), encoded.width, encoded.bits, positions, count);
    }
    if (!positions) {
        positions = allocate(context, multiply(count, out_pos_width, "sort indices size overflow"), Fill::unfilled);
        const MARadixParams params{count, 0, 0, 0, 0, 0, 0, 1, 0};
        Batch batch(context);
        batch.dispatch(iota_kernel, params, {bind_new(positions, context)}, groups(count, MA_GPU_THREADS));
        batch.commit_async({positions.get()});
    } else if (!widen_u64) {
        auto narrow = allocate(context, multiply(count, sizeof(uint32_t), "sort indices size overflow"), Fill::unfilled);
        const MAScanParams np{count, 0, 0, 0, 0};
        Batch batch(context);
        batch.dispatch("ma_narrow_u64_u32", np, {bind_new(positions, context), bind_new(narrow, context)},
                       groups(count, MA_GPU_THREADS));
        batch.commit_async({narrow.get()});
        positions = std::move(narrow);
    }
    record_gpu(context, 1, 0, 0, 0);
    return positions;
}
} // namespace

BufferPtr sort_indices(ma_context* context, std::vector<Key>& keys, uint64_t count, uint32_t null_placement) {
    return sort_indices_impl(context, keys, count, null_placement, true);
}

BufferPtr sort_indices_u32(ma_context* context, std::vector<Key>& keys, uint64_t count, uint32_t null_placement) {
    return sort_indices_impl(context, keys, count, null_placement, false);
}

// ---- inversion ----------------------------------------------------------------

Inverted invert_permutation(ma_context* context, const Rows& rows, const Schema& schema) {
    const uint64_t count = rows.length(), width = schema.layout.byte_width;
    require_gpu(context, count);
    if (count == 0) {
        record_gpu(context, 1, 0, 0, 0);
        return Inverted{};
    }
    std::vector<MTL::Buffer*> resources;
    std::vector<const ArrayData*> arrays(rows.count);
    // Verify unsliced chunk spans and exact normalized null_count before dropping null_counts.
    bool exact_nulls_known = (rows.count == 0 || rows.offsets[0] == 0);
    uint64_t known_nulls = 0;
    for (size_t chunk = 0; chunk < rows.count; ++chunk) {
        const ArrayData* arr = rows.chunks[chunk].get();
        arrays[chunk] = arr;
        const int64_t span = rows.offsets[chunk + 1] - rows.offsets[chunk];
        if (!arr || arr->null_count < 0 || span != arr->length ||
            (arr->null_count == 0 && !arr->buffers.empty() && arr->buffers[0])) {
            exact_nulls_known = false;
        } else if (exact_nulls_known) {
            known_nulls = add(known_nulls, static_cast<uint64_t>(arr->null_count), "inversion null count overflow");
        }
    }
    const Table table = make_table(context, arrays, rows.offsets, width, resources);
    // Size `seen` to exact Arrow bitmap_bytes(count) so it can be stolen zero-copy
    // as `result.validity` when nulls > 0; the 64-byte zero padding covers the
    // final 32-bit atomic word safely and trailing bits >= count remain zero.
    const uint64_t bitmap_len = cpu::bitmap_bytes(count);
    const uint64_t bytes = multiply(count, width, "inversion output size overflow");
    auto seen = allocate(context, bitmap_len, Fill::device_zero);
    auto errors = allocate_scratch(context, MA_FIRST_COUNT * sizeof(uint32_t), Fill::unfilled);
    const std::string check_kernel = std::string("ma_invert_rows_check_") + schema.format[0];
    if (exact_nulls_known) {
        const auto run_check_only = [&](uint64_t limit, bool clear_seen) {
            const MAInvertParams params{count, limit, table.count, 1u}; // reserved=1 skips null_counts
            Batch batch(context);
            batch.use(resources);
            batch.fill(errors.get(), 0, sizeof(uint32_t), 0x00);
            batch.fill(errors.get(), sizeof(uint32_t), 2 * sizeof(uint32_t), 0xff);
            if (clear_seen && bitmap_len) batch.fill(seen.get(), 0, bitmap_len, 0x00);
            const Binding err_bind = bind_new(errors, context);
            batch.dispatch(check_kernel.c_str(), params,
                           {bind_new(table.entries, context), bind_new(seen, context), err_bind, err_bind},
                           groups(limit, MA_GPU_THREADS));
            batch.commit_and_wait();
            return std::array<uint32_t, 3>{word(errors, context, 0), word(errors, context, MA_FIRST_NEGATIVE),
                                           word(errors, context, MA_FIRST_OUTSIDE)};
        };
        const auto throw_if_invalid = [&](const std::array<uint32_t, 3>& res) {
            const uint32_t flags = res[0], negative = res[1], outside = res[2];
            const uint32_t failed = std::min(negative, outside);
            if (!(flags & MA_GPU_ERROR_REPEAT) && failed == UINT32_MAX) return;
            bool repeat = (flags & MA_GPU_ERROR_REPEAT) != 0;
            if (repeat && failed != UINT32_MAX)
                repeat = failed > 0 && (run_check_only(failed, true)[0] & MA_GPU_ERROR_REPEAT) != 0;
            if (repeat) throw Error(MA_EINVAL, "permutation repeats an index");
            throw Error(MA_EINVAL, failed == negative ? "permutation index is negative"
                                                      : "permutation index is outside the logical rows");
        };
        BufferPtr values;
        try {
            const uint64_t capacity = bytes ? padded_capacity(bytes, context) : 0;
            auto reservation = reserve(context, capacity);
            if (bytes)
                values = allocate_reserved(context, reservation, bytes,
                                           known_nulls ? Fill::device_zero : Fill::device_unfilled);
        } catch (const Error& err) {
            if (err.status != MA_EOOM) throw;
            values.reset();
            throw_if_invalid(run_check_only(count, false));
            throw;
        }
        {
            const std::string cs_kernel = std::string("ma_invert_rows_check_scatter_") + schema.format[0];
            const MAInvertParams params{count, count, table.count, 0u};
            Batch batch(context);
            batch.use(resources);
            batch.fill(errors.get(), 0, sizeof(uint32_t), 0x00);
            batch.fill(errors.get(), sizeof(uint32_t), 2 * sizeof(uint32_t), 0xff);
            batch.dispatch(cs_kernel.c_str(), params,
                           {bind_new(table.entries, context), bind_new(seen, context), bind_new(errors, context),
                            bind_new(values, context)},
                           groups(count, MA_GPU_THREADS));
            batch.commit_and_wait();
        }
        const std::array<uint32_t, 3> res{word(errors, context, 0), word(errors, context, MA_FIRST_NEGATIVE),
                                          word(errors, context, MA_FIRST_OUTSIDE)};
        if ((res[0] & MA_GPU_ERROR_REPEAT) || std::min(res[1], res[2]) != UINT32_MAX) {
            values.reset();
            throw_if_invalid(res);
        }
        Inverted result{};
        result.nulls = known_nulls;
        result.values = std::move(values);
        if (known_nulls) result.validity = std::move(seen);
        else seen.reset();
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }

    auto null_counts = scratch(context, multiply(std::max<uint64_t>(groups(count, MA_GPU_THREADS), 1),
                                                 sizeof(uint32_t), "inversion scratch size overflow"),
                               Fill::unfilled);
    bool clear = false;
    const auto check = [&](uint64_t limit) {
        const MAInvertParams params{count, limit, table.count, 0};
        Batch batch(context);
        batch.use(resources);
        batch.fill(errors.get(), 0, sizeof(uint32_t), 0x00);
        batch.fill(errors.get(), sizeof(uint32_t), 2 * sizeof(uint32_t), 0xff);
        if (clear && bitmap_len) batch.fill(seen.get(), 0, bitmap_len, 0x00);
        clear = true;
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
        const uint8_t* counts = read(null_counts.get(), context).data;
        for (uint64_t tile = 0; tile < groups(count, MA_GPU_THREADS); ++tile) {
            uint32_t tile_nulls;
            std::memcpy(&tile_nulls, counts + tile * sizeof(tile_nulls), sizeof(tile_nulls));
            nulls += tile_nulls;
        }
    }
    const uint32_t failed = std::min(negative, outside);
    if ((flags & MA_GPU_ERROR_REPEAT) || failed != UINT32_MAX) {
        bool repeat = (flags & MA_GPU_ERROR_REPEAT) != 0;
        if (repeat && failed != UINT32_MAX) repeat = failed > 0 && (check(failed)[0] & MA_GPU_ERROR_REPEAT) != 0;
        if (repeat) throw Error(MA_EINVAL, "permutation repeats an index");
        throw Error(MA_EINVAL, failed == negative ? "permutation index is negative"
                                                  : "permutation index is outside the logical rows");
    }
    // Unwritten rows are null with a zero payload; steal `seen` zero-copy as validity.
    const uint64_t capacity = bytes ? padded_capacity(bytes, context) : 0;
    auto reservation = reserve(context, capacity);
    Inverted result{};
    result.nulls = nulls;
    if (bytes)
        result.values = allocate_reserved(context, reservation, bytes, nulls ? Fill::device_zero : Fill::device_unfilled);
    if (nulls) result.validity = std::move(seen);
    else seen.reset();
    {
        const MAInvertParams params{count, count, table.count, 0};
        Batch batch(context);
        batch.use(resources);
        batch.dispatch(kernel("ma_invert_rows_scatter_w", width).c_str(), params,
                       {bind_new(table.entries, context), bind_new(result.values, context)},
                       groups(count, MA_GPU_THREADS));
        if (result.values) batch.commit_async({result.values.get()});
        else batch.commit_and_wait();
    }
    record_gpu(context, 1, 0, 0, 0);
    return result;
}
} // namespace ma::detail::gpu
