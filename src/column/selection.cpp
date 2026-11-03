#include "ma/detail/column.hpp"
#include "ma/detail/cpu.hpp"
#include "ma/detail/gpu.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

// Schema-preserving take/filter over native columns and chunk collections.
// A selection names source rows either as one pick per output row (takes and
// sparse filters) or as ordered runs (combine, dense filters and variable-width
// layouts). Both share one recursive gather: plan every output buffer, reserve
// the whole tree, fill. Source buffers are resolved once per array, never per
// row or run, and the fill writes every output byte.
namespace {
using namespace ma::detail;
using cpu::add;
using cpu::multiply;

constexpr uint64_t max_rows = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());

// Consecutive rows of one source array, or null rows when source is NULL.
struct Run {
    const ArrayData* source;
    uint64_t start, length;
};

// Adjacent rows of one source, and adjacent null rows, coalesce into one run.
template<class Emit> class Coalescer {
public:
    explicit Coalescer(Emit& emit) : emit_(emit) {}
    void push(const ArrayData* source, uint64_t start, uint64_t length) {
        if (!length) return;
        if (pending_.length && pending_.source == source &&
            (!source || pending_.start + pending_.length == start)) {
            pending_.length = add(pending_.length, length, "selection run length overflow");
            return;
        }
        flush();
        pending_ = {source, start, length};
    }
    void flush() {
        if (pending_.length) emit_(pending_);
        pending_.length = 0;
    }
private:
    Emit& emit_;
    Run pending_{nullptr, 0, 0};
};

// Run lists are host scratch proportional to their runs. Their exact capacity
// is charged to the context for as long as a plan retains them.
struct Runs {
    Reservation charge;
    std::vector<Run> items;
};
using RunsPtr = std::shared_ptr<const Runs>;

// Fills a run list of a known run count in one generator pass.
template<class Generate> RunsPtr collect_counted(ma_context* context, uint64_t count, Generate&& generate) {
    auto result = std::make_shared<Runs>();
    result->charge = reserve(context, multiply(count, sizeof(Run), "selection scratch size overflow"));
    result->items.reserve(static_cast<size_t>(count));
    auto append = [&](const Run& run) {
        if (result->items.size() == count) throw Error(MA_EBACKEND, "selection generator is not repeatable");
        result->items.push_back(run);
    };
    Coalescer filling(append);
    generate(filling);
    filling.flush();
    if (result->items.size() != count) throw Error(MA_EBACKEND, "selection generator is not repeatable");
    return result;
}
// The generator runs twice, counting then filling, and must be repeatable.
// Validation errors therefore surface before scratch or output is reserved.
template<class Generate> RunsPtr collect(ma_context* context, Generate&& generate) {
    uint64_t count = 0;
    auto counter = [&](const Run&) { ++count; };
    Coalescer counting(counter);
    generate(counting);
    counting.flush();
    return collect_counted(context, count, generate);
}

const uint8_t* buffer_data(ma_context* context, const ArrayData& array, size_t index) {
    if (index >= array.buffers.size() || !array.buffers[index]) return nullptr;
    return read(array.buffers[index].get(), context).data;
}
// Not for the Null layout, whose rows are null without a validity bitmap.
struct Rows {
    const uint8_t* validity = nullptr; // NULL when every row is valid
    const uint8_t* values = nullptr;   // fixed payload, Boolean bits or offsets
    const uint8_t* data = nullptr;     // variable-width bytes
    bool valid(uint64_t row) const { return !validity || cpu::bit(validity, row); }
};
Rows rows_of(ma_context* context, const ArrayData& array) {
    Rows result{buffer_data(context, array, 0), buffer_data(context, array, 1), buffer_data(context, array, 2)};
    const auto kind = array.schema->layout.kind;
    if ((kind == LayoutKind::Binary || kind == LayoutKind::List) && !result.values)
        throw Error(MA_EBACKEND, "internal variable-width array has no offsets");
    return result;
}
uint64_t offset_at(const uint8_t* offsets, uint64_t row, uint32_t width) {
    if (width == 4) {
        int32_t value;
        std::memcpy(&value, offsets + row * 4, 4);
        return static_cast<uint64_t>(value);
    }
    int64_t value;
    std::memcpy(&value, offsets + row * 8, 8);
    return static_cast<uint64_t>(value);
}
void write_offset(uint8_t* offsets, uint64_t row, uint32_t width, uint64_t value) {
    if (width == 4) {
        const auto small = static_cast<int32_t>(value);
        std::memcpy(offsets + row * 4, &small, 4);
    } else {
        const auto large = static_cast<int64_t>(value);
        std::memcpy(offsets + row * 8, &large, 8);
    }
}

// Logical rows split across ordered arrays; a single column is one chunk.
struct Chunks {
    const std::shared_ptr<const ArrayData>* data;
    const int64_t* offsets; // count + 1 cumulative row offsets
    size_t count;
    uint64_t rows() const { return static_cast<uint64_t>(offsets[count]); }
    size_t find(uint64_t row) const { // requires row < rows(); skips empty chunks
        const auto* next = std::upper_bound(offsets, offsets + count + 1, static_cast<int64_t>(row));
        return static_cast<size_t>(next - offsets - 1);
    }
};
Chunks chunks_of(const ChunkedView& view) {
    return {view.chunks->data(), view.offsets->data(), view.chunks->size()};
}
struct SingleChunk {
    std::shared_ptr<const ArrayData> data;
    int64_t offsets[2];
    explicit SingleChunk(std::shared_ptr<const ArrayData> value)
        : data(std::move(value)), offsets{0, data->length} {}
    Chunks chunks() const { return {&data, offsets, 1}; }
};

// One source array of a node, its buffers resolved once.
struct Part {
    const ArrayData* array;
    Rows rows;
};
// A node's chunks as one contiguous source: fixed-width values or Boolean
// bits, and validity bits when any chunk has a bitmap. Row r of the copy is
// logical row r of the chunks.
struct Flat {
    Reservation charge;
    std::unique_ptr<uint8_t[]> values, validity;
    Part part{};
};

// The logical rows of chunks with a chunk lookup for rows in any order: a
// directory of equal row buckets holds the chunk of each bucket's first row,
// and a lookup steps forward past the chunk starts inside its bucket. Up to
// 1024 chunks there are at least 64 buckets per chunk, so few buckets hold a
// start; with more, a lookup may step up to 8 starts, then binary-search.
class Space {
public:
    explicit Space(const Chunks& chunks) : chunks_(chunks) {
        for (size_t chunk = 0; chunk < chunks.count; ++chunk) nonempty_ += chunks.offsets[chunk + 1] > chunks.offsets[chunk];
        const uint64_t rows = chunks.rows();
        if (chunks.count < 2 || !rows) return;
        const uint64_t buckets = std::clamp<uint64_t>(uint64_t{64} * std::bit_ceil(chunks.count), 4096, uint64_t{1} << 16);
        while (((rows - 1) >> shift_) >= buckets) ++shift_;
        directory_.resize(static_cast<size_t>(((rows - 1) >> shift_) + 1));
        size_t chunk = 0;
        for (size_t bucket = 0; bucket < directory_.size(); ++bucket) {
            const uint64_t first = static_cast<uint64_t>(bucket) << shift_;
            while (static_cast<uint64_t>(chunks.offsets[chunk + 1]) <= first) ++chunk;
            directory_[bucket] = static_cast<uint32_t>(chunk);
        }
    }
    const Chunks& chunks() const { return chunks_; }
    size_t nonempty() const { return nonempty_; }
    // Contiguous copies of node sources by node path, built by dense takes
    // and shared by every tree over these chunks.
    mutable std::map<std::vector<size_t>, std::unique_ptr<Flat>> flats;
    // The same chunk as Chunks::find, for row < rows().
    [[gnu::always_inline]] size_t find(uint64_t row) const {
        if (chunks_.count == 1) return 0;
        size_t chunk = directory_[static_cast<size_t>(row >> shift_)];
        for (int step = 0; static_cast<uint64_t>(chunks_.offsets[chunk + 1]) <= row; ++step) {
            if (step == 8) return search(row); // many chunk starts in one bucket
            ++chunk;
        }
        return chunk;
    }
private:
    [[gnu::noinline]] size_t search(uint64_t row) const { return chunks_.find(row); }
    Chunks chunks_;
    size_t nonempty_ = 0;
    unsigned shift_ = 0;
    std::vector<uint32_t> directory_; // chunk counts are at most MA_ARROW_MAX_CHUNKS
};

// One pick per output row: a logical row of a space, or a null row. Takes read
// 64-bit indices in place; narrower indices are widened, and sparse filter
// rows generated, into charged scratch.
struct Picks {
    Reservation charge;
    std::unique_ptr<uint64_t[]> storage;
    std::unique_ptr<uint8_t[]> validity_storage;
    const uint8_t* rows = nullptr;     // count little-endian uint64 rows; unspecified at null picks
    const uint8_t* validity = nullptr; // NULL when no pick is null
    uint64_t count = 0;
    const Space* space = nullptr;
    mutable std::shared_ptr<const Runs> runs; // as runs, for variable-width nodes; built once
    // The chunk of each valid pick, located once per tree when a space has up
    // to 65536 chunks (1 or 2 bytes per pick); nodes then skip their lookups.
    mutable Reservation chunk_charge;
    mutable std::unique_ptr<uint8_t[]> chunk_ids;
    mutable unsigned chunk_width = 0;
    uint64_t row(uint64_t index) const {
        uint64_t value;
        std::memcpy(&value, rows + index * 8, 8);
        return value;
    }
    bool valid(uint64_t index) const { return !validity || cpu::bit(validity, index); }
};
using PicksPtr = std::shared_ptr<const Picks>;

// The same rows as runs of root arrays: what variable-width layouts gather.
RunsPtr runs_of(ma_context* context, const Picks& picks) {
    if (picks.runs) return picks.runs;
    const auto& chunks = picks.space->chunks();
    picks.runs = collect(context, [&](auto& sink) {
        for (uint64_t index = 0; index < picks.count; ++index) {
            if (!picks.valid(index)) {
                sink.push(nullptr, 0, 1);
                continue;
            }
            const uint64_t row = picks.row(index);
            const size_t chunk = picks.space->find(row);
            sink.push(chunks.data[chunk].get(), row - static_cast<uint64_t>(chunks.offsets[chunk]), 1);
        }
    });
    return picks.runs;
}

// Struct children select exactly their parent's rows. They share its picks or
// runs and follow child indices rather than copying the selection per field.
struct Selection {
    RunsPtr runs;   // ordered runs of root arrays, or
    PicksPtr picks; // one pick per output row
    std::vector<size_t> projection;
};
const ArrayData* project(const ArrayData* root, const std::vector<size_t>& projection) {
    for (const auto index : projection) root = root->children[index].get();
    return root;
}

Part resolve(ma_context* context, const ArrayData* root, const std::vector<size_t>& projection, bool payload) {
    const auto* array = project(root, projection);
    Part result{array, rows_of(context, *array)};
    if (payload && array->length && !result.rows.values)
        throw Error(MA_EBACKEND, "internal nonempty array has no values buffer");
    return result;
}
// A node's sources for picks, by chunk position. With few chunks relative to
// the picks, every chunk is resolved up front into a table; otherwise each
// resolves on first use into a map, so unreferenced chunks cost nothing.
bool few_chunks(const Picks& picks) {
    return picks.space->chunks().count <= std::max<uint64_t>(64, picks.count);
}
class PickParts {
public:
    PickParts(ma_context* context, const Selection& selection, bool payload)
        : context_(context), selection_(selection), payload_(payload), dense_(few_chunks(*selection.picks)) {
        if (!dense_) return;
        const size_t count = selection.picks->space->chunks().count;
        parts_.reserve(count);
        for (size_t index = 0; index < count; ++index) parts_.push_back(resolve_chunk(index));
    }
    const Part& chunk(size_t index) { return dense_ ? parts_[index] : sparse(index); }
    // The up-front table, for loops that index it directly; NULL when sparse.
    const Part* table() const { return dense_ ? parts_.data() : nullptr; }
    // Gathers read a contiguous copy of the chunks instead, when set.
    void use_flat(const Part* flat) { flat_ = flat; }
    const Part* flat() const { return flat_; }
    // No source has a validity bitmap: known for the up-front table only.
    bool all_valid() const {
        if (flat_) return !flat_->rows.validity;
        return dense_ && std::none_of(parts_.begin(), parts_.end(), [](const Part& part) { return part.rows.validity; });
    }
private:
    [[gnu::noinline]] const Part& sparse(size_t index) {
        auto [entry, inserted] = sparse_.try_emplace(index);
        if (inserted) entry->second = resolve_chunk(index);
        return entry->second;
    }
    Part resolve_chunk(size_t index) const {
        return resolve(context_, selection_.picks->space->chunks().data[index].get(), selection_.projection, payload_);
    }
    ma_context* context_;
    const Selection& selection_;
    bool payload_, dense_;
    std::vector<Part> parts_;
    std::unordered_map<size_t, Part> sparse_;
    const Part* flat_ = nullptr;
};
// A node's sources for runs, by root array; NULL for null runs.
class RunParts {
public:
    RunParts(ma_context* context, const Selection& selection, bool payload)
        : context_(context), selection_(selection), payload_(payload) {}
    const Part* operator()(const ArrayData* root) {
        if (!root) return nullptr;
        if (root == last_root_) return last_;
        auto [entry, inserted] = parts_.try_emplace(root);
        if (inserted) entry->second = resolve(context_, root, selection_.projection, payload_);
        last_root_ = root;
        last_ = &entry->second;
        return last_;
    }
private:
    ma_context* context_;
    const Selection& selection_;
    bool payload_;
    std::unordered_map<const ArrayData*, Part> parts_;
    const ArrayData* last_root_ = nullptr;
    const Part* last_ = nullptr;
};

// Locates the chunk of every valid pick once, for spaces of 2 to 65536 chunks.
void locate(ma_context* context, const Picks& picks) {
    const size_t count = picks.space->chunks().count;
    if (picks.chunk_width || count < 2 || count > 65536) return;
    const unsigned width = count <= 256 ? 1 : 2;
    picks.chunk_charge = reserve(context, multiply(picks.count, width, "selection scratch size overflow"));
    picks.chunk_ids = std::make_unique_for_overwrite<uint8_t[]>(static_cast<size_t>(picks.count * width));
    for (uint64_t index = 0; index < picks.count; ++index) {
        const auto chunk = picks.valid(index) ? static_cast<uint16_t>(picks.space->find(picks.row(index))) : uint16_t{0};
        if (width == 1) picks.chunk_ids[index] = static_cast<uint8_t>(chunk);
        else std::memcpy(picks.chunk_ids.get() + index * 2, &chunk, 2);
    }
    picks.chunk_width = width;
}
// Calls visit(index, part, local) for every pick in order; part is NULL for a
// null pick. Specialized on null picks and on chunk lookup: one chunk, chunk
// ids of Width bytes, or a search (Width 0).
template<bool Nulls, bool Multi, unsigned Width, unsigned Prefetch, class Visit>
void pick_loop(const Picks& picks, PickParts& parts, Visit& visit) {
    const auto& chunks = picks.space->chunks();
    const Part* single = Multi ? nullptr : parts.flat() ? parts.flat() : &parts.chunk(0);
    const Part* table = parts.table();
    auto part_of = [&](size_t chunk) -> const Part& { return table ? table[chunk] : parts.chunk(chunk); };
    constexpr uint64_t ahead = 32;
    for (uint64_t index = 0; index < picks.count; ++index) {
        // Random gathers are latency bound: start the load `ahead` picks early.
        if constexpr (Prefetch != 0 && (!Multi || Width != 0)) {
            if (index + ahead < picks.count && (!Nulls || picks.valid(index + ahead))) {
            const uint64_t row = picks.row(index + ahead);
            if constexpr (!Multi) {
                __builtin_prefetch(single->rows.values + row * Prefetch);
            } else if constexpr (Width != 0) {
                size_t chunk;
                if constexpr (Width == 1) {
                    chunk = picks.chunk_ids[index + ahead];
                } else {
                    uint16_t id;
                    std::memcpy(&id, picks.chunk_ids.get() + (index + ahead) * 2, 2);
                    chunk = id;
                }
                __builtin_prefetch(part_of(chunk).rows.values +
                                   (row - static_cast<uint64_t>(chunks.offsets[chunk])) * Prefetch);
            }
            }
        }
        if (Nulls && !picks.valid(index)) {
            visit(index, static_cast<const Part*>(nullptr), uint64_t{0});
            continue;
        }
        const uint64_t row = picks.row(index);
        if constexpr (Multi) {
            size_t chunk;
            if constexpr (Width == 1) {
                chunk = picks.chunk_ids[index];
            } else if constexpr (Width == 2) {
                uint16_t id;
                std::memcpy(&id, picks.chunk_ids.get() + index * 2, 2);
                chunk = id;
            } else {
                chunk = picks.space->find(row);
            }
            visit(index, &part_of(chunk), row - static_cast<uint64_t>(chunks.offsets[chunk]));
        } else {
            visit(index, single, row);
        }
    }
}
template<bool Nulls, unsigned Prefetch, class Visit> void pick_forms(const Picks& picks, PickParts& parts, Visit& visit) {
    if (picks.space->chunks().count == 1 || parts.flat()) pick_loop<Nulls, false, 0, Prefetch>(picks, parts, visit);
    else if (picks.chunk_width == 1) pick_loop<Nulls, true, 1, Prefetch>(picks, parts, visit);
    else if (picks.chunk_width == 2) pick_loop<Nulls, true, 2, Prefetch>(picks, parts, visit);
    else pick_loop<Nulls, true, 0, Prefetch>(picks, parts, visit);
}
// Prefetch: the byte width of values to prefetch for each pick, or 0.
template<unsigned Prefetch = 0, class Visit> void each_pick(const Picks& picks, PickParts& parts, Visit&& visit) {
    if (picks.validity) pick_forms<true, Prefetch>(picks, parts, visit);
    else pick_forms<false, Prefetch>(picks, parts, visit);
}

struct Node {
    std::shared_ptr<const Schema> schema;
    Selection selection;
    std::unique_ptr<PickParts> pick_parts; // sources, by selection form
    std::unique_ptr<RunParts> run_parts;
    Reservation valid_charge;              // picks: output validity words, kept while nulls > 0
    std::unique_ptr<uint64_t[]> valid_words;
    uint64_t length = 0, nulls = 0;
    std::vector<uint64_t> bytes; // logical size per Arrow buffer slot; zero is a NULL slot
    std::vector<std::unique_ptr<Node>> children;
    std::shared_ptr<const ArrayData> dictionary; // retained from an input
    std::unique_ptr<Node> empty_dictionary;      // only when no input supplies one
    uint64_t copied = 0, allocated = 0, retained = 0, empty_arrays = 0;
};

// Conservative dictionary compatibility: same normalized tree, byte for byte.
// Logically equal dictionaries with different null-slot bytes do not qualify.
bool identical(ma_context* context, const ArrayData& left, const ArrayData& right) {
    if (&left == &right) return true;
    if (left.schema->layout != right.schema->layout || left.length != right.length ||
        left.null_count != right.null_count || left.buffers.size() != right.buffers.size() ||
        left.children.size() != right.children.size() ||
        static_cast<bool>(left.dictionary) != static_cast<bool>(right.dictionary))
        return false;
    for (size_t index = 0; index < left.buffers.size(); ++index) {
        if (static_cast<bool>(left.buffers[index]) != static_cast<bool>(right.buffers[index])) return false;
        if (!left.buffers[index]) continue;
        const auto a = read(left.buffers[index].get(), context);
        const auto b = read(right.buffers[index].get(), context);
        if (a.size != b.size || (a.size && std::memcmp(a.data, b.data, static_cast<size_t>(a.size))))
            return false;
    }
    for (size_t index = 0; index < left.children.size(); ++index)
        if (!identical(context, *left.children[index], *right.children[index])) return false;
    return !left.dictionary || identical(context, *left.dictionary, *right.dictionary);
}

bool has_payload(const Layout& layout) {
    return layout.kind == LayoutKind::Boolean || (layout.kind == LayoutKind::Fixed && layout.byte_width);
}

class Planner {
public:
    explicit Planner(ma_context* context) : context_(context) {}
    // fallback has the same schema node; it only supplies an unreferenced dictionary.
    std::unique_ptr<Node> plan(std::shared_ptr<const Schema> schema, Selection selection,
                               const ArrayData* fallback) {
        auto node = std::make_unique<Node>();
        node->schema = std::move(schema);
        const auto& layout = node->schema->layout;
        // Variable-width layouts gather runs; picks become runs once per selection.
        if (selection.picks && (layout.kind == LayoutKind::Binary || layout.kind == LayoutKind::List ||
                                layout.kind == LayoutKind::FixedList)) {
            selection.runs = runs_of(context_, *selection.picks);
            selection.picks.reset();
        }
        node->selection = std::move(selection);
        if (node->selection.picks) count_picks(*node);
        else count_runs(*node);
        if (node->length > max_rows) throw Error(MA_EOVERFLOW, "selection output exceeds int64 rows");
        const uint64_t validity =
            layout.kind != LayoutKind::Null && node->nulls ? cpu::bitmap_bytes(node->length) : 0;
        switch (layout.kind) {
        case LayoutKind::Null: break;
        case LayoutKind::Boolean: node->bytes = {validity, cpu::bitmap_bytes(node->length)}; break;
        case LayoutKind::Fixed:
            node->bytes = {validity, multiply(node->length, layout.byte_width, "fixed-width output size overflow")};
            break;
        case LayoutKind::Binary:
        case LayoutKind::List:
            node->bytes = {validity};
            plan_segments(*node, fallback);
            break;
        case LayoutKind::FixedList: {
            node->bytes = {validity};
            const auto size = static_cast<uint64_t>(layout.list_size);
            if (multiply(node->length, size, "fixed-size list child row overflow") > max_rows)
                throw Error(MA_EOVERFLOW, "fixed-size list child rows exceed int64");
            auto& parts = *node->run_parts;
            auto runs = collect(context_, [&](auto& sink) {
                for (const auto& run : node->selection.runs->items) {
                    const auto* part = parts(run.source);
                    sink.push(part ? part->array->children[0].get() : nullptr,
                              multiply(run.start, size, "fixed-size list child offset overflow"),
                              run.length * size);
                }
            });
            node->children.push_back(plan(node->schema->children[0], {std::move(runs), nullptr, {}},
                                          fallback ? fallback->children[0].get() : nullptr));
            break;
        }
        case LayoutKind::Struct:
            node->bytes = {validity};
            for (size_t index = 0; index < node->schema->children.size(); ++index) {
                Selection child{node->selection.runs, node->selection.picks, node->selection.projection};
                child.projection.push_back(index);
                node->children.push_back(plan(node->schema->children[index], std::move(child),
                                              fallback ? fallback->children[index].get() : nullptr));
            }
            break;
        }
        if (node->schema->dictionary) plan_dictionary(*node, fallback);

        for (const auto bytes : node->bytes) {
            if (!bytes) continue;
            node->copied = add(node->copied, bytes, "selection copied byte overflow");
            node->allocated = add(node->allocated, padded_capacity(bytes, context_), "selection capacity overflow");
        }
        node->empty_arrays = node->length == 0;
        auto accumulate = [&](const Node& child) {
            node->copied = add(node->copied, child.copied, "selection copied byte overflow");
            node->allocated = add(node->allocated, child.allocated, "selection capacity overflow");
            node->retained = add(node->retained, child.retained, "selection capacity overflow");
            node->empty_arrays = add(node->empty_arrays, child.empty_arrays, "selection node count overflow");
        };
        for (const auto& child : node->children) accumulate(*child);
        if (node->empty_dictionary) accumulate(*node->empty_dictionary);
        if (node->dictionary)
            node->retained = add(node->retained, node->dictionary->owned_capacity_bytes, "selection capacity overflow");
        return node;
    }

private:
    void count_picks(Node& node) {
        const auto& picks = *node.selection.picks;
        node.length = picks.count;
        if (node.schema->layout.kind == LayoutKind::Null) {
            node.nulls = node.length;
            return;
        }
        node.pick_parts = std::make_unique<PickParts>(context_, node.selection, has_payload(node.schema->layout));
        if (const Part* flat = flatten(node)) node.pick_parts->use_flat(flat);
        else locate(context_, picks);
        if (!picks.validity && node.pick_parts->all_valid()) return; // no row can be null
        // The output validity is gathered once here: its popcount gives the
        // nulls, and the fill copies it rather than reading sources again.
        const uint64_t words = picks.count / 64 + (picks.count % 64 != 0);
        node.valid_charge = reserve(context_, multiply(words, sizeof(uint64_t), "selection scratch size overflow"));
        node.valid_words = std::make_unique_for_overwrite<uint64_t[]>(static_cast<size_t>(words));
        uint64_t* out = node.valid_words.get();
        uint64_t word = 0, valid = 0;
        each_pick(picks, *node.pick_parts, [&](uint64_t index, const Part* part, uint64_t local) {
            word |= static_cast<uint64_t>(part && part->rows.valid(local)) << (index % 64);
            if (index % 64 == 63) {
                valid += static_cast<uint64_t>(std::popcount(word));
                *out++ = word;
                word = 0;
            }
        });
        if (picks.count % 64) {
            valid += static_cast<uint64_t>(std::popcount(word));
            *out = word;
        }
        node.nulls = picks.count - valid;
        if (!node.nulls) {
            node.valid_words.reset();
            node.valid_charge = Reservation{};
        }
    }
    // A take of at least a quarter as many rows as several chunks hold gathers
    // from a contiguous copy of each node's chunks, as PyArrow does: copying
    // costs less than locating every pick's chunk. The copy is built once per
    // column and node path, held as scratch for the rest of the call.
    const Part* flatten(const Node& node) {
        const auto& picks = *node.selection.picks;
        const auto& chunks = picks.space->chunks();
        const Part* table = node.pick_parts->table();
        if (chunks.count < 2 || !table || !chunks.rows()) return nullptr;
        auto& flat = picks.space->flats[node.selection.projection];
        if (flat) return &flat->part;
        if (picks.count < chunks.rows() / 4) return nullptr;
        const auto& layout = node.schema->layout;
        const uint64_t rows = chunks.rows();
        const bool nulls = std::any_of(table, table + chunks.count, [](const Part& part) { return part.rows.validity; });
        const uint64_t value_bytes = layout.kind == LayoutKind::Fixed
                                         ? multiply(rows, layout.byte_width, "selection scratch size overflow")
                                         : layout.kind == LayoutKind::Boolean ? cpu::bitmap_bytes(rows) : 0;
        const uint64_t valid_bytes = nulls ? cpu::bitmap_bytes(rows) : 0;
        auto copy = std::make_unique<Flat>();
        copy->charge = reserve(context_, add(value_bytes, valid_bytes, "selection scratch size overflow"));
        if (value_bytes) copy->values = std::make_unique_for_overwrite<uint8_t[]>(static_cast<size_t>(value_bytes));
        if (valid_bytes) copy->validity = std::make_unique_for_overwrite<uint8_t[]>(static_cast<size_t>(valid_bytes));
        cpu::BitWriter bits(copy->values.get()), valid(copy->validity.get());
        for (size_t chunk = 0; chunk < chunks.count; ++chunk) {
            const auto first = static_cast<uint64_t>(chunks.offsets[chunk]);
            const auto length = static_cast<uint64_t>(chunks.offsets[chunk + 1]) - first;
            if (!length) continue;
            const Rows& source = table[chunk].rows;
            if (layout.kind == LayoutKind::Fixed && value_bytes)
                std::memcpy(copy->values.get() + first * layout.byte_width, source.values,
                            static_cast<size_t>(length * layout.byte_width));
            else if (layout.kind == LayoutKind::Boolean)
                bits.copy(source.values, 0, length);
            if (!nulls) continue;
            if (source.validity) valid.copy(source.validity, 0, length);
            else valid.fill(true, length);
        }
        if (layout.kind == LayoutKind::Boolean) bits.finish();
        if (nulls) valid.finish();
        copy->part = {nullptr, Rows{copy->validity.get(), copy->values.get(), nullptr}};
        flat = std::move(copy);
        return &flat->part;
    }
    void count_runs(Node& node) {
        const bool null_layout = node.schema->layout.kind == LayoutKind::Null;
        node.run_parts = std::make_unique<RunParts>(context_, node.selection, has_payload(node.schema->layout));
        for (const auto& run : node.selection.runs->items) {
            node.length = add(node.length, run.length, "selection row count overflow");
            const auto* part = (*node.run_parts)(run.source);
            if (part && add(run.start, run.length, "selection row range overflow") >
                            static_cast<uint64_t>(part->array->length))
                throw Error(MA_EBACKEND, "internal selection exceeds its source array");
            if (!part || null_layout) node.nulls += run.length;
            else if (part->rows.validity)
                node.nulls += run.length - cpu::count_set(part->rows.validity, run.start, run.length);
        }
    }
    // Binary bytes or list children of each selected valid row, in output order.
    // Null rows, from the selection or the source, become empty segments.
    template<class Visit> void segments(const Node& node, Visit&& visit) {
        const uint32_t width = node.schema->layout.offset_width;
        for (const auto& run : node.selection.runs->items) {
            const auto* part = (*node.run_parts)(run.source);
            if (!part) continue;
            const auto& rows = part->rows;
            if (!rows.validity) {
                const auto begin = offset_at(rows.values, run.start, width);
                visit(*part->array, begin, offset_at(rows.values, run.start + run.length, width) - begin);
                continue;
            }
            for (uint64_t row = run.start; row < run.start + run.length; ++row) {
                if (!rows.valid(row)) continue;
                const auto begin = offset_at(rows.values, row, width);
                visit(*part->array, begin, offset_at(rows.values, row + 1, width) - begin);
            }
        }
    }
    void plan_segments(Node& node, const ArrayData* fallback) {
        const auto& layout = node.schema->layout;
        uint64_t total = 0;
        segments(node, [&](const ArrayData&, uint64_t, uint64_t length) {
            total = add(total, length, "selected segment size overflow");
        });
        if (layout.offset_width == 4 && total > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
            throw Error(MA_EOVERFLOW, "selected values exceed 32-bit Arrow offsets");
        if (total > max_rows) throw Error(MA_EOVERFLOW, "selected values exceed 64-bit Arrow offsets");
        node.bytes.push_back(multiply(add(node.length, 1, "offset count overflow"), layout.offset_width,
                                      "offset buffer size overflow"));
        if (layout.kind == LayoutKind::Binary) {
            node.bytes.push_back(total);
            return;
        }
        auto runs = collect(context_, [&](auto& sink) {
            segments(node, [&](const ArrayData& source, uint64_t begin, uint64_t length) {
                sink.push(source.children[0].get(), begin, length);
            });
        });
        node.children.push_back(plan(node.schema->children[0], {std::move(runs), nullptr, {}},
                                     fallback ? fallback->children[0].get() : nullptr));
    }
    // The first referenced source's dictionary, in output order; every other
    // distinct dictionary must be byte-identical to it.
    void plan_dictionary(Node& node, const ArrayData* fallback) {
        std::unordered_set<const ArrayData*> checked;
        auto check = [&](const ArrayData& source) {
            if (!source.dictionary) throw Error(MA_EBACKEND, "internal dictionary array has no dictionary");
            if (!checked.insert(source.dictionary.get()).second) return;
            if (!node.dictionary) node.dictionary = source.dictionary;
            else if (!identical(context_, *node.dictionary, *source.dictionary))
                throw Error(MA_ENOTSUP, "selected rows use different dictionaries; unify them explicitly first");
        };
        if (const auto* picks = node.selection.picks.get()) {
            // Each chunk counts once, at its first pick; stop once every
            // nonempty chunk has.
            std::vector<bool> dense(few_chunks(*picks) ? picks->space->chunks().count : 0);
            std::unordered_set<size_t> sparse;
            size_t unseen = picks->space->nonempty();
            for (uint64_t index = 0; index < picks->count && unseen; ++index) {
                if (!picks->valid(index)) continue;
                const size_t chunk = picks->space->find(picks->row(index));
                if (dense.empty() ? !sparse.insert(chunk).second : dense[chunk]) continue;
                if (!dense.empty()) dense[chunk] = true;
                --unseen;
                check(*node.pick_parts->chunk(chunk).array);
            }
        } else {
            for (const auto& run : node.selection.runs->items)
                if (const auto* part = (*node.run_parts)(run.source)) check(*part->array);
        }
        if (!node.dictionary && fallback) node.dictionary = fallback->dictionary;
        if (!node.dictionary)
            node.empty_dictionary = plan(node.schema->dictionary, {std::make_shared<Runs>(), nullptr, {}}, nullptr);
    }

    ma_context* context_;
};

bool word_bit(const uint64_t* words, uint64_t index) { return ((words[index / 64] >> (index % 64)) & 1) != 0; }
// Fixed-width values of the picks, a typed element at a time, prefetched
// ahead. Null rows, as the planned validity words say, are zero.
template<class T> void gather_fixed(const Picks& picks, PickParts& parts, const uint64_t* valid, uint8_t* values) {
    auto gather = [&](uint64_t index, const Part* part, uint64_t local) {
        T value{};
        if (part) std::memcpy(&value, part->rows.values + local * sizeof(T), sizeof(T));
        if (valid && !word_bit(valid, index)) value = T{};
        std::memcpy(values + index * sizeof(T), &value, sizeof(T));
    };
    each_pick<sizeof(T)>(picks, parts, gather);
}
struct Wide {
    uint64_t low, high;
};

class Materializer {
public:
    Materializer(ma_context* context, Reservation& reservation) : context_(context), reservation_(reservation) {}
    std::shared_ptr<const ArrayData> build(const Node& node) {
        const auto kind = node.schema->layout.kind;
        std::vector<BufferPtr> outputs(node.bytes.size());
        for (size_t index = 0; index < node.bytes.size(); ++index) {
            if (!node.bytes[index]) continue;
            // Bitmaps and fixed values are written in full; offsets and data
            // rely on zeroed memory for their first offset and empty segments.
            const bool written = index == 0 || kind == LayoutKind::Boolean || kind == LayoutKind::Fixed;
            outputs[index] = allocate_reserved(context_, reservation_, node.bytes[index],
                                               written ? Fill::unfilled : Fill::zero);
        }
        auto data = [&](size_t index) -> uint8_t* {
            return index < outputs.size() && outputs[index] ? mutable_data(outputs[index].get()) : nullptr;
        };
        if (data(0)) validity(node, data(0));
        switch (kind) {
        case LayoutKind::Boolean: boolean(node, data(1)); break;
        case LayoutKind::Fixed: fixed(node, data(1)); break;
        case LayoutKind::Binary: segments(node, data(1), data(2)); break;
        case LayoutKind::List: segments(node, data(1), nullptr); break;
        default: break;
        }
        auto result = std::make_shared<ArrayData>();
        result->schema = node.schema;
        result->length = static_cast<int64_t>(node.length);
        result->null_count = static_cast<int64_t>(node.nulls);
        result->copied_bytes = node.copied;
        result->owned_capacity_bytes = add(node.allocated, node.retained, "selection capacity overflow");
        result->normalized_empty_arrays = node.empty_arrays;
        result->buffers.reserve(outputs.size());
        for (auto& output : outputs) result->buffers.emplace_back(std::move(output));
        for (const auto& child : node.children) result->children.push_back(build(*child));
        if (node.dictionary) result->dictionary = node.dictionary;
        else if (node.empty_dictionary) result->dictionary = build(*node.empty_dictionary);
        return result;
    }

private:
    void validity(const Node& node, uint8_t* bitmap) {
        if (node.selection.picks) { // planned words: bits past the last row are zero
            std::memcpy(bitmap, node.valid_words.get(), static_cast<size_t>(cpu::bitmap_bytes(node.length)));
            return;
        }
        cpu::BitWriter writer(bitmap);
        for (const auto& run : node.selection.runs->items) {
            const auto* part = (*node.run_parts)(run.source);
            if (part && part->rows.validity) writer.copy(part->rows.validity, run.start, run.length);
            else writer.fill(part != nullptr, run.length);
        }
        writer.finish();
    }
    // Each output null slot has a zero value bit; unused bitmap bits are zero.
    void boolean(const Node& node, uint8_t* values) {
        if (!values) return;
        if (const auto* picks = node.selection.picks.get()) {
            cpu::BitWriter writer(values);
            const uint64_t* valid = node.valid_words.get();
            uint64_t word = 0;
            auto flush = [&](uint64_t index, unsigned count) {
                writer.append(valid ? word & valid[index / 64] : word, count);
                word = 0;
            };
            each_pick(*picks, *node.pick_parts, [&](uint64_t index, const Part* part, uint64_t local) {
                word |= static_cast<uint64_t>(part && cpu::bit(part->rows.values, local)) << (index % 64);
                if (index % 64 == 63) flush(index, 64);
            });
            if (picks->count % 64) flush(picks->count - 1, static_cast<unsigned>(picks->count % 64));
            writer.finish();
            return;
        }
        cpu::BitWriter writer(values);
        for (const auto& run : node.selection.runs->items) {
            const auto* part = (*node.run_parts)(run.source);
            if (!part) {
                writer.fill(false, run.length);
                continue;
            }
            for (uint64_t index = 0; index < run.length; index += 64) {
                const auto count = static_cast<unsigned>(std::min<uint64_t>(64, run.length - index));
                uint64_t bits = cpu::load_bits(part->rows.values, run.start + index, count);
                if (part->rows.validity) bits &= cpu::load_bits(part->rows.validity, run.start + index, count);
                writer.append(bits, count);
            }
        }
        writer.finish();
    }
    // Each output null slot has a zero payload, whatever its source slot held.
    void fixed(const Node& node, uint8_t* values) {
        if (!values) return;
        const uint64_t width = node.schema->layout.byte_width;
        if (const auto* picks = node.selection.picks.get()) {
            auto& parts = *node.pick_parts;
            const uint64_t* valid = node.valid_words.get();
            switch (width) {
            case 1: gather_fixed<uint8_t>(*picks, parts, valid, values); break;
            case 2: gather_fixed<uint16_t>(*picks, parts, valid, values); break;
            case 4: gather_fixed<uint32_t>(*picks, parts, valid, values); break;
            case 8: gather_fixed<uint64_t>(*picks, parts, valid, values); break;
            case 16: gather_fixed<Wide>(*picks, parts, valid, values); break;
            default:
                each_pick(*picks, parts, [&](uint64_t index, const Part* part, uint64_t local) {
                    uint8_t* target = values + index * width;
                    if (part && (!valid || word_bit(valid, index)))
                        std::memcpy(target, part->rows.values + local * width, static_cast<size_t>(width));
                    else std::memset(target, 0, static_cast<size_t>(width));
                });
            }
            return;
        }
        uint64_t row = 0;
        for (const auto& run : node.selection.runs->items) {
            uint8_t* target = values + row * width;
            row += run.length;
            const auto* part = (*node.run_parts)(run.source);
            if (!part) {
                std::memset(target, 0, static_cast<size_t>(run.length * width));
                continue;
            }
            std::memcpy(target, part->rows.values + run.start * width, static_cast<size_t>(run.length * width));
            if (!part->rows.validity) continue;
            switch (width) {
            case 1: zero_nulls<uint8_t>(target, part->rows.validity, run.start, run.length); break;
            case 2: zero_nulls<uint16_t>(target, part->rows.validity, run.start, run.length); break;
            case 4: zero_nulls<uint32_t>(target, part->rows.validity, run.start, run.length); break;
            case 8: zero_nulls<uint64_t>(target, part->rows.validity, run.start, run.length); break;
            case 16: zero_nulls<Wide>(target, part->rows.validity, run.start, run.length); break;
            default:
                for (uint64_t index = 0; index < run.length; index += 64) {
                    const auto count = static_cast<unsigned>(std::min<uint64_t>(64, run.length - index));
                    uint64_t missing = ~cpu::load_bits(part->rows.validity, run.start + index, count) & cpu::low_bits(count);
                    for (; missing; missing &= missing - 1)
                        std::memset(target + (index + static_cast<uint64_t>(std::countr_zero(missing))) * width, 0,
                                    static_cast<size_t>(width));
                }
            }
        }
    }
    // Zeroes the copied slots of a run whose source rows are null, a typed
    // store each; whole valid words cost one load and compare.
    template<class T> static void zero_nulls(uint8_t* target, const uint8_t* validity, uint64_t start, uint64_t length) {
        const T zero{};
        for (uint64_t index = 0; index < length; index += 64) {
            const auto count = static_cast<unsigned>(std::min<uint64_t>(64, length - index));
            uint64_t missing = ~cpu::load_bits(validity, start + index, count) & cpu::low_bits(count);
            for (; missing; missing &= missing - 1)
                std::memcpy(target + (index + static_cast<uint64_t>(std::countr_zero(missing))) * sizeof(T), &zero, sizeof(T));
        }
    }
    void segments(const Node& node, uint8_t* offsets, uint8_t* data) {
        const uint32_t width = node.schema->layout.offset_width;
        uint64_t row = 0, end = 0; // offsets[0] is already zero
        auto copy = [&](const Rows& rows, uint64_t begin, uint64_t stop) {
            if (data && stop > begin) std::memcpy(data + end, rows.data + begin, static_cast<size_t>(stop - begin));
            end += stop - begin;
        };
        for (const auto& run : node.selection.runs->items) {
            const auto* part = (*node.run_parts)(run.source);
            if (!part) {
                for (uint64_t index = 0; index < run.length; ++index) write_offset(offsets, ++row, width, end);
                continue;
            }
            const auto& rows = part->rows;
            if (!rows.validity) {
                const auto base = offset_at(rows.values, run.start, width), first = end;
                copy(rows, base, offset_at(rows.values, run.start + run.length, width));
                for (uint64_t index = 1; index <= run.length; ++index)
                    write_offset(offsets, ++row, width, first + offset_at(rows.values, run.start + index, width) - base);
                continue;
            }
            for (uint64_t source_row = run.start; source_row < run.start + run.length; ++source_row) {
                if (rows.valid(source_row))
                    copy(rows, offset_at(rows.values, source_row, width), offset_at(rows.values, source_row + 1, width));
                write_offset(offsets, ++row, width, end);
            }
        }
    }

    ma_context* context_;
    Reservation& reservation_;
};

std::shared_ptr<const ArrayData> gather(ma_context* context, std::shared_ptr<const Schema> schema,
                                        Selection selection, const ArrayData* fallback) {
    Planner planner(context);
    const auto root = planner.plan(std::move(schema), std::move(selection), fallback);
    // Retained dictionaries are already charged through their input allocations.
    auto reservation = reserve(context, root->allocated);
    Materializer materializer(context, reservation);
    return materializer.build(*root);
}
Selection by_runs(RunsPtr runs) { return {std::move(runs), nullptr, {}}; }
Selection by_picks(PicksPtr picks) { return {nullptr, std::move(picks), {}}; }

bool nullable(const Schema& schema) { return (schema.flags & ARROW_FLAG_NULLABLE) != 0; }
// A single array as a one-chunk collection, for routes over chunked views.
class OneChunk {
public:
    explicit OneChunk(std::shared_ptr<const ArrayData> data) : chunks_{std::move(data)}, offsets_{0, chunks_[0]->length} {}
    OneChunk(const OneChunk&) = delete;
    OneChunk& operator=(const OneChunk&) = delete;
    ChunkedView view() const { return {chunks_[0]->schema, &chunks_, &offsets_}; }
private:
    std::vector<std::shared_ptr<const ArrayData>> chunks_;
    std::vector<int64_t> offsets_;
};
void check_indices_schema(const Schema& schema) {
    if (schema.layout.kind != LayoutKind::Fixed || schema.dictionary || schema.format.size() != 1 ||
        std::string_view("cCsSiIlL").find(schema.format[0]) == std::string_view::npos)
        throw Error(MA_EINVAL, "take indices require a non-dictionary integer column");
}
void check_selection_schema(const Schema& schema) {
    if (schema.layout.kind != LayoutKind::Boolean || schema.dictionary)
        throw Error(MA_EINVAL, "filter selection requires a Boolean column");
}
void check_null_selection(uint32_t mode) {
    if (mode != MA_NULL_SELECTION_DROP && mode != MA_NULL_SELECTION_EMIT_NULL)
        throw Error(MA_EINVAL, "invalid null selection behavior");
}

class Indices {
public:
    Indices(ma_context* context, const ArrayData& array) : length_(static_cast<uint64_t>(array.length)) {
        check_indices_schema(*array.schema);
        rows_ = rows_of(context, array);
        width_ = array.schema->layout.byte_width;
        signed_ = array.schema->format[0] >= 'a';
        if (length_ && !rows_.values) throw Error(MA_EBACKEND, "internal index column has no values");
    }
    uint64_t length() const { return length_; }
    // False for a null index. Throws for indices that cannot address total rows.
    bool resolve(uint64_t row, uint64_t total, bool nullable_root, uint64_t& index) const {
        if (!rows_.valid(row)) {
            if (!nullable_root) throw Error(MA_EINVAL, "null take index would add a null to a non-nullable root field");
            return false;
        }
        const auto* bytes = rows_.values + row * width_;
        if (signed_) {
            int64_t value = 0;
            if (width_ == 1) { int8_t item; std::memcpy(&item, bytes, 1); value = item; }
            else if (width_ == 2) { int16_t item; std::memcpy(&item, bytes, 2); value = item; }
            else if (width_ == 4) { int32_t item; std::memcpy(&item, bytes, 4); value = item; }
            else std::memcpy(&value, bytes, 8);
            if (value < 0) throw Error(MA_EINVAL, "take index is negative");
            index = static_cast<uint64_t>(value);
        } else {
            if (width_ == 1) index = bytes[0];
            else if (width_ == 2) { uint16_t item; std::memcpy(&item, bytes, 2); index = item; }
            else if (width_ == 4) { uint32_t item; std::memcpy(&item, bytes, 4); index = item; }
            else std::memcpy(&index, bytes, 8);
        }
        if (index >= total) throw Error(MA_EINVAL, "take index is outside the logical values range");
        return true;
    }
    // Throws what a row-by-row resolve() scan throws first. Blocks of 64 rows
    // are checked branch-free; a failing block is rescanned with resolve().
    void validate(uint64_t total, bool nullable_root) const {
        with_type([&](auto zero) { validate_as<decltype(zero)>(total, nullable_root); });
    }
    // Logical rows of space, after validate(): 64-bit indices are read in
    // place; narrower ones are widened into charged scratch.
    PicksPtr picks(ma_context* context, const Space& space) const {
        auto result = std::make_shared<Picks>();
        result->count = length_;
        result->space = &space;
        result->validity = rows_.validity;
        if (width_ == 8) {
            result->rows = rows_.values; // validated: every valid index is a nonnegative row
            return result;
        }
        result->charge = reserve(context, multiply(length_, sizeof(uint64_t), "selection scratch size overflow"));
        result->storage = std::make_unique_for_overwrite<uint64_t[]>(static_cast<size_t>(length_));
        with_type([&](auto zero) {
            using T = decltype(zero);
            for (uint64_t row = 0; row < length_; ++row) {
                T value;
                std::memcpy(&value, rows_.values + row * sizeof(T), sizeof(T));
                result->storage[row] = static_cast<uint64_t>(value); // null slots are never read
            }
        });
        result->rows = reinterpret_cast<const uint8_t*>(result->storage.get());
        return result;
    }
private:
    template<class Visit> void with_type(Visit&& visit) const {
        switch (width_) {
        case 1: signed_ ? visit(int8_t{}) : visit(uint8_t{}); break;
        case 2: signed_ ? visit(int16_t{}) : visit(uint16_t{}); break;
        case 4: signed_ ? visit(int32_t{}) : visit(uint32_t{}); break;
        default: signed_ ? visit(int64_t{}) : visit(uint64_t{}); break;
        }
    }
    template<class T> void validate_as(uint64_t total, bool nullable_root) const {
        for (uint64_t base = 0; base < length_; base += 64) {
            const auto count = static_cast<unsigned>(std::min<uint64_t>(64, length_ - base));
            const uint64_t all = cpu::low_bits(count);
            const uint64_t valid = rows_.validity ? cpu::load_bits(rows_.validity, base, count) : all;
            uint64_t outside = 0;
            for (unsigned lane = 0; lane < count; ++lane) {
                T value;
                std::memcpy(&value, rows_.values + (base + lane) * sizeof(T), sizeof(T));
                // A negative index widens to at least 2^63, above any row count.
                const auto row = static_cast<uint64_t>(static_cast<std::conditional_t<std::is_signed_v<T>, int64_t, uint64_t>>(value));
                outside |= static_cast<uint64_t>(row >= total) << lane;
            }
            const uint64_t bad = (outside & valid) | (nullable_root ? 0 : ~valid & all);
            if (!bad) continue;
            uint64_t index = 0;
            for (uint64_t row = base; row < base + count; ++row) resolve(row, total, nullable_root, index);
            throw Error(MA_EBACKEND, "internal index validation disagrees with its scan");
        }
    }

    Rows rows_;
    uint64_t length_, width_ = 0;
    bool signed_ = false;
};

// Visits the selection rows [begin, end) in windows of up to 64 rows: the
// chosen rows (true and valid) and, under EMIT_NULL, the emitted null rows, as
// bit masks relative to begin. Fails at the first emitted null for a
// non-nullable root.
template<class Visit> void selection_windows(ma_context* context, const Chunks& selection, uint64_t begin,
                                             uint64_t end, uint32_t mode, bool nullable_root, Visit&& visit) {
    for (uint64_t row = begin; row < end;) {
        const size_t chunk = selection.find(row);
        const auto mask = rows_of(context, *selection.data[chunk]);
        if (!mask.values) throw Error(MA_EBACKEND, "internal Boolean selection has no values");
        const auto first = static_cast<uint64_t>(selection.offsets[chunk]);
        const auto stop = std::min(end, static_cast<uint64_t>(selection.offsets[chunk + 1]));
        while (row < stop) {
            const auto count = static_cast<unsigned>(std::min<uint64_t>(64, stop - row));
            const uint64_t all = cpu::low_bits(count);
            const uint64_t valid = mask.validity ? cpu::load_bits(mask.validity, row - first, count) : all;
            const uint64_t chosen = cpu::load_bits(mask.values, row - first, count) & valid;
            const uint64_t emitted = mode == MA_NULL_SELECTION_EMIT_NULL ? ~valid & all : 0;
            if (emitted && !nullable_root)
                throw Error(MA_EINVAL, "emitted null selection would add a null to a non-nullable root field");
            visit(row - begin, count, chosen, emitted);
            row += count;
        }
    }
}
// Runs of the chosen rows of values and of emitted nulls, in row order.
template<class Sink> void selection_runs(const ArrayData& values, uint64_t base, uint64_t chosen, uint64_t emitted,
                                         Sink& sink) {
    for (uint64_t bits = chosen | emitted; bits;) {
        const auto lane = static_cast<unsigned>(std::countr_zero(bits));
        const bool take = (chosen >> lane) & 1;
        const auto length = static_cast<unsigned>(std::countr_one((take ? chosen : emitted) >> lane));
        if (take) sink.push(&values, base + lane, length);
        else sink.push(nullptr, 0, length);
        bits &= ~(cpu::low_bits(length) << lane);
    }
}
// Rows [begin, begin + values.length) of the logical selection choose rows of
// values: as runs when they coalesce into fewer bytes of scratch than one pick
// per row (runs are estimated from run starts, counting each stretch of
// emitted nulls apart), else as picks. Errors surface in the counting pass,
// before scratch.
Selection filter_selection(ma_context* context, const ArrayData& values, const Space& space, uint64_t begin,
                           const Chunks& selection, uint32_t mode, bool nullable_root) {
    const uint64_t end = begin + static_cast<uint64_t>(values.length);
    uint64_t rows = 0, nulls = 0, runs = 0, last_chosen = 0, last_emitted = 0;
    selection_windows(context, selection, begin, end, mode, nullable_root,
                      [&](uint64_t, unsigned count, uint64_t chosen, uint64_t emitted) {
        rows += static_cast<uint64_t>(std::popcount(chosen | emitted));
        nulls += static_cast<uint64_t>(std::popcount(emitted));
        runs += static_cast<uint64_t>(std::popcount(chosen & ~((chosen << 1) | last_chosen)) +
                                      std::popcount(emitted & ~((emitted << 1) | last_emitted)));
        last_chosen = (chosen >> (count - 1)) & 1;
        last_emitted = (emitted >> (count - 1)) & 1;
    });
    const uint64_t pick_bytes = rows * sizeof(uint64_t) + (nulls ? cpu::bitmap_bytes(rows) : 0);
    if (!rows || pick_bytes >= runs * sizeof(Run)) {
        return by_runs(collect(context, [&](auto& sink) {
            selection_windows(context, selection, begin, end, mode, nullable_root,
                              [&](uint64_t base, unsigned, uint64_t chosen, uint64_t emitted) {
                selection_runs(values, base, chosen, emitted, sink);
            });
        }));
    }
    auto picks = std::make_shared<Picks>();
    picks->charge = reserve(context, pick_bytes);
    picks->storage = std::make_unique_for_overwrite<uint64_t[]>(static_cast<size_t>(rows));
    if (nulls) picks->validity_storage = std::make_unique_for_overwrite<uint8_t[]>(static_cast<size_t>(cpu::bitmap_bytes(rows)));
    picks->count = rows;
    picks->space = &space;
    uint64_t* out = picks->storage.get();
    cpu::BitWriter valid(picks->validity_storage.get());
    selection_windows(context, selection, begin, end, mode, nullable_root,
                      [&](uint64_t base, unsigned, uint64_t chosen, uint64_t emitted) {
        for (uint64_t bits = chosen | emitted; bits; bits &= bits - 1) {
            const auto lane = static_cast<unsigned>(std::countr_zero(bits));
            *out++ = base + lane; // emitted nulls keep a row that is never read
            if (nulls) valid.append((chosen >> lane) & 1, 1);
        }
    });
    if (static_cast<uint64_t>(out - picks->storage.get()) != rows)
        throw Error(MA_EBACKEND, "selection generator is not repeatable");
    if (nulls) {
        valid.finish();
        picks->validity = picks->validity_storage.get();
    }
    picks->rows = reinterpret_cast<const uint8_t*>(picks->storage.get());
    return by_picks(std::move(picks));
}
void validate_indices(ma_context* context, const ChunkedView& indices, uint64_t rows, bool nullable_root) {
    check_indices_schema(*indices.schema);
    for (const auto& chunk : *indices.chunks) Indices(context, *chunk).validate(rows, nullable_root);
}
// Indices are validated first, so a later failure can only be admission or a
// dictionary conflict; earlier unpublished chunks are then released.
ChunkedPtr take_chunked(ma_context* context, const ChunkedView& values, const ChunkedView& indices) {
    const auto rows = chunks_of(values);
    const Space space(rows);
    const ArrayData* fallback = rows.count ? rows.data[0].get() : nullptr;
    std::vector<std::shared_ptr<const ArrayData>> outputs;
    outputs.reserve(indices.chunks->size());
    for (const auto& chunk : *indices.chunks)
        outputs.push_back(gather(context, values.schema, by_picks(Indices(context, *chunk).picks(context, space)), fallback));
    return make_chunked(context, values.schema, std::move(outputs));
}
void validate_selection(const ChunkedView& selection, uint64_t rows, uint32_t mode, bool nullable_root) {
    check_null_selection(mode);
    check_selection_schema(*selection.schema);
    if (static_cast<uint64_t>(selection.offsets->back()) != rows)
        throw Error(MA_EINVAL, "filter selection length differs from values");
    if (mode == MA_NULL_SELECTION_EMIT_NULL && !nullable_root)
        for (const auto& chunk : *selection.chunks)
            if (chunk->null_count)
                throw Error(MA_EINVAL, "emitted null selection would add a null to a non-nullable root field");
}
ChunkedPtr filter_chunked(ma_context* context, const ChunkedView& values, const ChunkedView& selection, uint32_t mode) {
    const auto rows = chunks_of(values), chosen = chunks_of(selection);
    const bool nullable_root = nullable(*values.schema);
    std::vector<std::shared_ptr<const ArrayData>> outputs;
    outputs.reserve(rows.count);
    for (size_t index = 0; index < rows.count; ++index) {
        const auto& chunk = rows.data[index];
        const SingleChunk local(chunk);
        const Space space(local.chunks());
        auto picked = filter_selection(context, *chunk, space, static_cast<uint64_t>(rows.offsets[index]), chosen, mode,
                                       nullable_root);
        outputs.push_back(gather(context, values.schema, std::move(picked), chunk.get()));
    }
    return make_chunked(context, values.schema, std::move(outputs));
}
// Explicit coalescing is a gather of every chunk in order.
std::shared_ptr<const ArrayData> combine(ma_context* context, const ChunkedView& values) {
    const auto rows = chunks_of(values);
    auto runs = collect(context, [&](auto& sink) {
        for (size_t index = 0; index < rows.count; ++index)
            sink.push(rows.data[index].get(), 0, static_cast<uint64_t>(rows.data[index]->length));
    });
    return gather(context, values.schema, by_runs(std::move(runs)), rows.count ? rows.data[0].get() : nullptr);
}
// Table rows have no validity: a selected null becomes a null in every column.
bool every_column_nullable(const TableView& table) {
    return std::all_of(table.columns.begin(), table.columns.end(),
                       [](const ChunkedView& column) { return nullable(*column.schema); });
}
uint64_t selected_rows(ma_context* context, const ArrayData& selection, uint32_t mode) {
    const auto length = static_cast<uint64_t>(selection.length);
    if (!length) return 0;
    const auto mask = rows_of(context, selection);
    if (!mask.values) throw Error(MA_EBACKEND, "internal Boolean selection has no values");
    if (!mask.validity) return cpu::count_set(mask.values, 0, length);
    uint64_t chosen = 0, row = 0;
    for (; length - row >= 8; row += 8)
        chosen += static_cast<uint64_t>(std::popcount(static_cast<uint8_t>(mask.values[row / 8] & mask.validity[row / 8])));
    for (; row < length; ++row) chosen += mask.valid(row) && cpu::bit(mask.values, row);
    const uint64_t nulls = length - cpu::count_set(mask.validity, 0, length);
    return chosen + (mode == MA_NULL_SELECTION_EMIT_NULL ? nulls : 0);
}
} // namespace

namespace ma::detail {
std::shared_ptr<const ArrayData> take_rows(ma_context* context, const ChunkedView& values, const ArrayData& indices,
                                           std::shared_ptr<const Schema> schema, bool null_indices) {
    const auto rows = chunks_of(values);
    const Space space(rows);
    const Indices reader(context, indices);
    reader.validate(rows.rows(), null_indices);
    return gather(context, std::move(schema), by_picks(reader.picks(context, space)),
                  rows.count ? rows.data[0].get() : nullptr);
}
std::shared_ptr<const ArrayData> empty_array(ma_context* context, std::shared_ptr<const Schema> schema) {
    return gather(context, std::move(schema), by_runs(std::make_shared<Runs>()), nullptr);
}
bool identical_array(ma_context* context, const ArrayData& left, const ArrayData& right) {
    return identical(context, left, right);
}
} // namespace ma::detail


extern "C" {
ma_status ma_column_take(ma_context* context, const ma_column* values, const ma_column* indices,
                         ma_execution execution, ma_column** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "take output pointer is null");
        const bool gpu = cpu::gpu_route(execution);
        const SingleChunk source(column_data(values, context));
        const auto& selection = column_data(indices, context);
        if (gpu) {
            check_indices_schema(*selection->schema);
            const OneChunk rows(source.data), chosen(selection);
            auto outputs = gpu::take(context, {rows.view()}, static_cast<uint64_t>(source.data->length), chosen.view(),
                                     nullable(*source.data->schema));
            *out = make_column(context, std::move(outputs[0][0])).release();
            return;
        }
        const Indices reader(context, *selection);
        reader.validate(static_cast<uint64_t>(source.data->length), nullable(*source.data->schema));
        const Space space(source.chunks());
        auto result = make_column(context, gather(context, source.data->schema, by_picks(reader.picks(context, space)),
                                                  source.data.get()));
        *out = result.release();
    });
}
ma_status ma_column_filter(ma_context* context, const ma_column* values, const ma_column* selection,
                           uint32_t mode, ma_execution execution, ma_column** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "filter output pointer is null");
        const bool gpu = cpu::gpu_route(execution);
        check_null_selection(mode);
        const auto& source = column_data(values, context);
        const SingleChunk mask(column_data(selection, context));
        check_selection_schema(*mask.data->schema);
        if (mask.data->length != source->length) throw Error(MA_EINVAL, "filter selection length differs from values");
        if (gpu) {
            // The CPU scan fails at any null selection row emitted into a non-nullable root.
            if (mode == MA_NULL_SELECTION_EMIT_NULL && !nullable(*source->schema) && mask.data->null_count)
                throw Error(MA_EINVAL, "emitted null selection would add a null to a non-nullable root field");
            const OneChunk rows(source), chosen(mask.data);
            auto filtered = gpu::filter(context, {rows.view()}, chosen.view(), mode);
            *out = make_column(context, std::move(filtered.columns[0][0])).release();
            return;
        }
        const SingleChunk local(source);
        const Space space(local.chunks());
        auto picked = filter_selection(context, *source, space, 0, mask.chunks(), mode, nullable(*source->schema));
        auto result = make_column(context, gather(context, source->schema, std::move(picked), source.get()));
        *out = result.release();
    });
}
ma_status ma_chunked_take(ma_context* context, const ma_chunked_column* values,
                          const ma_chunked_column* indices, ma_execution execution,
                          ma_chunked_column** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "take output pointer is null");
        const bool gpu = cpu::gpu_route(execution);
        const auto source = chunked_data(values, context);
        const auto selection = chunked_data(indices, context);
        if (gpu) {
            check_indices_schema(*selection.schema);
            auto outputs = gpu::take(context, {source}, chunks_of(source).rows(), selection, nullable(*source.schema));
            *out = make_chunked(context, source.schema, std::move(outputs[0])).release();
            return;
        }
        validate_indices(context, selection, chunks_of(source).rows(), nullable(*source.schema));
        *out = take_chunked(context, source, selection).release();
    });
}
ma_status ma_chunked_filter(ma_context* context, const ma_chunked_column* values,
                            const ma_chunked_column* selection, uint32_t mode,
                            ma_execution execution, ma_chunked_column** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "filter output pointer is null");
        const bool gpu = cpu::gpu_route(execution);
        const auto source = chunked_data(values, context);
        const auto mask = chunked_data(selection, context);
        validate_selection(mask, chunks_of(source).rows(), mode, nullable(*source.schema));
        if (gpu) {
            auto filtered = gpu::filter(context, {source}, mask, mode);
            *out = make_chunked(context, source.schema, std::move(filtered.columns[0])).release();
            return;
        }
        *out = filter_chunked(context, source, mask, mode).release();
    });
}
ma_status ma_chunked_combine(ma_context* context, const ma_chunked_column* values, ma_execution execution,
                             ma_column** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "combine output pointer is null");
        const bool gpu = cpu::gpu_route(execution);
        const auto source = chunked_data(values, context);
        auto result = make_column(context, gpu ? std::move(gpu::combine(context, {source})[0]) : combine(context, source));
        *out = result.release();
    });
}
ma_status ma_table_take(ma_context* context, const ma_table* table, const ma_chunked_column* indices,
                        ma_execution execution, ma_table** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "take output pointer is null");
        const bool gpu = cpu::gpu_route(execution);
        const auto source = table_data(table, context);
        const auto selection = chunked_data(indices, context);
        std::vector<ChunkedPtr> columns;
        columns.reserve(source.columns.size());
        if (gpu) {
            check_indices_schema(*selection.schema);
            auto outputs = gpu::take(context, source.columns, static_cast<uint64_t>(source.rows), selection,
                                     every_column_nullable(source));
            for (size_t index = 0; index < outputs.size(); ++index)
                columns.push_back(make_chunked(context, source.columns[index].schema, std::move(outputs[index])));
        } else {
            validate_indices(context, selection, static_cast<uint64_t>(source.rows), every_column_nullable(source));
            for (const auto& column : source.columns) columns.push_back(take_chunked(context, column, selection));
        }
        auto result = make_table(context, source.schema, std::move(columns), selection.offsets->back(),
                                 *selection.offsets);
        *out = result.release();
    });
}
ma_status ma_table_filter(ma_context* context, const ma_table* table, const ma_chunked_column* selection,
                          uint32_t mode, ma_execution execution, ma_table** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "filter output pointer is null");
        const bool gpu = cpu::gpu_route(execution);
        const auto source = table_data(table, context);
        const auto mask = chunked_data(selection, context);
        validate_selection(mask, static_cast<uint64_t>(source.rows), mode, every_column_nullable(source));
        uint64_t rows = 0;
        std::vector<ChunkedPtr> columns;
        columns.reserve(source.columns.size());
        if (gpu) {
            auto filtered = gpu::filter(context, source.columns, mask, mode);
            rows = filtered.rows;
            for (size_t index = 0; index < filtered.columns.size(); ++index)
                columns.push_back(make_chunked(context, source.columns[index].schema, std::move(filtered.columns[index])));
        } else {
            for (const auto& chunk : *mask.chunks) rows += selected_rows(context, *chunk, mode);
            for (const auto& column : source.columns) columns.push_back(filter_chunked(context, column, mask, mode));
        }
        auto result = make_table(context, source.schema, std::move(columns), static_cast<int64_t>(rows), {});
        *out = result.release();
    });
}
ma_status ma_table_combine(ma_context* context, const ma_table* table, ma_execution execution, ma_table** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "combine output pointer is null");
        const bool gpu = cpu::gpu_route(execution);
        const auto source = table_data(table, context);
        std::vector<ChunkedPtr> columns;
        columns.reserve(source.columns.size());
        if (gpu) {
            auto combined = gpu::combine(context, source.columns);
            for (size_t index = 0; index < combined.size(); ++index)
                columns.push_back(make_chunked(context, source.columns[index].schema, {std::move(combined[index])}));
        } else {
            for (const auto& column : source.columns)
                columns.push_back(make_chunked(context, column.schema, {combine(context, column)}));
        }
        auto result = make_table(context, source.schema, std::move(columns), source.rows, {});
        *out = result.release();
    });
}
} // extern "C"
