#pragma once
// Internal seam of the CPU selection routes (src/column/selection.cpp): the
// chunk directory, the selection walk and the gather planner, so that new CPU
// routes (predicates, filters with other output layouts) reuse them instead of
// copying. Not an ABI. The definitions are the selection routes' own, moved
// unchanged out of selection.cpp's anonymous namespace.
#include "ma/detail/column.hpp"
#include "ma/detail/cpu.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <string_view>
#include <vector>

namespace ma::detail::gpu { struct IntegerPredicate; }

namespace ma::detail::selection {

// Consecutive rows of one source array, or null rows when source is NULL.
struct Run {
    const ArrayData* source;
    uint64_t start, length;
};

// Run lists are host scratch proportional to their runs. Their exact capacity
// is charged to the context for as long as a plan retains them.
struct Runs {
    Reservation charge;
    std::vector<Run> items;
};
using RunsPtr = std::shared_ptr<const Runs>;

// Not for the Null layout, whose rows are null without a validity bitmap.
struct Rows {
    const uint8_t* validity = nullptr; // NULL when every row is valid
    const uint8_t* values = nullptr;   // fixed payload, Boolean bits or offsets
    const uint8_t* data = nullptr;     // variable-width bytes
    bool valid(uint64_t row) const { return !validity || cpu::bit(validity, row); }
};
Rows rows_of(ma_context* context, const ArrayData& array);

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
inline Chunks chunks_of(const ChunkedView& view) {
    return {view.chunks->data(), view.offsets->data(), view.chunks->size()};
}
struct SingleChunk {
    std::shared_ptr<const ArrayData> data;
    int64_t offsets[2];
    explicit SingleChunk(std::shared_ptr<const ArrayData> value)
        : data(std::move(value)), offsets{0, data->length} {}
    Chunks chunks() const { return {&data, offsets, 1}; }
};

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
inline bool integer_storage(const Schema& schema) {
    return schema.layout.kind == LayoutKind::Fixed && !schema.dictionary && schema.format.size() == 1 &&
           std::string_view("cCsSiIlL").find(schema.format[0]) != std::string_view::npos;
}
template<class Visit> void visit_integer_type(uint64_t width, bool is_signed, Visit&& visit) {
    switch (width) {
    case 1: is_signed ? visit(int8_t{}) : visit(uint8_t{}); break;
    case 2: is_signed ? visit(int16_t{}) : visit(uint16_t{}); break;
    case 4: is_signed ? visit(int32_t{}) : visit(uint32_t{}); break;
    default: is_signed ? visit(int64_t{}) : visit(uint64_t{}); break;
    }
}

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

// Struct children select exactly their parent's rows. They share its picks or
// runs and follow child indices rather than copying the selection per field.
struct Selection {
    RunsPtr runs;   // ordered runs of root arrays, or
    PicksPtr picks; // one pick per output row
    std::vector<size_t> projection;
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

// Rows [begin, begin + values.length) of the logical selection choose rows of
// values, as runs or picks over space (see selection.cpp). Errors surface
// before scratch is reserved.
Selection filter_selection(ma_context* context, const ArrayData& values, const Space& space, uint64_t begin,
                           const Chunks& selection, uint32_t mode, bool nullable_root);
// The filter checks that precede any scan: null mode, a Boolean selection of
// the values' length, and no emitted null under a non-nullable root.
void validate_selection(const ChunkedView& selection, uint64_t rows, uint32_t mode, bool nullable_root);
// The CPU filter of one chunked column: one output chunk per values chunk.
ChunkedPtr filter_chunked(ma_context* context, const ChunkedView& values, const ChunkedView& selection, uint32_t mode);
TablePtr filter_table(ma_context* context, const TableView& source, const ChunkedView& selector,
                      uint32_t mode, bool on_gpu, const gpu::IntegerPredicate* predicate = nullptr);
// Plans every output buffer of a selection, reserves the whole tree, then
// fills it; fallback supplies a dictionary when no row is selected.
std::shared_ptr<const ArrayData> gather(ma_context* context, std::shared_ptr<const Schema> schema,
                                        Selection selection, const ArrayData* fallback);
} // namespace ma::detail::selection
