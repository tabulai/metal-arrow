#pragma once
#include "ma/detail/column.hpp"
#include "ma/detail/sort.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <unordered_map>

// Keys over the logical rows of ordered chunks, shared by sorting and
// factorization. Fixed-width keys become byte-normalized records for the radix
// sort; variable-width keys become byte views for the stable merge sort.
namespace ma::detail {
// Class bytes by null placement. Pinned to PyArrow 20: NaN sits between nulls
// and values whichever direction the values sort.
struct Classes {
    uint8_t value, nan, null;
};
Classes classes_for(uint32_t placement);
// Unregistered extension storage must not be reinterpreted as its logical values.
bool extension(const Schema&);

enum class Kind { Null, Fixed, Bytes, Dictionary };
enum class Transform { Unsigned, Signed, Float, Boolean };
struct KeySpec {
    Kind kind = Kind::Null;
    Transform transform = Transform::Unsigned;
    uint64_t width = 0; // fixed value bytes
};
// Ordering keys: types with a pinned total order (no intervals).
KeySpec spec_of(const Schema&, bool dictionary_values = false);
// Grouping keys: storage identity is equality, so intervals qualify; dictionary
// keys need decoding first, and extensions, float16 and nested types do not qualify.
KeySpec identity_spec_of(const Schema&);

// Logical rows split across ordered arrays; a single column is one chunk.
struct Rows {
    const std::shared_ptr<const ArrayData>* chunks;
    const int64_t* offsets; // count + 1 cumulative row offsets
    size_t count;
    uint64_t length() const { return static_cast<uint64_t>(offsets[count]); }
};
struct Located {
    const ArrayData* array = nullptr;
    const uint8_t* validity = nullptr;
    const uint8_t* values = nullptr;
    const uint8_t* data = nullptr;
    uint64_t row = 0;
    uint64_t dict_base = std::numeric_limits<uint64_t>::max();
    bool null() const {
        return array->schema->layout.kind == LayoutKind::Null || (validity && !cpu::bit(validity, row));
    }
};
struct ResolvedChunk {
    const ArrayData* array = nullptr;
    const uint8_t* validity = nullptr;
    const uint8_t* values = nullptr;
    const uint8_t* data = nullptr;
    uint64_t begin = 0;
    uint64_t end = 0;
    uint64_t dict_base = std::numeric_limits<uint64_t>::max();
};
struct DictionaryRanks;
// Pre-resolves all chunk host pointers on the calling thread and builds a flat
// bucket directory so parallel workers locate any logical row without locking or
// calling read().
class ResolvedRows {
public:
    ResolvedRows(ma_context* context, const Rows& rows) : total_(rows.length()) {
        chunks_.reserve(rows.count);
        for (size_t i = 0; i < rows.count; ++i) {
            const uint64_t b = static_cast<uint64_t>(rows.offsets[i]);
            const uint64_t e = static_cast<uint64_t>(rows.offsets[i + 1]);
            if (b == e) continue;
            const ArrayData& arr = *rows.chunks[i];
            const uint8_t* val_bm = (arr.buffers.size() > 0 && arr.buffers[0] && arr.null_count != 0)
                                        ? read(arr.buffers[0].get(), context).data
                                        : nullptr;
            const uint8_t* vals = (arr.buffers.size() > 1 && arr.buffers[1])
                                      ? read(arr.buffers[1].get(), context).data
                                      : nullptr;
            const uint8_t* dat = (arr.buffers.size() > 2 && arr.buffers[2])
                                     ? read(arr.buffers[2].get(), context).data
                                     : nullptr;
            chunks_.push_back({&arr, val_bm, vals, dat, b, e});
        }
        if (chunks_.size() >= 2 && total_ > 0) {
            const uint64_t buckets =
                std::clamp<uint64_t>(uint64_t{64} * std::bit_ceil(chunks_.size()), 4096, uint64_t{1} << 16);
            while (((total_ - 1) >> shift_) >= buckets) ++shift_;
            directory_.resize(static_cast<size_t>(((total_ - 1) >> shift_) + 1));
            size_t c = 0;
            for (size_t bucket = 0; bucket < directory_.size(); ++bucket) {
                const uint64_t first = static_cast<uint64_t>(bucket) << shift_;
                while (chunks_[c].end <= first) ++c;
                directory_[bucket] = static_cast<uint32_t>(c);
            }
        }
    }
    uint64_t length() const noexcept { return total_; }
    const std::vector<ResolvedChunk>& chunks() const noexcept { return chunks_; }
    inline void resolve_dictionary_bases(const DictionaryRanks& ranks);
    [[gnu::always_inline]] Located at(uint64_t row) const noexcept {
        if (chunks_.size() == 1) {
            const auto& c = chunks_[0];
            return {c.array, c.validity, c.values, c.data, row, c.dict_base};
        }
        size_t idx = directory_[static_cast<size_t>(row >> shift_)];
        for (int step = 0; chunks_[idx].end <= row; ++step) {
            if (step == 8) return search(row);
            ++idx;
        }
        const auto& c = chunks_[idx];
        return {c.array, c.validity, c.values, c.data, row - c.begin, c.dict_base};
    }
private:
    [[gnu::noinline]] Located search(uint64_t row) const noexcept {
        const auto it = std::upper_bound(chunks_.begin(), chunks_.end(), row,
                                         [](uint64_t r, const ResolvedChunk& c) { return r < c.end; });
        return {it->array, it->validity, it->values, it->data, row - it->begin, it->dict_base};
    }
    uint64_t total_ = 0;
    unsigned shift_ = 0;
    std::vector<ResolvedChunk> chunks_;
    std::vector<uint32_t> directory_;
};
// Resolves logical rows, caching the current chunk and its buffers.
class Cursor {
public:
    Cursor(ma_context* context, const Rows& rows) : context_(context), rows_(rows) {}
    Located at(uint64_t row) {
        if (!current_.array || row < begin_ || row >= end_) move(row);
        Located result = current_;
        result.row = row - begin_;
        return result;
    }
private:
    const uint8_t* buffer(const ArrayData& array, size_t index) {
        if (index >= array.buffers.size() || !array.buffers[index]) return nullptr;
        return read(array.buffers[index].get(), context_).data;
    }
    void move(uint64_t row) {
        const auto* next = std::upper_bound(rows_.offsets, rows_.offsets + rows_.count + 1, static_cast<int64_t>(row));
        const auto chunk = static_cast<size_t>(next - rows_.offsets - 1);
        begin_ = static_cast<uint64_t>(rows_.offsets[chunk]);
        end_ = static_cast<uint64_t>(rows_.offsets[chunk + 1]);
        const auto& array = *rows_.chunks[chunk];
        current_ = {&array, buffer(array, 0), buffer(array, 1), buffer(array, 2), 0};
    }
    ma_context* context_;
    const Rows& rows_;
    Located current_;
    uint64_t begin_ = 0, end_ = 0;
};
struct SingleRows {
    std::shared_ptr<const ArrayData> data;
    int64_t offsets[2];
    explicit SingleRows(std::shared_ptr<const ArrayData> value) : data(std::move(value)), offsets{0, data->length} {}
    Rows rows() const { return {&data, offsets, 1}; }
};
inline Rows rows_of(const ChunkedView& view) {
    return {view.chunks->data(), view.offsets->data(), view.chunks->size()};
}

[[gnu::always_inline]] inline uint64_t unsigned_value(const uint8_t* bytes, uint64_t width) noexcept {
    switch (width) {
    case 1: return bytes[0];
    case 2: {
        uint16_t value;
        std::memcpy(&value, bytes, sizeof(value));
        return value;
    }
    case 4: {
        uint32_t value;
        std::memcpy(&value, bytes, sizeof(value));
        return value;
    }
    case 8: {
        uint64_t value;
        std::memcpy(&value, bytes, sizeof(value));
        return value;
    }
    default: {
        uint64_t value = 0;
        std::memcpy(&value, bytes, static_cast<size_t>(width));
        return value;
    }
    }
}
[[gnu::always_inline]] inline int64_t signed_value(const uint8_t* bytes, uint64_t width) noexcept {
    switch (width) {
    case 1: return static_cast<int8_t>(bytes[0]);
    case 2: {
        int16_t value;
        std::memcpy(&value, bytes, sizeof(value));
        return value;
    }
    case 4: {
        int32_t value;
        std::memcpy(&value, bytes, sizeof(value));
        return value;
    }
    case 8: {
        int64_t value;
        std::memcpy(&value, bytes, sizeof(value));
        return value;
    }
    default: {
        const uint64_t shift = 64 - width * 8;
        return static_cast<int64_t>(unsigned_value(bytes, width) << shift) >> shift;
    }
    }
}

// How float keys become records.
enum class FloatMode {
    Order,     // the pinned sort comparator: -0 ties +0; every NaN in one NaN class
    Bitwise,   // storage identity: every bit pattern distinct (Arrow 20 hashing)
    NanMissing // -0 equals +0 and every NaN is missing (pandas numpy floats)
};
// Dense value ranks over every distinct dictionary reached by the rows.
struct DictionaryRanks {
    std::unordered_map<const ArrayData*, uint64_t> base; // dictionary -> first entry
    std::unique_ptr<Scratch<uint64_t>> ranks;          // per entry; UINT64_MAX for null
};
inline void ResolvedRows::resolve_dictionary_bases(const DictionaryRanks& ranks) {
    for (auto& c : chunks_) {
        c.dict_base = ranks.base.at(c.array->dictionary.get());
    }
}
struct Key {
    Rows rows;
    KeySpec spec;
    const Schema* schema; // the keyed column's schema
    bool descending = false;
    FloatMode floats = FloatMode::Order;
    const DictionaryRanks* ranks = nullptr;
};
struct View {
    const uint8_t* data;
    uint64_t length;
    uint8_t klass;
};
// Value bytes plus the trailing class byte of a fixed or dictionary key's record.
uint64_t record_width(const Key&);
// [value bytes][class byte]: a little-endian unsigned record whose order is the key order.
void write_record(uint8_t* record, const Key&, const Located&, const Classes&);
View view_of(const Located&, const Classes&);

// Stably reorders permutation[0, count) by key. starts, when given, marks each
// sorted position whose key differs from its predecessor.
void sort_by(ma_context*, const Key&, const Classes&, uint64_t* permutation, uint64_t* scratch,
             uint64_t count, uint8_t* starts);
// For a permutation already grouped by key: sets starts at each position whose
// record differs from its predecessor, and missing at null-class positions.
void mark_changes(ma_context*, const Key&, const Classes&, const uint64_t* permutation, uint64_t count,
                  uint8_t* starts, uint8_t* missing);
// Arrow ranks dictionary values ascending with nulls last, so NaN outranks every
// value; equal values share a rank. Ranks span all chunks' dictionaries.
std::unique_ptr<DictionaryRanks> rank_dictionaries(ma_context*, const Rows&, const Schema&);

// An anonymous field of the given storage type.
std::shared_ptr<const Schema> result_schema(const Schema& type, int64_t flags);
std::shared_ptr<const ArrayData> result_array(ma_context*, std::shared_ptr<const Schema>, uint64_t length,
                                              uint64_t nulls, BufferPtr validity, BufferPtr values);
} // namespace ma::detail
