#pragma once
// Reads the footer of a Parquet file: the schema, and where each row group keeps its columns.
//
// The footer is one Thrift struct in the compact protocol, which has no lengths: the end of a value
// is only found by reading through it. A table of many row groups has a footer of megabytes. Two
// things make that fast, and neither changes the result.
//
// Shapes: the chunks of a column mostly have the same fields with numbers of the same length. Once a
// chunk has been read field by field, the next one is compared with it under a mask that covers
// every byte on which the way through the chunk depends. If these agree, the values are where they
// were before.
//
// Pieces: several lanes read a long footer, each from the first place in its piece that looks like
// the beginning of a row group. That is a guess. It counts if the lane before, which started at a
// proven place, arrives there. Otherwise the footer is read in order.

#include "ma/detail/parallel.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ma::parquet_scan::fast {

inline uint32_t load_u32(const void* p) noexcept { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint64_t load_u64(const void* p) noexcept { uint64_t v; std::memcpy(&v, p, 8); return v; }

// Keeps freed blocks of memory for the next footer. Faulting in fresh pages would take longer than
// what is done with them here, above all when several lanes do it at once.
class BlockPool {
public:
    static void* take(size_t bytes) {
        const size_t size = std::bit_ceil(bytes);
        if (size >= kSmallest) {
            BlockPool& pool = instance();
            std::lock_guard lock(pool.mutex_);
            Block*& first = pool.idle_[size_t(std::countr_zero(size))];
            if (first) {
                pool.held_ -= size;
                return std::exchange(first, first->next);
            }
        }
        if (void* const p = std::malloc(size)) return p;
        throw std::bad_alloc();
    }
    static void give(void* p, size_t bytes) noexcept {
        const size_t size = std::bit_ceil(bytes);
        if (size >= kSmallest) {
            BlockPool& pool = instance();
            std::lock_guard lock(pool.mutex_);
            if (pool.held_ + size <= kMostHeld) {
                Block*& first = pool.idle_[size_t(std::countr_zero(size))];
                first = ::new (p) Block{first};
                pool.held_ += size;
                return;
            }
        }
        std::free(p);
    }

private:
    static constexpr size_t kSmallest = 16 << 10, kMostHeld = 64 << 20;
    struct Block { Block* next; };

    // Never destroyed, because files may be closed while the process ends.
    static BlockPool& instance() {
        static BlockPool* const pool = new BlockPool;
        return *pool;
    }

    std::mutex mutex_;
    std::array<Block*, 64> idle_{};  // by the logarithm of their size
    size_t held_ = 0;
};

// A vector of such memory. New elements are not set to zero.
template <class T>
struct BlockAllocator {
    using value_type = T;
    BlockAllocator() = default;
    template <class U> BlockAllocator(const BlockAllocator<U>&) noexcept {}
    T* allocate(size_t n) { return static_cast<T*>(BlockPool::take(n * sizeof(T))); }
    void deallocate(T* p, size_t n) noexcept { BlockPool::give(p, n * sizeof(T)); }
    template <class U> void construct(U* p) noexcept { ::new (static_cast<void*>(p)) U; }
    template <class U, class... Args> void construct(U* p, Args&&... args) { ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...); }
    bool operator==(const BlockAllocator&) const noexcept { return true; }
};
template <class T> using BlockVector = std::vector<T, BlockAllocator<T>>;

namespace thrift {

enum Type : uint8_t {
    kTrue = 1, kFalse = 2, kByte = 3, kI16 = 4, kI32 = 5, kI64 = 6,
    kDouble = 7, kBinary = 8, kList = 9, kSet = 10, kMap = 11, kStruct = 12
};

// Reads the compact protocol. After malformed data or a read past the end, failed() is true, numbers
// are 0 and structs have no more fields, so that loops end by themselves.
class Reader {
public:
    Reader(const uint8_t* begin, const uint8_t* end) noexcept : p_(begin), end_(end) {}

    const uint8_t* position() const noexcept { return p_; }
    size_t left() const noexcept { return size_t(end_ - p_); }
    bool failed() const noexcept { return failed_; }
    uint64_t fail() noexcept {
        failed_ = true;
        p_ = end_;
        return 0;
    }

    // From here on, sets the bits in `mask` that decide where the following values are: all of a field
    // header or a length, but only the top bit of each byte of a number. A size of 0 ends that.
    void trace(uint8_t* mask, size_t size) noexcept {
        mask_ = mask;
        traced_ = p_;
        traced_end_ = p_ + std::min(size, left());
    }

    void skip_bytes(uint64_t count) noexcept {
        if (count > left()) fail();
        else p_ += count;
    }

    int64_t integer() noexcept { return zigzag(varint(0x80)); }
    // A number that has to be the same wherever the trace is used.
    int64_t fixed_integer() noexcept { return zigzag(varint(0xff)); }

    std::string_view binary() noexcept {
        const uint64_t size = varint(0xff);
        const auto* const text = reinterpret_cast<const char*>(p_);
        skip_bytes(size);
        return failed_ ? std::string_view{} : std::string_view{text, size_t(size)};
    }

    // Goes to the next field of a struct, or returns false behind the last. `id` starts at 0.
    bool field(int16_t& id, uint8_t& type) noexcept {
        const uint8_t head = byte();
        if (!head) return false;
        type = head & 15;
        id = head >> 4 ? int16_t(id + (head >> 4)) : int16_t(fixed_integer());
        return !failed_;
    }

    // The length of a list whose elements must have the given type.
    uint64_t list(uint8_t type) noexcept {
        uint8_t found = 0;
        const uint64_t size = list_head(found);
        if (size && found != type) return fail();
        return size;
    }

    void skip(uint8_t type, unsigned depth = 0) noexcept {
        if (depth > kMaxDepth) return void(fail());
        switch (type) {
            case kTrue: case kFalse: return;  // the type is the value
            case kByte: return skip_bytes(1);
            case kI16: case kI32: case kI64: return void(integer());
            case kDouble: return skip_bytes(8);
            case kBinary: return void(binary());
            case kList: case kSet: {
                uint8_t element = 0;
                for (uint64_t n = list_head(element); n && !failed_; --n) skip_element(element, depth);
                return;
            }
            case kMap: {
                uint64_t n = varint(0xff);
                const uint8_t types = n ? byte() : 0;
                for (; n && !failed_; --n) {
                    skip_element(types >> 4, depth);
                    skip_element(types & 15, depth);
                }
                return;
            }
            case kStruct: {
                int16_t id = 0;
                uint8_t inner = 0;
                while (field(id, inner)) skip(inner, depth + 1);
                return;
            }
            default: fail();
        }
    }

private:
    static constexpr unsigned kMaxDepth = 32;  // deeper than any footer; bounds the stack

    static int64_t zigzag(uint64_t v) noexcept { return int64_t(v >> 1) ^ -int64_t(v & 1); }

    void mark(const uint8_t* from, uint8_t bits) noexcept {
        for (; from < p_ && from < traced_end_; ++from) mask_[from - traced_] = bits;
    }
    uint8_t byte() noexcept {
        if (p_ == end_) return uint8_t(fail());
        const uint8_t value = *p_++;
        mark(p_ - 1, 0xff);
        return value;
    }
    uint64_t varint(uint8_t bits) noexcept {
        const uint8_t* const from = p_;
        uint64_t value = 0;
        for (unsigned shift = 0; shift < 64 && p_ < end_; shift += 7) {
            const uint8_t next = *p_++;
            value |= uint64_t(next & 0x7f) << shift;
            if (!(next & 0x80)) {
                mark(from, bits);
                return value;
            }
        }
        return fail();
    }
    uint64_t list_head(uint8_t& type) noexcept {
        const uint8_t head = byte();
        type = head & 15;
        return head >> 4 == 15 ? varint(0xff) : head >> 4;
    }
    // A boolean in a container would take a byte, unlike a field. No footer has any, so it is damage.
    void skip_element(uint8_t type, unsigned depth) noexcept {
        if (type == kTrue || type == kFalse) fail();
        else skip(type, depth + 1);
    }

    const uint8_t *p_, *end_;
    bool failed_ = false;
    uint8_t* mask_ = nullptr;
    const uint8_t *traced_ = nullptr, *traced_end_ = nullptr;
};

} // namespace thrift

struct ColumnMeta {
    std::string name;
    int32_t physical_type = -1;
    int32_t type_length = 0;      // bytes of a fixed-length value
    int32_t repetition_type = -1; // 0=REQUIRED, 1=OPTIONAL, 2=REPEATED
    int32_t converted_type = -1;  // 0=UTF8, 5=DECIMAL, 6=DATE
    int32_t scale = 0;
    int32_t precision = 0;
    bool is_date = false;
    bool is_decimal = false;
    bool is_string = false;
    bool is_unsigned = false;     // an integer of 32 or 64 bits; smaller ones fit a signed one
};

// What the readers need to know about a column chunk. A footer holds one for every column of every
// row group, so it is kept small.
struct ChunkMeta {
    int64_t total_compressed_size = 0;
    int64_t data_page_offset = 0;
    int64_t dictionary_page_offset = 0;
    int64_t min_i64 = 0, max_i64 = 0;  // from statistics of eight bytes
    int32_t min_i32 = 0, max_i32 = 0;  // from statistics of four bytes
    int32_t codec = -1;
    bool has_dict_offset = false;
    bool has_i64_minmax = false;
    bool has_i32_minmax = false;
    bool has_zero_nulls = false;
};

struct RowGroupView {
    int64_t num_rows = 0;
    const ChunkMeta* columns = nullptr;
};

// Where a chunk of the footer holds the values that differ between row groups.
struct ChunkPlaces {
    const uint8_t *compressed_size = nullptr, *data_offset = nullptr, *dictionary_offset = nullptr;
    const uint8_t *min = nullptr, *max = nullptr;
};

inline void read_statistics(thrift::Reader& in, ChunkMeta& out, ChunkPlaces& at) noexcept {
    std::string_view min, max, old_min, old_max;
    int16_t id = 0;
    uint8_t type = 0;
    while (in.field(id, type)) {
        if (id == 1 && type == thrift::kBinary) old_max = in.binary();
        else if (id == 2 && type == thrift::kBinary) old_min = in.binary();
        else if (id == 3 && type == thrift::kI64) out.has_zero_nulls = in.fixed_integer() == 0;
        else if (id == 5 && type == thrift::kBinary) max = in.binary();
        else if (id == 6 && type == thrift::kBinary) min = in.binary();
        else in.skip(type);
    }
    if (min.empty()) min = old_min;
    if (max.empty()) max = old_max;
    at.min = reinterpret_cast<const uint8_t*>(min.data());
    at.max = reinterpret_cast<const uint8_t*>(max.data());
    out.has_i64_minmax = min.size() == 8 && max.size() == 8;
    out.has_i32_minmax = min.size() == 4 && max.size() == 4;
}

inline void copy_minmax(ChunkMeta& out, const uint8_t* min, const uint8_t* max) noexcept {
    if (out.has_i64_minmax) {
        std::memcpy(&out.min_i64, min, 8);
        std::memcpy(&out.max_i64, max, 8);
    } else if (out.has_i32_minmax) {
        std::memcpy(&out.min_i32, min, 4);
        std::memcpy(&out.max_i32, max, 4);
    }
}

// Reads a ColumnChunk field by field.
inline ChunkPlaces read_chunk(thrift::Reader& in, ChunkMeta& out) noexcept {
    ChunkPlaces at;
    out = {};
    auto number = [&](int64_t& value, const uint8_t*& place) {
        place = in.position();
        value = in.integer();
    };
    int16_t id = 0;
    uint8_t type = 0;
    while (in.field(id, type)) {
        if (id != 3 || type != thrift::kStruct) {
            in.skip(type);
            continue;
        }
        int16_t meta = 0;
        while (in.field(meta, type)) {
            if (meta == 2 && type == thrift::kList) {
                for (uint64_t n = in.list(thrift::kI32); n && !in.failed(); --n) in.integer();  // encodings
            } else if (meta == 4 && type == thrift::kI32) {
                out.codec = int32_t(in.fixed_integer());
            } else if (meta == 7 && type == thrift::kI64) {
                number(out.total_compressed_size, at.compressed_size);
            } else if (meta == 9 && type == thrift::kI64) {
                number(out.data_page_offset, at.data_offset);
            } else if (meta == 11 && type == thrift::kI64) {
                number(out.dictionary_page_offset, at.dictionary_offset);
                out.has_dict_offset = true;
            } else if (meta == 12 && type == thrift::kStruct) {
                read_statistics(in, out, at);
            } else {
                in.skip(type);
            }
        }
    }
    copy_minmax(out, at.min, at.max);
    return at;
}

// Reads the chunks of one column, quickly while they have the shape of an earlier one.
class ColumnShape {
public:
    void read(thrift::Reader& in, ChunkMeta& out) noexcept {
        if (matches(in)) {
            take(in, out);
            misses_ = 0;
            return;
        }
        // Statistics that are strings of any length never settle on a shape. Trying again less and
        // less often costs little and still finds the next one that lasts.
        if (std::has_single_bit(++misses_)) learn(in, out);
        else read_chunk(in, out);
    }

private:
    static constexpr size_t kMaxSize = 192;

    // A number of up to eight bytes.
    struct Number {
        size_t at = 0;
        uint64_t bits = 0;  // the value bits of its bytes; none if the chunk does not have it

        bool find(const uint8_t* chunk, const uint8_t* place) noexcept {
            *this = {};
            if (!place) return true;
            at = size_t(place - chunk);
            size_t length = 1;
            while (place[length - 1] & 0x80) ++length;
            if (length <= 8) bits = 0x7f7f7f7f7f7f7f7f >> (64 - 8 * length);
            return length <= 8;
        }
        int64_t read(const uint8_t* chunk) const noexcept {
            uint64_t v = load_u64(chunk + at) & bits;
            v = (v & 0x007f007f007f007f) | (v & 0x7f007f007f007f00) >> 1;
            v = (v & 0x00003fff00003fff) | (v & 0x3fff00003fff0000) >> 2;
            v = (v & 0x000000000fffffff) | (v & 0x0fffffff00000000) >> 4;
            return int64_t(v >> 1) ^ -int64_t(v & 1);
        }
    };

    bool matches(const thrift::Reader& in) const noexcept {
        // Whole words are compared, and numbers are read as whole words.
        if (!size_ || in.left() < size_ + 8) return false;
        const uint8_t* const p = in.position();
        uint64_t different = 0;
        for (size_t i = 0; 8 * i < size_; ++i) different |= (load_u64(p + 8 * i) & mask_[i]) ^ same_[i];
        return !different;
    }

    void take(thrift::Reader& in, ChunkMeta& out) const noexcept {
        const uint8_t* const p = in.position();
        out = fixed_;
        out.total_compressed_size = compressed_size_.read(p);
        out.data_page_offset = data_offset_.read(p);
        out.dictionary_page_offset = dictionary_offset_.read(p);
        copy_minmax(out, p + min_, p + max_);
        in.skip_bytes(size_);
    }

    void learn(thrift::Reader& in, ChunkMeta& out) noexcept {
        const uint8_t* const p = in.position();
        mask_ = {};
        in.trace(reinterpret_cast<uint8_t*>(mask_.data()), kMaxSize);
        const ChunkPlaces at = read_chunk(in, out);
        in.trace(nullptr, 0);
        const size_t size = size_t(in.position() - p);
        size_ = 0;
        if (in.failed() || size > kMaxSize || !compressed_size_.find(p, at.compressed_size) ||
            !data_offset_.find(p, at.data_offset) || !dictionary_offset_.find(p, at.dictionary_offset)) return;
        same_ = {};
        std::memcpy(same_.data(), p, size);
        for (size_t i = 0; i < same_.size(); ++i) same_[i] &= mask_[i];
        fixed_ = out;
        min_ = at.min ? size_t(at.min - p) : 0;
        max_ = at.max ? size_t(at.max - p) : 0;
        size_ = size;
    }

    std::array<uint64_t, kMaxSize / 8> mask_, same_;
    ChunkMeta fixed_;
    Number compressed_size_, data_offset_, dictionary_offset_;
    size_t min_ = 0, max_ = 0;
    size_t size_ = 0;      // of the chunk; 0 until a shape is known
    uint32_t misses_ = 0;  // chunks since the last one that matched
};

// Row groups that follow each other in the footer, read one by one.
class RowGroupRun {
public:
    RowGroupRun() = default;
    RowGroupRun(size_t columns, size_t expected) : columns_(columns) {
        chunks_.reserve(expected * columns);
        rows_.reserve(expected);
        ends_.reserve(expected);
    }

    size_t size() const noexcept { return ends_.size(); }
    int64_t rows(size_t i) const noexcept { return rows_[i]; }
    const ChunkMeta* chunks(size_t i) const noexcept { return chunks_.data() + i * columns_; }
    const uint8_t* end(size_t i) const noexcept { return ends_[i]; }
    BlockVector<ChunkMeta> release() noexcept { return std::move(chunks_); }

    // Reads the next row group. False if it is damaged or does not have a chunk for every column.
    bool read(thrift::Reader& in, std::vector<ColumnShape>& shapes) {
        const size_t first = size() * columns_;
        chunks_.resize(first + columns_);
        bool complete = false;
        int64_t rows = 0;
        int16_t id = 0;
        uint8_t type = 0;
        while (in.field(id, type)) {
            if (id == 1 && type == thrift::kList) {
                if (in.list(thrift::kStruct) != columns_) return false;
                for (size_t c = 0; c < columns_ && !in.failed(); ++c) {
                    if (c < shapes.size()) shapes[c].read(in, chunks_[first + c]);
                    else read_chunk(in, chunks_[first + c]);
                }
                complete = true;
            } else if (id == 3 && type == thrift::kI64) {
                rows = in.integer();
            } else {
                in.skip(type);
            }
        }
        if (!complete || in.failed()) return false;
        rows_.push_back(rows);
        ends_.push_back(in.position());
        return true;
    }

private:
    size_t columns_ = 0;
    BlockVector<ChunkMeta> chunks_;
    std::vector<int64_t> rows_;
    std::vector<const uint8_t*> ends_;
};

class Footer {
public:
    Footer() = default;
    Footer(Footer&&) = default;  // but no copies, whose row groups would point into the original
    Footer& operator=(Footer&&) = default;

    int64_t num_rows() const noexcept { return num_rows_; }
    const std::vector<ColumnMeta>& columns() const noexcept { return columns_; }
    int num_row_groups() const noexcept { return groups_.empty() ? 0 : int(groups_.size()) - 1; }
    // The rows before row group i, which may also be the number of row groups.
    int64_t first_row(int i) const noexcept { return groups_[size_t(i)].first_row; }
    RowGroupView row_group(int i) const noexcept { return {first_row(i + 1) - first_row(i), groups_[size_t(i)].chunks}; }

    // Reads a footer that is in memory. False if it is damaged or the table has nested columns.
    bool read(const uint8_t* bytes, size_t size) {
        *this = {};
        thrift::Reader in(bytes, bytes + size);
        int16_t id = 0;
        while (find_row_groups(in, id)) {
            const uint64_t count = row_group_count(in, in.left());
            RowGroupRun run(columns_.size(), count);
            std::vector<ColumnShape> shapes = new_shapes();
            while (run.size() < count && run.read(in, shapes)) {}
            if (run.size() < count) return false;
            append(run, count);
        }
        return finish(in);
    }

    // Reads a footer of which load(at, to, size) copies a part. Several lanes call it at once.
    template <class Load>
    bool read(size_t size, const Load& load) {
        const unsigned pieces = unsigned(std::min<size_t>(size / kPiece, kMaxPieces));
        if (pieces > 2 && read_in_pieces(size, pieces, load)) return true;
        BlockVector<uint8_t> bytes(size);
        return load(size_t(0), bytes.data(), size) && read(bytes.data(), size);
    }

    // Reads it in pieces. This is also false if one of them began at a wrong guess.
    template <class Load>
    bool read_in_pieces(size_t size, unsigned pieces, const Load& load) {
        *this = {};
        const size_t head_size = std::min(size, kHead);
        BlockVector<uint8_t> head(head_size);
        if (!load(size_t(0), head.data(), head_size)) return false;
        thrift::Reader in(head.data(), head.data() + head_size);
        int16_t id = 0;
        if (!find_row_groups(in, id)) return false;
        const uint64_t count = row_group_count(in, in.left() + (size - head_size));

        // The first row group shows how all of them begin and about how long they are.
        const uint8_t* const first = in.position();
        RowGroupRun sample(columns_.size(), 1);
        std::vector<ColumnShape> none;
        if (!count || !sample.read(in, none)) return false;
        Plan plan{size, pieces, size_t(first - head.data()) - 1, size_t(in.position() - first), count, {}};
        std::copy_n(first, 3, plan.beginning.begin() + 1);
        std::vector<Piece> found(pieces);
        std::atomic<unsigned> next{0};
        // Fewer lanes than pieces, so that a slow core is not left with half of the footer.
        detail::parallel::run_lanes((pieces + 1) / 2, [&](unsigned) {
            std::vector<ColumnShape> shapes = new_shapes();
            for (unsigned k; (k = next.fetch_add(1, std::memory_order_relaxed)) < pieces;)
                read_piece(plan, k, load, shapes, found[k]);
        });
        return join(plan, found, id);
    }

private:
    static constexpr size_t kPiece = 128 << 10;
    static constexpr unsigned kMaxPieces = 32;
    static constexpr size_t kMaxShapes = 4096;  // bounds the memory for very wide tables
    static constexpr size_t kHead = 32 << 10;   // holds the schema and a row group of most tables

    struct Group {
        int64_t first_row = 0;  // the number of rows until all row groups are known
        const ChunkMeta* chunks = nullptr;
    };

    std::vector<ColumnShape> new_shapes() const { return std::vector<ColumnShape>(std::min(columns_.size(), kMaxShapes)); }

    // How the list of row groups is divided. A row group belongs to the piece that holds the byte
    // before it, which is the end of another one except for the first.
    struct Plan {
        size_t size;
        unsigned pieces;
        size_t origin;  // the byte before the first row group
        size_t length;  // of the first row group
        uint64_t count;
        std::array<uint8_t, 4> beginning;  // of a row group, with the byte before it

        size_t border(unsigned k) const noexcept { return origin + size_t(uint64_t(size - origin) * k / pieces); }
    };
    struct Piece {
        size_t from = 0;  // where its bytes are in the footer
        BlockVector<uint8_t> bytes;  // empty if they could not be read
        const uint8_t* begin = nullptr;  // of the first row group; null if none was found
        RowGroupRun run;

        size_t offset(const uint8_t* p) const noexcept { return from + size_t(p - bytes.data()); }
    };

    template <class Load>
    void read_piece(const Plan& plan, unsigned k, const Load& load, std::vector<ColumnShape>& shapes, Piece& out) const {
        out.from = plan.border(k);
        const size_t size = plan.border(k + 1) - out.from;
        // The last row group reaches into the next piece.
        const size_t stored = std::min(plan.size - out.from, size + 2 * plan.length + 4096);
        out.bytes.resize(stored);
        if (!load(out.from, out.bytes.data(), stored)) return out.bytes.clear();
        const uint8_t *const bytes = out.bytes.data(), *const limit = bytes + size, *const end = bytes + stored;
        const uint8_t* before = bytes;
        if (k) {
            const uint8_t* const last = std::min(limit + 3, end);
            before = std::search(bytes, last, plan.beginning.begin(), plan.beginning.end());
            if (before == last) return;
        }
        out.begin = before + 1;
        out.run = RowGroupRun(columns_.size(), size / plan.length + 2);
        thrift::Reader in(out.begin, end);
        while (in.position() <= limit && out.run.size() < plan.count && out.run.read(in, shapes)) {}
    }

    // Puts the pieces together if each one begins where the row groups before it end.
    bool join(const Plan& plan, std::vector<Piece>& pieces, int16_t id) {
        size_t next = plan.origin + 1;
        for (unsigned k = 0; k < plan.pieces && groups_.size() < plan.count; ++k) {
            if (next > plan.border(k + 1)) continue;  // no row group begins here
            Piece& piece = pieces[k];
            if (!piece.begin || piece.offset(piece.begin) != next || !piece.run.size()) return false;
            next = piece.offset(append(piece.run, plan.count));
        }
        const Piece& last = pieces.back();
        if (groups_.size() < plan.count || next < last.from || last.bytes.empty()) return false;
        thrift::Reader in(last.bytes.data() + (next - last.from), last.bytes.data() + (plan.size - last.from));
        return !find_row_groups(in, id) && finish(in);
    }

    // Takes over row groups until there are `count`. Returns where the last one ends.
    const uint8_t* append(RowGroupRun& run, uint64_t count) {
        const uint8_t* end = nullptr;
        for (size_t i = 0; i < run.size() && groups_.size() < count; ++i) {
            groups_.push_back({run.rows(i), run.chunks(i)});
            end = run.end(i);
        }
        chunks_.push_back(run.release());
        return end;
    }

    // Reads fields up to the list of row groups. False at the end of the footer.
    bool find_row_groups(thrift::Reader& in, int16_t& id) {
        uint8_t type = 0;
        while (in.field(id, type)) {
            if (id == 4 && type == thrift::kList) return true;
            if (id == 2 && type == thrift::kList) {
                if (!read_schema(in)) in.fail();
            } else if (id == 3 && type == thrift::kI64) {
                num_rows_ = in.integer();
            } else {
                in.skip(type);
            }
        }
        return false;
    }

    // The length of the list of row groups, of which `left` bytes follow.
    uint64_t row_group_count(thrift::Reader& in, size_t left) const noexcept {
        const uint64_t count = in.list(thrift::kStruct);
        // A row group takes at least a byte for each column and three more.
        const bool fits = !count || (!columns_.empty() && count <= left / (columns_.size() + 3));
        return fits && groups_.empty() ? count : in.fail();
    }

    // Reads the list of SchemaElements: a root and its columns, none of them nested or repeated.
    bool read_schema(thrift::Reader& in) {
        const uint64_t count = in.list(thrift::kStruct);
        int64_t children = -1;
        int16_t id = 0;
        uint8_t type = 0;
        while (in.field(id, type)) {
            if (id == 5 && type == thrift::kI32) children = in.integer();
            else in.skip(type);
        }
        if (!columns_.empty() || children < 0 || uint64_t(children) + 1 != count) return false;
        for (int64_t i = 0; i < children && !in.failed(); ++i)
            if (!read_column(in, columns_.emplace_back())) return false;
        return !in.failed();
    }

    static bool read_column(thrift::Reader& in, ColumnMeta& out) {
        int32_t children = 0;
        int16_t id = 0;
        uint8_t type = 0;
        while (in.field(id, type)) {
            if (id == 4 && type == thrift::kBinary) out.name = in.binary();
            else if (id == 10 && type == thrift::kStruct) read_logical_type(in, out);
            else if (type != thrift::kI32) in.skip(type);
            else if (id == 1) out.physical_type = int32_t(in.integer());
            else if (id == 2) out.type_length = int32_t(in.integer());
            else if (id == 3) out.repetition_type = int32_t(in.integer());
            else if (id == 5) children = int32_t(in.integer());
            else if (id == 6) out.converted_type = int32_t(in.integer());
            else if (id == 7) out.scale = int32_t(in.integer());
            else if (id == 8) out.precision = int32_t(in.integer());
            else in.skip(type);
        }
        if (children || out.repetition_type == 2) return false;
        out.is_string |= out.converted_type == 0;
        out.is_decimal |= out.converted_type == 5;
        out.is_date |= out.converted_type == 6;
        out.is_unsigned |= out.converted_type == 13 || out.converted_type == 14;
        return true;
    }

    static void read_logical_type(thrift::Reader& in, ColumnMeta& out) noexcept {
        int16_t id = 0;
        uint8_t type = 0;
        while (in.field(id, type)) {
            out.is_string |= id == 1 && type == thrift::kStruct;
            out.is_date |= id == 6 && type == thrift::kStruct;
            if (id == 10 && type == thrift::kStruct) {
                read_integer_type(in, out);
                continue;
            }
            if (id != 5 || type != thrift::kStruct) {
                in.skip(type);
                continue;
            }
            out.is_decimal = true;
            int16_t part = 0;
            while (in.field(part, type)) {
                if (part == 1 && type == thrift::kI32) out.scale = int32_t(in.integer());
                else if (part == 2 && type == thrift::kI32) out.precision = int32_t(in.integer());
                else in.skip(type);
            }
        }
    }

    static void read_integer_type(thrift::Reader& in, ColumnMeta& out) noexcept {
        int16_t id = 0;
        uint8_t type = 0, bits = 0;
        bool is_signed = true;
        while (in.field(id, type)) {
            if (id == 1 && type == thrift::kByte && in.left()) bits = *in.position();
            if (id == 2) is_signed = type != thrift::kFalse;
            in.skip(type);
        }
        out.is_unsigned |= !is_signed && bits >= 32;
    }

    // The row groups must have the rows of the table between them.
    bool finish(const thrift::Reader& in) {
        if (in.failed() || columns_.empty() || num_rows_ < 0) return false;
        int64_t before = 0;
        for (Group& group : groups_) {
            const int64_t rows = std::exchange(group.first_row, before);
            if (rows < 0 || rows > num_rows_ - before) return false;
            before += rows;
        }
        groups_.push_back({before, nullptr});
        return before == num_rows_;
    }

    std::vector<ColumnMeta> columns_;
    std::vector<Group> groups_;                   // and one that begins behind the last row
    std::vector<BlockVector<ChunkMeta>> chunks_;  // the memory behind groups_
    int64_t num_rows_ = 0;
};

} // namespace ma::parquet_scan::fast
