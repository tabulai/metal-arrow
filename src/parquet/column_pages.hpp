#pragma once
// Reads and decodes the column chunks of one row group at a time.
//
// A chunk is a list of pages: maybe a dictionary, then data pages with values or with indices of the
// dictionary. How many there are is up to the writer, and each column has its page borders at other rows.
// Readers get a ColumnView, which hides everything but the list. If a row group is so large that several lanes
// work on it, they share the pages that reach into the rows of more than one of them.

#include "ma/detail/parallel.hpp"
#include "snappy.hpp"
#include "zstd_fast.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace ma::parquet_scan::fast {

// Bytes with room on both sides, as the fast Zstd decoder needs. The memory goes back to a small
// pool of the thread, because faulting in fresh pages costs about as much as decoding into them.
class PaddedBuffer {
public:
#if defined(__aarch64__)
    static constexpr size_t kFront = zfast::kFrontPad, kBack = zfast::kBackPad;
#else
    static constexpr size_t kFront = 0, kBack = 64;
#endif
    static_assert(kIndexPadding <= kBack);

    PaddedBuffer() = default;
    PaddedBuffer(const PaddedBuffer&) = delete;
    PaddedBuffer& operator=(const PaddedBuffer&) = delete;
    ~PaddedBuffer() { release(); }

    // Room for `size` bytes, not initialized. What was there before is lost if it has to grow.
    uint8_t* reserve(size_t size) {
        if (size + kFront + kBack > memory_.capacity) {
            release();
            memory_ = take(size + kFront + kBack);
        }
        return memory_.bytes.get() + kFront;
    }
    // Gives the memory back before the destructor does.
    void release() noexcept {
        if (!memory_.bytes) return;
        auto& pool = idle();
        size_t held = memory_.capacity;
        for (const Memory& m : pool) held += m.capacity;
        if (held > kMaxIdle) {
            memory_ = {};
            return;
        }
        try {
            pool.push_back(std::move(memory_));
        } catch (...) {
        }
        memory_ = {};
    }

private:
    struct Free { void operator()(void* p) const noexcept { std::free(p); } };
    struct Memory {
        std::unique_ptr<uint8_t, Free> bytes;
        size_t capacity = 0;
    };
    static constexpr size_t kMaxIdle = 4 << 20;  // per thread

    static std::vector<Memory>& idle() noexcept {
        static thread_local std::vector<Memory> memory;
        return memory;
    }
    static Memory take(size_t size) {
        auto& pool = idle();
        auto best = pool.end();
        for (auto it = pool.begin(); it != pool.end(); ++it)
            if (it->capacity >= size && (best == pool.end() || it->capacity < best->capacity)) best = it;
        Memory out;
        if (best != pool.end()) {
            out = std::move(*best);
            pool.erase(best);
            return out;
        }
        size += size / 4;
        void* p = nullptr;
        if (::posix_memalign(&p, 64, size)) throw std::bad_alloc();
        out.bytes.reset(static_cast<uint8_t*>(p));
        out.capacity = size;
        return out;
    }
    Memory memory_;
};

// Compressed bytes in a PaddedBuffer, and where they go.
struct CompressedBlock {
    const uint8_t* src = nullptr;
    size_t src_len = 0;
    uint8_t* dst = nullptr;
    size_t dst_len = 0;
    size_t tag = 0;       // caller's identifier
    bool snappy = false;  // or a Zstd frame
};

// For the frames that the tuned decoder refuses.
inline bool decompress_with_library(const CompressedBlock& b) noexcept {
    const size_t n = ZSTD_decompressDCtx(thread_dctx(), b.dst, b.dst_len, b.src, b.src_len);
    return !ZSTD_isError(n) && n == b.dst_len;
}

// Decompresses blocks on the calling thread, two at a time where that is faster. The callbacks must not call
// this again.
//   next(CompressedBlock&) -> bool       supplies a block, or false after the last one
//   done(const CompressedBlock&, bool)   whether it could be decompressed
template <class Next, class Done>
void decompress_each(Next&& next, Done&& done) {
    CompressedBlock block;
    bool there = next(block);  // and nobody has taken it
    // Each decoder goes on until it meets a block for the other one.
    while (there) {
        const bool snappy = block.snappy;
        const auto take = [&](CompressedBlock& out) {
            if (!there) there = next(block);
            if (!there || block.snappy != snappy) return false;
            there = false;
            out = block;
            return true;
        };
        if (snappy) {
            decompress_snappy_blocks(
                [&](SnappyBlock& out) {
                    CompressedBlock b;
                    if (!take(b)) return false;
                    out = {b.src, b.src_len, b.dst, b.dst_len, b.tag};
                    return true;
                },
                [&](const SnappyBlock& b, bool good) { done({b.src, b.src_len, b.dst, b.dst_len, b.tag, true}, good); });
            continue;
        }
#if defined(__aarch64__)
        zfast::decode_frames(
            [&](zfast::Lane&, zfast::Frame& out) {
                CompressedBlock b;
                if (!take(b)) return false;
                out = {b.src, b.src_len, b.dst, b.dst_len, 0, int64_t(b.tag)};
                return true;
            },
            [&](const zfast::Frame& f, bool good, const uint8_t*) {
                const CompressedBlock b{f.src, f.src_len, f.dst, f.raw_len, size_t(f.tag)};
                done(b, good || decompress_with_library(b));
            });
#else
        for (CompressedBlock b; take(b);) done(b, decompress_with_library(b));
#endif
    }
}

inline bool decompress(const CompressedBlock& block) {
    bool waiting = true, good = false;
    decompress_each(
        [&](CompressedBlock& out) {
            out = block;
            return std::exchange(waiting, false);
        },
        [&](const CompressedBlock&, bool decompressed) { good = decompressed; });
    return good;
}

inline size_t chunk_begin(const ChunkMeta& chunk) noexcept {
    return size_t(chunk.has_dict_offset ? chunk.dictionary_page_offset : chunk.data_page_offset);
}

inline bool readable(const ChunkMeta& chunk, size_t file_size) noexcept {
    return (chunk.codec == CODEC_ZSTD || chunk.codec == CODEC_SNAPPY || chunk.codec == CODEC_UNCOMPRESSED) &&
           chunk.total_compressed_size > 0 && chunk.data_page_offset > 0 &&
           (!chunk.has_dict_offset ||
            (chunk.dictionary_page_offset > 0 && chunk.dictionary_page_offset < chunk.data_page_offset)) &&
           size_t(chunk.total_compressed_size) <= file_size &&
           chunk_begin(chunk) <= file_size - size_t(chunk.total_compressed_size);
}

// A page of a column chunk.
struct PagePlace {
    PageHeader header;
    size_t at = 0;      // where its bytes start in the chunk, behind the header
    int64_t first = 0;  // its first row in the row group

    int64_t end() const noexcept { return first + header.num_values; }
    // The page with its header.
    size_t header_at() const noexcept { return at - header.hdr_len; }
    size_t stored() const noexcept { return header.hdr_len + size_t(header.compressed_size); }
};

// The pages of a column chunk.
struct ChunkLayout {
    bool has_dictionary = false;
    PagePlace dictionary;
    std::vector<PagePlace> data;  // in order, with all rows between them and none without rows
};

// Lists the pages of a chunk with so many rows. parse(at, header) reads the header at byte `at` of the chunk.
template <class Parse>
bool list_pages(const ChunkMeta& chunk, int64_t rows, Parse&& parse, ChunkLayout& out) {
    out.has_dictionary = false;
    out.data.clear();
    const size_t size = size_t(chunk.total_compressed_size);
    int64_t row = 0;
    for (size_t at = 0; at < size;) {
        PagePlace page;
        const PageHeader& header = page.header;
        if (!parse(at, page.header) || header.num_values < 0) return false;
        page.at = at + header.hdr_len;
        page.first = row;
        if (page.at > size || size_t(header.compressed_size) > size - page.at) return false;
        if (header.is_data()) {
            if (header.num_values > rows - row) return false;
            row += header.num_values;
            if (header.num_values) out.data.push_back(page);
        } else if (header.type == PAGE_DICTIONARY && !at) {
            out.has_dictionary = true;
            out.dictionary = page;
        } else {
            return false;
        }
        at = page.at + size_t(header.compressed_size);
    }
    return row == rows;
}

// Reads the page header at byte `at` of a chunk that is not in memory.
inline bool read_page_header(const MappedParquet& file, const ChunkMeta& chunk, size_t at, PageHeader& out) {
    const size_t begin = chunk_begin(chunk) + at, left = size_t(chunk.total_compressed_size) - at;
    std::array<uint8_t, 512> start;
    const size_t size = std::min(start.size(), left);
    if (!file.pread_exact(begin, start.data(), size)) return false;
    if (parse_page_header(start.data(), size, out)) return true;
    // Statistics with long strings make long headers.
    std::vector<uint8_t> more(std::min<size_t>(left, 64 << 10));
    return more.size() > size && file.pread_exact(begin, more.data(), more.size()) &&
           parse_page_header(more.data(), more.size(), out);
}

// Lists the pages of a chunk that is not in memory, and reads no more than their headers for that.
inline bool read_layout(const MappedParquet& file, int group, int column, ChunkLayout& out) {
    const RowGroupView rows = file.stored_group(group);
    const ChunkMeta& chunk = rows.columns[column];
    return readable(chunk, file.file_size()) &&
           list_pages(chunk, rows.num_rows,
                      [&](size_t at, PageHeader& header) { return read_page_header(file, chunk, at, header); }, out);
}

// Whether decimals are stored as big-endian numbers of a fixed length. Readers get them as 64-bit ones.
inline bool is_fixed_decimal(const ColumnMeta& column) noexcept {
    return column.physical_type == PT_FIXED_LEN_BYTE_ARRAY && column.is_decimal && column.type_length > 0 &&
           column.type_length <= 8;
}
// Bytes of a value in memory, or 0 for strings and for types that nothing here reads.
inline size_t value_width(const ColumnMeta& column) noexcept {
    switch (column.physical_type) {
        case PT_INT32: case PT_FLOAT: return 4;
        case PT_INT64: case PT_DOUBLE: return 8;
        default: return is_fixed_decimal(column) ? 8 : 0;
    }
}

// Turns big-endian numbers of `width` bytes into 64-bit ones. 16 bytes behind them must be readable.
inline void widen_decimals(const uint8_t* in, size_t width, int64_t count, int64_t* out) noexcept {
    const int empty = 64 - 8 * int(width);
    int64_t i = 0;
#if defined(__aarch64__)
    // The bytes go to the upper end of each half in reverse order, and the shift back extends the sign.
    uint8_t places[16];
    for (size_t k = 0; k < 16; ++k) places[k ^ 7] = uint8_t(k % 8 < width ? k / 8 * width + k % 8 : 255);
    const uint8x16_t order = vld1q_u8(places);
    const int64x2_t shift = vdupq_n_s64(-empty);
    for (; i + 2 <= count; i += 2, in += 2 * width)
        vst1q_s64(out + i, vshlq_s64(vreinterpretq_s64_u8(vqtbl1q_u8(vld1q_u8(in), order)), shift));
#endif
    for (; i < count; ++i, in += width) {
        uint64_t number = 0;
        for (size_t k = 0; k < width; ++k) number = number << 8 | in[k];
        out[i] = int64_t(number << empty) >> empty;
    }
}

// The next string of a PLAIN page or dictionary, or false if it does not end before `end`.
inline bool next_string(const uint8_t*& data, const uint8_t* end, std::string_view& out) noexcept {
    if (end - data < 4) return false;
    const uint32_t size = load_u32(data);
    data += 4;
    if (size_t(end - data) < size) return false;
    out = {reinterpret_cast<const char*>(data), size};
    data += size;
    return true;
}

// Values that follow each other in one page: a whole dictionary, or the rows of a data page that a reader wants.
struct ColumnPart {
    int64_t rows = 0;
    const uint8_t* data = nullptr;  // the first value, or the first run of indices
    const uint8_t* end = nullptr;   // of the values, or of all indices in the page
    bool plain = false;             // whether these are values and not indices of the dictionary
    bool to_end = true;             // whether they are the last ones of the page
    uint8_t width = 0;              // bits of an index
    uint32_t skip = 0;              // indices of earlier rows at the start of the first run

    IndexRuns indices() const noexcept { return {data, end, width, skip, to_end}; }
};

// Finds the values of a page that is in memory, without the levels that version 2 stores apart. False if there
// are nulls or if it has a layout that nothing here reads.
inline bool open_page(const ColumnMeta& column, const PageHeader& header, const uint8_t* bytes, size_t size,
                      ColumnPart& out) noexcept {
    const bool dictionary = header.type == PAGE_DICTIONARY;
    size_t at = 0;
    if (!dictionary && column.repetition_type != 0) {
        if (column.repetition_type != 1 || header.num_nulls) return false;
        if (header.type == PAGE_DATA_V1) {
            if (header.def_level_encoding != ENC_RLE) return false;
            at = skip_defined_levels(bytes, size, header.num_values);
            if (!at) return false;
        }
    }
    out = {};
    out.rows = header.num_values;
    out.data = bytes + at;
    out.end = bytes + size;
    if (header.encoding == ENC_PLAIN || (dictionary && header.encoding == ENC_PLAIN_DICTIONARY)) {
        out.plain = true;
        if (column.physical_type == PT_BYTE_ARRAY) return true;
        const size_t width = is_fixed_decimal(column) ? size_t(column.type_length) : value_width(column);
        return width && size - at == width * size_t(out.rows);
    }
    if (dictionary || (header.encoding != ENC_PLAIN_DICTIONARY && header.encoding != ENC_RLE_DICTIONARY) || at == size)
        return false;
    out.width = *out.data++;
    return out.width <= 32;
}

// The same, with decimals of fixed length written to `numbers`, which needs room for all of them.
inline bool open_page(const ColumnMeta& column, const PageHeader& header, const uint8_t* bytes, size_t size,
                      int64_t* numbers, ColumnPart& out) noexcept {
    if (!open_page(column, header, bytes, size, out)) return false;
    if (!out.plain || !is_fixed_decimal(column)) return true;
    widen_decimals(out.data, size_t(column.type_length), out.rows, numbers);
    out.data = reinterpret_cast<const uint8_t*>(numbers);
    out.end = out.data + size_t(out.rows) * 8;
    return true;
}

// Keeps `rows` rows of a whole page from its row `first` on. False if the page is damaged.
inline bool cut(const ColumnMeta& column, ColumnPart& part, int64_t first, int64_t rows) noexcept {
    part.to_end = first + rows == part.rows;
    part.rows = rows;
    if (!part.plain) {
        IndexRuns indices = part.indices();
        if (!skip_indices(indices, first)) return false;
        part.data = indices.data;
        part.skip = indices.skip;
        return true;
    }
    if (const size_t width = value_width(column)) {
        part.data += size_t(first) * width;
        part.end = part.data + size_t(rows) * width;
        return true;
    }
    const auto walk = [&](const uint8_t* at, int64_t strings) {
        std::string_view text;
        while (strings && next_string(at, part.end, text)) --strings;
        return strings ? nullptr : at;
    };
    part.data = walk(part.data, first);
    if (part.data && !part.to_end) part.end = walk(part.data, rows);
    return part.data && part.end;
}

// Some rows of a column.
struct ColumnView {
    bool good = false;                  // false if nothing here can read them
    ColumnPart dictionary;              // only there if some parts have indices
    std::span<const ColumnPart> parts;  // the rows, in order

    explicit operator bool() const noexcept { return good; }
};

// Reads a page that is to be decompressed into `memory`, and describes that. If it is not compressed, it is there
// after this, and block.src stays null. `stored` has to stay as it is until the end. False if the page is damaged.
inline bool read_page(const MappedParquet& file, const ChunkMeta& chunk, const PagePlace& page, PaddedBuffer& stored,
                      PaddedBuffer& memory, CompressedBlock& block) {
    const PageHeader& header = page.header;
    const size_t offset = chunk_begin(chunk) + page.at + size_t(header.level_bytes);
    const size_t bytes = size_t(header.compressed_size - header.level_bytes), size = header.value_bytes();
    block = {};
    uint8_t* const to = memory.reserve(size);
    if (chunk.codec == CODEC_UNCOMPRESSED || !header.compressed)
        return bytes == size && file.pread_exact(offset, to, size);
    uint8_t* const from = stored.reserve(bytes);
    if (!file.pread_exact(offset, from, bytes)) return false;
    block = {from, bytes, to, size, 0, chunk.codec == CODEC_SNAPPY};
    return true;
}

// A decompressed page with its memory.
struct DecodedPage {
    PaddedBuffer bytes, numbers;
    ColumnPart part;

    // Finds the values once the bytes are there.
    bool open(const ColumnMeta& column, const PageHeader& header) {
        int64_t* const to = is_fixed_decimal(column)
            ? reinterpret_cast<int64_t*>(numbers.reserve(size_t(header.num_values) * 8)) : nullptr;
        return open_page(column, header, bytes.reserve(header.value_bytes()), header.value_bytes(), to, part);
    }
    void release() noexcept {
        bytes.release();
        numbers.release();
    }
};

// A page that several lanes need, each for other rows. The first one to claim it decodes it for all.
class SharedPage {
public:
    // True if the caller has to decode page(), and then to publish() it in any case.
    bool claim() noexcept {
        uint8_t state = kEmpty;
        return state_.load(std::memory_order_relaxed) == kEmpty &&
               state_.compare_exchange_strong(state, kBusy, std::memory_order_acquire, std::memory_order_relaxed);
    }
    DecodedPage& page() noexcept { return page_; }
    void publish(bool good) noexcept { state_.store(good ? kReady : kBad, std::memory_order_release); }
    // Whether a lane is decoding it.
    bool is_busy() const noexcept { return state_.load(std::memory_order_acquire) == kBusy; }

    // The page once it is there, or null if it cannot be read. Somebody must have claimed it. A lane that has
    // claimed pages itself publishes those first, because others may be waiting for them.
    const DecodedPage* wait() const noexcept {
        uint8_t state;
        while ((state = state_.load(std::memory_order_acquire)) == kBusy) std::this_thread::yield();
        return state == kReady ? &page_ : nullptr;
    }

private:
    friend class SharedPages;
    enum : uint8_t { kEmpty, kBusy, kReady, kBad };

    std::atomic<uint8_t> state_{kEmpty};
    DecodedPage page_;
    std::mutex mutex_;  // guards the rest
    int users_ = 0;
    int64_t seen_ = 0;  // rows of users that are gone
};

// The layouts of a file's chunks, and those of their pages that lanes share. Each is there once somebody needs it.
class SharedPages {
public:
    struct Chunk {
        bool good = false;
        ChunkLayout layout;
        int64_t indexed_rows = 0;  // in pages that need the dictionary
        SharedPage dictionary;
        std::unique_ptr<SharedPage[]> data;
    };

    explicit SharedPages(const MappedParquet& file)
        : columns_(size_t(file.num_columns())), chunks_(size_t(file.stored_groups()) * columns_) {}
    ~SharedPages() {
        for (auto& chunk : chunks_) delete chunk.load(std::memory_order_relaxed);
    }
    SharedPages(const SharedPages&) = delete;
    SharedPages& operator=(const SharedPages&) = delete;

    // Any lane may ask. Several that ask at once for the first time all read the headers, and one result is kept.
    Chunk& chunk(const MappedParquet& file, int group, int column) {
        std::atomic<Chunk*>& known = chunks_[size_t(group) * columns_ + size_t(column)];
        if (Chunk* const chunk = known.load(std::memory_order_acquire)) return *chunk;
        auto chunk = std::make_unique<Chunk>();
        chunk->good = read_layout(file, group, column, chunk->layout);
        if (chunk->good) {
            chunk->data = std::make_unique<SharedPage[]>(chunk->layout.data.size());
            for (const PagePlace& page : chunk->layout.data)
                if (page.header.encoding != ENC_PLAIN) chunk->indexed_rows += page.header.num_values;
        }
        Chunk* other = nullptr;
        return known.compare_exchange_strong(other, chunk.get(), std::memory_order_acq_rel) ? *chunk.release() : *other;
    }

    // Between these two calls a page stays in memory once it is there. When it has no users and they have seen all
    // of its `total` rows between them, it is dropped. It is decoded again if somebody still asks for it.
    void pin(SharedPage& page) noexcept {
        std::lock_guard lock(page.mutex_);
        if (!page.users_++ && is_ready(page)) idle_ -= size(page);
    }
    void release(SharedPage& page, int64_t rows, int64_t total) noexcept {
        std::lock_guard lock(page.mutex_);
        page.seen_ += rows;
        if (--page.users_ || !is_ready(page)) return;
        // Plans skip rows that they do not need, and then the others may never be asked for.
        if (page.seen_ < total && (idle_ += size(page)) <= kMaxIdle) return;
        if (page.seen_ < total) idle_ -= size(page);
        page.page_.release();
        page.seen_ = 0;
        page.state_.store(SharedPage::kEmpty, std::memory_order_relaxed);
    }

private:
    static constexpr int64_t kMaxIdle = 512 << 20;

    static bool is_ready(const SharedPage& page) noexcept {
        return page.state_.load(std::memory_order_relaxed) == SharedPage::kReady;
    }
    static int64_t size(const SharedPage& page) noexcept { return page.page_.part.end - page.page_.part.data; }

    size_t columns_;
    std::vector<std::atomic<Chunk*>> chunks_;
    std::atomic<int64_t> idle_{0};  // bytes of pages without users
};

// Lets lanes share the pages of a file. If it has row groups of more than `most` rows, it shows them in pieces of
// up to `rows` rows.
inline void share_pages(MappedParquet& file, int64_t most, int64_t rows) {
    file.split(most, rows, std::make_shared<SharedPages>(file));
}

// A column chunk of a file whose lanes share pages.
struct ChunkPlace {
    const MappedParquet* file = nullptr;
    int group = 0, column = 0;

    const SharedPages::Chunk& pages() const { return file->shared_pages()->chunk(*file, group, column); }
};

// Makes sure that the page headers of these chunks are known, before a single lane asks for one after the other.
inline void read_layouts(std::span<const ChunkPlace> chunks) {
    // Small reads of one file wait for each other, so more lanes would not be faster.
    const unsigned lanes = std::min(unsigned((chunks.size() + 31) / 32), std::min(4u, detail::parallel::hardware_lanes()));
    std::atomic<size_t> next{0};
    if (lanes) detail::parallel::run_lanes(lanes, [&](unsigned) {
        for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < chunks.size();) chunks[i].pages();
    });
}

// The pages of the first chunk of a column that has rows. Writers that put one of a column's chunks into a single
// data page do so with nearly all of them, so that there is no need to look at the others. Null without rows.
inline const SharedPages::Chunk* first_chunk(const MappedParquet& file, int column) {
    for (int group = 0; group < file.stored_groups(); ++group)
        if (file.stored_group(group).num_rows) return &ChunkPlace{&file, group, column}.pages();
    return nullptr;
}

// Keeps shared pages in memory.
class PagePins {
public:
    PagePins() = default;
    PagePins(PagePins&&) = default;
    PagePins& operator=(PagePins&& other) noexcept {
        clear();
        owner_ = std::move(other.owner_);
        pins_.swap(other.pins_);
        return *this;
    }
    ~PagePins() { clear(); }

    // For `rows` of the `total` rows that need the page.
    void add(const std::shared_ptr<SharedPages>& owner, SharedPage& page, int64_t rows, int64_t total) {
        owner_ = owner;
        pins_.push_back({&page, rows, total});
        owner->pin(page);
    }
    void clear() noexcept {
        for (const Pin& pin : pins_) owner_->release(*pin.page, pin.rows, pin.total);
        pins_.clear();
        owner_.reset();
    }

private:
    struct Pin {
        SharedPage* page;
        int64_t rows, total;
    };
    std::shared_ptr<SharedPages> owner_;
    std::vector<Pin> pins_;
};

// Columns of a row group that a stream should decode.
struct RowGroupRequest {
    const MappedParquet* file = nullptr;
    int row_group = 0;
    std::span<const int> columns;

    RowRange range() const noexcept { return file->range(row_group); }
};

// Decoded columns of one row group, or of some of its rows. Each lane has its own.
//
// Small reads of one file wait for each other in the kernel: sixteen lanes reading 18 KiB at a time
// are slower than one lane. So a query names the columns it is going to use, and those stored close
// together are read with one call.
class RowGroupPages {
public:
    // Makes the columns ready for get(). `rows` is the number of a row group or a RowRange. The pages stay valid
    // until a call for other rows.
    template <class Rows>
    void load(const MappedParquet& file, const Rows& rows, std::span<const int> columns) {
        Pending work;
        read(file, file.range(rows), columns, work);
        finish(work, decompress(work));
    }
    template <class Rows>
    void load(const MappedParquet& file, const Rows& rows, std::initializer_list<int> columns) {
        load(file, rows, std::span(columns.begin(), columns.size()));
    }

    // One column, which need not have been named before.
    template <class Rows>
    ColumnView get(const MappedParquet& file, const Rows& rows, int column) {
        if (!sealed_) load(file, rows, std::span(&column, 1));
        for (size_t i = 0; i < count_; ++i)
            if (columns_[i] == column) return views_[i];
        return {};
    }

    // Gives up the pages, so that the next ones can use their memory.
    void clear() noexcept {
        pins_.clear();
        file_ = nullptr;
    }

    // Hands over the pages, which stay where they are.
    RowGroupPages take() {
        RowGroupPages out = std::move(*this);
        file_ = nullptr;
        return out;
    }

private:
    template <class Request, class Next, class Visit>
    friend bool stream_whole_row_groups(Request&, Next&&, Visit&&);
    template <class Request> friend class RowGroupStream;

    static constexpr size_t kMaxColumns = 32;    // of one row group; others count as unreadable
    static constexpr size_t kMaxGap = 64 << 10;  // reading this much for nothing costs as much as a call

    struct Memory {
        PaddedBuffer stored, decoded, numbers;
        std::vector<ColumnPart> parts;
    };
    struct Bytes {
        size_t begin = 0, end = 0;  // in the file
        size_t at = 0;              // in memory
    };
    struct Page {
        size_t column = 0;               // its place in columns_
        PagePlace place;
        const uint8_t* bytes = nullptr;  // null if it is damaged, or not there yet
        SharedPage* shared = nullptr;    // if other lanes may need it, too
        int64_t skip = 0, rows = 0;      // which of its rows are wanted
    };
    // Pages of the columns from `first` on, and those of them that have to be decompressed before they can be used.
    struct Pending {
        std::vector<Page> pages;
        std::vector<CompressedBlock> blocks;
        size_t first = 0;
    };

    // Shared pages that this lane has claimed. Others may be waiting for them, so an exception must not leave any.
    class Claims {
    public:
        ~Claims() {
            for (const Claim& claim : claims_)
                if (claim.page) claim.page->publish(false);
        }
        // Returns room for the compressed bytes.
        PaddedBuffer& add(SharedPage& page) noexcept {
            Claim& claim = find(nullptr);
            claim.page = &page;
            return claim.stored;
        }
        void publish(SharedPage& page, bool good) noexcept {
            find(&page).page = nullptr;
            page.publish(good);
        }

    private:
        struct Claim {
            SharedPage* page = nullptr;
            PaddedBuffer stored;
        };
        Claim& find(const SharedPage* page) noexcept { return claims_[claims_[0].page == page ? 0 : 1]; }

        std::array<Claim, 2> claims_;  // no more than that are under way at a time
    };

    const ColumnMeta& column_of(const Page& page) const noexcept { return file_->column(columns_[page.column]); }

    // Finds the pages of the columns that are not there yet, and reads those that no other lane needs.
    void read(const MappedParquet& file, const RowRange& rows, std::span<const int> columns, Pending& work) {
        if (file_ != &file || rows_ != rows) {
            pins_.clear();
            file_ = &file;
            rows_ = rows;
            count_ = loads_ = 0;
        }
        work.pages.clear();
        work.blocks.clear();
        work.first = count_;
        for (const int column : columns) {
            const auto end = columns_.begin() + count_;
            if (std::find(columns_.begin(), end, column) != end || count_ == kMaxColumns) continue;
            columns_[count_] = column;
            views_[count_++] = {};
        }
        if (count_ == work.first) return;
        if (!rows.rows) {
            for (size_t i = work.first; i < count_; ++i) views_[i].good = true;
            return;
        }
        if (loads_ == memory_.size()) memory_.push_back(std::make_unique<Memory>());
        Memory& memory = *memory_[loads_++];
        const RowGroupView group = file.stored_group(rows.group);
        if (file.is_whole(rows)) find_all_pages(group, memory, work);
        else find_pages(group, memory, work);
        begin_decompressing(group, memory, work);
    }

    // The pages of a whole row group are listed once they are in memory.
    void find_all_pages(const RowGroupView& group, Memory& memory, Pending& work) {
        std::array<Bytes, kMaxColumns> chunks{};
        for (size_t i = work.first; i < count_; ++i) {
            const ChunkMeta& chunk = group.columns[columns_[i]];
            if (!readable(chunk, file_->file_size())) continue;
            chunks[i].begin = chunk_begin(chunk);
            chunks[i].end = chunks[i].begin + size_t(chunk.total_compressed_size);
        }
        const uint8_t* const stored = read_bytes(chunks, work.first, memory);
        for (size_t i = work.first; stored && i < count_; ++i) {
            const uint8_t* const begin = stored + chunks[i].at;
            const size_t size = chunks[i].end - chunks[i].begin;
            const auto parse = [&](size_t at, PageHeader& header) {
                return parse_page_header(begin + at, size - at, header);
            };
            if (!size || !list_pages(group.columns[columns_[i]], group.num_rows, parse, layout_)) continue;
            if (layout_.has_dictionary) work.pages.push_back({i, layout_.dictionary, begin + layout_.dictionary.at});
            for (const PagePlace& page : layout_.data)
                work.pages.push_back({i, page, begin + page.at, nullptr, 0, page.header.num_values});
        }
    }

    // Of a part of a row group, only the pages that reach into it are wanted. Those that lie in it follow each other,
    // and the others are shared like the dictionary.
    void find_pages(const RowGroupView& group, Memory& memory, Pending& work) {
        const std::shared_ptr<SharedPages>& shared = file_->shared_pages();
        const int64_t end = rows_.first + rows_.rows;
        std::array<Bytes, kMaxColumns> own{};
        for (size_t i = work.first; i < count_; ++i) {
            SharedPages::Chunk& chunk = shared->chunk(*file_, rows_.group, columns_[i]);
            if (!chunk.good) continue;
            const std::vector<PagePlace>& pages = chunk.layout.data;
            auto page = std::partition_point(pages.begin(), pages.end(),
                                             [&](const PagePlace& p) { return p.end() <= rows_.first; });
            const size_t dictionary = work.pages.size();
            work.pages.push_back({i, chunk.layout.dictionary, nullptr, &chunk.dictionary});
            int64_t indexed = 0;
            for (; page != pages.end() && page->first < end; ++page) {
                const int64_t first = std::max(page->first, rows_.first), count = std::min(page->end(), end) - first;
                if (page->header.encoding != ENC_PLAIN) indexed += count;
                SharedPage* other = nullptr;
                if (count < page->header.num_values) {
                    other = &chunk.data[size_t(page - pages.begin())];
                    pins_.add(shared, *other, count, page->header.num_values);
                } else {
                    const size_t at = chunk_begin(group.columns[columns_[i]]) + page->at;
                    if (!own[i].end) own[i].begin = at;
                    own[i].end = at + size_t(page->header.compressed_size);
                }
                work.pages.push_back({i, *page, nullptr, other, first - page->first, count});
            }
            if (indexed && chunk.layout.has_dictionary) pins_.add(shared, chunk.dictionary, indexed, chunk.indexed_rows);
            else work.pages.erase(work.pages.begin() + ptrdiff_t(dictionary));
        }
        const uint8_t* const stored = read_bytes(own, work.first, memory);
        for (Page& page : work.pages) {
            if (page.shared || !stored) continue;
            const Bytes& bytes = own[page.column];
            page.bytes = stored + bytes.at + (chunk_begin(group.columns[columns_[page.column]]) + page.place.at - bytes.begin);
        }
    }

    // Reads these bytes of the columns from `first` on with few calls and notes where they are. Null if that fails
    // or if there are none.
    const uint8_t* read_bytes(std::array<Bytes, kMaxColumns>& columns, size_t first, Memory& memory) const {
        std::array<Bytes, kMaxColumns> calls;
        std::array<size_t, kMaxColumns> order;
        size_t wanted = 0, used = 0, total = 0;
        for (size_t i = first; i < count_; ++i)
            if (columns[i].end) order[wanted++] = i;
        std::sort(order.begin(), order.begin() + ptrdiff_t(wanted),
                  [&](size_t a, size_t b) { return columns[a].begin < columns[b].begin; });
        for (size_t k = 0; k < wanted; ++k) {
            Bytes& bytes = columns[order[k]];
            if (used && bytes.begin <= calls[used - 1].end + kMaxGap) {
                Bytes& last = calls[used - 1];
                total += std::max(bytes.end, last.end) - last.end;
                last.end = std::max(bytes.end, last.end);
            } else {
                calls[used++] = {bytes.begin, bytes.end, total};
                total += bytes.end - bytes.begin;
            }
            bytes.at = calls[used - 1].at + (bytes.begin - calls[used - 1].begin);
        }
        if (!total) return nullptr;
        uint8_t* const stored = memory.stored.reserve(total);
        for (size_t c = 0; c < used; ++c)
            if (!file_->pread_exact(calls[c].begin, stored + calls[c].at, calls[c].end - calls[c].begin)) return nullptr;
        return stored;
    }

    // Lists what has to be decompressed. Other pages are ready after this.
    void begin_decompressing(const RowGroupView& group, Memory& memory, Pending& work) const {
        const auto codec = [&](const Page& page) {
            return page.place.header.compressed ? group.columns[columns_[page.column]].codec : CODEC_UNCOMPRESSED;
        };
        const auto room = [](const PageHeader& header) { return (header.value_bytes() + 63) & ~size_t(63); };
        size_t total = 0;
        for (const Page& page : work.pages)
            if (page.bytes && codec(page) != CODEC_UNCOMPRESSED) total += room(page.place.header);
        uint8_t* to = total ? memory.decoded.reserve(total) : nullptr;
        for (Page& page : work.pages) {
            if (!page.bytes) continue;
            const PageHeader& header = page.place.header;
            const uint8_t* const from = page.bytes + header.level_bytes;
            const size_t stored = size_t(header.compressed_size - header.level_bytes), size = header.value_bytes();
            if (codec(page) == CODEC_UNCOMPRESSED) {
                page.bytes = stored == size ? from : nullptr;
                continue;
            }
            const bool snappy = codec(page) == CODEC_SNAPPY;
            const RawSlice raw = snappy ? RawSlice{} : try_zstd_raw_slice(from, stored);
            if (raw.data && raw.size == size) {
                page.bytes = raw.data;
            } else {
                page.bytes = to;
                work.blocks.push_back({from, stored, to, size, 0, snappy});
            }
            to += room(header);
        }
    }

    // Decompresses the blocks, and shared pages that nobody has begun. False if one of the blocks is damaged.
    bool decompress(Pending& work) {
        if (work.pages.empty()) return true;
        constexpr size_t kOwn = SIZE_MAX;
        const RowGroupView group = file_->stored_group(rows_.group);
        Claims claims;
        size_t next_page = 0, next_block = 0;
        bool good = true;
        const auto publish = [&](const Page& page, bool decoded) {
            claims.publish(*page.shared, decoded && page.shared->page().open(column_of(page), page.place.header));
        };
        decompress_each(
            [&](CompressedBlock& block) {
                while (next_page < work.pages.size()) {
                    const Page& page = work.pages[next_page++];
                    if (!page.shared || !page.shared->claim()) continue;
                    PaddedBuffer& stored = claims.add(*page.shared);
                    const bool there = read_page(*file_, group.columns[columns_[page.column]], page.place, stored,
                                                 page.shared->page().bytes, block);
                    if (there && block.src) {
                        block.tag = next_page - 1;
                        return true;
                    }
                    publish(page, there);
                }
                if (next_block == work.blocks.size()) return false;
                block = work.blocks[next_block++];
                block.tag = kOwn;
                return true;
            },
            [&](const CompressedBlock& block, bool decoded) {
                if (block.tag == kOwn) good &= decoded;
                else publish(work.pages[block.tag], decoded);
            });
        return good;
    }

    // Whether no other lane is decoding any of these pages.
    static bool is_ready(const Pending& work) noexcept {
        return std::none_of(work.pages.begin(), work.pages.end(),
                            [](const Page& page) { return page.shared && page.shared->is_busy(); });
    }

    // Makes the views once everything is decompressed. If one block is damaged, none of these columns can be used.
    // The query gives up anyway.
    void finish(const Pending& work, bool good) {
        if (!good || work.pages.empty()) return;
        Memory& memory = *memory_[loads_ - 1];
        const auto decimals = [&](const Page& page) {
            return !page.shared && is_fixed_decimal(column_of(page)) ? size_t(page.place.header.num_values) : 0;
        };
        size_t total = 0;
        for (const Page& page : work.pages) total += decimals(page);
        auto* numbers = total ? reinterpret_cast<int64_t*>(memory.numbers.reserve(total * 8)) : nullptr;
        memory.parts.clear();
        memory.parts.reserve(work.pages.size());  // the views need them to stay where they are
        for (size_t k = 0; k < work.pages.size();) {
            const size_t column = work.pages[k].column, first = memory.parts.size();
            ColumnView view;
            view.good = true;
            for (; k < work.pages.size() && work.pages[k].column == column; ++k) {
                const Page& page = work.pages[k];
                ColumnPart part;
                view.good = view.good && open(page, numbers, part);
                numbers += decimals(page);
                if (page.place.header.type == PAGE_DICTIONARY) {
                    view.dictionary = part;
                } else if (view.good) {
                    view.good = (part.plain || view.dictionary.plain) && cut(column_of(page), part, page.skip, page.rows);
                    memory.parts.push_back(part);
                }
            }
            view.parts = std::span(memory.parts).subspan(first);
            if (view.good) views_[column] = view;
        }
    }
    bool open(const Page& page, int64_t* numbers, ColumnPart& out) const noexcept {
        if (!page.shared) {
            const PageHeader& header = page.place.header;
            return page.bytes && open_page(column_of(page), header, page.bytes, header.value_bytes(), numbers, out);
        }
        const DecodedPage* const decoded = page.shared->wait();
        if (decoded) out = decoded->part;
        return decoded;
    }

    const MappedParquet* file_ = nullptr;
    RowRange rows_;
    bool sealed_ = false;  // get() must not load anything
    size_t count_ = 0, loads_ = 0;
    std::array<int, kMaxColumns> columns_;
    std::array<ColumnView, kMaxColumns> views_;
    std::vector<std::unique_ptr<Memory>> memory_;  // one per load of this row group
    PagePins pins_;
    ChunkLayout layout_;  // of the chunk at hand
};

// Streams row groups, beginning with `request`, until there are no more or until it holds one that is only a part of
// a stored one. Returns whether that is so.
template <class Request, class Next, class Visit>
bool stream_whole_row_groups(Request& request, Next&& next, Visit&& visit) {
    struct Slot {
        Request request;
        RowGroupPages pages;
        RowGroupPages::Pending work;
        size_t started = 0, finished = 0;  // of the blocks in `work`
        bool good = true;
    };
    // A row group starts only when all pages of the one before have, and then at most one is unfinished.
    Slot slots[2];
    int current = 0;
    bool waiting = true;  // `request` has not started
    const auto open = [&](Slot& s) {
        s.request = request;
        s.started = s.finished = 0;
        s.good = s.pages.sealed_ = true;
        s.pages.read(*request.file, request.range(), request.columns, s.work);
        if (!s.work.blocks.empty()) return;
        s.pages.finish(s.work, true);
        visit(s.request, s.pages);
    };
    decompress_each(
        [&](CompressedBlock& block) {
            while (slots[current].started == slots[current].work.blocks.size()) {
                if (!waiting && !(waiting = next(request))) return false;
                if (!request.file->is_whole(request.range())) return false;
                waiting = false;
                if (slots[current].finished < slots[current].work.blocks.size()) current ^= 1;
                open(slots[current]);
            }
            Slot& s = slots[current];
            block = s.work.blocks[s.started];
            block.tag = s.started++ << 1 | size_t(current);
            return true;
        },
        [&](const CompressedBlock& block, bool decompressed) {
            Slot& s = slots[block.tag & 1];
            s.good &= decompressed;
            if (++s.finished < s.work.blocks.size()) return;
            s.pages.finish(s.work, s.good);
            visit(s.request, s.pages);
        });
    return waiting;
}

// Decodes many row groups with one or more lanes, which all call the same functions. While they are whole ones, a lane
// has two pages under way until the end, also from different row groups or files, so that no page is decoded alone
// for want of a partner.
//   next(Request&) -> bool                  false after the last one
//   visit(const Request&, RowGroupPages&)   gets the requested columns; others count as unreadable.
//                                           It may take() the pages.
// A part of a row group may need a page that another lane is decoding. Then the lane goes on with other parts, and the
// first one that is free once the page is there does the rest. So visit() may get what the next() of any lane returned.
// The decoder is in use during visit(), which therefore must not decompress anything itself.
template <class Request = RowGroupRequest> class RowGroupStream {
public:
    template <class Next, class Visit> void run(Next&& next, Visit&& visit) {
        start(next, visit);
        finish(visit);
    }
    // The same in two steps. The first one ends when next() returns false, and may leave parts for the second.
    template <class Next, class Visit> void start(Next&& next, Visit&& visit) {
        Request request;
        std::unique_ptr<Part> part;
        for (bool more = next(request); more;) {
            if (request.file->is_whole(request.range())) {
                more = stream_whole_row_groups(request, next, visit);
                continue;
            }
            if (!part) part = std::make_unique<Part>();
            part->request = request;
            part->pages.sealed_ = true;
            part->pages.read(*request.file, request.range(), request.columns, part->work);
            part->good = part->pages.decompress(part->work);
            if (part->pages.is_ready(part->work)) visit_part(*part, visit);
            else add(std::move(part));
            visit_parts(kMostParts, visit);
            more = next(request);
        }
    }
    template <class Visit> void finish(Visit&& visit) { visit_parts(0, visit); }

private:
    struct Part {
        Request request;
        RowGroupPages pages;
        RowGroupPages::Pending work;
        bool good = true;
    };
    static constexpr size_t kMostParts = 64;  // that wait for pages, because those that they have take memory

    void add(std::unique_ptr<Part> part) {
        std::lock_guard lock(mutex_);
        parts_.push_back(std::move(part));
        count_.store(parts_.size(), std::memory_order_relaxed);
    }
    std::unique_ptr<Part> take_ready() {
        if (!count_.load(std::memory_order_relaxed)) return nullptr;
        std::lock_guard lock(mutex_);
        const auto found = std::find_if(parts_.begin(), parts_.end(),
                                        [](const auto& part) { return part->pages.is_ready(part->work); });
        if (found == parts_.end()) return nullptr;
        std::unique_ptr<Part> part = std::move(*found);
        parts_.erase(found);
        count_.store(parts_.size(), std::memory_order_relaxed);
        return part;
    }
    // Visits parts that have got their pages, and waits as long as more than `most` have not.
    template <class Visit> void visit_parts(size_t most, Visit& visit) {
        for (;;) {
            if (const auto part = take_ready()) visit_part(*part, visit);
            else if (count_.load(std::memory_order_relaxed) <= most) return;
            else std::this_thread::yield();
        }
    }
    template <class Visit> static void visit_part(Part& part, Visit& visit) {
        part.pages.finish(part.work, part.good);
        visit(part.request, part.pages);
        part.pages.clear();
    }

    std::mutex mutex_;
    std::vector<std::unique_ptr<Part>> parts_;
    std::atomic<size_t> count_{0};
};

// Only the dictionary of a stored row group, for when its values are enough. False if it has none.
inline bool read_dictionary(const MappedParquet& file, int group, int column, DecodedPage& out) {
    const ChunkMeta& chunk = file.stored_group(group).columns[column];
    if (!readable(chunk, file.file_size())) return false;
    PagePlace page;
    if (!read_page_header(file, chunk, 0, page.header) || page.header.type != PAGE_DICTIONARY) return false;
    page.at = page.header.hdr_len;
    if (page.header.num_values < 0 ||
        page.at + size_t(page.header.compressed_size) > size_t(chunk.total_compressed_size)) return false;
    PaddedBuffer stored;
    CompressedBlock block;
    return read_page(file, chunk, page, stored, out.bytes, block) && (!block.src || decompress(block)) &&
           out.open(file.column(column), page.header);
}

} // namespace ma::parquet_scan::fast
