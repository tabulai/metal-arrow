#pragma once
// Reads and decodes the column chunks of one row group at a time.

#include "zstd_fast.hpp"

#include <initializer_list>
#include <memory>
#include <span>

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

    Memory memory_;
};

// A Zstd frame to decompress. `src` must lie in a PaddedBuffer.
struct ZstdFrame {
    const uint8_t* src;
    size_t src_len;
    uint8_t* dst;
    size_t dst_len;
};

// For the frames that the tuned decoder refuses.
inline bool decompress_with_library(const ZstdFrame& f) noexcept {
    const size_t n = ZSTD_decompressDCtx(thread_dctx(), f.dst, f.dst_len, f.src, f.src_len);
    return !ZSTD_isError(n) && n == f.dst_len;
}

inline bool decompress_frames(const ZstdFrame* frames, size_t count) noexcept {
    bool good = true;
#if defined(__aarch64__)
    size_t next = 0;
    zfast::decode_frames(
        [&](zfast::Lane&, zfast::Frame& out) {
            if (next == count) return false;
            const ZstdFrame& f = frames[next];
            out = {f.src, f.src_len, f.dst, f.dst_len, 0, int64_t(next++)};
            return true;
        },
        [&](const zfast::Frame& f, bool decoded, const uint8_t*) {
            if (!decoded && !decompress_with_library(frames[f.tag])) good = false;
        });
#else
    for (size_t i = 0; i < count; ++i) good = decompress_with_library(frames[i]) && good;
#endif
    return good;
}

inline size_t chunk_begin(const ChunkMeta& chunk) noexcept {
    return size_t(chunk.has_dict_offset ? chunk.dictionary_page_offset : chunk.data_page_offset);
}

inline bool readable(const ChunkMeta& chunk, size_t file_size) noexcept {
    return (chunk.codec == CODEC_ZSTD || chunk.codec == CODEC_UNCOMPRESSED) && chunk.total_compressed_size > 0 &&
           chunk.data_page_offset > 0 &&
           (!chunk.has_dict_offset ||
            (chunk.dictionary_page_offset > 0 && chunk.dictionary_page_offset < chunk.data_page_offset)) &&
           size_t(chunk.total_compressed_size) <= file_size &&
           chunk_begin(chunk) <= file_size - size_t(chunk.total_compressed_size);
}

// False if the first page shows that a chunk has several. Many writers split them, and nothing here reads such chunks.
inline bool may_be_one_page(const MappedParquet& file, int row_group, int column) noexcept {
    const RowGroupView group = file.row_group(row_group);
    const ChunkMeta& chunk = group.columns[column];
    if (!readable(chunk, file.file_size())) return false;
    std::array<uint8_t, 256> start;
    const size_t at = std::min(size_t(chunk.data_page_offset), file.file_size());
    const size_t size = std::min(start.size(), file.file_size() - at);
    PageHeader page{};
    return !file.pread_exact(at, start.data(), size) || !parse_page_header(start.data(), size, page) ||
           (page.type == PAGE_DATA_V1 && page.num_values == group.num_rows);
}

// The pages of a column chunk that has at most one dictionary page and exactly one data page.
struct ChunkPages {
    const uint8_t* dictionary = nullptr;  // null without a dictionary
    const uint8_t* data = nullptr;        // null if the chunk is not like that or cannot be read
    PageHeader dictionary_header{}, header{};
};

// Decoded columns of one row group. Each lane has its own.
//
// Small reads of one file wait for each other in the kernel: sixteen lanes reading 18 KiB at a time
// are slower than one lane. So a query names the columns it is going to use, and those stored close
// together are read with one call.
class RowGroupPages {
public:
    // Makes the columns ready for get(). Their pages stay valid until a call for another row group.
    void load(const MappedParquet& file, int row_group, std::span<const int> columns) {
        Pending work;
        read(file, row_group, columns.data(), columns.size(), work);
        if (work.count && !decompress_frames(work.frames.data(), work.count)) discard(work);
    }
    void load(const MappedParquet& file, int row_group, std::initializer_list<int> columns) {
        load(file, row_group, std::span(columns.begin(), columns.size()));
    }

    // The pages of one column, which need not have been named before.
    ChunkPages get(const MappedParquet& file, int row_group, int column) {
        if (!sealed_) load(file, row_group, std::span(&column, 1));
        for (size_t i = 0; i < count_; ++i)
            if (columns_[i] == column) return pages_[i];
        return {};
    }

    // Hands over the pages, which stay where they are.
    RowGroupPages take() {
        RowGroupPages out = std::move(*this);
        file_ = nullptr;
        return out;
    }

private:
    template <class Next, class Visit>
    friend void stream_row_groups(Next&&, Visit&&);

    static constexpr size_t kMaxColumns = 32;    // of one row group; others count as unreadable
    static constexpr size_t kMaxGap = 64 << 10;  // reading this much for nothing costs as much as a call
    static constexpr size_t kAbsent = SIZE_MAX;

    struct Range {
        size_t begin, end;  // in the file
        size_t at;          // in memory
    };
    struct Memory {
        PaddedBuffer stored, decoded;
    };
    // What has to be decompressed before the columns from `first` on can be used.
    struct Pending {
        std::array<ZstdFrame, 2 * kMaxColumns> frames;
        size_t count = 0, first = 0;
    };

    // If one page is damaged, none of these columns can be used. The query gives up anyway.
    void discard(const Pending& work) noexcept {
        for (size_t i = work.first; i < count_; ++i) pages_[i] = {};
    }

    // Reads the columns that are not there yet.
    void read(const MappedParquet& file, int row_group, const int* columns, size_t count, Pending& work) {
        if (file_ != &file || row_group_ != row_group) {
            file_ = &file;
            row_group_ = row_group;
            count_ = loads_ = 0;
        }
        work.first = count_;
        for (size_t i = 0; i < count; ++i) {
            const auto end = columns_.begin() + count_;
            if (std::find(columns_.begin(), end, columns[i]) != end || count_ == kMaxColumns) continue;
            columns_[count_] = columns[i];
            pages_[count_++] = {};
        }
        if (count_ == work.first) return;
        const RowGroupView group = file.row_group(row_group);
        if (loads_ == memory_.size()) memory_.push_back(std::make_unique<Memory>());
        Memory& memory = *memory_[loads_++];
        if (const uint8_t* stored = read_chunks(file, group, work.first, memory)) find_pages(group, stored, memory, work);
    }

    // Reads the chunks from `first` on with few calls and notes where each one is.
    const uint8_t* read_chunks(const MappedParquet& file, const RowGroupView& group, size_t first, Memory& memory) {
        std::array<Range, kMaxColumns> ranges;
        std::array<size_t, kMaxColumns> order;
        size_t wanted = 0, used = 0, total = 0;
        for (size_t i = first; i < count_; ++i) {
            at_[i] = kAbsent;
            if (readable(group.columns[columns_[i]], file.file_size())) order[wanted++] = i;
        }
        auto begin_of = [&](size_t i) { return chunk_begin(group.columns[columns_[i]]); };
        std::sort(order.begin(), order.begin() + wanted, [&](size_t a, size_t b) { return begin_of(a) < begin_of(b); });
        for (size_t k = 0; k < wanted; ++k) {
            const size_t begin = begin_of(order[k]);
            const size_t end = begin + size_t(group.columns[columns_[order[k]]].total_compressed_size);
            if (used && begin <= ranges[used - 1].end + kMaxGap) {
                Range& last = ranges[used - 1];
                total += std::max(end, last.end) - last.end;
                last.end = std::max(end, last.end);
            } else {
                ranges[used++] = {begin, end, total};
                total += end - begin;
            }
            at_[order[k]] = ranges[used - 1].at + (begin - ranges[used - 1].begin);
        }
        if (!total) return nullptr;
        uint8_t* const stored = memory.stored.reserve(total);
        for (size_t r = 0; r < used; ++r)
            if (!file.pread_exact(ranges[r].begin, stored + ranges[r].at, ranges[r].end - ranges[r].begin))
                return nullptr;
        return stored;
    }

    // Points `pages_` at the pages and lists those that need decompressing.
    void find_pages(const RowGroupView& group, const uint8_t* stored, Memory& memory, Pending& work) {
        // Where in memory.decoded each frame goes, and who points there.
        std::array<std::pair<size_t, const uint8_t**>, 2 * kMaxColumns> targets;
        auto& frames = work.frames;
        size_t used = 0, total = 0;
        for (size_t i = work.first; i < count_; ++i) {
            if (at_[i] == kAbsent) continue;
            const ChunkMeta& chunk = group.columns[columns_[i]];
            const uint8_t* const begin = stored + at_[i];
            const size_t size = size_t(chunk.total_compressed_size), used_before = used, total_before = total;
            size_t at = 0;
            auto page = [&](PageHeader& h, int32_t type, const uint8_t*& out) {
                if (!parse_page_header(begin + at, size - at, h) || h.type != type) return false;
                at += h.hdr_len;
                if (size_t(h.compressed_size) > size - at) return false;
                const uint8_t* const src = begin + at;
                const size_t src_len = size_t(h.compressed_size), raw_len = size_t(h.uncompressed_size);
                at += src_len;
                if (chunk.codec == CODEC_UNCOMPRESSED) {
                    out = src;
                    return src_len == raw_len;
                }
                if (const RawSlice raw = try_zstd_raw_slice(src, src_len); raw.data && raw.size == raw_len) {
                    out = raw.data;
                    return true;
                }
                frames[used] = {src, src_len, nullptr, raw_len};
                targets[used++] = {total, &out};
                total += (raw_len + 63) & ~size_t(63);
                return true;
            };
            ChunkPages& out = pages_[i];
            const bool ok = (!chunk.has_dict_offset ||
                             (page(out.dictionary_header, PAGE_DICTIONARY, out.dictionary) &&
                              out.dictionary_header.num_values > 0 &&
                              int64_t(chunk_begin(chunk) + at) == chunk.data_page_offset)) &&
                            page(out.header, PAGE_DATA_V1, out.data) && out.header.num_values == group.num_rows &&
                            at == size;
            if (!ok) {
                out = {};
                used = used_before;
                total = total_before;
            }
        }
        work.count = used;
        if (!used) return;
        uint8_t* const decoded = memory.decoded.reserve(total);
        for (size_t k = 0; k < used; ++k) *targets[k].second = frames[k].dst = decoded + targets[k].first;
    }

    const MappedParquet* file_ = nullptr;
    int row_group_ = -1;
    bool sealed_ = false;  // get() must not load anything
    size_t count_ = 0, loads_ = 0;
    std::array<int, kMaxColumns> columns_;
    std::array<size_t, kMaxColumns> at_;
    std::array<ChunkPages, kMaxColumns> pages_;
    std::vector<std::unique_ptr<Memory>> memory_;  // one per load of this row group
};

// Columns of a row group that a stream should decode.
struct RowGroupRequest {
    const MappedParquet* file = nullptr;
    int row_group = 0;
    std::span<const int> columns;
};

// Decodes many row groups on the calling thread. Two pages are under way until the end, also from
// different row groups or files, so that no page is decoded alone for want of a partner.
//   next(RowGroupRequest&) -> bool                  false after the last one
//   visit(const RowGroupRequest&, RowGroupPages&)   gets the requested columns; others count as
//                                                   unreadable. It may take() the pages.
// The decoder is in use during visit(), which therefore must not decompress anything itself.
template <class Next, class Visit>
void stream_row_groups(Next&& next, Visit&& visit) {
#if defined(__aarch64__)
    struct Slot {
        RowGroupRequest request;
        RowGroupPages pages;
        RowGroupPages::Pending work;
        size_t started = 0, finished = 0;  // of the frames in `work`
        bool good = true;
    };
    // A row group starts only when all pages of the one before have, and then at most one is unfinished.
    Slot slots[2];
    int current = 0;
    auto open = [&](Slot& s, const RowGroupRequest& request) {
        s.request = request;
        s.started = s.finished = s.work.count = 0;
        s.good = s.pages.sealed_ = true;
        s.pages.read(*request.file, request.row_group, request.columns.data(), request.columns.size(), s.work);
        if (!s.work.count) visit(s.request, s.pages);
    };
    zfast::decode_frames(
        [&](zfast::Lane&, zfast::Frame& out) {
            while (slots[current].started == slots[current].work.count) {
                RowGroupRequest request;
                if (!next(request)) return false;
                if (slots[current].finished < slots[current].work.count) current ^= 1;
                open(slots[current], request);
            }
            Slot& s = slots[current];
            const ZstdFrame& f = s.work.frames[s.started];
            out = {f.src, f.src_len, f.dst, f.dst_len, 0, int64_t(s.started++) << 1 | current};
            return true;
        },
        [&](const zfast::Frame& f, bool decoded, const uint8_t*) {
            Slot& s = slots[f.tag & 1];
            if (!decoded && !decompress_with_library(s.work.frames[f.tag >> 1])) s.good = false;
            if (++s.finished < s.work.count) return;
            if (!s.good) s.pages.discard(s.work);
            visit(s.request, s.pages);
        });
#else
    RowGroupPages pages;
    for (RowGroupRequest request; next(request);) {
        pages.load(*request.file, request.row_group, request.columns);
        visit(request, pages);
    }
#endif
}

// A single-page dictionary column chunk of numbers or strings.
struct DictChunkView {
    const uint8_t* dict_data = nullptr;
    size_t dict_size = 0;
    int32_t dict_count = 0;
    const uint8_t* idx_data = nullptr;  // the indices, after the definition levels and the bit width
    const uint8_t* idx_end = nullptr;
    unsigned bit_width = 0;
};

// The length of the definition levels of a data page, or false if there are nulls.
inline bool skip_levels(const ColumnMeta& column, const ChunkPages& chunk, int64_t rows, size_t& skip) noexcept {
    skip = 0;
    if (column.repetition_type == 0) return true;
    if (column.repetition_type != 1 || chunk.header.def_level_encoding != ENC_RLE) return false;
    skip = check_v1_all_defined(chunk.data, size_t(chunk.header.uncompressed_size), rows);
    return skip != 0;
}

inline bool open_dict_chunk(const MappedParquet& file, int row_group, int column, RowGroupPages& pages,
                            DictChunkView& out) {
    const ChunkPages chunk = pages.get(file, row_group, column);
    if (!chunk.data || !chunk.dictionary) return false;
    const PageHeader &dictionary = chunk.dictionary_header, &data = chunk.header;
    if ((dictionary.encoding != ENC_PLAIN && dictionary.encoding != ENC_PLAIN_DICTIONARY) ||
        (data.encoding != ENC_PLAIN_DICTIONARY && data.encoding != ENC_RLE_DICTIONARY)) return false;
    size_t skip = 0;
    if (!skip_levels(file.column(column), chunk, file.row_group(row_group).num_rows, skip) ||
        skip + 1 > size_t(data.uncompressed_size)) return false;
    const unsigned width = chunk.data[skip];
    // Lookup tables have one entry for each index of this width.
    if (width > 16 || dictionary.num_values > 1 << width) return false;
    out = {chunk.dictionary, size_t(dictionary.uncompressed_size), dictionary.num_values,
           chunk.data + skip + 1, chunk.data + data.uncompressed_size, width};
    return true;
}

// A single-page PLAIN chunk: its values after the definition levels.
inline bool open_plain_chunk(const MappedParquet& file, int row_group, int column, RowGroupPages& pages,
                             const uint8_t*& values, size_t& bytes) {
    if (file.row_group(row_group).columns[column].has_dict_offset) return false;
    const ChunkPages chunk = pages.get(file, row_group, column);
    if (!chunk.data || chunk.header.encoding != ENC_PLAIN) return false;
    size_t skip = 0;
    if (!skip_levels(file.column(column), chunk, file.row_group(row_group).num_rows, skip)) return false;
    values = chunk.data + skip;
    bytes = size_t(chunk.header.uncompressed_size) - skip;
    return true;
}

// The stored values of a chunk that is one PLAIN data page, or null.
inline const uint8_t* read_plain_page(const MappedParquet& file, int row_group, int column, PaddedBuffer& stored,
                                      PageHeader& header) {
    const RowGroupView group = file.row_group(row_group);
    const ChunkMeta& chunk = group.columns[column];
    if (chunk.has_dict_offset || !readable(chunk, file.file_size())) return nullptr;
    const size_t size = size_t(chunk.total_compressed_size);
    uint8_t* const at = stored.reserve(size);
    if (!file.pread_exact(size_t(chunk.data_page_offset), at, size) || !parse_page_header(at, size, header) ||
        header.type != PAGE_DATA_V1 || header.encoding != ENC_PLAIN || header.num_values != group.num_rows ||
        header.hdr_len + size_t(header.compressed_size) != size ||
        (file.column(column).repetition_type == 1 && header.def_level_encoding != ENC_RLE)) return nullptr;
    return at + header.hdr_len;
}

// Only the dictionary of a chunk, for when its values are enough.
inline bool open_dict_page_only(const MappedParquet& file, int row_group, int column, PaddedBuffer& stored,
                                PaddedBuffer& decoded, const uint8_t*& values, size_t& bytes, int32_t& count) {
    const ChunkMeta& chunk = file.row_group(row_group).columns[column];
    if (!chunk.has_dict_offset || !readable(chunk, file.file_size()) || file.column(column).repetition_type == 2 ||
        chunk.data_page_offset - chunk.dictionary_page_offset > chunk.total_compressed_size) return false;
    const size_t size = size_t(chunk.data_page_offset - chunk.dictionary_page_offset);
    uint8_t* const at = stored.reserve(size);
    PageHeader header{};
    if (!file.pread_exact(size_t(chunk.dictionary_page_offset), at, size) || !parse_page_header(at, size, header) ||
        header.type != PAGE_DICTIONARY || header.num_values <= 0 ||
        (header.encoding != ENC_PLAIN && header.encoding != ENC_PLAIN_DICTIONARY) ||
        header.hdr_len + size_t(header.compressed_size) > size) return false;
    bytes = size_t(header.uncompressed_size);
    count = header.num_values;
    if (chunk.codec == CODEC_UNCOMPRESSED) {
        values = at + header.hdr_len;
        return header.compressed_size == header.uncompressed_size;
    }
    const ZstdFrame frame{at + header.hdr_len, size_t(header.compressed_size), decoded.reserve(bytes), bytes};
    values = frame.dst;
    return decompress_frames(&frame, 1);
}

} // namespace ma::parquet_scan::fast
