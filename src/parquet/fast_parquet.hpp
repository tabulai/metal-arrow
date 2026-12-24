#pragma once
// What the direct Parquet reader starts from: open files with their footers (see footer.hpp) and
// page headers. Callers read whatever it does not support with libparquet.

#include "dict_indices.hpp"
#include "footer.hpp"
#include "ma/detail/cpu.hpp"
#include "ma/detail/parallel.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string_view>
#include <vector>

#include <zstd.h>

namespace ma::parquet_scan::fast {

struct ThreadZstd {
    ZSTD_DCtx* dctx = nullptr;
    ThreadZstd() : dctx(ZSTD_createDCtx()) {}
    ~ThreadZstd() { if (dctx) ZSTD_freeDCtx(dctx); }
    ThreadZstd(const ThreadZstd&) = delete;
    ThreadZstd& operator=(const ThreadZstd&) = delete;
};

inline ZSTD_DCtx* thread_dctx() {
    thread_local ThreadZstd holder;
    return holder.dctx;
}

// Parquet physical types / codecs / encodings (parquet.thrift constants)
enum PhysType : int32_t {
    PT_BOOLEAN = 0, PT_INT32 = 1, PT_INT64 = 2, PT_INT96 = 3,
    PT_FLOAT = 4, PT_DOUBLE = 5, PT_BYTE_ARRAY = 6, PT_FIXED_LEN_BYTE_ARRAY = 7
};
enum Codec : int32_t {
    CODEC_UNCOMPRESSED = 0, CODEC_SNAPPY = 1, CODEC_GZIP = 2, CODEC_LZO = 3,
    CODEC_BROTLI = 4, CODEC_LZ4 = 5, CODEC_ZSTD = 6, CODEC_LZ4_RAW = 7
};
enum Enc : int32_t {
    ENC_PLAIN = 0, ENC_PLAIN_DICTIONARY = 2, ENC_RLE = 3, ENC_BIT_PACKED = 4,
    ENC_DELTA_BINARY_PACKED = 5, ENC_RLE_DICTIONARY = 8
};
enum PageType : int32_t {
    PAGE_DATA_V1 = 0, PAGE_INDEX = 1, PAGE_DICTIONARY = 2, PAGE_DATA_V2 = 3
};

struct PageHeader {
    int32_t type = -1;
    int32_t uncompressed_size = 0;
    int32_t compressed_size = 0;
    int32_t num_values = 0;
    int32_t encoding = -1;
    int32_t def_level_encoding = -1;
    // These differ only in version 2, where the levels come first and are never compressed.
    int32_t num_nulls = 0;
    int32_t level_bytes = 0;
    bool compressed = true;
    size_t hdr_len = 0;

    bool is_data() const noexcept { return type == PAGE_DATA_V1 || type == PAGE_DATA_V2; }
    // Of the page without the levels that lie outside of what is compressed.
    size_t value_bytes() const noexcept { return size_t(uncompressed_size - level_bytes); }
};

inline bool parse_page_header(const uint8_t* base, size_t max_len, PageHeader& out) noexcept {
    thrift::Reader in(base, base + max_len);
    out = {};
    int64_t level_bytes = 0;
    int16_t id = 0;
    uint8_t type = 0;
    while (in.field(id, type)) {
        if (id == 1 && type == thrift::kI32) out.type = int32_t(in.integer());
        else if (id == 2 && type == thrift::kI32) out.uncompressed_size = int32_t(in.integer());
        else if (id == 3 && type == thrift::kI32) out.compressed_size = int32_t(in.integer());
        else if ((id == 5 || id == 7) && type == thrift::kStruct) {  // DataPageHeader or DictionaryPageHeader
            const bool data = id == 5;
            int16_t part = 0;
            while (in.field(part, type)) {
                if (part == 1 && type == thrift::kI32) out.num_values = int32_t(in.integer());
                else if (part == 2 && type == thrift::kI32) out.encoding = int32_t(in.integer());
                else if (part == 3 && type == thrift::kI32 && data) out.def_level_encoding = int32_t(in.integer());
                else in.skip(type);
            }
        } else if (id == 8 && type == thrift::kStruct) {  // DataPageHeaderV2
            int16_t part = 0;
            while (in.field(part, type)) {
                if (part == 1 && type == thrift::kI32) out.num_values = int32_t(in.integer());
                else if (part == 2 && type == thrift::kI32) out.num_nulls = int32_t(in.integer());
                else if (part == 4 && type == thrift::kI32) out.encoding = int32_t(in.integer());
                else if ((part == 5 || part == 6) && type == thrift::kI32) {
                    const int64_t bytes = in.integer();
                    if (bytes < 0 || bytes > INT32_MAX) return false;
                    level_bytes += bytes;
                } else {
                    if (part == 7) out.compressed = type != thrift::kFalse;
                    in.skip(type);
                }
            }
        } else {
            in.skip(type);
        }
    }
    if (in.failed() || out.type < 0 || out.uncompressed_size < 0 || out.compressed_size < 0 ||
        level_bytes > std::min(out.uncompressed_size, out.compressed_size)) return false;
    out.level_bytes = int32_t(level_bytes);
    out.hdr_len = size_t(in.position() - base);
    return true;
}

// Check if a Zstd frame consists of a single RAW block (no checksum) and return its direct slice.
struct RawSlice { const uint8_t* data = nullptr; size_t size = 0; };

inline RawSlice try_zstd_raw_slice(const uint8_t* f, size_t flen) noexcept {
    if (flen < 9 || load_u32(f) != 0xFD2FB528u) return {};
    const uint8_t fhd = f[4];
    if ((fhd >> 2) & 1u) return {}; // has content checksum
    const uint32_t fcs_flag = fhd >> 6;
    const bool single_seg = ((fhd >> 5) & 1u) != 0;
    const uint32_t did_flag = fhd & 3u;
    static constexpr uint32_t did_sz[4] = {0, 1, 2, 4};
    const uint32_t fcs_sz = fcs_flag == 0 ? (single_seg ? 1u : 0u) : (1u << fcs_flag);
    const size_t pos = 5u + (single_seg ? 0u : 1u) + did_sz[did_flag] + fcs_sz;
    if (pos + 3u > flen) return {};
    const uint32_t bh = uint32_t(f[pos]) | (uint32_t(f[pos + 1]) << 8) | (uint32_t(f[pos + 2]) << 16);
    const bool last = (bh & 1u) != 0;
    const uint32_t btype = (bh >> 1) & 3u;
    const uint32_t bsz = bh >> 3;
    if (!last || btype != 0u || pos + 3u + bsz != flen) return {};
    return {f + pos + 3u, bsz};
}

// Check V1 optional column definition levels are all 1s. Returns byte length of def-level section
// (including 4-byte length prefix), or 0 if not a single all-defined RLE run. Needs only the bytes of the section.
inline size_t check_v1_all_defined(const uint8_t* page, size_t page_sz, int64_t rows) noexcept {
    if (page_sz < 6) return 0;
    const uint32_t levels_len = load_u32(page);
    if (levels_len < 2 || levels_len > 6 || 4u + levels_len > page_sz) return 0;
    const uint8_t* p = page + 4;
    const uint8_t* limit = p + levels_len;
    if (rle_header(p, limit) != static_cast<uint64_t>(rows) * 2u || p != limit - 1 || *p != 1u) return 0;
    return 4u + levels_len;
}

// The same for definition levels in any number of runs, as some writers make them. Needs the whole section.
inline size_t skip_defined_levels(const uint8_t* page, size_t page_sz, int64_t rows) noexcept {
    if (const size_t bytes = check_v1_all_defined(page, page_sz, rows)) return bytes;
    if (page_sz < 4 || load_u32(page) > page_sz - 4) return 0;
    const size_t bytes = 4 + size_t(load_u32(page));
    const uint8_t *p = page + 4, *const end = page + bytes;
    while (rows > 0) {
        const uint32_t header = rle_header(p, end);
        const int64_t count = header >> 1;
        if (!count) return 0;
        if (!(header & 1u)) {
            if (p == end || *p++ != 1) return 0;
            rows -= count;
            continue;
        }
        if (count > end - p) return 0;  // each byte has eight levels
        for (const uint8_t* const run_end = p + count; p < run_end; ++p, rows -= 8) {
            const unsigned used = rows >= 8 ? 255u : rows > 0 ? (1u << rows) - 1u : 0u;
            if ((*p & used) != used) return 0;
        }
    }
    return bytes;
}

// Some consecutive rows of one row group in a file.
struct RowRange {
    int group = 0;
    int64_t first = 0, rows = 0;

    bool operator==(const RowRange&) const = default;
};

// Pages in memory that several lanes use; see column_pages.hpp.
class SharedPages;

// An open Parquet file and what its footer says.
class MappedParquet {
public:
    MappedParquet() = default;
    ~MappedParquet() { close_all(); }
    MappedParquet(MappedParquet&& o) noexcept { swap(o); }
    MappedParquet& operator=(MappedParquet&& o) noexcept {
        if (this != &o) {
            close_all();
            swap(o);
        }
        return *this;
    }

    // False if the file cannot be read, is damaged, or has nested columns.
    bool open_file(const char* path) {
        close_all();
        fd_ = ::open(path, O_RDONLY);
        if (fd_ >= 0 && read_footer()) return true;
        close_all();
        return false;
    }

    bool pread_exact(size_t offset, void* dst, size_t len) const noexcept {
        if (offset > file_size_ || len > file_size_ - offset) return false;
        if (mapped_) {
            std::memcpy(dst, mapped_ + offset, len);
            return true;
        }
        auto* out = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < len) {
            const ssize_t n = ::pread(fd_, out + done, len - done, static_cast<off_t>(offset + done));
            if (n <= 0) return false;
            done += static_cast<size_t>(n);
        }
        return true;
    }

    void close_all() {
        if (mapped_) { ::munmap(const_cast<uint8_t*>(mapped_), file_size_); mapped_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        file_size_ = 0;
        footer_ = {};
        pieces_.clear();
        shared_.reset();
    }

    size_t file_size() const noexcept { return file_size_; }
    int64_t num_rows() const noexcept { return footer_.num_rows(); }
    int num_columns() const noexcept { return static_cast<int>(footer_.columns().size()); }
    const ColumnMeta& column(int i) const noexcept { return footer_.columns()[static_cast<size_t>(i)]; }

    // The row groups, or the pieces of them after split().
    int num_row_groups() const noexcept {
        return pieces_.empty() ? footer_.num_row_groups() : static_cast<int>(pieces_.size()) - 1;
    }
    RowGroupView row_group(int r) const noexcept {
        if (pieces_.empty()) return footer_.row_group(r);
        const RowRange& rows = pieces_[static_cast<size_t>(r)].range;
        return {rows.rows, footer_.row_group(rows.group).columns};
    }
    // The rows before it. `r` may also be the number of row groups.
    int64_t rg_offset(int r) const noexcept {
        return pieces_.empty() ? footer_.first_row(r) : pieces_[static_cast<size_t>(r)].before;
    }
    // Where its rows are stored. Readers take a RowRange of their own, too.
    RowRange range(int r) const noexcept {
        return pieces_.empty() ? RowRange{r, 0, footer_.row_group(r).num_rows} : pieces_[static_cast<size_t>(r)].range;
    }
    static const RowRange& range(const RowRange& rows) noexcept { return rows; }
    // Lanes should take the row groups in this order. Pieces of one stored row group need the same pages, so
    // lanes that begin with different ones seldom wait for each other.
    int nth(int i) const noexcept { return pieces_.empty() ? i : pieces_[static_cast<size_t>(i)].nth; }

    // Row groups as they are in the file.
    int stored_groups() const noexcept { return footer_.num_row_groups(); }
    RowGroupView stored_group(int g) const noexcept { return footer_.row_group(g); }
    bool is_whole(const RowRange& rows) const noexcept { return rows.rows == stored_group(rows.group).num_rows; }
    int64_t first_row(const RowRange& rows) const noexcept { return footer_.first_row(rows.group) + rows.first; }

    // From so many stored row groups the lanes take pieces in turn. That is enough for all lanes, and with more of
    // them the shared pages would stay in memory for longer.
    static constexpr int kGroupsAtATime = 32;

    // From here on, shows row groups of more than `most` rows as several that have at most `rows` each, so that
    // lanes can work on one together. `shared` has the pages that they need in common.
    void split(int64_t most, int64_t rows, std::shared_ptr<SharedPages> shared) {
        shared_ = std::move(shared);
        pieces_.clear();
        const int groups = stored_groups();
        std::vector<int> begins;  // the first piece of each row group
        bool any = false;
        for (int g = 0; g < groups; ++g) {
            const int64_t count = stored_group(g).num_rows, step = count > most ? rows : std::max<int64_t>(count, 1);
            any |= count > most;
            begins.push_back(static_cast<int>(pieces_.size()));
            for (int64_t first = 0; first == 0 || first < count; first += step)
                pieces_.push_back({{g, first, std::min(step, count - first)}, footer_.first_row(g) + first});
        }
        begins.push_back(static_cast<int>(pieces_.size()));
        if (!any) return pieces_.clear();
        pieces_.push_back({{}, num_rows()});
        // One piece of each row group in turn, for some row groups at a time.
        for (int from = 0, i = 0; from < groups; from += kGroupsAtATime) {
            const int to = std::min(from + kGroupsAtATime, groups);
            for (int k = 0, end = i + begins[size_t(to)] - begins[size_t(from)]; i < end; ++k)
                for (int g = from; g < to; ++g)
                    if (const int piece = begins[size_t(g)] + k; piece < begins[size_t(g) + 1]) pieces_[size_t(i++)].nth = piece;
        }
    }
    const std::shared_ptr<SharedPages>& shared_pages() const noexcept { return shared_; }

    int find_column(std::string_view name) const noexcept {
        int found = -1;
        for (int i = 0; i < num_columns(); ++i) {
            if (column(i).name == name) {
                if (found >= 0) return -1; // ambiguous
                found = i;
            }
        }
        return found;
    }

private:
    void swap(MappedParquet& o) noexcept {
        std::swap(fd_, o.fd_);
        std::swap(mapped_, o.mapped_);
        std::swap(file_size_, o.file_size_);
        std::swap(footer_, o.footer_);
        std::swap(pieces_, o.pieces_);
        std::swap(shared_, o.shared_);
    }

    // The file ends with the footer, its length in four bytes, and "PAR1".
    bool read_footer() {
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 12) return false;
        file_size_ = static_cast<size_t>(st.st_size);
        // Only small files are mapped. With large ones the page faults of many lanes and the unmapping cost
        // more than reads from the page cache.
        if (file_size_ <= (1ull << 20)) {
            void* mp = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
            if (mp != MAP_FAILED) mapped_ = static_cast<const uint8_t*>(mp);
        }
        uint8_t tail[8];
        if (!pread_exact(file_size_ - 8, tail, 8) || std::memcmp(tail + 4, "PAR1", 4) != 0) return false;
        const size_t size = load_u32(tail);
        if (size == 0 || size + 12 > file_size_) return false;
        const size_t begin = file_size_ - 8 - size;
        if (mapped_) return footer_.read(mapped_ + begin, size);
        return footer_.read(size, [&](size_t at, uint8_t* to, size_t n) { return pread_exact(begin + at, to, n); });
    }

    struct Piece {
        RowRange range;
        int64_t before = 0;  // rows of the file
        int nth = 0;         // the piece that is at this place in the order of nth()
    };

    int fd_ = -1;
    const uint8_t* mapped_ = nullptr;
    size_t file_size_ = 0;
    Footer footer_;
    std::vector<Piece> pieces_;  // empty without split(), and otherwise with one more behind the last row
    std::shared_ptr<SharedPages> shared_;
};

// Fast exact date32 days-since-1970 -> Gregorian year (Howard Hinnant's algorithm).
inline int32_t days_to_year(int32_t z) noexcept {
    const int64_t zz = static_cast<int64_t>(z) + 719468;
    const int64_t era = (zz >= 0 ? zz : zz - 146096) / 146097;
    const uint32_t doe = static_cast<uint32_t>(zz - era * 146097);
    const uint32_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const int64_t y = static_cast<int64_t>(yoe) + era * 400;
    const uint32_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const uint32_t mp = (5 * doy + 2) / 153;
    const uint32_t m = mp < 10 ? mp + 3 : mp - 9;
    return static_cast<int32_t>(y + (m <= 2));
}

} // namespace ma::parquet_scan::fast
