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

#include <cstdint>
#include <cstring>
#include <string_view>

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
    size_t hdr_len = 0;
};

inline bool parse_page_header(const uint8_t* base, size_t max_len, PageHeader& out) noexcept {
    thrift::Reader in(base, base + max_len);
    out = {};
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
        } else {
            in.skip(type);
        }
    }
    if (in.failed() || out.type < 0 || out.uncompressed_size < 0 || out.compressed_size < 0) return false;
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
// (including 4-byte length prefix), or 0 if not a single all-defined RLE run.
inline size_t check_v1_all_defined(const uint8_t* page, size_t page_sz, int64_t rows) noexcept {
    if (page_sz < 6) return 0;
    const uint32_t levels_len = load_u32(page);
    if (levels_len < 2 || levels_len > 6 || 4u + levels_len > page_sz) return 0;
    const uint8_t* p = page + 4;
    const uint8_t* limit = p + levels_len;
    if (rle_header(p, limit) != static_cast<uint64_t>(rows) * 2u || p != limit - 1 || *p != 1u) return 0;
    return 4u + levels_len;
}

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
    }

    size_t file_size() const noexcept { return file_size_; }
    int64_t num_rows() const noexcept { return footer_.num_rows(); }
    int num_columns() const noexcept { return static_cast<int>(footer_.columns().size()); }
    int num_row_groups() const noexcept { return footer_.num_row_groups(); }
    const ColumnMeta& column(int i) const noexcept { return footer_.columns()[static_cast<size_t>(i)]; }
    RowGroupView row_group(int r) const noexcept { return footer_.row_group(r); }
    int64_t rg_offset(int r) const noexcept { return footer_.first_row(r); }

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

    int fd_ = -1;
    const uint8_t* mapped_ = nullptr;
    size_t file_size_ = 0;
    Footer footer_;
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
