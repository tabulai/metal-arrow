#pragma once
// Direct mmap Parquet reader with Thrift Compact Protocol footer/page parsing,
// RAW Zstd zero-copy bypass, and thread-local reusable ZSTD_DCtx.
// Falls back cleanly to libparquet for any unsupported layout or codec.

#include "ma/detail/cpu.hpp"
#include "ma/detail/parallel.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#ifdef MA_ENABLE_METAL
#include "../runtime/metal_device.hpp"
#endif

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

inline uint32_t load_u32(const void* p) noexcept { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint64_t load_u64(const void* p) noexcept { uint64_t v; std::memcpy(&v, p, 8); return v; }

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

// Minimal Thrift Compact Protocol decoder
namespace thrift {
inline uint64_t read_varint(const uint8_t*& p, const uint8_t* end) noexcept {
    uint64_t r = 0;
    unsigned shift = 0;
    while (p < end && shift < 64) {
        const uint8_t b = *p++;
        r |= uint64_t(b & 0x7fu) << shift;
        if (!(b & 0x80u)) return r;
        shift += 7;
    }
    p = end;
    return 0;
}
inline int64_t read_zigzag(const uint8_t*& p, const uint8_t* end) noexcept {
    const uint64_t u = read_varint(p, end);
    return static_cast<int64_t>((u >> 1) ^ -(u & 1u));
}
inline std::string_view read_binary(const uint8_t*& p, const uint8_t* end) noexcept {
    const uint64_t n = read_varint(p, end);
    if (n > static_cast<uint64_t>(end - p)) { p = end; return {}; }
    const char* s = reinterpret_cast<const char*>(p);
    p += n;
    return {s, static_cast<size_t>(n)};
}
inline bool skip_struct(const uint8_t*& p, const uint8_t* end) noexcept;
inline bool skip_field(const uint8_t*& p, const uint8_t* end, uint8_t type) noexcept {
    switch (type) {
        case 1: case 2: return true;
        case 3: if (end - p < 1) return false; p += 1; return true;
        case 4: case 5: case 6: read_varint(p, end); return p <= end;
        case 7: if (end - p < 8) return false; p += 8; return true;
        case 8: {
            const uint64_t n = read_varint(p, end);
            if (n > static_cast<uint64_t>(end - p)) return false;
            p += n;
            return true;
        }
        case 9: case 10: {
            if (p >= end) return false;
            const uint8_t b = *p++;
            uint64_t n = b >> 4;
            const uint8_t et = b & 0xfu;
            if (n == 15) n = read_varint(p, end);
            for (uint64_t i = 0; i < n; ++i)
                if (!skip_field(p, end, et)) return false;
            return true;
        }
        case 11: {
            const uint64_t n = read_varint(p, end);
            if (!n) return true;
            if (p >= end) return false;
            const uint8_t kv = *p++;
            for (uint64_t i = 0; i < n; ++i)
                if (!skip_field(p, end, kv >> 4) || !skip_field(p, end, kv & 0xfu)) return false;
            return true;
        }
        case 12: return skip_struct(p, end);
        default: return false;
    }
}
inline bool skip_struct(const uint8_t*& p, const uint8_t* end) noexcept {
    int16_t fid = 0;
    while (p < end) {
        const uint8_t b = *p++;
        if (b == 0) return true;
        const uint8_t delta = b >> 4;
        const uint8_t type = b & 0xfu;
        fid = delta ? static_cast<int16_t>(fid + delta) : static_cast<int16_t>(read_zigzag(p, end));
        if (!skip_field(p, end, type)) return false;
    }
    return false;
}
inline bool next_field(const uint8_t*& p, const uint8_t* end, int16_t& fid, uint8_t& type) noexcept {
    if (p >= end) return false;
    const uint8_t b = *p++;
    if (b == 0) return false;
    const uint8_t delta = b >> 4;
    type = b & 0xfu;
    fid = delta ? static_cast<int16_t>(fid + delta) : static_cast<int16_t>(read_zigzag(p, end));
    return true;
}
} // namespace thrift

struct ColumnMeta {
    std::string name;
    int32_t physical_type = -1;
    int32_t repetition_type = -1; // 0=REQUIRED, 1=OPTIONAL, 2=REPEATED
    int32_t converted_type = -1;  // 0=UTF8, 5=DECIMAL, 6=DATE
    int32_t scale = 0;
    int32_t precision = 0;
    bool is_date = false;
    bool is_decimal = false;
    bool is_string = false;
};

struct ChunkMeta {
    int32_t codec = -1;
    int64_t num_values = 0;
    int64_t total_uncompressed_size = 0;
    int64_t total_compressed_size = 0;
    int64_t data_page_offset = 0;
    int64_t dictionary_page_offset = 0;
    bool has_dict_offset = false;
    uint32_t enc_mask = 0; // bit (1<<enc)
    bool has_i64_minmax = false;
    bool has_i32_minmax = false;
    bool has_zero_nulls = false;
    int64_t min_i64 = 0;
    int64_t max_i64 = 0;
    int32_t min_i32 = 0;
    int32_t max_i32 = 0;
};

struct RowGroupView {
    int64_t num_rows = 0;
    const ChunkMeta* columns = nullptr;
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
    const uint8_t* p = base;
    const uint8_t* end = base + max_len;
    int16_t fid = 0;
    uint8_t type = 0;
    out = PageHeader{};
    while (thrift::next_field(p, end, fid, type)) {
        if (fid == 1 && type == 5) out.type = static_cast<int32_t>(thrift::read_zigzag(p, end));
        else if (fid == 2 && type == 5) out.uncompressed_size = static_cast<int32_t>(thrift::read_zigzag(p, end));
        else if (fid == 3 && type == 5) out.compressed_size = static_cast<int32_t>(thrift::read_zigzag(p, end));
        else if (fid == 5 && type == 12) { // DataPageHeader
            int16_t dfid = 0; uint8_t dtype = 0;
            while (thrift::next_field(p, end, dfid, dtype)) {
                if (dfid == 1 && dtype == 5) out.num_values = static_cast<int32_t>(thrift::read_zigzag(p, end));
                else if (dfid == 2 && dtype == 5) out.encoding = static_cast<int32_t>(thrift::read_zigzag(p, end));
                else if (dfid == 3 && dtype == 5) out.def_level_encoding = static_cast<int32_t>(thrift::read_zigzag(p, end));
                else if (!thrift::skip_field(p, end, dtype)) return false;
            }
        } else if (fid == 7 && type == 12) { // DictionaryPageHeader
            int16_t dfid = 0; uint8_t dtype = 0;
            while (thrift::next_field(p, end, dfid, dtype)) {
                if (dfid == 1 && dtype == 5) out.num_values = static_cast<int32_t>(thrift::read_zigzag(p, end));
                else if (dfid == 2 && dtype == 5) out.encoding = static_cast<int32_t>(thrift::read_zigzag(p, end));
                else if (!thrift::skip_field(p, end, dtype)) return false;
            }
        } else {
            if (!thrift::skip_field(p, end, type)) return false;
        }
    }
    if (p > end || out.type < 0 || out.uncompressed_size < 0 || out.compressed_size < 0) return false;
    out.hdr_len = static_cast<size_t>(p - base);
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

// Decompress a Parquet page (UNCOMPRESSED or ZSTD, with zero-copy RAW Zstd bypass).
// Returns pointer to uncompressed bytes (either direct into mmap or into `scratch`).
inline const uint8_t* decompress_page(const uint8_t* src, size_t comp_sz, size_t uncomp_sz,
                                      int32_t codec, std::vector<uint8_t>& scratch) {
    if (codec == CODEC_UNCOMPRESSED) {
        if (comp_sz != uncomp_sz) return nullptr;
        return src;
    }
    if (codec != CODEC_ZSTD) return nullptr;
    if (auto raw = try_zstd_raw_slice(src, comp_sz); raw.data && raw.size == uncomp_sz) {
        return raw.data;
    }
    if (scratch.size() < uncomp_sz) scratch.resize(uncomp_sz);
    const size_t r = ZSTD_decompressDCtx(thread_dctx(), scratch.data(), uncomp_sz, src, comp_sz);
    if (ZSTD_isError(r) || r != uncomp_sz) return nullptr;
    return scratch.data();
}

// Hybrid RLE varint header (same as numbers.hpp).
inline uint32_t rle_header(const uint8_t*& data, const uint8_t* end) noexcept {
    uint32_t result = 0;
    for (unsigned shift = 0; shift < 32 && data < end; shift += 7) {
        const uint8_t byte = *data++;
        if (shift == 28 && byte > 15) return 0;
        result |= uint32_t(byte & 127u) << shift;
        if (!(byte & 128u)) return result;
    }
    return 0;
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

// Check an 8-byte header captured by GPU strip_bytes==8 represents all-defined `rows`.
inline bool verify_stripped_hdr8(uint64_t hdr0, int64_t rows) noexcept {
    uint8_t buf[8];
    std::memcpy(buf, &hdr0, 8);
    return check_v1_all_defined(buf, 8, rows) == 8u;
}

// Fast RAII fd + pread Thrift footer (93+ GB/s on macOS warm page cache, zero mmap/munmap VMA stalls).
class MappedParquet {
public:
    MappedParquet() = default;
    ~MappedParquet() { close_all(); }
    MappedParquet(const MappedParquet&) = delete;
    MappedParquet& operator=(const MappedParquet&) = delete;
    MappedParquet(MappedParquet&& o) noexcept
        : fd_(o.fd_), mapped_(o.mapped_), file_size_(o.file_size_), num_rows_(o.num_rows_),
          has_kv_metadata_(o.has_kv_metadata_), columns_(std::move(o.columns_)),
          rg_num_rows_(std::move(o.rg_num_rows_)), chunks_(std::move(o.chunks_)),
          rg_offsets_(std::move(o.rg_offsets_)) {
        o.fd_ = -1;
        o.mapped_ = nullptr;
        o.file_size_ = 0;
        o.num_rows_ = 0;
    }
    MappedParquet& operator=(MappedParquet&& o) noexcept {
        if (this != &o) {
            close_all();
            fd_ = o.fd_; mapped_ = o.mapped_; file_size_ = o.file_size_; num_rows_ = o.num_rows_;
            has_kv_metadata_ = o.has_kv_metadata_; columns_ = std::move(o.columns_);
            rg_num_rows_ = std::move(o.rg_num_rows_); chunks_ = std::move(o.chunks_);
            rg_offsets_ = std::move(o.rg_offsets_);
            o.fd_ = -1; o.mapped_ = nullptr; o.file_size_ = 0; o.num_rows_ = 0;
        }
        return *this;
    }

    bool open_file(const char* path) {
        close_all();
        fd_ = ::open(path, O_RDONLY);
        if (fd_ < 0) return false;
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 12) { close_all(); return false; }
        file_size_ = static_cast<size_t>(st.st_size);
        // Only mmap tiny metadata/dimension files (<= 1 MiB, e.g. nation/region): on macOS Apple Silicon,
        // mmap+munmap over >= 4 MiB files incurs multi-core soft-fault VM lock contention & cross-core
        // TLB-shootdown IPIs (~1.15 ms slower than lock-free UBC pread on 270 MiB partsupp!).
        if (file_size_ <= (1ull << 20)) {
            void* mp = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
            if (mp != MAP_FAILED) mapped_ = static_cast<const uint8_t*>(mp);
        }
        uint8_t tail[8];
        if (!pread_exact(file_size_ - 8u, tail, 8u) || std::memcmp(tail + 4, "PAR1", 4) != 0) {
            close_all();
            return false;
        }
        const uint32_t footer_len = load_u32(tail);
        if (footer_len == 0 || static_cast<size_t>(footer_len) + 12u > file_size_) {
            close_all();
            return false;
        }
        if (mapped_) {
            const uint8_t* fptr = mapped_ + (file_size_ - 8u - footer_len);
            if (!parse_footer(fptr, fptr + footer_len)) { close_all(); return false; }
        } else {
            std::vector<uint8_t> footer(footer_len);
            if (!pread_exact(file_size_ - 8u - footer_len, footer.data(), footer_len) ||
                !parse_footer(footer.data(), footer.data() + footer_len)) {
                close_all();
                return false;
            }
        }
        rg_offsets_.reserve(rg_num_rows_.size() + 1);
        rg_offsets_.push_back(0);
        for (const int64_t nr : rg_num_rows_) {
            if (nr < 0 || nr > num_rows_ - rg_offsets_.back()) {
                close_all();
                return false;
            }
            rg_offsets_.push_back(rg_offsets_.back() + nr);
        }
        if (rg_offsets_.back() != num_rows_) { close_all(); return false; }
        return true;
    }

    // Zero-copy pointer into the freshly mmap'd file (returns nullptr if unmapped or out of bounds).
    const uint8_t* slice_ptr(size_t offset, size_t len) const noexcept {
        if (!mapped_ || offset > file_size_ || len > file_size_ - offset) return nullptr;
        return mapped_ + offset;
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
        num_rows_ = 0;
        columns_.clear();
        rg_num_rows_.clear();
        chunks_.clear();
        rg_offsets_.clear();
    }

    int fd() const noexcept { return fd_; }
    const uint8_t* mapped_data() const noexcept { return mapped_; }
    size_t file_size() const noexcept { return file_size_; }
    int64_t num_rows() const noexcept { return num_rows_; }
    int num_columns() const noexcept { return static_cast<int>(columns_.size()); }
    int num_row_groups() const noexcept { return static_cast<int>(rg_num_rows_.size()); }
    const ColumnMeta& column(int i) const noexcept { return columns_[i]; }
    RowGroupView row_group(int r) const noexcept {
        return {rg_num_rows_[static_cast<size_t>(r)],
                chunks_.data() + static_cast<size_t>(r) * columns_.size()};
    }
    int64_t rg_offset(int r) const noexcept { return rg_offsets_[r]; }
    bool has_kv_metadata() const noexcept { return has_kv_metadata_; }

    int find_column(std::string_view name) const noexcept {
        int found = -1;
        for (int i = 0; i < static_cast<int>(columns_.size()); ++i) {
            if (columns_[i].name == name) {
                if (found >= 0) return -1; // ambiguous
                found = i;
            }
        }
        return found;
    }

private:
    bool parse_footer(const uint8_t* p, const uint8_t* end) {
        int16_t fid = 0;
        uint8_t type = 0;
        while (thrift::next_field(p, end, fid, type)) {
            if (fid == 2 && type == 9) { // schema: list<SchemaElement>
                if (p >= end) return false;
                const uint8_t lb = *p++;
                uint64_t n = lb >> 4;
                if (n == 15) n = thrift::read_varint(p, end);
                if (n < 1) return false;
                // Root element
                int32_t root_children = -1;
                {
                    int16_t sfid = 0; uint8_t stype = 0;
                    while (thrift::next_field(p, end, sfid, stype)) {
                        if (sfid == 5 && stype == 5) root_children = static_cast<int32_t>(thrift::read_zigzag(p, end));
                        else if (!thrift::skip_field(p, end, stype)) return false;
                    }
                }
                if (root_children < 0 || static_cast<uint64_t>(root_children) + 1u != n) return false; // nested!
                columns_.reserve(root_children);
                for (int32_t i = 0; i < root_children; ++i) {
                    ColumnMeta cm{};
                    int32_t num_children = 0;
                    int16_t sfid = 0; uint8_t stype = 0;
                    while (thrift::next_field(p, end, sfid, stype)) {
                        if (sfid == 1 && stype == 5) cm.physical_type = static_cast<int32_t>(thrift::read_zigzag(p, end));
                        else if (sfid == 3 && stype == 5) cm.repetition_type = static_cast<int32_t>(thrift::read_zigzag(p, end));
                        else if (sfid == 4 && stype == 8) cm.name = std::string(thrift::read_binary(p, end));
                        else if (sfid == 5 && stype == 5) num_children = static_cast<int32_t>(thrift::read_zigzag(p, end));
                        else if (sfid == 6 && stype == 5) cm.converted_type = static_cast<int32_t>(thrift::read_zigzag(p, end));
                        else if (sfid == 7 && stype == 5) cm.scale = static_cast<int32_t>(thrift::read_zigzag(p, end));
                        else if (sfid == 8 && stype == 5) cm.precision = static_cast<int32_t>(thrift::read_zigzag(p, end));
                        else if (sfid == 10 && stype == 12) { // LogicalType union
                            int16_t lfid = 0; uint8_t ltype = 0;
                            while (thrift::next_field(p, end, lfid, ltype)) {
                                if (lfid == 1 && ltype == 12) { cm.is_string = true; if (!thrift::skip_struct(p, end)) return false; }
                                else if (lfid == 5 && ltype == 12) {
                                    cm.is_decimal = true;
                                    int16_t df = 0; uint8_t dt = 0;
                                    while (thrift::next_field(p, end, df, dt)) {
                                        if (df == 1 && dt == 5) cm.scale = static_cast<int32_t>(thrift::read_zigzag(p, end));
                                        else if (df == 2 && dt == 5) cm.precision = static_cast<int32_t>(thrift::read_zigzag(p, end));
                                        else if (!thrift::skip_field(p, end, dt)) return false;
                                    }
                                } else if (lfid == 6 && ltype == 12) { cm.is_date = true; if (!thrift::skip_struct(p, end)) return false; }
                                else if (!thrift::skip_field(p, end, ltype)) return false;
                            }
                        } else if (!thrift::skip_field(p, end, stype)) return false;
                    }
                    if (num_children != 0 || cm.repetition_type == 2) return false; // nested or repeated
                    if (cm.converted_type == 0) cm.is_string = true;
                    if (cm.converted_type == 5) cm.is_decimal = true;
                    if (cm.converted_type == 6) cm.is_date = true;
                    columns_.push_back(std::move(cm));
                }
            } else if (fid == 3 && type == 6) {
                num_rows_ = thrift::read_zigzag(p, end);
            } else if (fid == 4 && type == 9) { // row_groups: list<RowGroup>
                if (p >= end) return false;
                const uint8_t lb = *p++;
                uint64_t n = lb >> 4;
                if (n == 15) n = thrift::read_varint(p, end);
                const size_t ncols = columns_.size();
                rg_num_rows_.resize(static_cast<size_t>(n), 0);
                chunks_.resize(static_cast<size_t>(n) * ncols);
                for (uint64_t r = 0; r < n; ++r) {
                    int64_t rg_rows = 0;
                    size_t parsed_cols = 0;
                    ChunkMeta* rg_cols = chunks_.data() + static_cast<size_t>(r) * ncols;
                    int16_t rfid = 0; uint8_t rtype = 0;
                    while (thrift::next_field(p, end, rfid, rtype)) {
                        if (rfid == 1 && rtype == 9) { // columns: list<ColumnChunk>
                            if (p >= end) return false;
                            const uint8_t cb = *p++;
                            uint64_t nc = cb >> 4;
                            if (nc == 15) nc = thrift::read_varint(p, end);
                            if (nc != ncols) return false;
                            parsed_cols = static_cast<size_t>(nc);
                            for (uint64_t c = 0; c < nc; ++c) {
                                ChunkMeta& cm = rg_cols[c];
                                int16_t cfid = 0; uint8_t ctype = 0;
                                while (thrift::next_field(p, end, cfid, ctype)) {
                                    if (cfid == 3 && ctype == 12) { // ColumnMetaData
                                        int16_t mfid = 0; uint8_t mtype = 0;
                                        while (thrift::next_field(p, end, mfid, mtype)) {
                                            if (mfid == 2 && mtype == 9) { // encodings: list<i32>
                                                if (p >= end) return false;
                                                const uint8_t eb = *p++;
                                                uint64_t ne = eb >> 4;
                                                if (ne == 15) ne = thrift::read_varint(p, end);
                                                for (uint64_t e = 0; e < ne; ++e) {
                                                    const int32_t enc = static_cast<int32_t>(thrift::read_zigzag(p, end));
                                                    if (enc >= 0 && enc < 32) cm.enc_mask |= (1u << enc);
                                                }
                                            } else if (mfid == 4 && mtype == 5) {
                                                cm.codec = static_cast<int32_t>(thrift::read_zigzag(p, end));
                                            } else if (mfid == 5 && mtype == 6) {
                                                cm.num_values = thrift::read_zigzag(p, end);
                                            } else if (mfid == 6 && mtype == 6) {
                                                cm.total_uncompressed_size = thrift::read_zigzag(p, end);
                                            } else if (mfid == 7 && mtype == 6) {
                                                cm.total_compressed_size = thrift::read_zigzag(p, end);
                                            } else if (mfid == 9 && mtype == 6) {
                                                cm.data_page_offset = thrift::read_zigzag(p, end);
                                            } else if (mfid == 11 && mtype == 6) {
                                                cm.dictionary_page_offset = thrift::read_zigzag(p, end);
                                                cm.has_dict_offset = true;
                                            } else if (mfid == 12 && mtype == 12) { // Statistics
                                                int16_t stf = 0; uint8_t stt = 0;
                                                std::string_view mn_old, mx_old, mn_new, mx_new;
                                                while (thrift::next_field(p, end, stf, stt)) {
                                                    if (stf == 1 && stt == 8) mx_old = thrift::read_binary(p, end);
                                                    else if (stf == 2 && stt == 8) mn_old = thrift::read_binary(p, end);
                                                    else if (stf == 3 && stt == 6) {
                                                        if (thrift::read_zigzag(p, end) == 0) cm.has_zero_nulls = true;
                                                    }
                                                    else if (stf == 5 && stt == 8) mx_new = thrift::read_binary(p, end);
                                                    else if (stf == 6 && stt == 8) mn_new = thrift::read_binary(p, end);
                                                    else if (!thrift::skip_field(p, end, stt)) return false;
                                                }
                                                const auto mn_sv = !mn_new.empty() ? mn_new : mn_old;
                                                const auto mx_sv = !mx_new.empty() ? mx_new : mx_old;
                                                if (mn_sv.size() == 8 && mx_sv.size() == 8) {
                                                    cm.has_i64_minmax = true;
                                                    std::memcpy(&cm.min_i64, mn_sv.data(), 8);
                                                    std::memcpy(&cm.max_i64, mx_sv.data(), 8);
                                                } else if (mn_sv.size() == 4 && mx_sv.size() == 4) {
                                                    cm.has_i32_minmax = true;
                                                    std::memcpy(&cm.min_i32, mn_sv.data(), 4);
                                                    std::memcpy(&cm.max_i32, mx_sv.data(), 4);
                                                }
                                            } else if (!thrift::skip_field(p, end, mtype)) return false;
                                        }
                                    } else if (!thrift::skip_field(p, end, ctype)) return false;
                                }
                            }
                        } else if (rfid == 3 && rtype == 6) {
                            rg_rows = thrift::read_zigzag(p, end);
                        } else if (!thrift::skip_field(p, end, rtype)) return false;
                    }
                    if (parsed_cols != ncols) return false;
                    rg_num_rows_[static_cast<size_t>(r)] = rg_rows;
                }
            } else if (fid == 5 && type == 9) { // key_value_metadata
                has_kv_metadata_ = true;
                if (!thrift::skip_field(p, end, type)) return false;
            } else if (!thrift::skip_field(p, end, type)) return false;
        }
        return !columns_.empty() && num_rows_ >= 0;
    }

    int fd_ = -1;
    const uint8_t* mapped_ = nullptr;
    size_t file_size_ = 0;
    int64_t num_rows_ = 0;
    bool has_kv_metadata_ = false;
    std::vector<ColumnMeta> columns_;
    std::vector<int64_t> rg_num_rows_;
    std::vector<ChunkMeta> chunks_;
    std::vector<int64_t> rg_offsets_;
};

// Fast unrolled dictionary index unpackers (1..12 bits -> arbitrary destination type via lookup table).
template<unsigned bits, class OutT, class MapT>
inline bool unpack_dict_mapped(const uint8_t* data, const uint8_t* end, OutT* dest,
                               int64_t rows, const MapT* values, uint32_t size) noexcept {
    constexpr uint32_t mask = (1u << bits) - 1u;
    if (size > mask + 1u) return false;
    uint32_t largest = 0;
    while (rows > 0) {
        const uint32_t header = rle_header(data, end);
        const int64_t count = header >> 1;
        if (!count) return false;
        if (!(header & 1u)) {
            constexpr int bytes = (bits + 7) / 8;
            if (end - data < bytes || count > rows) return false;
            uint32_t id = 0;
            std::memcpy(&id, data, bytes);
            data += bytes;
            if (id >= size) return false;
            std::fill_n(dest, count, static_cast<OutT>(values[id]));
            dest += count;
            rows -= count;
            continue;
        }
        if (end - data < count * static_cast<int64_t>(bits)) return false;
        const uint8_t* run_end = data + count * static_cast<int64_t>(bits);
        if (count * 8 > rows && run_end != end) return false;
        const int64_t full = std::min(count, rows / 8);
        for (int64_t group = 0; group < full; ++group) {
            if constexpr (bits == 12) {
                const uint32_t w0 = load_u32(data);
                const uint32_t w1 = load_u32(data + 4);
                const uint32_t w2 = load_u32(data + 8);
                const uint32_t i0 =  w0        & 0xfffu;
                const uint32_t i1 = (w0 >> 12) & 0xfffu;
                const uint32_t i2 = (w0 >> 24) | ((w1 & 0xfu) << 8);
                const uint32_t i3 = (w1 >>  4) & 0xfffu;
                const uint32_t i4 = (w1 >> 16) & 0xfffu;
                const uint32_t i5 = (w1 >> 28) | ((w2 & 0xffu) << 4);
                const uint32_t i6 = (w2 >>  8) & 0xfffu;
                const uint32_t i7 = (w2 >> 20);
                largest = std::max(largest, std::max(std::max(std::max(i0, i1), std::max(i2, i3)),
                                                     std::max(std::max(i4, i5), std::max(i6, i7))));
                dest[0] = static_cast<OutT>(values[i0]);
                dest[1] = static_cast<OutT>(values[i1]);
                dest[2] = static_cast<OutT>(values[i2]);
                dest[3] = static_cast<OutT>(values[i3]);
                dest[4] = static_cast<OutT>(values[i4]);
                dest[5] = static_cast<OutT>(values[i5]);
                dest[6] = static_cast<OutT>(values[i6]);
                dest[7] = static_cast<OutT>(values[i7]);
            } else {
                constexpr int per_word = bits <= 8 ? 8 : 4;
                constexpr int bytes = (per_word * bits + 7) / 8;
                for (int j = 0; j < 8; j += per_word) {
                    uint64_t word = 0;
                    std::memcpy(&word, data + (j * bits) / 8, bytes);
                    word >>= (j * bits) % 8;
                    for (int k = 0; k < per_word; ++k) {
                        const uint32_t id = static_cast<uint32_t>((word >> (k * bits)) & mask);
                        largest = std::max(largest, id);
                        dest[j + k] = static_cast<OutT>(values[id]);
                    }
                }
            }
            dest += 8;
            data += bits;
        }
        rows -= full * 8;
        if (full != count) {
            for (int64_t i = 0; i < rows; ++i) {
                const uint32_t id = static_cast<uint32_t>(detail::cpu::load_bits(data, i * bits, bits));
                largest = std::max(largest, id);
                dest[i] = static_cast<OutT>(values[id]);
            }
            data = run_end;
            rows = 0;
        }
    }
    return data == end && largest < size;
}

template<class OutT, class MapT>
inline bool dispatch_unpack_dict(unsigned width, const uint8_t* data, const uint8_t* end,
                                 OutT* dest, int64_t rows, const MapT* padded_values, uint32_t size) noexcept {
    switch (width) {
        case 0:
            if (size < 1u) return false;
            std::fill_n(dest, rows, static_cast<OutT>(padded_values[0]));
            return true;
        case 1:  return unpack_dict_mapped<1>(data, end, dest, rows, padded_values, size);
        case 2:  return unpack_dict_mapped<2>(data, end, dest, rows, padded_values, size);
        case 3:  return unpack_dict_mapped<3>(data, end, dest, rows, padded_values, size);
        case 4:  return unpack_dict_mapped<4>(data, end, dest, rows, padded_values, size);
        case 5:  return unpack_dict_mapped<5>(data, end, dest, rows, padded_values, size);
        case 6:  return unpack_dict_mapped<6>(data, end, dest, rows, padded_values, size);
        case 7:  return unpack_dict_mapped<7>(data, end, dest, rows, padded_values, size);
        case 8:  return unpack_dict_mapped<8>(data, end, dest, rows, padded_values, size);
        case 9:  return unpack_dict_mapped<9>(data, end, dest, rows, padded_values, size);
        case 10: return unpack_dict_mapped<10>(data, end, dest, rows, padded_values, size);
        case 11: return unpack_dict_mapped<11>(data, end, dest, rows, padded_values, size);
        case 12: return unpack_dict_mapped<12>(data, end, dest, rows, padded_values, size);
        case 13: return unpack_dict_mapped<13>(data, end, dest, rows, padded_values, size);
        case 14: return unpack_dict_mapped<14>(data, end, dest, rows, padded_values, size);
        case 15: return unpack_dict_mapped<15>(data, end, dest, rows, padded_values, size);
        case 16: return unpack_dict_mapped<16>(data, end, dest, rows, padded_values, size);
        default: return false;
    }
}

// Fast bit-packed boolean predicate writer directly from dictionary index stream!
// Padded `match_lut` has 2^width entries of 0 or 1.
template<unsigned bits>
inline bool unpack_dict_bits(const uint8_t* data, const uint8_t* end, int64_t offset, int64_t rows,
                             uint8_t* out_bits, const uint8_t* match_lut, uint32_t size) noexcept {
    constexpr uint32_t mask = (1u << bits) - 1u;
    if (size > mask + 1u) return false;
    // Fast path when offset is byte-aligned (always true for 65536-row RGs!)
    const bool aligned = (offset % 8) == 0;
    uint32_t largest = 0;
    int64_t pos = offset;
    while (rows > 0) {
        const uint32_t header = rle_header(data, end);
        const int64_t count = header >> 1;
        if (!count) return false;
        if (!(header & 1u)) {
            constexpr int bytes = (bits + 7) / 8;
            if (end - data < bytes || count > rows) return false;
            uint32_t id = 0;
            std::memcpy(&id, data, bytes);
            data += bytes;
            if (id >= size) return false;
            const uint8_t bit = match_lut[id];
            if (bit) {
                int64_t rem = count;
                while (rem > 0 && (pos & 7)) {
                    std::atomic_ref<uint8_t>(out_bits[pos >> 3]).fetch_or(
                        static_cast<uint8_t>(1u << (pos & 7)), std::memory_order_relaxed);
                    ++pos; --rem;
                }
                if (rem >= 8) {
                    std::memset(out_bits + (pos >> 3), 0xff, static_cast<size_t>(rem >> 3));
                    pos += rem & ~int64_t{7};
                    rem &= 7;
                }
                while (rem > 0) {
                    std::atomic_ref<uint8_t>(out_bits[pos >> 3]).fetch_or(
                        static_cast<uint8_t>(1u << (pos & 7)), std::memory_order_relaxed);
                    ++pos; --rem;
                }
            } else {
                pos += count;
            }
            rows -= count;
            continue;
        }
        if (end - data < count * static_cast<int64_t>(bits)) return false;
        const uint8_t* run_end = data + count * static_cast<int64_t>(bits);
        if (count * 8 > rows && run_end != end) return false;
        const int64_t full = std::min(count, rows / 8);
        if (aligned && (pos & 7) == 0) {
            uint8_t* dst = out_bits + (pos >> 3);
            for (int64_t group = 0; group < full; ++group) {
                constexpr int per_word = bits <= 8 ? 8 : 4;
                constexpr int bytes = (per_word * bits + 7) / 8;
                uint8_t byte_out = 0;
                for (int j = 0; j < 8; j += per_word) {
                    uint64_t word = 0;
                    std::memcpy(&word, data + (j * bits) / 8, bytes);
                    word >>= (j * bits) % 8;
                    for (int k = 0; k < per_word; ++k) {
                        const uint32_t id = static_cast<uint32_t>((word >> (k * bits)) & mask);
                        largest = std::max(largest, id);
                        byte_out |= static_cast<uint8_t>(match_lut[id] << (j + k));
                    }
                }
                *dst++ = byte_out;
                data += bits;
            }
            pos += full * 8;
        } else {
            for (int64_t group = 0; group < full; ++group) {
                for (int i = 0; i < 8; ++i) {
                    const uint32_t id = static_cast<uint32_t>(detail::cpu::load_bits(data, i * bits, bits));
                    largest = std::max(largest, id);
                    if (match_lut[id]) {
                        std::atomic_ref<uint8_t>(out_bits[pos >> 3]).fetch_or(
                            static_cast<uint8_t>(1u << (pos & 7)), std::memory_order_relaxed);
                    }
                    ++pos;
                }
                data += bits;
            }
        }
        rows -= full * 8;
        if (full != count) {
            for (int64_t i = 0; i < rows; ++i) {
                const uint32_t id = static_cast<uint32_t>(detail::cpu::load_bits(data, i * bits, bits));
                largest = std::max(largest, id);
                if (match_lut[id]) {
                    std::atomic_ref<uint8_t>(out_bits[pos >> 3]).fetch_or(
                        static_cast<uint8_t>(1u << (pos & 7)), std::memory_order_relaxed);
                }
                ++pos;
            }
            data = run_end;
            rows = 0;
        }
    }
    return data == end && largest < size;
}

inline bool dispatch_unpack_dict_bits(unsigned width, const uint8_t* data, const uint8_t* end,
                                      int64_t offset, int64_t rows, uint8_t* out_bits,
                                      const uint8_t* match_lut, uint32_t size) noexcept {
    switch (width) {
        case 0: {
            if (size < 1u) return false;
            if (!match_lut[0]) return true;
            int64_t pos = offset, rem = rows;
            while (rem > 0 && (pos & 7)) {
                std::atomic_ref<uint8_t>(out_bits[pos >> 3]).fetch_or(
                    static_cast<uint8_t>(1u << (pos & 7)), std::memory_order_relaxed);
                ++pos; --rem;
            }
            if (rem >= 8) {
                std::memset(out_bits + (pos >> 3), 0xff, static_cast<size_t>(rem >> 3));
                pos += rem & ~int64_t{7};
                rem &= 7;
            }
            while (rem > 0) {
                std::atomic_ref<uint8_t>(out_bits[pos >> 3]).fetch_or(
                    static_cast<uint8_t>(1u << (pos & 7)), std::memory_order_relaxed);
                ++pos; --rem;
            }
            return true;
        }
        case 1:  return unpack_dict_bits<1>(data, end, offset, rows, out_bits, match_lut, size);
        case 2:  return unpack_dict_bits<2>(data, end, offset, rows, out_bits, match_lut, size);
        case 3:  return unpack_dict_bits<3>(data, end, offset, rows, out_bits, match_lut, size);
        case 4:  return unpack_dict_bits<4>(data, end, offset, rows, out_bits, match_lut, size);
        case 5:  return unpack_dict_bits<5>(data, end, offset, rows, out_bits, match_lut, size);
        case 6:  return unpack_dict_bits<6>(data, end, offset, rows, out_bits, match_lut, size);
        case 7:  return unpack_dict_bits<7>(data, end, offset, rows, out_bits, match_lut, size);
        case 8:  return unpack_dict_bits<8>(data, end, offset, rows, out_bits, match_lut, size);
        case 9:  return unpack_dict_bits<9>(data, end, offset, rows, out_bits, match_lut, size);
        case 10: return unpack_dict_bits<10>(data, end, offset, rows, out_bits, match_lut, size);
        case 11: return unpack_dict_bits<11>(data, end, offset, rows, out_bits, match_lut, size);
        case 12: return unpack_dict_bits<12>(data, end, offset, rows, out_bits, match_lut, size);
        default: return false;
    }
}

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

// Helper to parse one single-page dictionary column chunk (numeric or string) from MappedParquet.
// Returns pointers to uncompressed dictionary payload & RLE index stream (after def-levels & bit-width).
struct DictChunkView {
    const uint8_t* dict_data = nullptr;
    size_t dict_size = 0;
    int32_t dict_count = 0;
    const uint8_t* idx_data = nullptr;
    const uint8_t* idx_end = nullptr;
    unsigned bit_width = 0;
};

// Open ONLY the dictionary page of a dictionary-encoded chunk (skips data page I/O & Zstd!).
// Ideal when only unique dictionary entries are needed (e.g. Q16 brand/type label discovery).
inline bool open_dict_page_only(const MappedParquet& pq, int rg, int col,
                                std::vector<uint8_t>& raw_scratch,
                                std::vector<uint8_t>& dict_scratch,
                                const uint8_t*& dict_data, size_t& dict_size,
                                int32_t& dict_count) {
    const auto& cm = pq.row_group(rg).columns[col];
    const auto& col_meta = pq.column(col);
    if (!cm.has_dict_offset || (cm.codec != CODEC_ZSTD && cm.codec != CODEC_UNCOMPRESSED)) return false;
    if (col_meta.repetition_type == 2 || cm.total_compressed_size <= 0) return false;
    if (cm.data_page_offset <= cm.dictionary_page_offset) return false;
    const size_t start_off = static_cast<size_t>(cm.dictionary_page_offset);
    const size_t dict_chunk_sz = static_cast<size_t>(cm.data_page_offset - cm.dictionary_page_offset);
    if (dict_chunk_sz > static_cast<size_t>(cm.total_compressed_size)) return false;
    const uint8_t* chunk = pq.slice_ptr(start_off, dict_chunk_sz);
    if (!chunk) {
        if (raw_scratch.size() < dict_chunk_sz) raw_scratch.resize(dict_chunk_sz);
        if (!pq.pread_exact(start_off, raw_scratch.data(), dict_chunk_sz)) return false;
        chunk = raw_scratch.data();
    }
    PageHeader dh{};
    if (!parse_page_header(chunk, dict_chunk_sz, dh)) return false;
    if (dh.type != PAGE_DICTIONARY || dh.num_values <= 0 ||
        (dh.encoding != ENC_PLAIN && dh.encoding != ENC_PLAIN_DICTIONARY)) return false;
    if (dh.hdr_len + static_cast<size_t>(dh.compressed_size) > dict_chunk_sz) return false;
    const uint8_t* dptr = decompress_page(chunk + dh.hdr_len, dh.compressed_size,
                                          dh.uncompressed_size, cm.codec, dict_scratch);
    if (!dptr) return false;
    dict_data = dptr;
    dict_size = static_cast<size_t>(dh.uncompressed_size);
    dict_count = dh.num_values;
    return true;
}

inline bool open_dict_chunk(const MappedParquet& pq, int rg, int col,
                            std::vector<uint8_t>& raw_scratch,
                            std::vector<uint8_t>& dict_scratch, std::vector<uint8_t>& data_scratch,
                            DictChunkView& out) {
    const auto& cm = pq.row_group(rg).columns[col];
    const auto& col_meta = pq.column(col);
    const int64_t rows = pq.row_group(rg).num_rows;
    if (!cm.has_dict_offset || (cm.codec != CODEC_ZSTD && cm.codec != CODEC_UNCOMPRESSED)) return false;
    if (col_meta.repetition_type == 2 || cm.total_compressed_size <= 0) return false;
    const size_t start_off = static_cast<size_t>(cm.dictionary_page_offset);
    const size_t chunk_sz = static_cast<size_t>(cm.total_compressed_size);
    const uint8_t* chunk = pq.slice_ptr(start_off, chunk_sz);
    if (!chunk) {
        if (raw_scratch.size() < chunk_sz) raw_scratch.resize(chunk_sz);
        if (!pq.pread_exact(start_off, raw_scratch.data(), chunk_sz)) return false;
        chunk = raw_scratch.data();
    }

    PageHeader dh{};
    if (!parse_page_header(chunk, chunk_sz, dh)) return false;
    if (dh.type != PAGE_DICTIONARY || dh.num_values <= 0 ||
        (dh.encoding != ENC_PLAIN && dh.encoding != ENC_PLAIN_DICTIONARY)) return false;
    const size_t dict_payload_off = dh.hdr_len;
    if (dict_payload_off + static_cast<size_t>(dh.compressed_size) > chunk_sz) return false;

    const size_t data_rel = dict_payload_off + static_cast<size_t>(dh.compressed_size);
    if (static_cast<int64_t>(start_off + data_rel) != cm.data_page_offset) return false;
    PageHeader ph{};
    if (!parse_page_header(chunk + data_rel, chunk_sz - data_rel, ph)) return false;
    if (ph.type != PAGE_DATA_V1 || ph.num_values != rows ||
        (ph.encoding != ENC_PLAIN_DICTIONARY && ph.encoding != ENC_RLE_DICTIONARY)) return false;
    const size_t data_payload_rel = data_rel + ph.hdr_len;
    if (data_payload_rel + static_cast<size_t>(ph.compressed_size) != chunk_sz)
        return false; // multi-page!

    const uint8_t* dptr = decompress_page(chunk + dict_payload_off, dh.compressed_size,
                                          dh.uncompressed_size, cm.codec, dict_scratch);
    const uint8_t* pptr = decompress_page(chunk + data_payload_rel, ph.compressed_size,
                                          ph.uncompressed_size, cm.codec, data_scratch);
    if (!dptr || !pptr) return false;

    size_t skip = 0;
    if (col_meta.repetition_type == 1) { // OPTIONAL
        if (ph.def_level_encoding != ENC_RLE) return false;
        skip = check_v1_all_defined(pptr, static_cast<size_t>(ph.uncompressed_size), rows);
        if (!skip) return false;
    }
    if (skip + 1u > static_cast<size_t>(ph.uncompressed_size)) return false;
    const unsigned width = pptr[skip];
    if (width > 16 || (width == 0 && dh.num_values != 1)) return false;

    out.dict_data = dptr;
    out.dict_size = static_cast<size_t>(dh.uncompressed_size);
    out.dict_count = dh.num_values;
    out.idx_data = pptr + skip + 1u;
    out.idx_end = pptr + ph.uncompressed_size;
    out.bit_width = width;
    return true;
}

// Extract specific row indices from a PLAIN or PLAIN_DICTIONARY BYTE_ARRAY column (e.g. top-K winners!).
// `row_ids` need not be sorted; output[k] gets string at row_ids[k].
inline bool gather_strings_at_rows(const MappedParquet& pq, int col,
                                   const std::vector<int64_t>& row_ids,
                                   std::vector<std::string>& out) {
    out.assign(row_ids.size(), std::string{});
    if (row_ids.empty()) return true;
    const auto& col_meta = pq.column(col);
    if (col_meta.physical_type != PT_BYTE_ARRAY || col_meta.repetition_type == 2) return false;
    const int nrg = pq.num_row_groups();
    struct Req { int rg; int64_t local_row; size_t out_idx; };
    std::vector<Req> reqs;
    reqs.reserve(row_ids.size());
    for (size_t i = 0; i < row_ids.size(); ++i) {
        const int64_t r = row_ids[i];
        if (r < 0 || r >= pq.num_rows()) return false;
        int lo = 0, hi = nrg - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (pq.rg_offset(mid) <= r) lo = mid;
            else hi = mid - 1;
        }
        reqs.push_back({lo, r - pq.rg_offset(lo), i});
    }
    std::sort(reqs.begin(), reqs.end(), [](const Req& a, const Req& b) {
        return a.rg != b.rg ? a.rg < b.rg : a.local_row < b.local_row;
    });

    std::vector<std::pair<size_t, size_t>> rg_spans;
    for (size_t i = 0; i < reqs.size();) {
        size_t j = i + 1;
        while (j < reqs.size() && reqs[j].rg == reqs[i].rg) ++j;
        rg_spans.push_back({i, j});
        i = j;
    }

    std::atomic<bool> ok{true};
    const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(rg_spans.size()),
                                              detail::parallel::hardware_lanes());
    std::atomic<size_t> next_span{0};
    detail::parallel::run_lanes(lanes, [&](unsigned) {
        std::vector<uint8_t> rscratch, dscratch, pscratch;
        for (;;) {
            const size_t si = next_span.fetch_add(1, std::memory_order_relaxed);
            if (si >= rg_spans.size() || !ok.load(std::memory_order_relaxed)) break;
            const auto [beg, end_i] = rg_spans[si];
            const int rg = reqs[beg].rg;
            const auto& cm = pq.row_group(rg).columns[col];
            const int64_t rg_rows = pq.row_group(rg).num_rows;
            if (cm.has_dict_offset) {
                DictChunkView dv{};
                if (!open_dict_chunk(pq, rg, col, rscratch, dscratch, pscratch, dv)) { ok = false; break; }
                std::vector<std::string_view> labels;
                labels.reserve(dv.dict_count);
                const uint8_t* dp = dv.dict_data;
                const uint8_t* dend = dp + dv.dict_size;
                for (int32_t k = 0; k < dv.dict_count; ++k) {
                    if (dend - dp < 4) { ok = false; break; }
                    const uint32_t slen = load_u32(dp); dp += 4;
                    if (static_cast<size_t>(dend - dp) < slen) { ok = false; break; }
                    labels.emplace_back(reinterpret_cast<const char*>(dp), slen);
                    dp += slen;
                }
                if (!ok) break;
                std::vector<uint32_t> padded(1u << dv.bit_width, 0);
                for (int32_t k = 0; k < dv.dict_count; ++k) padded[k] = static_cast<uint32_t>(k);
                std::vector<uint32_t> ids(static_cast<size_t>(rg_rows));
                if (!dispatch_unpack_dict(dv.bit_width, dv.idx_data, dv.idx_end,
                                          ids.data(), rg_rows, padded.data(),
                                          static_cast<uint32_t>(dv.dict_count))) {
                    ok = false; break;
                }
                for (size_t k = beg; k < end_i; ++k) {
                    out[reqs[k].out_idx] = std::string(labels[ids[reqs[k].local_row]]);
                }
            } else {
                const size_t off = static_cast<size_t>(cm.data_page_offset);
                const size_t csz = static_cast<size_t>(cm.total_compressed_size);
                const uint8_t* chunk = pq.slice_ptr(off, csz);
                if (!chunk) {
                    if (rscratch.size() < csz) rscratch.resize(csz);
                    if (!pq.pread_exact(off, rscratch.data(), csz)) { ok = false; break; }
                    chunk = rscratch.data();
                }
                PageHeader ph{};
                if (!parse_page_header(chunk, csz, ph) || ph.type != PAGE_DATA_V1 ||
                    ph.num_values != rg_rows || ph.encoding != ENC_PLAIN ||
                    ph.hdr_len + static_cast<size_t>(ph.compressed_size) != csz) {
                    ok = false; break;
                }
                const uint8_t* page = decompress_page(chunk + ph.hdr_len, ph.compressed_size,
                                                      ph.uncompressed_size, cm.codec, pscratch);
                if (!page) { ok = false; break; }
                size_t skip = 0;
                if (col_meta.repetition_type == 1) {
                    if (ph.def_level_encoding != ENC_RLE) { ok = false; break; }
                    skip = check_v1_all_defined(page, static_cast<size_t>(ph.uncompressed_size), rg_rows);
                    if (!skip) { ok = false; break; }
                }
                const uint8_t* p = page + skip;
                const uint8_t* pend = page + ph.uncompressed_size;
                int64_t cur_row = 0;
                const int64_t max_row = reqs[end_i - 1].local_row;
                size_t ri = beg;
                while (cur_row <= max_row) {
                    if (pend - p < 4) { ok = false; break; }
                    const uint32_t slen = load_u32(p); p += 4;
                    if (static_cast<size_t>(pend - p) < slen) { ok = false; break; }
                    while (ri < end_i && reqs[ri].local_row == cur_row) {
                        out[reqs[ri].out_idx].assign(reinterpret_cast<const char*>(p), slen);
                        ++ri;
                    }
                    p += slen;
                    ++cur_row;
                }
            }
        }
    });
    return ok.load();
}

} // namespace ma::parquet_scan::fast
