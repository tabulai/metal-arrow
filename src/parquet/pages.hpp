#pragma once
// Read one column chunk and decompress its pages with the bundled Zstd
// (third_party/zstd), which decodes these pages about a fifth faster than
// the copy inside Arrow C++. Only flat V1 data pages and dictionary pages,
// uncompressed or Zstd, are handled; load() returns false for anything else
// and callers then use libparquet's own readers.
#include <arrow/buffer.h>
#include <arrow/io/interfaces.h>
#include <parquet/metadata.h>
#include <parquet/types.h>
#include <zstd.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace ma::parquet_scan::pages {

enum class Kind : uint8_t { dictionary, data };

struct Page {
    Kind kind = Kind::data;
    int32_t values = 0;
    parquet::Encoding::type encoding = parquet::Encoding::PLAIN;
    parquet::Encoding::type levels = parquet::Encoding::RLE; // definition levels of a V1 data page
    const uint8_t* data = nullptr;
    int64_t size = 0;
};

namespace compact {
// The subset of the Thrift compact protocol that page headers use.
class Reader {
public:
    Reader(const uint8_t* p, const uint8_t* end) : p_(p), end_(end) {}
    bool ok() const { return ok_; }
    const uint8_t* position() const { return p_; }

    uint64_t varint() {
        uint64_t result = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            if (p_ >= end_) break;
            const uint8_t byte = *p_++;
            result |= uint64_t(byte & 0x7F) << shift;
            if (!(byte & 0x80)) return result;
        }
        ok_ = false;
        return 0;
    }
    int64_t zigzag() {
        const auto v = varint();
        return static_cast<int64_t>(v >> 1) ^ -static_cast<int64_t>(v & 1);
    }
    // The next field of the current struct, or false at its end.
    bool field(int16_t& last, int16_t& id, uint8_t& type) {
        if (p_ >= end_) {
            ok_ = false;
            return false;
        }
        const uint8_t byte = *p_++;
        if (!byte) return false;
        type = byte & 0x0F;
        id = (byte >> 4) ? static_cast<int16_t>(last + (byte >> 4)) : static_cast<int16_t>(zigzag());
        last = id;
        return ok_;
    }
    void skip(uint8_t type, int depth = 0) {
        if (depth > 32) {
            ok_ = false;
            return;
        }
        switch (type) {
        case 1: case 2: return;                      // Booleans carry their value in the type
        case 3: advance(1); return;                  // byte
        case 4: case 5: case 6: varint(); return;    // i16, i32, i64
        case 7: advance(8); return;                  // double
        case 8: advance(varint()); return;           // binary
        case 9: case 10: {                           // list, set
            if (p_ >= end_) break;
            const uint8_t header = *p_++;
            uint64_t n = header >> 4;
            if (n == 15) n = varint();
            for (uint64_t i = 0; i < n && ok_; ++i) element(header & 0x0F, depth + 1);
            return;
        }
        case 11: {                                   // map
            const uint64_t n = varint();
            if (!n) return;
            if (p_ >= end_) break;
            const uint8_t types = *p_++;
            for (uint64_t i = 0; i < n && ok_; ++i) {
                element(types >> 4, depth + 1);
                element(types & 0x0F, depth + 1);
            }
            return;
        }
        case 12: {                                   // struct
            int16_t last = 0, id = 0;
            uint8_t inner = 0;
            while (ok_ && field(last, id, inner)) skip(inner, depth + 1);
            return;
        }
        default: break;
        }
        ok_ = false;
    }

private:
    // Booleans inside lists and maps take a whole byte.
    void element(uint8_t type, int depth) {
        if (type == 1 || type == 2) advance(1);
        else skip(type, depth);
    }
    void advance(uint64_t n) {
        if (static_cast<uint64_t>(end_ - p_) < n) ok_ = false;
        else p_ += n;
    }
    const uint8_t* p_;
    const uint8_t* end_;
    bool ok_ = true;
};
} // namespace compact

// PageHeader and the data or dictionary page header nested in it.
struct Header {
    int32_t type = -1, uncompressed = -1, compressed = -1;
    int32_t values = -1, encoding = -1, levels = -1;
    bool other = false; // index or V2 data page header present
};

inline bool parse_header(const uint8_t* p, const uint8_t* end, Header& h, int64_t& used) {
    compact::Reader in(p, end);
    int16_t last = 0, id = 0;
    uint8_t type = 0;
    auto i32 = [&](uint8_t t, int32_t& out) {
        if (t != 5) return false;
        const auto v = in.zigzag();
        if (v < INT32_MIN || v > INT32_MAX) return false;
        out = static_cast<int32_t>(v);
        return true;
    };
    while (in.ok() && in.field(last, id, type)) {
        bool known = false;
        if (id == 1) known = i32(type, h.type);
        else if (id == 2) known = i32(type, h.uncompressed);
        else if (id == 3) known = i32(type, h.compressed);
        else if ((id == 5 || id == 7) && type == 12) {
            known = true;
            int16_t inner_last = 0, inner = 0;
            uint8_t inner_type = 0;
            while (in.ok() && in.field(inner_last, inner, inner_type)) {
                bool read = false;
                if (inner == 1) read = i32(inner_type, h.values);
                else if (inner == 2) read = i32(inner_type, h.encoding);
                else if (inner == 3 && id == 5) read = i32(inner_type, h.levels);
                if (!read) in.skip(inner_type);
            }
        } else if (id == 6 || id == 8) {
            h.other = true;
        }
        if (!known) in.skip(type);
    }
    used = in.position() - p;
    return in.ok();
}

// One per worker lane: owns a decompression context and the page buffer.
class Reader {
public:
    Reader() : ctx_(ZSTD_createDCtx()) {}
    ~Reader() { ZSTD_freeDCtx(ctx_); }
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    const std::vector<Page>& pages() const { return pages_; }

    // Decompress every page of one column chunk, or return false when the
    // codec or page layout needs libparquet.
    bool load(arrow::io::RandomAccessFile& file, const parquet::ColumnChunkMetaData& meta) {
        pages_.clear();
        const auto codec = meta.compression();
        if (!ctx_ || (codec != parquet::Compression::ZSTD && codec != parquet::Compression::UNCOMPRESSED))
            return false;
        int64_t start = meta.data_page_offset();
        if (meta.has_dictionary_page()) {
            const auto dict = meta.dictionary_page_offset();
            if (dict <= 0 || dict > start) return false;
            start = dict;
        }
        const int64_t length = meta.total_compressed_size();
        if (start < 0 || length <= 0) return false;
        auto read = file.ReadAt(start, length);
        if (!read.ok() || !*read || (*read)->size() != length) return false;
        raw_ = std::move(read).ValueUnsafe();
        const uint8_t* base = raw_->data();
        headers_.clear();
        int64_t pos = 0, total = 0;
        while (pos < length) {
            Header h;
            int64_t used = 0;
            if (!parse_header(base + pos, base + length, h, used) || h.other || h.compressed < 0 ||
                h.uncompressed < 0 || h.values < 0 || h.encoding < 0 || used > length - pos ||
                h.compressed > length - pos - used || (h.type != 0 && h.type != 2) || (h.type == 0 && h.levels < 0))
                return false;
            if (codec == parquet::Compression::UNCOMPRESSED && h.compressed != h.uncompressed) return false;
            headers_.push_back({h, pos + used});
            total += h.uncompressed;
            pos += used + h.compressed;
        }
        if (codec == parquet::Compression::ZSTD && static_cast<int64_t>(arena_.size()) < total)
            arena_.resize(static_cast<size_t>(total));
        int64_t out = 0;
        for (const auto& [h, payload] : headers_) {
            Page page;
            page.kind = h.type == 2 ? Kind::dictionary : Kind::data;
            page.values = h.values;
            page.encoding = static_cast<parquet::Encoding::type>(h.encoding);
            if (h.levels >= 0) page.levels = static_cast<parquet::Encoding::type>(h.levels);
            page.size = h.uncompressed;
            if (codec == parquet::Compression::UNCOMPRESSED) {
                page.data = base + payload;
            } else {
                uint8_t* dest = arena_.data() + out;
                const size_t got = ZSTD_decompressDCtx(ctx_, dest, static_cast<size_t>(h.uncompressed),
                                                       base + payload, static_cast<size_t>(h.compressed));
                if (ZSTD_isError(got) || got != static_cast<size_t>(h.uncompressed)) return false;
                page.data = dest;
                out += h.uncompressed;
            }
            pages_.push_back(page);
        }
        return true;
    }

private:
    struct Found { Header header; int64_t payload; };
    ZSTD_DCtx* ctx_;
    std::shared_ptr<arrow::Buffer> raw_;
    std::vector<uint8_t> arena_;
    std::vector<Found> headers_;
    std::vector<Page> pages_;
};

} // namespace ma::parquet_scan::pages
