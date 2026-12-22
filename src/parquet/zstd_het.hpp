#pragma once
// Heterogeneous 40-core Metal GPU + 16-core CPU Zstd frame decompression engine.
// Supports both RAW-literal and Huffman-literal Zstd blocks, optional 8-byte
// Parquet V1 definition-level header stripping straight into contiguous Arrow
// output buffers, and overlapped CPU work while the GPU executes asynchronously.

#include "fast_parquet.hpp"

#ifdef MA_ENABLE_METAL
#include "../kernels/zstd_decode.h"
#include "../runtime/gpu_support.hpp"
#endif

#include <atomic>
#include <chrono>
#include <functional>

namespace ma::parquet_scan::het {

using namespace fast;

struct ZstdFrameJob {
    const MappedParquet* pq_override = nullptr; // if non-null, read from this file instead of `pq`
    uint64_t src_off = 0;         // byte offset in MappedParquet::data()
    uint32_t src_len = 0;         // compressed Zstd frame size
    uint32_t uncomp_len = 0;      // full uncompressed page size (including optional def-level header)
    uint8_t* dst_host = nullptr;  // host destination pointer (post-strip)
    uint64_t dst_gpu = 0;         // Metal 3 GPU address of destination (post-strip), 0 if host-only
    int64_t rows = 0;             // row count for verifying 8-byte V1 all-defined header
    int64_t divisor = 1;          // optional exact post-decode division (1 or 100 for whole decimals)
    uint8_t strip_bytes = 0;      // 0 (no strip) or 8 (strip & verify 8-byte V1 def-level header)
    bool allow_gpu = true;        // false for non-ZSTD or unusual frames
};

// Only a single PLAIN V1 page with an exact output size can write directly
// into a fixed-width column. Optional columns also validate the decoded
// definition levels before the result can be consumed.
inline bool numeric_frame(const MappedParquet& mp, int rg, int column, size_t width,
                          uint8_t* host, uint64_t gpu_base, ZstdFrameJob& job) {
    const auto group = mp.row_group(rg);
    const auto& cm = group.columns[column];
    const auto& col = mp.column(column);
    if (group.num_rows <= 0 || cm.has_dict_offset || cm.codec != CODEC_ZSTD ||
        cm.total_compressed_size <= 0 || cm.data_page_offset < 0) return false;
    const size_t off = static_cast<size_t>(cm.data_page_offset);
    uint8_t buf[128];
    const size_t probe = std::min<size_t>(sizeof(buf), cm.total_compressed_size);
    if (!mp.pread_exact(off, buf, probe)) return false;
    PageHeader ph{};
    if (!parse_page_header(buf, probe, ph) || ph.type != PAGE_DATA_V1 ||
        ph.num_values != group.num_rows || ph.encoding != ENC_PLAIN ||
        ph.hdr_len + static_cast<size_t>(ph.compressed_size) != static_cast<size_t>(cm.total_compressed_size))
        return false;
    const size_t payload = static_cast<size_t>(group.num_rows) * width;
    if (ph.uncompressed_size < 0 || static_cast<size_t>(ph.uncompressed_size) < payload) return false;
    const size_t extra = static_cast<size_t>(ph.uncompressed_size) - payload;
    if (!(col.repetition_type == 0 && extra == 0) &&
        !(col.repetition_type == 1 && ph.def_level_encoding == ENC_RLE && extra >= 6 && extra <= 10))
        return false;
    const size_t offset = static_cast<size_t>(mp.rg_offset(rg)) * width;
    job.pq_override = &mp;
    job.src_off = off + ph.hdr_len;
    job.src_len = static_cast<uint32_t>(ph.compressed_size);
    job.uncomp_len = static_cast<uint32_t>(ph.uncompressed_size);
    job.dst_host = host + offset;
    job.dst_gpu = gpu_base ? gpu_base + offset : 0;
    job.rows = group.num_rows;
    job.strip_bytes = static_cast<uint8_t>(extra);
    return true;
}

// Exact post-decode division helper (matches scan.cpp semantics).
inline bool divide_exact_i64(int64_t* values, int64_t count, int64_t divisor) noexcept {
    if (divisor == 1) return true;
    bool fraction = false;
    if (divisor == 100) {
        for (int64_t i = 0; i < count; ++i) {
            fraction |= (values[i] % 100) != 0;
            values[i] /= 100;
        }
    } else {
        for (int64_t i = 0; i < count; ++i) {
            fraction |= (values[i] % divisor) != 0;
            values[i] /= divisor;
        }
    }
    return !fraction;
}

// Decode a single Zstd frame on CPU via pread into dst_host, verifying and stripping def-level header if needed.
inline bool decode_frame_cpu(const MappedParquet& pq, const ZstdFrameJob& job,
                             std::vector<uint8_t>& raw_scratch, std::vector<uint8_t>& scratch) noexcept {
    const MappedParquet& src_pq = job.pq_override ? *job.pq_override : pq;
    const uint8_t* src = src_pq.slice_ptr(job.src_off, job.src_len);
    if (!src) {
        if (raw_scratch.size() < job.src_len) raw_scratch.resize(job.src_len);
        if (!src_pq.pread_exact(job.src_off, raw_scratch.data(), job.src_len)) return false;
        src = raw_scratch.data();
    }
    if (job.strip_bytes == 0) {
        if (auto raw = try_zstd_raw_slice(src, job.src_len); raw.data && raw.size == job.uncomp_len) {
            std::memcpy(job.dst_host, raw.data, job.uncomp_len);
        } else {
            const size_t r = ZSTD_decompressDCtx(thread_dctx(), job.dst_host, job.uncomp_len, src, job.src_len);
            if (ZSTD_isError(r) || r != job.uncomp_len) return false;
        }
        return job.divisor == 1 || divide_exact_i64(reinterpret_cast<int64_t*>(job.dst_host), job.rows, job.divisor);
    }
    const uint8_t* page = nullptr;
    if (auto raw = try_zstd_raw_slice(src, job.src_len); raw.data && raw.size == job.uncomp_len) {
        page = raw.data;
    } else {
        if (scratch.size() < job.uncomp_len) scratch.resize(job.uncomp_len);
        const size_t r = ZSTD_decompressDCtx(thread_dctx(), scratch.data(), job.uncomp_len, src, job.src_len);
        if (ZSTD_isError(r) || r != job.uncomp_len) return false;
        page = scratch.data();
    }
    const size_t skip = check_v1_all_defined(page, job.uncomp_len, job.rows);
    if (skip != job.strip_bytes || skip > job.uncomp_len) return false;
    const size_t payload = job.uncomp_len - skip;
    std::memcpy(job.dst_host, page + skip, payload);
    return job.divisor == 1 || divide_exact_i64(reinterpret_cast<int64_t*>(job.dst_host), job.rows, job.divisor);
}

#ifdef MA_ENABLE_METAL
namespace detail_zstd {

static constexpr uint8_t LL_BITS[36] = {
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    1,1,1,1,2,2,3,3,4,6,7,8,9,10,11,12,
    13,14,15,16
};
static constexpr uint8_t ML_BITS[53] = {
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    1,1,1,1,2,2,3,3,4,4,5,7,8,9,10,11,
    12,13,14,15,16
};
static constexpr int16_t LL_DEF[36] = {
    4,3,2,2,2,2,2,2,2,2,2,2,2,1,1,1,2,2,
    2,2,2,2,2,2,2,3,2,1,1,1,1,1,-1,-1,-1,-1
};
static constexpr int16_t ML_DEF[53] = {
    1,4,3,2,2,2,2,2,2,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1
};
static constexpr int16_t OF_DEF[29] = {
    1,1,1,1,1,1,2,2,2,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,-1,-1,-1,-1,-1
};

inline void build_fse_packed(const int16_t* norm, uint32_t nsyms, uint32_t tlog,
                             uint32_t* tbl, int kind) noexcept {
    const uint32_t tsz = 1u << tlog;
    uint32_t high = tsz - 1u;
    uint16_t snext[256];
    uint8_t spos[512];
    for (uint32_t s = 0; s < nsyms; ++s) {
        if (norm[s] == -1) { spos[high--] = uint8_t(s); snext[s] = 1; }
        else snext[s] = uint16_t(norm[s]);
    }
    const uint32_t step = (tsz >> 1) + (tsz >> 3) + 3u;
    const uint32_t mask = tsz - 1u;
    uint32_t pos = 0;
    for (uint32_t s = 0; s < nsyms; ++s) {
        for (int i = 0; i < norm[s]; ++i) {
            spos[pos] = uint8_t(s);
            do { pos = (pos + step) & mask; } while (pos > high);
        }
    }
    for (uint32_t i = 0; i < tsz; ++i) {
        const uint8_t s = spos[i];
        const uint32_t ns = snext[s]++;
        const uint32_t nb = tlog - (31u - __builtin_clz(ns));
        const uint32_t nbase = (ns << nb) - tsz;
        const uint32_t eb = (kind == 0) ? LL_BITS[s] : (kind == 1 ? s : (kind == 2 ? ML_BITS[s] : 0u));
        tbl[i] = uint32_t(s) | (nb << 6) | (nbase << 10) | (eb << 19);
    }
}

inline uint32_t read_fse_packed(const uint8_t* src, uint32_t sz, uint32_t max_sym, uint32_t max_log,
                                uint8_t& out_log, uint32_t* out, uint32_t& out_len, int kind) noexcept {
    if (sz < 1) return 0;
    uint32_t bp = 0;
    auto peek = [&](uint32_t n) noexcept -> uint32_t {
        const uint32_t bo = bp >> 3, sh = bp & 7u;
        uint32_t v = 0;
        if (bo + 4 <= sz) v = load_u32(src + bo);
        else for (uint32_t i = 0; i < 4 && bo + i < sz; ++i) v |= uint32_t(src[bo + i]) << (i * 8u);
        return (v >> sh) & ((1u << n) - 1u);
    };
    const uint32_t alog = peek(4) + 5u;
    bp += 4;
    if (alog > max_log) return 0;
    out_log = uint8_t(alog);
    int rem = (1 << alog) + 1;
    uint32_t th = 1u << alog, nb = alog + 1u;
    int16_t norm[256] = {};
    uint32_t sym = 0;
    bool prev0 = false;
    while (rem > 1 && sym <= max_sym) {
        if (prev0) {
            uint32_t r = peek(2); bp += 2;
            while (r == 3 && sym <= max_sym) { sym += 3; r = peek(2); bp += 2; }
            sym += r;
            if (sym > max_sym) break;
        }
        const uint32_t mv = (2u * th - 1u) - uint32_t(rem);
        const uint32_t lo = peek(nb - 1u);
        uint32_t val;
        if (lo < mv) { val = lo; bp += nb - 1u; }
        else { val = peek(nb); bp += nb; if (val >= th) val -= mv; }
        const int cnt = int(val) - 1;
        rem -= (cnt < 0) ? -cnt : cnt;
        norm[sym++] = int16_t(cnt);
        prev0 = (cnt == 0);
        while (rem < int(th)) { nb--; th >>= 1; }
    }
    if (rem != 1) return 0;
    const uint32_t bytes = (bp + 7u) >> 3;
    if (bytes > sz) return 0;
    out_len = 1u << alog;
    if (out) build_fse_packed(norm, sym, alog, out, kind);
    return bytes;
}

// Fast CPU backward bitstream reader for Huffman literals.
struct CpuRevBits {
    const uint8_t* start = nullptr;
    const uint8_t* ptr = nullptr;
    uint64_t bitC = 0;
    uint32_t bitsConsumed = 0;

    bool init(const uint8_t* p, size_t len) noexcept {
        if (len == 0 || p[len - 1] == 0) return false;
        start = p;
        const uint32_t top = 31u - __builtin_clz(uint32_t(p[len - 1]));
        if (len >= 8) {
            ptr = p + len - 8;
            bitC = load_u64(ptr);
            bitsConsumed = 8u - top;
        } else {
            ptr = p;
            uint64_t v = 0;
            for (size_t i = 0; i < len; ++i) v |= uint64_t(p[i]) << (i * 8u);
            bitC = v;
            bitsConsumed = 64u - uint32_t((len - 1u) * 8u + top);
        }
        return true;
    }
    inline void reload() noexcept {
        const uint32_t bytes = bitsConsumed >> 3;
        if (ptr >= start + bytes) {
            ptr -= bytes;
            bitsConsumed &= 7u;
            bitC = load_u64(ptr);
        } else if (ptr > start) {
            const uint32_t avail = static_cast<uint32_t>(ptr - start);
            ptr = start;
            bitsConsumed -= avail << 3;
            bitC = load_u64(ptr);
        }
    }
    inline uint32_t peek(uint32_t nb) const noexcept {
        return nb ? static_cast<uint32_t>((bitC << bitsConsumed) >> (64u - nb)) : 0u;
    }
    inline void consume(uint32_t nb) noexcept { bitsConsumed += nb; }
    inline uint32_t read(uint32_t nb) noexcept {
        const uint32_t v = peek(nb);
        bitsConsumed += nb;
        return v;
    }
    inline bool at_end_and_insufficient(uint32_t nb) const noexcept {
        return ptr == start && bitsConsumed + nb > 64u;
    }
};

struct CpuHuffTable {
    uint16_t tbl[2048]; // (sym << 4) | nb_bits
    uint32_t max_bits = 0;
    bool valid = false;
};

inline uint32_t decode_huff_table_cpu(const uint8_t* src, uint32_t sz, CpuHuffTable& out) noexcept {
    out.valid = false;
    if (sz < 1) return 0;
    const uint8_t hdr = src[0];
    uint8_t weights[256];
    uint32_t nsyms = 0;
    uint32_t consumed = 0;
    if (hdr >= 128) {
        nsyms = uint32_t(hdr) - 127u;
        const uint32_t nbytes = (nsyms + 1u) >> 1;
        if (1u + nbytes > sz) return 0;
        for (uint32_t i = 0; i < nsyms; ++i) {
            const uint8_t b = src[1u + (i >> 1)];
            weights[i] = (i & 1u) ? (b & 0xfu) : (b >> 4);
        }
        consumed = 1u + nbytes;
    } else {
        const uint32_t csz = hdr;
        if (1u + csz > sz) return 0;
        uint32_t tmp_fse[64];
        uint8_t tlog = 0;
        uint32_t tlen = 0;
        const uint32_t hsz = read_fse_packed(src + 1u, csz, 12, 6, tlog, tmp_fse, tlen, 3);
        if (!hsz || hsz >= csz) return 0;
        CpuRevBits rb;
        if (!rb.init(src + 1u + hsz, csz - hsz)) return 0;
        uint32_t st1 = rb.read(tlog);
        uint32_t st2 = rb.read(tlog);
        rb.reload();
        for (;;) {
            if (nsyms >= 254) return 0;
            const uint32_t e1 = tmp_fse[st1];
            weights[nsyms++] = uint8_t(e1 & 63u);
            const uint32_t nb1 = (e1 >> 6) & 15u;
            if (rb.at_end_and_insufficient(nb1)) {
                weights[nsyms++] = uint8_t(tmp_fse[st2] & 63u);
                break;
            }
            st1 = ((e1 >> 10) & 511u) + rb.read(nb1);
            rb.reload();

            if (nsyms >= 254) return 0;
            const uint32_t e2 = tmp_fse[st2];
            weights[nsyms++] = uint8_t(e2 & 63u);
            const uint32_t nb2 = (e2 >> 6) & 15u;
            if (rb.at_end_and_insufficient(nb2)) {
                weights[nsyms++] = uint8_t(tmp_fse[st1] & 63u);
                break;
            }
            st2 = ((e2 >> 10) & 511u) + rb.read(nb2);
            rb.reload();
        }
        consumed = 1u + csz;
    }
    uint32_t wsum = 0;
    for (uint32_t i = 0; i < nsyms; ++i)
        if (weights[i]) wsum += 1u << (weights[i] - 1u);
    if (!wsum) return 0;
    const uint32_t mb = (31u - __builtin_clz(wsum)) + 1u;
    if (mb > 11u) return 0;
    const uint32_t left = (1u << mb) - wsum;
    if (left == 0 || (left & (left - 1u)) != 0) return 0;
    weights[nsyms++] = uint8_t((31u - __builtin_clz(left)) + 1u);

    uint32_t rcnt[12] = {};
    for (uint32_t i = 0; i < nsyms; ++i) {
        if (weights[i] > mb) return 0;
        rcnt[weights[i]]++;
    }
    uint32_t rstart[12];
    uint32_t cur = 0;
    for (uint32_t w = 1; w <= mb; ++w) {
        rstart[w] = cur;
        cur += rcnt[w] << (w - 1u);
    }
    for (uint32_t s = 0; s < nsyms; ++s) {
        const uint32_t w = weights[s];
        if (!w) continue;
        const uint32_t len = 1u << (w - 1u);
        const uint32_t nb = mb + 1u - w;
        const uint16_t entry = uint16_t((s << 4) | nb);
        const uint32_t st = rstart[w];
        for (uint32_t k = 0; k < len; ++k) out.tbl[st + k] = entry;
        rstart[w] += len;
    }
    out.max_bits = mb;
    out.valid = true;
    return consumed;
}

inline bool decode_huff_stream_cpu(const uint8_t* src, size_t slen, uint8_t* dst, size_t dlen,
                                   const CpuHuffTable& ht) noexcept {
    CpuRevBits rb;
    if (!rb.init(src, slen)) return false;
    const uint32_t mb = ht.max_bits;
    const uint16_t* tbl = ht.tbl;
    size_t i = 0;
    for (; i + 4 <= dlen; i += 4) {
        rb.reload();
        const uint16_t e0 = tbl[rb.peek(mb)]; rb.consume(e0 & 15u);
        const uint16_t e1 = tbl[rb.peek(mb)]; rb.consume(e1 & 15u);
        const uint16_t e2 = tbl[rb.peek(mb)]; rb.consume(e2 & 15u);
        const uint16_t e3 = tbl[rb.peek(mb)]; rb.consume(e3 & 15u);
        dst[i] = uint8_t(e0 >> 4);
        dst[i + 1] = uint8_t(e1 >> 4);
        dst[i + 2] = uint8_t(e2 >> 4);
        dst[i + 3] = uint8_t(e3 >> 4);
    }
    for (; i < dlen; ++i) {
        rb.reload();
        const uint16_t e = tbl[rb.peek(mb)];
        dst[i] = uint8_t(e >> 4);
        rb.consume(e & 15u);
    }
    return true;
}

inline bool decode_huff_block_cpu(const uint8_t* hp, uint32_t hrem, uint8_t* dst, uint32_t lregen,
                                  bool four_streams, bool has_tree, CpuHuffTable& ht) noexcept {
    if (has_tree) {
        const uint32_t tsz = decode_huff_table_cpu(hp, hrem, ht);
        if (!tsz || tsz > hrem) return false;
        hp += tsz;
        hrem -= tsz;
    } else if (!ht.valid) {
        return false;
    }
    if (!four_streams) {
        return decode_huff_stream_cpu(hp, hrem, dst, lregen, ht);
    }
    if (hrem < 6) return false;
    const uint32_t s1 = uint32_t(hp[0]) | (uint32_t(hp[1]) << 8);
    const uint32_t s2 = uint32_t(hp[2]) | (uint32_t(hp[3]) << 8);
    const uint32_t s3 = uint32_t(hp[4]) | (uint32_t(hp[5]) << 8);
    if (6u + s1 + s2 + s3 > hrem) return false;
    const uint32_t s4 = hrem - 6u - s1 - s2 - s3;
    const uint32_t seg = (lregen + 3u) >> 2;
    if (3u * seg > lregen) return false;
    const uint32_t seg4 = lregen - 3u * seg;
    const uint8_t* sp = hp + 6u;

    // Interleaved 4-stream Huffman decoder: breaks the 4-cycle serial dependency chain on Apple M4
    // (4X ILP across all 4 independent streams simultaneously!).
    CpuRevBits r0, r1, r2, r3;
    if (!r0.init(sp, s1) || !r1.init(sp + s1, s2) ||
        !r2.init(sp + s1 + s2, s3) || !r3.init(sp + s1 + s2 + s3, s4))
        return false;
    uint8_t* d0 = dst;
    uint8_t* d1 = dst + seg;
    uint8_t* d2 = dst + 2u * seg;
    uint8_t* d3 = dst + 3u * seg;
    const uint32_t mb = ht.max_bits;
    const uint32_t sh = 64u - mb;
    const uint16_t* tbl = ht.tbl;
    uint32_t i = 0;
    const uint32_t fast_end = seg4 & ~3u;
    for (; i < fast_end; i += 4u) {
        r0.reload(); r1.reload(); r2.reload(); r3.reload();
        uint64_t b0 = r0.bitC, b1 = r1.bitC, b2 = r2.bitC, b3 = r3.bitC;
        uint32_t c0 = r0.bitsConsumed, c1 = r1.bitsConsumed, c2 = r2.bitsConsumed, c3 = r3.bitsConsumed;
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint16_t e0 = tbl[(b0 << c0) >> sh]; c0 += e0 & 15u; d0[i + k] = uint8_t(e0 >> 4);
            const uint16_t e1 = tbl[(b1 << c1) >> sh]; c1 += e1 & 15u; d1[i + k] = uint8_t(e1 >> 4);
            const uint16_t e2 = tbl[(b2 << c2) >> sh]; c2 += e2 & 15u; d2[i + k] = uint8_t(e2 >> 4);
            const uint16_t e3 = tbl[(b3 << c3) >> sh]; c3 += e3 & 15u; d3[i + k] = uint8_t(e3 >> 4);
        }
        r0.bitsConsumed = c0; r1.bitsConsumed = c1; r2.bitsConsumed = c2; r3.bitsConsumed = c3;
    }
    auto finish = [&](CpuRevBits& rb, uint8_t* d, uint32_t len) {
        for (uint32_t j = i; j < len; ++j) {
            rb.reload();
            const uint16_t e = tbl[rb.peek(mb)];
            d[j] = uint8_t(e >> 4);
            rb.consume(e & 15u);
        }
    };
    finish(r0, d0, seg);
    finish(r1, d1, seg);
    finish(r2, d2, seg);
    finish(r3, d3, seg4);
    return true;
}

// Fast Pass-1A scan of one frame's block headers (no FSE build, no Huffman decode) to count
// exact blocks, FSE entries, external literal bytes, and sequences.
struct FrameCounts {
    uint32_t blocks = 0;
    uint32_t active_blocks = 0;
    uint64_t fse_entries = 0;
    uint64_t ext_lit_bytes = 0;
    uint64_t total_seqs = 0;
    bool ok = false;
};

inline FrameCounts prescan_frame(const uint8_t* f, uint32_t flen) noexcept {
    FrameCounts c{};
    if (flen < 6 || load_u32(f) != 0xFD2FB528u) return c;
    const uint8_t fhd = f[4];
    if ((fhd >> 2) & 1u) return c; // content checksum -> CPU fallback
    const uint32_t fcs_flag = fhd >> 6;
    const bool single_seg = ((fhd >> 5) & 1u) != 0;
    const uint32_t did_flag = fhd & 3u;
    if (did_flag != 0) return c; // dictionary ID -> CPU fallback
    const uint32_t fcs_sz = fcs_flag == 0 ? (single_seg ? 1u : 0u) : (1u << fcs_flag);
    uint32_t pos = 5u + (single_seg ? 0u : 1u) + fcs_sz;
    while (pos + 3u <= flen) {
        const uint32_t bh = uint32_t(f[pos]) | (uint32_t(f[pos + 1]) << 8) | (uint32_t(f[pos + 2]) << 16);
        pos += 3u;
        const bool last = (bh & 1u) != 0;
        const uint32_t btype = (bh >> 1) & 3u;
        const uint32_t bsz = bh >> 3;
        if (btype == 0u) {
            if (pos + bsz > flen) return c;
            pos += bsz;
        } else if (btype == 1u) {
            if (pos + 1u > flen) return c;
            pos += 1u;
        } else if (btype == 2u) {
            if (pos + bsz > flen) return c;
            const uint8_t* bp = f + pos;
            const uint8_t* bend = bp + bsz;
            pos += bsz;
            if (bp >= bend) return c;
            const uint32_t lt = bp[0] & 3u;
            const uint32_t sf = (bp[0] >> 2) & 3u;
            uint32_t lhdr = 0, lregen = 0, lcomp = 0;
            if (lt == 0u || lt == 1u) {
                if (sf == 0u || sf == 2u) { lhdr = 1; lregen = bp[0] >> 3; }
                else if (sf == 1u) { if (bend - bp < 2) return c; lhdr = 2; lregen = (bp[0] >> 4) | (uint32_t(bp[1]) << 4); }
                else { if (bend - bp < 3) return c; lhdr = 3; lregen = (bp[0] >> 4) | (uint32_t(bp[1]) << 4) | (uint32_t(bp[2]) << 12); }
                lcomp = (lt == 1u) ? 1u : lregen;
                if (lt == 1u) c.ext_lit_bytes += (lregen + 7u) & ~7u;
            } else {
                if (sf == 0u || sf == 1u) {
                    if (bend - bp < 3) return c;
                    lhdr = 3;
                    const uint32_t v = (bp[0] >> 4) | (uint32_t(bp[1]) << 4) | (uint32_t(bp[2]) << 12);
                    lregen = v & 0x3ffu; lcomp = v >> 10;
                } else if (sf == 2u) {
                    if (bend - bp < 4) return c;
                    lhdr = 4;
                    const uint32_t v = (bp[0] >> 4) | (uint32_t(bp[1]) << 4) | (uint32_t(bp[2]) << 12) | (uint32_t(bp[3]) << 20);
                    lregen = v & 0x3fffu; lcomp = v >> 14;
                } else {
                    if (bend - bp < 5) return c;
                    lhdr = 5;
                    const uint64_t v = (bp[0] >> 4) | (uint64_t(bp[1]) << 4) | (uint64_t(bp[2]) << 12) | (uint64_t(bp[3]) << 20) | (uint64_t(bp[4]) << 28);
                    lregen = uint32_t(v & 0x3fffful); lcomp = uint32_t(v >> 18);
                }
                c.ext_lit_bytes += (lregen + 7u) & ~7u;
            }
            if (lhdr + lcomp >= bsz) return c;
            const uint8_t* sp = bp + lhdr + lcomp;
            uint32_t nseq = 0;
            if (sp[0] < 128) { nseq = sp[0]; }
            else if (sp[0] < 255) { if (bend - sp < 2) return c; nseq = ((sp[0] - 128u) << 8) + sp[1]; }
            else { if (bend - sp < 3) return c; nseq = uint32_t(sp[1]) + (uint32_t(sp[2]) << 8) + 0x7f00u; }
            if (nseq > 0) {
                c.active_blocks++;
                c.total_seqs += nseq;
                c.fse_entries += 1280u; // upper bound (512 + 256 + 512)
            }
        } else {
            return c;
        }
        c.blocks++;
        if (last) {
            c.ok = (pos == flen);
            return c;
        }
    }
    return c;
}

} // namespace detail_zstd
#endif // MA_ENABLE_METAL

// Execute a batch of Zstd frame decompression jobs across Metal GPU (40 cores) and CPU (16 cores)
// simultaneously, plus an optional `cpu_overlap` callback executed on CPU while GPU runs!
// All `dst_resources` are MTL::Buffer* backing the Metal 3 GPU addresses in `jobs[].dst_gpu`.
// `wide_mode = false` uses compact 32-bit sequence buffers (ideal for int64/int32 columns);
// `wide_mode = true` uses 64-bit sequence buffers (zero fallbacks on text columns like o_comment).
inline bool decompress_heterogeneous(
    ma_context* ctx,
    MappedParquet& pq,
    const std::vector<ZstdFrameJob>& jobs,
#ifdef MA_ENABLE_METAL
    const std::vector<MTL::Buffer*>& dst_resources,
#endif
    bool wide_mode = false,
    int gpu_pct = 62,
    std::function<void()> cpu_overlap = nullptr,
    size_t min_gpu_frames = 400,
    size_t min_gpu_bytes = (32u << 20),
    bool* had_gpu_fallback = nullptr) {

    const size_t n_all = jobs.size();
    if (n_all == 0) {
        if (cpu_overlap) cpu_overlap();
        return true;
    }

    auto run_cpu_range = [&](size_t begin, size_t end) -> bool {
        if (begin >= end) return true;
        std::atomic<size_t> next{begin};
        std::atomic<bool> ok{true};
        const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(end - begin),
                                                  detail::parallel::hardware_lanes());
        detail::parallel::run_lanes(lanes, [&](unsigned) {
            std::vector<uint8_t> rscratch, scratch;
            for (;;) {
                const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= end || !ok.load(std::memory_order_relaxed)) break;
                if (!decode_frame_cpu(pq, jobs[i], rscratch, scratch)) ok = false;
            }
        });
        return ok.load();
    };

    auto cpu_only_batch = [&] {
        const bool ok = run_cpu_range(0, n_all);
        if (cpu_overlap) cpu_overlap();
        return ok;
    };

#ifdef MA_ENABLE_METAL
    // Decide whether GPU dispatch is worthwhile (need Metal device, enough compressed bytes,
    // and uniform strip_bytes across GPU-eligible frames).
    size_t total_comp = 0;
    std::vector<size_t> gpu_candidates;
    std::vector<size_t> cpu_only;
    uint8_t gpu_strip = 255;
    gpu_candidates.reserve(n_all);
    for (size_t i = 0; i < n_all; ++i) {
        total_comp += jobs[i].src_len;
        const bool eligible = jobs[i].allow_gpu && jobs[i].dst_gpu != 0 &&
                              (jobs[i].strip_bytes == 0 || jobs[i].strip_bytes == 8) &&
                              jobs[i].divisor == 1;
        if (eligible && (gpu_strip == 255 || gpu_strip == jobs[i].strip_bytes)) {
            gpu_strip = jobs[i].strip_bytes;
            gpu_candidates.push_back(i);
        } else {
            cpu_only.push_back(i);
        }
    }

    const bool use_gpu = ctx && detail::storage_kind(ctx) == MA_BUFFER_METAL && !dst_resources.empty() &&
                         gpu_candidates.size() >= min_gpu_frames && total_comp >= min_gpu_bytes &&
                         gpu_pct > 0;
    if (use_gpu && gpu_candidates.size() <= UINT32_MAX) {
        using namespace ma::detail;
        using namespace detail_zstd;

        const size_t N = gpu_candidates.size();
        const size_t n_gpu = std::clamp<size_t>((N * static_cast<size_t>(gpu_pct)) / 100u, 1u, N);

        std::vector<size_t> gpu_idxs(gpu_candidates.begin(), gpu_candidates.begin() + n_gpu);
        std::vector<size_t> cpu_idxs(gpu_candidates.begin() + n_gpu, gpu_candidates.end());
        cpu_idxs.insert(cpu_idxs.end(), cpu_only.begin(), cpu_only.end());

        // 16B leading + 16B trailing zero padding so branchless `ma_load64_rev` & `ma_load64_ua`
        // never read out of bounds even on the very first/last bit of a frame.
        std::vector<uint64_t> packed_src_off(n_gpu + 1, 16ull);
        for (size_t fi = 0; fi < n_gpu; ++fi) {
            const uint64_t len_aligned = (uint64_t(jobs[gpu_idxs[fi]].src_len) + 15ull) & ~15ull;
            packed_src_off[fi + 1] = packed_src_off[fi] + len_aligned;
        }
        const uint64_t tot_packed_src = packed_src_off[n_gpu] + 16ull;

        auto packed_src_buf = gpu::scratch(ctx, tot_packed_src, Fill::unfilled);
        uint8_t* packed_src_ptr = mutable_data(packed_src_buf.get());
        std::memset(packed_src_ptr, 0, 16);
        std::memset(packed_src_ptr + packed_src_off[n_gpu], 0, 16);
        std::vector<FrameCounts> counts(n_gpu);
        {
            std::atomic<size_t> next{0};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(n_gpu), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                for (;;) {
                    const size_t fi = next.fetch_add(1, std::memory_order_relaxed);
                    if (fi >= n_gpu) break;
                    const auto& j = jobs[gpu_idxs[fi]];
                    const MappedParquet& src_pq = j.pq_override ? *j.pq_override : pq;
                    uint8_t* dst_p = packed_src_ptr + packed_src_off[fi];
                    if (src_pq.pread_exact(j.src_off, dst_p, j.src_len)) {
                        counts[fi] = prescan_frame(dst_p, j.src_len);
                    }
                }
            });
        }

        std::vector<uint32_t> blk_off(n_gpu + 1, 0);
        std::vector<uint32_t> act_off(n_gpu + 1, 0);
        std::vector<uint32_t> fse_off(n_gpu + 1, 0);
        std::vector<uint32_t> lit_off(n_gpu + 1, 0);
        std::vector<uint32_t> seq_frame_off(n_gpu + 1, 0);
        for (size_t fi = 0; fi < n_gpu; ++fi) {
            const auto& c = counts[fi];
            // The GPU descriptors index all five buffers with 32-bit offsets.
            // Fall back before dispatch if this batch (including padding) cannot fit.
            if (c.ok && (c.blocks > UINT32_MAX - blk_off[fi] ||
                         c.active_blocks > UINT32_MAX - act_off[fi] ||
                         c.fse_entries > UINT32_MAX - fse_off[fi] ||
                         c.ext_lit_bytes > UINT32_MAX - 16u - lit_off[fi] ||
                         c.total_seqs > UINT32_MAX - seq_frame_off[fi]))
                return cpu_only_batch();
            blk_off[fi + 1] = blk_off[fi] + (c.ok ? c.blocks : 0u);
            act_off[fi + 1] = act_off[fi] + (c.ok ? c.active_blocks : 0u);
            fse_off[fi + 1] = fse_off[fi] + (c.ok ? c.fse_entries : 0u);
            lit_off[fi + 1] = lit_off[fi] + (c.ok ? c.ext_lit_bytes : 0u);
            seq_frame_off[fi + 1] = seq_frame_off[fi] + (c.ok ? c.total_seqs : 0u);
        }

        const uint32_t tot_blocks = blk_off[n_gpu];
        const uint32_t tot_active = act_off[n_gpu];
        const uint32_t tot_fse = std::max(1u, fse_off[n_gpu]);
        const uint32_t tot_lit = lit_off[n_gpu] + 16u;
        const uint32_t tot_seqs = std::max(1u, seq_frame_off[n_gpu]);

        if (tot_blocks > 0) {
            gpu::require_gpu(ctx, tot_seqs);
            auto fse_buf  = gpu::scratch(ctx, uint64_t(tot_fse) * sizeof(uint32_t), Fill::unfilled);
            auto lit_buf  = gpu::scratch(ctx, uint64_t(tot_lit), Fill::unfilled);
            auto blk_buf  = gpu::scratch(ctx, uint64_t(tot_blocks) * sizeof(MAZstdBlockDesc), Fill::unfilled);
            auto fr_buf   = gpu::scratch(ctx, uint64_t(n_gpu) * sizeof(MAZstdFrameDesc), Fill::unfilled);
            auto soff_buf = gpu::scratch(ctx, uint64_t(tot_blocks) * sizeof(uint32_t), Fill::unfilled);
            auto b2f_buf  = gpu::scratch(ctx, uint64_t(tot_blocks) * sizeof(uint32_t), Fill::unfilled);
            auto act_buf  = gpu::scratch(ctx, uint64_t(std::max(1u, tot_active)) * sizeof(uint32_t), Fill::unfilled);
            auto seq_buf  = gpu::scratch(ctx, uint64_t(tot_seqs) * (wide_mode ? 8ull : 4ull), Fill::device_unfilled);
            auto fb_buf   = gpu::scratch(ctx, uint64_t(n_gpu), Fill::unfilled);
            auto hdr_buf  = gpu::scratch(ctx, uint64_t(n_gpu) * sizeof(uint64_t), Fill::unfilled);

            auto* fse_ptr  = reinterpret_cast<uint32_t*>(mutable_data(fse_buf.get()));
            auto* lit_ptr  = mutable_data(lit_buf.get());
            auto* blk_ptr  = reinterpret_cast<MAZstdBlockDesc*>(mutable_data(blk_buf.get()));
            auto* fr_ptr   = reinterpret_cast<MAZstdFrameDesc*>(mutable_data(fr_buf.get()));
            auto* soff_ptr = reinterpret_cast<uint32_t*>(mutable_data(soff_buf.get()));
            auto* b2f_ptr  = reinterpret_cast<uint32_t*>(mutable_data(b2f_buf.get()));
            auto* act_ptr  = reinterpret_cast<uint32_t*>(mutable_data(act_buf.get()));
            auto* fb_ptr   = mutable_data(fb_buf.get());
            std::memset(fb_ptr, 0, n_gpu);

            {
                const uint8_t* base = packed_src_ptr;
                std::atomic<size_t> next{0};
                const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(n_gpu), parallel::hardware_lanes());
                parallel::run_lanes(lanes, [&](unsigned) {
                    CpuHuffTable ht{};
                    for (;;) {
                        const size_t fi = next.fetch_add(1, std::memory_order_relaxed);
                        if (fi >= n_gpu) break;
                        const auto& j = jobs[gpu_idxs[fi]];
                        if (!counts[fi].ok) {
                            fb_ptr[fi] = 1;
                            fr_ptr[fi] = MAZstdFrameDesc{j.dst_gpu, blk_off[fi], 0u};
                            continue;
                        }
                        const uint8_t* f = base + packed_src_off[fi];
                        const uint32_t flen = j.src_len;
                        const uint8_t fhd = f[4];
                        const uint32_t fcs_flag = fhd >> 6;
                        const bool single_seg = ((fhd >> 5) & 1u) != 0;
                        const uint32_t fcs_sz = fcs_flag == 0 ? (single_seg ? 1u : 0u) : (1u << fcs_flag);
                        uint32_t pos = 5u + (single_seg ? 0u : 1u) + fcs_sz;

                        uint32_t bcur = blk_off[fi];
                        uint32_t acur = act_off[fi];
                        uint32_t fcur = fse_off[fi];
                        uint32_t lcur = lit_off[fi];
                        uint32_t scur = seq_frame_off[fi];
                        uint32_t plo = 0, poo = 0, pmo = 0;
                        uint8_t pll = 0, pol = 0, pml = 0;
                        ht.valid = false;
                        bool frame_ok = true;

                        while (pos + 3u <= flen) {
                            const uint32_t bh = uint32_t(f[pos]) | (uint32_t(f[pos + 1]) << 8) | (uint32_t(f[pos + 2]) << 16);
                            pos += 3u;
                            const bool last = (bh & 1u) != 0;
                            const uint32_t btype = (bh >> 1) & 3u;
                            const uint32_t bsz = bh >> 3;
                            MAZstdBlockDesc bd{};
                            if (btype == 0u) {
                                bd.lit_off = uint64_t((f + pos) - base);
                                bd.lit_len = bsz;
                                bd.meta = 0u << 24;
                                pos += bsz;
                            } else if (btype == 1u) {
                                bd.lit_off = uint64_t((f + pos) - base);
                                bd.lit_len = bsz;
                                bd.meta = 1u << 24;
                                pos += 1u;
                            } else {
                                const uint8_t* bp = f + pos;
                                const uint8_t* bend = bp + bsz;
                                pos += bsz;
                                const uint32_t lt = bp[0] & 3u;
                                const uint32_t sf = (bp[0] >> 2) & 3u;
                                uint32_t lhdr = 0, lregen = 0, lcomp = 0;
                                bool four_streams = false;
                                if (lt == 0u || lt == 1u) {
                                    if (sf == 0u || sf == 2u) { lhdr = 1; lregen = bp[0] >> 3; }
                                    else if (sf == 1u) { lhdr = 2; lregen = (bp[0] >> 4) | (uint32_t(bp[1]) << 4); }
                                    else { lhdr = 3; lregen = (bp[0] >> 4) | (uint32_t(bp[1]) << 4) | (uint32_t(bp[2]) << 12); }
                                    lcomp = (lt == 1u) ? 1u : lregen;
                                } else {
                                    four_streams = (sf != 0u);
                                    if (sf == 0u || sf == 1u) {
                                        lhdr = 3;
                                        const uint32_t v = (bp[0] >> 4) | (uint32_t(bp[1]) << 4) | (uint32_t(bp[2]) << 12);
                                        lregen = v & 0x3ffu; lcomp = v >> 10;
                                    } else if (sf == 2u) {
                                        lhdr = 4;
                                        const uint32_t v = (bp[0] >> 4) | (uint32_t(bp[1]) << 4) | (uint32_t(bp[2]) << 12) | (uint32_t(bp[3]) << 20);
                                        lregen = v & 0x3fffu; lcomp = v >> 14;
                                    } else {
                                        lhdr = 5;
                                        const uint64_t v = (bp[0] >> 4) | (uint64_t(bp[1]) << 4) | (uint64_t(bp[2]) << 12) | (uint64_t(bp[3]) << 20) | (uint64_t(bp[4]) << 28);
                                        lregen = uint32_t(v & 0x3fffful); lcomp = uint32_t(v >> 18);
                                    }
                                }
                                uint32_t eff_btype = 2u;
                                if (lt == 0u) {
                                    bd.lit_off = uint64_t((bp + lhdr) - base);
                                } else if (lt == 1u) {
                                    std::memset(lit_ptr + lcur, bp[lhdr], lregen);
                                    bd.lit_off = lcur;
                                    lcur += (lregen + 7u) & ~7u;
                                    eff_btype = 3u;
                                } else {
                                    if (!decode_huff_block_cpu(bp + lhdr, lcomp, lit_ptr + lcur, lregen,
                                                               four_streams, lt == 2u, ht)) {
                                        frame_ok = false;
                                        break;
                                    }
                                    bd.lit_off = lcur;
                                    lcur += (lregen + 7u) & ~7u;
                                    eff_btype = 3u;
                                }
                                bd.lit_len = lregen;

                                const uint8_t* sp = bp + lhdr + lcomp;
                                if (sp[0] < 128) { bd.nseq = *sp++; }
                                else if (sp[0] < 255) { bd.nseq = ((sp[0] - 128u) << 8) + sp[1]; sp += 2; }
                                else { bd.nseq = uint32_t(sp[1]) + (uint32_t(sp[2]) << 8) + 0x7f00u; sp += 3; }

                                if (bd.nseq > 0) {
                                    if (sp >= bend) { frame_ok = false; break; }
                                    const uint8_t mode = *sp++;
                                    const uint32_t llm = (mode >> 6) & 3u;
                                    const uint32_t ofm = (mode >> 4) & 3u;
                                    const uint32_t mlm = (mode >> 2) & 3u;

                                    uint32_t lo = fcur, olen = 0;
                                    if (llm == 0u) { pll = 6; build_fse_packed(LL_DEF, 36, 6, fse_ptr + lo, 0); fcur += 64; }
                                    else if (llm == 1u) { if (sp >= bend || *sp >= 36) { frame_ok = false; break; } uint8_t s = *sp++; pll = 0; fse_ptr[fcur++] = s | (uint32_t(LL_BITS[s]) << 19); }
                                    else if (llm == 2u) { uint32_t c = read_fse_packed(sp, uint32_t(bend - sp), 35, 9, pll, fse_ptr + lo, olen, 0); if (!c) { frame_ok = false; break; } sp += c; fcur += olen; }
                                    else { lo = plo; }
                                    plo = lo;

                                    uint32_t oo = fcur;
                                    if (ofm == 0u) { pol = 5; build_fse_packed(OF_DEF, 29, 5, fse_ptr + oo, 1); fcur += 32; }
                                    else if (ofm == 1u) { if (sp >= bend || *sp >= 32) { frame_ok = false; break; } uint8_t s = *sp++; pol = 0; fse_ptr[fcur++] = s | (uint32_t(s) << 19); }
                                    else if (ofm == 2u) { uint32_t c = read_fse_packed(sp, uint32_t(bend - sp), 31, 8, pol, fse_ptr + oo, olen, 1); if (!c) { frame_ok = false; break; } sp += c; fcur += olen; }
                                    else { oo = poo; }
                                    poo = oo;

                                    uint32_t mo = fcur;
                                    if (mlm == 0u) { pml = 6; build_fse_packed(ML_DEF, 53, 6, fse_ptr + mo, 2); fcur += 64; }
                                    else if (mlm == 1u) { if (sp >= bend || *sp >= 53) { frame_ok = false; break; } uint8_t s = *sp++; pml = 0; fse_ptr[fcur++] = s | (uint32_t(ML_BITS[s]) << 19); }
                                    else if (mlm == 2u) { uint32_t c = read_fse_packed(sp, uint32_t(bend - sp), 52, 9, pml, fse_ptr + mo, olen, 2); if (!c) { frame_ok = false; break; } sp += c; fcur += olen; }
                                    else { mo = pmo; }
                                    pmo = mo;

                                    if (sp >= bend || oo < lo || mo < lo || (oo - lo) > 65535u || (mo - lo) > 65535u) {
                                        frame_ok = false; break;
                                    }
                                    bd.fse_off = lo;
                                    bd.of_ml_rel = (oo - lo) | ((mo - lo) << 16);
                                    bd.seq_off = uint64_t(sp - base);
                                    bd.seq_len = uint32_t(bend - sp);
                                    act_ptr[acur++] = bcur;
                                }
                                bd.meta = uint32_t(pll) | (uint32_t(pol) << 8) | (uint32_t(pml) << 16) | (eff_btype << 24);
                            }
                            blk_ptr[bcur] = bd;
                            soff_ptr[bcur] = scur;
                            b2f_ptr[bcur] = static_cast<uint32_t>(fi);
                            scur += bd.nseq;
                            bcur++;
                            if (last) break;
                        }
                        if (!frame_ok) {
                            fb_ptr[fi] = 1;
                            blk_ptr[blk_off[fi]] = MAZstdBlockDesc{};
                            while (acur < act_off[fi + 1]) act_ptr[acur++] = blk_off[fi];
                        }
                        fr_ptr[fi] = MAZstdFrameDesc{j.dst_gpu, blk_off[fi], bcur - blk_off[fi]};
                    }
                });
            }

            const gpu::Binding file_bind = gpu::bind_new(packed_src_buf, ctx);
            // Saturate all 40 GPU cores in 1 exact wave for medium block counts (321..1280, e.g.
            // partsupp 489 blocks -> 38 TGs x 13 blocks/TG, 23% more active cores & L1 cache!).
            uint32_t s1_bptg = 32u, s1_lps = 4u;
            if (tot_active <= 320u) {
                s1_bptg = 8u; s1_lps = 1u;
            } else if (tot_active <= 1280u) {
                s1_bptg = (tot_active + 39u) / 40u;
                s1_lps = (s1_bptg + MA_GPU_SIMD_GROUPS - 1u) / MA_GPU_SIMD_GROUPS;
            } else if (tot_active <= 1600u) {
                s1_bptg = 40u; s1_lps = 5u;
            }
            const MAZstdS1Params s1p{tot_active, (s1_bptg << 16) | s1_lps};
            const uint32_t s2_fptg = std::clamp<uint32_t>(
                static_cast<uint32_t>((n_gpu + 39u) / 40u), 1u, MA_GPU_SIMD_GROUPS);
            const MAZstdS2Params s2p{static_cast<uint32_t>(n_gpu),
                                     static_cast<uint32_t>(gpu_strip) | (s2_fptg << 8)};
            {
                gpu::Batch batch(ctx);
                batch.use(dst_resources, MTL::ResourceUsageRead | MTL::ResourceUsageWrite);
                if (tot_active > 0) {
                    const bool use_sram = !wide_mode && tot_active <= 240u;
                    const char* s1_name = wide_mode ? "ma_zstd_s1_wide"
                                                    : (use_sram ? "ma_zstd_s1_packed_sram" : "ma_zstd_s1_packed");
                    const uint64_t s1_groups = use_sram ? gpu::groups(tot_active, 3u)
                                                        : gpu::groups(tot_active, s1_bptg);
                    batch.dispatch(s1_name, s1p,
                                   {file_bind, gpu::bind_new(fse_buf, ctx), gpu::bind_new(blk_buf, ctx),
                                    gpu::bind_new(soff_buf, ctx), gpu::bind_new(seq_buf, ctx),
                                    gpu::bind_new(fb_buf, ctx), gpu::bind_new(b2f_buf, ctx),
                                    gpu::bind_new(act_buf, ctx)},
                                   s1_groups);
                }
                batch.dispatch(wide_mode ? "ma_zstd_s2_wide" : "ma_zstd_s2_packed", s2p,
                               {file_bind, gpu::bind_new(lit_buf, ctx), gpu::bind_new(blk_buf, ctx),
                                gpu::bind_new(soff_buf, ctx), gpu::bind_new(seq_buf, ctx),
                                gpu::bind_new(fr_buf, ctx), gpu::bind_new(fb_buf, ctx),
                                gpu::bind_new(hdr_buf, ctx)},
                               gpu::groups(n_gpu, s2_fptg));
                batch.commit_async({fb_buf.get(), hdr_buf.get()});
            }

            struct SyncGuard {
                ma_context* c;
                ma_buffer* fb;
                ma_buffer* hdr;
                bool synced = false;
                ~SyncGuard() {
                    if (!synced) {
                        try { (void)read(fb, c); (void)read(hdr, c); } catch (...) {}
                    }
                }
            } guard{ctx, fb_buf.get(), hdr_buf.get(), false};

            std::atomic<bool> cpu_ok{true};
            if (!cpu_idxs.empty()) {
                std::atomic<size_t> next{0};
                const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(cpu_idxs.size()),
                                                          parallel::hardware_lanes());
                parallel::run_lanes(lanes, [&](unsigned) {
                    std::vector<uint8_t> rscratch, scratch;
                    for (;;) {
                        const size_t k = next.fetch_add(1, std::memory_order_relaxed);
                        if (k >= cpu_idxs.size() || !cpu_ok.load(std::memory_order_relaxed)) break;
                        if (!decode_frame_cpu(pq, jobs[cpu_idxs[k]], rscratch, scratch)) cpu_ok = false;
                    }
                });
            }
            if (cpu_overlap) cpu_overlap();

            const auto fb_view = read(fb_buf.get(), ctx);
            const auto hdr_view = read(hdr_buf.get(), ctx);
            guard.synced = true;
            if (!cpu_ok.load()) return false;

            const auto* fb_res = fb_view.data;
            const auto* hdr_res = reinterpret_cast<const uint64_t*>(hdr_view.data);
            std::vector<size_t> fallback_jobs;
            for (size_t fi = 0; fi < n_gpu; ++fi) {
                const size_t ji = gpu_idxs[fi];
                if (fb_res[fi] || (gpu_strip == 8u && !verify_stripped_hdr8(hdr_res[fi], jobs[ji].rows))) {
                    fallback_jobs.push_back(ji);
                }
            }
            if (!fallback_jobs.empty()) {
                if (had_gpu_fallback) *had_gpu_fallback = true;
                std::atomic<size_t> next{0};
                std::atomic<bool> ok{true};
                const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(fallback_jobs.size()),
                                                          parallel::hardware_lanes());
                parallel::run_lanes(lanes, [&](unsigned) {
                    std::vector<uint8_t> rscratch, scratch;
                    for (;;) {
                        const size_t k = next.fetch_add(1, std::memory_order_relaxed);
                        if (k >= fallback_jobs.size() || !ok.load(std::memory_order_relaxed)) break;
                        if (!decode_frame_cpu(pq, jobs[fallback_jobs[k]], rscratch, scratch)) ok = false;
                    }
                });
                if (!ok.load()) return false;
            }
            record_gpu(ctx, 1, 0, 0, 0);
            return true;
        }
    }
#endif

    return cpu_only_batch();
}

} // namespace ma::parquet_scan::het
