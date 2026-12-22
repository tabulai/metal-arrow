#pragma once
// Shared Parquet-to-Metal helpers for fused TPC-H query pipelines.
// All routes read Parquet files fresh on each invocation (zero cross-call caching),
// validate schema/domain/overflow preconditions, and throw Error(MA_ENOTSUP, ...)
// so callers cleanly fall back to the general relational plan when unsupported.

#include "zstd_het.hpp"
#include "../kernels/tpch_fused.h"
#include "../runtime/gpu_support.hpp"

#include <arrow/builder.h>
#include <arrow/c/bridge.h>
#include <arrow/record_batch.h>
#include <arrow/type.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

namespace ma::parquet_scan::tpch {

using namespace ma::detail;
using namespace ma::parquet_scan::fast;

// Open `<root>/<name>.parquet` via direct pread MappedParquet.
inline MappedParquet open_table(const char* root, const char* name) {
    if (!root || !name) throw Error(MA_EINVAL, "null path");
    std::string path(root);
    if (!path.empty() && path.back() != '/') path.push_back('/');
    path += name;
    path += ".parquet";
    MappedParquet mp;
    if (!mp.open_file(path.c_str()))
        throw Error(MA_ENOTSUP, std::string("failed to open parquet fast path: ") + path);
    return mp;
}

inline int require_col(const MappedParquet& mp, std::string_view name, int32_t phys_type) {
    const int idx = mp.find_column(name);
    if (idx < 0) throw Error(MA_ENOTSUP, "missing expected parquet column");
    const auto& cm = mp.column(idx);
    if (cm.physical_type != phys_type || cm.repetition_type == 2)
        throw Error(MA_ENOTSUP, "unexpected parquet column physical type or nesting");
    return idx;
}

inline int require_int_col(const MappedParquet& mp, std::string_view name) {
    const int idx = mp.find_column(name);
    if (idx < 0) throw Error(MA_ENOTSUP, "missing expected parquet column");
    const auto& cm = mp.column(idx);
    if ((cm.physical_type != PT_INT32 && cm.physical_type != PT_INT64) || cm.repetition_type == 2)
        throw Error(MA_ENOTSUP, "unexpected parquet integer physical type");
    return idx;
}

inline int require_decimal_i64(const MappedParquet& mp, std::string_view name, int32_t scale) {
    const int idx = require_col(mp, name, PT_INT64);
    const auto& cm = mp.column(idx);
    if (!cm.is_decimal || cm.scale != scale)
        throw Error(MA_ENOTSUP, "unexpected parquet decimal scale");
    return idx;
}

inline int require_date_i32(const MappedParquet& mp, std::string_view name) {
    const int idx = require_col(mp, name, PT_INT32);
    const auto& cm = mp.column(idx);
    if (!cm.is_date) throw Error(MA_ENOTSUP, "expected date32 parquet column");
    return idx;
}

// Decompress single-page PLAIN chunk for one RG, returning pointer to payload after def-level header.
inline bool open_plain_chunk(const MappedParquet& mp, int rg, int col,
                             std::vector<uint8_t>& rscratch, std::vector<uint8_t>& pscratch,
                             const uint8_t*& payload_ptr, size_t& payload_bytes) {
    const auto& cm = mp.row_group(rg).columns[col];
    const auto& col_meta = mp.column(col);
    const int64_t rows = mp.row_group(rg).num_rows;
    if (cm.has_dict_offset || (cm.codec != CODEC_ZSTD && cm.codec != CODEC_UNCOMPRESSED) ||
        cm.total_compressed_size <= 0)
        return false;
    const size_t off = static_cast<size_t>(cm.data_page_offset);
    const size_t csz = static_cast<size_t>(cm.total_compressed_size);
    const uint8_t* chunk = mp.slice_ptr(off, csz);
    if (!chunk) {
        if (rscratch.size() < csz) rscratch.resize(csz);
        if (!mp.pread_exact(off, rscratch.data(), csz)) return false;
        chunk = rscratch.data();
    }
    PageHeader ph{};
    if (!parse_page_header(chunk, csz, ph) || ph.type != PAGE_DATA_V1 ||
        ph.num_values != rows || ph.encoding != ENC_PLAIN ||
        ph.hdr_len + static_cast<size_t>(ph.compressed_size) != csz)
        return false;
    const uint8_t* page = decompress_page(chunk + ph.hdr_len, ph.compressed_size,
                                          ph.uncompressed_size, cm.codec, pscratch);
    if (!page) return false;
    size_t skip = 0;
    if (col_meta.repetition_type == 1) {
        if (ph.def_level_encoding != ENC_RLE) return false;
        skip = check_v1_all_defined(page, static_cast<size_t>(ph.uncompressed_size), rows);
        if (!skip) return false;
    }
    payload_ptr = page + skip;
    payload_bytes = static_cast<size_t>(ph.uncompressed_size) - skip;
    return true;
}

inline bool read_minmax_i64(const MappedParquet& mp, int col, int64_t& min_out, int64_t& max_out) noexcept {
    bool any = false;
    int64_t mn = INT64_MAX, mx = INT64_MIN;
    for (int rg = 0; rg < mp.num_row_groups(); ++rg) {
        if (!mp.row_group(rg).num_rows) continue;
        const auto& cm = mp.row_group(rg).columns[col];
        if (!cm.has_i64_minmax) return false;
        mn = std::min(mn, cm.min_i64);
        mx = std::max(mx, cm.max_i64);
        any = true;
    }
    if (!any) { min_out = 0; max_out = 0; return true; }
    min_out = mn;
    max_out = mx;
    return true;
}

// TPC-H order keys are sparse (SF100 reaches 600,000,000). Keep the
// kernels' actual uint32 key limit and avoid allocating a prefix of unused
// slots for files whose keys start high. Gaps within the range stay distinct.
inline MAOrderKeyRange order_key_range(const MappedParquet& orders, int col) {
    int64_t first = 0, last = 0;
    if (!read_minmax_i64(orders, col, first, last) || first <= 0 || last < first || last > UINT32_MAX)
        throw Error(MA_ENOTSUP, "orders require positive uint32 keys with Parquet min/max statistics");
    return {static_cast<uint32_t>(first), static_cast<uint32_t>(last)};
}

inline uint64_t order_key_span(MAOrderKeyRange keys) noexcept {
    return uint64_t(keys.last) - keys.first + 1;
}

inline bool try_const_i32_col(const MappedParquet& mp, int col, int32_t& out_val) noexcept {
    if (mp.column(col).physical_type != PT_INT32) return false;
    bool first = true;
    int32_t val = 0;
    for (int rg = 0; rg < mp.num_row_groups(); ++rg) {
        if (!mp.row_group(rg).num_rows) continue;
        const auto& cm = mp.row_group(rg).columns[col];
        if (!cm.has_i32_minmax || !cm.has_zero_nulls || cm.min_i32 != cm.max_i32) return false;
        if (first) { val = cm.min_i32; first = false; }
        else if (cm.min_i32 != val) return false;
    }
    if (first) return false;
    out_val = val;
    return true;
}

inline void parallel_zero(void* ptr, size_t bytes) {
    if (bytes < (2u << 20)) {
        std::memset(ptr, 0, bytes);
        return;
    }
    auto* base = static_cast<uint8_t*>(ptr);
    const unsigned lanes = parallel::hardware_lanes();
    parallel::run_lanes(lanes, [&](unsigned lane) {
        const size_t beg = (bytes * lane) / lanes;
        const size_t end = (bytes * (lane + 1)) / lanes;
        if (beg < end) std::memset(base + beg, 0, end - beg);
    });
}

// Read one RG of an INT64 column (PLAIN or DICTIONARY) into `dst[0..rows)`.
// Optional exact division by `divisor` (e.g. 100 for whole decimals like l_quantity).
inline bool read_rg_i64(const MappedParquet& mp, int rg, int col, int64_t* dst,
                        std::vector<uint8_t>& rscratch, std::vector<uint8_t>& dscratch,
                        std::vector<uint8_t>& pscratch, int64_t divisor = 1) {
    const auto& cm = mp.row_group(rg).columns[col];
    const int64_t rows = mp.row_group(rg).num_rows;
    if (!rows) return true;
    if (cm.has_dict_offset) {
        DictChunkView dv{};
        if (!open_dict_chunk(mp, rg, col, rscratch, dscratch, pscratch, dv)) return false;
        if (dv.dict_count <= 0 || dv.dict_count > 65536 ||
            dv.dict_size != static_cast<size_t>(dv.dict_count) * 8u)
            return false;
        const size_t pad_sz = std::max<size_t>(1u, size_t(1u) << dv.bit_width);
        if (pad_sz <= 4096) {
            std::array<int64_t, 4096> lut{};
            std::memcpy(lut.data(), dv.dict_data, dv.dict_size);
            if (divisor != 1 && !het::divide_exact_i64(lut.data(), dv.dict_count, divisor)) return false;
            return dispatch_unpack_dict(dv.bit_width, dv.idx_data, dv.idx_end, dst, rows,
                                        lut.data(), static_cast<uint32_t>(dv.dict_count));
        }
        std::vector<int64_t> lut(pad_sz, 0);
        std::memcpy(lut.data(), dv.dict_data, dv.dict_size);
        if (divisor != 1 && !het::divide_exact_i64(lut.data(), dv.dict_count, divisor)) return false;
        return dispatch_unpack_dict(dv.bit_width, dv.idx_data, dv.idx_end, dst, rows,
                                    lut.data(), static_cast<uint32_t>(dv.dict_count));
    }
    const uint8_t* ptr = nullptr;
    size_t bytes = 0;
    if (!open_plain_chunk(mp, rg, col, rscratch, pscratch, ptr, bytes)) return false;
    if (bytes != static_cast<size_t>(rows) * 8u) return false;
    std::memcpy(dst, ptr, bytes);
    return divisor == 1 || het::divide_exact_i64(dst, rows, divisor);
}

// Zero-copy view of one RG of an INT64 column: returns pointer directly into `pscratch` (or RAW slice)
// for PLAIN chunks (eliminating 480 MB memcpy!), falling back to `fallback_vec` for DICTIONARY chunks.
inline bool open_rg_i64_view(const MappedParquet& mp, int rg, int col,
                             const int64_t*& out_ptr, std::vector<int64_t>& fallback_vec,
                             std::vector<uint8_t>& rscratch, std::vector<uint8_t>& dscratch,
                             std::vector<uint8_t>& pscratch) {
    const auto& cm = mp.row_group(rg).columns[col];
    const int64_t rows = mp.row_group(rg).num_rows;
    if (!rows) { out_ptr = nullptr; return true; }
    if (!cm.has_dict_offset) {
        const uint8_t* ptr = nullptr;
        size_t bytes = 0;
        if (!open_plain_chunk(mp, rg, col, rscratch, pscratch, ptr, bytes)) return false;
        if (bytes != static_cast<size_t>(rows) * 8u) return false;
        if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
            out_ptr = reinterpret_cast<const int64_t*>(ptr);
            return true;
        }
        if (fallback_vec.size() < static_cast<size_t>(rows)) fallback_vec.resize(static_cast<size_t>(rows));
        std::memcpy(fallback_vec.data(), ptr, bytes);
        out_ptr = fallback_vec.data();
        return true;
    }
    if (fallback_vec.size() < static_cast<size_t>(rows)) fallback_vec.resize(static_cast<size_t>(rows));
    if (!read_rg_i64(mp, rg, col, fallback_vec.data(), rscratch, dscratch, pscratch, 1)) return false;
    out_ptr = fallback_vec.data();
    return true;
}

// Read one RG of an INT32/DATE32 column (PLAIN or DICTIONARY) into `dst[0..rows)`.
inline bool read_rg_i32(const MappedParquet& mp, int rg, int col, int32_t* dst,
                        std::vector<uint8_t>& rscratch, std::vector<uint8_t>& dscratch,
                        std::vector<uint8_t>& pscratch) {
    const auto& cm = mp.row_group(rg).columns[col];
    const int64_t rows = mp.row_group(rg).num_rows;
    if (!rows) return true;
    if (cm.has_dict_offset) {
        DictChunkView dv{};
        if (!open_dict_chunk(mp, rg, col, rscratch, dscratch, pscratch, dv)) return false;
        if (dv.dict_count <= 0 || dv.dict_count > 65536 ||
            dv.dict_size != static_cast<size_t>(dv.dict_count) * 4u)
            return false;
        const size_t pad_sz = std::max<size_t>(1u, size_t(1u) << dv.bit_width);
        if (pad_sz <= 4096) {
            std::array<int32_t, 4096> lut{};
            std::memcpy(lut.data(), dv.dict_data, dv.dict_size);
            return dispatch_unpack_dict(dv.bit_width, dv.idx_data, dv.idx_end, dst, rows,
                                        lut.data(), static_cast<uint32_t>(dv.dict_count));
        }
        std::vector<int32_t> lut(pad_sz, 0);
        std::memcpy(lut.data(), dv.dict_data, dv.dict_size);
        return dispatch_unpack_dict(dv.bit_width, dv.idx_data, dv.idx_end, dst, rows,
                                    lut.data(), static_cast<uint32_t>(dv.dict_count));
    }
    const uint8_t* ptr = nullptr;
    size_t bytes = 0;
    if (!open_plain_chunk(mp, rg, col, rscratch, pscratch, ptr, bytes)) return false;
    if (bytes != static_cast<size_t>(rows) * 4u) return false;
    std::memcpy(dst, ptr, bytes);
    return true;
}

// Read one RG of an INT32 or INT64 column into `int64_t* dst`.
inline bool read_rg_int(const MappedParquet& mp, int rg, int col, int64_t* dst,
                        std::vector<uint8_t>& rscratch, std::vector<uint8_t>& dscratch,
                        std::vector<uint8_t>& pscratch) {
    if (mp.column(col).physical_type == PT_INT64)
        return read_rg_i64(mp, rg, col, dst, rscratch, dscratch, pscratch, 1);
    const int64_t rows = mp.row_group(rg).num_rows;
    if (!rows) return true;
    std::vector<int32_t> tmp(static_cast<size_t>(rows));
    if (!read_rg_i32(mp, rg, col, tmp.data(), rscratch, dscratch, pscratch)) return false;
    for (int64_t i = 0; i < rows; ++i) dst[i] = static_cast<int64_t>(tmp[i]);
    return true;
}

inline bool read_col_int_parallel(const MappedParquet& mp, int col, int64_t* dst) {
    const int nrg = mp.num_row_groups();
    if (!nrg) return true;
    std::atomic<int> next{0};
    std::atomic<bool> ok{true};
    const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(nrg), parallel::hardware_lanes());
    parallel::run_lanes(lanes, [&](unsigned) {
        std::vector<uint8_t> rscratch, dscratch, pscratch;
        for (;;) {
            const int rg = next.fetch_add(1, std::memory_order_relaxed);
            if (rg >= nrg || !ok.load(std::memory_order_relaxed)) break;
            if (!read_rg_int(mp, rg, col, dst + mp.rg_offset(rg), rscratch, dscratch, pscratch))
                ok = false;
        }
    });
    return ok.load();
}

// Map one RG of an INT32/DATE32 column directly into compact `OutT` via `fn(int32_t) -> OutT`
// (evaluates `fn` only on dictionary entries when dictionary-encoded!).
template<class OutT, class Fn>
inline bool read_rg_mapped_i32(const MappedParquet& mp, int rg, int col, OutT* dst,
                               std::vector<uint8_t>& rscratch, std::vector<uint8_t>& dscratch,
                               std::vector<uint8_t>& pscratch, Fn&& fn) {
    const auto& cm = mp.row_group(rg).columns[col];
    const int64_t rows = mp.row_group(rg).num_rows;
    if (!rows) return true;
    if (cm.has_dict_offset) {
        DictChunkView dv{};
        if (!open_dict_chunk(mp, rg, col, rscratch, dscratch, pscratch, dv)) return false;
        if (dv.dict_count <= 0 || dv.dict_count > 65536 ||
            dv.dict_size != static_cast<size_t>(dv.dict_count) * 4u)
            return false;
        const size_t pad = std::max<size_t>(1u, size_t(1u) << dv.bit_width);
        const auto* dict = reinterpret_cast<const int32_t*>(dv.dict_data);
        if (pad <= 4096) {
            std::array<OutT, 4096> lut;
            for (int32_t k = 0; k < dv.dict_count; ++k) lut[k] = fn(dict[k]);
            for (size_t k = static_cast<size_t>(dv.dict_count); k < pad; ++k) lut[k] = OutT{};
            return dispatch_unpack_dict(dv.bit_width, dv.idx_data, dv.idx_end, dst, rows,
                                        lut.data(), static_cast<uint32_t>(dv.dict_count));
        }
        std::vector<OutT> lut(pad, OutT{});
        for (int32_t k = 0; k < dv.dict_count; ++k) lut[k] = fn(dict[k]);
        return dispatch_unpack_dict(dv.bit_width, dv.idx_data, dv.idx_end, dst, rows,
                                    lut.data(), static_cast<uint32_t>(dv.dict_count));
    }
    const uint8_t* ptr = nullptr;
    size_t bytes = 0;
    if (!open_plain_chunk(mp, rg, col, rscratch, pscratch, ptr, bytes)) return false;
    if (bytes != static_cast<size_t>(rows) * 4u) return false;
    const auto* vals = reinterpret_cast<const int32_t*>(ptr);
    for (int64_t i = 0; i < rows; ++i) dst[i] = fn(vals[i]);
    return true;
}

// Map one RG of an INT64 column directly into compact `OutT` via `fn(int64_t, bool& ok) -> OutT`.
template<class OutT, class Fn>
inline bool read_rg_mapped_i64(const MappedParquet& mp, int rg, int col, OutT* dst,
                               std::vector<uint8_t>& rscratch, std::vector<uint8_t>& dscratch,
                               std::vector<uint8_t>& pscratch, Fn&& fn) {
    const auto& cm = mp.row_group(rg).columns[col];
    const int64_t rows = mp.row_group(rg).num_rows;
    if (!rows) return true;
    bool ok = true;
    if (cm.has_dict_offset) {
        DictChunkView dv{};
        if (!open_dict_chunk(mp, rg, col, rscratch, dscratch, pscratch, dv)) return false;
        if (dv.dict_count <= 0 || dv.dict_count > 65536 ||
            dv.dict_size != static_cast<size_t>(dv.dict_count) * 8u)
            return false;
        const size_t pad = std::max<size_t>(1u, size_t(1u) << dv.bit_width);
        const auto* dict = reinterpret_cast<const int64_t*>(dv.dict_data);
        if (pad <= 4096) {
            std::array<OutT, 4096> lut;
            for (int32_t k = 0; k < dv.dict_count; ++k) {
                lut[k] = fn(dict[k], ok);
                if (!ok) return false;
            }
            for (size_t k = static_cast<size_t>(dv.dict_count); k < pad; ++k) lut[k] = OutT{};
            return dispatch_unpack_dict(dv.bit_width, dv.idx_data, dv.idx_end, dst, rows,
                                        lut.data(), static_cast<uint32_t>(dv.dict_count));
        }
        std::vector<OutT> lut(pad, OutT{});
        for (int32_t k = 0; k < dv.dict_count; ++k) {
            lut[k] = fn(dict[k], ok);
            if (!ok) return false;
        }
        return dispatch_unpack_dict(dv.bit_width, dv.idx_data, dv.idx_end, dst, rows,
                                    lut.data(), static_cast<uint32_t>(dv.dict_count));
    }
    const uint8_t* ptr = nullptr;
    size_t bytes = 0;
    if (!open_plain_chunk(mp, rg, col, rscratch, pscratch, ptr, bytes)) return false;
    if (bytes != static_cast<size_t>(rows) * 8u) return false;
    const auto* vals = reinterpret_cast<const int64_t*>(ptr);
    for (int64_t i = 0; i < rows; ++i) {
        dst[i] = fn(vals[i], ok);
        if (!ok) return false;
    }
    return true;
}

// Map one RG of a BYTE_ARRAY string column directly into compact `OutT` via `fn(std::string_view) -> OutT`.
template<class OutT, class Fn>
inline bool read_rg_mapped_str(const MappedParquet& mp, int rg, int col, OutT* dst,
                               std::vector<uint8_t>& rscratch, std::vector<uint8_t>& dscratch,
                               std::vector<uint8_t>& pscratch, Fn&& fn) {
    const auto& cm = mp.row_group(rg).columns[col];
    const int64_t rows = mp.row_group(rg).num_rows;
    if (!rows) return true;
    if (cm.has_dict_offset) {
        DictChunkView dv{};
        if (!open_dict_chunk(mp, rg, col, rscratch, dscratch, pscratch, dv)) return false;
        if (dv.dict_count <= 0 || dv.dict_count > 4096) return false;
        std::array<OutT, 4096> lut;
        const uint8_t* dp = dv.dict_data;
        const uint8_t* dend = dp + dv.dict_size;
        for (int32_t k = 0; k < dv.dict_count; ++k) {
            if (dend - dp < 4) return false;
            const uint32_t slen = load_u32(dp); dp += 4;
            if (static_cast<size_t>(dend - dp) < slen) return false;
            lut[k] = fn(std::string_view(reinterpret_cast<const char*>(dp), slen));
            dp += slen;
        }
        const size_t pad = std::max<size_t>(1u, size_t(1u) << dv.bit_width);
        for (size_t k = static_cast<size_t>(dv.dict_count); k < pad; ++k) lut[k] = OutT{};
        return dispatch_unpack_dict(dv.bit_width, dv.idx_data, dv.idx_end, dst, rows,
                                    lut.data(), static_cast<uint32_t>(dv.dict_count));
    }
    const uint8_t* ptr = nullptr;
    size_t bytes = 0;
    if (!open_plain_chunk(mp, rg, col, rscratch, pscratch, ptr, bytes)) return false;
    const uint8_t* pend = ptr + bytes;
    for (int64_t i = 0; i < rows; ++i) {
        if (pend - ptr < 4) return false;
        const uint32_t slen = load_u32(ptr); ptr += 4;
        if (static_cast<size_t>(pend - ptr) < slen) return false;
        dst[i] = fn(std::string_view(reinterpret_cast<const char*>(ptr), slen));
        ptr += slen;
    }
    return ptr == pend;
}

// Scan an ALREADY-DECOMPRESSED PLAIN BYTE_ARRAY buffer for contains_in_order(w1, w2).
// Uses ARM64 NEON 16B 2-byte anchor scanning (~25+ GB/s) when len(w1) >= 2; works on
// both CPU-decompressed and GPU-decompressed pages (e.g. Q13 heterogeneous o_comment!).
inline bool scan_plain_in_order_bytes(const uint8_t* buf, size_t bytes, int64_t rows, uint8_t* dst,
                                      std::string_view w1, std::string_view w2,
                                      std::vector<uint32_t>& hits) {
    if (!rows) return true;
#ifdef __ARM_NEON
    if (w1.size() >= 2) {
        std::memset(dst, 0, static_cast<size_t>(rows));
        hits.clear();
        const size_t l1 = w1.size(), l2 = w2.size();
        if (bytes < l1 + l2 + 4u) return true;
        const uint8x16_t v0 = vdupq_n_u8(static_cast<uint8_t>(w1[0]));
        const uint8x16_t v1 = vdupq_n_u8(static_cast<uint8_t>(w1[1]));
        const size_t limit = bytes - l1;
        size_t pos = 0;
        for (; pos + 17u <= bytes; pos += 16u) {
            const uint8x16_t a = vld1q_u8(buf + pos);
            const uint8x16_t b = vld1q_u8(buf + pos + 1u);
            const uint8x16_t eq = vandq_u8(vceqq_u8(a, v0), vceqq_u8(b, v1));
            if (vmaxvq_u8(eq)) {
                for (size_t k = 0; k < 16u && pos + k <= limit; ++k) {
                    if (buf[pos + k] == static_cast<uint8_t>(w1[0]) &&
                        buf[pos + k + 1u] == static_cast<uint8_t>(w1[1]) &&
                        std::memcmp(buf + pos + k, w1.data(), l1) == 0) {
                        hits.push_back(static_cast<uint32_t>(pos + k));
                    }
                }
            }
        }
        for (; pos <= limit; ++pos) {
            if (buf[pos] == static_cast<uint8_t>(w1[0]) &&
                std::memcmp(buf + pos, w1.data(), l1) == 0) {
                hits.push_back(static_cast<uint32_t>(pos));
            }
        }
        if (hits.empty()) return true;
        const uint32_t last_hit = hits.back();
        size_t hi = 0;
        uint32_t off = 0;
        for (int64_t r = 0; r < rows && off <= last_hit; ++r) {
            if (off + 4u > bytes) return false;
            const uint32_t slen = load_u32(buf + off);
            const uint32_t sbeg = off + 4u;
            const uint32_t send = sbeg + slen;
            if (send > bytes) return false;
            while (hi < hits.size() && hits[hi] < sbeg) ++hi;
            while (hi < hits.size() && hits[hi] < send) {
                const uint32_t h = hits[hi];
                if (h + l1 <= send) {
                    const uint32_t rem_start = h + static_cast<uint32_t>(l1);
                    if (rem_start + l2 <= send) {
                        if (std::string_view(reinterpret_cast<const char*>(buf + rem_start),
                                             send - rem_start).find(w2) != std::string_view::npos) {
                            dst[r] = 1u;
                        }
                    }
                }
                ++hi;
            }
            off = send;
        }
        return true;
    }
#endif
    const uint8_t* ptr = buf;
    const uint8_t* pend = buf + bytes;
    for (int64_t i = 0; i < rows; ++i) {
        if (pend - ptr < 4) return false;
        const uint32_t slen = load_u32(ptr); ptr += 4;
        if (static_cast<size_t>(pend - ptr) < slen) return false;
        const std::string_view sv(reinterpret_cast<const char*>(ptr), slen);
        if (w1.empty()) {
            dst[i] = sv.find(w2) != std::string_view::npos ? 1u : 0u;
        } else {
            const size_t p1 = sv.find(w1);
            dst[i] = (p1 != std::string_view::npos && sv.find(w2, p1 + w1.size()) != std::string_view::npos) ? 1u : 0u;
        }
        ptr += slen;
    }
    return ptr == pend;
}

// NEON-accelerated contains_in_order(w1, w2) scanner for a BYTE_ARRAY row group.
inline bool read_rg_in_order_str(const MappedParquet& mp, int rg, int col, uint8_t* dst,
                                 std::string_view w1, std::string_view w2,
                                 std::vector<uint8_t>& rscratch, std::vector<uint8_t>& dscratch,
                                 std::vector<uint8_t>& pscratch, std::vector<uint32_t>& hits) {
    const auto& cm = mp.row_group(rg).columns[col];
    const int64_t rows = mp.row_group(rg).num_rows;
    if (!rows) return true;
    if (!cm.has_dict_offset) {
        const uint8_t* buf = nullptr;
        size_t bytes = 0;
        if (!open_plain_chunk(mp, rg, col, rscratch, pscratch, buf, bytes)) return false;
        return scan_plain_in_order_bytes(buf, bytes, rows, dst, w1, w2, hits);
    }
    auto scalar_match = [w1, w2](std::string_view sv) -> uint8_t {
        if (w1.empty()) return sv.find(w2) != std::string_view::npos ? 1u : 0u;
        const size_t p1 = sv.find(w1);
        if (p1 == std::string_view::npos) return 0u;
        return sv.find(w2, p1 + w1.size()) != std::string_view::npos ? 1u : 0u;
    };
    return read_rg_mapped_str(mp, rg, col, dst, rscratch, dscratch, pscratch, scalar_match);
}

// Read all strings of a small BYTE_ARRAY column (e.g. region, nation, supplier).
inline bool read_all_strings(const MappedParquet& mp, int col, std::vector<std::string>& out) {
    const int64_t total = mp.num_rows();
    out.resize(static_cast<size_t>(total));
    if (!total) return true;
    const int nrg = mp.num_row_groups();
    std::vector<uint8_t> rscratch, dscratch, pscratch;
    for (int rg = 0; rg < nrg; ++rg) {
        const auto& cm = mp.row_group(rg).columns[col];
        const int64_t rows = mp.row_group(rg).num_rows;
        const int64_t base = mp.rg_offset(rg);
        if (!rows) continue;
        if (cm.has_dict_offset) {
            DictChunkView dv{};
            if (!open_dict_chunk(mp, rg, col, rscratch, dscratch, pscratch, dv)) return false;
            if (dv.dict_count <= 0 || dv.dict_count > 4096) return false;
            std::vector<std::string_view> labels(static_cast<size_t>(dv.dict_count));
            const uint8_t* dp = dv.dict_data;
            const uint8_t* dend = dp + dv.dict_size;
            for (int32_t k = 0; k < dv.dict_count; ++k) {
                if (dend - dp < 4) return false;
                const uint32_t slen = load_u32(dp); dp += 4;
                if (static_cast<size_t>(dend - dp) < slen) return false;
                labels[k] = std::string_view(reinterpret_cast<const char*>(dp), slen);
                dp += slen;
            }
            std::array<uint32_t, 4096> id_lut{};
            for (int32_t k = 0; k < dv.dict_count; ++k) id_lut[k] = static_cast<uint32_t>(k);
            std::vector<uint32_t> ids(static_cast<size_t>(rows));
            if (!dispatch_unpack_dict(dv.bit_width, dv.idx_data, dv.idx_end, ids.data(), rows,
                                      id_lut.data(), static_cast<uint32_t>(dv.dict_count)))
                return false;
            for (int64_t i = 0; i < rows; ++i) out[static_cast<size_t>(base + i)] = std::string(labels[ids[i]]);
        } else {
            const uint8_t* ptr = nullptr;
            size_t bytes = 0;
            if (!open_plain_chunk(mp, rg, col, rscratch, pscratch, ptr, bytes)) return false;
            const uint8_t* pend = ptr + bytes;
            for (int64_t i = 0; i < rows; ++i) {
                if (pend - ptr < 4) return false;
                const uint32_t slen = load_u32(ptr); ptr += 4;
                if (static_cast<size_t>(pend - ptr) < slen) return false;
                out[static_cast<size_t>(base + i)].assign(reinterpret_cast<const char*>(ptr), slen);
                ptr += slen;
            }
            if (ptr != pend) return false;
        }
    }
    return true;
}

// Parallel 16-core reader for a full INT64 column into host/Metal memory.
inline bool read_col_i64_parallel(const MappedParquet& mp, int col, int64_t* dst, int64_t divisor = 1) {
    const int nrg = mp.num_row_groups();
    if (!nrg) return true;
    std::atomic<int> next{0};
    std::atomic<bool> ok{true};
    const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(nrg), parallel::hardware_lanes());
    parallel::run_lanes(lanes, [&](unsigned) {
        std::vector<uint8_t> rscratch, dscratch, pscratch;
        for (;;) {
            const int rg = next.fetch_add(1, std::memory_order_relaxed);
            if (rg >= nrg || !ok.load(std::memory_order_relaxed)) break;
            if (!read_rg_i64(mp, rg, col, dst + mp.rg_offset(rg), rscratch, dscratch, pscratch, divisor))
                ok = false;
        }
    });
    return ok.load();
}

// Parallel 16-core reader for a full INT32/DATE32 column into host/Metal memory.
inline bool read_col_i32_parallel(const MappedParquet& mp, int col, int32_t* dst) {
    const int nrg = mp.num_row_groups();
    if (!nrg) return true;
    std::atomic<int> next{0};
    std::atomic<bool> ok{true};
    const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(nrg), parallel::hardware_lanes());
    parallel::run_lanes(lanes, [&](unsigned) {
        std::vector<uint8_t> rscratch, dscratch, pscratch;
        for (;;) {
            const int rg = next.fetch_add(1, std::memory_order_relaxed);
            if (rg >= nrg || !ok.load(std::memory_order_relaxed)) break;
            if (!read_rg_i32(mp, rg, col, dst + mp.rg_offset(rg), rscratch, dscratch, pscratch))
                ok = false;
        }
    });
    return ok.load();
}

// Specification for one numeric PLAIN ZSTD column across ANY table in a unified GPU wave.
struct HetTableColSpec {
    MappedParquet* mp = nullptr;
    int col_idx = -1;
    size_t width = 8;      // 8 (int64) or 4 (int32)
    bool allow_gpu = true; // set false for CPU-only columns in the same wave
    int col_gpu_pct = -1;  // optional per-column GPU % override (0..100; -1 = use global gpu_pct)
};

// Load 1..N numeric columns from 1..M Parquet files simultaneously using ONE unified
// 40-core Metal GPU + 16-core CPU heterogeneous Zstd wave + `cpu_overlap()`!
inline bool load_multi_table_het(ma_context* ctx,
                                 const std::vector<HetTableColSpec>& specs,
                                 std::vector<BufferPtr>& bufs_out,
                                 int gpu_pct = 62,
                                 std::function<bool()> cpu_overlap = nullptr,
                                 bool wide_mode = false,
                                 size_t min_gpu_frames = 80,
                                 size_t min_gpu_bytes = (12u << 20),
                                 bool* had_gpu_fallback = nullptr) {
    bufs_out.clear();
    bufs_out.reserve(specs.size());
    if (specs.empty()) return !cpu_overlap || cpu_overlap();

    std::vector<uint8_t*> host_ptrs(specs.size(), nullptr);
    std::vector<uint64_t> gpu_bases(specs.size(), 0);
    std::vector<MTL::Buffer*> dst_resources;
    const bool metal_ok = ctx && detail::storage_kind(ctx) == MA_BUFFER_METAL;

    struct SlotRef { size_t ci; int rg; };
    std::vector<SlotRef> slots;
    for (size_t ci = 0; ci < specs.size(); ++ci) {
        const int64_t rows = specs[ci].mp->num_rows();
        const uint64_t bytes = std::max<uint64_t>(16ull, static_cast<uint64_t>(rows) * specs[ci].width);
        auto buf = gpu::scratch(ctx, bytes, Fill::unfilled);
        host_ptrs[ci] = mutable_data(buf.get());
        if (metal_ok) {
            gpu_bases[ci] = gpu::address(buf.get(), ctx);
            if (gpu_bases[ci]) dst_resources.push_back(gpu::resource(buf.get(), ctx));
        }
        bufs_out.push_back(std::move(buf));
        const int nrg = specs[ci].mp->num_row_groups();
        for (int rg = 0; rg < nrg; ++rg) {
            if (specs[ci].mp->row_group(rg).num_rows) slots.push_back({ci, rg});
        }
    }

    const size_t total_slots = slots.size();
    if (!total_slots) return !cpu_overlap || cpu_overlap();

    // Fast small-table CPU path (e.g. SF1 dimensions/partsupp): skip redundant 16-core page-header
    // pread probe when total_slots cannot reach min_gpu_frames!
    if (!metal_ok || gpu_pct <= 0 || total_slots < min_gpu_frames) {
        std::atomic<size_t> next{0};
        std::atomic<bool> ok{true};
        const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(total_slots), parallel::hardware_lanes());
        parallel::run_lanes(lanes, [&](unsigned) {
            std::vector<uint8_t> rscratch, dscratch, pscratch;
            for (;;) {
                const size_t s = next.fetch_add(1, std::memory_order_relaxed);
                if (s >= total_slots || !ok.load(std::memory_order_relaxed)) break;
                const auto [ci, rg] = slots[s];
                const MappedParquet& mp = *specs[ci].mp;
                const int64_t start = mp.rg_offset(rg);
                bool r = false;
                if (specs[ci].width == 8) {
                    r = read_rg_i64(mp, rg, specs[ci].col_idx,
                                    reinterpret_cast<int64_t*>(host_ptrs[ci]) + start,
                                    rscratch, dscratch, pscratch, 1);
                } else {
                    r = read_rg_i32(mp, rg, specs[ci].col_idx,
                                    reinterpret_cast<int32_t*>(host_ptrs[ci]) + start,
                                    rscratch, dscratch, pscratch);
                }
                if (!r) ok = false;
            }
        });
        if (!ok.load()) return false;
        return !cpu_overlap || cpu_overlap();
    }

    std::vector<het::ZstdFrameJob> slot_jobs(total_slots);
    std::vector<uint8_t> slot_ok(total_slots, 0);
    {
        std::atomic<size_t> next{0};
        const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(total_slots), parallel::hardware_lanes());
        parallel::run_lanes(lanes, [&](unsigned) {
            for (;;) {
                const size_t s = next.fetch_add(1, std::memory_order_relaxed);
                if (s >= total_slots) break;
                const auto [ci, rg] = slots[s];
                const auto& sp = specs[ci];
                const MappedParquet& mp = *sp.mp;
                het::ZstdFrameJob job{};
                if (!het::numeric_frame(mp, rg, sp.col_idx, sp.width, host_ptrs[ci], gpu_bases[ci], job))
                    continue;
                const int col_gpu_limit = (sp.col_gpu_pct >= 0)
                    ? static_cast<int>((static_cast<int64_t>(mp.num_row_groups()) * sp.col_gpu_pct) / 100)
                    : mp.num_row_groups();
                job.allow_gpu = sp.allow_gpu && (rg < col_gpu_limit) && (job.strip_bytes == 0u || job.strip_bytes == 8u) &&
                                (wide_mode || (uint64_t(job.src_len) * 12ull >= uint64_t(job.uncomp_len)));
                slot_jobs[s] = job;
                slot_ok[s] = 1;
            }
        });
    }

    std::vector<het::ZstdFrameJob> jobs;
    jobs.reserve(total_slots);
    std::vector<SlotRef> fallback_chunks;
    for (size_t s = 0; s < total_slots; ++s) {
        if (slot_ok[s]) jobs.push_back(slot_jobs[s]);
        else fallback_chunks.push_back(slots[s]);
    }

    std::atomic<bool> overlap_ok{true};
    auto combined_overlap = [&]() {
        if (!fallback_chunks.empty()) {
            std::atomic<size_t> next{0};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(fallback_chunks.size()),
                                                      parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rscratch, dscratch, pscratch;
                for (;;) {
                    const size_t k = next.fetch_add(1, std::memory_order_relaxed);
                    if (k >= fallback_chunks.size() || !overlap_ok.load(std::memory_order_relaxed)) break;
                    const auto [ci, rg] = fallback_chunks[k];
                    const MappedParquet& mp = *specs[ci].mp;
                    const int64_t start = mp.rg_offset(rg);
                    bool r = false;
                    if (specs[ci].width == 8) {
                        r = read_rg_i64(mp, rg, specs[ci].col_idx,
                                        reinterpret_cast<int64_t*>(host_ptrs[ci]) + start,
                                        rscratch, dscratch, pscratch, 1);
                    } else {
                        r = read_rg_i32(mp, rg, specs[ci].col_idx,
                                        reinterpret_cast<int32_t*>(host_ptrs[ci]) + start,
                                        rscratch, dscratch, pscratch);
                    }
                    if (!r) overlap_ok = false;
                }
            });
        }
        if (overlap_ok.load() && cpu_overlap) {
            if (!cpu_overlap()) overlap_ok = false;
        }
    };

    if (!het::decompress_heterogeneous(ctx, *specs[0].mp, jobs, dst_resources, wide_mode,
                                       gpu_pct, combined_overlap, min_gpu_frames, min_gpu_bytes,
                                       had_gpu_fallback))
        return false;
    return overlap_ok.load();
}

// Single-table convenience wrapper around `load_multi_table_het`.
struct HetColSpec {
    int col_idx = -1;
    size_t width = 8;
    bool allow_gpu = true;
};

inline bool load_cols_het(ma_context* ctx, MappedParquet& mp,
                          const std::vector<HetColSpec>& specs,
                          std::vector<BufferPtr>& bufs_out,
                          int gpu_pct = 62,
                          std::function<bool()> cpu_overlap = nullptr,
                          bool wide_mode = false,
                          size_t min_gpu_frames = 80,
                          size_t min_gpu_bytes = (12u << 20),
                          bool* had_gpu_fallback = nullptr) {
    std::vector<HetTableColSpec> mspecs;
    mspecs.reserve(specs.size());
    for (const auto& s : specs) mspecs.push_back({&mp, s.col_idx, s.width, s.allow_gpu});
    return load_multi_table_het(ctx, mspecs, bufs_out, gpu_pct, std::move(cpu_overlap),
                                wide_mode, min_gpu_frames, min_gpu_bytes, had_gpu_fallback);
}

// O(1) random-access INT32/DATE32 dictionary reader for 12-bit uniform bit-packed RGs
// (auto-detects writer run size, e.g. PyArrow 32-group/256-row 0x41 or 63-group/504-row 0x7f!).
// Avoids unpacking 96% of filtered-out rows in Q04/Q12; falls back seamlessly without re-reading disk.
struct RgI32RandomAccess {
    const int32_t* dict = nullptr;
    int32_t dict_count = 0;
    const uint8_t* idx_data = nullptr;
    const uint8_t* tail_data = nullptr;
    uint32_t run_rows = 0;
    uint32_t run_stride = 0;
    uint32_t full_blocks = 0;
    uint32_t run_mask = 0;
    uint8_t run_shift = 0;
    bool fast12 = false;
    std::vector<int32_t> full_vals;

    bool open(const MappedParquet& mp, int rg, int col,
              std::vector<uint8_t>& rsc, std::vector<uint8_t>& dsc, std::vector<uint8_t>& psc) {
        fast12 = false;
        const int64_t rows = mp.row_group(rg).num_rows;
        if (!rows) return true;
        const auto& cm = mp.row_group(rg).columns[col];
        if (cm.has_dict_offset) {
            DictChunkView dv{};
            if (!open_dict_chunk(mp, rg, col, rsc, dsc, psc, dv)) return false;
            if (dv.dict_count <= 0 || dv.dict_count > 65536 ||
                dv.dict_size != static_cast<size_t>(dv.dict_count) * 4u)
                return false;
            if (dv.bit_width == 12 && dv.dict_count <= 4096 && dv.idx_data < dv.idx_end) {
                const uint8_t hdr0 = dv.idx_data[0];
                if ((hdr0 & 1u) && (hdr0 < 0x80u) && (hdr0 >> 1) >= 8u) {
                    const uint32_t cnt0 = hdr0 >> 1;
                    const uint32_t rrows = cnt0 * 8u;
                    const uint32_t stride = 1u + cnt0 * 12u;
                    const uint32_t nfull = static_cast<uint32_t>(rows / rrows);
                    const uint32_t rem = static_cast<uint32_t>(rows % rrows);
                    const uint8_t* p = dv.idx_data;
                    const uint8_t* end = dv.idx_end;
                    bool uniform = (static_cast<size_t>(end - p) >= size_t(nfull) * stride);
                    for (uint32_t b = 0; uniform && b < nfull; ++b) {
                        if (p[size_t(b) * stride] != hdr0) uniform = false;
                    }
                    const uint8_t* tdata = nullptr;
                    if (uniform) {
                        const uint8_t* tp = p + size_t(nfull) * stride;
                        if (rem == 0) {
                            uniform = (tp == end);
                        } else {
                            const uint32_t thdr = rle_header(tp, end);
                            const uint32_t tcnt = thdr >> 1;
                            if (!(thdr & 1u) || tcnt * 8u < rem ||
                                static_cast<size_t>(end - tp) != size_t(tcnt) * 12u) {
                                uniform = false;
                            } else {
                                tdata = tp;
                            }
                        }
                    }
                    if (uniform) {
                        dict = reinterpret_cast<const int32_t*>(dv.dict_data);
                        dict_count = dv.dict_count;
                        idx_data = dv.idx_data;
                        tail_data = tdata;
                        run_rows = rrows;
                        run_stride = stride;
                        full_blocks = nfull;
                        if ((rrows & (rrows - 1u)) == 0u) {
                            run_shift = static_cast<uint8_t>(__builtin_ctz(rrows));
                            run_mask = rrows - 1u;
                        } else {
                            run_shift = 0;
                            run_mask = 0;
                        }
                        fast12 = true;
                        return true;
                    }
                }
            }
            // Fallback using ALREADY-OPEN DictChunkView (zero double pread/decompress!)
            if (full_vals.size() < static_cast<size_t>(rows)) full_vals.resize(static_cast<size_t>(rows));
            const size_t pad_sz = std::max<size_t>(1u, size_t(1u) << dv.bit_width);
            if (pad_sz <= 4096) {
                std::array<int32_t, 4096> lut;
                std::memcpy(lut.data(), dv.dict_data, dv.dict_size);
                for (size_t k = static_cast<size_t>(dv.dict_count); k < pad_sz; ++k) lut[k] = 0;
                return dispatch_unpack_dict(dv.bit_width, dv.idx_data, dv.idx_end, full_vals.data(), rows,
                                            lut.data(), static_cast<uint32_t>(dv.dict_count));
            }
            std::vector<int32_t> lut(pad_sz, 0);
            std::memcpy(lut.data(), dv.dict_data, dv.dict_size);
            return dispatch_unpack_dict(dv.bit_width, dv.idx_data, dv.idx_end, full_vals.data(), rows,
                                        lut.data(), static_cast<uint32_t>(dv.dict_count));
        }
        if (full_vals.size() < static_cast<size_t>(rows)) full_vals.resize(static_cast<size_t>(rows));
        return read_rg_i32(mp, rg, col, full_vals.data(), rsc, dsc, psc);
    }

    inline bool get(int64_t row, int32_t& out) const noexcept {
        if (!fast12) {
            out = full_vals[static_cast<size_t>(row)];
            return true;
        }
        const uint32_t r = static_cast<uint32_t>(row);
        const uint32_t blk = run_shift ? (r >> run_shift) : (r / run_rows);
        const uint32_t off = run_shift ? (r & run_mask) : (r - blk * run_rows);
        const uint8_t* base = (blk < full_blocks) ? (idx_data + size_t(blk) * run_stride + 1u) : tail_data;
        const uint8_t* p = base + size_t(off >> 1) * 3u;
        const uint32_t id = (off & 1u)
            ? ((uint32_t(p[1]) >> 4) | (uint32_t(p[2]) << 4))
            : (uint32_t(p[0]) | ((uint32_t(p[1]) & 0xfu) << 8));
        if (id >= static_cast<uint32_t>(dict_count)) return false;
        out = dict[id];
        return true;
    }
};

// General O(1) random-access reader for bit-packed INT32 or INT64 dictionary columns (bit_width 1..16,
// e.g. 14-bit ps_availqty or 12-bit dates), avoiding unpacking 96%+ skipped rows!
struct RgIntRandomAccess {
    const uint8_t* dict_bytes = nullptr;
    int32_t dict_count = 0;
    uint8_t bit_width = 0;
    bool is_i64 = false;
    bool fast_bp = false;
    const uint8_t* idx_data = nullptr;
    const uint8_t* idx_end = nullptr;
    const uint8_t* tail_data = nullptr;
    uint32_t run_rows = 0;
    uint32_t run_stride = 0;
    uint32_t full_blocks = 0;
    uint32_t run_mask = 0;
    uint8_t run_shift = 0;
    std::vector<int64_t> full_vals;

    bool open(const MappedParquet& mp, int rg, int col,
              std::vector<uint8_t>& rsc, std::vector<uint8_t>& dsc, std::vector<uint8_t>& psc) {
        fast_bp = false;
        const auto ptype = mp.column(col).physical_type;
        if (ptype != PT_INT32 && ptype != PT_INT64) return false;
        is_i64 = (ptype == PT_INT64);
        const size_t esz = is_i64 ? 8u : 4u;
        const auto& cm = mp.row_group(rg).columns[col];
        const int64_t rows = mp.row_group(rg).num_rows;
        if (!rows) return true;
        if (cm.has_dict_offset) {
            DictChunkView dv{};
            if (!open_dict_chunk(mp, rg, col, rsc, dsc, psc, dv)) return false;
            if (dv.dict_count <= 0 || dv.dict_count > 65536 ||
                dv.dict_size != static_cast<size_t>(dv.dict_count) * esz)
                return false;
            if (dv.bit_width >= 1 && dv.bit_width <= 16 && dv.idx_data < dv.idx_end) {
                const uint8_t hdr0 = dv.idx_data[0];
                if ((hdr0 & 1u) && (hdr0 < 0x80u) && (hdr0 >> 1) >= 8u) {
                    const uint32_t cnt0 = hdr0 >> 1;
                    const uint32_t rrows = cnt0 * 8u;
                    const uint32_t stride = 1u + cnt0 * static_cast<uint32_t>(dv.bit_width);
                    const uint32_t nfull = static_cast<uint32_t>(rows / rrows);
                    const uint32_t rem = static_cast<uint32_t>(rows % rrows);
                    const uint8_t* p = dv.idx_data;
                    const uint8_t* end = dv.idx_end;
                    bool uniform = (static_cast<size_t>(end - p) >= size_t(nfull) * stride);
                    for (uint32_t b = 0; uniform && b < nfull; ++b) {
                        if (p[size_t(b) * stride] != hdr0) uniform = false;
                    }
                    const uint8_t* tdata = nullptr;
                    if (uniform) {
                        const uint8_t* tp = p + size_t(nfull) * stride;
                        if (rem == 0) {
                            uniform = (tp == end);
                        } else {
                            const uint32_t thdr = rle_header(tp, end);
                            const uint32_t tcnt = thdr >> 1;
                            if (!(thdr & 1u) || tcnt * 8u < rem ||
                                static_cast<size_t>(end - tp) != size_t(tcnt) * dv.bit_width) {
                                uniform = false;
                            } else {
                                tdata = tp;
                            }
                        }
                    }
                    if (uniform) {
                        dict_bytes = dv.dict_data;
                        dict_count = dv.dict_count;
                        bit_width = dv.bit_width;
                        idx_data = dv.idx_data;
                        idx_end = dv.idx_end;
                        tail_data = tdata;
                        run_rows = rrows;
                        run_stride = stride;
                        full_blocks = nfull;
                        if ((rrows & (rrows - 1u)) == 0u) {
                            run_shift = static_cast<uint8_t>(__builtin_ctz(rrows));
                            run_mask = rrows - 1u;
                        } else {
                            run_shift = 0;
                            run_mask = 0;
                        }
                        fast_bp = true;
                        return true;
                    }
                }
            }
            // Fallback using ALREADY-OPEN DictChunkView (zero double pread/decompress!)
            if (full_vals.size() < static_cast<size_t>(rows)) full_vals.resize(static_cast<size_t>(rows));
            const size_t pad_sz = std::max<size_t>(1u, size_t(1u) << dv.bit_width);
            std::vector<int64_t> lut(pad_sz, 0);
            if (is_i64) {
                std::memcpy(lut.data(), dv.dict_data, dv.dict_size);
            } else {
                const auto* d32 = reinterpret_cast<const int32_t*>(dv.dict_data);
                for (int32_t k = 0; k < dv.dict_count; ++k) lut[k] = static_cast<int64_t>(d32[k]);
            }
            return dispatch_unpack_dict(dv.bit_width, dv.idx_data, dv.idx_end, full_vals.data(), rows,
                                        lut.data(), static_cast<uint32_t>(dv.dict_count));
        }
        if (full_vals.size() < static_cast<size_t>(rows)) full_vals.resize(static_cast<size_t>(rows));
        return read_rg_int(mp, rg, col, full_vals.data(), rsc, dsc, psc);
    }

    inline bool get(int64_t row, int64_t& out) const noexcept {
        if (!fast_bp) {
            out = full_vals[static_cast<size_t>(row)];
            return true;
        }
        const uint32_t r = static_cast<uint32_t>(row);
        const uint32_t blk = run_shift ? (r >> run_shift) : (r / run_rows);
        const uint32_t off = run_shift ? (r & run_mask) : (r - blk * run_rows);
        const uint8_t* base = (blk < full_blocks) ? (idx_data + size_t(blk) * run_stride + 1u) : tail_data;
        const uint32_t bit_off = off * static_cast<uint32_t>(bit_width);
        const uint8_t* p = base + (bit_off >> 3);
        const uint32_t sh = bit_off & 7u;
        uint32_t w = 0;
        if (p + 4 <= idx_end) {
            w = load_u32(p);
        } else {
            for (size_t k = 0; k < 4 && p + k < idx_end; ++k) w |= uint32_t(p[k]) << (k * 8u);
        }
        const uint32_t id = (w >> sh) & ((1u << bit_width) - 1u);
        if (id >= static_cast<uint32_t>(dict_count)) return false;
        out = is_i64 ? reinterpret_cast<const int64_t*>(dict_bytes)[id]
                     : static_cast<int64_t>(reinterpret_cast<const int32_t*>(dict_bytes)[id]);
        return true;
    }
};

// Parallel multi-column late string gather (flattens all (req, rg) tasks onto ONE 16-core queue!).
struct StringGatherReq {
    const MappedParquet* mp;
    int col;
    const std::vector<int64_t>* row_ids;
    std::vector<std::string>* out;
};

inline bool gather_multi_strings(const std::vector<StringGatherReq>& reqs) {
    if (reqs.empty()) return true;
    struct SubTask {
        const MappedParquet* mp;
        int col;
        int rg;
        std::vector<std::string>* out;
        std::vector<std::pair<int64_t, size_t>> items; // (local_row, out_idx)
    };
    std::vector<SubTask> tasks;
    for (const auto& rq : reqs) {
        rq.out->assign(rq.row_ids->size(), std::string{});
        if (rq.row_ids->empty()) continue;
        const auto& pq = *rq.mp;
        if (pq.column(rq.col).physical_type != PT_BYTE_ARRAY || pq.column(rq.col).repetition_type == 2)
            return false;
        const int nrg = pq.num_row_groups();
        struct Tmp { int rg; int64_t local; size_t idx; };
        std::vector<Tmp> sorted;
        sorted.reserve(rq.row_ids->size());
        for (size_t i = 0; i < rq.row_ids->size(); ++i) {
            const int64_t r = (*rq.row_ids)[i];
            if (r < 0 || r >= pq.num_rows()) return false;
            int lo = 0, hi = nrg - 1;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if (pq.rg_offset(mid) <= r) lo = mid;
                else hi = mid - 1;
            }
            sorted.push_back({lo, r - pq.rg_offset(lo), i});
        }
        std::sort(sorted.begin(), sorted.end(), [](const Tmp& a, const Tmp& b) {
            return a.rg != b.rg ? a.rg < b.rg : a.local < b.local;
        });
        for (size_t i = 0; i < sorted.size();) {
            size_t j = i + 1;
            while (j < sorted.size() && sorted[j].rg == sorted[i].rg) ++j;
            SubTask st{rq.mp, rq.col, sorted[i].rg, rq.out, {}};
            st.items.reserve(j - i);
            for (size_t k = i; k < j; ++k) st.items.emplace_back(sorted[k].local, sorted[k].idx);
            tasks.push_back(std::move(st));
            i = j;
        }
    }
    if (tasks.empty()) return true;
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tasks.size()), parallel::hardware_lanes());
    parallel::run_lanes(lanes, [&](unsigned) {
        std::vector<uint8_t> rsc, dsc, psc;
        for (;;) {
            const size_t ti = next.fetch_add(1, std::memory_order_relaxed);
            if (ti >= tasks.size() || !ok.load(std::memory_order_relaxed)) break;
            const auto& t = tasks[ti];
            const auto& pq = *t.mp;
            const auto& cm = pq.row_group(t.rg).columns[t.col];
            const int64_t rg_rows = pq.row_group(t.rg).num_rows;
            if (cm.has_dict_offset) {
                DictChunkView dv{};
                if (!open_dict_chunk(pq, t.rg, t.col, rsc, dsc, psc, dv)) { ok = false; break; }
                std::vector<std::string_view> labels;
                labels.reserve(static_cast<size_t>(dv.dict_count));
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
                std::vector<uint32_t> padded(std::max<size_t>(1u, size_t(1u) << dv.bit_width), 0);
                for (int32_t k = 0; k < dv.dict_count; ++k) padded[k] = static_cast<uint32_t>(k);
                std::vector<uint32_t> ids(static_cast<size_t>(rg_rows));
                if (!dispatch_unpack_dict(dv.bit_width, dv.idx_data, dv.idx_end, ids.data(), rg_rows,
                                          padded.data(), static_cast<uint32_t>(dv.dict_count))) {
                    ok = false; break;
                }
                for (const auto& [lrow, oidx] : t.items)
                    (*t.out)[oidx] = std::string(labels[ids[static_cast<size_t>(lrow)]]);
            } else {
                const uint8_t* ptr = nullptr;
                size_t bytes = 0;
                if (!open_plain_chunk(pq, t.rg, t.col, rsc, psc, ptr, bytes)) { ok = false; break; }
                const uint8_t* pend = ptr + bytes;
                int64_t cur = 0;
                const int64_t max_row = t.items.back().first;
                size_t ri = 0;
                while (cur <= max_row) {
                    if (pend - ptr < 4) { ok = false; break; }
                    const uint32_t slen = load_u32(ptr); ptr += 4;
                    if (static_cast<size_t>(pend - ptr) < slen) { ok = false; break; }
                    while (ri < t.items.size() && t.items[ri].first == cur) {
                        (*t.out)[t.items[ri].second].assign(reinterpret_cast<const char*>(ptr), slen);
                        ++ri;
                    }
                    ptr += slen;
                    ++cur;
                }
            }
        }
    });
    return ok.load();
}

// Helper to build Arrow arrays & export a RecordBatch via Arrow C Data Interface.
inline void check_arrow(const arrow::Status& st) {
    if (!st.ok()) throw Error(MA_EINVAL, st.ToString());
}

inline std::shared_ptr<arrow::Array> make_i64_array(const std::vector<int64_t>& vals) {
    arrow::Int64Builder b;
    check_arrow(b.Reserve(static_cast<int64_t>(vals.size())));
    if (!vals.empty()) check_arrow(b.AppendValues(vals.data(), static_cast<int64_t>(vals.size())));
    std::shared_ptr<arrow::Array> arr;
    check_arrow(b.Finish(&arr));
    return arr;
}

inline std::shared_ptr<arrow::Array> make_i32_array(const std::vector<int32_t>& vals) {
    arrow::Int32Builder b;
    check_arrow(b.Reserve(static_cast<int64_t>(vals.size())));
    if (!vals.empty()) check_arrow(b.AppendValues(vals.data(), static_cast<int64_t>(vals.size())));
    std::shared_ptr<arrow::Array> arr;
    check_arrow(b.Finish(&arr));
    return arr;
}

inline std::shared_ptr<arrow::Array> make_f64_array(const std::vector<double>& vals) {
    arrow::DoubleBuilder b;
    check_arrow(b.Reserve(static_cast<int64_t>(vals.size())));
    if (!vals.empty()) check_arrow(b.AppendValues(vals.data(), static_cast<int64_t>(vals.size())));
    std::shared_ptr<arrow::Array> arr;
    check_arrow(b.Finish(&arr));
    return arr;
}

inline std::shared_ptr<arrow::Array> make_str_array(const std::vector<std::string>& vals) {
    arrow::StringBuilder b;
    check_arrow(b.Reserve(static_cast<int64_t>(vals.size())));
    for (const auto& s : vals) check_arrow(b.Append(s));
    std::shared_ptr<arrow::Array> arr;
    check_arrow(b.Finish(&arr));
    return arr;
}

inline std::shared_ptr<arrow::Array> make_decimal128_array(const std::vector<int64_t>& vals,
                                                           int32_t precision, int32_t scale) {
    arrow::Decimal128Builder b(arrow::decimal128(precision, scale));
    check_arrow(b.Reserve(static_cast<int64_t>(vals.size())));
    for (int64_t v : vals) check_arrow(b.Append(arrow::Decimal128(v)));
    std::shared_ptr<arrow::Array> arr;
    check_arrow(b.Finish(&arr));
    return arr;
}

inline void export_batch(const std::vector<std::shared_ptr<arrow::Field>>& fields,
                         const std::vector<std::shared_ptr<arrow::Array>>& arrays,
                         int64_t rows, ArrowSchema* out_schema, ArrowArray* out_array) {
    if (!out_schema || !out_array) throw Error(MA_EINVAL, "null Arrow export target");
    auto schema = arrow::schema(fields);
    auto batch = arrow::RecordBatch::Make(std::move(schema), rows, arrays);
    check_arrow(arrow::ExportRecordBatch(*batch, out_array, out_schema));
}

// Helper to load dense small region/nation tables (returns nationkey -> nation name for matching region).
struct RegionNations {
    int64_t max_nationkey = 0;
    std::vector<uint8_t> nation_code; // nationkey -> 0 (not in region) or 1..K
    std::vector<std::string> code_name; // code_name[c - 1] = n_name for code c
    std::vector<int64_t> code_nationkey; // code_nationkey[c - 1] = n_nationkey
};

inline RegionNations load_region_nations(const char* root, std::string_view region_name) {
    auto r_mp = open_table(root, "region");
    const int r_key_c = require_int_col(r_mp, "r_regionkey");
    const int r_name_c = require_col(r_mp, "r_name", PT_BYTE_ARRAY);
    const int64_t r_rows = r_mp.num_rows();
    std::vector<int64_t> r_keys(static_cast<size_t>(r_rows));
    std::vector<std::string> r_names;
    if (!read_col_int_parallel(r_mp, r_key_c, r_keys.data()) ||
        !read_all_strings(r_mp, r_name_c, r_names))
        throw Error(MA_ENOTSUP, "failed reading region");

    std::vector<int64_t> match_rkeys;
    for (int64_t i = 0; i < r_rows; ++i) {
        if (r_names[i] == region_name) match_rkeys.push_back(r_keys[i]);
    }

    auto n_mp = open_table(root, "nation");
    const int n_key_c = require_int_col(n_mp, "n_nationkey");
    const int n_reg_c = require_int_col(n_mp, "n_regionkey");
    const int n_name_c = require_col(n_mp, "n_name", PT_BYTE_ARRAY);
    const int64_t n_rows = n_mp.num_rows();
    std::vector<int64_t> n_keys(static_cast<size_t>(n_rows));
    std::vector<int64_t> n_regs(static_cast<size_t>(n_rows));
    std::vector<std::string> n_names;
    if (!read_col_int_parallel(n_mp, n_key_c, n_keys.data()) ||
        !read_col_int_parallel(n_mp, n_reg_c, n_regs.data()) ||
        !read_all_strings(n_mp, n_name_c, n_names))
        throw Error(MA_ENOTSUP, "failed reading nation");

    int64_t max_nk = 0;
    for (int64_t i = 0; i < n_rows; ++i) {
        if (n_keys[i] < 0 || n_keys[i] > 4096) throw Error(MA_ENOTSUP, "non-dense nationkey");
        max_nk = std::max(max_nk, n_keys[i]);
    }
    RegionNations out;
    out.max_nationkey = max_nk;
    out.nation_code.assign(static_cast<size_t>(max_nk + 1), 0u);
    for (int64_t i = 0; i < n_rows; ++i) {
        if (std::find(match_rkeys.begin(), match_rkeys.end(), n_regs[i]) != match_rkeys.end()) {
            if (out.nation_code[n_keys[i]] != 0u) throw Error(MA_ENOTSUP, "duplicate nationkey");
            if (out.code_name.size() >= 254) throw Error(MA_ENOTSUP, "too many nations in region");
            out.code_name.push_back(n_names[i]);
            out.code_nationkey.push_back(n_keys[i]);
            out.nation_code[n_keys[i]] = static_cast<uint8_t>(out.code_name.size());
        }
    }
    return out;
}

} // namespace ma::parquet_scan::tpch
