#include <metal_stdlib>
#include "zstd_decode.h"
using namespace metal;

constant uint MA_ZSTD_LL_BASE[36] = {
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
    16,18,20,22,24,28,32,40,48,64,128,256,512,1024,2048,4096,
    8192,16384,32768,65536
};
constant uint MA_ZSTD_ML_BASE[53] = {
    3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,
    19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,
    35,37,39,41,43,47,51,59,67,83,99,131,259,515,1027,2051,
    4099,8195,16387,32771,65539
};

inline ulong ma_load64_ua(device const uchar* p) {
    const ulong addr = ulong(p);
    const uint mis = uint(addr & 3ul);
    device const uint* a = (device const uint*)(addr & ~3ul);
    if (mis == 0u) return ulong(a[0]) | (ulong(a[1]) << 32);
    const uint sh = mis * 8u;
    const uint rsh = 32u - sh;
    const uint w0 = (a[0] >> sh) | (a[1] << rsh);
    const uint w1 = (a[1] >> sh) | (a[2] << rsh);
    return ulong(w0) | (ulong(w1) << 32);
}

// Fast left-aligned 32-bit backward bitstream reader (RFC 8878).
// Valid bits live in the TOP `left` bits of `bits` (zero masking, minimal 64-bit shifts).
struct MAWordRevBits {
    device const uint* wbase;
    ulong bits;
    int left;
    int widx;

    inline bool init(device const uchar* p, uint len) {
        if (len == 0u) return false;
        const uchar last = p[len - 1u];
        if (last == 0u) return false;
        const ulong sa = ulong(p);
        const ulong ea = sa + len;
        const ulong as = sa & ~3ul;
        wbase = (device const uint*)as;
        const uint eo = uint(ea - as);
        const uint lw = (eo - 1u) >> 2;
        const uint bil = ((eo - 1u) & 3u) + 1u;
        const uint tb = 31u - clz(uint(last));
        const uint w = wbase[lw];
        const uint vb = (bil - 1u) * 8u + tb;
        const uint total = (len - 1u) * 8u + tb;
        if (total < vb) {
            const uint sb = uint(sa - as) * 8u;
            const uint v = (w >> sb) & ((total == 32u) ? 0xffffffffu : ((1u << total) - 1u));
            bits = total ? (ulong(v) << (64u - total)) : 0ul;
            left = int(total);
            widx = -1;
            return true;
        }
        const uint v = vb ? (w & ((1u << vb) - 1u)) : 0u;
        bits = vb ? (ulong(v) << (64u - vb)) : 0ul;
        left = int(vb);
        widx = int(lw) - 1;
        refill();
        return true;
    }

    inline void refill() {
        if (left >= 0 && left <= 32 && widx >= 0) {
            bits |= ulong(wbase[widx--]) << uint(32 - left);
            left += 32;
        }
    }

    inline uint read(uint nb) {
        const uint v = nb ? uint(bits >> (64u - nb)) : 0u;
        bits <<= nb;
        left -= int(nb);
        return v;
    }

    inline uint read31(uint nb) {
        const uint hi = uint(bits >> 32);
        const uint v = nb ? (hi >> (32u - nb)) : 0u;
        bits <<= nb;
        left -= int(nb);
        return v;
    }

    inline void read_pair_u16(uint nb1, uint nb2, thread uint& r1, thread uint& r2) {
        const uint hi = uint(bits >> 32);
        r1 = nb1 ? (hi >> (32u - nb1)) : 0u;
        const uint h1 = hi << nb1;
        r2 = nb2 ? (h1 >> (32u - nb2)) : 0u;
        const uint tot = nb1 + nb2;
        bits <<= tot;
        left -= int(tot);
    }

    inline void read_triple_fse(uint nb1, uint nb2, uint nb3,
                                thread uint& r1, thread uint& r2, thread uint& r3) {
        const uint hi = uint(bits >> 32);
        r1 = nb1 ? (hi >> (32u - nb1)) : 0u;
        const uint h1 = hi << nb1;
        r2 = nb2 ? (h1 >> (32u - nb2)) : 0u;
        const uint h2 = h1 << nb2;
        r3 = nb3 ? (h2 >> (32u - nb3)) : 0u;
        const uint tot = nb1 + nb2 + nb3;
        bits <<= tot;
        left -= int(tot);
    }
};

// Branchless 64-bit backward bitstream loader (requires >= 12B leading & >= 16B trailing padding
// in src_buf; caller clamps `bpos >= 96u` so `wi >= 2u` and wbase[wi-2] is always in bounds).
inline ulong ma_load64_rev(device const uint* wbase, uint bpos) {
    const uint wi = (bpos - 1u) >> 5;
    const uint r  = ((bpos - 1u) & 31u) + 1u;
    const uint sh = 32u - r;
    const uint w2 = wbase[wi];
    const uint w1 = wbase[wi - 1u];
    const uint w0 = wbase[wi - 2u];
    const ulong hi64 = ((ulong(w2) << 32) | ulong(w1)) << sh;
    const ulong lo64 = ((ulong(w1) << 32) | ulong(w0)) << sh;
    return (hi64 & 0xffffffff00000000ul) | (lo64 >> 32);
}

// Helper: read byte at logical position `pos` of a frame, handling optional 8-byte header strip.
inline uchar ma_read_frame_byte(device const uchar* out_base, ulong hdr0, uint strip, uint pos) {
    if (strip == 8u && pos < 8u) return uchar((hdr0 >> (pos * 8u)) & 0xfful);
    return out_base[pos - strip];
}

// Helper: write byte at logical position `pos` of a frame, handling optional 8-byte header strip.
inline void ma_write_frame_byte(device uchar* out_base, thread ulong& hdr0, uint strip, uint pos, uchar v) {
    if (strip == 8u && pos < 8u) {
        const uint sh = pos * 8u;
        hdr0 = (hdr0 & ~(0xfful << sh)) | (ulong(v) << sh);
    } else {
        out_base[pos - strip] = v;
    }
}

// Stage 1 (Packed 32-bit): spread `lps` (1..8, default 4 = 32 blocks/TG) active lanes across
// all 8 SIMDgroups of the TG to minimize L1 FSE thrashing & SIMT divergence, using a branchless
// single-load 64-bit backward bitstream reader (`<= 49` bits/seq in 1 load, zero refill branches!).
kernel void ma_zstd_s1_packed(constant MAZstdS1Params& params [[buffer(0)]],
                              device const uchar* src_buf [[buffer(1)]],
                              device const uint* fse_buf [[buffer(2)]],
                              device const MAZstdBlockDesc* blocks [[buffer(3)]],
                              device const uint* seq_offsets [[buffer(4)]],
                              device uint* seq_out [[buffer(5)]],
                              device uchar* frame_fallback [[buffer(6)]],
                              device const uint* blk_to_frame [[buffer(7)]],
                              device const uint* active_blocks [[buffer(8)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    // params.reserved encodes (bptg << 16) | lps (or legacy lps when high 16 bits == 0).
    // Spread blocks round-robin across all 8 SIMDgroups first so as many SIMDgroups as possible
    // run with 1 active lane (zero SIMT divergence!), saturating all 40 cores in 1 wave!
    const uint lps = (params.reserved & 0xffffu) ? (params.reserved & 0xffffu) : 4u;
    const uint bptg = (params.reserved >> 16) ? (params.reserved >> 16) : (MA_GPU_SIMD_GROUPS * lps);
    if (lane >= lps) return;
    const uint local_b = lane * MA_GPU_SIMD_GROUPS + simd;
    if (local_b >= bptg) return;
    const uint idx = group * bptg + local_b;
    if (idx >= params.active_count) return;

    const uint bidx = active_blocks[idx];
    const MAZstdBlockDesc b = blocks[bidx];
    if (b.nseq == 0u || frame_fallback[blk_to_frame[bidx]]) return;
    if (b.seq_len == 0u) {
        frame_fallback[blk_to_frame[bidx]] = 1u;
        return;
    }
    device const uchar* sp = src_buf + b.seq_off;
    const uchar last = sp[b.seq_len - 1u];
    if (last == 0u) {
        frame_fallback[blk_to_frame[bidx]] = 1u;
        return;
    }

    const uint ll_log = b.meta & 0xffu;
    const uint of_log = (b.meta >> 8) & 0xffu;
    const uint ml_log = (b.meta >> 16) & 0xffu;
    const uint of_rel = b.of_ml_rel & 0xffffu;
    const uint ml_rel = b.of_ml_rel >> 16;

    device const uint* ll_tbl = fse_buf + b.fse_off;
    device const uint* of_tbl = ll_tbl + of_rel;
    device const uint* ml_tbl = ll_tbl + ml_rel;
    device uint* dst = seq_out + seq_offsets[bidx];

    const ulong sa = ulong(sp);
    const ulong as = (sa - 12ul) & ~3ul;
    device const uint* wbase = (device const uint*)as;
    const uint start_bpos = uint(sa - as) * 8u;
    const uint tb = 31u - clz(uint(last));
    uint bpos = start_bpos + (b.seq_len - 1u) * 8u + tb;

    const uint init_nb = ll_log + of_log + ml_log;
    if (bpos < start_bpos + init_nb) {
        frame_fallback[blk_to_frame[bidx]] = 1u;
        return;
    }
    const ulong ib0 = ma_load64_rev(wbase, max(bpos, 96u));
    uint ll_st = ll_log ? uint(ib0 >> (64u - ll_log)) : 0u;
    const ulong ib1 = ib0 << ll_log;
    uint of_st = of_log ? uint(ib1 >> (64u - of_log)) : 0u;
    const ulong ib2 = ib1 << of_log;
    uint ml_st = ml_log ? uint(ib2 >> (64u - ml_log)) : 0u;
    bpos -= init_nb;

    bool bad = false;
    const uint nseq = b.nseq;
    uint s = 0u;
    for (; s + 4u < nseq; s += 4u) {
        uint4 out4;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint of_e = of_tbl[of_st];
            const uint ml_e = ml_tbl[ml_st];
            const uint ll_e = ll_tbl[ll_st];
            const ulong bits = ma_load64_rev(wbase, max(bpos, 96u));

            const uint of_eb = of_e >> 19;
            const uint ll_nb = (ll_e >> 6) & 15u;
            const uint ml_nb = (ml_e >> 6) & 15u;
            const uint of_nb = (of_e >> 6) & 15u;
            const uint ml_sym = ml_e & 63u;
            const uint ll_sym = ll_e & 63u;
            const uint of_v = of_eb ? uint(bits >> (64u - of_eb)) : 0u;
            const uint of_raw = (1u << of_eb) + of_v;
            const uint hi2 = uint((bits << of_eb) >> 32);
            const uint n_ll = ll_nb ? (hi2 >> (32u - ll_nb)) : 0u;
            const uint h1 = hi2 << ll_nb;
            const uint n_ml = ml_nb ? (h1 >> (32u - ml_nb)) : 0u;
            const uint h2 = h1 << ml_nb;
            const uint n_of = of_nb ? (h2 >> (32u - of_nb)) : 0u;
            const uint tot = of_eb + ll_nb + ml_nb + of_nb;
            const bool fail = (ll_sym >= 15u || ml_sym >= 15u || of_eb > 23u ||
                               of_raw >= 0x1000000u || ((ml_e | ll_e) >> 19) != 0u ||
                               bpos < start_bpos + tot);
            bad = bad || fail;
            bpos = (bpos >= tot) ? (bpos - tot) : start_bpos;
            out4[k] = fail ? 0xffffffffu : (of_raw | (ll_sym << 24) | (ml_sym << 28));
            ll_st = ((ll_e >> 10) & 511u) + n_ll;
            ml_st = ((ml_e >> 10) & 511u) + n_ml;
            of_st = ((of_e >> 10) & 511u) + n_of;
        }
        dst[s] = out4.x; dst[s + 1u] = out4.y; dst[s + 2u] = out4.z; dst[s + 3u] = out4.w;
    }
    for (; s < nseq; ++s) {
        const uint of_e = of_tbl[of_st];
        const uint ml_e = ml_tbl[ml_st];
        const uint ll_e = ll_tbl[ll_st];
        const ulong bits = ma_load64_rev(wbase, max(bpos, 96u));
        const uint of_eb = of_e >> 19;
        const uint ml_sym = ml_e & 63u;
        const uint ll_sym = ll_e & 63u;
        const uint of_v = of_eb ? uint(bits >> (64u - of_eb)) : 0u;
        const uint of_raw = (1u << of_eb) + of_v;
        bool fail = (ll_sym >= 15u || ml_sym >= 15u || of_eb > 23u ||
                     of_raw >= 0x1000000u || ((ml_e | ll_e) >> 19) != 0u);
        if (s + 1u < nseq) {
            const uint ll_nb = (ll_e >> 6) & 15u;
            const uint ml_nb = (ml_e >> 6) & 15u;
            const uint of_nb = (of_e >> 6) & 15u;
            const uint hi2 = uint((bits << of_eb) >> 32);
            const uint n_ll = ll_nb ? (hi2 >> (32u - ll_nb)) : 0u;
            const uint h1 = hi2 << ll_nb;
            const uint n_ml = ml_nb ? (h1 >> (32u - ml_nb)) : 0u;
            const uint h2 = h1 << ml_nb;
            const uint n_of = of_nb ? (h2 >> (32u - of_nb)) : 0u;
            const uint tot = of_eb + ll_nb + ml_nb + of_nb;
            if (bpos < start_bpos + tot) fail = true;
            bpos = (bpos >= tot) ? (bpos - tot) : start_bpos;
            ll_st = ((ll_e >> 10) & 511u) + n_ll;
            ml_st = ((ml_e >> 10) & 511u) + n_ml;
            of_st = ((of_e >> 10) & 511u) + n_of;
        } else {
            if (bpos < start_bpos + of_eb) fail = true;
            bpos = (bpos >= of_eb) ? (bpos - of_eb) : start_bpos;
        }
        bad = bad || fail;
        dst[s] = fail ? 0xffffffffu : (of_raw | (ll_sym << 24) | (ml_sym << 28));
    }
    if (bad) frame_fallback[blk_to_frame[bidx]] = 1u;
}

// Stage 1 (Packed 32-bit, TG-SRAM low-block-count path): 3 blocks/TG in 15,360B TG SRAM
// with 1-cycle pre-unpacked uint32 FSE tables (zero clz/shift overhead in inner loop!).
#define MA_ZSTD_SRAM_PER_BLK 1280u
#define MA_ZSTD_SRAM_BLKS_PER_TG 3u

kernel void ma_zstd_s1_packed_sram(constant MAZstdS1Params& params [[buffer(0)]],
                                   device const uchar* src_buf [[buffer(1)]],
                                   device const uint* fse_buf [[buffer(2)]],
                                   device const MAZstdBlockDesc* blocks [[buffer(3)]],
                                   device const uint* seq_offsets [[buffer(4)]],
                                   device uint* seq_out [[buffer(5)]],
                                   device uchar* frame_fallback [[buffer(6)]],
                                   device const uint* blk_to_frame [[buffer(7)]],
                                   device const uint* active_blocks [[buffer(8)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_fse[MA_ZSTD_SRAM_BLKS_PER_TG * MA_ZSTD_SRAM_PER_BLK];
    const uint base_idx = group * MA_ZSTD_SRAM_BLKS_PER_TG;

    for (uint slot = 0u; slot < MA_ZSTD_SRAM_BLKS_PER_TG; ++slot) {
        const uint idx = base_idx + slot;
        if (idx >= params.active_count) continue;
        const uint bidx = active_blocks[idx];
        const MAZstdBlockDesc b = blocks[bidx];
        if (b.nseq == 0u || frame_fallback[blk_to_frame[bidx]]) continue;
        const uint ll_sz = 1u << (b.meta & 0xffu);
        const uint of_sz = 1u << ((b.meta >> 8) & 0xffu);
        const uint ml_sz = 1u << ((b.meta >> 16) & 0xffu);
        const uint of_rel = b.of_ml_rel & 0xffffu;
        const uint ml_rel = b.of_ml_rel >> 16;
        device const uint* src_ll = fse_buf + b.fse_off;
        device const uint* src_of = src_ll + of_rel;
        device const uint* src_ml = src_ll + ml_rel;
        const uint dst_base = slot * MA_ZSTD_SRAM_PER_BLK;
        for (uint i = tid; i < ll_sz; i += MA_GPU_THREADS) tg_fse[dst_base + i] = src_ll[i];
        for (uint i = tid; i < of_sz; i += MA_GPU_THREADS) tg_fse[dst_base + 512u + i] = src_of[i];
        for (uint i = tid; i < ml_sz; i += MA_GPU_THREADS) tg_fse[dst_base + 768u + i] = src_ml[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane != 0u || simd >= MA_ZSTD_SRAM_BLKS_PER_TG) return;
    const uint idx = base_idx + simd;
    if (idx >= params.active_count) return;
    const uint bidx = active_blocks[idx];
    const MAZstdBlockDesc b = blocks[bidx];
    if (b.nseq == 0u || frame_fallback[blk_to_frame[bidx]]) return;

    const uint ll_log = b.meta & 0xffu;
    const uint of_log = (b.meta >> 8) & 0xffu;
    const uint ml_log = (b.meta >> 16) & 0xffu;
    threadgroup const uint* ll_tbl = tg_fse + simd * MA_ZSTD_SRAM_PER_BLK;
    threadgroup const uint* of_tbl = ll_tbl + 512u;
    threadgroup const uint* ml_tbl = ll_tbl + 768u;
    device uint* dst = seq_out + seq_offsets[bidx];

    device const uchar* sp = src_buf + b.seq_off;
    if (b.seq_len == 0u) {
        frame_fallback[blk_to_frame[bidx]] = 1u;
        return;
    }
    const uchar last = sp[b.seq_len - 1u];
    if (last == 0u) {
        frame_fallback[blk_to_frame[bidx]] = 1u;
        return;
    }

    const ulong sa = ulong(sp);
    const ulong as = (sa - 12ul) & ~3ul;
    device const uint* wbase = (device const uint*)as;
    const uint start_bpos = uint(sa - as) * 8u;
    const uint tb = 31u - clz(uint(last));
    uint bpos = start_bpos + (b.seq_len - 1u) * 8u + tb;

    const uint init_nb = ll_log + of_log + ml_log;
    if (bpos < start_bpos + init_nb) {
        frame_fallback[blk_to_frame[bidx]] = 1u;
        return;
    }
    const ulong ib0 = ma_load64_rev(wbase, max(bpos, 96u));
    uint ll_st = ll_log ? uint(ib0 >> (64u - ll_log)) : 0u;
    const ulong ib1 = ib0 << ll_log;
    uint of_st = of_log ? uint(ib1 >> (64u - of_log)) : 0u;
    const ulong ib2 = ib1 << of_log;
    uint ml_st = ml_log ? uint(ib2 >> (64u - ml_log)) : 0u;
    bpos -= init_nb;

    bool bad = false;
    const uint nseq = b.nseq;
    uint s = 0u;
    for (; s + 4u < nseq; s += 4u) {
        uint4 out4;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint of_e = of_tbl[of_st];
            const uint ml_e = ml_tbl[ml_st];
            const uint ll_e = ll_tbl[ll_st];
            const ulong bits = ma_load64_rev(wbase, max(bpos, 96u));

            const uint of_eb = of_e >> 19;
            const uint ll_nb = (ll_e >> 6) & 15u;
            const uint ml_nb = (ml_e >> 6) & 15u;
            const uint of_nb = (of_e >> 6) & 15u;
            const uint ml_sym = ml_e & 63u;
            const uint ll_sym = ll_e & 63u;
            const uint of_v = of_eb ? uint(bits >> (64u - of_eb)) : 0u;
            const uint of_raw = (1u << of_eb) + of_v;
            const uint hi2 = uint((bits << of_eb) >> 32);
            const uint n_ll = ll_nb ? (hi2 >> (32u - ll_nb)) : 0u;
            const uint h1 = hi2 << ll_nb;
            const uint n_ml = ml_nb ? (h1 >> (32u - ml_nb)) : 0u;
            const uint h2 = h1 << ml_nb;
            const uint n_of = of_nb ? (h2 >> (32u - of_nb)) : 0u;
            const uint tot = of_eb + ll_nb + ml_nb + of_nb;
            const bool fail = (ll_sym >= 15u || ml_sym >= 15u || of_eb > 23u ||
                               of_raw >= 0x1000000u || ((ml_e | ll_e) >> 19) != 0u ||
                               bpos < start_bpos + tot);
            bad = bad || fail;
            bpos = (bpos >= tot) ? (bpos - tot) : start_bpos;
            out4[k] = fail ? 0xffffffffu : (of_raw | (ll_sym << 24) | (ml_sym << 28));
            ll_st = ((ll_e >> 10) & 511u) + n_ll;
            ml_st = ((ml_e >> 10) & 511u) + n_ml;
            of_st = ((of_e >> 10) & 511u) + n_of;
        }
        dst[s] = out4.x; dst[s + 1u] = out4.y; dst[s + 2u] = out4.z; dst[s + 3u] = out4.w;
    }
    for (; s < nseq; ++s) {
        const uint of_e = of_tbl[of_st];
        const uint ml_e = ml_tbl[ml_st];
        const uint ll_e = ll_tbl[ll_st];
        const ulong bits = ma_load64_rev(wbase, max(bpos, 96u));
        const uint of_eb = of_e >> 19;
        const uint ml_sym = ml_e & 63u;
        const uint ll_sym = ll_e & 63u;
        const uint of_v = of_eb ? uint(bits >> (64u - of_eb)) : 0u;
        const uint of_raw = (1u << of_eb) + of_v;
        bool fail = (ll_sym >= 15u || ml_sym >= 15u || of_eb > 23u ||
                     of_raw >= 0x1000000u || ((ml_e | ll_e) >> 19) != 0u);
        if (s + 1u < nseq) {
            const uint ll_nb = (ll_e >> 6) & 15u;
            const uint ml_nb = (ml_e >> 6) & 15u;
            const uint of_nb = (of_e >> 6) & 15u;
            const uint hi2 = uint((bits << of_eb) >> 32);
            const uint n_ll = ll_nb ? (hi2 >> (32u - ll_nb)) : 0u;
            const uint h1 = hi2 << ll_nb;
            const uint n_ml = ml_nb ? (h1 >> (32u - ml_nb)) : 0u;
            const uint h2 = h1 << ml_nb;
            const uint n_of = of_nb ? (h2 >> (32u - of_nb)) : 0u;
            const uint tot = of_eb + ll_nb + ml_nb + of_nb;
            if (bpos < start_bpos + tot) fail = true;
            bpos = (bpos >= tot) ? (bpos - tot) : start_bpos;
            ll_st = ((ll_e >> 10) & 511u) + n_ll;
            ml_st = ((ml_e >> 10) & 511u) + n_ml;
            of_st = ((of_e >> 10) & 511u) + n_of;
        } else {
            if (bpos < start_bpos + of_eb) fail = true;
            bpos = (bpos >= of_eb) ? (bpos - of_eb) : start_bpos;
        }
        bad = bad || fail;
        dst[s] = fail ? 0xffffffffu : (of_raw | (ll_sym << 24) | (ml_sym << 28));
    }
    if (bad) frame_fallback[blk_to_frame[bidx]] = 1u;
}

// Stage 1 (Wide 64-bit): spread `lps` (1..8, default 4 = 32 blocks/TG) active lanes across
// all 8 SIMDgroups with branchless single-load 64-bit backward bitstream reader (fast path
// handles ml_eb==0 && ll_eb==0 && of_eb<=24 in 1 load; general path handles arbitrary wide Zstd!).
kernel void ma_zstd_s1_wide(constant MAZstdS1Params& params [[buffer(0)]],
                            device const uchar* src_buf [[buffer(1)]],
                            device const uint* fse_buf [[buffer(2)]],
                            device const MAZstdBlockDesc* blocks [[buffer(3)]],
                            device const uint* seq_offsets [[buffer(4)]],
                            device uint2* seq_out [[buffer(5)]],
                            device uchar* frame_fallback [[buffer(6)]],
                            device const uint* blk_to_frame [[buffer(7)]],
                            device const uint* active_blocks [[buffer(8)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    // params.reserved encodes (bptg << 16) | lps (or legacy lps when high 16 bits == 0).
    // Spread blocks round-robin across all 8 SIMDgroups first so as many SIMDgroups as possible
    // run with 1 active lane (zero SIMT divergence!), saturating all 40 cores in 1 wave!
    const uint lps = (params.reserved & 0xffffu) ? (params.reserved & 0xffffu) : 4u;
    const uint bptg = (params.reserved >> 16) ? (params.reserved >> 16) : (MA_GPU_SIMD_GROUPS * lps);
    if (lane >= lps) return;
    const uint local_b = lane * MA_GPU_SIMD_GROUPS + simd;
    if (local_b >= bptg) return;
    const uint idx = group * bptg + local_b;
    if (idx >= params.active_count) return;

    const uint bidx = active_blocks[idx];
    const MAZstdBlockDesc b = blocks[bidx];
    if (b.nseq == 0u || frame_fallback[blk_to_frame[bidx]]) return;
    if (b.seq_len == 0u) {
        frame_fallback[blk_to_frame[bidx]] = 1u;
        return;
    }
    device const uchar* sp = src_buf + b.seq_off;
    const uchar last = sp[b.seq_len - 1u];
    if (last == 0u) {
        frame_fallback[blk_to_frame[bidx]] = 1u;
        return;
    }

    const uint ll_log = b.meta & 0xffu;
    const uint of_log = (b.meta >> 8) & 0xffu;
    const uint ml_log = (b.meta >> 16) & 0xffu;
    const uint of_rel = b.of_ml_rel & 0xffffu;
    const uint ml_rel = b.of_ml_rel >> 16;

    device const uint* ll_tbl = fse_buf + b.fse_off;
    device const uint* of_tbl = ll_tbl + of_rel;
    device const uint* ml_tbl = ll_tbl + ml_rel;
    device uint2* dst = seq_out + seq_offsets[bidx];

    const ulong sa = ulong(sp);
    const ulong as = (sa - 12ul) & ~3ul;
    device const uint* wbase = (device const uint*)as;
    const uint start_bpos = uint(sa - as) * 8u;
    const uint tb = 31u - clz(uint(last));
    uint bpos = start_bpos + (b.seq_len - 1u) * 8u + tb;

    const uint init_nb = ll_log + of_log + ml_log;
    if (bpos < start_bpos + init_nb) {
        frame_fallback[blk_to_frame[bidx]] = 1u;
        return;
    }
    const ulong ib0 = ma_load64_rev(wbase, max(bpos, 96u));
    uint ll_st = ll_log ? uint(ib0 >> (64u - ll_log)) : 0u;
    const ulong ib1 = ib0 << ll_log;
    uint of_st = of_log ? uint(ib1 >> (64u - of_log)) : 0u;
    const ulong ib2 = ib1 << of_log;
    uint ml_st = ml_log ? uint(ib2 >> (64u - ml_log)) : 0u;
    bpos -= init_nb;

    bool bad = false;
    const uint nseq = b.nseq;
    uint s = 0u;
    for (; s + 4u < nseq; s += 4u) {
        uint2 out4[4];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint of_e = of_tbl[of_st];
            const uint ml_e = ml_tbl[ml_st];
            const uint ll_e = ll_tbl[ll_st];
            const ulong bits = ma_load64_rev(wbase, max(bpos, 96u));
            const uint of_eb = of_e >> 19;
            const uint ml_eb = ml_e >> 19;
            const uint ll_eb = ll_e >> 19;
            const uint ll_nb = (ll_e >> 6) & 15u;
            const uint ml_nb = (ml_e >> 6) & 15u;
            const uint of_nb = (of_e >> 6) & 15u;
            const uint ml_sym = ml_e & 63u;
            const uint ll_sym = ll_e & 63u;
            const uint of_v = of_eb ? uint(bits >> (64u - of_eb)) : 0u;
            const uint of_raw = (1u << of_eb) + of_v;
            uint ml, ll, n_ll, n_ml, n_of;
            if ((ml_eb | ll_eb) == 0u && of_eb <= 24u) {
                ml = (ml_sym < 32u) ? (ml_sym + 3u) : MA_ZSTD_ML_BASE[ml_sym];
                ll = (ll_sym < 16u) ? ll_sym : MA_ZSTD_LL_BASE[ll_sym];
                const uint hi2 = uint((bits << of_eb) >> 32);
                n_ll = ll_nb ? (hi2 >> (32u - ll_nb)) : 0u;
                const uint h1 = hi2 << ll_nb;
                n_ml = ml_nb ? (h1 >> (32u - ml_nb)) : 0u;
                const uint h2 = h1 << ml_nb;
                n_of = of_nb ? (h2 >> (32u - of_nb)) : 0u;
                const uint tot = of_eb + ll_nb + ml_nb + of_nb;
                if (bpos < start_bpos + tot) bad = true;
                bpos = (bpos >= tot) ? (bpos - tot) : start_bpos;
            } else {
                if (bpos < start_bpos + of_eb) bad = true;
                bpos = (bpos >= of_eb) ? (bpos - of_eb) : start_bpos;
                const ulong b2 = ma_load64_rev(wbase, max(bpos, 96u));
                const uint h_ml = uint(b2 >> 32);
                const uint r_ml = ml_eb ? (h_ml >> (32u - ml_eb)) : 0u;
                const uint h_ll = h_ml << ml_eb;
                const uint r_ll = ll_eb ? (h_ll >> (32u - ll_eb)) : 0u;
                const uint ex_nb = ml_eb + ll_eb;
                if (bpos < start_bpos + ex_nb) bad = true;
                bpos = (bpos >= ex_nb) ? (bpos - ex_nb) : start_bpos;
                ml = MA_ZSTD_ML_BASE[ml_sym] + r_ml;
                ll = MA_ZSTD_LL_BASE[ll_sym] + r_ll;
                const ulong b3 = ma_load64_rev(wbase, max(bpos, 96u));
                const uint hi2 = uint(b3 >> 32);
                n_ll = ll_nb ? (hi2 >> (32u - ll_nb)) : 0u;
                const uint h1 = hi2 << ll_nb;
                n_ml = ml_nb ? (h1 >> (32u - ml_nb)) : 0u;
                const uint h2 = h1 << ml_nb;
                n_of = of_nb ? (h2 >> (32u - of_nb)) : 0u;
                const uint f_nb = ll_nb + ml_nb + of_nb;
                if (bpos < start_bpos + f_nb) bad = true;
                bpos = (bpos >= f_nb) ? (bpos - f_nb) : start_bpos;
            }
            if (ll > 0xffffu || ml > 0xffffu) bad = true;
            out4[k] = uint2(of_raw, (ll & 0xffffu) | (ml << 16));
            ll_st = ((ll_e >> 10) & 511u) + n_ll;
            ml_st = ((ml_e >> 10) & 511u) + n_ml;
            of_st = ((of_e >> 10) & 511u) + n_of;
        }
        dst[s] = out4[0]; dst[s + 1u] = out4[1]; dst[s + 2u] = out4[2]; dst[s + 3u] = out4[3];
    }
    for (; s < nseq; ++s) {
        const uint of_e = of_tbl[of_st];
        const uint ml_e = ml_tbl[ml_st];
        const uint ll_e = ll_tbl[ll_st];
        const ulong bits = ma_load64_rev(wbase, max(bpos, 96u));
        const uint of_eb = of_e >> 19;
        const uint ml_eb = ml_e >> 19;
        const uint ll_eb = ll_e >> 19;
        const uint of_v = of_eb ? uint(bits >> (64u - of_eb)) : 0u;
        const uint of_raw = (1u << of_eb) + of_v;
        if (bpos < start_bpos + of_eb) bad = true;
        bpos = (bpos >= of_eb) ? (bpos - of_eb) : start_bpos;
        const ulong b2 = ma_load64_rev(wbase, max(bpos, 96u));
        const uint h_ml = uint(b2 >> 32);
        const uint r_ml = ml_eb ? (h_ml >> (32u - ml_eb)) : 0u;
        const uint h_ll = h_ml << ml_eb;
        const uint r_ll = ll_eb ? (h_ll >> (32u - ll_eb)) : 0u;
        const uint ex_nb = ml_eb + ll_eb;
        if (bpos < start_bpos + ex_nb) bad = true;
        bpos = (bpos >= ex_nb) ? (bpos - ex_nb) : start_bpos;
        const uint ml = MA_ZSTD_ML_BASE[ml_e & 63u] + r_ml;
        const uint ll = MA_ZSTD_LL_BASE[ll_e & 63u] + r_ll;
        if (ll > 0xffffu || ml > 0xffffu) bad = true;
        dst[s] = uint2(of_raw, (ll & 0xffffu) | (ml << 16));
        if (s + 1u < nseq) {
            const uint ll_nb = (ll_e >> 6) & 15u;
            const uint ml_nb = (ml_e >> 6) & 15u;
            const uint of_nb = (of_e >> 6) & 15u;
            const ulong b3 = ma_load64_rev(wbase, max(bpos, 96u));
            const uint hi2 = uint(b3 >> 32);
            const uint n_ll = ll_nb ? (hi2 >> (32u - ll_nb)) : 0u;
            const uint h1 = hi2 << ll_nb;
            const uint n_ml = ml_nb ? (h1 >> (32u - ml_nb)) : 0u;
            const uint h2 = h1 << ml_nb;
            const uint n_of = of_nb ? (h2 >> (32u - of_nb)) : 0u;
            const uint f_nb = ll_nb + ml_nb + of_nb;
            if (bpos < start_bpos + f_nb) bad = true;
            bpos = (bpos >= f_nb) ? (bpos - f_nb) : start_bpos;
            ll_st = ((ll_e >> 10) & 511u) + n_ll;
            ml_st = ((ml_e >> 10) & 511u) + n_ml;
            of_st = ((of_e >> 10) & 511u) + n_of;
        }
    }
    if (bad) frame_fallback[blk_to_frame[bidx]] = 1u;
}

// Stage 1 (Wide 64-bit, TG-SRAM low-block-count path): 3 blocks per TG with 1-cycle
// threadgroup SRAM FSE tables (3 * 1280 * 4 = 15,360 bytes <= 16 KiB!).
kernel void ma_zstd_s1_wide_sram(constant MAZstdS1Params& params [[buffer(0)]],
                                 device const uchar* src_buf [[buffer(1)]],
                                 device const uint* fse_buf [[buffer(2)]],
                                 device const MAZstdBlockDesc* blocks [[buffer(3)]],
                                 device const uint* seq_offsets [[buffer(4)]],
                                 device uint2* seq_out [[buffer(5)]],
                                 device uchar* frame_fallback [[buffer(6)]],
                                 device const uint* blk_to_frame [[buffer(7)]],
                                 device const uint* active_blocks [[buffer(8)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_fse[MA_ZSTD_SRAM_BLKS_PER_TG * MA_ZSTD_SRAM_PER_BLK];
    const uint base_idx = group * MA_ZSTD_SRAM_BLKS_PER_TG;

    for (uint slot = 0u; slot < MA_ZSTD_SRAM_BLKS_PER_TG; ++slot) {
        const uint idx = base_idx + slot;
        if (idx >= params.active_count) continue;
        const uint bidx = active_blocks[idx];
        const MAZstdBlockDesc b = blocks[bidx];
        if (b.nseq == 0u || frame_fallback[blk_to_frame[bidx]]) continue;
        const uint ll_sz = 1u << (b.meta & 0xffu);
        const uint of_sz = 1u << ((b.meta >> 8) & 0xffu);
        const uint ml_sz = 1u << ((b.meta >> 16) & 0xffu);
        const uint of_rel = b.of_ml_rel & 0xffffu;
        const uint ml_rel = b.of_ml_rel >> 16;
        device const uint* src_ll = fse_buf + b.fse_off;
        device const uint* src_of = src_ll + of_rel;
        device const uint* src_ml = src_ll + ml_rel;
        const uint dst_base = slot * MA_ZSTD_SRAM_PER_BLK;
        for (uint i = tid; i < ll_sz; i += MA_GPU_THREADS) tg_fse[dst_base + i] = src_ll[i];
        for (uint i = tid; i < of_sz; i += MA_GPU_THREADS) tg_fse[dst_base + 512u + i] = src_of[i];
        for (uint i = tid; i < ml_sz; i += MA_GPU_THREADS) tg_fse[dst_base + 768u + i] = src_ml[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane != 0u || simd >= MA_ZSTD_SRAM_BLKS_PER_TG) return;
    const uint idx = base_idx + simd;
    if (idx >= params.active_count) return;
    const uint bidx = active_blocks[idx];
    const MAZstdBlockDesc b = blocks[bidx];
    if (b.nseq == 0u || frame_fallback[blk_to_frame[bidx]]) return;

    const uint ll_log = b.meta & 0xffu;
    const uint of_log = (b.meta >> 8) & 0xffu;
    const uint ml_log = (b.meta >> 16) & 0xffu;
    threadgroup const uint* ll_tbl = tg_fse + simd * MA_ZSTD_SRAM_PER_BLK;
    threadgroup const uint* of_tbl = ll_tbl + 512u;
    threadgroup const uint* ml_tbl = ll_tbl + 768u;
    device uint2* dst = seq_out + seq_offsets[bidx];

    MAWordRevBits rb;
    if (!rb.init(src_buf + b.seq_off, b.seq_len)) {
        frame_fallback[blk_to_frame[bidx]] = 1u;
        return;
    }
    uint ll_st = rb.read(ll_log);
    uint of_st = rb.read(of_log);
    uint ml_st = rb.read(ml_log);

    bool bad = false;
    const uint nseq = b.nseq;
    uint s = 0u;
    for (; s + 4u < nseq; s += 4u) {
        uint2 out4[4];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint of_e = of_tbl[of_st];
            const uint ml_e = ml_tbl[ml_st];
            const uint ll_e = ll_tbl[ll_st];
            rb.refill();
            const uint of_eb = of_e >> 19;
            const uint of_raw = (1u << of_eb) + rb.read31(of_eb);
            rb.refill();
            uint r_ml, r_ll;
            rb.read_pair_u16(ml_e >> 19, ll_e >> 19, r_ml, r_ll);
            const uint ml_sym = ml_e & 63u;
            const uint ll_sym = ll_e & 63u;
            const uint ml = ((ml_sym < 32u) ? (ml_sym + 3u) : MA_ZSTD_ML_BASE[ml_sym]) + r_ml;
            const uint ll = ((ll_sym < 16u) ? ll_sym : MA_ZSTD_LL_BASE[ll_sym]) + r_ll;
            if (ll > 0xffffu || ml > 0xffffu) bad = true;
            out4[k] = uint2(of_raw, (ll & 0xffffu) | (ml << 16));
            rb.refill();
            uint n_ll, n_ml, n_of;
            rb.read_triple_fse((ll_e >> 6) & 15u, (ml_e >> 6) & 15u, (of_e >> 6) & 15u, n_ll, n_ml, n_of);
            ll_st = ((ll_e >> 10) & 511u) + n_ll;
            ml_st = ((ml_e >> 10) & 511u) + n_ml;
            of_st = ((of_e >> 10) & 511u) + n_of;
        }
        dst[s] = out4[0]; dst[s + 1u] = out4[1]; dst[s + 2u] = out4[2]; dst[s + 3u] = out4[3];
    }
    for (; s < nseq; ++s) {
        const uint of_e = of_tbl[of_st];
        const uint ml_e = ml_tbl[ml_st];
        const uint ll_e = ll_tbl[ll_st];
        rb.refill();
        const uint of_eb = of_e >> 19;
        const uint of_raw = (1u << of_eb) + rb.read31(of_eb);
        rb.refill();
        uint r_ml, r_ll;
        rb.read_pair_u16(ml_e >> 19, ll_e >> 19, r_ml, r_ll);
        const uint ml = MA_ZSTD_ML_BASE[ml_e & 63u] + r_ml;
        const uint ll = MA_ZSTD_LL_BASE[ll_e & 63u] + r_ll;
        if (ll > 0xffffu || ml > 0xffffu) bad = true;
        dst[s] = uint2(of_raw, (ll & 0xffffu) | (ml << 16));
        if (s + 1u < nseq) {
            rb.refill();
            uint n_ll, n_ml, n_of;
            rb.read_triple_fse((ll_e >> 6) & 15u, (ml_e >> 6) & 15u, (of_e >> 6) & 15u, n_ll, n_ml, n_of);
            ll_st = ((ll_e >> 10) & 511u) + n_ll;
            ml_st = ((ml_e >> 10) & 511u) + n_ml;
            of_st = ((of_e >> 10) & 511u) + n_of;
        }
    }
    if (bad) frame_fallback[blk_to_frame[bidx]] = 1u;
}

// Shared helper to resolve 32-lane repeat offsets using O(1) ballot fast path.
inline uint ma_resolve_offsets_32(uint of_raw, uint ll, bool active, uint count, uint lane,
                                  thread uint& rep1, thread uint& rep2, thread uint& rep3) {
    const uint off = of_raw - 3u;
    const bool is_explicit = (!active) || (of_raw > 3u);
    if (simd_all(is_explicit)) {
        if (count >= 3u) {
            rep1 = simd_broadcast(off, count - 1u);
            rep2 = simd_broadcast(off, count - 2u);
            rep3 = simd_broadcast(off, count - 3u);
        } else if (count == 2u) {
            rep3 = rep1;
            rep2 = simd_broadcast(off, 0u);
            rep1 = simd_broadcast(off, 1u);
        } else if (count == 1u) {
            rep3 = rep2; rep2 = rep1;
            rep1 = simd_broadcast(off, 0u);
        }
        return off;
    }
    const bool is_rep1_only = is_explicit || (of_raw == 1u && ll != 0u);
    if (simd_all(is_rep1_only)) {
        const uint exp_mask = uint(simd_vote::vote_t(simd_ballot(active && (of_raw > 3u))));
        const uint before_mask = exp_mask & ((1u << lane) - 1u);
        const uint src_lane = before_mask ? (31u - clz(before_mask)) : 0u;
        const uint prev_exp = simd_shuffle(off, src_lane);
        uint my_off = (active && of_raw == 1u) ? (before_mask ? prev_exp : rep1) : off;
        uint m = exp_mask;
        if (m) {
            const uint l1 = 31u - clz(m); m &= ~(1u << l1);
            const uint v1 = simd_shuffle(off, l1);
            if (m) {
                const uint l2 = 31u - clz(m); m &= ~(1u << l2);
                const uint v2 = simd_shuffle(off, l2);
                if (m) {
                    const uint l3 = 31u - clz(m);
                    rep3 = simd_shuffle(off, l3);
                } else {
                    rep3 = rep1;
                }
                rep2 = v2; rep1 = v1;
            } else {
                rep3 = rep2; rep2 = rep1; rep1 = v1;
            }
        }
        return my_off;
    }
    // Sparse-bitmask repeat-offset resolver: skips all `of_raw == 1 && ll != 0` lanes in O(1),
    // stepping only over lanes that mutate (r1, r2, r3)!
    const bool stays_r1 = (!active) || (of_raw == 1u && ll != 0u);
    const uint mut_mask = uint(simd_vote::vote_t(simd_ballot(!stays_r1)));
    uint my_off = rep1;
    uint r1 = rep1, r2 = rep2, r3 = rep3;
    uint cur = mut_mask;
    while (cur != 0u) {
        const uint k = ctz(cur);
        cur &= cur - 1u;
        const uint kofr = simd_broadcast(of_raw, k);
        const uint kll = simd_broadcast(ll, k);
        uint resolved;
        if (kofr > 3u) {
            resolved = kofr - 3u;
            r3 = r2; r2 = r1; r1 = resolved;
        } else {
            const uint idx = kofr - (kll == 0u ? 0u : 1u);
            if (idx == 0u) resolved = r1;
            else if (idx == 1u) { resolved = r2; r2 = r1; r1 = resolved; }
            else if (idx == 2u) { resolved = r3; r3 = r2; r2 = r1; r1 = resolved; }
            else { resolved = r1 - 1u; r3 = r2; r2 = r1; r1 = resolved; }
        }
        if (lane == k) my_off = resolved;
    }
    const uint before = mut_mask & ((1u << lane) - 1u);
    const uint src_lane = before ? (31u - clz(before)) : 0u;
    const uint shuf_off = simd_shuffle(my_off, src_lane);
    if (active && of_raw == 1u && ll != 0u) {
        my_off = before ? shuf_off : rep1;
    }
    rep1 = r1; rep2 = r2; rep3 = r3;
    return my_off;
}

inline void ma_copy_seq_fast(device uchar* dst, device const uchar* lp,
                             uint ll, uint ml, uint my_off) {
    if (((ulong(dst) & 7ul) == 0ul) && (ll + ml == 8u) && ll <= 7u && my_off >= 8u) {
        const ulong lv = ma_load64_ua(lp);
        const ulong mv = ma_load64_ua(dst + ll - my_off);
        const ulong mask = (1ul << (ll * 8u)) - 1ul;
        *((device ulong*)dst) = (lv & mask) | (mv << (ll * 8u));
        return;
    }
    uint i = 0u;
    if (((ulong(dst) & 7ul) == 0ul) && ll >= 8u) {
        for (; i + 8u <= ll; i += 8u)
            *((device ulong*)(dst + i)) = ma_load64_ua(lp + i);
    }
    for (; i < ll; ++i) dst[i] = lp[i];
    device uchar* md = dst + ll;
    device const uchar* mp = md - my_off;
    uint j = 0u;
    if (my_off >= 8u && ((ulong(md) & 7ul) == 0ul) && ml >= 8u) {
        for (; j + 8u <= ml; j += 8u)
            *((device ulong*)(md + j)) = ma_load64_ua(mp + j);
    }
    for (; j < ml; ++j) md[j] = mp[j];
}

// Helper to execute 32 lanes of (lit, match) copies with race-free parallel, TG-SRAM & wavefront paths.
inline void ma_exec_chunk_32(device uchar* out_base, device const uchar* lit_base,
                             threadgroup ulong* tg_chunk_u64,
                             uint out_pos, uint lit_pos, uint chunk_out,
                             uint my_out_rel, uint my_lit_rel,
                             uint ll, uint ml, uint my_off, bool active, uint lane,
                             uint strip, thread ulong& hdr0) {
    const uint my_out = out_pos + my_out_rel;
    const uint my_lit = lit_pos + my_lit_rel;

    // Fast path: every match reads strictly before this 32-lane chunk, AND past strip header.
    const bool past_strip = (!active) || (strip == 0u) || (my_out >= 8u && (my_out + ll - my_off) >= 8u);
    const bool no_dep_word = (!active) || (my_off >= my_out_rel + 8u);
    const bool aligned8 = (!active) || (((my_out & 7u) == 0u) && (ll + ml == 8u) && ll <= 7u);

    if (simd_all(past_strip && no_dep_word && aligned8)) {
        if (active) {
            const ulong lv = ma_load64_ua(lit_base + my_lit);
            const ulong mv = ma_load64_ua(out_base + (my_out - strip) + ll - my_off);
            const ulong mask = (1ul << (ll * 8u)) - 1ul;
            *((device ulong*)(out_base + (my_out - strip))) = (lv & mask) | (mv << (ll * 8u));
        }
        return;
    }

    // O(log 32) register-only pointer-jumping path for 8-byte aligned int64 columns
    // (ps_supplycost, ps_suppkey, l_extendedprice, l_partkey, l_suppkey, o_custkey, o_totalprice):
    // every active lane writes 1 aligned 64-bit word (ll + ml == 8) with any multiple-of-8 offset!
    // Resolves all intra-chunk dependencies in <= 5 register simd_shuffles -> 1 coalesced 256B write!
    const bool aligned8_mul8 = (!active) || (ll <= 7u && (ll + ml) == 8u && my_off >= 8u && ((my_off & 7u) == 0u));
    const bool past_strip_w = (!active) || (strip == 0u) || (my_out >= my_off + strip);
    if (out_pos >= strip + 8u && ((out_pos & 7u) == 0u) && simd_all(aligned8_mul8 && past_strip_w)) {
        uint2 w_val = uint2(0u, 0u);
        uint2 w_msk = uint2(0xffffffffu, 0xffffffffu);
        uint dep = lane;
        if (active) {
            const ulong lv = ma_load64_ua(lit_base + my_lit);
            const ulong lm = (ll == 0u) ? 0ul : ((1ul << (ll * 8u)) - 1ul);
            const uint k = my_off >> 3;
            if (k > lane) {
                const ulong sv = *((device const ulong*)(out_base + (my_out - strip) - my_off));
                const ulong full = (lv & lm) | (sv & ~lm);
                w_val = uint2(uint(full), uint(full >> 32));
                w_msk = uint2(0xffffffffu, 0xffffffffu);
                dep = lane;
            } else {
                const ulong part = lv & lm;
                w_val = uint2(uint(part), uint(part >> 32));
                w_msk = uint2(uint(lm), uint(lm >> 32));
                dep = lane - k;
            }
        }
        #pragma clang loop unroll(full)
        for (uint step = 0u; step < 5u; ++step) {
            if (simd_all((w_msk.x & w_msk.y) == 0xffffffffu)) break;
            const uint2 sv = uint2(simd_shuffle(w_val.x, dep), simd_shuffle(w_val.y, dep));
            const uint2 sm = uint2(simd_shuffle(w_msk.x, dep), simd_shuffle(w_msk.y, dep));
            const uint sd = simd_shuffle(dep, dep);
            w_val |= (sv & ~w_msk);
            w_msk |= sm;
            dep = sd;
        }
        if (active) {
            *((device ulong*)(out_base + (my_out - strip))) = ulong(w_val.x) | (ulong(w_val.y) << 32);
        }
        return;
    }

    // O(1) SIMD-ballot parallel prefix path for monotonic/repeated 8-byte int64 columns
    // (l_orderkey, o_orderkey, ps_partkey): my_off == 8, 8-byte aligned, ll <= 8, (ll+ml) % 8 == 0!
    // Every lane inherits upper bytes [ll..7] from the most recent lane that wrote each byte,
    // then writes (ll+ml)/8 aligned 64-bit words in parallel with ZERO wavefront barriers!
    const bool rle8_ok = (!active) || (my_off == 8u && ll <= 8u && (ll + ml) >= 8u && (((ll + ml) & 7u) == 0u));
    if (out_pos >= strip + 8u && ((out_pos & 7u) == 0u) && simd_all(rle8_ok)) {
        const ulong w_prev = *((device const ulong*)(out_base + (out_pos - strip - 8u)));
        ulong my_lit_w = 0ul;
        if (active) {
            device const uchar* lp = lit_base + my_lit;
            for (uint b = 0u; b < ll; ++b) my_lit_w |= ulong(lp[b]) << (b * 8u);
        }
        const uint up_mask = (lane == 31u) ? 0xffffffffu : ((1u << (lane + 1u)) - 1u);
        ulong w_out = 0ul;
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 8u; ++b) {
            const uint my_b = uint((my_lit_w >> (b * 8u)) & 0xfful);
            const uint mask_b = uint(simd_vote::vote_t(simd_ballot(active && (b < ll)))) & up_mask;
            const uint src_lane = mask_b ? (31u - clz(mask_b)) : 0u;
            const uint shuf_b = simd_shuffle(my_b, src_lane);
            const uint final_b = mask_b ? shuf_b : uint((w_prev >> (b * 8u)) & 0xfful);
            w_out |= ulong(final_b) << (b * 8u);
        }
        if (active) {
            device ulong* dst64 = (device ulong*)(out_base + (my_out - strip));
            const uint nwords = (ll + ml) >> 3;
            for (uint w = 0u; w < nwords; ++w) dst64[w] = w_out;
        }
        return;
    }

    // Fast TG-SRAM coalesced chunk staging (<= 512B chunk): handles intra-chunk wavefront
    // dependencies in 4-cycle threadgroup SRAM with ZERO mem_device L1 flushes, then emits one
    // 100% coalesced 64-bit aligned write (or coalesced byte flush if unaligned) to device memory!
    const bool past_strip_tg = (!active) || (strip == 0u) || (my_out + ll >= my_off + strip);
    if (chunk_out > 0u && chunk_out <= 512u && out_pos >= strip + 8u && simd_all(past_strip_tg)) {
        threadgroup uchar* tg = (threadgroup uchar*)tg_chunk_u64;
        const uint match_rel = my_out_rel + ll;
        const bool ext_match = (!active) || (my_off >= match_rel + ml);
        if (active) {
            device const uchar* lp = lit_base + my_lit;
            for (uint i = 0u; i < ll; ++i) tg[my_out_rel + i] = lp[i];
            if (ext_match) {
                device const uchar* mp = out_base + (my_out - strip) + ll - my_off;
                if (ml <= 8u) {
                    const ulong mv = ma_load64_ua(mp);
                    for (uint j = 0u; j < ml; ++j) tg[match_rel + j] = uchar((mv >> (j * 8u)) & 0xfful);
                } else {
                    for (uint j = 0u; j < ml; ++j) tg[match_rel + j] = mp[j];
                }
            }
        }
        bool done = ext_match;
        uint done_mask = uint(simd_vote::vote_t(simd_ballot(done)));
        if (done_mask != 0xffffffffu) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            while (done_mask != 0xffffffffu) {
                const uint first_undone = ctz(~done_mask);
                const uint first_undone_match = simd_broadcast(match_rel, first_undone);
                const bool ready = (!done) &&
                    ((lane == first_undone) ||
                     (my_off >= ml && (match_rel + ml <= my_off + first_undone_match)));
                if (ready) {
                    if (match_rel >= my_off) {
                        const uint src_rel = match_rel - my_off;
                        for (uint j = 0u; j < ml; ++j) tg[match_rel + j] = tg[src_rel + j];
                    } else {
                        const int base_off = int(out_pos - strip);
                        for (uint j = 0u; j < ml; ++j) {
                            const int rel = int(match_rel + j) - int(my_off);
                            tg[match_rel + j] = (rel < 0) ? out_base[base_off + rel] : tg[uint(rel)];
                        }
                    }
                    done = true;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                done_mask = uint(simd_vote::vote_t(simd_ballot(done)));
            }
        } else {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        device uchar* dst_base = out_base + (out_pos - strip);
        if ((out_pos & 7u) == 0u) {
            const uint nwords = chunk_out >> 3;
            device ulong* dst64 = (device ulong*)dst_base;
            for (uint w = lane; w < nwords; w += 32u) dst64[w] = tg_chunk_u64[w];
            const uint tail = nwords << 3;
            if (tail + lane < chunk_out) dst_base[tail + lane] = tg[tail + lane];
        } else {
            for (uint i = lane; i < chunk_out; i += 32u) dst_base[i] = tg[i];
        }
        return;
    }

    const bool no_dep_general = (!active) || (my_off >= my_out_rel + ll + ml);
    if (simd_all(no_dep_general && past_strip)) {
        if (active) {
            ma_copy_seq_fast(out_base + (my_out - strip), lit_base + my_lit, ll, ml, my_off);
        }
        return;
    }

    // Wavefront dependency loop (also handles strip header bytes < 8 cleanly via lane-ordered update!)
    bool done = !active;
    uint done_mask = uint(simd_vote::vote_t(simd_ballot(done)));
    const bool touches_strip = (strip == 8u) && (out_pos < 8u);
    while (done_mask != 0xffffffffu) {
        const uint first_undone = ctz(~done_mask);
        const uint first_undone_out = simd_broadcast(my_out_rel, first_undone);
        bool ready = false;
        if (!done) {
            if (lane == first_undone) {
                ready = true;
            } else if (!touches_strip && ((my_off >= my_out_rel + ll + ml) ||
                       ((my_out_rel + ll + ml - my_off) <= first_undone_out))) {
                ready = true;
            }
        }
        if (ready) {
            device const uchar* lp = lit_base + my_lit;
            const bool lane_past_strip = (strip == 0u) || (my_out >= 8u && (my_out + ll) >= (my_off + 8u));
            if (lane_past_strip) {
                ma_copy_seq_fast(out_base + (my_out - strip), lp, ll, ml, my_off);
            } else {
                for (uint i = 0; i < ll; ++i)
                    ma_write_frame_byte(out_base, hdr0, strip, my_out + i, lp[i]);
                for (uint i = 0; i < ml; ++i) {
                    const uint dst_p = my_out + ll + i;
                    const uchar v = ma_read_frame_byte(out_base, hdr0, strip, dst_p - my_off);
                    ma_write_frame_byte(out_base, hdr0, strip, dst_p, v);
                }
            }
            done = true;
        }
        if (touches_strip) {
            // Broadcast updated hdr0 from first_undone lane to all lanes in this SIMDgroup.
            hdr0 = ulong(simd_broadcast(uint(hdr0), first_undone)) |
                   (ulong(simd_broadcast(uint(hdr0 >> 32), first_undone)) << 32);
        }
        simdgroup_barrier(mem_flags::mem_device);
        done_mask = uint(simd_vote::vote_t(simd_ballot(done)));
    }
}

// Stage 2 (Packed 32-bit): dynamic SIMDgroups/TG (encoded in strip_bytes>>8; 0 -> 8).
kernel void ma_zstd_s2_packed(constant MAZstdS2Params& params [[buffer(0)]],
                              device const uchar* src_buf [[buffer(1)]],
                              device const uchar* lit_buf [[buffer(2)]],
                              device const MAZstdBlockDesc* blocks [[buffer(3)]],
                              device const uint* seq_offsets [[buffer(4)]],
                              device const uint* seq_in [[buffer(5)]],
                              device const MAZstdFrameDesc* frames [[buffer(6)]],
                              device const uchar* frame_fallback [[buffer(7)]],
                              device ulong* hdr_out [[buffer(8)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint simd_id [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup ulong tg_chunks[MA_GPU_SIMD_GROUPS][64];
    const uint fptg = (params.strip_bytes >> 8) ? (params.strip_bytes >> 8) : MA_GPU_SIMD_GROUPS;
    if (simd_id >= fptg) return;
    threadgroup ulong* my_tg_chunk = &tg_chunks[simd_id][0];
    const uint fid = group * fptg + simd_id;
    if (fid >= params.frame_count || frame_fallback[fid]) return;

    const MAZstdFrameDesc fr = frames[fid];
    device uchar* out_base = fr.dst_ptr;
    const uint strip = params.strip_bytes & 0xffu;
    uint out_pos = 0u;
    uint rep1 = 1u, rep2 = 4u, rep3 = 8u;
    ulong hdr0 = 0ul;

    for (uint bi = 0; bi < fr.block_count; ++bi) {
        const uint bidx = fr.block_start + bi;
        const MAZstdBlockDesc b = blocks[bidx];
        const uint btype = (b.meta >> 24) & 0xffu;
        if (btype == 0u) {
            device const uchar* p = src_buf + b.lit_off;
            if (strip == 8u && out_pos < 8u) {
                for (uint i = 0; i < b.lit_len && out_pos + i < 8u; ++i)
                    if (lane == 0u) ma_write_frame_byte(out_base, hdr0, strip, out_pos + i, p[i]);
                hdr0 = ulong(simd_broadcast(uint(hdr0), 0u)) | (ulong(simd_broadcast(uint(hdr0 >> 32), 0u)) << 32);
                const uint start_i = min(b.lit_len, 8u - out_pos);
                for (uint i = start_i + lane; i < b.lit_len; i += 32u)
                    out_base[out_pos + i - strip] = p[i];
            } else {
                for (uint i = lane; i < b.lit_len; i += 32u) out_base[out_pos + i - strip] = p[i];
            }
            out_pos += b.lit_len;
            continue;
        }
        if (btype == 1u) {
            const uchar v = src_buf[b.lit_off];
            if (strip == 8u && out_pos < 8u) {
                for (uint i = 0; i < b.lit_len && out_pos + i < 8u; ++i)
                    if (lane == 0u) ma_write_frame_byte(out_base, hdr0, strip, out_pos + i, v);
                hdr0 = ulong(simd_broadcast(uint(hdr0), 0u)) | (ulong(simd_broadcast(uint(hdr0 >> 32), 0u)) << 32);
                const uint start_i = min(b.lit_len, 8u - out_pos);
                for (uint i = start_i + lane; i < b.lit_len; i += 32u)
                    out_base[out_pos + i - strip] = v;
            } else {
                for (uint i = lane; i < b.lit_len; i += 32u) out_base[out_pos + i - strip] = v;
            }
            out_pos += b.lit_len;
            continue;
        }

        device const uchar* lit_base = (btype == 2u ? src_buf : lit_buf) + b.lit_off;
        device const uint* sq = seq_in + seq_offsets[bidx];
        const uint nseq = b.nseq;
        uint lit_pos = 0u;

        for (uint s = 0; s < nseq; s += 32u) {
            const uint count = min(32u, nseq - s);
            const bool active = (lane < count);
            const uint rec = active ? sq[s + lane] : 0u;
            const uint of_raw = active ? (rec & 0xffffffu) : 0u;
            const uint ll = active ? ((rec >> 24) & 0xfu) : 0u;
            const uint ml = active ? (((rec >> 28) & 0xfu) + 3u) : 0u;

            const uint my_lit_rel = simd_prefix_exclusive_sum(ll);
            const uint my_out_rel = simd_prefix_exclusive_sum(ll + ml);
            const uint chunk_lit = simd_broadcast(my_lit_rel + ll, 31u);
            const uint chunk_out = simd_broadcast(my_out_rel + ll + ml, 31u);

            const uint my_off = ma_resolve_offsets_32(of_raw, ll, active, count, lane, rep1, rep2, rep3);
            ma_exec_chunk_32(out_base, lit_base, my_tg_chunk, out_pos, lit_pos, chunk_out,
                             my_out_rel, my_lit_rel, ll, ml, my_off, active, lane, strip, hdr0);

            out_pos += chunk_out;
            lit_pos += chunk_lit;
        }

        const uint rem = b.lit_len - lit_pos;
        if (strip == 8u && out_pos < 8u) {
            for (uint i = 0; i < rem && out_pos + i < 8u; ++i)
                if (lane == 0u) ma_write_frame_byte(out_base, hdr0, strip, out_pos + i, lit_base[lit_pos + i]);
            hdr0 = ulong(simd_broadcast(uint(hdr0), 0u)) | (ulong(simd_broadcast(uint(hdr0 >> 32), 0u)) << 32);
            const uint start_i = min(rem, 8u - out_pos);
            for (uint i = start_i + lane; i < rem; i += 32u)
                out_base[out_pos + i - strip] = lit_base[lit_pos + i];
        } else {
            for (uint i = lane; i < rem; i += 32u)
                out_base[out_pos + i - strip] = lit_base[lit_pos + i];
        }
        out_pos += rem;
    }
    if (strip == 8u && lane == 0u) hdr_out[fid] = hdr0;
}

// Stage 2 (Wide 64-bit): dynamic SIMDgroups/TG (encoded in strip_bytes>>8; 0 -> 8) so
// low frame counts (e.g. partsupp 60..123 frames) saturate all 40 GPU cores!
kernel void ma_zstd_s2_wide(constant MAZstdS2Params& params [[buffer(0)]],
                            device const uchar* src_buf [[buffer(1)]],
                            device const uchar* lit_buf [[buffer(2)]],
                            device const MAZstdBlockDesc* blocks [[buffer(3)]],
                            device const uint* seq_offsets [[buffer(4)]],
                            device const uint2* seq_in [[buffer(5)]],
                            device const MAZstdFrameDesc* frames [[buffer(6)]],
                            device const uchar* frame_fallback [[buffer(7)]],
                            device ulong* hdr_out [[buffer(8)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint simd_id [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup ulong tg_chunks[MA_GPU_SIMD_GROUPS][64];
    const uint fptg = (params.strip_bytes >> 8) ? (params.strip_bytes >> 8) : MA_GPU_SIMD_GROUPS;
    if (simd_id >= fptg) return;
    threadgroup ulong* my_tg_chunk = &tg_chunks[simd_id][0];
    const uint fid = group * fptg + simd_id;
    if (fid >= params.frame_count || frame_fallback[fid]) return;

    const MAZstdFrameDesc fr = frames[fid];
    device uchar* out_base = fr.dst_ptr;
    const uint strip = params.strip_bytes & 0xffu;
    uint out_pos = 0u;
    uint rep1 = 1u, rep2 = 4u, rep3 = 8u;
    ulong hdr0 = 0ul;

    for (uint bi = 0; bi < fr.block_count; ++bi) {
        const uint bidx = fr.block_start + bi;
        const MAZstdBlockDesc b = blocks[bidx];
        const uint btype = (b.meta >> 24) & 0xffu;
        if (btype == 0u) {
            device const uchar* p = src_buf + b.lit_off;
            if (strip == 8u && out_pos < 8u) {
                for (uint i = 0; i < b.lit_len && out_pos + i < 8u; ++i)
                    if (lane == 0u) ma_write_frame_byte(out_base, hdr0, strip, out_pos + i, p[i]);
                hdr0 = ulong(simd_broadcast(uint(hdr0), 0u)) | (ulong(simd_broadcast(uint(hdr0 >> 32), 0u)) << 32);
                const uint start_i = min(b.lit_len, 8u - out_pos);
                for (uint i = start_i + lane; i < b.lit_len; i += 32u)
                    out_base[out_pos + i - strip] = p[i];
            } else {
                for (uint i = lane; i < b.lit_len; i += 32u) out_base[out_pos + i - strip] = p[i];
            }
            out_pos += b.lit_len;
            continue;
        }
        if (btype == 1u) {
            const uchar v = src_buf[b.lit_off];
            if (strip == 8u && out_pos < 8u) {
                for (uint i = 0; i < b.lit_len && out_pos + i < 8u; ++i)
                    if (lane == 0u) ma_write_frame_byte(out_base, hdr0, strip, out_pos + i, v);
                hdr0 = ulong(simd_broadcast(uint(hdr0), 0u)) | (ulong(simd_broadcast(uint(hdr0 >> 32), 0u)) << 32);
                const uint start_i = min(b.lit_len, 8u - out_pos);
                for (uint i = start_i + lane; i < b.lit_len; i += 32u)
                    out_base[out_pos + i - strip] = v;
            } else {
                for (uint i = lane; i < b.lit_len; i += 32u) out_base[out_pos + i - strip] = v;
            }
            out_pos += b.lit_len;
            continue;
        }

        device const uchar* lit_base = (btype == 2u ? src_buf : lit_buf) + b.lit_off;
        device const uint2* sq = seq_in + seq_offsets[bidx];
        const uint nseq = b.nseq;
        uint lit_pos = 0u;

        for (uint s = 0; s < nseq; s += 32u) {
            const uint count = min(32u, nseq - s);
            const bool active = (lane < count);
            const uint2 rec = active ? sq[s + lane] : uint2(0u, 0u);
            const uint of_raw = active ? rec.x : 0u;
            const uint ll = active ? (rec.y & 0xffffu) : 0u;
            const uint ml = active ? (rec.y >> 16) : 0u;

            const uint my_lit_rel = simd_prefix_exclusive_sum(ll);
            const uint my_out_rel = simd_prefix_exclusive_sum(ll + ml);
            const uint chunk_lit = simd_broadcast(my_lit_rel + ll, 31u);
            const uint chunk_out = simd_broadcast(my_out_rel + ll + ml, 31u);

            const uint my_off = ma_resolve_offsets_32(of_raw, ll, active, count, lane, rep1, rep2, rep3);
            ma_exec_chunk_32(out_base, lit_base, my_tg_chunk, out_pos, lit_pos, chunk_out,
                             my_out_rel, my_lit_rel, ll, ml, my_off, active, lane, strip, hdr0);

            out_pos += chunk_out;
            lit_pos += chunk_lit;
        }

        const uint rem = b.lit_len - lit_pos;
        if (strip == 8u && out_pos < 8u) {
            for (uint i = 0; i < rem && out_pos + i < 8u; ++i)
                if (lane == 0u) ma_write_frame_byte(out_base, hdr0, strip, out_pos + i, lit_base[lit_pos + i]);
            hdr0 = ulong(simd_broadcast(uint(hdr0), 0u)) | (ulong(simd_broadcast(uint(hdr0 >> 32), 0u)) << 32);
            const uint start_i = min(rem, 8u - out_pos);
            for (uint i = start_i + lane; i < rem; i += 32u)
                out_base[out_pos + i - strip] = lit_base[lit_pos + i];
        } else {
            for (uint i = lane; i < rem; i += 32u)
                out_base[out_pos + i - strip] = lit_base[lit_pos + i];
        }
        out_pos += rem;
    }
    if (strip == 8u && lane == 0u) hdr_out[fid] = hdr0;
}
