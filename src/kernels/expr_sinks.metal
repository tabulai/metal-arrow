// Wave 3C S3: 4 Precompiled Bytecode Fused Sinks (34 kernels total).
//   1. ma_expr_filter_project_scatter  (5 variants,   288 B static TG)
//   2. ma_expr_global_agg              (5 variants,   128 B static TG, 32-bit SIMD only)
//   3. ma_expr_group_{hll_sketch,dense,hash_multi} (3+5+5 = 13 variants, <= 8,228 B static TG)
//   4. ma_star_expr_{build_dense,dense,sparse}     (1+5+5 = 11 variants, <= 8,228 B static TG)
// Apple7+ safe: 32-bit atomic_uint and 32-bit simd_* only. Exact IEEE FP (-fno-fast-math -ffp-contract=off).
#include "project_eval.h"

// ---- Shared low-level helpers -----------------------------------------------

static inline uint ma_sink_mix32(uint x) {
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    x ^= x >> 16;
    return x;
}

static inline ulong ma_sink_mix64(ulong key) {
    key = (key ^ (key >> 33)) * 0xff51afd7ed558ccdUL;
    key = (key ^ (key >> 33)) * 0xc4ceb9fe1a85ec53UL;
    return key ^ (key >> 33);
}

static inline void ma_sink_hll_record(device atomic_uint* hll, ulong key) {
    const ulong h = ma_sink_mix64(key);
    const uint reg = uint(h & (MA_EXPR_HLL_REGS - 1u));
    const ulong rem = h >> 10;
    const uint rho = (rem == 0ul) ? 55u : (uint(clz(rem)) - 9u);
    if (rho > atomic_load_explicit(&hll[reg], memory_order_relaxed)) {
        atomic_fetch_max_explicit(&hll[reg], rho, memory_order_relaxed);
    }
}

template <typename Ptr>
static inline void ma_sink_guard_max(Ptr cell, uint val) {
    if (val > atomic_load_explicit(cell, memory_order_relaxed)) {
        atomic_fetch_max_explicit(cell, val, memory_order_relaxed);
    }
}

template <typename Ptr>
static inline void ma_sink_set_mask_bit(Ptr mask_cell, uint bit) {
    if ((atomic_load_explicit(mask_cell, memory_order_relaxed) & bit) == 0u) {
        atomic_fetch_or_explicit(mask_cell, bit, memory_order_relaxed);
    }
}

template <typename Ptr>
static inline void ma_sink_add_u96(Ptr low, Ptr mid, Ptr high, uint a, uint b, uint c) {
    const uint carry = (a != 0u) && (atomic_fetch_add_explicit(low, a, memory_order_relaxed) > ~a);
    const uint middle = b + carry;
    c += uint(middle < b);
    if (middle != 0u && atomic_fetch_add_explicit(mid, middle, memory_order_relaxed) > ~middle) ++c;
    if (c != 0u) atomic_fetch_add_explicit(high, c, memory_order_relaxed);
}

template <typename Ptr>
static inline void ma_sink_add_u64(Ptr low, Ptr high, uint a, uint b) {
    const uint carry = (a != 0u) && (atomic_fetch_add_explicit(low, a, memory_order_relaxed) > ~a);
    const uint hi = b + carry;
    if (hi != 0u) atomic_fetch_add_explicit(high, hi, memory_order_relaxed);
}

static inline uint ma_sink_claim_owner(device atomic_uint* word_ptr, uint desired) {
    uint current = atomic_load_explicit(word_ptr, memory_order_relaxed);
    while (current == 0u) {
        if (atomic_compare_exchange_weak_explicit(word_ptr, &current, desired,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            return desired;
        }
    }
    return current;
}

static inline ulong ma_sink_shuffle_down_u64(ulong val, ushort delta) {
    uint2 h = as_type<uint2>(val);
    h.x = simd_shuffle_down(h.x, delta);
    h.y = simd_shuffle_down(h.y, delta);
    return as_type<ulong>(h);
}

static inline bool ma_sink_f32_nan(uint b) { return (b & 0x7fffffffu) > 0x7f800000u; }
static inline bool ma_sink_f64_nan(ulong b) { return (b & 0x7ffffffffffffffful) > 0x7ff0000000000000ul; }
static inline bool ma_sink_is_w8(uint pt) {
    return pt == MA_PTYPE_I64 || pt == MA_PTYPE_U64 || pt == MA_PTYPE_F64;
}

static inline uint ma_sink_ord32(ulong val, uint pt) {
    if (pt == MA_PTYPE_F32) {
        const uint b = uint(val);
        return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
    }
    if (pt >= MA_PTYPE_I8 && pt <= MA_PTYPE_I32) {
        return uint(int(as_type<long>(val))) ^ 0x80000000u;
    }
    return uint(val);
}

static inline ulong ma_sink_ord64(ulong val, uint pt) {
    if (pt == MA_PTYPE_F64) {
        return (val & 0x8000000000000000ul) ? ~val : (val ^ 0x8000000000000000ul);
    }
    if (pt == MA_PTYPE_I64) {
        return val ^ 0x8000000000000000ul;
    }
    return val;
}

static inline bool ma_sink_read_key(device const MAChunk* chunks, uint count, uint pt, uint row, thread ulong& out) {
    if (!count) return false;
    device const MAChunk& chunk = chunks[count == 1u ? 0u : ma_find(chunks, count, ulong(row))];
    const ulong local = ulong(row) - chunk.first;
    if (chunk.validity && !ma_bit(chunk.validity, local)) return false;
    out = ma_proj_load_reg(chunk, local, pt);
    return true;
}

static inline ulong ma_sink_load_key_unchecked(device const MAChunk* chunks, uint count, uint pt, uint row) {
    device const MAChunk& chunk = chunks[count == 1u ? 0u : ma_find(chunks, count, ulong(row))];
    return ma_proj_load_reg(chunk, ulong(row) - chunk.first, pt);
}

static inline void ma_sink_flush_err_pair(uint local_div0, uint local_ovf,
                                          device atomic_uint* div0_slot,
                                          device atomic_uint* ovf_slot,
                                          ushort lane) {
    const uint md = simd_max(local_div0);
    const uint mo = simd_max(local_ovf);
    if (lane == 0u) {
        if (md != 0u) atomic_fetch_max_explicit(div0_slot, md, memory_order_relaxed);
        if (mo != 0u) atomic_fetch_max_explicit(ovf_slot, mo, memory_order_relaxed);
    }
}

static inline void ma_sink_accum_err(ushort err_tok, uint row, thread uint& local_div0, thread uint& local_ovf) {
    const uint inv = ~row;
    if ((err_tok & 1u) == 0u) local_div0 = max(local_div0, inv);
    else local_ovf = max(local_ovf, inv);
}

// =============================================================================
// Sink (a): ma_expr_filter_project_scatter (5 kernels, 288 B static TG)
// =============================================================================
// Each 256-thread threadgroup owns 8 consecutive 32-row input words (256 rows),
// compacts surviving local offsets into `tg_off[256]`, then evaluates the SSA
// bytecode only on contiguous active SIMD groups (`tid < tg_total`) with
// coalesced writes. All 256 lanes stay alive across threadgroup barriers.

static inline void ma_fp_scatter_bitmap_contig(device uchar* dst_bytes, uint grp_out_base, uint grp_cnt,
                                               uint packed, ushort lane) {
    if (lane == 0u && grp_cnt != 0u && packed != 0u) {
        device atomic_uint* dst = (device atomic_uint*)dst_bytes;
        const ulong dst_word = ulong(grp_out_base) >> 5;
        const uint shift = grp_out_base & 31u;
        const uint low = packed << shift;
        if (low != 0u) atomic_fetch_or_explicit(dst + dst_word, low, memory_order_relaxed);
        if (shift != 0u && grp_cnt > (32u - shift)) {
            const uint high = packed >> (32u - shift);
            if (high != 0u) atomic_fetch_or_explicit(dst + dst_word + 1ul, high, memory_order_relaxed);
        }
    }
}

template <typename RegFile, bool TrackErr>
static inline void ma_expr_filter_project_scatter_impl(constant MAExprFilterProjectParams& p,
                                                       device const MAChunk* all_chunks,
                                                       device const uint* words,
                                                       device const uint* pos,
                                                       device const uchar* mask_validity,
                                                       device atomic_uint* status_words,
                                                       threadgroup uint* partials,
                                                       threadgroup uchar* tg_off,
                                                       uint tgid,
                                                       uint tid,
                                                       ushort lane,
                                                       ushort group) {
    const uint w0 = tgid * MA_GPU_SIMD_GROUPS;
    const uint w = w0 + uint(group);
    const uint mask = (w < p.num_words) ? words[w] : 0u;
    const bool keep = ((mask >> lane) & 1u) != 0u;
    const uint sel_in_word = popcount(mask);
    const uint local_rank = popcount(mask & ((1u << lane) - 1u));

    if (lane == 0u) partials[group] = sel_in_word;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint grp_excl = 0u;
    uint tg_total = 0u;
    for (uint g = 0u; g < MA_GPU_SIMD_GROUPS; ++g) {
        const uint c = partials[g];
        if (g < uint(group)) grp_excl += c;
        tg_total += c;
    }
    if (tg_total == 0u) return;

    if (keep) tg_off[grp_excl + local_rank] = uchar(uint(group) * MA_GPU_SIMD_WIDTH + uint(lane));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lin = uint(group) * MA_GPU_SIMD_WIDTH + uint(lane);
    const bool active = lin < tg_total;
    const ulong row = active ? (ulong(w0) * 32ul + ulong(tg_off[lin])) : 0ul;
    const uint tg_out_base = (w0 < p.num_words) ? pos[w0] : 0u;
    const ulong out_row = ulong(tg_out_base) + ulong(lin);
    const uint grp_start = uint(group) * MA_GPU_SIMD_WIDTH;
    const uint grp_out_base = tg_out_base + grp_start;
    const uint grp_cnt = (tg_total > grp_start) ? min(uint(MA_GPU_SIMD_WIDTH), tg_total - grp_start) : 0u;

    const bool emit_nulls = (p.flags & MA_FP_FLAG_EMIT_NULLS) != 0u;
    const bool has_mval = (p.flags & MA_FP_FLAG_HAS_MASK_VALIDITY) != 0u;
    const bool eval_nonstrict = (p.flags & MA_FP_FLAG_EVAL_NONSTRICT_ON_NULL) != 0u;
    const bool check_only = (p.flags & MA_FP_FLAG_CHECK_ONLY) != 0u;
    const uint strict_mask = p.flags >> 16;
    const bool checked = p.overflow_mode == 0u;

    const bool pred_valid = !emit_nulls || !has_mval || !active || ma_bit(mask_validity, row);
    const bool emitted_null = active && !pred_valid;

    RegFile rf;
    rf.valid = 0u;
    ushort row_err = 0xffffu;

    if (active) {
        if (!emitted_null) {
            rf.init(p.num_regs);
            ma_eval_ssa_range<RegFile, TrackErr, false, false>(row, 0ul, false, false, 0u, p.num_insts, checked,
                                                               all_chunks, p.inputs, p.insts, rf);
            if (TrackErr) {
                for (uint k = 0u; k < p.num_outputs; ++k) {
                    row_err = min(row_err, rf.get_e(p.outputs[k].src_reg));
                }
            }
        } else if (eval_nonstrict) {
            rf.init(p.num_regs);
            ma_eval_ssa_range<RegFile, TrackErr, false, true>(row, 0ul, false, true, 0u, p.num_insts, checked,
                                                              all_chunks, p.inputs, p.insts, rf);
            if (TrackErr) {
                for (uint k = 0u; k < p.num_outputs; ++k) {
                    if (((strict_mask >> k) & 1u) == 0u) {
                        row_err = min(row_err, rf.get_e(p.outputs[k].src_reg));
                    }
                }
            }
        }
    }

    if (!check_only) {
        const bool count_nulls = (p.has_status & MA_PROJECT_STATUS_NULL_CNT) != 0u;
        for (uint k = 0u; k < p.num_outputs; ++k) {
            const MAProjectOutputDesc out = p.outputs[k];
            const bool force_null = emitted_null && (((strict_mask >> k) & 1u) != 0u || !eval_nonstrict);
            const bool valid = active && !force_null && (((rf.valid >> out.src_reg) & 1u) != 0u);
            const ulong bits = valid ? rf.get_b(out.src_reg) : 0ul;

            if (out.out_type == MA_PTYPE_BOOL) {
                const uint packed = uint(ulong(simd_ballot(valid && (bits != 0ul))));
                ma_fp_scatter_bitmap_contig(out.values, grp_out_base, grp_cnt, packed, lane);
            } else if (active) {
                ma_proj_write_scalar(out.values, out_row, out.out_type, bits);
            }

            if (out.validity != nullptr) {
                const uint v_packed = uint(ulong(simd_ballot(valid)));
                uint simd_nulls = 0u;
                if (lane == 0u && grp_cnt != 0u) {
                    ma_fp_scatter_bitmap_contig(out.validity, grp_out_base, grp_cnt, v_packed, lane);
                    simd_nulls = grp_cnt - popcount(v_packed);
                }
                if (count_nulls && out.status_slot >= 5u) {
                    if (lane == 0u) partials[group] = simd_nulls;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        uint total = 0u;
                        for (uint g = 0u; g < MA_GPU_SIMD_GROUPS; ++g) total += partials[g];
                        if (total != 0u) {
                            atomic_fetch_add_explicit(&status_words[out.status_slot], total, memory_order_relaxed);
                        }
                    }
                    if (k + 1u < p.num_outputs) threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    if (TrackErr && (p.has_status & MA_PROJECT_STATUS_ERRORS) != 0u) {
        const uint inv_row = active ? ~uint(row) : 0u;
        const uint ld = (active && row_err != 0xffffu && (row_err & 1u) == 0u) ? inv_row : 0u;
        const uint lo = (active && row_err != 0xffffu && (row_err & 1u) != 0u) ? inv_row : 0u;
        ma_sink_flush_err_pair(ld, lo, &status_words[3], &status_words[4], lane);
    }
}

#define MA_DEF_FP_SCATTER(NAME, RF, ERR)                                                            \
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                               \
kernel void NAME(constant MAExprFilterProjectParams& p [[buffer(0)]],                               \
                 device const MAChunk* all_chunks [[buffer(1)]],                                    \
                 device const uint* words [[buffer(2)]],                                            \
                 device const uint* pos [[buffer(3)]],                                              \
                 device const uchar* mask_validity [[buffer(4)]],                                   \
                 device atomic_uint* status_words [[buffer(5)]],                                    \
                 uint tgid [[threadgroup_position_in_grid]],                                        \
                 uint tid [[thread_index_in_threadgroup]],                                          \
                 ushort lane [[thread_index_in_simdgroup]],                                         \
                 ushort group [[simdgroup_index_in_threadgroup]]) {                                 \
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];                                                  \
    threadgroup uchar tg_off[MA_GPU_THREADS];                                                       \
    ma_expr_filter_project_scatter_impl<RF, ERR>(p, all_chunks, words, pos, mask_validity,          \
                                                 status_words, partials, tg_off, tgid, tid, lane,   \
                                                 group);                                            \
}

MA_DEF_FP_SCATTER(ma_expr_filter_project_scatter_r4,     MARegFile4<false>, false)
MA_DEF_FP_SCATTER(ma_expr_filter_project_scatter_r4_err, MARegFile4<true>,  true)
MA_DEF_FP_SCATTER(ma_expr_filter_project_scatter_r8,     MARegFile8<false>, false)
MA_DEF_FP_SCATTER(ma_expr_filter_project_scatter_r8_err, MARegFile8<true>,  true)
MA_DEF_FP_SCATTER(ma_expr_filter_project_scatter,        MARegFile16,       true)
#undef MA_DEF_FP_SCATTER

// =============================================================================
// Sink (b): ma_expr_global_agg (5 kernels, 128 B static TG, 32-bit SIMD only)
// =============================================================================

static inline bool ma_gagg_better_minmax(ulong cand, ulong cur, uint pt, bool want_max) {
    if (ma_sink_is_w8(pt)) {
        const ulong oc = ma_sink_ord64(cand, pt);
        const ulong ob = ma_sink_ord64(cur, pt);
        return want_max ? (oc > ob) : (oc < ob);
    }
    const uint oc = ma_sink_ord32(cand, pt);
    const uint ob = ma_sink_ord32(cur, pt);
    return want_max ? (oc > ob) : (oc < ob);
}

static inline void ma_gagg_merge_pair(uint op, uint pt,
                                      thread ulong& a_lo, thread uint& a_hi, thread uint& a_cnt, thread uint& a_flg,
                                      ulong b_lo, uint b_hi, uint b_cnt, uint b_flg) {
    if (op == MA_SINK_AGG_COUNT_ALL) {
        a_lo += b_lo;
    } else if (op == MA_SINK_AGG_COUNT_VALID) {
        a_cnt += b_cnt;
    } else if (op == MA_SINK_AGG_SUM_SIGNED || op == MA_SINK_AGG_SUM_UNSIGNED ||
               op == MA_SINK_AGG_MEAN_SIGNED || op == MA_SINK_AGG_MEAN_UNSIGNED) {
        const MAWide s = ma_add(MAWide{a_lo, a_hi}, MAWide{b_lo, b_hi});
        a_lo = s.lo;
        a_hi = s.hi;
        a_cnt += b_cnt;
    } else if (op == MA_SINK_AGG_MIN || op == MA_SINK_AGG_MAX) {
        const bool want_max = (op == MA_SINK_AGG_MAX);
        a_flg |= (b_flg & 1u); // propagate has_nan
        const bool ah = (a_flg & 2u) != 0u;
        const bool bh = (b_flg & 2u) != 0u;
        if (bh && (!ah || ma_gagg_better_minmax(b_lo, a_lo, pt, want_max))) {
            a_lo = b_lo;
            a_flg |= 2u;
        }
    } else { // FIRST / LAST (a_hi = row, a_flg bit 1 = has_value)
        const bool want_last = (op == MA_SINK_AGG_LAST);
        const bool ah = (a_flg & 2u) != 0u;
        const bool bh = (b_flg & 2u) != 0u;
        if (bh && (!ah || (want_last ? (b_hi > a_hi) : (b_hi < a_hi)))) {
            a_lo = b_lo;
            a_hi = b_hi;
            a_flg |= 2u;
        }
    }
}

template <typename RegFile, bool TrackErr>
static inline void ma_expr_global_agg_impl(constant MAExprGlobalAggParams& p,
                                           device const MAChunk* all_chunks,
                                           device MAGlobalAggPartial* partials,
                                           device atomic_uint* status_words,
                                           threadgroup ulong* tg_lo,
                                           threadgroup uint* tg_hi,
                                           threadgroup uint* tg_cnt,
                                           uint gid,
                                           uint tid,
                                           uint tgid,
                                           ushort lane,
                                           ushort group) {
    ulong acc_lo[MA_SINK_MAX_AGGS];
    uint acc_hi[MA_SINK_MAX_AGGS];
    uint acc_cnt[MA_SINK_MAX_AGGS];
    uint has_val_mask = 0u;
    uint has_nan_mask = 0u;
    for (uint k = 0u; k < p.num_aggs; ++k) {
        acc_lo[k] = 0ul;
        acc_hi[k] = 0u;
        acc_cnt[k] = 0u;
    }

    const bool checked = p.overflow_mode == 0u;
    const bool track_pred_err = TrackErr && ((p.has_status & MA_SINK_STATUS_PRED_ERR) != 0u);
    const bool track_body_err = TrackErr && ((p.has_status & MA_SINK_STATUS_BODY_ERR) != 0u);
    uint local_pred_div0 = 0u, local_pred_ovf = 0u;
    uint local_body_div0 = 0u, local_body_ovf = 0u;

    const ulong stride = ulong(p.grid_groups) * MA_GPU_THREADS;
    RegFile rf;
    for (ulong row = ulong(gid); row < p.rows; row += stride) {
        rf.init(p.num_regs);
        if (p.has_pred != 0u) {
            ma_eval_ssa_range<RegFile, TrackErr, false, false>(row, 0ul, false, false, 0u, p.pred_num_insts,
                                                               checked, all_chunks, p.inputs, p.insts, rf);
            if (track_pred_err) {
                const ushort pe = rf.get_e(p.pred_reg);
                if (pe != 0xffffu) {
                    ma_sink_accum_err(pe, uint(row), local_pred_div0, local_pred_ovf);
                    continue;
                }
            }
            if (((rf.valid >> p.pred_reg) & 1u) == 0u || rf.get_b(p.pred_reg) == 0ul) continue;
        }
        if (p.total_num_insts > p.pred_num_insts) {
            ma_eval_ssa_range<RegFile, TrackErr, false, false>(row, 0ul, false, false,
                                                               p.pred_num_insts, p.total_num_insts,
                                                               checked, all_chunks, p.inputs, p.insts, rf);
        }
        if (track_body_err) {
            ushort be = 0xffffu;
            for (uint k = 0u; k < p.num_aggs; ++k) {
                const MAExprAggDesc ad = p.aggs[k];
                if (ad.op != MA_SINK_AGG_COUNT_ALL) be = min(be, rf.get_e(ad.src_reg));
            }
            if (be != 0xffffu) {
                ma_sink_accum_err(be, uint(row), local_body_div0, local_body_ovf);
                continue;
            }
        }
        for (uint k = 0u; k < p.num_aggs; ++k) {
            const MAExprAggDesc ad = p.aggs[k];
            if (ad.op == MA_SINK_AGG_COUNT_ALL) {
                ++acc_lo[k];
                continue;
            }
            if (((rf.valid >> ad.src_reg) & 1u) == 0u) continue;
            const ulong v = rf.get_b(ad.src_reg);
            const uint aflags = (ad.word_flags >> 16) & 0xffu;
            const bool skip_nan = (aflags & MA_SINK_AGG_FLAG_SKIP_NAN) != 0u;
            const bool is_nan = (ad.ptype == MA_PTYPE_F32 && ma_sink_f32_nan(uint(v))) ||
                                (ad.ptype == MA_PTYPE_F64 && ma_sink_f64_nan(v));
            if (ad.op == MA_SINK_AGG_COUNT_VALID) {
                if (skip_nan && is_nan) continue;
                ++acc_cnt[k];
            } else if (ad.op == MA_SINK_AGG_SUM_SIGNED || ad.op == MA_SINK_AGG_MEAN_SIGNED) {
                const uint sign_hi = 0u - uint(v >> 63);
                const MAWide s = ma_add(MAWide{acc_lo[k], acc_hi[k]}, MAWide{v, sign_hi});
                acc_lo[k] = s.lo;
                acc_hi[k] = s.hi;
                ++acc_cnt[k];
            } else if (ad.op == MA_SINK_AGG_SUM_UNSIGNED || ad.op == MA_SINK_AGG_MEAN_UNSIGNED) {
                const MAWide s = ma_add(MAWide{acc_lo[k], acc_hi[k]}, MAWide{v, 0u});
                acc_lo[k] = s.lo;
                acc_hi[k] = s.hi;
                ++acc_cnt[k];
            } else if (ad.op == MA_SINK_AGG_MIN || ad.op == MA_SINK_AGG_MAX) {
                if (is_nan) {
                    if (!skip_nan) has_nan_mask |= (1u << k);
                    continue;
                }
                const bool want_max = (ad.op == MA_SINK_AGG_MAX);
                const uint kbit = 1u << k;
                if ((has_val_mask & kbit) == 0u || ma_gagg_better_minmax(v, acc_lo[k], ad.ptype, want_max)) {
                    acc_lo[k] = v;
                    has_val_mask |= kbit;
                }
            } else { // FIRST / LAST
                if (skip_nan && is_nan) continue;
                const uint kbit = 1u << k;
                const uint r32 = uint(row);
                if (ad.op == MA_SINK_AGG_FIRST) {
                    if ((has_val_mask & kbit) == 0u) {
                        acc_lo[k] = v;
                        acc_hi[k] = r32;
                        has_val_mask |= kbit;
                    }
                } else {
                    acc_lo[k] = v;
                    acc_hi[k] = r32;
                    has_val_mask |= kbit;
                }
            }
        }
    }

    // Reduce each aggregate across the 256-thread TG using strictly 32-bit SIMD shuffles.
    for (uint k = 0u; k < p.num_aggs; ++k) {
        const MAExprAggDesc ad = p.aggs[k];
        ulong lo = acc_lo[k];
        uint hi = acc_hi[k];
        uint cnt = acc_cnt[k];
        uint flg = (((has_nan_mask >> k) & 1u)) | (((has_val_mask >> k) & 1u) << 1);

        for (ushort delta = 16u; delta > 0u; delta >>= 1) {
            const ulong o_lo = ma_sink_shuffle_down_u64(lo, delta);
            const uint o_hi = simd_shuffle_down(hi, delta);
            const uint o_cnt = simd_shuffle_down(cnt, delta);
            const uint o_flg = simd_shuffle_down(flg, delta);
            ma_gagg_merge_pair(ad.op, ad.ptype, lo, hi, cnt, flg, o_lo, o_hi, o_cnt, o_flg);
        }

        if (lane == 0u) {
            tg_lo[group] = lo;
            if (ad.op == MA_SINK_AGG_MIN || ad.op == MA_SINK_AGG_MAX) {
                tg_hi[group] = flg;
                tg_cnt[group] = 0u;
            } else if (ad.op == MA_SINK_AGG_FIRST || ad.op == MA_SINK_AGG_LAST) {
                tg_hi[group] = hi;
                tg_cnt[group] = flg;
            } else {
                tg_hi[group] = hi;
                tg_cnt[group] = cnt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            ulong t_lo = tg_lo[0];
            uint t_hi = (ad.op == MA_SINK_AGG_MIN || ad.op == MA_SINK_AGG_MAX) ? 0u : tg_hi[0];
            uint t_cnt = (ad.op == MA_SINK_AGG_FIRST || ad.op == MA_SINK_AGG_LAST) ? 0u : tg_cnt[0];
            uint t_flg = (ad.op == MA_SINK_AGG_MIN || ad.op == MA_SINK_AGG_MAX) ? tg_hi[0]
                       : (ad.op == MA_SINK_AGG_FIRST || ad.op == MA_SINK_AGG_LAST) ? tg_cnt[0]
                       : 0u;
            for (uint g = 1u; g < MA_GPU_SIMD_GROUPS; ++g) {
                const ulong g_lo = tg_lo[g];
                const uint g_hi = (ad.op == MA_SINK_AGG_MIN || ad.op == MA_SINK_AGG_MAX) ? 0u : tg_hi[g];
                const uint g_cnt = (ad.op == MA_SINK_AGG_FIRST || ad.op == MA_SINK_AGG_LAST) ? 0u : tg_cnt[g];
                const uint g_flg = (ad.op == MA_SINK_AGG_MIN || ad.op == MA_SINK_AGG_MAX) ? tg_hi[g]
                                 : (ad.op == MA_SINK_AGG_FIRST || ad.op == MA_SINK_AGG_LAST) ? tg_cnt[g]
                                 : 0u;
                ma_gagg_merge_pair(ad.op, ad.ptype, t_lo, t_hi, t_cnt, t_flg, g_lo, g_hi, g_cnt, g_flg);
            }
            MAGlobalAggPartial out_p;
            out_p.val_lo = t_lo;
            out_p.val_hi = t_hi;
            out_p.count = t_cnt;
            out_p.flags = t_flg;
            out_p.pad = 0u;
            partials[tgid * p.num_aggs + k] = out_p;
        }
        if (k + 1u < p.num_aggs) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (track_pred_err) {
        ma_sink_flush_err_pair(local_pred_div0, local_pred_ovf, &status_words[0], &status_words[1], lane);
    }
    if (track_body_err) {
        ma_sink_flush_err_pair(local_body_div0, local_body_ovf, &status_words[3], &status_words[4], lane);
    }
}

#define MA_DEF_GLOBAL_AGG(NAME, RF, ERR)                                                            \
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                               \
kernel void NAME(constant MAExprGlobalAggParams& p [[buffer(0)]],                                   \
                 device const MAChunk* all_chunks [[buffer(1)]],                                    \
                 device MAGlobalAggPartial* partials [[buffer(2)]],                                 \
                 device atomic_uint* status_words [[buffer(3)]],                                    \
                 uint gid [[thread_position_in_grid]],                                              \
                 uint tid [[thread_index_in_threadgroup]],                                          \
                 uint tgid [[threadgroup_position_in_grid]],                                        \
                 ushort lane [[thread_index_in_simdgroup]],                                         \
                 ushort group [[simdgroup_index_in_threadgroup]]) {                                 \
    threadgroup ulong tg_lo[MA_GPU_SIMD_GROUPS];                                                    \
    threadgroup uint tg_hi[MA_GPU_SIMD_GROUPS];                                                     \
    threadgroup uint tg_cnt[MA_GPU_SIMD_GROUPS];                                                    \
    ma_expr_global_agg_impl<RF, ERR>(p, all_chunks, partials, status_words, tg_lo, tg_hi, tg_cnt,   \
                                     gid, tid, tgid, lane, group);                                  \
}

MA_DEF_GLOBAL_AGG(ma_expr_global_agg_r4,     MARegFile4<false>, false)
MA_DEF_GLOBAL_AGG(ma_expr_global_agg_r4_err, MARegFile4<true>,  true)
MA_DEF_GLOBAL_AGG(ma_expr_global_agg_r8,     MARegFile8<false>, false)
MA_DEF_GLOBAL_AGG(ma_expr_global_agg_r8_err, MARegFile8<true>,  true)
MA_DEF_GLOBAL_AGG(ma_expr_global_agg,        MARegFile16,       true)
#undef MA_DEF_GLOBAL_AGG

// =============================================================================
// Shared [[noinline]] 8B MIN/MAX CAS re-evaluation + slot update helpers
// =============================================================================

template <typename RegFile>
static __attribute__((noinline)) ulong ma_group_eval_rank_u64(
    uint row, uint pc_begin, uint pc_end, uint num_regs, uint src_reg, uint ptype, bool want_max,
    device const MAChunk* all_chunks, constant MAProjectInputDesc* inputs, constant MAProjectInst* insts) {
    RegFile rf;
    rf.init(num_regs);
    ma_eval_ssa_range<RegFile, false, false, false>(ulong(row), 0ul, false, false, pc_begin, pc_end, false,
                                                    all_chunks, inputs, insts, rf);
    const ulong ord = ma_sink_ord64(rf.get_b(src_reg), ptype);
    return want_max ? ord : ~ord;
}

template <typename SlotPtr, typename RegFile>
static inline void ma_group_cas_max_row_u64(SlotPtr rhi_cell, SlotPtr winner_cell,
                                            uint row, ulong rank,
                                            uint pc_begin, uint pc_end, uint num_regs,
                                            uint src_reg, uint ptype, bool want_max,
                                            device const MAChunk* all_chunks,
                                            constant MAProjectInputDesc* inputs,
                                            constant MAProjectInst* insts) {
    const uint rhi = uint(rank >> 32);
    if (rhi < atomic_load_explicit(rhi_cell, memory_order_relaxed)) return;
    uint cur = atomic_load_explicit(winner_cell, memory_order_relaxed);
    for (;;) {
        if (cur != 0u) {
            const ulong cur_rank = ma_group_eval_rank_u64<RegFile>(
                cur - 1u, pc_begin, pc_end, num_regs, src_reg, ptype, want_max, all_chunks, inputs, insts);
            if (rank <= cur_rank) return;
        }
        if (atomic_compare_exchange_weak_explicit(winner_cell, &cur, row + 1u,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            ma_sink_guard_max(rhi_cell, rhi);
            return;
        }
    }
}

template <typename SlotPtr, typename RegFile, typename EvalRegFile>
static inline void ma_group_update_slot(constant MAExprGroupAggParams& p,
                                        device const MAChunk* all_chunks,
                                        SlotPtr slot, bool is_local,
                                        uint row, uint cas_pc_begin,
                                        thread const RegFile& rf) {
    const uint first_w = is_local ? 0u : 3u;
    const uint count_w = is_local ? ((p.local_slot_words >> 8) & 0xffu) : 4u;
    const uint vmask_w = is_local ? ((p.local_slot_words >> 16) & 0xffu) : 5u;
    ma_sink_guard_max(slot + first_w, ~row);
    if ((p.flags & MA_GRP_FLAG_NEED_COUNT) != 0u) {
        atomic_fetch_add_explicit(slot + count_w, 1u, memory_order_relaxed);
    }
    for (uint a = 0u; a < p.num_aggs; ++a) {
        const MAExprAggDesc ad = p.aggs[a];
        if (ad.op == MA_SINK_AGG_COUNT_ALL) continue;
        if (((rf.valid >> ad.src_reg) & 1u) == 0u) continue;
        const ulong val = rf.get_b(ad.src_reg);
        const uint wo = is_local ? ((ad.word_flags >> 8) & 0xffu) : (ad.word_flags & 0xffu);
        const uint aflags = (ad.word_flags >> 16) & 0xffu;
        const bool skip_nan = (aflags & MA_SINK_AGG_FLAG_SKIP_NAN) != 0u;
        const bool wrap_64 = (aflags & MA_SINK_AGG_FLAG_WRAP_64) != 0u;
        if (ad.op == MA_SINK_AGG_COUNT_VALID) {
            if (skip_nan) {
                if (ad.ptype == MA_PTYPE_F32 && ma_sink_f32_nan(uint(val))) continue;
                if (ad.ptype == MA_PTYPE_F64 && ma_sink_f64_nan(val)) continue;
            }
            atomic_fetch_add_explicit(slot + wo, 1u, memory_order_relaxed);
        } else if (ad.op == MA_SINK_AGG_SUM_SIGNED || ad.op == MA_SINK_AGG_SUM_UNSIGNED) {
            const uint lo = uint(val);
            const uint hi = uint(val >> 32);
            if (wrap_64) {
                ma_sink_add_u64(slot + wo, slot + wo + 1u, lo, hi);
            } else {
                const uint top = (ad.op == MA_SINK_AGG_SUM_SIGNED) ? (0u - (hi >> 31)) : 0u;
                ma_sink_add_u96(slot + wo, slot + wo + 1u, slot + wo + 2u, lo, hi, top);
            }
        } else if (ad.op == MA_SINK_AGG_MIN || ad.op == MA_SINK_AGG_MAX) {
            const bool want_max = (ad.op == MA_SINK_AGG_MAX);
            if (ad.ptype == MA_PTYPE_F32 && ma_sink_f32_nan(uint(val))) {
                if (!skip_nan) ma_sink_set_mask_bit(slot + vmask_w, 1u << (8u + a));
                continue;
            }
            if (ad.ptype == MA_PTYPE_F64 && ma_sink_f64_nan(val)) {
                if (!skip_nan) ma_sink_set_mask_bit(slot + vmask_w, 1u << (8u + a));
                continue;
            }
            if (!ma_sink_is_w8(ad.ptype)) {
                const uint ord32 = ma_sink_ord32(val, ad.ptype);
                const uint enc32 = want_max ? ord32 : ~ord32;
                if (enc32 == 0u) ma_sink_set_mask_bit(slot + vmask_w, 1u << a);
                else ma_sink_guard_max(slot + wo, enc32);
            } else {
                const ulong ord64 = ma_sink_ord64(val, ad.ptype);
                const ulong rank = want_max ? ord64 : ~ord64;
                ma_group_cas_max_row_u64<SlotPtr, EvalRegFile>(
                    slot + wo, slot + wo + 1u, row, rank,
                    cas_pc_begin, p.total_num_insts, p.num_regs, ad.src_reg, ad.ptype, want_max,
                    all_chunks, p.inputs, p.insts);
            }
        }
    }
}

// =============================================================================
// Sink (c): ma_expr_group_{hll_sketch,dense,hash_multi} (3+5+5 = 13 kernels)
// =============================================================================

template <typename RegFile>
static inline void ma_expr_group_hll_sketch_impl(constant MAExprGroupAggParams& p,
                                                 device const MAChunk* all_chunks,
                                                 device atomic_uint* hll,
                                                 device uint* words,
                                                 device atomic_uint* status_words,
                                                 threadgroup atomic_uint* local_hll,
                                                 uint tid,
                                                 uint tgid,
                                                 uint grid,
                                                 ushort lane,
                                                 ushort group) {
    for (uint i = tid; i < MA_EXPR_HLL_REGS; i += MA_GPU_THREADS) {
        atomic_store_explicit(&local_hll[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool checked = p.overflow_mode == 0u;
    const bool track_pred_err = (p.has_status & MA_SINK_STATUS_PRED_ERR) != 0u;
    const bool write_words = (p.flags & MA_GRP_FLAG_WRITE_WORDS) != 0u;
    const uint num_words = (p.rows + 31u) >> 5;
    const uint word_stride = grid * MA_GPU_SIMD_GROUPS;

    uint local_pred_div0 = 0u, local_pred_ovf = 0u;
    RegFile rf;
    for (uint w = tgid * MA_GPU_SIMD_GROUPS + uint(group); w < num_words; w += word_stride) {
        const uint row = (w << 5) + uint(lane);
        const bool in_range = row < p.rows;
        bool survives = in_range;
        if (in_range) {
            rf.init(p.num_regs);
            if (p.has_pred != 0u) {
                ma_eval_ssa_range<RegFile, true, false, false>(ulong(row), 0ul, false, false,
                                                               0u, p.pred_num_insts, checked,
                                                               all_chunks, p.inputs, p.insts, rf);
                const ushort pe = rf.get_e(p.pred_reg);
                if (track_pred_err && pe != 0xffffu) {
                    ma_sink_accum_err(pe, row, local_pred_div0, local_pred_ovf);
                    survives = false;
                } else {
                    survives = (((rf.valid >> p.pred_reg) & 1u) != 0u) && (rf.get_b(p.pred_reg) != 0ul);
                }
            }
            if (survives) {
                if (p.key_num_insts > p.pred_num_insts) {
                    ma_eval_ssa_range<RegFile, true, false, false>(ulong(row), 0ul, false, false,
                                                                   p.pred_num_insts, p.key_num_insts, checked,
                                                                   all_chunks, p.inputs, p.insts, rf);
                }
                if (rf.get_e(p.key_reg) == 0xffffu && ((rf.valid >> p.key_reg) & 1u) != 0u) {
                    const ulong key = rf.get_b(p.key_reg);
                    const ulong h = ma_sink_mix64(key);
                    const uint reg = uint(h & (MA_EXPR_HLL_REGS - 1u));
                    const ulong rem = h >> 10;
                    const uint rho = (rem == 0ul) ? 55u : (uint(clz(rem)) - 9u);
                    if (rho > atomic_load_explicit(&local_hll[reg], memory_order_relaxed)) {
                        atomic_fetch_max_explicit(&local_hll[reg], rho, memory_order_relaxed);
                    }
                }
            }
        }
        if (write_words) {
            const uint bits = uint(ulong(simd_ballot(survives)));
            if (lane == 0u) words[w] = bits;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < MA_EXPR_HLL_REGS; i += MA_GPU_THREADS) {
        const uint rho = atomic_load_explicit(&local_hll[i], memory_order_relaxed);
        if (rho > atomic_load_explicit(&hll[i], memory_order_relaxed)) {
            atomic_fetch_max_explicit(&hll[i], rho, memory_order_relaxed);
        }
    }
    if (track_pred_err) {
        ma_sink_flush_err_pair(local_pred_div0, local_pred_ovf, &status_words[0], &status_words[1], lane);
    }
}

#define MA_DEF_GROUP_HLL(NAME, RF)                                                                  \
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                               \
kernel void NAME(constant MAExprGroupAggParams& p [[buffer(0)]],                                    \
                 device const MAChunk* all_chunks [[buffer(1)]],                                    \
                 device atomic_uint* hll [[buffer(2)]],                                             \
                 device uint* words [[buffer(3)]],                                                  \
                 device atomic_uint* status_words [[buffer(4)]],                                    \
                 uint tid [[thread_index_in_threadgroup]],                                          \
                 uint tgid [[threadgroup_position_in_grid]],                                        \
                 uint grid [[threadgroups_per_grid]],                                               \
                 ushort lane [[thread_index_in_simdgroup]],                                         \
                 ushort group [[simdgroup_index_in_threadgroup]]) {                                 \
    threadgroup atomic_uint local_hll[MA_EXPR_HLL_REGS];                                            \
    ma_expr_group_hll_sketch_impl<RF>(p, all_chunks, hll, words, status_words, local_hll,           \
                                      tid, tgid, grid, lane, group);                                \
}

MA_DEF_GROUP_HLL(ma_expr_group_hll_sketch_r4, MARegFile4<true>)
MA_DEF_GROUP_HLL(ma_expr_group_hll_sketch_r8, MARegFile8<true>)
MA_DEF_GROUP_HLL(ma_expr_group_hll_sketch,    MARegFile16)
#undef MA_DEF_GROUP_HLL

template <typename RegFile, typename EvalRegFile, bool TrackErr>
static inline void ma_expr_group_dense_impl(constant MAExprGroupAggParams& p,
                                            device const MAChunk* all_chunks,
                                            device atomic_uint* table,
                                            device atomic_uint* retry,
                                            device atomic_uint* hll,
                                            device atomic_uint* status_words,
                                            threadgroup atomic_uint* local,
                                            threadgroup atomic_uint* tg_outside,
                                            uint tid,
                                            uint tile,
                                            ushort lane) {
    const uint lsw = p.local_slot_words & 0xffu;
    const uint total_local_words = (p.slots + 1u) * lsw;
    const bool record_hll = (p.flags & MA_GRP_FLAG_RECORD_HLL_ON_RETRY) != 0u;
    const bool keep_null = (p.flags & MA_GRP_FLAG_KEEP_NULL_KEYS) != 0u;
    const bool need_count = (p.flags & MA_GRP_FLAG_NEED_COUNT) != 0u;
    const bool need_vmask = (p.flags & MA_GRP_FLAG_NEED_VMASK) != 0u;
    const bool checked = p.overflow_mode == 0u;
    const bool track_pred_err = TrackErr && ((p.has_status & MA_SINK_STATUS_PRED_ERR) != 0u);
    const bool track_body_err = TrackErr && ((p.has_status & MA_SINK_STATUS_BODY_ERR) != 0u);

    const ulong begin = ulong(tile) * MA_EXPR_GROUP_TILE;
    const ulong end = min(begin + MA_EXPR_GROUP_TILE, ulong(p.rows));

    if (tid == 0u) {
        atomic_store_explicit(tg_outside, atomic_load_explicit(retry, memory_order_relaxed) != 0u ? 1u : 0u,
                              memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(tg_outside, memory_order_relaxed) != 0u) {
        if (!record_hll) return;
        for (uint i = tid; i < MA_EXPR_HLL_REGS; i += MA_GPU_THREADS) {
            atomic_store_explicit(&local[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        RegFile rf;
        for (ulong row = begin + tid; row < end; row += MA_GPU_THREADS) {
            rf.init(p.num_regs);
            if (p.has_pred != 0u) {
                ma_eval_ssa_range<RegFile, TrackErr, false, false>(row, 0ul, false, false, 0u, p.pred_num_insts,
                                                                   checked, all_chunks, p.inputs, p.insts, rf);
                if (TrackErr && rf.get_e(p.pred_reg) != 0xffffu) continue;
                if (((rf.valid >> p.pred_reg) & 1u) == 0u || rf.get_b(p.pred_reg) == 0ul) continue;
            }
            if (p.key_num_insts > p.pred_num_insts) {
                ma_eval_ssa_range<RegFile, TrackErr, false, false>(row, 0ul, false, false,
                                                                   p.pred_num_insts, p.key_num_insts,
                                                                   checked, all_chunks, p.inputs, p.insts, rf);
            }
            if ((!TrackErr || rf.get_e(p.key_reg) == 0xffffu) && ((rf.valid >> p.key_reg) & 1u) != 0u) {
                const ulong h = ma_sink_mix64(rf.get_b(p.key_reg));
                const uint reg = uint(h & (MA_EXPR_HLL_REGS - 1u));
                const ulong rem = h >> 10;
                const uint rho = (rem == 0ul) ? 55u : (uint(clz(rem)) - 9u);
                if (rho > atomic_load_explicit(&local[reg], memory_order_relaxed)) {
                    atomic_fetch_max_explicit(&local[reg], rho, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < MA_EXPR_HLL_REGS; i += MA_GPU_THREADS) {
            const uint rho = atomic_load_explicit(&local[i], memory_order_relaxed);
            if (rho > atomic_load_explicit(&hll[i], memory_order_relaxed)) {
                atomic_fetch_max_explicit(&hll[i], rho, memory_order_relaxed);
            }
        }
        return;
    }

    for (uint i = tid; i < total_local_words; i += MA_GPU_THREADS) {
        atomic_store_explicit(&local[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool outside = false;
    uint local_pred_div0 = 0u, local_pred_ovf = 0u;
    uint local_body_div0 = 0u, local_body_ovf = 0u;
    RegFile rf;
    for (ulong row = begin + tid; row < end; row += MA_GPU_THREADS) {
        rf.init(p.num_regs);
        if (p.has_pred != 0u) {
            ma_eval_ssa_range<RegFile, TrackErr, false, false>(row, 0ul, false, false, 0u, p.pred_num_insts,
                                                               checked, all_chunks, p.inputs, p.insts, rf);
            if (track_pred_err) {
                const ushort pe = rf.get_e(p.pred_reg);
                if (pe != 0xffffu) {
                    ma_sink_accum_err(pe, uint(row), local_pred_div0, local_pred_ovf);
                    continue;
                }
            }
            if (((rf.valid >> p.pred_reg) & 1u) == 0u || rf.get_b(p.pred_reg) == 0ul) continue;
        }
        if (outside) {
            if (record_hll) {
                if (p.key_num_insts > p.pred_num_insts) {
                    ma_eval_ssa_range<RegFile, TrackErr, false, false>(row, 0ul, false, false,
                                                                       p.pred_num_insts, p.key_num_insts,
                                                                       checked, all_chunks, p.inputs, p.insts, rf);
                }
                if ((!TrackErr || rf.get_e(p.key_reg) == 0xffffu) && ((rf.valid >> p.key_reg) & 1u) != 0u) {
                    ma_sink_hll_record(hll, rf.get_b(p.key_reg));
                }
            }
            continue;
        }
        if (p.total_num_insts > p.pred_num_insts) {
            ma_eval_ssa_range<RegFile, TrackErr, false, false>(row, 0ul, false, false,
                                                               p.pred_num_insts, p.total_num_insts,
                                                               checked, all_chunks, p.inputs, p.insts, rf);
        }
        if (track_body_err) {
            ushort be = rf.get_e(p.key_reg);
            for (uint a = 0u; a < p.num_aggs; ++a) {
                const MAExprAggDesc ad = p.aggs[a];
                if (ad.op != MA_SINK_AGG_COUNT_ALL) be = min(be, rf.get_e(ad.src_reg));
            }
            if (be != 0xffffu) {
                ma_sink_accum_err(be, uint(row), local_body_div0, local_body_ovf);
                continue;
            }
        }
        if (((rf.valid >> p.key_reg) & 1u) == 0u) {
            if (keep_null) {
                ma_group_update_slot<threadgroup atomic_uint*, RegFile, EvalRegFile>(
                    p, all_chunks, local + p.slots * lsw, true, uint(row), 0u, rf);
            }
            continue;
        }
        const ulong key = rf.get_b(p.key_reg);
        if (key >= ulong(p.slots)) {
            outside = true;
            if (!record_hll) {
                atomic_store_explicit(retry, 1u, memory_order_relaxed);
                break;
            }
            ma_sink_hll_record(hll, key);
            continue;
        }
        ma_group_update_slot<threadgroup atomic_uint*, RegFile, EvalRegFile>(
            p, all_chunks, local + uint(key) * lsw, true, uint(row), 0u, rf);
    }

    if (outside) {
        atomic_store_explicit(tg_outside, 1u, memory_order_relaxed);
        atomic_store_explicit(retry, 1u, memory_order_relaxed);
    }
    if (tid == 0u && atomic_load_explicit(retry, memory_order_relaxed) != 0u) {
        atomic_store_explicit(tg_outside, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(tg_outside, memory_order_relaxed) != 0u) {
        if (record_hll) {
            for (uint s = tid; s < p.slots; s += MA_GPU_THREADS) {
                if (atomic_load_explicit(&local[s * lsw], memory_order_relaxed) != 0u) {
                    ma_sink_hll_record(hll, ulong(s));
                }
            }
        }
        return;
    }

    const uint count_w = (p.local_slot_words >> 8) & 0xffu;
    const uint vmask_w = (p.local_slot_words >> 16) & 0xffu;
    for (uint s = tid; s <= p.slots; s += MA_GPU_THREADS) {
        if (s == p.slots && !keep_null) continue;
        threadgroup atomic_uint* src = local + s * lsw;
        const uint first = atomic_load_explicit(src, memory_order_relaxed);
        if (first == 0u) continue;
        device atomic_uint* dst = table + ulong(s) * ulong(p.slot_words);
        if (s < p.slots) {
            const ulong key = ulong(s);
            atomic_store_explicit(dst + 0u, uint(key & 0x3ffffful) | 0x80000000u, memory_order_relaxed);
            atomic_store_explicit(dst + 1u, uint((key >> 22) & 0x3ffffful) | 0x80000000u, memory_order_relaxed);
            atomic_store_explicit(dst + 2u, uint((key >> 44) & 0xffffful) | 0x80000000u, memory_order_relaxed);
        }
        ma_sink_guard_max(dst + 3u, first);
        if (need_count) {
            const uint c = atomic_load_explicit(src + count_w, memory_order_relaxed);
            if (c != 0u) atomic_fetch_add_explicit(dst + 4u, c, memory_order_relaxed);
        }
        if (need_vmask) {
            const uint vm = atomic_load_explicit(src + vmask_w, memory_order_relaxed);
            if (vm != 0u) ma_sink_set_mask_bit(dst + 5u, vm);
        }
        for (uint a = 0u; a < p.num_aggs; ++a) {
            const MAExprAggDesc ad = p.aggs[a];
            if (ad.op == MA_SINK_AGG_COUNT_ALL) continue;
            const uint gwo = ad.word_flags & 0xffu;
            const uint lwo = (ad.word_flags >> 8) & 0xffu;
            const bool wrap_64 = (((ad.word_flags >> 16) & MA_SINK_AGG_FLAG_WRAP_64) != 0u);
            if (ad.op == MA_SINK_AGG_COUNT_VALID) {
                const uint cv = atomic_load_explicit(src + lwo, memory_order_relaxed);
                if (cv != 0u) atomic_fetch_add_explicit(dst + gwo, cv, memory_order_relaxed);
            } else if (ad.op == MA_SINK_AGG_SUM_SIGNED || ad.op == MA_SINK_AGG_SUM_UNSIGNED) {
                const uint lo = atomic_load_explicit(src + lwo, memory_order_relaxed);
                const uint hi = atomic_load_explicit(src + lwo + 1u, memory_order_relaxed);
                if (wrap_64) {
                    ma_sink_add_u64(dst + gwo, dst + gwo + 1u, lo, hi);
                } else {
                    const uint top = atomic_load_explicit(src + lwo + 2u, memory_order_relaxed);
                    ma_sink_add_u96(dst + gwo, dst + gwo + 1u, dst + gwo + 2u, lo, hi, top);
                }
            } else if (ad.op == MA_SINK_AGG_MIN || ad.op == MA_SINK_AGG_MAX) {
                if (!ma_sink_is_w8(ad.ptype)) {
                    const uint enc32 = atomic_load_explicit(src + lwo, memory_order_relaxed);
                    if (enc32 != 0u) ma_sink_guard_max(dst + gwo, enc32);
                } else {
                    const uint wrow = atomic_load_explicit(src + lwo + 1u, memory_order_relaxed);
                    if (wrow != 0u) {
                        const bool want_max = (ad.op == MA_SINK_AGG_MAX);
                        const ulong rank = ma_group_eval_rank_u64<EvalRegFile>(
                            wrow - 1u, 0u, p.total_num_insts, p.num_regs, ad.src_reg, ad.ptype, want_max,
                            all_chunks, p.inputs, p.insts);
                        ma_group_cas_max_row_u64<device atomic_uint*, EvalRegFile>(
                            dst + gwo, dst + gwo + 1u, wrow - 1u, rank,
                            0u, p.total_num_insts, p.num_regs, ad.src_reg, ad.ptype, want_max,
                            all_chunks, p.inputs, p.insts);
                    }
                }
            }
        }
    }

    if (track_pred_err) {
        ma_sink_flush_err_pair(local_pred_div0, local_pred_ovf, &status_words[0], &status_words[1], lane);
    }
    if (track_body_err) {
        ma_sink_flush_err_pair(local_body_div0, local_body_ovf, &status_words[3], &status_words[4], lane);
    }
}

#define MA_DEF_GROUP_DENSE(NAME, RF, ERF, ERR)                                                      \
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                               \
kernel void NAME(constant MAExprGroupAggParams& p [[buffer(0)]],                                    \
                 device const MAChunk* all_chunks [[buffer(1)]],                                    \
                 device atomic_uint* table [[buffer(2)]],                                           \
                 device atomic_uint* retry [[buffer(3)]],                                           \
                 device atomic_uint* hll [[buffer(4)]],                                             \
                 device atomic_uint* status_words [[buffer(5)]],                                    \
                 uint tid [[thread_index_in_threadgroup]],                                          \
                 uint tile [[threadgroup_position_in_grid]],                                        \
                 ushort lane [[thread_index_in_simdgroup]]) {                                       \
    threadgroup atomic_uint local[MA_EXPR_DENSE_TG_WORDS];                                          \
    threadgroup atomic_uint tg_outside;                                                             \
    ma_expr_group_dense_impl<RF, ERF, ERR>(p, all_chunks, table, retry, hll, status_words,          \
                                           local, &tg_outside, tid, tile, lane);                    \
}

MA_DEF_GROUP_DENSE(ma_expr_group_dense_r4,     MARegFile4<false>, MARegFile4<false>, false)
MA_DEF_GROUP_DENSE(ma_expr_group_dense_r4_err, MARegFile4<true>,  MARegFile4<false>, true)
MA_DEF_GROUP_DENSE(ma_expr_group_dense_r8,     MARegFile8<false>, MARegFile8<false>, false)
MA_DEF_GROUP_DENSE(ma_expr_group_dense_r8_err, MARegFile8<true>,  MARegFile8<false>, true)
MA_DEF_GROUP_DENSE(ma_expr_group_dense,        MARegFile16,       MARegFile16,       true)
#undef MA_DEF_GROUP_DENSE

template <typename RegFile, typename EvalRegFile, bool TrackErr>
static inline void ma_expr_group_hash_multi_impl(constant MAExprGroupAggParams& p,
                                                 device const MAChunk* all_chunks,
                                                 device const uint* words,
                                                 device atomic_uint* table,
                                                 device atomic_uint* retry,
                                                 device atomic_uint* status_words,
                                                 uint row,
                                                 ushort lane) {
    const bool checked = p.overflow_mode == 0u;
    const bool track_pred_err = TrackErr && ((p.has_status & MA_SINK_STATUS_PRED_ERR) != 0u);
    const bool track_body_err = TrackErr && ((p.has_status & MA_SINK_STATUS_BODY_ERR) != 0u);
    const bool use_words = (p.flags & MA_GRP_FLAG_USE_WORDS) != 0u;
    const bool skip_pred = use_words && ((p.flags & MA_GRP_FLAG_SKIP_PRED_ON_WORDS) != 0u);
    const uint cas_pc_begin = skip_pred ? p.pred_num_insts : 0u;

    uint local_pred_div0 = 0u, local_pred_ovf = 0u;
    uint local_body_div0 = 0u, local_body_ovf = 0u;

    const bool active = (row < p.rows) && (atomic_load_explicit(retry, memory_order_relaxed) == 0u);
    bool do_body = active;
    if (do_body && use_words) {
        do_body = ((words[row >> 5] >> (row & 31u)) & 1u) != 0u;
    }

    RegFile rf;
    rf.valid = 0u;
    if (do_body) {
        rf.init(p.num_regs);
        if (p.has_pred != 0u && !skip_pred) {
            ma_eval_ssa_range<RegFile, TrackErr, false, false>(ulong(row), 0ul, false, false,
                                                               0u, p.pred_num_insts, checked,
                                                               all_chunks, p.inputs, p.insts, rf);
            if (track_pred_err) {
                const ushort pe = rf.get_e(p.pred_reg);
                if (pe != 0xffffu) {
                    ma_sink_accum_err(pe, row, local_pred_div0, local_pred_ovf);
                    do_body = false;
                }
            }
            if (do_body && (((rf.valid >> p.pred_reg) & 1u) == 0u || rf.get_b(p.pred_reg) == 0ul)) {
                do_body = false;
            }
        }
    }

    if (do_body) {
        if (p.total_num_insts > p.pred_num_insts) {
            ma_eval_ssa_range<RegFile, TrackErr, false, false>(ulong(row), 0ul, false, false,
                                                               p.pred_num_insts, p.total_num_insts, checked,
                                                               all_chunks, p.inputs, p.insts, rf);
        }
        if (track_body_err) {
            ushort be = rf.get_e(p.key_reg);
            for (uint a = 0u; a < p.num_aggs; ++a) {
                const MAExprAggDesc ad = p.aggs[a];
                if (ad.op != MA_SINK_AGG_COUNT_ALL) be = min(be, rf.get_e(ad.src_reg));
            }
            if (be != 0xffffu) {
                ma_sink_accum_err(be, row, local_body_div0, local_body_ovf);
                do_body = false;
            }
        }
    }

    if (do_body) {
        if (((rf.valid >> p.key_reg) & 1u) == 0u) {
            if ((p.flags & MA_GRP_FLAG_KEEP_NULL_KEYS) != 0u) {
                ma_group_update_slot<device atomic_uint*, RegFile, EvalRegFile>(
                    p, all_chunks, table + ulong(p.slots) * ulong(p.slot_words), false, row, cas_pc_begin, rf);
            }
        } else {
            const ulong key = rf.get_b(p.key_reg);
            const uint mask = p.slots - 1u;
            uint slot_idx = uint(ma_sink_mix64(key)) & mask;
            const uint t0 = uint(key & 0x3ffffful) | 0x80000000u;
            const uint t1 = uint((key >> 22) & 0x3ffffful) | 0x80000000u;
            const uint t2 = uint((key >> 44) & 0xffffful) | 0x80000000u;
            bool placed = false;
            for (uint examined = 0u; examined < p.probe_limit; ++examined) {
                device atomic_uint* slot = table + ulong(slot_idx) * ulong(p.slot_words);
                if (ma_sink_claim_owner(slot + 0u, t0) == t0 &&
                    ma_sink_claim_owner(slot + 1u, t1) == t1 &&
                    ma_sink_claim_owner(slot + 2u, t2) == t2) {
                    ma_group_update_slot<device atomic_uint*, RegFile, EvalRegFile>(
                        p, all_chunks, slot, false, row, cas_pc_begin, rf);
                    placed = true;
                    break;
                }
                slot_idx = (slot_idx + 1u) & mask;
            }
            if (!placed) atomic_store_explicit(retry, 1u, memory_order_relaxed);
        }
    }

    if (track_pred_err && !skip_pred) {
        ma_sink_flush_err_pair(local_pred_div0, local_pred_ovf, &status_words[0], &status_words[1], lane);
    }
    if (track_body_err) {
        ma_sink_flush_err_pair(local_body_div0, local_body_ovf, &status_words[3], &status_words[4], lane);
    }
}

#define MA_DEF_GROUP_HASH(NAME, RF, ERF, ERR)                                                       \
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                               \
kernel void NAME(constant MAExprGroupAggParams& p [[buffer(0)]],                                    \
                 device const MAChunk* all_chunks [[buffer(1)]],                                    \
                 device const uint* words [[buffer(2)]],                                            \
                 device atomic_uint* table [[buffer(3)]],                                           \
                 device atomic_uint* retry [[buffer(4)]],                                           \
                 device atomic_uint* status_words [[buffer(5)]],                                    \
                 uint row [[thread_position_in_grid]],                                              \
                 ushort lane [[thread_index_in_simdgroup]]) {                                       \
    ma_expr_group_hash_multi_impl<RF, ERF, ERR>(p, all_chunks, words, table, retry, status_words,   \
                                                row, lane);                                         \
}

MA_DEF_GROUP_HASH(ma_expr_group_hash_multi_r4,     MARegFile4<false>, MARegFile4<false>, false)
MA_DEF_GROUP_HASH(ma_expr_group_hash_multi_r4_err, MARegFile4<true>,  MARegFile4<false>, true)
MA_DEF_GROUP_HASH(ma_expr_group_hash_multi_r8,     MARegFile8<false>, MARegFile8<false>, false)
MA_DEF_GROUP_HASH(ma_expr_group_hash_multi_r8_err, MARegFile8<true>,  MARegFile8<false>, true)
MA_DEF_GROUP_HASH(ma_expr_group_hash_multi,        MARegFile16,       MARegFile16,       true)
#undef MA_DEF_GROUP_HASH

// =============================================================================
// Sink (d): ma_star_expr_{build_dense,dense,sparse} (1+5+5 = 11 kernels)
// =============================================================================

static inline bool ma_star_expr_key_lt(ulong a, ulong b, bool is_unsigned) {
    return is_unsigned ? (a < b) : (as_type<long>(a) < as_type<long>(b));
}

static inline bool ma_star_expr_probe_dim(constant MAStarExprAggParams& p,
                                          device const MAChunk* fact_keys,
                                          device const MAChunk* dim_keys,
                                          device const MAChunk* regions,
                                          device const uint* index,
                                          uint row,
                                          thread uint& dim_row,
                                          thread bool& region_valid,
                                          thread ulong& region_bits) {
    dim_row = 0u;
    region_valid = false;
    region_bits = 0ul;
    ulong fkey = 0ul;
    if (!ma_sink_read_key(fact_keys, p.lookup.probe_chunks, p.fact_key_ptype, row, fkey)) {
        if (p.lookup.null_row_plus_one == 0u) return false;
        dim_row = p.lookup.null_row_plus_one - 1u;
        region_valid = ma_sink_read_key(regions, p.region_chunks, p.region_ptype, dim_row, region_bits);
        return true;
    }
    const bool is_unsigned = ma_proj_is_unsigned(p.dim_key_ptype);
    if (p.lookup.index_mode == MA_LOOKUP_INDEX_DENSE) {
        if (!is_unsigned && as_type<long>(fkey) < 0l) return false;
        if (fkey >= p.lookup.dense_slots) return false;
        const uint entry = index[uint(fkey)];
        if (entry == 0u) return false;
        if ((p.flags & MA_STAR_EXPR_FLAG_TAGGED_INLINE) != 0u && (entry & MA_STAR_TAG_INLINE) != 0u) {
            if ((entry & MA_STAR_TAG_VALID) != 0u) {
                region_valid = true;
                region_bits = ulong(entry & MA_STAR_TAG_MASK);
            }
            return true;
        }
        dim_row = entry - 1u;
        region_valid = ma_sink_read_key(regions, p.region_chunks, p.region_ptype, dim_row, region_bits);
        return true;
    }
    if (p.lookup.index_mode == MA_LOOKUP_INDEX_HASH32) {
        device const uint2* table = (device const uint2*)index;
        const uint kbits = uint(fkey);
        const ulong mask = p.lookup.dense_slots - 1ul;
        ulong s = ulong(ma_sink_mix32(kbits)) & mask;
        for (ulong step = 0ul; step < p.lookup.dense_slots; ++step) {
            const uint2 sl = table[s];
            if (sl.x == 0u) return false;
            if (sl.y == kbits) {
                dim_row = sl.x - 1u;
                region_valid = ma_sink_read_key(regions, p.region_chunks, p.region_ptype, dim_row, region_bits);
                return true;
            }
            s = (s + 1ul) & mask;
        }
        return false;
    }
    if (p.lookup.index_mode == MA_LOOKUP_INDEX_HASH64) {
        device const uint4* table = (device const uint4*)index;
        const uint t0 = (uint(fkey) & 0x3fffffu) | 0x80000000u;
        const uint t1 = (uint(fkey >> 22) & 0x3fffffu) | 0x80000000u;
        const uint t2 = (uint(fkey >> 44) & 0xfffffu) | 0x80000000u;
        const ulong mask = p.lookup.dense_slots - 1ul;
        ulong s = ma_sink_mix64(fkey) & mask;
        for (ulong step = 0ul; step < p.lookup.dense_slots; ++step) {
            const uint4 sl = table[s];
            if (sl.w == 0u) return false;
            if (sl.x == t0 && sl.y == t1 && sl.z == t2) {
                dim_row = sl.w - 1u;
                region_valid = ma_sink_read_key(regions, p.region_chunks, p.region_ptype, dim_row, region_bits);
                return true;
            }
            s = (s + 1ul) & mask;
        }
        return false;
    }
    // Sorted uint64 order binary search (handles i32/i64/u32/u64 cleanly).
    device const ulong* order = (device const ulong*)index;
    const uint count = uint(p.lookup.build_rows) - p.lookup.build_nulls;
    uint low = 0u, high = count;
    while (low < high) {
        const uint mid = low + ((high - low) >> 1);
        const ulong dkey = ma_sink_load_key_unchecked(dim_keys, p.lookup.build_chunks, p.dim_key_ptype, uint(order[mid]));
        if (ma_star_expr_key_lt(dkey, fkey, is_unsigned)) low = mid + 1u;
        else high = mid;
    }
    if (low < count) {
        const uint cand = uint(order[low]);
        const ulong dkey = ma_sink_load_key_unchecked(dim_keys, p.lookup.build_chunks, p.dim_key_ptype, cand);
        if (dkey == fkey) {
            dim_row = cand;
            region_valid = ma_sink_read_key(regions, p.region_chunks, p.region_ptype, dim_row, region_bits);
            return true;
        }
    }
    return false;
}

template <typename RegFile>
static __attribute__((noinline)) ulong ma_star_eval_rank_u64(
    constant MAStarExprAggParams& p,
    device const MAChunk* all_chunks,
    device const MAChunk* fact_keys,
    device const MAChunk* dim_keys,
    device const MAChunk* regions,
    device const uint* index,
    uint row, uint src_reg, uint ptype, bool want_max) {
    uint drow = 0u;
    bool dmatched = false;
    if ((p.flags & MA_STAR_EXPR_FLAG_USES_DIM_PAYLOAD) != 0u) {
        bool rv = false;
        ulong rb = 0ul;
        dmatched = ma_star_expr_probe_dim(p, fact_keys, dim_keys, regions, index, row, drow, rv, rb);
    }
    RegFile rf;
    rf.init(p.num_regs);
    ma_eval_ssa_range<RegFile, false, true, false>(ulong(row), ulong(drow), dmatched, false,
                                                   0u, p.total_num_insts, false,
                                                   all_chunks, p.inputs, p.insts, rf);
    const ulong ord = ma_sink_ord64(rf.get_b(src_reg), ptype);
    return want_max ? ord : ~ord;
}

template <typename SlotPtr, typename RegFile>
static inline void ma_star_cas_max_row_u64(SlotPtr rhi_cell, SlotPtr winner_cell,
                                           constant MAStarExprAggParams& p,
                                           device const MAChunk* all_chunks,
                                           device const MAChunk* fact_keys,
                                           device const MAChunk* dim_keys,
                                           device const MAChunk* regions,
                                           device const uint* index,
                                           uint row, ulong rank, uint src_reg, uint ptype, bool want_max) {
    const uint rhi = uint(rank >> 32);
    if (rhi < atomic_load_explicit(rhi_cell, memory_order_relaxed)) return;
    uint cur = atomic_load_explicit(winner_cell, memory_order_relaxed);
    for (;;) {
        if (cur != 0u) {
            const ulong cur_rank = ma_star_eval_rank_u64<RegFile>(
                p, all_chunks, fact_keys, dim_keys, regions, index, cur - 1u, src_reg, ptype, want_max);
            if (rank <= cur_rank) return;
        }
        if (atomic_compare_exchange_weak_explicit(winner_cell, &cur, row + 1u,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            ma_sink_guard_max(rhi_cell, rhi);
            return;
        }
    }
}

template <typename SlotPtr, typename RegFile, typename EvalRegFile>
static inline void ma_star_update_slot(constant MAStarExprAggParams& p,
                                       device const MAChunk* all_chunks,
                                       device const MAChunk* fact_keys,
                                       device const MAChunk* dim_keys,
                                       device const MAChunk* regions,
                                       device const uint* index,
                                       SlotPtr slot, bool is_local,
                                       uint row, thread const RegFile& rf) {
    const uint first_w = is_local ? 0u : 3u;
    const uint count_w = is_local ? ((p.local_slot_words >> 8) & 0xffu) : 4u;
    const uint vmask_w = is_local ? ((p.local_slot_words >> 16) & 0xffu) : 5u;
    ma_sink_guard_max(slot + first_w, ~row);
    if ((p.flags & MA_STAR_EXPR_FLAG_NEED_COUNT) != 0u) {
        atomic_fetch_add_explicit(slot + count_w, 1u, memory_order_relaxed);
    }
    for (uint a = 0u; a < p.num_aggs; ++a) {
        const MAExprAggDesc ad = p.aggs[a];
        if (ad.op == MA_SINK_AGG_COUNT_ALL) continue;
        if (((rf.valid >> ad.src_reg) & 1u) == 0u) continue;
        const ulong val = rf.get_b(ad.src_reg);
        const uint wo = is_local ? ((ad.word_flags >> 8) & 0xffu) : (ad.word_flags & 0xffu);
        const uint aflags = (ad.word_flags >> 16) & 0xffu;
        const bool skip_nan = (aflags & MA_SINK_AGG_FLAG_SKIP_NAN) != 0u;
        const bool wrap_64 = (aflags & MA_SINK_AGG_FLAG_WRAP_64) != 0u;
        if (ad.op == MA_SINK_AGG_COUNT_VALID) {
            if (skip_nan) {
                if (ad.ptype == MA_PTYPE_F32 && ma_sink_f32_nan(uint(val))) continue;
                if (ad.ptype == MA_PTYPE_F64 && ma_sink_f64_nan(val)) continue;
            }
            atomic_fetch_add_explicit(slot + wo, 1u, memory_order_relaxed);
        } else if (ad.op == MA_SINK_AGG_SUM_SIGNED || ad.op == MA_SINK_AGG_SUM_UNSIGNED) {
            const uint lo = uint(val);
            const uint hi = uint(val >> 32);
            if (wrap_64) {
                ma_sink_add_u64(slot + wo, slot + wo + 1u, lo, hi);
            } else {
                const uint top = (ad.op == MA_SINK_AGG_SUM_SIGNED) ? (0u - (hi >> 31)) : 0u;
                ma_sink_add_u96(slot + wo, slot + wo + 1u, slot + wo + 2u, lo, hi, top);
            }
        } else if (ad.op == MA_SINK_AGG_MIN || ad.op == MA_SINK_AGG_MAX) {
            const bool want_max = (ad.op == MA_SINK_AGG_MAX);
            if (ad.ptype == MA_PTYPE_F32 && ma_sink_f32_nan(uint(val))) {
                if (!skip_nan) ma_sink_set_mask_bit(slot + vmask_w, 1u << (8u + a));
                continue;
            }
            if (ad.ptype == MA_PTYPE_F64 && ma_sink_f64_nan(val)) {
                if (!skip_nan) ma_sink_set_mask_bit(slot + vmask_w, 1u << (8u + a));
                continue;
            }
            if (!ma_sink_is_w8(ad.ptype)) {
                const uint ord32 = ma_sink_ord32(val, ad.ptype);
                const uint enc32 = want_max ? ord32 : ~ord32;
                if (enc32 == 0u) ma_sink_set_mask_bit(slot + vmask_w, 1u << a);
                else ma_sink_guard_max(slot + wo, enc32);
            } else {
                const ulong ord64 = ma_sink_ord64(val, ad.ptype);
                const ulong rank = want_max ? ord64 : ~ord64;
                ma_star_cas_max_row_u64<SlotPtr, EvalRegFile>(
                    slot + wo, slot + wo + 1u, p, all_chunks, fact_keys, dim_keys, regions, index,
                    row, rank, ad.src_reg, ad.ptype, want_max);
            }
        }
    }
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_star_expr_build_dense(constant MAStarExprAggParams& p [[buffer(0)]],
                                     device const MAChunk* dim_keys [[buffer(1)]],
                                     device const MAChunk* regions [[buffer(2)]],
                                     device atomic_uint* dense [[buffer(3)]],
                                     device atomic_uint* state [[buffer(4)]],
                                     uint row [[thread_position_in_grid]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    uint flags = 0u;
    if (ulong(row) < p.lookup.build_rows) {
        ulong key = 0ul;
        if (!ma_sink_read_key(dim_keys, p.lookup.build_chunks, p.dim_key_ptype, row, key)) {
            if (p.lookup.match_nulls != 0u &&
                atomic_exchange_explicit(state + 1u, row + 1u, memory_order_relaxed) != 0u) {
                flags |= MA_GPU_ERROR_REPEAT;
            }
        } else {
            const bool is_unsigned = ma_proj_is_unsigned(p.dim_key_ptype);
            if ((!is_unsigned && as_type<long>(key) < 0l) || key >= p.lookup.dense_slots) {
                flags |= MA_GPU_ERROR_RANGE;
            } else {
                ulong reg = 0ul;
                const bool rvalid = ma_sink_read_key(regions, p.region_chunks, p.region_ptype, row, reg);
                const bool can_tag = (p.flags & MA_STAR_EXPR_FLAG_USES_DIM_PAYLOAD) == 0u;
                uint entry = row + 1u;
                if (can_tag) {
                    if (!rvalid) {
                        entry = MA_STAR_TAG_INLINE;
                    } else if (reg < 0x40000000ul) {
                        entry = MA_STAR_TAG_INLINE | MA_STAR_TAG_VALID | uint(reg);
                    }
                }
                if (rvalid) {
                    if (reg >= ulong(p.dense_region_limit)) {
                        flags |= MA_STAR_DIM_HAS_OUTSIDE;
                        ma_sink_hll_record(state + 2u, reg);
                    } else {
                        flags |= MA_STAR_DIM_HAS_DENSE;
                    }
                }
                if (atomic_exchange_explicit(dense + uint(key), entry, memory_order_relaxed) != 0u) {
                    flags |= MA_GPU_ERROR_REPEAT;
                }
            }
        }
    }
    const uint group_flags = simd_or(flags);
    if (lane == 0u && group_flags != 0u) {
        if ((atomic_load_explicit(state, memory_order_relaxed) & group_flags) != group_flags) {
            atomic_fetch_or_explicit(state, group_flags, memory_order_relaxed);
        }
    }
}

template <typename RegFile, typename EvalRegFile, bool TrackErr>
static inline void ma_star_expr_dense_impl(constant MAStarExprAggParams& p,
                                           device const MAChunk* all_chunks,
                                           device const MAChunk* fact_keys,
                                           device const MAChunk* dim_keys,
                                           device const MAChunk* regions,
                                           device const uint* index,
                                           device atomic_uint* table,
                                           device atomic_uint* retry,
                                           device atomic_uint* status_words,
                                           threadgroup atomic_uint* local,
                                           threadgroup atomic_uint* tg_outside,
                                           uint tid,
                                           uint tile,
                                           ushort lane) {
    const uint lsw = p.local_slot_words & 0xffu;
    const uint total_local_words = (p.slots + 1u) * lsw;
    const bool keep_null = (p.flags & MA_STAR_EXPR_FLAG_KEEP_NULL_KEYS) != 0u;
    const bool need_count = (p.flags & MA_STAR_EXPR_FLAG_NEED_COUNT) != 0u;
    const bool need_vmask = (p.flags & MA_STAR_EXPR_FLAG_NEED_VMASK) != 0u;
    const bool record_hll = (p.flags & MA_STAR_EXPR_FLAG_RECORD_HLL_ON_RETRY) != 0u;
    const bool is_inner = (p.join_kind == MA_JOIN_KIND_INNER);
    const bool checked = p.overflow_mode == 0u;
    const bool track_pred_err = TrackErr && ((p.has_status & MA_SINK_STATUS_PRED_ERR) != 0u);
    const bool track_body_err = TrackErr && ((p.has_status & MA_SINK_STATUS_BODY_ERR) != 0u);

    for (uint i = tid; i < total_local_words; i += MA_GPU_THREADS) {
        atomic_store_explicit(&local[i], 0u, memory_order_relaxed);
    }
    if (tid == 0u) atomic_store_explicit(tg_outside, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong begin = ulong(tile) * MA_EXPR_GROUP_TILE;
    const ulong end = min(begin + MA_EXPR_GROUP_TILE, p.lookup.probe_rows);
    bool outside = atomic_load_explicit(retry, memory_order_relaxed) != 0u;
    uint local_pred_div0 = 0u, local_pred_ovf = 0u;
    uint local_body_div0 = 0u, local_body_ovf = 0u;

    RegFile rf;
    for (ulong row = begin + tid; row < end; row += MA_GPU_THREADS) {
        if (outside && !record_hll) break;
        rf.init(p.num_regs);
        if (p.has_pred != 0u) {
            ma_eval_ssa_range<RegFile, TrackErr, false, false>(row, 0ul, false, false, 0u, p.pred_num_insts,
                                                               checked, all_chunks, p.inputs, p.insts, rf);
            if (track_pred_err) {
                const ushort pe = rf.get_e(p.pred_reg);
                if (pe != 0xffffu) {
                    ma_sink_accum_err(pe, uint(row), local_pred_div0, local_pred_ovf);
                    continue;
                }
            }
            if (((rf.valid >> p.pred_reg) & 1u) == 0u || rf.get_b(p.pred_reg) == 0ul) continue;
        }
        uint drow = 0u;
        bool rvalid = false;
        ulong rbits = 0ul;
        const bool matched = ma_star_expr_probe_dim(p, fact_keys, dim_keys, regions, index,
                                                    uint(row), drow, rvalid, rbits);
        if (!matched && is_inner) continue;
        if (rvalid && rbits >= ulong(p.slots)) {
            outside = true;
            if (record_hll) ma_sink_hll_record(retry + 1u, rbits);
            continue;
        }
        if (outside) {
            if (rvalid && record_hll) ma_sink_hll_record(retry + 1u, rbits);
            continue;
        }
        if (p.total_num_insts > p.pred_num_insts) {
            ma_eval_ssa_range<RegFile, TrackErr, true, false>(row, ulong(drow), matched, false,
                                                              p.pred_num_insts, p.total_num_insts,
                                                              checked, all_chunks, p.inputs, p.insts, rf);
        }
        if (track_body_err) {
            ushort be = 0xffffu;
            for (uint a = 0u; a < p.num_aggs; ++a) {
                const MAExprAggDesc ad = p.aggs[a];
                if (ad.op != MA_SINK_AGG_COUNT_ALL) be = min(be, rf.get_e(ad.src_reg));
            }
            if (be != 0xffffu) {
                ma_sink_accum_err(be, uint(row), local_body_div0, local_body_ovf);
                continue;
            }
        }
        if (!rvalid) {
            if (keep_null) {
                ma_star_update_slot<threadgroup atomic_uint*, RegFile, EvalRegFile>(
                    p, all_chunks, fact_keys, dim_keys, regions, index,
                    local + p.slots * lsw, true, uint(row), rf);
            }
            continue;
        }
        ma_star_update_slot<threadgroup atomic_uint*, RegFile, EvalRegFile>(
            p, all_chunks, fact_keys, dim_keys, regions, index,
            local + uint(rbits) * lsw, true, uint(row), rf);
    }

    if (outside) {
        atomic_store_explicit(tg_outside, 1u, memory_order_relaxed);
        atomic_store_explicit(retry, 1u, memory_order_relaxed);
    }
    if (tid == 0u && atomic_load_explicit(retry, memory_order_relaxed) != 0u) {
        atomic_store_explicit(tg_outside, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(tg_outside, memory_order_relaxed) != 0u) {
        if (record_hll) {
            for (uint s = tid; s < p.slots; s += MA_GPU_THREADS) {
                if (atomic_load_explicit(&local[s * lsw], memory_order_relaxed) != 0u) {
                    ma_sink_hll_record(retry + 1u, ulong(s));
                }
            }
        }
        return;
    }

    const uint count_w = (p.local_slot_words >> 8) & 0xffu;
    const uint vmask_w = (p.local_slot_words >> 16) & 0xffu;
    for (uint s = tid; s <= p.slots; s += MA_GPU_THREADS) {
        if (s == p.slots && !keep_null) continue;
        threadgroup atomic_uint* src = local + s * lsw;
        const uint first = atomic_load_explicit(src, memory_order_relaxed);
        if (first == 0u) continue;
        device atomic_uint* dst = table + ulong(s) * ulong(p.slot_words);
        if (s < p.slots) {
            const ulong key = ulong(s);
            atomic_store_explicit(dst + 0u, uint(key & 0x3ffffful) | 0x80000000u, memory_order_relaxed);
            atomic_store_explicit(dst + 1u, uint((key >> 22) & 0x3ffffful) | 0x80000000u, memory_order_relaxed);
            atomic_store_explicit(dst + 2u, uint((key >> 44) & 0xffffful) | 0x80000000u, memory_order_relaxed);
        }
        ma_sink_guard_max(dst + 3u, first);
        if (need_count) {
            const uint c = atomic_load_explicit(src + count_w, memory_order_relaxed);
            if (c != 0u) atomic_fetch_add_explicit(dst + 4u, c, memory_order_relaxed);
        }
        if (need_vmask) {
            const uint vm = atomic_load_explicit(src + vmask_w, memory_order_relaxed);
            if (vm != 0u) ma_sink_set_mask_bit(dst + 5u, vm);
        }
        for (uint a = 0u; a < p.num_aggs; ++a) {
            const MAExprAggDesc ad = p.aggs[a];
            if (ad.op == MA_SINK_AGG_COUNT_ALL) continue;
            const uint gwo = ad.word_flags & 0xffu;
            const uint lwo = (ad.word_flags >> 8) & 0xffu;
            const bool wrap_64 = (((ad.word_flags >> 16) & MA_SINK_AGG_FLAG_WRAP_64) != 0u);
            if (ad.op == MA_SINK_AGG_COUNT_VALID) {
                const uint cv = atomic_load_explicit(src + lwo, memory_order_relaxed);
                if (cv != 0u) atomic_fetch_add_explicit(dst + gwo, cv, memory_order_relaxed);
            } else if (ad.op == MA_SINK_AGG_SUM_SIGNED || ad.op == MA_SINK_AGG_SUM_UNSIGNED) {
                const uint lo = atomic_load_explicit(src + lwo, memory_order_relaxed);
                const uint hi = atomic_load_explicit(src + lwo + 1u, memory_order_relaxed);
                if (wrap_64) {
                    ma_sink_add_u64(dst + gwo, dst + gwo + 1u, lo, hi);
                } else {
                    const uint top = atomic_load_explicit(src + lwo + 2u, memory_order_relaxed);
                    ma_sink_add_u96(dst + gwo, dst + gwo + 1u, dst + gwo + 2u, lo, hi, top);
                }
            } else if (ad.op == MA_SINK_AGG_MIN || ad.op == MA_SINK_AGG_MAX) {
                if (!ma_sink_is_w8(ad.ptype)) {
                    const uint enc32 = atomic_load_explicit(src + lwo, memory_order_relaxed);
                    if (enc32 != 0u) ma_sink_guard_max(dst + gwo, enc32);
                } else {
                    const uint wrow = atomic_load_explicit(src + lwo + 1u, memory_order_relaxed);
                    if (wrow != 0u) {
                        const bool want_max = (ad.op == MA_SINK_AGG_MAX);
                        const ulong rank = ma_star_eval_rank_u64<EvalRegFile>(
                            p, all_chunks, fact_keys, dim_keys, regions, index,
                            wrow - 1u, ad.src_reg, ad.ptype, want_max);
                        ma_star_cas_max_row_u64<device atomic_uint*, EvalRegFile>(
                            dst + gwo, dst + gwo + 1u, p, all_chunks, fact_keys, dim_keys, regions, index,
                            wrow - 1u, rank, ad.src_reg, ad.ptype, want_max);
                    }
                }
            }
        }
    }

    if (track_pred_err) {
        ma_sink_flush_err_pair(local_pred_div0, local_pred_ovf, &status_words[0], &status_words[1], lane);
    }
    if (track_body_err) {
        ma_sink_flush_err_pair(local_body_div0, local_body_ovf, &status_words[3], &status_words[4], lane);
    }
}

#define MA_DEF_STAR_DENSE(NAME, RF, ERF, ERR)                                                       \
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                               \
kernel void NAME(constant MAStarExprAggParams& p [[buffer(0)]],                                     \
                 device const MAChunk* all_chunks [[buffer(1)]],                                    \
                 device const MAChunk* fact_keys [[buffer(2)]],                                     \
                 device const MAChunk* dim_keys [[buffer(3)]],                                      \
                 device const MAChunk* regions [[buffer(4)]],                                       \
                 device const uint* index [[buffer(5)]],                                            \
                 device atomic_uint* table [[buffer(6)]],                                           \
                 device atomic_uint* retry [[buffer(7)]],                                           \
                 device atomic_uint* status_words [[buffer(8)]],                                    \
                 uint tid [[thread_index_in_threadgroup]],                                          \
                 uint tile [[threadgroup_position_in_grid]],                                        \
                 ushort lane [[thread_index_in_simdgroup]]) {                                       \
    threadgroup atomic_uint local[MA_EXPR_DENSE_TG_WORDS];                                          \
    threadgroup atomic_uint tg_outside;                                                             \
    ma_star_expr_dense_impl<RF, ERF, ERR>(p, all_chunks, fact_keys, dim_keys, regions, index,       \
                                          table, retry, status_words, local, &tg_outside,           \
                                          tid, tile, lane);                                         \
}

MA_DEF_STAR_DENSE(ma_star_expr_dense_r4,     MARegFile4<false>, MARegFile4<false>, false)
MA_DEF_STAR_DENSE(ma_star_expr_dense_r4_err, MARegFile4<true>,  MARegFile4<false>, true)
MA_DEF_STAR_DENSE(ma_star_expr_dense_r8,     MARegFile8<false>, MARegFile8<false>, false)
MA_DEF_STAR_DENSE(ma_star_expr_dense_r8_err, MARegFile8<true>,  MARegFile8<false>, true)
MA_DEF_STAR_DENSE(ma_star_expr_dense,        MARegFile16,       MARegFile16,       true)
#undef MA_DEF_STAR_DENSE

template <typename RegFile, typename EvalRegFile, bool TrackErr>
static inline void ma_star_expr_sparse_impl(constant MAStarExprAggParams& p,
                                            device const MAChunk* all_chunks,
                                            device const MAChunk* fact_keys,
                                            device const MAChunk* dim_keys,
                                            device const MAChunk* regions,
                                            device const uint* index,
                                            device atomic_uint* table,
                                            device atomic_uint* retry,
                                            device atomic_uint* status_words,
                                            uint row,
                                            ushort lane) {
    const bool checked = p.overflow_mode == 0u;
    const bool is_inner = (p.join_kind == MA_JOIN_KIND_INNER);
    const bool track_pred_err = TrackErr && ((p.has_status & MA_SINK_STATUS_PRED_ERR) != 0u);
    const bool track_body_err = TrackErr && ((p.has_status & MA_SINK_STATUS_BODY_ERR) != 0u);

    uint local_pred_div0 = 0u, local_pred_ovf = 0u;
    uint local_body_div0 = 0u, local_body_ovf = 0u;

    bool alive = (ulong(row) < p.lookup.probe_rows) && (atomic_load_explicit(retry, memory_order_relaxed) == 0u);
    RegFile rf;
    rf.valid = 0u;
    if (alive) {
        rf.init(p.num_regs);
        if (p.has_pred != 0u) {
            ma_eval_ssa_range<RegFile, TrackErr, false, false>(ulong(row), 0ul, false, false,
                                                               0u, p.pred_num_insts, checked,
                                                               all_chunks, p.inputs, p.insts, rf);
            if (track_pred_err) {
                const ushort pe = rf.get_e(p.pred_reg);
                if (pe != 0xffffu) {
                    ma_sink_accum_err(pe, row, local_pred_div0, local_pred_ovf);
                    alive = false;
                }
            }
            if (alive && (((rf.valid >> p.pred_reg) & 1u) == 0u || rf.get_b(p.pred_reg) == 0ul)) {
                alive = false;
            }
        }
    }

    uint drow = 0u;
    bool rvalid = false;
    ulong rbits = 0ul;
    bool matched = false;
    if (alive) {
        matched = ma_star_expr_probe_dim(p, fact_keys, dim_keys, regions, index, row, drow, rvalid, rbits);
        if (!matched && is_inner) alive = false;
    }

    if (alive) {
        if (p.total_num_insts > p.pred_num_insts) {
            ma_eval_ssa_range<RegFile, TrackErr, true, false>(ulong(row), ulong(drow), matched, false,
                                                              p.pred_num_insts, p.total_num_insts, checked,
                                                              all_chunks, p.inputs, p.insts, rf);
        }
        if (track_body_err) {
            ushort be = 0xffffu;
            for (uint a = 0u; a < p.num_aggs; ++a) {
                const MAExprAggDesc ad = p.aggs[a];
                if (ad.op != MA_SINK_AGG_COUNT_ALL) be = min(be, rf.get_e(ad.src_reg));
            }
            if (be != 0xffffu) {
                ma_sink_accum_err(be, row, local_body_div0, local_body_ovf);
                alive = false;
            }
        }
    }

    if (alive) {
        if (!rvalid) {
            if ((p.flags & MA_STAR_EXPR_FLAG_KEEP_NULL_KEYS) != 0u) {
                ma_star_update_slot<device atomic_uint*, RegFile, EvalRegFile>(
                    p, all_chunks, fact_keys, dim_keys, regions, index,
                    table + ulong(p.slots) * ulong(p.slot_words), false, row, rf);
            }
        } else {
            const uint mask = p.slots - 1u;
            uint slot_idx = uint(ma_sink_mix64(rbits)) & mask;
            const uint t0 = uint(rbits & 0x3ffffful) | 0x80000000u;
            const uint t1 = uint((rbits >> 22) & 0x3ffffful) | 0x80000000u;
            const uint t2 = uint((rbits >> 44) & 0xffffful) | 0x80000000u;
            bool placed = false;
            for (uint examined = 0u; examined < p.probe_limit; ++examined) {
                device atomic_uint* slot = table + ulong(slot_idx) * ulong(p.slot_words);
                if (ma_sink_claim_owner(slot + 0u, t0) == t0 &&
                    ma_sink_claim_owner(slot + 1u, t1) == t1 &&
                    ma_sink_claim_owner(slot + 2u, t2) == t2) {
                    ma_star_update_slot<device atomic_uint*, RegFile, EvalRegFile>(
                        p, all_chunks, fact_keys, dim_keys, regions, index,
                        slot, false, row, rf);
                    placed = true;
                    break;
                }
                slot_idx = (slot_idx + 1u) & mask;
            }
            if (!placed) atomic_store_explicit(retry, 1u, memory_order_relaxed);
        }
    }

    if (track_pred_err) {
        ma_sink_flush_err_pair(local_pred_div0, local_pred_ovf, &status_words[0], &status_words[1], lane);
    }
    if (track_body_err) {
        ma_sink_flush_err_pair(local_body_div0, local_body_ovf, &status_words[3], &status_words[4], lane);
    }
}

#define MA_DEF_STAR_SPARSE(NAME, RF, ERF, ERR)                                                      \
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                               \
kernel void NAME(constant MAStarExprAggParams& p [[buffer(0)]],                                     \
                 device const MAChunk* all_chunks [[buffer(1)]],                                    \
                 device const MAChunk* fact_keys [[buffer(2)]],                                     \
                 device const MAChunk* dim_keys [[buffer(3)]],                                      \
                 device const MAChunk* regions [[buffer(4)]],                                       \
                 device const uint* index [[buffer(5)]],                                            \
                 device atomic_uint* table [[buffer(6)]],                                           \
                 device atomic_uint* retry [[buffer(7)]],                                           \
                 device atomic_uint* status_words [[buffer(8)]],                                    \
                 uint row [[thread_position_in_grid]],                                              \
                 ushort lane [[thread_index_in_simdgroup]]) {                                       \
    ma_star_expr_sparse_impl<RF, ERF, ERR>(p, all_chunks, fact_keys, dim_keys, regions, index,      \
                                           table, retry, status_words, row, lane);                  \
}

MA_DEF_STAR_SPARSE(ma_star_expr_sparse_r4,     MARegFile4<false>, MARegFile4<false>, false)
MA_DEF_STAR_SPARSE(ma_star_expr_sparse_r4_err, MARegFile4<true>,  MARegFile4<false>, true)
MA_DEF_STAR_SPARSE(ma_star_expr_sparse_r8,     MARegFile8<false>, MARegFile8<false>, false)
MA_DEF_STAR_SPARSE(ma_star_expr_sparse_r8_err, MARegFile8<true>,  MARegFile8<false>, true)
MA_DEF_STAR_SPARSE(ma_star_expr_sparse,        MARegFile16,       MARegFile16,       true)
#undef MA_DEF_STAR_SPARSE
