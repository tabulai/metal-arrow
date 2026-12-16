// Vectorized multi-output SSA expression evaluation, fused filter word
// generation, predicate counting, and specialized register-only binary kernels
// over MAChunk tables.
#include "project_eval.h"

template <typename RegFile, bool TrackErr>
static inline void ma_project_fused_impl(constant MAProjectFusedParams& p,
                                         device const MAChunk* all_chunks,
                                         device atomic_uint* status_words,
                                         threadgroup uint* partials,
                                         uint gid,
                                         uint tid,
                                         ushort lane,
                                         ushort group) {
    const ulong row = ulong(gid);
    const bool in_range = row < p.rows;
    const bool checked = p.overflow_mode == 0u;

    RegFile rf;
    rf.valid = 0u;
    ushort row_err = 0xffffu;

    if (in_range) {
        ma_eval_ssa<RegFile, TrackErr>(row, p.num_insts, p.num_regs, checked, all_chunks, p.inputs, p.insts, rf);
        if (TrackErr) {
            for (uint k = 0; k < p.num_outputs; ++k)
                row_err = min(row_err, rf.get_e(p.outputs[k].src_reg));
        }
    }

    const ulong word_row = (ulong(gid) / 32ul) * 32ul;
    const ulong byte_count = (p.rows + 7ul) / 8ul;
    const ulong byte_first = (ulong(gid) / 32ul) * 4ul;
    const uint active_mask = (word_row < p.rows)
        ? ((p.rows - word_row >= 32ul) ? 0xffffffffu : ((1u << uint(p.rows - word_row)) - 1u))
        : 0u;
    const bool count_nulls = (p.has_status & MA_PROJECT_STATUS_NULL_CNT) != 0u;

    for (uint k = 0; k < p.num_outputs; ++k) {
        const MAProjectOutputDesc out = p.outputs[k];
        const bool valid = in_range && (((rf.valid >> out.src_reg) & 1u) != 0u);
        const ulong bits = valid ? rf.get_b(out.src_reg) : 0ul;

        if (out.out_type == MA_PTYPE_BOOL) {
            const uint bool_vote = uint(ulong(simd_ballot(valid && (bits != 0ul))));
            if (lane == 0 && word_row < p.rows) {
                ma_proj_store_bitmap_word(out.values, byte_first, byte_count, bool_vote);
            }
        } else if (in_range) {
            ma_proj_write_scalar(out.values, row, out.out_type, bits);
        }

        if (out.validity != nullptr) {
            const uint valid_vote = uint(ulong(simd_ballot(valid)));
            uint simd_nulls = 0u;
            if (lane == 0 && word_row < p.rows) {
                ma_proj_store_bitmap_word(out.validity, byte_first, byte_count, valid_vote);
                simd_nulls = popcount((~valid_vote) & active_mask);
            }
            if (count_nulls && out.status_slot >= 3u) {
                if (lane == 0) partials[group] = simd_nulls;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    uint total = 0u;
                    for (uint g = 0u; g < MA_GPU_SIMD_GROUPS; ++g) total += partials[g];
                    if (total) atomic_fetch_add_explicit(&status_words[out.status_slot], total, memory_order_relaxed);
                }
                if (k + 1u < p.num_outputs) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (TrackErr && (p.has_status & MA_PROJECT_STATUS_ERRORS)) {
        const uint inv_row = in_range ? ~uint(row) : 0u;
        const uint max_div0 = simd_max((in_range && row_err != 0xffffu && (row_err & 1u) == 0u) ? inv_row : 0u);
        const uint max_ovf  = simd_max((in_range && row_err != 0xffffu && (row_err & 1u) != 0u) ? inv_row : 0u);
        if (lane == 0 && word_row < p.rows) {
            if (max_div0) atomic_fetch_max_explicit(&status_words[0], max_div0, memory_order_relaxed);
            if (max_ovf)  atomic_fetch_max_explicit(&status_words[1], max_ovf,  memory_order_relaxed);
        }
    }
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_project_fused_r4(constant MAProjectFusedParams& p [[buffer(0)]],
                                device const MAChunk* all_chunks [[buffer(1)]],
                                device atomic_uint* status_words [[buffer(2)]],
                                uint gid [[thread_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]],
                                ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_project_fused_impl<MARegFile4<false>, false>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_project_fused_r4_err(constant MAProjectFusedParams& p [[buffer(0)]],
                                    device const MAChunk* all_chunks [[buffer(1)]],
                                    device atomic_uint* status_words [[buffer(2)]],
                                    uint gid [[thread_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_project_fused_impl<MARegFile4<true>, true>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_project_fused_r8(constant MAProjectFusedParams& p [[buffer(0)]],
                                device const MAChunk* all_chunks [[buffer(1)]],
                                device atomic_uint* status_words [[buffer(2)]],
                                uint gid [[thread_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]],
                                ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_project_fused_impl<MARegFile8<false>, false>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_project_fused_r8_err(constant MAProjectFusedParams& p [[buffer(0)]],
                                    device const MAChunk* all_chunks [[buffer(1)]],
                                    device atomic_uint* status_words [[buffer(2)]],
                                    uint gid [[thread_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_project_fused_impl<MARegFile8<true>, true>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_project_fused(constant MAProjectFusedParams& p [[buffer(0)]],
                             device const MAChunk* all_chunks [[buffer(1)]],
                             device atomic_uint* status_words [[buffer(2)]],
                             uint gid [[thread_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]],
                             ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_project_fused_impl<MARegFile16, true>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

template <typename RegFile, bool TrackErr>
static inline void ma_expr_filter_words_impl(constant MAExprFilterParams& p,
                                             device const MAChunk* all_chunks,
                                             device uint* words,
                                             device uint* counts_raw,
                                             device uchar* mask_validity,
                                             device atomic_uint* status_words,
                                             device const MAChunk* null_cols,
                                             device atomic_uint* null_counts,
                                             threadgroup uint tg_nulls[4][MA_GPU_SIMD_GROUPS],
                                             uint gid,
                                             uint tid,
                                             ushort lane,
                                             ushort group) {
    const ulong row = ulong(gid);
    const bool in_range = row < p.rows;

    RegFile rf;
    rf.valid = 0u;
    ushort row_err = 0xffffu;
    bool pred_valid = false;
    bool pred_true = false;

    if (in_range) {
        ma_eval_ssa<RegFile, TrackErr>(row, p.num_insts, p.num_regs, p.overflow_mode == 0u,
                                       all_chunks, p.inputs, p.insts, rf);
        row_err = TrackErr ? rf.get_e(p.pred_reg) : ushort(0xffffu);
        pred_valid = (!TrackErr || row_err == 0xffffu) && (((rf.valid >> p.pred_reg) & 1u) != 0u);
        pred_true = pred_valid && (rf.get_b(p.pred_reg) != 0ul);
    }

    const bool keep = in_range && (pred_valid ? pred_true : (p.emit_nulls != 0u));
    const uint bits = uint(ulong(simd_ballot(keep)));
    const bool need_valid_vote = (p.write_mask_validity != 0u) ||
                                 (p.inline_null_cols != 0u && p.emit_nulls != 0u);
    const uint valid_vote = need_valid_vote ? uint(ulong(simd_ballot(in_range && pred_valid))) : bits;

    uint max_div0 = 0u, max_ovf = 0u, max_null = 0u;
    if ((p.has_status & (MA_PROJECT_STATUS_ERRORS | MA_PROJECT_STATUS_NULL_EMIT)) != 0u) {
        const uint inv_row = in_range ? ~uint(row) : 0u;
        if (TrackErr && (p.has_status & MA_PROJECT_STATUS_ERRORS)) {
            max_div0 = simd_max((in_range && row_err != 0xffffu && (row_err & 1u) == 0u) ? inv_row : 0u);
            max_ovf  = simd_max((in_range && row_err != 0xffffu && (row_err & 1u) != 0u) ? inv_row : 0u);
        }
        if (p.has_status & MA_PROJECT_STATUS_NULL_EMIT) {
            max_null = simd_max((in_range && (!TrackErr || row_err == 0xffffu) && !pred_valid) ? inv_row : 0u);
        }
    }

    const ulong w = ulong(gid) / 32ul;
    const ulong first_row = w * 32ul;
    const ulong byte_count = (p.rows + 7ul) / 8ul;
    const ulong byte_first = w * 4ul;
    if (lane == 0) {
        if (first_row < p.rows) {
            const uint cnt = popcount(bits);
            words[w] = bits;
            if ((p.has_status & MA_PROJECT_STATUS_COUNTS_U32) != 0u) {
                counts_raw[w] = cnt;
            } else {
                ((device ulong*)counts_raw)[w] = ulong(cnt);
            }
            if (p.write_mask_validity != 0u) {
                ma_proj_store_bitmap_word(mask_validity, byte_first, byte_count, valid_vote);
            }
            if (TrackErr && max_div0) atomic_fetch_max_explicit(&status_words[0], max_div0, memory_order_relaxed);
            if (TrackErr && max_ovf)  atomic_fetch_max_explicit(&status_words[1], max_ovf,  memory_order_relaxed);
            if (max_null) atomic_fetch_max_explicit(&status_words[2], max_null, memory_order_relaxed);
            for (uint m = 0u; m < p.inline_null_cols; ++m) {
                const uint col_v = ma_filter_valid_word(null_cols[m].validity, byte_first, byte_count);
                tg_nulls[m][group] = popcount(bits & ~(valid_vote & col_v));
            }
        } else {
            for (uint m = 0u; m < p.inline_null_cols; ++m) tg_nulls[m][group] = 0u;
        }
    }
    if (p.inline_null_cols != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < p.inline_null_cols) {
            uint total = 0u;
            for (uint g = 0u; g < MA_GPU_SIMD_GROUPS; ++g) total += tg_nulls[tid][g];
            if (total) atomic_fetch_add_explicit(&null_counts[tid], total, memory_order_relaxed);
        }
    }
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_filter_words_r4(constant MAExprFilterParams& p [[buffer(0)]],
                                    device const MAChunk* all_chunks [[buffer(1)]],
                                    device uint* words [[buffer(2)]],
                                    device uint* counts [[buffer(3)]],
                                    device uchar* mask_validity [[buffer(4)]],
                                    device atomic_uint* status_words [[buffer(5)]],
                                    device const MAChunk* null_cols [[buffer(6)]],
                                    device atomic_uint* null_counts [[buffer(7)]],
                                    uint gid [[thread_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint tg_nulls[4][MA_GPU_SIMD_GROUPS];
    ma_expr_filter_words_impl<MARegFile4<false>, false>(p, all_chunks, words, counts, mask_validity, status_words,
                                                        null_cols, null_counts, tg_nulls, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_filter_words_r4_err(constant MAExprFilterParams& p [[buffer(0)]],
                                        device const MAChunk* all_chunks [[buffer(1)]],
                                        device uint* words [[buffer(2)]],
                                        device uint* counts [[buffer(3)]],
                                        device uchar* mask_validity [[buffer(4)]],
                                        device atomic_uint* status_words [[buffer(5)]],
                                        device const MAChunk* null_cols [[buffer(6)]],
                                        device atomic_uint* null_counts [[buffer(7)]],
                                        uint gid [[thread_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]],
                                        ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint tg_nulls[4][MA_GPU_SIMD_GROUPS];
    ma_expr_filter_words_impl<MARegFile4<true>, true>(p, all_chunks, words, counts, mask_validity, status_words,
                                                      null_cols, null_counts, tg_nulls, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_filter_words_r8(constant MAExprFilterParams& p [[buffer(0)]],
                                    device const MAChunk* all_chunks [[buffer(1)]],
                                    device uint* words [[buffer(2)]],
                                    device uint* counts [[buffer(3)]],
                                    device uchar* mask_validity [[buffer(4)]],
                                    device atomic_uint* status_words [[buffer(5)]],
                                    device const MAChunk* null_cols [[buffer(6)]],
                                    device atomic_uint* null_counts [[buffer(7)]],
                                    uint gid [[thread_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint tg_nulls[4][MA_GPU_SIMD_GROUPS];
    ma_expr_filter_words_impl<MARegFile8<false>, false>(p, all_chunks, words, counts, mask_validity, status_words,
                                                        null_cols, null_counts, tg_nulls, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_filter_words_r8_err(constant MAExprFilterParams& p [[buffer(0)]],
                                        device const MAChunk* all_chunks [[buffer(1)]],
                                        device uint* words [[buffer(2)]],
                                        device uint* counts [[buffer(3)]],
                                        device uchar* mask_validity [[buffer(4)]],
                                        device atomic_uint* status_words [[buffer(5)]],
                                        device const MAChunk* null_cols [[buffer(6)]],
                                        device atomic_uint* null_counts [[buffer(7)]],
                                        uint gid [[thread_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]],
                                        ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint tg_nulls[4][MA_GPU_SIMD_GROUPS];
    ma_expr_filter_words_impl<MARegFile8<true>, true>(p, all_chunks, words, counts, mask_validity, status_words,
                                                      null_cols, null_counts, tg_nulls, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_filter_words(constant MAExprFilterParams& p [[buffer(0)]],
                                 device const MAChunk* all_chunks [[buffer(1)]],
                                 device uint* words [[buffer(2)]],
                                 device uint* counts [[buffer(3)]],
                                 device uchar* mask_validity [[buffer(4)]],
                                 device atomic_uint* status_words [[buffer(5)]],
                                 device const MAChunk* null_cols [[buffer(6)]],
                                 device atomic_uint* null_counts [[buffer(7)]],
                                 uint gid [[thread_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint tg_nulls[4][MA_GPU_SIMD_GROUPS];
    ma_expr_filter_words_impl<MARegFile16, true>(p, all_chunks, words, counts, mask_validity, status_words,
                                                 null_cols, null_counts, tg_nulls, gid, tid, lane, group);
}

template <typename RegFile, bool TrackErr>
static inline void ma_expr_count_impl(constant MAExprFilterParams& p,
                                      device const MAChunk* all_chunks,
                                      device atomic_uint* status_words,
                                      threadgroup uint* partials,
                                      uint gid,
                                      uint tid,
                                      ushort lane,
                                      ushort group) {
    const bool checked = p.overflow_mode == 0u;
    const ulong stride = ulong(p.grid_groups) * MA_GPU_THREADS;
    uint selected = 0u;
    uint local_div0 = 0u;
    uint local_ovf = 0u;

    RegFile rf;
    for (ulong row = ulong(gid); row < p.rows; row += stride) {
        ma_eval_ssa<RegFile, TrackErr>(row, p.num_insts, p.num_regs, checked, all_chunks, p.inputs, p.insts, rf);
        const ushort row_err = TrackErr ? rf.get_e(p.pred_reg) : ushort(0xffffu);
        if (TrackErr && row_err != 0xffffu) {
            const uint inv_row = ~uint(row);
            if ((row_err & 1u) == 0u) local_div0 = max(local_div0, inv_row);
            else local_ovf = max(local_ovf, inv_row);
        } else if (((rf.valid >> p.pred_reg) & 1u) != 0u && rf.get_b(p.pred_reg) != 0ul) {
            ++selected;
        }
    }

    ma_add_count(selected, partials, &status_words[2], tid, lane, group);

    if (TrackErr && (p.has_status & MA_PROJECT_STATUS_ERRORS)) {
        const uint max_div0 = simd_max(local_div0);
        const uint max_ovf  = simd_max(local_ovf);
        if (lane == 0) {
            if (max_div0) atomic_fetch_max_explicit(&status_words[0], max_div0, memory_order_relaxed);
            if (max_ovf)  atomic_fetch_max_explicit(&status_words[1], max_ovf,  memory_order_relaxed);
        }
    }
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_count_r4(constant MAExprFilterParams& p [[buffer(0)]],
                             device const MAChunk* all_chunks [[buffer(1)]],
                             device atomic_uint* status_words [[buffer(2)]],
                             uint gid [[thread_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]],
                             ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_expr_count_impl<MARegFile4<false>, false>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_count_r4_err(constant MAExprFilterParams& p [[buffer(0)]],
                                 device const MAChunk* all_chunks [[buffer(1)]],
                                 device atomic_uint* status_words [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_expr_count_impl<MARegFile4<true>, true>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_count_r8(constant MAExprFilterParams& p [[buffer(0)]],
                             device const MAChunk* all_chunks [[buffer(1)]],
                             device atomic_uint* status_words [[buffer(2)]],
                             uint gid [[thread_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]],
                             ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_expr_count_impl<MARegFile8<false>, false>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_count_r8_err(constant MAExprFilterParams& p [[buffer(0)]],
                                 device const MAChunk* all_chunks [[buffer(1)]],
                                 device atomic_uint* status_words [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_expr_count_impl<MARegFile8<true>, true>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_count(constant MAExprFilterParams& p [[buffer(0)]],
                          device const MAChunk* all_chunks [[buffer(1)]],
                          device atomic_uint* status_words [[buffer(2)]],
                          uint gid [[thread_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]],
                          ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_expr_count_impl<MARegFile16, true>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

// ---- Specialized register-only vectorized binary fast kernels ----------------
// Host checks single-chunk, non-null inputs, matching operand/output types, and
// 16-byte buffer offset alignment before dispatching these kernels.

static inline uint ma_bin_f32_scalar(uint op, uint a, uint b) {
    uint r = 0u;
    switch (op) {
    case MA_POP_ADD: r = ma_f32_add_ieee(a, b); break;
    case MA_POP_SUB: r = ma_f32_sub_ieee(a, b); break;
    case MA_POP_MUL: r = ma_f32_mul_ieee(a, b); break;
    default:         r = ma_f32_div_ieee(a, b); break;
    }
    return ma_canon_f32(r);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_project_bin_f32_v4(constant MAProjectBinParams& p [[buffer(0)]],
                                  device const uint* lhs [[buffer(1)]],
                                  device const uint* rhs [[buffer(2)]],
                                  device uint* out [[buffer(3)]],
                                  uint gid [[thread_position_in_grid]]) {
    const ulong base = ulong(gid) * 4ul;
    if (base >= p.rows) return;
    const bool lhs_s = (p.flags & MA_PROJECT_BIN_LHS_SCALAR) != 0u;
    const bool rhs_s = (p.flags & MA_PROJECT_BIN_RHS_SCALAR) != 0u;
    const uint sbits = uint(p.scalar_bits);

    if (base + 4ul <= p.rows) {
        const uint4 ua = lhs_s ? uint4(sbits) : ((device const uint4*)lhs)[gid];
        const uint4 ub = rhs_s ? uint4(sbits) : ((device const uint4*)rhs)[gid];
        if (p.op != MA_POP_DIV) {
            const uint4 ma = ua & 0x7fffffffu;
            const uint4 mb = ub & 0x7fffffffu;
            if (all(ma >= 0x00800000u) && all(ma < 0x7f800000u) &&
                all(mb >= 0x00800000u) && all(mb < 0x7f800000u)) {
                const float4 fa = as_type<float4>(ua);
                const float4 fb = as_type<float4>(ub);
                const float4 fr = p.op == MA_POP_ADD ? (fa + fb)
                                : p.op == MA_POP_SUB ? (fa - fb)
                                                     : (fa * fb);
                const uint4 ur = as_type<uint4>(fr);
                const uint4 mr = ur & 0x7fffffffu;
                if (all(mr >= 0x00800000u) && all(mr < 0x7f800000u)) {
                    ((device uint4*)out)[gid] = ur;
                    return;
                }
            }
        }
        uint4 ur;
        ur.x = ma_bin_f32_scalar(p.op, ua.x, ub.x);
        ur.y = ma_bin_f32_scalar(p.op, ua.y, ub.y);
        ur.z = ma_bin_f32_scalar(p.op, ua.z, ub.z);
        ur.w = ma_bin_f32_scalar(p.op, ua.w, ub.w);
        ((device uint4*)out)[gid] = ur;
        return;
    }

    const uint rem = uint(p.rows - base);
    for (uint i = 0u; i < rem; ++i) {
        const uint a = lhs_s ? sbits : lhs[base + i];
        const uint b = rhs_s ? sbits : rhs[base + i];
        out[base + i] = ma_bin_f32_scalar(p.op, a, b);
    }
}

static inline ulong ma_bin_i64_scalar(uint op, bool is_unsigned, bool checked, ulong a, ulong b, thread bool& ovf) {
    if (is_unsigned) {
        if (op == MA_POP_ADD) {
            const ulong r = a + b;
            if (checked && r < a) ovf = true;
            return r;
        }
        if (op == MA_POP_SUB) {
            if (checked && a < b) ovf = true;
            return a - b;
        }
        const ulong r = a * b;
        if (checked && mulhi(a, b) != 0ul) ovf = true;
        return r;
    }
    const long sa = as_type<long>(a);
    const long sb = as_type<long>(b);
    if (op == MA_POP_ADD) {
        const ulong ur = a + b;
        const long sr = as_type<long>(ur);
        if (checked && (((sa ^ sr) & (sb ^ sr)) < 0l)) ovf = true;
        return ur;
    }
    if (op == MA_POP_SUB) {
        const ulong ur = a - b;
        const long sr = as_type<long>(ur);
        if (checked && (((sa ^ sb) & (sa ^ sr)) < 0l)) ovf = true;
        return ur;
    }
    const ulong ur = a * b;
    const long sr = as_type<long>(ur);
    if (checked && mulhi(sa, sb) != (sr >> 63)) ovf = true;
    return ur;
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_project_bin_i64_v2(constant MAProjectBinParams& p [[buffer(0)]],
                                  device const ulong* lhs [[buffer(1)]],
                                  device const ulong* rhs [[buffer(2)]],
                                  device ulong* out [[buffer(3)]],
                                  device atomic_uint* status_words [[buffer(4)]],
                                  uint gid [[thread_position_in_grid]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    const ulong base = ulong(gid) * 2ul;
    const bool lhs_s = (p.flags & MA_PROJECT_BIN_LHS_SCALAR) != 0u;
    const bool rhs_s = (p.flags & MA_PROJECT_BIN_RHS_SCALAR) != 0u;
    const bool is_unsigned = (p.flags & MA_PROJECT_BIN_UNSIGNED) != 0u;
    const bool checked = (p.flags & MA_PROJECT_BIN_CHECKED) != 0u;
    uint local_ovf = 0u;

    if (base + 2ul <= p.rows) {
        const ulong2 va = lhs_s ? ulong2(p.scalar_bits) : ((device const ulong2*)lhs)[gid];
        const ulong2 vb = rhs_s ? ulong2(p.scalar_bits) : ((device const ulong2*)rhs)[gid];
        bool o0 = false, o1 = false;
        ulong2 vr;
        vr.x = ma_bin_i64_scalar(p.op, is_unsigned, checked, va.x, vb.x, o0);
        vr.y = ma_bin_i64_scalar(p.op, is_unsigned, checked, va.y, vb.y, o1);
        if (checked) {
            if (o0) local_ovf = max(local_ovf, ~uint(base));
            if (o1) local_ovf = max(local_ovf, ~uint(base + 1ul));
        }
        ((device ulong2*)out)[gid] = vr;
    } else if (base < p.rows) {
        const ulong a = lhs_s ? p.scalar_bits : lhs[base];
        const ulong b = rhs_s ? p.scalar_bits : rhs[base];
        bool o0 = false;
        out[base] = ma_bin_i64_scalar(p.op, is_unsigned, checked, a, b, o0);
        if (checked && o0) local_ovf = ~uint(base);
    }

    if (checked) {
        const uint max_ovf = simd_max(local_ovf);
        if (lane == 0 && max_ovf) {
            atomic_fetch_max_explicit(&status_words[1], max_ovf, memory_order_relaxed);
        }
    }
}

static inline uint ma_bin_i32_scalar(uint op, bool is_unsigned, bool checked, uint a, uint b, thread bool& ovf) {
    if (is_unsigned) {
        if (op == MA_POP_ADD) {
            const ulong r = ulong(a) + ulong(b);
            if (checked && r > 0xfffffffful) ovf = true;
            return uint(r);
        }
        if (op == MA_POP_SUB) {
            if (checked && a < b) ovf = true;
            return a - b;
        }
        const ulong r = ulong(a) * ulong(b);
        if (checked && r > 0xfffffffful) ovf = true;
        return uint(r);
    }
    const long sa = long(as_type<int>(a));
    const long sb = long(as_type<int>(b));
    const long r = op == MA_POP_ADD ? (sa + sb)
                 : op == MA_POP_SUB ? (sa - sb)
                                    : (sa * sb);
    if (checked && (r < -2147483648l || r > 2147483647l)) ovf = true;
    return uint(as_type<ulong>(r));
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_project_bin_i32_v4(constant MAProjectBinParams& p [[buffer(0)]],
                                  device const uint* lhs [[buffer(1)]],
                                  device const uint* rhs [[buffer(2)]],
                                  device uint* out [[buffer(3)]],
                                  device atomic_uint* status_words [[buffer(4)]],
                                  uint gid [[thread_position_in_grid]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    const ulong base = ulong(gid) * 4ul;
    const bool lhs_s = (p.flags & MA_PROJECT_BIN_LHS_SCALAR) != 0u;
    const bool rhs_s = (p.flags & MA_PROJECT_BIN_RHS_SCALAR) != 0u;
    const bool is_unsigned = (p.flags & MA_PROJECT_BIN_UNSIGNED) != 0u;
    const bool checked = (p.flags & MA_PROJECT_BIN_CHECKED) != 0u;
    const uint sbits = uint(p.scalar_bits);
    uint local_ovf = 0u;

    if (base + 4ul <= p.rows) {
        const uint4 va = lhs_s ? uint4(sbits) : ((device const uint4*)lhs)[gid];
        const uint4 vb = rhs_s ? uint4(sbits) : ((device const uint4*)rhs)[gid];
        bool o0 = false, o1 = false, o2 = false, o3 = false;
        uint4 vr;
        vr.x = ma_bin_i32_scalar(p.op, is_unsigned, checked, va.x, vb.x, o0);
        vr.y = ma_bin_i32_scalar(p.op, is_unsigned, checked, va.y, vb.y, o1);
        vr.z = ma_bin_i32_scalar(p.op, is_unsigned, checked, va.z, vb.z, o2);
        vr.w = ma_bin_i32_scalar(p.op, is_unsigned, checked, va.w, vb.w, o3);
        if (checked) {
            if (o0) local_ovf = max(local_ovf, ~uint(base));
            if (o1) local_ovf = max(local_ovf, ~uint(base + 1ul));
            if (o2) local_ovf = max(local_ovf, ~uint(base + 2ul));
            if (o3) local_ovf = max(local_ovf, ~uint(base + 3ul));
        }
        ((device uint4*)out)[gid] = vr;
    } else if (base < p.rows) {
        const uint rem = uint(p.rows - base);
        for (uint i = 0u; i < rem; ++i) {
            const uint a = lhs_s ? sbits : lhs[base + i];
            const uint b = rhs_s ? sbits : rhs[base + i];
            bool oi = false;
            out[base + i] = ma_bin_i32_scalar(p.op, is_unsigned, checked, a, b, oi);
            if (checked && oi) local_ovf = max(local_ovf, ~uint(base + i));
        }
    }

    if (checked) {
        const uint max_ovf = simd_max(local_ovf);
        if (lane == 0 && max_ovf) {
            atomic_fetch_max_explicit(&status_words[1], max_ovf, memory_order_relaxed);
        }
    }
}

// ---- S3-f32: Precompiled pure float32 float4 bytecode evaluator -------------
// Zero f64 and zero integer division in call graph. Runs hardware float4
// straight through for normal values (-fno-fast-math -ffp-contract=off) and
// falls back per 4-row tile (or tail row) to exact IEEE-754 RNE scalar ops
// whenever any input or intermediate touches zero, subnormal, Inf, or NaN.

static inline uint ma_fmul32_soft(uint ua, uint ub) {
    const uint sign = (ua ^ ub) & 0x80000000u;
    const uint ea = (ua >> 23) & 0xffu;
    const uint eb = (ub >> 23) & 0xffu;
    const uint fa = ua & 0x7fffffu;
    const uint fb = ub & 0x7fffffu;
    if (ea == 0xffu || eb == 0xffu) {
        if ((ea == 0xffu && fa != 0u) || (eb == 0xffu && fb != 0u)) return 0x7fc00000u;
        if ((ea == 0u && fa == 0u) || (eb == 0u && fb == 0u)) return 0x7fc00000u;
        return sign | 0x7f800000u;
    }
    if ((ea == 0u && fa == 0u) || (eb == 0u && fb == 0u)) return sign;
    int exp_a = int(ea);
    int exp_b = int(eb);
    uint ma = fa;
    uint mb = fb;
    if (ea == 0u) {
        const uint sh = uint(clz(fa)) - 8u;
        ma = fa << sh;
        exp_a = 1 - int(sh);
    } else {
        ma |= 0x800000u;
    }
    if (eb == 0u) {
        const uint sh = uint(clz(fb)) - 8u;
        mb = fb << sh;
        exp_b = 1 - int(sh);
    } else {
        mb |= 0x800000u;
    }
    ulong prod = ulong(ma) * ulong(mb);
    int exp_r = exp_a + exp_b - 127;
    if (prod >= (1ul << 47)) {
        const ulong sticky = prod & 1ul;
        prod = (prod >> 1) | sticky;
        exp_r += 1;
    }
    if (exp_r >= 255) return sign | 0x7f800000u;
    if (exp_r > 0) {
        uint sig = uint(prod >> 23);
        const uint rem = uint(prod & 0x7ffffful);
        if (rem > 0x400000u || (rem == 0x400000u && (sig & 1u) != 0u)) {
            ++sig;
            if (sig == 0x01000000u) {
                sig >>= 1;
                ++exp_r;
                if (exp_r >= 255) return sign | 0x7f800000u;
            }
        }
        return sign | (uint(exp_r) << 23) | (sig & 0x7fffffu);
    }
    if (exp_r <= -24) return sign;
    const uint shift = uint(24 - exp_r); // 24..47
    const uint sig = uint(prod >> shift);
    const ulong low = prod & ((1ul << shift) - 1ul);
    const ulong half_bit = 1ul << (shift - 1u);
    const bool up = (low > half_bit) || (low == half_bit && (sig & 1u) != 0u);
    return sign | (sig + (up ? 1u : 0u));
}

static inline uint ma_f32_mul_pure_ieee(uint ua, uint ub) {
    const uint mag_a = ua & 0x7fffffffu;
    const uint mag_b = ub & 0x7fffffffu;
    if ((mag_a == 0u && mag_b < 0x7f800000u) || (mag_b == 0u && mag_a < 0x7f800000u))
        return (ua ^ ub) & 0x80000000u;
    if ((mag_a - 0x00800000u) < 0x7f000000u && (mag_b - 0x00800000u) < 0x7f000000u) {
        const uint ur = as_type<uint>(as_type<float>(ua) * as_type<float>(ub));
        if (((ur & 0x7fffffffu) - 0x00800000u) < 0x7f000000u) return ur;
    }
    return ma_fmul32_soft(ua, ub);
}

struct MAF32RegFile4 {
    float4 r0, r1, r2, r3;
    inline void init() { r0 = 0.0f; r1 = 0.0f; r2 = 0.0f; r3 = 0.0f; }
    inline float4 get(uint r) const {
        switch (r) {
        case 0u: return r0;
        case 1u: return r1;
        case 2u: return r2;
        default: return r3;
        }
    }
    inline void set(uint r, float4 v) {
        switch (r) {
        case 0u: r0 = v; break;
        case 1u: r1 = v; break;
        case 2u: r2 = v; break;
        default: r3 = v; break;
        }
    }
};

struct MAF32RegFile8 {
    float4 r0, r1, r2, r3, r4, r5, r6, r7;
    inline void init() {
        r0 = 0.0f; r1 = 0.0f; r2 = 0.0f; r3 = 0.0f;
        r4 = 0.0f; r5 = 0.0f; r6 = 0.0f; r7 = 0.0f;
    }
    inline float4 get(uint r) const {
        switch (r) {
        case 0u: return r0;
        case 1u: return r1;
        case 2u: return r2;
        case 3u: return r3;
        case 4u: return r4;
        case 5u: return r5;
        case 6u: return r6;
        default: return r7;
        }
    }
    inline void set(uint r, float4 v) {
        switch (r) {
        case 0u: r0 = v; break;
        case 1u: r1 = v; break;
        case 2u: r2 = v; break;
        case 3u: r3 = v; break;
        case 4u: r4 = v; break;
        case 5u: r5 = v; break;
        case 6u: r6 = v; break;
        default: r7 = v; break;
        }
    }
};

static __attribute__((noinline)) void ma_f32v4_eval_exact_row(constant MAProjectF32V4Params& p, ulong row) {
    uint s[8];
    for (uint i = 0u; i < 8u; ++i) s[i] = 0u;
    for (uint pc = 0u; pc < p.num_insts; ++pc) {
        const MAProjectF32V4Inst ins = p.insts[pc];
        const uint op  = ins.op_regs & 0xffu;
        const uint dst = (ins.op_regs >> 8) & 0x7u;
        const uint r0  = (ins.op_regs >> 14) & 0x7u;
        const uint r1  = (ins.op_regs >> 20) & 0x7u;
        uint res = 0u;
        switch (op) {
        case MA_F32V4_OP_COLUMN: res = ((device const uint*)p.inputs[ins.imm])[row]; break;
        case MA_F32V4_OP_SCALAR: res = ins.imm; break;
        case MA_F32V4_OP_NEG:    res = s[r0] ^ 0x80000000u; break;
        case MA_F32V4_OP_CANON:  res = ma_canon_f32(s[r0]); break;
        case MA_F32V4_OP_ADD:    res = ma_canon_f32(ma_f32_add_ieee(s[r0], s[r1])); break;
        case MA_F32V4_OP_SUB:    res = ma_canon_f32(ma_f32_sub_ieee(s[r0], s[r1])); break;
        case MA_F32V4_OP_MUL:    res = ma_canon_f32(ma_f32_mul_pure_ieee(s[r0], s[r1])); break;
        default:                 res = ma_canon_f32(ma_f32_div_ieee(s[r0], s[r1])); break;
        }
        s[dst] = res;
    }
    for (uint k = 0u; k < p.num_outputs; ++k) {
        ((device uint*)p.outputs[k])[row] = s[p.out_regs[k] & 0x7u];
    }
}

static inline uint4 ma_f32v4_non_normal(uint4 u) {
    return select(uint4(0u), uint4(1u), ((u & 0x7fffffffu) - 0x00800000u) >= 0x7f000000u);
}

static __attribute__((noinline)) uint4 ma_f32v4_div_exact(uint4 a, uint4 b) {
    return uint4(ma_canon_f32(ma_f32_div_ieee(a.x, b.x)),
                 ma_canon_f32(ma_f32_div_ieee(a.y, b.y)),
                 ma_canon_f32(ma_f32_div_ieee(a.z, b.z)),
                 ma_canon_f32(ma_f32_div_ieee(a.w, b.w)));
}

template <typename RegFile>
static inline void ma_project_fused_f32_v4_impl(constant MAProjectF32V4Params& p, uint gid) {
    const ulong base = ulong(gid) * 4ul;
    if (base >= p.rows) return;
    if (base + 4ul <= p.rows) {
        RegFile rf;
        rf.init();
        uint4 bad = uint4(0u);
        for (uint pc = 0u; pc < p.num_insts; ++pc) {
            const MAProjectF32V4Inst ins = p.insts[pc];
            const uint op  = ins.op_regs & 0xffu;
            const uint dst = (ins.op_regs >> 8) & 0x7u;
            const uint r0  = (ins.op_regs >> 14) & 0x7u;
            const uint r1  = (ins.op_regs >> 20) & 0x7u;
            if (op == MA_F32V4_OP_COLUMN) {
                const uint4 u = ((device const uint4*)p.inputs[ins.imm])[gid];
                bad |= ma_f32v4_non_normal(u);
                rf.set(dst, as_type<float4>(u));
            } else if (op == MA_F32V4_OP_SCALAR) {
                const uint4 u = uint4(ins.imm);
                bad |= ma_f32v4_non_normal(u);
                rf.set(dst, as_type<float4>(u));
            } else if (op == MA_F32V4_OP_NEG) {
                const uint4 u = as_type<uint4>(rf.get(r0)) ^ 0x80000000u;
                rf.set(dst, as_type<float4>(u));
            } else if (op == MA_F32V4_OP_CANON) {
                const uint4 u = as_type<uint4>(rf.get(r0));
                bad |= ma_f32v4_non_normal(u);
                rf.set(dst, as_type<float4>(u));
            } else if (op == MA_F32V4_OP_ADD) {
                const float4 r = rf.get(r0) + rf.get(r1);
                bad |= ma_f32v4_non_normal(as_type<uint4>(r));
                rf.set(dst, r);
            } else if (op == MA_F32V4_OP_SUB) {
                const float4 r = rf.get(r0) - rf.get(r1);
                bad |= ma_f32v4_non_normal(as_type<uint4>(r));
                rf.set(dst, r);
            } else if (op == MA_F32V4_OP_MUL) {
                const float4 r = rf.get(r0) * rf.get(r1);
                bad |= ma_f32v4_non_normal(as_type<uint4>(r));
                rf.set(dst, r);
            } else { // MA_F32V4_OP_DIV
                const uint4 r = ma_f32v4_div_exact(as_type<uint4>(rf.get(r0)), as_type<uint4>(rf.get(r1)));
                bad |= ma_f32v4_non_normal(r);
                rf.set(dst, as_type<float4>(r));
            }
        }
        if ((bad.x | bad.y | bad.z | bad.w) == 0u) {
            for (uint k = 0u; k < p.num_outputs; ++k) {
                ((device uint4*)p.outputs[k])[gid] = as_type<uint4>(rf.get(p.out_regs[k]));
            }
            return;
        }
        for (uint i = 0u; i < 4u; ++i) ma_f32v4_eval_exact_row(p, base + i);
        return;
    }
    const uint rem = uint(p.rows - base);
    for (uint i = 0u; i < rem; ++i) ma_f32v4_eval_exact_row(p, base + i);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_project_fused_f32_v4_r4(constant MAProjectF32V4Params& p [[buffer(0)]],
                                       uint gid [[thread_position_in_grid]]) {
    ma_project_fused_f32_v4_impl<MAF32RegFile4>(p, gid);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_project_fused_f32_v4_r8(constant MAProjectF32V4Params& p [[buffer(0)]],
                                       uint gid [[thread_position_in_grid]]) {
    ma_project_fused_f32_v4_impl<MAF32RegFile8>(p, gid);
}
