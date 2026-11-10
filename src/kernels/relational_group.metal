#include "ma_msl.h"
#include "relational_group.h"

static inline bool ma_group_read(device const MAChunk* chunks, uint count, uint row, thread ulong& value) {
    device const MAChunk& chunk = chunks[count == 1 ? 0 : ma_find(chunks, count, row)];
    const ulong local = ulong(row) - chunk.first;
    if (chunk.validity && !ma_bit(chunk.validity, local)) return false;
    value = ((device const ulong*)chunk.values)[local];
    return true;
}

// Atomic modular addition by limb. A carry can arise when adding the lower
// carry to the input limb, or when adding that combined limb to the cell.
template<typename Ptr>
static inline void ma_group_add(Ptr low, Ptr mid, Ptr high, uint a, uint b, uint c) {
    const uint carry = a && atomic_fetch_add_explicit(low, a, memory_order_relaxed) > ~a;
    const uint middle = b + carry;
    c += uint(middle < b);
    if (middle && atomic_fetch_add_explicit(mid, middle, memory_order_relaxed) > ~middle) ++c;
    if (c) atomic_fetch_add_explicit(high, c, memory_order_relaxed);
}

static inline uint ma_claim_owner(device atomic_uint* word_ptr, uint desired) {
    uint current = atomic_load_explicit(word_ptr, memory_order_relaxed);
    while (current == 0u) {
        if (atomic_compare_exchange_weak_explicit(word_ptr, &current, desired,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            return desired;
        }
    }
    return current;
}

kernel void ma_group_i64_dense(constant MAGroupSumParams& p [[buffer(0)]],
                               device const MAChunk* keys [[buffer(1)]],
                               device const MAChunk* values [[buffer(2)]],
                               device MAGroupSlot* out [[buffer(3)]], device atomic_uint* retry [[buffer(4)]],
                               uint tid [[thread_index_in_threadgroup]], uint tile [[threadgroup_position_in_grid]]) {
    threadgroup MAGroupSlot local[MA_GPU_THREADS];
    threadgroup MAGroupSlot local_null;
    threadgroup MAGroupSlot& my = local[tid];
    atomic_store_explicit(&my.first_inv, 0u, memory_order_relaxed);
    atomic_store_explicit(&my.lo, 0u, memory_order_relaxed);
    atomic_store_explicit(&my.mid, 0u, memory_order_relaxed);
    atomic_store_explicit(&my.hi, 0u, memory_order_relaxed);
    atomic_store_explicit(&my.valid_count, 0u, memory_order_relaxed);
    if (tid == 0) {
        atomic_store_explicit(&local_null.first_inv, 0u, memory_order_relaxed);
        atomic_store_explicit(&local_null.lo, 0u, memory_order_relaxed);
        atomic_store_explicit(&local_null.mid, 0u, memory_order_relaxed);
        atomic_store_explicit(&local_null.hi, 0u, memory_order_relaxed);
        atomic_store_explicit(&local_null.valid_count, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong begin = ulong(tile) * MA_GROUP_TILE;
    const ulong end = min(begin + MA_GROUP_TILE, ulong(p.rows));
    bool outside = false;
    for (ulong row = begin + tid; row < end; row += MA_GPU_THREADS) {
        ulong key, value;
        if (!ma_group_read(keys, p.key_chunks, uint(row), key)) {
            if (p.keep_null_keys) {
                atomic_fetch_max_explicit(&local_null.first_inv, ~uint(row), memory_order_relaxed);
                if (ma_group_read(values, p.value_chunks, uint(row), value)) {
                    const uint high = uint(value >> 32);
                    ma_group_add(&local_null.lo, &local_null.mid, &local_null.hi,
                                 uint(value), high, 0u - (high >> 31));
                    atomic_fetch_add_explicit(&local_null.valid_count, 1u, memory_order_relaxed);
                }
            }
            continue;
        }
        if (key >= MA_GPU_THREADS) {
            outside = true;
            continue;
        }
        threadgroup MAGroupSlot& cell = local[uint(key)];
        atomic_fetch_max_explicit(&cell.first_inv, ~uint(row), memory_order_relaxed);
        if (ma_group_read(values, p.value_chunks, uint(row), value)) {
            const uint high = uint(value >> 32);
            ma_group_add(&cell.lo, &cell.mid, &cell.hi, uint(value), high, 0u - (high >> 31));
            atomic_fetch_add_explicit(&cell.valid_count, 1u, memory_order_relaxed);
        }
    }
    if (outside) atomic_store_explicit(retry, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint first = atomic_load_explicit(&my.first_inv, memory_order_relaxed);
    if (first) {
        device MAGroupSlot& dst = out[tid];
        atomic_store_explicit(&dst.tag0, 1u, memory_order_relaxed);
        atomic_store_explicit(&dst.tag1, tid, memory_order_relaxed);
        atomic_store_explicit(&dst.tag2, 0u, memory_order_relaxed);
        atomic_fetch_max_explicit(&dst.first_inv, first, memory_order_relaxed);
        ma_group_add(&dst.lo, &dst.mid, &dst.hi, atomic_load_explicit(&my.lo, memory_order_relaxed),
                     atomic_load_explicit(&my.mid, memory_order_relaxed),
                     atomic_load_explicit(&my.hi, memory_order_relaxed));
        const uint vc = atomic_load_explicit(&my.valid_count, memory_order_relaxed);
        if (vc) atomic_fetch_add_explicit(&dst.valid_count, vc, memory_order_relaxed);
    }
    if (tid == 0 && p.keep_null_keys) {
        const uint nfirst = atomic_load_explicit(&local_null.first_inv, memory_order_relaxed);
        if (nfirst) {
            device MAGroupSlot& dst_null = out[p.slots];
            atomic_store_explicit(&dst_null.tag0, 1u, memory_order_relaxed);
            atomic_fetch_max_explicit(&dst_null.first_inv, nfirst, memory_order_relaxed);
            ma_group_add(&dst_null.lo, &dst_null.mid, &dst_null.hi,
                         atomic_load_explicit(&local_null.lo, memory_order_relaxed),
                         atomic_load_explicit(&local_null.mid, memory_order_relaxed),
                         atomic_load_explicit(&local_null.hi, memory_order_relaxed));
            const uint nvc = atomic_load_explicit(&local_null.valid_count, memory_order_relaxed);
            if (nvc) atomic_fetch_add_explicit(&dst_null.valid_count, nvc, memory_order_relaxed);
        }
    }
}

kernel void ma_group_i64_hash(constant MAGroupSumParams& p [[buffer(0)]],
                              device const MAChunk* keys [[buffer(1)]],
                              device const MAChunk* values [[buffer(2)]],
                              device MAGroupSlot* out [[buffer(3)]], device atomic_uint* retry [[buffer(4)]],
                              uint row [[thread_position_in_grid]]) {
    if (row >= p.rows || atomic_load_explicit(retry, memory_order_relaxed)) return;
    ulong key;
    if (!ma_group_read(keys, p.key_chunks, row, key)) {
        if (!p.keep_null_keys) return;
        device MAGroupSlot& cell = out[p.slots];
        atomic_store_explicit(&cell.tag0, 1u, memory_order_relaxed);
        const uint first_inv = ~row;
        if (atomic_load_explicit(&cell.first_inv, memory_order_relaxed) < first_inv)
            atomic_fetch_max_explicit(&cell.first_inv, first_inv, memory_order_relaxed);
        ulong value;
        if (ma_group_read(values, p.value_chunks, row, value)) {
            const uint high = uint(value >> 32);
            ma_group_add(&cell.lo, &cell.mid, &cell.hi, uint(value), high, 0u - (high >> 31));
            atomic_fetch_add_explicit(&cell.valid_count, 1u, memory_order_relaxed);
        }
        return;
    }
    ulong hash = (key ^ (key >> 33)) * 0xff51afd7ed558ccdUL;
    hash = (hash ^ (hash >> 33)) * 0xc4ceb9fe1a85ec53UL;
    uint slot = uint(hash ^ (hash >> 33)) & (p.slots - 1);
    const uint desired = row + 1u;
    for (uint examined = 0; examined < p.probe_limit; ++examined) {
        device MAGroupSlot& cell = out[slot];
        const uint winner = ma_claim_owner(&cell.tag0, desired);
        bool matched = (winner == desired);
        if (matched) {
            atomic_store_explicit(&cell.tag1, uint(key), memory_order_relaxed);
            atomic_store_explicit(&cell.tag2, uint(key >> 32), memory_order_relaxed);
        } else {
            ulong wkey = 0;
            ma_group_read(keys, p.key_chunks, winner - 1u, wkey);
            matched = (wkey == key);
        }
        if (matched) {
            const uint first_inv = ~row;
            if (atomic_load_explicit(&cell.first_inv, memory_order_relaxed) < first_inv)
                atomic_fetch_max_explicit(&cell.first_inv, first_inv, memory_order_relaxed);
            ulong value;
            if (ma_group_read(values, p.value_chunks, row, value)) {
                const uint high = uint(value >> 32);
                ma_group_add(&cell.lo, &cell.mid, &cell.hi, uint(value), high, 0u - (high >> 31));
                atomic_fetch_add_explicit(&cell.valid_count, 1u, memory_order_relaxed);
            }
            return;
        }
        slot = (slot + 1) & (p.slots - 1);
    }
    atomic_store_explicit(retry, 1u, memory_order_relaxed);
}

// A writer cannot publish an earlier first row after a later one. Avoid an
// atomic RMW for rows which already see an earlier representative.
static inline void ma_code_pair_add(device MACodePairSlot& slot, uint row, int value) {
    const uint first_inv = ~row;
    if (atomic_load_explicit(&slot.first_inv, memory_order_relaxed) < first_inv)
        atomic_fetch_max_explicit(&slot.first_inv, first_inv, memory_order_relaxed);
    if (value == 0) return;
    const uint low = as_type<uint>(value);
    const uint previous = atomic_fetch_add_explicit(&slot.lo, low, memory_order_relaxed);
    const uint high = (value < 0 ? ~0u : 0u) + uint(previous > ~low);
    if (high) atomic_fetch_add_explicit(&slot.hi, high, memory_order_relaxed);
}

template <typename Code>
static inline void ma_code_pair_contiguous(constant MACodePairParams& p, device const MAChunk* key0,
                                           device const MAChunk* key1, device const MAChunk* values,
                                           device MACodePairSlot* slots, device atomic_uint* error, uint row) {
    if (row >= p.rows) return;
    const uint a = uint(((device const Code*)key0[0].values)[row]);
    const uint b = uint(((device const Code*)key1[0].values)[row]);
    if (a >= p.card0 || b >= p.card1) {
        atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    ma_code_pair_add(slots[a * p.card1 + b], row, ((device const int*)values[0].values)[row]);
}

#define MA_CODE_PAIR_CONTIGUOUS(NAME, TYPE)                                                    \
kernel void NAME(constant MACodePairParams& p [[buffer(0)]], device const MAChunk* a [[buffer(1)]], \
                 device const MAChunk* b [[buffer(2)]], device const MAChunk* v [[buffer(3)]], \
                 device MACodePairSlot* slots [[buffer(4)]], device atomic_uint* error [[buffer(5)]], \
                 uint row [[thread_position_in_grid]]) {                                      \
    ma_code_pair_contiguous<TYPE>(p, a, b, v, slots, error, row);                              \
}

MA_CODE_PAIR_CONTIGUOUS(ma_code_pair_sum_w1, char)
MA_CODE_PAIR_CONTIGUOUS(ma_code_pair_sum_w2, short)
MA_CODE_PAIR_CONTIGUOUS(ma_code_pair_sum_w4, int)

static inline bool ma_code_pair_read(device const MAChunk* chunks, uint count, uint width, uint row, thread int& result) {
    device const MAChunk& chunk = chunks[count == 1 ? 0 : ma_find(chunks, count, row)];
    const ulong at = ulong(row) - chunk.first;
    if (chunk.validity && !ma_bit(chunk.validity, at)) return false;
    if (width == 1) result = ((device const char*)chunk.values)[at];
    else if (width == 2) result = ((device const short*)chunk.values)[at];
    else result = ((device const int*)chunk.values)[at];
    return true;
}

kernel void ma_code_pair_sum_general(constant MACodePairParams& p [[buffer(0)]],
                                     device const MAChunk* key0 [[buffer(1)]], device const MAChunk* key1 [[buffer(2)]],
                                     device const MAChunk* values [[buffer(3)]], device MACodePairSlot* slots [[buffer(4)]],
                                     device atomic_uint* error [[buffer(5)]], uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    int a = 0, b = 0, value = 0;
    const bool has_a = ma_code_pair_read(key0, p.key0_chunks, p.key0_width, row, a);
    const bool has_b = ma_code_pair_read(key1, p.key1_chunks, p.key1_width, row, b);
    if ((has_a && uint(a) >= p.card0) || (has_b && uint(b) >= p.card1)) {
        atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    if (!has_a || !has_b) return;
    ma_code_pair_read(values, p.value_chunks, 4, row, value);
    ma_code_pair_add(slots[uint(a) * p.card1 + uint(b)], row, value);
}

// Modular addition across two atomic limbs. Carries from concurrent updates
// commute; the signed int64 result is exact for fewer than 2^32 int32 values.
template<typename Ptr>
static inline void ma_code_sum_add(Ptr low, Ptr high, uint a, uint b) {
    if (a && atomic_fetch_add_explicit(low, a, memory_order_relaxed) > ~a) ++b;
    if (b) atomic_fetch_add_explicit(high, b, memory_order_relaxed);
}

template<typename Code, bool contiguous>
static inline void ma_code_sum_tile(constant MACodeSumParams& p, device const MAChunk* keys, device const MAChunk* values,
                                    device MACodePairSlot* totals, device atomic_uint* error,
                                    threadgroup MACodePairSlot* local, uint tid, uint tile) {
    threadgroup MACodePairSlot& my = local[tid];
    atomic_store_explicit(&my.first_inv, 0u, memory_order_relaxed);
    atomic_store_explicit(&my.lo, 0u, memory_order_relaxed);
    atomic_store_explicit(&my.hi, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong end = min((ulong(tile) + 1) * MA_GROUP_TILE, ulong(p.rows));
    for (ulong at = ulong(tile) * MA_GROUP_TILE + tid; at < end; at += MA_GPU_THREADS) {
        int code = 0, value = 0;
        if (contiguous) code = ((device const Code*)keys[0].values)[at];
        else if (!ma_code_pair_read(keys, p.key_chunks, p.key_width, uint(at), code)) continue;
        if (uint(code) >= p.cardinality) {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
            continue;
        }
        threadgroup MACodePairSlot& dst = local[code];
        atomic_fetch_max_explicit(&dst.first_inv, ~uint(at), memory_order_relaxed);
        if (contiguous) value = ((device const int*)values[0].values)[at];
        else if (!ma_code_pair_read(values, p.value_chunks, 4u, uint(at), value)) continue;
        ma_code_sum_add(&dst.lo, &dst.hi, uint(value), 0u - uint(value < 0));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint first = atomic_load_explicit(&my.first_inv, memory_order_relaxed);
    if (first) {
        device MACodePairSlot& dst = totals[tid];
        atomic_fetch_max_explicit(&dst.first_inv, first, memory_order_relaxed);
        ma_code_sum_add(&dst.lo, &dst.hi, atomic_load_explicit(&my.lo, memory_order_relaxed),
                        atomic_load_explicit(&my.hi, memory_order_relaxed));
    }
}

#define MA_SINGLE_CODE_SUM(NAME, TYPE, CONTIGUOUS)                                                       \
kernel void NAME(constant MACodeSumParams& p [[buffer(0)]], device const MAChunk* keys [[buffer(1)]],     \
                 device const MAChunk* values [[buffer(2)]], device MACodePairSlot* totals [[buffer(3)]], \
                 device atomic_uint* error [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],      \
                 uint tile [[threadgroup_position_in_grid]]) {                                          \
    threadgroup MACodePairSlot local[MA_GPU_THREADS];                                                    \
    ma_code_sum_tile<TYPE, CONTIGUOUS>(p, keys, values, totals, error, local, tid, tile);                  \
}
MA_SINGLE_CODE_SUM(ma_single_code_sum_w1, char, true)
MA_SINGLE_CODE_SUM(ma_single_code_sum_w2, short, true)
MA_SINGLE_CODE_SUM(ma_single_code_sum_w4, int, true)
MA_SINGLE_CODE_SUM(ma_single_code_sum_chunked, int, false)

// ---- Multi-column GPU factorization kernels ---------------------------------

kernel void ma_factorize_norm_float(constant MAFactorizeNormParams& p [[buffer(0)]],
                                    device const MAChunk* chunks [[buffer(1)]],
                                    device uchar* out_validity [[buffer(2)]],
                                    device uchar* out_values [[buffer(3)]],
                                    uint byte_idx [[thread_position_in_grid]]) {
    if (byte_idx >= p.valid_bytes) return;
    uchar mask = 0;
    for (uint bit = 0; bit < 8u; ++bit) {
        const uint row = byte_idx * 8u + bit;
        if (row >= p.rows) break;
        device const MAChunk& ch = chunks[p.chunks == 1 ? 0 : ma_find(chunks, p.chunks, row)];
        const ulong local = ulong(row) - ch.first;
        const bool valid = !ch.validity || ma_bit(ch.validity, local);
        if (p.byte_width == 4u) {
            const uint v = valid ? ((device const uint*)ch.values)[local] : 0u;
            if (valid && (v & 0x7fffffffu) <= 0x7f800000u) {
                mask |= uchar(1u << bit);
                ((device uint*)out_values)[row] = (v == 0x80000000u) ? 0u : v;
            } else {
                ((device uint*)out_values)[row] = 0u;
            }
        } else {
            const ulong v = valid ? ((device const ulong*)ch.values)[local] : 0ul;
            if (valid && (v & 0x7ffffffffffffffful) <= 0x7ff0000000000000ul) {
                mask |= uchar(1u << bit);
                ((device ulong*)out_values)[row] = (v == 0x8000000000000000ul) ? 0ul : v;
            } else {
                ((device ulong*)out_values)[row] = 0ul;
            }
        }
    }
    out_validity[byte_idx] = mask;
}

static inline bool ma_factorize_row_missing(device const MAFactorizeKeyDesc* keys,
                                            device const MAChunk* chunks,
                                            uint num_keys, bool numeric_floats, uint row) {
    for (uint k = 0; k < num_keys; ++k) {
        const MAFactorizeKeyDesc desc = keys[k];
        if (desc.kind == MA_FACTORIZE_KIND_NULL || desc.chunk_count == 0u) return true;
        device const MAChunk* kc = chunks + desc.chunk_offset;
        device const MAChunk& ch = kc[desc.chunk_count == 1u ? 0u : ma_find(kc, desc.chunk_count, row)];
        const ulong local = ulong(row) - ch.first;
        if (ch.validity && !ma_bit(ch.validity, local)) return true;
        if (numeric_floats && desc.kind == MA_FACTORIZE_KIND_FLOAT) {
            if (desc.byte_width == 4u) {
                const uint v = ((device const uint*)ch.values)[local];
                if ((v & 0x7fffffffu) > 0x7f800000u) return true;
            } else {
                const ulong v = ((device const ulong*)ch.values)[local];
                if ((v & 0x7ffffffffffffffful) > 0x7ff0000000000000ul) return true;
            }
        }
    }
    return false;
}

static inline bool ma_factorize_rows_equal(device const MAFactorizeKeyDesc* keys,
                                           device const MAChunk* chunks,
                                           uint num_keys, bool numeric_floats, uint row_a, uint row_b) {
    for (uint k = 0; k < num_keys; ++k) {
        const MAFactorizeKeyDesc desc = keys[k];
        if (desc.kind == MA_FACTORIZE_KIND_NULL || desc.chunk_count == 0u) continue;
        device const MAChunk* kc = chunks + desc.chunk_offset;
        device const MAChunk& ca = kc[desc.chunk_count == 1u ? 0u : ma_find(kc, desc.chunk_count, row_a)];
        device const MAChunk& cb = kc[desc.chunk_count == 1u ? 0u : ma_find(kc, desc.chunk_count, row_b)];
        const ulong la = ulong(row_a) - ca.first;
        const ulong lb = ulong(row_b) - cb.first;
        bool ma = ca.validity && !ma_bit(ca.validity, la);
        bool mb = cb.validity && !ma_bit(cb.validity, lb);
        if (desc.kind == MA_FACTORIZE_KIND_FLOAT) {
            if (desc.byte_width == 4u) {
                uint va = ma ? 0u : ((device const uint*)ca.values)[la];
                uint vb = mb ? 0u : ((device const uint*)cb.values)[lb];
                if (numeric_floats) {
                    if (!ma && (va & 0x7fffffffu) > 0x7f800000u) ma = true;
                    if (!mb && (vb & 0x7fffffffu) > 0x7f800000u) mb = true;
                    if (ma != mb) return false;
                    if (ma) continue;
                    if (va == 0x80000000u) va = 0u;
                    if (vb == 0x80000000u) vb = 0u;
                } else {
                    if (ma != mb) return false;
                    if (ma) continue;
                }
                if (va != vb) return false;
            } else {
                ulong va = ma ? 0ul : ((device const ulong*)ca.values)[la];
                ulong vb = mb ? 0ul : ((device const ulong*)cb.values)[lb];
                if (numeric_floats) {
                    if (!ma && (va & 0x7ffffffffffffffful) > 0x7ff0000000000000ul) ma = true;
                    if (!mb && (vb & 0x7ffffffffffffffful) > 0x7ff0000000000000ul) mb = true;
                    if (ma != mb) return false;
                    if (ma) continue;
                    if (va == 0x8000000000000000ul) va = 0ul;
                    if (vb == 0x8000000000000000ul) vb = 0ul;
                } else {
                    if (ma != mb) return false;
                    if (ma) continue;
                }
                if (va != vb) return false;
            }
            continue;
        }
        if (ma != mb) return false;
        if (ma) continue;
        if (desc.kind == MA_FACTORIZE_KIND_BOOL) {
            if (ma_bit(ca.values, la) != ma_bit(cb.values, lb)) return false;
        } else {
            switch (desc.byte_width) {
            case 1u:
                if (((device const uchar*)ca.values)[la] != ((device const uchar*)cb.values)[lb]) return false;
                break;
            case 2u:
                if (((device const ushort*)ca.values)[la] != ((device const ushort*)cb.values)[lb]) return false;
                break;
            case 4u:
                if (((device const uint*)ca.values)[la] != ((device const uint*)cb.values)[lb]) return false;
                break;
            case 8u:
                if (((device const ulong*)ca.values)[la] != ((device const ulong*)cb.values)[lb]) return false;
                break;
            case 16u: {
                device const ulong* pa = (device const ulong*)ca.values + la * 2ul;
                device const ulong* pb = (device const ulong*)cb.values + lb * 2ul;
                if (pa[0] != pb[0] || pa[1] != pb[1]) return false;
                break;
            }
            default: {
                device const ulong* pa = (device const ulong*)ca.values + la * 4ul;
                device const ulong* pb = (device const ulong*)cb.values + lb * 4ul;
                if (pa[0] != pb[0] || pa[1] != pb[1] || pa[2] != pb[2] || pa[3] != pb[3]) return false;
                break;
            }
            }
        }
    }
    return true;
}

kernel void ma_factorize_mark_runs(constant MAFactorizeParams& p [[buffer(0)]],
                                   device const MAFactorizeKeyDesc* keys [[buffer(1)]],
                                   device const MAChunk* chunks [[buffer(2)]],
                                   device const ulong* sorted_rows [[buffer(3)]],
                                   device uchar* excluded_flags [[buffer(4)]],
                                   device ulong* run_flags [[buffer(5)]],
                                   device atomic_uint* missing_total [[buffer(6)]],
                                   uint idx [[thread_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]],
                                   ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    bool excluded = false;
    if (idx < p.rows) {
        const uint r = uint(sorted_rows[idx]);
        const bool num_flt = p.numeric_floats != 0u;
        excluded = !p.encode_nulls && ma_factorize_row_missing(keys, chunks, p.num_keys, num_flt, r);
        excluded_flags[idx] = uchar(excluded ? 1u : 0u);
        if (excluded) {
            run_flags[idx] = 0ul;
        } else if (idx == 0u) {
            run_flags[idx] = 1ul;
        } else {
            const uint prev_r = uint(sorted_rows[idx - 1u]);
            const bool prev_excl = !p.encode_nulls &&
                                   ma_factorize_row_missing(keys, chunks, p.num_keys, num_flt, prev_r);
            run_flags[idx] = (prev_excl || !ma_factorize_rows_equal(keys, chunks, p.num_keys, num_flt, prev_r, r))
                                 ? 1ul
                                 : 0ul;
        }
    }
    ma_add_count(excluded ? 1u : 0u, partials, missing_total, tid, lane, group);
}

kernel void ma_factorize_collect_reps(constant MAFactorizeParams& p [[buffer(0)]],
                                      device const ulong* sorted_rows [[buffer(1)]],
                                      device const ulong* run_flags [[buffer(2)]],
                                      device const ulong* scan_out [[buffer(3)]],
                                      device ulong* first_reps [[buffer(4)]],
                                      uint idx [[thread_position_in_grid]]) {
    if (idx < p.rows && run_flags[idx]) first_reps[scan_out[idx]] = sorted_rows[idx];
}

kernel void ma_factorize_apply_perm_u32(constant MAFactorizeParams& p [[buffer(0)]],
                                        device const ulong* in_reps [[buffer(1)]],
                                        device const uint* perm [[buffer(2)]],
                                        device ulong* out_reps [[buffer(3)]],
                                        device uint* out_runs_or_remap [[buffer(4)]],
                                        uint c [[thread_position_in_grid]]) {
    if (c >= p.groups) return;
    const uint run_id = perm[c];
    out_reps[c] = in_reps[run_id];
    if (p.has_remap) out_runs_or_remap[run_id] = c;
    else out_runs_or_remap[c] = run_id;
}

kernel void ma_factorize_apply_perm_u64(constant MAFactorizeParams& p [[buffer(0)]],
                                        device const ulong* first_ordered_reps [[buffer(1)]],
                                        device const uint* first_ordered_runs [[buffer(2)]],
                                        device const ulong* ord [[buffer(3)]],
                                        device ulong* final_reps [[buffer(4)]],
                                        device uint* remap [[buffer(5)]],
                                        uint c [[thread_position_in_grid]]) {
    if (c >= p.groups) return;
    const uint src = uint(ord[c]);
    final_reps[c] = first_ordered_reps[src];
    remap[first_ordered_runs[src]] = c;
}

kernel void ma_factorize_scatter_codes(constant MAFactorizeParams& p [[buffer(0)]],
                                       device const ulong* sorted_rows [[buffer(1)]],
                                       device const uchar* excluded_flags [[buffer(2)]],
                                       device const ulong* run_flags [[buffer(3)]],
                                       device const ulong* scan_out [[buffer(4)]],
                                       device const uint* remap [[buffer(5)]],
                                       device long* codes_values [[buffer(6)]],
                                       uint idx [[thread_position_in_grid]]) {
    if (idx >= p.rows) return;
    const ulong r = sorted_rows[idx];
    if (excluded_flags[idx]) {
        codes_values[r] = -1l;
        return;
    }
    const ulong run_id = scan_out[idx] + run_flags[idx] - 1ul;
    codes_values[r] = p.has_remap ? long(remap[run_id]) : long(run_id);
}

kernel void ma_factorize_pack_validity(constant MAFactorizeParams& p [[buffer(0)]],
                                       device long* codes_values [[buffer(1)]],
                                       device uchar* codes_validity [[buffer(2)]],
                                       uint byte_idx [[thread_position_in_grid]]) {
    if (byte_idx >= p.valid_bytes) return;
    uchar mask = 0;
    for (uint bit = 0; bit < 8u; ++bit) {
        const ulong row = ulong(byte_idx) * 8ul + bit;
        if (row >= p.rows) break;
        if (codes_values[row] >= 0) mask |= uchar(1u << bit);
        else codes_values[row] = 0l;
    }
    codes_validity[byte_idx] = mask;
}

// ---- Group CSR and general GPU segment aggregation kernels ------------------

kernel void ma_group_csr_flags(constant MAGroupCsrParams& p [[buffer(0)]],
                               device const long* codes [[buffer(1)]],
                               device ulong* flags [[buffer(2)]],
                               uint r [[thread_position_in_grid]]) {
    if (r < p.rows) flags[r] = codes[r] >= 0 ? 1ul : 0ul;
}

kernel void ma_group_csr_compact(constant MAGroupCsrParams& p [[buffer(0)]],
                                 device const long* codes [[buffer(1)]],
                                 device const ulong* scan_out [[buffer(2)]],
                                 device uint* active_groups [[buffer(3)]],
                                 device ulong* active_rows [[buffer(4)]],
                                 uint r [[thread_position_in_grid]]) {
    if (r < p.rows && codes[r] >= 0) {
        const ulong pos = scan_out[r];
        active_groups[pos] = uint(codes[r]);
        active_rows[pos] = ulong(r);
    }
}

kernel void ma_group_count_all(constant MAGroupCsrParams& p [[buffer(0)]],
                               device const ulong* seg_offsets [[buffer(1)]],
                               device long* out_counts [[buffer(2)]],
                               uint g [[thread_position_in_grid]]) {
    if (g < p.num_groups) out_counts[g] = long(seg_offsets[g + 1u] - seg_offsets[g]);
}

static inline bool ma_payload_row_valid(constant MAGroupPayloadParams& p,
                                        device const MAChunk* chunks, ulong row,
                                        thread device const MAChunk*& chunk_out,
                                        thread ulong& local_out) {
    if (p.chunks == 0u) return false;
    device const MAChunk& ch = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, row)];
    const ulong local = row - ch.first;
    if (ch.validity && !ma_bit(ch.validity, local)) return false;
    if (p.skip_nan) {
        if (p.kind == MA_PAYLOAD_FLOAT32) {
            const uint v = ((device const uint*)ch.values)[local];
            if ((v & 0x7fffffffu) > 0x7f800000u) return false;
        } else if (p.kind == MA_PAYLOAD_FLOAT64) {
            const ulong v = ((device const ulong*)ch.values)[local];
            if ((v & 0x7ffffffffffffffful) > 0x7ff0000000000000ul) return false;
        }
    }
    chunk_out = &ch;
    local_out = local;
    return true;
}

kernel void ma_group_valid_flags(constant MAGroupPayloadParams& p [[buffer(0)]],
                                 device const MAChunk* chunks [[buffer(1)]],
                                 device const ulong* seg_positions [[buffer(2)]],
                                 device ulong* valid_flags [[buffer(3)]],
                                 uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    const ulong r = p.use_positions ? seg_positions[idx] : ulong(idx);
    device const MAChunk* ch = nullptr;
    ulong local = 0;
    valid_flags[idx] = ma_payload_row_valid(p, chunks, r, ch, local) ? 1ul : 0ul;
}

kernel void ma_group_count_valid(constant MAGroupCsrParams& p [[buffer(0)]],
                                 device const ulong* seg_offsets [[buffer(1)]],
                                 device const ulong* prefix_valid [[buffer(2)]],
                                 device long* out_counts [[buffer(3)]],
                                 uint g [[thread_position_in_grid]]) {
    if (g < p.num_groups)
        out_counts[g] = long(prefix_valid[seg_offsets[g + 1u]] - prefix_valid[seg_offsets[g]]);
}

kernel void ma_group_compact_valid_rows(constant MAGroupPayloadParams& p [[buffer(0)]],
                                        device const ulong* seg_positions [[buffer(1)]],
                                        device const ulong* valid_flags [[buffer(2)]],
                                        device const ulong* prefix_valid [[buffer(3)]],
                                        device ulong* valid_rows [[buffer(4)]],
                                        uint idx [[thread_position_in_grid]]) {
    if (idx < p.count && valid_flags[idx]) {
        valid_rows[prefix_valid[idx]] = p.use_positions ? seg_positions[idx] : ulong(idx);
    }
}

kernel void ma_group_first_last_idx(constant MAGroupCsrParams& p [[buffer(0)]],
                                    device const ulong* seg_offsets [[buffer(1)]],
                                    device const ulong* prefix_valid [[buffer(2)]],
                                    device const ulong* valid_rows [[buffer(3)]],
                                    device long* out_idx [[buffer(4)]],
                                    device atomic_uint* null_total [[buffer(5)]],
                                    uint g [[thread_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    bool is_null = false;
    if (g < p.num_groups) {
        const ulong v_lo = prefix_valid[seg_offsets[g]];
        const ulong v_hi = prefix_valid[seg_offsets[g + 1u]];
        if (v_lo == v_hi) {
            out_idx[g] = -1l;
            is_null = true;
        } else {
            out_idx[g] = long(valid_rows[p.op == 0u ? v_lo : (v_hi - 1ul)]);
        }
    }
    ma_add_count(is_null ? 1u : 0u, partials, null_total, tid, lane, group);
}

kernel void ma_group_idx_validity(constant MAGroupCsrParams& p [[buffer(0)]],
                                  device const long* indices [[buffer(1)]],
                                  device uchar* validity [[buffer(2)]],
                                  uint byte_idx [[thread_position_in_grid]]) {
    if (byte_idx >= p.valid_bytes) return;
    uchar mask = 0;
    for (uint bit = 0; bit < 8u; ++bit) {
        const ulong g = ulong(byte_idx) * 8ul + bit;
        if (g >= p.num_groups) break;
        if (indices[g] >= 0) mask |= uchar(1u << bit);
    }
    validity[byte_idx] = mask;
}

kernel void ma_group_gather_payload(constant MAGroupPayloadParams& p [[buffer(0)]],
                                    device const MAChunk* chunks [[buffer(1)]],
                                    device const ulong* seg_positions [[buffer(2)]],
                                    device uchar* out_validity [[buffer(3)]],
                                    device uchar* out_values [[buffer(4)]],
                                    device atomic_uint* null_total [[buffer(5)]],
                                    uint byte_idx [[thread_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    uint nulls = 0;
    if (byte_idx < p.valid_bytes) {
        uchar mask = 0;
        for (uint bit = 0; bit < 8u; ++bit) {
            const ulong pos = ulong(byte_idx) * 8ul + bit;
            if (pos >= p.count) break;
            const ulong r = p.use_positions ? seg_positions[pos] : pos;
            device const MAChunk* ch = nullptr;
            ulong local = 0;
            const bool valid = ma_payload_row_valid(p, chunks, r, ch, local);
            if (valid) mask |= uchar(1u << bit);
            else ++nulls;

            if (p.out_width == 4u) {
                uint out_word = 0u;
                if (valid) {
                    if (p.kind == MA_PAYLOAD_SIGNED) {
                        int sv = 0;
                        if (p.in_width == 1u) sv = int(((device const char*)ch->values)[local]);
                        else if (p.in_width == 2u) sv = int(((device const short*)ch->values)[local]);
                        else sv = ((device const int*)ch->values)[local];
                        out_word = as_type<uint>(sv);
                    } else if (p.kind == MA_PAYLOAD_BOOL) {
                        out_word = ma_bit(ch->values, local) ? 1u : 0u;
                    } else {
                        if (p.in_width == 1u) out_word = uint(((device const uchar*)ch->values)[local]);
                        else if (p.in_width == 2u) out_word = uint(((device const ushort*)ch->values)[local]);
                        else out_word = ((device const uint*)ch->values)[local];
                    }
                }
                ((device uint*)out_values)[pos] = out_word;
            } else {
                ulong out_word = 0ul;
                if (valid) {
                    if (p.kind == MA_PAYLOAD_SIGNED) {
                        long sv = 0l;
                        if (p.in_width == 1u) sv = long(((device const char*)ch->values)[local]);
                        else if (p.in_width == 2u) sv = long(((device const short*)ch->values)[local]);
                        else if (p.in_width == 4u) sv = long(((device const int*)ch->values)[local]);
                        else sv = ((device const long*)ch->values)[local];
                        out_word = as_type<ulong>(sv);
                    } else if (p.kind == MA_PAYLOAD_BOOL) {
                        out_word = ma_bit(ch->values, local) ? 1ul : 0ul;
                    } else {
                        if (p.in_width == 1u) out_word = ulong(((device const uchar*)ch->values)[local]);
                        else if (p.in_width == 2u) out_word = ulong(((device const ushort*)ch->values)[local]);
                        else if (p.in_width == 4u) out_word = ulong(((device const uint*)ch->values)[local]);
                        else out_word = ((device const ulong*)ch->values)[local];
                    }
                }
                ((device ulong*)out_values)[pos] = out_word;
            }
        }
        out_validity[byte_idx] = mask;
    }
    ma_add_count(nulls, partials, null_total, tid, lane, group);
}

kernel void ma_group_narrow_w1(constant MAGroupCsrParams& p [[buffer(0)]],
                               device const uint* src [[buffer(1)]],
                               device uchar* dst [[buffer(2)]],
                               uint g [[thread_position_in_grid]]) {
    if (g < p.num_groups) dst[g] = uchar(src[g]);
}

kernel void ma_group_narrow_w2(constant MAGroupCsrParams& p [[buffer(0)]],
                               device const uint* src [[buffer(1)]],
                               device ushort* dst [[buffer(2)]],
                               uint g [[thread_position_in_grid]]) {
    if (g < p.num_groups) dst[g] = ushort(src[g]);
}

kernel void ma_group_wrap_sum(constant MAGroupCsrParams& p [[buffer(0)]],
                              device const ulong* seg_offsets [[buffer(1)]],
                              device const ulong* prefix_sum [[buffer(2)]],
                              device ulong* out_sums [[buffer(3)]],
                              uint g [[thread_position_in_grid]]) {
    if (g < p.num_groups)
        out_sums[g] = prefix_sum[seg_offsets[g + 1u]] - prefix_sum[seg_offsets[g]];
}

kernel void ma_group_f32_compact(constant MAGroupPayloadParams& p [[buffer(0)]],
                                 device const MAChunk* chunks [[buffer(1)]],
                                 device const ulong* seg_positions [[buffer(2)]],
                                 device const ulong* valid_flags [[buffer(3)]],
                                 device const ulong* prefix_valid [[buffer(4)]],
                                 device float* compact_f32 [[buffer(5)]],
                                 uint idx [[thread_position_in_grid]]) {
    if (idx < p.count && valid_flags[idx]) {
        const ulong r = p.use_positions ? seg_positions[idx] : ulong(idx);
        device const MAChunk& ch = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, r)];
        compact_f32[prefix_valid[idx]] = ((device const float*)ch.values)[r - ch.first];
    }
}

kernel void ma_group_f32_seg_offsets(constant MAGroupCsrParams& p [[buffer(0)]],
                                     device const ulong* seg_offsets [[buffer(1)]],
                                     device const ulong* prefix_valid [[buffer(2)]],
                                     device ulong* valid_seg_offsets [[buffer(3)]],
                                     device ulong* block_counts [[buffer(4)]],
                                     device atomic_uint* max_blocks [[buffer(5)]],
                                     uint g [[thread_position_in_grid]]) {
    if (g > p.num_groups) return;
    const ulong off = prefix_valid[seg_offsets[g]];
    valid_seg_offsets[g] = off;
    if (g < p.num_groups) {
        const ulong next_off = prefix_valid[seg_offsets[g + 1u]];
        const ulong n = next_off > off ? (next_off - off + 63ul) / 64ul : 0ul;
        block_counts[g] = n;
        if (n) atomic_fetch_max_explicit(max_blocks, uint(n), memory_order_relaxed);
    }
}

static inline uint ma_f32_owner_segment(device const ulong* starts, ulong segments, ulong block) {
    ulong low = 0, high = segments;
    while (high - low > 1ul) {
        const ulong mid = (low + high) / 2ul;
        if (starts[mid] <= block) low = mid;
        else high = mid;
    }
    return uint(low);
}

kernel void ma_group_f32_partial(constant MAGroupCsrParams& p [[buffer(0)]],
                                 device const ulong* valid_seg_offsets [[buffer(1)]],
                                 device const ulong* block_starts [[buffer(2)]],
                                 device const float* values [[buffer(3)]],
                                 device float* partials [[buffer(4)]],
                                 device uint* owners [[buffer(5)]],
                                 uint blk [[thread_position_in_grid]]) {
    if (blk >= p.total_blocks) return;
    const uint seg = ma_f32_owner_segment(block_starts, p.num_groups, blk);
    owners[blk] = seg;
    const ulong seg_begin = valid_seg_offsets[seg];
    const ulong seg_end = valid_seg_offsets[seg + 1u];
    const ulong local_b = ulong(blk) - block_starts[seg];
    const ulong lo = seg_begin + local_b * 64ul;
    const ulong hi = min(seg_end, lo + 64ul);
    float acc = as_type<float>(0x80000000u);
    for (ulong i = lo; i < hi; ++i) acc = ma_fadd32_ieee(acc, values[i]);
    partials[blk] = acc;
}

kernel void ma_group_f32_level(constant MAGroupCsrParams& p [[buffer(0)]],
                               device const ulong* block_starts [[buffer(1)]],
                               device const uint* owners [[buffer(2)]],
                               device const float* src [[buffer(3)]],
                               device float* dst [[buffer(4)]],
                               uint blk [[thread_position_in_grid]]) {
    if (blk >= p.total_blocks) return;
    const uint seg = owners[blk];
    const ulong base = block_starts[seg];
    const ulong local_b = ulong(blk) - base;
    ulong cur_n = block_starts[seg + 1u] - base;
    for (uint s = 0; s < p.level; ++s)
        cur_n = cur_n <= 1ul ? cur_n : (cur_n / 2ul + (cur_n & 1ul));
    if (cur_n <= 1ul) {
        if (local_b == 0ul) dst[base] = src[base];
        return;
    }
    if (local_b < cur_n / 2ul) {
        dst[base + local_b] = ma_fadd32_ieee(src[base + 2ul * local_b], src[base + 2ul * local_b + 1ul]);
    } else if ((cur_n & 1ul) && local_b == cur_n / 2ul) {
        dst[base + local_b] = src[base + cur_n - 1ul];
    }
}

kernel void ma_group_f32_write(constant MAGroupCsrParams& p [[buffer(0)]],
                               device const ulong* block_starts [[buffer(1)]],
                               device const float* partials [[buffer(2)]],
                               device float* out [[buffer(3)]],
                               uint g [[thread_position_in_grid]]) {
    if (g >= p.num_groups) return;
    const ulong base = block_starts[g];
    if (block_starts[g + 1u] == base) {
        out[g] = 0.0f;
        return;
    }
    const float v = partials[base];
    out[g] = (as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u ? as_type<float>(0x7fc00000u) : v;
}

