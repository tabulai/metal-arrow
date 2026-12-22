#include <metal_stdlib>
#include "price_totals.h"
#include "tpch_fused.h"
using namespace metal;

inline ulong2 tpch_simd_sum_u64x2(ulong2 value) {
    const uint2 lo = simd_sum(uint2(value) & 0x3ffffffu);
    const uint2 hi = simd_sum(uint2(value >> 26));
    return ulong2(lo) + (ulong2(hi) << 26);
}

inline ulong tpch_simd_sum_u64(ulong value) {
    const uint lo = simd_sum(uint(value) & 0x3ffffffu);
    const uint hi = simd_sum(uint(value >> 26));
    return ulong(lo) + (ulong(hi) << 26);
}

// ============================================================================
// Q01: Fused packed-dict sales reduction (1 dispatch, 720 MB total read vs 2.64 GB!)
// ============================================================================
kernel void ma_q01_packed(constant MAQ01PackedParams& p [[buffer(0)]],
                          device const uint* packed [[buffer(1)]],
                          device const ulong* price [[buffer(2)]],
                          device MAPriceTotal* parts [[buffer(3)]],
                          device atomic_uint* error [[buffer(4)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint simd [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint4 narrow[MA_PRICE_CATEGORIES] = {};
    ulong2 wide[MA_PRICE_CATEGORIES] = {};
    uint invalid = 0u;
    const uint start = group * (MA_GPU_THREADS * MA_PRICE_ROUNDS) + tid;
    for (uint r = 0u; r < MA_PRICE_ROUNDS; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const uint pk = packed[i];
        if (!(pk & 0x80000000u)) continue;
        const uint code = (pk >> 28) & 7u;
        const uint q = (pk >> 16) & 0xfffu;
        const uint d = (pk >> 8) & 0xffu;
        const uint t = pk & 0xffu;
        const ulong v = price[i];
        invalid |= uint(code >= MA_PRICE_CATEGORIES || v > 42949672ul || d > 100u || t > 100u);
        const uint net = uint(v) * (100u - d);
        const ulong gross = ulong(net) * (100u + t);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < MA_PRICE_CATEGORIES; ++k) {
            if (code == k) {
                narrow[k] += uint4(q, uint(v), d, 1u);
                wide[k] += ulong2(net, gross);
            }
        }
    }
    if (invalid) atomic_store_explicit(error, 1u, memory_order_relaxed);
    const uint base = (group * MA_GPU_SIMD_GROUPS + simd) * MA_PRICE_CATEGORIES;
    for (uint k = 0u; k < MA_PRICE_CATEGORIES; ++k) {
        const uint3 n = simd_sum(narrow[k].xzw);
        const ulong2 w = tpch_simd_sum_u64x2(wide[k]);
        const uint upper = simd_sum(narrow[k].y >> 26);
        const uint lower = simd_sum(narrow[k].y & 0x3ffffffu);
        if (lane == 0u)
            parts[base + k] = {w.x, w.y, ulong(lower) + (ulong(upper) << 26), n.x, n.y, n.z, 0u};
    }
}

// ============================================================================
// Q06: Fused packed-byte filtered revenue sum (skips 98.1% of price loads!)
// ============================================================================
kernel void ma_q06_packed(constant MAQ06PackedParams& p [[buffer(0)]],
                          device const uchar* disc_sel [[buffer(1)]],
                          device const ulong* price [[buffer(2)]],
                          device MADiscountTotal* parts [[buffer(3)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint simd [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint start = group * (MA_GPU_THREADS * MA_DISCOUNT_ROUNDS) + tid;
    ulong total = 0ul;
    uint count = 0u;
    uint invalid = 0u;
    for (uint r = 0u; r < MA_DISCOUNT_ROUNDS; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const uchar d = disc_sel[i];
        if (d == 0u) continue;
        // Encoded as discount + 1 (so discount == 0 can also be represented safely!)
        const uint rate = uint(d) - 1u;
        const ulong v = price[i];
        invalid |= uint(v > 0xfffffffful);
        total += ulong(uint(v)) * rate;
        ++count;
    }
    const uint4 sums = simd_sum(uint4(uint(total) & 0x3ffffffu, uint(total >> 26), count, invalid));
    if (lane == 0u)
        parts[group * MA_GPU_SIMD_GROUPS + simd] = {
            ulong(sums.x) + (ulong(sums.y) << 26), sums.z, sums.w};
}

// ============================================================================
// Q02: Fused partsupp semi-join + atomic min cost + compact matching triples
// ============================================================================
kernel void ma_q02_filter_min(constant MAQ02Params& p [[buffer(0)]],
                              device const ulong* ps_partkey [[buffer(1)]],
                              device const ulong* ps_suppkey [[buffer(2)]],
                              device const long* ps_supplycost [[buffer(3)]],
                              device const uint* part_bits [[buffer(4)]],
                              device const uint* supp_bits [[buffer(5)]],
                              device atomic_uint* min_cost [[buffer(6)]],
                              device uint* out_pk [[buffer(7)]],
                              device uint* out_sk [[buffer(8)]],
                              device int* out_cost [[buffer(9)]],
                              device atomic_uint* out_count [[buffer(10)]],
                              device atomic_uint* error [[buffer(11)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid >= p.rows) return;
    const ulong pk = ps_partkey[tid];
    if (pk == 0ul || pk > p.max_partkey) return;
    const uint pki = uint(pk);
    if (!((part_bits[pki >> 5] >> (pki & 31u)) & 1u)) return;
    const ulong sk = ps_suppkey[tid];
    if (sk == 0ul || sk > p.max_suppkey) return;
    const uint ski = uint(sk);
    if (!((supp_bits[ski >> 5] >> (ski & 31u)) & 1u)) return;
    const long cost = ps_supplycost[tid];
    if (cost < 0 || cost > 0x7fffffffL) {
        atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    const uint ucost = uint(cost);
    atomic_fetch_min_explicit(&min_cost[pki], ucost, memory_order_relaxed);
    const uint slot = atomic_fetch_add_explicit(out_count, 1u, memory_order_relaxed);
    if (slot < p.out_capacity) {
        out_pk[slot] = pki;
        out_sk[slot] = ski;
        out_cost[slot] = int(ucost);
    } else {
        atomic_store_explicit(error, 2u, memory_order_relaxed);
    }
}

// Add a 64-bit unsigned value using two 32-bit atomics with overflow checks.
inline void tpch_atomic_add_u64(device atomic_uint* lo_p, device atomic_uint* hi_p,
                                ulong val, device atomic_uint* error) {
    const uint lo = uint(val);
    const uint hi = uint(val >> 32);
    const uint prev_lo = atomic_fetch_add_explicit(lo_p, lo, memory_order_relaxed);
    const uint carry = uint(prev_lo + lo < prev_lo);
    const uint hc = hi + carry;
    if (hc < hi) {
        atomic_store_explicit(error, 2u, memory_order_relaxed);
    } else if (hc) {
        const uint prev_hi = atomic_fetch_add_explicit(hi_p, hc, memory_order_relaxed);
        if (prev_hi + hc < prev_hi)
            atomic_store_explicit(error, 2u, memory_order_relaxed);
    }
}

// Q3 and Q10 retain groups with qualifying rows even if all contributions
// are zero. A positive sum already records a match, so only zeros need a bit.
inline void tpch_add_revenue(uint index, ulong revenue, device atomic_uint* lo,
                             device atomic_uint* hi, device atomic_uint* zero_hits,
                             device atomic_uint* error) {
    if (revenue == 0ul) {
        atomic_fetch_or_explicit(&zero_hits[index >> 5], 1u << (index & 31u), memory_order_relaxed);
    } else {
        tpch_atomic_add_u64(&lo[index], &hi[index], revenue, error);
    }
}

// ============================================================================
// Q03: Open-addressing hash table build (orders) + fused lineitem probe & sum
// ============================================================================
inline uint tpch_hash_u32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

kernel void ma_q03_build_ht(constant MAQ03BuildParams& p [[buffer(0)]],
                            device const ulong* o_key [[buffer(1)]],
                            device const ulong* o_custkey [[buffer(2)]],
                            device const int* o_date [[buffer(3)]],
                            device const int* o_prio [[buffer(4)]],
                            device const uint* cust_bits [[buffer(5)]],
                            device atomic_uint* ht_keys [[buffer(6)]],
                            device int* ht_date [[buffer(7)]],
                            device int* ht_prio [[buffer(8)]],
                            device atomic_uint* order_bits [[buffer(9)]],
                            device atomic_uint* error [[buffer(10)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    const uint mask = p.ht_mask;
    const bool use_const_prio = (p.flags & 1u) != 0u;
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const int dt = o_date[i];
        if (dt >= int(p.cutoff_day)) continue;
        const ulong ck = o_custkey[i];
        if (ck == 0ul || ck > p.max_custkey) continue;
        const uint cki = uint(ck);
        if (!((cust_bits[cki >> 5] >> (cki & 31u)) & 1u)) continue;
        const ulong ok = o_key[i];
        if (ok == 0ul || ok > 0xfffffffful) {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
            continue;
        }
        const uint key = uint(ok);
        if (p.max_orderkey > 0u) {
            if (key > p.max_orderkey) {
                atomic_store_explicit(error, 1u, memory_order_relaxed);
                continue;
            }
            atomic_fetch_or_explicit(&order_bits[key >> 5], 1u << (key & 31u), memory_order_relaxed);
        }
        const int prio = use_const_prio ? int(p.const_prio) : o_prio[i];
        uint slot = tpch_hash_u32(key) & mask;
        bool placed = false;
        for (uint probe = 0u; probe < 128u; ++probe) {
            uint expected = 0u;
            if (atomic_compare_exchange_weak_explicit(&ht_keys[slot], &expected, key,
                                                      memory_order_relaxed, memory_order_relaxed)) {
                ht_date[slot] = dt;
                ht_prio[slot] = prio;
                placed = true;
                break;
            }
            // A weak CAS may fail on an empty slot. A probe stops at that slot.
            if (expected == 0u) continue;
            if (expected == key) {
                atomic_store_explicit(error, 2u, memory_order_relaxed);
                placed = true;
                break;
            }
            slot = (slot + 1u) & mask;
        }
        if (!placed) atomic_store_explicit(error, 3u, memory_order_relaxed);
    }
}

kernel void ma_q03_probe_agg(constant MAQ03Params& p [[buffer(0)]],
                             device const ulong* l_orderkey [[buffer(1)]],
                             device const ulong* l_price [[buffer(2)]],
                             device const uchar* l_factor [[buffer(3)]],
                             device const uint* order_bits [[buffer(4)]],
                             device const uint* ht_keys [[buffer(5)]],
                             device atomic_uint* ht_rev_lo [[buffer(6)]],
                             device atomic_uint* ht_rev_hi [[buffer(7)]],
                             device atomic_uint* zero_hits [[buffer(8)]],
                             device atomic_uint* error [[buffer(9)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    const uint mask = p.ht_mask;
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const uchar factor = l_factor[i];
        if (factor == 255u) continue;
        const ulong ok = l_orderkey[i];
        if (ok == 0ul || ok > 0xfffffffful) continue;
        const uint key = uint(ok);
        if (p.max_orderkey > 0u) {
            if (key > p.max_orderkey) continue;
            if (!((order_bits[key >> 5] >> (key & 31u)) & 1u)) continue;
        }
        uint slot = tpch_hash_u32(key) & mask;
        for (uint probe = 0u; probe < 128u; ++probe) {
            const uint k = ht_keys[slot];
            if (k == 0u) break;
            if (k == key) {
                const ulong v = l_price[i];
                if (v > 0x00fffffffffffffful) {
                    atomic_store_explicit(error, 1u, memory_order_relaxed);
                    break;
                }
                tpch_add_revenue(slot, v * ulong(factor), ht_rev_lo, ht_rev_hi, zero_hits, error);
                break;
            }
            slot = (slot + 1u) & mask;
        }
    }
}

// ============================================================================
// Q04: Dense order bitset build + semi-join + 5-bin priority count
// ============================================================================
kernel void ma_q04_build_orders(constant MAQ04Params& p [[buffer(0)]],
                                device const ulong* o_key [[buffer(1)]],
                                device const uchar* o_prio_qtr [[buffer(2)]],
                                device atomic_uint* order_in_qtr [[buffer(3)]],
                                device atomic_uint* error [[buffer(4)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const uchar pr = o_prio_qtr[i];
        if (pr == 0u) continue;
        if (pr > 5u) {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
            continue;
        }
        const ulong ok = o_key[i];
        if (ok < p.orders.first || ok > p.orders.last) {
            atomic_store_explicit(error, 2u, memory_order_relaxed);
            continue;
        }
        const uint u = uint(ok) - p.orders.first;
        atomic_fetch_or_explicit(&order_in_qtr[u >> 5], 1u << (u & 31u), memory_order_relaxed);
    }
}

kernel void ma_q04_mark_late(constant MAQ04Params& p [[buffer(0)]],
                             device const ulong* l_orderkey [[buffer(1)]],
                             device const uint* late_bits [[buffer(2)]],
                             device const uint* order_in_qtr [[buffer(3)]],
                             device atomic_uint* order_hit [[buffer(4)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        if (!((late_bits[i >> 5] >> (i & 31u)) & 1u)) continue;
        const ulong ok = l_orderkey[i];
        if (ok < p.orders.first || ok > p.orders.last) continue;
        const uint oki = uint(ok) - p.orders.first;
        const uint word_idx = oki >> 5;
        const uint bit = 1u << (oki & 31u);
        if (order_in_qtr[word_idx] & bit) {
            // Avoid redundant atomic writes when already marked!
            const uint cur = atomic_load_explicit(&order_hit[word_idx], memory_order_relaxed);
            if (!(cur & bit))
                atomic_fetch_or_explicit(&order_hit[word_idx], bit, memory_order_relaxed);
        }
    }
}

kernel void ma_q04_count_prio(constant MAQ04Params& p [[buffer(0)]],
                              device const uint* qual_ok [[buffer(1)]],
                              device const uchar* qual_prio [[buffer(2)]],
                              device const uint* order_hit [[buffer(3)]],
                              device atomic_uint* counts [[buffer(4)]],
                              uint tid [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint local_cnt[5] = {0u, 0u, 0u, 0u, 0u};
    if (tid < p.rows) {
        const uint ok = qual_ok[tid];
        const uint oki = ok - p.orders.first;
        if (ok >= p.orders.first && ok <= p.orders.last && ((order_hit[oki >> 5] >> (oki & 31u)) & 1u)) {
            const uchar pr = qual_prio[tid];
            if (pr < 5u) local_cnt[pr] = 1u;
        }
    }
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 5u; ++k) {
        const uint s = simd_sum(local_cnt[k]);
        if (lane == 0u && s) atomic_fetch_add_explicit(&counts[k], s, memory_order_relaxed);
    }
}

kernel void ma_q04_count_prio_direct(constant MAQ04Params& p [[buffer(0)]],
                                     device const ulong* o_key [[buffer(1)]],
                                     device const uchar* o_prio_qtr [[buffer(2)]],
                                     device const uint* order_hit [[buffer(3)]],
                                     device atomic_uint* counts [[buffer(4)]],
                                     uint group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    uint local_cnt[5] = {0u, 0u, 0u, 0u, 0u};
    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const uchar pr = o_prio_qtr[i];
        if (pr == 0u || pr > 5u) continue;
        const ulong ok = o_key[i];
        if (ok >= p.orders.first && ok <= p.orders.last) {
            const uint u = uint(ok) - p.orders.first;
            if ((order_hit[u >> 5] >> (u & 31u)) & 1u) local_cnt[pr - 1u] += 1u;
        }
    }
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 5u; ++k) {
        const uint s = simd_sum(local_cnt[k]);
        if (lane == 0u && s) atomic_fetch_add_explicit(&counts[k], s, memory_order_relaxed);
    }
}

// ============================================================================
// Q05: Fused dense order_nat + supp_nat join and per-nation revenue sum
// ============================================================================
kernel void ma_q05_join_agg(constant MAQ05Params& p [[buffer(0)]],
                            device const ulong* l_orderkey [[buffer(1)]],
                            device const ulong* l_suppkey [[buffer(2)]],
                            device const ulong* l_price [[buffer(3)]],
                            device const uchar* l_factor [[buffer(4)]],
                            device const uchar* order_nat [[buffer(5)]],
                            device const uchar* supp_nat [[buffer(6)]],
                            device ulong* parts [[buffer(7)]],
                            device atomic_uint* error [[buffer(8)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    ulong sums[MA_Q05_MAX_BINS] = {};
    uint invalid = 0u;
    const uint start = group * (MA_GPU_THREADS * MA_TPCH_ROUNDS) + tid;
    for (uint r = 0u; r < MA_TPCH_ROUNDS; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const ulong ok = l_orderkey[i];
        if (ok < p.orders.first || ok > p.orders.last) continue;
        const uchar onat = order_nat[uint(ok) - p.orders.first];
        if (onat == 0u) continue;
        const ulong sk = l_suppkey[i];
        if (sk == 0ul || sk > p.max_suppkey) continue;
        if (supp_nat[uint(sk)] != onat) continue;
        const ulong v = l_price[i];
        invalid |= uint(v > 0xfffffffful);
        const uint bin = uint(onat) - 1u;
        const ulong rev = ulong(uint(v)) * ulong(l_factor[i]);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < MA_Q05_MAX_BINS; ++k) {
            if (bin == k) sums[k] += rev;
        }
    }
    if (invalid) atomic_store_explicit(error, 1u, memory_order_relaxed);
    const uint base = (group * MA_GPU_SIMD_GROUPS + simd) * p.num_bins;
    for (uint k = 0u; k < p.num_bins; ++k) {
        const ulong s = tpch_simd_sum_u64(sums[k]);
        if (lane == 0u) parts[base + k] = s;
    }
}

inline void tpch_tg_add_u64(threadgroup atomic_uint* lo_p, threadgroup atomic_uint* hi_p, ulong val) {
    const uint lo = uint(val);
    const uint hi = uint(val >> 32);
    const uint prev_lo = atomic_fetch_add_explicit(lo_p, lo, memory_order_relaxed);
    const uint carry = uint(prev_lo + lo < prev_lo);
    const uint hc = hi + carry;
    if (hc) atomic_fetch_add_explicit(hi_p, hc, memory_order_relaxed);
}

// ============================================================================
// Q07: Fused 2-nation directional 2-year shipping volume reduction (4 bins)
// ============================================================================
kernel void ma_q07_join_agg(constant MAQ07Params& p [[buffer(0)]],
                            device const ulong* l_orderkey [[buffer(1)]],
                            device const ulong* l_suppkey [[buffer(2)]],
                            device const ulong* l_price [[buffer(3)]],
                            device const uchar* l_pack [[buffer(4)]],
                            device const uchar* order_nat [[buffer(5)]],
                            device const uchar* supp_nat [[buffer(6)]],
                            device ulong* parts [[buffer(7)]],
                            device atomic_uint* error [[buffer(8)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    ulong sums[4] = {0ul, 0ul, 0ul, 0ul};
    uint invalid = 0u;
    const uint start = group * (MA_GPU_THREADS * MA_TPCH_ROUNDS) + tid;
    for (uint r = 0u; r < MA_TPCH_ROUNDS; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const uchar pk = l_pack[i];
        if (pk == 0u) continue;
        const ulong sk = l_suppkey[i];
        if (sk == 0ul || sk > p.max_suppkey) continue;
        const uchar sn = supp_nat[uint(sk)];
        if (sn == 0u) continue;
        const ulong ok = l_orderkey[i];
        if (ok < p.orders.first || ok > p.orders.last) continue;
        const uchar cn = order_nat[uint(ok) - p.orders.first];
        if (cn == 0u || cn == sn) continue;
        const ulong v = l_price[i];
        invalid |= uint(v > 0xfffffffful);
        const uint yr = uint(pk >> 7);
        const uint factor = uint(pk & 0x7fu);
        const ulong rev = ulong(uint(v)) * ulong(factor);
        const uint bin = ((sn == 1u) ? 0u : 2u) + yr;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            if (bin == k) sums[k] += rev;
        }
    }
    if (invalid) atomic_store_explicit(error, 1u, memory_order_relaxed);
    const uint base = (group * MA_GPU_SIMD_GROUPS + simd) * 4u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const ulong s = tpch_simd_sum_u64(sums[k]);
        if (lane == 0u) parts[base + k] = s;
    }
}

// ============================================================================
// Q08: Fused national market share (part_bits rejects 99.3% in L1!)
// ============================================================================
kernel void ma_q08_join_agg(constant MAQ08Params& p [[buffer(0)]],
                            device const ulong* l_partkey [[buffer(1)]],
                            device const ulong* l_suppkey [[buffer(2)]],
                            device const ulong* l_orderkey [[buffer(3)]],
                            device const ulong* l_price [[buffer(4)]],
                            device const uchar* l_factor [[buffer(5)]],
                            device const uint* part_bits [[buffer(6)]],
                            device const uchar* supp_cls [[buffer(7)]],
                            device const uchar* order_yr [[buffer(8)]],
                            device ulong* parts [[buffer(9)]],
                            device atomic_uint* error [[buffer(10)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    ulong sums[4] = {0ul, 0ul, 0ul, 0ul}; // [tot_y0, tgt_y0, tot_y1, tgt_y1]
    uint invalid = 0u;
    const uint start = group * (MA_GPU_THREADS * MA_TPCH_ROUNDS) + tid;
    for (uint r = 0u; r < MA_TPCH_ROUNDS; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const ulong pk = l_partkey[i];
        if (pk == 0ul || pk > p.max_partkey) continue;
        const uint pki = uint(pk);
        if (!((part_bits[pki >> 5] >> (pki & 31u)) & 1u)) continue;
        const ulong ok = l_orderkey[i];
        if (ok < p.orders.first || ok > p.orders.last) continue;
        const uchar yr = order_yr[uint(ok) - p.orders.first];
        if (yr == 0u) continue;
        const ulong sk = l_suppkey[i];
        if (sk == 0ul || sk > p.max_suppkey) continue;
        const uchar sc = supp_cls[uint(sk)];
        if (sc == 0u) continue;
        const bool is_tgt = (sc == 2u);
        const ulong v = l_price[i];
        invalid |= uint(v > 0xfffffffful);
        const ulong rev = ulong(uint(v)) * ulong(l_factor[i]);
        if (yr == 1u) {
            sums[0] += rev;
            if (is_tgt) sums[1] += rev;
        } else {
            sums[2] += rev;
            if (is_tgt) sums[3] += rev;
        }
    }
    if (invalid) atomic_store_explicit(error, 1u, memory_order_relaxed);
    const uint base = (group * MA_GPU_SIMD_GROUPS + simd) * 4u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const ulong s = tpch_simd_sum_u64(sums[k]);
        if (lane == 0u) parts[base + k] = s;
    }
}

// ============================================================================
// Q09: Zero-hash flat green-part bucket build + TG-SRAM (rev, cost) profit agg
// ============================================================================
kernel void ma_q09_build_green_ps(constant MAQ09BuildParams& p [[buffer(0)]],
                                  device const ulong* ps_pk [[buffer(1)]],
                                  device const ulong* ps_sk [[buffer(2)]],
                                  device const long* ps_cost [[buffer(3)]],
                                  device const uint* green_id [[buffer(4)]],
                                  device atomic_uint* green_cnt [[buffer(5)]],
                                  device uint* green_sk [[buffer(6)]],
                                  device uint* green_cost [[buffer(7)]],
                                  device atomic_uint* error [[buffer(8)]],
                                  uint tid [[thread_position_in_grid]]) {
    if (tid >= p.rows) return;
    const ulong pk = ps_pk[tid];
    if (pk == 0ul || pk > p.max_partkey) return;
    const uint gid = green_id[uint(pk)];
    if (gid == 0u) return;
    const ulong sk = ps_sk[tid];
    const long cst = ps_cost[tid];
    if (sk == 0ul || sk > p.max_suppkey || cst < 0 || cst > 0x7fffffffL) {
        atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    const uint idx = gid - 1u;
    const uint slot = atomic_fetch_add_explicit(&green_cnt[idx], 1u, memory_order_relaxed);
    if (slot < MA_Q09_MAX_SUPP_PER_PART) {
        green_sk[idx * MA_Q09_MAX_SUPP_PER_PART + slot] = uint(sk);
        green_cost[idx * MA_Q09_MAX_SUPP_PER_PART + slot] = uint(cst);
    } else {
        atomic_store_explicit(error, 2u, memory_order_relaxed);
    }
}

kernel void ma_q09_join_agg(constant MAQ09ProbeParams& p [[buffer(0)]],
                            device const ulong* l_pk [[buffer(1)]],
                            device const ulong* l_sk [[buffer(2)]],
                            device const ulong* l_ok [[buffer(3)]],
                            device const ulong* l_price [[buffer(4)]],
                            device const ushort* l_pack [[buffer(5)]],
                            device const uint* green_id [[buffer(6)]],
                            device const uint* green_cnt [[buffer(7)]],
                            device const uint* green_sk [[buffer(8)]],
                            device const uint* green_cost [[buffer(9)]],
                            device const uchar* supp_nat [[buffer(10)]],
                            device const uchar* order_yr [[buffer(11)]],
                            device atomic_uint* out_rlo [[buffer(12)]],
                            device atomic_uint* out_rhi [[buffer(13)]],
                            device atomic_uint* out_clo [[buffer(14)]],
                            device atomic_uint* out_chi [[buffer(15)]],
                            device atomic_uint* out_cnt [[buffer(16)]],
                            device atomic_uint* error [[buffer(17)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint MAX_BINS = MA_Q09_MAX_NATIONS * MA_Q09_MAX_YEARS; // 512 bins
    threadgroup atomic_uint tg_rlo[MAX_BINS];
    threadgroup atomic_uint tg_rhi[MAX_BINS];
    threadgroup atomic_uint tg_clo[MAX_BINS];
    threadgroup atomic_uint tg_chi[MAX_BINS];
    threadgroup atomic_uint tg_cnt[MAX_BINS];

    const uint nbins = p.num_nations * p.num_years;
    for (uint b = tid; b < nbins; b += MA_GPU_THREADS) {
        atomic_store_explicit(&tg_rlo[b], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_rhi[b], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_clo[b], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_chi[b], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_cnt[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint start = group * (MA_GPU_THREADS * MA_TPCH_ROUNDS) + tid;
    uint invalid = 0u;
    for (uint r = 0u; r < MA_TPCH_ROUNDS; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const ulong pk = l_pk[i];
        if (pk == 0ul || pk > p.max_partkey) continue;
        const uint gid = green_id[uint(pk)];
        if (gid == 0u) continue;
        const ulong sk = l_sk[i];
        if (sk == 0ul || sk > p.max_suppkey) continue;
        const uint ski = uint(sk);
        const uint idx = gid - 1u;
        const uint cnt = green_cnt[idx];
        // The build flags oversized lists. Both kernels run before the
        // host checks that flag, so never probe past the allocated slots.
        if (cnt > MA_Q09_MAX_SUPP_PER_PART) continue;
        const uint base = idx * MA_Q09_MAX_SUPP_PER_PART;
        uint scost = 0u;
        bool found = false;
        for (uint k = 0u; k < cnt; ++k) {
            if (green_sk[base + k] == ski) {
                scost = green_cost[base + k];
                found = true;
                break;
            }
        }
        if (!found) continue;
        const ulong ok = l_ok[i];
        if (ok < p.orders.first || ok > p.orders.last) continue;
        const uchar yoff = order_yr[uint(ok) - p.orders.first];
        const uchar nat = supp_nat[ski];
        if (yoff == 0u || nat == 0u) continue;
        const uint bin = uint(nat - 1u) * p.num_years + uint(yoff - 1u);
        const ulong v = l_price[i];
        invalid |= uint(v > 0xfffffffful || bin >= nbins);
        const ushort pk16 = l_pack[i];
        const uint factor = uint(pk16 & 0xffu);
        const uint qty = uint(pk16 >> 8);
        const ulong rev = ulong(uint(v)) * ulong(factor);
        const ulong cst = ulong(scost) * ulong(qty) * 100ul;
        tpch_tg_add_u64(&tg_rlo[bin], &tg_rhi[bin], rev);
        tpch_tg_add_u64(&tg_clo[bin], &tg_chi[bin], cst);
        atomic_fetch_add_explicit(&tg_cnt[bin], 1u, memory_order_relaxed);
    }
    if (invalid) atomic_store_explicit(error, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < nbins; b += MA_GPU_THREADS) {
        const uint c = atomic_load_explicit(&tg_cnt[b], memory_order_relaxed);
        if (!c) continue;
        const ulong rv = ulong(atomic_load_explicit(&tg_rlo[b], memory_order_relaxed)) |
                         (ulong(atomic_load_explicit(&tg_rhi[b], memory_order_relaxed)) << 32);
        const ulong cv = ulong(atomic_load_explicit(&tg_clo[b], memory_order_relaxed)) |
                         (ulong(atomic_load_explicit(&tg_chi[b], memory_order_relaxed)) << 32);
        tpch_atomic_add_u64(&out_rlo[b], &out_rhi[b], rv, error);
        tpch_atomic_add_u64(&out_clo[b], &out_chi[b], cv, error);
        atomic_fetch_add_explicit(&out_cnt[b], c, memory_order_relaxed);
    }
}

// ============================================================================
// Q10: GPU quarter-orders HT build + lineitem probe into dense cust_rev[max_ck+1]
// ============================================================================
kernel void ma_q10_build_ht(constant MAQ10BuildParams& p [[buffer(0)]],
                            device const ulong* o_key [[buffer(1)]],
                            device const ulong* o_custkey [[buffer(2)]],
                            device const int* o_date [[buffer(3)]],
                            device atomic_uint* ht_keys [[buffer(4)]],
                            device uint* ht_ck [[buffer(5)]],
                            device atomic_uint* order_bits [[buffer(6)]],
                            device atomic_uint* error [[buffer(7)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    const uint mask = p.ht_mask;
    const int sday = int(p.start_day);
    const int eday = int(p.end_day);
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const int dt = o_date[i];
        if (dt < sday || dt >= eday) continue;
        const ulong ok = o_key[i];
        const ulong ck = o_custkey[i];
        if (ok == 0ul || ok > 0xfffffffful || ck == 0ul || ck > p.max_custkey) {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
            continue;
        }
        const uint key = uint(ok);
        if (p.max_orderkey > 0u) {
            if (key > p.max_orderkey) {
                atomic_store_explicit(error, 1u, memory_order_relaxed);
                continue;
            }
            atomic_fetch_or_explicit(&order_bits[key >> 5], 1u << (key & 31u), memory_order_relaxed);
        }
        uint slot = tpch_hash_u32(key) & mask;
        bool placed = false;
        for (uint probe = 0u; probe < 128u; ++probe) {
            uint expected = 0u;
            if (atomic_compare_exchange_weak_explicit(&ht_keys[slot], &expected, key,
                                                      memory_order_relaxed, memory_order_relaxed)) {
                ht_ck[slot] = uint(ck);
                placed = true;
                break;
            }
            // Retry a spurious failure without leaving a hole in the probe chain.
            if (expected == 0u) continue;
            if (expected == key) {
                atomic_store_explicit(error, 2u, memory_order_relaxed);
                placed = true;
                break;
            }
            slot = (slot + 1u) & mask;
        }
        if (!placed) atomic_store_explicit(error, 3u, memory_order_relaxed);
    }
}

kernel void ma_q10_probe_agg(constant MAQ10ProbeParams& p [[buffer(0)]],
                             device const ulong* l_orderkey [[buffer(1)]],
                             device const ulong* l_price [[buffer(2)]],
                             device const uchar* l_factor [[buffer(3)]],
                             device const uint* order_bits [[buffer(4)]],
                             device const uint* ht_keys [[buffer(5)]],
                             device const uint* ht_ck [[buffer(6)]],
                             device atomic_uint* cust_rev_lo [[buffer(7)]],
                             device atomic_uint* cust_rev_hi [[buffer(8)]],
                             device atomic_uint* zero_hits [[buffer(9)]],
                             device atomic_uint* error [[buffer(10)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    const uint mask = p.ht_mask;
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const uchar factor = l_factor[i];
        if (factor == 255u) continue;
        const ulong ok = l_orderkey[i];
        if (ok == 0ul || ok > 0xfffffffful) continue;
        const uint key = uint(ok);
        if (p.max_orderkey > 0u) {
            if (key > p.max_orderkey) continue;
            if (!((order_bits[key >> 5] >> (key & 31u)) & 1u)) continue;
        }
        uint slot = tpch_hash_u32(key) & mask;
        for (uint probe = 0u; probe < 128u; ++probe) {
            const uint k = ht_keys[slot];
            if (k == 0u) break;
            if (k == key) {
                const ulong v = l_price[i];
                if (v > 0x00fffffffffffffful) {
                    atomic_store_explicit(error, 1u, memory_order_relaxed);
                    break;
                }
                const uint ck = ht_ck[slot];
                tpch_add_revenue(ck, v * ulong(factor), cust_rev_lo, cust_rev_hi, zero_hits, error);
                break;
            }
            slot = (slot + 1u) & mask;
        }
    }
}

// ============================================================================
// Q11: Merged GPU partsupp semi-join + dense per-part sum + grand total
// ============================================================================
kernel void ma_q11_agg(constant MAQ11Params& p [[buffer(0)]],
                       device const ulong* ps_pk [[buffer(1)]],
                       device const ulong* ps_sk [[buffer(2)]],
                       device const long* ps_cost [[buffer(3)]],
                       device const ushort* ps_qty [[buffer(4)]],
                       device const uint* supp_bits [[buffer(5)]],
                       device atomic_uint* part_lo [[buffer(6)]],
                       device atomic_uint* part_hi [[buffer(7)]],
                       device atomic_uint* total_lo [[buffer(8)]],
                       device atomic_uint* total_hi [[buffer(9)]],
                       device atomic_uint* error [[buffer(10)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    ulong local_tot = 0ul;
    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const ulong sk = ps_sk[i];
        if (sk == 0ul || sk > p.max_suppkey) continue;
        const uint ski = uint(sk);
        if (!((supp_bits[ski >> 5] >> (ski & 31u)) & 1u)) continue;
        const ulong pk = ps_pk[i];
        const long cst = ps_cost[i];
        const uint qty = uint(ps_qty[i]);
        if (pk > 0ul && pk <= p.max_partkey && cst >= 0 && cst <= 0x7fffffffL) {
            const ulong v = ulong(cst) * ulong(qty);
            if (v < (1ul << 50)) {
                tpch_atomic_add_u64(&part_lo[uint(pk)], &part_hi[uint(pk)], v, error);
                local_tot += v;
            } else {
                atomic_store_explicit(error, 2u, memory_order_relaxed);
            }
        } else {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
        }
    }
    const uint s0 = simd_sum(uint(local_tot) & 0x3ffffffu);
    const uint s1 = simd_sum(uint(local_tot >> 26) & 0x3ffffffu);
    const uint s2 = simd_sum(uint(local_tot >> 52));
    if (lane == 0u) {
        const ulong s = ulong(s0) + (ulong(s1) << 26) + (ulong(s2) << 52);
        if (s) tpch_atomic_add_u64(total_lo, total_hi, s, error);
    }
}

// Q11 compact-hits path: gathers ps_cost ONLY for the ~4% nation-filtered rows + extracts winners on GPU!
kernel void ma_q11_agg_hits(constant MAQ11HitsParams& p [[buffer(0)]],
                            device const uint* hit_row [[buffer(1)]],
                            device const uint* hit_pk [[buffer(2)]],
                            device const ushort* hit_qty [[buffer(3)]],
                            device const long* ps_cost [[buffer(4)]],
                            device atomic_uint* part_lo [[buffer(5)]],
                            device atomic_uint* part_hi [[buffer(6)]],
                            device atomic_uint* total_lo [[buffer(7)]],
                            device atomic_uint* total_hi [[buffer(8)]],
                            device atomic_uint* error [[buffer(9)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    ulong local_tot = 0ul;
    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.hit_count) break;
        const uint row = hit_row[i];
        const uint pk = hit_pk[i];
        const uint qty = uint(hit_qty[i]);
        const long cst = ps_cost[row];
        if (pk > 0u && pk <= p.max_partkey && cst >= 0 && cst <= 0x7fffffffL) {
            const ulong v = ulong(cst) * ulong(qty);
            if (v < (1ul << 50)) {
                tpch_atomic_add_u64(&part_lo[pk], &part_hi[pk], v, error);
                local_tot += v;
            } else {
                atomic_store_explicit(error, 2u, memory_order_relaxed);
            }
        } else {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
        }
    }
    const uint s0 = simd_sum(uint(local_tot) & 0x3ffffffu);
    const uint s1 = simd_sum(uint(local_tot >> 26) & 0x3ffffffu);
    const uint s2 = simd_sum(uint(local_tot >> 52));
    if (lane == 0u) {
        const ulong s = ulong(s0) + (ulong(s1) << 26) + (ulong(s2) << 52);
        if (s) tpch_atomic_add_u64(total_lo, total_hi, s, error);
    }
}

kernel void ma_q11_extract_winners(constant MAQ11HitsParams& p [[buffer(0)]],
                                   device const uint* part_lo [[buffer(1)]],
                                   device const uint* part_hi [[buffer(2)]],
                                   device const uint* total_lo [[buffer(3)]],
                                   device const uint* total_hi [[buffer(4)]],
                                   device uint* out_pk [[buffer(5)]],
                                   device ulong* out_val [[buffer(6)]],
                                   device atomic_uint* out_cnt [[buffer(7)]],
                                   device atomic_uint* error [[buffer(8)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const ulong total = ulong(total_lo[0]) | (ulong(total_hi[0]) << 32);
    const ulong thresh = total / p.threshold_div;
    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    for (uint r = 0u; r < 4u; ++r) {
        const uint pk = start + r * MA_GPU_THREADS;
        bool keep = false;
        ulong v = 0ul;
        if (pk <= p.max_partkey) {
            v = ulong(part_lo[pk]) | (ulong(part_hi[pk]) << 32);
            if (v > thresh) {
                if (v > 0x7ffffffffffffffful) {
                    atomic_store_explicit(error, 3u, memory_order_relaxed);
                } else {
                    keep = true;
                }
            }
        }
        const uint vote = uint(simd_vote::vote_t(simd_ballot(keep)));
        if (!vote) continue;
        const uint n_keep = popcount(vote);
        uint base = 0u;
        if (lane == 0u) base = atomic_fetch_add_explicit(out_cnt, n_keep, memory_order_relaxed);
        base = simd_broadcast(base, 0u);
        if (keep) {
            const uint off = popcount(vote & ((1u << lane) - 1u));
            const uint pos = base + off;
            if (pos < p.max_out) {
                out_pk[pos] = pk;
                out_val[pos] = v;
            } else {
                atomic_store_explicit(error, 4u, memory_order_relaxed);
            }
        }
    }
}

// ============================================================================
// Q12: GPU 2-bit orders priority map + compacted candidate probe (4 counters)
// ============================================================================
kernel void ma_q12_build_orders(constant MAQ12BuildParams& p [[buffer(0)]],
                                device const ulong* o_key [[buffer(1)]],
                                device const uchar* o_is_hi [[buffer(2)]],
                                device atomic_uint* order_cls [[buffer(3)]],
                                device atomic_uint* error [[buffer(4)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const ulong ok = o_key[i];
        if (ok < p.orders.first || ok > p.orders.last) {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
            continue;
        }
        const uint u = uint(ok) - p.orders.first;
        const uint sh = (u & 15u) * 2u;
        const uint bits = (o_is_hi[i] ? 2u : 1u) << sh;
        const uint prev = atomic_fetch_or_explicit(&order_cls[u >> 4], bits, memory_order_relaxed);
        if ((prev >> sh) & 3u) atomic_store_explicit(error, 2u, memory_order_relaxed);
    }
}

kernel void ma_q12_probe_compact(constant MAQ12ProbeParams& p [[buffer(0)]],
                                 device const ulong* l_orderkey [[buffer(1)]],
                                 device const uint* packed_cand [[buffer(2)]],
                                 device const uint* order_cls [[buffer(3)]],
                                 device atomic_uint* counts [[buffer(4)]],
                                 uint tid [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint4 local_c = uint4(0u); // [m0_hi, m0_lo, m1_hi, m1_lo]
    if (tid < p.count) {
        const uint pk = packed_cand[tid];
        const uint row = pk >> 2;
        const uint m = pk & 3u;
        const ulong ok = l_orderkey[row];
        if (ok >= p.orders.first && ok <= p.orders.last) {
            const uint oki = uint(ok) - p.orders.first;
            const uint cls = (order_cls[oki >> 4] >> ((oki & 15u) * 2u)) & 3u;
            if (cls != 0u) {
                const bool is_hi = (cls == 2u);
                if (m == 1u) {
                    local_c.x = uint(is_hi);
                    local_c.y = uint(!is_hi);
                } else if (m == 2u) {
                    local_c.z = uint(is_hi);
                    local_c.w = uint(!is_hi);
                }
            }
        }
    }
    const uint4 s = simd_sum(local_c);
    if (lane == 0u) {
        if (s.x) atomic_fetch_add_explicit(&counts[0], s.x, memory_order_relaxed);
        if (s.y) atomic_fetch_add_explicit(&counts[1], s.y, memory_order_relaxed);
        if (s.z) atomic_fetch_add_explicit(&counts[2], s.z, memory_order_relaxed);
        if (s.w) atomic_fetch_add_explicit(&counts[3], s.w, memory_order_relaxed);
    }
}

// ============================================================================
// Q13: Customer distribution (coalesced uint4 w1 filter + 1-walk subtraction + TG-SRAM hist)
// ============================================================================
inline uint ma_q13_load_u32_ua(device const uchar* p) {
    const ulong addr = ulong(p);
    const uint mis = uint(addr & 3ul);
    device const uint* a = (device const uint*)(addr & ~3ul);
    if (mis == 0u) return a[0];
    const uint sh = mis * 8u;
    return (a[0] >> sh) | (a[1] << (32u - sh));
}

inline bool ma_q13_valid_hdr(device const uchar* rbuf, uint blen, uint pos, thread uint& nxt) {
    if (pos + 4u > blen) return false;
    const uint sl = ma_q13_load_u32_ua(rbuf + pos);
    if (sl > 4096u || pos + 4u + sl > blen) return false;
    nxt = pos + 4u + sl;
    return true;
}

inline bool ma_q13_match_word(device const uchar* s, uint len, constant ma_u32* w_words, uint wlen,
                              uint start_pos, thread uint& found_pos) {
    if (wlen == 0u || start_pos + wlen > len) return false;
    const uchar b0 = uchar(w_words[0] & 0xffu);
    const uchar b1 = (wlen >= 2u) ? uchar((w_words[0] >> 8) & 0xffu) : b0;
    const uint lim = len - wlen;
    for (uint q = start_pos; q <= lim; ++q) {
        if (s[q] != b0) continue;
        if (wlen >= 2u && s[q + 1u] != b1) continue;
        bool ok = true;
        for (uint k = 2u; k < wlen; ++k) {
            const uchar wb = uchar((w_words[k >> 2] >> ((k & 3u) * 8u)) & 0xffu);
            if (s[q + k] != wb) { ok = false; break; }
        }
        if (ok) {
            found_pos = q;
            return true;
        }
    }
    return false;
}

// Count ALL orders unconditionally into cust_cnt[] (~0.7 ms, overlaps CPU o_comment decode!).
kernel void ma_q13_count_all(constant MAQ13CountParams& p [[buffer(0)]],
                             device const ulong* o_custkey [[buffer(1)]],
                             device atomic_uint* cust_cnt [[buffer(2)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const ulong ck = o_custkey[i];
        if (ck > 0ul && ck <= p.max_custkey) {
            atomic_fetch_add_explicit(&cust_cnt[uint(ck)], 1u, memory_order_relaxed);
        }
    }
}

// 100% coalesced 64B/thread uint4 scan over ocmt_buf[byte_base .. byte_base + batch_bytes):
// sets 1 bit per 64-byte chunk where w1 starts (4X fewer TGs, eliminates redundant w4 loads!).
kernel void ma_q13_find_w1_coal(constant MAQ13FindW1Params& p [[buffer(0)]],
                                device const uchar* ocmt_buf [[buffer(1)]],
                                device atomic_uint* chunk_bits [[buffer(2)]],
                                uint tid [[thread_position_in_grid]]) {
    const uint wbase = tid * 16u;
    if (wbase >= p.n_words) return;
    device const uchar* base = ocmt_buf + p.byte_base;
    device const uint* words = (device const uint*)base;
    device const uint4* words4 = (device const uint4*)words;
    const uint tgt = p.w1_u32;
    const uint lim = (p.batch_bytes >= p.w1_len) ? (p.batch_bytes - p.w1_len + 1u) : 0u;

    uint4 cur = words4[tid * 4u];
    uint4 nxt = (wbase + 4u < p.n_words) ? words4[tid * 4u + 1u] : uint4(0u);
    #pragma clang loop unroll(full)
    for (uint seg = 0u; seg < 4u; ++seg) {
        const uint sb = wbase + seg * 4u;
        if (sb >= p.n_words) break;
        const uint w4 = (seg < 3u) ? nxt.x : ((sb + 4u < p.n_words) ? words[sb + 4u] : 0u);
        const uint ws[5] = {cur.x, cur.y, cur.z, cur.w, w4};
        bool hit = false;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint a = ws[j], b = ws[j + 1u];
            if (a == tgt || ((a >> 8) | (b << 24)) == tgt ||
                ((a >> 16) | (b << 16)) == tgt || ((a >> 24) | (b << 8)) == tgt) {
                hit = true;
            }
        }
        if (hit) {
            const uint b0 = sb * 4u;
            const uint b_end = min(b0 + 16u, lim);
            for (uint pos = b0; pos < b_end; ++pos) {
                bool ok = true;
                for (uint k = 0u; k < p.w1_len; ++k) {
                    const uchar wb = uchar((p.w1_words[k >> 2] >> ((k & 3u) * 8u)) & 0xffu);
                    if (base[pos + k] != wb) { ok = false; break; }
                }
                if (ok) {
                    const uint ch = uint((p.byte_base + ulong(pos)) >> 6);
                    atomic_fetch_or_explicit(&chunk_bits[ch >> 5], 1u << (ch & 31u), memory_order_relaxed);
                }
            }
        }
        if (seg < 3u) {
            cur = nxt;
            if (seg < 2u) {
                const uint n_idx = tid * 4u + seg + 2u;
                nxt = ((wbase + (seg + 2u) * 4u) < p.n_words) ? words4[n_idx] : uint4(0u);
            }
        }
    }
}

// Completion-order per-RG coalesced uint4 w1 scanner: allows submitting ANY completed subset of RGs
// immediately without waiting for straggling E-cores on earlier RG indices!
// Params reuse MAQ13FindW1Params: byte_base = rg_start, n_words = rg_count, batch_bytes = tgs_per_rg.
kernel void ma_q13_find_w1_rgs(constant MAQ13FindW1Params& p [[buffer(0)]],
                               device const MAQ13RgDesc* rgs [[buffer(1)]],
                               device const uchar* ocmt_buf [[buffer(2)]],
                               device atomic_uint* chunk_bits [[buffer(3)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint tgs_per_rg = p.batch_bytes;
    const uint rg_i = group / tgs_per_rg;
    if (rg_i >= p.n_words) return;
    const uint local_tg = group - rg_i * tgs_per_rg;
    const MAQ13RgDesc rg = rgs[uint(p.byte_base) + rg_i];
    // Align scan range down to 16B boundary inside this RG's 2048B-aligned slot (buffer has 64B tail pad).
    const ulong base_off = rg.byte_off & ~15ul;
    const uint lead = uint(rg.byte_off - base_off);
    const uint span_bytes = (lead + rg.byte_len + 15u) & ~15u;
    const uint n_w = span_bytes >> 2;
    const uint lim = (lead + rg.byte_len >= p.w1_len) ? (lead + rg.byte_len - p.w1_len + 1u) : 0u;
    device const uchar* base = ocmt_buf + base_off;
    device const uint* words = (device const uint*)base;
    device const uint4* words4 = (device const uint4*)words;
    const uint tgt = p.w1_u32;

    const uint total_threads = tgs_per_rg * MA_GPU_THREADS;
    const uint lane_id = local_tg * MA_GPU_THREADS + tid;
    for (uint q4 = lane_id; q4 * 4u < n_w; q4 += total_threads) {
        const uint sb = q4 * 4u;
        const uint4 v = words4[q4];
        const uint w4 = (sb + 4u < n_w) ? words[sb + 4u] : 0u;
        const uint ws[5] = {v.x, v.y, v.z, v.w, w4};
        bool hit = false;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint a = ws[j], b = ws[j + 1u];
            if (a == tgt || ((a >> 8) | (b << 24)) == tgt ||
                ((a >> 16) | (b << 16)) == tgt || ((a >> 24) | (b << 8)) == tgt) {
                hit = true;
            }
        }
        if (hit) {
            const uint b0 = max(sb * 4u, lead);
            const uint b_end = min(sb * 4u + 16u, lim);
            for (uint pos = b0; pos < b_end; ++pos) {
                bool ok = true;
                for (uint k = 0u; k < p.w1_len; ++k) {
                    const uchar wb = uchar((p.w1_words[k >> 2] >> ((k & 3u) * 8u)) & 0xffu);
                    if (base[pos + k] != wb) { ok = false; break; }
                }
                if (ok) {
                    const uint ch = uint((base_off + ulong(pos)) >> 6);
                    atomic_fetch_or_explicit(&chunk_bits[ch >> 5], 1u << (ch & 31u), memory_order_relaxed);
                }
            }
        }
    }
}

// Single-walk self-synchronizing GPU RG parser + subtraction of ONLY the ~1% excluded rows!
// Skips 91% of strings with 1 L1-hot bit test on chunk_bits[] (ZERO character reads on skipped strings!),
// caches excluded local row offsets in registers during Step 2 (ZERO second pass over ocmt_buf!).
kernel void ma_q13_walk_sub(constant MAQ13ScanParams& p [[buffer(0)]],
                            device const MAQ13RgDesc* rgs [[buffer(1)]],
                            device const uchar* ocmt_buf [[buffer(2)]],
                            device const uint* chunk_bits [[buffer(3)]],
                            device const ulong* o_custkey [[buffer(4)]],
                            device atomic_uint* cust_cnt [[buffer(5)]],
                            device atomic_uint* error [[buffer(6)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    if (group >= p.rg_count) return;
    threadgroup uint tg_start[MA_GPU_THREADS];
    threadgroup uint tg_simd_sums[MA_GPU_SIMD_GROUPS];
    threadgroup atomic_uint tg_bad;

    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);
    const MAQ13RgDesc rg = rgs[p.rg_start + group];
    const uint blen = rg.byte_len;
    device const uchar* rbuf = ocmt_buf + rg.byte_off;

    // Step 1: Self-synchronize 256 chunk boundaries (~13 KB per thread).
    uint s_off = blen;
    if (blen < 4096u) {
        s_off = (tid == 0u) ? 0u : blen;
    } else if (tid == 0u) {
        s_off = 0u;
    } else {
        const uint target = uint((ulong(blen) * ulong(tid)) / ulong(MA_GPU_THREADS));
        const uint scan_lim = min(target + 1024u, blen);
        uint found = blen;
        for (uint pos = target; pos + 4u <= scan_lim; ++pos) {
            uint p1 = 0u, p2 = 0u, p3 = 0u;
            if (ma_q13_valid_hdr(rbuf, blen, pos, p1)) {
                if (p1 == blen) { found = pos; break; }
                if (ma_q13_valid_hdr(rbuf, blen, p1, p2)) {
                    if (p2 == blen) { found = pos; break; }
                    if (ma_q13_valid_hdr(rbuf, blen, p2, p3)) { found = pos; break; }
                }
            }
        }
        s_off = found;
    }
    tg_start[tid] = s_off;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Single walk of [s_off, end_off): prove exact continuity, count rows, AND record
    // the ~2-3 excluded local row indices directly in registers (overflow falls back to Step 3)!
    const uint end_off = (tid + 1u < MA_GPU_THREADS) ? tg_start[tid + 1u] : blen;
    uint my_rows = 0u;
    uint excl_local[16];
    uint n_excl = 0u;
    bool overflow_excl = false;
    if (s_off > end_off) {
        atomic_store_explicit(&tg_bad, 1u, memory_order_relaxed);
    } else {
        uint off = s_off;
        while (off < end_off) {
            if (off + 4u > end_off) {
                atomic_store_explicit(&tg_bad, 1u, memory_order_relaxed);
                break;
            }
            const uint sl = ma_q13_load_u32_ua(rbuf + off);
            const ulong g_beg = rg.byte_off + ulong(off + 4u);
            const ulong g_end = g_beg + ulong(sl);
            off += 4u + sl;
            if (sl >= p.w1_len + p.w2_len) {
                const uint c0 = uint(g_beg >> 6);
                const uint c1 = uint((g_end > g_beg ? (g_end - 1ul) : g_beg) >> 6);
                bool maybe = ((chunk_bits[c0 >> 5] >> (c0 & 31u)) & 1u) != 0u;
                if (!maybe && c1 != c0) {
                    maybe = ((chunk_bits[c1 >> 5] >> (c1 & 31u)) & 1u) != 0u;
                    if (!maybe && c1 > c0 + 1u) {
                        for (uint c = c0 + 1u; c < c1; ++c) {
                            if ((chunk_bits[c >> 5] >> (c & 31u)) & 1u) { maybe = true; break; }
                        }
                    }
                }
                if (maybe) {
                    device const uchar* sptr = ocmt_buf + g_beg;
                    uint p1 = 0u, p2 = 0u;
                    if (ma_q13_match_word(sptr, sl, p.w1_words, p.w1_len, 0u, p1) &&
                        ma_q13_match_word(sptr, sl, p.w2_words, p.w2_len, p1 + p.w1_len, p2)) {
                        if (n_excl < 16u) excl_local[n_excl++] = my_rows;
                        else overflow_excl = true;
                    }
                }
            }
            ++my_rows;
        }
        if (off != end_off) atomic_store_explicit(&tg_bad, 1u, memory_order_relaxed);
    }

    const uint simd_excl = simd_prefix_exclusive_sum(my_rows);
    const uint simd_tot = simd_broadcast(simd_excl + my_rows, MA_GPU_SIMD_WIDTH - 1u);
    if (lane == 0u) tg_simd_sums[simd] = simd_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint group_off = 0u;
    for (uint s = 0u; s < simd; ++s) group_off += tg_simd_sums[s];
    const uint row_start = group_off + simd_excl;
    if (tid == MA_GPU_THREADS - 1u && row_start + my_rows != rg.rows) {
        atomic_store_explicit(&tg_bad, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {
        if (tid == 0u) atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }

    // Step 3: Subtract ONLY the excluded rows (~2.6 per thread -> ZERO ocmt_buf reread!).
    if (!overflow_excl) {
        for (uint e = 0u; e < n_excl; ++e) {
            const ulong ck = o_custkey[rg.row_base + row_start + excl_local[e]];
            if (ck > 0ul && ck <= p.max_custkey) {
                atomic_fetch_sub_explicit(&cust_cnt[uint(ck)], 1u, memory_order_relaxed);
            }
        }
    } else {
        uint off = s_off;
        uint r = rg.row_base + row_start;
        for (uint k = 0u; k < my_rows; ++k) {
            const uint sl = ma_q13_load_u32_ua(rbuf + off);
            const ulong g_beg = rg.byte_off + ulong(off + 4u);
            off += 4u + sl;
            if (sl >= p.w1_len + p.w2_len) {
                device const uchar* sptr = ocmt_buf + g_beg;
                uint p1 = 0u, p2 = 0u;
                if (ma_q13_match_word(sptr, sl, p.w1_words, p.w1_len, 0u, p1) &&
                    ma_q13_match_word(sptr, sl, p.w2_words, p.w2_len, p1 + p.w1_len, p2)) {
                    const ulong ck = o_custkey[r];
                    if (ck > 0ul && ck <= p.max_custkey) {
                        atomic_fetch_sub_explicit(&cust_cnt[uint(ck)], 1u, memory_order_relaxed);
                    }
                }
            }
            ++r;
        }
    }
}

inline uint ma_q13_sync_at(device const uchar* rbuf, uint blen, uint gtid, uint total_th) {
    if (blen < 32768u) return (gtid == 0u) ? 0u : blen;
    if (gtid == 0u) return 0u;
    if (gtid >= total_th) return blen;
    const uint target = uint((ulong(blen) * ulong(gtid)) / ulong(total_th));
    const uint scan_lim = min(target + 1024u, blen);
    for (uint pos = target; pos + 4u <= scan_lim; ++pos) {
        uint p1 = 0u, p2 = 0u, p3 = 0u;
        if (ma_q13_valid_hdr(rbuf, blen, pos, p1)) {
            if (p1 == blen) return pos;
            if (ma_q13_valid_hdr(rbuf, blen, p1, p2)) {
                if (p2 == blen) return pos;
                if (ma_q13_valid_hdr(rbuf, blen, p2, p3)) return pos;
            }
        }
    }
    return blen;
}

// 8-TG-per-RG (2048 threads/RG, ~32 strings/thread!) zero-spill walker: saturates all 40 GPU cores
// even on the final 9-RG tail chunk (72 TGs -> ~0.35 ms vs 2.60 ms for 1-TG-per-RG)!
kernel void ma_q13_walk_chunk(constant MAQ13ScanParams& p [[buffer(0)]],
                              device const MAQ13RgDesc* rgs [[buffer(1)]],
                              device const uchar* ocmt_buf [[buffer(2)]],
                              device const uint* chunk_bits [[buffer(3)]],
                              device uint* tg_rows [[buffer(4)]],
                              device uint2* excl_list [[buffer(5)]],
                              device atomic_uint* excl_cnt [[buffer(6)]],
                              device atomic_uint* error [[buffer(7)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint rg_i = group / MA_Q13_WALK_TGS_PER_RG;
    if (rg_i >= p.rg_count) return;
    const uint tg_i = group - rg_i * MA_Q13_WALK_TGS_PER_RG;
    const uint abs_rg = p.rg_start + rg_i;

    threadgroup uint tg_start[MA_GPU_THREADS];
    threadgroup uint tg_simd_sums[MA_GPU_SIMD_GROUPS];
    threadgroup uint tg_next_off;
    threadgroup atomic_uint tg_bad;

    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);
    const MAQ13RgDesc rg = rgs[abs_rg];
    const uint blen = rg.byte_len;
    device const uchar* rbuf = ocmt_buf + rg.byte_off;
    const uint total_th = MA_Q13_WALK_TGS_PER_RG * MA_GPU_THREADS;
    const uint gtid = tg_i * MA_GPU_THREADS + tid;

    const uint s_off = ma_q13_sync_at(rbuf, blen, gtid, total_th);
    tg_start[tid] = s_off;
    if (tid == MA_GPU_THREADS - 1u) {
        tg_next_off = ma_q13_sync_at(rbuf, blen, gtid + 1u, total_th);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint end_off = (tid + 1u < MA_GPU_THREADS) ? tg_start[tid + 1u] : tg_next_off;
    uint my_rows = 0u;
    uint e0 = 0u, e1 = 0u, e2 = 0u, e3 = 0u;
    uint n_excl = 0u;
    bool ovf = false;
    if (s_off > end_off) {
        atomic_store_explicit(&tg_bad, 1u, memory_order_relaxed);
    } else {
        uint off = s_off;
        while (off < end_off) {
            if (off + 4u > end_off) {
                atomic_store_explicit(&tg_bad, 1u, memory_order_relaxed);
                break;
            }
            const uint sl = ma_q13_load_u32_ua(rbuf + off);
            const ulong g_beg = rg.byte_off + ulong(off + 4u);
            const ulong g_end = g_beg + ulong(sl);
            off += 4u + sl;
            if (sl >= p.w1_len + p.w2_len) {
                const uint c0 = uint(g_beg >> 6);
                const uint c1 = uint((g_end > g_beg ? (g_end - 1ul) : g_beg) >> 6);
                bool maybe = ((chunk_bits[c0 >> 5] >> (c0 & 31u)) & 1u) != 0u;
                if (!maybe && c1 != c0) {
                    maybe = ((chunk_bits[c1 >> 5] >> (c1 & 31u)) & 1u) != 0u;
                    if (!maybe && c1 > c0 + 1u) {
                        for (uint c = c0 + 1u; c < c1; ++c) {
                            if ((chunk_bits[c >> 5] >> (c & 31u)) & 1u) { maybe = true; break; }
                        }
                    }
                }
                if (maybe) {
                    device const uchar* sptr = ocmt_buf + g_beg;
                    uint p1 = 0u, p2 = 0u;
                    if (ma_q13_match_word(sptr, sl, p.w1_words, p.w1_len, 0u, p1) &&
                        ma_q13_match_word(sptr, sl, p.w2_words, p.w2_len, p1 + p.w1_len, p2)) {
                        if (n_excl == 0u) e0 = my_rows;
                        else if (n_excl == 1u) e1 = my_rows;
                        else if (n_excl == 2u) e2 = my_rows;
                        else if (n_excl == 3u) e3 = my_rows;
                        else ovf = true;
                        ++n_excl;
                    }
                }
            }
            ++my_rows;
        }
        if (off != end_off) atomic_store_explicit(&tg_bad, 1u, memory_order_relaxed);
    }

    const uint simd_excl = simd_prefix_exclusive_sum(my_rows);
    const uint simd_tot = simd_broadcast(simd_excl + my_rows, MA_GPU_SIMD_WIDTH - 1u);
    if (lane == 0u) tg_simd_sums[simd] = simd_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint group_off = 0u;
    for (uint s = 0u; s < simd; ++s) group_off += tg_simd_sums[s];
    const uint row_start = group_off + simd_excl;
    if (tid == MA_GPU_THREADS - 1u) {
        const uint tg_tot = row_start + my_rows;
        tg_rows[abs_rg * MA_Q13_WALK_TGS_PER_RG + tg_i] = tg_tot;
        if (tg_tot >= (1u << 24)) atomic_store_explicit(&tg_bad, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {
        if (tid == 0u) atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }

    const uint tot_s = simd_sum(n_excl);
    if (tot_s > 0u) {
        const uint pref = simd_prefix_exclusive_sum(n_excl);
        uint base_idx = 0u;
        if (lane == 0u) base_idx = atomic_fetch_add_explicit(excl_cnt, tot_s, memory_order_relaxed);
        base_idx = simd_broadcast(base_idx, 0u);
        if (base_idx + pref + n_excl > p.reserved) {
            atomic_store_explicit(error, 2u, memory_order_relaxed);
        } else if (!ovf) {
            const uint tag = (tg_i << 24) + row_start;
            if (n_excl > 0u) excl_list[base_idx + pref + 0u] = uint2(abs_rg, tag + e0);
            if (n_excl > 1u) excl_list[base_idx + pref + 1u] = uint2(abs_rg, tag + e1);
            if (n_excl > 2u) excl_list[base_idx + pref + 2u] = uint2(abs_rg, tag + e2);
            if (n_excl > 3u) excl_list[base_idx + pref + 3u] = uint2(abs_rg, tag + e3);
        } else {
            uint out_k = base_idx + pref;
            uint off = s_off, rloc = 0u;
            const uint tag = (tg_i << 24) + row_start;
            while (off < end_off) {
                const uint sl = ma_q13_load_u32_ua(rbuf + off);
                const ulong g_beg = rg.byte_off + ulong(off + 4u);
                off += 4u + sl;
                if (sl >= p.w1_len + p.w2_len) {
                    device const uchar* sptr = ocmt_buf + g_beg;
                    uint p1 = 0u, p2 = 0u;
                    if (ma_q13_match_word(sptr, sl, p.w1_words, p.w1_len, 0u, p1) &&
                        ma_q13_match_word(sptr, sl, p.w2_words, p.w2_len, p1 + p.w1_len, p2)) {
                        excl_list[out_k++] = uint2(abs_rg, tag + rloc);
                    }
                }
                ++rloc;
            }
        }
    }
}

kernel void ma_q13_prefix_rgs(constant MAQ13SubParams& p [[buffer(0)]],
                              device const MAQ13RgDesc* rgs [[buffer(1)]],
                              device uint* tg_rows [[buffer(2)]],
                              device atomic_uint* error [[buffer(3)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total_rgs) return;
    const uint base = tid * MA_Q13_WALK_TGS_PER_RG;
    uint sum = 0u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < MA_Q13_WALK_TGS_PER_RG; ++k) {
        const uint c = tg_rows[base + k];
        tg_rows[base + k] = sum;
        sum += c;
    }
    if (sum != rgs[tid].rows) {
        atomic_store_explicit(error, 1u, memory_order_relaxed);
    }
}

kernel void ma_q13_sub_excluded(constant MAQ13SubParams& p [[buffer(0)]],
                                device const MAQ13RgDesc* rgs [[buffer(1)]],
                                device const uint* tg_base [[buffer(2)]],
                                device const uint2* excl_list [[buffer(3)]],
                                device const uint* excl_cnt [[buffer(4)]],
                                device const ulong* o_custkey [[buffer(5)]],
                                device atomic_uint* cust_cnt [[buffer(6)]],
                                device const uint* error [[buffer(7)]],
                                uint tid [[thread_position_in_grid]],
                                uint gsize [[threads_per_grid]]) {
    if (error[0] != 0u) return;
    const uint cnt = excl_cnt[0];
    if (cnt > p.max_excl) return;
    for (uint i = tid; i < cnt; i += gsize) {
        const uint2 item = excl_list[i];
        const uint rg = item.x;
        const uint tg_i = item.y >> 24;
        const uint lrow = item.y & 0xffffffu;
        const uint row = rgs[rg].row_base + tg_base[rg * MA_Q13_WALK_TGS_PER_RG + tg_i] + lrow;
        const ulong ck = o_custkey[row];
        if (ck > 0ul && ck <= p.max_custkey) {
            atomic_fetch_sub_explicit(&cust_cnt[uint(ck)], 1u, memory_order_relaxed);
        }
    }
}

kernel void ma_q13_count_orders(constant MAQ13CountParams& p [[buffer(0)]],
                                device const ulong* o_custkey [[buffer(1)]],
                                device const uchar* o_excl [[buffer(2)]],
                                device atomic_uint* cust_cnt [[buffer(3)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        if (o_excl[i]) continue;
        const ulong ck = o_custkey[i];
        if (ck > 0ul && ck <= p.max_custkey) {
            atomic_fetch_add_explicit(&cust_cnt[uint(ck)], 1u, memory_order_relaxed);
        }
    }
}

kernel void ma_q13_build_hist(constant MAQ13HistParams& p [[buffer(0)]],
                              device const uint* cust_present [[buffer(1)]],
                              device const uint* cust_cnt [[buffer(2)]],
                              device atomic_uint* hist [[buffer(3)]],
                              device atomic_uint* error [[buffer(4)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint tg_hist[MA_Q13_MAX_HIST];
    for (uint b = tid; b < MA_Q13_MAX_HIST; b += MA_GPU_THREADS) {
        atomic_store_explicit(&tg_hist[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    for (uint r = 0u; r < 4u; ++r) {
        const uint ck = start + r * MA_GPU_THREADS;
        if (ck > p.max_custkey) break;
        if (!((cust_present[ck >> 5] >> (ck & 31u)) & 1u)) continue;
        const uint c = cust_cnt[ck];
        if (c < p.max_hist) {
            atomic_fetch_add_explicit(&tg_hist[c], 1u, memory_order_relaxed);
        } else {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < p.max_hist; b += MA_GPU_THREADS) {
        const uint v = atomic_load_explicit(&tg_hist[b], memory_order_relaxed);
        if (v) atomic_fetch_add_explicit(&hist[b], v, memory_order_relaxed);
    }
}

// ============================================================================
// Q14: Promotion effect (skips 98.8% of rows on l_factor == 0!)
// ============================================================================
kernel void ma_q14_join_agg(constant MAQ14Params& p [[buffer(0)]],
                            device const ulong* l_partkey [[buffer(1)]],
                            device const ulong* l_price [[buffer(2)]],
                            device const uchar* l_factor [[buffer(3)]],
                            device const uchar* part_cls [[buffer(4)]],
                            device ulong2* parts [[buffer(5)]],
                            device atomic_uint* error [[buffer(6)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    ulong2 sums = ulong2(0ul, 0ul); // (total, promo)
    uint invalid = 0u;
    const uint start = group * (MA_GPU_THREADS * MA_TPCH_ROUNDS) + tid;
    for (uint r = 0u; r < MA_TPCH_ROUNDS; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const uchar factor = l_factor[i];
        if (factor == 0u) continue;
        const ulong pk = l_partkey[i];
        if (pk == 0ul || pk > p.max_partkey) continue;
        const uchar cls = part_cls[uint(pk)];
        if (cls == 0u) continue;
        const ulong v = l_price[i];
        invalid |= uint(v > 0xfffffffful);
        const ulong rev = ulong(uint(v)) * ulong(factor);
        sums.x += rev;
        if (cls == 2u) sums.y += rev;
    }
    if (invalid) atomic_store_explicit(error, 1u, memory_order_relaxed);
    const ulong2 s = tpch_simd_sum_u64x2(sums);
    if (lane == 0u) parts[group * MA_GPU_SIMD_GROUPS + simd] = s;
}

// ============================================================================
// Q15: Top supplier quarter revenue (skips 96.2% of rows on l_factor == 0!)
// ============================================================================
kernel void ma_q15_agg(constant MAQ15Params& p [[buffer(0)]],
                       device const ulong* l_suppkey [[buffer(1)]],
                       device const ulong* l_price [[buffer(2)]],
                       device const uchar* l_factor [[buffer(3)]],
                       device atomic_uint* rev_lo [[buffer(4)]],
                       device atomic_uint* rev_hi [[buffer(5)]],
                       device atomic_uint* rev_cnt [[buffer(6)]],
                       device atomic_uint* error [[buffer(7)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    const uint start = group * (MA_GPU_THREADS * MA_TPCH_ROUNDS) + tid;
    for (uint r = 0u; r < MA_TPCH_ROUNDS; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const uchar factor = l_factor[i];
        if (factor == 0u) continue;
        const ulong sk = l_suppkey[i];
        if (sk == 0ul || sk > p.max_suppkey) continue;
        const ulong v = l_price[i];
        if (v > 0xfffffffful) {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
            continue;
        }
        const uint ski = uint(sk);
        tpch_atomic_add_u64(&rev_lo[ski], &rev_hi[ski], ulong(uint(v)) * ulong(factor), error);
        atomic_fetch_add_explicit(&rev_cnt[ski], 1u, memory_order_relaxed);
    }
}

// ============================================================================
// Q16: Compact surviving (cat << 32) | suppkey pairs from partsupp on GPU
// ============================================================================
kernel void ma_q16_compact_pairs(constant MAQ16Params& p [[buffer(0)]],
                                 device const ulong* ps_pk [[buffer(1)]],
                                 device const ulong* ps_sk [[buffer(2)]],
                                 device const uint* part_cat [[buffer(3)]],
                                 device const uint* excl_supp_bits [[buffer(4)]],
                                 device ulong* out_pairs [[buffer(5)]],
                                 device atomic_uint* out_cnt [[buffer(6)]],
                                 device atomic_uint* error [[buffer(7)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        bool keep = false;
        ulong pair_v = 0ul;
        if (i < p.rows) {
            const ulong pk = ps_pk[i];
            if (pk > 0ul && pk <= p.max_partkey) {
                const uint cat = part_cat[uint(pk)];
                if (cat != 0u) {
                    const ulong sk = ps_sk[i];
                    if (sk > 0ul && sk <= p.max_suppkey) {
                        const uint ski = uint(sk);
                        if (!((excl_supp_bits[ski >> 5] >> (ski & 31u)) & 1u)) {
                            keep = true;
                            pair_v = (ulong(cat - 1u) << 32) | ulong(ski);
                        }
                    } else if (sk <= 0xfffffffful) {
                        keep = true;
                        pair_v = (ulong(cat - 1u) << 32) | sk;
                    } else {
                        atomic_store_explicit(error, 1u, memory_order_relaxed);
                    }
                }
            }
        }
        const uint vote = uint(simd_vote::vote_t(simd_ballot(keep)));
        if (!vote) continue;
        const uint n_keep = popcount(vote);
        uint base = 0u;
        if (lane == 0u) base = atomic_fetch_add_explicit(out_cnt, n_keep, memory_order_relaxed);
        base = simd_broadcast(base, 0u);
        if (keep) {
            const uint off = popcount(vote & ((1u << lane) - 1u));
            const uint pos = base + off;
            if (pos < p.max_out) out_pairs[pos] = pair_v;
            else atomic_store_explicit(error, 2u, memory_order_relaxed);
        }
    }
}

// ============================================================================
// Q17: Small-quantity-order revenue (2-pass GPU: compact + per-part avg, then sum)
// ============================================================================
kernel void ma_q17_pass1(constant MAQ17Pass1Params& p [[buffer(0)]],
                         device const ulong* l_partkey [[buffer(1)]],
                         device const ulong* l_price [[buffer(2)]],
                         device const uchar* l_qty [[buffer(3)]],
                         device const ushort* part_id [[buffer(4)]],
                         device atomic_uint* sum_qty [[buffer(5)]],
                         device atomic_uint* cnt_qty [[buffer(6)]],
                         device uint* cand_pid_qty [[buffer(7)]],
                         device uint* cand_price [[buffer(8)]],
                         device atomic_uint* cand_cnt [[buffer(9)]],
                         device atomic_uint* error [[buffer(10)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint start = group * (MA_GPU_THREADS * MA_TPCH_ROUNDS) + tid;
    for (uint r = 0u; r < MA_TPCH_ROUNDS; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        bool keep = false;
        uint pid = 0u, q = 0u, prc = 0u;
        if (i < p.rows) {
            const ulong pk = l_partkey[i];
            if (pk > 0ul && pk <= p.max_partkey) {
                pid = uint(part_id[uint(pk)]);
                if (pid != 0u) {
                    const ulong v = l_price[i];
                    if (v > 0xfffffffful) {
                        atomic_store_explicit(error, 1u, memory_order_relaxed);
                    } else {
                        q = uint(l_qty[i]);
                        prc = uint(v);
                        keep = true;
                        atomic_fetch_add_explicit(&sum_qty[pid], q, memory_order_relaxed);
                        atomic_fetch_add_explicit(&cnt_qty[pid], 1u, memory_order_relaxed);
                    }
                }
            }
        }
        const uint vote = uint(simd_vote::vote_t(simd_ballot(keep)));
        if (!vote) continue;
        const uint n_keep = popcount(vote);
        uint base = 0u;
        if (lane == 0u) base = atomic_fetch_add_explicit(cand_cnt, n_keep, memory_order_relaxed);
        base = simd_broadcast(base, 0u);
        if (keep) {
            const uint off = popcount(vote & ((1u << lane) - 1u));
            const uint pos = base + off;
            if (pos < p.max_cand) {
                cand_pid_qty[pos] = (pid << 8) | q;
                cand_price[pos] = prc;
            } else {
                atomic_store_explicit(error, 2u, memory_order_relaxed);
            }
        }
    }
}

kernel void ma_q17_pass2(constant MAQ17Pass2Params& p [[buffer(0)]],
                         device const uint* cand_pid_qty [[buffer(1)]],
                         device const uint* cand_price [[buffer(2)]],
                         device const uint* sum_qty [[buffer(3)]],
                         device const uint* cnt_qty [[buffer(4)]],
                         device atomic_uint* tot_lo [[buffer(5)]],
                         device atomic_uint* tot_hi [[buffer(6)]],
                         device atomic_uint* match_cnt [[buffer(7)]],
                         device atomic_uint* error [[buffer(8)]],
                         uint tid [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    ulong prc = 0ul;
    uint hit = 0u;
    if (tid < p.cand_count) {
        const uint pq = cand_pid_qty[tid];
        const uint pid = pq >> 8;
        const uint q = pq & 0xffu;
        const ulong lhs = 5ul * ulong(q) * ulong(cnt_qty[pid]);
        const ulong rhs = ulong(sum_qty[pid]);
        if (lhs < rhs) {
            prc = ulong(cand_price[tid]);
            hit = 1u;
        }
    }
    const ulong s = tpch_simd_sum_u64(prc);
    const uint c = simd_sum(hit);
    if (lane == 0u) {
        if (s) tpch_atomic_add_u64(tot_lo, tot_hi, s, error);
        if (c) atomic_fetch_add_explicit(match_cnt, c, memory_order_relaxed);
    }
}

// ============================================================================
// Q18: Large volume customer (verified-sorted l_orderkey run sum + orders filter)
// ============================================================================
kernel void ma_q18_sum_compact(constant MAQ18SumParams& p [[buffer(0)]],
                               device const ulong* l_orderkey [[buffer(1)]],
                               device const uchar* l_qty [[buffer(2)]],
                               device uint* out_ok [[buffer(3)]],
                               device uint* out_qty [[buffer(4)]],
                               device atomic_uint* out_cnt [[buffer(5)]],
                               device atomic_uint* error [[buffer(6)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint max_out = p.reserved;
    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        bool keep = false;
        uint ok_u = 0u;
        uint sum = 0u;
        if (i < p.rows) {
            const ulong ok = l_orderkey[i];
            bool is_start = true;
            if (i > 0u) {
                const ulong prev = l_orderkey[i - 1u];
                if (ok < prev) {
                    atomic_store_explicit(error, 1u, memory_order_relaxed);
                    is_start = false;
                } else if (ok == prev) {
                    is_start = false;
                }
            }
            if (is_start) {
                sum = uint(l_qty[i]);
                uint j = i + 1u;
                uint steps = 0u;
                while (j < p.rows && l_orderkey[j] == ok) {
                    sum += uint(l_qty[j]);
                    ++j;
                    if (++steps > 4096u) {
                        atomic_store_explicit(error, 2u, memory_order_relaxed);
                        break;
                    }
                }
                if (sum > p.threshold) {
                    if (ok == 0ul || ok > p.max_orderkey || sum > 0xfffffffu) {
                        atomic_store_explicit(error, 3u, memory_order_relaxed);
                    } else {
                        keep = true;
                        ok_u = uint(ok);
                    }
                }
            }
        }
        const uint vote = uint(simd_vote::vote_t(simd_ballot(keep)));
        if (!vote) continue;
        const uint n_keep = popcount(vote);
        uint base = 0u;
        if (lane == 0u) base = atomic_fetch_add_explicit(out_cnt, n_keep, memory_order_relaxed);
        base = simd_broadcast(base, 0u);
        if (keep) {
            const uint off = popcount(vote & ((1u << lane) - 1u));
            const uint pos = base + off;
            if (pos < max_out) {
                out_ok[pos] = ok_u;
                out_qty[pos] = sum;
            } else {
                atomic_store_explicit(error, 4u, memory_order_relaxed);
            }
        }
    }
}

kernel void ma_q18_sum_orders(constant MAQ18SumParams& p [[buffer(0)]],
                              device const ulong* l_orderkey [[buffer(1)]],
                              device const uchar* l_qty [[buffer(2)]],
                              device ushort* big_qty [[buffer(3)]],
                              device atomic_uint* error [[buffer(4)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const ulong ok = l_orderkey[i];
        if (i > 0u) {
            const ulong prev = l_orderkey[i - 1u];
            if (ok < prev) {
                atomic_store_explicit(error, 1u, memory_order_relaxed);
                continue;
            }
            if (ok == prev) continue;
        }
        uint sum = uint(l_qty[i]);
        uint j = i + 1u;
        uint steps = 0u;
        while (j < p.rows && l_orderkey[j] == ok) {
            sum += uint(l_qty[j]);
            ++j;
            if (++steps > 4096u) {
                atomic_store_explicit(error, 2u, memory_order_relaxed);
                break;
            }
        }
        if (sum > p.threshold) {
            if (ok == 0ul || ok > p.max_orderkey || sum > 65535u) {
                atomic_store_explicit(error, 3u, memory_order_relaxed);
            } else {
                big_qty[uint(ok)] = ushort(sum);
            }
        }
    }
}

kernel void ma_q18_filter_orders(constant MAQ18FilterParams& p [[buffer(0)]],
                                 device const ulong* o_key [[buffer(1)]],
                                 device const ushort* big_qty [[buffer(2)]],
                                 device uint* out_row [[buffer(3)]],
                                 device uint* out_qty [[buffer(4)]],
                                 device atomic_uint* out_cnt [[buffer(5)]],
                                 device atomic_uint* error [[buffer(6)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        uint q = 0u;
        if (i < p.rows) {
            const ulong ok = o_key[i];
            if (ok > 0ul && ok <= p.max_orderkey) q = uint(big_qty[uint(ok)]);
        }
        const bool keep = (q != 0u);
        const uint vote = uint(simd_vote::vote_t(simd_ballot(keep)));
        if (!vote) continue;
        const uint n_keep = popcount(vote);
        uint base = 0u;
        if (lane == 0u) base = atomic_fetch_add_explicit(out_cnt, n_keep, memory_order_relaxed);
        base = simd_broadcast(base, 0u);
        if (keep) {
            const uint off = popcount(vote & ((1u << lane) - 1u));
            const uint pos = base + off;
            if (pos < p.max_out) {
                out_row[pos] = i;
                out_qty[pos] = q;
            } else {
                atomic_store_explicit(error, 1u, memory_order_relaxed);
            }
        }
    }
}

// ============================================================================
// Q19: Discounted revenue across 3 part clauses (skips 93% on l_pack == 0!)
// ============================================================================
kernel void ma_q19_join_agg(constant MAQ19Params& p [[buffer(0)]],
                            device const ulong* l_partkey [[buffer(1)]],
                            device const ulong* l_price [[buffer(2)]],
                            device const ushort* l_pack [[buffer(3)]],
                            device const uchar* part_bucket [[buffer(4)]],
                            device ulong* parts_sum [[buffer(5)]],
                            device uint* parts_cnt [[buffer(6)]],
                            device atomic_uint* error [[buffer(7)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    ulong total = 0ul;
    uint count = 0u;
    uint invalid = 0u;
    const uint start = group * (MA_GPU_THREADS * MA_TPCH_ROUNDS) + tid;
    for (uint r = 0u; r < MA_TPCH_ROUNDS; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const ushort pk16 = l_pack[i];
        if (pk16 == 0u) continue;
        const ulong pk = l_partkey[i];
        if (pk == 0ul || pk > p.max_partkey) continue;
        const uchar b = part_bucket[uint(pk)];
        if (b == 0u) continue;
        const uint q = uint(pk16 >> 8);
        const bool ok_q = (b == 1u) ? (q >= p.min_qty0 && q <= p.max_qty0)
                        : ((b == 2u) ? (q >= p.min_qty1 && q <= p.max_qty1)
                                     : (q >= p.min_qty2 && q <= p.max_qty2));
        if (!ok_q) continue;
        const ulong v = l_price[i];
        invalid |= uint(v > 0xfffffffful);
        total += ulong(uint(v)) * ulong(pk16 & 0xffu);
        count += 1u;
    }
    if (invalid) atomic_store_explicit(error, 1u, memory_order_relaxed);
    const ulong s = tpch_simd_sum_u64(total);
    const uint c = simd_sum(count);
    if (lane == 0u) {
        const uint idx = group * MA_GPU_SIMD_GROUPS + simd;
        parts_sum[idx] = s;
        parts_cnt[idx] = c;
    }
}

// ============================================================================
// Q20: Potential part promotion (zero-hash 8-slot forest-part bucket sum!)
// ============================================================================
kernel void ma_q20_agg_li(constant MAQ20Params& p [[buffer(0)]],
                          device const ulong* l_partkey [[buffer(1)]],
                          device const ulong* l_suppkey [[buffer(2)]],
                          device const uchar* l_qty8 [[buffer(3)]],
                          device const uint* forest_id [[buffer(4)]],
                          device const uint* cand_supp_bits [[buffer(5)]],
                          device const uint* ps_cnt [[buffer(6)]],
                          device const uint* ps_sk [[buffer(7)]],
                          device atomic_uint* li_sum_qty [[buffer(8)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    const uint start = group * (MA_GPU_THREADS * MA_TPCH_ROUNDS) + tid;
    for (uint r = 0u; r < MA_TPCH_ROUNDS; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const uchar q = l_qty8[i];
        if (q == 0u) continue;
        const ulong pk = l_partkey[i];
        if (pk == 0ul || pk > p.max_partkey) continue;
        const uint fid = forest_id[uint(pk)];
        if (fid == 0u) continue;
        const ulong sk = l_suppkey[i];
        if (sk == 0ul || sk > p.max_suppkey) continue;
        const uint ski = uint(sk);
        if (!((cand_supp_bits[ski >> 5] >> (ski & 31u)) & 1u)) continue;
        const uint idx = fid - 1u;
        const uint cnt = ps_cnt[idx];
        const uint base = idx * MA_Q20_MAX_SUPP_PER_PART;
        for (uint k = 0u; k < cnt; ++k) {
            if (ps_sk[base + k] == ski) {
                atomic_fetch_add_explicit(&li_sum_qty[base + k], uint(q), memory_order_relaxed);
                break;
            }
        }
    }
}

// ============================================================================
// Q21: Suppliers who kept orders waiting (single-pass sorted l_orderkey run!)
// ============================================================================
kernel void ma_q21_wait_counts(constant MAQ21Params& p [[buffer(0)]],
                               device const ulong* l_orderkey [[buffer(1)]],
                               device const ulong* l_suppkey [[buffer(2)]],
                               device const uint* late_bits [[buffer(3)]],
                               device const uint* order_f_bits [[buffer(4)]],
                               device const uint* saudi_bits [[buffer(5)]],
                               device atomic_uint* supp_wait [[buffer(6)]],
                               device atomic_uint* error [[buffer(7)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const ulong ok = l_orderkey[i];
        if (i > 0u) {
            const ulong prev = l_orderkey[i - 1u];
            if (ok < prev) {
                atomic_store_explicit(error, 1u, memory_order_relaxed);
                continue;
            }
            if (ok == prev) continue;
        }
        if (ok < p.orders.first || ok > p.orders.last) continue;
        const uint oki = uint(ok) - p.orders.first;
        if (!((order_f_bits[oki >> 5] >> (oki & 31u)) & 1u)) continue;

        const ulong sk0 = l_suppkey[i];
        bool multi_supp = false;
        ulong late_sk = 0ul;
        bool multi_late_supp = false;
        uint late_rows = 0u;
        if ((late_bits[i >> 5] >> (i & 31u)) & 1u) {
            late_sk = sk0;
            late_rows = 1u;
        }
        uint j = i + 1u;
        uint steps = 0u;
        while (j < p.rows && l_orderkey[j] == ok) {
            const ulong skj = l_suppkey[j];
            if (skj != sk0) multi_supp = true;
            if ((late_bits[j >> 5] >> (j & 31u)) & 1u) {
                if (late_rows == 0u) {
                    late_sk = skj;
                    late_rows = 1u;
                } else if (skj == late_sk) {
                    ++late_rows;
                } else {
                    multi_late_supp = true;
                }
            }
            ++j;
            if (++steps > 4096u) {
                atomic_store_explicit(error, 2u, memory_order_relaxed);
                break;
            }
        }
        if (multi_supp && late_rows > 0u && !multi_late_supp && late_sk > 0ul && late_sk <= p.max_suppkey) {
            const uint ski = uint(late_sk);
            if ((saudi_bits[ski >> 5] >> (ski & 31u)) & 1u) {
                atomic_fetch_add_explicit(&supp_wait[ski], late_rows, memory_order_relaxed);
            }
        }
    }
}

// ============================================================================
// Q22: Global sales opportunity (mark has_order bits + 7-bin anti-join agg)
// ============================================================================
kernel void ma_q22_mark_orders(constant MAQ22MarkParams& p [[buffer(0)]],
                               device const ulong* o_custkey [[buffer(1)]],
                               device atomic_uint* has_ord [[buffer(2)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint start = group * (MA_GPU_THREADS * 4u) + tid;
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const ulong ck = o_custkey[i];
        if (ck > 0ul && ck <= p.max_custkey) {
            const uint key = uint(ck);
            atomic_fetch_or_explicit(&has_ord[key >> 5], 1u << (key & 31u), memory_order_relaxed);
        }
    }
}

kernel void ma_q22_anti_agg(constant MAQ22AggParams& p [[buffer(0)]],
                            device const uint* cust_ck [[buffer(1)]],
                            device const long* cust_bal [[buffer(2)]],
                            device const uchar* cust_code [[buffer(3)]],
                            device const uint* has_ord [[buffer(4)]],
                            device atomic_uint* out_cnt [[buffer(5)]],
                            device atomic_uint* out_lo [[buffer(6)]],
                            device atomic_uint* out_hi [[buffer(7)]],
                            device atomic_uint* error [[buffer(8)]],
                            uint tid [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const long thresh = long(ulong(p.thresh_lo) | (ulong(p.thresh_hi) << 32));
    uint cnts[7] = {0u, 0u, 0u, 0u, 0u, 0u, 0u};
    ulong sums[7] = {0ul, 0ul, 0ul, 0ul, 0ul, 0ul, 0ul};
    if (tid < p.rows) {
        const long bal = cust_bal[tid];
        if (bal > thresh) {
            const uint ck = cust_ck[tid];
            const bool ordered = (ck <= p.max_custkey) && (has_ord[ck >> 5] & (1u << (ck & 31u)));
            if (!ordered) {
                const uint c = uint(cust_code[tid]);
                if (c < 7u) {
                    if (bal < 0) {
                        atomic_store_explicit(error, 1u, memory_order_relaxed);
                    } else {
                        cnts[c] = 1u;
                        sums[c] = ulong(bal);
                    }
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < 7u; ++b) {
        const uint sc = simd_sum(cnts[b]);
        const ulong ss = tpch_simd_sum_u64(sums[b]);
        if (lane == 0u && sc) {
            atomic_fetch_add_explicit(&out_cnt[b], sc, memory_order_relaxed);
            tpch_atomic_add_u64(&out_lo[b], &out_hi[b], ss, error);
        }
    }
}
