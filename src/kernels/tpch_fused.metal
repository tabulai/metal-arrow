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

// Adds up the sums of all threads of a group and stores them as one row of `parts`.
inline void tpch_store_sums(thread const ulong* sums, uint bins, threadgroup ulong* shared, device ulong* parts,
                            uint group, uint tid, uint simd, uint lane) {
    for (uint k = 0u; k < bins; ++k) {
        const ulong s = tpch_simd_sum_u64(sums[k]);
        if (lane == 0u) shared[simd * bins + k] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= bins) return;
    ulong total = 0ul;
    for (uint s = 0u; s < MA_GPU_SIMD_GROUPS; ++s) total += shared[s * bins + tid];
    parts[group * bins + tid] = total;
}

// ============================================================================
// Q01: sums of prices by category, discount and tax
// ============================================================================
kernel void ma_q01_sums(constant MAQ01Params& p [[buffer(0)]],
                        device const ushort* codes [[buffer(1)]],
                        device const uint2* prices [[buffer(2)]],
                        device MAQ01Task* tasks [[buffer(3)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    if (group >= p.tasks) return;
    // 128 cells for each category and for the rows left out, with sums of the lower and upper 16 bits
    // of a number. Cell t < MA_Q01_RATES adds up price * (100 - discount) for the tax t. The cells
    // from kAlone on add up the price alone, which is spread over them so that threads rarely meet.
    constexpr uint kCells = 128u, kAlone = 112u, kSize = 2u * kCells * (MA_Q01_CATEGORIES + 1u);
    threadgroup atomic_uint sums[kSize];
    threadgroup atomic_uint invalid;
    for (uint i = tid; i < kSize; i += MA_GPU_THREADS) atomic_store_explicit(&sums[i], 0u, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&invalid, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint first = tasks[group].first, rows = min(tasks[group].rows, MA_Q01_MAX_ROWS);
    uint bad = 0u;
    for (uint row = tid; row < rows; row += MA_GPU_THREADS) {
        const uint code = codes[first + row], rates = code / MA_Q01_RATES;
        const uint category = rates / MA_Q01_RATES, discount = rates - category * MA_Q01_RATES;
        const uint tax = code - rates * MA_Q01_RATES;
        const uint2 price = prices[first + row];
        bad |= price.y | uint(price.x > MA_Q01_MAX_PRICE);
        const uint discounted = price.x * (100u - discount);
        const uint by_tax = 2u * (category * kCells + tax);
        const uint alone = 2u * (category * kCells + kAlone + tid % (kCells - kAlone));
        atomic_fetch_add_explicit(&sums[by_tax], discounted & 0xffffu, memory_order_relaxed);
        atomic_fetch_add_explicit(&sums[by_tax + 1u], discounted >> 16, memory_order_relaxed);
        atomic_fetch_add_explicit(&sums[alone], price.x & 0xffffu, memory_order_relaxed);
        atomic_fetch_add_explicit(&sums[alone + 1u], price.x >> 16, memory_order_relaxed);
    }
    if (bad) atomic_store_explicit(&invalid, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd) return;
    if (lane == 0u) tasks[group].invalid = atomic_load_explicit(&invalid, memory_order_relaxed);
    for (uint k = 0u; k < MA_Q01_CATEGORIES; ++k) {
        ulong price = 0ul, discounted = 0ul, charge = 0ul;
        for (uint cell = lane; cell < kCells; cell += MA_GPU_SIMD_WIDTH) {
            const uint at = 2u * (k * kCells + cell);
            const ulong sum = ulong(atomic_load_explicit(&sums[at], memory_order_relaxed)) +
                              (ulong(atomic_load_explicit(&sums[at + 1u], memory_order_relaxed)) << 16);
            if (cell >= kAlone) {
                price += sum;
            } else {
                discounted += sum;
                charge += sum * (100u + cell);
            }
        }
        const ulong2 taxed = tpch_simd_sum_u64x2(ulong2(discounted, charge));
        price = tpch_simd_sum_u64(price);
        if (lane == 0u) tasks[group].sums[k] = {price, taxed.x, taxed.y};
    }
}

// ============================================================================
// Q06: Sum of price * discount over the selected rows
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
        // The discount plus one, because zero means not selected.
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
// Dense order classes, shared by the joins of Q05, Q07, Q08 and Q09
// ============================================================================
kernel void ma_tpch_order_classes(constant MAOrderClassParams& p [[buffer(0)]],
                                  device const ulong* o_orderkey [[buffer(1)]],
                                  device const ulong* o_custkey [[buffer(2)]],
                                  device const uchar* row_class [[buffer(3)]],
                                  device const uchar* cust_class [[buffer(4)]],
                                  device atomic_uint* order_class [[buffer(5)]],
                                  device atomic_uint* error [[buffer(6)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    const uint start = group * (MA_GPU_THREADS * MA_TPCH_ROUNDS) + tid;
    for (uint r = 0u; r < MA_TPCH_ROUNDS; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        uint value = (p.uses & MA_TPCH_ORDER_ROW_CLASS) ? uint(row_class[i]) : 1u;
        if (value == 0u) continue;
        if (p.uses & MA_TPCH_ORDER_CUST_CLASS) {
            const ulong ck = o_custkey[i];
            if (ck > p.max_custkey) continue;
            value *= uint(cust_class[uint(ck)]);
            if (value == 0u) continue;
        }
        const ulong ok = o_orderkey[i];
        if (ok < p.orders.first || ok > p.orders.last) {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
            continue;
        }
        const uint at = uint(ok) - p.orders.first, shift = (at & 7u) * 4u;
        const uint old = atomic_fetch_or_explicit(&order_class[at >> 3], value << shift, memory_order_relaxed);
        // A second order with this key would need its own table row.
        if ((old >> shift) & 15u) atomic_store_explicit(error, 2u, memory_order_relaxed);
    }
}

inline uint tpch_order_class(device const uint* order_class, MAOrderKeyRange orders, ulong key) {
    if (key < orders.first || key > orders.last) return 0u;
    const uint at = uint(key) - orders.first;
    return (order_class[at >> 3] >> ((at & 7u) * 4u)) & 15u;
}

// ============================================================================
// Block maxima of a table of sums, for the top rows of Q03 and Q10
// ============================================================================
kernel void ma_tpch_top_blocks(constant MATopBlocksParams& p [[buffer(0)]],
                               device const uint* lo [[buffer(1)]],
                               device const uint* hi [[buffer(2)]],
                               device const uint* zero_hits [[buffer(3)]],
                               device ulong* blocks [[buffer(4)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint width [[threads_per_simdgroup]]) {
    const uint block = group * MA_GPU_SIMD_GROUPS + simd;
    ulong best = 0ul;
    for (uint k = lane; k < MA_TPCH_TOP_BLOCK; k += width) {
        const uint i = block * MA_TPCH_TOP_BLOCK + k;
        if (i >= p.slots) break;
        const ulong sum = ulong(lo[i]) | (ulong(hi[i]) << 32);
        const bool row = sum || ((zero_hits[i >> 5] >> (i & 31u)) & 1u);
        // Sums near the end of the range would wrap; the host refuses them anyway.
        if (row) best = max(best, max(sum + 1ul, sum));
    }
    const uint top = simd_max(uint(best >> 32));
    const uint rest = simd_max(uint(best >> 32) == top ? uint(best) : 0u);
    if (lane == 0u && block * MA_TPCH_TOP_BLOCK < p.slots) blocks[block] = ulong(rest) | (ulong(top) << 32);
}

// ============================================================================
// Q03: Hash table of the wanted orders, and the revenue of each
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
// Q04: Wanted orders and those with a late line as bits by key, then a count per priority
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
        const uint u = uint(ok) - p.orders.first, bit = 1u << (u & 31u);
        const uint before = atomic_fetch_or_explicit(&order_in_qtr[u >> 5], bit, memory_order_relaxed);
        if (p.distinct && (before & bit)) atomic_store_explicit(error, 3u, memory_order_relaxed);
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
            // Most orders have several late lines, and reading is cheaper than an atomic write.
            const uint cur = atomic_load_explicit(&order_hit[word_idx], memory_order_relaxed);
            if (!(cur & bit))
                atomic_fetch_or_explicit(&order_hit[word_idx], bit, memory_order_relaxed);
        }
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
// Q05: Join with order classes and supp_nat, revenue per nation
// ============================================================================
kernel void ma_q05_join_agg(constant MAQ05Params& p [[buffer(0)]],
                            device const ulong* l_orderkey [[buffer(1)]],
                            device const ulong* l_suppkey [[buffer(2)]],
                            device const ulong* l_price [[buffer(3)]],
                            device const uchar* l_factor [[buffer(4)]],
                            device const uint* order_class [[buffer(5)]],
                            device const uchar* supp_nat [[buffer(6)]],
                            device ulong* parts [[buffer(7)]],
                            device atomic_uint* error [[buffer(8)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup ulong shared[MA_GPU_SIMD_GROUPS * MA_Q05_MAX_BINS];
    ulong sums[MA_Q05_MAX_BINS] = {};
    uint invalid = 0u;
    const uint start = group * (MA_GPU_THREADS * MA_TPCH_ROUNDS) + tid;
    for (uint r = 0u; r < MA_TPCH_ROUNDS; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        const uint onat = tpch_order_class(order_class, p.orders, l_orderkey[i]);
        if (onat == 0u) continue;
        const ulong sk = l_suppkey[i];
        if (sk == 0ul || sk > p.max_suppkey) continue;
        if (supp_nat[uint(sk)] != onat) continue;
        const ulong v = l_price[i];
        const uint bin = onat - 1u;
        const ulong rev = ulong(uint(v)) * ulong(l_factor[i]);
        // The host takes a sum of zero for a group without rows.
        invalid |= uint(v > 0xfffffffful || rev == 0ul);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < MA_Q05_MAX_BINS; ++k) {
            if (bin == k) sums[k] += rev;
        }
    }
    if (invalid) atomic_store_explicit(error, 1u, memory_order_relaxed);
    tpch_store_sums(sums, p.num_bins, shared, parts, group, tid, simd, lane);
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
// Q07: Revenue between two nations by direction and year
// ============================================================================
kernel void ma_q07_join_agg(constant MAQ07Params& p [[buffer(0)]],
                            device const ulong* l_orderkey [[buffer(1)]],
                            device const ulong* l_suppkey [[buffer(2)]],
                            device const ulong* l_price [[buffer(3)]],
                            device const uchar* l_pack [[buffer(4)]],
                            device const uint* order_class [[buffer(5)]],
                            device const uchar* supp_nat [[buffer(6)]],
                            device ulong* parts [[buffer(7)]],
                            device atomic_uint* error [[buffer(8)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup ulong shared[MA_GPU_SIMD_GROUPS * 4u];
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
        const uint cn = tpch_order_class(order_class, p.orders, l_orderkey[i]);
        if (cn == 0u || cn == sn) continue;
        const ulong v = l_price[i];
        const uint yr = uint(pk >> 7);
        const uint factor = uint(pk & 0x7fu);
        const ulong rev = ulong(uint(v)) * ulong(factor);
        // The host takes a sum of zero for a group without rows.
        invalid |= uint(v > 0xfffffffful || rev == 0ul);
        const uint bin = ((sn == 1u) ? 0u : 2u) + yr;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            if (bin == k) sums[k] += rev;
        }
    }
    if (invalid) atomic_store_explicit(error, 1u, memory_order_relaxed);
    tpch_store_sums(sums, 4u, shared, parts, group, tid, simd, lane);
}

// ============================================================================
// Q08: Revenue of all suppliers and of one nation's, by year
// ============================================================================
kernel void ma_q08_join_agg(constant MAQ08Params& p [[buffer(0)]],
                            device const ulong* l_partkey [[buffer(1)]],
                            device const ulong* l_suppkey [[buffer(2)]],
                            device const ulong* l_orderkey [[buffer(3)]],
                            device const ulong* l_price [[buffer(4)]],
                            device const uchar* l_factor [[buffer(5)]],
                            device const uint* part_bits [[buffer(6)]],
                            device const uchar* supp_cls [[buffer(7)]],
                            device const uint* order_class [[buffer(8)]],
                            device ulong* parts [[buffer(9)]],
                            device atomic_uint* error [[buffer(10)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup ulong shared[MA_GPU_SIMD_GROUPS * 4u];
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
        const uint yr = tpch_order_class(order_class, p.orders, l_orderkey[i]);
        if (yr == 0u) continue;
        const ulong sk = l_suppkey[i];
        if (sk == 0ul || sk > p.max_suppkey) continue;
        const uchar sc = supp_cls[uint(sk)];
        if (sc == 0u) continue;
        const bool is_tgt = (sc == 2u);
        const ulong v = l_price[i];
        const ulong rev = ulong(uint(v)) * ulong(l_factor[i]);
        // The host takes a sum of zero for a year without rows.
        invalid |= uint(v > 0xfffffffful || rev == 0ul);
        if (yr == 1u) {
            sums[0] += rev;
            if (is_tgt) sums[1] += rev;
        } else {
            sums[2] += rev;
            if (is_tgt) sums[3] += rev;
        }
    }
    if (invalid) atomic_store_explicit(error, 1u, memory_order_relaxed);
    tpch_store_sums(sums, 4u, shared, parts, group, tid, simd, lane);
}

// ============================================================================
// Q09: Suppliers of the wanted parts by dense rank, then profit per nation and year
// ============================================================================
inline bool tpch_part_rank(device const uint* bits, device const uint* ranks, ulong key, uint max_partkey,
                           thread uint& rank) {
    if (key == 0ul || key > max_partkey) return false;
    const uint pk = uint(key), word = bits[pk >> 5], bit = 1u << (pk & 31u);
    if (!(word & bit)) return false;
    rank = ranks[pk >> 5] + popcount(word & (bit - 1u));
    return true;
}

kernel void ma_q09_build_green_ps(constant MAQ09BuildParams& p [[buffer(0)]],
                                  device const ulong* ps_pk [[buffer(1)]],
                                  device const ulong* ps_sk [[buffer(2)]],
                                  device const long* ps_cost [[buffer(3)]],
                                  device const uint* part_bits [[buffer(4)]],
                                  device const uint* part_ranks [[buffer(5)]],
                                  device atomic_uint* part_count [[buffer(6)]],
                                  device uint2* part_supp [[buffer(7)]],
                                  device atomic_uint* error [[buffer(8)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    const uint start = group * (MA_GPU_THREADS * MA_TPCH_ROUNDS) + tid;
    for (uint r = 0u; r < MA_TPCH_ROUNDS; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        uint rank;
        if (!tpch_part_rank(part_bits, part_ranks, ps_pk[i], p.max_partkey, rank)) continue;
        const ulong sk = ps_sk[i];
        const long cost = ps_cost[i];
        if (sk == 0ul || sk > p.max_suppkey || cost < 0 || cost > 0x7fffffffL) {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
            continue;
        }
        const uint slot = atomic_fetch_add_explicit(&part_count[rank], 1u, memory_order_relaxed);
        if (slot < MA_Q09_MAX_SUPP_PER_PART)
            part_supp[rank * MA_Q09_MAX_SUPP_PER_PART + slot] = uint2(uint(sk), uint(cost));
        else
            atomic_store_explicit(error, 2u, memory_order_relaxed);
    }
}

kernel void ma_q09_join_agg(constant MAQ09JoinParams& p [[buffer(0)]],
                            device const ulong* l_pk [[buffer(1)]],
                            device const ulong* l_sk [[buffer(2)]],
                            device const ulong* l_ok [[buffer(3)]],
                            device const ulong* l_price [[buffer(4)]],
                            device const ushort* l_pack [[buffer(5)]],
                            device const uint* part_bits [[buffer(6)]],
                            device const uint* part_ranks [[buffer(7)]],
                            device const uint* part_count [[buffer(8)]],
                            device const uint2* part_supp [[buffer(9)]],
                            device const uchar* supp_nat [[buffer(10)]],
                            device const uint* order_class [[buffer(11)]],
                            device atomic_uint* bins [[buffer(12)]],
                            device atomic_uint* error [[buffer(13)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    // Profits of one group wrap modulo 2^64: its rows add up to less than 2^63 either way.
    constexpr uint MAX_BINS = MA_Q09_MAX_NATIONS * MA_Q09_MAX_YEARS;
    threadgroup atomic_uint tg_lo[MAX_BINS];
    threadgroup atomic_uint tg_hi[MAX_BINS];
    threadgroup atomic_uint tg_rows[MAX_BINS];

    const uint nbins = p.num_nations * p.num_years;
    for (uint b = tid; b < nbins; b += MA_GPU_THREADS) {
        atomic_store_explicit(&tg_lo[b], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_hi[b], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_rows[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint start = group * (MA_GPU_THREADS * MA_TPCH_ROUNDS) + tid;
    uint invalid = 0u;
    for (uint r = 0u; r < MA_TPCH_ROUNDS; ++r) {
        const uint i = start + r * MA_GPU_THREADS;
        if (i >= p.rows) break;
        uint rank;
        if (!tpch_part_rank(part_bits, part_ranks, l_pk[i], p.max_partkey, rank)) continue;
        const ulong sk = l_sk[i];
        if (sk == 0ul || sk > p.max_suppkey) continue;
        const uint ski = uint(sk);
        // The build flags longer lists, but the host only checks that after both kernels ran.
        const uint count = min(part_count[rank], MA_Q09_MAX_SUPP_PER_PART);
        uint cost = 0u, found = 0u;
        for (uint k = 0u; k < count; ++k) {
            const uint2 entry = part_supp[rank * MA_Q09_MAX_SUPP_PER_PART + k];
            if (entry.x == ski) {
                cost = entry.y;
                ++found;
            }
        }
        if (!found) continue;
        const uint year = tpch_order_class(order_class, p.orders, l_ok[i]);
        const uint nat = supp_nat[ski];
        if (year == 0u || nat == 0u) continue;
        const uint bin = (nat - 1u) * p.num_years + (year - 1u);
        const ulong v = l_price[i];
        invalid |= uint(found > 1u || v > 0xfffffffful);
        const uint pack = l_pack[i];
        const ulong profit = ulong(uint(v)) * ulong(pack & 0xffu) - ulong(cost) * ulong((pack >> 8) * 100u);
        tpch_tg_add_u64(&tg_lo[bin], &tg_hi[bin], profit);
        atomic_fetch_add_explicit(&tg_rows[bin], 1u, memory_order_relaxed);
    }
    if (invalid) atomic_store_explicit(error, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < nbins; b += MA_GPU_THREADS) {
        const uint rows = atomic_load_explicit(&tg_rows[b], memory_order_relaxed);
        if (!rows) continue;
        // Not as a shifted ulong: for the M1 and M2, the compiler of macOS 26 then loads the upper half and extends it to 64 bits
        // in one instruction, which it cannot translate.
        const long profit = as_type<long>(uint2(atomic_load_explicit(&tg_lo[b], memory_order_relaxed),
                                                atomic_load_explicit(&tg_hi[b], memory_order_relaxed)));
        // Gains and losses add up separately, so that an overflow of either is noticed.
        device atomic_uint* out = bins + b * MA_Q09_BIN_WORDS;
        device atomic_uint* side = out + (profit < 0 ? 2u : 0u);
        tpch_atomic_add_u64(side, side + 1, ulong(profit < 0 ? -profit : profit), error);
        atomic_fetch_add_explicit(out + 4u, rows, memory_order_relaxed);
    }
}

// ============================================================================
// Q10: Hash table of the wanted orders, and the revenue of each customer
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
// Q12: Two bits per order key for its priority, and a count of the selected lines by ship mode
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
// Q13: Customer distribution: orders per customer, then a histogram of these counts
// ============================================================================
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
        if (o_excl[p.first + i]) continue;
        const ulong ck = o_custkey[p.first + i];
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
// Q14: Revenue of all parts and of those in a promotion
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
// Q15: Revenue of each supplier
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
        const ulong v = l_price[i];
        // The highest revenue may belong to a supplier that is not in the table, so none is left out.
        if (sk == 0ul || sk > p.max_suppkey || v > 0xfffffffful) {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
            continue;
        }
        const uint ski = uint(sk);
        tpch_atomic_add_u64(&rev_lo[ski], &rev_hi[ski], ulong(uint(v)) * ulong(factor), error);
        atomic_fetch_add_explicit(&rev_cnt[ski], 1u, memory_order_relaxed);
    }
}

// ============================================================================
// Q17: The first pass collects the lines of the wanted parts and sums for their averages, the second
// adds up the lines whose quantity is below a fifth of the average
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
// Q18: The orders whose quantities add up to more than the threshold.
// The kernels of Q18 and Q21 go through the orders of a sorted l_orderkey. Each thread takes those
// that begin in its MA_TPCH_ROUNDS rows and follows the last one into the rows of others. It loads
// four values at a time, which the GPU does at the full speed of its memory. That stays within the
// 64 spare bytes at the end of every buffer.
// ============================================================================
struct TpchLargeOrders {
    device uint* keys;
    device uint* sums;
    device atomic_uint* count;
    device atomic_uint* error;

    void add(constant MAQ18SumParams& p, ulong key, uint sum) const thread {
        if (sum <= p.threshold) return;
        if (key == 0ul || key > p.max_orderkey) {
            atomic_store_explicit(error, 3u, memory_order_relaxed);
            return;
        }
        const uint at = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
        if (at < p.max_out) {
            keys[at] = uint(key);
            sums[at] = sum;
        } else {
            atomic_store_explicit(error, 4u, memory_order_relaxed);
        }
    }
};

kernel void ma_q18_sum_compact(constant MAQ18SumParams& p [[buffer(0)]],
                               device const ulong* l_orderkey [[buffer(1)]],
                               device const uchar* l_qty [[buffer(2)]],
                               device uint* out_ok [[buffer(3)]],
                               device uint* out_qty [[buffer(4)]],
                               device atomic_uint* out_cnt [[buffer(5)]],
                               device atomic_uint* error [[buffer(6)]],
                               uint thread_id [[thread_position_in_grid]]) {
    const uint begin = thread_id * MA_TPCH_ROUNDS;
    if (begin >= p.rows) return;
    const uint end = min(begin + MA_TPCH_ROUNDS, p.rows);
    const TpchLargeOrders large{out_ok, out_qty, out_cnt, error};
    ulong order = begin ? l_orderkey[begin - 1u] : 0ul;
    bool mine = begin == 0u;  // whether `order` begins in this thread's rows
    bool sorted = true;
    uint sum = 0u;
    uint i = begin;
    for (; i < end; i += 4u) {
        const ulong4 keys = *(device const ulong4*)(l_orderkey + i);
        const uchar4 quantities = *(device const uchar4*)(l_qty + i);
        for (uint k = 0u; k < 4u && i + k < end; ++k) {
            if (keys[k] != order) {
                sorted &= keys[k] > order;
                if (mine) large.add(p, order, sum);
                order = keys[k];
                sum = 0u;
                mine = true;
            }
            sum += quantities[k];
        }
    }
    if (mine) {
        for (i = end; i < p.rows && l_orderkey[i] == order; ++i) {
            sum += l_qty[i];
            if (i - end > 4096u) {
                atomic_store_explicit(error, 2u, memory_order_relaxed);
                break;
            }
        }
        large.add(p, order, sum);
    }
    if (!sorted) atomic_store_explicit(error, 1u, memory_order_relaxed);
}

// ============================================================================
// Q19: Revenue of three classes of parts, each with its own range of quantities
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
// Q20: Quantity sold per wanted part and supplier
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
                const uint before = atomic_fetch_add_explicit(&li_sum_qty[base + k], uint(q), memory_order_relaxed);
                if (before > ~uint(q)) atomic_store_explicit(&li_sum_qty[p.sums], 1u, memory_order_relaxed);
                break;
            }
        }
    }
}

// ============================================================================
// Q21: Suppliers who kept orders waiting: the late rows of the orders with status F that have several
// suppliers, but only one that was late. Goes through the orders like Q18.
// ============================================================================
inline bool tpch_bit(device const uint* bits, uint i) { return (bits[i >> 5] >> (i & 31u)) & 1u; }

struct TpchOrderSuppliers {
    ulong first, late;  // the first supplier, and the first that was late
    uint rows, late_rows;
    bool several, several_late;

    void add(ulong supplier, bool is_late) thread {
        if (rows++ == 0u) first = supplier;
        several |= supplier != first;
        if (!is_late) return;
        if (late_rows++ == 0u) late = supplier;
        several_late |= supplier != late;
    }
};

struct TpchWaits {
    device const uint* wanted_suppliers;
    device atomic_uint* rows;
    uint max_suppkey;

    void add(TpchOrderSuppliers order) const thread {
        if (!order.late_rows || !order.several || order.several_late) return;
        if (order.late == 0ul || order.late > max_suppkey) return;
        const uint supplier = uint(order.late);
        if (tpch_bit(wanted_suppliers, supplier))
            atomic_fetch_add_explicit(&rows[supplier], order.late_rows, memory_order_relaxed);
    }
};

kernel void ma_q21_wait_counts(constant MAQ21Params& p [[buffer(0)]],
                               device const ulong* l_orderkey [[buffer(1)]],
                               device const ulong* l_suppkey [[buffer(2)]],
                               device const uint* late_bits [[buffer(3)]],
                               device const uint* order_f_bits [[buffer(4)]],
                               device const uint* saudi_bits [[buffer(5)]],
                               device atomic_uint* supp_wait [[buffer(6)]],
                               device atomic_uint* error [[buffer(7)]],
                               uint thread_id [[thread_position_in_grid]]) {
    const uint begin = thread_id * MA_TPCH_ROUNDS;
    if (begin >= p.rows) return;
    const uint end = min(begin + MA_TPCH_ROUNDS, p.rows);
    const TpchWaits waits{saudi_bits, supp_wait, p.max_suppkey};
    ulong order = begin ? l_orderkey[begin - 1u] : 0ul;
    bool wanted = false;  // whether `order` begins in this thread's rows and has status F
    bool sorted = true;
    TpchOrderSuppliers suppliers = {};  // of a wanted order
    for (uint i = begin; i < end; i += 4u) {
        const ulong4 keys = *(device const ulong4*)(l_orderkey + i);
        const uint late = late_bits[i >> 5] >> (i & 31u);
        ulong4 suppkeys = 0ul;
        bool loaded = false;
        for (uint k = 0u; k < 4u && i + k < end; ++k) {
            if (keys[k] != order) {
                sorted &= keys[k] > order;
                waits.add(suppliers);
                suppliers = {};
                order = keys[k];
                wanted = order >= p.orders.first && order <= p.orders.last &&
                         tpch_bit(order_f_bits, uint(order) - p.orders.first);
            }
            if (!wanted) continue;
            if (!loaded) suppkeys = *(device const ulong4*)(l_suppkey + i);
            loaded = true;
            suppliers.add(suppkeys[k], (late >> k) & 1u);
        }
    }
    if (wanted) {
        for (uint i = end; i < p.rows && l_orderkey[i] == order; ++i) {
            suppliers.add(l_suppkey[i], tpch_bit(late_bits, i));
            if (i - end > 4096u) {
                atomic_store_explicit(error, 2u, memory_order_relaxed);
                break;
            }
        }
        waits.add(suppliers);
    }
    if (!sorted) atomic_store_explicit(error, 1u, memory_order_relaxed);
}

// ============================================================================
// Q22: Global sales opportunity (marks the customers that have orders)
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
