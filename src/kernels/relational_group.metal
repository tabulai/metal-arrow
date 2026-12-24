#include "ma_msl.h"
#include "relational_group.h"

static inline bool ma_group_read(device const MAChunk* chunks, uint count, uint row, thread ulong& value) {
    device const MAChunk& chunk = chunks[count == 1 ? 0 : ma_find(chunks, count, row)];
    const ulong local = ulong(row) - chunk.first;
    if (chunk.validity && !ma_bit(chunk.validity, local)) return false;
    value = ((device const ulong*)chunk.values)[local];
    return true;
}

static inline bool ma_group_read_signed(device const MAChunk* chunks, uint count, uint width,
                                        uint row, thread ulong& value) {
    device const MAChunk& chunk = chunks[count == 1 ? 0 : ma_find(chunks, count, row)];
    const ulong local = ulong(row) - chunk.first;
    if (chunk.validity && !ma_bit(chunk.validity, local)) return false;
    if (width == 8u) value = ((device const ulong*)chunk.values)[local];
    else if (width == 4u) value = as_type<ulong>(long(((device const int*)chunk.values)[local]));
    else if (width == 2u) value = as_type<ulong>(long(((device const short*)chunk.values)[local]));
    else value = as_type<ulong>(long(((device const char*)chunk.values)[local]));
    return true;
}

static inline ulong ma_mix64(ulong key) {
    key = (key ^ (key >> 33)) * 0xff51afd7ed558ccdUL;
    key = (key ^ (key >> 33)) * 0xc4ceb9fe1a85ec53UL;
    return key ^ (key >> 33);
}

static inline void ma_hll_record(device atomic_uint* hll, ulong key) {
    const ulong h = ma_mix64(key);
    const uint reg = uint(h & (MA_GROUP_HLL_REGS - 1u));
    const ulong rem = h >> 10;
    const uint rho = (rem == 0ul) ? 55u : (uint(clz(rem)) - 9u);
    if (rho > atomic_load_explicit(&hll[reg], memory_order_relaxed))
        atomic_fetch_max_explicit(&hll[reg], rho, memory_order_relaxed);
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

template<typename Ptr>
static inline void ma_guard_max(Ptr cell, uint val) {
    if (val > atomic_load_explicit(cell, memory_order_relaxed))
        atomic_fetch_max_explicit(cell, val, memory_order_relaxed);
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

// Slim 16 B threadgroup slot (down from 32 B -> 4,116 B static TG, 4 TG/core!).
struct MALocalGroupSlot {
    atomic_uint first_inv;
    atomic_uint lo, mid, hi;
};

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_i64_dense(constant MAGroupSumParams& p [[buffer(0)]],
                               device const MAChunk* keys [[buffer(1)]],
                               device const MAChunk* values [[buffer(2)]],
                               device MAGroupSlot* out [[buffer(3)]],
                               device atomic_uint* retry [[buffer(4)]],
                               device atomic_uint* hll [[buffer(5)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint tile [[threadgroup_position_in_grid]]) {
    threadgroup MALocalGroupSlot local[MA_GPU_THREADS];
    threadgroup MALocalGroupSlot local_null;
    threadgroup atomic_uint tg_outside;

    const bool global_retry_start = atomic_load_explicit(retry, memory_order_relaxed) != 0u;
    const ulong begin = ulong(tile) * MA_GROUP_TILE;
    const ulong end = min(begin + MA_GROUP_TILE, ulong(p.rows));
    if (global_retry_start) {
        if (!p.reserved) return;
        // Another tile already triggered sparse hash retry: feed HLL sketch only,
        // skip reading `values` and skip flushing `local` to `out`.
        for (ulong row = begin + tid; row < end; row += MA_GPU_THREADS) {
            ulong key;
            if (ma_group_read(keys, p.key_chunks, uint(row), key)) {
                ma_hll_record(hll, key);
            }
        }
        return;
    }

    threadgroup MALocalGroupSlot& my = local[tid];
    atomic_store_explicit(&my.first_inv, 0u, memory_order_relaxed);
    atomic_store_explicit(&my.lo, 0u, memory_order_relaxed);
    atomic_store_explicit(&my.mid, 0u, memory_order_relaxed);
    atomic_store_explicit(&my.hi, 0u, memory_order_relaxed);
    if (tid == 0) {
        atomic_store_explicit(&local_null.first_inv, 0u, memory_order_relaxed);
        atomic_store_explicit(&local_null.lo, 0u, memory_order_relaxed);
        atomic_store_explicit(&local_null.mid, 0u, memory_order_relaxed);
        atomic_store_explicit(&local_null.hi, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_outside, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool outside = false;
    for (ulong row = begin + tid; row < end; row += MA_GPU_THREADS) {
        ulong key, value;
        if (!ma_group_read(keys, p.key_chunks, uint(row), key)) {
            if (!outside && p.keep_null_keys) {
                ma_guard_max(&local_null.first_inv, ~uint(row));
                if (ma_group_read_signed(values, p.value_chunks, p.value_width, uint(row), value)) {
                    const uint high = uint(value >> 32);
                    ma_group_add(&local_null.lo, &local_null.mid, &local_null.hi,
                                 uint(value), high, 0u - (high >> 31));
                }
            }
            continue;
        }
        if (key >= MA_GPU_THREADS) {
            outside = true;
            if (p.reserved) ma_hll_record(hll, key);
            continue;
        }
        if (outside) {
            if (p.reserved) ma_hll_record(hll, key);
            continue;
        }
        threadgroup MALocalGroupSlot& cell = local[uint(key)];
        ma_guard_max(&cell.first_inv, ~uint(row));
        if (ma_group_read_signed(values, p.value_chunks, p.value_width, uint(row), value)) {
            const uint high = uint(value >> 32);
            ma_group_add(&cell.lo, &cell.mid, &cell.hi, uint(value), high, 0u - (high >> 31));
        }
    }
    if (outside) {
        atomic_store_explicit(&tg_outside, 1u, memory_order_relaxed);
        atomic_store_explicit(retry, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint first = atomic_load_explicit(&my.first_inv, memory_order_relaxed);
    if (atomic_load_explicit(&tg_outside, memory_order_relaxed) != 0u ||
        atomic_load_explicit(retry, memory_order_relaxed) != 0u) {
        // Early-skip global slot flush on retry; fold any keys < 256 seen in this tile into HLL.
        if (first && p.reserved) ma_hll_record(hll, ulong(tid));
        return;
    }

    if (first) {
        device MAGroupSlot& dst = out[tid];
        ma_guard_max(&dst.first_inv, first);
        ma_group_add(&dst.lo, &dst.mid, &dst.hi,
                     atomic_load_explicit(&my.lo, memory_order_relaxed),
                     atomic_load_explicit(&my.mid, memory_order_relaxed),
                     atomic_load_explicit(&my.hi, memory_order_relaxed));
    }
    if (tid == 0 && p.keep_null_keys) {
        const uint nfirst = atomic_load_explicit(&local_null.first_inv, memory_order_relaxed);
        if (nfirst) {
            device MAGroupSlot& dst_null = out[p.slots];
            ma_guard_max(&dst_null.first_inv, nfirst);
            ma_group_add(&dst_null.lo, &dst_null.mid, &dst_null.hi,
                         atomic_load_explicit(&local_null.lo, memory_order_relaxed),
                         atomic_load_explicit(&local_null.mid, memory_order_relaxed),
                         atomic_load_explicit(&local_null.hi, memory_order_relaxed));
        }
    }
}

// Wait-free open-addressed hash table using 3 inline non-zero 22+22+20-bit
// tagged key limbs (bit 31 = 1). Drops ~99.99% of secondary `keys[winner-1]`
// random DRAM reads and removes the write-only `valid_count` atomic.
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_i64_hash(constant MAGroupSumParams& p [[buffer(0)]],
                              device const MAChunk* keys [[buffer(1)]],
                              device const MAChunk* values [[buffer(2)]],
                              device MAGroupSlot* out [[buffer(3)]],
                              device atomic_uint* retry [[buffer(4)]],
                              uint row [[thread_position_in_grid]]) {
    if (row >= p.rows || atomic_load_explicit(retry, memory_order_relaxed)) return;
    ulong key;
    if (!ma_group_read(keys, p.key_chunks, row, key)) {
        if (!p.keep_null_keys) return;
        device MAGroupSlot& cell = out[p.slots];
        ma_guard_max(&cell.first_inv, ~row);
        ulong value;
        if (ma_group_read_signed(values, p.value_chunks, p.value_width, row, value)) {
            const uint high = uint(value >> 32);
            ma_group_add(&cell.lo, &cell.mid, &cell.hi, uint(value), high, 0u - (high >> 31));
        }
        return;
    }
    const uint mask = p.slots - 1u;
    uint slot = uint(ma_mix64(key)) & mask;
    const uint t0 = uint(key & 0x3ffffful) | 0x80000000u;
    const uint t1 = uint((key >> 22) & 0x3ffffful) | 0x80000000u;
    const uint t2 = uint((key >> 44) & 0xffffful) | 0x80000000u;

    for (uint examined = 0; examined < p.probe_limit; ++examined) {
        device MAGroupSlot& cell = out[slot];
        if (ma_claim_owner(&cell.tag0, t0) == t0 &&
            ma_claim_owner(&cell.tag1, t1) == t1 &&
            ma_claim_owner(&cell.tag2, t2) == t2) {
            ma_guard_max(&cell.first_inv, ~row);
            ulong value;
            if (ma_group_read_signed(values, p.value_chunks, p.value_width, row, value)) {
                const uint high = uint(value >> 32);
                ma_group_add(&cell.lo, &cell.mid, &cell.hi, uint(value), high, 0u - (high >> 31));
            }
            return;
        }
        slot = (slot + 1u) & mask;
    }
    atomic_store_explicit(retry, 1u, memory_order_relaxed);
}

// ---- Q2: Two-key bounded code-pair sum (16 B slot, TG / L2-replicated) ------

struct MACodePairPlainSlot {
    uint first_inv, lo, hi, pad;
};

template<typename Ptr>
static inline void ma_code_sum_add(Ptr low, Ptr high, uint a, uint b) {
    if (a && atomic_fetch_add_explicit(low, a, memory_order_relaxed) > ~a) ++b;
    if (b) atomic_fetch_add_explicit(high, b, memory_order_relaxed);
}

static inline void ma_code_pair_add(device MACodePairSlot& slot, uint row, int value) {
    ma_guard_max(&slot.first_inv, ~row);
    if (value == 0) return;
    const uint low = as_type<uint>(value);
    const uint previous = atomic_fetch_add_explicit(&slot.lo, low, memory_order_relaxed);
    const uint high = (value < 0 ? ~0u : 0u) + uint(previous > ~low);
    if (high) atomic_fetch_add_explicit(&slot.hi, high, memory_order_relaxed);
}

template <typename Code>
static inline void ma_code_pair_contiguous(constant MACodePairParams& p, device const MAChunk* key0,
                                           device const MAChunk* key1, device const MAChunk* values,
                                           device MACodePairSlot* slots, device atomic_uint* error,
                                           uint row, uint tgid) {
    if (row >= p.rows) return;
    const uint a = uint(((device const Code*)key0[0].values)[row]);
    const uint b = uint(((device const Code*)key1[0].values)[row]);
    if (a >= p.card0 || b >= p.card1) {
        atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    const uint rep = p.replicas > 1u ? (tgid % p.replicas) : 0u;
    ma_code_pair_add(slots[ulong(rep) * ulong(p.slots) + (a * p.card1 + b)],
                     row, ((device const int*)values[0].values)[row]);
}

template <typename Code>
static inline void ma_code_pair_tg(constant MACodePairParams& p, device const MAChunk* key0,
                                   device const MAChunk* key1, device const MAChunk* values,
                                   device MACodePairSlot* slots, device atomic_uint* error,
                                   threadgroup atomic_uint* local_first,
                                   threadgroup atomic_uint* local_lo,
                                   threadgroup atomic_uint* local_hi,
                                   uint tgid, uint tid) {
    for (uint i = tid; i < p.slots; i += MA_GPU_THREADS) {
        atomic_store_explicit(&local_first[i], 0u, memory_order_relaxed);
        atomic_store_explicit(&local_lo[i], 0u, memory_order_relaxed);
        atomic_store_explicit(&local_hi[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const Code* k0_ptr = (device const Code*)key0[0].values;
    device const Code* k1_ptr = (device const Code*)key1[0].values;
    device const int* v_ptr = (device const int*)values[0].values;
    const ulong stride = ulong(p.grid_groups) * MA_GPU_THREADS;
    bool bad = false;
    for (ulong row = ulong(tgid) * MA_GPU_THREADS + tid; row < p.rows; row += stride) {
        const uint a = uint(k0_ptr[row]);
        const uint b = uint(k1_ptr[row]);
        if (a >= p.card0 || b >= p.card1) {
            bad = true;
            continue;
        }
        const uint key = a * p.card1 + b;
        ma_guard_max(&local_first[key], ~uint(row));
        const int val = v_ptr[row];
        if (val != 0) {
            ma_code_sum_add(&local_lo[key], &local_hi[key], as_type<uint>(val), val < 0 ? ~0u : 0u);
        }
    }
    if (bad) atomic_store_explicit(error, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.slots; i += MA_GPU_THREADS) {
        const uint f = atomic_load_explicit(&local_first[i], memory_order_relaxed);
        if (f) {
            device MACodePairSlot& dst = slots[i];
            ma_guard_max(&dst.first_inv, f);
            ma_code_sum_add(&dst.lo, &dst.hi,
                            atomic_load_explicit(&local_lo[i], memory_order_relaxed),
                            atomic_load_explicit(&local_hi[i], memory_order_relaxed));
        }
    }
}

#define MA_CODE_PAIR_CONTIGUOUS(NAME, TG_NAME, TYPE)                                                     \
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                                    \
kernel void NAME(constant MACodePairParams& p [[buffer(0)]], device const MAChunk* a [[buffer(1)]],      \
                 device const MAChunk* b [[buffer(2)]], device const MAChunk* v [[buffer(3)]],           \
                 device MACodePairSlot* slots [[buffer(4)]], device atomic_uint* error [[buffer(5)]],    \
                 uint row [[thread_position_in_grid]], uint tgid [[threadgroup_position_in_grid]]) {     \
    ma_code_pair_contiguous<TYPE>(p, a, b, v, slots, error, row, tgid);                                  \
}                                                                                                        \
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                                    \
kernel void TG_NAME(constant MACodePairParams& p [[buffer(0)]], device const MAChunk* a [[buffer(1)]],   \
                    device const MAChunk* b [[buffer(2)]], device const MAChunk* v [[buffer(3)]],        \
                    device MACodePairSlot* slots [[buffer(4)]], device atomic_uint* error [[buffer(5)]], \
                    uint tgid [[threadgroup_position_in_grid]],                                          \
                    uint tid [[thread_index_in_threadgroup]]) {                                          \
    threadgroup atomic_uint local_first[MA_CODE_PAIR_TG_MAX];                                            \
    threadgroup atomic_uint local_lo[MA_CODE_PAIR_TG_MAX];                                               \
    threadgroup atomic_uint local_hi[MA_CODE_PAIR_TG_MAX];                                               \
    ma_code_pair_tg<TYPE>(p, a, b, v, slots, error, local_first, local_lo, local_hi, tgid, tid);         \
}

MA_CODE_PAIR_CONTIGUOUS(ma_code_pair_sum_w1, ma_code_pair_sum_tg_w1, char)
MA_CODE_PAIR_CONTIGUOUS(ma_code_pair_sum_w2, ma_code_pair_sum_tg_w2, short)
MA_CODE_PAIR_CONTIGUOUS(ma_code_pair_sum_w4, ma_code_pair_sum_tg_w4, int)

static inline bool ma_code_pair_read(device const MAChunk* chunks, uint count, uint width, uint row, thread int& result) {
    device const MAChunk& chunk = chunks[count == 1 ? 0 : ma_find(chunks, count, row)];
    const ulong at = ulong(row) - chunk.first;
    if (chunk.validity && !ma_bit(chunk.validity, at)) return false;
    if (width == 1) result = ((device const char*)chunk.values)[at];
    else if (width == 2) result = ((device const short*)chunk.values)[at];
    else result = ((device const int*)chunk.values)[at];
    return true;
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_code_pair_sum_general(constant MACodePairParams& p [[buffer(0)]],
                                     device const MAChunk* key0 [[buffer(1)]],
                                     device const MAChunk* key1 [[buffer(2)]],
                                     device const MAChunk* values [[buffer(3)]],
                                     device MACodePairSlot* slots [[buffer(4)]],
                                     device atomic_uint* error [[buffer(5)]],
                                     uint row [[thread_position_in_grid]],
                                     uint tgid [[threadgroup_position_in_grid]]) {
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
    const uint rep = p.replicas > 1u ? (tgid % p.replicas) : 0u;
    ma_code_pair_add(slots[ulong(rep) * ulong(p.slots) + (uint(a) * p.card1 + uint(b))], row, value);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_code_pair_merge(constant MACodePairParams& p [[buffer(0)]],
                               device MACodePairPlainSlot* slots [[buffer(1)]],
                               uint key [[thread_position_in_grid]]) {
    if (key >= p.slots) return;
    MACodePairPlainSlot acc = slots[key];
    ulong sum = (ulong(acc.hi) << 32) | ulong(acc.lo);
    for (uint r = 1u; r < p.replicas; ++r) {
        const MACodePairPlainSlot s = slots[ulong(r) * ulong(p.slots) + key];
        if (!s.first_inv) continue;
        if (s.first_inv > acc.first_inv) acc.first_inv = s.first_inv;
        sum += (ulong(s.hi) << 32) | ulong(s.lo);
    }
    acc.lo = uint(sum);
    acc.hi = uint(sum >> 32);
    slots[key] = acc;
}

// ---- Q1: Single-key bounded code sum (char4/short4/int4 + 8x/4x TG replicas) -

template<typename Code, uint REPS, uint MAX_CARD>
static inline void ma_code_sum_tile_rep(constant MACodeSumParams& p,
                                        device const MAChunk* keys,
                                        device const MAChunk* values,
                                        device MACodePairSlot* totals,
                                        device atomic_uint* error,
                                        threadgroup atomic_uint* local_first,
                                        threadgroup atomic_uint* local_lo,
                                        threadgroup atomic_uint* local_hi,
                                        uint tid,
                                        ushort group,
                                        uint tile) {
    if (tid < p.cardinality) atomic_store_explicit(&local_first[tid], 0u, memory_order_relaxed);
    if (MAX_CARD == 128u) {
        const uint c = tid & 127u;
        const uint r_base = (tid >> 7) * 4u;
        if (c < p.cardinality) {
            for (uint k = 0u; k < 4u; ++k) {
                const uint idx = (r_base + k) * MAX_CARD + c;
                atomic_store_explicit(&local_lo[idx], 0u, memory_order_relaxed);
                atomic_store_explicit(&local_hi[idx], 0u, memory_order_relaxed);
            }
        }
    } else if (tid < p.cardinality) {
        for (uint r = 0u; r < REPS; ++r) {
            const uint idx = r * MAX_CARD + tid;
            atomic_store_explicit(&local_lo[idx], 0u, memory_order_relaxed);
            atomic_store_explicit(&local_hi[idx], 0u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const Code* k_ptr = (device const Code*)keys[0].values;
    device const int* v_ptr = (device const int*)values[0].values;
    const uint rep_off = (REPS == 8u ? uint(group) : uint(group >> 1)) * MAX_CARD;
    threadgroup atomic_uint* my_lo = local_lo + rep_off;
    threadgroup atomic_uint* my_hi = local_hi + rep_off;
    const ulong begin = ulong(tile) * MA_GROUP_TILE;
    const ulong end = min(begin + MA_GROUP_TILE, ulong(p.rows));
    const bool aligned4 =
        ((reinterpret_cast<uintptr_t>(k_ptr) & uintptr_t(4u * sizeof(Code) - 1u)) == 0u) &&
        ((reinterpret_cast<uintptr_t>(v_ptr) & uintptr_t(15u)) == 0u);
    bool bad = false;

    if (aligned4 && (end - begin) == MA_GROUP_TILE) {
        for (uint round = 0u; round < 4u; ++round) {
            const ulong at = begin + ulong(round) * (MA_GPU_THREADS * 4u) + ulong(tid) * 4u;
            const vec<Code, 4> cv = *(device const vec<Code, 4>*)(k_ptr + at);
            const int4 vv = *(device const int4*)(v_ptr + at);
            const int cs[4] = {int(cv.x), int(cv.y), int(cv.z), int(cv.w)};
            const int vs[4] = {vv.x, vv.y, vv.z, vv.w};
            for (uint j = 0u; j < 4u; ++j) {
                const uint uc = uint(cs[j]);
                if (uc >= p.cardinality) {
                    bad = true;
                    continue;
                }
                ma_guard_max(&local_first[uc], ~uint(at + j));
                const int val = vs[j];
                if (val != 0) ma_code_sum_add(&my_lo[uc], &my_hi[uc], as_type<uint>(val), 0u - uint(val < 0));
            }
        }
    } else {
        for (ulong at = begin + tid; at < end; at += MA_GPU_THREADS) {
            const uint uc = uint(int(k_ptr[at]));
            if (uc >= p.cardinality) {
                bad = true;
                continue;
            }
            ma_guard_max(&local_first[uc], ~uint(at));
            const int val = v_ptr[at];
            if (val != 0) ma_code_sum_add(&my_lo[uc], &my_hi[uc], as_type<uint>(val), 0u - uint(val < 0));
        }
    }
    if (bad) atomic_store_explicit(error, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.cardinality) {
        const uint first = atomic_load_explicit(&local_first[tid], memory_order_relaxed);
        if (first) {
            // Join the halves as a vector. When they are widened and shifted, the compiler of
            // macOS 26 for the M1 and M2 turns the threadgroup load into one that it refuses.
            ulong acc = 0ul;
            for (uint r = 0u; r < REPS; ++r) {
                const uint idx = r * MAX_CARD + tid;
                acc += as_type<ulong>(uint2(atomic_load_explicit(&local_lo[idx], memory_order_relaxed),
                                            atomic_load_explicit(&local_hi[idx], memory_order_relaxed)));
            }
            device MACodePairSlot& dst = totals[tid];
            ma_guard_max(&dst.first_inv, first);
            ma_code_sum_add(&dst.lo, &dst.hi, uint(acc), uint(acc >> 32));
        }
    }
}

#define MA_SINGLE_CODE_SUM(SUFFIX, TYPE)                                                                  \
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                                     \
kernel void ma_single_code_sum_r8_##SUFFIX(constant MACodeSumParams& p [[buffer(0)]],                     \
                                           device const MAChunk* keys [[buffer(1)]],                      \
                                           device const MAChunk* values [[buffer(2)]],                    \
                                           device MACodePairSlot* totals [[buffer(3)]],                   \
                                           device atomic_uint* error [[buffer(4)]],                       \
                                           uint tid [[thread_index_in_threadgroup]],                      \
                                           ushort group [[simdgroup_index_in_threadgroup]],               \
                                           uint tile [[threadgroup_position_in_grid]]) {                  \
    threadgroup atomic_uint local_first[128];                                                             \
    threadgroup atomic_uint local_lo[8u * 128u];                                                          \
    threadgroup atomic_uint local_hi[8u * 128u];                                                          \
    ma_code_sum_tile_rep<TYPE, 8u, 128u>(p, keys, values, totals, error,                                  \
                                         local_first, local_lo, local_hi, tid, group, tile);              \
}                                                                                                         \
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                                     \
kernel void ma_single_code_sum_##SUFFIX(constant MACodeSumParams& p [[buffer(0)]],                        \
                                        device const MAChunk* keys [[buffer(1)]],                         \
                                        device const MAChunk* values [[buffer(2)]],                       \
                                        device MACodePairSlot* totals [[buffer(3)]],                      \
                                        device atomic_uint* error [[buffer(4)]],                          \
                                        uint tid [[thread_index_in_threadgroup]],                         \
                                        ushort group [[simdgroup_index_in_threadgroup]],                  \
                                        uint tile [[threadgroup_position_in_grid]]) {                     \
    threadgroup atomic_uint local_first[256];                                                             \
    threadgroup atomic_uint local_lo[4u * 256u];                                                          \
    threadgroup atomic_uint local_hi[4u * 256u];                                                          \
    ma_code_sum_tile_rep<TYPE, 4u, 256u>(p, keys, values, totals, error,                                  \
                                         local_first, local_lo, local_hi, tid, group, tile);              \
}
MA_SINGLE_CODE_SUM(w1, char)
MA_SINGLE_CODE_SUM(w2, short)
MA_SINGLE_CODE_SUM(w4, int)

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_single_code_sum_chunked(constant MACodeSumParams& p [[buffer(0)]],
                                       device const MAChunk* keys [[buffer(1)]],
                                       device const MAChunk* values [[buffer(2)]],
                                       device MACodePairSlot* totals [[buffer(3)]],
                                       device atomic_uint* error [[buffer(4)]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint tile [[threadgroup_position_in_grid]]) {
    threadgroup atomic_uint local_first[MA_GPU_THREADS];
    threadgroup atomic_uint local_lo[MA_GPU_THREADS];
    threadgroup atomic_uint local_hi[MA_GPU_THREADS];
    atomic_store_explicit(&local_first[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&local_lo[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&local_hi[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong end = min((ulong(tile) + 1) * MA_GROUP_TILE, ulong(p.rows));
    bool bad = false;
    for (ulong at = ulong(tile) * MA_GROUP_TILE + tid; at < end; at += MA_GPU_THREADS) {
        int code = 0, value = 0;
        if (!ma_code_pair_read(keys, p.key_chunks, p.key_width, uint(at), code)) continue;
        if (uint(code) >= p.cardinality) {
            bad = true;
            continue;
        }
        ma_guard_max(&local_first[code], ~uint(at));
        if (!ma_code_pair_read(values, p.value_chunks, 4u, uint(at), value)) continue;
        if (value != 0) ma_code_sum_add(&local_lo[code], &local_hi[code], as_type<uint>(value), 0u - uint(value < 0));
    }
    if (bad) atomic_store_explicit(error, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint first = atomic_load_explicit(&local_first[tid], memory_order_relaxed);
    if (first) {
        device MACodePairSlot& dst = totals[tid];
        ma_guard_max(&dst.first_inv, first);
        ma_code_sum_add(&dst.lo, &dst.hi,
                        atomic_load_explicit(&local_lo[tid], memory_order_relaxed),
                        atomic_load_explicit(&local_hi[tid], memory_order_relaxed));
    }
}

// ---- Multi-column GPU factorization kernels ---------------------------------

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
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

static inline void ma_factorize_load_key8(MAFactorizeKeyDesc desc, device const MAChunk* chunks,
                                          bool numeric_floats, uint row,
                                          thread bool& missing, thread ulong& val) {
    device const MAChunk* kc = chunks + desc.chunk_offset;
    device const MAChunk& ch = kc[desc.chunk_count == 1u ? 0u : ma_find(kc, desc.chunk_count, row)];
    const ulong loc = ulong(row) - ch.first;
    missing = ch.validity && !ma_bit(ch.validity, loc);
    val = 0ul;
    if (missing) return;
    if (desc.kind == MA_FACTORIZE_KIND_FLOAT) {
        if (desc.byte_width == 4u) {
            uint v = ((device const uint*)ch.values)[loc];
            if (numeric_floats) {
                if ((v & 0x7fffffffu) > 0x7f800000u) { missing = true; return; }
                if (v == 0x80000000u) v = 0u;
            }
            val = ulong(v);
        } else {
            ulong v = ((device const ulong*)ch.values)[loc];
            if (numeric_floats) {
                if ((v & 0x7ffffffffffffffful) > 0x7ff0000000000000ul) { missing = true; return; }
                if (v == 0x8000000000000000ul) v = 0ul;
            }
            val = v;
        }
    } else if (desc.kind == MA_FACTORIZE_KIND_BOOL) {
        val = ma_bit(ch.values, loc) ? 1ul : 0ul;
    } else if (desc.byte_width == 1u) {
        val = ulong(((device const uchar*)ch.values)[loc]);
    } else if (desc.byte_width == 2u) {
        val = ulong(((device const ushort*)ch.values)[loc]);
    } else if (desc.byte_width == 4u) {
        val = ulong(((device const uint*)ch.values)[loc]);
    } else {
        val = ((device const ulong*)ch.values)[loc];
    }
}

static inline bool ma_factorize_wide_equal(MAFactorizeKeyDesc desc, device const MAChunk* chunks,
                                           uint row_a, uint row_b, thread bool& ma_out, thread bool& mb_out) {
    device const MAChunk* kc = chunks + desc.chunk_offset;
    device const MAChunk& ca = kc[desc.chunk_count == 1u ? 0u : ma_find(kc, desc.chunk_count, row_a)];
    device const MAChunk& cb = kc[desc.chunk_count == 1u ? 0u : ma_find(kc, desc.chunk_count, row_b)];
    const ulong la = ulong(row_a) - ca.first;
    const ulong lb = ulong(row_b) - cb.first;
    ma_out = ca.validity && !ma_bit(ca.validity, la);
    mb_out = cb.validity && !ma_bit(cb.validity, lb);
    if (ma_out != mb_out) return false;
    if (ma_out) return true;
    const uint words = (desc.byte_width == 16u) ? 2u : 4u;
    device const ulong* pa = (device const ulong*)ca.values + la * words;
    device const ulong* pb = (device const ulong*)cb.values + lb * words;
    for (uint w = 0u; w < words; ++w) {
        if (pa[w] != pb[w]) return false;
    }
    return true;
}

// Evaluates `(excluded, is_run_start)` for every lane in a 32-lane SIMD group
// using `simd_shuffle_up` so 31 of 32 lanes avoid re-reading `prev_r` keys
// (-48.4% random DRAM reads). ALL 32 SIMD lanes MUST execute this helper.
static inline void ma_factorize_eval_run_simd(constant MAFactorizeParams& p,
                                              device const MAFactorizeKeyDesc* keys,
                                              device const MAChunk* chunks,
                                              device const uint* sorted_rows,
                                              uint idx,
                                              ushort lane,
                                              thread bool& out_excluded,
                                              thread bool& out_run_start) {
    const bool active = idx < p.rows;
    const bool num_flt = p.numeric_floats != 0u;
    const bool need_prev = active && idx > 0u;
    const uint my_r = active ? sorted_rows[idx] : 0u;
    const uint shuf_prev_r = simd_shuffle_up(my_r, 1);
    const uint prev_r = (lane > 0u) ? shuf_prev_r : (need_prev ? sorted_rows[idx - 1u] : 0u);

    bool my_any_miss = false;
    bool prev_any_miss = false;
    bool equal_prev = true;

    for (uint k = 0u; k < p.num_keys; ++k) {
        const MAFactorizeKeyDesc desc = keys[k];
        if (desc.kind == MA_FACTORIZE_KIND_NULL || desc.chunk_count == 0u) {
            my_any_miss = true;
            prev_any_miss = true;
            continue;
        }
        if (desc.byte_width <= 8u || desc.kind == MA_FACTORIZE_KIND_BOOL) {
            bool my_m = false;
            ulong my_v = 0ul;
            if (active) ma_factorize_load_key8(desc, chunks, num_flt, my_r, my_m, my_v);
            const bool shuf_m = simd_shuffle_up(my_m ? 1u : 0u, 1) != 0u;
            const ulong shuf_v = ma_shuffle_up(my_v, 1);
            bool pm = shuf_m;
            ulong pv = shuf_v;
            if (lane == 0u && need_prev) {
                ma_factorize_load_key8(desc, chunks, num_flt, prev_r, pm, pv);
            }
            if (active) {
                if (my_m) my_any_miss = true;
                if (need_prev) {
                    if (pm) prev_any_miss = true;
                    if (my_m != pm || (!my_m && my_v != pv)) equal_prev = false;
                }
            }
        } else if (active) {
            if (need_prev) {
                bool ma = false, mb = false;
                if (!ma_factorize_wide_equal(desc, chunks, prev_r, my_r, ma, mb)) equal_prev = false;
                if (ma) prev_any_miss = true;
                if (mb) my_any_miss = true;
            } else {
                device const MAChunk* kc = chunks + desc.chunk_offset;
                device const MAChunk& ch = kc[desc.chunk_count == 1u ? 0u : ma_find(kc, desc.chunk_count, my_r)];
                if (ch.validity && !ma_bit(ch.validity, ulong(my_r) - ch.first)) my_any_miss = true;
            }
        }
    }

    out_excluded = active && !p.encode_nulls && my_any_miss;
    if (!active || out_excluded) {
        out_run_start = false;
    } else if (idx == 0u) {
        out_run_start = true;
    } else {
        const bool prev_excl = !p.encode_nulls && prev_any_miss;
        out_run_start = prev_excl || !equal_prev;
    }
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_factorize_mark_runs(constant MAFactorizeParams& p [[buffer(0)]],
                                   device const MAFactorizeKeyDesc* keys [[buffer(1)]],
                                   device const MAChunk* chunks [[buffer(2)]],
                                   device const uint* sorted_rows [[buffer(3)]],
                                   device uchar* excluded_flags [[buffer(4)]],
                                   device ulong* run_flags [[buffer(5)]],
                                   device atomic_uint* missing_total [[buffer(6)]],
                                   uint idx [[thread_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]],
                                   ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    bool excluded = false;
    bool run_start = false;
    ma_factorize_eval_run_simd(p, keys, chunks, sorted_rows, idx, lane, excluded, run_start);
    if (idx < p.rows) {
        excluded_flags[idx] = uchar(excluded ? 1u : 0u);
        run_flags[idx] = run_start ? 1ul : 0ul;
    }
    ma_add_count(excluded ? 1u : 0u, partials, missing_total, tid, lane, group);
}

// Packed 32-bit ballot mark-runs for fused `factorize_to_csr` (C2):
// reduces scanned count arrays by 32x (`N` -> `ceil(N / 32)`).
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_factorize_mark_runs_ballot(constant MAFactorizeParams& p [[buffer(0)]],
                                          device const MAFactorizeKeyDesc* keys [[buffer(1)]],
                                          device const MAChunk* chunks [[buffer(2)]],
                                          device const uint* sorted_rows [[buffer(3)]],
                                          device uint* run_words [[buffer(4)]],
                                          device uint* excl_words [[buffer(5)]],
                                          device uint* run_word_counts [[buffer(6)]],
                                          device uint* active_word_counts [[buffer(7)]],
                                          device atomic_uint* missing_total [[buffer(8)]],
                                          uint idx [[thread_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          ushort lane [[thread_index_in_simdgroup]],
                                          ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    bool excluded = false;
    bool run_start = false;
    ma_factorize_eval_run_simd(p, keys, chunks, sorted_rows, idx, lane, excluded, run_start);

    const bool active = idx < p.rows;
    const uint rword = uint(ulong(simd_ballot(run_start)));
    const uint eword = uint(ulong(simd_ballot(excluded)));
    const uint aword = uint(ulong(simd_ballot(active && !excluded)));
    const uint w = idx >> 5;
    if (lane == 0u && (ulong(w) * 32ul) < ulong(p.rows)) {
        run_words[w] = rword;
        excl_words[w] = eword;
        run_word_counts[w] = popcount(rword);
        active_word_counts[w] = popcount(aword);
    }
    ma_add_count(excluded ? 1u : 0u, partials, missing_total, tid, lane, group);
}

// CSR finish when `missing == 0`: widens u32 `sorted_rows` into u64 `seg_positions`
// while collecting run offsets and representatives in 1 pass.
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_factorize_collect_csr_direct(constant MAFactorizeParams& p [[buffer(0)]],
                                            device const uint* sorted_rows [[buffer(1)]],
                                            device const uint* run_words [[buffer(2)]],
                                            device const uint* run_word_offsets [[buffer(3)]],
                                            device ulong* first_reps [[buffer(4)]],
                                            device ulong* seg_offsets [[buffer(5)]],
                                            device ulong* seg_positions [[buffer(6)]],
                                            uint idx [[thread_position_in_grid]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
    if (idx == 0u) seg_offsets[p.groups] = ulong(p.rows);
    if (idx >= p.rows) return;
    const ulong src_row = ulong(sorted_rows[idx]);
    seg_positions[idx] = src_row;
    const uint w = idx >> 5;
    const uint rword = run_words[w];
    if ((rword >> lane) & 1u) {
        const uint low_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
        const ulong run_id = ulong(run_word_offsets[w] + popcount(rword & low_mask));
        first_reps[run_id] = src_row;
        seg_offsets[run_id] = ulong(idx);
    }
}

// Compacting CSR finish when `missing > 0`: drops excluded rows while building
// `seg_positions`, `seg_offsets`, and `first_reps` in 1 pass (no 2nd sort!).
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_factorize_compact_csr(constant MAFactorizeParams& p [[buffer(0)]],
                                     device const uint* sorted_rows [[buffer(1)]],
                                     device const uint* run_words [[buffer(2)]],
                                     device const uint* excl_words [[buffer(3)]],
                                     device const uint* run_word_offsets [[buffer(4)]],
                                     device const uint* active_word_offsets [[buffer(5)]],
                                     device ulong* first_reps [[buffer(6)]],
                                     device ulong* seg_offsets [[buffer(7)]],
                                     device ulong* seg_positions [[buffer(8)]],
                                     uint idx [[thread_position_in_grid]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    if (idx == 0u) seg_offsets[p.groups] = ulong(active_word_offsets[(ulong(p.rows) + 31ul) >> 5]);
    if (idx >= p.rows) return;
    const uint w = idx >> 5;
    const uint eword = excl_words[w];
    if ((eword >> lane) & 1u) return;
    const uint low_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
    const ulong out_pos = ulong(active_word_offsets[w] + popcount((~eword) & low_mask));
    const ulong src_row = ulong(sorted_rows[idx]);
    seg_positions[out_pos] = src_row;
    const uint rword = run_words[w];
    if ((rword >> lane) & 1u) {
        const ulong run_id = ulong(run_word_offsets[w] + popcount(rword & low_mask));
        first_reps[run_id] = src_row;
        seg_offsets[run_id] = out_pos;
    }
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_factorize_widen_perm(constant MAFactorizeParams& p [[buffer(0)]],
                                    device const uint* perm_u32 [[buffer(1)]],
                                    device const ulong* in_reps [[buffer(2)]],
                                    device ulong* perm_u64 [[buffer(3)]],
                                    device ulong* out_reps [[buffer(4)]],
                                    uint c [[thread_position_in_grid]]) {
    if (c >= p.groups) return;
    const uint run_id = perm_u32[c];
    perm_u64[c] = ulong(run_id);
    out_reps[c] = in_reps[run_id];
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_factorize_compose_perm_u64(constant MAFactorizeParams& p [[buffer(0)]],
                                          device const ulong* first_ordered_reps [[buffer(1)]],
                                          device const uint* first_ordered_runs [[buffer(2)]],
                                          device const uint* ord [[buffer(3)]],
                                          device ulong* final_reps [[buffer(4)]],
                                          device ulong* out_perm_u64 [[buffer(5)]],
                                          uint c [[thread_position_in_grid]]) {
    if (c >= p.groups) return;
    const uint src = ord[c];
    final_reps[c] = first_ordered_reps[src];
    out_perm_u64[c] = ulong(first_ordered_runs[src]);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_factorize_collect_reps(constant MAFactorizeParams& p [[buffer(0)]],
                                      device const uint* sorted_rows [[buffer(1)]],
                                      device const uint* run_words [[buffer(2)]],
                                      device const uint* run_word_offsets [[buffer(3)]],
                                      device ulong* first_reps [[buffer(4)]],
                                      uint idx [[thread_position_in_grid]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    if (idx >= p.rows) return;
    const uint w = idx >> 5;
    const uint rword = run_words[w];
    if ((rword >> lane) & 1u) {
        const uint low_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
        first_reps[run_word_offsets[w] + popcount(rword & low_mask)] = ulong(sorted_rows[idx]);
    }
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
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

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_factorize_apply_perm_u64(constant MAFactorizeParams& p [[buffer(0)]],
                                        device const ulong* first_ordered_reps [[buffer(1)]],
                                        device const uint* first_ordered_runs [[buffer(2)]],
                                        device const uint* ord [[buffer(3)]],
                                        device ulong* final_reps [[buffer(4)]],
                                        device uint* remap [[buffer(5)]],
                                        uint c [[thread_position_in_grid]]) {
    if (c >= p.groups) return;
    const uint src = ord[c];
    final_reps[c] = first_ordered_reps[src];
    remap[first_ordered_runs[src]] = c;
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_factorize_scatter_codes(constant MAFactorizeParams& p [[buffer(0)]],
                                       device const uint* sorted_rows [[buffer(1)]],
                                       device const uint* excl_words [[buffer(2)]],
                                       device const uint* run_words [[buffer(3)]],
                                       device const uint* run_word_offsets [[buffer(4)]],
                                       device const uint* remap [[buffer(5)]],
                                       device long* codes_values [[buffer(6)]],
                                       uint idx [[thread_position_in_grid]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    if (idx >= p.rows) return;
    const ulong r = ulong(sorted_rows[idx]);
    const uint w = idx >> 5;
    if ((excl_words[w] >> lane) & 1u) {
        codes_values[r] = -1l;
        return;
    }
    const uint incl_mask = 0xffffffffu >> (31u - lane);
    const uint run_id = run_word_offsets[w] + popcount(run_words[w] & incl_mask) - 1u;
    codes_values[r] = p.has_remap ? long(remap[run_id]) : long(run_id);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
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

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_csr_flags(constant MAGroupCsrParams& p [[buffer(0)]],
                               device const long* codes [[buffer(1)]],
                               device ulong* flags [[buffer(2)]],
                               uint r [[thread_position_in_grid]]) {
    if (r < p.rows) flags[r] = codes[r] >= 0 ? 1ul : 0ul;
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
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

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_count_all(constant MAGroupCsrParams& p [[buffer(0)]],
                               device const ulong* seg_offsets [[buffer(1)]],
                               device long* out_counts [[buffer(2)]],
                               uint g [[thread_position_in_grid]]) {
    if (g < p.num_groups) out_counts[g] = long(seg_offsets[g + 1u] - seg_offsets[g]);
}

// O(G) direct FIRST / LAST when the payload column has no nulls (and no NaN skip needed).
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_first_last_direct(constant MAGroupCsrParams& p [[buffer(0)]],
                                       device const ulong* seg_offsets [[buffer(1)]],
                                       device const ulong* seg_positions [[buffer(2)]],
                                       device long* out_idx [[buffer(3)]],
                                       device atomic_uint* null_total [[buffer(4)]],
                                       uint g [[thread_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]],
                                       ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    bool is_null = false;
    if (g < p.num_groups) {
        const ulong lo = seg_offsets[g];
        const ulong hi = seg_offsets[g + 1u];
        if (lo == hi) {
            out_idx[g] = -1l;
            is_null = true;
        } else {
            const ulong pos = (p.op == 0u) ? lo : (hi - 1ul);
            out_idx[g] = long(p.level != 0u ? seg_positions[pos] : pos);
        }
    }
    ma_add_count(is_null ? 1u : 0u, partials, null_total, tid, lane, group);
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

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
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

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_count_valid(constant MAGroupCsrParams& p [[buffer(0)]],
                                 device const ulong* seg_offsets [[buffer(1)]],
                                 device const ulong* prefix_valid [[buffer(2)]],
                                 device long* out_counts [[buffer(3)]],
                                 uint g [[thread_position_in_grid]]) {
    if (g < p.num_groups)
        out_counts[g] = long(prefix_valid[seg_offsets[g + 1u]] - prefix_valid[seg_offsets[g]]);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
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

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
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

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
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

// Fast 1-thread-per-row coalesced gather for non-null payload columns (no validity write).
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_gather_nonnull(constant MAGroupPayloadParams& p [[buffer(0)]],
                                    device const MAChunk* chunks [[buffer(1)]],
                                    device const ulong* seg_positions [[buffer(2)]],
                                    device uchar* out_values [[buffer(3)]],
                                    uint pos [[thread_position_in_grid]]) {
    if (ulong(pos) >= p.count) return;
    const ulong r = p.use_positions ? seg_positions[pos] : ulong(pos);
    device const MAChunk& ch = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, r)];
    const ulong local = r - ch.first;
    if (p.out_width == 4u) {
        uint out_word = 0u;
        if (p.kind == MA_PAYLOAD_SIGNED) {
            int sv = 0;
            if (p.in_width == 1u) sv = int(((device const char*)ch.values)[local]);
            else if (p.in_width == 2u) sv = int(((device const short*)ch.values)[local]);
            else sv = ((device const int*)ch.values)[local];
            out_word = as_type<uint>(sv);
        } else if (p.kind == MA_PAYLOAD_BOOL) {
            out_word = ma_bit(ch.values, local) ? 1u : 0u;
        } else {
            if (p.in_width == 1u) out_word = uint(((device const uchar*)ch.values)[local]);
            else if (p.in_width == 2u) out_word = uint(((device const ushort*)ch.values)[local]);
            else out_word = ((device const uint*)ch.values)[local];
        }
        ((device uint*)out_values)[pos] = out_word;
    } else {
        ulong out_word = 0ul;
        if (p.kind == MA_PAYLOAD_SIGNED) {
            long sv = 0l;
            if (p.in_width == 1u) sv = long(((device const char*)ch.values)[local]);
            else if (p.in_width == 2u) sv = long(((device const short*)ch.values)[local]);
            else if (p.in_width == 4u) sv = long(((device const int*)ch.values)[local]);
            else sv = ((device const long*)ch.values)[local];
            out_word = as_type<ulong>(sv);
        } else if (p.kind == MA_PAYLOAD_BOOL) {
            out_word = ma_bit(ch.values, local) ? 1ul : 0ul;
        } else {
            if (p.in_width == 1u) out_word = ulong(((device const uchar*)ch.values)[local]);
            else if (p.in_width == 2u) out_word = ulong(((device const ushort*)ch.values)[local]);
            else if (p.in_width == 4u) out_word = ulong(((device const uint*)ch.values)[local]);
            else out_word = ((device const ulong*)ch.values)[local];
        }
        ((device ulong*)out_values)[pos] = out_word;
    }
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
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

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_narrow_w1(constant MAGroupCsrParams& p [[buffer(0)]],
                               device const uint* src [[buffer(1)]],
                               device uchar* dst [[buffer(2)]],
                               uint g [[thread_position_in_grid]]) {
    if (g < p.num_groups) dst[g] = uchar(src[g]);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_narrow_w2(constant MAGroupCsrParams& p [[buffer(0)]],
                               device const uint* src [[buffer(1)]],
                               device ushort* dst [[buffer(2)]],
                               uint g [[thread_position_in_grid]]) {
    if (g < p.num_groups) dst[g] = ushort(src[g]);
}

// Shared 64-row block count builder from raw `seg_offsets` (with simd_max!).
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_block_counts_64(constant MAGroupCsrParams& p [[buffer(0)]],
                                     device const ulong* seg_offsets [[buffer(1)]],
                                     device ulong* block_counts [[buffer(2)]],
                                     device atomic_uint* max_blocks [[buffer(3)]],
                                     uint g [[thread_position_in_grid]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    uint local_n = 0u;
    if (g < p.num_groups) {
        const ulong len = seg_offsets[g + 1u] - seg_offsets[g];
        const ulong n = len ? (len + 63ul) / 64ul : 0ul;
        block_counts[g] = n;
        local_n = uint(n);
    }
    const uint m = simd_max(local_n);
    if (lane == 0u && m) atomic_fetch_max_explicit(max_blocks, m, memory_order_relaxed);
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

// Indirect 64-row SIMD-cooperative wrap SUM(i64/u64): eliminates dead
// `gathered_val` write and the full-N `prefix_sum` scan!
// Dispatch 1 SIMD group (32 lanes) per 64-row block.
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_wrap_sum_blocks(constant MAGroupPayloadParams& p [[buffer(0)]],
                                     device const MAChunk* chunks [[buffer(1)]],
                                     device const ulong* seg_offsets [[buffer(2)]],
                                     device const ulong* seg_positions [[buffer(3)]],
                                     device const ulong* block_starts [[buffer(4)]],
                                     device atomic_uint* out_u32 [[buffer(5)]],
                                     uint tgid [[threadgroup_position_in_grid]],
                                     ushort lane [[thread_index_in_simdgroup]],
                                     ushort group [[simdgroup_index_in_threadgroup]]) {
    const ulong blk = ulong(tgid) * MA_GPU_SIMD_GROUPS + ulong(group);
    if (blk >= p.count) return; // uniform across SIMD group
    uint seg = 0u;
    ulong lo = 0ul, hi = 0ul;
    if (lane == 0u) {
        seg = ma_f32_owner_segment(block_starts, p.num_groups, blk);
        const ulong seg_begin = seg_offsets[seg];
        const ulong seg_end = seg_offsets[seg + 1u];
        lo = seg_begin + (blk - block_starts[seg]) * 64ul;
        hi = min(seg_end, lo + 64ul);
    }
    seg = simd_broadcast_first(seg);
    const uint lo_l = simd_broadcast_first(uint(lo));
    const uint lo_h = simd_broadcast_first(uint(lo >> 32));
    const uint hi_l = simd_broadcast_first(uint(hi));
    const uint hi_h = simd_broadcast_first(uint(hi >> 32));
    lo = (ulong(lo_h) << 32) | ulong(lo_l);
    hi = (ulong(hi_h) << 32) | ulong(hi_l);

    ulong v = 0ul;
    const ulong i0 = lo + lane;
    if (i0 < hi) {
        const ulong r = p.use_positions ? seg_positions[i0] : i0;
        device const MAChunk& ch = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, r)];
        const ulong loc = r - ch.first;
        if (!ch.validity || ma_bit(ch.validity, loc)) v += ((device const ulong*)ch.values)[loc];
    }
    const ulong i1 = lo + 32ul + lane;
    if (i1 < hi) {
        const ulong r = p.use_positions ? seg_positions[i1] : i1;
        device const MAChunk& ch = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, r)];
        const ulong loc = r - ch.first;
        if (!ch.validity || ma_bit(ch.validity, loc)) v += ((device const ulong*)ch.values)[loc];
    }
    const MAWide incl = ma_simd_inclusive(MAWide{v, 0u}, lane);
    if (lane == 31u && incl.lo != 0ul) {
        ma_code_sum_add(&out_u32[ulong(seg) * 2ul], &out_u32[ulong(seg) * 2ul + 1ul],
                        uint(incl.lo), uint(incl.lo >> 32));
    }
}

// Same 64-row wrap SUM(i64/u64) reading directly from an already-cached gathered buffer
// (nulls already zeroed during gather!).
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_wrap_sum_cached(constant MAGroupCsrParams& p [[buffer(0)]],
                                     device const ulong* seg_offsets [[buffer(1)]],
                                     device const ulong* block_starts [[buffer(2)]],
                                     device const ulong* gathered [[buffer(3)]],
                                     device atomic_uint* out_u32 [[buffer(4)]],
                                     uint tgid [[threadgroup_position_in_grid]],
                                     ushort lane [[thread_index_in_simdgroup]],
                                     ushort group [[simdgroup_index_in_threadgroup]]) {
    const ulong blk = ulong(tgid) * MA_GPU_SIMD_GROUPS + ulong(group);
    if (blk >= p.total_blocks) return;
    uint seg = 0u;
    ulong lo = 0ul, hi = 0ul;
    if (lane == 0u) {
        seg = ma_f32_owner_segment(block_starts, p.num_groups, blk);
        const ulong seg_begin = seg_offsets[seg];
        const ulong seg_end = seg_offsets[seg + 1u];
        lo = seg_begin + (blk - block_starts[seg]) * 64ul;
        hi = min(seg_end, lo + 64ul);
    }
    seg = simd_broadcast_first(seg);
    const uint lo_l = simd_broadcast_first(uint(lo));
    const uint lo_h = simd_broadcast_first(uint(lo >> 32));
    const uint hi_l = simd_broadcast_first(uint(hi));
    const uint hi_h = simd_broadcast_first(uint(hi >> 32));
    lo = (ulong(lo_h) << 32) | ulong(lo_l);
    hi = (ulong(hi_h) << 32) | ulong(hi_l);

    ulong v = 0ul;
    if (lo + lane < hi) v += gathered[lo + lane];
    if (lo + 32ul + lane < hi) v += gathered[lo + 32ul + lane];
    const MAWide incl = ma_simd_inclusive(MAWide{v, 0u}, lane);
    if (lane == 31u && incl.lo != 0ul) {
        ma_code_sum_add(&out_u32[ulong(seg) * 2ul], &out_u32[ulong(seg) * 2ul + 1ul],
                        uint(incl.lo), uint(incl.lo >> 32));
    }
}

// 1-dispatch grid-stride whole-table (num_groups == 1) wrap SUM(i64/u64).
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_wrap_sum_whole(constant MAGroupPayloadParams& p [[buffer(0)]],
                                    device const MAChunk* chunks [[buffer(1)]],
                                    device const ulong* seg_positions [[buffer(2)]],
                                    device atomic_uint* out_u32 [[buffer(3)]],
                                    uint gid [[thread_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup ulong tg_parts[MA_GPU_SIMD_GROUPS];
    const ulong stride = ulong(p.reserved) * MA_GPU_THREADS;
    ulong acc = 0ul;
    for (ulong i = ulong(gid); i < p.count; i += stride) {
        const ulong r = p.use_positions ? seg_positions[i] : i;
        device const MAChunk& ch = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, r)];
        const ulong loc = r - ch.first;
        if (!ch.validity || ma_bit(ch.validity, loc)) acc += ((device const ulong*)ch.values)[loc];
    }
    const MAWide incl = ma_simd_inclusive(MAWide{acc, 0u}, lane);
    if (lane == 31u) tg_parts[group] = incl.lo;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        ulong total = 0ul;
        for (uint g = 0u; g < MA_GPU_SIMD_GROUPS; ++g) total += tg_parts[g];
        if (total != 0ul) ma_code_sum_add(&out_u32[0], &out_u32[1], uint(total), uint(total >> 32));
    }
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_wrap_sum(constant MAGroupCsrParams& p [[buffer(0)]],
                              device const ulong* seg_offsets [[buffer(1)]],
                              device const ulong* prefix_sum [[buffer(2)]],
                              device ulong* out_sums [[buffer(3)]],
                              uint g [[thread_position_in_grid]]) {
    if (g < p.num_groups)
        out_sums[g] = prefix_sum[seg_offsets[g + 1u]] - prefix_sum[seg_offsets[g]];
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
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

// Upgraded with `simd_max` (all 32 SIMD lanes stay alive!).
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_f32_seg_offsets(constant MAGroupCsrParams& p [[buffer(0)]],
                                     device const ulong* seg_offsets [[buffer(1)]],
                                     device const ulong* prefix_valid [[buffer(2)]],
                                     device ulong* valid_seg_offsets [[buffer(3)]],
                                     device ulong* block_counts [[buffer(4)]],
                                     device atomic_uint* max_blocks [[buffer(5)]],
                                     uint g [[thread_position_in_grid]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    uint local_n = 0u;
    if (g <= p.num_groups) {
        const ulong off = prefix_valid[seg_offsets[g]];
        valid_seg_offsets[g] = off;
        if (g < p.num_groups) {
            const ulong next_off = prefix_valid[seg_offsets[g + 1u]];
            const ulong n = next_off > off ? (next_off - off + 63ul) / 64ul : 0ul;
            block_counts[g] = n;
            local_n = uint(n);
        }
    }
    const uint m = simd_max(local_n);
    if (lane == 0u && m) atomic_fetch_max_explicit(max_blocks, m, memory_order_relaxed);
}

// 32-lane SIMD cooperative 64-float block fold (1 SIMD group per block):
// coalesced 128 B loads + 32x fewer binary searches + STRICTLY BIT-EXACT
// left-to-right `-0.0f` sequential fold via 2,048 B threadgroup buffer!
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_f32_partial(constant MAGroupCsrParams& p [[buffer(0)]],
                                 device const ulong* valid_seg_offsets [[buffer(1)]],
                                 device const ulong* block_starts [[buffer(2)]],
                                 device const float* values [[buffer(3)]],
                                 device float* partials [[buffer(4)]],
                                 device uint* owners [[buffer(5)]],
                                 uint tgid [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float buf[MA_GPU_SIMD_GROUPS][64];
    const ulong blk = ulong(tgid) * MA_GPU_SIMD_GROUPS + ulong(group);
    if (blk >= p.total_blocks) return; // uniform across SIMD group
    uint seg = 0u;
    ulong lo = 0ul, hi = 0ul;
    if (lane == 0u) {
        seg = ma_f32_owner_segment(block_starts, p.num_groups, blk);
        owners[blk] = seg;
        const ulong seg_begin = valid_seg_offsets[seg];
        const ulong seg_end = valid_seg_offsets[seg + 1u];
        lo = seg_begin + (blk - block_starts[seg]) * 64ul;
        hi = min(seg_end, lo + 64ul);
    }
    const uint lo_l = simd_broadcast_first(uint(lo));
    const uint lo_h = simd_broadcast_first(uint(lo >> 32));
    const uint hi_l = simd_broadcast_first(uint(hi));
    const uint hi_h = simd_broadcast_first(uint(hi >> 32));
    lo = (ulong(lo_h) << 32) | ulong(lo_l);
    hi = (ulong(hi_h) << 32) | ulong(hi_l);
    const uint len = uint(hi - lo);

    if (lane < len) buf[group][lane] = values[lo + lane];
    if (32u + lane < len) buf[group][32u + lane] = values[lo + 32ul + lane];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
        float acc = as_type<float>(0x80000000u);
        for (uint i = 0u; i < len; ++i) acc = ma_fadd32_ieee(acc, buf[group][i]);
        partials[blk] = acc;
    }
}

// Indirect 32-lane SIMD coop 64-float block fold for non-null f32 columns
// when `!skip_nan` (skips valid_flags + scan + compact_f32 completely!).
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_f32_partial_direct(constant MAGroupPayloadParams& p [[buffer(0)]],
                                        device const MAChunk* chunks [[buffer(1)]],
                                        device const ulong* seg_offsets [[buffer(2)]],
                                        device const ulong* seg_positions [[buffer(3)]],
                                        device const ulong* block_starts [[buffer(4)]],
                                        device float* partials [[buffer(5)]],
                                        device uint* owners [[buffer(6)]],
                                        uint tgid [[threadgroup_position_in_grid]],
                                        ushort lane [[thread_index_in_simdgroup]],
                                        ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float buf[MA_GPU_SIMD_GROUPS][64];
    const ulong blk = ulong(tgid) * MA_GPU_SIMD_GROUPS + ulong(group);
    if (blk >= p.count) return;
    uint seg = 0u;
    ulong lo = 0ul, hi = 0ul;
    if (lane == 0u) {
        seg = ma_f32_owner_segment(block_starts, p.num_groups, blk);
        owners[blk] = seg;
        const ulong seg_begin = seg_offsets[seg];
        const ulong seg_end = seg_offsets[seg + 1u];
        lo = seg_begin + (blk - block_starts[seg]) * 64ul;
        hi = min(seg_end, lo + 64ul);
    }
    const uint lo_l = simd_broadcast_first(uint(lo));
    const uint lo_h = simd_broadcast_first(uint(lo >> 32));
    const uint hi_l = simd_broadcast_first(uint(hi));
    const uint hi_h = simd_broadcast_first(uint(hi >> 32));
    lo = (ulong(lo_h) << 32) | ulong(lo_l);
    hi = (ulong(hi_h) << 32) | ulong(hi_l);
    const uint len = uint(hi - lo);

    if (lane < len) {
        const ulong r = p.use_positions ? seg_positions[lo + lane] : (lo + lane);
        device const MAChunk& ch = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, r)];
        buf[group][lane] = ((device const float*)ch.values)[r - ch.first];
    }
    if (32u + lane < len) {
        const ulong r = p.use_positions ? seg_positions[lo + 32ul + lane] : (lo + 32ul + lane);
        device const MAChunk& ch = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, r)];
        buf[group][32u + lane] = ((device const float*)ch.values)[r - ch.first];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
        float acc = as_type<float>(0x80000000u);
        for (uint i = 0u; i < len; ++i) acc = ma_fadd32_ieee(acc, buf[group][i]);
        partials[blk] = acc;
    }
}

// Closed-form `cur_n = ceil(n / 2^level)` (no runtime loop!).
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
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
    const ulong init_n = block_starts[seg + 1u] - base;
    const ulong cur_n = (init_n <= 1ul) ? init_n
                      : (p.level >= 64u ? 1ul : (((init_n - 1ul) >> p.level) + 1ul));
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

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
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

// ---- S2: Direct Multi-Agg GPU Hash Aggregation (Apple7+ atomic_uint only) ---

static inline bool ma_hash_read_typed(device const MAChunk* chunks, uint count, uint width, uint kind,
                                      uint row, thread ulong& out_val) {
    device const MAChunk& chunk = chunks[count == 1u ? 0u : ma_find(chunks, count, row)];
    const ulong local = ulong(row) - chunk.first;
    if (chunk.validity && !ma_bit(chunk.validity, local)) return false;
    if (kind == MA_HASH_TYPE_BOOL) {
        out_val = ma_bit(chunk.values, local) ? 1ul : 0ul;
        return true;
    }
    if (kind == MA_HASH_TYPE_SIGNED) {
        if (width == 8u) out_val = ((device const ulong*)chunk.values)[local];
        else if (width == 4u) out_val = as_type<ulong>(long(((device const int*)chunk.values)[local]));
        else if (width == 2u) out_val = as_type<ulong>(long(((device const short*)chunk.values)[local]));
        else out_val = as_type<ulong>(long(((device const char*)chunk.values)[local]));
    } else {
        if (width == 8u) out_val = ((device const ulong*)chunk.values)[local];
        else if (width == 4u) out_val = ulong(((device const uint*)chunk.values)[local]);
        else if (width == 2u) out_val = ulong(((device const ushort*)chunk.values)[local]);
        else out_val = ulong(chunk.values[local]);
    }
    return true;
}

static inline ulong ma_hash_load_rank_u64(device const MAChunk* chunks, MAHashMultiColDesc cd,
                                          bool want_max, uint row) {
    device const MAChunk* base = chunks + cd.chunk_offset;
    device const MAChunk& chunk = base[cd.chunk_count == 1u ? 0u : ma_find(base, cd.chunk_count, row)];
    const ulong raw = ((device const ulong*)chunk.values)[ulong(row) - chunk.first];
    ulong ord = raw;
    if (cd.kind == MA_HASH_TYPE_SIGNED) {
        ord = raw ^ 0x8000000000000000ul;
    } else if (cd.kind == MA_HASH_TYPE_F64) {
        ord = (raw & 0x8000000000000000ul) ? ~raw : (raw ^ 0x8000000000000000ul);
    }
    return want_max ? ord : ~ord;
}

static inline void ma_hash_atomic_max_row_u64(device atomic_uint* winner_cell,
                                              device const MAChunk* all_chunks,
                                              MAHashMultiColDesc cd, bool want_max,
                                              uint row, ulong rank) {
    uint cur = atomic_load_explicit(winner_cell, memory_order_relaxed);
    for (;;) {
        if (cur != 0u) {
            const ulong cur_rank = ma_hash_load_rank_u64(all_chunks, cd, want_max, cur - 1u);
            if (rank <= cur_rank) return;
        }
        if (atomic_compare_exchange_weak_explicit(winner_cell, &cur, row + 1u,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            return;
        }
    }
}

static inline void ma_hash_set_mask_bit(device atomic_uint* mask_cell, uint bit) {
    if ((atomic_load_explicit(mask_cell, memory_order_relaxed) & bit) == 0u) {
        atomic_fetch_or_explicit(mask_cell, bit, memory_order_relaxed);
    }
}

static inline void ma_hash_multi_update_slot(constant MAHashMultiParams& p,
                                             device const MAChunk* all_chunks,
                                             device atomic_uint* slot,
                                             uint row) {
    ma_guard_max(slot + 3u, ~row);
    if (p.need_count) atomic_fetch_add_explicit(slot + 4u, 1u, memory_order_relaxed);

    uint last_col = 0xffffffffu;
    ulong val = 0ul;
    bool valid = false;
    for (uint a = 0u; a < p.num_aggs; ++a) {
        const MAHashMultiAggDesc ad = p.aggs[a];
        if (ad.op == MA_HASH_OP_COUNT_ALL) continue;
        const MAHashMultiColDesc cd = p.cols[ad.col_idx];
        if (ad.col_idx != last_col) {
            last_col = ad.col_idx;
            valid = ma_hash_read_typed(all_chunks + cd.chunk_offset, cd.chunk_count, cd.width, cd.kind, row, val);
        }
        if (!valid) continue;
        const bool skip_nan = (ad.flags & 1u) != 0u;
        const uint wo = ad.word_offset;
        if (ad.op == MA_HASH_OP_COUNT_VALID) {
            if (skip_nan) {
                if (cd.kind == MA_HASH_TYPE_F32 && ((uint(val) & 0x7fffffffu) > 0x7f800000u)) continue;
                if (cd.kind == MA_HASH_TYPE_F64 && ((val & 0x7ffffffffffffffful) > 0x7ff0000000000000ul)) continue;
            }
            atomic_fetch_add_explicit(slot + wo, 1u, memory_order_relaxed);
        } else if (ad.op == MA_HASH_OP_SUM_SIGNED) {
            const uint high = uint(val >> 32);
            ma_group_add(slot + wo, slot + wo + 1u, slot + wo + 2u, uint(val), high, 0u - (high >> 31));
        } else if (ad.op == MA_HASH_OP_SUM_UNSIGNED) {
            ma_group_add(slot + wo, slot + wo + 1u, slot + wo + 2u, uint(val), uint(val >> 32), 0u);
        } else {
            const bool want_max = (ad.op == MA_HASH_OP_MAX);
            if (cd.kind == MA_HASH_TYPE_SIGNED) {
                const long sv = as_type<long>(val);
                if (cd.width <= 4u || sv == long(int(sv))) {
                    const uint ord32 = uint(int(sv)) ^ 0x80000000u;
                    const uint enc32 = want_max ? ord32 : ~ord32;
                    if (enc32 == 0u) ma_hash_set_mask_bit(slot + 5u, 1u << a);
                    else ma_guard_max(slot + wo, enc32);
                } else {
                    const ulong ord64 = val ^ 0x8000000000000000ul;
                    ma_hash_atomic_max_row_u64(slot + wo + 1u, all_chunks, cd, want_max, row,
                                               want_max ? ord64 : ~ord64);
                }
            } else if (cd.kind == MA_HASH_TYPE_UNSIGNED) {
                if (cd.width <= 4u || val <= 0xfffffffful) {
                    const uint ord32 = uint(val);
                    const uint enc32 = want_max ? ord32 : ~ord32;
                    if (enc32 == 0u) ma_hash_set_mask_bit(slot + 5u, 1u << a);
                    else ma_guard_max(slot + wo, enc32);
                } else {
                    ma_hash_atomic_max_row_u64(slot + wo + 1u, all_chunks, cd, want_max, row,
                                               want_max ? val : ~val);
                }
            } else if (cd.kind == MA_HASH_TYPE_F32) {
                const uint b = uint(val);
                if ((b & 0x7fffffffu) > 0x7f800000u) {
                    if (!skip_nan) ma_hash_set_mask_bit(slot + 5u, 1u << (8u + a));
                } else {
                    const uint ord32 = (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
                    const uint enc32 = want_max ? ord32 : ~ord32;
                    if (enc32 == 0u) ma_hash_set_mask_bit(slot + 5u, 1u << a);
                    else ma_guard_max(slot + wo, enc32);
                }
            } else if (cd.kind == MA_HASH_TYPE_F64) {
                if ((val & 0x7ffffffffffffffful) > 0x7ff0000000000000ul) {
                    if (!skip_nan) ma_hash_set_mask_bit(slot + 5u, 1u << (8u + a));
                } else {
                    const ulong ord64 = (val & 0x8000000000000000ul) ? ~val : (val ^ 0x8000000000000000ul);
                    const ulong rank = want_max ? ord64 : ~ord64;
                    const uint rhi = uint(rank >> 32);
                    if (rhi >= atomic_load_explicit(slot + wo, memory_order_relaxed)) {
                        ma_hash_atomic_max_row_u64(slot + wo + 1u, all_chunks, cd, want_max, row, rank);
                        ma_guard_max(slot + wo, rhi);
                    }
                }
            }
        }
    }
}

// Threadgroup-privatized 1,024-register HLL sketch (4,096 B static TG mem).
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_hll_sketch(constant MAHashMultiParams& p [[buffer(0)]],
                                device const MAChunk* keys [[buffer(1)]],
                                device atomic_uint* hll [[buffer(2)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint tgid [[threadgroup_position_in_grid]],
                                uint grid [[threadgroups_per_grid]]) {
    threadgroup atomic_uint local_hll[MA_GROUP_HLL_REGS];
    for (uint i = tid; i < MA_GROUP_HLL_REGS; i += MA_GPU_THREADS) {
        atomic_store_explicit(&local_hll[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint key_kind = p.key_signed ? MA_HASH_TYPE_SIGNED : MA_HASH_TYPE_UNSIGNED;
    const ulong stride = ulong(grid) * MA_GPU_THREADS;
    for (ulong row = ulong(tgid) * MA_GPU_THREADS + tid; row < ulong(p.rows); row += stride) {
        ulong key;
        if (ma_hash_read_typed(keys, p.key_chunks, p.key_width, key_kind, uint(row), key)) {
            const ulong h = ma_mix64(key);
            const uint reg = uint(h & (MA_GROUP_HLL_REGS - 1u));
            const ulong rem = h >> 10;
            const uint rho = (rem == 0ul) ? 55u : (uint(clz(rem)) - 9u);
            if (rho > atomic_load_explicit(&local_hll[reg], memory_order_relaxed)) {
                atomic_fetch_max_explicit(&local_hll[reg], rho, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < MA_GROUP_HLL_REGS; i += MA_GPU_THREADS) {
        const uint rho = atomic_load_explicit(&local_hll[i], memory_order_relaxed);
        if (rho > atomic_load_explicit(&hll[i], memory_order_relaxed)) {
            atomic_fetch_max_explicit(&hll[i], rho, memory_order_relaxed);
        }
    }
}

// Single-pass wait-free multi-agg open-addressed hash table (0 B static TG mem).
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_hash_multi(constant MAHashMultiParams& p [[buffer(0)]],
                                device const MAChunk* keys [[buffer(1)]],
                                device const MAChunk* all_chunks [[buffer(2)]],
                                device atomic_uint* table [[buffer(3)]],
                                device atomic_uint* retry [[buffer(4)]],
                                uint row [[thread_position_in_grid]]) {
    if (row >= p.rows || atomic_load_explicit(retry, memory_order_relaxed)) return;
    const uint key_kind = p.key_signed ? MA_HASH_TYPE_SIGNED : MA_HASH_TYPE_UNSIGNED;
    ulong key;
    if (!ma_hash_read_typed(keys, p.key_chunks, p.key_width, key_kind, row, key)) {
        if (p.keep_null_keys) {
            ma_hash_multi_update_slot(p, all_chunks, table + ulong(p.slots) * ulong(p.slot_words), row);
        }
        return;
    }
    const uint mask = p.slots - 1u;
    uint slot_idx = uint(ma_mix64(key)) & mask;
    const uint t0 = uint(key & 0x3ffffful) | 0x80000000u;
    const uint t1 = uint((key >> 22) & 0x3ffffful) | 0x80000000u;
    const uint t2 = uint((key >> 44) & 0xffffful) | 0x80000000u;
    for (uint examined = 0u; examined < p.probe_limit; ++examined) {
        device atomic_uint* slot = table + ulong(slot_idx) * ulong(p.slot_words);
        if (ma_claim_owner(slot + 0u, t0) == t0 &&
            ma_claim_owner(slot + 1u, t1) == t1 &&
            ma_claim_owner(slot + 2u, t2) == t2) {
            ma_hash_multi_update_slot(p, all_chunks, slot, row);
            return;
        }
        slot_idx = (slot_idx + 1u) & mask;
    }
    atomic_store_explicit(retry, 1u, memory_order_relaxed);
}
