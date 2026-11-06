#include "ma_msl.h"
#include "relational_group.h"

inline bool ma_group_read(device const MAChunk* chunks, uint count, uint row, thread ulong& value) {
    device const MAChunk& chunk = chunks[count == 1 ? 0 : ma_find(chunks, count, row)];
    const ulong local = ulong(row) - chunk.first;
    if (chunk.validity && !ma_bit(chunk.validity, local)) return false;
    value = ((device const ulong*)chunk.values)[local];
    return true;
}

// Atomic modular addition by limb. A carry can arise when adding the lower
// carry to the input limb, or when adding that combined limb to the cell.
template<typename Ptr>
inline void ma_group_add(Ptr low, Ptr mid, Ptr high, uint a, uint b, uint c) {
    const uint carry = a && atomic_fetch_add_explicit(low, a, memory_order_relaxed) > ~a;
    const uint middle = b + carry;
    c += uint(middle < b);
    if (middle && atomic_fetch_add_explicit(mid, middle, memory_order_relaxed) > ~middle) ++c;
    if (c) atomic_fetch_add_explicit(high, c, memory_order_relaxed);
}

kernel void ma_group_i64_dense(constant MAGroupSumParams& p [[buffer(0)]],
                               device const MAChunk* keys [[buffer(1)]],
                               device const MAChunk* values [[buffer(2)]],
                               device MAGroupSlot* out [[buffer(3)]], device atomic_uint* retry [[buffer(4)]],
                               uint tid [[thread_index_in_threadgroup]], uint tile [[threadgroup_position_in_grid]]) {
    threadgroup MAGroupSlot local[MA_GPU_THREADS];
    threadgroup MAGroupSlot& my = local[tid];
    atomic_store_explicit(&my.first_inv, 0u, memory_order_relaxed);
    atomic_store_explicit(&my.lo, 0u, memory_order_relaxed);
    atomic_store_explicit(&my.mid, 0u, memory_order_relaxed);
    atomic_store_explicit(&my.hi, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong begin = ulong(tile) * MA_GROUP_TILE;
    const ulong end = min(begin + MA_GROUP_TILE, ulong(p.rows));
    bool outside = false;
    for (ulong row = begin + tid; row < end; row += MA_GPU_THREADS) {
        ulong key, value;
        if (!ma_group_read(keys, p.key_chunks, uint(row), key)) continue;
        if (key >= MA_GPU_THREADS) {
            outside = true;
            continue;
        }
        threadgroup MAGroupSlot& cell = local[uint(key)];
        atomic_fetch_max_explicit(&cell.first_inv, ~uint(row), memory_order_relaxed);
        if (ma_group_read(values, p.value_chunks, uint(row), value)) {
            const uint high = uint(value >> 32);
            ma_group_add(&cell.lo, &cell.mid, &cell.hi, uint(value), high, 0u - (high >> 31));
        }
    }
    if (outside) atomic_store_explicit(retry, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint first = atomic_load_explicit(&my.first_inv, memory_order_relaxed);
    if (first) {
        device MAGroupSlot& dst = out[tid];
        atomic_fetch_max_explicit(&dst.first_inv, first, memory_order_relaxed);
        ma_group_add(&dst.lo, &dst.mid, &dst.hi, atomic_load_explicit(&my.lo, memory_order_relaxed),
                     atomic_load_explicit(&my.mid, memory_order_relaxed),
                     atomic_load_explicit(&my.hi, memory_order_relaxed));
    }
}

kernel void ma_group_i64_hash(constant MAGroupSumParams& p [[buffer(0)]],
                              device const MAChunk* keys [[buffer(1)]],
                              device const MAChunk* values [[buffer(2)]],
                              device MAGroupSlot* out [[buffer(3)]], device atomic_uint* retry [[buffer(4)]],
                              uint row [[thread_position_in_grid]]) {
    if (row >= p.rows || atomic_load_explicit(retry, memory_order_relaxed)) return;
    ulong key;
    if (!ma_group_read(keys, p.key_chunks, row, key)) return;
    ulong hash = (key ^ (key >> 33)) * 0xff51afd7ed558ccdUL;
    hash = (hash ^ (hash >> 33)) * 0xc4ceb9fe1a85ec53UL;
    uint slot = uint(hash ^ (hash >> 33)) & (p.slots - 1);
    for (uint examined = 0; examined < p.probe_limit; ++examined) {
        device MAGroupSlot& cell = out[slot];
        uint owner = atomic_load_explicit(&cell.owner, memory_order_relaxed);
        // Only contend for genuinely empty slots. The row id points into a
        // fully initialized, immutable input; it does not publish side data.
        while (!owner && !atomic_compare_exchange_weak_explicit(&cell.owner, &owner, row + 1,
                                                               memory_order_relaxed, memory_order_relaxed)) {}
        ulong present = key;
        if (owner) ma_group_read(keys, p.key_chunks, owner - 1, present);
        if (key == present) {
            atomic_fetch_max_explicit(&cell.first_inv, ~row, memory_order_relaxed);
            ulong value;
            if (ma_group_read(values, p.value_chunks, row, value)) {
                const uint high = uint(value >> 32);
                ma_group_add(&cell.lo, &cell.mid, &cell.hi, uint(value), high, 0u - (high >> 31));
            }
            return;
        }
        slot = (slot + 1) & (p.slots - 1);
    }
    atomic_store_explicit(retry, 1u, memory_order_relaxed);
}

// A writer cannot publish an earlier first row after a later one. Avoid an
// atomic RMW for rows which already see an earlier representative.
inline void ma_code_pair_add(device MACodePairSlot& slot, uint row, int value) {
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
inline void ma_code_pair_contiguous(constant MACodePairParams& p, device const MAChunk* key0,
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

inline bool ma_code_pair_read(device const MAChunk* chunks, uint count, uint width, uint row, thread int& result) {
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
inline void ma_code_sum_add(Ptr low, Ptr high, uint a, uint b) {
    if (a && atomic_fetch_add_explicit(low, a, memory_order_relaxed) > ~a) ++b;
    if (b) atomic_fetch_add_explicit(high, b, memory_order_relaxed);
}

template<typename Code, bool contiguous>
inline void ma_code_sum_tile(constant MACodeSumParams& p, device const MAChunk* keys, device const MAChunk* values,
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
