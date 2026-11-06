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

// The owner input row is immutable. Row and valid counts fit UInt32 because
// the GPU admits fewer than 2^32 rows. Null measures still observe their group.
template<typename CellPtr, typename CountsPtr>
inline void ma_group_observe(CellPtr cell, CountsPtr counts, device const MAChunk* values, uint chunks, uint row) {
    atomic_fetch_max_explicit(&cell->first_inv, ~row, memory_order_relaxed);
    if (counts) atomic_fetch_add_explicit(&counts->rows, 1u, memory_order_relaxed);
    ulong value;
    if (ma_group_read(values, chunks, row, value)) {
        if (counts) atomic_fetch_add_explicit(&counts->valid, 1u, memory_order_relaxed);
        const uint high = uint(value >> 32);
        ma_group_add(&cell->lo, &cell->mid, &cell->hi, uint(value), high, 0u - (high >> 31));
    }
}

inline device MAGroupCounts* ma_group_counts(device MAGroupSlot* out, uint slots) {
    return reinterpret_cast<device MAGroupCounts*>(out + slots + 1);
}

inline void ma_group_dense(constant MAGroupSumParams& p, device const MAChunk* keys, device const MAChunk* values,
                           device MAGroupSlot* out, device atomic_uint* retry, uint tid, uint tile,
                           threadgroup MAGroupSlot* local, threadgroup MAGroupCounts* counts) {
    const uint cells = MA_GPU_THREADS + (counts != nullptr);
    for (uint slot = tid; slot < cells; slot += MA_GPU_THREADS) {
        atomic_store_explicit(&local[slot].first_inv, 0u, memory_order_relaxed);
        atomic_store_explicit(&local[slot].lo, 0u, memory_order_relaxed);
        atomic_store_explicit(&local[slot].mid, 0u, memory_order_relaxed);
        atomic_store_explicit(&local[slot].hi, 0u, memory_order_relaxed);
        if (counts) {
            atomic_store_explicit(&counts[slot].rows, 0u, memory_order_relaxed);
            atomic_store_explicit(&counts[slot].valid, 0u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong begin = ulong(tile) * MA_GROUP_TILE;
    const ulong end = min(begin + MA_GROUP_TILE, ulong(p.rows));
    bool outside = false;
    for (ulong row = begin + tid; row < end; row += MA_GPU_THREADS) {
        ulong key;
        if (!ma_group_read(keys, p.key_chunks, uint(row), key)) {
            if (!counts) continue;
            key = MA_GPU_THREADS;
        } else if (key >= MA_GPU_THREADS) {
            outside = true;
            continue;
        }
        ma_group_observe(&local[key], counts ? &counts[key] : nullptr, values, p.value_chunks, uint(row));
    }
    if (outside) atomic_store_explicit(retry, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint slot = tid; slot < cells; slot += MA_GPU_THREADS) {
        threadgroup MAGroupSlot& my = local[slot];
        const uint first = atomic_load_explicit(&my.first_inv, memory_order_relaxed);
        if (!first) continue;
        device MAGroupSlot& dst = out[slot];
        atomic_fetch_max_explicit(&dst.first_inv, first, memory_order_relaxed);
        ma_group_add(&dst.lo, &dst.mid, &dst.hi, atomic_load_explicit(&my.lo, memory_order_relaxed),
                     atomic_load_explicit(&my.mid, memory_order_relaxed),
                     atomic_load_explicit(&my.hi, memory_order_relaxed));
        if (counts) {
            device MAGroupCounts& dst_counts = ma_group_counts(out, p.slots)[slot];
            atomic_fetch_add_explicit(&dst_counts.rows, atomic_load_explicit(&counts[slot].rows, memory_order_relaxed),
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&dst_counts.valid, atomic_load_explicit(&counts[slot].valid, memory_order_relaxed),
                                      memory_order_relaxed);
        }
    }
}

kernel void ma_group_i64_dense(constant MAGroupSumParams& p [[buffer(0)]],
                               device const MAChunk* keys [[buffer(1)]], device const MAChunk* values [[buffer(2)]],
                               device MAGroupSlot* out [[buffer(3)]], device atomic_uint* retry [[buffer(4)]],
                               uint tid [[thread_index_in_threadgroup]], uint tile [[threadgroup_position_in_grid]]) {
    threadgroup MAGroupSlot local[MA_GPU_THREADS];
    ma_group_dense(p, keys, values, out, retry, tid, tile, local, nullptr);
}

kernel void ma_group_stats_i64_dense(constant MAGroupSumParams& p [[buffer(0)]],
                                     device const MAChunk* keys [[buffer(1)]], device const MAChunk* values [[buffer(2)]],
                                     device MAGroupSlot* out [[buffer(3)]], device atomic_uint* retry [[buffer(4)]],
                                     uint tid [[thread_index_in_threadgroup]], uint tile [[threadgroup_position_in_grid]]) {
    threadgroup MAGroupSlot local[MA_GPU_THREADS + 1];
    threadgroup MAGroupCounts counts[MA_GPU_THREADS + 1];
    ma_group_dense(p, keys, values, out, retry, tid, tile, local, counts);
}

kernel void ma_group_i64_hash(constant MAGroupSumParams& p [[buffer(0)]],
                              device const MAChunk* keys [[buffer(1)]],
                              device const MAChunk* values [[buffer(2)]],
                              device MAGroupSlot* out [[buffer(3)]], device atomic_uint* retry [[buffer(4)]],
                              uint row [[thread_position_in_grid]]) {
    if (row >= p.rows || atomic_load_explicit(retry, memory_order_relaxed)) return;
    ulong key;
    device MAGroupCounts* counts = p.with_counts ? ma_group_counts(out, p.slots) : nullptr;
    if (!ma_group_read(keys, p.key_chunks, row, key)) {
        if (counts) ma_group_observe(&out[p.slots], &counts[p.slots], values, p.value_chunks, row);
        return;
    }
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
            ma_group_observe(&cell, counts ? &counts[slot] : nullptr, values, p.value_chunks, row);
            return;
        }
        slot = (slot + 1) & (p.slots - 1);
    }
    atomic_store_explicit(retry, 1u, memory_order_relaxed);
}
