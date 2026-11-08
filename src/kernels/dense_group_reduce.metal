#include "ma_msl.h"
#include "dense_group_reduce.h"

// Mirrors ma_group_reduce_slot. The integer accumulators are two 32-bit
// limbs. The float slot is completed on the host in stable source order.
struct MADenseSlot {
    atomic_uint first, count, a_lo, a_hi, b_lo, b_hi;
    ulong float_bits;
};

#define MA_DENSE_ADD(SPACE)                                                                             \
inline void ma_dense_add(SPACE atomic_uint* lo, SPACE atomic_uint* hi, uint low, uint high) {           \
    const uint old = atomic_fetch_add_explicit(lo, low, memory_order_relaxed);                          \
    const uint carry = high + uint(old + low < old);                                                    \
    if (carry) atomic_fetch_add_explicit(hi, carry, memory_order_relaxed);                              \
}                                                                                                       \
inline void ma_dense_first(SPACE atomic_uint* cell, uint encoded) {                                     \
    if (encoded > atomic_load_explicit(cell, memory_order_relaxed))                                     \
        atomic_fetch_max_explicit(cell, encoded, memory_order_relaxed);                                 \
}
MA_DENSE_ADD(threadgroup)
MA_DENSE_ADD(device)

// Each tile produces exactly the digit-major histogram expected by the
// existing stable radix scatter. Small domains accumulate all integer
// measures locally, merging just one record per observed group and tile.
template<bool small>
inline void ma_dense_hist(constant MADenseReduceParams& p, device const uint* keys,
                          device const int* a, device const int* b, device const ulong* v,
                          device MADenseSlot* slots, device ulong* counts, device atomic_uint* flags,
                          device atomic_uint* slice_counts,
                          threadgroup MADenseSlot* local, uint tile, uint tid) {
    threadgroup MADenseSlot& init = local[tid];
    atomic_store_explicit(&init.count, 0, memory_order_relaxed);
    if (small) {
        atomic_store_explicit(&init.first, 0, memory_order_relaxed);
        atomic_store_explicit(&init.a_lo, 0, memory_order_relaxed);
        atomic_store_explicit(&init.a_hi, 0, memory_order_relaxed);
        atomic_store_explicit(&init.b_lo, 0, memory_order_relaxed);
        atomic_store_explicit(&init.b_hi, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint round = 0; round < MA_RADIX_ROUNDS; ++round) {
        const ulong row = ulong(tile) * MA_RADIX_TILE + round * MA_GPU_THREADS + tid;
        if (row >= p.rows) break;
        const uint key = keys[p.keys_offset + row], bucket = (key >> p.shift) & 255u;
        atomic_fetch_add_explicit(&local[bucket].count, 1u, memory_order_relaxed);
        if (key >= p.cardinality) {
            atomic_fetch_or_explicit(flags, 1u, memory_order_relaxed);
            continue;
        }
        if (!small) {
            const ulong magnitude = v[p.v_offset + row] & 0x7ffffffffffffffful;
            if (magnitude > 0x7ff0000000000000ul) atomic_fetch_or_explicit(flags, 2u, memory_order_relaxed);
        }
        const int x = a[p.a_offset + row], y = b[p.b_offset + row];
        if (small) {
            ma_dense_first(&local[key].first, ~uint(row));
            ma_dense_add(&local[key].a_lo, &local[key].a_hi, uint(x), uint(x >> 31));
            ma_dense_add(&local[key].b_lo, &local[key].b_hi, uint(y), uint(y >> 31));
        } else {
            device MADenseSlot& slot = slots[key];
            atomic_fetch_add_explicit(&slot.count, 1u, memory_order_relaxed);
            ma_dense_first(&slot.first, ~uint(row));
            ma_dense_add(&slot.a_lo, &slot.a_hi, uint(x), uint(x >> 31));
            ma_dense_add(&slot.b_lo, &slot.b_hi, uint(y), uint(y >> 31));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = atomic_load_explicit(&init.count, memory_order_relaxed);
    if (!small) counts[ulong(tid) * p.tiles + tile] = n;
    if (small && tid < p.cardinality && n) {
        device MADenseSlot& slot = slots[tid];
        atomic_fetch_add_explicit(&slice_counts[(tile / p.tiles_per_slice) * p.cardinality + tid], n,
                                  memory_order_relaxed);
        atomic_fetch_add_explicit(&slot.count, n, memory_order_relaxed);
        ma_dense_first(&slot.first, atomic_load_explicit(&init.first, memory_order_relaxed));
        ma_dense_add(&slot.a_lo, &slot.a_hi, atomic_load_explicit(&init.a_lo, memory_order_relaxed),
                     atomic_load_explicit(&init.a_hi, memory_order_relaxed));
        ma_dense_add(&slot.b_lo, &slot.b_hi, atomic_load_explicit(&init.b_lo, memory_order_relaxed),
                     atomic_load_explicit(&init.b_hi, memory_order_relaxed));
    }
}

#define MA_DENSE_HIST(NAME, SMALL)                                                                      \
kernel void NAME(constant MADenseReduceParams& p [[buffer(0)]], device const uint* k [[buffer(1)]],     \
                 device const int* a [[buffer(2)]], device const int* b [[buffer(3)]],                  \
                 device const ulong* v [[buffer(4)]], device MADenseSlot* slots [[buffer(5)]],          \
                 device ulong* counts [[buffer(6)]], device atomic_uint* flags [[buffer(7)]],           \
                 device atomic_uint* slice_counts [[buffer(8)]],                                        \
                 uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup MADenseSlot local[MA_RADIX_BUCKETS];                                                    \
    ma_dense_hist<SMALL>(p, k, a, b, v, slots, counts, flags, slice_counts, local, tile, tid);          \
}
MA_DENSE_HIST(ma_dense_reduce_large, false)

// No float resource is bound for small domains: the mandatory host reduction
// validates those input bits while preserving its exact 64-position tree.
kernel void ma_dense_reduce_small(constant MADenseReduceParams& p [[buffer(0)]],
                                   device const uint* k [[buffer(1)]], device const int* a [[buffer(2)]],
                                   device const int* b [[buffer(3)]], device MADenseSlot* slots [[buffer(4)]],
                                   device atomic_uint* flags [[buffer(5)]],
                                   device atomic_uint* slice_counts [[buffer(6)]],
                                   uint tile [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup MADenseSlot local[MA_RADIX_BUCKETS];
    ma_dense_hist<true>(p, k, a, b, nullptr, slots, nullptr, flags, slice_counts, local, tile, tid);
}

kernel void ma_dense_reduce_finish(constant MADenseReduceParams& p [[buffer(0)]],
                                   device MADenseSlot* slots [[buffer(1)]],
                                   uint code [[thread_position_in_grid]]) {
    if (code < p.cardinality && atomic_load_explicit(&slots[code].count, memory_order_relaxed)) {
        const uint encoded = atomic_load_explicit(&slots[code].first, memory_order_relaxed);
        atomic_store_explicit(&slots[code].first, ~encoded, memory_order_relaxed);
    }
}
