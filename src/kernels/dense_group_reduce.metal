#include "ma_msl.h"
#include "dense_group_reduce.h"

// Mirrors GroupReduceSlot. The integer accumulators are two 32-bit
// limbs. The float slot is completed on the host in stable source order.
// `first` holds bitwise-inverted minimum 0-based row (`~row`) on output and is
// inverted back to `row` on the host during float/slot finalization.
struct MADenseSlot {
    atomic_uint first, count, a_lo, a_hi, b_lo, b_hi;
    ulong float_bits;
};

// Threadgroup mirror without the unused 8-byte float field (24 B vs 32 B:
// 6,144 B vs 8,192 B per threadgroup for ma_dense_reduce_small*).
struct MALocalDenseSlot {
    atomic_uint first, count, a_lo, a_hi, b_lo, b_hi;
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

// Large domain with float column `v`: builds digit-major 256-bucket histogram
// for radix scatter while accumulating integer measures directly into `slots`.
// `local_counts` is 1,024 B (down from 8,192 B), and float NaN validation is
// deferred to the host float summation pass to eliminate reading `v` here.
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_dense_reduce_large(constant MADenseReduceParams& p [[buffer(0)]],
                                  device const uint* keys [[buffer(1)]],
                                  device const int* a [[buffer(2)]],
                                  device const int* b [[buffer(3)]],
                                  device MADenseSlot* slots [[buffer(4)]],
                                  device ulong* counts [[buffer(5)]],
                                  device atomic_uint* flags [[buffer(6)]],
                                  uint tile [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint local_counts[MA_RADIX_BUCKETS];
    atomic_store_explicit(&local_counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool bad_key = false;
    for (uint round = 0; round < MA_RADIX_ROUNDS; ++round) {
        const ulong row = ulong(tile) * MA_RADIX_TILE + round * MA_GPU_THREADS + tid;
        if (row >= p.rows) break;
        const uint key = keys[p.keys_offset + row];
        const uint bucket = (key >> p.shift) & 255u;
        atomic_fetch_add_explicit(&local_counts[bucket], 1u, memory_order_relaxed);
        if (key >= p.cardinality) {
            bad_key = true;
            continue;
        }
        const int x = a[p.a_offset + row];
        const int y = b[p.b_offset + row];
        device MADenseSlot& slot = slots[key];
        atomic_fetch_add_explicit(&slot.count, 1u, memory_order_relaxed);
        ma_dense_first(&slot.first, ~uint(row));
        ma_dense_add(&slot.a_lo, &slot.a_hi, uint(x), uint(x >> 31));
        ma_dense_add(&slot.b_lo, &slot.b_hi, uint(y), uint(y >> 31));
    }
    if (bad_key) atomic_fetch_or_explicit(flags, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    counts[ulong(tid) * p.tiles + tile] = atomic_load_explicit(&local_counts[tid], memory_order_relaxed);
}

// Large domain without float column (`col_v < 0`): single dispatch, 0 B TG,
// no histogram, scan, scatter, or host float pass.
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_dense_reduce_large_nov(constant MADenseReduceParams& p [[buffer(0)]],
                                      device const uint* keys [[buffer(1)]],
                                      device const int* a [[buffer(2)]],
                                      device const int* b [[buffer(3)]],
                                      device MADenseSlot* slots [[buffer(4)]],
                                      device atomic_uint* flags [[buffer(5)]],
                                      uint tile [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    bool bad_key = false;
    for (uint round = 0; round < MA_RADIX_ROUNDS; ++round) {
        const ulong row = ulong(tile) * MA_RADIX_TILE + round * MA_GPU_THREADS + tid;
        if (row >= p.rows) break;
        const uint key = keys[p.keys_offset + row];
        if (key >= p.cardinality) {
            bad_key = true;
            continue;
        }
        const int x = a[p.a_offset + row];
        const int y = b[p.b_offset + row];
        device MADenseSlot& slot = slots[key];
        atomic_fetch_add_explicit(&slot.count, 1u, memory_order_relaxed);
        ma_dense_first(&slot.first, ~uint(row));
        ma_dense_add(&slot.a_lo, &slot.a_hi, uint(x), uint(x >> 31));
        ma_dense_add(&slot.b_lo, &slot.b_hi, uint(y), uint(y >> 31));
    }
    if (bad_key) atomic_fetch_or_explicit(flags, 1u, memory_order_relaxed);
}

template<bool has_slice_counts>
inline void ma_dense_small_impl(constant MADenseReduceParams& p,
                                device const uint* keys,
                                device const int* a,
                                device const int* b,
                                device MADenseSlot* slots,
                                device atomic_uint* flags,
                                device atomic_uint* slice_counts,
                                threadgroup MALocalDenseSlot* local,
                                uint tile,
                                uint tid) {
    threadgroup MALocalDenseSlot& init = local[tid];
    atomic_store_explicit(&init.count, 0u, memory_order_relaxed);
    atomic_store_explicit(&init.first, 0u, memory_order_relaxed);
    atomic_store_explicit(&init.a_lo, 0u, memory_order_relaxed);
    atomic_store_explicit(&init.a_hi, 0u, memory_order_relaxed);
    atomic_store_explicit(&init.b_lo, 0u, memory_order_relaxed);
    atomic_store_explicit(&init.b_hi, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool bad_key = false;
    for (uint round = 0; round < MA_RADIX_ROUNDS; ++round) {
        const ulong row = ulong(tile) * MA_RADIX_TILE + round * MA_GPU_THREADS + tid;
        if (row >= p.rows) break;
        const uint key = keys[p.keys_offset + row];
        if (key >= p.cardinality) {
            bad_key = true;
            continue;
        }
        const int x = a[p.a_offset + row];
        const int y = b[p.b_offset + row];
        threadgroup MALocalDenseSlot& cell = local[key];
        atomic_fetch_add_explicit(&cell.count, 1u, memory_order_relaxed);
        ma_dense_first(&cell.first, ~uint(row));
        ma_dense_add(&cell.a_lo, &cell.a_hi, uint(x), uint(x >> 31));
        ma_dense_add(&cell.b_lo, &cell.b_hi, uint(y), uint(y >> 31));
    }
    if (bad_key) atomic_fetch_or_explicit(flags, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n = atomic_load_explicit(&init.count, memory_order_relaxed);
    if (tid < p.cardinality && n) {
        device MADenseSlot& slot = slots[tid];
        if (has_slice_counts) {
            atomic_fetch_add_explicit(&slice_counts[(tile / p.tiles_per_slice) * p.cardinality + tid], n,
                                      memory_order_relaxed);
        }
        atomic_fetch_add_explicit(&slot.count, n, memory_order_relaxed);
        ma_dense_first(&slot.first, atomic_load_explicit(&init.first, memory_order_relaxed));
        ma_dense_add(&slot.a_lo, &slot.a_hi, atomic_load_explicit(&init.a_lo, memory_order_relaxed),
                     atomic_load_explicit(&init.a_hi, memory_order_relaxed));
        ma_dense_add(&slot.b_lo, &slot.b_hi, atomic_load_explicit(&init.b_lo, memory_order_relaxed),
                     atomic_load_explicit(&init.b_hi, memory_order_relaxed));
    }
}

// No float resource is bound for small domains: the mandatory host reduction
// validates those input bits while preserving its exact 64-position tree.
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_dense_reduce_small(constant MADenseReduceParams& p [[buffer(0)]],
                                  device const uint* k [[buffer(1)]],
                                  device const int* a [[buffer(2)]],
                                  device const int* b [[buffer(3)]],
                                  device MADenseSlot* slots [[buffer(4)]],
                                  device atomic_uint* flags [[buffer(5)]],
                                  device atomic_uint* slice_counts [[buffer(6)]],
                                  uint tile [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup MALocalDenseSlot local[MA_RADIX_BUCKETS];
    ma_dense_small_impl<true>(p, k, a, b, slots, flags, slice_counts, local, tile, tid);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_dense_reduce_small_nov(constant MADenseReduceParams& p [[buffer(0)]],
                                      device const uint* k [[buffer(1)]],
                                      device const int* a [[buffer(2)]],
                                      device const int* b [[buffer(3)]],
                                      device MADenseSlot* slots [[buffer(4)]],
                                      device atomic_uint* flags [[buffer(5)]],
                                      uint tile [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup MALocalDenseSlot local[MA_RADIX_BUCKETS];
    ma_dense_small_impl<false>(p, k, a, b, slots, flags, nullptr, local, tile, tid);
}
