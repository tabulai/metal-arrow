// radix.metal - stable LSD radix sort of unsigned keys with payloads.
//
// Per 8-bit digit pass: count each tile's digits (current order), scan the
// digit-major tile counts into offsets, then scatter. The scatter ranks every
// element among equal digits in input order: SIMD ballots give the rank inside
// a 32-lane group, threadgroup counters carry it across groups and rounds, and
// scanned offsets carry it across tiles. Equal keys therefore keep their input
// order. Binding tables: ma_kernels.h.
#include "ma_msl.h"
#include "ma_kernels.h"

// Validates key_bits and counts every digit position in one read of the keys.
// Threadgroups stride over the tiles, so few device atomics merge their counts.
template <typename K>
inline void ma_radix_global(constant MARadixParams& p, device const K* keys, device atomic_uint* counts,
                            device atomic_uint* flags, threadgroup atomic_uint* local, uint first_tile,
                            uint tile_stride, uint tid) {
    const uint entries = p.digits * MA_RADIX_BUCKETS;
    for (uint index = tid; index < entries; index += MA_GPU_THREADS)
        atomic_store_explicit(&local[index], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint width = sizeof(K) * 8;
    for (ulong tile = first_tile; tile < p.tiles; tile += tile_stride) {
        for (uint round = 0; round < MA_RADIX_ROUNDS; ++round) {
            const ulong index = tile * MA_RADIX_TILE + round * MA_GPU_THREADS + tid;
            if (index >= p.count) break;
            const K key = keys[p.key_offset + index];
            if (p.key_bits < width && (key >> p.key_bits) != 0)
                atomic_fetch_or_explicit(flags, MA_GPU_ERROR_KEY_BITS, memory_order_relaxed);
            for (uint digit = 0; digit < p.digits; ++digit)
                atomic_fetch_add_explicit(&local[digit * MA_RADIX_BUCKETS + (uint((key >> (digit * 8)) & 255) ^ p.flip)], 1,
                                          memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint index = tid; index < entries; index += MA_GPU_THREADS) {
        const uint count = atomic_load_explicit(&local[index], memory_order_relaxed);
        if (count) atomic_fetch_add_explicit(&counts[index], count, memory_order_relaxed);
    }
}
#define MA_RADIX_GLOBAL(NAME, KEY)                                                                         \
    kernel void NAME(constant MARadixParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],       \
                     device atomic_uint* counts [[buffer(2)]], device atomic_uint* flags [[buffer(3)]],   \
                     uint tile [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],   \
                     uint tid [[thread_index_in_threadgroup]]) {                                          \
        threadgroup atomic_uint local[MA_RADIX_MAX_DIGITS * MA_RADIX_BUCKETS];                            \
        ma_radix_global<KEY>(p, keys, counts, flags, local, tile, groups, tid);                            \
    }
MA_RADIX_GLOBAL(ma_radix_global_k4, uint)
MA_RADIX_GLOBAL(ma_radix_global_k8, ulong)

// counts[digit * tiles + tile]: digit-major, so an exclusive scan yields each
// tile's first position for each digit.
template <typename K>
inline void ma_radix_tile(constant MARadixParams& p, device const K* keys, device ulong* counts,
                          threadgroup atomic_uint* local, uint tile, uint tid) {
    atomic_store_explicit(&local[tid], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint round = 0; round < MA_RADIX_ROUNDS; ++round) {
        const ulong index = ulong(tile) * MA_RADIX_TILE + round * MA_GPU_THREADS + tid;
        if (index >= p.count) break;
        const K key = keys[p.key_offset + index];
        atomic_fetch_add_explicit(&local[uint((key >> p.shift) & 255) ^ p.flip], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    counts[ulong(tid) * p.tiles + tile] = atomic_load_explicit(&local[tid], memory_order_relaxed);
}
#define MA_RADIX_TILE_HISTOGRAM(NAME, KEY)                                                                 \
    kernel void NAME(constant MARadixParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],       \
                     device ulong* counts [[buffer(2)]], uint tile [[threadgroup_position_in_grid]],      \
                     uint tid [[thread_index_in_threadgroup]]) {                                          \
        threadgroup atomic_uint local[MA_RADIX_BUCKETS];                                                   \
        ma_radix_tile<KEY>(p, keys, counts, local, tile, tid);                                             \
    }
MA_RADIX_TILE_HISTOGRAM(ma_radix_tile_k4, uint)
MA_RADIX_TILE_HISTOGRAM(ma_radix_tile_k8, ulong)

template <typename K, typename V>
inline void ma_radix_scatter(constant MARadixParams& p, device const K* keys, device const V* values,
                             device const ulong* offsets, device K* out_keys, device V* out_values,
                             threadgroup uint* running, threadgroup uint* group_counts, uint tile, uint tid,
                             ushort lane, ushort group) {
    running[tid] = 0; // thread tid alone owns digit tid's running count
    for (uint round = 0; round < MA_RADIX_ROUNDS; ++round) {
        const ulong index = ulong(tile) * MA_RADIX_TILE + round * MA_GPU_THREADS + tid;
        const bool active = index < p.count;
        const K key = active ? keys[p.key_offset + index] : K(0);
        const uint digit = uint((key >> p.shift) & 255) ^ p.flip;
        for (uint other = 0; other < MA_GPU_SIMD_GROUPS; ++other) group_counts[other * MA_RADIX_BUCKETS + tid] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Active lanes sharing this lane's digit: intersect the ballots of every digit bit.
        ulong same = ulong(simd_ballot(active));
        for (uint bit = 0; bit < 8; ++bit) {
            const bool set = ((digit >> bit) & 1u) != 0;
            const ulong vote = ulong(simd_ballot(set));
            same &= set ? vote : ~vote;
        }
        const uint rank = popcount(same & ((1ul << lane) - 1ul));
        if (active && rank == 0) group_counts[group * MA_RADIX_BUCKETS + digit] = popcount(same);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Thread tid turns digit tid's per-group counts into exclusive positions.
        uint before = running[tid];
        for (uint other = 0; other < MA_GPU_SIMD_GROUPS; ++other) {
            const uint count = group_counts[other * MA_RADIX_BUCKETS + tid];
            group_counts[other * MA_RADIX_BUCKETS + tid] = before;
            before += count;
        }
        running[tid] = before;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            const ulong position = offsets[ulong(digit) * p.tiles + tile] +
                                   group_counts[group * MA_RADIX_BUCKETS + digit] + rank;
            out_keys[position] = key;
            out_values[position] = p.iota_values ? V(index) : values[p.value_offset + index];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // before the next round clears group counts
    }
}
#define MA_RADIX_SCATTER(NAME, KEY, VALUE)                                                                 \
    kernel void NAME(constant MARadixParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],       \
                     device const VALUE* values [[buffer(2)]], device const ulong* offsets [[buffer(3)]], \
                     device KEY* out_keys [[buffer(4)]], device VALUE* out_values [[buffer(5)]],          \
                     uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                     ushort lane [[thread_index_in_simdgroup]], ushort group [[simdgroup_index_in_threadgroup]]) { \
        threadgroup uint running[MA_RADIX_BUCKETS];                                                         \
        threadgroup uint group_counts[MA_GPU_SIMD_GROUPS * MA_RADIX_BUCKETS];                               \
        ma_radix_scatter<KEY, VALUE>(p, keys, values, offsets, out_keys, out_values, running, group_counts, \
                                     tile, tid, lane, group);                                               \
    }
MA_RADIX_SCATTER(ma_radix_scatter_k4_v1, uint, uchar)
MA_RADIX_SCATTER(ma_radix_scatter_k4_v2, uint, ushort)
MA_RADIX_SCATTER(ma_radix_scatter_k4_v4, uint, uint)
MA_RADIX_SCATTER(ma_radix_scatter_k4_v8, uint, ulong)
MA_RADIX_SCATTER(ma_radix_scatter_k4_v16, uint, ulong2)
MA_RADIX_SCATTER(ma_radix_scatter_k8_v1, ulong, uchar)
MA_RADIX_SCATTER(ma_radix_scatter_k8_v2, ulong, ushort)
MA_RADIX_SCATTER(ma_radix_scatter_k8_v4, ulong, uint)
MA_RADIX_SCATTER(ma_radix_scatter_k8_v8, ulong, ulong)
MA_RADIX_SCATTER(ma_radix_scatter_k8_v16, ulong, ulong2)

// When every digit is shared by all keys no pass runs: copy, or write positions.
#define MA_COPY(NAME, TYPE)                                                                                \
    kernel void NAME(constant MARadixParams& p [[buffer(0)]], device const TYPE* source [[buffer(1)]],    \
                     device TYPE* destination [[buffer(2)]], uint index [[thread_position_in_grid]]) {    \
        if (index < p.count) destination[index] = source[p.value_offset + index];                         \
    }
MA_COPY(ma_copy_w1, uchar)
MA_COPY(ma_copy_w2, ushort)
MA_COPY(ma_copy_w4, uint)
MA_COPY(ma_copy_w8, ulong)
MA_COPY(ma_copy_w16, ulong2)
kernel void ma_iota_u64(constant MARadixParams& p [[buffer(0)]], device ulong* destination [[buffer(1)]],
                        uint index [[thread_position_in_grid]]) {
    if (index < p.count) destination[index] = index;
}
kernel void ma_iota_u32(constant MARadixParams& p [[buffer(0)]], device uint* destination [[buffer(1)]],
                        uint index [[thread_position_in_grid]]) {
    if (index < p.count) destination[index] = index;
}
