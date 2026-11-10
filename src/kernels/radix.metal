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
static inline void ma_radix_scatter(constant MARadixParams& p, device const K* keys, device const V* values,
                                    device const ulong* offsets, device K* out_keys, device V* out_values,
                                    threadgroup ulong* bucket_base, threadgroup ushort* group_counts,
                                    threadgroup ushort* round_base, threadgroup uchar* stage_digit,
                                    threadgroup uchar* stage_buf, uint tile, uint tid, ushort lane, ushort group) {
    bucket_base[tid] = offsets[ulong(tid) * p.tiles + tile];
    for (uint round = 0; round < MA_RADIX_ROUNDS; ++round) {
        const ulong round_start = ulong(tile) * MA_RADIX_TILE + ulong(round) * MA_GPU_THREADS;
        if (round_start >= p.count) break;
        const uint active_count = uint(min(ulong(MA_GPU_THREADS), p.count - round_start));
        const ulong index = round_start + tid;
        const bool active = tid < active_count;
        const K key = active ? keys[p.key_offset + index] : K(0);
        const V val = active ? (p.iota_values ? V(index) : values[p.value_offset + index]) : V(0);
        const uint digit = active ? (uint((key >> p.shift) & 255u) ^ p.flip) : 0u;
        for (uint other = 0; other < MA_GPU_SIMD_GROUPS; ++other)
            group_counts[other * MA_RADIX_BUCKETS + tid] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Active lanes sharing this lane's digit: intersect the ballots of every digit bit.
        ulong same = ulong(simd_ballot(active));
        for (uint bit = 0; bit < 8; ++bit) {
            const bool set = ((digit >> bit) & 1u) != 0;
            const ulong vote = ulong(simd_ballot(set));
            same &= set ? vote : ~vote;
        }
        const ushort rank_in_simd = ushort(popcount(same & ((1ul << lane) - 1ul)));
        if (active && rank_in_simd == 0)
            group_counts[group * MA_RADIX_BUCKETS + digit] = ushort(popcount(same));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Thread tid turns digit tid's per-group counts into exclusive offsets.
        ushort bucket_total = 0;
        for (uint other = 0; other < MA_GPU_SIMD_GROUPS; ++other) {
            const ushort count = group_counts[other * MA_RADIX_BUCKETS + tid];
            group_counts[other * MA_RADIX_BUCKETS + tid] = bucket_total;
            bucket_total += count;
        }
        const ushort simd_excl = ushort(simd_prefix_exclusive_sum(uint(bucket_total)));
        const ushort simd_total = ushort(simd_sum(uint(bucket_total)));
        threadgroup ushort* simd_totals = (threadgroup ushort*)stage_buf;
        if (lane == 0) simd_totals[group] = simd_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ushort group_base = 0;
        for (ushort g = 0; g < group; ++g) group_base += simd_totals[g];
        round_base[tid] = group_base + simd_excl;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint local_pos = 0;
        if (active) {
            const ushort rank_in_bucket = group_counts[group * MA_RADIX_BUCKETS + digit] + rank_in_simd;
            local_pos = uint(round_base[digit] + rank_in_bucket);
            stage_digit[local_pos] = uchar(digit);
        }

        if (sizeof(K) + sizeof(V) <= 16) {
            threadgroup K* stage_keys = (threadgroup K*)stage_buf;
            threadgroup V* stage_vals = (threadgroup V*)(stage_buf + MA_GPU_THREADS * sizeof(K));
            if (active) {
                stage_keys[local_pos] = key;
                stage_vals[local_pos] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                const uint d = uint(stage_digit[tid]);
                const ulong dst = bucket_base[d] + ulong(tid - uint(round_base[d]));
                out_keys[dst] = stage_keys[tid];
                out_values[dst] = stage_vals[tid];
            }
        } else {
            threadgroup K* stage_keys = (threadgroup K*)stage_buf;
            if (active) stage_keys[local_pos] = key;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint d = 0;
            ulong dst = 0;
            K sorted_key = K(0);
            if (active) {
                d = uint(stage_digit[tid]);
                dst = bucket_base[d] + ulong(tid - uint(round_base[d]));
                sorted_key = stage_keys[tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup V* stage_vals = (threadgroup V*)stage_buf;
            if (active) stage_vals[local_pos] = val;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                out_keys[dst] = sorted_key;
                out_values[dst] = stage_vals[tid];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bucket_base[tid] += ulong(bucket_total);
    }
}
#define MA_RADIX_SCATTER(NAME, KEY, VALUE)                                                                 \
    kernel void NAME(constant MARadixParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],       \
                     device const VALUE* values [[buffer(2)]], device const ulong* offsets [[buffer(3)]], \
                     device KEY* out_keys [[buffer(4)]], device VALUE* out_values [[buffer(5)]],          \
                     uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                     ushort lane [[thread_index_in_simdgroup]], ushort group [[simdgroup_index_in_threadgroup]]) { \
        threadgroup ulong bucket_base[MA_RADIX_BUCKETS];                                                   \
        threadgroup ushort group_counts[MA_GPU_SIMD_GROUPS * MA_RADIX_BUCKETS];                            \
        threadgroup ushort round_base[MA_RADIX_BUCKETS];                                                   \
        threadgroup uchar stage_digit[MA_GPU_THREADS];                                                     \
        alignas(16) threadgroup uchar stage_buf[4096];                                                     \
        ma_radix_scatter<KEY, VALUE>(p, keys, values, offsets, out_keys, out_values, bucket_base,          \
                                     group_counts, round_base, stage_digit, stage_buf, tile, tid, lane,    \
                                     group);                                                               \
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
