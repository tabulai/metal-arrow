// radix.metal - stable LSD radix sort of unsigned keys with payloads.
//
// Per 8-bit digit pass: count each tile's digits (current order), scan the
// digit-major tile counts into offsets, then scatter. Scatter batches 1,024
// keys (4 x 256 sub-rounds) with double-buffered uchar group counts (2 barriers
// per sub-round), 32-bit SIMD ballots, no redundant simd_sum, and 8 KiB shared
// staging buffer (v16 staged as two 8B halves so static TG memory is 14,864 B
// <= 16,384 B cap). All 32 SIMD lanes remain alive across every simd_* call.
// Binding tables: ma_kernels.h.
#include "ma_msl.h"
#include "ma_kernels.h"

template <typename V> inline V ma_iota_val(ulong index) { return V(index); }
template <> inline ulong2 ma_iota_val<ulong2>(ulong index) { return ulong2(index, 0ul); }

template <typename K> inline K ma_expand_flip(uint flip) {
    const uint b = flip & 255u;
    const uint f4 = b | (b << 8) | (b << 16) | (b << 24);
    return sizeof(K) == 4 ? K(f4) : K(ulong(f4) | (ulong(f4) << 32));
}

// ---- global digit histogram ------------------------------------------------
// Validates key_bits via a per-thread register OR (at most one atomic per SIMD
// group on error) and uses a simd_all uniform-digit fast path to eliminate TG
// atomic contention on constant/all-zero digits. Optionally emits digit-0
// uint32 tile counts (`WRITE_D0 == true`) in the same pass.

template <typename K, uint MAX_DIGITS, bool WRITE_D0>
static inline void ma_radix_global_impl(ulong count, ulong key_offset, K flip_mask, uint tiles, uint key_bits,
                                        uint digits, device const K* keys, device atomic_uint* counts,
                                        device atomic_uint* flags, device uint* tile_d0,
                                        threadgroup atomic_uint* local, threadgroup atomic_uint* local_d0,
                                        uint first_tile, uint tile_stride, uint tid, ushort lane) {
    const uint entries = digits * MA_RADIX_BUCKETS;
    for (uint index = tid; index < entries; index += MA_GPU_THREADS)
        atomic_store_explicit(&local[index], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint width = sizeof(K) * 8u;
    K key_or = K(0);
    for (ulong tile = first_tile; tile < tiles; tile += tile_stride) {
        if (WRITE_D0) {
            atomic_store_explicit(&local_d0[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint round = 0; round < MA_RADIX_ROUNDS; ++round) {
            const ulong round_start = tile * MA_RADIX_TILE + ulong(round) * MA_GPU_THREADS;
            if (round_start >= count) break;
            const ulong index = round_start + tid;
            const bool active = index < count;
            const uint active_mask = uint(ulong(simd_ballot(active)));
            const K raw = active ? keys[key_offset + index] : K(0);
            if (active) key_or |= raw;
            const K flipped = raw ^ flip_mask;
            for (uint digit = 0; digit < digits; ++digit) {
                const uint d = active ? uint((flipped >> (digit * 8u)) & 255u) : 0u;
                threadgroup atomic_uint* target =
                    (WRITE_D0 && digit == 0u) ? local_d0 : &local[digit * MA_RADIX_BUCKETS];
                if (active_mask == 0xffffffffu && simd_all(d == simd_broadcast_first(d))) {
                    if (lane == 0u)
                        atomic_fetch_add_explicit(&target[d], MA_GPU_SIMD_WIDTH, memory_order_relaxed);
                } else if (active) {
                    atomic_fetch_add_explicit(&target[d], 1u, memory_order_relaxed);
                }
            }
        }
        if (WRITE_D0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint c0 = atomic_load_explicit(&local_d0[tid], memory_order_relaxed);
            tile_d0[ulong(tid) * tiles + tile] = c0;
            if (c0) atomic_fetch_add_explicit(&local[tid], c0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const bool bad_bits = key_bits < width && (key_or >> key_bits) != K(0);
    if (simd_any(bad_bits) && lane == 0u)
        atomic_fetch_or_explicit(flags, MA_GPU_ERROR_KEY_BITS, memory_order_relaxed);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint index = tid; index < entries; index += MA_GPU_THREADS) {
        const uint c = atomic_load_explicit(&local[index], memory_order_relaxed);
        if (c) atomic_fetch_add_explicit(&counts[index], c, memory_order_relaxed);
    }
}

#define MA_RADIX_GLOBAL(NAME, KEY, MAX_D)                                                                      \
    kernel void NAME(constant MARadixParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],            \
                     device atomic_uint* counts [[buffer(2)]], device atomic_uint* flags [[buffer(3)]],        \
                     uint tile [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],        \
                     uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {    \
        threadgroup atomic_uint local[(MAX_D) * MA_RADIX_BUCKETS];                                             \
        ma_radix_global_impl<KEY, (MAX_D), false>(p.count, p.key_offset, ma_expand_flip<KEY>(p.flip), p.tiles, \
                                                  p.key_bits, p.digits, keys, counts, flags, nullptr, local,   \
                                                  nullptr, tile, groups, tid, lane);                           \
    }
MA_RADIX_GLOBAL(ma_radix_global_k4, uint, 4u)
MA_RADIX_GLOBAL(ma_radix_global_k8, ulong, 8u)

#define MA_RADIX_GLOBAL_EXT(NAME, NAME_D0, KEY, MAX_D)                                                         \
    kernel void NAME(constant MARadixExtParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],         \
                     device atomic_uint* counts [[buffer(2)]], device atomic_uint* flags [[buffer(3)]],        \
                     uint tile [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],        \
                     uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {    \
        threadgroup atomic_uint local[(MAX_D) * MA_RADIX_BUCKETS];                                             \
        ma_radix_global_impl<KEY, (MAX_D), false>(p.count, p.key_offset, KEY(p.flip_mask), p.tiles,            \
                                                  p.key_bits, p.digits, keys, counts, flags, nullptr, local,   \
                                                  nullptr, tile, groups, tid, lane);                           \
    }                                                                                                          \
    kernel void NAME_D0(constant MARadixExtParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],      \
                        device atomic_uint* counts [[buffer(2)]], device atomic_uint* flags [[buffer(3)]],     \
                        device uint* tile_d0 [[buffer(4)]], uint tile [[threadgroup_position_in_grid]],        \
                        uint groups [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]],       \
                        ushort lane [[thread_index_in_simdgroup]]) {                                           \
        threadgroup atomic_uint local[(MAX_D) * MA_RADIX_BUCKETS];                                             \
        threadgroup atomic_uint local_d0[MA_RADIX_BUCKETS];                                                    \
        ma_radix_global_impl<KEY, (MAX_D), true>(p.count, p.key_offset, KEY(p.flip_mask), p.tiles,             \
                                                 p.key_bits, p.digits, keys, counts, flags, tile_d0, local,    \
                                                 local_d0, tile, groups, tid, lane);                           \
    }
MA_RADIX_GLOBAL_EXT(ma_radix_global_ext_k4, ma_radix_global_d0_k4, uint, 4u)
MA_RADIX_GLOBAL_EXT(ma_radix_global_ext_k8, ma_radix_global_d0_k8, ulong, 8u)

// ---- tile digit histogram --------------------------------------------------
// counts[digit * tiles + tile]: digit-major so a coalesced exclusive scan
// produces each tile's starting offset per digit.

template <typename K, typename C>
static inline void ma_radix_tile_impl(ulong count, ulong key_offset, K flip_mask, uint tiles, uint shift,
                                      device const K* keys, device C* counts, threadgroup atomic_uint* local,
                                      uint tile, uint tid, ushort lane) {
    atomic_store_explicit(&local[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint round = 0; round < MA_RADIX_ROUNDS; ++round) {
        const ulong round_start = ulong(tile) * MA_RADIX_TILE + ulong(round) * MA_GPU_THREADS;
        if (round_start >= count) break;
        const ulong index = round_start + tid;
        const bool active = index < count;
        const uint active_mask = uint(ulong(simd_ballot(active)));
        const uint d = active ? uint(((keys[key_offset + index] ^ flip_mask) >> shift) & 255u) : 0u;
        if (active_mask == 0xffffffffu && simd_all(d == simd_broadcast_first(d))) {
            if (lane == 0u) atomic_fetch_add_explicit(&local[d], MA_GPU_SIMD_WIDTH, memory_order_relaxed);
        } else if (active) {
            atomic_fetch_add_explicit(&local[d], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    counts[ulong(tid) * tiles + tile] = C(atomic_load_explicit(&local[tid], memory_order_relaxed));
}

#define MA_RADIX_TILE_HISTOGRAM(NAME, KEY)                                                                     \
    kernel void NAME(constant MARadixParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],            \
                     device ulong* counts [[buffer(2)]], uint tile [[threadgroup_position_in_grid]],           \
                     uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {    \
        threadgroup atomic_uint local[MA_RADIX_BUCKETS];                                                       \
        ma_radix_tile_impl<KEY, ulong>(p.count, p.key_offset, ma_expand_flip<KEY>(p.flip), p.tiles, p.shift,   \
                                       keys, counts, local, tile, tid, lane);                                  \
    }
MA_RADIX_TILE_HISTOGRAM(ma_radix_tile_k4, uint)
MA_RADIX_TILE_HISTOGRAM(ma_radix_tile_k8, ulong)

#define MA_RADIX_TILE_U32(NAME, KEY)                                                                           \
    kernel void NAME(constant MARadixExtParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],         \
                     device uint* counts [[buffer(2)]], uint tile [[threadgroup_position_in_grid]],            \
                     uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {    \
        threadgroup atomic_uint local[MA_RADIX_BUCKETS];                                                       \
        ma_radix_tile_impl<KEY, uint>(p.count, p.key_offset, KEY(p.flip_mask), p.tiles, p.shift, keys, counts, \
                                      local, tile, tid, lane);                                                 \
    }
MA_RADIX_TILE_U32(ma_radix_tile_u32_k4, uint)
MA_RADIX_TILE_U32(ma_radix_tile_u32_k8, ulong)

// ---- 1,024-key batched stable scatter --------------------------------------
// Static TG memory:
//   bucket_base[256] (uint)        = 1,024 B
//   gc[2][8 * 256]   (uchar)       = 4,096 B  (double-buffered: 2 barriers/sub-round)
//   round_offset[256](ushort)      =   512 B  (reused as batch_base after ranking)
//   simd_totals[8]   (ushort)      =    16 B
//   stage_digit[1024](uchar)       = 1,024 B
//   stage_buf[8192]  (uchar,16B)   = 8,192 B
//   Total                          = 14,864 B <= 16,384 B cap!

#define MA_RADIX_BATCH_ROUNDS 4u
#define MA_RADIX_BATCH_SIZE (MA_GPU_THREADS * MA_RADIX_BATCH_ROUNDS)

template <typename K, typename Vin, typename Vout, typename Off, bool WRITE_KEYS>
static inline void ma_radix_scatter_1k(ulong count, ulong key_offset, ulong value_offset, K flip_mask, uint tiles,
                                       uint shift, bool iota_values, device const K* keys,
                                       device const Vin* values, device const Off* offsets, device K* out_keys,
                                       device Vout* out_values, threadgroup uint* bucket_base,
                                       threadgroup uchar (*gc)[MA_GPU_SIMD_GROUPS * MA_RADIX_BUCKETS],
                                       threadgroup ushort* round_offset, threadgroup ushort* simd_totals,
                                       threadgroup uchar* stage_digit, threadgroup uchar* stage_buf, uint tile,
                                       uint tid, ushort lane, ushort group) {
    bucket_base[tid] = uint(offsets[ulong(tid) * tiles + tile]);
    for (uint g = 0; g < MA_GPU_SIMD_GROUPS; ++g) {
        gc[0][g * MA_RADIX_BUCKETS + tid] = 0;
        gc[1][g * MA_RADIX_BUCKETS + tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane_mask = lane == 0u ? 0u : ((1u << lane) - 1u);

    for (uint batch_base_r = 0; batch_base_r < MA_RADIX_ROUNDS; batch_base_r += MA_RADIX_BATCH_ROUNDS) {
        const ulong batch_start = ulong(tile) * MA_RADIX_TILE + ulong(batch_base_r) * MA_GPU_THREADS;
        if (batch_start >= count) break;
        const uint batch_active = uint(min(ulong(MA_RADIX_BATCH_SIZE), count - batch_start));
        const uint sub_rounds = (batch_active + MA_GPU_THREADS - 1u) / MA_GPU_THREADS;

        K key_r[MA_RADIX_BATCH_ROUNDS];
        Vin val_r[MA_RADIX_BATCH_ROUNDS];
        uchar dig_r[MA_RADIX_BATCH_ROUNDS];
        ushort rank_r[MA_RADIX_BATCH_ROUNDS];
        ushort running_total = 0;

        // Rank up to 4 x 256 sub-rounds stably with 2 barriers per sub-round.
        for (uint r = 0; r < sub_rounds; ++r) {
            const uint cur = r & 1u;
            const uint prev = cur ^ 1u;
            const ulong index = batch_start + ulong(r) * MA_GPU_THREADS + tid;
            const bool active = index < count;
            const K key = active ? keys[key_offset + index] : K(0);
            const Vin val =
                active ? (iota_values ? ma_iota_val<Vin>(index) : values[value_offset + index]) : Vin(0);
            const uint digit = active ? uint(((key ^ flip_mask) >> shift) & 255u) : 0u;
            key_r[r] = key;
            val_r[r] = val;
            dig_r[r] = uchar(digit);

            uint same = uint(ulong(simd_ballot(active)));
            for (uint bit = 0; bit < 8u; ++bit) {
                const bool set = ((digit >> bit) & 1u) != 0;
                const uint vote = uint(ulong(simd_ballot(set)));
                same &= set ? vote : ~vote;
            }
            const ushort rank_in_simd = ushort(popcount(same & lane_mask));
            if (active && rank_in_simd == 0)
                gc[cur][group * MA_RADIX_BUCKETS + digit] = uchar(popcount(same));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ushort sub_total = 0;
            for (uint g = 0; g < MA_GPU_SIMD_GROUPS; ++g) {
                const ushort c = ushort(gc[cur][g * MA_RADIX_BUCKETS + tid]);
                gc[cur][g * MA_RADIX_BUCKETS + tid] = uchar(sub_total);
                sub_total += c;
                gc[prev][g * MA_RADIX_BUCKETS + tid] = 0;
            }
            round_offset[tid] = running_total;
            running_total += sub_total;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active) {
                rank_r[r] = round_offset[digit] + ushort(gc[cur][group * MA_RADIX_BUCKETS + digit]) + rank_in_simd;
            }
        }

        // Prefix sum across 256 buckets without redundant simd_sum.
        const ushort simd_excl = ushort(simd_prefix_exclusive_sum(uint(running_total)));
        if (lane == MA_GPU_SIMD_WIDTH - 1) simd_totals[group] = simd_excl + running_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ushort group_base = 0;
        for (ushort g = 0; g < group; ++g) group_base += simd_totals[g];
        round_offset[tid] = group_base + simd_excl;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ushort lpos_r[MA_RADIX_BATCH_ROUNDS];
        for (uint r = 0; r < sub_rounds; ++r) {
            const uint off = r * MA_GPU_THREADS + tid;
            if (off < batch_active) {
                const uint d = uint(dig_r[r]);
                const ushort lp = round_offset[d] + rank_r[r];
                lpos_r[r] = lp;
                stage_digit[lp] = uchar(d);
            }
        }

        if (!WRITE_KEYS) {
            if (sizeof(Vin) <= 8) {
                threadgroup Vin* stage_vals = (threadgroup Vin*)stage_buf;
                for (uint r = 0; r < sub_rounds; ++r)
                    if (r * MA_GPU_THREADS + tid < batch_active) stage_vals[lpos_r[r]] = val_r[r];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r = 0; r < sub_rounds; ++r) {
                    const uint pos = r * MA_GPU_THREADS + tid;
                    if (pos < batch_active) {
                        const uint d = uint(stage_digit[pos]);
                        const ulong dst = ulong(bucket_base[d]) + ulong(pos - uint(round_offset[d]));
                        out_values[dst] = Vout(stage_vals[pos]);
                    }
                }
            }
        } else if (sizeof(K) + sizeof(Vin) <= 8) {
            threadgroup K* stage_keys = (threadgroup K*)stage_buf;
            threadgroup Vin* stage_vals = (threadgroup Vin*)(stage_buf + MA_RADIX_BATCH_SIZE * sizeof(K));
            for (uint r = 0; r < sub_rounds; ++r) {
                if (r * MA_GPU_THREADS + tid < batch_active) {
                    const ushort lp = lpos_r[r];
                    stage_keys[lp] = key_r[r];
                    stage_vals[lp] = val_r[r];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0; r < sub_rounds; ++r) {
                const uint pos = r * MA_GPU_THREADS + tid;
                if (pos < batch_active) {
                    const uint d = uint(stage_digit[pos]);
                    const ulong dst = ulong(bucket_base[d]) + ulong(pos - uint(round_offset[d]));
                    out_keys[dst] = stage_keys[pos];
                    out_values[dst] = Vout(stage_vals[pos]);
                }
            }
        } else {
            // Stage keys first (<= 8 KiB), cache destinations in registers, then stage values.
            threadgroup K* stage_keys = (threadgroup K*)stage_buf;
            for (uint r = 0; r < sub_rounds; ++r)
                if (r * MA_GPU_THREADS + tid < batch_active) stage_keys[lpos_r[r]] = key_r[r];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint dst_r[MA_RADIX_BATCH_ROUNDS];
            for (uint r = 0; r < sub_rounds; ++r) {
                const uint pos = r * MA_GPU_THREADS + tid;
                if (pos < batch_active) {
                    const uint d = uint(stage_digit[pos]);
                    const uint dst = bucket_base[d] + (pos - uint(round_offset[d]));
                    dst_r[r] = dst;
                    out_keys[ulong(dst)] = stage_keys[pos];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup Vin* stage_vals = (threadgroup Vin*)stage_buf;
            for (uint r = 0; r < sub_rounds; ++r)
                if (r * MA_GPU_THREADS + tid < batch_active) stage_vals[lpos_r[r]] = val_r[r];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0; r < sub_rounds; ++r) {
                const uint pos = r * MA_GPU_THREADS + tid;
                if (pos < batch_active) out_values[ulong(dst_r[r])] = Vout(stage_vals[pos]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bucket_base[tid] += uint(running_total);
    }
}

// Separate specialization for 16-byte ulong2 payloads: stages val.x then val.y
// in 8 KiB each so static TG memory stays at 14,864 B <= 16,384 B cap.
template <typename K, typename Off>
static inline void ma_radix_scatter_1k_v16(ulong count, ulong key_offset, ulong value_offset, K flip_mask,
                                           uint tiles, uint shift, device const K* keys,
                                           device const ulong2* values, device const Off* offsets,
                                           device K* out_keys, device ulong2* out_values,
                                           threadgroup uint* bucket_base,
                                           threadgroup uchar (*gc)[MA_GPU_SIMD_GROUPS * MA_RADIX_BUCKETS],
                                           threadgroup ushort* round_offset, threadgroup ushort* simd_totals,
                                           threadgroup uchar* stage_digit, threadgroup uchar* stage_buf, uint tile,
                                           uint tid, ushort lane, ushort group) {
    bucket_base[tid] = uint(offsets[ulong(tid) * tiles + tile]);
    for (uint g = 0; g < MA_GPU_SIMD_GROUPS; ++g) {
        gc[0][g * MA_RADIX_BUCKETS + tid] = 0;
        gc[1][g * MA_RADIX_BUCKETS + tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane_mask = lane == 0u ? 0u : ((1u << lane) - 1u);

    for (uint batch_base_r = 0; batch_base_r < MA_RADIX_ROUNDS; batch_base_r += MA_RADIX_BATCH_ROUNDS) {
        const ulong batch_start = ulong(tile) * MA_RADIX_TILE + ulong(batch_base_r) * MA_GPU_THREADS;
        if (batch_start >= count) break;
        const uint batch_active = uint(min(ulong(MA_RADIX_BATCH_SIZE), count - batch_start));
        const uint sub_rounds = (batch_active + MA_GPU_THREADS - 1u) / MA_GPU_THREADS;

        K key_r[MA_RADIX_BATCH_ROUNDS];
        ulong2 val_r[MA_RADIX_BATCH_ROUNDS];
        uchar dig_r[MA_RADIX_BATCH_ROUNDS];
        ushort rank_r[MA_RADIX_BATCH_ROUNDS];
        ushort running_total = 0;

        for (uint r = 0; r < sub_rounds; ++r) {
            const uint cur = r & 1u;
            const uint prev = cur ^ 1u;
            const ulong index = batch_start + ulong(r) * MA_GPU_THREADS + tid;
            const bool active = index < count;
            const K key = active ? keys[key_offset + index] : K(0);
            const ulong2 val = active ? values[value_offset + index] : ulong2(0ul);
            const uint digit = active ? uint(((key ^ flip_mask) >> shift) & 255u) : 0u;
            key_r[r] = key;
            val_r[r] = val;
            dig_r[r] = uchar(digit);

            uint same = uint(ulong(simd_ballot(active)));
            for (uint bit = 0; bit < 8u; ++bit) {
                const bool set = ((digit >> bit) & 1u) != 0;
                const uint vote = uint(ulong(simd_ballot(set)));
                same &= set ? vote : ~vote;
            }
            const ushort rank_in_simd = ushort(popcount(same & lane_mask));
            if (active && rank_in_simd == 0)
                gc[cur][group * MA_RADIX_BUCKETS + digit] = uchar(popcount(same));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ushort sub_total = 0;
            for (uint g = 0; g < MA_GPU_SIMD_GROUPS; ++g) {
                const ushort c = ushort(gc[cur][g * MA_RADIX_BUCKETS + tid]);
                gc[cur][g * MA_RADIX_BUCKETS + tid] = uchar(sub_total);
                sub_total += c;
                gc[prev][g * MA_RADIX_BUCKETS + tid] = 0;
            }
            round_offset[tid] = running_total;
            running_total += sub_total;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active) {
                rank_r[r] = round_offset[digit] + ushort(gc[cur][group * MA_RADIX_BUCKETS + digit]) + rank_in_simd;
            }
        }

        const ushort simd_excl = ushort(simd_prefix_exclusive_sum(uint(running_total)));
        if (lane == MA_GPU_SIMD_WIDTH - 1) simd_totals[group] = simd_excl + running_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ushort group_base = 0;
        for (ushort g = 0; g < group; ++g) group_base += simd_totals[g];
        round_offset[tid] = group_base + simd_excl;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ushort lpos_r[MA_RADIX_BATCH_ROUNDS];
        for (uint r = 0; r < sub_rounds; ++r) {
            const uint off = r * MA_GPU_THREADS + tid;
            if (off < batch_active) {
                const uint d = uint(dig_r[r]);
                const ushort lp = round_offset[d] + rank_r[r];
                lpos_r[r] = lp;
                stage_digit[lp] = uchar(d);
            }
        }

        threadgroup K* stage_keys = (threadgroup K*)stage_buf;
        for (uint r = 0; r < sub_rounds; ++r)
            if (r * MA_GPU_THREADS + tid < batch_active) stage_keys[lpos_r[r]] = key_r[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint dst_r[MA_RADIX_BATCH_ROUNDS];
        for (uint r = 0; r < sub_rounds; ++r) {
            const uint pos = r * MA_GPU_THREADS + tid;
            if (pos < batch_active) {
                const uint d = uint(stage_digit[pos]);
                const uint dst = bucket_base[d] + (pos - uint(round_offset[d]));
                dst_r[r] = dst;
                out_keys[ulong(dst)] = stage_keys[pos];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup ulong* stage_half = (threadgroup ulong*)stage_buf;
        for (uint r = 0; r < sub_rounds; ++r)
            if (r * MA_GPU_THREADS + tid < batch_active) stage_half[lpos_r[r]] = val_r[r].x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ulong sx_r[MA_RADIX_BATCH_ROUNDS];
        for (uint r = 0; r < sub_rounds; ++r) {
            const uint pos = r * MA_GPU_THREADS + tid;
            if (pos < batch_active) sx_r[r] = stage_half[pos];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < sub_rounds; ++r)
            if (r * MA_GPU_THREADS + tid < batch_active) stage_half[lpos_r[r]] = val_r[r].y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < sub_rounds; ++r) {
            const uint pos = r * MA_GPU_THREADS + tid;
            if (pos < batch_active) out_values[ulong(dst_r[r])] = ulong2(sx_r[r], stage_half[pos]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bucket_base[tid] += uint(running_total);
    }
}

#define MA_RADIX_SCATTER_TG                                                                                    \
    threadgroup uint bucket_base[MA_RADIX_BUCKETS];                                                            \
    threadgroup uchar gc[2][MA_GPU_SIMD_GROUPS * MA_RADIX_BUCKETS];                                            \
    threadgroup ushort round_offset[MA_RADIX_BUCKETS];                                                         \
    threadgroup ushort simd_totals[MA_GPU_SIMD_GROUPS];                                                        \
    threadgroup uchar stage_digit[MA_RADIX_BATCH_SIZE];                                                        \
    alignas(16) threadgroup uchar stage_buf[8192];

// Legacy ulong-offset entry points (including ma_radix_scatter_k4_v8 called by dense_group_reduce.cpp).
#define MA_RADIX_SCATTER_LEGACY(NAME, KEY, VALUE)                                                              \
    kernel void NAME(constant MARadixParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],            \
                     device const VALUE* values [[buffer(2)]], device const ulong* offsets [[buffer(3)]],      \
                     device KEY* out_keys [[buffer(4)]], device VALUE* out_values [[buffer(5)]],               \
                     uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
                     ushort lane [[thread_index_in_simdgroup]],                                                \
                     ushort group [[simdgroup_index_in_threadgroup]]) {                                        \
        MA_RADIX_SCATTER_TG                                                                                    \
        ma_radix_scatter_1k<KEY, VALUE, VALUE, ulong, true>(                                                   \
            p.count, p.key_offset, p.value_offset, ma_expand_flip<KEY>(p.flip), p.tiles, p.shift,              \
            p.iota_values != 0u, keys, values, offsets, out_keys, out_values, bucket_base, gc, round_offset,   \
            simd_totals, stage_digit, stage_buf, tile, tid, lane, group);                                      \
    }
#define MA_RADIX_SCATTER_LEGACY_V16(NAME, KEY)                                                                 \
    kernel void NAME(constant MARadixParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],            \
                     device const ulong2* values [[buffer(2)]], device const ulong* offsets [[buffer(3)]],     \
                     device KEY* out_keys [[buffer(4)]], device ulong2* out_values [[buffer(5)]],              \
                     uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
                     ushort lane [[thread_index_in_simdgroup]],                                                \
                     ushort group [[simdgroup_index_in_threadgroup]]) {                                        \
        MA_RADIX_SCATTER_TG                                                                                    \
        ma_radix_scatter_1k_v16<KEY, ulong>(                                                                   \
            p.count, p.key_offset, p.value_offset, ma_expand_flip<KEY>(p.flip), p.tiles, p.shift, keys,        \
            values, offsets, out_keys, out_values, bucket_base, gc, round_offset, simd_totals, stage_digit,    \
            stage_buf, tile, tid, lane, group);                                                                \
    }
MA_RADIX_SCATTER_LEGACY(ma_radix_scatter_k4_v1, uint, uchar)
MA_RADIX_SCATTER_LEGACY(ma_radix_scatter_k4_v2, uint, ushort)
MA_RADIX_SCATTER_LEGACY(ma_radix_scatter_k4_v4, uint, uint)
MA_RADIX_SCATTER_LEGACY(ma_radix_scatter_k4_v8, uint, ulong)
MA_RADIX_SCATTER_LEGACY_V16(ma_radix_scatter_k4_v16, uint)
MA_RADIX_SCATTER_LEGACY(ma_radix_scatter_k8_v1, ulong, uchar)
MA_RADIX_SCATTER_LEGACY(ma_radix_scatter_k8_v2, ulong, ushort)
MA_RADIX_SCATTER_LEGACY(ma_radix_scatter_k8_v4, ulong, uint)
MA_RADIX_SCATTER_LEGACY(ma_radix_scatter_k8_v8, ulong, ulong)
MA_RADIX_SCATTER_LEGACY_V16(ma_radix_scatter_k8_v16, ulong)

// uint32-offset + 64-bit flip_mask entry points (C1 + C3).
#define MA_RADIX_SCATTER_U32(NAME, KEY, VIN, VOUT, WKEYS)                                                      \
    kernel void NAME(constant MARadixExtParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],         \
                     device const VIN* values [[buffer(2)]], device const uint* offsets [[buffer(3)]],         \
                     device KEY* out_keys [[buffer(4)]], device VOUT* out_values [[buffer(5)]],                \
                     uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
                     ushort lane [[thread_index_in_simdgroup]],                                                \
                     ushort group [[simdgroup_index_in_threadgroup]]) {                                        \
        MA_RADIX_SCATTER_TG                                                                                    \
        ma_radix_scatter_1k<KEY, VIN, VOUT, uint, (WKEYS)>(                                                    \
            p.count, p.key_offset, p.value_offset, KEY(p.flip_mask), p.tiles, p.shift,                         \
            (p.flags & MA_RADIX_FLAG_IOTA_VALUES) != 0u, keys, values, offsets, out_keys, out_values,          \
            bucket_base, gc, round_offset, simd_totals, stage_digit, stage_buf, tile, tid, lane, group);       \
    }
#define MA_RADIX_SCATTER_U32_V16(NAME, KEY)                                                                    \
    kernel void NAME(constant MARadixExtParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],         \
                     device const ulong2* values [[buffer(2)]], device const uint* offsets [[buffer(3)]],      \
                     device KEY* out_keys [[buffer(4)]], device ulong2* out_values [[buffer(5)]],              \
                     uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
                     ushort lane [[thread_index_in_simdgroup]],                                                \
                     ushort group [[simdgroup_index_in_threadgroup]]) {                                        \
        MA_RADIX_SCATTER_TG                                                                                    \
        ma_radix_scatter_1k_v16<KEY, uint>(                                                                    \
            p.count, p.key_offset, p.value_offset, KEY(p.flip_mask), p.tiles, p.shift, keys, values, offsets,  \
            out_keys, out_values, bucket_base, gc, round_offset, simd_totals, stage_digit, stage_buf, tile,    \
            tid, lane, group);                                                                                 \
    }
MA_RADIX_SCATTER_U32(ma_radix_scatter_u32_k4_v1, uint, uchar, uchar, true)
MA_RADIX_SCATTER_U32(ma_radix_scatter_u32_k4_v2, uint, ushort, ushort, true)
MA_RADIX_SCATTER_U32(ma_radix_scatter_u32_k4_v4, uint, uint, uint, true)
MA_RADIX_SCATTER_U32(ma_radix_scatter_u32_k4_v8, uint, ulong, ulong, true)
MA_RADIX_SCATTER_U32_V16(ma_radix_scatter_u32_k4_v16, uint)
MA_RADIX_SCATTER_U32(ma_radix_scatter_u32_k8_v1, ulong, uchar, uchar, true)
MA_RADIX_SCATTER_U32(ma_radix_scatter_u32_k8_v2, ulong, ushort, ushort, true)
MA_RADIX_SCATTER_U32(ma_radix_scatter_u32_k8_v4, ulong, uint, uint, true)
MA_RADIX_SCATTER_U32(ma_radix_scatter_u32_k8_v8, ulong, ulong, ulong, true)
MA_RADIX_SCATTER_U32_V16(ma_radix_scatter_u32_k8_v16, ulong)

// Final-pass key-omitting scatters (and inline u32 -> u64 widening for public ABI).
MA_RADIX_SCATTER_U32(ma_radix_scatter_u32_nokey_k4_v4, uint, uint, uint, false)
MA_RADIX_SCATTER_U32(ma_radix_scatter_u32_nokey_k8_v4, ulong, uint, uint, false)
MA_RADIX_SCATTER_U32(ma_radix_scatter_u32_nokey_k4_v8, uint, ulong, ulong, false)
MA_RADIX_SCATTER_U32(ma_radix_scatter_u32_nokey_k8_v8, ulong, ulong, ulong, false)
MA_RADIX_SCATTER_U32(ma_radix_scatter_u32_widen_k4, uint, uint, ulong, false)
MA_RADIX_SCATTER_U32(ma_radix_scatter_u32_widen_k8, ulong, uint, ulong, false)

// When every digit is shared by all keys no pass runs: copy, or write positions.
#define MA_COPY(NAME, TYPE)                                                                                    \
    kernel void NAME(constant MARadixParams& p [[buffer(0)]], device const TYPE* source [[buffer(1)]],         \
                     device TYPE* destination [[buffer(2)]], uint index [[thread_position_in_grid]]) {         \
        if (index < p.count) destination[index] = source[p.value_offset + index];                              \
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
kernel void ma_widen_u32_u64(constant MARadixParams& p [[buffer(0)]], device const uint* source [[buffer(1)]],
                             device ulong* destination [[buffer(2)]], uint index [[thread_position_in_grid]]) {
    if (index < p.count) destination[index] = ulong(source[p.value_offset + index]);
}
