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
static inline void ma_radix_global_impl(ulong count, ulong key_offset, K flip_mask, uint tiles, uint pred_digit,
                                        uint key_bits, uint digits, device const K* keys, device atomic_uint* counts,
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
                    (WRITE_D0 && digit == pred_digit) ? local_d0 : &local[digit * MA_RADIX_BUCKETS];
                const bool uniform_d = simd_all(d == simd_broadcast_first(d));
                if (active_mask == 0xffffffffu && uniform_d) {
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
            if (c0 && pred_digit < digits)
                atomic_fetch_add_explicit(&local[pred_digit * MA_RADIX_BUCKETS + tid], c0, memory_order_relaxed);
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
                                                  0u, p.key_bits, p.digits, keys, counts, flags, nullptr,      \
                                                  local, nullptr, tile, groups, tid, lane);                    \
    }
MA_RADIX_GLOBAL(ma_radix_global_k4, uint, 4u)
MA_RADIX_GLOBAL(ma_radix_global_k8, ulong, 8u)

#define MA_RADIX_GLOBAL_EXT(NAME, NAME_D0, KEY, MAX_D)                                                         \
    kernel void NAME(constant MARadixExtParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],         \
                     device atomic_uint* counts [[buffer(2)]], device atomic_uint* flags [[buffer(3)]],        \
                     uint tile [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],        \
                     uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {    \
        threadgroup atomic_uint local[(MAX_D) * MA_RADIX_BUCKETS];                                             \
        ma_radix_global_impl<KEY, (MAX_D), false>(p.count, p.key_offset, KEY(p.flip_mask), p.tiles, 0u,        \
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
        ma_radix_global_impl<KEY, (MAX_D), true>(p.count, p.key_offset, KEY(p.flip_mask), p.tiles, p.shift,    \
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

template <typename K, typename Vin, typename Vout, bool WRITE_KEYS>
static inline void ma_radix_scatter_1k_range(ulong tile_start, ulong tile_count, ulong key_offset, ulong value_offset,
                                             ulong out_offset, K flip_mask, uint shift, bool iota_values,
                                             device const K* keys, device const Vin* values, device K* out_keys,
                                             device Vout* out_values, threadgroup uint* bucket_base,
                                             threadgroup uchar (*gc)[MA_GPU_SIMD_GROUPS * MA_RADIX_BUCKETS],
                                             threadgroup ushort* round_offset, threadgroup ushort* simd_totals,
                                             threadgroup uchar* stage_digit, threadgroup uchar* stage_buf, uint tid,
                                             ushort lane, ushort group) {
    for (uint g = 0; g < MA_GPU_SIMD_GROUPS; ++g) {
        gc[0][g * MA_RADIX_BUCKETS + tid] = 0;
        gc[1][g * MA_RADIX_BUCKETS + tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane_mask = lane == 0u ? 0u : ((1u << lane) - 1u);

    for (ulong rel_batch = 0; rel_batch < tile_count; rel_batch += MA_RADIX_BATCH_SIZE) {
        const ulong batch_start = tile_start + rel_batch;
        const uint batch_active = uint(min(ulong(MA_RADIX_BATCH_SIZE), tile_count - rel_batch));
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
            const uint local_off = r * MA_GPU_THREADS + tid;
            const ulong index = batch_start + ulong(local_off);
            const bool active = local_off < batch_active;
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
                        const ulong dst = out_offset + ulong(bucket_base[d]) + ulong(pos - uint(round_offset[d]));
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
                    const ulong dst = out_offset + ulong(bucket_base[d]) + ulong(pos - uint(round_offset[d]));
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
                    out_keys[out_offset + ulong(dst)] = stage_keys[pos];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup Vin* stage_vals = (threadgroup Vin*)stage_buf;
            for (uint r = 0; r < sub_rounds; ++r)
                if (r * MA_GPU_THREADS + tid < batch_active) stage_vals[lpos_r[r]] = val_r[r];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0; r < sub_rounds; ++r) {
                const uint pos = r * MA_GPU_THREADS + tid;
                if (pos < batch_active) out_values[out_offset + ulong(dst_r[r])] = Vout(stage_vals[pos]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bucket_base[tid] += uint(running_total);
    }
}

template <typename K, typename Vin, typename Vout, typename Off, bool WRITE_KEYS>
static inline void ma_radix_scatter_1k(ulong count, ulong key_offset, ulong value_offset, ulong out_offset,
                                       K flip_mask, uint tiles, uint shift, bool iota_values, device const K* keys,
                                       device const Vin* values, device const Off* offsets, device K* out_keys,
                                       device Vout* out_values, threadgroup uint* bucket_base,
                                       threadgroup uchar (*gc)[MA_GPU_SIMD_GROUPS * MA_RADIX_BUCKETS],
                                       threadgroup ushort* round_offset, threadgroup ushort* simd_totals,
                                       threadgroup uchar* stage_digit, threadgroup uchar* stage_buf, uint tile,
                                       uint tid, ushort lane, ushort group) {
    const ulong tile_start = ulong(tile) * MA_RADIX_TILE;
    if (tile_start >= count) return;
    const ulong tile_count = min(ulong(MA_RADIX_TILE), count - tile_start);
    bucket_base[tid] = uint(offsets[ulong(tid) * tiles + tile]);
    ma_radix_scatter_1k_range<K, Vin, Vout, WRITE_KEYS>(
        tile_start, tile_count, key_offset, value_offset, out_offset, flip_mask, shift, iota_values, keys, values,
        out_keys, out_values, bucket_base, gc, round_offset, simd_totals, stage_digit, stage_buf, tid, lane, group);
}

// Separate specialization for 16-byte ulong2 payloads: stages val.x then val.y
// in 8 KiB each so static TG memory stays at 14,864 B <= 16,384 B cap.
template <typename K>
static inline void ma_radix_scatter_1k_range_v16(ulong tile_start, ulong tile_count, ulong key_offset,
                                                 ulong value_offset, ulong out_offset, K flip_mask, uint shift,
                                                 device const K* keys, device const ulong2* values, device K* out_keys,
                                                 device ulong2* out_values, threadgroup uint* bucket_base,
                                                 threadgroup uchar (*gc)[MA_GPU_SIMD_GROUPS * MA_RADIX_BUCKETS],
                                                 threadgroup ushort* round_offset, threadgroup ushort* simd_totals,
                                                 threadgroup uchar* stage_digit, threadgroup uchar* stage_buf, uint tid,
                                                 ushort lane, ushort group) {
    for (uint g = 0; g < MA_GPU_SIMD_GROUPS; ++g) {
        gc[0][g * MA_RADIX_BUCKETS + tid] = 0;
        gc[1][g * MA_RADIX_BUCKETS + tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane_mask = lane == 0u ? 0u : ((1u << lane) - 1u);

    for (ulong rel_batch = 0; rel_batch < tile_count; rel_batch += MA_RADIX_BATCH_SIZE) {
        const ulong batch_start = tile_start + rel_batch;
        const uint batch_active = uint(min(ulong(MA_RADIX_BATCH_SIZE), tile_count - rel_batch));
        const uint sub_rounds = (batch_active + MA_GPU_THREADS - 1u) / MA_GPU_THREADS;

        K key_r[MA_RADIX_BATCH_ROUNDS];
        ulong2 val_r[MA_RADIX_BATCH_ROUNDS];
        uchar dig_r[MA_RADIX_BATCH_ROUNDS];
        ushort rank_r[MA_RADIX_BATCH_ROUNDS];
        ushort running_total = 0;

        for (uint r = 0; r < sub_rounds; ++r) {
            const uint cur = r & 1u;
            const uint prev = cur ^ 1u;
            const uint local_off = r * MA_GPU_THREADS + tid;
            const ulong index = batch_start + ulong(local_off);
            const bool active = local_off < batch_active;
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
                out_keys[out_offset + ulong(dst)] = stage_keys[pos];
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
            if (pos < batch_active) out_values[out_offset + ulong(dst_r[r])] = ulong2(sx_r[r], stage_half[pos]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bucket_base[tid] += uint(running_total);
    }
}

template <typename K, typename Off>
static inline void ma_radix_scatter_1k_v16(ulong count, ulong key_offset, ulong value_offset, ulong out_offset,
                                           K flip_mask, uint tiles, uint shift, device const K* keys,
                                           device const ulong2* values, device const Off* offsets, device K* out_keys,
                                           device ulong2* out_values, threadgroup uint* bucket_base,
                                           threadgroup uchar (*gc)[MA_GPU_SIMD_GROUPS * MA_RADIX_BUCKETS],
                                           threadgroup ushort* round_offset, threadgroup ushort* simd_totals,
                                           threadgroup uchar* stage_digit, threadgroup uchar* stage_buf, uint tile,
                                           uint tid, ushort lane, ushort group) {
    const ulong tile_start = ulong(tile) * MA_RADIX_TILE;
    if (tile_start >= count) return;
    const ulong tile_count = min(ulong(MA_RADIX_TILE), count - tile_start);
    bucket_base[tid] = uint(offsets[ulong(tid) * tiles + tile]);
    ma_radix_scatter_1k_range_v16<K>(tile_start, tile_count, key_offset, value_offset, out_offset, flip_mask, shift,
                                     keys, values, out_keys, out_values, bucket_base, gc, round_offset, simd_totals,
                                     stage_digit, stage_buf, tid, lane, group);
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
            p.count, p.key_offset, p.value_offset, 0ul, ma_expand_flip<KEY>(p.flip), p.tiles, p.shift,         \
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
            p.count, p.key_offset, p.value_offset, 0ul, ma_expand_flip<KEY>(p.flip), p.tiles, p.shift, keys,   \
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
            p.count, p.key_offset, p.value_offset, ulong(p.out_offset), KEY(p.flip_mask), p.tiles, p.shift,    \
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
            p.count, p.key_offset, p.value_offset, ulong(p.out_offset), KEY(p.flip_mask), p.tiles, p.shift,    \
            keys, values, offsets, out_keys, out_values, bucket_base, gc, round_offset, simd_totals,           \
            stage_digit, stage_buf, tile, tid, lane, group);                                                   \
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

// ---- S6: 2-level 8b+8b + indirect Pass 2b MSD GPU radix sort ---------------
// All device atomics are 32-bit atomic_uint (memory_order_relaxed, Apple7 safe).
// `sub_bits` stores uint4{or_lo, or_hi, nand_lo, nand_hi} per L2 sub-bucket
// (65,536 * 16 B = 1.0 MiB <= 2 MiB Apple7 atomic cap), zero-initialized via
// blit fill. Exact differing-bit mask: diff = sub_or & sub_nand = sub_or ^ sub_and.

static inline uint ma_msd_claim_slots(device atomic_uint* counter, uint need, uint cap) {
    uint cur = atomic_load_explicit(counter, memory_order_relaxed);
    while (cur <= cap && need <= cap - cur) {
        if (atomic_compare_exchange_weak_explicit(counter, &cur, cur + need, memory_order_relaxed,
                                                  memory_order_relaxed)) {
            return cur;
        }
    }
    return 0xffffffffu;
}

static inline void ma_msd_push_huge(MAMsdTask task, device atomic_uint* ind_args, uint max_huge,
                                    device MAMsdTask* work_huge) {
    const uint h = atomic_fetch_add_explicit(&ind_args[MA_MSD_IND_HUGE], 1u, memory_order_relaxed);
    if (h < max_huge) work_huge[h] = task;
}

// All 32 SIMD lanes must invoke this helper unconditionally.
static inline void ma_msd_emit_simd(bool want, MAMsdTask task, device atomic_uint* counter, uint cap,
                                    device MAMsdTask* ring, device atomic_uint* ind_args, uint max_huge,
                                    device MAMsdTask* work_huge, ushort lane, uint lane_mask) {
    const uint mask = uint(ulong(simd_ballot(want)));
    if (mask == 0u) return;
    const ushort leader = ushort(ctz(mask));
    const uint total = uint(popcount(mask));
    uint base = 0xffffffffu;
    if (lane == leader) base = ma_msd_claim_slots(counter, total, cap);
    base = simd_shuffle(base, leader);
    if (want) {
        const uint slot = (base != 0xffffffffu) ? (base + uint(popcount(mask & lane_mask)))
                                                : ma_msd_claim_slots(counter, 1u, cap);
        if (slot != 0xffffffffu) {
            ring[slot] = task;
        } else {
            ma_msd_push_huge(task, ind_args, max_huge, work_huge);
        }
    }
}

static inline void ma_msd_emit_copy_chunks(uint base, uint cnt, uint flags, device atomic_uint* ind_args,
                                           uint max_copy, device MAMsdTask* work_copy, uint max_huge,
                                           device MAMsdTask* work_huge) {
    const uint nchunks = (cnt + MA_RADIX_TILE - 1u) / MA_RADIX_TILE;
    const uint pos = ma_msd_claim_slots(&ind_args[MA_MSD_IND_COPY], nchunks, max_copy);
    if (pos != 0xffffffffu) {
        for (uint k = 0u; k < nchunks; ++k) {
            const uint off = k * MA_RADIX_TILE;
            work_copy[pos + k] = MAMsdTask{base + off, min(MA_RADIX_TILE, cnt - off), flags, 0u};
        }
    } else {
        ma_msd_push_huge(MAMsdTask{base, cnt, flags, 0u}, ind_args, max_huge, work_huge);
    }
}

// Pass 2 tiled histogram + 32-bit atomic sub_bits (tile-major for coalesced access).
// Static TG memory: k4 = 3,072 B; k8 = 5,120 B.
kernel void ma_msd_l2_tile_k4(constant MAMsdParams& p [[buffer(0)]], device const uint* keys_a [[buffer(1)]],
                              device const MAMsdTile* tiles [[buffer(2)]],
                              device const MAMsdBucketMeta* metas [[buffer(3)]],
                              device uint* tile_counts [[buffer(4)]], device atomic_uint* sub_bits [[buffer(5)]],
                              uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint local_cnt[MA_RADIX_BUCKETS];
    threadgroup atomic_uint local_or_lo[MA_RADIX_BUCKETS];
    threadgroup atomic_uint local_nand_lo[MA_RADIX_BUCKETS];
    if (gid >= p.tile_count) return;
    const MAMsdTile tile = tiles[gid];
    const MAMsdBucketMeta meta = metas[tile.bucket];
    atomic_store_explicit(&local_cnt[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&local_or_lo[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&local_nand_lo[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint flip = uint(p.flip_mask);
    for (uint round_start = 0u; round_start < tile.count; round_start += MA_GPU_THREADS) {
        const uint off = round_start + tid;
        const bool active = off < tile.count;
        const uint active_mask = uint(ulong(simd_ballot(active)));
        const uint raw = active ? keys_a[ulong(tile.base) + ulong(off)] : 0u;
        const uint d = active ? (((raw ^ flip) >> p.shift) & 255u) : 0u;
        const bool all_d = simd_all(d == simd_broadcast_first(d));
        const bool all_k = simd_all(raw == simd_broadcast_first(raw));
        const bool full = active_mask == 0xffffffffu;
        if (full && all_d) {
            if (lane == 0u) atomic_fetch_add_explicit(&local_cnt[d], MA_GPU_SIMD_WIDTH, memory_order_relaxed);
        } else if (active) {
            atomic_fetch_add_explicit(&local_cnt[d], 1u, memory_order_relaxed);
        }
        if (full && all_d && all_k) {
            if (lane == 0u) {
                if ((raw & ~atomic_load_explicit(&local_or_lo[d], memory_order_relaxed)) != 0u)
                    atomic_fetch_or_explicit(&local_or_lo[d], raw, memory_order_relaxed);
                if ((~raw & ~atomic_load_explicit(&local_nand_lo[d], memory_order_relaxed)) != 0u)
                    atomic_fetch_or_explicit(&local_nand_lo[d], ~raw, memory_order_relaxed);
            }
        } else if (active) {
            if ((raw & ~atomic_load_explicit(&local_or_lo[d], memory_order_relaxed)) != 0u)
                atomic_fetch_or_explicit(&local_or_lo[d], raw, memory_order_relaxed);
            if ((~raw & ~atomic_load_explicit(&local_nand_lo[d], memory_order_relaxed)) != 0u)
                atomic_fetch_or_explicit(&local_nand_lo[d], ~raw, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = atomic_load_explicit(&local_cnt[tid], memory_order_relaxed);
    tile_counts[(ulong(meta.first_tile) + ulong(tile.t_local)) * MA_RADIX_BUCKETS + ulong(tid)] = c;
    if (c != 0u) {
        const uint slot = (tile.bucket * MA_RADIX_BUCKETS + tid) * 4u;
        const uint ol = atomic_load_explicit(&local_or_lo[tid], memory_order_relaxed);
        const uint nl = atomic_load_explicit(&local_nand_lo[tid], memory_order_relaxed);
        if ((ol & ~atomic_load_explicit(&sub_bits[slot + 0u], memory_order_relaxed)) != 0u)
            atomic_fetch_or_explicit(&sub_bits[slot + 0u], ol, memory_order_relaxed);
        if ((nl & ~atomic_load_explicit(&sub_bits[slot + 2u], memory_order_relaxed)) != 0u)
            atomic_fetch_or_explicit(&sub_bits[slot + 2u], nl, memory_order_relaxed);
    }
}

kernel void ma_msd_l2_tile_k8(constant MAMsdParams& p [[buffer(0)]], device const ulong* keys_a [[buffer(1)]],
                              device const MAMsdTile* tiles [[buffer(2)]],
                              device const MAMsdBucketMeta* metas [[buffer(3)]],
                              device uint* tile_counts [[buffer(4)]], device atomic_uint* sub_bits [[buffer(5)]],
                              uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint local_cnt[MA_RADIX_BUCKETS];
    threadgroup atomic_uint local_or_lo[MA_RADIX_BUCKETS];
    threadgroup atomic_uint local_or_hi[MA_RADIX_BUCKETS];
    threadgroup atomic_uint local_nand_lo[MA_RADIX_BUCKETS];
    threadgroup atomic_uint local_nand_hi[MA_RADIX_BUCKETS];
    if (gid >= p.tile_count) return;
    const MAMsdTile tile = tiles[gid];
    const MAMsdBucketMeta meta = metas[tile.bucket];
    atomic_store_explicit(&local_cnt[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&local_or_lo[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&local_or_hi[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&local_nand_lo[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&local_nand_hi[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong flip = p.flip_mask;
    for (uint round_start = 0u; round_start < tile.count; round_start += MA_GPU_THREADS) {
        const uint off = round_start + tid;
        const bool active = off < tile.count;
        const uint active_mask = uint(ulong(simd_ballot(active)));
        const ulong raw = active ? keys_a[ulong(tile.base) + ulong(off)] : 0ul;
        const uint d = active ? uint(((raw ^ flip) >> p.shift) & 255ul) : 0u;
        const uint lo = uint(raw);
        const uint hi = uint(raw >> 32);
        const bool all_d = simd_all(d == simd_broadcast_first(d));
        const bool all_lo = simd_all(lo == simd_broadcast_first(lo));
        const bool all_hi = simd_all(hi == simd_broadcast_first(hi));
        const bool full = active_mask == 0xffffffffu;
        if (full && all_d) {
            if (lane == 0u) atomic_fetch_add_explicit(&local_cnt[d], MA_GPU_SIMD_WIDTH, memory_order_relaxed);
        } else if (active) {
            atomic_fetch_add_explicit(&local_cnt[d], 1u, memory_order_relaxed);
        }
        if (full && all_d && all_lo && all_hi) {
            if (lane == 0u) {
                if ((lo & ~atomic_load_explicit(&local_or_lo[d], memory_order_relaxed)) != 0u)
                    atomic_fetch_or_explicit(&local_or_lo[d], lo, memory_order_relaxed);
                if ((hi & ~atomic_load_explicit(&local_or_hi[d], memory_order_relaxed)) != 0u)
                    atomic_fetch_or_explicit(&local_or_hi[d], hi, memory_order_relaxed);
                if ((~lo & ~atomic_load_explicit(&local_nand_lo[d], memory_order_relaxed)) != 0u)
                    atomic_fetch_or_explicit(&local_nand_lo[d], ~lo, memory_order_relaxed);
                if ((~hi & ~atomic_load_explicit(&local_nand_hi[d], memory_order_relaxed)) != 0u)
                    atomic_fetch_or_explicit(&local_nand_hi[d], ~hi, memory_order_relaxed);
            }
        } else if (active) {
            if ((lo & ~atomic_load_explicit(&local_or_lo[d], memory_order_relaxed)) != 0u)
                atomic_fetch_or_explicit(&local_or_lo[d], lo, memory_order_relaxed);
            if ((hi & ~atomic_load_explicit(&local_or_hi[d], memory_order_relaxed)) != 0u)
                atomic_fetch_or_explicit(&local_or_hi[d], hi, memory_order_relaxed);
            if ((~lo & ~atomic_load_explicit(&local_nand_lo[d], memory_order_relaxed)) != 0u)
                atomic_fetch_or_explicit(&local_nand_lo[d], ~lo, memory_order_relaxed);
            if ((~hi & ~atomic_load_explicit(&local_nand_hi[d], memory_order_relaxed)) != 0u)
                atomic_fetch_or_explicit(&local_nand_hi[d], ~hi, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = atomic_load_explicit(&local_cnt[tid], memory_order_relaxed);
    tile_counts[(ulong(meta.first_tile) + ulong(tile.t_local)) * MA_RADIX_BUCKETS + ulong(tid)] = c;
    if (c != 0u) {
        const uint slot = (tile.bucket * MA_RADIX_BUCKETS + tid) * 4u;
        const uint ol = atomic_load_explicit(&local_or_lo[tid], memory_order_relaxed);
        const uint oh = atomic_load_explicit(&local_or_hi[tid], memory_order_relaxed);
        const uint nl = atomic_load_explicit(&local_nand_lo[tid], memory_order_relaxed);
        const uint nh = atomic_load_explicit(&local_nand_hi[tid], memory_order_relaxed);
        if ((ol & ~atomic_load_explicit(&sub_bits[slot + 0u], memory_order_relaxed)) != 0u)
            atomic_fetch_or_explicit(&sub_bits[slot + 0u], ol, memory_order_relaxed);
        if ((oh & ~atomic_load_explicit(&sub_bits[slot + 1u], memory_order_relaxed)) != 0u)
            atomic_fetch_or_explicit(&sub_bits[slot + 1u], oh, memory_order_relaxed);
        if ((nl & ~atomic_load_explicit(&sub_bits[slot + 2u], memory_order_relaxed)) != 0u)
            atomic_fetch_or_explicit(&sub_bits[slot + 2u], nl, memory_order_relaxed);
        if ((nh & ~atomic_load_explicit(&sub_bits[slot + 3u], memory_order_relaxed)) != 0u)
            atomic_fetch_or_explicit(&sub_bits[slot + 3u], nh, memory_order_relaxed);
    }
}

// Pass 2 per-L1-bucket scan and sub-bucket task classification (256 TGs).
// Static TG memory: 32 B (<= 1,056 B budget).
kernel void ma_msd_l2_scan(constant MAMsdParams& p [[buffer(0)]], device const MAMsdBucketMeta* metas [[buffer(1)]],
                           device uint* tile_counts [[buffer(2)]], device const uint4* sub_bits [[buffer(3)]],
                           device atomic_uint* ind_args [[buffer(4)]], device MAMsdTask* work_copy [[buffer(5)]],
                           device MAMsdTask* work_256 [[buffer(6)]], device MAMsdTask* work_1k [[buffer(7)]],
                           device MAMsdTask* work_mid [[buffer(8)]], device MAMsdTask* work_huge [[buffer(9)]],
                           uint b [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint group_sums[MA_GPU_SIMD_GROUPS];
    if (b >= MA_RADIX_BUCKETS) return;
    const MAMsdBucketMeta meta = metas[b];
    if (meta.num_tiles == 0u) return;

    const ulong base_row = ulong(meta.first_tile) * MA_RADIX_BUCKETS + ulong(tid);
    uint running = 0u;
    for (uint t = 0u; t < meta.num_tiles; ++t) {
        const ulong idx = base_row + ulong(t) * MA_RADIX_BUCKETS;
        const uint c = tile_counts[idx];
        tile_counts[idx] = running;
        running += c;
    }

    const uint excl = simd_prefix_exclusive_sum(running);
    if (lane == MA_GPU_SIMD_WIDTH - 1u) group_sums[group] = excl + running;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gbase = 0u;
    for (ushort g = 0u; g < group; ++g) gbase += group_sums[g];
    const uint sub_begin = meta.begin + gbase + excl;

    for (uint t = 0u; t < meta.num_tiles; ++t) {
        tile_counts[base_row + ulong(t) * MA_RADIX_BUCKETS] += sub_begin;
    }

    const uint slot = b * MA_RADIX_BUCKETS + tid;
    const uint4 sb = (running != 0u) ? sub_bits[slot] : uint4(0u);
    const bool is_const = (running != 0u) && (((sb.x & sb.z) | (sb.y & sb.w)) == 0u);
    if (is_const) {
        ma_msd_emit_copy_chunks(sub_begin, running, MA_MSD_TASK_SRC_B, ind_args, p.max_copy, work_copy, p.max_huge,
                                work_huge);
    }
    const uint lane_mask = lane == 0u ? 0u : ((1u << lane) - 1u);
    const bool want_256 = (running != 0u) && !is_const && (running <= 256u);
    const bool want_1k = (running > 256u) && !is_const && (running <= 1024u);
    const bool want_mid = (running > 1024u) && !is_const && (running <= 16384u);
    const bool want_huge = (running > 16384u) && !is_const;

    const MAMsdTask base_task{sub_begin, running, MA_MSD_TASK_SRC_B, 0u};
    const MAMsdTask mid_task{sub_begin, running, MA_MSD_TASK_SRC_B, slot};
    ma_msd_emit_simd(want_256, base_task, &ind_args[MA_MSD_IND_256], p.max_256, work_256, ind_args, p.max_huge,
                     work_huge, lane, lane_mask);
    ma_msd_emit_simd(want_1k, base_task, &ind_args[MA_MSD_IND_1K], p.max_1k, work_1k, ind_args, p.max_huge,
                     work_huge, lane, lane_mask);
    ma_msd_emit_simd(want_mid, mid_task, &ind_args[MA_MSD_IND_MID], p.max_mid, work_mid, ind_args, p.max_huge,
                     work_huge, lane, lane_mask);
    ma_msd_emit_simd(want_huge, base_task, &ind_args[MA_MSD_IND_HUGE], p.max_huge, work_huge, ind_args, p.max_huge,
                     work_huge, lane, lane_mask);
}

// Pass 2 tiled stable scatter (14,864 B static TG).
#define MA_MSD_L2_SCATTER(NAME, KEY, VALUE)                                                                    \
    kernel void NAME(constant MAMsdParams& p [[buffer(0)]], device const KEY* keys_a [[buffer(1)]],            \
                     device const VALUE* vals_a [[buffer(2)]], device const MAMsdTile* tiles [[buffer(3)]],    \
                     device const MAMsdBucketMeta* metas [[buffer(4)]],                                        \
                     device const uint* tile_counts [[buffer(5)]], device KEY* keys_b [[buffer(6)]],           \
                     device VALUE* vals_b [[buffer(7)]], uint gid [[threadgroup_position_in_grid]],            \
                     uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],      \
                     ushort group [[simdgroup_index_in_threadgroup]]) {                                        \
        MA_RADIX_SCATTER_TG                                                                                    \
        if (gid >= p.tile_count) return;                                                                       \
        const MAMsdTile tile = tiles[gid];                                                                     \
        const MAMsdBucketMeta meta = metas[tile.bucket];                                                       \
        bucket_base[tid] =                                                                                     \
            tile_counts[(ulong(meta.first_tile) + ulong(tile.t_local)) * MA_RADIX_BUCKETS + ulong(tid)];       \
        ma_radix_scatter_1k_range<KEY, VALUE, VALUE, true>(                                                    \
            0ul, ulong(tile.count), ulong(tile.base), ulong(tile.base), 0ul, KEY(p.flip_mask), p.shift, false, \
            keys_a, vals_a, keys_b, vals_b, bucket_base, gc, round_offset, simd_totals, stage_digit,           \
            stage_buf, tid, lane, group);                                                                      \
    }
#define MA_MSD_L2_SCATTER_V16(NAME, KEY)                                                                       \
    kernel void NAME(constant MAMsdParams& p [[buffer(0)]], device const KEY* keys_a [[buffer(1)]],            \
                     device const ulong2* vals_a [[buffer(2)]], device const MAMsdTile* tiles [[buffer(3)]],   \
                     device const MAMsdBucketMeta* metas [[buffer(4)]],                                        \
                     device const uint* tile_counts [[buffer(5)]], device KEY* keys_b [[buffer(6)]],           \
                     device ulong2* vals_b [[buffer(7)]], uint gid [[threadgroup_position_in_grid]],           \
                     uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],      \
                     ushort group [[simdgroup_index_in_threadgroup]]) {                                        \
        MA_RADIX_SCATTER_TG                                                                                    \
        if (gid >= p.tile_count) return;                                                                       \
        const MAMsdTile tile = tiles[gid];                                                                     \
        const MAMsdBucketMeta meta = metas[tile.bucket];                                                       \
        bucket_base[tid] =                                                                                     \
            tile_counts[(ulong(meta.first_tile) + ulong(tile.t_local)) * MA_RADIX_BUCKETS + ulong(tid)];       \
        ma_radix_scatter_1k_range_v16<KEY>(                                                                    \
            0ul, ulong(tile.count), ulong(tile.base), ulong(tile.base), 0ul, KEY(p.flip_mask), p.shift,        \
            keys_a, vals_a, keys_b, vals_b, bucket_base, gc, round_offset, simd_totals, stage_digit,           \
            stage_buf, tid, lane, group);                                                                      \
    }
MA_MSD_L2_SCATTER(ma_msd_l2_scatter_k4_v1, uint, uchar)
MA_MSD_L2_SCATTER(ma_msd_l2_scatter_k4_v2, uint, ushort)
MA_MSD_L2_SCATTER(ma_msd_l2_scatter_k4_v4, uint, uint)
MA_MSD_L2_SCATTER(ma_msd_l2_scatter_k4_v8, uint, ulong)
MA_MSD_L2_SCATTER_V16(ma_msd_l2_scatter_k4_v16, uint)
MA_MSD_L2_SCATTER(ma_msd_l2_scatter_k8_v1, ulong, uchar)
MA_MSD_L2_SCATTER(ma_msd_l2_scatter_k8_v2, ulong, ushort)
MA_MSD_L2_SCATTER(ma_msd_l2_scatter_k8_v4, ulong, uint)
MA_MSD_L2_SCATTER(ma_msd_l2_scatter_k8_v8, ulong, ulong)
MA_MSD_L2_SCATTER_V16(ma_msd_l2_scatter_k8_v16, ulong)

// Pass 2 single-TG count + classify + scatter for medium L1 buckets (1025..8192 rows).
// Uses `bucket_base` as atomic_uint in Phase A (exact 14,864 B static TG).
template <typename K>
static inline uint ma_msd_single_tg_prep(constant MAMsdParams& p, MAMsdTile tile, device const K* keys_a,
                                         device atomic_uint* sub_bits, device atomic_uint* ind_args,
                                         device MAMsdTask* work_copy, device MAMsdTask* work_256,
                                         device MAMsdTask* work_1k, device MAMsdTask* work_mid,
                                         device MAMsdTask* work_huge, threadgroup atomic_uint* counts,
                                         threadgroup ushort* simd_totals, uint tid, ushort lane, ushort group) {
    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const K flip = K(p.flip_mask);
    for (uint round_start = 0u; round_start < tile.count; round_start += MA_GPU_THREADS) {
        const uint off = round_start + tid;
        const bool active = off < tile.count;
        const uint active_mask = uint(ulong(simd_ballot(active)));
        const K raw = active ? keys_a[ulong(tile.base) + ulong(off)] : K(0);
        const uint d = active ? uint(((raw ^ flip) >> p.shift) & K(255u)) : 0u;
        const uint lo = uint(raw);
        const uint hi = (sizeof(K) == 8) ? uint(ulong(raw) >> 32) : 0u;
        const bool all_d = simd_all(d == simd_broadcast_first(d));
        const bool all_lo = simd_all(lo == simd_broadcast_first(lo));
        const bool all_hi = (sizeof(K) == 4) ? true : simd_all(hi == simd_broadcast_first(hi));
        const bool full = active_mask == 0xffffffffu;
        if (full && all_d) {
            if (lane == 0u) atomic_fetch_add_explicit(&counts[d], MA_GPU_SIMD_WIDTH, memory_order_relaxed);
        } else if (active) {
            atomic_fetch_add_explicit(&counts[d], 1u, memory_order_relaxed);
        }
        if (full && all_d && all_lo && all_hi) {
            if (lane == 0u) {
                const uint slot = (tile.bucket * MA_RADIX_BUCKETS + d) * 4u;
                if (lo) atomic_fetch_or_explicit(&sub_bits[slot + 0u], lo, memory_order_relaxed);
                if (~lo) atomic_fetch_or_explicit(&sub_bits[slot + 2u], ~lo, memory_order_relaxed);
                if (sizeof(K) == 8) {
                    if (hi) atomic_fetch_or_explicit(&sub_bits[slot + 1u], hi, memory_order_relaxed);
                    if (~hi) atomic_fetch_or_explicit(&sub_bits[slot + 3u], ~hi, memory_order_relaxed);
                }
            }
        } else if (active) {
            const uint slot = (tile.bucket * MA_RADIX_BUCKETS + d) * 4u;
            if (lo) atomic_fetch_or_explicit(&sub_bits[slot + 0u], lo, memory_order_relaxed);
            if (~lo) atomic_fetch_or_explicit(&sub_bits[slot + 2u], ~lo, memory_order_relaxed);
            if (sizeof(K) == 8) {
                if (hi) atomic_fetch_or_explicit(&sub_bits[slot + 1u], hi, memory_order_relaxed);
                if (~hi) atomic_fetch_or_explicit(&sub_bits[slot + 3u], ~hi, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    const uint excl = simd_prefix_exclusive_sum(c);
    if (lane == MA_GPU_SIMD_WIDTH - 1u) simd_totals[group] = ushort(excl + c);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gbase = 0u;
    for (ushort g = 0u; g < group; ++g) gbase += uint(simd_totals[g]);
    const uint sub_begin = tile.base + gbase + excl;

    const uint slot_idx = tile.bucket * MA_RADIX_BUCKETS + tid;
    bool is_const = false;
    if (c != 0u) {
        const uint s = slot_idx * 4u;
        const uint ol = atomic_load_explicit(&sub_bits[s + 0u], memory_order_relaxed);
        const uint nl = atomic_load_explicit(&sub_bits[s + 2u], memory_order_relaxed);
        const uint oh = (sizeof(K) == 8) ? atomic_load_explicit(&sub_bits[s + 1u], memory_order_relaxed) : 0u;
        const uint nh = (sizeof(K) == 8) ? atomic_load_explicit(&sub_bits[s + 3u], memory_order_relaxed) : 0u;
        is_const = ((ol & nl) | (oh & nh)) == 0u;
        if (is_const) {
            ma_msd_emit_copy_chunks(sub_begin, c, MA_MSD_TASK_SRC_B, ind_args, p.max_copy, work_copy, p.max_huge,
                                    work_huge);
        }
    }
    const uint lane_mask = lane == 0u ? 0u : ((1u << lane) - 1u);
    const bool want_256 = (c != 0u) && !is_const && (c <= 256u);
    const bool want_1k = (c > 256u) && !is_const && (c <= 1024u);
    const bool want_mid = (c > 1024u) && !is_const;
    const MAMsdTask base_task{sub_begin, c, MA_MSD_TASK_SRC_B, 0u};
    const MAMsdTask mid_task{sub_begin, c, MA_MSD_TASK_SRC_B, slot_idx};
    ma_msd_emit_simd(want_256, base_task, &ind_args[MA_MSD_IND_256], p.max_256, work_256, ind_args, p.max_huge,
                     work_huge, lane, lane_mask);
    ma_msd_emit_simd(want_1k, base_task, &ind_args[MA_MSD_IND_1K], p.max_1k, work_1k, ind_args, p.max_huge,
                     work_huge, lane, lane_mask);
    ma_msd_emit_simd(want_mid, mid_task, &ind_args[MA_MSD_IND_MID], p.max_mid, work_mid, ind_args, p.max_huge,
                     work_huge, lane, lane_mask);
    return sub_begin;
}

template <typename K, typename Vin>
static inline void ma_msd_single_tg_scatter(MAMsdTile tile, K flip_mask, uint shift, device const K* keys_a,
                                            device const Vin* vals_a, device K* keys_b, device Vin* vals_b,
                                            threadgroup atomic_uint* bucket_base,
                                            threadgroup uchar (*gc)[MA_GPU_SIMD_GROUPS * MA_RADIX_BUCKETS],
                                            threadgroup ushort* round_offset, threadgroup ushort* simd_totals,
                                            threadgroup uchar* stage_digit, threadgroup uchar* stage_buf, uint tid,
                                            ushort lane, ushort group) {
    for (uint g = 0; g < MA_GPU_SIMD_GROUPS; ++g) {
        gc[0][g * MA_RADIX_BUCKETS + tid] = 0;
        gc[1][g * MA_RADIX_BUCKETS + tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane_mask = lane == 0u ? 0u : ((1u << lane) - 1u);
    for (uint rel_batch = 0u; rel_batch < tile.count; rel_batch += MA_RADIX_BATCH_SIZE) {
        const uint batch_active = min(MA_RADIX_BATCH_SIZE, tile.count - rel_batch);
        const uint sub_rounds = (batch_active + MA_GPU_THREADS - 1u) / MA_GPU_THREADS;

        K key_r[MA_RADIX_BATCH_ROUNDS];
        Vin val_r[MA_RADIX_BATCH_ROUNDS];
        uchar dig_r[MA_RADIX_BATCH_ROUNDS];
        ushort rank_r[MA_RADIX_BATCH_ROUNDS];
        ushort running_total = 0;

        for (uint r = 0u; r < sub_rounds; ++r) {
            const uint cur = r & 1u;
            const uint prev = cur ^ 1u;
            const uint local_off = r * MA_GPU_THREADS + tid;
            const bool active = local_off < batch_active;
            const ulong src_idx = ulong(tile.base) + ulong(rel_batch + local_off);
            const K key = active ? keys_a[src_idx] : K(0);
            const Vin val = active ? vals_a[src_idx] : Vin(0);
            const uint digit = active ? uint(((key ^ flip_mask) >> shift) & K(255u)) : 0u;
            key_r[r] = key;
            val_r[r] = val;
            dig_r[r] = uchar(digit);

            uint same = uint(ulong(simd_ballot(active)));
            for (uint bit = 0u; bit < 8u; ++bit) {
                const bool set = ((digit >> bit) & 1u) != 0u;
                const uint vote = uint(ulong(simd_ballot(set)));
                same &= set ? vote : ~vote;
            }
            const ushort rank_in_simd = ushort(popcount(same & lane_mask));
            if (active && rank_in_simd == 0u)
                gc[cur][group * MA_RADIX_BUCKETS + digit] = uchar(popcount(same));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ushort sub_total = 0;
            for (uint g = 0u; g < MA_GPU_SIMD_GROUPS; ++g) {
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
        if (lane == MA_GPU_SIMD_WIDTH - 1u) simd_totals[group] = simd_excl + running_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ushort group_base = 0;
        for (ushort g = 0u; g < group; ++g) group_base += simd_totals[g];
        round_offset[tid] = group_base + simd_excl;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ushort lpos_r[MA_RADIX_BATCH_ROUNDS];
        for (uint r = 0u; r < sub_rounds; ++r) {
            const uint off = r * MA_GPU_THREADS + tid;
            if (off < batch_active) {
                const uint d = uint(dig_r[r]);
                const ushort lp = round_offset[d] + rank_r[r];
                lpos_r[r] = lp;
                stage_digit[lp] = uchar(d);
            }
        }

        if (sizeof(K) + sizeof(Vin) <= 8) {
            threadgroup K* stage_keys = (threadgroup K*)stage_buf;
            threadgroup Vin* stage_vals = (threadgroup Vin*)(stage_buf + MA_RADIX_BATCH_SIZE * sizeof(K));
            for (uint r = 0u; r < sub_rounds; ++r) {
                if (r * MA_GPU_THREADS + tid < batch_active) {
                    const ushort lp = lpos_r[r];
                    stage_keys[lp] = key_r[r];
                    stage_vals[lp] = val_r[r];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0u; r < sub_rounds; ++r) {
                const uint pos = r * MA_GPU_THREADS + tid;
                if (pos < batch_active) {
                    const uint d = uint(stage_digit[pos]);
                    const uint bbase = atomic_load_explicit(&bucket_base[d], memory_order_relaxed);
                    const ulong dst = ulong(bbase) + ulong(pos - uint(round_offset[d]));
                    keys_b[dst] = stage_keys[pos];
                    vals_b[dst] = stage_vals[pos];
                }
            }
        } else {
            threadgroup K* stage_keys = (threadgroup K*)stage_buf;
            for (uint r = 0u; r < sub_rounds; ++r)
                if (r * MA_GPU_THREADS + tid < batch_active) stage_keys[lpos_r[r]] = key_r[r];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint dst_r[MA_RADIX_BATCH_ROUNDS];
            for (uint r = 0u; r < sub_rounds; ++r) {
                const uint pos = r * MA_GPU_THREADS + tid;
                if (pos < batch_active) {
                    const uint d = uint(stage_digit[pos]);
                    const uint bbase = atomic_load_explicit(&bucket_base[d], memory_order_relaxed);
                    const uint dst = bbase + (pos - uint(round_offset[d]));
                    dst_r[r] = dst;
                    keys_b[ulong(dst)] = stage_keys[pos];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup Vin* stage_vals = (threadgroup Vin*)stage_buf;
            for (uint r = 0u; r < sub_rounds; ++r)
                if (r * MA_GPU_THREADS + tid < batch_active) stage_vals[lpos_r[r]] = val_r[r];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0u; r < sub_rounds; ++r) {
                const uint pos = r * MA_GPU_THREADS + tid;
                if (pos < batch_active) vals_b[ulong(dst_r[r])] = stage_vals[pos];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint prev_b = atomic_load_explicit(&bucket_base[tid], memory_order_relaxed);
        atomic_store_explicit(&bucket_base[tid], prev_b + uint(running_total), memory_order_relaxed);
    }
}

template <typename K>
static inline void ma_msd_single_tg_scatter_v16(MAMsdTile tile, K flip_mask, uint shift, device const K* keys_a,
                                                device const ulong2* vals_a, device K* keys_b, device ulong2* vals_b,
                                                threadgroup atomic_uint* bucket_base,
                                                threadgroup uchar (*gc)[MA_GPU_SIMD_GROUPS * MA_RADIX_BUCKETS],
                                                threadgroup ushort* round_offset, threadgroup ushort* simd_totals,
                                                threadgroup uchar* stage_digit, threadgroup uchar* stage_buf, uint tid,
                                                ushort lane, ushort group) {
    for (uint g = 0; g < MA_GPU_SIMD_GROUPS; ++g) {
        gc[0][g * MA_RADIX_BUCKETS + tid] = 0;
        gc[1][g * MA_RADIX_BUCKETS + tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane_mask = lane == 0u ? 0u : ((1u << lane) - 1u);
    for (uint rel_batch = 0u; rel_batch < tile.count; rel_batch += MA_RADIX_BATCH_SIZE) {
        const uint batch_active = min(MA_RADIX_BATCH_SIZE, tile.count - rel_batch);
        const uint sub_rounds = (batch_active + MA_GPU_THREADS - 1u) / MA_GPU_THREADS;

        K key_r[MA_RADIX_BATCH_ROUNDS];
        ulong2 val_r[MA_RADIX_BATCH_ROUNDS];
        uchar dig_r[MA_RADIX_BATCH_ROUNDS];
        ushort rank_r[MA_RADIX_BATCH_ROUNDS];
        ushort running_total = 0;

        for (uint r = 0u; r < sub_rounds; ++r) {
            const uint cur = r & 1u;
            const uint prev = cur ^ 1u;
            const uint local_off = r * MA_GPU_THREADS + tid;
            const bool active = local_off < batch_active;
            const ulong src_idx = ulong(tile.base) + ulong(rel_batch + local_off);
            const K key = active ? keys_a[src_idx] : K(0);
            const ulong2 val = active ? vals_a[src_idx] : ulong2(0ul);
            const uint digit = active ? uint(((key ^ flip_mask) >> shift) & K(255u)) : 0u;
            key_r[r] = key;
            val_r[r] = val;
            dig_r[r] = uchar(digit);

            uint same = uint(ulong(simd_ballot(active)));
            for (uint bit = 0u; bit < 8u; ++bit) {
                const bool set = ((digit >> bit) & 1u) != 0u;
                const uint vote = uint(ulong(simd_ballot(set)));
                same &= set ? vote : ~vote;
            }
            const ushort rank_in_simd = ushort(popcount(same & lane_mask));
            if (active && rank_in_simd == 0u)
                gc[cur][group * MA_RADIX_BUCKETS + digit] = uchar(popcount(same));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ushort sub_total = 0;
            for (uint g = 0u; g < MA_GPU_SIMD_GROUPS; ++g) {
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
        if (lane == MA_GPU_SIMD_WIDTH - 1u) simd_totals[group] = simd_excl + running_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ushort group_base = 0;
        for (ushort g = 0u; g < group; ++g) group_base += simd_totals[g];
        round_offset[tid] = group_base + simd_excl;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ushort lpos_r[MA_RADIX_BATCH_ROUNDS];
        for (uint r = 0u; r < sub_rounds; ++r) {
            const uint off = r * MA_GPU_THREADS + tid;
            if (off < batch_active) {
                const uint d = uint(dig_r[r]);
                const ushort lp = round_offset[d] + rank_r[r];
                lpos_r[r] = lp;
                stage_digit[lp] = uchar(d);
            }
        }

        threadgroup K* stage_keys = (threadgroup K*)stage_buf;
        for (uint r = 0u; r < sub_rounds; ++r)
            if (r * MA_GPU_THREADS + tid < batch_active) stage_keys[lpos_r[r]] = key_r[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint dst_r[MA_RADIX_BATCH_ROUNDS];
        for (uint r = 0u; r < sub_rounds; ++r) {
            const uint pos = r * MA_GPU_THREADS + tid;
            if (pos < batch_active) {
                const uint d = uint(stage_digit[pos]);
                const uint bbase = atomic_load_explicit(&bucket_base[d], memory_order_relaxed);
                const uint dst = bbase + (pos - uint(round_offset[d]));
                dst_r[r] = dst;
                keys_b[ulong(dst)] = stage_keys[pos];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup ulong* stage_half = (threadgroup ulong*)stage_buf;
        for (uint r = 0u; r < sub_rounds; ++r)
            if (r * MA_GPU_THREADS + tid < batch_active) stage_half[lpos_r[r]] = val_r[r].x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ulong sx_r[MA_RADIX_BATCH_ROUNDS];
        for (uint r = 0u; r < sub_rounds; ++r) {
            const uint pos = r * MA_GPU_THREADS + tid;
            if (pos < batch_active) sx_r[r] = stage_half[pos];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < sub_rounds; ++r)
            if (r * MA_GPU_THREADS + tid < batch_active) stage_half[lpos_r[r]] = val_r[r].y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < sub_rounds; ++r) {
            const uint pos = r * MA_GPU_THREADS + tid;
            if (pos < batch_active) vals_b[ulong(dst_r[r])] = ulong2(sx_r[r], stage_half[pos]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint prev_b = atomic_load_explicit(&bucket_base[tid], memory_order_relaxed);
        atomic_store_explicit(&bucket_base[tid], prev_b + uint(running_total), memory_order_relaxed);
    }
}

#define MA_MSD_SINGLE_TG_MEM                                                                                   \
    threadgroup atomic_uint bucket_base[MA_RADIX_BUCKETS];                                                     \
    threadgroup uchar gc[2][MA_GPU_SIMD_GROUPS * MA_RADIX_BUCKETS];                                            \
    threadgroup ushort round_offset[MA_RADIX_BUCKETS];                                                         \
    threadgroup ushort simd_totals[MA_GPU_SIMD_GROUPS];                                                        \
    threadgroup uchar stage_digit[MA_RADIX_BATCH_SIZE];                                                        \
    alignas(16) threadgroup uchar stage_buf[8192];

#define MA_MSD_L2_SINGLE_TG(NAME, KEY, VALUE)                                                                  \
    kernel void NAME(constant MAMsdParams& p [[buffer(0)]], device const KEY* keys_a [[buffer(1)]],            \
                     device const VALUE* vals_a [[buffer(2)]], device const MAMsdTile* tiles [[buffer(3)]],    \
                     device atomic_uint* sub_bits [[buffer(4)]], device KEY* keys_b [[buffer(5)]],             \
                     device VALUE* vals_b [[buffer(6)]], device atomic_uint* ind_args [[buffer(7)]],           \
                     device MAMsdTask* work_copy [[buffer(8)]], device MAMsdTask* work_256 [[buffer(9)]],      \
                     device MAMsdTask* work_1k [[buffer(10)]], device MAMsdTask* work_mid [[buffer(11)]],      \
                     device MAMsdTask* work_huge [[buffer(12)]], uint gid [[threadgroup_position_in_grid]],    \
                     uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],      \
                     ushort group [[simdgroup_index_in_threadgroup]]) {                                        \
        MA_MSD_SINGLE_TG_MEM                                                                                   \
        if (gid >= p.tile_count) return;                                                                       \
        const MAMsdTile tile = tiles[gid];                                                                     \
        const uint sub_begin = ma_msd_single_tg_prep<KEY>(                                                     \
            p, tile, keys_a, sub_bits, ind_args, work_copy, work_256, work_1k, work_mid, work_huge,            \
            bucket_base, simd_totals, tid, lane, group);                                                       \
        atomic_store_explicit(&bucket_base[tid], sub_begin, memory_order_relaxed);                             \
        ma_msd_single_tg_scatter<KEY, VALUE>(tile, KEY(p.flip_mask), p.shift, keys_a, vals_a, keys_b, vals_b,  \
                                             bucket_base, gc, round_offset, simd_totals, stage_digit,          \
                                             stage_buf, tid, lane, group);                                     \
    }
#define MA_MSD_L2_SINGLE_TG_V16(NAME, KEY)                                                                     \
    kernel void NAME(constant MAMsdParams& p [[buffer(0)]], device const KEY* keys_a [[buffer(1)]],            \
                     device const ulong2* vals_a [[buffer(2)]], device const MAMsdTile* tiles [[buffer(3)]],   \
                     device atomic_uint* sub_bits [[buffer(4)]], device KEY* keys_b [[buffer(5)]],             \
                     device ulong2* vals_b [[buffer(6)]], device atomic_uint* ind_args [[buffer(7)]],          \
                     device MAMsdTask* work_copy [[buffer(8)]], device MAMsdTask* work_256 [[buffer(9)]],      \
                     device MAMsdTask* work_1k [[buffer(10)]], device MAMsdTask* work_mid [[buffer(11)]],      \
                     device MAMsdTask* work_huge [[buffer(12)]], uint gid [[threadgroup_position_in_grid]],    \
                     uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],      \
                     ushort group [[simdgroup_index_in_threadgroup]]) {                                        \
        MA_MSD_SINGLE_TG_MEM                                                                                   \
        if (gid >= p.tile_count) return;                                                                       \
        const MAMsdTile tile = tiles[gid];                                                                     \
        const uint sub_begin = ma_msd_single_tg_prep<KEY>(                                                     \
            p, tile, keys_a, sub_bits, ind_args, work_copy, work_256, work_1k, work_mid, work_huge,            \
            bucket_base, simd_totals, tid, lane, group);                                                       \
        atomic_store_explicit(&bucket_base[tid], sub_begin, memory_order_relaxed);                             \
        ma_msd_single_tg_scatter_v16<KEY>(tile, KEY(p.flip_mask), p.shift, keys_a, vals_a, keys_b, vals_b,     \
                                          bucket_base, gc, round_offset, simd_totals, stage_digit, stage_buf,  \
                                          tid, lane, group);                                                   \
    }
MA_MSD_L2_SINGLE_TG(ma_msd_l2_single_tg_k4_v1, uint, uchar)
MA_MSD_L2_SINGLE_TG(ma_msd_l2_single_tg_k4_v2, uint, ushort)
MA_MSD_L2_SINGLE_TG(ma_msd_l2_single_tg_k4_v4, uint, uint)
MA_MSD_L2_SINGLE_TG(ma_msd_l2_single_tg_k4_v8, uint, ulong)
MA_MSD_L2_SINGLE_TG_V16(ma_msd_l2_single_tg_k4_v16, uint)
MA_MSD_L2_SINGLE_TG(ma_msd_l2_single_tg_k8_v1, ulong, uchar)
MA_MSD_L2_SINGLE_TG(ma_msd_l2_single_tg_k8_v2, ulong, ushort)
MA_MSD_L2_SINGLE_TG(ma_msd_l2_single_tg_k8_v4, ulong, uint)
MA_MSD_L2_SINGLE_TG(ma_msd_l2_single_tg_k8_v8, ulong, ulong)
MA_MSD_L2_SINGLE_TG_V16(ma_msd_l2_single_tg_k8_v16, ulong)

// ---- Pass 2b indirect mid-bucket splitter (1025..16384 rows -> B to A) -----
// Static TG memory: 8192 + 256 + 64 + 2048 + 128 + 16 + 1024 = 11,728 B plain
// (23,456 B under MTL_SHADER_VALIDATION=1 <= 32,768 B).
// Uses ushort gc[2][512] (2,048 B) because prefix sums reach 256 in 1 round!
// Runs 6-bit (<=64-way) split in 256-row rounds; 2b/4b in 1,024-row batches.

template <typename K, typename Vin>
static inline void ma_msd_split_mid_stage_1k(uint sub_rounds, uint batch_active, thread const K* key_r,
                                             thread const Vin* val_r, thread const ushort* lpos_r,
                                             threadgroup uchar* stage_digit, threadgroup uchar* stage_buf,
                                             threadgroup atomic_uint* child_base, threadgroup ushort* round_off,
                                             device K* keys_a, device Vin* vals_a, uint tid) {
    if (sizeof(K) + sizeof(Vin) <= 8) {
        threadgroup K* stage_keys = (threadgroup K*)stage_buf;
        threadgroup Vin* stage_vals = (threadgroup Vin*)(stage_buf + MA_RADIX_BATCH_SIZE * sizeof(K));
        for (uint r = 0u; r < sub_rounds; ++r) {
            if (r * MA_GPU_THREADS + tid < batch_active) {
                const ushort lp = lpos_r[r];
                stage_keys[lp] = key_r[r];
                stage_vals[lp] = val_r[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < sub_rounds; ++r) {
            const uint pos = r * MA_GPU_THREADS + tid;
            if (pos < batch_active) {
                const uint d = uint(stage_digit[pos]);
                const uint bbase = atomic_load_explicit(&child_base[d], memory_order_relaxed);
                const ulong dst = ulong(bbase) + ulong(pos - uint(round_off[d]));
                keys_a[dst] = stage_keys[pos];
                vals_a[dst] = stage_vals[pos];
            }
        }
    } else {
        threadgroup K* stage_keys = (threadgroup K*)stage_buf;
        for (uint r = 0u; r < sub_rounds; ++r)
            if (r * MA_GPU_THREADS + tid < batch_active) stage_keys[lpos_r[r]] = key_r[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint dst_r[MA_RADIX_BATCH_ROUNDS];
        for (uint r = 0u; r < sub_rounds; ++r) {
            const uint pos = r * MA_GPU_THREADS + tid;
            if (pos < batch_active) {
                const uint d = uint(stage_digit[pos]);
                const uint bbase = atomic_load_explicit(&child_base[d], memory_order_relaxed);
                const uint dst = bbase + (pos - uint(round_off[d]));
                dst_r[r] = dst;
                keys_a[ulong(dst)] = stage_keys[pos];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup Vin* stage_vals = (threadgroup Vin*)stage_buf;
        for (uint r = 0u; r < sub_rounds; ++r)
            if (r * MA_GPU_THREADS + tid < batch_active) stage_vals[lpos_r[r]] = val_r[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < sub_rounds; ++r) {
            const uint pos = r * MA_GPU_THREADS + tid;
            if (pos < batch_active) vals_a[ulong(dst_r[r])] = stage_vals[pos];
        }
    }
}

template <typename K>
static inline void ma_msd_split_mid_stage_1k_v16(uint sub_rounds, uint batch_active, thread const K* key_r,
                                                 thread const ulong2* val_r, thread const ushort* lpos_r,
                                                 threadgroup uchar* stage_digit, threadgroup uchar* stage_buf,
                                                 threadgroup atomic_uint* child_base, threadgroup ushort* round_off,
                                                 device K* keys_a, device ulong2* vals_a, uint tid) {
    threadgroup K* stage_keys = (threadgroup K*)stage_buf;
    for (uint r = 0u; r < sub_rounds; ++r)
        if (r * MA_GPU_THREADS + tid < batch_active) stage_keys[lpos_r[r]] = key_r[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint dst_r[MA_RADIX_BATCH_ROUNDS];
    for (uint r = 0u; r < sub_rounds; ++r) {
        const uint pos = r * MA_GPU_THREADS + tid;
        if (pos < batch_active) {
            const uint d = uint(stage_digit[pos]);
            const uint bbase = atomic_load_explicit(&child_base[d], memory_order_relaxed);
            const uint dst = bbase + (pos - uint(round_off[d]));
            dst_r[r] = dst;
            keys_a[ulong(dst)] = stage_keys[pos];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup ulong* stage_half = (threadgroup ulong*)stage_buf;
    for (uint r = 0u; r < sub_rounds; ++r)
        if (r * MA_GPU_THREADS + tid < batch_active) stage_half[lpos_r[r]] = val_r[r].x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong sx_r[MA_RADIX_BATCH_ROUNDS];
    for (uint r = 0u; r < sub_rounds; ++r) {
        const uint pos = r * MA_GPU_THREADS + tid;
        if (pos < batch_active) sx_r[r] = stage_half[pos];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < sub_rounds; ++r)
        if (r * MA_GPU_THREADS + tid < batch_active) stage_half[lpos_r[r]] = val_r[r].y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < sub_rounds; ++r) {
        const uint pos = r * MA_GPU_THREADS + tid;
        if (pos < batch_active) vals_a[ulong(dst_r[r])] = ulong2(sx_r[r], stage_half[pos]);
    }
}

template <typename K, typename Vin, bool IS_V16>
static inline void ma_msd_split_mid_impl(constant MAMsdParams& p, device const K* keys_b, device const Vin* vals_b,
                                         device const uint4* sub_bits, device const MAMsdTask* work_mid,
                                         device K* keys_a, device Vin* vals_a, device atomic_uint* ind_args,
                                         device MAMsdTask* work_copy, device MAMsdTask* work_256,
                                         device MAMsdTask* work_1k, device MAMsdTask* work_huge,
                                         threadgroup uchar* stage_buf, threadgroup atomic_uint* child_base,
                                         threadgroup uint* tg_diff, threadgroup ushort (*gc)[512],
                                         threadgroup ushort* round_off, threadgroup ushort* simd_tot,
                                         threadgroup uchar* stage_digit, uint gid, uint tid, ushort lane,
                                         ushort group) {
    if (gid >= p.max_mid) return;
    const MAMsdTask task = work_mid[gid];
    if (task.count == 0u) return;

    const uint4 sb = sub_bits[task.reserved];
    const uint diff_lo = sb.x & sb.z;
    const uint diff_hi = (sizeof(K) == 8) ? (sb.y & sb.w) : 0u;
    if ((diff_lo | diff_hi) == 0u) {
        if (tid == 0u) ma_msd_push_huge(task, ind_args, p.max_huge, work_huge);
        return;
    }
    const uint top_bit = (diff_hi != 0u) ? (63u - uint(clz(diff_hi))) : (31u - uint(clz(diff_lo)));
    const uint want_bits = (task.count <= 3072u) ? 2u : ((task.count <= 12288u) ? 4u : 6u);
    const uint actual_bits = min(want_bits, top_bit + 1u);
    const uint split_shift = top_bit + 1u - actual_bits;
    const uint num_ways = 1u << actual_bits;
    const uint way_mask = num_ways - 1u;
    const K flip = K(p.flip_mask);

    // Phase A: count children & detect constant children (all keys equal) inside stage_buf.
    threadgroup K* stage_ref = (threadgroup K*)stage_buf;                 // <= 8 * 64 * 8 = 4,096 B
    threadgroup uchar* stage_st = (threadgroup uchar*)(stage_buf + 4096); // 8 * 64 = 512 B
    if (tid < 64u) atomic_store_explicit(&child_base[tid], 0u, memory_order_relaxed);
    stage_st[tid] = 0u;
    stage_st[tid + MA_GPU_THREADS] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint round_start = 0u; round_start < task.count; round_start += MA_GPU_THREADS) {
        const uint off = round_start + tid;
        const bool active = off < task.count;
        const K raw = active ? keys_b[ulong(task.base) + ulong(off)] : K(0);
        const uint w = active ? uint(((raw ^ flip) >> split_shift) & K(way_mask)) : 0u;
        uint same = uint(ulong(simd_ballot(active)));
        for (uint bit = 0u; bit < actual_bits; ++bit) {
            const bool set = ((w >> bit) & 1u) != 0u;
            const uint vote = uint(ulong(simd_ballot(set)));
            same &= set ? vote : ~vote;
        }
        const ushort leader = ushort(ctz(same != 0u ? same : 1u));
        const uint lo = uint(raw);
        const uint rlo = simd_shuffle(lo, leader);
        const uint hi = (sizeof(K) == 8) ? uint(ulong(raw) >> 32) : 0u;
        const uint rhi = (sizeof(K) == 8) ? simd_shuffle(hi, leader) : 0u;
        const bool neq = active && (lo != rlo || hi != rhi);
        const uint neq_mask = uint(ulong(simd_ballot(neq)));
        if (active && lane == leader) {
            atomic_fetch_add_explicit(&child_base[w], uint(popcount(same)), memory_order_relaxed);
            const uint idx = uint(group) * 64u + w;
            const bool any_diff = (neq_mask & same) != 0u;
            const uchar st = stage_st[idx];
            if (st == 0u) {
                stage_ref[idx] = raw;
                stage_st[idx] = any_diff ? 2u : 1u;
            } else if (st == 1u && (any_diff || stage_ref[idx] != raw)) {
                stage_st[idx] = 2u;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint child_cnt = (tid < num_ways) ? atomic_load_explicit(&child_base[tid], memory_order_relaxed) : 0u;
    bool child_const = false;
    if (tid < num_ways && child_cnt != 0u) {
        K ref = K(0);
        uchar merged = 0u;
        for (uint g = 0u; g < MA_GPU_SIMD_GROUPS; ++g) {
            const uchar st = stage_st[g * 64u + tid];
            if (st == 0u) continue;
            if (st == 2u) {
                merged = 2u;
                break;
            }
            const K kr = stage_ref[g * 64u + tid];
            if (merged == 0u) {
                ref = kr;
                merged = 1u;
            } else if (kr != ref) {
                merged = 2u;
                break;
            }
        }
        child_const = (merged == 1u);
    }

    const uint excl = simd_prefix_exclusive_sum(child_cnt);
    if (lane == MA_GPU_SIMD_WIDTH - 1u) simd_tot[group] = ushort(excl + child_cnt);

    const uint my_nc = (tid < num_ways && child_cnt != 0u && child_const)
                           ? ((child_cnt + MA_RADIX_TILE - 1u) / MA_RADIX_TILE)
                           : 0u;
    const uint my_n256 = (tid < num_ways && child_cnt != 0u && !child_const && child_cnt <= 256u) ? 1u : 0u;
    const uint my_n1k = (tid < num_ways && child_cnt > 256u && !child_const && child_cnt <= 1024u) ? 1u : 0u;
    const uint my_nh = (tid < num_ways && child_cnt > 1024u && !child_const) ? 1u : 0u;

    const uint ex_nc = simd_prefix_exclusive_sum(my_nc);
    const uint ex_256 = simd_prefix_exclusive_sum(my_n256);
    const uint ex_1k = simd_prefix_exclusive_sum(my_n1k);
    const uint ex_nh = simd_prefix_exclusive_sum(my_nh);
    if (lane == MA_GPU_SIMD_WIDTH - 1u && group < 2u) {
        tg_diff[group * 4u + 0u] = ex_nc + my_nc;
        tg_diff[group * 4u + 1u] = ex_256 + my_n256;
        tg_diff[group * 4u + 2u] = ex_1k + my_n1k;
        tg_diff[group * 4u + 3u] = ex_nh + my_nh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint my_begin = task.base + ((group == 1u) ? uint(simd_tot[0]) : 0u) + excl;
    if (tid < num_ways) atomic_store_explicit(&child_base[tid], my_begin, memory_order_relaxed);

    const uint tot_nc = tg_diff[0] + tg_diff[4];
    const uint tot_256 = tg_diff[1] + tg_diff[5];
    const uint tot_1k = tg_diff[2] + tg_diff[6];
    const uint tot_nh = tg_diff[3] + tg_diff[7];
    const uint off_nc = ((group == 1u) ? tg_diff[0] : 0u) + ex_nc;
    const uint off_256 = ((group == 1u) ? tg_diff[1] : 0u) + ex_256;
    const uint off_1k = ((group == 1u) ? tg_diff[2] : 0u) + ex_1k;
    const uint off_nh = ((group == 1u) ? tg_diff[3] : 0u) + ex_nh;

    // Atomically reserve all child slots before scattering; if >1 child exceeds
    // 1024 or any task ring overflows, route the single parent task to work_huge
    // (proving huge_cnt <= 65,536 across all L2 sub-buckets!).
    if (tid == 0u) {
        uint abort_flag = (tot_nh > 1u) ? 1u : 0u;
        uint cb = 0xffffffffu, b2 = 0xffffffffu, b1 = 0xffffffffu, hb = 0xffffffffu;
        if (!abort_flag) {
            if (tot_nc != 0u) {
                cb = ma_msd_claim_slots(&ind_args[MA_MSD_IND_COPY], tot_nc, p.max_copy);
                if (cb == 0xffffffffu) abort_flag = 1u;
            }
            if (!abort_flag && tot_256 != 0u) {
                b2 = ma_msd_claim_slots(&ind_args[MA_MSD_IND_256], tot_256, p.max_256);
                if (b2 == 0xffffffffu) abort_flag = 1u;
            }
            if (!abort_flag && tot_1k != 0u) {
                b1 = ma_msd_claim_slots(&ind_args[MA_MSD_IND_1K], tot_1k, p.max_1k);
                if (b1 == 0xffffffffu) abort_flag = 1u;
            }
            if (!abort_flag && tot_nh != 0u) {
                hb = atomic_fetch_add_explicit(&ind_args[MA_MSD_IND_HUGE], tot_nh, memory_order_relaxed);
            }
        }
        tg_diff[8] = abort_flag;
        tg_diff[9] = cb;
        tg_diff[10] = b2;
        tg_diff[11] = b1;
        tg_diff[12] = hb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_diff[8] != 0u) {
        const uint cb = tg_diff[9];
        const uint b2 = tg_diff[10];
        if (tot_nc != 0u && cb != 0xffffffffu) {
            for (uint i = tid; i < tot_nc; i += MA_GPU_THREADS) work_copy[cb + i] = MAMsdTask{0u, 0u, 0u, 0u};
        }
        if (tot_256 != 0u && b2 != 0xffffffffu) {
            for (uint i = tid; i < tot_256; i += MA_GPU_THREADS) work_256[b2 + i] = MAMsdTask{0u, 0u, 0u, 0u};
        }
        if (tid == 0u) ma_msd_push_huge(task, ind_args, p.max_huge, work_huge);
        return;
    }

    if (tid < num_ways && child_cnt != 0u) {
        if (child_const) {
            const uint dst_c = tg_diff[9] + off_nc;
            for (uint k = 0u; k < my_nc; ++k) {
                const uint off = k * MA_RADIX_TILE;
                work_copy[dst_c + k] = MAMsdTask{my_begin + off, min(MA_RADIX_TILE, child_cnt - off), 0u, 0u};
            }
        } else if (child_cnt <= 256u) {
            work_256[tg_diff[10] + off_256] = MAMsdTask{my_begin, child_cnt, 0u, 0u};
        } else if (child_cnt <= 1024u) {
            work_1k[tg_diff[11] + off_1k] = MAMsdTask{my_begin, child_cnt, 0u, 0u};
        } else {
            const uint h = tg_diff[12] + off_nh;
            if (h < p.max_huge) work_huge[h] = MAMsdTask{my_begin, child_cnt, 0u, 0u};
        }
    }

    // Clear both ushort gc[2][512] banks before Phase B scatter.
    gc[0][tid] = 0;
    gc[0][tid + MA_GPU_THREADS] = 0;
    gc[1][tid] = 0;
    gc[1][tid + MA_GPU_THREADS] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane_mask = lane == 0u ? 0u : ((1u << lane) - 1u);

    if (actual_bits > 4u) {
        // 6-bit (<= 64-way) split in 256-row rounds; keys + vals (even V=16) fit in 6,144 <= 8,192 B.
        threadgroup K* stage_keys = (threadgroup K*)stage_buf;
        threadgroup Vin* stage_vals = (threadgroup Vin*)(stage_buf + MA_GPU_THREADS * sizeof(K));
        uint rnd = 0u;
        for (uint round_start = 0u; round_start < task.count; round_start += MA_GPU_THREADS, ++rnd) {
            const uint cur = rnd & 1u;
            const uint prev = cur ^ 1u;
            const uint r_active = min(MA_GPU_THREADS, task.count - round_start);
            const bool active = tid < r_active;
            const ulong src_idx = ulong(task.base) + ulong(round_start + tid);
            const K key = active ? keys_b[src_idx] : K(0);
            const Vin val = active ? vals_b[src_idx] : Vin(0);
            const uint w = active ? uint(((key ^ flip) >> split_shift) & K(way_mask)) : 0u;

            uint same = uint(ulong(simd_ballot(active)));
            for (uint bit = 0u; bit < actual_bits; ++bit) {
                const bool set = ((w >> bit) & 1u) != 0u;
                const uint vote = uint(ulong(simd_ballot(set)));
                same &= set ? vote : ~vote;
            }
            const ushort rank_in_simd = ushort(popcount(same & lane_mask));
            if (active && rank_in_simd == 0u) gc[cur][uint(group) * 64u + w] = ushort(popcount(same));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ushort sub_total = 0;
            if (tid < num_ways) {
                for (uint g = 0u; g < MA_GPU_SIMD_GROUPS; ++g) {
                    const ushort c = gc[cur][g * 64u + tid];
                    gc[cur][g * 64u + tid] = sub_total;
                    sub_total += c;
                }
            }
            gc[prev][tid] = 0;
            gc[prev][tid + MA_GPU_THREADS] = 0;
            const uint r_excl = simd_prefix_exclusive_sum(uint(sub_total));
            if (lane == MA_GPU_SIMD_WIDTH - 1u) simd_tot[group] = ushort(r_excl + uint(sub_total));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < num_ways) round_off[tid] = ushort(((group == 1u) ? uint(simd_tot[0]) : 0u) + r_excl);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active) {
                const ushort lp = round_off[w] + gc[cur][uint(group) * 64u + w] + rank_in_simd;
                stage_digit[lp] = uchar(w);
                stage_keys[lp] = key;
                stage_vals[lp] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active) {
                const uint d = uint(stage_digit[tid]);
                const uint bbase = atomic_load_explicit(&child_base[d], memory_order_relaxed);
                const ulong dst = ulong(bbase) + ulong(tid - uint(round_off[d]));
                keys_a[dst] = stage_keys[tid];
                vals_a[dst] = stage_vals[tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < num_ways) {
                const uint prev_b = atomic_load_explicit(&child_base[tid], memory_order_relaxed);
                atomic_store_explicit(&child_base[tid], prev_b + uint(sub_total), memory_order_relaxed);
            }
        }
    } else {
        // 1..4-bit (<= 16-way) split in 1,024-row coalesced batches.
        for (uint rel_batch = 0u; rel_batch < task.count; rel_batch += MA_RADIX_BATCH_SIZE) {
            const uint batch_active = min(MA_RADIX_BATCH_SIZE, task.count - rel_batch);
            const uint sub_rounds = (batch_active + MA_GPU_THREADS - 1u) / MA_GPU_THREADS;

            K key_r[MA_RADIX_BATCH_ROUNDS];
            Vin val_r[MA_RADIX_BATCH_ROUNDS];
            uchar dig_r[MA_RADIX_BATCH_ROUNDS];
            ushort rank_r[MA_RADIX_BATCH_ROUNDS];
            ushort running_total = 0;

            for (uint r = 0u; r < sub_rounds; ++r) {
                const uint cur = r & 1u;
                const uint prev = cur ^ 1u;
                const uint local_off = r * MA_GPU_THREADS + tid;
                const bool active = local_off < batch_active;
                const ulong src_idx = ulong(task.base) + ulong(rel_batch + local_off);
                const K key = active ? keys_b[src_idx] : K(0);
                const Vin val = active ? vals_b[src_idx] : Vin(0);
                const uint w = active ? uint(((key ^ flip) >> split_shift) & K(way_mask)) : 0u;
                key_r[r] = key;
                val_r[r] = val;
                dig_r[r] = uchar(w);

                uint same = uint(ulong(simd_ballot(active)));
                for (uint bit = 0u; bit < actual_bits; ++bit) {
                    const bool set = ((w >> bit) & 1u) != 0u;
                    const uint vote = uint(ulong(simd_ballot(set)));
                    same &= set ? vote : ~vote;
                }
                const ushort rank_in_simd = ushort(popcount(same & lane_mask));
                if (active && rank_in_simd == 0u) gc[cur][uint(group) * 64u + w] = ushort(popcount(same));
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid < num_ways) {
                    ushort sub_total = 0;
                    for (uint g = 0u; g < MA_GPU_SIMD_GROUPS; ++g) {
                        const ushort c = gc[cur][g * 64u + tid];
                        gc[cur][g * 64u + tid] = sub_total;
                        sub_total += c;
                    }
                    round_off[tid] = running_total;
                    running_total += sub_total;
                }
                gc[prev][tid] = 0;
                gc[prev][tid + MA_GPU_THREADS] = 0;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (active) {
                    rank_r[r] = round_off[w] + gc[cur][uint(group) * 64u + w] + rank_in_simd;
                }
            }

            // Ensure all SIMD groups finish reading round_off[w] on the final sub-round
            // before SIMD group 0 overwrites round_off[0..num_ways-1].
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // num_ways <= 16: fits inside SIMD group 0.
            const uint b_excl = simd_prefix_exclusive_sum(uint(running_total));
            if (tid < num_ways) round_off[tid] = ushort(b_excl);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ushort lpos_r[MA_RADIX_BATCH_ROUNDS];
            for (uint r = 0u; r < sub_rounds; ++r) {
                const uint off = r * MA_GPU_THREADS + tid;
                if (off < batch_active) {
                    const uint d = uint(dig_r[r]);
                    const ushort lp = round_off[d] + rank_r[r];
                    lpos_r[r] = lp;
                    stage_digit[lp] = uchar(d);
                }
            }

            if (IS_V16) {
                ma_msd_split_mid_stage_1k_v16<K>(sub_rounds, batch_active, key_r,
                                                 (thread const ulong2*)val_r, lpos_r, stage_digit, stage_buf,
                                                 child_base, round_off, keys_a, (device ulong2*)vals_a, tid);
            } else {
                ma_msd_split_mid_stage_1k<K, Vin>(sub_rounds, batch_active, key_r, val_r, lpos_r, stage_digit,
                                                  stage_buf, child_base, round_off, keys_a, vals_a, tid);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < num_ways) {
                const uint prev_b = atomic_load_explicit(&child_base[tid], memory_order_relaxed);
                atomic_store_explicit(&child_base[tid], prev_b + uint(running_total), memory_order_relaxed);
            }
        }
    }
}

#define MA_MSD_SPLIT_MID_TG                                                                                    \
    alignas(16) threadgroup uchar stage_buf[8192];                                                             \
    threadgroup atomic_uint child_base[64];                                                                    \
    threadgroup uint tg_diff[16];                                                                              \
    threadgroup ushort gc[2][512];                                                                             \
    threadgroup ushort round_off[64];                                                                          \
    threadgroup ushort simd_tot[MA_GPU_SIMD_GROUPS];                                                           \
    threadgroup uchar stage_digit[MA_RADIX_BATCH_SIZE];

#define MA_MSD_SPLIT_MID(NAME, KEY, VALUE, IS_V16)                                                             \
    kernel void NAME(constant MAMsdParams& p [[buffer(0)]], device const KEY* keys_b [[buffer(1)]],            \
                     device const VALUE* vals_b [[buffer(2)]], device const uint4* sub_bits [[buffer(3)]],     \
                     device const MAMsdTask* work_mid [[buffer(4)]], device KEY* keys_a [[buffer(5)]],         \
                     device VALUE* vals_a [[buffer(6)]], device atomic_uint* ind_args [[buffer(7)]],           \
                     device MAMsdTask* work_copy [[buffer(8)]], device MAMsdTask* work_256 [[buffer(9)]],      \
                     device MAMsdTask* work_1k [[buffer(10)]], device MAMsdTask* work_huge [[buffer(11)]],     \
                     uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],      \
                     ushort lane [[thread_index_in_simdgroup]],                                                \
                     ushort group [[simdgroup_index_in_threadgroup]]) {                                        \
        MA_MSD_SPLIT_MID_TG                                                                                    \
        ma_msd_split_mid_impl<KEY, VALUE, (IS_V16)>(                                                           \
            p, keys_b, vals_b, sub_bits, work_mid, keys_a, vals_a, ind_args, work_copy, work_256, work_1k,     \
            work_huge, stage_buf, child_base, tg_diff, gc, round_off, simd_tot, stage_digit, gid, tid, lane,   \
            group);                                                                                            \
    }
MA_MSD_SPLIT_MID(ma_msd_split_mid_k4_v1, uint, uchar, false)
MA_MSD_SPLIT_MID(ma_msd_split_mid_k4_v2, uint, ushort, false)
MA_MSD_SPLIT_MID(ma_msd_split_mid_k4_v4, uint, uint, false)
MA_MSD_SPLIT_MID(ma_msd_split_mid_k4_v8, uint, ulong, false)
MA_MSD_SPLIT_MID(ma_msd_split_mid_k4_v16, uint, ulong2, true)
MA_MSD_SPLIT_MID(ma_msd_split_mid_k8_v1, ulong, uchar, false)
MA_MSD_SPLIT_MID(ma_msd_split_mid_k8_v2, ulong, ushort, false)
MA_MSD_SPLIT_MID(ma_msd_split_mid_k8_v4, ulong, uint, false)
MA_MSD_SPLIT_MID(ma_msd_split_mid_k8_v8, ulong, ulong, false)
MA_MSD_SPLIT_MID(ma_msd_split_mid_k8_v16, ulong, ulong2, true)

// ---- Pass 3 indirect in-TG 4-bit double-buffered local LSD -----------------
// Sorts (key, ushort local_idx) uniformly for all V = 1..16 (3 barriers per
// non-constant nibble; separate `pass_idx` for bank flip cur = pass_idx & 1u).
// Static TG sizes: k8_1k = 12,352 B, k4_1k = 8,256 B, k8_256 = 3,136 B, k4_256 = 2,080 B.

template <typename K, typename Vin, typename Vout, uint R>
struct MAMsdValEmit {
    static inline void run(ulong base, uint cnt, device const Vin* in_vals, device Vout* out_vals,
                           thread const ushort* idx_r, threadgroup uchar* stage_buf, uint tid) {
        threadgroup Vin* sv = (threadgroup Vin*)stage_buf;
        for (uint r = 0u; r < R; ++r) {
            const uint p = r * MA_GPU_THREADS + tid;
            if (p < cnt) sv[p] = in_vals[base + ulong(p)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < R; ++r) {
            const uint p = r * MA_GPU_THREADS + tid;
            if (p < cnt) out_vals[base + ulong(p)] = Vout(sv[idx_r[r]]);
        }
    }
};

// K=uint (stage_buf holds R*256 uints), Vin=ulong: stage two 32-bit halves.
template <uint R>
struct MAMsdValEmit<uint, ulong, ulong, R> {
    static inline void run(ulong base, uint cnt, device const ulong* in_vals, device ulong* out_vals,
                           thread const ushort* idx_r, threadgroup uchar* stage_buf, uint tid) {
        uint2 raw_r[R];
        for (uint r = 0u; r < R; ++r) {
            const uint p = r * MA_GPU_THREADS + tid;
            raw_r[r] = (p < cnt) ? as_type<uint2>(in_vals[base + ulong(p)]) : uint2(0u);
        }
        threadgroup uint* su = (threadgroup uint*)stage_buf;
        for (uint r = 0u; r < R; ++r) {
            const uint p = r * MA_GPU_THREADS + tid;
            if (p < cnt) su[p] = raw_r[r].x;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint lo_r[R];
        for (uint r = 0u; r < R; ++r) {
            const uint p = r * MA_GPU_THREADS + tid;
            if (p < cnt) lo_r[r] = su[idx_r[r]];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < R; ++r) {
            const uint p = r * MA_GPU_THREADS + tid;
            if (p < cnt) su[p] = raw_r[r].y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < R; ++r) {
            const uint p = r * MA_GPU_THREADS + tid;
            if (p < cnt) out_vals[base + ulong(p)] = as_type<ulong>(uint2(lo_r[r], su[idx_r[r]]));
        }
    }
};

// K=ulong (stage_buf holds R*256 ulongs), Vin=ulong2: stage two 64-bit halves.
template <uint R>
struct MAMsdValEmit<ulong, ulong2, ulong2, R> {
    static inline void run(ulong base, uint cnt, device const ulong2* in_vals, device ulong2* out_vals,
                           thread const ushort* idx_r, threadgroup uchar* stage_buf, uint tid) {
        ulong2 raw_r[R];
        for (uint r = 0u; r < R; ++r) {
            const uint p = r * MA_GPU_THREADS + tid;
            raw_r[r] = (p < cnt) ? in_vals[base + ulong(p)] : ulong2(0ul);
        }
        threadgroup ulong* su = (threadgroup ulong*)stage_buf;
        for (uint r = 0u; r < R; ++r) {
            const uint p = r * MA_GPU_THREADS + tid;
            if (p < cnt) su[p] = raw_r[r].x;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ulong x_r[R];
        for (uint r = 0u; r < R; ++r) {
            const uint p = r * MA_GPU_THREADS + tid;
            if (p < cnt) x_r[r] = su[idx_r[r]];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < R; ++r) {
            const uint p = r * MA_GPU_THREADS + tid;
            if (p < cnt) su[p] = raw_r[r].y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < R; ++r) {
            const uint p = r * MA_GPU_THREADS + tid;
            if (p < cnt) out_vals[base + ulong(p)] = ulong2(x_r[r], su[idx_r[r]]);
        }
    }
};

// K=uint (stage_buf holds R*256 uints), Vin=ulong2: stage four 32-bit lanes.
template <uint R>
struct MAMsdValEmit<uint, ulong2, ulong2, R> {
    static inline void run(ulong base, uint cnt, device const ulong2* in_vals, device ulong2* out_vals,
                           thread const ushort* idx_r, threadgroup uchar* stage_buf, uint tid) {
        uint4 raw_r[R];
        for (uint r = 0u; r < R; ++r) {
            const uint p = r * MA_GPU_THREADS + tid;
            raw_r[r] = (p < cnt) ? as_type<uint4>(in_vals[base + ulong(p)]) : uint4(0u);
        }
        threadgroup uint* su = (threadgroup uint*)stage_buf;
        uint q0[R], q1[R], q2[R];
        for (uint r = 0u; r < R; ++r)
            if (r * MA_GPU_THREADS + tid < cnt) su[r * MA_GPU_THREADS + tid] = raw_r[r].x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < R; ++r)
            if (r * MA_GPU_THREADS + tid < cnt) q0[r] = su[idx_r[r]];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < R; ++r)
            if (r * MA_GPU_THREADS + tid < cnt) su[r * MA_GPU_THREADS + tid] = raw_r[r].y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < R; ++r)
            if (r * MA_GPU_THREADS + tid < cnt) q1[r] = su[idx_r[r]];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < R; ++r)
            if (r * MA_GPU_THREADS + tid < cnt) su[r * MA_GPU_THREADS + tid] = raw_r[r].z;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < R; ++r)
            if (r * MA_GPU_THREADS + tid < cnt) q2[r] = su[idx_r[r]];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < R; ++r)
            if (r * MA_GPU_THREADS + tid < cnt) su[r * MA_GPU_THREADS + tid] = raw_r[r].w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < R; ++r) {
            const uint p = r * MA_GPU_THREADS + tid;
            if (p < cnt) out_vals[base + ulong(p)] = as_type<ulong2>(uint4(q0[r], q1[r], q2[r], su[idx_r[r]]));
        }
    }
};

template <typename K, typename Vin, typename Vout, uint R, uint GC_STRIDE, bool DIFF_SMALL>
static inline void ma_msd_local_impl(constant MAMsdParams& p, uint max_tasks, device const MAMsdTask* tasks,
                                     device const K* keys_a, device const Vin* vals_a, device const K* keys_b,
                                     device const Vin* vals_b, device K* out_keys, device Vout* out_vals,
                                     threadgroup uchar* stage_buf, threadgroup uint* tg_diff,
                                     threadgroup ushort* stage_idx, threadgroup ushort (*gc)[GC_STRIDE], uint gid,
                                     uint tid, ushort lane, ushort group) {
    if (gid >= max_tasks) return;
    const MAMsdTask task = tasks[gid];
    const uint cnt = task.count;
    if (cnt == 0u) return;

    const bool src_is_b = (task.flags & MA_MSD_TASK_SRC_B) != 0u;
    device const K* in_keys = src_is_b ? keys_b : keys_a;
    device const Vin* in_vals = src_is_b ? vals_b : vals_a;
    const ulong base = ulong(task.base);
    const K flip = K(p.flip_mask);

    if (R == 4u) {
        gc[0][tid] = 0;
        gc[0][tid + MA_GPU_THREADS] = 0;
        gc[1][tid] = 0;
        gc[1][tid + MA_GPU_THREADS] = 0;
    } else if (tid < GC_STRIDE) {
        gc[0][tid] = 0;
        gc[1][tid] = 0;
    }

    const uint active_rounds = (R == 4u) ? ((cnt + MA_GPU_THREADS - 1u) >> 8) : 1u;
    K key_r[R];
    ushort idx_r[R];
    uint or_lo = 0u, nand_lo = 0u;
    uint or_hi = 0u, nand_hi = 0u;
#pragma unroll
    for (uint r = 0u; r < R; ++r) {
        const uint pos = r * MA_GPU_THREADS + tid;
        const bool active = (r < active_rounds) && (pos < cnt);
        const K k = active ? in_keys[base + ulong(pos)] : K(0);
        key_r[r] = k;
        idx_r[r] = ushort(pos);
        if (active) {
            const uint lo = uint(k);
            or_lo |= lo;
            nand_lo |= ~lo;
            if (sizeof(K) == 8) {
                const uint hi = uint(ulong(k) >> 32);
                or_hi |= hi;
                nand_hi |= ~hi;
            }
        }
    }

    uint diff_lo = 0u, diff_hi = 0u;
    if (DIFF_SMALL) {
        const uint s_ol = simd_or(or_lo);
        if (lane == 0u) tg_diff[group] = s_ol;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tot_ol = 0u;
        for (uint g = 0u; g < MA_GPU_SIMD_GROUPS; ++g) tot_ol |= tg_diff[g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint s_nl = simd_or(nand_lo);
        if (lane == 0u) tg_diff[group] = s_nl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tot_nl = 0u;
        for (uint g = 0u; g < MA_GPU_SIMD_GROUPS; ++g) tot_nl |= tg_diff[g];
        diff_lo = tot_ol & tot_nl;
    } else {
        const uint s_ol = simd_or(or_lo);
        const uint s_nl = simd_or(nand_lo);
        if (lane == 0u) {
            tg_diff[group] = s_ol;
            tg_diff[MA_GPU_SIMD_GROUPS + group] = s_nl;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tot_ol = 0u, tot_nl = 0u;
        for (uint g = 0u; g < MA_GPU_SIMD_GROUPS; ++g) {
            tot_ol |= tg_diff[g];
            tot_nl |= tg_diff[MA_GPU_SIMD_GROUPS + g];
        }
        diff_lo = tot_ol & tot_nl;
        if (sizeof(K) == 8) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint s_oh = simd_or(or_hi);
            const uint s_nh = simd_or(nand_hi);
            if (lane == 0u) {
                tg_diff[group] = s_oh;
                tg_diff[MA_GPU_SIMD_GROUPS + group] = s_nh;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tot_oh = 0u, tot_nh = 0u;
            for (uint g = 0u; g < MA_GPU_SIMD_GROUPS; ++g) {
                tot_oh |= tg_diff[g];
                tot_nh |= tg_diff[MA_GPU_SIMD_GROUPS + g];
            }
            diff_hi = tot_oh & tot_nh;
        }
    }

    const uint lane_mask = lane == 0u ? 0u : ((1u << lane) - 1u);
    threadgroup K* stage_keys = (threadgroup K*)stage_buf;
    // Reuse tg_diff (>= 32 B = 16 ushorts) for per-nibble digit totals.
    threadgroup ushort* digit_tot = (threadgroup ushort*)tg_diff;
    constexpr uint DIGIT_STRIDE = R * MA_GPU_SIMD_GROUPS; // 32 for R=4, 8 for R=1
    uint pass_idx = 0u;
    const uint num_nibbles = sizeof(K) * 2u;
    for (uint n = 0u; n < num_nibbles; ++n) {
        const uint nib_diff = (n < 8u) ? ((diff_lo >> (n * 4u)) & 0xfu) : ((diff_hi >> ((n - 8u) * 4u)) & 0xfu);
        if (nib_diff == 0u) continue;
        const uint cur = pass_idx & 1u;
        const uint prev = cur ^ 1u;
        ++pass_idx;
        const uint shift = n * 4u;

        uchar dig_r[R];
        ushort rank_r[R];
#pragma unroll
        for (uint r = 0u; r < R; ++r) {
            if (r < active_rounds) {
                const uint pos = r * MA_GPU_THREADS + tid;
                const bool active = pos < cnt;
                const uint d = active ? uint(((key_r[r] ^ flip) >> shift) & K(0xfu)) : 0u;
                dig_r[r] = uchar(d);
                uint same = uint(ulong(simd_ballot(active)));
                for (uint bit = 0u; bit < 4u; ++bit) {
                    const bool set = ((d >> bit) & 1u) != 0u;
                    const uint vote = uint(ulong(simd_ballot(set)));
                    same &= set ? vote : ~vote;
                }
                const ushort r_in_simd = ushort(popcount(same & lane_mask));
                rank_r[r] = r_in_simd;
                if (active && r_in_simd == 0u)
                    gc[cur][d * DIGIT_STRIDE + (r * MA_GPU_SIMD_GROUPS + uint(group))] = ushort(popcount(same));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel SIMD-group prefix scan over all 16 digit rows (O(1), zero serial loop).
        if (R == 4u) {
            const uint d0 = uint(group) * 2u;
            const uint d1 = d0 + 1u;
            const uint c0 = uint(gc[cur][d0 * 32u + uint(lane)]);
            const uint e0 = simd_prefix_exclusive_sum(c0);
            gc[cur][d0 * 32u + uint(lane)] = ushort(e0);
            const uint c1 = uint(gc[cur][d1 * 32u + uint(lane)]);
            const uint e1 = simd_prefix_exclusive_sum(c1);
            gc[cur][d1 * 32u + uint(lane)] = ushort(e1);
            if (lane == MA_GPU_SIMD_WIDTH - 1u) {
                digit_tot[d0] = ushort(e0 + c0);
                digit_tot[d1] = ushort(e1 + c1);
            }
            gc[prev][tid] = 0;
            gc[prev][tid + MA_GPU_THREADS] = 0;
        } else {
            if (group < 4u) {
                const uint d = uint(group) * 4u + uint(lane >> 3);
                const ushort sub = lane & 7u;
                const uint c = uint(gc[cur][tid]);
                uint inc = c;
                const uint s1 = simd_shuffle_up(inc, 1);
                if (sub >= 1u) inc += s1;
                const uint s2 = simd_shuffle_up(inc, 2);
                if (sub >= 2u) inc += s2;
                const uint s4 = simd_shuffle_up(inc, 4);
                if (sub >= 4u) inc += s4;
                gc[cur][tid] = ushort(inc - c);
                if (sub == 7u) digit_tot[d] = ushort(inc);
            }
            if (tid < GC_STRIDE) gc[prev][tid] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint b_all = simd_prefix_exclusive_sum((lane < 16u) ? uint(digit_tot[lane]) : 0u);
#pragma unroll
        for (uint r = 0u; r < R; ++r) {
            if (r < active_rounds) {
                const uint pos = r * MA_GPU_THREADS + tid;
                const uint d = uint(dig_r[r]);
                const uint d_base = simd_shuffle(b_all, ushort(d));
                if (pos < cnt) {
                    const uint dst =
                        d_base + uint(gc[cur][d * DIGIT_STRIDE + (r * MA_GPU_SIMD_GROUPS + uint(group))]) +
                        uint(rank_r[r]);
                    stage_keys[dst] = key_r[r];
                    stage_idx[dst] = idx_r[r];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
        for (uint r = 0u; r < R; ++r) {
            if (r < active_rounds) {
                const uint pos = r * MA_GPU_THREADS + tid;
                if (pos < cnt) {
                    key_r[r] = stage_keys[pos];
                    idx_r[r] = stage_idx[pos];
                }
            }
        }
    }

    if ((p.flags & MA_MSD_FLAG_WRITE_KEYS) != 0u) {
#pragma unroll
        for (uint r = 0u; r < R; ++r) {
            const uint pos = r * MA_GPU_THREADS + tid;
            if (pos < cnt) out_keys[base + ulong(pos)] = key_r[r];
        }
    }
    if (pass_idx == 0u) {
#pragma unroll
        for (uint r = 0u; r < R; ++r) {
            const uint pos = r * MA_GPU_THREADS + tid;
            if (pos < cnt) out_vals[base + ulong(pos)] = Vout(in_vals[base + ulong(pos)]);
        }
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    MAMsdValEmit<K, Vin, Vout, R>::run(base, cnt, in_vals, out_vals, idx_r, stage_buf, tid);
}

#define MA_MSD_LOCAL_1K(NAME, KEY, VIN, VOUT, STAGE_BYTES)                                                     \
    kernel void NAME(constant MAMsdParams& p [[buffer(0)]], device const MAMsdTask* tasks [[buffer(1)]],       \
                     device const KEY* keys_a [[buffer(2)]], device const VIN* vals_a [[buffer(3)]],           \
                     device const KEY* keys_b [[buffer(4)]], device const VIN* vals_b [[buffer(5)]],           \
                     device KEY* out_keys [[buffer(6)]], device VOUT* out_vals [[buffer(7)]],                  \
                     uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],      \
                     ushort lane [[thread_index_in_simdgroup]],                                                \
                     ushort group [[simdgroup_index_in_threadgroup]]) {                                        \
        alignas(16) threadgroup uchar stage_buf[(STAGE_BYTES)];                                                \
        threadgroup uint tg_diff[16];                                                                          \
        threadgroup ushort stage_idx[1024];                                                                    \
        threadgroup ushort gc[2][512];                                                                         \
        ma_msd_local_impl<KEY, VIN, VOUT, 4u, 512u, false>(                                                    \
            p, p.max_1k, tasks, keys_a, vals_a, keys_b, vals_b, out_keys, out_vals, stage_buf, tg_diff,        \
            stage_idx, gc, gid, tid, lane, group);                                                             \
    }

#define MA_MSD_LOCAL_256(NAME, KEY, VIN, VOUT, STAGE_BYTES, DIFF_LEN, DIFF_SMALL)                              \
    kernel void NAME(constant MAMsdParams& p [[buffer(0)]], device const MAMsdTask* tasks [[buffer(1)]],       \
                     device const KEY* keys_a [[buffer(2)]], device const VIN* vals_a [[buffer(3)]],           \
                     device const KEY* keys_b [[buffer(4)]], device const VIN* vals_b [[buffer(5)]],           \
                     device KEY* out_keys [[buffer(6)]], device VOUT* out_vals [[buffer(7)]],                  \
                     uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],      \
                     ushort lane [[thread_index_in_simdgroup]],                                                \
                     ushort group [[simdgroup_index_in_threadgroup]]) {                                        \
        alignas(16) threadgroup uchar stage_buf[(STAGE_BYTES)];                                                \
        threadgroup uint tg_diff[(DIFF_LEN)];                                                                  \
        threadgroup ushort stage_idx[256];                                                                     \
        threadgroup ushort gc[2][128];                                                                         \
        ma_msd_local_impl<KEY, VIN, VOUT, 1u, 128u, (DIFF_SMALL)>(                                             \
            p, p.max_256, tasks, keys_a, vals_a, keys_b, vals_b, out_keys, out_vals, stage_buf, tg_diff,       \
            stage_idx, gc, gid, tid, lane, group);                                                             \
    }

// k4_1k: 8,256 B static TG; k8_1k: 12,352 B static TG.
MA_MSD_LOCAL_1K(ma_msd_local_k4_1k_v1, uint, uchar, uchar, 4096)
MA_MSD_LOCAL_1K(ma_msd_local_k4_1k_v2, uint, ushort, ushort, 4096)
MA_MSD_LOCAL_1K(ma_msd_local_k4_1k_v4, uint, uint, uint, 4096)
MA_MSD_LOCAL_1K(ma_msd_local_k4_1k_v8, uint, ulong, ulong, 4096)
MA_MSD_LOCAL_1K(ma_msd_local_k4_1k_v16, uint, ulong2, ulong2, 4096)
MA_MSD_LOCAL_1K(ma_msd_local_k4_1k_widen, uint, uint, ulong, 4096)
MA_MSD_LOCAL_1K(ma_msd_local_k8_1k_v1, ulong, uchar, uchar, 8192)
MA_MSD_LOCAL_1K(ma_msd_local_k8_1k_v2, ulong, ushort, ushort, 8192)
MA_MSD_LOCAL_1K(ma_msd_local_k8_1k_v4, ulong, uint, uint, 8192)
MA_MSD_LOCAL_1K(ma_msd_local_k8_1k_v8, ulong, ulong, ulong, 8192)
MA_MSD_LOCAL_1K(ma_msd_local_k8_1k_v16, ulong, ulong2, ulong2, 8192)
MA_MSD_LOCAL_1K(ma_msd_local_k8_1k_widen, ulong, uint, ulong, 8192)

// k4_256: 2,080 B static TG; k8_256: 3,136 B static TG.
MA_MSD_LOCAL_256(ma_msd_local_k4_256_v1, uint, uchar, uchar, 1024, 8, true)
MA_MSD_LOCAL_256(ma_msd_local_k4_256_v2, uint, ushort, ushort, 1024, 8, true)
MA_MSD_LOCAL_256(ma_msd_local_k4_256_v4, uint, uint, uint, 1024, 8, true)
MA_MSD_LOCAL_256(ma_msd_local_k4_256_v8, uint, ulong, ulong, 1024, 8, true)
MA_MSD_LOCAL_256(ma_msd_local_k4_256_v16, uint, ulong2, ulong2, 1024, 8, true)
MA_MSD_LOCAL_256(ma_msd_local_k4_256_widen, uint, uint, ulong, 1024, 8, true)
MA_MSD_LOCAL_256(ma_msd_local_k8_256_v1, ulong, uchar, uchar, 2048, 16, false)
MA_MSD_LOCAL_256(ma_msd_local_k8_256_v2, ulong, ushort, ushort, 2048, 16, false)
MA_MSD_LOCAL_256(ma_msd_local_k8_256_v4, ulong, uint, uint, 2048, 16, false)
MA_MSD_LOCAL_256(ma_msd_local_k8_256_v8, ulong, ulong, ulong, 2048, 16, false)
MA_MSD_LOCAL_256(ma_msd_local_k8_256_v16, ulong, ulong2, ulong2, 2048, 16, false)
MA_MSD_LOCAL_256(ma_msd_local_k8_256_widen, ulong, uint, ulong, 2048, 16, false)

// Pass 3 indirect coalesced copy/widen for constant sub-buckets (sub_or == sub_and).
// Static TG memory: 0 B.
#define MA_MSD_COPY_CONST(NAME, KEY, VIN, VOUT)                                                                \
    kernel void NAME(constant MAMsdParams& p [[buffer(0)]], device const MAMsdTask* tasks [[buffer(1)]],       \
                     device const KEY* keys_a [[buffer(2)]], device const VIN* vals_a [[buffer(3)]],           \
                     device const KEY* keys_b [[buffer(4)]], device const VIN* vals_b [[buffer(5)]],           \
                     device KEY* out_keys [[buffer(6)]], device VOUT* out_vals [[buffer(7)]],                  \
                     uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {    \
        if (gid >= p.max_copy) return;                                                                         \
        const MAMsdTask task = tasks[gid];                                                                     \
        if (task.count == 0u) return;                                                                          \
        const bool src_is_b = (task.flags & MA_MSD_TASK_SRC_B) != 0u;                                          \
        device const KEY* in_keys = src_is_b ? keys_b : keys_a;                                                \
        device const VIN* in_vals = src_is_b ? vals_b : vals_a;                                                \
        const bool write_keys = (p.flags & MA_MSD_FLAG_WRITE_KEYS) != 0u;                                      \
        const ulong base = ulong(task.base);                                                                   \
        for (uint off = tid; off < task.count; off += MA_GPU_THREADS) {                                        \
            const ulong idx = base + ulong(off);                                                               \
            if (write_keys) out_keys[idx] = in_keys[idx];                                                      \
            out_vals[idx] = VOUT(in_vals[idx]);                                                                \
        }                                                                                                      \
    }
MA_MSD_COPY_CONST(ma_msd_copy_const_k4_v1, uint, uchar, uchar)
MA_MSD_COPY_CONST(ma_msd_copy_const_k4_v2, uint, ushort, ushort)
MA_MSD_COPY_CONST(ma_msd_copy_const_k4_v4, uint, uint, uint)
MA_MSD_COPY_CONST(ma_msd_copy_const_k4_v8, uint, ulong, ulong)
MA_MSD_COPY_CONST(ma_msd_copy_const_k4_v16, uint, ulong2, ulong2)
MA_MSD_COPY_CONST(ma_msd_copy_const_k4_widen, uint, uint, ulong)
MA_MSD_COPY_CONST(ma_msd_copy_const_k8_v1, ulong, uchar, uchar)
MA_MSD_COPY_CONST(ma_msd_copy_const_k8_v2, ulong, ushort, ushort)
MA_MSD_COPY_CONST(ma_msd_copy_const_k8_v4, ulong, uint, uint)
MA_MSD_COPY_CONST(ma_msd_copy_const_k8_v8, ulong, ulong, ulong)
MA_MSD_COPY_CONST(ma_msd_copy_const_k8_v16, ulong, ulong2, ulong2)
MA_MSD_COPY_CONST(ma_msd_copy_const_k8_widen, ulong, uint, ulong)
