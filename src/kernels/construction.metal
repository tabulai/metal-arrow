// construction.metal - histogram, gather by unsigned indices, COO
// symmetrization, CSR checks & fused prep, segment boundaries (1-bit ballot)
// and integer/float32 segment reductions with tree256 collapse (ADR 0006).
//
// All 32 SIMD lanes stay alive before every simd_* intrinsic. Static TG memory
// is strictly <= 16,384 B on every kernel (max 12,288 B in ma_csr_prep_r8_*).
// Binding tables: ma_kernels.h.
#include "ma_msl.h"
#include "ma_kernels.h"

template <typename T>
inline void ma_tile_total(uint value, device T* totals, threadgroup uint* parts, uint tile, uint tid, ushort lane,
                          ushort group) {
    const uint part = simd_sum(value);
    if (lane == 0) parts[group] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint total = 0;
        for (uint index = 0; index < MA_GPU_SIMD_GROUPS; ++index) total += parts[index];
        totals[tile] = T(total);
    }
}
inline uint ma_tile_exclusive(uint value, threadgroup uint* parts, ushort lane, ushort group) {
    const uint excl = simd_prefix_exclusive_sum(value);
    if (lane == MA_GPU_SIMD_WIDTH - 1) parts[group] = excl + value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = excl;
    for (ushort other = 0; other < group; ++other) before += parts[other];
    return before;
}

#define MA_TILE_ARGUMENTS                                                                                       \
    uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                       \
        ushort lane [[thread_index_in_simdgroup]], ushort group [[simdgroup_index_in_threadgroup]]

// ---- histogram -------------------------------------------------------------

template <typename K>
inline void ma_histogram_check(constant MAHistogramParams& p, device const K* keys, device atomic_uint* flags,
                               uint index, ushort lane) {
    const bool bad = index < p.count && ulong(keys[p.key_offset + index]) >= p.bins;
    if (simd_any(bad) && lane == 0u)
        atomic_fetch_or_explicit(flags, MA_GPU_ERROR_RANGE, memory_order_relaxed);
}
inline uint ma_broadcast_first(uint value) { return simd_broadcast_first(value); }
inline ulong ma_broadcast_first(ulong value) {
    uint2 halves = as_type<uint2>(value);
    halves.x = simd_broadcast_first(halves.x);
    halves.y = simd_broadcast_first(halves.y);
    return as_type<ulong>(halves);
}
// Lanes sharing the first active lane's key add once, so the keys of a hub do
// not serialize on one counter. All 32 SIMD lanes stay alive for simd_ballot.
template <typename K>
inline void ma_histogram_count(constant MAHistogramParams& p, device const K* keys, device atomic_uint* counts,
                               uint index) {
    const bool in_range = index < p.count;
    const K key = in_range ? keys[p.key_offset + index] : K(0);
    const bool valid = in_range && ulong(key) < p.bins;
    const uint valid_mask = uint(ulong(simd_ballot(valid)));
    if (valid_mask == 0u) return;
    const ushort first_lane = ushort(ctz(valid_mask));
    const uint2 kh = sizeof(K) == 4 ? uint2(uint(key), 0u) : as_type<uint2>(ulong(key));
    const K leader = sizeof(K) == 4 ? K(simd_shuffle(kh.x, first_lane))
                                    : K(as_type<ulong>(uint2(simd_shuffle(kh.x, first_lane),
                                                             simd_shuffle(kh.y, first_lane))));
    const bool same = valid && key == leader;
    const uint lanes = uint(popcount(uint(ulong(simd_ballot(same)))));
    if (!valid) return;
    if (!same) atomic_fetch_add_explicit(&counts[ulong(key) * p.stride], 1u, memory_order_relaxed);
    else if ((ulong(index) & 31ul) == ulong(first_lane))
        atomic_fetch_add_explicit(&counts[ulong(leader) * p.stride], lanes, memory_order_relaxed);
}
// Threadgroup-privatized histogram for bins <= 2048 (8,192 B static TG mem).
#define MA_HISTOGRAM_TG_BINS 2048u
template <typename K>
inline void ma_histogram_count_tg(constant MAHistogramParams& p, device const K* keys, device atomic_uint* counts,
                                  threadgroup atomic_uint* local, uint first_tile, uint tile_stride, uint tid,
                                  ushort lane) {
    const uint bins = uint(p.bins);
    for (uint b = tid; b < bins; b += MA_GPU_THREADS)
        atomic_store_explicit(&local[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong tiles = (p.count + MA_RADIX_TILE - 1ul) / MA_RADIX_TILE;
    for (ulong tile = first_tile; tile < tiles; tile += tile_stride) {
        for (uint round = 0; round < MA_RADIX_ROUNDS; ++round) {
            const ulong round_start = tile * MA_RADIX_TILE + ulong(round) * MA_GPU_THREADS;
            if (round_start >= p.count) break;
            const ulong idx = round_start + tid;
            const bool active = idx < p.count;
            const K raw = active ? keys[p.key_offset + idx] : K(0);
            const bool valid = active && ulong(raw) < p.bins;
            const uint valid_mask = uint(ulong(simd_ballot(valid)));
            const uint k = valid ? uint(raw) : 0u;
            if (valid_mask == 0xffffffffu && simd_all(k == simd_broadcast_first(k))) {
                if (lane == 0u)
                    atomic_fetch_add_explicit(&local[k], MA_GPU_SIMD_WIDTH, memory_order_relaxed);
            } else if (valid) {
                atomic_fetch_add_explicit(&local[k], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < bins; b += MA_GPU_THREADS) {
        const uint c = atomic_load_explicit(&local[b], memory_order_relaxed);
        if (c) atomic_fetch_add_explicit(&counts[ulong(b) * p.stride], c, memory_order_relaxed);
    }
}
// Fused check + count (S4b): reads full K width before ulong(raw) >= p.bins check.
template <typename K>
inline void ma_histogram_check_count(constant MAHistogramParams& p, device const K* keys,
                                     device atomic_uint* counts, device atomic_uint* flags,
                                     uint index, ushort lane) {
    const bool active = index < p.count;
    const K raw = active ? keys[p.key_offset + index] : K(0);
    const bool bad = active && ulong(raw) >= p.bins;
    if (simd_any(bad) && lane == 0u)
        atomic_fetch_or_explicit(flags, MA_GPU_ERROR_RANGE, memory_order_relaxed);
    const bool valid = active && !bad;
    const uint valid_mask = uint(ulong(simd_ballot(valid)));
    if (valid_mask == 0u) return;
    const ushort first_lane = ushort(ctz(valid_mask));
    const uint2 kh = sizeof(K) == 4 ? uint2(uint(raw), 0u) : as_type<uint2>(ulong(raw));
    const K leader = sizeof(K) == 4 ? K(simd_shuffle(kh.x, first_lane))
                                    : K(as_type<ulong>(uint2(simd_shuffle(kh.x, first_lane),
                                                             simd_shuffle(kh.y, first_lane))));
    const bool same = valid && raw == leader;
    const uint lanes = uint(popcount(uint(ulong(simd_ballot(same)))));
    if (!valid) return;
    if (!same) atomic_fetch_add_explicit(&counts[ulong(raw) * p.stride], 1u, memory_order_relaxed);
    else if (lane == first_lane)
        atomic_fetch_add_explicit(&counts[ulong(leader) * p.stride], lanes, memory_order_relaxed);
}
template <typename K>
inline void ma_histogram_check_count_tg(constant MAHistogramParams& p, device const K* keys,
                                        device atomic_uint* counts, device atomic_uint* flags,
                                        threadgroup atomic_uint* local, uint first_tile, uint tile_stride,
                                        uint tid, ushort lane) {
    const uint bins = uint(p.bins);
    for (uint b = tid; b < bins; b += MA_GPU_THREADS)
        atomic_store_explicit(&local[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool any_bad = false;
    const ulong tiles = (p.count + MA_RADIX_TILE - 1ul) / MA_RADIX_TILE;
    for (ulong tile = first_tile; tile < tiles; tile += tile_stride) {
        for (uint round = 0; round < MA_RADIX_ROUNDS; ++round) {
            const ulong round_start = tile * MA_RADIX_TILE + ulong(round) * MA_GPU_THREADS;
            if (round_start >= p.count) break;
            const ulong idx = round_start + tid;
            const bool active = idx < p.count;
            const K raw = active ? keys[p.key_offset + idx] : K(0);
            const bool bad = active && ulong(raw) >= p.bins;
            if (bad) any_bad = true;
            const bool valid = active && !bad;
            const uint valid_mask = uint(ulong(simd_ballot(valid)));
            const uint k = valid ? uint(raw) : 0u;
            if (valid_mask == 0xffffffffu && simd_all(k == simd_broadcast_first(k))) {
                if (lane == 0u)
                    atomic_fetch_add_explicit(&local[k], MA_GPU_SIMD_WIDTH, memory_order_relaxed);
            } else if (valid) {
                atomic_fetch_add_explicit(&local[k], 1u, memory_order_relaxed);
            }
        }
    }
    if (simd_any(any_bad) && lane == 0u)
        atomic_fetch_or_explicit(flags, MA_GPU_ERROR_RANGE, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < bins; b += MA_GPU_THREADS) {
        const uint c = atomic_load_explicit(&local[b], memory_order_relaxed);
        if (c) atomic_fetch_add_explicit(&counts[ulong(b) * p.stride], c, memory_order_relaxed);
    }
}
#define MA_HISTOGRAM(CHECK, COUNT, COUNT_TG, CHECK_COUNT, CHECK_COUNT_TG, KEY)                                  \
    kernel void CHECK(constant MAHistogramParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],        \
                      device atomic_uint* flags [[buffer(2)]], uint index [[thread_position_in_grid]],          \
                      ushort lane [[thread_index_in_simdgroup]]) {                                              \
        ma_histogram_check<KEY>(p, keys, flags, index, lane);                                                   \
    }                                                                                                           \
    kernel void COUNT(constant MAHistogramParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],        \
                      device atomic_uint* counts [[buffer(2)]], uint index [[thread_position_in_grid]]) {       \
        ma_histogram_count<KEY>(p, keys, counts, index);                                                        \
    }                                                                                                           \
    kernel void COUNT_TG(constant MAHistogramParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],     \
                         device atomic_uint* counts [[buffer(2)]], uint tile [[threadgroup_position_in_grid]],  \
                         uint groups [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]],       \
                         ushort lane [[thread_index_in_simdgroup]]) {                                           \
        threadgroup atomic_uint local[MA_HISTOGRAM_TG_BINS];                                                    \
        ma_histogram_count_tg<KEY>(p, keys, counts, local, tile, groups, tid, lane);                            \
    }                                                                                                           \
    kernel void CHECK_COUNT(constant MAHistogramParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],  \
                            device atomic_uint* counts [[buffer(2)]], device atomic_uint* flags [[buffer(3)]],  \
                            uint index [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {\
        ma_histogram_check_count<KEY>(p, keys, counts, flags, index, lane);                                     \
    }                                                                                                           \
    kernel void CHECK_COUNT_TG(constant MAHistogramParams& p [[buffer(0)]],                                     \
                               device const KEY* keys [[buffer(1)]], device atomic_uint* counts [[buffer(2)]],  \
                               device atomic_uint* flags [[buffer(3)]],                                         \
                               uint tile [[threadgroup_position_in_grid]],                                      \
                               uint groups [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]], \
                               ushort lane [[thread_index_in_simdgroup]]) {                                     \
        threadgroup atomic_uint local[MA_HISTOGRAM_TG_BINS];                                                    \
        ma_histogram_check_count_tg<KEY>(p, keys, counts, flags, local, tile, groups, tid, lane);               \
    }
MA_HISTOGRAM(ma_histogram_check_k4, ma_histogram_count_k4, ma_histogram_count_tg_k4,
             ma_histogram_check_count_k4, ma_histogram_check_count_tg_k4, uint)
MA_HISTOGRAM(ma_histogram_check_k8, ma_histogram_count_k8, ma_histogram_count_tg_k8,
             ma_histogram_check_count_k8, ma_histogram_check_count_tg_k8, ulong)

// ---- gather ----------------------------------------------------------------

template <typename I>
inline void ma_gather_check(constant MAIndexGatherParams& p, device const I* indices, device atomic_uint* flags,
                            uint index, ushort lane) {
    const bool bad = index < p.count && ulong(indices[p.index_offset + index]) >= p.source_rows;
    if (simd_any(bad) && lane == 0u)
        atomic_fetch_or_explicit(flags, MA_GPU_ERROR_RANGE, memory_order_relaxed);
}
#define MA_GATHER_CHECK(NAME, INDEX)                                                                            \
    kernel void NAME(constant MAIndexGatherParams& p [[buffer(0)]], device const INDEX* indices [[buffer(1)]],  \
                     device atomic_uint* flags [[buffer(2)]], uint index [[thread_position_in_grid]],           \
                     ushort lane [[thread_index_in_simdgroup]]) {                                               \
        ma_gather_check<INDEX>(p, indices, flags, index, lane);                                                 \
    }
MA_GATHER_CHECK(ma_gather_check_i4, uint)
MA_GATHER_CHECK(ma_gather_check_i8, ulong)
#define MA_GATHER(NAME, CHECK_EXEC_NAME, INDEX, VALUE)                                                          \
    kernel void NAME(constant MAIndexGatherParams& p [[buffer(0)]], device const INDEX* indices [[buffer(1)]],  \
                     device const VALUE* values [[buffer(2)]], device VALUE* output [[buffer(3)]],              \
                     uint index [[thread_position_in_grid]]) {                                                  \
        if (index < p.count) output[index] = values[p.value_offset + ulong(indices[p.index_offset + index])];   \
    }                                                                                                           \
    kernel void CHECK_EXEC_NAME(constant MAIndexGatherParams& p [[buffer(0)]],                                  \
                                device const INDEX* indices [[buffer(1)]],                                      \
                                device const VALUE* values [[buffer(2)]], device VALUE* output [[buffer(3)]],   \
                                device atomic_uint* flags [[buffer(4)]], uint index [[thread_position_in_grid]],\
                                ushort lane [[thread_index_in_simdgroup]]) {                                    \
        const bool active = index < p.count;                                                                    \
        const ulong src = active ? ulong(indices[p.index_offset + index]) : 0ul;                                \
        const bool bad = active && src >= p.source_rows;                                                        \
        if (simd_any(bad) && lane == 0u)                                                                        \
            atomic_fetch_or_explicit(flags, MA_GPU_ERROR_RANGE, memory_order_relaxed);                          \
        if (active && !bad) output[index] = values[p.value_offset + src];                                       \
    }
MA_GATHER(ma_gather_i4_w1, ma_gather_check_i4_w1, uint, uchar)
MA_GATHER(ma_gather_i4_w2, ma_gather_check_i4_w2, uint, ushort)
MA_GATHER(ma_gather_i4_w4, ma_gather_check_i4_w4, uint, uint)
MA_GATHER(ma_gather_i4_w8, ma_gather_check_i4_w8, uint, ulong)
MA_GATHER(ma_gather_i4_w16, ma_gather_check_i4_w16, uint, ulong2)
MA_GATHER(ma_gather_i8_w1, ma_gather_check_i8_w1, ulong, uchar)
MA_GATHER(ma_gather_i8_w2, ma_gather_check_i8_w2, ulong, ushort)
MA_GATHER(ma_gather_i8_w4, ma_gather_check_i8_w4, ulong, uint)
MA_GATHER(ma_gather_i8_w8, ma_gather_check_i8_w8, ulong, ulong)
MA_GATHER(ma_gather_i8_w16, ma_gather_check_i8_w16, ulong, ulong2)

// ---- COO symmetrization ----------------------------------------------------

template <typename E>
inline void ma_symmetrize_check(constant MASymmetrizeParams& p, device const E* rows, device const E* columns,
                                device atomic_uint* flags, uint index, ushort lane) {
    bool loop = false;
    bool bad = false;
    if (index < p.count) {
        const E source = rows[p.row_offset + index], target = columns[p.column_offset + index];
        bad = ulong(source) >= p.vertices || ulong(target) >= p.vertices;
        loop = source == target;
    }
    if (simd_any(bad) && lane == 0u)
        atomic_fetch_or_explicit(flags, MA_GPU_ERROR_RANGE, memory_order_relaxed);
    const uint loops = uint(popcount(uint(ulong(simd_ballot(loop)))));
    if (loops && lane == 0u) atomic_fetch_add_explicit(&flags[1], loops, memory_order_relaxed);
}
// Fused check + self-loop count + per-tile uint32 entry total (C8).
template <typename E>
inline void ma_symmetrize_check_count(constant MASymmetrizeParams& p, device const E* rows,
                                      device const E* columns, device atomic_uint* flags, device uint* totals,
                                      threadgroup uint* parts, threadgroup uint* loop_parts, uint tile, uint tid,
                                      ushort lane, ushort group) {
    const ulong index = ulong(tile) * MA_GPU_THREADS + tid;
    bool loop = false;
    bool bad = false;
    uint entries = 0u;
    if (index < p.count) {
        const E source = rows[p.row_offset + index], target = columns[p.column_offset + index];
        bad = ulong(source) >= p.vertices || ulong(target) >= p.vertices;
        loop = source == target;
        entries = loop ? 1u : 2u;
    }
    if (simd_any(bad) && lane == 0u)
        atomic_fetch_or_explicit(flags, MA_GPU_ERROR_RANGE, memory_order_relaxed);
    const uint simd_loops = uint(popcount(uint(ulong(simd_ballot(loop)))));
    const uint simd_entries = simd_sum(entries);
    if (lane == 0u) {
        parts[group] = simd_entries;
        loop_parts[group] = simd_loops;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint total_e = 0u, total_l = 0u;
        for (uint i = 0; i < MA_GPU_SIMD_GROUPS; ++i) {
            total_e += parts[i];
            total_l += loop_parts[i];
        }
        totals[tile] = total_e;
        if (total_l) atomic_fetch_add_explicit(&flags[1], total_l, memory_order_relaxed);
    }
}
template <typename E, typename S>
inline uint ma_symmetrize_slot(ulong count, ulong row_offset, ulong column_offset, device const E* rows,
                               device const E* columns, device const S* starts, threadgroup uint* parts,
                               uint tile, uint tid, ushort lane, ushort group, thread E& source,
                               thread E& target, thread ulong& slot) {
    const ulong index = ulong(tile) * MA_GPU_THREADS + tid;
    uint entries = 0;
    source = target = E(0);
    if (index < count) {
        source = rows[row_offset + index];
        target = columns[column_offset + index];
        entries = source == target ? 1 : 2;
    }
    slot = ulong(starts[tile]) + ma_tile_exclusive(entries, parts, lane, group);
    return entries;
}
template <typename E, typename D>
inline void ma_symmetrize_emit_impl(constant MASymmetrizeParams& p, device const E* rows, device const E* columns,
                                    device const uint* starts, device E* out_rows, device E* out_columns,
                                    device D* ids, threadgroup uint* parts, uint tile, uint tid, ushort lane,
                                    ushort group) {
    E source, target;
    ulong slot;
    const uint entries = ma_symmetrize_slot<E, uint>(p.count, p.row_offset, p.column_offset, rows, columns, starts,
                                                     parts, tile, tid, lane, group, source, target, slot);
    const D id = D(ulong(tile) * MA_GPU_THREADS + tid);
    if (entries == 0) return;
    out_rows[slot] = source;
    out_columns[slot] = target;
    ids[slot] = id;
    if (entries == 1) return;
    out_rows[slot + 1] = target;
    out_columns[slot + 1] = source;
    ids[slot + 1] = id;
}
// Fused emit + payload values scatter (C8): reads rows/columns/starts once.
template <typename E, typename D>
inline void ma_symmetrize_emit_values_impl(constant MASymmetrizeValuesParams& p, device const E* rows,
                                           device const E* columns, device const uint* starts, device E* out_rows,
                                           device E* out_columns, device D* ids, device const uchar* values,
                                           device uchar* out_values, threadgroup uint* parts, uint tile, uint tid,
                                           ushort lane, ushort group) {
    E source, target;
    ulong slot;
    const uint entries = ma_symmetrize_slot<E, uint>(p.count, p.row_offset, p.column_offset, rows, columns, starts,
                                                     parts, tile, tid, lane, group, source, target, slot);
    if (entries == 0) return;
    const ulong idx = ulong(tile) * MA_GPU_THREADS + tid;
    const D id = D(idx);
    out_rows[slot] = source;
    out_columns[slot] = target;
    ids[slot] = id;
    if (entries == 2) {
        out_rows[slot + 1] = target;
        out_columns[slot + 1] = source;
        ids[slot + 1] = id;
    }
    const ulong src_idx = p.value_offset + idx;
    switch (p.value_width) {
    case 1u: {
        const uchar v = values[src_idx];
        out_values[slot] = v;
        if (entries == 2) out_values[slot + 1] = v;
        break;
    }
    case 2u: {
        const ushort v = ((device const ushort*)values)[src_idx];
        device ushort* ov = (device ushort*)out_values;
        ov[slot] = v;
        if (entries == 2) ov[slot + 1] = v;
        break;
    }
    case 4u: {
        const uint v = ((device const uint*)values)[src_idx];
        device uint* ov = (device uint*)out_values;
        ov[slot] = v;
        if (entries == 2) ov[slot + 1] = v;
        break;
    }
    case 8u: {
        const ulong v = ((device const ulong*)values)[src_idx];
        device ulong* ov = (device ulong*)out_values;
        ov[slot] = v;
        if (entries == 2) ov[slot + 1] = v;
        break;
    }
    case 16u: {
        const ulong2 v = ((device const ulong2*)values)[src_idx];
        device ulong2* ov = (device ulong2*)out_values;
        ov[slot] = v;
        if (entries == 2) ov[slot + 1] = v;
        break;
    }
    }
}
#define MA_SYMMETRIZE_COUNT(CHECK, CC, E)                                                                       \
    kernel void CHECK(constant MASymmetrizeParams& p [[buffer(0)]], device const E* rows [[buffer(1)]],         \
                      device const E* columns [[buffer(2)]], device atomic_uint* flags [[buffer(3)]],           \
                      uint index [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {      \
        ma_symmetrize_check<E>(p, rows, columns, flags, index, lane);                                           \
    }                                                                                                           \
    kernel void CC(constant MASymmetrizeParams& p [[buffer(0)]], device const E* rows [[buffer(1)]],            \
                   device const E* columns [[buffer(2)]], device atomic_uint* flags [[buffer(3)]],              \
                   device uint* totals [[buffer(4)]], MA_TILE_ARGUMENTS) {                                      \
        threadgroup uint parts[MA_GPU_SIMD_GROUPS];                                                             \
        threadgroup uint loop_parts[MA_GPU_SIMD_GROUPS];                                                        \
        ma_symmetrize_check_count<E>(p, rows, columns, flags, totals, parts, loop_parts, tile, tid, lane,       \
                                     group);                                                                    \
    }
MA_SYMMETRIZE_COUNT(ma_symmetrize_check_e4, ma_symmetrize_check_count_e4, uint)
MA_SYMMETRIZE_COUNT(ma_symmetrize_check_e8, ma_symmetrize_check_count_e8, ulong)
#define MA_SYMMETRIZE_EMIT(NAME, NAME_VAL, E, D)                                                                \
    kernel void NAME(constant MASymmetrizeParams& p [[buffer(0)]], device const E* rows [[buffer(1)]],          \
                     device const E* columns [[buffer(2)]], device const uint* starts [[buffer(3)]],            \
                     device E* out_rows [[buffer(4)]], device E* out_columns [[buffer(5)]],                     \
                     device D* ids [[buffer(6)]], MA_TILE_ARGUMENTS) {                                          \
        threadgroup uint parts[MA_GPU_SIMD_GROUPS];                                                             \
        ma_symmetrize_emit_impl<E, D>(p, rows, columns, starts, out_rows, out_columns, ids, parts, tile, tid,   \
                                      lane, group);                                                             \
    }                                                                                                           \
    kernel void NAME_VAL(constant MASymmetrizeValuesParams& p [[buffer(0)]], device const E* rows [[buffer(1)]],\
                         device const E* columns [[buffer(2)]], device const uint* starts [[buffer(3)]],        \
                         device E* out_rows [[buffer(4)]], device E* out_columns [[buffer(5)]],                 \
                         device D* ids [[buffer(6)]], device const uchar* values [[buffer(7)]],                 \
                         device uchar* out_values [[buffer(8)]], MA_TILE_ARGUMENTS) {                           \
        threadgroup uint parts[MA_GPU_SIMD_GROUPS];                                                             \
        ma_symmetrize_emit_values_impl<E, D>(p, rows, columns, starts, out_rows, out_columns, ids, values,      \
                                             out_values, parts, tile, tid, lane, group);                        \
    }
MA_SYMMETRIZE_EMIT(ma_symmetrize_emit_e4_d4, ma_symmetrize_emit_values_e4_d4, uint, uint)
MA_SYMMETRIZE_EMIT(ma_symmetrize_emit_e4_d8, ma_symmetrize_emit_values_e4_d8, uint, ulong)
MA_SYMMETRIZE_EMIT(ma_symmetrize_emit_e8_d4, ma_symmetrize_emit_values_e8_d4, ulong, uint)
MA_SYMMETRIZE_EMIT(ma_symmetrize_emit_e8_d8, ma_symmetrize_emit_values_e8_d8, ulong, ulong)

// ---- CSR checks & fused batch-1 prep (C8) ----------------------------------

template <typename R, typename C>
inline void ma_csr_check(constant MACsrParams& p, device const R* rows, device const C* columns,
                         device atomic_uint* first, uint index, ushort lane) {
    const bool active = index < p.count;
    const bool bad_r = active && ulong(rows[p.row_offset + index]) >= p.num_rows;
    const bool bad_c = active && ulong(columns[p.column_offset + index]) >= p.num_columns;
    const uint mr = simd_min(bad_r ? index : UINT_MAX);
    const uint mc = simd_min(bad_c ? index : UINT_MAX);
    if (lane == 0u && mr != UINT_MAX && atomic_load_explicit(&first[0], memory_order_relaxed) > mr)
        atomic_fetch_min_explicit(&first[0], mr, memory_order_relaxed);
    if (lane == 0u && mc != UINT_MAX && atomic_load_explicit(&first[1], memory_order_relaxed) > mc)
        atomic_fetch_min_explicit(&first[1], mc, memory_order_relaxed);
}
// Fuses endpoint range check + radix global digit histograms + guarded row
// counts (3R -> 1R on rows). Privatizes row counts in TG when num_rows <= 1024
// (max TG: 8,192 + 4,096 = 12,288 B <= 16,384 B).
#define MA_CSR_LOCAL_ROWS 1024u
template <typename R, typename C, uint MAX_DIGITS>
inline void ma_csr_prep_impl(constant MACsrPrepParams& p, device const R* rows, device const C* columns,
                             device atomic_uint* failures, device atomic_uint* hist, device atomic_uint* hist_flags,
                             device atomic_uint* row_counts, threadgroup atomic_uint* local_hist,
                             threadgroup atomic_uint* local_rows, uint first_tile, uint tile_stride, uint tid,
                             ushort lane) {
    const uint hist_entries = p.digits * MA_RADIX_BUCKETS;
    for (uint i = tid; i < hist_entries; i += MA_GPU_THREADS)
        atomic_store_explicit(&local_hist[i], 0u, memory_order_relaxed);
    const bool tg_rows = p.num_rows <= MA_CSR_LOCAL_ROWS;
    const uint nrows32 = tg_rows ? uint(p.num_rows) : 0u;
    if (tg_rows) {
        for (uint i = tid; i < nrows32; i += MA_GPU_THREADS)
            atomic_store_explicit(&local_rows[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint width = sizeof(R) * 8u;
    R row_or = R(0);
    uint min_bad_r = UINT_MAX;
    uint min_bad_c = UINT_MAX;
    for (ulong tile = first_tile; tile < p.tiles; tile += tile_stride) {
        for (uint round = 0; round < MA_RADIX_ROUNDS; ++round) {
            const ulong round_start = tile * MA_RADIX_TILE + ulong(round) * MA_GPU_THREADS;
            if (round_start >= p.count) break;
            const ulong idx = round_start + tid;
            const bool active = idx < p.count;
            const uint active_mask = uint(ulong(simd_ballot(active)));
            const R r = active ? rows[p.row_offset + idx] : R(0);
            const C c = active ? columns[p.column_offset + idx] : C(0);
            const bool r_ok = active && ulong(r) < p.num_rows;
            if (active) {
                row_or |= r;
                if (!r_ok && uint(idx) < min_bad_r) min_bad_r = uint(idx);
                if (ulong(c) >= p.num_columns && uint(idx) < min_bad_c) min_bad_c = uint(idx);
            }
            // Radix digit histograms with uniform-digit fast path.
            for (uint d_i = 0; d_i < p.digits; ++d_i) {
                const uint d = active ? uint((r >> (d_i * 8u)) & 255u) : 0u;
                if (active_mask == 0xffffffffu && simd_all(d == simd_broadcast_first(d))) {
                    if (lane == 0u)
                        atomic_fetch_add_explicit(&local_hist[d_i * MA_RADIX_BUCKETS + d], MA_GPU_SIMD_WIDTH,
                                                  memory_order_relaxed);
                } else if (active) {
                    atomic_fetch_add_explicit(&local_hist[d_i * MA_RADIX_BUCKETS + d], 1u, memory_order_relaxed);
                }
            }
            // Guarded row counts: TG-privatized for small num_rows, hub-coalesced global otherwise.
            if (tg_rows) {
                const uint r32 = r_ok ? uint(r) : 0u;
                const uint ok_mask = uint(ulong(simd_ballot(r_ok)));
                if (ok_mask == 0xffffffffu && simd_all(r32 == simd_broadcast_first(r32))) {
                    if (lane == 0u)
                        atomic_fetch_add_explicit(&local_rows[r32], MA_GPU_SIMD_WIDTH, memory_order_relaxed);
                } else if (r_ok) {
                    atomic_fetch_add_explicit(&local_rows[r32], 1u, memory_order_relaxed);
                }
            } else {
                const uint ok_mask = uint(ulong(simd_ballot(r_ok)));
                if (ok_mask != 0u) {
                    const ushort fl = ushort(ctz(ok_mask));
                    const uint2 rh = sizeof(R) == 4 ? uint2(uint(r), 0u) : as_type<uint2>(ulong(r));
                    const R leader = sizeof(R) == 4
                                         ? R(simd_shuffle(rh.x, fl))
                                         : R(as_type<ulong>(uint2(simd_shuffle(rh.x, fl), simd_shuffle(rh.y, fl))));
                    const bool same = r_ok && r == leader;
                    const uint cnt = uint(popcount(uint(ulong(simd_ballot(same)))));
                    if (r_ok) {
                        if (!same)
                            atomic_fetch_add_explicit(&row_counts[ulong(r) * p.count_stride], 1u,
                                                      memory_order_relaxed);
                        else if (lane == fl)
                            atomic_fetch_add_explicit(&row_counts[ulong(leader) * p.count_stride], cnt,
                                                      memory_order_relaxed);
                    }
                }
            }
        }
    }
    const uint smr = simd_min(min_bad_r);
    const uint smc = simd_min(min_bad_c);
    if (lane == 0u && smr != UINT_MAX && atomic_load_explicit(&failures[0], memory_order_relaxed) > smr)
        atomic_fetch_min_explicit(&failures[0], smr, memory_order_relaxed);
    if (lane == 0u && smc != UINT_MAX && atomic_load_explicit(&failures[1], memory_order_relaxed) > smc)
        atomic_fetch_min_explicit(&failures[1], smc, memory_order_relaxed);
    const bool bad_bits = p.key_bits < width && (row_or >> p.key_bits) != R(0);
    if (simd_any(bad_bits) && lane == 0u)
        atomic_fetch_or_explicit(hist_flags, MA_GPU_ERROR_KEY_BITS, memory_order_relaxed);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < hist_entries; i += MA_GPU_THREADS) {
        const uint c = atomic_load_explicit(&local_hist[i], memory_order_relaxed);
        if (c) atomic_fetch_add_explicit(&hist[i], c, memory_order_relaxed);
    }
    if (tg_rows) {
        for (uint i = tid; i < nrows32; i += MA_GPU_THREADS) {
            const uint c = atomic_load_explicit(&local_rows[i], memory_order_relaxed);
            if (c) atomic_fetch_add_explicit(&row_counts[ulong(i) * p.count_stride], c, memory_order_relaxed);
        }
    }
}
#define MA_CSR_KERNELS(CHECK, PREP, R, C, MAX_D)                                                                \
    kernel void CHECK(constant MACsrParams& p [[buffer(0)]], device const R* rows [[buffer(1)]],                \
                      device const C* columns [[buffer(2)]], device atomic_uint* first [[buffer(3)]],           \
                      uint index [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {      \
        ma_csr_check<R, C>(p, rows, columns, first, index, lane);                                               \
    }                                                                                                           \
    kernel void PREP(constant MACsrPrepParams& p [[buffer(0)]], device const R* rows [[buffer(1)]],             \
                     device const C* columns [[buffer(2)]], device atomic_uint* failures [[buffer(3)]],         \
                     device atomic_uint* hist [[buffer(4)]], device atomic_uint* hist_flags [[buffer(5)]],      \
                     device atomic_uint* row_counts [[buffer(6)]], uint tile [[threadgroup_position_in_grid]],  \
                     uint groups [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]],           \
                     ushort lane [[thread_index_in_simdgroup]]) {                                               \
        threadgroup atomic_uint local_hist[(MAX_D) * MA_RADIX_BUCKETS];                                         \
        threadgroup atomic_uint local_rows[MA_CSR_LOCAL_ROWS];                                                  \
        ma_csr_prep_impl<R, C, (MAX_D)>(p, rows, columns, failures, hist, hist_flags, row_counts, local_hist,   \
                                        local_rows, tile, groups, tid, lane);                                   \
    }
MA_CSR_KERNELS(ma_csr_check_r4_c4, ma_csr_prep_r4_c4, uint, uint, 4u)
MA_CSR_KERNELS(ma_csr_check_r4_c8, ma_csr_prep_r4_c8, uint, ulong, 4u)
MA_CSR_KERNELS(ma_csr_check_r8_c4, ma_csr_prep_r8_c4, ulong, uint, 8u)
MA_CSR_KERNELS(ma_csr_check_r8_c8, ma_csr_prep_r8_c8, ulong, ulong, 8u)

// ---- segment boundaries (1-bit boundary_bits + simd_shuffle_up, C8) --------

template <typename K> inline bool ma_differ(K left, K right) { return left != right; }
inline bool ma_differ(ulong2 left, ulong2 right) { return any(left != right); }

inline uchar ma_shuffle_up_key(uchar v) { return uchar(simd_shuffle_up(uint(v), 1)); }
inline ushort ma_shuffle_up_key(ushort v) { return ushort(simd_shuffle_up(uint(v), 1)); }
inline uint ma_shuffle_up_key(uint v) { return simd_shuffle_up(v, 1); }
inline ulong ma_shuffle_up_key(ulong v) { return ma_shuffle_up(v, 1); }
inline ulong2 ma_shuffle_up_key(ulong2 v) { return ulong2(ma_shuffle_up(v.x, 1), ma_shuffle_up(v.y, 1)); }

template <typename K>
inline void ma_boundary_count_bits(constant MABoundaryParams& p, device const K* keys, device uint* totals,
                                   device uint* boundary_bits, threadgroup uint* parts, uint tile, uint tid,
                                   ushort lane, ushort group) {
    const ulong index = ulong(tile) * MA_GPU_THREADS + tid;
    const bool active = index < p.count;
    const K cur = active ? keys[p.key_offset + index] : K(0);
    const K prev_simd = ma_shuffle_up_key(cur);
    bool start = false;
    if (active) {
        if (index == 0ul) start = true;
        else {
            const K prev = (lane == 0u) ? keys[p.key_offset + index - 1ul] : prev_simd;
            start = ma_differ(cur, prev);
        }
    }
    const uint bits = uint(ulong(simd_ballot(start)));
    if (lane == 0u && active) boundary_bits[index >> 5] = bits;
    const uint simd_cnt = uint(popcount(bits));
    if (lane == 0u) parts[group] = simd_cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint total = 0u;
        for (uint i = 0; i < MA_GPU_SIMD_GROUPS; ++i) total += parts[i];
        totals[tile] = total;
    }
}
#define MA_BOUNDARY_COUNT(NAME, K)                                                                              \
    kernel void NAME(constant MABoundaryParams& p [[buffer(0)]], device const K* keys [[buffer(1)]],            \
                     device uint* totals [[buffer(2)]], device uint* boundary_bits [[buffer(3)]],               \
                     MA_TILE_ARGUMENTS) {                                                                       \
        threadgroup uint parts[MA_GPU_SIMD_GROUPS];                                                             \
        ma_boundary_count_bits<K>(p, keys, totals, boundary_bits, parts, tile, tid, lane, group);               \
    }
MA_BOUNDARY_COUNT(ma_boundary_count_w1, uchar)
MA_BOUNDARY_COUNT(ma_boundary_count_w2, ushort)
MA_BOUNDARY_COUNT(ma_boundary_count_w4, uint)
MA_BOUNDARY_COUNT(ma_boundary_count_w8, ulong)
MA_BOUNDARY_COUNT(ma_boundary_count_w16, ulong2)

// Type-agnostic boundary emitter reading 1-bit boundary_bits (0.125 B/row).
kernel void ma_boundary_emit_bits(constant MABoundaryParams& p [[buffer(0)]],
                                  device const uint* boundary_bits [[buffer(1)]],
                                  device const uint* starts [[buffer(2)]],
                                  device ulong* output [[buffer(3)]],
                                  MA_TILE_ARGUMENTS) {
    const ulong index = ulong(tile) * MA_GPU_THREADS + tid;
    const bool active = index < p.count;
    const uint word_idx = uint(index >> 5);
    const uint bits = (lane == 0u && active) ? boundary_bits[word_idx] : 0u;
    const uint wbits = simd_broadcast_first(bits);
    const bool is_start = active && (((wbits >> lane) & 1u) != 0u);
    const uint lane_mask = lane == 0u ? 0u : ((1u << lane) - 1u);
    const uint rank_in_simd = uint(popcount(wbits & lane_mask));
    threadgroup uint parts[MA_GPU_SIMD_GROUPS];
    if (lane == 0u) parts[group] = uint(popcount(wbits));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = starts[tile] + rank_in_simd;
    for (ushort g = 0; g < group; ++g) before += parts[g];
    if (is_start) output[before] = index;
    if (tile == 0u && tid == 0u) output[starts[(p.count + MA_GPU_THREADS - 1ul) / MA_GPU_THREADS]] = p.count;
}

// ---- segment reductions ----------------------------------------------------

#define MA_SEGMENT_BLOCK 64ul

// Checks that offsets never decrease, before any per-segment scratch exists.
template <typename O>
inline void ma_segment_order(constant MASegmentParams& p, device const O* offsets, device atomic_uint* flags,
                             uint segment, ushort lane) {
    const bool bad = segment < p.segments && offsets[p.offsets_offset + segment + 1] < offsets[p.offsets_offset + segment];
    if (simd_any(bad) && lane == 0u)
        atomic_fetch_or_explicit(flags, MA_GPU_ERROR_ORDER, memory_order_relaxed);
}
// Fused monotonicity check + 64-value uint32 block counts + simd_max load-guarded
// widest segment (Q3 + C8). All 32 SIMD lanes stay alive.
template <typename O>
inline void ma_segment_order_blocks(constant MASegmentParams& p, device const O* offsets, device uint* blocks,
                                    device atomic_uint* most, device atomic_uint* flags, uint segment, ushort lane) {
    bool bad = false;
    uint count32 = 0u;
    if (segment < p.segments) {
        const ulong begin = ulong(offsets[p.offsets_offset + segment]);
        const ulong end = ulong(offsets[p.offsets_offset + segment + 1]);
        if (end < begin) {
            bad = true;
        } else {
            const ulong count = end > begin ? (end - begin + 63ul) / 64ul : 0ul;
            count32 = uint(min(count, ulong(UINT_MAX)));
        }
        blocks[segment] = count32;
    }
    if (simd_any(bad) && lane == 0u)
        atomic_fetch_or_explicit(flags, MA_GPU_ERROR_ORDER, memory_order_relaxed);
    const uint max_count = simd_max(count32);
    if (lane == 0u && max_count > 0u && atomic_load_explicit(most, memory_order_relaxed) < max_count)
        atomic_fetch_max_explicit(most, max_count, memory_order_relaxed);
}
// Standalone simd_max load-guarded block counter (Q3).
template <typename O>
inline void ma_segment_blocks(constant MASegmentParams& p, device const O* offsets, device ulong* blocks,
                              device atomic_uint* most, uint segment, ushort lane) {
    uint count32 = 0u;
    if (segment < p.segments) {
        const ulong begin = offsets[p.offsets_offset + segment], end = offsets[p.offsets_offset + segment + 1];
        const ulong count = end > begin ? (end - begin + 63) / 64 : 0;
        blocks[segment] = count;
        count32 = uint(min(count, ulong(UINT_MAX)));
    }
    const uint max_count = simd_max(count32);
    if (lane == 0u && max_count > 0u && atomic_load_explicit(most, memory_order_relaxed) < max_count)
        atomic_fetch_max_explicit(most, max_count, memory_order_relaxed);
}
#define MA_SEGMENT_BLOCKS(ORDER, OB, NAME, O)                                                                   \
    kernel void ORDER(constant MASegmentParams& p [[buffer(0)]], device const O* offsets [[buffer(1)]],         \
                      device atomic_uint* flags [[buffer(2)]], uint segment [[thread_position_in_grid]],        \
                      ushort lane [[thread_index_in_simdgroup]]) {                                              \
        ma_segment_order<O>(p, offsets, flags, segment, lane);                                                  \
    }                                                                                                           \
    kernel void OB(constant MASegmentParams& p [[buffer(0)]], device const O* offsets [[buffer(1)]],            \
                   device uint* blocks [[buffer(2)]], device atomic_uint* most [[buffer(3)]],                   \
                   device atomic_uint* flags [[buffer(4)]], uint segment [[thread_position_in_grid]],           \
                   ushort lane [[thread_index_in_simdgroup]]) {                                                 \
        ma_segment_order_blocks<O>(p, offsets, blocks, most, flags, segment, lane);                             \
    }                                                                                                           \
    kernel void NAME(constant MASegmentParams& p [[buffer(0)]], device const O* offsets [[buffer(1)]],          \
                     device ulong* blocks [[buffer(2)]], device atomic_uint* most [[buffer(3)]],                \
                     uint segment [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {     \
        ma_segment_blocks<O>(p, offsets, blocks, most, segment, lane);                                          \
    }
MA_SEGMENT_BLOCKS(ma_segment_order_o4, ma_segment_order_blocks_o4, ma_segment_blocks_o4, uint)
MA_SEGMENT_BLOCKS(ma_segment_order_o8, ma_segment_order_blocks_o8, ma_segment_blocks_o8, ulong)

static inline uint ma_segment_of(device const uint* starts, ulong segments, ulong block) {
    ulong low = 0, high = segments;
    while (high - low > 1) {
        const ulong middle = (low + high) / 2;
        if (ulong(starts[middle]) <= block) low = middle;
        else high = middle;
    }
    return uint(low);
}
static inline ulong2 ma_add128(ulong2 left, ulong2 right) {
    const ulong lo = left.x + right.x;
    return ulong2(lo, left.y + right.y + (lo < left.x ? 1ul : 0ul));
}
static inline ulong2 ma_wide(int value) { return ulong2(as_type<ulong>(long(value)), value < 0 ? ~0ul : 0ul); }
static inline ulong2 ma_wide(long value) { return ulong2(as_type<ulong>(value), value < 0 ? ~0ul : 0ul); }
static inline ulong2 ma_wide(uint value) { return ulong2(ulong(value), 0); }
static inline ulong2 ma_wide(ulong value) { return ulong2(value, 0); }
template <typename T> static inline T ma_decode(ulong2 partial) { return T(as_type<long>(partial.x)); }
template <> inline ulong ma_decode<ulong>(ulong2 partial) { return partial.x; }
template <> inline uint ma_decode<uint>(ulong2 partial) { return uint(partial.x); }
template <typename T> static inline T ma_better(uint op, T left, T right) {
    return op == MA_SEGMENT_MIN_OP ? (right < left ? right : left) : (left < right ? right : left);
}

static inline ulong ma_segment_shuffle_down(ulong value, ushort delta) {
    uint2 halves = as_type<uint2>(value);
    halves.x = simd_shuffle_down(halves.x, delta);
    halves.y = simd_shuffle_down(halves.y, delta);
    return as_type<ulong>(halves);
}
static inline long ma_segment_shuffle_down(long value, ushort delta) {
    return as_type<long>(ma_segment_shuffle_down(as_type<ulong>(value), delta));
}

template <typename O>
static inline uint ma_segment_block_bounds(constant MASegmentParams& p, device const O* offsets,
                                           device const uint* starts, ulong block, ushort lane,
                                           thread ulong& first, thread ulong& last) {
    uint seg0 = 0;
    ulong first0 = 0, last0 = 0;
    if (lane == 0) {
        seg0 = ma_segment_of(starts, p.segments, block);
        const ulong begin = ulong(offsets[p.offsets_offset + seg0]);
        const ulong end = ulong(offsets[p.offsets_offset + seg0 + 1]);
        const ulong local = block - ulong(starts[seg0]);
        first0 = begin + local * MA_SEGMENT_BLOCK;
        last0 = min(end, first0 + MA_SEGMENT_BLOCK);
    }
    const uint segment = ma_broadcast_first(seg0);
    first = ma_broadcast_first(first0);
    last = ma_broadcast_first(last0);
    return segment;
}

// Fast 32-bit partial reductions (C8): 64-element i4/u4 sum fits in 64-bit
// long/ulong (10 shuffles vs 20), and min/max uses hardware simd_min/simd_max.
template <typename O>
static inline void ma_segment_partial_i4(constant MASegmentParams& p, device const O* offsets,
                                         device const uint* starts, device const int* values,
                                         device const uchar* validity, device ulong2* partials,
                                         device uint* counts, device uint* owners, uint tile, ushort group,
                                         ushort lane) {
    const ulong block = ulong(tile) * MA_GPU_SIMD_GROUPS + group;
    if (block >= p.blocks) return;
    ulong first = 0, last = 0;
    const uint segment = ma_segment_block_bounds<O>(p, offsets, starts, block, lane, first, last);
    const ulong row0 = first + lane;
    const bool in0 = row0 < last;
    const bool active0 = in0 && (!p.has_validity || ma_bit(validity, p.validity_bit + row0));
    const int v0 = in0 ? values[p.value_offset + row0] : 0;
    const ulong row1 = first + 32ul + lane;
    const bool in1 = row1 < last;
    const bool active1 = in1 && (!p.has_validity || ma_bit(validity, p.validity_bit + row1));
    const int v1 = in1 ? values[p.value_offset + row1] : 0;
    const uint valid = simd_sum(uint(active0) + uint(active1));
    if (valid == 0u) {
        if (lane == 0u) {
            partials[block] = ulong2(0ul, 0ul);
            counts[block] = 0u;
            owners[block] = segment;
        }
        return;
    }
    if (p.op == MA_SEGMENT_SUM_OP) {
        long sum = (active0 ? long(v0) : 0l) + (active1 ? long(v1) : 0l);
        for (ushort off = 16; off > 0; off >>= 1) sum += ma_segment_shuffle_down(sum, off);
        if (lane == 0u) {
            partials[block] = ma_wide(sum);
            counts[block] = valid;
            owners[block] = segment;
        }
    } else if (p.op == MA_SEGMENT_MIN_OP) {
        const int best = simd_min(min(active0 ? v0 : INT_MAX, active1 ? v1 : INT_MAX));
        if (lane == 0u) {
            partials[block] = ma_wide(best);
            counts[block] = valid;
            owners[block] = segment;
        }
    } else {
        const int best = simd_max(max(active0 ? v0 : INT_MIN, active1 ? v1 : INT_MIN));
        if (lane == 0u) {
            partials[block] = ma_wide(best);
            counts[block] = valid;
            owners[block] = segment;
        }
    }
}

template <typename O>
static inline void ma_segment_partial_u4(constant MASegmentParams& p, device const O* offsets,
                                         device const uint* starts, device const uint* values,
                                         device const uchar* validity, device ulong2* partials,
                                         device uint* counts, device uint* owners, uint tile, ushort group,
                                         ushort lane) {
    const ulong block = ulong(tile) * MA_GPU_SIMD_GROUPS + group;
    if (block >= p.blocks) return;
    ulong first = 0, last = 0;
    const uint segment = ma_segment_block_bounds<O>(p, offsets, starts, block, lane, first, last);
    const ulong row0 = first + lane;
    const bool in0 = row0 < last;
    const bool active0 = in0 && (!p.has_validity || ma_bit(validity, p.validity_bit + row0));
    const uint v0 = in0 ? values[p.value_offset + row0] : 0u;
    const ulong row1 = first + 32ul + lane;
    const bool in1 = row1 < last;
    const bool active1 = in1 && (!p.has_validity || ma_bit(validity, p.validity_bit + row1));
    const uint v1 = in1 ? values[p.value_offset + row1] : 0u;
    const uint valid = simd_sum(uint(active0) + uint(active1));
    if (valid == 0u) {
        if (lane == 0u) {
            partials[block] = ulong2(0ul, 0ul);
            counts[block] = 0u;
            owners[block] = segment;
        }
        return;
    }
    if (p.op == MA_SEGMENT_SUM_OP) {
        ulong sum = (active0 ? ulong(v0) : 0ul) + (active1 ? ulong(v1) : 0ul);
        for (ushort off = 16; off > 0; off >>= 1) sum += ma_segment_shuffle_down(sum, off);
        if (lane == 0u) {
            partials[block] = ma_wide(sum);
            counts[block] = valid;
            owners[block] = segment;
        }
    } else if (p.op == MA_SEGMENT_MIN_OP) {
        const uint best = simd_min(min(active0 ? v0 : UINT_MAX, active1 ? v1 : UINT_MAX));
        if (lane == 0u) {
            partials[block] = ma_wide(best);
            counts[block] = valid;
            owners[block] = segment;
        }
    } else {
        const uint best = simd_max(max(active0 ? v0 : 0u, active1 ? v1 : 0u));
        if (lane == 0u) {
            partials[block] = ma_wide(best);
            counts[block] = valid;
            owners[block] = segment;
        }
    }
}

template <typename O, typename T>
static inline void ma_segment_partial_64(constant MASegmentParams& p, device const O* offsets,
                                         device const uint* starts, device const T* values,
                                         device const uchar* validity, device ulong2* partials,
                                         device uint* counts, device uint* owners, uint tile, ushort group,
                                         ushort lane) {
    const ulong block = ulong(tile) * MA_GPU_SIMD_GROUPS + group;
    if (block >= p.blocks) return;
    ulong first = 0, last = 0;
    const uint segment = ma_segment_block_bounds<O>(p, offsets, starts, block, lane, first, last);
    const ulong row0 = first + lane;
    const bool in0 = row0 < last;
    const bool active0 = in0 && (!p.has_validity || ma_bit(validity, p.validity_bit + row0));
    const T v0 = in0 ? values[p.value_offset + row0] : T(0);
    const ulong row1 = first + 32ul + lane;
    const bool in1 = row1 < last;
    const bool active1 = in1 && (!p.has_validity || ma_bit(validity, p.validity_bit + row1));
    const T v1 = in1 ? values[p.value_offset + row1] : T(0);
    const uint valid = simd_sum(uint(active0) + uint(active1));
    if (valid == 0) {
        if (lane == 0) {
            partials[block] = ulong2(0, 0);
            counts[block] = 0;
            owners[block] = segment;
        }
        return;
    }
    if (p.op == MA_SEGMENT_SUM_OP) {
        ulong2 sum = ma_add128(active0 ? ma_wide(v0) : ulong2(0, 0),
                               active1 ? ma_wide(v1) : ulong2(0, 0));
        for (ushort offset = 16; offset > 0; offset >>= 1) {
            const ulong2 other(ma_segment_shuffle_down(sum.x, offset),
                               ma_segment_shuffle_down(sum.y, offset));
            sum = ma_add128(sum, other);
        }
        if (lane == 0) {
            partials[block] = sum;
            counts[block] = valid;
            owners[block] = segment;
        }
    } else {
        bool has = active0 || active1;
        T best = (active0 && active1) ? ma_better<T>(p.op, v0, v1) : (active0 ? v0 : v1);
        for (ushort offset = 16; offset > 0; offset >>= 1) {
            const bool other_has = simd_shuffle_down(uint(has), offset) != 0;
            const T other_best = ma_segment_shuffle_down(best, offset);
            if (other_has) {
                best = has ? ma_better<T>(p.op, best, other_best) : other_best;
                has = true;
            }
        }
        if (lane == 0) {
            partials[block] = ma_wide(best);
            counts[block] = valid;
            owners[block] = segment;
        }
    }
}

// Exact ADR 0006 float32 64-value leaf fold starting from -0.0f.
template <typename O>
static inline void ma_segment_partial_f4_impl(constant MASegmentParams& p, device const O* offsets,
                                              device const uint* starts, device const float* values,
                                              device const uchar* validity, device float* partials,
                                              device uint* counts, device uint* owners, uint tile, ushort group,
                                              ushort lane) {
    const ulong block = ulong(tile) * MA_GPU_SIMD_GROUPS + group;
    if (block >= p.blocks) return;
    ulong first = 0, last = 0;
    const uint segment = ma_segment_block_bounds<O>(p, offsets, starts, block, lane, first, last);
    const ulong row0 = first + lane;
    const bool in0 = row0 < last;
    const bool active0 = in0 && (!p.has_validity || ma_bit(validity, p.validity_bit + row0));
    const float v0 = in0 ? values[p.value_offset + row0] : 0.0f;
    const ulong row1 = first + 32ul + lane;
    const bool in1 = row1 < last;
    const bool active1 = in1 && (!p.has_validity || ma_bit(validity, p.validity_bit + row1));
    const float v1 = in1 ? values[p.value_offset + row1] : 0.0f;
    const uint mask0 = uint(ulong(simd_ballot(active0)));
    const uint mask1 = uint(ulong(simd_ballot(active1)));
    const uint valid = uint(popcount(mask0) + popcount(mask1));
    float partial = -0.0f;
    if (mask0 != 0u) {
        const uint bits0 = as_type<uint>(v0);
        const ushort stop0 = ushort(32u - clz(mask0));
        for (ushort k = ushort(ctz(mask0)); k < stop0; ++k) {
            const float x = as_type<float>(simd_broadcast(bits0, k));
            if ((mask0 >> k) & 1u) partial = ma_fadd32_ieee(partial, x);
        }
    }
    if (mask1 != 0u) {
        const uint bits1 = as_type<uint>(v1);
        const ushort stop1 = ushort(32u - clz(mask1));
        for (ushort k = ushort(ctz(mask1)); k < stop1; ++k) {
            const float x = as_type<float>(simd_broadcast(bits1, k));
            if ((mask1 >> k) & 1u) partial = ma_fadd32_ieee(partial, x);
        }
    }
    if (lane == 0) {
        partials[block] = partial;
        counts[block] = valid;
        owners[block] = segment;
    }
}

#define MA_SEGMENT_SIMD_ARGUMENTS                                                                               \
    uint tile [[threadgroup_position_in_grid]], ushort group [[simdgroup_index_in_threadgroup]],                \
        ushort lane [[thread_index_in_simdgroup]]
#define MA_SEGMENT_PARTIAL_32(NAME, FN, O, T)                                                                   \
    kernel void NAME(constant MASegmentParams& p [[buffer(0)]], device const O* offsets [[buffer(1)]],          \
                     device const uint* starts [[buffer(2)]], device const T* values [[buffer(3)]],             \
                     device const uchar* validity [[buffer(4)]], device ulong2* partials [[buffer(5)]],         \
                     device uint* counts [[buffer(6)]], device uint* owners [[buffer(7)]],                      \
                     MA_SEGMENT_SIMD_ARGUMENTS) {                                                               \
        FN<O>(p, offsets, starts, values, validity, partials, counts, owners, tile, group, lane);               \
    }
#define MA_SEGMENT_PARTIAL_64(NAME, O, T)                                                                       \
    kernel void NAME(constant MASegmentParams& p [[buffer(0)]], device const O* offsets [[buffer(1)]],          \
                     device const uint* starts [[buffer(2)]], device const T* values [[buffer(3)]],             \
                     device const uchar* validity [[buffer(4)]], device ulong2* partials [[buffer(5)]],         \
                     device uint* counts [[buffer(6)]], device uint* owners [[buffer(7)]],                      \
                     MA_SEGMENT_SIMD_ARGUMENTS) {                                                               \
        ma_segment_partial_64<O, T>(p, offsets, starts, values, validity, partials, counts, owners, tile,       \
                                    group, lane);                                                               \
    }
MA_SEGMENT_PARTIAL_32(ma_segment_partial_o4_i4, ma_segment_partial_i4, uint, int)
MA_SEGMENT_PARTIAL_64(ma_segment_partial_o4_i8, uint, long)
MA_SEGMENT_PARTIAL_32(ma_segment_partial_o4_u4, ma_segment_partial_u4, uint, uint)
MA_SEGMENT_PARTIAL_64(ma_segment_partial_o4_u8, uint, ulong)
MA_SEGMENT_PARTIAL_32(ma_segment_partial_o8_i4, ma_segment_partial_i4, ulong, int)
MA_SEGMENT_PARTIAL_64(ma_segment_partial_o8_i8, ulong, long)
MA_SEGMENT_PARTIAL_32(ma_segment_partial_o8_u4, ma_segment_partial_u4, ulong, uint)
MA_SEGMENT_PARTIAL_64(ma_segment_partial_o8_u8, ulong, ulong)

#define MA_SEGMENT_PARTIAL_F4(NAME, O)                                                                          \
    kernel void NAME(constant MASegmentParams& p [[buffer(0)]], device const O* offsets [[buffer(1)]],          \
                     device const uint* starts [[buffer(2)]], device const float* values [[buffer(3)]],         \
                     device const uchar* validity [[buffer(4)]], device float* partials [[buffer(5)]],          \
                     device uint* counts [[buffer(6)]], device uint* owners [[buffer(7)]],                      \
                     MA_SEGMENT_SIMD_ARGUMENTS) {                                                               \
        ma_segment_partial_f4_impl<O>(p, offsets, starts, values, validity, partials, counts, owners, tile,     \
                                      group, lane);                                                             \
    }
MA_SEGMENT_PARTIAL_F4(ma_segment_partial_o4_f4, uint)
MA_SEGMENT_PARTIAL_F4(ma_segment_partial_o8_f4, ulong)

template <typename T>
static inline ulong2 ma_combine_int(uint op, ulong2 left, uint left_count, ulong2 right, uint right_count) {
    if (op == MA_SEGMENT_SUM_OP) return ma_add128(left, right);
    if (right_count && !left_count) return right;
    if (right_count) return ma_wide(ma_better<T>(op, ma_decode<T>(left), ma_decode<T>(right)));
    return left;
}

// Single pairwise tree level (power-of-two stride: bitmask replaces %).
template <typename T>
static inline void ma_segment_level(constant MASegmentParams& p, device const uint* starts, device ulong2* partials,
                                    device uint* counts, device const uint* owners, uint block) {
    if (block >= p.blocks) return;
    const uint segment = owners[block];
    const ulong local = ulong(block) - ulong(starts[segment]);
    const ulong size = ulong(starts[segment + 1]) - ulong(starts[segment]);
    if ((local & (2ul * ulong(p.stride) - 1ul)) != 0ul || local + ulong(p.stride) >= size) return;
    const uint right = block + p.stride;
    const uint left_count = counts[block], right_count = counts[right];
    partials[block] = ma_combine_int<T>(p.op, partials[block], left_count, partials[right], right_count);
    counts[block] = left_count + right_count;
}

// 8-level (256-way) in-TG pairwise tree collapse (C8). Exact pairwise order
// matches 8 sequential ma_segment_level dispatches for every segment length.
// Static TG memory: 6,184 B (integers) / 3,112 B (float32), well under 16 KiB.
template <typename T>
static inline void ma_segment_level_tree256_int(constant MASegmentParams& p, device const uint* starts,
                                                device ulong2* partials, device uint* counts,
                                                device const uint* owners, threadgroup ulong2* tg_p,
                                                threadgroup uint* tg_c, threadgroup uint* tg_roots,
                                                threadgroup uint* simd_parts, threadgroup uint* tg_meta, uint tile,
                                                uint tid, ushort lane, ushort group) {
    const ulong S = ulong(p.stride);
    const ulong span = 256ul * S;
    const ulong b_first = ulong(tile) * span;
    if (b_first >= p.blocks) return;

    // Exact pigeonhole bijection: every root r in [b_first, b_first + span)
    // satisfies r + S < seg_end <= p.blocks, so probe = b_first + (tid+1)*S - 1
    // lands strictly inside r's segment for a unique tid in 0..255.
    const ulong probe = b_first + ulong(tid + 1u) * S - 1ul;
    bool is_root = false;
    uint my_root = 0u;
    uint my_seg_end = 0u;
    if (probe < p.blocks) {
        const uint seg = owners[probe];
        const ulong seg_start = ulong(starts[seg]);
        const ulong seg_end = ulong(starts[seg + 1u]);
        const ulong r = seg_start + ((probe - seg_start) & ~(span - 1ul));
        if (r >= b_first && (probe - r) < S && r + S < seg_end) {
            is_root = true;
            my_root = uint(r);
            my_seg_end = uint(seg_end);
        }
    }
    const uint root_excl = ma_tile_exclusive(uint(is_root), simd_parts, lane, group);
    if (tid == 0u) {
        uint tot = 0u;
        for (uint g = 0; g < MA_GPU_SIMD_GROUPS; ++g) tot += simd_parts[g];
        tg_meta[0] = tot;
        tg_meta[1] = UINT_MAX;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_roots = tg_meta[0];
    if (total_roots == 0u) return;

    uint coop_roots = 0u;
    if (S == 1ul && total_roots > 1u) {
        const ulong b = b_first + tid;
        const bool in_b = b < p.blocks;
        uint local = 0u, size = 0u;
        if (in_b) {
            const uint seg = owners[b];
            const uint ss = starts[seg];
            local = uint(b) - ss;
            size = starts[seg + 1u] - ss;
        }
        const bool crosses = is_root && (min(ulong(my_seg_end), b + 256ul) > b_first + 256ul);
        if (crosses) tg_meta[1] = uint(b);
        tg_p[tid] = in_b ? partials[b] : ulong2(0ul, 0ul);
        tg_c[tid] = in_b ? counts[b] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = 1u; d < 256u; d <<= 1u) {
            if (in_b && (local & (2u * d - 1u)) == 0u && local + d < size && tid + d < 256u) {
                const uint lc = tg_c[tid], rc = tg_c[tid + d];
                tg_p[tid] = ma_combine_int<T>(p.op, tg_p[tid], lc, tg_p[tid + d], rc);
                tg_c[tid] = lc + rc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (is_root && !crosses) {
            partials[b] = tg_p[tid];
            counts[b] = tg_c[tid];
        }
        if (tg_meta[1] == UINT_MAX) return;
        if (tid == 0u) tg_roots[0] = tg_meta[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        coop_roots = 1u;
    } else if (S > 1ul && total_roots > 1u) {
        // Handle 2-node roots inline without TG barriers; queue >=3-node roots.
        bool needs_coop = false;
        if (is_root) {
            if (ulong(my_root) + 2ul * S >= ulong(my_seg_end)) {
                const uint right = my_root + p.stride;
                const uint lc = counts[my_root], rc = counts[right];
                partials[my_root] = ma_combine_int<T>(p.op, partials[my_root], lc, partials[right], rc);
                counts[my_root] = lc + rc;
            } else {
                needs_coop = true;
            }
        }
        const uint cslot = ma_tile_exclusive(uint(needs_coop), simd_parts, lane, group);
        if (needs_coop) tg_roots[cslot] = my_root;
        if (tid == 0u) {
            uint tot = 0u;
            for (uint g = 0; g < MA_GPU_SIMD_GROUPS; ++g) tot += simd_parts[g];
            tg_meta[0] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        coop_roots = tg_meta[0];
    } else {
        if (is_root) tg_roots[root_excl] = my_root;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        coop_roots = total_roots;
    }

    for (uint ri = 0u; ri < coop_roots; ++ri) {
        const uint r = tg_roots[ri];
        const ulong seg_end = ulong(starts[owners[r] + 1u]);
        const ulong idx = ulong(r) + ulong(tid) * S;
        const bool valid_node = idx < seg_end;
        tg_p[tid] = valid_node ? partials[idx] : ulong2(0ul, 0ul);
        tg_c[tid] = valid_node ? counts[idx] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = 1u; d < 256u; d <<= 1u) {
            if ((tid & (2u * d - 1u)) == 0u && tid + d < 256u && ulong(r) + ulong(tid + d) * S < seg_end) {
                const uint lc = tg_c[tid], rc = tg_c[tid + d];
                tg_p[tid] = ma_combine_int<T>(p.op, tg_p[tid], lc, tg_p[tid + d], rc);
                tg_c[tid] = lc + rc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            partials[r] = tg_p[0];
            counts[r] = tg_c[0];
        }
        if (ri + 1u < coop_roots) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ma_segment_level_tree256_f4(constant MASegmentParams& p [[buffer(0)]],
                                        device const uint* starts [[buffer(1)]],
                                        device float* partials [[buffer(2)]],
                                        device uint* counts [[buffer(3)]],
                                        device const uint* owners [[buffer(4)]],
                                        MA_TILE_ARGUMENTS) {
    threadgroup float tg_p[MA_GPU_THREADS];
    threadgroup uint tg_c[MA_GPU_THREADS];
    threadgroup uint tg_roots[MA_GPU_THREADS];
    threadgroup uint simd_parts[MA_GPU_SIMD_GROUPS];
    threadgroup uint tg_meta[2];

    const ulong S = ulong(p.stride);
    const ulong span = 256ul * S;
    const ulong b_first = ulong(tile) * span;
    if (b_first >= p.blocks) return;

    const ulong probe = b_first + ulong(tid + 1u) * S - 1ul;
    bool is_root = false;
    uint my_root = 0u;
    uint my_seg_end = 0u;
    if (probe < p.blocks) {
        const uint seg = owners[probe];
        const ulong seg_start = ulong(starts[seg]);
        const ulong seg_end = ulong(starts[seg + 1u]);
        const ulong r = seg_start + ((probe - seg_start) & ~(span - 1ul));
        if (r >= b_first && (probe - r) < S && r + S < seg_end) {
            is_root = true;
            my_root = uint(r);
            my_seg_end = uint(seg_end);
        }
    }
    const uint root_excl = ma_tile_exclusive(uint(is_root), simd_parts, lane, group);
    if (tid == 0u) {
        uint tot = 0u;
        for (uint g = 0; g < MA_GPU_SIMD_GROUPS; ++g) tot += simd_parts[g];
        tg_meta[0] = tot;
        tg_meta[1] = UINT_MAX;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_roots = tg_meta[0];
    if (total_roots == 0u) return;

    uint coop_roots = 0u;
    if (S == 1ul && total_roots > 1u) {
        const ulong b = b_first + tid;
        const bool in_b = b < p.blocks;
        uint local = 0u, size = 0u;
        if (in_b) {
            const uint seg = owners[b];
            const uint ss = starts[seg];
            local = uint(b) - ss;
            size = starts[seg + 1u] - ss;
        }
        const bool crosses = is_root && (min(ulong(my_seg_end), b + 256ul) > b_first + 256ul);
        if (crosses) tg_meta[1] = uint(b);
        tg_p[tid] = in_b ? partials[b] : -0.0f;
        tg_c[tid] = in_b ? counts[b] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = 1u; d < 256u; d <<= 1u) {
            if (in_b && (local & (2u * d - 1u)) == 0u && local + d < size && tid + d < 256u) {
                tg_p[tid] = ma_fadd32_ieee(tg_p[tid], tg_p[tid + d]);
                tg_c[tid] = tg_c[tid] + tg_c[tid + d];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (is_root && !crosses) {
            partials[b] = tg_p[tid];
            counts[b] = tg_c[tid];
        }
        if (tg_meta[1] == UINT_MAX) return;
        if (tid == 0u) tg_roots[0] = tg_meta[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        coop_roots = 1u;
    } else if (S > 1ul && total_roots > 1u) {
        bool needs_coop = false;
        if (is_root) {
            if (ulong(my_root) + 2ul * S >= ulong(my_seg_end)) {
                const uint right = my_root + p.stride;
                partials[my_root] = ma_fadd32_ieee(partials[my_root], partials[right]);
                counts[my_root] = counts[my_root] + counts[right];
            } else {
                needs_coop = true;
            }
        }
        const uint cslot = ma_tile_exclusive(uint(needs_coop), simd_parts, lane, group);
        if (needs_coop) tg_roots[cslot] = my_root;
        if (tid == 0u) {
            uint tot = 0u;
            for (uint g = 0; g < MA_GPU_SIMD_GROUPS; ++g) tot += simd_parts[g];
            tg_meta[0] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        coop_roots = tg_meta[0];
    } else {
        if (is_root) tg_roots[root_excl] = my_root;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        coop_roots = total_roots;
    }

    for (uint ri = 0u; ri < coop_roots; ++ri) {
        const uint r = tg_roots[ri];
        const ulong seg_end = ulong(starts[owners[r] + 1u]);
        const ulong idx = ulong(r) + ulong(tid) * S;
        const bool valid_node = idx < seg_end;
        tg_p[tid] = valid_node ? partials[idx] : -0.0f;
        tg_c[tid] = valid_node ? counts[idx] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = 1u; d < 256u; d <<= 1u) {
            if ((tid & (2u * d - 1u)) == 0u && tid + d < 256u && ulong(r) + ulong(tid + d) * S < seg_end) {
                tg_p[tid] = ma_fadd32_ieee(tg_p[tid], tg_p[tid + d]);
                tg_c[tid] = tg_c[tid] + tg_c[tid + d];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            partials[r] = tg_p[0];
            counts[r] = tg_c[0];
        }
        if (ri + 1u < coop_roots) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline uint ma_segment_valid(device const uint* starts, device const uint* counts, ulong segment) {
    return starts[segment] == starts[segment + 1] ? 0u : counts[starts[segment]];
}
static inline bool ma_segment_null(constant MASegmentParams& p, uint valid) {
    return (p.op != MA_SEGMENT_SUM_OP && valid == 0) || ulong(valid) < p.min_count;
}
template <typename T, bool SIGNED>
static inline void ma_segment_check(constant MASegmentParams& p, device const uint* starts,
                                    device const ulong2* partials, device const uint* counts, device ulong* nulls,
                                    device atomic_uint* flags, threadgroup uint* parts, uint tile, uint tid,
                                    ushort lane, ushort group) {
    const ulong segment = ulong(tile) * MA_GPU_THREADS + tid;
    uint null_row = 0;
    bool ovf = false;
    if (segment < p.segments) {
        const uint valid = ma_segment_valid(starts, counts, segment);
        null_row = ma_segment_null(p, valid) ? 1 : 0;
        if (!null_row && valid && p.op == MA_SEGMENT_SUM_OP) {
            const ulong2 sum = partials[starts[segment]];
            const bool fits = SIGNED ? sum.y == ((sum.x >> 63) ? ~0ul : 0ul) : sum.y == 0;
            ovf = !fits;
        }
    }
    if (simd_any(ovf) && lane == 0u)
        atomic_fetch_or_explicit(flags, MA_GPU_ERROR_OVERFLOW, memory_order_relaxed);
    ma_tile_total(null_row, nulls, parts, tile, tid, lane, group);
}
template <typename T>
static inline void ma_segment_write(constant MASegmentParams& p, device const uint* starts,
                                    device const ulong2* partials, device const uint* counts, device T* output,
                                    uint segment) {
    if (segment >= p.segments) return;
    const uint valid = ma_segment_valid(starts, counts, segment);
    if (ma_segment_null(p, valid) || valid == 0) output[segment] = T(0);
    else if (p.op == MA_SEGMENT_SUM_OP) output[segment] = T(partials[starts[segment]].x);
    else output[segment] = ma_decode<T>(partials[starts[segment]]);
}
template <typename T>
static inline void ma_segment_write_valid(constant MASegmentParams& p, device const uint* starts,
                                          device const ulong2* partials, device const uint* counts,
                                          device T* output, device uint* out_validity, uint segment, ushort lane) {
    const bool active = segment < p.segments;
    bool is_valid = false;
    if (active) {
        const uint valid = ma_segment_valid(starts, counts, segment);
        const bool is_null = ma_segment_null(p, valid);
        is_valid = !is_null;
        if (is_null || valid == 0) output[segment] = T(0);
        else if (p.op == MA_SEGMENT_SUM_OP) output[segment] = T(partials[starts[segment]].x);
        else output[segment] = ma_decode<T>(partials[starts[segment]]);
    }
    const uint bits = uint(ulong(simd_ballot(is_valid)));
    if (lane == 0u && active) out_validity[segment >> 5] = bits;
}
#define MA_SEGMENT_TYPE(LEVEL, TREE, CHECK, WRITE, WRITE_V, T, SIGNED)                                          \
    kernel void LEVEL(constant MASegmentParams& p [[buffer(0)]], device const uint* starts [[buffer(1)]],       \
                      device ulong2* partials [[buffer(2)]], device uint* counts [[buffer(3)]],                 \
                      device const uint* owners [[buffer(4)]], uint block [[thread_position_in_grid]]) {        \
        ma_segment_level<T>(p, starts, partials, counts, owners, block);                                        \
    }                                                                                                           \
    kernel void TREE(constant MASegmentParams& p [[buffer(0)]], device const uint* starts [[buffer(1)]],        \
                     device ulong2* partials [[buffer(2)]], device uint* counts [[buffer(3)]],                  \
                     device const uint* owners [[buffer(4)]], MA_TILE_ARGUMENTS) {                              \
        threadgroup ulong2 tg_p[MA_GPU_THREADS];                                                                \
        threadgroup uint tg_c[MA_GPU_THREADS];                                                                  \
        threadgroup uint tg_roots[MA_GPU_THREADS];                                                              \
        threadgroup uint simd_parts[MA_GPU_SIMD_GROUPS];                                                        \
        threadgroup uint tg_meta[2];                                                                            \
        ma_segment_level_tree256_int<T>(p, starts, partials, counts, owners, tg_p, tg_c, tg_roots, simd_parts,  \
                                        tg_meta, tile, tid, lane, group);                                       \
    }                                                                                                           \
    kernel void CHECK(constant MASegmentParams& p [[buffer(0)]], device const uint* starts [[buffer(1)]],       \
                      device const ulong2* partials [[buffer(2)]], device const uint* counts [[buffer(3)]],     \
                      device ulong* nulls [[buffer(4)]], device atomic_uint* flags [[buffer(5)]],               \
                      MA_TILE_ARGUMENTS) {                                                                      \
        threadgroup uint parts[MA_GPU_SIMD_GROUPS];                                                             \
        ma_segment_check<T, SIGNED>(p, starts, partials, counts, nulls, flags, parts, tile, tid, lane, group);  \
    }                                                                                                           \
    kernel void WRITE(constant MASegmentParams& p [[buffer(0)]], device const uint* starts [[buffer(1)]],       \
                      device const ulong2* partials [[buffer(2)]], device const uint* counts [[buffer(3)]],     \
                      device T* output [[buffer(4)]], uint segment [[thread_position_in_grid]]) {               \
        ma_segment_write<T>(p, starts, partials, counts, output, segment);                                      \
    }                                                                                                           \
    kernel void WRITE_V(constant MASegmentParams& p [[buffer(0)]], device const uint* starts [[buffer(1)]],     \
                        device const ulong2* partials [[buffer(2)]], device const uint* counts [[buffer(3)]],   \
                        device T* output [[buffer(4)]], device uint* out_validity [[buffer(5)]],                \
                        uint segment [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {  \
        ma_segment_write_valid<T>(p, starts, partials, counts, output, out_validity, segment, lane);            \
    }
MA_SEGMENT_TYPE(ma_segment_level_i4, ma_segment_level_tree256_i4, ma_segment_check_i4, ma_segment_write_i4,
                ma_segment_write_valid_i4, int, true)
MA_SEGMENT_TYPE(ma_segment_level_i8, ma_segment_level_tree256_i8, ma_segment_check_i8, ma_segment_write_i8,
                ma_segment_write_valid_i8, long, true)
MA_SEGMENT_TYPE(ma_segment_level_u4, ma_segment_level_tree256_u4, ma_segment_check_u4, ma_segment_write_u4,
                ma_segment_write_valid_u4, uint, false)
MA_SEGMENT_TYPE(ma_segment_level_u8, ma_segment_level_tree256_u8, ma_segment_check_u8, ma_segment_write_u8,
                ma_segment_write_valid_u8, ulong, false)

kernel void ma_segment_write_sum(constant MASegmentParams& p [[buffer(0)]], device const uint* starts [[buffer(1)]],
                                 device const ulong2* partials [[buffer(2)]], device const uint* counts [[buffer(3)]],
                                 device ulong* output [[buffer(4)]], uint segment [[thread_position_in_grid]]) {
    ma_segment_write<ulong>(p, starts, partials, counts, output, segment);
}
kernel void ma_segment_write_valid_sum(constant MASegmentParams& p [[buffer(0)]],
                                       device const uint* starts [[buffer(1)]],
                                       device const ulong2* partials [[buffer(2)]],
                                       device const uint* counts [[buffer(3)]],
                                       device ulong* output [[buffer(4)]],
                                       device uint* out_validity [[buffer(5)]],
                                       uint segment [[thread_position_in_grid]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    ma_segment_write_valid<ulong>(p, starts, partials, counts, output, out_validity, segment, lane);
}

kernel void ma_segment_level_f4(constant MASegmentParams& p [[buffer(0)]], device const uint* starts [[buffer(1)]],
                                device float* partials [[buffer(2)]], device uint* counts [[buffer(3)]],
                                device const uint* owners [[buffer(4)]], uint block [[thread_position_in_grid]]) {
    if (block >= p.blocks) return;
    const uint segment = owners[block];
    const ulong local = ulong(block) - ulong(starts[segment]);
    const ulong size = ulong(starts[segment + 1]) - ulong(starts[segment]);
    if ((local & (2ul * ulong(p.stride) - 1ul)) != 0ul || local + ulong(p.stride) >= size) return;
    const uint right = block + p.stride;
    partials[block] = ma_fadd32_ieee(partials[block], partials[right]);
    counts[block] = counts[block] + counts[right];
}
kernel void ma_segment_check_f4(constant MASegmentParams& p [[buffer(0)]], device const uint* starts [[buffer(1)]],
                                device const uint* counts [[buffer(2)]], device ulong* nulls [[buffer(3)]],
                                MA_TILE_ARGUMENTS) {
    threadgroup uint parts[MA_GPU_SIMD_GROUPS];
    const ulong segment = ulong(tile) * MA_GPU_THREADS + tid;
    uint null_row = 0;
    if (segment < p.segments) {
        const uint valid = ma_segment_valid(starts, counts, segment);
        null_row = ma_segment_null(p, valid) ? 1 : 0;
    }
    ma_tile_total(null_row, nulls, parts, tile, tid, lane, group);
}
static inline float ma_canonical_f4(float value) {
    return (as_type<uint>(value) & 0x7fffffffu) > 0x7f800000u ? as_type<float>(0x7fc00000u) : value;
}
kernel void ma_segment_write_f4(constant MASegmentParams& p [[buffer(0)]], device const uint* starts [[buffer(1)]],
                                device const float* partials [[buffer(2)]], device const uint* counts [[buffer(3)]],
                                device float* output [[buffer(4)]], uint segment [[thread_position_in_grid]]) {
    if (segment >= p.segments) return;
    const uint valid = ma_segment_valid(starts, counts, segment);
    if (ma_segment_null(p, valid) || valid == 0) output[segment] = 0.0f;
    else output[segment] = ma_canonical_f4(partials[starts[segment]]);
}
kernel void ma_segment_write_valid_f4(constant MASegmentParams& p [[buffer(0)]],
                                      device const uint* starts [[buffer(1)]],
                                      device const float* partials [[buffer(2)]],
                                      device const uint* counts [[buffer(3)]],
                                      device float* output [[buffer(4)]],
                                      device uint* out_validity [[buffer(5)]],
                                      uint segment [[thread_position_in_grid]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    const bool active = segment < p.segments;
    bool is_valid = false;
    if (active) {
        const uint valid = ma_segment_valid(starts, counts, segment);
        const bool is_null = ma_segment_null(p, valid);
        is_valid = !is_null;
        if (is_null || valid == 0) output[segment] = 0.0f;
        else output[segment] = ma_canonical_f4(partials[starts[segment]]);
    }
    const uint bits = uint(ulong(simd_ballot(is_valid)));
    if (lane == 0u && active) out_validity[segment >> 5] = bits;
}
