// construction.metal - histogram, gather by unsigned indices, COO
// symmetrization, CSR checks, segment boundaries and integer segment
// reductions (ADR 0006).
//
// Every route checks its inputs first and leaves flags or first failing rows
// for the host, which reserves outputs only after reading them. Compactions
// count entries per 256-row tile, scan the tile totals with scan.metal, then
// recompute each row's place within its tile. Binding tables: ma_kernels.h.
#include "ma_msl.h"
#include "ma_kernels.h"

// Writes the threadgroup's total of a per-thread count to totals[tile]. Every
// thread calls it with the kernel's array of MA_GPU_SIMD_GROUPS parts.
inline void ma_tile_total(uint value, device ulong* totals, threadgroup uint* parts, uint tile, uint tid,
                          ushort lane, ushort group) {
    const uint part = simd_sum(value);
    if (lane == 0) parts[group] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        ulong total = 0;
        for (uint index = 0; index < MA_GPU_SIMD_GROUPS; ++index) total += parts[index];
        totals[tile] = total;
    }
}
// The sum of a per-thread count over earlier threads of the threadgroup.
// Every thread calls it with the kernel's array of MA_GPU_SIMD_GROUPS parts.
inline uint ma_tile_exclusive(uint value, threadgroup uint* parts, ushort lane, ushort group) {
    const uint inclusive = simd_prefix_inclusive_sum(value);
    if (lane == MA_GPU_SIMD_WIDTH - 1) parts[group] = inclusive;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = inclusive - value;
    for (ushort other = 0; other < group; ++other) before += parts[other];
    return before;
}

// ---- histogram -------------------------------------------------------------

template <typename K>
inline void ma_histogram_check(constant MAHistogramParams& p, device const K* keys, device atomic_uint* flags,
                               uint index) {
    if (index < p.count && ulong(keys[p.key_offset + index]) >= p.bins)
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
// not serialize on one counter.
template <typename K>
inline void ma_histogram_count(constant MAHistogramParams& p, device const K* keys, device atomic_uint* counts,
                               uint index) {
    if (index >= p.count) return;
    const K key = keys[p.key_offset + index];
    const K leader = ma_broadcast_first(key);
    const bool same = key == leader;
    const uint lanes = uint(popcount(ulong(simd_ballot(same))));
    if (!same) atomic_fetch_add_explicit(&counts[ulong(key) * p.stride], 1, memory_order_relaxed);
    else if (simd_is_first()) atomic_fetch_add_explicit(&counts[ulong(leader) * p.stride], lanes, memory_order_relaxed);
}
#define MA_HISTOGRAM(CHECK, COUNT, KEY)                                                                         \
    kernel void CHECK(constant MAHistogramParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],       \
                      device atomic_uint* flags [[buffer(2)]], uint index [[thread_position_in_grid]]) {       \
        ma_histogram_check<KEY>(p, keys, flags, index);                                                         \
    }                                                                                                           \
    kernel void COUNT(constant MAHistogramParams& p [[buffer(0)]], device const KEY* keys [[buffer(1)]],       \
                      device atomic_uint* counts [[buffer(2)]], uint index [[thread_position_in_grid]]) {      \
        ma_histogram_count<KEY>(p, keys, counts, index);                                                        \
    }
MA_HISTOGRAM(ma_histogram_check_k4, ma_histogram_count_k4, uint)
MA_HISTOGRAM(ma_histogram_check_k8, ma_histogram_count_k8, ulong)

// ---- gather ----------------------------------------------------------------

template <typename I>
inline void ma_gather_check(constant MAIndexGatherParams& p, device const I* indices, device atomic_uint* flags,
                            uint index) {
    if (index < p.count && ulong(indices[p.index_offset + index]) >= p.source_rows)
        atomic_fetch_or_explicit(flags, MA_GPU_ERROR_RANGE, memory_order_relaxed);
}
#define MA_GATHER_CHECK(NAME, INDEX)                                                                            \
    kernel void NAME(constant MAIndexGatherParams& p [[buffer(0)]], device const INDEX* indices [[buffer(1)]], \
                     device atomic_uint* flags [[buffer(2)]], uint index [[thread_position_in_grid]]) {        \
        ma_gather_check<INDEX>(p, indices, flags, index);                                                       \
    }
MA_GATHER_CHECK(ma_gather_check_i4, uint)
MA_GATHER_CHECK(ma_gather_check_i8, ulong)
#define MA_GATHER(NAME, INDEX, VALUE)                                                                           \
    kernel void NAME(constant MAIndexGatherParams& p [[buffer(0)]], device const INDEX* indices [[buffer(1)]], \
                     device const VALUE* values [[buffer(2)]], device VALUE* output [[buffer(3)]],             \
                     uint index [[thread_position_in_grid]]) {                                                  \
        if (index < p.count) output[index] = values[p.value_offset + ulong(indices[p.index_offset + index])];  \
    }
MA_GATHER(ma_gather_i4_w1, uint, uchar)
MA_GATHER(ma_gather_i4_w2, uint, ushort)
MA_GATHER(ma_gather_i4_w4, uint, uint)
MA_GATHER(ma_gather_i4_w8, uint, ulong)
MA_GATHER(ma_gather_i4_w16, uint, ulong2)
MA_GATHER(ma_gather_i8_w1, ulong, uchar)
MA_GATHER(ma_gather_i8_w2, ulong, ushort)
MA_GATHER(ma_gather_i8_w4, ulong, uint)
MA_GATHER(ma_gather_i8_w8, ulong, ulong)
MA_GATHER(ma_gather_i8_w16, ulong, ulong2)

// ---- COO symmetrization ----------------------------------------------------

// Checks endpoints and counts self-loops (flags[1]), so the host can check
// the entry limit before any tile-sized scratch exists.
template <typename E>
inline void ma_symmetrize_check(constant MASymmetrizeParams& p, device const E* rows, device const E* columns,
                                device atomic_uint* flags, uint index) {
    bool loop = false;
    if (index < p.count) {
        const E source = rows[p.row_offset + index], target = columns[p.column_offset + index];
        if (ulong(source) >= p.vertices || ulong(target) >= p.vertices)
            atomic_fetch_or_explicit(flags, MA_GPU_ERROR_RANGE, memory_order_relaxed);
        loop = source == target;
    }
    const uint loops = uint(popcount(ulong(simd_ballot(loop))));
    if (loops && simd_is_first()) atomic_fetch_add_explicit(&flags[1], loops, memory_order_relaxed);
}
// Counts the tile's entries: one per self-loop, else two.
template <typename E>
inline void ma_symmetrize_count(constant MASymmetrizeParams& p, device const E* rows, device const E* columns,
                                device ulong* totals, threadgroup uint* parts, uint tile, uint tid, ushort lane,
                                ushort group) {
    const ulong index = ulong(tile) * MA_GPU_THREADS + tid;
    uint entries = 0;
    if (index < p.count) entries = rows[p.row_offset + index] == columns[p.column_offset + index] ? 1 : 2;
    ma_tile_total(entries, totals, parts, tile, tid, lane, group);
}
// The first output slot of this thread's input row, and its entry count.
template <typename E>
inline uint ma_symmetrize_slot(constant MASymmetrizeParams& p, device const E* rows, device const E* columns,
                               device const ulong* starts, threadgroup uint* parts, uint tile, uint tid,
                               ushort lane, ushort group, thread E& source, thread E& target, thread ulong& slot) {
    const ulong index = ulong(tile) * MA_GPU_THREADS + tid;
    uint entries = 0;
    source = target = E(0);
    if (index < p.count) {
        source = rows[p.row_offset + index];
        target = columns[p.column_offset + index];
        entries = source == target ? 1 : 2;
    }
    slot = starts[tile] + ma_tile_exclusive(entries, parts, lane, group);
    return entries;
}
template <typename E, typename D>
inline void ma_symmetrize_emit(constant MASymmetrizeParams& p, device const E* rows, device const E* columns,
                               device const ulong* starts, device E* out_rows, device E* out_columns, device D* ids,
                               threadgroup uint* parts, uint tile, uint tid, ushort lane, ushort group) {
    E source, target;
    ulong slot;
    const uint entries = ma_symmetrize_slot<E>(p, rows, columns, starts, parts, tile, tid, lane, group, source,
                                               target, slot);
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
template <typename E, typename V>
inline void ma_symmetrize_values(constant MASymmetrizeParams& p, device const E* rows, device const E* columns,
                                 device const ulong* starts, device const V* values, device V* out_values,
                                 threadgroup uint* parts, uint tile, uint tid, ushort lane, ushort group) {
    E source, target;
    ulong slot;
    const uint entries = ma_symmetrize_slot<E>(p, rows, columns, starts, parts, tile, tid, lane, group, source,
                                               target, slot);
    if (entries == 0) return;
    const V value = values[p.value_offset + ulong(tile) * MA_GPU_THREADS + tid];
    out_values[slot] = value;
    if (entries == 2) out_values[slot + 1] = value;
}
#define MA_TILE_ARGUMENTS                                                                                        \
    uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                      \
        ushort lane [[thread_index_in_simdgroup]], ushort group [[simdgroup_index_in_threadgroup]]
#define MA_SYMMETRIZE_COUNT(CHECK, NAME, E)                                                                      \
    kernel void CHECK(constant MASymmetrizeParams& p [[buffer(0)]], device const E* rows [[buffer(1)]],         \
                      device const E* columns [[buffer(2)]], device atomic_uint* flags [[buffer(3)]],           \
                      uint index [[thread_position_in_grid]]) {                                                  \
        ma_symmetrize_check<E>(p, rows, columns, flags, index);                                                  \
    }                                                                                                            \
    kernel void NAME(constant MASymmetrizeParams& p [[buffer(0)]], device const E* rows [[buffer(1)]],          \
                     device const E* columns [[buffer(2)]], device ulong* totals [[buffer(3)]],                 \
                     MA_TILE_ARGUMENTS) {                                                                        \
        threadgroup uint parts[MA_GPU_SIMD_GROUPS];                                                              \
        ma_symmetrize_count<E>(p, rows, columns, totals, parts, tile, tid, lane, group);                         \
    }
MA_SYMMETRIZE_COUNT(ma_symmetrize_check_e4, ma_symmetrize_count_e4, uint)
MA_SYMMETRIZE_COUNT(ma_symmetrize_check_e8, ma_symmetrize_count_e8, ulong)
#define MA_SYMMETRIZE_EMIT(NAME, E, D)                                                                           \
    kernel void NAME(constant MASymmetrizeParams& p [[buffer(0)]], device const E* rows [[buffer(1)]],          \
                     device const E* columns [[buffer(2)]], device const ulong* starts [[buffer(3)]],           \
                     device E* out_rows [[buffer(4)]], device E* out_columns [[buffer(5)]],                      \
                     device D* ids [[buffer(6)]], MA_TILE_ARGUMENTS) {                                           \
        threadgroup uint parts[MA_GPU_SIMD_GROUPS];                                                              \
        ma_symmetrize_emit<E, D>(p, rows, columns, starts, out_rows, out_columns, ids, parts, tile, tid, lane,   \
                                 group);                                                                         \
    }
MA_SYMMETRIZE_EMIT(ma_symmetrize_emit_e4_d4, uint, uint)
MA_SYMMETRIZE_EMIT(ma_symmetrize_emit_e4_d8, uint, ulong)
MA_SYMMETRIZE_EMIT(ma_symmetrize_emit_e8_d4, ulong, uint)
MA_SYMMETRIZE_EMIT(ma_symmetrize_emit_e8_d8, ulong, ulong)
#define MA_SYMMETRIZE_VALUES(NAME, E, V)                                                                         \
    kernel void NAME(constant MASymmetrizeParams& p [[buffer(0)]], device const E* rows [[buffer(1)]],          \
                     device const E* columns [[buffer(2)]], device const ulong* starts [[buffer(3)]],           \
                     device const V* values [[buffer(4)]], device V* out_values [[buffer(5)]],                   \
                     MA_TILE_ARGUMENTS) {                                                                        \
        threadgroup uint parts[MA_GPU_SIMD_GROUPS];                                                              \
        ma_symmetrize_values<E, V>(p, rows, columns, starts, values, out_values, parts, tile, tid, lane, group); \
    }
MA_SYMMETRIZE_VALUES(ma_symmetrize_values_e4_w1, uint, uchar)
MA_SYMMETRIZE_VALUES(ma_symmetrize_values_e4_w2, uint, ushort)
MA_SYMMETRIZE_VALUES(ma_symmetrize_values_e4_w4, uint, uint)
MA_SYMMETRIZE_VALUES(ma_symmetrize_values_e4_w8, uint, ulong)
MA_SYMMETRIZE_VALUES(ma_symmetrize_values_e4_w16, uint, ulong2)
MA_SYMMETRIZE_VALUES(ma_symmetrize_values_e8_w1, ulong, uchar)
MA_SYMMETRIZE_VALUES(ma_symmetrize_values_e8_w2, ulong, ushort)
MA_SYMMETRIZE_VALUES(ma_symmetrize_values_e8_w4, ulong, uint)
MA_SYMMETRIZE_VALUES(ma_symmetrize_values_e8_w8, ulong, ulong)
MA_SYMMETRIZE_VALUES(ma_symmetrize_values_e8_w16, ulong, ulong2)

// ---- CSR checks ------------------------------------------------------------

// Records the first row whose key fails and the first whose column fails, so
// the host reports whichever a sequential scan meets first.
template <typename R, typename C>
inline void ma_csr_check(constant MACsrParams& p, device const R* rows, device const C* columns,
                         device atomic_uint* first, uint index) {
    if (index >= p.count) return;
    if (ulong(rows[p.row_offset + index]) >= p.num_rows)
        atomic_fetch_min_explicit(&first[0], index, memory_order_relaxed);
    if (ulong(columns[p.column_offset + index]) >= p.num_columns)
        atomic_fetch_min_explicit(&first[1], index, memory_order_relaxed);
}
#define MA_CSR_CHECK(NAME, R, C)                                                                                 \
    kernel void NAME(constant MACsrParams& p [[buffer(0)]], device const R* rows [[buffer(1)]],                 \
                     device const C* columns [[buffer(2)]], device atomic_uint* first [[buffer(3)]],            \
                     uint index [[thread_position_in_grid]]) {                                                   \
        ma_csr_check<R, C>(p, rows, columns, first, index);                                                      \
    }
MA_CSR_CHECK(ma_csr_check_r4_c4, uint, uint)
MA_CSR_CHECK(ma_csr_check_r4_c8, uint, ulong)
MA_CSR_CHECK(ma_csr_check_r8_c4, ulong, uint)
MA_CSR_CHECK(ma_csr_check_r8_c8, ulong, ulong)

// ---- segment boundaries ----------------------------------------------------

template <typename K> inline bool ma_differ(K left, K right) { return left != right; }
inline bool ma_differ(ulong2 left, ulong2 right) { return any(left != right); }
template <typename K>
inline uint ma_run_start(constant MABoundaryParams& p, device const K* keys, ulong index) {
    if (index >= p.count) return 0;
    return index == 0 || ma_differ(keys[p.key_offset + index], keys[p.key_offset + index - 1]) ? 1 : 0;
}
#define MA_BOUNDARIES(COUNT, EMIT, K)                                                                            \
    kernel void COUNT(constant MABoundaryParams& p [[buffer(0)]], device const K* keys [[buffer(1)]],           \
                      device ulong* totals [[buffer(2)]], MA_TILE_ARGUMENTS) {                                   \
        threadgroup uint parts[MA_GPU_SIMD_GROUPS];                                                              \
        const uint start = ma_run_start<K>(p, keys, ulong(tile) * MA_GPU_THREADS + tid);                         \
        ma_tile_total(start, totals, parts, tile, tid, lane, group);                                             \
    }                                                                                                            \
    kernel void EMIT(constant MABoundaryParams& p [[buffer(0)]], device const K* keys [[buffer(1)]],            \
                     device const ulong* starts [[buffer(2)]], device ulong* output [[buffer(3)]],              \
                     MA_TILE_ARGUMENTS) {                                                                        \
        threadgroup uint parts[MA_GPU_SIMD_GROUPS];                                                              \
        const ulong index = ulong(tile) * MA_GPU_THREADS + tid;                                                  \
        const uint start = ma_run_start<K>(p, keys, index);                                                      \
        const ulong slot = starts[tile] + ma_tile_exclusive(start, parts, lane, group);                          \
        if (start) output[slot] = index;                                                                         \
    }
MA_BOUNDARIES(ma_boundary_count_w1, ma_boundary_emit_w1, uchar)
MA_BOUNDARIES(ma_boundary_count_w2, ma_boundary_emit_w2, ushort)
MA_BOUNDARIES(ma_boundary_count_w4, ma_boundary_emit_w4, uint)
MA_BOUNDARIES(ma_boundary_count_w8, ma_boundary_emit_w8, ulong)
MA_BOUNDARIES(ma_boundary_count_w16, ma_boundary_emit_w16, ulong2)

// ---- integer segment reductions --------------------------------------------

// Checks that offsets never decrease, before any per-segment scratch exists.
template <typename O>
inline void ma_segment_order(constant MASegmentParams& p, device const O* offsets, device atomic_uint* flags,
                             uint segment) {
    if (segment < p.segments && offsets[p.offsets_offset + segment + 1] < offsets[p.offsets_offset + segment])
        atomic_fetch_or_explicit(flags, MA_GPU_ERROR_ORDER, memory_order_relaxed);
}
// Counts each segment's 64-value blocks, and the most in one segment.
template <typename O>
inline void ma_segment_blocks(constant MASegmentParams& p, device const O* offsets, device ulong* blocks,
                              device atomic_uint* most, uint segment) {
    if (segment >= p.segments) return;
    const ulong begin = offsets[p.offsets_offset + segment], end = offsets[p.offsets_offset + segment + 1];
    const ulong count = (end - begin + 63) / 64;
    blocks[segment] = count;
    atomic_fetch_max_explicit(most, uint(count), memory_order_relaxed); // below 2^26 once checked
}
#define MA_SEGMENT_BLOCKS(ORDER, NAME, O)                                                                        \
    kernel void ORDER(constant MASegmentParams& p [[buffer(0)]], device const O* offsets [[buffer(1)]],         \
                      device atomic_uint* flags [[buffer(2)]], uint segment [[thread_position_in_grid]]) {      \
        ma_segment_order<O>(p, offsets, flags, segment);                                                         \
    }                                                                                                            \
    kernel void NAME(constant MASegmentParams& p [[buffer(0)]], device const O* offsets [[buffer(1)]],          \
                     device ulong* blocks [[buffer(2)]], device atomic_uint* most [[buffer(3)]],                \
                     uint segment [[thread_position_in_grid]]) {                                                 \
        ma_segment_blocks<O>(p, offsets, blocks, most, segment);                                                 \
    }
MA_SEGMENT_BLOCKS(ma_segment_order_o4, ma_segment_blocks_o4, uint)
MA_SEGMENT_BLOCKS(ma_segment_order_o8, ma_segment_blocks_o8, ulong)

// The segment owning a block: the last s with starts[s] <= block, which is
// nonempty because starts[s + 1] > block.
inline uint ma_segment_of(device const ulong* starts, ulong segments, ulong block) {
    ulong low = 0, high = segments;
    while (high - low > 1) {
        const ulong middle = (low + high) / 2;
        if (starts[middle] <= block) low = middle;
        else high = middle;
    }
    return uint(low);
}
// 128-bit two's-complement sums: fewer than 2^32 values below 2^64 in
// magnitude cannot wrap them.
inline ulong2 ma_add128(ulong2 left, ulong2 right) {
    const ulong lo = left.x + right.x;
    return ulong2(lo, left.y + right.y + (lo < left.x ? 1ul : 0ul));
}
inline ulong2 ma_wide(int value) { return ulong2(as_type<ulong>(long(value)), value < 0 ? ~0ul : 0ul); }
inline ulong2 ma_wide(long value) { return ulong2(as_type<ulong>(value), value < 0 ? ~0ul : 0ul); }
inline ulong2 ma_wide(uint value) { return ulong2(ulong(value), 0); }
inline ulong2 ma_wide(ulong value) { return ulong2(value, 0); }
// A min or max travels sign-extended in x, so decoding truncates exactly.
template <typename T> inline T ma_decode(ulong2 partial) { return T(as_type<long>(partial.x)); }
template <> inline ulong ma_decode<ulong>(ulong2 partial) { return partial.x; }
template <> inline uint ma_decode<uint>(ulong2 partial) { return uint(partial.x); }
template <typename T> inline T ma_better(uint op, T left, T right) {
    return op == MA_SEGMENT_MIN_OP ? (right < left ? right : left) : (left < right ? right : left);
}

template <typename O, typename T>
inline void ma_segment_partial(constant MASegmentParams& p, device const O* offsets, device const ulong* starts,
                               device const T* values, device const uchar* validity, device ulong2* partials,
                               device uint* counts, device uint* owners, uint block) {
    if (block >= p.blocks) return;
    const uint segment = ma_segment_of(starts, p.segments, block);
    const ulong first = ulong(offsets[p.offsets_offset + segment]) + (block - starts[segment]) * 64;
    const ulong end = offsets[p.offsets_offset + segment + 1], last = first + 64 < end ? first + 64 : end;
    ulong2 partial = ulong2(0, 0);
    T best = T(0);
    uint valid = 0;
    for (ulong row = first; row < last; ++row) {
        if (p.has_validity && !ma_bit(validity, p.validity_bit + row)) continue;
        const T value = values[p.value_offset + row];
        if (p.op == MA_SEGMENT_SUM_OP) partial = ma_add128(partial, ma_wide(value));
        else best = valid ? ma_better<T>(p.op, best, value) : value;
        ++valid;
    }
    if (p.op != MA_SEGMENT_SUM_OP) partial = ma_wide(best);
    partials[block] = partial;
    counts[block] = valid;
    owners[block] = segment;
}
#define MA_SEGMENT_PARTIAL(NAME, O, T)                                                                           \
    kernel void NAME(constant MASegmentParams& p [[buffer(0)]], device const O* offsets [[buffer(1)]],          \
                     device const ulong* starts [[buffer(2)]], device const T* values [[buffer(3)]],            \
                     device const uchar* validity [[buffer(4)]], device ulong2* partials [[buffer(5)]],         \
                     device uint* counts [[buffer(6)]], device uint* owners [[buffer(7)]],                       \
                     uint block [[thread_position_in_grid]]) {                                                   \
        ma_segment_partial<O, T>(p, offsets, starts, values, validity, partials, counts, owners, block);         \
    }
MA_SEGMENT_PARTIAL(ma_segment_partial_o4_i4, uint, int)
MA_SEGMENT_PARTIAL(ma_segment_partial_o4_i8, uint, long)
MA_SEGMENT_PARTIAL(ma_segment_partial_o4_u4, uint, uint)
MA_SEGMENT_PARTIAL(ma_segment_partial_o4_u8, uint, ulong)
MA_SEGMENT_PARTIAL(ma_segment_partial_o8_i4, ulong, int)
MA_SEGMENT_PARTIAL(ma_segment_partial_o8_i8, ulong, long)
MA_SEGMENT_PARTIAL(ma_segment_partial_o8_u4, ulong, uint)
MA_SEGMENT_PARTIAL(ma_segment_partial_o8_u8, ulong, ulong)

// One level of each segment's pairwise tree: node k (a multiple of 2 * stride
// within its segment) absorbs node k + stride.
template <typename T>
inline void ma_segment_level(constant MASegmentParams& p, device const ulong* starts, device ulong2* partials,
                             device uint* counts, device const uint* owners, uint block) {
    if (block >= p.blocks) return;
    const uint segment = owners[block];
    const ulong local = block - starts[segment], size = starts[segment + 1] - starts[segment];
    if (local % (2ul * p.stride) != 0 || local + p.stride >= size) return;
    const uint right = block + p.stride;
    const uint left_count = counts[block], right_count = counts[right];
    if (p.op == MA_SEGMENT_SUM_OP) partials[block] = ma_add128(partials[block], partials[right]);
    else if (right_count && !left_count) partials[block] = partials[right];
    else if (right_count)
        partials[block] = ma_wide(ma_better<T>(p.op, ma_decode<T>(partials[block]), ma_decode<T>(partials[right])));
    counts[block] = left_count + right_count;
}
// A segment's valid count, from its first block; zero without blocks.
inline uint ma_segment_valid(device const ulong* starts, device const uint* counts, ulong segment) {
    return starts[segment] == starts[segment + 1] ? 0 : counts[starts[segment]];
}
inline bool ma_segment_null(constant MASegmentParams& p, uint valid) {
    return (p.op != MA_SEGMENT_SUM_OP && valid == 0) || ulong(valid) < p.min_count;
}
// Counts null segments per 256 and flags sums outside the 64-bit result type.
template <typename T, bool SIGNED>
inline void ma_segment_check(constant MASegmentParams& p, device const ulong* starts, device const ulong2* partials,
                             device const uint* counts, device ulong* nulls, device atomic_uint* flags,
                             threadgroup uint* parts, uint tile, uint tid, ushort lane, ushort group) {
    const ulong segment = ulong(tile) * MA_GPU_THREADS + tid;
    uint null_row = 0;
    if (segment < p.segments) {
        const uint valid = ma_segment_valid(starts, counts, segment);
        null_row = ma_segment_null(p, valid) ? 1 : 0;
        if (!null_row && valid && p.op == MA_SEGMENT_SUM_OP) {
            const ulong2 sum = partials[starts[segment]];
            const bool fits = SIGNED ? sum.y == ((sum.x >> 63) ? ~0ul : 0ul) : sum.y == 0;
            if (!fits) atomic_fetch_or_explicit(flags, MA_GPU_ERROR_OVERFLOW, memory_order_relaxed);
        }
    }
    ma_tile_total(null_row, nulls, parts, tile, tid, lane, group);
}
// Null segments and empty sums write zero.
template <typename T>
inline void ma_segment_write(constant MASegmentParams& p, device const ulong* starts, device const ulong2* partials,
                             device const uint* counts, device T* output, uint segment) {
    if (segment >= p.segments) return;
    const uint valid = ma_segment_valid(starts, counts, segment);
    if (ma_segment_null(p, valid) || valid == 0) output[segment] = T(0);
    else if (p.op == MA_SEGMENT_SUM_OP) output[segment] = T(partials[starts[segment]].x);
    else output[segment] = ma_decode<T>(partials[starts[segment]]);
}
#define MA_SEGMENT_TYPE(LEVEL, CHECK, WRITE, T, SIGNED)                                                          \
    kernel void LEVEL(constant MASegmentParams& p [[buffer(0)]], device const ulong* starts [[buffer(1)]],      \
                      device ulong2* partials [[buffer(2)]], device uint* counts [[buffer(3)]],                 \
                      device const uint* owners [[buffer(4)]], uint block [[thread_position_in_grid]]) {        \
        ma_segment_level<T>(p, starts, partials, counts, owners, block);                                         \
    }                                                                                                            \
    kernel void CHECK(constant MASegmentParams& p [[buffer(0)]], device const ulong* starts [[buffer(1)]],      \
                      device const ulong2* partials [[buffer(2)]], device const uint* counts [[buffer(3)]],     \
                      device ulong* nulls [[buffer(4)]], device atomic_uint* flags [[buffer(5)]],               \
                      MA_TILE_ARGUMENTS) {                                                                       \
        threadgroup uint parts[MA_GPU_SIMD_GROUPS];                                                              \
        ma_segment_check<T, SIGNED>(p, starts, partials, counts, nulls, flags, parts, tile, tid, lane, group);  \
    }                                                                                                            \
    kernel void WRITE(constant MASegmentParams& p [[buffer(0)]], device const ulong* starts [[buffer(1)]],      \
                      device const ulong2* partials [[buffer(2)]], device const uint* counts [[buffer(3)]],     \
                      device T* output [[buffer(4)]], uint segment [[thread_position_in_grid]]) {               \
        ma_segment_write<T>(p, starts, partials, counts, output, segment);                                       \
    }
MA_SEGMENT_TYPE(ma_segment_level_i4, ma_segment_check_i4, ma_segment_write_i4, int, true)
MA_SEGMENT_TYPE(ma_segment_level_i8, ma_segment_check_i8, ma_segment_write_i8, long, true)
MA_SEGMENT_TYPE(ma_segment_level_u4, ma_segment_check_u4, ma_segment_write_u4, uint, false)
MA_SEGMENT_TYPE(ma_segment_level_u8, ma_segment_check_u8, ma_segment_write_u8, ulong, false)
// Sums write 64-bit results whatever the value type.
kernel void ma_segment_write_sum(constant MASegmentParams& p [[buffer(0)]], device const ulong* starts [[buffer(1)]],
                                 device const ulong2* partials [[buffer(2)]], device const uint* counts [[buffer(3)]],
                                 device ulong* output [[buffer(4)]], uint segment [[thread_position_in_grid]]) {
    ma_segment_write<ulong>(p, starts, partials, counts, output, segment);
}
// Output words cover whole 32-segment groups; bits past the last segment stay
// zero, inside the owned allocation's padding.
kernel void ma_segment_validity(constant MASegmentParams& p [[buffer(0)]], device const ulong* starts [[buffer(1)]],
                                device const uint* counts [[buffer(2)]], device uint* output [[buffer(3)]],
                                uint word [[thread_position_in_grid]]) {
    const ulong first = ulong(word) * 32;
    if (first >= p.segments) return;
    uint bits = 0;
    for (uint bit = 0; bit < 32 && first + bit < p.segments; ++bit)
        if (!ma_segment_null(p, ma_segment_valid(starts, counts, first + bit))) bits |= 1u << bit;
    output[word] = bits;
}
