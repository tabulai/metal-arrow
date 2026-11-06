// Integer scalar predicate to stable packed filter selections and per-column
// null counts. MAPredicateParams in ma_kernels.h defines the bindings.
#include "ma_msl.h"

template <typename T>
inline bool ma_compare_integer(T value, T scalar, uint op) {
    switch (op) {
    case MA_PRED_EQ: return value == scalar;
    case MA_PRED_NE: return value != scalar;
    case MA_PRED_LT: return value < scalar;
    case MA_PRED_LE: return value <= scalar;
    case MA_PRED_GT: return value > scalar;
    case MA_PRED_GE: return value >= scalar;
    default: return false;
    }
}

// The common single-chunk case loads one contiguous block of 1024 integers
// per SIMD group. Each lane keeps one ballot, so all 32 lanes can then apply
// packed validity, write consecutive words/counts, and reduce selected nulls.
template <typename T>
inline void ma_predicate_contiguous(constant MAPredicateParams& p, device const MAChunk& input, T scalar,
                                    device uint* words, device ulong* counts, device const MAChunk* columns,
                                    device uint* null_counts, threadgroup uint* parts, uint tile, uint tid,
                                    ushort lane, ushort group) {
    const ulong first_word = ulong(tile) * MA_GPU_THREADS + group * MA_GPU_SIMD_WIDTH;
    const ulong first_row = first_word * MA_GPU_SIMD_WIDTH;
    device const T* values = (device const T*)input.values;
    uint bits = 0;
    for (uint step = 0; step < MA_GPU_SIMD_WIDTH; ++step) {
        const ulong row = first_row + step * MA_GPU_SIMD_WIDTH + lane;
        const bool keep = row < p.rows && ma_compare_integer(values[row], scalar, p.op);
        const uint vote = uint(ulong(simd_ballot(keep)));
        if (lane == step) bits = vote;
    }
    const ulong word = first_word + lane;
    const ulong byte_count = (p.rows + 7) / 8;
    const ulong byte_first = word * 4;
    if (byte_first < byte_count) {
        bits &= ma_filter_valid_word(input.validity, byte_first, byte_count);
        words[word] = bits;
        counts[word] = popcount(bits);
    }
    if (!p.columns) return;
    for (uint col = 0; col < p.columns; ++col) {
        // A selected predicate value is always valid in its own payload.
        device const uchar* valid = columns[col].validity;
        uint missing = 0;
        if (valid && valid != input.validity && byte_first < byte_count)
            missing = popcount(bits & ~ma_filter_valid_word(valid, byte_first, byte_count));
        const uint subtotal = simd_sum(missing);
        if (!lane) parts[group * 4 + col] = subtotal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.columns) {
        uint total = 0;
        for (uint i = 0; i < MA_GPU_SIMD_GROUPS; ++i) total += parts[i * 4 + tid];
        null_counts[ulong(tile) * p.columns + tid] = total;
    }
}

// A SIMD group compares 32 consecutive integers and votes its results into a
// selection word. Up to four lanes count the selected nulls for their column
// from that word. A threadgroup handles 256 words, matching the bitmap route.
template <typename T, typename U>
inline void ma_predicate_words(constant MAPredicateParams& p, device const MAChunk* input,
                               device uint* words, device ulong* counts, device const MAChunk* columns,
                               device uint* null_counts, threadgroup uint* parts, uint tile, uint tid,
                               ushort lane, ushort group) {
    const T scalar = as_type<T>(U(p.scalar));
    if (p.chunks == 1) {
        ma_predicate_contiguous(p, input[0], scalar, words, counts, columns, null_counts, parts, tile, tid, lane, group);
        return;
    }
    const ulong byte_count = (p.rows + 7) / 8;
    const ulong first_word = ulong(tile) * MA_GPU_THREADS;
    uint missing = 0;
    for (uint index = group; index < MA_GPU_THREADS; index += MA_GPU_SIMD_GROUPS) {
        const ulong word = first_word + index;
        const ulong first = word * MA_GPU_SIMD_WIDTH;
        if (first >= p.rows) break;
        const ulong row = first + lane;
        bool selected = false;
        if (row < p.rows) {
            device const MAChunk& chunk = input[ma_find(input, p.chunks, row)];
            const ulong local = row - chunk.first;
            if (!chunk.validity || ma_bit(chunk.validity, local)) {
                const T value = ((device const T*)chunk.values)[local];
                selected = ma_compare_integer(value, scalar, p.op);
            }
        }
        const uint bits = uint(ulong(simd_ballot(selected)));
        if (lane == 0) {
            words[word] = bits;
            counts[word] = popcount(bits);
        }
        if (lane < p.columns && columns[lane].validity) {
            const uint valid = ma_filter_valid_word(columns[lane].validity, word * 4, byte_count);
            missing += popcount(bits & ~valid);
        }
    }
    if (!p.columns) return;
    if (lane < p.columns) parts[group * 4 + lane] = missing;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.columns) {
        uint total = 0;
        for (uint i = 0; i < MA_GPU_SIMD_GROUPS; ++i) total += parts[i * 4 + tid];
        null_counts[ulong(tile) * p.columns + tid] = total;
    }
}
#define MA_PREDICATE_WORDS(NAME, T, U)                                                                    \
    kernel void NAME(constant MAPredicateParams& p [[buffer(0)]], device const MAChunk* input [[buffer(1)]], \
                     device uint* words [[buffer(2)]], device ulong* counts [[buffer(3)]],                 \
                     device const MAChunk* columns [[buffer(4)]], device uint* null_counts [[buffer(5)]],  \
                     uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                     ushort lane [[thread_index_in_simdgroup]], ushort group [[simdgroup_index_in_threadgroup]]) { \
        threadgroup uint parts[MA_GPU_SIMD_GROUPS * 4];                                                   \
        ma_predicate_words<T, U>(p, input, words, counts, columns, null_counts, parts, tile, tid, lane, group); \
    }
// Suffixes match the validated Arrow integer format of the predicate operand.
MA_PREDICATE_WORDS(ma_predicate_words_c, char, uchar)
MA_PREDICATE_WORDS(ma_predicate_words_C, uchar, uchar)
MA_PREDICATE_WORDS(ma_predicate_words_s, short, ushort)
MA_PREDICATE_WORDS(ma_predicate_words_S, ushort, ushort)
MA_PREDICATE_WORDS(ma_predicate_words_i, int, uint)
MA_PREDICATE_WORDS(ma_predicate_words_I, uint, uint)
MA_PREDICATE_WORDS(ma_predicate_words_l, long, ulong)
MA_PREDICATE_WORDS(ma_predicate_words_L, ulong, ulong)

// Consecutive lanes load consecutive integer keys within a physical chunk.
// The last word of each chunk may have fewer than 32 logical rows.
template <typename T, typename U>
inline uint ma_count_predicate_lane(constant MAPredicateCountParams& p, device const MAChunk* chunks,
                                    uint index, ushort lane) {
    const T scalar = as_type<T>(U(p.scalar));
    const ulong stride = ulong(p.work.groups) * MA_GPU_SIMD_GROUPS;
    uint selected = 0;
    for (ulong word = index / MA_GPU_SIMD_WIDTH; word < p.work.words; word += stride) {
        const uint chunk_index = p.work.chunks == 1 ? 0 : ma_find(chunks, p.work.chunks, word);
        device const MAChunk& chunk = chunks[chunk_index];
        const ulong row = (word - chunk.first) * MA_GPU_SIMD_WIDTH + lane;
        if (row < chunk.rows && (!chunk.validity || ma_bit(chunk.validity, row))) {
            const T value = ((device const T*)chunk.values)[row];
            selected += uint(ma_compare_integer(value, scalar, p.op));
        }
    }
    return selected;
}

#define MA_PREDICATE_COUNT(NAME, T, U)                                                                      \
    kernel void NAME(constant MAPredicateCountParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]], \
                     device atomic_uint* result [[buffer(2)]], uint index [[thread_position_in_grid]],      \
                     uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],  \
                     ushort group [[simdgroup_index_in_threadgroup]]) {                                    \
        threadgroup uint partials[MA_GPU_SIMD_GROUPS];                                                      \
        const uint selected = ma_count_predicate_lane<T, U>(p, chunks, index, lane);                         \
        ma_add_count(selected, partials, result, tid, lane, group);                                         \
    }
MA_PREDICATE_COUNT(ma_count_where_c, char, uchar)
MA_PREDICATE_COUNT(ma_count_where_C, uchar, uchar)
MA_PREDICATE_COUNT(ma_count_where_s, short, ushort)
MA_PREDICATE_COUNT(ma_count_where_S, ushort, ushort)
MA_PREDICATE_COUNT(ma_count_where_i, int, uint)
MA_PREDICATE_COUNT(ma_count_where_I, uint, uint)
MA_PREDICATE_COUNT(ma_count_where_l, long, ulong)
MA_PREDICATE_COUNT(ma_count_where_L, ulong, ulong)

// The host assigns each physical 32-row word to one SIMD group. Reading the
// value through this helper once lets every predicate share the same row.
template <typename T>
inline bool ma_read_count_key(constant MAFilterCountParams& p, device const MAChunk* chunks,
                              ulong word, ushort lane, thread T& value) {
    const uint chunk_index = p.chunks == 1 ? 0 : ma_find(chunks, p.chunks, word);
    device const MAChunk& chunk = chunks[chunk_index];
    const ulong row = (word - chunk.first) * MA_GPU_SIMD_WIDTH + lane;
    if (row >= chunk.rows || (chunk.validity && !ma_bit(chunk.validity, row))) return false;
    value = ((device const T*)chunk.values)[row];
    return true;
}

// A lane owns one Arrow validity byte and its eight keys. Keep those keys in
// registers while each predicate votes an eight-bit mask against the same byte.
template <bool Equality, typename T>
inline uint ma_match_byte(thread const T* keys, T scalar) {
    uint mask = 0;
    #pragma unroll
    for (uint j = 0; j < MA_COUNT_LANE_ROWS; ++j)
        mask |= uint(Equality ? keys[j] == scalar : keys[j] <= scalar) << j;
    return mask;
}

template <uint Capacity, typename T, typename U>
inline void ma_count_many_small(constant MAInlinePredicateParams& p, device const MAChunk* chunks,
                                device atomic_uint* result, threadgroup uint* partials,
                                uint index, uint tid, ushort lane, ushort group) {
    uint selected[Capacity] = {};
    const uint stride = p.work.groups * MA_GPU_SIMD_GROUPS;
    for (ulong tile = index / MA_GPU_SIMD_WIDTH; tile < p.work.words; tile += stride) {
        // Chunk starts are measured in SIMD tiles, so every lane shares this
        // lookup even at a boundary between short, independently padded chunks.
        const uint c = p.work.chunks == 1 ? 0 : ma_find(chunks, p.work.chunks, tile);
        device const MAChunk& chunk = chunks[c];
        const uint tile_row = uint(tile - chunk.first) * MA_COUNT_SIMD_ROWS;
        const uint first = tile_row + lane * MA_COUNT_LANE_ROWS;
        const uint rows = uint(chunk.rows);
        if (first >= rows) continue;
        const uint available = min(rows - first, MA_COUNT_LANE_ROWS);
        const uint validity = chunk.validity ? chunk.validity[first / 8] : 0xffu;
        const uint valid = validity & ((1u << available) - 1u);
        if (!valid) continue;
        device const T* values = (device const T*)chunk.values + first;
        T keys[MA_COUNT_LANE_ROWS] = {};
        if (available == MA_COUNT_LANE_ROWS) {
            #pragma unroll
            for (uint j = 0; j < MA_COUNT_LANE_ROWS; ++j) keys[j] = values[j];
        } else {
            for (uint j = 0; j < available; ++j) keys[j] = values[j];
        }
        #pragma unroll
        for (uint i = 0; i < Capacity; ++i) {
            const T scalar = as_type<T>(U(p.scalars[i]));
            const uint mask = (p.equality & (1u << i)) ? ma_match_byte<true>(keys, scalar)
                                                      : ma_match_byte<false>(keys, scalar);
            selected[i] += popcount(mask & valid);
        }
    }
    #pragma unroll
    for (uint i = 0; i < Capacity; ++i) {
        const uint subtotal = simd_sum(selected[i]);
        if (lane == 0) partials[i * MA_GPU_SIMD_GROUPS + group] = subtotal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.count) {
        uint total = 0;
        for (uint g = 0; g < MA_GPU_SIMD_GROUPS; ++g) total += partials[tid * MA_GPU_SIMD_GROUPS + g];
        if (total) atomic_fetch_add_explicit(&result[tid], total, memory_order_relaxed);
    }
}

template <typename T>
inline void ma_count_many_bins(constant MAPredicateBinsParams& p, device const MAChunk* chunks,
                               constant ulong* thresholds, device atomic_uint* result,
                               threadgroup atomic_uint* bins, uint index, uint tid, ushort lane) {
    const uint bin_count = p.distinct * 2 + 1;
    for (uint i = tid; i < bin_count; i += MA_GPU_THREADS)
        atomic_store_explicit(&bins[i], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong stride = ulong(p.work.groups) * MA_GPU_SIMD_GROUPS;
    for (ulong word = index / MA_GPU_SIMD_WIDTH; word < p.work.words; word += stride) {
        T value;
        if (!ma_read_count_key(p.work, chunks, word, lane, value)) continue;
        const ulong key = ulong(value) ^ p.flip;
        // The search steps are identical for all lanes, even for ragged
        // threshold counts. 'below' counts thresholds strictly less than key.
        uint below = 0;
        for (uint step = p.first_step; step; step >>= 1) {
            const uint next = min(below + step, p.distinct);
            if (thresholds[next - 1] < key) below = next;
        }
        const bool equal = below < p.distinct && thresholds[below] == key;
        atomic_fetch_add_explicit(&bins[2 * below + uint(equal)], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < bin_count; i += MA_GPU_THREADS) {
        const uint count = atomic_load_explicit(&bins[i], memory_order_relaxed);
        if (count) atomic_fetch_add_explicit(&result[i], count, memory_order_relaxed);
    }
}

#define MA_BATCH_COUNT(SUFFIX, T, U)                                                                        \
    kernel void ma_count_many_small_##SUFFIX(constant MAInlinePredicateParams& p [[buffer(0)]],             \
                device const MAChunk* chunks [[buffer(1)]], device atomic_uint* result [[buffer(2)]],       \
                uint index [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]],           \
                ushort lane [[thread_index_in_simdgroup]], ushort group [[simdgroup_index_in_threadgroup]]) { \
        threadgroup uint partials[MA_INLINE_PREDICATES * MA_GPU_SIMD_GROUPS];                               \
        if (p.count <= 2) ma_count_many_small<2, T, U>(p, chunks, result, partials, index, tid, lane, group); \
        else if (p.count <= 4) ma_count_many_small<4, T, U>(p, chunks, result, partials, index, tid, lane, group); \
        else ma_count_many_small<8, T, U>(p, chunks, result, partials, index, tid, lane, group);             \
    }                                                                                                      \
    kernel void ma_count_many_bins_##SUFFIX(constant MAPredicateBinsParams& p [[buffer(0)]],               \
                device const MAChunk* chunks [[buffer(1)]], constant ulong* thresholds [[buffer(2)]],      \
                device atomic_uint* result [[buffer(3)]], uint index [[thread_position_in_grid]],          \
                uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {     \
        threadgroup atomic_uint bins[2 * MA_PREDICATE_MAX_THRESHOLDS + 1];                                 \
        ma_count_many_bins<T>(p, chunks, thresholds, result, bins, index, tid, lane);                      \
    }
MA_BATCH_COUNT(c, char, uchar)
MA_BATCH_COUNT(C, uchar, uchar)
MA_BATCH_COUNT(s, short, ushort)
MA_BATCH_COUNT(S, ushort, ushort)
MA_BATCH_COUNT(i, int, uint)
MA_BATCH_COUNT(I, uint, uint)
MA_BATCH_COUNT(l, long, ulong)
MA_BATCH_COUNT(L, ulong, ulong)
