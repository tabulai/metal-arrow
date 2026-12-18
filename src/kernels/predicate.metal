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

// ---- conjunctions ---------------------------------------------------------------

// Every integer kind widens exactly into a long. The term's kinds are
// uniform across the grid, so the switch never diverges.
inline long ma_conj_load(device const MAChunk& input, uint kind, ulong row) {
    switch (kind) {
    case MA_CONJ_I8: return ((device const char*)input.values)[row];
    case MA_CONJ_U8: return ((device const uchar*)input.values)[row];
    case MA_CONJ_I16: return ((device const short*)input.values)[row];
    case MA_CONJ_U16: return ((device const ushort*)input.values)[row];
    case MA_CONJ_I32: return ((device const int*)input.values)[row];
    case MA_CONJ_U32: return ((device const uint*)input.values)[row];
    case MA_CONJ_I64: return ((device const long*)input.values)[row];
    case MA_CONJ_BOOL: return ma_bit(input.values, row) ? 1 : 0;
    default: return 0;
    }
}

inline bool ma_conj_valid(device const MAChunk& input, ulong row) {
    return !input.validity || ma_bit(input.validity, row);
}

inline bool ma_conj_row(constant MAConjunctionParams& p, device const MAChunk* inputs, ulong row) {
    for (uint t = 0; t < p.num_terms; ++t) {
        constant MAConjunctionTerm& term = p.terms[t];
        device const MAChunk& lhs = inputs[term.lhs];
        if (!ma_conj_valid(lhs, row)) return false;
        if (term.op == MA_CONJ_VALID) continue;
        const long a = ma_conj_load(lhs, p.kinds[term.lhs], row);
        if (term.op == MA_CONJ_TRUE || term.op == MA_CONJ_FALSE) {
            if ((a != 0) != (term.op == MA_CONJ_TRUE)) return false;
            continue;
        }
        long b;
        if (term.rhs == MA_CONJ_SCALAR) {
            b = as_type<long>(term.scalar);
        } else {
            device const MAChunk& rhs = inputs[term.rhs];
            if (!ma_conj_valid(rhs, row)) return false;
            b = ma_conj_load(rhs, p.kinds[term.rhs], row);
        }
        if (!ma_compare_integer(a, b, term.op)) return false;
    }
    return true;
}

// As in ma_predicate_contiguous, a SIMD group votes 32 words of 32 rows,
// lanes loading consecutive rows. Rows past the end are never selected.
kernel void ma_conjunction_words(constant MAConjunctionParams& p [[buffer(0)]],
                                 device const MAChunk* inputs [[buffer(1)]], device uint* words [[buffer(2)]],
                                 uint tile [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort group [[simdgroup_index_in_threadgroup]]) {
    const ulong first_word = ulong(tile) * MA_GPU_THREADS + group * MA_GPU_SIMD_WIDTH;
    const ulong first_row = first_word * MA_GPU_SIMD_WIDTH;
    uint bits = 0;
    for (uint step = 0; step < MA_GPU_SIMD_WIDTH; ++step) {
        const ulong row = first_row + step * MA_GPU_SIMD_WIDTH + lane;
        const bool keep = row < p.rows && ma_conj_row(p, inputs, row);
        const uint vote = uint(ulong(simd_ballot(keep)));
        if (lane == step) bits = vote;
    }
    const ulong word = first_word + lane;
    if (word * MA_GPU_SIMD_WIDTH < p.rows) words[word] = bits;
}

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
