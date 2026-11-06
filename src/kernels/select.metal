// Packed selection for a single normalized Boolean chunk. Each 32-bit word
// replaces 32 expanded flags. Scanning its popcount gives the global output
// base; a row's position within that word is a second popcount.
#include "ma_msl.h"
#include "ma_kernels.h"

// MAFilterCountParams: fuse validity, popcount and reduction. Every group
// contributes at most one addition to the result, even with many chunks.
kernel void ma_filter_count(constant MAFilterCountParams& p [[buffer(0)]],
                            device const MAChunk* chunks [[buffer(1)]],
                            device atomic_uint* result [[buffer(2)]],
                            uint index [[thread_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort group [[simdgroup_index_in_threadgroup]]) {
    uint selected = 0;
    for (ulong word = index; word < p.words; word += ulong(p.groups) * MA_GPU_THREADS) {
        const MAChunk chunk = chunks[p.chunks == 1 ? 0 : ma_find(chunks, p.chunks, word)];
        if (!chunk.values) continue;
        const ulong local = word - chunk.first;
        const ulong bytes = (chunk.rows + 7) / 8;
        uint bits = ma_filter_valid_word(chunk.values, local * 4, bytes) &
                    ma_filter_valid_word(chunk.validity, local * 4, bytes);
        const ulong remaining = chunk.rows - local * 32;
        if (remaining < 32) bits &= (1u << uint(remaining)) - 1u;
        selected += popcount(bits);
    }
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_add_count(selected, partials, result, tid, lane, group);
}

// One thread owns a mask word; a threadgroup reduces selected null counts for
// each output column. All lanes participate, including those past the end.
kernel void ma_filter_word_counts_nulls(constant MAFilterFusedParams& p [[buffer(0)]],
                                        device const MAChunk* chunks [[buffer(1)]],
                                        device uint* words [[buffer(2)]],
                                        device ulong* counts [[buffer(3)]],
                                        device const MAChunk* columns [[buffer(4)]],
                                        device uint* null_counts [[buffer(5)]],
                                        uint word [[thread_position_in_grid]],
                                        uint tile [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]],
                                        ushort group [[simdgroup_index_in_threadgroup]]) {
    const ulong first = ulong(word) * 32;
    const ulong byte_first = ulong(word) * 4;
    const ulong byte_count = (p.rows + 7) / 8;
    uint bits = 0, mask_valid = 0;
    uint missing[4] = {0, 0, 0, 0};
    if (first < p.rows) {
        const MAChunk mask = chunks[0];
        mask_valid = ma_filter_valid_word(mask.validity, byte_first, byte_count);
        uint value_bits = 0;
        if (mask.values) {
            for (uint byte = 0; byte < 4; ++byte) {
                const ulong index = byte_first + byte;
                if (index >= byte_count) break;
                value_bits |= uint(mask.values[index]) << (8 * byte);
            }
        }
        bits = (value_bits & mask_valid) | (p.emit_nulls ? ~mask_valid : 0u);
        const ulong remaining = p.rows - first;
        if (remaining < 32) bits &= (1u << uint(remaining)) - 1u;
        words[word] = bits;
        counts[word] = popcount(bits);
        for (uint col = 0; col < p.columns; ++col) {
            const uint valid = ma_filter_valid_word(columns[col].validity, byte_first, byte_count);
            missing[col] = popcount(bits & ~(mask_valid & valid));
        }
    }
    threadgroup uint parts[4 * MA_GPU_SIMD_GROUPS];
    for (uint col = 0; col < p.columns; ++col) {
        const uint subtotal = simd_sum(missing[col]);
        if (lane == 0) parts[col * MA_GPU_SIMD_GROUPS + group] = subtotal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint col = 0; col < p.columns; ++col) {
            uint total = 0;
            for (uint group_index = 0; group_index < MA_GPU_SIMD_GROUPS; ++group_index)
                total += parts[col * MA_GPU_SIMD_GROUPS + group_index];
            null_counts[ulong(tile) * p.columns + col] = total;
        }
    }
}

kernel void ma_filter_word_counts(constant MAFilterParams& p [[buffer(0)]],
                                  device const MAChunk* chunks [[buffer(1)]],
                                  device uint* words [[buffer(2)]],
                                  device ulong* counts [[buffer(3)]],
                                  uint word [[thread_position_in_grid]]) {
    const ulong first = ulong(word) * 32;
    if (first >= p.rows) return;
    device const MAChunk& chunk = chunks[0];
    const ulong byte_first = ulong(word) * 4;
    const ulong byte_count = (p.rows + 7) / 8;
    uint bits = 0;
    for (uint byte = 0; byte < 4; ++byte) {
        const ulong index = byte_first + byte;
        if (index >= byte_count) break;
        const uint valid = chunk.validity ? uint(chunk.validity[index]) : 0xffu;
        const uint value = chunk.values ? uint(chunk.values[index]) : 0u;
        const uint chosen = (value & valid) | (p.emit_nulls ? (~valid & 0xffu) : 0u);
        bits |= chosen << (8 * byte);
    }
    const ulong remaining = p.rows - first;
    if (remaining < 32) bits &= (1u << uint(remaining)) - 1u;
    words[word] = bits;
    counts[word] = popcount(bits);
}

kernel void ma_filter_word_compact(constant MAFilterParams& p [[buffer(0)]],
                                   device const MAChunk* chunks [[buffer(1)]],
                                   device const uint* words [[buffer(2)]],
                                   device const ulong* positions [[buffer(3)]],
                                   device long* indices [[buffer(4)]],
                                   uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    const uint bits = words[row / 32];
    const uint bit = 1u << (row % 32);
    if (!(bits & bit)) return;
    const ulong target = positions[row / 32] + popcount(bits & (bit - 1u));
    const bool is_null = p.emit_nulls && chunks[0].validity && !ma_bit(chunks[0].validity, row);
    indices[target] = is_null ? -1 : long(row);
}

// Each selected source row owns one output value, so no row-position array or
// output atomics are needed. Null payloads remain zero, as in ma_gather.
template <typename T>
inline void ma_filter_scatter(constant MAFilterParams& p, device const MAChunk* mask,
                              device const MAChunk* source, device const uint* words,
                              device const ulong* positions, device T* output, uint row) {
    if (row >= p.rows) return;
    const uint bits = words[row / 32];
    const uint bit = 1u << (row % 32);
    if (!(bits & bit)) return;
    const ulong target = positions[row / 32] + popcount(bits & (bit - 1u));
    const bool mask_valid = !p.emit_nulls || !mask[0].validity || ma_bit(mask[0].validity, row);
    const bool value_valid = !source[0].validity || ma_bit(source[0].validity, row);
    T value = T(0);
    if (mask_valid && value_valid) value = ((device const T*)source[0].values)[row];
    output[target] = value;
}
#define MA_FILTER_SCATTER(NAME, TYPE)                                                                         \
    kernel void NAME(constant MAFilterParams& p [[buffer(0)]], device const MAChunk* mask [[buffer(1)]],      \
                     device const MAChunk* source [[buffer(2)]], device const uint* words [[buffer(3)]],      \
                     device const ulong* positions [[buffer(4)]], device TYPE* output [[buffer(5)]],          \
                     uint row [[thread_position_in_grid]]) {                                                  \
        ma_filter_scatter<TYPE>(p, mask, source, words, positions, output, row);                               \
    }
MA_FILTER_SCATTER(ma_filter_scatter_w1, uchar)
MA_FILTER_SCATTER(ma_filter_scatter_w2, ushort)
MA_FILTER_SCATTER(ma_filter_scatter_w4, uint)
MA_FILTER_SCATTER(ma_filter_scatter_w8, ulong)
MA_FILTER_SCATTER(ma_filter_scatter_w16, ulong2)

template <typename T>
inline void ma_filter_chunk_scatter(constant MAFilterChunkParams& p, device const MAChunk* source,
                                    device const uint* words, device const ulong* positions, device T* output,
                                    uint local) {
    device const MAChunk& chunk = source[p.chunk];
    if (local >= chunk.rows) return;
    const ulong row = chunk.first + local;
    const uint bits = words[row / 32];
    const uint bit = 1u << (row % 32);
    if (!(bits & bit)) return;
    const ulong rank = positions[row / 32] + popcount(bits & (bit - 1u));
    output[rank - p.output_base] = ((device const T*)chunk.values)[local];
}
#define MA_FILTER_CHUNK_SCATTER(NAME, TYPE)                                                                \
    kernel void NAME(constant MAFilterChunkParams& p [[buffer(0)]], device const MAChunk* src [[buffer(1)]], \
                     device const uint* words [[buffer(2)]], device const ulong* positions [[buffer(3)]],   \
                     device TYPE* out [[buffer(4)]], uint local [[thread_position_in_grid]]) {             \
        ma_filter_chunk_scatter<TYPE>(p, src, words, positions, out, local);                               \
    }
MA_FILTER_CHUNK_SCATTER(ma_filter_chunk_scatter_w1, uchar)
MA_FILTER_CHUNK_SCATTER(ma_filter_chunk_scatter_w2, ushort)
MA_FILTER_CHUNK_SCATTER(ma_filter_chunk_scatter_w4, uint)
MA_FILTER_CHUNK_SCATTER(ma_filter_chunk_scatter_w8, ulong)
MA_FILTER_CHUNK_SCATTER(ma_filter_chunk_scatter_w16, ulong2)

// Four-column frames share the row-rank calculation. The host binds each
// output directly and supplies its fixed width in the chunk's base field.
inline void ma_filter_scatter_field(device const MAChunk& source, device uchar* output,
                                    uint row, ulong target, bool mask_valid) {
    const bool valid = mask_valid && (!source.validity || ma_bit(source.validity, row));
    switch (source.base) {
    case 1: {
        uchar value = 0;
        if (valid) value = source.values[row];
        output[target] = value;
        break;
    }
    case 2: {
        ushort value = 0;
        if (valid) value = ((device const ushort*)source.values)[row];
        ((device ushort*)output)[target] = value;
        break;
    }
    case 4: {
        uint value = 0;
        if (valid) value = ((device const uint*)source.values)[row];
        ((device uint*)output)[target] = value;
        break;
    }
    case 8: {
        ulong value = 0;
        if (valid) value = ((device const ulong*)source.values)[row];
        ((device ulong*)output)[target] = value;
        break;
    }
    case 16: {
        ulong2 value = ulong2(0);
        if (valid) value = ((device const ulong2*)source.values)[row];
        ((device ulong2*)output)[target] = value;
        break;
    }
    }
}

kernel void ma_filter_scatter_four(constant MAFilterFusedParams& p [[buffer(0)]],
                                   device const MAChunk* mask [[buffer(1)]],
                                   device const MAChunk* source [[buffer(2)]],
                                   device const uint* words [[buffer(3)]],
                                   device const ulong* positions [[buffer(4)]],
                                   device uchar* out0 [[buffer(5)]], device uchar* out1 [[buffer(6)]],
                                   device uchar* out2 [[buffer(7)]], device uchar* out3 [[buffer(8)]],
                                   uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    const uint bits = words[row / 32];
    const uint bit = 1u << (row % 32);
    if (!(bits & bit)) return;
    const ulong target = positions[row / 32] + popcount(bits & (bit - 1u));
    const bool valid = !p.emit_nulls || !mask[0].validity || ma_bit(mask[0].validity, row);
    ma_filter_scatter_field(source[0], out0, row, target, valid);
    ma_filter_scatter_field(source[1], out1, row, target, valid);
    ma_filter_scatter_field(source[2], out2, row, target, valid);
    ma_filter_scatter_field(source[3], out3, row, target, valid);
}

// A selection word contributes at most two contiguous fragments to the
// zeroed output bitmap. Atomic OR handles adjacent input words sharing an
// output word; at most two 32-bit atomics are issued per input mask word.
kernel void ma_filter_validity_fragments(constant MAFilterParams& p [[buffer(0)]],
                                         device const MAChunk* mask [[buffer(1)]],
                                         device const MAChunk* source [[buffer(2)]],
                                         device const uint* words [[buffer(3)]],
                                         device const ulong* positions [[buffer(4)]],
                                         device atomic_uint* output [[buffer(5)]],
                                         uint word [[thread_position_in_grid]]) {
    const ulong first = ulong(word) * 32;
    if (first >= p.rows) return;
    uint remaining = words[word];
    if (!remaining) return;
    const ulong byte_first = ulong(word) * 4;
    const ulong byte_count = (p.rows + 7) / 8;
    uint valid = ma_filter_valid_word(source[0].validity, byte_first, byte_count);
    if (p.emit_nulls) valid &= ma_filter_valid_word(mask[0].validity, byte_first, byte_count);
    uint packed = 0, selected = 0;
    while (remaining) {
        const uint bit = ctz(remaining);
        if (valid & (1u << bit)) packed |= 1u << selected;
        ++selected;
        remaining &= remaining - 1u;
    }
    const ulong start = positions[word];
    const ulong destination = start / 32;
    const uint shift = uint(start % 32);
    const uint low = packed << shift;
    if (low) atomic_fetch_or_explicit(&output[destination], low, memory_order_relaxed);
    if (shift && selected > 32u - shift) {
        const uint high = packed >> (32u - shift);
        if (high) atomic_fetch_or_explicit(&output[destination + 1], high, memory_order_relaxed);
    }
}
