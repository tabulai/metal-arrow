// Packed selection for a single normalized Boolean chunk. Each 32-bit word
// replaces 32 expanded flags. Scanning its popcount gives the global output
// base; a row's position within that word is a second popcount.
#include "ma_msl.h"
#include "ma_kernels.h"

static inline uint ma_load_word_u32(device const uchar* ptr, ulong byte_first, ulong byte_count, uint missing) {
    if (!ptr) return missing;
    if (byte_first + 4ul <= byte_count && ((reinterpret_cast<ulong>(ptr) + byte_first) & 3ul) == 0ul)
        return *((device const uint*)(ptr + byte_first));
    uint bits = 0u;
    for (uint byte = 0; byte < 4u; ++byte) {
        const ulong index = byte_first + byte;
        if (index >= byte_count) break;
        bits |= uint(ptr[index]) << (8u * byte);
    }
    return bits;
}

// MAFilterCountParams: fuse validity, popcount and reduction. Every group
// contributes at most one addition to the result, even with many chunks.
// Interior of aligned chunks is widened to uint4 (128 bits / iteration).
kernel void ma_filter_count(constant MAFilterCountParams& p [[buffer(0)]],
                            device const MAChunk* chunks [[buffer(1)]],
                            device atomic_uint* result [[buffer(2)]],
                            uint index [[thread_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort group [[simdgroup_index_in_threadgroup]]) {
    uint selected = 0u;
    const ulong grid_stride = ulong(p.groups) * MA_GPU_THREADS;
    if (p.chunks == 1u) {
        const MAChunk chunk = chunks[0];
        if (chunk.values) {
            const ulong bytes = (chunk.rows + 7ul) >> 3;
            const ulong full_quads = chunk.rows >> 7;
            const bool aligned16 = (reinterpret_cast<ulong>(chunk.values) & 15ul) == 0ul &&
                                   (!chunk.validity || (reinterpret_cast<ulong>(chunk.validity) & 15ul) == 0ul);
            ulong start_word = 0ul;
            if (aligned16 && full_quads > 0ul) {
                device const uint4* vals4 = (device const uint4*)chunk.values;
                device const uint4* valids4 = (device const uint4*)chunk.validity;
                for (ulong q = index; q < full_quads; q += grid_stride) {
                    uint4 v = vals4[q];
                    if (valids4) v &= valids4[q];
                    const uint4 pc = popcount(v);
                    selected += pc.x + pc.y + pc.z + pc.w;
                }
                start_word = full_quads * 4ul;
            }
            for (ulong word = start_word + index; word < p.words; word += grid_stride) {
                uint bits = ma_load_word_u32(chunk.values, word * 4ul, bytes, 0u) &
                            ma_load_word_u32(chunk.validity, word * 4ul, bytes, 0xffffffffu);
                const ulong remaining = chunk.rows - word * 32ul;
                if (remaining < 32ul) bits &= (1u << uint(remaining)) - 1u;
                selected += popcount(bits);
            }
        }
    } else {
        for (ulong word = index; word < p.words; word += grid_stride) {
            const MAChunk chunk = chunks[ma_find(chunks, p.chunks, word)];
            if (!chunk.values) continue;
            const ulong local = word - chunk.first;
            const ulong bytes = (chunk.rows + 7ul) >> 3;
            uint bits = ma_load_word_u32(chunk.values, local * 4ul, bytes, 0u) &
                        ma_load_word_u32(chunk.validity, local * 4ul, bytes, 0xffffffffu);
            const ulong remaining = chunk.rows - local * 32ul;
            if (remaining < 32ul) bits &= (1u << uint(remaining)) - 1u;
            selected += popcount(bits);
        }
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
        mask_valid = ma_load_word_u32(mask.validity, byte_first, byte_count, 0xffffffffu);
        const uint value_bits = ma_load_word_u32(mask.values, byte_first, byte_count, 0u);
        bits = (value_bits & mask_valid) | (p.emit_nulls ? ~mask_valid : 0u);
        const ulong remaining = p.rows - first;
        if (remaining < 32) bits &= (1u << uint(remaining)) - 1u;
        words[word] = bits;
        counts[word] = popcount(bits);
        for (uint col = 0; col < p.columns; ++col) {
            const uint valid = ma_load_word_u32(columns[col].validity, byte_first, byte_count, 0xffffffffu);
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

static inline bool ma_selected_mask_row(device const MAChunk* chunks, uint count, ulong row, uint emit_nulls) {
    if (!count) return false;
    device const MAChunk& chunk = chunks[count == 1 ? 0 : ma_find(chunks, count, row)];
    const ulong local = chunk.base + (row - chunk.first);
    const bool valid = !chunk.validity || ma_bit(chunk.validity, local);
    return valid ? (chunk.values && ma_bit(chunk.values, local)) : (emit_nulls != 0);
}

static inline bool ma_mask_valid_at(device const MAChunk* chunks, uint count, ulong row) {
    if (!count) return true;
    device const MAChunk& chunk = chunks[count == 1 ? 0 : ma_find(chunks, count, row)];
    return !chunk.validity || ma_bit(chunk.validity, chunk.base + (row - chunk.first));
}

static inline uint ma_chunk_valid_word(device const MAChunk* chunks, uint count, ulong first_row, ulong rows) {
    if (!count || first_row >= rows) return 0xffffffffu;
    const ulong end_row = min(first_row + 32ul, rows);
    const uint limit = uint(end_row - first_row);
    if (count == 1 && (chunks[0].base & 7ul) == 0) {
        if (!chunks[0].validity) return 0xffffffffu;
        const ulong byte_first = (chunks[0].base >> 3) + (first_row >> 3);
        const ulong byte_count = (chunks[0].base + rows + 7ul) >> 3;
        return ma_load_word_u32(chunks[0].validity, byte_first, byte_count, 0xffffffffu);
    }
    uint cur = count == 1 ? 0u : ma_find(chunks, count, first_row);
    device const MAChunk& first_chunk = chunks[cur];
    const ulong local0 = first_row - first_chunk.first;
    if (local0 + limit <= first_chunk.rows && ((first_chunk.base + local0) & 7ul) == 0) {
        if (!first_chunk.validity) return 0xffffffffu;
        const ulong byte_first = (first_chunk.base + local0) >> 3;
        const ulong byte_count = (first_chunk.base + first_chunk.rows + 7ul) >> 3;
        return ma_load_word_u32(first_chunk.validity, byte_first, byte_count, 0xffffffffu);
    }
    uint valid = 0;
    for (uint b = 0; b < limit; ++b) {
        const ulong r = first_row + b;
        while (cur + 1 < count && r >= chunks[cur + 1].first) ++cur;
        device const MAChunk& ch = chunks[cur];
        if (!ch.validity || ma_bit(ch.validity, ch.base + (r - ch.first))) valid |= (1u << b);
    }
    return valid;
}

kernel void ma_filter_word_counts(constant MAFilterParams& p [[buffer(0)]],
                                  device const MAChunk* chunks [[buffer(1)]],
                                  device uint* words [[buffer(2)]],
                                  device ulong* counts [[buffer(3)]],
                                  uint word [[thread_position_in_grid]],
                                  uint tile [[threadgroup_position_in_grid]],
                                  ushort lane [[thread_index_in_simdgroup]],
                                  ushort group [[simdgroup_index_in_threadgroup]]) {
    if (p.chunks == 1 && (chunks[0].base & 7ul) == 0) {
        const ulong first = ulong(word) * 32;
        if (first >= p.rows) return;
        device const MAChunk& chunk = chunks[0];
        const ulong byte_first = (chunk.base >> 3) + ulong(word) * 4;
        const ulong byte_count = (chunk.base + p.rows + 7) / 8;
        const uint valid = ma_load_word_u32(chunk.validity, byte_first, byte_count, 0xffffffffu);
        const uint value = ma_load_word_u32(chunk.values, byte_first, byte_count, 0u);
        uint bits = (value & valid) | (p.emit_nulls ? ~valid : 0u);
        const ulong remaining = p.rows - first;
        if (remaining < 32) bits &= (1u << uint(remaining)) - 1u;
        words[word] = bits;
        counts[word] = popcount(bits);
        return;
    }
    const ulong first_word = ulong(tile) * MA_GPU_THREADS;
    for (uint index = group; index < MA_GPU_THREADS; index += MA_GPU_SIMD_GROUPS) {
        const ulong w = first_word + index;
        const ulong first_row = w * MA_GPU_SIMD_WIDTH;
        if (first_row >= p.rows) break;
        const ulong row = first_row + lane;
        const bool keep = row < p.rows && ma_selected_mask_row(chunks, p.chunks, row, p.emit_nulls);
        const uint bits = uint(ulong(simd_ballot(keep)));
        if (lane == 0) {
            words[w] = bits;
            counts[w] = popcount(bits);
        }
    }
}

kernel void ma_filter_null_tiles(constant MAFilterNullParams& p [[buffer(0)]],
                                 device const MAChunk* mask [[buffer(1)]],
                                 device const uint* words [[buffer(2)]],
                                 device const MAFilterNullColumn* columns [[buffer(3)]],
                                 device uint* null_counts [[buffer(4)]],
                                 uint group_id [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort group [[simdgroup_index_in_threadgroup]]) {
    const uint col_blocks = (p.columns + 3u) / 4u;
    const uint tile = group_id / col_blocks;
    const uint col_base = (group_id % col_blocks) * 4u;
    const ulong word = ulong(tile) * MA_GPU_THREADS + tid;
    const ulong first_row = word * 32ul;
    uint missing[4] = {0, 0, 0, 0};
    if (tile < p.tiles && first_row < p.rows) {
        const uint bits = words[word];
        if (bits) {
            const uint mask_valid = p.emit_nulls ? ma_chunk_valid_word(mask, p.mask_chunks, first_row, p.rows) : 0xffffffffu;
            for (uint k = 0; k < 4 && col_base + k < p.columns; ++k) {
                const MAFilterNullColumn desc = columns[col_base + k];
                const uint col_valid = ma_chunk_valid_word((device const MAChunk*)desc.chunks, desc.count, first_row, p.rows);
                missing[k] = popcount(bits & ~(mask_valid & col_valid));
            }
        }
    }
    threadgroup uint parts[4 * MA_GPU_SIMD_GROUPS];
    for (uint k = 0; k < 4; ++k) {
        const uint subtotal = simd_sum(missing[k]);
        if (lane == 0) parts[k * MA_GPU_SIMD_GROUPS + group] = subtotal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4 && tile < p.tiles && col_base + tid < p.columns) {
        uint total = 0;
        for (uint g = 0; g < MA_GPU_SIMD_GROUPS; ++g)
            total += parts[tid * MA_GPU_SIMD_GROUPS + g];
        null_counts[ulong(tile) * p.columns + col_base + tid] = total;
    }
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
    const bool is_null = p.emit_nulls && !ma_mask_valid_at(chunks, p.chunks, row);
    indices[target] = is_null ? -1 : long(row);
}

// Each selected source row owns one output value, so no row-position array or
// output atomics are needed. Null payloads remain zero, as in ma_gather.
template <typename T>
static inline void ma_filter_scatter(constant MAFilterScatterParams& p, device const MAChunk* mask,
                                     device const MAChunk* source, device const uint* words,
                                     device const ulong* positions, device T* output, uint row) {
    if (row >= p.rows) return;
    const uint bits = words[row / 32];
    const uint bit = 1u << (row % 32);
    if (!(bits & bit)) return;
    const ulong target = positions[row / 32] + popcount(bits & (bit - 1u));
    const bool mask_valid = !p.emit_nulls || ma_mask_valid_at(mask, p.mask_chunks, row);
    T value = T(0);
    if (mask_valid && p.chunks > 0) {
        device const MAChunk& chunk = source[p.chunks == 1 ? 0 : ma_find(source, p.chunks, row)];
        const ulong local = row - chunk.first;
        if (!chunk.validity || ma_bit(chunk.validity, local))
            value = ((device const T*)chunk.values)[local];
    }
    output[target] = value;
}
#define MA_FILTER_SCATTER(NAME, TYPE)                                                                                \
    kernel void NAME(constant MAFilterScatterParams& p [[buffer(0)]], device const MAChunk* mask [[buffer(1)]],      \
                     device const MAChunk* source [[buffer(2)]], device const uint* words [[buffer(3)]],             \
                     device const ulong* positions [[buffer(4)]], device TYPE* output [[buffer(5)]],                 \
                     uint row [[thread_position_in_grid]]) {                                                         \
        ma_filter_scatter<TYPE>(p, mask, source, words, positions, output, row);                                     \
    }
MA_FILTER_SCATTER(ma_filter_scatter_w1, uchar)
MA_FILTER_SCATTER(ma_filter_scatter_w2, ushort)
MA_FILTER_SCATTER(ma_filter_scatter_w4, uint)
MA_FILTER_SCATTER(ma_filter_scatter_w8, ulong)
MA_FILTER_SCATTER(ma_filter_scatter_w16, ulong2)

template <typename T>
static inline void ma_filter_chunk_scatter(constant MAFilterChunkParams& p, device const MAChunk* source,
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

// Descriptor-driven multi-column direct scatter shares the row-rank calculation
// across any number of fixed-width columns and supports multi-chunk sources.
static inline void ma_filter_scatter_field(const MAFilterScatterColumn col, uint row, ulong target, bool mask_valid) {
    device const MAChunk* chunks = (device const MAChunk*)col.chunks;
    bool valid = false;
    ulong local = 0;
    device const uchar* values = nullptr;
    if (mask_valid && col.count > 0) {
        device const MAChunk& chunk = chunks[col.count == 1 ? 0 : ma_find(chunks, col.count, row)];
        local = row - chunk.first;
        if (!chunk.validity || ma_bit(chunk.validity, local)) {
            valid = true;
            values = chunk.values;
        }
    }
    device uchar* output = col.output;
    switch (col.width) {
    case 1:
        output[target] = valid ? values[local] : uchar(0);
        break;
    case 2:
        ((device ushort*)output)[target] = valid ? ((device const ushort*)values)[local] : ushort(0);
        break;
    case 4:
        ((device uint*)output)[target] = valid ? ((device const uint*)values)[local] : uint(0);
        break;
    case 8:
        ((device ulong*)output)[target] = valid ? ((device const ulong*)values)[local] : ulong(0);
        break;
    case 16:
        ((device ulong2*)output)[target] = valid ? ((device const ulong2*)values)[local] : ulong2(0);
        break;
    }
}

kernel void ma_filter_scatter_columns(constant MAFilterScatterParams& p [[buffer(0)]],
                                      device const MAChunk* mask [[buffer(1)]],
                                      device const MAFilterScatterColumn* columns [[buffer(2)]],
                                      device const uint* words [[buffer(3)]],
                                      device const ulong* positions [[buffer(4)]],
                                      uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    const uint bits = words[row / 32];
    const uint bit = 1u << (row % 32);
    if (!(bits & bit)) return;
    const ulong target = positions[row / 32] + popcount(bits & (bit - 1u));
    const bool valid = !p.emit_nulls || ma_mask_valid_at(mask, p.mask_chunks, row);
    for (uint col = 0; col < p.columns; ++col)
        ma_filter_scatter_field(columns[col], row, target, valid);
}

// A selection word contributes at most two contiguous fragments to the
// zeroed output bitmap. Atomic OR handles adjacent input words sharing an
// output word; at most two 32-bit atomics are issued per input mask word.
kernel void ma_filter_validity_fragments(constant MAFilterScatterParams& p [[buffer(0)]],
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
    uint valid = ma_chunk_valid_word(source, p.chunks, first, p.rows);
    if (p.emit_nulls) valid &= ma_chunk_valid_word(mask, p.mask_chunks, first, p.rows);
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
