// columns.metal - column-level kernels over chunk tables.
//
// Each kernel reads a chunked column through a table of chunk addresses (see
// MAChunk), so one dispatch covers any number of chunks. Arrow arrays here
// have zero offsets: row r of a chunk is element r of its values and bit r of
// its validity. Outputs follow the CPU builders: null slots read as zero, and
// bit words have one owning thread. Binding tables: ma_kernels.h.
#include "ma_msl.h"
#include "ma_kernels.h"

// The entry holding logical row `row`: the last whose first row is <= row.
inline uint ma_find(device const MAChunk* chunks, uint count, ulong row) {
    uint low = 0, high = count;
    while (high - low > 1) {
        const uint middle = (low + high) / 2;
        if (chunks[middle].first <= row) low = middle;
        else high = middle;
    }
    return low;
}
inline bool ma_valid(device const MAChunk& chunk, ulong local) {
    return !chunk.validity || ma_bit(chunk.validity, local);
}
// Block sums of a per-thread count: every thread of the threadgroup calls it,
// with the kernel's threadgroup array of MA_GPU_SIMD_GROUPS parts.
inline void ma_block_sum(uint value, device uint* sums, threadgroup uint* parts, uint tile, uint tid, ushort lane,
                         ushort group) {
    const uint part = simd_sum(value);
    if (lane == 0) parts[group] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint total = 0;
        for (uint index = 0; index < MA_GPU_SIMD_GROUPS; ++index) total += parts[index];
        sums[tile] = total;
    }
}

// ---- take ------------------------------------------------------------------

// Converts each index to a global int64 row (-1 for null) and records the
// first row failing each check, so the host can report whichever failure a
// sequential scan meets first.
template <typename I>
inline void ma_column_take_check(constant MAColumnTakeParams& p, device const MAChunk* indices, device long* out,
                                 device atomic_uint* first, uint row) {
    if (row >= p.rows) return;
    device const MAChunk& chunk = indices[ma_find(indices, p.index_chunks, row)];
    const ulong local = row - chunk.first;
    long result = -1;
    if (!ma_valid(chunk, local)) {
        if (!p.nullable) atomic_fetch_min_explicit(&first[MA_FIRST_NULL], row, memory_order_relaxed);
    } else {
        const I index = ((device const I*)chunk.values)[local];
        if (index < I(0)) atomic_fetch_min_explicit(&first[MA_FIRST_NEGATIVE], row, memory_order_relaxed);
        else if (ulong(index) >= p.total) atomic_fetch_min_explicit(&first[MA_FIRST_OUTSIDE], row, memory_order_relaxed);
        else result = long(index);
    }
    out[row] = result;
}
#define MA_TAKE_CHECK(NAME, TYPE)                                                                            \
    kernel void NAME(constant MAColumnTakeParams& p [[buffer(0)]], device const MAChunk* indices [[buffer(1)]], \
                     device long* out [[buffer(2)]], device atomic_uint* first [[buffer(3)]],                 \
                     uint row [[thread_position_in_grid]]) {                                                 \
        ma_column_take_check<TYPE>(p, indices, out, first, row);                                             \
    }
MA_TAKE_CHECK(ma_column_take_check_c, char)
MA_TAKE_CHECK(ma_column_take_check_C, uchar)
MA_TAKE_CHECK(ma_column_take_check_s, short)
MA_TAKE_CHECK(ma_column_take_check_S, ushort)
MA_TAKE_CHECK(ma_column_take_check_i, int)
MA_TAKE_CHECK(ma_column_take_check_I, uint)
MA_TAKE_CHECK(ma_column_take_check_l, long)
MA_TAKE_CHECK(ma_column_take_check_L, ulong)

// For dictionary columns: per index chunk, its first row with a valid index
// and the value chunks it references, to retain dictionaries as the CPU does.
kernel void ma_column_take_track(constant MAColumnTakeParams& p [[buffer(0)]],
                                 device const MAChunk* indices [[buffer(1)]], device const MAChunk* values [[buffer(2)]],
                                 device const long* global [[buffer(3)]], device atomic_uint* first_valid [[buffer(4)]],
                                 device atomic_uint* referenced [[buffer(5)]], uint row [[thread_position_in_grid]]) {
    if (row >= p.rows || global[row] < 0) return;
    const uint entry = ma_find(indices, p.index_chunks, row);
    atomic_fetch_min_explicit(&first_valid[entry], row, memory_order_relaxed);
    const uint source = ma_find(values, p.value_chunks, ulong(global[row]));
    atomic_store_explicit(&referenced[ulong(entry) * p.value_chunks + source], 1u, memory_order_relaxed);
}

// ---- gather ----------------------------------------------------------------

inline long ma_source(constant MAGatherParams& p, device const long* indices, ulong row) {
    return p.identity ? long(p.index_offset + row) : indices[p.index_offset + row];
}

template <typename T>
inline void ma_gather(constant MAGatherParams& p, device const long* indices, device const MAChunk* chunks,
                      device T* out, uint row) {
    if (row >= p.rows) return;
    const long index = ma_source(p, indices, row);
    T result = T(0);
    if (index >= 0) {
        device const MAChunk& chunk = chunks[ma_find(chunks, p.chunks, ulong(index))];
        const ulong local = ulong(index) - chunk.first;
        if (ma_valid(chunk, local)) result = ((device const T*)chunk.values)[local];
    }
    out[row] = result;
}
#define MA_GATHER(NAME, TYPE)                                                                                \
    kernel void NAME(constant MAGatherParams& p [[buffer(0)]], device const long* indices [[buffer(1)]],    \
                     device const MAChunk* chunks [[buffer(2)]], device TYPE* out [[buffer(3)]],             \
                     uint row [[thread_position_in_grid]]) {                                                 \
        ma_gather<TYPE>(p, indices, chunks, out, row);                                                       \
    }
MA_GATHER(ma_gather_w1, uchar)
MA_GATHER(ma_gather_w2, ushort)
MA_GATHER(ma_gather_w4, uint)
MA_GATHER(ma_gather_w8, ulong)
MA_GATHER(ma_gather_w16, ulong2)

// Any other fixed width, byte by byte.
kernel void ma_gather_bytes(constant MAGatherParams& p [[buffer(0)]], device const long* indices [[buffer(1)]],
                            device const MAChunk* chunks [[buffer(2)]], device uchar* out [[buffer(3)]],
                            uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    const long index = ma_source(p, indices, row);
    device uchar* target = out + ulong(row) * p.width;
    device const uchar* source = nullptr;
    if (index >= 0) {
        device const MAChunk& chunk = chunks[ma_find(chunks, p.chunks, ulong(index))];
        const ulong local = ulong(index) - chunk.first;
        if (ma_valid(chunk, local)) source = chunk.values + local * p.width;
    }
    for (ulong byte = 0; byte < p.width; ++byte) target[byte] = source ? source[byte] : uchar(0);
}

// Validity words, or Boolean value words with each null slot's bit cleared.
// Destination-word ownership: each thread builds one 32-bit output word.
kernel void ma_gather_bits(constant MAGatherParams& p [[buffer(0)]], device const long* indices [[buffer(1)]],
                           device const MAChunk* chunks [[buffer(2)]], device uint* out [[buffer(3)]],
                           uint word [[thread_position_in_grid]]) {
    const ulong first = ulong(word) * 32;
    if (first >= p.rows) return;
    uint bits = 0;
    for (uint bit = 0; bit < 32 && first + bit < p.rows; ++bit) {
        const long index = ma_source(p, indices, first + bit);
        if (index < 0) continue;
        device const MAChunk& chunk = chunks[ma_find(chunks, p.chunks, ulong(index))];
        const ulong local = ulong(index) - chunk.first;
        if (!ma_valid(chunk, local) || (p.values && !ma_bit(chunk.values, local))) continue;
        bits |= 1u << bit;
    }
    out[word] = bits;
}

// Output nulls of one node: null indices plus rows whose source slot is null.
kernel void ma_count_nulls(constant MAGatherParams& p [[buffer(0)]], device const long* indices [[buffer(1)]],
                           device const MAChunk* chunks [[buffer(2)]], device uint* counts [[buffer(3)]],
                           uint row [[thread_position_in_grid]], uint tile [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                           ushort group [[simdgroup_index_in_threadgroup]]) {
    uint null_row = 0;
    if (row < p.rows) {
        const long index = ma_source(p, indices, row);
        if (index < 0) {
            null_row = 1;
        } else {
            device const MAChunk& chunk = chunks[ma_find(chunks, p.chunks, ulong(index))];
            null_row = ma_valid(chunk, ulong(index) - chunk.first) ? 0 : 1;
        }
    }
    threadgroup uint parts[MA_GPU_SIMD_GROUPS];
    ma_block_sum(null_row, counts, parts, tile, tid, lane, group);
}

// ---- filter ----------------------------------------------------------------

inline bool ma_selected(constant MAFilterParams& p, device const MAChunk* chunks, ulong row, thread bool& null_row) {
    device const MAChunk& chunk = chunks[ma_find(chunks, p.chunks, row)];
    const ulong local = row - chunk.first;
    null_row = !ma_valid(chunk, local);
    return null_row ? p.emit_nulls != 0 : ma_bit(chunk.values, local);
}
kernel void ma_filter_flags(constant MAFilterParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]],
                            device ulong* flags [[buffer(2)]], uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    bool null_row;
    flags[row] = ma_selected(p, chunks, row, null_row) ? 1 : 0;
}
// Each output row gets its source row, or -1 for an emitted null.
kernel void ma_filter_compact(constant MAFilterParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]],
                              device const ulong* positions [[buffer(2)]], device long* indices [[buffer(3)]],
                              uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    bool null_row;
    if (ma_selected(p, chunks, row, null_row)) indices[positions[row]] = null_row ? -1 : long(row);
}

// ---- sort ------------------------------------------------------------------

// Order-preserving value bits for the CPU's record transforms, before any
// descending inversion. Returns false for a NaN, whose record is a class.
inline bool ma_normalize(constant MASortEncodeParams& p, thread ulong& value, uint width) {
    const ulong sign = 1ul << (width * 8 - 1);
    if (p.transform == MA_TRANSFORM_SIGNED) {
        value ^= sign;
    } else if (p.transform == MA_TRANSFORM_FLOAT) {
        const ulong magnitude = sign - 1, infinity = width == 4 ? 0x7f800000ul : 0x7ff0000000000000ul;
        if ((value & magnitude) > infinity) return false; // every NaN payload ties
        if (value == sign) value = 0;                     // -0 ties with +0
        value = value & sign ? ~value : value | sign;
    }
    return true;
}
inline ulong ma_mask(ulong value, uint width) { return width == 8 ? value : value & ((1ul << (width * 8)) - 1); }

// Values up to 8 bytes: (value, class) of one row.
template <typename T>
inline uint ma_record(constant MASortEncodeParams& p, device const MAChunk& chunk, ulong local, thread ulong& value) {
    value = 0;
    if (!ma_valid(chunk, local)) return p.null_class;
    if (p.transform == MA_TRANSFORM_BOOLEAN) value = ma_bit(chunk.values, local) ? 1 : 0;
    else value = ulong(((device const T*)chunk.values)[local]);
    if (!ma_normalize(p, value, sizeof(T))) {
        value = 0;
        return p.nan_class;
    }
    if (p.descending) value = ~value;
    value = ma_mask(value, sizeof(T));
    return p.value_class;
}

// One- and two-byte values (and Booleans): value | class << width bits, as uint keys.
template <typename T>
inline void ma_encode_narrow(constant MASortEncodeParams& p, device const MAChunk* chunks, device atomic_uint* classes,
                             device uint* keys, uint row) {
    if (row >= p.rows) return;
    device const MAChunk& chunk = chunks[ma_find(chunks, p.chunks, row)];
    ulong value;
    const uint klass = ma_record<T>(p, chunk, row - chunk.first, value);
    keys[row] = uint(value) | (klass << (sizeof(T) * 8));
    atomic_fetch_or_explicit(classes, 1u << klass, memory_order_relaxed);
}
kernel void ma_sort_encode_w1(constant MASortEncodeParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]],
                              device atomic_uint* classes [[buffer(2)]], device uint* keys [[buffer(4)]],
                              uint row [[thread_position_in_grid]]) {
    ma_encode_narrow<uchar>(p, chunks, classes, keys, row);
}
kernel void ma_sort_encode_w2(constant MASortEncodeParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]],
                              device atomic_uint* classes [[buffer(2)]], device uint* keys [[buffer(4)]],
                              uint row [[thread_position_in_grid]]) {
    ma_encode_narrow<ushort>(p, chunks, classes, keys, row);
}
// Four-byte values: value | class << 32, as ulong keys.
kernel void ma_sort_encode_w4(constant MASortEncodeParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]],
                              device atomic_uint* classes [[buffer(2)]], device ulong* keys [[buffer(4)]],
                              uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    device const MAChunk& chunk = chunks[ma_find(chunks, p.chunks, row)];
    ulong value;
    const uint klass = ma_record<uint>(p, chunk, row - chunk.first, value);
    keys[row] = value | (ulong(klass) << 32);
    atomic_fetch_or_explicit(classes, 1u << klass, memory_order_relaxed);
}
// Eight-byte values: the value key, then a separate class key.
kernel void ma_sort_encode_w8(constant MASortEncodeParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]],
                              device atomic_uint* classes [[buffer(2)]], device ulong* keys [[buffer(4)]],
                              device uint* class_keys [[buffer(5)]], uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    device const MAChunk& chunk = chunks[ma_find(chunks, p.chunks, row)];
    ulong value;
    const uint klass = ma_record<ulong>(p, chunk, row - chunk.first, value);
    keys[row] = value;
    class_keys[row] = klass;
    atomic_fetch_or_explicit(classes, 1u << klass, memory_order_relaxed);
}
// Signed 16- and 32-byte decimals: little-endian words, sign bit in the last,
// then a class key. Bindings 4.. hold the words, then the class keys.
template <uint WORDS>
inline void ma_encode_wide(constant MASortEncodeParams& p, device const MAChunk* chunks, device atomic_uint* classes,
                           device ulong* const* words, device uint* class_keys, uint row) {
    if (row >= p.rows) return;
    device const MAChunk& chunk = chunks[ma_find(chunks, p.chunks, row)];
    const ulong local = row - chunk.first;
    uint klass = p.null_class;
    ulong value[WORDS];
    for (uint word = 0; word < WORDS; ++word) value[word] = 0;
    if (ma_valid(chunk, local)) {
        device const ulong* source = (device const ulong*)chunk.values + local * WORDS;
        for (uint word = 0; word < WORDS; ++word) value[word] = source[word];
        if (p.transform == MA_TRANSFORM_SIGNED) value[WORDS - 1] ^= 1ul << 63;
        if (p.descending)
            for (uint word = 0; word < WORDS; ++word) value[word] = ~value[word];
        klass = p.value_class;
    }
    for (uint word = 0; word < WORDS; ++word) words[word][row] = value[word];
    class_keys[row] = klass;
    atomic_fetch_or_explicit(classes, 1u << klass, memory_order_relaxed);
}
kernel void ma_sort_encode_w16(constant MASortEncodeParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]],
                               device atomic_uint* classes [[buffer(2)]], device ulong* w0 [[buffer(4)]],
                               device ulong* w1 [[buffer(5)]], device uint* class_keys [[buffer(6)]],
                               uint row [[thread_position_in_grid]]) {
    device ulong* words[2] = {w0, w1};
    ma_encode_wide<2>(p, chunks, classes, words, class_keys, row);
}
kernel void ma_sort_encode_w32(constant MASortEncodeParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]],
                               device atomic_uint* classes [[buffer(2)]], device ulong* w0 [[buffer(4)]],
                               device ulong* w1 [[buffer(5)]], device ulong* w2 [[buffer(6)]],
                               device ulong* w3 [[buffer(7)]], device uint* class_keys [[buffer(8)]],
                               uint row [[thread_position_in_grid]]) {
    device ulong* words[4] = {w0, w1, w2, w3};
    ma_encode_wide<4>(p, chunks, classes, words, class_keys, row);
}

// Dictionary keys: each code's rank across every dictionary (null entries have
// rank ~0ul and sort as nulls). Compact keys hold rank | class << 32; others
// a rank key, then a class key.
template <typename I>
inline void ma_encode_dictionary(constant MASortEncodeParams& p, device const MAChunk* chunks,
                                 device atomic_uint* classes, device const ulong* ranks, device ulong* keys,
                                 device uint* class_keys, uint row) {
    if (row >= p.rows) return;
    device const MAChunk& chunk = chunks[ma_find(chunks, p.chunks, row)];
    const ulong local = row - chunk.first;
    uint klass = p.null_class;
    ulong value = 0;
    if (ma_valid(chunk, local)) {
        const ulong rank = ranks[chunk.base + ulong(((device const I*)chunk.values)[local])];
        if (rank != ~0ul) {
            value = p.descending ? ~rank : rank;
            if (p.compact) value &= 0xfffffffful;
            klass = p.value_class;
        }
    }
    if (p.compact) {
        keys[row] = value | (ulong(klass) << 32);
    } else {
        keys[row] = value;
        class_keys[row] = klass;
    }
    atomic_fetch_or_explicit(classes, 1u << klass, memory_order_relaxed);
}
#define MA_ENCODE_DICTIONARY(NAME, TYPE)                                                                     \
    kernel void NAME(constant MASortEncodeParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]], \
                     device atomic_uint* classes [[buffer(2)]], device const ulong* ranks [[buffer(3)]],     \
                     device ulong* keys [[buffer(4)]], device uint* class_keys [[buffer(5)]],               \
                     uint row [[thread_position_in_grid]]) {                                                 \
        ma_encode_dictionary<TYPE>(p, chunks, classes, ranks, keys, class_keys, row);                       \
    }
MA_ENCODE_DICTIONARY(ma_sort_encode_dictionary_c, char)
MA_ENCODE_DICTIONARY(ma_sort_encode_dictionary_C, uchar)
MA_ENCODE_DICTIONARY(ma_sort_encode_dictionary_s, short)
MA_ENCODE_DICTIONARY(ma_sort_encode_dictionary_S, ushort)
MA_ENCODE_DICTIONARY(ma_sort_encode_dictionary_i, int)
MA_ENCODE_DICTIONARY(ma_sort_encode_dictionary_I, uint)
MA_ENCODE_DICTIONARY(ma_sort_encode_dictionary_l, long)
MA_ENCODE_DICTIONARY(ma_sort_encode_dictionary_L, ulong)

// ---- inversion -------------------------------------------------------------

// Null rows are skipped. A seen bitmap finds repeats; first error rows let the
// host report what a sequential scan meets first.
template <typename I>
inline void ma_invert_rows_check(constant MAInvertParams& p, device const MAChunk* chunks, device atomic_uint* seen,
                                 device atomic_uint* errors, device uint* null_counts, threadgroup uint* parts,
                                 uint row, uint tile, uint tid, ushort lane, ushort group) {
    uint null_row = 0;
    if (row < p.limit) {
        device const MAChunk& chunk = chunks[ma_find(chunks, p.chunks, row)];
        const ulong local = row - chunk.first;
        if (!ma_valid(chunk, local)) {
            null_row = 1;
        } else {
            const I index = ((device const I*)chunk.values)[local];
            if (index < I(0)) {
                atomic_fetch_min_explicit(&errors[MA_FIRST_NEGATIVE], row, memory_order_relaxed);
            } else if (ulong(index) >= p.rows) {
                atomic_fetch_min_explicit(&errors[MA_FIRST_OUTSIDE], row, memory_order_relaxed);
            } else {
                const ulong target = ulong(index);
                const uint bit = 1u << uint(target & 31);
                if (atomic_fetch_or_explicit(&seen[target >> 5], bit, memory_order_relaxed) & bit)
                    atomic_fetch_or_explicit(&errors[0], MA_GPU_ERROR_REPEAT, memory_order_relaxed);
            }
        }
    }
    ma_block_sum(null_row, null_counts, parts, tile, tid, lane, group);
}
#define MA_INVERT_CHECK(NAME, TYPE)                                                                          \
    kernel void NAME(constant MAInvertParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]],   \
                     device atomic_uint* seen [[buffer(2)]], device atomic_uint* errors [[buffer(3)]],       \
                     device uint* null_counts [[buffer(4)]], uint row [[thread_position_in_grid]],           \
                     uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],   \
                     ushort lane [[thread_index_in_simdgroup]], ushort group [[simdgroup_index_in_threadgroup]]) { \
        threadgroup uint parts[MA_GPU_SIMD_GROUPS];                                                          \
        ma_invert_rows_check<TYPE>(p, chunks, seen, errors, null_counts, parts, row, tile, tid, lane, group); \
    }
MA_INVERT_CHECK(ma_invert_rows_check_c, char)
MA_INVERT_CHECK(ma_invert_rows_check_C, uchar)
MA_INVERT_CHECK(ma_invert_rows_check_s, short)
MA_INVERT_CHECK(ma_invert_rows_check_S, ushort)
MA_INVERT_CHECK(ma_invert_rows_check_i, int)
MA_INVERT_CHECK(ma_invert_rows_check_I, uint)
MA_INVERT_CHECK(ma_invert_rows_check_l, long)
MA_INVERT_CHECK(ma_invert_rows_check_L, ulong)

// out[index] = row, in the index width; checked indices are in range and distinct.
template <typename T>
inline void ma_invert_rows_scatter(constant MAInvertParams& p, device const MAChunk* chunks, device T* out, uint row) {
    if (row >= p.rows) return;
    device const MAChunk& chunk = chunks[ma_find(chunks, p.chunks, row)];
    const ulong local = row - chunk.first;
    if (ma_valid(chunk, local)) out[ulong(((device const T*)chunk.values)[local])] = T(row);
}
#define MA_INVERT_SCATTER(NAME, TYPE)                                                                        \
    kernel void NAME(constant MAInvertParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]],   \
                     device TYPE* out [[buffer(2)]], uint row [[thread_position_in_grid]]) {                 \
        ma_invert_rows_scatter<TYPE>(p, chunks, out, row);                                                   \
    }
MA_INVERT_SCATTER(ma_invert_rows_scatter_w1, uchar)
MA_INVERT_SCATTER(ma_invert_rows_scatter_w2, ushort)
MA_INVERT_SCATTER(ma_invert_rows_scatter_w4, uint)
MA_INVERT_SCATTER(ma_invert_rows_scatter_w8, ulong)
