// columns.metal - column-level kernels over chunk tables.
//
// Each kernel reads a chunked column through a table of chunk addresses (see
// MAChunk), so one dispatch covers any number of chunks. Arrow arrays here
// have zero offsets: row r of a chunk is element r of its values and bit r of
// its validity. Outputs follow the CPU builders: null slots read as zero, and
// bit words have one owning thread. Binding tables: ma_kernels.h.
#include "ma_msl.h"
#include "ma_kernels.h"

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
// All 32 SIMD lanes stay alive for simd_min/simd_max + load-guarded atomics (Q3).
kernel void ma_column_take_track(constant MAColumnTakeParams& p [[buffer(0)]],
                                 device const MAChunk* indices [[buffer(1)]], device const MAChunk* values [[buffer(2)]],
                                 device const long* global [[buffer(3)]], device atomic_uint* first_valid [[buffer(4)]],
                                 device atomic_uint* referenced [[buffer(5)]], uint row [[thread_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    const long g = row < p.rows ? global[row] : -1l;
    const bool active = row < p.rows && g >= 0;
    const uint entry = active ? (p.index_chunks == 1u ? 0u : ma_find(indices, p.index_chunks, row)) : UINT_MAX;
    const uint min_entry = simd_min(entry);
    const uint max_entry = simd_max(active ? entry : 0u);
    const uint min_row = simd_min(active ? row : UINT_MAX);
    if (min_entry != UINT_MAX) {
        if (min_entry == max_entry) {
            if (lane == 0u && atomic_load_explicit(&first_valid[min_entry], memory_order_relaxed) > min_row)
                atomic_fetch_min_explicit(&first_valid[min_entry], min_row, memory_order_relaxed);
        } else if (active && atomic_load_explicit(&first_valid[entry], memory_order_relaxed) > row) {
            atomic_fetch_min_explicit(&first_valid[entry], row, memory_order_relaxed);
        }
    }
    if (active) {
        const uint source = p.value_chunks == 1u ? 0u : ma_find(values, p.value_chunks, ulong(g));
        device atomic_uint* ref = &referenced[ulong(entry) * p.value_chunks + source];
        if (atomic_load_explicit(ref, memory_order_relaxed) == 0u)
            atomic_store_explicit(ref, 1u, memory_order_relaxed);
    }
}

// Internal invariant verifier for gather_unchecked under MA_ASSERT_INTERNAL=1.
kernel void ma_check_internal_indices(constant MAColumnTakeParams& p [[buffer(0)]],
                                      device const long* indices [[buffer(1)]],
                                      device atomic_uint* flags [[buffer(2)]],
                                      uint row [[thread_position_in_grid]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    bool bad = false;
    if (row < p.rows) {
        const long idx = indices[row];
        if (idx < 0) bad = (p.nullable == 0u || idx != -1l);
        else if (ulong(idx) >= p.total) bad = true;
    }
    if (simd_any(bad) && lane == 0u)
        atomic_fetch_or_explicit(flags, MA_GPU_ERROR_RANGE, memory_order_relaxed);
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
template <typename T>
inline void ma_gather_valid(constant MAGatherParams& p, device const long* indices, device const MAChunk* chunks,
                            device T* out, device uint* out_validity, uint row, ushort lane) {
    const bool active = row < p.rows;
    bool is_valid = false;
    T result = T(0);
    if (active) {
        const long index = ma_source(p, indices, row);
        if (index >= 0) {
            device const MAChunk& chunk = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, ulong(index))];
            const ulong local = ulong(index) - chunk.first;
            if (ma_valid(chunk, local)) {
                is_valid = true;
                result = ((device const T*)chunk.values)[local];
            }
        }
        out[row] = result;
    }
    const uint bits = uint(ulong(simd_ballot(is_valid)));
    if (lane == 0u && active) out_validity[row >> 5] = bits;
}
#define MA_GATHER(NAME, VALID_NAME, TYPE)                                                                    \
    kernel void NAME(constant MAGatherParams& p [[buffer(0)]], device const long* indices [[buffer(1)]],     \
                     device const MAChunk* chunks [[buffer(2)]], device TYPE* out [[buffer(3)]],             \
                     uint row [[thread_position_in_grid]]) {                                                 \
        ma_gather<TYPE>(p, indices, chunks, out, row);                                                       \
    }                                                                                                        \
    kernel void VALID_NAME(constant MAGatherParams& p [[buffer(0)]], device const long* indices [[buffer(1)]],\
                           device const MAChunk* chunks [[buffer(2)]], device TYPE* out [[buffer(3)]],       \
                           device uint* out_validity [[buffer(4)]], uint row [[thread_position_in_grid]],    \
                           ushort lane [[thread_index_in_simdgroup]]) {                                      \
        ma_gather_valid<TYPE>(p, indices, chunks, out, out_validity, row, lane);                             \
    }
MA_GATHER(ma_gather_w1, ma_gather_valid_w1, uchar)
MA_GATHER(ma_gather_w2, ma_gather_valid_w2, ushort)
MA_GATHER(ma_gather_w4, ma_gather_valid_w4, uint)
MA_GATHER(ma_gather_w8, ma_gather_valid_w8, ulong)
MA_GATHER(ma_gather_w16, ma_gather_valid_w16, ulong2)

// Multi-column fixed-width gather reading each index once and emitting inline
// simd_ballot validity words for nullable output columns (C6). All 32 lanes
// stay alive across every column's simd_ballot.
kernel void ma_gather_columns_valid(constant MAGatherMultiParams& p [[buffer(0)]],
                                    device const long* indices [[buffer(1)]],
                                    device const MAGatherColumn* columns [[buffer(2)]],
                                    uint row [[thread_position_in_grid]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    const bool active = row < p.rows;
    const long index = active ? (p.identity ? long(p.index_offset + row) : indices[p.index_offset + row]) : -1l;
    for (uint c = 0; c < p.columns; ++c) {
        const MAGatherColumn col = columns[c];
        bool is_valid = false;
        ulong local = 0ul;
        device const uchar* vals = nullptr;
        if (active && index >= 0 && col.count > 0u) {
            device const MAChunk* chunks = (device const MAChunk*)col.chunks;
            device const MAChunk& chunk = chunks[col.count == 1u ? 0u : ma_find(chunks, col.count, ulong(index))];
            local = ulong(index) - chunk.first;
            if (ma_valid(chunk, local)) {
                is_valid = true;
                vals = chunk.values;
            }
        }
        if (active) {
            device uchar* out = col.values_out;
            switch (col.width) {
            case 1u: out[row] = is_valid ? vals[local] : uchar(0); break;
            case 2u: ((device ushort*)out)[row] = is_valid ? ((device const ushort*)vals)[local] : ushort(0); break;
            case 4u: ((device uint*)out)[row] = is_valid ? ((device const uint*)vals)[local] : uint(0); break;
            case 8u: ((device ulong*)out)[row] = is_valid ? ((device const ulong*)vals)[local] : ulong(0); break;
            case 16u: ((device ulong2*)out)[row] = is_valid ? ((device const ulong2*)vals)[local] : ulong2(0ul); break;
            }
        }
        if (col.validity_out) {
            const uint bits = uint(ulong(simd_ballot(is_valid)));
            if (lane == 0u && active) ((device uint*)col.validity_out)[row >> 5] = bits;
        }
    }
}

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
// One thread per output row, packed via simd_ballot (all 32 lanes stay alive).
kernel void ma_gather_bits(constant MAGatherParams& p [[buffer(0)]], device const long* indices [[buffer(1)]],
                           device const MAChunk* chunks [[buffer(2)]], device uint* out [[buffer(3)]],
                           uint row [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const bool active = row < p.rows;
    bool bit_set = false;
    if (active) {
        const long index = ma_source(p, indices, row);
        if (index >= 0) {
            device const MAChunk& chunk = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, ulong(index))];
            const ulong local = ulong(index) - chunk.first;
            bit_set = ma_valid(chunk, local) && (!p.values || ma_bit(chunk.values, local));
        }
    }
    const uint bits = uint(ulong(simd_ballot(bit_set)));
    if (lane == 0u && active) out[row >> 5] = bits;
}

// Multi-column null counter over shared global indices (up to 4 columns per TG).
kernel void ma_count_nulls_multi(constant MAGatherNullParams& p [[buffer(0)]],
                                 device const long* indices [[buffer(1)]],
                                 device const MAFilterNullColumn* columns [[buffer(2)]],
                                 device uint* counts [[buffer(3)]],
                                 uint group_id [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort group [[simdgroup_index_in_threadgroup]]) {
    const uint col_blocks = (p.columns + 3u) / 4u;
    const uint tile = group_id / col_blocks;
    const uint col_base = (group_id % col_blocks) * 4u;
    const ulong row = ulong(tile) * MA_GPU_THREADS + tid;
    uint missing[4] = {0u, 0u, 0u, 0u};
    if (tile < p.tiles && row < p.rows) {
        const long index = p.identity ? long(p.index_offset + row) : indices[p.index_offset + row];
        if (index < 0) {
            for (uint k = 0; k < 4u && col_base + k < p.columns; ++k) missing[k] = 1u;
        } else {
            const ulong uidx = ulong(index);
            for (uint k = 0; k < 4u && col_base + k < p.columns; ++k) {
                const MAFilterNullColumn desc = columns[col_base + k];
                device const MAChunk* chunks = (device const MAChunk*)desc.chunks;
                device const MAChunk& chunk = chunks[desc.count == 1u ? 0u : ma_find(chunks, desc.count, uidx)];
                missing[k] = ma_valid(chunk, uidx - chunk.first) ? 0u : 1u;
            }
        }
    }
    threadgroup uint parts[4 * MA_GPU_SIMD_GROUPS];
    for (uint k = 0; k < 4u; ++k) {
        const uint sub = simd_sum(missing[k]);
        if (lane == 0u) parts[k * MA_GPU_SIMD_GROUPS + group] = sub;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u && tile < p.tiles && col_base + tid < p.columns) {
        uint total = 0u;
        for (uint g = 0; g < MA_GPU_SIMD_GROUPS; ++g) total += parts[tid * MA_GPU_SIMD_GROUPS + g];
        counts[ulong(tile) * p.columns + col_base + tid] = total;
    }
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

// Merge per-lane class bits across the SIMD group with a load guard before
// issuing an atomic OR (Q3). Every lane in the 32-lane SIMD group MUST call it.
inline void ma_record_classes(device atomic_uint* classes, bool active, uint klass, ushort lane) {
    const uint cmask = simd_or(active ? (1u << klass) : 0u);
    if (lane == 0u && cmask != 0u &&
        (atomic_load_explicit(classes, memory_order_relaxed) & cmask) != cmask) {
        atomic_fetch_or_explicit(classes, cmask, memory_order_relaxed);
    }
}

// Zero-class-key IEEE-754 bit-packing (C3): all finite and +-Inf f32 values map
// to [0x007fffff, 0xff800000] (and f64 to [0x000fffffffffffff, 0xfff0000000000000])
// symmetrically under ~x for descending. Map null/NaN into the free endpoints.
inline uint ma_pack_f32_key(uint bits, bool valid, bool descending, uint value_class, uint nan_class, uint null_class) {
    const bool nulls_first = null_class < value_class;
    const uint null_key = nulls_first ? 0u : 0xffffffffu;
    if (!valid) return null_key;
    const uint sign = 0x80000000u;
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        if (nan_class < value_class) return nan_class == null_class ? 0u : (nan_class < null_class ? 0u : 1u);
        return nan_class == null_class ? 0xffffffffu : (nan_class > null_class ? 0xffffffffu : 0xfffffffeu);
    }
    if (bits == sign) bits = 0u;
    bits = (bits & sign) ? ~bits : (bits | sign);
    return descending ? ~bits : bits;
}
inline ulong ma_pack_f64_key(ulong bits, bool valid, bool descending, uint value_class, uint nan_class, uint null_class) {
    const bool nulls_first = null_class < value_class;
    const ulong null_key = nulls_first ? 0ul : 0xfffffffffffffffful;
    if (!valid) return null_key;
    const ulong sign = 0x8000000000000000ul;
    if ((bits & 0x7ffffffffffffffful) > 0x7ff0000000000000ul) {
        if (nan_class < value_class) return nan_class == null_class ? 0ul : (nan_class < null_class ? 0ul : 1ul);
        return nan_class == null_class ? 0xfffffffffffffffful
                                       : (nan_class > null_class ? 0xfffffffffffffffful : 0xfffffffffffffffeul);
    }
    if (bits == sign) bits = 0ul;
    bits = (bits & sign) ? ~bits : (bits | sign);
    return descending ? ~bits : bits;
}

// One- and two-byte values (and Booleans): value | class << width bits, as uint keys.
template <typename T>
inline void ma_encode_narrow(constant MASortEncodeParams& p, device const MAChunk* chunks, device atomic_uint* classes,
                             device uint* keys, uint row, ushort lane) {
    const bool active = row < p.rows;
    uint klass = 0u;
    if (active) {
        device const MAChunk& chunk = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, row)];
        ulong value;
        klass = ma_record<T>(p, chunk, row - chunk.first, value);
        keys[row] = uint(value) | (klass << (sizeof(T) * 8));
    }
    ma_record_classes(classes, active, klass, lane);
}
kernel void ma_sort_encode_w1(constant MASortEncodeParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]],
                              device atomic_uint* classes [[buffer(2)]], device uint* keys [[buffer(4)]],
                              uint row [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    ma_encode_narrow<uchar>(p, chunks, classes, keys, row, lane);
}
kernel void ma_sort_encode_w2(constant MASortEncodeParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]],
                              device atomic_uint* classes [[buffer(2)]], device uint* keys [[buffer(4)]],
                              uint row [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    ma_encode_narrow<ushort>(p, chunks, classes, keys, row, lane);
}
// Four-byte nullable integer values: value | class << 32, as ulong keys.
kernel void ma_sort_encode_w4(constant MASortEncodeParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]],
                              device atomic_uint* classes [[buffer(2)]], device ulong* keys [[buffer(4)]],
                              uint row [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const bool active = row < p.rows;
    uint klass = 0u;
    if (active) {
        device const MAChunk& chunk = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, row)];
        ulong value;
        klass = ma_record<uint>(p, chunk, row - chunk.first, value);
        keys[row] = value | (ulong(klass) << 32);
    }
    ma_record_classes(classes, active, klass, lane);
}
// Four-byte non-null integer values (multi-chunk) -> native uint32 keys (C3).
kernel void ma_sort_encode_w4_u32(constant MASortEncodeParams& p [[buffer(0)]],
                                  device const MAChunk* chunks [[buffer(1)]],
                                  device uint* keys [[buffer(4)]],
                                  uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    device const MAChunk& chunk = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, row)];
    uint v = ((device const uint*)chunk.values)[row - chunk.first];
    if (p.transform == MA_TRANSFORM_SIGNED) v ^= 0x80000000u;
    if (p.descending) v = ~v;
    keys[row] = v;
}
// Four-byte float32 (nullable or non-null) -> zero-class-key uint32 keys (C3).
kernel void ma_sort_encode_f4(constant MASortEncodeParams& p [[buffer(0)]],
                              device const MAChunk* chunks [[buffer(1)]],
                              device uint* keys [[buffer(4)]],
                              uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    device const MAChunk& chunk = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, row)];
    const ulong local = row - chunk.first;
    const bool valid = ma_valid(chunk, local);
    const uint bits = valid ? ((device const uint*)chunk.values)[local] : 0u;
    keys[row] = ma_pack_f32_key(bits, valid, p.descending != 0u, p.value_class, p.nan_class, p.null_class);
}
// Eight-byte values: the value key, then a separate class key.
kernel void ma_sort_encode_w8(constant MASortEncodeParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]],
                              device atomic_uint* classes [[buffer(2)]], device ulong* keys [[buffer(4)]],
                              device uint* class_keys [[buffer(5)]], uint row [[thread_position_in_grid]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    const bool active = row < p.rows;
    uint klass = 0u;
    if (active) {
        device const MAChunk& chunk = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, row)];
        ulong value;
        klass = ma_record<ulong>(p, chunk, row - chunk.first, value);
        keys[row] = value;
        class_keys[row] = klass;
    }
    ma_record_classes(classes, active, klass, lane);
}
// Eight-byte non-null integer values (multi-chunk) without class_keys (C3).
kernel void ma_sort_encode_w8_noclass(constant MASortEncodeParams& p [[buffer(0)]],
                                      device const MAChunk* chunks [[buffer(1)]],
                                      device ulong* keys [[buffer(4)]],
                                      uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    device const MAChunk& chunk = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, row)];
    ulong v = ((device const ulong*)chunk.values)[row - chunk.first];
    if (p.transform == MA_TRANSFORM_SIGNED) v ^= 0x8000000000000000ul;
    if (p.descending) v = ~v;
    keys[row] = v;
}
// Eight-byte float64 (nullable or non-null) -> zero-class-key ulong keys (C3).
kernel void ma_sort_encode_f8(constant MASortEncodeParams& p [[buffer(0)]],
                              device const MAChunk* chunks [[buffer(1)]],
                              device ulong* keys [[buffer(4)]],
                              uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    device const MAChunk& chunk = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, row)];
    const ulong local = row - chunk.first;
    const bool valid = ma_valid(chunk, local);
    const ulong bits = valid ? ((device const ulong*)chunk.values)[local] : 0ul;
    keys[row] = ma_pack_f64_key(bits, valid, p.descending != 0u, p.value_class, p.nan_class, p.null_class);
}
// Signed 16- and 32-byte decimals: little-endian words, sign bit in the last,
// then a class key. Bindings 4.. hold the words, then the class keys.
template <uint WORDS>
inline void ma_encode_wide(constant MASortEncodeParams& p, device const MAChunk* chunks, device atomic_uint* classes,
                           device ulong* const* words, device uint* class_keys, uint row, ushort lane) {
    const bool active = row < p.rows;
    uint klass = 0u;
    if (active) {
        device const MAChunk& chunk = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, row)];
        const ulong local = row - chunk.first;
        klass = p.null_class;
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
    }
    ma_record_classes(classes, active, klass, lane);
}
kernel void ma_sort_encode_w16(constant MASortEncodeParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]],
                               device atomic_uint* classes [[buffer(2)]], device ulong* w0 [[buffer(4)]],
                               device ulong* w1 [[buffer(5)]], device uint* class_keys [[buffer(6)]],
                               uint row [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    device ulong* words[2] = {w0, w1};
    ma_encode_wide<2>(p, chunks, classes, words, class_keys, row, lane);
}
kernel void ma_sort_encode_w32(constant MASortEncodeParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]],
                               device atomic_uint* classes [[buffer(2)]], device ulong* w0 [[buffer(4)]],
                               device ulong* w1 [[buffer(5)]], device ulong* w2 [[buffer(6)]],
                               device ulong* w3 [[buffer(7)]], device uint* class_keys [[buffer(8)]],
                               uint row [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    device ulong* words[4] = {w0, w1, w2, w3};
    ma_encode_wide<4>(p, chunks, classes, words, class_keys, row, lane);
}

// Dictionary keys: each code's rank across every dictionary (null entries have
// rank ~0ul and sort as nulls). Dictionaries with entries <= 2^32 - 3 pack
// into native uint32 keys in [0, entries + 1] (no class_keys, minimal digits).
template <typename I>
inline void ma_encode_dictionary(constant MASortEncodeParams& p, device const MAChunk* chunks,
                                 device atomic_uint* classes, device const ulong* ranks, device ulong* keys,
                                 device uint* class_keys, uint row, ushort lane) {
    const bool active = row < p.rows;
    uint klass = 0u;
    if (active) {
        device const MAChunk& chunk = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, row)];
        const ulong local = row - chunk.first;
        klass = p.null_class;
        ulong value = 0;
        if (ma_valid(chunk, local)) {
            const ulong rank = ranks[chunk.base + ulong(((device const I*)chunk.values)[local])];
            if (rank == ~1ul) {
                klass = p.nan_class;
            } else if (rank != ~0ul) {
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
    }
    ma_record_classes(classes, active, klass, lane);
}
template <typename I>
inline void ma_encode_dictionary_u32(constant MASortEncodeParams& p, device const MAChunk* chunks,
                                     device const ulong* ranks, device uint* keys, uint row) {
    if (row >= p.rows) return;
    const uint entries = p.reserved;
    if (entries == 0u) {
        keys[row] = 0u;
        return;
    }
    const bool nulls_first = p.null_class < p.value_class;
    const uint null_key = nulls_first ? 0u : (p.nan_class == p.null_class ? entries : entries + 1u);
    const uint nan_key = nulls_first ? (p.nan_class == p.null_class ? 0u : 1u) : entries;
    device const MAChunk& chunk = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, row)];
    const ulong local = row - chunk.first;
    uint out = null_key;
    if (ma_valid(chunk, local)) {
        const ulong rank = ranks[chunk.base + ulong(((device const I*)chunk.values)[local])];
        if (rank == ~1ul) {
            out = nan_key;
        } else if (rank != ~0ul) {
            const uint v = p.descending ? (entries - 1u - uint(rank)) : uint(rank);
            out = nulls_first ? (v + 2u) : v;
        }
    }
    keys[row] = out;
}
#define MA_ENCODE_DICTIONARY(NAME, NAME_U32, TYPE)                                                           \
    kernel void NAME(constant MASortEncodeParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]],\
                     device atomic_uint* classes [[buffer(2)]], device const ulong* ranks [[buffer(3)]],     \
                     device ulong* keys [[buffer(4)]], device uint* class_keys [[buffer(5)]],                \
                     uint row [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {      \
        ma_encode_dictionary<TYPE>(p, chunks, classes, ranks, keys, class_keys, row, lane);                  \
    }                                                                                                        \
    kernel void NAME_U32(constant MASortEncodeParams& p [[buffer(0)]],                                       \
                         device const MAChunk* chunks [[buffer(1)]],                                         \
                         device const ulong* ranks [[buffer(3)]],                                            \
                         device uint* keys [[buffer(4)]], uint row [[thread_position_in_grid]]) {            \
        ma_encode_dictionary_u32<TYPE>(p, chunks, ranks, keys, row);                                         \
    }
MA_ENCODE_DICTIONARY(ma_sort_encode_dictionary_c, ma_sort_encode_dictionary_u32_c, char)
MA_ENCODE_DICTIONARY(ma_sort_encode_dictionary_C, ma_sort_encode_dictionary_u32_C, uchar)
MA_ENCODE_DICTIONARY(ma_sort_encode_dictionary_s, ma_sort_encode_dictionary_u32_s, short)
MA_ENCODE_DICTIONARY(ma_sort_encode_dictionary_S, ma_sort_encode_dictionary_u32_S, ushort)
MA_ENCODE_DICTIONARY(ma_sort_encode_dictionary_i, ma_sort_encode_dictionary_u32_i, int)
MA_ENCODE_DICTIONARY(ma_sort_encode_dictionary_I, ma_sort_encode_dictionary_u32_I, uint)
MA_ENCODE_DICTIONARY(ma_sort_encode_dictionary_l, ma_sort_encode_dictionary_u32_l, long)
MA_ENCODE_DICTIONARY(ma_sort_encode_dictionary_L, ma_sort_encode_dictionary_u32_L, ulong)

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
    if (!p.reserved) ma_block_sum(null_row, null_counts, parts, tile, tid, lane, group);
}
// Fused check + scatter (S4b): write out[target] only on the unique first claim
// of seen[target] so duplicate indices never race.
template <typename I, typename U>
inline void ma_invert_rows_check_scatter(constant MAInvertParams& p, device const MAChunk* chunks,
                                         device atomic_uint* seen, device atomic_uint* errors,
                                         device U* out, uint row) {
    if (row >= p.limit) return;
    device const MAChunk& chunk = chunks[p.chunks == 1u ? 0u : ma_find(chunks, p.chunks, row)];
    const ulong local = row - chunk.first;
    if (!ma_valid(chunk, local)) return;
    const I index = ((device const I*)chunk.values)[local];
    if (index < I(0)) {
        atomic_fetch_min_explicit(&errors[MA_FIRST_NEGATIVE], row, memory_order_relaxed);
    } else if (ulong(index) >= p.rows) {
        atomic_fetch_min_explicit(&errors[MA_FIRST_OUTSIDE], row, memory_order_relaxed);
    } else {
        const ulong target = ulong(index);
        const uint bit = 1u << uint(target & 31);
        if (atomic_fetch_or_explicit(&seen[target >> 5], bit, memory_order_relaxed) & bit) {
            atomic_fetch_or_explicit(&errors[0], MA_GPU_ERROR_REPEAT, memory_order_relaxed);
        } else {
            out[target] = U(row);
        }
    }
}
#define MA_INVERT_CHECK(NAME, CS_NAME, TYPE, UTYPE)                                                          \
    kernel void NAME(constant MAInvertParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]],   \
                     device atomic_uint* seen [[buffer(2)]], device atomic_uint* errors [[buffer(3)]],       \
                     device uint* null_counts [[buffer(4)]], uint row [[thread_position_in_grid]],           \
                     uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],   \
                     ushort lane [[thread_index_in_simdgroup]], ushort group [[simdgroup_index_in_threadgroup]]) { \
        threadgroup uint parts[MA_GPU_SIMD_GROUPS];                                                          \
        ma_invert_rows_check<TYPE>(p, chunks, seen, errors, null_counts, parts, row, tile, tid, lane, group); \
    }                                                                                                        \
    kernel void CS_NAME(constant MAInvertParams& p [[buffer(0)]], device const MAChunk* chunks [[buffer(1)]],\
                        device atomic_uint* seen [[buffer(2)]], device atomic_uint* errors [[buffer(3)]],    \
                        device UTYPE* out [[buffer(4)]], uint row [[thread_position_in_grid]]) {             \
        ma_invert_rows_check_scatter<TYPE, UTYPE>(p, chunks, seen, errors, out, row);                        \
    }
MA_INVERT_CHECK(ma_invert_rows_check_c, ma_invert_rows_check_scatter_c, char, uchar)
MA_INVERT_CHECK(ma_invert_rows_check_C, ma_invert_rows_check_scatter_C, uchar, uchar)
MA_INVERT_CHECK(ma_invert_rows_check_s, ma_invert_rows_check_scatter_s, short, ushort)
MA_INVERT_CHECK(ma_invert_rows_check_S, ma_invert_rows_check_scatter_S, ushort, ushort)
MA_INVERT_CHECK(ma_invert_rows_check_i, ma_invert_rows_check_scatter_i, int, uint)
MA_INVERT_CHECK(ma_invert_rows_check_I, ma_invert_rows_check_scatter_I, uint, uint)
MA_INVERT_CHECK(ma_invert_rows_check_l, ma_invert_rows_check_scatter_l, long, ulong)
MA_INVERT_CHECK(ma_invert_rows_check_L, ma_invert_rows_check_scatter_L, ulong, ulong)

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

// ---- variable-width binary and list segments -------------------------------

static inline ulong ma_simd_broadcast_first_u64(ulong value) {
    uint2 halves = as_type<uint2>(value);
    halves.x = simd_broadcast_first(halves.x);
    halves.y = simd_broadcast_first(halves.y);
    return as_type<ulong>(halves);
}

static inline long ma_segment_source(constant MASegmentGatherParams& p, device const long* indices, ulong row) {
    return p.identity ? long(p.index_offset + row) : indices[p.index_offset + row];
}

static inline ulong ma_simd_shuffle_u64(ulong value, ushort src_lane) {
    uint2 halves = as_type<uint2>(value);
    halves.x = simd_shuffle(halves.x, src_lane);
    halves.y = simd_shuffle(halves.y, src_lane);
    return as_type<ulong>(halves);
}

template <typename O, typename L>
static inline void ma_segment_lengths(constant MASegmentGatherParams& p, device const long* indices,
                                      device const MAChunk* chunks, device L* lengths, uint row) {
    if (row >= p.rows) return;
    const long index = ma_segment_source(p, indices, row);
    ulong len = 0;
    if (index >= 0 && p.chunks > 0) {
        device const MAChunk& chunk = chunks[p.chunks == 1 ? 0 : ma_find(chunks, p.chunks, ulong(index))];
        const ulong local = ulong(index) - chunk.first;
        if (ma_valid(chunk, local)) {
            device const O* offsets = (device const O*)chunk.values;
            len = ulong(offsets[local + 1]) - ulong(offsets[local]);
        }
    }
    lengths[row] = L(len);
}

kernel void ma_segment_lengths_o4(constant MASegmentGatherParams& p [[buffer(0)]],
                                  device const long* indices [[buffer(1)]],
                                  device const MAChunk* chunks [[buffer(2)]],
                                  device ulong* lengths [[buffer(3)]],
                                  uint row [[thread_position_in_grid]]) {
    ma_segment_lengths<int, ulong>(p, indices, chunks, lengths, row);
}
kernel void ma_segment_lengths_o4_u32(constant MASegmentGatherParams& p [[buffer(0)]],
                                      device const long* indices [[buffer(1)]],
                                      device const MAChunk* chunks [[buffer(2)]],
                                      device uint* lengths [[buffer(3)]],
                                      uint row [[thread_position_in_grid]]) {
    ma_segment_lengths<int, uint>(p, indices, chunks, lengths, row);
}
kernel void ma_segment_lengths_o8(constant MASegmentGatherParams& p [[buffer(0)]],
                                  device const long* indices [[buffer(1)]],
                                  device const MAChunk* chunks [[buffer(2)]],
                                  device ulong* lengths [[buffer(3)]],
                                  uint row [[thread_position_in_grid]]) {
    ma_segment_lengths<long, ulong>(p, indices, chunks, lengths, row);
}

kernel void ma_write_offsets_o4(constant MASegmentGatherParams& p [[buffer(0)]],
                                device const ulong* scanned [[buffer(1)]],
                                device int* out_offsets [[buffer(2)]],
                                uint tile [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    const ulong index = ulong(tile) * MA_GPU_THREADS + tid;
    if (index < p.rows) out_offsets[index] = int(scanned[index]);
}
kernel void ma_write_offsets_o8(constant MASegmentGatherParams& p [[buffer(0)]],
                                device const ulong* scanned [[buffer(1)]],
                                device long* out_offsets [[buffer(2)]],
                                uint tile [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    const ulong index = ulong(tile) * MA_GPU_THREADS + tid;
    if (index < p.rows) out_offsets[index] = long(scanned[index]);
}

template <typename O, typename SO>
static inline void ma_binary_resolve(constant MASegmentGatherParams& p, device const long* indices,
                                     device const MAChunk* chunks, device const SO* scanned, ulong row,
                                     thread ulong& src_addr, thread ulong& byte_len, thread ulong& dst_off) {
    src_addr = 0ul;
    byte_len = 0ul;
    dst_off = 0ul;
    const long index = ma_segment_source(p, indices, row);
    if (index >= 0 && p.chunks > 0) {
        device const MAChunk& chunk = chunks[p.chunks == 1 ? 0 : ma_find(chunks, p.chunks, ulong(index))];
        const ulong local = ulong(index) - chunk.first;
        if (ma_valid(chunk, local)) {
            device const O* offsets = (device const O*)chunk.values;
            const ulong off0 = ulong(offsets[local]);
            const ulong off1 = ulong(offsets[local + 1]);
            byte_len = off1 - off0;
            if (byte_len > 0ul) {
                src_addr = chunk.reserved + off0;
                dst_off = ulong(scanned[row]);
            }
        }
    }
}

// Adaptive binary copy (Q12): aligned uint4/uint bulk copy with 1, 4, or 32
// lanes per row selected by avg_len = total_bytes / out_rows on the host.
static inline void ma_copy_bytes_coop(ulong src_addr, device uchar* out_bytes, ulong dst_off, ulong byte_len,
                                      uint sub_lane, uint width) {
    device const uchar* src = reinterpret_cast<device const uchar*>(src_addr);
    device uchar* dst = out_bytes + dst_off;
    const ulong dst_addr = reinterpret_cast<ulong>(dst);
    ulong pos = 0ul;
    if (width >= 32u && byte_len >= 32ul && (src_addr & 15ul) == (dst_addr & 15ul)) {
        const ulong head = (16ul - (src_addr & 15ul)) & 15ul;
        if (sub_lane < head) dst[sub_lane] = src[sub_lane];
        pos = head;
        const ulong quads = (byte_len - pos) >> 4;
        device const uint4* s4 = (device const uint4*)(src + pos);
        device uint4* d4 = (device uint4*)(dst + pos);
        for (ulong q = sub_lane; q < quads; q += width) d4[q] = s4[q];
        pos += quads << 4;
    } else if (byte_len >= 8ul && (src_addr & 3ul) == (dst_addr & 3ul)) {
        const ulong head = (4ul - (src_addr & 3ul)) & 3ul;
        if (sub_lane < head) dst[sub_lane] = src[sub_lane];
        pos = head;
        const ulong words = (byte_len - pos) >> 2;
        device const uint* s1 = (device const uint*)(src + pos);
        device uint* d1 = (device uint*)(dst + pos);
        for (ulong w = sub_lane; w < words; w += width) d1[w] = s1[w];
        pos += words << 2;
    }
    for (ulong k = pos + sub_lane; k < byte_len; k += width) dst[k] = src[k];
}

template <typename O, typename SO>
static inline void ma_binary_copy_l1(constant MASegmentGatherParams& p, device const long* indices,
                                     device const MAChunk* chunks, device const SO* scanned,
                                     device uchar* out_bytes, uint row) {
    if (row >= p.rows) return;
    ulong src_addr, byte_len, dst_off;
    ma_binary_resolve<O, SO>(p, indices, chunks, scanned, row, src_addr, byte_len, dst_off);
    if (byte_len == 0ul) return;
    device const uchar* src = reinterpret_cast<device const uchar*>(src_addr);
    device uchar* dst = out_bytes + dst_off;
    const ulong dst_addr = reinterpret_cast<ulong>(dst);
    ulong pos = 0ul;
    if (byte_len >= 8ul && (src_addr & 3ul) == (dst_addr & 3ul)) {
        const ulong head = (4ul - (src_addr & 3ul)) & 3ul;
        for (; pos < head; ++pos) dst[pos] = src[pos];
        for (; pos + 4ul <= byte_len; pos += 4ul) *((device uint*)(dst + pos)) = *((device const uint*)(src + pos));
    }
    for (; pos < byte_len; ++pos) dst[pos] = src[pos];
}

template <typename O, typename SO>
static inline void ma_binary_copy_l4(constant MASegmentGatherParams& p, device const long* indices,
                                     device const MAChunk* chunks, device const SO* scanned,
                                     device uchar* out_bytes, uint tile, ushort lane, ushort group) {
    const ushort sub_lane = lane & 3u;
    const ushort leader = lane & ~3u;
    const ulong row = ulong(tile) * (MA_GPU_THREADS / 4u) + ulong(group) * 8ul + ulong(lane >> 2);
    ulong src_addr = 0ul, byte_len = 0ul, dst_off = 0ul;
    if (sub_lane == 0u && row < p.rows)
        ma_binary_resolve<O, SO>(p, indices, chunks, scanned, row, src_addr, byte_len, dst_off);
    byte_len = ma_simd_shuffle_u64(byte_len, leader);
    src_addr = ma_simd_shuffle_u64(src_addr, leader);
    dst_off = ma_simd_shuffle_u64(dst_off, leader);
    if (byte_len > 0ul) ma_copy_bytes_coop(src_addr, out_bytes, dst_off, byte_len, sub_lane, 4u);
}

template <typename O, typename SO>
static inline void ma_binary_copy_l32(constant MASegmentGatherParams& p, device const long* indices,
                                      device const MAChunk* chunks, device const SO* scanned,
                                      device uchar* out_bytes, uint tile, ushort lane, ushort group) {
    const ulong row = ulong(tile) * MA_GPU_SIMD_GROUPS + group;
    if (row >= p.rows) return;
    ulong src_addr = 0ul, byte_len = 0ul, dst_off = 0ul;
    if (lane == 0u) ma_binary_resolve<O, SO>(p, indices, chunks, scanned, row, src_addr, byte_len, dst_off);
    byte_len = ma_simd_broadcast_first_u64(byte_len);
    if (byte_len == 0ul) return;
    src_addr = ma_simd_broadcast_first_u64(src_addr);
    dst_off = ma_simd_broadcast_first_u64(dst_off);
    ma_copy_bytes_coop(src_addr, out_bytes, dst_off, byte_len, lane, MA_GPU_SIMD_WIDTH);
}

#define MA_BINARY_COPY_SUITE(SFX, O, SO)                                                                     \
    kernel void ma_binary_copy_l1_##SFX(constant MASegmentGatherParams& p [[buffer(0)]],                     \
                                        device const long* indices [[buffer(1)]],                            \
                                        device const MAChunk* chunks [[buffer(2)]],                          \
                                        device const SO* scanned [[buffer(3)]],                              \
                                        device uchar* out_bytes [[buffer(4)]],                               \
                                        uint row [[thread_position_in_grid]]) {                              \
        ma_binary_copy_l1<O, SO>(p, indices, chunks, scanned, out_bytes, row);                               \
    }                                                                                                        \
    kernel void ma_binary_copy_l4_##SFX(constant MASegmentGatherParams& p [[buffer(0)]],                     \
                                        device const long* indices [[buffer(1)]],                            \
                                        device const MAChunk* chunks [[buffer(2)]],                          \
                                        device const SO* scanned [[buffer(3)]],                              \
                                        device uchar* out_bytes [[buffer(4)]],                               \
                                        uint tile [[threadgroup_position_in_grid]],                          \
                                        ushort lane [[thread_index_in_simdgroup]],                           \
                                        ushort group [[simdgroup_index_in_threadgroup]]) {                   \
        ma_binary_copy_l4<O, SO>(p, indices, chunks, scanned, out_bytes, tile, lane, group);                 \
    }                                                                                                        \
    kernel void ma_binary_copy_##SFX(constant MASegmentGatherParams& p [[buffer(0)]],                        \
                                     device const long* indices [[buffer(1)]],                               \
                                     device const MAChunk* chunks [[buffer(2)]],                             \
                                     device const SO* scanned [[buffer(3)]],                                 \
                                     device uchar* out_bytes [[buffer(4)]],                                  \
                                     uint tile [[threadgroup_position_in_grid]],                             \
                                     ushort lane [[thread_index_in_simdgroup]],                              \
                                     ushort group [[simdgroup_index_in_threadgroup]]) {                      \
        ma_binary_copy_l32<O, SO>(p, indices, chunks, scanned, out_bytes, tile, lane, group);                \
    }
MA_BINARY_COPY_SUITE(o4, int, uint)
MA_BINARY_COPY_SUITE(o8, long, ulong)

template <typename O, typename SO>
static inline void ma_list_expand_indices(constant MASegmentGatherParams& p, device const long* indices,
                                          device const MAChunk* chunks, device const SO* scanned,
                                          device long* child_indices, uint tile, ushort lane, ushort group) {
    const ulong row = ulong(tile) * MA_GPU_SIMD_GROUPS + group;
    if (row >= p.rows) return;
    ulong child_start = 0;
    ulong elem_len = 0;
    ulong dst_off = 0;
    if (lane == 0) {
        const long index = ma_segment_source(p, indices, row);
        if (index >= 0 && p.chunks > 0) {
            device const MAChunk& chunk = chunks[p.chunks == 1 ? 0 : ma_find(chunks, p.chunks, ulong(index))];
            const ulong local = ulong(index) - chunk.first;
            if (ma_valid(chunk, local)) {
                device const O* offsets = (device const O*)chunk.values;
                const ulong off0 = ulong(offsets[local]);
                const ulong off1 = ulong(offsets[local + 1]);
                elem_len = off1 - off0;
                if (elem_len > 0) child_start = chunk.reserved + off0;
            }
        }
        if (elem_len > 0) dst_off = ulong(scanned[row]);
    }
    elem_len = ma_simd_broadcast_first_u64(elem_len);
    if (elem_len == 0) return;
    child_start = ma_simd_broadcast_first_u64(child_start);
    dst_off = ma_simd_broadcast_first_u64(dst_off);
    for (ulong k = lane; k < elem_len; k += MA_GPU_SIMD_WIDTH) {
        child_indices[dst_off + k] = long(child_start + k);
    }
}

kernel void ma_list_expand_indices_o4(constant MASegmentGatherParams& p [[buffer(0)]],
                                      device const long* indices [[buffer(1)]],
                                      device const MAChunk* chunks [[buffer(2)]],
                                      device const uint* scanned [[buffer(3)]],
                                      device long* child_indices [[buffer(4)]],
                                      uint tile [[threadgroup_position_in_grid]],
                                      ushort lane [[thread_index_in_simdgroup]],
                                      ushort group [[simdgroup_index_in_threadgroup]]) {
    ma_list_expand_indices<int, uint>(p, indices, chunks, scanned, child_indices, tile, lane, group);
}
kernel void ma_list_expand_indices_o8(constant MASegmentGatherParams& p [[buffer(0)]],
                                      device const long* indices [[buffer(1)]],
                                      device const MAChunk* chunks [[buffer(2)]],
                                      device const ulong* scanned [[buffer(3)]],
                                      device long* child_indices [[buffer(4)]],
                                      uint tile [[threadgroup_position_in_grid]],
                                      ushort lane [[thread_index_in_simdgroup]],
                                      ushort group [[simdgroup_index_in_threadgroup]]) {
    ma_list_expand_indices<long, ulong>(p, indices, chunks, scanned, child_indices, tile, lane, group);
}

// ---- packed narrow multi-key sort encoding ---------------------------------

kernel void ma_sort_encode_packed_u64(constant MASortPackParams& p [[buffer(0)]],
                                      device ulong* out_keys [[buffer(1)]],
                                      uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    ulong packed = 0;
    for (uint f = 0; f < p.field_count; ++f) {
        const MASortPackField field = p.fields[f];
        const uint class_bits = field.flags & 0x3u;
        const uint width = (field.flags >> 2) & 0xfu;
        const uint transform = (field.flags >> 6) & 0x3u;
        const bool descending = ((field.flags >> 8) & 0x1u) != 0;
        const bool is_dict = ((field.flags >> 9) & 0x1u) != 0;
        const bool signed_code = ((field.flags >> 10) & 0x1u) != 0;
        const uint value_class = (field.flags >> 12) & 0x3u;
        const uint nan_class = (field.flags >> 14) & 0x3u;
        const uint null_class = (field.flags >> 16) & 0x3u;
        const ulong val_mask = field.value_bits >= 64u ? ~0ul : ((1ul << field.value_bits) - 1ul);
        const ulong cls_mask = class_bits == 0u ? 0ul : ((1ul << class_bits) - 1ul);

        device const MAChunk* chunks = (device const MAChunk*)field.chunks;
        ulong val = 0;
        uint cls = null_class;
        if (field.count > 0) {
            device const MAChunk& chunk = chunks[field.count == 1 ? 0 : ma_find(chunks, field.count, row)];
            const ulong local = row - chunk.first;
            if (ma_valid(chunk, local)) {
                if (is_dict) {
                    ulong code = 0;
                    if (width == 1)
                        code = signed_code ? ulong(long(((device const char*)chunk.values)[local]))
                                           : ulong(((device const uchar*)chunk.values)[local]);
                    else if (width == 2)
                        code = signed_code ? ulong(long(((device const short*)chunk.values)[local]))
                                           : ulong(((device const ushort*)chunk.values)[local]);
                    else if (width == 4)
                        code = signed_code ? ulong(long(((device const int*)chunk.values)[local]))
                                           : ulong(((device const uint*)chunk.values)[local]);
                    else
                        code = signed_code ? ulong(((device const long*)chunk.values)[local])
                                           : ((device const ulong*)chunk.values)[local];
                    device const ulong* ranks = (device const ulong*)field.ranks;
                    const ulong rank = ranks[chunk.base + code];
                    if (rank == ~0ul) {
                        val = 0;
                        cls = null_class;
                    } else if (rank == ~1ul) {
                        val = 0;
                        cls = nan_class;
                    } else {
                        val = (descending ? ~rank : rank) & val_mask;
                        cls = value_class;
                    }
                } else if (transform == MA_TRANSFORM_BOOLEAN) {
                    val = ma_bit(chunk.values, local) ? 1ul : 0ul;
                    if (descending) val ^= 1ul;
                    cls = value_class;
                } else {
                    ulong raw = 0;
                    if (width == 1) raw = ulong(((device const uchar*)chunk.values)[local]);
                    else if (width == 2) raw = ulong(((device const ushort*)chunk.values)[local]);
                    else raw = ulong(((device const uint*)chunk.values)[local]);
                    if (transform == MA_TRANSFORM_SIGNED) {
                        raw ^= (1ul << (width * 8u - 1u));
                        val = (descending ? ~raw : raw) & val_mask;
                        cls = value_class;
                    } else if (transform == MA_TRANSFORM_FLOAT) {
                        if (width == 4u && class_bits == 0u) {
                            val = ulong(ma_pack_f32_key(uint(raw), true, descending, value_class, nan_class,
                                                        null_class));
                            cls = 0u;
                        } else {
                            const ulong sign = 1ul << (width * 8u - 1u);
                            const ulong mag = sign - 1ul;
                            const ulong inf = width == 2 ? 0x7c00ul : 0x7f800000ul;
                            if ((raw & mag) > inf) {
                                val = 0;
                                cls = nan_class;
                            } else {
                                if (raw == sign) raw = 0;
                                raw = (raw & sign) ? ~raw : (raw | sign);
                                val = (descending ? ~raw : raw) & val_mask;
                                cls = value_class;
                            }
                        }
                    } else {
                        val = (descending ? ~raw : raw) & val_mask;
                        cls = value_class;
                    }
                }
            } else if (!is_dict && transform == MA_TRANSFORM_FLOAT && width == 4u && class_bits == 0u) {
                val = ulong(ma_pack_f32_key(0u, false, descending, value_class, nan_class, null_class));
                cls = 0u;
            }
        } else if (!is_dict && transform == MA_TRANSFORM_FLOAT && width == 4u && class_bits == 0u) {
            val = ulong(ma_pack_f32_key(0u, false, descending, value_class, nan_class, null_class));
            cls = 0u;
        }
        const ulong encoded = val | ((ulong(cls) & cls_mask) << field.value_bits);
        packed |= (encoded << field.shift);
    }
    out_keys[row] = packed;
}
