// take.metal - fixed-width gather by int64 indices with Arrow validity.
//
// The check pass rejects out-of-range indices and counts output nulls before
// the host allocates anything. Gather copies exact payload bits and zeroes
// null slots. Validity uses destination-word ownership: each thread builds
// one 32-bit output word, so no two threads write the same word.
// Binding tables: ma_kernels.h.
#include "ma_msl.h"
#include "ma_kernels.h"

inline bool ma_index_valid(constant MATakeParams& p, device const uchar* index_validity, ulong row) {
    return !p.has_index_validity || ma_bit(index_validity, p.index_validity_bit + row);
}
inline bool ma_value_valid(constant MATakeParams& p, device const uchar* value_validity, ulong index) {
    return !p.has_value_validity || ma_bit(value_validity, p.value_validity_bit + index);
}

kernel void ma_take_check(constant MATakeParams& p [[buffer(0)]],
                          device const long* indices [[buffer(1)]],
                          device const uchar* index_validity [[buffer(2)]],
                          device const uchar* value_validity [[buffer(3)]],
                          device uint* null_counts [[buffer(4)]],
                          device atomic_uint* flags [[buffer(5)]],
                          uint row [[thread_position_in_grid]],
                          uint tile [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]],
                          ushort group [[simdgroup_index_in_threadgroup]]) {
    uint null_row = 0;
    if (row < p.rows) {
        if (!ma_index_valid(p, index_validity, row)) {
            null_row = 1; // a null index's payload is never interpreted
        } else {
            const long index = indices[p.index_offset + row];
            if (index < 0 || ulong(index) >= p.source_rows)
                atomic_fetch_or_explicit(flags, MA_GPU_ERROR_RANGE, memory_order_relaxed);
            else if (!ma_value_valid(p, value_validity, ulong(index)))
                null_row = 1;
        }
    }
    const uint group_nulls = simd_sum(null_row);
    threadgroup uint group_counts[MA_GPU_SIMD_GROUPS];
    if (lane == 0) group_counts[group] = group_nulls;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint total = 0;
        for (uint index = 0; index < MA_GPU_SIMD_GROUPS; ++index) total += group_counts[index];
        null_counts[tile] = total;
    }
}

template <typename T>
inline void ma_take_gather(constant MATakeParams& p, device const long* indices, device const uchar* index_validity,
                           device const uchar* value_validity, device const T* values, device T* output, uint row) {
    if (row >= p.rows) return;
    T result = T(0);
    if (ma_index_valid(p, index_validity, row)) {
        const ulong index = ulong(indices[p.index_offset + row]);
        if (ma_value_valid(p, value_validity, index)) result = values[p.value_offset + index];
    }
    output[row] = result;
}
#define MA_TAKE_GATHER(NAME, TYPE)                                                                      \
    kernel void NAME(constant MATakeParams& p [[buffer(0)]], device const long* indices [[buffer(1)]], \
                     device const uchar* index_validity [[buffer(2)]],                                 \
                     device const uchar* value_validity [[buffer(3)]],                                 \
                     device const TYPE* values [[buffer(4)]], device TYPE* output [[buffer(5)]],       \
                     uint row [[thread_position_in_grid]]) {                                           \
        ma_take_gather<TYPE>(p, indices, index_validity, value_validity, values, output, row);         \
    }
MA_TAKE_GATHER(ma_take_gather_w1, uchar)
MA_TAKE_GATHER(ma_take_gather_w2, ushort)
MA_TAKE_GATHER(ma_take_gather_w4, uint)
MA_TAKE_GATHER(ma_take_gather_w8, ulong)
MA_TAKE_GATHER(ma_take_gather_w16, ulong2)

// Output words cover whole 32-row groups; bits past the last row stay zero,
// inside the owned allocation's padding.
kernel void ma_take_validity(constant MATakeParams& p [[buffer(0)]],
                             device const long* indices [[buffer(1)]],
                             device const uchar* index_validity [[buffer(2)]],
                             device const uchar* value_validity [[buffer(3)]],
                             device uint* output [[buffer(4)]],
                             uint word [[thread_position_in_grid]]) {
    const ulong first = ulong(word) * 32;
    if (first >= p.rows) return;
    uint bits = 0;
    for (uint bit = 0; bit < 32 && first + bit < p.rows; ++bit) {
        const ulong row = first + bit;
        if (ma_index_valid(p, index_validity, row) &&
            ma_value_valid(p, value_validity, ulong(indices[p.index_offset + row])))
            bits |= 1u << bit;
    }
    output[word] = bits;
}
