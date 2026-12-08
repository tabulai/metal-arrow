// permute.metal - inversion of a complete permutation of [0, count).
//
// The check pass marks every target in a bitmap with atomic OR; a bit that
// was already set is a repeat. It also records the first out-of-range row, so
// the host can report whichever error a sequential scan meets first. The host
// reads the flags and allocates the output only for a valid permutation.
// Binding tables: ma_kernels.h.
#include "ma_msl.h"
#include "ma_kernels.h"

template <typename T>
inline void ma_invert_check(constant MAPermuteParams& p, device const T* permutation, device atomic_uint* seen,
                            device atomic_uint* flags, uint index) {
    if (index >= p.rows) return;
    const ulong target = ulong(permutation[p.offset + index]);
    if (target >= p.count) {
        atomic_fetch_or_explicit(flags, MA_GPU_ERROR_RANGE, memory_order_relaxed);
        atomic_fetch_min_explicit(flags + 1, index, memory_order_relaxed);
        return;
    }
    const uint bit = 1u << uint(target & 31);
    if (atomic_fetch_or_explicit(&seen[target >> 5], bit, memory_order_relaxed) & bit)
        atomic_fetch_or_explicit(flags, MA_GPU_ERROR_REPEAT, memory_order_relaxed);
}
template <typename T>
inline void ma_invert_scatter(constant MAPermuteParams& p, device const T* permutation, device T* output, uint index) {
    if (index < p.count) output[ulong(permutation[p.offset + index])] = T(index);
}
// Fused check + scatter (S4b): write output[target] only on the unique first claim
// of seen[target] so duplicate indices never race.
template <typename T>
inline void ma_invert_check_scatter(constant MAPermuteParams& p, device const T* permutation,
                                    device atomic_uint* seen, device atomic_uint* flags,
                                    device T* output, uint index) {
    if (index >= p.rows) return;
    const ulong target = ulong(permutation[p.offset + index]);
    if (target >= p.count) {
        atomic_fetch_or_explicit(flags, MA_GPU_ERROR_RANGE, memory_order_relaxed);
        atomic_fetch_min_explicit(flags + 1, index, memory_order_relaxed);
        return;
    }
    const uint bit = 1u << uint(target & 31);
    if (atomic_fetch_or_explicit(&seen[target >> 5], bit, memory_order_relaxed) & bit) {
        atomic_fetch_or_explicit(flags, MA_GPU_ERROR_REPEAT, memory_order_relaxed);
    } else {
        output[target] = T(index);
    }
}
#define MA_INVERT(CHECK, SCATTER, CHECK_SCATTER, TYPE)                                                    \
    kernel void CHECK(constant MAPermuteParams& p [[buffer(0)]], device const TYPE* permutation [[buffer(1)]], \
                      device atomic_uint* seen [[buffer(2)]], device atomic_uint* flags [[buffer(3)]],   \
                      uint index [[thread_position_in_grid]]) {                                          \
        ma_invert_check<TYPE>(p, permutation, seen, flags, index);                                        \
    }                                                                                                     \
    kernel void SCATTER(constant MAPermuteParams& p [[buffer(0)]], device const TYPE* permutation [[buffer(1)]], \
                        device TYPE* output [[buffer(2)]], uint index [[thread_position_in_grid]]) {     \
        ma_invert_scatter<TYPE>(p, permutation, output, index);                                           \
    }                                                                                                     \
    kernel void CHECK_SCATTER(constant MAPermuteParams& p [[buffer(0)]],                                  \
                              device const TYPE* permutation [[buffer(1)]],                               \
                              device atomic_uint* seen [[buffer(2)]], device atomic_uint* flags [[buffer(3)]], \
                              device TYPE* output [[buffer(4)]], uint index [[thread_position_in_grid]]) {\
        ma_invert_check_scatter<TYPE>(p, permutation, seen, flags, output, index);                        \
    }
MA_INVERT(ma_invert_check_w4, ma_invert_scatter_w4, ma_invert_check_scatter_w4, uint)
MA_INVERT(ma_invert_check_w8, ma_invert_scatter_w8, ma_invert_check_scatter_w8, ulong)
