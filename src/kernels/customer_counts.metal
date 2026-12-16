#include <metal_stdlib>
#include "customer_counts.h"
using namespace metal;

// A single invocation owns one order. The host caps the number of orders
// at UINT32_MAX, so even a single customer can be counted exactly.
kernel void ma_customer_counts(constant MACustomerCountParams& p [[buffer(0)]],
                               device const ulong* keys [[buffer(1)]],
                               device const uchar* excluded [[buffer(2)]],
                               device atomic_uint* counts [[buffer(3)]],
                               device atomic_uint* error [[buffer(4)]],
                               uint row [[thread_position_in_grid]]) {
    if (row >= p.orders || (excluded[row >> 3] & (1u << (row & 7u)))) return;
    const ulong key = keys[row];
    if (!key || key > p.customers) {
        atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    atomic_fetch_add_explicit(&counts[uint(key) - 1u], 1u, memory_order_relaxed);
}

// Enumerate the entire left side, including customers without orders. A
// missing, reordered or duplicate key invalidates the implicit dense join.
kernel void ma_customer_distribution(constant MACustomerCountParams& p [[buffer(0)]],
                                     device const ulong* keys [[buffer(1)]],
                                     device const uint* counts [[buffer(2)]],
                                     device atomic_uint* distribution [[buffer(3)]],
                                     device atomic_uint* error [[buffer(4)]],
                                     uint group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint bins[MA_CUSTOMER_BUCKETS];
    atomic_store_explicit(&bins[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint offset = tid; offset < MA_CUSTOMER_TILE; offset += MA_GPU_THREADS) {
        const uint row = group * MA_CUSTOMER_TILE + offset;
        if (row >= p.customers) break;
        const uint n = counts[row];
        if (keys[row] != row + 1u || n >= MA_CUSTOMER_BUCKETS) {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
            break;
        }
        atomic_fetch_add_explicit(&bins[n], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint frequency = atomic_load_explicit(&bins[tid], memory_order_relaxed);
    if (frequency)
        atomic_fetch_add_explicit(&distribution[tid], frequency, memory_order_relaxed);
}
