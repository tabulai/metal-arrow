#include "ma_msl.h"
#include "group_layout.h"

struct MALayoutSlot {
    atomic_uint first_inverse;
    atomic_uint count;
};

inline void ma_layout_record_first(device atomic_uint* cell, uint inv) {
    if (inv > atomic_load_explicit(cell, memory_order_relaxed))
        atomic_fetch_max_explicit(cell, inv, memory_order_relaxed);
}

inline void ma_layout_record_first_tg(threadgroup atomic_uint* cell, uint inv) {
    if (inv > atomic_load_explicit(cell, memory_order_relaxed))
        atomic_fetch_max_explicit(cell, inv, memory_order_relaxed);
}

// Validates codes, writes packed uint32 keys for stable radix sort, and records
// per-key first_inverse and exact row count (eliminating ma_group_layout_starts).
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_layout_pack(constant MAGroupLayoutParams& p [[buffer(0)]],
                                 device const uint* key0 [[buffer(1)]],
                                 device const uint* key1 [[buffer(2)]],
                                 device uint* packed [[buffer(3)]],
                                 device MALayoutSlot* slots [[buffer(4)]],
                                 device atomic_uint* invalid [[buffer(5)]],
                                 uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    const uint a = key0[p.key0_offset + row], b = key1[p.key1_offset + row];
    if (a >= p.cardinality0 || b >= p.cardinality1) {
        packed[row] = 0u; // avoid uninitialized read if histogram runs in same CB
        atomic_store_explicit(invalid, 1u, memory_order_relaxed);
        return;
    }
    const uint key = a * p.cardinality1 + b;
    packed[row] = key;
    ma_layout_record_first(&slots[key].first_inverse, ~row);
    atomic_fetch_add_explicit(&slots[key].count, 1u, memory_order_relaxed);
}

// TG-privatized pack+count for small domains (domain <= 1024; 8,192 B static TG).
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_layout_pack_tg(constant MAGroupLayoutParams& p [[buffer(0)]],
                                    device const uint* key0 [[buffer(1)]],
                                    device const uint* key1 [[buffer(2)]],
                                    device uint* packed [[buffer(3)]],
                                    device MALayoutSlot* slots [[buffer(4)]],
                                    device atomic_uint* invalid [[buffer(5)]],
                                    uint row [[thread_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint local_first[MA_GROUP_LAYOUT_TG_COUNT_MAX];
    threadgroup atomic_uint local_count[MA_GROUP_LAYOUT_TG_COUNT_MAX];
    for (uint i = tid; i < p.domain; i += MA_GPU_THREADS) {
        atomic_store_explicit(&local_first[i], 0u, memory_order_relaxed);
        atomic_store_explicit(&local_count[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row < p.rows) {
        const uint a = key0[p.key0_offset + row], b = key1[p.key1_offset + row];
        if (a >= p.cardinality0 || b >= p.cardinality1) {
            packed[row] = 0u;
            atomic_store_explicit(invalid, 1u, memory_order_relaxed);
        } else {
            const uint key = a * p.cardinality1 + b;
            packed[row] = key;
            ma_layout_record_first_tg(&local_first[key], ~row);
            atomic_fetch_add_explicit(&local_count[key], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.domain; i += MA_GPU_THREADS) {
        const uint c = atomic_load_explicit(&local_count[i], memory_order_relaxed);
        if (c) {
            ma_layout_record_first(&slots[i].first_inverse,
                                   atomic_load_explicit(&local_first[i], memory_order_relaxed));
            atomic_fetch_add_explicit(&slots[i].count, c, memory_order_relaxed);
        }
    }
}

// Count-only variants for 1-pass unordered atomic scatter (median-only; skips packed[N]).
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_layout_count(constant MAGroupLayoutParams& p [[buffer(0)]],
                                  device const uint* key0 [[buffer(1)]],
                                  device const uint* key1 [[buffer(2)]],
                                  device MALayoutSlot* slots [[buffer(3)]],
                                  device atomic_uint* invalid [[buffer(4)]],
                                  uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    const uint a = key0[p.key0_offset + row], b = key1[p.key1_offset + row];
    if (a >= p.cardinality0 || b >= p.cardinality1) {
        atomic_store_explicit(invalid, 1u, memory_order_relaxed);
        return;
    }
    const uint key = a * p.cardinality1 + b;
    ma_layout_record_first(&slots[key].first_inverse, ~row);
    atomic_fetch_add_explicit(&slots[key].count, 1u, memory_order_relaxed);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_group_layout_count_tg(constant MAGroupLayoutParams& p [[buffer(0)]],
                                     device const uint* key0 [[buffer(1)]],
                                     device const uint* key1 [[buffer(2)]],
                                     device MALayoutSlot* slots [[buffer(3)]],
                                     device atomic_uint* invalid [[buffer(4)]],
                                     uint row [[thread_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint local_first[MA_GROUP_LAYOUT_TG_COUNT_MAX];
    threadgroup atomic_uint local_count[MA_GROUP_LAYOUT_TG_COUNT_MAX];
    for (uint i = tid; i < p.domain; i += MA_GPU_THREADS) {
        atomic_store_explicit(&local_first[i], 0u, memory_order_relaxed);
        atomic_store_explicit(&local_count[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row < p.rows) {
        const uint a = key0[p.key0_offset + row], b = key1[p.key1_offset + row];
        if (a >= p.cardinality0 || b >= p.cardinality1) {
            atomic_store_explicit(invalid, 1u, memory_order_relaxed);
        } else {
            const uint key = a * p.cardinality1 + b;
            ma_layout_record_first_tg(&local_first[key], ~row);
            atomic_fetch_add_explicit(&local_count[key], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.domain; i += MA_GPU_THREADS) {
        const uint c = atomic_load_explicit(&local_count[i], memory_order_relaxed);
        if (c) {
            ma_layout_record_first(&slots[i].first_inverse,
                                   atomic_load_explicit(&local_first[i], memory_order_relaxed));
            atomic_fetch_add_explicit(&slots[i].count, c, memory_order_relaxed);
        }
    }
}

template<typename T>
inline void ma_layout_scatter_impl(constant MAGroupLayoutParams& p,
                                   device const uint* key0,
                                   device const uint* key1,
                                   device const T* in_v,
                                   device atomic_uint* cursors,
                                   device T* out_v,
                                   uint row) {
    if (row >= p.rows) return;
    const uint key = key0[p.key0_offset + row] * p.cardinality1 + key1[p.key1_offset + row];
    const uint dst = atomic_fetch_add_explicit(&cursors[key], 1u, memory_order_relaxed);
    out_v[dst] = in_v[p.value_offset + row];
}

template<typename T>
inline void ma_layout_scatter_tg_impl(constant MAGroupLayoutParams& p,
                                      device const uint* key0,
                                      device const uint* key1,
                                      device const T* in_v,
                                      device atomic_uint* cursors,
                                      device T* out_v,
                                      threadgroup atomic_uint* local_count,
                                      threadgroup uint* local_base,
                                      uint row,
                                      uint tid) {
    for (uint i = tid; i < p.domain; i += MA_GPU_THREADS) {
        atomic_store_explicit(&local_count[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint key = 0u, rank = 0u;
    const bool active = row < p.rows;
    if (active) {
        key = key0[p.key0_offset + row] * p.cardinality1 + key1[p.key1_offset + row];
        rank = atomic_fetch_add_explicit(&local_count[key], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.domain; i += MA_GPU_THREADS) {
        const uint c = atomic_load_explicit(&local_count[i], memory_order_relaxed);
        if (c) local_base[i] = atomic_fetch_add_explicit(&cursors[i], c, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
        out_v[local_base[key] + rank] = in_v[p.value_offset + row];
    }
}

#define MA_LAYOUT_SCATTER(SUFFIX, TYPE)                                                                  \
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                                    \
kernel void ma_group_layout_scatter_##SUFFIX(constant MAGroupLayoutParams& p [[buffer(0)]],              \
                                             device const uint* key0 [[buffer(1)]],                      \
                                             device const uint* key1 [[buffer(2)]],                      \
                                             device const TYPE* in_v [[buffer(3)]],                      \
                                             device atomic_uint* cursors [[buffer(4)]],                  \
                                             device TYPE* out_v [[buffer(5)]],                           \
                                             uint row [[thread_position_in_grid]]) {                     \
    ma_layout_scatter_impl(p, key0, key1, in_v, cursors, out_v, row);                                    \
}                                                                                                        \
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                                    \
kernel void ma_group_layout_scatter_tg_##SUFFIX(constant MAGroupLayoutParams& p [[buffer(0)]],           \
                                                device const uint* key0 [[buffer(1)]],                   \
                                                device const uint* key1 [[buffer(2)]],                   \
                                                device const TYPE* in_v [[buffer(3)]],                   \
                                                device atomic_uint* cursors [[buffer(4)]],               \
                                                device TYPE* out_v [[buffer(5)]],                        \
                                                uint row [[thread_position_in_grid]],                    \
                                                uint tid [[thread_index_in_threadgroup]]) {              \
    threadgroup atomic_uint local_count[MA_GROUP_LAYOUT_TG_SCATTER_MAX];                                 \
    threadgroup uint local_base[MA_GROUP_LAYOUT_TG_SCATTER_MAX];                                         \
    ma_layout_scatter_tg_impl(p, key0, key1, in_v, cursors, out_v, local_count, local_base, row, tid);   \
}                                                                                                        \
[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                                    \
kernel void ma_group_layout_copy_##SUFFIX(constant MAGroupLayoutParams& p [[buffer(0)]],                 \
                                          device const TYPE* in_v [[buffer(1)]],                         \
                                          device TYPE* out_v [[buffer(2)]],                              \
                                          uint row [[thread_position_in_grid]]) {                        \
    if (row < p.rows) out_v[row] = in_v[p.value_offset + row];                                           \
}

MA_LAYOUT_SCATTER(w4, uint)
MA_LAYOUT_SCATTER(w8, ulong)
