// scan.metal - checked exclusive scan of ulong values.
//
// Hierarchical and free of cross-threadgroup waiting: reduce tiles, scan the
// tile sums in one threadgroup, then rescan each tile with its offset. Carry
// counts make overflow exact: if the total fits, every prefix fits. Binding
// tables: ma_kernels.h.
#include "ma_msl.h"
#include "ma_kernels.h"

kernel void ma_scan_u64_reduce(constant MAScanParams& p [[buffer(0)]],
                               device const ulong* input [[buffer(1)]],
                               device ulong* sums [[buffer(2)]],
                               device atomic_uint* flags [[buffer(3)]],
                               uint tile [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]],
                               ushort group [[simdgroup_index_in_threadgroup]]) {
    const ulong first = ulong(tile) * MA_SCAN_TILE + ulong(tid) * MA_SCAN_ITEMS;
    MAWide sum = MAWide{0, 0};
    for (uint item = 0; item < MA_SCAN_ITEMS; ++item)
        if (first + item < p.count) sum = ma_add(sum, MAWide{input[p.input_offset + first + item], 0});
    const MAWide inclusive = ma_simd_inclusive(sum, lane);
    threadgroup ulong group_lo[MA_GPU_SIMD_GROUPS];
    threadgroup uint group_hi[MA_GPU_SIMD_GROUPS];
    if (lane == MA_GPU_SIMD_WIDTH - 1) {
        group_lo[group] = inclusive.lo;
        group_hi[group] = inclusive.hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        MAWide total = MAWide{0, 0};
        for (uint index = 0; index < MA_GPU_SIMD_GROUPS; ++index) total = ma_add(total, MAWide{group_lo[index], group_hi[index]});
        sums[tile] = total.lo;
        if (total.hi) atomic_fetch_or_explicit(flags, MA_GPU_ERROR_OVERFLOW, memory_order_relaxed);
    }
}

// One threadgroup scans every tile sum in order, 256 per round, carrying the
// running total; sums[tiles] receives the grand total.
kernel void ma_scan_u64_partials(constant MAScanParams& p [[buffer(0)]],
                                 device ulong* sums [[buffer(1)]],
                                 device atomic_uint* flags [[buffer(2)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup ulong group_lo[MA_GPU_SIMD_GROUPS];
    threadgroup uint group_hi[MA_GPU_SIMD_GROUPS];
    MAWide carry = MAWide{0, 0}; // identical in every thread
    for (ulong start = 0; start < p.tiles; start += MA_GPU_THREADS) {
        const ulong index = start + tid;
        const ulong value = index < p.tiles ? sums[index] : 0;
        const MAWide inclusive = ma_simd_inclusive(MAWide{value, 0}, lane);
        const MAWide exclusive = ma_simd_exclusive(inclusive, lane);
        if (lane == MA_GPU_SIMD_WIDTH - 1) {
            group_lo[group] = inclusive.lo;
            group_hi[group] = inclusive.hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        MAWide before = carry, round = MAWide{0, 0};
        for (uint other = 0; other < MA_GPU_SIMD_GROUPS; ++other) {
            const MAWide part = MAWide{group_lo[other], group_hi[other]};
            if (other < group) before = ma_add(before, part);
            round = ma_add(round, part);
        }
        if (index < p.tiles) sums[index] = ma_add(before, exclusive).lo;
        carry = ma_add(carry, round);
        threadgroup_barrier(mem_flags::mem_threadgroup); // before the next round reuses group sums
    }
    if (tid == 0) {
        sums[p.tiles] = carry.lo;
        if (carry.hi) atomic_fetch_or_explicit(flags, MA_GPU_ERROR_OVERFLOW, memory_order_relaxed);
    }
}

// Rescans each tile from its scanned offset. The host runs this only after
// the total was checked, so wrapping arithmetic here cannot overflow.
kernel void ma_scan_u64_apply(constant MAScanParams& p [[buffer(0)]],
                              device const ulong* input [[buffer(1)]],
                              device const ulong* sums [[buffer(2)]],
                              device ulong* output [[buffer(3)]],
                              uint tile [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]],
                              ushort group [[simdgroup_index_in_threadgroup]]) {
    const ulong first = ulong(tile) * MA_SCAN_TILE + ulong(tid) * MA_SCAN_ITEMS;
    ulong values[MA_SCAN_ITEMS];
    ulong thread_sum = 0;
    for (uint item = 0; item < MA_SCAN_ITEMS; ++item) {
        values[item] = first + item < p.count ? input[p.input_offset + first + item] : 0;
        thread_sum += values[item];
    }
    const MAWide inclusive = ma_simd_inclusive(MAWide{thread_sum, 0}, lane);
    const MAWide exclusive = ma_simd_exclusive(inclusive, lane);
    threadgroup ulong group_lo[MA_GPU_SIMD_GROUPS];
    if (lane == MA_GPU_SIMD_WIDTH - 1) group_lo[group] = inclusive.lo;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong offset = sums[tile] + exclusive.lo;
    for (uint other = 0; other < group; ++other) offset += group_lo[other];
    for (uint item = 0; item < MA_SCAN_ITEMS; ++item) {
        if (first + item < p.count) output[first + item] = offset;
        offset += values[item];
    }
    if (p.include_total && tile == 0 && tid == 0) output[p.count] = sums[p.tiles];
}

// Narrows scanned counts known to fit 32 bits: count elements from input_offset.
kernel void ma_narrow_u64_u32(constant MAScanParams& p [[buffer(0)]], device const ulong* input [[buffer(1)]],
                              device uint* output [[buffer(2)]], uint index [[thread_position_in_grid]]) {
    if (index < p.count) output[index] = uint(input[p.input_offset + index]);
}

// ---- native uint32 checked exclusive scan (C1) -----------------------------
// Uses hardware simd_prefix_exclusive_sum(uint) (1 shuffle vs 18 emulated
// 64-bit shuffles) and halves DRAM bandwidth (12 vs 24 B/elem). Exact 32-bit
// overflow detection: if the true unsigned sum crosses 2^32, the first lane
// crossing 2^32 satisfies (excl + sum) < excl.

kernel void ma_scan_u32_reduce(constant MAScanParams& p [[buffer(0)]],
                               device const uint* input [[buffer(1)]],
                               device uint* sums [[buffer(2)]],
                               device atomic_uint* flags [[buffer(3)]],
                               uint tile [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]],
                               ushort group [[simdgroup_index_in_threadgroup]]) {
    const ulong first = ulong(tile) * MA_SCAN_TILE + ulong(tid) * MA_SCAN_ITEMS;
    uint sum = 0u;
    uint ovf = 0u;
    for (uint item = 0; item < MA_SCAN_ITEMS; ++item) {
        if (first + item < p.count) {
            const uint v = input[p.input_offset + first + item];
            const uint next = sum + v;
            ovf |= uint(next < sum);
            sum = next;
        }
    }
    const uint excl = simd_prefix_exclusive_sum(sum);
    const uint incl = excl + sum;
    ovf |= uint(incl < excl);
    const uint group_ovf = simd_any(ovf != 0u) ? 1u : 0u;
    threadgroup uint group_sums[MA_GPU_SIMD_GROUPS];
    threadgroup uint group_ovfs[MA_GPU_SIMD_GROUPS];
    if (lane == MA_GPU_SIMD_WIDTH - 1) {
        group_sums[group] = incl;
        group_ovfs[group] = group_ovf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint total = 0u;
        uint any_ovf = 0u;
        for (uint index = 0; index < MA_GPU_SIMD_GROUPS; ++index) {
            const uint part = group_sums[index];
            const uint next = total + part;
            any_ovf |= group_ovfs[index] | uint(next < total);
            total = next;
        }
        sums[tile] = total;
        if (any_ovf) atomic_fetch_or_explicit(flags, MA_GPU_ERROR_OVERFLOW, memory_order_relaxed);
    }
}

kernel void ma_scan_u32_partials(constant MAScanParams& p [[buffer(0)]],
                                 device uint* sums [[buffer(1)]],
                                 device atomic_uint* flags [[buffer(2)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint group_sums[MA_GPU_SIMD_GROUPS];
    threadgroup uint group_ovfs[MA_GPU_SIMD_GROUPS];
    uint carry = 0u;
    uint any_ovf = 0u;
    for (ulong start = 0; start < p.tiles; start += MA_GPU_THREADS) {
        const ulong index = start + tid;
        const uint value = index < p.tiles ? sums[index] : 0u;
        const uint excl = simd_prefix_exclusive_sum(value);
        const uint incl = excl + value;
        const uint g_ovf = simd_any(incl < excl) ? 1u : 0u;
        if (lane == MA_GPU_SIMD_WIDTH - 1) {
            group_sums[group] = incl;
            group_ovfs[group] = g_ovf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint before = carry;
        uint round = 0u;
        for (uint other = 0; other < MA_GPU_SIMD_GROUPS; ++other) {
            const uint part = group_sums[other];
            if (other < group) before += part;
            const uint next = round + part;
            any_ovf |= group_ovfs[other] | uint(next < round);
            round = next;
        }
        if (index < p.tiles) sums[index] = before + excl;
        const uint next_carry = carry + round;
        any_ovf |= uint(next_carry < carry);
        carry = next_carry;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        sums[p.tiles] = carry;
        if (any_ovf) atomic_fetch_or_explicit(flags, MA_GPU_ERROR_OVERFLOW, memory_order_relaxed);
    }
}

kernel void ma_scan_u32_apply(constant MAScanParams& p [[buffer(0)]],
                              device const uint* input [[buffer(1)]],
                              device const uint* sums [[buffer(2)]],
                              device uint* output [[buffer(3)]],
                              uint tile [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]],
                              ushort group [[simdgroup_index_in_threadgroup]]) {
    const ulong first = ulong(tile) * MA_SCAN_TILE + ulong(tid) * MA_SCAN_ITEMS;
    uint values[MA_SCAN_ITEMS];
    uint thread_sum = 0u;
    for (uint item = 0; item < MA_SCAN_ITEMS; ++item) {
        values[item] = first + item < p.count ? input[p.input_offset + first + item] : 0u;
        thread_sum += values[item];
    }
    const uint excl = simd_prefix_exclusive_sum(thread_sum);
    threadgroup uint group_sums[MA_GPU_SIMD_GROUPS];
    if (lane == MA_GPU_SIMD_WIDTH - 1) group_sums[group] = excl + thread_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint offset = sums[tile] + excl;
    for (uint other = 0; other < group; ++other) offset += group_sums[other];
    for (uint item = 0; item < MA_SCAN_ITEMS; ++item) {
        if (first + item < p.count) output[first + item] = offset;
        offset += values[item];
    }
    if (p.include_total && tile == 0 && tid == 0) output[p.count] = sums[p.tiles];
}
