// Fixture for the kernel inventory's self-test (kernel_inventory_rejects_*):
// each kernel breaks one convention kernel_inventory_test.cpp enforces, so the
// inventory must report both. Built into its own metallib, never embedded.
#include <metal_stdlib>
using namespace metal;

// No ma_ prefix.
kernel void inventory_unprefixed(device uint* out [[buffer(0)]], uint index [[thread_position_in_grid]]) {
    out[index] = index;
}

// 20 KiB of static threadgroup memory, above the 16 KiB convention.
kernel void ma_inventory_large_threadgroup(device uint* out [[buffer(0)]], uint index [[thread_position_in_grid]],
                                           uint local [[thread_position_in_threadgroup]]) {
    threadgroup uint scratch[5120];
    scratch[local] = index;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[index] = scratch[(local + 1) % 5120];
}
