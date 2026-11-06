// ma_msl.h - shared Metal Shading Language helpers for metal-arrow kernels.
#ifndef MA_MSL_H
#define MA_MSL_H

#include <metal_stdlib>
#include "ma_kernels.h"
using namespace metal;

// MSL has no 64-bit SIMD shuffles or scans: move ulong values as two halves.
inline ulong ma_shuffle_up(ulong value, ushort delta) {
    uint2 halves = as_type<uint2>(value);
    halves.x = simd_shuffle_up(halves.x, delta);
    halves.y = simd_shuffle_up(halves.y, delta);
    return as_type<ulong>(halves);
}

// A 64-bit sum plus the number of carries out of it: hi != 0 means the exact
// sum is at least 2^64. Fewer than 2^32 additions cannot wrap hi.
struct MAWide {
    ulong lo;
    uint hi;
};
inline MAWide ma_add(MAWide left, MAWide right) {
    const ulong lo = left.lo + right.lo;
    return MAWide{lo, left.hi + right.hi + (lo < left.lo ? 1u : 0u)};
}
// Inclusive scan across one 32-lane SIMD group; every lane must call it.
inline MAWide ma_simd_inclusive(MAWide value, ushort lane) {
    for (ushort delta = 1; delta < 32; delta <<= 1) {
        const ulong lo = ma_shuffle_up(value.lo, delta);
        const uint hi = simd_shuffle_up(value.hi, delta);
        if (lane >= delta) value = ma_add(value, MAWide{lo, hi});
    }
    return value;
}
// The exclusive scan matching an inclusive one; every lane must call it.
inline MAWide ma_simd_exclusive(MAWide inclusive, ushort lane) {
    const ulong lo = ma_shuffle_up(inclusive.lo, 1);
    const uint hi = simd_shuffle_up(inclusive.hi, 1);
    return lane ? MAWide{lo, hi} : MAWide{0, 0};
}

// Arrow bitmaps are LSB-first.
inline bool ma_bit(device const uchar* bits, ulong index) {
    return ((bits[index >> 3] >> (index & 7)) & 1) != 0;
}

// Last nonempty chunk whose first logical row is <= row.
inline uint ma_find(device const MAChunk* chunks, uint count, ulong row) {
    uint low = 0, high = count;
    while (high - low > 1) {
        const uint middle = low + (high - low) / 2;
        if (chunks[middle].first <= row) low = middle;
        else high = middle;
    }
    return low;
}

inline bool ma_read_i64_bits(device const MAChunk* chunks, uint count, uint row, thread ulong& value) {
    device const MAChunk& chunk = chunks[count == 1 ? 0 : ma_find(chunks, count, row)];
    const ulong local = ulong(row) - chunk.first;
    if (chunk.validity && !ma_bit(chunk.validity, local)) return false;
    value = ((device const ulong*)chunk.values)[local];
    return true;
}

inline uint ma_i64_hash_slot(ulong key, uint slots) {
    ulong hash = (key ^ (key >> 33)) * 0xff51afd7ed558ccdUL;
    hash = (hash ^ (hash >> 33)) * 0xc4ceb9fe1a85ec53UL;
    return uint(hash ^ (hash >> 33)) & (slots - 1);
}

// A 32-bit validity word from a normalized bitmap, without reading beyond its
// logical last byte. A missing bitmap means every input row is valid.
inline uint ma_filter_valid_word(device const uchar* validity, ulong byte_first, ulong byte_count) {
    if (!validity) return 0xffffffffu;
    uint bits = 0;
    for (uint byte = 0; byte < 4; ++byte) {
        const ulong index = byte_first + byte;
        if (index >= byte_count) break;
        bits |= uint(validity[index]) << (8 * byte);
    }
    return bits;
}

// Merge per-thread filter counts into at most one device atomic per threadgroup.
// Every thread participates, including lanes beyond the logical input.
inline void ma_add_count(uint selected, threadgroup uint* partials, device atomic_uint* result,
                         uint tid, ushort lane, ushort group) {
    const uint subtotal = simd_sum(selected);
    if (lane == 0) partials[group] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint total = 0;
        for (uint i = 0; i < MA_GPU_SIMD_GROUPS; ++i) total += partials[i];
        if (total) atomic_fetch_add_explicit(result, total, memory_order_relaxed);
    }
}

#endif
