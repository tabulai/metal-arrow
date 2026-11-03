// ma_msl.h - shared Metal Shading Language helpers for metal-arrow kernels.
#ifndef MA_MSL_H
#define MA_MSL_H

#include <metal_stdlib>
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

#endif
