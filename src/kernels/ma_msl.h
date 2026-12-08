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

// A 32-bit validity word from a normalized bitmap, without reading beyond its
// logical last byte. A missing bitmap means every input row is valid.
inline uint ma_filter_valid_word(device const uchar* validity, ulong byte_first, ulong byte_count) {
    if (!validity) return 0xffffffffu;
    if (byte_first + 4ul <= byte_count &&
        ((reinterpret_cast<uintptr_t>(validity + byte_first) & uintptr_t(3u)) == 0u)) {
        return *(device const uint*)(validity + byte_first);
    }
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

// Software IEEE-754 binary32 round-to-nearest-even addition used when an
// operand or hardware FTZ result falls in the zero/subnormal range.
static inline uint ma_fadd32_soft(uint ua, uint ub) {
    uint sa = ua >> 31, ea = (ua >> 23) & 0xffu, fa = ua & 0x7fffffu;
    uint sb = ub >> 31, eb = (ub >> 23) & 0xffu, fb = ub & 0x7fffffu;
    if (ea == 0xffu || eb == 0xffu) {
        if ((ea == 0xffu && fa != 0u) || (eb == 0xffu && fb != 0u)) return 0x7fc00000u;
        if (ea == 0xffu && eb == 0xffu) return sa == sb ? ua : 0x7fc00000u;
        return ea == 0xffu ? ua : ub;
    }
    const uint mag_a = ua & 0x7fffffffu;
    const uint mag_b = ub & 0x7fffffffu;
    if (mag_a == 0u && mag_b == 0u) return (sa & sb) << 31;
    if (mag_a == 0u) return ub;
    if (mag_b == 0u) return ua;
    if (mag_a == mag_b && sa != sb) return 0u;

    int exp_a = ea == 0u ? 1 : int(ea);
    int exp_b = eb == 0u ? 1 : int(eb);
    ulong sig_a = (ea == 0u ? ulong(fa) : (ulong(fa) | 0x800000ul)) << 3;
    ulong sig_b = (eb == 0u ? ulong(fb) : (ulong(fb) | 0x800000ul)) << 3;
    if (mag_a < mag_b) {
        const uint ts = sa; sa = sb; sb = ts;
        const int te = exp_a; exp_a = exp_b; exp_b = te;
        const ulong tm = sig_a; sig_a = sig_b; sig_b = tm;
    }
    const uint diff = uint(exp_a - exp_b);
    if (diff >= 31u) {
        sig_b = sig_b != 0ul ? 1ul : 0ul;
    } else if (diff > 0u) {
        const ulong lost = sig_b & ((1ul << diff) - 1ul);
        sig_b = (sig_b >> diff) | (lost != 0ul ? 1ul : 0ul);
    }
    ulong sig = (sa == sb) ? (sig_a + sig_b) : (sig_a - sig_b);
    int exp_r = exp_a;
    if (sig >= (1ul << 27)) {
        const ulong sticky = sig & 1ul;
        sig = (sig >> 1) | sticky;
        exp_r += 1;
    } else if (sig < (1ul << 26) && exp_r > 1) {
        const uint shift = min(uint(clz(sig)) - 37u, uint(exp_r - 1));
        sig <<= shift;
        exp_r -= int(shift);
    }
    const uint grs = uint(sig & 7ul);
    sig >>= 3;
    if (grs > 4u || (grs == 4u && (sig & 1ul) != 0ul)) sig += 1ul;
    if (sig >= 0x1000000ul) {
        sig >>= 1;
        exp_r += 1;
    }
    if (exp_r >= 255) return (sa << 31) | 0x7f800000u;
    const uint biased_exp = sig < 0x800000ul ? 0u : uint(exp_r);
    return (sa << 31) | (biased_exp << 23) | uint(sig & 0x7ffffful);
}

// IEEE-754 binary32 round-to-nearest-even addition preserving subnormal
// operands and gradual-underflow results on FTZ/DAZ GPU hardware.
static inline float ma_fadd32_ieee(float a, float b) {
    const uint ua = as_type<uint>(a);
    const uint ub = as_type<uint>(b);
    const uint mag_a = ua & 0x7fffffffu;
    const uint mag_b = ub & 0x7fffffffu;
    if (mag_a == 0u && mag_b <= 0x7f800000u)
        return mag_b == 0u ? as_type<float>((ua & ub) & 0x80000000u) : as_type<float>(ub);
    if (mag_b == 0u && mag_a <= 0x7f800000u) return as_type<float>(ua);
    if (mag_a >= 0x00800000u && mag_b >= 0x00800000u) {
        const float s = a + b;
        if ((as_type<uint>(s) & 0x7fffffffu) >= 0x00800000u) return s;
    }
    return as_type<float>(ma_fadd32_soft(ua, ub));
}

// Software IEEE-754 binary64 (double) round-to-nearest-even conversions,
// comparisons and arithmetic, plus subnormal-safe binary32 wrappers.
static inline ulong ma_f32_to_f64_bits(uint f) {
    const ulong sign = ulong(f >> 31) << 63;
    const uint exp = (f >> 23) & 0xffu;
    const uint frac = f & 0x7fffffu;
    if (exp == 0xffu) return frac != 0u ? 0x7ff8000000000000ul : (sign | 0x7ff0000000000000ul);
    if (exp == 0u) {
        if (frac == 0u) return sign;
        const uint sh = uint(clz(frac)) - 8u;
        const ulong mant = ulong((frac << sh) & 0x7fffffu) << 29;
        return sign | (ulong(897u - sh) << 52) | mant;
    }
    return sign | (ulong(exp + 896u) << 52) | (ulong(frac) << 29);
}

static inline uint ma_f64_to_f32_bits(ulong bits) {
    const uint sign32 = uint(bits >> 63) << 31;
    const int exp64 = int((bits >> 52) & 0x7fful);
    const ulong frac64 = bits & 0x000ffffffffffffful;
    if (exp64 == 0x7ff) return frac64 != 0ul ? 0x7fc00000u : (sign32 | 0x7f800000u);
    if (exp64 == 0) return sign32;
    int exp32 = exp64 - 896;
    if (exp32 >= 255) return sign32 | 0x7f800000u;
    ulong sig32 = (((1ul << 52) | frac64) >> 26) | ((frac64 & 0x3fffffful) != 0ul ? 1ul : 0ul);
    if (exp32 <= 0) {
        const uint shift = uint(1 - exp32);
        if (shift >= 31u) {
            sig32 = sig32 != 0ul ? 1ul : 0ul;
        } else {
            const ulong lost = sig32 & ((1ul << shift) - 1ul);
            sig32 = (sig32 >> shift) | (lost != 0ul ? 1ul : 0ul);
        }
        exp32 = 1;
    }
    const uint grs = uint(sig32 & 7ul);
    sig32 >>= 3;
    if (grs > 4u || (grs == 4u && (sig32 & 1ul) != 0ul)) sig32 += 1ul;
    if (sig32 >= 0x1000000ul) {
        sig32 >>= 1;
        exp32 += 1;
    }
    if (exp32 >= 255) return sign32 | 0x7f800000u;
    const uint biased_exp = sig32 < 0x800000ul ? 0u : uint(exp32);
    return sign32 | (biased_exp << 23) | uint(sig32 & 0x7ffffful);
}

static inline ulong ma_u64_to_f64_bits(ulong u) {
    if (u == 0ul) return 0ul;
    const uint msb = 63u - uint(clz(u));
    const ulong exp = 1023ul + ulong(msb);
    if (msb <= 52u) return (exp << 52) | ((u << (52u - msb)) & 0x000ffffffffffffful);
    const uint s = msb - 52u;
    ulong q = u >> s;
    const ulong rem = u & ((1ul << s) - 1ul);
    const ulong mid = 1ul << (s - 1u);
    if (rem > mid || (rem == mid && (q & 1ul) != 0ul)) ++q;
    return ((exp - 1ul) << 52) + q;
}

static inline ulong ma_i64_to_f64_bits(long v) {
    if (v == 0l) return 0ul;
    const ulong sign = v < 0l ? 0x8000000000000000ul : 0ul;
    const ulong mag = v < 0l ? (0ul - as_type<ulong>(v)) : as_type<ulong>(v);
    return sign | ma_u64_to_f64_bits(mag);
}

static inline uint ma_u64_to_f32_bits(ulong u) {
    if (u == 0ul) return 0u;
    const uint msb = 63u - uint(clz(u));
    const uint exp = 127u + msb;
    if (msb <= 23u) return (exp << 23) | (uint(u << (23u - msb)) & 0x7fffffu);
    const uint s = msb - 23u;
    ulong q = u >> s;
    const ulong rem = u & ((1ul << s) - 1ul);
    const ulong mid = 1ul << (s - 1u);
    if (rem > mid || (rem == mid && (q & 1ul) != 0ul)) ++q;
    return ((exp - 1u) << 23) + uint(q);
}

static inline uint ma_i64_to_f32_bits(long v) {
    if (v == 0l) return 0u;
    const uint sign = v < 0l ? 0x80000000u : 0u;
    const ulong mag = v < 0l ? (0ul - as_type<ulong>(v)) : as_type<ulong>(v);
    return sign | ma_u64_to_f32_bits(mag);
}

static inline ulong ma_f64_pack_rne(ulong sign, int exp_r, ulong sig) {
    if (exp_r >= 0x7ff) return sign | 0x7ff0000000000000ul;
    if (exp_r <= 0) {
        const uint shift = uint(1 - exp_r);
        if (shift >= 60u) {
            sig = sig != 0ul ? 1ul : 0ul;
        } else {
            const ulong lost = sig & ((1ul << shift) - 1ul);
            sig = (sig >> shift) | (lost != 0ul ? 1ul : 0ul);
        }
        exp_r = 1;
    }
    const uint grs = uint(sig & 7ul);
    sig >>= 3;
    if (grs > 4u || (grs == 4u && (sig & 1ul) != 0ul)) sig += 1ul;
    if (sig >= (1ul << 53)) {
        sig >>= 1;
        exp_r += 1;
    }
    if (exp_r >= 0x7ff) return sign | 0x7ff0000000000000ul;
    const ulong biased_exp = sig < (1ul << 52) ? 0ul : ulong(exp_r);
    return sign | (biased_exp << 52) | (sig & 0x000ffffffffffffful);
}

static inline ulong ma_f64_add(ulong ua, ulong ub) {
    uint sa = uint(ua >> 63), ea = uint((ua >> 52) & 0x7fful);
    ulong fa = ua & 0x000ffffffffffffful;
    uint sb = uint(ub >> 63), eb = uint((ub >> 52) & 0x7fful);
    ulong fb = ub & 0x000ffffffffffffful;
    if (ea == 0x7ffu || eb == 0x7ffu) {
        if ((ea == 0x7ffu && fa != 0ul) || (eb == 0x7ffu && fb != 0ul)) return 0x7ff8000000000000ul;
        if (ea == 0x7ffu && eb == 0x7ffu) return sa == sb ? ua : 0x7ff8000000000000ul;
        return ea == 0x7ffu ? ua : ub;
    }
    const ulong mag_a = ua & 0x7ffffffffffffffful;
    const ulong mag_b = ub & 0x7ffffffffffffffful;
    if (mag_a == 0ul && mag_b == 0ul) return ulong(sa & sb) << 63;
    if (mag_a == 0ul) return ub;
    if (mag_b == 0ul) return ua;
    if (mag_a == mag_b && sa != sb) return 0ul;

    int exp_a = ea == 0u ? 1 : int(ea);
    int exp_b = eb == 0u ? 1 : int(eb);
    ulong sig_a = (ea == 0u ? fa : (fa | (1ul << 52))) << 3;
    ulong sig_b = (eb == 0u ? fb : (fb | (1ul << 52))) << 3;
    if (mag_a < mag_b) {
        const uint ts = sa; sa = sb; sb = ts;
        const int te = exp_a; exp_a = exp_b; exp_b = te;
        const ulong tm = sig_a; sig_a = sig_b; sig_b = tm;
    }
    const uint diff = uint(exp_a - exp_b);
    if (diff >= 60u) {
        sig_b = sig_b != 0ul ? 1ul : 0ul;
    } else if (diff > 0u) {
        const ulong lost = sig_b & ((1ul << diff) - 1ul);
        sig_b = (sig_b >> diff) | (lost != 0ul ? 1ul : 0ul);
    }
    ulong sig = (sa == sb) ? (sig_a + sig_b) : (sig_a - sig_b);
    int exp_r = exp_a;
    if (sig >= (1ul << 56)) {
        const ulong sticky = sig & 1ul;
        sig = (sig >> 1) | sticky;
        exp_r += 1;
    } else if (sig < (1ul << 55) && exp_r > 1) {
        const uint shift = min(uint(clz(sig)) - 8u, uint(exp_r - 1));
        sig <<= shift;
        exp_r -= int(shift);
    }
    return ma_f64_pack_rne(ulong(sa) << 63, exp_r, sig);
}

static inline ulong ma_f64_sub(ulong ua, ulong ub) {
    return ma_f64_add(ua, ub ^ 0x8000000000000000ul);
}

static inline ulong ma_f64_mul(ulong ua, ulong ub) {
    const ulong sign = (ua ^ ub) & 0x8000000000000000ul;
    const uint ea = uint((ua >> 52) & 0x7fful), eb = uint((ub >> 52) & 0x7fful);
    const ulong fa = ua & 0x000ffffffffffffful, fb = ub & 0x000ffffffffffffful;
    const ulong mag_a = ua & 0x7ffffffffffffffful, mag_b = ub & 0x7ffffffffffffffful;
    if (ea == 0x7ffu || eb == 0x7ffu) {
        if ((ea == 0x7ffu && fa != 0ul) || (eb == 0x7ffu && fb != 0ul)) return 0x7ff8000000000000ul;
        if (mag_a == 0ul || mag_b == 0ul) return 0x7ff8000000000000ul;
        return sign | 0x7ff0000000000000ul;
    }
    if (mag_a == 0ul || mag_b == 0ul) return sign;

    int exp_a = int(ea), exp_b = int(eb);
    ulong ma = fa, mb = fb;
    if (ea == 0u) {
        const uint sh = uint(clz(fa)) - 11u;
        ma = fa << sh;
        exp_a = 1 - int(sh);
    } else {
        ma |= (1ul << 52);
    }
    if (eb == 0u) {
        const uint sh = uint(clz(fb)) - 11u;
        mb = fb << sh;
        exp_b = 1 - int(sh);
    } else {
        mb |= (1ul << 52);
    }

    const ulong ma_hi = ma << 11, mb_hi = mb << 11;
    ulong prod_lo = ma_hi * mb_hi;
    ulong prod_hi = mulhi(ma_hi, mb_hi);
    int exp_r = exp_a + exp_b - 1023;
    if ((prod_hi >> 63) != 0ul) {
        prod_lo = (prod_lo >> 1) | (prod_hi << 63) | (prod_lo & 1ul);
        prod_hi >>= 1;
        exp_r += 1;
    }
    const ulong sig = (prod_hi >> 7) | (((prod_hi & 0x7ful) != 0ul || prod_lo != 0ul) ? 1ul : 0ul);
    return ma_f64_pack_rne(sign, exp_r, sig);
}

static inline ulong ma_f64_div(ulong ua, ulong ub) {
    const ulong sign = (ua ^ ub) & 0x8000000000000000ul;
    const uint ea = uint((ua >> 52) & 0x7fful), eb = uint((ub >> 52) & 0x7fful);
    const ulong fa = ua & 0x000ffffffffffffful, fb = ub & 0x000ffffffffffffful;
    const ulong mag_a = ua & 0x7ffffffffffffffful, mag_b = ub & 0x7ffffffffffffffful;
    if (ea == 0x7ffu || eb == 0x7ffu) {
        if ((ea == 0x7ffu && fa != 0ul) || (eb == 0x7ffu && fb != 0ul)) return 0x7ff8000000000000ul;
        if (ea == 0x7ffu && eb == 0x7ffu) return 0x7ff8000000000000ul;
        return ea == 0x7ffu ? (sign | 0x7ff0000000000000ul) : sign;
    }
    if (mag_b == 0ul) return mag_a == 0ul ? 0x7ff8000000000000ul : (sign | 0x7ff0000000000000ul);
    if (mag_a == 0ul) return sign;

    int exp_a = int(ea), exp_b = int(eb);
    ulong ma = fa, mb = fb;
    if (ea == 0u) {
        const uint sh = uint(clz(fa)) - 11u;
        ma = fa << sh;
        exp_a = 1 - int(sh);
    } else {
        ma |= (1ul << 52);
    }
    if (eb == 0u) {
        const uint sh = uint(clz(fb)) - 11u;
        mb = fb << sh;
        exp_b = 1 - int(sh);
    } else {
        mb |= (1ul << 52);
    }

    int exp_r = exp_a - exp_b + 1023;
    if (ma < mb) {
        ma <<= 1;
        exp_r -= 1;
    }
    const ulong n1 = ma << 10;
    const ulong q1 = n1 / mb, r1 = n1 - q1 * mb;
    const ulong n2 = r1 << 11;
    const ulong q2 = n2 / mb, r2 = n2 - q2 * mb;
    const ulong n3 = r2 << 11;
    const ulong q3 = n3 / mb, r3 = n3 - q3 * mb;
    const ulong n4 = r3 << 11;
    const ulong q4 = n4 / mb, r4 = n4 - q4 * mb;
    const ulong n5 = r4 << 11;
    const ulong q5 = n5 / mb, r5 = n5 - q5 * mb;
    const ulong q = (q1 << 44) | (q2 << 33) | (q3 << 22) | (q4 << 11) | q5;
    const ulong sig = (q << 1) | (r5 != 0ul ? 1ul : 0ul);
    return ma_f64_pack_rne(sign, exp_r, sig);
}

static inline uint ma_f32_add_ieee(uint ua, uint ub) {
    const uint mag_a = ua & 0x7fffffffu, mag_b = ub & 0x7fffffffu;
    if (mag_a == 0u && mag_b <= 0x7f800000u)
        return mag_b == 0u ? ((ua & ub) & 0x80000000u) : ub;
    if (mag_b == 0u && mag_a <= 0x7f800000u) return ua;
    if (mag_a >= 0x00800000u && mag_a < 0x7f800000u && mag_b >= 0x00800000u && mag_b < 0x7f800000u) {
        const uint ur = as_type<uint>(as_type<float>(ua) + as_type<float>(ub));
        const uint mag_r = ur & 0x7fffffffu;
        if (mag_r >= 0x00800000u && mag_r < 0x7f800000u) return ur;
    }
    return ma_fadd32_soft(ua, ub);
}

static inline uint ma_f32_sub_ieee(uint ua, uint ub) {
    return ma_f32_add_ieee(ua, ub ^ 0x80000000u);
}

static inline uint ma_f32_mul_ieee(uint ua, uint ub) {
    const uint mag_a = ua & 0x7fffffffu, mag_b = ub & 0x7fffffffu;
    if ((mag_a == 0u && mag_b < 0x7f800000u) || (mag_b == 0u && mag_a < 0x7f800000u))
        return (ua ^ ub) & 0x80000000u;
    if (mag_a >= 0x00800000u && mag_a < 0x7f800000u && mag_b >= 0x00800000u && mag_b < 0x7f800000u) {
        const uint ur = as_type<uint>(as_type<float>(ua) * as_type<float>(ub));
        const uint mag_r = ur & 0x7fffffffu;
        if (mag_r >= 0x00800000u && mag_r < 0x7f800000u) return ur;
    }
    return ma_f64_to_f32_bits(ma_f64_mul(ma_f32_to_f64_bits(ua), ma_f32_to_f64_bits(ub)));
}

// Universal exact 0.5 ULP IEEE-754 binary32 RNE division (0 integer divisions),
// using a fast::divide seed followed by exact 48-bit integer remainder correction
// and q == 0x01000000u carry-out handling.
static inline uint ma_f32_div_ieee(uint ua, uint ub) {
    const uint sign = (ua ^ ub) & 0x80000000u;
    const uint ea = (ua >> 23) & 0xffu;
    const uint eb = (ub >> 23) & 0xffu;
    const uint fa = ua & 0x7fffffu;
    const uint fb = ub & 0x7fffffu;
    const uint mag_a = ua & 0x7fffffffu;
    const uint mag_b = ub & 0x7fffffffu;
    if (ea == 0xffu || eb == 0xffu) {
        if ((ea == 0xffu && fa != 0u) || (eb == 0xffu && fb != 0u)) return 0x7fc00000u;
        if (ea == 0xffu && eb == 0xffu) return 0x7fc00000u;
        return ea == 0xffu ? (sign | 0x7f800000u) : sign;
    }
    if (mag_b == 0u) return mag_a == 0u ? 0x7fc00000u : (sign | 0x7f800000u);
    if (mag_a == 0u) return sign;

    int exp_a = int(ea);
    int exp_b = int(eb);
    uint ma = fa;
    uint mb = fb;
    if (ea == 0u) {
        const uint sh = uint(clz(fa)) - 8u;
        ma = fa << sh;
        exp_a = 1 - int(sh);
    } else {
        ma |= 0x800000u;
    }
    if (eb == 0u) {
        const uint sh = uint(clz(fb)) - 8u;
        mb = fb << sh;
        exp_b = 1 - int(sh);
    } else {
        mb |= 0x800000u;
    }

    int exp_r = exp_a - exp_b + 127;
    if (ma < mb) {
        ma <<= 1;
        exp_r -= 1;
    }
    if (exp_r >= 255) return sign | 0x7f800000u;
    if (exp_r <= -24) return sign;

    uint q = uint(fast::divide(float(ma), float(mb)) * 8388608.0f);
    const ulong num = ulong(ma) << 23;
    long rem = long(num) - long(ulong(q) * ulong(mb));
    while (rem < 0l) {
        --q;
        rem += long(mb);
    }
    while (ulong(rem) >= ulong(mb)) {
        ++q;
        rem -= long(mb);
    }
    if (exp_r > 0) {
        const ulong twice = ulong(rem) << 1;
        if (twice > ulong(mb) || (twice == ulong(mb) && (q & 1u) != 0u)) {
            ++q;
            if (q == 0x01000000u) {
                q >>= 1;
                ++exp_r;
                if (exp_r >= 255) return sign | 0x7f800000u;
            }
        }
        return sign | (uint(exp_r) << 23) | (q & 0x7fffffu);
    }
    const uint shift = uint(1 - exp_r); // 1..24
    const uint sub_q = q >> shift;
    const uint low = q & ((1u << shift) - 1u);
    const uint half_bit = 1u << (shift - 1u);
    const bool round_up = (low > half_bit) || (low == half_bit && (rem != 0l || (sub_q & 1u) != 0u));
    return sign | (sub_q + (round_up ? 1u : 0u));
}

#endif
