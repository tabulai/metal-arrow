#pragma once
// Loops over decoded columns of one row group, many rows at a time.
//
// A mask has a byte for each row: 255 if the row is wanted and 0 if not.

#include "ma/detail/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>

namespace ma::parquet_scan::fast {

inline uint8_t mask_if(bool wanted) noexcept { return wanted ? 255 : 0; }

// mask[i] &= other[i]
inline void keep_common(uint8_t* mask, const uint8_t* other, int64_t rows) noexcept {
    for (int64_t i = 0; i < rows; ++i) mask[i] &= other[i];
}

// out[i] = mask[i] ? values[i] : other. False if a wanted row has the value `invalid`.
inline bool select_values(const uint8_t* mask, const uint8_t* values, int64_t rows, uint8_t other, uint8_t invalid,
                          uint8_t* out) noexcept {
    uint8_t bad = 0;
    for (int64_t i = 0; i < rows; ++i) {
        bad |= mask[i] & mask_if(values[i] == invalid);
        out[i] = uint8_t((mask[i] & values[i]) | (~mask[i] & other));
    }
    return !bad;
}

// The bytes at `bytes` that are not zero, as bits.
inline uint64_t nonzero_bits(const uint8_t* bytes, int64_t count) noexcept {
#if defined(__ARM_NEON)
    if (count >= 64) {
        auto test = [&](int i) { const uint8x16_t v = vld1q_u8(bytes + i); return vtstq_u8(v, v); };
        return detail::simd::pack_mask64_u8(test(0), test(16), test(32), test(48));
    }
#endif
    uint64_t bits = 0;
    for (int64_t i = 0; i < std::min<int64_t>(count, 64); ++i) bits |= uint64_t(bytes[i] != 0) << i;
    return bits;
}

// Calls visit(i) for each row whose byte is not zero, in order, until it returns false.
template<class Visit> inline bool for_each_row(const uint8_t* bytes, int64_t rows, Visit&& visit) {
    for (int64_t at = 0; at < rows; at += 64)
        for (uint64_t bits = nonzero_bits(bytes + at, rows - at); bits; bits &= bits - 1)
            if (!visit(at + std::countr_zero(bits))) return false;
    return true;
}

// Bit i tells whether a[i] < b[i], for up to 64 rows.
inline uint64_t less_bits(const uint16_t* a, const uint16_t* b, int64_t count) noexcept {
#if defined(__ARM_NEON)
    if (count >= 64) {
        auto eight = [&](int i) { return vcltq_u16(vld1q_u16(a + i), vld1q_u16(b + i)); };
        auto sixteen = [&](int i) { return detail::simd::narrow_mask_u16(eight(i), eight(i + 8)); };
        return detail::simd::pack_mask64_u8(sixteen(0), sixteen(16), sixteen(32), sixteen(48));
    }
#endif
    uint64_t bits = 0;
    for (int64_t i = 0; i < std::min<int64_t>(count, 64); ++i) bits |= uint64_t(a[i] < b[i]) << i;
    return bits;
}

// Sets bit first + i of `bits` for each row i with a[i] < b[i]. Words that hold bits of other rows,
// too, have to be zero before, as other lanes may set those bits at the same time; if `first` is not a
// multiple of 32, this goes for all words.
inline void mark_less(const uint16_t* a, const uint16_t* b, int64_t rows, uint32_t* bits, uint64_t first) noexcept {
    const unsigned shift = first % 32;
    uint32_t* out = bits + first / 32;
    auto put = [](uint32_t& word, uint32_t value, bool full) {
        if (full) word = value;
        else if (value) std::atomic_ref<uint32_t>(word).fetch_or(value, std::memory_order_relaxed);
    };
    for (int64_t at = 0; at < rows; at += 64, out += 2) {
        const uint64_t less = less_bits(a + at, b + at, rows - at);
        put(out[0], uint32_t(less << shift), !shift && rows - at >= 32);
        put(out[1], uint32_t(less << shift >> 32), !shift && rows - at >= 64);
        if (shift) put(out[2], uint32_t(less >> (64 - shift)), false);
    }
}

} // namespace ma::parquet_scan::fast
