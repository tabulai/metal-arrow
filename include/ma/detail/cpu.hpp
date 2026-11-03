#pragma once
#include "ma/detail/backend.hpp"

#include <bit>
#include <cstdint>
#include <cstring>

// Host kernels shared by raw-buffer primitives and column-aware operations.
// Bitmaps are Arrow LSB-first. Callers bound every range before calling.
namespace ma::detail::cpu {
inline uint64_t add(uint64_t left, uint64_t right, const char* message) {
    uint64_t result;
    if (ma_checked_add(left, right, &result) != MA_OK) throw Error(MA_EOVERFLOW, message);
    return result;
}
inline uint64_t multiply(uint64_t left, uint64_t right, const char* message) {
    uint64_t result;
    if (ma_checked_mul(left, right, &result) != MA_OK) throw Error(MA_EOVERFLOW, message);
    return result;
}
inline uint64_t bitmap_bytes(uint64_t bits) { return bits / 8 + (bits % 8 != 0); }
inline bool bit(const uint8_t* bitmap, uint64_t index) {
    return ((bitmap[index / 8] >> (index % 8)) & 1u) != 0;
}
inline void set_bit(uint8_t* bitmap, uint64_t index) {
    bitmap[index / 8] |= static_cast<uint8_t>(1u << (index % 8));
}
// GPU execution is forced only: AUTO selects the CPU until measured routing
// constants exist. Callers validate structure before taking a GPU route.
inline bool gpu_route(ma_execution execution) {
    if (execution == MA_EXECUTION_GPU) return true;
    if (execution != MA_EXECUTION_CPU && execution != MA_EXECUTION_AUTO)
        throw Error(MA_EINVAL, "invalid execution mode");
    return false;
}
inline void require_cpu(ma_execution execution) {
    if (execution == MA_EXECUTION_GPU)
        throw Error(MA_ENOTSUP, "this primitive has no admitted GPU implementation");
    if (execution != MA_EXECUTION_CPU && execution != MA_EXECUTION_AUTO)
        throw Error(MA_EINVAL, "invalid execution mode");
}

inline uint64_t count_set(const uint8_t* bitmap, uint64_t offset, uint64_t count) {
    uint64_t result = 0, index = 0;
    for (; index < count && (offset + index) % 8; ++index) result += bit(bitmap, offset + index);
    for (; count - index >= 64; index += 64) {
        uint64_t word;
        std::memcpy(&word, bitmap + (offset + index) / 8, sizeof(word));
        result += static_cast<uint64_t>(std::popcount(word));
    }
    for (; count - index >= 8; index += 8)
        result += static_cast<uint64_t>(std::popcount(bitmap[(offset + index) / 8]));
    for (; index < count; ++index) result += bit(bitmap, offset + index);
    return result;
}
static_assert(std::endian::native == std::endian::little, "bitmap words assume a little-endian host");
inline uint64_t low_bits(unsigned count) { return count >= 64 ? ~uint64_t{0} : (uint64_t{1} << count) - 1; }
// Bits [offset, offset + count) of a bitmap, count in 1..64, as the low bits of
// a word. Reads only the bytes holding those bits.
inline uint64_t load_bits(const uint8_t* bitmap, uint64_t offset, unsigned count) {
    const uint8_t* bytes = bitmap + offset / 8;
    const unsigned shift = offset % 8, needed = (shift + count + 7) / 8;
    uint64_t word = 0;
    if (needed >= 8) { // a fixed-size load, inlined
        std::memcpy(&word, bytes, 8);
        word >>= shift;
        if (needed > 8) word |= static_cast<uint64_t>(bytes[8]) << (64 - shift);
    } else {
        for (unsigned byte = 0; byte < needed; ++byte) word |= static_cast<uint64_t>(bytes[byte]) << (8 * byte);
        word >>= shift;
    }
    return word & low_bits(count);
}
// Appends bits to a bitmap a word at a time. After finish(), every byte up to
// bitmap_bytes(bits appended) is written, with zero bits past the last one.
class BitWriter {
public:
    explicit BitWriter(uint8_t* out) : out_(out) {}
    // bits holds count (1-64) bits; its higher bits must be zero.
    void append(uint64_t bits, unsigned count) {
        word_ |= bits << used_;
        used_ += count;
        if (used_ >= 64) {
            std::memcpy(out_, &word_, sizeof(word_));
            out_ += sizeof(word_);
            used_ -= 64;
            word_ = used_ ? bits >> (count - used_) : 0;
        }
    }
    void copy(const uint8_t* bitmap, uint64_t offset, uint64_t count) {
        for (uint64_t index = 0; index < count; index += 64) {
            const auto bits = static_cast<unsigned>(count - index < 64 ? count - index : 64);
            append(load_bits(bitmap, offset + index, bits), bits);
        }
    }
    void fill(bool value, uint64_t count) {
        for (uint64_t index = 0; index < count; index += 64) {
            const auto bits = static_cast<unsigned>(count - index < 64 ? count - index : 64);
            append(value ? low_bits(bits) : 0, bits);
        }
    }
    void finish() {
        if (used_) std::memcpy(out_, &word_, (used_ + 7) / 8);
    }
private:
    uint8_t* out_;
    uint64_t word_ = 0;
    unsigned used_ = 0;
};
} // namespace ma::detail::cpu
