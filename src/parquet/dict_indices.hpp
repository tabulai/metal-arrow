#pragma once
// Turns the dictionary indices of a data page into values. Indices come in runs, either bit-packed
// in groups of eight or one index repeated.

#include "ma/detail/cpu.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace ma::parquet_scan::fast {

// The header of a run: twice the number of groups, plus one, or twice the number of repetitions.
// Zero if it is damaged.
inline uint32_t rle_header(const uint8_t*& data, const uint8_t* end) noexcept {
    uint32_t result = 0;
    for (unsigned shift = 0; shift < 32 && data < end; shift += 7) {
        const uint8_t byte = *data++;
        if (shift == 28 && byte > 15) return 0;
        result |= uint32_t(byte & 127u) << shift;
        if (!(byte & 128u)) return result;
    }
    return 0;
}

// This many bytes after the indices must be readable.
inline constexpr size_t kIndexPadding = 16;

// The dictionary indices of some rows of a data page.
struct IndexRuns {
    const uint8_t* data = nullptr;
    const uint8_t* end = nullptr;  // of the page
    unsigned width = 0;            // bits of an index
    uint32_t skip = 0;             // indices of earlier rows at the start of the first run
    bool to_end = true;            // whether these rows are the last ones of the page
};

// Wider indices need map_each() instead of a table.
inline constexpr unsigned kMaxTableWidth = 16;

namespace detail_indices {

#if defined(__aarch64__)
// Where eight values of `bits` bits, starting with number `first`, lie in 16 bytes: the bytes to
// move into each lane and how far to shift the lane right.
template<class Lane, unsigned bits, unsigned first> struct Spread {
    static constexpr unsigned kLanes = 16 / sizeof(Lane);
    static constexpr std::array<uint8_t, 16> bytes = [] {
        std::array<uint8_t, 16> out{};
        for (unsigned i = 0; i < 16; ++i)
            out[i] = uint8_t((first + i / sizeof(Lane)) * bits / 8 + i % sizeof(Lane));
        return out;
    }();
    static constexpr std::array<std::make_signed_t<Lane>, kLanes> shifts = [] {
        std::array<std::make_signed_t<Lane>, kLanes> out{};
        for (unsigned i = 0; i < kLanes; ++i) out[i] = std::make_signed_t<Lane>(-int((first + i) * bits % 8));
        return out;
    }();
};

template<unsigned bits, unsigned first> inline uint16x8_t spread16(uint8x16_t packed) noexcept {
    using S = Spread<uint16_t, bits, first>;
    return vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(packed, vld1q_u8(S::bytes.data()))),
                     vld1q_s16(S::shifts.data()));
}

// Sixteen values of up to eight bits.
template<unsigned bits> inline uint8x16_t unpack_bytes(const uint8_t* data) noexcept {
    const uint8x16_t packed = vld1q_u8(data);
    if constexpr (bits == 8) {
        return packed;
    } else if constexpr (bits == 4) {
        return vzip1q_u8(vandq_u8(packed, vdupq_n_u8(15)), vshrq_n_u8(packed, 4));
    } else {
        const uint16x8_t low = spread16<bits, 0>(packed), high = spread16<bits, 8>(packed);
        return vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(low), vreinterpretq_u8_u16(high)),
                        vdupq_n_u8((1u << bits) - 1u));
    }
}

// Eight values of nine to sixteen bits.
template<unsigned bits> inline uint16x8_t unpack_words(const uint8_t* data) noexcept {
    const uint8x16_t packed = vld1q_u8(data);
    const uint16x8_t mask = vdupq_n_u16(uint16_t((1u << bits) - 1u));
    if constexpr (bits == 9 || bits == 10 || bits == 12 || bits == 16) {
        return vandq_u16(spread16<bits, 0>(packed), mask);  // every value lies in two bytes
    } else {
        auto half = [&]<unsigned first>(std::integral_constant<unsigned, first>) {
            using S = Spread<uint32_t, bits, first>;
            return vshlq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(packed, vld1q_u8(S::bytes.data()))),
                             vld1q_s32(S::shifts.data()));
        };
        return vandq_u16(vuzp1q_u16(vreinterpretq_u16_u32(half(std::integral_constant<unsigned, 0>{})),
                                    vreinterpretq_u16_u32(half(std::integral_constant<unsigned, 4>{}))), mask);
    }
}

// Looks up sixteen bytes at once in a table of 2^bits bytes.
template<unsigned bits> struct ByteTable {
    static constexpr unsigned kParts = bits <= 6 ? 1 : 1u << (bits - 6);
    uint8x16x4_t parts[kParts];

    explicit ByteTable(const uint8_t* table) noexcept {
        std::array<uint8_t, kParts * 64> bytes{};
        std::memcpy(bytes.data(), table, size_t(1) << bits);
        for (unsigned p = 0; p < kParts; ++p) parts[p] = vld1q_u8_x4(bytes.data() + p * 64);
    }
    uint8x16_t operator[](uint8x16_t ids) const noexcept {
        if constexpr (bits <= 4) return vqtbl1q_u8(parts[0].val[0], ids);
        if constexpr (bits == 5) return vqtbl2q_u8({{parts[0].val[0], parts[0].val[1]}}, ids);
        uint8x16_t out = vqtbl4q_u8(parts[0], ids);  // zero for an id that is in another part
        for (unsigned p = 1; p < kParts; ++p)
            out = vorrq_u8(out, vqtbl4q_u8(parts[p], vsubq_u8(ids, vdupq_n_u8(uint8_t(p * 64)))));
        return out;
    }
};
#endif

// The largest of the indices added.
template<unsigned bits> struct Largest {
#if defined(__aarch64__)
    uint16x8_t ids = vdupq_n_u16(0);
    void add_group(const uint8_t* data) noexcept {
        if constexpr (bits <= 8) ids = vmaxq_u16(ids, vmovl_u8(vget_low_u8(unpack_bytes<bits>(data))));
        else ids = vmaxq_u16(ids, unpack_words<bits>(data));
    }
    uint32_t get() const noexcept { return vmaxvq_u16(ids); }
#else
    uint32_t largest = 0;
    void add_group(const uint8_t* data) noexcept {
        for (unsigned k = 0; k < 8; ++k)
            largest = std::max(largest, uint32_t(detail::cpu::load_bits(data, k * bits, bits)));
    }
    uint32_t get() const noexcept { return largest; }
#endif
};

// Maps `groups` groups of eight indices, and returns whether all of them are below `size`.
template<unsigned bits, class Out>
inline bool map_groups(const uint8_t* data, size_t groups, const Out* table, uint32_t size, Out* out) noexcept {
#if defined(__aarch64__)
    if constexpr (sizeof(Out) == 1 && bits <= 8) {
        const ByteTable<bits> values(reinterpret_cast<const uint8_t*>(table));
        auto* bytes = reinterpret_cast<uint8_t*>(out);
        uint8x16_t largest = vdupq_n_u8(0);
        for (; groups >= 2; groups -= 2, data += 2 * bits, bytes += 16) {
            const uint8x16_t ids = unpack_bytes<bits>(data);
            largest = vmaxq_u8(largest, ids);
            vst1q_u8(bytes, values[ids]);
        }
        if (groups) {
            const uint8x16_t ids = vcombine_u8(vget_low_u8(unpack_bytes<bits>(data)), vdup_n_u8(0));
            largest = vmaxq_u8(largest, ids);
            vst1_u8(bytes, vget_low_u8(values[ids]));
        }
        return vmaxvq_u8(largest) < size;
    }
#endif
    constexpr uint64_t mask = (1u << bits) - 1u;
    constexpr unsigned per_word = bits <= 8 ? 8 : 4;           // indices in a 64-bit word
    constexpr bool joined = sizeof(Out) * per_word <= 8;        // whether their values fit in one, too
    Largest<bits> largest;
    for (size_t g = 0; g < groups; ++g, data += bits, out += 8) {
        largest.add_group(data);
        for (unsigned j = 0; j < 8; j += per_word) {
            uint64_t word, values = 0;
            std::memcpy(&word, data + j * bits / 8, 8);
            word >>= j * bits % 8;
            for (unsigned k = 0; k < per_word; ++k) {
                const Out value = table[(word >> (k * bits)) & mask];
                if constexpr (joined) values |= uint64_t(std::make_unsigned_t<Out>(value)) << (k * 8 * sizeof(Out));
                else out[j + k] = value;
            }
            if constexpr (joined) std::memcpy(out + j, &values, sizeof(Out) * per_word);
        }
    }
    return largest.get() < size;
}

template<unsigned bits, class Out>
inline bool map_runs(const IndexRuns& in, const Out* table, uint32_t size, Out* out, int64_t rows) noexcept {
    size = std::min(size, 1u << bits);  // the dictionary may have grown after this page
    const uint8_t *data = in.data, *const end = in.end;
    int64_t skip = in.skip;
    const auto map_single = [&](int64_t first, int64_t count) {
        for (int64_t i = first; i < first + count; ++i) {
            const auto id = uint32_t(detail::cpu::load_bits(data, uint64_t(i) * bits, bits));
            if (id >= size) return false;
            *out++ = table[id];
        }
        return true;
    };
    while (rows > 0) {
        const uint32_t header = rle_header(data, end);
        const int64_t count = header >> 1;
        const int64_t first = std::exchange(skip, 0);
        if (!count) return false;
        if (!(header & 1u)) {
            constexpr int bytes = (bits + 7) / 8;
            const int64_t wanted = std::min(count - first, rows);
            if (end - data < bytes || wanted <= 0 || (count - first > rows && in.to_end)) return false;
            uint32_t id = 0;
            std::memcpy(&id, data, bytes);
            data += bytes;
            if (id >= size) return false;
            std::fill_n(out, wanted, table[id]);
            out += wanted;
            rows -= wanted;
            continue;
        }
        if (end - data < count * int64_t(bits) || first >= count * 8) return false;
        const uint8_t* const run_end = data + count * int64_t(bits);
        // The last run has more than what is left if its last group is padded or if other rows follow.
        const int64_t wanted = std::min(count * 8 - first, rows);
        const int64_t before = std::min(wanted, -first & 7), groups = (wanted - before) / 8, middle = first + before;
        if (!map_single(first, before)) return false;
        if (groups && !map_groups<bits>(data + middle / 8 * int64_t(bits), size_t(groups), table, size, out)) return false;
        out += groups * 8;
        if (!map_single(middle + groups * 8, wanted - before - groups * 8)) return false;
        data = run_end;
        rows -= wanted;
    }
    return !in.to_end || data == end;
}

} // namespace detail_indices

// Leaves out the first `rows` indices. False if the data is damaged or has fewer.
inline bool skip_indices(IndexRuns& in, int64_t rows) noexcept {
    if (!in.width) return true;
    for (uint64_t left = uint64_t(in.skip) + uint64_t(rows);;) {
        if (in.data == in.end) return !left;
        const uint8_t* data = in.data;
        const uint32_t header = rle_header(data, in.end);
        const uint64_t count = header >> 1, values = header & 1u ? count * 8 : count;
        if (!count) return false;
        if (left < values) {
            in.skip = uint32_t(left);
            return true;
        }
        const uint64_t bytes = header & 1u ? count * in.width : (in.width + 7) / 8;
        if (uint64_t(in.end - data) < bytes) return false;
        in.data = data + bytes;
        in.skip = 0;
        left -= values;
    }
}

// Writes table[index] for each of the `rows` indices to `out`. The dictionary has `size` values; the table
// must have an entry for all indices that the width can express, but only the first `size` are used. False if
// the data is damaged; then `out` holds anything.
template<class Out>
inline bool map_indices(const IndexRuns& in, const Out* table, uint32_t size, Out* out, int64_t rows) noexcept {
    if (!size) return false;
    if (!in.width) {
        std::fill_n(out, rows, table[0]);
        return true;
    }
    bool ok = false;
    [&]<unsigned... i>(std::integer_sequence<unsigned, i...>) {
        ((in.width == i + 1 ? void(ok = detail_indices::map_runs<i + 1>(in, table, size, out, rows)) : void()), ...);
    }(std::make_integer_sequence<unsigned, kMaxTableWidth>{});
    return ok;
}

// Reads indices of any width, one batch after the other.
class IndexReader {
public:
    explicit IndexReader(const IndexRuns& in) noexcept : in_(in), mask_(in.width < 32 ? (1u << in.width) - 1u : ~0u) {}

    // Writes the next `count` indices. False if the data is damaged or ends before.
    bool read(uint32_t* out, size_t count) noexcept {
        if (!in_.width) {
            std::fill_n(out, count, 0u);
            return true;
        }
        while (count) {
            if (!left_ && !next_run()) return false;
            const size_t n = size_t(std::min<uint64_t>(count, left_));
            if (packed_) {
                uint64_t bit = next_ * in_.width;
                for (size_t i = 0; i < n; ++i, bit += in_.width) {
                    uint64_t word;
                    std::memcpy(&word, packed_ + bit / 8, 8);
                    out[i] = uint32_t(word >> bit % 8) & mask_;
                }
                next_ += n;
            } else {
                std::fill_n(out, n, repeated_);
            }
            out += n;
            count -= n;
            left_ -= n;
        }
        return true;
    }
    // Whether the runs end where the page does, once all indices are read.
    bool finished() const noexcept { return !in_.to_end || !in_.width || (in_.data == in_.end && (packed_ || !left_)); }

private:
    bool next_run() noexcept {
        const uint32_t header = rle_header(in_.data, in_.end);
        const uint64_t count = header >> 1, skip = std::exchange(in_.skip, 0u);
        const uint64_t bytes = header & 1u ? count * in_.width : (in_.width + 7) / 8;
        left_ = header & 1u ? count * 8 : count;
        if (left_ <= skip || uint64_t(in_.end - in_.data) < bytes) return false;
        left_ -= skip;
        next_ = skip;
        packed_ = header & 1u ? in_.data : nullptr;
        repeated_ = 0;
        if (!packed_) std::memcpy(&repeated_, in_.data, bytes);
        in_.data += bytes;
        return true;
    }

    IndexRuns in_;
    uint32_t mask_;
    const uint8_t* packed_ = nullptr;  // the current run if it is bit-packed
    uint64_t next_ = 0;                // index in it
    uint32_t repeated_ = 0;            // the index of all its rows otherwise
    uint64_t left_ = 0;                // in the current run
};

// Writes look(index) for each of the `rows` indices, one by one. This suits dictionaries that are too large for
// a table. False if the data is damaged or an index is not below `size`.
template<class Out, class Look>
inline bool map_each(const IndexRuns& in, uint32_t size, Out* out, int64_t rows, Look&& look) {
    std::array<uint32_t, 1024> ids;
    IndexReader reader(in);
    while (rows > 0) {
        const size_t count = size_t(std::min<int64_t>(rows, int64_t(ids.size())));
        if (!reader.read(ids.data(), count)) return false;
        uint32_t largest = 0;
        for (size_t i = 0; i < count; ++i) largest = std::max(largest, ids[i]);
        if (largest >= size) return false;
        for (size_t i = 0; i < count; ++i) out[i] = look(ids[i]);
        out += count;
        rows -= int64_t(count);
    }
    return reader.finished();
}

} // namespace ma::parquet_scan::fast
