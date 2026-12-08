#include "ma/detail/sort.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>

namespace ma::detail::cpu {
namespace {

constexpr uint64_t kParallelRadixThreshold = 16384;
constexpr uint64_t kRadixMinItemsPerLane = 8192;
constexpr unsigned kMaxPieces = 128;

#if defined(__APPLE__) && defined(__aarch64__)
constexpr unsigned kLineShift = 7;
constexpr uintptr_t kSetMask = 0x7F;
constexpr size_t kSetCount = 128;
constexpr size_t kLineAlign = 128;
#else
constexpr unsigned kLineShift = 6;
constexpr uintptr_t kSetMask = 0xFF;
constexpr size_t kSetCount = 256;
constexpr size_t kLineAlign = 64;
#endif

inline bool crowded_offsets(const uint8_t* base, uint64_t stride, const uint64_t* offsets,
                            const uint64_t* counts) noexcept {
    uint8_t sets[kSetCount]{};
    bool found = false;
    for (unsigned b = 0; b < 256; ++b) {
        if (counts[b]) {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(base + offsets[b] * stride);
            found |= ++sets[(addr >> kLineShift) & kSetMask] > 8;
        }
    }
    return found;
}

template<size_t KW>
void histogram_fixed_4way(const uint8_t* key_source, uint64_t* hist, uint64_t begin, uint64_t end,
                          uint64_t digit, uint8_t flip) noexcept {
    const uint64_t n = end - begin;
    if (n < 512) {
        for (uint64_t i = begin; i < end; ++i)
            ++hist[key_source[i * KW + digit] ^ flip];
        return;
    }
    uint32_t p0[256]{}, p1[256]{}, p2[256]{}, p3[256]{};
    const uint8_t* ptr = key_source + begin * KW + digit;
    uint64_t rem = n;
    // Process in chunks <= 2^30 so uint32_t partial histograms cannot overflow.
    while (rem > 0) {
        const uint64_t chunk = std::min<uint64_t>(rem, uint64_t{1} << 28);
        std::memset(p0, 0, sizeof(p0));
        std::memset(p1, 0, sizeof(p1));
        std::memset(p2, 0, sizeof(p2));
        std::memset(p3, 0, sizeof(p3));
        uint64_t i = 0;
        for (; i + 4 <= chunk; i += 4) {
            ++p0[ptr[i * KW] ^ flip];
            ++p1[ptr[(i + 1) * KW] ^ flip];
            ++p2[ptr[(i + 2) * KW] ^ flip];
            ++p3[ptr[(i + 3) * KW] ^ flip];
        }
        for (; i < chunk; ++i) ++p0[ptr[i * KW] ^ flip];
        for (unsigned d = 0; d < 256; ++d)
            hist[d] += uint64_t(p0[d]) + p1[d] + p2[d] + p3[d];
        ptr += chunk * KW;
        rem -= chunk;
    }
}

void histogram_range(const uint8_t* key_source, uint64_t key_width, uint64_t* hist,
                     uint64_t begin, uint64_t end, uint64_t digit, uint8_t flip) noexcept {
    switch (key_width) {
    case 1: histogram_fixed_4way<1>(key_source, hist, begin, end, digit, flip); return;
    case 2: histogram_fixed_4way<2>(key_source, hist, begin, end, digit, flip); return;
    case 4: histogram_fixed_4way<4>(key_source, hist, begin, end, digit, flip); return;
    case 8: histogram_fixed_4way<8>(key_source, hist, begin, end, digit, flip); return;
    case 16: histogram_fixed_4way<16>(key_source, hist, begin, end, digit, flip); return;
    default:
        for (uint64_t i = begin; i < end; ++i)
            ++hist[key_source[i * key_width + digit] ^ flip];
    }
}

template<size_t KW, size_t VW>
void scatter_fixed_direct(uint8_t* key_target, const uint8_t* key_source,
                          uint8_t* value_target, const uint8_t* value_source,
                          uint64_t* offsets, uint64_t begin, uint64_t end,
                          uint64_t digit, uint8_t flip) noexcept {
    for (uint64_t i = begin; i < end; ++i) {
        const uint64_t pos = offsets[key_source[i * KW + digit] ^ flip]++;
        std::memcpy(key_target + pos * KW, key_source + i * KW, KW);
        if constexpr (VW > 0) {
            std::memcpy(value_target + pos * VW, value_source + i * VW, VW);
        } else {
            (void)value_target;
            (void)value_source;
        }
    }
}

// Software write-combining buffer bounded to <= 32 KiB total (fits both P- and E-core L1D).
template<size_t KW, size_t VW>
void scatter_fixed_buffered(uint8_t* key_target, const uint8_t* key_source,
                            uint8_t* value_target, const uint8_t* value_source,
                            uint64_t* offsets, uint64_t begin, uint64_t end,
                            uint64_t digit, uint8_t flip) noexcept {
    constexpr size_t kElemBytes = KW + VW;
    constexpr unsigned kBufCap = (kElemBytes <= 4) ? 32u : ((kElemBytes <= 8) ? 16u : 8u);
    alignas(kLineAlign) uint8_t kbuf[256][kBufCap * KW];
    uint8_t fill[256]{};
    if constexpr (VW > 0) {
        alignas(kLineAlign) uint8_t vbuf[256][kBufCap * VW];
        for (uint64_t i = begin; i < end; ++i) {
            const uint8_t* ks = key_source + i * KW;
            const unsigned d = ks[digit] ^ flip;
            const unsigned slot = fill[d]++;
            std::memcpy(kbuf[d] + slot * KW, ks, KW);
            std::memcpy(vbuf[d] + slot * VW, value_source + i * VW, VW);
            if (slot + 1 == kBufCap) {
                const uint64_t pos = offsets[d];
                offsets[d] = pos + kBufCap;
                std::memcpy(key_target + pos * KW, kbuf[d], kBufCap * KW);
                std::memcpy(value_target + pos * VW, vbuf[d], kBufCap * VW);
                fill[d] = 0;
            }
        }
        for (unsigned d = 0; d < 256; ++d) {
            const unsigned n = fill[d];
            if (n) {
                const uint64_t pos = offsets[d];
                offsets[d] = pos + n;
                std::memcpy(key_target + pos * KW, kbuf[d], n * KW);
                std::memcpy(value_target + pos * VW, vbuf[d], n * VW);
            }
        }
    } else {
        (void)value_target;
        (void)value_source;
        for (uint64_t i = begin; i < end; ++i) {
            const uint8_t* ks = key_source + i * KW;
            const unsigned d = ks[digit] ^ flip;
            const unsigned slot = fill[d]++;
            std::memcpy(kbuf[d] + slot * KW, ks, KW);
            if (slot + 1 == kBufCap) {
                const uint64_t pos = offsets[d];
                offsets[d] = pos + kBufCap;
                std::memcpy(key_target + pos * KW, kbuf[d], kBufCap * KW);
                fill[d] = 0;
            }
        }
        for (unsigned d = 0; d < 256; ++d) {
            const unsigned n = fill[d];
            if (n) {
                const uint64_t pos = offsets[d];
                offsets[d] = pos + n;
                std::memcpy(key_target + pos * KW, kbuf[d], n * KW);
            }
        }
    }
}

template<size_t KW, size_t VW>
void scatter_fixed(uint8_t* key_target, const uint8_t* key_source,
                   uint8_t* value_target, const uint8_t* value_source,
                   uint64_t* offsets, const uint64_t* counts, uint64_t begin, uint64_t end,
                   uint64_t digit, uint8_t flip) noexcept {
    if constexpr (KW + VW <= 16) {
        if (counts && (end - begin) >= 4096 &&
            (crowded_offsets(key_target, KW, offsets, counts) ||
             (VW > 0 && crowded_offsets(value_target, VW, offsets, counts)))) {
            scatter_fixed_buffered<KW, VW>(key_target, key_source, value_target, value_source,
                                           offsets, begin, end, digit, flip);
            return;
        }
    }
    scatter_fixed_direct<KW, VW>(key_target, key_source, value_target, value_source,
                                 offsets, begin, end, digit, flip);
}

template<size_t VW>
void scatter_by_key(uint8_t* key_target, const uint8_t* key_source, uint64_t key_width,
                    uint8_t* value_target, const uint8_t* value_source,
                    uint64_t* offsets, const uint64_t* counts, uint64_t begin, uint64_t end,
                    uint64_t digit, uint8_t flip) noexcept {
    switch (key_width) {
    case 1: scatter_fixed<1, VW>(key_target, key_source, value_target, value_source, offsets, counts, begin, end, digit, flip); return;
    case 2: scatter_fixed<2, VW>(key_target, key_source, value_target, value_source, offsets, counts, begin, end, digit, flip); return;
    case 4: scatter_fixed<4, VW>(key_target, key_source, value_target, value_source, offsets, counts, begin, end, digit, flip); return;
    case 8: scatter_fixed<8, VW>(key_target, key_source, value_target, value_source, offsets, counts, begin, end, digit, flip); return;
    case 16: scatter_fixed<16, VW>(key_target, key_source, value_target, value_source, offsets, counts, begin, end, digit, flip); return;
    default: {
        const size_t kw = static_cast<size_t>(key_width);
        for (uint64_t i = begin; i < end; ++i) {
            const uint64_t pos = offsets[key_source[i * key_width + digit] ^ flip]++;
            std::memcpy(key_target + pos * key_width, key_source + i * key_width, kw);
            if constexpr (VW > 0) {
                std::memcpy(value_target + pos * VW, value_source + i * VW, VW);
            } else {
                (void)value_target;
                (void)value_source;
            }
        }
    }
    }
}

void scatter_range(uint8_t* key_target, const uint8_t* key_source, uint64_t key_width,
                   uint8_t* value_target, const uint8_t* value_source, uint64_t value_width,
                   uint64_t* offsets, const uint64_t* counts, uint64_t begin, uint64_t end,
                   uint64_t digit, uint8_t flip) noexcept {
    switch (value_width) {
    case 0: scatter_by_key<0>(key_target, key_source, key_width, value_target, value_source, offsets, counts, begin, end, digit, flip); return;
    case 4: scatter_by_key<4>(key_target, key_source, key_width, value_target, value_source, offsets, counts, begin, end, digit, flip); return;
    case 8: scatter_by_key<8>(key_target, key_source, key_width, value_target, value_source, offsets, counts, begin, end, digit, flip); return;
    case 16: scatter_by_key<16>(key_target, key_source, key_width, value_target, value_source, offsets, counts, begin, end, digit, flip); return;
    default: {
        const size_t kw = static_cast<size_t>(key_width);
        const size_t vw = static_cast<size_t>(value_width);
        for (uint64_t i = begin; i < end; ++i) {
            const uint64_t pos = offsets[key_source[i * key_width + digit] ^ flip]++;
            std::memcpy(key_target + pos * key_width, key_source + i * key_width, kw);
            std::memcpy(value_target + pos * value_width, value_source + i * value_width, vw);
        }
    }
    }
}

void copy_records(uint8_t* kd, const uint8_t* ks, uint64_t kw,
                  uint8_t* vd, const uint8_t* vs, uint64_t vw, uint64_t count) noexcept {
    if (!count) return;
    std::memcpy(kd, ks, static_cast<size_t>(count * kw));
    if (vw != 0) std::memcpy(vd, vs, static_cast<size_t>(count * vw));
}

void copy_records_parallel(uint8_t* kd, const uint8_t* ks, uint64_t kw,
                           uint8_t* vd, const uint8_t* vs, uint64_t vw, uint64_t count) {
    if (!count) return;
    parallel::parallel_for(count, 16384, [&](unsigned, uint64_t b, uint64_t e) {
        const uint64_t n = e - b;
        std::memcpy(kd + b * kw, ks + b * kw, static_cast<size_t>(n * kw));
        if (vw != 0) std::memcpy(vd + b * vw, vs + b * vw, static_cast<size_t>(n * vw));
    });
}

template<class K, class V>
void insertion_sort_kv(uint8_t* keys, uint8_t* values, uint64_t digits, uint64_t count, uint8_t flip) noexcept {
    const uint64_t flip_mask = uint64_t{flip} * 0x0101010101010101ull;
    const uint64_t digit_mask = digits >= 8 ? ~uint64_t{0} : ((uint64_t{1} << (digits * 8)) - 1);
    auto norm = [flip_mask, digit_mask](K raw) noexcept -> uint64_t {
        return (static_cast<uint64_t>(raw) ^ flip_mask) & digit_mask;
    };
    for (uint64_t i = 1; i < count; ++i) {
        K cur_k;
        std::memcpy(&cur_k, keys + i * sizeof(K), sizeof(K));
        const uint64_t cur_norm = norm(cur_k);
        K prev_k;
        std::memcpy(&prev_k, keys + (i - 1) * sizeof(K), sizeof(K));
        if (!(cur_norm < norm(prev_k))) continue;
        std::conditional_t<std::is_void_v<V>, uint8_t, V> cur_v{};
        if constexpr (!std::is_void_v<V>)
            std::memcpy(&cur_v, values + i * sizeof(V), sizeof(V));
        uint64_t j = i;
        while (j > 0) {
            std::memcpy(&prev_k, keys + (j - 1) * sizeof(K), sizeof(K));
            if (!(cur_norm < norm(prev_k))) break;
            std::memcpy(keys + j * sizeof(K), &prev_k, sizeof(K));
            if constexpr (!std::is_void_v<V>) {
                std::memcpy(values + j * sizeof(V), values + (j - 1) * sizeof(V), sizeof(V));
            }
            --j;
        }
        std::memcpy(keys + j * sizeof(K), &cur_k, sizeof(K));
        if constexpr (!std::is_void_v<V>)
            std::memcpy(values + j * sizeof(V), &cur_v, sizeof(V));
    }
}

bool try_insertion_sort(uint8_t* keys, uint64_t key_width, uint64_t digits,
                        uint8_t* values, uint64_t value_width, uint64_t count, uint8_t flip) noexcept {
    if (count > 32 || digits > key_width) return false;
    if (key_width == 4) {
        if (value_width == 0) { insertion_sort_kv<uint32_t, void>(keys, values, digits, count, flip); return true; }
        if (value_width == 4) { insertion_sort_kv<uint32_t, uint32_t>(keys, values, digits, count, flip); return true; }
        if (value_width == 8) { insertion_sort_kv<uint32_t, uint64_t>(keys, values, digits, count, flip); return true; }
    } else if (key_width == 8) {
        if (value_width == 0) { insertion_sort_kv<uint64_t, void>(keys, values, digits, count, flip); return true; }
        if (value_width == 4) { insertion_sort_kv<uint64_t, uint32_t>(keys, values, digits, count, flip); return true; }
        if (value_width == 8) { insertion_sort_kv<uint64_t, uint64_t>(keys, values, digits, count, flip); return true; }
    }
    return false;
}

template<size_t KW, size_t VW>
void lsd4_small_fixed(uint8_t* key_in, uint8_t* key_buf, uint64_t digits,
                      uint8_t* val_in, uint8_t* val_buf, uint32_t count,
                      uint8_t flip, bool want_in_buf) noexcept {
    const uint64_t nibbles = digits * 2;
    uint16_t nhist[16][16];
    std::memset(nhist, 0, static_cast<size_t>(nibbles * 16 * sizeof(uint16_t)));
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t* k = key_in + uint64_t(i) * KW;
        for (uint64_t d = 0; d < digits; ++d) {
            const uint8_t b = k[d] ^ flip;
            ++nhist[d * 2][b & 0xFu];
            ++nhist[d * 2 + 1][b >> 4];
        }
    }
    uint8_t *ks = key_in, *kt = key_buf;
    uint8_t *vs = val_in, *vt = val_buf;
    for (uint64_t nb = 0; nb < nibbles; ++nb) {
        const uint64_t d = nb >> 1;
        const unsigned hi = static_cast<unsigned>(nb & 1);
        uint16_t* h = nhist[nb];
        const unsigned first_n = hi ? ((ks[d] ^ flip) >> 4) : ((ks[d] ^ flip) & 0xFu);
        if (h[first_n] == count) continue;
        uint16_t r = 0;
        for (unsigned b = 0; b < 16; ++b) {
            const uint16_t c = h[b];
            h[b] = r;
            r = static_cast<uint16_t>(r + c);
        }
        if (hi) {
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t pos = h[(ks[uint64_t(i) * KW + d] ^ flip) >> 4]++;
                std::memcpy(kt + uint64_t(pos) * KW, ks + uint64_t(i) * KW, KW);
                if constexpr (VW > 0) std::memcpy(vt + uint64_t(pos) * VW, vs + uint64_t(i) * VW, VW);
            }
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t pos = h[(ks[uint64_t(i) * KW + d] ^ flip) & 0xFu]++;
                std::memcpy(kt + uint64_t(pos) * KW, ks + uint64_t(i) * KW, KW);
                if constexpr (VW > 0) std::memcpy(vt + uint64_t(pos) * VW, vs + uint64_t(i) * VW, VW);
            }
        }
        std::swap(ks, kt);
        std::swap(vs, vt);
    }
    uint8_t* want_k = want_in_buf ? key_buf : key_in;
    uint8_t* want_v = want_in_buf ? val_buf : val_in;
    if (ks != want_k) copy_records(want_k, ks, KW, want_v, vs, VW, count);
}

// Serial stable LSD radix sort. Input begins in (key_in, val_in).
// When want_in_buf is true, final sorted records are placed in (key_buf, val_buf);
// otherwise they are placed in (key_in, val_in).
void lsd_sort_serial(uint8_t* key_in, uint8_t* key_buf, uint64_t key_width, uint64_t digits,
                     uint8_t* val_in, uint8_t* val_buf, uint64_t value_width, uint64_t count,
                     uint8_t flip, bool want_in_buf) {
    if (count < 2 || !digits) {
        if (want_in_buf && count) copy_records(key_buf, key_in, key_width, val_buf, val_in, value_width, count);
        return;
    }
    if (count <= 32) {
        uint8_t* dst_k = want_in_buf ? key_buf : key_in;
        uint8_t* dst_v = want_in_buf ? val_buf : val_in;
        if (want_in_buf) copy_records(key_buf, key_in, key_width, val_buf, val_in, value_width, count);
        if (try_insertion_sort(dst_k, key_width, digits, dst_v, value_width, count, flip)) return;
        if (want_in_buf) {
            std::swap(key_in, key_buf);
            std::swap(val_in, val_buf);
            want_in_buf = false;
        }
    }
    if (count <= 1024 && digits <= 2) {
        const auto n = static_cast<uint32_t>(count);
        if (key_width == 4 && value_width == 0) { lsd4_small_fixed<4, 0>(key_in, key_buf, digits, val_in, val_buf, n, flip, want_in_buf); return; }
        if (key_width == 4 && value_width == 4) { lsd4_small_fixed<4, 4>(key_in, key_buf, digits, val_in, val_buf, n, flip, want_in_buf); return; }
        if (key_width == 4 && value_width == 8) { lsd4_small_fixed<4, 8>(key_in, key_buf, digits, val_in, val_buf, n, flip, want_in_buf); return; }
        if (key_width == 8 && value_width == 0) { lsd4_small_fixed<8, 0>(key_in, key_buf, digits, val_in, val_buf, n, flip, want_in_buf); return; }
        if (key_width == 8 && value_width == 4) { lsd4_small_fixed<8, 4>(key_in, key_buf, digits, val_in, val_buf, n, flip, want_in_buf); return; }
        if (key_width == 8 && value_width == 8) { lsd4_small_fixed<8, 8>(key_in, key_buf, digits, val_in, val_buf, n, flip, want_in_buf); return; }
    }

    uint64_t stack_counts[8][256];
    std::vector<std::array<uint64_t, 256>> heap_counts;
    auto hist_of = [&](uint64_t d) noexcept -> uint64_t* {
        return digits <= 8 ? stack_counts[d] : heap_counts[static_cast<size_t>(d)].data();
    };
    if (digits <= 8) {
        std::memset(stack_counts, 0, static_cast<size_t>(digits * 256 * sizeof(uint64_t)));
    } else {
        heap_counts.resize(static_cast<size_t>(digits));
        for (auto& h : heap_counts) h.fill(0);
    }

    if (digits == 1) {
        histogram_range(key_in, key_width, hist_of(0), 0, count, 0, flip);
    } else {
        for (uint64_t r = 0; r < count; ++r) {
            const uint8_t* k = key_in + r * key_width;
            for (uint64_t d = 0; d < digits; ++d) ++hist_of(d)[k[d] ^ flip];
        }
    }

    uint8_t *key_source = key_in, *key_target = key_buf;
    uint8_t *val_source = val_in, *val_target = val_buf;
    for (uint64_t d = 0; d < digits; ++d) {
        uint64_t* offsets = hist_of(d);
        if (offsets[key_source[d] ^ flip] == count) continue;
        uint64_t sizes[256];
        uint64_t running = 0;
        for (unsigned b = 0; b < 256; ++b) {
            sizes[b] = offsets[b];
            offsets[b] = running;
            running += sizes[b];
        }
        scatter_range(key_target, key_source, key_width, val_target, val_source, value_width,
                      offsets, count >= 4096 ? sizes : nullptr, 0, count, d, flip);
        std::swap(key_source, key_target);
        std::swap(val_source, val_target);
    }
    uint8_t* want_k = want_in_buf ? key_buf : key_in;
    uint8_t* want_v = want_in_buf ? val_buf : val_in;
    if (key_source != want_k)
        copy_records(want_k, key_source, key_width, want_v, val_source, value_width, count);
}

// Serial cache-blocked MSD -> in-L1D LSD sort for one bucket.
void sort_bucket_serial(uint8_t* key_in, uint8_t* key_buf, uint64_t key_width, uint64_t digits,
                        uint8_t* val_in, uint8_t* val_buf, uint64_t value_width, uint64_t count,
                        uint8_t flip, bool want_in_buf) {
    if (count < 2 || !digits) {
        if (want_in_buf && count) copy_records(key_buf, key_in, key_width, val_buf, val_in, value_width, count);
        return;
    }
    if (count < 131072 || digits < 2) {
        lsd_sort_serial(key_in, key_buf, key_width, digits, val_in, val_buf, value_width, count, flip, want_in_buf);
        return;
    }
    // Find highest non-trivial byte to split into 256 L1D-hot sub-buckets.
    uint64_t msd = digits;
    uint64_t sizes[256];
    while (msd-- > 0) {
        std::memset(sizes, 0, sizeof(sizes));
        histogram_range(key_in, key_width, sizes, 0, count, msd, flip);
        if (sizes[key_in[msd] ^ flip] != count) break;
        if (msd == 0) {
            // All records identical across [0, digits).
            if (want_in_buf) copy_records(key_buf, key_in, key_width, val_buf, val_in, value_width, count);
            return;
        }
    }
    uint64_t starts[256], offsets[256];
    uint64_t running = 0;
    for (unsigned b = 0; b < 256; ++b) {
        starts[b] = running;
        offsets[b] = running;
        running += sizes[b];
    }
    scatter_range(key_buf, key_in, key_width, val_buf, val_in, value_width,
                  offsets, sizes, 0, count, msd, flip);
    if (msd == 0) {
        if (!want_in_buf) copy_records(key_in, key_buf, key_width, val_in, val_buf, value_width, count);
        return;
    }
    // Each sub-bucket is now in (key_buf, val_buf) and needs `msd` lower digits sorted.
    const bool sub_want_in_buf = !want_in_buf;
    for (unsigned b = 0; b < 256; ++b) {
        const uint64_t sc = sizes[b];
        if (!sc) continue;
        const uint64_t off = starts[b];
        uint8_t* sk_in = key_buf + off * key_width;
        uint8_t* sk_buf = key_in + off * key_width;
        uint8_t* sv_in = value_width ? val_buf + off * value_width : nullptr;
        uint8_t* sv_buf = value_width ? val_in + off * value_width : nullptr;
        lsd_sort_serial(sk_in, sk_buf, key_width, msd, sv_in, sv_buf, value_width, sc, flip, sub_want_in_buf);
    }
}

void lsd_sort_parallel(uint8_t* key_in, uint8_t* key_buf, uint64_t key_width, uint64_t digits,
                       uint8_t* val_in, uint8_t* val_buf, uint64_t value_width, uint64_t count,
                       uint8_t flip, bool want_in_buf, unsigned lanes) {
    const uint64_t piece_len = std::max<uint64_t>(8192, (count + kMaxPieces - 1) / kMaxPieces);
    const unsigned pieces = static_cast<unsigned>((count + piece_len - 1) / piece_len);
    std::vector<std::array<uint64_t, 256>> piece_counts(pieces);
    std::vector<std::array<uint64_t, 256>> piece_offs(pieces);

    uint8_t *key_source = key_in, *key_target = key_buf;
    uint8_t *val_source = val_in, *val_target = val_buf;
    for (uint64_t pass = 0; pass < digits; ++pass) {
        std::atomic<unsigned> next_p{0};
        parallel::run_lanes(lanes, [&](unsigned) {
            for (;;) {
                const unsigned p = next_p.fetch_add(1, std::memory_order_relaxed);
                if (p >= pieces) break;
                const uint64_t b = uint64_t(p) * piece_len;
                const uint64_t e = std::min<uint64_t>(count, b + piece_len);
                uint64_t* h = piece_counts[p].data();
                std::memset(h, 0, 256 * sizeof(uint64_t));
                histogram_range(key_source, key_width, h, b, e, pass, flip);
            }
        });
        uint64_t total[256]{};
        for (unsigned p = 0; p < pieces; ++p)
            for (unsigned d = 0; d < 256; ++d) total[d] += piece_counts[p][d];
        if (total[key_source[pass] ^ flip] == count) continue;
        uint64_t running = 0;
        for (unsigned d = 0; d < 256; ++d) {
            for (unsigned p = 0; p < pieces; ++p) {
                piece_offs[p][d] = running;
                running += piece_counts[p][d];
            }
        }
        next_p.store(0, std::memory_order_relaxed);
        parallel::run_lanes(lanes, [&](unsigned) {
            for (;;) {
                const unsigned p = next_p.fetch_add(1, std::memory_order_relaxed);
                if (p >= pieces) break;
                const uint64_t b = uint64_t(p) * piece_len;
                const uint64_t e = std::min<uint64_t>(count, b + piece_len);
                scatter_range(key_target, key_source, key_width, val_target, val_source, value_width,
                              piece_offs[p].data(), piece_counts[p].data(), b, e, pass, flip);
            }
        });
        std::swap(key_source, key_target);
        std::swap(val_source, val_target);
    }
    uint8_t* want_k = want_in_buf ? key_buf : key_in;
    uint8_t* want_v = want_in_buf ? val_buf : val_in;
    if (key_source != want_k)
        copy_records_parallel(want_k, key_source, key_width, want_v, val_source, value_width, count);
}

void msd_sort_parallel(uint8_t* key_in, uint8_t* key_buf, uint64_t key_width, uint64_t digits,
                       uint8_t* val_in, uint8_t* val_buf, uint64_t value_width, uint64_t count,
                       uint8_t flip, bool want_in_buf, unsigned depth) {
    if (count < 2 || !digits) {
        if (want_in_buf && count) copy_records(key_buf, key_in, key_width, val_buf, val_in, value_width, count);
        return;
    }
    const unsigned lanes = count >= kParallelRadixThreshold
        ? parallel::choose_lanes(count, kRadixMinItemsPerLane)
        : 1u;
    if (lanes <= 1u) {
        sort_bucket_serial(key_in, key_buf, key_width, digits, val_in, val_buf, value_width, count, flip, want_in_buf);
        return;
    }
    if (digits > 64 || depth >= 4) {
        lsd_sort_parallel(key_in, key_buf, key_width, digits, val_in, val_buf, value_width, count, flip, want_in_buf, lanes);
        return;
    }

    // Strided sample to predict the highest non-trivial byte without wasting passes on leading zeros.
    uint64_t sample_diff = 0;
    const uint64_t step = std::max<uint64_t>(1, count / 1024);
    for (uint64_t r = step; r < count; r += step) {
        const uint8_t* k = key_in + r * key_width;
        for (uint64_t d = 0; d < digits; ++d) {
            if (k[d] != key_in[d]) sample_diff |= uint64_t{1} << d;
        }
    }
    const uint64_t cand = sample_diff ? static_cast<uint64_t>(63 - std::countl_zero(sample_diff)) : digits;

    const uint64_t piece_len = std::max<uint64_t>(8192, (count + kMaxPieces - 1) / kMaxPieces);
    const unsigned pieces = static_cast<unsigned>((count + piece_len - 1) / piece_len);
    std::vector<std::array<uint64_t, 256>> piece_counts(pieces);
    std::vector<std::array<uint64_t, 256>> piece_offs(pieces);

    std::atomic<uint64_t> global_diff{0};
    std::atomic<unsigned> next_p{0};
    const uint64_t first_mask = digits == 64 ? ~uint64_t{0} : ((uint64_t{1} << digits) - 1);
    const uint64_t above_cand_mask = cand + 1 < digits ? (first_mask & ~((uint64_t{1} << (cand + 1)) - 1)) : 0;

    parallel::run_lanes(lanes, [&](unsigned) {
        uint64_t local_diff = 0;
        for (;;) {
            const unsigned p = next_p.fetch_add(1, std::memory_order_relaxed);
            if (p >= pieces) break;
            const uint64_t b = uint64_t(p) * piece_len;
            const uint64_t e = std::min<uint64_t>(count, b + piece_len);
            if (cand < digits) {
                uint64_t* h = piece_counts[p].data();
                std::memset(h, 0, 256 * sizeof(uint64_t));
                histogram_range(key_in, key_width, h, b, e, cand, flip);
                if (above_cand_mask != 0) {
                    if (key_width == 8) {
                        uint64_t k0;
                        std::memcpy(&k0, key_in, 8);
                        uint64_t xdiff = 0;
                        for (uint64_t i = b; i < e; ++i) {
                            uint64_t ki;
                            std::memcpy(&ki, key_in + i * 8, 8);
                            xdiff |= ki ^ k0;
                        }
                        for (uint64_t d = cand + 1; d < digits; ++d)
                            if ((xdiff >> (d * 8)) & 0xFFu) local_diff |= uint64_t{1} << d;
                    } else if (key_width == 4) {
                        uint32_t k0;
                        std::memcpy(&k0, key_in, 4);
                        uint32_t xdiff = 0;
                        for (uint64_t i = b; i < e; ++i) {
                            uint32_t ki;
                            std::memcpy(&ki, key_in + i * 4, 4);
                            xdiff |= ki ^ k0;
                        }
                        for (uint64_t d = cand + 1; d < digits; ++d)
                            if ((xdiff >> (d * 8)) & 0xFFu) local_diff |= uint64_t{1} << d;
                    } else {
                        for (uint64_t i = b; i < e; ++i) {
                            const uint8_t* ki = key_in + i * key_width;
                            for (uint64_t d = cand + 1; d < digits; ++d)
                                if (ki[d] != key_in[d]) local_diff |= uint64_t{1} << d;
                        }
                    }
                }
            } else {
                for (uint64_t i = b; i < e; ++i) {
                    const uint8_t* ki = key_in + i * key_width;
                    for (uint64_t d = 0; d < digits; ++d)
                        if (ki[d] != key_in[d]) local_diff |= uint64_t{1} << d;
                }
            }
        }
        if (local_diff) global_diff.fetch_or(local_diff, std::memory_order_relaxed);
    });

    const uint64_t extra_diff = global_diff.load(std::memory_order_relaxed);
    uint64_t msd = cand;
    bool need_rehist = false;
    if (cand == digits) {
        if (extra_diff == 0) {
            if (want_in_buf) copy_records_parallel(key_buf, key_in, key_width, val_buf, val_in, value_width, count);
            return;
        }
        msd = static_cast<uint64_t>(63 - std::countl_zero(extra_diff));
        need_rehist = true;
    } else if (extra_diff != 0) {
        msd = static_cast<uint64_t>(63 - std::countl_zero(extra_diff));
        need_rehist = true;
    }

    if (need_rehist) {
        next_p.store(0, std::memory_order_relaxed);
        parallel::run_lanes(lanes, [&](unsigned) {
            for (;;) {
                const unsigned p = next_p.fetch_add(1, std::memory_order_relaxed);
                if (p >= pieces) break;
                const uint64_t b = uint64_t(p) * piece_len;
                const uint64_t e = std::min<uint64_t>(count, b + piece_len);
                uint64_t* h = piece_counts[p].data();
                std::memset(h, 0, 256 * sizeof(uint64_t));
                histogram_range(key_in, key_width, h, b, e, msd, flip);
            }
        });
    }

    uint64_t bucket_sizes[256]{};
    uint64_t bucket_starts[256]{};
    uint64_t running = 0;
    for (unsigned d = 0; d < 256; ++d) {
        bucket_starts[d] = running;
        uint64_t sz = 0;
        for (unsigned p = 0; p < pieces; ++p) {
            piece_offs[p][d] = running;
            const uint64_t c = piece_counts[p][d];
            running += c;
            sz += c;
        }
        bucket_sizes[d] = sz;
    }
    if (bucket_sizes[key_in[msd] ^ flip] == count) {
        // Rare race-free guard: if chosen digit is trivial, sort lower digits directly.
        if (msd == 0) {
            if (want_in_buf) copy_records_parallel(key_buf, key_in, key_width, val_buf, val_in, value_width, count);
            return;
        }
        msd_sort_parallel(key_in, key_buf, key_width, msd, val_in, val_buf, value_width, count, flip, want_in_buf, depth + 1);
        return;
    }

    // Dynamic parallel scatter into 256 buckets in (key_buf, val_buf).
    next_p.store(0, std::memory_order_relaxed);
    parallel::run_lanes(lanes, [&](unsigned) {
        for (;;) {
            const unsigned p = next_p.fetch_add(1, std::memory_order_relaxed);
            if (p >= pieces) break;
            const uint64_t b = uint64_t(p) * piece_len;
            const uint64_t e = std::min<uint64_t>(count, b + piece_len);
            scatter_range(key_buf, key_in, key_width, val_buf, val_in, value_width,
                          piece_offs[p].data(), piece_counts[p].data(), b, e, msd, flip);
        }
    });

    if (msd == 0) {
        if (!want_in_buf) copy_records_parallel(key_in, key_buf, key_width, val_in, val_buf, value_width, count);
        return;
    }

    const uint64_t skew_cap = std::max<uint64_t>(count / 4, 262144);
    unsigned normal_buckets[256];
    unsigned num_normal = 0;
    unsigned large_buckets[8];
    unsigned num_large = 0;
    for (unsigned b = 0; b < 256; ++b) {
        if (bucket_sizes[b] == 0) continue;
        if (bucket_sizes[b] > skew_cap) large_buckets[num_large++] = b;
        else normal_buckets[num_normal++] = b;
    }

    const bool sub_want_in_buf = !want_in_buf;
    if (num_normal > 0) {
        std::atomic<unsigned> next_b{0};
        parallel::run_lanes(std::min(lanes, num_normal), [&](unsigned) {
            for (;;) {
                const unsigned idx = next_b.fetch_add(1, std::memory_order_relaxed);
                if (idx >= num_normal) break;
                const unsigned b = normal_buckets[idx];
                const uint64_t off = bucket_starts[b];
                const uint64_t sc = bucket_sizes[b];
                sort_bucket_serial(key_buf + off * key_width, key_in + off * key_width, key_width, msd,
                                   value_width ? val_buf + off * value_width : nullptr,
                                   value_width ? val_in + off * value_width : nullptr,
                                   value_width, sc, flip, sub_want_in_buf);
            }
        });
    }
    for (unsigned i = 0; i < num_large; ++i) {
        const unsigned b = large_buckets[i];
        const uint64_t off = bucket_starts[b];
        const uint64_t sc = bucket_sizes[b];
        msd_sort_parallel(key_buf + off * key_width, key_in + off * key_width, key_width, msd,
                          value_width ? val_buf + off * value_width : nullptr,
                          value_width ? val_in + off * value_width : nullptr,
                          value_width, sc, flip, sub_want_in_buf, depth + 1);
    }
}

} // namespace

void radix_sort(uint8_t* keys, uint8_t* key_scratch, uint64_t key_width, uint64_t digits,
                uint8_t* values, uint8_t* value_scratch, uint64_t value_width, uint64_t count, uint8_t flip) {
    if (count < 2 || !digits) return;
    msd_sort_parallel(keys, key_scratch, key_width, digits, values, value_scratch, value_width, count, flip, false, 0);
}
} // namespace ma::detail::cpu
