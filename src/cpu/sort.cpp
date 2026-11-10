#include "ma/detail/sort.hpp"

#include <array>

namespace ma::detail::cpu {
namespace {

constexpr uint64_t kParallelRadixThreshold = 16384;
constexpr uint64_t kRadixMinItemsPerLane = 8192;

template<size_t KW>
void histogram_fixed(const uint8_t* key_source, uint64_t* hist, uint64_t begin, uint64_t end,
                     uint64_t digit, uint8_t flip) noexcept {
    for (uint64_t i = begin; i < end; ++i) {
        ++hist[key_source[i * KW + digit] ^ flip];
    }
}

void histogram_range(const uint8_t* key_source, uint64_t key_width, uint64_t* hist,
                     uint64_t begin, uint64_t end, uint64_t digit, uint8_t flip) noexcept {
    switch (key_width) {
    case 1: histogram_fixed<1>(key_source, hist, begin, end, digit, flip); return;
    case 2: histogram_fixed<2>(key_source, hist, begin, end, digit, flip); return;
    case 4: histogram_fixed<4>(key_source, hist, begin, end, digit, flip); return;
    case 8: histogram_fixed<8>(key_source, hist, begin, end, digit, flip); return;
    case 16: histogram_fixed<16>(key_source, hist, begin, end, digit, flip); return;
    default:
        for (uint64_t i = begin; i < end; ++i) {
            ++hist[key_source[i * key_width + digit] ^ flip];
        }
    }
}

template<size_t KW, size_t VW>
void scatter_fixed(uint8_t* key_target, const uint8_t* key_source,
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

template<size_t VW>
void scatter_by_key(uint8_t* key_target, const uint8_t* key_source, uint64_t key_width,
                    uint8_t* value_target, const uint8_t* value_source,
                    uint64_t* offsets, uint64_t begin, uint64_t end,
                    uint64_t digit, uint8_t flip) noexcept {
    switch (key_width) {
    case 1: scatter_fixed<1, VW>(key_target, key_source, value_target, value_source, offsets, begin, end, digit, flip); return;
    case 2: scatter_fixed<2, VW>(key_target, key_source, value_target, value_source, offsets, begin, end, digit, flip); return;
    case 4: scatter_fixed<4, VW>(key_target, key_source, value_target, value_source, offsets, begin, end, digit, flip); return;
    case 8: scatter_fixed<8, VW>(key_target, key_source, value_target, value_source, offsets, begin, end, digit, flip); return;
    case 16: scatter_fixed<16, VW>(key_target, key_source, value_target, value_source, offsets, begin, end, digit, flip); return;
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
                   uint64_t* offsets, uint64_t begin, uint64_t end,
                   uint64_t digit, uint8_t flip) noexcept {
    switch (value_width) {
    case 0: scatter_by_key<0>(key_target, key_source, key_width, value_target, value_source, offsets, begin, end, digit, flip); return;
    case 4: scatter_by_key<4>(key_target, key_source, key_width, value_target, value_source, offsets, begin, end, digit, flip); return;
    case 8: scatter_by_key<8>(key_target, key_source, key_width, value_target, value_source, offsets, begin, end, digit, flip); return;
    case 16: scatter_by_key<16>(key_target, key_source, key_width, value_target, value_source, offsets, begin, end, digit, flip); return;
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

} // namespace

void radix_sort(uint8_t* keys, uint8_t* key_scratch, uint64_t key_width, uint64_t digits,
                uint8_t* values, uint8_t* value_scratch, uint64_t value_width, uint64_t count, uint8_t flip) {
    if (count < 2 || !digits) return;

    const unsigned lanes = count >= kParallelRadixThreshold
        ? parallel::choose_lanes(count, kRadixMinItemsPerLane)
        : 1u;

    if (lanes <= 1u) {
        // Digit populations do not depend on record order, so one read pass serves
        // every digit. digits <= key_width bounds this control allocation.
        std::vector<std::array<uint64_t, 256>> counts(static_cast<size_t>(digits));
        for (auto& histogram : counts) histogram.fill(0);
        for (uint64_t record = 0; record < count; ++record) {
            const uint8_t* key = keys + record * key_width;
            for (uint64_t digit = 0; digit < digits; ++digit) {
                ++counts[static_cast<size_t>(digit)][key[digit] ^ flip];
            }
        }
        uint8_t *key_source = keys, *key_target = key_scratch;
        uint8_t *value_source = values, *value_target = value_scratch;
        for (uint64_t digit = 0; digit < digits; ++digit) {
            auto& offsets = counts[static_cast<size_t>(digit)];
            if (offsets[key_source[digit] ^ flip] == count) continue; // every record shares this digit
            uint64_t running = 0;
            for (auto& bucket : offsets) running += std::exchange(bucket, running);
            // Scatter in current order: equal digits keep their relative order.
            scatter_range(key_target, key_source, key_width, value_target, value_source, value_width,
                          offsets.data(), 0, count, digit, flip);
            std::swap(key_source, key_target);
            std::swap(value_source, value_target);
        }
        if (key_source != keys) {
            std::memcpy(keys, key_source, static_cast<size_t>(count * key_width));
            if (value_width != 0) {
                std::memcpy(values, value_source, static_cast<size_t>(count * value_width));
            }
        }
        return;
    }

    std::array<uint64_t, parallel::max_lanes + 1> tile_bounds{};
    const uint64_t base_chunk = count / lanes;
    const uint64_t remainder = count % lanes;
    for (unsigned l = 0; l <= lanes; ++l) {
        tile_bounds[l] = base_chunk * l + std::min<uint64_t>(l, remainder);
    }

    alignas(64) uint64_t tile_counts[parallel::max_lanes][256];
    uint8_t *key_source = keys, *key_target = key_scratch;
    uint8_t *value_source = values, *value_target = value_scratch;

    for (uint64_t pass = 0; pass < digits; ++pass) {
        parallel::run_lanes(lanes, [&](unsigned l) {
            uint64_t* hist = tile_counts[l];
            std::memset(hist, 0, 256 * sizeof(uint64_t));
            const uint64_t b = tile_bounds[l];
            const uint64_t e = tile_bounds[l + 1];
            if (b < e) {
                histogram_range(key_source, key_width, hist, b, e, pass, flip);
            }
        });

        uint64_t total_counts[256]{};
        for (unsigned l = 0; l < lanes; ++l) {
            for (size_t d = 0; d < 256; ++d) {
                total_counts[d] += tile_counts[l][d];
            }
        }
        bool trivial = false;
        for (size_t d = 0; d < 256; ++d) {
            if (total_counts[d] == count) {
                trivial = true;
                break;
            }
        }
        if (trivial) continue;

        uint64_t bucket_base = 0;
        for (size_t d = 0; d < 256; ++d) {
            uint64_t lane_cursor = bucket_base;
            for (unsigned l = 0; l < lanes; ++l) {
                const uint64_t c = tile_counts[l][d];
                tile_counts[l][d] = lane_cursor;
                lane_cursor += c;
            }
            bucket_base = lane_cursor;
        }

        parallel::run_lanes(lanes, [&](unsigned l) {
            const uint64_t b = tile_bounds[l];
            const uint64_t e = tile_bounds[l + 1];
            if (b < e) {
                scatter_range(key_target, key_source, key_width, value_target, value_source, value_width,
                              tile_counts[l], b, e, pass, flip);
            }
        });

        std::swap(key_source, key_target);
        std::swap(value_source, value_target);
    }

    if (key_source != keys) {
        parallel::run_lanes(lanes, [&](unsigned l) {
            const uint64_t b = tile_bounds[l];
            const uint64_t e = tile_bounds[l + 1];
            if (b < e) {
                const uint64_t n = e - b;
                std::memcpy(keys + b * key_width, key_source + b * key_width,
                            static_cast<size_t>(n * key_width));
                if (value_width != 0) {
                    std::memcpy(values + b * value_width, value_source + b * value_width,
                                static_cast<size_t>(n * value_width));
                }
            }
        });
    }
}
} // namespace ma::detail::cpu
