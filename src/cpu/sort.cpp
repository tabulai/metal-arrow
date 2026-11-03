#include "ma/detail/sort.hpp"

#include <array>

namespace ma::detail::cpu {
void radix_sort(uint8_t* keys, uint8_t* key_scratch, uint64_t key_width, uint64_t digits,
                uint8_t* values, uint8_t* value_scratch, uint64_t value_width, uint64_t count, uint8_t flip) {
    if (count < 2 || !digits) return;
    // Digit populations do not depend on record order, so one read pass serves
    // every digit. digits <= key_width bounds this control allocation.
    std::vector<std::array<uint64_t, 256>> counts(static_cast<size_t>(digits));
    for (auto& histogram : counts) histogram.fill(0);
    for (uint64_t record = 0; record < count; ++record) {
        const uint8_t* key = keys + record * key_width;
        for (uint64_t digit = 0; digit < digits; ++digit) ++counts[static_cast<size_t>(digit)][key[digit] ^ flip];
    }
    uint8_t *key_source = keys, *key_target = key_scratch;
    uint8_t *value_source = values, *value_target = value_scratch;
    for (uint64_t digit = 0; digit < digits; ++digit) {
        auto& offsets = counts[static_cast<size_t>(digit)];
        if (offsets[key_source[digit] ^ flip] == count) continue; // every record shares this digit
        uint64_t running = 0;
        for (auto& bucket : offsets) running += std::exchange(bucket, running);
        // Scatter in current order: equal digits keep their relative order.
        for (uint64_t record = 0; record < count; ++record) {
            const uint64_t position = offsets[key_source[record * key_width + digit] ^ flip]++;
            std::memcpy(key_target + position * key_width, key_source + record * key_width,
                        static_cast<size_t>(key_width));
            std::memcpy(value_target + position * value_width, value_source + record * value_width,
                        static_cast<size_t>(value_width));
        }
        std::swap(key_source, key_target);
        std::swap(value_source, value_target);
    }
    if (key_source != keys) {
        std::memcpy(keys, key_source, static_cast<size_t>(count * key_width));
        std::memcpy(values, value_source, static_cast<size_t>(count * value_width));
    }
}
} // namespace ma::detail::cpu
