#pragma once
#include "ma/detail/cpu.hpp"
#include "ma/detail/storage.hpp"

#include <bit>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

static_assert(std::endian::native == std::endian::little, "sort records assume a little-endian host");

namespace ma::detail {
// Host scratch whose exact size is charged to the context while it lives.
template<class T> class Scratch {
public:
    Scratch(ma_context* context, uint64_t count)
        : charge_(reserve(context, cpu::multiply(count, sizeof(T), "sort scratch size overflow"))),
          data_(static_cast<size_t>(count)) {}
    T* data() noexcept { return data_.data(); }
    const T* data() const noexcept { return data_.data(); }
    T& operator[](uint64_t index) noexcept { return data_[static_cast<size_t>(index)]; }
    const T& operator[](uint64_t index) const noexcept { return data_[static_cast<size_t>(index)]; }
private:
    Reservation charge_;
    std::vector<T> data_;
};

namespace cpu {
// Stable LSD radix sort of count records. Keys are key_width-byte little-endian
// unsigned integers compared on their low `digits` bytes; values (value_width
// bytes each) move with their keys. A digit shared by every record costs no
// scatter pass. Results end in keys/values; both scratch arrays are clobbered.
// flip 0xFF complements every digit: a stable descending sort.
void radix_sort(uint8_t* keys, uint8_t* key_scratch, uint64_t key_width, uint64_t digits,
                uint8_t* values, uint8_t* value_scratch, uint64_t value_width, uint64_t count,
                uint8_t flip = 0);

// Stable bottom-up merge sort of uint64 items under a strict weak order.
template<class Less> void stable_merge_sort(uint64_t* items, uint64_t* scratch, uint64_t count, Less&& less) {
    uint64_t* source = items;
    uint64_t* target = scratch;
    for (uint64_t width = 1; width < count; width *= 2) {
        for (uint64_t low = 0, high = 0; low < count; low = high) {
            const uint64_t middle = width < count - low ? low + width : count;
            high = width < count - middle ? middle + width : count;
            uint64_t left = low, right = middle, out = low;
            // Take from the right run only when strictly smaller: ties keep input order.
            while (left < middle && right < high)
                target[out++] = less(source[right], source[left]) ? source[right++] : source[left++];
            while (left < middle) target[out++] = source[left++];
            while (right < high) target[out++] = source[right++];
        }
        std::swap(source, target);
    }
    if (source != items) std::memcpy(items, source, static_cast<size_t>(count * sizeof(uint64_t)));
}
} // namespace cpu
} // namespace ma::detail
