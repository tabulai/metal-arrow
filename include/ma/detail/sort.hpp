#pragma once
#include "ma/detail/cpu.hpp"
#include "ma/detail/storage.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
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

// Host scratch charged to the context without redundant single-threaded zero
// initialization when parallel workers immediately overwrite every element.
template<class T> class UninitializedScratch {
public:
    UninitializedScratch(ma_context* context, uint64_t count)
        : charge_(reserve(context, cpu::multiply(count, sizeof(T), "sort scratch size overflow"))),
          data_(count ? std::make_unique_for_overwrite<T[]>(static_cast<size_t>(count)) : nullptr) {}
    T* data() noexcept { return data_.get(); }
    const T* data() const noexcept { return data_.get(); }
    T& operator[](uint64_t index) noexcept { return data_[static_cast<size_t>(index)]; }
    const T& operator[](uint64_t index) const noexcept { return data_[static_cast<size_t>(index)]; }
private:
    Reservation charge_;
    std::unique_ptr<T[]> data_;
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

template<class Less>
void stable_merge_sort_serial(uint64_t* items, uint64_t* scratch, uint64_t count, Less& less) {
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

template<class Less>
uint64_t merge_path_split(const uint64_t* left, uint64_t left_len, const uint64_t* right, uint64_t right_len,
                          uint64_t diag, Less& less) {
    uint64_t lo = diag > right_len ? diag - right_len : 0;
    uint64_t hi = std::min(diag, left_len);
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        const uint64_t r = diag - mid;
        if (!less(right[r - 1], left[mid])) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

template<class Less>
void parallel_stable_merge(const uint64_t* left, uint64_t left_len, const uint64_t* right, uint64_t right_len,
                           uint64_t* out, Less& less) {
    const uint64_t total = left_len + right_len;
    const unsigned lanes = parallel::choose_lanes(total, 8192);
    if (lanes <= 1u) {
        uint64_t i = 0, j = 0, k = 0;
        while (i < left_len && j < right_len)
            out[k++] = less(right[j], left[i]) ? right[j++] : left[i++];
        while (i < left_len) out[k++] = left[i++];
        while (j < right_len) out[k++] = right[j++];
        return;
    }
    parallel::run_lanes(lanes, [&](unsigned lane) {
        const uint64_t d0 = (uint64_t(lane) * total) / lanes;
        const uint64_t d1 = (uint64_t(lane + 1) * total) / lanes;
        if (d0 >= d1) return;
        uint64_t i0 = merge_path_split(left, left_len, right, right_len, d0, less);
        const uint64_t i1 = merge_path_split(left, left_len, right, right_len, d1, less);
        uint64_t j0 = d0 - i0;
        const uint64_t j1 = d1 - i1;
        uint64_t k = d0;
        while (i0 < i1 && j0 < j1)
            out[k++] = less(right[j0], left[i0]) ? right[j0++] : left[i0++];
        while (i0 < i1) out[k++] = left[i0++];
        while (j0 < j1) out[k++] = right[j0++];
    });
}

// Stable bottom-up merge sort of uint64 items under a strict weak order,
// parallelized across GCD lanes via Merge-Path partitioning on larger inputs.
template<class Less> void stable_merge_sort(uint64_t* items, uint64_t* scratch, uint64_t count, Less&& less) {
    const unsigned lanes = parallel::choose_lanes(count, 8192);
    if (lanes <= 1u) {
        stable_merge_sort_serial(items, scratch, count, less);
        return;
    }
    std::array<uint64_t, parallel::max_lanes + 1> bounds{};
    for (unsigned l = 0; l <= lanes; ++l) bounds[l] = (uint64_t(l) * count) / lanes;
    parallel::run_lanes(lanes, [&](unsigned lane) {
        const uint64_t b = bounds[lane], e = bounds[lane + 1];
        if (b < e) stable_merge_sort_serial(items + b, scratch + b, e - b, less);
    });
    uint64_t* source = items;
    uint64_t* target = scratch;
    for (unsigned step = 1; step < lanes; step *= 2) {
        for (unsigned start = 0; start < lanes; start += 2 * step) {
            const uint64_t low = bounds[start];
            const uint64_t mid = bounds[std::min(start + step, lanes)];
            const uint64_t high = bounds[std::min(start + 2 * step, lanes)];
            if (mid < high) {
                parallel_stable_merge(source + low, mid - low, source + mid, high - mid, target + low, less);
            } else if (low < high) {
                std::memcpy(target + low, source + low, static_cast<size_t>((high - low) * sizeof(uint64_t)));
            }
        }
        std::swap(source, target);
    }
    if (source != items) std::memcpy(items, source, static_cast<size_t>(count * sizeof(uint64_t)));
}
} // namespace cpu
} // namespace ma::detail
