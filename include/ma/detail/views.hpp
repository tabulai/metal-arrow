#pragma once
#include "ma/detail/cpu.hpp"
#include "ma/detail/storage.hpp"

#include <cstdint>
#include <cstring>

// Validation shared by the raw buffer primitives.
namespace ma::detail::cpu {
inline bool supported_width(uint32_t width) {
    return width == 1 || width == 2 || width == 4 || width == 8 || width == 16;
}
struct ValidatedView {
    const ma_fixed_width_view* description;
    ReadView values;
    ReadView validity;
    bool valid(uint64_t row) const {
        return description->validity == nullptr || bit(validity.data, description->validity_bit_offset + row);
    }
    const uint8_t* value(uint64_t row) const {
        return values.data + description->values_offset + row * description->byte_width;
    }
    // The first value's address; null for an empty view without values.
    const uint8_t* base() const { return values.data ? values.data + description->values_offset : nullptr; }
};
// Structure, version, width (indices: signed int64) and buffer ranges.
// When host_read is false (GPU route validation), checks buffer membership and
// logical bounds without waiting on in-flight GPU producers.
ValidatedView validate(ma_context*, const ma_fixed_width_view*, bool indices, bool host_read = true);
// validate() for views that must not carry validity; `role` is that message.
ValidatedView plain_view(ma_context*, const ma_fixed_width_view*, const char* role, bool host_read = true);
// An unsigned 4- or 8-byte value at an arbitrary address.
inline uint64_t unsigned_at(const uint8_t* bytes, uint32_t width) {
    if (width == 4) {
        uint32_t value;
        std::memcpy(&value, bytes, sizeof(value));
        return value;
    }
    uint64_t value;
    std::memcpy(&value, bytes, sizeof(value));
    return value;
}
} // namespace ma::detail::cpu
