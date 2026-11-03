#include "ma/detail/cpu.hpp"
#include "ma/detail/gpu.hpp"
#include "ma/detail/sort.hpp"
#include "ma/detail/storage.hpp"
#include "ma/detail/views.hpp"

#include <cstdint>
#include <cstring>

namespace ma::detail::cpu {
ValidatedView validate(ma_context* context, const ma_fixed_width_view* description, bool indices) {
    if (description == nullptr || description->struct_size < sizeof(ma_fixed_width_view))
        throw Error(MA_EINVAL, "fixed-width view is missing or structurally incomplete");
    if (description->abi_version != MA_RUNTIME_ABI_VERSION || description->reserved != 0)
        throw Error(MA_ENOTSUP, "unsupported fixed-width view version or reserved field");
    if (indices && description->byte_width != sizeof(int64_t))
        throw Error(MA_EINVAL, "take indices require signed int64 storage");
    if (!supported_width(description->byte_width))
        throw Error(MA_ENOTSUP, "unsupported fixed-width storage width");

    const uint64_t payload = multiply(description->length, description->byte_width,
                                      "fixed-width payload size overflow");
    const uint64_t end = add(description->values_offset, payload,
                             "fixed-width values range overflow");
    ReadView values{nullptr, 0};
    if (description->values != nullptr) values = ma::detail::read(description->values, context);
    else if (description->length != 0 || description->values_offset != 0)
        throw Error(MA_EINVAL, "nonempty or offset fixed-width view requires a values buffer");
    if (end > values.size) throw Error(MA_EINVAL, "fixed-width values range exceeds buffer");

    ReadView validity{nullptr, 0};
    if (description->validity != nullptr) {
        const uint64_t bit_end = add(description->validity_bit_offset, description->length,
                                     "fixed-width validity range overflow");
        validity = ma::detail::read(description->validity, context);
        if (bitmap_bytes(bit_end) > validity.size)
            throw Error(MA_EINVAL, "fixed-width validity range exceeds buffer");
    }
    return {description, values, validity};
}
ValidatedView plain_view(ma_context* context, const ma_fixed_width_view* view, const char* role) {
    const auto result = validate(context, view, false);
    if (view->validity != nullptr) throw Error(MA_EINVAL, role);
    return result;
}
} // namespace ma::detail::cpu

namespace {
using ma::detail::BufferPtr;
using ma::detail::Error;
using ma::detail::Fill;
using ma::detail::ReadView;
using ma::detail::cpu::add;
using ma::detail::cpu::bitmap_bytes;
using ma::detail::cpu::gpu_route;
using ma::detail::cpu::multiply;
using ma::detail::cpu::plain_view;
using ma::detail::cpu::unsigned_at;
using ma::detail::cpu::validate;
using ma::detail::cpu::ValidatedView;

int64_t index_at(const ValidatedView& indices, uint64_t row) {
    int64_t value;
    std::memcpy(&value, indices.value(row), sizeof(value));
    return value;
}
uint64_t u64_at(const uint8_t* values, uint64_t row) {
    uint64_t value;
    std::memcpy(&value, values + row * sizeof(value), sizeof(value));
    return value;
}
void write_u64(uint8_t* values, uint64_t row, uint64_t value) {
    std::memcpy(values + row * sizeof(value), &value, sizeof(value));
}
}

extern "C" ma_status ma_cpu_take(ma_context* context,
                                  const ma_fixed_width_view* values,
                                  const ma_fixed_width_view* indices,
                                  ma_execution execution,
                                  ma_fixed_width_result* out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "take output pointer is null");
        const bool gpu = gpu_route(execution);
        const auto source = validate(context, values, false);
        const auto selection = validate(context, indices, true);
        const uint64_t output_bytes = multiply(indices->length, values->byte_width,
                                               "take output size overflow");
        if (gpu) {
            ma::detail::gpu::take(context, *values, *indices, *out);
            return;
        }

        // Validate every non-null index before reserving or allocating output.
        // Null indices have unspecified payloads; never interpret those bytes.
        uint64_t null_count = 0;
        for (uint64_t row = 0; row < indices->length; ++row) {
            if (!selection.valid(row)) {
                ++null_count;
                continue;
            }
            const int64_t index = index_at(selection, row);
            if (index < 0 || static_cast<uint64_t>(index) >= values->length)
                throw Error(MA_EINVAL, "take index is negative or outside the logical source range");
            if (!source.valid(static_cast<uint64_t>(index))) ++null_count;
        }
        const uint64_t validity_bytes = null_count != 0 ? bitmap_bytes(indices->length) : 0;
        uint64_t capacity = ma::detail::padded_capacity(output_bytes, context);
        if (null_count != 0)
            capacity = add(capacity, ma::detail::padded_capacity(validity_bytes, context),
                           "take combined output capacity overflow");
        auto reservation = ma::detail::reserve(context, capacity);
        // Every output byte is written below, null slots and bitmap included.
        auto result_values = ma::detail::allocate_reserved(context, reservation, output_bytes, Fill::unfilled);
        BufferPtr result_validity;
        if (null_count != 0)
            result_validity = ma::detail::allocate_reserved(context, reservation, validity_bytes, Fill::unfilled);
        auto* payload = ma::detail::mutable_data(result_values.get());
        auto* bitmap = result_validity ? ma::detail::mutable_data(result_validity.get()) : nullptr;
        // A result's null payload and bitmap padding are deterministic, even if
        // the source's null slots or bitmap padding contain arbitrary bytes.
        if (output_bytes != 0) std::memset(payload, 0, output_bytes);
        if (validity_bytes != 0) std::memset(bitmap, 0, validity_bytes);
        for (uint64_t row = 0; row < indices->length; ++row) {
            if (!selection.valid(row)) continue;
            const uint64_t index = static_cast<uint64_t>(index_at(selection, row));
            if (!source.valid(index)) continue;
            std::memcpy(payload + row * values->byte_width, source.value(index), values->byte_width);
            if (bitmap != nullptr) ma::detail::cpu::set_bit(bitmap, row);
        }
        // Only publish after both allocations and all materialization succeed.
        const ma_fixed_width_result result{result_values.get(), result_validity.get(),
                                            indices->length, null_count};
        *out = result;
        result_values.release();
        result_validity.release();
    });
}

extern "C" ma_status ma_cpu_exclusive_scan_u64(ma_context* context,
                                               const ma_buffer* values,
                                               uint64_t byte_offset,
                                               uint64_t length,
                                               uint32_t include_total,
                                               ma_execution execution,
                                               ma_buffer** out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "scan output pointer is null");
        const bool gpu = gpu_route(execution);
        if (include_total > 1) throw Error(MA_EINVAL, "scan include_total must be zero or one");
        const uint64_t input_bytes = multiply(length, sizeof(uint64_t), "scan input size overflow");
        const uint64_t end = add(byte_offset, input_bytes, "scan input range overflow");
        const uint64_t output_length = add(length, include_total, "scan output length overflow");
        const uint64_t output_bytes = multiply(output_length, sizeof(uint64_t), "scan output size overflow");
        const auto input = ma::detail::read(values, context);
        if (end > input.size) throw Error(MA_EINVAL, "scan input range exceeds buffer");
        if (gpu) {
            *out = ma::detail::gpu::exclusive_scan_u64(context, values, byte_offset, length, include_total).release();
            return;
        }
        const auto* data = length != 0 ? input.data + byte_offset : nullptr;
        uint64_t total = 0;
        for (uint64_t row = 0; row < length; ++row)
            total = add(total, u64_at(data, row), "uint64 scan total overflow");

        auto reservation = ma::detail::reserve(context, ma::detail::padded_capacity(output_bytes, context));
        auto result = ma::detail::allocate_reserved(context, reservation, output_bytes, Fill::unfilled);
        auto* destination = ma::detail::mutable_data(result.get());
        uint64_t prefix = 0;
        for (uint64_t row = 0; row < length; ++row) {
            write_u64(destination, row, prefix);
            prefix = add(prefix, u64_at(data, row), "uint64 scan total overflow");
        }
        if (include_total) write_u64(destination, length, prefix);
        *out = result.release();
    });
}


extern "C" ma_status ma_cpu_sort_pairs(ma_context* context, const ma_fixed_width_view* keys,
                                      const ma_fixed_width_view* values, uint32_t key_bits,
                                      ma_execution execution, ma_sort_pairs_result* out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "sort output pointer is null");
        const bool gpu = gpu_route(execution);
        const auto source = plain_view(context, keys, "raw sort keys cannot have validity");
        if (keys->byte_width != 4 && keys->byte_width != 8)
            throw Error(MA_EINVAL, "sort keys require unsigned 4- or 8-byte storage");
        if (key_bits == 0 || key_bits > keys->byte_width * 8u) throw Error(MA_EINVAL, "invalid significant key bit count");
        const uint64_t count = keys->length, key_width = keys->byte_width;
        uint64_t value_width = sizeof(uint64_t);
        ValidatedView payload{};
        if (values != nullptr) {
            payload = plain_view(context, values, "raw sort values cannot have validity");
            if (values->length != count) throw Error(MA_EINVAL, "sort values length differs from keys");
            value_width = values->byte_width;
        }
        if (gpu) {
            ma::detail::gpu::sort_pairs(context, *keys, values, key_bits, *out);
            return;
        }
        // Check every key before reserving anything.
        for (uint64_t row = 0; row < count; ++row)
            if (key_bits < 64 && (unsigned_at(source.value(row), keys->byte_width) >> key_bits) != 0)
                throw Error(MA_EINVAL, "sort key has bits above key_bits");

        const uint64_t key_bytes = multiply(count, key_width, "sort key size overflow");
        const uint64_t value_bytes = multiply(count, value_width, "sort value size overflow");
        ma::detail::Scratch<uint8_t> key_scratch(context, key_bytes), value_scratch(context, value_bytes);
        auto reservation = ma::detail::reserve(context, add(ma::detail::padded_capacity(key_bytes, context),
                                                           ma::detail::padded_capacity(value_bytes, context),
                                                           "sort output capacity overflow"));
        auto sorted_keys = ma::detail::allocate_reserved(context, reservation, key_bytes, Fill::unfilled);
        auto sorted_values = ma::detail::allocate_reserved(context, reservation, value_bytes, Fill::unfilled);
        auto* key_data = ma::detail::mutable_data(sorted_keys.get());
        auto* value_data = ma::detail::mutable_data(sorted_values.get());
        if (key_bytes) std::memcpy(key_data, source.value(0), static_cast<size_t>(key_bytes));
        if (values != nullptr && value_bytes) std::memcpy(value_data, payload.value(0), static_cast<size_t>(value_bytes));
        if (values == nullptr)
            for (uint64_t row = 0; row < count; ++row) std::memcpy(value_data + row * 8, &row, sizeof(row));
        ma::detail::cpu::radix_sort(key_data, key_scratch.data(), key_width, (key_bits + 7) / 8,
                                    value_data, value_scratch.data(), value_width, count);
        *out = {sorted_keys.release(), sorted_values.release(), count};
    });
}

extern "C" ma_status ma_cpu_invert_permutation(ma_context* context, const ma_fixed_width_view* permutation,
                                              ma_execution execution, ma_buffer** out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "inversion output pointer is null");
        const bool gpu = gpu_route(execution);
        const auto source = plain_view(context, permutation, "raw permutation cannot have validity");
        if (permutation->byte_width != 4 && permutation->byte_width != 8)
            throw Error(MA_EINVAL, "permutation requires unsigned 4- or 8-byte storage");
        if (gpu) {
            *out = ma::detail::gpu::invert_permutation(context, *permutation).release();
            return;
        }
        const uint64_t count = permutation->length;
        ma::detail::Scratch<uint8_t> seen(context, bitmap_bytes(count));
        for (uint64_t row = 0; row < count; ++row) {
            const uint64_t position = unsigned_at(source.value(row), permutation->byte_width);
            if (position >= count) throw Error(MA_EINVAL, "permutation entry is outside its length");
            if (ma::detail::cpu::bit(seen.data(), position)) throw Error(MA_EINVAL, "permutation repeats an entry");
            ma::detail::cpu::set_bit(seen.data(), position);
        }
        const uint64_t bytes = multiply(count, permutation->byte_width, "inversion output size overflow");
        auto reservation = ma::detail::reserve(context, ma::detail::padded_capacity(bytes, context));
        // A complete permutation writes every position.
        auto result = ma::detail::allocate_reserved(context, reservation, bytes, Fill::unfilled);
        auto* data = ma::detail::mutable_data(result.get());
        for (uint64_t row = 0; row < count; ++row) {
            const uint64_t position = unsigned_at(source.value(row), permutation->byte_width);
            // Little-endian host: the low bytes of row are its narrower encoding.
            std::memcpy(data + position * permutation->byte_width, &row, permutation->byte_width);
        }
        *out = result.release();
    });
}
