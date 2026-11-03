#include "ma_runtime.h"
#include "ma/detail/cpu.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

namespace {
struct Context {
    ma_context* handle = nullptr;
    explicit Context(uint64_t budget = 1u << 20, uint32_t kind = MA_BUFFER_CPU) {
        ma_context_options options{};
        options.struct_size = sizeof(options);
        options.abi_version = MA_RUNTIME_ABI_VERSION;
        options.storage_kind = kind;
        options.memory_limit_bytes = budget;
        CHECK(ma_context_create(&options, &handle) == MA_OK);
    }
    ~Context() { ma_context_release(handle); }
    Context(const Context&) = delete;
};
struct Buffer {
    ma_buffer* handle = nullptr;
    Buffer() = default;
    explicit Buffer(ma_buffer* value) : handle(value) {}
    Buffer(ma_context* context, const void* bytes, uint64_t size) {
        CHECK(ma_buffer_copy_from_host(context, bytes, size, &handle) == MA_OK);
    }
    ~Buffer() { ma_buffer_release(handle); }
    Buffer(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept : handle(std::exchange(other.handle, nullptr)) {}
};
struct Result {
    ma_fixed_width_result value{};
    ~Result() { ma_buffer_release(value.values); ma_buffer_release(value.validity); }
};
ma_memory_info memory(ma_context* context) {
    ma_memory_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_memory_info(context, &info) == MA_OK);
    return info;
}
uint64_t capacity(const ma_buffer* buffer) {
    ma_buffer_view exported{};
    CHECK(ma_buffer_export(buffer, &exported) == MA_OK);
    const auto result = exported.capacity;
    exported.release(exported.owner);
    return result;
}
std::vector<uint8_t> bytes(const ma_buffer* buffer) {
    const void* data = nullptr;
    uint64_t size = 0;
    CHECK(ma_buffer_data(buffer, &data, &size) == MA_OK);
    if (size == 0) return {};
    const auto* begin = static_cast<const uint8_t*>(data);
    return {begin, begin + size};
}
std::vector<uint64_t> u64_values(const ma_buffer* buffer) {
    const auto raw = bytes(buffer);
    CHECK(raw.size() % sizeof(uint64_t) == 0);
    std::vector<uint64_t> result(raw.size() / sizeof(uint64_t));
    if (!raw.empty()) std::memcpy(result.data(), raw.data(), raw.size());
    return result;
}
template<class T> Buffer make_buffer(ma_context* context, const std::vector<T>& values) {
    return Buffer(context, values.data(), values.size() * sizeof(T));
}
ma_fixed_width_view view(ma_buffer* values, uint64_t length, uint32_t width,
                         uint64_t offset = 0, ma_buffer* validity = nullptr,
                         uint64_t bit_offset = 0) {
    ma_fixed_width_view result{};
    result.struct_size = sizeof(result);
    result.abi_version = MA_RUNTIME_ABI_VERSION;
    result.values = values;
    result.validity = validity;
    result.values_offset = offset;
    result.validity_bit_offset = bit_offset;
    result.length = length;
    result.byte_width = width;
    return result;
}
std::vector<uint8_t> packed(const std::vector<bool>& flags, uint64_t offset) {
    std::vector<uint8_t> result((offset + flags.size() + 7) / 8, 0xff);
    for (uint64_t i = 0; i < flags.size(); ++i) {
        const auto mask = static_cast<uint8_t>(1u << ((offset + i) % 8));
        auto& value = result[(offset + i) / 8];
        if (flags[i]) value |= mask; else value &= static_cast<uint8_t>(~mask);
    }
    return result;
}

void scan_checks() {
    Context context;
    const std::vector<uint64_t> input{3, 0, 7, 5};
    std::vector<uint8_t> unaligned(3 + input.size() * sizeof(uint64_t), 0xa5);
    std::memcpy(unaligned.data() + 3, input.data(), input.size() * sizeof(uint64_t));
    auto source = make_buffer(context.handle, unaligned);
    for (uint32_t include_total = 0; include_total <= 1; ++include_total) {
        Buffer output;
        CHECK(ma_cpu_exclusive_scan_u64(context.handle, source.handle, 3, 4,
                                        include_total, MA_EXECUTION_CPU, &output.handle) == MA_OK);
        std::vector<uint64_t> expected{0, 3, 3, 10};
        if (include_total) expected.push_back(15);
        CHECK(u64_values(output.handle) == expected);
    }
    Buffer slice;
    CHECK(ma_buffer_slice(source.handle, 1, unaligned.size() - 1, &slice.handle) == MA_OK);
    Buffer output;
    CHECK(ma_cpu_exclusive_scan_u64(context.handle, slice.handle, 2, 4, 1,
                                    MA_EXECUTION_AUTO, &output.handle) == MA_OK);
    CHECK(u64_values(output.handle) == std::vector<uint64_t>({0, 3, 3, 10, 15}));

    auto empty = make_buffer(context.handle, std::vector<uint64_t>{});
    for (uint32_t include_total = 0; include_total <= 1; ++include_total) {
        Buffer result;
        CHECK(ma_cpu_exclusive_scan_u64(context.handle, empty.handle, 0, 0,
                                        include_total, MA_EXECUTION_CPU, &result.handle) == MA_OK);
        CHECK(u64_values(result.handle) == (include_total ? std::vector<uint64_t>{0} : std::vector<uint64_t>{}));
    }
    auto maximum = make_buffer(context.handle, std::vector<uint64_t>{UINT64_MAX});
    Buffer maximum_output;
    CHECK(ma_cpu_exclusive_scan_u64(context.handle, maximum.handle, 0, 1, 1,
                                    MA_EXECUTION_CPU, &maximum_output.handle) == MA_OK);
    CHECK(u64_values(maximum_output.handle) == std::vector<uint64_t>({0, UINT64_MAX}));

    auto overflowing = make_buffer(context.handle, std::vector<uint64_t>{UINT64_MAX, 1});
    const auto baseline = memory(context.handle);
    for (uint32_t include_total = 0; include_total <= 1; ++include_total) {
        ma_buffer* unchanged = source.handle;
        CHECK(ma_cpu_exclusive_scan_u64(context.handle, overflowing.handle, 0, 2,
                                        include_total, MA_EXECUTION_CPU, &unchanged) == MA_EOVERFLOW);
        CHECK(unchanged == source.handle);
    }
    ma_buffer* unchanged = source.handle;
    CHECK(ma_cpu_exclusive_scan_u64(context.handle, source.handle, UINT64_MAX, 1, 0,
                                    MA_EXECUTION_CPU, &unchanged) == MA_EOVERFLOW);
    CHECK(ma_cpu_exclusive_scan_u64(context.handle, source.handle, 0, UINT64_MAX, 1,
                                    MA_EXECUTION_CPU, &unchanged) == MA_EOVERFLOW);
    CHECK(ma_cpu_exclusive_scan_u64(context.handle, source.handle, 4, 4, 0,
                                    MA_EXECUTION_CPU, &unchanged) == MA_EINVAL);
    CHECK(ma_cpu_exclusive_scan_u64(context.handle, source.handle, 3, 4, 2,
                                    MA_EXECUTION_CPU, &unchanged) == MA_EINVAL);
    CHECK(ma_cpu_exclusive_scan_u64(context.handle, source.handle, 3, 4, 0,
                                    MA_EXECUTION_GPU, &unchanged) == MA_ENOTSUP);
    CHECK(unchanged == source.handle);
    const auto after = memory(context.handle);
    CHECK(after.owned_bytes == baseline.owned_bytes && after.reserved_bytes == 0);
    CHECK(after.allocation_count == baseline.allocation_count && after.peak_bytes == baseline.peak_bytes);
}

void sliced_take_checks() {
    Context context;
    const std::vector<bool> value_flags{true, false, true, true, false, true, true};
    const std::vector<bool> index_flags{true, true, false, true, true, true, true, true, false, true, false};
    const std::vector<int64_t> indices{6, 0, -9, 3, 4, 1, 2, 6, 5, 0, 99};
    auto value_mask = make_buffer(context.handle, packed(value_flags, 5));
    auto index_mask = make_buffer(context.handle, packed(index_flags, 3));
    std::vector<uint8_t> index_bytes(5 + indices.size() * sizeof(int64_t), 0xa5);
    std::memcpy(index_bytes.data() + 5, indices.data(), indices.size() * sizeof(int64_t));
    auto index_buffer = make_buffer(context.handle, index_bytes);
    auto index_view = view(index_buffer.handle, indices.size(), 8, 5, index_mask.handle, 3);
    for (uint32_t width : {1u, 2u, 4u, 8u, 16u}) {
        std::vector<uint8_t> payload(3 + value_flags.size() * width, 0x5a);
        for (size_t i = 3; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>(i * 37 + width);
        if (width == 8) {
            const std::array<uint64_t, 7> fp_bits{UINT64_C(0x8000000000000000), UINT64_C(0x7ff8000000000042),
                UINT64_C(0x7ff0000000000001), UINT64_C(0x0000000000000001), UINT64_C(0xfff0000000000000),
                UINT64_C(0x3ff0000000000000), UINT64_C(0x7ff80000abcdef01)};
            std::memcpy(payload.data() + 3, fp_bits.data(), sizeof(fp_bits));
        }
        auto value_buffer = make_buffer(context.handle, payload);
        Buffer sliced_values;
        CHECK(ma_buffer_slice(value_buffer.handle, 1, payload.size() - 1, &sliced_values.handle) == MA_OK);
        auto value_view = view(sliced_values.handle, value_flags.size(), width, 2, value_mask.handle, 5);
        Result output;
        CHECK(ma_cpu_take(context.handle, &value_view, &index_view, MA_EXECUTION_CPU, &output.value) == MA_OK);
        CHECK(output.value.length == indices.size() && output.value.null_count == 5);
        std::vector<uint8_t> expected(indices.size() * width, 0);
        for (size_t row = 0; row < indices.size(); ++row) {
            if (index_flags[row] && value_flags[indices[row]]) {
                std::memcpy(expected.data() + row * width, payload.data() + 3 + indices[row] * width, width);
            }
        }
        CHECK(bytes(output.value.values) == expected);
        CHECK(bytes(output.value.validity) == std::vector<uint8_t>({0xcb, 0x02}));
        CHECK(bytes(value_buffer.handle) == payload);
    }
}

void take_failure_and_empty_checks() {
    Context context;
    auto values = make_buffer(context.handle, std::vector<uint8_t>{11, 22, 33});
    auto indices = make_buffer(context.handle, std::vector<int64_t>{2, 0});
    auto source = view(values.handle, 3, 1);
    auto index_view = view(indices.handle, 2, 8);
    Result valid;
    CHECK(ma_cpu_take(context.handle, &source, &index_view, MA_EXECUTION_AUTO, &valid.value) == MA_OK);
    CHECK(bytes(valid.value.values) == std::vector<uint8_t>({33, 11}));
    CHECK(valid.value.validity == nullptr && valid.value.null_count == 0);

    auto all_valid_bits = make_buffer(context.handle, std::vector<uint8_t>{0xff});
    source.validity = all_valid_bits.handle;
    index_view.validity = all_valid_bits.handle;
    Result all_valid;
    CHECK(ma_cpu_take(context.handle, &source, &index_view, MA_EXECUTION_CPU, &all_valid.value) == MA_OK);
    CHECK(all_valid.value.validity == nullptr && all_valid.value.null_count == 0);

    ma_fixed_width_result unchanged{values.handle, indices.handle, 313, 17};
    const auto sentinel = unchanged;
    const auto assert_unchanged = [&] {
        CHECK(unchanged.values == sentinel.values && unchanged.validity == sentinel.validity);
        CHECK(unchanged.length == sentinel.length && unchanged.null_count == sentinel.null_count);
    };
    auto invalid_indices = make_buffer(context.handle, std::vector<int64_t>{1, -1});
    auto invalid_index_view = view(invalid_indices.handle, 2, 8);
    const auto baseline = memory(context.handle);
    CHECK(ma_cpu_take(context.handle, &source, &invalid_index_view, MA_EXECUTION_CPU, &unchanged) == MA_EINVAL);
    assert_unchanged();
    const auto after_invalid = memory(context.handle);
    CHECK(after_invalid.peak_bytes == baseline.peak_bytes && after_invalid.reserved_bytes == 0);
    auto out_of_range = make_buffer(context.handle, std::vector<int64_t>{3});
    invalid_index_view = view(out_of_range.handle, 1, 8);
    CHECK(ma_cpu_take(context.handle, &source, &invalid_index_view, MA_EXECUTION_CPU, &unchanged) == MA_EINVAL);
    auto invalid = source;
    invalid.values_offset = UINT64_MAX;
    CHECK(ma_cpu_take(context.handle, &invalid, &index_view, MA_EXECUTION_CPU, &unchanged) == MA_EOVERFLOW);
    invalid = source; invalid.validity_bit_offset = UINT64_MAX;
    CHECK(ma_cpu_take(context.handle, &invalid, &index_view, MA_EXECUTION_CPU, &unchanged) == MA_EOVERFLOW);
    invalid = source; invalid.validity_bit_offset = 7;
    CHECK(ma_cpu_take(context.handle, &invalid, &index_view, MA_EXECUTION_CPU, &unchanged) == MA_EINVAL);
    invalid = source; invalid.byte_width = 3;
    CHECK(ma_cpu_take(context.handle, &invalid, &index_view, MA_EXECUTION_CPU, &unchanged) == MA_ENOTSUP);
    invalid = source; invalid.abi_version = 2;
    CHECK(ma_cpu_take(context.handle, &invalid, &index_view, MA_EXECUTION_CPU, &unchanged) == MA_ENOTSUP);
    invalid = source; invalid.struct_size = 8;
    CHECK(ma_cpu_take(context.handle, &invalid, &index_view, MA_EXECUTION_CPU, &unchanged) == MA_EINVAL);
    invalid = source; invalid.reserved = 1;
    CHECK(ma_cpu_take(context.handle, &invalid, &index_view, MA_EXECUTION_CPU, &unchanged) == MA_ENOTSUP);
    auto bad_indices = index_view; bad_indices.byte_width = 4;
    CHECK(ma_cpu_take(context.handle, &source, &bad_indices, MA_EXECUTION_CPU, &unchanged) == MA_EINVAL);
    CHECK(ma_cpu_take(context.handle, &source, &index_view, MA_EXECUTION_GPU, &unchanged) == MA_ENOTSUP);
    CHECK(ma_cpu_take(context.handle, &source, &index_view, static_cast<ma_execution>(0), &unchanged) == MA_EINVAL);
    CHECK(ma_cpu_take(context.handle, nullptr, &index_view, MA_EXECUTION_CPU, &unchanged) == MA_EINVAL);
    assert_unchanged();

    Context other_context;
    CHECK(ma_cpu_take(other_context.handle, &source, &index_view, MA_EXECUTION_CPU, &unchanged) == MA_EINVAL);
    assert_unchanged();
    ma_buffer* scan_unchanged = values.handle;
    CHECK(ma_cpu_exclusive_scan_u64(other_context.handle, indices.handle, 0, 2, 1,
                                    MA_EXECUTION_CPU, &scan_unchanged) == MA_EINVAL);
    CHECK(scan_unchanged == values.handle && memory(other_context.handle).total_bytes == 0);

    Context too_small(capacity(values.handle) + capacity(indices.handle));
    auto limited_values = make_buffer(too_small.handle, std::vector<uint8_t>{11, 22, 33});
    auto limited_indices = make_buffer(too_small.handle, std::vector<int64_t>{2, 0});
    auto limited_source_view = view(limited_values.handle, 3, 1);
    auto limited_index_view = view(limited_indices.handle, 2, 8);
    const auto limited_baseline = memory(too_small.handle);
    CHECK(ma_cpu_take(too_small.handle, &limited_source_view, &limited_index_view,
                      MA_EXECUTION_CPU, &unchanged) == MA_EOOM);
    assert_unchanged();
    const auto failed = memory(too_small.handle);
    CHECK(failed.total_bytes == limited_baseline.total_bytes && failed.reserved_bytes == 0);
    CHECK(failed.allocation_count == limited_baseline.allocation_count);
    CHECK(ma_cpu_exclusive_scan_u64(too_small.handle, limited_indices.handle, 0, 2, 1,
                                    MA_EXECUTION_CPU, &scan_unchanged) == MA_EOOM);
    CHECK(scan_unchanged == values.handle);
    CHECK(memory(too_small.handle).total_bytes == limited_baseline.total_bytes);

    auto empty_source = view(nullptr, 0, 16);
    auto empty_indices = view(nullptr, 0, 8);
    Result empty;
    CHECK(ma_cpu_take(context.handle, &empty_source, &empty_indices, MA_EXECUTION_CPU, &empty.value) == MA_OK);
    CHECK(empty.value.length == 0 && empty.value.null_count == 0 && empty.value.validity == nullptr);
    CHECK(bytes(empty.value.values).empty());
    auto null_bits = make_buffer(context.handle, std::vector<uint8_t>{0});
    auto null_indices = view(out_of_range.handle, 1, 8, 0, null_bits.handle);
    Result null_result;
    CHECK(ma_cpu_take(context.handle, &empty_source, &null_indices, MA_EXECUTION_CPU, &null_result.value) == MA_OK);
    CHECK(bytes(null_result.value.values) == std::vector<uint8_t>(16, 0));
    CHECK(bytes(null_result.value.validity) == std::vector<uint8_t>{0});
    CHECK(null_result.value.null_count == 1);

    // The budget admits the output values allocation alone, but not its bitmap.
    // Combined preflight must reject without even increasing the allocation peak.
    Context combined_limit(capacity(out_of_range.handle) + capacity(null_bits.handle)
                            + capacity(null_result.value.values));
    auto combined_indices = make_buffer(combined_limit.handle, std::vector<int64_t>{3});
    auto combined_bits = make_buffer(combined_limit.handle, std::vector<uint8_t>{0});
    auto combined_view = view(combined_indices.handle, 1, 8, 0, combined_bits.handle);
    const auto combined_baseline = memory(combined_limit.handle);
    CHECK(ma_cpu_take(combined_limit.handle, &empty_source, &combined_view,
                      MA_EXECUTION_CPU, &unchanged) == MA_EOOM);
    assert_unchanged();
    const auto combined_after = memory(combined_limit.handle);
    CHECK(combined_after.owned_bytes == combined_baseline.owned_bytes);
    CHECK(combined_after.peak_bytes == combined_baseline.peak_bytes && combined_after.reserved_bytes == 0);
}

void deterministic_reference_checks() {
    Context context;
    uint64_t state = 19937;
    const auto next = [&state] { state = state * UINT64_C(6364136223846793005) + 1; return state >> 32; };
    for (uint32_t width : {1u, 2u, 4u, 8u, 16u}) {
        for (uint64_t bit_offset = 0; bit_offset < 8; ++bit_offset) {
            std::vector<uint8_t> payload(19 * width);
            for (auto& item : payload) item = static_cast<uint8_t>(next());
            std::vector<bool> source_valid(19), indices_valid(35);
            for (size_t i = 0; i < source_valid.size(); ++i) source_valid[i] = next() % 4 != 0;
            std::vector<int64_t> selection(indices_valid.size());
            for (size_t i = 0; i < selection.size(); ++i) {
                indices_valid[i] = next() % 5 != 0;
                selection[i] = indices_valid[i] ? static_cast<int64_t>(next() % 19) : INT64_MIN;
            }
            auto values = make_buffer(context.handle, payload);
            auto indices = make_buffer(context.handle, selection);
            auto values_bitmap = make_buffer(context.handle, packed(source_valid, bit_offset));
            auto indices_bitmap = make_buffer(context.handle, packed(indices_valid, 7 - bit_offset));
            auto source = view(values.handle, source_valid.size(), width, 0, values_bitmap.handle, bit_offset);
            auto index_view = view(indices.handle, selection.size(), 8, 0, indices_bitmap.handle, 7 - bit_offset);
            Result actual;
            CHECK(ma_cpu_take(context.handle, &source, &index_view, MA_EXECUTION_CPU, &actual.value) == MA_OK);
            std::vector<uint8_t> expected(selection.size() * width, 0);
            std::vector<uint8_t> expected_bitmap((selection.size() + 7) / 8, 0);
            uint64_t null_count = 0;
            for (size_t row = 0; row < selection.size(); ++row) {
                if (indices_valid[row] && source_valid[selection[row]]) {
                    for (size_t byte = 0; byte < width; ++byte)
                        expected[row * width + byte] = payload[selection[row] * width + byte];
                    expected_bitmap[row / 8] |= static_cast<uint8_t>(1u << (row % 8));
                } else ++null_count;
            }
            CHECK(bytes(actual.value.values) == expected);
            CHECK(actual.value.null_count == null_count);
            CHECK(bytes(actual.value.validity) == expected_bitmap);
        }
    }
}

void metal_input_checks() {
    Context metal(1u << 20, MA_BUFFER_METAL);
    auto values = make_buffer(metal.handle, std::vector<uint64_t>{7, 0, 2});
    Buffer scan;
    CHECK(ma_cpu_exclusive_scan_u64(metal.handle, values.handle, 0, 3, 1,
                                    MA_EXECUTION_CPU, &scan.handle) == MA_OK);
    CHECK(u64_values(scan.handle) == std::vector<uint64_t>({0, 7, 7, 9}));
    auto indices = make_buffer(metal.handle, std::vector<int64_t>{2, 0});
    auto source = view(values.handle, 3, 8);
    auto index_view = view(indices.handle, 2, 8);
    Result output;
    CHECK(ma_cpu_take(metal.handle, &source, &index_view, MA_EXECUTION_CPU, &output.value) == MA_OK);
    CHECK(u64_values(output.value.values) == std::vector<uint64_t>({2, 7}));
    ma_buffer_view exported{};
    CHECK(ma_buffer_export(output.value.values, &exported) == MA_OK);
    CHECK(exported.kind == MA_BUFFER_METAL && (exported.flags & MA_BUFFER_PRODUCER_COMPLETE));
    exported.release(exported.owner);
}
}

// load_bits and BitWriter against bit-at-a-time references, at every bit
// offset and across word boundaries. Bytes past the source's last bit are
// guards that load_bits must never read (ASan builds check it).
void bit_helper_checks() {
    using namespace ma::detail;
    uint64_t state = 0x9e3779b97f4a7c15ull;
    auto next = [&] { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return state; };
    for (unsigned bits = 1; bits <= 64; ++bits)
        for (unsigned offset = 0; offset < 72; ++offset) {
            std::vector<uint8_t> source((offset + bits + 7) / 8); // exactly the bytes holding the bits
            for (auto& byte : source) byte = static_cast<uint8_t>(next());
            uint64_t expected = 0;
            for (unsigned bit = 0; bit < bits; ++bit)
                expected |= static_cast<uint64_t>(cpu::bit(source.data(), offset + bit)) << bit;
            CHECK(cpu::load_bits(source.data(), offset, bits) == expected);
        }
    for (int trial = 0; trial < 400; ++trial) {
        // Random pieces: copies at any offset, fills and raw appends.
        std::vector<uint8_t> pool(64);
        for (auto& byte : pool) byte = static_cast<uint8_t>(next());
        std::vector<bool> reference;
        std::vector<uint8_t> out(160, 0xA5);
        cpu::BitWriter writer(out.data());
        for (int piece = 0; piece < 8; ++piece) {
            const auto kind = next() % 3;
            const auto count = next() % 130;
            if (reference.size() + count > 1200) break;
            if (kind == 0) {
                const auto offset = next() % (pool.size() * 8 - count);
                writer.copy(pool.data(), offset, count);
                for (uint64_t bit = 0; bit < count; ++bit) reference.push_back(cpu::bit(pool.data(), offset + bit));
            } else if (kind == 1) {
                const bool value = next() & 1;
                writer.fill(value, count);
                reference.insert(reference.end(), count, value);
            } else if (count) {
                const auto width = static_cast<unsigned>(count % 64 + 1);
                const uint64_t word = next() & cpu::low_bits(width);
                writer.append(word, width);
                for (unsigned bit = 0; bit < width; ++bit) reference.push_back((word >> bit) & 1);
            }
        }
        writer.finish();
        const auto bytes = cpu::bitmap_bytes(reference.size());
        for (size_t bit = 0; bit < bytes * 8; ++bit)
            CHECK(cpu::bit(out.data(), bit) == (bit < reference.size() && reference[bit])); // zero tail bits
        for (size_t byte = bytes; byte < out.size(); ++byte) CHECK(out[byte] == 0xA5);  // nothing written past
    }
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--metal") == 0) {
        metal_input_checks();
        std::puts("Native CPU primitives over ready shared Metal buffers passed");
        return 0;
    }
    scan_checks();
    sliced_take_checks();
    take_failure_and_empty_checks();
    deterministic_reference_checks();
    bit_helper_checks();
    std::puts("Native CPU checked scan, fixed-width take and bitmap helper checks passed (no Metal)");
}
