#include "ma_arrow.h"
#include "ma_runtime.h"
#include "ma/detail/cpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

namespace {
struct Context {
    ma_context* handle = nullptr;
    explicit Context(uint64_t budget = 1u << 20, uint32_t kind = MA_BUFFER_CPU, uint32_t flags = 0) {
        if (const char* env = std::getenv("MA_TEST_POISON_UNWRITTEN"); env && env[0] && env[0] != '0')
            flags |= MA_CONTEXT_POISON_UNWRITTEN;
        ma_context_options options{};
        options.struct_size = sizeof(options);
        options.abi_version = MA_RUNTIME_ABI_VERSION;
        options.storage_kind = kind;
        options.flags = flags;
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
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept : handle(std::exchange(other.handle, nullptr)) {}
    Buffer& operator=(Buffer&& other) noexcept {
        if (this != &other) {
            ma_buffer_release(handle);
            handle = std::exchange(other.handle, nullptr);
        }
        return *this;
    }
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
    CHECK(cpu::count_set(nullptr, 0, 0) == 0);
    for (unsigned offset = 0; offset < 17; ++offset) {
        for (unsigned count : {0u, 1u, 63u, 64u, 65u, 127u, 128u, 129u, 4103u}) {
            std::vector<uint8_t> source(cpu::bitmap_bytes(offset + count));
            for (auto& byte : source) byte = static_cast<uint8_t>(next());
            uint64_t expected = 0;
            for (unsigned i = 0; i < count; ++i) expected += cpu::bit(source.data(), offset + i);
            CHECK(cpu::count_set(source.data(), offset, count) == expected);
        }
    }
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

namespace {

constexpr std::array<uint64_t, 20> phase5_sweep_sizes{
    0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 257, 4099, 33000, 100003};

std::string context_error(ma_context* context) {
    char buf[512]{};
    CHECK(ma_context_error_copy(context, buf, sizeof(buf)) == MA_OK);
    return std::string(buf);
}

ma_execution_info exec_info(ma_context* context) {
    ma_execution_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_execution_info(context, &info) == MA_OK);
    return info;
}

struct Column {
    ma_column* handle = nullptr;
    Column() = default;
    explicit Column(ma_column* value) : handle(value) {}
    ~Column() { ma_column_release(handle); }
    Column(const Column&) = delete;
    Column(Column&& other) noexcept : handle(std::exchange(other.handle, nullptr)) {}
};

struct ArrowExport {
    ArrowArray array{};
    ArrowSchema schema{};
    ~ArrowExport() {
        if (array.release) array.release(&array);
        if (schema.release) schema.release(&schema);
    }
};

void noop_release_array(ArrowArray* a) noexcept { a->release = nullptr; }
void noop_release_schema(ArrowSchema* s) noexcept { s->release = nullptr; }

Column import_fixed_arrow(ma_context* context, const char* format, bool nullable_field, int64_t length,
                          int64_t offset, int64_t null_count, const void* validity_buf, const void* values_buf) {
    const void* buffers[2] = {validity_buf, values_buf};
    ArrowSchema schema{};
    schema.format = format;
    schema.flags = nullable_field ? ARROW_FLAG_NULLABLE : 0;
    schema.release = noop_release_schema;
    ArrowArray array{};
    array.length = length;
    array.null_count = null_count;
    array.offset = offset;
    array.n_buffers = 2;
    array.buffers = buffers;
    array.release = noop_release_array;
    Column out;
    CHECK(ma_column_import(context, &array, &schema, nullptr, &out.handle) == MA_OK);
    return out;
}

void phase5_take_and_precedence_checks(uint32_t storage_kind) {
    Context context(128ull << 20, storage_kind, MA_CONTEXT_POISON_UNWRITTEN);
    uint64_t rng = 0x51a5e500caffe123ull;
    const auto next = [&rng] {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * UINT64_C(2685821657736338717);
    };

    // 1. Multi-core GCD & NEON boundary sweep across widths 1, 2, 4, 8, 16 and odd bit offsets.
    const std::array<uint64_t, 4> bit_offsets{0, 3, 7, 13};
    for (uint64_t n : phase5_sweep_sizes) {
        const uint64_t src_len = n == 0 ? 0 : std::max<uint64_t>(1, (n * 3) / 4);
        for (uint32_t width : {1u, 2u, 4u, 8u, 16u}) {
            for (size_t oi = 0; oi < bit_offsets.size(); ++oi) {
                const uint64_t src_bit_off = bit_offsets[oi];
                const uint64_t idx_bit_off = bit_offsets[(oi + 1) % bit_offsets.size()];
                const uint64_t val_byte_off = 3;

                std::vector<uint8_t> src_bytes(val_byte_off + src_len * width, 0xfe);
                for (uint64_t i = 0; i < src_len * width; ++i)
                    src_bytes[val_byte_off + i] = static_cast<uint8_t>((next() & 0xffu) | 1u);
                std::vector<bool> src_valid(src_len);
                for (uint64_t i = 0; i < src_len; ++i) src_valid[i] = (next() % 5) != 0;

                std::vector<int64_t> idx_vals(n);
                std::vector<bool> idx_valid(n);
                for (uint64_t r = 0; r < n; ++r) {
                    idx_valid[r] = src_len != 0 && ((next() % 6) != 0);
                    if (idx_valid[r]) {
                        idx_vals[r] = static_cast<int64_t>(next() % src_len);
                    } else {
                        // Null index slots carry negative and out-of-range garbage that must never fail or be read.
                        idx_vals[r] = (r & 1u) ? -static_cast<int64_t>(r + 999)
                                               : static_cast<int64_t>(src_len + r + 777);
                    }
                }

                std::vector<uint8_t> expected_values(n * width, 0);
                std::vector<uint8_t> expected_bitmap((n + 7) / 8, 0);
                uint64_t expected_nulls = 0;
                for (uint64_t r = 0; r < n; ++r) {
                    if (idx_valid[r] && src_valid[static_cast<size_t>(idx_vals[r])]) {
                        const auto s = static_cast<size_t>(idx_vals[r]);
                        std::memcpy(expected_values.data() + r * width,
                                    src_bytes.data() + val_byte_off + s * width, width);
                        expected_bitmap[r / 8] |= static_cast<uint8_t>(1u << (r % 8));
                    } else {
                        ++expected_nulls;
                    }
                }

                auto src_buf = make_buffer(context.handle, src_bytes);
                auto src_mask = make_buffer(context.handle, packed(src_valid, src_bit_off));
                auto idx_buf = make_buffer(context.handle, idx_vals);
                auto idx_mask = make_buffer(context.handle, packed(idx_valid, idx_bit_off));
                auto src_view = view(src_buf.handle, src_len, width, val_byte_off,
                                     src_len ? src_mask.handle : nullptr, src_len ? src_bit_off : 0);
                auto idx_view = view(idx_buf.handle, n, 8, 0,
                                     n ? idx_mask.handle : nullptr, n ? idx_bit_off : 0);

                for (ma_execution mode : {MA_EXECUTION_CPU, MA_EXECUTION_AUTO}) {
                    const auto before = exec_info(context.handle);
                    Result out;
                    CHECK(ma_cpu_take(context.handle, &src_view, &idx_view, mode, &out.value) == MA_OK);
                    if (mode == MA_EXECUTION_AUTO) {
                        // n <= 100,003 is below OpKind::Select host-ready threshold (262,144 / 524,288).
                        CHECK(exec_info(context.handle).gpu_operations == before.gpu_operations);
                    }
                    CHECK(out.value.length == n);
                    CHECK(out.value.null_count == expected_nulls);
                    CHECK(bytes(out.value.values) == expected_values);
                    if (expected_nulls == 0) {
                        CHECK(out.value.validity == nullptr);
                    } else {
                        CHECK(out.value.validity != nullptr);
                        CHECK(bytes(out.value.validity) == expected_bitmap);
                    }
                }
            }
        }
    }

    // 2. Earliest-failing-row error precedence across parallel GCD blocks (n = 100,003).
    {
        constexpr uint64_t n = 100003;
        std::vector<int64_t> src_vals(n, 42);
        std::vector<bool> all_true(n, true);
        std::vector<bool> idx_valid(n, true);
        idx_valid[10000] = false; // Null index earlier than row 40000 holding garbage payload must be ignored.

        auto src_buf = make_buffer(context.handle, src_vals);
        auto src_view = view(src_buf.handle, n, 8);

        // Case A: row 40000 is negative (-7), row 50000 is out-of-bounds (n).
        std::vector<int64_t> neg_first(n, 0);
        neg_first[10000] = -999999;
        neg_first[40000] = -7;
        neg_first[50000] = static_cast<int64_t>(n);

        // Case B: row 40000 is out-of-bounds (n + 5), row 50000 is negative (-7).
        std::vector<int64_t> oob_first(n, 0);
        oob_first[10000] = static_cast<int64_t>(n + 999999);
        oob_first[40000] = static_cast<int64_t>(n + 5);
        oob_first[50000] = -7;

        auto idx_mask_raw = packed(idx_valid, 5);
        auto idx_mask_buf = make_buffer(context.handle, idx_mask_raw);

        for (ma_execution mode : {MA_EXECUTION_CPU, MA_EXECUTION_AUTO}) {
            {
                auto idx_buf = make_buffer(context.handle, neg_first);
                auto idx_view = view(idx_buf.handle, n, 8, 0, idx_mask_buf.handle, 5);
                const auto base_mem = memory(context.handle);
                ma_fixed_width_result sentinel{src_buf.handle, idx_buf.handle, 777, 33};
                CHECK(ma_cpu_take(context.handle, &src_view, &idx_view, mode, &sentinel) == MA_EINVAL);
                CHECK(context_error(context.handle).find("negative") != std::string::npos);
                CHECK(sentinel.values == src_buf.handle && sentinel.length == 777 && sentinel.null_count == 33);
                const auto after_mem = memory(context.handle);
                CHECK(after_mem.owned_bytes == base_mem.owned_bytes && after_mem.reserved_bytes == 0);
            }
            {
                auto idx_buf = make_buffer(context.handle, oob_first);
                auto idx_view = view(idx_buf.handle, n, 8, 0, idx_mask_buf.handle, 5);
                const auto base_mem = memory(context.handle);
                ma_fixed_width_result sentinel{src_buf.handle, idx_buf.handle, 888, 44};
                CHECK(ma_cpu_take(context.handle, &src_view, &idx_view, mode, &sentinel) == MA_EINVAL);
                const auto err = context_error(context.handle);
                CHECK(err.find("outside") != std::string::npos || err.find("out of") != std::string::npos);
                CHECK(sentinel.values == src_buf.handle && sentinel.length == 888 && sentinel.null_count == 44);
                const auto after_mem = memory(context.handle);
                CHECK(after_mem.owned_bytes == base_mem.owned_bytes && after_mem.reserved_bytes == 0);
            }

            // Also verify Arrow column take (ma_column_take) distinguishes exact earliest-row diagnostics
            // ("take index is negative" vs "take index is outside the logical values range" vs "null take index").
            auto arrow_mask = packed(idx_valid, 0);
            auto col_src_nullable = import_fixed_arrow(context.handle, "l", true, n, 0, 0, nullptr, src_vals.data());
            auto col_src_nonnull = import_fixed_arrow(context.handle, "l", false, n, 0, 0, nullptr, src_vals.data());
            auto col_neg_first = import_fixed_arrow(context.handle, "l", true, n, 0, 1, arrow_mask.data(), neg_first.data());
            auto col_oob_first = import_fixed_arrow(context.handle, "l", true, n, 0, 1, arrow_mask.data(), oob_first.data());

            ma_column* untouched = col_src_nullable.handle;
            CHECK(ma_column_take(context.handle, col_src_nullable.handle, col_neg_first.handle, mode, &untouched) == MA_EINVAL);
            const auto err_neg = context_error(context.handle);
            CHECK(err_neg.find("negative") != std::string::npos && err_neg.find("outside") == std::string::npos);
            CHECK(untouched == col_src_nullable.handle);

            CHECK(ma_column_take(context.handle, col_src_nullable.handle, col_oob_first.handle, mode, &untouched) == MA_EINVAL);
            const auto err_oob = context_error(context.handle);
            CHECK(err_oob.find("outside") != std::string::npos && err_oob.find("negative") == std::string::npos);
            CHECK(untouched == col_src_nullable.handle);

            // On non-nullable target, row 10000's null index precedes row 40000's negative index -> "null take index".
            CHECK(ma_column_take(context.handle, col_src_nonnull.handle, col_neg_first.handle, mode, &untouched) == MA_EINVAL);
            CHECK(context_error(context.handle).find("null take index") != std::string::npos);
            CHECK(untouched == col_src_nullable.handle);
        }
    }
}

void phase5_exclusive_scan_checks(uint32_t storage_kind) {
    Context context(128ull << 20, storage_kind, MA_CONTEXT_POISON_UNWRITTEN);
    const std::array<uint64_t, 21> scan_sizes{
        0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 257, 4099, 32768, 33000, 100003};

    for (uint64_t n : scan_sizes) {
        std::vector<uint64_t> input(n);
        std::vector<uint64_t> expected_no_total(n);
        uint64_t running = 0;
        for (uint64_t i = 0; i < n; ++i) {
            input[i] = ((i * 1315423911ull + 17ull) & 0xffffull) + (i % 7 == 0 ? 0ull : 3ull);
            expected_no_total[i] = running;
            running += input[i];
        }
        std::vector<uint64_t> expected_with_total = expected_no_total;
        expected_with_total.push_back(running);

        std::vector<uint8_t> raw_bytes(5 + n * sizeof(uint64_t), 0xa5);
        if (n) std::memcpy(raw_bytes.data() + 5, input.data(), n * sizeof(uint64_t));
        auto buf = make_buffer(context.handle, raw_bytes);

        for (uint32_t include_total : {0u, 1u}) {
            for (ma_execution mode : {MA_EXECUTION_CPU, MA_EXECUTION_AUTO}) {
                const auto before = exec_info(context.handle);
                Buffer out;
                CHECK(ma_cpu_exclusive_scan_u64(context.handle, buf.handle, 5, n, include_total, mode, &out.handle) == MA_OK);
                if (mode == MA_EXECUTION_AUTO)
                    CHECK(exec_info(context.handle).gpu_operations == before.gpu_operations);
                CHECK(u64_values(out.handle) == (include_total ? expected_with_total : expected_no_total));
            }
        }
    }

    // Parallel overflow detection at interior block boundaries, cross-block sums, and final element.
    for (uint64_t n : {uint64_t{32768}, uint64_t{100003}}) {
        // Exact UINT64_MAX sum without overflow succeeds.
        {
            std::vector<uint64_t> exact_max(n, 0);
            exact_max[0] = 100;
            exact_max[n / 2] = UINT64_MAX - 125;
            exact_max[n - 1] = 25;
            auto buf = make_buffer(context.handle, exact_max);
            for (uint32_t include_total : {0u, 1u}) {
                Buffer out;
                CHECK(ma_cpu_exclusive_scan_u64(context.handle, buf.handle, 0, n, include_total,
                                                MA_EXECUTION_CPU, &out.handle) == MA_OK);
                const auto got = u64_values(out.handle);
                CHECK(got.size() == n + include_total);
                CHECK(got[0] == 0 && got[n - 1] == UINT64_MAX - 25);
                if (include_total) CHECK(got[n] == UINT64_MAX);
            }
        }

        // 1) Interior single-block overflow, 2) cross-block interior overflow, 3) final-element overflow.
        std::vector<std::vector<uint64_t>> bad_cases(3, std::vector<uint64_t>(n, 0));
        bad_cases[0][500] = UINT64_MAX - 10;
        bad_cases[0][501] = 11;

        bad_cases[1][1023] = UINT64_MAX - 42;
        bad_cases[1][n - 200] = 43;

        bad_cases[2][0] = UINT64_MAX;
        bad_cases[2][n - 1] = 1;

        for (const auto& bad : bad_cases) {
            auto buf = make_buffer(context.handle, bad);
            const auto base_mem = memory(context.handle);
            for (uint32_t include_total : {0u, 1u}) {
                for (ma_execution mode : {MA_EXECUTION_CPU, MA_EXECUTION_AUTO}) {
                    ma_buffer* sentinel = buf.handle;
                    CHECK(ma_cpu_exclusive_scan_u64(context.handle, buf.handle, 0, n, include_total,
                                                    mode, &sentinel) == MA_EOVERFLOW);
                    CHECK(sentinel == buf.handle);
                    const auto after_mem = memory(context.handle);
                    CHECK(after_mem.owned_bytes == base_mem.owned_bytes && after_mem.reserved_bytes == 0);
                }
            }
        }
    }
}

void phase5_sort_stability_checks(uint32_t storage_kind) {
    Context context(128ull << 20, storage_kind, MA_CONTEXT_POISON_UNWRITTEN);
    constexpr uint64_t n = 65537;
    // Modulo 509 yields ~129 ties per key (< 256), so 1-byte occurrence ranks uniquely witness stability!
    constexpr uint32_t num_buckets = 509;

    std::vector<uint32_t> keys32(n);
    std::vector<uint64_t> keys64(n);
    std::vector<uint8_t> tie_rank(n);
    std::vector<uint32_t> seen(num_buckets, 0);
    for (uint64_t i = 0; i < n; ++i) {
        const uint32_t k = static_cast<uint32_t>((i * 73u + (i >> 5) * 19u + 7u) % num_buckets);
        keys32[i] = k;
        keys64[i] = (static_cast<uint64_t>(k) << 20) | static_cast<uint64_t>(k ^ 0x5au);
        tie_rank[i] = static_cast<uint8_t>(seen[k]++);
    }

    std::vector<uint64_t> asc_order(n);
    std::iota(asc_order.begin(), asc_order.end(), uint64_t{0});
    std::stable_sort(asc_order.begin(), asc_order.end(), [&](uint64_t a, uint64_t b) {
        return keys32[a] < keys32[b];
    });

    std::vector<uint64_t> desc_order(n);
    std::iota(desc_order.begin(), desc_order.end(), uint64_t{0});
    std::stable_sort(desc_order.begin(), desc_order.end(), [&](uint64_t a, uint64_t b) {
        return keys32[a] > keys32[b];
    });

    auto k32_buf = make_buffer(context.handle, keys32);
    auto k64_buf = make_buffer(context.handle, keys64);
    auto k32_view = view(k32_buf.handle, n, 4);
    auto k64_view = view(k64_buf.handle, n, 8);

    std::vector<uint32_t> expected_k32(n);
    std::vector<uint64_t> expected_k64(n);
    for (uint64_t i = 0; i < n; ++i) {
        expected_k32[i] = keys32[asc_order[i]];
        expected_k64[i] = keys64[asc_order[i]];
    }

    // 1. ma_cpu_sort_pairs across value_width = 0 (nullptr values -> uint64 positions), 1, 2, 4, 8, 16.
    for (uint32_t val_w : {0u, 1u, 2u, 4u, 8u, 16u}) {
        std::vector<uint8_t> val_in(val_w ? n * val_w : 0);
        std::vector<uint8_t> expected_vals(n * (val_w ? val_w : 8u));
        if (val_w == 0) {
            std::memcpy(expected_vals.data(), asc_order.data(), n * sizeof(uint64_t));
        } else {
            for (uint64_t i = 0; i < n; ++i) {
                val_in[i * val_w] = tie_rank[i];
                for (uint32_t b = 1; b < val_w; ++b)
                    val_in[i * val_w + b] = static_cast<uint8_t>((i >> ((b - 1) * 3)) ^ (b * 37u));
            }
            for (uint64_t i = 0; i < n; ++i)
                std::memcpy(expected_vals.data() + i * val_w, val_in.data() + asc_order[i] * val_w, val_w);
        }

        Buffer val_buf;
        ma_fixed_width_view val_view{};
        if (val_w != 0) {
            val_buf = make_buffer(context.handle, val_in);
            val_view = view(val_buf.handle, n, val_w);
        }

        for (ma_execution mode : {MA_EXECUTION_CPU, MA_EXECUTION_AUTO}) {
            {
                ma_sort_pairs_result res{};
                CHECK(ma_cpu_sort_pairs(context.handle, &k32_view, val_w ? &val_view : nullptr,
                                        12, mode, &res) == MA_OK);
                Buffer sk(res.keys), sv(res.values);
                CHECK(res.length == n);
                CHECK(bytes(sk.handle) == std::vector<uint8_t>(
                    reinterpret_cast<const uint8_t*>(expected_k32.data()),
                    reinterpret_cast<const uint8_t*>(expected_k32.data() + n)));
                CHECK(bytes(sv.handle) == expected_vals);
            }
            {
                ma_sort_pairs_result res{};
                CHECK(ma_cpu_sort_pairs(context.handle, &k64_view, val_w ? &val_view : nullptr,
                                        32, mode, &res) == MA_OK);
                Buffer sk(res.keys), sv(res.values);
                CHECK(res.length == n);
                CHECK(u64_values(sk.handle) == expected_k64);
                CHECK(bytes(sv.handle) == expected_vals);
            }
        }
    }

    // 2. ma_cpu_sort_positions at n = 65537 across ascending/descending, key widths 4/8, and position widths 4/8.
    std::vector<uint32_t> asc_order32(n), desc_order32(n);
    for (uint64_t i = 0; i < n; ++i) {
        asc_order32[i] = static_cast<uint32_t>(asc_order[i]);
        desc_order32[i] = static_cast<uint32_t>(desc_order[i]);
    }
    for (uint32_t order : {MA_SORT_ASCENDING, MA_SORT_DESCENDING}) {
        const auto& ref64 = (order == MA_SORT_ASCENDING) ? asc_order : desc_order;
        const auto& ref32 = (order == MA_SORT_ASCENDING) ? asc_order32 : desc_order32;
        for (uint32_t pos_w : {4u, 8u}) {
            for (ma_execution mode : {MA_EXECUTION_CPU, MA_EXECUTION_AUTO}) {
                Buffer out32, out64;
                CHECK(ma_cpu_sort_positions(context.handle, &k32_view, 12, order, pos_w, mode, &out32.handle) == MA_OK);
                CHECK(ma_cpu_sort_positions(context.handle, &k64_view, 32, order, pos_w, mode, &out64.handle) == MA_OK);
                if (pos_w == 8) {
                    CHECK(u64_values(out32.handle) == ref64);
                    CHECK(u64_values(out64.handle) == ref64);
                } else {
                    const auto raw32 = bytes(out32.handle);
                    const auto raw64 = bytes(out64.handle);
                    CHECK(raw32.size() == n * sizeof(uint32_t));
                    CHECK(std::memcmp(raw32.data(), ref32.data(), raw32.size()) == 0);
                    CHECK(raw32 == raw64);
                }
            }
        }
    }
}

template <class F>
F ref_canonical_tree_sum(const std::vector<F>& values, const std::vector<bool>& valid, uint64_t begin, uint64_t end) {
    std::vector<F> level;
    for (uint64_t block = begin; block < end; block += 64) {
        F partial = -F(0);
        const uint64_t stop = std::min<uint64_t>(end, block + 64);
        for (uint64_t row = block; row < stop; ++row)
            if (valid[row]) partial += values[row];
        level.push_back(partial);
    }
    while (level.size() > 1) {
        std::vector<F> next;
        next.reserve((level.size() + 1) / 2);
        for (size_t i = 0; i + 1 < level.size(); i += 2) next.push_back(level[i] + level[i + 1]);
        if (level.size() & 1u) next.push_back(level.back());
        level = std::move(next);
    }
    const F sum = level.empty() ? F(0) : level[0];
    if (!std::isnan(sum)) return sum;
    if constexpr (sizeof(F) == 4) {
        const uint32_t qnan = 0x7fc00000u;
        F out;
        std::memcpy(&out, &qnan, sizeof(out));
        return out;
    } else {
        const uint64_t qnan = 0x7ff8000000000000ull;
        F out;
        std::memcpy(&out, &qnan, sizeof(out));
        return out;
    }
}

void phase5_segment_checks(uint32_t storage_kind) {
    Context context(128ull << 20, storage_kind, MA_CONTEXT_POISON_UNWRITTEN);
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    const auto next = [&rng] {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return rng;
    };

    // 1. ma_cpu_segment_boundaries across 1, 2, 4, 8, 16-byte keys at NEON & GCD tail sizes (including 65539).
    const std::array<uint64_t, 21> bound_sizes{
        0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 257, 4099, 33000, 65539, 100003};
    for (uint64_t n : bound_sizes) {
        for (uint32_t width : {1u, 2u, 4u, 8u, 16u}) {
            const uint64_t byte_off = 3;
            std::vector<uint8_t> raw_keys(byte_off + n * width, 0x5c);
            std::vector<uint64_t> expected;
            for (uint64_t r = 0; r < n; ++r) {
                uint8_t* cur = raw_keys.data() + byte_off + r * width;
                if (r > 0 && (next() % 4 != 0)) {
                    std::memcpy(cur, cur - width, width);
                } else {
                    if (r > 0) std::memcpy(cur, cur - width, width);
                    else std::memset(cur, 0x11, width);
                    // Flip only the highest byte half the time so multi-byte NEON lane comparisons must check all bytes.
                    const uint32_t flip_byte = (next() & 1u) ? (width - 1u) : static_cast<uint32_t>(next() % width);
                    cur[flip_byte] ^= static_cast<uint8_t>((next() % 254u) + 1u);
                }
                if (r == 0 || std::memcmp(cur, cur - width, width) != 0) expected.push_back(r);
            }
            expected.push_back(n);

            auto buf = make_buffer(context.handle, raw_keys);
            auto k_view = view(buf.handle, n, width, n ? byte_off : 0);
            for (ma_execution mode : {MA_EXECUTION_CPU, MA_EXECUTION_AUTO}) {
                Buffer out;
                CHECK(ma_cpu_segment_boundaries(context.handle, &k_view, mode, &out.handle) == MA_OK);
                CHECK(u64_values(out.handle) == expected);
            }
        }
    }

    // 2. Nullable keys at n = 65539 with odd bit offsets (0, 3, 7, 13) across 1, 2, 4, 8-byte keys via factorize.
    {
        constexpr uint64_t n = 65539;
        struct KeyFmt { const char* fmt; uint32_t width; };
        for (const auto spec : {KeyFmt{"c", 1}, KeyFmt{"s", 2}, KeyFmt{"i", 4}, KeyFmt{"l", 8}}) {
            for (uint64_t bit_off : {0ull, 3ull, 7ull, 13ull}) {
                const uint64_t total = bit_off + n;
                std::vector<uint8_t> val_bytes(total * spec.width, 0);
                std::vector<bool> valid_bits(total, true);
                int64_t null_count = 0;

                std::vector<int64_t> expected_codes_encode(n, -1);
                std::vector<int64_t> expected_codes_mask(n, -1);
                // Use 16 distinct non-null key buckets + nulls so adjacent runs cross NEON & block boundaries.
                std::array<int64_t, 17> code_for_bucket;
                code_for_bucket.fill(-1);
                std::array<int64_t, 16> mask_code_for_bucket;
                mask_code_for_bucket.fill(-1);
                int64_t next_enc = 0, next_mask = 0;

                for (uint64_t r = 0; r < n; ++r) {
                    const uint64_t slot = bit_off + r;
                    const bool is_valid = ((r / 19 + r) % 7) != 0;
                    valid_bits[slot] = is_valid;
                    if (!is_valid) {
                        ++null_count;
                        // Fill null slots with varying garbage bytes to verify validity bitmap masking at odd offsets.
                        val_bytes[slot * spec.width] = static_cast<uint8_t>(r * 13 + 7);
                        if (code_for_bucket[16] < 0) code_for_bucket[16] = next_enc++;
                        expected_codes_encode[r] = code_for_bucket[16];
                        expected_codes_mask[r] = -1;
                    } else {
                        const uint32_t b = static_cast<uint32_t>((r / 23 + (r % 5 == 0 ? 1 : 0)) & 15u);
                        val_bytes[slot * spec.width] = static_cast<uint8_t>(b + 1);
                        if (spec.width > 1) val_bytes[slot * spec.width + spec.width - 1] = static_cast<uint8_t>(b * 3 + 1);
                        if (code_for_bucket[b] < 0) code_for_bucket[b] = next_enc++;
                        if (mask_code_for_bucket[b] < 0) mask_code_for_bucket[b] = next_mask++;
                        expected_codes_encode[r] = code_for_bucket[b];
                        expected_codes_mask[r] = mask_code_for_bucket[b];
                    }
                }
                auto bitmap = packed(valid_bits, 0);
                auto col = import_fixed_arrow(context.handle, spec.fmt, true, static_cast<int64_t>(n),
                                              static_cast<int64_t>(bit_off), null_count, bitmap.data(), val_bytes.data());

                for (uint32_t policy : {uint32_t{MA_FACTORIZE_NULLS_ENCODE}, uint32_t{MA_FACTORIZE_NULLS_SENTINEL}}) {
                    ma_factorize_options opts{};
                    opts.struct_size = sizeof(opts);
                    opts.abi_version = MA_ARROW_ABI_VERSION;
                    opts.order = MA_FACTORIZE_FIRST;
                    opts.null_policy = policy;
                    opts.float_equivalence = MA_FLOAT_EQUIVALENCE_BITWISE;

                    for (ma_execution mode : {MA_EXECUTION_CPU, MA_EXECUTION_AUTO}) {
                        ma_factorize_result res{};
                        CHECK(ma_column_factorize(context.handle, col.handle, &opts, mode, &res) == MA_OK);
                        Column codes_col(res.codes), uniq_col(res.uniques), rep_col(res.representatives);
                        CHECK(res.num_uniques == (policy == MA_FACTORIZE_NULLS_ENCODE ? next_enc : next_mask));
                        ArrowExport exp;
                        CHECK(ma_column_export(codes_col.handle, &exp.array, &exp.schema) == MA_OK);
                        CHECK(exp.array.length == static_cast<int64_t>(n));
                        const auto* got_codes = static_cast<const int64_t*>(exp.array.buffers[1]);
                        const auto& want = (policy == MA_FACTORIZE_NULLS_ENCODE) ? expected_codes_encode : expected_codes_mask;
                        CHECK(std::memcmp(got_codes, want.data(), n * sizeof(int64_t)) == 0);
                    }
                }
            }
        }
    }

    // 3. ma_cpu_segment_reduce: single-segment multi-block (n = 100,000) & multi-segment parallel (n = 100,003).
    {
        constexpr uint64_t n = 100000;
        std::vector<float> f32_vals(n);
        std::vector<double> f64_vals(n);
        std::vector<bool> valid(n);
        for (uint64_t i = 0; i < n; ++i) {
            valid[i] = (next() % 5) != 0;
            const int exp_shift = static_cast<int>(next() % 50) - 25;
            const double mant = static_cast<double>(static_cast<int64_t>(next() % 4096) - 2048);
            f32_vals[i] = (i % 997 == 0) ? std::numeric_limits<float>::denorm_min()
                                         : std::ldexp(static_cast<float>(mant), exp_shift);
            f64_vals[i] = (i % 997 == 0) ? std::numeric_limits<double>::denorm_min()
                                         : std::ldexp(mant, exp_shift * 4);
        }

        const std::vector<uint64_t> single_off{0, n};
        auto single_off_buf = make_buffer(context.handle, single_off);
        auto single_off_view = view(single_off_buf.handle, single_off.size(), 8);
        auto f32_buf = make_buffer(context.handle, f32_vals);
        auto f64_buf = make_buffer(context.handle, f64_vals);

        const float want_f32 = ref_canonical_tree_sum(f32_vals, valid, 0, n);
        const double want_f64 = ref_canonical_tree_sum(f64_vals, valid, 0, n);

        ma_segment_reduce_options f32_opts{sizeof(ma_segment_reduce_options), MA_RUNTIME_ABI_VERSION,
                                           MA_SEGMENT_SUM, MA_VALUE_FLOAT32, 0, 0, 0, {0, 0}};
        ma_segment_reduce_options f64_opts{sizeof(ma_segment_reduce_options), MA_RUNTIME_ABI_VERSION,
                                           MA_SEGMENT_SUM, MA_VALUE_FLOAT64, 0, 0, 0, {0, 0}};

        for (uint64_t bit_off : {0ull, 3ull, 7ull, 13ull}) {
            auto mask_buf = make_buffer(context.handle, packed(valid, bit_off));
            auto f32_view = view(f32_buf.handle, n, 4, 0, mask_buf.handle, bit_off);
            auto f64_view = view(f64_buf.handle, n, 8, 0, mask_buf.handle, bit_off);
            for (ma_execution mode : {MA_EXECUTION_CPU, MA_EXECUTION_AUTO}) {
                Result r32, r64;
                CHECK(ma_cpu_segment_reduce(context.handle, &single_off_view, &f32_view, &f32_opts, mode, &r32.value) == MA_OK);
                CHECK(ma_cpu_segment_reduce(context.handle, &single_off_view, &f64_view, &f64_opts, mode, &r64.value) == MA_OK);
                const auto b32 = bytes(r32.value.values);
                const auto b64 = bytes(r64.value.values);
                CHECK(b32.size() == sizeof(float) && std::memcmp(b32.data(), &want_f32, sizeof(float)) == 0);
                CHECK(b64.size() == sizeof(double) && std::memcmp(b64.data(), &want_f64, sizeof(double)) == 0);
            }
        }

        // Special IEEE-754 multi-block single-segment cases at n = 100,000: -0.0, subnormals, qNaN/sNaN canonicalization.
        {
            // (a) Single -0.0 in block 1215 surrounded by empty/null blocks preserves -0.0!
            std::vector<float> neg_zero_f32(n, 123.0f);
            std::vector<double> neg_zero_f64(n, 456.0);
            std::vector<bool> only_one_valid(n, false);
            only_one_valid[77777] = true;
            neg_zero_f32[77777] = -0.0f;
            neg_zero_f64[77777] = -0.0;

            auto mask = make_buffer(context.handle, packed(only_one_valid, 5));
            auto b32 = make_buffer(context.handle, neg_zero_f32);
            auto b64 = make_buffer(context.handle, neg_zero_f64);
            auto v32 = view(b32.handle, n, 4, 0, mask.handle, 5);
            auto v64 = view(b64.handle, n, 8, 0, mask.handle, 5);

            Result r32, r64;
            CHECK(ma_cpu_segment_reduce(context.handle, &single_off_view, &v32, &f32_opts, MA_EXECUTION_CPU, &r32.value) == MA_OK);
            CHECK(ma_cpu_segment_reduce(context.handle, &single_off_view, &v64, &f64_opts, MA_EXECUTION_CPU, &r64.value) == MA_OK);
            uint32_t u32_bits = 0;
            uint64_t u64_bits = 0;
            std::memcpy(&u32_bits, bytes(r32.value.values).data(), 4);
            std::memcpy(&u64_bits, bytes(r64.value.values).data(), 8);
            CHECK(u32_bits == 0x80000000u);
            CHECK(u64_bits == 0x8000000000000000ull);

            // (b) Subnormals across distant blocks are preserved without FTZ/DAZ flushing.
            std::vector<float> sub_f32(n, -0.0f);
            std::vector<double> sub_f64(n, -0.0);
            std::vector<bool> all_valid(n, true);
            const float f32_den = std::numeric_limits<float>::denorm_min();
            const double f64_den = std::numeric_limits<double>::denorm_min();
            sub_f32[17] = f32_den;
            sub_f32[65000] = f32_den;
            sub_f32[99999] = -f32_den;
            sub_f64[17] = f64_den;
            sub_f64[65000] = f64_den;
            sub_f64[99999] = -f64_den;

            auto sb32 = make_buffer(context.handle, sub_f32);
            auto sb64 = make_buffer(context.handle, sub_f64);
            auto sv32 = view(sb32.handle, n, 4);
            auto sv64 = view(sb64.handle, n, 8);
            Result sr32, sr64;
            CHECK(ma_cpu_segment_reduce(context.handle, &single_off_view, &sv32, &f32_opts, MA_EXECUTION_CPU, &sr32.value) == MA_OK);
            CHECK(ma_cpu_segment_reduce(context.handle, &single_off_view, &sv64, &f64_opts, MA_EXECUTION_CPU, &sr64.value) == MA_OK);
            const float want_sub32 = ref_canonical_tree_sum(sub_f32, all_valid, 0, n);
            const double want_sub64 = ref_canonical_tree_sum(sub_f64, all_valid, 0, n);
            CHECK(std::memcmp(bytes(sr32.value.values).data(), &want_sub32, 4) == 0 && want_sub32 == f32_den);
            CHECK(std::memcmp(bytes(sr64.value.values).data(), &want_sub64, 8) == 0 && want_sub64 == f64_den);

            // (c) Non-canonical sNaN / negative-payload qNaN in late block canonicalizes to 0x7fc00000 / 0x7ff8000000000000.
            uint32_t snan32_bits = 0xffc00123u;
            uint64_t snan64_bits = 0xfff8000000000123ull;
            std::memcpy(&sub_f32[88888], &snan32_bits, 4);
            std::memcpy(&sub_f64[88888], &snan64_bits, 8);
            auto nb32 = make_buffer(context.handle, sub_f32);
            auto nb64 = make_buffer(context.handle, sub_f64);
            auto nv32 = view(nb32.handle, n, 4);
            auto nv64 = view(nb64.handle, n, 8);
            Result nr32, nr64;
            CHECK(ma_cpu_segment_reduce(context.handle, &single_off_view, &nv32, &f32_opts, MA_EXECUTION_CPU, &nr32.value) == MA_OK);
            CHECK(ma_cpu_segment_reduce(context.handle, &single_off_view, &nv64, &f64_opts, MA_EXECUTION_CPU, &nr64.value) == MA_OK);
            std::memcpy(&u32_bits, bytes(nr32.value.values).data(), 4);
            std::memcpy(&u64_bits, bytes(nr64.value.values).data(), 8);
            CHECK(u32_bits == 0x7fc00000u);
            CHECK(u64_bits == 0x7ff8000000000000ull);
        }

        // Checked int64 overflow in multi-block single-segment reduction & null-segment suppression.
        {
            ma_segment_reduce_options i64_sum_opts{sizeof(ma_segment_reduce_options), MA_RUNTIME_ABI_VERSION,
                                                   MA_SEGMENT_SUM, MA_VALUE_INT64, 0, 0, 0, {0, 0}};
            std::vector<int64_t> pos_ovf(n, 0);
            pos_ovf[12] = INT64_MAX - 50;
            pos_ovf[92000] = 51;
            auto pos_buf = make_buffer(context.handle, pos_ovf);
            auto pos_view = view(pos_buf.handle, n, 8);

            std::vector<int64_t> neg_ovf(n, 0);
            neg_ovf[12] = INT64_MIN + 50;
            neg_ovf[92000] = -51;
            auto neg_buf = make_buffer(context.handle, neg_ovf);
            auto neg_view = view(neg_buf.handle, n, 8);

            for (ma_execution mode : {MA_EXECUTION_CPU, MA_EXECUTION_AUTO}) {
                const auto base_mem = memory(context.handle);
                ma_fixed_width_result sentinel{pos_buf.handle, nullptr, 55, 11};
                CHECK(ma_cpu_segment_reduce(context.handle, &single_off_view, &pos_view, &i64_sum_opts, mode, &sentinel) == MA_EOVERFLOW);
                CHECK(context_error(context.handle).find("overflows") != std::string::npos);
                CHECK(sentinel.values == pos_buf.handle && sentinel.length == 55);
                CHECK(ma_cpu_segment_reduce(context.handle, &single_off_view, &neg_view, &i64_sum_opts, mode, &sentinel) == MA_EOVERFLOW);
                const auto after_mem = memory(context.handle);
                CHECK(after_mem.owned_bytes == base_mem.owned_bytes && after_mem.reserved_bytes == 0);
            }

            // If min_count renders the segment null, overflowing valid elements do NOT raise MA_EOVERFLOW.
            std::vector<bool> two_valid(n, false);
            two_valid[12] = true;
            two_valid[92000] = true;
            auto two_mask = make_buffer(context.handle, packed(two_valid, 7));
            auto masked_pos_view = view(pos_buf.handle, n, 8, 0, two_mask.handle, 7);
            auto min3_opts = i64_sum_opts;
            min3_opts.min_count = 3;
            Result null_seg;
            CHECK(ma_cpu_segment_reduce(context.handle, &single_off_view, &masked_pos_view, &min3_opts,
                                        MA_EXECUTION_CPU, &null_seg.value) == MA_OK);
            CHECK(null_seg.value.length == 1 && null_seg.value.null_count == 1);
            CHECK(u64_values(null_seg.value.values) == std::vector<uint64_t>{0});
        }

        // Parallel multi-segment reduction at n = 100,003 across float32, float64, and int64 (sum/min/max).
        {
            constexpr uint64_t mn = 100003;
            const std::array<uint64_t, 12> seg_steps{0, 1, 7, 16, 63, 64, 65, 129, 257, 513, 1025, 4099};
            std::vector<uint64_t> offsets{0};
            size_t step_idx = 0;
            while (offsets.back() < mn) {
                const uint64_t next_off = std::min<uint64_t>(mn, offsets.back() + seg_steps[step_idx % seg_steps.size()]);
                offsets.push_back(next_off);
                ++step_idx;
            }
            const size_t num_segs = offsets.size() - 1;

            std::vector<float> mf32(mn);
            std::vector<double> mf64(mn);
            std::vector<int64_t> mi64(mn);
            std::vector<bool> mvalid(mn);
            for (uint64_t i = 0; i < mn; ++i) {
                mvalid[i] = (next() % 4) != 0;
                const int64_t v = static_cast<int64_t>(next() % 20001) - 10000;
                mi64[i] = v;
                mf32[i] = std::ldexp(static_cast<float>(v), static_cast<int>(i % 17) - 8);
                mf64[i] = std::ldexp(static_cast<double>(v), static_cast<int>(i % 31) - 15);
            }

            auto off_buf = make_buffer(context.handle, offsets);
            auto off_view = view(off_buf.handle, offsets.size(), 8);
            auto m_mask = make_buffer(context.handle, packed(mvalid, 13));
            auto b_mf32 = make_buffer(context.handle, mf32);
            auto b_mf64 = make_buffer(context.handle, mf64);
            auto b_mi64 = make_buffer(context.handle, mi64);
            auto v_mf32 = view(b_mf32.handle, mn, 4, 0, m_mask.handle, 13);
            auto v_mf64 = view(b_mf64.handle, mn, 8, 0, m_mask.handle, 13);
            auto v_mi64 = view(b_mi64.handle, mn, 8, 0, m_mask.handle, 13);

            ma_segment_reduce_options mf32_opts = f32_opts;
            mf32_opts.min_count = 2;
            ma_segment_reduce_options mf64_opts = f64_opts;
            mf64_opts.min_count = 2;

            Result rf32, rf64;
            CHECK(ma_cpu_segment_reduce(context.handle, &off_view, &v_mf32, &mf32_opts, MA_EXECUTION_AUTO, &rf32.value) == MA_OK);
            CHECK(ma_cpu_segment_reduce(context.handle, &off_view, &v_mf64, &mf64_opts, MA_EXECUTION_AUTO, &rf64.value) == MA_OK);
            const auto got_f32 = bytes(rf32.value.values);
            const auto got_f64 = bytes(rf64.value.values);
            const auto got_v32 = bytes(rf32.value.validity);
            const auto got_v64 = bytes(rf64.value.validity);

            uint64_t expected_nulls = 0;
            for (size_t s = 0; s < num_segs; ++s) {
                const uint64_t beg = offsets[s], end = offsets[s + 1];
                uint64_t cnt = 0;
                for (uint64_t r = beg; r < end; ++r) cnt += mvalid[r];
                const bool is_null = cnt < 2;
                expected_nulls += is_null;
                const float exp32 = is_null ? 0.0f : ref_canonical_tree_sum(mf32, mvalid, beg, end);
                const double exp64 = is_null ? 0.0 : ref_canonical_tree_sum(mf64, mvalid, beg, end);
                CHECK(std::memcmp(got_f32.data() + s * 4, &exp32, 4) == 0);
                CHECK(std::memcmp(got_f64.data() + s * 8, &exp64, 8) == 0);
                CHECK(ma::detail::cpu::bit(got_v32.data(), s) == !is_null);
                CHECK(ma::detail::cpu::bit(got_v64.data(), s) == !is_null);
            }
            CHECK(rf32.value.null_count == expected_nulls && rf64.value.null_count == expected_nulls);

            for (uint32_t op : {uint32_t{MA_SEGMENT_SUM}, uint32_t{MA_SEGMENT_MIN}, uint32_t{MA_SEGMENT_MAX}}) {
                ma_segment_reduce_options iopts{sizeof(ma_segment_reduce_options), MA_RUNTIME_ABI_VERSION,
                                                op, MA_VALUE_INT64, 2, 0, 0, {0, 0}};
                Result ri;
                CHECK(ma_cpu_segment_reduce(context.handle, &off_view, &v_mi64, &iopts, MA_EXECUTION_CPU, &ri.value) == MA_OK);
                const auto got_i64 = bytes(ri.value.values);
                for (size_t s = 0; s < num_segs; ++s) {
                    const uint64_t beg = offsets[s], end = offsets[s + 1];
                    uint64_t cnt = 0;
                    int64_t acc = 0;
                    for (uint64_t r = beg; r < end; ++r) {
                        if (!mvalid[r]) continue;
                        if (op == MA_SEGMENT_SUM) acc += mi64[r];
                        else if (cnt == 0 || (op == MA_SEGMENT_MIN ? mi64[r] < acc : mi64[r] > acc)) acc = mi64[r];
                        ++cnt;
                    }
                    const int64_t exp_val = (cnt < 2) ? 0 : acc;
                    int64_t got_val = 0;
                    std::memcpy(&got_val, got_i64.data() + s * 8, 8);
                    CHECK(got_val == exp_val);
                }
            }
        }
    }
}

void phase5_parallel_cpu_and_auto_checks(uint32_t storage_kind) {
    phase5_take_and_precedence_checks(storage_kind);
    phase5_exclusive_scan_checks(storage_kind);
    phase5_sort_stability_checks(storage_kind);
    phase5_segment_checks(storage_kind);
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--metal") == 0) {
        metal_input_checks();
        phase5_parallel_cpu_and_auto_checks(MA_BUFFER_METAL);
        std::puts("Native CPU primitives over ready shared Metal buffers passed");
        return 0;
    }
    scan_checks();
    sliced_take_checks();
    take_failure_and_empty_checks();
    deterministic_reference_checks();
    bit_helper_checks();
    phase5_parallel_cpu_and_auto_checks(MA_BUFFER_CPU);
    std::puts("Native CPU checked scan, fixed-width take and bitmap helper checks passed (no Metal)");
}

