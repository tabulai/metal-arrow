// Forced-GPU routes against the native CPU routes: identical results,
// statuses, messages and accounting, with execution counters proving which
// route ran. Contexts poison storage that routes promise to overwrite, so an
// unwritten output byte shows up as a difference. ctest also runs this under
// the Metal API and shader validators.
#include "ma_runtime.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s failed line %d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

namespace {
using Bytes = std::vector<uint8_t>;
uint64_t comparisons = 0;

struct Context {
    ma_context* handle = nullptr;
    explicit Context(uint32_t kind = MA_BUFFER_METAL, uint64_t limit = 4ull << 30) {
        ma_context_options options{};
        options.struct_size = sizeof(options);
        options.abi_version = MA_RUNTIME_ABI_VERSION;
        options.storage_kind = kind;
        options.flags = MA_CONTEXT_POISON_UNWRITTEN;
        options.memory_limit_bytes = limit;
        CHECK(ma_context_create(&options, &handle) == MA_OK);
    }
    ~Context() { ma_context_release(handle); }
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
};
struct Buffer {
    ma_buffer* handle = nullptr;
    Buffer() = default;
    Buffer(Buffer&& other) noexcept : handle(std::exchange(other.handle, nullptr)) {}
    Buffer& operator=(Buffer&& other) noexcept {
        std::swap(handle, other.handle);
        return *this;
    }
    ~Buffer() { ma_buffer_release(handle); }
};

std::string diagnostic(ma_context* ctx) {
    char text[512];
    CHECK(ma_context_error_copy(ctx, text, sizeof(text)) == MA_OK);
    return text;
}
ma_memory_info memory(ma_context* ctx) {
    ma_memory_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_memory_info(ctx, &info) == MA_OK);
    return info;
}
ma_execution_info counters(ma_context* ctx) {
    ma_execution_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_execution_info(ctx, &info) == MA_OK);
    return info;
}
bool same_counters(const ma_execution_info& left, const ma_execution_info& right) {
    return left.gpu_operations == right.gpu_operations && left.gpu_command_buffers == right.gpu_command_buffers &&
           left.gpu_dispatches == right.gpu_dispatches && left.gpu_time_ns == right.gpu_time_ns;
}
Bytes bytes(const ma_buffer* buffer) {
    const void* data = nullptr;
    uint64_t size = 0;
    CHECK(ma_buffer_data(buffer, &data, &size) == MA_OK);
    const auto* begin = static_cast<const uint8_t*>(data);
    return size ? Bytes(begin, begin + size) : Bytes{};
}
template<class T> std::vector<T> as(const Bytes& raw) {
    CHECK(raw.size() % sizeof(T) == 0);
    std::vector<T> result(raw.size() / sizeof(T));
    if (!raw.empty()) std::memcpy(result.data(), raw.data(), raw.size());
    return result;
}
// The data follows `front` filler bytes, so views exercise values_offset.
Buffer upload(ma_context* ctx, const void* data, uint64_t size, uint64_t front = 0) {
    Bytes raw(static_cast<size_t>(front + size), 0xa5);
    if (size) std::memcpy(raw.data() + front, data, static_cast<size_t>(size));
    Buffer result;
    CHECK(ma_buffer_copy_from_host(ctx, raw.data(), raw.size(), &result.handle) == MA_OK);
    return result;
}
template<class T> Buffer upload(ma_context* ctx, const std::vector<T>& values, uint64_t front = 0) {
    return upload(ctx, values.data(), values.size() * sizeof(T), front);
}
Buffer slice(const Buffer& source, uint64_t offset) {
    const void* data = nullptr;
    uint64_t size = 0;
    CHECK(ma_buffer_data(source.handle, &data, &size) == MA_OK);
    Buffer result;
    CHECK(ma_buffer_slice(source.handle, offset, size - offset, &result.handle) == MA_OK);
    return result;
}
ma_fixed_width_view view(const Buffer* values, uint64_t length, uint32_t width, uint64_t offset = 0,
                         const Buffer* validity = nullptr, uint64_t bit_offset = 0) {
    ma_fixed_width_view result{};
    result.struct_size = sizeof(result);
    result.abi_version = MA_RUNTIME_ABI_VERSION;
    result.values = values ? values->handle : nullptr;
    result.validity = validity ? validity->handle : nullptr;
    result.values_offset = offset;
    result.validity_bit_offset = bit_offset;
    result.length = length;
    result.byte_width = width;
    return result;
}
// LSB-first validity after `offset` leading bits. Bits outside the range are
// set, so a route that reads past its range sees wrong validity.
Bytes pack(const std::vector<bool>& valid, uint64_t offset) {
    Bytes result(static_cast<size_t>((offset + valid.size() + 7) / 8 + 1), 0xff);
    for (uint64_t row = 0; row < valid.size(); ++row)
        if (!valid[row]) result[(offset + row) / 8] &= static_cast<uint8_t>(~(1u << ((offset + row) % 8)));
    return result;
}

ma_buffer* const sentinel_a = reinterpret_cast<ma_buffer*>(uintptr_t{0x1110});
ma_buffer* const sentinel_b = reinterpret_cast<ma_buffer*>(uintptr_t{0x2220});

// One route's observable result: status, diagnostic and every output's bytes.
struct Outcome {
    ma_status status = MA_OK;
    std::string message;
    std::vector<Bytes> outputs;
    std::vector<bool> present;
    uint64_t length = 0, null_count = 0;
    bool operator==(const Outcome&) const = default;
    void keep(ma_buffer* buffer) {
        present.push_back(buffer != nullptr);
        outputs.push_back(buffer ? bytes(buffer) : Bytes{});
        ma_buffer_release(buffer);
    }
};
Outcome take(ma_context* ctx, const ma_fixed_width_view& values, const ma_fixed_width_view& indices,
             ma_execution mode) {
    ma_fixed_width_result result{sentinel_a, sentinel_b, 313, 17};
    Outcome outcome;
    outcome.status = ma_cpu_take(ctx, &values, &indices, mode, &result);
    if (outcome.status != MA_OK) {
        outcome.message = diagnostic(ctx);
        CHECK(result.values == sentinel_a && result.validity == sentinel_b);
        CHECK(result.length == 313 && result.null_count == 17);
        return outcome;
    }
    outcome.length = result.length;
    outcome.null_count = result.null_count;
    outcome.keep(result.values);
    outcome.keep(result.validity);
    return outcome;
}
Outcome scan(ma_context* ctx, const Buffer& values, uint64_t byte_offset, uint64_t length, uint32_t total,
             ma_execution mode) {
    ma_buffer* result = sentinel_a;
    Outcome outcome;
    outcome.status = ma_cpu_exclusive_scan_u64(ctx, values.handle, byte_offset, length, total, mode, &result);
    if (outcome.status != MA_OK) {
        outcome.message = diagnostic(ctx);
        CHECK(result == sentinel_a);
        return outcome;
    }
    outcome.keep(result);
    return outcome;
}
Outcome sort(ma_context* ctx, const ma_fixed_width_view& keys, const ma_fixed_width_view* values, uint32_t bits,
             ma_execution mode) {
    ma_sort_pairs_result result{sentinel_a, sentinel_b, 313};
    Outcome outcome;
    outcome.status = ma_cpu_sort_pairs(ctx, &keys, values, bits, mode, &result);
    if (outcome.status != MA_OK) {
        outcome.message = diagnostic(ctx);
        CHECK(result.keys == sentinel_a && result.values == sentinel_b && result.length == 313);
        return outcome;
    }
    outcome.length = result.length;
    outcome.keep(result.keys);
    outcome.keep(result.values);
    return outcome;
}
Outcome invert(ma_context* ctx, const ma_fixed_width_view& permutation, ma_execution mode) {
    ma_buffer* result = sentinel_a;
    Outcome outcome;
    outcome.status = ma_cpu_invert_permutation(ctx, &permutation, mode, &result);
    if (outcome.status != MA_OK) {
        outcome.message = diagnostic(ctx);
        CHECK(result == sentinel_a);
        return outcome;
    }
    outcome.keep(result);
    return outcome;
}

void explain(const Outcome& cpu, const Outcome& gpu) {
    std::fprintf(stderr, "CPU %d '%s' / GPU %d '%s'\n", cpu.status, cpu.message.c_str(), gpu.status,
                 gpu.message.c_str());
    for (size_t output = 0; output < std::min(cpu.outputs.size(), gpu.outputs.size()); ++output) {
        const auto& left = cpu.outputs[output];
        const auto& right = gpu.outputs[output];
        if (left.size() != right.size()) {
            std::fprintf(stderr, "output %zu: %zu vs %zu bytes\n", output, left.size(), right.size());
            continue;
        }
        const auto difference = std::mismatch(left.begin(), left.end(), right.begin());
        if (difference.first != left.end())
            std::fprintf(stderr, "output %zu: first difference at byte %td (%u vs %u)\n", output,
                         difference.first - left.begin(), *difference.first, *difference.second);
    }
}
// CPU, then forced GPU: identical outcomes. The CPU route leaves the GPU
// counters alone, a completed GPU route adds one operation, and neither
// leaks storage or reservations.
template<class Run> Outcome differential(ma_context* ctx, Run&& run) {
    const auto baseline = memory(ctx);
    const auto before = counters(ctx);
    const Outcome cpu = run(MA_EXECUTION_CPU);
    const auto middle = counters(ctx);
    CHECK(same_counters(before, middle));
    const Outcome gpu = run(MA_EXECUTION_GPU);
    const auto after = counters(ctx);
    if (!(gpu == cpu)) {
        explain(cpu, gpu);
        CHECK(gpu == cpu);
    }
    CHECK(after.gpu_operations == middle.gpu_operations + (gpu.status == MA_OK ? 1 : 0));
    const auto end = memory(ctx);
    CHECK(end.owned_bytes == baseline.owned_bytes && end.reserved_bytes == 0);
    CHECK(end.allocation_count == baseline.allocation_count);
    ++comparisons;
    return gpu;
}
// The CPU route succeeds, while forced GPU fails before any GPU work or
// allocation, leaving outputs unchanged.
template<class Run> void gpu_rejects(ma_context* ctx, Run&& run, ma_status status, const char* message) {
    CHECK(run(MA_EXECUTION_CPU).status == MA_OK);
    const auto baseline = memory(ctx);
    const auto before = counters(ctx);
    const Outcome gpu = run(MA_EXECUTION_GPU);
    if (gpu.status != status || gpu.message != message) {
        std::fprintf(stderr, "GPU %d '%s', expected %d '%s'\n", gpu.status, gpu.message.c_str(), status, message);
        CHECK(false);
    }
    const auto after = counters(ctx);
    CHECK(same_counters(before, after));
    // A cached reuse would leave owned bytes, allocations and peak unchanged.
    CHECK(after.native_allocations == before.native_allocations && after.cached_reuses == before.cached_reuses &&
          after.host_fill_bytes == before.host_fill_bytes);
    const auto end = memory(ctx);
    CHECK(end.owned_bytes == baseline.owned_bytes && end.reserved_bytes == 0);
    CHECK(end.allocation_count == baseline.allocation_count && end.peak_bytes == baseline.peak_bytes);
}

void scan_routes() {
    Context ctx;
    std::mt19937_64 rng(417);
    const uint64_t sizes[] = {1, 2, 3, 4, 5, 31, 32, 33, 255, 1023, 1024, 1025, 4097,
                              262143, 262144, 262145, 600001, (1u << 20) + 3};
    for (const uint64_t n : sizes) {
        for (const bool large : {false, true}) {
            // Large values bring the total near 2^64 without exceeding it.
            std::uniform_int_distribution<uint64_t> pick(0, large ? UINT64_MAX / n : (1u << 20));
            std::vector<uint64_t> values(n);
            for (auto& value : values) value = pick(rng);
            const auto input = upload(ctx.handle, values, 16);
            for (const uint32_t total : {0u, 1u}) {
                const auto result = differential(ctx.handle, [&](ma_execution mode) {
                    return scan(ctx.handle, input, 16, n, total, mode);
                });
                CHECK(result.status == MA_OK);
                const auto prefixes = as<uint64_t>(result.outputs[0]);
                CHECK(prefixes.size() == n + total);
                uint64_t prefix = 0;
                for (uint64_t row = 0; row < n; ++row) {
                    CHECK(prefixes[row] == prefix);
                    prefix += values[row];
                }
                if (total) CHECK(prefixes[n] == prefix);
            }
        }
    }

    // Element offsets combine the buffer's slice offset and the byte offset.
    std::vector<uint64_t> values(5000);
    std::iota(values.begin(), values.end(), uint64_t{1});
    const auto whole = upload(ctx.handle, values);
    for (const uint64_t slice_offset : {0, 4, 8, 24}) {
        const auto sliced = slice(whole, slice_offset);
        for (const uint64_t byte_offset : {0, 4, 8, 12, 16}) {
            const auto run = [&](ma_execution mode) { return scan(ctx.handle, sliced, byte_offset, 4000, 1, mode); };
            if ((slice_offset + byte_offset) % 8)
                gpu_rejects(ctx.handle, run, MA_ENOTSUP, "GPU routes require element-aligned value offsets");
            else
                CHECK(differential(ctx.handle, run).status == MA_OK);
        }
    }

    // Overflow anywhere fails without a result, including totals that wrap
    // back to small values, while an exact UINT64_MAX total is valid.
    const auto expect = [&](const std::vector<uint64_t>& input, ma_status status) {
        const auto buffer = upload(ctx.handle, input);
        for (const uint32_t total : {0u, 1u}) {
            const auto result = differential(ctx.handle, [&](ma_execution mode) {
                return scan(ctx.handle, buffer, 0, input.size(), total, mode);
            });
            CHECK(result.status == status);
            if (status == MA_EOVERFLOW) CHECK(result.message == "uint64 scan total overflow");
        }
    };
    const uint64_t half = uint64_t{1} << 63;
    expect({UINT64_MAX, 1}, MA_EOVERFLOW);                        // within one thread
    expect(std::vector<uint64_t>(32, uint64_t{1} << 59), MA_EOVERFLOW); // across lanes, wraps to zero
    std::vector<uint64_t> spread(1024);
    spread[0] = spread[1023] = half; // across SIMD groups of one tile
    expect(spread, MA_EOVERFLOW);
    spread.assign(2048, 0);
    spread[0] = spread[2047] = half; // across tiles
    expect(spread, MA_EOVERFLOW);
    spread.assign(300 * 1024, 0);
    spread[5] = half;
    spread[299 * 1024] = half + 7; // across tile-sum rounds, wraps to 7
    expect(spread, MA_EOVERFLOW);
    expect({half, half, half}, MA_EOVERFLOW);
    expect({UINT64_MAX - 5, 5}, MA_OK);
    spread.assign(3000, 0);
    spread[0] = UINT64_MAX - 1;
    spread[2999] = 1;
    expect(spread, MA_OK);

    const auto empty = upload(ctx.handle, std::vector<uint64_t>{});
    for (const uint32_t total : {0u, 1u}) {
        const auto result = differential(ctx.handle, [&](ma_execution mode) {
            return scan(ctx.handle, empty, 0, 0, total, mode);
        });
        CHECK(result.status == MA_OK && result.outputs[0] == Bytes(total * 8, 0));
    }
}

void take_routes() {
    Context ctx;
    std::mt19937_64 rng(2026);
    struct Shape { uint64_t source, rows; };
    const Shape shapes[] = {{1, 1}, {5, 33}, {100, 257}, {5000, 65537}, {3, 1000}};
    for (const uint32_t width : {1u, 2u, 4u, 8u, 16u}) {
        for (const auto& shape : shapes) {
            for (int nulls = 0; nulls < 4; ++nulls) {
                Bytes payload(static_cast<size_t>(shape.source * width));
                for (auto& byte : payload) byte = static_cast<uint8_t>(rng());
                std::vector<bool> source_valid(shape.source), index_valid(shape.rows);
                for (auto&& valid : source_valid) valid = !(nulls & 2) || rng() % 10 < 7;
                std::vector<int64_t> indices(shape.rows);
                for (uint64_t row = 0; row < shape.rows; ++row) {
                    index_valid[row] = !(nulls & 1) || rng() % 10 < 8;
                    // Null index payloads are arbitrary and must never be dereferenced.
                    const int64_t garbage[] = {INT64_MIN, -1, static_cast<int64_t>(shape.source) + 3};
                    indices[row] = index_valid[row] ? static_cast<int64_t>(rng() % shape.source) : garbage[row % 3];
                }
                const uint64_t front = width * (1 + rng() % 3), index_front = 8 * (rng() % 3);
                const uint64_t source_bit = rng() % 13, index_bit = rng() % 13;
                const auto source = upload(ctx.handle, payload.data(), payload.size(), front);
                const auto index_values = upload(ctx.handle, indices, index_front);
                const auto source_bits = upload(ctx.handle, pack(source_valid, source_bit));
                const auto index_bits = upload(ctx.handle, pack(index_valid, index_bit));
                const auto values_view = view(&source, shape.source, width, front, nulls & 2 ? &source_bits : nullptr,
                                              source_bit);
                const auto index_view = view(&index_values, shape.rows, 8, index_front,
                                             nulls & 1 ? &index_bits : nullptr, index_bit);
                const auto result = differential(ctx.handle, [&](ma_execution mode) {
                    return take(ctx.handle, values_view, index_view, mode);
                });
                CHECK(result.status == MA_OK && result.length == shape.rows);
                uint64_t expected_nulls = 0;
                for (uint64_t row = 0; row < shape.rows; ++row)
                    expected_nulls += !index_valid[row] || !source_valid[static_cast<uint64_t>(indices[row])];
                CHECK(result.null_count == expected_nulls && result.present[1] == (expected_nulls != 0));
            }
        }
    }

    // Slices move every buffer inside its resource; validity offsets are bits.
    std::vector<uint64_t> numbers(64);
    std::iota(numbers.begin(), numbers.end(), uint64_t{100});
    std::vector<bool> valid(64);
    for (size_t row = 0; row < valid.size(); ++row) valid[row] = row % 3 != 0;
    const auto number_buffer = upload(ctx.handle, numbers, 24);
    const auto valid_buffer = upload(ctx.handle, pack(valid, 13), 5);
    const auto index_buffer = upload(ctx.handle, std::vector<int64_t>{63, 0, 5, 7, 6, 62}, 16);
    const auto sliced_numbers = slice(number_buffer, 8), sliced_valid = slice(valid_buffer, 3);
    const auto sliced_indices = slice(index_buffer, 8);
    const auto sliced_view = view(&sliced_numbers, 64, 8, 16, &sliced_valid, 2 * 8 + 13);
    const auto sliced_index_view = view(&sliced_indices, 6, 8, 8);
    const auto sliced_result = differential(ctx.handle, [&](ma_execution mode) {
        return take(ctx.handle, sliced_view, sliced_index_view, mode);
    });
    CHECK(sliced_result.status == MA_OK && sliced_result.null_count == 3);
    CHECK(as<uint64_t>(sliced_result.outputs[0]) == std::vector<uint64_t>({0, 0, 105, 107, 0, 162}));

    // All rows valid despite validity buffers: no output bitmap.
    const auto all_valid = upload(ctx.handle, Bytes(16, 0xff));
    const auto valid_view = view(&number_buffer, 64, 8, 24, &all_valid, 3);
    const auto valid_index_view = view(&index_buffer, 6, 8, 16, &all_valid, 1);
    const auto no_bitmap = differential(ctx.handle, [&](ma_execution mode) {
        return take(ctx.handle, valid_view, valid_index_view, mode);
    });
    CHECK(no_bitmap.status == MA_OK && no_bitmap.null_count == 0 && !no_bitmap.present[1]);

    // Empty sources: all-null selections succeed, any valid index fails.
    const auto none = upload(ctx.handle, Bytes{0});
    const auto null_indices = upload(ctx.handle, std::vector<int64_t>{9, -4, 0});
    const auto empty_source = view(nullptr, 0, 4);
    const auto all_null = differential(ctx.handle, [&](ma_execution mode) {
        return take(ctx.handle, empty_source, view(&null_indices, 3, 8, 0, &none), mode);
    });
    CHECK(all_null.status == MA_OK && all_null.null_count == 3 && all_null.outputs[0] == Bytes(12, 0));
    const auto rejected = differential(ctx.handle, [&](ma_execution mode) {
        return take(ctx.handle, empty_source, view(&null_indices, 3, 8), mode);
    });
    CHECK(rejected.status == MA_EINVAL &&
          rejected.message == "take index is negative or outside the logical source range");
    const auto empty_rows = differential(ctx.handle, [&](ma_execution mode) {
        return take(ctx.handle, view(&number_buffer, 64, 8, 24), view(nullptr, 0, 8), mode);
    });
    CHECK(empty_rows.status == MA_OK && empty_rows.length == 0 && empty_rows.outputs[0].empty());

    // Out-of-range indices fail at any position, before outputs exist (both non-null
    // ma_take_check_gather and nullable ma_take_check paths).
    for (const int64_t bad : {int64_t{-1}, int64_t{64}, INT64_MIN, INT64_MAX}) {
        std::vector<int64_t> indices(3000, 7);
        indices[2999 - static_cast<size_t>(rng() % 3000)] = bad;
        const auto bad_buffer = upload(ctx.handle, indices);
        const auto outcome = differential(ctx.handle, [&](ma_execution mode) {
            return take(ctx.handle, view(&number_buffer, 64, 8, 24), view(&bad_buffer, 3000, 8), mode);
        });
        CHECK(outcome.status == MA_EINVAL);
        const auto nullable_outcome = differential(ctx.handle, [&](ma_execution mode) {
            return take(ctx.handle, valid_view, view(&bad_buffer, 3000, 8), mode);
        });
        CHECK(nullable_outcome.status == MA_EINVAL);
    }

    // The GPU addresses whole elements only; the CPU reads any byte offset.
    const auto aligned_indices = upload(ctx.handle, std::vector<int64_t>{1, 0, 2});
    const auto odd_indices = upload(ctx.handle, std::vector<int64_t>{1, 0, 2}, 4);
    gpu_rejects(ctx.handle, [&](ma_execution mode) {
        return take(ctx.handle, view(&number_buffer, 64, 4, 26), view(&aligned_indices, 3, 8), mode);
    }, MA_ENOTSUP, "GPU routes require element-aligned value offsets");
    gpu_rejects(ctx.handle, [&](ma_execution mode) {
        return take(ctx.handle, view(&number_buffer, 64, 8, 24), view(&odd_indices, 3, 8, 4), mode);
    }, MA_ENOTSUP, "GPU routes require element-aligned value offsets");
    gpu_rejects(ctx.handle, [&](ma_execution mode) {
        return take(ctx.handle, view(&number_buffer, 30, 16, 24), view(&aligned_indices, 3, 8), mode);
    }, MA_ENOTSUP, "GPU routes require element-aligned value offsets");
}

// Keys within `bits` bits following a pattern that controls which digits vary.
std::vector<uint64_t> sort_keys(std::mt19937_64& rng, uint64_t count, uint32_t bits, int pattern) {
    const uint64_t mask = bits == 64 ? UINT64_MAX : (uint64_t{1} << bits) - 1;
    const uint32_t top = (bits - 1) / 8 * 8; // lowest bit of the most significant digit
    std::vector<uint64_t> keys(count);
    const uint64_t constant = rng() & mask;
    const uint64_t few[] = {rng() & mask, rng() & mask, rng() & mask};
    for (auto& key : keys) {
        const uint64_t random = rng() & mask;
        switch (pattern) {
            case 1: key = constant; break;                                     // every digit shared
            case 2: key = few[rng() % 3]; break;                              // three distinct keys
            case 3: key = (random >> top << top) | (constant & ((uint64_t{1} << top) - 1)); break; // top digit only
            case 4: { // lowest and top digits vary, middle digits shared
                const uint64_t low = top ? 0xff : 0;
                key = (random & (low | (mask >> top << top))) | (constant & ~(low | (mask >> top << top)) & mask);
                break;
            }
            default: key = random;
        }
    }
    if (pattern == 5) std::sort(keys.begin(), keys.end());
    if (pattern == 6) std::sort(keys.rbegin(), keys.rend());
    return keys;
}

void sort_routes() {
    Context ctx;
    std::mt19937_64 rng(31);
    const uint64_t counts[] = {1, 2, 255, 257, 4095, 4096, 4097, 12289, 100003};
    const uint32_t value_widths[] = {0, 1, 2, 4, 8, 16}; // 0: sorting permutation
    size_t variant = 0;
    for (const uint32_t key_width : {4u, 8u}) {
        const std::vector<uint32_t> bit_choices = key_width == 4 ? std::vector<uint32_t>{1, 8, 9, 17, 31, 32}
                                                                 : std::vector<uint32_t>{1, 8, 17, 33, 48, 63, 64};
        for (const uint32_t bits : bit_choices) {
            for (const uint64_t count : counts) {
                for (int pattern = 0; pattern < 7; ++pattern) {
                    const uint32_t value_width = value_widths[variant++ % 6];
                    const auto keys = sort_keys(rng, count, bits, pattern);
                    Bytes key_bytes(static_cast<size_t>(count * key_width));
                    for (uint64_t row = 0; row < count; ++row)
                        std::memcpy(key_bytes.data() + row * key_width, &keys[row], key_width);
                    Bytes value_bytes(static_cast<size_t>(count * value_width));
                    for (auto& byte : value_bytes) byte = static_cast<uint8_t>(rng());
                    const uint64_t key_front = key_width * (rng() % 3), value_front = value_width * (rng() % 3);
                    const auto key_buffer = upload(ctx.handle, key_bytes.data(), key_bytes.size(), key_front);
                    const auto value_buffer = upload(ctx.handle, value_bytes.data(), value_bytes.size(), value_front);
                    const auto key_view = view(&key_buffer, count, key_width, key_front);
                    const auto value_view = view(&value_buffer, count, value_width, value_front);
                    const auto result = differential(ctx.handle, [&](ma_execution mode) {
                        return sort(ctx.handle, key_view, value_width ? &value_view : nullptr, bits, mode);
                    });
                    CHECK(result.status == MA_OK && result.length == count);
                    // Independently: sorted keys; positions are a stable sorting permutation.
                    std::vector<uint64_t> sorted(count);
                    for (uint64_t row = 0; row < count; ++row)
                        std::memcpy(&sorted[row], result.outputs[0].data() + row * key_width, key_width);
                    CHECK(std::is_sorted(sorted.begin(), sorted.end()));
                    if (!value_width) {
                        const auto positions = as<uint64_t>(result.outputs[1]);
                        for (uint64_t row = 0; row < count; ++row) {
                            CHECK(keys[positions[row]] == sorted[row]);
                            if (row) CHECK(sorted[row - 1] < sorted[row] || positions[row - 1] < positions[row]);
                        }
                    }
                }
            }
        }
    }

    // More than 1024 radix tiles: offset scans span several tile-sum rounds.
    const uint64_t many = 4096 * 1025 + 5;
    const auto big_keys = sort_keys(rng, many, 32, 0);
    std::vector<uint32_t> narrow(big_keys.begin(), big_keys.end());
    const auto big_buffer = upload(ctx.handle, narrow);
    const auto big = differential(ctx.handle, [&](ma_execution mode) {
        return sort(ctx.handle, view(&big_buffer, many, 4), nullptr, 32, mode);
    });
    CHECK(big.status == MA_OK && big.length == many);
    // The key-bit check strides too: a violation beyond the first 1024 tiles.
    for (auto& key : narrow) key &= 0x7fffffffu;
    narrow[4096 * 1024 + 3] = 1u << 31;
    const auto late_buffer = upload(ctx.handle, narrow);
    const auto late = differential(ctx.handle, [&](ma_execution mode) {
        return sort(ctx.handle, view(&late_buffer, many, 4), nullptr, 31, mode);
    });
    CHECK(late.status == MA_EINVAL && late.message == "sort key has bits above key_bits");

    // A key above key_bits fails wherever it is, before outputs exist.
    for (const uint64_t position : {uint64_t{0}, uint64_t{4096}, uint64_t{9999}}) {
        auto keys = sort_keys(rng, 10000, 12, 0);
        keys[position] = uint64_t{1} << 12;
        const auto buffer = upload(ctx.handle, keys);
        const auto outcome = differential(ctx.handle, [&](ma_execution mode) {
            return sort(ctx.handle, view(&buffer, 10000, 8), nullptr, 12, mode);
        });
        CHECK(outcome.status == MA_EINVAL && outcome.message == "sort key has bits above key_bits");
    }
    // Structural checks precede the route; the GPU addresses whole elements.
    const auto small = upload(ctx.handle, std::vector<uint64_t>{3, 1, 2, 0});
    const auto payload = upload(ctx.handle, Bytes(80, 7));
    const auto structural = differential(ctx.handle, [&](ma_execution mode) {
        return sort(ctx.handle, view(&small, 4, 8), nullptr, 0, mode);
    });
    CHECK(structural.status == MA_EINVAL && structural.message == "invalid significant key bit count");
    const auto short_values = view(&payload, 3, 8);
    CHECK(differential(ctx.handle, [&](ma_execution mode) {
        return sort(ctx.handle, view(&small, 4, 8), &short_values, 8, mode);
    }).status == MA_EINVAL);
    gpu_rejects(ctx.handle, [&](ma_execution mode) {
        return sort(ctx.handle, view(&small, 3, 8, 4), nullptr, 64, mode);
    }, MA_ENOTSUP, "GPU routes require element-aligned value offsets");
    const auto misaligned = view(&payload, 4, 16, 8);
    gpu_rejects(ctx.handle, [&](ma_execution mode) {
        return sort(ctx.handle, view(&small, 4, 8), &misaligned, 64, mode);
    }, MA_ENOTSUP, "GPU routes require element-aligned value offsets");
    const auto empty = differential(ctx.handle, [&](ma_execution mode) {
        return sort(ctx.handle, view(nullptr, 0, 4), nullptr, 32, mode);
    });
    CHECK(empty.status == MA_OK && empty.length == 0 && empty.outputs[0].empty() && empty.outputs[1].empty());
}

void invert_routes() {
    Context ctx;
    std::mt19937_64 rng(77);
    const auto encode = [](const std::vector<uint64_t>& values, uint32_t width) {
        Bytes raw(values.size() * width);
        for (size_t row = 0; row < values.size(); ++row) std::memcpy(raw.data() + row * width, &values[row], width);
        return raw;
    };
    for (const uint32_t width : {4u, 8u}) {
        for (const uint64_t count : {1u, 2u, 31u, 32u, 33u, 1000u, 65541u, 1u << 20}) {
            for (int shape = 0; shape < 3; ++shape) {
                std::vector<uint64_t> permutation(count);
                std::iota(permutation.begin(), permutation.end(), uint64_t{0});
                if (shape == 1) std::reverse(permutation.begin(), permutation.end());
                if (shape == 2) std::shuffle(permutation.begin(), permutation.end(), rng);
                const auto raw = encode(permutation, width);
                const auto buffer = upload(ctx.handle, raw.data(), raw.size(), width);
                const auto result = differential(ctx.handle, [&](ma_execution mode) {
                    return invert(ctx.handle, view(&buffer, count, width, width), mode);
                });
                CHECK(result.status == MA_OK);
                std::vector<uint64_t> inverse(count);
                for (uint64_t row = 0; row < count; ++row)
                    std::memcpy(&inverse[row], result.outputs[0].data() + row * width, width);
                for (uint64_t row = 0; row < count; ++row) CHECK(inverse[permutation[row]] == row);
            }
        }
    }

    // Both errors present: the message names whichever a sequential scan meets first.
    const char* const repeats = "permutation repeats an entry";
    const char* const outside = "permutation entry is outside its length";
    const std::pair<std::vector<uint64_t>, const char*> cases[] = {
        {{1, 1, 5}, repeats}, {{5, 1, 1}, outside}, {{1, 5, 1}, outside}, {{0, 2, 0, 9}, repeats},
        {{9, 0, 0}, outside}, {{3}, outside}, {{0, 0}, repeats}, {{2, 1, 2, 7, 7}, repeats}};
    for (const auto& [values, message] : cases) {
        for (const uint32_t width : {4u, 8u}) {
            const auto raw = encode(values, width);
            const auto buffer = upload(ctx.handle, raw.data(), raw.size());
            const auto outcome = differential(ctx.handle, [&](ma_execution mode) {
                return invert(ctx.handle, view(&buffer, values.size(), width), mode);
            });
            CHECK(outcome.status == MA_EINVAL && outcome.message == message);
        }
    }
    for (int trial = 0; trial < 60; ++trial) {
        const uint64_t count = 2 + rng() % 5000;
        std::vector<uint64_t> values(count);
        std::iota(values.begin(), values.end(), uint64_t{0});
        std::shuffle(values.begin(), values.end(), rng);
        if (trial % 3 != 1) values[rng() % count] = count + rng() % 3; // out of range
        if (trial % 3 != 0) values[rng() % count] = values[rng() % count]; // possibly a repeat
        const uint32_t width = trial % 2 ? 4 : 8;
        const auto raw = encode(values, width);
        const auto buffer = upload(ctx.handle, raw.data(), raw.size());
        differential(ctx.handle, [&](ma_execution mode) {
            return invert(ctx.handle, view(&buffer, count, width), mode);
        });
    }
    const auto odd = upload(ctx.handle, std::vector<uint64_t>{1, 0}, 4);
    gpu_rejects(ctx.handle, [&](ma_execution mode) {
        return invert(ctx.handle, view(&odd, 2, 8, 4), mode);
    }, MA_ENOTSUP, "GPU routes require element-aligned value offsets");
    const auto empty = differential(ctx.handle, [&](ma_execution mode) {
        return invert(ctx.handle, view(nullptr, 0, 8), mode);
    });
    CHECK(empty.status == MA_OK && empty.outputs[0].empty());
}

void cpu_storage_and_auto() {
    // CPU storage has no GPU route: forced GPU fails before allocating.
    Context cpu(MA_BUFFER_CPU);
    const auto values = upload(cpu.handle, std::vector<uint64_t>{4, 2, 0, 1, 3});
    const auto indices = upload(cpu.handle, std::vector<int64_t>{4, 0});
    const char* const message = "GPU execution requires a Metal-storage context";
    gpu_rejects(cpu.handle, [&](ma_execution mode) { return scan(cpu.handle, values, 0, 5, 1, mode); },
                MA_ENOTSUP, message);
    gpu_rejects(cpu.handle, [&](ma_execution mode) {
        return take(cpu.handle, view(&values, 5, 8), view(&indices, 2, 8), mode);
    }, MA_ENOTSUP, message);
    gpu_rejects(cpu.handle, [&](ma_execution mode) {
        return sort(cpu.handle, view(&values, 5, 8), nullptr, 3, mode);
    }, MA_ENOTSUP, message);
    gpu_rejects(cpu.handle, [&](ma_execution mode) { return invert(cpu.handle, view(&values, 5, 8), mode); },
                MA_ENOTSUP, message);
    // Structural validation precedes the route choice.
    CHECK(take(cpu.handle, view(&values, 6, 8), view(&indices, 2, 8), MA_EXECUTION_GPU).status == MA_EINVAL);
    CHECK(take(cpu.handle, view(&values, 5, 8), view(&indices, 2, 8), static_cast<ma_execution>(0)).status ==
          MA_EINVAL);
    const auto none = counters(cpu.handle);
    CHECK(!none.gpu_operations && !none.gpu_command_buffers && !none.gpu_dispatches && !none.gpu_time_ns);

    // AUTO selects the CPU on Metal storage until measured routing exists.
    Context metal;
    const auto shared = upload(metal.handle, std::vector<uint64_t>{4, 2, 0, 1, 3});
    const auto before = counters(metal.handle);
    CHECK(scan(metal.handle, shared, 0, 5, 1, MA_EXECUTION_AUTO).status == MA_OK);
    CHECK(sort(metal.handle, view(&shared, 5, 8), nullptr, 3, MA_EXECUTION_AUTO).status == MA_OK);
    CHECK(invert(metal.handle, view(&shared, 5, 8), MA_EXECUTION_AUTO).status == MA_OK);
    CHECK(same_counters(before, counters(metal.handle)));
    const auto gpu = scan(metal.handle, shared, 0, 5, 1, MA_EXECUTION_GPU);
    const auto after = counters(metal.handle);
    CHECK(gpu.status == MA_OK && after.gpu_operations == before.gpu_operations + 1);
    CHECK(after.gpu_command_buffers > before.gpu_command_buffers && after.gpu_dispatches > before.gpu_dispatches);
    CHECK(after.gpu_time_ns > before.gpu_time_ns);

    ma_execution_info info{};
    CHECK(ma_context_execution_info(metal.handle, &info) == MA_EINVAL);
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION + 1;
    CHECK(ma_context_execution_info(metal.handle, &info) == MA_EINVAL);
    CHECK(ma_context_execution_info(metal.handle, nullptr) == MA_EINVAL);
}

void scratch_is_charged() {
    // A budget that admits the inputs and the CPU result, but not the GPU's
    // check scratch, rejects only the GPU route, before any GPU work.
    const uint64_t page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    const uint64_t output_capacity = (1000 * 8 + 64 + page - 1) / page * page;
    std::vector<int64_t> numbers(1000), indices(1000);
    std::iota(numbers.begin(), numbers.end(), int64_t{0});
    std::iota(indices.rbegin(), indices.rend(), int64_t{0});
    uint64_t inputs = 0;
    {
        Context probe;
        const auto values = upload(probe.handle, numbers), selection = upload(probe.handle, indices);
        inputs = memory(probe.handle).total_bytes;
    }
    Context tight(MA_BUFFER_METAL, inputs + output_capacity);
    const auto values = upload(tight.handle, numbers), selection = upload(tight.handle, indices);
    const auto cpu = take(tight.handle, view(&values, 1000, 8), view(&selection, 1000, 8), MA_EXECUTION_CPU);
    CHECK(cpu.status == MA_OK);
    const auto baseline = memory(tight.handle);
    const auto before = counters(tight.handle);
    const auto gpu = take(tight.handle, view(&values, 1000, 8), view(&selection, 1000, 8), MA_EXECUTION_GPU);
    CHECK(gpu.status == MA_EOOM && gpu.message == "context memory limit exceeded");
    CHECK(same_counters(before, counters(tight.handle)));
    const auto after = memory(tight.handle);
    CHECK(after.owned_bytes == baseline.owned_bytes && after.reserved_bytes == 0);
    CHECK(after.allocation_count == baseline.allocation_count);
}

void concurrent_first_use() {
    // Starts every thread at once, before any GPU route has run in this
    // process: the runtime, pipeline cache and queue are raced from cold.
    Context shared;
    std::mt19937_64 rng(5);
    const uint64_t count = 100003;
    const auto keys = sort_keys(rng, count, 64, 0);
    std::vector<int64_t> indices(count);
    for (auto& index : indices) index = static_cast<int64_t>(rng() % count);
    std::vector<uint64_t> permutation(count);
    std::iota(permutation.begin(), permutation.end(), uint64_t{0});
    std::shuffle(permutation.begin(), permutation.end(), rng);
    const auto key_buffer = upload(shared.handle, keys), index_buffer = upload(shared.handle, indices);
    const auto permutation_buffer = upload(shared.handle, permutation);
    const auto key_view = view(&key_buffer, count, 8), index_view = view(&index_buffer, count, 8);
    const auto permutation_view = view(&permutation_buffer, count, 8);
    const auto run = [&](ma_context* ctx, int kind, ma_execution mode) {
        switch (kind) {
            case 0: return sort(ctx, key_view, nullptr, 64, mode);
            case 1: return take(ctx, key_view, index_view, mode);
            case 2: return scan(ctx, permutation_buffer, 0, count, 1, mode);
            default: return invert(ctx, permutation_view, mode);
        }
    };
    std::vector<Outcome> expected;
    for (int kind = 0; kind < 4; ++kind) expected.push_back(run(shared.handle, kind, MA_EXECUTION_CPU));
    const auto before = counters(shared.handle);
    std::atomic<bool> go{false};
    std::atomic<int> mismatches{0};
    std::vector<std::thread> threads;
    for (int thread = 0; thread < 8; ++thread)
        threads.emplace_back([&, thread] {
            while (!go.load()) std::this_thread::yield();
            for (int iteration = 0; iteration < 10; ++iteration) {
                const int kind = (thread + iteration) % 4;
                if (!(run(shared.handle, kind, MA_EXECUTION_GPU) == expected[static_cast<size_t>(kind)]))
                    mismatches.fetch_add(1);
            }
        });
    go.store(true);
    for (auto& thread : threads) thread.join();
    CHECK(mismatches.load() == 0);
    CHECK(counters(shared.handle).gpu_operations == before.gpu_operations + 80);
}

void steady_state_reuse() {
    // After one call, repeating a GPU route on the same inputs allocates
    // nothing natively: outputs and scratch come back from the cache.
    Context ctx;
    std::mt19937_64 rng(9);
    const uint64_t count = 300007;
    const auto keys = sort_keys(rng, count, 64, 0);
    std::vector<int64_t> indices(count);
    for (auto& index : indices) index = static_cast<int64_t>(rng() % count);
    std::vector<bool> valid(count);
    for (auto&& flag : valid) flag = rng() % 10 != 0;
    std::vector<uint64_t> permutation(count);
    std::iota(permutation.begin(), permutation.end(), uint64_t{0});
    std::shuffle(permutation.begin(), permutation.end(), rng);
    const auto key_buffer = upload(ctx.handle, keys), index_buffer = upload(ctx.handle, indices);
    const auto valid_buffer = upload(ctx.handle, pack(valid, 0));
    const auto permutation_buffer = upload(ctx.handle, permutation);
    const auto values = view(&key_buffer, count, 8, 0, &valid_buffer), selection = view(&index_buffer, count, 8);
    const std::vector<std::pair<const char*, std::function<Outcome()>>> routes = {
        {"take", [&] { return take(ctx.handle, values, selection, MA_EXECUTION_GPU); }},
        {"scan", [&] { return scan(ctx.handle, permutation_buffer, 0, count, 1, MA_EXECUTION_GPU); }},
        {"sort", [&] { return sort(ctx.handle, view(&key_buffer, count, 8), nullptr, 64, MA_EXECUTION_GPU); }},
        {"sort pairs", [&] {
             const auto payload = view(&permutation_buffer, count, 8);
             return sort(ctx.handle, view(&key_buffer, count, 8), &payload, 64, MA_EXECUTION_GPU);
         }},
        {"invert", [&] { return invert(ctx.handle, view(&permutation_buffer, count, 8), MA_EXECUTION_GPU); }}};
    for (const auto& [name, run] : routes) {
        const Outcome first = run();
        CHECK(first.status == MA_OK);
        const auto warm = counters(ctx.handle);
        for (int round = 0; round < 2; ++round) CHECK(run() == first);
        const auto after = counters(ctx.handle);
        if (after.native_allocations != warm.native_allocations) {
            std::fprintf(stderr, "%s allocated %llu new buffers when warm\n", name,
                         static_cast<unsigned long long>(after.native_allocations - warm.native_allocations));
            CHECK(false);
        }
        CHECK(after.cached_reuses > warm.cached_reuses && after.gpu_operations == warm.gpu_operations + 2);
    }
}

void outputs_outlive_context() {
    ma_buffer* kept = nullptr;
    Bytes expected;
    {
        Context ctx;
        const auto values = upload(ctx.handle, std::vector<uint64_t>{5, 6, 7});
        const auto indices = upload(ctx.handle, std::vector<int64_t>{2, 2, 0});
        expected = take(ctx.handle, view(&values, 3, 8), view(&indices, 3, 8), MA_EXECUTION_CPU).outputs[0];
        ma_fixed_width_result result{};
        const auto value_view = view(&values, 3, 8), index_view = view(&indices, 3, 8);
        CHECK(ma_cpu_take(ctx.handle, &value_view, &index_view, MA_EXECUTION_GPU, &result) == MA_OK);
        kept = result.values;
    }
    CHECK(bytes(kept) == expected);
    ma_buffer_release(kept);
}

void fork_guard() {
    // Runs after the runtime exists, so the child inherits initialized state
    // and must refuse it before touching any Metal object.
    Context parent;
    const auto child = fork();
    CHECK(child >= 0);
    if (!child) {
        alarm(10);
        const auto empty = view(nullptr, 0, 8);
        ma_fixed_width_result result{sentinel_a, sentinel_b, 313, 17};
        CHECK(ma_cpu_take(parent.handle, &empty, &empty, MA_EXECUTION_GPU, &result) == MA_ESTATE);
        Context fresh(MA_BUFFER_METAL);
        CHECK(ma_cpu_take(fresh.handle, &empty, &empty, MA_EXECUTION_GPU, &result) == MA_ESTATE);
        CHECK(diagnostic(fresh.handle) == "Metal is unavailable after fork; use exec or spawn");
        CHECK(result.values == sentinel_a && result.validity == sentinel_b);
        // CPU storage keeps its CPU route and refuses GPU without Metal.
        Context cpu(MA_BUFFER_CPU);
        CHECK(ma_cpu_take(cpu.handle, &empty, &empty, MA_EXECUTION_GPU, &result) == MA_ENOTSUP);
        CHECK(ma_cpu_take(cpu.handle, &empty, &empty, MA_EXECUTION_CPU, &result) == MA_OK);
        CHECK(result.length == 0 && !result.validity);
        _exit(0);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}
} // namespace

// host_wait_ns grows with every committed command buffer and covers its GPU
// time, since commit precedes GPUStartTime and the wait returns after
// GPUEndTime on the same host clock.
// Command buffers per successful forced-GPU route: one per host wait at a
// data-dependent boundary (ADR 0009). construction_test pins the construction
// routes; a change here is a regression unless ADR 0009 planned it.
void command_buffer_counts() {
    Context ctx;
    std::mt19937_64 rng(31);
    const uint64_t count = 100003;
    const auto keys = sort_keys(rng, count, 64, 0);
    const std::vector<uint64_t> same_keys(count, 0x1234);
    std::vector<int64_t> indices(count);
    for (auto& index : indices) index = static_cast<int64_t>(rng() % count);
    std::vector<uint64_t> permutation(count);
    std::iota(permutation.begin(), permutation.end(), uint64_t{0});
    std::shuffle(permutation.begin(), permutation.end(), rng);
    const auto key_buffer = upload(ctx.handle, keys), same_buffer = upload(ctx.handle, same_keys);
    const auto index_buffer = upload(ctx.handle, indices), permutation_buffer = upload(ctx.handle, permutation);
    const auto payload = view(&permutation_buffer, count, 8);
    const auto committed = [&](const std::function<Outcome()>& run) {
        const auto before = counters(ctx.handle);
        CHECK(run().status == MA_OK);
        const auto after = counters(ctx.handle);
        CHECK(after.gpu_operations == before.gpu_operations + 1);
        return after.gpu_command_buffers - before.gpu_command_buffers;
    };
    // S4b: fused non-null index check and gather.
    CHECK(committed([&] { return take(ctx.handle, view(&key_buffer, count, 8), view(&index_buffer, count, 8), MA_EXECUTION_GPU); }) == 1);
    // S4b: tile sums, partial scan with overflow check, and apply in 1 CB.
    CHECK(committed([&] { return scan(ctx.handle, permutation_buffer, 0, count, 1, MA_EXECUTION_GPU); }) == 1);
    // Digit histograms and the key-bits check; every radix pass (or the copy
    // when every digit is shared), with and without values.
    CHECK(committed([&] { return sort(ctx.handle, view(&key_buffer, count, 8), nullptr, 64, MA_EXECUTION_GPU); }) == 2);
    CHECK(committed([&] { return sort(ctx.handle, view(&key_buffer, count, 8), &payload, 64, MA_EXECUTION_GPU); }) == 2);
    CHECK(committed([&] { return sort(ctx.handle, view(&same_buffer, count, 8), &payload, 64, MA_EXECUTION_GPU); }) == 2);
    // S4b: fused range/repeat checks and race-free scatter.
    CHECK(committed([&] { return invert(ctx.handle, view(&permutation_buffer, count, 8), MA_EXECUTION_GPU); }) == 1);
}

void s4b_edge_cases() {
    // 1. Nullable take stays 2 CBs and commits final gather asynchronously (S4a).
    {
        Context ctx;
        const uint64_t count = 1024;
        std::vector<uint64_t> vals(count, 77);
        std::vector<int64_t> idxs(count, 0);
        std::vector<uint8_t> validity((count + 7) / 8, 0xff);
        validity[0] = 0xfe; // row 0 null
        const auto vb = upload(ctx.handle, vals), ib = upload(ctx.handle, idxs), mb = upload(ctx.handle, validity);
        auto iv = view(&ib, count, 8, 0, &mb);
        const auto before = counters(ctx.handle);
        const auto gpu_out = take(ctx.handle, view(&vb, count, 8), iv, MA_EXECUTION_GPU);
        const auto cpu_out = take(ctx.handle, view(&vb, count, 8), iv, MA_EXECUTION_CPU);
        CHECK(gpu_out.status == MA_OK && gpu_out == cpu_out);
        CHECK(counters(ctx.handle).gpu_command_buffers - before.gpu_command_buffers == 2);
    }
    // 2. Duplicate-index invert_permutation + REPEAT && RANGE tie-break both orders.
    {
        Context ctx;
        const std::vector<uint32_t> all_dup(4096, 0u);
        const auto dup_buf = upload(ctx.handle, all_dup);
        const auto dup_gpu = invert(ctx.handle, view(&dup_buf, all_dup.size(), 4), MA_EXECUTION_GPU);
        CHECK(dup_gpu.status == MA_EINVAL && dup_gpu.message == "permutation repeats an entry");

        // Repeat at (1, 2) precedes range error at 5.
        const std::vector<uint32_t> rep_first{0, 3, 3, 1, 2, 99};
        const auto rf_buf = upload(ctx.handle, rep_first);
        const auto rf_gpu = invert(ctx.handle, view(&rf_buf, rep_first.size(), 4), MA_EXECUTION_GPU);
        const auto rf_cpu = invert(ctx.handle, view(&rf_buf, rep_first.size(), 4), MA_EXECUTION_CPU);
        CHECK(rf_gpu.status == MA_EINVAL && rf_gpu.message == rf_cpu.message &&
              rf_gpu.message == "permutation repeats an entry");

        // Range error at 1 precedes repeat at (3, 4).
        const std::vector<uint32_t> oor_first{0, 99, 1, 2, 2, 3};
        const auto of_buf = upload(ctx.handle, oor_first);
        const auto of_gpu = invert(ctx.handle, view(&of_buf, oor_first.size(), 4), MA_EXECUTION_GPU);
        const auto of_cpu = invert(ctx.handle, view(&of_buf, oor_first.size(), 4), MA_EXECUTION_CPU);
        CHECK(of_gpu.status == MA_EINVAL && of_gpu.message == of_cpu.message &&
              of_gpu.message == "permutation entry is outside its length");

        // Range error at index 0 with later repeat (first_out_of_range == 0 shortcut).
        const std::vector<uint64_t> oor_zero{99, 1, 1, 2};
        const auto oz_buf = upload(ctx.handle, oor_zero);
        const auto oz_gpu = invert(ctx.handle, view(&oz_buf, oor_zero.size(), 8), MA_EXECUTION_GPU);
        CHECK(oz_gpu.status == MA_EINVAL && oz_gpu.message == "permutation entry is outside its length");
    }
    // 3. MA_EINVAL / MA_EOVERFLOW beat MA_EOOM on speculative output reservation.
    const uint64_t page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    {
        const uint64_t rows = 16384; // 128 KiB (8 pages) for i64 indices, 256 KiB (16 pages) for 16B output
        std::vector<uint64_t> src(4, 1); // 32 B = 2 rows of width 16
        std::vector<int64_t> bad_idx(rows, 0);
        bad_idx[7777] = -1;
        Context tight(MA_BUFFER_METAL, 14 * page); // fits inputs (~10 pages) + flags/null_counts (2 pages), rejects 16-page output
        const auto sb = upload(tight.handle, src), ib = upload(tight.handle, bad_idx);
        const auto base = memory(tight.handle);
        const auto res = take(tight.handle, view(&sb, 2, 16), view(&ib, rows, 8), MA_EXECUTION_GPU);
        CHECK(res.status == MA_EINVAL && res.message == "take index is negative or outside the logical source range");
        CHECK(memory(tight.handle).owned_bytes == base.owned_bytes && memory(tight.handle).reserved_bytes == 0);
    }
    {
        const uint64_t rows = 16384; // 128 KiB (8 pages) input & output; seen = 2 KiB (1 page) + flags (1 page)
        std::vector<uint64_t> bad_perm(rows);
        std::iota(bad_perm.begin(), bad_perm.end(), uint64_t{0});
        bad_perm[100] = rows + 5;
        Context tight(MA_BUFFER_METAL, 12 * page); // fits input (9 pages) + seen + flags, rejects output (9 pages)
        const auto pb = upload(tight.handle, bad_perm);
        const auto base = memory(tight.handle);
        const auto res = invert(tight.handle, view(&pb, rows, 8), MA_EXECUTION_GPU);
        CHECK(res.status == MA_EINVAL && res.message == "permutation entry is outside its length");
        CHECK(memory(tight.handle).owned_bytes == base.owned_bytes && memory(tight.handle).reserved_bytes == 0);
    }
    {
        const uint64_t rows = 16384; // 128 KiB (8 pages) input & output; sums + flags = 2 pages
        std::vector<uint64_t> ovf(rows, 1);
        ovf[0] = UINT64_MAX;
        Context tight(MA_BUFFER_METAL, 12 * page); // fits input (9 pages) + sums + flags, rejects output (9 pages)
        const auto ob = upload(tight.handle, ovf);
        const auto base = memory(tight.handle);
        const auto res = scan(tight.handle, ob, 0, rows, 1, MA_EXECUTION_GPU);
        CHECK(res.status == MA_EOVERFLOW && res.message == "uint64 scan total overflow");
        CHECK(memory(tight.handle).owned_bytes == base.owned_bytes && memory(tight.handle).reserved_bytes == 0);
    }
}

void host_wait_covers_command_buffers() {
    Context ctx;
    std::vector<uint64_t> values(1 << 20, 3);
    const auto input = upload(ctx.handle, values);
    const auto before = counters(ctx.handle);
    CHECK(scan(ctx.handle, input, 0, values.size(), 1, MA_EXECUTION_GPU).status == MA_OK);
    const auto after = counters(ctx.handle);
    CHECK(after.gpu_command_buffers > before.gpu_command_buffers);
    const uint64_t waited = after.host_wait_ns - before.host_wait_ns;
    const uint64_t busy = after.gpu_time_ns - before.gpu_time_ns;
    CHECK(waited > 0 && waited >= busy);
    // The CPU route commits nothing.
    const auto cpu_before = counters(ctx.handle);
    CHECK(scan(ctx.handle, input, 0, values.size(), 1, MA_EXECUTION_CPU).status == MA_OK);
    CHECK(counters(ctx.handle).host_wait_ns == cpu_before.host_wait_ns);
}

int main() {
    concurrent_first_use();
    cpu_storage_and_auto();
    host_wait_covers_command_buffers();
    command_buffer_counts();
    s4b_edge_cases();
    scan_routes();
    take_routes();
    sort_routes();
    invert_routes();
    scratch_is_charged();
    steady_state_reuse();
    outputs_outlive_context();
    fork_guard();
    std::printf("Forced-GPU primitives matched the native CPU routes in %llu comparisons\n",
                static_cast<unsigned long long>(comparisons));
}
