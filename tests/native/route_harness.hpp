#pragma once
// Route harness for native tests of forced-GPU routes (docs/s1/kernel-conventions.md).
// Every family compares its native CPU route with forced GPU in the same way:
//
//   both(context, run)              CPU, then forced GPU: identical status,
//                                   message and output bytes; the CPU route
//                                   leaves every GPU counter alone; a GPU route
//                                   that succeeds adds one GPU operation;
//                                   nothing leaks.
//   gpu_rejects(context, run, s, m) the CPU route succeeds; forced GPU fails
//                                   with status s and message m before any GPU
//                                   work or allocation.
//   expect_command_buffers(n)       a scope in which every successful forced-GPU
//                                   route of both() commits exactly n command
//                                   buffers (ADR 0009 counts them per route).
//   budget_sweep(setup, extras)     fresh contexts at a range of memory limits:
//                                   identical outcomes, or MA_EOOM that
//                                   publishes and leaks nothing; once a route is
//                                   admitted, larger limits admit it too.
//   steady_state(context, run)      repeated GPU calls equal the first and, once
//                                   warm, allocate nothing natively.
//   jittered_steady_state(...)      the same under buffer-cache churn with a
//                                   small cache limit (reuse, misses and
//                                   evictions): results stay identical, nothing
//                                   leaks.
//   internal_assertions()           MA_ASSERT_INTERNAL=1, set by the _validated
//                                   ctest variants: a route that skips checks on
//                                   data it produced itself runs them as
//                                   assertions (ADR 0009).
//
// A run is a callable taking ma_execution and returning an Outcome: the
// route's status and every output's bytes, with outputs released. Harness
// contexts poison storage that routes promise to overwrite, so an unwritten
// byte shows up as a difference. Only the public C ABI is used.
#include "ma_runtime.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#ifndef CHECK
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s failed line %d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)
#endif

namespace route_harness {
using Bytes = std::vector<uint8_t>;

// Process-wide settings, made by each test's main().
struct Settings {
    uint32_t storage = MA_BUFFER_CPU; // storage kind of harness contexts
    bool gpu_available = false;       // forced GPU runs: a Metal core and Metal storage
    uint64_t comparisons = 0;         // CPU/GPU comparisons so far
    int64_t command_buffers = -1;     // per successful forced-GPU route; -1: not checked
};
inline Settings& settings() {
    static Settings value;
    return value;
}

// A core without Metal refuses Metal storage; then only CPU routes run.
inline bool metal_available() {
    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = MA_BUFFER_METAL;
    options.memory_limit_bytes = 1 << 20;
    ma_context* probe = nullptr;
    CHECK(ma_context_create(&options, &probe) == MA_OK);
    ma_buffer* buffer = nullptr;
    const bool available = ma_buffer_zeros(probe, 8, &buffer) == MA_OK;
    ma_buffer_release(buffer);
    ma_context_release(probe);
    return available;
}
// MA_ASSERT_INTERNAL=1: routes run the checks they may skip on data they
// produced themselves, and a failure is MA_EBACKEND (ADR 0009).
inline bool internal_assertions() {
    const char* value = std::getenv("MA_ASSERT_INTERNAL");
    return value && std::strcmp(value, "1") == 0;
}

// ---- handles and context state ------------------------------------------------

struct Context {
    ma_context* handle = nullptr;
    explicit Context(uint64_t limit = 2ull << 30, uint32_t storage = settings().storage,
                     uint32_t flags = MA_CONTEXT_POISON_UNWRITTEN) {
        ma_context_options options{};
        options.struct_size = sizeof(options);
        options.abi_version = MA_RUNTIME_ABI_VERSION;
        options.storage_kind = storage;
        options.flags = flags;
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

inline Bytes bytes(const ma_buffer* buffer) {
    const void* data = nullptr;
    uint64_t size = 0;
    CHECK(ma_buffer_data(buffer, &data, &size) == MA_OK);
    const auto* begin = static_cast<const uint8_t*>(data);
    return size ? Bytes(begin, begin + size) : Bytes{};
}
inline std::string diagnostic(ma_context* context) {
    char text[512];
    CHECK(ma_context_error_copy(context, text, sizeof(text)) == MA_OK);
    return text;
}
inline ma_memory_info memory(ma_context* context) {
    ma_memory_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_memory_info(context, &info) == MA_OK);
    return info;
}
inline ma_execution_info counters(ma_context* context) {
    ma_execution_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_execution_info(context, &info) == MA_OK);
    return info;
}
// The GPU counters a CPU route must leave alone.
inline bool same_gpu_counters(const ma_execution_info& left, const ma_execution_info& right) {
    return left.gpu_operations == right.gpu_operations && left.gpu_command_buffers == right.gpu_command_buffers &&
           left.gpu_dispatches == right.gpu_dispatches && left.gpu_time_ns == right.gpu_time_ns &&
           left.host_wait_ns == right.host_wait_ns;
}
// Storage back where it was: no leaked allocation or pending reservation.
inline void expect_no_leak(ma_context* context, const ma_memory_info& baseline) {
    const auto end = memory(context);
    CHECK(end.owned_bytes == baseline.owned_bytes && end.reserved_bytes == 0);
    CHECK(end.allocation_count == baseline.allocation_count);
}

// ---- outcomes -----------------------------------------------------------------

// One route's observable result: status, diagnostic and every output's bytes.
struct Outcome {
    ma_status status = MA_OK;
    std::string message;
    std::vector<Bytes> outputs;
    std::vector<bool> present;
    uint64_t length = 0, nulls = 0;
    bool operator==(const Outcome&) const = default;
    // Records an output's bytes (or its absence) and releases it.
    void keep(ma_buffer* buffer) {
        present.push_back(buffer != nullptr);
        outputs.push_back(buffer ? bytes(buffer) : Bytes{});
        ma_buffer_release(buffer);
    }
    const Bytes& operator[](size_t index) const { return outputs[index]; }
};
inline void explain(const Outcome& expected, const Outcome& actual) {
    std::fprintf(stderr, "expected %d '%s' / got %d '%s'\n", expected.status, expected.message.c_str(), actual.status,
                 actual.message.c_str());
    if (expected.outputs.size() != actual.outputs.size())
        std::fprintf(stderr, "%zu vs %zu outputs\n", expected.outputs.size(), actual.outputs.size());
    if (expected.length != actual.length || expected.nulls != actual.nulls)
        std::fprintf(stderr, "length %llu vs %llu, nulls %llu vs %llu\n",
                     static_cast<unsigned long long>(expected.length), static_cast<unsigned long long>(actual.length),
                     static_cast<unsigned long long>(expected.nulls), static_cast<unsigned long long>(actual.nulls));
    for (size_t index = 0; index < std::min(expected.outputs.size(), actual.outputs.size()); ++index) {
        const auto& left = expected.outputs[index];
        const auto& right = actual.outputs[index];
        if (left.size() != right.size()) {
            std::fprintf(stderr, "output %zu: %zu vs %zu bytes\n", index, left.size(), right.size());
            continue;
        }
        const auto difference = std::mismatch(left.begin(), left.end(), right.begin());
        if (difference.first != left.end())
            std::fprintf(stderr, "output %zu: first difference at byte %td (%u vs %u)\n", index,
                         difference.first - left.begin(), *difference.first, *difference.second);
    }
}
inline void expect(const Outcome& outcome, ma_status status, const char* message) {
    if (outcome.status != status || outcome.message != message) {
        std::fprintf(stderr, "got %d '%s', expected %d '%s'\n", outcome.status, outcome.message.c_str(), status,
                     message);
        CHECK(false);
    }
}
// Runs one route and fills its diagnostic when it failed.
template<class Run> Outcome run_route(ma_context* context, Run& run, ma_execution mode) {
    Outcome outcome = run(mode);
    if (outcome.status != MA_OK && outcome.message.empty()) outcome.message = diagnostic(context);
    return outcome;
}

// ---- comparisons ----------------------------------------------------------------

// While alive, every successful forced-GPU route of both() commits exactly
// `count` command buffers. Scopes nest; the innermost wins.
class CommandBuffers {
public:
    explicit CommandBuffers(int64_t count) : previous_(settings().command_buffers) { settings().command_buffers = count; }
    ~CommandBuffers() { settings().command_buffers = previous_; }
    CommandBuffers(const CommandBuffers&) = delete;
    CommandBuffers& operator=(const CommandBuffers&) = delete;
private:
    int64_t previous_;
};
[[nodiscard]] inline CommandBuffers expect_command_buffers(uint64_t count) {
    return CommandBuffers(static_cast<int64_t>(count));
}

// The CPU route, then forced GPU: identical outcomes when the GPU is
// available, MA_ENOTSUP or the CPU's own structural failure otherwise. GPU
// counters move only for the GPU route, one operation when it succeeds; no
// storage leaks. Returns the CPU outcome.
template<class Run> Outcome both(ma_context* context, Run&& run) {
    auto& state = settings();
    const auto baseline = memory(context);
    const auto before = counters(context);
    const Outcome cpu = run_route(context, run, MA_EXECUTION_CPU);
    const auto middle = counters(context);
    CHECK(same_gpu_counters(before, middle));
    const Outcome gpu = run_route(context, run, MA_EXECUTION_GPU);
    const auto after = counters(context);
    if (state.gpu_available) {
        if (!(gpu == cpu)) {
            explain(cpu, gpu);
            CHECK(gpu == cpu);
        }
        CHECK(after.gpu_operations == middle.gpu_operations + (gpu.status == MA_OK));
        if (gpu.status == MA_OK && state.command_buffers >= 0) {
            const uint64_t committed = after.gpu_command_buffers - middle.gpu_command_buffers;
            if (committed != static_cast<uint64_t>(state.command_buffers)) {
                std::fprintf(stderr, "forced GPU committed %llu command buffers, expected %lld\n",
                             static_cast<unsigned long long>(committed), static_cast<long long>(state.command_buffers));
                CHECK(false);
            }
        }
    } else {
        CHECK(gpu.status == MA_ENOTSUP || (gpu.status == cpu.status && gpu.message == cpu.message));
        CHECK(same_gpu_counters(middle, after));
    }
    expect_no_leak(context, baseline);
    ++state.comparisons;
    return cpu;
}

// The CPU route succeeds, while forced GPU fails with `status` and `message`
// before any GPU work or allocation. Without a GPU, forced GPU is MA_ENOTSUP.
template<class Run> void gpu_rejects(ma_context* context, Run&& run, ma_status status, const char* message) {
    const Outcome cpu = run_route(context, run, MA_EXECUTION_CPU);
    if (cpu.status != MA_OK) {
        std::fprintf(stderr, "CPU route failed: %d '%s'\n", cpu.status, cpu.message.c_str());
        CHECK(false);
    }
    const auto baseline = memory(context);
    const auto before = counters(context);
    const Outcome gpu = run_route(context, run, MA_EXECUTION_GPU);
    if (settings().gpu_available) {
        if (gpu.status != status || gpu.message != message) {
            std::fprintf(stderr, "GPU %d '%s', expected %d '%s'\n", gpu.status, gpu.message.c_str(), status, message);
            CHECK(false);
        }
    } else {
        CHECK(gpu.status == MA_ENOTSUP);
    }
    // Nothing allocated or reused storage either: a cached reuse would leave
    // owned bytes, allocation count and peak where they were.
    const auto after = counters(context);
    CHECK(same_gpu_counters(before, after));
    CHECK(after.native_allocations == before.native_allocations && after.cached_reuses == before.cached_reuses &&
          after.host_fill_bytes == before.host_fill_bytes);
    expect_no_leak(context, baseline);
    CHECK(memory(context).peak_bytes == baseline.peak_bytes);
    ++settings().comparisons;
}

// ---- budgets --------------------------------------------------------------------

// The smallest memory limit, above the inputs' own footprint, at which each
// route was admitted; UINT64_MAX when it never was.
struct Admission {
    uint64_t cpu = UINT64_MAX, gpu = UINT64_MAX;
};
// `setup(context)` makes a route's inputs in a context and returns its run.
// Each of the ascending `extras` adds to the inputs' footprint to give a fresh
// context's limit; there the CPU route and then forced GPU run. At every limit
// both routes give identical outcomes, or either fails with MA_EOOM, publishing
// nothing and leaking nothing. A route admitted at one limit stays admitted at
// every larger one, and the largest limit admits both.
template<class Setup> Admission budget_sweep(Setup&& setup, const std::vector<uint64_t>& extras) {
    CHECK(!extras.empty() && std::is_sorted(extras.begin(), extras.end()));
    uint64_t inputs = 0;
    {
        Context probe;
        [[maybe_unused]] auto run = setup(probe.handle); // holds the inputs
        inputs = memory(probe.handle).total_bytes;
    }
    const bool gpu = settings().gpu_available;
    Admission admitted;
    for (const uint64_t extra : extras) {
        Context context(inputs + extra);
        auto run = setup(context.handle);
        const auto baseline = memory(context.handle);
        const Outcome cpu_outcome = run_route(context.handle, run, MA_EXECUTION_CPU);
        expect_no_leak(context.handle, baseline);
        const Outcome gpu_outcome = run_route(context.handle, run, MA_EXECUTION_GPU);
        expect_no_leak(context.handle, baseline);
        const bool cpu_fits = cpu_outcome.status != MA_EOOM, gpu_fits = gpu_outcome.status != MA_EOOM;
        if (!gpu) {
            CHECK(gpu_outcome.status == MA_ENOTSUP || gpu_outcome == cpu_outcome);
        } else if (cpu_fits && gpu_fits && !(gpu_outcome == cpu_outcome)) {
            std::fprintf(stderr, "budget sweep at %llu bytes above the inputs\n", static_cast<unsigned long long>(extra));
            explain(cpu_outcome, gpu_outcome);
            CHECK(false);
        }
        if (admitted.cpu != UINT64_MAX) CHECK(cpu_fits);
        if (gpu && admitted.gpu != UINT64_MAX) CHECK(gpu_fits);
        if (cpu_fits && admitted.cpu == UINT64_MAX) admitted.cpu = extra;
        if (gpu && gpu_fits && admitted.gpu == UINT64_MAX) admitted.gpu = extra;
        ++settings().comparisons;
    }
    CHECK(admitted.cpu != UINT64_MAX && (!gpu || admitted.gpu != UINT64_MAX));
    return admitted;
}

// ---- steady state -----------------------------------------------------------------

// Repeats a forced-GPU route: every call equals the first and, once warm,
// outputs and scratch come back from the buffer cache, so no call allocates
// natively. Each call adds one GPU operation.
template<class Run> void steady_state(ma_context* context, Run&& run, int rounds = 2) {
    if (!settings().gpu_available) return;
    const Outcome first = run_route(context, run, MA_EXECUTION_GPU);
    CHECK(first.status == MA_OK);
    const auto warm = counters(context);
    for (int round = 0; round < rounds; ++round) {
        const Outcome again = run_route(context, run, MA_EXECUTION_GPU);
        if (!(again == first)) {
            explain(first, again);
            CHECK(false);
        }
    }
    const auto after = counters(context);
    if (after.native_allocations != warm.native_allocations) {
        std::fprintf(stderr, "a warm route allocated %llu new buffers\n",
                     static_cast<unsigned long long>(after.native_allocations - warm.native_allocations));
        CHECK(false);
    }
    CHECK(after.cached_reuses > warm.cached_reuses);
    CHECK(after.gpu_operations == warm.gpu_operations + static_cast<uint64_t>(rounds));
}
// The same route under buffer-cache churn: before each call, buffers the size
// of the route's outputs (some a little larger) are allocated, and a random
// subset stays alive across calls. The cache limit drops to two of the largest
// outputs, so cached storage is reused, missed and evicted in varying orders.
// Every call equals the first; afterwards the limit is restored, and releasing
// the kept buffers returns the context's live storage to where it started.
template<class Run> void jittered_steady_state(ma_context* context, Run&& run, int rounds, uint64_t seed) {
    if (!settings().gpu_available) return;
    const auto baseline = memory(context);
    const Outcome first = run_route(context, run, MA_EXECUTION_GPU);
    CHECK(first.status == MA_OK);
    std::vector<uint64_t> sizes;
    for (const auto& output : first.outputs) sizes.push_back(std::max<uint64_t>(output.size(), 1));
    if (sizes.empty()) sizes.push_back(64);
    uint64_t cache_limit = 0;
    CHECK(ma_context_cache_limit(context, &cache_limit) == MA_OK && cache_limit > 0); // Metal storage caches
    const uint64_t largest = *std::max_element(sizes.begin(), sizes.end());
    CHECK(ma_context_set_cache_limit(context, 2 * (largest + 65536)) == MA_OK);
    const auto warm = counters(context);
    std::mt19937_64 rng(seed);
    std::vector<Buffer> kept;
    for (int round = 0; round < rounds; ++round) {
        for (uint64_t churn = rng() % 4; churn; --churn) {
            uint64_t size = sizes[static_cast<size_t>(rng() % sizes.size())];
            if (rng() % 3 == 0) size += 1 + rng() % 8192; // a neighbouring capacity
            Buffer buffer;
            CHECK(ma_buffer_zeros(context, size, &buffer.handle) == MA_OK);
            if (rng() % 2) kept.push_back(std::move(buffer)); // otherwise released into the cache
        }
        if (!kept.empty() && rng() % 3 == 0) kept.erase(kept.begin() + static_cast<std::ptrdiff_t>(rng() % kept.size()));
        const Outcome again = run_route(context, run, MA_EXECUTION_GPU);
        if (!(again == first)) {
            std::fprintf(stderr, "jittered round %d\n", round);
            explain(first, again);
            CHECK(false);
        }
        ++settings().comparisons;
    }
    // A cache this small both serves some allocations and misses others.
    const auto after = counters(context);
    CHECK(after.cached_reuses > warm.cached_reuses && after.native_allocations > warm.native_allocations);
    CHECK(ma_context_set_cache_limit(context, cache_limit) == MA_OK);
    kept.clear();
    expect_no_leak(context, baseline);
}
} // namespace route_harness
