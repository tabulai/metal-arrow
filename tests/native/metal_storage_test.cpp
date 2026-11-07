#include "ma_runtime.h"
#include "ma/detail/backend.hpp"
#ifdef MA_TEST_METAL_DEVICE
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#endif

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/wait.h>
#include <unistd.h>
#endif

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

static ma_context* context(uint32_t kind, uint64_t limit = 1 << 20) {
    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = kind;
    options.memory_limit_bytes = limit;
    ma_context* result = nullptr;
    CHECK(ma_context_create(&options, &result) == MA_OK);
    CHECK(result);
    return result;
}

static ma_memory_info memory(ma_context* ctx) {
    ma_memory_info result{};
    result.struct_size = sizeof(result);
    result.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_memory_info(ctx, &result) == MA_OK);
    return result;
}

static uint64_t page_size() {
#if defined(__unix__) || defined(__APPLE__)
    const auto result = ::sysconf(_SC_PAGESIZE);
    CHECK(result >= 64 && (result & (result - 1)) == 0);
    return static_cast<uint64_t>(result);
#else
    CHECK(false); // Metal tests are enabled only on Apple Silicon.
    return 0;
#endif
}

static void cpu_and_lazy_contexts() {
    auto* cpu = context(MA_BUFFER_CPU);
    ma_buffer* buffer = nullptr;
    CHECK(ma_buffer_zeros(cpu, 7, &buffer) == MA_OK);
    ma_buffer_view exported{};
    CHECK(ma_buffer_export(buffer, &exported) == MA_OK);
    CHECK(exported.kind == MA_BUFFER_CPU && !exported.device_id && !exported.metal_buffer);
    exported.release(exported.owner);
    ma_buffer_release(buffer);
    CHECK(memory(cpu).total_bytes == 0);
    ma_context_release(cpu);

    // Merely choosing Metal storage does not allocate a buffer or require a
    // device, including when linked to the disabled backend.
    auto* lazy = context(MA_BUFFER_METAL);
    CHECK(memory(lazy).total_bytes == 0);
    ma_context_release(lazy);
}

#if defined(__unix__) || defined(__APPLE__)
template<class Function> static void child_check(Function function) {
    const auto child = ::fork();
    CHECK(child >= 0);
    if (child == 0) {
        ::alarm(5); // A mistakenly inherited initialization lock must not hang CTest.
        function();
        ::_exit(0);
    }
    int status = 0;
    CHECK(::waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void child_before_device_initialization() {
    // Test the private backend guard as well as the public runtime guards: the
    // backend itself must check the PID before its lazy static guard or Metal.
    child_check([] {
        try {
            auto unexpected = ma::detail::allocate_metal(64);
            (void)unexpected;
            ::_exit(81);
        } catch (const ma::detail::Error& error) {
            CHECK(error.status == MA_ESTATE);
        }
    });
}
#endif

static void concurrent_first_allocations() {
    std::array<uint64_t, 8> devices{};
    std::vector<std::thread> threads;
    for (size_t index = 0; index < devices.size(); ++index) {
        threads.emplace_back([&, index] {
            auto* ctx = context(MA_BUFFER_METAL);
            ma_buffer* buffer = nullptr;
            CHECK(ma_buffer_zeros(ctx, 129, &buffer) == MA_OK);
            ma_buffer_view view{};
            CHECK(ma_buffer_export(buffer, &view) == MA_OK);
            CHECK(view.kind == MA_BUFFER_METAL && view.device_id && view.metal_buffer);
            CHECK(ma_buffer_validate(&view, 64) == MA_OK);
            CHECK(view.capacity >= view.byte_length + 64);
            devices[index] = view.device_id;
            const auto* bytes = static_cast<const unsigned char*>(view.host_base);
            for (uint64_t i = 0; i < view.capacity; ++i) CHECK(bytes[i] == 0);
            view.release(view.owner);
            ma_buffer_release(buffer);
            // Released Metal storage stays charged in the cache until trimmed.
            const auto released = memory(ctx);
            CHECK(released.owned_bytes == 0 && released.allocation_count == 0);
            CHECK(released.total_bytes == released.cached_bytes);
            CHECK(ma_context_trim(ctx) == MA_OK && memory(ctx).total_bytes == 0);
            ma_context_release(ctx);
        });
    }
    for (auto& thread : threads) thread.join();
    for (const auto device : devices) CHECK(device == devices[0]);
#ifdef MA_TEST_METAL_DEVICE
    // Perform independent Metal discovery only after the concurrent first
    // allocations. Otherwise this check would warm the driver's initialization
    // and stop testing the runtime's first-access and pre-init fork guards.
    auto* pool = NS::AutoreleasePool::alloc()->init();
    CHECK(pool);
    auto* expected = MTL::CreateSystemDefaultDevice();
    CHECK(expected && expected->registryID() == devices[0]);
    auto* enumerated = MTL::CopyAllDevices();
    CHECK(enumerated && enumerated->count() > 0);
    if (enumerated->count() == 1)
        CHECK(enumerated->object<MTL::Device>(0)->registryID() == devices[0]);
    std::printf("Metal device selection: %lu enumerated, default registry %llu\n",
                static_cast<unsigned long>(enumerated->count()),
                static_cast<unsigned long long>(devices[0]));
    enumerated->release();
    expected->release();
    pool->release();
#endif
}

static void exported_slice_owns_storage() {
    auto* ctx = context(MA_BUFFER_METAL);
    // Cross a runtime page boundary: merely rounding to 64 bytes can undercharge
    // Metal's reported allocatedSize even when MTLBuffer.length is unchanged.
    std::vector<unsigned char> source(page_size() + 1);
    for (size_t i = 0; i < source.size(); ++i) source[i] = static_cast<unsigned char>(i * 17 + 3);
    ma_buffer* buffer = nullptr;
    CHECK(ma_buffer_copy_from_host(ctx, source.data(), source.size(), &buffer) == MA_OK);
    const void* data = nullptr;
    uint64_t length = 0;
    CHECK(ma_buffer_data(buffer, &data, &length) == MA_OK);
    CHECK(length == source.size() && reinterpret_cast<uintptr_t>(data) % 64 == 0);
    CHECK(std::memcmp(data, source.data(), source.size()) == 0);

    ma_buffer_view original{};
    CHECK(ma_buffer_export(buffer, &original) == MA_OK);
    const auto* padded = static_cast<const unsigned char*>(original.host_base);
    for (uint64_t i = source.size(); i < original.capacity; ++i) CHECK(padded[i] == 0);
    CHECK(original.capacity >= source.size() + 64);
    const auto charged = memory(ctx);
    CHECK(charged.owned_bytes == original.capacity && charged.allocation_count == 1);

    ma_buffer* slice = nullptr;
    CHECK(ma_buffer_slice(buffer, 17, 257, &slice) == MA_OK);
    ma_buffer_view view{};
    CHECK(ma_buffer_export(slice, &view) == MA_OK);
    CHECK(view.allocation_id == original.allocation_id && view.device_id == original.device_id);
    CHECK(view.metal_buffer == original.metal_buffer && view.host_base == original.host_base);
    CHECK(view.byte_offset == 17 && view.byte_length == 257);
    CHECK(ma_buffer_validate(&view, 1) == MA_OK);
    CHECK((view.flags & (MA_BUFFER_HOST_READABLE | MA_BUFFER_IMMUTABLE | MA_BUFFER_PRODUCER_COMPLETE)) ==
          (MA_BUFFER_HOST_READABLE | MA_BUFFER_IMMUTABLE | MA_BUFFER_PRODUCER_COMPLETE));
    CHECK(memory(ctx).owned_bytes == original.capacity);

#if defined(__unix__) || defined(__APPLE__)
    child_check([&] {
        const void* unchanged = reinterpret_cast<void*>(uintptr_t(1));
        uint64_t unchanged_size = 123;
        CHECK(ma_buffer_data(slice, &unchanged, &unchanged_size) == MA_ESTATE);
        CHECK(unchanged == reinterpret_cast<void*>(uintptr_t(1)) && unchanged_size == 123);
        auto* unchanged_output = reinterpret_cast<ma_buffer*>(uintptr_t(1));
        CHECK(ma_buffer_zeros(ctx, 64, &unchanged_output) == MA_ESTATE);
        CHECK(unchanged_output == reinterpret_cast<ma_buffer*>(uintptr_t(1)));
        view.release(view.owner);
        ma_buffer_release(slice);
        ma_context_release(ctx);
    });
#endif

    original.release(original.owner);
    ma_buffer_release(buffer);
    ma_buffer_release(slice);
    CHECK(memory(ctx).owned_bytes == view.capacity);
    ma_context_release(ctx);
    // Export owns both the native buffer and allocation/accounting state after
    // every original runtime handle has been destroyed.
    const auto* retained = static_cast<const unsigned char*>(view.host_base) + view.byte_offset;
    CHECK(std::memcmp(retained, source.data() + 17, 257) == 0);
    view.release(view.owner);
}

static void one_page_budget_accounts_for_padding() {
    const auto page = page_size();
    auto* ctx = context(MA_BUFFER_METAL, page);
    for (const auto logical : {page - 63, page}) {
        auto* unchanged = reinterpret_cast<ma_buffer*>(uintptr_t(1));
        // Even page-63 logical bytes need two pages after the required 64-byte
        // padding. The runtime must reject before making a native allocation.
        CHECK(ma_buffer_zeros(ctx, logical, &unchanged) == MA_EOOM);
        CHECK(unchanged == reinterpret_cast<ma_buffer*>(uintptr_t(1)));
        const auto after = memory(ctx);
        CHECK(after.total_bytes == 0 && after.owned_bytes == 0 && after.reserved_bytes == 0);
        CHECK(after.allocation_count == 0);
    }
    ma_buffer* small = nullptr;
    CHECK(ma_buffer_zeros(ctx, 8, &small) == MA_OK);
    ma_buffer_view view{};
    CHECK(ma_buffer_export(small, &view) == MA_OK);
    CHECK(view.byte_length == 8 && view.capacity == page);
    CHECK(memory(ctx).owned_bytes == page);
    view.release(view.owner);
    ma_buffer_release(small);
    CHECK(memory(ctx).total_bytes == 0);
    ma_context_release(ctx);
}

static void sliced_cpu_descriptor_imports_as_metal_snapshot() {
    std::array<unsigned char, 257> source{};
    for (size_t i = 0; i < source.size(); ++i) source[i] = static_cast<unsigned char>(i * 13 + 5);
    constexpr uint64_t offset = 17, length = 129;
    const auto destination_capacity = page_size();
    auto* cpu = context(MA_BUFFER_CPU);
    ma_buffer* original = nullptr;
    ma_buffer* slice = nullptr;
    CHECK(ma_buffer_copy_from_host(cpu, source.data(), source.size(), &original) == MA_OK);
    CHECK(ma_buffer_slice(original, offset, length, &slice) == MA_OK);
    ma_buffer_view input{};
    CHECK(ma_buffer_export(slice, &input) == MA_OK);
    CHECK(input.kind == MA_BUFFER_CPU && input.byte_offset == offset && input.byte_length == length);
    CHECK(input.capacity > length && !input.metal_buffer && !input.device_id);
    ma_buffer_release(slice);
    ma_buffer_release(original);
    ma_context_release(cpu); // The exported descriptor retains its CPU payload.

    std::array<ma_context*, 2> destinations{};
    std::array<ma_import_result, 2> snapshots{};
    const std::array<ma_copy_policy, 2> policies{MA_COPY_AUTO, MA_COPY_ALWAYS};
    for (size_t index = 0; index < policies.size(); ++index) {
        // The destination page alone fits, but the full retained source capacity
        // must coexist with it during copying, including for a short slice.
        auto* tight = context(MA_BUFFER_METAL, input.capacity + destination_capacity - 1);
        ma_import_result unchanged{reinterpret_cast<ma_buffer*>(uintptr_t(1)), 41, 42};
        CHECK(ma_buffer_import(tight, &input, policies[index], &unchanged) == MA_EOOM);
        CHECK(unchanged.buffer == reinterpret_cast<ma_buffer*>(uintptr_t(1)) &&
              unchanged.copied_bytes == 41 && unchanged.borrowed_bytes == 42);
        const auto rolled_back = memory(tight);
        CHECK(rolled_back.total_bytes == 0 && rolled_back.owned_bytes == 0 &&
              rolled_back.borrowed_bytes == 0 && rolled_back.reserved_bytes == 0 &&
              rolled_back.allocation_count == 0);
        ma_buffer* recovery = nullptr;
        CHECK(ma_buffer_zeros(tight, length, &recovery) == MA_OK);
        ma_buffer_release(recovery);
        CHECK(memory(tight).total_bytes == 0);
        ma_context_release(tight);

        auto* destination = context(MA_BUFFER_METAL, input.capacity + destination_capacity);
        destinations[index] = destination;
        CHECK(ma_buffer_import(destination, &input, MA_COPY_NEVER, &unchanged) == MA_ENOTSUP);
        CHECK(unchanged.buffer == reinterpret_cast<ma_buffer*>(uintptr_t(1)) &&
              unchanged.copied_bytes == 41 && unchanged.borrowed_bytes == 42);
        CHECK(memory(destination).total_bytes == 0);
        CHECK(ma_buffer_import(destination, &input, policies[index], &snapshots[index]) == MA_OK);
        CHECK(snapshots[index].copied_bytes == length && snapshots[index].borrowed_bytes == 0);
        const auto accounted = memory(destination);
        CHECK(accounted.owned_bytes == destination_capacity && accounted.borrowed_bytes == 0 &&
              accounted.reserved_bytes == 0 && accounted.total_bytes == destination_capacity &&
              accounted.peak_bytes == input.capacity + destination_capacity && accounted.allocation_count == 1);
        ma_buffer_view output{};
        CHECK(ma_buffer_export(snapshots[index].buffer, &output) == MA_OK);
        CHECK(ma_buffer_validate(&output, 64) == MA_OK);
        CHECK(output.kind == MA_BUFFER_METAL && output.metal_buffer && output.device_id &&
              output.host_base != input.host_base && output.byte_offset == 0 &&
              output.byte_length == length && output.capacity == destination_capacity);
        const auto* bytes = static_cast<const unsigned char*>(output.host_base);
        CHECK(std::memcmp(bytes, source.data() + offset, length) == 0);
        for (uint64_t i = length; i < output.capacity; ++i) CHECK(bytes[i] == 0);
        output.release(output.owner);
    }
    input.release(input.owner); // Each Metal snapshot now survives all source owners.
    for (size_t index = 0; index < snapshots.size(); ++index) {
        const void* data = nullptr;
        uint64_t bytes = 0;
        CHECK(ma_buffer_data(snapshots[index].buffer, &data, &bytes) == MA_OK);
        CHECK(bytes == length && std::memcmp(data, source.data() + offset, length) == 0);
        ma_buffer_release(snapshots[index].buffer);
        CHECK(memory(destinations[index]).total_bytes == 0);
        ma_context_release(destinations[index]);
    }
}

static void maximum_length_failure_rolls_back() {
    auto* ctx = context(MA_BUFFER_METAL, std::numeric_limits<uint64_t>::max());
    auto* output = reinterpret_cast<ma_buffer*>(uintptr_t(1));
    CHECK(ma_buffer_zeros(ctx, std::numeric_limits<uint64_t>::max() / 2, &output) == MA_EOOM);
    CHECK(output == reinterpret_cast<ma_buffer*>(uintptr_t(1)));
    char diagnostic[1024]{};
    CHECK(ma_context_error_copy(ctx, diagnostic, sizeof(diagnostic)) == MA_OK);
    CHECK(std::strstr(diagnostic, "maxBufferLength"));
    const auto after = memory(ctx);
    CHECK(after.total_bytes == 0 && after.owned_bytes == 0 && after.reserved_bytes == 0);
    CHECK(after.allocation_count == 0);
    ma_buffer* small = nullptr;
    CHECK(ma_buffer_zeros(ctx, 8, &small) == MA_OK);
    ma_buffer_release(small);
    const auto released = memory(ctx); // the unbounded budget's cache keeps it
    CHECK(released.owned_bytes == 0 && released.total_bytes == released.cached_bytes);
    ma_context_release(ctx);
}

static void disabled_backend() {
    auto* ctx = context(MA_BUFFER_METAL);
    auto* unchanged = reinterpret_cast<ma_buffer*>(uintptr_t(1));
    CHECK(ma_buffer_zeros(ctx, 64, &unchanged) == MA_ENOTSUP);
    CHECK(unchanged == reinterpret_cast<ma_buffer*>(uintptr_t(1)));
    CHECK(memory(ctx).total_bytes == 0);
    ma_context_release(ctx);
}

int main(int argc, char** argv) {
    cpu_and_lazy_contexts();
    if (argc == 2 && std::strcmp(argv[1], "--disabled") == 0) {
        disabled_backend();
        std::puts("S1 CPU build and explicit disabled-Metal behavior passed");
        return 0;
    }
    CHECK(argc == 1);
#if defined(__unix__) || defined(__APPLE__)
    child_before_device_initialization();
#endif
    concurrent_first_allocations();
    exported_slice_owns_storage();
    one_page_budget_accounts_for_padding();
    sliced_cpu_descriptor_imports_as_metal_snapshot();
    maximum_length_failure_rolls_back();
#if defined(__unix__) || defined(__APPLE__)
    auto native = ma::detail::allocate_metal(64);
    child_check([&] { native.owner.reset(); });
#endif
    std::puts("S1 owned Metal storage, retained views, concurrency, fork guards and rollback passed");
}
