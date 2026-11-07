#include "ma_runtime.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "startup failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

static ma_context_options options(uint32_t kind = MA_BUFFER_METAL, uint64_t limit = 1 << 20) {
    return {sizeof(ma_context_options), MA_RUNTIME_ABI_VERSION, kind, 0, limit, 0, {0, 0}};
}

template<class F> static void child_check(F function) {
    const auto child = ::fork();
    CHECK(child >= 0);
    if (child == 0) {
        ::alarm(5);
        function();
        ::_exit(0);
    }
    int status = 0;
    CHECK(::waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

int main(int argc, char** argv) {
    const bool disabled = argc > 1 && std::strcmp(argv[1], "--disabled") == 0;
    auto settings = options();
    ma_startup_probe* probe = nullptr;
    CHECK(ma_startup_probe_begin(nullptr, &probe) == MA_EINVAL && !probe);
    CHECK(ma_startup_probe_begin(&settings, nullptr) == MA_EINVAL);
    CHECK(ma_startup_probe_wait(nullptr) == MA_EINVAL);
    CHECK(ma_startup_probe_release(nullptr) == MA_EINVAL);
    CHECK(ma_startup_probe_release(&probe) == MA_OK && !probe);
    CHECK(ma_context_release_slot(nullptr) == MA_EINVAL);
    ma_context* empty = nullptr;
    CHECK(ma_context_release_slot(&empty) == MA_OK && !empty);
    auto invalid = settings;
    invalid.struct_size = 4;
    CHECK(ma_startup_probe_begin(&invalid, &probe) == MA_EINVAL && !probe);
    invalid = settings; invalid.abi_version++;
    CHECK(ma_startup_probe_begin(&invalid, &probe) == MA_ENOTSUP && !probe);
    invalid = settings; invalid.flags = 2;
    CHECK(ma_startup_probe_begin(&invalid, &probe) == MA_ENOTSUP && !probe);
    invalid = settings; invalid.reserved[1] = 1;
    CHECK(ma_startup_probe_begin(&invalid, &probe) == MA_ENOTSUP && !probe);
    invalid = settings; invalid.storage_kind = MA_BUFFER_CPU;
    CHECK(ma_startup_probe_begin(&invalid, &probe) == MA_ENOTSUP && !probe);
    invalid = settings; invalid.memory_limit_bytes = 0;
    CHECK(ma_startup_probe_begin(&invalid, &probe) == MA_EINVAL && !probe);
    invalid = settings; invalid.external_reservation_bytes = invalid.memory_limit_bytes + 1;
    CHECK(ma_startup_probe_begin(&invalid, &probe) == MA_EINVAL && !probe);

    auto cpu = options(MA_BUFFER_CPU);
    ma_context* context = nullptr;
    CHECK(ma_context_create(&cpu, &context) == MA_OK);
    CHECK(ma_buffer_release_slot(nullptr) == MA_EINVAL);
    ma_buffer* buffer = nullptr;
    CHECK(ma_buffer_release_slot(&buffer) == MA_OK && !buffer);
    CHECK(ma_buffer_zeros(context, 8, &buffer) == MA_OK);
    child_check([&] {
        ma_startup_probe* child_probe = nullptr;
        CHECK(ma_startup_probe_begin(&settings, &child_probe) == MA_ESTATE && !child_probe);
        CHECK(ma_buffer_release_slot(&buffer) == MA_ESTATE && !buffer);
        CHECK(ma_context_release_slot(&context) == MA_ESTATE && !context);
    });
    CHECK(ma_buffer_release_slot(&buffer) == MA_OK && !buffer);
    CHECK(ma_buffer_release_slot(&buffer) == MA_OK && !buffer);
    CHECK(ma_context_release_slot(&context) == MA_OK && !context);
    CHECK(ma_context_release_slot(&context) == MA_OK && !context);

    if (disabled) {
        CHECK(ma_startup_probe_begin(&settings, &probe) == MA_ENOTSUP && !probe);
        std::puts("CPU startup fallback and release-slot C ABI passed");
        return 0;
    }

    CHECK(ma_startup_probe_begin(&settings, &probe) == MA_OK && probe);
    auto* original = probe;
    CHECK(ma_startup_probe_begin(&settings, &probe) == MA_EINVAL && probe == original);
    CHECK(ma_startup_probe_wait(probe) == MA_OK);
    CHECK(ma_startup_probe_wait(probe) == MA_OK);
    child_check([&] {
        CHECK(ma_startup_probe_wait(probe) == MA_ESTATE);
        CHECK(ma_startup_probe_release(&probe) == MA_ESTATE && !probe);
        CHECK(ma_startup_probe_release(&probe) == MA_OK);
    });
    CHECK(ma_startup_probe_release(&probe) == MA_OK && !probe);
    CHECK(ma_startup_probe_release(&probe) == MA_OK && !probe);

    // Release is a mandatory join even when wait was never called.
    CHECK(ma_startup_probe_begin(&settings, &probe) == MA_OK);
    CHECK(ma_startup_probe_release(&probe) == MA_OK && !probe);
    auto tight = options(MA_BUFFER_METAL, 1);
    CHECK(ma_startup_probe_begin(&tight, &probe) == MA_OK);
    CHECK(ma_startup_probe_wait(probe) == MA_EOOM);
    CHECK(ma_startup_probe_release(&probe) == MA_OK && !probe);

    std::array<std::thread, 8> callers;
    for (auto& caller : callers) caller = std::thread([&] {
        ma_startup_probe* own = nullptr;
        CHECK(ma_startup_probe_begin(&settings, &own) == MA_OK);
        CHECK(ma_startup_probe_wait(own) == MA_OK);
        CHECK(ma_startup_probe_release(&own) == MA_OK && !own);
    });
    for (auto& caller : callers) caller.join();

    // Startup uses throwaway owners; the actual session starts with no storage
    // charge, allocation/cache count, dispatch, or peak inherited from probing.
    CHECK(ma_context_create(&settings, &context) == MA_OK);
    ma_memory_info memory{};
    memory.struct_size = sizeof(memory); memory.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_memory_info(context, &memory) == MA_OK);
    CHECK(!memory.total_bytes && !memory.peak_bytes && !memory.allocation_count && !memory.cached_bytes);
    ma_execution_info execution{};
    execution.struct_size = sizeof(execution); execution.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_execution_info(context, &execution) == MA_OK);
    CHECK(!execution.native_allocations && !execution.gpu_dispatches);
    CHECK(ma_context_release_slot(&context) == MA_OK && !context);
    std::puts("Joined startup, failed probe, concurrent owners, fork and fresh counters passed");
}
