#pragma once
// Shared by the fork tests. They call the ABI through dlsym, so a test can
// load the library before or after it forks.
#include "ma_runtime.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#include <dlfcn.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#define CHECK(x)                                                                         \
    do {                                                                                 \
        if (!(x)) {                                                                      \
            std::fprintf(stderr, "fork test failed line %d (pid %d): %s\n", __LINE__,    \
                         static_cast<int>(::getpid()), #x);                              \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

namespace fork_test {
// Runs a block on a libdispatch worker thread and waits for it. From then on
// libdispatch poisons its queues in every child this process forks.
inline void start_dispatch_worker() {
#ifdef __APPLE__
    std::atomic<bool> ran{false};
    dispatch_group_t group = dispatch_group_create();
    dispatch_group_async_f(group, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), &ran,
                           [](void* flag) { static_cast<std::atomic<bool>*>(flag)->store(true); });
    dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
    dispatch_release(group);
    CHECK(ran.load());
#endif
}

// libdispatch SPI, used only to confirm that a child's queues are poisoned.
// Without it the tests still run; they just cannot prove the precondition.
inline void check_dispatch_poisoned() {
    using Probe = bool (*)();
    if (auto* probe = reinterpret_cast<Probe>(::dlsym(RTLD_DEFAULT, "_dispatch_is_fork_of_multithreaded_parent")))
        CHECK(probe());
}

template<class T> T symbol(void* library, const char* name) {
    void* address = ::dlsym(library, name);
    if (!address) std::fprintf(stderr, "missing symbol %s: %s\n", name, ::dlerror());
    CHECK(address);
    return reinterpret_cast<T>(address);
}

struct Api {
    decltype(&ma_context_create) context_create;
    decltype(&ma_context_release) context_release;
    decltype(&ma_context_error_copy) context_error_copy;
    decltype(&ma_buffer_copy_from_host) buffer_copy_from_host;
    decltype(&ma_buffer_zeros) buffer_zeros;
    decltype(&ma_buffer_data) buffer_data;
    decltype(&ma_buffer_release) buffer_release;
    decltype(&ma_cpu_sort_pairs) cpu_sort_pairs;
    bool (*forked_child)() noexcept; // ma::detail::forked_child, an internal symbol

    explicit Api(void* library)
        : context_create(symbol<decltype(context_create)>(library, "ma_context_create")),
          context_release(symbol<decltype(context_release)>(library, "ma_context_release")),
          context_error_copy(symbol<decltype(context_error_copy)>(library, "ma_context_error_copy")),
          buffer_copy_from_host(symbol<decltype(buffer_copy_from_host)>(library, "ma_buffer_copy_from_host")),
          buffer_zeros(symbol<decltype(buffer_zeros)>(library, "ma_buffer_zeros")),
          buffer_data(symbol<decltype(buffer_data)>(library, "ma_buffer_data")),
          buffer_release(symbol<decltype(buffer_release)>(library, "ma_buffer_release")),
          cpu_sort_pairs(symbol<decltype(cpu_sort_pairs)>(library, "ma_cpu_sort_pairs")),
          forked_child(symbol<decltype(forked_child)>(library, "_ZN2ma6detail12forked_childEv")) {}
};

inline ma_context* context(const Api& api, uint32_t storage) {
    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = storage;
    options.memory_limit_bytes = uint64_t{1} << 30;
    ma_context* result = nullptr;
    CHECK(api.context_create(&options, &result) == MA_OK);
    return result;
}

inline std::string diagnostic(const Api& api, ma_context* ctx) {
    char text[256]{};
    CHECK(api.context_error_copy(ctx, text, sizeof(text)) == MA_OK);
    return text;
}

// Large enough that the native CPU sort splits the work across lanes.
inline std::vector<uint64_t> random_keys(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<uint64_t> keys(size_t{1} << 21);
    for (auto& key : keys) key = rng();
    return keys;
}

inline ma_status sort_keys(const Api& api, ma_context* ctx, const std::vector<uint64_t>& keys,
                           std::vector<uint64_t>& sorted, ma_execution execution = MA_EXECUTION_CPU) {
    ma_buffer* input = nullptr;
    const uint64_t bytes = keys.size() * sizeof(uint64_t);
    if (const auto status = api.buffer_copy_from_host(ctx, keys.data(), bytes, &input); status != MA_OK)
        return status;
    const ma_fixed_width_view view{sizeof(view), MA_RUNTIME_ABI_VERSION, input, nullptr, 0, 0, keys.size(), 8, 0};
    ma_sort_pairs_result result{};
    const auto status = api.cpu_sort_pairs(ctx, &view, nullptr, 64, execution, &result);
    api.buffer_release(input);
    if (status != MA_OK) return status;
    const void* data = nullptr;
    uint64_t size = 0;
    CHECK(result.length == keys.size() && api.buffer_data(result.keys, &data, &size) == MA_OK && size >= bytes);
    const auto* first = static_cast<const uint64_t*>(data);
    sorted.assign(first, first + keys.size());
    api.buffer_release(result.keys);
    api.buffer_release(result.values);
    return MA_OK;
}

inline std::vector<uint64_t> sorted_copy(std::vector<uint64_t> keys) {
    std::sort(keys.begin(), keys.end());
    return keys;
}

// A child of a process that forked without exec is refused Metal storage
// before the device or the Objective-C runtime is touched.
inline void check_metal_storage_refused(const Api& api) {
    ma_context* metal = context(api, MA_BUFFER_METAL);
    ma_buffer* buffer = nullptr;
#ifdef MA_TEST_METAL
    CHECK(api.buffer_zeros(metal, 64, &buffer) == MA_ESTATE);
    CHECK(diagnostic(api, metal) == "Metal is unavailable after fork; use exec or spawn");
#else
    CHECK(api.buffer_zeros(metal, 64, &buffer) == MA_ENOTSUP);
#endif
    CHECK(!buffer);
    api.context_release(metal);
}

// Runs body in a forked child, which must exit normally within a minute.
template<class F> void in_child(F&& body) {
    const pid_t child = ::fork();
    CHECK(child >= 0);
    if (child == 0) {
        ::alarm(60); // a deadlock fails the test instead of hanging CTest
        body();
        ::_exit(0);
    }
    int status = 0;
    CHECK(::waitpid(child, &status, 0) == child);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
        std::fprintf(stderr, "child %d: %s %d\n", static_cast<int>(child),
                     WIFSIGNALED(status) ? "signal" : "exit status",
                     WIFSIGNALED(status) ? WTERMSIG(status) : WEXITSTATUS(status));
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}
} // namespace fork_test
