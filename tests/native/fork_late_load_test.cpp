// The library loaded for the first time in a fork child, as when a Python
// process imports metal_arrow, forks and calls it only in the children. The
// parent used threads and libdispatch but never loaded the library, so the
// child must find out about the fork from the kernel. A process the child
// spawns has called exec and gets Metal back.
// Usage: ma_fork_late_load_test <libmetalarrow> [--exec-child]
#include "fork_support.hpp"

#include <cstring>
#include <spawn.h>
#include <thread>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

extern char** environ;

using namespace fork_test;

namespace {
const char* library_path = nullptr;

Api load() {
    void* library = ::dlopen(library_path, RTLD_NOW | RTLD_LOCAL);
    if (!library) std::fprintf(stderr, "dlopen(%s): %s\n", library_path, ::dlerror());
    CHECK(library);
    return Api(library);
}

void check_cpu_sort(const Api& api, const std::vector<uint64_t>& keys, const std::vector<uint64_t>& expected) {
    ma_context* ctx = context(api, MA_BUFFER_CPU);
    std::vector<uint64_t> sorted;
    CHECK(sort_keys(api, ctx, keys, sorted) == MA_OK && sorted == expected);
    api.context_release(ctx);
}

// Runs in a process spawned by the fork child: exec ends the fork state.
int exec_child() {
    const Api api = load();
    CHECK(!api.forked_child());
    ma_context* metal = context(api, MA_BUFFER_METAL);
    ma_buffer* buffer = nullptr;
#ifdef MA_TEST_METAL
    CHECK(api.buffer_zeros(metal, 64, &buffer) == MA_OK && buffer);
    api.buffer_release(buffer);
#else
    CHECK(api.buffer_zeros(metal, 64, &buffer) == MA_ENOTSUP && !buffer);
#endif
    api.context_release(metal);
    const auto keys = random_keys(5);
    check_cpu_sort(api, keys, sorted_copy(keys));
    return 0;
}

void spawn_exec_child() {
#ifdef __APPLE__
    char self[4096];
    uint32_t size = sizeof(self);
    CHECK(::_NSGetExecutablePath(self, &size) == 0);
    char exec_flag[] = "--exec-child";
    char* argv[] = {self, const_cast<char*>(library_path), exec_flag, nullptr};
    pid_t child = 0;
    CHECK(::posix_spawn(&child, self, nullptr, nullptr, argv, environ) == 0);
    int status = 0;
    CHECK(::waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
#endif
}
} // namespace

int main(int argc, char** argv) {
    CHECK(argc >= 2);
    library_path = argv[1];
    if (argc >= 3 && std::strcmp(argv[2], "--exec-child") == 0) return exec_child();

    // A host that has used threads and libdispatch before it forks.
    std::thread([] {}).join();
    start_dispatch_worker();
    const auto keys = random_keys(3);
    const auto expected = sorted_copy(keys);
    in_child([&] {
        check_dispatch_poisoned();
        const Api api = load();
        CHECK(api.forked_child());
        check_metal_storage_refused(api);
        check_cpu_sort(api, keys, expected);
        // Its own children inherit the fork state.
        in_child([&] {
            CHECK(api.forked_child());
            check_metal_storage_refused(api);
            check_cpu_sort(api, keys, expected);
        });
        spawn_exec_child();
    });
    std::puts("Library loaded after fork: Metal refused, parallel CPU routes on threads, exec restores Metal");
}
