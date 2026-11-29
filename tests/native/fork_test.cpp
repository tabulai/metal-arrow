// Fork after the library loaded and after its first calls: the child refuses
// inherited handles and Metal, and its parallel CPU routes run on threads
// because the parent's libdispatch workers poison the child's queues.
#include "fork_support.hpp"
#include "ma/detail/parallel.hpp"
#include "ma/detail/process.hpp"

#include <atomic>
#include <memory>
#include <string>

using namespace fork_test;
namespace parallel = ma::detail::parallel;

namespace {
void apply_runs_every_index_once(size_t count) {
    const auto hits = std::make_unique<std::atomic<uint32_t>[]>(count);
    parallel::apply(count, [&](size_t i) noexcept { hits[i].fetch_add(1, std::memory_order_relaxed); });
    for (size_t i = 0; i < count; ++i) CHECK(hits[i].load() == 1);
}

void forked_child_follows_processes(const Api& api) {
    CHECK(!ma::detail::forked_child() && !api.forked_child());
    in_child([&] {
        CHECK(ma::detail::forked_child() && api.forked_child());
        in_child([&] { CHECK(api.forked_child()); });
    });
    CHECK(!api.forked_child());
}

void parallel_loops_in_child() {
    // The original process runs on libdispatch.
    apply_runs_every_index_once(1 << 16);
    start_dispatch_worker();
    in_child([] {
        check_dispatch_poisoned();
        for (const size_t count : {size_t{2}, size_t{31}, size_t{1} << 16}) apply_runs_every_index_once(count);
        // An inner loop runs inline on the worker that reached it.
        std::atomic<uint64_t> inner{0};
        parallel::apply(64, [&](size_t) noexcept {
            parallel::apply(16, [&](size_t) noexcept { inner.fetch_add(1, std::memory_order_relaxed); });
        });
        CHECK(inner.load() == 64 * 16);
        // Lane failures still reach the caller, lowest lane first.
        try {
            parallel::run_lanes(8, [](unsigned lane) {
                if (lane == 3 || lane == 5) throw ma::detail::Error(MA_EINVAL, "lane " + std::to_string(lane));
            });
            CHECK(false);
        } catch (const ma::detail::Error& error) {
            CHECK(error.status == MA_EINVAL && std::string(error.what()) == "lane 3");
        }
    });
}

void routes_after_first_call(const Api& api) {
#ifdef MA_TEST_METAL
    const uint32_t storage = MA_BUFFER_METAL;
#else
    const uint32_t storage = MA_BUFFER_CPU;
#endif
    // The parent's first calls start libdispatch workers and, with Metal, the
    // device and the GPU runtime.
    ma_context* parent = context(api, storage);
    const auto keys = random_keys(11);
    const auto expected = sorted_copy(keys);
    std::vector<uint64_t> sorted;
    CHECK(sort_keys(api, parent, keys, sorted) == MA_OK && sorted == expected);
#ifdef MA_TEST_METAL
    CHECK(sort_keys(api, parent, keys, sorted, MA_EXECUTION_GPU) == MA_OK && sorted == expected);
#endif
    start_dispatch_worker();
    const auto in_fork = [&] {
        CHECK(api.forked_child());
        check_dispatch_poisoned();
        // Inherited handles fail before any inherited lock or Metal object.
        std::vector<uint64_t> unused;
        CHECK(sort_keys(api, parent, keys, unused) == MA_ESTATE);
        check_metal_storage_refused(api);
        ma_context* fresh = context(api, MA_BUFFER_CPU);
        std::vector<uint64_t> result;
        CHECK(sort_keys(api, fresh, keys, result) == MA_OK && result == expected);
        CHECK(sort_keys(api, fresh, keys, result, MA_EXECUTION_GPU) == MA_ENOTSUP);
        CHECK(sort_keys(api, fresh, keys, result, MA_EXECUTION_AUTO) == MA_OK && result == expected);
        api.context_release(fresh);
    };
    in_child([&] {
        in_fork();
        in_child(in_fork); // a grandchild as well
    });
    // The parent keeps libdispatch and Metal.
    CHECK(!api.forked_child());
    CHECK(sort_keys(api, parent, keys, sorted) == MA_OK && sorted == expected);
#ifdef MA_TEST_METAL
    CHECK(sort_keys(api, parent, keys, sorted, MA_EXECUTION_GPU) == MA_OK && sorted == expected);
#endif
    api.context_release(parent);
}
} // namespace

int main() {
    const Api api(RTLD_DEFAULT);
    forked_child_follows_processes(api);
    parallel_loops_in_child();
    routes_after_first_call(api);
    std::puts("Fork children: inherited handles and Metal refused, parallel CPU routes on threads, parent unaffected");
}
