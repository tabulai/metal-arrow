// parallel::apply outside libdispatch: forked children and other platforms.
#include "ma/detail/parallel.hpp"

namespace ma::detail::parallel {
namespace {
// True on a thread that is running apply_on_threads iterations.
thread_local bool on_apply_thread = false;
} // namespace

void apply_on_threads(size_t count, void* context, void (*step)(void*, size_t) noexcept) noexcept {
    std::atomic<size_t> next{0};
    const auto drain = [&]() noexcept {
        const bool nested = on_apply_thread;
        on_apply_thread = true;
        for (;;) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= count) break;
            step(context, i);
        }
        on_apply_thread = nested;
    };
    const size_t workers = on_apply_thread ? 1 : std::min<size_t>(count, hardware_lanes());
    std::array<std::thread, max_lanes - 1> threads;
    size_t started = 0;
    try {
        for (; started + 1 < workers; ++started) threads[started] = std::thread(drain);
    } catch (...) {
        // No more threads: the calling thread drains what is left.
    }
    drain();
    for (size_t i = 0; i < started; ++i) threads[i].join();
}
} // namespace ma::detail::parallel
