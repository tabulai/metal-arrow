// Fork detection shared by the Metal guards and the parallel CPU routes.
#include "ma/detail/process.hpp"

#include <atomic>
#include <dlfcn.h>
#include <pthread.h>
#include <stdexcept>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/acct.h>
#include <sys/sysctl.h>
#endif

namespace ma::detail {
namespace {
// Set in every child forked after the library loads; descendants inherit it.
// Unlike a process ID it cannot match again after the loading process exits.
std::atomic<bool> forked_after_load{false};

void mark_forked() noexcept { forked_after_load.store(true, std::memory_order_relaxed); }

// A library first loaded after fork saw neither the fork nor the parent's
// threads. The kernel keeps AFORK in the accounting flags from fork to exec.
bool forked_before_load() noexcept {
#ifdef __APPLE__
    int name[] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, ::getpid()};
    kinfo_proc info{};
    size_t size = sizeof(info);
    // Without an answer, keep the rule for a library loaded before the fork.
    if (::sysctl(name, 4, &info, &size, nullptr, 0) != 0 || size < sizeof(info)) return false;
    return (info.kp_proc.p_acflag & AFORK) != 0;
#else
    return false;
#endif
}

// A fork handler cannot be unregistered, so pin the library before adding
// one: unloading it would leave the handler pointing at unmapped code.
bool register_fork_handler() noexcept {
    Dl_info self{};
    if (!::dladdr(&forked_after_load, &self) || !self.dli_fname) return false;
    if (!::dlopen(self.dli_fname, RTLD_LAZY | RTLD_NOLOAD | RTLD_NODELETE)) return false;
    return ::pthread_atfork(nullptr, nullptr, &mark_forked) == 0;
}

// libc++ fills a guarded static, probing with dlopen, the first time any
// std::runtime_error is destroyed; Error derives from it. If another thread
// holds that guard at fork, the child's first error waits forever. Fill it now.
bool prepare_errors() noexcept {
    try {
        const std::runtime_error first("metal-arrow");
        return first.what()[0] != '\0';
    } catch (...) {
        return false;
    }
}

// Initialized while the library loads, without the guard a function-local
// static would need and a fork could leave locked.
const pid_t loading_process = ::getpid();
const bool loaded_after_fork = forked_before_load();
[[maybe_unused]] const bool fork_handler = register_fork_handler();
[[maybe_unused]] const bool errors_prepared = prepare_errors();
} // namespace

bool forked_child() noexcept {
    return loaded_after_fork || forked_after_load.load(std::memory_order_relaxed) ||
           ::getpid() != loading_process;
}
} // namespace ma::detail
