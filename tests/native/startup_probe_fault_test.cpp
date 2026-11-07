// Compile the production implementation against controlled pthread/core
// boundaries. Deterministic faults verify ownership and retry behavior without
// production fault hooks, driver failure injection, or timing assumptions.
#include "ma_runtime.h"
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <new>
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "startup fault failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
namespace {
std::atomic<int> fail_create{0}, fail_join{0}, create_mode{0}, buffer_mode{0};
std::atomic<int> live_contexts{0}, live_buffers{0}, completed_workers{0};
std::atomic<bool> unspecified{false};
std::mutex gate_mutex;
std::condition_variable gate_changed;
bool gate_open = true;
qos_class_t observed_class = QOS_CLASS_UNSPECIFIED;
int observed_relative = 0;
uint64_t observed_budget = 0;
int create_thread(pthread_t* thread, const pthread_attr_t* attributes, void* (*work)(void*), void* value) {
    if (fail_create.exchange(0)) return EAGAIN;
    return ::pthread_create(thread, attributes, work, value);
}
int join_thread(pthread_t thread, void** result) {
    if (fail_join.exchange(0)) return EINVAL;
    return ::pthread_join(thread, result);
}
int get_qos(pthread_t thread, qos_class_t* value, int* relative) {
    if (unspecified.load()) { *value = QOS_CLASS_UNSPECIFIED; *relative = 0; return 0; }
    return ::pthread_get_qos_class_np(thread, value, relative);
}
void open_gate() {
    { std::lock_guard lock(gate_mutex); gate_open = true; }
    gate_changed.notify_all();
}
}

struct ma_context { uint64_t budget; };
struct ma_buffer {};
extern "C" ma_status ma_context_create(const ma_context_options* options, ma_context** out) {
    { std::unique_lock lock(gate_mutex); gate_changed.wait(lock, [] { return gate_open; }); }
    CHECK(::pthread_get_qos_class_np(::pthread_self(), &observed_class, &observed_relative) == 0);
    observed_budget = options->memory_limit_bytes;
    if (create_mode.load() == 1) return MA_EOOM;
    *out = new ma_context{options->memory_limit_bytes};
    ++live_contexts;
    if (create_mode.load() == 2) throw std::bad_alloc();
    return MA_OK;
}
extern "C" ma_status ma_buffer_zeros(ma_context*, uint64_t size, ma_buffer** out) {
    CHECK(size == 8);
    if (buffer_mode.load() == 1) return MA_EOOM;
    *out = new ma_buffer;
    ++live_buffers;
    if (buffer_mode.load() == 2) throw std::bad_alloc();
    return MA_OK;
}
extern "C" void ma_buffer_release(ma_buffer* buffer) { delete buffer; --live_buffers; }
extern "C" void ma_context_release(ma_context* context) { delete context; --live_contexts; ++completed_workers; }

// All declarations above keep the real platform names; only calls inside the
// included implementation use these fault boundaries.
#define pthread_create create_thread
#define pthread_join join_thread
#define pthread_get_qos_class_np get_qos
#define MA_HAS_METAL_STARTUP 1
#include "../../src/runtime/startup_probe.cpp"
#undef pthread_create
#undef pthread_join
#undef pthread_get_qos_class_np

static ma_context_options options() {
    return {sizeof(ma_context_options), MA_RUNTIME_ABI_VERSION, MA_BUFFER_METAL, 0, 1 << 20, 0, {0, 0}};
}

static void policy_case() {
    auto settings = options();
    qos_class_t caller = QOS_CLASS_UNSPECIFIED, after = QOS_CLASS_UNSPECIFIED;
    int relative = 0, after_relative = 0;
    CHECK(::pthread_get_qos_class_np(::pthread_self(), &caller, &relative) == 0);
    ma_startup_probe* probe = nullptr;
    CHECK(ma_startup_probe_begin(&settings, &probe) == MA_OK);
    CHECK(ma_startup_probe_wait(probe) == MA_OK);
    CHECK(observed_class == caller && observed_relative == relative);
    CHECK(::pthread_get_qos_class_np(::pthread_self(), &after, &after_relative) == 0);
    CHECK(caller == after && relative == after_relative);
    CHECK(ma_startup_probe_release(&probe) == MA_OK && !probe);
}

int main() {
    auto settings = options();
    ma_startup_probe* probe = nullptr;
    fail_create = 1;
    CHECK(ma_startup_probe_begin(&settings, &probe) == MA_EBACKEND && !probe);
    unspecified = true;
    CHECK(ma_startup_probe_begin(&settings, &probe) == MA_ENOTSUP && !probe);
    unspecified = false;

    { std::lock_guard lock(gate_mutex); gate_open = false; }
    CHECK(ma_startup_probe_begin(&settings, &probe) == MA_OK);
    settings.memory_limit_bytes = 9; // Worker must own a copied options struct.
    const auto child = ::fork();
    CHECK(child >= 0);
    if (!child) {
        ::alarm(5);
        CHECK(ma_startup_probe_wait(probe) == MA_ESTATE);
        CHECK(ma_startup_probe_release(&probe) == MA_ESTATE && !probe);
        CHECK(ma_startup_probe_begin(&settings, &probe) == MA_ESTATE && !probe);
        ::_exit(0);
    }
    int status = 0;
    CHECK(::waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    open_gate();
    fail_join = 1;
    auto* owned = probe;
    CHECK(ma_startup_probe_release(&probe) == MA_EBACKEND && probe == owned);
    CHECK(ma_startup_probe_wait(probe) == MA_OK);
    CHECK(observed_budget == (1 << 20));
    CHECK(ma_startup_probe_release(&probe) == MA_OK && !probe);
    CHECK(!live_buffers && !live_contexts);

    for (int stage = 0; stage < 2; ++stage) for (int mode = 1; mode <= 2; ++mode) {
        create_mode = stage == 0 ? mode : 0;
        buffer_mode = stage == 1 ? mode : 0;
        CHECK(ma_startup_probe_begin(&settings, &probe) == MA_OK);
        CHECK(ma_startup_probe_wait(probe) == MA_EOOM);
        CHECK(!live_contexts && !live_buffers);
        CHECK(ma_startup_probe_release(&probe) == MA_OK && !probe);
    }
    create_mode = buffer_mode = 0;
    const int before = completed_workers;
    CHECK(ma_startup_probe_begin(&settings, &probe) == MA_OK);
    CHECK(ma_startup_probe_release(&probe) == MA_OK && !probe);
    CHECK(completed_workers == before + 1 && !live_contexts && !live_buffers);

    // Query real requested policy on the worker for each public caller class,
    // with a nonzero relative offset, without mutating this test's caller.
    for (auto policy : {QOS_CLASS_USER_INTERACTIVE, QOS_CLASS_USER_INITIATED,
                       QOS_CLASS_DEFAULT, QOS_CLASS_UTILITY, QOS_CLASS_BACKGROUND}) {
        pthread_attr_t attributes;
        CHECK(::pthread_attr_init(&attributes) == 0);
        CHECK(::pthread_attr_set_qos_class_np(&attributes, policy, -3) == 0);
        pthread_t caller;
        CHECK(::pthread_create(&caller, &attributes, [](void*) -> void* { policy_case(); return nullptr; }, nullptr) == 0);
        CHECK(::pthread_attr_destroy(&attributes) == 0);
        CHECK(::pthread_join(caller, nullptr) == 0);
    }
    CHECK(!live_contexts && !live_buffers);
    std::puts("Startup copied ownership, deterministic failure/retry, pending fork and actual QoS preservation passed");
}
