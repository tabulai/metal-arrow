#include "ma_runtime.h"

#include <new>
#include <pthread.h>
#include <unistd.h>
#ifdef MA_HAS_METAL_STARTUP
#include <pthread/qos.h>
#endif

namespace {
// Capture at library load, without starting a worker or entering Metal. Check
// before any inherited thread handle is read or joined after fork.
const pid_t startup_process = ::getpid();
}

struct ma_startup_probe {
    ma_context_options options{};
    pthread_t worker{};
    ma_status status = MA_EBACKEND;
    bool joined = false;
};

namespace {
#ifdef MA_HAS_METAL_STARTUP
void* run_probe(void* value) noexcept {
    auto* probe = static_cast<ma_startup_probe*>(value);
    ma_context* context = nullptr;
    ma_buffer* buffer = nullptr;
    try {
        probe->status = ma_context_create(&probe->options, &context);
        if (probe->status == MA_OK)
            probe->status = ma_buffer_zeros(context, 8, &buffer);
    } catch (const std::bad_alloc&) {
        probe->status = MA_EOOM;
    } catch (...) {
        probe->status = MA_EBACKEND;
    }
    // The existing native entry points never throw. Keep owners local to this
    // worker; joining establishes visibility of both the status and cleanup.
    if (buffer) ma_buffer_release(buffer);
    if (context) ma_context_release(context);
    return nullptr;
}
#endif

ma_status join_probe(ma_startup_probe* probe) noexcept {
    if (!probe->joined) {
        if (::pthread_join(probe->worker, nullptr) != 0) return MA_EBACKEND;
        probe->joined = true;
    }
    return MA_OK;
}
}

extern "C" ma_status ma_startup_probe_begin(const ma_context_options* options,
                                            ma_startup_probe** out) {
    if (::getpid() != startup_process) return MA_ESTATE;
    if (!out || *out || !options || options->struct_size < sizeof(*options)) return MA_EINVAL;
    if (options->abi_version != MA_RUNTIME_ABI_VERSION ||
        (options->flags & ~MA_CONTEXT_POISON_UNWRITTEN) || options->reserved[0] || options->reserved[1] ||
        options->storage_kind != MA_BUFFER_METAL) return MA_ENOTSUP;
    if (!options->memory_limit_bytes || options->external_reservation_bytes > options->memory_limit_bytes)
        return MA_EINVAL;
#ifndef MA_HAS_METAL_STARTUP
    return MA_ENOTSUP;
#else
    // Do not silently boost callers with an unspecified/custom scheduling
    // policy. They retain the ordinary synchronous fallback instead.
    qos_class_t caller_class = QOS_CLASS_UNSPECIFIED;
    int relative = 0;
    if (::pthread_get_qos_class_np(::pthread_self(), &caller_class, &relative) != 0 ||
        caller_class == QOS_CLASS_UNSPECIFIED) return MA_ENOTSUP;
    pthread_attr_t attributes;
    if (::pthread_attr_init(&attributes) != 0) return MA_EBACKEND;
    const int policy = ::pthread_attr_set_qos_class_np(&attributes, caller_class, relative);
    if (policy != 0) {
        ::pthread_attr_destroy(&attributes);
        return MA_ENOTSUP;
    }
    auto* probe = new (std::nothrow) ma_startup_probe;
    if (!probe) {
        ::pthread_attr_destroy(&attributes);
        return MA_EOOM;
    }
    probe->options = *options;
    probe->options.struct_size = sizeof(probe->options);
    const int started = ::pthread_create(&probe->worker, &attributes, run_probe, probe);
    ::pthread_attr_destroy(&attributes);
    if (started != 0) {
        delete probe;
        return MA_EBACKEND;
    }
    // No fallible work after the native worker takes ownership of its input.
    // ctypes may deliver KeyboardInterrupt on return; the caller already owns
    // this exact slot and can always join/release it from its finally block.
    *out = probe;
    return MA_OK;
#endif
}

extern "C" ma_status ma_startup_probe_wait(ma_startup_probe* probe) {
    if (::getpid() != startup_process) return MA_ESTATE;
    if (!probe) return MA_EINVAL;
    const auto status = join_probe(probe);
    return status == MA_OK ? probe->status : status;
}

extern "C" ma_status ma_startup_probe_release(ma_startup_probe** slot) {
    if (!slot) return MA_EINVAL;
    if (!*slot) return MA_OK;
    if (::getpid() != startup_process) {
        *slot = nullptr;
        return MA_ESTATE;
    }
    auto* probe = *slot;
    const auto status = join_probe(probe);
    if (status != MA_OK) return status; // Keep ownership visible for a retry.
    *slot = nullptr;
    delete probe;
    return MA_OK;
}
