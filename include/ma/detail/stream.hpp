#pragma once
#include "ma/arrow_c_abi.h"
#include "ma/detail/backend.hpp"

#include <cerrno>
#include <cstring>
#include <new>
#include <unistd.h>

// Shared plumbing for native ArrowArrayStream producers. An owner type derives
// from StreamState and lives in private_data; callbacks are instantiated per
// owner type, so a release pointer also identifies the producing stream kind.
namespace ma::detail {
inline int status_errno(ma_status status) noexcept {
    switch (status) {
    case MA_EINVAL: return EINVAL;
    case MA_ENOTSUP: return ENOTSUP;
    case MA_EOVERFLOW: return EOVERFLOW;
    case MA_EOOM: return ENOMEM;
    case MA_ETIMEOUT: return ETIMEDOUT;
    default: return EIO;
    }
}
inline ma_status errno_status(int code) noexcept {
    switch (code) {
    case EINVAL: return MA_EINVAL;
    case ENOTSUP: return MA_ENOTSUP;
    case EOVERFLOW: return MA_EOVERFLOW;
    case ENOMEM: return MA_EOOM;
    case ETIMEDOUT: return MA_ETIMEOUT;
    default: return MA_EBACKEND;
    }
}

struct StreamState {
    pid_t pid = getpid();
    char error[256]{};
    void set_error(const char* message) noexcept {
        size_t size = 0;
        while (size + 1 < sizeof(error) && message[size]) ++size;
        std::memcpy(error, message, size);
        error[size] = '\0';
    }
};
template<class Owner> Owner* stream_owner(ArrowArrayStream* stream) noexcept {
    return stream ? static_cast<Owner*>(stream->private_data) : nullptr;
}
template<class Owner, class Function>
int stream_call(ArrowArrayStream* stream, Function&& function) noexcept {
    auto* owner = stream_owner<Owner>(stream);
    if (!owner) return EINVAL;
    // Check before touching inherited reference counts, allocation state or locks.
    if (owner->pid != getpid()) return EIO;
    try {
        function(*owner);
        owner->error[0] = '\0';
        return 0;
    } catch (const Error& error) {
        owner->set_error(error.what());
        return status_errno(error.status);
    } catch (const std::bad_alloc&) {
        owner->set_error("native allocation failed");
        return ENOMEM;
    } catch (...) {
        owner->set_error("native Arrow stream operation failed");
        return EIO;
    }
}
template<class Owner> const char* stream_last_error(ArrowArrayStream* stream) noexcept {
    auto* owner = stream_owner<Owner>(stream);
    if (!owner) return "invalid Arrow stream";
    if (owner->pid != getpid()) return "inherited Arrow stream is unusable after fork";
    return owner->error[0] ? owner->error : nullptr;
}
template<class Owner> void stream_release(ArrowArrayStream* stream) noexcept {
    auto* owner = stream_owner<Owner>(stream);
    if (!owner || owner->pid != getpid()) return;
    stream->release = nullptr;
    stream->private_data = nullptr;
    delete owner;
}
} // namespace ma::detail
