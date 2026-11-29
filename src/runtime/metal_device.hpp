#pragma once
// The process-wide Metal device shared by storage and compute. Only
// metal_storage.cpp defines the metal-cpp implementation macros.
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include "ma/detail/backend.hpp"
#include "ma/detail/process.hpp"

#include <memory>

namespace ma::detail {
// Only a process that has not forked since exec uses Metal, whether it forked
// after loading this library or loaded it after the fork. Check before
// touching a lazy static's guard, which could be inherited locked.
inline bool original_process() noexcept { return !forked_child(); }

inline void require_original_process() {
    if (!original_process()) throw Error(MA_ESTATE, "Metal is unavailable after fork; use exec or spawn");
}

struct AutoreleasePool {
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    AutoreleasePool() {
        if (!pool) throw Error(MA_EOOM, "Metal autorelease-pool allocation failed");
    }
    ~AutoreleasePool() {
        if (original_process() && pool) pool->release();
    }
    AutoreleasePool(const AutoreleasePool&) = delete;
    AutoreleasePool& operator=(const AutoreleasePool&) = delete;
};

struct DeviceOwner {
    MTL::Device* device = nullptr;
    uint64_t registry_id = 0;
    uint64_t max_buffer_length = 0;

    ~DeviceOwner() {
        // A child must not enter the inherited Objective-C/Metal runtime even
        // during teardown. These inherited resources are reclaimed by exit.
        if (original_process() && device) device->release();
    }
};

// Retains the sole GPU on first use, or the system default for another device
// count. Reports MA_ENOTSUP when neither API provides a device.
const std::shared_ptr<DeviceOwner>& shared_device();
} // namespace ma::detail
