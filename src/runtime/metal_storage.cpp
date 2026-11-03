#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include "metal_device.hpp"

#include <limits>
#include <memory>
#include <utility>
#include <unistd.h>

namespace ma::detail {
const std::shared_ptr<DeviceOwner>& shared_device() {
    require_original_process();
    static const auto owner = [] {
        auto result = std::make_shared<DeviceOwner>();
        result->device = MTL::CreateSystemDefaultDevice();
        if (!result->device)
            throw Error(MA_ENOTSUP, "No Metal device is available for shared storage");
        result->registry_id = result->device->registryID();
        result->max_buffer_length = result->device->maxBufferLength();
        if (!result->registry_id || !result->max_buffer_length)
            throw Error(MA_EBACKEND, "Metal device returned invalid allocation capabilities");
        return result;
    }();
    return owner;
}

namespace {
struct BufferOwner {
    std::shared_ptr<DeviceOwner> device;
    MTL::Buffer* buffer = nullptr;

    ~BufferOwner() {
        if (::getpid() == metal_process && buffer) buffer->release();
        // The shared device owner survives the buffer release and any static
        // cache teardown; no Python object, callback or GIL is involved.
    }
};
} // namespace

RawAllocation allocate_metal(uint64_t capacity) {
    require_original_process();
    if (!capacity) throw Error(MA_EINVAL, "Metal allocation capacity must be positive");
    if (capacity > std::numeric_limits<NS::UInteger>::max())
        throw Error(MA_EOVERFLOW, "Metal allocation capacity exceeds NSUInteger");

    AutoreleasePool pool;
    auto device = shared_device();
    if (capacity > device->max_buffer_length)
        throw Error(MA_EOOM, "Metal allocation exceeds device maxBufferLength");

    // Allocate the C++ owner before acquiring the native object, so an owner
    // allocation failure cannot leak a retained MTLBuffer.
    auto owner = std::make_shared<BufferOwner>();
    owner->device = std::move(device);
    constexpr MTL::ResourceOptions options = MTL::ResourceStorageModeShared |
        MTL::ResourceHazardTrackingModeTracked | MTL::ResourceCPUCacheModeDefaultCache;
    owner->buffer = owner->device->device->newBuffer(static_cast<NS::UInteger>(capacity), options);
    if (!owner->buffer) throw Error(MA_EOOM, "Metal shared-buffer allocation failed");

    void* host = owner->buffer->contents();
    if (!host || reinterpret_cast<uintptr_t>(host) % 64 ||
        owner->buffer->length() != capacity ||
        owner->buffer->storageMode() != MTL::StorageModeShared ||
        owner->buffer->hazardTrackingMode() != MTL::HazardTrackingModeTracked)
        throw Error(MA_EBACKEND, "Metal returned an incompatible shared-buffer allocation");
    // Metal can round a non-page-aligned length up internally. The runtime
    // reserves page-rounded Metal capacities; never undercharge extra bytes.
    if (owner->buffer->allocatedSize() > capacity)
        throw Error(MA_EBACKEND, "Metal allocatedSize exceeds the reserved capacity");

    return {owner, host, owner->buffer, owner->device->registry_id, capacity};
}
} // namespace ma::detail
