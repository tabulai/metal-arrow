#include "metal_device.hpp"
#include <CoreFoundation/CoreFoundation.h>
#include <dispatch/dispatch.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <memory>
#include <semaphore>
#include <thread>
#include <pthread/qos.h>
#include <utility>
#include <unistd.h>

namespace ma::detail {
namespace {
std::binary_semaphore parallel_copy_slot{1};

// Metal's first device enumeration reads these independent Foundation caches
// while opening the driver. Overlap their read-only initialization with that
// call; none of their values is used to select or configure the Metal device.
// This is optional work: a failed worker allocation leaves enumeration intact.
class DeviceStartupTasks {
    std::array<std::thread, 5> workers_;

public:
    DeviceStartupTasks() noexcept {
        // These short-lived threads can start at default QoS even when the
        // caller has higher QoS. Bound their promotion by the caller's policy.
        qos_class_t caller_qos = QOS_CLASS_UNSPECIFIED;
        int caller_relative = 0;
        const bool promote = pthread_get_qos_class_np(pthread_self(), &caller_qos, &caller_relative) == 0 &&
            (caller_qos == QOS_CLASS_USER_INTERACTIVE || caller_qos == QOS_CLASS_USER_INITIATED);
        for (size_t index = 0; index < workers_.size(); ++index) {
            try {
                workers_[index] = std::thread([index, caller_qos, caller_relative, promote] {
                    try {
                        if (promote) {
                            qos_class_t worker_qos = QOS_CLASS_UNSPECIFIED;
                            int worker_relative = 0;
                            if (pthread_get_qos_class_np(pthread_self(), &worker_qos, &worker_relative) == 0 &&
                                worker_qos == QOS_CLASS_DEFAULT) {
                                const int relative = caller_qos == QOS_CLASS_USER_INITIATED
                                    ? std::min(worker_relative, caller_relative) : worker_relative;
                                // Scheduling is best effort; failure keeps ordinary startup.
                                (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, relative);
                            }
                        }
                        AutoreleasePool pool;
                        if (index == 0) {
                            if (auto bundle = CFBundleGetMainBundle())
                                (void)CFBundleGetLocalInfoDictionary(bundle);
                        } else if (index == 1) {
                            if (auto languages = CFPreferencesCopyAppValue(CFSTR("AppleLanguages"),
                                                                         kCFPreferencesCurrentApplication))
                                CFRelease(languages);
                        } else if (index == 2) {
                            char path[4096];
                            (void)::confstr(_CS_DARWIN_USER_CACHE_DIR, path, sizeof(path));
                        } else if (index == 3) {
                            // IOSurface also queries application properties on
                            // the main bundle URL. Initialize LaunchServices'
                            // read-only metadata on a private URL object, so its
                            // resource-property cache is not shared by callers.
                            if (auto bundle = CFBundleGetMainBundle()) {
                                if (auto bundle_url = CFBundleCopyBundleURL(bundle)) {
                                    auto path = CFURLCopyFileSystemPath(bundle_url, kCFURLPOSIXPathStyle);
                                    CFRelease(bundle_url);
                                    if (path) {
                                        auto url = CFURLCreateWithFileSystemPath(nullptr, path,
                                            kCFURLPOSIXPathStyle, true);
                                        CFRelease(path);
                                        if (url) {
                                            CFTypeRef value = nullptr;
                                            CFErrorRef error = nullptr;
                                            (void)CFURLCopyResourcePropertyForKey(url, kCFURLIsApplicationKey,
                                                &value, &error);
                                            if (value) CFRelease(value);
                                            if (error) CFRelease(error);
                                            CFRelease(url);
                                        }
                                    }
                                }
                            }
                        } else {
                            // The sampled driver path reads localized system-version metadata.
                            // This public query may initialize the same caches; its value is unused.
                            if (auto info = NS::ProcessInfo::processInfo())
                                (void)info->operatingSystemVersionString();
                        }
                    } catch (...) {
                        // Warmup is best effort; the actual device operation
                        // below still reports every Metal error to its caller.
                    }
                });
            } catch (...) {
                break;
            }
        }
    }

    ~DeviceStartupTasks() {
        for (auto& worker : workers_)
            if (worker.joinable()) worker.join();
    }
};
} // namespace

void copy_metal_key_values(uint8_t* destination, const void* source, size_t bytes) {
    // Multiple contexts may import concurrently. Let one import fan out at
    // a time; other callers continue copying on their own thread.
    constexpr size_t minimum = 8u << 20;
    if (bytes < minimum || !parallel_copy_slot.try_acquire()) {
        std::memcpy(destination, source, bytes);
        return;
    }
    const size_t stripes = std::min<size_t>(12, bytes / (1u << 20));
    const size_t stride = (bytes / stripes / 64) * 64;
    const auto* input = static_cast<const uint8_t*>(source);
    // dispatch_apply joins every stripe before the caller publishes the buffer
    // or releases the Arrow producer. Workers touch only their byte ranges.
    dispatch_apply(stripes, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const size_t start = i * stride;
        const size_t length = i + 1 == stripes ? bytes - start : stride;
        std::memcpy(destination + start, input + start, length);
    });
    parallel_copy_slot.release();
}

namespace {
void copy_snapshot_stripe(uint8_t* destination, const SnapshotSpan* spans, size_t count,
                          size_t start, size_t end) {
    const auto* span = std::upper_bound(spans, spans + count, start,
        [](size_t offset, const SnapshotSpan& value) { return offset < value.end; });
    while (start < end) {
        const size_t stop = std::min(end, span->end);
        const size_t span_start = span == spans ? 0 : span[-1].end;
        if (span->source) std::memcpy(destination + start, span->source + (start - span_start), stop - start);
        else std::memset(destination + start, 0, stop - start);
        start = stop;
        ++span;
    }
}
} // namespace

void copy_metal_snapshot_values(uint8_t* destination, const SnapshotSpan* spans, size_t count, bool reused) {
    const size_t bytes = spans[count - 1].end;
    constexpr size_t tile = 1u << 20;
    if (bytes < 2 * tile || !parallel_copy_slot.try_acquire()) {
        copy_snapshot_stripe(destination, spans, count, 0, bytes);
        return;
    }
    // New shared pages incur first-write faults. Fewer concurrent faulting
    // writers help cold buffers; resident cache hits sustain more copy lanes.
    const size_t stripes = std::min<size_t>(reused ? 12 : 4, bytes / tile);
    const size_t stripe_size = (bytes / stripes / 64) * 64;
    dispatch_apply(stripes, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        copy_snapshot_stripe(destination, spans, count, i * stripe_size,
                             i + 1 == stripes ? bytes : (i + 1) * stripe_size);
    });
    parallel_copy_slot.release();
}

const std::shared_ptr<DeviceOwner>& shared_device() {
    require_original_process();
    static const auto owner = [] {
        DeviceStartupTasks startup;
        auto result = std::make_shared<DeviceOwner>();
        // Apple Silicon has one GPU. Enumerating it avoids the display-device
        // selection performed by CreateSystemDefaultDevice on a cold process.
        // Keep the system policy when enumeration does not yield one device.
        if (auto* devices = MTL::CopyAllDevices()) {
            if (devices->count() == 1)
                result->device = devices->object<MTL::Device>(0)->retain();
            devices->release();
        }
        if (!result->device) result->device = MTL::CreateSystemDefaultDevice();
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

RawAllocation wrap_metal_pages(const void* base, uint64_t capacity, std::shared_ptr<void> producer) {
    require_original_process();
    const auto first = reinterpret_cast<mach_vm_address_t>(base);
    mach_vm_address_t region = first;
    mach_vm_size_t size = 0;
    natural_t depth = UINT32_MAX;
    vm_region_submap_info_data_64_t info{};
    mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
    const auto status = mach_vm_region_recurse(mach_task_self(), &region, &size, &depth,
        reinterpret_cast<vm_region_recurse_info_t>(&info), &count);
    if (status != KERN_SUCCESS || info.is_submap || !(info.protection & VM_PROT_READ) ||
        region > first || first - region > size || capacity > size - (first - region))
        throw Error(MA_ENOTSUP, "no-copy pages must be in one readable VM region");

    AutoreleasePool pool;
    auto owner = std::make_shared<BufferOwner>();
    owner->device = shared_device();
    if (capacity > owner->device->max_buffer_length)
        throw Error(MA_ENOTSUP, "no-copy span exceeds Metal maxBufferLength");
    constexpr auto options = MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeTracked;
    // Metal may retain this resource past the last column or descriptor.
    // Its deallocator block keeps the source alive until Metal is actually
    // done. The allocation also pins the producer while it releases the
    // buffer, keeping any synchronous foreign callback outside the state lock.
    owner->buffer = owner->device->device->newBuffer(base, capacity, options,
        ^(void*, NS::UInteger) { (void)producer; });
    if (!owner->buffer || owner->buffer->contents() != base || owner->buffer->length() != capacity ||
        owner->buffer->storageMode() != MTL::StorageModeShared || owner->buffer->allocatedSize() > capacity)
        throw Error(MA_ENOTSUP, "Metal could not wrap these immutable pages without copying");
    return {owner, owner->buffer->contents(), owner->buffer, owner->device->registry_id, capacity};
}
} // namespace ma::detail
