#pragma once
#include "ma/detail/backend.hpp"
#include <cstdint>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace ma::detail {
struct BufferDeleter {
    void operator()(ma_buffer* buffer) const noexcept { ma_buffer_release(buffer); }
};
using BufferPtr = std::unique_ptr<ma_buffer, BufferDeleter>;
struct ReadView { const uint8_t* data; uint64_t size; };
// What a new owned buffer's logical bytes hold; its padding is always zero.
// `unfilled` is only for producers that write every logical byte before
// publishing: the bytes are uninitialized, or 0xA5 in poisoned contexts.
// `device_zero` and `device_unfilled` defer initialization to a GPU blit
// command encoder when first consumed by a GPU batch (or materialize on CPU
// if read/mutated on the host before any GPU batch claims them).
// `scratch_uninitialized` skips both logical and padding zero-fill for internal
// GPU scratch when context poisoning is disabled; when poisoning is enabled it
// poisons logical bytes with 0xA5 and zeroes padding like `device_unfilled`.
enum class Fill { zero, unfilled, device_zero, device_unfilled, scratch_uninitialized };

class Reservation {
public:
    struct Impl;
    Reservation() noexcept = default;
    explicit Reservation(Impl* value) noexcept : impl_(value) {}
    Reservation(const Reservation&) = delete;
    Reservation& operator=(const Reservation&) = delete;
    Reservation(Reservation&& other) noexcept : impl_(std::exchange(other.impl_, nullptr)) {}
    Reservation& operator=(Reservation&&) noexcept;
    ~Reservation();
private:
    Impl* impl_ = nullptr;
    friend BufferPtr allocate_reserved(ma_context*, Reservation&, uint64_t, Fill);
    friend BufferPtr wrap_immutable(ma_context*, const void*, uint64_t, const void*, uint64_t,
                                    std::shared_ptr<void>, bool);
};

uint64_t padded_capacity(uint64_t logical, ma_context* context = nullptr);
Reservation reserve(ma_context*, uint64_t bytes);
// Metal storage may reuse an idle cached buffer of the same capacity (or up to
// 1.5x capacity for allocations >= 64 KiB).
BufferPtr allocate_reserved(ma_context*, Reservation&, uint64_t logical, Fill = Fill::zero);
// Suballocates 256-byte-aligned scratch slices (up to 256 KiB) from persistent
// 2 MiB shared Metal arena slabs when budget/cache headroom permits; otherwise
// falls back to regular page-rounded allocation.
BufferPtr allocate_scratch(ma_context*, uint64_t logical, Fill = Fill::device_zero);
bool is_scratch_slice(const ma_buffer*);
// Only entire VM pages within the producer's witnessed immutable allocation
// may be exposed to Metal. The logical view can start at an interior byte.
BufferPtr wrap_immutable(ma_context*, const void* bytes, uint64_t length, const void* owner_base,
                         uint64_t owner_size, std::shared_ptr<void> producer, bool prefetch);
ReadView read(const ma_buffer*, ma_context* expected = nullptr);
// Validates buffer handle and optional context membership without waiting on
// an in-flight GPU producer or materializing deferred device fills.
uint64_t buffer_size(const ma_buffer*, ma_context* expected = nullptr);
uint64_t owned_capacity(const ma_buffer*);
// True only for a complete native allocation's logical span (excluding padding).
bool whole_owned_buffer(const ma_buffer*, uint64_t logical_bytes);
// The native Metal resource behind a buffer: offset is the buffer's first byte
// within that resource. MA_ENOTSUP for storage without a Metal resource.
struct DeviceView { void* resource; uint64_t offset; uint64_t size; };
DeviceView device_view(const ma_buffer*, ma_context* expected);
uint32_t storage_kind(ma_context*);
uint64_t available_headroom_bytes(ma_context*) noexcept;
struct BufferResidency {
    bool metal_owned = false;
    bool async_in_flight = false;
    bool host_ready = false;
    uint64_t size = 0;
};
BufferResidency buffer_residency(const ma_buffer*) noexcept;

struct BlitFill {
    void* metal_buffer = nullptr;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint8_t value = 0;
};
struct EventWait {
    void* event = nullptr;
    uint64_t value = 0;
};
struct PreparedGpuBatch {
    std::vector<EventWait> waits;
    std::vector<BlitFill> fills;
    std::vector<std::shared_ptr<void>> touched;
    std::vector<std::shared_ptr<void>> claimed;
    // Scratch arena slabs the batch reads only through GPU addresses.
    std::vector<std::shared_ptr<void>> slabs;
};
PreparedGpuBatch prepare_gpu_batch(ma_context*, const std::vector<const ma_buffer*>& bound_buffers,
                                   const std::vector<void*>& indirect_metal_buffers);
void complete_sync_gpu_batch(ma_context*, const PreparedGpuBatch&) noexcept;
std::shared_ptr<void> context_state_handle(ma_context*);
void attach_async_gpu_batch(ma_context*, const PreparedGpuBatch&, const ma_buffer* const* outputs,
                            size_t output_count, void* event, uint64_t ticket,
                            const std::shared_ptr<AsyncSync>& sync);
void register_async_gpu_submission(ma_context*, const std::shared_ptr<AsyncSync>& sync);
void retire_async_gpu(const std::shared_ptr<void>& state_handle, ma_context* waiter,
                      uint64_t gpu_ns, uint64_t wait_ns) noexcept;
void flush_async_gpu(ma_context*);

// GPU execution counters for ma_context_execution_info.
// Host time from a command buffer's commit until its wait returned.
void record_host_wait(ma_context*, uint64_t nanoseconds) noexcept;
void record_gpu(ma_context*, uint64_t operations, uint64_t command_buffers, uint64_t dispatches,
                uint64_t gpu_ns) noexcept;
// Scopes a public C ABI call so nested GPU helpers accumulate dispatches and
// command buffers while counting as a single completed gpu_operation on success.
class GpuOperationScope {
public:
    GpuOperationScope(ma_context* context, bool active) noexcept;
    GpuOperationScope(const GpuOperationScope&) = delete;
    GpuOperationScope& operator=(const GpuOperationScope&) = delete;
    ~GpuOperationScope() noexcept;
    void complete() noexcept;
private:
    ma_context* context_ = nullptr;
    bool outermost_ = false;
};
// Only newly allocated, unpublished buffers may be mutated by native builders.
uint8_t* mutable_data(ma_buffer*);
void check_context(ma_context*);
void set_error(ma_context*, ma_status, const char*) noexcept;

template<class Function> ma_status api(ma_context* context, Function&& function) noexcept {
    try {
        check_context(context);
        std::forward<Function>(function)();
        set_error(context, MA_OK, "");
        return MA_OK;
    } catch (const Error& error) {
        set_error(context, error.status, error.what());
        return error.status;
    } catch (const std::bad_alloc&) {
        set_error(context, MA_EOOM, "native allocation failed");
        return MA_EOOM;
    } catch (const std::exception& error) {
        set_error(context, MA_EBACKEND, error.what());
        return MA_EBACKEND;
    } catch (...) {
        set_error(context, MA_EBACKEND, "unknown native exception");
        return MA_EBACKEND;
    }
}
}
