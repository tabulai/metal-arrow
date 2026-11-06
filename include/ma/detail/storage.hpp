#pragma once
#include "ma/detail/backend.hpp"
#include <cstdint>
#include <memory>
#include <new>
#include <utility>

namespace ma::detail {
struct BufferDeleter {
    void operator()(ma_buffer* buffer) const noexcept { ma_buffer_release(buffer); }
};
using BufferPtr = std::unique_ptr<ma_buffer, BufferDeleter>;
struct ReadView { const uint8_t* data; uint64_t size; };
// What a new owned buffer's logical bytes hold; its padding is always zero.
// `unfilled` is only for producers that write every logical byte before
// publishing: the bytes are uninitialized, or 0xA5 in poisoned contexts.
enum class Fill { zero, unfilled };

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
    friend BufferPtr wrap_immutable(ma_context*, const void*, uint64_t, const void*, uint64_t, std::shared_ptr<void>);
};

uint64_t padded_capacity(uint64_t logical, ma_context* context = nullptr);
Reservation reserve(ma_context*, uint64_t bytes);
// Metal storage may reuse an idle cached buffer of the same capacity.
BufferPtr allocate_reserved(ma_context*, Reservation&, uint64_t logical, Fill = Fill::zero);
// Only entire VM pages within the producer's witnessed immutable allocation
// may be exposed to Metal. The logical view can start at an interior byte.
BufferPtr wrap_immutable(ma_context*, const void* bytes, uint64_t length, const void* owner_base,
                         uint64_t owner_size, std::shared_ptr<void> producer);
ReadView read(const ma_buffer*, ma_context* expected = nullptr);
uint64_t owned_capacity(const ma_buffer*);
// True only for a complete native allocation's logical span (excluding padding).
bool whole_owned_buffer(const ma_buffer*, uint64_t logical_bytes);
// The native Metal resource behind a buffer: offset is the buffer's first byte
// within that resource. MA_ENOTSUP for storage without a Metal resource.
struct DeviceView { void* resource; uint64_t offset; uint64_t size; };
DeviceView device_view(const ma_buffer*, ma_context* expected);
uint32_t storage_kind(ma_context*);
// GPU execution counters for ma_context_execution_info.
// Host time from a command buffer's commit until its wait returned.
void record_host_wait(ma_context*, uint64_t nanoseconds) noexcept;
void record_gpu(ma_context*, uint64_t operations, uint64_t command_buffers, uint64_t dispatches,
                uint64_t gpu_ns) noexcept;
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
