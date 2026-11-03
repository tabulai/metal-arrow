#include "ma.h"
#include <limits>

extern "C" ma_status ma_checked_add(uint64_t a, uint64_t b, uint64_t* out) {
    if (!out) return MA_EINVAL;
    if (b > std::numeric_limits<uint64_t>::max() - a) return MA_EOVERFLOW;
    *out = a + b;
    return MA_OK;
}
extern "C" ma_status ma_checked_mul(uint64_t a, uint64_t b, uint64_t* out) {
    if (!out) return MA_EINVAL;
    if (a && b > std::numeric_limits<uint64_t>::max() / a) return MA_EOVERFLOW;
    *out = a * b;
    return MA_OK;
}
extern "C" ma_status ma_buffer_validate(const ma_buffer_view* v, uint64_t align) {
    if (!v || v->struct_size < sizeof(ma_buffer_view)) return MA_EINVAL;
    if (v->abi_version != MA_BUFFER_ABI_VERSION) return MA_ENOTSUP;
    if (!align || (align & (align - 1))) return MA_EINVAL;
    if (v->flags & ~(MA_BUFFER_HOST_READABLE | MA_BUFFER_IMMUTABLE |
                     MA_BUFFER_PRODUCER_COMPLETE)) return MA_ENOTSUP;
    if (v->reserved[0] || v->reserved[1]) return MA_ENOTSUP;
    if (!v->owner || !v->retain || !v->release || !v->allocation_id) return MA_EINVAL;
    uint64_t end;
    auto status = ma_checked_add(v->byte_offset, v->byte_length, &end);
    if (status != MA_OK) return status;
    if (end > v->capacity) return MA_EINVAL;
    if (v->flags & MA_BUFFER_HOST_READABLE) {
        if (!v->host_base && v->capacity) return MA_EINVAL;
        uint64_t address;
        status = ma_checked_add(reinterpret_cast<uintptr_t>(v->host_base),
                                v->byte_offset, &address);
        if (status != MA_OK) return status;
        if (address % align) return MA_EINVAL;
        status = ma_checked_add(reinterpret_cast<uintptr_t>(v->host_base),
                                v->capacity, &address);
        if (status != MA_OK) return status;
    } else if (v->host_base) {
        return MA_EINVAL;
    }
    if (v->kind == MA_BUFFER_CPU) {
        if (!(v->flags & MA_BUFFER_HOST_READABLE) || v->metal_buffer ||
            v->device_id || v->completion_event || v->completion_value ||
            !(v->flags & MA_BUFFER_PRODUCER_COMPLETE)) return MA_EINVAL;
    } else if (v->kind == MA_BUFFER_METAL) {
        if (!v->metal_buffer || !v->device_id) return MA_EINVAL;
        if (v->byte_offset % align) return MA_EINVAL;
        if (!(v->flags & MA_BUFFER_PRODUCER_COMPLETE) &&
            (!v->completion_event || !v->completion_value)) return MA_EINVAL;
        if (!v->completion_event && v->completion_value) return MA_EINVAL;
    } else {
        return MA_ENOTSUP;
    }
    return MA_OK;
}
