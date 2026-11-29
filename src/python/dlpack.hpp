#pragma once

#include <cstdint>

// DLPack layouts shared by the extension and the ctypes capsule destructor.
inline constexpr const char* kDLPackLegacyCapsuleName = "dltensor";
inline constexpr const char* kDLPackVersionedCapsuleName = "dltensor_versioned";

struct DLPackVersion {
    uint32_t major;
    uint32_t minor;
};

struct DLDevice {
    int32_t device_type;
    int32_t device_id;
};

struct DLDataType {
    uint8_t code;
    uint8_t bits;
    uint16_t lanes;
};

struct DLTensor {
    void* data;
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t* shape;
    int64_t* strides;
    uint64_t byte_offset;
};

struct DLManagedTensor {
    DLTensor dl_tensor;
    void* manager_ctx;
    void (*deleter)(DLManagedTensor* self);
};

struct DLManagedTensorVersioned {
    DLPackVersion version;
    void* manager_ctx;
    void (*deleter)(DLManagedTensorVersioned* self);
    uint64_t flags;
    DLTensor dl_tensor;
};

template <class ManagedTensor>
void release_dlpack_tensor(void* ptr) {
    auto* tensor = static_cast<ManagedTensor*>(ptr);
    if (tensor && tensor->deleter) tensor->deleter(tensor);
}
