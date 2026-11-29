// Private support for the ctypes binding, including builds without _ma_native.
// ctypes supplies these stable CPython functions so the core need not link libpython.
#include "dlpack.hpp"
#include "ma/arrow_c_abi.h"

#include <cstdlib>
#include <unistd.h>

namespace {

// Mirrored by _DLPackOwner in _table.py. Only the descriptor is safe to free
// in a forked child. The creator owns the native buffer and Arrow release hooks.
struct DLPackOwner {
    void (*release_view)(void*);
    void* view_owner;
    ArrowArray array;
    int64_t pid;
};

template <class Tensor>
void release_owned_tensor(Tensor* tensor) noexcept {
    auto* owner = static_cast<DLPackOwner*>(tensor->manager_ctx);
    if (owner->pid == getpid()) {
        if (owner->release_view) owner->release_view(owner->view_owner);
        if (owner->array.release) owner->array.release(&owner->array);
    }
    // Both ctypes block layouts start with the managed tensor.
    std::free(tensor);
}

}  // namespace

struct _object;
using PyObject = _object;
using Destructor = void (*)(PyObject*);
using NewCapsule = PyObject* (*)(void*, const char*, Destructor);
using Fetch = void (*)(PyObject**, PyObject**, PyObject**);
using Restore = void (*)(PyObject*, PyObject*, PyObject*);
using IsValid = int (*)(PyObject*, const char*);
using GetPointer = void* (*)(PyObject*, const char*);

// Takes ownership of the initialized ctypes block, including on allocation failure.
extern "C" PyObject* metal_arrow_py_dlpack_capsule(
        NewCapsule make_capsule, Fetch fetch, Restore restore, IsValid is_valid, GetPointer get_pointer,
        void* tensor, int versioned) {
    static const struct {
        Fetch fetch;
        Restore restore;
        IsValid is_valid;
        GetPointer get_pointer;
    } api{fetch, restore, is_valid, get_pointer};

    static const auto release = [](void* ptr, bool is_versioned) {
        // A release hook may call into Python while a consumer's error is pending.
        // Keep the exception outside Python until cleanup has completely returned.
        PyObject *type, *value, *traceback;
        api.fetch(&type, &value, &traceback);
        if (is_versioned) release_dlpack_tensor<DLManagedTensorVersioned>(ptr);
        else release_dlpack_tensor<DLManagedTensor>(ptr);
        api.restore(type, value, traceback);
    };

    auto destroy_capsule = [](PyObject* capsule) {
        // A consumer takes ownership by renaming the capsule. Only release
        // tensors whose original name still identifies us as their owner.
        if (api.is_valid(capsule, kDLPackLegacyCapsuleName)) {
            release(api.get_pointer(capsule, kDLPackLegacyCapsuleName), false);
        } else if (api.is_valid(capsule, kDLPackVersionedCapsuleName)) {
            release(api.get_pointer(capsule, kDLPackVersionedCapsuleName), true);
        }
    };

    if (versioned) static_cast<DLManagedTensorVersioned*>(tensor)->deleter = release_owned_tensor;
    else static_cast<DLManagedTensor*>(tensor)->deleter = release_owned_tensor;
    const char* name = versioned ? kDLPackVersionedCapsuleName : kDLPackLegacyCapsuleName;
    PyObject* capsule = make_capsule(tensor, name, destroy_capsule);
    if (!capsule) release(tensor, versioned);
    return capsule;
}
