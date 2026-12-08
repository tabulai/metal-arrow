#ifndef Py_LIMITED_API
#define Py_LIMITED_API 0x030B0000
#endif
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "dlpack.hpp"
#include "ma.h"
#include "ma_runtime.h"
#include "ma_arrow.h"

namespace {

constexpr int kHandleContext = 1;
constexpr int kHandleBuffer = 2;
constexpr int kHandleColumn = 3;
constexpr int kHandleChunked = 4;
constexpr int kHandleTable = 5;
constexpr int kHandleWritableBuffer = 6;

constexpr const char* kArrowSchemaCapsuleName = "arrow_schema";
constexpr const char* kArrowArrayCapsuleName = "arrow_array";
constexpr const char* kArrowDeviceArrayCapsuleName = "arrow_device_array";
constexpr const char* kArrowStreamCapsuleName = "arrow_array_stream";

constexpr int32_t kDLCPU = 1;
constexpr int32_t kDLMetal = 8;
constexpr uint64_t kDLPackFlagReadOnly = 1ULL << 0;
constexpr uint64_t kDLPackFlagIsCopied = 1ULL << 1;

struct ArrowDeviceArray {
    ArrowArray array;
    int64_t device_id;
    int32_t device_type;
    int32_t _pad;
    void* sync_event;
    int64_t reserved[3];
};
static_assert(sizeof(ArrowDeviceArray) == 128, "ArrowDeviceArray must be 128 bytes");

template <typename FnPtr>
bool load_symbol(void* dl_handle, const char* name, FnPtr& out) noexcept {
    static_assert(sizeof(FnPtr) == sizeof(void*), "function pointer size must match void*");
    void* raw = dlsym(dl_handle, name);
    if (raw == nullptr) {
        out = nullptr;
        return false;
    }
    std::memcpy(&out, &raw, sizeof(FnPtr));
    return true;
}

struct BoundLib {
    uint64_t id = 0;
    std::string path;
    void* dl_handle = nullptr;

    // ma.h
    decltype(&::ma_buffer_validate) ma_buffer_validate = nullptr;
    decltype(&::ma_checked_add) ma_checked_add = nullptr;
    decltype(&::ma_checked_mul) ma_checked_mul = nullptr;

    // ma_runtime.h
    decltype(&::ma_context_create) ma_context_create = nullptr;
    decltype(&::ma_context_retain) ma_context_retain = nullptr;
    decltype(&::ma_context_release) ma_context_release = nullptr;
    decltype(&::ma_context_memory_info) ma_context_memory_info = nullptr;
    decltype(&::ma_context_error_copy) ma_context_error_copy = nullptr;
    decltype(&::ma_context_execution_info) ma_context_execution_info = nullptr;
    decltype(&::ma_context_cache_limit) ma_context_cache_limit = nullptr;
    decltype(&::ma_context_set_cache_limit) ma_context_set_cache_limit = nullptr;
    decltype(&::ma_context_trim) ma_context_trim = nullptr;
    decltype(&::ma_status_message) ma_status_message = nullptr;

    decltype(&::ma_buffer_zeros) ma_buffer_zeros = nullptr;
    decltype(&::ma_buffer_copy_from_host) ma_buffer_copy_from_host = nullptr;
    decltype(&::ma_buffer_retain) ma_buffer_retain = nullptr;
    decltype(&::ma_buffer_release) ma_buffer_release = nullptr;
    decltype(&::ma_buffer_data) ma_buffer_data = nullptr;
    decltype(&::ma_buffer_slice) ma_buffer_slice = nullptr;
    decltype(&::ma_buffer_import) ma_buffer_import = nullptr;
    decltype(&::ma_buffer_export) ma_buffer_export = nullptr;

    decltype(&::ma_cpu_take) ma_cpu_take = nullptr;
    decltype(&::ma_cpu_exclusive_scan_u64) ma_cpu_exclusive_scan_u64 = nullptr;
    decltype(&::ma_cpu_sort_pairs) ma_cpu_sort_pairs = nullptr;
    decltype(&::ma_cpu_invert_permutation) ma_cpu_invert_permutation = nullptr;
    decltype(&::ma_cpu_histogram) ma_cpu_histogram = nullptr;
    decltype(&::ma_cpu_sort_positions) ma_cpu_sort_positions = nullptr;
    decltype(&::ma_cpu_gather) ma_cpu_gather = nullptr;
    decltype(&::ma_cpu_symmetrize_coo) ma_cpu_symmetrize_coo = nullptr;
    decltype(&::ma_cpu_coo_to_csr) ma_cpu_coo_to_csr = nullptr;
    decltype(&::ma_cpu_segment_boundaries) ma_cpu_segment_boundaries = nullptr;
    decltype(&::ma_cpu_segment_reduce) ma_cpu_segment_reduce = nullptr;

    // ma_arrow.h
    decltype(&::ma_column_import) ma_column_import = nullptr;
    decltype(&::ma_column_import_for_execution) ma_column_import_for_execution = nullptr;
    decltype(&::ma_column_import_integer_nocopy) ma_column_import_integer_nocopy = nullptr;
    decltype(&::ma_column_retain) ma_column_retain = nullptr;
    decltype(&::ma_column_release) ma_column_release = nullptr;
    decltype(&::ma_column_get_info) ma_column_get_info = nullptr;
    decltype(&::ma_column_get_values_buffer) ma_column_get_values_buffer = nullptr;
    decltype(&::ma_column_export) ma_column_export = nullptr;
    decltype(&::ma_column_export_schema) ma_column_export_schema = nullptr;

    decltype(&::ma_chunked_create) ma_chunked_create = nullptr;
    decltype(&::ma_chunked_retain) ma_chunked_retain = nullptr;
    decltype(&::ma_chunked_release) ma_chunked_release = nullptr;
    decltype(&::ma_chunked_get_info) ma_chunked_get_info = nullptr;
    decltype(&::ma_chunked_get_chunk) ma_chunked_get_chunk = nullptr;
    decltype(&::ma_chunked_chunk_offset) ma_chunked_chunk_offset = nullptr;
    decltype(&::ma_chunked_export_schema) ma_chunked_export_schema = nullptr;
    decltype(&::ma_chunked_export_stream) ma_chunked_export_stream = nullptr;
    decltype(&::ma_chunked_import_stream) ma_chunked_import_stream = nullptr;

    decltype(&::ma_column_take) ma_column_take = nullptr;
    decltype(&::ma_column_filter) ma_column_filter = nullptr;
    decltype(&::ma_chunked_take) ma_chunked_take = nullptr;
    decltype(&::ma_chunked_filter) ma_chunked_filter = nullptr;
    decltype(&::ma_chunked_filter_count) ma_chunked_filter_count = nullptr;
    decltype(&::ma_chunked_combine) ma_chunked_combine = nullptr;

    decltype(&::ma_table_create) ma_table_create = nullptr;
    decltype(&::ma_table_retain) ma_table_retain = nullptr;
    decltype(&::ma_table_release) ma_table_release = nullptr;
    decltype(&::ma_table_get_info) ma_table_get_info = nullptr;
    decltype(&::ma_table_get_column) ma_table_get_column = nullptr;
    decltype(&::ma_table_export_schema) ma_table_export_schema = nullptr;
    decltype(&::ma_table_get_range) ma_table_get_range = nullptr;
    decltype(&::ma_table_export_stream) ma_table_export_stream = nullptr;
    decltype(&::ma_table_import_stream) ma_table_import_stream = nullptr;
    decltype(&::ma_table_take) ma_table_take = nullptr;
    decltype(&::ma_table_filter) ma_table_filter = nullptr;
    decltype(&::ma_table_filter_where) ma_table_filter_where = nullptr;
    decltype(&::ma_chunked_count_where) ma_chunked_count_where = nullptr;
    decltype(&::ma_table_combine) ma_table_combine = nullptr;

    decltype(&::ma_writable_buffer_retain) ma_writable_buffer_retain = nullptr;
    decltype(&::ma_writable_buffer_release) ma_writable_buffer_release = nullptr;
    decltype(&::ma_writable_buffer_data) ma_writable_buffer_data = nullptr;

    decltype(&::ma_column_sort_indices) ma_column_sort_indices = nullptr;
    decltype(&::ma_chunked_sort_indices) ma_chunked_sort_indices = nullptr;
    decltype(&::ma_table_sort_indices) ma_table_sort_indices = nullptr;
    decltype(&::ma_column_invert_permutation) ma_column_invert_permutation = nullptr;
    decltype(&::ma_chunked_invert_permutation) ma_chunked_invert_permutation = nullptr;

    decltype(&::ma_column_factorize) ma_column_factorize = nullptr;
    decltype(&::ma_chunked_factorize) ma_chunked_factorize = nullptr;
    decltype(&::ma_table_factorize) ma_table_factorize = nullptr;
    decltype(&::ma_column_dictionary_encode) ma_column_dictionary_encode = nullptr;
    decltype(&::ma_chunked_dictionary_encode) ma_chunked_dictionary_encode = nullptr;
    decltype(&::ma_table_dictionary_encode) ma_table_dictionary_encode = nullptr;
    decltype(&::ma_column_dictionary_decode) ma_column_dictionary_decode = nullptr;
    decltype(&::ma_chunked_dictionary_decode) ma_chunked_dictionary_decode = nullptr;
    decltype(&::ma_table_dictionary_decode) ma_table_dictionary_decode = nullptr;

    decltype(&::ma_table_project) ma_table_project = nullptr;
    decltype(&::ma_table_filter_expr) ma_table_filter_expr = nullptr;
    decltype(&::ma_table_count_expr) ma_table_count_expr = nullptr;
    decltype(&::ma_table_top_k) ma_table_top_k = nullptr;
    decltype(&::ma_table_group_aggregate) ma_table_group_aggregate = nullptr;
    decltype(&::ma_table_join_indexers) ma_table_join_indexers = nullptr;
    decltype(&::ma_table_join) ma_table_join = nullptr;
    decltype(&::ma_table_join_writable) ma_table_join_writable = nullptr;

    bool resolve_all() noexcept {
#define MA_LOAD_SYM(fn) load_symbol(dl_handle, #fn, fn)
        MA_LOAD_SYM(ma_buffer_validate);
        MA_LOAD_SYM(ma_checked_add);
        MA_LOAD_SYM(ma_checked_mul);

        MA_LOAD_SYM(ma_context_create);
        MA_LOAD_SYM(ma_context_retain);
        MA_LOAD_SYM(ma_context_release);
        MA_LOAD_SYM(ma_context_memory_info);
        MA_LOAD_SYM(ma_context_error_copy);
        MA_LOAD_SYM(ma_context_execution_info);
        MA_LOAD_SYM(ma_context_cache_limit);
        MA_LOAD_SYM(ma_context_set_cache_limit);
        MA_LOAD_SYM(ma_context_trim);
        MA_LOAD_SYM(ma_status_message);

        MA_LOAD_SYM(ma_buffer_zeros);
        MA_LOAD_SYM(ma_buffer_copy_from_host);
        MA_LOAD_SYM(ma_buffer_retain);
        MA_LOAD_SYM(ma_buffer_release);
        MA_LOAD_SYM(ma_buffer_data);
        MA_LOAD_SYM(ma_buffer_slice);
        MA_LOAD_SYM(ma_buffer_import);
        MA_LOAD_SYM(ma_buffer_export);

        MA_LOAD_SYM(ma_cpu_take);
        MA_LOAD_SYM(ma_cpu_exclusive_scan_u64);
        MA_LOAD_SYM(ma_cpu_sort_pairs);
        MA_LOAD_SYM(ma_cpu_invert_permutation);
        MA_LOAD_SYM(ma_cpu_histogram);
        MA_LOAD_SYM(ma_cpu_sort_positions);
        MA_LOAD_SYM(ma_cpu_gather);
        MA_LOAD_SYM(ma_cpu_symmetrize_coo);
        MA_LOAD_SYM(ma_cpu_coo_to_csr);
        MA_LOAD_SYM(ma_cpu_segment_boundaries);
        MA_LOAD_SYM(ma_cpu_segment_reduce);

        MA_LOAD_SYM(ma_column_import);
        MA_LOAD_SYM(ma_column_import_for_execution);
        MA_LOAD_SYM(ma_column_import_integer_nocopy);
        MA_LOAD_SYM(ma_column_retain);
        MA_LOAD_SYM(ma_column_release);
        MA_LOAD_SYM(ma_column_get_info);
        MA_LOAD_SYM(ma_column_get_values_buffer);
        MA_LOAD_SYM(ma_column_export);
        MA_LOAD_SYM(ma_column_export_schema);

        MA_LOAD_SYM(ma_chunked_create);
        MA_LOAD_SYM(ma_chunked_retain);
        MA_LOAD_SYM(ma_chunked_release);
        MA_LOAD_SYM(ma_chunked_get_info);
        MA_LOAD_SYM(ma_chunked_get_chunk);
        MA_LOAD_SYM(ma_chunked_chunk_offset);
        MA_LOAD_SYM(ma_chunked_export_schema);
        MA_LOAD_SYM(ma_chunked_export_stream);
        MA_LOAD_SYM(ma_chunked_import_stream);

        MA_LOAD_SYM(ma_column_take);
        MA_LOAD_SYM(ma_column_filter);
        MA_LOAD_SYM(ma_chunked_take);
        MA_LOAD_SYM(ma_chunked_filter);
        MA_LOAD_SYM(ma_chunked_filter_count);
        MA_LOAD_SYM(ma_chunked_combine);

        MA_LOAD_SYM(ma_table_create);
        MA_LOAD_SYM(ma_table_retain);
        MA_LOAD_SYM(ma_table_release);
        MA_LOAD_SYM(ma_table_get_info);
        MA_LOAD_SYM(ma_table_get_column);
        MA_LOAD_SYM(ma_table_export_schema);
        MA_LOAD_SYM(ma_table_get_range);
        MA_LOAD_SYM(ma_table_export_stream);
        MA_LOAD_SYM(ma_table_import_stream);
        MA_LOAD_SYM(ma_table_take);
        MA_LOAD_SYM(ma_table_filter);
        MA_LOAD_SYM(ma_table_filter_where);
        MA_LOAD_SYM(ma_chunked_count_where);
        MA_LOAD_SYM(ma_table_combine);

        MA_LOAD_SYM(ma_writable_buffer_retain);
        MA_LOAD_SYM(ma_writable_buffer_release);
        MA_LOAD_SYM(ma_writable_buffer_data);

        MA_LOAD_SYM(ma_column_sort_indices);
        MA_LOAD_SYM(ma_chunked_sort_indices);
        MA_LOAD_SYM(ma_table_sort_indices);
        MA_LOAD_SYM(ma_column_invert_permutation);
        MA_LOAD_SYM(ma_chunked_invert_permutation);

        MA_LOAD_SYM(ma_column_factorize);
        MA_LOAD_SYM(ma_chunked_factorize);
        MA_LOAD_SYM(ma_table_factorize);
        MA_LOAD_SYM(ma_column_dictionary_encode);
        MA_LOAD_SYM(ma_chunked_dictionary_encode);
        MA_LOAD_SYM(ma_table_dictionary_encode);
        MA_LOAD_SYM(ma_column_dictionary_decode);
        MA_LOAD_SYM(ma_chunked_dictionary_decode);
        MA_LOAD_SYM(ma_table_dictionary_decode);

        MA_LOAD_SYM(ma_table_project);
        MA_LOAD_SYM(ma_table_filter_expr);
        MA_LOAD_SYM(ma_table_count_expr);
        MA_LOAD_SYM(ma_table_top_k);
        MA_LOAD_SYM(ma_table_group_aggregate);
        MA_LOAD_SYM(ma_table_join_indexers);
        MA_LOAD_SYM(ma_table_join);
        MA_LOAD_SYM(ma_table_join_writable);
#undef MA_LOAD_SYM
        return ma_context_create != nullptr && ma_context_retain != nullptr &&
               ma_context_release != nullptr && ma_context_error_copy != nullptr &&
               ma_status_message != nullptr;
    }
};

std::mutex g_lib_mutex;
std::unordered_map<std::string, std::shared_ptr<BoundLib>> g_libs_by_path;
std::vector<std::shared_ptr<BoundLib>> g_libs_by_id;

std::shared_ptr<BoundLib> lookup_lib(uint64_t lib_id) {
    std::lock_guard<std::mutex> lock(g_lib_mutex);
    if (lib_id == 0 || lib_id > g_libs_by_id.size()) {
        PyErr_Format(PyExc_ValueError, "invalid _ma_native library handle %llu",
                     static_cast<unsigned long long>(lib_id));
        return nullptr;
    }
    return g_libs_by_id[static_cast<size_t>(lib_id - 1)];
}

void destroy_arrow_schema_capsule(PyObject* cap) {
    if (PyCapsule_IsValid(cap, kArrowSchemaCapsuleName)) {
        auto* ptr = static_cast<ArrowSchema*>(PyCapsule_GetPointer(cap, kArrowSchemaCapsuleName));
        if (ptr == nullptr) {
            PyErr_Clear();
            return;
        }
        if (ptr->release != nullptr) {
            try { ptr->release(ptr); } catch (...) {}
        }
        delete ptr;
    }
}

void destroy_arrow_array_capsule(PyObject* cap) {
    if (PyCapsule_IsValid(cap, kArrowArrayCapsuleName)) {
        auto* ptr = static_cast<ArrowArray*>(PyCapsule_GetPointer(cap, kArrowArrayCapsuleName));
        if (ptr == nullptr) {
            PyErr_Clear();
            return;
        }
        if (ptr->release != nullptr) {
            try { ptr->release(ptr); } catch (...) {}
        }
        delete ptr;
    }
}

void destroy_arrow_device_array_capsule(PyObject* cap) {
    if (PyCapsule_IsValid(cap, kArrowDeviceArrayCapsuleName)) {
        auto* ptr = static_cast<ArrowDeviceArray*>(PyCapsule_GetPointer(cap, kArrowDeviceArrayCapsuleName));
        if (ptr == nullptr) {
            PyErr_Clear();
            return;
        }
        if (ptr->array.release != nullptr) {
            try { ptr->array.release(&ptr->array); } catch (...) {}
        }
        delete ptr;
    }
}

void destroy_arrow_stream_capsule(PyObject* cap) {
    if (PyCapsule_IsValid(cap, kArrowStreamCapsuleName)) {
        auto* ptr = static_cast<ArrowArrayStream*>(PyCapsule_GetPointer(cap, kArrowStreamCapsuleName));
        if (ptr == nullptr) {
            PyErr_Clear();
            return;
        }
        if (ptr->release != nullptr) {
            try { ptr->release(ptr); } catch (...) {}
        }
        delete ptr;
    }
}

struct OwnedArrowSchema {
    ArrowSchema* ptr = nullptr;
    OwnedArrowSchema() : ptr(new ArrowSchema{}) {}
    ~OwnedArrowSchema() noexcept {
        if (ptr != nullptr) {
            if (ptr->release != nullptr) {
                try { ptr->release(ptr); } catch (...) {}
            }
            delete ptr;
        }
    }
    ArrowSchema* release() noexcept {
        ArrowSchema* out = ptr;
        ptr = nullptr;
        return out;
    }
};

struct OwnedArrowArray {
    ArrowArray* ptr = nullptr;
    OwnedArrowArray() : ptr(new ArrowArray{}) {}
    ~OwnedArrowArray() noexcept {
        if (ptr != nullptr) {
            if (ptr->release != nullptr) {
                try { ptr->release(ptr); } catch (...) {}
            }
            delete ptr;
        }
    }
    ArrowArray* release() noexcept {
        ArrowArray* out = ptr;
        ptr = nullptr;
        return out;
    }
};

struct OwnedArrowDeviceArray {
    ArrowDeviceArray* ptr = nullptr;
    OwnedArrowDeviceArray() : ptr(new ArrowDeviceArray{}) {}
    ~OwnedArrowDeviceArray() noexcept {
        if (ptr != nullptr) {
            if (ptr->array.release != nullptr) {
                try { ptr->array.release(&ptr->array); } catch (...) {}
            }
            delete ptr;
        }
    }
    ArrowDeviceArray* release() noexcept {
        ArrowDeviceArray* out = ptr;
        ptr = nullptr;
        return out;
    }
};

struct OwnedArrowStream {
    ArrowArrayStream* ptr = nullptr;
    OwnedArrowStream() : ptr(new ArrowArrayStream{}) {}
    ~OwnedArrowStream() noexcept {
        if (ptr != nullptr) {
            if (ptr->release != nullptr) {
                try { ptr->release(ptr); } catch (...) {}
            }
            delete ptr;
        }
    }
    ArrowArrayStream* release() noexcept {
        ArrowArrayStream* out = ptr;
        ptr = nullptr;
        return out;
    }
};

struct DLPackContext {
    std::shared_ptr<BoundLib> lib_keepalive;
    ma_buffer_view view{};
    bool has_view = false;
    void* copied_ptr = nullptr;
    int64_t shape[1]{0};
    int64_t strides[1]{1};
    DLManagedTensor legacy{};
    DLManagedTensorVersioned versioned{};

    ~DLPackContext() noexcept {
        if (has_view && view.release != nullptr) {
            try { view.release(view.owner); } catch (...) {}
            view.release = nullptr;
            has_view = false;
        }
        if (copied_ptr != nullptr) {
            std::free(copied_ptr);
            copied_ptr = nullptr;
        }
    }
};

void dlpack_legacy_deleter(DLManagedTensor* self) noexcept {
    if (self != nullptr) {
        auto* ctx = static_cast<DLPackContext*>(self->manager_ctx);
        delete ctx;
    }
}

void dlpack_versioned_deleter(DLManagedTensorVersioned* self) noexcept {
    if (self != nullptr) {
        auto* ctx = static_cast<DLPackContext*>(self->manager_ctx);
        delete ctx;
    }
}

void destroy_dlpack_legacy_capsule(PyObject* cap) {
    if (PyCapsule_IsValid(cap, kDLPackLegacyCapsuleName)) {
        release_dlpack_tensor<DLManagedTensor>(PyCapsule_GetPointer(cap, kDLPackLegacyCapsuleName));
    }
}

void destroy_dlpack_versioned_capsule(PyObject* cap) {
    if (PyCapsule_IsValid(cap, kDLPackVersionedCapsuleName)) {
        release_dlpack_tensor<DLManagedTensorVersioned>(PyCapsule_GetPointer(cap, kDLPackVersionedCapsuleName));
    }
}

PyObject* make_result(ma_status st, const char* err_str, PyObject* payload) {
    if (st != MA_OK) {
        Py_XDECREF(payload);
        PyObject* tup = PyTuple_New(3);
        if (tup == nullptr) return nullptr;
        PyObject* py_st = PyLong_FromLong(static_cast<long>(st));
        PyObject* py_err = PyUnicode_FromString(err_str != nullptr ? err_str : "");
        if (py_st == nullptr || py_err == nullptr) {
            Py_XDECREF(py_st);
            Py_XDECREF(py_err);
            Py_DECREF(tup);
            return nullptr;
        }
        PyTuple_SetItem(tup, 0, py_st);
        PyTuple_SetItem(tup, 1, py_err);
        PyTuple_SetItem(tup, 2, Py_NewRef(Py_None));
        return tup;
    }
    if (payload == nullptr) {
        return nullptr;
    }
    PyObject* tup = PyTuple_New(3);
    if (tup == nullptr) {
        Py_DECREF(payload);
        return nullptr;
    }
    PyObject* py_st = PyLong_FromLong(0);
    PyObject* py_err = PyUnicode_FromString("");
    if (py_st == nullptr || py_err == nullptr) {
        Py_XDECREF(py_st);
        Py_XDECREF(py_err);
        Py_DECREF(payload);
        Py_DECREF(tup);
        return nullptr;
    }
    PyTuple_SetItem(tup, 0, py_st);
    PyTuple_SetItem(tup, 1, py_err);
    PyTuple_SetItem(tup, 2, payload);
    return tup;
}

PyObject* make_handle_result(ma_status st, const char* err_str, const void* handle) {
    if (st != MA_OK) {
        return make_result(st, err_str, nullptr);
    }
    return make_result(MA_OK, "", PyLong_FromUnsignedLongLong(reinterpret_cast<uintptr_t>(handle)));
}

template <typename Fn>
ma_status run_with_ctx(const BoundLib& lib, ma_context* ctx, char (&err_buf)[1024], Fn&& fn) noexcept {
    err_buf[0] = '\0';
    if (ctx != nullptr && lib.ma_context_retain != nullptr) {
        lib.ma_context_retain(ctx);
    }
    ma_status st = MA_OK;
    Py_BEGIN_ALLOW_THREADS
    st = fn();
    if (st != MA_OK) {
        if (ctx != nullptr && lib.ma_context_error_copy != nullptr) {
            lib.ma_context_error_copy(ctx, err_buf, sizeof(err_buf));
        }
        if (err_buf[0] == '\0' && lib.ma_status_message != nullptr) {
            const char* msg = lib.ma_status_message(st);
            if (msg != nullptr) {
                std::strncpy(err_buf, msg, sizeof(err_buf) - 1);
                err_buf[sizeof(err_buf) - 1] = '\0';
            }
        }
    }
    if (ctx != nullptr && lib.ma_context_release != nullptr) {
        lib.ma_context_release(ctx);
    }
    Py_END_ALLOW_THREADS
    return st;
}

template <typename Fn>
ma_status run_no_ctx(const BoundLib& lib, char (&err_buf)[1024], Fn&& fn) noexcept {
    (void)lib;
    err_buf[0] = '\0';
    ma_status st = MA_OK;
    Py_BEGIN_ALLOW_THREADS
    st = fn();
    Py_END_ALLOW_THREADS
    return st;
}

bool parse_u64_or_zero(PyObject* obj, uint64_t* out) {
    if (obj == Py_None) {
        *out = 0;
        return true;
    }
    unsigned long long val = PyLong_AsUnsignedLongLong(obj);
    if (val == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
        return false;
    }
    *out = static_cast<uint64_t>(val);
    return true;
}

bool extract_raw_bytes(PyObject* obj, std::vector<uint8_t>& out) {
    if (PyBytes_Check(obj)) {
        char* ptr = nullptr;
        Py_ssize_t len = 0;
        if (PyBytes_AsStringAndSize(obj, &ptr, &len) < 0) {
            return false;
        }
        out.assign(reinterpret_cast<const uint8_t*>(ptr),
                   reinterpret_cast<const uint8_t*>(ptr) + len);
        return true;
    }
    if (PyObject_CheckBuffer(obj)) {
        Py_buffer view{};
        if (PyObject_GetBuffer(obj, &view, PyBUF_SIMPLE) < 0) {
            return false;
        }
        const auto* src = static_cast<const uint8_t*>(view.buf);
        out.assign(src, src + view.len);
        PyBuffer_Release(&view);
        return true;
    }
    PyErr_SetString(PyExc_TypeError, "expected bytes or buffer-compatible struct");
    return false;
}

template <typename T>
bool copy_struct_arg(PyObject* obj, T& out, const char* name) {
    std::vector<uint8_t> raw;
    if (!extract_raw_bytes(obj, raw)) {
        return false;
    }
    if (raw.size() != sizeof(T)) {
        PyErr_Format(PyExc_ValueError, "%s buffer size %zu does not match sizeof struct %zu",
                     name, raw.size(), sizeof(T));
        return false;
    }
    std::memcpy(&out, raw.data(), sizeof(T));
    return true;
}

template <typename T>
bool copy_optional_struct_arg(PyObject* obj, T& storage, const T*& out_ptr, const char* name) {
    if (obj == Py_None) {
        out_ptr = nullptr;
        return true;
    }
    if (!copy_struct_arg(obj, storage, name)) {
        return false;
    }
    out_ptr = &storage;
    return true;
}

template <typename T>
bool copy_struct_array_arg(PyObject* obj, std::vector<T>& out, const char* name) {
    if (obj == Py_None) {
        out.clear();
        return true;
    }
    std::vector<uint8_t> raw;
    if (!extract_raw_bytes(obj, raw)) {
        return false;
    }
    if (raw.size() % sizeof(T) != 0) {
        PyErr_Format(PyExc_ValueError, "%s buffer size %zu is not a multiple of element size %zu",
                     name, raw.size(), sizeof(T));
        return false;
    }
    const size_t count = raw.size() / sizeof(T);
    out.resize(count);
    if (count > 0) {
        std::memcpy(out.data(), raw.data(), raw.size());
    }
    return true;
}

bool parse_i64_array_arg(PyObject* obj, std::vector<int64_t>& out, const char* name) {
    if (obj == Py_None) {
        out.clear();
        return true;
    }
    if (PyBytes_Check(obj)) {
        return copy_struct_array_arg<int64_t>(obj, out, name);
    }
    if (PySequence_Check(obj)) {
        const Py_ssize_t n = PySequence_Size(obj);
        if (n < 0) return false;
        out.resize(static_cast<size_t>(n));
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* item = PySequence_GetItem(obj, i);
            if (item == nullptr) return false;
            long long v = PyLong_AsLongLong(item);
            Py_DECREF(item);
            if (v == -1 && PyErr_Occurred()) return false;
            out[static_cast<size_t>(i)] = static_cast<int64_t>(v);
        }
        return true;
    }
    if (PyObject_CheckBuffer(obj)) {
        return copy_struct_array_arg<int64_t>(obj, out, name);
    }
    PyErr_Format(PyExc_TypeError, "%s must be a sequence of integers or packed int64 bytes", name);
    return false;
}

bool parse_u64_handles_arg(PyObject* obj, std::vector<uintptr_t>& out, const char* name) {
    if (obj == Py_None) {
        out.clear();
        return true;
    }
    if (!PySequence_Check(obj)) {
        PyErr_Format(PyExc_TypeError, "%s must be a sequence of integer handles", name);
        return false;
    }
    const Py_ssize_t n = PySequence_Size(obj);
    if (n < 0) return false;
    out.resize(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PySequence_GetItem(obj, i);
        if (item == nullptr) return false;
        uint64_t h = 0;
        const bool ok = parse_u64_or_zero(item, &h);
        Py_DECREF(item);
        if (!ok) return false;
        out[static_cast<size_t>(i)] = static_cast<uintptr_t>(h);
    }
    return true;
}

bool parse_sort_keys_arg(PyObject* obj, std::vector<ma_sort_key>& out, const char* name) {
    if (obj == Py_None) {
        out.clear();
        return true;
    }
    if (PyBytes_Check(obj)) {
        return copy_struct_array_arg<ma_sort_key>(obj, out, name);
    }
    if (PyList_Check(obj) || PyTuple_Check(obj)) {
        const Py_ssize_t n = PySequence_Size(obj);
        if (n < 0) return false;
        out.resize(static_cast<size_t>(n));
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* item = PySequence_GetItem(obj, i);
            if (item == nullptr) return false;
            if (PyTuple_Check(item) || PyList_Check(item)) {
                const Py_ssize_t m = PySequence_Size(item);
                if (m < 2) {
                    Py_DECREF(item);
                    PyErr_Format(PyExc_ValueError, "%s[%zd] must be (column, order)", name, i);
                    return false;
                }
                PyObject* c_obj = PySequence_GetItem(item, 0);
                PyObject* o_obj = PySequence_GetItem(item, 1);
                Py_DECREF(item);
                if (c_obj == nullptr || o_obj == nullptr) {
                    Py_XDECREF(c_obj);
                    Py_XDECREF(o_obj);
                    return false;
                }
                long long col = PyLong_AsLongLong(c_obj);
                long ord = PyLong_AsLong(o_obj);
                Py_DECREF(c_obj);
                Py_DECREF(o_obj);
                if ((col == -1 || ord == -1) && PyErr_Occurred()) return false;
                out[static_cast<size_t>(i)] = ma_sort_key{
                    static_cast<int64_t>(col), static_cast<uint32_t>(ord), 0u};
            } else {
                ma_sort_key key{};
                const bool ok = copy_struct_arg(item, key, name);
                Py_DECREF(item);
                if (!ok) return false;
                out[static_cast<size_t>(i)] = key;
            }
        }
        return true;
    }
    if (PyObject_CheckBuffer(obj)) {
        return copy_struct_array_arg<ma_sort_key>(obj, out, name);
    }
    PyErr_Format(PyExc_TypeError, "%s must be packed ma_sort_key bytes or a sequence", name);
    return false;
}

bool parse_c_string_arg(PyObject* obj, std::string& out, const char* name) {
    if (PyUnicode_Check(obj)) {
        Py_ssize_t len = 0;
        const char* s = PyUnicode_AsUTF8AndSize(obj, &len);
        if (s == nullptr) return false;
        out.assign(s, static_cast<size_t>(len));
        return true;
    }
    if (PyBytes_Check(obj)) {
        char* s = nullptr;
        Py_ssize_t len = 0;
        if (PyBytes_AsStringAndSize(obj, &s, &len) < 0) return false;
        out.assign(s, static_cast<size_t>(len));
        return true;
    }
    PyErr_Format(PyExc_TypeError, "%s must be str or bytes", name);
    return false;
}

bool parse_string_list_arg(PyObject* obj, std::vector<std::string>& storage,
                           std::vector<const char*>& ptrs, const char* name) {
    if (obj == Py_None) {
        storage.clear();
        ptrs.clear();
        return true;
    }
    if (!PySequence_Check(obj) || PyBytes_Check(obj) || PyUnicode_Check(obj)) {
        PyErr_Format(PyExc_TypeError, "%s must be a sequence of str or bytes", name);
        return false;
    }
    const Py_ssize_t n = PySequence_Size(obj);
    if (n < 0) return false;
    storage.resize(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PySequence_GetItem(obj, i);
        if (item == nullptr) return false;
        const bool ok = parse_c_string_arg(item, storage[static_cast<size_t>(i)], name);
        Py_DECREF(item);
        if (!ok) return false;
    }
    ptrs.resize(storage.size());
    for (size_t i = 0; i < storage.size(); ++i) {
        ptrs[i] = storage[i].c_str();
    }
    return true;
}

bool parse_project_options_arg(PyObject* obj, ma_project_options& storage,
                               const ma_project_options*& out_ptr) {
    if (obj == Py_None) {
        storage = ma_project_options{sizeof(ma_project_options), MA_ARROW_ABI_VERSION, 0u, 0u, {0, 0}};
        out_ptr = &storage;
        return true;
    }
    if (PyLong_Check(obj)) {
        long mode = PyLong_AsLong(obj);
        if (mode == -1 && PyErr_Occurred()) return false;
        storage = ma_project_options{
            sizeof(ma_project_options), MA_ARROW_ABI_VERSION, static_cast<uint32_t>(mode), 0u, {0, 0}};
        out_ptr = &storage;
        return true;
    }
    if (!copy_struct_arg(obj, storage, "ma_project_options")) {
        return false;
    }
    out_ptr = &storage;
    return true;
}

bool parse_schema_ptr_arg(PyObject* obj, const ArrowSchema*& out_schema) {
    if (obj == Py_None) {
        out_schema = nullptr;
        return true;
    }
    if (PyCapsule_IsValid(obj, kArrowSchemaCapsuleName)) {
        out_schema = static_cast<const ArrowSchema*>(PyCapsule_GetPointer(obj, kArrowSchemaCapsuleName));
        return out_schema != nullptr;
    }
    if (PyLong_Check(obj)) {
        unsigned long long addr = PyLong_AsUnsignedLongLong(obj);
        if (addr == static_cast<unsigned long long>(-1) && PyErr_Occurred()) return false;
        out_schema = reinterpret_cast<const ArrowSchema*>(static_cast<uintptr_t>(addr));
        return true;
    }
    PyErr_SetString(PyExc_TypeError, "schema must be an 'arrow_schema' PyCapsule, integer address, or None");
    return false;
}

void noop_schema_release(ArrowSchema* s) noexcept {
    if (s != nullptr) {
        s->release = nullptr;
    }
}

PyObject* py_bind_library(PyObject*, PyObject* args) {
    PyObject* path_obj = nullptr;
    std::string path;
    if (!PyArg_ParseTuple(args, "O:bind_library", &path_obj) ||
        !parse_c_string_arg(path_obj, path, "library path")) return nullptr;
    if (path.find('\0') != std::string::npos) {
        PyErr_SetString(PyExc_ValueError, "library path contains an embedded NUL");
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_lib_mutex);
    auto it = g_libs_by_path.find(path);
    if (it != g_libs_by_path.end()) {
        return PyLong_FromUnsignedLongLong(it->second->id);
    }

    void* dl = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (dl == nullptr) {
        const char* err = dlerror();
        PyErr_Format(PyExc_OSError, "dlopen(%s) failed: %s", path.c_str(), err ? err : "unknown error");
        return nullptr;
    }

    auto bound = std::make_shared<BoundLib>();
    bound->path = path;
    bound->dl_handle = dl;
    if (!bound->resolve_all()) {
        PyErr_Format(PyExc_OSError, "libmetalarrow at %s is missing core runtime symbols", path.c_str());
        return nullptr;
    }

    bound->id = static_cast<uint64_t>(g_libs_by_id.size() + 1);
    g_libs_by_id.push_back(bound);
    g_libs_by_path.emplace(path, bound);
    return PyLong_FromUnsignedLongLong(bound->id);
}

PyObject* py_cpu_brand_string(PyObject*, PyObject*) {
#ifdef __APPLE__
    char buf[256]{};
    size_t len = sizeof(buf) - 1;
    if (sysctlbyname("machdep.cpu.brand_string", buf, &len, nullptr, 0) == 0 && len > 0) {
        buf[sizeof(buf) - 1] = '\0';
        size_t end = std::strlen(buf);
        while (end > 0 && (buf[end - 1] == '\0' || buf[end - 1] == ' ' ||
                           buf[end - 1] == '\t' || buf[end - 1] == '\r' || buf[end - 1] == '\n')) {
            --end;
        }
        return PyUnicode_FromStringAndSize(buf, static_cast<Py_ssize_t>(end));
    }
#endif
    return PyUnicode_FromString("");
}

PyObject* py_retain_handle(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    int kind = 0;
    PyObject* h_obj = nullptr;
    if (!PyArg_ParseTuple(args, "KiO", &lib_id, &kind, &h_obj)) {
        return nullptr;
    }
    uint64_t h = 0;
    if (!parse_u64_or_zero(h_obj, &h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (h == 0) {
        return Py_NewRef(Py_None);
    }
    const uintptr_t addr = static_cast<uintptr_t>(h);
    switch (kind) {
        case kHandleContext:
            if (lib->ma_context_retain) lib->ma_context_retain(reinterpret_cast<ma_context*>(addr));
            break;
        case kHandleBuffer:
            if (lib->ma_buffer_retain) lib->ma_buffer_retain(reinterpret_cast<ma_buffer*>(addr));
            break;
        case kHandleColumn:
            if (lib->ma_column_retain) lib->ma_column_retain(reinterpret_cast<ma_column*>(addr));
            break;
        case kHandleChunked:
            if (lib->ma_chunked_retain) lib->ma_chunked_retain(reinterpret_cast<ma_chunked_column*>(addr));
            break;
        case kHandleTable:
            if (lib->ma_table_retain) lib->ma_table_retain(reinterpret_cast<ma_table*>(addr));
            break;
        case kHandleWritableBuffer:
            if (lib->ma_writable_buffer_retain) {
                lib->ma_writable_buffer_retain(reinterpret_cast<ma_writable_buffer*>(addr));
            }
            break;
        default:
            PyErr_Format(PyExc_ValueError, "unknown handle kind %d", kind);
            return nullptr;
    }
    return Py_NewRef(Py_None);
}

PyObject* py_release_handle(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    int kind = 0;
    PyObject* h_obj = nullptr;
    if (!PyArg_ParseTuple(args, "KiO", &lib_id, &kind, &h_obj)) {
        return nullptr;
    }
    uint64_t h = 0;
    if (!parse_u64_or_zero(h_obj, &h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (h == 0) {
        return Py_NewRef(Py_None);
    }
    if (kind < kHandleContext || kind > kHandleWritableBuffer) {
        PyErr_Format(PyExc_ValueError, "unknown handle kind %d", kind);
        return nullptr;
    }
    const uintptr_t addr = static_cast<uintptr_t>(h);
    Py_BEGIN_ALLOW_THREADS
    switch (kind) {
        case kHandleContext:
            if (lib->ma_context_release) lib->ma_context_release(reinterpret_cast<ma_context*>(addr));
            break;
        case kHandleBuffer:
            if (lib->ma_buffer_release) lib->ma_buffer_release(reinterpret_cast<ma_buffer*>(addr));
            break;
        case kHandleColumn:
            if (lib->ma_column_release) lib->ma_column_release(reinterpret_cast<ma_column*>(addr));
            break;
        case kHandleChunked:
            if (lib->ma_chunked_release) lib->ma_chunked_release(reinterpret_cast<ma_chunked_column*>(addr));
            break;
        case kHandleTable:
            if (lib->ma_table_release) lib->ma_table_release(reinterpret_cast<ma_table*>(addr));
            break;
        case kHandleWritableBuffer:
            if (lib->ma_writable_buffer_release) {
                lib->ma_writable_buffer_release(reinterpret_cast<ma_writable_buffer*>(addr));
            }
            break;
    }
    Py_END_ALLOW_THREADS
    return Py_NewRef(Py_None);
}

bool dict_set_u64(PyObject* d, const char* key, uint64_t val) {
    PyObject* v = PyLong_FromUnsignedLongLong(val);
    if (v == nullptr) return false;
    const int rc = PyDict_SetItemString(d, key, v);
    Py_DECREF(v);
    return rc == 0;
}

PyObject* py_context_memory_info(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    if (!PyArg_ParseTuple(args, "KO", &lib_id, &ctx_obj)) return nullptr;
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_context_memory_info) return make_result(MA_ENOTSUP, "ma_context_memory_info unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    ma_memory_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_context_memory_info(ctx, &info);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);

    PyObject* d = PyDict_New();
    if (d == nullptr) return nullptr;
    if (!dict_set_u64(d, "limit_bytes", info.limit_bytes) ||
        !dict_set_u64(d, "owned_bytes", info.owned_bytes) ||
        !dict_set_u64(d, "borrowed_bytes", info.borrowed_bytes) ||
        !dict_set_u64(d, "reserved_bytes", info.reserved_bytes) ||
        !dict_set_u64(d, "cached_bytes", info.cached_bytes) ||
        !dict_set_u64(d, "scratch_bytes", info.scratch_bytes) ||
        !dict_set_u64(d, "external_bytes", info.external_bytes) ||
        !dict_set_u64(d, "total_bytes", info.total_bytes) ||
        !dict_set_u64(d, "peak_bytes", info.peak_bytes) ||
        !dict_set_u64(d, "allocation_count", info.allocation_count) ||
        !dict_set_u64(d, "external_accounting_complete", info.external_accounting_complete)) {
        Py_DECREF(d);
        return nullptr;
    }
    return make_result(MA_OK, "", d);
}

PyObject* py_context_execution_info(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    if (!PyArg_ParseTuple(args, "KO", &lib_id, &ctx_obj)) return nullptr;
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_context_execution_info) return make_result(MA_ENOTSUP, "ma_context_execution_info unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    ma_execution_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_context_execution_info(ctx, &info);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);

    PyObject* d = PyDict_New();
    if (d == nullptr) return nullptr;
    if (!dict_set_u64(d, "gpu_operations", info.gpu_operations) ||
        !dict_set_u64(d, "gpu_command_buffers", info.gpu_command_buffers) ||
        !dict_set_u64(d, "gpu_dispatches", info.gpu_dispatches) ||
        !dict_set_u64(d, "gpu_time_ns", info.gpu_time_ns) ||
        !dict_set_u64(d, "native_allocations", info.native_allocations) ||
        !dict_set_u64(d, "cached_reuses", info.cached_reuses) ||
        !dict_set_u64(d, "host_wait_ns", info.host_wait_ns) ||
        !dict_set_u64(d, "host_fill_bytes", info.host_fill_bytes)) {
        Py_DECREF(d);
        return nullptr;
    }
    return make_result(MA_OK, "", d);
}

PyObject* py_context_cache_limit(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    if (!PyArg_ParseTuple(args, "KO", &lib_id, &ctx_obj)) return nullptr;
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_context_cache_limit) return make_result(MA_ENOTSUP, "ma_context_cache_limit unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    uint64_t limit = 0;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_context_cache_limit(ctx, &limit);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    return make_result(MA_OK, "", PyLong_FromUnsignedLongLong(limit));
}

PyObject* py_context_set_cache_limit(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    unsigned long long bytes = 0;
    if (!PyArg_ParseTuple(args, "KOK", &lib_id, &ctx_obj, &bytes)) return nullptr;
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_context_set_cache_limit) {
        return make_result(MA_ENOTSUP, "ma_context_set_cache_limit unavailable", nullptr);
    }

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_context_set_cache_limit(ctx, static_cast<uint64_t>(bytes));
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    return make_result(MA_OK, "", Py_NewRef(Py_None));
}

PyObject* py_context_trim(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    if (!PyArg_ParseTuple(args, "KO", &lib_id, &ctx_obj)) return nullptr;
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_context_trim) return make_result(MA_ENOTSUP, "ma_context_trim unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_context_trim(ctx);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    return make_result(MA_OK, "", Py_NewRef(Py_None));
}

PyObject* py_column_info(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* col_obj = nullptr;
    if (!PyArg_ParseTuple(args, "KO", &lib_id, &col_obj)) return nullptr;
    uint64_t col_h = 0;
    if (!parse_u64_or_zero(col_obj, &col_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_column_get_info) return make_result(MA_ENOTSUP, "ma_column_get_info unavailable", nullptr);

    const auto* col = reinterpret_cast<const ma_column*>(static_cast<uintptr_t>(col_h));
    ma_column_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_ARROW_ABI_VERSION;
    char err_buf[1024];
    const ma_status st = run_no_ctx(*lib, err_buf, [&]() {
        return lib->ma_column_get_info(col, &info);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    PyObject* payload = Py_BuildValue("(LLLKKK)",
                                      static_cast<long long>(info.length),
                                      static_cast<long long>(info.null_count),
                                      static_cast<long long>(info.offset),
                                      static_cast<unsigned long long>(info.copied_bytes),
                                      static_cast<unsigned long long>(info.owned_capacity_bytes),
                                      static_cast<unsigned long long>(info.normalized_empty_arrays));
    return make_result(MA_OK, "", payload);
}

PyObject* py_chunked_info(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ch_obj = nullptr;
    if (!PyArg_ParseTuple(args, "KO", &lib_id, &ch_obj)) return nullptr;
    uint64_t ch_h = 0;
    if (!parse_u64_or_zero(ch_obj, &ch_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_chunked_get_info) return make_result(MA_ENOTSUP, "ma_chunked_get_info unavailable", nullptr);

    const auto* ch = reinterpret_cast<const ma_chunked_column*>(static_cast<uintptr_t>(ch_h));
    ma_chunked_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_ARROW_ABI_VERSION;
    char err_buf[1024];
    const ma_status st = run_no_ctx(*lib, err_buf, [&]() {
        return lib->ma_chunked_get_info(ch, &info);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    PyObject* payload = Py_BuildValue("(LL)",
                                      static_cast<long long>(info.length),
                                      static_cast<long long>(info.num_chunks));
    return make_result(MA_OK, "", payload);
}

PyObject* py_table_info(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* tbl_obj = nullptr;
    if (!PyArg_ParseTuple(args, "KO", &lib_id, &tbl_obj)) return nullptr;
    uint64_t tbl_h = 0;
    if (!parse_u64_or_zero(tbl_obj, &tbl_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_get_info) return make_result(MA_ENOTSUP, "ma_table_get_info unavailable", nullptr);

    const auto* tbl = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(tbl_h));
    ma_table_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_ARROW_ABI_VERSION;
    char err_buf[1024];
    const ma_status st = run_no_ctx(*lib, err_buf, [&]() {
        return lib->ma_table_get_info(tbl, &info);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    PyObject* payload = Py_BuildValue("(LLL)",
                                      static_cast<long long>(info.num_rows),
                                      static_cast<long long>(info.num_columns),
                                      static_cast<long long>(info.num_ranges));
    return make_result(MA_OK, "", payload);
}

PyObject* py_table_get_column(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* tbl_obj = nullptr;
    long long idx = 0;
    if (!PyArg_ParseTuple(args, "KOL", &lib_id, &tbl_obj, &idx)) return nullptr;
    uint64_t tbl_h = 0;
    if (!parse_u64_or_zero(tbl_obj, &tbl_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_get_column) return make_result(MA_ENOTSUP, "ma_table_get_column unavailable", nullptr);

    const auto* tbl = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(tbl_h));
    ma_chunked_column* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_no_ctx(*lib, err_buf, [&]() {
        return lib->ma_table_get_column(tbl, static_cast<int64_t>(idx), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_chunked_get_chunk(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ch_obj = nullptr;
    long long idx = 0;
    if (!PyArg_ParseTuple(args, "KOL", &lib_id, &ch_obj, &idx)) return nullptr;
    uint64_t ch_h = 0;
    if (!parse_u64_or_zero(ch_obj, &ch_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_chunked_get_chunk) return make_result(MA_ENOTSUP, "ma_chunked_get_chunk unavailable", nullptr);

    const auto* ch = reinterpret_cast<const ma_chunked_column*>(static_cast<uintptr_t>(ch_h));
    ma_column* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_no_ctx(*lib, err_buf, [&]() {
        return lib->ma_chunked_get_chunk(ch, static_cast<int64_t>(idx), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_chunked_chunk_offset(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ch_obj = nullptr;
    long long idx = 0;
    if (!PyArg_ParseTuple(args, "KOL", &lib_id, &ch_obj, &idx)) return nullptr;
    uint64_t ch_h = 0;
    if (!parse_u64_or_zero(ch_obj, &ch_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_chunked_chunk_offset) return make_result(MA_ENOTSUP, "ma_chunked_chunk_offset unavailable", nullptr);

    const auto* ch = reinterpret_cast<const ma_chunked_column*>(static_cast<uintptr_t>(ch_h));
    int64_t offset = 0;
    char err_buf[1024];
    const ma_status st = run_no_ctx(*lib, err_buf, [&]() {
        return lib->ma_chunked_chunk_offset(ch, static_cast<int64_t>(idx), &offset);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    return make_result(MA_OK, "", PyLong_FromLongLong(offset));
}

PyObject* py_table_get_range(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* tbl_obj = nullptr;
    long long idx = 0;
    long long num_cols = -1;
    if (!PyArg_ParseTuple(args, "KOL|L", &lib_id, &tbl_obj, &idx, &num_cols)) return nullptr;
    uint64_t tbl_h = 0;
    if (!parse_u64_or_zero(tbl_obj, &tbl_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_get_range || !lib->ma_table_get_info) {
        return make_result(MA_ENOTSUP, "ma_table_get_range unavailable", nullptr);
    }

    const auto* tbl = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(tbl_h));
    int64_t start = 0;
    int64_t length = 0;
    std::vector<int64_t> chunks;
    std::vector<int64_t> chunk_offsets;
    char err_buf[1024];
    const ma_status st = run_no_ctx(*lib, err_buf, [&]() -> ma_status {
        int64_t ncols = num_cols;
        if (ncols < 0) {
            ma_table_info tinfo{};
            tinfo.struct_size = sizeof(tinfo);
            tinfo.abi_version = MA_ARROW_ABI_VERSION;
            const ma_status info_st = lib->ma_table_get_info(tbl, &tinfo);
            if (info_st != MA_OK) return info_st;
            ncols = tinfo.num_columns;
        }
        chunks.resize(static_cast<size_t>(ncols));
        chunk_offsets.resize(static_cast<size_t>(ncols));
        return lib->ma_table_get_range(tbl, static_cast<int64_t>(idx), &start, &length,
                                       ncols > 0 ? chunks.data() : nullptr,
                                       ncols > 0 ? chunk_offsets.data() : nullptr);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);

    PyObject* ch_tup = PyTuple_New(static_cast<Py_ssize_t>(chunks.size()));
    PyObject* off_tup = PyTuple_New(static_cast<Py_ssize_t>(chunk_offsets.size()));
    if (ch_tup == nullptr || off_tup == nullptr) {
        Py_XDECREF(ch_tup);
        Py_XDECREF(off_tup);
        return nullptr;
    }
    for (size_t i = 0; i < chunks.size(); ++i) {
        PyObject* c_val = PyLong_FromLongLong(chunks[i]);
        PyObject* o_val = PyLong_FromLongLong(chunk_offsets[i]);
        if (c_val == nullptr || o_val == nullptr) {
            Py_XDECREF(c_val);
            Py_XDECREF(o_val);
            Py_DECREF(ch_tup);
            Py_DECREF(off_tup);
            return nullptr;
        }
        PyTuple_SetItem(ch_tup, static_cast<Py_ssize_t>(i), c_val);
        PyTuple_SetItem(off_tup, static_cast<Py_ssize_t>(i), o_val);
    }
    PyObject* payload = Py_BuildValue("(LLNN)",
                                      static_cast<long long>(start),
                                      static_cast<long long>(length),
                                      ch_tup,
                                      off_tup);
    return make_result(MA_OK, "", payload);
}

PyObject* py_chunked_create(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* schema_obj = nullptr;
    PyObject* handles_obj = nullptr;
    if (!PyArg_ParseTuple(args, "KOOO", &lib_id, &ctx_obj, &schema_obj, &handles_obj)) return nullptr;
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    const ArrowSchema* caller_schema = nullptr;
    if (!parse_schema_ptr_arg(schema_obj, caller_schema)) return nullptr;
    std::vector<uintptr_t> raw_handles;
    if (!parse_u64_handles_arg(handles_obj, raw_handles, "chunks")) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_chunked_create) return make_result(MA_ENOTSUP, "ma_chunked_create unavailable", nullptr);

    std::vector<ma_column*> cols(raw_handles.size());
    for (size_t i = 0; i < raw_handles.size(); ++i) {
        cols[i] = reinterpret_cast<ma_column*>(raw_handles[i]);
    }

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    ma_chunked_column* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() -> ma_status {
        ArrowSchema inferred_schema{};
        const ArrowSchema* schema_ptr = caller_schema;
        if (schema_ptr == nullptr) {
            if (cols.empty() || !lib->ma_column_export_schema) {
                return MA_EINVAL;
            }
            const ma_status exp_st = lib->ma_column_export_schema(cols[0], &inferred_schema);
            if (exp_st != MA_OK) return exp_st;
            schema_ptr = &inferred_schema;
        }
        const ma_status create_st = lib->ma_chunked_create(
            ctx, schema_ptr, cols.empty() ? nullptr : cols.data(),
            static_cast<int64_t>(cols.size()), &out);
        if (inferred_schema.release != nullptr) {
            inferred_schema.release(&inferred_schema);
        }
        return create_st;
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_table_create(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* schema_obj = nullptr;
    PyObject* handles_obj = nullptr;
    long long num_rows_arg = -1;
    if (!PyArg_ParseTuple(args, "KOOO|L", &lib_id, &ctx_obj, &schema_obj, &handles_obj, &num_rows_arg)) {
        return nullptr;
    }
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    const ArrowSchema* caller_schema = nullptr;
    if (!parse_schema_ptr_arg(schema_obj, caller_schema)) return nullptr;
    std::vector<uintptr_t> raw_handles;
    if (!parse_u64_handles_arg(handles_obj, raw_handles, "columns")) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_create) return make_result(MA_ENOTSUP, "ma_table_create unavailable", nullptr);

    std::vector<ma_chunked_column*> cols(raw_handles.size());
    for (size_t i = 0; i < raw_handles.size(); ++i) {
        cols[i] = reinterpret_cast<ma_chunked_column*>(raw_handles[i]);
    }

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    ma_table* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() -> ma_status {
        int64_t num_rows = static_cast<int64_t>(num_rows_arg);
        if (num_rows < 0) {
            if (cols.empty()) {
                num_rows = 0;
            } else {
                if (!lib->ma_chunked_get_info) return MA_ENOTSUP;
                ma_chunked_info cinfo{};
                cinfo.struct_size = sizeof(cinfo);
                cinfo.abi_version = MA_ARROW_ABI_VERSION;
                const ma_status info_st = lib->ma_chunked_get_info(cols[0], &cinfo);
                if (info_st != MA_OK) return info_st;
                num_rows = cinfo.length;
            }
        }

        if (caller_schema != nullptr) {
            return lib->ma_table_create(
                ctx, caller_schema, cols.empty() ? nullptr : cols.data(),
                static_cast<int64_t>(cols.size()), num_rows, &out);
        }

        if (!lib->ma_chunked_export_schema) return MA_ENOTSUP;
        std::vector<ArrowSchema> child_schemas(cols.size());
        std::vector<ArrowSchema*> child_ptrs(cols.size());
        auto cleanup_children = [&]() noexcept {
            for (auto& cs : child_schemas) {
                if (cs.release != nullptr) {
                    try { cs.release(&cs); } catch (...) {}
                }
            }
        };
        for (size_t i = 0; i < cols.size(); ++i) {
            const ma_status exp_st = lib->ma_chunked_export_schema(cols[i], &child_schemas[i]);
            if (exp_st != MA_OK) {
                cleanup_children();
                return exp_st;
            }
            child_ptrs[i] = &child_schemas[i];
        }
        ArrowSchema root{};
        root.format = "+s";
        root.name = "";
        root.metadata = nullptr;
        root.flags = 0;
        root.n_children = static_cast<int64_t>(cols.size());
        root.children = cols.empty() ? nullptr : child_ptrs.data();
        root.dictionary = nullptr;
        root.release = noop_schema_release;
        root.private_data = nullptr;

        const ma_status create_st = lib->ma_table_create(
            ctx, &root, cols.empty() ? nullptr : cols.data(),
            static_cast<int64_t>(cols.size()), num_rows, &out);
        cleanup_children();
        return create_st;
    });
    return make_handle_result(st, err_buf, out);
}

// --- Capsule-based Arrow C Data / Stream / Device Import & Export ---

PyObject* import_column_capsules_impl(PyObject* args, bool with_copied) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* schema_cap = nullptr;
    PyObject* array_cap = nullptr;
    int copy_policy = MA_COPY_AUTO;
    int execution = -1;
    if (!PyArg_ParseTuple(args, "KOOO|ii", &lib_id, &ctx_obj, &schema_cap, &array_cap, &copy_policy, &execution)) {
        return nullptr;
    }
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    auto* schema_ptr = static_cast<ArrowSchema*>(PyCapsule_GetPointer(schema_cap, kArrowSchemaCapsuleName));
    if (schema_ptr == nullptr) return nullptr;
    auto* array_ptr = static_cast<ArrowArray*>(PyCapsule_GetPointer(array_cap, kArrowArrayCapsuleName));
    if (array_ptr == nullptr) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_column_import && !lib->ma_column_import_for_execution)
        return make_result(MA_ENOTSUP, "ma_column_import unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    ma_arrow_import_options opts{};
    opts.struct_size = sizeof(opts);
    opts.abi_version = MA_ARROW_ABI_VERSION;
    opts.copy_policy = static_cast<uint32_t>(copy_policy);
    opts.flags = 0;
    opts.max_chunks = MA_ARROW_MAX_CHUNKS;
    opts.max_rows = std::numeric_limits<int64_t>::max();
    const ma_arrow_import_options* opts_ptr = (copy_policy == MA_COPY_AUTO) ? nullptr : &opts;

    ma_column* out = nullptr;
    uint64_t copied_bytes = 0;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() -> ma_status {
        const ma_status imp_st = lib->ma_column_import_for_execution
            ? lib->ma_column_import_for_execution(
                  ctx, array_ptr, schema_ptr, opts_ptr,
                  execution < 0 ? MA_EXECUTION_GPU : static_cast<ma_execution>(execution), &out)
            : lib->ma_column_import(ctx, array_ptr, schema_ptr, opts_ptr, &out);
        if (imp_st != MA_OK) return imp_st;
        if (with_copied && lib->ma_column_get_info) {
            ma_column_info info{};
            info.struct_size = sizeof(info);
            info.abi_version = MA_ARROW_ABI_VERSION;
            if (lib->ma_column_get_info(out, &info) == MA_OK) {
                copied_bytes = info.copied_bytes;
            }
        }
        return MA_OK;
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    if (with_copied) {
        PyObject* payload = Py_BuildValue("(KK)",
                                          static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(out)),
                                          static_cast<unsigned long long>(copied_bytes));
        return make_result(MA_OK, "", payload);
    }
    return make_handle_result(MA_OK, "", out);
}

PyObject* py_import_column_capsules(PyObject*, PyObject* args) {
    return import_column_capsules_impl(args, false);
}

PyObject* py_import_column_capsules_with_copied(PyObject*, PyObject* args) {
    return import_column_capsules_impl(args, true);
}

PyObject* import_chunked_stream_impl(PyObject* args, bool with_copied) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* stream_cap = nullptr;
    int copy_policy = MA_COPY_AUTO;
    if (!PyArg_ParseTuple(args, "KOO|i", &lib_id, &ctx_obj, &stream_cap, &copy_policy)) {
        return nullptr;
    }
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    auto* stream_ptr = static_cast<ArrowArrayStream*>(PyCapsule_GetPointer(stream_cap, kArrowStreamCapsuleName));
    if (stream_ptr == nullptr) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_chunked_import_stream) {
        return make_result(MA_ENOTSUP, "ma_chunked_import_stream unavailable", nullptr);
    }

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    ma_arrow_import_options opts{};
    opts.struct_size = sizeof(opts);
    opts.abi_version = MA_ARROW_ABI_VERSION;
    opts.copy_policy = static_cast<uint32_t>(copy_policy);
    opts.flags = 0;
    opts.max_chunks = MA_ARROW_MAX_CHUNKS;
    opts.max_rows = std::numeric_limits<int64_t>::max();
    const ma_arrow_import_options* opts_ptr = (copy_policy == MA_COPY_AUTO) ? nullptr : &opts;

    ma_chunked_column* out = nullptr;
    uint64_t copied_bytes = 0;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() -> ma_status {
        const ma_status imp_st = lib->ma_chunked_import_stream(ctx, stream_ptr, opts_ptr, &out);
        if (imp_st != MA_OK) return imp_st;
        if (with_copied && lib->ma_chunked_get_info && lib->ma_chunked_get_chunk &&
            lib->ma_column_get_info && lib->ma_column_release) {
            ma_chunked_info cinfo{};
            cinfo.struct_size = sizeof(cinfo);
            cinfo.abi_version = MA_ARROW_ABI_VERSION;
            if (lib->ma_chunked_get_info(out, &cinfo) == MA_OK) {
                for (int64_t i = 0; i < cinfo.num_chunks; ++i) {
                    ma_column* chunk = nullptr;
                    if (lib->ma_chunked_get_chunk(out, i, &chunk) == MA_OK && chunk != nullptr) {
                        ma_column_info info{};
                        info.struct_size = sizeof(info);
                        info.abi_version = MA_ARROW_ABI_VERSION;
                        if (lib->ma_column_get_info(chunk, &info) == MA_OK) {
                            copied_bytes += info.copied_bytes;
                        }
                        lib->ma_column_release(chunk);
                    }
                }
            }
        }
        return MA_OK;
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    if (with_copied) {
        PyObject* payload = Py_BuildValue("(KK)",
                                          static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(out)),
                                          static_cast<unsigned long long>(copied_bytes));
        return make_result(MA_OK, "", payload);
    }
    return make_handle_result(MA_OK, "", out);
}

PyObject* py_import_chunked_stream_capsule(PyObject*, PyObject* args) {
    return import_chunked_stream_impl(args, false);
}

PyObject* py_import_chunked_stream_with_copied(PyObject*, PyObject* args) {
    return import_chunked_stream_impl(args, true);
}

PyObject* py_import_table_stream_capsule(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* stream_cap = nullptr;
    int copy_policy = MA_COPY_AUTO;
    if (!PyArg_ParseTuple(args, "KOO|i", &lib_id, &ctx_obj, &stream_cap, &copy_policy)) {
        return nullptr;
    }
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    auto* stream_ptr = static_cast<ArrowArrayStream*>(PyCapsule_GetPointer(stream_cap, kArrowStreamCapsuleName));
    if (stream_ptr == nullptr) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_import_stream) {
        return make_result(MA_ENOTSUP, "ma_table_import_stream unavailable", nullptr);
    }

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    ma_arrow_import_options opts{};
    opts.struct_size = sizeof(opts);
    opts.abi_version = MA_ARROW_ABI_VERSION;
    opts.copy_policy = static_cast<uint32_t>(copy_policy);
    opts.flags = 0;
    opts.max_chunks = MA_ARROW_MAX_CHUNKS;
    opts.max_rows = std::numeric_limits<int64_t>::max();
    const ma_arrow_import_options* opts_ptr = (copy_policy == MA_COPY_AUTO) ? nullptr : &opts;

    ma_table* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_table_import_stream(ctx, stream_ptr, opts_ptr, &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_export_column_schema_capsule(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* col_obj = nullptr;
    if (!PyArg_ParseTuple(args, "KO", &lib_id, &col_obj)) return nullptr;
    uint64_t col_h = 0;
    if (!parse_u64_or_zero(col_obj, &col_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_column_export_schema) return make_result(MA_ENOTSUP, "ma_column_export_schema unavailable", nullptr);

    const auto* col = reinterpret_cast<const ma_column*>(static_cast<uintptr_t>(col_h));
    OwnedArrowSchema schema;
    char err_buf[1024];
    const ma_status st = run_no_ctx(*lib, err_buf, [&]() {
        return lib->ma_column_export_schema(col, schema.ptr);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);

    PyObject* cap = PyCapsule_New(schema.ptr, kArrowSchemaCapsuleName, destroy_arrow_schema_capsule);
    if (cap == nullptr) return nullptr;
    schema.release();
    return make_result(MA_OK, "", cap);
}

PyObject* py_export_column_array_capsules(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* col_obj = nullptr;
    if (!PyArg_ParseTuple(args, "KO", &lib_id, &col_obj)) return nullptr;
    uint64_t col_h = 0;
    if (!parse_u64_or_zero(col_obj, &col_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_column_export) return make_result(MA_ENOTSUP, "ma_column_export unavailable", nullptr);

    const auto* col = reinterpret_cast<const ma_column*>(static_cast<uintptr_t>(col_h));
    OwnedArrowSchema schema;
    OwnedArrowArray array;
    char err_buf[1024];
    const ma_status st = run_no_ctx(*lib, err_buf, [&]() {
        return lib->ma_column_export(col, array.ptr, schema.ptr);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);

    PyObject* s_cap = PyCapsule_New(schema.ptr, kArrowSchemaCapsuleName, destroy_arrow_schema_capsule);
    if (s_cap == nullptr) return nullptr;
    schema.release();

    PyObject* a_cap = PyCapsule_New(array.ptr, kArrowArrayCapsuleName, destroy_arrow_array_capsule);
    if (a_cap == nullptr) {
        Py_DECREF(s_cap);
        return nullptr;
    }
    array.release();

    PyObject* pair = PyTuple_New(2);
    if (pair == nullptr) {
        Py_DECREF(s_cap);
        Py_DECREF(a_cap);
        return nullptr;
    }
    PyTuple_SetItem(pair, 0, s_cap);
    PyTuple_SetItem(pair, 1, a_cap);
    return make_result(MA_OK, "", pair);
}

PyObject* py_export_column_device_capsules(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* col_obj = nullptr;
    int device_type = kDLCPU;
    long long device_id = -1;
    if (!PyArg_ParseTuple(args, "KO|iL", &lib_id, &col_obj, &device_type, &device_id)) return nullptr;
    uint64_t col_h = 0;
    if (!parse_u64_or_zero(col_obj, &col_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_column_export) return make_result(MA_ENOTSUP, "ma_column_export unavailable", nullptr);

    const auto* col = reinterpret_cast<const ma_column*>(static_cast<uintptr_t>(col_h));
    OwnedArrowSchema schema;
    OwnedArrowDeviceArray dev;
    char err_buf[1024];
    const ma_status st = run_no_ctx(*lib, err_buf, [&]() {
        return lib->ma_column_export(col, &dev.ptr->array, schema.ptr);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);

    dev.ptr->device_id = static_cast<int64_t>(device_id);
    dev.ptr->device_type = static_cast<int32_t>(device_type);
    dev.ptr->_pad = 0;
    dev.ptr->sync_event = nullptr;
    dev.ptr->reserved[0] = 0;
    dev.ptr->reserved[1] = 0;
    dev.ptr->reserved[2] = 0;

    PyObject* s_cap = PyCapsule_New(schema.ptr, kArrowSchemaCapsuleName, destroy_arrow_schema_capsule);
    if (s_cap == nullptr) return nullptr;
    schema.release();

    PyObject* d_cap = PyCapsule_New(dev.ptr, kArrowDeviceArrayCapsuleName, destroy_arrow_device_array_capsule);
    if (d_cap == nullptr) {
        Py_DECREF(s_cap);
        return nullptr;
    }
    dev.release();

    PyObject* pair = PyTuple_New(2);
    if (pair == nullptr) {
        Py_DECREF(s_cap);
        Py_DECREF(d_cap);
        return nullptr;
    }
    PyTuple_SetItem(pair, 0, s_cap);
    PyTuple_SetItem(pair, 1, d_cap);
    return make_result(MA_OK, "", pair);
}

PyObject* py_export_chunked_schema_capsule(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ch_obj = nullptr;
    if (!PyArg_ParseTuple(args, "KO", &lib_id, &ch_obj)) return nullptr;
    uint64_t ch_h = 0;
    if (!parse_u64_or_zero(ch_obj, &ch_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_chunked_export_schema) {
        return make_result(MA_ENOTSUP, "ma_chunked_export_schema unavailable", nullptr);
    }

    const auto* ch = reinterpret_cast<const ma_chunked_column*>(static_cast<uintptr_t>(ch_h));
    OwnedArrowSchema schema;
    char err_buf[1024];
    const ma_status st = run_no_ctx(*lib, err_buf, [&]() {
        return lib->ma_chunked_export_schema(ch, schema.ptr);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);

    PyObject* cap = PyCapsule_New(schema.ptr, kArrowSchemaCapsuleName, destroy_arrow_schema_capsule);
    if (cap == nullptr) return nullptr;
    schema.release();
    return make_result(MA_OK, "", cap);
}

PyObject* py_export_chunked_stream_capsule(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ch_obj = nullptr;
    if (!PyArg_ParseTuple(args, "KO", &lib_id, &ch_obj)) return nullptr;
    uint64_t ch_h = 0;
    if (!parse_u64_or_zero(ch_obj, &ch_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_chunked_export_stream) {
        return make_result(MA_ENOTSUP, "ma_chunked_export_stream unavailable", nullptr);
    }

    const auto* ch = reinterpret_cast<const ma_chunked_column*>(static_cast<uintptr_t>(ch_h));
    OwnedArrowStream stream;
    char err_buf[1024];
    const ma_status st = run_no_ctx(*lib, err_buf, [&]() {
        return lib->ma_chunked_export_stream(ch, stream.ptr);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);

    PyObject* cap = PyCapsule_New(stream.ptr, kArrowStreamCapsuleName, destroy_arrow_stream_capsule);
    if (cap == nullptr) return nullptr;
    stream.release();
    return make_result(MA_OK, "", cap);
}

PyObject* py_export_table_schema_capsule(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* tbl_obj = nullptr;
    if (!PyArg_ParseTuple(args, "KO", &lib_id, &tbl_obj)) return nullptr;
    uint64_t tbl_h = 0;
    if (!parse_u64_or_zero(tbl_obj, &tbl_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_export_schema) {
        return make_result(MA_ENOTSUP, "ma_table_export_schema unavailable", nullptr);
    }

    const auto* tbl = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(tbl_h));
    OwnedArrowSchema schema;
    char err_buf[1024];
    const ma_status st = run_no_ctx(*lib, err_buf, [&]() {
        return lib->ma_table_export_schema(tbl, schema.ptr);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);

    PyObject* cap = PyCapsule_New(schema.ptr, kArrowSchemaCapsuleName, destroy_arrow_schema_capsule);
    if (cap == nullptr) return nullptr;
    schema.release();
    return make_result(MA_OK, "", cap);
}

PyObject* py_export_table_stream_capsule(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* tbl_obj = nullptr;
    if (!PyArg_ParseTuple(args, "KO", &lib_id, &tbl_obj)) return nullptr;
    uint64_t tbl_h = 0;
    if (!parse_u64_or_zero(tbl_obj, &tbl_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_export_stream) {
        return make_result(MA_ENOTSUP, "ma_table_export_stream unavailable", nullptr);
    }

    const auto* tbl = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(tbl_h));
    OwnedArrowStream stream;
    char err_buf[1024];
    const ma_status st = run_no_ctx(*lib, err_buf, [&]() {
        return lib->ma_table_export_stream(tbl, stream.ptr);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);

    PyObject* cap = PyCapsule_New(stream.ptr, kArrowStreamCapsuleName, destroy_arrow_stream_capsule);
    if (cap == nullptr) return nullptr;
    stream.release();
    return make_result(MA_OK, "", cap);
}

// --- Pure-C++ GIL-Free DLPack v0.8 & v1.0 Export ---

PyObject* py_export_column_dlpack(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* col_obj = nullptr;
    int dtype_code = 0;
    int dtype_bits = 0;
    long long length = 0;
    int target_device_type = kDLCPU;
    int versioned = 0;
    int copy_flag = -1;
    int ctx_is_metal_hint = -1;
    if (!PyArg_ParseTuple(args, "KOOiiLiii|i",
                          &lib_id, &ctx_obj, &col_obj,
                          &dtype_code, &dtype_bits, &length,
                          &target_device_type, &versioned, &copy_flag,
                          &ctx_is_metal_hint)) {
        return nullptr;
    }
    uint64_t ctx_h = 0;
    uint64_t col_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(col_obj, &col_h)) {
        return nullptr;
    }
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_column_get_values_buffer || !lib->ma_column_get_info ||
        !lib->ma_buffer_data || !lib->ma_buffer_export || !lib->ma_buffer_release) {
        return make_result(MA_ENOTSUP, "DLPack buffer export symbols unavailable", nullptr);
    }
    if (length < 0 || dtype_bits <= 0 || (dtype_bits % 8) != 0) {
        return make_result(MA_EINVAL, "invalid DLPack tensor length or dtype bit width", nullptr);
    }
    if (target_device_type != kDLCPU && target_device_type != kDLMetal) {
        return make_result(MA_ENOTSUP, "unsupported DLPack target device type", nullptr);
    }
    if (copy_flag != -1 && copy_flag != 0 && copy_flag != 1) {
        return make_result(MA_EINVAL, "invalid DLPack copy flag", nullptr);
    }

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* col = reinterpret_cast<const ma_column*>(static_cast<uintptr_t>(col_h));

    auto dl_ctx = std::make_unique<DLPackContext>();
    dl_ctx->lib_keepalive = lib;
    dl_ctx->shape[0] = static_cast<int64_t>(length);
    dl_ctx->strides[0] = 1;

    void* tensor_data = nullptr;
    uint64_t tensor_byte_offset = 0;
    uint64_t dl_flags = kDLPackFlagReadOnly;
    char err_buf[1024];

    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() -> ma_status {
        if (length == 0) {
            ma_column_info cinfo{};
            cinfo.struct_size = sizeof(cinfo);
            cinfo.abi_version = MA_ARROW_ABI_VERSION;
            const ma_status info_st = lib->ma_column_get_info(col, &cinfo);
            if (info_st != MA_OK) return info_st;
            if (cinfo.length != 0) return MA_EINVAL;
            if (cinfo.null_count != 0) {
                std::strncpy(err_buf, "DLPack export does not support columns with nulls", sizeof(err_buf) - 1);
                err_buf[sizeof(err_buf) - 1] = '\0';
                return MA_ENOTSUP;
            }
            if (target_device_type == kDLMetal) {
                bool metal_ok = false;
                ma_buffer* maybe_buf = nullptr;
                if (lib->ma_column_get_values_buffer(col, &maybe_buf) == MA_OK && maybe_buf != nullptr) {
                    ma_buffer_view v{};
                    const ma_status vst = lib->ma_buffer_export(maybe_buf, &v);
                    lib->ma_buffer_release(maybe_buf);
                    if (vst == MA_OK) {
                        const bool is_metal = (v.kind == MA_BUFFER_METAL && v.metal_buffer != nullptr);
                        if (v.release != nullptr) v.release(v.owner);
                        if (is_metal) {
                            metal_ok = true;
                        } else if (copy_flag == 0) {
                            std::strncpy(err_buf, "cannot export CPU column to Metal DLPack without copying",
                                         sizeof(err_buf) - 1);
                            err_buf[sizeof(err_buf) - 1] = '\0';
                            return MA_ENOTSUP;
                        }
                    }
                }
                if (!metal_ok) {
                    if (ctx_is_metal_hint == 1) {
                        metal_ok = true;
                    } else if (ctx_is_metal_hint == 0) {
                        metal_ok = false;
                    } else if (ctx != nullptr && lib->ma_buffer_zeros != nullptr) {
                        ma_buffer* zbuf = nullptr;
                        if (lib->ma_buffer_zeros(ctx, 0, &zbuf) == MA_OK && zbuf != nullptr) {
                            ma_buffer_view zv{};
                            if (lib->ma_buffer_export(zbuf, &zv) == MA_OK) {
                                metal_ok = (zv.kind == MA_BUFFER_METAL);
                                if (zv.release != nullptr) zv.release(zv.owner);
                            }
                            lib->ma_buffer_release(zbuf);
                        }
                    }
                }
                if (!metal_ok) {
                    std::strncpy(err_buf, "Metal DLPack export requires Metal storage", sizeof(err_buf) - 1);
                    err_buf[sizeof(err_buf) - 1] = '\0';
                    return MA_ENOTSUP;
                }
            }
            tensor_data = nullptr;
            tensor_byte_offset = 0;
            dl_flags = (copy_flag == 1) ? kDLPackFlagIsCopied : kDLPackFlagReadOnly;
            return MA_OK;
        }

        ma_buffer* buf = nullptr;
        const ma_status bst = lib->ma_column_get_values_buffer(col, &buf);
        if (bst != MA_OK) return bst;

        const void* host_ptr = nullptr;
        uint64_t nbytes = 0;
        const ma_status dst = lib->ma_buffer_data(buf, &host_ptr, &nbytes);
        if (dst != MA_OK) {
            lib->ma_buffer_release(buf);
            return dst;
        }
        ma_buffer_view view{};
        const ma_status est = lib->ma_buffer_export(buf, &view);
        lib->ma_buffer_release(buf);
        if (est != MA_OK) return est;

        if (target_device_type == kDLCPU) {
            if (copy_flag == 1) {
                void* copied = std::malloc(static_cast<size_t>(nbytes));
                if (copied == nullptr) {
                    if (view.release != nullptr) view.release(view.owner);
                    return MA_EOOM;
                }
                std::memcpy(copied, host_ptr, static_cast<size_t>(nbytes));
                if (view.release != nullptr) view.release(view.owner);
                dl_ctx->copied_ptr = copied;
                tensor_data = copied;
                tensor_byte_offset = 0;
                dl_flags = kDLPackFlagIsCopied;
                return MA_OK;
            }
            dl_ctx->view = view;
            dl_ctx->has_view = true;
            tensor_data = const_cast<void*>(static_cast<const void*>(
                static_cast<const uint8_t*>(view.host_base) + view.byte_offset));
            tensor_byte_offset = 0;
            dl_flags = kDLPackFlagReadOnly;
            return MA_OK;
        }

        // target_device_type == kDLMetal
        const bool is_metal = (view.kind == MA_BUFFER_METAL && view.metal_buffer != nullptr);
        if (!is_metal) {
            if (copy_flag == 0) {
                if (view.release != nullptr) view.release(view.owner);
                std::strncpy(err_buf, "cannot export CPU column to Metal DLPack with copy=False",
                             sizeof(err_buf) - 1);
                err_buf[sizeof(err_buf) - 1] = '\0';
                return MA_ENOTSUP;
            }
            if (ctx == nullptr || !lib->ma_buffer_copy_from_host) {
                if (view.release != nullptr) view.release(view.owner);
                std::strncpy(err_buf, "Metal context required to copy CPU column to Metal DLPack",
                             sizeof(err_buf) - 1);
                err_buf[sizeof(err_buf) - 1] = '\0';
                return MA_ENOTSUP;
            }
            ma_buffer* copy_buf = nullptr;
            const ma_status cst = lib->ma_buffer_copy_from_host(ctx, host_ptr, nbytes, &copy_buf);
            if (view.release != nullptr) view.release(view.owner);
            if (cst != MA_OK) return cst;

            const void* copy_host = nullptr;
            uint64_t copy_nbytes = 0;
            const ma_status cdst = lib->ma_buffer_data(copy_buf, &copy_host, &copy_nbytes);
            if (cdst != MA_OK) {
                lib->ma_buffer_release(copy_buf);
                return cdst;
            }
            ma_buffer_view copy_view{};
            const ma_status cest = lib->ma_buffer_export(copy_buf, &copy_view);
            lib->ma_buffer_release(copy_buf);
            if (cest != MA_OK) return cest;
            if (copy_view.kind != MA_BUFFER_METAL || copy_view.metal_buffer == nullptr) {
                if (copy_view.release != nullptr) copy_view.release(copy_view.owner);
                std::strncpy(err_buf, "context storage does not provide Metal buffers",
                             sizeof(err_buf) - 1);
                err_buf[sizeof(err_buf) - 1] = '\0';
                return MA_ENOTSUP;
            }
            dl_ctx->view = copy_view;
            dl_ctx->has_view = true;
            tensor_data = copy_view.metal_buffer;
            tensor_byte_offset = copy_view.byte_offset;
            dl_flags = kDLPackFlagIsCopied;
            return MA_OK;
        }

        if (copy_flag == 1) {
            if (ctx == nullptr || !lib->ma_buffer_copy_from_host) {
                if (view.release != nullptr) view.release(view.owner);
                std::strncpy(err_buf, "Metal context required for DLPack copy=True",
                             sizeof(err_buf) - 1);
                err_buf[sizeof(err_buf) - 1] = '\0';
                return MA_ENOTSUP;
            }
            ma_buffer* copy_buf = nullptr;
            const ma_status cst = lib->ma_buffer_copy_from_host(ctx, host_ptr, nbytes, &copy_buf);
            if (view.release != nullptr) view.release(view.owner);
            if (cst != MA_OK) return cst;

            const void* copy_host = nullptr;
            uint64_t copy_nbytes = 0;
            const ma_status cdst = lib->ma_buffer_data(copy_buf, &copy_host, &copy_nbytes);
            if (cdst != MA_OK) {
                lib->ma_buffer_release(copy_buf);
                return cdst;
            }
            ma_buffer_view copy_view{};
            const ma_status cest = lib->ma_buffer_export(copy_buf, &copy_view);
            lib->ma_buffer_release(copy_buf);
            if (cest != MA_OK) return cest;
            if (copy_view.kind != MA_BUFFER_METAL || copy_view.metal_buffer == nullptr) {
                if (copy_view.release != nullptr) copy_view.release(copy_view.owner);
                std::strncpy(err_buf, "context storage does not provide Metal buffers",
                             sizeof(err_buf) - 1);
                err_buf[sizeof(err_buf) - 1] = '\0';
                return MA_ENOTSUP;
            }
            dl_ctx->view = copy_view;
            dl_ctx->has_view = true;
            tensor_data = copy_view.metal_buffer;
            tensor_byte_offset = copy_view.byte_offset;
            dl_flags = kDLPackFlagIsCopied;
            return MA_OK;
        }

        dl_ctx->view = view;
        dl_ctx->has_view = true;
        tensor_data = view.metal_buffer;
        tensor_byte_offset = view.byte_offset;
        dl_flags = kDLPackFlagReadOnly;
        return MA_OK;
    });

    if (st != MA_OK) {
        return make_result(st, err_buf, nullptr);
    }

    DLTensor dlt{};
    dlt.data = tensor_data;
    dlt.device = DLDevice{static_cast<int32_t>(target_device_type), 0};
    dlt.ndim = 1;
    dlt.dtype = DLDataType{static_cast<uint8_t>(dtype_code), static_cast<uint8_t>(dtype_bits), 1};
    dlt.shape = dl_ctx->shape;
    dlt.strides = dl_ctx->strides;
    dlt.byte_offset = tensor_byte_offset;

    PyObject* cap = nullptr;
    if (versioned != 0) {
        dl_ctx->versioned.version = DLPackVersion{1, 0};
        dl_ctx->versioned.manager_ctx = dl_ctx.get();
        dl_ctx->versioned.deleter = dlpack_versioned_deleter;
        dl_ctx->versioned.flags = dl_flags;
        dl_ctx->versioned.dl_tensor = dlt;
        cap = PyCapsule_New(&dl_ctx->versioned, kDLPackVersionedCapsuleName, destroy_dlpack_versioned_capsule);
    } else {
        dl_ctx->legacy.dl_tensor = dlt;
        dl_ctx->legacy.manager_ctx = dl_ctx.get();
        dl_ctx->legacy.deleter = dlpack_legacy_deleter;
        cap = PyCapsule_New(&dl_ctx->legacy, kDLPackLegacyCapsuleName, destroy_dlpack_legacy_capsule);
    }
    if (cap == nullptr) {
        return nullptr;
    }
    dl_ctx.release();
    return make_result(MA_OK, "", cap);
}

// --- Buffer Inspection & Direct Buffer Helpers ---

PyObject* py_column_buffer_info(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* col_obj = nullptr;
    if (!PyArg_ParseTuple(args, "KO", &lib_id, &col_obj)) return nullptr;
    uint64_t col_h = 0;
    if (!parse_u64_or_zero(col_obj, &col_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_column_get_values_buffer || !lib->ma_buffer_data ||
        !lib->ma_buffer_export || !lib->ma_buffer_release) {
        return make_result(MA_ENOTSUP, "column_buffer_info symbols unavailable", nullptr);
    }

    const auto* col = reinterpret_cast<const ma_column*>(static_cast<uintptr_t>(col_h));
    uint32_t storage_kind = 0;
    uintptr_t host_addr = 0;
    uintptr_t metal_addr = 0;
    uint64_t byte_offset = 0;
    uint64_t byte_length = 0;
    char err_buf[1024];

    const ma_status st = run_no_ctx(*lib, err_buf, [&]() -> ma_status {
        ma_buffer* buf = nullptr;
        const ma_status bst = lib->ma_column_get_values_buffer(col, &buf);
        if (bst != MA_OK) return bst;

        const void* host_ptr = nullptr;
        uint64_t nbytes = 0;
        const ma_status dst = lib->ma_buffer_data(buf, &host_ptr, &nbytes);
        if (dst != MA_OK) {
            lib->ma_buffer_release(buf);
            return dst;
        }
        ma_buffer_view view{};
        const ma_status est = lib->ma_buffer_export(buf, &view);
        lib->ma_buffer_release(buf);
        if (est != MA_OK) return est;

        storage_kind = view.kind;
        host_addr = reinterpret_cast<uintptr_t>(view.host_base);
        metal_addr = reinterpret_cast<uintptr_t>(view.metal_buffer);
        byte_offset = view.byte_offset;
        byte_length = view.byte_length;
        if (view.release != nullptr) {
            view.release(view.owner);
        }
        return MA_OK;
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);

    PyObject* payload = Py_BuildValue("(IKKKK)",
                                      static_cast<unsigned int>(storage_kind),
                                      static_cast<unsigned long long>(host_addr),
                                      static_cast<unsigned long long>(metal_addr),
                                      static_cast<unsigned long long>(byte_offset),
                                      static_cast<unsigned long long>(byte_length));
    return make_result(MA_OK, "", payload);
}

PyObject* py_buffer_zeros(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    unsigned long long nbytes = 0;
    if (!PyArg_ParseTuple(args, "KOK", &lib_id, &ctx_obj, &nbytes)) return nullptr;
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_buffer_zeros) return make_result(MA_ENOTSUP, "ma_buffer_zeros unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    ma_buffer* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_buffer_zeros(ctx, static_cast<uint64_t>(nbytes), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_buffer_copy_from_host(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* addr_obj = nullptr;
    unsigned long long nbytes = 0;
    if (!PyArg_ParseTuple(args, "KOOK", &lib_id, &ctx_obj, &addr_obj, &nbytes)) return nullptr;
    uint64_t ctx_h = 0;
    uint64_t src_addr = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(addr_obj, &src_addr)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_buffer_copy_from_host) return make_result(MA_ENOTSUP, "ma_buffer_copy_from_host unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const void* src_ptr = nbytes ? reinterpret_cast<const void*>(static_cast<uintptr_t>(src_addr)) : nullptr;
    ma_buffer* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_buffer_copy_from_host(ctx, src_ptr, static_cast<uint64_t>(nbytes), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_buffer_data(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* buf_obj = nullptr;
    if (!PyArg_ParseTuple(args, "KO", &lib_id, &buf_obj)) return nullptr;
    uint64_t buf_h = 0;
    if (!parse_u64_or_zero(buf_obj, &buf_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_buffer_data) return make_result(MA_ENOTSUP, "ma_buffer_data unavailable", nullptr);

    const auto* buf = reinterpret_cast<const ma_buffer*>(static_cast<uintptr_t>(buf_h));
    const void* data_ptr = nullptr;
    uint64_t nbytes = 0;
    char err_buf[1024];
    const ma_status st = run_no_ctx(*lib, err_buf, [&]() {
        return lib->ma_buffer_data(buf, &data_ptr, &nbytes);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    PyObject* payload = Py_BuildValue("(KK)",
                                      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(data_ptr)),
                                      static_cast<unsigned long long>(nbytes));
    return make_result(MA_OK, "", payload);
}

PyObject* py_buffer_copy_to_host(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* buf_obj = nullptr;
    PyObject* dst_obj = nullptr;
    unsigned long long expected_nbytes = 0;
    if (!PyArg_ParseTuple(args, "KOOK", &lib_id, &buf_obj, &dst_obj, &expected_nbytes)) return nullptr;
    uint64_t buf_h = 0;
    uint64_t dst_addr = 0;
    if (!parse_u64_or_zero(buf_obj, &buf_h) || !parse_u64_or_zero(dst_obj, &dst_addr)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_buffer_data) return make_result(MA_ENOTSUP, "ma_buffer_data unavailable", nullptr);

    const auto* buf = reinterpret_cast<const ma_buffer*>(static_cast<uintptr_t>(buf_h));
    void* dst_ptr = expected_nbytes ? reinterpret_cast<void*>(static_cast<uintptr_t>(dst_addr)) : nullptr;
    uint64_t actual_nbytes = 0;
    char err_buf[1024];
    const ma_status st = run_no_ctx(*lib, err_buf, [&]() -> ma_status {
        const void* src_ptr = nullptr;
        const ma_status dst_st = lib->ma_buffer_data(buf, &src_ptr, &actual_nbytes);
        if (dst_st != MA_OK) return dst_st;
        const uint64_t to_copy = actual_nbytes < expected_nbytes ? actual_nbytes : expected_nbytes;
        if (to_copy > 0 && dst_ptr != nullptr && src_ptr != nullptr) {
            std::memcpy(dst_ptr, src_ptr, static_cast<size_t>(to_copy));
        }
        return MA_OK;
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    return make_result(MA_OK, "", PyLong_FromUnsignedLongLong(actual_nbytes));
}

PyObject* py_writable_buffer_data(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* wb_obj = nullptr;
    if (!PyArg_ParseTuple(args, "KO", &lib_id, &wb_obj)) return nullptr;
    uint64_t wb_h = 0;
    if (!parse_u64_or_zero(wb_obj, &wb_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_writable_buffer_data) {
        return make_result(MA_ENOTSUP, "ma_writable_buffer_data unavailable", nullptr);
    }

    const auto* wb = reinterpret_cast<const ma_writable_buffer*>(static_cast<uintptr_t>(wb_h));
    void* data_ptr = nullptr;
    uint64_t nbytes = 0;
    char err_buf[1024];
    const ma_status st = run_no_ctx(*lib, err_buf, [&]() {
        return lib->ma_writable_buffer_data(wb, &data_ptr, &nbytes);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    PyObject* payload = Py_BuildValue("(KK)",
                                      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(data_ptr)),
                                      static_cast<unsigned long long>(nbytes));
    return make_result(MA_OK, "", payload);
}

// --- Core GIL-Releasing Columnar & Table Operations ---

PyObject* py_chunked_combine(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* ch_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOi", &lib_id, &ctx_obj, &ch_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0, ch_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(ch_obj, &ch_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_chunked_combine) return make_result(MA_ENOTSUP, "ma_chunked_combine unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* ch = reinterpret_cast<const ma_chunked_column*>(static_cast<uintptr_t>(ch_h));
    ma_column* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_chunked_combine(ctx, ch, static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_table_combine(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* tbl_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOi", &lib_id, &ctx_obj, &tbl_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0, tbl_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(tbl_obj, &tbl_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_combine) return make_result(MA_ENOTSUP, "ma_table_combine unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* tbl = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(tbl_h));
    ma_table* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_table_combine(ctx, tbl, static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_column_take(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* val_obj = nullptr;
    PyObject* idx_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOOi", &lib_id, &ctx_obj, &val_obj, &idx_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0, val_h = 0, idx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(val_obj, &val_h) ||
        !parse_u64_or_zero(idx_obj, &idx_h)) {
        return nullptr;
    }
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_column_take) return make_result(MA_ENOTSUP, "ma_column_take unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* val = reinterpret_cast<const ma_column*>(static_cast<uintptr_t>(val_h));
    const auto* idx = reinterpret_cast<const ma_column*>(static_cast<uintptr_t>(idx_h));
    ma_column* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_column_take(ctx, val, idx, static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_column_filter(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* val_obj = nullptr;
    PyObject* sel_obj = nullptr;
    unsigned int null_selection = 0;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOOIi", &lib_id, &ctx_obj, &val_obj, &sel_obj, &null_selection, &exec)) {
        return nullptr;
    }
    uint64_t ctx_h = 0, val_h = 0, sel_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(val_obj, &val_h) ||
        !parse_u64_or_zero(sel_obj, &sel_h)) {
        return nullptr;
    }
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_column_filter) return make_result(MA_ENOTSUP, "ma_column_filter unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* val = reinterpret_cast<const ma_column*>(static_cast<uintptr_t>(val_h));
    const auto* sel = reinterpret_cast<const ma_column*>(static_cast<uintptr_t>(sel_h));
    ma_column* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_column_filter(ctx, val, sel, static_cast<uint32_t>(null_selection),
                                     static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_column_sort_indices(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* col_obj = nullptr;
    unsigned int order = 0;
    unsigned int null_placement = 0;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOIIi", &lib_id, &ctx_obj, &col_obj, &order, &null_placement, &exec)) {
        return nullptr;
    }
    uint64_t ctx_h = 0, col_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(col_obj, &col_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_column_sort_indices) return make_result(MA_ENOTSUP, "ma_column_sort_indices unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* col = reinterpret_cast<const ma_column*>(static_cast<uintptr_t>(col_h));
    ma_column* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_column_sort_indices(ctx, col, static_cast<uint32_t>(order),
                                           static_cast<uint32_t>(null_placement),
                                           static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_column_invert_permutation(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* col_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOi", &lib_id, &ctx_obj, &col_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0, col_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(col_obj, &col_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_column_invert_permutation) {
        return make_result(MA_ENOTSUP, "ma_column_invert_permutation unavailable", nullptr);
    }

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* col = reinterpret_cast<const ma_column*>(static_cast<uintptr_t>(col_h));
    ma_column* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_column_invert_permutation(ctx, col, static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_chunked_invert_permutation(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* ch_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOi", &lib_id, &ctx_obj, &ch_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0, ch_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(ch_obj, &ch_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_chunked_invert_permutation) {
        return make_result(MA_ENOTSUP, "ma_chunked_invert_permutation unavailable", nullptr);
    }

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* ch = reinterpret_cast<const ma_chunked_column*>(static_cast<uintptr_t>(ch_h));
    ma_column* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_chunked_invert_permutation(ctx, ch, static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_chunked_take(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* val_obj = nullptr;
    PyObject* idx_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOOi", &lib_id, &ctx_obj, &val_obj, &idx_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0, val_h = 0, idx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(val_obj, &val_h) ||
        !parse_u64_or_zero(idx_obj, &idx_h)) {
        return nullptr;
    }
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_chunked_take) return make_result(MA_ENOTSUP, "ma_chunked_take unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* val = reinterpret_cast<const ma_chunked_column*>(static_cast<uintptr_t>(val_h));
    const auto* idx = reinterpret_cast<const ma_chunked_column*>(static_cast<uintptr_t>(idx_h));
    ma_chunked_column* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_chunked_take(ctx, val, idx, static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_chunked_filter(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* val_obj = nullptr;
    PyObject* sel_obj = nullptr;
    unsigned int null_selection = 0;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOOIi", &lib_id, &ctx_obj, &val_obj, &sel_obj, &null_selection, &exec)) {
        return nullptr;
    }
    uint64_t ctx_h = 0, val_h = 0, sel_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(val_obj, &val_h) ||
        !parse_u64_or_zero(sel_obj, &sel_h)) {
        return nullptr;
    }
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_chunked_filter) return make_result(MA_ENOTSUP, "ma_chunked_filter unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* val = reinterpret_cast<const ma_chunked_column*>(static_cast<uintptr_t>(val_h));
    const auto* sel = reinterpret_cast<const ma_chunked_column*>(static_cast<uintptr_t>(sel_h));
    ma_chunked_column* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_chunked_filter(ctx, val, sel, static_cast<uint32_t>(null_selection),
                                      static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_chunked_filter_count(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* sel_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOi", &lib_id, &ctx_obj, &sel_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0, sel_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(sel_obj, &sel_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_chunked_filter_count) return make_result(MA_ENOTSUP, "ma_chunked_filter_count unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* sel = reinterpret_cast<const ma_chunked_column*>(static_cast<uintptr_t>(sel_h));
    uint64_t count = 0;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_chunked_filter_count(ctx, sel, static_cast<ma_execution>(exec), &count);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    return make_result(MA_OK, "", PyLong_FromUnsignedLongLong(count));
}

PyObject* py_chunked_count_where(PyObject*, PyObject* args) {
    const Py_ssize_t nargs = PyTuple_Size(args);
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* key_obj = nullptr;
    ma_predicate_options opts{};
    int exec = MA_EXECUTION_AUTO;

    if (nargs == 5) {
        PyObject* opts_obj = nullptr;
        if (!PyArg_ParseTuple(args, "KOOOi", &lib_id, &ctx_obj, &key_obj, &opts_obj, &exec)) return nullptr;
        if (!copy_struct_arg(opts_obj, opts, "ma_predicate_options")) return nullptr;
    } else if (nargs == 6) {
        unsigned int op = 0;
        unsigned long long scalar_bits = 0;
        if (!PyArg_ParseTuple(args, "KOOIKi", &lib_id, &ctx_obj, &key_obj, &op, &scalar_bits, &exec)) {
            return nullptr;
        }
        opts = ma_predicate_options{
            sizeof(ma_predicate_options), MA_ARROW_ABI_VERSION,
            static_cast<uint32_t>(op), 0u, static_cast<uint64_t>(scalar_bits), {0, 0}};
    } else {
        PyErr_SetString(PyExc_TypeError, "chunked_count_where expects 5 or 6 arguments");
        return nullptr;
    }

    uint64_t ctx_h = 0, key_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(key_obj, &key_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_chunked_count_where) return make_result(MA_ENOTSUP, "ma_chunked_count_where unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* key = reinterpret_cast<const ma_chunked_column*>(static_cast<uintptr_t>(key_h));
    uint64_t count = 0;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_chunked_count_where(ctx, key, &opts, static_cast<ma_execution>(exec), &count);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    return make_result(MA_OK, "", PyLong_FromUnsignedLongLong(count));
}

PyObject* py_chunked_sort_indices(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* ch_obj = nullptr;
    unsigned int order = 0;
    unsigned int null_placement = 0;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOIIi", &lib_id, &ctx_obj, &ch_obj, &order, &null_placement, &exec)) {
        return nullptr;
    }
    uint64_t ctx_h = 0, ch_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(ch_obj, &ch_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_chunked_sort_indices) {
        return make_result(MA_ENOTSUP, "ma_chunked_sort_indices unavailable", nullptr);
    }

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* ch = reinterpret_cast<const ma_chunked_column*>(static_cast<uintptr_t>(ch_h));
    ma_column* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_chunked_sort_indices(ctx, ch, static_cast<uint32_t>(order),
                                            static_cast<uint32_t>(null_placement),
                                            static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_table_take(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* tbl_obj = nullptr;
    PyObject* idx_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOOi", &lib_id, &ctx_obj, &tbl_obj, &idx_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0, tbl_h = 0, idx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(tbl_obj, &tbl_h) ||
        !parse_u64_or_zero(idx_obj, &idx_h)) {
        return nullptr;
    }
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_take) return make_result(MA_ENOTSUP, "ma_table_take unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* tbl = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(tbl_h));
    const auto* idx = reinterpret_cast<const ma_chunked_column*>(static_cast<uintptr_t>(idx_h));
    ma_table* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_table_take(ctx, tbl, idx, static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_table_filter(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* tbl_obj = nullptr;
    PyObject* sel_obj = nullptr;
    unsigned int null_selection = 0;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOOIi", &lib_id, &ctx_obj, &tbl_obj, &sel_obj, &null_selection, &exec)) {
        return nullptr;
    }
    uint64_t ctx_h = 0, tbl_h = 0, sel_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(tbl_obj, &tbl_h) ||
        !parse_u64_or_zero(sel_obj, &sel_h)) {
        return nullptr;
    }
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_filter) return make_result(MA_ENOTSUP, "ma_table_filter unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* tbl = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(tbl_h));
    const auto* sel = reinterpret_cast<const ma_chunked_column*>(static_cast<uintptr_t>(sel_h));
    ma_table* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_table_filter(ctx, tbl, sel, static_cast<uint32_t>(null_selection),
                                    static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_table_filter_where(PyObject*, PyObject* args) {
    const Py_ssize_t nargs = PyTuple_Size(args);
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* tbl_obj = nullptr;
    long long col_idx = 0;
    ma_predicate_options opts{};
    int exec = MA_EXECUTION_AUTO;

    if (nargs == 6) {
        PyObject* opts_obj = nullptr;
        if (!PyArg_ParseTuple(args, "KOOLOi", &lib_id, &ctx_obj, &tbl_obj, &col_idx, &opts_obj, &exec)) {
            return nullptr;
        }
        if (!copy_struct_arg(opts_obj, opts, "ma_predicate_options")) return nullptr;
    } else if (nargs == 7) {
        unsigned int op = 0;
        unsigned long long scalar_bits = 0;
        if (!PyArg_ParseTuple(args, "KOOLIKi", &lib_id, &ctx_obj, &tbl_obj, &col_idx, &op, &scalar_bits, &exec)) {
            return nullptr;
        }
        opts = ma_predicate_options{
            sizeof(ma_predicate_options), MA_ARROW_ABI_VERSION,
            static_cast<uint32_t>(op), 0u, static_cast<uint64_t>(scalar_bits), {0, 0}};
    } else {
        PyErr_SetString(PyExc_TypeError, "table_filter_where expects 6 or 7 arguments");
        return nullptr;
    }

    uint64_t ctx_h = 0, tbl_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(tbl_obj, &tbl_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_filter_where) return make_result(MA_ENOTSUP, "ma_table_filter_where unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* tbl = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(tbl_h));
    ma_table* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_table_filter_where(ctx, tbl, static_cast<int64_t>(col_idx), &opts,
                                          static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_table_sort_indices(PyObject*, PyObject* args) {
    const Py_ssize_t nargs = PyTuple_Size(args);
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* tbl_obj = nullptr;
    PyObject* keys_obj = nullptr;
    long long explicit_num_keys = -1;
    unsigned int null_placement = 0;
    int exec = MA_EXECUTION_AUTO;

    if (nargs == 6) {
        if (!PyArg_ParseTuple(args, "KOOOI" "i", &lib_id, &ctx_obj, &tbl_obj, &keys_obj, &null_placement, &exec)) {
            return nullptr;
        }
    } else if (nargs == 7) {
        if (!PyArg_ParseTuple(args, "KOOOLIi", &lib_id, &ctx_obj, &tbl_obj, &keys_obj,
                              &explicit_num_keys, &null_placement, &exec)) {
            return nullptr;
        }
    } else {
        PyErr_SetString(PyExc_TypeError, "table_sort_indices expects 6 or 7 arguments");
        return nullptr;
    }

    uint64_t ctx_h = 0, tbl_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(tbl_obj, &tbl_h)) return nullptr;
    std::vector<ma_sort_key> keys;
    if (!parse_sort_keys_arg(keys_obj, keys, "sort_keys")) return nullptr;
    const int64_t num_keys = (explicit_num_keys >= 0)
                                 ? static_cast<int64_t>(explicit_num_keys)
                                 : static_cast<int64_t>(keys.size());
    if (num_keys < 0 || static_cast<size_t>(num_keys) > keys.size()) {
        PyErr_SetString(PyExc_ValueError, "num_keys exceeds sort_keys length");
        return nullptr;
    }

    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_sort_indices) return make_result(MA_ENOTSUP, "ma_table_sort_indices unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* tbl = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(tbl_h));
    ma_column* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_table_sort_indices(ctx, tbl, num_keys > 0 ? keys.data() : nullptr, num_keys,
                                          static_cast<uint32_t>(null_placement),
                                          static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_table_project(PyObject*, PyObject* args) {
    const Py_ssize_t nargs = PyTuple_Size(args);
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* tbl_obj = nullptr;
    PyObject* nodes_obj = nullptr;
    long long explicit_num_nodes = -1;
    PyObject* out_nodes_obj = nullptr;
    PyObject* out_names_obj = nullptr;
    long long explicit_num_outputs = -1;
    PyObject* opts_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;

    if (nargs == 8) {
        if (!PyArg_ParseTuple(args, "KOOOOOOi",
                              &lib_id, &ctx_obj, &tbl_obj, &nodes_obj,
                              &out_nodes_obj, &out_names_obj, &opts_obj, &exec)) {
            return nullptr;
        }
    } else if (nargs == 10) {
        if (!PyArg_ParseTuple(args, "KOOOLOOLOi",
                              &lib_id, &ctx_obj, &tbl_obj, &nodes_obj, &explicit_num_nodes,
                              &out_nodes_obj, &out_names_obj, &explicit_num_outputs, &opts_obj, &exec)) {
            return nullptr;
        }
    } else {
        PyErr_SetString(PyExc_TypeError, "table_project expects 8 or 10 arguments");
        return nullptr;
    }

    uint64_t ctx_h = 0, tbl_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(tbl_obj, &tbl_h)) return nullptr;
    std::vector<ma_expr_node> nodes;
    if (!copy_struct_array_arg(nodes_obj, nodes, "ma_expr_node")) return nullptr;
    std::vector<int64_t> out_nodes;
    if (!parse_i64_array_arg(out_nodes_obj, out_nodes, "output_nodes")) return nullptr;
    std::vector<std::string> name_storage;
    std::vector<const char*> name_ptrs;
    if (!parse_string_list_arg(out_names_obj, name_storage, name_ptrs, "output_names")) return nullptr;
    ma_project_options opts_storage{};
    const ma_project_options* opts_ptr = nullptr;
    if (!parse_project_options_arg(opts_obj, opts_storage, opts_ptr)) return nullptr;

    const int64_t num_nodes = (explicit_num_nodes >= 0)
                                  ? static_cast<int64_t>(explicit_num_nodes)
                                  : static_cast<int64_t>(nodes.size());
    const int64_t num_outputs = (explicit_num_outputs >= 0)
                                    ? static_cast<int64_t>(explicit_num_outputs)
                                    : static_cast<int64_t>(out_nodes.size());
    if (num_nodes < 0 || static_cast<size_t>(num_nodes) > nodes.size() ||
        num_outputs < 0 || static_cast<size_t>(num_outputs) > out_nodes.size() ||
        static_cast<size_t>(num_outputs) != name_ptrs.size()) {
        PyErr_SetString(PyExc_ValueError, "table_project node or output array length mismatch");
        return nullptr;
    }

    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_project) return make_result(MA_ENOTSUP, "ma_table_project unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* tbl = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(tbl_h));
    ma_table* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_table_project(ctx, tbl,
                                     num_nodes > 0 ? nodes.data() : nullptr, num_nodes,
                                     num_outputs > 0 ? out_nodes.data() : nullptr,
                                     num_outputs > 0 ? name_ptrs.data() : nullptr,
                                     num_outputs, opts_ptr, static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_table_filter_expr(PyObject*, PyObject* args) {
    const Py_ssize_t nargs = PyTuple_Size(args);
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* tbl_obj = nullptr;
    PyObject* nodes_obj = nullptr;
    long long explicit_num_nodes = -1;
    long long predicate_node = 0;
    unsigned int null_selection = 0;
    PyObject* opts_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;

    if (nargs == 8) {
        if (!PyArg_ParseTuple(args, "KOOOLIOi",
                              &lib_id, &ctx_obj, &tbl_obj, &nodes_obj,
                              &predicate_node, &null_selection, &opts_obj, &exec)) {
            return nullptr;
        }
    } else if (nargs == 9) {
        if (!PyArg_ParseTuple(args, "KOOOLLIOi",
                              &lib_id, &ctx_obj, &tbl_obj, &nodes_obj, &explicit_num_nodes,
                              &predicate_node, &null_selection, &opts_obj, &exec)) {
            return nullptr;
        }
    } else {
        PyErr_SetString(PyExc_TypeError, "table_filter_expr expects 8 or 9 arguments");
        return nullptr;
    }

    uint64_t ctx_h = 0, tbl_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(tbl_obj, &tbl_h)) return nullptr;
    std::vector<ma_expr_node> nodes;
    if (!copy_struct_array_arg(nodes_obj, nodes, "ma_expr_node")) return nullptr;
    ma_project_options opts_storage{};
    const ma_project_options* opts_ptr = nullptr;
    if (!parse_project_options_arg(opts_obj, opts_storage, opts_ptr)) return nullptr;

    const int64_t num_nodes = (explicit_num_nodes >= 0)
                                  ? static_cast<int64_t>(explicit_num_nodes)
                                  : static_cast<int64_t>(nodes.size());
    if (num_nodes < 0 || static_cast<size_t>(num_nodes) > nodes.size()) {
        PyErr_SetString(PyExc_ValueError, "num_nodes exceeds nodes length");
        return nullptr;
    }

    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_filter_expr) return make_result(MA_ENOTSUP, "ma_table_filter_expr unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* tbl = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(tbl_h));
    ma_table* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_table_filter_expr(ctx, tbl, num_nodes > 0 ? nodes.data() : nullptr, num_nodes,
                                         static_cast<int64_t>(predicate_node),
                                         static_cast<uint32_t>(null_selection),
                                         opts_ptr, static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_table_count_expr(PyObject*, PyObject* args) {
    const Py_ssize_t nargs = PyTuple_Size(args);
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* tbl_obj = nullptr;
    PyObject* nodes_obj = nullptr;
    long long explicit_num_nodes = -1;
    long long predicate_node = 0;
    PyObject* opts_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;

    if (nargs == 7) {
        if (!PyArg_ParseTuple(args, "KOOOLOi",
                              &lib_id, &ctx_obj, &tbl_obj, &nodes_obj,
                              &predicate_node, &opts_obj, &exec)) {
            return nullptr;
        }
    } else if (nargs == 8) {
        if (!PyArg_ParseTuple(args, "KOOOLLOi",
                              &lib_id, &ctx_obj, &tbl_obj, &nodes_obj, &explicit_num_nodes,
                              &predicate_node, &opts_obj, &exec)) {
            return nullptr;
        }
    } else {
        PyErr_SetString(PyExc_TypeError, "table_count_expr expects 7 or 8 arguments");
        return nullptr;
    }

    uint64_t ctx_h = 0, tbl_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(tbl_obj, &tbl_h)) return nullptr;
    std::vector<ma_expr_node> nodes;
    if (!copy_struct_array_arg(nodes_obj, nodes, "ma_expr_node")) return nullptr;
    ma_project_options opts_storage{};
    const ma_project_options* opts_ptr = nullptr;
    if (!parse_project_options_arg(opts_obj, opts_storage, opts_ptr)) return nullptr;

    const int64_t num_nodes = (explicit_num_nodes >= 0)
                                  ? static_cast<int64_t>(explicit_num_nodes)
                                  : static_cast<int64_t>(nodes.size());
    if (num_nodes < 0 || static_cast<size_t>(num_nodes) > nodes.size()) {
        PyErr_SetString(PyExc_ValueError, "num_nodes exceeds nodes length");
        return nullptr;
    }

    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_count_expr) return make_result(MA_ENOTSUP, "ma_table_count_expr unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* tbl = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(tbl_h));
    uint64_t count = 0;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_table_count_expr(ctx, tbl, num_nodes > 0 ? nodes.data() : nullptr, num_nodes,
                                        static_cast<int64_t>(predicate_node),
                                        opts_ptr, static_cast<ma_execution>(exec), &count);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    return make_result(MA_OK, "", PyLong_FromUnsignedLongLong(count));
}

PyObject* py_table_top_k(PyObject*, PyObject* args) {
    const Py_ssize_t nargs = PyTuple_Size(args);
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* tbl_obj = nullptr;
    PyObject* gkeys_obj = nullptr;
    long long explicit_num_gkeys = -1;
    PyObject* okeys_obj = nullptr;
    long long explicit_num_okeys = -1;
    PyObject* opts_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;

    if (nargs == 7) {
        if (!PyArg_ParseTuple(args, "KOOOOOi",
                              &lib_id, &ctx_obj, &tbl_obj, &gkeys_obj, &okeys_obj, &opts_obj, &exec)) {
            return nullptr;
        }
    } else if (nargs == 9) {
        if (!PyArg_ParseTuple(args, "KOOOLOLOi",
                              &lib_id, &ctx_obj, &tbl_obj, &gkeys_obj, &explicit_num_gkeys,
                              &okeys_obj, &explicit_num_okeys, &opts_obj, &exec)) {
            return nullptr;
        }
    } else {
        PyErr_SetString(PyExc_TypeError, "table_top_k expects 7 or 9 arguments");
        return nullptr;
    }

    uint64_t ctx_h = 0, tbl_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(tbl_obj, &tbl_h)) return nullptr;
    std::vector<int64_t> gkeys;
    if (!parse_i64_array_arg(gkeys_obj, gkeys, "group_keys")) return nullptr;
    std::vector<ma_sort_key> okeys;
    if (!parse_sort_keys_arg(okeys_obj, okeys, "order_keys")) return nullptr;
    ma_top_k_options opts{};
    if (!copy_struct_arg(opts_obj, opts, "ma_top_k_options")) return nullptr;

    const int64_t num_gkeys = (explicit_num_gkeys >= 0)
                                  ? static_cast<int64_t>(explicit_num_gkeys)
                                  : static_cast<int64_t>(gkeys.size());
    const int64_t num_okeys = (explicit_num_okeys >= 0)
                                  ? static_cast<int64_t>(explicit_num_okeys)
                                  : static_cast<int64_t>(okeys.size());
    if (num_gkeys < 0 || static_cast<size_t>(num_gkeys) > gkeys.size() ||
        num_okeys < 0 || static_cast<size_t>(num_okeys) > okeys.size()) {
        PyErr_SetString(PyExc_ValueError, "table_top_k key count exceeds array length");
        return nullptr;
    }

    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_top_k) return make_result(MA_ENOTSUP, "ma_table_top_k unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* tbl = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(tbl_h));
    ma_table* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_table_top_k(ctx, tbl,
                                   num_gkeys > 0 ? gkeys.data() : nullptr, num_gkeys,
                                   num_okeys > 0 ? okeys.data() : nullptr, num_okeys,
                                   &opts, static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_table_group_aggregate(PyObject*, PyObject* args) {
    const Py_ssize_t nargs = PyTuple_Size(args);
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* tbl_obj = nullptr;
    PyObject* keys_obj = nullptr;
    long long explicit_num_keys = -1;
    PyObject* aggs_obj = nullptr;
    PyObject* names_obj = nullptr;
    long long explicit_num_aggs = -1;
    PyObject* opts_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;

    if (nargs == 8) {
        if (!PyArg_ParseTuple(args, "KOOOOOOi",
                              &lib_id, &ctx_obj, &tbl_obj, &keys_obj,
                              &aggs_obj, &names_obj, &opts_obj, &exec)) {
            return nullptr;
        }
    } else if (nargs == 10) {
        if (!PyArg_ParseTuple(args, "KOOOLOOLOi",
                              &lib_id, &ctx_obj, &tbl_obj, &keys_obj, &explicit_num_keys,
                              &aggs_obj, &names_obj, &explicit_num_aggs, &opts_obj, &exec)) {
            return nullptr;
        }
    } else {
        PyErr_SetString(PyExc_TypeError, "table_group_aggregate expects 8 or 10 arguments");
        return nullptr;
    }

    uint64_t ctx_h = 0, tbl_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(tbl_obj, &tbl_h)) return nullptr;
    std::vector<int64_t> keys;
    if (!parse_i64_array_arg(keys_obj, keys, "group_keys")) return nullptr;
    std::vector<ma_agg_spec> aggs;
    if (!copy_struct_array_arg(aggs_obj, aggs, "ma_agg_spec")) return nullptr;
    std::vector<std::string> name_storage;
    std::vector<const char*> name_ptrs;
    if (!parse_string_list_arg(names_obj, name_storage, name_ptrs, "agg_names")) return nullptr;
    ma_group_aggregate_options opts{};
    if (!copy_struct_arg(opts_obj, opts, "ma_group_aggregate_options")) return nullptr;

    const int64_t num_keys = (explicit_num_keys >= 0)
                                 ? static_cast<int64_t>(explicit_num_keys)
                                 : static_cast<int64_t>(keys.size());
    const int64_t num_aggs = (explicit_num_aggs >= 0)
                                 ? static_cast<int64_t>(explicit_num_aggs)
                                 : static_cast<int64_t>(aggs.size());
    if (num_keys < 0 || static_cast<size_t>(num_keys) > keys.size() ||
        num_aggs < 0 || static_cast<size_t>(num_aggs) > aggs.size() ||
        static_cast<size_t>(num_aggs) != name_ptrs.size()) {
        PyErr_SetString(PyExc_ValueError, "table_group_aggregate key or agg array length mismatch");
        return nullptr;
    }

    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_group_aggregate) {
        return make_result(MA_ENOTSUP, "ma_table_group_aggregate unavailable", nullptr);
    }

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* tbl = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(tbl_h));
    ma_table* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_table_group_aggregate(ctx, tbl,
                                             num_keys > 0 ? keys.data() : nullptr, num_keys,
                                             num_aggs > 0 ? aggs.data() : nullptr,
                                             num_aggs > 0 ? name_ptrs.data() : nullptr,
                                             num_aggs, &opts, static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_table_join(PyObject*, PyObject* args) {
    const Py_ssize_t nargs = PyTuple_Size(args);
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* left_obj = nullptr;
    PyObject* right_obj = nullptr;
    PyObject* lkeys_obj = nullptr;
    PyObject* rkeys_obj = nullptr;
    long long explicit_num_keys = -1;
    PyObject* lsuf_obj = nullptr;
    PyObject* rsuf_obj = nullptr;
    PyObject* opts_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;

    if (nargs == 10) {
        if (!PyArg_ParseTuple(args, "KOOOOOOOOi",
                              &lib_id, &ctx_obj, &left_obj, &right_obj,
                              &lkeys_obj, &rkeys_obj, &lsuf_obj, &rsuf_obj, &opts_obj, &exec)) {
            return nullptr;
        }
    } else if (nargs == 11) {
        if (!PyArg_ParseTuple(args, "KOOOOOLOOOi",
                              &lib_id, &ctx_obj, &left_obj, &right_obj,
                              &lkeys_obj, &rkeys_obj, &explicit_num_keys,
                              &lsuf_obj, &rsuf_obj, &opts_obj, &exec)) {
            return nullptr;
        }
    } else {
        PyErr_SetString(PyExc_TypeError, "table_join expects 10 or 11 arguments");
        return nullptr;
    }

    uint64_t ctx_h = 0, left_h = 0, right_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(left_obj, &left_h) ||
        !parse_u64_or_zero(right_obj, &right_h)) {
        return nullptr;
    }
    std::vector<int64_t> lkeys, rkeys;
    if (!parse_i64_array_arg(lkeys_obj, lkeys, "left_keys") ||
        !parse_i64_array_arg(rkeys_obj, rkeys, "right_keys")) {
        return nullptr;
    }
    std::string lsuf, rsuf;
    if (!parse_c_string_arg(lsuf_obj, lsuf, "left_suffix") ||
        !parse_c_string_arg(rsuf_obj, rsuf, "right_suffix")) {
        return nullptr;
    }
    ma_join_options opts{};
    if (!copy_struct_arg(opts_obj, opts, "ma_join_options")) return nullptr;

    const int64_t num_keys = (explicit_num_keys >= 0)
                                 ? static_cast<int64_t>(explicit_num_keys)
                                 : static_cast<int64_t>(lkeys.size());
    if (num_keys < 0 || static_cast<size_t>(num_keys) > lkeys.size() ||
        static_cast<size_t>(num_keys) > rkeys.size() || lkeys.size() != rkeys.size()) {
        PyErr_SetString(PyExc_ValueError, "table_join left_keys and right_keys length mismatch");
        return nullptr;
    }

    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_join) return make_result(MA_ENOTSUP, "ma_table_join unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* left = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(left_h));
    const auto* right = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(right_h));
    ma_table* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_table_join(ctx, left, right,
                                  num_keys > 0 ? lkeys.data() : nullptr,
                                  num_keys > 0 ? rkeys.data() : nullptr,
                                  num_keys, lsuf.c_str(), rsuf.c_str(), &opts,
                                  static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_table_join_indexers(PyObject*, PyObject* args) {
    const Py_ssize_t nargs = PyTuple_Size(args);
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* left_obj = nullptr;
    PyObject* right_obj = nullptr;
    PyObject* lkeys_obj = nullptr;
    PyObject* rkeys_obj = nullptr;
    long long explicit_num_keys = -1;
    PyObject* opts_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;

    if (nargs == 8) {
        if (!PyArg_ParseTuple(args, "KOOOOOOi",
                              &lib_id, &ctx_obj, &left_obj, &right_obj,
                              &lkeys_obj, &rkeys_obj, &opts_obj, &exec)) {
            return nullptr;
        }
    } else if (nargs == 9) {
        if (!PyArg_ParseTuple(args, "KOOOOOLOi",
                              &lib_id, &ctx_obj, &left_obj, &right_obj,
                              &lkeys_obj, &rkeys_obj, &explicit_num_keys, &opts_obj, &exec)) {
            return nullptr;
        }
    } else {
        PyErr_SetString(PyExc_TypeError, "table_join_indexers expects 8 or 9 arguments");
        return nullptr;
    }

    uint64_t ctx_h = 0, left_h = 0, right_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(left_obj, &left_h) ||
        !parse_u64_or_zero(right_obj, &right_h)) {
        return nullptr;
    }
    std::vector<int64_t> lkeys, rkeys;
    if (!parse_i64_array_arg(lkeys_obj, lkeys, "left_keys") ||
        !parse_i64_array_arg(rkeys_obj, rkeys, "right_keys")) {
        return nullptr;
    }
    ma_join_options opts{};
    if (!copy_struct_arg(opts_obj, opts, "ma_join_options")) return nullptr;

    const int64_t num_keys = (explicit_num_keys >= 0)
                                 ? static_cast<int64_t>(explicit_num_keys)
                                 : static_cast<int64_t>(lkeys.size());
    if (num_keys < 0 || static_cast<size_t>(num_keys) > lkeys.size() ||
        static_cast<size_t>(num_keys) > rkeys.size() || lkeys.size() != rkeys.size()) {
        PyErr_SetString(PyExc_ValueError, "table_join_indexers left_keys and right_keys length mismatch");
        return nullptr;
    }

    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_join_indexers) return make_result(MA_ENOTSUP, "ma_table_join_indexers unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* left = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(left_h));
    const auto* right = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(right_h));
    ma_join_indexers_result res{};
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_table_join_indexers(ctx, left, right,
                                           num_keys > 0 ? lkeys.data() : nullptr,
                                           num_keys > 0 ? rkeys.data() : nullptr,
                                           num_keys, &opts, static_cast<ma_execution>(exec), &res);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    PyObject* payload = Py_BuildValue("(KKL)",
                                      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.left_indices)),
                                      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.right_indices)),
                                      static_cast<long long>(res.num_rows));
    return make_result(MA_OK, "", payload);
}

PyObject* py_table_join_writable(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* left_obj = nullptr;
    PyObject* right_obj = nullptr;
    PyObject* lkeys_obj = nullptr;
    PyObject* rkeys_obj = nullptr;
    PyObject* lsuf_obj = nullptr;
    PyObject* rsuf_obj = nullptr;
    PyObject* opts_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;
    long long num_leases = 0;
    int want_schema = 0;
    if (!PyArg_ParseTuple(args, "KOOOOOOOOiL|i",
                          &lib_id, &ctx_obj, &left_obj, &right_obj,
                          &lkeys_obj, &rkeys_obj, &lsuf_obj, &rsuf_obj,
                          &opts_obj, &exec, &num_leases, &want_schema)) {
        return nullptr;
    }
    uint64_t ctx_h = 0, left_h = 0, right_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(left_obj, &left_h) ||
        !parse_u64_or_zero(right_obj, &right_h)) {
        return nullptr;
    }
    std::vector<int64_t> lkeys, rkeys;
    if (!parse_i64_array_arg(lkeys_obj, lkeys, "left_keys") ||
        !parse_i64_array_arg(rkeys_obj, rkeys, "right_keys")) {
        return nullptr;
    }
    if (lkeys.size() != rkeys.size() || num_leases < 0) {
        PyErr_SetString(PyExc_ValueError, "invalid table_join_writable key or lease counts");
        return nullptr;
    }
    std::string lsuf, rsuf;
    if (!parse_c_string_arg(lsuf_obj, lsuf, "left_suffix") ||
        !parse_c_string_arg(rsuf_obj, rsuf, "right_suffix")) {
        return nullptr;
    }
    ma_join_options opts{};
    if (!copy_struct_arg(opts_obj, opts, "ma_join_options")) return nullptr;

    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_join_writable) return make_result(MA_ENOTSUP, "ma_table_join_writable unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* left = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(left_h));
    const auto* right = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(right_h));
    const int64_t num_keys = static_cast<int64_t>(lkeys.size());

    OwnedArrowSchema schema;
    std::vector<ma_writable_buffer*> leases(static_cast<size_t>(num_leases), nullptr);
    int64_t out_rows = 0;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_table_join_writable(ctx, left, right,
                                           num_keys > 0 ? lkeys.data() : nullptr,
                                           num_keys > 0 ? rkeys.data() : nullptr,
                                           num_keys, lsuf.c_str(), rsuf.c_str(), &opts,
                                           static_cast<ma_execution>(exec),
                                           want_schema ? schema.ptr : nullptr,
                                           num_leases > 0 ? leases.data() : nullptr,
                                           static_cast<int64_t>(num_leases), &out_rows);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);

    auto release_all_leases = [&]() noexcept {
        if (lib->ma_writable_buffer_release) {
            for (auto* lb : leases) {
                if (lb != nullptr) lib->ma_writable_buffer_release(lb);
            }
        }
    };

    PyObject* s_obj = nullptr;
    if (want_schema) {
        s_obj = PyCapsule_New(schema.ptr, kArrowSchemaCapsuleName, destroy_arrow_schema_capsule);
        if (s_obj == nullptr) {
            release_all_leases();
            return nullptr;
        }
        schema.release();
    } else {
        s_obj = Py_NewRef(Py_None);
    }

    PyObject* lease_tup = PyTuple_New(static_cast<Py_ssize_t>(leases.size()));
    if (lease_tup == nullptr) {
        Py_DECREF(s_obj);
        release_all_leases();
        return nullptr;
    }
    for (size_t i = 0; i < leases.size(); ++i) {
        PyObject* lv = PyLong_FromUnsignedLongLong(reinterpret_cast<uintptr_t>(leases[i]));
        if (lv == nullptr) {
            Py_DECREF(lease_tup);
            Py_DECREF(s_obj);
            release_all_leases();
            return nullptr;
        }
        PyTuple_SetItem(lease_tup, static_cast<Py_ssize_t>(i), lv);
    }

    PyObject* payload = Py_BuildValue("(NNL)", s_obj, lease_tup, static_cast<long long>(out_rows));
    if (payload == nullptr) {
        release_all_leases();
        return nullptr;
    }
    return make_result(MA_OK, "", payload);
}

// --- Factorize & Dictionary Operations ---

PyObject* py_column_factorize(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* col_obj = nullptr;
    PyObject* opts_obj = nullptr;
    int exec = MA_EXECUTION_CPU;
    if (!PyArg_ParseTuple(args, "KOOOi", &lib_id, &ctx_obj, &col_obj, &opts_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0, col_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(col_obj, &col_h)) return nullptr;
    ma_factorize_options opts{};
    const ma_factorize_options* opts_ptr = nullptr;
    if (!copy_optional_struct_arg(opts_obj, opts, opts_ptr, "ma_factorize_options")) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_column_factorize) return make_result(MA_ENOTSUP, "ma_column_factorize unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* col = reinterpret_cast<const ma_column*>(static_cast<uintptr_t>(col_h));
    ma_factorize_result res{};
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_column_factorize(ctx, col, opts_ptr, static_cast<ma_execution>(exec), &res);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    PyObject* payload = Py_BuildValue(
        "(KKKL)",
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.codes)),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.uniques)),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.representatives)),
        static_cast<long long>(res.num_uniques));
    return make_result(MA_OK, "", payload);
}

PyObject* py_chunked_factorize(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* ch_obj = nullptr;
    PyObject* opts_obj = nullptr;
    int exec = MA_EXECUTION_CPU;
    if (!PyArg_ParseTuple(args, "KOOOi", &lib_id, &ctx_obj, &ch_obj, &opts_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0, ch_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(ch_obj, &ch_h)) return nullptr;
    ma_factorize_options opts{};
    const ma_factorize_options* opts_ptr = nullptr;
    if (!copy_optional_struct_arg(opts_obj, opts, opts_ptr, "ma_factorize_options")) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_chunked_factorize) return make_result(MA_ENOTSUP, "ma_chunked_factorize unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* ch = reinterpret_cast<const ma_chunked_column*>(static_cast<uintptr_t>(ch_h));
    ma_factorize_result res{};
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_chunked_factorize(ctx, ch, opts_ptr, static_cast<ma_execution>(exec), &res);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    PyObject* payload = Py_BuildValue(
        "(KKKL)",
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.codes)),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.uniques)),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.representatives)),
        static_cast<long long>(res.num_uniques));
    return make_result(MA_OK, "", payload);
}

PyObject* py_table_factorize(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* tbl_obj = nullptr;
    PyObject* cols_obj = nullptr;
    PyObject* opts_obj = nullptr;
    int exec = MA_EXECUTION_CPU;
    if (!PyArg_ParseTuple(args, "KOOOOi", &lib_id, &ctx_obj, &tbl_obj, &cols_obj, &opts_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0, tbl_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(tbl_obj, &tbl_h)) return nullptr;
    std::vector<int64_t> cols;
    if (!parse_i64_array_arg(cols_obj, cols, "columns")) return nullptr;
    ma_factorize_options opts{};
    const ma_factorize_options* opts_ptr = nullptr;
    if (!copy_optional_struct_arg(opts_obj, opts, opts_ptr, "ma_factorize_options")) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_factorize) return make_result(MA_ENOTSUP, "ma_table_factorize unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* tbl = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(tbl_h));
    ma_table_factorize_result res{};
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_table_factorize(ctx, tbl, cols.empty() ? nullptr : cols.data(),
                                       static_cast<int64_t>(cols.size()), opts_ptr,
                                       static_cast<ma_execution>(exec), &res);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    PyObject* payload = Py_BuildValue(
        "(KKKL)",
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.codes)),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.uniques)),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.representatives)),
        static_cast<long long>(res.num_uniques));
    return make_result(MA_OK, "", payload);
}

PyObject* py_column_dictionary_encode(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* col_obj = nullptr;
    PyObject* opts_obj = nullptr;
    int exec = MA_EXECUTION_CPU;
    if (!PyArg_ParseTuple(args, "KOOOi", &lib_id, &ctx_obj, &col_obj, &opts_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0, col_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(col_obj, &col_h)) return nullptr;
    ma_factorize_options opts{};
    const ma_factorize_options* opts_ptr = nullptr;
    if (!copy_optional_struct_arg(opts_obj, opts, opts_ptr, "ma_factorize_options")) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_column_dictionary_encode) {
        return make_result(MA_ENOTSUP, "ma_column_dictionary_encode unavailable", nullptr);
    }

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* col = reinterpret_cast<const ma_column*>(static_cast<uintptr_t>(col_h));
    ma_column* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_column_dictionary_encode(ctx, col, opts_ptr, static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_chunked_dictionary_encode(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* ch_obj = nullptr;
    PyObject* opts_obj = nullptr;
    int exec = MA_EXECUTION_CPU;
    if (!PyArg_ParseTuple(args, "KOOOi", &lib_id, &ctx_obj, &ch_obj, &opts_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0, ch_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(ch_obj, &ch_h)) return nullptr;
    ma_factorize_options opts{};
    const ma_factorize_options* opts_ptr = nullptr;
    if (!copy_optional_struct_arg(opts_obj, opts, opts_ptr, "ma_factorize_options")) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_chunked_dictionary_encode) {
        return make_result(MA_ENOTSUP, "ma_chunked_dictionary_encode unavailable", nullptr);
    }

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* ch = reinterpret_cast<const ma_chunked_column*>(static_cast<uintptr_t>(ch_h));
    ma_chunked_column* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_chunked_dictionary_encode(ctx, ch, opts_ptr, static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_table_dictionary_encode(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* tbl_obj = nullptr;
    PyObject* cols_obj = nullptr;
    PyObject* opts_obj = nullptr;
    int exec = MA_EXECUTION_CPU;
    if (!PyArg_ParseTuple(args, "KOOOOi", &lib_id, &ctx_obj, &tbl_obj, &cols_obj, &opts_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0, tbl_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(tbl_obj, &tbl_h)) return nullptr;
    std::vector<int64_t> cols;
    if (!parse_i64_array_arg(cols_obj, cols, "columns")) return nullptr;
    ma_factorize_options opts{};
    const ma_factorize_options* opts_ptr = nullptr;
    if (!copy_optional_struct_arg(opts_obj, opts, opts_ptr, "ma_factorize_options")) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_dictionary_encode) {
        return make_result(MA_ENOTSUP, "ma_table_dictionary_encode unavailable", nullptr);
    }

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* tbl = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(tbl_h));
    ma_table* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_table_dictionary_encode(ctx, tbl, cols.empty() ? nullptr : cols.data(),
                                               static_cast<int64_t>(cols.size()), opts_ptr,
                                               static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_column_dictionary_decode(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* col_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOi", &lib_id, &ctx_obj, &col_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0, col_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(col_obj, &col_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_column_dictionary_decode) {
        return make_result(MA_ENOTSUP, "ma_column_dictionary_decode unavailable", nullptr);
    }

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* col = reinterpret_cast<const ma_column*>(static_cast<uintptr_t>(col_h));
    ma_column* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_column_dictionary_decode(ctx, col, static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_chunked_dictionary_decode(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* ch_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOi", &lib_id, &ctx_obj, &ch_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0, ch_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(ch_obj, &ch_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_chunked_dictionary_decode) {
        return make_result(MA_ENOTSUP, "ma_chunked_dictionary_decode unavailable", nullptr);
    }

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* ch = reinterpret_cast<const ma_chunked_column*>(static_cast<uintptr_t>(ch_h));
    ma_chunked_column* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_chunked_dictionary_decode(ctx, ch, static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_table_dictionary_decode(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* tbl_obj = nullptr;
    PyObject* cols_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOOi", &lib_id, &ctx_obj, &tbl_obj, &cols_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0, tbl_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(tbl_obj, &tbl_h)) return nullptr;
    std::vector<int64_t> cols;
    if (!parse_i64_array_arg(cols_obj, cols, "columns")) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_table_dictionary_decode) {
        return make_result(MA_ENOTSUP, "ma_table_dictionary_decode unavailable", nullptr);
    }

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* tbl = reinterpret_cast<const ma_table*>(static_cast<uintptr_t>(tbl_h));
    ma_table* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_table_dictionary_decode(ctx, tbl, cols.empty() ? nullptr : cols.data(),
                                               static_cast<int64_t>(cols.size()),
                                               static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

// --- Raw Runtime Primitives (ma_cpu_*) ---

PyObject* py_cpu_take(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* val_view_obj = nullptr;
    PyObject* idx_view_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOOi", &lib_id, &ctx_obj, &val_view_obj, &idx_view_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    ma_fixed_width_view val_view{};
    ma_fixed_width_view idx_view{};
    if (!copy_struct_arg(val_view_obj, val_view, "values ma_fixed_width_view") ||
        !copy_struct_arg(idx_view_obj, idx_view, "indices ma_fixed_width_view")) {
        return nullptr;
    }
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_cpu_take) return make_result(MA_ENOTSUP, "ma_cpu_take unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    ma_fixed_width_result res{};
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_cpu_take(ctx, &val_view, &idx_view, static_cast<ma_execution>(exec), &res);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    PyObject* payload = Py_BuildValue(
        "(KKKK)",
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.values)),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.validity)),
        static_cast<unsigned long long>(res.length),
        static_cast<unsigned long long>(res.null_count));
    return make_result(MA_OK, "", payload);
}

PyObject* py_cpu_exclusive_scan_u64(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* val_buf_obj = nullptr;
    unsigned long long byte_offset = 0;
    unsigned long long length = 0;
    unsigned int include_total = 0;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOKKIi", &lib_id, &ctx_obj, &val_buf_obj,
                          &byte_offset, &length, &include_total, &exec)) {
        return nullptr;
    }
    uint64_t ctx_h = 0, val_buf_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h) || !parse_u64_or_zero(val_buf_obj, &val_buf_h)) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_cpu_exclusive_scan_u64) {
        return make_result(MA_ENOTSUP, "ma_cpu_exclusive_scan_u64 unavailable", nullptr);
    }

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    const auto* val_buf = reinterpret_cast<const ma_buffer*>(static_cast<uintptr_t>(val_buf_h));
    ma_buffer* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_cpu_exclusive_scan_u64(ctx, val_buf, static_cast<uint64_t>(byte_offset),
                                              static_cast<uint64_t>(length),
                                              static_cast<uint32_t>(include_total),
                                              static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_cpu_sort_pairs(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* keys_view_obj = nullptr;
    PyObject* vals_view_obj = nullptr;
    unsigned int key_bits = 0;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOOIi", &lib_id, &ctx_obj, &keys_view_obj, &vals_view_obj, &key_bits, &exec)) {
        return nullptr;
    }
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    ma_fixed_width_view keys_view{};
    ma_fixed_width_view vals_storage{};
    const ma_fixed_width_view* vals_ptr = nullptr;
    if (!copy_struct_arg(keys_view_obj, keys_view, "keys ma_fixed_width_view") ||
        !copy_optional_struct_arg(vals_view_obj, vals_storage, vals_ptr, "values ma_fixed_width_view")) {
        return nullptr;
    }
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_cpu_sort_pairs) return make_result(MA_ENOTSUP, "ma_cpu_sort_pairs unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    ma_sort_pairs_result res{};
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_cpu_sort_pairs(ctx, &keys_view, vals_ptr, static_cast<uint32_t>(key_bits),
                                      static_cast<ma_execution>(exec), &res);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    PyObject* payload = Py_BuildValue(
        "(KKK)",
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.keys)),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.values)),
        static_cast<unsigned long long>(res.length));
    return make_result(MA_OK, "", payload);
}

PyObject* py_cpu_invert_permutation(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* perm_view_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOi", &lib_id, &ctx_obj, &perm_view_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    ma_fixed_width_view perm_view{};
    if (!copy_struct_arg(perm_view_obj, perm_view, "permutation ma_fixed_width_view")) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_cpu_invert_permutation) {
        return make_result(MA_ENOTSUP, "ma_cpu_invert_permutation unavailable", nullptr);
    }

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    ma_buffer* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_cpu_invert_permutation(ctx, &perm_view, static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_cpu_histogram(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* keys_view_obj = nullptr;
    unsigned long long bins = 0;
    unsigned int count_width = 8;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOKIi", &lib_id, &ctx_obj, &keys_view_obj, &bins, &count_width, &exec)) {
        return nullptr;
    }
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    ma_fixed_width_view keys_view{};
    if (!copy_struct_arg(keys_view_obj, keys_view, "keys ma_fixed_width_view")) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_cpu_histogram) return make_result(MA_ENOTSUP, "ma_cpu_histogram unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    ma_buffer* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_cpu_histogram(ctx, &keys_view, static_cast<uint64_t>(bins),
                                     static_cast<uint32_t>(count_width),
                                     static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_cpu_sort_positions(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* keys_view_obj = nullptr;
    unsigned int key_bits = 0;
    unsigned int order = 0;
    unsigned int position_width = 8;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOIIIi", &lib_id, &ctx_obj, &keys_view_obj,
                          &key_bits, &order, &position_width, &exec)) {
        return nullptr;
    }
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    ma_fixed_width_view keys_view{};
    if (!copy_struct_arg(keys_view_obj, keys_view, "keys ma_fixed_width_view")) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_cpu_sort_positions) return make_result(MA_ENOTSUP, "ma_cpu_sort_positions unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    ma_buffer* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_cpu_sort_positions(ctx, &keys_view, static_cast<uint32_t>(key_bits),
                                          static_cast<uint32_t>(order),
                                          static_cast<uint32_t>(position_width),
                                          static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_cpu_gather(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* val_view_obj = nullptr;
    PyObject* idx_view_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOOi", &lib_id, &ctx_obj, &val_view_obj, &idx_view_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    ma_fixed_width_view val_view{};
    ma_fixed_width_view idx_view{};
    if (!copy_struct_arg(val_view_obj, val_view, "values ma_fixed_width_view") ||
        !copy_struct_arg(idx_view_obj, idx_view, "indices ma_fixed_width_view")) {
        return nullptr;
    }
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_cpu_gather) return make_result(MA_ENOTSUP, "ma_cpu_gather unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    ma_buffer* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_cpu_gather(ctx, &val_view, &idx_view, static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_cpu_symmetrize_coo(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* rows_view_obj = nullptr;
    PyObject* cols_view_obj = nullptr;
    PyObject* vals_view_obj = nullptr;
    unsigned long long vertices = 0;
    unsigned long long max_entries = 0;
    unsigned int id_width = 8;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOOOKKIi", &lib_id, &ctx_obj,
                          &rows_view_obj, &cols_view_obj, &vals_view_obj,
                          &vertices, &max_entries, &id_width, &exec)) {
        return nullptr;
    }
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    ma_fixed_width_view rows_view{};
    ma_fixed_width_view cols_view{};
    ma_fixed_width_view vals_storage{};
    const ma_fixed_width_view* vals_ptr = nullptr;
    if (!copy_struct_arg(rows_view_obj, rows_view, "rows ma_fixed_width_view") ||
        !copy_struct_arg(cols_view_obj, cols_view, "columns ma_fixed_width_view") ||
        !copy_optional_struct_arg(vals_view_obj, vals_storage, vals_ptr, "values ma_fixed_width_view")) {
        return nullptr;
    }
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_cpu_symmetrize_coo) return make_result(MA_ENOTSUP, "ma_cpu_symmetrize_coo unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    ma_coo_result res{};
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_cpu_symmetrize_coo(ctx, &rows_view, &cols_view, vals_ptr,
                                          static_cast<uint64_t>(vertices),
                                          static_cast<uint64_t>(max_entries),
                                          static_cast<uint32_t>(id_width),
                                          static_cast<ma_execution>(exec), &res);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    PyObject* payload = Py_BuildValue(
        "(KKKKK)",
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.rows)),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.columns)),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.values)),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.ids)),
        static_cast<unsigned long long>(res.entries));
    return make_result(MA_OK, "", payload);
}

PyObject* py_cpu_coo_to_csr(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* rows_view_obj = nullptr;
    PyObject* cols_view_obj = nullptr;
    PyObject* vals_view_obj = nullptr;
    PyObject* opts_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOOOOi", &lib_id, &ctx_obj,
                          &rows_view_obj, &cols_view_obj, &vals_view_obj,
                          &opts_obj, &exec)) {
        return nullptr;
    }
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    ma_fixed_width_view rows_view{};
    ma_fixed_width_view cols_view{};
    ma_fixed_width_view vals_storage{};
    const ma_fixed_width_view* vals_ptr = nullptr;
    ma_coo_to_csr_options opts{};
    if (!copy_struct_arg(rows_view_obj, rows_view, "rows ma_fixed_width_view") ||
        !copy_struct_arg(cols_view_obj, cols_view, "columns ma_fixed_width_view") ||
        !copy_optional_struct_arg(vals_view_obj, vals_storage, vals_ptr, "values ma_fixed_width_view") ||
        !copy_struct_arg(opts_obj, opts, "ma_coo_to_csr_options")) {
        return nullptr;
    }
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_cpu_coo_to_csr) return make_result(MA_ENOTSUP, "ma_cpu_coo_to_csr unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    ma_csr_result res{};
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_cpu_coo_to_csr(ctx, &rows_view, &cols_view, vals_ptr, &opts,
                                      static_cast<ma_execution>(exec), &res);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    PyObject* payload = Py_BuildValue(
        "(KKKKK)",
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.offsets)),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.columns)),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.values)),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.positions)),
        static_cast<unsigned long long>(res.entries));
    return make_result(MA_OK, "", payload);
}

PyObject* py_cpu_segment_boundaries(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* keys_view_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOi", &lib_id, &ctx_obj, &keys_view_obj, &exec)) return nullptr;
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    ma_fixed_width_view keys_view{};
    if (!copy_struct_arg(keys_view_obj, keys_view, "keys ma_fixed_width_view")) return nullptr;
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_cpu_segment_boundaries) {
        return make_result(MA_ENOTSUP, "ma_cpu_segment_boundaries unavailable", nullptr);
    }

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    ma_buffer* out = nullptr;
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_cpu_segment_boundaries(ctx, &keys_view, static_cast<ma_execution>(exec), &out);
    });
    return make_handle_result(st, err_buf, out);
}

PyObject* py_cpu_segment_reduce(PyObject*, PyObject* args) {
    unsigned long long lib_id = 0;
    PyObject* ctx_obj = nullptr;
    PyObject* off_view_obj = nullptr;
    PyObject* val_view_obj = nullptr;
    PyObject* opts_obj = nullptr;
    int exec = MA_EXECUTION_AUTO;
    if (!PyArg_ParseTuple(args, "KOOOOi", &lib_id, &ctx_obj,
                          &off_view_obj, &val_view_obj, &opts_obj, &exec)) {
        return nullptr;
    }
    uint64_t ctx_h = 0;
    if (!parse_u64_or_zero(ctx_obj, &ctx_h)) return nullptr;
    ma_fixed_width_view off_view{};
    ma_fixed_width_view val_view{};
    ma_segment_reduce_options opts{};
    if (!copy_struct_arg(off_view_obj, off_view, "offsets ma_fixed_width_view") ||
        !copy_struct_arg(val_view_obj, val_view, "values ma_fixed_width_view") ||
        !copy_struct_arg(opts_obj, opts, "ma_segment_reduce_options")) {
        return nullptr;
    }
    auto lib = lookup_lib(lib_id);
    if (!lib) return nullptr;
    if (!lib->ma_cpu_segment_reduce) return make_result(MA_ENOTSUP, "ma_cpu_segment_reduce unavailable", nullptr);

    auto* ctx = reinterpret_cast<ma_context*>(static_cast<uintptr_t>(ctx_h));
    ma_fixed_width_result res{};
    char err_buf[1024];
    const ma_status st = run_with_ctx(*lib, ctx, err_buf, [&]() {
        return lib->ma_cpu_segment_reduce(ctx, &off_view, &val_view, &opts,
                                          static_cast<ma_execution>(exec), &res);
    });
    if (st != MA_OK) return make_result(st, err_buf, nullptr);
    PyObject* payload = Py_BuildValue(
        "(KKKK)",
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.values)),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res.validity)),
        static_cast<unsigned long long>(res.length),
        static_cast<unsigned long long>(res.null_count));
    return make_result(MA_OK, "", payload);
}

// Exact bit-identical 64-row block pairwise f64 sum for small dense int32 keys
// (cardinality <= 256), mirroring src/runtime/dense_group_float.hpp so H2O Q4
// skips importing an unused 800 MB float64 buffer into Metal storage (H3).
double finish_block_tree_f64(double* sums, uint32_t count) noexcept {
    const uint32_t blocks = count / 64u + (count % 64u != 0u);
    for (uint32_t n = blocks; n > 1u; n = n / 2u + n % 2u) {
        const uint32_t pairs = n / 2u;
        uint32_t i = 0u;
#if defined(__ARM_NEON)
        for (; i + 2u <= pairs; i += 2u) {
            const float64x2_t p0 = vld1q_f64(sums + 2u * i);
            const float64x2_t p1 = vld1q_f64(sums + 2u * i + 2u);
            vst1q_f64(sums + i, vpaddq_f64(p0, p1));
        }
#endif
        for (; i < pairs; ++i) sums[i] = sums[2u * i] + sums[2u * i + 1u];
        if (n % 2u) sums[pairs] = sums[n - 1u];
    }
    return std::isnan(sums[0]) ? std::bit_cast<double>(uint64_t{0x7ff8000000000000ull}) : sums[0];
}

template<class Fn>
void run_parallel_count(size_t count, Fn&& fn) {
    if (count <= 1) {
        if (count == 1) fn(0);
        return;
    }
#ifdef __APPLE__
    struct Ctx {
        Fn* fn;
    } ctx{&fn};
    dispatch_apply_f(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx,
                     [](void* raw, size_t idx) { (*static_cast<Ctx*>(raw)->fn)(idx); });
#else
    for (size_t i = 0; i < count; ++i) fn(i);
#endif
}

PyObject* py_dense_small_f64_sum_exact(PyObject*, PyObject* args) {
    unsigned long long key_addr = 0, val_addr = 0, rows_ull = 0;
    unsigned int max_card = 0;
    if (!PyArg_ParseTuple(args, "KKKI", &key_addr, &val_addr, &rows_ull, &max_card)) return nullptr;
    if (rows_ull == 0 || rows_ull > UINT32_MAX || max_card > 256u ||
        key_addr == 0 || val_addr == 0 || (key_addr % 4ull) != 0 || (val_addr % 8ull) != 0) {
        return Py_BuildValue("(iIy#y#)", static_cast<int>(MA_ENOTSUP), 0u, "", static_cast<Py_ssize_t>(0),
                             "", static_cast<Py_ssize_t>(0));
    }
    const auto* keys = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(key_addr));
    const auto* values = reinterpret_cast<const double*>(static_cast<uintptr_t>(val_addr));
    const uint32_t rows = static_cast<uint32_t>(rows_ull);
    const uint32_t limit = max_card > 0u ? max_card : 256u;

    ma_status status = MA_OK;
    uint32_t eff_card = limit;
    std::vector<double> out_sums;
    std::vector<uint32_t> out_counts;

    Py_BEGIN_ALLOW_THREADS
    try {
    // Fast early reject on leading rows so high-cardinality columns exit in ~50 ns.
    const uint32_t probe_n = std::min<uint32_t>(rows, 256u);
    bool quick_bad = false;
    for (uint32_t i = 0; i < probe_n; ++i) {
        const uint32_t k = static_cast<uint32_t>(keys[i]);
        if (k >= limit) {
            quick_bad = true;
            break;
        }
    }
    if (quick_bad) {
        status = MA_EINVAL;
    } else {
        const uint32_t slices = static_cast<uint32_t>(std::clamp<uint64_t>(rows / 131072u, 1u, 64u));
        const uint32_t rows_per_slice = static_cast<uint32_t>((uint64_t{rows} + slices - 1u) / slices);
        std::vector<uint32_t> slice_counts(static_cast<size_t>(slices) * limit, 0u);
        std::vector<uint32_t> slice_max(slices, 0u);
        std::atomic<bool> bad_key{false};

        run_parallel_count(slices, [&](size_t s_idx) {
            if (bad_key.load(std::memory_order_relaxed)) return;
            const uint64_t lo = uint64_t(rows_per_slice) * s_idx;
            if (lo >= rows) return;
            const uint64_t hi = std::min<uint64_t>(rows, lo + rows_per_slice);
            uint32_t* sc = slice_counts.data() + s_idx * limit;
            uint32_t lmax = 0u;
            for (uint64_t i = lo; i < hi; ++i) {
                const uint32_t k = static_cast<uint32_t>(keys[i]);
                if (k >= limit) {
                    bad_key.store(true, std::memory_order_relaxed);
                    return;
                }
                if (k > lmax) lmax = k;
                ++sc[k];
            }
            slice_max[s_idx] = lmax;
        });

        if (bad_key.load(std::memory_order_relaxed)) {
            status = MA_EINVAL;
        } else {
            if (max_card == 0u) {
                uint32_t gmax = 0u;
                for (uint32_t m : slice_max) {
                    if (m > gmax) gmax = m;
                }
                eff_card = gmax + 1u;
            }
            struct State {
                double acc;
                uint32_t start, next, head_end, head_offset, block_base;
            };
            auto states = std::make_unique_for_overwrite<State[]>(static_cast<size_t>(slices) * eff_card);
            State* const all = states.get();
            out_counts.assign(eff_card, 0u);
            out_sums.assign(eff_card, 0.0);
            uint32_t total_blocks = 0u, total_heads = 0u;
            for (uint32_t k = 0; k < eff_card; ++k) {
                uint32_t start = 0u;
                for (uint32_t s = 0; s < slices; ++s) {
                    State& st = all[size_t(s) * eff_card + k];
                    const uint32_t cnt = slice_counts[size_t(s) * limit + k];
                    const uint32_t head = (start & 63u) ? std::min<uint32_t>(64u - (start & 63u), cnt) : 0u;
                    st.acc = -0.0;
                    st.start = st.next = start;
                    st.head_end = start + head;
                    st.head_offset = total_heads;
                    st.block_base = total_blocks;
                    total_heads += head;
                    start += cnt;
                }
                out_counts[k] = start;
                total_blocks += start / 64u + (start % 64u != 0u);
            }
            auto partial_storage = std::make_unique_for_overwrite<double[]>(std::max<uint32_t>(total_blocks, 1u));
            auto head_storage = std::make_unique_for_overwrite<double[]>(std::max<uint32_t>(total_heads, 1u));
            double* const partials = partial_storage.get();
            double* const heads = head_storage.get();
            std::atomic<bool> input_nan{false};

            run_parallel_count(slices, [&](size_t s_idx) {
                if (input_nan.load(std::memory_order_relaxed)) return;
                const uint64_t lo = uint64_t(rows_per_slice) * s_idx;
                if (lo >= rows) return;
                const uint64_t hi = std::min<uint64_t>(rows, lo + rows_per_slice);
                State* const state = all + s_idx * eff_card;
                for (uint64_t i = lo; i < hi; ++i) {
                    const double val = values[i];
                    if ((std::bit_cast<uint64_t>(val) & 0x7fffffffffffffffull) > 0x7ff0000000000000ull) {
                        input_nan.store(true, std::memory_order_relaxed);
                        return;
                    }
                    State& g = state[static_cast<uint32_t>(keys[i])];
                    const uint32_t pos = g.next++;
                    if (pos < g.head_end) {
                        heads[g.head_offset + (pos - g.start)] = val;
                    } else {
                        const double sum = g.acc + val;
                        if (((pos + 1u) & 63u) == 0u) {
                            partials[g.block_base + (pos >> 6)] = sum;
                            g.acc = -0.0;
                        } else {
                            g.acc = sum;
                        }
                    }
                }
                for (uint32_t k = 0; k < eff_card; ++k) {
                    const State& g = state[k];
                    if (g.next > g.head_end && (g.next & 63u) != 0u) {
                        partials[g.block_base + ((g.next - 1u) >> 6)] = g.acc;
                    }
                }
            });

            if (input_nan.load(std::memory_order_relaxed)) {
                status = MA_ENOTSUP;
            } else {
                run_parallel_count(eff_card, [&](size_t k) {
                    const uint32_t cnt = out_counts[k];
                    if (!cnt) return;
                    double* const sums = partials + all[k].block_base;
                    for (uint32_t s = 0; s < slices; ++s) {
                        const State& st = all[size_t(s) * eff_card + k];
                        if (st.start == st.head_end) continue;
                        double& block = sums[st.start >> 6];
                        for (uint32_t pos = st.start; pos < st.head_end; ++pos) {
                            block += heads[st.head_offset + (pos - st.start)];
                        }
                    }
                    out_sums[k] = finish_block_tree_f64(sums, cnt);
                });
            }
        }
    }
    } catch (const std::bad_alloc&) {
        status = MA_EOOM;
    } catch (...) {
        status = MA_EBACKEND;
    }
    Py_END_ALLOW_THREADS

    if (status != MA_OK) {
        return Py_BuildValue("(iIy#y#)", static_cast<int>(status), 0u, "", static_cast<Py_ssize_t>(0),
                             "", static_cast<Py_ssize_t>(0));
    }
    return Py_BuildValue("(iIy#y#)", static_cast<int>(MA_OK), eff_card,
                         out_sums.empty() ? "" : reinterpret_cast<const char*>(out_sums.data()),
                         static_cast<Py_ssize_t>(out_sums.size() * sizeof(double)),
                         out_counts.empty() ? "" : reinterpret_cast<const char*>(out_counts.data()),
                         static_cast<Py_ssize_t>(out_counts.size() * sizeof(uint32_t)));
}

template <typename CodeT>
ma_status host_group_sum_codes_i32_impl(const CodeT* codes, const int32_t* values, uint32_t rows,
                                        uint32_t card, bool pandas_minus1,
                                        const uint8_t* k_valid, uint64_t k_bit_off,
                                        const uint8_t* v_valid, uint64_t v_bit_off,
                                        std::vector<uint8_t>& out_codes_bytes,
                                        std::vector<int64_t>& out_sums) {
    out_codes_bytes.clear();
    out_sums.clear();
    if (rows == 0u) return MA_OK;

    const unsigned hw = std::clamp<unsigned>(std::thread::hardware_concurrency(), 1u, 16u);
    if (card == 0u) {
        if (!pandas_minus1 && k_valid == nullptr) return MA_EINVAL;
        const uint32_t lanes = rows < 65536u ? 1u
            : static_cast<uint32_t>(std::min<uint64_t>(hw, rows / 65536u));
        const uint32_t chunk = static_cast<uint32_t>((uint64_t{rows} + lanes - 1u) / lanes);
        std::atomic<bool> bad{false};
        run_parallel_count(lanes, [&](size_t l) {
            if (bad.load(std::memory_order_relaxed)) return;
            const uint64_t lo = uint64_t(chunk) * l;
            if (lo >= rows) return;
            const uint64_t hi = std::min<uint64_t>(rows, lo + chunk);
            for (uint64_t i = lo; i < hi; ++i) {
                if (k_valid != nullptr) {
                    const uint64_t kb = k_bit_off + i;
                    if (((k_valid[kb >> 3] >> (kb & 7u)) & 1u) == 0u) continue;
                }
                if (pandas_minus1 && static_cast<int32_t>(codes[i]) == -1) continue;
                bad.store(true, std::memory_order_relaxed);
                return;
            }
        });
        return bad.load(std::memory_order_relaxed) ? MA_EINVAL : MA_OK;
    }

    // Pad each lane's tables to 128-byte Apple Silicon cache-line boundaries to eliminate false sharing.
    const size_t sum_stride = (static_cast<size_t>(card) + 15u) & ~size_t{15u};
    const size_t first_stride = (static_cast<size_t>(card) + 31u) & ~size_t{31u};
    const size_t bytes_per_lane = sum_stride * sizeof(int64_t) + first_stride * sizeof(uint32_t);
    constexpr size_t kMaxScratchBytes = 16u << 20;
    const uint32_t mem_lanes = static_cast<uint32_t>(std::max<size_t>(1u, kMaxScratchBytes / bytes_per_lane));
    uint32_t lanes = 1u;
    if (rows >= 65536u) {
        const uint64_t row_lanes = rows / 65536u;
        lanes = static_cast<uint32_t>(std::min<uint64_t>({hw, mem_lanes, row_lanes}));
        if (lanes == 0u) lanes = 1u;
    }
    const uint32_t chunk = static_cast<uint32_t>((uint64_t{rows} + lanes - 1u) / lanes);

    std::vector<int64_t> all_sums(static_cast<size_t>(lanes) * sum_stride, 0);
    std::vector<uint32_t> all_first(static_cast<size_t>(lanes) * first_stride, UINT32_MAX);
    std::atomic<bool> bad_code{false};

    auto run_lane = [&](size_t l) {
        if (bad_code.load(std::memory_order_relaxed)) return;
        const uint64_t lo = uint64_t(chunk) * l;
        if (lo >= rows) return;
        const uint64_t hi = std::min<uint64_t>(rows, lo + chunk);
        int64_t* const lsums = all_sums.data() + l * sum_stride;
        uint32_t* const lfirst = all_first.data() + l * first_stride;

        if (k_valid == nullptr && v_valid == nullptr) {
            if (pandas_minus1) {
                for (uint64_t i = lo; i < hi; ++i) {
                    // Single local load of codes[i] guards bounds even under concurrent mutation (ADR 0022).
                    const int32_t c = static_cast<int32_t>(codes[i]);
                    const uint32_t uc = static_cast<uint32_t>(c);
                    if (uc >= card) [[unlikely]] {
                        if (c == -1) continue;
                        bad_code.store(true, std::memory_order_relaxed);
                        return;
                    }
                    lsums[uc] += static_cast<int64_t>(values[i]);
                    if (lfirst[uc] == UINT32_MAX) [[unlikely]] {
                        lfirst[uc] = static_cast<uint32_t>(i);
                    }
                }
            } else {
                for (uint64_t i = lo; i < hi; ++i) {
                    const int32_t c = static_cast<int32_t>(codes[i]);
                    const uint32_t uc = static_cast<uint32_t>(c);
                    if (uc >= card) [[unlikely]] {
                        bad_code.store(true, std::memory_order_relaxed);
                        return;
                    }
                    lsums[uc] += static_cast<int64_t>(values[i]);
                    if (lfirst[uc] == UINT32_MAX) [[unlikely]] {
                        lfirst[uc] = static_cast<uint32_t>(i);
                    }
                }
            }
        } else {
            for (uint64_t i = lo; i < hi; ++i) {
                if (k_valid != nullptr) {
                    const uint64_t kb = k_bit_off + i;
                    if (((k_valid[kb >> 3] >> (kb & 7u)) & 1u) == 0u) continue;
                }
                const int32_t c = static_cast<int32_t>(codes[i]);
                const uint32_t uc = static_cast<uint32_t>(c);
                if (uc >= card) [[unlikely]] {
                    if (pandas_minus1 && c == -1) continue;
                    bad_code.store(true, std::memory_order_relaxed);
                    return;
                }
                if (lfirst[uc] == UINT32_MAX) [[unlikely]] {
                    lfirst[uc] = static_cast<uint32_t>(i);
                }
                if (v_valid == nullptr) {
                    lsums[uc] += static_cast<int64_t>(values[i]);
                } else {
                    const uint64_t vb = v_bit_off + i;
                    if (((v_valid[vb >> 3] >> (vb & 7u)) & 1u) != 0u) {
                        lsums[uc] += static_cast<int64_t>(values[i]);
                    }
                }
            }
        }
    };

    if (lanes == 1u) {
        run_lane(0);
    } else {
        run_parallel_count(lanes, [&](size_t l) { run_lane(l); });
    }
    if (bad_code.load(std::memory_order_relaxed)) return MA_EINVAL;

    struct GroupEntry {
        uint32_t first;
        uint32_t code;
        int64_t sum;
    };
    std::vector<GroupEntry> entries;
    entries.reserve(std::min<uint32_t>(card, 1024u));
    for (uint32_t c = 0; c < card; ++c) {
        uint32_t first_seen = UINT32_MAX;
        int64_t total = 0;
        for (uint32_t l = 0; l < lanes; ++l) {
            const uint32_t f = all_first[size_t(l) * first_stride + c];
            if (f != UINT32_MAX) {
                if (first_seen == UINT32_MAX) first_seen = f;
                total += all_sums[size_t(l) * sum_stride + c];
            }
        }
        if (first_seen != UINT32_MAX) {
            entries.push_back({first_seen, c, total});
        }
    }
    std::sort(entries.begin(), entries.end(),
              [](const GroupEntry& a, const GroupEntry& b) { return a.first < b.first; });

    const size_t n_groups = entries.size();
    out_codes_bytes.resize(n_groups * sizeof(CodeT));
    out_sums.resize(n_groups);
    auto* dst_codes = reinterpret_cast<CodeT*>(out_codes_bytes.data());
    for (size_t g = 0; g < n_groups; ++g) {
        dst_codes[g] = static_cast<CodeT>(entries[g].code);
        out_sums[g] = entries[g].sum;
    }
    return MA_OK;
}

// Internal ADR-0022 parallel host single-code group_sum for non-resident mutable
// foreign int8/int16/int32 codes + int32 values (first-observed order).
PyObject* py_host_group_sum_codes_i32(PyObject*, PyObject* args) {
    unsigned long long code_addr = 0, val_addr = 0, rows_ull = 0;
    unsigned int card = 0, code_width = 0;
    int pandas_minus1 = 0;
    unsigned long long k_valid_addr = 0, k_bit_off = 0, v_valid_addr = 0, v_bit_off = 0;
    if (!PyArg_ParseTuple(args, "KKKIIiKKKK",
                          &code_addr, &val_addr, &rows_ull, &card, &code_width,
                          &pandas_minus1, &k_valid_addr, &k_bit_off, &v_valid_addr, &v_bit_off)) {
        return nullptr;
    }
    constexpr unsigned int kMaxCard = 65536u;
    if (rows_ull > UINT32_MAX || card > kMaxCard ||
        (code_width != 1u && code_width != 2u && code_width != 4u)) {
        return Py_BuildValue("(iy#y#)", static_cast<int>(MA_ENOTSUP),
                             "", static_cast<Py_ssize_t>(0), "", static_cast<Py_ssize_t>(0));
    }
    if (rows_ull > 0ull &&
        (code_addr == 0ull || val_addr == 0ull ||
         (code_addr % code_width) != 0ull || (val_addr % 4ull) != 0ull)) {
        return Py_BuildValue("(iy#y#)", static_cast<int>(MA_ENOTSUP),
                             "", static_cast<Py_ssize_t>(0), "", static_cast<Py_ssize_t>(0));
    }

    const auto rows = static_cast<uint32_t>(rows_ull);
    const auto* values = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(val_addr));
    const auto* k_valid = k_valid_addr ? reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(k_valid_addr)) : nullptr;
    const auto* v_valid = v_valid_addr ? reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(v_valid_addr)) : nullptr;
    const bool p_null = pandas_minus1 != 0;

    ma_status status = MA_OK;
    std::vector<uint8_t> out_codes_bytes;
    std::vector<int64_t> out_sums;

    Py_BEGIN_ALLOW_THREADS
    try {
        if (code_width == 1u) {
            status = host_group_sum_codes_i32_impl(
                reinterpret_cast<const int8_t*>(static_cast<uintptr_t>(code_addr)),
                values, rows, card, p_null, k_valid, k_bit_off, v_valid, v_bit_off,
                out_codes_bytes, out_sums);
        } else if (code_width == 2u) {
            status = host_group_sum_codes_i32_impl(
                reinterpret_cast<const int16_t*>(static_cast<uintptr_t>(code_addr)),
                values, rows, card, p_null, k_valid, k_bit_off, v_valid, v_bit_off,
                out_codes_bytes, out_sums);
        } else {
            status = host_group_sum_codes_i32_impl(
                reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(code_addr)),
                values, rows, card, p_null, k_valid, k_bit_off, v_valid, v_bit_off,
                out_codes_bytes, out_sums);
        }
    } catch (const std::bad_alloc&) {
        status = MA_EOOM;
    } catch (...) {
        status = MA_EBACKEND;
    }
    Py_END_ALLOW_THREADS

    if (status != MA_OK) {
        return Py_BuildValue("(iy#y#)", static_cast<int>(status),
                             "", static_cast<Py_ssize_t>(0), "", static_cast<Py_ssize_t>(0));
    }
    return Py_BuildValue("(iy#y#)", static_cast<int>(MA_OK),
                         out_codes_bytes.empty() ? "" : reinterpret_cast<const char*>(out_codes_bytes.data()),
                         static_cast<Py_ssize_t>(out_codes_bytes.size()),
                         out_sums.empty() ? "" : reinterpret_cast<const char*>(out_sums.data()),
                         static_cast<Py_ssize_t>(out_sums.size() * sizeof(int64_t)));
}

// Parallel bit-exact Pandas 3.0.x Kahan summation for float64 / float32 groupby
// sum and mean. Two-pass stable bucket partition across group IDs strictly
// preserves ascending source row order (i = 0 .. N-1) inside every group.
template <typename T>
struct KahanGroupState {
    T sum;
    T comp;
    int64_t nobs;
};

template <typename T>
[[gnu::always_inline]] inline T kahan_canonical_qnan() noexcept {
    if constexpr (sizeof(T) == 8) {
        return std::bit_cast<double>(uint64_t{0x7ff8000000000000ull});
    } else {
        return std::bit_cast<float>(uint32_t{0x7fc00000u});
    }
}

template <typename T>
[[gnu::always_inline]] inline bool kahan_is_finite(T x) noexcept {
    if constexpr (sizeof(T) == 8) {
        return (std::bit_cast<uint64_t>(x) & 0x7fffffffffffffffull) < 0x7ff0000000000000ull;
    } else {
        return (std::bit_cast<uint32_t>(x) & 0x7fffffffu) < 0x7f800000u;
    }
}

// Matches pandas/_libs/groupby.pyx group_sum & group_mean in Pandas 3.0.5:
// - group_sum resets non-finite comp (Inf or NaN) to +0.0.
// - group_mean resets only NaN comp to +0.0 (preserving Inf comp on overflow).
// - skipna=False stops updating once sum is NaN; on NaN input stores canonical
//   qNaN (and zeroes nobs for mean).
template <typename T, bool IsMean, bool SkipNa>
[[gnu::always_inline]] inline void kahan_step(T& sum, T& comp, int64_t& nobs, T val) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if constexpr (SkipNa) {
        if (val != val) return;
    } else {
        if (sum != sum) return;
        if (val != val) {
            sum = kahan_canonical_qnan<T>();
            if constexpr (IsMean) nobs = 0;
            return;
        }
    }
    ++nobs;
    const T y = val - comp;
    const T t = sum + y;
    T c = (t - sum) - y;
    if constexpr (IsMean) {
        if (c != c) c = T(0);
    } else {
        if (!kahan_is_finite(c)) c = T(0);
    }
    comp = c;
    sum = t;
}

template <typename T, bool IsMean>
[[gnu::always_inline]] inline T kahan_finalize(T sum, int64_t nobs, int64_t min_count) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if constexpr (IsMean) {
        return nobs == 0 ? kahan_canonical_qnan<T>() : (sum / static_cast<T>(nobs));
    } else {
        return nobs < min_count ? kahan_canonical_qnan<T>() : sum;
    }
}

template <typename T, typename CodeT, typename LocalCodeT, uint32_t MaxBuckets, bool WriteCodes, bool ContigRow>
void kahan_scatter_lane(const CodeT* codes, const T* col_vals, uint64_t row_stride,
                        uint64_t lo, uint64_t hi, uint32_t ngroups, uint32_t shift,
                        uint32_t local_mask, uint32_t num_buckets,
                        const uint32_t* lane_off, const uint32_t* lane_cnt,
                        T* bvals, LocalCodeT* bcodes, std::atomic<bool>& bad_code) noexcept {
    constexpr uint32_t kBuf = 8u;
    uint32_t dst[MaxBuckets];
    uint32_t stop[MaxBuckets];
    uint8_t fill[MaxBuckets];
    alignas(64) T vbuf[MaxBuckets][kBuf];
    alignas(64) LocalCodeT cbuf[WriteCodes ? MaxBuckets : 1u][kBuf];

    for (uint32_t b = 0; b < num_buckets; ++b) {
        dst[b] = lane_off[b];
        stop[b] = lane_off[b] + lane_cnt[b];
        fill[b] = 0u;
    }

    bool local_bad = false;
    auto flush = [&](uint32_t b, uint32_t cnt) noexcept {
        const uint32_t p = dst[b];
        if (cnt > stop[b] - p) {
            local_bad = true;
            return;
        }
        std::memcpy(bvals + p, vbuf[b], size_t(cnt) * sizeof(T));
        if constexpr (WriteCodes) {
            std::memcpy(bcodes + p, cbuf[b], size_t(cnt) * sizeof(LocalCodeT));
        }
        dst[b] = p + cnt;
    };

    for (uint64_t i = lo; i < hi; ++i) {
        const int64_t raw = static_cast<int64_t>(codes[i]);
        if (raw < 0) continue;
        if (static_cast<uint64_t>(raw) >= ngroups) {
            local_bad = true;
            break;
        }
        const uint32_t code = static_cast<uint32_t>(raw);
        const uint32_t b = shift ? (code >> shift) : code;
        const uint32_t f = fill[b];
        vbuf[b][f] = ContigRow ? col_vals[i] : col_vals[i * row_stride];
        if constexpr (WriteCodes) {
            cbuf[b][f] = static_cast<LocalCodeT>(code & local_mask);
        }
        if (f + 1u == kBuf) {
            flush(b, kBuf);
            if (local_bad) break;
            fill[b] = 0u;
        } else {
            fill[b] = static_cast<uint8_t>(f + 1u);
        }
    }

    if (!local_bad) {
        for (uint32_t b = 0; b < num_buckets; ++b) {
            if (fill[b]) {
                flush(b, fill[b]);
                if (local_bad) break;
            }
            if (dst[b] != stop[b]) {
                local_bad = true;
                break;
            }
        }
    }
    if (local_bad) {
        bad_code.store(true, std::memory_order_relaxed);
    }
}

template <typename T, typename CodeT, uint32_t MaxBuckets, bool IsMean, bool SkipNa>
ma_status kahan_groupby_bucketed(const CodeT* codes, const T* values, T* out,
                                 uint32_t rows, uint32_t ngroups, uint32_t ncols,
                                 uint64_t col_stride, uint64_t row_stride, uint64_t out_col_stride,
                                 uint32_t shift, uint32_t num_buckets, int64_t min_count) {
    static_assert(std::numeric_limits<T>::is_iec559);
    static_assert(std::is_trivially_copyable_v<KahanGroupState<T>>);
    static_assert(std::bit_cast<uint64_t>(0.0) == 0ull);
    static_assert(std::bit_cast<uint32_t>(0.0f) == 0u);

    const T empty_val = (IsMean || min_count > 0) ? kahan_canonical_qnan<T>() : T(0);
    const uint32_t bucket_span = uint32_t{1} << shift;
    const uint32_t local_mask = bucket_span - 1u;

    const unsigned hw = std::thread::hardware_concurrency();
    const uint32_t max_workers = std::clamp<uint32_t>(hw ? hw : 1u, 1u, 32u);
    uint32_t workers = std::min<uint32_t>(max_workers, num_buckets);

    // Cap per-call state pool memory so extreme ngroups fallback cleanly.
    std::unique_ptr<KahanGroupState<T>[]> states_pool;
    if (shift > 0) {
        constexpr uint64_t kMaxStateBytes = 128ull * 1024ull * 1024ull;
        const uint64_t per_worker_bytes = uint64_t(bucket_span) * sizeof(KahanGroupState<T>);
        if (per_worker_bytes > kMaxStateBytes) return MA_ENOTSUP;
        const uint32_t mem_workers = static_cast<uint32_t>(kMaxStateBytes / per_worker_bytes);
        workers = std::max<uint32_t>(1u, std::min<uint32_t>(workers, mem_workers));
        states_pool = std::make_unique_for_overwrite<KahanGroupState<T>[]>(size_t(workers) * bucket_span);
    }

    const uint32_t lanes = (rows >= 1024u)
        ? static_cast<uint32_t>(std::clamp<uint64_t>(uint64_t(rows) / 262144u, 2u, 64u))
        : 1u;
    const uint64_t rows_per_lane = (uint64_t(rows) + lanes - 1u) / lanes;

    std::vector<uint32_t> lane_counts(size_t(lanes) * num_buckets, 0u);
    std::atomic<bool> bad_code{false};

    // Pass 1: parallel per-lane histogram of destination bucket.
    run_parallel_count(lanes, [&](size_t l_idx) noexcept {
        if (bad_code.load(std::memory_order_relaxed)) return;
        const uint64_t lo = rows_per_lane * l_idx;
        if (lo >= rows) return;
        const uint64_t hi = std::min<uint64_t>(rows, lo + rows_per_lane);
        bool local_bad = false;
        uint32_t* dst = lane_counts.data() + l_idx * num_buckets;
        if constexpr (MaxBuckets <= 256u) {
            uint32_t part[4][MaxBuckets] = {};
            uint64_t i = lo;
            for (; i + 4u <= hi; i += 4u) {
                const int64_t c0 = static_cast<int64_t>(codes[i]);
                const int64_t c1 = static_cast<int64_t>(codes[i + 1u]);
                const int64_t c2 = static_cast<int64_t>(codes[i + 2u]);
                const int64_t c3 = static_cast<int64_t>(codes[i + 3u]);
                if (c0 >= 0) {
                    if (static_cast<uint64_t>(c0) >= ngroups) { local_bad = true; break; }
                    ++part[0][shift ? (static_cast<uint32_t>(c0) >> shift) : static_cast<uint32_t>(c0)];
                }
                if (c1 >= 0) {
                    if (static_cast<uint64_t>(c1) >= ngroups) { local_bad = true; break; }
                    ++part[1][shift ? (static_cast<uint32_t>(c1) >> shift) : static_cast<uint32_t>(c1)];
                }
                if (c2 >= 0) {
                    if (static_cast<uint64_t>(c2) >= ngroups) { local_bad = true; break; }
                    ++part[2][shift ? (static_cast<uint32_t>(c2) >> shift) : static_cast<uint32_t>(c2)];
                }
                if (c3 >= 0) {
                    if (static_cast<uint64_t>(c3) >= ngroups) { local_bad = true; break; }
                    ++part[3][shift ? (static_cast<uint32_t>(c3) >> shift) : static_cast<uint32_t>(c3)];
                }
            }
            if (!local_bad) {
                for (; i < hi; ++i) {
                    const int64_t c = static_cast<int64_t>(codes[i]);
                    if (c < 0) continue;
                    if (static_cast<uint64_t>(c) >= ngroups) { local_bad = true; break; }
                    ++part[0][shift ? (static_cast<uint32_t>(c) >> shift) : static_cast<uint32_t>(c)];
                }
            }
            if (!local_bad) {
                for (uint32_t b = 0; b < num_buckets; ++b) {
                    dst[b] = part[0][b] + part[1][b] + part[2][b] + part[3][b];
                }
            }
        } else {
            uint32_t part[2][MaxBuckets] = {};
            uint64_t i = lo;
            for (; i + 2u <= hi; i += 2u) {
                const int64_t c0 = static_cast<int64_t>(codes[i]);
                const int64_t c1 = static_cast<int64_t>(codes[i + 1u]);
                if (c0 >= 0) {
                    if (static_cast<uint64_t>(c0) >= ngroups) { local_bad = true; break; }
                    ++part[0][static_cast<uint32_t>(c0) >> shift];
                }
                if (c1 >= 0) {
                    if (static_cast<uint64_t>(c1) >= ngroups) { local_bad = true; break; }
                    ++part[1][static_cast<uint32_t>(c1) >> shift];
                }
            }
            if (!local_bad && i < hi) {
                const int64_t c = static_cast<int64_t>(codes[i]);
                if (c >= 0) {
                    if (static_cast<uint64_t>(c) >= ngroups) {
                        local_bad = true;
                    } else {
                        ++part[0][static_cast<uint32_t>(c) >> shift];
                    }
                }
            }
            if (!local_bad) {
                for (uint32_t b = 0; b < num_buckets; ++b) {
                    dst[b] = part[0][b] + part[1][b];
                }
            }
        }
        if (local_bad) bad_code.store(true, std::memory_order_relaxed);
    });

    if (bad_code.load(std::memory_order_relaxed)) return MA_EINVAL;

    // Exclusive prefix sum per (bucket, lane) so lane 0 precedes lane 1, ..., preserving row order.
    std::vector<uint32_t> bucket_offsets(size_t(num_buckets) + 1u);
    std::vector<uint32_t> lane_offsets(size_t(lanes) * num_buckets);
    uint32_t total_valid = 0u;
    for (uint32_t b = 0; b < num_buckets; ++b) {
        bucket_offsets[b] = total_valid;
        for (uint32_t l = 0; l < lanes; ++l) {
            const size_t idx = size_t(l) * num_buckets + b;
            lane_offsets[idx] = total_valid;
            total_valid += lane_counts[idx];
        }
    }
    bucket_offsets[num_buckets] = total_valid;

    if (total_valid == 0u) {
        for (uint32_t col = 0; col < ncols; ++col) {
            std::fill_n(out + size_t(col) * out_col_stride, ngroups, empty_val);
        }
        return MA_OK;
    }

    auto bvals_buf = std::make_unique_for_overwrite<T[]>(total_valid);
    T* const bvals = bvals_buf.get();
    const bool use_u16_local = (shift > 0 && bucket_span <= 65536u);
    std::unique_ptr<uint16_t[]> bcodes16_buf;
    std::unique_ptr<uint32_t[]> bcodes32_buf;
    if (shift > 0) {
        if (use_u16_local) {
            bcodes16_buf = std::make_unique_for_overwrite<uint16_t[]>(total_valid);
        } else {
            bcodes32_buf = std::make_unique_for_overwrite<uint32_t[]>(total_valid);
        }
    }
    uint16_t* const bcodes16 = bcodes16_buf.get();
    uint32_t* const bcodes32 = bcodes32_buf.get();
    KahanGroupState<T>* const pool = states_pool.get();
    const uint32_t* const b_off = bucket_offsets.data();
    const bool contig_row = (row_stride == 1u);

    for (uint32_t col = 0; col < ncols; ++col) {
        const T* const col_vals = values + size_t(col) * col_stride;
        T* const out_col = out + size_t(col) * out_col_stride;
        const bool write_codes = (shift > 0 && col == 0);

        // Pass 2: parallel write-combined stable scatter into per-lane bucket slices.
        run_parallel_count(lanes, [&](size_t l_idx) noexcept {
            if (bad_code.load(std::memory_order_relaxed)) return;
            const uint64_t lo = rows_per_lane * l_idx;
            if (lo >= rows) return;
            const uint64_t hi = std::min<uint64_t>(rows, lo + rows_per_lane);
            const uint32_t* loff = lane_offsets.data() + l_idx * num_buckets;
            const uint32_t* lcnt = lane_counts.data() + l_idx * num_buckets;
            if (write_codes) {
                if (use_u16_local) {
                    if (contig_row) {
                        kahan_scatter_lane<T, CodeT, uint16_t, MaxBuckets, true, true>(
                            codes, col_vals, row_stride, lo, hi, ngroups, shift, local_mask,
                            num_buckets, loff, lcnt, bvals, bcodes16, bad_code);
                    } else {
                        kahan_scatter_lane<T, CodeT, uint16_t, MaxBuckets, true, false>(
                            codes, col_vals, row_stride, lo, hi, ngroups, shift, local_mask,
                            num_buckets, loff, lcnt, bvals, bcodes16, bad_code);
                    }
                } else {
                    if (contig_row) {
                        kahan_scatter_lane<T, CodeT, uint32_t, MaxBuckets, true, true>(
                            codes, col_vals, row_stride, lo, hi, ngroups, shift, local_mask,
                            num_buckets, loff, lcnt, bvals, bcodes32, bad_code);
                    } else {
                        kahan_scatter_lane<T, CodeT, uint32_t, MaxBuckets, true, false>(
                            codes, col_vals, row_stride, lo, hi, ngroups, shift, local_mask,
                            num_buckets, loff, lcnt, bvals, bcodes32, bad_code);
                    }
                }
            } else {
                if (contig_row) {
                    kahan_scatter_lane<T, CodeT, uint16_t, MaxBuckets, false, true>(
                        codes, col_vals, row_stride, lo, hi, ngroups, shift, local_mask,
                        num_buckets, loff, lcnt, bvals, nullptr, bad_code);
                } else {
                    kahan_scatter_lane<T, CodeT, uint16_t, MaxBuckets, false, false>(
                        codes, col_vals, row_stride, lo, hi, ngroups, shift, local_mask,
                        num_buckets, loff, lcnt, bvals, nullptr, bad_code);
                }
            }
        });

        if (bad_code.load(std::memory_order_relaxed)) return MA_EINVAL;

        // Pass 3: dynamic work-stealing across 12P+4E cores; each bucket walked in exact ascending row order.
        std::atomic<uint32_t> next_bucket{0u};
        run_parallel_count(workers, [&](size_t w_idx) noexcept {
            if (shift == 0) {
                for (;;) {
                    const uint32_t b = next_bucket.fetch_add(1u, std::memory_order_relaxed);
                    if (b >= num_buckets) break;
                    const uint32_t p_lo = b_off[b];
                    const uint32_t p_hi = b_off[b + 1u];
                    if (p_lo == p_hi) {
                        out_col[b] = empty_val;
                        continue;
                    }
                    T sum = T(0);
                    T comp = T(0);
                    int64_t nobs = 0;
                    for (uint32_t p = p_lo; p < p_hi; ++p) {
                        kahan_step<T, IsMean, SkipNa>(sum, comp, nobs, bvals[p]);
                    }
                    out_col[b] = kahan_finalize<T, IsMean>(sum, nobs, min_count);
                }
                return;
            }
            KahanGroupState<T>* const st = pool + w_idx * bucket_span;
            for (;;) {
                const uint32_t b = next_bucket.fetch_add(1u, std::memory_order_relaxed);
                if (b >= num_buckets) break;
                const uint32_t b_base = b << shift;
                const uint32_t b_len = static_cast<uint32_t>(std::min<uint64_t>(bucket_span, uint64_t(ngroups) - b_base));
                const uint32_t p_lo = b_off[b];
                const uint32_t p_hi = b_off[b + 1u];
                if (p_lo == p_hi) {
                    std::fill_n(out_col + b_base, b_len, empty_val);
                    continue;
                }
                std::memset(st, 0, size_t(b_len) * sizeof(KahanGroupState<T>));
                if (use_u16_local) {
                    for (uint32_t p = p_lo; p < p_hi; ++p) {
                        KahanGroupState<T>& g = st[bcodes16[p]];
                        kahan_step<T, IsMean, SkipNa>(g.sum, g.comp, g.nobs, bvals[p]);
                    }
                } else {
                    for (uint32_t p = p_lo; p < p_hi; ++p) {
                        KahanGroupState<T>& g = st[bcodes32[p]];
                        kahan_step<T, IsMean, SkipNa>(g.sum, g.comp, g.nobs, bvals[p]);
                    }
                }
                for (uint32_t g = 0; g < b_len; ++g) {
                    out_col[b_base + g] = kahan_finalize<T, IsMean>(st[g].sum, st[g].nobs, min_count);
                }
            }
        });
    }
    return MA_OK;
}

template <typename T, typename CodeT, bool IsMean, bool SkipNa>
ma_status kahan_groupby_dispatch_mode(const CodeT* codes, const T* values, T* out,
                                      uint32_t rows, uint32_t ngroups, uint32_t ncols,
                                      uint64_t col_stride, uint64_t row_stride, uint64_t out_col_stride,
                                      int64_t min_count) {
    if (ngroups == 1u) {
        // Single group: Kahan is inherently sequential across rows; parallelize across columns if ncols > 1.
        std::atomic<bool> bad_code{false};
        run_parallel_count(ncols, [&](size_t col) noexcept {
            const T* const col_vals = values + col * col_stride;
            T sum = T(0);
            T comp = T(0);
            int64_t nobs = 0;
            for (uint64_t i = 0; i < rows; ++i) {
                const int64_t raw = static_cast<int64_t>(codes[i]);
                if (raw < 0) continue;
                if (raw != 0) {
                    bad_code.store(true, std::memory_order_relaxed);
                    return;
                }
                const T v = (row_stride == 1u) ? col_vals[i] : col_vals[i * row_stride];
                kahan_step<T, IsMean, SkipNa>(sum, comp, nobs, v);
            }
            out[col * out_col_stride] = kahan_finalize<T, IsMean>(sum, nobs, min_count);
        });
        return bad_code.load(std::memory_order_relaxed) ? MA_EINVAL : MA_OK;
    }
    if (ngroups <= 256u) {
        return kahan_groupby_bucketed<T, CodeT, 256u, IsMean, SkipNa>(
            codes, values, out, rows, ngroups, ncols, col_stride, row_stride, out_col_stride,
            0u, ngroups, min_count);
    }
    const unsigned bits = static_cast<unsigned>(std::bit_width(ngroups - 1u));
    if (ngroups > (1u << 22)) {
        const uint32_t shift = bits - 9u;
        const uint32_t bucket_span = uint32_t{1} << shift;
        const uint32_t num_buckets = static_cast<uint32_t>((uint64_t(ngroups) + bucket_span - 1u) >> shift);
        return kahan_groupby_bucketed<T, CodeT, 512u, IsMean, SkipNa>(
            codes, values, out, rows, ngroups, ncols, col_stride, row_stride, out_col_stride,
            shift, num_buckets, min_count);
    }
    const uint32_t shift = bits - 8u;
    const uint32_t bucket_span = uint32_t{1} << shift;
    const uint32_t num_buckets = static_cast<uint32_t>((uint64_t(ngroups) + bucket_span - 1u) >> shift);
    return kahan_groupby_bucketed<T, CodeT, 256u, IsMean, SkipNa>(
        codes, values, out, rows, ngroups, ncols, col_stride, row_stride, out_col_stride,
        shift, num_buckets, min_count);
}

template <typename T, typename CodeT>
ma_status kahan_groupby_dispatch_flags(const CodeT* codes, const T* values, T* out,
                                       uint32_t rows, uint32_t ngroups, uint32_t ncols,
                                       uint64_t col_stride, uint64_t row_stride, uint64_t out_col_stride,
                                       bool is_mean, bool skipna, int64_t min_count) {
    if (is_mean) {
        if (skipna) {
            return kahan_groupby_dispatch_mode<T, CodeT, true, true>(
                codes, values, out, rows, ngroups, ncols, col_stride, row_stride, out_col_stride, min_count);
        }
        return kahan_groupby_dispatch_mode<T, CodeT, true, false>(
            codes, values, out, rows, ngroups, ncols, col_stride, row_stride, out_col_stride, min_count);
    }
    if (skipna) {
        return kahan_groupby_dispatch_mode<T, CodeT, false, true>(
            codes, values, out, rows, ngroups, ncols, col_stride, row_stride, out_col_stride, min_count);
    }
    return kahan_groupby_dispatch_mode<T, CodeT, false, false>(
        codes, values, out, rows, ngroups, ncols, col_stride, row_stride, out_col_stride, min_count);
}

bool ranges_overlap(uint64_t a_start, uint64_t a_bytes, uint64_t b_start, uint64_t b_bytes) noexcept {
    if (a_bytes == 0 || b_bytes == 0) return false;
    if (a_start > UINT64_MAX - a_bytes || b_start > UINT64_MAX - b_bytes) return true;
    const uint64_t a_end = a_start + a_bytes;
    const uint64_t b_end = b_start + b_bytes;
    return a_start < b_end && b_start < a_end;
}

PyObject* py_pandas_groupby_kahan_exact(PyObject*, PyObject* args) {
    unsigned long long codes_addr = 0, val_addr = 0, out_addr = 0;
    unsigned long long rows_ull = 0, ngroups_ull = 0;
    unsigned long long col_stride = 0, row_stride = 0, out_col_stride = 0;
    unsigned int ncols = 0;
    int code_width = 0, is_float32 = 0, is_mean = 0, skipna = 1;
    long long min_count = -1;
    if (!PyArg_ParseTuple(args, "KiKKKKIKKKiiiL",
                          &codes_addr, &code_width, &val_addr, &out_addr,
                          &rows_ull, &ngroups_ull, &ncols,
                          &col_stride, &row_stride, &out_col_stride,
                          &is_float32, &is_mean, &skipna, &min_count)) {
        return nullptr;
    }
    if ((code_width != 4 && code_width != 8) ||
        (is_float32 != 0 && is_float32 != 1) ||
        (is_mean != 0 && is_mean != 1) ||
        (skipna != 0 && skipna != 1) ||
        codes_addr == 0 || val_addr == 0 || out_addr == 0) {
        return PyLong_FromLong(static_cast<long>(MA_EINVAL));
    }
    if (rows_ull == 0 || rows_ull > UINT32_MAX ||
        ngroups_ull == 0 || ngroups_ull > static_cast<unsigned long long>(INT32_MAX) ||
        ncols == 0 || ncols > 64u) {
        return PyLong_FromLong(static_cast<long>(MA_ENOTSUP));
    }
    const uint64_t elem_size = is_float32 ? 4ull : 8ull;
    if ((codes_addr % static_cast<uint64_t>(code_width)) != 0 ||
        (val_addr % elem_size) != 0 ||
        (out_addr % elem_size) != 0) {
        return PyLong_FromLong(static_cast<long>(MA_ENOTSUP));
    }
    if (row_stride == 0 || (ncols > 1u && (col_stride == 0 || out_col_stride < ngroups_ull))) {
        return PyLong_FromLong(static_cast<long>(MA_EINVAL));
    }
    // Overflow-safe span calculation and alias checks against out buffer.
    const uint64_t codes_bytes = rows_ull * static_cast<uint64_t>(code_width);
    if (ncols > 1u && out_col_stride > (UINT64_MAX - ngroups_ull) / uint64_t(ncols - 1u)) {
        return PyLong_FromLong(static_cast<long>(MA_EOVERFLOW));
    }
    const uint64_t out_span_elems = (ncols > 1u)
        ? (uint64_t(ncols - 1u) * out_col_stride + ngroups_ull)
        : ngroups_ull;
    if (out_span_elems > UINT64_MAX / elem_size) {
        return PyLong_FromLong(static_cast<long>(MA_EOVERFLOW));
    }
    if ((rows_ull > 1u && row_stride > UINT64_MAX / (rows_ull - 1u)) ||
        (ncols > 1u && col_stride > UINT64_MAX / uint64_t(ncols - 1u))) {
        return PyLong_FromLong(static_cast<long>(MA_EOVERFLOW));
    }
    const uint64_t row_span = (rows_ull - 1u) * row_stride;
    const uint64_t col_span = uint64_t(ncols - 1u) * col_stride;
    if (row_span > UINT64_MAX - col_span || row_span + col_span > UINT64_MAX - 1u) {
        return PyLong_FromLong(static_cast<long>(MA_EOVERFLOW));
    }
    const uint64_t val_span_elems = row_span + col_span + 1u;
    if (val_span_elems > UINT64_MAX / elem_size) {
        return PyLong_FromLong(static_cast<long>(MA_EOVERFLOW));
    }
    const uint64_t out_bytes = out_span_elems * elem_size;
    const uint64_t val_bytes = val_span_elems * elem_size;
    if (ranges_overlap(out_addr, out_bytes, codes_addr, codes_bytes) ||
        ranges_overlap(out_addr, out_bytes, val_addr, val_bytes)) {
        return PyLong_FromLong(static_cast<long>(MA_EINVAL));
    }

    const uint32_t rows = static_cast<uint32_t>(rows_ull);
    const uint32_t ngroups = static_cast<uint32_t>(ngroups_ull);
    ma_status status = MA_OK;

    Py_BEGIN_ALLOW_THREADS
    try {
        if (is_float32) {
            const auto* vals = reinterpret_cast<const float*>(static_cast<uintptr_t>(val_addr));
            auto* out_ptr = reinterpret_cast<float*>(static_cast<uintptr_t>(out_addr));
            if (code_width == 8) {
                const auto* codes = reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(codes_addr));
                status = kahan_groupby_dispatch_flags<float, int64_t>(
                    codes, vals, out_ptr, rows, ngroups, ncols,
                    col_stride, row_stride, out_col_stride,
                    is_mean != 0, skipna != 0, static_cast<int64_t>(min_count));
            } else {
                const auto* codes = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(codes_addr));
                status = kahan_groupby_dispatch_flags<float, int32_t>(
                    codes, vals, out_ptr, rows, ngroups, ncols,
                    col_stride, row_stride, out_col_stride,
                    is_mean != 0, skipna != 0, static_cast<int64_t>(min_count));
            }
        } else {
            const auto* vals = reinterpret_cast<const double*>(static_cast<uintptr_t>(val_addr));
            auto* out_ptr = reinterpret_cast<double*>(static_cast<uintptr_t>(out_addr));
            if (code_width == 8) {
                const auto* codes = reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(codes_addr));
                status = kahan_groupby_dispatch_flags<double, int64_t>(
                    codes, vals, out_ptr, rows, ngroups, ncols,
                    col_stride, row_stride, out_col_stride,
                    is_mean != 0, skipna != 0, static_cast<int64_t>(min_count));
            } else {
                const auto* codes = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(codes_addr));
                status = kahan_groupby_dispatch_flags<double, int32_t>(
                    codes, vals, out_ptr, rows, ngroups, ncols,
                    col_stride, row_stride, out_col_stride,
                    is_mean != 0, skipna != 0, static_cast<int64_t>(min_count));
            }
        }
    } catch (const std::bad_alloc&) {
        status = MA_EOOM;
    } catch (...) {
        status = MA_EBACKEND;
    }
    Py_END_ALLOW_THREADS

    return PyLong_FromLong(static_cast<long>(status));
}

PyMethodDef g_methods[] = {
    {"bind_library", py_bind_library, METH_VARARGS, "Bind libmetalarrow.dylib via dlopen/dlsym."},
    {"cpu_brand_string", py_cpu_brand_string, METH_NOARGS, "Query Apple Silicon CPU brand string via sysctlbyname."},

    // Handle management & metadata
    {"retain_handle", py_retain_handle, METH_VARARGS, "Retain a native handle."},
    {"release_handle", py_release_handle, METH_VARARGS, "Release a native handle without holding the GIL."},
    {"context_memory_info", py_context_memory_info, METH_VARARGS, "Query ma_context_memory_info."},
    {"context_execution_info", py_context_execution_info, METH_VARARGS, "Query ma_context_execution_info."},
    {"context_cache_limit", py_context_cache_limit, METH_VARARGS, "Query ma_context_cache_limit."},
    {"context_set_cache_limit", py_context_set_cache_limit, METH_VARARGS, "Call ma_context_set_cache_limit."},
    {"context_trim", py_context_trim, METH_VARARGS, "Call ma_context_trim."},
    {"column_info", py_column_info, METH_VARARGS, "Query ma_column_get_info."},
    {"chunked_info", py_chunked_info, METH_VARARGS, "Query ma_chunked_get_info."},
    {"table_info", py_table_info, METH_VARARGS, "Query ma_table_get_info."},
    {"table_get_column", py_table_get_column, METH_VARARGS, "Call ma_table_get_column."},
    {"chunked_get_chunk", py_chunked_get_chunk, METH_VARARGS, "Call ma_chunked_get_chunk."},
    {"chunked_chunk_offset", py_chunked_chunk_offset, METH_VARARGS, "Call ma_chunked_chunk_offset."},
    {"table_get_range", py_table_get_range, METH_VARARGS, "Call ma_table_get_range."},
    {"chunked_create", py_chunked_create, METH_VARARGS, "Call ma_chunked_create."},
    {"table_create", py_table_create, METH_VARARGS, "Call ma_table_create."},

    // Arrow C Data / Stream / Device capsules
    {"import_column_capsules", py_import_column_capsules, METH_VARARGS, "Import ArrowSchema + ArrowArray capsules."},
    {"import_column_capsules_with_copied", py_import_column_capsules_with_copied, METH_VARARGS,
     "Import ArrowSchema + ArrowArray capsules and return (col_h, copied_bytes)."},
    {"import_chunked_stream_capsule", py_import_chunked_stream_capsule, METH_VARARGS,
     "Import ArrowArrayStream capsule into ma_chunked_column."},
    {"import_chunked_stream_with_copied", py_import_chunked_stream_with_copied, METH_VARARGS,
     "Import ArrowArrayStream capsule into (ch_h, copied_bytes)."},
    {"import_table_stream_capsule", py_import_table_stream_capsule, METH_VARARGS,
     "Import ArrowArrayStream capsule into ma_table."},
    {"export_column_schema_capsule", py_export_column_schema_capsule, METH_VARARGS,
     "Export ma_column schema as arrow_schema PyCapsule."},
    {"export_column_array_capsules", py_export_column_array_capsules, METH_VARARGS,
     "Export ma_column as (arrow_schema, arrow_array) PyCapsules."},
    {"export_column_device_capsules", py_export_column_device_capsules, METH_VARARGS,
     "Export ma_column as (arrow_schema, arrow_device_array) PyCapsules."},
    {"export_chunked_schema_capsule", py_export_chunked_schema_capsule, METH_VARARGS,
     "Export ma_chunked_column schema as arrow_schema PyCapsule."},
    {"export_chunked_stream_capsule", py_export_chunked_stream_capsule, METH_VARARGS,
     "Export ma_chunked_column as arrow_array_stream PyCapsule."},
    {"export_table_schema_capsule", py_export_table_schema_capsule, METH_VARARGS,
     "Export ma_table schema as arrow_schema PyCapsule."},
    {"export_table_stream_capsule", py_export_table_stream_capsule, METH_VARARGS,
     "Export ma_table as arrow_array_stream PyCapsule."},

    // DLPack & Buffer inspection
    {"export_column_dlpack", py_export_column_dlpack, METH_VARARGS,
     "Export ma_column values buffer as DLPack v0.8 or v1.0 PyCapsule."},
    {"column_buffer_info", py_column_buffer_info, METH_VARARGS,
     "Inspect native values buffer residency of an ma_column."},
    {"buffer_zeros", py_buffer_zeros, METH_VARARGS, "Call ma_buffer_zeros."},
    {"buffer_copy_from_host", py_buffer_copy_from_host, METH_VARARGS, "Call ma_buffer_copy_from_host."},
    {"buffer_data", py_buffer_data, METH_VARARGS, "Call ma_buffer_data."},
    {"buffer_copy_to_host", py_buffer_copy_to_host, METH_VARARGS, "Synchronize ma_buffer and copy to host."},
    {"writable_buffer_data", py_writable_buffer_data, METH_VARARGS, "Call ma_writable_buffer_data."},

    // Columnar & Table operations
    {"chunked_combine", py_chunked_combine, METH_VARARGS, "Call ma_chunked_combine."},
    {"table_combine", py_table_combine, METH_VARARGS, "Call ma_table_combine."},
    {"column_take", py_column_take, METH_VARARGS, "Call ma_column_take."},
    {"column_filter", py_column_filter, METH_VARARGS, "Call ma_column_filter."},
    {"column_sort_indices", py_column_sort_indices, METH_VARARGS, "Call ma_column_sort_indices."},
    {"column_invert_permutation", py_column_invert_permutation, METH_VARARGS, "Call ma_column_invert_permutation."},
    {"chunked_invert_permutation", py_chunked_invert_permutation, METH_VARARGS, "Call ma_chunked_invert_permutation."},
    {"chunked_take", py_chunked_take, METH_VARARGS, "Call ma_chunked_take."},
    {"chunked_filter", py_chunked_filter, METH_VARARGS, "Call ma_chunked_filter."},
    {"chunked_filter_count", py_chunked_filter_count, METH_VARARGS, "Call ma_chunked_filter_count."},
    {"chunked_count_where", py_chunked_count_where, METH_VARARGS, "Call ma_chunked_count_where."},
    {"chunked_sort_indices", py_chunked_sort_indices, METH_VARARGS, "Call ma_chunked_sort_indices."},
    {"table_take", py_table_take, METH_VARARGS, "Call ma_table_take."},
    {"table_filter", py_table_filter, METH_VARARGS, "Call ma_table_filter."},
    {"table_filter_where", py_table_filter_where, METH_VARARGS, "Call ma_table_filter_where."},
    {"table_sort_indices", py_table_sort_indices, METH_VARARGS, "Call ma_table_sort_indices."},
    {"table_project", py_table_project, METH_VARARGS, "Call ma_table_project."},
    {"table_filter_expr", py_table_filter_expr, METH_VARARGS, "Call ma_table_filter_expr."},
    {"table_count_expr", py_table_count_expr, METH_VARARGS, "Call ma_table_count_expr."},
    {"table_top_k", py_table_top_k, METH_VARARGS, "Call ma_table_top_k."},
    {"table_group_aggregate", py_table_group_aggregate, METH_VARARGS, "Call ma_table_group_aggregate."},
    {"dense_small_f64_sum_exact", py_dense_small_f64_sum_exact, METH_VARARGS,
     "Exact 64-row block pairwise f64 sum for small dense int32 keys (cardinality <= 256)."},
    {"host_group_sum_codes_i32", py_host_group_sum_codes_i32, METH_VARARGS,
     "Internal ADR-0022 parallel host single-code group_sum for int8/int16/int32 codes + int32 values."},
    {"pandas_groupby_kahan_exact", py_pandas_groupby_kahan_exact, METH_VARARGS,
     "Parallel bit-exact Pandas 3.0.x Kahan sum/mean for float64/float32 groupby."},
    {"table_join", py_table_join, METH_VARARGS, "Call ma_table_join."},
    {"table_join_indexers", py_table_join_indexers, METH_VARARGS, "Call ma_table_join_indexers."},
    {"table_join_writable", py_table_join_writable, METH_VARARGS, "Call ma_table_join_writable."},

    // Factorize & Dictionary operations
    {"column_factorize", py_column_factorize, METH_VARARGS, "Call ma_column_factorize."},
    {"chunked_factorize", py_chunked_factorize, METH_VARARGS, "Call ma_chunked_factorize."},
    {"table_factorize", py_table_factorize, METH_VARARGS, "Call ma_table_factorize."},
    {"column_dictionary_encode", py_column_dictionary_encode, METH_VARARGS, "Call ma_column_dictionary_encode."},
    {"chunked_dictionary_encode", py_chunked_dictionary_encode, METH_VARARGS, "Call ma_chunked_dictionary_encode."},
    {"table_dictionary_encode", py_table_dictionary_encode, METH_VARARGS, "Call ma_table_dictionary_encode."},
    {"column_dictionary_decode", py_column_dictionary_decode, METH_VARARGS, "Call ma_column_dictionary_decode."},
    {"chunked_dictionary_decode", py_chunked_dictionary_decode, METH_VARARGS, "Call ma_chunked_dictionary_decode."},
    {"table_dictionary_decode", py_table_dictionary_decode, METH_VARARGS, "Call ma_table_dictionary_decode."},

    // Raw primitives
    {"cpu_take", py_cpu_take, METH_VARARGS, "Call ma_cpu_take."},
    {"cpu_exclusive_scan_u64", py_cpu_exclusive_scan_u64, METH_VARARGS, "Call ma_cpu_exclusive_scan_u64."},
    {"cpu_sort_pairs", py_cpu_sort_pairs, METH_VARARGS, "Call ma_cpu_sort_pairs."},
    {"cpu_invert_permutation", py_cpu_invert_permutation, METH_VARARGS, "Call ma_cpu_invert_permutation."},
    {"cpu_histogram", py_cpu_histogram, METH_VARARGS, "Call ma_cpu_histogram."},
    {"cpu_sort_positions", py_cpu_sort_positions, METH_VARARGS, "Call ma_cpu_sort_positions."},
    {"cpu_gather", py_cpu_gather, METH_VARARGS, "Call ma_cpu_gather."},
    {"cpu_symmetrize_coo", py_cpu_symmetrize_coo, METH_VARARGS, "Call ma_cpu_symmetrize_coo."},
    {"cpu_coo_to_csr", py_cpu_coo_to_csr, METH_VARARGS, "Call ma_cpu_coo_to_csr."},
    {"cpu_segment_boundaries", py_cpu_segment_boundaries, METH_VARARGS, "Call ma_cpu_segment_boundaries."},
    {"cpu_segment_reduce", py_cpu_segment_reduce, METH_VARARGS, "Call ma_cpu_segment_reduce."},
    {nullptr, nullptr, 0, nullptr}
};

PyModuleDef g_module_def = {
    PyModuleDef_HEAD_INIT,
    "_ma_native",
    "Python 3.11+ Stable ABI (abi3) GIL-releasing bridge for libmetalarrow.",
    -1,
    g_methods,
    nullptr,
    nullptr,
    nullptr,
    nullptr
};

} // namespace

PyMODINIT_FUNC PyInit__ma_native(void) {
    PyObject* m = PyModule_Create(&g_module_def);
    if (m == nullptr) return nullptr;
    if (PyModule_AddIntConstant(m, "HANDLE_CONTEXT", kHandleContext) < 0 ||
        PyModule_AddIntConstant(m, "HANDLE_BUFFER", kHandleBuffer) < 0 ||
        PyModule_AddIntConstant(m, "HANDLE_COLUMN", kHandleColumn) < 0 ||
        PyModule_AddIntConstant(m, "HANDLE_CHUNKED", kHandleChunked) < 0 ||
        PyModule_AddIntConstant(m, "HANDLE_TABLE", kHandleTable) < 0 ||
        PyModule_AddIntConstant(m, "HANDLE_WRITABLE_BUFFER", kHandleWritableBuffer) < 0 ||
        PyModule_AddIntConstant(m, "DL_CPU", kDLCPU) < 0 ||
        PyModule_AddIntConstant(m, "DL_METAL", kDLMetal) < 0) {
        Py_DECREF(m);
        return nullptr;
    }
    return m;
}
