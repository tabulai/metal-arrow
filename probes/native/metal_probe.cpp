// S0 experimental producer. No dependency on libarrow or the MLX C++ ABI.
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <arrow/c/dlpack_abi.h> // DLPack declarations only, from the pinned probe environment.
#include "ma.h"
#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace nb = nanobind;
using Clock = std::chrono::steady_clock;
static std::atomic<int64_t> live_buffers{0}, live_exports{0}, deleted_exports{0};
static std::atomic<int64_t> live_view_owners{0}, deleted_view_owners{0};
static std::atomic<uint64_t> next_allocation_id{1};
static MTL::Device* device() {
    static NS::SharedPtr<MTL::Device> d = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    if (!d) throw std::runtime_error("Metal device unavailable");
    return d.get();
}
struct Pool {
    NS::AutoreleasePool* p = NS::AutoreleasePool::alloc()->init();
    ~Pool() { p->release(); }
};
template<class T> static T* required(T* object, const char* what) {
    if (!object) throw std::runtime_error(what);
    return object;
}
static bool single_region(const void* pointer, size_t length) {
    mach_vm_address_t start = reinterpret_cast<uintptr_t>(pointer), address = start;
    mach_vm_size_t region_size = 0;
    vm_region_basic_info_data_64_t info{};
    mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t object = MACH_PORT_NULL;
    auto kr = mach_vm_region(mach_task_self(), &address, &region_size,
        VM_REGION_BASIC_INFO_64, reinterpret_cast<vm_region_info_t>(&info), &count, &object);
    if (object != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), object);
    return kr == KERN_SUCCESS && address <= start && start - address <= region_size &&
        length <= region_size - (start - address) && (info.protection & VM_PROT_READ);
}
struct Buffer {
    MTL::Buffer* metal = nullptr;
    size_t length = 0, capacity = 0;
    bool wrapped = false;
    uint64_t allocation_id = next_allocation_id.fetch_add(1);
    Buffer(size_t bytes, const std::string& mode) : length(bytes) {
        Pool pool;
        if (!bytes || bytes > (64u << 20)) throw std::invalid_argument("S0 buffer limit: 1..64 MiB");
        auto* d = device(); // Resolve before acquiring mmap ownership.
        if (mode == "owned") {
            capacity = bytes;
            metal = d->newBuffer(bytes, MTL::ResourceStorageModeShared);
        } else if (mode == "mmap") {
            const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
            capacity = (bytes + page - 1) / page * page;
            void* p = mmap(nullptr, capacity, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (p == MAP_FAILED) throw std::runtime_error("mmap failed");
            if (!single_region(p, capacity)) {
                munmap(p, capacity);
                throw std::runtime_error("Owned mmap crosses a VM region; wrapping rejected");
            }
            metal = d->newBuffer(p, capacity, MTL::ResourceStorageModeShared,
                ^(void* base, NS::UInteger size) { munmap(base, size); });
            if (!metal) munmap(p, capacity);
            wrapped = true;
        } else {
            throw std::invalid_argument("mode must be owned or mmap");
        }
        if (!metal) throw std::runtime_error("Metal allocation/wrap failed");
        ++live_buffers;
    }
    ~Buffer() { metal->release(); --live_buffers; }
    uintptr_t address() const { return reinterpret_cast<uintptr_t>(metal->contents()); }
    uintptr_t handle() const { return reinterpret_cast<uintptr_t>(metal); }
};
// Native ownership independent of a Python object and independent of its GIL.
// A descriptor can be copied while the caller's stack storage/producer expires.
struct ViewOwner {
    std::atomic<uint64_t> references{1};
    MTL::Buffer* metal;
    explicit ViewOwner(MTL::Buffer* value) : metal(value) {
        metal->retain();
        ++live_view_owners;
    }
    ~ViewOwner() {
        metal->release();
        --live_view_owners;
        ++deleted_view_owners;
    }
};
static void retain_view(void* context) {
    static_cast<ViewOwner*>(context)->references.fetch_add(1, std::memory_order_relaxed);
}
static void release_view(void* context) {
    auto* owner = static_cast<ViewOwner*>(context);
    if (owner->references.fetch_sub(1, std::memory_order_acq_rel) == 1) delete owner;
}
struct BufferView {
    ma_buffer_view descriptor{};
    BufferView(const Buffer& buffer, uint64_t offset, uint64_t length, uint64_t alignment) {
        uint64_t end;
        if (ma_checked_add(offset, length, &end) != MA_OK || end > buffer.length)
            throw std::invalid_argument("view exceeds the producer's logical buffer");
        auto owner = std::make_unique<ViewOwner>(buffer.metal);
        descriptor.struct_size = sizeof(descriptor);
        descriptor.abi_version = MA_BUFFER_ABI_VERSION;
        descriptor.kind = MA_BUFFER_METAL;
        descriptor.flags = MA_BUFFER_HOST_READABLE | MA_BUFFER_IMMUTABLE | MA_BUFFER_PRODUCER_COMPLETE;
        descriptor.allocation_id = buffer.allocation_id;
        descriptor.device_id = device()->registryID();
        descriptor.host_base = buffer.metal->contents();
        descriptor.metal_buffer = buffer.metal;
        descriptor.byte_offset = offset; descriptor.byte_length = length;
        descriptor.capacity = buffer.capacity;
        descriptor.owner = owner.get(); descriptor.retain = retain_view; descriptor.release = release_view;
        const auto status = ma_buffer_validate(&descriptor, alignment);
        if (status != MA_OK) throw std::invalid_argument("ma_buffer_validate rejected the view");
        owner.release();
    }
    BufferView(const BufferView& other) : descriptor(other.descriptor) {
        descriptor.retain(descriptor.owner);
    }
    BufferView& operator=(const BufferView&) = delete;
    ~BufferView() { descriptor.release(descriptor.owner); }
    uintptr_t address() const {
        return reinterpret_cast<uintptr_t>(descriptor.host_base) + descriptor.byte_offset;
    }
    nb::dict info() const {
        nb::dict result;
        result["abi_version"] = descriptor.abi_version;
        result["struct_size"] = descriptor.struct_size;
        result["status"] = static_cast<int>(ma_buffer_validate(&descriptor, 1));
        result["allocation_id"] = descriptor.allocation_id;
        result["device_id"] = descriptor.device_id;
        result["byte_offset"] = descriptor.byte_offset;
        result["byte_length"] = descriptor.byte_length;
        result["capacity"] = descriptor.capacity;
        result["owner_refs"] = static_cast<ViewOwner*>(descriptor.owner)->references.load();
        result["producer_complete"] = true;
        result["native_owner_gil_independent"] = true;
        return result;
    }
};
struct Export {
    DLManagedTensor tensor{};
    std::shared_ptr<Buffer> owner;
    std::vector<int64_t> shape, strides;
};
static void delete_export(DLManagedTensor* t) {
    auto* e = static_cast<Export*>(t->manager_ctx);
    --live_exports;
    ++deleted_exports;
    delete e;
}
static nb::object capsule(std::shared_ptr<Buffer> buffer, uint8_t code, uint8_t bits,
                          uint64_t offset, const std::vector<int64_t>& shape,
                          const std::vector<int64_t>& strides) {
    if (!bits || bits % 8 || shape.size() > 16 ||
        (!strides.empty() && strides.size() != shape.size()))
        throw std::invalid_argument("invalid tensor layout");
    __int128 lo = offset, hi = offset, elements = 1;
    int64_t contiguous = 1;
    bool empty = false;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
        if (shape[i] < 0 || shape[i] > INT32_MAX) throw std::invalid_argument("shape exceeds S0/MLX limit");
        empty |= shape[i] == 0;
        elements *= shape[i];
        if (elements > INT64_MAX) throw std::overflow_error("shape product overflow");
        const int64_t stride = strides.empty() ? contiguous : strides[i];
        const __int128 extent = static_cast<__int128>(std::max<int64_t>(0, shape[i]-1)) * stride * (bits/8);
        lo += std::min<__int128>(0, extent);
        hi += std::max<__int128>(0, extent);
        contiguous = static_cast<int64_t>(elements);
    }
    if (offset % (bits/8) || lo < 0 || offset > buffer->length ||
        (!empty && hi + bits/8 > buffer->length))
        throw std::invalid_argument("tensor view exceeds buffer or is misaligned");
    auto e = std::make_unique<Export>();
    e->owner = std::move(buffer); e->shape = shape; e->strides = strides;
    e->tensor.dl_tensor = {
        reinterpret_cast<void*>(e->owner->handle()), {kDLMetal, 0},
        static_cast<int32_t>(shape.size()), {code, bits, 1},
        e->shape.data(), strides.empty() ? nullptr : e->strides.data(), offset
    };
    e->tensor.manager_ctx = e.get();
    e->tensor.deleter = delete_export;
    auto* raw = PyCapsule_New(&e->tensor, "dltensor", [](PyObject* cap) {
        // Consuming DLPack renames the capsule. Only unconsumed capsules own it.
        if (PyCapsule_IsValid(cap, "dltensor")) {
            auto* t = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(cap, "dltensor"));
            t->deleter(t);
        }
    });
    if (!raw) throw nb::python_error();
    ++live_exports;
    e.release();
    return nb::steal<nb::object>(raw);
}
static void wait_completed(MTL::CommandBuffer* cmd) {
    const auto deadline = Clock::now() + std::chrono::seconds(5);
    while (cmd->status() != MTL::CommandBufferStatusCompleted &&
           cmd->status() != MTL::CommandBufferStatusError) {
        if (Clock::now() > deadline) throw std::runtime_error("Metal completion timed out after 5 seconds");
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    if (cmd->status() == MTL::CommandBufferStatusError)
        throw std::runtime_error("Metal command failed");
}
static void completed(MTL::CommandBuffer* cmd) {
    cmd->commit();
    wait_completed(cmd);
}
static nb::dict queue_probe() {
    Pool pool;
    Buffer src(4096, "mmap"), dst(4096, "owned");
    auto* source_values = static_cast<uint8_t*>(src.metal->contents());
    for (size_t i = 0; i < src.capacity; ++i)
        source_values[i] = static_cast<uint8_t>(i * 13 + 7);
    std::memset(dst.metal->contents(), 0, dst.capacity);
    auto q1 = NS::TransferPtr(required(device()->newCommandQueue(), "producer queue unavailable"));
    auto q2 = NS::TransferPtr(required(device()->newCommandQueue(), "consumer queue unavailable"));
    auto event = NS::TransferPtr(required(device()->newSharedEvent(), "shared event unavailable"));
    auto* producer = required(q1->commandBuffer(), "producer command unavailable");
    auto* blit = required(producer->blitCommandEncoder(), "producer encoder unavailable");
    blit->copyFromBuffer(src.metal, 32, dst.metal, 64, 128);
    blit->endEncoding();
    producer->encodeSignalEvent(event.get(), 7);
    producer->commit();
    auto* consumer = required(q2->commandBuffer(), "consumer command unavailable");
    consumer->encodeWait(event.get(), 7);
    consumer->commit();
    try {
        wait_completed(producer);
        wait_completed(consumer);
    } catch (...) {
        // Release a queued event wait after failure. No result is published.
        // Default retained command buffers keep resources alive until GPU completion.
        event->setSignaledValue(7);
        throw;
    }
    const auto* values = static_cast<uint8_t*>(dst.metal->contents());
    bool correct = event->signaledValue() >= 7;
    for (size_t i = 0; i < dst.length; ++i)
        correct &= values[i] == (i >= 64 && i < 192 ? source_values[32 + i - 64] : 0);
    nb::dict out;
    out["correct"] = correct; out["target_value"] = 7;
    out["source_offset"] = 32; out["destination_offset"] = 64;
    out["distinct_queues"] = q1.get() != q2.get();
    out["wrapped"] = src.wrapped;
    return out;
}
static nb::dict foreign_probe() {
    Pool pool;
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    void* p = mmap(nullptr, 2*page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) throw std::runtime_error("mmap failed");
    struct Unmap { void* p; size_t n; ~Unmap() { munmap(p,n); } } unmap{p,2*page};
    std::memset(p, 0x3d, 2*page);
    if (mprotect(static_cast<char*>(p)+page, page, PROT_READ))
        throw std::runtime_error("mprotect failed");
    bool qualifies = single_region(p, 2*page);
    // Do not call bytesNoCopy on this region boundary. Safe explicit CPU copy.
    Buffer owned(2*page, "owned");
    std::memcpy(owned.metal->contents(), p, 2*page);
    nb::dict out;
    out["single_region"] = qualifies;
    out["copied_bytes"] = 2*page;
    out["exact"] = std::memcmp(owned.metal->contents(), p, 2*page) == 0;
    out["proposed_copy_false_policy"] = "reject; production importer not implemented";
    return out;
}
static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}
static nb::dict physical(size_t bytes, int repeat, int idle_ms) {
    Pool pool;
    if (repeat < 1 || repeat > 100 || idle_ms < 0 || idle_ms > 1000)
        throw std::invalid_argument("invalid sampling parameters");
    nb::dict out;
    auto t = Clock::now(); device(); out["device_initialization_ms"] = elapsed(t);
    std::vector<double> alloc, wrap, first, cpu_copy, warm, idle;
    for (int i = 0; i < repeat; ++i) {
        t = Clock::now(); Buffer owned(bytes, "owned"); alloc.push_back(elapsed(t));
        t = Clock::now(); Buffer mapped(bytes, "mmap"); wrap.push_back(elapsed(t));
        t = Clock::now(); std::memset(mapped.metal->contents(), 0x2a, bytes); first.push_back(elapsed(t));
        t = Clock::now(); std::memcpy(owned.metal->contents(), mapped.metal->contents(), bytes);
        cpu_copy.push_back(elapsed(t));
        if (std::memcmp(owned.metal->contents(), mapped.metal->contents(), bytes))
            throw std::runtime_error("CPU copy mismatch");
    }
    Buffer src(bytes, "owned"), dst(bytes, "owned");
    std::memset(src.metal->contents(), 0x2a, bytes);
    auto queue = NS::TransferPtr(required(device()->newCommandQueue(), "physical queue unavailable"));
    auto submit = [&]() {
        const auto start = Clock::now();
        auto* c = required(queue->commandBuffer(), "physical command unavailable");
        auto* blit = required(c->blitCommandEncoder(), "physical encoder unavailable");
        blit->copyFromBuffer(src.metal, 0, dst.metal, 0, bytes);
        blit->endEncoding(); completed(c);
        return elapsed(start);
    };
    out["first_blit_submit_wait_ms"] = submit();
    for (int i = 0; i < repeat; ++i) warm.push_back(submit());
    for (int i = 0; i < std::min(repeat,3); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(idle_ms));
        idle.push_back(submit());
    }
    out["bytes"] = bytes; out["repeat"] = repeat; out["idle_ms"] = idle_ms;
    out["owned_allocate_ms"] = nb::cast(alloc); out["mmap_and_wrap_ms"] = nb::cast(wrap);
    out["first_cpu_write_ms"] = nb::cast(first); out["cpu_copy_ms"] = nb::cast(cpu_copy);
    out["warm_blit_submit_wait_ms"] = nb::cast(warm); out["idle_blit_submit_wait_ms"] = nb::cast(idle);
    out["exact"] = std::memcmp(src.metal->contents(), dst.metal->contents(), bytes) == 0;
    return out;
}
NB_MODULE(_ma_s0_native, m) {
    nb::class_<Buffer>(m, "Buffer")
        .def(nb::init<size_t,const std::string&>(), nb::arg("bytes"), nb::arg("mode")="owned")
        .def_prop_ro("cpu_address", &Buffer::address)
        .def_prop_ro("metal_handle", &Buffer::handle)
        .def_ro("length", &Buffer::length)
        .def_ro("capacity", &Buffer::capacity)
        .def_ro("allocation_id", &Buffer::allocation_id)
        .def_ro("wrapped", &Buffer::wrapped);
    nb::class_<BufferView>(m, "BufferView")
        .def(nb::init<const Buffer&,uint64_t,uint64_t,uint64_t>(),
             nb::arg("buffer"), nb::arg("byte_offset"), nb::arg("byte_length"), nb::arg("alignment")=1)
        .def_prop_ro("cpu_address", &BufferView::address)
        .def_prop_ro("metal_handle", [](const BufferView& view) {
            return reinterpret_cast<uintptr_t>(view.descriptor.metal_buffer);
        })
        .def_prop_ro("byte_offset", [](const BufferView& view) { return view.descriptor.byte_offset; })
        .def_prop_ro("byte_length", [](const BufferView& view) { return view.descriptor.byte_length; })
        .def_prop_ro("capacity", [](const BufferView& view) { return view.descriptor.capacity; })
        .def("descriptor_info", &BufferView::info)
        .def("clone", [](const BufferView& view) { return new BufferView(view); }, nb::rv_policy::take_ownership);
    m.def("capsule", &capsule, nb::arg("buffer"), nb::arg("code"), nb::arg("bits"),
          nb::arg("offset"), nb::arg("shape"), nb::arg("strides")=std::vector<int64_t>{});
    m.def("queue_probe", &queue_probe);
    m.def("foreign_probe", &foreign_probe);
    m.def("physical", &physical, nb::arg("bytes")=16u<<20, nb::arg("repeat")=5, nb::arg("idle_ms")=100);
    m.def("counters", []() {
        nb::dict out; out["live_buffers"] = live_buffers.load();
        out["live_exports"] = live_exports.load(); out["deleted_exports"] = deleted_exports.load();
        out["live_view_owners"] = live_view_owners.load();
        out["deleted_view_owners"] = deleted_view_owners.load();
        return out;
    });
}
