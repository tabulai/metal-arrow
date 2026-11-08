#include "metal_compute.hpp"
#include "pipeline_cache.hpp"
#include "../kernels/ma_kernels.h"

#include <dispatch/dispatch.h>
#ifdef MA_HAS_PIPELINE_ARCHIVE
#include <dlfcn.h>
#include <filesystem>
#endif

#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

extern "C" {
extern const unsigned char ma_metallib_data[];
extern const size_t ma_metallib_size;
}

static_assert(sizeof(MAScanParams) == 32 && sizeof(MATakeParams) == 56 && sizeof(MARadixParams) == 48 &&
              sizeof(MAPermuteParams) == 24 && sizeof(MAChunk) == 48 && sizeof(MAColumnTakeParams) == 32 &&
              sizeof(MAGatherParams) == 40 && sizeof(MAFilterParams) == 16 && sizeof(MAFilterFusedParams) == 16 &&
              sizeof(MAFilterChunkParams) == 16 &&
              sizeof(MAPredicateParams) == 32 && sizeof(MAFilterCountParams) == 16 && sizeof(MAPredicateCountParams) == 32 &&
              sizeof(MAInlinePredicateParams) == 88 && sizeof(MAPredicateBinsParams) == 32 &&
              sizeof(MASortEncodeParams) == 40 &&
              sizeof(MAInvertParams) == 24 && sizeof(MAHistogramParams) == 32 &&
              sizeof(MAIndexGatherParams) == 32 && sizeof(MASymmetrizeParams) == 40 && sizeof(MACsrParams) == 40 &&
              sizeof(MABoundaryParams) == 16 && sizeof(MASegmentParams) == 64,
              "kernel parameter layouts changed: update ma_kernels.h and kernels together");

namespace ma::detail::gpu {
namespace {
std::string describe(NS::Error* error) {
    const NS::String* text = error ? error->localizedDescription() : nullptr;
    const char* bytes = text ? text->utf8String() : nullptr;
    return bytes ? bytes : "no Metal error description";
}

bool archived_kernel(const char* name) {
    return name && (std::strcmp(name, "ma_lookup_build_dense") == 0 ||
                    std::strcmp(name, "ma_star_i64_dense") == 0 ||
                    std::strcmp(name, "ma_membership_build_dense") == 0 ||
                    std::strcmp(name, "ma_membership_probe_dense") == 0 ||
                    std::strcmp(name, "ma_membership_probe") == 0);
}

class InitializationTask {
    std::thread worker_;

public:
    template<class Work>
    InitializationTask(Work work, std::exception_ptr& failure) {
        auto run = [work, &failure]() noexcept {
            try {
                AutoreleasePool pool;
                work();
            } catch (...) {
                failure = std::current_exception();
            }
        };
        try {
            worker_ = std::thread(run);
        } catch (...) {
            run();
        }
    }
    ~InitializationTask() {
        if (worker_.joinable()) worker_.join();
    }
};

#ifdef MA_HAS_PIPELINE_ARCHIVE
MTL::BinaryArchive* load_pipeline_archive(MTL::Device* device) {
    Dl_info location{};
    if (!dladdr(ma_metallib_data, &location) || !location.dli_fname) return nullptr;
    const auto path = std::filesystem::path(location.dli_fname).parent_path() / "metal_arrow_pipelines.metalarc";
    std::error_code status;
    if (!std::filesystem::is_regular_file(path, status)) return nullptr;
    auto descriptor = NS::TransferPtr(MTL::BinaryArchiveDescriptor::alloc()->init());
    if (!descriptor) return nullptr;
    descriptor->setUrl(NS::URL::fileURLWithPath(NS::String::string(path.c_str(), NS::UTF8StringEncoding)));
    NS::Error* error = nullptr;
    // Archives are an optional build artifact. A missing architecture, older
    // driver or unreadable file falls back to the embedded portable library.
    return device->newBinaryArchive(descriptor.get(), &error);
}
#endif

struct Runtime {
    std::shared_ptr<DeviceOwner> device;
    MTL::CommandQueue* queue = nullptr;
    MTL::Library* library = nullptr;
    MTL::BinaryArchive* archive = nullptr;
#ifdef MA_HAS_PIPELINE_ARCHIVE
    std::once_flag archive_once;
#endif
    std::mutex mutex;
    std::unordered_map<std::string, MTL::ComputePipelineState*> pipelines;

    ~Runtime() {
        if (::getpid() != metal_process) return; // never enter inherited Metal state
        for (auto& entry : pipelines) entry.second->release();
        if (archive) archive->release();
        if (library) library->release();
        if (queue) queue->release();
    }
};

// Created on the first GPU route: CPU execution never initializes Metal.
Runtime& runtime(const char* first_kernel = nullptr) {
    require_original_process();
    static const std::unique_ptr<Runtime> instance = [first_kernel] {
        AutoreleasePool pool;
        auto result = std::make_unique<Runtime>();
        result->device = shared_device();
        auto queue = [&] {
            result->queue = result->device->device->newCommandQueue();
            if (!result->queue) throw Error(MA_EBACKEND, "Metal command queue creation failed");
        };
        auto library = [&] {
            dispatch_data_t data = dispatch_data_create(ma_metallib_data, ma_metallib_size, nullptr,
                                                        DISPATCH_DATA_DESTRUCTOR_DEFAULT);
            NS::Error* error = nullptr;
            result->library = result->device->device->newLibrary(data, &error);
            dispatch_release(data);
            if (!result->library)
                throw Error(MA_EBACKEND, "embedded Metal library failed to load: " + describe(error));
        };
        if (archived_kernel(first_kernel)) {
            std::exception_ptr queue_failure, archive_failure;
            {
                InitializationTask queue_task(queue, queue_failure);
#ifdef MA_HAS_PIPELINE_ARCHIVE
                InitializationTask archive_task([&] {
                    std::call_once(result->archive_once, [&] {
                        result->archive = load_pipeline_archive(result->device->device);
                    });
                }, archive_failure);
#endif
                library();
            }
            if (queue_failure) std::rethrow_exception(queue_failure);
            if (archive_failure) std::rethrow_exception(archive_failure);
        } else {
            queue();
            library();
        }
        return result;
    }();
    return *instance;
}

MTL::ComputePipelineState* pipeline(const char* name) {
    auto& state = runtime();
    {
        std::lock_guard lock(state.mutex);
        const auto found = state.pipelines.find(name);
        if (found != state.pipelines.end()) return found->second;
    }
    AutoreleasePool pool;
    auto function = NS::TransferPtr(state.library->newFunction(NS::String::string(name, NS::UTF8StringEncoding)));
    if (!function) throw Error(MA_EBACKEND, std::string("Metal kernel is missing: ") + name);
    NS::Error* error = nullptr;
    PipelinePtr<MTL::ComputePipelineState> result;
    MTL::BinaryArchive* archive = nullptr;
#ifdef MA_HAS_PIPELINE_ARCHIVE
    if (archived_kernel(name)) {
        // Other GPU routes never open the optional relational archive. The
        // once flag publishes both successful loads and misses to concurrent
        // callers; only participating callers read the shared archive field.
        std::call_once(state.archive_once, [&] {
            state.archive = load_pipeline_archive(state.device->device);
        });
        archive = state.archive;
    }
#endif
    if (archive) {
        auto descriptor = NS::TransferPtr(MTL::ComputePipelineDescriptor::alloc()->init());
        if (descriptor) {
            descriptor->setComputeFunction(function.get());
            descriptor->setBinaryArchives(NS::Array::array(archive));
            // Require a matching precompiled entry. A miss takes the existing
            // function-based path, including its full error and device checks.
            result.reset(state.device->device->newComputePipelineState(
                descriptor.get(), MTL::PipelineOptionFailOnBinaryArchiveMiss, nullptr, &error));
        }
    }
    if (!result) {
        error = nullptr;
        result.reset(state.device->device->newComputePipelineState(function.get(), &error));
    }
    if (!result) throw Error(MA_EBACKEND, std::string("Metal pipeline creation failed for ") + name + ": " + describe(error));
    // Ballot ranking and every threadgroup layout assume 32-lane SIMD groups
    // in 256-thread threadgroups.
    if (result->threadExecutionWidth() != MA_GPU_SIMD_WIDTH || result->maxTotalThreadsPerThreadgroup() < MA_GPU_THREADS) {
        throw Error(MA_ENOTSUP, "this Metal device's SIMD width or threadgroup capacity is unsupported");
    }
    return cache_pipeline(state.pipelines, state.mutex, name, std::move(result));
}
} // namespace

void require_runtime(const char* first_kernel) { runtime(first_kernel); }

uint64_t address(const ma_buffer* buffer, ma_context* context) {
    const auto view = device_view(buffer, context);
    return static_cast<MTL::Buffer*>(view.resource)->gpuAddress() + view.offset;
}
MTL::Buffer* resource(const ma_buffer* buffer, ma_context* context) {
    return static_cast<MTL::Buffer*>(device_view(buffer, context).resource);
}

Binding bind(const ma_buffer* buffer, ma_context* context) {
    return {static_cast<MTL::Buffer*>(device_view(buffer, context).resource)};
}

Batch::Batch(ma_context* context) : context_(context) {
    auto& state = runtime();
    command_ = state.queue->commandBuffer();
    if (!command_) throw Error(MA_EBACKEND, "Metal command buffer creation failed");
    encoder_ = command_->computeCommandEncoder(); // serial dispatch: in order, earlier writes visible
    if (!encoder_) throw Error(MA_EBACKEND, "Metal compute encoder creation failed");
}
Batch::~Batch() {
    // An abandoned batch is ended but never committed: no work is submitted.
    if (!committed_ && encoder_ && ::getpid() == metal_process) encoder_->endEncoding();
}
void Batch::dispatch(const char* kernel, const void* params, size_t bytes, const Binding* buffers, size_t count,
                     uint64_t threadgroups) {
    if (committed_) throw Error(MA_ESTATE, "GPU batch used after commit");
    if (count > max_bound_buffers) throw Error(MA_EBACKEND, "GPU dispatch binds more than 30 buffers");
    if (bytes % 8 || bytes > max_params_bytes)
        throw Error(MA_EBACKEND, "GPU dispatch parameters must be a multiple of 8 bytes and at most 4 KiB");
    if (!threadgroups) return;
    if (threadgroups > UINT32_MAX) throw Error(MA_ENOTSUP, "GPU dispatch exceeds the threadgroup grid limit");
    encoder_->setComputePipelineState(pipeline(kernel));
    encoder_->setBytes(params, bytes, 0);
    for (size_t index = 0; index < count; ++index) encoder_->setBuffer(buffers[index].buffer, 0, index + 1);
    encoder_->dispatchThreadgroups(MTL::Size(threadgroups, 1, 1), MTL::Size(MA_GPU_THREADS, 1, 1));
    ++dispatches_;
}
void Batch::use(const std::vector<MTL::Buffer*>& buffers, MTL::ResourceUsage usage) {
    if (committed_) throw Error(MA_ESTATE, "GPU batch used after commit");
    if (buffers.empty()) return;
    // Chunks of one column often share a validity or values allocation.
    std::vector<const MTL::Resource*> resources(buffers.begin(), buffers.end());
    std::sort(resources.begin(), resources.end());
    resources.erase(std::unique(resources.begin(), resources.end()), resources.end());
    encoder_->useResources(resources.data(), resources.size(), usage);
}
void Batch::commit_and_wait() {
    if (committed_) throw Error(MA_ESTATE, "GPU batch committed twice");
    encoder_->endEncoding();
    committed_ = true;
    const auto submitted = std::chrono::steady_clock::now();
    command_->commit();
    command_->waitUntilCompleted();
    record_host_wait(context_, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now() - submitted).count()));
    const double seconds = command_->GPUEndTime() - command_->GPUStartTime();
    record_gpu(context_, 0, 1, dispatches_, seconds > 0 ? static_cast<uint64_t>(seconds * 1e9) : 0);
    if (command_->status() != MTL::CommandBufferStatusCompleted)
        throw Error(MA_EBACKEND, "Metal command buffer failed: " + describe(command_->error()));
}
} // namespace ma::detail::gpu
