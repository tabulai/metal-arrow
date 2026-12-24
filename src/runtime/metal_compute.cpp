#include "metal_compute.hpp"
#include "pipeline_cache.hpp"
#include "../kernels/ma_kernels.h"

#include <dispatch/dispatch.h>
#ifdef MA_HAS_PIPELINE_ARCHIVE
#include <dlfcn.h>
#include <filesystem>
#include "relational_pipelines_table.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#ifdef MA_BENCH_COMMAND_TIMELINE
#include <array>
#include <time.h>
#endif

extern "C" {
extern const unsigned char ma_metallib_data[];
extern const size_t ma_metallib_size;
}

static_assert(sizeof(MAScanParams) == 32 && sizeof(MATakeParams) == 56 && sizeof(MARadixParams) == 48 &&
              sizeof(MAPermuteParams) == 24 && sizeof(MAChunk) == 48 && sizeof(MAColumnTakeParams) == 32 &&
              sizeof(MAGatherParams) == 40 && sizeof(MAFilterParams) == 16 && sizeof(MAFilterFusedParams) == 16 &&
              sizeof(MAFilterChunkParams) == 16 &&
              sizeof(MAPredicateParams) == 32 && sizeof(MAFilterCountParams) == 16 && sizeof(MAPredicateCountParams) == 32 &&
              sizeof(MAProjectParams) == 48 && sizeof(MASortEncodeParams) == 40 &&
              sizeof(MAInvertParams) == 24 && sizeof(MAHistogramParams) == 32 &&
              sizeof(MAIndexGatherParams) == 32 && sizeof(MASymmetrizeParams) == 40 && sizeof(MACsrParams) == 40 &&
              sizeof(MABoundaryParams) == 16 && sizeof(MASegmentParams) == 64 &&
              sizeof(MAFilterNullColumn) == 16 && sizeof(MAFilterNullParams) == 24 &&
              sizeof(MAFilterScatterColumn) == 32 && sizeof(MAFilterScatterParams) == 24 &&
              sizeof(MASegmentGatherParams) == 24 && sizeof(MASortPackField) == 32 &&
              sizeof(MASortPackParams) == 528 && sizeof(MARadixExtParams) == 56 &&
              sizeof(MAMsdTask) == 16 && sizeof(MAMsdTile) == 16 &&
              sizeof(MAMsdBucketMeta) == 16 && sizeof(MAMsdParams) == 40,
              "kernel parameter layouts changed: update ma_kernels.h and kernels together");

namespace ma::detail::gpu {
namespace {
#ifdef MA_BENCH_COMMAND_TIMELINE
// Match the host timebase of the command buffer's driver and GPU timestamps.
thread_local std::array<uint64_t, 9> command_timeline;
uint64_t uptime_ns() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
#endif
std::string describe(NS::Error* error) {
    const NS::String* text = error ? error->localizedDescription() : nullptr;
    const char* bytes = text ? text->utf8String() : nullptr;
    return bytes ? bytes : "no Metal error description";
}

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

struct TransparentStringHash {
    using is_transparent = void;
    size_t operator()(std::string_view sv) const noexcept { return std::hash<std::string_view>{}(sv); }
    size_t operator()(const std::string& s) const noexcept { return std::hash<std::string_view>{}(s); }
    size_t operator()(const char* s) const noexcept { return std::hash<std::string_view>{}(s); }
};

#ifdef MA_HAS_PIPELINE_ARCHIVE
bool is_archived_pipeline(std::string_view name) noexcept {
    for (std::string_view entry : kArchivedMetalPipelines) {
        if (entry == name) return true;
    }
    return false;
}
#endif

struct Runtime {
    std::shared_ptr<DeviceOwner> device;
    MTL::CommandQueue* queue = nullptr;
    MTL::Library* library = nullptr;
#ifdef MA_HAS_PIPELINE_ARCHIVE
    MTL::BinaryArchive* archive = nullptr;
    std::once_flag archive_once;
#endif
    MTL::SharedEvent* event = nullptr;
    std::atomic<uint64_t> next_ticket{1};
    std::shared_mutex mutex;
    std::mutex submit_mutex;
    std::unordered_map<std::string, MTL::ComputePipelineState*, TransparentStringHash, std::equal_to<>> pipelines;

    ~Runtime() {
        if (::getpid() != metal_process) return; // never enter inherited Metal state
        for (auto& entry : pipelines) entry.second->release();
#ifdef MA_HAS_PIPELINE_ARCHIVE
        if (archive) archive->release();
#endif
        if (event) event->release();
        if (library) library->release();
        if (queue) queue->release();
    }
};

// Created on the first GPU route: CPU execution never initializes Metal.
Runtime& runtime() {
    require_original_process();
    static const std::unique_ptr<Runtime> instance = [] {
        AutoreleasePool pool;
        auto result = std::make_unique<Runtime>();
        result->device = shared_device();
        result->queue = result->device->device->newCommandQueue();
        if (!result->queue) throw Error(MA_EBACKEND, "Metal command queue creation failed");
        result->event = result->device->device->newSharedEvent();
        if (!result->event) throw Error(MA_EBACKEND, "Metal shared event creation failed");
        dispatch_data_t data = dispatch_data_create(ma_metallib_data, ma_metallib_size, nullptr,
                                                    DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        NS::Error* error = nullptr;
        result->library = result->device->device->newLibrary(data, &error);
        dispatch_release(data);
        if (!result->library) throw Error(MA_EBACKEND, "embedded Metal library failed to load: " + describe(error));
        return result;
    }();
    return *instance;
}

MTL::ComputePipelineState* pipeline(const char* name) {
    auto& state = runtime();
    const std::string_view key(name);
    {
        std::shared_lock lock(state.mutex);
        const auto found = state.pipelines.find(key);
        if (found != state.pipelines.end()) return found->second;
    }
    AutoreleasePool pool;
    auto function = NS::TransferPtr(state.library->newFunction(NS::String::string(name, NS::UTF8StringEncoding)));
    if (!function) throw Error(MA_EBACKEND, std::string("Metal kernel is missing: ") + name);
    NS::Error* error = nullptr;
    PipelinePtr<MTL::ComputePipelineState> result;
#ifdef MA_HAS_PIPELINE_ARCHIVE
    if (is_archived_pipeline(key)) {
        // Other GPU routes never open the optional relational archive. The
        // once flag publishes both successful loads and misses to concurrent
        // callers; only participating callers read the shared archive field.
        std::call_once(state.archive_once, [&] {
            state.archive = load_pipeline_archive(state.device->device);
        });
        if (state.archive) {
            auto descriptor = NS::TransferPtr(MTL::ComputePipelineDescriptor::alloc()->init());
            if (descriptor) {
                descriptor->setComputeFunction(function.get());
                descriptor->setBinaryArchives(NS::Array::array(state.archive));
                // Require a matching precompiled entry. A miss takes the existing
                // function-based path, including its full error and device checks.
                result.reset(state.device->device->newComputePipelineState(
                    descriptor.get(), MTL::PipelineOptionFailOnBinaryArchiveMiss, nullptr, &error));
            }
        }
    }
#endif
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

struct BatchSubmission final : AsyncSync {
    std::shared_ptr<DeviceOwner> device;
    MTL::CommandBuffer* command = nullptr;
    MTL::SharedEvent* event = nullptr;
    uint64_t ticket = 0;
    std::shared_ptr<void> state_handle;
    std::mutex mutex;
    bool retired = false;

    BatchSubmission(std::shared_ptr<DeviceOwner> dev, MTL::CommandBuffer* cmd, MTL::SharedEvent* ev,
                    uint64_t value, std::shared_ptr<void> origin)
        : device(std::move(dev)), command(cmd), event(ev), ticket(value), state_handle(std::move(origin)) {
        if (command) command->retain();
        if (event) event->retain();
    }
    ~BatchSubmission() override {
        if (::getpid() != metal_process) return;
        if (command) command->release();
        if (event) event->release();
    }
    void wait(ma_context* waiter) override {
        require_original_process();
        std::lock_guard lock(mutex);
        if (retired) return;
        AutoreleasePool pool;
        const auto submitted = std::chrono::steady_clock::now();
        command->waitUntilCompleted();
        const uint64_t wait_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - submitted).count());
        const double seconds = command->GPUEndTime() - command->GPUStartTime();
        const uint64_t gpu_ns = seconds > 0 ? static_cast<uint64_t>(seconds * 1e9) : 0;
        retire_async_gpu(state_handle, waiter, gpu_ns, wait_ns);
        retired = true;
        if (command->status() != MTL::CommandBufferStatusCompleted)
            throw Error(MA_EBACKEND, "Metal command buffer failed: " + describe(command->error()));
    }
    bool completed() noexcept override {
        if (::getpid() != metal_process) return false;
        std::lock_guard lock(mutex);
        return retired;
    }
};
} // namespace

#ifdef MA_BENCH_COMMAND_TIMELINE
// Read on the dispatching thread after a synchronous count.
extern "C" const uint64_t* ma_bench_last_command_timeline() { return command_timeline.data(); }
#endif

void require_runtime() { runtime(); }

uint64_t address(const ma_buffer* buffer, ma_context* context) {
    const auto view = device_view(buffer, context);
    return static_cast<MTL::Buffer*>(view.resource)->gpuAddress() + view.offset;
}
MTL::Buffer* resource(const ma_buffer* buffer, ma_context* context) {
    return static_cast<MTL::Buffer*>(device_view(buffer, context).resource);
}

Binding bind(const ma_buffer* buffer, ma_context* context) {
    return {static_cast<MTL::Buffer*>(device_view(buffer, context).resource), 0, buffer};
}

Residency::Residency(const std::vector<MTL::Buffer*>& buffers) {
    if (buffers.empty()) return;
    AutoreleasePool pool;
    auto descriptor = NS::TransferPtr(MTL::ResidencySetDescriptor::alloc()->init());
    NS::Error* error = nullptr;
    if (descriptor) {
        descriptor->setInitialCapacity(buffers.size());
        set_ = runtime().device->device->newResidencySet(descriptor.get(), &error);
    }
    if (!set_) throw Error(MA_EBACKEND, "Metal residency set creation failed: " + describe(error));
    for (const MTL::Buffer* buffer : buffers) set_->addAllocation(buffer);
    set_->commit();
}
Residency::~Residency() {
    if (set_ && ::getpid() == metal_process) set_->release();
}

Fence::Fence() : fence_(runtime().device->device->newFence()) {
    if (!fence_) throw Error(MA_EBACKEND, "Metal fence creation failed");
}
Fence::~Fence() {
    if (::getpid() == metal_process) fence_->release();
}

OverlappedBatch::OverlappedBatch(ma_context* context, MTL::CommandBuffer* command, PreparedGpuBatch prepared)
    : context_(context), command_(command), done_(command->device()->newSharedEvent()), prepared_(std::move(prepared)) {
    command_->retain();
    if (done_) command_->encodeSignalEvent(done_, 1);
}
OverlappedBatch::~OverlappedBatch() {
    if (::getpid() != metal_process) return;
    if (!waited_) command_->waitUntilCompleted();
    if (done_) done_->release();
    command_->release();
}
bool OverlappedBatch::finished() const noexcept {
    // The GPU itself signals the event. The status only changes when the driver gets a CPU core.
    return waited_ || (done_ && done_->signaledValue()) || command_->status() >= MTL::CommandBufferStatusCompleted;
}
void OverlappedBatch::wait() {
    if (waited_) return;
    require_original_process();
    AutoreleasePool pool;
    const auto start = std::chrono::steady_clock::now();
    command_->waitUntilCompleted();
    waited_ = true;
    record_host_wait(context_, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now() - start).count()));
    const double seconds = command_->GPUEndTime() - command_->GPUStartTime();
    record_gpu(context_, 0, 0, 0, seconds > 0 ? static_cast<uint64_t>(seconds * 1e9) : 0);
    if (command_->status() != MTL::CommandBufferStatusCompleted)
        throw Error(MA_EBACKEND, "Metal command buffer failed: " + describe(command_->error()));
    complete_sync_gpu_batch(context_, prepared_);
}

Batch::Batch(ma_context* context, bool concurrent) : context_(context), concurrent_(concurrent) {
    require_runtime();
}
Batch::~Batch() {
    // An abandoned batch is never committed: no work is submitted.
    if (::getpid() != metal_process) return;
    if (!committed_ && encoder_) encoder_->endEncoding();
    if (command_) command_->release();
    for (MTL::ComputePipelineState* pso : retained_pipelines_) {
        if (pso) pso->release();
    }
}
void Batch::dispatch(const char* kernel, const void* params, size_t bytes, const Binding* buffers, size_t count,
                     uint64_t threadgroups) {
    if (committed_) throw Error(MA_ESTATE, "GPU batch used after commit");
    if (count > max_bound_buffers) throw Error(MA_EBACKEND, "GPU dispatch binds more than 30 buffers");
    if (bytes % 8 || bytes > max_params_bytes)
        throw Error(MA_EBACKEND, "GPU dispatch parameters must be a multiple of 8 bytes and at most 4 KiB");
    if (!threadgroups) return;
    if (threadgroups > UINT32_MAX) throw Error(MA_ENOTSUP, "GPU dispatch exceeds the threadgroup grid limit");
    MTL::ComputePipelineState* state = pipeline(kernel);
    const size_t param_offset = param_storage_.size();
    param_storage_.resize(param_offset + bytes);
    if (bytes) std::memcpy(param_storage_.data() + param_offset, params, bytes);
    const size_t binding_offset = binding_storage_.size();
    binding_storage_.insert(binding_storage_.end(), buffers, buffers + count);
    commands_.push_back({state, param_offset, bytes, binding_offset, count, threadgroups, {}});
    ++dispatches_;
}
void Batch::dispatch(MTL::ComputePipelineState* state, const void* params, size_t bytes,
                     const Binding* buffers, size_t count, uint64_t threadgroups) {
    if (committed_) throw Error(MA_ESTATE, "GPU batch used after commit");
    if (!state) throw Error(MA_EBACKEND, "GPU dispatch pipeline state is null");
    if (count > max_bound_buffers) throw Error(MA_EBACKEND, "GPU dispatch binds more than 30 buffers");
    if (bytes % 8 || bytes > max_params_bytes)
        throw Error(MA_EBACKEND, "GPU dispatch parameters must be a multiple of 8 bytes and at most 4 KiB");
    if (!threadgroups) return;
    if (threadgroups > UINT32_MAX) throw Error(MA_ENOTSUP, "GPU dispatch exceeds the threadgroup grid limit");
    retained_pipelines_.reserve(retained_pipelines_.size() + 1);
    state->retain();
    retained_pipelines_.push_back(state);
    const size_t param_offset = param_storage_.size();
    param_storage_.resize(param_offset + bytes);
    if (bytes) std::memcpy(param_storage_.data() + param_offset, params, bytes);
    const size_t binding_offset = binding_storage_.size();
    binding_storage_.insert(binding_storage_.end(), buffers, buffers + count);
    commands_.push_back({state, param_offset, bytes, binding_offset, count, threadgroups, {}});
    ++dispatches_;
}
void Batch::dispatch_indirect(const char* kernel, const void* params, size_t bytes, const Binding* buffers,
                              size_t count, Binding indirect, uint64_t indirect_offset) {
    if (committed_) throw Error(MA_ESTATE, "GPU batch used after commit");
    if (count > max_bound_buffers) throw Error(MA_EBACKEND, "GPU dispatch binds more than 30 buffers");
    if (bytes % 8 || bytes > max_params_bytes)
        throw Error(MA_EBACKEND, "GPU dispatch parameters must be a multiple of 8 bytes and at most 4 KiB");
    if (!indirect.buffer) throw Error(MA_EBACKEND, "GPU indirect dispatch requires an indirect argument buffer");
    if (indirect_offset % 4 != 0)
        throw Error(MA_EBACKEND, "GPU indirect dispatch offset must be 4-byte aligned");
    uint64_t arg_end = 0;
    if (ma_checked_add(indirect_offset, uint64_t{3 * sizeof(uint32_t)}, &arg_end) != MA_OK)
        throw Error(MA_EBACKEND, "GPU indirect dispatch offset overflow");
    if (indirect.handle && arg_end > device_view(indirect.handle, context_).size)
        throw Error(MA_EBACKEND, "GPU indirect dispatch exceeds indirect buffer bounds");
    uint64_t total_offset = 0;
    if (ma_checked_add(indirect.offset, indirect_offset, &total_offset) != MA_OK)
        throw Error(MA_EBACKEND, "GPU indirect dispatch offset overflow");
    MTL::ComputePipelineState* state = pipeline(kernel);
    const size_t param_offset = param_storage_.size();
    param_storage_.resize(param_offset + bytes);
    if (bytes) std::memcpy(param_storage_.data() + param_offset, params, bytes);
    const size_t binding_offset = binding_storage_.size();
    binding_storage_.insert(binding_storage_.end(), buffers, buffers + count);
    commands_.push_back({state, param_offset, bytes, binding_offset, count, 0,
                         Binding{indirect.buffer, total_offset, indirect.handle}});
    ++dispatches_;
}
void Batch::fill(const ma_buffer* buffer, uint64_t byte_offset, uint64_t bytes, uint8_t value) {
    if (committed_) throw Error(MA_ESTATE, "GPU batch used after commit");
    if (!bytes) return;
    const auto view = device_view(buffer, context_);
    uint64_t end = 0;
    if (ma_checked_add(byte_offset, bytes, &end) != MA_OK || end > view.size)
        throw Error(MA_EINVAL, "GPU fill exceeds logical buffer bounds");
    explicit_fills_.push_back({view.resource, view.offset + byte_offset, bytes, value});
    explicit_buffers_.push_back(buffer);
}
void Batch::use(const std::vector<MTL::Buffer*>& buffers, MTL::ResourceUsage usage) {
    if (committed_) throw Error(MA_ESTATE, "GPU batch used after commit");
    if (buffers.empty()) return;
    uses_.push_back({buffers, usage});
}
void Batch::use(const Residency& residency) {
    if (committed_) throw Error(MA_ESTATE, "GPU batch used after commit");
    if (residency.set_) residencies_.push_back(residency.set_);
}
void Batch::signal(const Fence& fence) {
    if (committed_) throw Error(MA_ESTATE, "GPU batch used after commit");
    signal_ = fence.fence_;
}
void Batch::wait(const Fence& fence) {
    if (committed_) throw Error(MA_ESTATE, "GPU batch used after commit");
    wait_ = fence.fence_;
}
void Batch::encode_use(const std::vector<MTL::Buffer*>& buffers, MTL::ResourceUsage usage) {
    // Chunks of one column often share a validity or values allocation.
    std::vector<const MTL::Resource*> resources(buffers.begin(), buffers.end());
    std::sort(resources.begin(), resources.end());
    resources.erase(std::unique(resources.begin(), resources.end()), resources.end());
    encoder_->useResources(resources.data(), resources.size(), usage);
}
void Batch::barrier() {
    if (committed_) throw Error(MA_ESTATE, "GPU batch used after commit");
    if (!concurrent_ || commands_.empty() || commands_.back().state == nullptr) return;
    commands_.push_back({nullptr, 0, 0, 0, 0, 0, {}});
}
Batch::BatchResourceLists Batch::collect_resources(const ma_buffer* const* outputs, size_t output_count) const {
    BatchResourceLists lists;
    lists.bound.reserve(binding_storage_.size() + explicit_buffers_.size() + output_count + commands_.size());
    for (const auto& b : binding_storage_) {
        if (b.handle) lists.bound.push_back(b.handle);
    }
    for (const auto& cmd : commands_) {
        if (cmd.indirect.handle) lists.bound.push_back(cmd.indirect.handle);
    }
    for (const ma_buffer* b : explicit_buffers_) {
        if (b) lists.bound.push_back(b);
    }
    for (size_t i = 0; i < output_count; ++i) {
        if (outputs[i]) lists.bound.push_back(outputs[i]);
    }
    std::sort(lists.bound.begin(), lists.bound.end());
    lists.bound.erase(std::unique(lists.bound.begin(), lists.bound.end()), lists.bound.end());

    for (const auto& u : uses_) {
        for (auto* b : u.buffers) {
            if (b) lists.indirect.push_back(b);
        }
    }
    std::sort(lists.indirect.begin(), lists.indirect.end());
    lists.indirect.erase(std::unique(lists.indirect.begin(), lists.indirect.end()), lists.indirect.end());
    return lists;
}
PreparedGpuBatch Batch::encode_batch(const BatchResourceLists& lists) {
    PreparedGpuBatch prepared = prepare_gpu_batch(context_, lists.bound, lists.indirect);
    for (const auto& wait : prepared.waits)
        command_->encodeWait(static_cast<MTL::Event*>(wait.event), wait.value);
    for (const auto* set : residencies_) command_->useResidencySet(set);

    if (!prepared.fills.empty() || !explicit_fills_.empty()) {
        MTL::BlitCommandEncoder* blit = command_->blitCommandEncoder();
        if (!blit) throw Error(MA_EBACKEND, "Metal blit encoder creation failed");
        for (const auto& f : prepared.fills) {
            blit->fillBuffer(static_cast<MTL::Buffer*>(f.metal_buffer),
                             NS::Range(static_cast<NS::UInteger>(f.offset), static_cast<NS::UInteger>(f.bytes)),
                             f.value);
        }
        for (const auto& f : explicit_fills_) {
            blit->fillBuffer(static_cast<MTL::Buffer*>(f.metal_buffer),
                             NS::Range(static_cast<NS::UInteger>(f.offset), static_cast<NS::UInteger>(f.bytes)),
                             f.value);
        }
        blit->endEncoding();
    }

    encoder_ = concurrent_ ? command_->computeCommandEncoder(MTL::DispatchTypeConcurrent)
                           : command_->computeCommandEncoder();
    if (!encoder_) throw Error(MA_EBACKEND, "Metal compute encoder creation failed");
    if (wait_) encoder_->waitForFence(wait_);
    for (const auto& u : uses_) encode_use(u.buffers, u.usage);
    for (const auto& cmd : commands_) {
        if (!cmd.state) {
            encoder_->memoryBarrier(MTL::BarrierScopeBuffers);
            continue;
        }
        encoder_->setComputePipelineState(cmd.state);
        encoder_->setBytes(param_storage_.data() + cmd.param_offset, cmd.param_bytes, 0);
        const Binding* buffers = binding_storage_.data() + cmd.binding_offset;
        for (size_t index = 0; index < cmd.binding_count; ++index)
            encoder_->setBuffer(buffers[index].buffer, static_cast<NS::UInteger>(buffers[index].offset), index + 1);
        if (cmd.indirect.buffer) {
            encoder_->dispatchThreadgroups(cmd.indirect.buffer, static_cast<NS::UInteger>(cmd.indirect.offset),
                                           MTL::Size(MA_GPU_THREADS, 1, 1));
        } else {
            encoder_->dispatchThreadgroups(MTL::Size(cmd.threadgroups, 1, 1), MTL::Size(MA_GPU_THREADS, 1, 1));
        }
    }
    if (signal_) encoder_->updateFence(signal_);
#ifdef MA_BENCH_COMMAND_TIMELINE
    end_encoding_ns_ = uptime_ns();
#endif
    encoder_->endEncoding();
    encoder_ = nullptr;
    return prepared;
}
void Batch::commit_and_wait() {
    if (committed_) throw Error(MA_ESTATE, "GPU batch committed twice");
    auto& state = runtime();
    const BatchResourceLists lists = collect_resources(nullptr, 0);
    PreparedGpuBatch prepared;
    std::chrono::steady_clock::time_point submitted;
#ifdef MA_BENCH_COMMAND_TIMELINE
    uint64_t encode_start_ns, commit_ns, commit_return_ns;
#endif
    {
        AutoreleasePool pool;
        std::lock_guard submit_lock(state.submit_mutex);
#ifdef MA_BENCH_COMMAND_TIMELINE
        encode_start_ns = uptime_ns();
#endif
        command_ = state.queue->commandBuffer();
        if (!command_) throw Error(MA_EBACKEND, "Metal command buffer creation failed");
        command_->retain();
        prepared = encode_batch(lists);
        committed_ = true;
        submitted = std::chrono::steady_clock::now();
#ifdef MA_BENCH_COMMAND_TIMELINE
        commit_ns = uptime_ns();
#endif
        command_->commit();
#ifdef MA_BENCH_COMMAND_TIMELINE
        commit_return_ns = uptime_ns();
#endif
    }
    command_->waitUntilCompleted();
#ifdef MA_BENCH_COMMAND_TIMELINE
    const auto wait_return_ns = uptime_ns();
    const auto to_ns = [](double host_seconds) { return static_cast<uint64_t>(host_seconds * 1e9); };
    command_timeline = {encode_start_ns, end_encoding_ns_, commit_ns, commit_return_ns,
                        to_ns(command_->kernelStartTime()), to_ns(command_->kernelEndTime()),
                        to_ns(command_->GPUStartTime()), to_ns(command_->GPUEndTime()), wait_return_ns};
#endif
    record_host_wait(context_, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now() - submitted).count()));
    const double seconds = command_->GPUEndTime() - command_->GPUStartTime();
    record_gpu(context_, 0, 1, dispatches_, seconds > 0 ? static_cast<uint64_t>(seconds * 1e9) : 0);
    if (command_->status() != MTL::CommandBufferStatusCompleted)
        throw Error(MA_EBACKEND, "Metal command buffer failed: " + describe(command_->error()));
    complete_sync_gpu_batch(context_, prepared);
}
void Batch::commit_async(std::initializer_list<const ma_buffer*> outputs) {
    commit_async_impl(outputs.begin(), outputs.size());
}
void Batch::commit_async(const std::vector<const ma_buffer*>& outputs) {
    commit_async_impl(outputs.data(), outputs.size());
}
void Batch::commit_async_impl(const ma_buffer* const* outputs, size_t count) {
    if (committed_) throw Error(MA_ESTATE, "GPU batch committed twice");
    auto& state = runtime();
    const BatchResourceLists lists = collect_resources(outputs, count);
    std::shared_ptr<BatchSubmission> submission;
    {
        AutoreleasePool pool;
        std::lock_guard submit_lock(state.submit_mutex);
        const uint64_t ticket = state.next_ticket.fetch_add(1, std::memory_order_relaxed);
        if (!ticket) throw Error(MA_EOVERFLOW, "Metal shared event ticket space exhausted");
        command_ = state.queue->commandBuffer();
        if (!command_) throw Error(MA_EBACKEND, "Metal command buffer creation failed");
        command_->retain();
        PreparedGpuBatch prepared = encode_batch(lists);
        command_->encodeSignalEvent(state.event, ticket);
        submission = std::make_shared<BatchSubmission>(state.device, command_, state.event, ticket,
                                                       context_state_handle(context_));
        attach_async_gpu_batch(context_, prepared, outputs, count, state.event, ticket, submission);
        committed_ = true;
        command_->commit();
    }
    record_gpu(context_, 0, 1, dispatches_, 0);
    register_async_gpu_submission(context_, submission);
}
std::unique_ptr<OverlappedBatch> Batch::commit_overlapped() {
    if (committed_) throw Error(MA_ESTATE, "GPU batch committed twice");
    auto& state = runtime();
    const BatchResourceLists lists = collect_resources(nullptr, 0);
    std::unique_ptr<OverlappedBatch> submitted;
    {
        AutoreleasePool pool;
        std::lock_guard submit_lock(state.submit_mutex);
        command_ = state.queue->commandBuffer();
        if (!command_) throw Error(MA_EBACKEND, "Metal command buffer creation failed");
        command_->retain();
        PreparedGpuBatch prepared = encode_batch(lists);
        submitted.reset(new OverlappedBatch(context_, command_, std::move(prepared)));
        committed_ = true;
        command_->commit();
    }
    // The driver needs a CPU core to pass the commands on. The caller's threads may keep all of them busy for
    // milliseconds, so this one steps aside for a moment.
    ::usleep(1);
    record_gpu(context_, 0, 1, dispatches_, 0);
    return submitted;
}
} // namespace ma::detail::gpu
