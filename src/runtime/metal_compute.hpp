#pragma once
// Metal compute runtime: the embedded kernel library, a pipeline cache and
// synchronous command batches. One queue per process; serial compute encoders
// order dispatches and make earlier writes visible to later ones (all buffers
// are hazard-tracked). The CPU reads results only after commit_and_wait().
#include "metal_device.hpp"
#include "ma/detail/storage.hpp"

#include <initializer_list>
#include <type_traits>
#include <vector>

namespace ma::detail::gpu {
// Limits every dispatch keeps (docs/s1/kernel-conventions.md): the buffer
// argument table has 31 entries and parameters take index 0; setBytes takes at
// most 4 KiB. (Kernels also keep static threadgroup memory within 16 KiB, half
// the device limit, because shader validation doubles static allocations: under
// MTL_SHADER_VALIDATION a pipeline reports twice its plain size, so the kernel
// inventory test checks that convention in a plain run rather than this runtime.)
inline constexpr size_t max_bound_buffers = 30;
inline constexpr size_t max_params_bytes = 4096;

// A kernel buffer argument: input views bind at offset 0 (element and bit
// offsets travel in the kernel parameters); suballocated 256B-aligned scratch
// slices bind at their slice byte offset.
struct Binding {
    MTL::Buffer* buffer = nullptr;
    uint64_t offset = 0;
    const ma_buffer* handle = nullptr;
};
Binding bind(const ma_buffer*, ma_context*);

// Loads the compute runtime on first use: MA_ESTATE after fork, MA_EBACKEND
// when the embedded kernel library cannot load.
void require_runtime();

// For chunk tables: the GPU address of a buffer's first byte, and the
// resource a batch must make resident to read through that address.
uint64_t address(const ma_buffer*, ma_context*);
MTL::Buffer* resource(const ma_buffer*, ma_context*);

class Batch {
public:
    explicit Batch(ma_context*, bool concurrent = false);
    ~Batch();
    Batch(const Batch&) = delete;
    Batch& operator=(const Batch&) = delete;
    // Dispatches `threadgroups` groups of MA_GPU_THREADS threads; buffers bind
    // at indices 1, 2, ... after the parameters at 0. More than
    // max_bound_buffers buffers, or parameters that are not a multiple of 8
    // bytes or exceed max_params_bytes, are MA_EBACKEND before anything is encoded.
    void dispatch(const char* kernel, const void* params, size_t bytes, const Binding* buffers, size_t count,
                  uint64_t threadgroups);
    template<class Params>
    void dispatch(const char* kernel, const Params& params, std::initializer_list<Binding> buffers,
                  uint64_t threadgroups) {
        check_params<Params>();
        dispatch(kernel, &params, sizeof(Params), buffers.begin(), buffers.size(), threadgroups);
    }
    template<class Params>
    void dispatch(const char* kernel, const Params& params, const std::vector<Binding>& buffers,
                  uint64_t threadgroups) {
        check_params<Params>();
        dispatch(kernel, &params, sizeof(Params), buffers.data(), buffers.size(), threadgroups);
    }
    // Dispatches a caller-owned validated pipeline state (e.g. X1 runtime JIT PSO),
    // retaining it for the lifetime of this Batch so concurrent LRU eviction is safe.
    void dispatch(MTL::ComputePipelineState* state, const void* params, size_t bytes,
                  const Binding* buffers, size_t count, uint64_t threadgroups);
    template<class Params>
    void dispatch(MTL::ComputePipelineState* state, const Params& params, const std::vector<Binding>& buffers,
                  uint64_t threadgroups) {
        check_params<Params>();
        dispatch(state, &params, sizeof(Params), buffers.data(), buffers.size(), threadgroups);
    }
    // Dispatches threadgroups whose (x, y, z) dimensions are read on the GPU from
    // `indirect` at `indirect_offset` bytes (4-byte aligned, 12-byte
    // MTLDispatchThreadgroupsIndirectArguments; {0, 1, 1} is a valid Metal no-op).
    void dispatch_indirect(const char* kernel, const void* params, size_t bytes, const Binding* buffers, size_t count,
                           Binding indirect, uint64_t indirect_offset = 0);
    template<class Params>
    void dispatch_indirect(const char* kernel, const Params& params, std::initializer_list<Binding> buffers,
                           Binding indirect, uint64_t indirect_offset = 0) {
        check_params<Params>();
        dispatch_indirect(kernel, &params, sizeof(Params), buffers.begin(), buffers.size(), indirect, indirect_offset);
    }
    template<class Params>
    void dispatch_indirect(const char* kernel, const Params& params, const std::vector<Binding>& buffers,
                           Binding indirect, uint64_t indirect_offset = 0) {
        check_params<Params>();
        dispatch_indirect(kernel, &params, sizeof(Params), buffers.data(), buffers.size(), indirect, indirect_offset);
    }
    // Encodes an explicit device-side byte fill in the batch's blit pass before
    // its compute dispatches run.
    void fill(const ma_buffer* buffer, uint64_t byte_offset, uint64_t bytes, uint8_t value);
    // Makes buffers reached only through GPU addresses (chunk tables, address
    // tables) resident for later dispatches; duplicates are declared once.
    // Buffers that kernels write through addresses need ResourceUsageWrite.
    void use(const std::vector<MTL::Buffer*>&, MTL::ResourceUsage usage = MTL::ResourceUsageRead);
    // In concurrent batches, inserts a buffer memory barrier so subsequent
    // dispatches observe writes (including indirect MAChunk writes) from prior ones.
    // A no-op in default serial batches.
    void barrier();
    // Commits and waits; command errors become MA_EBACKEND. Records counters.
    void commit_and_wait();
    // Commits without waiting, signaling the runtime MTLSharedEvent and marking
    // `outputs` with that producer event so downstream GPU batches chain via
    // encodeWait and host reads synchronize automatically.
    void commit_async(std::initializer_list<const ma_buffer*> outputs = {});
    void commit_async(const std::vector<const ma_buffer*>& outputs);

private:
    template<class Params> static constexpr void check_params() {
        static_assert(std::is_trivially_copyable_v<Params>, "kernel parameters are copied with setBytes");
        static_assert(sizeof(Params) % 8 == 0, "kernel parameter structs are a multiple of 8 bytes");
        static_assert(sizeof(Params) <= max_params_bytes, "setBytes takes at most 4 KiB");
    }
    struct RecordedDispatch {
        MTL::ComputePipelineState* state = nullptr; // nullptr marks an explicit buffer barrier
        size_t param_offset = 0;
        size_t param_bytes = 0;
        size_t binding_offset = 0;
        size_t binding_count = 0;
        uint64_t threadgroups = 0;
        Binding indirect{}; // non-null buffer selects indirect threadgroup dispatch
    };
    struct RecordedUse {
        std::vector<MTL::Buffer*> buffers;
        MTL::ResourceUsage usage = MTL::ResourceUsageRead;
    };
    struct BatchResourceLists {
        std::vector<const ma_buffer*> bound;
        std::vector<void*> indirect;
    };
    BatchResourceLists collect_resources(const ma_buffer* const* outputs, size_t output_count) const;
    void encode_use(const std::vector<MTL::Buffer*>& buffers, MTL::ResourceUsage usage);
    PreparedGpuBatch encode_batch(const BatchResourceLists& lists);
    void commit_async_impl(const ma_buffer* const* outputs, size_t count);

    ma_context* context_;
    AutoreleasePool pool_;
    MTL::CommandBuffer* command_ = nullptr;
    MTL::ComputeCommandEncoder* encoder_ = nullptr;
    std::vector<uint8_t> param_storage_;
    std::vector<Binding> binding_storage_;
    std::vector<RecordedDispatch> commands_;
    std::vector<RecordedUse> uses_;
    std::vector<BlitFill> explicit_fills_;
    std::vector<const ma_buffer*> explicit_buffers_;
    std::vector<MTL::ComputePipelineState*> retained_pipelines_;
#ifdef MA_BENCH_COMMAND_TIMELINE
    uint64_t end_encoding_ns_ = 0;
#endif
    uint64_t dispatches_ = 0;
    bool concurrent_ = false;
    bool committed_ = false;
};
} // namespace ma::detail::gpu
