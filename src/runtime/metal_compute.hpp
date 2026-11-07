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

// A kernel buffer argument, bound at its resource's start: element and bit
// offsets travel in the kernel parameters.
struct Binding {
    MTL::Buffer* buffer;
};
Binding bind(const ma_buffer*, ma_context*);

// Loads the compute runtime on first use: MA_ESTATE after fork, MA_EBACKEND
// when the embedded kernel library cannot load.
void require_runtime(const char* first_kernel = nullptr);

// For chunk tables: the GPU address of a buffer's first byte, and the
// resource a batch must make resident to read through that address.
uint64_t address(const ma_buffer*, ma_context*);
MTL::Buffer* resource(const ma_buffer*, ma_context*);

class Batch {
public:
    explicit Batch(ma_context*);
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
    // Makes buffers reached only through GPU addresses (chunk tables, address
    // tables) resident for later dispatches; duplicates are declared once.
    // Buffers that kernels write through addresses need ResourceUsageWrite.
    void use(const std::vector<MTL::Buffer*>&, MTL::ResourceUsage usage = MTL::ResourceUsageRead);
    // Commits and waits; command errors become MA_EBACKEND. Records counters.
    void commit_and_wait();

private:
    template<class Params> static constexpr void check_params() {
        static_assert(std::is_trivially_copyable_v<Params>, "kernel parameters are copied with setBytes");
        static_assert(sizeof(Params) % 8 == 0, "kernel parameter structs are a multiple of 8 bytes");
        static_assert(sizeof(Params) <= max_params_bytes, "setBytes takes at most 4 KiB");
    }
    ma_context* context_;
    AutoreleasePool pool_;
    MTL::CommandBuffer* command_ = nullptr;
    MTL::ComputeCommandEncoder* encoder_ = nullptr;
    uint64_t dispatches_ = 0;
    bool committed_ = false;
};
} // namespace ma::detail::gpu
