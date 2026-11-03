#pragma once
// Metal compute runtime: the embedded kernel library, a pipeline cache and
// synchronous command batches. One queue per process; serial compute encoders
// order dispatches and make earlier writes visible to later ones (all buffers
// are hazard-tracked). The CPU reads results only after commit_and_wait().
#include "metal_device.hpp"
#include "ma/detail/storage.hpp"

#include <initializer_list>
#include <vector>

namespace ma::detail::gpu {
// A kernel buffer argument, bound at its resource's start: element and bit
// offsets travel in the kernel parameters.
struct Binding {
    MTL::Buffer* buffer;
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
    explicit Batch(ma_context*);
    ~Batch();
    Batch(const Batch&) = delete;
    Batch& operator=(const Batch&) = delete;
    // Dispatches `threadgroups` groups of MA_GPU_THREADS threads; buffers bind
    // at indices 1, 2, ... after the parameters at 0.
    void dispatch(const char* kernel, const void* params, size_t bytes, const Binding* buffers, size_t count,
                  uint64_t threadgroups);
    template<class Params>
    void dispatch(const char* kernel, const Params& params, std::initializer_list<Binding> buffers,
                  uint64_t threadgroups) {
        dispatch(kernel, &params, sizeof(Params), buffers.begin(), buffers.size(), threadgroups);
    }
    template<class Params>
    void dispatch(const char* kernel, const Params& params, const std::vector<Binding>& buffers,
                  uint64_t threadgroups) {
        dispatch(kernel, &params, sizeof(Params), buffers.data(), buffers.size(), threadgroups);
    }
    // Makes buffers read only through chunk tables resident for later dispatches.
    void use(const std::vector<MTL::Buffer*>&);
    // Commits and waits; command errors become MA_EBACKEND. Records counters.
    void commit_and_wait();

private:
    ma_context* context_;
    AutoreleasePool pool_;
    MTL::CommandBuffer* command_ = nullptr;
    MTL::ComputeCommandEncoder* encoder_ = nullptr;
    uint64_t dispatches_ = 0;
    bool committed_ = false;
};
} // namespace ma::detail::gpu
