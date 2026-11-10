#pragma once
// Helpers shared by the GPU routes: preconditions, scratch and binding rules.
#include "metal_compute.hpp"
#include "../kernels/ma_kernels.h"
#include "ma/detail/cpu.hpp"

#include <string>

namespace ma::detail::gpu {
// Threadgroups of the global digit histogram: enough to fill the GPU while
// keeping the device atomics that merge their counts few.
inline constexpr uint64_t histogram_groups = 1024;

inline uint64_t groups(uint64_t items, uint64_t per_group) { return items / per_group + (items % per_group != 0); }
inline std::string kernel(const char* stem, uint64_t width) { return stem + std::to_string(width); }

// A Metal-storage context, fewer than 2^32 rows and a loaded runtime.
void require_gpu(ma_context*, uint64_t rows);
// Kernels bind resources at their start; views travel as element offsets.
uint64_t element_offset(const ma_buffer*, ma_context*, uint64_t byte_offset, uint64_t width);
uint64_t bit_offset(const ma_buffer*, ma_context*, uint64_t bit);
inline constexpr Fill device_fill(Fill fill) noexcept {
    return (fill == Fill::zero || fill == Fill::device_zero) ? Fill::device_zero : Fill::device_unfilled;
}
// Accumulators (flags, histograms) start zeroed; storage a kernel
// overwrites completely is unfilled. GPU routes initialize on device via blit.
BufferPtr allocate(ma_context*, uint64_t bytes, Fill);
BufferPtr scratch(ma_context*, uint64_t bytes, Fill);
// New buffers start their resource (or a 256B-aligned scratch slice), so kernels index them from zero.
Binding bind_new(const ma_buffer*, ma_context*);
inline Binding bind_new(const BufferPtr& buffer, ma_context* context) { return bind_new(buffer.get(), context); }
uint32_t word(const ma_buffer*, ma_context*, uint64_t index = 0);
inline uint32_t word(const BufferPtr& buffer, ma_context* context, uint64_t index = 0) {
    return word(buffer.get(), context, index);
}
} // namespace ma::detail::gpu
