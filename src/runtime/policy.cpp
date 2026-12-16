#include "ma/detail/policy.hpp"

#include <algorithm>
#include <limits>

namespace ma::detail::policy {

namespace {
uint64_t saturating_add(uint64_t a, uint64_t b) noexcept {
    return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}

#if defined(MA_ENABLE_METAL) && MA_ENABLE_METAL
constexpr uint64_t kMinGpuScratchHeadroomBytes = 512ull << 10; // 512 KiB
constexpr uint64_t kAsyncPipelineMinRows = 32'768;

uint64_t min_rows_for_host_ready(const Workload& w) noexcept {
    switch (w.kind) {
    case OpKind::Sort:
        return (w.complexity >= 2 && w.metal_owned_resident) ? 131'072 : 262'144;
    case OpKind::Join:
    case OpKind::Factorize:
        return 262'144;
    case OpKind::GroupReduce:
        return w.complexity >= 3 ? 262'144 : 524'288;
    case OpKind::Project:
        // Gate multi-op pure-f32 bytecode VM expressions (insts >= 3 => complexity >= 4
        // for single-output DAGs not matched by single-op bin_f32_v4) to CPU under AUTO
        // until S3-f32 (ma_project_fused_f32_v4) or X1 JIT sets has_fast_f32_gpu_path.
        if (w.saw_f32_input && !w.saw_non_f32_input && !w.has_fast_f32_gpu_path && w.complexity >= 4) {
            return std::numeric_limits<uint64_t>::max();
        }
        return w.complexity >= 6 ? 262'144 : 524'288;
    case OpKind::Select:
        if (w.complexity >= 4 && w.bytes >= (4ull << 20)) return 262'144;
        return 524'288;
    case OpKind::Scan:
        return w.complexity >= 6 ? 524'288 : 1'048'576;
    }
    return 524'288;
}
#endif
} // namespace

void inspect_buffer(const ma_buffer* buffer, Workload& workload) noexcept {
    if (!buffer) return;
    const BufferResidency res = buffer_residency(buffer);
    workload.bytes = saturating_add(workload.bytes, res.size);
    workload.metal_owned_resident = workload.metal_owned_resident || res.metal_owned;
    workload.async_gpu_resident = workload.async_gpu_resident || res.async_in_flight;
}

void inspect_array(const ArrayData& data, Workload& workload) noexcept {
    if (data.schema) {
        if (data.schema->format == "f") {
            workload.saw_f32_input = true;
        } else {
            workload.saw_non_f32_input = true;
        }
    }
    for (const auto& buf : data.buffers) {
        if (buf) inspect_buffer(buf.get(), workload);
    }
    for (const auto& child : data.children) {
        if (child) inspect_array(*child, workload);
    }
    if (data.dictionary) inspect_array(*data.dictionary, workload);
}

void inspect_chunked(const ChunkedView& view, Workload& workload) noexcept {
    if (!view.chunks) return;
    for (const auto& chunk : *view.chunks) {
        if (chunk) inspect_array(*chunk, workload);
    }
}

void inspect_table(const TableView& view, Workload& workload) noexcept {
    for (const auto& col : view.columns) inspect_chunked(col, workload);
}

bool resolve_execution(ma_context* context, ma_execution execution, const Workload& workload) {
    if (execution == MA_EXECUTION_GPU) return true;
    if (execution == MA_EXECUTION_CPU) return false;
    if (execution != MA_EXECUTION_AUTO) throw Error(MA_EINVAL, "invalid execution mode");

#if defined(MA_ENABLE_METAL) && MA_ENABLE_METAL
    if (!context) return false;
    if (storage_kind(context) != MA_BUFFER_METAL) return false;
    if (workload.rows == 0 || workload.rows > UINT32_MAX) return false;

    const uint64_t needed_headroom = std::max<uint64_t>(workload.extra_gpu_scratch_bytes, kMinGpuScratchHeadroomBytes);
    if (available_headroom_bytes(context) < needed_headroom) return false;

    if (workload.kind == OpKind::Project &&
        workload.saw_f32_input && !workload.saw_non_f32_input &&
        !workload.has_fast_f32_gpu_path && workload.complexity >= 4) {
        // Multi-op pure-f32 scalar bytecode VM is slower than host SIMD even on
        // GPU-resident inputs (e.g. 5.14 vs 3.74 ms @ 5-op, 11.02 vs 8.30 ms @ 13-op).
        // Hook: S3-f32 / X1 fast paths set workload.has_fast_f32_gpu_path = true.
        return false;
    }

    if (workload.async_gpu_resident) {
        return workload.rows >= kAsyncPipelineMinRows;
    }
    return workload.rows >= min_rows_for_host_ready(workload);
#else
    (void)context;
    (void)workload;
    return false;
#endif
}

} // namespace ma::detail::policy
