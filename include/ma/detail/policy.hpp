#pragma once
#include "ma/detail/column.hpp"
#include "ma/detail/storage.hpp"

#include <cstdint>

namespace ma::detail::policy {

enum class OpKind : uint8_t {
    Scan,        // single-pass streaming scan / count / histogram / prefix sum
    Select,      // bandwidth gather/scatter: take, filter, filter_where, filter_expr, combine, gather
    Project,     // columnar SSA expression evaluation
    GroupReduce, // grouped aggregation, segment_reduce, coo_to_csr, symmetrize_coo
    Factorize,   // unique key factorization
    Join,        // relational hash / multimap / unique lookup joins
    Sort,        // radix sort, sort_indices, sort_pairs, sort_positions, top_k
};

struct Workload {
    OpKind kind = OpKind::Select;
    uint64_t rows = 0;
    uint64_t bytes = 0;
    uint32_t complexity = 1;
    bool async_gpu_resident = false;
    bool metal_owned_resident = false;
    uint64_t extra_gpu_scratch_bytes = 0;
    bool saw_f32_input = false;
    bool saw_non_f32_input = false;
    // Hook for S3-f32 (ma_project_fused_f32_v4) and X1 JIT fast paths: set true
    // when a multi-op pure-f32 expression matches a vectorized/JIT GPU kernel.
    bool has_fast_f32_gpu_path = false;
};

void inspect_buffer(const ma_buffer* buffer, Workload& workload) noexcept;
void inspect_array(const ArrayData& data, Workload& workload) noexcept;
void inspect_chunked(const ChunkedView& view, Workload& workload) noexcept;
void inspect_table(const TableView& view, Workload& workload) noexcept;

// Validates `execution` (throwing MA_EINVAL on unknown enum values) and returns
// true when the operation should execute on the Metal GPU.
// - MA_EXECUTION_GPU: always returns true (never falls back).
// - MA_EXECUTION_CPU: always returns false.
// - MA_EXECUTION_AUTO: applies the calibrated Apple Silicon cost model using
//   storage kind, 32-bit GPU row limit, available memory budget headroom,
//   in-flight async GPU producer residency, and operator intensity/size.
bool resolve_execution(ma_context* context, ma_execution execution, const Workload& workload);

// Under MA_EXECUTION_AUTO, any GPU-capability refusal (MA_ENOTSUP) or GPU-only
// scratch budget exhaustion (MA_EOOM) falls back transparently to the CPU
// implementation (which re-validates route-independent rules and output budget).
inline bool should_fallback_to_cpu(ma_execution execution, const Error& err) noexcept {
    return execution == MA_EXECUTION_AUTO && (err.status == MA_ENOTSUP || err.status == MA_EOOM);
}

} // namespace ma::detail::policy
