#pragma once
// Wave 3D X1: Opt-in Phase-1 in-memory async runtime fused MSL JIT.
// Controlled by MA_JIT={0,1,auto} (default: 0 / off).
//   - MA_JIT=0    : disabled; zero XPC compiler traffic.
//   - MA_JIT=auto : async compile when rows >= 4,194,304 && insts >= 3 (non-bin_*).
//   - MA_JIT=1    : async compile when insts >= 3 (non-bin_*), any rows >= 1.
// Call #1 executes Tier 2 (S3-f32 / bytecode VM) with 0 ms cold stall while
// compiling asynchronously via MTL::Device::newLibrary. Call #2+ dispatches the
// validated specialized typed-GPR PSO from the in-memory LRU cache (cap 256).
#include "ma/detail/gpu.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

namespace MTL {
class ComputePipelineState;
}

namespace ma::detail::gpu {

inline constexpr uint32_t kJitScalarF32 = 250u;
inline constexpr uint32_t kJitScalarI32 = 251u;
inline constexpr uint64_t kJitAutoMinRows = 4'194'304ull;
inline constexpr size_t kJitMinInsts = 3;
inline constexpr size_t kJitMaxLits = 64;
inline constexpr size_t kJitMaxSourceBytes = 65536;
inline constexpr size_t kJitMaxCacheEntries = 256;
inline constexpr size_t kJitMaxPending = 8;

enum class JitMode : uint8_t {
    Off = 0,
    Auto = 1,
    On = 2,
};

enum class JitKernelKind : uint8_t {
    F32V4 = 0,
    Scalar = 1,
};

struct JitFoldedInst {
    uint64_t imm = 0;
    uint32_t op = 0;
    uint32_t dst = 0;
    uint32_t r0 = 0;
    uint32_t r1 = 0;
    uint32_t r2 = 0;
    uint32_t out_t = 0;
    uint32_t t0 = 0;
    uint32_t t1 = 0;
    uint32_t t2 = 0;
    bool live = true;
};

struct JitInputMeta {
    uint32_t ptype = 0;
    bool has_validity = false;
    bool aligned16 = false;
};

struct JitOutputMeta {
    uint32_t src_reg = 0;
    uint32_t out_type = 0;
    uint32_t status_slot = 0;
    bool has_validity = false;
    bool count_nulls = false;
    bool aligned16 = false;
};

// Trivially copyable setBytes payload passed to every X1 JIT kernel (1,232 B).
struct MAJitParams {
    uint64_t rows;
    uint64_t lits[kJitMaxLits];
    uint64_t inputs[24];
    uint64_t input_valids[24];
    uint64_t outputs[16];
    uint64_t output_valids[16];
    uint32_t out_status_slots[16];
    uint32_t has_status;
    uint32_t reserved;
};
static_assert(std::is_trivially_copyable_v<MAJitParams>);
static_assert(sizeof(MAJitParams) == 1232);
static_assert(sizeof(MAJitParams) % 8 == 0 && sizeof(MAJitParams) <= 4096);

using JitHash = std::array<uint8_t, 32>;

struct JitStageDesc {
    JitKernelKind kind = JitKernelKind::Scalar;
    uint32_t overflow_mode = 0;
    bool track_err = false;
    bool has_nulls = false;
    bool count_nulls = false;
    bool needs_status = false;
    std::vector<JitInputMeta> inputs;
    std::vector<JitOutputMeta> outputs;
    std::vector<JitFoldedInst> insts;
    std::vector<uint32_t> lit_slot_for_inst; // UINT32_MAX if not a scalar literal
    uint32_t num_lits = 0;
    std::array<uint64_t, kJitMaxLits> lits{};
    JitHash key{};
};

// RAII retained handle for a cached JIT PSO (safe against concurrent LRU eviction).
class RetainedJitPso {
public:
    RetainedJitPso() = default;
    explicit RetainedJitPso(MTL::ComputePipelineState* pso) noexcept : pso_(pso) {}
    ~RetainedJitPso();
    RetainedJitPso(const RetainedJitPso&) = delete;
    RetainedJitPso& operator=(const RetainedJitPso&) = delete;
    RetainedJitPso(RetainedJitPso&& other) noexcept : pso_(other.pso_) { other.pso_ = nullptr; }
    RetainedJitPso& operator=(RetainedJitPso&& other) noexcept;

    MTL::ComputePipelineState* get() const noexcept { return pso_; }
    explicit operator bool() const noexcept { return pso_ != nullptr; }

private:
    MTL::ComputePipelineState* pso_ = nullptr;
};

struct JitStats {
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t compiles_enqueued = 0;
    uint64_t compiles_succeeded = 0;
    uint64_t compiles_failed = 0;
    uint64_t validation_failed = 0;
    uint64_t dropped_pending = 0;
    uint64_t evictions = 0;
    uint64_t cache_size = 0;
    uint64_t pending_count = 0;
};

JitMode jit_mode() noexcept;
bool jit_eligible_threshold(uint64_t rows, size_t folded_inst_count) noexcept;

// Builds a structural descriptor + SHA-256 hash (excluding literal values).
bool jit_describe_stage(uint32_t overflow_mode, bool stage_can_error, bool has_status_null_cnt,
                        const std::vector<JitInputMeta>& inputs, const std::vector<JitOutputMeta>& outputs,
                        const std::vector<JitFoldedInst>& insts, JitStageDesc& desc);

// Emits specialized MSL source (line 1: #pragma clang fp contract(off), zero user strings, <= 64 KiB).
bool jit_emit_source(const JitStageDesc& desc, std::string& out_source);

// Looks up a ready PSO by structural hash; if absent and enqueue_if_missing is true,
// schedules an asynchronous compilation (bounded to kJitMaxPending) and returns empty.
// Calls require_original_process() before touching Metal state.
RetainedJitPso jit_lookup_or_enqueue(const JitStageDesc& desc, bool enqueue_if_missing = true);

// Non-initializing probe (returns true only if PSO is already Ready; if enqueue_if_missing
// is true and mode allows it, triggers async compilation).
bool jit_is_ready(const JitStageDesc& desc, bool enqueue_if_missing = false);

// Internal inspection / synchronization hooks for native unit tests (never exported in C ABI).
JitStats jit_stats();
void jit_wait_idle_for_test();
void jit_reset_for_test();

} // namespace ma::detail::gpu
