#include "gpu_internal.hpp"
#include "gpu_expr_sinks.hpp"
#include "gpu_jit.hpp"
#include "../kernels/project.h"
#include "../kernels/expr_sinks.h"

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cstring>

static_assert(sizeof(MAProjectInputDesc) == 16 && sizeof(MAProjectInst) == 16 &&
              sizeof(MAProjectOutputDesc) == 32 && sizeof(MAProjectBinParams) == 24 &&
              sizeof(MAProjectFusedParams) == 1952 && sizeof(MAExprFilterParams) == 1456,
              "Phase 4 project/filter bytecode parameter layouts must match MSL");

namespace ma::detail::gpu {
namespace {
Binding bind_view(const ma_buffer* buffer, ma_context* context) {
    const auto view = device_view(buffer, context);
    return {static_cast<MTL::Buffer*>(view.resource), view.offset, buffer};
}

uint64_t type_alignment(uint32_t ptype) {
    switch (ptype) {
    case MA_PTYPE_BOOL:
    case MA_PTYPE_I8:
    case MA_PTYPE_U8:
    case MA_PTYPE_VALIDITY_ONLY: return 1;
    case MA_PTYPE_I16:
    case MA_PTYPE_U16:           return 2;
    case MA_PTYPE_I32:
    case MA_PTYPE_U32:
    case MA_PTYPE_F32:           return 4;
    default:                     return 8;
    }
}

uint64_t value_bytes(uint32_t ptype, uint64_t rows) {
    if (ptype == MA_PTYPE_BOOL) return cpu::bitmap_bytes(rows);
    return cpu::multiply(rows, type_alignment(ptype), "projection output size overflow");
}

struct SlotStorage {
    std::shared_ptr<const Schema> schema;
    BufferPtr values;
    BufferPtr validity;
    uint32_t out_type = 0;
    uint32_t status_slot = 2;
    bool can_be_null = false;
    bool is_temp = false;
};

MAProjectInputDesc append_input_chunks(ma_context* context, uint64_t rows, const ProjectInputSpec& inp,
                                       const std::vector<SlotStorage>& slots, std::vector<MAChunk>& chunk_vec,
                                       std::vector<MTL::Buffer*>& read_resources) {
    if (inp.prior_slot >= 0) {
        const auto& sb = slots[static_cast<size_t>(inp.prior_slot)];
        const auto off = static_cast<uint32_t>(chunk_vec.size());
        MAChunk entry{};
        entry.first = 0;
        entry.rows = rows;
        if (inp.ptype != MA_PTYPE_VALIDITY_ONLY && sb.values) {
            entry.values = address(sb.values.get(), context);
            read_resources.push_back(resource(sb.values.get(), context));
        }
        if (sb.validity) {
            entry.validity = address(sb.validity.get(), context);
            read_resources.push_back(resource(sb.validity.get(), context));
        }
        chunk_vec.push_back(entry);
        return {off, 1u, inp.ptype, 0u};
    }

    const ChunkedView& col = *inp.column;
    if (col.schema->layout.kind == LayoutKind::Null) {
        return {0u, 0u, MA_PTYPE_VALIDITY_ONLY, 0u};
    }
    const auto off = static_cast<uint32_t>(chunk_vec.size());
    const uint64_t align = inp.ptype == MA_PTYPE_VALIDITY_ONLY ? 1 : type_alignment(inp.ptype);
    uint32_t cnt = 0;
    for (size_t idx = 0; idx < col.chunks->size(); ++idx) {
        const ArrayData& array = *(*col.chunks)[idx];
        if (!array.length) continue;
        MAChunk entry{};
        entry.first = static_cast<uint64_t>((*col.offsets)[idx]);
        entry.rows = static_cast<uint64_t>(array.length);
        if (inp.ptype != MA_PTYPE_VALIDITY_ONLY && array.buffers.size() > 1 && array.buffers[1]) {
            const ma_buffer* vals = array.buffers[1].get();
            if (device_view(vals, context).offset % align)
                throw Error(MA_ENOTSUP, "GPU routes require element-aligned value offsets");
            entry.values = address(vals, context);
            read_resources.push_back(resource(vals, context));
        }
        if (!array.buffers.empty() && array.buffers[0]) {
            const ma_buffer* val_bmp = array.buffers[0].get();
            entry.validity = address(val_bmp, context);
            read_resources.push_back(resource(val_bmp, context));
        }
        chunk_vec.push_back(entry);
        ++cnt;
    }
    return {off, cnt, inp.ptype, 0u};
}

BufferPtr upload_chunks(ma_context* context, std::vector<MAChunk>& chunk_vec) {
    if (chunk_vec.empty()) chunk_vec.push_back(MAChunk{});
    const uint64_t bytes = cpu::multiply(chunk_vec.size(), sizeof(MAChunk), "projection chunk table size overflow");
    auto buf = allocate_scratch(context, bytes, Fill::unfilled);
    std::memcpy(mutable_data(buf.get()), chunk_vec.data(), static_cast<size_t>(bytes));
    return buf;
}

void check_error_words(uint32_t inv_div0, uint32_t inv_ovf, uint32_t inv_null_emit = 0) {
    const uint32_t best = std::max({inv_div0, inv_ovf, inv_null_emit});
    if (!best) return;
    if (best == inv_div0) throw Error(MA_EINVAL, "integer division by zero");
    if (best == inv_ovf) throw Error(MA_EOVERFLOW, "integer overflow in projection");
    throw Error(MA_EINVAL, "emitted null selection would add a null to a non-nullable root field");
}

uint32_t compute_num_regs(const std::vector<ProjectInstSpec>& insts,
                          const std::vector<ProjectOutputSpec>* outputs,
                          uint32_t extra_reg = 0) {
    uint32_t max_reg = extra_reg;
    for (const auto& inst : insts) {
        const uint32_t op = inst.op_regs & 0xffu;
        const uint32_t dst = (inst.op_regs >> 8) & 0x3fu;
        const uint32_t r0 = (inst.op_regs >> 14) & 0x3fu;
        const uint32_t r1 = (inst.op_regs >> 20) & 0x3fu;
        const uint32_t r2 = (inst.op_regs >> 26) & 0x3fu;
        max_reg = std::max(max_reg, dst);
        if (op != MA_POP_COLUMN && op != MA_POP_SCALAR_I64 && op != MA_POP_SCALAR_F64 && op != MA_POP_SCALAR_BOOL) {
            max_reg = std::max(max_reg, r0);
            if (op == MA_POP_IF_ELSE) max_reg = std::max({max_reg, r1, r2});
            else if (op == MA_POP_COALESCE || op == MA_POP_AND || op == MA_POP_OR ||
                     (op >= MA_POP_ADD && op <= MA_POP_GE))
                max_reg = std::max(max_reg, r1);
        }
    }
    if (outputs) {
        for (const auto& out : *outputs) max_reg = std::max(max_reg, out.src_reg);
    }
    return std::min<uint32_t>(max_reg + 1u, MA_PROJECT_MAX_REGS);
}

const char* project_fused_kernel_name(uint32_t num_regs, bool track_err) {
    if (num_regs <= 4u) return track_err ? "ma_project_fused_r4_err" : "ma_project_fused_r4";
    if (num_regs <= 8u) return track_err ? "ma_project_fused_r8_err" : "ma_project_fused_r8";
    return "ma_project_fused";
}

const char* expr_filter_kernel_name(uint32_t num_regs, bool track_err) {
    if (num_regs <= 4u) return track_err ? "ma_expr_filter_words_r4_err" : "ma_expr_filter_words_r4";
    if (num_regs <= 8u) return track_err ? "ma_expr_filter_words_r8_err" : "ma_expr_filter_words_r8";
    return "ma_expr_filter_words";
}

const char* expr_count_kernel_name(uint32_t num_regs, bool track_err) {
    if (num_regs <= 4u) return track_err ? "ma_expr_count_r4_err" : "ma_expr_count_r4";
    if (num_regs <= 8u) return track_err ? "ma_expr_count_r8_err" : "ma_expr_count_r8";
    return "ma_expr_count";
}

struct FastBinStage {
    const char* kernel = nullptr;
    MAProjectBinParams params{};
    const ma_buffer* lhs_buf = nullptr;
    const ma_buffer* rhs_buf = nullptr;
    const ma_buffer* out_buf = nullptr;
    uint64_t elems_per_thread = 4;
    bool needs_status = false;
};

struct FusedF32V4Stage {
    const char* kernel = nullptr;
    MAProjectF32V4Params params{};
    std::vector<const ma_buffer*> input_bufs;
    std::vector<const ma_buffer*> output_bufs;
};

inline uint32_t canon_f32_host(uint32_t u) noexcept {
    return (u & 0x7fffffffu) > 0x7f800000u ? 0x7fc00000u : u;
}

// Synthetic folded opcodes used solely inside gpu_project.cpp stage matchers.
constexpr uint32_t kFoldedScalarF32 = 250u;
constexpr uint32_t kFoldedScalarI32 = 251u;

struct FoldedInst {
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

// Constant-folds CAST_FLOAT32(SCALAR_{F64,I64,BOOL}) and lossless
// CAST_INT32(SCALAR_I64 in [INT32_MIN, INT32_MAX]) and drops dead scalar defs
// so 1-op scalar binary fast paths (ma_project_bin_{f32,i32}_v4) and S3-f32
// (ma_project_fused_f32_v4) match scalar expressions without runtime casts.
std::vector<FoldedInst> fold_scalar_casts(const ProjectStageSpec& st) {
    const size_t n = st.insts.size();
    std::vector<FoldedInst> out;
    out.reserve(n);

    enum class ConstKind : uint8_t { None, F64, I64, Bool };
    struct RegConst {
        ConstKind kind = ConstKind::None;
        uint64_t bits = 0;
    };
    std::array<RegConst, MA_PROJECT_MAX_REGS> rconst{};
    std::array<int32_t, MA_PROJECT_MAX_REGS> def_pc{};
    def_pc.fill(-1);
    std::vector<uint32_t> use_count(n, 0);

    for (size_t pc = 0; pc < n; ++pc) {
        const auto& ins = st.insts[pc];
        FoldedInst fi{};
        fi.imm = ins.imm;
        fi.op = ins.op_regs & 0xffu;
        fi.dst = (ins.op_regs >> 8) & 0x3fu;
        fi.r0 = (ins.op_regs >> 14) & 0x3fu;
        fi.r1 = (ins.op_regs >> 20) & 0x3fu;
        fi.r2 = (ins.op_regs >> 26) & 0x3fu;
        fi.out_t = ins.types & 0xffu;
        fi.t0 = (ins.types >> 8) & 0xffu;
        fi.t1 = (ins.types >> 16) & 0xffu;
        fi.t2 = (ins.types >> 24) & 0xffu;

        bool folded = false;
        if (fi.op == MA_POP_CAST_FLOAT32 && fi.r0 < MA_PROJECT_MAX_REGS &&
            rconst[fi.r0].kind != ConstKind::None) {
            float fv = 0.0f;
            if (rconst[fi.r0].kind == ConstKind::F64) {
                fv = static_cast<float>(std::bit_cast<double>(rconst[fi.r0].bits));
            } else if (rconst[fi.r0].kind == ConstKind::I64) {
                fv = static_cast<float>(std::bit_cast<int64_t>(rconst[fi.r0].bits));
            } else {
                fv = static_cast<float>(rconst[fi.r0].bits & 1ull);
            }
            fi.op = kFoldedScalarF32;
            fi.imm = canon_f32_host(std::bit_cast<uint32_t>(fv));
            fi.out_t = MA_PTYPE_F32;
            fi.r0 = fi.r1 = fi.r2 = 0;
            fi.t0 = fi.t1 = fi.t2 = 0;
            folded = true;
        } else if (fi.op == MA_POP_CAST_INT32 && fi.r0 < MA_PROJECT_MAX_REGS &&
                   rconst[fi.r0].kind == ConstKind::I64) {
            const int64_t sv = std::bit_cast<int64_t>(rconst[fi.r0].bits);
            if (sv >= INT32_MIN && sv <= INT32_MAX) {
                fi.op = kFoldedScalarI32;
                fi.imm = static_cast<uint64_t>(sv);
                fi.out_t = MA_PTYPE_I32;
                fi.r0 = fi.r1 = fi.r2 = 0;
                fi.t0 = fi.t1 = fi.t2 = 0;
                folded = true;
            }
        }

        if (!folded && fi.op != MA_POP_COLUMN && fi.op != MA_POP_SCALAR_I64 &&
            fi.op != MA_POP_SCALAR_F64 && fi.op != MA_POP_SCALAR_BOOL) {
            if (fi.r0 < MA_PROJECT_MAX_REGS && def_pc[fi.r0] >= 0) ++use_count[static_cast<size_t>(def_pc[fi.r0])];
            if (fi.op == MA_POP_IF_ELSE) {
                if (fi.r1 < MA_PROJECT_MAX_REGS && def_pc[fi.r1] >= 0) ++use_count[static_cast<size_t>(def_pc[fi.r1])];
                if (fi.r2 < MA_PROJECT_MAX_REGS && def_pc[fi.r2] >= 0) ++use_count[static_cast<size_t>(def_pc[fi.r2])];
            } else if (fi.op == MA_POP_COALESCE || fi.op == MA_POP_AND || fi.op == MA_POP_OR ||
                       (fi.op >= MA_POP_ADD && fi.op <= MA_POP_GE)) {
                if (fi.r1 < MA_PROJECT_MAX_REGS && def_pc[fi.r1] >= 0) ++use_count[static_cast<size_t>(def_pc[fi.r1])];
            }
        }

        if (fi.dst < MA_PROJECT_MAX_REGS) {
            def_pc[fi.dst] = static_cast<int32_t>(pc);
            if (fi.op == MA_POP_SCALAR_F64) rconst[fi.dst] = {ConstKind::F64, fi.imm};
            else if (fi.op == MA_POP_SCALAR_I64) rconst[fi.dst] = {ConstKind::I64, fi.imm};
            else if (fi.op == MA_POP_SCALAR_BOOL) rconst[fi.dst] = {ConstKind::Bool, fi.imm & 1ull};
            else rconst[fi.dst] = {ConstKind::None, 0};
        }
        out.push_back(fi);
    }

    for (const auto& o : st.outputs) {
        if (o.src_reg < MA_PROJECT_MAX_REGS && def_pc[o.src_reg] >= 0) {
            ++use_count[static_cast<size_t>(def_pc[o.src_reg])];
        }
    }

    std::vector<FoldedInst> compact;
    compact.reserve(n);
    for (size_t pc = 0; pc < n; ++pc) {
        const uint32_t op = out[pc].op;
        if (use_count[pc] == 0 &&
            (op == MA_POP_SCALAR_F64 || op == MA_POP_SCALAR_I64 || op == MA_POP_SCALAR_BOOL)) {
            continue;
        }
        compact.push_back(out[pc]);
    }
    return compact;
}

// Returns single non-empty non-null 16B-aligned value buffer for an input, or nullptr.
const ma_buffer* single_nonnull_aligned16_buffer(ma_context* context, const ProjectInputSpec& inp,
                                                 const std::vector<SlotStorage>& slots, uint64_t rows) {
    if (inp.ptype == MA_PTYPE_VALIDITY_ONLY) return nullptr;
    if (inp.prior_slot >= 0) {
        const auto& sb = slots[static_cast<size_t>(inp.prior_slot)];
        if (sb.validity || !sb.values) return nullptr;
        if (device_view(sb.values.get(), context).offset % 16 != 0) return nullptr;
        return sb.values.get();
    }
    if (!inp.column || inp.column->schema->layout.kind == LayoutKind::Null) return nullptr;
    const ma_buffer* found = nullptr;
    for (const auto& arr_ptr : *inp.column->chunks) {
        if (!arr_ptr || !arr_ptr->length) continue;
        if (found) return nullptr; // multi-chunk
        if (static_cast<uint64_t>(arr_ptr->length) != rows) return nullptr;
        if (!arr_ptr->buffers.empty() && arr_ptr->buffers[0]) return nullptr; // has validity bitmap
        if (arr_ptr->buffers.size() <= 1 || !arr_ptr->buffers[1]) return nullptr;
        const ma_buffer* vals = arr_ptr->buffers[1].get();
        if (device_view(vals, context).offset % 16 != 0) return nullptr;
        found = vals;
    }
    return found;
}

// Checks whether a stage's single output is statically guaranteed zero-null at runtime
// and matches a specialized register-only vectorized binary arithmetic kernel.
bool match_fast_bin_stage(ma_context* context, uint64_t rows, uint32_t overflow_mode,
                          const ProjectStageSpec& st, const std::vector<FoldedInst>& insts,
                          const std::vector<SlotStorage>& slots, FastBinStage& match) {
    if (st.outputs.size() != 1) return false;
    if (insts.size() != 2 && insts.size() != 3) return false;
    const auto& out = st.outputs[0];
    const auto& last = insts.back();
    const uint32_t op = last.op;
    const uint32_t dst = last.dst;
    const uint32_t r0 = last.r0;
    const uint32_t r1 = last.r1;
    const uint32_t out_t = last.out_t;
    const uint32_t t0 = last.t0;
    const uint32_t t1 = last.t1;
    if (dst != out.src_reg || out_t != out.out_type || t0 != out_t || t1 != out_t) return false;

    const bool is_f32 = out_t == MA_PTYPE_F32;
    const bool is_i64 = out_t == MA_PTYPE_I64 || out_t == MA_PTYPE_U64;
    const bool is_i32 = out_t == MA_PTYPE_I32 || out_t == MA_PTYPE_U32;
    if (!is_f32 && !is_i64 && !is_i32) return false;
    if (op != MA_POP_ADD && op != MA_POP_SUB && op != MA_POP_MUL && !(is_f32 && op == MA_POP_DIV)) return false;

    struct Operand {
        bool present = false;
        bool is_scalar = false;
        uint64_t scalar_bits = 0;
        const ma_buffer* buf = nullptr;
    };
    Operand ops[2]{};
    uint32_t regs[2]{UINT32_MAX, UINT32_MAX};
    const size_t n_defs = insts.size() - 1;
    for (size_t i = 0; i < n_defs; ++i) {
        const auto& ins = insts[i];
        if (ins.out_t != out_t) return false;
        regs[i] = ins.dst;
        if (ins.op == MA_POP_COLUMN) {
            if (ins.imm >= st.inputs.size()) return false;
            const ma_buffer* b = single_nonnull_aligned16_buffer(context, st.inputs[ins.imm], slots, rows);
            if (!b) return false;
            ops[i] = {true, false, 0, b};
        } else if (ins.op == MA_POP_SCALAR_I64 && is_i64) {
            ops[i] = {true, true, ins.imm, nullptr};
        } else if (ins.op == kFoldedScalarF32 && is_f32) {
            ops[i] = {true, true, ins.imm, nullptr};
        } else if (ins.op == kFoldedScalarI32 && out_t == MA_PTYPE_I32) {
            ops[i] = {true, true, ins.imm, nullptr};
        } else {
            return false;
        }
    }

    Operand lhs_op{}, rhs_op{};
    if (n_defs == 1) {
        if (r0 != regs[0] || r1 != regs[0] || ops[0].is_scalar) return false;
        lhs_op = ops[0];
        rhs_op = ops[0];
    } else {
        if (regs[0] == regs[1]) return false;
        if (r0 == regs[0] && r1 == regs[1]) {
            lhs_op = ops[0];
            rhs_op = ops[1];
        } else if (r0 == regs[1] && r1 == regs[0]) {
            lhs_op = ops[1];
            rhs_op = ops[0];
        } else {
            return false;
        }
        if (lhs_op.is_scalar && rhs_op.is_scalar) return false;
    }

    match = FastBinStage{};
    match.params.rows = rows;
    match.params.op = op;
    match.params.flags = 0u;
    if (lhs_op.is_scalar) {
        match.params.flags |= MA_PROJECT_BIN_LHS_SCALAR;
        match.params.scalar_bits = lhs_op.scalar_bits;
        match.lhs_buf = rhs_op.buf;
        match.rhs_buf = rhs_op.buf;
    } else if (rhs_op.is_scalar) {
        match.params.flags |= MA_PROJECT_BIN_RHS_SCALAR;
        match.params.scalar_bits = rhs_op.scalar_bits;
        match.lhs_buf = lhs_op.buf;
        match.rhs_buf = lhs_op.buf;
    } else {
        match.lhs_buf = lhs_op.buf;
        match.rhs_buf = rhs_op.buf;
    }

    if (is_f32) {
        match.kernel = "ma_project_bin_f32_v4";
        match.elems_per_thread = 4;
        match.needs_status = false;
    } else {
        const bool is_unsigned = (out_t == MA_PTYPE_U64 || out_t == MA_PTYPE_U32);
        const bool checked = (overflow_mode == 0u) && st.can_error;
        if (is_unsigned) match.params.flags |= MA_PROJECT_BIN_UNSIGNED;
        if (checked) match.params.flags |= MA_PROJECT_BIN_CHECKED;
        match.kernel = is_i64 ? "ma_project_bin_i64_v2" : "ma_project_bin_i32_v4";
        match.elems_per_thread = is_i64 ? 2 : 4;
        match.needs_status = true;
    }
    return true;
}

// S3-f32 matcher: pure float32 multi-op DAG on single-chunk non-null 16B-aligned
// buffers fitting in <= 8 float4 registers (r4 or r8 kernel).
bool match_fused_f32_v4_stage(ma_context* context, uint64_t rows, const ProjectStageSpec& st,
                              const std::vector<FoldedInst>& insts, const std::vector<SlotStorage>& slots,
                              FusedF32V4Stage& match, bool probe_only = false) {
    if (st.can_error || st.outputs.empty() || st.outputs.size() > MA_F32V4_MAX_OUTPUTS) return false;
    if (insts.empty() || insts.size() > MA_F32V4_MAX_INSTS) return false;
    for (const auto& out : st.outputs) {
        if (out.out_type != MA_PTYPE_F32) return false;
    }

    match = FusedF32V4Stage{};
    match.params.rows = rows;
    match.params.num_outputs = static_cast<uint32_t>(st.outputs.size());

    std::array<int32_t, MA_PROJECT_MAX_INPUTS> input_remap{};
    input_remap.fill(-1);

    // Quick live-range coloring over the folded instructions so dropping dead
    // SCALAR_F64 defs can pack registers even below 8 (or into 4 for r4).
    std::vector<uint32_t> inst_fop(insts.size(), 0);
    std::vector<uint32_t> inst_imm(insts.size(), 0);
    for (size_t i = 0; i < insts.size(); ++i) {
        const auto& ins = insts[i];
        if (ins.out_t != MA_PTYPE_F32) return false;
        switch (ins.op) {
        case MA_POP_COLUMN: {
            if (ins.imm >= st.inputs.size()) return false;
            const auto src_idx = static_cast<size_t>(ins.imm);
            if (st.inputs[src_idx].ptype != MA_PTYPE_F32) return false;
            if (input_remap[src_idx] < 0) {
                if (match.input_bufs.size() >= MA_F32V4_MAX_INPUTS) return false;
                const ma_buffer* b = nullptr;
                if (probe_only && st.inputs[src_idx].prior_slot >= 0) {
                    // Prior-stage non-null f32 scratch slots are allocated 256B-aligned on Metal.
                    b = nullptr;
                } else {
                    b = single_nonnull_aligned16_buffer(context, st.inputs[src_idx], slots, rows);
                    if (!b) return false;
                }
                const auto new_idx = static_cast<uint32_t>(match.input_bufs.size());
                input_remap[src_idx] = static_cast<int32_t>(new_idx);
                match.input_bufs.push_back(b);
                if (!probe_only) match.params.inputs[new_idx] = address(b, context);
            }
            inst_fop[i] = MA_F32V4_OP_COLUMN;
            inst_imm[i] = static_cast<uint32_t>(input_remap[src_idx]);
            break;
        }
        case kFoldedScalarF32:
            inst_fop[i] = MA_F32V4_OP_SCALAR;
            inst_imm[i] = static_cast<uint32_t>(ins.imm);
            break;
        case MA_POP_NEG:
            if (ins.t0 != MA_PTYPE_F32) return false;
            inst_fop[i] = MA_F32V4_OP_NEG;
            break;
        case MA_POP_CAST_FLOAT32:
            if (ins.t0 != MA_PTYPE_F32) return false;
            inst_fop[i] = MA_F32V4_OP_CANON;
            break;
        case MA_POP_ADD:
        case MA_POP_SUB:
        case MA_POP_MUL:
        case MA_POP_DIV:
            if (ins.t0 != MA_PTYPE_F32 || ins.t1 != MA_PTYPE_F32) return false;
            inst_fop[i] = ins.op == MA_POP_ADD ? MA_F32V4_OP_ADD
                        : ins.op == MA_POP_SUB ? MA_F32V4_OP_SUB
                        : ins.op == MA_POP_MUL ? MA_F32V4_OP_MUL
                                               : MA_F32V4_OP_DIV;
            break;
        default:
            return false;
        }
    }

    // Track last use of each definition to support tight <= 8 register packing.
    std::array<int32_t, MA_PROJECT_MAX_REGS> active_def{};
    active_def.fill(-1);
    std::vector<uint32_t> rem_uses(insts.size(), 0);
    std::vector<int32_t> src0_def(insts.size(), -1);
    std::vector<int32_t> src1_def(insts.size(), -1);
    for (size_t i = 0; i < insts.size(); ++i) {
        const uint32_t fop = inst_fop[i];
        if (fop >= MA_F32V4_OP_NEG) {
            if (insts[i].r0 >= MA_PROJECT_MAX_REGS || active_def[insts[i].r0] < 0) return false;
            src0_def[i] = active_def[insts[i].r0];
            ++rem_uses[static_cast<size_t>(src0_def[i])];
        }
        if (fop >= MA_F32V4_OP_ADD) {
            if (insts[i].r1 >= MA_PROJECT_MAX_REGS || active_def[insts[i].r1] < 0) return false;
            src1_def[i] = active_def[insts[i].r1];
            ++rem_uses[static_cast<size_t>(src1_def[i])];
        }
        if (insts[i].dst >= MA_PROJECT_MAX_REGS) return false;
        active_def[insts[i].dst] = static_cast<int32_t>(i);
    }
    std::vector<int32_t> out_def(st.outputs.size(), -1);
    std::vector<uint8_t> pinned(insts.size(), 0);
    for (size_t k = 0; k < st.outputs.size(); ++k) {
        const uint32_t sr = st.outputs[k].src_reg;
        if (sr >= MA_PROJECT_MAX_REGS || active_def[sr] < 0) return false;
        out_def[k] = active_def[sr];
        pinned[static_cast<size_t>(out_def[k])] = 1;
    }
    uint32_t free_mask = 0xffu; // 8 float4 registers
    uint32_t peak_reg = 0;
    std::vector<uint32_t> def_reg(insts.size(), 0);
    for (size_t i = 0; i < insts.size(); ++i) {
        uint32_t r0 = 0, r1 = 0;
        if (src0_def[i] >= 0) r0 = def_reg[static_cast<size_t>(src0_def[i])];
        if (src1_def[i] >= 0) r1 = def_reg[static_cast<size_t>(src1_def[i])];
        if (src0_def[i] >= 0 && --rem_uses[static_cast<size_t>(src0_def[i])] == 0 &&
            !pinned[static_cast<size_t>(src0_def[i])]) {
            free_mask |= (1u << r0);
        }
        if (src1_def[i] >= 0 && --rem_uses[static_cast<size_t>(src1_def[i])] == 0 &&
            !pinned[static_cast<size_t>(src1_def[i])]) {
            free_mask |= (1u << r1);
        }
        if (!free_mask) return false;
        const uint32_t dst = static_cast<uint32_t>(std::countr_zero(free_mask));
        free_mask &= ~(1u << dst);
        def_reg[i] = dst;
        if (dst > peak_reg) peak_reg = dst;
        if (rem_uses[i] == 0 && !pinned[i]) free_mask |= (1u << dst);
        const uint32_t op_regs = (inst_fop[i] & 0xffu) | ((dst & 0x3fu) << 8) |
                                 ((r0 & 0x3fu) << 14) | ((r1 & 0x3fu) << 20);
        match.params.insts[i] = {op_regs, inst_imm[i]};
    }
    for (size_t k = 0; k < st.outputs.size(); ++k) {
        match.params.out_regs[k] = def_reg[static_cast<size_t>(out_def[k])];
    }
    match.params.num_inputs = static_cast<uint32_t>(match.input_bufs.size());
    match.params.num_insts = static_cast<uint32_t>(insts.size());
    match.params.num_regs = peak_reg + 1u;
    match.kernel = (match.params.num_regs <= 4u) ? "ma_project_fused_f32_v4_r4" : "ma_project_fused_f32_v4_r8";
    return true;
}

struct JitPreparedStage {
    RetainedJitPso pso;
    JitKernelKind kind = JitKernelKind::Scalar;
    bool needs_status = false;
    MAJitParams params{};
    std::vector<const ma_buffer*> input_bufs;
};

struct SingleChunkBuffers {
    const ma_buffer* values = nullptr;
    const ma_buffer* validity = nullptr;
    bool aligned16 = false;
};

bool resolve_single_chunk_input(ma_context* context, const ProjectInputSpec& inp,
                                const std::vector<SlotStorage>& slots, uint64_t rows,
                                bool probe_only, SingleChunkBuffers& out) {
    out = SingleChunkBuffers{};
    if (inp.prior_slot >= 0) {
        if (probe_only) {
            out.aligned16 = true;
            return true;
        }
        const auto& sb = slots[static_cast<size_t>(inp.prior_slot)];
        if (inp.ptype != MA_PTYPE_VALIDITY_ONLY && !sb.values) return false;
        out.values = sb.values.get();
        out.validity = sb.validity.get();
        const uint64_t align = type_alignment(inp.ptype);
        if (out.values && device_view(out.values, context).offset % align != 0) return false;
        out.aligned16 = (out.values != nullptr && !out.validity &&
                         device_view(out.values, context).offset % 16 == 0);
        return true;
    }
    if (!inp.column || inp.column->schema->layout.kind == LayoutKind::Null) return false;
    bool found = false;
    const uint64_t align = type_alignment(inp.ptype);
    for (const auto& arr_ptr : *inp.column->chunks) {
        if (!arr_ptr || !arr_ptr->length) continue;
        if (found) return false; // multi-chunk stays on Tier 2
        if (static_cast<uint64_t>(arr_ptr->length) != rows) return false;
        out.validity = (!arr_ptr->buffers.empty() && arr_ptr->buffers[0]) ? arr_ptr->buffers[0].get() : nullptr;
        if (inp.ptype != MA_PTYPE_VALIDITY_ONLY) {
            if (arr_ptr->buffers.size() <= 1 || !arr_ptr->buffers[1]) return false;
            out.values = arr_ptr->buffers[1].get();
            const uint64_t off = device_view(out.values, context).offset;
            if (off % align != 0) return false;
            out.aligned16 = (!out.validity && (off % 16 == 0));
        }
        found = true;
    }
    return found;
}

bool is_pure_f32_folded_insts(const std::vector<FoldedInst>& insts) noexcept {
    for (const auto& fi : insts) {
        if (fi.out_t != MA_PTYPE_F32) return false;
        switch (fi.op) {
        case MA_POP_COLUMN:
        case kFoldedScalarF32:
            break;
        case MA_POP_NEG:
        case MA_POP_CAST_FLOAT32:
            if (fi.t0 != MA_PTYPE_F32) return false;
            break;
        case MA_POP_ADD:
        case MA_POP_SUB:
        case MA_POP_MUL:
        case MA_POP_DIV:
            if (fi.t0 != MA_PTYPE_F32 || fi.t1 != MA_PTYPE_F32) return false;
            break;
        default:
            return false;
        }
    }
    return true;
}

bool f32_jit_beats_s3_v4(const std::vector<FoldedInst>& insts, uint32_t num_inputs,
                         uint32_t num_outputs) noexcept {
    // Under MA_JIT=auto, skip async XPC shader compiles when precompiled S3-f32 float4
    // bytecode already saturates DRAM bandwidth (weighted compute ops <= I/O streams).
    // Compute-bound chains (e.g. >=6 ops on 4in+1out, or DIV-heavy DAGs) win >=1.20x with X1.
    uint64_t weighted_ops = 0;
    for (const auto& fi : insts) {
        switch (fi.op) {
        case MA_POP_NEG:
        case MA_POP_ADD:
        case MA_POP_SUB:
        case MA_POP_MUL:
            weighted_ops += 1u;
            break;
        case MA_POP_DIV:
            weighted_ops += 3u;
            break;
        default:
            break;
        }
    }
    return weighted_ops > uint64_t{num_inputs} + uint64_t{num_outputs};
}

std::vector<JitFoldedInst> to_jit_folded(const std::vector<FoldedInst>& insts) {
    std::vector<JitFoldedInst> out;
    out.reserve(insts.size());
    for (const auto& fi : insts) {
        out.push_back({fi.imm, fi.op, fi.dst, fi.r0, fi.r1, fi.r2, fi.out_t, fi.t0, fi.t1, fi.t2, fi.live});
    }
    return out;
}

bool prepare_jit_stage_desc(ma_context* context, uint64_t rows, uint32_t overflow_mode,
                            const ProjectStageSpec& st, const std::vector<FoldedInst>& folded,
                            const std::vector<SlotStorage>& slots, bool has_status_null_cnt,
                            bool assume_outputs_nonnull, bool probe_only,
                            JitStageDesc& desc, MAJitParams* out_params,
                            std::vector<const ma_buffer*>* out_input_bufs) {
    if (!jit_eligible_threshold(rows, folded.size())) return false;
    if (st.inputs.size() > MA_PROJECT_MAX_INPUTS || st.outputs.empty() || st.outputs.size() > MA_PROJECT_MAX_OUTPUTS) {
        return false;
    }
    std::vector<JitInputMeta> in_meta;
    in_meta.reserve(st.inputs.size());
    if (out_params) {
        *out_params = MAJitParams{};
        out_params->rows = rows;
    }
    if (out_input_bufs) out_input_bufs->clear();

    for (size_t i = 0; i < st.inputs.size(); ++i) {
        SingleChunkBuffers sc{};
        if (!resolve_single_chunk_input(context, st.inputs[i], slots, rows, probe_only, sc)) return false;
        in_meta.push_back({st.inputs[i].ptype, sc.validity != nullptr, sc.aligned16});
        if (!probe_only && out_params && out_input_bufs) {
            if (sc.values) {
                out_params->inputs[i] = address(sc.values, context);
                out_input_bufs->push_back(sc.values);
            }
            if (sc.validity) {
                out_params->input_valids[i] = address(sc.validity, context);
                out_input_bufs->push_back(sc.validity);
            }
        }
    }
    if (!probe_only && out_input_bufs && out_input_bufs->size() > max_bound_buffers - 1u) {
        return false; // keep every input tracked in Binding table for async event sync
    }

    std::vector<JitOutputMeta> out_meta;
    out_meta.reserve(st.outputs.size());
    for (size_t k = 0; k < st.outputs.size(); ++k) {
        const auto& o = st.outputs[k];
        bool has_v = false;
        bool cnt_n = false;
        bool al16 = true;
        uint32_t sslot = 0u;
        if (!probe_only && !assume_outputs_nonnull) {
            const auto& sb = slots[o.slot];
            has_v = (sb.validity != nullptr);
            sslot = sb.status_slot;
            cnt_n = has_v && has_status_null_cnt && (sb.status_slot >= 3u);
            if (!sb.values) return false;
            const uint64_t off = device_view(sb.values.get(), context).offset;
            if (off % type_alignment(o.out_type) != 0) return false;
            al16 = !has_v && (off % 16 == 0);
            if (out_params) {
                out_params->outputs[k] = address(sb.values.get(), context);
                out_params->output_valids[k] = has_v ? address(sb.validity.get(), context) : 0ull;
                out_params->out_status_slots[k] = sslot;
            }
        } else if (!assume_outputs_nonnull) {
            has_v = o.can_be_null;
            cnt_n = has_v && has_status_null_cnt && !o.is_temp;
            al16 = !has_v;
        }
        out_meta.push_back({o.src_reg, o.out_type, sslot, has_v, cnt_n, al16});
    }

    const auto jf = to_jit_folded(folded);
    if (!jit_describe_stage(overflow_mode, st.can_error, has_status_null_cnt, in_meta, out_meta, jf, desc)) {
        return false;
    }
    if (out_params) {
        std::memcpy(out_params->lits, desc.lits.data(), sizeof(out_params->lits));
        out_params->has_status = (desc.track_err ? MA_PROJECT_STATUS_ERRORS : 0u) |
                                 (desc.count_nulls ? MA_PROJECT_STATUS_NULL_CNT : 0u);
    }
    return true;
}

void encode_temp_stages(ma_context* context, uint64_t rows, uint32_t overflow_mode,
                        const std::vector<ProjectStageSpec>& pre_stages, std::vector<SlotStorage>& slots,
                        std::vector<MAChunk>& chunk_vec, std::vector<MAProjectFusedParams>& stage_params,
                        std::vector<std::vector<const ma_buffer*>>& stage_temp_binds,
                        std::vector<MTL::Buffer*>& read_resources, std::vector<MTL::Buffer*>& write_resources,
                        bool& any_can_error) {
    const uint64_t bmp_bytes = cpu::bitmap_bytes(rows);
    stage_params.resize(pre_stages.size());
    stage_temp_binds.resize(pre_stages.size());
    for (size_t s = 0; s < pre_stages.size(); ++s) {
        const auto& st = pre_stages[s];
        if (st.can_error) any_can_error = true;
        auto& p = stage_params[s];
        p.rows = rows;
        p.num_inputs = static_cast<uint32_t>(st.inputs.size());
        p.num_insts = static_cast<uint32_t>(st.insts.size());
        p.num_outputs = static_cast<uint32_t>(st.outputs.size());
        p.overflow_mode = overflow_mode;
        p.has_status = st.can_error ? MA_PROJECT_STATUS_ERRORS : 0u;
        p.num_regs = compute_num_regs(st.insts, &st.outputs);
        for (size_t i = 0; i < st.inputs.size(); ++i)
            p.inputs[i] = append_input_chunks(context, rows, st.inputs[i], slots, chunk_vec, read_resources);
        for (size_t i = 0; i < st.insts.size(); ++i)
            p.insts[i] = {st.insts[i].imm, st.insts[i].op_regs, st.insts[i].types};
        for (size_t k = 0; k < st.outputs.size(); ++k) {
            const auto& out = st.outputs[k];
            auto& sb = slots[out.slot];
            sb.out_type = out.out_type;
            sb.can_be_null = out.can_be_null;
            sb.is_temp = true;
            sb.values = scratch(context, value_bytes(out.out_type, rows), Fill::device_unfilled);
            write_resources.push_back(resource(sb.values.get(), context));
            stage_temp_binds[s].push_back(sb.values.get());
            if (out.can_be_null) {
                sb.validity = scratch(context, bmp_bytes, Fill::device_unfilled);
                write_resources.push_back(resource(sb.validity.get(), context));
                stage_temp_binds[s].push_back(sb.validity.get());
            }
            p.outputs[k] = {address(sb.values.get(), context),
                            sb.validity ? address(sb.validity.get(), context) : ma_mutable_address{0},
                            out.src_reg, out.out_type, 2u, 0u};
        }
    }
}
} // namespace

void check_project_input(ma_context* context, const ChunkedView& column, uint32_t ptype) {
    const auto rows = static_cast<uint64_t>(column.offsets->back());
    require_gpu(context, rows);
    if (column.schema->layout.kind == LayoutKind::Null) return;
    const uint64_t align = ptype == MA_PTYPE_VALIDITY_ONLY ? 1 : type_alignment(ptype);
    for (const auto& arr : *column.chunks) {
        if (!arr || !arr->length) continue;
        if (!arr->buffers.empty() && arr->buffers[0])
            (void)device_view(arr->buffers[0].get(), context);
        if (ptype != MA_PTYPE_VALIDITY_ONLY && arr->buffers.size() > 1 && arr->buffers[1]) {
            if (device_view(arr->buffers[1].get(), context).offset % align)
                throw Error(MA_ENOTSUP, "GPU routes require element-aligned value offsets");
        }
    }
}

std::vector<ArrayPtr> project_stages(ma_context* context, uint64_t rows, uint32_t overflow_mode,
                                     uint32_t total_slots, const std::vector<ProjectStageSpec>& stages) {
    require_gpu(context, rows);
    if (stages.empty()) {
        record_gpu(context, 1, 0, 0, 0);
        return {};
    }
    std::vector<SlotStorage> slots(total_slots);
    for (const auto& st : stages) {
        for (const auto& out : st.outputs) {
            auto& sb = slots[out.slot];
            sb.schema = out.schema;
            sb.out_type = out.out_type;
            sb.can_be_null = out.can_be_null;
            sb.is_temp = out.is_temp;
        }
    }
    if (!rows) {
        std::vector<ArrayPtr> empty_res;
        for (uint32_t slot = 0; slot < total_slots; ++slot) {
            if (!slots[slot].is_temp && slots[slot].schema)
                empty_res.push_back(result_array(context, std::move(slots[slot].schema), 0, 0, nullptr, nullptr));
        }
        record_gpu(context, 1, 0, 0, 0);
        return empty_res;
    }

    // Constant-fold scalar casts per stage once for fast-bin and S3-f32 matchers.
    std::vector<std::vector<FoldedInst>> folded_stages(stages.size());
    for (size_t s = 0; s < stages.size(); ++s) {
        folded_stages[s] = fold_scalar_casts(stages[s]);
    }

    // Detect single-stage non-null aligned binary arithmetic or pure-f32 float4
    // fast path before allocating final validity bitmaps (avoids unnecessary
    // bitmap + sync on Arrow columns whose schema is nullable but runtime
    // validity is absent).
    FastBinStage single_fast{};
    const bool is_single_fast = stages.size() == 1 && stages[0].outputs.size() == 1 && !stages[0].outputs[0].is_temp &&
                                match_fast_bin_stage(context, rows, overflow_mode, stages[0], folded_stages[0], slots,
                                                     single_fast);
    FusedF32V4Stage single_f32_v4{};
    const bool all_single_final = stages.size() == 1 &&
                                  std::all_of(stages[0].outputs.begin(), stages[0].outputs.end(),
                                              [](const ProjectOutputSpec& o) { return !o.is_temp; });
    const bool cand_single_f32_v4 = !is_single_fast && all_single_final &&
                                    match_fused_f32_v4_stage(context, rows, stages[0], folded_stages[0], slots,
                                                             single_f32_v4);
    const bool allow_single_jit_f32 =
        !cand_single_f32_v4 || jit_mode() == JitMode::On ||
        f32_jit_beats_s3_v4(folded_stages[0], single_f32_v4.params.num_inputs, single_f32_v4.params.num_outputs);
    JitStageDesc single_jit_f32_desc{};
    MAJitParams single_jit_f32_params{};
    std::vector<const ma_buffer*> single_jit_f32_inbufs;
    RetainedJitPso single_jit_f32_pso;
    bool is_single_jit_f32 = false;
    bool single_jit_f32_enqueued = false;
    if (!is_single_fast && all_single_final && allow_single_jit_f32 &&
        jit_eligible_threshold(rows, folded_stages[0].size())) {
        if (prepare_jit_stage_desc(context, rows, overflow_mode, stages[0], folded_stages[0], slots,
                                   /*has_status_null_cnt=*/false, /*assume_outputs_nonnull=*/true,
                                   /*probe_only=*/false, single_jit_f32_desc, &single_jit_f32_params,
                                   &single_jit_f32_inbufs) &&
            single_jit_f32_desc.kind == JitKernelKind::F32V4) {
            single_jit_f32_enqueued = true;
            single_jit_f32_pso = jit_lookup_or_enqueue(single_jit_f32_desc, /*enqueue_if_missing=*/true);
            is_single_jit_f32 = static_cast<bool>(single_jit_f32_pso);
        }
    }
    const bool is_single_f32_v4 = cand_single_f32_v4 && !is_single_jit_f32;
    if (is_single_fast) {
        auto& sb = slots[stages[0].outputs[0].slot];
        sb.can_be_null = false;
    } else if (is_single_jit_f32 || is_single_f32_v4) {
        for (const auto& out : stages[0].outputs) {
            slots[out.slot].can_be_null = false;
        }
    }

    const uint64_t bmp_bytes = cpu::bitmap_bytes(rows);
    uint64_t reserved_cap = 0;
    uint32_t num_nullable_finals = 0;
    for (uint32_t slot = 0; slot < total_slots; ++slot) {
        auto& sb = slots[slot];
        if (sb.is_temp || !sb.schema) continue;
        reserved_cap = cpu::add(reserved_cap, padded_capacity(value_bytes(sb.out_type, rows), context),
                                "projection output capacity overflow");
        if (sb.can_be_null) {
            reserved_cap = cpu::add(reserved_cap, padded_capacity(bmp_bytes, context),
                                    "projection output capacity overflow");
            sb.status_slot = 3u + num_nullable_finals++;
        }
    }
    auto reservation = reserve(context, reserved_cap);
    std::vector<const ma_buffer*> async_outputs;
    std::vector<MTL::Buffer*> write_resources;
    for (uint32_t slot = 0; slot < total_slots; ++slot) {
        auto& sb = slots[slot];
        if (sb.is_temp || !sb.schema) continue;
        sb.values = allocate_reserved(context, reservation, value_bytes(sb.out_type, rows), Fill::device_unfilled);
        async_outputs.push_back(sb.values.get());
        write_resources.push_back(resource(sb.values.get(), context));
        if (sb.can_be_null) {
            sb.validity = allocate_reserved(context, reservation, bmp_bytes, Fill::device_unfilled);
            async_outputs.push_back(sb.validity.get());
            write_resources.push_back(resource(sb.validity.get(), context));
        }
    }

    if (is_single_fast) {
        auto& sb = slots[stages[0].outputs[0].slot];
        if (device_view(sb.values.get(), context).offset % 16 == 0) {
            single_fast.out_buf = sb.values.get();
            const bool checked = (single_fast.params.flags & MA_PROJECT_BIN_CHECKED) != 0u;
            BufferPtr status_buf;
            if (checked) status_buf = scratch(context, 3u * sizeof(uint32_t), Fill::device_zero);
            const uint64_t vec_items = (rows + single_fast.elems_per_thread - 1) / single_fast.elems_per_thread;
            const uint64_t vec_grid = groups(vec_items, MA_GPU_THREADS);
            {
                Batch batch(context);
                if (single_fast.needs_status) {
                    const Binding status_bind =
                        status_buf ? bind_new(status_buf, context) : bind_view(single_fast.out_buf, context);
                    batch.dispatch(single_fast.kernel, single_fast.params,
                                   {bind_view(single_fast.lhs_buf, context), bind_view(single_fast.rhs_buf, context),
                                    bind_view(single_fast.out_buf, context), status_bind},
                                   vec_grid);
                } else {
                    batch.dispatch(single_fast.kernel, single_fast.params,
                                   {bind_view(single_fast.lhs_buf, context), bind_view(single_fast.rhs_buf, context),
                                    bind_view(single_fast.out_buf, context)},
                                   vec_grid);
                }
                if (!checked) {
                    batch.commit_async(async_outputs);
                    std::vector<ArrayPtr> res;
                    res.push_back(result_array(context, std::move(sb.schema), static_cast<int64_t>(rows), 0, nullptr,
                                               std::move(sb.values)));
                    record_gpu(context, 1, 0, 0, 0);
                    return res;
                }
                batch.commit_and_wait();
            }
            uint32_t words[3]{};
            std::memcpy(words, read(status_buf.get(), context).data, sizeof(words));
            check_error_words(words[0], words[1]);
            std::vector<ArrayPtr> res;
            res.push_back(result_array(context, std::move(sb.schema), static_cast<int64_t>(rows), 0, nullptr,
                                       std::move(sb.values)));
            record_gpu(context, 1, 0, 0, 0);
            return res;
        }
    }

    if (is_single_jit_f32) {
        bool all_aligned = true;
        for (size_t k = 0; k < stages[0].outputs.size(); ++k) {
            const auto& sb = slots[stages[0].outputs[k].slot];
            if (device_view(sb.values.get(), context).offset % 16 != 0) {
                all_aligned = false;
                break;
            }
            single_jit_f32_params.outputs[k] = address(sb.values.get(), context);
        }
        if (all_aligned) {
            std::vector<MTL::Buffer*> j_reads;
            j_reads.reserve(single_jit_f32_inbufs.size());
            std::vector<Binding> j_binds;
            j_binds.reserve(single_jit_f32_inbufs.size());
            for (const ma_buffer* b : single_jit_f32_inbufs) {
                j_reads.push_back(resource(b, context));
                j_binds.push_back(bind(b, context));
            }
            const uint64_t vec_grid = groups((rows + 3u) / 4u, MA_GPU_THREADS);
            {
                Batch batch(context);
                if (!j_reads.empty()) batch.use(j_reads, MTL::ResourceUsageRead);
                if (!write_resources.empty()) batch.use(write_resources, MTL::ResourceUsageWrite);
                batch.dispatch(single_jit_f32_pso.get(), single_jit_f32_params, j_binds, vec_grid);
                batch.commit_async(async_outputs);
            }
            std::vector<ArrayPtr> res;
            for (uint32_t slot = 0; slot < total_slots; ++slot) {
                auto& sb = slots[slot];
                if (sb.is_temp || !sb.schema) continue;
                res.push_back(result_array(context, std::move(sb.schema), static_cast<int64_t>(rows), 0, nullptr,
                                           std::move(sb.values)));
            }
            record_gpu(context, 1, 0, 0, 0);
            return res;
        }
    }

    if (is_single_f32_v4) {
        bool all_aligned = true;
        for (size_t k = 0; k < stages[0].outputs.size(); ++k) {
            const auto& sb = slots[stages[0].outputs[k].slot];
            if (device_view(sb.values.get(), context).offset % 16 != 0) {
                all_aligned = false;
                break;
            }
            single_f32_v4.params.outputs[k] = address(sb.values.get(), context);
        }
        if (all_aligned) {
            std::vector<MTL::Buffer*> f32_reads;
            f32_reads.reserve(single_f32_v4.input_bufs.size());
            for (const ma_buffer* b : single_f32_v4.input_bufs) f32_reads.push_back(resource(b, context));
            std::vector<Binding> f32_binds;
            f32_binds.reserve(std::min<size_t>(single_f32_v4.input_bufs.size(), max_bound_buffers));
            for (const ma_buffer* b : single_f32_v4.input_bufs) {
                if (f32_binds.size() < max_bound_buffers) f32_binds.push_back(bind(b, context));
            }
            const uint64_t vec_items = (rows + 3u) / 4u;
            const uint64_t vec_grid = groups(vec_items, MA_GPU_THREADS);
            {
                Batch batch(context);
                if (!f32_reads.empty()) batch.use(f32_reads, MTL::ResourceUsageRead);
                if (!write_resources.empty()) batch.use(write_resources, MTL::ResourceUsageWrite);
                batch.dispatch(single_f32_v4.kernel, single_f32_v4.params, f32_binds, vec_grid);
                batch.commit_async(async_outputs);
            }
            std::vector<ArrayPtr> res;
            res.reserve(total_slots);
            for (uint32_t slot = 0; slot < total_slots; ++slot) {
                auto& sb = slots[slot];
                if (!sb.is_temp && sb.schema) {
                    res.push_back(result_array(context, std::move(sb.schema), static_cast<int64_t>(rows), 0, nullptr,
                                               std::move(sb.values)));
                }
            }
            record_gpu(context, 1, 0, 0, 0);
            return res;
        }
    }

    std::vector<MAChunk> chunk_vec;
    std::vector<MTL::Buffer*> read_resources;
    std::vector<MAProjectFusedParams> stage_params(stages.size());
    std::vector<std::vector<const ma_buffer*>> stage_temp_binds(stages.size());
    std::vector<std::optional<FastBinStage>> stage_fast(stages.size());
    std::vector<std::optional<JitPreparedStage>> stage_jit(stages.size());
    std::vector<std::optional<FusedF32V4Stage>> stage_f32_v4(stages.size());
    bool any_can_error = false;
    for (size_t s = 0; s < stages.size(); ++s) {
        const auto& st = stages[s];
        if (st.can_error) any_can_error = true;
        auto& p = stage_params[s];
        p.rows = rows;
        p.num_inputs = static_cast<uint32_t>(st.inputs.size());
        p.num_insts = static_cast<uint32_t>(st.insts.size());
        p.num_outputs = static_cast<uint32_t>(st.outputs.size());
        p.overflow_mode = overflow_mode;
        p.has_status = st.can_error ? MA_PROJECT_STATUS_ERRORS : 0u;
        p.num_regs = compute_num_regs(st.insts, &st.outputs);

        // Checked temp stages must emit a validity bitmap so an overflowed row becomes
        // NULL (not a wrapped/zeroed value) before any downstream stage reads it as a divisor.
        const bool temp_err_null = st.can_error && (overflow_mode == MA_OVERFLOW_CHECKED);
        FastBinStage fb{};
        if (!st.outputs.empty() &&
            (st.outputs[0].is_temp ? !temp_err_null : !slots[st.outputs[0].slot].can_be_null) &&
            match_fast_bin_stage(context, rows, overflow_mode, st, folded_stages[s], slots, fb)) {
            const auto& out = st.outputs[0];
            auto& sb = slots[out.slot];
            if (out.is_temp && !sb.values) {
                sb.values = scratch(context, value_bytes(out.out_type, rows), Fill::device_unfilled);
                write_resources.push_back(resource(sb.values.get(), context));
                stage_temp_binds[s].push_back(sb.values.get());
            }
            if (device_view(sb.values.get(), context).offset % 16 == 0) {
                if (out.is_temp) sb.can_be_null = false;
                fb.out_buf = sb.values.get();
                stage_fast[s] = fb;
                continue;
            }
        }

        FusedF32V4Stage f32s{};
        const bool all_out_nonnull = std::all_of(st.outputs.begin(), st.outputs.end(),
                                                 [&](const ProjectOutputSpec& o) {
                                                     return o.is_temp || !slots[o.slot].can_be_null;
                                                 });
        const bool cand_f32_v4 = !st.outputs.empty() && all_out_nonnull &&
                                 match_fused_f32_v4_stage(context, rows, st, folded_stages[s], slots, f32s);
        const bool allow_stage_jit =
            !cand_f32_v4 || jit_mode() == JitMode::On ||
            f32_jit_beats_s3_v4(folded_stages[s], f32s.params.num_inputs, f32s.params.num_outputs);

        if (!st.outputs.empty() && allow_stage_jit &&
            !(single_jit_f32_enqueued && s == 0 && stages.size() == 1) &&
            jit_eligible_threshold(rows, folded_stages[s].size())) {
            // Only omit temp-slot validity bitmaps when every input is non-null 16B-aligned f32
            // AND every instruction is a pure f32 op (e.g. wrap-mode integer DIV can synthesize NULLs).
            const bool pure_f32_nonnull =
                !st.can_error &&
                is_pure_f32_folded_insts(folded_stages[s]) &&
                std::all_of(st.inputs.begin(), st.inputs.end(), [&](const ProjectInputSpec& inp) {
                    SingleChunkBuffers sc{};
                    return inp.ptype == MA_PTYPE_F32 &&
                           resolve_single_chunk_input(context, inp, slots, rows, false, sc) &&
                           sc.aligned16;
                }) &&
                std::all_of(st.outputs.begin(), st.outputs.end(), [&](const ProjectOutputSpec& o) {
                    return o.out_type == MA_PTYPE_F32 && (o.is_temp || !slots[o.slot].can_be_null);
                });
            // Describe stage without prematurely allocating temp buffers (Call #1 falls through
            // to S3-f32 / bytecode VM cleanly with zero stale temp bindings or unwritten bitmaps).
            JitStageDesc jdesc{};
            MAJitParams jparams{};
            std::vector<const ma_buffer*> jinbufs;
            bool inputs_ok = true;
            std::vector<JitInputMeta> in_meta;
            in_meta.reserve(st.inputs.size());
            jparams.rows = rows;
            for (size_t i = 0; i < st.inputs.size(); ++i) {
                SingleChunkBuffers sc{};
                if (!resolve_single_chunk_input(context, st.inputs[i], slots, rows, false, sc)) {
                    inputs_ok = false;
                    break;
                }
                in_meta.push_back({st.inputs[i].ptype, sc.validity != nullptr, sc.aligned16});
                if (sc.values) {
                    jparams.inputs[i] = address(sc.values, context);
                    jinbufs.push_back(sc.values);
                }
                if (sc.validity) {
                    jparams.input_valids[i] = address(sc.validity, context);
                    jinbufs.push_back(sc.validity);
                }
            }
            if (inputs_ok && jinbufs.size() <= max_bound_buffers - 1u) {
                std::vector<JitOutputMeta> out_meta;
                out_meta.reserve(st.outputs.size());
                bool outs_ok = true;
                for (const auto& o : st.outputs) {
                    const auto& sb = slots[o.slot];
                    bool has_v = o.is_temp ? ((!pure_f32_nonnull && o.can_be_null) || temp_err_null)
                                           : (sb.validity != nullptr);
                    bool cnt_n = !o.is_temp && has_v && num_nullable_finals > 0 && (sb.status_slot >= 3u);
                    bool al16 = !has_v;
                    if (!o.is_temp) {
                        if (!sb.values) { outs_ok = false; break; }
                        const uint64_t off = device_view(sb.values.get(), context).offset;
                        if (off % type_alignment(o.out_type) != 0) { outs_ok = false; break; }
                        al16 = !has_v && (off % 16 == 0);
                    }
                    out_meta.push_back({o.src_reg, o.out_type, sb.status_slot, has_v, cnt_n, al16});
                }
                if (outs_ok &&
                    jit_describe_stage(overflow_mode, st.can_error, num_nullable_finals > 0,
                                       in_meta, out_meta, to_jit_folded(folded_stages[s]), jdesc)) {
                    auto jpso = jit_lookup_or_enqueue(jdesc, /*enqueue_if_missing=*/true);
                    if (jpso) {
                        bool temp_aligned = true;
                        for (size_t k = 0; k < st.outputs.size(); ++k) {
                            const auto& out = st.outputs[k];
                            auto& sb = slots[out.slot];
                            const bool want_v = out_meta[k].has_validity;
                            if (out.is_temp) {
                                if (!sb.values) {
                                    sb.values = scratch(context, value_bytes(out.out_type, rows), Fill::device_unfilled);
                                    write_resources.push_back(resource(sb.values.get(), context));
                                    stage_temp_binds[s].push_back(sb.values.get());
                                }
                                if (want_v && !sb.validity) {
                                    sb.validity = scratch(context, bmp_bytes, Fill::device_unfilled);
                                    write_resources.push_back(resource(sb.validity.get(), context));
                                    stage_temp_binds[s].push_back(sb.validity.get());
                                }
                            }
                            const uint64_t off = device_view(sb.values.get(), context).offset;
                            if ((jdesc.kind == JitKernelKind::F32V4 && off % 16 != 0) ||
                                (off % type_alignment(out.out_type) != 0)) {
                                temp_aligned = false;
                                break;
                            }
                            jparams.outputs[k] = address(sb.values.get(), context);
                            jparams.output_valids[k] = (want_v && sb.validity) ? address(sb.validity.get(), context) : 0ull;
                            jparams.out_status_slots[k] = sb.status_slot;
                        }
                        if (temp_aligned) {
                            for (size_t k = 0; k < st.outputs.size(); ++k) {
                                if (st.outputs[k].is_temp && !out_meta[k].has_validity) {
                                    slots[st.outputs[k].slot].can_be_null = false;
                                }
                            }
                            std::memcpy(jparams.lits, jdesc.lits.data(), sizeof(jparams.lits));
                            jparams.has_status = (jdesc.track_err ? MA_PROJECT_STATUS_ERRORS : 0u) |
                                                 (jdesc.count_nulls ? MA_PROJECT_STATUS_NULL_CNT : 0u);
                            for (const ma_buffer* b : jinbufs) read_resources.push_back(resource(b, context));
                            stage_jit[s] = JitPreparedStage{std::move(jpso), jdesc.kind, jdesc.needs_status,
                                                            jparams, std::move(jinbufs)};
                            continue;
                        }
                    }
                }
            }
        }

        if (cand_f32_v4) {
            bool aligned_ok = true;
            for (size_t k = 0; k < st.outputs.size(); ++k) {
                const auto& out = st.outputs[k];
                auto& sb = slots[out.slot];
                if (out.is_temp && !sb.values) {
                    sb.values = scratch(context, value_bytes(out.out_type, rows), Fill::device_unfilled);
                    write_resources.push_back(resource(sb.values.get(), context));
                    stage_temp_binds[s].push_back(sb.values.get());
                }
                if (device_view(sb.values.get(), context).offset % 16 != 0) {
                    aligned_ok = false;
                    break;
                }
                f32s.params.outputs[k] = address(sb.values.get(), context);
            }
            if (aligned_ok) {
                for (const auto& out : st.outputs) {
                    if (out.is_temp) slots[out.slot].can_be_null = false;
                }
                for (const ma_buffer* b : f32s.input_bufs) read_resources.push_back(resource(b, context));
                stage_f32_v4[s] = std::move(f32s);
                continue;
            }
        }

        for (size_t i = 0; i < st.inputs.size(); ++i)
            p.inputs[i] = append_input_chunks(context, rows, st.inputs[i], slots, chunk_vec, read_resources);
        for (size_t i = 0; i < st.insts.size(); ++i)
            p.insts[i] = {st.insts[i].imm, st.insts[i].op_regs, st.insts[i].types};
        for (size_t k = 0; k < st.outputs.size(); ++k) {
            const auto& out = st.outputs[k];
            auto& sb = slots[out.slot];
            if (out.is_temp) {
                if (!sb.values) {
                    sb.values = scratch(context, value_bytes(out.out_type, rows), Fill::device_unfilled);
                    write_resources.push_back(resource(sb.values.get(), context));
                    stage_temp_binds[s].push_back(sb.values.get());
                }
                if ((out.can_be_null || temp_err_null) && !sb.validity) {
                    sb.validity = scratch(context, bmp_bytes, Fill::device_unfilled);
                    write_resources.push_back(resource(sb.validity.get(), context));
                    stage_temp_binds[s].push_back(sb.validity.get());
                }
            } else if (sb.can_be_null) {
                p.has_status |= MA_PROJECT_STATUS_NULL_CNT;
            }
            p.outputs[k] = {address(sb.values.get(), context),
                            sb.validity ? address(sb.validity.get(), context) : ma_mutable_address{0},
                            out.src_reg, out.out_type, sb.status_slot, 0u};
        }
    }

    auto all_chunks = upload_chunks(context, chunk_vec);
    const bool has_temps = std::any_of(slots.begin(), slots.end(), [](const SlotStorage& s) { return s.is_temp; });
    const bool need_sync = any_can_error || num_nullable_finals > 0 || has_temps;
    const uint32_t status_count = 3u + num_nullable_finals;
    BufferPtr status_buf;
    if (any_can_error || num_nullable_finals > 0)
        status_buf = scratch(context, status_count * sizeof(uint32_t), Fill::device_zero);

    const Binding chunks_bind = bind_new(all_chunks, context);
    const Binding status_bind = status_buf ? bind_new(status_buf, context) : chunks_bind;
    const uint64_t grid = groups(rows, MA_GPU_THREADS);
    {
        Batch batch(context);
        if (!read_resources.empty()) batch.use(read_resources, MTL::ResourceUsageRead);
        if (!write_resources.empty()) batch.use(write_resources, MTL::ResourceUsageWrite);
        for (size_t s = 0; s < stages.size(); ++s) {
            if (stage_fast[s]) {
                const auto& fb = *stage_fast[s];
                const uint64_t vec_items = (rows + fb.elems_per_thread - 1) / fb.elems_per_thread;
                const uint64_t vec_grid = groups(vec_items, MA_GPU_THREADS);
                if (fb.needs_status) {
                    batch.dispatch(fb.kernel, fb.params,
                                   {bind_view(fb.lhs_buf, context), bind_view(fb.rhs_buf, context),
                                    bind_view(fb.out_buf, context), status_bind},
                                   vec_grid);
                } else {
                    batch.dispatch(fb.kernel, fb.params,
                                   {bind_view(fb.lhs_buf, context), bind_view(fb.rhs_buf, context),
                                    bind_view(fb.out_buf, context)},
                                   vec_grid);
                }
                continue;
            }
            if (stage_jit[s]) {
                const auto& js = *stage_jit[s];
                std::vector<Binding> jbinds;
                if (js.needs_status) jbinds.push_back(status_bind);
                for (const ma_buffer* b : js.input_bufs) {
                    if (jbinds.size() < max_bound_buffers) jbinds.push_back(bind(b, context));
                }
                for (const ma_buffer* tb : stage_temp_binds[s]) {
                    if (jbinds.size() < max_bound_buffers) jbinds.push_back(bind(tb, context));
                }
                const uint64_t jgrid = (js.kind == JitKernelKind::F32V4)
                    ? groups((rows + 3u) / 4u, MA_GPU_THREADS)
                    : grid;
                batch.dispatch(js.pso.get(), js.params, jbinds, jgrid);
                continue;
            }
            if (stage_f32_v4[s]) {
                const auto& f32s = *stage_f32_v4[s];
                std::vector<Binding> f32_binds;
                for (const ma_buffer* b : f32s.input_bufs) {
                    if (f32_binds.size() < max_bound_buffers) f32_binds.push_back(bind(b, context));
                }
                for (const ma_buffer* tb : stage_temp_binds[s]) {
                    if (f32_binds.size() < max_bound_buffers) f32_binds.push_back(bind(tb, context));
                }
                const uint64_t vec_items = (rows + 3u) / 4u;
                const uint64_t vec_grid = groups(vec_items, MA_GPU_THREADS);
                batch.dispatch(f32s.kernel, f32s.params, f32_binds, vec_grid);
                continue;
            }
            std::vector<Binding> binds{chunks_bind, status_bind};
            for (const ma_buffer* tb : stage_temp_binds[s]) {
                if (binds.size() < max_bound_buffers) binds.push_back(bind(tb, context));
            }
            const bool track_err = (stage_params[s].has_status & MA_PROJECT_STATUS_ERRORS) != 0u &&
                                   (overflow_mode == 0u);
            batch.dispatch(project_fused_kernel_name(stage_params[s].num_regs, track_err),
                           stage_params[s], binds, grid);
        }
        if (!need_sync) {
            batch.commit_async(async_outputs);
            std::vector<ArrayPtr> res;
            res.reserve(total_slots);
            for (uint32_t slot = 0; slot < total_slots; ++slot) {
                auto& sb = slots[slot];
                if (!sb.is_temp && sb.schema)
                    res.push_back(result_array(context, std::move(sb.schema), static_cast<int64_t>(rows), 0, nullptr,
                                               std::move(sb.values)));
            }
            record_gpu(context, 1, 0, 0, 0);
            return res;
        }
        batch.commit_and_wait();
    }

    std::vector<uint32_t> status_words(status_count, 0);
    if (status_buf)
        std::memcpy(status_words.data(), read(status_buf.get(), context).data, status_count * sizeof(uint32_t));
    check_error_words(status_words[0], status_words[1]);

    std::vector<ArrayPtr> res;
    res.reserve(total_slots);
    for (uint32_t slot = 0; slot < total_slots; ++slot) {
        auto& sb = slots[slot];
        if (sb.is_temp || !sb.schema) continue;
        const uint64_t nulls = sb.can_be_null ? status_words[sb.status_slot] : 0;
        if (!nulls) sb.validity.reset();
        res.push_back(result_array(context, std::move(sb.schema), static_cast<int64_t>(rows),
                                   static_cast<int64_t>(nulls), std::move(sb.validity), std::move(sb.values)));
    }
    record_gpu(context, 1, 0, 0, 0);
    return res;
}

PreparedExprFilter encode_expr_filter_words(ma_context* context, uint64_t rows, uint32_t mode, bool nullable_root,
                                            const ExprFilterPlan& expr, const BufferPtr& selected_words,
                                            const BufferPtr& flags, const BufferPtr& mask_validity, Batch& batch,
                                            const BufferPtr* inline_null_cols, const BufferPtr* inline_null_counts,
                                            uint32_t inline_null_col_count) {
    PreparedExprFilter prep;
    std::vector<SlotStorage> slots(expr.total_slots);
    std::vector<MAChunk> chunk_vec;
    std::vector<MTL::Buffer*> read_resources;
    std::vector<MTL::Buffer*> write_resources;
    std::vector<MAProjectFusedParams> pre_params;
    std::vector<std::vector<const ma_buffer*>> pre_binds;
    bool any_can_error = expr.can_error;

    if (!expr.pre_stages.empty()) {
        encode_temp_stages(context, rows, expr.overflow_mode, expr.pre_stages, slots, chunk_vec, pre_params, pre_binds,
                           read_resources, write_resources, any_can_error);
    }

    MAExprFilterParams p{};
    p.rows = rows;
    p.num_inputs = static_cast<uint32_t>(expr.inputs.size());
    p.num_insts = static_cast<uint32_t>(expr.insts.size());
    p.pred_reg = expr.pred_reg;
    p.overflow_mode = expr.overflow_mode;
    p.emit_nulls = mode == MA_NULL_SELECTION_EMIT_NULL ? 1u : 0u;
    p.write_mask_validity = mask_validity ? 1u : 0u;
    const bool check_null_emit = (mode == MA_NULL_SELECTION_EMIT_NULL) && !nullable_root && expr.can_be_null;
    p.has_status = (any_can_error ? MA_PROJECT_STATUS_ERRORS : 0u) |
                   (check_null_emit ? MA_PROJECT_STATUS_NULL_EMIT : 0u);
    p.grid_groups = static_cast<uint32_t>(groups(rows, MA_GPU_THREADS));
    p.num_regs = compute_num_regs(expr.insts, nullptr, expr.pred_reg);
    const bool use_inline_nulls = inline_null_col_count > 0 && inline_null_cols && *inline_null_cols &&
                                  inline_null_counts && *inline_null_counts;
    p.inline_null_cols = use_inline_nulls ? inline_null_col_count : 0u;
    for (size_t i = 0; i < expr.inputs.size(); ++i)
        p.inputs[i] = append_input_chunks(context, rows, expr.inputs[i], slots, chunk_vec, read_resources);
    for (size_t i = 0; i < expr.insts.size(); ++i)
        p.insts[i] = {expr.insts[i].imm, expr.insts[i].op_regs, expr.insts[i].types};

    prep.all_chunks = upload_chunks(context, chunk_vec);
    prep.has_status = p.has_status != 0u;
    prep.check_null_emit = check_null_emit;
    if (prep.has_status) prep.status_buf = scratch(context, 3 * sizeof(uint32_t), Fill::device_zero);
    for (auto& sb : slots) {
        if (sb.values) prep.temp_buffers.push_back(std::move(sb.values));
        if (sb.validity) prep.temp_buffers.push_back(std::move(sb.validity));
    }

    if (!read_resources.empty()) batch.use(read_resources, MTL::ResourceUsageRead);
    if (!write_resources.empty()) batch.use(write_resources, MTL::ResourceUsageWrite);

    const Binding chunks_bind = bind_new(prep.all_chunks, context);
    const Binding status_bind = prep.status_buf ? bind_new(prep.status_buf, context) : chunks_bind;
    const uint64_t grid = groups(rows, MA_GPU_THREADS);
    for (size_t s = 0; s < pre_params.size(); ++s) {
        std::vector<Binding> binds{chunks_bind, status_bind};
        for (const ma_buffer* tb : pre_binds[s]) {
            if (binds.size() < max_bound_buffers) binds.push_back(bind(tb, context));
        }
        const bool pre_err = (pre_params[s].has_status & MA_PROJECT_STATUS_ERRORS) != 0u && (expr.overflow_mode == 0u);
        batch.dispatch(project_fused_kernel_name(pre_params[s].num_regs, pre_err), pre_params[s], binds, grid);
    }

    const Binding mask_bind = mask_validity ? bind_new(mask_validity, context) : bind_new(selected_words, context);
    const Binding null_cols_bind = use_inline_nulls ? bind_new(*inline_null_cols, context) : chunks_bind;
    const Binding null_counts_bind = use_inline_nulls ? bind_new(*inline_null_counts, context) : status_bind;
    const bool filt_err = (p.has_status & MA_PROJECT_STATUS_ERRORS) != 0u && (expr.overflow_mode == 0u);
    batch.dispatch(expr_filter_kernel_name(p.num_regs, filt_err), p,
                   {chunks_bind, bind_new(selected_words, context), bind_new(flags, context), mask_bind, status_bind,
                    null_cols_bind, null_counts_bind},
                   grid);
    return prep;
}

PreparedExprFilter encode_expr_filter_words_u32(ma_context* context, uint64_t rows, uint32_t mode, bool nullable_root,
                                                const ExprFilterPlan& expr, const BufferPtr& selected_words,
                                                const BufferPtr& counts_u32, const BufferPtr& mask_validity,
                                                Batch& batch) {
    PreparedExprFilter prep;
    std::vector<SlotStorage> slots(expr.total_slots);
    std::vector<MAChunk> chunk_vec;
    std::vector<MTL::Buffer*> read_resources;
    std::vector<MTL::Buffer*> write_resources;
    std::vector<MAProjectFusedParams> pre_params;
    std::vector<std::vector<const ma_buffer*>> pre_binds;
    bool any_can_error = expr.can_error;

    if (!expr.pre_stages.empty()) {
        encode_temp_stages(context, rows, expr.overflow_mode, expr.pre_stages, slots, chunk_vec, pre_params, pre_binds,
                           read_resources, write_resources, any_can_error);
    }

    MAExprFilterParams p{};
    p.rows = rows;
    p.num_inputs = static_cast<uint32_t>(expr.inputs.size());
    p.num_insts = static_cast<uint32_t>(expr.insts.size());
    p.pred_reg = expr.pred_reg;
    p.overflow_mode = expr.overflow_mode;
    p.emit_nulls = mode == MA_NULL_SELECTION_EMIT_NULL ? 1u : 0u;
    p.write_mask_validity = mask_validity ? 1u : 0u;
    const bool check_null_emit = (mode == MA_NULL_SELECTION_EMIT_NULL) && !nullable_root && expr.can_be_null;
    const bool track_err_status = any_can_error || check_null_emit;
    p.has_status = (any_can_error ? MA_PROJECT_STATUS_ERRORS : 0u) |
                   (check_null_emit ? MA_PROJECT_STATUS_NULL_EMIT : 0u) |
                   MA_PROJECT_STATUS_COUNTS_U32;
    p.grid_groups = static_cast<uint32_t>(groups(rows, MA_GPU_THREADS));
    p.num_regs = compute_num_regs(expr.insts, nullptr, expr.pred_reg);
    for (size_t i = 0; i < expr.inputs.size(); ++i)
        p.inputs[i] = append_input_chunks(context, rows, expr.inputs[i], slots, chunk_vec, read_resources);
    for (size_t i = 0; i < expr.insts.size(); ++i)
        p.insts[i] = {expr.insts[i].imm, expr.insts[i].op_regs, expr.insts[i].types};

    prep.all_chunks = upload_chunks(context, chunk_vec);
    prep.has_status = track_err_status;
    prep.check_null_emit = check_null_emit;
    if (prep.has_status) prep.status_buf = scratch(context, 3 * sizeof(uint32_t), Fill::device_zero);
    for (auto& sb : slots) {
        if (sb.values) prep.temp_buffers.push_back(std::move(sb.values));
        if (sb.validity) prep.temp_buffers.push_back(std::move(sb.validity));
    }

    if (!read_resources.empty()) batch.use(read_resources, MTL::ResourceUsageRead);
    if (!write_resources.empty()) batch.use(write_resources, MTL::ResourceUsageWrite);

    const Binding chunks_bind = bind_new(prep.all_chunks, context);
    const Binding status_bind = prep.status_buf ? bind_new(prep.status_buf, context) : chunks_bind;
    const uint64_t grid = groups(rows, MA_GPU_THREADS);
    for (size_t s = 0; s < pre_params.size(); ++s) {
        std::vector<Binding> binds{chunks_bind, status_bind};
        for (const ma_buffer* tb : pre_binds[s]) {
            if (binds.size() < max_bound_buffers) binds.push_back(bind(tb, context));
        }
        const bool pre_err = (pre_params[s].has_status & MA_PROJECT_STATUS_ERRORS) != 0u && (expr.overflow_mode == 0u);
        batch.dispatch(project_fused_kernel_name(pre_params[s].num_regs, pre_err), pre_params[s], binds, grid);
    }

    const Binding mask_bind = mask_validity ? bind_new(mask_validity, context) : bind_new(selected_words, context);
    const bool filt_err = any_can_error && (expr.overflow_mode == 0u);
    batch.dispatch(expr_filter_kernel_name(p.num_regs, filt_err), p,
                   {chunks_bind, bind_new(selected_words, context), bind_new(counts_u32, context), mask_bind,
                    status_bind, chunks_bind, status_bind},
                   grid);
    return prep;
}

void check_expr_filter_status(ma_context* context, const PreparedExprFilter& prepared) {
    if (!prepared.has_status || !prepared.status_buf) return;
    uint32_t words[3]{};
    std::memcpy(words, read(prepared.status_buf.get(), context).data, sizeof(words));
    check_error_words(words[0], words[1], prepared.check_null_emit ? words[2] : 0u);
}

uint64_t count_expr(ma_context* context, uint64_t rows, const ExprFilterPlan& expr) {
    require_gpu(context, rows);
    if (!rows) {
        record_gpu(context, 1, 0, 0, 0);
        return 0;
    }

    std::vector<SlotStorage> slots(expr.total_slots);
    std::vector<MAChunk> chunk_vec;
    std::vector<MTL::Buffer*> read_resources;
    std::vector<MTL::Buffer*> write_resources;
    std::vector<MAProjectFusedParams> pre_params;
    std::vector<std::vector<const ma_buffer*>> pre_binds;
    bool any_can_error = expr.can_error;

    if (!expr.pre_stages.empty()) {
        encode_temp_stages(context, rows, expr.overflow_mode, expr.pre_stages, slots, chunk_vec, pre_params, pre_binds,
                           read_resources, write_resources, any_can_error);
    }

    const uint64_t grid_groups = std::min<uint64_t>(groups(rows, MA_GPU_THREADS), 1024);
    MAExprFilterParams p{};
    p.rows = rows;
    p.num_inputs = static_cast<uint32_t>(expr.inputs.size());
    p.num_insts = static_cast<uint32_t>(expr.insts.size());
    p.pred_reg = expr.pred_reg;
    p.overflow_mode = expr.overflow_mode;
    p.has_status = any_can_error ? MA_PROJECT_STATUS_ERRORS : 0u;
    p.grid_groups = static_cast<uint32_t>(grid_groups);
    p.num_regs = compute_num_regs(expr.insts, nullptr, expr.pred_reg);
    for (size_t i = 0; i < expr.inputs.size(); ++i)
        p.inputs[i] = append_input_chunks(context, rows, expr.inputs[i], slots, chunk_vec, read_resources);
    for (size_t i = 0; i < expr.insts.size(); ++i)
        p.insts[i] = {expr.insts[i].imm, expr.insts[i].op_regs, expr.insts[i].types};

    auto all_chunks = upload_chunks(context, chunk_vec);
    auto status_buf = scratch(context, 3 * sizeof(uint32_t), Fill::device_zero);
    const Binding chunks_bind = bind_new(all_chunks, context);
    const Binding status_bind = bind_new(status_buf, context);
    {
        Batch batch(context);
        if (!read_resources.empty()) batch.use(read_resources, MTL::ResourceUsageRead);
        if (!write_resources.empty()) batch.use(write_resources, MTL::ResourceUsageWrite);
        if (!pre_params.empty()) {
            const uint64_t full_grid = groups(rows, MA_GPU_THREADS);
            for (size_t s = 0; s < pre_params.size(); ++s) {
                std::vector<Binding> binds{chunks_bind, status_bind};
                for (const ma_buffer* tb : pre_binds[s]) {
                    if (binds.size() < max_bound_buffers) binds.push_back(bind(tb, context));
                }
                const bool pre_err = (pre_params[s].has_status & MA_PROJECT_STATUS_ERRORS) != 0u && (expr.overflow_mode == 0u);
                batch.dispatch(project_fused_kernel_name(pre_params[s].num_regs, pre_err), pre_params[s], binds, full_grid);
            }
        }
        const bool cnt_err = (p.has_status & MA_PROJECT_STATUS_ERRORS) != 0u && (expr.overflow_mode == 0u);
        batch.dispatch(expr_count_kernel_name(p.num_regs, cnt_err), p, {chunks_bind, status_bind}, grid_groups);
        batch.commit_and_wait();
    }

    uint32_t words[3]{};
    std::memcpy(words, read(status_buf.get(), context).data, sizeof(words));
    if (any_can_error) check_error_words(words[0], words[1]);
    record_gpu(context, 1, 0, 0, 0);
    return words[2];
}

bool project_has_fast_f32_path(ma_context* context, uint64_t rows, uint32_t overflow_mode,
                               const std::vector<ProjectStageSpec>& stages) {
    if (!context || storage_kind(context) != MA_BUFFER_METAL || rows == 0 || rows >= UINT32_MAX || stages.empty()) {
        return false;
    }
    try {
        const std::vector<SlotStorage> empty_slots;
        std::vector<uint8_t> slot_nonnull_f32;
        uint32_t num_nullable_finals = 0;
        for (const auto& st : stages) {
            for (const auto& out : st.outputs) {
                if (out.slot >= slot_nonnull_f32.size()) slot_nonnull_f32.resize(out.slot + 1u, 0u);
                if (!out.is_temp && out.can_be_null) ++num_nullable_finals;
            }
        }
        bool all_stages_fast = true;
        for (const auto& st : stages) {
            for (const auto& in : st.inputs) {
                if (in.prior_slot >= 0) {
                    const auto ps = static_cast<size_t>(in.prior_slot);
                    if (ps >= slot_nonnull_f32.size() || !slot_nonnull_f32[ps]) return false;
                }
            }
            const auto folded = fold_scalar_casts(st);
            bool stage_fast = false;
            bool stage_guarantees_nonnull_f32 = false;
            if (stages.size() == 1) {
                FastBinStage fb{};
                if (match_fast_bin_stage(context, rows, overflow_mode, st, folded, empty_slots, fb)) {
                    stage_fast = true;
                    stage_guarantees_nonnull_f32 = true;
                }
            }
            if (!stage_fast) {
                FusedF32V4Stage f32s{};
                if (match_fused_f32_v4_stage(context, rows, st, folded, empty_slots, f32s, /*probe_only=*/true)) {
                    stage_fast = true;
                    stage_guarantees_nonnull_f32 = true;
                }
            }
            if (!stage_fast && jit_eligible_threshold(rows, folded.size())) {
                const bool pure_f32_nonnull =
                    !st.can_error &&
                    is_pure_f32_folded_insts(folded) &&
                    std::all_of(st.inputs.begin(), st.inputs.end(), [&](const ProjectInputSpec& inp) {
                        SingleChunkBuffers sc{};
                        return inp.ptype == MA_PTYPE_F32 &&
                               resolve_single_chunk_input(context, inp, empty_slots, rows, true, sc) &&
                               sc.aligned16;
                    }) &&
                    std::all_of(st.outputs.begin(), st.outputs.end(), [&](const ProjectOutputSpec& o) {
                        return o.out_type == MA_PTYPE_F32 &&
                               (stages.size() == 1 || o.is_temp || !o.can_be_null);
                    });
                JitStageDesc jdesc{};
                bool described = false;
                if (stages.size() == 1 && pure_f32_nonnull) {
                    described = prepare_jit_stage_desc(context, rows, overflow_mode, st, folded, empty_slots,
                                                       /*has_status_null_cnt=*/false,
                                                       /*assume_outputs_nonnull=*/true,
                                                       /*probe_only=*/true, jdesc, nullptr, nullptr);
                } else {
                    std::vector<JitInputMeta> in_meta;
                    in_meta.reserve(st.inputs.size());
                    bool in_ok = true;
                    size_t n_in_bufs = 0;
                    for (const auto& inp : st.inputs) {
                        SingleChunkBuffers sc{};
                        if (!resolve_single_chunk_input(context, inp, empty_slots, rows, true, sc)) {
                            in_ok = false;
                            break;
                        }
                        if (inp.ptype != MA_PTYPE_VALIDITY_ONLY) ++n_in_bufs;
                        if (sc.validity) ++n_in_bufs;
                        in_meta.push_back({inp.ptype, sc.validity != nullptr, sc.aligned16});
                    }
                    if (in_ok && n_in_bufs <= max_bound_buffers - 1u) {
                        std::vector<JitOutputMeta> out_meta;
                        out_meta.reserve(st.outputs.size());
                        const bool temp_err_null = st.can_error && (overflow_mode == MA_OVERFLOW_CHECKED);
                        for (const auto& o : st.outputs) {
                            const bool has_v =
                                o.is_temp ? ((!pure_f32_nonnull && o.can_be_null) || temp_err_null) : o.can_be_null;
                            const bool cnt_n = !o.is_temp && has_v && num_nullable_finals > 0;
                            out_meta.push_back({o.src_reg, o.out_type, 0u, has_v, cnt_n, !has_v});
                        }
                        described = jit_describe_stage(overflow_mode, st.can_error, num_nullable_finals > 0,
                                                       in_meta, out_meta, to_jit_folded(folded), jdesc);
                    }
                }
                if (described) {
                    stage_guarantees_nonnull_f32 = pure_f32_nonnull;
                    if (jit_is_ready(jdesc, /*enqueue_if_missing=*/true)) {
                        stage_fast = true;
                    }
                }
            }
            if (!stage_fast) {
                all_stages_fast = false;
                if (!stage_guarantees_nonnull_f32) return false;
            }
            for (const auto& out : st.outputs) {
                slot_nonnull_f32[out.slot] =
                    ((stage_guarantees_nonnull_f32 || !out.can_be_null) && out.out_type == MA_PTYPE_F32) ? 1u : 0u;
            }
        }
        return all_stages_fast;
    } catch (const Error&) {
        return false;
    }
}
} // namespace ma::detail::gpu

