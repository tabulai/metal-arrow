#include "gpu_internal.hpp"
#include "../kernels/project.h"

#include <algorithm>
#include <cstring>

static_assert(sizeof(MAProjectInputDesc) == 16 && sizeof(MAProjectInst) == 16 &&
              sizeof(MAProjectOutputDesc) == 32 && sizeof(MAProjectBinParams) == 24 &&
              sizeof(MAProjectFusedParams) == 1952 && sizeof(MAExprFilterParams) == 1456,
              "Phase 4 project/filter bytecode parameter layouts must match MSL");

namespace ma::detail::gpu {
namespace {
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
                          const ProjectStageSpec& st, const std::vector<SlotStorage>& slots,
                          FastBinStage& match) {
    if (st.outputs.size() != 1) return false;
    if (st.insts.size() != 2 && st.insts.size() != 3) return false;
    const auto& out = st.outputs[0];
    const auto& last = st.insts.back();
    const uint32_t op = last.op_regs & 0xffu;
    const uint32_t dst = (last.op_regs >> 8) & 0x3fu;
    const uint32_t r0 = (last.op_regs >> 14) & 0x3fu;
    const uint32_t r1 = (last.op_regs >> 20) & 0x3fu;
    const uint32_t out_t = last.types & 0xffu;
    const uint32_t t0 = (last.types >> 8) & 0xffu;
    const uint32_t t1 = (last.types >> 16) & 0xffu;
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
    const size_t n_defs = st.insts.size() - 1;
    for (size_t i = 0; i < n_defs; ++i) {
        const auto& ins = st.insts[i];
        const uint32_t iop = ins.op_regs & 0xffu;
        const uint32_t idst = (ins.op_regs >> 8) & 0x3fu;
        const uint32_t itype = ins.types & 0xffu;
        if (itype != out_t) return false;
        regs[i] = idst;
        if (iop == MA_POP_COLUMN) {
            if (ins.imm >= st.inputs.size()) return false;
            const ma_buffer* b = single_nonnull_aligned16_buffer(context, st.inputs[ins.imm], slots, rows);
            if (!b) return false;
            ops[i] = {true, false, 0, b};
        } else if (iop == MA_POP_SCALAR_I64 && is_i64) {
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

    // Detect single-stage non-null aligned binary arithmetic fast path before
    // allocating final validity bitmaps (avoids unnecessary bitmap + sync on
    // Arrow columns whose schema is nullable but runtime validity is absent).
    FastBinStage single_fast{};
    const bool is_single_fast = stages.size() == 1 && stages[0].outputs.size() == 1 && !stages[0].outputs[0].is_temp &&
                                match_fast_bin_stage(context, rows, overflow_mode, stages[0], slots, single_fast);
    if (is_single_fast) {
        auto& sb = slots[stages[0].outputs[0].slot];
        sb.can_be_null = false;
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
                    const Binding status_bind = status_buf ? bind_new(status_buf, context) : bind(single_fast.out_buf, context);
                    batch.dispatch(single_fast.kernel, single_fast.params,
                                   {bind(single_fast.lhs_buf, context), bind(single_fast.rhs_buf, context),
                                    bind(single_fast.out_buf, context), status_bind},
                                   vec_grid);
                } else {
                    batch.dispatch(single_fast.kernel, single_fast.params,
                                   {bind(single_fast.lhs_buf, context), bind(single_fast.rhs_buf, context),
                                    bind(single_fast.out_buf, context)},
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

    std::vector<MAChunk> chunk_vec;
    std::vector<MTL::Buffer*> read_resources;
    std::vector<MAProjectFusedParams> stage_params(stages.size());
    std::vector<std::vector<const ma_buffer*>> stage_temp_binds(stages.size());
    std::vector<std::optional<FastBinStage>> stage_fast(stages.size());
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

        FastBinStage fb{};
        if (!st.outputs.empty() && !slots[st.outputs[0].slot].can_be_null &&
            match_fast_bin_stage(context, rows, overflow_mode, st, slots, fb)) {
            const auto& out = st.outputs[0];
            auto& sb = slots[out.slot];
            if (out.is_temp) {
                sb.values = scratch(context, value_bytes(out.out_type, rows), Fill::device_unfilled);
                write_resources.push_back(resource(sb.values.get(), context));
                stage_temp_binds[s].push_back(sb.values.get());
            }
            if (device_view(sb.values.get(), context).offset % 16 == 0) {
                fb.out_buf = sb.values.get();
                stage_fast[s] = fb;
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
                if (out.can_be_null) {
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
                                   {bind(fb.lhs_buf, context), bind(fb.rhs_buf, context),
                                    bind(fb.out_buf, context), status_bind},
                                   vec_grid);
                } else {
                    batch.dispatch(fb.kernel, fb.params,
                                   {bind(fb.lhs_buf, context), bind(fb.rhs_buf, context),
                                    bind(fb.out_buf, context)},
                                   vec_grid);
                }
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
} // namespace ma::detail::gpu

