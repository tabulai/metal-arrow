#include "gpu_internal.hpp"
#include "../kernels/project.h"

#include <algorithm>
#include <cstring>

static_assert(sizeof(MAProjectInputDesc) == 16 && sizeof(MAProjectInst) == 16 &&
              sizeof(MAProjectOutputDesc) == 32 && sizeof(MAProjectFusedParams) == 1952 &&
              sizeof(MAExprFilterParams) == 1448,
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

    std::vector<MAChunk> chunk_vec;
    std::vector<MTL::Buffer*> read_resources;
    std::vector<MAProjectFusedParams> stage_params(stages.size());
    std::vector<std::vector<const ma_buffer*>> stage_temp_binds(stages.size());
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
        for (size_t i = 0; i < st.inputs.size(); ++i)
            p.inputs[i] = append_input_chunks(context, rows, st.inputs[i], slots, chunk_vec, read_resources);
        for (size_t i = 0; i < st.insts.size(); ++i)
            p.insts[i] = {st.insts[i].imm, st.insts[i].op_regs, st.insts[i].types};
        for (size_t k = 0; k < st.outputs.size(); ++k) {
            const auto& out = st.outputs[k];
            auto& sb = slots[out.slot];
            if (out.is_temp) {
                sb.values = scratch(context, value_bytes(out.out_type, rows), Fill::device_unfilled);
                write_resources.push_back(resource(sb.values.get(), context));
                stage_temp_binds[s].push_back(sb.values.get());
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
            std::vector<Binding> binds{chunks_bind, status_bind};
            for (const ma_buffer* tb : stage_temp_binds[s]) {
                if (binds.size() < max_bound_buffers) binds.push_back(bind(tb, context));
            }
            batch.dispatch("ma_project_fused", stage_params[s], binds, grid);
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
                                            const BufferPtr& flags, const BufferPtr& mask_validity, Batch& batch) {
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
        batch.dispatch("ma_project_fused", pre_params[s], binds, grid);
    }

    const Binding mask_bind = mask_validity ? bind_new(mask_validity, context) : bind_new(selected_words, context);
    batch.dispatch("ma_expr_filter_words", p,
                   {chunks_bind, bind_new(selected_words, context), bind_new(flags, context), mask_bind, status_bind},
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
                batch.dispatch("ma_project_fused", pre_params[s], binds, full_grid);
            }
        }
        batch.dispatch("ma_expr_count", p, {chunks_bind, status_bind}, grid_groups);
        batch.commit_and_wait();
    }

    uint32_t words[3]{};
    std::memcpy(words, read(status_buf.get(), context).data, sizeof(words));
    if (any_can_error) check_error_words(words[0], words[1]);
    record_gpu(context, 1, 0, 0, 0);
    return words[2];
}
} // namespace ma::detail::gpu

