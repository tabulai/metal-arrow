#pragma once
// Internal declarations for S3 precompiled bytecode fused sinks and
// uint32-count predicate word helper. Kept separate from gpu.hpp and
// gpu_internal.hpp to avoid header merge conflicts across parallel waves.
#include "ma/detail/gpu.hpp"

#include <cstdint>
#include <optional>
#include <vector>

namespace ma::detail::gpu {

struct ExprAggPlanSpec {
    uint32_t op = 0;         // ma_agg_op
    uint32_t sink_op = 0;    // MA_SINK_AGG_*
    uint32_t src_reg = 0;    // SSA register in Phase B
    uint32_t ptype = 0;      // MA_PTYPE_* of input expression (unused for COUNT_ALL)
    std::shared_ptr<const Schema> out_schema;
    bool skip_nan = true;
    bool wrap_64 = false;
};

// Split-phase compiled bytecode plan:
//   Phase A: insts[0 .. pred_num_insts)      (fact predicate, optional if !has_pred)
//   Phase B: insts[pred_num_insts .. size())  (body: outputs, or key + aggs)
// For star joins, inputs[i].is_dim == true sets MA_PROJECT_INPUT_DIM (reserved bit 0).
struct SinkInputSpec {
    const ChunkedView* column = nullptr;
    uint32_t ptype = 0;
    bool is_dim = false;
};

struct FilterProjectSinkPlan {
    ExprFilterPlan pred;
    bool has_pred = true;
    uint32_t null_selection = 0;
    bool nullable_root = false;
    uint32_t overflow_mode = 0;
    std::vector<SinkInputSpec> body_inputs;
    std::vector<ProjectInstSpec> body_insts;
    std::vector<ProjectOutputSpec> body_outputs; // slot in [0, num_unique_finals)
    uint32_t strict_mask = 0;                    // bit k = 1 if output k is strictly null & error-free on all-null row
    bool eval_nonstrict_on_null = false;
    bool body_can_error = false;
};

struct GlobalAggSinkPlan {
    bool has_pred = false;
    uint32_t pred_num_insts = 0;
    uint32_t pred_reg = 0;
    uint32_t overflow_mode = 0;
    uint32_t agg_overflow_mode = 0;
    bool pred_can_error = false;
    bool body_can_error = false;
    std::vector<SinkInputSpec> inputs;
    std::vector<ProjectInstSpec> insts;
    std::vector<ExprAggPlanSpec> aggs;
};

struct GroupAggSinkPlan {
    bool has_pred = false;
    uint32_t pred_num_insts = 0;
    uint32_t key_num_insts = 0;
    uint32_t pred_reg = 0;
    uint32_t key_reg = 0;
    uint32_t key_ptype = 0;
    std::shared_ptr<const Schema> key_schema;
    uint32_t overflow_mode = 0;
    uint32_t agg_overflow_mode = 0;
    bool pred_can_error = false;
    bool body_can_error = false;
    bool sorted_order = false;
    bool drop_null_keys = false;
    bool body_self_contained = false; // true when Phase B does not read Phase A registers
    uint64_t max_cardinality = 0;
    std::vector<SinkInputSpec> inputs;
    std::vector<ProjectInstSpec> insts;
    std::vector<ExprAggPlanSpec> aggs;
};

struct StarExprAggSinkPlan {
    const ChunkedView* fact_key = nullptr;
    const ChunkedView* dim_key = nullptr;
    const ChunkedView* dim_region = nullptr;
    uint32_t fact_key_ptype = 0;
    uint32_t dim_key_ptype = 0;
    uint32_t region_ptype = 0;
    std::shared_ptr<const Schema> region_out_schema;
    uint32_t join_kind = 0; // MA_JOIN_INNER or MA_JOIN_LEFT
    bool match_nulls = false;
    bool has_pred = false;
    uint32_t pred_num_insts = 0;
    uint32_t pred_reg = 0;
    uint32_t overflow_mode = 0;
    uint32_t agg_overflow_mode = 0;
    bool pred_can_error = false;
    bool body_can_error = false;
    bool sorted_order = false;
    bool drop_null_keys = false;
    bool uses_dim_payload = false;
    uint64_t max_cardinality = 0;
    std::vector<SinkInputSpec> inputs;
    std::vector<ProjectInstSpec> insts;
    std::vector<ExprAggPlanSpec> aggs;
};

struct FilterProjectSinkResult {
    std::vector<ArrayPtr> arrays;
    uint64_t rows = 0;
};

struct AggSinkResult {
    ColumnPtr key_col; // nullptr for global_agg (num_keys == 0)
    std::vector<ColumnPtr> agg_cols;
    uint64_t num_rows = 0;
};

// S3 GPU sink entry points (MA_ENOTSUP stubs in metal_disabled.cpp).
FilterProjectSinkResult expr_filter_project(ma_context* context, uint64_t rows, const FilterProjectSinkPlan& plan);
std::optional<AggSinkResult> expr_global_agg(ma_context* context, uint64_t rows, const GlobalAggSinkPlan& plan);
std::optional<AggSinkResult> expr_group_agg(ma_context* context, uint64_t rows, const GroupAggSinkPlan& plan);
std::optional<AggSinkResult> star_expr_agg(ma_context* context, uint64_t fact_rows, uint64_t dim_rows,
                                           const StarExprAggSinkPlan& plan);
bool project_has_fast_f32_path(ma_context* context, uint64_t rows, uint32_t overflow_mode,
                               const std::vector<ProjectStageSpec>& stages);

#if MA_ENABLE_METAL
class Batch;
struct PreparedExprFilter;
PreparedExprFilter encode_expr_filter_words_u32(ma_context* context, uint64_t rows, uint32_t mode, bool nullable_root,
                                                const ExprFilterPlan& expr, const BufferPtr& selected_words,
                                                const BufferPtr& counts_u32, const BufferPtr& mask_validity,
                                                Batch& batch);
#endif

} // namespace ma::detail::gpu
