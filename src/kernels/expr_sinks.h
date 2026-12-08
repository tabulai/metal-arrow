#ifndef MA_EXPR_SINKS_H
#define MA_EXPR_SINKS_H
#include "ma_kernels.h"
#include "ma_relational_join.h"
#include "project.h"

// Extension flag in MAExprFilterParams::has_status to emit uint32 per-word
// popcounts for native ma_scan_u32 instead of uint64 counts.
#define MA_PROJECT_STATUS_COUNTS_U32 8u

// Extension flag in MAProjectInputDesc::reserved: 1 selects dim_row (valid=false
// on unmatched LEFT star join rows) instead of fact row.
#define MA_PROJECT_INPUT_DIM 1u

// ---- S3-f32: Pure float32 float4 single-chunk bytecode evaluator ------------
#define MA_F32V4_MAX_INPUTS  16u
#define MA_F32V4_MAX_INSTS   64u
#define MA_F32V4_MAX_OUTPUTS 8u

#define MA_F32V4_OP_COLUMN 0u
#define MA_F32V4_OP_SCALAR 1u
#define MA_F32V4_OP_NEG    2u
#define MA_F32V4_OP_CANON  3u
#define MA_F32V4_OP_ADD    4u
#define MA_F32V4_OP_SUB    5u
#define MA_F32V4_OP_MUL    6u
#define MA_F32V4_OP_DIV    7u

struct MAProjectF32V4Inst {
    ma_u32 op_regs; // op | ((dst & 0x3f) << 8) | ((r0 & 0x3f) << 14) | ((r1 & 0x3f) << 20)
    ma_u32 imm;     // f32 bits for SCALAR, input index for COLUMN
};

struct MAProjectF32V4Params {
    ma_u64 rows;
    ma_u32 num_inputs;
    ma_u32 num_insts;
    ma_u32 num_outputs;
    ma_u32 num_regs;
    ma_address inputs[MA_F32V4_MAX_INPUTS];
    ma_mutable_address outputs[MA_F32V4_MAX_OUTPUTS];
    ma_u32 out_regs[MA_F32V4_MAX_OUTPUTS];
    MAProjectF32V4Inst insts[MA_F32V4_MAX_INSTS];
};

// ---- S3: 4 precompiled bytecode fused sinks ---------------------------------
#define MA_SINK_MAX_AGGS 8u

#define MA_SINK_AGG_COUNT_ALL     0u
#define MA_SINK_AGG_COUNT_VALID   1u
#define MA_SINK_AGG_SUM_SIGNED    2u
#define MA_SINK_AGG_SUM_UNSIGNED  3u
#define MA_SINK_AGG_MEAN_SIGNED   4u
#define MA_SINK_AGG_MEAN_UNSIGNED 5u
#define MA_SINK_AGG_MIN           6u
#define MA_SINK_AGG_MAX           7u
#define MA_SINK_AGG_FIRST         8u
#define MA_SINK_AGG_LAST          9u

#define MA_SINK_AGG_FLAG_SKIP_NAN 1u
#define MA_SINK_AGG_FLAG_WRAP_64  2u

// Shared status[0..4] layout across all S3 fused sinks:
//   status[0] = pred_div0  (~uint(row) max-atomic, all rows)
//   status[1] = pred_ovf   (~uint(row) max-atomic, all rows)
//   status[2] = pred_null  (~uint(row) max-atomic, emit_null on non-nullable root)
//   status[3] = body_div0  (~uint(row) max-atomic, surviving / matched rows)
//   status[4] = body_ovf   (~uint(row) max-atomic, surviving / matched rows)
//   status[5 + k] = null count for nullable output k (filter_project_scatter)
#define MA_SINK_STATUS_PRED_ERR 1u
#define MA_SINK_STATUS_BODY_ERR 2u

// filter_project_scatter flags (low 16 bits; bits 16..31 hold per-output strict_mask)
#define MA_FP_FLAG_EMIT_NULLS            1u
#define MA_FP_FLAG_HAS_MASK_VALIDITY     2u
#define MA_FP_FLAG_EVAL_NONSTRICT_ON_NULL 4u
#define MA_FP_FLAG_CHECK_ONLY            8u

// group_agg flags
#define MA_GRP_FLAG_KEEP_NULL_KEYS      1u
#define MA_GRP_FLAG_NEED_COUNT          2u
#define MA_GRP_FLAG_NEED_VMASK          4u
#define MA_GRP_FLAG_USE_WORDS           8u
#define MA_GRP_FLAG_SKIP_PRED_ON_WORDS  16u
#define MA_GRP_FLAG_RECORD_HLL_ON_RETRY 32u
#define MA_GRP_FLAG_WRITE_WORDS         64u

// star_expr_agg flags
#define MA_STAR_EXPR_FLAG_KEEP_NULL_KEYS      1u
#define MA_STAR_EXPR_FLAG_NEED_COUNT          2u
#define MA_STAR_EXPR_FLAG_NEED_VMASK          4u
#define MA_STAR_EXPR_FLAG_USES_DIM_PAYLOAD    8u
#define MA_STAR_EXPR_FLAG_TAGGED_INLINE       16u
#define MA_STAR_EXPR_FLAG_RECORD_HLL_ON_RETRY 32u

// Global hash slot header: {tag0, tag1, tag2, first_inv, count_all, vmask}.
#define MA_EXPR_HASH_HDR_WORDS 6u
#define MA_EXPR_HLL_REGS       1024u
#define MA_EXPR_GROUP_TILE     (MA_GPU_THREADS * 16u)
// 2044 * 4 + 4 = 8,180 B static TG memory (<= 8,228 B plain; 16,372 B <= 16,384 B validated).
// Supports D=510 @ <=4 words/slot, D=254 @ <=8 words/slot, D=126 @ <=16 words/slot.
#define MA_EXPR_DENSE_TG_WORDS 2044u

struct MAExprAggDesc {
    ma_u32 op;
    ma_u32 src_reg;
    ma_u32 ptype;
    // bits 0..7: global word_offset, bits 8..15: local word_offset,
    // bits 16..23: MA_SINK_AGG_FLAG_*, bits 24..31: zero
    ma_u32 word_flags;
};

struct MAGlobalAggPartial {
    ma_u64 val_lo;
    ma_u32 val_hi; // sum hi32 (96-bit) or row index (FIRST/LAST)
    ma_u32 count;  // valid count (COUNT_VALID / MEAN)
    ma_u32 flags;  // bit 0: has_nan, bit 1: has_value
    ma_u32 pad;
};

struct MAExprFilterProjectParams {
    ma_u64 rows;
    ma_u32 num_words;
    ma_u32 num_inputs;
    ma_u32 num_insts;
    ma_u32 num_outputs;
    ma_u32 overflow_mode;
    ma_u32 has_status;
    ma_u32 num_regs;
    ma_u32 flags;
    MAProjectInputDesc inputs[MA_PROJECT_MAX_INPUTS];
    MAProjectInst insts[MA_PROJECT_MAX_INSTS];
    MAProjectOutputDesc outputs[MA_PROJECT_MAX_OUTPUTS];
};

struct MAExprGlobalAggParams {
    ma_u64 rows;
    ma_u32 num_inputs;
    ma_u32 pred_num_insts;
    ma_u32 total_num_insts;
    ma_u32 pred_reg;
    ma_u32 has_pred;
    ma_u32 num_aggs;
    ma_u32 overflow_mode;
    ma_u32 has_status;
    ma_u32 num_regs;
    ma_u32 grid_groups;
    ma_u32 flags;
    ma_u32 reserved;
    MAProjectInputDesc inputs[MA_PROJECT_MAX_INPUTS];
    MAProjectInst insts[MA_PROJECT_MAX_INSTS];
    MAExprAggDesc aggs[MA_SINK_MAX_AGGS];
};

struct MAExprGroupAggParams {
    ma_u32 rows;
    ma_u32 num_inputs;
    ma_u32 pred_num_insts;
    ma_u32 total_num_insts;
    ma_u32 key_num_insts;
    ma_u32 pred_reg;
    ma_u32 key_reg;
    ma_u32 key_ptype;
    ma_u32 has_pred;
    ma_u32 num_aggs;
    ma_u32 overflow_mode;
    ma_u32 has_status;
    ma_u32 num_regs;
    ma_u32 slots;
    ma_u32 probe_limit;
    ma_u32 slot_words;
    // bits 0..7: local_slot_words, bits 8..15: local_count_word, bits 16..23: local_vmask_word
    ma_u32 local_slot_words;
    ma_u32 flags;
    MAProjectInputDesc inputs[MA_PROJECT_MAX_INPUTS];
    MAProjectInst insts[MA_PROJECT_MAX_INSTS];
    MAExprAggDesc aggs[MA_SINK_MAX_AGGS];
};

struct MAStarExprAggParams {
    MALeftLookupParams lookup;
    ma_u32 region_chunks;
    ma_u32 fact_key_ptype;
    ma_u32 dim_key_ptype;
    ma_u32 region_ptype;
    ma_u32 join_kind;
    ma_u32 num_inputs;
    ma_u32 pred_num_insts;
    ma_u32 total_num_insts;
    ma_u32 pred_reg;
    ma_u32 has_pred;
    ma_u32 num_aggs;
    ma_u32 overflow_mode;
    ma_u32 has_status;
    ma_u32 num_regs;
    ma_u32 slots;
    ma_u32 probe_limit;
    ma_u32 slot_words;
    // bits 0..7: local_slot_words, bits 8..15: local_count_word, bits 16..23: local_vmask_word
    ma_u32 local_slot_words;
    ma_u32 flags;
    ma_u32 dense_region_limit;
    MAProjectInputDesc inputs[MA_PROJECT_MAX_INPUTS];
    MAProjectInst insts[MA_PROJECT_MAX_INSTS];
    MAExprAggDesc aggs[MA_SINK_MAX_AGGS];
};

#if !defined(__METAL_VERSION__) && defined(__cplusplus)
#include <type_traits>
static_assert(sizeof(MAProjectF32V4Inst) == 8 && sizeof(MAProjectF32V4Inst) % 8 == 0);
static_assert(sizeof(MAProjectF32V4Params) == 760 && sizeof(MAProjectF32V4Params) % 8 == 0 &&
              sizeof(MAProjectF32V4Params) <= 4096);
static_assert(sizeof(MAExprAggDesc) == 16 && sizeof(MAExprAggDesc) % 8 == 0);
static_assert(sizeof(MAGlobalAggPartial) == 24 && sizeof(MAGlobalAggPartial) % 8 == 0);
static_assert(sizeof(MAExprFilterProjectParams) == 1960 && sizeof(MAExprFilterProjectParams) % 8 == 0 &&
              sizeof(MAExprFilterProjectParams) <= 4096);
static_assert(sizeof(MAExprGlobalAggParams) == 1592 && sizeof(MAExprGlobalAggParams) % 8 == 0 &&
              sizeof(MAExprGlobalAggParams) <= 4096);
static_assert(sizeof(MAExprGroupAggParams) == 1608 && sizeof(MAExprGroupAggParams) % 8 == 0 &&
              sizeof(MAExprGroupAggParams) <= 4096);
static_assert(sizeof(MAStarExprAggParams) == 1672 && sizeof(MAStarExprAggParams) % 8 == 0 &&
              sizeof(MAStarExprAggParams) <= 4096);

static_assert(std::is_trivially_copyable_v<MAProjectF32V4Params>);
static_assert(std::is_trivially_copyable_v<MAExprFilterProjectParams>);
static_assert(std::is_trivially_copyable_v<MAExprGlobalAggParams>);
static_assert(std::is_trivially_copyable_v<MAExprGroupAggParams>);
static_assert(std::is_trivially_copyable_v<MAStarExprAggParams>);

static_assert(std::has_unique_object_representations_v<MAProjectF32V4Inst>);
static_assert(std::has_unique_object_representations_v<MAProjectF32V4Params>);
static_assert(std::has_unique_object_representations_v<MAExprAggDesc>);
static_assert(std::has_unique_object_representations_v<MAGlobalAggPartial>);
static_assert(std::has_unique_object_representations_v<MAExprFilterProjectParams>);
static_assert(std::has_unique_object_representations_v<MAExprGlobalAggParams>);
static_assert(std::has_unique_object_representations_v<MAExprGroupAggParams>);
static_assert(std::has_unique_object_representations_v<MAStarExprAggParams>);
#endif

#endif
