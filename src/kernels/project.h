#ifndef MA_PROJECT_H
#define MA_PROJECT_H
#include "ma_kernels.h"

#define MA_PTYPE_BOOL          0u
#define MA_PTYPE_I8            1u
#define MA_PTYPE_I16           2u
#define MA_PTYPE_I32           3u
#define MA_PTYPE_I64           4u
#define MA_PTYPE_U8            5u
#define MA_PTYPE_U16           6u
#define MA_PTYPE_U32           7u
#define MA_PTYPE_U64           8u
#define MA_PTYPE_F32           9u
#define MA_PTYPE_F64           10u
#define MA_PTYPE_VALIDITY_ONLY 255u

#define MA_POP_COLUMN       0u
#define MA_POP_SCALAR_I64   1u
#define MA_POP_SCALAR_F64   2u
#define MA_POP_NEG          3u
#define MA_POP_NOT          4u
#define MA_POP_IS_NULL      5u
#define MA_POP_CAST_I64     6u
#define MA_POP_CAST_F64     7u
#define MA_POP_ADD          8u
#define MA_POP_SUB          9u
#define MA_POP_MUL          10u
#define MA_POP_DIV          11u
#define MA_POP_EQ           12u
#define MA_POP_NE           13u
#define MA_POP_LT           14u
#define MA_POP_LE           15u
#define MA_POP_GT           16u
#define MA_POP_GE           17u
#define MA_POP_AND          18u
#define MA_POP_OR           19u
#define MA_POP_SCALAR_BOOL  20u
#define MA_POP_IS_VALID     21u
#define MA_POP_CAST_BOOL    22u
#define MA_POP_CAST_INT32   23u
#define MA_POP_CAST_FLOAT32 24u
#define MA_POP_IF_ELSE      25u
#define MA_POP_COALESCE     26u

#define MA_PROJECT_MAX_INPUTS  24u
#define MA_PROJECT_MAX_INSTS   64u
#define MA_PROJECT_MAX_REGS    16u
#define MA_PROJECT_MAX_OUTPUTS 16u

// Status flags in has_status. Status words are accumulators the host reads
// back, so a kernel writes only the words its parameters name:
//   ERRORS:    the first division-by-zero and overflow rows (as ~row, by
//              atomic max): words error_slot and error_slot + 1 in
//              ma_project_fused, words 0 and 1 in the expression filter and
//              count.
//   NULL_EMIT: the expression filter's first emitted null row, in word 2.
//   NULL_CNT:  ma_project_fused adds each output's null count to the word its
//              status_slot names.
// ma_expr_count always adds its selected rows to word 2.
#define MA_PROJECT_STATUS_ERRORS    1u
#define MA_PROJECT_STATUS_NULL_EMIT 2u
#define MA_PROJECT_STATUS_NULL_CNT  4u

// MAProjectOutputDesc.status_slot of an output whose nulls nobody counts:
// spilled temps and non-nullable outputs.
#define MA_PROJECT_NO_STATUS_SLOT 0xffffffffu

// Spilled temps defer checked-mode errors rather than raising them. A stage
// that can raise writes, per temp output, an error bitmap (set: the row holds
// an error) followed by a kind bitmap (set: overflow, clear: division by
// zero), each (rows + 7) / 8 bytes, and leaves those rows invalid. A stage
// reading the temp turns each error back into an error of its column
// instruction, so an error reaches the outputs exactly as it would without the
// spill: IF_ELSE drops errors of its unselected branch and COALESCE those of
// operands after its first valid one. Only outputs without error bitmaps raise.
// Stages that read or write these bitmaps run the kernels' _deferred variants
// (ma_project_fused_deferred, ma_expr_filter_words_deferred and
// ma_expr_count_deferred); the plain kernels ignore both.
//
// MAProjectInputDesc.flags: the input is such a temp; its chunk entry's
// `reserved` holds the GPU address of the error bitmap.
#define MA_PROJECT_INPUT_ERRORS 1u

struct MAProjectInputDesc {
    ma_u32 chunk_offset;
    ma_u32 chunk_count;
    ma_u32 ptype;
    ma_u32 flags;
};

// Packed SSA instruction:
//   op_regs: (op & 0xff) | ((dst & 0x3f) << 8) | ((r0 & 0x3f) << 14) | ((r1 & 0x3f) << 20) | ((r2 & 0x3f) << 26)
//   types:   (out_type & 0xff) | ((t0 & 0xff) << 8) | ((t1 & 0xff) << 16) | ((t2 & 0xff) << 24)
//   imm:     scalar_bits for SCALAR_*, or input index for MA_POP_COLUMN.
struct MAProjectInst {
    ma_u64 imm;
    ma_u32 op_regs;
    ma_u32 types;
};

struct MAProjectOutputDesc {
    ma_mutable_address values;
    ma_mutable_address validity;
    ma_mutable_address errors; // a temp's deferred-error bitmaps, or 0: the output raises its errors
    ma_u32 src_reg;
    ma_u32 out_type;
    ma_u32 status_slot; // null-count word, or MA_PROJECT_NO_STATUS_SLOT
    ma_u32 reserved;
};

struct MAProjectFusedParams {
    ma_u64 rows;
    ma_u32 num_inputs;
    ma_u32 num_insts;
    ma_u32 num_outputs;
    ma_u32 overflow_mode;
    ma_u32 has_status;
    ma_u32 error_slot; // first of this stage's two error words
    MAProjectInputDesc inputs[MA_PROJECT_MAX_INPUTS];
    MAProjectInst insts[MA_PROJECT_MAX_INSTS];
    MAProjectOutputDesc outputs[MA_PROJECT_MAX_OUTPUTS];
};

struct MAExprFilterParams {
    ma_u64 rows;
    ma_u32 num_inputs;
    ma_u32 num_insts;
    ma_u32 pred_reg;
    ma_u32 overflow_mode;
    ma_u32 emit_nulls;
    ma_u32 write_mask_validity;
    ma_u32 has_status;
    ma_u32 grid_groups;
    MAProjectInputDesc inputs[MA_PROJECT_MAX_INPUTS];
    MAProjectInst insts[MA_PROJECT_MAX_INSTS];
};

#endif

