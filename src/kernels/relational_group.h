#ifndef MA_RELATIONAL_GROUP_H
#define MA_RELATIONAL_GROUP_H
#include "ma_kernels.h"

// Bindings 1/2: key/value MAChunk tables. 3: zeroed group slots (slots + 1). 4: retry flag.
// The low-cardinality kernel handles one row tile per threadgroup. The hash route
// claims slots wait-free using 3 inline non-zero tagged 32-bit key words, with
// slot[slots] reserved for the null-key group when keep_null_keys is set.
#define MA_GROUP_TILE (MA_GPU_THREADS * 16u)
#define MA_GROUP_CODE_MAX_GROUPS 256u
struct MAGroupSumParams {
    ma_u32 rows, key_chunks, value_chunks, slots;
    ma_u32 probe_limit, keep_null_keys;
};
// The two bounded dictionary codes index the Cartesian product directly.
struct MACodePairParams {
    ma_u32 rows, card0, card1, key0_chunks;
    ma_u32 key1_chunks, value_chunks, key0_width, key1_width;
};
struct MACodeSumParams {
    ma_u32 rows, cardinality, key_chunks, value_chunks, key_width, reserved;
};
#ifdef __METAL_VERSION__
using ma_group_word = metal::atomic_uint;
#else
using ma_group_word = uint32_t;
#endif
struct MAGroupSlot {
    ma_group_word tag0, tag1, tag2; // tag0 = owner (row + 1, 0 = unclaimed); (tag1, tag2) = inline 64-bit key
    ma_group_word first_inv;        // ~first row; zero iff group absent
    ma_group_word lo, mid, hi;      // exact signed 96-bit sum for fewer than 2^32 inputs
    ma_group_word valid_count;      // count of valid payload rows accumulated
};
struct MACodePairSlot {
    ma_group_word first_inv;   // ~first row, or zero for an unobserved group
    ma_group_word lo, hi;      // exact int64 sum of <2^32 signed int32 values
};

#define MA_FACTORIZE_KIND_NULL  0u
#define MA_FACTORIZE_KIND_BOOL  1u
#define MA_FACTORIZE_KIND_FIXED 2u
#define MA_FACTORIZE_KIND_FLOAT 3u

struct MAFactorizeKeyDesc {
    ma_u32 chunk_offset;
    ma_u32 chunk_count;
    ma_u32 kind;
    ma_u32 byte_width;
};
struct MAFactorizeParams {
    ma_u32 rows;
    ma_u32 num_keys;
    ma_u32 encode_nulls;
    ma_u32 numeric_floats;
    ma_u32 null_policy;
    ma_u32 has_remap;
    ma_u32 valid_bytes;
    ma_u32 groups;
};
struct MAFactorizeNormParams {
    ma_u32 rows;
    ma_u32 chunks;
    ma_u32 byte_width;
    ma_u32 valid_bytes;
};

#define MA_PAYLOAD_SIGNED   0u
#define MA_PAYLOAD_UNSIGNED 1u
#define MA_PAYLOAD_BOOL     2u
#define MA_PAYLOAD_FLOAT32  3u
#define MA_PAYLOAD_FLOAT64  4u
#define MA_PAYLOAD_ANY      5u

struct MAGroupCsrParams {
    ma_u64 num_groups;
    ma_u64 active_rows;
    ma_u64 total_blocks;
    ma_u32 rows;
    ma_u32 valid_bytes;
    ma_u32 op;
    ma_u32 level;
};
struct MAGroupPayloadParams {
    ma_u64 count;
    ma_u64 num_groups;
    ma_u32 chunks;
    ma_u32 in_width;
    ma_u32 out_width;
    ma_u32 kind;
    ma_u32 skip_nan;
    ma_u32 use_positions;
    ma_u32 valid_bytes;
    ma_u32 reserved;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(MAGroupSumParams) == 24);
static_assert(sizeof(MAGroupSlot) == 32);
static_assert(sizeof(MACodePairParams) == 32);
static_assert(sizeof(MACodePairSlot) == 12);
static_assert(sizeof(MACodeSumParams) == 24);
static_assert(sizeof(MAFactorizeKeyDesc) == 16);
static_assert(sizeof(MAFactorizeParams) == 32);
static_assert(sizeof(MAFactorizeNormParams) == 16);
static_assert(sizeof(MAGroupCsrParams) == 40);
static_assert(sizeof(MAGroupPayloadParams) == 48);
#endif
#endif
