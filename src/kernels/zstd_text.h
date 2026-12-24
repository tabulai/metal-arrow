#pragma once
#include "ma_kernels.h"

// Sequences of Zstd blocks for text, where nearly every offset is new and lengths are short.
//
// A sequence takes one 32-bit record:
//   bits [0..21]  : offset value as the format defines it: 1 to 3 name a recent offset, others are the offset + 3
//   bits [22..27] : match length
//   bits [28..31] : literal length
// The record 0 stands for the next entry in the block's list of long sequences, whose lengths do not fit.
#define MA_TEXT_VALUE_BITS 22u
#define MA_TEXT_MAX_MATCH 63u
#define MA_TEXT_MAX_LITERALS 15u

// The largest tables of literal lengths, offset codes and match lengths take this many entries together.
#define MA_TEXT_TABLE_ENTRIES (512u + 256u + 512u)

struct MATextLong {
    ma_u32 value;
    ma_u32 literals;
    ma_u32 match;
    ma_u32 reserved;
};

// A block with sequences (40 bytes).
struct MATextBlock {
    ma_u64 start;      // where the modes of its tables are in the input
    ma_u32 size;       // bytes from there to the end of the block
    ma_u32 sequences;  // 0: nothing to decode
    ma_u32 back[3];    // for tables that are the same as before: how many bytes before `start` the modes of the
                       // block are that describes them; in the order literal lengths, offset codes, match lengths
    ma_u32 records;    // where the records go, in groups of four
    ma_u32 longs;      // where the long sequences go
    ma_u32 max_longs;
};

// Bindings: 1 input, which has 32 bytes before the first block and 512 after the last, 2 blocks,
//           3 room for the tables (ushort[]), 4 records (uint4[]), 5 long sequences,
//           6 results (uint[]): 1 + the number of long sequences; stays as it is if the block is invalid
struct MATextParams {
    ma_u32 blocks;
    ma_u32 per_group;  // blocks per threadgroup
};
