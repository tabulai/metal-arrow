#pragma once
#include "ma_kernels.h"

// The GPU's half of the Zstd decoder. The CPU has unpacked the literals and the entropy tables.
// Stage 1 decodes the sequences of each block, stage 2 rebuilds the pages from them.
//
// Table entry (16 bits): symbol << 10 | 2 * base | ones. The next state is `base` plus as many
// bits of the stream as there are ones; the bit above the ones is 0. The entry of state s is at
// 2 * s, or at 2 * s - size + 1 if that is past the end of the table.
//
// Record of a sequence (32 bits): offset value | literal length code << 20 | match length code << 26.
// A sequence whose lengths have extra bits also has an entry in a second list, which follows the
// block's records from the next multiple of 4 on. Its low bits are the extra bits of the literal
// length, those above them belong to the match length, and the rest has no meaning.

// One block of a page. Raw blocks and repeated bytes are literals without sequences.
struct MAZstdBlock {
    ma_u32 stream;        // first byte of the sequences' bit stream in the inputs
    ma_u32 stream_bytes;
    ma_u32 literals;      // first literal in the inputs
    ma_u32 literal_count;
    ma_u32 literal_mask;  // 0 if all literals are the same byte, stored 16 times; ~0 otherwise
    ma_u32 sequences;
    ma_u32 records;       // index of the first one
    ma_u32 tables;        // first entry of the literal lengths' table
    ma_u32 more_tables;   // the offsets' table | the match lengths' table << 16, counted from there
    ma_u32 logs;          // of the table sizes: literal lengths | offsets << 8 | match lengths << 16
    ma_u32 page;
    ma_u32 reserved;
};

// The most sequences with extra bits in a block of up to 43,690 sequences, plus one: such a
// sequence fills at least 19 bytes of the 128 KiB, and every other one at least 3.
inline ma_u32 ma_zstd_long_limit(ma_u32 sequences) { return (131072u - 3u * sequences) / 16u + 1u; }

struct MAZstdPage {
    ma_mutable_address values;  // GPU address of the first byte that is not stripped
    ma_u32 first_block, blocks;
    ma_u32 bytes;               // of the whole frame
    ma_u32 largest_block;       // a block must not decode to more bytes
};

struct MAZstdSequencesParams {
    ma_u32 blocks;
    ma_u32 shape;               // blocks per threadgroup << 16 | SIMD groups that decode them
};

struct MAZstdPagesParams {
    ma_u32 pages;
    ma_u32 strip;               // bytes at the start of a frame that are not values: 0 or 8
};
