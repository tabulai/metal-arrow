#pragma once
#include "ma_kernels.h"

// Compact 4-byte FSE table entry layout:
//   bits [0..5]   : symbol (0..52)
//   bits [6..9]   : nb_bits (0..9)
//   bits [10..18] : new_state_base (0..511)
//   bits [19..23] : extra_bits (0..31)

// Per-block descriptor for GPU Zstd decoding (40 bytes, 8-byte aligned).
struct MAZstdBlockDesc {
    ma_u64 lit_off;   // offset into src_buf (btype 0,1,2) or lit_buf (btype 3)
    ma_u64 seq_off;   // offset into src_buf of backward sequence bitstream
    ma_u32 seq_len;   // byte length of sequence bitstream
    ma_u32 lit_len;   // regenerated literal byte length
    ma_u32 nseq;      // sequence count in this block
    ma_u32 fse_off;   // start index in fse_buf (in uint32 entries)
    ma_u32 of_ml_rel; // low 16 bits = of_rel, high 16 bits = ml_rel
    ma_u32 meta;      // b0=ll_log, b1=of_log, b2=ml_log, b3=btype (0=raw,1=rle,2=src_lit,3=ext_lit)
};

// Per-frame descriptor (16 bytes, 8-byte aligned).
struct MAZstdFrameDesc {
    ma_mutable_address dst_ptr; // direct Metal 3 GPU address of this frame's post-strip output start
    ma_u32 block_start;         // first block index in blocks[]
    ma_u32 block_count;         // number of blocks in this frame
};

// Stage 1 parameters (per-block FSE decoding).
// Bindings: 1 src_buf, 2 fse_buf, 3 blocks, 4 seq_offsets, 5 seq_out,
//           6 frame_fallback (uchar[]), 7 blk_to_frame (uint[]), 8 active_blocks (uint[])
struct MAZstdS1Params {
    ma_u32 active_count; // number of active compressed blocks in active_blocks[]
    ma_u32 reserved;
};

// Stage 2 parameters (32-wide SIMDgroup cooperative execution, 8 frames per 256-thread TG).
// Bindings: 1 src_buf, 2 lit_buf, 3 blocks, 4 seq_offsets, 5 seq_in,
//           6 frames, 7 frame_fallback (uchar[]), 8 hdr_out (ulong[])
struct MAZstdS2Params {
    ma_u32 frame_count;
    ma_u32 strip_bytes; // 0 (raw output) or 8 (save first 8 bytes to hdr_out[fid], emit rest at dst_ptr)
};
