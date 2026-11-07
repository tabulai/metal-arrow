#ifndef MA_RELATIONAL_JOIN_H
#define MA_RELATIONAL_JOIN_H
#include "ma_kernels.h"

// Bindings following params at index 0:
//   build_dense:    1 build chunk table, 2 zeroed uint slots, 3 flags + null row
//   check_sorted:   1 build chunk table, 2 uint64 sorted row positions, 3 flags
//   probe:          1 probe chunk table, 2 build chunk table, 3 dense/sorted
//                   index, 4 int64 positions, 5 zeroed uint null count
//   validity:       1 int64 positions, 2 byte-packed Arrow validity
//   gather:         1 probe, 2 build, 3 index, 4 payload chunk table,
//                   5 int64 values, 6 byte-packed validity, 7 zeroed null count
struct MALeftLookupParams {
    ma_u64 probe_rows;
    ma_u64 build_rows;
    ma_u64 dense_slots;
    ma_u32 probe_chunks;
    ma_u32 build_chunks;
    ma_u32 null_row_plus_one; // zero when build has no null
    ma_u32 sorted;            // 0: uint32 dense slots, 1: uint64 sorted positions
    ma_u32 payload_chunks;
    ma_u32 key_width;
};
#ifndef __METAL_VERSION__
static_assert(sizeof(MALeftLookupParams) == 48);
#endif

struct MAInnerGatherParams {
    MALeftLookupParams lookup;
    ma_u32 columns;
    ma_u32 packed_stride;
    ma_address packed;
};
struct MAInnerGatherColumn {
    ma_address chunks;
#ifdef __METAL_VERSION__
    device uchar* output;
#else
    ma_u64 output;
#endif
    ma_u32 count;
    ma_u32 width;
    ma_u32 side;
    ma_u32 packed_offset;
};
#ifndef __METAL_VERSION__
static_assert(sizeof(MAInnerGatherParams) == 64);
static_assert(sizeof(MAInnerGatherColumn) == 32);
#endif
#endif
