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
    ma_u32 probe_chunks;
    ma_u32 build_chunks;
    ma_u32 null_row_plus_one; // zero when nulls cannot match
    ma_u32 sorted_rows;       // 0: dense slots; otherwise size of the sorted non-null prefix
    ma_u32 payload_chunks;
    ma_u32 nulls_equal;
};
#ifndef __METAL_VERSION__
static_assert(sizeof(MALeftLookupParams) == 40);
#endif
#endif
