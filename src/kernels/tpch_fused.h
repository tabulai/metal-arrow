#pragma once
#include "ma_kernels.h"

// Shared constants and parameter structs for merged TPC-H Metal kernels.
// All parameter structs are multiples of 8 bytes (ma_kernels.h contract).

#define MA_TPCH_ROUNDS 16u

// Q01: sums of prices by category. Every row has a 16-bit code,
//   (category * MA_Q01_RATES + discount) * MA_Q01_RATES + tax,
// or MA_Q01_LEFT_OUT. A threadgroup adds up the rows of one task and writes its sums there.
// Bindings: 1 codes (ushort[]), 2 prices (uint2[]), 3 tasks (MAQ01Task[])
#define MA_Q01_CATEGORIES 6u
#define MA_Q01_RATES 101u
#define MA_Q01_LEFT_OUT 65535u
#define MA_Q01_MAX_PRICE 42949672u // 100 times as much fits in 32 bits
#define MA_Q01_MAX_ROWS 65536u     // of a task: sums of so many 16-bit halves fit in 32 bits
struct MAQ01Params {
    ma_u32 tasks;
    ma_u32 reserved;
};
struct MAQ01Sums {
    ma_u64 price;
    ma_u64 discounted; // price * (100 - discount)
    ma_u64 charge;     // price * (100 - discount) * (100 + tax)
};
struct MAQ01Task {
    ma_u32 first, rows;
    ma_u64 invalid; // not 0 if a price is negative or above MA_Q01_MAX_PRICE; the sums are then wrong
    struct MAQ01Sums sums[MA_Q01_CATEGORIES];
};

// Q06: revenue of the selected lines. disc_sel is 0 for all others, else the discount (0..100) + 1.
// Bindings: 1 disc_sel (uchar[]), 2 price (ulong[]), 3 parts (MADiscountTotal[])
struct MAQ06PackedParams {
    ma_u32 rows;
    ma_u32 reserved;
};

// Q03: a hash table of the orders before the cutoff date by customers in cust_bits. order_bits marks
//      their keys, so that most lines are rejected without a look at the table.
// Build bindings: 1 o_key (ulong[]), 2 o_custkey (ulong[]), 3 o_date (int[]), 4 o_prio (int[]),
//                 5 cust_bits (uint[]), 6 ht_keys (atomic uint[]), 7 ht_date (int[]),
//                 8 ht_prio (int[]), 9 order_bits (atomic uint[]), 10 error (atomic uint)
// Probe bindings: 1 l_orderkey (ulong[]), 2 l_price (ulong[]), 3 l_factor (uchar[]),
//                 4 order_bits (uint[]), 5 ht_keys (uint[]), 6 ht_rev_lo (atomic uint[]),
//                 7 ht_rev_hi (atomic uint[]), 8 zero_hits (atomic uint[]), 9 error (atomic uint)
struct MAQ03BuildParams {
    ma_u32 rows;
    ma_u32 ht_mask;      // power-of-2 minus 1
    ma_u32 max_orderkey; // if > 0, set order_bits[key >> 5]
    ma_u32 max_custkey;
    ma_u32 cutoff_day;   // signed int32 bit-pattern
    ma_u32 const_prio;   // signed int32 bit-pattern; used when flags & 1 (skips reading o_prio[])
    ma_u32 flags;        // bit 0: constant o_shippriority
    ma_u32 reserved;
};

struct MAQ03Params {
    ma_u32 rows;
    ma_u32 ht_mask;      // power-of-2 minus 1
    ma_u32 max_orderkey; // if > 0, check order_bits[key >> 5] before probing ht_keys
    ma_u32 reserved;
};

// Dense order maps and bitsets are indexed by key - first. Check the
// original 64-bit key against both inclusive bounds before narrowing.
struct MAOrderKeyRange {
    ma_u32 first;
    ma_u32 last;
};

// Joins that look up each line's order in a dense table: 4 bits per key of the range, at key - first.
// Zero means the order is not wanted, or does not exist.
// The class of an order is its row_class, the cust_class of its customer, or the product of both;
// then one of the two may only be 0 or 1. Classes go up to 15.
// Bindings: 1 o_orderkey (ulong[]), 2 o_custkey (ulong[]), 3 row_class (uchar[rows]),
//           4 cust_class (uchar[max_custkey + 1]), 5 order_class (atomic uint[]), 6 error (atomic uint)
#define MA_TPCH_ORDER_ROW_CLASS 1u
#define MA_TPCH_ORDER_CUST_CLASS 2u
struct MAOrderClassParams {
    MAOrderKeyRange orders;
    ma_u32 rows;
    ma_u32 max_custkey;
    ma_u32 uses; // MA_TPCH_ORDER_* bits; what is not used is not read
    ma_u32 reserved;
};

// The largest sum in each block of a table of 64-bit sums, plus one; 0 if the block has no row.
// The host finds the top rows by looking only into the blocks that can hold one.
// Bindings: 1 lo (uint[]), 2 hi (uint[]), 3 zero_hits (uint[]: rows whose sum is zero),
//           4 blocks (ulong[])
#define MA_TPCH_TOP_BLOCK 512u
struct MATopBlocksParams {
    ma_u32 slots;
    ma_u32 reserved;
};

// Q04: dense bitset semi-join + 5-bin priority count.
// Build bindings: 1 o_key (ulong[]), 2 o_prio_qtr (uchar[]: 0 for orders outside the quarter),
//                 3 order_in_qtr (atomic uint[]), 4 error (atomic uint)
// Mark bindings: 1 l_orderkey (ulong[]), 2 late_bits (uint[]),
//                3 order_in_qtr (uint[]), 4 order_hit (atomic uint[])
// Count bindings: 1 o_key (ulong[]), 2 o_prio_qtr (uchar[]),
//                 3 order_hit (uint[]), 4 counts (atomic uint[8])
struct MAQ04Params {
    MAOrderKeyRange orders;
    ma_u32 rows;
    ma_u32 distinct;  // for ma_q04_build_orders: 1 if two marked orders with one key are an error
};

// Q05: order classes and supp_nat[max_sk+1] hold nation codes 1..N, 0 = skip.
// Bindings: 1 l_orderkey (ulong[]), 2 l_suppkey (ulong[]), 3 l_price (ulong[]),
//           4 l_factor (uchar[]), 5 order_class (uint[]), 6 supp_nat (uchar[]),
//           7 parts (ulong[] of groups*bins), 8 error (atomic uint)
#define MA_Q05_MAX_BINS 8u
struct MAQ05Params {
    MAOrderKeyRange orders;
    ma_u32 rows;
    ma_u32 max_suppkey;
    ma_u32 num_bins;
    ma_u32 reserved;
};

// Q07: 2-country directional shipping revenue across 2 years (4 bins).
// l_pack: 0 = filtered out, else (year_bit << 7) | (100 - discount).
// Order classes / supp_nat: 0 = other, 1 = nation1, 2 = nation2.
// Bindings: 1 l_orderkey (ulong[]), 2 l_suppkey (ulong[]), 3 l_price (ulong[]),
//           4 l_pack (uchar[]), 5 order_class (uint[]), 6 supp_nat (uchar[]),
//           7 parts (ulong[] of groups*4), 8 error (atomic uint)
struct MAQ07Params {
    MAOrderKeyRange orders;
    ma_u32 rows;
    ma_u32 max_suppkey;
};

// Q08: national market share (4 bins: total_y0, target_y0, total_y1, target_y1).
// Order classes: 0 = skip, 1 = year0, 2 = year1. supp_cls: 0 = skip, 1 = other nation, 2 = target.
// Bindings: 1 l_partkey (ulong[]), 2 l_suppkey (ulong[]), 3 l_orderkey (ulong[]),
//           4 l_price (ulong[]), 5 l_factor (uchar[]), 6 part_bits (uint[]),
//           7 supp_cls (uchar[]), 8 order_class (uint[]),
//           9 parts (ulong[] of groups*4), 10 error (atomic uint)
struct MAQ08Params {
    MAOrderKeyRange orders;
    ma_u32 rows;
    ma_u32 max_partkey;
    ma_u32 max_suppkey;
    ma_u32 reserved;
};

// Q09: product type profit measure (up to 32 nations x 15 years).
// The wanted parts are bits of part_bits; part_ranks[w] counts the bits before word w, so a wanted
// part has a dense rank. Its suppliers and their costs are in part_supp[rank * 8 ..], part_count[rank]
// of them. Order classes hold the year, counted from 1.
// Build bindings: 1 ps_partkey (ulong[]), 2 ps_suppkey (ulong[]), 3 ps_supplycost (long[]),
//                 4 part_bits (uint[]), 5 part_ranks (uint[]), 6 part_count (atomic uint[]),
//                 7 part_supp (uint2[]), 8 error (atomic uint)
// Join bindings: 1 l_partkey (ulong[]), 2 l_suppkey (ulong[]), 3 l_orderkey (ulong[]), 4 l_price (ulong[]),
//                5 l_pack (ushort[]: quantity << 8 | 100 - discount), 6 part_bits, 7 part_ranks,
//                8 part_count, 9 part_supp, 10 supp_nat (uchar[]: nation + 1), 11 order_class (uint[]),
//                12 bins (atomic uint[] of nations*years*MA_Q09_BIN_WORDS), 13 error (atomic uint)
#define MA_Q09_MAX_SUPP_PER_PART 8u
#define MA_Q09_MAX_NATIONS 32u
#define MA_Q09_MAX_YEARS 15u
// Words of a bin: gains lo, hi; losses lo, hi; rows. The profit is gains - losses.
#define MA_Q09_BIN_WORDS 5u
struct MAQ09BuildParams {
    ma_u32 rows;
    ma_u32 max_partkey;
    ma_u32 max_suppkey;
    ma_u32 reserved;
};
struct MAQ09JoinParams {
    MAOrderKeyRange orders;
    ma_u32 rows;
    ma_u32 max_partkey;
    ma_u32 max_suppkey;
    ma_u32 num_nations;
    ma_u32 num_years;
    ma_u32 reserved;
};

// Q10: returned-item reporting for a quarter (GPU builds orders HT + probes lineitem into dense cust_rev[]).
// Build bindings: 1 o_key (ulong[]), 2 o_custkey (ulong[]), 3 o_date (int[]),
//                 4 ht_keys (atomic uint[]), 5 ht_ck (uint[]), 6 order_bits (atomic uint[]), 7 error (atomic uint)
// Probe bindings: 1 l_orderkey (ulong[]), 2 l_price (ulong[]), 3 l_factor (uchar[]),
//                 4 order_bits (uint[]), 5 ht_keys (uint[]), 6 ht_ck (uint[]),
//                 7 cust_rev_lo (atomic uint[]), 8 cust_rev_hi (atomic uint[]),
//                 9 zero_hits (atomic uint[]), 10 error (atomic uint)
struct MAQ10BuildParams {
    ma_u32 rows;
    ma_u32 ht_mask;
    ma_u32 max_orderkey;
    ma_u32 max_custkey;
    ma_u32 start_day;
    ma_u32 end_day;
};
struct MAQ10ProbeParams {
    ma_u32 rows;
    ma_u32 ht_mask;
    ma_u32 max_orderkey;
    ma_u32 max_custkey;
};

// Q12: shipping modes & order priority (GPU builds 2-bit order_cls[] + probes compacted candidates).
// Build bindings: 1 o_key (ulong[]), 2 o_is_hi (uchar[]), 3 order_cls (atomic uint[]), 4 error (atomic uint)
// Probe bindings: 1 l_orderkey (ulong[]), 2 packed_cand (uint[], (row<<2)|mode),
//                 3 order_cls (uint[]), 4 counts (atomic uint[4])
struct MAQ12BuildParams {
    MAOrderKeyRange orders;
    ma_u32 rows;
    ma_u32 reserved;
};
struct MAQ12ProbeParams {
    MAOrderKeyRange orders;
    ma_u32 count;
    ma_u32 reserved;
};

// Q13: customer distribution: counts each customer's orders, then the customers with each count.
// Count bindings: 1 o_custkey (ulong[]), 2 excluded (uchar[]), 3 cust_count (atomic uint[])
// Histogram bindings: 1 cust_present (uint[]: bits), 2 cust_count (uint[]),
//                     3 hist (atomic uint[max_hist]), 4 error (atomic uint): a count of max_hist or more
#define MA_Q13_MAX_HIST 1024u
struct MAQ13CountParams {
    ma_u32 first;  // row
    ma_u32 rows;
    ma_u32 max_custkey;
    ma_u32 reserved;
};
struct MAQ13HistParams {
    ma_u32 max_custkey;
    ma_u32 max_hist;
};

// Q14: promotion effect (2 sums: total_rev, promo_rev).
// part_cls: 0 = missing, 1 = non-promo, 2 = promo.
struct MAQ14Params {
    ma_u32 rows;
    ma_u32 max_partkey;
};

// Q15: top supplier revenue over quarter (dense supp_rev[max_sk+1]).
struct MAQ15Params {
    ma_u32 rows;
    ma_u32 max_suppkey;
};

// Q17: small-quantity-order revenue (2-pass GPU: compact + per-part (sum_qty, cnt), then filter < 0.2*avg).
struct MAQ17Pass1Params {
    ma_u32 rows;
    ma_u32 max_partkey;
    ma_u32 max_cand;
    ma_u32 reserved;
};
struct MAQ17Pass2Params {
    ma_u32 cand_count;
    ma_u32 reserved;
};

// Q18: large volume customer (orders with a larger sum of quantities than the threshold).
struct MAQ18SumParams {
    ma_u32 rows;
    ma_u32 max_orderkey;
    ma_u32 threshold;
    ma_u32 max_out;
};

// Q19: discounted revenue across 3 part clauses.
struct MAQ19Params {
    ma_u32 rows;
    ma_u32 max_partkey;
    ma_u32 min_qty0;
    ma_u32 max_qty0;
    ma_u32 min_qty1;
    ma_u32 max_qty1;
    ma_u32 min_qty2;
    ma_u32 max_qty2;
};

// Q20: potential part promotion (zero-hash flat 8-slot forest-part bucket sum on GPU).
#define MA_Q20_MAX_SUPP_PER_PART 8u
struct MAQ20Params {
    ma_u32 rows;
    ma_u32 max_partkey;
    ma_u32 max_suppkey;
    ma_u32 sums;                // of quantities. The word after them is set if one does not fit.
};

// Q21: suppliers who kept orders waiting, in one pass over lines sorted by order.
struct MAQ21Params {
    MAOrderKeyRange orders;
    ma_u32 rows;
    ma_u32 max_suppkey;
};

// Q22: global sales opportunity (marks the customers that have orders).
struct MAQ22MarkParams {
    ma_u32 rows;
    ma_u32 max_custkey;
};
