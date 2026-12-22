#pragma once
#include "ma_kernels.h"

// Shared constants and parameter structs for merged TPC-H Metal kernels.
// All parameter structs are multiples of 8 bytes (ma_kernels.h contract).

#define MA_TPCH_ROUNDS 16u

// Q01: packed uint32 per row:
//   bit 31      : include (l_shipdate <= cutoff)
//   bits [28..30]: code (0..5)
//   bits [16..27]: quantity (0..4095)
//   bits [8..15] : discount (0..100)
//   bits [0..7]  : tax (0..100)
// Bindings: 1 packed (uint[]), 2 price (ulong[]), 3 parts (MAPriceTotal[]), 4 error (atomic uint)
struct MAQ01PackedParams {
    ma_u32 rows;
    ma_u32 reserved;
};

// Q06: uint8 discount-or-zero per row (0 = filtered out, else discount 0..100).
// Bindings: 1 disc_sel (uchar[]), 2 price (ulong[]), 3 parts (MADiscountTotal[])
struct MAQ06PackedParams {
    ma_u32 rows;
    ma_u32 reserved;
};

// Q02: filter partsupp by dense part_ok & supp_ok bitsets, atomic min cost per part,
// and compact matching (partkey, suppkey, supplycost) triples.
// Bindings: 1 ps_partkey (ulong[]), 2 ps_suppkey (ulong[]), 3 ps_supplycost (long[]),
//           4 part_bits (uint[]), 5 supp_bits (uint[]), 6 min_cost (atomic uint[]),
//           7 out_pk (uint[]), 8 out_sk (uint[]), 9 out_cost (int[]),
//           10 out_count (atomic uint), 11 error (atomic uint)
struct MAQ02Params {
    ma_u32 rows;
    ma_u32 max_partkey;
    ma_u32 max_suppkey;
    ma_u32 out_capacity;
};

// Q03: open-addressing hash table on qualifying orders (GPU filters o_orderdate < cutoff
//      && cust_bits[o_custkey] directly — zero CPU filter/copy!) + dense order_bits pre-filter!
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

// Q04: dense bitset semi-join + 5-bin priority count.
// Mark bindings: 1 l_orderkey (ulong[]), 2 late_bits (uint[]),
//                3 order_in_qtr (uint[]), 4 order_hit (atomic uint[]), 5 error (atomic uint)
// Count bindings: 1 qual_ok (uint[]), 2 qual_prio (uchar[]),
//                 3 order_hit (uint[]), 4 counts (atomic uint[8])
struct MAQ04Params {
    MAOrderKeyRange orders;
    ma_u32 rows;
    ma_u32 reserved;
};

// Q05: dense order_nat[order_key_span] (uchar, 0=skip, 1..N=nation code) + supp_nat[max_sk+1] (uchar).
// Bindings: 1 l_orderkey (ulong[]), 2 l_suppkey (ulong[]), 3 l_price (ulong[]),
//           4 l_factor (uchar[]), 5 order_nat (uchar[]), 6 supp_nat (uchar[]),
//           7 parts (ulong[] of groups*8*bins), 8 error (atomic uint)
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
// order_nat / supp_nat: 0 = other, 1 = nation1, 2 = nation2.
// Bindings: 1 l_orderkey (ulong[]), 2 l_suppkey (ulong[]), 3 l_price (ulong[]),
//           4 l_pack (uchar[]), 5 order_nat (uchar[]), 6 supp_nat (uchar[]),
//           7 parts (ulong[] of groups*8*4), 8 error (atomic uint)
struct MAQ07Params {
    MAOrderKeyRange orders;
    ma_u32 rows;
    ma_u32 max_suppkey;
};

// Q08: national market share (4 bins: total_y0, target_y0, total_y1, target_y1).
// order_yr: 0 = skip, 1 = year0, 2 = year1.
// Bindings: 1 l_partkey (ulong[]), 2 l_suppkey (ulong[]), 3 l_orderkey (ulong[]),
//           4 l_price (ulong[]), 5 l_factor (uchar[]), 6 part_bits (uint[]),
//           7 supp_target_bits (uint[]), 8 order_yr (uchar[]),
//           9 parts (ulong[] of groups*8*4), 10 error (atomic uint)
struct MAQ08Params {
    MAOrderKeyRange orders;
    ma_u32 rows;
    ma_u32 max_partkey;
    ma_u32 max_suppkey;
    ma_u32 reserved;
};

// Q09: product type profit measure (up to 32 nations x 16 years = 512 bins).
// Build partsupp HT (filtered by part_green_bits):
//   key = (pk << 24) | sk (non-zero; requires sk < 2^24, pk < 2^40) -> int supplycost.
//   Bindings: 1 ps_pk (ulong[]), 2 ps_sk (ulong[]), 3 ps_cost (long[]), 4 part_bits (uint[]),
//             5 ht_pk (atomic uint[]), 6 ht_sk (uint[]), 7 ht_cost (int[]), 8 error (atomic uint)
//   Wait: use split (ht_pk_lo + ht_sk) or 64-bit CAS? Metal 3.1 has atomic_uint (32-bit);
//   pack (pk << 20) | sk? No, SF10 pk up to 2M (21 bits) + sk up to 100K (17 bits) = 38 bits!
//   Solution: lock-free 32-bit atomic key tag = `slot_claimed` via `ht_tag = (pk << 11) ^ sk`?
//   Even cleaner: use `ht_state` atomic_uint (0=empty, 1=writing, 2=ready) spin-insert — wait,
//   no spinlocks on GPU (SIMD deadlock risk!). Instead: since `ps_partkey` is unique per `(pk, sk)`,
//   pack `pk` (<= 2^24-1) and `sk` (<= 2^20-1) by storing `ht_pk` (atomic_uint, 0=empty) when
//   we compact matching green partsupp rows into `ht`? Wait: multiple suppliers share a `pk`, so
//   `ht_pk` alone isn't unique! Better: **1-bit `claimed` via `atomic_exchange` -> NO, just
//   use a 2-pass count + scatter OR build the 440K-entry hash table on CPU in 2 ms?
//   WAIT: on GPU, `uint key = (uint(pk) * 131072u) + uint(sk)`? No, 2M * 100K = 2e11 > 2^32.
//   EVEN BETTER: remember `part_green` has ONLY ~110,000 matching parts (`p_name contains "green"` = 5.5% of 2M)!!
//   Remap green `pk -> dense_green_id` in `1..110,000` (17 bits!)!!
//   AND `sk` is in `1..100,000` (17 bits!) — OR `110K * 4 = 440K` partsupp rows:
//   EVERY green part has ONLY ~4 suppliers in `partsupp`!
//   Store `green_id[max_pk + 1]` (`uint32_t`, 8 MB, 0 = not green, 1..G = dense id)!
//   Then `key32 = (green_id << 17) | sk`? Wait: 110K * 100K still needs 34 bits...
//   WAIT: in `partsupp`, EVERY `ps_partkey` has AT MOST 4 suppliers (or up to 8)!
//   So a **direct flat bucket array `green_sk[G * 4]` + `green_cost[G * 4]`** (110K * 4 * 8 = **3.5 MB!!**)
//   needs **ZERO HASHING AT ALL!!**
//   At build time: `slot = atomic_fetch_add(&green_cnt[gid], 1)` -> if `slot < 8`, write
//   `green_sk[gid * 8 + slot] = sk`, `green_cost[gid * 8 + slot] = cost` (else set `error` -> fallback!)!!
//   At probe time: loop `for (k = 0; k < green_cnt[gid]; ++k)` (ALWAYS 4 iterations = **1 single cache line in L1/SLC!!**)!
//   NO HASH COLLISIONS! NO 64-BIT ATOMICS! 3.5 MB FITS IN L2 CACHE! 4X FASTER THAN ANY HASH TABLE!
#define MA_Q09_MAX_SUPP_PER_PART 8u
#define MA_Q09_MAX_NATIONS 32u
#define MA_Q09_MAX_YEARS 16u
struct MAQ09BuildParams {
    ma_u32 rows;
    ma_u32 max_partkey;
    ma_u32 max_suppkey;
    ma_u32 reserved;
};
struct MAQ09ProbeParams {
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

// Q11: important stock identification (merged GPU partsupp semi-join + per-part sum + grand total).
// Bindings: 1 ps_pk (ulong[]), 2 ps_sk (ulong[]), 3 ps_cost (long[]), 4 ps_qty (ushort[]),
//           5 supp_bits (uint[]), 6 part_lo (atomic uint[]), 7 part_hi (atomic uint[]),
//           8 total_lo (atomic uint), 9 total_hi (atomic uint), 10 error (atomic uint)
struct MAQ11Params {
    ma_u32 rows;
    ma_u32 max_partkey;
    ma_u32 max_suppkey;
    ma_u32 reserved;
};

struct MAQ11HitsParams {
    ma_u32 hit_count;
    ma_u32 max_partkey;
    ma_u32 max_out;
    ma_u32 reserved;
    ma_u64 threshold_div;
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

// Q13: customer distribution (coalesced w1 filter + 1-walk subtraction + TG-SRAM histogram).
#define MA_Q13_MAX_HIST 1024u
struct MAQ13RgDesc {
    ma_u64 byte_off;
    ma_u32 byte_len;
    ma_u32 row_base;
    ma_u32 rows;
    ma_u32 reserved;
};
struct MAQ13FindW1Params {
    ma_u64 byte_base;  // 16B-aligned start offset into ocmt_buf for this batch (or rg_start for _rgs)
    ma_u32 n_words;    // number of uint32 words in this batch (or rg_count for _rgs)
    ma_u32 batch_bytes;// byte length of this batch (or tgs_per_rg for _rgs)
    ma_u32 w1_len;     // 4..32
    ma_u32 w1_u32;     // first 4 bytes of w1 (little-endian)
    ma_u32 w1_words[8];
};
struct MAQ13ScanParams {
    ma_u32 rg_start;   // first RG index in rgs[] for this batch
    ma_u32 rg_count;   // number of RGs in this batch
    ma_u32 max_custkey;
    ma_u32 w1_len;
    ma_u32 w2_len;
    ma_u32 reserved;
    ma_u32 w1_words[8];
    ma_u32 w2_words[8];
};
#define MA_Q13_WALK_TGS_PER_RG 8u
struct MAQ13SubParams {
    ma_u32 total_rgs;
    ma_u32 max_custkey;
    ma_u32 max_excl;
    ma_u32 reserved;
};
struct MAQ13CountParams {
    ma_u32 rows;
    ma_u32 max_custkey;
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

// Q16: parts/supplier relationship (compact surviving (cat<<32)|sk pairs).
struct MAQ16Params {
    ma_u32 rows;
    ma_u32 max_partkey;
    ma_u32 max_suppkey;
    ma_u32 max_out;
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

// Q18: large volume customer (verified-sorted l_orderkey run sum > threshold + orders filter).
struct MAQ18SumParams {
    ma_u32 rows;
    ma_u32 max_orderkey;
    ma_u32 threshold;
    ma_u32 reserved;
};
struct MAQ18FilterParams {
    ma_u32 rows;
    ma_u32 max_orderkey;
    ma_u32 max_out;
    ma_u32 reserved;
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
    ma_u32 reserved;
};

// Q21: suppliers who kept orders waiting (single-pass sorted l_orderkey run evaluator on GPU!).
struct MAQ21Params {
    MAOrderKeyRange orders;
    ma_u32 rows;
    ma_u32 max_suppkey;
};

// Q22: global sales opportunity (GPU marks has_order bits + anti-joins & aggregates 7 country bins).
struct MAQ22MarkParams {
    ma_u32 rows;
    ma_u32 max_custkey;
};
struct MAQ22AggParams {
    ma_u32 rows;
    ma_u32 max_custkey;
    ma_u32 thresh_lo;
    ma_u32 thresh_hi;
};
