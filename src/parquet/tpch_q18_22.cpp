// Fused Parquet-to-Metal query routes for TPC-H Q18–Q22.
// Every function opens and reads Parquet files fresh on every call, validates
// schema/domain/overflow preconditions, executes on the Metal GPU, and returns
// MA_ENOTSUP when the caller should fall back to the general relational plan.

#include "tpch_common.hpp"
#include "../kernels/tpch_fused.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ma::parquet_scan::tpch {

namespace {

// Find single nationkey matching `nation_name` (returns -1 if not found).
inline int64_t find_nationkey_by_name(const char* root, std::string_view nation_name) {
    auto n_mp = open_table(root, "nation");
    const int n_key_c  = require_int_col(n_mp, "n_nationkey");
    const int n_name_c = require_col(n_mp, "n_name", PT_BYTE_ARRAY);
    const int64_t n_rows = n_mp.num_rows();
    std::vector<int64_t> keys(static_cast<size_t>(n_rows));
    std::vector<std::string> names;
    if (!read_col_int_parallel(n_mp, n_key_c, keys.data()) ||
        !read_all_strings(n_mp, n_name_c, names))
        throw Error(MA_ENOTSUP, "failed reading nation");
    for (int64_t i = 0; i < n_rows; ++i) {
        if (names[static_cast<size_t>(i)] == nation_name) return keys[static_cast<size_t>(i)];
    }
    return -1;
}

} // namespace

// ============================================================================
// Q18: Unified GPU wide Zstd (l_orderkey + o_totalprice + o_custkey) ||
//      CPU (o_orderkey + l_quantity + o_orderdate) + sorted-run GPU sum/filter + late c_name gather
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q18(ma_context* ctx, const char* root,
                                          int32_t qty_threshold,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (qty_threshold < 0) throw Error(MA_EINVAL, "negative q18 threshold");

        MappedParquet cust_mp, ord_mp, li_mp;
        parallel::run_lanes(3, [&](unsigned lane) {
            if (lane == 0) cust_mp = open_table(root, "customer");
            else if (lane == 1) ord_mp = open_table(root, "orders");
            else li_mp = open_table(root, "lineitem");
        });
        const int64_t li_rows = li_mp.num_rows();
        const int64_t o_rows  = ord_mp.num_rows();
        if (!li_rows || !o_rows || !cust_mp.num_rows()) {
            export_batch(
                {arrow::field("c_name", arrow::utf8()), arrow::field("o_custkey", arrow::int64()),
                 arrow::field("o_orderkey", arrow::int64()), arrow::field("o_orderdate", arrow::int32()),
                 arrow::field("o_totalprice", arrow::int64()), arrow::field("quantity", arrow::int64())},
                {make_str_array({}), make_i64_array({}), make_i64_array({}),
                 make_i32_array({}), make_i64_array({}), make_i64_array({})},
                0, out_schema, out_array);
            return;
        }
        gpu::require_gpu(ctx, static_cast<uint64_t>(li_rows));

        const int c_ck_c = require_col(cust_mp, "c_custkey", PT_INT64);
        const int c_nm_c = require_col(cust_mp, "c_name", PT_BYTE_ARRAY);
        const int o_ok_c = require_col(ord_mp, "o_orderkey", PT_INT64);
        const int o_ck_c = require_col(ord_mp, "o_custkey", PT_INT64);
        const int o_dt_c = require_date_i32(ord_mp, "o_orderdate");
        const int o_tp_c = require_decimal_i64(ord_mp, "o_totalprice", 2);
        const int l_ok_c = require_col(li_mp, "l_orderkey", PT_INT64);
        const int l_qt_c = require_decimal_i64(li_mp, "l_quantity", 2);

        int64_t o_min = 0, o_max = 0;
        if (!read_minmax_i64(ord_mp, o_ok_c, o_min, o_max) || o_min <= 0 || o_max > (128ll << 20))
            throw Error(MA_ENOTSUP, "q18 orderkey domain outside dense fast path");

        const uint32_t max_ok = static_cast<uint32_t>(o_max);
        // Balanced GPU+CPU split: GPU decodes 52% l_orderkey + 40% o_totalprice (~9.5ms hot / ~22ms cold!)
        // overlapped with CPU decoding 48% l_orderkey + 60% o_totalprice + 100% o_orderkey + l_quantity (~21ms)!
        // o_orderdate is deferred and gathered ONLY for the <=~570 qualifying orders via O(1) RgI32RandomAccess!
        auto l_qty_buf = gpu::scratch(ctx, static_cast<uint64_t>(li_rows), Fill::unfilled);
        auto* l_qty    = mutable_data(l_qty_buf.get());

        auto overlap_q18 = [&]() -> bool {
            const int l_nrg = li_mp.num_row_groups();
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(l_nrg), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rsc, dsc, psc;
                for (;;) {
                    const int rg = next.fetch_add(1, std::memory_order_relaxed);
                    if (rg >= l_nrg || !ok.load(std::memory_order_relaxed)) break;
                    if (!read_rg_mapped_i64(li_mp, rg, l_qt_c, l_qty + li_mp.rg_offset(rg), rsc, dsc, psc,
                            [](int64_t v, bool& valid) -> uint8_t {
                                if (v < 0 || (v % 100) != 0 || (v / 100) > 255) { valid = false; return 0u; }
                                return static_cast<uint8_t>(v / 100);
                            })) {
                        ok = false; break;
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_multi_table_het(
                ctx,
                {{&li_mp,  l_ok_c, 8, true, 72},
                 {&ord_mp, o_tp_c, 8, true, 62},
                 {&ord_mp, o_ok_c, 8, true, 62}},
                bufs, /*gpu_pct=*/100, overlap_q18, /*wide_mode=*/true,
                /*min_gpu_frames=*/400, /*min_gpu_bytes=*/8u << 20))
            throw Error(MA_ENOTSUP, "q18 fast scan unsupported");

        // Single merged GPU kernel `ma_q18_sum_compact`: emits ONLY the ~570 qualifying (ok, qty) pairs!
        // Eliminates 120 MB zeroed big_qty_buf AND eliminates ma_q18_filter_orders completely!
        const uint32_t max_out = static_cast<uint32_t>(std::min<int64_t>(o_rows, 262144ll));
        auto out_ok_buf  = gpu::scratch(ctx, uint64_t(max_out) * 4ull, Fill::unfilled);
        auto out_qty_buf = gpu::scratch(ctx, uint64_t(max_out) * 4ull, Fill::unfilled);
        auto out_cnt_buf = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        auto err_buf     = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);

        const MAQ18SumParams sp{static_cast<uint32_t>(li_rows), max_ok, static_cast<uint32_t>(qty_threshold), max_out};
        {
            gpu::Batch batch(ctx);
            batch.dispatch("ma_q18_sum_compact", sp,
                           {gpu::bind_new(bufs[0], ctx), gpu::bind_new(l_qty_buf, ctx),
                            gpu::bind_new(out_ok_buf, ctx), gpu::bind_new(out_qty_buf, ctx),
                            gpu::bind_new(out_cnt_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * 4u));
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q18 unsorted l_orderkey or overflow");
        record_gpu(ctx, 1, 0, 0, 0);

        const uint32_t n_hit = gpu::word(out_cnt_buf, ctx);
        if (!n_hit) {
            export_batch(
                {arrow::field("c_name", arrow::utf8()), arrow::field("o_custkey", arrow::int64()),
                 arrow::field("o_orderkey", arrow::int64()), arrow::field("o_orderdate", arrow::int32()),
                 arrow::field("o_totalprice", arrow::int64()), arrow::field("quantity", arrow::int64())},
                {make_str_array({}), make_i64_array({}), make_i64_array({}),
                 make_i32_array({}), make_i64_array({}), make_i64_array({})},
                0, out_schema, out_array);
            return;
        }

        const auto* hit_ok   = reinterpret_cast<const uint32_t*>(read(out_ok_buf.get(), ctx).data);
        const auto* hit_qty  = reinterpret_cast<const uint32_t*>(read(out_qty_buf.get(), ctx).data);
        const auto* o_tp_all = reinterpret_cast<const int64_t*>(read(bufs[1].get(), ctx).data);
        const auto* ook_p    = reinterpret_cast<const int64_t*>(read(bufs[2].get(), ctx).data);

        // Verify orders.o_orderkey RG-level sortedness so we can binary-search ~570 hits in 0.02 ms!
        const int o_nrg = ord_mp.num_row_groups();
        bool rgs_sorted = true;
        int64_t prev_rg_max = INT64_MIN;
        for (int rg = 0; rg < o_nrg; ++rg) {
            if (!ord_mp.row_group(rg).num_rows) continue;
            const auto& cm = ord_mp.row_group(rg).columns[o_ok_c];
            if (!cm.has_i64_minmax || cm.min_i64 <= prev_rg_max) { rgs_sorted = false; break; }
            prev_rg_max = cm.max_i64;
        }

        struct Cand18 { int64_t tp; int32_t dt; int64_t ok; int64_t ck; int64_t qty; uint32_t o_row; };
        std::vector<Cand18> cands;
        cands.reserve(n_hit);
        if (rgs_sorted) {
            bool all_found = true;
            for (uint32_t i = 0; i < n_hit; ++i) {
                const int64_t tgt = static_cast<int64_t>(hit_ok[i]);
                // Binary search RG via min/max stats, then binary search inside RG (check duplicates too).
                int lo = 0, hi = o_nrg - 1;
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (ord_mp.row_group(mid).columns[o_ok_c].max_i64 < tgt) lo = mid + 1;
                    else hi = mid;
                }
                const int64_t rbeg = ord_mp.rg_offset(lo);
                const int64_t rend = rbeg + ord_mp.row_group(lo).num_rows;
                const int64_t* it = std::lower_bound(ook_p + rbeg, ook_p + rend, tgt);
                if (it != ook_p + rend && *it == tgt) {
                    const uint32_t r = static_cast<uint32_t>(it - ook_p);
                    cands.push_back({o_tp_all[r], 0, tgt, 0ll, int64_t(hit_qty[i]) * 100ll, r});
                } else {
                    all_found = false;
                    break;
                }
            }
            if (!all_found) { cands.clear(); rgs_sorted = false; }
        }
        if (!rgs_sorted) {
            std::unordered_map<int64_t, uint32_t> hit_map;
            hit_map.reserve(n_hit * 2u + 8u);
            for (uint32_t i = 0; i < n_hit; ++i) hit_map.emplace(static_cast<int64_t>(hit_ok[i]), hit_qty[i]);
            for (int64_t r = 0; r < o_rows; ++r) {
                auto it = hit_map.find(ook_p[r]);
                if (it != hit_map.end()) {
                    cands.push_back({o_tp_all[r], 0, ook_p[r], 0ll, int64_t(it->second) * 100ll,
                                     static_cast<uint32_t>(r)});
                }
            }
        }
        // Pre-prune to Top-100 (+ any exact o_totalprice ties with #100) BEFORE reading o_orderdate & o_custkey!
        if (cands.size() > 100) {
            std::sort(cands.begin(), cands.end(), [](const Cand18& a, const Cand18& b) {
                return a.tp != b.tp ? a.tp > b.tp : a.ok < b.ok;
            });
            size_t keep = 100;
            while (keep < cands.size() && cands[keep].tp == cands[99].tp) ++keep;
            cands.resize(keep);
        }

        // Late RG-pruned o_custkey + O(1) RA o_orderdate gather for ONLY the <=~100 winning rows!
        {
            std::vector<std::vector<std::pair<int64_t, size_t>>> o_rg_wants(static_cast<size_t>(o_nrg));
            for (size_t i = 0; i < cands.size(); ++i) {
                const int64_t r = static_cast<int64_t>(cands[i].o_row);
                int lo = 0, hi = o_nrg - 1;
                while (lo < hi) {
                    const int mid = (lo + hi + 1) >> 1;
                    if (ord_mp.rg_offset(mid) <= r) lo = mid;
                    else hi = mid - 1;
                }
                o_rg_wants[lo].emplace_back(r - ord_mp.rg_offset(lo), i);
            }
            std::vector<int> o_active;
            for (int rg = 0; rg < o_nrg; ++rg) if (!o_rg_wants[rg].empty()) o_active.push_back(rg);
            std::atomic<size_t> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(o_active.size()), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rsc, dsc, psc, rsc2, dsc2, psc2;
                std::vector<int64_t> fb;
                std::vector<int32_t> dt_fb;
                RgI32RandomAccess dt_ra;
                for (;;) {
                    const size_t ai = next.fetch_add(1, std::memory_order_relaxed);
                    if (ai >= o_active.size() || !ok.load(std::memory_order_relaxed)) break;
                    const int rg = o_active[ai];
                    const int64_t* ckp = nullptr;
                    if (!open_rg_i64_view(ord_mp, rg, o_ck_c, ckp, fb, rsc, dsc, psc)) { ok = false; break; }
                    const bool ra_ok = dt_ra.open(ord_mp, rg, o_dt_c, rsc2, dsc2, psc2);
                    if (!ra_ok) {
                        dt_fb.resize(static_cast<size_t>(ord_mp.row_group(rg).num_rows));
                        if (!read_rg_i32(ord_mp, rg, o_dt_c, dt_fb.data(), rsc2, dsc2, psc2)) { ok = false; break; }
                    }
                    for (const auto& [lr, wi] : o_rg_wants[rg]) {
                        cands[wi].ck = ckp[lr];
                        if (ra_ok) {
                            int32_t dv = 0;
                            if (!dt_ra.get(static_cast<uint32_t>(lr), dv)) { ok = false; break; }
                            cands[wi].dt = dv;
                        } else {
                            cands[wi].dt = dt_fb[static_cast<size_t>(lr)];
                        }
                    }
                }
            });
            if (!ok.load()) throw Error(MA_ENOTSUP, "q18 late o_custkey/o_orderdate gather failed");
        }

        auto cmp18 = [](const Cand18& a, const Cand18& b) {
            if (a.tp != b.tp) return a.tp > b.tp;
            if (a.dt != b.dt) return a.dt < b.dt;
            return a.ok < b.ok;
        };
        std::sort(cands.begin(), cands.end(), cmp18);
        if (cands.size() > 100) cands.resize(100);
        const size_t out_n = cands.size();

        // RG-pruned late c_name gather for ONLY the <=100 winners (< 0.4 ms!).
        const int c_nrg = cust_mp.num_row_groups();
        std::vector<int64_t> c_rows_id(out_n, -1);
        std::vector<std::vector<size_t>> rg_wants(static_cast<size_t>(c_nrg));
        for (size_t i = 0; i < out_n; ++i) {
            const int64_t ck = cands[i].ck;
            for (int rg = 0; rg < c_nrg; ++rg) {
                const auto& cm = cust_mp.row_group(rg).columns[c_ck_c];
                if (!cm.has_i64_minmax || (ck >= cm.min_i64 && ck <= cm.max_i64))
                    rg_wants[rg].push_back(i);
            }
        }
        std::vector<int> active_rgs;
        for (int rg = 0; rg < c_nrg; ++rg) if (!rg_wants[rg].empty()) active_rgs.push_back(rg);
        {
            std::atomic<size_t> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(active_rgs.size()), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rsc, dsc, psc;
                std::vector<int64_t> cks;
                for (;;) {
                    const size_t ai = next.fetch_add(1, std::memory_order_relaxed);
                    if (ai >= active_rgs.size() || !ok.load(std::memory_order_relaxed)) break;
                    const int rg = active_rgs[ai];
                    const int64_t n = cust_mp.row_group(rg).num_rows;
                    if (!n) continue;
                    cks.resize(static_cast<size_t>(n));
                    if (!read_rg_i64(cust_mp, rg, c_ck_c, cks.data(), rsc, dsc, psc)) { ok = false; break; }
                    const int64_t base = cust_mp.rg_offset(rg);
                    for (size_t wi : rg_wants[rg]) {
                        const int64_t tgt = cands[wi].ck;
                        int64_t found = -1;
                        if (cks[0] <= cks[n - 1]) {
                            auto it = std::lower_bound(cks.begin(), cks.begin() + n, tgt);
                            if (it != cks.begin() + n && *it == tgt) found = static_cast<int64_t>(it - cks.begin());
                        }
                        if (found < 0) {
                            for (int64_t r = 0; r < n; ++r) if (cks[r] == tgt) { found = r; break; }
                        }
                        if (found >= 0) c_rows_id[wi] = base + found;
                    }
                }
            });
            if (!ok.load()) throw Error(MA_ENOTSUP, "q18 customer lookup failed");
        }
        for (size_t i = 0; i < out_n; ++i) {
            if (c_rows_id[i] < 0) throw Error(MA_ENOTSUP, "q18 winning customer missing");
        }

        std::vector<std::string> out_cname;
        if (!gather_multi_strings({{&cust_mp, c_nm_c, &c_rows_id, &out_cname}}))
            throw Error(MA_ENOTSUP, "q18 c_name gather failed");

        std::vector<int64_t> out_ck(out_n), out_ok(out_n), out_tp(out_n), out_qty(out_n);
        std::vector<int32_t> out_dt(out_n);
        for (size_t i = 0; i < out_n; ++i) {
            out_ck[i]  = cands[i].ck;
            out_ok[i]  = cands[i].ok;
            out_dt[i]  = cands[i].dt;
            out_tp[i]  = cands[i].tp;
            out_qty[i] = cands[i].qty;
        }
        export_batch(
            {arrow::field("c_name", arrow::utf8()), arrow::field("o_custkey", arrow::int64()),
             arrow::field("o_orderkey", arrow::int64()), arrow::field("o_orderdate", arrow::int32()),
             arrow::field("o_totalprice", arrow::int64()), arrow::field("quantity", arrow::int64())},
            {make_str_array(out_cname), make_i64_array(out_ck), make_i64_array(out_ok),
             make_i32_array(out_dt), make_i64_array(out_tp), make_i64_array(out_qty)},
            static_cast<int64_t>(out_n), out_schema, out_array);
    });
}

// ============================================================================
// Q19: Het GPU+CPU (l_partkey + l_extendedprice) || CPU (part_bucket + packed l_pack) + ma_q19_join_agg
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q19(ma_context* ctx, const char* root,
                                          const char* b0, const char* b1, const char* b2,
                                          const int32_t* qty_bounds6,
                                          int64_t* out_rev, uint32_t* out_cnt) {
    return api(ctx, [&] {
        if (!b0 || !b1 || !b2 || !qty_bounds6 || !out_rev || !out_cnt) throw Error(MA_EINVAL, "null q19 args");
        const std::string_view b0_sv(b0), b1_sv(b1), b2_sv(b2);

        MappedParquet part_mp, li_mp;
        parallel::run_lanes(2, [&](unsigned lane) {
            if (lane == 0) part_mp = open_table(root, "part");
            else li_mp = open_table(root, "lineitem");
        });
        const int64_t li_rows = li_mp.num_rows();
        if (!li_rows || !part_mp.num_rows()) {
            *out_rev = 0; *out_cnt = 0;
            return;
        }
        gpu::require_gpu(ctx, static_cast<uint64_t>(li_rows));

        const int p_pk_c   = require_col(part_mp, "p_partkey", PT_INT64);
        const int p_br_c   = require_col(part_mp, "p_brand", PT_BYTE_ARRAY);
        const int p_cn_c   = require_col(part_mp, "p_container", PT_BYTE_ARRAY);
        const int p_sz_c   = require_int_col(part_mp, "p_size");
        const int l_pk_c   = require_col(li_mp, "l_partkey", PT_INT64);
        const int l_qt_c   = require_decimal_i64(li_mp, "l_quantity", 2);
        const int l_prc_c  = require_decimal_i64(li_mp, "l_extendedprice", 2);
        const int l_disc_c = require_decimal_i64(li_mp, "l_discount", 2);
        const int l_sm_c   = require_col(li_mp, "l_shipmode", PT_BYTE_ARRAY);
        const int l_si_c   = require_col(li_mp, "l_shipinstruct", PT_BYTE_ARRAY);

        int64_t p_min = 0, p_max = 0;
        if (!read_minmax_i64(part_mp, p_pk_c, p_min, p_max) || p_min <= 0 || p_max > (32ll << 20))
            throw Error(MA_ENOTSUP, "q19 partkey domain outside dense fast path");

        const uint32_t max_pk = static_cast<uint32_t>(p_max);
        auto part_bkt_buf = gpu::scratch(ctx, uint64_t(max_pk) + 1ull, Fill::unfilled);
        auto l_pack_buf   = gpu::scratch(ctx, static_cast<uint64_t>(li_rows) * 2ull, Fill::unfilled);
        auto* part_bkt = mutable_data(part_bkt_buf.get());
        auto* l_pack   = reinterpret_cast<uint16_t*>(mutable_data(l_pack_buf.get()));

        auto overlap_q19 = [&]() -> bool {
            parallel_zero(part_bkt, uint64_t(max_pk) + 1ull);
            const int p_nrg = part_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = p_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rsc, dsc, psc, rsc2, dsc2, psc2, br_v, cn_v, sm_v, si_v;
                std::vector<int64_t> pks, szs;
                std::vector<uint32_t> hit_idx;
                hit_idx.reserve(8192);
                RgIntRandomAccess qt_ra, df_ra;
                for (;;) {
                    const int t = next.fetch_add(1, std::memory_order_relaxed);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < p_nrg) {
                        const int rg = t;
                        const int64_t n = part_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (pks.size() < ns) pks.resize(ns);
                        if (szs.size() < ns) szs.resize(ns);
                        if (br_v.size() < ns) br_v.resize(ns);
                        if (cn_v.size() < ns) cn_v.resize(ns);
                        const bool r1 = read_rg_i64(part_mp, rg, p_pk_c, pks.data(), rsc, dsc, psc);
                        const bool r2 = r1 && read_rg_int(part_mp, rg, p_sz_c, szs.data(), rsc, dsc, psc);
                        const bool r3 = r2 && read_rg_mapped_str(part_mp, rg, p_br_c, br_v.data(), rsc, dsc, psc,
                            [b0_sv, b1_sv, b2_sv](std::string_view sv) -> uint8_t {
                                if (sv == b0_sv) return 1u;
                                if (sv == b1_sv) return 2u;
                                if (sv == b2_sv) return 3u;
                                return 0u;
                            });
                        const bool r4 = r3 && read_rg_mapped_str(part_mp, rg, p_cn_c, cn_v.data(), rsc, dsc, psc,
                            [](std::string_view sv) -> uint8_t {
                                if (sv == "SM CASE" || sv == "SM BOX" || sv == "SM PACK" || sv == "SM PKG") return 1u;
                                if (sv == "MED BAG" || sv == "MED BOX" || sv == "MED PACK" || sv == "MED PKG") return 2u;
                                if (sv == "LG CASE" || sv == "LG BOX" || sv == "LG PACK" || sv == "LG PKG") return 3u;
                                return 0u;
                            });
                        if (!r4) { ok = false; break; }
                        for (int64_t i = 0; i < n; ++i) {
                            const uint8_t b = br_v[i];
                            if (!b || cn_v[i] != b) continue;
                            const int64_t sz = szs[i];
                            if (sz < 1 || sz > int64_t(b) * 5ll) continue;
                            const int64_t pk = pks[i];
                            if (pk <= 0 || pk > p_max) { ok = false; break; }
                            part_bkt[pk] = b;
                        }
                    } else {
                        const int rg = t - p_nrg;
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (sm_v.size() < ns) sm_v.resize(ns);
                        if (si_v.size() < ns) si_v.resize(ns);
                        const bool r1 = read_rg_mapped_str(li_mp, rg, l_sm_c, sm_v.data(), rsc, dsc, psc,
                            [](std::string_view sv) -> uint8_t { return (sv == "AIR" || sv == "AIR REG") ? 1u : 0u; });
                        const bool r2 = r1 && read_rg_mapped_str(li_mp, rg, l_si_c, si_v.data(), rsc, dsc, psc,
                            [](std::string_view sv) -> uint8_t { return sv == "DELIVER IN PERSON" ? 1u : 0u; });
                        if (!r2) { ok = false; break; }
                        uint16_t* dst = l_pack + li_mp.rg_offset(rg);
                        std::memset(dst, 0, ns * 2);
                        hit_idx.clear();
                        for (int64_t i = 0; i < n; ++i) {
                            if (sm_v[i] & si_v[i]) hit_idx.push_back(static_cast<uint32_t>(i));
                        }
                        if (hit_idx.empty()) continue;
                        if (!qt_ra.open(li_mp, rg, l_qt_c, rsc, dsc, psc) ||
                            !df_ra.open(li_mp, rg, l_disc_c, rsc2, dsc2, psc2)) {
                            ok = false; break;
                        }
                        for (uint32_t idx : hit_idx) {
                            int64_t qv = 0, dv = 0;
                            if (!qt_ra.get(idx, qv) || !df_ra.get(idx, dv) ||
                                qv < 0 || (qv % 100) != 0 || (qv / 100) > 255 ||
                                dv < 0 || dv >= 100) {
                                ok = false; break;
                            }
                            dst[idx] = static_cast<uint16_t>((uint16_t(qv / 100) << 8) | static_cast<uint16_t>(100 - dv));
                        }
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_cols_het(ctx, li_mp, {{l_pk_c, 8, true}, {l_prc_c, 8, true}}, bufs,
                           /*gpu_pct=*/84, overlap_q19, /*wide_mode=*/false))
            throw Error(MA_ENOTSUP, "q19 fast scan unsupported");

        const uint64_t groups = gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * MA_TPCH_ROUNDS);
        const uint64_t n_simd = groups * MA_GPU_SIMD_GROUPS;
        auto psum_buf = gpu::scratch(ctx, n_simd * sizeof(uint64_t), Fill::unfilled);
        auto pcnt_buf = gpu::scratch(ctx, n_simd * sizeof(uint32_t), Fill::unfilled);
        auto err_buf  = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        const MAQ19Params params{
            static_cast<uint32_t>(li_rows), max_pk,
            static_cast<uint32_t>(qty_bounds6[0]), static_cast<uint32_t>(qty_bounds6[1]),
            static_cast<uint32_t>(qty_bounds6[2]), static_cast<uint32_t>(qty_bounds6[3]),
            static_cast<uint32_t>(qty_bounds6[4]), static_cast<uint32_t>(qty_bounds6[5])};
        {
            gpu::Batch batch(ctx);
            batch.dispatch("ma_q19_join_agg", params,
                           {gpu::bind_new(bufs[0], ctx), gpu::bind_new(bufs[1], ctx),
                            gpu::bind_new(l_pack_buf, ctx), gpu::bind_new(part_bkt_buf, ctx),
                            gpu::bind_new(psum_buf, ctx), gpu::bind_new(pcnt_buf, ctx),
                            gpu::bind_new(err_buf, ctx)},
                           groups);
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q19 GPU overflow");
        record_gpu(ctx, 1, 0, 0, 0);

        const auto* psum = reinterpret_cast<const uint64_t*>(read(psum_buf.get(), ctx).data);
        const auto* pcnt = reinterpret_cast<const uint32_t*>(read(pcnt_buf.get(), ctx).data);
        __uint128_t total = 0;
        uint64_t cnt = 0;
        for (uint64_t s = 0; s < n_simd; ++s) { total += psum[s]; cnt += pcnt[s]; }
        if (total > INT64_MAX) throw Error(MA_EOVERFLOW, "q19 revenue exceeds int64");
        *out_rev = static_cast<int64_t>(total);
        *out_cnt = cnt ? 1u : 0u;
    });
}

// ============================================================================
// Q20: Het GPU+CPU (l_partkey + l_suppkey) || CPU (part + supplier + partsupp + l_shipdate/qty)
//      + zero-hash flat 8-slot forest-part bucket GPU sum + late supplier gather!
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q20(ma_context* ctx, const char* root,
                                          const char* name_prefix,
                                          int32_t start_day, int32_t end_day,
                                          const char* nation_name,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (!name_prefix || !nation_name) throw Error(MA_EINVAL, "null q20 args");
        const std::string_view pfx_sv(name_prefix), nat_sv(nation_name);
        const int64_t target_nk = find_nationkey_by_name(root, nat_sv);

        MappedParquet part_mp, supp_mp, ps_mp, li_mp;
        parallel::run_lanes(4, [&](unsigned lane) {
            if (lane == 0) part_mp = open_table(root, "part");
            else if (lane == 1) supp_mp = open_table(root, "supplier");
            else if (lane == 2) ps_mp = open_table(root, "partsupp");
            else li_mp = open_table(root, "lineitem");
        });
        const int64_t li_rows = li_mp.num_rows();
        if (target_nk < 0 || !li_rows || !part_mp.num_rows() || !supp_mp.num_rows() || !ps_mp.num_rows()) {
            export_batch(
                {arrow::field("s_name", arrow::utf8()), arrow::field("s_address", arrow::utf8())},
                {make_str_array({}), make_str_array({})}, 0, out_schema, out_array);
            return;
        }
        gpu::require_gpu(ctx, static_cast<uint64_t>(li_rows));

        const int p_pk_c   = require_col(part_mp, "p_partkey", PT_INT64);
        const int p_nm_c   = require_col(part_mp, "p_name", PT_BYTE_ARRAY);
        const int s_sk_c   = require_col(supp_mp, "s_suppkey", PT_INT64);
        const int s_nk_c   = require_int_col(supp_mp, "s_nationkey");
        const int s_nm_c   = require_col(supp_mp, "s_name", PT_BYTE_ARRAY);
        const int s_addr_c = require_col(supp_mp, "s_address", PT_BYTE_ARRAY);
        const int ps_pk_c  = require_col(ps_mp, "ps_partkey", PT_INT64);
        const int ps_sk_c  = require_col(ps_mp, "ps_suppkey", PT_INT64);
        const int ps_qty_c = require_int_col(ps_mp, "ps_availqty");
        const int l_pk_c   = require_col(li_mp, "l_partkey", PT_INT64);
        const int l_sk_c   = require_col(li_mp, "l_suppkey", PT_INT64);
        const int l_qty_c  = require_decimal_i64(li_mp, "l_quantity", 2);
        const int l_sd_c   = require_date_i32(li_mp, "l_shipdate");

        int64_t p_min = 0, p_max = 0, s_min = 0, s_max = 0;
        if (!read_minmax_i64(part_mp, p_pk_c, p_min, p_max) || p_min <= 0 || p_max > (32ll << 20) ||
            !read_minmax_i64(supp_mp, s_sk_c, s_min, s_max) || s_min <= 0 || s_max > (16ll << 20))
            throw Error(MA_ENOTSUP, "q20 key domain outside dense fast path");

        const uint32_t max_pk = static_cast<uint32_t>(p_max);
        const uint32_t max_sk = static_cast<uint32_t>(s_max);
        const uint64_t sbits_bytes = ((uint64_t(max_sk) >> 5) + 1ull) * 4ull;

        auto forest_id_buf = gpu::scratch(ctx, (uint64_t(max_pk) + 1ull) * 4ull, Fill::unfilled);
        auto cand_sb_buf   = gpu::scratch(ctx, sbits_bytes, Fill::unfilled);
        auto l_qty8_buf    = gpu::scratch(ctx, static_cast<uint64_t>(li_rows), Fill::unfilled);
        auto* forest_id = reinterpret_cast<uint32_t*>(mutable_data(forest_id_buf.get()));
        auto* cand_sb   = reinterpret_cast<uint32_t*>(mutable_data(cand_sb_buf.get()));
        auto* l_qty8    = mutable_data(l_qty8_buf.get());
        std::atomic<uint32_t> next_fid{0};
        // Also record supplier row_id for each Canadian suppkey so late gather needs zero extra scan!
        std::vector<int64_t> supp_row_map(static_cast<size_t>(max_sk) + 1u, -1);

        struct PsHit { uint32_t fid_idx; uint32_t sk; int64_t availqty; };
        const unsigned max_lanes = parallel::hardware_lanes();
        std::vector<std::vector<PsHit>> lane_ps(max_lanes);

        auto overlap_q20 = [&]() -> bool {
            parallel_zero(forest_id, (uint64_t(max_pk) + 1ull) * 4ull);
            std::memset(cand_sb, 0, sbits_bytes);

            // Stage A: part + supplier (~3.5 ms) -> builds forest_id[] & cand_sb[].
            {
                const int p_nrg = part_mp.num_row_groups();
                const int s_nrg = supp_mp.num_row_groups();
                const int totA = p_nrg + s_nrg;
                std::atomic<int> nextA{0};
                std::atomic<bool> okA{true};
                const unsigned lanesA = std::min<unsigned>(static_cast<unsigned>(totA), max_lanes);
                parallel::run_lanes(lanesA, [&](unsigned) {
                    std::vector<uint8_t> rsc, dsc, psc, match;
                    std::vector<int64_t> ks, nks;
                    for (;;) {
                        const int t = nextA.fetch_add(1, std::memory_order_relaxed);
                        if (t >= totA || !okA.load(std::memory_order_relaxed)) break;
                        if (t < p_nrg) {
                            const int rg = t;
                            const int64_t n = part_mp.row_group(rg).num_rows;
                            if (!n) continue;
                            const size_t ns = static_cast<size_t>(n);
                            if (ks.size() < ns) ks.resize(ns);
                            if (match.size() < ns) match.resize(ns);
                            if (!read_rg_i64(part_mp, rg, p_pk_c, ks.data(), rsc, dsc, psc) ||
                                !read_rg_mapped_str(part_mp, rg, p_nm_c, match.data(), rsc, dsc, psc,
                                    [pfx_sv](std::string_view sv) -> uint8_t {
                                        return sv.starts_with(pfx_sv) ? 1u : 0u;
                                    })) {
                                okA = false; break;
                            }
                            uint32_t loc = 0;
                            for (int64_t i = 0; i < n; ++i) loc += match[i];
                            if (!loc) continue;
                            uint32_t fid = next_fid.fetch_add(loc, std::memory_order_relaxed) + 1u;
                            for (int64_t i = 0; i < n; ++i) {
                                if (!match[i]) continue;
                                const int64_t pk = ks[i];
                                if (pk <= 0 || pk > p_max) { okA = false; break; }
                                forest_id[pk] = fid++;
                            }
                        } else {
                            const int rg = t - p_nrg;
                            const int64_t n = supp_mp.row_group(rg).num_rows;
                            if (!n) continue;
                            const size_t ns = static_cast<size_t>(n);
                            if (ks.size() < ns) ks.resize(ns);
                            if (nks.size() < ns) nks.resize(ns);
                            if (!read_rg_i64(supp_mp, rg, s_sk_c, ks.data(), rsc, dsc, psc) ||
                                !read_rg_int(supp_mp, rg, s_nk_c, nks.data(), rsc, dsc, psc)) {
                                okA = false; break;
                            }
                            const int64_t base = supp_mp.rg_offset(rg);
                            for (int64_t i = 0; i < n; ++i) {
                                const int64_t sk = ks[i];
                                if (sk <= 0 || sk > s_max) { okA = false; break; }
                                if (nks[i] == target_nk) {
                                    const uint32_t u = static_cast<uint32_t>(sk);
                                    std::atomic_ref<uint32_t>(cand_sb[u >> 5]).fetch_or(
                                        1u << (u & 31u), std::memory_order_relaxed);
                                    supp_row_map[u] = base + i;
                                }
                            }
                        }
                    }
                });
                if (!okA.load()) return false;
            }

            // Stage B: flat queue over partsupp (zero-copy + 14-bit RA ps_availqty!) + lineitem (l_shipdate + l_quantity)!
            const int ps_nrg = ps_mp.num_row_groups();
            const int l_nrg  = li_mp.num_row_groups();
            const int totB = ps_nrg + l_nrg;
            std::atomic<int> nextB{0};
            std::atomic<bool> okB{true};
            const unsigned lanesB = std::min<unsigned>(static_cast<unsigned>(totB), max_lanes);
            parallel::run_lanes(lanesB, [&](unsigned lane) {
                std::vector<uint8_t> rsc, dsc, psc, rsc2, dsc2, psc2, rsc3, dsc3, psc3;
                std::vector<uint8_t> in_dt, qty_v;
                std::vector<int64_t> pk_fb, sk_fb;
                std::vector<uint32_t> loc_idx;
                loc_idx.reserve(128);
                RgIntRandomAccess qty_ra;
                auto& ps_out = lane_ps[lane];
                for (;;) {
                    const int t = nextB.fetch_add(1, std::memory_order_relaxed);
                    if (t >= totB || !okB.load(std::memory_order_relaxed)) break;
                    if (t < ps_nrg) {
                        const int rg = t;
                        const int64_t n = ps_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const int64_t* pks = nullptr;
                        if (!open_rg_i64_view(ps_mp, rg, ps_pk_c, pks, pk_fb, rsc, dsc, psc)) { okB = false; break; }
                        loc_idx.clear();
                        for (int64_t i = 0; i < n; ++i) {
                            const int64_t pk = pks[i];
                            if (pk > 0 && pk <= p_max && forest_id[pk]) loc_idx.push_back(static_cast<uint32_t>(i));
                        }
                        if (loc_idx.empty()) continue;
                        const int64_t* sks = nullptr;
                        if (!open_rg_i64_view(ps_mp, rg, ps_sk_c, sks, sk_fb, rsc2, dsc2, psc2)) { okB = false; break; }
                        uint32_t m = 0;
                        for (uint32_t idx : loc_idx) {
                            const int64_t sk = sks[idx];
                            if (sk > 0 && sk <= s_max && ((cand_sb[uint32_t(sk) >> 5] >> (uint32_t(sk) & 31u)) & 1u))
                                loc_idx[m++] = idx;
                        }
                        if (!m) continue;
                        if (!qty_ra.open(ps_mp, rg, ps_qty_c, rsc3, dsc3, psc3)) { okB = false; break; }
                        for (uint32_t k = 0; k < m; ++k) {
                            const uint32_t idx = loc_idx[k];
                            int64_t aq = 0;
                            if (!qty_ra.get(idx, aq)) { okB = false; break; }
                            ps_out.push_back({forest_id[pks[idx]] - 1u, static_cast<uint32_t>(sks[idx]), aq});
                        }
                    } else {
                        const int rg = t - ps_nrg;
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (in_dt.size() < ns) in_dt.resize(ns);
                        if (qty_v.size() < ns) qty_v.resize(ns);
                        if (!read_rg_mapped_i32(li_mp, rg, l_sd_c, in_dt.data(), rsc, dsc, psc,
                                [start_day, end_day](int32_t d) -> uint8_t {
                                    return (d >= start_day && d < end_day) ? 1u : 0u;
                                })) {
                            okB = false; break;
                        }
                        uint8_t any = 0;
                        for (int64_t i = 0; i < n; ++i) any |= in_dt[i];
                        uint8_t* dst = l_qty8 + li_mp.rg_offset(rg);
                        if (!any) { std::memset(dst, 0, ns); continue; }
                        if (!read_rg_mapped_i64(li_mp, rg, l_qty_c, qty_v.data(), rsc, dsc, psc,
                                [](int64_t v, bool& valid) -> uint8_t {
                                    if (v < 0 || (v % 100) != 0 || (v / 100) > 255) { valid = false; return 0u; }
                                    return static_cast<uint8_t>(v / 100);
                                })) {
                            okB = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) dst[i] = in_dt[i] ? qty_v[i] : 0u;
                    }
                }
            });
            return okB.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_cols_het(ctx, li_mp, {{l_pk_c, 8, true}, {l_sk_c, 8, true}}, bufs,
                           /*gpu_pct=*/86, overlap_q20, /*wide_mode=*/true))
            throw Error(MA_ENOTSUP, "q20 fast scan unsupported");

        const uint32_t num_forest = next_fid.load(std::memory_order_relaxed);
        size_t total_ps_hits = 0;
        for (const auto& v : lane_ps) total_ps_hits += v.size();
        if (!num_forest || !total_ps_hits) {
            export_batch(
                {arrow::field("s_name", arrow::utf8()), arrow::field("s_address", arrow::utf8())},
                {make_str_array({}), make_str_array({})}, 0, out_schema, out_array);
            return;
        }

        // Pack the ~3,500 (forest_id, sk, availqty) pairs into flat 8-slot buckets (< 1 MB -> L1/L2 hot!).
        auto ps_cnt_buf = gpu::scratch(ctx, uint64_t(num_forest) * 4ull, Fill::unfilled);
        auto ps_sk_buf  = gpu::scratch(ctx, uint64_t(num_forest) * MA_Q20_MAX_SUPP_PER_PART * 4ull, Fill::unfilled);
        auto li_sum_buf = gpu::scratch(ctx, uint64_t(num_forest) * MA_Q20_MAX_SUPP_PER_PART * 4ull, Fill::zero);
        auto* ps_cnt = reinterpret_cast<uint32_t*>(mutable_data(ps_cnt_buf.get()));
        auto* ps_sk  = reinterpret_cast<uint32_t*>(mutable_data(ps_sk_buf.get()));
        std::memset(ps_cnt, 0, uint64_t(num_forest) * 4ull);
        std::vector<int64_t> ps_aq(uint64_t(num_forest) * MA_Q20_MAX_SUPP_PER_PART, 0);
        std::vector<uint32_t> active_fids;
        active_fids.reserve(total_ps_hits);
        for (const auto& v : lane_ps) {
            for (const auto& h : v) {
                const uint32_t slot = ps_cnt[h.fid_idx];
                if (slot >= MA_Q20_MAX_SUPP_PER_PART) throw Error(MA_ENOTSUP, "q20 >8 Canadian suppliers/part");
                if (slot == 0) active_fids.push_back(h.fid_idx);
                ps_cnt[h.fid_idx] = slot + 1u;
                const uint32_t idx = h.fid_idx * MA_Q20_MAX_SUPP_PER_PART + slot;
                ps_sk[idx] = h.sk;
                ps_aq[idx] = h.availqty;
            }
        }

        const MAQ20Params params{static_cast<uint32_t>(li_rows), max_pk, max_sk, 0u};
        {
            gpu::Batch batch(ctx);
            batch.dispatch("ma_q20_agg_li", params,
                           {gpu::bind_new(bufs[0], ctx), gpu::bind_new(bufs[1], ctx),
                            gpu::bind_new(l_qty8_buf, ctx), gpu::bind_new(forest_id_buf, ctx),
                            gpu::bind_new(cand_sb_buf, ctx), gpu::bind_new(ps_cnt_buf, ctx),
                            gpu::bind_new(ps_sk_buf, ctx), gpu::bind_new(li_sum_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * MA_TPCH_ROUNDS));
            batch.commit_and_wait();
        }
        record_gpu(ctx, 1, 0, 0, 0);

        const auto* li_sum = reinterpret_cast<const uint32_t*>(read(li_sum_buf.get(), ctx).data);
        std::vector<uint8_t> win_mark(static_cast<size_t>(max_sk) + 1u, 0u);
        std::vector<int64_t> win_rows;
        for (uint32_t fid_idx : active_fids) {
            const uint32_t cnt = ps_cnt[fid_idx];
            const uint32_t base = fid_idx * MA_Q20_MAX_SUPP_PER_PART;
            for (uint32_t k = 0; k < cnt; ++k) {
                const uint32_t qsum = li_sum[base + k];
                if (qsum > 0u && 2ll * ps_aq[base + k] > static_cast<int64_t>(qsum)) {
                    const uint32_t sk = ps_sk[base + k];
                    if (!win_mark[sk]) {
                        win_mark[sk] = 1u;
                        if (supp_row_map[sk] < 0) throw Error(MA_ENOTSUP, "q20 missing supplier row");
                        win_rows.push_back(supp_row_map[sk]);
                    }
                }
            }
        }
        if (win_rows.empty()) {
            export_batch(
                {arrow::field("s_name", arrow::utf8()), arrow::field("s_address", arrow::utf8())},
                {make_str_array({}), make_str_array({})}, 0, out_schema, out_array);
            return;
        }

        std::vector<std::string> nm_raw, addr_raw;
        if (!gather_multi_strings({
                {&supp_mp, s_nm_c,   &win_rows, &nm_raw},
                {&supp_mp, s_addr_c, &win_rows, &addr_raw},
            }))
            throw Error(MA_ENOTSUP, "q20 supplier string gather failed");

        std::vector<size_t> perm(win_rows.size());
        for (size_t i = 0; i < perm.size(); ++i) perm[i] = i;
        std::sort(perm.begin(), perm.end(), [&](size_t a, size_t b) { return nm_raw[a] < nm_raw[b]; });
        std::vector<std::string> out_nm(perm.size()), out_addr(perm.size());
        for (size_t i = 0; i < perm.size(); ++i) {
            out_nm[i]   = std::move(nm_raw[perm[i]]);
            out_addr[i] = std::move(addr_raw[perm[i]]);
        }
        export_batch(
            {arrow::field("s_name", arrow::utf8()), arrow::field("s_address", arrow::utf8())},
            {make_str_array(out_nm), make_str_array(out_addr)},
            static_cast<int64_t>(out_nm.size()), out_schema, out_array);
    });
}

// ============================================================================
// Q21: Unified GPU wide Zstd (l_suppkey + l_orderkey RLE-8!) ||
//      CPU (supplier saudi_bits + orders order_f_bits + lineitem late_bits)
//      + single-pass sorted-run GPU ma_q21_wait_counts + late s_name Top-100!
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q21(ma_context* ctx, const char* root,
                                          const char* nation_name,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (!nation_name) throw Error(MA_EINVAL, "null q21 nation");
        const int64_t target_nk = find_nationkey_by_name(root, std::string_view(nation_name));

        MappedParquet supp_mp, ord_mp, li_mp;
        parallel::run_lanes(3, [&](unsigned lane) {
            if (lane == 0) supp_mp = open_table(root, "supplier");
            else if (lane == 1) ord_mp = open_table(root, "orders");
            else li_mp = open_table(root, "lineitem");
        });
        const int64_t li_rows = li_mp.num_rows();
        const int64_t o_rows  = ord_mp.num_rows();
        if (target_nk < 0 || !li_rows || !o_rows || !supp_mp.num_rows()) {
            export_batch(
                {arrow::field("s_name", arrow::utf8()), arrow::field("numwait", arrow::int64())},
                {make_str_array({}), make_i64_array({})}, 0, out_schema, out_array);
            return;
        }
        gpu::require_gpu(ctx, static_cast<uint64_t>(li_rows));

        const int s_sk_c = require_col(supp_mp, "s_suppkey", PT_INT64);
        const int s_nk_c = require_int_col(supp_mp, "s_nationkey");
        const int s_nm_c = require_col(supp_mp, "s_name", PT_BYTE_ARRAY);
        const int o_ok_c = require_col(ord_mp, "o_orderkey", PT_INT64);
        const int o_st_c = require_col(ord_mp, "o_orderstatus", PT_BYTE_ARRAY);
        const int l_ok_c = require_col(li_mp, "l_orderkey", PT_INT64);
        const int l_sk_c = require_col(li_mp, "l_suppkey", PT_INT64);
        const int l_cd_c = require_date_i32(li_mp, "l_commitdate");
        const int l_rd_c = require_date_i32(li_mp, "l_receiptdate");

        int64_t s_min = 0, s_max = 0, o_min = 0, o_max = 0;
        if (!read_minmax_i64(supp_mp, s_sk_c, s_min, s_max) || s_min <= 0 || s_max > (16ll << 20) ||
            !read_minmax_i64(ord_mp, o_ok_c, o_min, o_max)  || o_min <= 0 || o_max > (128ll << 20))
            throw Error(MA_ENOTSUP, "q21 key domain outside dense bitset");

        const uint32_t max_sk = static_cast<uint32_t>(s_max);
        const uint32_t max_ok = static_cast<uint32_t>(o_max);
        const uint64_t sbits_bytes = ((uint64_t(max_sk) >> 5) + 1ull) * 4ull;
        const uint64_t obits_bytes = ((uint64_t(max_ok) >> 5) + 1ull) * 4ull;
        const uint64_t lbits_bytes = ((static_cast<uint64_t>(li_rows) + 31ull) >> 5) * 4ull;

        auto saudi_buf   = gpu::scratch(ctx, sbits_bytes, Fill::unfilled);
        auto order_f_buf = gpu::scratch(ctx, obits_bytes, Fill::unfilled);
        auto late_buf    = gpu::scratch(ctx, lbits_bytes, Fill::unfilled);
        auto* saudi_bits   = reinterpret_cast<uint32_t*>(mutable_data(saudi_buf.get()));
        auto* order_f_bits = reinterpret_cast<uint32_t*>(mutable_data(order_f_buf.get()));
        auto* late_bits    = reinterpret_cast<uint32_t*>(mutable_data(late_buf.get()));
        std::vector<int64_t> supp_row_map(static_cast<size_t>(max_sk) + 1u, -1);

        auto overlap_q21 = [&]() -> bool {
            std::memset(saudi_bits, 0, sbits_bytes);
            parallel_zero(order_f_bits, obits_bytes);
            parallel_zero(late_bits, lbits_bytes);
            const int s_nrg = supp_mp.num_row_groups();
            const int o_nrg = ord_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = s_nrg + o_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rsc, dsc, psc, rsc_ok, dsc_ok, psc_ok, is_f;
                std::vector<int64_t> ks, nks, oks_fb;
                std::vector<int32_t> cd_v, rd_v;
                for (;;) {
                    const int t = next.fetch_add(1, std::memory_order_relaxed);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < s_nrg) {
                        const int rg = t;
                        const int64_t n = supp_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (ks.size() < ns) ks.resize(ns);
                        if (nks.size() < ns) nks.resize(ns);
                        if (!read_rg_i64(supp_mp, rg, s_sk_c, ks.data(), rsc, dsc, psc) ||
                            !read_rg_int(supp_mp, rg, s_nk_c, nks.data(), rsc, dsc, psc)) {
                            ok = false; break;
                        }
                        const int64_t base = supp_mp.rg_offset(rg);
                        for (int64_t i = 0; i < n; ++i) {
                            const int64_t sk = ks[i];
                            if (sk <= 0 || sk > s_max) { ok = false; break; }
                            if (nks[i] == target_nk) {
                                const uint32_t u = static_cast<uint32_t>(sk);
                                std::atomic_ref<uint32_t>(saudi_bits[u >> 5]).fetch_or(
                                    1u << (u & 31u), std::memory_order_relaxed);
                                supp_row_map[u] = base + i;
                            }
                        }
                    } else if (t < s_nrg + o_nrg) {
                        const int rg = t - s_nrg;
                        const int64_t n = ord_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (is_f.size() < ns) is_f.resize(ns);
                        const int64_t* oks = nullptr;
                        const bool r1 = open_rg_i64_view(ord_mp, rg, o_ok_c, oks, oks_fb, rsc_ok, dsc_ok, psc_ok);
                        const bool r2 = r1 && read_rg_mapped_str(ord_mp, rg, o_st_c, is_f.data(), rsc, dsc, psc,
                            [](std::string_view sv) -> uint8_t { return sv == "F" ? 1u : 0u; });
                        if (!r2) { ok = false; break; }
                        uint32_t cur_w = UINT32_MAX, cur_m = 0u;
                        auto flush_w = [&]() {
                            if (cur_w != UINT32_MAX) {
                                std::atomic_ref<uint32_t>(order_f_bits[cur_w]).fetch_or(
                                    cur_m, std::memory_order_relaxed);
                                cur_w = UINT32_MAX;
                            }
                        };
                        for (int64_t i = 0; i < n; ++i) {
                            if (!is_f[i]) continue;
                            const int64_t okey = oks[i];
                            if (okey <= 0 || okey > o_max) { ok = false; break; }
                            const uint32_t u = static_cast<uint32_t>(okey);
                            const uint32_t w = u >> 5, m = 1u << (u & 31u);
                            if (w != cur_w) { flush_w(); cur_w = w; cur_m = m; }
                            else cur_m |= m;
                        }
                        flush_w();
                    } else {
                        const int rg = t - s_nrg - o_nrg;
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (cd_v.size() < ns) cd_v.resize(ns);
                        if (rd_v.size() < ns) rd_v.resize(ns);
                        if (!read_rg_i32(li_mp, rg, l_cd_c, cd_v.data(), rsc, dsc, psc) ||
                            !read_rg_i32(li_mp, rg, l_rd_c, rd_v.data(), rsc, dsc, psc)) {
                            ok = false; break;
                        }
                        const uint64_t base = static_cast<uint64_t>(li_mp.rg_offset(rg));
                        const int32_t* cp = cd_v.data();
                        const int32_t* rp = rd_v.data();
                        if ((base & 31ull) == 0ull) {
                            // Fast aligned 32-row word bitpack (zero atomics!).
                            uint32_t* dst_w = late_bits + (base >> 5);
                            int64_t i = 0;
                            for (; i + 32 <= n; i += 32) {
                                uint32_t w = 0u;
                                for (uint32_t k = 0; k < 32u; ++k)
                                    w |= static_cast<uint32_t>(rp[i + k] > cp[i + k]) << k;
                                dst_w[i >> 5] = w;
                            }
                            if (i < n) {
                                uint32_t w = 0u;
                                for (int64_t k = i; k < n; ++k)
                                    w |= static_cast<uint32_t>(rp[k] > cp[k]) << static_cast<uint32_t>(k - i);
                                std::atomic_ref<uint32_t>(dst_w[i >> 5]).fetch_or(w, std::memory_order_relaxed);
                            }
                        } else {
                            for (int64_t i = 0; i < n; ++i) {
                                if (rp[i] > cp[i]) {
                                    const uint64_t row = base + static_cast<uint64_t>(i);
                                    std::atomic_ref<uint32_t>(late_bits[row >> 5]).fetch_or(
                                        1u << (row & 31u), std::memory_order_relaxed);
                                }
                            }
                        }
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_cols_het(ctx, li_mp, {{l_sk_c, 8, true}, {l_ok_c, 8, true}}, bufs,
                           /*gpu_pct=*/82, overlap_q21, /*wide_mode=*/true))
            throw Error(MA_ENOTSUP, "q21 fast scan unsupported");

        auto supp_wait_buf = gpu::scratch(ctx, (uint64_t(max_sk) + 1ull) * 4ull, Fill::zero);
        auto err_buf       = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        const MAQ21Params params{static_cast<uint32_t>(li_rows), max_ok, max_sk, 0u};
        {
            gpu::Batch batch(ctx);
            batch.dispatch("ma_q21_wait_counts", params,
                           {gpu::bind_new(bufs[1], ctx), gpu::bind_new(bufs[0], ctx),
                            gpu::bind_new(late_buf, ctx), gpu::bind_new(order_f_buf, ctx),
                            gpu::bind_new(saudi_buf, ctx), gpu::bind_new(supp_wait_buf, ctx),
                            gpu::bind_new(err_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * 4u));
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q21 unsorted l_orderkey or huge order");
        record_gpu(ctx, 1, 0, 0, 0);

        const auto* waits = reinterpret_cast<const uint32_t*>(read(supp_wait_buf.get(), ctx).data);
        std::vector<std::pair<uint32_t, uint32_t>> cand; // (numwait, sk)
        for (uint32_t sk = 1; sk <= max_sk; ++sk) {
            if (waits[sk]) cand.emplace_back(waits[sk], sk);
        }
        if (cand.empty()) {
            export_batch(
                {arrow::field("s_name", arrow::utf8()), arrow::field("numwait", arrow::int64())},
                {make_str_array({}), make_i64_array({})}, 0, out_schema, out_array);
            return;
        }
        // Keep ALL candidates with numwait >= 100th numwait so tie-breaking on s_name ASC is exact!
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        if (cand.size() > 100) {
            const uint32_t cutoff = cand[99].first;
            size_t keep = 100;
            while (keep < cand.size() && cand[keep].first == cutoff) ++keep;
            cand.resize(keep);
        }

        std::vector<int64_t> row_ids(cand.size());
        for (size_t i = 0; i < cand.size(); ++i) {
            const int64_t rid = supp_row_map[cand[i].second];
            if (rid < 0) throw Error(MA_ENOTSUP, "q21 missing supplier row");
            row_ids[i] = rid;
        }
        std::vector<std::string> names_raw;
        if (!gather_multi_strings({{&supp_mp, s_nm_c, &row_ids, &names_raw}}))
            throw Error(MA_ENOTSUP, "q21 s_name gather failed");

        std::vector<size_t> perm(cand.size());
        for (size_t i = 0; i < perm.size(); ++i) perm[i] = i;
        std::sort(perm.begin(), perm.end(), [&](size_t a, size_t b) {
            if (cand[a].first != cand[b].first) return cand[a].first > cand[b].first;
            return names_raw[a] < names_raw[b];
        });
        if (perm.size() > 100) perm.resize(100);

        std::vector<std::string> out_nm(perm.size());
        std::vector<int64_t> out_w(perm.size());
        for (size_t i = 0; i < perm.size(); ++i) {
            out_nm[i] = std::move(names_raw[perm[i]]);
            out_w[i]  = static_cast<int64_t>(cand[perm[i]].first);
        }
        export_batch(
            {arrow::field("s_name", arrow::utf8()), arrow::field("numwait", arrow::int64())},
            {make_str_array(out_nm), make_i64_array(out_w)},
            static_cast<int64_t>(out_nm.size()), out_schema, out_array);
    });
}

// ============================================================================
// Q22: Mark customers with orders and aggregate the remaining customers by country.
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q22(ma_context* ctx, const char* root,
                                          const char* const* codes7,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (!codes7) throw Error(MA_EINVAL, "null q22 codes");
        std::array<std::string, 7> sorted_codes;
        for (int i = 0; i < 7; ++i) {
            if (!codes7[i] || std::strlen(codes7[i]) != 2) throw Error(MA_EINVAL, "q22 code must be 2 chars");
            sorted_codes[i] = codes7[i];
        }
        std::sort(sorted_codes.begin(), sorted_codes.end());
        std::array<int8_t, 65536> pfx_lut;
        pfx_lut.fill(-1);
        for (int i = 0; i < 7; ++i) {
            const uint16_t key = static_cast<uint16_t>(uint8_t(sorted_codes[i][0]) |
                                                       (uint16_t(uint8_t(sorted_codes[i][1])) << 8));
            pfx_lut[key] = static_cast<int8_t>(i);
        }

        MappedParquet cust_mp, ord_mp;
        parallel::run_lanes(2, [&](unsigned lane) {
            if (lane == 0) cust_mp = open_table(root, "customer");
            else ord_mp = open_table(root, "orders");
        });
        const int64_t c_rows = cust_mp.num_rows();
        const int64_t o_rows = ord_mp.num_rows();
        if (!c_rows) {
            export_batch(
                {arrow::field("cntrycode", arrow::utf8()), arrow::field("numcust", arrow::int64()),
                 arrow::field("totacctbal", arrow::int64())},
                {make_str_array({}), make_i64_array({}), make_i64_array({})}, 0, out_schema, out_array);
            return;
        }
        gpu::require_gpu(ctx, static_cast<uint64_t>(std::max(c_rows, o_rows)));

        const int c_ck_c  = require_col(cust_mp, "c_custkey", PT_INT64);
        const int c_ph_c  = require_col(cust_mp, "c_phone", PT_BYTE_ARRAY);
        const int c_bal_c = require_decimal_i64(cust_mp, "c_acctbal", 2);
        const int o_ck_c  = require_col(ord_mp, "o_custkey", PT_INT64);

        int64_t c_min = 0, c_max = 0;
        if (!read_minmax_i64(cust_mp, c_ck_c, c_min, c_max) || c_min <= 0 || c_max > (16ll << 20))
            throw Error(MA_ENOTSUP, "q22 custkey domain outside dense fast path");
        const uint32_t max_ck = static_cast<uint32_t>(c_max);

        // Multiple orders can mark the same customer. CPU workers first OR
        // their bits into the bitmap, then Metal marks the remaining groups.
        const uint64_t has_ord_bytes = ((uint64_t(max_ck) >> 5) + 1ull) * sizeof(uint32_t);
        auto has_ord_buf = gpu::scratch(ctx, has_ord_bytes, Fill::unfilled);
        auto* has_ord_ptr = reinterpret_cast<uint32_t*>(mutable_data(has_ord_buf.get()));

        auto c_ck_buf   = gpu::scratch(ctx, static_cast<uint64_t>(c_rows) * 4ull, Fill::unfilled);
        auto c_bal_buf  = gpu::scratch(ctx, static_cast<uint64_t>(c_rows) * 8ull, Fill::unfilled);
        auto c_code_buf = gpu::scratch(ctx, static_cast<uint64_t>(c_rows), Fill::unfilled);
        auto* c_ck_p   = reinterpret_cast<uint32_t*>(mutable_data(c_ck_buf.get()));
        auto* c_bal_p  = reinterpret_cast<int64_t*>(mutable_data(c_bal_buf.get()));
        auto* c_code_p = mutable_data(c_code_buf.get());

        const int o_nrg = ord_mp.num_row_groups();
        const bool metal_ok = ctx && detail::storage_kind(ctx) == MA_BUFFER_METAL;
        const int n_gpu_rg = (metal_ok && o_nrg >= 60) ? ((o_nrg * 80) / 100) : 0;

        struct OckSlot { int rg = -1; int64_t rows = 0; uint64_t dst_off = 0; het::ZstdFrameJob job{}; };
        std::vector<OckSlot> gpu_ock_slots;
        std::vector<uint8_t> rg_is_gpu(static_cast<size_t>(o_nrg), 0);
        BufferPtr o_ck_gpu_buf;
        std::vector<het::ZstdFrameJob> gpu_jobs;
        std::vector<MTL::Buffer*> dst_resources;
        uint64_t gpu_o_rows = 0;

        if (n_gpu_rg > 0) {
            std::vector<OckSlot> probes(static_cast<size_t>(n_gpu_rg));
            std::vector<uint8_t> pok(static_cast<size_t>(n_gpu_rg), 0);
            std::atomic<int> next{0};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(n_gpu_rg), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                uint8_t hdr_buf[128];
                for (;;) {
                    const int rg = next.fetch_add(1, std::memory_order_relaxed);
                    if (rg >= n_gpu_rg) break;
                    const int64_t n = ord_mp.row_group(rg).num_rows;
                    const auto& cm = ord_mp.row_group(rg).columns[o_ck_c];
                    const auto& col_meta = ord_mp.column(o_ck_c);
                    if (!n || cm.has_dict_offset || cm.codec != CODEC_ZSTD || cm.total_compressed_size <= 0) continue;
                    const size_t off = static_cast<size_t>(cm.data_page_offset);
                    const size_t probe = std::min<size_t>(sizeof(hdr_buf), static_cast<size_t>(cm.total_compressed_size));
                    if (!ord_mp.pread_exact(off, hdr_buf, probe)) continue;
                    PageHeader ph{};
                    if (!parse_page_header(hdr_buf, probe, ph) ||
                        ph.type != PAGE_DATA_V1 || ph.num_values != n || ph.encoding != ENC_PLAIN ||
                        ph.hdr_len + static_cast<size_t>(ph.compressed_size) != static_cast<size_t>(cm.total_compressed_size))
                        continue;
                    const size_t payload_bytes = static_cast<size_t>(n) * 8u;
                    const size_t extra = static_cast<size_t>(ph.uncompressed_size) - payload_bytes;
                    const bool req_ok = (col_meta.repetition_type == 0 && extra == 0);
                    const bool opt_ok = (col_meta.repetition_type == 1 && ph.def_level_encoding == ENC_RLE && extra == 8);
                    if (!req_ok && !opt_ok) continue;
                    het::ZstdFrameJob j{};
                    j.pq_override = &ord_mp;
                    j.src_off = static_cast<uint64_t>(off + ph.hdr_len);
                    j.src_len = static_cast<uint32_t>(ph.compressed_size);
                    j.uncomp_len = static_cast<uint32_t>(ph.uncompressed_size);
                    j.rows = n;
                    j.divisor = 1;
                    j.strip_bytes = req_ok ? 0u : 8u;
                    j.allow_gpu = true;
                    probes[rg] = {rg, n, 0ull, j};
                    pok[rg] = 1;
                }
            });
            for (int rg = 0; rg < n_gpu_rg; ++rg) {
                if (!pok[rg]) continue;
                probes[rg].dst_off = gpu_o_rows * 8ull;
                gpu_o_rows += static_cast<uint64_t>(probes[rg].rows);
                gpu_ock_slots.push_back(probes[rg]);
                rg_is_gpu[rg] = 1;
            }
            if (gpu_ock_slots.size() >= 32) {
                o_ck_gpu_buf = gpu::scratch(ctx, gpu_o_rows * 8ull + 16ull, Fill::unfilled);
                uint8_t* dst_h = mutable_data(o_ck_gpu_buf.get());
                const uint64_t dst_g = gpu::address(o_ck_gpu_buf.get(), ctx);
                if (dst_g) dst_resources.push_back(gpu::resource(o_ck_gpu_buf.get(), ctx));
                gpu_jobs.reserve(gpu_ock_slots.size());
                for (auto& sl : gpu_ock_slots) {
                    sl.job.dst_host = dst_h + sl.dst_off;
                    sl.job.dst_gpu = dst_g ? (dst_g + sl.dst_off) : 0ull;
                    gpu_jobs.push_back(sl.job);
                }
            } else {
                std::fill(rg_is_gpu.begin(), rg_is_gpu.end(), 0);
                gpu_ock_slots.clear();
                gpu_o_rows = 0;
            }
        }

        std::vector<int> cpu_o_rgs;
        cpu_o_rgs.reserve(static_cast<size_t>(o_nrg));
        for (int rg = 0; rg < o_nrg; ++rg) {
            if (!rg_is_gpu[rg] && ord_mp.row_group(rg).num_rows > 0) cpu_o_rgs.push_back(rg);
        }

        const unsigned max_lanes = parallel::hardware_lanes();
        std::vector<__int128> lane_pos_sum(max_lanes, 0);
        std::vector<int64_t> lane_pos_cnt(max_lanes, 0);
        std::atomic<uint64_t> total_cands{0};

        std::atomic<bool> overlap_ok{true};
        auto overlap_q22 = [&]() {
            parallel_zero(has_ord_ptr, has_ord_bytes);
            const int c_nrg = cust_mp.num_row_groups();
            const int n_co = static_cast<int>(cpu_o_rgs.size());
            const int tot = n_co + c_nrg;
            std::atomic<int> next{0};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(std::max(tot, 1)), max_lanes);
            parallel::run_lanes(lanes, [&](unsigned lane) {
                std::vector<uint8_t> rsc, dsc, psc, rsc2, dsc2, psc2, rsc3, dsc3, psc3;
                std::vector<int8_t> codes;
                std::vector<int64_t> ck_fb, bal_fb;
                std::vector<uint32_t> loc_ck;
                std::vector<int64_t> loc_bal;
                std::vector<uint8_t> loc_cd;
                loc_ck.reserve(24576); loc_bal.reserve(24576); loc_cd.reserve(24576);
                __int128 psum = 0;
                int64_t pcnt = 0;
                for (;;) {
                    const int t = next.fetch_add(1, std::memory_order_relaxed);
                    if (t >= tot || !overlap_ok.load(std::memory_order_relaxed)) break;
                    if (t < n_co) {
                        const int rg = cpu_o_rgs[t];
                        const int64_t n = ord_mp.row_group(rg).num_rows;
                        const int64_t* ocks = nullptr;
                        if (!open_rg_i64_view(ord_mp, rg, o_ck_c, ocks, ck_fb, rsc, dsc, psc)) {
                            overlap_ok = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            const uint64_t ck = static_cast<uint64_t>(ocks[i]);
                            if (ck > 0ull && ck <= max_ck) {
                                std::atomic_ref<uint32_t>(has_ord_ptr[ck >> 5]).fetch_or(
                                    1u << (ck & 31u), std::memory_order_relaxed);
                            }
                        }
                    } else {
                        const int rg = t - n_co;
                        const int64_t n = cust_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (codes.size() < ns) codes.resize(ns);
                        if (!read_rg_mapped_str(cust_mp, rg, c_ph_c, codes.data(), rsc, dsc, psc,
                                [&pfx_lut](std::string_view sv) -> int8_t {
                                    if (sv.size() < 2) return -1;
                                    const uint16_t key = static_cast<uint16_t>(uint8_t(sv[0]) |
                                                                               (uint16_t(uint8_t(sv[1])) << 8));
                                    return pfx_lut[key];
                                })) {
                            overlap_ok = false; break;
                        }
                        const int64_t* cks = nullptr;
                        const int64_t* bals = nullptr;
                        if (!open_rg_i64_view(cust_mp, rg, c_ck_c, cks, ck_fb, rsc2, dsc2, psc2) ||
                            !open_rg_i64_view(cust_mp, rg, c_bal_c, bals, bal_fb, rsc3, dsc3, psc3)) {
                            overlap_ok = false; break;
                        }
                        loc_ck.clear(); loc_bal.clear(); loc_cd.clear();
                        for (int64_t i = 0; i < n; ++i) {
                            const int8_t c = codes[i];
                            if (c < 0) continue;
                            const int64_t ck = cks[i], bal = bals[i];
                            if (ck <= 0 || ck > c_max) { overlap_ok = false; break; }
                            if (bal > 0) { psum += bal; ++pcnt; }
                            loc_ck.push_back(static_cast<uint32_t>(ck));
                            loc_bal.push_back(bal);
                            loc_cd.push_back(static_cast<uint8_t>(c));
                        }
                        if (!loc_ck.empty()) {
                            const uint64_t pos = total_cands.fetch_add(loc_ck.size(), std::memory_order_relaxed);
                            std::memcpy(c_ck_p + pos, loc_ck.data(), loc_ck.size() * 4u);
                            std::memcpy(c_bal_p + pos, loc_bal.data(), loc_bal.size() * 8u);
                            std::memcpy(c_code_p + pos, loc_cd.data(), loc_cd.size());
                        }
                    }
                }
                lane_pos_sum[lane] = psum;
                lane_pos_cnt[lane] = pcnt;
            });
        };

        if (!gpu_jobs.empty()) {
            if (!het::decompress_heterogeneous(ctx, ord_mp, gpu_jobs, dst_resources,
                                               /*wide_mode=*/false, /*gpu_pct=*/100, overlap_q22,
                                               /*min_gpu_frames=*/32, /*min_gpu_bytes=*/4u << 20) ||
                !overlap_ok.load())
                throw Error(MA_ENOTSUP, "q22 fast scan unsupported");
        } else {
            overlap_q22();
            if (!overlap_ok.load()) throw Error(MA_ENOTSUP, "q22 scan failed");
        }

        __int128 pos_sum = 0;
        int64_t pos_cnt = 0;
        for (unsigned l = 0; l < max_lanes; ++l) {
            pos_sum += lane_pos_sum[l];
            pos_cnt += lane_pos_cnt[l];
        }
        const uint64_t n_cand = total_cands.load(std::memory_order_relaxed);
        if (!n_cand || !pos_cnt) {
            export_batch(
                {arrow::field("cntrycode", arrow::utf8()), arrow::field("numcust", arrow::int64()),
                 arrow::field("totacctbal", arrow::int64())},
                {make_str_array({}), make_i64_array({}), make_i64_array({})}, 0, out_schema, out_array);
            return;
        }
        const int64_t thresh = static_cast<int64_t>(pos_sum / pos_cnt);

        auto out_cnt_buf = gpu::scratch(ctx, 7 * sizeof(uint32_t), Fill::zero);
        auto out_lo_buf  = gpu::scratch(ctx, 7 * sizeof(uint32_t), Fill::zero);
        auto out_hi_buf  = gpu::scratch(ctx, 7 * sizeof(uint32_t), Fill::zero);
        auto err_buf     = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);

        const uint64_t tu = static_cast<uint64_t>(thresh);
        const MAQ22MarkParams mp{static_cast<uint32_t>(gpu_o_rows), max_ck};
        const MAQ22AggParams  ap{static_cast<uint32_t>(n_cand), max_ck,
                                 static_cast<uint32_t>(tu), static_cast<uint32_t>(tu >> 32)};
        {
            gpu::Batch batch(ctx);
            if (gpu_o_rows > 0) {
                batch.dispatch("ma_q22_mark_orders", mp,
                               {gpu::bind_new(o_ck_gpu_buf, ctx), gpu::bind_new(has_ord_buf, ctx)},
                               gpu::groups(gpu_o_rows, MA_GPU_THREADS * 4u));
            }
            batch.dispatch("ma_q22_anti_agg", ap,
                           {gpu::bind_new(c_ck_buf, ctx), gpu::bind_new(c_bal_buf, ctx),
                            gpu::bind_new(c_code_buf, ctx), gpu::bind_new(has_ord_buf, ctx),
                            gpu::bind_new(out_cnt_buf, ctx), gpu::bind_new(out_lo_buf, ctx),
                            gpu::bind_new(out_hi_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           gpu::groups(n_cand, MA_GPU_THREADS));
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q22 GPU overflow");
        record_gpu(ctx, gpu_o_rows > 0 ? 2 : 1, 0, 0, 0);

        const auto* cnts = reinterpret_cast<const uint32_t*>(read(out_cnt_buf.get(), ctx).data);
        const auto* rlo  = reinterpret_cast<const uint32_t*>(read(out_lo_buf.get(), ctx).data);
        const auto* rhi  = reinterpret_cast<const uint32_t*>(read(out_hi_buf.get(), ctx).data);
        std::vector<std::string> out_code;
        std::vector<int64_t> out_nc, out_bal;
        for (int b = 0; b < 7; ++b) {
            if (!cnts[b]) continue;
            const uint64_t s = uint64_t(rlo[b]) | (uint64_t(rhi[b]) << 32);
            if (s > static_cast<uint64_t>(INT64_MAX)) throw Error(MA_EOVERFLOW, "q22 sum overflow");
            out_code.push_back(sorted_codes[b]);
            out_nc.push_back(static_cast<int64_t>(cnts[b]));
            out_bal.push_back(static_cast<int64_t>(s));
        }
        export_batch(
            {arrow::field("cntrycode", arrow::utf8()), arrow::field("numcust", arrow::int64()),
             arrow::field("totacctbal", arrow::int64())},
            {make_str_array(out_code), make_i64_array(out_nc), make_i64_array(out_bal)},
            static_cast<int64_t>(out_code.size()), out_schema, out_array);
    });
}

} // namespace ma::parquet_scan::tpch
