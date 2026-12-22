// Fused Parquet-to-Metal query routes for TPC-H Q07–Q12.
// Every function opens and reads Parquet files fresh on every call, validates
// schema/domain/overflow preconditions, executes on the Metal GPU, and returns
// MA_ENOTSUP when the caller should fall back to the general relational plan.

#include "tpch_common.hpp"
#include "../kernels/tpch_fused.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

namespace ma::parquet_scan::tpch {

namespace {

// Load all nations: returns max_nk, nationkey -> name map (empty string if missing).
struct AllNations {
    int64_t max_nk = 0;
    std::vector<std::string> names; // indexed by nationkey
    std::vector<uint8_t> present;
};

inline AllNations load_all_nations(const char* root) {
    auto n_mp = open_table(root, "nation");
    const int n_key_c = require_int_col(n_mp, "n_nationkey");
    const int n_name_c = require_col(n_mp, "n_name", PT_BYTE_ARRAY);
    const int64_t n_rows = n_mp.num_rows();
    std::vector<int64_t> keys(static_cast<size_t>(n_rows));
    std::vector<std::string> nms;
    if (!read_col_int_parallel(n_mp, n_key_c, keys.data()) ||
        !read_all_strings(n_mp, n_name_c, nms))
        throw Error(MA_ENOTSUP, "failed reading nation");
    int64_t mx = 0;
    for (int64_t k : keys) {
        if (k < 0 || k > 4096) throw Error(MA_ENOTSUP, "non-dense nationkey");
        mx = std::max(mx, k);
    }
    AllNations out;
    out.max_nk = mx;
    out.names.resize(static_cast<size_t>(mx) + 1u);
    out.present.assign(static_cast<size_t>(mx) + 1u, 0u);
    for (int64_t i = 0; i < n_rows; ++i) {
        if (out.present[keys[i]]) throw Error(MA_ENOTSUP, "duplicate nationkey");
        out.present[keys[i]] = 1u;
        out.names[keys[i]] = std::move(nms[i]);
    }
    return out;
}

} // namespace

// ============================================================================
// Q07: Unified wide GPU Zstd (l_suppkey + l_extendedprice + o_custkey) ||
//      CPU (l_orderkey + o_orderkey + cust + supp + l_shipdate/l_discount) + ma_q07_join_agg
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q07(ma_context* ctx, const char* root,
                                          const char* nation1, const char* nation2,
                                          int32_t start_day, int32_t mid_day, int32_t end_day,
                                          int32_t year0, int32_t year1,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (!nation1 || !nation2) throw Error(MA_EINVAL, "null q07 nation");
        const std::string_view n1_sv(nation1), n2_sv(nation2);
        auto nat = load_all_nations(root);
        std::vector<uint8_t> nk_code(static_cast<size_t>(nat.max_nk) + 1u, 0u);
        for (int64_t k = 0; k <= nat.max_nk; ++k) {
            if (!nat.present[k]) continue;
            if (nat.names[k] == n1_sv) nk_code[k] = 1u;
            else if (nat.names[k] == n2_sv) nk_code[k] = 2u;
        }

        MappedParquet cust_mp, supp_mp, ord_mp, li_mp;
        parallel::run_lanes(4, [&](unsigned lane) {
            if (lane == 0) cust_mp = open_table(root, "customer");
            else if (lane == 1) supp_mp = open_table(root, "supplier");
            else if (lane == 2) ord_mp = open_table(root, "orders");
            else li_mp = open_table(root, "lineitem");
        });
        const int64_t li_rows = li_mp.num_rows();
        const int64_t o_rows  = ord_mp.num_rows();
        if (!li_rows || !o_rows || !cust_mp.num_rows() || !supp_mp.num_rows())
            throw Error(MA_ENOTSUP, "empty table in q07");
        gpu::require_gpu(ctx, static_cast<uint64_t>(li_rows));

        const int c_ck_c   = require_col(cust_mp, "c_custkey", PT_INT64);
        const int c_nk_c   = require_int_col(cust_mp, "c_nationkey");
        const int s_sk_c   = require_col(supp_mp, "s_suppkey", PT_INT64);
        const int s_nk_c   = require_int_col(supp_mp, "s_nationkey");
        const int o_ok_c   = require_col(ord_mp, "o_orderkey", PT_INT64);
        const int o_ck_c   = require_col(ord_mp, "o_custkey", PT_INT64);
        const int l_ok_c   = require_col(li_mp, "l_orderkey", PT_INT64);
        const int l_sk_c   = require_col(li_mp, "l_suppkey", PT_INT64);
        const int l_sd_c   = require_date_i32(li_mp, "l_shipdate");
        const int l_prc_c  = require_decimal_i64(li_mp, "l_extendedprice", 2);
        const int l_disc_c = require_decimal_i64(li_mp, "l_discount", 2);

        int64_t c_min = 0, c_max = 0, s_min = 0, s_max = 0, o_min = 0, o_max = 0;
        if (!read_minmax_i64(cust_mp, c_ck_c, c_min, c_max) || c_min <= 0 || c_max > (64ll << 20) ||
            !read_minmax_i64(supp_mp, s_sk_c, s_min, s_max) || s_min <= 0 || s_max > (16ll << 20) ||
            !read_minmax_i64(ord_mp, o_ok_c, o_min, o_max)   || o_min <= 0 || o_max > (128ll << 20))
            throw Error(MA_ENOTSUP, "q07 key domain outside dense fast path");

        const uint32_t max_ok = static_cast<uint32_t>(o_max);
        const uint32_t max_sk = static_cast<uint32_t>(s_max);
        auto order_nat_buf = gpu::scratch(ctx, uint64_t(max_ok) + 1ull, Fill::unfilled);
        auto supp_nat_buf  = gpu::scratch(ctx, uint64_t(max_sk) + 1ull, Fill::unfilled);
        auto l_pack_buf    = gpu::scratch(ctx, static_cast<uint64_t>(li_rows), Fill::unfilled);
        auto* order_nat = mutable_data(order_nat_buf.get());
        auto* supp_nat  = mutable_data(supp_nat_buf.get());
        auto* l_pack    = mutable_data(l_pack_buf.get());
        std::vector<uint8_t> cust_nat(static_cast<size_t>(c_max) + 1u, 0u);

        auto overlap_q07 = [&]() -> bool {
            parallel_zero(order_nat, uint64_t(max_ok) + 1ull);
            std::memset(supp_nat, 0, uint64_t(max_sk) + 1ull);

            const int c_nrg = cust_mp.num_row_groups();
            const int s_nrg = supp_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = c_nrg + s_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rsc, dsc, psc, sd_code, disc_f;
                std::vector<int64_t> ks, nks;
                for (;;) {
                    const int t = next.fetch_add(1, std::memory_order_relaxed);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < c_nrg) {
                        const int rg = t;
                        const int64_t n = cust_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (ks.size() < ns) ks.resize(ns);
                        if (nks.size() < ns) nks.resize(ns);
                        if (!read_rg_i64(cust_mp, rg, c_ck_c, ks.data(), rsc, dsc, psc) ||
                            !read_rg_int(cust_mp, rg, c_nk_c, nks.data(), rsc, dsc, psc)) {
                            ok = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            const int64_t ck = ks[i], nk = nks[i];
                            if (ck <= 0 || ck > c_max) { ok = false; break; }
                            if (nk >= 0 && nk <= nat.max_nk && nk_code[nk]) cust_nat[ck] = nk_code[nk];
                        }
                    } else if (t < c_nrg + s_nrg) {
                        const int rg = t - c_nrg;
                        const int64_t n = supp_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (ks.size() < ns) ks.resize(ns);
                        if (nks.size() < ns) nks.resize(ns);
                        if (!read_rg_i64(supp_mp, rg, s_sk_c, ks.data(), rsc, dsc, psc) ||
                            !read_rg_int(supp_mp, rg, s_nk_c, nks.data(), rsc, dsc, psc)) {
                            ok = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            const int64_t sk = ks[i], nk = nks[i];
                            if (sk <= 0 || sk > s_max) { ok = false; break; }
                            if (nk >= 0 && nk <= nat.max_nk && nk_code[nk]) supp_nat[sk] = nk_code[nk];
                        }
                    } else {
                        const int rg = t - c_nrg - s_nrg;
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (sd_code.size() < ns) sd_code.resize(ns);
                        if (disc_f.size() < ns) disc_f.resize(ns);
                        const bool r1 = read_rg_mapped_i32(li_mp, rg, l_sd_c, sd_code.data(), rsc, dsc, psc,
                            [start_day, mid_day, end_day](int32_t d) -> uint8_t {
                                if (d < start_day || d >= end_day) return 0u;
                                return d < mid_day ? 1u : 2u;
                            });
                        const bool r2 = r1 && read_rg_mapped_i64(li_mp, rg, l_disc_c, disc_f.data(), rsc, dsc, psc,
                            [](int64_t v, bool&) -> uint8_t {
                                return (v >= 0 && v < 100) ? static_cast<uint8_t>(100 - v) : 255u;
                            });
                        if (!r2) { ok = false; break; }
                        uint8_t* dst = l_pack + li_mp.rg_offset(rg);
                        for (int64_t i = 0; i < n; ++i) {
                            const uint8_t sc = sd_code[i];
                            if (!sc) { dst[i] = 0u; continue; }
                            if (disc_f[i] == 255u) { ok = false; break; }
                            dst[i] = static_cast<uint8_t>(((sc - 1u) << 7) | disc_f[i]);
                        }
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_multi_table_het(
                ctx,
                {{&li_mp,  l_sk_c,  8, true},
                 {&li_mp,  l_prc_c, 8, true},
                 {&ord_mp, o_ck_c,  8, true},
                 {&li_mp,  l_ok_c,  8, false},
                 {&ord_mp, o_ok_c,  8, false}},
                bufs, /*gpu_pct=*/88, overlap_q07, /*wide_mode=*/true))
            throw Error(MA_ENOTSUP, "q07 fast scan unsupported");

        const auto* o_ck_all = reinterpret_cast<const int64_t*>(read(bufs[2].get(), ctx).data);
        const auto* o_ok_all = reinterpret_cast<const int64_t*>(read(bufs[4].get(), ctx).data);
        std::atomic<bool> scatter_ok{true};
        parallel::parallel_for(static_cast<uint64_t>(o_rows), 65536, [&](unsigned, uint64_t beg, uint64_t end) {
            for (uint64_t i = beg; i < end; ++i) {
                const int64_t ck = o_ck_all[i];
                if (ck <= 0 || ck > c_max) continue;
                const uint8_t cn = cust_nat[ck];
                if (!cn) continue;
                const int64_t okey = o_ok_all[i];
                if (okey <= 0 || okey > o_max) { scatter_ok = false; break; }
                order_nat[okey] = cn;
            }
        });
        if (!scatter_ok.load()) throw Error(MA_ENOTSUP, "q07 orderkey out of bounds");

        const uint64_t groups = gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * MA_TPCH_ROUNDS);
        const uint64_t total_slots = groups * MA_GPU_SIMD_GROUPS * 4ull;
        auto parts_buf = gpu::scratch(ctx, total_slots * sizeof(uint64_t), Fill::unfilled);
        auto err_buf   = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        const MAQ07Params params{static_cast<uint32_t>(li_rows), max_ok, max_sk, 0u};
        {
            gpu::Batch batch(ctx);
            batch.dispatch("ma_q07_join_agg", params,
                           {gpu::bind_new(bufs[3], ctx), gpu::bind_new(bufs[0], ctx),
                            gpu::bind_new(bufs[1], ctx), gpu::bind_new(l_pack_buf, ctx),
                            gpu::bind_new(order_nat_buf, ctx), gpu::bind_new(supp_nat_buf, ctx),
                            gpu::bind_new(parts_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           groups);
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q07 GPU data outside bounds");
        record_gpu(ctx, 1, 0, 0, 0);

        const auto* parts = reinterpret_cast<const uint64_t*>(read(parts_buf.get(), ctx).data);
        std::array<__uint128_t, 4> sums{};
        const uint64_t n_simd = groups * MA_GPU_SIMD_GROUPS;
        for (uint64_t s = 0; s < n_simd; ++s) {
            for (int b = 0; b < 4; ++b) sums[b] += parts[s * 4 + b];
        }

        struct Row7 { std::string sn; std::string cn; int64_t yr; int64_t rev; };
        std::vector<Row7> rows_out;
        const std::array<std::pair<std::string_view, std::string_view>, 2> pairs = {
            std::make_pair(n1_sv, n2_sv), std::make_pair(n2_sv, n1_sv)
        };
        const std::array<int64_t, 2> yrs = {year0, year1};
        for (int p = 0; p < 2; ++p) {
            for (int y = 0; y < 2; ++y) {
                const auto v = sums[p * 2 + y];
                if (!v) continue;
                if (v > INT64_MAX) throw Error(MA_EOVERFLOW, "q07 revenue exceeds int64");
                rows_out.push_back({std::string(pairs[p].first), std::string(pairs[p].second),
                                    yrs[y], static_cast<int64_t>(v)});
            }
        }
        std::sort(rows_out.begin(), rows_out.end(), [](const Row7& a, const Row7& b) {
            if (a.sn != b.sn) return a.sn < b.sn;
            if (a.cn != b.cn) return a.cn < b.cn;
            return a.yr < b.yr;
        });

        std::vector<std::string> out_sn, out_cn;
        std::vector<int64_t> out_yr, out_rev;
        for (auto& r : rows_out) {
            out_sn.push_back(std::move(r.sn));
            out_cn.push_back(std::move(r.cn));
            out_yr.push_back(r.yr);
            out_rev.push_back(r.rev);
        }
        export_batch(
            {arrow::field("supp_nation", arrow::utf8()), arrow::field("cust_nation", arrow::utf8()),
             arrow::field("l_year", arrow::int64()), arrow::field("revenue", arrow::int64())},
            {make_str_array(out_sn), make_str_array(out_cn), make_i64_array(out_yr), make_i64_array(out_rev)},
            static_cast<int64_t>(out_rev.size()), out_schema, out_array);
    });
}

// ============================================================================
// Q08: Unified wide GPU Zstd (l_partkey + l_suppkey + l_extendedprice + o_custkey) ||
//      CPU (l_orderkey + o_orderkey + part + cust + supp + o_dt + l_disc) + ma_q08_join_agg
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q08(ma_context* ctx, const char* root,
                                          const char* region_name, const char* target_nation,
                                          const char* part_type,
                                          int32_t start_day, int32_t mid_day, int32_t end_day,
                                          int32_t year0, int32_t year1,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (!region_name || !target_nation || !part_type) throw Error(MA_EINVAL, "null q08 args");
        const std::string_view tgt_sv(target_nation), ptype_sv(part_type);
        auto rn = load_region_nations(root, region_name);
        auto all_nat = load_all_nations(root);
        int64_t target_nk = -1;
        for (int64_t k = 0; k <= all_nat.max_nk; ++k) {
            if (all_nat.present[k] && all_nat.names[k] == tgt_sv) { target_nk = k; break; }
        }

        MappedParquet part_mp, cust_mp, supp_mp, ord_mp, li_mp;
        parallel::run_lanes(5, [&](unsigned lane) {
            if (lane == 0) part_mp = open_table(root, "part");
            else if (lane == 1) cust_mp = open_table(root, "customer");
            else if (lane == 2) supp_mp = open_table(root, "supplier");
            else if (lane == 3) ord_mp = open_table(root, "orders");
            else li_mp = open_table(root, "lineitem");
        });
        const int64_t li_rows = li_mp.num_rows();
        const int64_t o_rows  = ord_mp.num_rows();
        if (!li_rows || !o_rows || !part_mp.num_rows() || !cust_mp.num_rows() || !supp_mp.num_rows())
            throw Error(MA_ENOTSUP, "empty table in q08");
        gpu::require_gpu(ctx, static_cast<uint64_t>(li_rows));

        const int p_pk_c   = require_col(part_mp, "p_partkey", PT_INT64);
        const int p_tp_c   = require_col(part_mp, "p_type", PT_BYTE_ARRAY);
        const int c_ck_c   = require_col(cust_mp, "c_custkey", PT_INT64);
        const int c_nk_c   = require_int_col(cust_mp, "c_nationkey");
        const int s_sk_c   = require_col(supp_mp, "s_suppkey", PT_INT64);
        const int s_nk_c   = require_int_col(supp_mp, "s_nationkey");
        const int o_ok_c   = require_col(ord_mp, "o_orderkey", PT_INT64);
        const int o_ck_c   = require_col(ord_mp, "o_custkey", PT_INT64);
        const int o_dt_c   = require_date_i32(ord_mp, "o_orderdate");
        const int l_pk_c   = require_col(li_mp, "l_partkey", PT_INT64);
        const int l_sk_c   = require_col(li_mp, "l_suppkey", PT_INT64);
        const int l_ok_c   = require_col(li_mp, "l_orderkey", PT_INT64);
        const int l_prc_c  = require_decimal_i64(li_mp, "l_extendedprice", 2);
        const int l_disc_c = require_decimal_i64(li_mp, "l_discount", 2);

        int64_t p_min = 0, p_max = 0, c_min = 0, c_max = 0, s_min = 0, s_max = 0, o_min = 0, o_max = 0;
        if (!read_minmax_i64(part_mp, p_pk_c, p_min, p_max) || p_min <= 0 || p_max > (32ll << 20) ||
            !read_minmax_i64(cust_mp, c_ck_c, c_min, c_max) || c_min <= 0 || c_max > (64ll << 20) ||
            !read_minmax_i64(supp_mp, s_sk_c, s_min, s_max) || s_min <= 0 || s_max > (16ll << 20) ||
            !read_minmax_i64(ord_mp, o_ok_c, o_min, o_max)  || o_min <= 0 || o_max > (128ll << 20))
            throw Error(MA_ENOTSUP, "q08 key domain outside dense fast path");

        const uint32_t max_pk = static_cast<uint32_t>(p_max);
        const uint32_t max_sk = static_cast<uint32_t>(s_max);
        const uint32_t max_ok = static_cast<uint32_t>(o_max);
        const uint64_t pbits_bytes = ((uint64_t(max_pk) >> 5) + 1ull) * 4ull;
        const uint64_t scls_bytes  = uint64_t(max_sk) + 1ull;

        auto part_bits_buf = gpu::scratch(ctx, pbits_bytes, Fill::unfilled);
        auto supp_cls_buf  = gpu::scratch(ctx, scls_bytes, Fill::unfilled);
        auto order_yr_buf  = gpu::scratch(ctx, uint64_t(max_ok) + 1ull, Fill::unfilled);
        auto l_factor_buf  = gpu::scratch(ctx, static_cast<uint64_t>(li_rows), Fill::unfilled);
        auto* part_bits = reinterpret_cast<uint32_t*>(mutable_data(part_bits_buf.get()));
        auto* supp_cls  = mutable_data(supp_cls_buf.get());
        auto* order_yr  = mutable_data(order_yr_buf.get());
        auto* l_factor  = mutable_data(l_factor_buf.get());

        std::vector<uint32_t> cust_amer(static_cast<size_t>((c_max >> 5) + 1), 0u);
        std::vector<uint8_t> o_yr_row(static_cast<size_t>(o_rows), 0u);

        auto overlap_q08 = [&]() -> bool {
            std::memset(part_bits, 0, pbits_bytes);
            std::memset(supp_cls, 0, scls_bytes);
            parallel_zero(order_yr, uint64_t(max_ok) + 1ull);

            const int p_nrg = part_mp.num_row_groups();
            const int c_nrg = cust_mp.num_row_groups();
            const int s_nrg = supp_mp.num_row_groups();
            const int o_nrg = ord_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = p_nrg + c_nrg + s_nrg + o_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rsc, dsc, psc, match;
                std::vector<int64_t> ks, nks;
                for (;;) {
                    const int t = next.fetch_add(1, std::memory_order_relaxed);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < p_nrg) {
                        const int rg = t;
                        const int64_t n = part_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (ks.size() < ns) ks.resize(ns);
                        if (match.size() < ns) match.resize(ns);
                        if (!read_rg_i64(part_mp, rg, p_pk_c, ks.data(), rsc, dsc, psc) ||
                            !read_rg_mapped_str(part_mp, rg, p_tp_c, match.data(), rsc, dsc, psc,
                                [ptype_sv](std::string_view sv) -> uint8_t { return sv == ptype_sv ? 1u : 0u; })) {
                            ok = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            if (!match[i]) continue;
                            const int64_t pk = ks[i];
                            if (pk <= 0 || pk > p_max) { ok = false; break; }
                            const uint32_t u = static_cast<uint32_t>(pk);
                            std::atomic_ref<uint32_t>(part_bits[u >> 5]).fetch_or(
                                1u << (u & 31u), std::memory_order_relaxed);
                        }
                    } else if (t < p_nrg + c_nrg) {
                        const int rg = t - p_nrg;
                        const int64_t n = cust_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (ks.size() < ns) ks.resize(ns);
                        if (nks.size() < ns) nks.resize(ns);
                        if (!read_rg_i64(cust_mp, rg, c_ck_c, ks.data(), rsc, dsc, psc) ||
                            !read_rg_int(cust_mp, rg, c_nk_c, nks.data(), rsc, dsc, psc)) {
                            ok = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            const int64_t ck = ks[i], nk = nks[i];
                            if (ck <= 0 || ck > c_max) { ok = false; break; }
                            if (nk >= 0 && nk <= rn.max_nationkey && rn.nation_code[nk]) {
                                const uint32_t u = static_cast<uint32_t>(ck);
                                std::atomic_ref<uint32_t>(cust_amer[u >> 5]).fetch_or(
                                    1u << (u & 31u), std::memory_order_relaxed);
                            }
                        }
                    } else if (t < p_nrg + c_nrg + s_nrg) {
                        const int rg = t - p_nrg - c_nrg;
                        const int64_t n = supp_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (ks.size() < ns) ks.resize(ns);
                        if (nks.size() < ns) nks.resize(ns);
                        if (!read_rg_i64(supp_mp, rg, s_sk_c, ks.data(), rsc, dsc, psc) ||
                            !read_rg_int(supp_mp, rg, s_nk_c, nks.data(), rsc, dsc, psc)) {
                            ok = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            const int64_t sk = ks[i], nk = nks[i];
                            if (sk <= 0 || sk > s_max) { ok = false; break; }
                            if (nk >= 0 && nk <= all_nat.max_nk && all_nat.present[nk]) {
                                supp_cls[sk] = (nk == target_nk) ? 2u : 1u;
                            }
                        }
                    } else if (t < p_nrg + c_nrg + s_nrg + o_nrg) {
                        const int rg = t - p_nrg - c_nrg - s_nrg;
                        const int64_t n = ord_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        if (!read_rg_mapped_i32(ord_mp, rg, o_dt_c, o_yr_row.data() + ord_mp.rg_offset(rg),
                                rsc, dsc, psc, [start_day, mid_day, end_day](int32_t d) -> uint8_t {
                                    if (d < start_day || d >= end_day) return 0u;
                                    return d < mid_day ? 1u : 2u;
                                })) {
                            ok = false; break;
                        }
                    } else {
                        const int rg = t - p_nrg - c_nrg - s_nrg - o_nrg;
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        if (!read_rg_mapped_i64(li_mp, rg, l_disc_c, l_factor + li_mp.rg_offset(rg),
                                rsc, dsc, psc, [](int64_t v, bool& valid) -> uint8_t {
                                    if (v < 0 || v > 100) { valid = false; return 0u; }
                                    return static_cast<uint8_t>(100 - v);
                                })) {
                            ok = false; break;
                        }
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_multi_table_het(
                ctx,
                {{&li_mp,  l_pk_c,  8, true},
                 {&li_mp,  l_sk_c,  8, true},
                 {&li_mp,  l_prc_c, 8, true},
                 {&ord_mp, o_ck_c,  8, true},
                 {&li_mp,  l_ok_c,  8, false},
                 {&ord_mp, o_ok_c,  8, false}},
                bufs, /*gpu_pct=*/78, overlap_q08, /*wide_mode=*/true))
            throw Error(MA_ENOTSUP, "q08 fast scan unsupported");

        const auto* o_ck_all = reinterpret_cast<const int64_t*>(read(bufs[3].get(), ctx).data);
        const auto* o_ok_all = reinterpret_cast<const int64_t*>(read(bufs[5].get(), ctx).data);
        std::atomic<bool> scatter_ok{true};
        parallel::parallel_for(static_cast<uint64_t>(o_rows), 65536, [&](unsigned, uint64_t beg, uint64_t end) {
            for (uint64_t i = beg; i < end; ++i) {
                const uint8_t yr = o_yr_row[i];
                if (!yr) continue;
                const int64_t ck = o_ck_all[i];
                if (ck <= 0 || ck > c_max) continue;
                if (!((cust_amer[uint32_t(ck) >> 5] >> (uint32_t(ck) & 31u)) & 1u)) continue;
                const int64_t okey = o_ok_all[i];
                if (okey <= 0 || okey > o_max) { scatter_ok = false; break; }
                order_yr[okey] = yr;
            }
        });
        if (!scatter_ok.load()) throw Error(MA_ENOTSUP, "q08 orderkey out of bounds");

        const uint64_t groups = gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * MA_TPCH_ROUNDS);
        const uint64_t total_slots = groups * MA_GPU_SIMD_GROUPS * 4ull;
        auto parts_buf = gpu::scratch(ctx, total_slots * sizeof(uint64_t), Fill::unfilled);
        auto err_buf   = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        const MAQ08Params params{static_cast<uint32_t>(li_rows), max_pk, max_sk, max_ok};
        {
            gpu::Batch batch(ctx);
            batch.dispatch("ma_q08_join_agg", params,
                           {gpu::bind_new(bufs[0], ctx), gpu::bind_new(bufs[1], ctx),
                            gpu::bind_new(bufs[4], ctx), gpu::bind_new(bufs[2], ctx),
                            gpu::bind_new(l_factor_buf, ctx), gpu::bind_new(part_bits_buf, ctx),
                            gpu::bind_new(supp_cls_buf, ctx), gpu::bind_new(order_yr_buf, ctx),
                            gpu::bind_new(parts_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           groups);
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q08 GPU data outside bounds");
        record_gpu(ctx, 1, 0, 0, 0);

        const auto* parts = reinterpret_cast<const uint64_t*>(read(parts_buf.get(), ctx).data);
        std::array<__uint128_t, 4> sums{};
        const uint64_t n_simd = groups * MA_GPU_SIMD_GROUPS;
        for (uint64_t s = 0; s < n_simd; ++s) {
            for (int b = 0; b < 4; ++b) sums[b] += parts[s * 4 + b];
        }

        std::vector<int64_t> out_yr;
        std::vector<double> out_share;
        const std::array<int64_t, 2> yrs = {year0, year1};
        for (int y = 0; y < 2; ++y) {
            const auto tot = sums[y * 2];
            const auto tgt = sums[y * 2 + 1];
            if (!tot) continue;
            out_yr.push_back(yrs[y]);
            out_share.push_back(static_cast<double>(tgt) / static_cast<double>(tot));
        }
        export_batch(
            {arrow::field("o_year", arrow::int64()), arrow::field("mkt_share", arrow::float64())},
            {make_i64_array(out_yr), make_f64_array(out_share)},
            static_cast<int64_t>(out_yr.size()), out_schema, out_array);
    });
}

// ============================================================================
// Q09: Unified wide GPU Zstd (l_partkey + l_suppkey + l_extendedprice + ps_supplycost) ||
//      CPU (l_orderkey + o_orderkey + ps_pk/sk + part + supp + o_dt + l_qty/disc)
//      + zero-hash flat green-part bucket build + TG-SRAM (rev, cost) profit agg
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q09(ma_context* ctx, const char* root,
                                          const char* color_substr,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (!color_substr || !color_substr[0]) throw Error(MA_EINVAL, "invalid q09 color");
        const std::string_view color_sv(color_substr);
        auto nat = load_all_nations(root);
        if (nat.max_nk >= static_cast<int64_t>(MA_Q09_MAX_NATIONS))
            throw Error(MA_ENOTSUP, "q09 nation count exceeds 32");
        const uint32_t num_nations = static_cast<uint32_t>(nat.max_nk + 1);
        constexpr int32_t kBaseYear = 1990;
        constexpr uint32_t kNumYears = MA_Q09_MAX_YEARS; // 1990..2005

        MappedParquet part_mp, ps_mp, supp_mp, ord_mp, li_mp;
        parallel::run_lanes(5, [&](unsigned lane) {
            if (lane == 0) part_mp = open_table(root, "part");
            else if (lane == 1) ps_mp = open_table(root, "partsupp");
            else if (lane == 2) supp_mp = open_table(root, "supplier");
            else if (lane == 3) ord_mp = open_table(root, "orders");
            else li_mp = open_table(root, "lineitem");
        });
        const int64_t li_rows = li_mp.num_rows();
        const int64_t ps_rows = ps_mp.num_rows();
        const int64_t o_rows  = ord_mp.num_rows();
        if (!li_rows || !ps_rows || !o_rows || !part_mp.num_rows() || !supp_mp.num_rows())
            throw Error(MA_ENOTSUP, "empty table in q09");
        gpu::require_gpu(ctx, static_cast<uint64_t>(li_rows));

        const int p_pk_c   = require_col(part_mp, "p_partkey", PT_INT64);
        const int p_nm_c   = require_col(part_mp, "p_name", PT_BYTE_ARRAY);
        const int ps_pk_c  = require_col(ps_mp, "ps_partkey", PT_INT64);
        const int ps_sk_c  = require_col(ps_mp, "ps_suppkey", PT_INT64);
        const int ps_cst_c = require_decimal_i64(ps_mp, "ps_supplycost", 2);
        const int s_sk_c   = require_col(supp_mp, "s_suppkey", PT_INT64);
        const int s_nk_c   = require_int_col(supp_mp, "s_nationkey");
        const int o_ok_c   = require_col(ord_mp, "o_orderkey", PT_INT64);
        const int o_dt_c   = require_date_i32(ord_mp, "o_orderdate");
        const int l_pk_c   = require_col(li_mp, "l_partkey", PT_INT64);
        const int l_sk_c   = require_col(li_mp, "l_suppkey", PT_INT64);
        const int l_ok_c   = require_col(li_mp, "l_orderkey", PT_INT64);
        const int l_prc_c  = require_decimal_i64(li_mp, "l_extendedprice", 2);
        const int l_disc_c = require_decimal_i64(li_mp, "l_discount", 2);
        const int l_qty_c  = require_decimal_i64(li_mp, "l_quantity", 2);

        int64_t p_min = 0, p_max = 0, s_min = 0, s_max = 0, o_min = 0, o_max = 0;
        if (!read_minmax_i64(part_mp, p_pk_c, p_min, p_max) || p_min <= 0 || p_max > (32ll << 20) ||
            !read_minmax_i64(supp_mp, s_sk_c, s_min, s_max) || s_min <= 0 || s_max > (16ll << 20) ||
            !read_minmax_i64(ord_mp, o_ok_c, o_min, o_max)  || o_min <= 0 || o_max > (128ll << 20))
            throw Error(MA_ENOTSUP, "q09 key domain outside dense fast path");

        const uint32_t max_pk = static_cast<uint32_t>(p_max);
        const uint32_t max_sk = static_cast<uint32_t>(s_max);
        const uint32_t max_ok = static_cast<uint32_t>(o_max);

        auto green_id_buf = gpu::scratch(ctx, (uint64_t(max_pk) + 1ull) * 4ull, Fill::unfilled);
        auto supp_nat_buf = gpu::scratch(ctx, uint64_t(max_sk) + 1ull, Fill::unfilled);
        auto order_yr_buf = gpu::scratch(ctx, uint64_t(max_ok) + 1ull, Fill::unfilled);
        auto l_pack_buf   = gpu::scratch(ctx, static_cast<uint64_t>(li_rows) * 2ull, Fill::unfilled);
        auto* green_id = reinterpret_cast<uint32_t*>(mutable_data(green_id_buf.get()));
        auto* supp_nat = mutable_data(supp_nat_buf.get());
        auto* order_yr = mutable_data(order_yr_buf.get());
        auto* l_pack   = reinterpret_cast<uint16_t*>(mutable_data(l_pack_buf.get()));
        std::atomic<uint32_t> next_gid{0};
        std::vector<uint8_t> o_yr_row(static_cast<size_t>(o_rows), 0u);

        auto overlap_q09 = [&]() -> bool {
            parallel_zero(green_id, (uint64_t(max_pk) + 1ull) * 4ull);
            std::memset(supp_nat, 0, uint64_t(max_sk) + 1ull);
            parallel_zero(order_yr, uint64_t(max_ok) + 1ull);

            const int p_nrg = part_mp.num_row_groups();
            const int s_nrg = supp_mp.num_row_groups();
            const int o_nrg = ord_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = p_nrg + s_nrg + o_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rsc, dsc, psc, match, disc_f, qty_v;
                std::vector<int64_t> ks, nks;
                for (;;) {
                    const int t = next.fetch_add(1, std::memory_order_relaxed);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < p_nrg) {
                        const int rg = t;
                        const int64_t n = part_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (ks.size() < ns) ks.resize(ns);
                        if (match.size() < ns) match.resize(ns);
                        if (!read_rg_i64(part_mp, rg, p_pk_c, ks.data(), rsc, dsc, psc) ||
                            !read_rg_mapped_str(part_mp, rg, p_nm_c, match.data(), rsc, dsc, psc,
                                [color_sv](std::string_view sv) -> uint8_t {
                                    return sv.find(color_sv) != std::string_view::npos ? 1u : 0u;
                                })) {
                            ok = false; break;
                        }
                        uint32_t local_cnt = 0;
                        for (int64_t i = 0; i < n; ++i) local_cnt += match[i];
                        if (!local_cnt) continue;
                        uint32_t gid = next_gid.fetch_add(local_cnt, std::memory_order_relaxed) + 1u;
                        for (int64_t i = 0; i < n; ++i) {
                            if (!match[i]) continue;
                            const int64_t pk = ks[i];
                            if (pk <= 0 || pk > p_max) { ok = false; break; }
                            green_id[pk] = gid++;
                        }
                    } else if (t < p_nrg + s_nrg) {
                        const int rg = t - p_nrg;
                        const int64_t n = supp_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (ks.size() < ns) ks.resize(ns);
                        if (nks.size() < ns) nks.resize(ns);
                        if (!read_rg_i64(supp_mp, rg, s_sk_c, ks.data(), rsc, dsc, psc) ||
                            !read_rg_int(supp_mp, rg, s_nk_c, nks.data(), rsc, dsc, psc)) {
                            ok = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            const int64_t sk = ks[i], nk = nks[i];
                            if (sk <= 0 || sk > s_max) { ok = false; break; }
                            if (nk >= 0 && nk <= nat.max_nk && nat.present[nk])
                                supp_nat[sk] = static_cast<uint8_t>(nk + 1);
                        }
                    } else if (t < p_nrg + s_nrg + o_nrg) {
                        const int rg = t - p_nrg - s_nrg;
                        const int64_t n = ord_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        bool y_ok = true;
                        if (!read_rg_mapped_i32(ord_mp, rg, o_dt_c, o_yr_row.data() + ord_mp.rg_offset(rg),
                                rsc, dsc, psc, [&y_ok](int32_t d) -> uint8_t {
                                    const int32_t y = days_to_year(d);
                                    if (y < kBaseYear || y >= kBaseYear + static_cast<int32_t>(kNumYears)) {
                                        y_ok = false;
                                        return 0u;
                                    }
                                    return static_cast<uint8_t>(y - kBaseYear + 1);
                                }) || !y_ok) {
                            ok = false; break;
                        }
                    } else {
                        const int rg = t - p_nrg - s_nrg - o_nrg;
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (disc_f.size() < ns) disc_f.resize(ns);
                        if (qty_v.size() < ns) qty_v.resize(ns);
                        const bool r1 = read_rg_mapped_i64(li_mp, rg, l_disc_c, disc_f.data(), rsc, dsc, psc,
                            [](int64_t v, bool& valid) -> uint8_t {
                                if (v < 0 || v > 100) { valid = false; return 0u; }
                                return static_cast<uint8_t>(100 - v);
                            });
                        const bool r2 = r1 && read_rg_mapped_i64(li_mp, rg, l_qty_c, qty_v.data(), rsc, dsc, psc,
                            [](int64_t v, bool& valid) -> uint8_t {
                                if (v < 0 || (v % 100) != 0 || (v / 100) > 255) { valid = false; return 0u; }
                                return static_cast<uint8_t>(v / 100);
                            });
                        if (!r2) { ok = false; break; }
                        uint16_t* dst = l_pack + li_mp.rg_offset(rg);
                        for (int64_t i = 0; i < n; ++i)
                            dst[i] = static_cast<uint16_t>((uint16_t(qty_v[i]) << 8) | disc_f[i]);
                    }
                }
            });
            return ok.load();
        };

        // Unified wide GPU wave: l_partkey + l_suppkey + l_extendedprice + ps_supplycost
        // overlapped with CPU: l_orderkey + o_orderkey + ps_partkey + ps_suppkey + part + supp + o_dt + l_qty/disc!
        std::vector<BufferPtr> bufs;
        if (!load_multi_table_het(
                ctx,
                {{&li_mp,  l_pk_c,   8, true},
                 {&li_mp,  l_sk_c,   8, true},
                 {&li_mp,  l_prc_c,  8, true},
                 {&ps_mp,  ps_cst_c, 8, true},
                 {&li_mp,  l_ok_c,   8, false},
                 {&ord_mp, o_ok_c,   8, false},
                 {&ps_mp,  ps_pk_c,  8, false},
                 {&ps_mp,  ps_sk_c,  8, false}},
                bufs, /*gpu_pct=*/82, overlap_q09, /*wide_mode=*/true))
            throw Error(MA_ENOTSUP, "q09 fast scan unsupported");

        const uint32_t num_green = next_gid.load(std::memory_order_relaxed);
        if (!num_green) {
            export_batch(
                {arrow::field("nation", arrow::utf8()), arrow::field("o_year", arrow::int64()),
                 arrow::field("sum_profit", arrow::int64())},
                {make_str_array({}), make_i64_array({}), make_i64_array({})},
                0, out_schema, out_array);
            return;
        }

        // Scatter order years into order_yr[max_ok + 1] (~0.5 ms).
        const auto* o_ok_all = reinterpret_cast<const int64_t*>(read(bufs[5].get(), ctx).data);
        std::atomic<bool> scatter_ok{true};
        parallel::parallel_for(static_cast<uint64_t>(o_rows), 65536, [&](unsigned, uint64_t beg, uint64_t end) {
            for (uint64_t i = beg; i < end; ++i) {
                const int64_t okey = o_ok_all[i];
                if (okey <= 0 || okey > o_max) { scatter_ok = false; break; }
                order_yr[okey] = o_yr_row[i];
            }
        });
        if (!scatter_ok.load()) throw Error(MA_ENOTSUP, "q09 orderkey out of bounds");

        const uint64_t nbins = uint64_t(num_nations) * uint64_t(kNumYears);
        auto green_cnt_buf  = gpu::scratch(ctx, uint64_t(num_green) * 4ull, Fill::zero);
        auto green_sk_buf   = gpu::scratch(ctx, uint64_t(num_green) * MA_Q09_MAX_SUPP_PER_PART * 4ull, Fill::unfilled);
        auto green_cst_buf  = gpu::scratch(ctx, uint64_t(num_green) * MA_Q09_MAX_SUPP_PER_PART * 4ull, Fill::unfilled);
        auto out_rlo_buf    = gpu::scratch(ctx, nbins * 4ull, Fill::zero);
        auto out_rhi_buf    = gpu::scratch(ctx, nbins * 4ull, Fill::zero);
        auto out_clo_buf    = gpu::scratch(ctx, nbins * 4ull, Fill::zero);
        auto out_chi_buf    = gpu::scratch(ctx, nbins * 4ull, Fill::zero);
        auto out_cnt_buf    = gpu::scratch(ctx, nbins * 4ull, Fill::zero);
        auto err_buf        = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);

        const MAQ09BuildParams bp{static_cast<uint32_t>(ps_rows), max_pk, max_sk, 0u};
        const MAQ09ProbeParams pp{static_cast<uint32_t>(li_rows), max_pk, max_sk, max_ok, num_nations, kNumYears};
        {
            gpu::Batch batch(ctx);
            batch.dispatch("ma_q09_build_green_ps", bp,
                           {gpu::bind_new(bufs[6], ctx), gpu::bind_new(bufs[7], ctx),
                            gpu::bind_new(bufs[3], ctx), gpu::bind_new(green_id_buf, ctx),
                            gpu::bind_new(green_cnt_buf, ctx), gpu::bind_new(green_sk_buf, ctx),
                            gpu::bind_new(green_cst_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(ps_rows), MA_GPU_THREADS));
            batch.dispatch("ma_q09_join_agg", pp,
                           {gpu::bind_new(bufs[0], ctx), gpu::bind_new(bufs[1], ctx),
                            gpu::bind_new(bufs[4], ctx), gpu::bind_new(bufs[2], ctx),
                            gpu::bind_new(l_pack_buf, ctx), gpu::bind_new(green_id_buf, ctx),
                            gpu::bind_new(green_cnt_buf, ctx), gpu::bind_new(green_sk_buf, ctx),
                            gpu::bind_new(green_cst_buf, ctx), gpu::bind_new(supp_nat_buf, ctx),
                            gpu::bind_new(order_yr_buf, ctx), gpu::bind_new(out_rlo_buf, ctx),
                            gpu::bind_new(out_rhi_buf, ctx), gpu::bind_new(out_clo_buf, ctx),
                            gpu::bind_new(out_chi_buf, ctx), gpu::bind_new(out_cnt_buf, ctx),
                            gpu::bind_new(err_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * MA_TPCH_ROUNDS));
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q09 GPU overflow or >8 suppliers/part");
        record_gpu(ctx, 2, 0, 0, 0);

        const auto* rlo = reinterpret_cast<const uint32_t*>(read(out_rlo_buf.get(), ctx).data);
        const auto* rhi = reinterpret_cast<const uint32_t*>(read(out_rhi_buf.get(), ctx).data);
        const auto* clo = reinterpret_cast<const uint32_t*>(read(out_clo_buf.get(), ctx).data);
        const auto* chi = reinterpret_cast<const uint32_t*>(read(out_chi_buf.get(), ctx).data);
        const auto* cnt = reinterpret_cast<const uint32_t*>(read(out_cnt_buf.get(), ctx).data);

        struct Row9 { std::string nation; int64_t year; int64_t profit; };
        std::vector<Row9> rows_out;
        for (uint32_t nk = 0; nk < num_nations; ++nk) {
            if (!nat.present[nk]) continue;
            for (uint32_t y = 0; y < kNumYears; ++y) {
                const uint32_t b = nk * kNumYears + y;
                if (!cnt[b]) continue;
                const __int128 rev = static_cast<__int128>(uint64_t(rlo[b]) | (uint64_t(rhi[b]) << 32));
                const __int128 cst = static_cast<__int128>(uint64_t(clo[b]) | (uint64_t(chi[b]) << 32));
                const __int128 prof = rev - cst;
                if (prof < INT64_MIN || prof > INT64_MAX) throw Error(MA_EOVERFLOW, "q09 profit overflow");
                rows_out.push_back({nat.names[nk], static_cast<int64_t>(kBaseYear + y), static_cast<int64_t>(prof)});
            }
        }
        std::sort(rows_out.begin(), rows_out.end(), [](const Row9& a, const Row9& b) {
            if (a.nation != b.nation) return a.nation < b.nation;
            return a.year > b.year;
        });

        std::vector<std::string> out_n;
        std::vector<int64_t> out_y, out_p;
        out_n.reserve(rows_out.size());
        out_y.reserve(rows_out.size());
        out_p.reserve(rows_out.size());
        for (auto& r : rows_out) {
            out_n.push_back(std::move(r.nation));
            out_y.push_back(r.year);
            out_p.push_back(r.profit);
        }
        export_batch(
            {arrow::field("nation", arrow::utf8()), arrow::field("o_year", arrow::int64()),
             arrow::field("sum_profit", arrow::int64())},
            {make_str_array(out_n), make_i64_array(out_y), make_i64_array(out_p)},
            static_cast<int64_t>(out_p.size()), out_schema, out_array);
    });
}

// ============================================================================
// Q10: Unified wide GPU Zstd (l_extendedprice + o_custkey) || CPU (l_ok + o_ok + o_dt + l_rf/disc)
//      + GPU HT build/probe into dense cust_rev[] + Top-20 + late RG-pruned customer gather!
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q10(ma_context* ctx, const char* root,
                                          int32_t start_day, int32_t end_day,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        auto nat = load_all_nations(root);
        MappedParquet cust_mp, ord_mp, li_mp;
        parallel::run_lanes(3, [&](unsigned lane) {
            if (lane == 0) cust_mp = open_table(root, "customer");
            else if (lane == 1) ord_mp = open_table(root, "orders");
            else li_mp = open_table(root, "lineitem");
        });
        const int64_t li_rows = li_mp.num_rows();
        const int64_t o_rows  = ord_mp.num_rows();
        if (!li_rows || !o_rows || !cust_mp.num_rows())
            throw Error(MA_ENOTSUP, "empty table in q10");
        gpu::require_gpu(ctx, static_cast<uint64_t>(li_rows));

        const int c_ck_c   = require_col(cust_mp, "c_custkey", PT_INT64);
        const int c_nm_c   = require_col(cust_mp, "c_name", PT_BYTE_ARRAY);
        const int c_bal_c  = require_decimal_i64(cust_mp, "c_acctbal", 2);
        const int c_nk_c   = require_int_col(cust_mp, "c_nationkey");
        const int c_addr_c = require_col(cust_mp, "c_address", PT_BYTE_ARRAY);
        const int c_ph_c   = require_col(cust_mp, "c_phone", PT_BYTE_ARRAY);
        const int c_cmt_c  = require_col(cust_mp, "c_comment", PT_BYTE_ARRAY);

        const int o_ok_c   = require_col(ord_mp, "o_orderkey", PT_INT64);
        const int o_ck_c   = require_col(ord_mp, "o_custkey", PT_INT64);
        const int o_dt_c   = require_date_i32(ord_mp, "o_orderdate");

        const int l_ok_c   = require_col(li_mp, "l_orderkey", PT_INT64);
        const int l_rf_c   = require_col(li_mp, "l_returnflag", PT_BYTE_ARRAY);
        const int l_prc_c  = require_decimal_i64(li_mp, "l_extendedprice", 2);
        const int l_disc_c = require_decimal_i64(li_mp, "l_discount", 2);

        int64_t c_min = 0, c_max = 0, o_min = 0, o_max = 0;
        if (!read_minmax_i64(cust_mp, c_ck_c, c_min, c_max) || c_min <= 0 || c_max > (32ll << 20) ||
            !read_minmax_i64(ord_mp, o_ok_c, o_min, o_max)  || o_min <= 0 || o_max > 0xffffffffll)
            throw Error(MA_ENOTSUP, "q10 key domain outside dense fast path");

        const uint32_t max_ck = static_cast<uint32_t>(c_max);
        auto o_dt_buf     = gpu::scratch(ctx, static_cast<uint64_t>(o_rows) * 4ull, Fill::unfilled);
        auto l_factor_buf = gpu::scratch(ctx, static_cast<uint64_t>(li_rows), Fill::unfilled);
        auto* o_dt_all = reinterpret_cast<int32_t*>(mutable_data(o_dt_buf.get()));
        auto* l_factor = mutable_data(l_factor_buf.get());

        auto overlap_q10 = [&]() -> bool {
            const int o_nrg = ord_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = o_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rsc, dsc, psc, is_r, disc_f;
                for (;;) {
                    const int t = next.fetch_add(1, std::memory_order_relaxed);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < o_nrg) {
                        const int rg = t;
                        if (!read_rg_i32(ord_mp, rg, o_dt_c, o_dt_all + ord_mp.rg_offset(rg), rsc, dsc, psc)) {
                            ok = false; break;
                        }
                    } else {
                        const int rg = t - o_nrg;
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (is_r.size() < ns) is_r.resize(ns);
                        if (disc_f.size() < ns) disc_f.resize(ns);
                        const bool r1 = read_rg_mapped_str(li_mp, rg, l_rf_c, is_r.data(), rsc, dsc, psc,
                            [](std::string_view sv) -> uint8_t { return sv == "R" ? 1u : 0u; });
                        const bool r2 = r1 && read_rg_mapped_i64(li_mp, rg, l_disc_c, disc_f.data(), rsc, dsc, psc,
                            [](int64_t v, bool&) -> uint8_t {
                                return (v >= 0 && v <= 100) ? static_cast<uint8_t>(100 - v) : 255u;
                            });
                        if (!r2) { ok = false; break; }
                        uint8_t* dst = l_factor + li_mp.rg_offset(rg);
                        for (int64_t i = 0; i < n; ++i) {
                            // A 100% discount has a valid factor of zero.
                            if (!is_r[i]) { dst[i] = 255u; continue; }
                            if (disc_f[i] == 255u) { ok = false; break; }
                            dst[i] = disc_f[i];
                        }
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_multi_table_het(
                ctx,
                {{&li_mp,  l_prc_c, 8, true},
                 {&ord_mp, o_ck_c,  8, true},
                 {&li_mp,  l_ok_c,  8, false},
                 {&ord_mp, o_ok_c,  8, false}},
                bufs, /*gpu_pct=*/100, overlap_q10, /*wide_mode=*/true))
            throw Error(MA_ENOTSUP, "q10 fast scan unsupported");

        // Quarter selectivity ~3.8% of orders -> size HT >= o_rows / 8 (SF10: 2M slots = 28% load!).
        uint32_t ht_size = 1024u;
        while (uint64_t(ht_size) < static_cast<uint64_t>(o_rows) / 8ull + 1024ull) ht_size <<= 1;
        const uint32_t max_ok_filter = (o_max <= (128ll << 20)) ? static_cast<uint32_t>(o_max) : 0u;
        const uint64_t obits_bytes = max_ok_filter ? (((uint64_t(max_ok_filter) >> 5) + 1ull) * 4ull) : 16ull;

        auto ht_keys_buf = gpu::scratch(ctx, uint64_t(ht_size) * 4ull, Fill::zero);
        auto ht_ck_buf   = gpu::scratch(ctx, uint64_t(ht_size) * 4ull, Fill::unfilled);
        auto obits_buf   = gpu::scratch(ctx, obits_bytes, Fill::zero);
        auto rev_lo_buf  = gpu::scratch(ctx, (uint64_t(max_ck) + 1ull) * 4ull, Fill::zero);
        auto rev_hi_buf  = gpu::scratch(ctx, (uint64_t(max_ck) + 1ull) * 4ull, Fill::zero);
        auto zero_hits_buf = gpu::scratch(ctx, ((uint64_t(max_ck) >> 5) + 1u) * sizeof(uint32_t), Fill::zero);
        auto err_buf     = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);

        const MAQ10BuildParams bp{
            static_cast<uint32_t>(o_rows), ht_size - 1u, max_ok_filter, max_ck,
            static_cast<uint32_t>(start_day), static_cast<uint32_t>(end_day)};
        const MAQ10ProbeParams pp{
            static_cast<uint32_t>(li_rows), ht_size - 1u, max_ok_filter, max_ck};
        {
            gpu::Batch batch(ctx);
            batch.dispatch("ma_q10_build_ht", bp,
                           {gpu::bind_new(bufs[3], ctx), gpu::bind_new(bufs[1], ctx),
                            gpu::bind_new(o_dt_buf, ctx), gpu::bind_new(ht_keys_buf, ctx),
                            gpu::bind_new(ht_ck_buf, ctx), gpu::bind_new(obits_buf, ctx),
                            gpu::bind_new(err_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(o_rows), MA_GPU_THREADS * 4u));
            batch.dispatch("ma_q10_probe_agg", pp,
                           {gpu::bind_new(bufs[2], ctx), gpu::bind_new(bufs[0], ctx),
                            gpu::bind_new(l_factor_buf, ctx), gpu::bind_new(obits_buf, ctx),
                            gpu::bind_new(ht_keys_buf, ctx), gpu::bind_new(ht_ck_buf, ctx),
                            gpu::bind_new(rev_lo_buf, ctx), gpu::bind_new(rev_hi_buf, ctx),
                            gpu::bind_new(zero_hits_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * 4u));
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q10 GPU HT or overflow error");
        record_gpu(ctx, 2, 0, 0, 0);

        // Extract Top-20 winning customers in parallel (~0.15 ms for 1.5M entries!).
        const auto* rlo = reinterpret_cast<const uint32_t*>(read(rev_lo_buf.get(), ctx).data);
        const auto* rhi = reinterpret_cast<const uint32_t*>(read(rev_hi_buf.get(), ctx).data);
        const auto* zero_hits = reinterpret_cast<const uint32_t*>(read(zero_hits_buf.get(), ctx).data);
        struct TopC { uint64_t rev; uint32_t ck; };
        auto better = [](const TopC& a, const TopC& b) {
            return a.rev != b.rev ? a.rev > b.rev : a.ck < b.ck;
        };
        const unsigned tlanes = std::min<unsigned>(parallel::hardware_lanes(), std::max(1u, (max_ck + 1u) / 32768u));
        std::vector<std::vector<TopC>> lane_top(tlanes);
        std::atomic<bool> ovf{false};
        parallel::run_lanes(tlanes, [&](unsigned lane) {
            const uint32_t beg = static_cast<uint32_t>((uint64_t(max_ck + 1u) * lane) / tlanes);
            const uint32_t end = static_cast<uint32_t>((uint64_t(max_ck + 1u) * (lane + 1)) / tlanes);
            std::vector<TopC> top;
            top.reserve(24);
            uint64_t min_rev = 0;
            for (uint32_t ck = beg; ck < end; ++ck) {
                const uint64_t rev = uint64_t(rlo[ck]) | (uint64_t(rhi[ck]) << 32);
                if (!rev && !(zero_hits[ck >> 5] & (1u << (ck & 31u)))) continue;
                if (rev > static_cast<uint64_t>(INT64_MAX)) { ovf = true; break; }
                if (top.size() < 20 || rev >= min_rev) {
                    top.push_back({rev, ck});
                    std::sort(top.begin(), top.end(), better);
                    if (top.size() > 20) top.pop_back();
                    if (top.size() == 20) min_rev = top.back().rev;
                }
            }
            lane_top[lane] = std::move(top);
        });
        if (ovf.load()) throw Error(MA_EOVERFLOW, "q10 revenue exceeds int64");

        std::vector<TopC> winners;
        for (auto& v : lane_top) winners.insert(winners.end(), v.begin(), v.end());
        std::sort(winners.begin(), winners.end(), better);
        if (winners.size() > 20) winners.resize(20);
        const size_t out_n = winners.size();
        if (!out_n) {
            export_batch(
                {arrow::field("c_custkey", arrow::int64()), arrow::field("c_name", arrow::utf8()),
                 arrow::field("revenue", arrow::int64()), arrow::field("c_acctbal", arrow::int64()),
                 arrow::field("n_name", arrow::utf8()), arrow::field("c_address", arrow::utf8()),
                 arrow::field("c_phone", arrow::utf8()), arrow::field("c_comment", arrow::utf8())},
                {make_i64_array({}), make_str_array({}), make_i64_array({}), make_i64_array({}),
                 make_str_array({}), make_str_array({}), make_str_array({}), make_str_array({})},
                0, out_schema, out_array);
            return;
        }

        // RG-pruned late lookup of ONLY the 20 winning customers (NEVER scans customer strings upfront!).
        const int c_nrg = cust_mp.num_row_groups();
        std::vector<int64_t> row_ids(out_n, -1);
        std::vector<int64_t> out_bal(out_n, 0);
        std::vector<std::string> out_nname(out_n);
        std::vector<std::vector<size_t>> rg_wants(static_cast<size_t>(c_nrg));
        for (size_t i = 0; i < out_n; ++i) {
            const int64_t target_ck = static_cast<int64_t>(winners[i].ck);
            for (int rg = 0; rg < c_nrg; ++rg) {
                const auto& cm = cust_mp.row_group(rg).columns[c_ck_c];
                if (!cm.has_i64_minmax || (target_ck >= cm.min_i64 && target_ck <= cm.max_i64))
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
                std::vector<int64_t> cks, bals, nks;
                for (;;) {
                    const size_t ai = next.fetch_add(1, std::memory_order_relaxed);
                    if (ai >= active_rgs.size() || !ok.load(std::memory_order_relaxed)) break;
                    const int rg = active_rgs[ai];
                    const int64_t n = cust_mp.row_group(rg).num_rows;
                    if (!n) continue;
                    const size_t ns = static_cast<size_t>(n);
                    if (cks.size() < ns) cks.resize(ns);
                    if (!read_rg_i64(cust_mp, rg, c_ck_c, cks.data(), rsc, dsc, psc)) { ok = false; break; }
                    bool opened_extra = false;
                    const int64_t base = cust_mp.rg_offset(rg);
                    for (size_t wi : rg_wants[rg]) {
                        const int64_t tgt = static_cast<int64_t>(winners[wi].ck);
                        int64_t found = -1;
                        // Fast binary search if sorted, else linear scan.
                        if (cks[0] <= cks[n - 1]) {
                            auto it = std::lower_bound(cks.begin(), cks.begin() + n, tgt);
                            if (it != cks.begin() + n && *it == tgt) found = static_cast<int64_t>(it - cks.begin());
                        }
                        if (found < 0) {
                            for (int64_t r = 0; r < n; ++r) {
                                if (cks[r] == tgt) { found = r; break; }
                            }
                        }
                        if (found >= 0) {
                            if (!opened_extra) {
                                if (bals.size() < ns) bals.resize(ns);
                                if (nks.size() < ns) nks.resize(ns);
                                if (!read_rg_i64(cust_mp, rg, c_bal_c, bals.data(), rsc, dsc, psc) ||
                                    !read_rg_int(cust_mp, rg, c_nk_c, nks.data(), rsc, dsc, psc)) {
                                    ok = false; break;
                                }
                                opened_extra = true;
                            }
                            row_ids[wi] = base + found;
                            out_bal[wi] = bals[found];
                            const int64_t nk = nks[found];
                            if (nk < 0 || nk > nat.max_nk || !nat.present[nk]) { ok = false; break; }
                            out_nname[wi] = nat.names[nk];
                        }
                    }
                }
            });
            if (!ok.load()) throw Error(MA_ENOTSUP, "q10 customer lookup failed");
        }
        for (size_t i = 0; i < out_n; ++i) {
            if (row_ids[i] < 0) throw Error(MA_ENOTSUP, "q10 winning customer not found");
        }

        std::vector<std::string> out_name, out_addr, out_phone, out_cmt;
        if (!gather_multi_strings({
                {&cust_mp, c_nm_c,   &row_ids, &out_name},
                {&cust_mp, c_addr_c, &row_ids, &out_addr},
                {&cust_mp, c_ph_c,   &row_ids, &out_phone},
                {&cust_mp, c_cmt_c,  &row_ids, &out_cmt},
            }))
            throw Error(MA_ENOTSUP, "q10 late string gather failed");

        std::vector<int64_t> out_ck(out_n), out_rev(out_n);
        for (size_t i = 0; i < out_n; ++i) {
            out_ck[i] = static_cast<int64_t>(winners[i].ck);
            out_rev[i] = static_cast<int64_t>(winners[i].rev);
        }
        export_batch(
            {arrow::field("c_custkey", arrow::int64()), arrow::field("c_name", arrow::utf8()),
             arrow::field("revenue", arrow::int64()), arrow::field("c_acctbal", arrow::int64()),
             arrow::field("n_name", arrow::utf8()), arrow::field("c_address", arrow::utf8()),
             arrow::field("c_phone", arrow::utf8()), arrow::field("c_comment", arrow::utf8())},
            {make_i64_array(out_ck), make_str_array(out_name), make_i64_array(out_rev), make_i64_array(out_bal),
             make_str_array(out_nname), make_str_array(out_addr), make_str_array(out_phone), make_str_array(out_cmt)},
            static_cast<int64_t>(out_n), out_schema, out_array);
    });
}

// ============================================================================
// Q11: Zero-copy L2-hot partsupp semi-join (4% German rows) + GPU ma_q11_agg
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q11(ma_context* ctx, const char* root,
                                          const char* nation_name, int64_t threshold_div,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (!nation_name || threshold_div <= 0) throw Error(MA_EINVAL, "invalid q11 args");
        const std::string_view nat_sv(nation_name);
        MappedParquet ps_mp = open_table(root, "partsupp");
        const int64_t ps_rows = ps_mp.num_rows();
        if (!ps_rows)
            throw Error(MA_ENOTSUP, "empty table in q11");
        gpu::require_gpu(ctx, static_cast<uint64_t>(ps_rows));

        const int ps_pk_c  = require_col(ps_mp, "ps_partkey", PT_INT64);
        const int ps_sk_c  = require_col(ps_mp, "ps_suppkey", PT_INT64);
        const int ps_cst_c = require_decimal_i64(ps_mp, "ps_supplycost", 2);
        const int ps_qty_c = require_int_col(ps_mp, "ps_availqty");

        int64_t p_min = 0, p_max = 0;
        if (!read_minmax_i64(ps_mp, ps_pk_c, p_min, p_max) || p_min <= 0 || p_max > (32ll << 20))
            throw Error(MA_ENOTSUP, "q11 partkey domain outside dense fast path");

        const uint32_t max_pk = static_cast<uint32_t>(p_max);
        // Compact hit buffers sized for selective nation filter (25% cap; falls back if exceeded),
        // keeping Metal scratch pool footprint tiny so packed_src_buf stays warm in cache!
        const uint64_t max_hits = std::min<uint64_t>(
            static_cast<uint64_t>(ps_rows),
            std::max<uint64_t>(static_cast<uint64_t>(ps_rows) / 4ull, 65536ull));
        auto hit_row_buf = gpu::scratch(ctx, max_hits * 4ull, Fill::unfilled);
        auto hit_pk_buf  = gpu::scratch(ctx, max_hits * 4ull, Fill::unfilled);
        auto hit_qty_buf = gpu::scratch(ctx, max_hits * 2ull, Fill::unfilled);
        auto* hit_row_p = reinterpret_cast<uint32_t*>(mutable_data(hit_row_buf.get()));
        auto* hit_pk_p  = reinterpret_cast<uint32_t*>(mutable_data(hit_pk_buf.get()));
        auto* hit_qty_p = reinterpret_cast<uint16_t*>(mutable_data(hit_qty_buf.get()));

        // Strictly fewer than threshold_div groups can exceed total_sum / threshold_div!
        const uint32_t max_out = static_cast<uint32_t>(
            std::min<uint64_t>(uint64_t(max_pk) + 1ull,
                               std::max<uint64_t>(static_cast<uint64_t>(threshold_div), 1024ull)));
        const uint64_t part_bytes = (uint64_t(max_pk) + 1ull) * 4ull;
        auto part_lo_buf = gpu::scratch(ctx, part_bytes, Fill::device_unfilled);
        auto part_hi_buf = gpu::scratch(ctx, part_bytes, Fill::device_unfilled);
        auto tot_lo_buf  = gpu::scratch(ctx, sizeof(uint32_t), Fill::unfilled);
        auto tot_hi_buf  = gpu::scratch(ctx, sizeof(uint32_t), Fill::unfilled);
        auto out_pk_buf  = gpu::scratch(ctx, uint64_t(max_out) * 4ull, Fill::unfilled);
        auto out_val_buf = gpu::scratch(ctx, uint64_t(max_out) * 8ull, Fill::unfilled);
        auto out_cnt_buf = gpu::scratch(ctx, sizeof(uint32_t), Fill::unfilled);
        auto err_buf     = gpu::scratch(ctx, sizeof(uint32_t), Fill::unfilled);

        std::vector<BufferPtr> ps_bufs;
        std::atomic<uint64_t> total_hits{0};
        bool supp_empty = false;
        bool pipelined_agg = false;

        auto submit_q11_agg = [&](uint64_t n_hits, bool async_mode) {
            const MAQ11HitsParams hp{
                static_cast<uint32_t>(n_hits), max_pk, max_out, 0u,
                static_cast<uint64_t>(threshold_div)};
            gpu::Batch batch(ctx);
            batch.fill(part_lo_buf.get(), 0, part_bytes, 0u);
            batch.fill(part_hi_buf.get(), 0, part_bytes, 0u);
            batch.fill(tot_lo_buf.get(),  0, sizeof(uint32_t), 0u);
            batch.fill(tot_hi_buf.get(),  0, sizeof(uint32_t), 0u);
            batch.fill(out_cnt_buf.get(), 0, sizeof(uint32_t), 0u);
            batch.fill(err_buf.get(),     0, sizeof(uint32_t), 0u);
            batch.dispatch("ma_q11_agg_hits", hp,
                           {gpu::bind_new(hit_row_buf, ctx), gpu::bind_new(hit_pk_buf, ctx),
                            gpu::bind_new(hit_qty_buf, ctx), gpu::bind_new(ps_bufs[0], ctx),
                            gpu::bind_new(part_lo_buf, ctx), gpu::bind_new(part_hi_buf, ctx),
                            gpu::bind_new(tot_lo_buf, ctx), gpu::bind_new(tot_hi_buf, ctx),
                            gpu::bind_new(err_buf, ctx)},
                           gpu::groups(n_hits, MA_GPU_THREADS * 4u));
            batch.dispatch("ma_q11_extract_winners", hp,
                           {gpu::bind_new(part_lo_buf, ctx), gpu::bind_new(part_hi_buf, ctx),
                            gpu::bind_new(tot_lo_buf, ctx), gpu::bind_new(tot_hi_buf, ctx),
                            gpu::bind_new(out_pk_buf, ctx), gpu::bind_new(out_val_buf, ctx),
                            gpu::bind_new(out_cnt_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           gpu::groups(uint64_t(max_pk) + 1ull, MA_GPU_THREADS * 4u));
            if (async_mode) batch.commit_async({out_pk_buf.get(), out_val_buf.get(), out_cnt_buf.get(), err_buf.get()});
            else batch.commit_and_wait();
        };

        // 100% GPU packed Zstd on ps_supplycost overlapped with zero-barrier 16-core
        // nation + supplier + L2-hot partsupp filter, then IMMEDIATELY async-pipelining
        // ma_q11_agg_hits + ma_q11_extract_winners back-to-back onto the GPU queue!
        auto overlap_q11 = [&]() -> bool {
            const int ps_nrg = ps_mp.num_row_groups();
            std::atomic<int> supp_state{0}; // 0=loading, 1=ready, -1=failed
            std::atomic<int> next_ps{0};
            std::atomic<bool> ok{true};
            int64_t s_max = 0;
            std::vector<uint8_t> is_target_supp;
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(std::max(ps_nrg + 1, 1)),
                                                      parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned lane) {
                std::vector<uint8_t> rsc, dsc, psc, rsc2, dsc2, psc2;
                std::vector<int64_t> sk_fb, pk_fb, nks;
                std::vector<uint32_t> loc_idx;
                loc_idx.reserve(4096);
                RgIntRandomAccess qty_ra;
                // Lane 0 loads nation + supplier (~0.25 ms) while lanes 1..15 IMMEDIATELY decode
                // ps_suppkey RG 0..14 (~0.40 ms) — zero barrier wait!
                if (lane == 0) {
                    bool s_ok = true;
                    try {
                        auto nat = load_all_nations(root);
                        int64_t target_nk = -1;
                        for (int64_t k = 0; k <= nat.max_nk; ++k) {
                            if (nat.present[k] && nat.names[k] == nat_sv) { target_nk = k; break; }
                        }
                        MappedParquet supp_mp = open_table(root, "supplier");
                        if (!supp_mp.num_rows() || target_nk < 0) {
                            supp_empty = true;
                            s_ok = false;
                        } else {
                            const int s_sk_c = require_col(supp_mp, "s_suppkey", PT_INT64);
                            const int s_nk_c = require_int_col(supp_mp, "s_nationkey");
                            int64_t s_min = 0;
                            if (!read_minmax_i64(supp_mp, s_sk_c, s_min, s_max) || s_min <= 0 || s_max > (16ll << 20)) {
                                s_ok = false;
                            } else {
                                is_target_supp.assign(static_cast<size_t>(s_max) + 1u, 0u);
                                const int s_nrg = supp_mp.num_row_groups();
                                for (int srg = 0; srg < s_nrg && s_ok; ++srg) {
                                    const int64_t n = supp_mp.row_group(srg).num_rows;
                                    if (!n) continue;
                                    const int64_t* ks = nullptr;
                                    if (nks.size() < static_cast<size_t>(n)) nks.resize(static_cast<size_t>(n));
                                    if (!open_rg_i64_view(supp_mp, srg, s_sk_c, ks, sk_fb, rsc, dsc, psc) ||
                                        !read_rg_int(supp_mp, srg, s_nk_c, nks.data(), rsc2, dsc2, psc2)) {
                                        s_ok = false; break;
                                    }
                                    for (int64_t i = 0; i < n; ++i) {
                                        if (ks[i] <= 0 || ks[i] > s_max) { s_ok = false; break; }
                                        if (nks[i] == target_nk) is_target_supp[static_cast<size_t>(ks[i])] = 1u;
                                    }
                                }
                            }
                        }
                    } catch (...) {
                        s_ok = false;
                    }
                    if (!s_ok) ok = false;
                    supp_state.store(s_ok ? 1 : -1, std::memory_order_release);
                }
                bool supp_done = (lane == 0);
                for (;;) {
                    const int rg = next_ps.fetch_add(1, std::memory_order_relaxed);
                    if (rg >= ps_nrg || !ok.load(std::memory_order_relaxed)) break;
                    const int64_t n = ps_mp.row_group(rg).num_rows;
                    if (!n) continue;
                    const int64_t* sks = nullptr;
                    if (!open_rg_i64_view(ps_mp, rg, ps_sk_c, sks, sk_fb, rsc, dsc, psc)) { ok = false; break; }
                    if (!supp_done) {
                        int st = supp_state.load(std::memory_order_acquire);
                        while (st == 0 && ok.load(std::memory_order_relaxed))
                            st = supp_state.load(std::memory_order_acquire);
                        if (st != 1 || !ok.load(std::memory_order_relaxed)) break;
                        supp_done = true;
                    }
                    loc_idx.clear();
                    for (int64_t i = 0; i < n; ++i) {
                        const int64_t sk = sks[i];
                        if (sk > 0 && sk <= s_max && is_target_supp[static_cast<size_t>(sk)])
                            loc_idx.push_back(static_cast<uint32_t>(i));
                    }
                    if (loc_idx.empty()) continue;
                    const int64_t* pks = nullptr;
                    if (!open_rg_i64_view(ps_mp, rg, ps_pk_c, pks, pk_fb, rsc, dsc, psc) ||
                        !qty_ra.open(ps_mp, rg, ps_qty_c, rsc2, dsc2, psc2)) {
                        ok = false; break;
                    }
                    const uint64_t dst_pos = total_hits.fetch_add(loc_idx.size(), std::memory_order_relaxed);
                    if (dst_pos + loc_idx.size() > max_hits) { ok = false; break; }
                    const uint32_t row_base = static_cast<uint32_t>(ps_mp.rg_offset(rg));
                    for (size_t k = 0; k < loc_idx.size(); ++k) {
                        const uint32_t idx = loc_idx[k];
                        const int64_t pk = pks[idx];
                        int64_t q = 0;
                        if (pk <= 0 || pk > p_max || !qty_ra.get(idx, q) || q < 0 || q > 65535) {
                            ok = false; break;
                        }
                        hit_row_p[dst_pos + k] = row_base + idx;
                        hit_pk_p[dst_pos + k]  = static_cast<uint32_t>(pk);
                        hit_qty_p[dst_pos + k] = static_cast<uint16_t>(q);
                    }
                }
            });
            if (!ok.load()) return false;
            const uint64_t nh = total_hits.load(std::memory_order_relaxed);
            if (nh > 0 && !ps_bufs.empty()) {
                submit_q11_agg(nh, /*async_mode=*/true);
                pipelined_agg = true;
            }
            return true;
        };

        bool had_gpu_fb = false;
        if (!load_multi_table_het(
                ctx,
                {{&ps_mp, ps_cst_c, 8, true, 100}},
                ps_bufs, /*gpu_pct=*/100, overlap_q11,
                /*wide_mode=*/false, /*min_gpu_frames=*/32, /*min_gpu_bytes=*/4u << 20,
                &had_gpu_fb))
            throw Error(MA_ENOTSUP, supp_empty ? "empty table in q11" : "q11 fast scan unsupported");

        const uint64_t n_hits = total_hits.load(std::memory_order_relaxed);
        if (!n_hits) {
            export_batch(
                {arrow::field("ps_partkey", arrow::int64()), arrow::field("value", arrow::decimal128(38, 2))},
                {make_i64_array({}), make_decimal128_array({}, 38, 2)}, 0, out_schema, out_array);
            return;
        }
        if (!pipelined_agg || had_gpu_fb) {
            if (pipelined_agg) (void)read(err_buf.get(), ctx);
            submit_q11_agg(n_hits, /*async_mode=*/false);
        }
        const uint32_t gerr = gpu::word(err_buf, ctx);
        if (gerr == 3u) throw Error(MA_EOVERFLOW, "q11 part value exceeds int64");
        if (gerr) throw Error(MA_ENOTSUP, "q11 GPU agg/extract overflow");
        record_gpu(ctx, 2, 0, 0, 0);

        const uint32_t nw = gpu::word(out_cnt_buf, ctx);
        const auto* wpk  = reinterpret_cast<const uint32_t*>(read(out_pk_buf.get(), ctx).data);
        const auto* wval = reinterpret_cast<const uint64_t*>(read(out_val_buf.get(), ctx).data);
        std::vector<std::pair<int64_t, int64_t>> winners(nw);
        for (uint32_t i = 0; i < nw; ++i) {
            winners[i] = {static_cast<int64_t>(wval[i]), static_cast<int64_t>(wpk[i])};
        }
        std::sort(winners.begin(), winners.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });

        std::vector<int64_t> out_pk(nw), out_val(nw);
        for (size_t i = 0; i < nw; ++i) {
            out_pk[i] = winners[i].second;
            out_val[i] = winners[i].first;
        }
        export_batch(
            {arrow::field("ps_partkey", arrow::int64()), arrow::field("value", arrow::decimal128(38, 2))},
            {make_i64_array(out_pk), make_decimal128_array(out_val, 38, 2)},
            static_cast<int64_t>(nw), out_schema, out_array);
    });
}

// ============================================================================
// Q12: Unified GPU RLE-8 (l_orderkey + o_orderkey ~16 ms) || CPU (o_orderpriority +
//      O(1) RA filtered compact lineitem candidates ~12 ms) + GPU build/probe (<0.4 ms)!
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q12(ma_context* ctx, const char* root,
                                          const char* mode0, const char* mode1,
                                          int32_t start_day, int32_t end_day,
                                          int64_t* out_counts4) {
    return api(ctx, [&] {
        if (!mode0 || !mode1 || !out_counts4) throw Error(MA_EINVAL, "invalid q12 args");
        const std::string_view m0_sv(mode0), m1_sv(mode1);

        MappedParquet ord_mp, li_mp;
        parallel::run_lanes(2, [&](unsigned lane) {
            if (lane == 0) ord_mp = open_table(root, "orders");
            else li_mp = open_table(root, "lineitem");
        });
        const int64_t li_rows = li_mp.num_rows();
        const int64_t o_rows  = ord_mp.num_rows();
        if (!li_rows || !o_rows) {
            std::memset(out_counts4, 0, 4 * sizeof(int64_t));
            return;
        }
        if (li_rows >= (1ll << 30)) throw Error(MA_ENOTSUP, "q12 row count exceeds 30-bit packed index");
        gpu::require_gpu(ctx, static_cast<uint64_t>(li_rows));

        const int o_ok_c = require_col(ord_mp, "o_orderkey", PT_INT64);
        const int o_pr_c = require_col(ord_mp, "o_orderpriority", PT_BYTE_ARRAY);
        const int l_ok_c = require_col(li_mp, "l_orderkey", PT_INT64);
        const int l_sm_c = require_col(li_mp, "l_shipmode", PT_BYTE_ARRAY);
        const int l_sd_c = require_date_i32(li_mp, "l_shipdate");
        const int l_cd_c = require_date_i32(li_mp, "l_commitdate");
        const int l_rd_c = require_date_i32(li_mp, "l_receiptdate");

        int64_t o_min = 0, o_max = 0;
        if (!read_minmax_i64(ord_mp, o_ok_c, o_min, o_max) || o_min <= 0 || o_max > (128ll << 20))
            throw Error(MA_ENOTSUP, "q12 orderkey domain outside dense bitset");

        if (end_day <= start_day || (int64_t(end_day) - int64_t(start_day)) >= 65535ll)
            throw Error(MA_ENOTSUP, "q12 date range outside uint16 offset fast path");
        const uint32_t max_ok = static_cast<uint32_t>(o_max);
        const uint64_t ocls_bytes = ((uint64_t(max_ok) >> 4) + 1ull) * 4ull;
        auto ocls_buf = gpu::scratch(ctx, ocls_bytes, Fill::unfilled);
        auto* ocls    = reinterpret_cast<uint32_t*>(mutable_data(ocls_buf.get()));
        const unsigned max_lanes = parallel::hardware_lanes();
        std::vector<std::vector<uint32_t>> lane_cands(max_lanes);

        // GPU decompresses l_orderkey (10.1 ms GPU!) overlapped with CPU:
        // - orders (zero-copy o_orderkey + o_orderpriority -> word-coalesced 2-bit ocls, 16x fewer atomics!)
        // - lineitem (l_shipmode + mapped uint16 l_receiptdate + branchless filter + RA cd/sd!)
        auto overlap_q12 = [&]() -> bool {
            parallel_zero(ocls, ocls_bytes);
            const int o_nrg = ord_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = o_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), max_lanes);
            parallel::run_lanes(lanes, [&](unsigned lane) {
                std::vector<uint8_t> rsc, dsc, psc, rsc_ok, dsc_ok, psc_ok;
                std::vector<uint8_t> rsc_cd, dsc_cd, psc_cd, rsc_sd, dsc_sd, psc_sd;
                std::vector<uint8_t> is_hi, sm_v;
                std::vector<int64_t> oks_fb;
                std::vector<uint16_t> rd_off;
                std::vector<uint32_t> step2;
                auto& out = lane_cands[lane];
                out.reserve(32768);
                RgI32RandomAccess cd_ra, sd_ra;
                for (;;) {
                    const int t = next.fetch_add(1, std::memory_order_relaxed);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < o_nrg) {
                        const int rg = t;
                        const int64_t n = ord_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (is_hi.size() < ns) is_hi.resize(ns);
                        const int64_t* oks = nullptr;
                        const bool r1 = open_rg_i64_view(ord_mp, rg, o_ok_c, oks, oks_fb, rsc_ok, dsc_ok, psc_ok);
                        const bool r2 = r1 && read_rg_mapped_str(ord_mp, rg, o_pr_c, is_hi.data(), rsc, dsc, psc,
                            [](std::string_view sv) -> uint8_t {
                                return (sv == "1-URGENT" || sv == "2-HIGH") ? 1u : 0u;
                            });
                        if (!r2) { ok = false; break; }
                        // Word-coalesced 2-bit bitset update (16X fewer atomics!).
                        uint32_t cur_w = UINT32_MAX, cur_val = 0u, cur_mask = 0u;
                        auto flush_word = [&]() -> bool {
                            if (cur_w == UINT32_MAX) return true;
                            const uint32_t prev = std::atomic_ref<uint32_t>(ocls[cur_w]).fetch_or(
                                cur_val, std::memory_order_relaxed);
                            cur_w = UINT32_MAX;
                            return (prev & cur_mask) == 0u;
                        };
                        for (int64_t i = 0; i < n; ++i) {
                            const int64_t okey = oks[i];
                            if (okey <= 0 || okey > o_max) { ok = false; break; }
                            const uint32_t u = static_cast<uint32_t>(okey);
                            const uint32_t w = u >> 4;
                            const uint32_t sh = (u & 15u) * 2u;
                            const uint32_t m = 3u << sh;
                            const uint32_t b = (is_hi[i] ? 2u : 1u) << sh;
                            if (w != cur_w) {
                                if (!flush_word()) { ok = false; break; }
                                cur_w = w; cur_val = b; cur_mask = m;
                            } else {
                                if (cur_mask & m) { ok = false; break; }
                                cur_val |= b; cur_mask |= m;
                            }
                        }
                        if (!ok.load(std::memory_order_relaxed) || !flush_word()) { ok = false; break; }
                    } else {
                        const int rg = t - o_nrg;
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (sm_v.size() < ns) sm_v.resize(ns);
                        if (rd_off.size() < ns) rd_off.resize(ns);
                        if (step2.size() < ns) step2.resize(ns);
                        const bool r1 = read_rg_mapped_str(li_mp, rg, l_sm_c, sm_v.data(), rsc, dsc, psc,
                            [m0_sv, m1_sv](std::string_view sv) -> uint8_t {
                                if (sv == m0_sv) return 1u;
                                if (sv == m1_sv) return 2u;
                                return 0u;
                            });
                        const bool r2 = r1 && read_rg_mapped_i32(li_mp, rg, l_rd_c, rd_off.data(), rsc, dsc, psc,
                            [start_day, end_day](int32_t d) -> uint16_t {
                                return (d >= start_day && d < end_day)
                                    ? static_cast<uint16_t>(d - start_day + 1) : uint16_t(0);
                            });
                        if (!r2) { ok = false; break; }
                        // Branchless candidate compaction (zero branch mispredictions on 60M rows!).
                        uint32_t m = 0;
                        const uint8_t* sm_p = sm_v.data();
                        const uint16_t* rd_p = rd_off.data();
                        uint32_t* s2_p = step2.data();
                        for (uint32_t i = 0; i < static_cast<uint32_t>(n); ++i) {
                            s2_p[m] = i;
                            m += static_cast<uint32_t>((sm_p[i] != 0u) & (rd_p[i] != 0u));
                        }
                        if (!m) continue;

                        if (!cd_ra.open(li_mp, rg, l_cd_c, rsc_cd, dsc_cd, psc_cd) ||
                            !sd_ra.open(li_mp, rg, l_sd_c, rsc_sd, dsc_sd, psc_sd)) {
                            ok = false; break;
                        }
                        const uint32_t base = static_cast<uint32_t>(li_mp.rg_offset(rg));
                        for (uint32_t k = 0; k < m; ++k) {
                            const uint32_t idx = s2_p[k];
                            const int32_t rd = start_day + static_cast<int32_t>(rd_p[idx]) - 1;
                            int32_t cd = 0;
                            if (!cd_ra.get(idx, cd)) { ok = false; break; }
                            if (cd < rd) {
                                int32_t sd = 0;
                                if (!sd_ra.get(idx, sd)) { ok = false; break; }
                                if (sd < cd) out.push_back(((base + idx) << 2) | sm_p[idx]);
                            }
                        }
                        if (!ok.load(std::memory_order_relaxed)) break;
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_cols_het(ctx, li_mp, {{l_ok_c, 8, true}}, bufs, /*gpu_pct=*/100, overlap_q12,
                           /*wide_mode=*/true, /*min_gpu_frames=*/400, /*min_gpu_bytes=*/8u << 20))
            throw Error(MA_ENOTSUP, "q12 fast scan unsupported");

        uint64_t n_cand = 0;
        for (const auto& v : lane_cands) n_cand += v.size();
        auto cand_buf = gpu::scratch(ctx, std::max<uint64_t>(n_cand, 1ull) * 4ull, Fill::unfilled);
        if (n_cand > 0) {
            auto* dst = reinterpret_cast<uint32_t*>(mutable_data(cand_buf.get()));
            uint64_t pos = 0;
            for (const auto& v : lane_cands) {
                if (!v.empty()) {
                    std::memcpy(dst + pos, v.data(), v.size() * 4);
                    pos += v.size();
                }
            }
        }
        auto cnt_buf = gpu::scratch(ctx, 4 * sizeof(uint32_t), Fill::zero);
        const MAQ12ProbeParams pp{static_cast<uint32_t>(n_cand), max_ok};
        {
            gpu::Batch batch(ctx);
            batch.dispatch("ma_q12_probe_compact", pp,
                           {gpu::bind_new(bufs[0], ctx), gpu::bind_new(cand_buf, ctx),
                            gpu::bind_new(ocls_buf, ctx), gpu::bind_new(cnt_buf, ctx)},
                           gpu::groups(std::max<uint64_t>(n_cand, 1ull), MA_GPU_THREADS));
            batch.commit_and_wait();
        }
        const auto* res = reinterpret_cast<const uint32_t*>(read(cnt_buf.get(), ctx).data);
        for (int k = 0; k < 4; ++k) out_counts4[k] = static_cast<int64_t>(res[k]);
        record_gpu(ctx, 1, 0, 0, 0);
    });
}

} // namespace ma::parquet_scan::tpch
