// Fused Parquet-to-Metal query routes for TPC-H Q07–Q12.
// Every function opens and reads its Parquet files on every call, checks what it
// assumes about schemas, values and overflow, runs on the CPU and, where that
// saves time, on the Metal GPU, and returns MA_ENOTSUP if the assumptions do not
// hold. The benchmark then runs an earlier plan.

#include "tpch_stream.hpp"
#include "../kernels/tpch_fused.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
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
// Q07: Revenue from trade between two nations, by direction and year.
// The lanes mark the customers and suppliers of both nations and pack year and discount of each line.
// The GPU stores the customer's nation of each order in a dense table and adds up the lines.
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q07(ma_context* ctx, const char* root,
                                          const char* nation1, const char* nation2,
                                          int32_t start_day, int32_t mid_day, int32_t end_day,
                                          int32_t year0, int32_t year1,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (!nation1 || !nation2) throw Error(MA_EINVAL, "null q07 nation");
        const std::string_view n1_sv(nation1), n2_sv(nation2);
        // The kernel tells the two directions apart by their nations, and skips trade within one.
        if (n1_sv == n2_sv) throw Error(MA_ENOTSUP, "q07 needs two different nations");
        AllNations nat;
        MappedParquet cust_mp, supp_mp, ord_mp, li_mp;
        parallel::run_lanes(3, [&](unsigned lane) {
            if (lane == 0) li_mp = open_table(root, "lineitem");
            else if (lane == 1) {
                ord_mp = open_table(root, "orders");
                supp_mp = open_table(root, "supplier");
            } else {
                nat = load_all_nations(root);
                cust_mp = open_table(root, "customer");
            }
        });
        std::vector<uint8_t> nk_code(static_cast<size_t>(nat.max_nk) + 1u, 0u);
        for (int64_t k = 0; k <= nat.max_nk; ++k) {
            if (!nat.present[k]) continue;
            if (nat.names[k] == n1_sv) nk_code[k] = 1u;
            else if (nat.names[k] == n2_sv) nk_code[k] = 2u;
        }

        const int64_t li_rows = li_mp.num_rows();
        const int64_t o_rows  = ord_mp.num_rows();
        if (!li_rows || !o_rows || !cust_mp.num_rows() || !supp_mp.num_rows())
            throw Error(MA_ENOTSUP, "empty table in q07");
        gpu::require_gpu(ctx, static_cast<uint64_t>(std::max(li_rows, o_rows)));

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

        int64_t c_min = 0, c_max = 0, s_min = 0, s_max = 0;
        if (!read_minmax_i64(cust_mp, c_ck_c, c_min, c_max) || c_min <= 0 || c_max > (64ll << 20) ||
            !read_minmax_i64(supp_mp, s_sk_c, s_min, s_max) || s_min <= 0 || s_max > (16ll << 20))
            throw Error(MA_ENOTSUP, "q07 key domain outside dense fast path");

        const auto order_keys = order_key_range(ord_mp, o_ok_c);
        const uint32_t max_sk = static_cast<uint32_t>(s_max);
        auto order_class_buf = gpu::scratch(ctx, order_class_bytes(order_keys), Fill::unfilled);
        auto supp_nat_buf  = gpu::scratch(ctx, uint64_t(max_sk) + 1ull, Fill::unfilled);
        auto cust_nat_buf  = gpu::scratch(ctx, static_cast<uint64_t>(c_max) + 1ull, Fill::unfilled);
        auto l_pack_buf    = gpu::scratch(ctx, static_cast<uint64_t>(li_rows), Fill::unfilled);
        auto* supp_nat  = mutable_data(supp_nat_buf.get());
        auto* cust_nat  = mutable_data(cust_nat_buf.get());
        auto* l_pack    = mutable_data(l_pack_buf.get());

        auto overlap_q07 = [&](het::DecodeWave& wave) -> bool {
            wave.zero(mutable_data(order_class_buf.get()), order_class_bytes(order_keys));
            std::memset(supp_nat, 0, uint64_t(max_sk) + 1ull);
            std::memset(cust_nat, 0, static_cast<uint64_t>(c_max) + 1ull);

            const int c_nrg = cust_mp.num_row_groups();
            const int s_nrg = supp_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = c_nrg + s_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            wave.run(lanes, [&](unsigned) {
                RowGroupPages pages;
                std::vector<uint8_t> year_bits, disc_f;
                std::vector<int64_t> ks, nks;
                for (;;) {
                    const int t = wave.next(next, tot, tot - l_nrg);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < c_nrg) {
                        const int rg = cust_mp.nth(t);
                        const int64_t n = cust_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (ks.size() < ns) ks.resize(ns);
                        if (nks.size() < ns) nks.resize(ns);
                        pages.load(cust_mp, rg, {c_ck_c, c_nk_c});
                        if (!read_rg_i64(cust_mp, rg, c_ck_c, ks.data(), pages) ||
                            !read_rg_int(cust_mp, rg, c_nk_c, nks.data(), pages)) {
                            ok = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            const int64_t ck = ks[i], nk = nks[i];
                            if (ck <= 0 || ck > c_max) { ok = false; break; }
                            if (nk < 0 || nk > nat.max_nk || !nk_code[nk]) continue;
                            if (!set_once(cust_nat[ck], nk_code[nk])) { ok = false; break; }
                        }
                    } else if (t < c_nrg + s_nrg) {
                        const int rg = supp_mp.nth(t - c_nrg);
                        const int64_t n = supp_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (ks.size() < ns) ks.resize(ns);
                        if (nks.size() < ns) nks.resize(ns);
                        pages.load(supp_mp, rg, {s_sk_c, s_nk_c});
                        if (!read_rg_i64(supp_mp, rg, s_sk_c, ks.data(), pages) ||
                            !read_rg_int(supp_mp, rg, s_nk_c, nks.data(), pages)) {
                            ok = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            const int64_t sk = ks[i], nk = nks[i];
                            if (sk <= 0 || sk > s_max) { ok = false; break; }
                            if (nk < 0 || nk > nat.max_nk || !nk_code[nk]) continue;
                            if (!set_once(supp_nat[sk], nk_code[nk])) { ok = false; break; }
                        }
                    } else {
                        const int rg = li_mp.nth(t - c_nrg - s_nrg);
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (year_bits.size() < ns) year_bits.resize(ns);
                        if (disc_f.size() < ns) disc_f.resize(ns);
                        pages.load(li_mp, rg, {l_sd_c, l_disc_c});
                        uint8_t* const dst = l_pack + li_mp.rg_offset(rg);
                        // The factor takes seven bits, the second year sets the eighth.
                        if (!read_rg_mapped_i32(li_mp, rg, l_sd_c, year_bits.data(), pages,
                                [=](int32_t d) -> uint8_t {
                                    if (d < start_day || d >= end_day) return 0u;
                                    return d < mid_day ? 0x7f : 0xff;
                                }) ||
                            !read_rg_mapped_i64(li_mp, rg, l_disc_c, disc_f.data(), pages,
                                [](int64_t v, bool&) { return v >= 0 && v < 100 ? uint8_t(100 - v) : uint8_t(0); })) {
                            ok = false; break;
                        }
                        uint8_t bad = 0;
                        const uint8_t *year = year_bits.data(), *factor = disc_f.data();
                        for (int64_t i = 0; i < n; ++i) {
                            bad |= year[i] & mask_if(factor[i] == 0);
                            dst[i] = year[i] & (factor[i] | 0x80);
                        }
                        if (bad) { ok = false; break; }
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_columns(ctx, {{&li_mp, l_sk_c}, {&li_mp, l_prc_c}, {&ord_mp, o_ck_c}, {&li_mp, l_ok_c}, {&ord_mp, o_ok_c}}, bufs,
                          /*other_us=*/11.9 * row_group_units(li_mp), overlap_q07))
            throw Error(MA_ENOTSUP, "q07 fast scan unsupported");

        const uint64_t groups = gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * MA_TPCH_ROUNDS);
        auto parts_buf = gpu::scratch(ctx, groups * 4ull * sizeof(uint64_t), Fill::unfilled);
        auto err_buf   = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        const MAQ07Params params{order_keys, static_cast<uint32_t>(li_rows), max_sk};
        {
            gpu::Batch batch(ctx);
            encode_order_classes(batch, ctx, order_keys, o_rows, bufs[4], nullptr, bufs[2].get(),
                                 cust_nat_buf.get(), static_cast<uint32_t>(c_max), order_class_buf, err_buf);
            batch.dispatch("ma_q07_join_agg", params,
                           {gpu::bind_new(bufs[3], ctx), gpu::bind_new(bufs[0], ctx),
                            gpu::bind_new(bufs[1], ctx), gpu::bind_new(l_pack_buf, ctx),
                            gpu::bind_new(order_class_buf, ctx), gpu::bind_new(supp_nat_buf, ctx),
                            gpu::bind_new(parts_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           groups);
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q07 GPU data outside bounds");
        record_gpu(ctx, 2, 0, 0, 0);

        const auto sums = add_parts<4>(parts_buf, ctx, groups, 4);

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
// Q08: The share of one nation's suppliers in a region's market for one type of part, in two years.
// The lanes mark parts, customers and suppliers by key. The GPU stores the year of each order from the
// region in a dense table and adds up the lines.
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
        RegionNations rn;
        AllNations all_nat;
        MappedParquet part_mp, cust_mp, supp_mp, ord_mp, li_mp;
        parallel::run_lanes(3, [&](unsigned lane) {
            if (lane == 0) li_mp = open_table(root, "lineitem");
            else if (lane == 1) {
                ord_mp = open_table(root, "orders");
                part_mp = open_table(root, "part");
                supp_mp = open_table(root, "supplier");
            } else {
                rn = load_region_nations(root, region_name);
                all_nat = load_all_nations(root);
                cust_mp = open_table(root, "customer");
            }
        });
        // By nation key. Several nations may have the wanted name.
        std::vector<uint8_t> nk_cls(static_cast<size_t>(all_nat.max_nk) + 1u, 0u);
        for (int64_t k = 0; k <= all_nat.max_nk; ++k) {
            if (all_nat.present[k]) nk_cls[k] = all_nat.names[k] == tgt_sv ? 2u : 1u;
        }

        const int64_t li_rows = li_mp.num_rows();
        const int64_t o_rows  = ord_mp.num_rows();
        if (!li_rows || !o_rows || !part_mp.num_rows() || !cust_mp.num_rows() || !supp_mp.num_rows())
            throw Error(MA_ENOTSUP, "empty table in q08");
        gpu::require_gpu(ctx, static_cast<uint64_t>(std::max(li_rows, o_rows)));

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

        int64_t p_min = 0, p_max = 0, c_min = 0, c_max = 0, s_min = 0, s_max = 0;
        if (!read_minmax_i64(part_mp, p_pk_c, p_min, p_max) || p_min <= 0 || p_max > (32ll << 20) ||
            !read_minmax_i64(cust_mp, c_ck_c, c_min, c_max) || c_min <= 0 || c_max > (64ll << 20) ||
            !read_minmax_i64(supp_mp, s_sk_c, s_min, s_max) || s_min <= 0 || s_max > (16ll << 20))
            throw Error(MA_ENOTSUP, "q08 key domain outside dense fast path");

        const uint32_t max_pk = static_cast<uint32_t>(p_max);
        const uint32_t max_sk = static_cast<uint32_t>(s_max);
        const auto order_keys = order_key_range(ord_mp, o_ok_c);
        const uint64_t pbits_bytes = ((uint64_t(max_pk) >> 5) + 1ull) * 4ull;
        const uint64_t scls_bytes  = uint64_t(max_sk) + 1ull;

        auto part_bits_buf = gpu::scratch(ctx, pbits_bytes, Fill::unfilled);
        auto supp_cls_buf  = gpu::scratch(ctx, scls_bytes, Fill::unfilled);
        auto cust_amer_buf = gpu::scratch(ctx, static_cast<uint64_t>(c_max) + 1ull, Fill::unfilled);
        auto o_year_buf    = gpu::scratch(ctx, static_cast<uint64_t>(o_rows), Fill::unfilled);
        auto order_class_buf = gpu::scratch(ctx, order_class_bytes(order_keys), Fill::unfilled);
        auto l_factor_buf  = gpu::scratch(ctx, static_cast<uint64_t>(li_rows), Fill::unfilled);
        auto* part_bits = reinterpret_cast<uint32_t*>(mutable_data(part_bits_buf.get()));
        auto* supp_cls  = mutable_data(supp_cls_buf.get());
        auto* cust_amer = mutable_data(cust_amer_buf.get());
        auto* o_year    = mutable_data(o_year_buf.get());
        auto* l_factor  = mutable_data(l_factor_buf.get());

        auto overlap_q08 = [&](het::DecodeWave& wave) -> bool {
            std::memset(part_bits, 0, pbits_bytes);
            std::memset(supp_cls, 0, scls_bytes);
            std::memset(cust_amer, 0, static_cast<uint64_t>(c_max) + 1ull);
            wave.zero(mutable_data(order_class_buf.get()), order_class_bytes(order_keys));

            const int p_nrg = part_mp.num_row_groups();
            const int c_nrg = cust_mp.num_row_groups();
            const int s_nrg = supp_mp.num_row_groups();
            const int o_nrg = ord_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = p_nrg + c_nrg + s_nrg + o_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            wave.run(lanes, [&](unsigned) {
                RowGroupPages pages;
                std::vector<uint8_t> match;
                std::vector<int64_t> ks, nks;
                for (;;) {
                    const int t = wave.next(next, tot, tot - l_nrg);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < p_nrg) {
                        const int rg = part_mp.nth(t);
                        const int64_t n = part_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (ks.size() < ns) ks.resize(ns);
                        if (match.size() < ns) match.resize(ns);
                        pages.load(part_mp, rg, {p_pk_c, p_tp_c});
                        if (!read_rg_i64(part_mp, rg, p_pk_c, ks.data(), pages) ||
                            !read_rg_mapped_str(part_mp, rg, p_tp_c, match.data(), pages,
                                [ptype_sv](std::string_view sv) -> uint8_t { return sv == ptype_sv ? 1u : 0u; })) {
                            ok = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            if (!match[i]) continue;
                            const int64_t pk = ks[i];
                            if (pk <= 0 || pk > p_max || !set_bit_once(part_bits, static_cast<uint64_t>(pk))) {
                                ok = false; break;
                            }
                        }
                    } else if (t < p_nrg + c_nrg) {
                        const int rg = cust_mp.nth(t - p_nrg);
                        const int64_t n = cust_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (ks.size() < ns) ks.resize(ns);
                        if (nks.size() < ns) nks.resize(ns);
                        pages.load(cust_mp, rg, {c_ck_c, c_nk_c});
                        if (!read_rg_i64(cust_mp, rg, c_ck_c, ks.data(), pages) ||
                            !read_rg_int(cust_mp, rg, c_nk_c, nks.data(), pages)) {
                            ok = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            const int64_t ck = ks[i], nk = nks[i];
                            if (ck <= 0 || ck > c_max) { ok = false; break; }
                            if (nk < 0 || nk > rn.max_nationkey || !rn.nation_code[nk]) continue;
                            if (!set_once(cust_amer[ck], 1u)) { ok = false; break; }
                        }
                    } else if (t < p_nrg + c_nrg + s_nrg) {
                        const int rg = supp_mp.nth(t - p_nrg - c_nrg);
                        const int64_t n = supp_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (ks.size() < ns) ks.resize(ns);
                        if (nks.size() < ns) nks.resize(ns);
                        pages.load(supp_mp, rg, {s_sk_c, s_nk_c});
                        if (!read_rg_i64(supp_mp, rg, s_sk_c, ks.data(), pages) ||
                            !read_rg_int(supp_mp, rg, s_nk_c, nks.data(), pages)) {
                            ok = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            const int64_t sk = ks[i], nk = nks[i];
                            if (sk <= 0 || sk > s_max) { ok = false; break; }
                            if (nk < 0 || nk > all_nat.max_nk || !nk_cls[nk]) continue;
                            if (!set_once(supp_cls[sk], nk_cls[nk])) { ok = false; break; }
                        }
                    } else if (t < p_nrg + c_nrg + s_nrg + o_nrg) {
                        const int rg = ord_mp.nth(t - p_nrg - c_nrg - s_nrg);
                        const int64_t n = ord_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        if (!read_rg_mapped_i32(ord_mp, rg, o_dt_c, o_year + ord_mp.rg_offset(rg),
                                pages, [start_day, mid_day, end_day](int32_t d) -> uint8_t {
                                    if (d < start_day || d >= end_day) return 0u;
                                    return d < mid_day ? 1u : 2u;
                                })) {
                            ok = false; break;
                        }
                    } else {
                        const int rg = li_mp.nth(t - p_nrg - c_nrg - s_nrg - o_nrg);
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        if (!read_rg_mapped_i64(li_mp, rg, l_disc_c, l_factor + li_mp.rg_offset(rg),
                                pages, [](int64_t v, bool& valid) -> uint8_t {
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
        if (!load_columns(ctx, {{&li_mp, l_pk_c}, {&li_mp, l_sk_c}, {&li_mp, l_prc_c}, {&ord_mp, o_ck_c}, {&li_mp, l_ok_c}, {&ord_mp, o_ok_c}}, bufs,
                          /*other_us=*/9.9 * row_group_units(li_mp), overlap_q08))
            throw Error(MA_ENOTSUP, "q08 fast scan unsupported");

        const uint64_t groups = gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * MA_TPCH_ROUNDS);
        auto parts_buf = gpu::scratch(ctx, groups * 4ull * sizeof(uint64_t), Fill::unfilled);
        auto err_buf   = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        const MAQ08Params params{order_keys, static_cast<uint32_t>(li_rows), max_pk, max_sk, 0u};
        {
            gpu::Batch batch(ctx);
            encode_order_classes(batch, ctx, order_keys, o_rows, bufs[5], o_year_buf.get(), bufs[3].get(),
                                 cust_amer_buf.get(), static_cast<uint32_t>(c_max), order_class_buf, err_buf);
            batch.dispatch("ma_q08_join_agg", params,
                           {gpu::bind_new(bufs[0], ctx), gpu::bind_new(bufs[1], ctx),
                            gpu::bind_new(bufs[4], ctx), gpu::bind_new(bufs[2], ctx),
                            gpu::bind_new(l_factor_buf, ctx), gpu::bind_new(part_bits_buf, ctx),
                            gpu::bind_new(supp_cls_buf, ctx), gpu::bind_new(order_class_buf, ctx),
                            gpu::bind_new(parts_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           groups);
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q08 GPU data outside bounds");
        record_gpu(ctx, 2, 0, 0, 0);

        const auto sums = add_parts<4>(parts_buf, ctx, groups, 4);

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
// Q09: Profit on the parts with a word in their names, by the supplier's nation and year.
// The lanes mark the parts and pack quantity and discount of each line. The GPU stores the years of the
// orders and the suppliers of the wanted parts in dense tables and adds up the lines.
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q09(ma_context* ctx, const char* root,
                                          const char* color_substr,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (!color_substr || !color_substr[0]) throw Error(MA_EINVAL, "invalid q09 color");
        const std::string_view color_sv(color_substr);
        constexpr int32_t kBaseYear = 1990;
        constexpr uint32_t kNumYears = MA_Q09_MAX_YEARS; // 1990..2004

        AllNations nat;
        MappedParquet part_mp, ps_mp, supp_mp, ord_mp, li_mp;
        parallel::run_lanes(3, [&](unsigned lane) {
            if (lane == 0) li_mp = open_table(root, "lineitem");
            else if (lane == 1) {
                ord_mp = open_table(root, "orders");
                supp_mp = open_table(root, "supplier");
            } else {
                nat = load_all_nations(root);
                ps_mp = open_table(root, "partsupp");
                part_mp = open_table(root, "part");
            }
        });
        if (nat.max_nk >= static_cast<int64_t>(MA_Q09_MAX_NATIONS))
            throw Error(MA_ENOTSUP, "q09 nation count exceeds 32");
        const uint32_t num_nations = static_cast<uint32_t>(nat.max_nk + 1);
        const int64_t li_rows = li_mp.num_rows();
        const int64_t ps_rows = ps_mp.num_rows();
        const int64_t o_rows  = ord_mp.num_rows();
        if (!li_rows || !ps_rows || !o_rows || !part_mp.num_rows() || !supp_mp.num_rows())
            throw Error(MA_ENOTSUP, "empty table in q09");
        gpu::require_gpu(ctx, static_cast<uint64_t>(std::max({li_rows, o_rows, ps_rows})));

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

        int64_t p_min = 0, p_max = 0, s_min = 0, s_max = 0;
        if (!read_minmax_i64(part_mp, p_pk_c, p_min, p_max) || p_min <= 0 || p_max > (32ll << 20) ||
            !read_minmax_i64(supp_mp, s_sk_c, s_min, s_max) || s_min <= 0 || s_max > (16ll << 20))
            throw Error(MA_ENOTSUP, "q09 key domain outside dense fast path");

        const uint32_t max_pk = static_cast<uint32_t>(p_max);
        const uint32_t max_sk = static_cast<uint32_t>(s_max);
        const auto order_keys = order_key_range(ord_mp, o_ok_c);

        const uint64_t part_words = (uint64_t(max_pk) >> 5) + 1ull;
        auto part_bits_buf  = gpu::scratch(ctx, part_words * 4ull, Fill::unfilled);
        auto part_ranks_buf = gpu::scratch(ctx, part_words * 4ull, Fill::unfilled);
        auto supp_nat_buf = gpu::scratch(ctx, uint64_t(max_sk) + 1ull, Fill::unfilled);
        auto o_year_buf   = gpu::scratch(ctx, static_cast<uint64_t>(o_rows), Fill::unfilled);
        auto order_class_buf = gpu::scratch(ctx, order_class_bytes(order_keys), Fill::unfilled);
        auto l_pack_buf   = gpu::scratch(ctx, static_cast<uint64_t>(li_rows) * 2ull, Fill::unfilled);
        auto* part_bits  = reinterpret_cast<uint32_t*>(mutable_data(part_bits_buf.get()));
        auto* part_ranks = reinterpret_cast<uint32_t*>(mutable_data(part_ranks_buf.get()));
        auto* supp_nat = mutable_data(supp_nat_buf.get());
        auto* o_year   = mutable_data(o_year_buf.get());
        auto* l_pack   = reinterpret_cast<uint16_t*>(mutable_data(l_pack_buf.get()));

        auto overlap_q09 = [&](het::DecodeWave& wave) -> bool {
            std::memset(part_bits, 0, part_words * 4ull);
            std::memset(supp_nat, 0, uint64_t(max_sk) + 1ull);
            wave.zero(mutable_data(order_class_buf.get()), order_class_bytes(order_keys));

            const int p_nrg = part_mp.num_row_groups();
            const int s_nrg = supp_mp.num_row_groups();
            const int o_nrg = ord_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = p_nrg + s_nrg + o_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            wave.run(lanes, [&](unsigned) {
                RowGroupPages pages;
                std::vector<uint8_t> match, disc_f, qty_v;
                std::vector<int64_t> ks, nks;
                for (;;) {
                    const int t = wave.next(next, tot, tot - l_nrg);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < p_nrg) {
                        const int rg = part_mp.nth(t);
                        const int64_t n = part_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (ks.size() < ns) ks.resize(ns);
                        if (match.size() < ns) match.resize(ns);
                        pages.load(part_mp, rg, {p_pk_c, p_nm_c});
                        if (!read_rg_i64(part_mp, rg, p_pk_c, ks.data(), pages) ||
                            !read_rg_mapped_str(part_mp, rg, p_nm_c, match.data(), pages,
                                [color_sv](std::string_view sv) -> uint8_t {
                                    return sv.find(color_sv) != std::string_view::npos ? 1u : 0u;
                                })) {
                            ok = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            if (!match[i]) continue;
                            const int64_t pk = ks[i];
                            if (pk <= 0 || pk > p_max || !set_bit_once(part_bits, static_cast<uint64_t>(pk))) {
                                ok = false; break;
                            }
                        }
                    } else if (t < p_nrg + s_nrg) {
                        const int rg = supp_mp.nth(t - p_nrg);
                        const int64_t n = supp_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (ks.size() < ns) ks.resize(ns);
                        if (nks.size() < ns) nks.resize(ns);
                        pages.load(supp_mp, rg, {s_sk_c, s_nk_c});
                        if (!read_rg_i64(supp_mp, rg, s_sk_c, ks.data(), pages) ||
                            !read_rg_int(supp_mp, rg, s_nk_c, nks.data(), pages)) {
                            ok = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            const int64_t sk = ks[i], nk = nks[i];
                            if (sk <= 0 || sk > s_max) { ok = false; break; }
                            if (nk < 0 || nk > nat.max_nk || !nat.present[nk]) continue;
                            if (!set_once(supp_nat[sk], static_cast<uint8_t>(nk + 1))) { ok = false; break; }
                        }
                    } else if (t < p_nrg + s_nrg + o_nrg) {
                        const int rg = ord_mp.nth(t - p_nrg - s_nrg);
                        const int64_t n = ord_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        bool y_ok = true;
                        if (!read_rg_mapped_i32(ord_mp, rg, o_dt_c, o_year + ord_mp.rg_offset(rg),
                                pages, [&y_ok](int32_t d) -> uint8_t {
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
                        const int rg = li_mp.nth(t - p_nrg - s_nrg - o_nrg);
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (disc_f.size() < ns) disc_f.resize(ns);
                        if (qty_v.size() < ns) qty_v.resize(ns);
                        pages.load(li_mp, rg, {l_disc_c, l_qty_c});
                        const bool r1 = read_rg_mapped_i64(li_mp, rg, l_disc_c, disc_f.data(), pages,
                            [](int64_t v, bool& valid) -> uint8_t {
                                if (v < 0 || v > 100) { valid = false; return 0u; }
                                return static_cast<uint8_t>(100 - v);
                            });
                        const bool r2 = r1 && read_rg_mapped_i64(li_mp, rg, l_qty_c, qty_v.data(), pages,
                            [](int64_t v, bool& valid) -> uint8_t {
                                if (v < 0 || (v % 100) != 0 || (v / 100) > 255) { valid = false; return 0u; }
                                return static_cast<uint8_t>(v / 100);
                            });
                        if (!r2) { ok = false; break; }
                        uint16_t* const dst = l_pack + li_mp.rg_offset(rg);
                        const uint8_t *qty = qty_v.data(), *factor = disc_f.data();
                        for (int64_t i = 0; i < n; ++i) dst[i] = uint16_t(qty[i] << 8 | factor[i]);
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_columns(ctx, {{&li_mp, l_pk_c}, {&li_mp, l_sk_c}, {&li_mp, l_prc_c}, {&ps_mp, ps_cst_c}, {&li_mp, l_ok_c}, {&ord_mp, o_ok_c}, {&ps_mp, ps_pk_c}, {&ps_mp, ps_sk_c}}, bufs,
                          /*other_us=*/13.1 * row_group_units(li_mp), overlap_q09))
            throw Error(MA_ENOTSUP, "q09 fast scan unsupported");

        uint32_t num_parts = 0;
        for (uint64_t w = 0; w < part_words; ++w) {
            part_ranks[w] = num_parts;
            num_parts += static_cast<uint32_t>(std::popcount(part_bits[w]));
        }
        if (!num_parts) {
            export_batch(
                {arrow::field("nation", arrow::utf8()), arrow::field("o_year", arrow::int64()),
                 arrow::field("sum_profit", arrow::int64())},
                {make_str_array({}), make_i64_array({}), make_i64_array({})},
                0, out_schema, out_array);
            return;
        }

        const uint64_t bin_words = uint64_t(num_nations) * kNumYears * MA_Q09_BIN_WORDS;
        auto part_count_buf = gpu::scratch(ctx, uint64_t(num_parts) * 4ull, Fill::zero);
        auto part_supp_buf  = gpu::scratch(ctx, uint64_t(num_parts) * MA_Q09_MAX_SUPP_PER_PART * 8ull, Fill::unfilled);
        auto bins_buf       = gpu::scratch(ctx, bin_words * 4ull, Fill::zero);
        auto err_buf        = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);

        const MAQ09BuildParams bp{static_cast<uint32_t>(ps_rows), max_pk, max_sk, 0u};
        const MAQ09JoinParams jp{order_keys, static_cast<uint32_t>(li_rows), max_pk, max_sk, num_nations, kNumYears, 0u};
        {
            gpu::Batch batch(ctx);
            encode_order_classes(batch, ctx, order_keys, o_rows, bufs[5], o_year_buf.get(), nullptr, nullptr, 0u,
                                 order_class_buf, err_buf);
            batch.dispatch("ma_q09_build_green_ps", bp,
                           {gpu::bind_new(bufs[6], ctx), gpu::bind_new(bufs[7], ctx),
                            gpu::bind_new(bufs[3], ctx), gpu::bind_new(part_bits_buf, ctx),
                            gpu::bind_new(part_ranks_buf, ctx), gpu::bind_new(part_count_buf, ctx),
                            gpu::bind_new(part_supp_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(ps_rows), MA_GPU_THREADS * MA_TPCH_ROUNDS));
            batch.dispatch("ma_q09_join_agg", jp,
                           {gpu::bind_new(bufs[0], ctx), gpu::bind_new(bufs[1], ctx),
                            gpu::bind_new(bufs[4], ctx), gpu::bind_new(bufs[2], ctx),
                            gpu::bind_new(l_pack_buf, ctx), gpu::bind_new(part_bits_buf, ctx),
                            gpu::bind_new(part_ranks_buf, ctx), gpu::bind_new(part_count_buf, ctx),
                            gpu::bind_new(part_supp_buf, ctx), gpu::bind_new(supp_nat_buf, ctx),
                            gpu::bind_new(order_class_buf, ctx), gpu::bind_new(bins_buf, ctx),
                            gpu::bind_new(err_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * MA_TPCH_ROUNDS));
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q09 GPU data outside bounds or >8 suppliers/part");
        record_gpu(ctx, 3, 0, 0, 0);

        const auto* bins = reinterpret_cast<const uint32_t*>(read(bins_buf.get(), ctx).data);
        auto wide = [](const uint32_t* words) { return uint64_t(words[0]) | (uint64_t(words[1]) << 32); };

        struct Row9 { std::string nation; int64_t year; int64_t profit; };
        std::vector<Row9> rows_out;
        for (uint32_t nk = 0; nk < num_nations; ++nk) {
            if (!nat.present[nk]) continue;
            for (uint32_t y = 0; y < kNumYears; ++y) {
                const uint32_t* bin = bins + (nk * kNumYears + y) * MA_Q09_BIN_WORDS;
                if (!bin[4]) continue;
                const __int128 prof = static_cast<__int128>(wide(bin)) - wide(bin + 2);
                if (prof < INT64_MIN || prof > INT64_MAX) throw Error(MA_EOVERFLOW, "q09 profit overflow");
                rows_out.push_back({nat.names[nk], static_cast<int64_t>(kBaseYear + y), static_cast<int64_t>(prof)});
            }
        }
        std::sort(rows_out.begin(), rows_out.end(), [](const Row9& a, const Row9& b) {
            if (a.nation != b.nation) return a.nation < b.nation;
            return a.year > b.year;
        });
        if (std::adjacent_find(rows_out.begin(), rows_out.end(), [](const Row9& a, const Row9& b) {
                return a.nation == b.nation && a.year == b.year;
            }) != rows_out.end())
            throw Error(MA_ENOTSUP, "q09 two nations with one name");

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
// Q10: The twenty customers who returned the most, by lost revenue.
// The lanes read the dates of the orders and turn return flags and discounts into a factor for each
// line. The GPU puts the wanted orders into a hash table and adds up the lines by customer. Only the
// row groups of the winners are read for the rest of their columns.
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q10(ma_context* ctx, const char* root,
                                          int32_t start_day, int32_t end_day,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        AllNations nat;
        MappedParquet cust_mp, ord_mp, li_mp;
        parallel::run_lanes(3, [&](unsigned lane) {
            if (lane == 0) li_mp = open_table(root, "lineitem");
            else if (lane == 1) ord_mp = open_table(root, "orders");
            else {
                nat = load_all_nations(root);
                cust_mp = open_table(root, "customer");
            }
        });
        const int64_t li_rows = li_mp.num_rows();
        const int64_t o_rows  = ord_mp.num_rows();
        if (!li_rows || !o_rows || !cust_mp.num_rows())
            throw Error(MA_ENOTSUP, "empty table in q10");
        gpu::require_gpu(ctx, static_cast<uint64_t>(std::max(li_rows, o_rows)));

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

        auto overlap_q10 = [&](het::DecodeWave& wave) -> bool {
            const int o_nrg = ord_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = o_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            wave.run(lanes, [&](unsigned) {
                RowGroupPages pages;
                std::vector<uint8_t> is_r, disc_f;
                for (;;) {
                    const int t = wave.next(next, tot, tot - l_nrg);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < o_nrg) {
                        const int rg = ord_mp.nth(t);
                        if (!read_rg_i32(ord_mp, rg, o_dt_c, o_dt_all + ord_mp.rg_offset(rg), pages)) {
                            ok = false; break;
                        }
                    } else {
                        const int rg = li_mp.nth(t - o_nrg);
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (is_r.size() < ns) is_r.resize(ns);
                        if (disc_f.size() < ns) disc_f.resize(ns);
                        pages.load(li_mp, rg, {l_rf_c, l_disc_c});
                        // A 100% discount has a valid factor of zero, so 255 marks the rows to skip.
                        if (!read_rg_mapped_str(li_mp, rg, l_rf_c, is_r.data(), pages,
                                [](std::string_view sv) { return mask_if(sv == "R"); }) ||
                            !read_rg_mapped_i64(li_mp, rg, l_disc_c, disc_f.data(), pages,
                                [](int64_t v, bool&) { return v >= 0 && v <= 100 ? uint8_t(100 - v) : uint8_t(255); }) ||
                            !select_values(is_r.data(), disc_f.data(), n, 255, 255, l_factor + li_mp.rg_offset(rg))) {
                            ok = false; break;
                        }
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_columns(ctx, {{&li_mp, l_prc_c}, {&ord_mp, o_ck_c}, {&li_mp, l_ok_c}, {&ord_mp, o_ok_c}}, bufs,
                          /*other_us=*/8.4 * row_group_units(li_mp), overlap_q10))
            throw Error(MA_ENOTSUP, "q10 fast scan unsupported");

        // About a twenty-fifth of all orders qualify. If many more do, the kernel finds no slot within its
        // probes and the plan declines.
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
        auto blocks_buf  = gpu::scratch(ctx, top_block_bytes(uint64_t(max_ck) + 1u), Fill::unfilled);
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
            encode_top_blocks(batch, ctx, max_ck + 1u, rev_lo_buf, rev_hi_buf, zero_hits_buf, blocks_buf);
            const auto work = batch.commit_overlapped();
            // The revenue of a customer with two rows would count for each of them.
            if (!distinct_keys(cust_mp, c_ck_c, max_ck)) throw Error(MA_ENOTSUP, "q10 customer keys not distinct");
            work->wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q10 GPU HT or overflow error");
        record_gpu(ctx, 3, 0, 0, 0);

        const auto* rlo = reinterpret_cast<const uint32_t*>(read(rev_lo_buf.get(), ctx).data);
        const auto* rhi = reinterpret_cast<const uint32_t*>(read(rev_hi_buf.get(), ctx).data);
        const auto* zero_hits = reinterpret_cast<const uint32_t*>(read(zero_hits_buf.get(), ctx).data);
        struct TopC { uint64_t rev; uint32_t ck; };
        auto better = [](const TopC& a, const TopC& b) {
            return a.rev != b.rev ? a.rev > b.rev : a.ck < b.ck;
        };
        const std::vector<TopC> winners = top_rows<TopC>(blocks_buf, ctx, max_ck + 1u, 20, [&](uint32_t ck, TopC& row) {
            row = {uint64_t(rlo[ck]) | (uint64_t(rhi[ck]) << 32), ck};
            return row.rev || (zero_hits[ck >> 5] & (1u << (ck & 31u)));
        }, better);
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

        // Only the row groups whose key range holds a winner are read. In a group with one row per key
        // of its range, a winner's row should be at key - min, so its strings can be fetched along with
        // the keys that prove it.
        auto may_hold = [&](const ChunkMeta& keys, int64_t ck) {
            return !keys.has_i64_minmax || (ck >= keys.min_i64 && ck <= keys.max_i64);
        };
        std::vector<uint8_t> wanted(static_cast<size_t>(cust_mp.stored_groups()), 0u);
        std::vector<int64_t> row_ids(out_n, -1);
        std::vector<uint8_t> candidates(out_n, 0u);
        for (int group = 0; group < cust_mp.stored_groups(); ++group) {
            const int64_t n = cust_mp.stored_group(group).num_rows, first = cust_mp.first_row({group, 0, n});
            const ChunkMeta& keys = cust_mp.stored_group(group).columns[c_ck_c];
            const bool dense = keys.has_i64_minmax && keys.min_i64 > 0 && keys.max_i64 - keys.min_i64 == n - 1;
            for (size_t i = 0; i < out_n; ++i) {
                const int64_t ck = static_cast<int64_t>(winners[i].ck);
                if (!may_hold(keys, ck)) continue;
                wanted[static_cast<size_t>(group)] = 1u;
                row_ids[i] = dense && !candidates[i] ? first + (ck - keys.min_i64) : -1;
                candidates[i] = 1u;
            }
        }
        std::vector<int> groups;
        for (int task = 0; task < cust_mp.num_row_groups(); ++task) {
            const int rg = cust_mp.nth(task);
            if (wanted[static_cast<size_t>(cust_mp.range(rg).group)] && cust_mp.row_group(rg).num_rows) groups.push_back(rg);
        }
        std::vector<int64_t> out_bal(out_n, 0), found(out_n, -1);
        std::vector<std::string> out_nname(out_n);
        auto look_up = [&](size_t task, RowGroupPages& pages) {
            const int rg = groups[task];
            const size_t n = static_cast<size_t>(cust_mp.row_group(rg).num_rows);
            std::vector<int64_t> keys(n), balances, nations;
            pages.load(cust_mp, rg, {c_ck_c, c_bal_c, c_nk_c});
            if (!read_rg_i64(cust_mp, rg, c_ck_c, keys.data(), pages)) return false;
            for (size_t i = 0; i < out_n; ++i) {
                const int64_t ck = static_cast<int64_t>(winners[i].ck);
                if (!may_hold(cust_mp.row_group(rg).columns[c_ck_c], ck)) continue;
                int64_t at = -1;
                for (size_t r = 0; r < n; ++r) at = keys[r] == ck ? static_cast<int64_t>(r) : at;
                if (at < 0) continue;
                if (balances.empty()) {
                    balances.resize(n);
                    nations.resize(n);
                    if (!read_rg_i64(cust_mp, rg, c_bal_c, balances.data(), pages) ||
                        !read_rg_int(cust_mp, rg, c_nk_c, nations.data(), pages)) return false;
                }
                const int64_t nk = nations[static_cast<size_t>(at)];
                if (nk < 0 || nk > nat.max_nk || !nat.present[nk]) return false;
                found[i] = cust_mp.rg_offset(rg) + at;
                out_bal[i] = balances[static_cast<size_t>(at)];
                out_nname[i] = nat.names[nk];
            }
            return true;
        };
        std::vector<std::string> out_name, out_addr, out_phone, out_cmt;
        const std::vector<StringGatherReq> strings{{&cust_mp, c_nm_c, &row_ids, &out_name},
                                                   {&cust_mp, c_addr_c, &row_ids, &out_addr},
                                                   {&cust_mp, c_ph_c, &row_ids, &out_phone},
                                                   {&cust_mp, c_cmt_c, &row_ids, &out_cmt}};
        const bool guessed = std::none_of(row_ids.begin(), row_ids.end(), [](int64_t row) { return row < 0; });
        if (!gather_multi_strings(guessed ? strings : std::vector<StringGatherReq>{}, groups.size(), look_up))
            throw Error(MA_ENOTSUP, "q10 customer lookup failed");
        if (std::find(found.begin(), found.end(), -1) != found.end())
            throw Error(MA_ENOTSUP, "q10 winning customer not found");
        if (row_ids != found) {
            row_ids = found;
            if (!gather_multi_strings(strings)) throw Error(MA_ENOTSUP, "q10 late string gather failed");
        }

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
// Q11: The parts that make up the largest share of the stock of one nation's suppliers.
// One region of lanes marks the suppliers and picks their partsupp rows. Their costs come from a
// column that is decoded in full, with the GPU's help if it is long. A second region adds up the
// values by part and compares them with the total.
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q11(ma_context* ctx, const char* root,
                                          const char* nation_name, int64_t threshold_div,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (!nation_name || threshold_div <= 0) throw Error(MA_EINVAL, "invalid q11 args");
        AllNations nations;
        MappedParquet supp_mp, ps_mp;
        parallel::run_lanes(3, [&](unsigned lane) {
            if (lane == 0) nations = load_all_nations(root);
            else if (lane == 1) supp_mp = open_table(root, "supplier");
            else ps_mp = open_table(root, "partsupp");
        });
        std::vector<uint8_t> wanted_nation(nations.names.size());
        for (size_t key = 0; key < wanted_nation.size(); ++key)
            wanted_nation[key] = nations.present[key] && nations.names[key] == nation_name;
        if (!ps_mp.num_rows() || !supp_mp.num_rows() ||
            std::find(wanted_nation.begin(), wanted_nation.end(), 1) == wanted_nation.end())
            throw Error(MA_ENOTSUP, "empty table in q11");
        gpu::require_gpu(ctx, static_cast<uint64_t>(ps_mp.num_rows()));

        const int s_sk_c   = require_col(supp_mp, "s_suppkey", PT_INT64);
        const int s_nk_c   = require_int_col(supp_mp, "s_nationkey");
        const int ps_pk_c  = require_col(ps_mp, "ps_partkey", PT_INT64);
        const int ps_sk_c  = require_col(ps_mp, "ps_suppkey", PT_INT64);
        const int ps_cst_c = require_decimal_i64(ps_mp, "ps_supplycost", 2);
        const int ps_qty_c = require_int_col(ps_mp, "ps_availqty");

        int64_t p_min = 0, p_max = 0, s_min = 0, s_max = 0;
        if (!read_minmax_i64(ps_mp, ps_pk_c, p_min, p_max) || p_min <= 0 || p_max > (32ll << 20) ||
            !read_minmax_i64(supp_mp, s_sk_c, s_min, s_max) || s_min <= 0 || s_max > (16ll << 20))
            throw Error(MA_ENOTSUP, "q11 key domain outside dense fast path");

        KeySet suppliers(static_cast<uint64_t>(s_max));
        // The rows of these suppliers, by row group.
        struct Stock { uint32_t row, part, quantity; };
        const int ps_nrg = ps_mp.num_row_groups();
        std::vector<std::vector<Stock>> stocks(static_cast<size_t>(ps_nrg));
        // Their value by part key.
        const size_t parts = static_cast<size_t>(p_max) + 1;
        auto value_buf = gpu::scratch(ctx, parts * sizeof(uint64_t), Fill::unfilled);
        auto* const values = reinterpret_cast<uint64_t*>(mutable_data(value_buf.get()));

        // A lane's memory for the columns of one row group.
        struct Columns {
            std::vector<int64_t> keys, others;
            std::vector<uint8_t> wanted;
            std::vector<uint32_t> rows;
            RowPicker quantities;
            void reserve(size_t n) {
                if (rows.size() >= n) return;
                wanted.resize(n);
                rows.resize(n);
            }
        };
        auto read_suppliers = [&](int rg, RowGroupPages& pages, Columns& c) {
            const int64_t n = supp_mp.row_group(rg).num_rows;
            const int64_t* keys = nullptr;
            const auto is_wanted = [&](int64_t nation) {
                return nation >= 0 && size_t(nation) < wanted_nation.size() ? wanted_nation[nation] : uint8_t(0);
            };
            if (!open_rg_i64_view(supp_mp, rg, s_sk_c, keys, c.keys, pages) ||
                !read_rg_mapped_int(supp_mp, rg, s_nk_c, c.wanted.data(), pages, is_wanted)) return false;
            for (int64_t i = 0; i < n; ++i)
                if (c.wanted[i] && (keys[i] <= 0 || keys[i] > s_max || !suppliers.add(keys[i]))) return false;
            return true;
        };
        auto pick_stocks = [&](int rg, RowGroupPages& pages, Columns& c) {
            const int64_t n = ps_mp.row_group(rg).num_rows;
            const int64_t *part_keys = nullptr, *supplier_keys = nullptr;
            if (!open_rg_i64_view(ps_mp, rg, ps_sk_c, supplier_keys, c.others, pages) ||
                !open_rg_i64_view(ps_mp, rg, ps_pk_c, part_keys, c.keys, pages) ||
                !c.quantities.open(ps_mp, rg, ps_qty_c, pages)) return false;
            const size_t count = select_rows(n, c.rows.data(), [&](int64_t i) { return suppliers.holds(supplier_keys[i]); });
            stocks[rg].resize(count);
            for (size_t k = 0; k < count; ++k) {
                const uint32_t i = c.rows[k];
                int64_t quantity = 0;
                if (part_keys[i] <= 0 || part_keys[i] > p_max || !c.quantities.get(i, quantity) ||
                    quantity < 0 || quantity > UINT16_MAX) return false;
                stocks[rg][k] = {i, static_cast<uint32_t>(part_keys[i]), static_cast<uint32_t>(quantity)};
            }
            return true;
        };

        RowGroupQueue queue({{&supp_mp, {s_sk_c, s_nk_c}}, {&ps_mp, {ps_pk_c, ps_sk_c, ps_qty_c}, /*waits=*/true}},
                            /*slow_first=*/1);
        auto find_stocks = [&](het::DecodeWave& wave) {
            std::atomic<int> suppliers_left{supp_mp.num_row_groups()};
            std::atomic<bool> ok{true};
            RowGroupStream<> stream;
            const unsigned lanes = queue.lanes();
            wave.run(lanes, [&](unsigned lane) {
                std::fill(values + parts * lane / lanes, values + parts * (lane + 1) / lanes, 0);
                Columns c;
                stream_when_ready(
                    stream, ok, [&](RowGroupRequest& request, bool no_wait) { return queue.take(request, no_wait, wave); },
                    [&](const RowGroupRequest& request) {
                        return request.file == &supp_mp || !suppliers_left.load(std::memory_order_acquire);
                    },
                    [&](const RowGroupRequest& request, RowGroupPages& pages) {
                        c.reserve(static_cast<size_t>(request.file->row_group(request.row_group).num_rows));
                        if (request.file == &ps_mp) return pick_stocks(request.row_group, pages, c);
                        if (!read_suppliers(request.row_group, pages, c)) return false;
                        suppliers_left.fetch_sub(1, std::memory_order_release);
                        return true;
                    });
            });
            return ok.load();
        };
        std::vector<BufferPtr> cost_buf;
        if (!load_columns(ctx, {{&ps_mp, ps_cst_c}}, cost_buf, /*other_us=*/25.3 * row_group_units(ps_mp), find_stocks))
            throw Error(MA_ENOTSUP, "q11 fast scan unsupported");

        // A value fits 47 bits and is not negative. So if the total fits, the sums of all parts do.
        const auto* const costs = reinterpret_cast<const int64_t*>(read(cost_buf[0].get(), ctx).data);
        struct Winner { uint64_t value; uint32_t part; };
        const unsigned lanes = parallel::hardware_lanes();
        const size_t slice = std::max<size_t>(parts / (4 * lanes), 4096), slices = (parts + slice - 1) / slice;
        std::vector<unsigned __int128> group_total(static_cast<size_t>(ps_nrg));
        std::vector<std::vector<Winner>> lane_winners(lanes);
        std::atomic<int> next_group{0}, groups_added{0};
        std::atomic<size_t> next_slice{0};
        std::atomic<bool> fits{true};
        parallel::run_lanes(lanes, [&](unsigned lane) {
            for (int rg; (rg = next_group.fetch_add(1, std::memory_order_relaxed)) < ps_nrg;) {
                const int64_t* const cost = costs + ps_mp.rg_offset(rg);
                bool valid = true;
                for (const Stock& stock : stocks[rg]) {
                    const uint64_t value = static_cast<uint64_t>(cost[stock.row]) * stock.quantity;
                    valid &= cost[stock.row] >= 0 && cost[stock.row] <= INT32_MAX;
                    group_total[rg] += value;
                    std::atomic_ref<uint64_t>(values[stock.part]).fetch_add(value, std::memory_order_relaxed);
                }
                if (!valid) fits = false;
                groups_added.fetch_add(1, std::memory_order_release);
            }
            while (groups_added.load(std::memory_order_acquire) < ps_nrg) std::this_thread::yield();
            const unsigned __int128 total = std::accumulate(group_total.begin(), group_total.end(), static_cast<unsigned __int128>(0));
            if (total > INT64_MAX) fits = false;
            if (!fits.load(std::memory_order_relaxed)) return;
            const uint64_t limit = static_cast<uint64_t>(total) / static_cast<uint64_t>(threshold_div);
            for (size_t s; (s = next_slice.fetch_add(1, std::memory_order_relaxed)) < slices;)
                for (size_t part = s * slice; part < std::min(parts, (s + 1) * slice); ++part)
                    if (values[part] > limit) lane_winners[lane].push_back({values[part], static_cast<uint32_t>(part)});
        });
        if (!fits) throw Error(MA_ENOTSUP, "q11 values outside fast path");

        std::vector<Winner> winners;
        for (const auto& some : lane_winners) winners.insert(winners.end(), some.begin(), some.end());
        std::sort(winners.begin(), winners.end(), [](const Winner& a, const Winner& b) {
            return a.value != b.value ? a.value > b.value : a.part < b.part;
        });
        std::vector<int64_t> out_part, out_value;
        for (const Winner& winner : winners) {
            out_part.push_back(winner.part);
            out_value.push_back(static_cast<int64_t>(winner.value));
        }
        export_batch(
            {arrow::field("ps_partkey", arrow::int64()), arrow::field("value", arrow::decimal128(38, 2))},
            {make_i64_array(out_part), make_decimal128_array(out_value, 38, 2)},
            static_cast<int64_t>(winners.size()), out_schema, out_array);
    });
}

// ============================================================================
// Q12: Lines of two ship modes that were received late, by mode and priority of the order.
// The lanes note which orders are urgent and list the few lines that qualify. The GPU joins them.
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
            if (lane == 0) li_mp = open_table(root, "lineitem");
            else ord_mp = open_table(root, "orders");
        });
        const int64_t li_rows = li_mp.num_rows();
        const int64_t o_rows  = ord_mp.num_rows();
        if (!li_rows || !o_rows) {
            std::memset(out_counts4, 0, 4 * sizeof(int64_t));
            return;
        }
        if (li_rows >= (1ll << 30)) throw Error(MA_ENOTSUP, "q12 row count exceeds 30-bit packed index");
        gpu::require_gpu(ctx, static_cast<uint64_t>(std::max(li_rows, o_rows)));

        const int o_ok_c = require_col(ord_mp, "o_orderkey", PT_INT64);
        const int o_pr_c = require_col(ord_mp, "o_orderpriority", PT_BYTE_ARRAY);
        const int l_ok_c = require_col(li_mp, "l_orderkey", PT_INT64);
        const int l_sm_c = require_col(li_mp, "l_shipmode", PT_BYTE_ARRAY);
        const int l_sd_c = require_date_i32(li_mp, "l_shipdate");
        const int l_cd_c = require_date_i32(li_mp, "l_commitdate");
        const int l_rd_c = require_date_i32(li_mp, "l_receiptdate");

        const auto order_keys = order_key_range(ord_mp, o_ok_c);
        const uint64_t ocls_bytes = ((order_key_span(order_keys) + 15) / 16) * sizeof(uint32_t);
        auto is_high_buf = gpu::scratch(ctx, static_cast<uint64_t>(o_rows), Fill::unfilled);
        auto* is_high    = mutable_data(is_high_buf.get());
        const unsigned max_lanes = parallel::hardware_lanes();
        std::vector<std::vector<uint32_t>> lane_cands(max_lanes);

        auto overlap_q12 = [&](het::DecodeWave& wave) -> bool {
            const int o_nrg = ord_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = o_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), max_lanes);
            wave.run(lanes, [&](unsigned lane) {
                RowGroupPages pages;
                std::vector<uint8_t> mode;
                DayColumns days;
                auto& out = lane_cands[lane];
                out.reserve(32768);
                for (;;) {
                    const int t = wave.next(next, tot, tot - l_nrg);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < o_nrg) {
                        const int rg = ord_mp.nth(t);
                        const int64_t n = ord_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        if (!read_rg_mapped_str(ord_mp, rg, o_pr_c, is_high + ord_mp.rg_offset(rg), pages,
                                [](std::string_view sv) -> uint8_t { return sv == "1-URGENT" || sv == "2-HIGH"; })) {
                            ok = false; break;
                        }
                    } else {
                        const int rg = li_mp.nth(t - o_nrg);
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (mode.size() < ns) mode.resize(ns);
                        pages.load(li_mp, rg, {l_sm_c, l_sd_c, l_cd_c, l_rd_c});
                        if (!read_rg_mapped_str(li_mp, rg, l_sm_c, mode.data(), pages,
                                [m0_sv, m1_sv](std::string_view sv) -> uint8_t {
                                    if (sv == m0_sv) return 1u;
                                    return sv == m1_sv ? 2u : 0u;
                                }) ||
                            !days.read(li_mp, rg, {l_sd_c, l_cd_c, l_rd_c}, pages)) {
                            ok = false; break;
                        }
                        // The wanted days of receipt that can occur here: `from` to `to`, both included.
                        const int64_t from = std::max<int64_t>(start_day - days.first(), 0);
                        const int64_t to = std::min<int64_t>(int64_t(end_day) - 1 - days.first(), UINT16_MAX);
                        if (from > to) continue;
                        const auto first = static_cast<uint16_t>(from), span = static_cast<uint16_t>(to - from);
                        const uint16_t *shipped = days[0], *committed = days[1], *received = days[2];
                        uint8_t* const code = mode.data();
                        for (int64_t i = 0; i < n; ++i)
                            code[i] &= mask_if((uint16_t(received[i] - first) <= span) & (committed[i] < received[i]) &
                                               (shipped[i] < committed[i]));
                        const uint32_t base = static_cast<uint32_t>(li_mp.rg_offset(rg));
                        for_each_row(code, n, [&](int64_t i) {
                            out.push_back(((base + static_cast<uint32_t>(i)) << 2) | code[i]);
                            return true;
                        });
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_columns(ctx, {{&li_mp, l_ok_c}, {&ord_mp, o_ok_c}}, bufs,
                          /*other_us=*/11.2 * row_group_units(li_mp), overlap_q12))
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
        auto ocls_buf = gpu::scratch(ctx, ocls_bytes, Fill::device_unfilled);
        auto cnt_buf = gpu::scratch(ctx, 4 * sizeof(uint32_t), Fill::zero);
        auto err_buf = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        const MAQ12ProbeParams pp{order_keys, static_cast<uint32_t>(n_cand), 0u};
        {
            gpu::Batch batch(ctx);
            batch.fill(ocls_buf.get(), 0, ocls_bytes, 0u);
            batch.dispatch("ma_q12_build_orders", MAQ12BuildParams{order_keys, static_cast<uint32_t>(o_rows), 0u},
                           {gpu::bind_new(bufs[1], ctx), gpu::bind_new(is_high_buf, ctx),
                            gpu::bind_new(ocls_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(o_rows), MA_GPU_THREADS * 4u));
            batch.dispatch("ma_q12_probe_compact", pp,
                           {gpu::bind_new(bufs[0], ctx), gpu::bind_new(cand_buf, ctx),
                            gpu::bind_new(ocls_buf, ctx), gpu::bind_new(cnt_buf, ctx)},
                           gpu::groups(std::max<uint64_t>(n_cand, 1ull), MA_GPU_THREADS));
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q12 o_orderkey is not unique or out of bounds");
        const auto* res = reinterpret_cast<const uint32_t*>(read(cnt_buf.get(), ctx).data);
        for (int k = 0; k < 4; ++k) out_counts4[k] = static_cast<int64_t>(res[k]);
        record_gpu(ctx, 1, 0, 0, 0);
    });
}

} // namespace ma::parquet_scan::tpch
