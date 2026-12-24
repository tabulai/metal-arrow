// Fused Parquet-to-Metal query routes for TPC-H Q18–Q22.
// Every function opens and reads its Parquet files on every call, checks what it
// assumes about schemas, values and overflow, runs on the CPU and, where that
// saves time, on the Metal GPU, and returns MA_ENOTSUP if the assumptions do not
// hold. The benchmark then runs an earlier plan.

#include "tpch_stream.hpp"
#include "../kernels/tpch_fused.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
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
    int64_t found = -1;
    for (int64_t i = 0; i < n_rows; ++i) {
        if (names[static_cast<size_t>(i)] != nation_name) continue;
        if (found >= 0 || keys[static_cast<size_t>(i)] < 0)
            throw Error(MA_ENOTSUP, "several nations with this name or a negative key");
        found = keys[static_cast<size_t>(i)];
    }
    return found;
}

} // namespace

// ============================================================================
// Q18: The hundred most expensive orders among those with a large total quantity.
// The lanes read the customers and the quantities. The GPU goes through the sorted lines and lists the
// large orders, whose other columns are looked up at the end.
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q18(ma_context* ctx, const char* root,
                                          int32_t qty_threshold,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (qty_threshold < 0) throw Error(MA_EINVAL, "negative q18 threshold");

        MappedParquet cust_mp, ord_mp, li_mp;
        parallel::run_lanes(3, [&](unsigned lane) {
            if (lane == 0) li_mp = open_table(root, "lineitem");
            else if (lane == 1) ord_mp = open_table(root, "orders");
            else cust_mp = open_table(root, "customer");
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
        gpu::require_gpu(ctx, static_cast<uint64_t>(std::max(li_rows, o_rows)));

        const int c_ck_c = require_col(cust_mp, "c_custkey", PT_INT64);
        const int c_nm_c = require_col(cust_mp, "c_name", PT_BYTE_ARRAY);
        const int o_ok_c = require_col(ord_mp, "o_orderkey", PT_INT64);
        const int o_ck_c = require_col(ord_mp, "o_custkey", PT_INT64);
        const int o_dt_c = require_date_i32(ord_mp, "o_orderdate");
        const int o_tp_c = require_decimal_i64(ord_mp, "o_totalprice", 2);
        const int l_ok_c = require_col(li_mp, "l_orderkey", PT_INT64);
        const int l_qt_c = require_decimal_i64(li_mp, "l_quantity", 2);

        const auto order_keys = order_key_range(ord_mp, o_ok_c);
        auto l_qty_buf = gpu::scratch(ctx, static_cast<uint64_t>(li_rows), Fill::unfilled);
        auto c_key_buf = gpu::scratch(ctx, static_cast<uint64_t>(cust_mp.num_rows()) * 8ull, Fill::unfilled);
        auto* l_qty    = mutable_data(l_qty_buf.get());
        auto* c_keys   = reinterpret_cast<int64_t*>(mutable_data(c_key_buf.get()));
        StringColumn c_names(cust_mp, c_nm_c);

        auto overlap_q18 = [&](het::DecodeWave& wave) -> bool {
            // The keys and names of customer, then lineitem.
            const int c_nrg = cust_mp.num_row_groups(), tasks = 2 * c_nrg + li_mp.num_row_groups();
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tasks), parallel::hardware_lanes());
            wave.run(lanes, [&](unsigned) {
                RowGroupPages pages;
                for (;;) {
                    const int task = wave.next(next, tasks, 2 * c_nrg);
                    if (task >= tasks || !ok.load(std::memory_order_relaxed)) break;
                    if (task < 2 * c_nrg) {
                        const int rg = cust_mp.nth(task % c_nrg);
                        if (!(task < c_nrg ? read_rg_i64(cust_mp, rg, c_ck_c, c_keys + cust_mp.rg_offset(rg), pages)
                                           : c_names.add(rg, pages))) { ok = false; break; }
                        continue;
                    }
                    const int rg = li_mp.nth(task - 2 * c_nrg);
                    if (!read_rg_mapped_i64(li_mp, rg, l_qt_c, l_qty + li_mp.rg_offset(rg), pages,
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
        if (!load_columns(ctx, {{&li_mp, l_ok_c}, {&ord_mp, o_tp_c}, {&ord_mp, o_ok_c}, {&ord_mp, o_ck_c}}, bufs,
                          /*other_us=*/2.3 * row_group_units(li_mp) + 45.0 * row_group_units(cust_mp), overlap_q18))
            throw Error(MA_ENOTSUP, "q18 fast scan unsupported");

        const auto* o_keys   = reinterpret_cast<const int64_t*>(read(bufs[2].get(), ctx).data);
        const auto* o_prices = reinterpret_cast<const int64_t*>(read(bufs[1].get(), ctx).data);
        const auto* o_custs  = reinterpret_cast<const int64_t*>(read(bufs[3].get(), ctx).data);

        // The GPU lists the orders with large sums. In the meantime the CPU checks whether the order
        // keys are ascending, so that each can be found by a binary search and is there only once.
        const uint32_t max_out = static_cast<uint32_t>(std::min<int64_t>(o_rows, 262144ll));
        auto out_ok_buf  = gpu::scratch(ctx, uint64_t(max_out) * 4ull, Fill::unfilled);
        auto out_qty_buf = gpu::scratch(ctx, uint64_t(max_out) * 4ull, Fill::unfilled);
        auto out_cnt_buf = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        auto err_buf     = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        std::atomic<bool> ascending{true};
        {
            const MAQ18SumParams sp{static_cast<uint32_t>(li_rows), order_keys.last, static_cast<uint32_t>(qty_threshold), max_out};
            gpu::Batch batch(ctx);
            batch.dispatch("ma_q18_sum_compact", sp,
                           {gpu::bind_new(bufs[0], ctx), gpu::bind_new(l_qty_buf, ctx),
                            gpu::bind_new(out_ok_buf, ctx), gpu::bind_new(out_qty_buf, ctx),
                            gpu::bind_new(out_cnt_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * MA_TPCH_ROUNDS));
            const auto work = batch.commit_overlapped();
            constexpr int64_t kSlice = 64 << 10;
            std::atomic<int64_t> next{0};
            parallel::run_lanes(parallel::hardware_lanes(), [&](unsigned) {
                for (int64_t begin; (begin = next.fetch_add(kSlice, std::memory_order_relaxed)) < o_rows;) {
                    bool rising = true;
                    for (int64_t i = std::max<int64_t>(begin, 1), end = std::min(begin + kSlice, o_rows); i < end; ++i)
                        rising &= o_keys[i - 1] < o_keys[i];
                    if (!rising) ascending = false;
                }
            });
            work->wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q18 unsorted l_orderkey or overflow");
        record_gpu(ctx, 1, 0, 0, 0);

        const uint32_t n_hit = gpu::word(out_cnt_buf, ctx);
        const auto* hit_ok   = reinterpret_cast<const uint32_t*>(read(out_ok_buf.get(), ctx).data);
        const auto* hit_qty  = reinterpret_cast<const uint32_t*>(read(out_qty_buf.get(), ctx).data);
        struct Cand18 { int64_t tp; int32_t dt; int64_t ok; int64_t ck; int64_t qty; int64_t o_row, c_row; };
        std::vector<Cand18> cands;
        cands.reserve(n_hit);
        const auto add_order = [&](int64_t row, uint32_t quantity) {
            cands.push_back({o_prices[row], 0, o_keys[row], o_custs[row], int64_t(quantity) * 100ll, row, -1});
        };
        if (ascending) {
            const std::vector<uint32_t> rows = lower_bounds(o_keys, static_cast<uint32_t>(o_rows), hit_ok, n_hit);
            for (uint32_t i = 0; i < n_hit; ++i)
                if (rows[i] < o_rows && o_keys[rows[i]] == int64_t(hit_ok[i])) add_order(rows[i], hit_qty[i]);
        } else {
            std::unordered_map<int64_t, uint32_t> sums;
            sums.reserve(n_hit * 2u + 8u);
            for (uint32_t i = 0; i < n_hit; ++i) sums.emplace(static_cast<int64_t>(hit_ok[i]), hit_qty[i]);
            for (int64_t row = 0; row < o_rows; ++row) {
                const auto it = sums.find(o_keys[row]);
                if (it == sums.end()) continue;
                if (!it->second) throw Error(MA_ENOTSUP, "q18 two orders with one key");
                add_order(row, std::exchange(it->second, 0u));
            }
        }
        // Keep the 100 most expensive ones, and those that are as expensive as the last of them.
        if (cands.size() > 100) {
            std::sort(cands.begin(), cands.end(), [](const Cand18& a, const Cand18& b) {
                return a.tp != b.tp ? a.tp > b.tp : a.ok < b.ok;
            });
            size_t keep = 100;
            while (keep < cands.size() && cands[keep].tp == cands[99].tp) ++keep;
            cands.resize(keep);
        }

        // Their dates come from the pages of their row groups, their customers from a look at all keys.
        {
            const int o_nrg = ord_mp.num_row_groups(), c_nrg = cust_mp.num_row_groups();
            std::vector<std::vector<Cand18*>> by_group(static_cast<size_t>(o_nrg));
            std::unordered_multimap<int64_t, Cand18*> by_customer;
            KeySet hashes(UINT16_MAX);  // the low bits of the customers' keys
            for (Cand18& cand : cands) {
                by_group[row_group_of(ord_mp, cand.o_row)].push_back(&cand);
                by_customer.emplace(cand.ck, &cand);
                hashes.add(uint16_t(cand.ck));
            }
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const auto read_dates = [&](int rg, RowGroupPages& pages, RowPicker& dates) {
                if (by_group[rg].empty()) return true;
                if (!dates.open(ord_mp, rg, o_dt_c, pages)) return false;
                for (Cand18* cand : by_group[rg]) {
                    int64_t day = 0;
                    if (!dates.get(static_cast<uint32_t>(cand->o_row - ord_mp.rg_offset(rg)), day)) return false;
                    cand->dt = static_cast<int32_t>(day);
                }
                return true;
            };
            const auto find_customers = [&](int rg) {
                const int64_t begin = cust_mp.rg_offset(rg), end = begin + cust_mp.row_group(rg).num_rows;
                for (int64_t row = begin; row < end; ++row) {
                    if (!hashes.holds(uint16_t(c_keys[row]))) continue;
                    const auto [first, last] = by_customer.equal_range(c_keys[row]);
                    for (auto it = first; it != last; ++it)
                        if (std::atomic_ref<int64_t>(it->second->c_row).exchange(row) >= 0) return false;  // one key twice
                }
                return true;
            };
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(o_nrg + c_nrg), parallel::hardware_lanes());
            parallel::run_lanes(cands.empty() ? 0 : lanes, [&](unsigned) {
                RowGroupPages pages;
                RowPicker dates;
                for (int task; (task = next.fetch_add(1, std::memory_order_relaxed)) < o_nrg + c_nrg && ok.load(std::memory_order_relaxed);)
                    if (!(task < c_nrg ? find_customers(task) : read_dates(ord_mp.nth(task - c_nrg), pages, dates))) ok = false;
            });
            if (!ok) throw Error(MA_ENOTSUP, "q18 late gather failed");
        }

        auto cmp18 = [](const Cand18& a, const Cand18& b) {
            if (a.tp != b.tp) return a.tp > b.tp;
            if (a.dt != b.dt) return a.dt < b.dt;
            return a.ok < b.ok;
        };
        std::sort(cands.begin(), cands.end(), cmp18);
        if (cands.size() > 100) cands.resize(100);
        const size_t out_n = cands.size();
        std::vector<std::string> out_cname;
        for (const Cand18& cand : cands) {
            if (cand.c_row < 0) throw Error(MA_ENOTSUP, "q18 winning customer missing");
            out_cname.emplace_back(c_names[cand.c_row]);
        }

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
// Q19: Revenue of three classes of parts, each with its own range of quantities.
// The lanes classify the parts by key and pack quantity and discount of the lines that were delivered in
// person by air. The GPU adds up the lines.
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q19(ma_context* ctx, const char* root,
                                          const char* b0, const char* b1, const char* b2,
                                          const int32_t* qty_bounds6,
                                          int64_t* out_rev, uint32_t* out_cnt) {
    return api(ctx, [&] {
        if (!b0 || !b1 || !b2 || !qty_bounds6 || !out_rev || !out_cnt) throw Error(MA_EINVAL, "null q19 args");
        if (*std::min_element(qty_bounds6, qty_bounds6 + 6) < 0) throw Error(MA_ENOTSUP, "q19 bound below 0");
        const std::string_view b0_sv(b0), b1_sv(b1), b2_sv(b2);

        MappedParquet part_mp, li_mp;
        parallel::run_lanes(2, [&](unsigned lane) {
            if (lane == 0) li_mp = open_table(root, "lineitem");
            else part_mp = open_table(root, "part");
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

        auto overlap_q19 = [&](het::DecodeWave& wave) -> bool {
            wave.zero(part_bkt, uint64_t(max_pk) + 1ull);
            const int p_nrg = part_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = p_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            wave.run(lanes, [&](unsigned) {
                RowGroupPages pages;
                std::vector<uint8_t> br_v, cn_v, by_air, in_person, qty_v, disc_f;
                std::vector<int64_t> pks, szs;
                for (;;) {
                    const int t = wave.next(next, tot, tot - l_nrg);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < p_nrg) {
                        const int rg = part_mp.nth(t);
                        const int64_t n = part_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (pks.size() < ns) pks.resize(ns);
                        if (szs.size() < ns) szs.resize(ns);
                        if (br_v.size() < ns) br_v.resize(ns);
                        if (cn_v.size() < ns) cn_v.resize(ns);
                        pages.load(part_mp, rg, {p_pk_c, p_sz_c, p_br_c, p_cn_c});
                        const bool r1 = read_rg_i64(part_mp, rg, p_pk_c, pks.data(), pages);
                        const bool r2 = r1 && read_rg_int(part_mp, rg, p_sz_c, szs.data(), pages);
                        // One bit per clause, because several clauses may ask for the same brand.
                        const bool r3 = r2 && read_rg_mapped_str(part_mp, rg, p_br_c, br_v.data(), pages,
                            [b0_sv, b1_sv, b2_sv](std::string_view sv) {
                                return uint8_t((sv == b0_sv) | (sv == b1_sv) << 1 | (sv == b2_sv) << 2);
                            });
                        const bool r4 = r3 && read_rg_mapped_str(part_mp, rg, p_cn_c, cn_v.data(), pages,
                            [](std::string_view sv) -> uint8_t {
                                if (sv == "SM CASE" || sv == "SM BOX" || sv == "SM PACK" || sv == "SM PKG") return 1u;
                                if (sv == "MED BAG" || sv == "MED BOX" || sv == "MED PACK" || sv == "MED PKG") return 2u;
                                if (sv == "LG CASE" || sv == "LG BOX" || sv == "LG PACK" || sv == "LG PKG") return 4u;
                                return 0u;
                            });
                        if (!r4) { ok = false; break; }
                        for (int64_t i = 0; i < n; ++i) {
                            const uint8_t clause = br_v[i] & cn_v[i];
                            if (!clause) continue;
                            const uint8_t b = static_cast<uint8_t>(std::bit_width(clause));
                            const int64_t sz = szs[i];
                            if (sz < 1 || sz > int64_t(b) * 5ll) continue;
                            const int64_t pk = pks[i];
                            if (pk <= 0 || pk > p_max || !set_once(part_bkt[pk], b)) { ok = false; break; }
                        }
                    } else {
                        const int rg = li_mp.nth(t - p_nrg);
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        for (auto* column : {&by_air, &in_person, &qty_v, &disc_f})
                            if (column->size() < ns) column->resize(ns);
                        pages.load(li_mp, rg, {l_sm_c, l_si_c, l_qt_c, l_disc_c});
                        // 255 marks values that a wanted row must not have.
                        if (!read_rg_mapped_str(li_mp, rg, l_sm_c, by_air.data(), pages,
                                [](std::string_view sv) { return mask_if(sv == "AIR" || sv == "AIR REG"); }) ||
                            !read_rg_mapped_str(li_mp, rg, l_si_c, in_person.data(), pages,
                                [](std::string_view sv) { return mask_if(sv == "DELIVER IN PERSON"); }) ||
                            !read_rg_mapped_i64(li_mp, rg, l_qt_c, qty_v.data(), pages, [](int64_t v, bool&) {
                                return v >= 0 && v % 100 == 0 && v < 25500 ? uint8_t(v / 100) : uint8_t(255);
                            }) ||
                            !read_rg_mapped_i64(li_mp, rg, l_disc_c, disc_f.data(), pages, [](int64_t v, bool&) {
                                return v >= 0 && v < 100 ? uint8_t(100 - v) : uint8_t(255);
                            })) {
                            ok = false; break;
                        }
                        uint8_t bad = 0;
                        const uint8_t *air = by_air.data(), *person = in_person.data(), *qty = qty_v.data(),
                                      *factor = disc_f.data();
                        uint16_t* const dst = l_pack + li_mp.rg_offset(rg);
                        for (int64_t i = 0; i < n; ++i) {
                            const uint8_t wanted = air[i] & person[i];
                            bad |= wanted & mask_if(qty[i] == 255 || factor[i] == 255);
                            dst[i] = uint16_t((qty[i] & wanted) << 8 | (factor[i] & wanted));
                        }
                        if (bad) { ok = false; break; }
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_columns(ctx, {{&li_mp, l_pk_c}, {&li_mp, l_prc_c}}, bufs,
                          /*other_us=*/12 * row_group_units(li_mp), overlap_q19))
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
// Q20: Suppliers of one nation who stock more of a wanted part than half of what they sold in a year.
// The lanes number the wanted parts, mark the suppliers and list the stocks that both have in common.
// The GPU adds up the quantities sold for each of these.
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
        StringColumn names(supp_mp, require_col(supp_mp, "s_name", PT_BYTE_ARRAY));
        StringColumn addresses(supp_mp, require_col(supp_mp, "s_address", PT_BYTE_ARRAY));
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
        // The row of each supplier of the nation, by key.
        std::vector<int64_t> supp_row_map(static_cast<size_t>(max_sk) + 1u, -1);

        struct PsHit { uint32_t fid_idx; uint32_t sk; int64_t availqty; };
        const unsigned max_lanes = parallel::hardware_lanes();
        std::vector<std::vector<PsHit>> lane_ps(max_lanes);

        auto overlap_q20 = [&](het::DecodeWave& wave) -> bool {
            wave.zero(forest_id, (uint64_t(max_pk) + 1ull) * 4ull);
            std::memset(cand_sb, 0, sbits_bytes);

            // A lane's memory for the columns of one row group.
            struct Columns {
                std::vector<uint8_t> match, in_dt, qty_v;
                std::vector<int64_t> pk_fb, sk_fb;
                std::vector<uint32_t> loc_idx;
                RowPicker qty_ra;
                void reserve(size_t ns) {
                    if (loc_idx.size() >= ns) return;
                    match.resize(ns);
                    in_dt.resize(ns);
                    qty_v.resize(ns);
                    loc_idx.resize(ns);
                }
            };
            auto read_parts = [&](int rg, RowGroupPages& pages, Columns& c) {
                const int64_t n = part_mp.row_group(rg).num_rows;
                const int64_t* pks = nullptr;
                if (!open_rg_i64_view(part_mp, rg, p_pk_c, pks, c.pk_fb, pages) ||
                    !read_rg_mapped_str(part_mp, rg, p_nm_c, c.match.data(), pages,
                                        [pfx_sv](std::string_view sv) { return uint8_t(sv.starts_with(pfx_sv)); })) return false;
                const uint8_t* const match = c.match.data();
                const size_t matches = select_rows(n, c.loc_idx.data(), [=](int64_t i) { return match[i]; });
                uint32_t fid = next_fid.fetch_add(static_cast<uint32_t>(matches), std::memory_order_relaxed);
                for (size_t k = 0; k < matches; ++k) {
                    const int64_t pk = pks[c.loc_idx[k]];
                    if (pk <= 0 || pk > p_max) return false;
                    forest_id[pk] = ++fid;
                }
                return true;
            };
            auto read_suppliers = [&](int rg, RowGroupPages& pages, Columns& c) {
                const int64_t n = supp_mp.row_group(rg).num_rows, base = supp_mp.rg_offset(rg);
                const int64_t* sks = nullptr;
                if (!open_rg_i64_view(supp_mp, rg, s_sk_c, sks, c.sk_fb, pages) ||
                    !read_rg_mapped_int(supp_mp, rg, s_nk_c, c.match.data(), pages,
                                        [target_nk](int64_t nk) { return uint8_t(nk == target_nk); })) return false;
                for (int64_t i = 0; i < n; ++i) {
                    if (!c.match[i]) continue;
                    if (sks[i] <= 0 || sks[i] > s_max) return false;
                    if (!set_bit_once(cand_sb, static_cast<uint64_t>(sks[i]))) return false;
                    supp_row_map[sks[i]] = base + i;
                }
                return true;
            };
            auto pick_stocks = [&](int rg, RowGroupPages& pages, Columns& c, std::vector<PsHit>& ps_out) {
                const int64_t n = ps_mp.row_group(rg).num_rows;
                const int64_t *pks = nullptr, *sks = nullptr;
                if (!open_rg_i64_view(ps_mp, rg, ps_pk_c, pks, c.pk_fb, pages) ||
                    !open_rg_i64_view(ps_mp, rg, ps_sk_c, sks, c.sk_fb, pages) ||
                    !c.qty_ra.open(ps_mp, rg, ps_qty_c, pages)) return false;
                const size_t matches = select_rows(n, c.loc_idx.data(), [=](int64_t i) {
                    const uint64_t pk = static_cast<uint64_t>(pks[i]);
                    return forest_id[pk <= max_pk ? pk : 0] != 0;
                });
                for (size_t k = 0; k < matches; ++k) {
                    const uint32_t i = c.loc_idx[k];
                    const int64_t sk = sks[i];
                    if (sk <= 0 || sk > s_max || !((cand_sb[uint32_t(sk) >> 5] >> (uint32_t(sk) & 31u)) & 1u)) continue;
                    int64_t aq = 0;
                    if (!c.qty_ra.get(i, aq)) return false;
                    ps_out.push_back({forest_id[pks[i]] - 1u, static_cast<uint32_t>(sk), aq});
                }
                return true;
            };
            auto read_items = [&](int rg, RowGroupPages& pages, Columns& c) {
                const int64_t n = li_mp.row_group(rg).num_rows;
                if (!read_rg_mapped_i32(li_mp, rg, l_sd_c, c.in_dt.data(), pages,
                        [start_day, end_day](int32_t d) -> uint8_t {
                            return (d >= start_day && d < end_day) ? 1u : 0u;
                        })) return false;
                uint8_t any = 0;
                for (int64_t i = 0; i < n; ++i) any |= c.in_dt[i];
                uint8_t* dst = l_qty8 + li_mp.rg_offset(rg);
                if (!any) { std::memset(dst, 0, static_cast<size_t>(n)); return true; }
                if (!read_rg_mapped_i64(li_mp, rg, l_qty_c, c.qty_v.data(), pages,
                        [](int64_t v, bool& valid) -> uint8_t {
                            // A quantity of 0 would look like a row of another date.
                            if (v <= 0 || (v % 100) != 0 || (v / 100) > 255) { valid = false; return 0u; }
                            return static_cast<uint8_t>(v / 100);
                        })) return false;
                for (int64_t i = 0; i < n; ++i) dst[i] = c.in_dt[i] ? c.qty_v[i] : 0u;
                return true;
            };

            RowGroupQueue queue({{&part_mp, {p_pk_c, p_nm_c}},
                                 {&supp_mp, {s_sk_c, s_nk_c}},
                                 {&supp_mp, {names.column()}},
                                 {&supp_mp, {addresses.column()}},
                                 {&li_mp, {l_sd_c, l_qty_c}},
                                 {&ps_mp, {ps_pk_c, ps_sk_c, ps_qty_c}, /*waits=*/true}}, /*slow_first=*/4);
            std::atomic<int> dims_left{part_mp.num_row_groups() + supp_mp.num_row_groups()};
            std::atomic<bool> ok{true};
            wave.run(queue.lanes(), [&](unsigned lane) {
                Columns c;
                load_when_ready(
                    ok, [&](RowGroupRequest& request, bool no_wait) { return queue.take(request, no_wait, wave); },
                    [&](const RowGroupRequest& request) {
                        return request.file != &ps_mp || !dims_left.load(std::memory_order_acquire);
                    },
                    [&](const RowGroupRequest& request, RowGroupPages& pages) {
                        const int rg = request.row_group;
                        if (request.columns.size() == 1)
                            return (request.columns[0] == names.column() ? names : addresses).add(rg, pages);
                        c.reserve(static_cast<size_t>(request.file->row_group(rg).num_rows));
                        if (request.file == &li_mp) return read_items(rg, pages, c);
                        if (request.file == &ps_mp) return pick_stocks(rg, pages, c, lane_ps[lane]);
                        if (!(request.file == &part_mp ? read_parts(rg, pages, c) : read_suppliers(rg, pages, c))) return false;
                        dims_left.fetch_sub(1, std::memory_order_release);
                        return true;
                    });
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_columns(ctx, {{&li_mp, l_pk_c}, {&li_mp, l_sk_c}}, bufs,
                          /*other_us=*/19.9 * row_group_units(li_mp), overlap_q20))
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

        // A few slots for the suppliers of each part.
        auto ps_cnt_buf = gpu::scratch(ctx, uint64_t(num_forest) * 4ull, Fill::unfilled);
        auto ps_sk_buf  = gpu::scratch(ctx, uint64_t(num_forest) * MA_Q20_MAX_SUPP_PER_PART * 4ull, Fill::unfilled);
        const uint32_t sums = num_forest * MA_Q20_MAX_SUPP_PER_PART;
        auto li_sum_buf = gpu::scratch(ctx, (uint64_t(sums) + 1) * 4, Fill::zero);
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
                if (std::find(ps_sk + idx - slot, ps_sk + idx, h.sk) != ps_sk + idx)
                    throw Error(MA_ENOTSUP, "q20 part twice at one supplier");
                ps_sk[idx] = h.sk;
                ps_aq[idx] = h.availqty;
            }
        }

        const MAQ20Params params{static_cast<uint32_t>(li_rows), max_pk, max_sk, sums};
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
        if (li_sum[sums]) throw Error(MA_ENOTSUP, "q20 quantity above 32 bits");
        std::vector<uint8_t> win_mark(static_cast<size_t>(max_sk) + 1u, 0u);
        std::vector<int64_t> win_rows;
        for (uint32_t fid_idx : active_fids) {
            const uint32_t cnt = ps_cnt[fid_idx];
            const uint32_t base = fid_idx * MA_Q20_MAX_SUPP_PER_PART;
            for (uint32_t k = 0; k < cnt; ++k) {
                const uint32_t qsum = li_sum[base + k];
                if (qsum > 0u && ps_aq[base + k] > static_cast<int64_t>(qsum / 2)) {
                    const uint32_t sk = ps_sk[base + k];
                    if (!win_mark[sk]) {
                        win_mark[sk] = 1u;
                        if (supp_row_map[sk] < 0) throw Error(MA_ENOTSUP, "q20 missing supplier row");
                        win_rows.push_back(supp_row_map[sk]);
                    }
                }
            }
        }
        // In the order of the rows, so that memory is read forwards. The names are often sorted then.
        std::sort(win_rows.begin(), win_rows.end());
        std::vector<std::pair<std::string_view, std::string_view>> winners;
        for (const int64_t row : win_rows) winners.emplace_back(names[row], addresses[row]);
        std::sort(winners.begin(), winners.end());
        std::vector<std::string> out_nm, out_addr;
        for (const auto& [name, address] : winners) {
            out_nm.emplace_back(name);
            out_addr.emplace_back(address);
        }
        export_batch(
            {arrow::field("s_name", arrow::utf8()), arrow::field("s_address", arrow::utf8())},
            {make_str_array(out_nm), make_str_array(out_addr)},
            static_cast<int64_t>(out_nm.size()), out_schema, out_array);
    });
}

// ============================================================================
// Q21: Suppliers of one nation who alone kept an order waiting that several suppliers worked on.
// The lanes mark the nation's suppliers, the finished orders and the late lines. The GPU goes through
// the sorted lines order by order and counts for each supplier.
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q21(ma_context* ctx, const char* root,
                                          const char* nation_name,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (!nation_name) throw Error(MA_EINVAL, "null q21 nation");
        int64_t target_nk = -1;
        MappedParquet supp_mp, ord_mp, li_mp;
        parallel::run_lanes(3, [&](unsigned lane) {
            if (lane == 0) li_mp = open_table(root, "lineitem");
            else if (lane == 1) ord_mp = open_table(root, "orders");
            else {
                target_nk = find_nationkey_by_name(root, std::string_view(nation_name));
                supp_mp = open_table(root, "supplier");
            }
        });
        const int64_t li_rows = li_mp.num_rows();
        const int64_t o_rows  = ord_mp.num_rows();
        if (target_nk < 0 || !li_rows || !o_rows || !supp_mp.num_rows()) {
            export_batch(
                {arrow::field("s_name", arrow::utf8()), arrow::field("numwait", arrow::int64())},
                {make_str_array({}), make_i64_array({})}, 0, out_schema, out_array);
            return;
        }
        gpu::require_gpu(ctx, static_cast<uint64_t>(std::max(li_rows, o_rows)));

        const int s_sk_c = require_col(supp_mp, "s_suppkey", PT_INT64);
        const int s_nk_c = require_int_col(supp_mp, "s_nationkey");
        StringColumn names(supp_mp, require_col(supp_mp, "s_name", PT_BYTE_ARRAY));
        const int o_ok_c = require_col(ord_mp, "o_orderkey", PT_INT64);
        const int o_st_c = require_col(ord_mp, "o_orderstatus", PT_BYTE_ARRAY);
        const int l_ok_c = require_col(li_mp, "l_orderkey", PT_INT64);
        const int l_sk_c = require_col(li_mp, "l_suppkey", PT_INT64);
        const int l_cd_c = require_date_i32(li_mp, "l_commitdate");
        const int l_rd_c = require_date_i32(li_mp, "l_receiptdate");

        int64_t s_min = 0, s_max = 0;
        if (!read_minmax_i64(supp_mp, s_sk_c, s_min, s_max) || s_min <= 0 || s_max > (16ll << 20))
            throw Error(MA_ENOTSUP, "q21 key domain outside dense bitset");

        const uint32_t max_sk = static_cast<uint32_t>(s_max);
        const auto order_keys = order_key_range(ord_mp, o_ok_c);
        const uint64_t sbits_bytes = ((uint64_t(max_sk) >> 5) + 1ull) * 4ull;
        const uint64_t obits_bytes = ((order_key_span(order_keys) + 31) / 32) * sizeof(uint32_t);
        const uint64_t lbits_bytes = ((static_cast<uint64_t>(li_rows) + 31ull) >> 5) * 4ull;

        auto saudi_buf   = gpu::scratch(ctx, sbits_bytes, Fill::unfilled);
        auto finished_buf = gpu::scratch(ctx, static_cast<uint64_t>(o_rows), Fill::unfilled);
        auto late_buf    = gpu::scratch(ctx, lbits_bytes, Fill::unfilled);
        auto* saudi_bits   = reinterpret_cast<uint32_t*>(mutable_data(saudi_buf.get()));
        auto* finished     = mutable_data(finished_buf.get());
        auto* late_bits    = reinterpret_cast<uint32_t*>(mutable_data(late_buf.get()));
        std::vector<int64_t> supp_row_map(static_cast<size_t>(max_sk) + 1u, -1);

        auto overlap_q21 = [&](het::DecodeWave& wave) -> bool {
            std::memset(saudi_bits, 0, sbits_bytes);
            clear_shared_words(li_mp, late_bits);
            const int s_nrg = supp_mp.num_row_groups();
            const int o_nrg = ord_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = 2 * s_nrg + o_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            wave.run(lanes, [&](unsigned) {
                RowGroupPages pages;
                std::vector<int64_t> ks, nks;
                DayColumns days;
                for (;;) {
                    const int t = wave.next(next, tot, tot - l_nrg);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < s_nrg) {
                        const int rg = supp_mp.nth(t);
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
                        const int64_t base = supp_mp.rg_offset(rg);
                        for (int64_t i = 0; i < n; ++i) {
                            const int64_t sk = ks[i];
                            if (sk <= 0 || sk > s_max) { ok = false; break; }
                            if (nks[i] == target_nk) {
                                if (!set_bit_once(saudi_bits, static_cast<uint64_t>(sk))) { ok = false; break; }
                                supp_row_map[sk] = base + i;
                            }
                        }
                    } else if (t < 2 * s_nrg) {
                        if (!names.add(t - s_nrg, pages)) { ok = false; break; }
                    } else if (t < 2 * s_nrg + o_nrg) {
                        const int rg = ord_mp.nth(t - 2 * s_nrg);
                        const int64_t n = ord_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        if (!read_rg_mapped_str(ord_mp, rg, o_st_c, finished + ord_mp.rg_offset(rg), pages,
                                [](std::string_view sv) -> uint8_t { return sv == "F"; })) {
                            ok = false; break;
                        }
                    } else {
                        const int rg = li_mp.nth(t - 2 * s_nrg - o_nrg);
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        pages.load(li_mp, rg, {l_cd_c, l_rd_c});
                        if (!days.read(li_mp, rg, {l_cd_c, l_rd_c}, pages)) { ok = false; break; }
                        mark_less(days[0], days[1], n, late_bits, uint64_t(li_mp.rg_offset(rg)));
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_columns(ctx, {{&li_mp, l_sk_c}, {&li_mp, l_ok_c}, {&ord_mp, o_ok_c}}, bufs,
                          /*other_us=*/8.3 * row_group_units(li_mp), overlap_q21))
            throw Error(MA_ENOTSUP, "q21 fast scan unsupported");

        auto order_f_buf   = gpu::scratch(ctx, obits_bytes, Fill::device_unfilled);
        auto supp_wait_buf = gpu::scratch(ctx, (uint64_t(max_sk) + 1ull) * 4ull, Fill::zero);
        auto err_buf       = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        const MAQ21Params params{order_keys, static_cast<uint32_t>(li_rows), max_sk};
        {
            gpu::Batch batch(ctx);
            batch.fill(order_f_buf.get(), 0, obits_bytes, 0u);
            batch.dispatch("ma_q04_build_orders", MAQ04Params{order_keys, static_cast<uint32_t>(o_rows), 1u},
                           {gpu::bind_new(bufs[2], ctx), gpu::bind_new(finished_buf, ctx),
                            gpu::bind_new(order_f_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(o_rows), MA_GPU_THREADS * 4u));
            batch.dispatch("ma_q21_wait_counts", params,
                           {gpu::bind_new(bufs[1], ctx), gpu::bind_new(bufs[0], ctx),
                            gpu::bind_new(late_buf, ctx), gpu::bind_new(order_f_buf, ctx),
                            gpu::bind_new(saudi_buf, ctx), gpu::bind_new(supp_wait_buf, ctx),
                            gpu::bind_new(err_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * MA_TPCH_ROUNDS));
            const auto work = batch.commit_overlapped();
            // The GPU counts for each supplier, but the result has a row for each name.
            std::unordered_set<std::string_view> distinct;
            for (const int64_t row : supp_row_map)
                if (row >= 0 && !distinct.insert(names[row]).second) throw Error(MA_ENOTSUP, "q21 two suppliers with one name");
            work->wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q21 unsorted l_orderkey, huge order or bad o_orderkey");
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
        // Keep all that are level with the last of the first hundred: their names decide.
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        if (cand.size() > 100) {
            const uint32_t cutoff = cand[99].first;
            size_t keep = 100;
            while (keep < cand.size() && cand[keep].first == cutoff) ++keep;
            cand.resize(keep);
        }

        std::vector<std::pair<int64_t, std::string_view>> order;  // (-numwait, s_name)
        for (const auto& [numwait, sk] : cand) {
            const int64_t row = supp_row_map[sk];
            if (row < 0) throw Error(MA_ENOTSUP, "q21 missing supplier row");
            order.emplace_back(-int64_t(numwait), names[row]);
        }
        std::sort(order.begin(), order.end());
        if (order.size() > 100) order.resize(100);

        std::vector<std::string> out_nm;
        std::vector<int64_t> out_w;
        for (const auto& [negated, name] : order) {
            out_nm.emplace_back(name);
            out_w.push_back(-negated);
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

        // One bit per customer key, set if the customer has orders.
        const size_t words = size_t(max_ck) / 64 + 1;
        auto has_orders_buf = gpu::scratch(ctx, words * sizeof(uint64_t), Fill::unfilled);
        auto* has_orders = reinterpret_cast<uint64_t*>(mutable_data(has_orders_buf.get()));

        // A customer with a wanted country code and a positive balance.
        struct Candidate {
            int64_t balance;
            uint32_t key, code;
        };
        const int c_nrg = cust_mp.num_row_groups(), o_nrg = ord_mp.num_row_groups();
        const unsigned lanes = parallel::hardware_lanes();
        std::vector<std::vector<Candidate>> candidates(static_cast<size_t>(c_nrg));
        std::vector<__int128> balances(lanes, 0);
        std::vector<int64_t> positive(lanes, 0);

        // The GPU returns its first pages after some milliseconds. By then the CPU has read this many
        // orders, and each lane marks their customers in a bitmap of its own.
        constexpr int64_t kCpuOrders = 20 << 20;
        const bool orders_on_cpu = o_rows <= kCpuOrders;
        std::vector<std::vector<uint64_t>> lane_marks(lanes);

        auto read_customers = [&](int rg, RowGroupPages& pages, std::vector<int8_t>& codes,
                                  std::vector<uint32_t>& rows, unsigned lane) {
            const int64_t n = cust_mp.row_group(rg).num_rows;
            if (!n) return true;
            if (codes.size() < static_cast<size_t>(n)) codes.resize(static_cast<size_t>(n));
            if (rows.size() < static_cast<size_t>(n)) rows.resize(static_cast<size_t>(n));
            std::vector<int64_t> key_copy, balance_copy;
            const int64_t* keys = nullptr;
            const int64_t* values = nullptr;
            pages.load(cust_mp, rg, {c_ph_c, c_ck_c, c_bal_c});
            const auto code_of = [&](std::string_view phone) -> int8_t {
                if (phone.size() < 2) return -1;
                return pfx_lut[uint8_t(phone[0]) | uint16_t(uint8_t(phone[1])) << 8];
            };
            if (!read_rg_mapped_str(cust_mp, rg, c_ph_c, codes.data(), pages, code_of) ||
                !open_rg_i64_view(cust_mp, rg, c_ck_c, keys, key_copy, pages) ||
                !open_rg_i64_view(cust_mp, rg, c_bal_c, values, balance_copy, pages)) return false;
            // The others are never above the average of the positive balances.
            const size_t count = select_rows(n, rows.data(), [&](int64_t i) { return (codes[i] >= 0) & (values[i] > 0); });
            auto& out = candidates[static_cast<size_t>(rg)];
            out.resize(count);
            __int128 sum = 0;
            for (size_t k = 0; k < count; ++k) {
                const uint32_t i = rows[k];
                if (keys[i] <= 0 || keys[i] > c_max) return false;
                sum += values[i];
                out[k] = {values[i], static_cast<uint32_t>(keys[i]), static_cast<uint32_t>(codes[i])};
            }
            balances[lane] += sum;
            positive[lane] += static_cast<int64_t>(count);
            return true;
        };
        auto mark_orders = [&](const int64_t* customers, int64_t n, uint64_t* marks) {
            for (int64_t i = 0; i < n; ++i) {
                const uint64_t key = static_cast<uint64_t>(customers[i]);
                const uint64_t bit = key <= max_ck ? key : 0;  // no customer has key 0
                marks[bit / 64] |= uint64_t(1) << (bit % 64);
            }
        };

        std::vector<WideColumn> gpu_columns;
        if (!orders_on_cpu) gpu_columns.push_back({&ord_mp, o_ck_c});
        std::vector<BufferPtr> o_bufs;
        auto overlap_q22 = [&](het::DecodeWave& wave) {
            std::atomic<int> next_customers{0}, next_orders{0};
            std::atomic<bool> ok{true};
            RowGroupStream<> stream;
            wave.zero(has_orders, words * sizeof(uint64_t));
            wave.run(lanes, [&](unsigned lane) {
                RowGroupPages pages;
                std::vector<int8_t> codes;
                std::vector<uint32_t> rows;
                for (int task; ok.load(std::memory_order_relaxed) && (task = wave.next(next_customers, c_nrg)) < c_nrg;)
                    if (!read_customers(cust_mp.nth(task), pages, codes, rows, lane)) ok = false;
                if (!orders_on_cpu) return;
                auto& marks = lane_marks[lane];
                marks.assign(words, 0);
                std::vector<int64_t> copy;
                stream.run(
                    [&](RowGroupRequest& order) {
                        const int task = next_orders.fetch_add(1, std::memory_order_relaxed);
                        if (task >= o_nrg || !ok.load(std::memory_order_relaxed)) return false;
                        order = {&ord_mp, ord_mp.nth(task), {&o_ck_c, 1}};
                        return true;
                    },
                    [&](const RowGroupRequest& order, RowGroupPages& orders) {
                        const int64_t* keys = nullptr;
                        if (open_rg_i64_view(ord_mp, order.row_group, o_ck_c, keys, copy, orders))
                            mark_orders(keys, ord_mp.row_group(order.row_group).num_rows, marks.data());
                        else ok = false;
                    });
            });
            return ok.load();
        };
        if (!load_columns(ctx, gpu_columns, o_bufs, /*other_us=*/91.0 * row_group_units(cust_mp), overlap_q22))
            throw Error(MA_ENOTSUP, "q22 fast scan unsupported");
        if (!orders_on_cpu) {
            const MAQ22MarkParams params{static_cast<uint32_t>(o_rows), max_ck};
            gpu::Batch batch(ctx);
            batch.dispatch("ma_q22_mark_orders", params,
                           {gpu::bind_new(o_bufs[0], ctx), gpu::bind_new(has_orders_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(o_rows), MA_GPU_THREADS * 4u));
            batch.commit_and_wait();
            record_gpu(ctx, 1, 0, 0, 0);
            (void)read(has_orders_buf.get(), ctx);
        }

        __int128 balance_sum = 0;
        int64_t balance_count = 0;
        for (unsigned l = 0; l < lanes; ++l) {
            balance_sum += balances[l];
            balance_count += positive[l];
        }
        const int64_t threshold = balance_count ? static_cast<int64_t>(balance_sum / balance_count) : 0;

        // Joins the lanes' bitmaps, then counts the customers without orders.
        struct Totals {
            std::array<int64_t, 7> count{};
            std::array<__int128, 7> sum{};
        };
        std::vector<Totals> lane_totals(lanes);
        const int slices = orders_on_cpu ? static_cast<int>(lanes) : 0;
        std::atomic<int> next_slice{0}, joined{0}, next_customers{0};
        parallel::run_lanes(std::min<unsigned>(lanes, static_cast<unsigned>(c_nrg)), [&](unsigned lane) {
            for (int slice; (slice = next_slice.fetch_add(1, std::memory_order_relaxed)) < slices;) {
                const size_t first = words * size_t(slice) / size_t(slices), end = words * size_t(slice + 1) / size_t(slices);
                for (const auto& marks : lane_marks)
                    if (!marks.empty())
                        for (size_t w = first; w < end; ++w) has_orders[w] |= marks[w];
                joined.fetch_add(1, std::memory_order_release);
            }
            while (joined.load(std::memory_order_acquire) < slices) std::this_thread::yield();
            Totals totals;
            for (int rg; (rg = next_customers.fetch_add(1, std::memory_order_relaxed)) < c_nrg;)
                for (const Candidate& c : candidates[static_cast<size_t>(rg)]) {
                    const bool ordered = has_orders[c.key / 64] >> (c.key % 64) & 1;
                    const int64_t counts = (c.balance > threshold) & !ordered;
                    totals.count[c.code] += counts;
                    totals.sum[c.code] += c.balance * counts;
                }
            lane_totals[lane] = totals;
        });

        std::vector<std::string> out_code;
        std::vector<int64_t> out_nc, out_bal;
        for (size_t code = 0; code < 7; ++code) {
            int64_t count = 0;
            __int128 sum = 0;
            for (const Totals& totals : lane_totals) {
                count += totals.count[code];
                sum += totals.sum[code];
            }
            if (!count) continue;
            if (sum > INT64_MAX) throw Error(MA_EOVERFLOW, "q22 sum overflow");
            out_code.push_back(sorted_codes[code]);
            out_nc.push_back(count);
            out_bal.push_back(static_cast<int64_t>(sum));
        }
        export_batch(
            {arrow::field("cntrycode", arrow::utf8()), arrow::field("numcust", arrow::int64()),
             arrow::field("totacctbal", arrow::int64())},
            {make_str_array(out_code), make_i64_array(out_nc), make_i64_array(out_bal)},
            static_cast<int64_t>(out_code.size()), out_schema, out_array);
    });
}

} // namespace ma::parquet_scan::tpch
