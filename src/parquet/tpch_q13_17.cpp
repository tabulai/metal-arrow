// Fused Parquet-to-Metal query routes for TPC-H Q13–Q17.
// Every function opens and reads its Parquet files on every call, checks what it
// assumes about schemas, values and overflow, runs on the CPU and, where that
// saves time, on the Metal GPU, and returns MA_ENOTSUP if the assumptions do not
// hold. The benchmark then runs an earlier plan.

#include "tpch_stream.hpp"
#include "zstd_text.hpp"
#include "../kernels/tpch_fused.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ma::parquet_scan::tpch {

// ============================================================================
// Q13: How many customers have how many orders, leaving out orders with two words in their comments.
// For the comments the GPU decodes the Zstd sequences, and the lanes rebuild the text and search it. The
// GPU then counts the orders of each customer.
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q13(ma_context* ctx, const char* root,
                                          const char* word1, const char* word2,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (!word1 || !word2) throw Error(MA_EINVAL, "null q13 words");
        const std::string_view w1_sv(word1), w2_sv(word2);

        MappedParquet cust_mp, ord_mp;
        parallel::run_lanes(2, [&](unsigned lane) {
            if (lane == 0) cust_mp = open_table(root, "customer");
            else ord_mp = open_table(root, "orders");
        });
        const int64_t c_rows = cust_mp.num_rows();
        const int64_t o_rows = ord_mp.num_rows();
        if (!c_rows) {
            export_batch(
                {arrow::field("c_count", arrow::int64()), arrow::field("custdist", arrow::int64())},
                {make_i64_array({}), make_i64_array({})}, 0, out_schema, out_array);
            return;
        }
        gpu::require_gpu(ctx, static_cast<uint64_t>(std::max(c_rows, o_rows)));

        const int c_ck_c  = require_col(cust_mp, "c_custkey", PT_INT64);
        const int o_ck_c  = require_col(ord_mp, "o_custkey", PT_INT64);
        const int o_cmt_c = require_col(ord_mp, "o_comment", PT_BYTE_ARRAY);
        require_no_nulls(ord_mp, "o_orderkey");  // the query counts order keys, and this plan counts orders

        int64_t c_min = 0, c_max = 0;
        if (!read_minmax_i64(cust_mp, c_ck_c, c_min, c_max) || c_min <= 0 || c_max > (64ll << 20))
            throw Error(MA_ENOTSUP, "q13 custkey domain outside dense fast path");

        const uint32_t max_ck = static_cast<uint32_t>(c_max);
        const uint64_t cbits_bytes = ((uint64_t(max_ck) >> 5) + 1ull) * 4ull;
        auto cust_pres_buf = gpu::scratch(ctx, cbits_bytes, Fill::unfilled);
        auto* cust_pres = reinterpret_cast<uint32_t*>(mutable_data(cust_pres_buf.get()));
        auto o_excl_buf = gpu::scratch(ctx, std::max<uint64_t>(static_cast<uint64_t>(o_rows), 1ull), Fill::unfilled);
        uint8_t* const o_excl = mutable_data(o_excl_buf.get());

        const uint64_t cust_cnt_bytes = (uint64_t(max_ck) + 1ull) * 4ull;
        auto cust_cnt_buf = gpu::scratch(ctx, cust_cnt_bytes, Fill::device_unfilled);
        std::vector<BufferPtr> bufs;

        // Orders whose comments have been searched, but that are not counted yet: the first one and the end of each page.
        std::mutex finished_mutex;
        std::vector<std::pair<int64_t, int64_t>> finished;
        auto finish = [&](const RowRange& page) {
            const int64_t first = ord_mp.first_row(page);
            std::lock_guard lock(finished_mutex);
            finished.emplace_back(first, first + page.rows);
        };
        // Adds them to the customers' counts.
        auto count_finished = [&](gpu::Batch& batch) {
            std::vector<std::pair<int64_t, int64_t>> pages;
            {
                std::lock_guard lock(finished_mutex);
                pages.swap(finished);
            }
            std::sort(pages.begin(), pages.end());
            for (size_t i = 0; i < pages.size();) {
                const int64_t first = pages[i].first;
                int64_t end = pages[i++].second;
                for (; i < pages.size() && pages[i].first == end; ++i) end = pages[i].second;
                batch.dispatch("ma_q13_count_orders",
                               MAQ13CountParams{static_cast<uint32_t>(first), static_cast<uint32_t>(end - first), max_ck, 0},
                               {gpu::bind_new(bufs[0], ctx), gpu::bind_new(o_excl_buf, ctx), gpu::bind_new(cust_cnt_buf, ctx)},
                               gpu::groups(static_cast<uint64_t>(end - first), MA_GPU_THREADS * 4u));
            }
        };

        het::TextPages comments(ctx, ord_mp, o_cmt_c);
        auto search_text = [&](const RowRange& page, het::TextPages::Text& text, OrderedWords& words) {
            if (!text.next()) return false;
            const size_t begin = text.levels() ? check_v1_all_defined(text.data(), text.size(), page.rows) : 0;
            if (text.levels() && !begin) return false;
            words.start(begin, page.rows, o_excl + ord_mp.first_row(page));
            do {
                if (!words.more(text.data(), text.size())) return false;
            } while (text.next());
            return text.complete() && words.filled(text.size());
        };

        std::unique_ptr<gpu::OverlappedBatch> first_counts;
        auto overlap_q13 = [&](het::DecodeWave& wave) -> bool {
            std::memset(cust_pres, 0, cbits_bytes);
            const int c_nrg = cust_mp.num_row_groups();
            const unsigned lanes = parallel::hardware_lanes();
            std::atomic<int> next_cust{0};
            std::atomic<unsigned> lanes_with_keys{0};
            std::atomic<bool> ok{true}, counting{false};
            wave.run(lanes, [&](unsigned lane) {
                // The other columns come between the two halves of the comments' decoding, while the GPU is busy.
                comments.prepare();
                RowGroupPages pages;
                std::vector<int64_t> cks_fb;
                for (;;) {
                    const int task = next_cust.fetch_add(1, std::memory_order_relaxed);
                    if (task >= c_nrg || !ok.load(std::memory_order_relaxed)) break;
                    const int rg = cust_mp.nth(task);
                    const int64_t n = cust_mp.row_group(rg).num_rows;
                    if (!n) continue;
                    const int64_t* cks = nullptr;
                    if (!open_rg_i64_view(cust_mp, rg, c_ck_c, cks, cks_fb, pages)) {
                        ok = false; break;
                    }
                    uint32_t cur_w = UINT32_MAX, cur_m = 0u;
                    auto flush_w = [&]() -> bool {
                        if (cur_w == UINT32_MAX) return true;
                        const uint32_t prev = std::atomic_ref<uint32_t>(cust_pres[cur_w]).fetch_or(
                            cur_m, std::memory_order_relaxed);
                        cur_w = UINT32_MAX;
                        return (prev & cur_m) == 0u;
                    };
                    for (int64_t i = 0; i < n; ++i) {
                        const int64_t ck = cks[i];
                        if (ck <= 0 || ck > c_max) { ok = false; break; }
                        const uint32_t u = static_cast<uint32_t>(ck);
                        const uint32_t w = u >> 5, m = 1u << (u & 31u);
                        if (w != cur_w) {
                            if (!flush_w()) { ok = false; break; }
                            cur_w = w; cur_m = m;
                        } else {
                            if (cur_m & m) { ok = false; break; }
                            cur_m |= m;
                        }
                    }
                    if (!ok.load(std::memory_order_relaxed) || !flush_w()) { ok = false; break; }
                }
                wave.decode(lane);
                lanes_with_keys.fetch_add(1, std::memory_order_acq_rel);
                OrderedWords words(w1_sv, w2_sv);
                comments.run(
                    [&](const RowRange& page, het::TextPages::Text& text) {
                        const bool found = search_text(page, text, words);
                        if (found) finish(page);
                        return found;
                    },
                    [&](const RowRange& page) {
                        if (read_rg_in_order_str(ord_mp, page, o_cmt_c, o_excl + ord_mp.first_row(page), words, pages))
                            finish(page);
                        else
                            ok = false;
                    });
                // There are no more pages. While the other lanes finish theirs, the GPU counts the orders that are
                // ready. That also wakes it up for the last ones.
                if (lanes_with_keys.load(std::memory_order_acquire) == lanes && !wave.uses_gpu() && ok.load() &&
                    !counting.exchange(true)) {
                    gpu::Batch batch(ctx, /*concurrent=*/true);
                    batch.fill(cust_cnt_buf.get(), 0, cust_cnt_bytes, 0u);
                    count_finished(batch);
                    first_counts = batch.commit_overlapped();
                }
            });
            return ok.load();
        };
        if (!load_columns(ctx, {{&ord_mp, o_ck_c}}, bufs, /*other_us=*/0, overlap_q13))
            throw Error(MA_ENOTSUP, "q13 fast scan unsupported");

        auto hist_buf = gpu::scratch(ctx, uint64_t(MA_Q13_MAX_HIST) * 4ull, Fill::unfilled);
        auto err_buf  = gpu::scratch(ctx, sizeof(uint32_t), Fill::unfilled);
        {
            gpu::Batch batch(ctx, /*concurrent=*/true);
            if (!first_counts) batch.fill(cust_cnt_buf.get(), 0, cust_cnt_bytes, 0u);
            batch.fill(hist_buf.get(), 0, uint64_t(MA_Q13_MAX_HIST) * 4ull, 0u);
            batch.fill(err_buf.get(), 0, sizeof(uint32_t), 0u);
            count_finished(batch);
            batch.barrier();
            batch.dispatch("ma_q13_build_hist", MAQ13HistParams{max_ck, MA_Q13_MAX_HIST},
                           {gpu::bind_new(cust_pres_buf, ctx), gpu::bind_new(cust_cnt_buf, ctx),
                            gpu::bind_new(hist_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           gpu::groups(uint64_t(max_ck) + 1ull, MA_GPU_THREADS * 4u));
            batch.commit_and_wait();
        }
        if (first_counts) first_counts->wait();
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q13 order count per customer >= 1024");
        record_gpu(ctx, o_rows > 0 ? 2 : 1, 0, 0, 0);

        const auto* hist = reinterpret_cast<const uint32_t*>(read(hist_buf.get(), ctx).data);
        std::vector<std::pair<int64_t, int64_t>> rows_out; // (custdist, c_count)
        for (uint32_t c = 0; c < MA_Q13_MAX_HIST; ++c) {
            if (hist[c]) rows_out.emplace_back(static_cast<int64_t>(hist[c]), static_cast<int64_t>(c));
        }
        std::sort(rows_out.begin(), rows_out.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second > b.second;
        });

        std::vector<int64_t> out_cnt(rows_out.size()), out_dist(rows_out.size());
        for (size_t i = 0; i < rows_out.size(); ++i) {
            out_cnt[i]  = rows_out[i].second;
            out_dist[i] = rows_out[i].first;
        }
        export_batch(
            {arrow::field("c_count", arrow::int64()), arrow::field("custdist", arrow::int64())},
            {make_i64_array(out_cnt), make_i64_array(out_dist)},
            static_cast<int64_t>(rows_out.size()), out_schema, out_array);
    });
}

// ============================================================================
// Q14: Revenue of a month, and the part of it that comes from parts in a promotion.
// The lanes classify the parts by key and turn dates and discounts into a factor for each line. The GPU
// adds up the lines.
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q14(ma_context* ctx, const char* root,
                                          const char* promo_prefix,
                                          int32_t start_day, int32_t end_day,
                                          int64_t* out_promo, int64_t* out_total) {
    return api(ctx, [&] {
        if (!promo_prefix || !out_promo || !out_total) throw Error(MA_EINVAL, "null q14 args");
        const std::string_view pfx_sv(promo_prefix);

        MappedParquet part_mp, li_mp;
        parallel::run_lanes(2, [&](unsigned lane) {
            if (lane == 0) li_mp = open_table(root, "lineitem");
            else part_mp = open_table(root, "part");
        });
        const int64_t li_rows = li_mp.num_rows();
        if (!li_rows || !part_mp.num_rows()) {
            *out_promo = 0; *out_total = 0;
            return;
        }
        gpu::require_gpu(ctx, static_cast<uint64_t>(li_rows));

        const int p_pk_c   = require_col(part_mp, "p_partkey", PT_INT64);
        const int p_tp_c   = require_col(part_mp, "p_type", PT_BYTE_ARRAY);
        const int l_pk_c   = require_col(li_mp, "l_partkey", PT_INT64);
        const int l_sd_c   = require_date_i32(li_mp, "l_shipdate");
        const int l_prc_c  = require_decimal_i64(li_mp, "l_extendedprice", 2);
        const int l_disc_c = require_decimal_i64(li_mp, "l_discount", 2);

        int64_t p_min = 0, p_max = 0;
        if (!read_minmax_i64(part_mp, p_pk_c, p_min, p_max) || p_min <= 0 || p_max > (32ll << 20))
            throw Error(MA_ENOTSUP, "q14 partkey domain outside dense fast path");

        const uint32_t max_pk = static_cast<uint32_t>(p_max);
        auto part_cls_buf = gpu::scratch(ctx, uint64_t(max_pk) + 1ull, Fill::unfilled);
        auto l_factor_buf = gpu::scratch(ctx, static_cast<uint64_t>(li_rows), Fill::unfilled);
        auto* part_cls = mutable_data(part_cls_buf.get());
        auto* l_factor = mutable_data(l_factor_buf.get());

        auto overlap_q14 = [&](het::DecodeWave& wave) -> bool {
            wave.zero(part_cls, uint64_t(max_pk) + 1ull);
            const int p_nrg = part_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = p_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            wave.run(lanes, [&](unsigned) {
                RowGroupPages pages;
                std::vector<uint8_t> is_p, in_dt, disc_f;
                std::vector<int64_t> pks;
                for (;;) {
                    const int t = wave.next(next, tot, tot - l_nrg);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < p_nrg) {
                        const int rg = part_mp.nth(t);
                        const int64_t n = part_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (pks.size() < ns) pks.resize(ns);
                        if (is_p.size() < ns) is_p.resize(ns);
                        pages.load(part_mp, rg, {p_pk_c, p_tp_c});
                        if (!read_rg_i64(part_mp, rg, p_pk_c, pks.data(), pages) ||
                            !read_rg_mapped_str(part_mp, rg, p_tp_c, is_p.data(), pages,
                                [pfx_sv](std::string_view sv) -> uint8_t {
                                    return sv.starts_with(pfx_sv) ? 2u : 1u;
                                })) {
                            ok = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            const int64_t pk = pks[i];
                            if (pk <= 0 || pk > p_max) { ok = false; break; }
                            part_cls[pk] = is_p[i];
                        }
                    } else {
                        const int rg = li_mp.nth(t - p_nrg);
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (in_dt.size() < ns) in_dt.resize(ns);
                        if (disc_f.size() < ns) disc_f.resize(ns);
                        pages.load(li_mp, rg, {l_sd_c, l_disc_c});
                        if (!read_rg_mapped_i32(li_mp, rg, l_sd_c, in_dt.data(), pages,
                                [=](int32_t d) { return mask_if(d >= start_day && d < end_day); }) ||
                            !read_rg_mapped_i64(li_mp, rg, l_disc_c, disc_f.data(), pages,
                                [](int64_t v, bool&) { return v >= 0 && v < 100 ? uint8_t(100 - v) : uint8_t(255); }) ||
                            !select_values(in_dt.data(), disc_f.data(), n, 0, 255, l_factor + li_mp.rg_offset(rg))) {
                            ok = false; break;
                        }
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_columns(ctx, {{&li_mp, l_pk_c}, {&li_mp, l_prc_c}}, bufs,
                          /*other_us=*/9.6 * row_group_units(li_mp), overlap_q14))
            throw Error(MA_ENOTSUP, "q14 fast scan unsupported");
        // The class of a part is 1 or 2, a single bit. Fewer bits than parts mean that two have the same key.
        if (simd::count_set_bytes(part_cls, uint64_t(max_pk) + 1ull) != static_cast<uint64_t>(part_mp.num_rows()))
            throw Error(MA_ENOTSUP, "q14 part key twice");

        const uint64_t groups = gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * MA_TPCH_ROUNDS);
        const uint64_t n_simd = groups * MA_GPU_SIMD_GROUPS;
        auto parts_buf = gpu::scratch(ctx, n_simd * 16ull, Fill::unfilled);
        auto err_buf   = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        const MAQ14Params params{static_cast<uint32_t>(li_rows), max_pk};
        {
            gpu::Batch batch(ctx);
            batch.dispatch("ma_q14_join_agg", params,
                           {gpu::bind_new(bufs[0], ctx), gpu::bind_new(bufs[1], ctx),
                            gpu::bind_new(l_factor_buf, ctx), gpu::bind_new(part_cls_buf, ctx),
                            gpu::bind_new(parts_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           groups);
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q14 GPU price overflow");
        record_gpu(ctx, 1, 0, 0, 0);

        const auto* parts = reinterpret_cast<const uint64_t*>(read(parts_buf.get(), ctx).data);
        __uint128_t tot_s = 0, pro_s = 0;
        for (uint64_t s = 0; s < n_simd; ++s) {
            tot_s += parts[s * 2];
            pro_s += parts[s * 2 + 1];
        }
        if (tot_s > INT64_MAX || pro_s > INT64_MAX) throw Error(MA_EOVERFLOW, "q14 revenue exceeds int64");
        *out_total = static_cast<int64_t>(tot_s);
        *out_promo = static_cast<int64_t>(pro_s);
    });
}

// ============================================================================
// Q15: The suppliers with the highest revenue in a quarter.
// The lanes read the suppliers and turn dates and discounts into a factor for each line. The GPU adds up
// the lines by supplier.
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q15(ma_context* ctx, const char* root,
                                          int32_t start_day, int32_t end_day,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        MappedParquet supp_mp, li_mp;
        parallel::run_lanes(2, [&](unsigned lane) {
            if (lane == 0) li_mp = open_table(root, "lineitem");
            else supp_mp = open_table(root, "supplier");
        });
        const int64_t li_rows = li_mp.num_rows();
        const int64_t s_rows  = supp_mp.num_rows();
        if (!li_rows || !s_rows) {
            export_batch(
                {arrow::field("s_suppkey", arrow::int64()), arrow::field("s_name", arrow::utf8()),
                 arrow::field("s_address", arrow::utf8()), arrow::field("s_phone", arrow::utf8()),
                 arrow::field("total_revenue", arrow::int64())},
                {make_i64_array({}), make_str_array({}), make_str_array({}), make_str_array({}), make_i64_array({})},
                0, out_schema, out_array);
            return;
        }
        gpu::require_gpu(ctx, static_cast<uint64_t>(li_rows));

        const int s_sk_c   = require_col(supp_mp, "s_suppkey", PT_INT64);
        StringColumn names(supp_mp, require_col(supp_mp, "s_name", PT_BYTE_ARRAY));
        StringColumn addresses(supp_mp, require_col(supp_mp, "s_address", PT_BYTE_ARRAY));
        StringColumn phones(supp_mp, require_col(supp_mp, "s_phone", PT_BYTE_ARRAY));
        const int l_sk_c   = require_col(li_mp, "l_suppkey", PT_INT64);
        const int l_sd_c   = require_date_i32(li_mp, "l_shipdate");
        const int l_prc_c  = require_decimal_i64(li_mp, "l_extendedprice", 2);
        const int l_disc_c = require_decimal_i64(li_mp, "l_discount", 2);

        int64_t s_min = 0, s_max = 0;
        if (!read_minmax_i64(supp_mp, s_sk_c, s_min, s_max) || s_min <= 0 || s_max > (16ll << 20))
            throw Error(MA_ENOTSUP, "q15 suppkey domain outside dense fast path");

        const uint32_t max_sk = static_cast<uint32_t>(s_max);
        auto l_factor_buf = gpu::scratch(ctx, static_cast<uint64_t>(li_rows), Fill::unfilled);
        auto* l_factor = mutable_data(l_factor_buf.get());
        std::vector<int64_t> s_keys(static_cast<size_t>(s_rows));

        auto overlap_q15 = [&](het::DecodeWave& wave) -> bool {
            // The columns of supplier, then lineitem.
            const int s_nrg = supp_mp.num_row_groups();
            const auto read_supplier = [&](int column, int rg, RowGroupPages& pages) {
                switch (column) {
                    case 0: return read_rg_i64(supp_mp, rg, s_sk_c, s_keys.data() + supp_mp.rg_offset(rg), pages);
                    case 1: return names.add(rg, pages);
                    case 2: return addresses.add(rg, pages);
                    default: return phones.add(rg, pages);
                }
            };
            const int s_tasks = 4 * s_nrg, tasks = s_tasks + li_mp.num_row_groups();
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tasks), parallel::hardware_lanes());
            wave.run(lanes, [&](unsigned) {
                RowGroupPages pages;
                std::vector<uint8_t> in_dt, disc_f;
                for (;;) {
                    const int task = wave.next(next, tasks, s_tasks);
                    if (task >= tasks || !ok.load(std::memory_order_relaxed)) break;
                    if (task < s_tasks) {
                        if (!read_supplier(task / s_nrg, task % s_nrg, pages)) { ok = false; break; }
                        continue;
                    }
                    const int rg = li_mp.nth(task - s_tasks);
                    const int64_t n = li_mp.row_group(rg).num_rows;
                    if (!n) continue;
                    const size_t ns = static_cast<size_t>(n);
                    if (in_dt.size() < ns) in_dt.resize(ns);
                    if (disc_f.size() < ns) disc_f.resize(ns);
                    pages.load(li_mp, rg, {l_sd_c, l_disc_c});
                    if (!read_rg_mapped_i32(li_mp, rg, l_sd_c, in_dt.data(), pages,
                            [=](int32_t d) { return mask_if(d >= start_day && d < end_day); }) ||
                        !read_rg_mapped_i64(li_mp, rg, l_disc_c, disc_f.data(), pages,
                            [](int64_t v, bool&) { return v >= 0 && v < 100 ? uint8_t(100 - v) : uint8_t(255); }) ||
                        !select_values(in_dt.data(), disc_f.data(), n, 0, 255, l_factor + li_mp.rg_offset(rg))) {
                        ok = false; break;
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_columns(ctx, {{&li_mp, l_sk_c}, {&li_mp, l_prc_c}}, bufs,
                          /*other_us=*/7 * row_group_units(li_mp), overlap_q15))
            throw Error(MA_ENOTSUP, "q15 fast scan unsupported");

        auto rev_lo_buf  = gpu::scratch(ctx, (uint64_t(max_sk) + 1ull) * 4ull, Fill::zero);
        auto rev_hi_buf  = gpu::scratch(ctx, (uint64_t(max_sk) + 1ull) * 4ull, Fill::zero);
        auto rev_cnt_buf = gpu::scratch(ctx, (uint64_t(max_sk) + 1ull) * 4ull, Fill::zero);
        auto err_buf     = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        const MAQ15Params params{static_cast<uint32_t>(li_rows), max_sk};
        {
            gpu::Batch batch(ctx);
            batch.dispatch("ma_q15_agg", params,
                           {gpu::bind_new(bufs[0], ctx), gpu::bind_new(bufs[1], ctx),
                            gpu::bind_new(l_factor_buf, ctx), gpu::bind_new(rev_lo_buf, ctx),
                            gpu::bind_new(rev_hi_buf, ctx), gpu::bind_new(rev_cnt_buf, ctx),
                            gpu::bind_new(err_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * MA_TPCH_ROUNDS));
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q15 supplier key or revenue outside fast path");
        record_gpu(ctx, 1, 0, 0, 0);

        const auto* rlo = reinterpret_cast<const uint32_t*>(read(rev_lo_buf.get(), ctx).data);
        const auto* rhi = reinterpret_cast<const uint32_t*>(read(rev_hi_buf.get(), ctx).data);
        const auto* rcnt = reinterpret_cast<const uint32_t*>(read(rev_cnt_buf.get(), ctx).data);
        // The suppliers with the highest revenue.
        uint64_t best_rev = 0;
        std::vector<int64_t> win_sk;
        for (uint32_t sk = 1; sk <= max_sk; ++sk) {
            if (!rcnt[sk]) continue;
            const uint64_t v = uint64_t(rlo[sk]) | (uint64_t(rhi[sk]) << 32);
            if (win_sk.empty() || v > best_rev) { best_rev = v; win_sk.clear(); }
            if (v == best_rev) win_sk.push_back(static_cast<int64_t>(sk));
        }
        if (win_sk.empty()) {
            export_batch(
                {arrow::field("s_suppkey", arrow::int64()), arrow::field("s_name", arrow::utf8()),
                 arrow::field("s_address", arrow::utf8()), arrow::field("s_phone", arrow::utf8()),
                 arrow::field("total_revenue", arrow::int64())},
                {make_i64_array({}), make_str_array({}), make_str_array({}), make_str_array({}), make_i64_array({})},
                0, out_schema, out_array);
            return;
        }
        if (best_rev > static_cast<uint64_t>(INT64_MAX)) throw Error(MA_EOVERFLOW, "q15 max rev overflow");

        // The rows of the winners by key.
        std::vector<std::pair<int64_t, int64_t>> winners;
        for (int64_t i = 0; i < s_rows; ++i)
            if (std::binary_search(win_sk.begin(), win_sk.end(), s_keys[i])) winners.emplace_back(s_keys[i], i);
        std::sort(winners.begin(), winners.end());
        std::vector<int64_t> out_sk;
        std::vector<std::string> out_nm, out_addr, out_ph;
        for (const auto& [key, row] : winners) {
            out_sk.push_back(key);
            out_nm.emplace_back(names[row]);
            out_addr.emplace_back(addresses[row]);
            out_ph.emplace_back(phones[row]);
        }
        const std::vector<int64_t> out_rev(winners.size(), static_cast<int64_t>(best_rev));

        export_batch(
            {arrow::field("s_suppkey", arrow::int64()), arrow::field("s_name", arrow::utf8()),
             arrow::field("s_address", arrow::utf8()), arrow::field("s_phone", arrow::utf8()),
             arrow::field("total_revenue", arrow::int64())},
            {make_i64_array(out_sk), make_str_array(out_nm), make_str_array(out_addr),
             make_str_array(out_ph), make_i64_array(out_rev)},
            static_cast<int64_t>(winners.size()), out_schema, out_array);
    });
}

// ============================================================================
// Q16: Suppliers per brand, type and size of the wanted parts.
// Each lane filters the partsupp row groups that it has decoded and splits the rows into lists by
// part type. One list is small enough to count the suppliers of its groups within the caches.
// ============================================================================
namespace {

// A wanted part's size, brand and type as one number.
struct PartGroup {
    static constexpr uint32_t kSizeBits = 5, kLabelBits = 12;
    static_assert(LabelNumbers::kMax == size_t(1) << kLabelBits);

    static uint32_t pack(uint32_t size, uint32_t brand, uint32_t type) noexcept {
        return size | brand << kSizeBits | type << (kSizeBits + kLabelBits);
    }
    static uint32_t size(uint32_t group) noexcept { return group & ((1u << kSizeBits) - 1); }
    static uint32_t brand(uint32_t group) noexcept { return group >> kSizeBits & (LabelNumbers::kMax - 1); }
    static uint32_t brand_and_size(uint32_t group) noexcept { return group & ((1u << (kSizeBits + kLabelBits)) - 1); }
    static uint32_t type(uint32_t group) noexcept { return group >> (kSizeBits + kLabelBits); }
};

// The partsupp rows of one lane, split into lists. They grow in small blocks, so that appending
// never moves what is there.
class RowLists {
public:
    struct Row { uint32_t group, supplier; };
    static constexpr uint32_t kLists = 256;

    void append(uint32_t list, Row row) {
        Block* block = last_[list];
        if (!block || block->count == kRows) {
            Block* const full = block;
            block = last_[list] = &blocks_.emplace_back();
            block->before = full;
        }
        block->rows[block->count++] = row;
    }

    template <class Visit>
    void for_each(uint32_t list, Visit&& visit) const {
        for (const Block* block = last_[list]; block; block = block->before)
            for (uint32_t i = 0; i < block->count; ++i) visit(block->rows[i]);
    }

private:
    static constexpr uint32_t kRows = 62;
    struct Block {
        Block* before = nullptr;
        uint32_t count = 0;
        std::array<Row, kRows> rows;
    };
    std::deque<Block> blocks_;
    std::array<Block*, kLists> last_{};
};

// A string column with labels[label_of(i)] in row i.
template <class LabelOf>
std::shared_ptr<arrow::Array> repeated_labels(const std::vector<std::string>& labels, int64_t rows, LabelOf&& label_of) {
    // Labels are copied in blocks together with their padding, which the next one overwrites.
    constexpr size_t kBlock = 16;
    size_t longest = 0;
    for (const std::string& label : labels) longest = std::max(longest, label.size());
    const size_t width = (longest + kBlock - 1) / kBlock * kBlock;
    if (longest && size_t(rows) > (INT32_MAX - width) / longest)
        throw Error(MA_ENOTSUP, "labels may exceed the offsets of a string column");
    std::vector<char> padded(labels.size() * width);
    for (size_t k = 0; k < labels.size(); ++k) std::copy(labels[k].begin(), labels[k].end(), padded.begin() + k * width);

    auto offsets = arrow::AllocateBuffer((rows + 1) * int64_t(sizeof(int32_t)));
    auto bytes = arrow::AllocateBuffer(rows * int64_t(longest) + int64_t(width));
    check_arrow(offsets.status());
    check_arrow(bytes.status());
    auto* const offset = reinterpret_cast<int32_t*>((*offsets)->mutable_data());
    uint8_t* const out = (*bytes)->mutable_data();
    int32_t at = 0;
    for (int64_t i = 0; i < rows; ++i) {
        const size_t label = label_of(i);
        offset[i] = at;
        for (size_t k = 0; k < width; k += kBlock) std::memcpy(out + at + k, padded.data() + label * width + k, kBlock);
        at += static_cast<int32_t>(labels[label].size());
    }
    offset[rows] = at;
    return std::make_shared<arrow::StringArray>(rows, std::shared_ptr<arrow::Buffer>(std::move(*offsets)),
                                                std::shared_ptr<arrow::Buffer>(std::move(*bytes)));
}

} // namespace

extern "C" ma_status metal_arrow_tpch_q16(ma_context* ctx, const char* root,
                                          const char* excl_brand, const char* excl_type_prefix,
                                          const int32_t* sizes, uint32_t num_sizes,
                                          const char* excl_w1, const char* excl_w2,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (!excl_brand || !excl_type_prefix || !sizes || !num_sizes || num_sizes > 32u || !excl_w1 || !excl_w2)
            throw Error(MA_EINVAL, "invalid q16 args");
        const std::string_view eb_sv(excl_brand), et_sv(excl_type_prefix);
        const std::string_view ew1_sv(excl_w1), ew2_sv(excl_w2);

        // The wanted sizes in ascending order, and the place of each among them.
        std::vector<int32_t> sorted_sizes(sizes, sizes + num_sizes);
        std::sort(sorted_sizes.begin(), sorted_sizes.end());
        sorted_sizes.erase(std::unique(sorted_sizes.begin(), sorted_sizes.end()), sorted_sizes.end());
        const uint32_t n_sizes = static_cast<uint32_t>(sorted_sizes.size());
        std::array<int8_t, 256> size_lut;
        size_lut.fill(-1);
        for (uint32_t i = 0; i < n_sizes; ++i) {
            if (sorted_sizes[i] < 0 || sorted_sizes[i] >= 256)
                throw Error(MA_ENOTSUP, "q16 size outside 0..255 fast path");
            size_lut[sorted_sizes[i]] = static_cast<int8_t>(i);
        }

        MappedParquet part_mp, supp_mp, ps_mp;
        parallel::run_lanes(3, [&](unsigned lane) {
            if (lane == 0) part_mp = open_table(root, "part");
            else if (lane == 1) supp_mp = open_table(root, "supplier");
            else ps_mp = open_table(root, "partsupp");
        });
        const int64_t ps_rows = ps_mp.num_rows();
        if (!ps_rows || !part_mp.num_rows()) {
            export_batch(
                {arrow::field("p_brand", arrow::utf8()), arrow::field("p_type", arrow::utf8()),
                 arrow::field("p_size", arrow::int32()), arrow::field("supplier_cnt", arrow::int64())},
                {make_str_array({}), make_str_array({}), make_i32_array({}), make_i64_array({})},
                0, out_schema, out_array);
            return;
        }
        gpu::require_gpu(ctx, static_cast<uint64_t>(ps_rows));

        const int p_pk_c  = require_col(part_mp, "p_partkey", PT_INT64);
        const int p_br_c  = require_col(part_mp, "p_brand", PT_BYTE_ARRAY);
        const int p_tp_c  = require_col(part_mp, "p_type", PT_BYTE_ARRAY);
        const int p_sz_c  = require_int_col(part_mp, "p_size");
        const int s_sk_c  = require_col(supp_mp, "s_suppkey", PT_INT64);
        const int s_cmt_c = require_col(supp_mp, "s_comment", PT_BYTE_ARRAY);
        const int ps_pk_c = require_col(ps_mp, "ps_partkey", PT_INT64);
        const int ps_sk_c = require_col(ps_mp, "ps_suppkey", PT_INT64);

        int64_t p_min = 0, p_max = 0, s_min = 0, s_max = 0;
        if (!read_minmax_i64(part_mp, p_pk_c, p_min, p_max) || p_min <= 0 || p_max > (32ll << 20))
            throw Error(MA_ENOTSUP, "q16 partkey domain outside dense fast path");
        if (!read_minmax_i64(supp_mp, s_sk_c, s_min, s_max) || (supp_mp.num_rows() && s_min <= 0) || s_max > (16ll << 20))
            throw Error(MA_ENOTSUP, "q16 suppkey domain outside dense fast path");

        // For each part key: 0, or 1 + the PartGroup of a wanted part.
        const uint64_t max_pk = static_cast<uint64_t>(p_max), max_sk = static_cast<uint64_t>(s_max);
        auto part_group_buf = gpu::scratch(ctx, (max_pk + 1) * sizeof(uint32_t), Fill::unfilled);
        auto* part_group = reinterpret_cast<uint32_t*>(mutable_data(part_group_buf.get()));
        parallel_zero(part_group, (max_pk + 1) * sizeof(uint32_t));
        std::vector<uint64_t> excluded(max_sk / 64 + 1, 0);  // one bit per supplier key
        LabelNumbers brand_numbers, type_numbers;
        brand_numbers.prepare(part_mp, p_br_c);
        type_numbers.prepare(part_mp, p_tp_c);

        RowGroupQueue queue({{&part_mp, {p_pk_c, p_sz_c, p_br_c, p_tp_c}},
                             {&supp_mp, {s_sk_c, s_cmt_c}},
                             {&ps_mp, {ps_pk_c, ps_sk_c}, /*waits=*/true}}, /*slow_first=*/2);
        const unsigned lanes = parallel::hardware_lanes();
        std::vector<std::unique_ptr<RowLists>> lane_lists(lanes);
        std::atomic<int> parts_left{part_mp.num_row_groups()};
        std::atomic<bool> ok{true};

        // A lane's memory for the columns of one row group.
        struct Columns {
            std::vector<int64_t> keys, suppliers;
            std::vector<int8_t> sizes;
            std::vector<uint8_t> match;
            std::vector<uint16_t> brands, types;
            std::vector<uint32_t> rows;
            void reserve(size_t n) {
                if (rows.size() >= n) return;
                sizes.resize(n);
                match.resize(n);
                brands.resize(n);
                types.resize(n);
                rows.resize(n);
            }
        };
        auto read_suppliers = [&](int rg, RowGroupPages& pages, Columns& c) {
            const int64_t n = supp_mp.row_group(rg).num_rows;
            const int64_t* keys = nullptr;
            OrderedWords words(ew1_sv, ew2_sv);
            if (!open_rg_i64_view(supp_mp, rg, s_sk_c, keys, c.keys, pages) ||
                !read_rg_in_order_str(supp_mp, rg, s_cmt_c, c.match.data(), words, pages)) return false;
            for (int64_t i = 0; i < n; ++i) {
                if (!c.match[i]) continue;
                if (keys[i] <= 0 || keys[i] > s_max) return false;
                std::atomic_ref<uint64_t>(excluded[size_t(keys[i]) / 64])
                    .fetch_or(uint64_t(1) << (keys[i] % 64), std::memory_order_relaxed);
            }
            return true;
        };
        auto read_parts = [&](int rg, RowGroupPages& pages, Columns& c) {
            const int64_t n = part_mp.row_group(rg).num_rows;
            const int64_t* keys = nullptr;
            const auto wanted_size = [&](int64_t size) { return size >= 0 && size < 256 ? size_lut[size] : int8_t(-1); };
            const auto wanted_brand = [&](std::string_view brand) {
                return brand == eb_sv ? LabelNumbers::kNone : brand_numbers.get(brand);
            };
            const auto wanted_type = [&](std::string_view type) {
                return type.starts_with(et_sv) ? LabelNumbers::kNone : type_numbers.get(type);
            };
            if (!open_rg_i64_view(part_mp, rg, p_pk_c, keys, c.keys, pages) ||
                !read_rg_mapped_int(part_mp, rg, p_sz_c, c.sizes.data(), pages, wanted_size) ||
                !read_rg_mapped_str(part_mp, rg, p_br_c, c.brands.data(), pages, wanted_brand) ||
                !read_rg_mapped_str(part_mp, rg, p_tp_c, c.types.data(), pages, wanted_type)) return false;
            const int8_t* const size = c.sizes.data();
            const uint16_t *const brand = c.brands.data(), *const type = c.types.data();
            const size_t count = select_rows(n, c.rows.data(), [=](int64_t i) {
                return (size[i] >= 0) & (brand[i] != LabelNumbers::kNone) & (type[i] != LabelNumbers::kNone);
            });
            for (size_t k = 0; k < count; ++k) {
                const uint32_t i = c.rows[k];
                if (keys[i] <= 0 || keys[i] > p_max) return false;
                const uint32_t group = 1 + PartGroup::pack(uint32_t(size[i]), brand[i], type[i]);
                const uint32_t before = std::atomic_ref<uint32_t>(part_group[keys[i]]).exchange(group, std::memory_order_relaxed);
                if (before && before != group) return false;  // one key in two groups
            }
            return true;
        };
        auto filter_rows = [&](int rg, RowGroupPages& pages, Columns& c, RowLists& lists) {
            const int64_t n = ps_mp.row_group(rg).num_rows;
            const int64_t *parts = nullptr, *suppliers = nullptr;
            if (!open_rg_i64_view(ps_mp, rg, ps_pk_c, parts, c.keys, pages) ||
                !open_rg_i64_view(ps_mp, rg, ps_sk_c, suppliers, c.suppliers, pages)) return false;
            const auto group_of = [&](int64_t i) {
                const uint64_t key = static_cast<uint64_t>(parts[i]);
                return part_group[key <= max_pk ? key : 0];
            };
            const size_t count = select_rows(n, c.rows.data(), [&](int64_t i) { return group_of(i) != 0; });
            for (size_t k = 0; k < count; ++k) {
                const uint32_t group = group_of(c.rows[k]) - 1;
                const uint64_t supplier = static_cast<uint64_t>(suppliers[c.rows[k]]);
                if (supplier == 0 || supplier > max_sk) return false;
                lists.append(PartGroup::type(group) % RowLists::kLists, {group, static_cast<uint32_t>(supplier)});
            }
            return true;
        };

        RowGroupStream<> stream;
        parallel::run_lanes(queue.lanes(), [&](unsigned lane) {
            lane_lists[lane] = std::make_unique<RowLists>();
            Columns c;
            stream_when_ready(
                stream, ok, [&](RowGroupRequest& request, bool no_wait) { return queue.take(request, no_wait); },
                [&](const RowGroupRequest& request) {
                    return request.file != &ps_mp || !parts_left.load(std::memory_order_acquire);
                },
                [&](const RowGroupRequest& request, RowGroupPages& pages) {
                    const int rg = request.row_group;
                    c.reserve(static_cast<size_t>(request.file->row_group(rg).num_rows));
                    if (request.file == &supp_mp) return read_suppliers(rg, pages, c);
                    if (request.file == &ps_mp) return filter_rows(rg, pages, c, *lane_lists[lane]);
                    if (!read_parts(rg, pages, c)) return false;
                    parts_left.fetch_sub(1, std::memory_order_release);
                    return true;
                });
        });
        if (!ok) throw Error(MA_ENOTSUP, "q16 fast scan unsupported");

        // In the output the groups go by brand, type and size.
        std::vector<uint32_t> brand_rank, type_rank;
        const std::vector<std::string> brands = brand_numbers.sorted(brand_rank), types = type_numbers.sorted(type_rank);
        const uint32_t n_brands = static_cast<uint32_t>(brands.size()), n_types = static_cast<uint32_t>(types.size());
        const uint64_t n_groups = uint64_t(n_brands) * n_types * n_sizes;
        if (n_groups > (1ull << 20)) throw Error(MA_ENOTSUP, "q16 category count outside fast path");

        std::vector<uint32_t> supplier_count(n_groups, 0);
        const uint32_t n_lists = n_groups ? std::min(n_types, RowLists::kLists) : 0;
        std::atomic<uint32_t> next_list{0};
        parallel::run_lanes(std::min(lanes, n_lists), [&](unsigned) {
            // Suppliers that do not count (again). Those that are excluded never do.
            std::vector<uint64_t> seen = excluded;
            // The groups of a list: every kLists-th type, with all brands and sizes.
            const uint32_t per_type = PartGroup::pack(0, n_brands, 0);
            const uint32_t local_groups = ((n_types - 1) / RowLists::kLists + 1) * per_type;
            const auto local = [&](uint32_t group) {
                return PartGroup::type(group) / RowLists::kLists * per_type + PartGroup::brand_and_size(group);
            };
            std::vector<uint32_t> end(local_groups), suppliers;
            for (uint32_t list; (list = next_list.fetch_add(1, std::memory_order_relaxed)) < n_lists;) {
                const auto for_each_row = [&](auto&& visit) {
                    for (const auto& lists : lane_lists)
                        if (lists) lists->for_each(list, visit);
                };
                // Brings the rows of each group together.
                std::fill(end.begin(), end.end(), 0);
                for_each_row([&](RowLists::Row row) { ++end[local(row.group)]; });
                uint32_t total = 0;
                for (uint32_t& e : end) total += std::exchange(e, total);
                if (suppliers.size() < total) suppliers.resize(total);
                for_each_row([&](RowLists::Row row) { suppliers[end[local(row.group)]++] = row.supplier; });

                uint32_t begin = 0;
                for (uint32_t g = 0; g < local_groups; ++g) {
                    uint32_t distinct = 0;
                    for (uint32_t i = begin; i < end[g]; ++i) {
                        uint64_t& word = seen[suppliers[i] / 64];
                        const uint64_t bit = uint64_t(1) << (suppliers[i] % 64);
                        distinct += !(word & bit);
                        word |= bit;
                    }
                    for (uint32_t i = begin; i < end[g]; ++i) seen[suppliers[i] / 64] = excluded[suppliers[i] / 64];
                    begin = end[g];
                    if (!distinct) continue;
                    const uint32_t type = g / per_type * RowLists::kLists + list, rest = g % per_type;
                    supplier_count[(uint64_t(brand_rank[PartGroup::brand(rest)]) * n_types + type_rank[type]) * n_sizes +
                                   PartGroup::size(rest)] = distinct;
                }
            }
        });

        // Most suppliers first, and equal counts in the order of the groups.
        const uint32_t most = supplier_count.empty() ? 0 : *std::max_element(supplier_count.begin(), supplier_count.end());
        std::vector<uint32_t> place(size_t(most) + 1, 0);
        for (const uint32_t count : supplier_count) ++place[count];
        place[0] = 0;
        uint32_t n_out = 0;
        for (uint32_t count = most; count > 0; --count) n_out += std::exchange(place[count], n_out);
        std::vector<uint32_t> order(n_out);
        for (uint32_t g = 0; g < n_groups; ++g)
            if (const uint32_t count = supplier_count[g]) order[place[count]++] = g;

        const int64_t rows = static_cast<int64_t>(n_out);
        const auto brand_column = repeated_labels(brands, rows, [&](int64_t i) { return order[i] / n_sizes / n_types; });
        const auto type_column = repeated_labels(types, rows, [&](int64_t i) { return order[i] / n_sizes % n_types; });
        std::vector<int32_t> out_size(n_out);
        std::vector<int64_t> out_count(n_out);
        for (uint32_t i = 0; i < n_out; ++i) {
            out_size[i] = sorted_sizes[order[i] % n_sizes];
            out_count[i] = supplier_count[order[i]];
        }
        export_batch(
            {arrow::field("p_brand", arrow::utf8()), arrow::field("p_type", arrow::utf8()),
             arrow::field("p_size", arrow::int32()), arrow::field("supplier_cnt", arrow::int64())},
            {brand_column, type_column, make_i32_array(out_size), make_i64_array(out_count)}, rows, out_schema, out_array);
    });
}

// ============================================================================
// Q17: Revenue from small quantities of one brand's parts in one container.
// The lanes number the wanted parts and read the quantities. The GPU collects the lines of these parts
// with sums for their averages, then adds up the lines far below the average.
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q17(ma_context* ctx, const char* root,
                                          const char* brand, const char* container,
                                          int64_t* out_sum_cents, uint32_t* out_count) {
    return api(ctx, [&] {
        if (!brand || !container || !out_sum_cents || !out_count) throw Error(MA_EINVAL, "null q17 args");
        const std::string_view br_sv(brand), cn_sv(container);

        MappedParquet part_mp, li_mp;
        parallel::run_lanes(2, [&](unsigned lane) {
            if (lane == 0) li_mp = open_table(root, "lineitem");
            else part_mp = open_table(root, "part");
        });
        const int64_t li_rows = li_mp.num_rows();
        if (!li_rows || !part_mp.num_rows()) {
            *out_sum_cents = 0; *out_count = 0;
            return;
        }
        gpu::require_gpu(ctx, static_cast<uint64_t>(li_rows));

        const int p_pk_c  = require_col(part_mp, "p_partkey", PT_INT64);
        const int p_br_c  = require_col(part_mp, "p_brand", PT_BYTE_ARRAY);
        const int p_cn_c  = require_col(part_mp, "p_container", PT_BYTE_ARRAY);
        const int l_pk_c  = require_col(li_mp, "l_partkey", PT_INT64);
        const int l_qty_c = require_decimal_i64(li_mp, "l_quantity", 2);
        const int l_prc_c = require_decimal_i64(li_mp, "l_extendedprice", 2);

        int64_t p_min = 0, p_max = 0;
        if (!read_minmax_i64(part_mp, p_pk_c, p_min, p_max) || p_min <= 0 || p_max > (32ll << 20))
            throw Error(MA_ENOTSUP, "q17 partkey domain outside dense fast path");

        const uint32_t max_pk = static_cast<uint32_t>(p_max);
        auto part_id_buf = gpu::scratch(ctx, (uint64_t(max_pk) + 1ull) * 2ull, Fill::unfilled);
        auto l_qty_buf   = gpu::scratch(ctx, static_cast<uint64_t>(li_rows), Fill::unfilled);
        auto* part_id = reinterpret_cast<uint16_t*>(mutable_data(part_id_buf.get()));
        auto* l_qty   = mutable_data(l_qty_buf.get());
        std::atomic<uint32_t> next_pid{0};

        auto overlap_q17 = [&](het::DecodeWave& wave) -> bool {
            wave.zero(part_id, (uint64_t(max_pk) + 1ull) * 2ull);
            const int p_nrg = part_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = p_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            wave.run(lanes, [&](unsigned) {
                RowGroupPages pages;
                std::vector<uint8_t> b_ok, c_ok;
                std::vector<int64_t> pks;
                for (;;) {
                    const int t = wave.next(next, tot, tot - l_nrg);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < p_nrg) {
                        const int rg = part_mp.nth(t);
                        const int64_t n = part_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (pks.size() < ns) pks.resize(ns);
                        if (b_ok.size() < ns) b_ok.resize(ns);
                        if (c_ok.size() < ns) c_ok.resize(ns);
                        pages.load(part_mp, rg, {p_pk_c, p_br_c, p_cn_c});
                        const bool r1 = read_rg_i64(part_mp, rg, p_pk_c, pks.data(), pages);
                        const bool r2 = r1 && read_rg_mapped_str(part_mp, rg, p_br_c, b_ok.data(), pages,
                            [br_sv](std::string_view sv) -> uint8_t { return sv == br_sv ? 1u : 0u; });
                        const bool r3 = r2 && read_rg_mapped_str(part_mp, rg, p_cn_c, c_ok.data(), pages,
                            [cn_sv](std::string_view sv) -> uint8_t { return sv == cn_sv ? 1u : 0u; });
                        if (!r3) { ok = false; break; }
                        uint32_t loc_cnt = 0;
                        for (int64_t i = 0; i < n; ++i) loc_cnt += (b_ok[i] & c_ok[i]);
                        if (!loc_cnt) continue;
                        uint32_t pid = next_pid.fetch_add(loc_cnt, std::memory_order_relaxed) + 1u;
                        if (pid + loc_cnt > 65535u) { ok = false; break; }
                        for (int64_t i = 0; i < n; ++i) {
                            if (!(b_ok[i] & c_ok[i])) continue;
                            const int64_t pk = pks[i];
                            if (pk <= 0 || pk > p_max || !set_once(part_id[pk], static_cast<uint16_t>(pid++))) {
                                ok = false; break;
                            }
                        }
                    } else {
                        const int rg = li_mp.nth(t - p_nrg);
                        if (!read_rg_mapped_i64(li_mp, rg, l_qty_c, l_qty + li_mp.rg_offset(rg), pages,
                                [](int64_t v, bool& valid) -> uint8_t {
                                    if (v < 0 || (v % 100) != 0 || (v / 100) > 255) { valid = false; return 0u; }
                                    return static_cast<uint8_t>(v / 100);
                                })) {
                            ok = false; break;
                        }
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_columns(ctx, {{&li_mp, l_pk_c}, {&li_mp, l_prc_c}}, bufs,
                          /*other_us=*/4.6 * row_group_units(li_mp), overlap_q17))
            throw Error(MA_ENOTSUP, "q17 fast scan unsupported");

        const uint32_t num_parts = next_pid.load(std::memory_order_relaxed);
        if (!num_parts) {
            *out_sum_cents = 0; *out_count = 0;
            return;
        }
        const uint32_t max_cand = static_cast<uint32_t>(std::min<int64_t>(li_rows, std::max<int64_t>(li_rows / 64, 65536)));
        auto sum_qty_buf  = gpu::scratch(ctx, (uint64_t(num_parts) + 1ull) * 4ull, Fill::zero);
        auto cnt_qty_buf  = gpu::scratch(ctx, (uint64_t(num_parts) + 1ull) * 4ull, Fill::zero);
        auto cand_pq_buf  = gpu::scratch(ctx, uint64_t(max_cand) * 4ull, Fill::unfilled);
        auto cand_prc_buf = gpu::scratch(ctx, uint64_t(max_cand) * 4ull, Fill::unfilled);
        auto cand_cnt_buf = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        auto err_buf      = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);

        const MAQ17Pass1Params p1{static_cast<uint32_t>(li_rows), max_pk, max_cand, 0u};
        {
            gpu::Batch batch(ctx);
            batch.dispatch("ma_q17_pass1", p1,
                           {gpu::bind_new(bufs[0], ctx), gpu::bind_new(bufs[1], ctx),
                            gpu::bind_new(l_qty_buf, ctx), gpu::bind_new(part_id_buf, ctx),
                            gpu::bind_new(sum_qty_buf, ctx), gpu::bind_new(cnt_qty_buf, ctx),
                            gpu::bind_new(cand_pq_buf, ctx), gpu::bind_new(cand_prc_buf, ctx),
                            gpu::bind_new(cand_cnt_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * MA_TPCH_ROUNDS));
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q17 pass1 overflow or cap exceeded");

        const uint32_t n_cand = gpu::word(cand_cnt_buf, ctx);
        if (n_cand > UINT32_MAX / 255) throw Error(MA_ENOTSUP, "q17 quantities may exceed 32 bits");
        if (!n_cand) {
            record_gpu(ctx, 1, 0, 0, 0);
            *out_sum_cents = 0; *out_count = 0;
            return;
        }
        auto tot_lo_buf   = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        auto tot_hi_buf   = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        auto match_c_buf  = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        const MAQ17Pass2Params p2{n_cand, 0u};
        {
            gpu::Batch batch(ctx);
            batch.dispatch("ma_q17_pass2", p2,
                           {gpu::bind_new(cand_pq_buf, ctx), gpu::bind_new(cand_prc_buf, ctx),
                            gpu::bind_new(sum_qty_buf, ctx), gpu::bind_new(cnt_qty_buf, ctx),
                            gpu::bind_new(tot_lo_buf, ctx), gpu::bind_new(tot_hi_buf, ctx),
                            gpu::bind_new(match_c_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           gpu::groups(n_cand, MA_GPU_THREADS));
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q17 pass2 overflow");
        record_gpu(ctx, 2, 0, 0, 0);

        const uint64_t cents = uint64_t(gpu::word(tot_lo_buf, ctx)) | (uint64_t(gpu::word(tot_hi_buf, ctx)) << 32);
        if (cents > static_cast<uint64_t>(INT64_MAX)) throw Error(MA_EOVERFLOW, "q17 cents overflow");
        *out_sum_cents = static_cast<int64_t>(cents);
        *out_count = gpu::word(match_c_buf, ctx);
    });
}

} // namespace ma::parquet_scan::tpch
