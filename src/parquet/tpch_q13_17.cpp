// Fused Parquet-to-Metal query routes for TPC-H Q13–Q17.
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
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ma::parquet_scan::tpch {

// ============================================================================
// Q13: GPU wide Zstd o_custkey (~20 ms, hidden!) || CPU NEON o_comment + c_custkey
//      + GPU ma_q13_count_orders + TG-SRAM ma_q13_build_hist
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

        int64_t c_min = 0, c_max = 0;
        if (!read_minmax_i64(cust_mp, c_ck_c, c_min, c_max) || c_min <= 0 || c_max > (64ll << 20))
            throw Error(MA_ENOTSUP, "q13 custkey domain outside dense fast path");

        const uint32_t max_ck = static_cast<uint32_t>(c_max);
        const uint64_t cbits_bytes = ((uint64_t(max_ck) >> 5) + 1ull) * 4ull;
        auto cust_pres_buf = gpu::scratch(ctx, cbits_bytes, Fill::unfilled);
        auto* cust_pres = reinterpret_cast<uint32_t*>(mutable_data(cust_pres_buf.get()));

        // Workers drain the comment queue before taking customer groups. Submit
        // decoded comments to Metal in completion order while keys decompress.
        const int o_nrg = ord_mp.num_row_groups();
        const bool can_gpu_scan = (o_rows > 0 && w1_sv.size() >= 4 && w1_sv.size() <= 32 &&
                                   !w2_sv.empty() && w2_sv.size() <= 32 &&
                                   ord_mp.column(o_cmt_c).repetition_type != 2);
        struct CmtRgPlan {
            int rg = -1;
            int64_t rows = 0;
            uint64_t buf_off = 0;
            uint32_t uncomp_len = 0;
            uint32_t comp_len = 0;
            size_t data_off = 0;
            int32_t codec = 0;
            uint8_t rep_type = 0;
        };
        std::vector<CmtRgPlan> cmt_plans;
        uint64_t tot_cmt_buf = 0;
        bool use_gpu_scan = can_gpu_scan;
        if (use_gpu_scan) {
            const uint8_t rep_type = static_cast<uint8_t>(ord_mp.column(o_cmt_c).repetition_type);
            std::vector<CmtRgPlan> raw_plans(static_cast<size_t>(o_nrg));
            std::vector<uint8_t> plan_valid(static_cast<size_t>(o_nrg), 0);
            std::atomic<bool> probe_ok{true};
            std::atomic<int> next_p{0};
            const unsigned planes = std::min<unsigned>(static_cast<unsigned>(std::max(o_nrg, 1)), parallel::hardware_lanes());
            parallel::run_lanes(planes, [&](unsigned) {
                uint8_t hdr_tmp[512];
                for (;;) {
                    const int rg = next_p.fetch_add(1, std::memory_order_relaxed);
                    if (rg >= o_nrg || !probe_ok.load(std::memory_order_relaxed)) break;
                    const int64_t n = ord_mp.row_group(rg).num_rows;
                    if (!n) continue;
                    const auto& cm = ord_mp.row_group(rg).columns[o_cmt_c];
                    if (cm.has_dict_offset || (cm.codec != CODEC_ZSTD && cm.codec != CODEC_UNCOMPRESSED) ||
                        cm.total_compressed_size <= 0) {
                        probe_ok = false; break;
                    }
                    const size_t off = static_cast<size_t>(cm.data_page_offset);
                    const size_t csz = static_cast<size_t>(cm.total_compressed_size);
                    const uint8_t* ptr = ord_mp.slice_ptr(off, std::min<size_t>(sizeof(hdr_tmp), csz));
                    if (!ptr) {
                        const size_t pr = std::min<size_t>(sizeof(hdr_tmp), csz);
                        if (!ord_mp.pread_exact(off, hdr_tmp, pr)) { probe_ok = false; break; }
                        ptr = hdr_tmp;
                    }
                    PageHeader ph{};
                    if (!parse_page_header(ptr, std::min<size_t>(sizeof(hdr_tmp), csz), ph) ||
                        ph.type != PAGE_DATA_V1 || ph.num_values != n || ph.encoding != ENC_PLAIN ||
                        ph.hdr_len + static_cast<size_t>(ph.compressed_size) != csz ||
                        (rep_type == 1 && ph.def_level_encoding != ENC_RLE)) {
                        probe_ok = false; break;
                    }
                    raw_plans[rg] = {rg, n, 0ull, static_cast<uint32_t>(ph.uncompressed_size),
                                     static_cast<uint32_t>(ph.compressed_size),
                                     off + ph.hdr_len, cm.codec, rep_type};
                    plan_valid[rg] = 1;
                }
            });
            if (!probe_ok.load()) {
                use_gpu_scan = false;
            } else {
                cmt_plans.reserve(static_cast<size_t>(o_nrg));
                for (int rg = 0; rg < o_nrg; ++rg) if (plan_valid[rg]) cmt_plans.push_back(raw_plans[rg]);
            }
            if (cmt_plans.empty()) {
                use_gpu_scan = false;
            } else {
                // Every RG starts on a 2048B boundary (= 32 * 64B = 1 uint32 word of chunk_bits -> 100% disjoint!),
                // enabling OUT-OF-ORDER completion-order submission to GPU with ZERO E-core stalls!
                const size_t N = cmt_plans.size();
                for (size_t i = 0; i < N; ++i) {
                    tot_cmt_buf = (tot_cmt_buf + 2047ull) & ~2047ull;
                    cmt_plans[i].buf_off = tot_cmt_buf;
                    tot_cmt_buf += (uint64_t(cmt_plans[i].uncomp_len) + 63ull) & ~63ull;
                }
                tot_cmt_buf = (tot_cmt_buf + 2047ull) & ~2047ull;
            }
        }

        BufferPtr ocmt_buf, rg_desc_buf, chunk_bits_buf, tg_rows_buf, excl_list_buf, excl_cnt_buf, o_excl_buf;
        uint8_t* ocmt_ptr = nullptr;
        MAQ13RgDesc* rg_desc_ptr = nullptr;
        uint8_t* o_excl = nullptr;
        const uint64_t cbits_u32_cnt = use_gpu_scan ? (((tot_cmt_buf >> 6) + 31ull) >> 5) : 0ull;
        const uint32_t max_excl = use_gpu_scan
            ? static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(static_cast<uint64_t>(o_rows) / 4ull + 4096ull, 65536ull), 64ull << 20))
            : 0u;
        if (use_gpu_scan) {
            ocmt_buf       = gpu::scratch(ctx, tot_cmt_buf + 64ull, Fill::unfilled);
            rg_desc_buf    = gpu::scratch(ctx, uint64_t(cmt_plans.size()) * sizeof(MAQ13RgDesc), Fill::unfilled);
            chunk_bits_buf = gpu::scratch(ctx, std::max<uint64_t>(cbits_u32_cnt * 4ull, 16ull), Fill::device_unfilled);
            tg_rows_buf    = gpu::scratch(ctx, uint64_t(cmt_plans.size()) * MA_Q13_WALK_TGS_PER_RG * 4ull, Fill::device_unfilled);
            excl_list_buf  = gpu::scratch(ctx, uint64_t(max_excl) * 8ull, Fill::device_unfilled);
            excl_cnt_buf   = gpu::scratch(ctx, sizeof(uint32_t), Fill::device_unfilled);
            ocmt_ptr       = mutable_data(ocmt_buf.get());
            rg_desc_ptr    = reinterpret_cast<MAQ13RgDesc*>(mutable_data(rg_desc_buf.get()));
        } else {
            o_excl_buf = gpu::scratch(ctx, std::max<uint64_t>(static_cast<uint64_t>(o_rows), 1ull), Fill::unfilled);
            o_excl     = mutable_data(o_excl_buf.get());
        }

        const uint64_t cust_cnt_bytes = (uint64_t(max_ck) + 1ull) * 4ull;
        auto cust_cnt_buf = gpu::scratch(ctx, cust_cnt_bytes, Fill::device_unfilled);
        auto hist_buf     = gpu::scratch(ctx, uint64_t(MA_Q13_MAX_HIST) * 4ull, Fill::unfilled);
        auto scan_err_buf = gpu::scratch(ctx, sizeof(uint32_t), Fill::unfilled);
        auto err_buf      = gpu::scratch(ctx, sizeof(uint32_t), Fill::unfilled);
        const MAQ13HistParams hp{max_ck, MA_Q13_MAX_HIST};
        const MAQ13CountParams cp_all{static_cast<uint32_t>(o_rows), max_ck};

        MAQ13FindW1Params f_base{};
        MAQ13ScanParams sp_base{};
        if (use_gpu_scan) {
            f_base.w1_len = static_cast<uint32_t>(w1_sv.size());
            std::memcpy(&f_base.w1_u32, w1_sv.data(), 4);
            std::memcpy(f_base.w1_words, w1_sv.data(), w1_sv.size());
            sp_base.max_custkey = max_ck;
            sp_base.w1_len      = static_cast<uint32_t>(w1_sv.size());
            sp_base.w2_len      = static_cast<uint32_t>(w2_sv.size());
            sp_base.reserved    = max_excl;
            std::memcpy(sp_base.w1_words, w1_sv.data(), w1_sv.size());
            std::memcpy(sp_base.w2_words, w2_sv.data(), w2_sv.size());
        }

        std::vector<BufferPtr> bufs;
        const size_t total_rgs = use_gpu_scan ? cmt_plans.size() : 0u;
        std::mutex submit_mu;
        size_t done_rgs = 0;
        size_t submitted_rgs = 0;
        uint32_t dispatches = 0;

        auto submit_range_locked = [&](size_t beg, size_t cnt) {
            if (!cnt) return;
            constexpr uint32_t kTgsPerRg = 64u;
            MAQ13FindW1Params fp = f_base;
            fp.byte_base   = static_cast<uint64_t>(beg);
            fp.n_words     = static_cast<uint32_t>(cnt);
            fp.batch_bytes = kTgsPerRg;
            MAQ13ScanParams sp = sp_base;
            sp.rg_start = static_cast<uint32_t>(beg);
            sp.rg_count = static_cast<uint32_t>(cnt);
            gpu::Batch b(ctx);
            if (beg == 0) {
                b.fill(cust_cnt_buf.get(), 0, cust_cnt_bytes, 0u);
                b.fill(chunk_bits_buf.get(), 0, std::max<uint64_t>(cbits_u32_cnt * 4ull, 16ull), 0u);
                b.fill(excl_cnt_buf.get(), 0, sizeof(uint32_t), 0u);
                b.fill(scan_err_buf.get(), 0, sizeof(uint32_t), 0u);
                b.fill(hist_buf.get(), 0, uint64_t(MA_Q13_MAX_HIST) * 4ull, 0u);
                b.fill(err_buf.get(), 0, sizeof(uint32_t), 0u);
            }
            b.dispatch("ma_q13_find_w1_rgs", fp,
                       {gpu::bind_new(rg_desc_buf, ctx), gpu::bind_new(ocmt_buf, ctx),
                        gpu::bind_new(chunk_bits_buf, ctx)},
                       static_cast<uint64_t>(cnt) * kTgsPerRg);
            b.dispatch("ma_q13_walk_chunk", sp,
                       {gpu::bind_new(rg_desc_buf, ctx), gpu::bind_new(ocmt_buf, ctx),
                        gpu::bind_new(chunk_bits_buf, ctx), gpu::bind_new(tg_rows_buf, ctx),
                        gpu::bind_new(excl_list_buf, ctx), gpu::bind_new(excl_cnt_buf, ctx),
                        gpu::bind_new(scan_err_buf, ctx)},
                       static_cast<uint64_t>(cnt) * MA_Q13_WALK_TGS_PER_RG);
            dispatches += 2;
            b.commit_async({scan_err_buf.get()});
            submitted_rgs = beg + cnt;
        };

        auto overlap_q13 = [&]() -> bool {
            parallel_zero(cust_pres, cbits_bytes);
            const int c_nrg = cust_mp.num_row_groups();
            const int n_cmt = use_gpu_scan ? static_cast<int>(cmt_plans.size()) : o_nrg;
            std::atomic<int> next_cmt{0};
            std::atomic<int> next_cust{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(std::max(n_cmt + c_nrg, 1)), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rsc, dsc, psc;
                std::vector<int64_t> cks_fb;
                std::vector<uint32_t> hits;
                hits.reserve(2048);
                for (;;) {
                    if (!ok.load(std::memory_order_relaxed)) break;
                    const int t = next_cmt.fetch_add(1, std::memory_order_relaxed);
                    if (t >= n_cmt) break;
                    if (use_gpu_scan) {
                        const auto& pl = cmt_plans[t];
                        const uint8_t* src = ord_mp.slice_ptr(pl.data_off, pl.comp_len);
                        if (!src) {
                            if (rsc.size() < pl.comp_len) rsc.resize(pl.comp_len);
                            if (!ord_mp.pread_exact(pl.data_off, rsc.data(), pl.comp_len)) { ok = false; break; }
                            src = rsc.data();
                        }
                        uint8_t* dst = ocmt_ptr + pl.buf_off;
                        if (pl.codec == CODEC_ZSTD) {
                            const size_t dec = ZSTD_decompressDCtx(thread_dctx(), dst, pl.uncomp_len, src, pl.comp_len);
                            if (ZSTD_isError(dec) || dec != pl.uncomp_len) { ok = false; break; }
                        } else {
                            if (pl.comp_len != pl.uncomp_len) { ok = false; break; }
                            std::memcpy(dst, src, pl.uncomp_len);
                        }
                        size_t skip = 0;
                        if (pl.rep_type == 1) {
                            skip = check_v1_all_defined(dst, pl.uncomp_len, pl.rows);
                            if (!skip) { ok = false; break; }
                        }
                        const MAQ13RgDesc desc{
                            pl.buf_off + skip,
                            static_cast<uint32_t>(pl.uncomp_len - skip),
                            static_cast<uint32_t>(ord_mp.rg_offset(pl.rg)),
                            static_cast<uint32_t>(pl.rows), 0u};
                        std::lock_guard<std::mutex> lk(submit_mu);
                        rg_desc_ptr[done_rgs++] = desc;
                        if (o_rows > 0 && total_rgs >= 64u) {
                            const size_t pending = done_rgs - submitted_rgs;
                            const size_t rem_after_sub = total_rgs - submitted_rgs;
                            const size_t thresh = (rem_after_sub > 48u) ? 40u : (rem_after_sub > 24u ? 20u : (rem_after_sub > 12u ? 12u : rem_after_sub));
                            if (pending >= thresh) {
                                submit_range_locked(submitted_rgs, pending);
                            }
                        }
                    } else {
                        if (!read_rg_in_order_str(ord_mp, t, o_cmt_c, o_excl + ord_mp.rg_offset(t),
                                                  w1_sv, w2_sv, rsc, dsc, psc, hits)) {
                            ok = false; break;
                        }
                    }
                }
                for (;;) {
                    const int rg = next_cust.fetch_add(1, std::memory_order_relaxed);
                    if (rg >= c_nrg || !ok.load(std::memory_order_relaxed)) break;
                    const int64_t n = cust_mp.row_group(rg).num_rows;
                    if (!n) continue;
                    const int64_t* cks = nullptr;
                    if (!open_rg_i64_view(cust_mp, rg, c_ck_c, cks, cks_fb, rsc, dsc, psc)) {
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
            });
            return ok.load();
        };

        if (o_rows > 0) {
            if (!load_cols_het(ctx, ord_mp, {{o_ck_c, 8, true}}, bufs,
                               /*gpu_pct=*/100, overlap_q13, /*wide_mode=*/false,
                               /*min_gpu_frames=*/80, /*min_gpu_bytes=*/8u << 20))
                throw Error(MA_ENOTSUP, "q13 fast scan unsupported");
        } else {
            if (!overlap_q13()) throw Error(MA_ENOTSUP, "q13 customer scan failed");
        }

        bool gpu_scan_ok = false;
        if (use_gpu_scan) {
            // All workers have joined. Never count orders against a partial
            // set of exclusions, including when the scan falls back to CPU.
            if (done_rgs != total_rgs)
                throw Error(MA_ENOTSUP, "q13 incomplete comment scan");
            if (submitted_rgs < done_rgs)
                submit_range_locked(submitted_rgs, done_rgs - submitted_rgs);
            const MAQ13SubParams subp{static_cast<uint32_t>(done_rgs), max_ck, max_excl, 0u};
            {
                gpu::Batch b_fin(ctx);
                // Wait for any CPU retries of failed GPU decompression before
                // reading o_custkey, so a retry cannot race the initial count.
                b_fin.dispatch("ma_q13_count_all", cp_all,
                               {gpu::bind_new(bufs[0], ctx), gpu::bind_new(cust_cnt_buf, ctx)},
                               gpu::groups(static_cast<uint64_t>(o_rows), MA_GPU_THREADS * 4u));
                b_fin.dispatch("ma_q13_prefix_rgs", subp,
                               {gpu::bind_new(rg_desc_buf, ctx), gpu::bind_new(tg_rows_buf, ctx),
                                gpu::bind_new(scan_err_buf, ctx)},
                               gpu::groups(done_rgs, MA_GPU_THREADS));
                b_fin.dispatch("ma_q13_sub_excluded", subp,
                               {gpu::bind_new(rg_desc_buf, ctx), gpu::bind_new(tg_rows_buf, ctx),
                                gpu::bind_new(excl_list_buf, ctx), gpu::bind_new(excl_cnt_buf, ctx),
                                gpu::bind_new(bufs[0], ctx), gpu::bind_new(cust_cnt_buf, ctx),
                                gpu::bind_new(scan_err_buf, ctx)},
                               std::min<uint64_t>(256ull, gpu::groups(max_excl, MA_GPU_THREADS)));
                b_fin.dispatch("ma_q13_build_hist", hp,
                               {gpu::bind_new(cust_pres_buf, ctx), gpu::bind_new(cust_cnt_buf, ctx),
                                gpu::bind_new(hist_buf, ctx), gpu::bind_new(err_buf, ctx)},
                               gpu::groups(uint64_t(max_ck) + 1ull, MA_GPU_THREADS * 4u));
                b_fin.commit_and_wait();
                dispatches += 4;
            }

            if (gpu::word(scan_err_buf, ctx) == 0u) {
                gpu_scan_ok = true;
                if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q13 order count per customer >= 1024");
                record_gpu(ctx, dispatches, 0, 0, 0);
            } else {
                // Rare non-ASCII / >4KB string boundary / >25% excl fallback: scan already-decompressed pages on CPU!
                o_excl_buf = gpu::scratch(ctx, static_cast<uint64_t>(o_rows), Fill::unfilled);
                o_excl = mutable_data(o_excl_buf.get());
                std::atomic<size_t> next{0};
                std::atomic<bool> ok{true};
                const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(cmt_plans.size()), parallel::hardware_lanes());
                parallel::run_lanes(lanes, [&](unsigned) {
                    std::vector<uint32_t> hits;
                    hits.reserve(2048);
                    for (;;) {
                        const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                        if (i >= cmt_plans.size() || !ok.load(std::memory_order_relaxed)) break;
                        const auto& d = rg_desc_ptr[i];
                        if (!scan_plain_in_order_bytes(ocmt_ptr + d.byte_off, d.byte_len, d.rows,
                                                       o_excl + d.row_base, w1_sv, w2_sv, hits)) {
                            ok = false; break;
                        }
                    }
                });
                if (!ok.load()) throw Error(MA_ENOTSUP, "q13 fallback comment scan failed");
            }
        }
        if (!gpu_scan_ok) {
            const MAQ13CountParams cp{static_cast<uint32_t>(o_rows), max_ck};
            {
                gpu::Batch batch(ctx);
                batch.fill(cust_cnt_buf.get(), 0, cust_cnt_bytes, 0u);
                batch.fill(hist_buf.get(), 0, uint64_t(MA_Q13_MAX_HIST) * 4ull, 0u);
                batch.fill(err_buf.get(), 0, sizeof(uint32_t), 0u);
                if (o_rows > 0) {
                    batch.dispatch("ma_q13_count_orders", cp,
                                   {gpu::bind_new(bufs[0], ctx), gpu::bind_new(o_excl_buf, ctx),
                                    gpu::bind_new(cust_cnt_buf, ctx)},
                                   gpu::groups(static_cast<uint64_t>(o_rows), MA_GPU_THREADS * 4u));
                }
                batch.dispatch("ma_q13_build_hist", hp,
                               {gpu::bind_new(cust_pres_buf, ctx), gpu::bind_new(cust_cnt_buf, ctx),
                                gpu::bind_new(hist_buf, ctx), gpu::bind_new(err_buf, ctx)},
                               gpu::groups(uint64_t(max_ck) + 1ull, MA_GPU_THREADS * 4u));
                batch.commit_and_wait();
            }
            if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q13 order count per customer >= 1024");
            record_gpu(ctx, o_rows > 0 ? 2 : 1, 0, 0, 0);
        }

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
// Q14: Het GPU+CPU (l_partkey + l_extendedprice) || CPU (part + l_shipdate/disc) + ma_q14_join_agg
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
            if (lane == 0) part_mp = open_table(root, "part");
            else li_mp = open_table(root, "lineitem");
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

        auto overlap_q14 = [&]() -> bool {
            parallel_zero(part_cls, uint64_t(max_pk) + 1ull);
            const int p_nrg = part_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = p_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rsc, dsc, psc, is_p, in_dt, disc_f;
                std::vector<int64_t> pks;
                for (;;) {
                    const int t = next.fetch_add(1, std::memory_order_relaxed);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < p_nrg) {
                        const int rg = t;
                        const int64_t n = part_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (pks.size() < ns) pks.resize(ns);
                        if (is_p.size() < ns) is_p.resize(ns);
                        if (!read_rg_i64(part_mp, rg, p_pk_c, pks.data(), rsc, dsc, psc) ||
                            !read_rg_mapped_str(part_mp, rg, p_tp_c, is_p.data(), rsc, dsc, psc,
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
                        const int rg = t - p_nrg;
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (in_dt.size() < ns) in_dt.resize(ns);
                        if (disc_f.size() < ns) disc_f.resize(ns);
                        const bool r1 = read_rg_mapped_i32(li_mp, rg, l_sd_c, in_dt.data(), rsc, dsc, psc,
                            [start_day, end_day](int32_t d) -> uint8_t {
                                return (d >= start_day && d < end_day) ? 1u : 0u;
                            });
                        if (!r1) { ok = false; break; }
                        uint8_t any = 0;
                        for (int64_t i = 0; i < n; ++i) any |= in_dt[i];
                        uint8_t* dst = l_factor + li_mp.rg_offset(rg);
                        if (!any) { std::memset(dst, 0, ns); continue; }
                        if (!read_rg_mapped_i64(li_mp, rg, l_disc_c, disc_f.data(), rsc, dsc, psc,
                                [](int64_t v, bool&) -> uint8_t {
                                    return (v >= 0 && v < 100) ? static_cast<uint8_t>(100 - v) : 255u;
                                })) {
                            ok = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            if (!in_dt[i]) { dst[i] = 0u; continue; }
                            if (disc_f[i] == 255u) { ok = false; break; }
                            dst[i] = disc_f[i];
                        }
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_cols_het(ctx, li_mp, {{l_pk_c, 8, true}, {l_prc_c, 8, true}}, bufs,
                           /*gpu_pct=*/74, overlap_q14, /*wide_mode=*/false))
            throw Error(MA_ENOTSUP, "q14 fast scan unsupported");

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
// Q15: Het GPU+CPU (l_suppkey + l_extendedprice) || CPU (l_shipdate/disc)
//      + GPU ma_q15_agg + late supplier gather for ~1 winner!
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q15(ma_context* ctx, const char* root,
                                          int32_t start_day, int32_t end_day,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        MappedParquet supp_mp, li_mp;
        parallel::run_lanes(2, [&](unsigned lane) {
            if (lane == 0) supp_mp = open_table(root, "supplier");
            else li_mp = open_table(root, "lineitem");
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
        const int s_nm_c   = require_col(supp_mp, "s_name", PT_BYTE_ARRAY);
        const int s_addr_c = require_col(supp_mp, "s_address", PT_BYTE_ARRAY);
        const int s_ph_c   = require_col(supp_mp, "s_phone", PT_BYTE_ARRAY);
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

        auto overlap_q15 = [&]() -> bool {
            const int l_nrg = li_mp.num_row_groups();
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(l_nrg), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rsc, dsc, psc, in_dt, disc_f;
                for (;;) {
                    const int rg = next.fetch_add(1, std::memory_order_relaxed);
                    if (rg >= l_nrg || !ok.load(std::memory_order_relaxed)) break;
                    const int64_t n = li_mp.row_group(rg).num_rows;
                    if (!n) continue;
                    const size_t ns = static_cast<size_t>(n);
                    if (in_dt.size() < ns) in_dt.resize(ns);
                    if (disc_f.size() < ns) disc_f.resize(ns);
                    const bool r1 = read_rg_mapped_i32(li_mp, rg, l_sd_c, in_dt.data(), rsc, dsc, psc,
                        [start_day, end_day](int32_t d) -> uint8_t {
                            return (d >= start_day && d < end_day) ? 1u : 0u;
                        });
                    if (!r1) { ok = false; break; }
                    uint8_t any = 0;
                    for (int64_t i = 0; i < n; ++i) any |= in_dt[i];
                    uint8_t* dst = l_factor + li_mp.rg_offset(rg);
                    if (!any) { std::memset(dst, 0, ns); continue; }
                    if (!read_rg_mapped_i64(li_mp, rg, l_disc_c, disc_f.data(), rsc, dsc, psc,
                            [](int64_t v, bool&) -> uint8_t {
                                return (v >= 0 && v < 100) ? static_cast<uint8_t>(100 - v) : 255u;
                            })) {
                        ok = false; break;
                    }
                    for (int64_t i = 0; i < n; ++i) {
                        if (!in_dt[i]) { dst[i] = 0u; continue; }
                        if (disc_f[i] == 255u) { ok = false; break; }
                        dst[i] = disc_f[i];
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_cols_het(ctx, li_mp, {{l_sk_c, 8, true}, {l_prc_c, 8, true}}, bufs,
                           /*gpu_pct=*/72, overlap_q15, /*wide_mode=*/true))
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
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q15 GPU revenue overflow");
        record_gpu(ctx, 1, 0, 0, 0);

        const auto* rlo = reinterpret_cast<const uint32_t*>(read(rev_lo_buf.get(), ctx).data);
        const auto* rhi = reinterpret_cast<const uint32_t*>(read(rev_hi_buf.get(), ctx).data);
        const auto* rcnt = reinterpret_cast<const uint32_t*>(read(rev_cnt_buf.get(), ctx).data);
        bool has_any = false;
        uint64_t best_rev = 0;
        for (uint32_t sk = 1; sk <= max_sk; ++sk) {
            if (!rcnt[sk]) continue;
            const uint64_t v = uint64_t(rlo[sk]) | (uint64_t(rhi[sk]) << 32);
            if (!has_any || v > best_rev) { best_rev = v; has_any = true; }
        }
        if (!has_any) {
            export_batch(
                {arrow::field("s_suppkey", arrow::int64()), arrow::field("s_name", arrow::utf8()),
                 arrow::field("s_address", arrow::utf8()), arrow::field("s_phone", arrow::utf8()),
                 arrow::field("total_revenue", arrow::int64())},
                {make_i64_array({}), make_str_array({}), make_str_array({}), make_str_array({}), make_i64_array({})},
                0, out_schema, out_array);
            return;
        }
        if (best_rev > static_cast<uint64_t>(INT64_MAX)) throw Error(MA_EOVERFLOW, "q15 max rev overflow");

        std::vector<int64_t> win_sk;
        for (uint32_t sk = 1; sk <= max_sk; ++sk) {
            if (rcnt[sk] && (uint64_t(rlo[sk]) | (uint64_t(rhi[sk]) << 32)) == best_rev)
                win_sk.push_back(static_cast<int64_t>(sk));
        }

        // Locate winning supplier rows (RG-pruned on s_suppkey, ~0.1 ms).
        std::vector<int64_t> out_sk, out_rows, out_rev;
        {
            const int s_nrg = supp_mp.num_row_groups();
            std::vector<uint8_t> rsc, dsc, psc;
            std::vector<int64_t> sks;
            for (int rg = 0; rg < s_nrg; ++rg) {
                const auto& cm = supp_mp.row_group(rg).columns[s_sk_c];
                bool need = false;
                for (int64_t w : win_sk) {
                    if (!cm.has_i64_minmax || (w >= cm.min_i64 && w <= cm.max_i64)) { need = true; break; }
                }
                if (!need) continue;
                const int64_t n = supp_mp.row_group(rg).num_rows;
                sks.resize(static_cast<size_t>(n));
                if (!read_rg_i64(supp_mp, rg, s_sk_c, sks.data(), rsc, dsc, psc))
                    throw Error(MA_ENOTSUP, "q15 supplier key read failed");
                const int64_t base = supp_mp.rg_offset(rg);
                for (int64_t i = 0; i < n; ++i) {
                    if (std::binary_search(win_sk.begin(), win_sk.end(), sks[i])) {
                        out_sk.push_back(sks[i]);
                        out_rows.push_back(base + i);
                        out_rev.push_back(static_cast<int64_t>(best_rev));
                    }
                }
            }
        }
        // Sort by s_suppkey ASC.
        std::vector<size_t> perm(out_sk.size());
        for (size_t i = 0; i < perm.size(); ++i) perm[i] = i;
        std::sort(perm.begin(), perm.end(), [&](size_t a, size_t b) { return out_sk[a] < out_sk[b]; });
        std::vector<int64_t> sorted_sk(perm.size()), sorted_rows(perm.size()), sorted_rev(perm.size());
        for (size_t i = 0; i < perm.size(); ++i) {
            sorted_sk[i]   = out_sk[perm[i]];
            sorted_rows[i] = out_rows[perm[i]];
            sorted_rev[i]  = out_rev[perm[i]];
        }
        std::vector<std::string> out_nm, out_addr, out_ph;
        if (!gather_multi_strings({
                {&supp_mp, s_nm_c,   &sorted_rows, &out_nm},
                {&supp_mp, s_addr_c, &sorted_rows, &out_addr},
                {&supp_mp, s_ph_c,   &sorted_rows, &out_ph},
            }))
            throw Error(MA_ENOTSUP, "q15 supplier string gather failed");

        export_batch(
            {arrow::field("s_suppkey", arrow::int64()), arrow::field("s_name", arrow::utf8()),
             arrow::field("s_address", arrow::utf8()), arrow::field("s_phone", arrow::utf8()),
             arrow::field("total_revenue", arrow::int64())},
            {make_i64_array(sorted_sk), make_str_array(out_nm), make_str_array(out_addr),
             make_str_array(out_ph), make_i64_array(sorted_rev)},
            static_cast<int64_t>(sorted_sk.size()), out_schema, out_array);
    });
}

// ============================================================================
// Q16: Native C++ global sorted dict unification (ZERO PyArrow!) +
//      GPU ma_q16_compact_pairs + L1-hot 16-core bucket dedup/count
// ============================================================================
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

        // Build sorted unique size list and O(1) LUT for small non-negative sizes.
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
        if (supp_mp.num_rows() > 0) {
            if (!read_minmax_i64(supp_mp, s_sk_c, s_min, s_max) || s_min <= 0 || s_max > (16ll << 20))
                throw Error(MA_ENOTSUP, "q16 suppkey domain outside dense fast path");
        }

        // Step 1: Collect unique allowed p_brand & p_type labels from dictionary pages ONLY (< 0.08 ms!).
        const int p_nrg = part_mp.num_row_groups();
        auto collect_dict_labels = [&](int col, auto&& excl_fn, std::vector<std::string>& labels_out) -> bool {
            std::vector<std::string> all;
            std::vector<uint8_t> rsc, dsc;
            for (int rg = 0; rg < p_nrg; ++rg) {
                const uint8_t* dp = nullptr;
                size_t dsz = 0;
                int32_t dcnt = 0;
                if (!open_dict_page_only(part_mp, rg, col, rsc, dsc, dp, dsz, dcnt)) return false;
                const uint8_t* dend = dp + dsz;
                for (int32_t k = 0; k < dcnt; ++k) {
                    if (dend - dp < 4) return false;
                    const uint32_t slen = load_u32(dp); dp += 4;
                    if (static_cast<size_t>(dend - dp) < slen) return false;
                    const std::string_view sv(reinterpret_cast<const char*>(dp), slen);
                    dp += slen;
                    if (!excl_fn(sv)) all.emplace_back(sv);
                }
            }
            std::sort(all.begin(), all.end());
            all.erase(std::unique(all.begin(), all.end()), all.end());
            labels_out = std::move(all);
            return true;
        };

        std::vector<std::string> brands, types;
        if (!collect_dict_labels(p_br_c, [eb_sv](std::string_view sv) { return sv == eb_sv; }, brands) ||
            !collect_dict_labels(p_tp_c, [et_sv](std::string_view sv) { return sv.starts_with(et_sv); }, types))
            throw Error(MA_ENOTSUP, "q16 part brand/type not dictionary-encoded");

        const uint32_t n_brands = static_cast<uint32_t>(brands.size());
        const uint32_t n_types  = static_cast<uint32_t>(types.size());
        const uint64_t n_cats64 = uint64_t(n_brands) * uint64_t(n_types) * uint64_t(n_sizes);
        if (!n_cats64 || n_cats64 > (1ull << 20))
            throw Error(MA_ENOTSUP, "q16 category count outside fast path");
        const uint32_t n_cats = static_cast<uint32_t>(n_cats64);

        std::unordered_map<std::string_view, uint16_t> brand_map, type_map;
        brand_map.reserve(n_brands * 2 + 8);
        type_map.reserve(n_types * 2 + 8);
        for (uint32_t i = 0; i < n_brands; ++i) brand_map.emplace(brands[i], static_cast<uint16_t>(i));
        for (uint32_t i = 0; i < n_types; ++i) type_map.emplace(types[i], static_cast<uint16_t>(i));

        const uint32_t max_pk = static_cast<uint32_t>(p_max);
        const uint32_t max_sk = static_cast<uint32_t>(std::max<int64_t>(s_max, 1));
        const uint64_t sbits_bytes = ((uint64_t(max_sk) >> 5) + 1ull) * 4ull;

        auto part_cat_buf  = gpu::scratch(ctx, (uint64_t(max_pk) + 1ull) * 4ull, Fill::unfilled);
        auto excl_supp_buf = gpu::scratch(ctx, sbits_bytes, Fill::unfilled);
        auto* part_cat  = reinterpret_cast<uint32_t*>(mutable_data(part_cat_buf.get()));
        auto* excl_supp = reinterpret_cast<uint32_t*>(mutable_data(excl_supp_buf.get()));

        // GPU packed Zstd on 100% ps_suppkey (~5.5 ms) overlapped with ONE barrier-free 16-core
        // CPU queue: supplier (s_comment first!) + part + ps_partkey (~5.6 ms -> balanced 50/50!).
        auto ps_pk_buf = gpu::scratch(ctx, static_cast<uint64_t>(ps_rows) * 8ull, Fill::unfilled);
        auto* ps_pk_h  = reinterpret_cast<int64_t*>(mutable_data(ps_pk_buf.get()));
        auto overlap_q16 = [&]() -> bool {
            parallel_zero(part_cat, (uint64_t(max_pk) + 1ull) * 4ull);
            std::memset(excl_supp, 0, sbits_bytes);
            const int s_nrg  = supp_mp.num_row_groups();
            const int ps_nrg = ps_mp.num_row_groups();
            const int tot = s_nrg + p_nrg + ps_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rsc, dsc, psc, match;
                std::vector<uint16_t> bcode, tcode;
                std::vector<int64_t> ks, szs;
                std::vector<uint32_t> hits;
                for (;;) {
                    const int t = next.fetch_add(1, std::memory_order_relaxed);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < s_nrg) {
                        const int rg = t;
                        const int64_t n = supp_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (ks.size() < ns) ks.resize(ns);
                        if (match.size() < ns) match.resize(ns);
                        if (!read_rg_i64(supp_mp, rg, s_sk_c, ks.data(), rsc, dsc, psc) ||
                            !read_rg_in_order_str(supp_mp, rg, s_cmt_c, match.data(), ew1_sv, ew2_sv,
                                                  rsc, dsc, psc, hits)) {
                            ok = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            if (!match[i]) continue;
                            const int64_t sk = ks[i];
                            if (sk <= 0 || sk > s_max) { ok = false; break; }
                            const uint32_t u = static_cast<uint32_t>(sk);
                            std::atomic_ref<uint32_t>(excl_supp[u >> 5]).fetch_or(
                                1u << (u & 31u), std::memory_order_relaxed);
                        }
                    } else if (t < s_nrg + p_nrg) {
                        const int rg = t - s_nrg;
                        const int64_t n = part_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (ks.size() < ns) ks.resize(ns);
                        if (szs.size() < ns) szs.resize(ns);
                        if (bcode.size() < ns) bcode.resize(ns);
                        if (tcode.size() < ns) tcode.resize(ns);
                        const bool r1 = read_rg_i64(part_mp, rg, p_pk_c, ks.data(), rsc, dsc, psc);
                        const bool r2 = r1 && read_rg_int(part_mp, rg, p_sz_c, szs.data(), rsc, dsc, psc);
                        const bool r3 = r2 && read_rg_mapped_str(part_mp, rg, p_br_c, bcode.data(), rsc, dsc, psc,
                            [&brand_map](std::string_view sv) -> uint16_t {
                                auto it = brand_map.find(sv);
                                return it == brand_map.end() ? UINT16_MAX : it->second;
                            });
                        const bool r4 = r3 && read_rg_mapped_str(part_mp, rg, p_tp_c, tcode.data(), rsc, dsc, psc,
                            [&type_map](std::string_view sv) -> uint16_t {
                                auto it = type_map.find(sv);
                                return it == type_map.end() ? UINT16_MAX : it->second;
                            });
                        if (!r4) { ok = false; break; }
                        for (int64_t i = 0; i < n; ++i) {
                            const uint16_t bc = bcode[i], tc = tcode[i];
                            const int64_t sz = szs[i];
                            if (bc == UINT16_MAX || tc == UINT16_MAX || sz < 0 || sz >= 256) continue;
                            const int8_t sc = size_lut[sz];
                            if (sc < 0) continue;
                            const int64_t pk = ks[i];
                            if (pk <= 0 || pk > p_max) { ok = false; break; }
                            const uint32_t cat = (uint32_t(bc) * n_types + uint32_t(tc)) * n_sizes + uint32_t(sc);
                            part_cat[pk] = cat + 1u;
                        }
                    } else {
                        const int rg = t - s_nrg - p_nrg;
                        const int64_t off = ps_mp.rg_offset(rg);
                        if (!read_rg_i64(ps_mp, rg, ps_pk_c, ps_pk_h + off, rsc, dsc, psc)) {
                            ok = false; break;
                        }
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> ps_sk_bufs;
        if (!load_multi_table_het(
                ctx,
                {{&ps_mp, ps_sk_c, 8, true, 100}},
                ps_sk_bufs, /*gpu_pct=*/100, overlap_q16,
                /*wide_mode=*/false, /*min_gpu_frames=*/32, /*min_gpu_bytes=*/4u << 20))
            throw Error(MA_ENOTSUP, "q16 fast scan unsupported");
        auto& ps_sk_buf = ps_sk_bufs[0];

        // GPU compacts surviving (cat << 32) | suppkey pairs (~1.2M out of 8M in ~0.25 ms!).
        const uint32_t max_out = static_cast<uint32_t>(std::min<int64_t>(
            ps_rows, std::max<int64_t>(ps_rows / 4 + 65536ll, 262144ll)));
        auto pairs_buf = gpu::scratch(ctx, uint64_t(max_out) * 8ull, Fill::unfilled);
        auto cnt_buf   = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        auto err_buf   = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        const MAQ16Params params{static_cast<uint32_t>(ps_rows), max_pk, max_sk, max_out};
        {
            gpu::Batch batch(ctx);
            batch.dispatch("ma_q16_compact_pairs", params,
                           {gpu::bind_new(ps_pk_buf, ctx), gpu::bind_new(ps_sk_buf, ctx),
                            gpu::bind_new(part_cat_buf, ctx), gpu::bind_new(excl_supp_buf, ctx),
                            gpu::bind_new(pairs_buf, ctx), gpu::bind_new(cnt_buf, ctx),
                            gpu::bind_new(err_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(ps_rows), MA_GPU_THREADS * 4u));
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q16 GPU compact error");
        record_gpu(ctx, 1, 0, 0, 0);

        const uint32_t n_pairs = gpu::word(cnt_buf, ctx);
        const auto* pairs = reinterpret_cast<const uint64_t*>(read(pairs_buf.get(), ctx).data);

        // L1-hot 16-core bucketed dedup in CACHED gpu::scratch (zero 10 MB page faults, 64 buckets = ~1.4 ms!).
        constexpr uint32_t NB = 64u;
        const uint32_t bshift = (n_cats > NB) ? (32u - __builtin_clz((n_cats + NB - 1u) / NB)) : 0u;
        const unsigned nlanes = parallel::hardware_lanes();
        std::vector<std::array<uint32_t, NB>> lane_cnts(nlanes);
        parallel::run_lanes(nlanes, [&](unsigned lane) {
            lane_cnts[lane].fill(0u);
            const uint32_t beg = static_cast<uint32_t>((uint64_t(n_pairs) * lane) / nlanes);
            const uint32_t end = static_cast<uint32_t>((uint64_t(n_pairs) * (lane + 1)) / nlanes);
            for (uint32_t i = beg; i < end; ++i) {
                const uint32_t cat = static_cast<uint32_t>(pairs[i] >> 32);
                const uint32_t b = std::min<uint32_t>(NB - 1u, cat >> bshift);
                lane_cnts[lane][b]++;
            }
        });
        std::array<uint32_t, NB + 1> boff{};
        std::vector<std::array<uint32_t, NB>> lane_pos(nlanes);
        for (uint32_t b = 0; b < NB; ++b) {
            uint32_t cur = boff[b];
            for (unsigned l = 0; l < nlanes; ++l) {
                lane_pos[l][b] = cur;
                cur += lane_cnts[l][b];
            }
            boff[b + 1] = cur;
        }
        auto part_buf = gpu::scratch(ctx, std::max<uint64_t>(uint64_t(n_pairs) * 8ull, 16ull), Fill::unfilled);
        auto* partitioned = reinterpret_cast<uint64_t*>(mutable_data(part_buf.get()));
        parallel::run_lanes(nlanes, [&](unsigned lane) {
            auto pos = lane_pos[lane];
            const uint32_t beg = static_cast<uint32_t>((uint64_t(n_pairs) * lane) / nlanes);
            const uint32_t end = static_cast<uint32_t>((uint64_t(n_pairs) * (lane + 1)) / nlanes);
            for (uint32_t i = beg; i < end; ++i) {
                const uint64_t v = pairs[i];
                const uint32_t b = std::min<uint32_t>(NB - 1u, static_cast<uint32_t>(v >> 32) >> bshift);
                partitioned[pos[b]++] = v;
            }
        });

        // Sort + dedup each L1-hot bucket and emit (supplier_cnt, cat) pairs.
        std::vector<std::vector<std::pair<int64_t, uint32_t>>> b_res(NB);
        {
            std::atomic<uint32_t> next_b{0};
            parallel::run_lanes(nlanes, [&](unsigned) {
                for (;;) {
                    const uint32_t b = next_b.fetch_add(1, std::memory_order_relaxed);
                    if (b >= NB) break;
                    const uint32_t beg = boff[b], end = boff[b + 1];
                    if (beg == end) continue;
                    uint64_t* p = partitioned + beg;
                    const uint32_t m = end - beg;
                    std::sort(p, p + m);
                    auto& out = b_res[b];
                    uint32_t i = 0;
                    while (i < m) {
                        const uint32_t cat = static_cast<uint32_t>(p[i] >> 32);
                        int64_t cnt = 1;
                        uint64_t prev = p[i++];
                        while (i < m && static_cast<uint32_t>(p[i] >> 32) == cat) {
                            if (p[i] != prev) { ++cnt; prev = p[i]; }
                            ++i;
                        }
                        out.emplace_back(cnt, cat);
                    }
                }
            });
        }

        std::vector<std::pair<int64_t, uint32_t>> rows_out;
        size_t total_out = 0;
        for (const auto& v : b_res) total_out += v.size();
        rows_out.reserve(total_out);
        for (const auto& v : b_res) rows_out.insert(rows_out.end(), v.begin(), v.end());
        // Sort by supplier_cnt DESC, then cat ASC (already lexicographic in (p_brand, p_type, p_size)!).
        std::sort(rows_out.begin(), rows_out.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });

        // Zero-reallocation direct Arrow buffer construction for all 4 columns (< 0.15 ms!).
        const int64_t nr = static_cast<int64_t>(rows_out.size());
        size_t tot_br_bytes = 0, tot_tp_bytes = 0;
        for (const auto& [cnt, cat] : rows_out) {
            const uint32_t tmp = cat / n_sizes;
            tot_br_bytes += brands[tmp / n_types].size();
            tot_tp_bytes += types[tmp % n_types].size();
        }
        auto br_off_r = arrow::AllocateBuffer((nr + 1) * sizeof(int32_t));
        auto br_dat_r = arrow::AllocateBuffer(static_cast<int64_t>(tot_br_bytes));
        auto tp_off_r = arrow::AllocateBuffer((nr + 1) * sizeof(int32_t));
        auto tp_dat_r = arrow::AllocateBuffer(static_cast<int64_t>(tot_tp_bytes));
        auto sz_dat_r = arrow::AllocateBuffer(nr * sizeof(int32_t));
        auto ct_dat_r = arrow::AllocateBuffer(nr * sizeof(int64_t));
        check_arrow(br_off_r.status()); check_arrow(br_dat_r.status());
        check_arrow(tp_off_r.status()); check_arrow(tp_dat_r.status());
        check_arrow(sz_dat_r.status()); check_arrow(ct_dat_r.status());
        std::shared_ptr<arrow::Buffer> br_off = std::move(*br_off_r), br_dat = std::move(*br_dat_r);
        std::shared_ptr<arrow::Buffer> tp_off = std::move(*tp_off_r), tp_dat = std::move(*tp_dat_r);
        std::shared_ptr<arrow::Buffer> sz_dat = std::move(*sz_dat_r), ct_dat = std::move(*ct_dat_r);
        auto* br_op = reinterpret_cast<int32_t*>(br_off->mutable_data());
        auto* br_dp = br_dat->mutable_data();
        auto* tp_op = reinterpret_cast<int32_t*>(tp_off->mutable_data());
        auto* tp_dp = tp_dat->mutable_data();
        auto* sz_dp = reinterpret_cast<int32_t*>(sz_dat->mutable_data());
        auto* ct_dp = reinterpret_cast<int64_t*>(ct_dat->mutable_data());
        int32_t bo = 0, to = 0;
        for (int64_t i = 0; i < nr; ++i) {
            const uint32_t cat = rows_out[i].second;
            const uint32_t si = cat % n_sizes;
            const uint32_t tmp = cat / n_sizes;
            const auto& bs = brands[tmp / n_types];
            const auto& ts = types[tmp % n_types];
            br_op[i] = bo;
            std::memcpy(br_dp + bo, bs.data(), bs.size());
            bo += static_cast<int32_t>(bs.size());
            tp_op[i] = to;
            std::memcpy(tp_dp + to, ts.data(), ts.size());
            to += static_cast<int32_t>(ts.size());
            sz_dp[i] = sorted_sizes[si];
            ct_dp[i] = rows_out[i].first;
        }
        br_op[nr] = bo;
        tp_op[nr] = to;
        auto a_br  = std::make_shared<arrow::StringArray>(nr, br_off, br_dat);
        auto a_tp  = std::make_shared<arrow::StringArray>(nr, tp_off, tp_dat);
        auto a_sz  = std::make_shared<arrow::Int32Array>(nr, sz_dat);
        auto a_cnt = std::make_shared<arrow::Int64Array>(nr, ct_dat);
        export_batch(
            {arrow::field("p_brand", arrow::utf8()), arrow::field("p_type", arrow::utf8()),
             arrow::field("p_size", arrow::int32()), arrow::field("supplier_cnt", arrow::int64())},
            {a_br, a_tp, a_sz, a_cnt}, nr, out_schema, out_array);
    });
}

// ============================================================================
// Q17: Het GPU+CPU (l_partkey + l_extendedprice) || CPU (part + l_quantity)
//      + 2-pass GPU (compact + per-part avg, then filter < 0.2*avg)
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q17(ma_context* ctx, const char* root,
                                          const char* brand, const char* container,
                                          int64_t* out_sum_cents, uint32_t* out_count) {
    return api(ctx, [&] {
        if (!brand || !container || !out_sum_cents || !out_count) throw Error(MA_EINVAL, "null q17 args");
        const std::string_view br_sv(brand), cn_sv(container);

        MappedParquet part_mp, li_mp;
        parallel::run_lanes(2, [&](unsigned lane) {
            if (lane == 0) part_mp = open_table(root, "part");
            else li_mp = open_table(root, "lineitem");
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

        auto overlap_q17 = [&]() -> bool {
            parallel_zero(part_id, (uint64_t(max_pk) + 1ull) * 2ull);
            const int p_nrg = part_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = p_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rsc, dsc, psc, b_ok, c_ok;
                std::vector<int64_t> pks;
                for (;;) {
                    const int t = next.fetch_add(1, std::memory_order_relaxed);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < p_nrg) {
                        const int rg = t;
                        const int64_t n = part_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (pks.size() < ns) pks.resize(ns);
                        if (b_ok.size() < ns) b_ok.resize(ns);
                        if (c_ok.size() < ns) c_ok.resize(ns);
                        const bool r1 = read_rg_i64(part_mp, rg, p_pk_c, pks.data(), rsc, dsc, psc);
                        const bool r2 = r1 && read_rg_mapped_str(part_mp, rg, p_br_c, b_ok.data(), rsc, dsc, psc,
                            [br_sv](std::string_view sv) -> uint8_t { return sv == br_sv ? 1u : 0u; });
                        const bool r3 = r2 && read_rg_mapped_str(part_mp, rg, p_cn_c, c_ok.data(), rsc, dsc, psc,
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
                            if (pk <= 0 || pk > p_max) { ok = false; break; }
                            part_id[pk] = static_cast<uint16_t>(pid++);
                        }
                    } else {
                        const int rg = t - p_nrg;
                        if (!read_rg_mapped_i64(li_mp, rg, l_qty_c, l_qty + li_mp.rg_offset(rg), rsc, dsc, psc,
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
        if (!load_cols_het(ctx, li_mp, {{l_pk_c, 8, true}, {l_prc_c, 8, true}}, bufs,
                           /*gpu_pct=*/74, overlap_q17, /*wide_mode=*/false))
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
