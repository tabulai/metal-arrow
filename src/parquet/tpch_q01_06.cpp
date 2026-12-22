// Fused Parquet-to-Metal query routes for TPC-H Q01–Q06.
// Every function opens and reads Parquet files fresh on every call, validates
// schema/domain/overflow preconditions, executes on the Metal GPU, and returns
// MA_ENOTSUP when the caller should fall back to the general relational plan.

#include "tpch_common.hpp"
#include "../kernels/price_totals.h"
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

// ============================================================================
// Q01: Fused Het-Zstd + L2-hot 6-dict-col packer + ma_q01_packed (1 GPU kernel)
// ============================================================================
static ma_status tpch_q01(ma_context* ctx, const char* root, int32_t cutoff_day,
                          int64_t* out, uint32_t capacity, bool wide) {
    return api(ctx, [&] {
        constexpr size_t measures = 6;
        if (!out || capacity != (wide ? 2 : 1) * measures * MA_PRICE_CATEGORIES)
            throw Error(MA_EINVAL, "invalid q01 output buffer");
        auto li = open_table(root, "lineitem");
        const int64_t rows = li.num_rows();
        if (!rows) {
            std::memset(out, 0, capacity * sizeof(int64_t));
            return;
        }
        gpu::require_gpu(ctx, static_cast<uint64_t>(rows));

        const int c_sd   = require_date_i32(li, "l_shipdate");
        const int c_rf   = require_col(li, "l_returnflag", PT_BYTE_ARRAY);
        const int c_ls   = require_col(li, "l_linestatus", PT_BYTE_ARRAY);
        const int c_qty  = require_decimal_i64(li, "l_quantity", 2);
        const int c_prc  = require_decimal_i64(li, "l_extendedprice", 2);
        const int c_disc = require_decimal_i64(li, "l_discount", 2);
        const int c_tax  = require_decimal_i64(li, "l_tax", 2);

        auto packed_buf = gpu::scratch(ctx, static_cast<uint64_t>(rows) * sizeof(uint32_t), Fill::unfilled);
        auto* packed_ptr = reinterpret_cast<uint32_t*>(mutable_data(packed_buf.get()));

        auto overlap_pack = [&]() -> bool {
            const int nrg = li.num_row_groups();
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(nrg), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rsc, dsc, psc;
                std::vector<uint8_t> inc, rf, ls, disc, tax;
                std::vector<uint16_t> qty;
                for (;;) {
                    const int rg = next.fetch_add(1, std::memory_order_relaxed);
                    if (rg >= nrg || !ok.load(std::memory_order_relaxed)) break;
                    const int64_t n = li.row_group(rg).num_rows;
                    if (!n) continue;
                    const size_t ns = static_cast<size_t>(n);
                    if (inc.size() < ns) {
                        inc.resize(ns); rf.resize(ns); ls.resize(ns);
                        disc.resize(ns); tax.resize(ns); qty.resize(ns);
                    }
                    const bool r1 = read_rg_mapped_i32(li, rg, c_sd, inc.data(), rsc, dsc, psc,
                        [cutoff_day](int32_t d) -> uint8_t { return d <= cutoff_day ? 1u : 0u; });
                    const bool r2 = r1 && read_rg_mapped_str(li, rg, c_rf, rf.data(), rsc, dsc, psc,
                        [](std::string_view sv) -> uint8_t {
                            if (sv == "A") return 0u;
                            if (sv == "N") return 1u;
                            if (sv == "R") return 2u;
                            return 255u;
                        });
                    const bool r3 = r2 && read_rg_mapped_str(li, rg, c_ls, ls.data(), rsc, dsc, psc,
                        [](std::string_view sv) -> uint8_t {
                            if (sv == "F") return 0u;
                            if (sv == "O") return 1u;
                            return 255u;
                        });
                    const bool r4 = r3 && read_rg_mapped_i64(li, rg, c_qty, qty.data(), rsc, dsc, psc,
                        [](int64_t v, bool&) -> uint16_t {
                            if (v < 0 || (v % 100) != 0 || (v / 100) > 4095) return 0xffffu;
                            return static_cast<uint16_t>(v / 100);
                        });
                    const bool r5 = r4 && read_rg_mapped_i64(li, rg, c_disc, disc.data(), rsc, dsc, psc,
                        [](int64_t v, bool&) -> uint8_t {
                            return (v >= 0 && v <= 100) ? static_cast<uint8_t>(v) : 255u;
                        });
                    const bool r6 = r5 && read_rg_mapped_i64(li, rg, c_tax, tax.data(), rsc, dsc, psc,
                        [](int64_t v, bool&) -> uint8_t {
                            return (v >= 0 && v <= 100) ? static_cast<uint8_t>(v) : 255u;
                        });
                    if (!r6) { ok = false; break; }

                    uint32_t* dst = packed_ptr + li.rg_offset(rg);
                    bool rg_ok = true;
                    for (int64_t i = 0; i < n; ++i) {
                        if (!inc[i]) {
                            dst[i] = 0u;
                            continue;
                        }
                        const uint8_t r = rf[i], s = ls[i], d = disc[i], t = tax[i];
                        const uint16_t q = qty[i];
                        if (r >= 3u || s >= 2u || q > 4095u || d > 100u || t > 100u) {
                            rg_ok = false;
                            break;
                        }
                        const uint32_t code = uint32_t(r) * 2u + uint32_t(s);
                        dst[i] = 0x80000000u | (code << 28) | (uint32_t(q) << 16) |
                                 (uint32_t(d) << 8) | uint32_t(t);
                    }
                    if (!rg_ok) { ok = false; break; }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        const int q01_gpu_pct = (li.num_row_groups() < 200) ? 55 : 76;
        if (!load_cols_het(ctx, li, {{c_prc, 8, true}}, bufs, q01_gpu_pct, overlap_pack,
                           /*wide_mode=*/false, /*min_gpu_frames=*/80, /*min_gpu_bytes=*/12u << 20))
            throw Error(MA_ENOTSUP, "q01 fast scan unsupported");

        const uint64_t groups = gpu::groups(static_cast<uint64_t>(rows), MA_GPU_THREADS * MA_PRICE_ROUNDS);
        const uint64_t buckets = groups * MA_GPU_SIMD_GROUPS * MA_PRICE_CATEGORIES;
        auto parts = gpu::scratch(ctx, buckets * sizeof(MAPriceTotal), Fill::unfilled);
        auto err = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        const MAQ01PackedParams params{static_cast<uint32_t>(rows), 0u};

        gpu::Batch batch(ctx);
        batch.dispatch("ma_q01_packed", params,
                       {gpu::bind_new(packed_buf, ctx), gpu::bind_new(bufs[0], ctx),
                        gpu::bind_new(parts, ctx), gpu::bind_new(err, ctx)},
                       groups);
        batch.commit_and_wait();
        if (gpu::word(err, ctx)) throw Error(MA_ENOTSUP, "q01 data outside fast path bounds");

        const auto* records = reinterpret_cast<const MAPriceTotal*>(read(parts.get(), ctx).data);
        std::array<std::array<__uint128_t, measures>, MA_PRICE_CATEGORIES> totals{};
        for (uint64_t i = 0; i < buckets; ++i) {
            auto& sum = totals[i % MA_PRICE_CATEGORIES];
            const auto& r = records[i];
            sum[0] += r.units;
            sum[1] += r.price;
            sum[2] += r.discounted;
            sum[3] += r.charge;
            sum[4] += r.discount;
            sum[5] += r.count;
        }
        for (const auto& sums : totals) {
            for (const auto val : sums) {
                // The unscaled charge at SF100 can exceed INT64_MAX. Copy the
                // full native-endian total without assuming 16-byte alignment.
                if (wide) {
                    std::memcpy(out, &val, sizeof(val));
                    out += 2;
                    continue;
                }
                if (val > INT64_MAX) throw Error(MA_EOVERFLOW, "q01 total exceeds int64");
                *out++ = static_cast<int64_t>(val);
            }
        }
        record_gpu(ctx, 1, 0, 0, 0);
    });
}

extern "C" ma_status metal_arrow_tpch_q01(ma_context* ctx, const char* root,
                                          int32_t cutoff_day, int64_t* out, uint32_t capacity) {
    return tpch_q01(ctx, root, cutoff_day, out, capacity, false);
}

extern "C" ma_status metal_arrow_tpch_q01_wide(ma_context* ctx, const char* root,
                                               int32_t cutoff_day, int64_t* out, uint32_t capacity) {
    return tpch_q01(ctx, root, cutoff_day, out, capacity, true);
}

// ============================================================================
// Q06: Fused Het-Zstd + L2-hot 3-dict-col byte packer + ma_q06_packed
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q06(ma_context* ctx, const char* root,
                                          int32_t start_day, int32_t end_day,
                                          int32_t min_disc, int32_t max_disc, int32_t max_qty,
                                          int64_t* revenue, uint32_t* count) {
    return api(ctx, [&] {
        if (!revenue || !count) throw Error(MA_EINVAL, "missing q06 output pointers");
        if (min_disc < 0 || max_disc > 254 || min_disc > max_disc || max_qty <= 0)
            throw Error(MA_ENOTSUP, "q06 discount/qty bounds outside fast path");

        auto li = open_table(root, "lineitem");
        const int64_t rows = li.num_rows();
        if (!rows) { *revenue = 0; *count = 0; return; }
        gpu::require_gpu(ctx, static_cast<uint64_t>(rows));

        const int c_sd   = require_date_i32(li, "l_shipdate");
        const int c_disc = require_decimal_i64(li, "l_discount", 2);
        const int c_qty  = require_decimal_i64(li, "l_quantity", 2);
        const int c_prc  = require_decimal_i64(li, "l_extendedprice", 2);

        auto disc_buf = gpu::scratch(ctx, static_cast<uint64_t>(rows), Fill::unfilled);
        auto* disc_ptr = mutable_data(disc_buf.get());
        const int64_t max_qty_scaled = static_cast<int64_t>(max_qty) * 100;

        auto overlap_pack = [&]() -> bool {
            const int nrg = li.num_row_groups();
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(nrg), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rsc, dsc, psc;
                std::vector<uint8_t> sd_ok, disc_v, qty_ok;
                for (;;) {
                    const int rg = next.fetch_add(1, std::memory_order_relaxed);
                    if (rg >= nrg || !ok.load(std::memory_order_relaxed)) break;
                    const int64_t n = li.row_group(rg).num_rows;
                    if (!n) continue;
                    const size_t ns = static_cast<size_t>(n);
                    if (sd_ok.size() < ns) {
                        sd_ok.resize(ns); disc_v.resize(ns); qty_ok.resize(ns);
                    }
                    const bool r1 = read_rg_mapped_i32(li, rg, c_sd, sd_ok.data(), rsc, dsc, psc,
                        [start_day, end_day](int32_t d) -> uint8_t {
                            return (d >= start_day && d < end_day) ? 1u : 0u;
                        });
                    const bool r2 = r1 && read_rg_mapped_i64(li, rg, c_disc, disc_v.data(), rsc, dsc, psc,
                        [min_disc, max_disc](int64_t v, bool&) -> uint8_t {
                            return (v >= min_disc && v <= max_disc) ? static_cast<uint8_t>(v + 1) : 0u;
                        });
                    const bool r3 = r2 && read_rg_mapped_i64(li, rg, c_qty, qty_ok.data(), rsc, dsc, psc,
                        [max_qty_scaled](int64_t v, bool& valid) -> uint8_t {
                            if (v % 100 != 0) { valid = false; return 0u; }
                            return v < max_qty_scaled ? 1u : 0u;
                        });
                    if (!r3) { ok = false; break; }
                    uint8_t* dst = disc_ptr + li.rg_offset(rg);
                    for (int64_t i = 0; i < n; ++i) {
                        dst[i] = (sd_ok[i] & qty_ok[i]) ? disc_v[i] : 0u;
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_cols_het(ctx, li, {{c_prc, 8, true}}, bufs, /*gpu_pct=*/70, overlap_pack,
                           /*wide_mode=*/false, /*min_gpu_frames=*/200, /*min_gpu_bytes=*/24u << 20))
            throw Error(MA_ENOTSUP, "q06 fast scan unsupported");

        const uint64_t groups = gpu::groups(static_cast<uint64_t>(rows), MA_GPU_THREADS * MA_DISCOUNT_ROUNDS);
        const uint64_t buckets = groups * MA_GPU_SIMD_GROUPS;
        auto parts = gpu::scratch(ctx, buckets * sizeof(MADiscountTotal), Fill::unfilled);
        const MAQ06PackedParams params{static_cast<uint32_t>(rows), 0u};

        gpu::Batch batch(ctx);
        batch.dispatch("ma_q06_packed", params,
                       {gpu::bind_new(disc_buf, ctx), gpu::bind_new(bufs[0], ctx),
                        gpu::bind_new(parts, ctx)},
                       groups);
        batch.commit_and_wait();

        const auto* records = reinterpret_cast<const MADiscountTotal*>(read(parts.get(), ctx).data);
        __uint128_t total = 0;
        uint32_t selected = 0;
        for (uint64_t i = 0; i < buckets; ++i) {
            if (records[i].invalid) throw Error(MA_ENOTSUP, "q06 price outside fast path bounds");
            total += records[i].revenue;
            selected += records[i].count;
        }
        if (total > INT64_MAX) throw Error(MA_EOVERFLOW, "q06 total exceeds int64");
        *revenue = static_cast<int64_t>(total);
        *count = selected;
        record_gpu(ctx, 1, 0, 0, 0);
    });
}

// ============================================================================
// Q02: Het-Zstd partsupp (GPU ps_supplycost) || (CPU part + supplier + ps_pk/sk)
//      + ma_q02_filter_min + parallel multi-column late string gather
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q02(ma_context* ctx, const char* root,
                                          int32_t target_size, const char* type_suffix,
                                          const char* region_name,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (!type_suffix || !region_name) throw Error(MA_EINVAL, "null q02 args");
        const std::string_view suffix(type_suffix);
        auto rn = load_region_nations(root, region_name);

        MappedParquet part_mp, supp_mp, ps_mp;
        parallel::run_lanes(3, [&](unsigned lane) {
            if (lane == 0) part_mp = open_table(root, "part");
            else if (lane == 1) supp_mp = open_table(root, "supplier");
            else ps_mp = open_table(root, "partsupp");
        });
        const int64_t ps_rows = ps_mp.num_rows();
        if (!ps_rows || !part_mp.num_rows() || !supp_mp.num_rows())
            throw Error(MA_ENOTSUP, "empty table in q02");
        gpu::require_gpu(ctx, static_cast<uint64_t>(ps_rows));

        const int p_pk_c   = require_col(part_mp, "p_partkey", PT_INT64);
        const int p_sz_c   = require_int_col(part_mp, "p_size");
        const int p_tp_c   = require_col(part_mp, "p_type", PT_BYTE_ARRAY);
        const int p_mfgr_c = require_col(part_mp, "p_mfgr", PT_BYTE_ARRAY);

        const int s_sk_c   = require_col(supp_mp, "s_suppkey", PT_INT64);
        const int s_nk_c   = require_int_col(supp_mp, "s_nationkey");
        const int s_bal_c  = require_decimal_i64(supp_mp, "s_acctbal", 2);
        const int s_name_c = require_col(supp_mp, "s_name", PT_BYTE_ARRAY);
        const int s_addr_c = require_col(supp_mp, "s_address", PT_BYTE_ARRAY);
        const int s_ph_c   = require_col(supp_mp, "s_phone", PT_BYTE_ARRAY);
        const int s_cmt_c  = require_col(supp_mp, "s_comment", PT_BYTE_ARRAY);

        const int ps_pk_c  = require_col(ps_mp, "ps_partkey", PT_INT64);
        const int ps_sk_c  = require_col(ps_mp, "ps_suppkey", PT_INT64);
        const int ps_cst_c = require_decimal_i64(ps_mp, "ps_supplycost", 2);

        int64_t p_min = 0, p_max = 0, s_min = 0, s_max = 0;
        if (!read_minmax_i64(part_mp, p_pk_c, p_min, p_max) || p_min <= 0 || p_max > (32ll << 20) ||
            !read_minmax_i64(supp_mp, s_sk_c, s_min, s_max) || s_min <= 0 || s_max > (16ll << 20))
            throw Error(MA_ENOTSUP, "q02 key domain outside dense fast path");

        const uint32_t max_pk = static_cast<uint32_t>(p_max);
        const uint32_t max_sk = static_cast<uint32_t>(s_max);
        const uint64_t pbits_bytes = ((uint64_t(max_pk) >> 5) + 1ull) * 4ull;
        const uint64_t sbits_bytes = ((uint64_t(max_sk) >> 5) + 1ull) * 4ull;
        auto part_bits_buf = gpu::scratch(ctx, pbits_bytes, Fill::unfilled);
        auto supp_bits_buf = gpu::scratch(ctx, sbits_bytes, Fill::unfilled);
        auto* part_bits = reinterpret_cast<uint32_t*>(mutable_data(part_bits_buf.get()));
        auto* supp_bits = reinterpret_cast<uint32_t*>(mutable_data(supp_bits_buf.get()));
        std::memset(part_bits, 0, pbits_bytes);
        std::memset(supp_bits, 0, sbits_bytes);

        const int p_nrg = part_mp.num_row_groups();
        const int s_nrg = supp_mp.num_row_groups();
        std::vector<std::vector<std::pair<uint32_t, int64_t>>> part_matches(static_cast<size_t>(p_nrg));
        std::vector<int64_t> supp_row(static_cast<size_t>(max_sk) + 1u, -1);
        std::vector<int64_t> supp_bal(static_cast<size_t>(max_sk) + 1u, 0);
        std::vector<uint8_t> supp_ncode(static_cast<size_t>(max_sk) + 1u, 0);

        // 100% GPU packed Zstd on ps_supplycost (~6.5 ms) overlapped with ONE barrier-free 16-core mmap
        // CPU queue (s_comment/s_address 5ms pages FIRST -> supplier ints + part -> L2-hot ps_partkey/ps_suppkey
        // emitting ONLY the ~0.08% = ~6,400 surviving (row, pk, sk) triples!). Eliminates ps_supplycost from CPU
        // (-5.05 ms!) and shrinks ma_q02_filter_min to ~0.15 ms!
        struct SuppRawPage { std::vector<uint8_t> rsc, psc; const uint8_t* ptr = nullptr; size_t bytes = 0; bool is_dict = false; };
        const std::array<int, 4> s_str_cols = {s_cmt_c, s_addr_c, s_name_c, s_ph_c};
        std::vector<SuppRawPage> supp_pages(static_cast<size_t>(4 * s_nrg));

        struct PsHit2 { uint32_t row; uint64_t pk; uint64_t sk; };
        const unsigned max_lanes = parallel::hardware_lanes();
        std::vector<std::vector<PsHit2>> lane_hits(max_lanes);

        auto overlap_q02 = [&]() -> bool {
            const int ps_nrg = ps_mp.num_row_groups();
            const int s_str_tasks = 4 * s_nrg;
            const int dim_tasks = s_nrg + p_nrg;
            const int tot = s_str_tasks + dim_tasks + ps_nrg;
            std::atomic<int> next{0};
            std::atomic<int> dim_done{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), max_lanes);
            parallel::run_lanes(lanes, [&](unsigned lane) {
                std::vector<uint8_t> rsc, dsc, psc, rsc2, dsc2, psc2, tmatch;
                std::vector<int64_t> kbuf, vbuf, bbuf, pk_fb, sk_fb;
                std::vector<uint32_t> loc_idx;
                loc_idx.reserve(512);
                auto& hits_out = lane_hits[lane];
                hits_out.reserve(1024);
                for (;;) {
                    const int t = next.fetch_add(1, std::memory_order_relaxed);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < s_str_tasks) {
                        const int ci = t / s_nrg;
                        const int rg = t % s_nrg;
                        const int col = s_str_cols[ci];
                        auto& sp = supp_pages[t];
                        if (supp_mp.row_group(rg).columns[col].has_dict_offset) {
                            sp.is_dict = true;
                        } else if (!open_plain_chunk(supp_mp, rg, col, sp.rsc, sp.psc, sp.ptr, sp.bytes)) {
                            ok = false; break;
                        }
                    } else if (t < s_str_tasks + s_nrg) {
                        const int rg = t - s_str_tasks;
                        const int64_t n = supp_mp.row_group(rg).num_rows;
                        if (n) {
                            const size_t ns = static_cast<size_t>(n);
                            if (kbuf.size() < ns) kbuf.resize(ns);
                            if (vbuf.size() < ns) vbuf.resize(ns);
                            if (bbuf.size() < ns) bbuf.resize(ns);
                            if (!read_rg_i64(supp_mp, rg, s_sk_c, kbuf.data(), rsc, dsc, psc) ||
                                !read_rg_int(supp_mp, rg, s_nk_c, vbuf.data(), rsc, dsc, psc) ||
                                !read_rg_i64(supp_mp, rg, s_bal_c, bbuf.data(), rsc, dsc, psc)) {
                                ok = false; dim_done.fetch_add(1, std::memory_order_release); break;
                            }
                            const int64_t base = supp_mp.rg_offset(rg);
                            for (int64_t i = 0; i < n; ++i) {
                                const int64_t sk = kbuf[i], nk = vbuf[i];
                                if (sk <= 0 || sk > s_max) { ok = false; break; }
                                if (nk >= 0 && nk <= rn.max_nationkey && rn.nation_code[nk] != 0u) {
                                    const uint32_t u = static_cast<uint32_t>(sk);
                                    std::atomic_ref<uint32_t>(supp_bits[u >> 5]).fetch_or(
                                        1u << (u & 31u), std::memory_order_relaxed);
                                    supp_row[u] = base + i;
                                    supp_bal[u] = bbuf[i];
                                    supp_ncode[u] = rn.nation_code[nk];
                                }
                            }
                        }
                        dim_done.fetch_add(1, std::memory_order_release);
                    } else if (t < s_str_tasks + dim_tasks) {
                        const int rg = t - s_str_tasks - s_nrg;
                        const int64_t n = part_mp.row_group(rg).num_rows;
                        if (n) {
                            const size_t ns = static_cast<size_t>(n);
                            if (kbuf.size() < ns) kbuf.resize(ns);
                            if (vbuf.size() < ns) vbuf.resize(ns);
                            if (tmatch.size() < ns) tmatch.resize(ns);
                            if (!read_rg_i64(part_mp, rg, p_pk_c, kbuf.data(), rsc, dsc, psc) ||
                                !read_rg_int(part_mp, rg, p_sz_c, vbuf.data(), rsc, dsc, psc) ||
                                !read_rg_mapped_str(part_mp, rg, p_tp_c, tmatch.data(), rsc, dsc, psc,
                                    [suffix](std::string_view sv) -> uint8_t { return sv.ends_with(suffix) ? 1u : 0u; })) {
                                ok = false; dim_done.fetch_add(1, std::memory_order_release); break;
                            }
                            const int64_t base = part_mp.rg_offset(rg);
                            auto& pm = part_matches[rg];
                            for (int64_t i = 0; i < n; ++i) {
                                const int64_t pk = kbuf[i];
                                if (pk <= 0 || pk > p_max) { ok = false; break; }
                                if (vbuf[i] == target_size && tmatch[i]) {
                                    const uint32_t u = static_cast<uint32_t>(pk);
                                    std::atomic_ref<uint32_t>(part_bits[u >> 5]).fetch_or(
                                        1u << (u & 31u), std::memory_order_relaxed);
                                    pm.emplace_back(u, base + i);
                                }
                            }
                        }
                        dim_done.fetch_add(1, std::memory_order_release);
                    } else {
                        while (dim_done.load(std::memory_order_acquire) < dim_tasks &&
                               ok.load(std::memory_order_relaxed)) {
                            std::this_thread::yield();
                        }
                        if (!ok.load(std::memory_order_relaxed)) break;
                        const int rg = t - (s_str_tasks + dim_tasks);
                        const int64_t n = ps_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const int64_t* pks = nullptr;
                        if (!open_rg_i64_view(ps_mp, rg, ps_pk_c, pks, pk_fb, rsc, dsc, psc)) { ok = false; break; }
                        loc_idx.clear();
                        for (int64_t i = 0; i < n; ++i) {
                            const int64_t pk = pks[i];
                            if (pk > 0 && pk <= p_max && ((part_bits[uint32_t(pk) >> 5] >> (uint32_t(pk) & 31u)) & 1u))
                                loc_idx.push_back(static_cast<uint32_t>(i));
                        }
                        if (loc_idx.empty()) continue;
                        const int64_t* sks = nullptr;
                        if (!open_rg_i64_view(ps_mp, rg, ps_sk_c, sks, sk_fb, rsc2, dsc2, psc2)) { ok = false; break; }
                        const uint32_t row_base = static_cast<uint32_t>(ps_mp.rg_offset(rg));
                        for (uint32_t idx : loc_idx) {
                            const int64_t sk = sks[idx];
                            if (sk > 0 && sk <= s_max && ((supp_bits[uint32_t(sk) >> 5] >> (uint32_t(sk) & 31u)) & 1u)) {
                                hits_out.push_back({row_base + idx,
                                                    static_cast<uint64_t>(pks[idx]),
                                                    static_cast<uint64_t>(sk)});
                            }
                        }
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> ps_cst_full_bufs;
        if (!load_multi_table_het(
                ctx,
                {{&ps_mp, ps_cst_c, 8, true, 100}},
                ps_cst_full_bufs, /*gpu_pct=*/100, overlap_q02,
                /*wide_mode=*/false, /*min_gpu_frames=*/32, /*min_gpu_bytes=*/4u << 20))
            throw Error(MA_ENOTSUP, "q02 parallel scan unsupported");

        size_t n_hits = 0;
        for (const auto& v : lane_hits) n_hits += v.size();
        if (!n_hits) {
            export_batch(
                {arrow::field("s_acctbal", arrow::int64()), arrow::field("s_name", arrow::utf8()),
                 arrow::field("n_name", arrow::utf8()), arrow::field("p_partkey", arrow::int64()),
                 arrow::field("p_mfgr", arrow::utf8()), arrow::field("s_address", arrow::utf8()),
                 arrow::field("s_phone", arrow::utf8()), arrow::field("s_comment", arrow::utf8())},
                {make_i64_array({}), make_str_array({}), make_str_array({}), make_i64_array({}),
                 make_str_array({}), make_str_array({}), make_str_array({}), make_str_array({})},
                0, out_schema, out_array);
            return;
        }

        const auto* full_ps_cst = reinterpret_cast<const int64_t*>(read(ps_cst_full_bufs[0].get(), ctx).data);
        auto ps_pk_buf  = gpu::scratch(ctx, uint64_t(n_hits) * 8ull, Fill::unfilled);
        auto ps_sk_buf  = gpu::scratch(ctx, uint64_t(n_hits) * 8ull, Fill::unfilled);
        auto ps_cst_buf = gpu::scratch(ctx, uint64_t(n_hits) * 8ull, Fill::unfilled);
        auto* ps_pk_ptr  = reinterpret_cast<uint64_t*>(mutable_data(ps_pk_buf.get()));
        auto* ps_sk_ptr  = reinterpret_cast<uint64_t*>(mutable_data(ps_sk_buf.get()));
        auto* ps_cst_ptr = reinterpret_cast<int64_t*>(mutable_data(ps_cst_buf.get()));
        {
            size_t pos = 0;
            for (const auto& v : lane_hits) {
                for (const auto& h : v) {
                    ps_pk_ptr[pos] = h.pk;
                    ps_sk_ptr[pos] = h.sk;
                    ps_cst_ptr[pos] = full_ps_cst[h.row];
                    ++pos;
                }
            }
        }

        const uint32_t out_cap = static_cast<uint32_t>(n_hits);
        auto min_cost_buf = gpu::scratch(ctx, (uint64_t(max_pk) + 1ull) * 4ull, Fill::unfilled);
        auto out_pk_buf   = gpu::scratch(ctx, uint64_t(out_cap) * 4ull, Fill::unfilled);
        auto out_sk_buf   = gpu::scratch(ctx, uint64_t(out_cap) * 4ull, Fill::unfilled);
        auto out_cst_buf  = gpu::scratch(ctx, uint64_t(out_cap) * 4ull, Fill::unfilled);
        auto out_cnt_buf  = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        auto err_buf      = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);

        const MAQ02Params params{static_cast<uint32_t>(n_hits), max_pk, max_sk, out_cap};
        {
            gpu::Batch batch(ctx);
            batch.fill(min_cost_buf.get(), 0, (uint64_t(max_pk) + 1ull) * 4ull, 0xffu);
            batch.dispatch("ma_q02_filter_min", params,
                           {gpu::bind_new(ps_pk_buf, ctx), gpu::bind_new(ps_sk_buf, ctx),
                            gpu::bind_new(ps_cst_buf, ctx), gpu::bind_new(part_bits_buf, ctx),
                            gpu::bind_new(supp_bits_buf, ctx), gpu::bind_new(min_cost_buf, ctx),
                            gpu::bind_new(out_pk_buf, ctx), gpu::bind_new(out_sk_buf, ctx),
                            gpu::bind_new(out_cst_buf, ctx), gpu::bind_new(out_cnt_buf, ctx),
                            gpu::bind_new(err_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(n_hits), MA_GPU_THREADS));
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q02 GPU filter/min overflow");
        record_gpu(ctx, 1, 0, 0, 0);

        const uint32_t cnt = gpu::word(out_cnt_buf, ctx);
        const auto* min_cost = reinterpret_cast<const uint32_t*>(read(min_cost_buf.get(), ctx).data);
        const auto* opk = reinterpret_cast<const uint32_t*>(read(out_pk_buf.get(), ctx).data);
        const auto* osk = reinterpret_cast<const uint32_t*>(read(out_sk_buf.get(), ctx).data);
        const auto* ocst = reinterpret_cast<const int32_t*>(read(out_cst_buf.get(), ctx).data);

        struct Cand { int64_t acctbal; uint8_t ncode; uint32_t pk; uint32_t sk; };
        std::vector<Cand> cands;
        cands.reserve(cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            if (static_cast<uint32_t>(ocst[i]) == min_cost[opk[i]]) {
                const uint32_t sk = osk[i];
                cands.push_back({supp_bal[sk], supp_ncode[sk], opk[i], sk});
            }
        }
        std::sort(cands.begin(), cands.end(), [&](const Cand& a, const Cand& b) {
            if (a.acctbal != b.acctbal) return a.acctbal > b.acctbal;
            const auto& na = rn.code_name[a.ncode - 1];
            const auto& nb = rn.code_name[b.ncode - 1];
            if (na != nb) return na < nb;
            return a.pk < b.pk;
        });
        size_t keep = std::min<size_t>(100, cands.size());
        while (keep < cands.size() &&
               cands[keep].acctbal == cands[99].acctbal &&
               rn.code_name[cands[keep].ncode - 1] == rn.code_name[cands[99].ncode - 1]) {
            ++keep;
        }
        cands.resize(keep);

        // Look up part row_id ONLY for the <= ~100 winning partkeys (avoids 16 MB array!).
        std::vector<std::pair<uint32_t, int64_t>> flat_parts;
        size_t tot_pm = 0;
        for (const auto& v : part_matches) tot_pm += v.size();
        flat_parts.reserve(tot_pm);
        for (const auto& v : part_matches) flat_parts.insert(flat_parts.end(), v.begin(), v.end());
        std::sort(flat_parts.begin(), flat_parts.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

        std::vector<int64_t> s_row_ids(keep), p_row_ids(keep);
        for (size_t i = 0; i < keep; ++i) {
            s_row_ids[i] = supp_row[cands[i].sk];
            auto it = std::lower_bound(flat_parts.begin(), flat_parts.end(), cands[i].pk,
                                       [](const auto& a, uint32_t k) { return a.first < k; });
            if (it == flat_parts.end() || it->first != cands[i].pk)
                throw Error(MA_ENOTSUP, "q02 part row lookup miss");
            p_row_ids[i] = it->second;
        }

        // Extract the ~100 winning supplier strings from ALREADY-decompressed pages in < 0.1 ms,
        // and gather p_mfgr (5-value dict) in parallel!
        std::vector<std::string> s_names(keep), s_addrs(keep), s_phones(keep), s_cmts(keep), p_mfgrs;
        std::array<std::vector<std::string>*, 4> s_outs = {&s_cmts, &s_addrs, &s_names, &s_phones};
        struct SReq { int rg; int64_t local; size_t idx; };
        std::vector<SReq> sreqs;
        sreqs.reserve(keep);
        for (size_t i = 0; i < keep; ++i) {
            const int64_t r = s_row_ids[i];
            int lo = 0, hi = s_nrg - 1;
            while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (supp_mp.rg_offset(mid) <= r) lo = mid; else hi = mid - 1; }
            sreqs.push_back({lo, r - supp_mp.rg_offset(lo), i});
        }
        std::sort(sreqs.begin(), sreqs.end(), [](const SReq& a, const SReq& b) {
            return a.rg != b.rg ? a.rg < b.rg : a.local < b.local;
        });
        std::vector<StringGatherReq> fallback_gathers;
        fallback_gathers.push_back({&part_mp, p_mfgr_c, &p_row_ids, &p_mfgrs});
        for (int ci = 0; ci < 4; ++ci) {
            bool any_dict = false;
            for (int rg = 0; rg < s_nrg; ++rg) any_dict |= supp_pages[ci * s_nrg + rg].is_dict;
            if (any_dict) {
                fallback_gathers.push_back({&supp_mp, s_str_cols[ci], &s_row_ids, s_outs[ci]});
            } else {
                for (size_t bi = 0; bi < sreqs.size();) {
                    size_t ei = bi + 1;
                    while (ei < sreqs.size() && sreqs[ei].rg == sreqs[bi].rg) ++ei;
                    const auto& sp = supp_pages[ci * s_nrg + sreqs[bi].rg];
                    const uint8_t* p = sp.ptr;
                    const uint8_t* pend = p + sp.bytes;
                    int64_t cur = 0;
                    const int64_t max_r = sreqs[ei - 1].local;
                    size_t ri = bi;
                    while (cur <= max_r) {
                        if (pend - p < 4) throw Error(MA_ENOTSUP, "q02 supplier string bounds");
                        const uint32_t slen = load_u32(p); p += 4;
                        if (static_cast<size_t>(pend - p) < slen) throw Error(MA_ENOTSUP, "q02 supplier string len");
                        while (ri < ei && sreqs[ri].local == cur) {
                            (*s_outs[ci])[sreqs[ri].idx].assign(reinterpret_cast<const char*>(p), slen);
                            ++ri;
                        }
                        p += slen;
                        ++cur;
                    }
                    bi = ei;
                }
            }
        }
        if (!gather_multi_strings(fallback_gathers))
            throw Error(MA_ENOTSUP, "q02 late string gather failed");

        std::vector<size_t> order(keep);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (cands[a].acctbal != cands[b].acctbal) return cands[a].acctbal > cands[b].acctbal;
            const auto& na = rn.code_name[cands[a].ncode - 1];
            const auto& nb = rn.code_name[cands[b].ncode - 1];
            if (na != nb) return na < nb;
            if (s_names[a] != s_names[b]) return s_names[a] < s_names[b];
            return cands[a].pk < cands[b].pk;
        });
        const size_t out_n = std::min<size_t>(100, order.size());

        std::vector<int64_t> out_bal(out_n), out_pk_v(out_n);
        std::vector<std::string> out_sn(out_n), out_nn(out_n), out_mfgr(out_n), out_addr(out_n), out_ph(out_n), out_cmt(out_n);
        for (size_t i = 0; i < out_n; ++i) {
            const size_t j = order[i];
            out_bal[i] = cands[j].acctbal;
            out_sn[i] = std::move(s_names[j]);
            out_nn[i] = rn.code_name[cands[j].ncode - 1];
            out_pk_v[i] = static_cast<int64_t>(cands[j].pk);
            out_mfgr[i] = std::move(p_mfgrs[j]);
            out_addr[i] = std::move(s_addrs[j]);
            out_ph[i] = std::move(s_phones[j]);
            out_cmt[i] = std::move(s_cmts[j]);
        }

        export_batch(
            {arrow::field("s_acctbal", arrow::int64()), arrow::field("s_name", arrow::utf8()),
             arrow::field("n_name", arrow::utf8()), arrow::field("p_partkey", arrow::int64()),
             arrow::field("p_mfgr", arrow::utf8()), arrow::field("s_address", arrow::utf8()),
             arrow::field("s_phone", arrow::utf8()), arrow::field("s_comment", arrow::utf8())},
            {make_i64_array(out_bal), make_str_array(out_sn), make_str_array(out_nn), make_i64_array(out_pk_v),
             make_str_array(out_mfgr), make_str_array(out_addr), make_str_array(out_ph), make_str_array(out_cmt)},
            static_cast<int64_t>(out_n), out_schema, out_array);
    });
}

// ============================================================================
// Q03: Unified GPU wave (l_extendedprice + o_custkey) ||
//      CPU (l_orderkey + o_orderkey + customer + o_orderdate + l_shipdate/l_discount)
//      + GPU ma_q03_build_ht + ma_q03_probe_agg (with L1-hot order_bits pre-filter!)
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q03(ma_context* ctx, const char* root,
                                          const char* segment, int32_t cutoff_day,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (!segment) throw Error(MA_EINVAL, "null segment");
        const std::string_view seg_sv(segment);

        auto cust_mp = open_table(root, "customer");
        auto ord_mp  = open_table(root, "orders");
        auto li_mp   = open_table(root, "lineitem");
        const int64_t li_rows = li_mp.num_rows();
        const int64_t o_rows  = ord_mp.num_rows();
        if (!li_rows || !o_rows || !cust_mp.num_rows())
            throw Error(MA_ENOTSUP, "empty table in q03");
        gpu::require_gpu(ctx, static_cast<uint64_t>(li_rows));

        const int c_ck_c   = require_col(cust_mp, "c_custkey", PT_INT64);
        const int c_seg_c  = require_col(cust_mp, "c_mktsegment", PT_BYTE_ARRAY);
        const int o_ok_c   = require_col(ord_mp, "o_orderkey", PT_INT64);
        const int o_ck_c   = require_col(ord_mp, "o_custkey", PT_INT64);
        const int o_dt_c   = require_date_i32(ord_mp, "o_orderdate");
        const int o_pr_c   = require_int_col(ord_mp, "o_shippriority");
        const int l_ok_c   = require_col(li_mp, "l_orderkey", PT_INT64);
        const int l_sd_c   = require_date_i32(li_mp, "l_shipdate");
        const int l_prc_c  = require_decimal_i64(li_mp, "l_extendedprice", 2);
        const int l_disc_c = require_decimal_i64(li_mp, "l_discount", 2);

        int64_t c_min = 0, c_max = 0, o_min = 0, o_max = 0;
        if (!read_minmax_i64(cust_mp, c_ck_c, c_min, c_max) || c_min <= 0 || c_max > (64ll << 20) ||
            !read_minmax_i64(ord_mp, o_ok_c, o_min, o_max) || o_min <= 0 || o_max > 0xffffffffll)
            throw Error(MA_ENOTSUP, "q03 key domain outside dense fast path");

        int32_t const_prio = 0;
        const bool is_const_prio = try_const_i32_col(ord_mp, o_pr_c, const_prio);
        const uint64_t cbits_bytes = ((static_cast<uint64_t>(c_max) >> 5) + 1ull) * 4ull;
        auto cust_bits_buf = gpu::scratch(ctx, cbits_bytes, Fill::unfilled);
        auto* cust_bits = reinterpret_cast<uint32_t*>(mutable_data(cust_bits_buf.get()));
        std::memset(cust_bits, 0, cbits_bytes);

        auto l_factor_buf = gpu::scratch(ctx, static_cast<uint64_t>(li_rows), Fill::unfilled);
        auto* l_factor_ptr = mutable_data(l_factor_buf.get());
        auto o_dt_buf = gpu::scratch(ctx, static_cast<uint64_t>(o_rows) * 4ull, Fill::unfilled);
        auto o_pr_buf = gpu::scratch(ctx, is_const_prio ? 16ull : (static_cast<uint64_t>(o_rows) * 4ull), Fill::unfilled);
        auto* o_dt_all = reinterpret_cast<int32_t*>(mutable_data(o_dt_buf.get()));
        auto* o_pr_all = reinterpret_cast<int32_t*>(mutable_data(o_pr_buf.get()));

        auto overlap_q03 = [&]() -> bool {
            const int c_nrg = cust_mp.num_row_groups();
            const int o_nrg = ord_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int total = c_nrg + o_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(total), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rsc, dsc, psc, match, sd_ok, disc_f;
                std::vector<int64_t> cks, prs64;
                for (;;) {
                    const int t = next.fetch_add(1, std::memory_order_relaxed);
                    if (t >= total || !ok.load(std::memory_order_relaxed)) break;
                    if (t < c_nrg) {
                        const int rg = t;
                        const int64_t n = cust_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (cks.size() < ns) cks.resize(ns);
                        if (match.size() < ns) match.resize(ns);
                        if (!read_rg_i64(cust_mp, rg, c_ck_c, cks.data(), rsc, dsc, psc) ||
                            !read_rg_mapped_str(cust_mp, rg, c_seg_c, match.data(), rsc, dsc, psc,
                                [seg_sv](std::string_view sv) -> uint8_t { return sv == seg_sv ? 1u : 0u; })) {
                            ok = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            const int64_t ck = cks[i];
                            if (ck <= 0 || ck > c_max) { ok = false; break; }
                            if (match[i]) {
                                const uint32_t u = static_cast<uint32_t>(ck);
                                std::atomic_ref<uint32_t>(cust_bits[u >> 5]).fetch_or(
                                    1u << (u & 31u), std::memory_order_relaxed);
                            }
                        }
                    } else if (t < c_nrg + o_nrg) {
                        const int rg = t - c_nrg;
                        const int64_t n = ord_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const int64_t base = ord_mp.rg_offset(rg);
                        if (!read_rg_i32(ord_mp, rg, o_dt_c, o_dt_all + base, rsc, dsc, psc)) {
                            ok = false; break;
                        }
                        if (!is_const_prio) {
                            if (ord_mp.column(o_pr_c).physical_type == PT_INT32) {
                                if (!read_rg_i32(ord_mp, rg, o_pr_c, o_pr_all + base, rsc, dsc, psc)) {
                                    ok = false; break;
                                }
                            } else {
                                if (prs64.size() < static_cast<size_t>(n)) prs64.resize(static_cast<size_t>(n));
                                if (!read_rg_i64(ord_mp, rg, o_pr_c, prs64.data(), rsc, dsc, psc)) {
                                    ok = false; break;
                                }
                                for (int64_t i = 0; i < n; ++i) {
                                    if (prs64[i] < INT32_MIN || prs64[i] > INT32_MAX) { ok = false; break; }
                                    o_pr_all[base + i] = static_cast<int32_t>(prs64[i]);
                                }
                            }
                        }
                    } else {
                        const int rg = t - c_nrg - o_nrg;
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (sd_ok.size() < ns) sd_ok.resize(ns);
                        if (disc_f.size() < ns) disc_f.resize(ns);
                        const bool r1 = read_rg_mapped_i32(li_mp, rg, l_sd_c, sd_ok.data(), rsc, dsc, psc,
                            [cutoff_day](int32_t d) -> uint8_t { return d > cutoff_day ? 1u : 0u; });
                        const bool r2 = r1 && read_rg_mapped_i64(li_mp, rg, l_disc_c, disc_f.data(), rsc, dsc, psc,
                            [](int64_t v, bool&) -> uint8_t {
                                return (v >= 0 && v <= 100) ? static_cast<uint8_t>(100 - v) : 255u;
                            });
                        if (!r2) { ok = false; break; }
                        uint8_t* dst = l_factor_ptr + li_mp.rg_offset(rg);
                        for (int64_t i = 0; i < n; ++i) {
                            // A 100% discount has a valid factor of zero.
                            if (!sd_ok[i]) { dst[i] = 255u; continue; }
                            if (disc_f[i] == 255u) { ok = false; break; }
                            dst[i] = disc_f[i];
                        }
                    }
                }
            });
            return ok.load();
        };

        // Wide-mode GPU Zstd runs l_extendedprice + o_custkey TOGETHER with ZERO fallbacks (~26 ms GPU),
        // overlapped with CPU l_orderkey + o_orderkey + customer + o_dt + l_sd/l_disc!
        std::vector<BufferPtr> bufs;
        if (!load_multi_table_het(
                ctx,
                {{&li_mp,  l_prc_c, 8, true},
                 {&ord_mp, o_ck_c,  8, true},
                 {&li_mp,  l_ok_c,  8, false},
                 {&ord_mp, o_ok_c,  8, false}},
                bufs, /*gpu_pct=*/100, overlap_q03, /*wide_mode=*/true))
            throw Error(MA_ENOTSUP, "q03 fast scan unsupported");

        // Size hash table conservatively for ~10-20% of orders (SF10: 15M * 0.25 -> 4M slots = 35% load;
        // if load overflows 128 probes, error==3 returns MA_ENOTSUP!).
        uint32_t ht_size = 1024u;
        while (uint64_t(ht_size) < static_cast<uint64_t>(o_rows) / 4ull + 1024ull) ht_size <<= 1;
        const uint32_t max_ok_filter = (o_max <= (128ll << 20)) ? static_cast<uint32_t>(o_max) : 0u;
        const uint64_t obits_bytes = max_ok_filter ? (((uint64_t(max_ok_filter) >> 5) + 1ull) * 4ull) : 16ull;

        auto ht_keys_buf = gpu::scratch(ctx, uint64_t(ht_size) * 4ull, Fill::zero);
        auto ht_dt_buf   = gpu::scratch(ctx, uint64_t(ht_size) * 4ull, Fill::unfilled);
        auto ht_pr_buf   = gpu::scratch(ctx, uint64_t(ht_size) * 4ull, Fill::unfilled);
        auto ht_rlo_buf  = gpu::scratch(ctx, uint64_t(ht_size) * 4ull, Fill::zero);
        auto ht_rhi_buf  = gpu::scratch(ctx, uint64_t(ht_size) * 4ull, Fill::zero);
        auto zero_hits_buf = gpu::scratch(ctx, (uint64_t(ht_size) / 32u) * sizeof(uint32_t), Fill::zero);
        auto obits_buf   = gpu::scratch(ctx, obits_bytes, Fill::zero);
        auto err_buf     = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);

        const MAQ03BuildParams build_p{
            static_cast<uint32_t>(o_rows), ht_size - 1u, max_ok_filter,
            static_cast<uint32_t>(c_max), static_cast<uint32_t>(cutoff_day),
            static_cast<uint32_t>(const_prio), is_const_prio ? 1u : 0u, 0u};
        const MAQ03Params probe_p{static_cast<uint32_t>(li_rows), ht_size - 1u, max_ok_filter, 0u};
        {
            gpu::Batch batch(ctx);
            batch.dispatch("ma_q03_build_ht", build_p,
                           {gpu::bind_new(bufs[3], ctx), gpu::bind_new(bufs[1], ctx),
                            gpu::bind_new(o_dt_buf, ctx), gpu::bind_new(o_pr_buf, ctx),
                            gpu::bind_new(cust_bits_buf, ctx), gpu::bind_new(ht_keys_buf, ctx),
                            gpu::bind_new(ht_dt_buf, ctx), gpu::bind_new(ht_pr_buf, ctx),
                            gpu::bind_new(obits_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(o_rows), MA_GPU_THREADS * 4u));
            batch.dispatch("ma_q03_probe_agg", probe_p,
                           {gpu::bind_new(bufs[2], ctx), gpu::bind_new(bufs[0], ctx),
                            gpu::bind_new(l_factor_buf, ctx), gpu::bind_new(obits_buf, ctx),
                            gpu::bind_new(ht_keys_buf, ctx), gpu::bind_new(ht_rlo_buf, ctx),
                            gpu::bind_new(ht_rhi_buf, ctx), gpu::bind_new(zero_hits_buf, ctx),
                            gpu::bind_new(err_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * 4u));
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q03 GPU hash table error");
        record_gpu(ctx, 2, 0, 0, 0);

        const auto* hkeys = reinterpret_cast<const uint32_t*>(read(ht_keys_buf.get(), ctx).data);
        const auto* hdt   = reinterpret_cast<const int32_t*>(read(ht_dt_buf.get(), ctx).data);
        const auto* hpr   = reinterpret_cast<const int32_t*>(read(ht_pr_buf.get(), ctx).data);
        const auto* hrlo  = reinterpret_cast<const uint32_t*>(read(ht_rlo_buf.get(), ctx).data);
        const auto* hrhi  = reinterpret_cast<const uint32_t*>(read(ht_rhi_buf.get(), ctx).data);
        const auto* zero_hits = reinterpret_cast<const uint32_t*>(read(zero_hits_buf.get(), ctx).data);

        struct Row3 { uint64_t rev; int32_t dt; int32_t pr; uint32_t ok; };
        auto row_better = [](const Row3& a, const Row3& b) {
            if (a.rev != b.rev) return a.rev > b.rev;
            if (a.dt != b.dt) return a.dt < b.dt;
            return a.ok < b.ok;
        };
        const unsigned tlanes = std::min<unsigned>(parallel::hardware_lanes(), std::max(1u, ht_size / 65536u));
        std::vector<std::vector<Row3>> lane_top(tlanes);
        std::atomic<bool> ovf{false};
        parallel::run_lanes(tlanes, [&](unsigned lane) {
            const uint32_t beg = static_cast<uint32_t>((uint64_t(ht_size) * lane) / tlanes);
            const uint32_t end = static_cast<uint32_t>((uint64_t(ht_size) * (lane + 1)) / tlanes);
            std::vector<Row3> top;
            top.reserve(16);
            uint64_t min_rev = 0;
            for (uint32_t s = beg; s < end; ++s) {
                const uint32_t k = hkeys[s];
                if (!k) continue;
                const uint64_t rev = uint64_t(hrlo[s]) | (uint64_t(hrhi[s]) << 32);
                if (!rev && !(zero_hits[s >> 5] & (1u << (s & 31u)))) continue;
                if (rev > static_cast<uint64_t>(INT64_MAX)) { ovf = true; break; }
                if (top.size() < 10 || rev >= min_rev) {
                    top.push_back({rev, hdt[s], hpr[s], k});
                    std::sort(top.begin(), top.end(), row_better);
                    if (top.size() > 10) top.pop_back();
                    if (top.size() == 10) min_rev = top.back().rev;
                }
            }
            lane_top[lane] = std::move(top);
        });
        if (ovf.load()) throw Error(MA_EOVERFLOW, "q03 revenue exceeds int64");

        std::vector<Row3> merged;
        for (auto& v : lane_top) merged.insert(merged.end(), v.begin(), v.end());
        std::sort(merged.begin(), merged.end(), row_better);
        if (merged.size() > 10) merged.resize(10);

        const size_t out_n = merged.size();
        std::vector<int64_t> out_ok(out_n), out_rev(out_n), out_pr(out_n);
        std::vector<int32_t> out_dt(out_n);
        for (size_t i = 0; i < out_n; ++i) {
            out_ok[i] = static_cast<int64_t>(merged[i].ok);
            out_rev[i] = static_cast<int64_t>(merged[i].rev);
            out_dt[i] = merged[i].dt;
            out_pr[i] = static_cast<int64_t>(merged[i].pr);
        }
        export_batch(
            {arrow::field("l_orderkey", arrow::int64()), arrow::field("revenue", arrow::int64()),
             arrow::field("o_orderdate", arrow::int32()), arrow::field("o_shippriority", arrow::int64())},
            {make_i64_array(out_ok), make_i64_array(out_rev), make_i32_array(out_dt), make_i64_array(out_pr)},
            static_cast<int64_t>(out_n), out_schema, out_array);
    });
}

// ============================================================================
// Q04: Unified 16-core orders+lineitem scan + NEON late-bit pack + GPU semi-join
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q04(ma_context* ctx, const char* root,
                                          int32_t start_day, int32_t end_day,
                                          int64_t* out_counts) {
    return api(ctx, [&] {
        if (!out_counts) throw Error(MA_EINVAL, "null q04 output");
        // Open orders and lineitem in parallel (saves ~0.3 ms).
        MappedParquet ord_mp, li_mp;
        parallel::run_lanes(2, [&](unsigned lane) {
            if (lane == 0) ord_mp = open_table(root, "orders");
            else li_mp = open_table(root, "lineitem");
        });
        const int64_t li_rows = li_mp.num_rows();
        const int64_t o_rows  = ord_mp.num_rows();
        if (!li_rows || !o_rows) {
            std::memset(out_counts, 0, 5 * sizeof(int64_t));
            return;
        }
        gpu::require_gpu(ctx, static_cast<uint64_t>(li_rows));

        const int o_ok_c = require_col(ord_mp, "o_orderkey", PT_INT64);
        const int o_dt_c = require_date_i32(ord_mp, "o_orderdate");
        const int o_pr_c = require_col(ord_mp, "o_orderpriority", PT_BYTE_ARRAY);
        const int l_ok_c = require_col(li_mp, "l_orderkey", PT_INT64);
        const int l_cd_c = require_date_i32(li_mp, "l_commitdate");
        const int l_rd_c = require_date_i32(li_mp, "l_receiptdate");

        const auto order_keys = order_key_range(ord_mp, o_ok_c);
        const uint64_t obits_bytes = ((order_key_span(order_keys) + 31) / 32) * sizeof(uint32_t);
        const uint64_t lbits_bytes = ((static_cast<uint64_t>(li_rows) + 31ull) >> 5) * 4ull;

        auto o_pq_buf   = gpu::scratch(ctx, static_cast<uint64_t>(o_rows), Fill::unfilled);
        auto late_buf   = gpu::scratch(ctx, lbits_bytes, Fill::unfilled);
        auto* o_pq      = mutable_data(o_pq_buf.get());
        auto* late_bits = reinterpret_cast<uint32_t*>(mutable_data(late_buf.get()));

        const int o_nrg = ord_mp.num_row_groups();
        const int l_nrg = li_mp.num_row_groups();
        bool all_li_aligned = true;
        for (int rg = 0; rg < l_nrg; ++rg) {
            if ((li_mp.rg_offset(rg) & 31) != 0) { all_li_aligned = false; break; }
        }

        // Unified GPU+CPU scan: GPU decodes 72% l_orderkey + 72% o_orderkey (~10ms hot / ~21ms cold!)
        // while CPU decodes remaining 28% + o_orderdate/o_orderpriority (1B o_prio_qtr) + l_commitdate<l_receiptdate (~15.5ms)!
        // Followed by 1-batch merged GPU (ma_q04_build_orders + ma_q04_mark_late + ma_q04_count_prio_direct, ~0.7ms!).
        auto overlap_q04 = [&]() -> bool {
            if (!all_li_aligned) parallel_zero(late_bits, lbits_bytes);
            else late_bits[(lbits_bytes / 4) - 1] = 0u;

            const int tot = o_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rsc, dsc, psc, in_d, pr_v;
                std::vector<int32_t> d1, d2;
                for (;;) {
                    const int t = next.fetch_add(1, std::memory_order_relaxed);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < o_nrg) {
                        const int rg = t;
                        const int64_t n = ord_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (in_d.size() < ns) in_d.resize(ns);
                        const bool r1 = read_rg_mapped_i32(ord_mp, rg, o_dt_c, in_d.data(), rsc, dsc, psc,
                            [start_day, end_day](int32_t d) -> uint8_t { return (d >= start_day && d < end_day) ? 1u : 0u; });
                        if (!r1) { ok = false; break; }
                        uint8_t any = 0u;
                        for (int64_t i = 0; i < n; ++i) any |= in_d[i];
                        uint8_t* dst = o_pq + ord_mp.rg_offset(rg);
                        if (!any) { std::memset(dst, 0, ns); continue; }
                        if (pr_v.size() < ns) pr_v.resize(ns);
                        const bool r2 = read_rg_mapped_str(ord_mp, rg, o_pr_c, pr_v.data(), rsc, dsc, psc,
                            [](std::string_view sv) -> uint8_t {
                                if (sv == "1-URGENT") return 1u;
                                if (sv == "2-HIGH") return 2u;
                                if (sv == "3-MEDIUM") return 3u;
                                if (sv == "4-NOT SPECIFIED") return 4u;
                                if (sv == "5-LOW") return 5u;
                                return 255u;
                            });
                        if (!r2) { ok = false; break; }
                        for (int64_t i = 0; i < n; ++i) dst[i] = in_d[i] ? pr_v[i] : 0u;
                    } else {
                        const int rg = t - o_nrg;
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const int64_t base = li_mp.rg_offset(rg);
                        const size_t ns = static_cast<size_t>(n);
                        if (d1.size() < ns) d1.resize(ns);
                        if (d2.size() < ns) d2.resize(ns);
                        if (!read_rg_i32(li_mp, rg, l_cd_c, d1.data(), rsc, dsc, psc) ||
                            !read_rg_i32(li_mp, rg, l_rd_c, d2.data(), rsc, dsc, psc)) {
                            ok = false; break;
                        }
                        if (all_li_aligned) {
                            uint32_t* dst = late_bits + (base >> 5);
                            int64_t i = 0;
#if defined(__ARM_NEON)
                            for (; i + 64 <= n; i += 64) {
                                auto cmp16 = [&](int64_t off) noexcept {
                                    return simd::narrow_mask_u32(
                                        vcltq_s32(vld1q_s32(d1.data() + off),      vld1q_s32(d2.data() + off)),
                                        vcltq_s32(vld1q_s32(d1.data() + off + 4),  vld1q_s32(d2.data() + off + 4)),
                                        vcltq_s32(vld1q_s32(d1.data() + off + 8),  vld1q_s32(d2.data() + off + 8)),
                                        vcltq_s32(vld1q_s32(d1.data() + off + 12), vld1q_s32(d2.data() + off + 12)));
                                };
                                const uint64_t w64 = simd::pack_mask64_u8(cmp16(i), cmp16(i + 16), cmp16(i + 32), cmp16(i + 48));
                                std::memcpy(dst, &w64, 8);
                                dst += 2;
                            }
#endif
                            for (; i + 32 <= n; i += 32) {
                                uint32_t w = 0;
                                for (int b = 0; b < 32; ++b) w |= uint32_t(d1[i + b] < d2[i + b]) << b;
                                *dst++ = w;
                            }
                            if (i < n) {
                                uint32_t w = 0;
                                for (int64_t b = 0; i + b < n; ++b) w |= uint32_t(d1[i + b] < d2[i + b]) << b;
                                *dst = w;
                            }
                        } else {
                            for (int64_t i = 0; i < n; ++i) {
                                if (d1[i] < d2[i]) {
                                    const uint64_t pos = static_cast<uint64_t>(base + i);
                                    std::atomic_ref<uint32_t>(late_bits[pos >> 5]).fetch_or(
                                        1u << (pos & 31u), std::memory_order_relaxed);
                                }
                            }
                        }
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_multi_table_het(
                ctx,
                {{&li_mp,  l_ok_c, 8, true, 72},
                 {&ord_mp, o_ok_c, 8, true, 72}},
                bufs, /*gpu_pct=*/100, overlap_q04,
                /*wide_mode=*/true, /*min_gpu_frames=*/400, /*min_gpu_bytes=*/8u << 20))
            throw Error(MA_ENOTSUP, "q04 fast scan unsupported");

        auto in_qtr_buf = gpu::scratch(ctx, obits_bytes, Fill::zero);
        auto hit_buf    = gpu::scratch(ctx, obits_bytes, Fill::zero);
        auto cnt_buf    = gpu::scratch(ctx, 8 * sizeof(uint32_t), Fill::zero);
        auto err_buf    = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);
        const MAQ04Params p_ord{order_keys, static_cast<uint32_t>(o_rows), 0u};
        const MAQ04Params p_mark{order_keys, static_cast<uint32_t>(li_rows), 0u};
        {
            gpu::Batch batch(ctx);
            batch.dispatch("ma_q04_build_orders", p_ord,
                           {gpu::bind_new(bufs[1], ctx), gpu::bind_new(o_pq_buf, ctx),
                            gpu::bind_new(in_qtr_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(o_rows), MA_GPU_THREADS * 4u));
            batch.dispatch("ma_q04_mark_late", p_mark,
                           {gpu::bind_new(bufs[0], ctx), gpu::bind_new(late_buf, ctx),
                            gpu::bind_new(in_qtr_buf, ctx), gpu::bind_new(hit_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * 4u));
            batch.dispatch("ma_q04_count_prio_direct", p_ord,
                           {gpu::bind_new(bufs[1], ctx), gpu::bind_new(o_pq_buf, ctx),
                            gpu::bind_new(hit_buf, ctx), gpu::bind_new(cnt_buf, ctx)},
                           gpu::groups(static_cast<uint64_t>(o_rows), MA_GPU_THREADS * 4u));
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q04 invalid orderpriority or key");
        const auto* res = reinterpret_cast<const uint32_t*>(read(cnt_buf.get(), ctx).data);
        for (int k = 0; k < 5; ++k) out_counts[k] = static_cast<int64_t>(res[k]);
        record_gpu(ctx, 3, 0, 0, 0);
    });
}

// ============================================================================
// Q05: Unified GPU wave (l_suppkey + l_extendedprice + o_custkey) ||
//      CPU (l_orderkey + o_orderkey + customer + supplier + o_orderdate + l_discount)
//      + GPU ma_q05_join_agg
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q05(ma_context* ctx, const char* root,
                                          const char* region_name,
                                          int32_t start_day, int32_t end_day,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (!region_name) throw Error(MA_EINVAL, "null region_name");
        auto rn = load_region_nations(root, region_name);
        if (rn.code_name.empty() || rn.code_name.size() > MA_Q05_MAX_BINS)
            throw Error(MA_ENOTSUP, "q05 nation bin count outside fast path");

        auto cust_mp = open_table(root, "customer");
        auto supp_mp = open_table(root, "supplier");
        auto ord_mp  = open_table(root, "orders");
        auto li_mp   = open_table(root, "lineitem");
        const int64_t li_rows = li_mp.num_rows();
        const int64_t o_rows  = ord_mp.num_rows();
        if (!li_rows || !o_rows || !cust_mp.num_rows() || !supp_mp.num_rows())
            throw Error(MA_ENOTSUP, "empty table in q05");
        gpu::require_gpu(ctx, static_cast<uint64_t>(li_rows));

        const int c_ck_c   = require_col(cust_mp, "c_custkey", PT_INT64);
        const int c_nk_c   = require_int_col(cust_mp, "c_nationkey");
        const int s_sk_c   = require_col(supp_mp, "s_suppkey", PT_INT64);
        const int s_nk_c   = require_int_col(supp_mp, "s_nationkey");
        const int o_ok_c   = require_col(ord_mp, "o_orderkey", PT_INT64);
        const int o_ck_c   = require_col(ord_mp, "o_custkey", PT_INT64);
        const int o_dt_c   = require_date_i32(ord_mp, "o_orderdate");
        const int l_ok_c   = require_col(li_mp, "l_orderkey", PT_INT64);
        const int l_sk_c   = require_col(li_mp, "l_suppkey", PT_INT64);
        const int l_prc_c  = require_decimal_i64(li_mp, "l_extendedprice", 2);
        const int l_disc_c = require_decimal_i64(li_mp, "l_discount", 2);

        int64_t c_min = 0, c_max = 0, s_min = 0, s_max = 0;
        if (!read_minmax_i64(cust_mp, c_ck_c, c_min, c_max) || c_min <= 0 || c_max > (64ll << 20) ||
            !read_minmax_i64(supp_mp, s_sk_c, s_min, s_max) || s_min <= 0 || s_max > (16ll << 20))
            throw Error(MA_ENOTSUP, "q05 key domain outside dense fast path");

        const auto order_keys = order_key_range(ord_mp, o_ok_c);
        const uint32_t max_sk = static_cast<uint32_t>(s_max);
        auto order_nat_buf = gpu::scratch(ctx, order_key_span(order_keys), Fill::unfilled);
        auto supp_nat_buf  = gpu::scratch(ctx, uint64_t(max_sk) + 1ull, Fill::unfilled);
        auto l_factor_buf  = gpu::scratch(ctx, static_cast<uint64_t>(li_rows), Fill::unfilled);
        auto* order_nat = mutable_data(order_nat_buf.get());
        auto* supp_nat  = mutable_data(supp_nat_buf.get());
        auto* l_factor  = mutable_data(l_factor_buf.get());
        std::vector<uint8_t> cust_nat(static_cast<size_t>(c_max) + 1u, 0u);
        std::vector<uint8_t> o_in_yr(static_cast<size_t>(o_rows), 0u);

        auto overlap_q05 = [&]() -> bool {
            parallel_zero(order_nat, order_key_span(order_keys));
            std::memset(supp_nat, 0, uint64_t(max_sk) + 1ull);

            const int c_nrg = cust_mp.num_row_groups();
            const int s_nrg = supp_mp.num_row_groups();
            const int o_nrg = ord_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = c_nrg + s_nrg + o_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            parallel::run_lanes(lanes, [&](unsigned) {
                std::vector<uint8_t> rsc, dsc, psc;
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
                            if (nk >= 0 && nk <= rn.max_nationkey && rn.nation_code[nk])
                                cust_nat[ck] = rn.nation_code[nk];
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
                            if (nk >= 0 && nk <= rn.max_nationkey && rn.nation_code[nk])
                                supp_nat[sk] = rn.nation_code[nk];
                        }
                    } else if (t < c_nrg + s_nrg + o_nrg) {
                        const int rg = t - c_nrg - s_nrg;
                        const int64_t n = ord_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        if (!read_rg_mapped_i32(ord_mp, rg, o_dt_c, o_in_yr.data() + ord_mp.rg_offset(rg),
                                rsc, dsc, psc, [start_day, end_day](int32_t d) -> uint8_t {
                                    return (d >= start_day && d < end_day) ? 1u : 0u;
                                })) {
                            ok = false; break;
                        }
                    } else {
                        const int rg = t - c_nrg - s_nrg - o_nrg;
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        uint8_t* dst = l_factor + li_mp.rg_offset(rg);
                        if (!read_rg_mapped_i64(li_mp, rg, l_disc_c, dst, rsc, dsc, psc,
                                [](int64_t v, bool& valid) -> uint8_t {
                                    if (v < 0 || v >= 100) { valid = false; return 0u; }
                                    return static_cast<uint8_t>(100 - v);
                                })) {
                            ok = false; break;
                        }
                    }
                }
            });
            return ok.load();
        };

        // Wide-mode GPU Zstd decompresses 86% of (l_suppkey + l_extendedprice + o_custkey) with ZERO fallbacks
        // while CPU decodes remaining 14% + l_orderkey + o_orderkey + cust + supp + o_dt + l_disc!
        std::vector<BufferPtr> bufs;
        if (!load_multi_table_het(
                ctx,
                {{&li_mp,  l_sk_c,  8, true},
                 {&li_mp,  l_prc_c, 8, true},
                 {&ord_mp, o_ck_c,  8, true},
                 {&li_mp,  l_ok_c,  8, false},
                 {&ord_mp, o_ok_c,  8, false}},
                bufs, /*gpu_pct=*/86, overlap_q05, /*wide_mode=*/true))
            throw Error(MA_ENOTSUP, "q05 fast scan unsupported");

        // Scatter qualifying orders into the range-relative nation table in parallel.
        const auto* o_ck_all = reinterpret_cast<const int64_t*>(read(bufs[2].get(), ctx).data);
        const auto* o_ok_all = reinterpret_cast<const int64_t*>(read(bufs[4].get(), ctx).data);
        std::atomic<bool> scatter_ok{true};
        parallel::parallel_for(static_cast<uint64_t>(o_rows), 65536, [&](unsigned, uint64_t beg, uint64_t end) {
            for (uint64_t i = beg; i < end; ++i) {
                if (!o_in_yr[i]) continue;
                const int64_t ck = o_ck_all[i];
                if (ck <= 0 || ck > c_max) continue;
                const uint8_t nat = cust_nat[ck];
                if (!nat) continue;
                const int64_t okey = o_ok_all[i];
                if (okey < order_keys.first || okey > order_keys.last) { scatter_ok = false; break; }
                order_nat[okey - order_keys.first] = nat;
            }
        });
        if (!scatter_ok.load()) throw Error(MA_ENOTSUP, "q05 orderkey out of bounds");

        const uint32_t num_bins = static_cast<uint32_t>(rn.code_name.size());
        const uint64_t groups = gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * MA_TPCH_ROUNDS);
        const uint64_t total_slots = groups * MA_GPU_SIMD_GROUPS * num_bins;
        auto parts_buf = gpu::scratch(ctx, total_slots * sizeof(uint64_t), Fill::unfilled);
        auto err_buf   = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);

        const MAQ05Params params{order_keys, static_cast<uint32_t>(li_rows), max_sk, num_bins, 0u};
        {
            gpu::Batch batch(ctx);
            batch.dispatch("ma_q05_join_agg", params,
                           {gpu::bind_new(bufs[3], ctx), gpu::bind_new(bufs[0], ctx),
                            gpu::bind_new(bufs[1], ctx), gpu::bind_new(l_factor_buf, ctx),
                            gpu::bind_new(order_nat_buf, ctx), gpu::bind_new(supp_nat_buf, ctx),
                            gpu::bind_new(parts_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           groups);
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q05 GPU data outside bounds");
        record_gpu(ctx, 1, 0, 0, 0);

        const auto* parts = reinterpret_cast<const uint64_t*>(read(parts_buf.get(), ctx).data);
        std::array<__uint128_t, MA_Q05_MAX_BINS> sums{};
        const uint64_t n_simd = groups * MA_GPU_SIMD_GROUPS;
        for (uint64_t s = 0; s < n_simd; ++s) {
            for (uint32_t b = 0; b < num_bins; ++b) sums[b] += parts[s * num_bins + b];
        }

        std::vector<std::pair<int64_t, std::string>> rows_out;
        for (uint32_t b = 0; b < num_bins; ++b) {
            if (!sums[b]) continue;
            if (sums[b] > INT64_MAX) throw Error(MA_EOVERFLOW, "q05 revenue exceeds int64");
            rows_out.emplace_back(static_cast<int64_t>(sums[b]), rn.code_name[b]);
        }
        std::sort(rows_out.begin(), rows_out.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });

        std::vector<std::string> out_names;
        std::vector<int64_t> out_revs;
        out_names.reserve(rows_out.size());
        out_revs.reserve(rows_out.size());
        for (auto& [rev, name] : rows_out) {
            out_names.push_back(std::move(name));
            out_revs.push_back(rev);
        }
        export_batch(
            {arrow::field("n_name", arrow::utf8()), arrow::field("revenue", arrow::int64())},
            {make_str_array(out_names), make_i64_array(out_revs)},
            static_cast<int64_t>(out_revs.size()), out_schema, out_array);
    });
}

} // namespace ma::parquet_scan::tpch
