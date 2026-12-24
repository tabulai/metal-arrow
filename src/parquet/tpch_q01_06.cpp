// Fused Parquet-to-Metal query routes for TPC-H Q01–Q06.
// Every function opens and reads its Parquet files on every call, checks what it
// assumes about schemas, values and overflow, runs on the CPU and, where that
// saves time, on the Metal GPU, and returns MA_ENOTSUP if the assumptions do not
// hold. The benchmark then runs an earlier plan.

#include "tpch_q01.hpp"
#include "tpch_stream.hpp"
#include "../kernels/price_totals.h"
#include "../kernels/tpch_fused.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace ma::parquet_scan::tpch {

// ============================================================================
// Q01: a code per row from six columns, and prices added up by code as they are decoded
// ============================================================================
static ma_status tpch_q01(ma_context* ctx, const char* root, int32_t cutoff_day,
                          int64_t* out, uint32_t capacity, bool wide) {
    return api(ctx, [&] {
        if (!out || capacity != MA_Q01_CATEGORIES * 6 * (wide ? 2 : 1))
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

        auto codes = gpu::scratch(ctx, static_cast<uint64_t>(rows) * sizeof(uint16_t), Fill::unfilled);
        auto* const code = reinterpret_cast<uint16_t*>(mutable_data(codes.get()));
        const int nrg = li.num_row_groups();
        const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(nrg), parallel::hardware_lanes());
        std::vector<q01::Counts> counts(lanes);
        std::vector<BufferPtr> prices;
        std::optional<q01::PriceSums> price_sums;

        auto encode = [&](het::DecodeWave& wave) -> bool {
            price_sums.emplace(ctx, codes.get(), prices[0].get(), wave.jobs());
            wave.set_follower(*price_sums);
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            wave.run(lanes, [&](unsigned lane) {
                RowGroupPages pages;
                q01::Columns in;
                q01::Counts mine;
                bool known = true;  // whether every flag and status so far has a category
                const auto index = [&known](std::string_view letters, std::string_view s) -> uint8_t {
                    const size_t at = s.size() == 1 ? letters.find(s[0]) : letters.npos;
                    known &= at != letters.npos;
                    return static_cast<uint8_t>(at);
                };
                const auto flag = [&](std::string_view s) { return index("ANR", s); };
                const auto status = [&](std::string_view s) { return index("FO", s); };
                const auto units = [](int64_t v, bool& valid) -> uint8_t {
                    valid = v >= 0 && v % 100 == 0 && v / 100 <= UINT8_MAX;
                    return static_cast<uint8_t>(v / 100);
                };
                const auto rate = [](int64_t v, bool& valid) -> uint8_t {
                    valid = v >= 0 && v < int64_t{MA_Q01_RATES};
                    return static_cast<uint8_t>(v);
                };
                for (;;) {
                    const int task = wave.next(next, nrg);
                    if (task >= nrg || !ok.load(std::memory_order_relaxed)) break;
                    const int rg = li.nth(task);
                    const int64_t n = li.row_group(rg).num_rows;
                    if (!n) continue;
                    in.resize(static_cast<size_t>(n));
                    pages.load(li, rg, {c_sd, c_rf, c_ls, c_qty, c_disc, c_tax});
                    if (!read_rg_mapped_i32(li, rg, c_sd, in.kept.data(), pages,
                                            [=](int32_t day) -> uint8_t { return day <= cutoff_day; }) ||
                        !read_rg_mapped_str(li, rg, c_rf, in.flag.data(), pages, flag) ||
                        !read_rg_mapped_str(li, rg, c_ls, in.status.data(), pages, status) ||
                        !read_rg_mapped_i64(li, rg, c_qty, in.units.data(), pages, units) ||
                        !read_rg_mapped_i64(li, rg, c_disc, in.discount.data(), pages, rate) ||
                        !read_rg_mapped_i64(li, rg, c_tax, in.tax.data(), pages, rate) || !known) {
                        ok = false;
                        break;
                    }
                    q01::encode(in, static_cast<size_t>(n), code + li.rg_offset(rg), mine);
                    price_sums->encoded(lane, li.rg_offset(rg), n);
                }
                counts[lane] = mine;
            });
            return ok.load();
        };
        if (!load_columns(ctx, {{&li, c_prc}}, prices, /*other_us=*/16.0 * row_group_units(li), encode))
            throw Error(MA_ENOTSUP, "q01 fast scan unsupported");

        q01::Totals totals{};
        uint8_t highest_rate = 0;
        for (const q01::Counts& mine : counts) {
            mine.add_to(totals);
            highest_rate = std::max(highest_rate, mine.highest_rate);
        }
        if (!price_sums->add_to(totals, highest_rate)) throw Error(MA_ENOTSUP, "q01 data outside fast path bounds");
        for (const q01::Sums& s : totals) {
            for (const __uint128_t val : {s.units, s.price, s.discounted, s.charge, s.discount, s.rows}) {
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

        auto overlap_pack = [&](het::DecodeWave& wave) -> bool {
            const int nrg = li.num_row_groups();
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(nrg), parallel::hardware_lanes());
            wave.run(lanes, [&](unsigned) {
                RowGroupPages pages;
                std::vector<uint8_t> in_dates, small_qty;
                for (;;) {
                    const int task = wave.next(next, nrg);
                    if (task >= nrg || !ok.load(std::memory_order_relaxed)) break;
                    const int rg = li.nth(task);
                    const int64_t n = li.row_group(rg).num_rows;
                    if (!n) continue;
                    const size_t ns = static_cast<size_t>(n);
                    if (in_dates.size() < ns) in_dates.resize(ns);
                    if (small_qty.size() < ns) small_qty.resize(ns);
                    uint8_t* const dst = disc_ptr + li.rg_offset(rg);
                    pages.load(li, rg, {c_sd, c_disc, c_qty});
                    if (!read_rg_mapped_i32(li, rg, c_sd, in_dates.data(), pages, [=](int32_t d) {
                            return mask_if(d >= start_day && d < end_day);
                        }) ||
                        !read_rg_mapped_i64(li, rg, c_qty, small_qty.data(), pages, [=](int64_t v, bool& valid) {
                            valid &= v % 100 == 0;
                            return mask_if(v < max_qty_scaled);
                        }) ||
                        !read_rg_mapped_i64(li, rg, c_disc, dst, pages, [=](int64_t v, bool&) {
                            return v >= min_disc && v <= max_disc ? uint8_t(v + 1) : uint8_t(0);
                        })) {
                        ok = false; break;
                    }
                    keep_common(dst, in_dates.data(), n);
                    keep_common(dst, small_qty.data(), n);
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_columns(ctx, {{&li, c_prc}}, bufs,
                          /*other_us=*/7 * row_group_units(li), overlap_pack))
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
// Q02: The cheapest suppliers of a region for the wanted parts.
// One region of lanes decodes the texts of the suppliers, then marks the wanted parts and suppliers
// and picks the partsupp rows that match both. Their costs come from a column that is decoded in
// full, with the GPU's help if it is long.
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q02(ma_context* ctx, const char* root,
                                          int32_t target_size, const char* type_suffix,
                                          const char* region_name,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (!type_suffix || !region_name) throw Error(MA_EINVAL, "null q02 args");
        const std::string_view suffix(type_suffix);
        RegionNations nations;
        MappedParquet part_mp, supp_mp, ps_mp;
        parallel::run_lanes(4, [&](unsigned lane) {
            if (lane == 0) nations = load_region_nations(root, region_name);
            else if (lane == 1) supp_mp = open_table(root, "supplier");
            else if (lane == 2) part_mp = open_table(root, "part");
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
        StringColumn names(supp_mp, require_col(supp_mp, "s_name", PT_BYTE_ARRAY));
        StringColumn addresses(supp_mp, require_col(supp_mp, "s_address", PT_BYTE_ARRAY));
        StringColumn phones(supp_mp, require_col(supp_mp, "s_phone", PT_BYTE_ARRAY));
        StringColumn comments(supp_mp, require_col(supp_mp, "s_comment", PT_BYTE_ARRAY));

        const int ps_pk_c  = require_col(ps_mp, "ps_partkey", PT_INT64);
        const int ps_sk_c  = require_col(ps_mp, "ps_suppkey", PT_INT64);
        const int ps_cst_c = require_decimal_i64(ps_mp, "ps_supplycost", 2);

        int64_t p_min = 0, p_max = 0, s_min = 0, s_max = 0;
        if (!read_minmax_i64(part_mp, p_pk_c, p_min, p_max) || p_min <= 0 || p_max > (32ll << 20) ||
            !read_minmax_i64(supp_mp, s_sk_c, s_min, s_max) || s_min <= 0 || s_max > (16ll << 20))
            throw Error(MA_ENOTSUP, "q02 key domain outside dense fast path");

        // The wanted parts, and by row group those with their makers.
        struct Part { uint32_t key; uint16_t maker; };
        KeySet wanted_parts(static_cast<uint64_t>(p_max));
        std::vector<std::vector<Part>> parts(static_cast<size_t>(part_mp.num_row_groups()));
        LabelNumbers maker_numbers;
        maker_numbers.prepare(part_mp, p_mfgr_c);
        // The suppliers of the region. Only their entries, by key, are filled in.
        struct Supplier { int64_t row, balance; uint8_t nation; };
        KeySet region_suppliers(static_cast<uint64_t>(s_max));
        auto supplier_buf = gpu::scratch(ctx, (static_cast<uint64_t>(s_max) + 1) * sizeof(Supplier), Fill::unfilled);
        auto* const suppliers = reinterpret_cast<Supplier*>(mutable_data(supplier_buf.get()));
        // The partsupp rows of these parts and suppliers.
        struct Offer { int64_t row, cost; uint32_t part, supplier; };
        std::vector<std::vector<Offer>> lane_offers(parallel::hardware_lanes());

        // A lane's memory for the columns of one row group.
        struct Columns {
            std::vector<int64_t> keys, others;
            std::vector<uint8_t> codes, matches;
            std::vector<uint16_t> makers;
            std::vector<uint32_t> rows;
            void reserve(size_t n) {
                if (rows.size() >= n) return;
                codes.resize(n);
                matches.resize(n);
                makers.resize(n);
                rows.resize(n);
            }
        };
        auto read_suppliers = [&](int rg, RowGroupPages& pages, Columns& c) {
            const int64_t n = supp_mp.row_group(rg).num_rows, first = supp_mp.rg_offset(rg);
            const int64_t *keys = nullptr, *balances = nullptr;
            const auto nation_code = [&](int64_t key) {
                return key >= 0 && key <= nations.max_nationkey ? nations.nation_code[key] : uint8_t(0);
            };
            if (!open_rg_i64_view(supp_mp, rg, s_sk_c, keys, c.keys, pages) ||
                !open_rg_i64_view(supp_mp, rg, s_bal_c, balances, c.others, pages) ||
                !read_rg_mapped_int(supp_mp, rg, s_nk_c, c.codes.data(), pages, nation_code)) return false;
            for (int64_t i = 0; i < n; ++i) {
                if (!c.codes[i]) continue;
                if (keys[i] <= 0 || keys[i] > s_max || !region_suppliers.add(keys[i])) return false;
                suppliers[keys[i]] = {first + i, balances[i], c.codes[i]};
            }
            return true;
        };
        auto read_parts = [&](int rg, RowGroupPages& pages, Columns& c) {
            const int64_t n = part_mp.row_group(rg).num_rows;
            const int64_t* keys = nullptr;
            if (!open_rg_i64_view(part_mp, rg, p_pk_c, keys, c.keys, pages) ||
                !read_rg_mapped_int(part_mp, rg, p_sz_c, c.codes.data(), pages,
                                    [&](int64_t size) { return uint8_t(size == target_size); }) ||
                !read_rg_mapped_str(part_mp, rg, p_tp_c, c.matches.data(), pages,
                                    [&](std::string_view type) { return uint8_t(type.ends_with(suffix)); }) ||
                !read_rg_mapped_str(part_mp, rg, p_mfgr_c, c.makers.data(), pages,
                                    [&](std::string_view maker) { return maker_numbers.get(maker); })) return false;
            const uint8_t *const sizes = c.codes.data(), *const types = c.matches.data();
            const size_t count = select_rows(n, c.rows.data(), [=](int64_t i) { return sizes[i] & types[i]; });
            for (size_t k = 0; k < count; ++k) {
                const uint32_t i = c.rows[k];
                if (keys[i] <= 0 || keys[i] > p_max || !wanted_parts.add(keys[i])) return false;
                parts[rg].push_back({static_cast<uint32_t>(keys[i]), c.makers[i]});
            }
            return true;
        };
        auto pick_offers = [&](int rg, RowGroupPages& pages, Columns& c, std::vector<Offer>& offers) {
            const int64_t n = ps_mp.row_group(rg).num_rows, first = ps_mp.rg_offset(rg);
            const int64_t *part_keys = nullptr, *supplier_keys = nullptr;
            if (!open_rg_i64_view(ps_mp, rg, ps_pk_c, part_keys, c.keys, pages) ||
                !open_rg_i64_view(ps_mp, rg, ps_sk_c, supplier_keys, c.others, pages)) return false;
            const size_t count = select_rows(n, c.rows.data(), [&](int64_t i) { return wanted_parts.holds(part_keys[i]); });
            for (size_t k = 0; k < count; ++k) {
                const uint32_t i = c.rows[k];
                if (region_suppliers.holds(supplier_keys[i]))
                    offers.push_back({first + i, 0, static_cast<uint32_t>(part_keys[i]), static_cast<uint32_t>(supplier_keys[i])});
            }
            return true;
        };

        RowGroupQueue queue({{&supp_mp, {s_sk_c, s_nk_c, s_bal_c}},
                             {&part_mp, {p_pk_c, p_sz_c, p_tp_c, p_mfgr_c}},
                             {&supp_mp, {addresses.column()}},
                             {&supp_mp, {comments.column()}},
                             {&supp_mp, {phones.column()}},
                             {&supp_mp, {names.column()}},
                             {&ps_mp, {ps_pk_c, ps_sk_c}, /*waits=*/true}}, /*slow_first=*/6);
        auto find_offers = [&](het::DecodeWave& wave) {
            std::atomic<int> tables_left{part_mp.num_row_groups() + supp_mp.num_row_groups()};
            std::atomic<bool> ok{true};
            RowGroupStream<> stream;
            wave.run(queue.lanes(), [&](unsigned lane) {
                Columns c;
                stream_when_ready(
                    stream, ok, [&](RowGroupRequest& request, bool no_wait) { return queue.take(request, no_wait, wave); },
                    [&](const RowGroupRequest& request) {
                        return request.file != &ps_mp || !tables_left.load(std::memory_order_acquire);
                    },
                    [&](const RowGroupRequest& request, RowGroupPages& pages) {
                        const int rg = request.row_group;
                        c.reserve(static_cast<size_t>(request.file->row_group(rg).num_rows));
                        if (request.columns.size() == 1) {
                            for (StringColumn* text : {&names, &addresses, &phones, &comments})
                                if (text->column() == request.columns[0]) return text->add(rg, pages);
                        }
                        if (request.file == &ps_mp) return pick_offers(rg, pages, c, lane_offers[lane]);
                        if (!(request.file == &part_mp ? read_parts(rg, pages, c) : read_suppliers(rg, pages, c))) return false;
                        tables_left.fetch_sub(1, std::memory_order_release);
                        return true;
                    });
            });
            return ok.load();
        };
        std::vector<BufferPtr> cost_buf;
        if (!load_columns(ctx, {{&ps_mp, ps_cst_c}}, cost_buf, /*other_us=*/31.3 * row_group_units(ps_mp), find_offers))
            throw Error(MA_ENOTSUP, "q02 parallel scan unsupported");

        // The lowest cost of each wanted part, and the offers that have it.
        const auto* const costs = reinterpret_cast<const int64_t*>(read(cost_buf[0].get(), ctx).data);
        std::vector<int64_t> lowest(wanted_parts.enumerate(), INT64_MAX);
        for (auto& offers : lane_offers)
            for (Offer& offer : offers) {
                offer.cost = costs[offer.row];
                int64_t& low = lowest[wanted_parts.place(offer.part)];
                low = std::min(low, offer.cost);
            }
        std::vector<Offer> best;
        for (const auto& offers : lane_offers)
            for (const Offer& offer : offers)
                if (offer.cost == lowest[wanted_parts.place(offer.part)]) best.push_back(offer);

        const auto nation_of = [&](const Supplier& s) -> const std::string& { return nations.code_name[s.nation - 1]; };
        const auto before = [&](const Offer& a, const Offer& b) {
            const Supplier &x = suppliers[a.supplier], &y = suppliers[b.supplier];
            if (x.balance != y.balance) return x.balance > y.balance;
            if (const int order = nation_of(x).compare(nation_of(y))) return order < 0;
            if (const int order = names[x.row].compare(names[y.row])) return order < 0;
            return a.part != b.part ? a.part < b.part : a.row < b.row;
        };
        const size_t rows = std::min<size_t>(100, best.size());
        std::partial_sort(best.begin(), best.begin() + rows, best.end(), before);
        best.resize(rows);

        std::vector<uint16_t> maker_of(lowest.size());
        for (const auto& group : parts)
            for (const Part& part : group) maker_of[wanted_parts.place(part.key)] = part.maker;
        std::vector<uint32_t> maker_place;
        const std::vector<std::string> makers = maker_numbers.sorted(maker_place);

        std::vector<int64_t> out_balance, out_part;
        std::vector<std::string> out_name, out_nation, out_maker, out_address, out_phone, out_comment;
        for (const Offer& offer : best) {
            const Supplier& supplier = suppliers[offer.supplier];
            out_balance.push_back(supplier.balance);
            out_name.emplace_back(names[supplier.row]);
            out_nation.push_back(nation_of(supplier));
            out_part.push_back(offer.part);
            out_maker.push_back(makers[maker_place[maker_of[wanted_parts.place(offer.part)]]]);
            out_address.emplace_back(addresses[supplier.row]);
            out_phone.emplace_back(phones[supplier.row]);
            out_comment.emplace_back(comments[supplier.row]);
        }
        export_batch(
            {arrow::field("s_acctbal", arrow::int64()), arrow::field("s_name", arrow::utf8()),
             arrow::field("n_name", arrow::utf8()), arrow::field("p_partkey", arrow::int64()),
             arrow::field("p_mfgr", arrow::utf8()), arrow::field("s_address", arrow::utf8()),
             arrow::field("s_phone", arrow::utf8()), arrow::field("s_comment", arrow::utf8())},
            {make_i64_array(out_balance), make_str_array(out_name), make_str_array(out_nation), make_i64_array(out_part),
             make_str_array(out_maker), make_str_array(out_address), make_str_array(out_phone), make_str_array(out_comment)},
            static_cast<int64_t>(rows), out_schema, out_array);
    });
}

// ============================================================================
// Q03: The ten orders of one market segment with the highest revenue that is not shipped yet.
// The lanes mark the segment's customers and turn dates and discounts into a factor for each line. The
// GPU puts the wanted orders into a hash table, with a bitmap in front of it, and adds up their lines.
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q03(ma_context* ctx, const char* root,
                                          const char* segment, int32_t cutoff_day,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (!segment) throw Error(MA_EINVAL, "null segment");
        const std::string_view seg_sv(segment);

        MappedParquet cust_mp, ord_mp, li_mp;
        parallel::run_lanes(3, [&](unsigned lane) {
            if (lane == 0) li_mp = open_table(root, "lineitem");
            else if (lane == 1) ord_mp = open_table(root, "orders");
            else cust_mp = open_table(root, "customer");
        });
        const int64_t li_rows = li_mp.num_rows();
        const int64_t o_rows  = ord_mp.num_rows();
        if (!li_rows || !o_rows || !cust_mp.num_rows())
            throw Error(MA_ENOTSUP, "empty table in q03");
        gpu::require_gpu(ctx, static_cast<uint64_t>(std::max(li_rows, o_rows)));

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

        auto overlap_q03 = [&](het::DecodeWave& wave) -> bool {
            const int c_nrg = cust_mp.num_row_groups();
            const int o_nrg = ord_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int total = c_nrg + o_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(total), parallel::hardware_lanes());
            wave.run(lanes, [&](unsigned) {
                RowGroupPages pages;
                std::vector<uint8_t> match, shipped_after, disc_f;
                std::vector<int64_t> cks, prs64;
                for (;;) {
                    const int t = wave.next(next, total, total - l_nrg);
                    if (t >= total || !ok.load(std::memory_order_relaxed)) break;
                    if (t < c_nrg) {
                        const int rg = cust_mp.nth(t);
                        const int64_t n = cust_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (cks.size() < ns) cks.resize(ns);
                        if (match.size() < ns) match.resize(ns);
                        pages.load(cust_mp, rg, {c_ck_c, c_seg_c});
                        if (!read_rg_i64(cust_mp, rg, c_ck_c, cks.data(), pages) ||
                            !read_rg_mapped_str(cust_mp, rg, c_seg_c, match.data(), pages,
                                [seg_sv](std::string_view sv) -> uint8_t { return sv == seg_sv ? 1u : 0u; })) {
                            ok = false; break;
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            const int64_t ck = cks[i];
                            if (ck <= 0 || ck > c_max) { ok = false; break; }
                            if (match[i]) {
                                if (!set_bit_once(cust_bits, static_cast<uint64_t>(ck))) { ok = false; break; }
                            }
                        }
                    } else if (t < c_nrg + o_nrg) {
                        const int rg = ord_mp.nth(t - c_nrg);
                        const int64_t n = ord_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const int64_t base = ord_mp.rg_offset(rg);
                        pages.load(ord_mp, rg, {o_dt_c, o_pr_c});
                        if (!read_rg_i32(ord_mp, rg, o_dt_c, o_dt_all + base, pages)) {
                            ok = false; break;
                        }
                        if (is_const_prio) {
                            // The statistics may be wrong, so the values have to agree.
                            if (!has_only(ord_mp, rg, o_pr_c, const_prio, match, pages)) { ok = false; break; }
                        } else {
                            if (ord_mp.column(o_pr_c).physical_type == PT_INT32) {
                                if (!read_rg_i32(ord_mp, rg, o_pr_c, o_pr_all + base, pages)) {
                                    ok = false; break;
                                }
                            } else {
                                if (prs64.size() < static_cast<size_t>(n)) prs64.resize(static_cast<size_t>(n));
                                if (!read_rg_i64(ord_mp, rg, o_pr_c, prs64.data(), pages)) {
                                    ok = false; break;
                                }
                                for (int64_t i = 0; i < n; ++i) {
                                    if (prs64[i] < INT32_MIN || prs64[i] > INT32_MAX) { ok = false; break; }
                                    o_pr_all[base + i] = static_cast<int32_t>(prs64[i]);
                                }
                            }
                        }
                    } else {
                        const int rg = li_mp.nth(t - c_nrg - o_nrg);
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (shipped_after.size() < ns) shipped_after.resize(ns);
                        if (disc_f.size() < ns) disc_f.resize(ns);
                        pages.load(li_mp, rg, {l_sd_c, l_disc_c});
                        // A 100% discount has a valid factor of zero, so 255 marks the rows to skip.
                        if (!read_rg_mapped_i32(li_mp, rg, l_sd_c, shipped_after.data(), pages,
                                [=](int32_t d) { return mask_if(d > cutoff_day); }) ||
                            !read_rg_mapped_i64(li_mp, rg, l_disc_c, disc_f.data(), pages,
                                [](int64_t v, bool&) { return v >= 0 && v <= 100 ? uint8_t(100 - v) : uint8_t(255); }) ||
                            !select_values(shipped_after.data(), disc_f.data(), n, 255, 255,
                                           l_factor_ptr + li_mp.rg_offset(rg))) {
                            ok = false; break;
                        }
                    }
                }
            });
            return ok.load();
        };

        std::vector<BufferPtr> bufs;
        if (!load_columns(ctx, {{&li_mp, l_prc_c}, {&ord_mp, o_ck_c}, {&li_mp, l_ok_c}, {&ord_mp, o_ok_c}}, bufs,
                          /*other_us=*/14.4 * row_group_units(li_mp), overlap_q03))
            throw Error(MA_ENOTSUP, "q03 fast scan unsupported");

        // About a tenth of all orders qualify. If many more do, the kernel finds no slot within its
        // probes and the plan declines.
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
        auto blocks_buf  = gpu::scratch(ctx, top_block_bytes(ht_size), Fill::unfilled);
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
            encode_top_blocks(batch, ctx, ht_size, ht_rlo_buf, ht_rhi_buf, zero_hits_buf, blocks_buf);
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q03 GPU hash table error");
        record_gpu(ctx, 3, 0, 0, 0);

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
        const std::vector<Row3> top = top_rows<Row3>(blocks_buf, ctx, ht_size, 10, [&](uint32_t s, Row3& row) {
            row = {uint64_t(hrlo[s]) | (uint64_t(hrhi[s]) << 32), hdt[s], hpr[s], hkeys[s]};
            return row.rev || (zero_hits[s >> 5] & (1u << (s & 31u)));
        }, row_better);

        const size_t out_n = top.size();
        std::vector<int64_t> out_ok(out_n), out_rev(out_n), out_pr(out_n);
        std::vector<int32_t> out_dt(out_n);
        for (size_t i = 0; i < out_n; ++i) {
            out_ok[i] = static_cast<int64_t>(top[i].ok);
            out_rev[i] = static_cast<int64_t>(top[i].rev);
            out_dt[i] = top[i].dt;
            out_pr[i] = static_cast<int64_t>(top[i].pr);
        }
        export_batch(
            {arrow::field("l_orderkey", arrow::int64()), arrow::field("revenue", arrow::int64()),
             arrow::field("o_orderdate", arrow::int32()), arrow::field("o_shippriority", arrow::int64())},
            {make_i64_array(out_ok), make_i64_array(out_rev), make_i32_array(out_dt), make_i64_array(out_pr)},
            static_cast<int64_t>(out_n), out_schema, out_array);
    });
}

// ============================================================================
// Q04: The orders of a quarter with a line that was received late, by priority.
// The lanes note the priority of the quarter's orders and mark the late lines. The GPU joins them.
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q04(ma_context* ctx, const char* root,
                                          int32_t start_day, int32_t end_day,
                                          int64_t* out_counts) {
    return api(ctx, [&] {
        if (!out_counts) throw Error(MA_EINVAL, "null q04 output");
        MappedParquet ord_mp, li_mp;
        parallel::run_lanes(2, [&](unsigned lane) {
            if (lane == 0) li_mp = open_table(root, "lineitem");
            else ord_mp = open_table(root, "orders");
        });
        const int64_t li_rows = li_mp.num_rows();
        const int64_t o_rows  = ord_mp.num_rows();
        if (!li_rows || !o_rows) {
            std::memset(out_counts, 0, 5 * sizeof(int64_t));
            return;
        }
        gpu::require_gpu(ctx, static_cast<uint64_t>(std::max(li_rows, o_rows)));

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

        auto overlap_q04 = [&](het::DecodeWave& wave) -> bool {
            clear_shared_words(li_mp, late_bits);

            const int tot = o_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            wave.run(lanes, [&](unsigned) {
                RowGroupPages pages;
                std::vector<uint8_t> in_d;
                DayColumns days;
                for (;;) {
                    const int t = wave.next(next, tot, tot - l_nrg);
                    if (t >= tot || !ok.load(std::memory_order_relaxed)) break;
                    if (t < o_nrg) {
                        const int rg = ord_mp.nth(t);
                        const int64_t n = ord_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        const size_t ns = static_cast<size_t>(n);
                        if (in_d.size() < ns) in_d.resize(ns);
                        pages.load(ord_mp, rg, {o_dt_c, o_pr_c});
                        uint8_t* const dst = o_pq + ord_mp.rg_offset(rg);
                        if (!read_rg_mapped_i32(ord_mp, rg, o_dt_c, in_d.data(), pages,
                                [=](int32_t d) { return mask_if(d >= start_day && d < end_day); }) ||
                            !read_rg_mapped_str(ord_mp, rg, o_pr_c, dst, pages,
                                [](std::string_view sv) -> uint8_t {
                                    if (sv == "1-URGENT") return 1u;
                                    if (sv == "2-HIGH") return 2u;
                                    if (sv == "3-MEDIUM") return 3u;
                                    if (sv == "4-NOT SPECIFIED") return 4u;
                                    if (sv == "5-LOW") return 5u;
                                    return 255u;
                                })) {
                            ok = false; break;
                        }
                        keep_common(dst, in_d.data(), n);
                    } else {
                        const int rg = li_mp.nth(t - o_nrg);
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
        if (!load_columns(ctx, {{&li_mp, l_ok_c}, {&ord_mp, o_ok_c}}, bufs,
                          /*other_us=*/7.5 * row_group_units(li_mp), overlap_q04))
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
// Q05: Revenue of each nation of a region from customers and suppliers of that nation.
// The lanes look up the nations of customers and suppliers by key and select orders by date. The GPU
// stores the customer's nation of each wanted order in a dense table and adds up the lines.
// ============================================================================
extern "C" ma_status metal_arrow_tpch_q05(ma_context* ctx, const char* root,
                                          const char* region_name,
                                          int32_t start_day, int32_t end_day,
                                          ArrowSchema* out_schema, ArrowArray* out_array) {
    return api(ctx, [&] {
        if (!region_name) throw Error(MA_EINVAL, "null region_name");
        RegionNations rn;
        MappedParquet cust_mp, supp_mp, ord_mp, li_mp;
        parallel::run_lanes(3, [&](unsigned lane) {
            if (lane == 0) li_mp = open_table(root, "lineitem");
            else if (lane == 1) {
                ord_mp = open_table(root, "orders");
                supp_mp = open_table(root, "supplier");
            } else {
                rn = load_region_nations(root, region_name);
                cust_mp = open_table(root, "customer");
            }
        });
        if (rn.code_name.empty() || rn.code_name.size() > MA_Q05_MAX_BINS)
            throw Error(MA_ENOTSUP, "q05 nation bin count outside fast path");
        // The result has one row per name.
        if (std::set<std::string_view>(rn.code_name.begin(), rn.code_name.end()).size() != rn.code_name.size())
            throw Error(MA_ENOTSUP, "q05 two nations with one name");

        const int64_t li_rows = li_mp.num_rows();
        const int64_t o_rows  = ord_mp.num_rows();
        if (!li_rows || !o_rows || !cust_mp.num_rows() || !supp_mp.num_rows())
            throw Error(MA_ENOTSUP, "empty table in q05");
        gpu::require_gpu(ctx, static_cast<uint64_t>(std::max(li_rows, o_rows)));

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
        auto order_class_buf = gpu::scratch(ctx, order_class_bytes(order_keys), Fill::unfilled);
        auto supp_nat_buf  = gpu::scratch(ctx, uint64_t(max_sk) + 1ull, Fill::unfilled);
        auto cust_nat_buf  = gpu::scratch(ctx, static_cast<uint64_t>(c_max) + 1ull, Fill::unfilled);
        auto o_in_yr_buf   = gpu::scratch(ctx, static_cast<uint64_t>(o_rows), Fill::unfilled);
        auto l_factor_buf  = gpu::scratch(ctx, static_cast<uint64_t>(li_rows), Fill::unfilled);
        auto* supp_nat  = mutable_data(supp_nat_buf.get());
        auto* cust_nat  = mutable_data(cust_nat_buf.get());
        auto* o_in_yr   = mutable_data(o_in_yr_buf.get());
        auto* l_factor  = mutable_data(l_factor_buf.get());

        auto overlap_q05 = [&](het::DecodeWave& wave) -> bool {
            wave.zero(mutable_data(order_class_buf.get()), order_class_bytes(order_keys));
            std::memset(supp_nat, 0, uint64_t(max_sk) + 1ull);
            std::memset(cust_nat, 0, static_cast<uint64_t>(c_max) + 1ull);

            const int c_nrg = cust_mp.num_row_groups();
            const int s_nrg = supp_mp.num_row_groups();
            const int o_nrg = ord_mp.num_row_groups();
            const int l_nrg = li_mp.num_row_groups();
            const int tot = c_nrg + s_nrg + o_nrg + l_nrg;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(tot), parallel::hardware_lanes());
            wave.run(lanes, [&](unsigned) {
                RowGroupPages pages;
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
                            if (nk < 0 || nk > rn.max_nationkey || !rn.nation_code[nk]) continue;
                            if (!set_once(cust_nat[ck], rn.nation_code[nk])) { ok = false; break; }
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
                            if (nk < 0 || nk > rn.max_nationkey || !rn.nation_code[nk]) continue;
                            if (!set_once(supp_nat[sk], rn.nation_code[nk])) { ok = false; break; }
                        }
                    } else if (t < c_nrg + s_nrg + o_nrg) {
                        const int rg = ord_mp.nth(t - c_nrg - s_nrg);
                        const int64_t n = ord_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        if (!read_rg_mapped_i32(ord_mp, rg, o_dt_c, o_in_yr + ord_mp.rg_offset(rg),
                                pages, [start_day, end_day](int32_t d) -> uint8_t {
                                    return (d >= start_day && d < end_day) ? 1u : 0u;
                                })) {
                            ok = false; break;
                        }
                    } else {
                        const int rg = li_mp.nth(t - c_nrg - s_nrg - o_nrg);
                        const int64_t n = li_mp.row_group(rg).num_rows;
                        if (!n) continue;
                        uint8_t* dst = l_factor + li_mp.rg_offset(rg);
                        if (!read_rg_mapped_i64(li_mp, rg, l_disc_c, dst, pages,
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

        std::vector<BufferPtr> bufs;
        if (!load_columns(ctx, {{&li_mp, l_sk_c}, {&li_mp, l_prc_c}, {&ord_mp, o_ck_c}, {&li_mp, l_ok_c}, {&ord_mp, o_ok_c}}, bufs,
                          /*other_us=*/8 * row_group_units(li_mp), overlap_q05))
            throw Error(MA_ENOTSUP, "q05 fast scan unsupported");

        const uint32_t num_bins = static_cast<uint32_t>(rn.code_name.size());
        const uint64_t groups = gpu::groups(static_cast<uint64_t>(li_rows), MA_GPU_THREADS * MA_TPCH_ROUNDS);
        auto parts_buf = gpu::scratch(ctx, groups * num_bins * sizeof(uint64_t), Fill::unfilled);
        auto err_buf   = gpu::scratch(ctx, sizeof(uint32_t), Fill::zero);

        const MAQ05Params params{order_keys, static_cast<uint32_t>(li_rows), max_sk, num_bins, 0u};
        {
            gpu::Batch batch(ctx);
            encode_order_classes(batch, ctx, order_keys, o_rows, bufs[4], o_in_yr_buf.get(), bufs[2].get(),
                                 cust_nat_buf.get(), static_cast<uint32_t>(c_max), order_class_buf, err_buf);
            batch.dispatch("ma_q05_join_agg", params,
                           {gpu::bind_new(bufs[3], ctx), gpu::bind_new(bufs[0], ctx),
                            gpu::bind_new(bufs[1], ctx), gpu::bind_new(l_factor_buf, ctx),
                            gpu::bind_new(order_class_buf, ctx), gpu::bind_new(supp_nat_buf, ctx),
                            gpu::bind_new(parts_buf, ctx), gpu::bind_new(err_buf, ctx)},
                           groups);
            batch.commit_and_wait();
        }
        if (gpu::word(err_buf, ctx)) throw Error(MA_ENOTSUP, "q05 GPU data outside bounds");
        record_gpu(ctx, 2, 0, 0, 0);

        const auto sums = add_parts<MA_Q05_MAX_BINS>(parts_buf, ctx, groups, num_bins);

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
