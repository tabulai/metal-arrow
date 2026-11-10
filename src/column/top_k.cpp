#include "selection_internal.hpp"
#include "ma/detail/gpu.hpp"
#include "ma/detail/keys.hpp"
#include "ma/detail/options.hpp"
#include "ma/detail/policy.hpp"
#include "ma/detail/relational_group.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>

namespace {
using namespace ma::detail;
using namespace ma::detail::selection;

constexpr uint64_t dense_top2_limit = 1ull << 20;

void check_execution(ma_execution execution) {
    if (execution != MA_EXECUTION_CPU && execution != MA_EXECUTION_GPU && execution != MA_EXECUTION_AUTO)
        throw Error(MA_EINVAL, "invalid execution mode");
}

void check_status(ma_context* ctx, ma_status st) {
    if (st != MA_OK) {
        char buf[512]{};
        if (ma_context_error_copy(ctx, buf, sizeof(buf)) == MA_OK && buf[0])
            throw Error(st, buf);
        throw Error(st, "internal top_k table call failed");
    }
}

int64_t code_at(const Located& row, uint64_t width, uint64_t cardinality) {
    if (row.null()) return -1;
    const auto code = signed_value(row.values + row.row * width, width);
    if (code < 0 || static_cast<uint64_t>(code) >= cardinality)
        throw Error(MA_EINVAL, "group key code outside declared domain");
    return code;
}

uint64_t unsigned_or_signed_code_check(ma_context* ctx, const ChunkedView& col, uint64_t max_card) {
    const bool is_signed = col.schema->format[0] >= 'a';
    const uint64_t width = col.schema->layout.byte_width;
    uint64_t max_seen = 0;
    bool any = false;
    for (const auto& ch : *col.chunks) {
        if (!ch->length || ch->null_count == ch->length) continue;
        const auto rows = rows_of(ctx, *ch);
        for (uint64_t i = 0; i < static_cast<uint64_t>(ch->length); ++i) {
            if (!rows.valid(i)) continue;
            if (is_signed) {
                const int64_t v = signed_value(rows.values + i * width, width);
                if (v < 0 || static_cast<uint64_t>(v) >= max_card)
                    throw Error(MA_EINVAL, "group key code outside declared domain");
                max_seen = std::max(max_seen, static_cast<uint64_t>(v));
            } else {
                uint64_t v = 0;
                std::memcpy(&v, rows.values + i * width, width);
                if (v >= max_card)
                    throw Error(MA_EINVAL, "group key code outside declared domain");
                max_seen = std::max(max_seen, v);
            }
            any = true;
        }
    }
    return any ? max_seen + 1 : 1;
}

std::optional<uint32_t> try_infer_i32_cardinality(ma_context* ctx, const ChunkedView& col) {
    uint64_t max_seen = 0;
    bool any = false;
    for (const auto& ch : *col.chunks) {
        if (!ch->length || ch->null_count == ch->length) continue;
        const auto rows = rows_of(ctx, *ch);
        for (uint64_t i = 0; i < static_cast<uint64_t>(ch->length); ++i) {
            if (!rows.valid(i)) continue;
            int32_t v;
            std::memcpy(&v, rows.values + i * 4, 4);
            if (v < 0 || static_cast<uint64_t>(v) >= dense_top2_limit) return std::nullopt;
            max_seen = std::max(max_seen, static_cast<uint64_t>(v));
            any = true;
        }
    }
    return static_cast<uint32_t>(any ? max_seen + 1 : 1);
}

ColumnPtr cpu_top2_positions(ma_context* context, const ChunkedView& keys, const ChunkedView& values,
                             uint32_t cardinality) {
    const auto key_rows = ma::detail::rows_of(keys), value_rows = ma::detail::rows_of(values);
    const uint64_t total_rows = key_rows.length();
    if (!total_rows) return relational::finish_top2_positions(context, nullptr, 0);
    struct Winners {
        double best, next;
        uint32_t first, second; // One-based positions; zero means vacant.
    };
    auto insert_winner = [](Winners& group, double amount, uint32_t position) noexcept {
        if (!group.first || amount > group.best) {
            group = {amount, group.best, position, group.first};
        } else if (!group.second || amount > group.next) {
            group.next = amount;
            group.second = position;
        }
    };

    const ResolvedRows key_res(context, key_rows), val_res(context, value_rows);

    if (cardinality <= 8192 && total_rows >= 131072) {
        const unsigned lanes = parallel::choose_lanes(total_rows, 65536);
        if (lanes > 1) {
            std::unique_ptr<Scratch<Winners>> lane_winners;
            try {
                lane_winners = std::make_unique<Scratch<Winners>>(context, uint64_t(lanes) * cardinality);
            } catch (const Error& err) {
                if (err.status != MA_EOOM) throw;
            }
            if (lane_winners) {
                parallel::EarliestError domain_err;
                parallel::run_lanes(lanes, [&](unsigned lane) {
                    const uint64_t begin = (uint64_t(lane) * total_rows) / lanes;
                    const uint64_t end = (uint64_t(lane + 1) * total_rows) / lanes;
                    Winners* local = lane_winners->data() + uint64_t(lane) * cardinality;
                    for (uint64_t row = begin; row < end; ++row) {
                        if (row >= domain_err.min_key()) break;
                        const auto kloc = key_res.at(row);
                        if (kloc.null()) continue;
                        int32_t kcode;
                        std::memcpy(&kcode, kloc.values + kloc.row * 4, 4);
                        if (kcode < 0 || static_cast<uint32_t>(kcode) >= cardinality) {
                            domain_err.record(row, MA_EINVAL, "group key code outside declared domain");
                            break;
                        }
                        const auto vloc = val_res.at(row);
                        if (vloc.null()) continue;
                        double amount;
                        std::memcpy(&amount, vloc.values + vloc.row * sizeof(amount), sizeof(amount));
                        if (std::isnan(amount)) continue;
                        insert_winner(local[static_cast<uint32_t>(kcode)], amount, static_cast<uint32_t>(row + 1));
                    }
                });
                domain_err.rethrow();

                Winners* base = lane_winners->data();
                for (unsigned lane = 1; lane < lanes; ++lane) {
                    const Winners* src = lane_winners->data() + uint64_t(lane) * cardinality;
                    for (uint32_t key = 0; key < cardinality; ++key) {
                        if (src[key].first) insert_winner(base[key], src[key].best, src[key].first);
                        if (src[key].second) insert_winner(base[key], src[key].next, src[key].second);
                    }
                }
                uint64_t count = 0;
                for (uint32_t key = 0; key < cardinality; ++key)
                    count += (base[key].first != 0) + (base[key].second != 0);
                if (!count) return relational::finish_top2_positions(context, nullptr, 0);
                const auto bytes = count * sizeof(uint64_t);
                auto reservation = reserve(context, padded_capacity(bytes, context));
                auto output = allocate_reserved(context, reservation, bytes, Fill::unfilled);
                auto* position = reinterpret_cast<uint64_t*>(mutable_data(output.get()));
                for (uint32_t key = 0; key < cardinality; ++key) {
                    const auto& group = base[key];
                    if (group.first) *position++ = group.first - 1;
                    if (group.second) *position++ = group.second - 1;
                }
                return relational::finish_top2_positions(context, std::move(output), count);
            }
        }
    }

    Scratch<Winners> winners(context, cardinality);
    uint64_t count = 0;
    for (uint64_t row = 0; row < total_rows; ++row) {
        const auto key = code_at(key_res.at(row), sizeof(int32_t), cardinality);
        if (key < 0) continue;
        const auto value = val_res.at(row);
        if (value.null()) continue;
        double amount;
        std::memcpy(&amount, value.values + value.row * sizeof(amount), sizeof(amount));
        if (std::isnan(amount)) continue;
        auto& group = winners[static_cast<uint64_t>(key)];
        const auto position = static_cast<uint32_t>(row + 1);
        if (!group.first || amount > group.best) {
            count += !group.second;
            group = {amount, group.best, position, group.first};
        } else if (!group.second || amount > group.next) {
            count += !group.second;
            group.next = amount;
            group.second = position;
        }
    }
    if (!count) return relational::finish_top2_positions(context, nullptr, 0);
    const auto bytes = count * sizeof(uint64_t);
    auto reservation = reserve(context, padded_capacity(bytes, context));
    auto output = allocate_reserved(context, reservation, bytes, Fill::unfilled);
    auto* position = reinterpret_cast<uint64_t*>(mutable_data(output.get()));
    for (uint32_t key = 0; key < cardinality; ++key) {
        const auto& group = winners[key];
        if (group.first) *position++ = group.first - 1;
        if (group.second) *position++ = group.second - 1;
    }
    return relational::finish_top2_positions(context, std::move(output), count);
}

bool row_is_missing(ma_context* ctx, const ChunkedView& col, const ResolvedRows& res, uint64_t row, bool numeric_nan) {
    if (col.schema->layout.kind == LayoutKind::Null) return true;
    const Located loc = res.at(row);
    if (loc.null()) return true;
    if (!numeric_nan) return false;
    const Schema* val_schema = col.schema->dictionary ? col.schema->dictionary.get() : col.schema.get();
    if (!col.schema->dictionary) {
        if (val_schema->format == "g") {
            double v;
            std::memcpy(&v, loc.values + loc.row * 8, 8);
            return std::isnan(v);
        }
        if (val_schema->format == "f") {
            float v;
            std::memcpy(&v, loc.values + loc.row * 4, 4);
            return std::isnan(v);
        }
    } else if (val_schema->format == "g" || val_schema->format == "f") {
        const int64_t idx = signed_value(loc.values + loc.row * col.schema->layout.byte_width,
                                         col.schema->layout.byte_width);
        const auto& dict = *loc.array->dictionary;
        const auto dr = rows_of(ctx, dict);
        if (!dr.valid(static_cast<uint64_t>(idx))) return true;
        if (val_schema->format == "g") {
            double v;
            std::memcpy(&v, dr.values + static_cast<uint64_t>(idx) * 8, 8);
            return std::isnan(v);
        }
        float v;
        std::memcpy(&v, dr.values + static_cast<uint64_t>(idx) * 4, 4);
        return std::isnan(v);
    }
    return false;
}

ChunkedPtr make_u64_indices(ma_context* ctx, const uint64_t* pos, uint64_t count) {
    Schema type;
    type.format = "L";
    type.layout = {LayoutKind::Fixed, 8};
    BufferPtr buf;
    if (count) {
        const uint64_t bytes = cpu::multiply(count, 8, "top_k index size overflow");
        auto res = reserve(ctx, padded_capacity(bytes, ctx));
        buf = allocate_reserved(ctx, res, bytes, Fill::unfilled);
        std::memcpy(mutable_data(buf.get()), pos, static_cast<size_t>(bytes));
    }
    auto sc = result_schema(type, 0);
    auto arr = result_array(ctx, sc, static_cast<int64_t>(count), 0, nullptr, std::move(buf));
    return make_chunked(ctx, sc, {std::move(arr)});
}

struct Candidate {
    uint64_t ord;
    uint64_t klass_and_row; // (uint64_t(klass) << 62) | row
};

constexpr uint64_t kRowMask = (uint64_t{1} << 62) - 1;

[[gnu::always_inline]] inline bool candidate_less(const Candidate& a, const Candidate& b) noexcept {
    const uint64_t ka = a.klass_and_row >> 62;
    const uint64_t kb = b.klass_and_row >> 62;
    if (ka != kb) return ka < kb;
    if (a.ord != b.ord) return a.ord < b.ord;
    return a.klass_and_row < b.klass_and_row;
}

struct FastOrderSpec {
    KeySpec spec;
    Classes classes;
    bool descending = false;
    bool drop_null_order = false;
    bool numeric_nan = false;
};

[[gnu::always_inline]] inline bool encode_candidate(const FastOrderSpec& order, const Located& loc,
                                                    uint64_t row, Candidate& out) noexcept {
    if (loc.validity && !cpu::bit(loc.validity, loc.row)) {
        if (order.drop_null_order) return false;
        out = {0, (uint64_t(order.classes.null) << 62) | row};
        return true;
    }
    if (order.spec.transform == Transform::Boolean) {
        uint64_t v = cpu::bit(loc.values, loc.row) ? 1ull : 0ull;
        if (order.descending) v ^= 1ull;
        out = {v, (uint64_t(order.classes.value) << 62) | row};
        return true;
    }
    if (order.spec.transform == Transform::Float) {
        if (order.spec.width == 4) {
            uint32_t bits;
            std::memcpy(&bits, loc.values + loc.row * 4, 4);
            if ((bits & 0x7fffffffu) > 0x7f800000u) {
                if (order.drop_null_order && order.numeric_nan) return false;
                out = {0, (uint64_t(order.classes.nan) << 62) | row};
                return true;
            }
            if (bits == 0x80000000u) bits = 0;
            bits = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
            if (order.descending) bits = ~bits;
            out = {uint64_t(bits), (uint64_t(order.classes.value) << 62) | row};
            return true;
        }
        uint64_t bits;
        std::memcpy(&bits, loc.values + loc.row * 8, 8);
        if ((bits & 0x7fffffffffffffffull) > 0x7ff0000000000000ull) {
            if (order.drop_null_order && order.numeric_nan) return false;
            out = {0, (uint64_t(order.classes.nan) << 62) | row};
            return true;
        }
        if (bits == 0x8000000000000000ull) bits = 0;
        bits = (bits & 0x8000000000000000ull) ? ~bits : (bits | 0x8000000000000000ull);
        if (order.descending) bits = ~bits;
        out = {bits, (uint64_t(order.classes.value) << 62) | row};
        return true;
    }
    uint64_t v = 0;
    std::memcpy(&v, loc.values + loc.row * order.spec.width, static_cast<size_t>(order.spec.width));
    const uint64_t mask = order.spec.width == 8 ? ~uint64_t{0} : ((uint64_t{1} << (order.spec.width * 8)) - 1);
    if (order.spec.transform == Transform::Signed)
        v ^= (uint64_t{0x80} << ((order.spec.width - 1) * 8));
    if (order.descending) v = (~v) & mask;
    out = {v, (uint64_t(order.classes.value) << 62) | row};
    return true;
}

std::optional<FastOrderSpec> try_fast_order_spec(const ChunkedView& ocol, const ma_sort_key& okey,
                                                 const ma_top_k_options& opts, uint64_t rows) {
    if (rows >= (uint64_t{1} << 62)) return std::nullopt;
    if (ocol.schema->dictionary || extension(*ocol.schema)) return std::nullopt;
    const KeySpec spec = spec_of(*ocol.schema);
    if (spec.kind != Kind::Fixed || spec.width > 8) return std::nullopt;
    return FastOrderSpec{
        spec,
        classes_for(opts.null_placement),
        okey.order == MA_SORT_DESCENDING,
        (opts.flags & MA_TOP_K_DROP_NULL_ORDER) != 0,
        opts.float_equivalence == MA_FLOAT_EQUIVALENCE_NUMERIC,
    };
}

bool try_cpu_global_top_k(ma_context* context, const ma_table* table, const TableView& source,
                          const ma_sort_key& okey, const ma_top_k_options& opts, uint64_t rows, ma_table** out) {
    const auto limit = static_cast<uint64_t>(opts.k);
    if (rows < 4096 || limit == 0 || limit > 4096 || limit > rows / 8) return false;
    const auto& ocol = source.columns[static_cast<size_t>(okey.column)];
    const auto fast = try_fast_order_spec(ocol, okey, opts, rows);
    if (!fast.has_value()) return false;

    ChunkedPtr idx;
    try {
        const ResolvedRows order_res(context, ma::detail::rows_of(ocol));
        const unsigned lanes = parallel::choose_lanes(rows, 16384);
        const uint64_t cap_per_lane = std::max<uint64_t>(limit * 2, 64);
        UninitializedScratch<Candidate> lane_bufs(context, uint64_t(lanes) * cap_per_lane);
        std::array<uint64_t, parallel::max_lanes> lane_counts{};

        parallel::run_lanes(lanes, [&](unsigned lane) {
            const uint64_t begin = (uint64_t(lane) * rows) / lanes;
            const uint64_t end = (uint64_t(lane + 1) * rows) / lanes;
            Candidate* buf = lane_bufs.data() + uint64_t(lane) * cap_per_lane;
            uint64_t sz = 0;
            bool has_threshold = false;
            Candidate threshold{};
            const FastOrderSpec local_spec = *fast;

            for (uint64_t r = begin; r < end; ++r) {
                Candidate cand;
                if (!encode_candidate(local_spec, order_res.at(r), r, cand)) continue;
                if (has_threshold && !candidate_less(cand, threshold)) continue;
                buf[sz++] = cand;
                if (sz == cap_per_lane) {
                    std::nth_element(buf, buf + static_cast<ptrdiff_t>(limit - 1),
                                     buf + static_cast<ptrdiff_t>(sz), candidate_less);
                    sz = limit;
                    threshold = buf[limit - 1];
                    has_threshold = true;
                }
            }
            if (sz > limit) {
                std::nth_element(buf, buf + static_cast<ptrdiff_t>(limit - 1),
                                 buf + static_cast<ptrdiff_t>(sz), candidate_less);
                sz = limit;
            }
            lane_counts[lane] = sz;
        });

        uint64_t total_cands = lane_counts[0];
        for (unsigned lane = 1; lane < lanes; ++lane) {
            const uint64_t c = lane_counts[lane];
            if (c) {
                std::memmove(lane_bufs.data() + total_cands,
                             lane_bufs.data() + uint64_t(lane) * cap_per_lane,
                             static_cast<size_t>(c * sizeof(Candidate)));
                total_cands += c;
            }
        }

        const uint64_t kept = std::min<uint64_t>(total_cands, limit);
        if (total_cands > kept) {
            std::partial_sort(lane_bufs.data(), lane_bufs.data() + static_cast<ptrdiff_t>(kept),
                              lane_bufs.data() + static_cast<ptrdiff_t>(total_cands), candidate_less);
        } else if (kept > 1) {
            std::sort(lane_bufs.data(), lane_bufs.data() + static_cast<ptrdiff_t>(kept), candidate_less);
        }

        UninitializedScratch<uint64_t> selected(context, kept);
        for (uint64_t i = 0; i < kept; ++i) selected[i] = lane_bufs[i].klass_and_row & kRowMask;
        idx = make_u64_indices(context, selected.data(), kept);
    } catch (const Error& err) {
        if (err.status == MA_EOOM) return false;
        throw;
    }

    check_status(context, ma_table_take(context, table, idx.get(), MA_EXECUTION_CPU, out));
    return true;
}

bool try_cpu_grouped_csr_top_k(ma_context* context, const ma_table* table, const TableView& source,
                               const ArrayData& codes_arr, uint64_t num_groups,
                               const ma_sort_key& okey, const ma_top_k_options& opts,
                               uint64_t rows, ma_table** out) {
    const auto limit = static_cast<uint64_t>(opts.k);
    if (limit == 0 || limit > 4096) return false;
    if (num_groups == 0) {
        auto empty_idx = make_u64_indices(context, nullptr, 0);
        check_status(context, ma_table_take(context, table, empty_idx.get(), MA_EXECUTION_CPU, out));
        return true;
    }
    const auto& ocol = source.columns[static_cast<size_t>(okey.column)];
    const auto fast = try_fast_order_spec(ocol, okey, opts, rows);
    if (!fast.has_value()) return false;

    ChunkedPtr idx;
    try {
        const auto* raw_codes = reinterpret_cast<const int64_t*>(read(codes_arr.buffers[1].get(), context).data);
        const ResolvedRows order_res(context, ma::detail::rows_of(ocol));

        Scratch<uint64_t> group_offsets(context, num_groups + 1);
        for (uint64_t r = 0; r < rows; ++r) {
            const int64_t g = raw_codes[r];
            if (g >= 0) ++group_offsets[static_cast<uint64_t>(g) + 1];
        }
        uint64_t max_total_kept = 0;
        UninitializedScratch<uint64_t> slot_offsets(context, num_groups + 1);
        slot_offsets[0] = 0;
        for (uint64_t g = 0; g < num_groups; ++g) {
            const uint64_t cnt = group_offsets[g + 1];
            group_offsets[g + 1] = group_offsets[g] + cnt;
            max_total_kept += std::min<uint64_t>(cnt, limit);
            slot_offsets[g + 1] = max_total_kept;
        }
        const uint64_t active_rows = group_offsets[num_groups];
        if (active_rows == 0) {
            auto empty_idx = make_u64_indices(context, nullptr, 0);
            check_status(context, ma_table_take(context, table, empty_idx.get(), MA_EXECUTION_CPU, out));
            return true;
        }

        // If num_groups == 1 and there is only one active group, reuse bounded parallel scan when large.
        if (num_groups == 1 && active_rows == rows && rows >= 4096 && limit <= rows / 8) {
            return try_cpu_global_top_k(context, table, source, okey, opts, rows, out);
        }

        UninitializedScratch<uint64_t> write_pos(context, num_groups);
        std::memcpy(write_pos.data(), group_offsets.data(), static_cast<size_t>(num_groups * sizeof(uint64_t)));

        const bool use_u32_rows = rows <= UINT32_MAX;
        std::unique_ptr<UninitializedScratch<uint32_t>> group_rows32;
        std::unique_ptr<UninitializedScratch<uint64_t>> group_rows64;
        if (use_u32_rows) {
            group_rows32 = std::make_unique<UninitializedScratch<uint32_t>>(context, active_rows);
            uint32_t* gr = group_rows32->data();
            for (uint64_t r = 0; r < rows; ++r) {
                const int64_t g = raw_codes[r];
                if (g >= 0) gr[write_pos[static_cast<uint64_t>(g)]++] = static_cast<uint32_t>(r);
            }
        } else {
            group_rows64 = std::make_unique<UninitializedScratch<uint64_t>>(context, active_rows);
            uint64_t* gr = group_rows64->data();
            for (uint64_t r = 0; r < rows; ++r) {
                const int64_t g = raw_codes[r];
                if (g >= 0) gr[write_pos[static_cast<uint64_t>(g)]++] = r;
            }
        }

        const uint64_t min_groups_per_lane = std::max<uint64_t>(1, (num_groups * 8192) / std::max<uint64_t>(1, active_rows));
        const unsigned est_lanes = std::min<unsigned>(
            parallel::max_lanes,
            std::max<unsigned>(1u, static_cast<unsigned>((num_groups + min_groups_per_lane - 1) / min_groups_per_lane)));
        const uint64_t cap_per_lane = std::max<uint64_t>(limit * 2, 64);
        UninitializedScratch<Candidate> lane_bufs(context, uint64_t(est_lanes) * cap_per_lane);
        UninitializedScratch<uint64_t> selected(context, max_total_kept);
        UninitializedScratch<uint64_t> group_kept(context, num_groups);

        const uint32_t* gr32 = use_u32_rows ? group_rows32->data() : nullptr;
        const uint64_t* gr64 = use_u32_rows ? nullptr : group_rows64->data();

        parallel::run_lanes(est_lanes, [&](unsigned lane) {
            const uint64_t g_begin = (uint64_t(lane) * num_groups) / est_lanes;
            const uint64_t g_end = (uint64_t(lane + 1) * num_groups) / est_lanes;
            Candidate* buf = lane_bufs.data() + uint64_t(lane) * cap_per_lane;
            const FastOrderSpec local_spec = *fast;

            for (uint64_t g = g_begin; g < g_end; ++g) {
                const uint64_t start = group_offsets[g];
                const uint64_t stop = group_offsets[g + 1];
                uint64_t sz = 0;
                bool has_threshold = false;
                Candidate threshold{};

                for (uint64_t p = start; p < stop; ++p) {
                    const uint64_t r = gr32 ? static_cast<uint64_t>(gr32[p]) : gr64[p];
                    Candidate cand;
                    if (!encode_candidate(local_spec, order_res.at(r), r, cand)) continue;
                    if (has_threshold && !candidate_less(cand, threshold)) continue;
                    buf[sz++] = cand;
                    if (sz == cap_per_lane) {
                        std::nth_element(buf, buf + static_cast<ptrdiff_t>(limit - 1),
                                         buf + static_cast<ptrdiff_t>(sz), candidate_less);
                        sz = limit;
                        threshold = buf[limit - 1];
                        has_threshold = true;
                    }
                }
                if (sz > limit) {
                    std::nth_element(buf, buf + static_cast<ptrdiff_t>(limit - 1),
                                     buf + static_cast<ptrdiff_t>(sz), candidate_less);
                    sz = limit;
                }
                if (sz > 1) {
                    std::sort(buf, buf + static_cast<ptrdiff_t>(sz), candidate_less);
                }
                uint64_t* dst = selected.data() + slot_offsets[g];
                for (uint64_t i = 0; i < sz; ++i) dst[i] = buf[i].klass_and_row & kRowMask;
                group_kept[g] = sz;
            }
        });

        group_rows32.reset();
        group_rows64.reset();

        uint64_t kept = 0;
        if (!fast->drop_null_order) {
            kept = max_total_kept;
        } else {
            for (uint64_t g = 0; g < num_groups; ++g) {
                const uint64_t gk = group_kept[g];
                const uint64_t src_off = slot_offsets[g];
                if (gk && src_off != kept) {
                    std::memmove(selected.data() + kept, selected.data() + src_off,
                                 static_cast<size_t>(gk * sizeof(uint64_t)));
                }
                kept += gk;
            }
        }
        idx = make_u64_indices(context, selected.data(), kept);
    } catch (const Error& err) {
        if (err.status == MA_EOOM) return false;
        throw;
    }

    check_status(context, ma_table_take(context, table, idx.get(), MA_EXECUTION_CPU, out));
    return true;
}

void execute_top_k_body(ma_context* context, const ma_table* table, const TableView& source,
                        const int64_t* group_keys, int64_t num_group_keys,
                        const ma_sort_key* order_keys, int64_t num_order_keys,
                        const ma_top_k_options& opts, bool on_gpu, ma_table** out) {
    const auto rows = static_cast<uint64_t>(source.rows);
    const ma_execution route_exec = on_gpu ? MA_EXECUTION_GPU : MA_EXECUTION_CPU;

    // Specialized bounded int32 + descending float64 Top-2 route.
    if (num_group_keys == 1 && num_order_keys == 1 && opts.k == 2 &&
        opts.group_order == MA_FACTORIZE_SORTED &&
        opts.flags == (MA_GROUP_DROP_NULL_KEYS | MA_TOP_K_DROP_NULL_ORDER) &&
        opts.float_equivalence == MA_FLOAT_EQUIVALENCE_NUMERIC &&
        order_keys[0].order == MA_SORT_DESCENDING &&
        rows <= UINT32_MAX) {
        const auto& gcol = source.columns[static_cast<size_t>(group_keys[0])];
        const auto& vcol = source.columns[static_cast<size_t>(order_keys[0].column)];
        if (gcol.schema->format == "i" && !gcol.schema->dictionary && !extension(*gcol.schema) &&
            vcol.schema->format == "g" && !vcol.schema->dictionary && !extension(*vcol.schema)) {
            std::optional<uint32_t> card;
            if (opts.max_cardinality > 0) {
                card = static_cast<uint32_t>(opts.max_cardinality);
            } else {
                card = try_infer_i32_cardinality(context, gcol);
            }
            if (card.has_value()) {
                auto pos_col = on_gpu
                    ? gpu::group_top2_positions_f64(context, gcol, vcol, *card)
                    : cpu_top2_positions(context, gcol, vcol, *card);
                auto arr = column_data(pos_col.get(), context);
                auto indices = make_chunked(context, arr->schema, {arr});
                check_status(context, ma_table_take(context, table, indices.get(), route_exec, out));
                return;
            }
        }
    }

    if (opts.max_cardinality > 0 && rows > 0) {
        (void)unsigned_or_signed_code_check(context, source.columns[static_cast<size_t>(group_keys[0])],
                                            opts.max_cardinality);
    }

    if (rows == 0 || opts.k == 0) {
        auto empty_idx = make_u64_indices(context, nullptr, 0);
        check_status(context, ma_table_take(context, table, empty_idx.get(), route_exec, out));
        return;
    }

    const bool drop_null_group = (opts.flags & MA_GROUP_DROP_NULL_KEYS) != 0;
    const bool drop_null_order = (opts.flags & MA_TOP_K_DROP_NULL_ORDER) != 0;
    const bool numeric_nan = opts.float_equivalence == MA_FLOAT_EQUIVALENCE_NUMERIC;

    // Global Top-K (no group keys).
    if (num_group_keys == 0) {
        if (!on_gpu && num_order_keys == 1 &&
            try_cpu_global_top_k(context, table, source, order_keys[0], opts, rows, out)) {
            return;
        }
        ColumnPtr sorted_col;
        {
            ma_column* raw_sorted = nullptr;
            check_status(context, ma_table_sort_indices(context, table, order_keys, num_order_keys,
                                                        opts.null_placement, route_exec, &raw_sorted));
            sorted_col.reset(raw_sorted);
        }
        const auto& sorted_arr = *column_data(sorted_col.get(), context);
        const auto* sorted_pos = reinterpret_cast<const uint64_t*>(read(sorted_arr.buffers[1].get(), context).data);
        std::vector<ResolvedRows> order_resolved;
        if (drop_null_order) {
            order_resolved.reserve(static_cast<size_t>(num_order_keys));
            for (int64_t i = 0; i < num_order_keys; ++i)
                order_resolved.emplace_back(context,
                                            ma::detail::rows_of(source.columns[static_cast<size_t>(order_keys[i].column)]));
        }
        UninitializedScratch<uint64_t> selected(context, std::min<uint64_t>(rows, static_cast<uint64_t>(opts.k)));
        uint64_t kept = 0;
        const auto limit = static_cast<uint64_t>(opts.k);
        for (uint64_t i = 0; i < rows && kept < limit; ++i) {
            const uint64_t r = sorted_pos[i];
            if (drop_null_order) {
                bool bad = false;
                for (int64_t j = 0; j < num_order_keys; ++j) {
                    const auto& ocol = source.columns[static_cast<size_t>(order_keys[j].column)];
                    if (row_is_missing(context, ocol, order_resolved[static_cast<size_t>(j)], r, numeric_nan)) {
                        bad = true;
                        break;
                    }
                }
                if (bad) continue;
            }
            selected[kept++] = r;
        }
        auto idx = make_u64_indices(context, selected.data(), kept);
        check_status(context, ma_table_take(context, table, idx.get(), route_exec, out));
        return;
    }

    // Grouped Top-K: decode any dictionary group keys for factorization.
    std::vector<int64_t> dict_cols;
    for (int64_t i = 0; i < num_group_keys; ++i) {
        if (source.columns[static_cast<size_t>(group_keys[i])].schema->dictionary)
            dict_cols.push_back(group_keys[i]);
    }
    TablePtr decoded;
    const ma_table* factor_source = table;
    if (!dict_cols.empty()) {
        ma_table* raw_dec = nullptr;
        check_status(context, ma_table_dictionary_decode(context, table, dict_cols.data(),
                                                         static_cast<int64_t>(dict_cols.size()),
                                                         MA_EXECUTION_CPU, &raw_dec));
        decoded.reset(raw_dec);
        factor_source = decoded.get();
    }

    const ma_factorize_options fopts{
        sizeof(ma_factorize_options),
        MA_ARROW_ABI_VERSION,
        opts.group_order,
        drop_null_group ? uint32_t(MA_FACTORIZE_NULLS_SENTINEL) : uint32_t(MA_FACTORIZE_NULLS_ENCODE),
        opts.float_equivalence,
        0,
        {0, 0}
    };
    ColumnPtr codes_col;
    uint64_t num_groups = 0;
    const auto f_src_view = table_data(factor_source, context);
    bool can_gpu_factorize = on_gpu;
    if (can_gpu_factorize) {
        for (int64_t i = 0; i < num_group_keys; ++i) {
            if (!gpu::can_factorize_schema(*f_src_view.columns[static_cast<size_t>(group_keys[i])].schema)) {
                can_gpu_factorize = false;
                break;
            }
        }
    }
    if (can_gpu_factorize) {
        std::vector<const ChunkedView*> f_keys;
        f_keys.reserve(static_cast<size_t>(num_group_keys));
        for (int64_t i = 0; i < num_group_keys; ++i)
            f_keys.push_back(&f_src_view.columns[static_cast<size_t>(group_keys[i])]);
        auto fb = gpu::factorize_table(context, f_keys, rows, fopts);
        codes_col = std::move(fb.codes);
        num_groups = fb.uniques;
    } else {
        ma_table_factorize_result f_res{};
        check_status(context, ma_table_factorize(context, factor_source, group_keys, num_group_keys,
                                                 &fopts, MA_EXECUTION_CPU, &f_res));
        codes_col.reset(f_res.codes);
        num_groups = static_cast<uint64_t>(f_res.num_uniques);
        TablePtr uniques_tbl(f_res.uniques);
        ColumnPtr reps_col(f_res.representatives);
    }
    decoded.reset();

    const auto& codes_arr = column_data(codes_col.get(), context);
    if (!on_gpu && num_order_keys == 1 &&
        try_cpu_grouped_csr_top_k(context, table, source, *codes_arr, num_groups, order_keys[0], opts, rows, out)) {
        return;
    }

    // Build a temporary table prepending the int64 group code column so
    // ma_table_sort_indices sorts by (group_code ASC, order_keys...) on CPU or GPU.
    auto code_schema = std::make_shared<Schema>(*codes_arr->schema);
    code_schema->name = "__ma_group_code";
    auto code_arr_named = std::make_shared<ArrayData>(*codes_arr);
    code_arr_named->schema = code_schema;
    code_arr_named->copied_bytes = 0;
    code_arr_named->owned_capacity_bytes = 0;
    code_arr_named->normalized_empty_arrays = 0;
    auto code_chunked = make_chunked(context, code_schema, {code_arr_named});

    auto sort_root = std::make_shared<Schema>();
    sort_root->format = "+s";
    sort_root->layout.kind = LayoutKind::Struct;
    sort_root->children.push_back(code_schema);
    std::vector<ChunkedPtr> sort_cols;
    sort_cols.reserve(source.columns.size() + 1);
    sort_cols.push_back(std::move(code_chunked));
    for (size_t i = 0; i < source.columns.size(); ++i) {
        sort_root->children.push_back(source.columns[i].schema);
        auto* h = (*source.handles)[i].get();
        ma_chunked_retain(h);
        sort_cols.emplace_back(h);
    }
    auto sort_tbl = make_table(context, std::move(sort_root), std::move(sort_cols), source.rows, {});

    std::vector<ma_sort_key> combined_keys;
    combined_keys.reserve(static_cast<size_t>(num_order_keys) + 1);
    combined_keys.push_back({0, MA_SORT_ASCENDING, 0});
    for (int64_t i = 0; i < num_order_keys; ++i) {
        combined_keys.push_back({order_keys[i].column + 1, order_keys[i].order, 0});
    }

    ColumnPtr sorted_col;
    {
        ma_column* raw_sorted = nullptr;
        check_status(context, ma_table_sort_indices(context, sort_tbl.get(), combined_keys.data(),
                                                    static_cast<int64_t>(combined_keys.size()),
                                                    opts.null_placement, route_exec, &raw_sorted));
        sorted_col.reset(raw_sorted);
    }

    const auto& sorted_arr = *column_data(sorted_col.get(), context);
    const auto* sorted_pos = reinterpret_cast<const uint64_t*>(read(sorted_arr.buffers[1].get(), context).data);
    const auto* raw_codes = reinterpret_cast<const int64_t*>(read(codes_arr->buffers[1].get(), context).data);

    std::vector<ResolvedRows> order_resolved;
    if (drop_null_order) {
        order_resolved.reserve(static_cast<size_t>(num_order_keys));
        for (int64_t i = 0; i < num_order_keys; ++i)
            order_resolved.emplace_back(context,
                                        ma::detail::rows_of(source.columns[static_cast<size_t>(order_keys[i].column)]));
    }

    UninitializedScratch<uint64_t> selected(context, rows);
    uint64_t kept = 0;
    int64_t cur_group = -2;
    uint64_t cur_rank = 0;
    const auto limit = static_cast<uint64_t>(opts.k);

    for (uint64_t i = 0; i < rows; ++i) {
        const uint64_t r = sorted_pos[i];
        const int64_t g = raw_codes[r];
        if (g < 0) continue; // dropped null group key
        if (g != cur_group) {
            cur_group = g;
            cur_rank = 0;
        }
        if (cur_rank >= limit) continue;
        if (drop_null_order) {
            bool bad = false;
            for (int64_t j = 0; j < num_order_keys; ++j) {
                const auto& ocol = source.columns[static_cast<size_t>(order_keys[j].column)];
                if (row_is_missing(context, ocol, order_resolved[static_cast<size_t>(j)], r, numeric_nan)) {
                    bad = true;
                    break;
                }
            }
            if (bad) continue;
        }
        selected[kept++] = r;
        ++cur_rank;
    }

    auto idx = make_u64_indices(context, selected.data(), kept);
    check_status(context, ma_table_take(context, table, idx.get(), route_exec, out));
}
} // namespace

extern "C" ma_status ma_table_top_k(ma_context* context, const ma_table* table,
                                    const int64_t* group_keys, int64_t num_group_keys,
                                    const ma_sort_key* order_keys, int64_t num_order_keys,
                                    const ma_top_k_options* options, ma_execution execution,
                                    ma_table** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "top_k output pointer is null");
        check_execution(execution);
        const auto source = table_data(table, context);
        if (num_group_keys < 0 || num_order_keys <= 0)
            throw Error(MA_EINVAL, "invalid top_k group or order key count");
        if ((num_group_keys > 0 && !group_keys) || !order_keys)
            throw Error(MA_EINVAL, "missing top_k group or order keys");

        const auto& opts = checked_options(options, MA_ARROW_ABI_VERSION,
                                           MA_GROUP_DROP_NULL_KEYS | MA_TOP_K_DROP_NULL_ORDER);
        if (opts.group_order > MA_FACTORIZE_SORTED ||
            opts.null_placement > MA_NULLS_AT_START ||
            opts.float_equivalence > MA_FLOAT_EQUIVALENCE_NUMERIC)
            throw Error(MA_ENOTSUP, "unknown top_k option enum value");
        if (opts.k < 0)
            throw Error(MA_EINVAL, "top_k requires non-negative k");

        std::vector<bool> seen_group(source.columns.size(), false);
        for (int64_t i = 0; i < num_group_keys; ++i) {
            const int64_t c = group_keys[i];
            if (c < 0 || static_cast<uint64_t>(c) >= source.columns.size() || seen_group[static_cast<size_t>(c)])
                throw Error(MA_EINVAL, "invalid or duplicate top_k group key index");
            seen_group[static_cast<size_t>(c)] = true;
            const auto& sc = *source.columns[static_cast<size_t>(c)].schema;
            const Schema& target = sc.dictionary ? *sc.dictionary : sc;
            (void)identity_spec_of(target);
            if (opts.group_order == MA_FACTORIZE_SORTED) (void)spec_of(target);
        }

        std::vector<bool> seen_order(source.columns.size(), false);
        for (int64_t i = 0; i < num_order_keys; ++i) {
            if (order_keys[i].reserved != 0 || order_keys[i].order > MA_SORT_DESCENDING)
                throw Error(MA_EINVAL, "invalid top_k order key options");
            const int64_t c = order_keys[i].column;
            if (c < 0 || static_cast<uint64_t>(c) >= source.columns.size() || seen_order[static_cast<size_t>(c)])
                throw Error(MA_EINVAL, "invalid or duplicate top_k order key index");
            seen_order[static_cast<size_t>(c)] = true;
            (void)spec_of(*source.columns[static_cast<size_t>(c)].schema);
        }

        if (opts.max_cardinality > 0) {
            if (num_group_keys != 1)
                throw Error(MA_EINVAL, "max_cardinality requires exactly one group key");
            const auto& gsc = *source.columns[static_cast<size_t>(group_keys[0])].schema;
            if (!integer_storage(gsc) || extension(gsc))
                throw Error(MA_EINVAL, "max_cardinality requires a plain integer group key");
            if (opts.max_cardinality > dense_top2_limit)
                throw Error(MA_ENOTSUP, "max_cardinality exceeds dense domain limit");
        }

        const auto rows = static_cast<uint64_t>(source.rows);
        const auto complexity = static_cast<uint32_t>(std::max<int64_t>(1, num_group_keys + num_order_keys));
        policy::Workload workload{policy::OpKind::Sort, rows, 0, complexity};
        policy::inspect_table(source, workload);
        bool on_gpu = policy::resolve_execution(context, execution, workload);
        if (execution == MA_EXECUTION_AUTO && on_gpu && !workload.async_gpu_resident &&
            num_group_keys == 0 && opts.k <= 256 && rows < 1'048'576) {
            on_gpu = false;
        }

        if (on_gpu) {
            try {
#if defined(MA_ENABLE_METAL) && MA_ENABLE_METAL
                if (storage_kind(context) != MA_BUFFER_METAL || rows > UINT32_MAX)
                    throw Error(MA_ENOTSUP, "GPU top_k requires Metal shared storage and fewer than 2^32 rows");
                auto gpu_selectable = [](const auto& self, const Schema& sc) -> bool {
                    switch (sc.layout.kind) {
                    case LayoutKind::Null:
                    case LayoutKind::Boolean:
                    case LayoutKind::Fixed: return true;
                    case LayoutKind::Struct:
                        return std::all_of(sc.children.begin(), sc.children.end(),
                                           [&](const auto& ch) { return self(self, *ch); });
                    default: return false;
                    }
                };
                for (const auto& col : source.columns) {
                    if (!gpu_selectable(gpu_selectable, *col.schema))
                        throw Error(MA_ENOTSUP, "GPU selection supports fixed-width, Boolean, null and struct columns");
                }
                GpuOperationScope gpu_scope(context, true);
                execute_top_k_body(context, table, source, group_keys, num_group_keys,
                                   order_keys, num_order_keys, opts, true, out);
                gpu_scope.complete();
                return;
#else
                throw Error(MA_ENOTSUP, "GPU execution is disabled in this build");
#endif
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }

        execute_top_k_body(context, table, source, group_keys, num_group_keys,
                           order_keys, num_order_keys, opts, false, out);
    });
}
