#include "selection_internal.hpp"
#include "../runtime/gpu_group_detail.hpp"
#if defined(MA_ENABLE_METAL) && MA_ENABLE_METAL
#include "../runtime/gpu_internal.hpp"
#endif
#include "ma/detail/gpu.hpp"
#include "ma/detail/keys.hpp"
#include "ma/detail/options.hpp"
#include "ma/detail/policy.hpp"
#include "ma/detail/relational_group.hpp"

#include <algorithm>
#include <array>
#include <atomic>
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

inline int64_t read_signed_inline(const uint8_t* p, uint64_t width) noexcept {
    switch (width) {
    case 1: return static_cast<int8_t>(p[0]);
    case 2: { int16_t v; std::memcpy(&v, p, 2); return v; }
    case 4: { int32_t v; std::memcpy(&v, p, 4); return v; }
    default: { int64_t v; std::memcpy(&v, p, 8); return v; }
    }
}

inline uint64_t read_unsigned_inline(const uint8_t* p, uint64_t width) noexcept {
    switch (width) {
    case 1: return p[0];
    case 2: { uint16_t v; std::memcpy(&v, p, 2); return v; }
    case 4: { uint32_t v; std::memcpy(&v, p, 4); return v; }
    default: { uint64_t v; std::memcpy(&v, p, 8); return v; }
    }
}

uint64_t unsigned_or_signed_code_check(ma_context* ctx, const ChunkedView& col, uint64_t max_card) {
    const bool is_signed = col.schema->format[0] >= 'a';
    const uint64_t width = col.schema->layout.byte_width;
    uint64_t max_seen = 0;
    bool any = false;
    for (const auto& ch : *col.chunks) {
        if (!ch->length || ch->null_count == ch->length) continue;
        const auto rows = rows_of(ctx, *ch);
        const auto len = static_cast<uint64_t>(ch->length);
        const bool has_nulls = rows.validity != nullptr && ch->null_count != 0;
        std::array<uint64_t, parallel::max_lanes> lane_max{};
        std::array<uint8_t, parallel::max_lanes> lane_any{};
        parallel::EarliestError err;
        const unsigned lanes = parallel::parallel_for(len, 65536, [&](unsigned lane, uint64_t begin, uint64_t end) {
            uint64_t lmax = 0;
            bool lany = false;
            const uint8_t* vals = rows.values;
            if (!has_nulls && is_signed && width == 4) {
                int32_t mn = std::numeric_limits<int32_t>::max();
                int32_t mx = std::numeric_limits<int32_t>::min();
                for (uint64_t i = begin; i < end; ++i) {
                    int32_t v;
                    std::memcpy(&v, vals + i * 4, 4);
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                if (begin < end) {
                    if (mn < 0 || static_cast<uint64_t>(mx) >= max_card) {
                        err.record(begin, MA_EINVAL, "group key code outside declared domain");
                        return;
                    }
                    lmax = static_cast<uint64_t>(mx);
                    lany = true;
                }
            } else {
                for (uint64_t i = begin; i < end; ++i) {
                    if (has_nulls && !rows.valid(i)) continue;
                    if (is_signed) {
                        const int64_t v = read_signed_inline(vals + i * width, width);
                        if (v < 0 || static_cast<uint64_t>(v) >= max_card) {
                            err.record(i, MA_EINVAL, "group key code outside declared domain");
                            return;
                        }
                        if (static_cast<uint64_t>(v) > lmax) lmax = static_cast<uint64_t>(v);
                    } else {
                        const uint64_t v = read_unsigned_inline(vals + i * width, width);
                        if (v >= max_card) {
                            err.record(i, MA_EINVAL, "group key code outside declared domain");
                            return;
                        }
                        if (v > lmax) lmax = v;
                    }
                    lany = true;
                }
            }
            lane_max[lane] = lmax;
            lane_any[lane] = lany ? 1u : 0u;
        });
        err.rethrow();
        for (unsigned l = 0; l < lanes; ++l) {
            if (lane_any[l]) {
                any = true;
                max_seen = std::max(max_seen, lane_max[l]);
            }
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
        const auto len = static_cast<uint64_t>(ch->length);
        const bool has_nulls = rows.validity != nullptr && ch->null_count != 0;
        std::array<uint64_t, parallel::max_lanes> lane_max{};
        std::array<uint8_t, parallel::max_lanes> lane_any{};
        std::atomic<bool> out_of_range{false};
        const unsigned lanes = parallel::parallel_for(len, 65536, [&](unsigned lane, uint64_t begin, uint64_t end) {
            const uint8_t* vals = rows.values;
            if (!has_nulls) {
                int32_t mn = std::numeric_limits<int32_t>::max();
                int32_t mx = std::numeric_limits<int32_t>::min();
                for (uint64_t i = begin; i < end; i += 4096) {
                    if (out_of_range.load(std::memory_order_relaxed)) return;
                    const uint64_t stop = std::min<uint64_t>(end, i + 4096);
                    for (uint64_t j = i; j < stop; ++j) {
                        int32_t v;
                        std::memcpy(&v, vals + j * 4, 4);
                        if (v < mn) mn = v;
                        if (v > mx) mx = v;
                    }
                    if (mn < 0 || static_cast<uint64_t>(mx) >= dense_top2_limit) {
                        out_of_range.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
                if (begin < end) {
                    lane_max[lane] = static_cast<uint64_t>(mx);
                    lane_any[lane] = 1u;
                }
                return;
            }
            uint64_t lmax = 0;
            bool lany = false;
            for (uint64_t i = begin; i < end; ++i) {
                if ((i & 4095u) == 0u && out_of_range.load(std::memory_order_relaxed)) return;
                if (!rows.valid(i)) continue;
                int32_t v;
                std::memcpy(&v, vals + i * 4, 4);
                if (v < 0 || static_cast<uint64_t>(v) >= dense_top2_limit) {
                    out_of_range.store(true, std::memory_order_relaxed);
                    return;
                }
                if (static_cast<uint64_t>(v) > lmax) lmax = static_cast<uint64_t>(v);
                lany = true;
            }
            lane_max[lane] = lmax;
            lane_any[lane] = lany ? 1u : 0u;
        });
        if (out_of_range.load(std::memory_order_relaxed)) return std::nullopt;
        for (unsigned l = 0; l < lanes; ++l) {
            if (lane_any[l]) {
                any = true;
                max_seen = std::max(max_seen, lane_max[l]);
            }
        }
    }
    return static_cast<uint32_t>(any ? max_seen + 1 : 1);
}

ColumnPtr cpu_top2_positions(ma_context* context, const ChunkedView& keys, const ChunkedView& values,
                             uint32_t cardinality, bool first_order) {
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
    auto emit_winners = [&](const Winners* base, const uint32_t* first_seen) -> ColumnPtr {
        if (!first_order) {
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
        struct Active { uint32_t seen, r0, r1; };
        uint64_t active_n = 0, count = 0;
        for (uint32_t key = 0; key < cardinality; ++key) {
            if (base[key].first) {
                ++active_n;
                count += 1u + uint64_t(base[key].second != 0);
            }
        }
        if (!count) return relational::finish_top2_positions(context, nullptr, 0);
        UninitializedScratch<Active> active(context, active_n);
        uint64_t idx = 0;
        for (uint32_t key = 0; key < cardinality; ++key) {
            if (base[key].first) active[idx++] = {first_seen[key], base[key].first, base[key].second};
        }
        std::sort(active.data(), active.data() + active_n,
                  [](const Active& a, const Active& b) { return a.seen < b.seen; });
        const auto bytes = count * sizeof(uint64_t);
        auto reservation = reserve(context, padded_capacity(bytes, context));
        auto output = allocate_reserved(context, reservation, bytes, Fill::unfilled);
        auto* position = reinterpret_cast<uint64_t*>(mutable_data(output.get()));
        for (uint64_t i = 0; i < active_n; ++i) {
            *position++ = active[i].r0 - 1;
            if (active[i].r1) *position++ = active[i].r1 - 1;
        }
        return relational::finish_top2_positions(context, std::move(output), count);
    };

    const ResolvedRows key_res(context, key_rows), val_res(context, value_rows);

    if (cardinality <= 8192 && total_rows >= 131072) {
        const unsigned lanes = parallel::choose_lanes(total_rows, 65536);
        if (lanes > 1) {
            std::unique_ptr<Scratch<Winners>> lane_winners;
            std::unique_ptr<Scratch<uint32_t>> lane_first;
            try {
                lane_winners = std::make_unique<Scratch<Winners>>(context, uint64_t(lanes) * cardinality);
                if (first_order) {
                    lane_first = std::make_unique<Scratch<uint32_t>>(context, uint64_t(lanes) * cardinality);
                }
            } catch (const Error& err) {
                if (err.status != MA_EOOM) throw;
                lane_winners.reset();
                lane_first.reset();
            }
            if (lane_winners) {
                parallel::EarliestError domain_err;
                parallel::run_lanes(lanes, [&](unsigned lane) {
                    const uint64_t begin = (uint64_t(lane) * total_rows) / lanes;
                    const uint64_t end = (uint64_t(lane + 1) * total_rows) / lanes;
                    Winners* local = lane_winners->data() + uint64_t(lane) * cardinality;
                    uint32_t* lfirst = first_order ? (lane_first->data() + uint64_t(lane) * cardinality) : nullptr;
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
                        const auto ucode = static_cast<uint32_t>(kcode);
                        if (lfirst && !lfirst[ucode]) lfirst[ucode] = static_cast<uint32_t>(row + 1);
                        const auto vloc = val_res.at(row);
                        if (vloc.null()) continue;
                        double amount;
                        std::memcpy(&amount, vloc.values + vloc.row * sizeof(amount), sizeof(amount));
                        if (std::isnan(amount)) continue;
                        insert_winner(local[ucode], amount, static_cast<uint32_t>(row + 1));
                    }
                });
                domain_err.rethrow();

                Winners* base = lane_winners->data();
                uint32_t* base_first = first_order ? lane_first->data() : nullptr;
                for (unsigned lane = 1; lane < lanes; ++lane) {
                    const Winners* src = lane_winners->data() + uint64_t(lane) * cardinality;
                    const uint32_t* sfirst = first_order ? (lane_first->data() + uint64_t(lane) * cardinality) : nullptr;
                    for (uint32_t key = 0; key < cardinality; ++key) {
                        if (sfirst && sfirst[key] && !base_first[key]) base_first[key] = sfirst[key];
                        if (src[key].first) insert_winner(base[key], src[key].best, src[key].first);
                        if (src[key].second) insert_winner(base[key], src[key].next, src[key].second);
                    }
                }
                return emit_winners(base, base_first);
            }
        }
    }

    Scratch<Winners> winners(context, cardinality);
    std::unique_ptr<Scratch<uint32_t>> first_seen;
    if (first_order) first_seen = std::make_unique<Scratch<uint32_t>>(context, cardinality);
    uint32_t* fptr = first_seen ? first_seen->data() : nullptr;
    for (uint64_t row = 0; row < total_rows; ++row) {
        const auto key = code_at(key_res.at(row), sizeof(int32_t), cardinality);
        if (key < 0) continue;
        const auto ukey = static_cast<uint32_t>(key);
        const auto position = static_cast<uint32_t>(row + 1);
        if (fptr && !fptr[ukey]) fptr[ukey] = position;
        const auto value = val_res.at(row);
        if (value.null()) continue;
        double amount;
        std::memcpy(&amount, value.values + value.row * sizeof(amount), sizeof(amount));
        if (std::isnan(amount)) continue;
        insert_winner(winners[ukey], amount, position);
    }
    return emit_winners(winners.data(), fptr);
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

    // Specialized bounded int32 + descending float64 Top-2 route
    // (supports both MA_FACTORIZE_SORTED and MA_FACTORIZE_FIRST).
    if (num_group_keys == 1 && num_order_keys == 1 && opts.k == 2 &&
        (opts.group_order == MA_FACTORIZE_SORTED || opts.group_order == MA_FACTORIZE_FIRST) &&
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
                const bool first_order = opts.group_order == MA_FACTORIZE_FIRST;
                auto pos_col = on_gpu
                    ? gpu::group_top2_positions_f64_ordered(context, gcol, vcol, *card, first_order)
                    : cpu_top2_positions(context, gcol, vcol, *card, first_order);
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
        const auto limit = std::min(rows, static_cast<uint64_t>(opts.k));
        if (!drop_null_order) {
            // A bounded stable sort keeps a contiguous prefix of the permutation.
            // Share the indices with take instead of reading them back and copying
            // them via a host scratch array, especially when sorting on Metal.
            ma_buffer* raw = nullptr;
            check_status(context, ma_buffer_slice(sorted_arr.buffers[1].get(), 0, limit * sizeof(uint64_t), &raw));
            auto prefix = result_array(context, sorted_arr.schema, limit, 0, nullptr, BufferPtr(raw));
            auto idx = make_chunked(context, sorted_arr.schema, {prefix});
            check_status(context, ma_table_take(context, table, idx.get(), route_exec, out));
            return;
        }
        const auto* sorted_pos = reinterpret_cast<const uint64_t*>(read(sorted_arr.buffers[1].get(), context).data);
        std::vector<ResolvedRows> order_resolved;
        order_resolved.reserve(static_cast<size_t>(num_order_keys));
        for (int64_t i = 0; i < num_order_keys; ++i) {
            const auto& col = source.columns[static_cast<size_t>(order_keys[i].column)];
            order_resolved.emplace_back(context, ma::detail::rows_of(col));
        }
        UninitializedScratch<uint64_t> selected(context, limit);
        uint64_t kept = 0;
        for (uint64_t i = 0; i < rows && kept < limit; ++i) {
            const uint64_t r = sorted_pos[i];
            bool bad = false;
            for (int64_t j = 0; j < num_order_keys; ++j) {
                const auto& ocol = source.columns[static_cast<size_t>(order_keys[j].column)];
                if (row_is_missing(context, ocol, order_resolved[static_cast<size_t>(j)], r, numeric_nan)) {
                    bad = true;
                    break;
                }
            }
            if (!bad) selected[kept++] = r;
        }
        auto idx = make_u64_indices(context, selected.data(), kept);
        check_status(context, ma_table_take(context, table, idx.get(), route_exec, out));
        return;
    }

    // Fast pre-resolved missing-order-key checker (avoids per-row format string compares).
    struct FastOrderCheck {
        enum Kind : uint8_t { AlwaysValid, SingleF64, SingleF32, SingleValidOnly, General };
        Kind kind = General;
        const uint8_t* values = nullptr;
        const uint8_t* validity = nullptr;
        const ChunkedView* col = nullptr;
        const ResolvedRows* res = nullptr;
        bool numeric_nan = false;

        inline bool missing(ma_context* ctx, uint64_t r) const {
            switch (kind) {
            case AlwaysValid: return false;
            case SingleValidOnly: return !cpu::bit(validity, r);
            case SingleF64: {
                if (validity && !cpu::bit(validity, r)) return true;
                uint64_t bits;
                std::memcpy(&bits, values + r * 8, 8);
                return (bits & 0x7fffffffffffffffull) > 0x7ff0000000000000ull;
            }
            case SingleF32: {
                if (validity && !cpu::bit(validity, r)) return true;
                uint32_t bits;
                std::memcpy(&bits, values + r * 4, 4);
                return (bits & 0x7fffffffu) > 0x7f800000u;
            }
            default:
                return row_is_missing(ctx, *col, *res, r, numeric_nan);
            }
        }
    };
    auto build_order_checks = [&](std::vector<ResolvedRows>& resolved) {
        std::vector<FastOrderCheck> checks;
        if (!drop_null_order) return checks;
        resolved.reserve(static_cast<size_t>(num_order_keys));
        checks.reserve(static_cast<size_t>(num_order_keys));
        for (int64_t i = 0; i < num_order_keys; ++i) {
            const auto& ocol = source.columns[static_cast<size_t>(order_keys[i].column)];
            resolved.emplace_back(context, ma::detail::rows_of(ocol));
            FastOrderCheck fc{};
            fc.col = &ocol;
            fc.res = &resolved.back();
            fc.numeric_nan = numeric_nan;
            if (!ocol.schema->dictionary && ocol.schema->layout.kind != LayoutKind::Null &&
                ocol.chunks->size() == 1 && (*ocol.chunks)[0]->length == source.rows) {
                const auto& ch = *(*ocol.chunks)[0];
                const auto rv = rows_of(context, ch);
                const uint8_t* val_bmp = (ch.null_count != 0) ? rv.validity : nullptr;
                if (numeric_nan && ocol.schema->format == "g") {
                    fc.kind = FastOrderCheck::SingleF64;
                    fc.values = rv.values;
                    fc.validity = val_bmp;
                } else if (numeric_nan && ocol.schema->format == "f") {
                    fc.kind = FastOrderCheck::SingleF32;
                    fc.values = rv.values;
                    fc.validity = val_bmp;
                } else if (!val_bmp) {
                    fc.kind = FastOrderCheck::AlwaysValid;
                } else {
                    fc.kind = FastOrderCheck::SingleValidOnly;
                    fc.validity = val_bmp;
                }
            }
            checks.push_back(fc);
        }
        return checks;
    };

    // Parallel group-boundary-aligned top-k compaction over sorted_pos[0..rows)
    // with exponential gallop + binary search to skip past large saturated groups.
    auto compact_sorted_runs = [&](const uint64_t* sorted_pos, auto&& is_dropped_group,
                                   auto&& same_group) -> ChunkedPtr {
        std::vector<ResolvedRows> order_resolved;
        const auto order_checks = build_order_checks(order_resolved);
        const bool check_order = !order_checks.empty() &&
            std::any_of(order_checks.begin(), order_checks.end(),
                        [](const FastOrderCheck& c) { return c.kind != FastOrderCheck::AlwaysValid; });
        const auto limit = static_cast<uint64_t>(opts.k);

        auto order_bad = [&](uint64_t r) -> bool {
            if (!check_order) return false;
            for (const auto& fc : order_checks) {
                if (fc.missing(context, r)) return true;
            }
            return false;
        };
        auto find_group_end = [&](uint64_t pos, uint64_t end) -> uint64_t {
            const uint64_t ref = sorted_pos[pos];
            // Check a few adjacent rows linearly first (fast for small groups).
            const uint64_t lin_end = std::min<uint64_t>(end, pos + 8);
            uint64_t cur = pos + 1;
            while (cur < lin_end && same_group(ref, sorted_pos[cur])) ++cur;
            if (cur < lin_end || cur == end) return cur;
            // Exponential gallop + binary search for large groups.
            uint64_t lo = cur;
            uint64_t step = 8;
            while (lo + step < end && same_group(ref, sorted_pos[lo + step])) {
                lo += step;
                step <<= 1;
            }
            uint64_t hi = std::min<uint64_t>(end, lo + step);
            while (lo + 1 < hi) {
                const uint64_t mid = lo + ((hi - lo) >> 1);
                if (same_group(ref, sorted_pos[mid])) lo = mid;
                else hi = mid;
            }
            return same_group(ref, sorted_pos[lo]) ? lo + 1 : lo;
        };

        const unsigned lanes = parallel::choose_lanes(rows, 65536);
        std::array<uint64_t, parallel::max_lanes + 1> bounds{};
        bounds[0] = 0;
        bounds[lanes] = rows;
        for (unsigned l = 1; l < lanes; ++l) {
            uint64_t b = std::max(bounds[l - 1], (uint64_t(l) * rows) / lanes);
            if (b > bounds[l - 1] && b < rows && same_group(sorted_pos[b - 1], sorted_pos[b])) {
                b = find_group_end(b - 1, rows);
            }
            bounds[l] = b;
        }

        if (lanes == 1) {
            UninitializedScratch<uint64_t> selected(context, rows);
            uint64_t kept = 0;
            uint64_t i = 0;
            while (i < rows) {
                const uint64_t r0 = sorted_pos[i];
                if (is_dropped_group(r0)) {
                    i = find_group_end(i, rows);
                    continue;
                }
                uint64_t rank = 0;
                uint64_t j = i;
                while (j < rows && (j == i || same_group(r0, sorted_pos[j]))) {
                    const uint64_t r = sorted_pos[j++];
                    if (!order_bad(r)) {
                        selected[kept++] = r;
                        if (++rank == limit) {
                            j = find_group_end(j - 1, rows);
                            break;
                        }
                    }
                }
                i = j;
            }
            return make_u64_indices(context, selected.data(), kept);
        }

        std::array<std::vector<uint64_t>, parallel::max_lanes> local_sel;
        parallel::run_lanes(lanes, [&](unsigned lane) {
            const uint64_t begin = bounds[lane];
            const uint64_t end = bounds[lane + 1];
            if (begin >= end) return;
            auto& out_vec = local_sel[lane];
            uint64_t i = begin;
            while (i < end) {
                const uint64_t r0 = sorted_pos[i];
                if (is_dropped_group(r0)) {
                    i = find_group_end(i, end);
                    continue;
                }
                uint64_t rank = 0;
                uint64_t j = i;
                while (j < end && (j == i || same_group(r0, sorted_pos[j]))) {
                    const uint64_t r = sorted_pos[j++];
                    if (!order_bad(r)) {
                        out_vec.push_back(r);
                        if (++rank == limit) {
                            j = find_group_end(j - 1, end);
                            break;
                        }
                    }
                }
                i = j;
            }
        });

        std::array<uint64_t, parallel::max_lanes> dst_off{};
        uint64_t total = 0;
        for (unsigned l = 0; l < lanes; ++l) {
            dst_off[l] = total;
            total += local_sel[l].size();
        }
        if (!total) return make_u64_indices(context, nullptr, 0);
        Schema type;
        type.format = "L";
        type.layout = {LayoutKind::Fixed, 8};
        const uint64_t bytes = cpu::multiply(total, 8, "top_k index size overflow");
        auto res = reserve(context, padded_capacity(bytes, context));
        auto buf = allocate_reserved(context, res, bytes, Fill::unfilled);
        auto* dst = reinterpret_cast<uint64_t*>(mutable_data(buf.get()));
        parallel::run_lanes(lanes, [&](unsigned lane) {
            if (!local_sel[lane].empty()) {
                std::memcpy(dst + dst_off[lane], local_sel[lane].data(),
                            local_sel[lane].size() * sizeof(uint64_t));
            }
        });
        auto sc = result_schema(type, 0);
        auto arr = result_array(context, sc, static_cast<int64_t>(total), 0, nullptr, std::move(buf));
        return make_chunked(context, sc, {std::move(arr)});
    };

    // Single-sort fast path for MA_FACTORIZE_SORTED on GPU (and multi-order-key CPU):
    // sorts directly by (group_keys... ASC, order_keys...) in ONE pass without
    // running factorize_table or eagerly decoding dictionary group keys!
    if (opts.group_order == MA_FACTORIZE_SORTED && (on_gpu || num_order_keys > 1)) {
        bool can_single_sort = true;
        for (int64_t i = 0; i < num_group_keys; ++i) {
            const auto& gc = source.columns[static_cast<size_t>(group_keys[i])];
            const Schema& sc = *gc.schema;
            if (sc.dictionary) {
                // Skip eager CPU decode only when dictionary has no embedded null entries
                // and has fixed-width scalar values (safe to compare in sort order).
                const Schema& ds = *sc.dictionary;
                if (ds.layout.kind != LayoutKind::Fixed || extension(ds) ||
                    (ds.layout.byte_width != 1 && ds.layout.byte_width != 2 &&
                     ds.layout.byte_width != 4 && ds.layout.byte_width != 8)) {
                    can_single_sort = false;
                    break;
                }
                if (ds.format == "f" || ds.format == "g") {
                    if (!numeric_nan || opts.null_placement != MA_NULLS_AT_END) {
                        can_single_sort = false;
                        break;
                    }
                }
                for (const auto& ch : *gc.chunks) {
                    if (ch->length && ch->dictionary && ch->dictionary->null_count != 0) {
                        can_single_sort = false;
                        break;
                    }
                }
                if (!can_single_sort) break;
            } else {
                if (sc.layout.kind != LayoutKind::Fixed && sc.layout.kind != LayoutKind::Boolean &&
                    sc.layout.kind != LayoutKind::Null) {
                    can_single_sort = false;
                    break;
                }
                if (sc.layout.kind == LayoutKind::Fixed &&
                    sc.layout.byte_width != 1 && sc.layout.byte_width != 2 &&
                    sc.layout.byte_width != 4 && sc.layout.byte_width != 8) {
                    can_single_sort = false;
                    break;
                }
                if (sc.format == "f" || sc.format == "g") {
                    if (!numeric_nan || opts.null_placement != MA_NULLS_AT_END) {
                        can_single_sort = false;
                        break;
                    }
                }
            }
            if (!drop_null_group && opts.null_placement != MA_NULLS_AT_END) {
                bool has_null = false;
                for (const auto& ch : *gc.chunks) {
                    if (ch->null_count != 0) { has_null = true; break; }
                }
                if (has_null) {
                    can_single_sort = false;
                    break;
                }
            }
        }
        if (can_single_sort) {
            std::vector<ma_sort_key> combined_keys;
            combined_keys.reserve(static_cast<size_t>(num_group_keys + num_order_keys));
            for (int64_t i = 0; i < num_group_keys; ++i)
                combined_keys.push_back({group_keys[i], MA_SORT_ASCENDING, 0});
            for (int64_t i = 0; i < num_order_keys; ++i)
                combined_keys.push_back({order_keys[i].column, order_keys[i].order, 0});

            ColumnPtr sorted_col;
            {
                ma_column* raw_sorted = nullptr;
                check_status(context, ma_table_sort_indices(context, table, combined_keys.data(),
                                                            static_cast<int64_t>(combined_keys.size()),
                                                            opts.null_placement, route_exec, &raw_sorted));
                sorted_col.reset(raw_sorted);
            }
            const auto& sorted_arr = *column_data(sorted_col.get(), context);
            const auto* sorted_pos = reinterpret_cast<const uint64_t*>(read(sorted_arr.buffers[1].get(), context).data);

            struct KeyAccessor {
                const ChunkedView* col = nullptr;
                ResolvedRows res;
                uint64_t width = 0;
                uint64_t dict_width = 0;
                bool is_dict = false;
                bool dict_code_unsigned = false;
                bool is_bool = false;
                bool is_null_type = false;
                bool is_f32 = false;
                bool is_f64 = false;
                bool has_nulls = false;
                bool single_chunk = false;
                const uint8_t* vals = nullptr;
                const uint8_t* valid = nullptr;
                const uint8_t* dict_vals = nullptr;

                KeyAccessor(ma_context* ctx, const ChunkedView& c, int64_t total_rows)
                    : col(&c), res(ctx, ma::detail::rows_of(c)) {
                    const Schema& sc = *c.schema;
                    is_dict = sc.dictionary != nullptr;
                    dict_code_unsigned = is_dict && (sc.format == "C" || sc.format == "S" ||
                                                     sc.format == "I" || sc.format == "L");
                    const Schema& ts = is_dict ? *sc.dictionary : sc;
                    width = sc.layout.byte_width;
                    dict_width = ts.layout.byte_width;
                    is_bool = !is_dict && sc.layout.kind == LayoutKind::Boolean;
                    is_null_type = !is_dict && sc.layout.kind == LayoutKind::Null;
                    is_f32 = ts.format == "f";
                    is_f64 = ts.format == "g";
                    for (const auto& ch : *c.chunks) {
                        if (ch->null_count != 0) { has_nulls = true; break; }
                    }
                    if (!is_null_type && c.chunks->size() == 1 && (*c.chunks)[0]->length == total_rows) {
                        single_chunk = true;
                        const auto& ch = *(*c.chunks)[0];
                        const auto rv = rows_of(ctx, ch);
                        vals = rv.values;
                        valid = has_nulls ? rv.validity : nullptr;
                        if (is_dict && ch.dictionary) {
                            dict_vals = rows_of(ctx, *ch.dictionary).values;
                        }
                    }
                }

                inline bool is_null(uint64_t r) const {
                    if (is_null_type) return true;
                    if (!has_nulls) return false;
                    if (single_chunk) return valid && !cpu::bit(valid, r);
                    return res.at(r).null();
                }

                inline uint64_t norm_bits(ma_context* ctx, uint64_t r) const {
                    if (is_null_type) return 0;
                    if (is_bool) {
                        if (single_chunk) return cpu::bit(vals, r) ? 1ull : 0ull;
                        const auto loc = res.at(r);
                        return cpu::bit(loc.values, loc.row) ? 1ull : 0ull;
                    }
                    const uint8_t* vp = nullptr;
                    uint64_t vw = width;
                    if (single_chunk) {
                        if (is_dict) {
                            const uint64_t code = dict_code_unsigned
                                ? read_unsigned_inline(vals + r * width, width)
                                : static_cast<uint64_t>(read_signed_inline(vals + r * width, width));
                            vp = dict_vals + code * dict_width;
                            vw = dict_width;
                        } else {
                            vp = vals + r * width;
                        }
                    } else {
                        const auto loc = res.at(r);
                        if (is_dict) {
                            const uint64_t code = dict_code_unsigned
                                ? read_unsigned_inline(loc.values + loc.row * width, width)
                                : static_cast<uint64_t>(read_signed_inline(loc.values + loc.row * width, width));
                            const auto dr = rows_of(ctx, *loc.array->dictionary);
                            vp = dr.values + code * dict_width;
                            vw = dict_width;
                        } else {
                            vp = loc.values + loc.row * width;
                        }
                    }
                    uint64_t bits = read_unsigned_inline(vp, vw);
                    if (is_f32) {
                        const uint32_t u = static_cast<uint32_t>(bits);
                        const uint32_t mag = u & 0x7fffffffu;
                        if (mag == 0u) return 0ull;
                        if (mag > 0x7f800000u) return 0x7fc00000ull;
                        return u;
                    }
                    if (is_f64) {
                        const uint64_t mag = bits & 0x7fffffffffffffffull;
                        if (mag == 0ull) return 0ull;
                        if (mag > 0x7ff0000000000000ull) return 0x7ff8000000000000ull;
                        return bits;
                    }
                    return bits;
                }

                inline bool equal(ma_context* ctx, uint64_t a, uint64_t b) const {
                    if (is_null_type) return true;
                    const bool na = is_null(a);
                    const bool nb = is_null(b);
                    if (na != nb) return false;
                    if (na) return true;
                    if (is_dict && single_chunk) {
                        const uint64_t ca = read_unsigned_inline(vals + a * width, width);
                        const uint64_t cb = read_unsigned_inline(vals + b * width, width);
                        if (ca == cb) return true;
                    }
                    return norm_bits(ctx, a) == norm_bits(ctx, b);
                }
            };

            std::vector<KeyAccessor> kacc;
            kacc.reserve(static_cast<size_t>(num_group_keys));
            for (int64_t i = 0; i < num_group_keys; ++i) {
                kacc.emplace_back(context, source.columns[static_cast<size_t>(group_keys[i])], source.rows);
            }
            const bool any_group_null = std::any_of(kacc.begin(), kacc.end(),
                                                    [](const KeyAccessor& k) { return k.has_nulls || k.is_null_type; });
            auto is_dropped = [&](uint64_t r) -> bool {
                if (!drop_null_group || !any_group_null) return false;
                for (const auto& k : kacc) {
                    if (k.is_null(r)) return true;
                }
                return false;
            };
            auto same_group = [&](uint64_t a, uint64_t b) -> bool {
                for (const auto& k : kacc) {
                    if (!k.equal(context, a, b)) return false;
                }
                return true;
            };
            auto idx = compact_sorted_runs(sorted_pos, is_dropped, same_group);
            check_status(context, ma_table_take(context, table, idx.get(), route_exec, out));
            return;
        }
    }

    // Grouped Top-K: decode only dictionary group keys that require it (factorize path).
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

    auto idx = compact_sorted_runs(sorted_pos,
                                   [&](uint64_t r) noexcept { return raw_codes[r] < 0; },
                                   [&](uint64_t a, uint64_t b) noexcept { return raw_codes[a] == raw_codes[b]; });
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
            num_group_keys == 0 &&
            (opts.k == 0 ||
             (num_order_keys == 1 && opts.k <= 4096 && static_cast<uint64_t>(opts.k) * 64 <= rows) ||
             (opts.k <= 256 && rows < 1'048'576))) {
            on_gpu = false;
        }

        if (on_gpu) {
            try {
#if defined(MA_ENABLE_METAL) && MA_ENABLE_METAL
                if (storage_kind(context) != MA_BUFFER_METAL || rows > UINT32_MAX)
                    throw Error(MA_ENOTSUP, "GPU top_k requires Metal shared storage and fewer than 2^32 rows");
                // Payloads only need a gather. UTF-8 and binary columns may
                // be gathered even though they cannot serve as GPU keys.
                gpu::require_selectable(source.columns);
                auto check_key = [&](int64_t index) {
                    if (source.columns[static_cast<size_t>(index)].schema->layout.kind == LayoutKind::Binary)
                        throw Error(MA_ENOTSUP, "GPU top_k does not support string or binary keys");
                };
                for (int64_t i = 0; i < num_group_keys; ++i) check_key(group_keys[i]);
                for (int64_t i = 0; i < num_order_keys; ++i) check_key(order_keys[i].column);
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
