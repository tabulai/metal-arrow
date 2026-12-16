#include "selection_internal.hpp"
#include "../runtime/gpu_group_detail.hpp"
#if defined(MA_ENABLE_METAL) && MA_ENABLE_METAL
#include "../runtime/gpu_scan_u32.hpp"
#endif
#include "ma/detail/correlation.hpp"
#include "ma/detail/gpu.hpp"
#include "ma/detail/keys.hpp"
#include "ma/detail/options.hpp"
#include "ma/detail/parallel.hpp"
#include "ma/detail/policy.hpp"
#include "ma/detail/relational_group.hpp"
#include "ma/detail/segment_stats.hpp"
#include "ma/detail/sort.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace ma::detail::relational {

namespace {
struct FirstIndexPair {
    uint64_t first;
    uint64_t idx;
};

// Sorts lightweight 16 B (first, idx) pairs using 8-bit LSD radix sort when
// large (skipping constant bytes; avoids moving 48 B Group structs), or std::sort.
void sort_group_order(ma_context* context, const Group* groups, uint64_t count, FirstIndexPair* order) {
    parallel::parallel_for(count, 32768, [&](unsigned, uint64_t begin, uint64_t end) {
        for (uint64_t i = begin; i < end; ++i) order[i] = {groups[i].first, i};
    });
    if (count <= 1) return;
    if (count < 8192) {
        std::sort(order, order + count, [](const FirstIndexPair& a, const FirstIndexPair& b) {
            return a.first < b.first;
        });
        return;
    }
    UninitializedScratch<FirstIndexPair> tmp(context, count);
    FirstIndexPair* src = order;
    FirstIndexPair* dst = tmp.data();
    const unsigned lanes = parallel::choose_lanes(count, 32768);
    for (uint32_t shift = 0; shift < 64; shift += 8) {
        std::array<uint64_t, 256> hist{};
        if (lanes == 1) {
            for (uint64_t i = 0; i < count; ++i) ++hist[(src[i].first >> shift) & 0xffu];
        } else {
            std::vector<std::array<uint64_t, 256>> lhist(lanes);
            parallel::run_lanes(lanes, [&](unsigned lane) {
                auto& h = lhist[lane];
                h.fill(0);
                const uint64_t b = (uint64_t(lane) * count) / lanes;
                const uint64_t e = (uint64_t(lane + 1) * count) / lanes;
                for (uint64_t i = b; i < e; ++i) ++h[(src[i].first >> shift) & 0xffu];
            });
            for (uint32_t bk = 0; bk < 256; ++bk) {
                uint64_t s = 0;
                for (unsigned l = 0; l < lanes; ++l) s += lhist[l][bk];
                hist[bk] = s;
            }
            bool constant = false;
            for (uint32_t bk = 0; bk < 256; ++bk) {
                if (hist[bk] == count) { constant = true; break; }
            }
            if (constant) continue;
            uint64_t acc = 0;
            for (uint32_t bk = 0; bk < 256; ++bk) {
                for (unsigned l = 0; l < lanes; ++l) {
                    const uint64_t c = lhist[l][bk];
                    lhist[l][bk] = acc;
                    acc += c;
                }
            }
            parallel::run_lanes(lanes, [&](unsigned lane) {
                auto& h = lhist[lane];
                const uint64_t b = (uint64_t(lane) * count) / lanes;
                const uint64_t e = (uint64_t(lane + 1) * count) / lanes;
                for (uint64_t i = b; i < e; ++i) dst[h[(src[i].first >> shift) & 0xffu]++] = src[i];
            });
            std::swap(src, dst);
            continue;
        }
        bool constant = false;
        for (uint32_t bk = 0; bk < 256; ++bk) {
            if (hist[bk] == count) { constant = true; break; }
        }
        if (constant) continue;
        uint64_t acc = 0;
        for (uint32_t bk = 0; bk < 256; ++bk) {
            const uint64_t c = hist[bk];
            hist[bk] = acc;
            acc += c;
        }
        for (uint64_t i = 0; i < count; ++i) dst[hist[(src[i].first >> shift) & 0xffu]++] = src[i];
        std::swap(src, dst);
    }
    if (src != order) {
        parallel::parallel_for(count, 32768, [&](unsigned, uint64_t b, uint64_t e) {
            std::memcpy(order + b, src + b, static_cast<size_t>((e - b) * sizeof(FirstIndexPair)));
        });
    }
}

void store_code(uint8_t* dest, uint64_t width, uint64_t index, uint32_t code) {
    std::memcpy(dest + index * width, &code, width);
}
} // namespace

GroupOutput finish_groups(ma_context* context, const ChunkedView& keys, const ChunkedView& values,
                          Group* groups, uint64_t count, bool checked) {
    (void)values;
    uint64_t null_keys = 0;
    if (count < 32768) {
        for (uint64_t i = 0; checked && i < count; ++i) {
            if (groups[i].sum < INT64_MIN || groups[i].sum > INT64_MAX)
                throw Error(MA_EOVERFLOW, "int64 grouped sum overflow");
        }
        for (uint64_t i = 0; i < count; ++i) {
            if (groups[i].is_null) ++null_keys;
        }
    } else {
        std::array<uint64_t, parallel::max_lanes> lane_nulls{};
        parallel::EarliestError ovf_err;
        const unsigned lanes = parallel::parallel_for(count, 32768, [&](unsigned lane, uint64_t b, uint64_t e) {
            uint64_t ln = 0;
            for (uint64_t i = b; i < e; ++i) {
                if (checked && (groups[i].sum < INT64_MIN || groups[i].sum > INT64_MAX)) {
                    ovf_err.record(i, MA_EOVERFLOW, "int64 grouped sum overflow");
                    return;
                }
                if (groups[i].is_null) ++ln;
            }
            lane_nulls[lane] = ln;
        });
        ovf_err.rethrow();
        for (unsigned l = 0; l < lanes; ++l) null_keys += lane_nulls[l];
    }

    BufferPtr key_validity, key_buffer, sum_buffer;
    if (count) {
        const auto width = keys.schema->layout.byte_width;
        const auto valid_bytes = null_keys ? cpu::bitmap_bytes(count) : uint64_t{0};
        const auto key_bytes = cpu::multiply(count, width, "group key output size overflow");
        const auto sum_bytes = cpu::multiply(count, sizeof(int64_t), "group sum output size overflow");
        auto capacity = cpu::add(padded_capacity(key_bytes, context), padded_capacity(sum_bytes, context),
                                 "group output capacity overflow");
        if (valid_bytes) {
            capacity = cpu::add(capacity, padded_capacity(valid_bytes, context),
                                "group output capacity overflow");
        }
        auto reservation = reserve(context, capacity);
        if (valid_bytes) {
            key_validity = allocate_reserved(context, reservation, valid_bytes, Fill::zero);
        }
        key_buffer = allocate_reserved(context, reservation, key_bytes, Fill::unfilled);
        sum_buffer = allocate_reserved(context, reservation, sum_bytes, Fill::unfilled);
        auto* out_valid = valid_bytes ? mutable_data(key_validity.get()) : nullptr;
        auto* out_keys = mutable_data(key_buffer.get());
        auto* out_sums = reinterpret_cast<uint64_t*>(mutable_data(sum_buffer.get()));

        bool used_fast_order = false;
        if (count >= 4096) {
            try {
                UninitializedScratch<FirstIndexPair> order(context, count);
                sort_group_order(context, groups, count, order.data());
                const FirstIndexPair* ord = order.data();
                parallel::parallel_ranges(count, 32768, 64, [&](unsigned, uint64_t b, uint64_t e) {
                    if (!out_valid && width == 8) {
                        auto* k64 = reinterpret_cast<int64_t*>(out_keys);
                        for (uint64_t i = b; i < e; ++i) {
                            const Group& g = groups[ord[i].idx];
                            k64[i] = g.key;
                            out_sums[i] = static_cast<uint64_t>(g.sum);
                        }
                    } else {
                        for (uint64_t i = b; i < e; ++i) {
                            const Group& g = groups[ord[i].idx];
                            if (g.is_null) {
                                std::memset(out_keys + i * width, 0, width);
                            } else {
                                std::memcpy(out_keys + i * width, &g.key, width);
                                if (out_valid) cpu::set_bit(out_valid, i);
                            }
                            out_sums[i] = static_cast<uint64_t>(g.sum);
                        }
                    }
                });
                used_fast_order = true;
            } catch (const Error& err) {
                if (err.status != MA_EOOM) throw;
            }
        }
        if (!used_fast_order) {
            std::sort(groups, groups + count, [](const Group& a, const Group& b) { return a.first < b.first; });
            for (uint64_t i = 0; i < count; ++i) {
                if (groups[i].is_null) {
                    std::memset(out_keys + i * width, 0, width);
                } else {
                    std::memcpy(out_keys + i * width, &groups[i].key, width);
                    if (out_valid) cpu::set_bit(out_valid, i);
                }
                out_sums[i] = static_cast<uint64_t>(groups[i].sum);
            }
        }
    }
    auto key_schema = keys.schema;
    if (null_keys && !(key_schema->flags & ARROW_FLAG_NULLABLE)) {
        auto nk = std::make_shared<Schema>(*key_schema);
        nk->flags |= ARROW_FLAG_NULLABLE;
        key_schema = std::move(nk);
    }
    auto sum_type = std::make_shared<Schema>();
    sum_type->format = "l";
    sum_type->layout = {LayoutKind::Fixed, sizeof(int64_t)};
    return {make_column(context, result_array(context, std::move(key_schema), count, null_keys,
                                              std::move(key_validity), std::move(key_buffer))),
            make_column(context, result_array(context, std::move(sum_type), count, 0, nullptr, std::move(sum_buffer)))};
}

CodePairOutput finish_code_pairs(ma_context* context, const ChunkedView& key0, const ChunkedView& key1,
                                 Group* groups, uint64_t count, uint32_t card1) {
    BufferPtr first, second, sums;
    if (count) {
        const uint64_t w0 = key0.schema->layout.byte_width, w1 = key1.schema->layout.byte_width;
        const uint64_t n0 = count * w0, n1 = count * w1, ns = count * sizeof(int64_t);
        auto reservation = reserve(context, padded_capacity(n0, context) + padded_capacity(n1, context) +
                                             padded_capacity(ns, context));
        first = allocate_reserved(context, reservation, n0, Fill::unfilled);
        second = allocate_reserved(context, reservation, n1, Fill::unfilled);
        sums = allocate_reserved(context, reservation, ns, Fill::unfilled);
        auto* a = mutable_data(first.get());
        auto* b = mutable_data(second.get());
        auto* totals = reinterpret_cast<int64_t*>(mutable_data(sums.get()));
        bool used_fast_order = false;
        if (count >= 4096) {
            try {
                UninitializedScratch<FirstIndexPair> order(context, count);
                sort_group_order(context, groups, count, order.data());
                const FirstIndexPair* ord = order.data();
                parallel::parallel_for(count, 16384, [&](unsigned, uint64_t beg, uint64_t end) {
                    for (uint64_t i = beg; i < end; ++i) {
                        const Group& g = groups[ord[i].idx];
                        const auto slot = static_cast<uint32_t>(g.key);
                        store_code(a, w0, i, slot / card1);
                        store_code(b, w1, i, slot % card1);
                        totals[i] = static_cast<int64_t>(g.sum);
                    }
                });
                used_fast_order = true;
            } catch (const Error& err) {
                if (err.status != MA_EOOM) throw;
            }
        }
        if (!used_fast_order) {
            std::sort(groups, groups + count, [](const Group& a, const Group& b) { return a.first < b.first; });
            for (uint64_t i = 0; i < count; ++i) {
                const auto slot = static_cast<uint32_t>(groups[i].key);
                store_code(a, w0, i, slot / card1);
                store_code(b, w1, i, slot % card1);
                totals[i] = static_cast<int64_t>(groups[i].sum);
            }
        }
    }
    auto sum_schema = std::make_shared<Schema>();
    sum_schema->format = "l";
    sum_schema->layout = {LayoutKind::Fixed, sizeof(int64_t)};
    return {make_column(context, result_array(context, key0.schema, count, 0, nullptr, std::move(first))),
            make_column(context, result_array(context, key1.schema, count, 0, nullptr, std::move(second))),
            make_column(context, result_array(context, std::move(sum_schema), count, 0, nullptr, std::move(sums)))};
}

ColumnPtr finish_top2_positions(ma_context* context, BufferPtr positions, uint64_t count) {
    Schema type;
    type.format = "L";
    type.layout = {LayoutKind::Fixed, sizeof(uint64_t)};
    return make_column(context, result_array(context, result_schema(type, 0), count, 0, nullptr, std::move(positions)));
}

ExtremaOutput finish_group_extrema_i32(ma_context* context, const ChunkedView& keys, BufferPtr codes,
                                       BufferPtr max_vals, BufferPtr max_valid, uint64_t max_nulls, bool want_max,
                                       BufferPtr min_vals, BufferPtr min_valid, uint64_t min_nulls, bool want_min,
                                       uint64_t count) {
    Schema i32_type;
    i32_type.format = "i";
    i32_type.layout = {LayoutKind::Fixed, sizeof(int32_t)};
    auto val_schema = result_schema(i32_type, ARROW_FLAG_NULLABLE);
    ExtremaOutput out;
    out.keys = make_column(context, result_array(context, keys.schema, count, 0, nullptr, std::move(codes)));
    if (want_max) {
        out.maxima = make_column(context, result_array(context, val_schema, count, max_nulls,
                                                       std::move(max_valid), std::move(max_vals)));
    }
    if (want_min) {
        out.minima = make_column(context, result_array(context, val_schema, count, min_nulls,
                                                       std::move(min_valid), std::move(min_vals)));
    }
    return out;
}
} // namespace ma::detail::relational

namespace {
using namespace ma::detail;
using namespace ma::detail::relational;
using namespace ma::detail::selection;

constexpr uint64_t dense_domain_limit = 1ull << 20;
constexpr double quiet_nan = std::bit_cast<double>(uint64_t{0x7ff8000000000000});

void check_status(ma_context* ctx, ma_status st) {
    if (st != MA_OK) {
        char buf[512]{};
        if (ma_context_error_copy(ctx, buf, sizeof(buf)) == MA_OK && buf[0])
            throw Error(st, buf);
        throw Error(st, "internal group_aggregate call failed");
    }
}

bool is_binary_agg(uint32_t op) {
    return op == MA_AGG_COV_SAMP || op == MA_AGG_CORR || op == MA_AGG_REGR_R2;
}

bool is_numeric_schema(const Schema& sc) {
    if (sc.dictionary || extension(sc)) return false;
    if (sc.layout.kind != LayoutKind::Fixed || sc.format.size() != 1) return false;
    return std::string_view("cCsSiIlLfg").find(sc.format[0]) != std::string_view::npos;
}

bool is_bool_schema(const Schema& sc) {
    return !sc.dictionary && !extension(sc) && sc.layout.kind == LayoutKind::Boolean && sc.format == "b";
}

bool is_signed_int_schema(const Schema& sc) {
    return !sc.dictionary && !extension(sc) && sc.layout.kind == LayoutKind::Fixed &&
           sc.format.size() == 1 && std::string_view("csil").find(sc.format[0]) != std::string_view::npos;
}

bool is_unsigned_int_schema(const Schema& sc) {
    return !sc.dictionary && !extension(sc) && sc.layout.kind == LayoutKind::Fixed &&
           sc.format.size() == 1 && std::string_view("CSIL").find(sc.format[0]) != std::string_view::npos;
}

std::shared_ptr<Schema> make_agg_schema(uint32_t op, const Schema* col_sc, std::string name) {
    auto out = std::make_shared<Schema>();
    out->name = std::move(name);
    switch (op) {
    case MA_AGG_COUNT_ALL:
    case MA_AGG_COUNT_VALID:
        out->format = "l";
        out->layout = {LayoutKind::Fixed, 8};
        out->flags = 0;
        return out;
    case MA_AGG_SUM:
        out->flags = 0;
        if (col_sc->format == "f") {
            out->format = "f";
            out->layout = {LayoutKind::Fixed, 4};
        } else if (col_sc->format == "g") {
            out->format = "g";
            out->layout = {LayoutKind::Fixed, 8};
        } else if (is_unsigned_int_schema(*col_sc)) {
            out->format = "L";
            out->layout = {LayoutKind::Fixed, 8};
        } else {
            out->format = "l";
            out->layout = {LayoutKind::Fixed, 8};
        }
        return out;
    case MA_AGG_MIN:
    case MA_AGG_MAX:
    case MA_AGG_FIRST:
    case MA_AGG_LAST: {
        auto copy = std::make_shared<Schema>(*col_sc);
        copy->name = out->name;
        copy->metadata.reset();
        copy->flags |= ARROW_FLAG_NULLABLE;
        return copy;
    }
    default:
        out->format = "g";
        out->layout = {LayoutKind::Fixed, 8};
        out->flags = ARROW_FLAG_NULLABLE;
        return out;
    }
}

bool gpu_selectable(const Schema& sc) {
    switch (sc.layout.kind) {
    case LayoutKind::Null:
    case LayoutKind::Boolean:
    case LayoutKind::Fixed:
    case LayoutKind::Binary: return true;
    case LayoutKind::List:
        return sc.children.size() == 1 && gpu_selectable(*sc.children[0]);
    case LayoutKind::Struct:
        return std::all_of(sc.children.begin(), sc.children.end(),
                           [](const auto& ch) { return gpu_selectable(*ch); });
    default: return false;
    }
}

void validate_agg_spec(const TableView& source, const ma_agg_spec& spec) {
    if (spec.op > MA_AGG_LAST)
        throw Error(MA_ENOTSUP, "unknown aggregation operator");
    const auto ncols = static_cast<int64_t>(source.columns.size());
    if (spec.op == MA_AGG_COUNT_ALL) {
        if (spec.column != -1 || spec.aux_column != -1)
            throw Error(MA_EINVAL, "COUNT_ALL cannot reference input columns");
        return;
    }
    if (is_binary_agg(spec.op)) {
        if (spec.column < 0 || spec.column >= ncols || spec.aux_column < 0 || spec.aux_column >= ncols)
            throw Error(MA_EINVAL, "binary aggregation column index is out of range");
        if (!is_numeric_schema(*source.columns[static_cast<size_t>(spec.column)].schema) ||
            !is_numeric_schema(*source.columns[static_cast<size_t>(spec.aux_column)].schema))
            throw Error(MA_ENOTSUP, "binary statistical aggregation requires numeric columns");
        return;
    }
    if (spec.column < 0 || spec.column >= ncols || spec.aux_column != -1)
        throw Error(MA_EINVAL, "invalid unary aggregation column index");
    const auto& sc = *source.columns[static_cast<size_t>(spec.column)].schema;
    if (extension(sc))
        throw Error(MA_ENOTSUP, "aggregation does not support extension types");
    switch (spec.op) {
    case MA_AGG_COUNT_VALID:
    case MA_AGG_FIRST:
    case MA_AGG_LAST:
        return;
    case MA_AGG_MIN:
    case MA_AGG_MAX: {
        const Schema& target = sc.dictionary ? *sc.dictionary : sc;
        (void)spec_of(target);
        return;
    }
    case MA_AGG_SUM:
    case MA_AGG_MEAN:
        if (!is_numeric_schema(sc) && !is_bool_schema(sc))
            throw Error(MA_ENOTSUP, "SUM/MEAN require numeric or Boolean columns");
        return;
    default: // VAR_SAMP, STD_SAMP, MEDIAN
        if (!is_numeric_schema(sc))
            throw Error(MA_ENOTSUP, "statistical aggregation requires a numeric column");
        return;
    }
}

int64_t code_at(const Located& row, uint64_t width, uint64_t cardinality) {
    if (row.null()) return -1;
    const auto code = signed_value(row.values + row.row * width, width);
    if (code < 0 || static_cast<uint64_t>(code) >= cardinality)
        throw Error(MA_EINVAL, "categorical code outside declared domain");
    return code;
}

ExtremaOutput cpu_group_extrema_i32(ma_context* context, const ChunkedView& keys,
                                    const ChunkedView* max_values, const ChunkedView* min_values,
                                    uint32_t cardinality, bool sort_by_first,
                                    const uint64_t* first_out = nullptr) {
    (void)first_out;
    const bool want_max = max_values != nullptr;
    const bool want_min = min_values != nullptr;
    const auto key_rows = ma::detail::rows_of(keys);
    if (!key_rows.length()) {
        return finish_group_extrema_i32(context, keys, nullptr, nullptr, nullptr, 0, want_max,
                                        nullptr, nullptr, 0, want_min, 0);
    }
    struct Slot {
        int32_t maximum, minimum;
        uint32_t first_one_based;
        uint8_t flags; // bit 0: has_max, bit 1: has_min
    };
    Scratch<Slot> slots(context, cardinality);
    ma::detail::Cursor key_cursor(context, key_rows);
    std::optional<ma::detail::Rows> max_rows, min_rows;
    std::optional<ma::detail::Cursor> max_cursor, min_cursor;
    if (want_max) {
        max_rows.emplace(ma::detail::rows_of(*max_values));
        max_cursor.emplace(context, *max_rows);
    }
    if (want_min) {
        min_rows.emplace(ma::detail::rows_of(*min_values));
        min_cursor.emplace(context, *min_rows);
    }

    uint32_t count = 0;
    for (uint64_t row = 0; row < key_rows.length(); ++row) {
        const auto code = code_at(key_cursor.at(row), keys.schema->layout.byte_width, cardinality);
        if (code < 0) continue;
        Slot& slot = slots[code];
        if (!slot.first_one_based) {
            slot.first_one_based = static_cast<uint32_t>(row + 1);
            ++count;
        }
        if (want_max) {
            const auto a = max_cursor->at(row);
            if (!a.null()) {
                int32_t v;
                std::memcpy(&v, a.values + a.row * 4, 4);
                if (!(slot.flags & 1u) || v > slot.maximum) slot.maximum = v;
                slot.flags |= 1u;
            }
        }
        if (want_min) {
            const auto b = min_cursor->at(row);
            if (!b.null()) {
                int32_t v;
                std::memcpy(&v, b.values + b.row * 4, 4);
                if (!(slot.flags & 2u) || v < slot.minimum) slot.minimum = v;
                slot.flags |= 2u;
            }
        }
    }
    if (!count) {
        return finish_group_extrema_i32(context, keys, nullptr, nullptr, nullptr, 0, want_max,
                                        nullptr, nullptr, 0, want_min, 0);
    }

    Scratch<uint32_t> order(context, count);
    uint32_t pos = 0;
    uint64_t nulls_max = 0, nulls_min = 0;
    for (uint32_t code = 0; code < cardinality; ++code) {
        if (!slots[code].first_one_based) continue;
        order[pos++] = code;
        if (want_max && !(slots[code].flags & 1u)) ++nulls_max;
        if (want_min && !(slots[code].flags & 2u)) ++nulls_min;
    }
    if (sort_by_first) {
        std::sort(order.data(), order.data() + count, [&](uint32_t a, uint32_t b) {
            return slots[a].first_one_based < slots[b].first_one_based;
        });
    }

    const uint64_t kw = keys.schema->layout.byte_width;
    const uint64_t key_bytes = count * kw;
    const uint64_t val_bytes = uint64_t{count} * 4;
    const uint64_t bmp_bytes = cpu::bitmap_bytes(count);
    uint64_t cap = padded_capacity(key_bytes, context);
    if (want_max) cap += padded_capacity(val_bytes, context) + (nulls_max ? padded_capacity(bmp_bytes, context) : 0);
    if (want_min) cap += padded_capacity(val_bytes, context) + (nulls_min ? padded_capacity(bmp_bytes, context) : 0);
    auto reservation = reserve(context, cap);

    BufferPtr out_keys = allocate_reserved(context, reservation, key_bytes, Fill::unfilled);
    BufferPtr out_max = want_max ? allocate_reserved(context, reservation, val_bytes, Fill::unfilled) : nullptr;
    BufferPtr val_max = (want_max && nulls_max) ? allocate_reserved(context, reservation, bmp_bytes, Fill::zero) : nullptr;
    BufferPtr out_min = want_min ? allocate_reserved(context, reservation, val_bytes, Fill::unfilled) : nullptr;
    BufferPtr val_min = (want_min && nulls_min) ? allocate_reserved(context, reservation, bmp_bytes, Fill::zero) : nullptr;

    auto* k_ptr = mutable_data(out_keys.get());
    auto* max_ptr = out_max ? reinterpret_cast<int32_t*>(mutable_data(out_max.get())) : nullptr;
    auto* min_ptr = out_min ? reinterpret_cast<int32_t*>(mutable_data(out_min.get())) : nullptr;
    auto* bmax_ptr = val_max ? mutable_data(val_max.get()) : nullptr;
    auto* bmin_ptr = val_min ? mutable_data(val_min.get()) : nullptr;

    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t c = order[i];
        std::memcpy(k_ptr + i * kw, &c, kw);
        const auto& sl = slots[c];
        if (want_max) {
            const bool ok = (sl.flags & 1u) != 0;
            max_ptr[i] = ok ? sl.maximum : 0;
            if (bmax_ptr && ok) cpu::set_bit(bmax_ptr, i);
        }
        if (want_min) {
            const bool ok = (sl.flags & 2u) != 0;
            min_ptr[i] = ok ? sl.minimum : 0;
            if (bmin_ptr && ok) cpu::set_bit(bmin_ptr, i);
        }
    }
    return finish_group_extrema_i32(context, keys, std::move(out_keys),
                                    std::move(out_max), std::move(val_max), nulls_max, want_max,
                                    std::move(out_min), std::move(val_min), nulls_min, want_min, count);
}

GroupOutput cpu_single_code(ma_context* context, const ChunkedView& keys, const ChunkedView& values,
                            uint32_t cardinality) {
    const auto key_rows = ma::detail::rows_of(keys), value_rows = ma::detail::rows_of(values);
    if (!key_rows.length()) return finish_groups(context, keys, values, nullptr, 0, false);
    ma::detail::Cursor key_cursor(context, key_rows), value_cursor(context, value_rows);
    Scratch<Group> table(context, cardinality);
    for (uint64_t row = 0; row < key_rows.length(); ++row) {
        const auto code = code_at(key_cursor.at(row), keys.schema->layout.byte_width, cardinality);
        if (code < 0) continue;
        Group& group = table[code];
        if (!group.first) group = {row + 1, code, 0};
        const auto value = value_cursor.at(row);
        if (!value.null()) group.sum += signed_value(value.values + 4 * value.row, 4);
    }
    uint32_t used = 0;
    for (uint32_t code = 0; code < cardinality; ++code)
        if (table[code].first) table[used++] = table[code];
    return finish_groups(context, keys, values, table.data(), used, false);
}

CodePairOutput cpu_code_pairs(ma_context* context, const ChunkedView& key0, const ChunkedView& key1,
                              const ChunkedView& values, uint32_t card0, uint32_t card1) {
    const auto rows0 = ma::detail::rows_of(key0), rows1 = ma::detail::rows_of(key1), rowsv = ma::detail::rows_of(values);
    if (!rows0.length()) return finish_code_pairs(context, key0, key1, nullptr, 0, card1);
    ma::detail::Cursor cursor0(context, rows0), cursor1(context, rows1), cursorv(context, rowsv);
    const uint64_t w0 = key0.schema->layout.byte_width, w1 = key1.schema->layout.byte_width;
    const uint32_t slots = card0 * card1;
    Scratch<Group> table(context, slots);
    for (uint64_t row = 0; row < rows0.length(); ++row) {
        const auto a = code_at(cursor0.at(row), w0, card0);
        const auto b = code_at(cursor1.at(row), w1, card1);
        if (a < 0 || b < 0) continue;
        const auto slot = a * card1 + b;
        Group& group = table[slot];
        if (!group.first) group = {row + 1, slot, 0};
        const auto value = cursorv.at(row);
        if (!value.null()) group.sum += signed_value(value.values + 4 * value.row, 4);
    }
    uint64_t used = 0;
    for (uint32_t slot = 0; slot < slots; ++slot)
        if (table[slot].first) table[used++] = table[slot];
    return finish_code_pairs(context, key0, key1, table.data(), used, card1);
}

uint64_t slot_for(Group* table, uint64_t capacity, int64_t key) {
    uint64_t hash = std::bit_cast<uint64_t>(key);
    hash = (hash ^ (hash >> 30)) * 0xbf58476d1ce4e5b9ULL;
    hash = (hash ^ (hash >> 27)) * 0x94d049bb133111ebULL;
    uint64_t slot = (hash ^ (hash >> 31)) & (capacity - 1);
    while (table[slot].first && table[slot].key != key) slot = (slot + 1) & (capacity - 1);
    return slot;
}

GroupOutput cpu_group_sum_i64(ma_context* context, const ChunkedView& keys, const ChunkedView& values,
                              bool checked, bool drop_null_keys = true) {
    const auto key_rows = ma::detail::rows_of(keys);
    const auto value_rows = ma::detail::rows_of(values);
    const auto value_width = values.schema->layout.byte_width;
    if (!key_rows.length()) return finish_groups(context, keys, values, nullptr, 0, checked);

    uint64_t capacity = 16;
    uint64_t used = 0;
    Group null_group{0, 0, 0, true};
    Scratch<Group> table(context, capacity);
    ma::detail::Cursor key_cursor(context, key_rows), value_cursor(context, value_rows);
    for (uint64_t row = 0; row < key_rows.length(); ++row) {
        const auto key_cell = key_cursor.at(row);
        if (key_cell.null()) {
            if (!drop_null_keys) {
                if (!null_group.first) null_group.first = row + 1;
                const auto value = value_cursor.at(row);
                if (!value.null()) null_group.sum += signed_value(value.values + value.row * value_width, value_width);
            }
            continue;
        }
        if ((used + 1) * 2 > capacity) {
            const uint64_t doubled = cpu::multiply(capacity, 2, "group table size overflow");
            Scratch<Group> next(context, doubled);
            for (uint64_t i = 0; i < capacity; ++i) {
                if (!table[i].first) continue;
                next[slot_for(next.data(), doubled, table[i].key)] = table[i];
            }
            table = std::move(next);
            capacity = doubled;
        }
        const int64_t key = signed_value(key_cell.values + key_cell.row * sizeof(key), sizeof(key));
        Group& group = table[slot_for(table.data(), capacity, key)];
        if (!group.first) {
            group = {row + 1, key, 0, false};
            ++used;
        }
        const auto value = value_cursor.at(row);
        if (!value.null()) group.sum += signed_value(value.values + value.row * value_width, value_width);
    }
    uint64_t out_index = 0;
    for (uint64_t i = 0; i < capacity; ++i)
        if (table[i].first) table[out_index++] = table[i];
    if (null_group.first) table[out_index++] = null_group;
    return finish_groups(context, keys, values, table.data(), out_index, checked);
}

// Prepared dictionary key: validates unique non-null labels per chunk, unifies
// unordered chunks when dictionaries differ, and exposes integer codes + unified dictionary.
struct UnifiedDictKey {
    ChunkedPtr codes_col;               // plain signed integer codes (int8, int16 or int32)
    std::shared_ptr<const ArrayData> dictionary;
    std::shared_ptr<const Schema> out_schema; // dictionary-typed field schema
    uint32_t cardinality = 0;
};

void validate_dictionary_labels(ma_context* ctx, const std::shared_ptr<const ArrayData>& dict) {
    if (dict->null_count > 0)
        throw Error(MA_EINVAL, "dictionary labels must be distinct and non-null");
    if (dict->length <= 1) return;
    auto col = make_column(ctx, dict);
    const ma_factorize_options fopts{sizeof(ma_factorize_options), MA_ARROW_ABI_VERSION,
                                     MA_FACTORIZE_FIRST, MA_FACTORIZE_NULLS_MASK,
                                     MA_FLOAT_EQUIVALENCE_BITWISE, 0, {0, 0}};
    ma_factorize_result res{};
    check_status(ctx, ma_column_factorize(ctx, col.get(), &fopts, MA_EXECUTION_CPU, &res));
    ColumnPtr c(res.codes), u(res.uniques), r(res.representatives);
    if (res.num_uniques != dict->length)
        throw Error(MA_EINVAL, "dictionary labels must be distinct and non-null");
}

UnifiedDictKey prepare_dictionary_key(ma_context* ctx, const ChunkedView& col) {
    const auto& sc = *col.schema;
    const uint64_t orig_w = sc.layout.byte_width;
    if ((sc.format != "c" && sc.format != "s" && sc.format != "i") || !sc.dictionary)
        throw Error(MA_ENOTSUP, "dictionary group key requires signed 8, 16 or 32-bit indices");

    std::shared_ptr<const ArrayData> first_dict;
    bool all_same = true;
    for (const auto& ch : *col.chunks) {
        if (!ch->dictionary) throw Error(MA_EINVAL, "dictionary chunk is missing dictionary");
        if (!first_dict) {
            first_dict = ch->dictionary;
            validate_dictionary_labels(ctx, first_dict);
        } else if (first_dict.get() != ch->dictionary.get() && !identical_array(ctx, *first_dict, *ch->dictionary)) {
            validate_dictionary_labels(ctx, ch->dictionary);
            all_same = false;
        }
    }
    if (!first_dict) {
        first_dict = empty_array(ctx, sc.dictionary);
    }

    if (!all_same && (sc.flags & ARROW_FLAG_DICTIONARY_ORDERED)) {
        throw Error(MA_EINVAL, "ordered categorical chunks must share identical categories");
    }

    if (all_same) {
        auto code_sc = std::make_shared<Schema>();
        code_sc->format = sc.format;
        code_sc->layout = sc.layout;
        code_sc->flags = sc.flags & ARROW_FLAG_NULLABLE;
        std::vector<std::shared_ptr<const ArrayData>> code_chunks;
        code_chunks.reserve(col.chunks->size());
        for (const auto& ch : *col.chunks) {
            // Dictionary indices are already validated on Arrow import (column.cpp).
            auto stripped = std::make_shared<ArrayData>(*ch);
            stripped->schema = code_sc;
            stripped->dictionary.reset();
            stripped->copied_bytes = 0;
            stripped->owned_capacity_bytes = 0;
            stripped->normalized_empty_arrays = 0;
            code_chunks.push_back(std::move(stripped));
        }
        if (static_cast<uint64_t>(first_dict->length) > UINT32_MAX)
            throw Error(MA_EOVERFLOW, "dictionary cardinality exceeds uint32");
        return {make_chunked(ctx, std::move(code_sc), std::move(code_chunks)),
                first_dict, col.schema, static_cast<uint32_t>(std::max<int64_t>(1, first_dict->length))};
    }

    // Unify differing unordered chunk dictionaries via joint factorization.
    std::vector<std::shared_ptr<const ArrayData>> dict_chunks;
    std::vector<int64_t> dict_starts{0};
    dict_chunks.reserve(col.chunks->size());
    for (const auto& ch : *col.chunks) {
        auto d = std::make_shared<ArrayData>(*ch->dictionary);
        d->schema = sc.dictionary;
        d->copied_bytes = 0;
        d->owned_capacity_bytes = 0;
        d->normalized_empty_arrays = 0;
        dict_starts.push_back(dict_starts.back() + d->length);
        dict_chunks.push_back(std::move(d));
    }
    auto joint = make_chunked(ctx, sc.dictionary, std::move(dict_chunks));
    const ma_factorize_options fopts{sizeof(ma_factorize_options), MA_ARROW_ABI_VERSION,
                                     MA_FACTORIZE_FIRST, MA_FACTORIZE_NULLS_MASK,
                                     MA_FLOAT_EQUIVALENCE_BITWISE, 0, {0, 0}};
    ma_factorize_result fres{};
    check_status(ctx, ma_chunked_factorize(ctx, joint.get(), &fopts, MA_EXECUTION_CPU, &fres));
    ColumnPtr j_codes(fres.codes), j_uniques(fres.uniques), j_reps(fres.representatives);
    j_reps.reset();
    if (fres.num_uniques > INT32_MAX)
        throw Error(MA_EOVERFLOW, "unified dictionary exceeds int32 indices");

    uint64_t out_w = orig_w;
    std::string out_fmt = sc.format;
    if (fres.num_uniques > 128 && out_w < 2) { out_w = 2; out_fmt = "s"; }
    if (fres.num_uniques > 32768 && out_w < 4) { out_w = 4; out_fmt = "i"; }

    auto code_sc = std::make_shared<Schema>();
    code_sc->format = out_fmt;
    code_sc->layout = {LayoutKind::Fixed, out_w};
    code_sc->flags = sc.flags & ARROW_FLAG_NULLABLE;

    const auto& jc_arr = *column_data(j_codes.get(), ctx);
    const auto* remap = jc_arr.length ? reinterpret_cast<const int64_t*>(read(jc_arr.buffers[1].get(), ctx).data) : nullptr;

    std::vector<std::shared_ptr<const ArrayData>> remapped_chunks;
    remapped_chunks.reserve(col.chunks->size());
    for (size_t ci = 0; ci < col.chunks->size(); ++ci) {
        const auto& ch = (*col.chunks)[ci];
        const auto len = static_cast<uint64_t>(ch->length);
        const int64_t d_base = dict_starts[ci];
        const int64_t d_len = dict_starts[ci + 1] - d_base;
        BufferPtr vals;
        if (len) {
            const uint64_t bytes = len * out_w;
            auto res = reserve(ctx, padded_capacity(bytes, ctx));
            vals = allocate_reserved(ctx, res, bytes, Fill::zero);
            auto* dst = mutable_data(vals.get());
            const auto r = rows_of(ctx, *ch);
            for (uint64_t i = 0; i < len; ++i) {
                if (!r.valid(i)) continue;
                const int64_t old_c = signed_value(r.values + i * orig_w, orig_w);
                if (old_c < 0 || old_c >= d_len)
                    throw Error(MA_EINVAL, "dictionary code outside dictionary length");
                const int64_t new_c = remap[d_base + old_c];
                std::memcpy(dst + i * out_w, &new_c, out_w);
            }
        }
        SharedBuffer valid_buf = ch->null_count ? ch->buffers[0] : nullptr;
        auto arr = std::make_shared<ArrayData>();
        arr->schema = code_sc;
        arr->length = ch->length;
        arr->null_count = ch->null_count;
        arr->buffers = {std::move(valid_buf), std::move(vals)};
        remapped_chunks.push_back(std::move(arr));
    }

    auto out_dict = std::make_shared<ArrayData>(*column_data(j_uniques.get(), ctx));
    out_dict->schema = sc.dictionary;
    auto out_sc = std::make_shared<Schema>(sc);
    out_sc->format = out_fmt;
    out_sc->layout = {LayoutKind::Fixed, out_w};
    return {make_chunked(ctx, std::move(code_sc), std::move(remapped_chunks)),
            std::move(out_dict), std::move(out_sc),
            static_cast<uint32_t>(std::max<int64_t>(1, fres.num_uniques))};
}

ColumnPtr attach_dictionary(ma_context* ctx, ColumnPtr code_col,
                            const std::shared_ptr<const Schema>& dict_field_schema,
                            const std::shared_ptr<const ArrayData>& dictionary) {
    const auto& src = *column_data(code_col.get(), ctx);
    auto out_sc = std::make_shared<Schema>(*dict_field_schema);
    if (src.null_count != 0) out_sc->flags |= ARROW_FLAG_NULLABLE;
    auto wrapped = std::make_shared<ArrayData>(src);
    wrapped->schema = out_sc;
    wrapped->dictionary = dictionary;
    wrapped->owned_capacity_bytes = cpu::add(src.owned_capacity_bytes, dictionary->owned_capacity_bytes,
                                             "dictionary capacity overflow");
    return make_column(ctx, std::move(wrapped));
}

std::optional<std::vector<char>> strip_pandas_metadata(const std::optional<std::vector<char>>& raw) {
    if (!raw || raw->size() < sizeof(int32_t)) return raw;
    int32_t count = 0;
    std::memcpy(&count, raw->data(), sizeof(count));
    if (count <= 0) return raw;
    std::vector<char> out(sizeof(int32_t));
    int32_t kept = 0;
    size_t pos = sizeof(int32_t);
    const size_t total = raw->size();
    bool removed_any = false;
    for (int32_t i = 0; i < count && pos + sizeof(int32_t) <= total; ++i) {
        int32_t klen = 0;
        std::memcpy(&klen, raw->data() + pos, sizeof(klen));
        if (klen < 0 || pos + sizeof(int32_t) + static_cast<size_t>(klen) + sizeof(int32_t) > total) return raw;
        const size_t kstart = pos + sizeof(int32_t);
        int32_t vlen = 0;
        std::memcpy(&vlen, raw->data() + kstart + static_cast<size_t>(klen), sizeof(vlen));
        const size_t entry_end = kstart + static_cast<size_t>(klen) + sizeof(int32_t) + static_cast<size_t>(std::max<int32_t>(0, vlen));
        if (vlen < 0 || entry_end > total) return raw;
        const std::string_view key(raw->data() + kstart, static_cast<size_t>(klen));
        if (key == "pandas") {
            removed_any = true;
        } else {
            out.insert(out.end(), raw->begin() + static_cast<std::ptrdiff_t>(pos),
                       raw->begin() + static_cast<std::ptrdiff_t>(entry_end));
            ++kept;
        }
        pos = entry_end;
    }
    if (!removed_any) return raw;
    if (kept == 0) return std::nullopt;
    std::memcpy(out.data(), &kept, sizeof(kept));
    return out;
}

ColumnPtr rename_column(ma_context* ctx, ColumnPtr col, const std::string& name,
                        const std::optional<std::vector<char>>* keep_meta = nullptr) {
    const auto& src = *column_data(col.get(), ctx);
    auto sc = std::make_shared<Schema>(*src.schema);
    sc->name = name;
    if (keep_meta) sc->metadata = *keep_meta;
    auto wrapped = std::make_shared<ArrayData>(src);
    wrapped->schema = sc;
    return make_column(ctx, std::move(wrapped));
}

TablePtr finish_output_table(ma_context* ctx, const TableView& source,
                             std::vector<ColumnPtr> cols, int64_t out_rows) {
    auto root = std::make_shared<Schema>();
    root->format = "+s";
    root->layout.kind = LayoutKind::Struct;
    root->metadata = strip_pandas_metadata(source.schema->metadata);
    std::vector<ChunkedPtr> chunked_cols;
    chunked_cols.reserve(cols.size());
    for (auto& c : cols) {
        auto arr = column_data(c.get(), ctx);
        root->children.push_back(arr->schema);
        chunked_cols.push_back(make_chunked(ctx, arr->schema, {arr}));
    }
    return make_table(ctx, std::move(root), std::move(chunked_cols), out_rows, {});
}

template<typename T>
inline void scan_signed_bounds(const uint8_t* vals, uint64_t begin, uint64_t end,
                               int64_t& out_min, int64_t& out_max) noexcept {
    T mn = std::numeric_limits<T>::max();
    T mx = std::numeric_limits<T>::min();
    for (uint64_t i = begin; i < end; ++i) {
        T v;
        std::memcpy(&v, vals + i * sizeof(T), sizeof(T));
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    out_min = static_cast<int64_t>(mn);
    out_max = static_cast<int64_t>(mx);
}

template<typename T>
inline uint64_t scan_unsigned_max(const uint8_t* vals, uint64_t begin, uint64_t end) noexcept {
    T mx = 0;
    for (uint64_t i = begin; i < end; ++i) {
        T v;
        std::memcpy(&v, vals + i * sizeof(T), sizeof(T));
        if (v > mx) mx = v;
    }
    return static_cast<uint64_t>(mx);
}

inline int64_t load_signed_local(const uint8_t* p, uint64_t w) noexcept {
    switch (w) {
    case 1: return static_cast<int8_t>(p[0]);
    case 2: { int16_t v; std::memcpy(&v, p, 2); return v; }
    case 4: { int32_t v; std::memcpy(&v, p, 4); return v; }
    default: { int64_t v; std::memcpy(&v, p, 8); return v; }
    }
}

inline uint64_t load_unsigned_local(const uint8_t* p, uint64_t w) noexcept {
    switch (w) {
    case 1: return p[0];
    case 2: { uint16_t v; std::memcpy(&v, p, 2); return v; }
    case 4: { uint32_t v; std::memcpy(&v, p, 4); return v; }
    default: { uint64_t v; std::memcpy(&v, p, 8); return v; }
    }
}

uint64_t check_explicit_domain(ma_context* ctx, const ChunkedView& col, uint64_t max_card) {
    const bool is_signed = col.schema->format[0] >= 'a';
    const uint64_t w = col.schema->layout.byte_width;
    uint64_t max_seen = 0;
    bool any = false;
    for (const auto& ch : *col.chunks) {
        if (!ch->length || ch->null_count == ch->length) continue;
        const auto r = rows_of(ctx, *ch);
        const auto len = static_cast<uint64_t>(ch->length);
        const bool has_nulls = r.validity != nullptr && ch->null_count != 0;
        std::array<uint64_t, parallel::max_lanes> lane_max{};
        std::array<uint8_t, parallel::max_lanes> lane_any{};
        parallel::EarliestError err;
        const unsigned lanes = parallel::parallel_for(len, 65536, [&](unsigned lane, uint64_t b, uint64_t e) {
            if (b >= e) return;
            if (!has_nulls) {
                if (is_signed) {
                    int64_t mn = 0, mx = 0;
                    if (w == 1) scan_signed_bounds<int8_t>(r.values, b, e, mn, mx);
                    else if (w == 2) scan_signed_bounds<int16_t>(r.values, b, e, mn, mx);
                    else if (w == 4) scan_signed_bounds<int32_t>(r.values, b, e, mn, mx);
                    else scan_signed_bounds<int64_t>(r.values, b, e, mn, mx);
                    if (mn < 0 || static_cast<uint64_t>(mx) >= max_card) {
                        err.record(b, MA_EINVAL, "group key code outside declared domain");
                        return;
                    }
                    lane_max[lane] = static_cast<uint64_t>(mx);
                } else {
                    uint64_t mx = 0;
                    if (w == 1) mx = scan_unsigned_max<uint8_t>(r.values, b, e);
                    else if (w == 2) mx = scan_unsigned_max<uint16_t>(r.values, b, e);
                    else if (w == 4) mx = scan_unsigned_max<uint32_t>(r.values, b, e);
                    else mx = scan_unsigned_max<uint64_t>(r.values, b, e);
                    if (mx >= max_card) {
                        err.record(b, MA_EINVAL, "group key code outside declared domain");
                        return;
                    }
                    lane_max[lane] = mx;
                }
                lane_any[lane] = 1u;
                return;
            }
            uint64_t lmax = 0;
            bool lany = false;
            for (uint64_t i = b; i < e; ++i) {
                if ((i & 4095u) == 0u && err.has_error()) return;
                if (!r.valid(i)) continue;
                if (is_signed) {
                    const int64_t v = load_signed_local(r.values + i * w, w);
                    if (v < 0 || static_cast<uint64_t>(v) >= max_card) {
                        err.record(i, MA_EINVAL, "group key code outside declared domain");
                        return;
                    }
                    if (static_cast<uint64_t>(v) > lmax) lmax = static_cast<uint64_t>(v);
                } else {
                    const uint64_t v = load_unsigned_local(r.values + i * w, w);
                    if (v >= max_card) {
                        err.record(i, MA_EINVAL, "group key code outside declared domain");
                        return;
                    }
                    if (v > lmax) lmax = v;
                }
                lany = true;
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

std::optional<uint32_t> try_infer_code_domain(ma_context* ctx, const ChunkedView& col) {
    if ((col.schema->format != "c" && col.schema->format != "s" && col.schema->format != "i") ||
        col.schema->dictionary || extension(*col.schema))
        return std::nullopt;
    const uint64_t w = col.schema->layout.byte_width;
    uint64_t max_seen = 0;
    bool any = false;
    for (const auto& ch : *col.chunks) {
        if (!ch->length || ch->null_count == ch->length) continue;
        const auto r = rows_of(ctx, *ch);
        const auto len = static_cast<uint64_t>(ch->length);
        const bool has_nulls = r.validity != nullptr && ch->null_count != 0;
        std::array<uint64_t, parallel::max_lanes> lane_max{};
        std::array<uint8_t, parallel::max_lanes> lane_any{};
        std::atomic<bool> out_of_range{false};
        const unsigned lanes = parallel::parallel_for(len, 65536, [&](unsigned lane, uint64_t b, uint64_t e) {
            if (b >= e) return;
            if (!has_nulls) {
                int64_t lmax = 0;
                for (uint64_t i = b; i < e; i += 8192) {
                    if (out_of_range.load(std::memory_order_relaxed)) return;
                    const uint64_t stop = std::min<uint64_t>(e, i + 8192);
                    int64_t mn = 0, mx = 0;
                    if (w == 1) scan_signed_bounds<int8_t>(r.values, i, stop, mn, mx);
                    else if (w == 2) scan_signed_bounds<int16_t>(r.values, i, stop, mn, mx);
                    else scan_signed_bounds<int32_t>(r.values, i, stop, mn, mx);
                    if (mn < 0 || static_cast<uint64_t>(mx) >= dense_domain_limit) {
                        out_of_range.store(true, std::memory_order_relaxed);
                        return;
                    }
                    if (mx > lmax) lmax = mx;
                }
                lane_max[lane] = static_cast<uint64_t>(lmax);
                lane_any[lane] = 1u;
                return;
            }
            uint64_t lmax = 0;
            bool lany = false;
            for (uint64_t i = b; i < e; ++i) {
                if ((i & 4095u) == 0u && out_of_range.load(std::memory_order_relaxed)) return;
                if (!r.valid(i)) continue;
                const int64_t v = load_signed_local(r.values + i * w, w);
                if (v < 0 || static_cast<uint64_t>(v) >= dense_domain_limit) {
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

std::optional<ma_fixed_width_view> single_nonnull_view(const ChunkedView& col) {
    if (col.chunks->size() != 1) return std::nullopt;
    const auto& ch = *(*col.chunks)[0];
    if (ch.null_count != 0 || col.schema->dictionary || extension(*col.schema) ||
        col.schema->layout.kind != LayoutKind::Fixed)
        return std::nullopt;
    return ma_fixed_width_view{
        sizeof(ma_fixed_width_view), MA_RUNTIME_ABI_VERSION,
        ch.buffers[1].get(), nullptr, 0, 0,
        static_cast<uint64_t>(ch.length),
        static_cast<uint32_t>(col.schema->layout.byte_width), 0
    };
}

double read_numeric_as_f64(const selection::Rows& r, uint64_t idx, const Schema& sc) {
    switch (sc.format[0]) {
    case 'b': return cpu::bit(r.values, idx) ? 1.0 : 0.0;
    case 'c': { int8_t v; std::memcpy(&v, r.values + idx, 1); return v; }
    case 's': { int16_t v; std::memcpy(&v, r.values + idx * 2, 2); return v; }
    case 'i': { int32_t v; std::memcpy(&v, r.values + idx * 4, 4); return v; }
    case 'l': { int64_t v; std::memcpy(&v, r.values + idx * 8, 8); return static_cast<double>(v); }
    case 'C': { uint8_t v; std::memcpy(&v, r.values + idx, 1); return v; }
    case 'S': { uint16_t v; std::memcpy(&v, r.values + idx * 2, 2); return v; }
    case 'I': { uint32_t v; std::memcpy(&v, r.values + idx * 4, 4); return v; }
    case 'L': { uint64_t v; std::memcpy(&v, r.values + idx * 8, 8); return static_cast<double>(v); }
    case 'f': { float v; std::memcpy(&v, r.values + idx * 4, 4); return v; }
    default:  { double v; std::memcpy(&v, r.values + idx * 8, 8); return v; }
    }
}

int64_t read_signed_i64(const selection::Rows& r, uint64_t idx, const Schema& sc) {
    if (sc.format == "b") return cpu::bit(r.values, idx) ? 1 : 0;
    return signed_value(r.values + idx * sc.layout.byte_width, sc.layout.byte_width);
}

uint64_t read_unsigned_u64(const selection::Rows& r, uint64_t idx, const Schema& sc) {
    uint64_t v = 0;
    std::memcpy(&v, r.values + idx * sc.layout.byte_width, sc.layout.byte_width);
    return v;
}

#if defined(MA_ENABLE_METAL) && MA_ENABLE_METAL
bool has_any_dict_schema(const Schema& sc) {
    if (sc.dictionary) return true;
    for (const auto& ch : sc.children) {
        if (has_any_dict_schema(*ch)) return true;
    }
    return false;
}

bool can_gather_unchecked_views(const std::vector<ChunkedView>& views) {
    for (const auto& v : views) {
        if (v.chunks->size() > 1 && has_any_dict_schema(*v.schema)) return false;
    }
    return true;
}
#endif

std::vector<std::shared_ptr<const ArrayData>> gather_gpu_unchecked_or_take(
    ma_context* ctx, const std::vector<ChunkedView>& views, uint64_t source_rows,
    const std::shared_ptr<const ArrayData>& idx_arr, bool nullable_indices) {
#if defined(MA_ENABLE_METAL) && MA_ENABLE_METAL
    if (can_gather_unchecked_views(views)) {
        const ma_buffer* idx_buf = (idx_arr->buffers.size() > 1) ? idx_arr->buffers[1].get() : nullptr;
        const bool may_null = nullable_indices && idx_arr->null_count != 0;
        return gpu::gather_unchecked(ctx, views, source_rows, idx_buf, 0,
                                     static_cast<uint64_t>(idx_arr->length), may_null);
    }
#endif
    OneChunk idx_one(idx_arr);
    auto taken = gpu::take(ctx, views, source_rows, idx_one.view(), nullable_indices);
    std::vector<std::shared_ptr<const ArrayData>> out;
    out.reserve(taken.size());
    for (auto& col : taken) out.push_back(std::move(col[0]));
    return out;
}

bool can_eval_singleton_agg(const TableView& source, const ma_agg_spec& spec) {
    if (spec.op == MA_AGG_COUNT_ALL) return true;
    if (spec.column < 0) return false;
    const auto& col = source.columns[static_cast<size_t>(spec.column)];
    if (col.chunks->size() != 1 || col.schema->dictionary) return false;
    const auto& arr = *(*col.chunks)[0];
    if (arr.null_count != 0) return false;
    const auto& fmt = col.schema->format;
    if (spec.op == MA_AGG_COUNT_VALID) return fmt == "g" || fmt == "f" || fmt == "i" || fmt == "l";
    if (spec.op == MA_AGG_SUM || spec.op == MA_AGG_MEAN) {
        return fmt == "g" || fmt == "f" || fmt == "i" || fmt == "l";
    }
    return false;
}

ColumnPtr eval_singleton_identity_agg(ma_context* ctx, const TableView& source, const ma_agg_spec& spec,
                                      const std::string& out_name, const ma_group_aggregate_options& opts,
                                      uint64_t rows) {
    const Schema* col_sc = spec.column >= 0 ? source.columns[static_cast<size_t>(spec.column)].schema.get() : nullptr;
    auto out_sc = make_agg_schema(spec.op, col_sc, out_name);
    const bool skip_nan = opts.float_equivalence == MA_FLOAT_EQUIVALENCE_NUMERIC;
    if (spec.op == MA_AGG_COUNT_ALL) {
        const uint64_t bytes = cpu::multiply(rows, 8, "count output size overflow");
        auto res = reserve(ctx, padded_capacity(bytes, ctx));
        auto vals = allocate_reserved(ctx, res, bytes, Fill::unfilled);
        auto* dst = reinterpret_cast<int64_t*>(mutable_data(vals.get()));
        parallel::parallel_for(rows, 32768, [&](unsigned, uint64_t b, uint64_t e) {
            for (uint64_t i = b; i < e; ++i) dst[i] = 1;
        });
        return make_column(ctx, result_array(ctx, out_sc, static_cast<int64_t>(rows), 0, nullptr, std::move(vals)));
    }
    const auto& arr = *(*source.columns[static_cast<size_t>(spec.column)].chunks)[0];
    const uint8_t* src_bytes = read(arr.buffers[1].get(), ctx).data;
    const auto& fmt = col_sc->format;
    if (spec.op == MA_AGG_COUNT_VALID) {
        const uint64_t bytes = cpu::multiply(rows, 8, "count output size overflow");
        auto res = reserve(ctx, padded_capacity(bytes, ctx));
        auto vals = allocate_reserved(ctx, res, bytes, Fill::unfilled);
        auto* dst = reinterpret_cast<int64_t*>(mutable_data(vals.get()));
        if (skip_nan && fmt == "g") {
            const auto* s = reinterpret_cast<const double*>(src_bytes);
            parallel::parallel_for(rows, 32768, [&](unsigned, uint64_t b, uint64_t e) {
                for (uint64_t i = b; i < e; ++i) dst[i] = std::isnan(s[i]) ? 0 : 1;
            });
        } else if (skip_nan && fmt == "f") {
            const auto* s = reinterpret_cast<const float*>(src_bytes);
            parallel::parallel_for(rows, 32768, [&](unsigned, uint64_t b, uint64_t e) {
                for (uint64_t i = b; i < e; ++i) dst[i] = std::isnan(s[i]) ? 0 : 1;
            });
        } else {
            parallel::parallel_for(rows, 32768, [&](unsigned, uint64_t b, uint64_t e) {
                for (uint64_t i = b; i < e; ++i) dst[i] = 1;
            });
        }
        return make_column(ctx, result_array(ctx, out_sc, static_cast<int64_t>(rows), 0, nullptr, std::move(vals)));
    }
    if (spec.op == MA_AGG_SUM && fmt == "g") {
        const uint64_t bytes = cpu::multiply(rows, 8, "sum output size overflow");
        auto res = reserve(ctx, padded_capacity(bytes, ctx));
        auto vals = allocate_reserved(ctx, res, bytes, Fill::unfilled);
        const auto* s = reinterpret_cast<const double*>(src_bytes);
        auto* dst = reinterpret_cast<double*>(mutable_data(vals.get()));
        const double nan_val = skip_nan ? 0.0 : quiet_nan;
        parallel::parallel_for(rows, 32768, [&](unsigned, uint64_t b, uint64_t e) {
            for (uint64_t i = b; i < e; ++i) {
                const double v = s[i];
                dst[i] = std::isnan(v) ? nan_val : v;
            }
        });
        return make_column(ctx, result_array(ctx, out_sc, static_cast<int64_t>(rows), 0, nullptr, std::move(vals)));
    }
    if (spec.op == MA_AGG_SUM && fmt == "f") {
        const uint64_t bytes = cpu::multiply(rows, 4, "sum output size overflow");
        auto res = reserve(ctx, padded_capacity(bytes, ctx));
        auto vals = allocate_reserved(ctx, res, bytes, Fill::unfilled);
        const auto* s = reinterpret_cast<const float*>(src_bytes);
        auto* dst = reinterpret_cast<float*>(mutable_data(vals.get()));
        const float nan_val = skip_nan ? 0.0f : std::bit_cast<float>(uint32_t{0x7fc00000u});
        parallel::parallel_for(rows, 32768, [&](unsigned, uint64_t b, uint64_t e) {
            for (uint64_t i = b; i < e; ++i) {
                const float v = s[i];
                dst[i] = std::isnan(v) ? nan_val : v;
            }
        });
        return make_column(ctx, result_array(ctx, out_sc, static_cast<int64_t>(rows), 0, nullptr, std::move(vals)));
    }
    if (spec.op == MA_AGG_SUM && (fmt == "i" || fmt == "l")) {
        const uint64_t bytes = cpu::multiply(rows, 8, "sum output size overflow");
        auto res = reserve(ctx, padded_capacity(bytes, ctx));
        auto vals = allocate_reserved(ctx, res, bytes, Fill::unfilled);
        auto* dst = reinterpret_cast<int64_t*>(mutable_data(vals.get()));
        if (fmt == "i") {
            const auto* s = reinterpret_cast<const int32_t*>(src_bytes);
            parallel::parallel_for(rows, 32768, [&](unsigned, uint64_t b, uint64_t e) {
                for (uint64_t i = b; i < e; ++i) dst[i] = static_cast<int64_t>(s[i]);
            });
        } else {
            parallel::parallel_for(rows, 32768, [&](unsigned, uint64_t b, uint64_t e) {
                std::memcpy(dst + b, src_bytes + b * 8, static_cast<size_t>((e - b) * 8));
            });
        }
        return make_column(ctx, result_array(ctx, out_sc, static_cast<int64_t>(rows), 0, nullptr, std::move(vals)));
    }
    // MA_AGG_MEAN on non-null f64/f32/i32/i64
    const uint64_t bytes = cpu::multiply(rows, 8, "mean output size overflow");
    const bool may_null = skip_nan && (fmt == "g" || fmt == "f");
    const uint64_t bmp = may_null ? cpu::bitmap_bytes(rows) : 0;
    auto res = reserve(ctx, padded_capacity(bytes, ctx) + (bmp ? padded_capacity(bmp, ctx) : 0));
    auto vals = allocate_reserved(ctx, res, bytes, Fill::unfilled);
    auto val_bits = bmp ? allocate_reserved(ctx, res, bmp, Fill::zero) : nullptr;
    auto* dst = reinterpret_cast<double*>(mutable_data(vals.get()));
    uint8_t* bits = val_bits ? mutable_data(val_bits.get()) : nullptr;
    std::array<uint64_t, parallel::max_lanes> lane_nulls{};
    if (fmt == "g" || fmt == "f") {
        parallel::parallel_ranges(rows, 32768, 64, [&](unsigned lane, uint64_t b, uint64_t e) {
            uint64_t ln = 0;
            for (uint64_t i = b; i < e; ++i) {
                const double v = (fmt == "g") ? reinterpret_cast<const double*>(src_bytes)[i]
                                              : static_cast<double>(reinterpret_cast<const float*>(src_bytes)[i]);
                if (std::isnan(v)) {
                    if (skip_nan) {
                        dst[i] = 0.0;
                        ++ln;
                    } else {
                        dst[i] = quiet_nan;
                    }
                } else {
                    dst[i] = v;
                    if (bits) cpu::set_bit(bits, i);
                }
            }
            lane_nulls[lane] = ln;
        });
    } else if (fmt == "i") {
        const auto* s = reinterpret_cast<const int32_t*>(src_bytes);
        parallel::parallel_for(rows, 32768, [&](unsigned, uint64_t b, uint64_t e) {
            for (uint64_t i = b; i < e; ++i) dst[i] = static_cast<double>(s[i]);
        });
    } else {
        const auto* s = reinterpret_cast<const int64_t*>(src_bytes);
        parallel::parallel_for(rows, 32768, [&](unsigned, uint64_t b, uint64_t e) {
            for (uint64_t i = b; i < e; ++i) dst[i] = static_cast<double>(s[i]);
        });
    }
    uint64_t nulls = 0;
    for (uint64_t n : lane_nulls) nulls += n;
    if (!nulls) val_bits.reset();
    return make_column(ctx, result_array(ctx, out_sc, static_cast<int64_t>(rows),
                                         static_cast<int64_t>(nulls), std::move(val_bits), std::move(vals)));
}

template<class T> T tree_float_sum(std::vector<T>& vals) {
    const size_t len = vals.size();
    if (len == 0) return T(0);
    auto canon = [](T v) -> T {
        if (std::isnan(v)) {
            if constexpr (sizeof(T) == 8) return static_cast<T>(quiet_nan);
            return std::bit_cast<float>(uint32_t{0x7fc00000u});
        }
        return v;
    };
    if (len <= 64) {
        T acc = T(-0.0);
        for (size_t i = 0; i < len; ++i) acc += vals[i];
        return canon(acc);
    }
    const size_t n_blocks = (len + 63) / 64;
    T stack_blocks[64];
    std::vector<T> heap_blocks;
    T* blocks = stack_blocks;
    if (n_blocks > 64) {
        heap_blocks.resize(n_blocks);
        blocks = heap_blocks.data();
    }
    for (size_t b = 0; b < n_blocks; ++b) {
        const size_t lo = b * 64;
        const size_t hi = std::min(len, lo + 64);
        T acc = T(-0.0);
        for (size_t i = lo; i < hi; ++i) acc += vals[i];
        blocks[b] = acc;
    }
    size_t n = n_blocks;
    while (n > 1) {
        for (size_t i = 0; i < n / 2; ++i) blocks[i] = blocks[2 * i] + blocks[2 * i + 1];
        if (n % 2) blocks[n / 2] = blocks[n - 1];
        n = n / 2 + n % 2;
    }
    return canon(blocks[0]);
}

double median_vec(std::vector<double>& vals) {
    const auto less = [](double a, double b) {
        return a < b || (a == 0 && b == 0 && std::signbit(a) && !std::signbit(b));
    };
    const size_t n = vals.size();
    auto mid = vals.begin() + static_cast<std::ptrdiff_t>(n / 2);
    std::nth_element(vals.begin(), mid, vals.end(), less);
    if (n % 2) return *mid;
    const double lo = *std::max_element(vals.begin(), mid, less);
    const double res = std::midpoint(lo, *mid);
    return std::isnan(res) ? quiet_nan : res;
}

std::pair<double, double> sample_var_sd(const std::vector<double>& vals) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    double low = std::numeric_limits<double>::infinity(), high = -low;
    for (double x : vals) {
        low = std::min(low, x);
        high = std::max(high, x);
    }
    if (!std::isfinite(low) || !std::isfinite(high)) return {quiet_nan, quiet_nan};
    if (low == high) return {0., 0.};
    const double center = std::midpoint(low, high);
    const double spread = std::max(high - center, center - low);
    const double scale = spread > 0x1p400 || spread < 0x1p-400 ? spread : 1.;
    double total = 0, err = 0;
    for (double x : vals) {
        const double adj = (x - center) / scale - err;
        const double nxt = total + adj;
        err = (nxt - total) - adj;
        total = nxt;
    }
    const double mean = total / static_cast<double>(vals.size());
    double sq_tot = 0, sq_err = 0;
    for (double x : vals) {
        const double d = (x - center) / scale - mean;
        const double adj = (d * d) - sq_err;
        const double nxt = sq_tot + adj;
        sq_err = (nxt - sq_tot) - adj;
        sq_tot = nxt;
    }
    const double nv = sq_tot / static_cast<double>(vals.size() - 1);
    return {(scale * scale) * nv, scale * std::sqrt(nv)};
}

struct PreResolvedCol {
    Chunks chunks{};
    std::vector<selection::Rows> rows;
    bool single_chunk = false;

    PreResolvedCol() = default;
    PreResolvedCol(ma_context* ctx, const ChunkedView& col) : chunks(chunks_of(col)) {
        rows.resize(chunks.count);
        if (col.schema->layout.kind != LayoutKind::Null) {
            for (size_t i = 0; i < chunks.count; ++i) {
                if (chunks.data[i]->length) rows[i] = rows_of(ctx, *chunks.data[i]);
            }
        }
        single_chunk = (chunks.count == 1);
    }

    const selection::Rows& locate(uint64_t r, uint64_t& local_row) const noexcept {
        if (single_chunk) {
            local_row = r;
            return rows[0];
        }
        const size_t ci = chunks.find(r);
        local_row = r - static_cast<uint64_t>(chunks.offsets[ci]);
        return rows[ci];
    }
};

struct PreResolvedLocatedCol {
    std::vector<Located> base_chunks;
    std::vector<uint64_t> ends;
    bool single_chunk = false;

    PreResolvedLocatedCol(ma_context* ctx, const ma::detail::Rows& r) {
        base_chunks.reserve(r.count);
        ends.reserve(r.count);
        for (size_t i = 0; i < r.count; ++i) {
            const auto& arr = *r.chunks[i];
            if (!arr.length) continue;
            Located loc;
            loc.array = &arr;
            loc.validity = (arr.null_count && !arr.buffers.empty() && arr.buffers[0])
                ? read(arr.buffers[0].get(), ctx).data
                : nullptr;
            if (arr.schema->layout.kind == LayoutKind::Binary) {
                loc.values = (arr.buffers.size() > 1 && arr.buffers[1]) ? read(arr.buffers[1].get(), ctx).data : nullptr;
                loc.data = (arr.buffers.size() > 2 && arr.buffers[2]) ? read(arr.buffers[2].get(), ctx).data : nullptr;
            } else if (arr.schema->layout.kind != LayoutKind::Null) {
                loc.values = (arr.buffers.size() > 1 && arr.buffers[1]) ? read(arr.buffers[1].get(), ctx).data : nullptr;
            }
            base_chunks.push_back(loc);
            ends.push_back(static_cast<uint64_t>(r.offsets[i] + arr.length));
        }
        single_chunk = (base_chunks.size() == 1);
    }

    Located at(uint64_t r) const noexcept {
        if (single_chunk) {
            Located out = base_chunks[0];
            out.row = r;
            return out;
        }
        const auto it = std::upper_bound(ends.begin(), ends.end(), r);
        const size_t idx = static_cast<size_t>(it - ends.begin());
        const uint64_t start = idx == 0 ? 0 : ends[idx - 1];
        Located out = base_chunks[idx];
        out.row = r - start;
        return out;
    }
};

uint64_t choose_min_groups_per_lane(uint64_t num_groups, uint64_t active_rows) noexcept {
    const uint64_t total_work = std::max(active_rows, num_groups);
    if (total_work < 16384 || num_groups < 64) return num_groups + 1;
    const uint64_t avg_rows = std::max<uint64_t>(1, total_work / num_groups);
    return std::max<uint64_t>(64, 16384 / avg_rows);
}

ColumnPtr eval_general_agg(ma_context* ctx, const TableView& source, const ma_agg_spec& spec,
                           const std::string& out_name, const ma_group_aggregate_options& opts,
                           uint64_t num_groups, const uint64_t* seg_offsets, const uint64_t* seg_positions,
                           bool on_gpu, const ma_buffer* gpu_seg_offsets = nullptr,
                           const ma_buffer* gpu_seg_positions = nullptr, uint64_t active_rows = 0,
                           gpu::GroupAggCache* gpu_cache = nullptr) {
    const Schema* col_sc = spec.column >= 0 ? source.columns[static_cast<size_t>(spec.column)].schema.get() : nullptr;
    auto out_sc = make_agg_schema(spec.op, col_sc, out_name);
    if (num_groups == 0) {
        return make_column(ctx, empty_array(ctx, out_sc));
    }

    const bool checked = opts.overflow_mode == MA_OVERFLOW_CHECKED;
    const bool skip_nan = opts.float_equivalence == MA_FLOAT_EQUIVALENCE_NUMERIC;

    if (on_gpu && gpu_seg_offsets) {
        const ChunkedView* col_ptr = spec.column >= 0 ? &source.columns[static_cast<size_t>(spec.column)] : nullptr;
        ColumnPtr gpu_col = gpu_cache
            ? gpu::eval_group_agg_gpu_cached(ctx, col_ptr, out_sc, spec.op, checked, skip_nan,
                                             static_cast<uint64_t>(source.rows), num_groups,
                                             gpu_seg_offsets, gpu_seg_positions, active_rows, *gpu_cache)
            : gpu::eval_group_agg_gpu(ctx, col_ptr, out_sc, spec.op, checked, skip_nan,
                                      static_cast<uint64_t>(source.rows), num_groups,
                                      gpu_seg_offsets, gpu_seg_positions, active_rows);
        if (gpu_col) return gpu_col;
    }

    if (spec.op == MA_AGG_COUNT_ALL) {
        const uint64_t bytes = cpu::multiply(num_groups, 8, "count output size overflow");
        auto res = reserve(ctx, padded_capacity(bytes, ctx));
        auto vals = allocate_reserved(ctx, res, bytes, Fill::unfilled);
        auto* dst = reinterpret_cast<int64_t*>(mutable_data(vals.get()));
        parallel::parallel_for(num_groups, 32768, [&](unsigned, uint64_t b, uint64_t e) {
            for (uint64_t g = b; g < e; ++g)
                dst[g] = static_cast<int64_t>(seg_offsets[g + 1] - seg_offsets[g]);
        });
        return make_column(ctx, result_array(ctx, out_sc, static_cast<int64_t>(num_groups), 0, nullptr, std::move(vals)));
    }

    const auto& col = source.columns[static_cast<size_t>(spec.column)];
    const uint64_t min_g = choose_min_groups_per_lane(num_groups, active_rows ? active_rows : seg_offsets[num_groups]);

    // FIRST / LAST / MIN / MAX via representative source row indices + take_rows!
    if (spec.op == MA_AGG_FIRST || spec.op == MA_AGG_LAST ||
        ((spec.op == MA_AGG_MIN || spec.op == MA_AGG_MAX) &&
         (!is_numeric_schema(*col_sc) || col_sc->dictionary))) {
        if (spec.op == MA_AGG_MIN || spec.op == MA_AGG_MAX) {
            ChunkedPtr decoded_holder;
            ChunkedView target_view = col;
            if (col.schema->dictionary) {
                ma_chunked_column* raw_dec = nullptr;
                check_status(ctx, ma_chunked_dictionary_decode(ctx, (*source.handles)[static_cast<size_t>(spec.column)].get(),
                                                               MA_EXECUTION_CPU, &raw_dec));
                decoded_holder.reset(raw_dec);
                target_view = chunked_data(decoded_holder.get(), ctx);
            }
            const Key k{ma::detail::rows_of(target_view), spec_of(*target_view.schema),
                        target_view.schema.get(), spec.op == MA_AGG_MAX, FloatMode::Order, nullptr};
            const auto cls = classes_for(MA_NULLS_AT_END);
            const PreResolvedLocatedCol loc_col(ctx, k.rows);
            auto row_better = [&](const Located& cand, uint64_t best_row) -> bool {
                const Located best = loc_col.at(best_row);
                if (k.spec.kind == Kind::Bytes) {
                    const View va = view_of(cand, cls), vb = view_of(best, cls);
                    const View& a = k.descending ? vb : va;
                    const View& b = k.descending ? va : vb;
                    const uint64_t common = std::min(a.length, b.length);
                    const int cmp = common ? std::memcmp(a.data, b.data, static_cast<size_t>(common)) : 0;
                    return cmp < 0 || (cmp == 0 && a.length < b.length);
                }
                const uint64_t rw = record_width(k);
                std::array<uint8_t, 64> ra{}, rb{};
                write_record(ra.data(), k, cand, cls);
                write_record(rb.data(), k, best, cls);
                for (uint64_t bi = rw; bi-- > 0;) {
                    if (ra[bi] != rb[bi]) return ra[bi] < rb[bi];
                }
                return false;
            };
            const uint64_t idx_bytes = cpu::multiply(num_groups, 8, "agg index size overflow");
            const uint64_t bmp_bytes = cpu::bitmap_bytes(num_groups);
            auto res = reserve(ctx, padded_capacity(idx_bytes, ctx) + padded_capacity(bmp_bytes, ctx));
            auto idx_buf = allocate_reserved(ctx, res, idx_bytes, Fill::unfilled);
            auto idx_val = allocate_reserved(ctx, res, bmp_bytes, Fill::zero);
            auto* pos_out = reinterpret_cast<int64_t*>(mutable_data(idx_buf.get()));
            auto* bit_out = mutable_data(idx_val.get());
            const bool tgt_flt = target_view.schema->format == "f" || target_view.schema->format == "g";
            std::array<uint64_t, parallel::max_lanes> lane_nulls{};
            parallel::parallel_ranges(num_groups, min_g, 64, [&](unsigned lane, uint64_t gb, uint64_t ge) {
                uint64_t local_nulls = 0;
                for (uint64_t g = gb; g < ge; ++g) {
                    bool found = false;
                    uint64_t winner = 0;
                    for (uint64_t p = seg_offsets[g]; p < seg_offsets[g + 1]; ++p) {
                        const uint64_t r = seg_positions ? seg_positions[p] : p;
                        const auto loc = loc_col.at(r);
                        if (loc.null()) continue;
                        if (tgt_flt) {
                            const double fv = read_numeric_as_f64({nullptr, loc.values, loc.data}, loc.row, *target_view.schema);
                            if (std::isnan(fv)) {
                                if (skip_nan) continue;
                                winner = r;
                                found = true;
                                break;
                            }
                        }
                        if (!found) {
                            winner = r;
                            found = true;
                        } else if (row_better(loc, winner)) {
                            winner = r;
                        }
                    }
                    if (found) {
                        pos_out[g] = static_cast<int64_t>(winner);
                        cpu::set_bit(bit_out, g);
                    } else {
                        pos_out[g] = -1;
                        ++local_nulls;
                    }
                }
                lane_nulls[lane] = local_nulls;
            });
            uint64_t nulls = 0;
            for (uint64_t n : lane_nulls) nulls += n;
            if (!nulls) idx_val.reset();
            Schema i64_sc;
            i64_sc.format = "l";
            i64_sc.layout = {LayoutKind::Fixed, 8};
            auto idx_arr = result_array(ctx, result_schema(i64_sc, ARROW_FLAG_NULLABLE),
                                        static_cast<int64_t>(num_groups), static_cast<int64_t>(nulls),
                                        std::move(idx_val), std::move(idx_buf));
            if (on_gpu && gpu_selectable(*col.schema)) {
                auto taken = gather_gpu_unchecked_or_take(ctx, {col}, static_cast<uint64_t>(source.rows), idx_arr, true);
                auto arr = std::make_shared<ArrayData>(*taken[0]);
                arr->schema = out_sc;
                return make_column(ctx, std::move(arr));
            }
            return make_column(ctx, take_rows(ctx, col, *idx_arr, out_sc, true));
        }

        // FIRST / LAST
        const PreResolvedCol pre_col(ctx, col);
        const uint64_t idx_bytes = cpu::multiply(num_groups, 8, "agg index size overflow");
        const uint64_t bmp_bytes = cpu::bitmap_bytes(num_groups);
        auto res = reserve(ctx, padded_capacity(idx_bytes, ctx) + padded_capacity(bmp_bytes, ctx));
        auto idx_buf = allocate_reserved(ctx, res, idx_bytes, Fill::unfilled);
        auto idx_val = allocate_reserved(ctx, res, bmp_bytes, Fill::zero);
        auto* pos_out = reinterpret_cast<int64_t*>(mutable_data(idx_buf.get()));
        auto* bit_out = mutable_data(idx_val.get());
        const bool is_flt = !col_sc->dictionary && (col_sc->format == "f" || col_sc->format == "g");
        std::array<uint64_t, parallel::max_lanes> lane_nulls{};
        parallel::parallel_ranges(num_groups, min_g, 64, [&](unsigned lane, uint64_t gb, uint64_t ge) {
            uint64_t local_nulls = 0;
            for (uint64_t g = gb; g < ge; ++g) {
                bool found = false;
                uint64_t winner = 0;
                if (col_sc->layout.kind != LayoutKind::Null) {
                    const uint64_t lo = seg_offsets[g], hi = seg_offsets[g + 1];
                    for (uint64_t step = 0; step < hi - lo; ++step) {
                        const uint64_t p = spec.op == MA_AGG_FIRST ? (lo + step) : (hi - 1 - step);
                        const uint64_t r = seg_positions ? seg_positions[p] : p;
                        uint64_t loc = 0;
                        const auto& rw = pre_col.locate(r, loc);
                        if (!rw.valid(loc)) continue;
                        if (skip_nan && is_flt && std::isnan(read_numeric_as_f64(rw, loc, *col_sc))) continue;
                        winner = r;
                        found = true;
                        break;
                    }
                }
                if (found) {
                    pos_out[g] = static_cast<int64_t>(winner);
                    cpu::set_bit(bit_out, g);
                } else {
                    pos_out[g] = -1;
                    ++local_nulls;
                }
            }
            lane_nulls[lane] = local_nulls;
        });
        uint64_t nulls = 0;
        for (uint64_t n : lane_nulls) nulls += n;
        if (!nulls) idx_val.reset();
        Schema i64_sc;
        i64_sc.format = "l";
        i64_sc.layout = {LayoutKind::Fixed, 8};
        auto idx_arr = result_array(ctx, result_schema(i64_sc, ARROW_FLAG_NULLABLE),
                                    static_cast<int64_t>(num_groups), static_cast<int64_t>(nulls),
                                    std::move(idx_val), std::move(idx_buf));
        if (on_gpu && gpu_selectable(*col.schema)) {
            auto taken = gather_gpu_unchecked_or_take(ctx, {col}, static_cast<uint64_t>(source.rows), idx_arr, true);
            auto arr = std::make_shared<ArrayData>(*taken[0]);
            arr->schema = out_sc;
            return make_column(ctx, std::move(arr));
        }
        return make_column(ctx, take_rows(ctx, col, *idx_arr, out_sc, true));
    }

    const PreResolvedCol pre_col(ctx, col);

    if (spec.op == MA_AGG_COUNT_VALID) {
        const uint64_t bytes = cpu::multiply(num_groups, 8, "count output size overflow");
        auto res = reserve(ctx, padded_capacity(bytes, ctx));
        auto vals = allocate_reserved(ctx, res, bytes, Fill::unfilled);
        auto* dst = reinterpret_cast<int64_t*>(mutable_data(vals.get()));
        const bool is_flt = !col_sc->dictionary && (col_sc->format == "f" || col_sc->format == "g");
        parallel::parallel_ranges(num_groups, min_g, 64, [&](unsigned, uint64_t gb, uint64_t ge) {
            for (uint64_t g = gb; g < ge; ++g) {
                int64_t cnt = 0;
                if (col_sc->layout.kind != LayoutKind::Null) {
                    for (uint64_t p = seg_offsets[g]; p < seg_offsets[g + 1]; ++p) {
                        const uint64_t r = seg_positions ? seg_positions[p] : p;
                        uint64_t loc = 0;
                        const auto& rw = pre_col.locate(r, loc);
                        if (!rw.valid(loc)) continue;
                        if (skip_nan && is_flt && std::isnan(read_numeric_as_f64(rw, loc, *col_sc))) continue;
                        ++cnt;
                    }
                }
                dst[g] = cnt;
            }
        });
        return make_column(ctx, result_array(ctx, out_sc, static_cast<int64_t>(num_groups), 0, nullptr, std::move(vals)));
    }

    if (is_binary_agg(spec.op)) {
        const auto& col_y = source.columns[static_cast<size_t>(spec.aux_column)];
        const Schema& y_sc = *col_y.schema;
        const PreResolvedCol pre_y(ctx, col_y);
        const uint64_t bytes = cpu::multiply(num_groups, 8, "agg output size overflow");
        const uint64_t bmp = cpu::bitmap_bytes(num_groups);
        auto res = reserve(ctx, padded_capacity(bytes, ctx) + padded_capacity(bmp, ctx));
        auto vals = allocate_reserved(ctx, res, bytes, Fill::unfilled);
        auto val_bits = allocate_reserved(ctx, res, bmp, Fill::zero);
        auto* dst = reinterpret_cast<double*>(mutable_data(vals.get()));
        auto* bits = mutable_data(val_bits.get());
        const bool both_i32 = col_sc->format == "i" && y_sc.format == "i" &&
                              static_cast<uint64_t>(source.rows) <= UINT32_MAX;
        std::array<uint64_t, parallel::max_lanes> lane_nulls{};
        parallel::parallel_ranges(num_groups, min_g, 64, [&](unsigned lane, uint64_t gb, uint64_t ge) {
            std::vector<double> pair_x, pair_y;
            uint64_t local_nulls = 0;
            for (uint64_t g = gb; g < ge; ++g) {
                std::optional<double> ans;
                if (both_i32) {
                    IntegerMoments mom;
                    for (uint64_t p = seg_offsets[g]; p < seg_offsets[g + 1]; ++p) {
                        const uint64_t r = seg_positions ? seg_positions[p] : p;
                        uint64_t lx = 0, ly = 0;
                        const auto& rx = pre_col.locate(r, lx);
                        const auto& ry = pre_y.locate(r, ly);
                        if (!rx.valid(lx) || !ry.valid(ly)) continue;
                        int32_t vx, vy;
                        std::memcpy(&vx, rx.values + lx * 4, 4);
                        std::memcpy(&vy, ry.values + ly * 4, 4);
                        mom.add(vx, vy);
                    }
                    ans = mom.evaluate(spec.op);
                } else {
                    pair_x.clear();
                    pair_y.clear();
                    for (uint64_t p = seg_offsets[g]; p < seg_offsets[g + 1]; ++p) {
                        const uint64_t r = seg_positions ? seg_positions[p] : p;
                        uint64_t lx = 0, ly = 0;
                        const auto& rx = pre_col.locate(r, lx);
                        const auto& ry = pre_y.locate(r, ly);
                        if (!rx.valid(lx) || !ry.valid(ly)) continue;
                        const double vx = read_numeric_as_f64(rx, lx, *col_sc);
                        const double vy = read_numeric_as_f64(ry, ly, y_sc);
                        if (skip_nan && (std::isnan(vx) || std::isnan(vy))) continue;
                        pair_x.push_back(vx);
                        pair_y.push_back(vy);
                    }
                    ans = evaluate_float_bivariate(pair_x, pair_y, spec.op);
                }
                if (ans.has_value()) {
                    dst[g] = *ans;
                    cpu::set_bit(bits, g);
                } else {
                    dst[g] = 0.;
                    ++local_nulls;
                }
            }
            lane_nulls[lane] = local_nulls;
        });
        uint64_t nulls = 0;
        for (uint64_t n : lane_nulls) nulls += n;
        if (!nulls) val_bits.reset();
        return make_column(ctx, result_array(ctx, out_sc, static_cast<int64_t>(num_groups),
                                             static_cast<int64_t>(nulls), std::move(val_bits), std::move(vals)));
    }

    // Numeric SUM, MIN, MAX, MEAN, VAR_SAMP, STD_SAMP, MEDIAN
    const uint64_t out_w = out_sc->layout.byte_width;
    const uint64_t bytes = cpu::multiply(num_groups, out_w, "agg output size overflow");
    const bool may_null = (out_sc->flags & ARROW_FLAG_NULLABLE) != 0;
    const uint64_t bmp = may_null ? cpu::bitmap_bytes(num_groups) : 0;
    auto res = reserve(ctx, padded_capacity(bytes, ctx) + (bmp ? padded_capacity(bmp, ctx) : 0));
    auto vals = allocate_reserved(ctx, res, bytes, Fill::zero);
    auto val_bits = bmp ? allocate_reserved(ctx, res, bmp, Fill::zero) : nullptr;
    auto* dst = mutable_data(vals.get());
    auto* bits = val_bits ? mutable_data(val_bits.get()) : nullptr;

    const bool is_flt_in = col_sc->format == "f" || col_sc->format == "g";
    std::array<uint64_t, parallel::max_lanes> lane_nulls{};
    parallel::EarliestError earliest_err;

    parallel::parallel_ranges(num_groups, min_g, 64, [&](unsigned lane, uint64_t gb, uint64_t ge) {
        std::vector<double> scratch_f64;
        std::vector<float> scratch_f32;
        uint64_t local_nulls = 0;

        for (uint64_t g = gb; g < ge; ++g) {
            if (earliest_err.min_key() <= g) break;

            if (spec.op == MA_AGG_SUM) {
                if (out_sc->format == "f") {
                    scratch_f32.clear();
                    for (uint64_t p = seg_offsets[g]; p < seg_offsets[g + 1]; ++p) {
                        const uint64_t r = seg_positions ? seg_positions[p] : p;
                        uint64_t loc = 0;
                        const auto& rw = pre_col.locate(r, loc);
                        if (!rw.valid(loc)) continue;
                        float fv;
                        std::memcpy(&fv, rw.values + loc * 4, 4);
                        if (skip_nan && std::isnan(fv)) continue;
                        scratch_f32.push_back(fv);
                    }
                    const float ans = tree_float_sum(scratch_f32);
                    std::memcpy(dst + g * 4, &ans, 4);
                } else if (out_sc->format == "g") {
                    scratch_f64.clear();
                    for (uint64_t p = seg_offsets[g]; p < seg_offsets[g + 1]; ++p) {
                        const uint64_t r = seg_positions ? seg_positions[p] : p;
                        uint64_t loc = 0;
                        const auto& rw = pre_col.locate(r, loc);
                        if (!rw.valid(loc)) continue;
                        double dv;
                        std::memcpy(&dv, rw.values + loc * 8, 8);
                        if (skip_nan && std::isnan(dv)) continue;
                        scratch_f64.push_back(dv);
                    }
                    const double ans = tree_float_sum(scratch_f64);
                    std::memcpy(dst + g * 8, &ans, 8);
                } else if (out_sc->format == "L") {
                    unsigned __int128 acc = 0;
                    uint64_t wrap_acc = 0;
                    for (uint64_t p = seg_offsets[g]; p < seg_offsets[g + 1]; ++p) {
                        const uint64_t r = seg_positions ? seg_positions[p] : p;
                        uint64_t loc = 0;
                        const auto& rw = pre_col.locate(r, loc);
                        if (!rw.valid(loc)) continue;
                        const uint64_t uv = read_unsigned_u64(rw, loc, *col_sc);
                        acc += uv;
                        wrap_acc += uv;
                    }
                    if (checked && acc > UINT64_MAX) {
                        earliest_err.record(g, MA_EOVERFLOW, "uint64 grouped sum overflow");
                        break;
                    }
                    const uint64_t ans = checked ? static_cast<uint64_t>(acc) : wrap_acc;
                    std::memcpy(dst + g * 8, &ans, 8);
                } else {
                    __int128 acc = 0;
                    uint64_t wrap_acc = 0;
                    for (uint64_t p = seg_offsets[g]; p < seg_offsets[g + 1]; ++p) {
                        const uint64_t r = seg_positions ? seg_positions[p] : p;
                        uint64_t loc = 0;
                        const auto& rw = pre_col.locate(r, loc);
                        if (!rw.valid(loc)) continue;
                        const int64_t sv = read_signed_i64(rw, loc, *col_sc);
                        acc += sv;
                        wrap_acc += static_cast<uint64_t>(sv);
                    }
                    if (checked && (acc < INT64_MIN || acc > INT64_MAX)) {
                        earliest_err.record(g, MA_EOVERFLOW, "int64 grouped sum overflow");
                        break;
                    }
                    const uint64_t ans = checked ? static_cast<uint64_t>(static_cast<int64_t>(acc)) : wrap_acc;
                    std::memcpy(dst + g * 8, &ans, 8);
                }
                continue;
            }

            if (spec.op == MA_AGG_MIN || spec.op == MA_AGG_MAX) {
                const bool want_max = spec.op == MA_AGG_MAX;
                bool has = false;
                if (is_flt_in) {
                    double best = 0;
                    for (uint64_t p = seg_offsets[g]; p < seg_offsets[g + 1]; ++p) {
                        const uint64_t r = seg_positions ? seg_positions[p] : p;
                        uint64_t loc = 0;
                        const auto& rw = pre_col.locate(r, loc);
                        if (!rw.valid(loc)) continue;
                        const double v = read_numeric_as_f64(rw, loc, *col_sc);
                        if (skip_nan && std::isnan(v)) continue;
                        if (!has) { best = v; has = true; }
                        else if (std::isnan(best)) { /* NaN stays max/min under BITWISE */ }
                        else if (std::isnan(v)) { best = quiet_nan; }
                        else if (want_max ? (v > best || (v == 0 && best == 0 && !std::signbit(v) && std::signbit(best)))
                                          : (v < best || (v == 0 && best == 0 && std::signbit(v) && !std::signbit(best)))) {
                            best = v;
                        }
                    }
                    if (has) {
                        cpu::set_bit(bits, g);
                        if (out_sc->format == "f") {
                            const float fv = std::isnan(best)
                                ? std::bit_cast<float>(uint32_t{0x7fc00000u})
                                : static_cast<float>(best);
                            std::memcpy(dst + g * 4, &fv, 4);
                        } else {
                            const double dv = std::isnan(best) ? quiet_nan : best;
                            std::memcpy(dst + g * 8, &dv, 8);
                        }
                    } else {
                        ++local_nulls;
                    }
                } else if (is_unsigned_int_schema(*col_sc)) {
                    uint64_t best = 0;
                    for (uint64_t p = seg_offsets[g]; p < seg_offsets[g + 1]; ++p) {
                        const uint64_t r = seg_positions ? seg_positions[p] : p;
                        uint64_t loc = 0;
                        const auto& rw = pre_col.locate(r, loc);
                        if (!rw.valid(loc)) continue;
                        const uint64_t v = read_unsigned_u64(rw, loc, *col_sc);
                        if (!has || (want_max ? v > best : v < best)) { best = v; has = true; }
                    }
                    if (has) {
                        cpu::set_bit(bits, g);
                        std::memcpy(dst + g * out_w, &best, out_w);
                    } else {
                        ++local_nulls;
                    }
                } else {
                    int64_t best = 0;
                    for (uint64_t p = seg_offsets[g]; p < seg_offsets[g + 1]; ++p) {
                        const uint64_t r = seg_positions ? seg_positions[p] : p;
                        uint64_t loc = 0;
                        const auto& rw = pre_col.locate(r, loc);
                        if (!rw.valid(loc)) continue;
                        const int64_t v = read_signed_i64(rw, loc, *col_sc);
                        if (!has || (want_max ? v > best : v < best)) { best = v; has = true; }
                    }
                    if (has) {
                        cpu::set_bit(bits, g);
                        std::memcpy(dst + g * out_w, &best, out_w);
                    } else {
                        ++local_nulls;
                    }
                }
                continue;
            }

            // MEAN, VAR_SAMP, STD_SAMP, MEDIAN
            scratch_f64.clear();
            for (uint64_t p = seg_offsets[g]; p < seg_offsets[g + 1]; ++p) {
                const uint64_t r = seg_positions ? seg_positions[p] : p;
                uint64_t loc = 0;
                const auto& rw = pre_col.locate(r, loc);
                if (!rw.valid(loc)) continue;
                const double v = read_numeric_as_f64(rw, loc, *col_sc);
                if (skip_nan && std::isnan(v)) continue;
                scratch_f64.push_back(v);
            }
            const size_t req = (spec.op == MA_AGG_VAR_SAMP || spec.op == MA_AGG_STD_SAMP) ? 2 : 1;
            if (scratch_f64.size() < req) {
                ++local_nulls;
                continue;
            }
            cpu::set_bit(bits, g);
            double ans = 0.;
            if (spec.op == MA_AGG_MEAN) {
                ans = tree_float_sum(scratch_f64) / static_cast<double>(scratch_f64.size());
                if (std::isnan(ans)) ans = quiet_nan;
            } else if (spec.op == MA_AGG_MEDIAN) {
                ans = median_vec(scratch_f64);
            } else {
                const auto [vr, sd] = sample_var_sd(scratch_f64);
                ans = spec.op == MA_AGG_VAR_SAMP ? vr : sd;
            }
            std::memcpy(dst + g * 8, &ans, 8);
        }

        lane_nulls[lane] = local_nulls;
    });

    earliest_err.rethrow();

    uint64_t nulls = 0;
    for (uint64_t n : lane_nulls) nulls += n;
    if (may_null && !nulls) val_bits.reset();
    return make_column(ctx, result_array(ctx, out_sc, static_cast<int64_t>(num_groups),
                                         static_cast<int64_t>(nulls), std::move(val_bits), std::move(vals)));
}

enum class FastAggKind : uint8_t {
    CountAll,
    CountValid,
    SumSigned,
    SumUnsigned,
    MeanExactInt,
    MinSigned,
    MaxSigned,
    MinUnsigned,
    MaxUnsigned,
    MinFloat,
    MaxFloat,
};

struct FastAggDesc {
    FastAggKind kind = FastAggKind::CountAll;
    int32_t pre_idx = -1;
    const Schema* col_sc = nullptr;
    std::shared_ptr<Schema> out_sc;
    bool is_null_col = false;
    bool is_flt_col = false;
};

struct FastAggSlot {
    union {
        __int128 i128;
        unsigned __int128 u128;
        int64_t i64;
        uint64_t u64;
        double f64;
    } val;
    uint32_t valid_cnt;
};

inline void init_fast_agg_slots(FastAggSlot* dst, size_t num_aggs) noexcept {
    if (num_aggs) std::memset(dst, 0, num_aggs * sizeof(FastAggSlot));
}

inline void update_fast_float_extrema(bool want_max, FastAggSlot& sl, double v) noexcept {
    if (sl.valid_cnt == 0) {
        sl.val.f64 = v;
        sl.valid_cnt = 1;
        return;
    }
    double best = sl.val.f64;
    if (std::isnan(best)) {
        // NaN stays extrema under BITWISE float equivalence.
    } else if (std::isnan(v)) {
        sl.val.f64 = quiet_nan;
    } else if (want_max ? (v > best || (v == 0 && best == 0 && !std::signbit(v) && std::signbit(best)))
                        : (v < best || (v == 0 && best == 0 && std::signbit(v) && !std::signbit(best)))) {
        sl.val.f64 = v;
    }
}

std::optional<TablePtr> try_cpu_fast_single_key_group(
    ma_context* ctx,
    const TableView& source,
    size_t key_col_idx,
    const std::vector<ma_agg_spec>& checked_aggs,
    const char* const* agg_names,
    const ma_group_aggregate_options& opts) {
    const uint64_t rows = static_cast<uint64_t>(source.rows);
    if (opts.max_cardinality != 0 || rows < 4096 || rows >= UINT32_MAX || checked_aggs.size() > 16) {
        return std::nullopt;
    }
    const auto& kcol = source.columns[key_col_idx];
    const Schema& ksc = *kcol.schema;
    if (!is_signed_int_schema(ksc) && !is_unsigned_int_schema(ksc)) {
        return std::nullopt;
    }

    const size_t num_aggs = checked_aggs.size();
    std::array<FastAggDesc, 16> descs{};
    std::vector<int64_t> unique_src_cols;
    unique_src_cols.reserve(num_aggs);

    for (size_t j = 0; j < num_aggs; ++j) {
        const auto& sp = checked_aggs[j];
        auto& d = descs[j];
        if (sp.op == MA_AGG_COUNT_ALL) {
            d.kind = FastAggKind::CountAll;
            d.out_sc = make_agg_schema(sp.op, nullptr, agg_names[j]);
            continue;
        }
        if (sp.column < 0 || is_binary_agg(sp.op)) return std::nullopt;
        const auto& vc = source.columns[static_cast<size_t>(sp.column)];
        const Schema* csc = vc.schema.get();
        if (csc->dictionary || extension(*csc)) return std::nullopt;
        d.col_sc = csc;
        d.out_sc = make_agg_schema(sp.op, csc, agg_names[j]);
        d.is_null_col = (csc->layout.kind == LayoutKind::Null);
        d.is_flt_col = (csc->format == "f" || csc->format == "g");

        switch (sp.op) {
        case MA_AGG_COUNT_VALID:
            if (csc->layout.kind != LayoutKind::Null &&
                csc->layout.kind != LayoutKind::Fixed &&
                csc->layout.kind != LayoutKind::Boolean &&
                csc->layout.kind != LayoutKind::Binary) {
                return std::nullopt;
            }
            d.kind = FastAggKind::CountValid;
            break;
        case MA_AGG_SUM:
            if (is_unsigned_int_schema(*csc)) d.kind = FastAggKind::SumUnsigned;
            else if (is_signed_int_schema(*csc) || is_bool_schema(*csc)) d.kind = FastAggKind::SumSigned;
            else return std::nullopt;
            break;
        case MA_AGG_MEAN:
            if (rows <= (1ULL << 21) &&
                (is_bool_schema(*csc) ||
                 ((is_signed_int_schema(*csc) || is_unsigned_int_schema(*csc)) && csc->layout.byte_width <= 4))) {
                d.kind = FastAggKind::MeanExactInt;
            } else {
                return std::nullopt;
            }
            break;
        case MA_AGG_MIN:
        case MA_AGG_MAX: {
            if (!is_numeric_schema(*csc)) return std::nullopt;
            const bool want_max = (sp.op == MA_AGG_MAX);
            if (d.is_flt_col) d.kind = want_max ? FastAggKind::MaxFloat : FastAggKind::MinFloat;
            else if (is_unsigned_int_schema(*csc)) d.kind = want_max ? FastAggKind::MaxUnsigned : FastAggKind::MinUnsigned;
            else d.kind = want_max ? FastAggKind::MaxSigned : FastAggKind::MinSigned;
            break;
        }
        default:
            return std::nullopt;
        }

        if (!d.is_null_col) {
            auto it = std::find(unique_src_cols.begin(), unique_src_cols.end(), sp.column);
            if (it == unique_src_cols.end()) {
                d.pre_idx = static_cast<int32_t>(unique_src_cols.size());
                unique_src_cols.push_back(sp.column);
            } else {
                d.pre_idx = static_cast<int32_t>(it - unique_src_cols.begin());
            }
        }
    }

    try {
        const PreResolvedCol pre_key(ctx, kcol);
        std::vector<PreResolvedCol> pre_aggs;
        pre_aggs.reserve(unique_src_cols.size());
        for (int64_t col_i : unique_src_cols) {
            pre_aggs.emplace_back(ctx, source.columns[static_cast<size_t>(col_i)]);
        }

        const bool drop_null_keys = (opts.flags & MA_GROUP_DROP_NULL_KEYS) != 0;
        const bool checked = (opts.overflow_mode == MA_OVERFLOW_CHECKED);
        const bool skip_nan = (opts.float_equivalence == MA_FLOAT_EQUIVALENCE_NUMERIC);
        const bool key_signed = is_signed_int_schema(ksc);
        const uint64_t kw = ksc.layout.byte_width;
        const size_t num_ucols = pre_aggs.size();

        struct KeyScan {
            int64_t min_s = INT64_MAX;
            int64_t max_s = INT64_MIN;
            uint64_t min_u = UINT64_MAX;
            uint64_t max_u = 0;
            bool any_valid = false;
            bool any_null = false;
        };
        std::array<KeyScan, parallel::max_lanes> lane_ks{};
        const unsigned scan_lanes = parallel::parallel_for(rows, 32768, [&](unsigned lane, uint64_t rb, uint64_t re) {
            KeyScan ks;
            uint64_t r = rb;
            while (r < re) {
                const size_t ci = pre_key.single_chunk ? 0 : pre_key.chunks.find(r);
                const uint64_t ch_start = static_cast<uint64_t>(pre_key.chunks.offsets[ci]);
                const uint64_t ch_end = static_cast<uint64_t>(pre_key.chunks.offsets[ci + 1]);
                const uint64_t seg_end = std::min(re, ch_end);
                const uint64_t lb = r - ch_start;
                const uint64_t le = seg_end - ch_start;
                const auto& rw = pre_key.rows[ci];
                if (!rw.validity) {
                    if (lb < le) ks.any_valid = true;
                    if (key_signed) {
                        for (uint64_t i = lb; i < le; ++i) {
                            const int64_t v = signed_value(rw.values + i * kw, kw);
                            if (v < ks.min_s) ks.min_s = v;
                            if (v > ks.max_s) ks.max_s = v;
                        }
                    } else {
                        for (uint64_t i = lb; i < le; ++i) {
                            uint64_t v = 0;
                            std::memcpy(&v, rw.values + i * kw, kw);
                            if (v < ks.min_u) ks.min_u = v;
                            if (v > ks.max_u) ks.max_u = v;
                        }
                    }
                } else {
                    for (uint64_t i = lb; i < le; ++i) {
                        if (!rw.valid(i)) {
                            ks.any_null = true;
                            continue;
                        }
                        ks.any_valid = true;
                        if (key_signed) {
                            const int64_t v = signed_value(rw.values + i * kw, kw);
                            if (v < ks.min_s) ks.min_s = v;
                            if (v > ks.max_s) ks.max_s = v;
                        } else {
                            uint64_t v = 0;
                            std::memcpy(&v, rw.values + i * kw, kw);
                            if (v < ks.min_u) ks.min_u = v;
                            if (v > ks.max_u) ks.max_u = v;
                        }
                    }
                }
                r = seg_end;
            }
            lane_ks[lane] = ks;
        });

        KeyScan ks_all;
        for (unsigned l = 0; l < scan_lanes; ++l) {
            const auto& ks = lane_ks[l];
            if (ks.any_valid) {
                ks_all.any_valid = true;
                if (ks.min_s < ks_all.min_s) ks_all.min_s = ks.min_s;
                if (ks.max_s > ks_all.max_s) ks_all.max_s = ks.max_s;
                if (ks.min_u < ks_all.min_u) ks_all.min_u = ks.min_u;
                if (ks.max_u > ks_all.max_u) ks_all.max_u = ks.max_u;
            }
            if (ks.any_null) ks_all.any_null = true;
        }

        if (!ks_all.any_valid && (drop_null_keys || !ks_all.any_null)) {
            std::vector<ColumnPtr> empty_cols;
            empty_cols.reserve(1 + num_aggs);
            empty_cols.push_back(make_column(ctx, empty_array(ctx, kcol.schema)));
            for (size_t j = 0; j < num_aggs; ++j) {
                empty_cols.push_back(make_column(ctx, empty_array(ctx, descs[j].out_sc)));
            }
            return finish_output_table(ctx, source, std::move(empty_cols), 0);
        }

        auto accumulate_row = [&](FastAggSlot* row_slots, uint64_t r) noexcept {
            std::array<const selection::Rows*, 16> cur_rw{};
            std::array<uint64_t, 16> cur_loc{};
            std::array<bool, 16> cur_valid{};
            for (size_t u = 0; u < num_ucols; ++u) {
                uint64_t loc = 0;
                const auto& rw = pre_aggs[u].locate(r, loc);
                cur_rw[u] = &rw;
                cur_loc[u] = loc;
                cur_valid[u] = rw.valid(loc);
            }
            for (size_t j = 0; j < num_aggs; ++j) {
                const auto& d = descs[j];
                if (d.kind == FastAggKind::CountAll || d.is_null_col) continue;
                const size_t u = static_cast<size_t>(d.pre_idx);
                if (!cur_valid[u]) continue;
                const auto& rw = *cur_rw[u];
                const uint64_t loc = cur_loc[u];
                FastAggSlot& sl = row_slots[j];
                switch (d.kind) {
                case FastAggKind::CountValid:
                    if (skip_nan && d.is_flt_col && std::isnan(read_numeric_as_f64(rw, loc, *d.col_sc))) break;
                    ++sl.valid_cnt;
                    break;
                case FastAggKind::SumSigned:
                    sl.val.i128 += read_signed_i64(rw, loc, *d.col_sc);
                    break;
                case FastAggKind::SumUnsigned:
                    sl.val.u128 += read_unsigned_u64(rw, loc, *d.col_sc);
                    break;
                case FastAggKind::MeanExactInt:
                    sl.val.i64 += is_unsigned_int_schema(*d.col_sc)
                        ? static_cast<int64_t>(read_unsigned_u64(rw, loc, *d.col_sc))
                        : read_signed_i64(rw, loc, *d.col_sc);
                    ++sl.valid_cnt;
                    break;
                case FastAggKind::MinSigned:
                case FastAggKind::MaxSigned: {
                    const int64_t v = read_signed_i64(rw, loc, *d.col_sc);
                    if (sl.valid_cnt == 0 || (d.kind == FastAggKind::MaxSigned ? v > sl.val.i64 : v < sl.val.i64)) {
                        sl.val.i64 = v;
                        sl.valid_cnt = 1;
                    }
                    break;
                }
                case FastAggKind::MinUnsigned:
                case FastAggKind::MaxUnsigned: {
                    const uint64_t v = read_unsigned_u64(rw, loc, *d.col_sc);
                    if (sl.valid_cnt == 0 || (d.kind == FastAggKind::MaxUnsigned ? v > sl.val.u64 : v < sl.val.u64)) {
                        sl.val.u64 = v;
                        sl.valid_cnt = 1;
                    }
                    break;
                }
                case FastAggKind::MinFloat:
                case FastAggKind::MaxFloat: {
                    const double v = read_numeric_as_f64(rw, loc, *d.col_sc);
                    if (skip_nan && std::isnan(v)) break;
                    update_fast_float_extrema(d.kind == FastAggKind::MaxFloat, sl, v);
                    break;
                }
                case FastAggKind::CountAll:
                    break;
                }
            }
        };

        struct GroupMeta {
            uint64_t raw_key = 0;
            uint32_t first_row = UINT32_MAX;
            uint32_t row_count = 0;
            bool is_null = false;
        };

        const uint64_t base_u64 = ks_all.any_valid
            ? (key_signed ? static_cast<uint64_t>(ks_all.min_s) : ks_all.min_u)
            : 0;
        const uint64_t span_u64 = ks_all.any_valid
            ? (key_signed ? (static_cast<uint64_t>(ks_all.max_s) - static_cast<uint64_t>(ks_all.min_s))
                          : (ks_all.max_u - ks_all.min_u))
            : 0;
        const bool dense_range = !ks_all.any_valid || span_u64 < 65536;
        const uint64_t num_key_slots = ks_all.any_valid ? (span_u64 + 1) : 0;
        const bool track_null = !drop_null_keys && ks_all.any_null;
        const uint64_t total_dense_slots = dense_range ? (num_key_slots + (track_null ? 1 : 0)) : 0;

        uint32_t num_groups = 0;
        std::optional<UninitializedScratch<GroupMeta>> groups_buf;
        std::optional<UninitializedScratch<FastAggSlot>> aggs_buf;
        std::optional<UninitializedScratch<uint32_t>> perm_buf;

        const unsigned par_lanes = parallel::choose_lanes(rows, 16384);
        const bool use_parallel_dense = dense_range && par_lanes > 1 && rows >= 65536 &&
            total_dense_slots > 0 &&
            total_dense_slots * std::max<size_t>(1, num_aggs) <= 16384;

        if (use_parallel_dense) {
            struct LaneDenseMeta {
                uint32_t first_row;
                uint32_t row_count;
            };
            const uint64_t total_lane_slots = static_cast<uint64_t>(par_lanes) * total_dense_slots;
            UninitializedScratch<LaneDenseMeta> lane_meta(ctx, total_lane_slots);
            UninitializedScratch<FastAggSlot> lane_aggs(ctx, total_lane_slots * num_aggs);
            const uint64_t stripe = (rows + par_lanes - 1) / par_lanes;

            parallel::run_lanes(par_lanes, [&](unsigned lane) {
                const uint64_t rb = std::min<uint64_t>(rows, static_cast<uint64_t>(lane) * stripe);
                const uint64_t re = std::min<uint64_t>(rows, rb + stripe);
                LaneDenseMeta* my_meta = lane_meta.data() + static_cast<uint64_t>(lane) * total_dense_slots;
                FastAggSlot* my_aggs = num_aggs
                    ? (lane_aggs.data() + static_cast<uint64_t>(lane) * total_dense_slots * num_aggs)
                    : nullptr;
                for (uint64_t s = 0; s < total_dense_slots; ++s) {
                    my_meta[s] = {UINT32_MAX, 0};
                }
                if (num_aggs) {
                    std::memset(my_aggs, 0, static_cast<size_t>(total_dense_slots * num_aggs * sizeof(FastAggSlot)));
                }
                for (uint64_t r = rb; r < re; ++r) {
                    uint64_t kloc = 0;
                    const auto& krw = pre_key.locate(r, kloc);
                    uint64_t s = 0;
                    if (!krw.valid(kloc)) {
                        if (drop_null_keys) continue;
                        s = num_key_slots;
                    } else {
                        uint64_t kv = 0;
                        if (key_signed) kv = static_cast<uint64_t>(signed_value(krw.values + kloc * kw, kw));
                        else std::memcpy(&kv, krw.values + kloc * kw, kw);
                        s = kv - base_u64;
                    }
                    auto& m = my_meta[s];
                    if (m.row_count == 0) m.first_row = static_cast<uint32_t>(r);
                    ++m.row_count;
                    if (num_aggs) accumulate_row(my_aggs + s * num_aggs, r);
                }
            });

            uint32_t obs = 0;
            for (uint64_t s = 0; s < total_dense_slots; ++s) {
                for (unsigned l = 0; l < par_lanes; ++l) {
                    if (lane_meta[static_cast<uint64_t>(l) * total_dense_slots + s].row_count != 0) {
                        ++obs;
                        break;
                    }
                }
            }
            num_groups = obs;
            groups_buf.emplace(ctx, num_groups);
            if (num_aggs) aggs_buf.emplace(ctx, static_cast<uint64_t>(num_groups) * num_aggs);
            perm_buf.emplace(ctx, num_groups);

            uint32_t gid = 0;
            for (uint64_t s = 0; s < total_dense_slots; ++s) {
                uint32_t f_row = UINT32_MAX;
                uint32_t r_cnt = 0;
                for (unsigned l = 0; l < par_lanes; ++l) {
                    const auto& lm = lane_meta[static_cast<uint64_t>(l) * total_dense_slots + s];
                    if (lm.row_count != 0) {
                        if (lm.first_row < f_row) f_row = lm.first_row;
                        r_cnt += lm.row_count;
                    }
                }
                if (r_cnt == 0) continue;
                const bool is_null_slot = (s == num_key_slots);
                (*groups_buf)[gid] = {is_null_slot ? 0ULL : (base_u64 + s), f_row, r_cnt, is_null_slot};
                (*perm_buf)[gid] = gid;
                if (num_aggs) {
                    FastAggSlot* dst_aggs = aggs_buf->data() + static_cast<uint64_t>(gid) * num_aggs;
                    init_fast_agg_slots(dst_aggs, num_aggs);
                    for (unsigned l = 0; l < par_lanes; ++l) {
                        if (lane_meta[static_cast<uint64_t>(l) * total_dense_slots + s].row_count == 0) continue;
                        const FastAggSlot* src_aggs =
                            lane_aggs.data() + (static_cast<uint64_t>(l) * total_dense_slots + s) * num_aggs;
                        for (size_t j = 0; j < num_aggs; ++j) {
                            const auto kind = descs[j].kind;
                            const FastAggSlot& ss = src_aggs[j];
                            FastAggSlot& ds = dst_aggs[j];
                            switch (kind) {
                            case FastAggKind::CountValid:
                                ds.valid_cnt += ss.valid_cnt;
                                break;
                            case FastAggKind::SumSigned:
                                ds.val.i128 += ss.val.i128;
                                break;
                            case FastAggKind::SumUnsigned:
                                ds.val.u128 += ss.val.u128;
                                break;
                            case FastAggKind::MeanExactInt:
                                ds.val.i64 += ss.val.i64;
                                ds.valid_cnt += ss.valid_cnt;
                                break;
                            case FastAggKind::MinSigned:
                            case FastAggKind::MaxSigned:
                                if (ss.valid_cnt != 0 &&
                                    (ds.valid_cnt == 0 || (kind == FastAggKind::MaxSigned ? ss.val.i64 > ds.val.i64
                                                                                          : ss.val.i64 < ds.val.i64))) {
                                    ds.val.i64 = ss.val.i64;
                                    ds.valid_cnt = 1;
                                }
                                break;
                            case FastAggKind::MinUnsigned:
                            case FastAggKind::MaxUnsigned:
                                if (ss.valid_cnt != 0 &&
                                    (ds.valid_cnt == 0 || (kind == FastAggKind::MaxUnsigned ? ss.val.u64 > ds.val.u64
                                                                                            : ss.val.u64 < ds.val.u64))) {
                                    ds.val.u64 = ss.val.u64;
                                    ds.valid_cnt = 1;
                                }
                                break;
                            case FastAggKind::MinFloat:
                            case FastAggKind::MaxFloat:
                                if (ss.valid_cnt != 0) {
                                    update_fast_float_extrema(kind == FastAggKind::MaxFloat, ds, ss.val.f64);
                                }
                                break;
                            case FastAggKind::CountAll:
                                break;
                            }
                        }
                    }
                }
                ++gid;
            }
            // Note: s = 0 .. total_dense_slots - 1 is already in SORTED order (null_slot at end).
            if (opts.order == MA_FACTORIZE_FIRST && num_groups > 1) {
                std::sort(perm_buf->data(), perm_buf->data() + num_groups, [&](uint32_t a, uint32_t b) {
                    return (*groups_buf)[a].first_row < (*groups_buf)[b].first_row;
                });
            }
        } else {
            uint64_t group_cap = dense_range ? std::min<uint64_t>(total_dense_slots, 1024) : 1024;
            if (group_cap == 0) group_cap = 16;
            groups_buf.emplace(ctx, group_cap);
            if (num_aggs) aggs_buf.emplace(ctx, group_cap * num_aggs);

            auto ensure_group_cap = [&](uint32_t next_gid) {
                if (next_gid < group_cap) return;
                const uint64_t new_cap = cpu::multiply(group_cap, 2, "group capacity overflow");
                UninitializedScratch<GroupMeta> new_g(ctx, new_cap);
                std::memcpy(new_g.data(), groups_buf->data(), static_cast<size_t>(next_gid * sizeof(GroupMeta)));
                if (num_aggs) {
                    UninitializedScratch<FastAggSlot> new_a(ctx, new_cap * num_aggs);
                    std::memcpy(new_a.data(), aggs_buf->data(),
                                static_cast<size_t>(uint64_t(next_gid) * num_aggs * sizeof(FastAggSlot)));
                    aggs_buf = std::move(new_a);
                }
                groups_buf = std::move(new_g);
                group_cap = new_cap;
            };

            auto alloc_gid = [&](uint64_t raw_key, uint32_t r, bool is_null_key) -> uint32_t {
                const uint32_t gid = num_groups;
                ensure_group_cap(gid);
                (*groups_buf)[gid] = {raw_key, r, 0, is_null_key};
                if (num_aggs) init_fast_agg_slots(aggs_buf->data() + static_cast<uint64_t>(gid) * num_aggs, num_aggs);
                ++num_groups;
                return gid;
            };

            if (dense_range) {
                UninitializedScratch<int32_t> slot_to_gid(ctx, total_dense_slots);
                std::memset(slot_to_gid.data(), 0xFF, static_cast<size_t>(total_dense_slots * sizeof(int32_t)));
                for (uint64_t r = 0; r < rows; ++r) {
                    uint64_t kloc = 0;
                    const auto& krw = pre_key.locate(r, kloc);
                    uint64_t s = 0;
                    bool is_null_k = false;
                    uint64_t kv = 0;
                    if (!krw.valid(kloc)) {
                        if (drop_null_keys) continue;
                        s = num_key_slots;
                        is_null_k = true;
                    } else {
                        if (key_signed) kv = static_cast<uint64_t>(signed_value(krw.values + kloc * kw, kw));
                        else std::memcpy(&kv, krw.values + kloc * kw, kw);
                        s = kv - base_u64;
                    }
                    int32_t gid = slot_to_gid[s];
                    if (gid < 0) {
                        gid = static_cast<int32_t>(alloc_gid(kv, static_cast<uint32_t>(r), is_null_k));
                        slot_to_gid[s] = gid;
                    }
                    ++(*groups_buf)[static_cast<uint32_t>(gid)].row_count;
                    if (num_aggs) accumulate_row(aggs_buf->data() + static_cast<uint64_t>(gid) * num_aggs, r);
                }

                perm_buf.emplace(ctx, num_groups);
                if (opts.order == MA_FACTORIZE_SORTED) {
                    uint32_t idx = 0;
                    for (uint64_t s = 0; s < total_dense_slots; ++s) {
                        if (slot_to_gid[s] >= 0) (*perm_buf)[idx++] = static_cast<uint32_t>(slot_to_gid[s]);
                    }
                } else {
                    for (uint32_t i = 0; i < num_groups; ++i) (*perm_buf)[i] = i;
                }
            } else {
                struct HashSlot {
                    uint64_t key;
                    int32_t gid;
                    uint32_t pad;
                };
                uint64_t hcap = 2048;
                UninitializedScratch<HashSlot> htable(ctx, hcap);
                for (uint64_t i = 0; i < hcap; ++i) htable[i] = {0, -1, 0};
                int32_t null_gid = -1;

                auto hash64 = [](uint64_t x) noexcept -> uint64_t {
                    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
                    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
                    return x ^ (x >> 31);
                };

                for (uint64_t r = 0; r < rows; ++r) {
                    uint64_t kloc = 0;
                    const auto& krw = pre_key.locate(r, kloc);
                    int32_t gid = -1;
                    if (!krw.valid(kloc)) {
                        if (drop_null_keys) continue;
                        if (null_gid < 0) null_gid = static_cast<int32_t>(alloc_gid(0, static_cast<uint32_t>(r), true));
                        gid = null_gid;
                    } else {
                        uint64_t kv = 0;
                        if (key_signed) kv = static_cast<uint64_t>(signed_value(krw.values + kloc * kw, kw));
                        else std::memcpy(&kv, krw.values + kloc * kw, kw);

                        uint64_t mask = hcap - 1;
                        uint64_t pos = hash64(kv) & mask;
                        while (htable[pos].gid >= 0 && htable[pos].key != kv) {
                            pos = (pos + 1) & mask;
                        }
                        gid = htable[pos].gid;
                        if (gid < 0) {
                            if ((static_cast<uint64_t>(num_groups) + 1) * 2 > hcap) {
                                const uint64_t doubled = cpu::multiply(hcap, 2, "group hash table size overflow");
                                UninitializedScratch<HashSlot> next_h(ctx, doubled);
                                for (uint64_t i = 0; i < doubled; ++i) next_h[i] = {0, -1, 0};
                                const uint64_t nmask = doubled - 1;
                                for (uint64_t i = 0; i < hcap; ++i) {
                                    if (htable[i].gid < 0) continue;
                                    uint64_t npos = hash64(htable[i].key) & nmask;
                                    while (next_h[npos].gid >= 0) npos = (npos + 1) & nmask;
                                    next_h[npos] = htable[i];
                                }
                                htable = std::move(next_h);
                                hcap = doubled;
                                mask = nmask;
                                pos = hash64(kv) & mask;
                                while (htable[pos].gid >= 0) pos = (pos + 1) & mask;
                            }
                            gid = static_cast<int32_t>(alloc_gid(kv, static_cast<uint32_t>(r), false));
                            htable[pos] = {kv, gid, 0};
                        }
                    }
                    ++(*groups_buf)[static_cast<uint32_t>(gid)].row_count;
                    if (num_aggs) accumulate_row(aggs_buf->data() + static_cast<uint64_t>(gid) * num_aggs, r);
                }

                perm_buf.emplace(ctx, num_groups);
                for (uint32_t i = 0; i < num_groups; ++i) (*perm_buf)[i] = i;
                if (opts.order == MA_FACTORIZE_SORTED && num_groups > 1) {
                    std::sort(perm_buf->data(), perm_buf->data() + num_groups, [&](uint32_t a, uint32_t b) {
                        const auto& ga = (*groups_buf)[a];
                        const auto& gb = (*groups_buf)[b];
                        if (ga.is_null != gb.is_null) return !ga.is_null;
                        if (ga.is_null) return false;
                        if (key_signed) {
                            return static_cast<int64_t>(ga.raw_key) < static_cast<int64_t>(gb.raw_key);
                        }
                        return ga.raw_key < gb.raw_key;
                    });
                }
            }
        }

        if (checked) {
            for (size_t j = 0; j < num_aggs; ++j) {
                const auto kind = descs[j].kind;
                if (kind != FastAggKind::SumSigned && kind != FastAggKind::SumUnsigned) continue;
                for (uint32_t i = 0; i < num_groups; ++i) {
                    const uint32_t gid = (*perm_buf)[i];
                    const FastAggSlot& sl = (*aggs_buf)[static_cast<uint64_t>(gid) * num_aggs + j];
                    if (kind == FastAggKind::SumSigned) {
                        if (sl.val.i128 < INT64_MIN || sl.val.i128 > INT64_MAX)
                            throw Error(MA_EOVERFLOW, "int64 grouped sum overflow");
                    } else {
                        if (sl.val.u128 > UINT64_MAX)
                            throw Error(MA_EOVERFLOW, "uint64 grouped sum overflow");
                    }
                }
            }
        }

        std::vector<ColumnPtr> out_cols;
        out_cols.reserve(1 + num_aggs);

        uint64_t key_nulls = 0;
        for (uint32_t i = 0; i < num_groups; ++i) {
            if ((*groups_buf)[(*perm_buf)[i]].is_null) ++key_nulls;
        }
        auto out_key_sc = std::make_shared<Schema>(ksc);
        if (key_nulls > 0) out_key_sc->flags |= ARROW_FLAG_NULLABLE;

        if (num_groups == 0) {
            out_cols.push_back(make_column(ctx, empty_array(ctx, out_key_sc)));
            for (size_t j = 0; j < num_aggs; ++j) {
                out_cols.push_back(make_column(ctx, empty_array(ctx, descs[j].out_sc)));
            }
            return finish_output_table(ctx, source, std::move(out_cols), 0);
        }

        {
            const uint64_t key_bytes = cpu::multiply(num_groups, kw, "group key output size overflow");
            const uint64_t key_bmp = key_nulls ? cpu::bitmap_bytes(num_groups) : 0;
            auto kres = reserve(ctx, padded_capacity(key_bytes, ctx) + (key_bmp ? padded_capacity(key_bmp, ctx) : 0));
            BufferPtr k_vals = allocate_reserved(ctx, kres, key_bytes, Fill::unfilled);
            BufferPtr k_bits = key_bmp ? allocate_reserved(ctx, kres, key_bmp, Fill::zero) : nullptr;
            auto* k_dst = mutable_data(k_vals.get());
            auto* b_dst = k_bits ? mutable_data(k_bits.get()) : nullptr;
            for (uint32_t i = 0; i < num_groups; ++i) {
                const auto& gm = (*groups_buf)[(*perm_buf)[i]];
                if (gm.is_null) {
                    std::memset(k_dst + static_cast<uint64_t>(i) * kw, 0, static_cast<size_t>(kw));
                } else {
                    std::memcpy(k_dst + static_cast<uint64_t>(i) * kw, &gm.raw_key, static_cast<size_t>(kw));
                    if (b_dst) cpu::set_bit(b_dst, i);
                }
            }
            out_cols.push_back(make_column(ctx, result_array(ctx, std::move(out_key_sc), num_groups,
                                                             static_cast<int64_t>(key_nulls),
                                                             std::move(k_bits), std::move(k_vals))));
        }

        for (size_t j = 0; j < num_aggs; ++j) {
            const auto& d = descs[j];
            const uint64_t out_w = d.out_sc->layout.byte_width;
            const uint64_t bytes = cpu::multiply(num_groups, out_w, "agg output size overflow");
            const bool may_null = (d.out_sc->flags & ARROW_FLAG_NULLABLE) != 0;
            const uint64_t bmp = may_null ? cpu::bitmap_bytes(num_groups) : 0;
            auto ares = reserve(ctx, padded_capacity(bytes, ctx) + (bmp ? padded_capacity(bmp, ctx) : 0));
            BufferPtr vals = allocate_reserved(ctx, ares, bytes, may_null ? Fill::zero : Fill::unfilled);
            BufferPtr val_bits = bmp ? allocate_reserved(ctx, ares, bmp, Fill::zero) : nullptr;
            auto* dst = mutable_data(vals.get());
            auto* bits = val_bits ? mutable_data(val_bits.get()) : nullptr;
            uint64_t nulls = 0;

            for (uint32_t i = 0; i < num_groups; ++i) {
                const uint32_t gid = (*perm_buf)[i];
                if (d.kind == FastAggKind::CountAll) {
                    const int64_t v = static_cast<int64_t>((*groups_buf)[gid].row_count);
                    std::memcpy(dst + static_cast<uint64_t>(i) * 8, &v, 8);
                    continue;
                }
                const FastAggSlot& sl = (*aggs_buf)[static_cast<uint64_t>(gid) * num_aggs + j];
                switch (d.kind) {
                case FastAggKind::CountValid: {
                    const int64_t v = static_cast<int64_t>(sl.valid_cnt);
                    std::memcpy(dst + static_cast<uint64_t>(i) * 8, &v, 8);
                    break;
                }
                case FastAggKind::SumSigned: {
                    const uint64_t v = static_cast<uint64_t>(sl.val.i128);
                    std::memcpy(dst + static_cast<uint64_t>(i) * 8, &v, 8);
                    break;
                }
                case FastAggKind::SumUnsigned: {
                    const uint64_t v = static_cast<uint64_t>(sl.val.u128);
                    std::memcpy(dst + static_cast<uint64_t>(i) * 8, &v, 8);
                    break;
                }
                case FastAggKind::MeanExactInt:
                    if (sl.valid_cnt == 0) {
                        ++nulls;
                    } else {
                        cpu::set_bit(bits, i);
                        const double v = static_cast<double>(sl.val.i64) / static_cast<double>(sl.valid_cnt);
                        std::memcpy(dst + static_cast<uint64_t>(i) * 8, &v, 8);
                    }
                    break;
                case FastAggKind::MinSigned:
                case FastAggKind::MaxSigned:
                    if (sl.valid_cnt == 0) {
                        ++nulls;
                    } else {
                        cpu::set_bit(bits, i);
                        std::memcpy(dst + static_cast<uint64_t>(i) * out_w, &sl.val.i64, static_cast<size_t>(out_w));
                    }
                    break;
                case FastAggKind::MinUnsigned:
                case FastAggKind::MaxUnsigned:
                    if (sl.valid_cnt == 0) {
                        ++nulls;
                    } else {
                        cpu::set_bit(bits, i);
                        std::memcpy(dst + static_cast<uint64_t>(i) * out_w, &sl.val.u64, static_cast<size_t>(out_w));
                    }
                    break;
                case FastAggKind::MinFloat:
                case FastAggKind::MaxFloat:
                    if (sl.valid_cnt == 0) {
                        ++nulls;
                    } else {
                        cpu::set_bit(bits, i);
                        if (d.out_sc->format == "f") {
                            const float fv = std::isnan(sl.val.f64)
                                ? std::bit_cast<float>(uint32_t{0x7fc00000u})
                                : static_cast<float>(sl.val.f64);
                            std::memcpy(dst + static_cast<uint64_t>(i) * 4, &fv, 4);
                        } else {
                            const double dv = std::isnan(sl.val.f64) ? quiet_nan : sl.val.f64;
                            std::memcpy(dst + static_cast<uint64_t>(i) * 8, &dv, 8);
                        }
                    }
                    break;
                case FastAggKind::CountAll:
                    break;
                }
            }
            if (may_null && !nulls) val_bits.reset();
            out_cols.push_back(make_column(ctx, result_array(ctx, d.out_sc, num_groups,
                                                             static_cast<int64_t>(nulls),
                                                             std::move(val_bits), std::move(vals))));
        }

        groups_buf.reset();
        aggs_buf.reset();
        perm_buf.reset();
        return finish_output_table(ctx, source, std::move(out_cols), num_groups);
    } catch (const Error& err) {
        if (err.status == MA_EOOM) return std::nullopt;
        throw;
    }
}
} // namespace

extern "C" ma_status ma_table_group_aggregate(ma_context* context, const ma_table* table,
                                              const int64_t* keys, int64_t num_keys,
                                              const ma_agg_spec* aggs, const char* const* agg_names,
                                              int64_t num_aggs, const ma_group_aggregate_options* options,
                                              ma_execution execution, ma_table** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "group_aggregate output pointer is null");
        if (execution != MA_EXECUTION_CPU && execution != MA_EXECUTION_GPU && execution != MA_EXECUTION_AUTO)
            throw Error(MA_EINVAL, "unknown execution mode");
        const auto source = table_data(table, context);
        if (num_keys < 0 || num_aggs < 0)
            throw Error(MA_EINVAL, "negative key or aggregation count");
        if ((num_keys > 0 && !keys) || (num_aggs > 0 && (!aggs || !agg_names)))
            throw Error(MA_EINVAL, "missing group keys or aggregation specs");

        if (!options || options->struct_size < sizeof(ma_group_aggregate_options))
            throw Error(MA_EINVAL, "missing or short options struct");
        uint32_t allowed_flags = MA_GROUP_DROP_NULL_KEYS;
        if (options->abi_version == 2u) {
            allowed_flags |= MA_GROUP_RELAXED_FP | MA_GROUP_UNORDERED_FP;
        } else if (options->abi_version != MA_ARROW_ABI_VERSION) {
            throw Error(MA_ENOTSUP, "unsupported options version, flags or reserved field");
        }
        if ((options->flags & ~allowed_flags) || options->reserved[0] || options->reserved[1])
            throw Error(MA_ENOTSUP, "unsupported options version, flags or reserved field");
        const auto& opts = *options;
        if (opts.order > MA_FACTORIZE_SORTED ||
            opts.overflow_mode > MA_OVERFLOW_WRAP ||
            opts.float_equivalence > MA_FLOAT_EQUIVALENCE_NUMERIC)
            throw Error(MA_ENOTSUP, "unknown group_aggregate option enum value");

        std::vector<bool> seen_key(source.columns.size(), false);
        std::set<std::string> seen_out_names;
        for (int64_t i = 0; i < num_keys; ++i) {
            const int64_t c = keys[i];
            if (c < 0 || static_cast<uint64_t>(c) >= source.columns.size() || seen_key[static_cast<size_t>(c)])
                throw Error(MA_EINVAL, "invalid or duplicate group key index");
            seen_key[static_cast<size_t>(c)] = true;
            const auto& sc = *source.columns[static_cast<size_t>(c)].schema;
            if (!seen_out_names.insert(sc.name.value_or("")).second)
                throw Error(MA_EINVAL, "duplicate output column name among group keys");
            const Schema& target = sc.dictionary ? *sc.dictionary : sc;
            (void)identity_spec_of(target);
            if (opts.order == MA_FACTORIZE_SORTED && !(sc.dictionary && (sc.flags & ARROW_FLAG_DICTIONARY_ORDERED))) {
                (void)spec_of(target);
            }
        }

        std::vector<ma_agg_spec> checked_aggs(static_cast<size_t>(num_aggs));
        for (int64_t j = 0; j < num_aggs; ++j) {
            if (!agg_names[j]) throw Error(MA_EINVAL, "aggregation output name is null");
            if (!seen_out_names.insert(agg_names[j]).second)
                throw Error(MA_EINVAL, "duplicate output column name in group_aggregate");
            checked_aggs[static_cast<size_t>(j)] = checked_options(&aggs[j], MA_ARROW_ABI_VERSION);
            validate_agg_spec(source, checked_aggs[static_cast<size_t>(j)]);
        }

        if (opts.max_cardinality > 0) {
            if (num_keys != 1)
                throw Error(MA_EINVAL, "max_cardinality requires exactly one group key");
            const auto& gsc = *source.columns[static_cast<size_t>(keys[0])].schema;
            if (!integer_storage(gsc) || extension(gsc))
                throw Error(MA_EINVAL, "max_cardinality requires a plain integer group key");
            if (opts.max_cardinality > dense_domain_limit)
                throw Error(MA_ENOTSUP, "max_cardinality exceeds dense domain limit");
        }

        const auto rows = static_cast<uint64_t>(source.rows);
        policy::Workload workload;
        workload.kind = policy::OpKind::GroupReduce;
        workload.rows = rows;
        workload.complexity = static_cast<uint32_t>(
            std::min<uint64_t>(UINT32_MAX, std::max<uint64_t>(3, static_cast<uint64_t>(num_keys + num_aggs))));
        {
            std::vector<bool> inspected(source.columns.size(), false);
            auto inspect_col = [&](int64_t idx) {
                if (idx >= 0 && static_cast<size_t>(idx) < source.columns.size() &&
                    !inspected[static_cast<size_t>(idx)]) {
                    inspected[static_cast<size_t>(idx)] = true;
                    policy::inspect_chunked(source.columns[static_cast<size_t>(idx)], workload);
                }
            };
            for (int64_t i = 0; i < num_keys; ++i) inspect_col(keys[i]);
            for (int64_t j = 0; j < num_aggs; ++j) {
                inspect_col(checked_aggs[static_cast<size_t>(j)].column);
                inspect_col(checked_aggs[static_cast<size_t>(j)].aux_column);
            }
        }
        bool initial_gpu = policy::resolve_execution(context, execution, workload);
        if (num_keys == 0 && execution == MA_EXECUTION_AUTO) {
            initial_gpu = false;
        }

        auto run_group = [&](bool on_gpu) {
        if (on_gpu) {
#if MA_ENABLE_METAL
            if (storage_kind(context) != MA_BUFFER_METAL || rows > UINT32_MAX)
                throw Error(MA_ENOTSUP, "GPU group_aggregate requires Metal shared storage and fewer than 2^32 rows");
#else
            throw Error(MA_ENOTSUP, "GPU execution is disabled in this build");
#endif
        }

        GpuOperationScope gpu_scope(context, on_gpu);
        [&] {
        const bool drop_null_keys = (opts.flags & MA_GROUP_DROP_NULL_KEYS) != 0;
        const bool checked_ovf = opts.overflow_mode == MA_OVERFLOW_CHECKED;

        // Whole-table aggregation (num_keys == 0) -> always 1 output row.
        if (num_keys == 0) {
            const uint64_t seg[2]{0, rows};
            BufferPtr gpu_seg_buf;
            if (on_gpu) {
                gpu_seg_buf = allocate_scratch(context, sizeof(seg), Fill::unfilled);
                std::memcpy(mutable_data(gpu_seg_buf.get()), seg, sizeof(seg));
            }
            gpu::GroupAggCache gpu_cache;
            std::vector<ColumnPtr> out_cols;
            out_cols.reserve(static_cast<size_t>(num_aggs));
            for (int64_t j = 0; j < num_aggs; ++j) {
                out_cols.push_back(eval_general_agg(context, source, checked_aggs[static_cast<size_t>(j)],
                                                    agg_names[j], opts, 1, seg, nullptr, on_gpu,
                                                    gpu_seg_buf.get(), nullptr, rows,
                                                    on_gpu ? &gpu_cache : nullptr));
            }
            gpu_cache = {};
            gpu_seg_buf.reset();
            if (on_gpu) flush_async_gpu(context);
            *out = finish_output_table(context, source, std::move(out_cols), 1).release();
            return;
        }

        // Unify/validate any dictionary group keys upfront.
        std::vector<std::optional<UnifiedDictKey>> dict_keys(static_cast<size_t>(num_keys));
        for (int64_t i = 0; i < num_keys; ++i) {
            const auto& kcol = source.columns[static_cast<size_t>(keys[i])];
            if (kcol.schema->dictionary) {
                dict_keys[static_cast<size_t>(i)] = prepare_dictionary_key(context, kcol);
            }
        }

        auto key_code_view = [&](size_t ki) -> ChunkedView {
            if (dict_keys[ki].has_value()) return chunked_data(dict_keys[ki]->codes_col.get(), context);
            return source.columns[static_cast<size_t>(keys[ki])];
        };
        auto wrap_key_out = [&](size_t ki, ColumnPtr raw_key) -> ColumnPtr {
            const auto& orig = *source.columns[static_cast<size_t>(keys[ki])].schema;
            if (dict_keys[ki].has_value()) {
                return attach_dictionary(context, std::move(raw_key), dict_keys[ki]->out_schema,
                                         dict_keys[ki]->dictionary);
            }
            return rename_column(context, std::move(raw_key), orig.name.value_or(""), &orig.metadata);
        };

        // Cache inferred code domains per key across Fast Routes 2-6.
        std::vector<uint8_t> domain_cached(static_cast<size_t>(num_keys), 0);
        std::vector<std::optional<uint32_t>> domain_cache(static_cast<size_t>(num_keys));
        auto cached_code_domain = [&](size_t ki, const ChunkedView& kv) -> std::optional<uint32_t> {
            if (!domain_cached[ki]) {
                domain_cached[ki] = 1;
                domain_cache[ki] = try_infer_code_domain(context, kv);
            }
            return domain_cache[ki];
        };

        // ---- Fast Route 1: 1 plain int64 key + 1 signed int SUM (FIRST) ----
        // Reads i8/i16/i32/i64 values inline on GPU (no intermediate project_stages widen!).
        if (num_keys == 1 && num_aggs == 1 &&
            opts.order == MA_FACTORIZE_FIRST && opts.max_cardinality == 0 &&
            checked_aggs[0].op == MA_AGG_SUM && (!on_gpu || rows <= UINT32_MAX)) {
            const auto& kcol = source.columns[static_cast<size_t>(keys[0])];
            const auto& vcol = source.columns[static_cast<size_t>(checked_aggs[0].column)];
            if (kcol.schema->format == "l" && !kcol.schema->dictionary && !extension(*kcol.schema) &&
                is_signed_int_schema(*vcol.schema)) {
                auto [k_out, s_out] = on_gpu
                    ? gpu::group_sum_i64_inline(context, kcol, vcol, checked_ovf, drop_null_keys)
                    : cpu_group_sum_i64(context, kcol, vcol, checked_ovf, drop_null_keys);
                const auto out_len = column_data(k_out.get(), context)->length;
                std::vector<ColumnPtr> cols;
                cols.push_back(wrap_key_out(0, std::move(k_out)));
                cols.push_back(rename_column(context, std::move(s_out), agg_names[0]));
                *out = finish_output_table(context, source, std::move(cols), out_len).release();
                return;
            }
        }

        // ---- Fast Route 2: 1 or 2 bounded code keys + 1 int32 SUM (FIRST, DROP_NULL_KEYS) ----
        if ((num_keys == 1 || num_keys == 2) && num_aggs == 1 && drop_null_keys &&
            opts.order == MA_FACTORIZE_FIRST && checked_aggs[0].op == MA_AGG_SUM &&
            (!on_gpu || rows <= UINT32_MAX)) {
            const auto& vcol = source.columns[static_cast<size_t>(checked_aggs[0].column)];
            if (vcol.schema->format == "i" && !vcol.schema->dictionary && !extension(*vcol.schema)) {
                const auto kv0 = key_code_view(0);
                std::optional<uint32_t> c0 = dict_keys[0] ? std::optional<uint32_t>(dict_keys[0]->cardinality)
                    : (opts.max_cardinality > 0 ? std::optional<uint32_t>(static_cast<uint32_t>(opts.max_cardinality))
                                                : cached_code_domain(0, kv0));
                if (num_keys == 1 && c0.has_value() && *c0 >= 1 && *c0 <= 256 &&
                    (kv0.schema->format == "c" || kv0.schema->format == "s" || kv0.schema->format == "i")) {
                    auto [k_out, s_out] = on_gpu
                        ? gpu::group_sum_codes_i32(context, kv0, vcol, *c0)
                        : cpu_single_code(context, kv0, vcol, *c0);
                    const auto out_len = column_data(k_out.get(), context)->length;
                    std::vector<ColumnPtr> cols;
                    cols.push_back(wrap_key_out(0, std::move(k_out)));
                    cols.push_back(rename_column(context, std::move(s_out), agg_names[0]));
                    *out = finish_output_table(context, source, std::move(cols), out_len).release();
                    return;
                }
                if (num_keys == 2 && c0.has_value() && *c0 >= 1) {
                    const auto kv1 = key_code_view(1);
                    std::optional<uint32_t> c1 = dict_keys[1] ? std::optional<uint32_t>(dict_keys[1]->cardinality)
                                                              : cached_code_domain(1, kv1);
                    if (c1.has_value() && *c1 >= 1 && uint64_t(*c0) * uint64_t(*c1) <= 65536 &&
                        (kv0.schema->format == "c" || kv0.schema->format == "s" || kv0.schema->format == "i") &&
                        (kv1.schema->format == "c" || kv1.schema->format == "s" || kv1.schema->format == "i")) {
                        auto res = on_gpu
                            ? gpu::group_sum_codes2_i32(context, kv0, kv1, vcol, *c0, *c1)
                            : cpu_code_pairs(context, kv0, kv1, vcol, *c0, *c1);
                        const auto out_len = column_data(res.first.get(), context)->length;
                        std::vector<ColumnPtr> cols;
                        cols.push_back(wrap_key_out(0, std::move(res.first)));
                        cols.push_back(wrap_key_out(1, std::move(res.second)));
                        cols.push_back(rename_column(context, std::move(res.sums), agg_names[0]));
                        *out = finish_output_table(context, source, std::move(cols), out_len).release();
                        return;
                    }
                }
            }
        }

        // ---- Fast Route 3: 1 key + 1 or 2 int32 MAX/MIN extrema (DROP_NULL_KEYS) ----
        if (num_keys == 1 && (num_aggs == 1 || num_aggs == 2) && drop_null_keys &&
            (!on_gpu || rows <= UINT32_MAX)) {
            bool all_extrema_i32 = true;
            const ChunkedView* max_col = nullptr;
            const ChunkedView* min_col = nullptr;
            int max_idx = -1, min_idx = -1;
            for (int64_t j = 0; j < num_aggs; ++j) {
                const auto& sp = checked_aggs[static_cast<size_t>(j)];
                if ((sp.op != MA_AGG_MAX && sp.op != MA_AGG_MIN) || sp.column < 0) {
                    all_extrema_i32 = false;
                    break;
                }
                const auto& vc = source.columns[static_cast<size_t>(sp.column)];
                if (vc.schema->format != "i" || vc.schema->dictionary || extension(*vc.schema)) {
                    all_extrema_i32 = false;
                    break;
                }
                if (sp.op == MA_AGG_MAX && max_idx == -1) { max_col = &vc; max_idx = static_cast<int>(j); }
                else if (sp.op == MA_AGG_MIN && min_idx == -1) { min_col = &vc; min_idx = static_cast<int>(j); }
                else { all_extrema_i32 = false; break; }
            }
            if (all_extrema_i32) {
                const auto& raw_kcol = source.columns[static_cast<size_t>(keys[0])];
                // Encode non-integer key (e.g. string) to int32 dictionary codes!
                std::optional<UnifiedDictKey> temp_encoded;
                if (!dict_keys[0].has_value() && !integer_storage(*raw_kcol.schema)) {
                    const ma_factorize_options eopts{sizeof(ma_factorize_options), MA_ARROW_ABI_VERSION,
                                                     opts.order, MA_FACTORIZE_NULLS_MASK,
                                                     opts.float_equivalence, 0, {0, 0}};
                    ma_chunked_column* enc_raw = nullptr;
                    check_status(context, ma_chunked_dictionary_encode(context,
                        (*source.handles)[static_cast<size_t>(keys[0])].get(), &eopts, MA_EXECUTION_CPU, &enc_raw));
                    ChunkedPtr enc_holder(enc_raw);
                    const auto ev = chunked_data(enc_holder.get(), context);
                    temp_encoded = prepare_dictionary_key(context, ev);
                }

                ChunkedView kv = temp_encoded ? chunked_data(temp_encoded->codes_col.get(), context)
                                              : key_code_view(0);
                // GPU extrema kernel requires int32 code width and ascending code output order.
                const bool code_order_matches_out =
                    temp_encoded.has_value() ||
                    (dict_keys[0].has_value() && opts.order == MA_FACTORIZE_SORTED &&
                     (raw_kcol.schema->flags & ARROW_FLAG_DICTIONARY_ORDERED)) ||
                    (!dict_keys[0].has_value() && opts.order == MA_FACTORIZE_SORTED);

                std::optional<uint32_t> card;
                if (temp_encoded) card = temp_encoded->cardinality;
                else if (dict_keys[0]) card = dict_keys[0]->cardinality;
                else if (opts.max_cardinality > 0) card = static_cast<uint32_t>(opts.max_cardinality);
                else card = cached_code_domain(0, kv);

                if (card.has_value() && *card <= dense_domain_limit &&
                    (!on_gpu || (kv.schema->format == "i" && code_order_matches_out))) {
                    auto ext = on_gpu
                        ? gpu::group_extrema_i32(context, kv, max_col, min_col, *card)
                        : cpu_group_extrema_i32(context, kv, max_col, min_col, *card, !code_order_matches_out);
                    const auto out_len = column_data(ext.keys.get(), context)->length;
                    ColumnPtr final_key;
                    if (temp_encoded) {
                        auto dict_col = attach_dictionary(context, std::move(ext.keys),
                                                          temp_encoded->out_schema, temp_encoded->dictionary);
                        ma_column* dec_col = nullptr;
                        check_status(context, ma_column_dictionary_decode(context, dict_col.get(),
                                                                          MA_EXECUTION_CPU, &dec_col));
                        final_key = rename_column(context, ColumnPtr(dec_col), raw_kcol.schema->name.value_or(""),
                                                  &raw_kcol.schema->metadata);
                    } else {
                        final_key = wrap_key_out(0, std::move(ext.keys));
                    }
                    std::vector<ColumnPtr> cols(static_cast<size_t>(num_aggs) + 1);
                    cols[0] = std::move(final_key);
                    if (max_idx >= 0) cols[static_cast<size_t>(max_idx) + 1] =
                        rename_column(context, std::move(ext.maxima), agg_names[max_idx]);
                    if (min_idx >= 0) cols[static_cast<size_t>(min_idx) + 1] =
                        rename_column(context, std::move(ext.minima), agg_names[min_idx]);
                    *out = finish_output_table(context, source, std::move(cols), out_len).release();
                    return;
                }
            }
        }

        // ---- Fast Route 3b: CPU single-key dense / flat-hash group-by ----
        if (!on_gpu && num_keys == 1 && !dict_keys[0].has_value() &&
            opts.max_cardinality == 0 && rows >= 4096) {
            if (auto fast_tbl = try_cpu_fast_single_key_group(
                    context, source, static_cast<size_t>(keys[0]), checked_aggs, agg_names, opts)) {
                *out = fast_tbl->release();
                return;
            }
        }

        // ---- Fast Route 4: GPU dense_reduce (1 non-null int32 key, int32/f64 SUM/MEAN/COUNT) ----
        if (on_gpu && num_keys == 1 && num_aggs >= 1 && rows <= UINT32_MAX &&
            opts.max_cardinality <= dense_domain_limit) {
            const auto kv = key_code_view(0);
            if (auto k_view = single_nonnull_view(kv); k_view && k_view->byte_width == 4) {
                std::optional<uint32_t> card = dict_keys[0] ? std::optional<uint32_t>(dict_keys[0]->cardinality)
                    : (opts.max_cardinality > 0 ? std::optional<uint32_t>(static_cast<uint32_t>(opts.max_cardinality))
                                                : cached_code_domain(0, kv));
                const bool code_order_ok = opts.order == MA_FACTORIZE_FIRST ||
                    (!dict_keys[0].has_value() && opts.order == MA_FACTORIZE_SORTED) ||
                    (dict_keys[0].has_value() && (source.columns[static_cast<size_t>(keys[0])].schema->flags & ARROW_FLAG_DICTIONARY_ORDERED));
                if (card.has_value() && *card >= 1 && *card <= dense_domain_limit && code_order_ok) {
                    int col_a = -1, col_b = -1, col_v = -1;
                    bool supported = true;
                    for (int64_t j = 0; j < num_aggs; ++j) {
                        const auto& sp = checked_aggs[static_cast<size_t>(j)];
                        if (sp.op == MA_AGG_COUNT_ALL) continue;
                        const auto& vc = source.columns[static_cast<size_t>(sp.column)];
                        auto vv = single_nonnull_view(vc);
                        if (!vv) { supported = false; break; }
                        if (sp.op == MA_AGG_COUNT_VALID) continue;
                        if (sp.op == MA_AGG_SUM && vc.schema->format == "i") {
                            if (col_a == -1 || col_a == sp.column) col_a = static_cast<int>(sp.column);
                            else if (col_b == -1 || col_b == sp.column) col_b = static_cast<int>(sp.column);
                            else { supported = false; break; }
                        } else if ((sp.op == MA_AGG_SUM || sp.op == MA_AGG_MEAN) &&
                                   (vc.schema->format == "g" || vc.schema->format == "i")) {
                            if (vc.schema->format == "i" && sp.op == MA_AGG_MEAN) {
                                if (col_a == -1 || col_a == sp.column) col_a = static_cast<int>(sp.column);
                                else if (col_b == -1 || col_b == sp.column) col_b = static_cast<int>(sp.column);
                                else { supported = false; break; }
                            } else if (vc.schema->format == "g") {
                                if (col_v == -1 || col_v == sp.column) col_v = static_cast<int>(sp.column);
                                else { supported = false; break; }
                            }
                        } else {
                            supported = false;
                            break;
                        }
                    }
                    if (supported) {
                        ma_fixed_width_view a_view = *k_view;
                        ma_fixed_width_view b_view = *k_view;
                        ma_fixed_width_view v_view{};
                        if (col_a >= 0) a_view = *single_nonnull_view(source.columns[static_cast<size_t>(col_a)]);
                        if (col_b >= 0) b_view = *single_nonnull_view(source.columns[static_cast<size_t>(col_b)]);
                        if (col_v >= 0) {
                            v_view = *single_nonnull_view(source.columns[static_cast<size_t>(col_v)]);
                        }
                        try {
                            const auto* k_bytes = (rows && col_v >= 0) ? read(k_view->values, context).data : nullptr;
                            const auto* v_bytes = (rows && col_v >= 0) ? read(v_view.values, context).data : nullptr;
                            auto slot_buf = gpu::dense_reduce(context, *k_view, a_view, b_view, v_view, *card,
                                                              k_bytes, v_bytes);
                            const auto* slots = reinterpret_cast<const GroupReduceSlot*>(read(slot_buf.get(), context).data);
                            const uint32_t dom = *card;
                            const unsigned slanes = parallel::choose_lanes(dom, 32768);
                            std::array<uint32_t, parallel::max_lanes> lcnt{};
                            parallel::run_lanes(slanes, [&](unsigned lane) {
                                const uint32_t b = static_cast<uint32_t>((uint64_t(lane) * dom) / slanes);
                                const uint32_t e = static_cast<uint32_t>((uint64_t(lane + 1) * dom) / slanes);
                                uint32_t c = 0;
                                for (uint32_t i = b; i < e; ++i) c += slots[i].count != 0;
                                lcnt[lane] = c;
                            });
                            std::array<uint32_t, parallel::max_lanes> loff{};
                            uint32_t observed = 0;
                            for (unsigned l = 0; l < slanes; ++l) {
                                loff[l] = observed;
                                observed += lcnt[l];
                            }
                            UninitializedScratch<uint32_t> ord(context, observed);
                            uint32_t* ord_ptr = ord.data();
                            if (opts.order == MA_FACTORIZE_FIRST && observed >= 4096) {
                                // Parallel 8-bit LSD radix sort on packed (first_row, code).
                                struct FirstCode { uint32_t first, code; };
                                UninitializedScratch<FirstCode> fc_a(context, observed);
                                UninitializedScratch<FirstCode> fc_b(context, observed);
                                FirstCode* src = fc_a.data();
                                FirstCode* dst = fc_b.data();
                                parallel::run_lanes(slanes, [&](unsigned lane) {
                                    const uint32_t b = static_cast<uint32_t>((uint64_t(lane) * dom) / slanes);
                                    const uint32_t e = static_cast<uint32_t>((uint64_t(lane + 1) * dom) / slanes);
                                    uint32_t p = loff[lane];
                                    for (uint32_t i = b; i < e; ++i) {
                                        if (slots[i].count) src[p++] = {slots[i].first, i};
                                    }
                                });
                                const unsigned rlanes = parallel::choose_lanes(observed, 32768);
                                for (uint32_t shift = 0; shift < 32; shift += 8) {
                                    std::vector<std::array<uint32_t, 256>> lhist(rlanes);
                                    parallel::run_lanes(rlanes, [&](unsigned lane) {
                                        auto& h = lhist[lane];
                                        h.fill(0);
                                        const uint64_t b = (uint64_t(lane) * observed) / rlanes;
                                        const uint64_t e = (uint64_t(lane + 1) * observed) / rlanes;
                                        for (uint64_t i = b; i < e; ++i) ++h[(src[i].first >> shift) & 0xffu];
                                    });
                                    bool constant = false;
                                    for (uint32_t bk = 0; bk < 256; ++bk) {
                                        uint32_t sum = 0;
                                        for (unsigned l = 0; l < rlanes; ++l) sum += lhist[l][bk];
                                        if (sum == observed) { constant = true; break; }
                                    }
                                    if (constant) continue;
                                    uint32_t acc = 0;
                                    for (uint32_t bk = 0; bk < 256; ++bk) {
                                        for (unsigned l = 0; l < rlanes; ++l) {
                                            const uint32_t c = lhist[l][bk];
                                            lhist[l][bk] = acc;
                                            acc += c;
                                        }
                                    }
                                    parallel::run_lanes(rlanes, [&](unsigned lane) {
                                        auto& h = lhist[lane];
                                        const uint64_t b = (uint64_t(lane) * observed) / rlanes;
                                        const uint64_t e = (uint64_t(lane + 1) * observed) / rlanes;
                                        for (uint64_t i = b; i < e; ++i) dst[h[(src[i].first >> shift) & 0xffu]++] = src[i];
                                    });
                                    std::swap(src, dst);
                                }
                                parallel::parallel_for(observed, 32768, [&](unsigned, uint64_t b, uint64_t e) {
                                    for (uint64_t i = b; i < e; ++i) ord_ptr[i] = src[i].code;
                                });
                            } else {
                                parallel::run_lanes(slanes, [&](unsigned lane) {
                                    const uint32_t b = static_cast<uint32_t>((uint64_t(lane) * dom) / slanes);
                                    const uint32_t e = static_cast<uint32_t>((uint64_t(lane + 1) * dom) / slanes);
                                    uint32_t p = loff[lane];
                                    for (uint32_t i = b; i < e; ++i) {
                                        if (slots[i].count) ord_ptr[p++] = i;
                                    }
                                });
                                if (opts.order == MA_FACTORIZE_FIRST) {
                                    std::sort(ord_ptr, ord_ptr + observed, [&](uint32_t x, uint32_t y) {
                                        return slots[x].first < slots[y].first;
                                    });
                                }
                            }

                            BufferPtr key_out_buf;
                            if (observed) {
                                const uint64_t kb = uint64_t{observed} * 4;
                                auto kres = reserve(context, padded_capacity(kb, context));
                                key_out_buf = allocate_reserved(context, kres, kb, Fill::unfilled);
                                auto* kd = reinterpret_cast<int32_t*>(mutable_data(key_out_buf.get()));
                                parallel::parallel_for(observed, 32768, [&](unsigned, uint64_t b, uint64_t e) {
                                    for (uint64_t i = b; i < e; ++i) kd[i] = static_cast<int32_t>(ord_ptr[i]);
                                });
                            }
                            auto k_col = make_column(context, result_array(context, kv.schema, observed, 0, nullptr, std::move(key_out_buf)));
                            std::vector<ColumnPtr> cols;
                            cols.push_back(wrap_key_out(0, std::move(k_col)));
                            for (int64_t j = 0; j < num_aggs; ++j) {
                                const auto& sp = checked_aggs[static_cast<size_t>(j)];
                                const Schema* csc = sp.column >= 0 ? source.columns[static_cast<size_t>(sp.column)].schema.get() : nullptr;
                                auto osc = make_agg_schema(sp.op, csc, agg_names[j]);
                                BufferPtr abuf;
                                if (observed) {
                                    const uint64_t ab = uint64_t{observed} * 8;
                                    auto ares = reserve(context, padded_capacity(ab, context));
                                    abuf = allocate_reserved(context, ares, ab, Fill::unfilled);
                                    auto* raw = mutable_data(abuf.get());
                                    const bool is_count = (sp.op == MA_AGG_COUNT_ALL || sp.op == MA_AGG_COUNT_VALID);
                                    const bool is_i32_sum = (sp.op == MA_AGG_SUM && csc && csc->format == "i");
                                    const bool is_i32_mean = (sp.op == MA_AGG_MEAN && csc && csc->format == "i");
                                    const bool is_f64_sum = (sp.op == MA_AGG_SUM && (!csc || csc->format != "i"));
                                    const bool use_a = (sp.column == col_a);
                                    parallel::parallel_for(observed, 32768, [&](unsigned, uint64_t b, uint64_t e) {
                                        if (is_count) {
                                            auto* out64 = reinterpret_cast<int64_t*>(raw);
                                            for (uint64_t i = b; i < e; ++i) out64[i] = slots[ord_ptr[i]].count;
                                        } else if (is_i32_sum) {
                                            auto* out64 = reinterpret_cast<int64_t*>(raw);
                                            for (uint64_t i = b; i < e; ++i) {
                                                const auto& sl = slots[ord_ptr[i]];
                                                out64[i] = use_a ? sl.sum_a : sl.sum_b;
                                            }
                                        } else if (is_i32_mean) {
                                            auto* outd = reinterpret_cast<double*>(raw);
                                            for (uint64_t i = b; i < e; ++i) {
                                                const auto& sl = slots[ord_ptr[i]];
                                                outd[i] = static_cast<double>(use_a ? sl.sum_a : sl.sum_b) / sl.count;
                                            }
                                        } else if (is_f64_sum) {
                                            auto* outd = reinterpret_cast<double*>(raw);
                                            for (uint64_t i = b; i < e; ++i) outd[i] = slots[ord_ptr[i]].sum_v;
                                        } else {
                                            auto* outd = reinterpret_cast<double*>(raw);
                                            for (uint64_t i = b; i < e; ++i) {
                                                const auto& sl = slots[ord_ptr[i]];
                                                outd[i] = sl.sum_v / sl.count;
                                            }
                                        }
                                    });
                                }
                                cols.push_back(make_column(context, result_array(context, osc, observed, 0, nullptr, std::move(abuf))));
                            }
                            *out = finish_output_table(context, source, std::move(cols), observed).release();
                            return;
                        } catch (const Error& err) {
                            if (err.status != MA_ENOTSUP) throw;
                            // NaN float inputs fall through cleanly to general GPU route.
                        }
                    }
                }
            }
        }

        // ---- Fast Route 5: GPU correlate (2 bounded code keys + int32 COV_SAMP/CORR/REGR_R2) ----
        if (on_gpu && num_keys == 2 && num_aggs == 1 && rows <= UINT32_MAX &&
            is_binary_agg(checked_aggs[0].op)) {
            const auto kv0 = key_code_view(0), kv1 = key_code_view(1);
            const auto& cx = source.columns[static_cast<size_t>(checked_aggs[0].column)];
            const auto& cy = source.columns[static_cast<size_t>(checked_aggs[0].aux_column)];
            auto v0 = single_nonnull_view(kv0), v1 = single_nonnull_view(kv1);
            auto vx = single_nonnull_view(cx), vy = single_nonnull_view(cy);
            if (v0 && v1 && vx && vy &&
                (v0->byte_width == 1 || v0->byte_width == 2 || v0->byte_width == 4) &&
                v1->byte_width == 4 && vx->byte_width == 4 && vy->byte_width == 4 &&
                cx.schema->format == "i" && cy.schema->format == "i") {
                std::optional<uint32_t> c0 = dict_keys[0] ? std::optional<uint32_t>(dict_keys[0]->cardinality)
                                                          : cached_code_domain(0, kv0);
                std::optional<uint32_t> c1 = dict_keys[1] ? std::optional<uint32_t>(dict_keys[1]->cardinality)
                                                          : cached_code_domain(1, kv1);
                const bool order_ok = opts.order == MA_FACTORIZE_FIRST ||
                    ((!dict_keys[0] || (source.columns[static_cast<size_t>(keys[0])].schema->flags & ARROW_FLAG_DICTIONARY_ORDERED)) &&
                     (!dict_keys[1] || (source.columns[static_cast<size_t>(keys[1])].schema->flags & ARROW_FLAG_DICTIONARY_ORDERED)));
                if (c0 && c1 && uint64_t(*c0) * uint64_t(*c1) <= dense_domain_limit && order_ok) {
                    BufferPtr first_rows;
                    ma_fixed_width_result res_val{};
                    gpu::correlate(context, *v0, *v1, *vx, *vy, *c0, *c1, checked_aggs[0].op, first_rows, res_val);
                    BufferPtr score_vals(res_val.values), score_valid(res_val.validity);
                    const uint64_t obs = res_val.length;
                    const auto* fptr = obs ? reinterpret_cast<const uint32_t*>(read(first_rows.get(), context).data) : nullptr;

                    UninitializedScratch<uint32_t> perm(context, obs);
                    for (uint32_t i = 0; i < obs; ++i) perm[i] = i;
                    if (opts.order == MA_FACTORIZE_FIRST && obs > 1) {
                        std::sort(perm.data(), perm.data() + obs, [&](uint32_t a, uint32_t b) {
                            return fptr[a] < fptr[b];
                        });
                    }

                    // Gather keys from representative rows and reorder scores if needed.
                    UninitializedScratch<uint64_t> rep_u64(context, obs);
                    for (uint64_t i = 0; i < obs; ++i) rep_u64[i] = fptr[perm[i]];
                    Schema u64_sc;
                    u64_sc.format = "L";
                    u64_sc.layout = {LayoutKind::Fixed, 8};
                    BufferPtr rep_buf;
                    if (obs) {
                        auto rres = reserve(context, padded_capacity(obs * 8, context));
                        rep_buf = allocate_reserved(context, rres, obs * 8, Fill::unfilled);
                        std::memcpy(mutable_data(rep_buf.get()), rep_u64.data(), static_cast<size_t>(obs * 8));
                    }
                    auto rep_arr = result_array(context, result_schema(u64_sc, 0), static_cast<int64_t>(obs),
                                                0, nullptr, std::move(rep_buf));

                    if (opts.order == MA_FACTORIZE_FIRST && obs > 1) {
                        const auto* old_s = reinterpret_cast<const double*>(read(score_vals.get(), context).data);
                        const auto* old_b = score_valid ? read(score_valid.get(), context).data : nullptr;
                        auto sres = reserve(context, padded_capacity(obs * 8, context) +
                                                     (old_b ? padded_capacity(cpu::bitmap_bytes(obs), context) : 0));
                        auto new_s = allocate_reserved(context, sres, obs * 8, Fill::unfilled);
                        auto new_b = old_b ? allocate_reserved(context, sres, cpu::bitmap_bytes(obs), Fill::zero) : nullptr;
                        auto* ns = reinterpret_cast<double*>(mutable_data(new_s.get()));
                        auto* nb = new_b ? mutable_data(new_b.get()) : nullptr;
                        for (uint64_t i = 0; i < obs; ++i) {
                            ns[i] = old_s[perm[i]];
                            if (nb && cpu::bit(old_b, perm[i])) cpu::set_bit(nb, i);
                        }
                        score_vals = std::move(new_s);
                        score_valid = std::move(new_b);
                    }

                    std::vector<ColumnPtr> cols;
                    for (size_t ki = 0; ki < 2; ++ki) {
                        const auto& orig_k = source.columns[static_cast<size_t>(keys[ki])];
                        if (dict_keys[ki].has_value()) {
                            const auto cv = chunked_data(dict_keys[ki]->codes_col.get(), context);
                            auto taken_codes = make_column(context, take_rows(context, cv, *rep_arr, cv.schema, false));
                            cols.push_back(attach_dictionary(context, std::move(taken_codes),
                                                             dict_keys[ki]->out_schema, dict_keys[ki]->dictionary));
                        } else {
                            auto k_sc = std::make_shared<Schema>(*orig_k.schema);
                            cols.push_back(make_column(context, take_rows(context, orig_k, *rep_arr, k_sc, false)));
                        }
                    }
                    auto osc = make_agg_schema(checked_aggs[0].op, cx.schema.get(), agg_names[0]);
                    cols.push_back(make_column(context, result_array(context, osc, static_cast<int64_t>(obs),
                                                                     static_cast<int64_t>(res_val.null_count),
                                                                     std::move(score_valid), std::move(score_vals))));
                    *out = finish_output_table(context, source, std::move(cols), static_cast<int64_t>(obs)).release();
                    return;
                }
            }
        }

        // ---- Fast Route 6: GPU ordered_layout + CPU segment_median_stddev ----
        if (on_gpu && num_keys == 2 && num_aggs >= 1 && rows <= UINT32_MAX) {
            int stat_col = -1;
            bool want_med = false, want_sd = false, want_var = false, all_stats = true;
            for (int64_t j = 0; j < num_aggs; ++j) {
                const auto& sp = checked_aggs[static_cast<size_t>(j)];
                if (sp.op != MA_AGG_MEDIAN && sp.op != MA_AGG_STD_SAMP && sp.op != MA_AGG_VAR_SAMP) {
                    all_stats = false; break;
                }
                if (stat_col == -1) stat_col = static_cast<int>(sp.column);
                else if (stat_col != sp.column) { all_stats = false; break; }
                if (sp.op == MA_AGG_MEDIAN) want_med = true;
                if (sp.op == MA_AGG_STD_SAMP) want_sd = true;
                if (sp.op == MA_AGG_VAR_SAMP) want_var = true;
            }
            if (all_stats && stat_col >= 0) {
                const auto kv0 = key_code_view(0), kv1 = key_code_view(1);
                const auto& vc = source.columns[static_cast<size_t>(stat_col)];
                auto v0 = single_nonnull_view(kv0), v1 = single_nonnull_view(kv1), vv = single_nonnull_view(vc);
                if (v0 && v1 && vv && v0->byte_width == 4 && v1->byte_width == 4 &&
                    (vc.schema->format == "i" || vc.schema->format == "g")) {
                    std::optional<uint32_t> c0 = dict_keys[0] ? std::optional<uint32_t>(dict_keys[0]->cardinality)
                                                              : cached_code_domain(0, kv0);
                    std::optional<uint32_t> c1 = dict_keys[1] ? std::optional<uint32_t>(dict_keys[1]->cardinality)
                                                              : cached_code_domain(1, kv1);
                    const bool order_ok = opts.order == MA_FACTORIZE_FIRST ||
                        ((!dict_keys[0] || (source.columns[static_cast<size_t>(keys[0])].schema->flags & ARROW_FLAG_DICTIONARY_ORDERED)) &&
                         (!dict_keys[1] || (source.columns[static_cast<size_t>(keys[1])].schema->flags & ARROW_FLAG_DICTIONARY_ORDERED)));
                    if (c0 && c1 && uint64_t(*c0) * uint64_t(*c1) <= dense_domain_limit && order_ok) {
                        // Exact v1 keeps stable sort for std/var (sequential Kahan sensitivity).
                        // Under abi_version=2 (ADR 0023): MA_GROUP_UNORDERED_FP enables 1-pass
                        // atomic scatter for f64 (non-deterministic), while MA_GROUP_RELAXED_FP
                        // uses order-invariant uint128 moments for i32 (deterministic).
                        const bool relaxed_fp = (opts.flags & MA_GROUP_RELAXED_FP) != 0;
                        const bool unordered_fp = (opts.flags & MA_GROUP_UNORDERED_FP) != 0;
                        const bool median_only = want_med && !want_sd && !want_var;
                        const bool use_unordered =
                            median_only || unordered_fp || (relaxed_fp && vc.schema->format == "i");
                        auto layout = use_unordered
                            ? gpu::ordered_layout_unordered(context, *v0, *v1, *vv, *c0, *c1)
                            : gpu::ordered_layout(context, *v0, *v1, *vv, *c0, *c1);
                        const uint64_t obs = read(layout.offsets.get(), context).size / 8 - 1;
                        const ma_fixed_width_view off_v{sizeof(ma_fixed_width_view), MA_RUNTIME_ABI_VERSION,
                                                        layout.offsets.get(), nullptr, 0, 0, obs + 1, 8, 0};
                        const ma_fixed_width_view ord_v{sizeof(ma_fixed_width_view), MA_RUNTIME_ABI_VERSION,
                                                        layout.values.get(), nullptr, 0, 0, rows, vv->byte_width, 0};
                        ma_fixed_width_result r_med{}, r_sd{}, r_var{};
                        cpu::segment_median_stddev(context, off_v, nullptr, ord_v,
                                                   want_med ? &r_med : nullptr,
                                                   want_sd ? &r_sd : nullptr,
                                                   want_var ? &r_var : nullptr,
                                                   relaxed_fp);
                        BufferPtr med_v(r_med.values), med_b(r_med.validity);
                        BufferPtr sd_v(r_sd.values), sd_b(r_sd.validity);
                        BufferPtr var_v(r_var.values), var_b(r_var.validity);

                        const auto* fptr = obs ? reinterpret_cast<const uint32_t*>(read(layout.representatives.get(), context).data) : nullptr;
                        UninitializedScratch<uint32_t> perm(context, obs);
                        for (uint32_t i = 0; i < obs; ++i) perm[i] = i;
                        if (opts.order == MA_FACTORIZE_FIRST && obs > 1) {
                            std::sort(perm.data(), perm.data() + obs, [&](uint32_t a, uint32_t b) {
                                return fptr[a] < fptr[b];
                            });
                        }

                        UninitializedScratch<uint64_t> rep_u64(context, obs);
                        for (uint64_t i = 0; i < obs; ++i) rep_u64[i] = fptr[perm[i]];
                        Schema u64_sc;
                        u64_sc.format = "L";
                        u64_sc.layout = {LayoutKind::Fixed, 8};
                        BufferPtr rep_buf;
                        if (obs) {
                            auto rres = reserve(context, padded_capacity(obs * 8, context));
                            rep_buf = allocate_reserved(context, rres, obs * 8, Fill::unfilled);
                            std::memcpy(mutable_data(rep_buf.get()), rep_u64.data(), static_cast<size_t>(obs * 8));
                        }
                        auto rep_arr = result_array(context, result_schema(u64_sc, 0), static_cast<int64_t>(obs),
                                                    0, nullptr, std::move(rep_buf));

                        auto reorder_f64 = [&](BufferPtr& vals, BufferPtr& bits) {
                            if (opts.order != MA_FACTORIZE_FIRST || obs <= 1) return;
                            const auto* os = reinterpret_cast<const double*>(read(vals.get(), context).data);
                            const auto* ob = bits ? read(bits.get(), context).data : nullptr;
                            auto sres = reserve(context, padded_capacity(obs * 8, context) +
                                                         (ob ? padded_capacity(cpu::bitmap_bytes(obs), context) : 0));
                            auto ns_buf = allocate_reserved(context, sres, obs * 8, Fill::unfilled);
                            auto nb_buf = ob ? allocate_reserved(context, sres, cpu::bitmap_bytes(obs), Fill::zero) : nullptr;
                            auto* ns = reinterpret_cast<double*>(mutable_data(ns_buf.get()));
                            auto* nb = nb_buf ? mutable_data(nb_buf.get()) : nullptr;
                            for (uint64_t i = 0; i < obs; ++i) {
                                ns[i] = os[perm[i]];
                                if (nb && cpu::bit(ob, perm[i])) cpu::set_bit(nb, i);
                            }
                            vals = std::move(ns_buf);
                            bits = std::move(nb_buf);
                        };
                        if (want_med) reorder_f64(med_v, med_b);
                        if (want_sd) reorder_f64(sd_v, sd_b);
                        if (want_var) reorder_f64(var_v, var_b);

                        std::vector<ColumnPtr> cols;
                        for (size_t ki = 0; ki < 2; ++ki) {
                            const auto& orig_k = source.columns[static_cast<size_t>(keys[ki])];
                            if (dict_keys[ki].has_value()) {
                                const auto cv = chunked_data(dict_keys[ki]->codes_col.get(), context);
                                auto taken_codes = make_column(context, take_rows(context, cv, *rep_arr, cv.schema, false));
                                cols.push_back(attach_dictionary(context, std::move(taken_codes),
                                                                 dict_keys[ki]->out_schema, dict_keys[ki]->dictionary));
                            } else {
                                auto k_sc = std::make_shared<Schema>(*orig_k.schema);
                                cols.push_back(make_column(context, take_rows(context, orig_k, *rep_arr, k_sc, false)));
                            }
                        }
                        for (int64_t j = 0; j < num_aggs; ++j) {
                            const auto& sp = checked_aggs[static_cast<size_t>(j)];
                            auto osc = make_agg_schema(sp.op, vc.schema.get(), agg_names[j]);
                            if (sp.op == MA_AGG_MEDIAN) {
                                cols.push_back(make_column(context, result_array(context, osc, static_cast<int64_t>(obs),
                                    static_cast<int64_t>(r_med.null_count), std::move(med_b), std::move(med_v))));
                            } else if (sp.op == MA_AGG_STD_SAMP) {
                                cols.push_back(make_column(context, result_array(context, osc, static_cast<int64_t>(obs),
                                    static_cast<int64_t>(r_sd.null_count), std::move(sd_b), std::move(sd_v))));
                            } else {
                                cols.push_back(make_column(context, result_array(context, osc, static_cast<int64_t>(obs),
                                    static_cast<int64_t>(r_var.null_count), std::move(var_b), std::move(var_v))));
                            }
                        }
                        *out = finish_output_table(context, source, std::move(cols), static_cast<int64_t>(obs)).release();
                        return;
                    }
                }
            }
        }

        // ---- Fast Route 7 (S2): Direct GPU multi-agg hash table (1 int/code key, G <= 2M) ----
        if (on_gpu && num_keys == 1 && num_aggs >= 1 && num_aggs <= 8 &&
            rows >= 4096 && rows < UINT32_MAX && opts.max_cardinality == 0) {
            const auto& raw_ksc = *source.columns[static_cast<size_t>(keys[0])].schema;
            const bool order_ok = (opts.order == MA_FACTORIZE_FIRST) ||
                (!dict_keys[0].has_value() && !extension(raw_ksc)) ||
                (dict_keys[0].has_value() && (raw_ksc.flags & ARROW_FLAG_DICTIONARY_ORDERED));
            if (order_ok && (dict_keys[0].has_value() || !extension(raw_ksc))) {
                const auto kv = key_code_view(0);
                std::vector<gpu::HashMultiAggSpec> hspecs;
                hspecs.reserve(static_cast<size_t>(num_aggs));
                for (int64_t j = 0; j < num_aggs; ++j) {
                    const auto& sp = checked_aggs[static_cast<size_t>(j)];
                    const ChunkedView* vc = sp.column >= 0 ? &source.columns[static_cast<size_t>(sp.column)] : nullptr;
                    hspecs.push_back({vc, make_agg_schema(sp.op, vc ? vc->schema.get() : nullptr, agg_names[j]), sp.op});
                }
                if (auto hm = gpu::try_group_hash_multi(
                        context, kv, hspecs, rows, opts.order == MA_FACTORIZE_SORTED,
                        (opts.flags & MA_GROUP_DROP_NULL_KEYS) != 0,
                        opts.overflow_mode == MA_OVERFLOW_CHECKED,
                        opts.float_equivalence == MA_FLOAT_EQUIVALENCE_NUMERIC)) {
                    std::vector<ColumnPtr> cols;
                    cols.reserve(1 + hm->agg_cols.size());
                    cols.push_back(wrap_key_out(0, std::move(hm->key_col)));
                    for (auto& ac : hm->agg_cols) cols.push_back(std::move(ac));
                    *out = finish_output_table(context, source, std::move(cols),
                                               static_cast<int64_t>(hm->num_groups)).release();
                    return;
                }
            }
        }

        // ---- General Multi-Key / Multi-Agg Route ----
        if (opts.max_cardinality > 0 && rows > 0) {
            (void)check_explicit_domain(context, source.columns[static_cast<size_t>(keys[0])], opts.max_cardinality);
        }

        if (rows == 0) {
            std::vector<ColumnPtr> empty_cols;
            empty_cols.reserve(static_cast<size_t>(num_keys + num_aggs));
            for (int64_t i = 0; i < num_keys; ++i) {
                const auto ki = static_cast<size_t>(i);
                const auto col_idx = static_cast<size_t>(keys[i]);
                if (dict_keys[ki].has_value()) {
                    auto ec = empty_array(context, chunked_data(dict_keys[ki]->codes_col.get(), context).schema);
                    empty_cols.push_back(attach_dictionary(context, make_column(context, std::move(ec)),
                                                           dict_keys[ki]->out_schema, dict_keys[ki]->dictionary));
                } else {
                    empty_cols.push_back(make_column(context, empty_array(context, source.columns[col_idx].schema)));
                }
            }
            for (int64_t j = 0; j < num_aggs; ++j) {
                const auto& sp = checked_aggs[static_cast<size_t>(j)];
                const Schema* csc = sp.column >= 0 ? source.columns[static_cast<size_t>(sp.column)].schema.get() : nullptr;
                empty_cols.push_back(make_column(context, empty_array(context, make_agg_schema(sp.op, csc, agg_names[j]))));
            }
            *out = finish_output_table(context, source, std::move(empty_cols), 0).release();
            return;
        }

        // Build factorize table over group keys (decoding unordered dictionaries when SORTED by value,
        // or keeping unified codes when FIRST or ordered categorical SORTED!).
        auto f_root = std::make_shared<Schema>();
        f_root->format = "+s";
        f_root->layout.kind = LayoutKind::Struct;
        std::vector<ChunkedPtr> f_cols;
        std::vector<int64_t> f_indices(static_cast<size_t>(num_keys));
        std::vector<bool> decoded_unord_dict(static_cast<size_t>(num_keys), false);
        bool any_decoded_unord_dict = false;
        f_cols.reserve(static_cast<size_t>(num_keys));
        for (int64_t i = 0; i < num_keys; ++i) {
            f_indices[static_cast<size_t>(i)] = i;
            const auto ki = static_cast<size_t>(i);
            const auto& orig_col = source.columns[static_cast<size_t>(keys[i])];
            ChunkedPtr c;
            if (dict_keys[ki].has_value()) {
                const bool ordered_cat = (orig_col.schema->flags & ARROW_FLAG_DICTIONARY_ORDERED) != 0;
                if (opts.order == MA_FACTORIZE_FIRST || ordered_cat) {
                    auto* h = dict_keys[ki]->codes_col.get();
                    ma_chunked_retain(h);
                    c.reset(h);
                } else {
                    decoded_unord_dict[ki] = true;
                    any_decoded_unord_dict = true;
                    ma_chunked_column* dec_raw = nullptr;
                    check_status(context, ma_chunked_dictionary_decode(context,
                        (*source.handles)[static_cast<size_t>(keys[i])].get(), MA_EXECUTION_CPU, &dec_raw));
                    c.reset(dec_raw);
                }
            } else {
                auto* h = (*source.handles)[static_cast<size_t>(keys[i])].get();
                ma_chunked_retain(h);
                c.reset(h);
            }
            auto c_sc = std::make_shared<Schema>(*chunked_data(c.get(), context).schema);
            c_sc->name = "__k" + std::to_string(i);
            std::vector<std::shared_ptr<const ArrayData>> renamed_ch;
            for (const auto& ch : *chunked_data(c.get(), context).chunks) {
                auto cp = std::make_shared<ArrayData>(*ch);
                cp->schema = c_sc;
                cp->copied_bytes = 0;
                cp->owned_capacity_bytes = 0;
                cp->normalized_empty_arrays = 0;
                renamed_ch.push_back(std::move(cp));
            }
            auto wrapped_c = make_chunked(context, c_sc, std::move(renamed_ch));
            f_root->children.push_back(c_sc);
            f_cols.push_back(std::move(wrapped_c));
        }
        auto f_table = make_table(context, std::move(f_root), std::move(f_cols), source.rows, {});

        const ma_factorize_options fopts{
            sizeof(ma_factorize_options),
            MA_ARROW_ABI_VERSION,
            opts.order,
            drop_null_keys ? uint32_t(MA_FACTORIZE_NULLS_SENTINEL) : uint32_t(MA_FACTORIZE_NULLS_ENCODE),
            opts.float_equivalence,
            0,
            {0, 0}
        };
        ColumnPtr codes_col, reps_col;
        TablePtr uniques_tbl;
        uint64_t num_groups = 0;
        gpu::GroupCsrBuffers gpu_csr;
        BufferPtr first_perm_u64;
        bool used_fused_gpu_csr = false;
        const auto f_view = table_data(f_table.get(), context);
        const bool gpu_factorize = on_gpu && std::all_of(
            f_view.columns.begin(), f_view.columns.end(),
            [](const ChunkedView& cv) { return gpu::can_factorize_schema(*cv.schema); });
        if (gpu_factorize) {
            // Fused factorize_to_csr (C2): keeps sorted_rows and eliminates the
            // 2nd coo_to_csr radix sort! Runs aggs in run_id order and permutes
            // only tiny G-row outputs when MA_FACTORIZE_FIRST or float-resort.
            bool allow_singleton = (opts.order == MA_FACTORIZE_FIRST && rows > 0);
            for (int64_t i = 0; i < num_keys && allow_singleton; ++i) {
                const auto ki = static_cast<size_t>(i);
                if (dict_keys[ki].has_value()) {
                    const auto cv = chunked_data(dict_keys[ki]->codes_col.get(), context);
                    if (cv.chunks->size() != 1) allow_singleton = false;
                } else if (source.columns[static_cast<size_t>(keys[i])].chunks->size() != 1) {
                    allow_singleton = false;
                }
            }
            for (int64_t j = 0; j < num_aggs && allow_singleton; ++j) {
                if (!can_eval_singleton_agg(source, checked_aggs[static_cast<size_t>(j)]))
                    allow_singleton = false;
            }
            std::vector<const ChunkedView*> f_keys;
            f_keys.reserve(f_view.columns.size());
            for (const auto& cv : f_view.columns) f_keys.push_back(&cv);
            auto fcsr = gpu::factorize_to_csr(context, f_keys, rows, fopts, allow_singleton);
            num_groups = fcsr.uniques;
            if (fcsr.all_singleton_identity) {
                f_table.reset();
                std::vector<ColumnPtr> out_cols;
                out_cols.reserve(static_cast<size_t>(num_keys + num_aggs));
                for (int64_t i = 0; i < num_keys; ++i) {
                    const auto ki = static_cast<size_t>(i);
                    if (dict_keys[ki].has_value()) {
                        const auto cv = chunked_data(dict_keys[ki]->codes_col.get(), context);
                        auto arr = std::make_shared<ArrayData>(*(*cv.chunks)[0]);
                        arr->copied_bytes = 0;
                        arr->owned_capacity_bytes = 0;
                        arr->normalized_empty_arrays = 0;
                        auto col = make_column(context, std::move(arr));
                        out_cols.push_back(attach_dictionary(context, std::move(col),
                                                             dict_keys[ki]->out_schema, dict_keys[ki]->dictionary));
                    } else {
                        const auto& orig_col = source.columns[static_cast<size_t>(keys[i])];
                        auto arr = std::make_shared<ArrayData>(*(*orig_col.chunks)[0]);
                        arr->schema = std::make_shared<Schema>(*orig_col.schema);
                        arr->copied_bytes = 0;
                        arr->owned_capacity_bytes = 0;
                        arr->normalized_empty_arrays = 0;
                        out_cols.push_back(make_column(context, std::move(arr)));
                    }
                }
                for (int64_t j = 0; j < num_aggs; ++j) {
                    out_cols.push_back(eval_singleton_identity_agg(
                        context, source, checked_aggs[static_cast<size_t>(j)], agg_names[j], opts, rows));
                }
                flush_async_gpu(context);
                *out = finish_output_table(context, source, std::move(out_cols), static_cast<int64_t>(num_groups)).release();
                return;
            }
            gpu_csr = {std::move(fcsr.seg_offsets), std::move(fcsr.seg_positions), fcsr.active_rows};
            first_perm_u64 = std::move(fcsr.first_perm);
            Schema pos_type;
            pos_type.format = "L";
            pos_type.layout = {LayoutKind::Fixed, 8};
            auto rep_arr = result_array(context, result_schema(pos_type, 0),
                                        static_cast<int64_t>(num_groups), 0, nullptr,
                                        std::move(fcsr.representatives));
            reps_col = make_column(context, std::move(rep_arr));
            used_fused_gpu_csr = true;
        } else {
            ma_table_factorize_result fres{};
            check_status(context, ma_table_factorize(context, f_table.get(), f_indices.data(), num_keys,
                                                     &fopts, MA_EXECUTION_CPU, &fres));
            codes_col.reset(fres.codes);
            uniques_tbl.reset(fres.uniques);
            reps_col.reset(fres.representatives);
            if (on_gpu) {
                uniques_tbl.reset();
            } else if (!any_decoded_unord_dict) {
                reps_col.reset();
            }
            num_groups = static_cast<uint64_t>(fres.num_uniques);
        }
        f_table.reset();

        // Partition active rows [0, rows) into contiguous group segments [seg_offsets[g], seg_offsets[g+1]).
        Scratch<uint64_t> host_seg_offsets(context, on_gpu ? 0 : (num_groups + 1));
        Scratch<uint64_t> host_seg_positions(context, 0);
        const uint64_t* seg_offsets_ptr = nullptr;
        const uint64_t* seg_positions_ptr = nullptr;
        uint64_t active_rows = 0;
        if (used_fused_gpu_csr) {
            active_rows = gpu_csr.active_rows;
            seg_offsets_ptr = reinterpret_cast<const uint64_t*>(read(gpu_csr.offsets.get(), context).data);
            seg_positions_ptr = gpu_csr.positions
                ? reinterpret_cast<const uint64_t*>(read(gpu_csr.positions.get(), context).data)
                : nullptr;
        } else if (on_gpu) {
            const auto& codes_arr = *column_data(codes_col.get(), context);
            const ma_buffer* codes_buf = codes_arr.buffers.size() > 1 ? codes_arr.buffers[1].get() : nullptr;
            gpu_csr = gpu::build_group_csr(context, codes_buf, rows, num_groups);
            codes_col.reset();
            active_rows = gpu_csr.active_rows;
            seg_offsets_ptr = reinterpret_cast<const uint64_t*>(read(gpu_csr.offsets.get(), context).data);
            seg_positions_ptr = gpu_csr.positions
                ? reinterpret_cast<const uint64_t*>(read(gpu_csr.positions.get(), context).data)
                : nullptr;
        } else {
            const auto& codes_arr = *column_data(codes_col.get(), context);
            const auto* raw_codes = (rows && codes_arr.buffers.size() > 1 && codes_arr.buffers[1])
                ? reinterpret_cast<const int64_t*>(read(codes_arr.buffers[1].get(), context).data)
                : nullptr;
            bool built_parallel_csr = false;
            const unsigned csr_lanes = parallel::choose_lanes(rows, 16384);
            if (csr_lanes > 1 && rows >= 65536 && num_groups > 0 && num_groups <= 16384) {
                try {
                    UninitializedScratch<uint64_t> lane_counts(context, static_cast<uint64_t>(csr_lanes) * num_groups);
                    const uint64_t stripe = (rows + csr_lanes - 1) / csr_lanes;
                    parallel::run_lanes(csr_lanes, [&](unsigned lane) {
                        uint64_t* lc = lane_counts.data() + static_cast<uint64_t>(lane) * num_groups;
                        std::memset(lc, 0, static_cast<size_t>(num_groups * sizeof(uint64_t)));
                        const uint64_t rb = std::min<uint64_t>(rows, static_cast<uint64_t>(lane) * stripe);
                        const uint64_t re = std::min<uint64_t>(rows, rb + stripe);
                        for (uint64_t r = rb; r < re; ++r) {
                            const int64_t g = raw_codes[r];
                            if (g >= 0) ++lc[static_cast<uint64_t>(g)];
                        }
                    });
                    uint64_t running = 0;
                    host_seg_offsets[0] = 0;
                    for (uint64_t g = 0; g < num_groups; ++g) {
                        for (unsigned l = 0; l < csr_lanes; ++l) {
                            uint64_t& slot = lane_counts[static_cast<uint64_t>(l) * num_groups + g];
                            const uint64_t cnt = slot;
                            slot = running;
                            running += cnt;
                        }
                        host_seg_offsets[g + 1] = running;
                    }
                    active_rows = running;
                    host_seg_positions = Scratch<uint64_t>(context, active_rows);
                    parallel::run_lanes(csr_lanes, [&](unsigned lane) {
                        uint64_t* lc = lane_counts.data() + static_cast<uint64_t>(lane) * num_groups;
                        const uint64_t rb = std::min<uint64_t>(rows, static_cast<uint64_t>(lane) * stripe);
                        const uint64_t re = std::min<uint64_t>(rows, rb + stripe);
                        for (uint64_t r = rb; r < re; ++r) {
                            const int64_t g = raw_codes[r];
                            if (g >= 0) host_seg_positions[lc[static_cast<uint64_t>(g)]++] = r;
                        }
                    });
                    built_parallel_csr = true;
                } catch (const Error& err) {
                    if (err.status != MA_EOOM) throw;
                    std::memset(host_seg_offsets.data(), 0, static_cast<size_t>((num_groups + 1) * sizeof(uint64_t)));
                    active_rows = 0;
                }
            } else if (csr_lanes > 1 && rows >= 131072 && num_groups > 16384 &&
                       rows <= UINT32_MAX && num_groups <= UINT32_MAX) {
                // H7: 2-phase 256-bucket range-partitioned parallel stable CSR for num_groups > 16,384.
                // Each bucket covers a contiguous range of group IDs and receives rows from
                // lanes 0..L-1 in strictly ascending source row order.
                try {
                    constexpr uint32_t kBuckets = 256u;
                    const uint64_t range_sz = std::bit_ceil((num_groups + kBuckets - 1) / kBuckets);
                    const uint32_t shift = static_cast<uint32_t>(std::countr_zero(range_sz));
                    const uint32_t active_buckets = static_cast<uint32_t>((num_groups + range_sz - 1) / range_sz);
                    const uint64_t stripe = (rows + csr_lanes - 1) / csr_lanes;
                    std::vector<std::array<uint64_t, kBuckets>> lhist(csr_lanes);
                    parallel::run_lanes(csr_lanes, [&](unsigned lane) {
                        auto& h = lhist[lane];
                        h.fill(0);
                        const uint64_t rb = std::min<uint64_t>(rows, uint64_t(lane) * stripe);
                        const uint64_t re = std::min<uint64_t>(rows, rb + stripe);
                        for (uint64_t r = rb; r < re; ++r) {
                            const int64_t g = raw_codes[r];
                            if (g >= 0) ++h[static_cast<uint64_t>(g) >> shift];
                        }
                    });
                    std::array<uint64_t, kBuckets + 1> bucket_off{};
                    uint64_t running = 0;
                    for (uint32_t bk = 0; bk < active_buckets; ++bk) {
                        bucket_off[bk] = running;
                        for (unsigned l = 0; l < csr_lanes; ++l) {
                            const uint64_t c = lhist[l][bk];
                            lhist[l][bk] = running;
                            running += c;
                        }
                    }
                    bucket_off[active_buckets] = running;
                    active_rows = running;

                    UninitializedScratch<uint64_t> packed_gr(context, active_rows);
                    uint64_t* pgr = packed_gr.data();
                    parallel::run_lanes(csr_lanes, [&](unsigned lane) {
                        auto& h = lhist[lane];
                        const uint64_t rb = std::min<uint64_t>(rows, uint64_t(lane) * stripe);
                        const uint64_t re = std::min<uint64_t>(rows, rb + stripe);
                        for (uint64_t r = rb; r < re; ++r) {
                            const int64_t g = raw_codes[r];
                            if (g >= 0) {
                                const uint64_t ug = static_cast<uint64_t>(g);
                                pgr[h[ug >> shift]++] = (ug << 32) | r;
                            }
                        }
                    });

                    host_seg_positions = Scratch<uint64_t>(context, active_rows);
                    host_seg_offsets[0] = 0;
                    const unsigned wlanes = std::min<unsigned>(csr_lanes, active_buckets);
                    UninitializedScratch<uint64_t> cursor_pool(context, uint64_t(wlanes) * range_sz);
                    std::atomic<uint32_t> next_bk{0};
                    parallel::run_lanes(wlanes, [&](unsigned worker) {
                        uint64_t* cur = cursor_pool.data() + uint64_t(worker) * range_sz;
                        while (true) {
                            const uint32_t bk = next_bk.fetch_add(1u, std::memory_order_relaxed);
                            if (bk >= active_buckets) return;
                            const uint64_t g_lo = uint64_t(bk) * range_sz;
                            const uint64_t g_cnt = std::min<uint64_t>(range_sz, num_groups - g_lo);
                            const uint64_t p_lo = bucket_off[bk];
                            const uint64_t p_hi = bucket_off[bk + 1];
                            if (p_lo == p_hi) {
                                for (uint64_t k = 0; k < g_cnt; ++k) host_seg_offsets[g_lo + k + 1] = p_lo;
                                continue;
                            }
                            std::memset(cur, 0, static_cast<size_t>(g_cnt * sizeof(uint64_t)));
                            for (uint64_t p = p_lo; p < p_hi; ++p) ++cur[(pgr[p] >> 32) - g_lo];
                            uint64_t pos = p_lo;
                            for (uint64_t k = 0; k < g_cnt; ++k) {
                                const uint64_t c = cur[k];
                                cur[k] = pos;
                                pos += c;
                                host_seg_offsets[g_lo + k + 1] = pos;
                            }
                            for (uint64_t p = p_lo; p < p_hi; ++p) {
                                const uint64_t entry = pgr[p];
                                host_seg_positions[cur[(entry >> 32) - g_lo]++] = entry & 0xffffffffull;
                            }
                        }
                    });
                    built_parallel_csr = true;
                } catch (const Error& err) {
                    if (err.status != MA_EOOM) throw;
                    std::memset(host_seg_offsets.data(), 0, static_cast<size_t>((num_groups + 1) * sizeof(uint64_t)));
                    active_rows = 0;
                }
            }
            if (!built_parallel_csr) {
                for (uint64_t r = 0; r < rows; ++r) {
                    const int64_t g = raw_codes[r];
                    if (g >= 0) {
                        ++host_seg_offsets[static_cast<uint64_t>(g) + 1];
                        ++active_rows;
                    }
                }
                for (uint64_t g = 0; g < num_groups; ++g) {
                    host_seg_offsets[g + 1] += host_seg_offsets[g];
                }
                Scratch<uint64_t> cursors(context, num_groups);
                if (num_groups) std::memcpy(cursors.data(), host_seg_offsets.data(), static_cast<size_t>(num_groups * 8));
                host_seg_positions = Scratch<uint64_t>(context, active_rows);
                for (uint64_t r = 0; r < rows; ++r) {
                    const int64_t g = raw_codes[r];
                    if (g >= 0) {
                        host_seg_positions[cursors[static_cast<uint64_t>(g)]++] = r;
                    }
                }
            }
            codes_col.reset();
            seg_offsets_ptr = host_seg_offsets.data();
            seg_positions_ptr = host_seg_positions.data();
        }

        // Gather representative group keys in final output order (batching all K GPU-selectable keys in 1 take!).
        std::vector<ColumnPtr> out_cols(static_cast<size_t>(num_keys));
        out_cols.reserve(static_cast<size_t>(num_keys + num_aggs));
        {
            const std::shared_ptr<const ArrayData>* reps_arr_ptr = nullptr;
            std::optional<OneChunk> reps_one;
            if (reps_col) {
                reps_arr_ptr = &column_data(reps_col.get(), context);
                reps_one.emplace(*reps_arr_ptr);
            }
            const std::optional<TableView> uniques_view = uniques_tbl
                ? std::optional<TableView>(table_data(uniques_tbl.get(), context))
                : std::nullopt;

            std::vector<size_t> gpu_key_slots;
            std::vector<ChunkedView> gpu_key_views;
            std::vector<std::shared_ptr<const Schema>> gpu_key_schemas;
            for (int64_t i = 0; i < num_keys; ++i) {
                const auto ki = static_cast<size_t>(i);
                const auto& orig_col = source.columns[static_cast<size_t>(keys[i])];
                if (uniques_view.has_value() && !decoded_unord_dict[ki]) {
                    auto src_chunk = (*uniques_view->columns[ki].chunks)[0];
                    auto arr = std::make_shared<ArrayData>(*src_chunk);
                    arr->copied_bytes = 0;
                    arr->owned_capacity_bytes = 0;
                    arr->normalized_empty_arrays = 0;
                    if (dict_keys[ki].has_value()) {
                        const auto cv = chunked_data(dict_keys[ki]->codes_col.get(), context);
                        auto k_sc = std::make_shared<Schema>(*cv.schema);
                        if (arr->null_count > 0) k_sc->flags |= ARROW_FLAG_NULLABLE;
                        arr->schema = std::move(k_sc);
                        auto taken_codes = make_column(context, std::move(arr));
                        out_cols[ki] = attach_dictionary(context, std::move(taken_codes),
                                                         dict_keys[ki]->out_schema, dict_keys[ki]->dictionary);
                    } else {
                        auto k_sc = std::make_shared<Schema>(*orig_col.schema);
                        if (arr->null_count > 0) k_sc->flags |= ARROW_FLAG_NULLABLE;
                        arr->schema = std::move(k_sc);
                        out_cols[ki] = make_column(context, std::move(arr));
                    }
                } else if (dict_keys[ki].has_value()) {
                    const auto cv = chunked_data(dict_keys[ki]->codes_col.get(), context);
                    if (on_gpu && gpu_selectable(*cv.schema)) {
                        gpu_key_slots.push_back(ki);
                        gpu_key_views.push_back(cv);
                        gpu_key_schemas.push_back(cv.schema);
                    } else {
                        auto taken_codes = make_column(context, take_rows(context, cv, **reps_arr_ptr, cv.schema, false));
                        out_cols[ki] = attach_dictionary(context, std::move(taken_codes),
                                                         dict_keys[ki]->out_schema, dict_keys[ki]->dictionary);
                    }
                } else {
                    auto k_sc = std::make_shared<Schema>(*orig_col.schema);
                    if (on_gpu && gpu_selectable(*orig_col.schema)) {
                        gpu_key_slots.push_back(ki);
                        gpu_key_views.push_back(orig_col);
                        gpu_key_schemas.push_back(std::move(k_sc));
                    } else {
                        out_cols[ki] = make_column(context, take_rows(context, orig_col, **reps_arr_ptr, k_sc, false));
                    }
                }
            }
            if (!gpu_key_views.empty()) {
                auto taken = gather_gpu_unchecked_or_take(context, gpu_key_views, rows, *reps_arr_ptr, false);
                for (size_t b = 0; b < gpu_key_slots.size(); ++b) {
                    const size_t ki = gpu_key_slots[b];
                    auto arr = std::make_shared<ArrayData>(*taken[b]);
                    arr->schema = std::move(gpu_key_schemas[b]);
                    auto col = make_column(context, std::move(arr));
                    if (dict_keys[ki].has_value()) {
                        out_cols[ki] = attach_dictionary(context, std::move(col),
                                                         dict_keys[ki]->out_schema, dict_keys[ki]->dictionary);
                    } else {
                        out_cols[ki] = std::move(col);
                    }
                }
            }
        }
        uniques_tbl.reset();
        reps_col.reset();

        gpu::GroupAggCache gpu_cache;
        std::vector<ColumnPtr> agg_cols;
        agg_cols.reserve(static_cast<size_t>(num_aggs));
        for (int64_t j = 0; j < num_aggs; ++j) {
            agg_cols.push_back(eval_general_agg(context, source, checked_aggs[static_cast<size_t>(j)],
                                                agg_names[j], opts, num_groups, seg_offsets_ptr,
                                                seg_positions_ptr, on_gpu,
                                                gpu_csr.offsets.get(), gpu_csr.positions.get(), active_rows,
                                                on_gpu ? &gpu_cache : nullptr));
        }
        gpu_cache = {};
        gpu_csr = {};

        // Permute tiny G-row aggregation outputs when evaluated in run_id order
        // (MA_FACTORIZE_FIRST or float tie/class resort in fused factorize_to_csr).
        if (first_perm_u64 && num_groups > 1 && !agg_cols.empty()) {
            std::vector<size_t> gpu_agg_idx;
            std::vector<ColumnPtr> gpu_agg_cols;
            std::vector<size_t> cpu_agg_idx;
            for (size_t j = 0; j < agg_cols.size(); ++j) {
                const auto& sc = *column_data(agg_cols[j].get(), context)->schema;
                if (gpu_selectable(sc)) {
                    gpu_agg_idx.push_back(j);
                    gpu_agg_cols.push_back(std::move(agg_cols[j]));
                } else {
                    cpu_agg_idx.push_back(j);
                }
            }
            if (!gpu_agg_cols.empty()) {
                auto permed = gpu::permute_group_columns_gpu(context, gpu_agg_cols, first_perm_u64.get(), num_groups);
                for (size_t k = 0; k < gpu_agg_idx.size(); ++k) {
                    agg_cols[gpu_agg_idx[k]] = std::move(permed[k]);
                }
            }
            if (!cpu_agg_idx.empty()) {
                Schema pos_type;
                pos_type.format = "L";
                pos_type.layout = {LayoutKind::Fixed, 8};
                auto perm_arr = std::make_shared<ArrayData>();
                perm_arr->schema = result_schema(pos_type, 0);
                perm_arr->length = static_cast<int64_t>(num_groups);
                perm_arr->null_count = 0;
                perm_arr->buffers.push_back(nullptr);
                ma_buffer_retain(first_perm_u64.get());
                perm_arr->buffers.emplace_back(first_perm_u64.get(), BufferDeleter{});
                for (size_t j : cpu_agg_idx) {
                    auto src_arr = column_data(agg_cols[j].get(), context);
                    auto orig_sc = src_arr->schema;
                    OneChunk one(std::move(src_arr));
                    agg_cols[j] = make_column(context, take_rows(context, one.view(), *perm_arr, orig_sc, false));
                }
            }
            first_perm_u64.reset();
        }
        for (auto& ac : agg_cols) out_cols.push_back(std::move(ac));
        if (on_gpu) flush_async_gpu(context);

        *out = finish_output_table(context, source, std::move(out_cols), static_cast<int64_t>(num_groups)).release();
        }();
        gpu_scope.complete();
        };

        if (initial_gpu) {
            try {
                run_group(true);
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }
        run_group(false);
    });
}
