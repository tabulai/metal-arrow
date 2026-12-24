// Optional local reader. Only this library depends on Arrow C++ and Parquet.
#include "ma/detail/cpu.hpp"
#include "ma/detail/keys.hpp"
#include "column_values.hpp"
#include "strings.hpp"
#ifdef MA_ENABLE_METAL
#include "zstd_het.hpp"
#endif

#include <arrow/c/bridge.h>
#include <arrow/type.h>
#include <parquet/arrow/schema.h>
#include <parquet/column_reader.h>
#include <parquet/file_reader.h>
#include <parquet/properties.h>

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace ma::parquet_scan {
using namespace ma::detail;

// Borrowed for the duration of a single call from metal_arrow.parquet.
struct Text { const char* data; size_t size; };
struct Request {
    const char* name;
    const char* op;
    int32_t scale, count;
    const Text* args;
};

// One conjunct of a scan filter, borrowed for a single call. Terms see
// transformed values: unscaled or whole decimals, days or years, and label
// codes. A null label code never satisfies a term.
struct Term {
    int32_t field;       // index into the request array
    int32_t other;       // second field of a column comparison, otherwise -1
    int32_t op;          // compare_* or term_* below
    int32_t reserved;
    int64_t scalar;      // comparison literal, or the first key of term_in_set
    uint64_t span;       // term_in_set: number of consecutive keys the bitmap covers
    const uint8_t* bits; // term_in_set: bit k is set when key scalar + k passes
};
// Comparison codes match MA_COMPARE_* in ma_arrow.h.
constexpr int32_t compare_eq = 0, compare_ne = 1, compare_lt = 2, compare_le = 3, compare_gt = 4, compare_ge = 5;
constexpr int32_t term_true = 6;   // a Boolean string predicate is true
constexpr int32_t term_false = 7;  // a Boolean string predicate is false
constexpr int32_t term_valid = 8;  // a label code is not null
constexpr int32_t term_in_set = 9; // an integer value is a key in the bitmap

namespace {
struct Projection {
    int index;
    std::shared_ptr<arrow::Field> field;
    StringPredicate predicate;
    int64_t divisor = 1;
    bool years = false; // date32 -> calendar year
    BufferPtr values, validity;
    uint8_t* data = nullptr;
    uint8_t* bits = nullptr;
};

void check(const arrow::Status& status) {
    if (!status.ok()) throw Error(MA_EINVAL, status.ToString());
}

Projection plan(const Request& req, const arrow::Schema& schema, const parquet::SchemaDescriptor& physical) {
    Projection p{};
    p.index = schema.GetFieldIndex(req.name);
    if (p.index < 0) throw Error(MA_EINVAL, "missing or ambiguous Parquet column");
    p.field = schema.field(p.index);
    const auto& type = p.field->type();
    const auto& col = *physical.Column(p.index);
    const auto storage = col.physical_type();
    const std::string_view op(req.op);
    if (col.max_repetition_level() || col.max_definition_level() > 1 || col.name() != req.name)
        throw Error(MA_ENOTSUP, "nested Parquet fields require PyArrow");
    if (op.empty()) {
        if ((type->id() == arrow::Type::INT64 && storage == parquet::Type::INT64) ||
            ((type->id() == arrow::Type::INT32 || type->id() == arrow::Type::DATE32) &&
                storage == parquet::Type::INT32))
            return p;
        throw Error(MA_ENOTSUP, "unsupported Parquet passthrough type");
    }
    if (op == "unscaled" || op == "whole") {
        const bool bytes = storage == parquet::Type::FIXED_LEN_BYTE_ARRAY && col.type_length() <= 8;
        if (type->id() != arrow::Type::DECIMAL128 || (storage != parquet::Type::INT64 && !bytes))
            throw Error(MA_ENOTSUP, "expected a decimal stored as INT64 or in up to eight bytes");
        const auto& decimal = static_cast<const arrow::Decimal128Type&>(*type);
        if (req.scale < 0 || req.scale > 18 || decimal.scale() != req.scale ||
            decimal.precision() > 18 || col.type_scale() != req.scale)
            throw Error(MA_EINVAL, "unexpected Parquet decimal scale or precision");
        if (op == "whole")
            for (int i = 0; i < req.scale; ++i) p.divisor *= 10;
        p.field = arrow::field(req.name, arrow::int64());
    } else if (op == "date_days" || op == "year") {
        if (type->id() != arrow::Type::DATE32 || storage != parquet::Type::INT32)
            throw Error(MA_EINVAL, "date_days and year require date32");
        p.years = op == "year";
        p.field = arrow::field(req.name, arrow::int32());
    } else {
        if ((type->id() != arrow::Type::STRING && type->id() != arrow::Type::LARGE_STRING)
            || storage != parquet::Type::BYTE_ARRAY)
            throw Error(MA_ENOTSUP, "expected a UTF-8 Parquet column");
        p.predicate.op = op;
        if (op == "prefix_index_in") {
            if (req.scale < 1) throw Error(MA_EINVAL, "prefix length must be positive");
            p.predicate.prefix = req.scale;
        }
        for (int i = 0; i < req.count; ++i)
            p.predicate.args.emplace_back(req.args[i].data, req.args[i].size);
        check_predicate(p.predicate);
        p.field = arrow::field(req.name, p.predicate.codes() ? arrow::int32() : arrow::boolean());
    }
    return p;
}

std::shared_ptr<const Schema> output_schema(std::span<const Projection> plan, const arrow::Schema& input) {
    arrow::FieldVector fields;
    for (const auto& col : plan) fields.push_back(col.field);
    struct Export {
        ArrowSchema schema{};
        ~Export() { if (schema.release) schema.release(&schema); }
    } out;
    check(arrow::ExportSchema(arrow::Schema(fields, input.metadata()), &out.schema));
    return clone_schema(&out.schema);
}

void allocate(ma_context* ctx, std::span<Projection> plan, const Schema& schema, uint64_t rows) {
    if (!rows) return;
    uint64_t total = 0;
    const auto bitmap = cpu::bitmap_bytes(rows);
    auto sizes = [&](size_t i) {
        const auto& layout = schema.children[i]->layout;
        const auto bytes = layout.kind == LayoutKind::Boolean ? bitmap :
            cpu::multiply(rows, layout.byte_width, "Parquet output size overflow");
        return std::pair(bytes, plan[i].predicate.codes() ? bitmap : uint64_t{0});
    };
    for (size_t i = 0; i < plan.size(); ++i) {
        const auto [values, validity] = sizes(i);
        for (auto bytes : {values, validity})
            if (bytes) total = cpu::add(total, padded_capacity(bytes, ctx), "Parquet output size overflow");
    }
    auto budget = reserve(ctx, total);
    for (size_t i = 0; i < plan.size(); ++i) {
        auto& p = plan[i];
        const auto [values, validity] = sizes(i);
        const bool bits = schema.children[i]->layout.kind == LayoutKind::Boolean;
        p.values = allocate_reserved(ctx, budget, values, bits ? Fill::zero : Fill::unfilled);
        p.data = mutable_data(p.values.get());
        if (validity) {
            p.validity = allocate_reserved(ctx, budget, validity, Fill::zero);
            p.bits = mutable_data(p.validity.get());
        }
    }
}

bool is_i64(const Projection& p) { return p.field->type()->id() == arrow::Type::INT64; }
bool is_string(const Projection& p) { return !p.predicate.op.empty(); }

// Call use(convert) with what the transform does to a number.
// convert(value, exact) clears 'exact' if digits would be lost.
template<class T, class Use>
auto with_transform(const Projection& p, Use&& use) {
    if constexpr (std::is_same_v<T, int64_t>) {
        const auto divide = [](auto divisor) {
            return [divisor](int64_t value, bool& exact) {
                exact &= value % divisor == 0;
                return value / divisor;
            };
        };
        // Cents are common, and dividing by a constant is faster.
        if (p.divisor == 100) return use(divide(std::integral_constant<int64_t, 100>{}));
        if (p.divisor != 1) return use(divide(p.divisor));
    } else {
        if (p.years) return use([](int32_t day, bool&) { return fast::days_to_year(day); });
    }
    return use([](T value, bool&) { return value; });
}

// Transform numbers in place. Never silently truncate a fractional value.
template<class T>
void transform(const Projection& p, T* values, int64_t count) {
    with_transform<T>(p, [&](auto convert) {
        bool exact = true;
        for (int64_t i = 0; i < count; ++i) values[i] = convert(values[i], exact);
        if (!exact) throw Error(MA_EINVAL, "whole decimal conversion would lose fractional digits");
    });
}

template<class Type, class T>
void read_numbers(parquet::ColumnReader& column, const Projection& p, int64_t rows, T* dest) {
    constexpr bool same = std::is_same_v<typename Type::c_type, T>; // and otherwise big-endian decimals
    constexpr int64_t batch = 16384;
    auto& reader = static_cast<parquet::TypedColumnReader<Type>&>(column);
    const auto level = reader.descr()->max_definition_level();
    std::array<int16_t, batch> levels;
    std::vector<typename Type::c_type> stored(same ? 0 : batch);
    for (int64_t done = 0; done < rows;) {
        const auto limit = std::min(rows - done, batch);
        int64_t count = 0;
        auto* out = dest + done;
        auto* in = stored.data();
        if constexpr (same) in = out;
        const auto n = reader.ReadBatch(limit, level ? levels.data() : nullptr, nullptr, in, &count);
        if (n <= 0 || n > limit) throw Error(MA_EINVAL, "invalid Parquet numeric batch length");
        if (n != count || (level && !all_defined(levels.data(), n)))
            throw Error(MA_ENOTSUP, "nullable Parquet data requires PyArrow");
        if constexpr (!same)
            for (int64_t i = 0; i < n; ++i)
                fast::widen_decimals(in[i].ptr, static_cast<size_t>(reader.descr()->type_length()), 1, out + i);
        transform(p, out, n);
        done += n;
    }
    if (reader.HasNext()) throw Error(MA_EINVAL, "extra rows in Parquet numeric column");
}

// Decode one field of one row group with its transform, through libparquet.
// Numbers go to 'data' from row 'offset' on; string predicates write results
// and label validity there.
void read_chunk(parquet::RowGroupReader& group, const Projection& p, int64_t rows, int64_t offset,
                uint8_t* data, uint8_t* bits) {
    if (is_string(p)) return read_strings(group, p.index, rows, offset, p.predicate, data, bits);
    const auto column = group.Column(p.index);
    if (!is_i64(p)) return read_numbers<parquet::Int32Type>(*column, p, rows, reinterpret_cast<int32_t*>(data) + offset);
    auto* dest = reinterpret_cast<int64_t*>(data) + offset;
    if (column->type() == parquet::Type::INT64) read_numbers<parquet::Int64Type>(*column, p, rows, dest);
    else read_numbers<parquet::FLBAType>(*column, p, rows, dest);
}

// The same for some rows of a row group, with the page readers that the
// TPC-H plans use, too. False if the pages have nulls or a layout that only
// libparquet reads. So does a dictionary value that the transform rejects,
// because no row may have it. Numbers may have been written then.
bool read_rows(const fast::MappedParquet& file, const fast::RowRange& rows, const Projection& p, int64_t offset,
               uint8_t* data, uint8_t* bits, fast::RowGroupPages& pages, std::vector<int32_t>& codes) {
    if (is_string(p)) {
        const auto match = [&](std::string_view text) { return p.predicate.match(text); };
        if (codes.size() < static_cast<size_t>(rows.rows)) codes.resize(static_cast<size_t>(rows.rows));
        if (!fast::read_rg_mapped_str(file, rows, p.index, codes.data(), pages, match)) return false;
        const bool labels = p.predicate.codes();
        write_matches(offset, rows.rows, labels ? bits : data, labels ? reinterpret_cast<int32_t*>(data) : nullptr,
                      [&](int64_t i) { return codes[static_cast<size_t>(i)]; });
        return true;
    }
    const auto read = [&]<class T>(T* dest) {
        return with_transform<T>(p, [&](auto convert) {
            return fast::read_rg_mapped<T>(file, rows, p.index, dest + offset, pages, convert);
        });
    };
    return is_i64(p) ? read(reinterpret_cast<int64_t*>(data)) : read(reinterpret_cast<int32_t*>(data));
}

// Open the file for read_rows(), which has to agree with libparquet about
// its rows and columns. MA_PARQUET_LIBZSTD=1 leaves everything to libparquet
// for comparisons and tests.
bool open_pages(const char* path, int columns, const std::vector<int64_t>& offsets, fast::MappedParquet& out) {
    if (std::getenv("MA_PARQUET_LIBZSTD") || !out.open_file(path) || out.num_columns() != columns ||
        out.num_row_groups() != static_cast<int>(offsets.size()) - 1 || out.num_rows() != offsets.back()) return false;
    for (int g = 0; g < out.num_row_groups(); ++g)
        if (out.rg_offset(g) != offsets[static_cast<size_t>(g)]) return false;
    // Some writers put a million rows into a row group, too many for one lane
    // at a time.
    fast::share_pages(out, 128 << 10, 64 << 10);
    return true;
}

// Decode every row of the planned fields with the page readers of this
// library. leave(column, row group) gets the chunks that libparquet has to read.
template<class Leave>
void decode_pages([[maybe_unused]] ma_context* ctx, const fast::MappedParquet& file,
                  const std::vector<Projection>& plan, Leave&& leave) {
    // Lanes decode these fields, one column of one row group at a time.
    std::vector<const Projection*> fields;
    std::vector<int> columns;
#ifdef MA_ENABLE_METAL
    // Numbers that stay as they are can go straight to their place, from the
    // GPU as well.
    het::JobList direct;
    std::vector<MTL::Buffer*> outputs;
    const bool large = file.num_rows() >= 65536 && storage_kind(ctx) == MA_BUFFER_METAL;
#endif
    for (const auto& p : plan) {
#ifdef MA_ENABLE_METAL
        if (large && !is_string(p) && !p.years && p.divisor == 1) {
            const uint64_t address = gpu::address(p.values.get(), ctx);
            if (!direct.add(file, p.index, {is_i64(p) ? 8u : 4u, p.data, address})) {
                for (int g = 0; g < file.stored_groups(); ++g) leave(p.index, g);
            } else if (address) {
                outputs.push_back(gpu::resource(p.values.get(), ctx));
            }
            continue;
        }
#endif
        fields.push_back(&p);
        columns.push_back(p.index);
    }
    const int tasks = static_cast<int>(fields.size()) * file.num_row_groups();
    const unsigned lanes = std::min(static_cast<unsigned>(tasks),
                                    parallel::choose_lanes(static_cast<uint64_t>(file.num_rows()) * fields.size()));
    fast::RowGroupStream<> stream;
    const auto decode_fields = [&](auto&& take) {
        std::vector<int32_t> codes;
        stream.run(
            [&](fast::RowGroupRequest& request) {
                const int task = take();
                if (task >= tasks) return false;
                const int count = static_cast<int>(columns.size());
                request = {&file, file.nth(task / count), std::span(columns).subspan(static_cast<size_t>(task % count), 1)};
                return true;
            },
            [&](const fast::RowGroupRequest& request, fast::RowGroupPages& pages) {
                const Projection& p = *fields[static_cast<size_t>(request.columns.data() - columns.data())];
                const fast::RowRange rows = file.range(request.row_group);
                if (!read_rows(file, rows, p, file.first_row(rows), p.data, p.bits, pages, codes)) leave(p.index, rows.group);
            });
    };
    std::atomic<int> next{0};
#ifdef MA_ENABLE_METAL
    if (auto jobs = direct.build(); !jobs.empty()) {
        // A chunk of 64 Ki rows takes about 6 us with every core busy.
        const double other_us = 6.0 * static_cast<double>(fields.size()) * static_cast<double>(file.num_rows()) / 65536;
        het::DecodeWave wave(ctx, std::move(jobs), outputs, other_us, [&](const het::PageJob& job, fast::RowGroupPages& pages) {
            const auto read = [&]<class T>(T* dest) {
                return fast::read_rg_mapped<T>(file, job.range(), job.column, dest, pages, [](T value, bool&) { return value; });
            };
            const bool wide = job.bytes == static_cast<uint64_t>(job.rows) * 8;
            if (!(wide ? read(reinterpret_cast<int64_t*>(job.host)) : read(reinterpret_cast<int32_t*>(job.host))))
                leave(job.column, job.row_group);
            return true;
        });
        wave.run(lanes, [&](unsigned) { decode_fields([&] { return wave.next(next, tasks); }); });
        if (!wave.finish()) throw Error(MA_EBACKEND, "Parquet page decoding failed");
        return;
    }
#endif
    parallel::run_lanes(lanes, [&](unsigned) { decode_fields([&] { return next.fetch_add(1, std::memory_order_relaxed); }); });
}

// Decode every row of the planned fields. 'pages' is null if libparquet has
// to read them all.
void decode(ma_context* ctx, parquet::ParquetFileReader& file, const fast::MappedParquet* pages,
            const std::vector<Projection>& plan, const std::vector<int64_t>& offsets) {
    if (!offsets.back()) return;
    const size_t groups = offsets.size() - 1;
    std::vector<uint8_t> left(plan.size() * groups, !pages); // for libparquet
    if (pages) decode_pages(ctx, *pages, plan, [&](int column, int group) {
        for (size_t c = 0; c < plan.size(); ++c)
            if (plan[c].index == column)
                std::atomic_ref<uint8_t>(left[c * groups + static_cast<size_t>(group)]).store(1, std::memory_order_relaxed);
    });
    std::vector<std::pair<size_t, size_t>> chunks;
    for (size_t g = 0; g < groups; ++g)
        for (size_t c = 0; c < plan.size(); ++c)
            if (left[c * groups + g] && offsets[g + 1] > offsets[g]) chunks.emplace_back(g, c);
    std::atomic<size_t> next{0};
    parallel::run_lanes(static_cast<unsigned>(std::min<size_t>(chunks.size(), parallel::hardware_lanes())), [&](unsigned) {
        for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < chunks.size();) {
            const auto [g, c] = chunks[i];
            const auto group = file.RowGroup(static_cast<int>(g));
            read_chunk(*group, plan[c], offsets[g + 1] - offsets[g], offsets[g], plan[c].data, plan[c].bits);
        }
    });
}

// ---- filtered scans -------------------------------------------------------------
//
// Each row group, or piece of a large one, first decodes its filter columns
// into per-lane scratch and selects the passing rows. A group without
// survivors decodes nothing more. The other outputs are then gathered for
// those rows only, plain pages straight from the decompressed page. A final
// parallel copy places each group's rows after a prefix sum. Every needed
// page is still decompressed: Zstd cannot skip within a page, so the saving
// is in what is written and in the much smaller tables later operators
// receive.

inline unsigned bit(const uint8_t* bits, uint64_t i) { return (bits[i >> 3] >> (i & 7)) & 1u; }
// 1 when a row has no validity bitmap or its bit is set.
inline unsigned present(const uint8_t* valid, uint64_t i) { return valid ? bit(valid, i) : 1u; }

// One field of one row group, decoded with its transform applied.
struct Scratch {
    std::vector<int64_t> i64;
    std::vector<int32_t> i32;   // int32, dates, years and label codes
    std::vector<uint8_t> bits;  // Boolean predicate results
    std::vector<uint8_t> valid; // label code validity
    int group = -1;

    // Make room. Return where values or results and label validity go.
    std::pair<uint8_t*, uint8_t*> prepare(const Projection& p, int64_t rows) {
        const auto bitmap = static_cast<size_t>(cpu::bitmap_bytes(static_cast<uint64_t>(rows)));
        if (is_string(p) && !p.predicate.codes()) {
            bits.assign(bitmap, 0);
            return {bits.data(), nullptr};
        }
        if (is_i64(p)) {
            i64.resize(static_cast<size_t>(rows));
            return {reinterpret_cast<uint8_t*>(i64.data()), nullptr};
        }
        if (is_string(p)) valid.assign(bitmap, 0);
        i32.resize(static_cast<size_t>(rows));
        return {reinterpret_cast<uint8_t*>(i32.data()), valid.data()};
    }
};

// Keep the selected rows that pass. The first term scans every row. Both
// loops compact without branches.
template<class Keep>
int64_t refine(uint32_t* sel, int64_t count, bool all, int64_t rows, Keep keep) {
    int64_t kept = 0;
    if (all) {
        for (int64_t i = 0; i < rows; ++i) {
            sel[kept] = static_cast<uint32_t>(i);
            kept += keep(static_cast<uint32_t>(i));
        }
    } else {
        for (int64_t j = 0; j < count; ++j) {
            const auto i = sel[j];
            sel[kept] = i;
            kept += keep(i);
        }
    }
    return kept;
}

template<class F>
void with_compare(int32_t op, F f) {
    switch (op) {
    case compare_eq: f([](int64_t a, int64_t b) { return a == b; }); break;
    case compare_ne: f([](int64_t a, int64_t b) { return a != b; }); break;
    case compare_lt: f([](int64_t a, int64_t b) { return a < b; }); break;
    case compare_le: f([](int64_t a, int64_t b) { return a <= b; }); break;
    case compare_gt: f([](int64_t a, int64_t b) { return a > b; }); break;
    default: f([](int64_t a, int64_t b) { return a >= b; }); break;
    }
}

// Call f with the typed values of a numeric or label-code scratch.
template<class F>
void with_values(const Projection& p, const Scratch& s, F f) {
    if (!is_string(p) && is_i64(p)) f(s.i64.data());
    else f(s.i32.data());
}

int64_t apply_term(const Term& t, const std::vector<Projection>& plan, const std::vector<Scratch>& scratch,
                   uint32_t* sel, int64_t count, bool all, int64_t rows) {
    const auto& p = plan[static_cast<size_t>(t.field)];
    const auto& s = scratch[static_cast<size_t>(t.field)];
    const uint8_t* valid = p.predicate.codes() ? s.valid.data() : nullptr;
    if (t.op == term_true || t.op == term_false) {
        const bool want = t.op == term_true;
        const uint8_t* bits = s.bits.data();
        return refine(sel, count, all, rows, [&](uint32_t i) { return bit(bits, i) == unsigned(want); });
    }
    if (t.op == term_valid) return refine(sel, count, all, rows, [&](uint32_t i) { return bit(valid, i); });
    int64_t kept = 0;
    with_values(p, s, [&](const auto* a) {
        if (t.op == term_in_set) {
            const auto lo = t.scalar;
            const auto span = t.span;
            const uint8_t* bits = t.bits;
            kept = refine(sel, count, all, rows, [&](uint32_t i) {
                const auto k = static_cast<uint64_t>(static_cast<int64_t>(a[i]) - lo);
                const bool inside = k < span;
                return unsigned(inside) & bit(bits, inside ? k : 0) & present(valid, i);
            });
        } else if (t.other < 0) {
            with_compare(t.op, [&](auto cmp) {
                kept = refine(sel, count, all, rows, [&](uint32_t i) {
                    return unsigned(cmp(static_cast<int64_t>(a[i]), t.scalar)) & present(valid, i);
                });
            });
        } else {
            const auto& q = plan[static_cast<size_t>(t.other)];
            const auto& r = scratch[static_cast<size_t>(t.other)];
            const uint8_t* rvalid = q.predicate.codes() ? r.valid.data() : nullptr;
            with_values(q, r, [&](const auto* b) {
                with_compare(t.op, [&](auto cmp) {
                    kept = refine(sel, count, all, rows, [&](uint32_t i) {
                        return unsigned(cmp(static_cast<int64_t>(a[i]), static_cast<int64_t>(b[i]))) &
                               present(valid, i) & present(rvalid, i);
                    });
                });
            });
        }
    });
    return kept;
}

// Gather the selected rows of a number column. False unless all of its rows
// are in plain pages.
template<class T>
bool gather_plain(const fast::MappedParquet& file, const fast::RowRange& rows, const Projection& p,
                  std::span<const uint32_t> sel, T* dest, fast::RowGroupPages& pages) {
    const fast::ColumnView view = pages.get(file, rows, p.index);
    if (!view || fast::value_width(file.column(p.index)) != sizeof(T)) return false;
    for (const auto& part : view.parts)
        if (!part.plain) return false;
    size_t k = 0;
    int64_t first = 0;
    for (const auto& part : view.parts) {
        for (; k < sel.size() && sel[k] < first + part.rows; ++k) dest[k] = fast::load_value<T>(part.data, sel[k] - first);
        first += part.rows;
    }
    transform(p, dest, static_cast<int64_t>(sel.size()));
    return true;
}

// Rows of one group that pass, gathered per output: typed values for
// numeric fields, or one int32 per row for string fields (the label code,
// 0 for true, -1 for false or null).
struct Pieces {
    std::vector<int64_t> counts;
    std::vector<std::vector<std::vector<uint8_t>>> values; // [group][output]
};

// A single pass decodes each group's filter fields, selects its rows and
// gathers them from every output, so a group is finished in one visit.
// Nothing if libparquet has to read a field for a piece of a row group.
std::optional<Pieces> filter_groups(parquet::ParquetFileReader& file, const fast::MappedParquet* source,
                                    const std::vector<Projection>& plan, const std::vector<int64_t>& offsets,
                                    std::span<const Term> terms, size_t outputs) {
    const int groups = source ? source->num_row_groups() : static_cast<int>(offsets.size()) - 1;
    Pieces out;
    out.counts.assign(static_cast<size_t>(groups), 0);
    out.values.assign(static_cast<size_t>(groups), std::vector<std::vector<uint8_t>>(outputs));
    // A whole() column used by a predicate must be exact even if another
    // predicate rejects an entire group. Output-only decimals can wait.
    std::vector<size_t> whole_inputs;
    for (const auto& t : terms) {
        for (const auto index : {t.field, t.other})
            if (index >= 0 && plan[static_cast<size_t>(index)].divisor != 1)
                whole_inputs.push_back(static_cast<size_t>(index));
    }
    std::atomic<int> next{0};
    std::atomic<bool> refused{false};
    parallel::run_lanes(std::min<unsigned>(static_cast<unsigned>(std::max(groups, 1)), parallel::hardware_lanes()),
                        [&](unsigned) {
        fast::RowGroupPages pages;
        std::vector<int32_t> codes;
        std::vector<Scratch> scratch(plan.size());
        std::vector<uint32_t> sel;
        while (!refused.load(std::memory_order_relaxed)) {
            const int task = next.fetch_add(1, std::memory_order_relaxed);
            if (task >= groups) break;
            const int g = source ? source->nth(task) : task;
            const auto stored = [&](int i) { return offsets[static_cast<size_t>(i) + 1] - offsets[static_cast<size_t>(i)]; };
            const fast::RowRange range = source ? source->range(g) : fast::RowRange{g, 0, stored(g)};
            const int64_t rows = range.rows;
            if (!rows) continue;
            std::shared_ptr<parquet::RowGroupReader> group;
            auto read_field = [&](size_t f, const Projection& field) {
                if (scratch[f].group == g) return true;
                const auto [data, bits] = scratch[f].prepare(field, rows);
                if (!source || !read_rows(*source, range, field, 0, data, bits, pages, codes)) {
                    if (rows != stored(range.group)) {
                        refused = true;
                        return false;
                    }
                    if (!group) group = file.RowGroup(range.group);
                    read_chunk(*group, field, rows, 0, data, bits);
                }
                pages.clear();
                scratch[f].group = g;
                return true;
            };
            const auto ensure = [&](size_t f) { return read_field(f, plan[f]); };
            for (size_t f : whole_inputs)
                if (!ensure(f)) return;
            sel.resize(static_cast<size_t>(rows));
            int64_t count = rows;
            bool all = true;
            for (const auto& t : terms) {
                if (!ensure(static_cast<size_t>(t.field)) || (t.other >= 0 && !ensure(static_cast<size_t>(t.other)))) return;
                count = apply_term(t, plan, scratch, sel.data(), count, all, rows);
                all = false;
                if (!count) break;
            }
            out.counts[static_cast<size_t>(g)] = count;
            if (!count) continue;
            const std::span<const uint32_t> passing(sel.data(), static_cast<size_t>(count));
            for (size_t j = 0; j < outputs; ++j) {
                const auto& p = plan[j];
                auto& kept = out.values[static_cast<size_t>(g)][j];
                if (is_string(p)) {
                    if (!ensure(j)) return;
                    const auto& s = scratch[j];
                    kept.resize(passing.size() * sizeof(int32_t));
                    auto* results = reinterpret_cast<int32_t*>(kept.data());
                    for (const auto i : passing) {
                        *results++ = p.predicate.codes() ? (bit(s.valid.data(), i) ? s.i32[i] : -1)
                                                         : (bit(s.bits.data(), i) ? 0 : -1);
                    }
                    continue;
                }
                kept.resize(passing.size() * (is_i64(p) ? 8 : 4));
                if (scratch[j].group != g && source) {
                    const bool direct = is_i64(p)
                        ? gather_plain(*source, range, p, passing, reinterpret_cast<int64_t*>(kept.data()), pages)
                        : gather_plain(*source, range, p, passing, reinterpret_cast<int32_t*>(kept.data()), pages);
                    if (direct) {
                        pages.clear();
                        continue;
                    }
                }
                // Like gather_plain, decode the coefficients first and apply
                // whole() only to survivors. A filter input is already exact.
                const bool defer = p.divisor != 1 && scratch[j].group != g;
                if (defer) {
                    Projection unscaled{};
                    unscaled.index = p.index;
                    unscaled.field = p.field;
                    if (!read_field(j, unscaled)) return;
                } else if (!ensure(j)) return;
                with_values(p, scratch[j], [&](const auto* a) {
                    auto* dest = reinterpret_cast<std::remove_cv_t<std::remove_pointer_t<decltype(a)>>*>(kept.data());
                    for (const auto i : passing) *dest++ = a[i];
                });
                if (defer) transform(p, reinterpret_cast<int64_t*>(kept.data()), count);
            }
        }
    });
    if (refused) return std::nullopt;
    return out;
}

// Place every group's rows at its prefix-sum offset in the final buffers.
void assemble(std::vector<Projection>& plan, size_t outputs, Pieces& pieces, const std::vector<int64_t>& base) {
    const auto groups = static_cast<int64_t>(pieces.counts.size());
    std::atomic<int64_t> next{0};
    parallel::run_lanes(std::min<unsigned>(static_cast<unsigned>(std::max<int64_t>(groups, 1)),
                                           parallel::hardware_lanes()), [&](unsigned) {
        for (;;) {
            const int64_t g = next.fetch_add(1, std::memory_order_relaxed);
            if (g >= groups) break;
            const int64_t count = pieces.counts[static_cast<size_t>(g)];
            if (!count) continue;
            for (size_t j = 0; j < outputs; ++j) {
                auto& p = plan[j];
                auto& kept = pieces.values[static_cast<size_t>(g)][j];
                if (is_string(p)) {
                    const auto* codes = reinterpret_cast<const int32_t*>(kept.data());
                    const bool labels = p.predicate.codes();
                    write_matches(base[static_cast<size_t>(g)], count, labels ? p.bits : p.data,
                                  labels ? reinterpret_cast<int32_t*>(p.data) : nullptr,
                                  [&](int64_t k) { return codes[k]; });
                } else {
                    const size_t width = is_i64(p) ? 8 : 4;
                    std::memcpy(p.data + static_cast<size_t>(base[static_cast<size_t>(g)]) * width, kept.data(),
                                kept.size());
                }
                std::vector<uint8_t>().swap(kept);
            }
        }
    });
}

void check_terms(std::span<const Term> terms, const std::vector<Projection>& plan) {
    const auto fields = static_cast<int32_t>(plan.size());
    auto numeric = [&](int32_t f) { return !is_string(plan[static_cast<size_t>(f)]) ||
                                           plan[static_cast<size_t>(f)].predicate.codes(); };
    for (const auto& t : terms) {
        if (t.field < 0 || t.field >= fields || t.other >= fields || t.other < -1)
            throw Error(MA_EINVAL, "filter term refers to a missing field");
        const auto& p = plan[static_cast<size_t>(t.field)];
        switch (t.op) {
        case term_true:
        case term_false:
            if (!is_string(p) || p.predicate.codes() || t.other != -1)
                throw Error(MA_EINVAL, "Boolean filter terms need a Boolean string predicate");
            break;
        case term_valid:
            if (!p.predicate.codes() || t.other != -1) throw Error(MA_EINVAL, "validity terms need label codes");
            break;
        case term_in_set:
            if (!numeric(t.field) || t.other != -1 || !t.bits || !t.span)
                throw Error(MA_EINVAL, "set terms need an integer field and a nonempty bitmap");
            break;
        default:
            if (t.op < compare_eq || t.op > compare_ge || !numeric(t.field) || (t.other >= 0 && !numeric(t.other)))
                throw Error(MA_EINVAL, "comparison terms need integer fields");
        }
    }
}

void read_impl(ma_context* ctx, const char* path, const Request* fields, int32_t count, int32_t outputs,
               const Term* terms, int32_t num_terms, ma_table** out) {
    if (!path || !fields || count <= 0 || outputs <= 0 || outputs > count || num_terms < 0 ||
        (num_terms && !terms) || !out)
        throw Error(MA_EINVAL, "invalid Parquet request");
    auto file = parquet::ParquetFileReader::OpenFile(path, /*memory_map=*/false);
    auto meta = file->metadata();
    const auto rows = meta->num_rows();
    if (rows < 0) throw Error(MA_EINVAL, "negative Parquet row count");
    std::shared_ptr<arrow::Schema> input;
    check(parquet::arrow::FromParquetSchema(meta->schema(), parquet::ArrowReaderProperties{},
                                           meta->key_value_metadata(), &input));
    if (input->num_fields() != meta->num_columns())
        throw Error(MA_ENOTSUP, "nested Parquet schema requires PyArrow");
    std::vector<Projection> columns;
    for (int i = 0; i < count; ++i) columns.push_back(plan(fields[i], *input, *meta->schema()));
    const std::span<const Term> filter(terms, static_cast<size_t>(num_terms));
    check_terms(filter, columns);
    const auto shown = static_cast<size_t>(outputs);
    auto root = output_schema(std::span<const Projection>(columns.data(), shown), *input);
    std::vector<int64_t> offsets{0};
    for (int g = 0; g < meta->num_row_groups(); ++g) {
        const auto n = meta->RowGroup(g)->num_rows();
        if (n < 0 || n > rows - offsets.back()) throw Error(MA_EINVAL, "invalid Parquet row count");
        offsets.push_back(offsets.back() + n);
    }
    if (offsets.back() != rows) throw Error(MA_EINVAL, "Parquet row groups disagree with file length");
    fast::MappedParquet opened;
    const auto* const source = open_pages(path, meta->num_columns(), offsets, opened) ? &opened : nullptr;
    int64_t kept = rows;
    if (filter.empty()) {
        allocate(ctx, std::span<Projection>(columns.data(), shown), *root, static_cast<uint64_t>(rows));
        columns.resize(shown);
        decode(ctx, *file, source, columns, offsets);
    } else {
        auto pieces = filter_groups(*file, source, columns, offsets, filter, shown);
        if (!pieces) {
            // libparquet only reads whole row groups.
            fast::share_pages(opened, INT64_MAX, 1);
            pieces = filter_groups(*file, source, columns, offsets, filter, shown);
        }
        std::vector<int64_t> base(pieces->counts.size() + 1, 0);
        for (size_t g = 0; g < pieces->counts.size(); ++g) base[g + 1] = base[g] + pieces->counts[g];
        kept = base.back();
        allocate(ctx, std::span<Projection>(columns.data(), shown), *root, static_cast<uint64_t>(kept));
        if (kept) assemble(columns, shown, *pieces, base);
    }
    std::vector<ChunkedPtr> result;
    for (size_t i = 0; i < shown; ++i) {
        auto& p = columns[i];
        // Strings without a label are null.
        const auto rows_kept = static_cast<uint64_t>(kept);
        const auto nulls = p.validity ? static_cast<int64_t>(rows_kept - cpu::count_set(p.bits, 0, rows_kept)) : 0;
        if (!nulls) p.validity.reset();
        auto field = root->children[i];
        auto arr = result_array(ctx, field, kept, nulls, std::move(p.validity), std::move(p.values));
        result.push_back(make_chunked(ctx, field, {arr}));
    }
    *out = make_table(ctx, root, std::move(result), kept, {}).release();
}
} // namespace

// Read every row of the requested fields.
extern "C" ma_status metal_arrow_read_parquet(ma_context* ctx, const char* path,
                                             const Request* fields, int32_t count, ma_table** out) {
    return api(ctx, [&] { read_impl(ctx, path, fields, count, count, nullptr, 0, out); });
}

// Read the rows passing every term. The first 'outputs' fields form the
// result; later fields are decoded only to evaluate terms.
extern "C" ma_status metal_arrow_read_parquet_where(ma_context* ctx, const char* path, const Request* fields,
                                                   int32_t count, int32_t outputs, const Term* terms,
                                                   int32_t num_terms, ma_table** out) {
    return api(ctx, [&] { read_impl(ctx, path, fields, count, outputs, terms, num_terms, out); });
}

} // namespace ma::parquet_scan
