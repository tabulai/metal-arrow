// Optional local reader. Only this library depends on Arrow C++ and Parquet.
#include "ma/detail/cpu.hpp"
#include "ma/detail/keys.hpp"
#include "numbers.hpp"
#include "pages.hpp"
#include "strings.hpp"
#ifdef MA_ENABLE_METAL
#include "zstd_het.hpp"
#endif

#include <arrow/c/bridge.h>
#include <arrow/io/file.h>
#include <arrow/type.h>
#include <parquet/arrow/schema.h>
#include <parquet/properties.h>

#include <array>
#include <cstdlib>
#include <atomic>
#include <cstring>
#include <span>
#include <type_traits>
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
    int64_t nulls = 0;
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
        if (type->id() != arrow::Type::DECIMAL128 || storage != parquet::Type::INT64)
            throw Error(MA_ENOTSUP, "expected an INT64-backed decimal");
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

// Keep the common cents-to-units divisor constant for vectorization. Never
// silently truncate a fractional value. Unscaled decimals need no loop.
inline void divide_exact(int64_t* values, int64_t count, int64_t divisor) {
    bool fraction = false;
    for (int64_t i = 0; i < count; ++i) {
        fraction |= (values[i] % divisor) != 0;
        values[i] /= divisor;
    }
    if (fraction) throw Error(MA_EINVAL, "whole decimal conversion would lose fractional digits");
}

template<class Reader, class T>
void read_numbers(Reader& reader, T* dest, int64_t rows, int64_t divisor) {
    constexpr int64_t batch = 16384;
    std::array<int16_t, batch> levels;
    const auto level = reader.descr()->max_definition_level();
    for (int64_t done = 0; done < rows;) {
        const auto limit = std::min(rows - done, batch);
        int64_t count = 0;
        auto* out = dest + done;
        const auto n = reader.ReadBatch(limit, level ? levels.data() : nullptr, nullptr, out, &count);
        if (n <= 0 || n > limit) throw Error(MA_EINVAL, "invalid Parquet numeric batch length");
        if (n != count || (level && !all_defined(levels.data(), n)))
            throw Error(MA_ENOTSUP, "nullable Parquet data requires PyArrow");
        if constexpr (std::is_same_v<T, int64_t>) {
            if (divisor == 100) divide_exact(out, n, 100);
            else if (divisor != 1) divide_exact(out, n, divisor);
        }
        done += n;
    }
    if (reader.HasNext()) throw Error(MA_EINVAL, "extra rows in Parquet numeric column");
}

bool is_i64(const Projection& p) { return p.field->type()->id() == arrow::Type::INT64; }
bool is_string(const Projection& p) { return !p.predicate.op.empty(); }

// Keep the common cents-to-units divisor constant for vectorization, as
// divide_exact does, and convert days to years in place.
template<class T>
void convert(T* values, int64_t count, int64_t divisor, bool years) {
    if constexpr (std::is_same_v<T, int64_t>) {
        if (divisor == 100) divide_exact(values, count, 100);
        else if (divisor != 1) divide_exact(values, count, divisor);
    } else {
        if (years) numbers::years_in_place(values, count);
    }
}

// Fully defined PLAIN V1 data pages of a flat int32 or int64 column. With a
// selection, gather those rows into dest[0, count); without one, copy every
// row. Returns false for other layouts; dest is then rewritten by the caller.
template<class T>
bool plain_pages(const std::vector<pages::Page>& found, int16_t max_def, int64_t rows, const uint32_t* sel,
                 int64_t count, T* dest, int64_t divisor, bool years) {
    using parquet::Encoding;
    if (max_def > 1) return false;
    int64_t first = 0, k = 0;
    std::array<int16_t, 4096> levels;
    for (const auto& page : found) {
        if (page.kind != pages::Kind::data || page.encoding != Encoding::PLAIN) return false;
        const int64_t values = page.values;
        const uint8_t* data = page.data;
        int64_t size = page.size;
        if (values < 0 || values > rows - first) return false;
        if (max_def == 1) {
            if (page.levels != Encoding::RLE) return false;
            parquet::LevelDecoder decoder;
            const int skip = decoder.SetData(Encoding::RLE, 1, static_cast<int>(values), data, static_cast<int32_t>(size));
            if (skip < 4 || skip > size) return false;
            for (int64_t done = 0; done < values;) {
                const int n = static_cast<int>(std::min<int64_t>(values - done, levels.size()));
                if (decoder.Decode(n, levels.data()) != n || !all_defined(levels.data(), n)) return false;
                done += n;
            }
            data += skip;
            size -= skip;
        }
        if (size != values * static_cast<int64_t>(sizeof(T))) return false;
        if (!sel) {
            std::memcpy(dest + first, data, static_cast<size_t>(size));
            convert(dest + first, values, divisor, years);
        } else {
            const int64_t begin = k;
            for (; k < count && sel[k] < first + values; ++k)
                std::memcpy(dest + k, data + (sel[k] - first) * sizeof(T), sizeof(T));
            convert(dest + begin, k - begin, divisor, years);
        }
        first += values;
    }
    return first == rows && (!sel || k == count);
}

// A lane's access to column chunks: the bundled Zstd page reader when the
// file opened for it, otherwise libparquet alone.
struct Lane {
    arrow::io::RandomAccessFile* file = nullptr;
    pages::Reader pages;
};

// Load one column chunk through the bundled decompressor, or return null.
const std::vector<pages::Page>* fast_pages(Lane& lane, parquet::RowGroupReader& group, int column) {
    if (!lane.file) return nullptr;
    const auto* desc = group.metadata()->schema()->Column(column);
    if (desc->max_repetition_level() || desc->max_definition_level() > 1) return nullptr;
    return lane.pages.load(*lane.file, *group.metadata()->ColumnChunk(column)) ? &lane.pages.pages() : nullptr;
}

template<class T>
bool fast_numbers(Lane& lane, parquet::RowGroupReader& group, const Projection& p, int64_t rows, T* dest) {
    const auto* found = fast_pages(lane, group, p.index);
    if (!found) return false;
    const auto meta = group.metadata()->ColumnChunk(p.index);
    const auto* desc = group.metadata()->schema()->Column(p.index);
    const int64_t divisor = std::is_same_v<T, int64_t> ? p.divisor : 1;
    if (meta->has_dictionary_page())
        return numbers::dictionary_layout(*meta, *desc) && numbers::read_dictionary(*found, rows, dest, divisor, p.years);
    return plain_pages(*found, desc->max_definition_level(), rows, nullptr, rows, dest, divisor, p.years);
}

// Label misses, or -1 when libparquet must decode this chunk.
int64_t fast_strings(Lane& lane, parquet::RowGroupReader& group, const Projection& p, int64_t rows, int64_t offset,
                     uint8_t* output, uint8_t* validity) {
    const auto* desc = group.metadata()->schema()->Column(p.index);
    if (desc->physical_type() != parquet::Type::BYTE_ARRAY) return -1;
    const auto* found = fast_pages(lane, group, p.index);
    if (!found) return -1;
    const auto meta = group.metadata()->ColumnChunk(p.index);
    if (meta->has_dictionary_page()) {
        if (!string_dictionary_layout(*meta, *desc) || found->size() != 2) return -1;
        return decode_dictionary_strings((*found)[0], (*found)[1], desc, rows, offset, p.predicate, output, validity);
    }
    return plain_strings(*found, desc->max_definition_level(), rows, offset, p.predicate, output, validity);
}

// Decode one field of one row group with its transform. Numbers go to
// data starting at row offset; string predicates write results and label
// validity at offset. Returns the label misses of a code-producing field.
int64_t decode_into(Lane& lane, parquet::RowGroupReader& group, const Projection& p, int64_t rows, int64_t offset,
                    uint8_t* data, uint8_t* bits) {
    if (is_string(p)) {
        check_predicate(p.predicate);
        const auto nulls = fast_strings(lane, group, p, rows, offset, data, bits);
        return nulls >= 0 ? nulls : read_strings(group, p.index, rows, offset, p.predicate, data, bits);
    }
    if (is_i64(p)) {
        auto* dest = reinterpret_cast<int64_t*>(data) + offset;
        if (!fast_numbers(lane, group, p, rows, dest) && !numbers::read_dictionary(group, p.index, rows, dest, p.divisor))
            read_numbers(static_cast<parquet::Int64Reader&>(*group.Column(p.index)), dest, rows, p.divisor);
    } else {
        auto* dest = reinterpret_cast<int32_t*>(data) + offset;
        if (!fast_numbers(lane, group, p, rows, dest) && !numbers::read_dictionary(group, p.index, rows, dest, 1, p.years)) {
            read_numbers(static_cast<parquet::Int32Reader&>(*group.Column(p.index)), dest, rows, 1);
            if (p.years) numbers::years_in_place(dest, rows);
        }
    }
    return 0;
}

// Split only unfiltered, fixed-width scans. Leave filters, strings, calendar
// conversion, and non-trivial decimal transforms on the shared page reader.
void decode([[maybe_unused]] ma_context* ctx, [[maybe_unused]] const char* path,
            parquet::ParquetFileReader& file, arrow::io::RandomAccessFile* source,
            std::vector<Projection>& plan, int64_t rows) {
    const int groups = file.metadata()->num_row_groups();
    std::vector<int64_t> offsets{0};
    for (int i = 0; i < groups; ++i) {
        auto n = file.metadata()->RowGroup(i)->num_rows();
        if (n < 0 || n > rows - offsets.back()) throw Error(MA_EINVAL, "invalid Parquet row count");
        offsets.push_back(offsets.back() + n);
    }
    if (offsets.back() != rows) throw Error(MA_EINVAL, "Parquet row groups disagree with file length");
    if (!rows) return;
    // Who decodes a column chunk. Without a direct route, `routes` is empty and libparquet reads all.
    enum Route : uint8_t { library, direct, refused };
    std::vector<uint8_t> routes;
    // Lanes look at the entries of others while a direct one may become refused.
    auto route_of = [&](size_t column, size_t row_group) { return std::atomic_ref<uint8_t>(routes[column * groups + row_group]); };
    const unsigned lanes = std::min<unsigned>(groups, parallel::hardware_lanes());
    auto decode_lane = [&](std::atomic<int64_t>& next, Route route) {
        Lane lane{source, {}};
        for (;;) {
            const int64_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= groups) break;
            const auto start = offsets[i], n = offsets[i + 1] - start;
            if (!n) continue;
            std::shared_ptr<parquet::RowGroupReader> group;
            for (size_t c = 0; c < plan.size(); ++c) {
                if (!routes.empty() && route_of(c, size_t(i)).load(std::memory_order_relaxed) != route) continue;
                if (!group) group = file.RowGroup(static_cast<int>(i));
                auto& p = plan[c];
                const auto nulls = decode_into(lane, *group, p, n, start, p.data, p.bits);
                if (nulls) std::atomic_ref<int64_t>(p.nulls).fetch_add(nulls, std::memory_order_relaxed);
            }
        }
    };
    auto decode_groups = [&](Route route) {
        std::atomic<int64_t> next{0};
        parallel::run_lanes(lanes, [&](unsigned) { decode_lane(next, route); });
    };

#ifdef MA_ENABLE_METAL
    // Parsing the footer again only pays off on large scans.
    // Require agreement with libparquet on row ranges before writing buffers.
    fast::MappedParquet mp;
    if (source && rows >= 65536 && storage_kind(ctx) == MA_BUFFER_METAL &&
        mp.open_file(path) && mp.num_rows() == rows && mp.num_row_groups() == groups &&
        mp.num_columns() == file.metadata()->num_columns()) {
        for (int i = 0; i < groups; ++i)
            if (mp.rg_offset(i) != offsets[i]) return decode_groups(library);

        std::vector<uint64_t> addresses(plan.size());
        std::vector<MTL::Buffer*> resources;
        for (size_t c = 0; c < plan.size(); ++c) {
            auto& p = plan[c];
            if (is_string(p) || p.years || p.divisor != 1) continue;
            addresses[c] = gpu::address(p.values.get(), ctx);
            if (addresses[c]) resources.push_back(gpu::resource(p.values.get(), ctx));
        }
        if (resources.empty()) return decode_groups(library);
        // Chunks whose footer entry allows one plain page. The others share their threads.
        routes.resize(plan.size() * groups, library);
        std::vector<het::PageJob> jobs;
        jobs.reserve(routes.size());
        for (size_t c = 0; c < plan.size(); ++c) {
            if (!addresses[c]) continue;
            for (int g = 0; g < groups; ++g) {
                auto job = het::page_job(mp, g, plan[c].index, is_i64(plan[c]) ? 8 : 4, plan[c].data, addresses[c]);
                if (!job.stored) continue;
                job.column = static_cast<int>(c);
                jobs.push_back(job);
                routes[c * groups + g] = direct;
            }
        }
        if (!jobs.empty()) {
            // libparquet takes about 6 us per chunk of 64 Ki rows with every core busy.
            const double other_us = 6.0 * static_cast<double>(routes.size() - jobs.size()) * rows / groups / 65536;
            // It also reads the pages that turn out differently, for example with nulls.
            std::atomic<bool> any_refused{false};
            het::DecodeWave wave(ctx, std::move(jobs), resources, other_us, [&](const het::PageJob& job) {
                route_of(size_t(job.column), size_t(job.row_group)).store(refused, std::memory_order_relaxed);
                any_refused = true;
                return true;
            });
            std::atomic<int64_t> next{0};
            wave.run(lanes, [&](unsigned) { decode_lane(next, library); });
            if (!wave.finish()) throw Error(MA_EBACKEND, "Parquet page decoding failed");
            if (any_refused.load()) decode_groups(refused);
            return;
        }
    }
#endif
    decode_groups(library);
}

// ---- filtered scans -------------------------------------------------------------
//
// Each row group first decodes its filter columns into per-lane scratch and
// selects the passing rows. A group without survivors decodes nothing more.
// The other outputs are then gathered for those rows only, plain pages
// straight from the decompressed page. A final parallel copy places each
// group's rows after a prefix sum. Every needed page is still decompressed:
// Zstd cannot skip within a page, so the saving is in what is written and
// in the much smaller tables later operators receive.

inline unsigned bit(const uint8_t* bits, uint64_t i) { return (bits[i >> 3] >> (i & 7)) & 1u; }
// 1 when a row has no validity bitmap or its bit is set.
inline unsigned present(const uint8_t* valid, uint64_t i) { return valid ? bit(valid, i) : 1u; }

// One field of one row group, decoded with its transform applied.
struct Scratch {
    std::vector<int64_t> i64;
    std::vector<int32_t> i32;   // int32, dates, years and label codes
    std::vector<uint8_t> bits;  // Boolean predicate results
    std::vector<uint8_t> valid; // label code validity
    int64_t group = -1;
};

void decode_group(Lane& lane, parquet::RowGroupReader& group, const Projection& p, int64_t rows, Scratch& s) {
    const auto bitmap = static_cast<size_t>(cpu::bitmap_bytes(static_cast<uint64_t>(rows)));
    if (is_string(p)) {
        if (p.predicate.codes()) {
            s.i32.resize(static_cast<size_t>(rows));
            s.valid.assign(bitmap, 0);
            decode_into(lane, group, p, rows, 0, reinterpret_cast<uint8_t*>(s.i32.data()), s.valid.data());
        } else {
            s.bits.assign(bitmap, 0);
            decode_into(lane, group, p, rows, 0, s.bits.data(), nullptr);
        }
    } else if (is_i64(p)) {
        s.i64.resize(static_cast<size_t>(rows));
        decode_into(lane, group, p, rows, 0, reinterpret_cast<uint8_t*>(s.i64.data()), nullptr);
    } else {
        s.i32.resize(static_cast<size_t>(rows));
        decode_into(lane, group, p, rows, 0, reinterpret_cast<uint8_t*>(s.i32.data()), nullptr);
    }
}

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

// Gather selected values from PLAIN pages read through libparquet. The
// bundled reader is tried first; this path serves other codecs.
template<class T>
bool gather_plain(parquet::RowGroupReader& group, int column, int64_t rows, const uint32_t* sel, int64_t count,
                  T* dest, int64_t divisor, bool years) {
    if (group.metadata()->ColumnChunk(column)->has_dictionary_page()) return false;
    const auto* desc = group.metadata()->schema()->Column(column);
    if (desc->max_definition_level() > 1 || desc->max_repetition_level()) return false;
    auto reader = group.GetColumnPageReader(column);
    // libparquet decompresses every page into one reused buffer, so copy
    // each page before reading the next. This path is a rare fallback.
    std::vector<std::vector<uint8_t>> held;
    std::vector<pages::Page> found;
    while (auto page = reader->NextPage()) {
        if (page->type() != parquet::PageType::DATA_PAGE) return false;
        const auto& v = static_cast<const parquet::DataPageV1&>(*page);
        held.emplace_back(v.data(), v.data() + v.size());
        found.push_back({pages::Kind::data, v.num_values(), v.encoding(), v.definition_level_encoding(),
                         held.back().data(), static_cast<int64_t>(held.back().size())});
    }
    return plain_pages(found, desc->max_definition_level(), rows, sel, count, dest, divisor, years);
}

// The same gather from pages decompressed by the bundled reader.
template<class T>
bool fast_gather(Lane& lane, parquet::RowGroupReader& group, int column, int64_t rows, const uint32_t* sel,
                 int64_t count, T* dest, int64_t divisor, bool years) {
    if (group.metadata()->ColumnChunk(column)->has_dictionary_page()) return false;
    const auto* found = fast_pages(lane, group, column);
    return found && plain_pages(*found, group.metadata()->schema()->Column(column)->max_definition_level(), rows,
                                sel, count, dest, divisor, years);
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
Pieces filter_groups(parquet::ParquetFileReader& file, arrow::io::RandomAccessFile* source,
                     const std::vector<Projection>& plan, const std::vector<int64_t>& offsets,
                     std::span<const Term> terms, size_t outputs) {
    const int groups = static_cast<int>(offsets.size()) - 1;
    Pieces out;
    out.counts.assign(static_cast<size_t>(groups), 0);
    out.values.assign(static_cast<size_t>(groups), std::vector<std::vector<uint8_t>>(outputs));
    std::atomic<int64_t> next{0};
    parallel::run_lanes(std::min<unsigned>(static_cast<unsigned>(std::max(groups, 1)), parallel::hardware_lanes()),
                        [&](unsigned) {
        Lane lane{source, {}};
        std::vector<Scratch> scratch(plan.size());
        std::vector<uint32_t> sel;
        for (;;) {
            const int64_t g = next.fetch_add(1, std::memory_order_relaxed);
            if (g >= groups) break;
            const int64_t rows = offsets[g + 1] - offsets[g];
            if (!rows) continue;
            auto group = file.RowGroup(static_cast<int>(g));
            auto ensure = [&](size_t f) {
                if (scratch[f].group == g) return;
                decode_group(lane, *group, plan[f], rows, scratch[f]);
                scratch[f].group = g;
            };
            sel.resize(static_cast<size_t>(rows));
            int64_t count = rows;
            bool all = true;
            for (const auto& t : terms) {
                ensure(static_cast<size_t>(t.field));
                if (t.other >= 0) ensure(static_cast<size_t>(t.other));
                count = apply_term(t, plan, scratch, sel.data(), count, all, rows);
                all = false;
                if (!count) break;
            }
            out.counts[static_cast<size_t>(g)] = count;
            if (!count) continue;
            for (size_t j = 0; j < outputs; ++j) {
                const auto& p = plan[j];
                auto& kept = out.values[static_cast<size_t>(g)][j];
                if (is_string(p)) {
                    ensure(j);
                    const auto& s = scratch[j];
                    kept.resize(static_cast<size_t>(count) * sizeof(int32_t));
                    auto* codes = reinterpret_cast<int32_t*>(kept.data());
                    for (int64_t k = 0; k < count; ++k) {
                        const auto i = sel[static_cast<size_t>(k)];
                        codes[k] = p.predicate.codes() ? (bit(s.valid.data(), i) ? s.i32[i] : -1)
                                                       : (bit(s.bits.data(), i) ? 0 : -1);
                    }
                    continue;
                }
                const size_t width = is_i64(p) ? 8 : 4;
                kept.resize(static_cast<size_t>(count) * width);
                if (scratch[j].group != g) {
                    auto gather = [&](auto* dest, int64_t divisor, bool years) {
                        return fast_gather(lane, *group, p.index, rows, sel.data(), count, dest, divisor, years) ||
                               gather_plain(*group, p.index, rows, sel.data(), count, dest, divisor, years);
                    };
                    const bool direct = is_i64(p) ? gather(reinterpret_cast<int64_t*>(kept.data()), p.divisor, false)
                                                  : gather(reinterpret_cast<int32_t*>(kept.data()), 1, p.years);
                    if (direct) continue;
                    ensure(j);
                }
                with_values(p, scratch[j], [&](const auto* a) {
                    using T = std::remove_cv_t<std::remove_pointer_t<decltype(a)>>;
                    auto* dest = reinterpret_cast<T*>(kept.data());
                    for (int64_t k = 0; k < count; ++k) dest[k] = a[sel[static_cast<size_t>(k)]];
                });
            }
        }
    });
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
                    const auto nulls = write_matches(base[static_cast<size_t>(g)], count, labels ? p.bits : p.data,
                                                     labels ? reinterpret_cast<int32_t*>(p.data) : nullptr,
                                                     [&](int64_t k) { return codes[k]; });
                    if (nulls) std::atomic_ref<int64_t>(p.nulls).fetch_add(nulls, std::memory_order_relaxed);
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
    // A second handle for the bundled Zstd page reader; without it every
    // chunk goes through libparquet. MA_PARQUET_LIBZSTD=1 forces that route
    // for comparisons and tests.
    std::shared_ptr<arrow::io::RandomAccessFile> source;
    if (auto opened = arrow::io::ReadableFile::Open(path); opened.ok() && !std::getenv("MA_PARQUET_LIBZSTD")) source = *opened;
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
    int64_t kept = rows;
    if (filter.empty()) {
        allocate(ctx, std::span<Projection>(columns.data(), shown), *root, static_cast<uint64_t>(rows));
        columns.resize(shown);
        decode(ctx, path, *file, source.get(), columns, rows);
    } else {
        std::vector<int64_t> offsets{0};
        for (int g = 0; g < meta->num_row_groups(); ++g) {
            const auto n = meta->RowGroup(g)->num_rows();
            if (n < 0 || n > rows - offsets.back()) throw Error(MA_EINVAL, "invalid Parquet row count");
            offsets.push_back(offsets.back() + n);
        }
        if (offsets.back() != rows) throw Error(MA_EINVAL, "Parquet row groups disagree with file length");
        auto pieces = filter_groups(*file, source.get(), columns, offsets, filter, shown);
        std::vector<int64_t> base(pieces.counts.size() + 1, 0);
        for (size_t g = 0; g < pieces.counts.size(); ++g) base[g + 1] = base[g] + pieces.counts[g];
        kept = base.back();
        allocate(ctx, std::span<Projection>(columns.data(), shown), *root, static_cast<uint64_t>(kept));
        if (kept) assemble(columns, shown, pieces, base);
    }
    std::vector<ChunkedPtr> result;
    for (size_t i = 0; i < shown; ++i) {
        auto& p = columns[i];
        if (!p.nulls) p.validity.reset();
        auto field = root->children[i];
        auto arr = result_array(ctx, field, kept, p.nulls, std::move(p.validity), std::move(p.values));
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
