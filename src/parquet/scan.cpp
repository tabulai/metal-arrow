// Optional local reader. Only this library depends on Arrow C++ and Parquet.
#include "ma/detail/cpu.hpp"
#include "ma/detail/keys.hpp"
#include "numbers.hpp"
#include "strings.hpp"

#include <arrow/c/bridge.h>
#include <arrow/type.h>
#include <parquet/arrow/schema.h>
#include <parquet/properties.h>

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

std::shared_ptr<const Schema> output_schema(const std::vector<Projection>& plan, const arrow::Schema& input) {
    arrow::FieldVector fields;
    for (const auto& col : plan) fields.push_back(col.field);
    struct Export {
        ArrowSchema schema{};
        ~Export() { if (schema.release) schema.release(&schema); }
    } out;
    check(arrow::ExportSchema(arrow::Schema(fields, input.metadata()), &out.schema));
    return clone_schema(&out.schema);
}

void allocate(ma_context* ctx, std::vector<Projection>& plan, const Schema& schema, uint64_t rows) {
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

void decode(parquet::ParquetFileReader& file, std::vector<Projection>& plan, int64_t rows) {
    const int groups = file.metadata()->num_row_groups();
    std::vector<int64_t> offsets{0};
    for (int i = 0; i < groups; ++i) {
        auto n = file.metadata()->RowGroup(i)->num_rows();
        if (n < 0 || n > rows - offsets.back()) throw Error(MA_EINVAL, "invalid Parquet row count");
        offsets.push_back(offsets.back() + n);
    }
    if (offsets.back() != rows) throw Error(MA_EINVAL, "Parquet row groups disagree with file length");
    if (!rows) return;
    // Decode independent groups straight into disjoint ranges of one buffer
    // per column. Keep workers busy when compressed sizes vary across groups.
    std::atomic<int64_t> next{0};
    parallel::run_lanes(std::min<unsigned>(groups, parallel::hardware_lanes()), [&](unsigned) {
        for (;;) {
            const int64_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= groups) break;
            const auto start = offsets[i], n = offsets[i + 1] - start;
            if (!n) continue;
            auto group = file.RowGroup(static_cast<int>(i));
            for (auto& p : plan) {
                if (!p.predicate.op.empty()) {
                    auto nulls = read_strings(*group, p.index, n, start, p.predicate, p.data, p.bits);
                    if (nulls) std::atomic_ref<int64_t>(p.nulls).fetch_add(nulls, std::memory_order_relaxed);
                } else {
                    if (p.field->type()->id() == arrow::Type::INT64) {
                        auto* dest = reinterpret_cast<int64_t*>(p.data) + start;
                        if (!numbers::read_dictionary(*group, p.index, n, dest, p.divisor))
                            read_numbers(static_cast<parquet::Int64Reader&>(*group->Column(p.index)), dest, n, p.divisor);
                    } else {
                        auto* dest = reinterpret_cast<int32_t*>(p.data) + start;
                        if (!numbers::read_dictionary(*group, p.index, n, dest, 1, p.years)) {
                            read_numbers(static_cast<parquet::Int32Reader&>(*group->Column(p.index)), dest, n, 1);
                            if (p.years) numbers::years_in_place(dest, n);
                        }
                    }
                }
            }
        }
    });
}
} // namespace

extern "C" ma_status metal_arrow_read_parquet(ma_context* ctx, const char* path,
                                             const Request* fields, int32_t count, ma_table** out) {
    return api(ctx, [&] {
        if (!path || !fields || count <= 0 || !out) throw Error(MA_EINVAL, "invalid Parquet request");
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
        auto root = output_schema(columns, *input);
        allocate(ctx, columns, *root, rows);
        decode(*file, columns, rows);
        std::vector<ChunkedPtr> result;
        for (size_t i = 0; i < columns.size(); ++i) {
            auto& p = columns[i];
            if (!p.nulls) p.validity.reset();
            auto field = root->children[i];
            auto arr = result_array(ctx, field, rows, p.nulls, std::move(p.validity), std::move(p.values));
            result.push_back(make_chunked(ctx, field, {arr}));
        }
        *out = make_table(ctx, root, std::move(result), rows, {}).release();
    });
}
} // namespace ma::parquet_scan
