#include "ma/detail/column.hpp"
#include "ma/detail/stream.hpp"

#include <algorithm>
#include <atomic>
#include <unistd.h>

// Tables over independently chunked columns. Alignment is a lookup, never a
// hidden copy: the union of chunk boundaries splits rows into ranges that lie
// inside one chunk of every column, and record batches are offset views.
using ma::detail::ArrayData;
using ma::detail::ChunkedPtr;
using ma::detail::ChunkedView;
using ma::detail::Error;
using ma::detail::Schema;

struct ma_table {
    std::atomic<uint64_t> refs{1};
    pid_t pid = getpid();
    ma_context* context;
    std::shared_ptr<const Schema> schema;
    std::vector<ChunkedPtr> columns;
    std::vector<ChunkedView> views; // borrowed from the retained columns
    int64_t rows = 0;
    std::vector<int64_t> boundaries{0};

    ma_table(ma_context* ctx, std::shared_ptr<const Schema> root) : context(ctx), schema(std::move(root)) {
        ma_context_retain(context);
    }
    ~ma_table() { ma_context_release(context); }
};

namespace {
template<class Function> ma_status table_api(const ma_table* table, Function&& function) noexcept {
    if (!table) return MA_EINVAL;
    if (table->pid != getpid()) return MA_ESTATE;
    return ma::detail::api(table->context, std::forward<Function>(function));
}
// Requires row < the column's length; skips empty chunks.
size_t chunk_at(const ChunkedView& column, int64_t row) {
    const auto& offsets = *column.offsets;
    return static_cast<size_t>(std::upper_bound(offsets.begin(), offsets.end(), row) - offsets.begin() - 1);
}

struct TableStream : ma::detail::StreamState {
    ma_table* table;
    size_t next = 0;
    explicit TableStream(ma_table* value) : table(value) { ma_table_retain(table); }
    ~TableStream() { ma_table_release(table); }
};
int table_schema(ArrowArrayStream* stream, ArrowSchema* out) noexcept {
    return ma::detail::stream_call<TableStream>(stream, [&](TableStream& owner) {
        ma::detail::export_schema(owner.table->schema, out);
    });
}
int table_next(ArrowArrayStream* stream, ArrowArray* out) noexcept {
    return ma::detail::stream_call<TableStream>(stream, [&](TableStream& owner) {
        if (!out || out->release) throw Error(MA_EINVAL, "stream array output must be empty");
        const auto& table = *owner.table;
        if (owner.next + 1 >= table.boundaries.size()) {
            *out = ArrowArray{};
            return;
        }
        const int64_t start = table.boundaries[owner.next];
        const int64_t length = table.boundaries[owner.next + 1] - start;
        std::vector<ma::detail::ColumnSlice> slices;
        slices.reserve(table.views.size());
        for (const auto& column : table.views) {
            const size_t chunk = chunk_at(column, start);
            slices.push_back({(*column.chunks)[chunk], start - (*column.offsets)[chunk], length});
        }
        ma::detail::export_batch(slices, length, out);
        ++owner.next; // Failed exports must not advance the cursor.
    });
}
} // namespace

namespace ma::detail {
TableView table_data(const ma_table* table, ma_context* expected) {
    if (!table) throw Error(MA_EINVAL, "null table");
    if (table->pid != getpid()) throw Error(MA_ESTATE, "inherited table is unusable after fork");
    check_context(expected);
    if (table->context != expected) throw Error(MA_EINVAL, "table belongs to another context");
    return {table->schema, table->views, table->rows, &table->boundaries, &table->columns};
}
TablePtr make_table(ma_context* context, std::shared_ptr<const Schema> root, std::vector<ChunkedPtr> columns,
                    int64_t rows, const std::vector<int64_t>& extra_boundaries) {
    check_context(context);
    if (!root || root->layout.kind != LayoutKind::Struct || root->dictionary)
        throw Error(MA_EINVAL, "table schema must be a struct record batch schema");
    if (root->children.size() != columns.size()) throw Error(MA_EINVAL, "table columns disagree with schema fields");
    if (rows < 0) throw Error(MA_EINVAL, "negative table row count");
    TablePtr result(new ma_table(context, root));
    result->rows = rows;
    std::vector<int64_t> edges(extra_boundaries);
    for (size_t index = 0; index < columns.size(); ++index) {
        const auto view = chunked_data(columns[index].get(), context);
        if (!equal_schema(*root->children[index], *view.schema))
            throw Error(MA_EINVAL, "table column schema differs from its field");
        if (view.offsets->back() != rows) throw Error(MA_EINVAL, "table column row count differs from table");
        edges.insert(edges.end(), view.offsets->begin(), view.offsets->end());
        result->views.push_back(view);
    }
    edges.push_back(0);
    edges.push_back(rows);
    for (const auto edge : edges)
        if (edge < 0 || edge > rows) throw Error(MA_EBACKEND, "internal table boundary outside its rows");
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    if (edges.size() - 1 > MA_ARROW_MAX_CHUNKS)
        throw Error(MA_EOOM, "table aligned ranges exceed native control-allocation limit");
    result->boundaries = std::move(edges);
    result->columns = std::move(columns);
    return result;
}
} // namespace ma::detail

extern "C" {
ma_status ma_table_create(ma_context* context, const ArrowSchema* schema, ma_chunked_column* const* columns,
                          int64_t num_columns, int64_t num_rows, ma_table** out) {
    return ma::detail::api(context, [&] {
        if (!out || num_columns < 0 || (num_columns && !columns)) throw Error(MA_EINVAL, "invalid table arguments");
        auto root = ma::detail::clone_schema(schema);
        if (static_cast<uint64_t>(num_columns) != root->children.size())
            throw Error(MA_EINVAL, "table columns disagree with schema fields");
        std::vector<ChunkedPtr> retained;
        retained.reserve(static_cast<size_t>(num_columns));
        for (int64_t index = 0; index < num_columns; ++index) {
            ma::detail::chunked_data(columns[index], context);
            ma_chunked_retain(columns[index]);
            retained.emplace_back(columns[index]);
        }
        auto table = ma::detail::make_table(context, std::move(root), std::move(retained), num_rows, {});
        *out = table.release();
    });
}
void ma_table_retain(ma_table* table) {
    if (table && table->pid == getpid()) table->refs.fetch_add(1, std::memory_order_relaxed);
}
void ma_table_release(ma_table* table) {
    if (table && table->pid == getpid() && table->refs.fetch_sub(1, std::memory_order_acq_rel) == 1) delete table;
}
ma_status ma_table_get_info(const ma_table* table, ma_table_info* out) {
    return table_api(table, [&] {
        if (!out || out->struct_size < sizeof(*out) || out->abi_version != MA_ARROW_ABI_VERSION)
            throw Error(MA_EINVAL, "table info requires initialized size and version");
        ma_table_info result{};
        result.struct_size = sizeof(result);
        result.abi_version = MA_ARROW_ABI_VERSION;
        result.num_rows = table->rows;
        result.num_columns = static_cast<int64_t>(table->columns.size());
        result.num_ranges = static_cast<int64_t>(table->boundaries.size() - 1);
        *out = result;
    });
}
ma_status ma_table_get_column(const ma_table* table, int64_t index, ma_chunked_column** out) {
    return table_api(table, [&] {
        if (!out || index < 0 || static_cast<uint64_t>(index) >= table->columns.size())
            throw Error(MA_EINVAL, "column index outside table");
        auto* column = table->columns[static_cast<size_t>(index)].get();
        ma_chunked_retain(column);
        *out = column;
    });
}
ma_status ma_table_export_schema(const ma_table* table, ArrowSchema* out) {
    return table_api(table, [&] { ma::detail::export_schema(table->schema, out); });
}
ma_status ma_table_get_range(const ma_table* table, int64_t index, int64_t* start, int64_t* length,
                             int64_t* chunks, int64_t* chunk_offsets) {
    return table_api(table, [&] {
        if (!start || !length || index < 0 || static_cast<uint64_t>(index) + 1 >= table->boundaries.size())
            throw Error(MA_EINVAL, "aligned range index outside table");
        const int64_t first = table->boundaries[static_cast<size_t>(index)];
        std::vector<int64_t> located(table->views.size()), offsets(table->views.size());
        for (size_t column = 0; column < table->views.size(); ++column) {
            const auto chunk = chunk_at(table->views[column], first);
            located[column] = static_cast<int64_t>(chunk);
            offsets[column] = first - (*table->views[column].offsets)[chunk];
        }
        *start = first;
        *length = table->boundaries[static_cast<size_t>(index) + 1] - first;
        if (chunks) std::copy(located.begin(), located.end(), chunks);
        if (chunk_offsets) std::copy(offsets.begin(), offsets.end(), chunk_offsets);
    });
}
ma_status ma_table_export_stream(const ma_table* table, ArrowArrayStream* out) {
    return table_api(table, [&] {
        if (!out || out->release) throw Error(MA_EINVAL, "stream output must be empty");
        auto owner = std::make_unique<TableStream>(const_cast<ma_table*>(table));
        ArrowArrayStream result{table_schema, table_next, ma::detail::stream_last_error<TableStream>,
                                ma::detail::stream_release<TableStream>, owner.get()};
        *out = result;
        owner.release();
    });
}
ma_status ma_table_import_stream(ma_context* context, ArrowArrayStream* stream,
                                 const ma_arrow_import_options* options, ma_table** out) {
    return ma::detail::api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "invalid Arrow stream or output");
        auto batches = ma::detail::import_stream_chunks(context, stream, options, true);
        const auto view = ma::detail::chunked_data(batches.get(), context);
        std::vector<ChunkedPtr> columns;
        columns.reserve(view.schema->children.size());
        for (size_t field = 0; field < view.schema->children.size(); ++field) {
            std::vector<std::shared_ptr<const ArrayData>> chunks;
            chunks.reserve(view.chunks->size());
            for (const auto& batch : *view.chunks) chunks.push_back(batch->children[field]);
            columns.push_back(ma::detail::make_chunked(context, view.schema->children[field], std::move(chunks)));
        }
        auto table = ma::detail::make_table(context, view.schema, std::move(columns), view.offsets->back(), *view.offsets);
        *out = table.release();
    });
}
} // extern "C"
