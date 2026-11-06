#pragma once
#include "ma/detail/arrow_schema.hpp"
#include "ma/detail/storage.hpp"
#include <memory>
#include <vector>

namespace ma::detail {
using SharedBuffer = std::shared_ptr<ma_buffer>;
struct ArrayData {
    std::shared_ptr<const Schema> schema;
    int64_t length = 0, null_count = 0;
    std::vector<SharedBuffer> buffers; // NULL slots retained; offsets always zero
    std::vector<std::shared_ptr<const ArrayData>> children;
    std::shared_ptr<const ArrayData> dictionary;
    uint64_t copied_bytes = 0, owned_capacity_bytes = 0, normalized_empty_arrays = 0;
};
struct ColumnDeleter { void operator()(ma_column* value) const noexcept { ma_column_release(value); } };
using ColumnPtr = std::unique_ptr<ma_column, ColumnDeleter>;
ma_arrow_import_options import_options(const ma_arrow_import_options*);
// Snapshot reads without consuming the input ArrowArray or Schema. Reserve the
// whole tree before payload allocation. Caller owns/release()s producer roots.
std::shared_ptr<const ArrayData> import_array_data(ma_context*, const ArrowArray*,
    std::shared_ptr<const Schema>, const ma_arrow_import_options&, ma_execution = MA_EXECUTION_CPU);
const std::shared_ptr<const ArrayData>& column_data(const ma_column*, ma_context* expected = nullptr);
ColumnPtr make_column(ma_context*, std::shared_ptr<const ArrayData>);
void export_array(std::shared_ptr<const ArrayData>, ArrowArray* out);

struct ChunkedDeleter { void operator()(ma_chunked_column* value) const noexcept { ma_chunked_release(value); } };
using ChunkedPtr = std::unique_ptr<ma_chunked_column, ChunkedDeleter>;
// Borrowed views into a live collection; the caller keeps its handle alive.
struct ChunkedView {
    std::shared_ptr<const Schema> schema;
    const std::vector<std::shared_ptr<const ArrayData>>* chunks;
    const std::vector<int64_t>* offsets; // chunks->size() + 1 entries
};
ChunkedView chunked_data(const ma_chunked_column*, ma_context* expected);
// Every chunk must exactly match schema; the same checks as ma_chunked_create.
ChunkedPtr make_chunked(ma_context*, std::shared_ptr<const Schema>,
                        std::vector<std::shared_ptr<const ArrayData>>);
// One array of the logical rows of values named by an integer indices array,
// built as schema (whose layout must match values). Null indices give null rows
// only when null_indices is set; values' dictionaries are retained, not unified.
std::shared_ptr<const ArrayData> take_rows(ma_context*, const ChunkedView& values, const ArrayData& indices,
                                           std::shared_ptr<const Schema> schema, bool null_indices);
// An empty array of schema, built as selection builds empty outputs.
std::shared_ptr<const ArrayData> empty_array(ma_context*, std::shared_ptr<const Schema>);
// Selection's dictionary compatibility rule: the same normalized tree, byte for byte.
bool identical_array(ma_context*, const ArrayData&, const ArrayData&);
// Snapshot a caller-owned stream; record_batches requires a struct schema and
// batches without null rows. Failure publishes nothing; the stream may advance.
ChunkedPtr import_stream_chunks(ma_context*, ArrowArrayStream*, const ma_arrow_import_options*,
                                bool record_batches);

// A top-level slice export shares every buffer. Children keep their full extent:
// Arrow applies a struct parent's offset to its children itself.
void export_slice(std::shared_ptr<const ArrayData>, int64_t offset, int64_t length, ArrowArray* out);
struct ColumnSlice {
    std::shared_ptr<const ArrayData> data;
    int64_t offset, length;
};
// A record batch: struct root without validity whose children are equal-length slices.
void export_batch(const std::vector<ColumnSlice>&, int64_t length, ArrowArray* out);

struct TableDeleter { void operator()(ma_table* value) const noexcept { ma_table_release(value); } };
using TablePtr = std::unique_ptr<ma_table, TableDeleter>;
struct TableView {
    std::shared_ptr<const Schema> schema; // struct root; one child field per column
    std::vector<ChunkedView> columns;
    int64_t rows;
    const std::vector<int64_t>* boundaries; // aligned range edges 0 = b0 < ... < bn = rows
    const std::vector<ChunkedPtr>* handles; // the table's retained column handles
};
TableView table_data(const ma_table*, ma_context* expected);
// Columns must belong to context, exactly match the root's fields and have rows
// rows. Range edges are the union of column chunk offsets and extra edges.
TablePtr make_table(ma_context*, std::shared_ptr<const Schema> root, std::vector<ChunkedPtr> columns,
                    int64_t rows, const std::vector<int64_t>& extra_boundaries);
}
