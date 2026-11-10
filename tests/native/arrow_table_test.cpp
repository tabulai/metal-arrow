#include "arrow_test_support.hpp"

#include <sys/wait.h>
#include <unistd.h>

// A borrowed "+s" table schema whose fields are exported from column handles.
struct RootSchema {
    std::string format;
    ArrowSchema root{};
    std::vector<ArrowSchema> fields;
    std::vector<ArrowSchema*> pointers;
    explicit RootSchema(const std::vector<ma_chunked_column*>& columns, const char* type = "+s") : format(type) {
        fields.resize(columns.size());
        for (size_t index = 0; index < columns.size(); ++index) {
            CHECK(ma_chunked_export_schema(columns[index], &fields[index]) == MA_OK);
            pointers.push_back(&fields[index]);
        }
        root.format = format.c_str();
        root.n_children = static_cast<int64_t>(pointers.size());
        root.children = pointers.empty() ? nullptr : pointers.data();
        root.release = release;
        root.private_data = this;
    }
    static void release(ArrowSchema* schema) {
        auto* self = static_cast<RootSchema*>(schema->private_data);
        for (auto& field : self->fields) if (field.release) field.release(&field);
        schema->release = nullptr;
    }
    ~RootSchema() { if (root.release) root.release(&root); }
};
struct Stream {
    ArrowArrayStream value{};
    ~Stream() { if (value.release) value.release(&value); }
    int next(ArrowArray* out) { return value.get_next(&value, out); }
};
static ma_table* table(ma_context* ctx, std::vector<ma_chunked_column*> columns, int64_t rows) {
    RootSchema schema(columns);
    ma_table* result = nullptr;
    CHECK(ma_table_create(ctx, &schema.root, columns.data(), static_cast<int64_t>(columns.size()), rows,
                          &result) == MA_OK);
    return result;
}
static ma_table_info table_info(ma_table* value) {
    ma_table_info result{};
    result.struct_size = sizeof(result);
    result.abi_version = MA_ARROW_ABI_VERSION;
    CHECK(ma_table_get_info(value, &result) == MA_OK);
    return result;
}
static int64_t chunk_count(ma_chunked_column* column) {
    ma_chunked_info result{};
    result.struct_size = sizeof(result);
    result.abi_version = MA_ARROW_ABI_VERSION;
    CHECK(ma_chunked_get_info(column, &result) == MA_OK);
    return result.num_chunks;
}
static int64_t column_chunks(ma_table* value, int64_t index) {
    ma_chunked_column* column = nullptr;
    CHECK(ma_table_get_column(value, index, &column) == MA_OK);
    const auto result = chunk_count(column);
    ma_chunked_release(column);
    return result;
}
// Logical int64 column 0 and utf8 column 1 of every batch, in row order.
struct Rows {
    std::vector<int64_t> numbers;
    std::vector<bool> number_valid;
    std::vector<std::string> words;
    std::vector<int64_t> lengths;
};
static Rows read_rows(ma_table* value) {
    Rows result;
    Stream stream;
    CHECK(ma_table_export_stream(value, &stream.value) == MA_OK);
    for (;;) {
        Export batch;
        CHECK(stream.next(&batch.array) == 0);
        if (!batch.array.release) break;
        CHECK(batch.array.length > 0 && batch.array.null_count == 0 && batch.array.n_children == 2);
        result.lengths.push_back(batch.array.length);
        const auto& numbers = *batch.array.children[0];
        const auto& words = *batch.array.children[1];
        for (int64_t row = 0; row < batch.array.length; ++row) {
            const int64_t at_number = numbers.offset + row, at_word = words.offset + row;
            const bool valid = !numbers.buffers[0] ||
                ((static_cast<const uint8_t*>(numbers.buffers[0])[at_number / 8] >> (at_number % 8)) & 1);
            result.number_valid.push_back(valid);
            result.numbers.push_back(valid ? at<int64_t>(numbers.buffers[1], at_number) : 0);
            const auto begin = at<int32_t>(words.buffers[1], at_word), end = at<int32_t>(words.buffers[1], at_word + 1);
            result.words.emplace_back(static_cast<const char*>(words.buffers[2]) + begin, static_cast<size_t>(end - begin));
        }
    }
    return result;
}

// Six rows: numbers chunked 3|0|2|1 (row 4 null), words chunked 1|4|0|1.
struct TwoColumns {
    ma_context* ctx;
    std::vector<ma_column*> handles;
    ma_chunked_column* numbers = nullptr;
    ma_chunked_column* words = nullptr;
    explicit TwoColumns(ma_context* context) : ctx(context) {
        static const int64_t values[] = {10, 11, 12, 13, 14, 15};
        static const uint8_t one_null[] = {0x01};
        static const int32_t first_offsets[] = {0, 1}, second_offsets[] = {0, 1, 3, 3, 4}, empty_offsets[] = {0},
                             last_offsets[] = {0, 1};
        Fixture n0("l", 3, {nullptr, values}), n1("l", 0, {nullptr, nullptr}),
            n2("l", 2, {one_null, values + 3}, 1), n3("l", 1, {nullptr, values + 5});
        Fixture w0("u", 1, {nullptr, first_offsets, "a"}), w1("u", 4, {nullptr, second_offsets, "bccd"}),
            w2("u", 0, {nullptr, empty_offsets, ""}), w3("u", 1, {nullptr, last_offsets, "e"});
        for (auto* fixture : {&n0, &n1, &n2, &n3, &w0, &w1, &w2, &w3}) handles.push_back(import(ctx, *fixture));
        numbers = chunked(ctx, handles[0], {handles[0], handles[1], handles[2], handles[3]});
        words = chunked(ctx, handles[4], {handles[4], handles[5], handles[6], handles[7]});
    }
    ~TwoColumns() {
        ma_chunked_release(numbers);
        ma_chunked_release(words);
        for (auto* handle : handles) ma_column_release(handle);
    }
};

static void aligned_ranges_and_zero_copy_batches() {
    auto* ctx = context();
    TwoColumns source(ctx);
    auto* value = table(ctx, {source.numbers, source.words}, 6);
    const auto details = table_info(value);
    CHECK(details.num_rows == 6 && details.num_columns == 2 && details.num_ranges == 4);
    const int64_t starts[] = {0, 1, 3, 5}, lengths[] = {1, 2, 2, 1};
    const int64_t number_chunks[] = {0, 0, 2, 3}, number_offsets[] = {0, 1, 0, 0};
    const int64_t word_chunks[] = {0, 1, 1, 3}, word_offsets[] = {0, 0, 2, 0};
    for (int64_t range = 0; range < 4; ++range) {
        int64_t start = -1, length = -1, chunks[2] = {-1, -1}, offsets[2] = {-1, -1};
        CHECK(ma_table_get_range(value, range, &start, &length, chunks, offsets) == MA_OK);
        CHECK(start == starts[range] && length == lengths[range]);
        CHECK(chunks[0] == number_chunks[range] && offsets[0] == number_offsets[range]);
        CHECK(chunks[1] == word_chunks[range] && offsets[1] == word_offsets[range]);
    }
    int64_t start = -1, length = -1;
    CHECK(ma_table_get_range(value, 4, &start, &length, nullptr, nullptr) == MA_EINVAL && start == -1);

    // Batch children are offset views sharing the chunks' buffers.
    ma_column* middle = nullptr;
    CHECK(ma_chunked_get_chunk(source.words, 1, &middle) == MA_OK);
    Export chunk;
    CHECK(ma_column_export(middle, &chunk.array, &chunk.schema) == MA_OK);
    ma_column_release(middle);
    Stream stream;
    CHECK(ma_table_export_stream(value, &stream.value) == MA_OK);
    Export first, second, third;
    CHECK(stream.next(&first.array) == 0 && stream.next(&second.array) == 0 && stream.next(&third.array) == 0);
    const auto& view = *third.array.children[1];
    CHECK(third.array.length == 2 && view.offset == 2 && view.length == 2);
    CHECK(view.buffers[1] == chunk.array.buffers[1] && view.buffers[2] == chunk.array.buffers[2]);
    CHECK(third.array.children[0]->offset == 0 && third.array.children[0]->null_count == 1);
    ma_table_release(value);
    ma_context_release(ctx);
    // The stream retains the table: the final range still reads after release.
    Export fourth, end;
    CHECK(stream.next(&fourth.array) == 0 && stream.next(&end.array) == 0 && !end.array.release);
    CHECK(fourth.array.length == 1 && at<int64_t>(fourth.array.children[0]->buffers[1], 0) == 15);
}

static void stream_import_and_record_batch_rules() {
    auto* ctx = context();
    TwoColumns source(ctx);
    auto* original = table(ctx, {source.numbers, source.words}, 6);
    Stream exported;
    CHECK(ma_table_export_stream(original, &exported.value) == MA_OK);
    ma_table* imported = nullptr;
    CHECK(ma_table_import_stream(ctx, &exported.value, nullptr, &imported) == MA_OK);
    CHECK(exported.value.release); // the caller still owns and releases its stream
    const auto details = table_info(imported);
    CHECK(details.num_rows == 6 && details.num_ranges == 4);
    CHECK(column_chunks(imported, 0) == 4 && column_chunks(imported, 1) == 4);
    const auto left = read_rows(original), right = read_rows(imported);
    CHECK(left.numbers == right.numbers && left.number_valid == right.number_valid && left.words == right.words);
    CHECK(left.words == (std::vector<std::string>{"a", "b", "cc", "", "d", "e"}));
    CHECK(left.number_valid == (std::vector<bool>{true, true, true, true, false, true}));

    auto* sentinel = reinterpret_cast<ma_table*>(uintptr_t{17});
    Stream plain;
    CHECK(ma_chunked_export_stream(source.numbers, &plain.value) == MA_OK);
    CHECK(ma_table_import_stream(ctx, &plain.value, nullptr, &sentinel) == MA_EINVAL);
    // A nullable struct column with a null row is not a record batch.
    static const int64_t values[] = {1, 2};
    static const uint8_t first_only[] = {0x01};
    Fixture child("l", 2, {nullptr, values});
    Fixture rows("+s", 2, {first_only}, 1);
    rows.children({&child});
    auto* struct_column = import(ctx, rows);
    auto* structs = chunked(ctx, struct_column, {struct_column});
    Stream with_null;
    CHECK(ma_chunked_export_stream(structs, &with_null.value) == MA_OK);
    CHECK(ma_table_import_stream(ctx, &with_null.value, nullptr, &sentinel) == MA_EINVAL);
    char message[256];
    CHECK(ma_context_error_copy(ctx, message, sizeof(message)) == MA_OK && std::strstr(message, "null"));
    CHECK(sentinel == reinterpret_cast<ma_table*>(uintptr_t{17}));
    ma_chunked_release(structs);
    ma_column_release(struct_column);
    ma_table_release(imported);
    ma_table_release(original);
    ma_context_release(ctx);
}

static void table_selection_and_explicit_coalescing() {
    auto* ctx = context();
    TwoColumns source(ctx);
    auto* value = table(ctx, {source.numbers, source.words}, 6);
    static const int64_t first[] = {5, 0}, last[] = {3, 1};
    Fixture i0("l", 2, {nullptr, first}), i1("l", 0, {nullptr, nullptr}), i2("l", 2, {nullptr, last});
    ma_column* index_columns[] = {import(ctx, i0), import(ctx, i1), import(ctx, i2)};
    auto* indices = chunked(ctx, index_columns[0], {index_columns[0], index_columns[1], index_columns[2]});
    ma_table* taken = nullptr;
    CHECK(ma_table_take(ctx, value, indices, MA_EXECUTION_CPU, &taken) == MA_OK);
    auto details = table_info(taken);
    CHECK(details.num_rows == 4 && details.num_ranges == 2);
    CHECK(column_chunks(taken, 0) == 3 && column_chunks(taken, 1) == 3);
    auto rows = read_rows(taken);
    CHECK(rows.numbers == (std::vector<int64_t>{15, 10, 13, 11}) && rows.words == (std::vector<std::string>{"e", "a", "", "b"}));

    static const uint8_t pattern[] = {0x05}; // rows 0 and 2 of each three-row chunk
    Fixture s0("b", 3, {nullptr, pattern}), s1("b", 3, {nullptr, pattern});
    ma_column* selection_columns[] = {import(ctx, s0), import(ctx, s1)};
    auto* selection = chunked(ctx, selection_columns[0], {selection_columns[0], selection_columns[1]});
    ma_table* filtered = nullptr;
    CHECK(ma_table_filter(ctx, value, selection, MA_NULL_SELECTION_DROP, MA_EXECUTION_AUTO, &filtered) == MA_OK);
    details = table_info(filtered);
    CHECK(details.num_rows == 4 && column_chunks(filtered, 0) == 4 && column_chunks(filtered, 1) == 4);
    rows = read_rows(filtered);
    CHECK(rows.numbers == (std::vector<int64_t>{10, 12, 13, 15}) && rows.words == (std::vector<std::string>{"a", "cc", "", "e"}));
    CHECK(rows.number_valid == (std::vector<bool>{true, true, true, true}));

    ma_table* combined = nullptr;
    CHECK(ma_table_combine(ctx, value, MA_EXECUTION_CPU, &combined) == MA_OK);
    CHECK(table_info(combined).num_ranges == 1 && column_chunks(combined, 0) == 1);
    ma_column* coalesced = nullptr;
    CHECK(ma_chunked_combine(ctx, source.numbers, MA_EXECUTION_CPU, &coalesced) == MA_OK);
    const auto coalesced_info = info(coalesced);
    CHECK(coalesced_info.length == 6 && coalesced_info.null_count == 1 && coalesced_info.copied_bytes == 6 * 8 + 1);
    CHECK(read_rows(combined).numbers == read_rows(value).numbers);

    for (auto* handle : {taken, filtered, combined, value}) ma_table_release(handle);
    for (auto* collection : {indices, selection}) ma_chunked_release(collection);
    for (auto* column : index_columns) ma_column_release(column);
    for (auto* column : selection_columns) ma_column_release(column);
    ma_column_release(coalesced);
    ma_context_release(ctx);
}

static void validation_preserves_outputs() {
    auto* ctx = context();
    auto* other = context();
    TwoColumns source(ctx), foreign(other);
    auto* sentinel = reinterpret_cast<ma_table*>(uintptr_t{17});
    const auto unchanged = [&](ma_status expected, ma_status actual) {
        CHECK(actual == expected && sentinel == reinterpret_cast<ma_table*>(uintptr_t{17}));
    };
    ma_chunked_column* both[] = {source.numbers, source.words};
    RootSchema schema({source.numbers, source.words});
    unchanged(MA_EINVAL, ma_table_create(ctx, &schema.root, both, 1, 6, &sentinel));
    unchanged(MA_EINVAL, ma_table_create(ctx, &schema.root, both, 2, 7, &sentinel));
    ma_chunked_column* swapped[] = {source.words, source.numbers};
    unchanged(MA_EINVAL, ma_table_create(ctx, &schema.root, swapped, 2, 6, &sentinel));
    ma_chunked_column* mixed[] = {source.numbers, foreign.words};
    unchanged(MA_EINVAL, ma_table_create(ctx, &schema.root, mixed, 2, 6, &sentinel));
    RootSchema primitive({}, "l");
    unchanged(MA_EINVAL, ma_table_create(ctx, &primitive.root, nullptr, 0, 0, &sentinel));

    auto* value = table(ctx, {source.numbers, source.words}, 6);
    ma_chunked_column* column = nullptr;
    CHECK(ma_table_get_column(value, 2, &column) == MA_EINVAL && !column);
    static const int64_t beyond[] = {6};
    static const double reals[] = {0.0};
    static const uint8_t none_valid[] = {0x00};
    static const int64_t ignored[] = {0};
    Fixture out_of_range("l", 1, {nullptr, beyond}), floating("g", 1, {nullptr, reals}),
        null_index("l", 1, {none_valid, ignored}, 1);
    ma_column* columns[] = {import(ctx, out_of_range), import(ctx, floating), import(ctx, null_index)};
    ma_chunked_column* collections[] = {chunked(ctx, columns[0], {columns[0]}), chunked(ctx, columns[1], {columns[1]}),
                                        chunked(ctx, columns[2], {columns[2]})};
    static const int64_t six_zeros[6] = {};
    Fixture fl_child("l", 6, {nullptr, six_zeros});
    Fixture fl_parent("+w:1", 6, {nullptr});
    fl_parent.children({&fl_child});
    auto* fl_col = import(ctx, fl_parent);
    auto* fl_chunked = chunked(ctx, fl_col, {fl_col});
    auto* fl_table = table(ctx, {fl_chunked}, 6);
    const auto before = memory(ctx);
    if (storage_kind != MA_BUFFER_METAL)
        unchanged(MA_ENOTSUP, ma_table_take(ctx, value, collections[2], MA_EXECUTION_GPU, &sentinel));
    unchanged(MA_ENOTSUP, ma_table_take(ctx, fl_table, collections[2], MA_EXECUTION_GPU, &sentinel));
    unchanged(MA_EINVAL, ma_table_take(ctx, value, collections[0], MA_EXECUTION_CPU, &sentinel));
    unchanged(MA_EINVAL, ma_table_take(ctx, value, collections[1], MA_EXECUTION_CPU, &sentinel));
    unchanged(MA_EINVAL, ma_table_take(other, value, collections[2], MA_EXECUTION_CPU, &sentinel));
    unchanged(MA_EINVAL, ma_table_filter(ctx, value, collections[0], MA_NULL_SELECTION_DROP,
                                         MA_EXECUTION_CPU, &sentinel));
    CHECK(same_accounting(before, memory(ctx)) && memory(ctx).peak_bytes == before.peak_bytes);

    // Every field is nullable here, so a null index adds a null row to each column.
    ma_table* nulls = nullptr;
    CHECK(ma_table_take(ctx, value, collections[2], MA_EXECUTION_CPU, &nulls) == MA_OK);
    const auto rows = read_rows(nulls);
    CHECK(rows.number_valid == std::vector<bool>{false} && rows.words == std::vector<std::string>{""});
    ma_table_release(nulls);
    ma_table_release(fl_table);
    ma_chunked_release(fl_chunked);
    ma_column_release(fl_col);
    ma_table_release(value);
    for (auto* collection : collections) ma_chunked_release(collection);
    for (auto* handle : columns) ma_column_release(handle);
    ma_context_release(other);
    ma_context_release(ctx);
}

static void non_nullable_field_rejects_null_rows() {
    auto* ctx = context();
    static const int64_t values[] = {1, 2, 3};
    Fixture strict("l", 3, {nullptr, values}), loose("l", 3, {nullptr, values});
    strict.schema.flags = 0;
    auto* strict_column = import(ctx, strict);
    auto* loose_column = import(ctx, loose);
    auto* strict_chunks = chunked(ctx, strict_column, {strict_column});
    auto* loose_chunks = chunked(ctx, loose_column, {loose_column});
    auto* value = table(ctx, {loose_chunks, strict_chunks}, 3);
    static const uint8_t middle_null[] = {0x05};
    static const int64_t positions[] = {2, 0, 1};
    static const uint8_t mask_values[] = {0x07};
    Fixture indices("l", 3, {middle_null, positions}, 1), mask("b", 3, {middle_null, mask_values}, 1);
    auto* index_column = import(ctx, indices);
    auto* mask_column = import(ctx, mask);
    auto* index_chunks = chunked(ctx, index_column, {index_column});
    auto* mask_chunks = chunked(ctx, mask_column, {mask_column});
    const auto before = memory(ctx);
    auto* sentinel = reinterpret_cast<ma_table*>(uintptr_t{17});
    CHECK(ma_table_take(ctx, value, index_chunks, MA_EXECUTION_CPU, &sentinel) == MA_EINVAL);
    CHECK(ma_table_filter(ctx, value, mask_chunks, MA_NULL_SELECTION_EMIT_NULL, MA_EXECUTION_CPU, &sentinel) == MA_EINVAL);
    // Rejected before any column allocates: not even the peak moves.
    CHECK(sentinel == reinterpret_cast<ma_table*>(uintptr_t{17}) && same_accounting(before, memory(ctx)));
    CHECK(memory(ctx).peak_bytes == before.peak_bytes);
    ma_table* dropped = nullptr;
    CHECK(ma_table_filter(ctx, value, mask_chunks, MA_NULL_SELECTION_DROP, MA_EXECUTION_CPU, &dropped) == MA_OK);
    CHECK(table_info(dropped).num_rows == 2);
    ma_table_release(dropped);
    ma_table_release(value);
    for (auto* collection : {strict_chunks, loose_chunks, index_chunks, mask_chunks}) ma_chunked_release(collection);
    for (auto* column : {strict_column, loose_column, index_column, mask_column}) ma_column_release(column);
    ma_context_release(ctx);
}

static void integer_predicate_selection() {
    auto* ctx = context();
    TwoColumns source(ctx);
    auto* value = table(ctx, {source.numbers, source.words}, 6);
    const auto where = [&](ma_table* input, int64_t index, uint32_t op, uint64_t scalar,
                           ma_execution execution, ma_table** out) {
        const ma_predicate_options options{sizeof(options), MA_ARROW_ABI_VERSION, op, 0, scalar, {0, 0}};
        return ma_table_filter_where(ctx, input, index, &options, execution, out);
    };
    ma_table* result = nullptr;
    CHECK(where(value, 0, MA_COMPARE_GE, 12, MA_EXECUTION_CPU, &result) == MA_OK);
    const auto rows = read_rows(result);
    CHECK((rows.numbers == std::vector<int64_t>{12, 13, 15}));
    CHECK((rows.words == std::vector<std::string>{"cc", "", "e"}));
    CHECK(column_chunks(result, 0) == 4 && column_chunks(result, 1) == 4);
    ma_table_release(result);

    // Invalid parameters fail before any allocation or output publication.
    int8_t narrow_values[] = {-128, 0, 127};
    Fixture small("c", 3, {nullptr, narrow_values});
    auto* small_column = import(ctx, small);
    auto* small_chunks = chunked(ctx, small_column, {small_column});
    auto* narrow = table(ctx, {small_chunks}, 3);
    auto* sentinel = reinterpret_cast<ma_table*>(uintptr_t{17});
    const auto before = memory(ctx);
    for (const auto run : {MA_EXECUTION_GPU, MA_EXECUTION_CPU}) {
        CHECK(where(value, -1, MA_COMPARE_GT, 0, run, &sentinel) == MA_EINVAL);
        CHECK(where(value, 2, MA_COMPARE_GT, 0, run, &sentinel) == MA_EINVAL);
        CHECK(where(value, 0, 6, 0, run, &sentinel) == MA_ENOTSUP);
        CHECK(where(value, 1, MA_COMPARE_GT, 0, run, &sentinel) == MA_ENOTSUP);
        CHECK(where(narrow, 0, MA_COMPARE_EQ, 128, run, &sentinel) == MA_EINVAL);
        CHECK(where(narrow, 0, MA_COMPARE_EQ, uint64_t(-129), run, &sentinel) == MA_EINVAL);
        CHECK(sentinel == reinterpret_cast<ma_table*>(uintptr_t{17}));
    }
    CHECK(memory(ctx).peak_bytes == before.peak_bytes && same_accounting(before, memory(ctx)));
    CHECK(where(narrow, 0, MA_COMPARE_EQ, uint64_t(-128), MA_EXECUTION_AUTO, &result) == MA_OK);
    CHECK(table_info(result).num_rows == 1);
    ma_table_release(result);
    ma_table_release(narrow);
    ma_chunked_release(small_chunks);
    ma_column_release(small_column);
    ma_table_release(value);
    ma_context_release(ctx);
}

static void zero_columns_zero_rows_and_range_limit() {
    auto* ctx = context();
    RootSchema empty_schema({});
    ma_table* rows_only = nullptr;
    CHECK(ma_table_create(ctx, &empty_schema.root, nullptr, 0, 5, &rows_only) == MA_OK);
    CHECK(table_info(rows_only).num_ranges == 1);
    {
        Stream stream;
        CHECK(ma_table_export_stream(rows_only, &stream.value) == MA_OK);
        Export batch, end;
        CHECK(stream.next(&batch.array) == 0 && batch.array.length == 5 && batch.array.n_children == 0);
        CHECK(stream.next(&end.array) == 0 && !end.array.release);
    }
    static const int64_t positions[] = {4, 99, 0};
    static const uint8_t middle_null[] = {0x05};
    Fixture indices("l", 3, {middle_null, positions}, 1);
    auto* index_column = import(ctx, indices);
    auto* index_chunks = chunked(ctx, index_column, {index_column});
    ma_table* taken = nullptr;
    auto* split_indices = chunked(ctx, index_column, {index_column, index_column});
    CHECK(ma_table_take(ctx, rows_only, split_indices, MA_EXECUTION_CPU, &taken) == MA_OK);
    CHECK(table_info(taken).num_rows == 6 && table_info(taken).num_ranges == 2);
    ma_chunked_release(split_indices);
    static const uint8_t mask_valid[] = {0x1b}, mask_values[] = {0x19};
    Fixture mask("b", 5, {mask_valid, mask_values}, 1);
    auto* mask_column = import(ctx, mask);
    auto* mask_chunks = chunked(ctx, mask_column, {mask_column});
    ma_table* filtered = nullptr;
    CHECK(ma_table_filter(ctx, rows_only, mask_chunks, MA_NULL_SELECTION_EMIT_NULL, MA_EXECUTION_CPU, &filtered) == MA_OK);
    CHECK(table_info(filtered).num_rows == 4); // rows 0, 3, 4 and the null selection at row 2

    // A column with no chunks still defines a zero-row table and its schema.
    static const int64_t one[] = {1};
    Fixture type("l", 1, {nullptr, one});
    auto* type_column = import(ctx, type);
    auto* no_chunks = chunked(ctx, type_column, {});
    auto* no_rows = table(ctx, {no_chunks}, 0);
    CHECK(table_info(no_rows).num_ranges == 0);
    {
        Stream stream;
        CHECK(ma_table_export_stream(no_rows, &stream.value) == MA_OK);
        Export end;
        CHECK(stream.next(&end.array) == 0 && !end.array.release);
        ArrowSchema schema{};
        CHECK(stream.value.get_schema(&stream.value, &schema) == 0 && schema.n_children == 1);
        schema.release(&schema);
    }

    // Boundaries at every even and every odd row interleave into one range per row.
    Fixture pair("n", 2, {}, 2), single("n", 1, {}, 1);
    auto* pair_column = import(ctx, pair);
    auto* single_column = import(ctx, single);
    std::vector<ma_column*> even(600000, pair_column), odd(600001, pair_column);
    odd.front() = odd.back() = single_column;
    auto* even_chunks = chunked(ctx, pair_column, even);
    auto* odd_chunks = chunked(ctx, pair_column, odd);
    auto* half = table(ctx, {even_chunks}, 1200000);
    CHECK(table_info(half).num_ranges == 600000);
    RootSchema both_schema({even_chunks, odd_chunks});
    ma_chunked_column* both[] = {even_chunks, odd_chunks};
    auto* sentinel = reinterpret_cast<ma_table*>(uintptr_t{17});
    CHECK(ma_table_create(ctx, &both_schema.root, both, 2, 1200000, &sentinel) == MA_EOOM);
    CHECK(sentinel == reinterpret_cast<ma_table*>(uintptr_t{17}));

    for (auto* handle : {rows_only, taken, filtered, no_rows, half}) ma_table_release(handle);
    for (auto* collection : {index_chunks, mask_chunks, no_chunks, even_chunks, odd_chunks}) ma_chunked_release(collection);
    for (auto* column : {index_column, mask_column, type_column, pair_column, single_column}) ma_column_release(column);
    ma_context_release(ctx);
}

static void fork_guards() {
    auto* ctx = context();
    TwoColumns source(ctx);
    auto* value = table(ctx, {source.numbers, source.words}, 6);
    Stream stream;
    CHECK(ma_table_export_stream(value, &stream.value) == MA_OK);
    const auto child = fork();
    CHECK(child >= 0);
    if (!child) {
        alarm(5);
        ma_table_info details{};
        details.struct_size = sizeof(details);
        details.abi_version = MA_ARROW_ABI_VERSION;
        details.num_rows = 99;
        CHECK(ma_table_get_info(value, &details) == MA_ESTATE && details.num_rows == 99);
        ArrowArray batch{};
        CHECK(stream.next(&batch) == EIO && !batch.release);
        storage_kind = MA_BUFFER_CPU;
        auto* fresh = context();
        auto* sentinel = reinterpret_cast<ma_table*>(uintptr_t{17});
        CHECK(ma_table_combine(fresh, value, MA_EXECUTION_CPU, &sentinel) == MA_ESTATE);
        ma_context_release(fresh);
        _exit(0);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    ma_table_release(value);
    ma_context_release(ctx);
}

static uint64_t table_copied_bytes(ma_table* value) {
    uint64_t total = 0;
    for (int64_t field = 0; field < table_info(value).num_columns; ++field) {
        ma_chunked_column* column = nullptr;
        CHECK(ma_table_get_column(value, field, &column) == MA_OK);
        for (int64_t index = 0; index < chunk_count(column); ++index) {
            ma_column* chunk = nullptr;
            CHECK(ma_chunked_get_chunk(column, index, &chunk) == MA_OK);
            total += info(chunk).copied_bytes;
            ma_column_release(chunk);
        }
        ma_chunked_release(column);
    }
    return total;
}
static ma_status import_table(ma_context* ctx, ma_table* source, uint32_t policy, ma_table** out) {
    Stream exported;
    CHECK(ma_table_export_stream(source, &exported.value) == MA_OK);
    const ma_arrow_import_options options{sizeof(options), MA_ARROW_ABI_VERSION, policy, 0, MA_ARROW_MAX_CHUNKS,
                                          INT64_MAX, {0, 0}};
    return ma_table_import_stream(ctx, &exported.value, &options, out);
}
// A table whose batches are whole chunks comes back without copies; batches that
// are offset views of a chunk are copied, so NEVER rejects them.
static void own_table_stream_reimport() {
    auto* ctx = context();
    static const int64_t values[] = {10, 11, 12};
    static const uint8_t middle_null[] = {0x05};
    static const int32_t offsets[] = {0, 1, 3, 3};
    Fixture n("l", 3, {middle_null, values}, 1), w("u", 3, {nullptr, offsets, "abb"});
    auto* numbers_chunk = import(ctx, n);
    auto* words_chunk = import(ctx, w);
    auto* numbers = chunked(ctx, numbers_chunk, {numbers_chunk});
    auto* words = chunked(ctx, words_chunk, {words_chunk});
    auto* whole = table(ctx, {numbers, words}, 3);
    const auto before = memory(ctx);
    for (const uint32_t policy : {MA_COPY_AUTO, MA_COPY_NEVER}) {
        ma_table* again = nullptr;
        CHECK(import_table(ctx, whole, policy, &again) == MA_OK);
        CHECK(table_info(again).num_rows == 3 && table_copied_bytes(again) == 0);
        CHECK(same_accounting(memory(ctx), before));
        const auto left = read_rows(whole), right = read_rows(again);
        CHECK(left.numbers == right.numbers && left.number_valid == right.number_valid && left.words == right.words);
        ma_table_release(again);
    }
    auto* other = context();
    auto* sentinel = reinterpret_cast<ma_table*>(uintptr_t{17});
    CHECK(import_table(other, whole, MA_COPY_NEVER, &sentinel) == MA_ENOTSUP);
    CHECK(sentinel == reinterpret_cast<ma_table*>(uintptr_t{17}) && memory(other).owned_bytes == 0);
    ma_table* copied = nullptr;
    CHECK(import_table(other, whole, MA_COPY_AUTO, &copied) == MA_OK);
    CHECK(table_copied_bytes(copied) > 0);
    ma_table_release(copied);
    ma_context_release(other);

    TwoColumns ranged(ctx); // ranges 1|2|2|1 cut chunks into offset views
    auto* views = table(ctx, {ranged.numbers, ranged.words}, 6);
    CHECK(import_table(ctx, views, MA_COPY_NEVER, &sentinel) == MA_ENOTSUP);
    ma_table* sliced = nullptr;
    CHECK(import_table(ctx, views, MA_COPY_AUTO, &sliced) == MA_OK);
    CHECK(table_copied_bytes(sliced) > 0);
    const auto left = read_rows(views), right = read_rows(sliced);
    CHECK(left.numbers == right.numbers && left.number_valid == right.number_valid && left.words == right.words);
    ma_table_release(sliced);
    ma_table_release(views);
    ma_table_release(whole);
    for (auto* column : {numbers, words}) ma_chunked_release(column);
    for (auto* chunk : {numbers_chunk, words_chunk}) ma_column_release(chunk);
    ma_context_release(ctx);
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--metal") == 0) storage_kind = MA_BUFFER_METAL;
    aligned_ranges_and_zero_copy_batches();
    stream_import_and_record_batch_rules();
    table_selection_and_explicit_coalescing();
    validation_preserves_outputs();
    non_nullable_field_rejects_null_rows();
    integer_predicate_selection();
    zero_columns_zero_rows_and_range_limit();
    own_table_stream_reimport();
    fork_guards();
    std::puts("Native tables: aligned ranges, zero-copy batches, stream import, selection, coalescing, limits and fork guards passed");
}
