#include "ma_arrow.h"

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "Arrow column failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
static uint32_t storage_kind = MA_BUFFER_CPU;

struct Fixture {
    std::string format;
    ArrowSchema schema{};
    ArrowArray array{};
    std::vector<const void*> buffers;
    std::vector<ArrowSchema*> child_schemas;
    std::vector<ArrowArray*> child_arrays;
    std::atomic<unsigned> array_releases{0}, schema_releases{0};
    Fixture(const char* type, int64_t length, std::initializer_list<const void*> input,
            int64_t offset = 0, int64_t null_count = 0) : format(type), buffers(input) {
        schema.format = format.c_str();
        schema.flags = ARROW_FLAG_NULLABLE;
        schema.release = release_schema;
        schema.private_data = this;
        array.length = length;
        array.offset = offset;
        array.null_count = null_count;
        array.n_buffers = static_cast<int64_t>(buffers.size());
        array.buffers = buffers.empty() ? nullptr : buffers.data();
        array.release = release_array;
        array.private_data = this;
    }
    void children(std::initializer_list<Fixture*> values) {
        for (auto* child : values) {
            child_schemas.push_back(&child->schema);
            child_arrays.push_back(&child->array);
        }
        schema.n_children = static_cast<int64_t>(child_schemas.size());
        schema.children = child_schemas.data();
        array.n_children = static_cast<int64_t>(child_arrays.size());
        array.children = child_arrays.data();
    }
    void dictionary(Fixture& value) {
        schema.dictionary = &value.schema;
        array.dictionary = &value.array;
    }
    static void release_array(ArrowArray* source) {
        auto& self = *static_cast<Fixture*>(source->private_data);
        ++self.array_releases;
        for (int64_t index = 0; index < source->n_children; ++index)
            if (source->children[index]->release) source->children[index]->release(source->children[index]);
        if (source->dictionary && source->dictionary->release) source->dictionary->release(source->dictionary);
        source->release = nullptr;
    }
    static void release_schema(ArrowSchema* source) {
        auto& self = *static_cast<Fixture*>(source->private_data);
        ++self.schema_releases;
        for (int64_t index = 0; index < source->n_children; ++index)
            if (source->children[index]->release) source->children[index]->release(source->children[index]);
        if (source->dictionary && source->dictionary->release) source->dictionary->release(source->dictionary);
        source->release = nullptr;
    }
};
struct Export {
    ArrowArray array{};
    ArrowSchema schema{};
    ~Export() {
        if (array.release) array.release(&array);
        if (schema.release) schema.release(&schema);
    }
};
static ma_context* context(uint64_t limit = 16 << 20, uint32_t flags = 0) {
    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = storage_kind;
    options.flags = flags;
    options.memory_limit_bytes = limit;
    ma_context* result = nullptr;
    CHECK(ma_context_create(&options, &result) == MA_OK);
    return result;
}
static uint64_t capacity(uint64_t bytes) {
    const uint64_t alignment = storage_kind == MA_BUFFER_METAL ? static_cast<uint64_t>(sysconf(_SC_PAGESIZE)) : 64;
    return (bytes + 64 + alignment - 1) / alignment * alignment;
}
static ma_memory_info memory(ma_context* ctx) {
    ma_memory_info result{};
    result.struct_size = sizeof(result);
    result.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_memory_info(ctx, &result) == MA_OK);
    return result;
}
static ma_column_info info(ma_column* column) {
    ma_column_info result{};
    result.struct_size = sizeof(result);
    result.abi_version = MA_ARROW_ABI_VERSION;
    CHECK(ma_column_get_info(column, &result) == MA_OK);
    return result;
}
static ma_column* import(ma_context* ctx, Fixture& fixture) {
    ma_column* column = nullptr;
    CHECK(ma_column_import(ctx, &fixture.array, &fixture.schema, nullptr, &column) == MA_OK);
    CHECK(column && !fixture.array.release && !fixture.schema.release);
    CHECK(fixture.array_releases == 1 && fixture.schema_releases == 1);
    return column;
}
static void failure(ma_context* ctx, Fixture& fixture, ma_status expected = MA_EINVAL,
                    const ma_arrow_import_options* options = nullptr) {
    auto* output = reinterpret_cast<ma_column*>(uintptr_t{17});
    const auto before_array = fixture.array;
    const auto before_schema = fixture.schema;
    const auto before_memory = memory(ctx);
    const auto status = ma_column_import(ctx, &fixture.array, &fixture.schema, options, &output);
    if (status != expected) {
        char message[512]{};
        ma_context_error_copy(ctx, message, sizeof(message));
        std::fprintf(stderr, "format=%s length=%lld offset=%lld expected=%d actual=%d: %s\n", fixture.format.c_str(),
                     static_cast<long long>(fixture.array.length), static_cast<long long>(fixture.array.offset), expected, status, message);
    }
    CHECK(status == expected);
    CHECK(output == reinterpret_cast<ma_column*>(uintptr_t{17}));
    CHECK(std::memcmp(&fixture.array, &before_array, sizeof(before_array)) == 0);
    CHECK(std::memcmp(&fixture.schema, &before_schema, sizeof(before_schema)) == 0);
    CHECK(fixture.array_releases == 0 && fixture.schema_releases == 0);
    const auto after = memory(ctx);
    CHECK(after.owned_bytes == before_memory.owned_bytes && after.reserved_bytes == before_memory.reserved_bytes);
    CHECK(after.allocation_count == before_memory.allocation_count);
}
template<class T> static T at(const void* buffer, size_t index) {
    T value{};
    std::memcpy(&value, static_cast<const unsigned char*>(buffer) + index * sizeof(T), sizeof(T));
    return value;
}

static void retained_fixed_values_buffers() {
    auto* ctx = context();
    int32_t input[]{11, 22, 33, 44};
    Fixture slice("i", 2, {nullptr, input}, 1);
    ma_column* column = import(ctx, slice);
    // A normalized foreign slice is a new native snapshot of rows 1 and 2.
    input[1] = -1;
    ma_buffer* buffer = nullptr;
    CHECK(ma_column_get_values_buffer(column, nullptr) == MA_EINVAL);
    CHECK(ma_column_get_values_buffer(column, &buffer) == MA_OK && buffer);
    const void* ptr = nullptr;
    uint64_t bytes = 0;
    CHECK(ma_buffer_data(buffer, &ptr, &bytes) == MA_OK && bytes == 2 * sizeof(int32_t));
    {
        Export held;
        CHECK(ma_column_export(column, &held.array, &held.schema) == MA_OK);
        CHECK(held.array.offset == 0 && held.array.buffers[1] == ptr);
    }
    ma_column_release(column);
    ma_context_release(ctx);
    CHECK(ma_buffer_data(buffer, &ptr, &bytes) == MA_OK && bytes == 2 * sizeof(int32_t));
    CHECK(at<int32_t>(ptr, 0) == 22 && at<int32_t>(ptr, 1) == 33);
    ma_buffer_release(buffer);

    ctx = context();
    const double floating[]{1.5, -3.5};
    Fixture doubles("g", 2, {nullptr, floating});
    column = import(ctx, doubles);
    CHECK(ma_column_get_values_buffer(column, &buffer) == MA_OK);
    CHECK(ma_buffer_data(buffer, &ptr, &bytes) == MA_OK && bytes == sizeof(floating));
    CHECK(at<double>(ptr, 1) == -3.5);
    ma_buffer_release(buffer);
    ma_column_release(column);

    auto* sentinel = reinterpret_cast<ma_buffer*>(uintptr_t{17});
    CHECK(ma_column_get_values_buffer(nullptr, &sentinel) == MA_EINVAL);
    const auto unsupported = [&](Fixture& fixture) {
        ma_column* value = import(ctx, fixture);
        CHECK(ma_column_get_values_buffer(value, &sentinel) == MA_ENOTSUP);
        CHECK(sentinel == reinterpret_cast<ma_buffer*>(uintptr_t{17}));
        ma_column_release(value);
    };
    uint8_t valid = 0x01;
    Fixture nulls("i", 2, {&valid, input}, 0, 1);
    unsupported(nulls);
    Fixture boolean("b", 1, {nullptr, &valid});
    unsupported(boolean);
    Fixture empty("i", 0, {nullptr, nullptr});
    unsupported(empty);
    Fixture temporal("tdD", 1, {nullptr, input});
    unsupported(temporal);
    int32_t code = 0;
    Fixture indices("i", 1, {nullptr, &code});
    Fixture dictionary("i", 1, {nullptr, input});
    indices.dictionary(dictionary);
    unsupported(indices);

    if (storage_kind == MA_BUFFER_METAL) {
        // Even an immutable, offset-zero Metal registration belongs to the
        // foreign producer, whose containing page can include unrelated bytes.
        const size_t page = static_cast<size_t>(getpagesize());
        void* mapping = mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        CHECK(mapping != MAP_FAILED);
        std::memcpy(mapping, input, sizeof(input));
        Fixture foreign("i", 4, {nullptr, mapping});
        CHECK(ma_column_import_integer_nocopy(ctx, &foreign.array, &foreign.schema,
              mapping, page, nullptr, 0, &column) == MA_OK);
        CHECK(ma_column_get_values_buffer(column, &sentinel) == MA_ENOTSUP);
        CHECK(sentinel == reinterpret_cast<ma_buffer*>(uintptr_t{17}));
        ma_column_release(column);
        CHECK(foreign.array_releases == 1 && munmap(mapping, page) == 0);
    }
    ma_context_release(ctx);
}

static void slices_nulls_and_exact_release() {
    auto* ctx = context();
    std::array<int64_t, 8> values{10, 20, 30, 40, 50, 60, 70, 80};
    unsigned char valid = 0b10110111;
    Fixture input("l", 5, {&valid, values.data()}, 2, -1); // physical rows2..6: V,N,V,V,N
    auto* column = import(ctx, input);
    const auto details = info(column);
    CHECK(details.length == 5 && details.offset == 0 && details.null_count == 2);
    CHECK(details.copied_bytes == 41 && details.owned_capacity_bytes == capacity(40) + capacity(1));
    CHECK(details.normalized_empty_arrays == 0);
    values.fill(-1);
    valid = 0;
    Export output;
    CHECK(ma_column_export(column, &output.array, &output.schema) == MA_OK);
    CHECK(output.array.offset == 0 && output.array.null_count == 2 && output.array.n_buffers == 2);
    CHECK(*static_cast<const unsigned char*>(output.array.buffers[0]) == 0b00001101);
    CHECK(at<int64_t>(output.array.buffers[1], 0) == 30 && at<int64_t>(output.array.buffers[1], 4) == 70);
    CHECK(output.array.buffers[1] != values.data());
    ma_column_retain(column);
    ma_column_release(column);
    ma_column_release(column);
    CHECK(memory(ctx).owned_bytes == details.owned_capacity_bytes);
    output.array.release(&output.array);
    CHECK(memory(ctx).owned_bytes == 0);
    ma_context_release(ctx);
    CHECK(std::strcmp(output.schema.format, "l") == 0); // independent schema owner

    ctx = context();
    unsigned char bits[] = {0b10110110, 0b00000001};
    Fixture boolean("b", 6, {nullptr, bits}, 3);
    column = import(ctx, boolean);
    Export boolean_output;
    CHECK(ma_column_export(column, &boolean_output.array, &boolean_output.schema) == MA_OK);
    CHECK(*static_cast<const unsigned char*>(boolean_output.array.buffers[1]) == 0b00110110);
    CHECK(!boolean_output.array.buffers[0]);
    ma_column_release(column);
    ma_context_release(ctx);

    ctx = context();
    Fixture nulls("n", 4, {}, 0, -1);
    column = import(ctx, nulls);
    CHECK(info(column).null_count == 4 && info(column).copied_bytes == 0);
    Export null_output;
    CHECK(ma_column_export(column, &null_output.array, &null_output.schema) == MA_OK);
    CHECK(null_output.array.n_buffers == 0 && null_output.array.null_count == 4);
    ma_column_release(column);
    ma_context_release(ctx);
}

// Every bit offset and boundary length, including dirty tail bits, must give
// the same snapshot as a bit-at-a-time reference even on poisoned storage.
static void bitmap_snapshot_boundaries() {
    for (const uint32_t flags : {0u, MA_CONTEXT_POISON_UNWRITTEN}) {
        auto* ctx = context(16 << 20, flags);
        for (int offset = 0; offset < 16; ++offset) {
            for (const int length : {0, 1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65, 127, 128, 129, 511}) {
                for (int pattern = 0; pattern < 4; ++pattern) {
                    const auto input_bytes = static_cast<size_t>((offset + length + 7) / 8);
                    const auto output_bytes = static_cast<size_t>((length + 7) / 8);
                    std::vector<unsigned char> valid(input_bytes), values(input_bytes);
                    std::vector<unsigned char> expected_valid(output_bytes), expected_values(output_bytes);
                    for (size_t i = 0; i < input_bytes; ++i) {
                        valid[i] = pattern == 0 ? 0 : pattern == 1 ? 0xff : static_cast<unsigned char>(i * 73 + 0x95);
                        values[i] = static_cast<unsigned char>(i * 41 + 0xdb);
                    }
                    int64_t nulls = 0;
                    for (int row = 0; row < length; ++row) {
                        const auto input = offset + row;
                        const bool is_valid = (valid[input / 8] >> (input % 8)) & 1u;
                        const bool value = (values[input / 8] >> (input % 8)) & 1u;
                        nulls += !is_valid;
                        if (is_valid) expected_valid[row / 8] |= static_cast<unsigned char>(1u << (row % 8));
                        if (value) expected_values[row / 8] |= static_cast<unsigned char>(1u << (row % 8));
                    }
                    // Alternate unknown and declared counts, exercising both
                    // bitmap counting and the consistency check.
                    Fixture input("b", length, {valid.data(), values.data()}, offset,
                                  pattern == 2 ? -1 : nulls);
                    auto* column = import(ctx, input);
                    CHECK(info(column).null_count == nulls);
                    CHECK(info(column).copied_bytes == output_bytes * (nulls ? 2 : 1));
                    Export result;
                    CHECK(ma_column_export(column, &result.array, &result.schema) == MA_OK);
                    CHECK(result.array.offset == 0 && result.array.null_count == nulls);
                    if (output_bytes) {
                        CHECK(std::memcmp(result.array.buffers[1], expected_values.data(), output_bytes) == 0);
                        if (nulls) CHECK(std::memcmp(result.array.buffers[0], expected_valid.data(), output_bytes) == 0);
                        else CHECK(!result.array.buffers[0]);
                    }
                    ma_column_release(column);
                }
            }
        }
        // A bogus declared count must still fail before consuming the input.
        unsigned char valid[] = {0xff, 0xfe, 0xff};
        unsigned char values[] = {0xff, 0xff, 0xff};
        Fixture wrong("b", 17, {valid, values}, 3, 0);
        failure(ctx, wrong);
        // An entirely null array may omit its values buffer; this route must
        // remain zero-filled even when other snapshot buffers are unfilled.
        unsigned char no_valid = 0;
        Fixture missing_values("l", 3, {&no_valid, nullptr}, 0, 3);
        auto* column = import(ctx, missing_values);
        Export result;
        CHECK(ma_column_export(column, &result.array, &result.schema) == MA_OK);
        for (size_t row = 0; row < 3; ++row) CHECK(at<int64_t>(result.array.buffers[1], row) == 0);
        ma_column_release(column);
        ma_context_release(ctx);
    }
}

static void retained_nested_exports_and_threads() {
    auto* ctx = context();
    int32_t numbers[] = {99, 12, 13, 14};
    int32_t offsets[] = {0, 1, 3, 6, 7};
    const char text[] = "abbcccd";
    Fixture integers("i", 4, {nullptr, numbers});
    Fixture strings("u", 4, {nullptr, offsets, text});
    Fixture root("+s", 2, {nullptr}, 1);
    root.children({&integers, &strings});
    auto* column = import(ctx, root);
    CHECK(integers.array_releases == 1 && integers.schema_releases == 1);
    CHECK(strings.array_releases == 1 && strings.schema_releases == 1);
    Export first, second;
    CHECK(ma_column_export(column, &first.array, &first.schema) == MA_OK);
    CHECK(ma_column_export(column, &second.array, &second.schema) == MA_OK);
    CHECK(first.array.private_data != second.array.private_data);
    CHECK(first.array.children != second.array.children && first.schema.children != second.schema.children);
    CHECK(first.array.children[1]->length == 2 && first.array.children[1]->offset == 0);
    CHECK(at<int32_t>(first.array.children[1]->buffers[1], 0) == 0);
    CHECK(at<int32_t>(first.array.children[1]->buffers[1], 2) == 5);
    CHECK(std::memcmp(first.array.children[1]->buffers[2], "bbccc", 5) == 0);

    ArrowArray moved_root = first.array;
    first.array.release = nullptr;
    first.array = {};
    ArrowSchema moved_schema = first.schema;
    first.schema.release = nullptr;
    first.schema = {};
    ma_column_release(column);
    ma_context_release(ctx);
    std::thread release_other([&] {
        second.array.release(&second.array);
        second.schema.release(&second.schema);
    });
    release_other.join();
    CHECK(at<int32_t>(moved_root.children[0]->buffers[1], 0) == 12);

    ArrowArray moved_child = *moved_root.children[1];
    moved_root.children[1]->release = nullptr;
    ArrowSchema moved_child_schema = *moved_schema.children[1];
    moved_schema.children[1]->release = nullptr;
    moved_root.release(&moved_root);
    moved_schema.release(&moved_schema);
    CHECK(std::strcmp(moved_child_schema.format, "u") == 0);
    CHECK(std::memcmp(moved_child.buffers[2], "bbccc", 5) == 0);
    std::thread release_child([&] {
        moved_child.release(&moved_child);
        moved_child_schema.release(&moved_child_schema);
    });
    release_child.join();
    CHECK(!moved_child.release && !moved_child_schema.release);
}

static void dictionaries_and_lists() {
    auto* ctx = context();
    const uint8_t indices[] = {2, 0, 1};
    const int32_t dictionary_values[] = {111, 222, 333};
    Fixture dictionary("i", 3, {nullptr, dictionary_values});
    Fixture source("C", 2, {nullptr, indices}, 1);
    source.dictionary(dictionary);
    source.schema.flags |= ARROW_FLAG_DICTIONARY_ORDERED;
    auto* column = import(ctx, source);
    CHECK(dictionary.array_releases == 1 && dictionary.schema_releases == 1);
    Export output;
    CHECK(ma_column_export(column, &output.array, &output.schema) == MA_OK);
    CHECK(output.array.dictionary && output.schema.dictionary);
    CHECK(output.schema.flags & ARROW_FLAG_DICTIONARY_ORDERED);
    CHECK(at<uint8_t>(output.array.buffers[1], 0) == 0 && at<uint8_t>(output.array.buffers[1], 1) == 1);
    ArrowArray moved = *output.array.dictionary;
    output.array.dictionary->release = nullptr;
    output.array.release(&output.array);
    ma_column_release(column);
    ma_context_release(ctx);
    CHECK(at<int32_t>(moved.buffers[1], 2) == 333);
    moved.release(&moved);

    ctx = context();
    int64_t list_offsets[] = {1, 2, 4, 5};
    int32_t values[] = {10, 11, 12, 13, 14, 15};
    Fixture child("i", 6, {nullptr, values});
    Fixture list("+L", 2, {nullptr, list_offsets}, 1);
    list.children({&child});
    column = import(ctx, list);
    Export list_output;
    CHECK(ma_column_export(column, &list_output.array, &list_output.schema) == MA_OK);
    CHECK(at<int64_t>(list_output.array.buffers[1], 0) == 0 && at<int64_t>(list_output.array.buffers[1], 2) == 3);
    CHECK(list_output.array.children[0]->length == 3);
    CHECK(at<int32_t>(list_output.array.children[0]->buffers[1], 0) == 12);
    ma_column_release(column);
    ma_context_release(ctx);

    ctx = context();
    Fixture fixed_child("i", 6, {nullptr, values});
    Fixture fixed_list("+w:2", 2, {nullptr}, 1);
    fixed_list.children({&fixed_child});
    column = import(ctx, fixed_list);
    Export fixed_output;
    CHECK(ma_column_export(column, &fixed_output.array, &fixed_output.schema) == MA_OK);
    CHECK(fixed_output.array.children[0]->length == 4);
    CHECK(at<int32_t>(fixed_output.array.children[0]->buffers[1], 0) == 12);
    ma_column_release(column);
    ma_context_release(ctx);
}

static void empty_recursive_variable_arrays() {
    auto* ctx = context();
    // Empty views deliberately have absurd offsets and no offset/data buffers:
    // normalization must never dereference them, including the nested child.
    Fixture string_child("u", 0, {nullptr, nullptr, nullptr}, 1000000000);
    Fixture list("+l", 0, {nullptr, nullptr}, 999999999);
    list.children({&string_child});
    Fixture root("+s", 0, {nullptr}, 1234567);
    root.children({&list});
    auto* column = import(ctx, root);
    const auto details = info(column);
    CHECK(details.length == 0 && details.normalized_empty_arrays == 3);
    CHECK(details.copied_bytes == 8 && details.owned_capacity_bytes == 2 * capacity(4));
    Export output;
    CHECK(ma_column_export(column, &output.array, &output.schema) == MA_OK);
    auto* out_list = output.array.children[0];
    auto* out_string = out_list->children[0];
    CHECK(!output.array.offset && !out_list->offset && !out_string->offset);
    CHECK(out_list->length == 0 && out_string->length == 0);
    CHECK(at<int32_t>(out_list->buffers[1], 0) == 0 && at<int32_t>(out_string->buffers[1], 0) == 0);
    CHECK(!out_string->buffers[2]);
    ma_column_release(column);
    ma_context_release(ctx);
}

static void malformed_inputs_and_output_atomicity() {
    auto* ctx = context();
    int32_t offsets[] = {0, 3, 2};
    char text[] = "abc";
    Fixture nonmonotonic("u", 2, {nullptr, offsets, text});
    failure(ctx, nonmonotonic);
    offsets[1] = -1;
    failure(ctx, nonmonotonic);
    offsets[1] = 1;
    unsigned char invalid_utf8[] = {0xc0, 0x80};
    int32_t two_bytes[] = {0, 2};
    Fixture invalid_string("u", 1, {nullptr, two_bytes, invalid_utf8});
    failure(ctx, invalid_string);
    int32_t values[] = {1, 2, 3};
    unsigned char valid = 0b00000001;
    Fixture wrong_nulls("i", 2, {&valid, values}, 0, 0);
    failure(ctx, wrong_nulls);
    Fixture absent_validity("i", 2, {nullptr, values}, 0, 1);
    failure(ctx, absent_validity);
    Fixture missing_values("i", 2, {nullptr, nullptr});
    failure(ctx, missing_values);
    Fixture wrong_layout("i", 2, {nullptr});
    failure(ctx, wrong_layout);
    Fixture negative_length("i", -1, {nullptr, values});
    failure(ctx, negative_length);
    Fixture overflow("i", 2, {nullptr, values}, INT64_MAX);
    failure(ctx, overflow, MA_EOVERFLOW);
    Fixture dictionary("i", 2, {nullptr, values});
    const int8_t bad_index[] = {-1};
    Fixture negative_index("c", 1, {nullptr, bad_index});
    negative_index.dictionary(dictionary);
    failure(ctx, negative_index);
    const uint64_t huge_index[] = {UINT64_MAX};
    Fixture out_of_range("L", 1, {nullptr, huge_index});
    out_of_range.dictionary(dictionary);
    failure(ctx, out_of_range);
    CHECK(dictionary.array_releases == 0 && dictionary.schema_releases == 0);
    int32_t list_offsets[] = {0, 5};
    Fixture list_child("i", 3, {nullptr, values});
    Fixture short_child("+l", 1, {nullptr, list_offsets});
    short_child.children({&list_child});
    failure(ctx, short_child);
    Fixture cyclic("+s", 1, {nullptr});
    Fixture leaf("i", 1, {nullptr, values});
    cyclic.children({&leaf});
    cyclic.child_arrays[0] = &cyclic.array;
    failure(ctx, cyclic);
    CHECK(leaf.array_releases == 0 && leaf.schema_releases == 0);

    ma_arrow_import_options options{sizeof(options), MA_ARROW_ABI_VERSION, MA_COPY_NEVER, 0, 10, 10, {0, 0}};
    Fixture never("i", 2, {nullptr, values});
    failure(ctx, never, MA_ENOTSUP, &options);
    options.copy_policy = MA_COPY_ALWAYS;
    options.max_rows = 1;
    failure(ctx, never, MA_EOOM, &options);

    auto* column = import(ctx, never);
    ArrowArray array{};
    array.length = 123;
    ArrowSchema schema{};
    schema.flags = 456;
    schema.release = Fixture::release_schema; // active output must not be touched
    CHECK(ma_column_export(column, &array, &schema) == MA_EINVAL);
    CHECK(!array.release && array.length == 123 && schema.flags == 456 && schema.release == Fixture::release_schema);
    schema.release = nullptr;
    array.release = Fixture::release_array;
    CHECK(ma_column_export(column, &array, &schema) == MA_EINVAL);
    CHECK(array.release == Fixture::release_array && !schema.release && schema.flags == 456);
    ma_column_info unchanged{};
    unchanged.length = 789;
    CHECK(ma_column_get_info(column, &unchanged) == MA_EINVAL && unchanged.length == 789);
    ma_column_release(column);
    CHECK(memory(ctx).owned_bytes == 0 && memory(ctx).reserved_bytes == 0);
    ma_context_release(ctx);
}

static void atomic_full_tree_admission() {
    const uint64_t required = capacity(1) + capacity(8) + capacity(12) + capacity(24);
    auto* ctx = context(required - 1);
    unsigned char valid = 1;
    int32_t numbers[] = {10, 20};
    int32_t offsets[] = {0, 2, 3};
    int64_t values[] = {9, 10, 11};
    Fixture nullable("i", 2, {&valid, numbers}, 0, 1);
    Fixture list_child("l", 3, {nullptr, values});
    Fixture list("+l", 2, {nullptr, offsets});
    list.children({&list_child});
    Fixture root("+s", 2, {nullptr});
    root.children({&nullable, &list});
    failure(ctx, root, MA_EOOM);
    CHECK(nullable.array_releases == 0 && list.array_releases == 0 && list_child.array_releases == 0);
    CHECK(memory(ctx).peak_bytes == 0 && memory(ctx).allocation_count == 0);
    ma_context_release(ctx);

    ctx = context(required);
    auto* column = import(ctx, root);
    CHECK(info(column).copied_bytes == 45 && info(column).owned_capacity_bytes == required);
    CHECK(memory(ctx).owned_bytes == required && memory(ctx).allocation_count == 4);
    CHECK(memory(ctx).reserved_bytes == 0);
    ma_column_release(column);
    // Metal storage may stay cached; it remains charged but holds no allocation.
    const auto released = memory(ctx);
    CHECK(released.owned_bytes == 0 && released.allocation_count == 0 && released.peak_bytes == required);
    CHECK(released.total_bytes == released.cached_bytes);
    ma_context_release(ctx);
}

static void fork_guards() {
    auto* ctx = context();
    int32_t values[] = {7, 8};
    Fixture input("i", 2, {nullptr, values});
    auto* column = import(ctx, input);
    Export exported;
    CHECK(ma_column_export(column, &exported.array, &exported.schema) == MA_OK);
    const auto child = fork();
    CHECK(child >= 0);
    if (!child) {
        alarm(5);
        ma_column_info details{};
        details.struct_size = sizeof(details);
        details.abi_version = MA_ARROW_ABI_VERSION;
        details.length = 99;
        CHECK(ma_column_get_info(column, &details) == MA_ESTATE && details.length == 99);
        ArrowArray output_array{};
        ArrowSchema output_schema{};
        CHECK(ma_column_export(column, &output_array, &output_schema) == MA_ESTATE);
        CHECK(!output_array.release && !output_schema.release);
        ma_column_retain(column);
        ma_column_release(column);
        ma_context_release(ctx);

        // A fresh CPU context and equivalent fresh schema must not bypass the
        // inherited native array owner's process guard.
        storage_kind = MA_BUFFER_CPU;
        auto* fresh = context();
        Fixture fresh_schema("i", 2, {nullptr, values});
        ma_column* imported = nullptr;
        CHECK(ma_column_import(fresh, &exported.array, &fresh_schema.schema, nullptr, &imported) == MA_ESTATE);
        CHECK(!imported && exported.array.release && fresh_schema.schema.release);
        exported.array.release(&exported.array);
        exported.schema.release(&exported.schema);
        ma_context_release(fresh);
        _exit(0);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    ma_column_release(column);
    ma_context_release(ctx);
}

static ma_context* flagged_context(uint32_t flags) {
    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = storage_kind;
    options.flags = flags;
    options.memory_limit_bytes = 16 << 20;
    ma_context* result = nullptr;
    CHECK(ma_context_create(&options, &result) == MA_OK);
    return result;
}
static ma_status reimport(ma_context* ctx, Export& source, uint32_t policy, ma_column** out) {
    const ma_arrow_import_options options{sizeof(options), MA_ARROW_ABI_VERSION, policy, 0, MA_ARROW_MAX_CHUNKS,
                                          std::numeric_limits<int64_t>::max(), {0, 0}};
    return ma_column_import(ctx, &source.array, &source.schema, &options, out);
}
static bool same_accounting(const ma_memory_info& left, const ma_memory_info& right) {
    return left.owned_bytes == right.owned_bytes && left.reserved_bytes == right.reserved_bytes &&
           left.allocation_count == right.allocation_count;
}
static bool bit(const void* bitmap, int64_t index) {
    return (static_cast<const unsigned char*>(bitmap)[index / 8] >> (index % 8)) & 1;
}

// Exports of a context come back without copies: directly, after the consumer
// moved the root, and under MA_COPY_NEVER. Other contexts, consumer slices and
// consumer-substituted buffers are snapshots, and NEVER rejects them unchanged.
static void own_exports_reimport_without_copying() {
    for (const uint32_t flags : {0u, MA_CONTEXT_POISON_UNWRITTEN}) {
        auto* ctx = flagged_context(flags);
        int32_t numbers[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        unsigned char valid[] = {0b11111101, 0b00000001}; // rows 1 and 9 are null
        int32_t offsets[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        const char text[] = "abcdefghij";
        int8_t indices[] = {0, 1, 0, 1, 0, 1, 0, 1, 0, 1};
        int32_t dictionary_offsets[] = {0, 1, 3};
        const char dictionary_text[] = "xyy";
        Fixture ints("i", 10, {valid, numbers}, 0, 2), strings("u", 10, {nullptr, offsets, text});
        Fixture words("u", 2, {nullptr, dictionary_offsets, dictionary_text}), codes("c", 10, {nullptr, indices});
        codes.dictionary(words);
        Fixture root("+s", 10, {nullptr});
        root.children({&ints, &strings, &codes});
        auto* original = import(ctx, root);
        const auto snapshot = info(original);
        CHECK(snapshot.copied_bytes == 2 + 40 + 44 + 10 + 10 + 12 + 3);
        Export reference;
        CHECK(ma_column_export(original, &reference.array, &reference.schema) == MA_OK);
        const auto before = memory(ctx);

        for (const uint32_t policy : {MA_COPY_AUTO, MA_COPY_NEVER}) {
            Export source;
            CHECK(ma_column_export(original, &source.array, &source.schema) == MA_OK);
            Export moved; // a consumer may move the root before handing it back
            moved.array = source.array;
            source.array.release = nullptr;
            moved.schema = source.schema;
            source.schema.release = nullptr;
            ma_column* again = nullptr;
            CHECK(reimport(ctx, moved, policy, &again) == MA_OK);
            CHECK(!moved.array.release && !moved.schema.release);
            const auto details = info(again);
            CHECK(details.copied_bytes == 0 && details.length == 10 && details.null_count == 0);
            CHECK(details.owned_capacity_bytes == snapshot.owned_capacity_bytes);
            CHECK(same_accounting(memory(ctx), before));
            Export back;
            CHECK(ma_column_export(again, &back.array, &back.schema) == MA_OK);
            for (int child = 0; child < 3; ++child)
                for (int64_t index = 0; index < back.array.children[child]->n_buffers; ++index)
                    CHECK(back.array.children[child]->buffers[index] == reference.array.children[child]->buffers[index]);
            CHECK(back.array.children[0]->null_count == 2);
            CHECK(back.array.children[2]->dictionary->buffers[2] == reference.array.children[2]->dictionary->buffers[2]);
            ma_column_release(again);
        }
        CHECK(same_accounting(memory(ctx), before));

        // Another context snapshots; NEVER there leaves both roots untouched.
        auto* other = flagged_context(flags);
        Export cross;
        CHECK(ma_column_export(original, &cross.array, &cross.schema) == MA_OK);
        const auto cross_array = cross.array;
        auto* unchanged = reinterpret_cast<ma_column*>(uintptr_t{17});
        CHECK(reimport(other, cross, MA_COPY_NEVER, &unchanged) == MA_ENOTSUP);
        CHECK(unchanged == reinterpret_cast<ma_column*>(uintptr_t{17}));
        CHECK(std::memcmp(&cross.array, &cross_array, sizeof(cross_array)) == 0 && cross.schema.release);
        CHECK(memory(other).owned_bytes == 0 && memory(other).allocation_count == 0);
        ma_column* copied = nullptr;
        CHECK(reimport(other, cross, MA_COPY_AUTO, &copied) == MA_OK);
        CHECK(info(copied).copied_bytes == snapshot.copied_bytes);
        Export copied_back;
        CHECK(ma_column_export(copied, &copied_back.array, &copied_back.schema) == MA_OK);
        CHECK(copied_back.array.children[0]->buffers[1] != reference.array.children[0]->buffers[1]);
        CHECK(at<int32_t>(copied_back.array.children[0]->buffers[1], 8) == 8);
        ma_column_release(copied);
        ma_context_release(other);

        // MA_COPY_ALWAYS snapshots an own export.
        Export always;
        CHECK(ma_column_export(original, &always.array, &always.schema) == MA_OK);
        ma_column* forced = nullptr;
        CHECK(reimport(ctx, always, MA_COPY_ALWAYS, &forced) == MA_OK);
        CHECK(info(forced).copied_bytes == snapshot.copied_bytes);
        ma_column_release(forced);

        // A consumer slice of the struct root (offset 1, 8 rows) is normalized.
        Export sliced;
        CHECK(ma_column_export(original, &sliced.array, &sliced.schema) == MA_OK);
        sliced.array.offset = 1;
        sliced.array.length = 8;
        const auto sliced_array = sliced.array;
        CHECK(reimport(ctx, sliced, MA_COPY_NEVER, &unchanged) == MA_ENOTSUP);
        CHECK(std::memcmp(&sliced.array, &sliced_array, sizeof(sliced_array)) == 0);
        CHECK(same_accounting(memory(ctx), before));
        ma_column* view = nullptr;
        CHECK(reimport(ctx, sliced, MA_COPY_AUTO, &view) == MA_OK);
        CHECK(info(view).length == 8 && info(view).copied_bytes > 0);
        Export view_back;
        CHECK(ma_column_export(view, &view_back.array, &view_back.schema) == MA_OK);
        const auto& view_ints = *view_back.array.children[0];
        CHECK(view_ints.length == 8 && view_ints.null_count == 1 && !bit(view_ints.buffers[0], 0));
        CHECK(at<int32_t>(view_ints.buffers[1], 1) == 2 && at<int32_t>(view_ints.buffers[1], 7) == 8);
        CHECK(at<int32_t>(view_back.array.children[1]->buffers[1], 0) == 0);
        CHECK(std::memcmp(view_back.array.children[1]->buffers[2], "bcdefghi", 8) == 0);
        CHECK(at<int8_t>(view_back.array.children[2]->buffers[1], 0) == 1);
        // The dictionary is never sliced, so it is still shared.
        CHECK(view_back.array.children[2]->dictionary->buffers[1] == reference.array.children[2]->dictionary->buffers[1]);
        ma_column_release(view);

        // A shorter view whose bitmap keeps its byte length but has a set tail bit.
        unsigned char tail_valid[] = {0b11111101, 0b00000011};
        Fixture tail("i", 10, {tail_valid, numbers}, 0, 1);
        auto* full = import(ctx, tail);
        Export shortened;
        CHECK(ma_column_export(full, &shortened.array, &shortened.schema) == MA_OK);
        const void* full_bitmap = shortened.array.buffers[0];
        shortened.array.length = 9;
        ma_column* short_column = nullptr;
        CHECK(reimport(ctx, shortened, MA_COPY_AUTO, &short_column) == MA_OK);
        CHECK(info(short_column).length == 9 && info(short_column).null_count == 1);
        CHECK(info(short_column).copied_bytes == 2 + 36);
        Export short_back;
        CHECK(ma_column_export(short_column, &short_back.array, &short_back.schema) == MA_OK);
        CHECK(short_back.array.buffers[0] != full_bitmap);
        CHECK(static_cast<const unsigned char*>(short_back.array.buffers[0])[1] == 0b00000001);
        ma_column_release(short_column);

        // A buffer the consumer substituted is copied; the untouched bitmap is shared.
        int32_t foreign[] = {90, 91, 92, 93, 94, 95, 96, 97, 98, 99};
        Export swapped;
        CHECK(ma_column_export(full, &swapped.array, &swapped.schema) == MA_OK);
        const void* substituted[] = {swapped.array.buffers[0], foreign};
        swapped.array.buffers = substituted;
        ma_column* mixed = nullptr;
        CHECK(reimport(ctx, swapped, MA_COPY_AUTO, &mixed) == MA_OK);
        CHECK(info(mixed).copied_bytes == 40);
        Export mixed_back;
        CHECK(ma_column_export(mixed, &mixed_back.array, &mixed_back.schema) == MA_OK);
        CHECK(mixed_back.array.buffers[0] == full_bitmap && mixed_back.array.buffers[1] != foreign);
        foreign[3] = -1;
        CHECK(at<int32_t>(mixed_back.array.buffers[1], 3) == 93);
        ma_column_release(mixed);

        // A re-import keeps the shared payload alive after the original column,
        // its exports and the original handle are gone.
        Export last;
        CHECK(ma_column_export(original, &last.array, &last.schema) == MA_OK);
        ma_column* survivor = nullptr;
        CHECK(reimport(ctx, last, MA_COPY_NEVER, &survivor) == MA_OK);
        ma_column_release(original);
        reference.array.release(&reference.array);
        reference.schema.release(&reference.schema);
        ma_column_release(full);
        Export kept;
        CHECK(ma_column_export(survivor, &kept.array, &kept.schema) == MA_OK);
        CHECK(at<int32_t>(kept.array.children[0]->buffers[1], 8) == 8);
        CHECK(std::memcmp(kept.array.children[2]->dictionary->buffers[2], "xyy", 3) == 0);
        kept.array.release(&kept.array);
        ma_column_release(survivor);
        for (auto* held : {&view_back, &short_back, &mixed_back}) held->array.release(&held->array);
        CHECK(memory(ctx).owned_bytes == 0 && memory(ctx).allocation_count == 0);
        ma_context_release(ctx);
    }
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--metal") == 0) storage_kind = MA_BUFFER_METAL;
    retained_fixed_values_buffers();
    slices_nulls_and_exact_release();
    bitmap_snapshot_boundaries();
    retained_nested_exports_and_threads();
    dictionaries_and_lists();
    empty_recursive_variable_arrays();
    malformed_inputs_and_output_atomicity();
    atomic_full_tree_admission();
    own_exports_reimport_without_copying();
    fork_guards();
    std::puts("Native Arrow column snapshots, offsets, nested ownership, failures and admission passed");
}
