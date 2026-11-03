// Shared native fixtures for Arrow selection and table tests.
#pragma once
#include "ma_arrow.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s failed line %d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)
inline uint32_t storage_kind = MA_BUFFER_CPU;
struct Fixture {
    std::string format;
    ArrowSchema schema{};
    ArrowArray array{};
    std::vector<const void*> buffers;
    std::vector<ArrowSchema*> child_schemas;
    std::vector<ArrowArray*> child_arrays;
    Fixture(const char* type, int64_t length, std::initializer_list<const void*> input,
            int64_t null_count = 0) : format(type), buffers(input) {
        schema.format = format.c_str();
        schema.flags = ARROW_FLAG_NULLABLE;
        schema.release = release_schema;
        array.length = length;
        array.null_count = null_count;
        array.n_buffers = static_cast<int64_t>(buffers.size());
        array.buffers = buffers.empty() ? nullptr : buffers.data();
        array.release = release_array;
    }
    void children(std::initializer_list<Fixture*> values) {
        for (auto* child : values) {
            child_schemas.push_back(&child->schema);
            child_arrays.push_back(&child->array);
        }
        schema.n_children = array.n_children = static_cast<int64_t>(child_schemas.size());
        schema.children = child_schemas.data();
        array.children = child_arrays.data();
    }
    void dictionary(Fixture& value) {
        schema.dictionary = &value.schema;
        array.dictionary = &value.array;
    }
    static void release_array(ArrowArray* source) {
        for (int64_t index = 0; index < source->n_children; ++index)
            if (source->children[index]->release) source->children[index]->release(source->children[index]);
        if (source->dictionary && source->dictionary->release) source->dictionary->release(source->dictionary);
        source->release = nullptr;
    }
    static void release_schema(ArrowSchema* source) {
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
// MA_TEST_POISON_UNWRITTEN=1 poisons unwritten output bytes in every context.
inline ma_context* context(uint64_t limit = 64 << 20) {
    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = storage_kind;
    options.flags = std::getenv("MA_TEST_POISON_UNWRITTEN") ? MA_CONTEXT_POISON_UNWRITTEN : 0;
    options.memory_limit_bytes = limit;
    ma_context* result = nullptr;
    CHECK(ma_context_create(&options, &result) == MA_OK);
    return result;
}
inline ma_memory_info memory(ma_context* ctx) {
    ma_memory_info result{};
    result.struct_size = sizeof(result);
    result.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_memory_info(ctx, &result) == MA_OK);
    return result;
}
inline ma_column_info info(ma_column* column) {
    ma_column_info result{};
    result.struct_size = sizeof(result);
    result.abi_version = MA_ARROW_ABI_VERSION;
    CHECK(ma_column_get_info(column, &result) == MA_OK);
    return result;
}
inline ma_column* import(ma_context* ctx, Fixture& fixture) {
    ma_column* column = nullptr;
    CHECK(ma_column_import(ctx, &fixture.array, &fixture.schema, nullptr, &column) == MA_OK);
    return column;
}
inline ma_column* take(ma_context* ctx, ma_column* values, ma_column* indices) {
    ma_column* result = nullptr;
    CHECK(ma_column_take(ctx, values, indices, MA_EXECUTION_CPU, &result) == MA_OK && result);
    return result;
}
inline ma_chunked_column* chunked(ma_context* ctx, ma_column* type, std::vector<ma_column*> chunks) {
    ArrowSchema schema{};
    CHECK(ma_column_export_schema(type, &schema) == MA_OK);
    ma_chunked_column* result = nullptr;
    CHECK(ma_chunked_create(ctx, &schema, chunks.data(), static_cast<int64_t>(chunks.size()), &result) == MA_OK);
    schema.release(&schema);
    return result;
}
template<class T> T at(const void* buffer, int64_t index) {
    T value;
    std::memcpy(&value, static_cast<const char*>(buffer) + index * static_cast<int64_t>(sizeof(T)), sizeof(T));
    return value;
}
inline bool same_accounting(const ma_memory_info& left, const ma_memory_info& right) {
    return left.owned_bytes == right.owned_bytes && left.reserved_bytes == right.reserved_bytes &&
           left.allocation_count == right.allocation_count;
}

