// Column, chunk and table GPU routes against the native CPU routes. Every case
// runs on the CPU route and then forced on the GPU; outputs must match as
// exported Arrow trees (schema, logical buffer bytes, retained dictionaries)
// with the same column accounting, and failures must match in status and
// message. Contexts poison unwritten output; ctest also runs this under the
// Metal API and shader validators.
#include "arrow_test_support.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string_view>
#include <sys/mman.h>

namespace {
std::mt19937_64 rng(20261022);
uint64_t draw(uint64_t bound) { return bound ? rng() % bound : 0; }
uint64_t comparisons = 0;
std::string current; // the case under test, for failure reports

ma_context* gpu_context(uint32_t kind = MA_BUFFER_METAL, uint64_t limit = 4ull << 30) {
    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = kind;
    options.flags = MA_CONTEXT_POISON_UNWRITTEN;
    options.memory_limit_bytes = limit;
    ma_context* result = nullptr;
    CHECK(ma_context_create(&options, &result) == MA_OK);
    return result;
}
std::string diagnostic(ma_context* ctx) {
    char text[512];
    CHECK(ma_context_error_copy(ctx, text, sizeof(text)) == MA_OK);
    return text;
}
// A struct root schema over table columns, released with the helper.
struct RootSchema {
    ArrowSchema root{};
    std::vector<ArrowSchema> fields;
    std::vector<ArrowSchema*> pointers;
    explicit RootSchema(const std::vector<ma_chunked_column*>& columns) : fields(columns.size()) {
        for (size_t index = 0; index < columns.size(); ++index) {
            CHECK(ma_chunked_export_schema(columns[index], &fields[index]) == MA_OK);
            pointers.push_back(&fields[index]);
        }
        root.format = "+s";
        root.n_children = static_cast<int64_t>(pointers.size());
        root.children = pointers.data();
        root.release = [](ArrowSchema* schema) {
            auto* self = static_cast<RootSchema*>(schema->private_data);
            for (auto& field : self->fields)
                if (field.release) field.release(&field);
            schema->release = nullptr;
        };
        root.private_data = this;
    }
    ~RootSchema() {
        if (root.release) root.release(&root);
    }
    RootSchema(const RootSchema&) = delete;
};
ma_execution_info counters(ma_context* ctx) {
    ma_execution_info result{};
    result.struct_size = sizeof(result);
    result.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_execution_info(ctx, &result) == MA_OK);
    return result;
}

// ---- random sources ---------------------------------------------------------

// A whole column's Arrow buffers; chunks import offset views of them.
struct Source {
    std::string format{};
    int64_t length = 0;
    uint64_t width = 0;                 // fixed bytes per value
    std::vector<uint8_t> validity{};    // empty: no bitmap
    std::vector<uint8_t> values{};      // fixed payload or Boolean bits
    std::vector<int32_t> offsets{};     // utf8 / binary / list (32-bit offsets)
    std::vector<int64_t> offsets64{};   // large_utf8 / large_binary / large_list (64-bit offsets)
    std::string data{};                 // utf8 / binary / large_utf8 / large_binary
    std::vector<Source> children{};
    std::shared_ptr<Source> dictionary{};
};
uint64_t width_of(std::string_view format) {
    if (format == "c" || format == "C") return 1;
    if (format == "s" || format == "S") return 2;
    if (format == "i" || format == "I" || format == "f" || format == "tdD") return 4;
    if (format == "l" || format == "L" || format == "g" || format.starts_with("ts") || format == "tdm") return 8;
    if (format.starts_with("w:")) return std::stoull(std::string(format.substr(2)));
    if (format.starts_with("d:")) return format.ends_with(",256") ? 32 : 16;
    return 0;
}
std::vector<uint8_t> bits(int64_t length, double probability) {
    std::vector<uint8_t> result(static_cast<size_t>(length / 8 + 1), 0);
    for (int64_t row = 0; row < length; ++row)
        if (static_cast<double>(draw(1000)) >= probability * 1000) result[row / 8] |= static_cast<uint8_t>(1u << (row % 8));
    return result;
}
void maybe_nulls(Source& source, double nulls) {
    if (nulls > 0) source.validity = bits(source.length, nulls);
}
// Values drawn from a pool of `distinct` patterns: few patterns give many ties.
// Integer pools include extremes; float pools NaN payloads, signed zeros,
// infinities and subnormals.
Source fixed(const std::string& format, int64_t length, double nulls, uint64_t distinct = 1000) {
    Source source{format, length, width_of(format)};
    std::vector<std::vector<uint8_t>> pool(std::max<uint64_t>(distinct, 1), std::vector<uint8_t>(source.width));
    for (auto& value : pool)
        for (auto& byte : value) byte = static_cast<uint8_t>(draw(256));
    if (format == "g" || format == "f") {
        const double specials[] = {std::nan(""), -0.0, 0.0, INFINITY, -INFINITY, 5e-324, -2.5, 3.0};
        for (size_t index = 0; index < pool.size(); ++index) {
            double value = index < 8 ? specials[index] : static_cast<double>(static_cast<int64_t>(draw(19)) - 9) / 4;
            if (format == "g") {
                uint64_t raw;
                std::memcpy(&raw, &value, 8);
                if (index == 0) raw = 0xfff8000000000001ull; // a NaN with a payload and sign
                std::memcpy(pool[index].data(), &raw, 8);
            } else {
                float narrow = static_cast<float>(value);
                std::memcpy(pool[index].data(), &narrow, 4);
            }
        }
    } else if (source.width <= 8 && format.size() == 1 && pool.size() > 3) {
        std::fill(pool[0].begin(), pool[0].end(), 0x00);
        std::fill(pool[1].begin(), pool[1].end(), 0xff);
        std::fill(pool[2].begin(), pool[2].end(), 0x7f);
        pool[2].back() = 0x7f;
    }
    source.values.resize(static_cast<size_t>(length) * source.width);
    for (int64_t row = 0; row < length; ++row) {
        const auto& value = pool[draw(pool.size())];
        std::memcpy(source.values.data() + row * source.width, value.data(), source.width);
    }
    maybe_nulls(source, nulls);
    return source;
}
Source boolean(int64_t length, double nulls) {
    Source source{"b", length};
    source.values = bits(length, 0.5);
    maybe_nulls(source, nulls);
    return source;
}
Source null_type(int64_t length) { return Source{"n", length}; }
Source binary_source(const std::string& format, int64_t length, double nulls, bool empty_only = false) {
    static const char* words[] = {
        "", "a", "ab", "b", "\xc3\xa9", "z", "zz",
        "0123456789abcdef0123456789abcdef_long_simd_segment_payload_xyz"};
    const bool large = format == "U" || format == "Z";
    Source source{format, length};
    if (large) source.offsets64.push_back(0);
    else source.offsets.push_back(0);
    for (int64_t row = 0; row < length; ++row) {
        if (!empty_only) {
            if (format == "z" || format == "Z") {
                const size_t n = draw(8) == 7 ? 73 : static_cast<size_t>(draw(7));
                for (size_t k = 0; k < n; ++k) source.data.push_back(static_cast<char>(draw(256)));
            } else {
                source.data += words[draw(8)];
            }
        }
        if (large) source.offsets64.push_back(static_cast<int64_t>(source.data.size()));
        else source.offsets.push_back(static_cast<int32_t>(source.data.size()));
    }
    maybe_nulls(source, nulls);
    return source;
}
Source strings(int64_t length, double nulls) {
    return binary_source("u", length, nulls);
}
Source list_source(const std::string& format, int64_t length, double nulls,
                   const std::function<Source(int64_t)>& make_child, uint64_t max_span = 4) {
    const bool large = format == "+L";
    Source source{format, length};
    if (large) source.offsets64.push_back(0);
    else source.offsets.push_back(0);
    int64_t total = 0;
    for (int64_t row = 0; row < length; ++row) {
        total += static_cast<int64_t>(draw(max_span + 1));
        if (large) source.offsets64.push_back(total);
        else source.offsets.push_back(static_cast<int32_t>(total));
    }
    source.children.push_back(make_child(total));
    maybe_nulls(source, nulls);
    return source;
}
Source fixed_list(int64_t list_size, int64_t length, double nulls, Source child) {
    Source source{"+w:" + std::to_string(list_size), length};
    source.children.push_back(std::move(child));
    maybe_nulls(source, nulls);
    return source;
}
Source structure(int64_t length, double nulls, std::vector<Source> children) {
    Source source{"+s", length};
    source.children = std::move(children);
    maybe_nulls(source, nulls);
    return source;
}
// Codes of `codes` format into a shared dictionary.
Source encoded(const std::string& codes, int64_t length, double nulls, std::shared_ptr<Source> dictionary) {
    Source source{codes, length, width_of(codes)};
    source.values.resize(static_cast<size_t>(length) * source.width);
    for (int64_t row = 0; row < length; ++row) {
        const uint64_t code = draw(static_cast<uint64_t>(dictionary->length));
        std::memcpy(source.values.data() + row * source.width, &code, source.width);
    }
    source.dictionary = std::move(dictionary);
    maybe_nulls(source, nulls);
    return source;
}

// Fixtures over rows [offset, offset + length): struct and list children keep
// their full extent; dictionaries are whole.
struct View {
    std::vector<std::unique_ptr<Fixture>> nodes;
    Fixture* add(const Source& source, int64_t offset, int64_t length) {
        const void* validity = source.validity.empty() ? nullptr : source.validity.data();
        const void* bytes = source.data.empty() ? nullptr : source.data.data();
        std::unique_ptr<Fixture> node;
        if (source.format == "n")
            node = std::make_unique<Fixture>("n", length, std::initializer_list<const void*>{}, length);
        else if (source.format == "+s" || source.format.starts_with("+w:"))
            node = std::make_unique<Fixture>(source.format.c_str(), length, std::initializer_list<const void*>{validity}, -1);
        else if (source.format == "u" || source.format == "z")
            node = std::make_unique<Fixture>(source.format.c_str(), length,
                                             std::initializer_list<const void*>{validity, source.offsets.data(), bytes}, -1);
        else if (source.format == "U" || source.format == "Z")
            node = std::make_unique<Fixture>(source.format.c_str(), length,
                                             std::initializer_list<const void*>{validity, source.offsets64.data(), bytes}, -1);
        else if (source.format == "+l")
            node = std::make_unique<Fixture>("+l", length,
                                             std::initializer_list<const void*>{validity, source.offsets.data()}, -1);
        else if (source.format == "+L")
            node = std::make_unique<Fixture>("+L", length,
                                             std::initializer_list<const void*>{validity, source.offsets64.data()}, -1);
        else
            node = std::make_unique<Fixture>(source.format.c_str(), length,
                                             std::initializer_list<const void*>{validity, source.values.data()}, -1);
        node->array.offset = offset;
        Fixture* result = node.get();
        nodes.push_back(std::move(node));
        std::vector<Fixture*> children;
        for (const auto& child : source.children) children.push_back(add(child, 0, child.length));
        for (auto* child : children) {
            result->child_schemas.push_back(&child->schema);
            result->child_arrays.push_back(&child->array);
        }
        if (!children.empty()) {
            result->schema.n_children = result->array.n_children = static_cast<int64_t>(children.size());
            result->schema.children = result->child_schemas.data();
            result->array.children = result->child_arrays.data();
        }
        if (source.dictionary) result->dictionary(*add(*source.dictionary, 0, source.dictionary->length));
        return result;
    }
};
ma_column* import_view(ma_context* ctx, const Source& source, int64_t offset, int64_t length) {
    View view;
    return import(ctx, *view.add(source, offset, length));
}
// A random chunking of a source's rows, empty chunks included.
struct Collection {
    std::vector<ma_column*> chunks;
    ma_chunked_column* handle = nullptr;
    Collection(ma_context* ctx, const Source& source, int pieces) {
        std::vector<int64_t> cuts{0, source.length};
        for (int cut = 1; cut < pieces; ++cut) cuts.push_back(static_cast<int64_t>(draw(static_cast<uint64_t>(source.length) + 1)));
        std::sort(cuts.begin(), cuts.end());
        for (size_t index = 0; index + 1 < cuts.size(); ++index)
            chunks.push_back(import_view(ctx, source, cuts[index], cuts[index + 1] - cuts[index]));
        ma_column* type = import_view(ctx, source, 0, 0);
        handle = chunked(ctx, type, pieces ? chunks : std::vector<ma_column*>{});
        ma_column_release(type);
    }
    ~Collection() {
        ma_chunked_release(handle);
        for (auto* chunk : chunks) ma_column_release(chunk);
    }
    Collection(const Collection&) = delete;
};

// ---- comparison ---------------------------------------------------------------

uint64_t bitmap(int64_t length) { return static_cast<uint64_t>(length + 7) / 8; }
void same_bytes(const void* left, const void* right, uint64_t bytes, const char* what = "buffer") {
    if (static_cast<bool>(left) != static_cast<bool>(right)) {
        std::fprintf(stderr, "[%s] %s present on one route only (CPU %p, GPU %p)\n", current.c_str(), what, left, right);
        CHECK(false);
    }
    if (!left || !bytes || !std::memcmp(left, right, static_cast<size_t>(bytes))) return;
    const auto* a = static_cast<const uint8_t*>(left);
    const auto* b = static_cast<const uint8_t*>(right);
    uint64_t byte = 0;
    while (a[byte] == b[byte]) ++byte;
    std::fprintf(stderr, "[%s] %s differs at byte %llu of %llu: CPU %02x GPU %02x\n", current.c_str(), what,
                 (unsigned long long)byte, (unsigned long long)bytes, a[byte], b[byte]);
    CHECK(false);
}
std::string metadata_of(const char* metadata) {
    if (!metadata) return "<absent>";
    int32_t pairs;
    std::memcpy(&pairs, metadata, 4);
    size_t offset = 4;
    for (int32_t pair = 0; pair < 2 * pairs; ++pair) {
        int32_t size;
        std::memcpy(&size, metadata + offset, 4);
        offset += 4 + static_cast<size_t>(size);
    }
    return std::string(metadata, offset);
}
void same_tree(const ArrowArray& a, const ArrowArray& b, const ArrowSchema& schema, const ArrowSchema& other) {
    CHECK(std::string_view(schema.format) == other.format && schema.flags == other.flags);
    CHECK(std::string_view(schema.name ? schema.name : "<none>") == (other.name ? other.name : "<none>"));
    CHECK(metadata_of(schema.metadata) == metadata_of(other.metadata));
    CHECK(a.length == b.length && a.null_count == b.null_count && a.offset == 0 && b.offset == 0);
    CHECK(a.n_buffers == b.n_buffers && a.n_children == b.n_children && schema.n_children == a.n_children);
    const std::string_view format = schema.format;
    std::fprintf(stderr, "%s", "");
    const std::string label = std::string(format) + " length " + std::to_string(a.length) + " nulls " +
                              std::to_string(a.null_count);
    if (a.n_buffers > 0) same_bytes(a.buffers[0], b.buffers[0], a.buffers[0] ? bitmap(a.length) : 0, (label + " validity").c_str());
    if (format == "b") same_bytes(a.buffers[1], b.buffers[1], bitmap(a.length), (label + " values").c_str());
    else if (format == "u" || format == "z") {
        same_bytes(a.buffers[1], b.buffers[1], static_cast<uint64_t>(a.length + 1) * 4, (label + " offsets").c_str());
        const int32_t end = at<int32_t>(a.buffers[1], a.length);
        same_bytes(a.buffers[2], b.buffers[2], static_cast<uint64_t>(end), (label + " data").c_str());
    } else if (format == "U" || format == "Z") {
        same_bytes(a.buffers[1], b.buffers[1], static_cast<uint64_t>(a.length + 1) * 8, (label + " offsets64").c_str());
        const int64_t end = at<int64_t>(a.buffers[1], a.length);
        same_bytes(a.buffers[2], b.buffers[2], static_cast<uint64_t>(end), (label + " data").c_str());
    } else if (format == "+l") {
        same_bytes(a.buffers[1], b.buffers[1], static_cast<uint64_t>(a.length + 1) * 4, (label + " list offsets").c_str());
    } else if (format == "+L") {
        same_bytes(a.buffers[1], b.buffers[1], static_cast<uint64_t>(a.length + 1) * 8, (label + " large_list offsets").c_str());
    } else if (const uint64_t width = width_of(format)) {
        same_bytes(a.buffers[1], b.buffers[1], static_cast<uint64_t>(a.length) * width, (label + " values").c_str());
    } else if (format.starts_with("w:")) {
        same_bytes(a.buffers[1], b.buffers[1], 0, (label + " values").c_str()); // zero width: absent on both
    }
    for (int64_t child = 0; child < a.n_children; ++child)
        same_tree(*a.children[child], *b.children[child], *schema.children[child], *other.children[child]);
    CHECK(static_cast<bool>(a.dictionary) == static_cast<bool>(b.dictionary));
    if (a.dictionary) {
        // The same retained dictionary, not merely an equal one; only a built
        // empty dictionary is each route's own.
        CHECK(a.dictionary->n_buffers == b.dictionary->n_buffers);
        if (a.dictionary->length)
            for (int64_t buffer = 0; buffer < a.dictionary->n_buffers; ++buffer)
                CHECK(a.dictionary->buffers[buffer] == b.dictionary->buffers[buffer]);
        same_tree(*a.dictionary, *b.dictionary, *schema.dictionary, *other.dictionary);
    }
}
void same_column(ma_column* left, ma_column* right) {
    const auto a = info(left), b = info(right);
    CHECK(a.length == b.length && a.null_count == b.null_count && a.copied_bytes == b.copied_bytes);
    CHECK(a.owned_capacity_bytes == b.owned_capacity_bytes && a.normalized_empty_arrays == b.normalized_empty_arrays);
    Export x, y;
    CHECK(ma_column_export(left, &x.array, &x.schema) == MA_OK && ma_column_export(right, &y.array, &y.schema) == MA_OK);
    same_tree(x.array, y.array, x.schema, y.schema);
}
ma_chunked_info chunk_info(ma_chunked_column* collection) {
    ma_chunked_info result{};
    result.struct_size = sizeof(result);
    result.abi_version = MA_ARROW_ABI_VERSION;
    CHECK(ma_chunked_get_info(collection, &result) == MA_OK);
    return result;
}
void same_chunked(ma_chunked_column* left, ma_chunked_column* right) {
    const auto a = chunk_info(left), b = chunk_info(right);
    CHECK(a.length == b.length && a.num_chunks == b.num_chunks);
    for (int64_t index = 0; index < a.num_chunks; ++index) {
        ma_column *x = nullptr, *y = nullptr;
        CHECK(ma_chunked_get_chunk(left, index, &x) == MA_OK && ma_chunked_get_chunk(right, index, &y) == MA_OK);
        same_column(x, y);
        ma_column_release(x);
        ma_column_release(y);
    }
}
void same_table(ma_table* left, ma_table* right) {
    ma_table_info a{}, b{};
    a.struct_size = b.struct_size = sizeof(a);
    a.abi_version = b.abi_version = MA_ARROW_ABI_VERSION;
    CHECK(ma_table_get_info(left, &a) == MA_OK && ma_table_get_info(right, &b) == MA_OK);
    CHECK(a.num_rows == b.num_rows && a.num_columns == b.num_columns && a.num_ranges == b.num_ranges);
    for (int64_t index = 0; index < a.num_columns; ++index) {
        ma_chunked_column *x = nullptr, *y = nullptr;
        CHECK(ma_table_get_column(left, index, &x) == MA_OK && ma_table_get_column(right, index, &y) == MA_OK);
        same_chunked(x, y);
        ma_chunked_release(x);
        ma_chunked_release(y);
    }
}
void release(ma_column* value) { ma_column_release(value); }
void release(ma_chunked_column* value) { ma_chunked_release(value); }
void release(ma_table* value) { ma_table_release(value); }
void same(ma_column* a, ma_column* b) { same_column(a, b); }
void same(ma_chunked_column* a, ma_chunked_column* b) { same_chunked(a, b); }
void same(ma_table* a, ma_table* b) { same_table(a, b); }

// CPU, then forced GPU: identical outcomes, one completed GPU operation per
// success, and no live storage or reservation left behind. Returns the status.
template<class T> ma_status both(ma_context* ctx, const std::function<ma_status(ma_execution, T**)>& run) {
    const auto start = memory(ctx);
    T* const sentinel = reinterpret_cast<T*>(uintptr_t{0x40});
    T* cpu = sentinel;
    const ma_status cpu_status = run(MA_EXECUTION_CPU, &cpu);
    const std::string cpu_message = cpu_status ? diagnostic(ctx) : "";
    const auto before = counters(ctx);
    T* gpu = sentinel;
    const ma_status gpu_status = run(MA_EXECUTION_GPU, &gpu);
    const std::string gpu_message = gpu_status ? diagnostic(ctx) : "";
    const auto after = counters(ctx);
    if (cpu_status != gpu_status || cpu_message != gpu_message) {
        std::fprintf(stderr, "CPU %d '%s' / GPU %d '%s'\n", cpu_status, cpu_message.c_str(), gpu_status,
                     gpu_message.c_str());
        CHECK(false);
    }
    CHECK(after.gpu_operations == before.gpu_operations + (gpu_status == MA_OK ? 1 : 0));
    if (cpu_status == MA_OK) {
        same(cpu, gpu);
        release(cpu);
        release(gpu);
    } else {
        CHECK(cpu == sentinel && gpu == sentinel);
    }
    const auto end = memory(ctx);
    CHECK(end.owned_bytes == start.owned_bytes && end.reserved_bytes == 0 && end.allocation_count == start.allocation_count);
    ++comparisons;
    return cpu_status;
}
// The CPU route succeeds; forced GPU fails before any GPU work.
template<class T> void gpu_refuses(ma_context* ctx, const std::function<ma_status(ma_execution, T**)>& run,
                                   ma_status status, const char* message) {
    T* result = nullptr;
    CHECK(run(MA_EXECUTION_CPU, &result) == MA_OK);
    release(result);
    const auto before = counters(ctx);
    T* const sentinel = reinterpret_cast<T*>(uintptr_t{0x40});
    T* gpu = sentinel;
    CHECK(run(MA_EXECUTION_GPU, &gpu) == status && gpu == sentinel);
    const std::string text = diagnostic(ctx);
    if (text != message) {
        std::fprintf(stderr, "GPU '%s', expected '%s'\n", text.c_str(), message);
        CHECK(false);
    }
    const auto after = counters(ctx);
    CHECK(after.gpu_operations == before.gpu_operations && after.gpu_command_buffers == before.gpu_command_buffers);
}

// ---- cases --------------------------------------------------------------------

// Every selectable layout, alone and nested, with and without nulls.
std::vector<Source> selectable_sources(int64_t length) {
    auto dictionary = std::make_shared<Source>(strings(9, 0.2));
    std::vector<Source> result;
    for (const char* format : {"c", "C", "s", "S", "i", "I", "l", "L", "f", "g", "tdD", "tsu:", "d:20,4", "d:40,4,256",
                               "w:0", "w:3", "w:16"})
        result.push_back(fixed(format, length, draw(2) ? 0.2 : 0.0));
    result.push_back(boolean(length, 0.25));
    result.push_back(boolean(length, 0.0));
    result.push_back(null_type(length));
    result.push_back(encoded("c", length, 0.2, dictionary));
    result.push_back(encoded("i", length, 0.0, std::make_shared<Source>(fixed("l", 5, 0.2, 5))));
    result.push_back(structure(length, 0.3,
                               {fixed("i", length, 0.2), boolean(length, 0.1),
                                structure(length, 0.0, {fixed("l", length, 0.0), null_type(length)})}));
    // A dictionary under a struct: every chunk imports its own copy of it.
    result.push_back(structure(length, 0.2, {encoded("s", length, 0.1, dictionary), fixed("S", length, 0.0)}));
    result.push_back(binary_source("u", length, 0.2));
    result.push_back(binary_source("Z", length, 0.15));
    result.push_back(list_source("+l", length, 0.2, [](int64_t n) { return fixed("i", n, 0.15); }));
    result.push_back(structure(
        length, 0.2,
        {binary_source("U", length, 0.1),
         list_source("+L", length, 0.15, [](int64_t n) { return fixed("s", n, 0.1); })}));
    return result;
}

void take_routes(ma_context* ctx) {
    for (const int64_t length : {int64_t{0}, int64_t{1}, int64_t{37}, int64_t{2000}}) {
        for (auto& source : selectable_sources(length)) {
            Collection values(ctx, source, 1 + static_cast<int>(draw(4)));
            for (const char* index_format : {"c", "C", "s", "S", "i", "I", "l", "L"}) {
                const bool small = std::string_view(index_format) == "c" || std::string_view(index_format) == "C";
                const int64_t bound = small ? std::min<int64_t>(length, 100) : length;
                Source indices{index_format, static_cast<int64_t>(draw(300)), width_of(index_format)};
                indices.values.resize(static_cast<size_t>(indices.length) * indices.width);
                for (int64_t row = 0; row < indices.length; ++row) {
                    const uint64_t index = draw(static_cast<uint64_t>(std::max<int64_t>(bound, 1)));
                    std::memcpy(indices.values.data() + row * indices.width, &index, indices.width);
                }
                maybe_nulls(indices, draw(2) ? 0.2 : 0.0);
                if (!length) indices.validity = bits(indices.length, 1.0); // every index null
                Collection selection(ctx, indices, 1 + static_cast<int>(draw(3)));
                ma_column* single = import_view(ctx, indices, 0, indices.length);
                ma_column* flat = values.chunks.size() == 1 ? values.chunks[0] : nullptr;
                current = "take " + source.format + " rows " + std::to_string(length) + " chunks " +
                          std::to_string(values.chunks.size()) + " indices " + index_format + " x" +
                          std::to_string(indices.length) + " in " + std::to_string(selection.chunks.size());
                if (flat)
                    both<ma_column>(ctx, [&](ma_execution mode, ma_column** out) {
                        return ma_column_take(ctx, flat, single, mode, out);
                    });
                both<ma_chunked_column>(ctx, [&](ma_execution mode, ma_chunked_column** out) {
                    return ma_chunked_take(ctx, values.handle, selection.handle, mode, out);
                });
                ma_column_release(single);
            }
        }
    }
}

void filter_routes(ma_context* ctx) {
    for (const int64_t length : {int64_t{0}, int64_t{1}, int64_t{37}, int64_t{3000}, int64_t{20000}}) {
        for (auto& source : selectable_sources(length)) {
            Collection values(ctx, source, 1 + static_cast<int>(draw(4)));
            current = "filter " + source.format + " rows " + std::to_string(length) + " chunks " +
                      std::to_string(values.chunks.size());
            for (const double nulls : {0.0, 0.3}) {
                Source mask = boolean(length, nulls);
                Collection selection(ctx, mask, 1 + static_cast<int>(draw(4))); // chunking differs from the values
                for (const uint32_t mode : {uint32_t{MA_NULL_SELECTION_DROP}, uint32_t{MA_NULL_SELECTION_EMIT_NULL}}) {
                    if (values.chunks.size() == 1) {
                        ma_column* flat_mask = import_view(ctx, mask, 0, length);
                        both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
                            return ma_column_filter(ctx, values.chunks[0], flat_mask, mode, run, out);
                        });
                        ma_column_release(flat_mask);
                    }
                    both<ma_chunked_column>(ctx, [&](ma_execution run, ma_chunked_column** out) {
                        return ma_chunked_filter(ctx, values.handle, selection.handle, mode, run, out);
                    });
                }
            }
            both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
                return ma_chunked_combine(ctx, values.handle, run, out);
            });
        }
    }
}

// Single-chunk packed masks: both selection modes, dirty tails, every side of
// 32-row words and of the 1024-word scan tile. Inputs are offset slices so
// import must normalize their bits before the GPU reads them.
void packed_filter_boundaries(ma_context* ctx) {
    for (const int64_t length : {int64_t{1}, int64_t{7}, int64_t{8}, int64_t{9}, int64_t{31}, int64_t{32},
                                 int64_t{33}, int64_t{63}, int64_t{64}, int64_t{65}, int64_t{1023},
                                 int64_t{1024}, int64_t{1025}, int64_t{32767}, int64_t{32768}, int64_t{32769}}) {
        Source source = fixed("l", length + 3, 0.15);
        ma_column* values = import_view(ctx, source, 3, length);
        for (int pattern = 0; pattern < 4; ++pattern) {
            Source mask = boolean(length + 3, 0.0);
            if (pattern == 0 || pattern == 1)
                std::fill(mask.values.begin(), mask.values.end(), pattern == 0 ? 0 : 0xff);
            else {
                mask.validity = bits(mask.length, pattern == 2 ? 0.3 : 1.0);
                if (pattern == 3) std::fill(mask.validity.begin(), mask.validity.end(), 0);
            }
            ma_column* chosen = import_view(ctx, mask, 3, length);
            current = "packed filter rows " + std::to_string(length) + " pattern " + std::to_string(pattern);
            for (const uint32_t mode : {uint32_t{MA_NULL_SELECTION_DROP}, uint32_t{MA_NULL_SELECTION_EMIT_NULL}})
                both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
                    return ma_column_filter(ctx, values, chosen, mode, run, out);
                });
            ma_column_release(chosen);
        }
        ma_column_release(values);
    }
    // The table route shares one packed mask across differently typed columns.
    const int64_t length = 32769;
    Source a = fixed("l", length, 0.1), b = boolean(length, 0.2), mask = boolean(length, 0.25);
    Collection first(ctx, a, 1), second(ctx, b, 1), chosen(ctx, mask, 1);
    std::vector<ma_chunked_column*> columns{first.handle, second.handle};
    RootSchema root(columns);
    ma_table* table = nullptr;
    CHECK(ma_table_create(ctx, &root.root, columns.data(), columns.size(), length, &table) == MA_OK);
    current = "packed single-chunk table";
    for (const uint32_t mode : {uint32_t{MA_NULL_SELECTION_DROP}, uint32_t{MA_NULL_SELECTION_EMIT_NULL}})
        both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
            return ma_table_filter(ctx, table, chosen.handle, mode, run, out);
        });
    ma_table_release(table);
}

// This budget admits the packed scratch but not two eight-byte-per-row
// arrays, so it also proves the single-chunk route uses the compact path.
void packed_filter_bounded_scratch() {
    auto* ctx = gpu_context(MA_BUFFER_METAL, 6ull << 20);
    const int64_t length = 262144;
    Source source = fixed("l", length, 0.0);
    Source mask = boolean(length, 0.0);
    ma_column* values = import_view(ctx, source, 0, length);
    ma_column* chosen = import_view(ctx, mask, 0, length);
    int64_t selected = 0;
    for (int64_t row = 0; row < length; ++row)
        selected += (mask.values[row / 8] >> (row % 8)) & 1;
    const auto before = memory(ctx);
    ma_column* result = nullptr;
    current = "packed filter bounded scratch";
    CHECK(ma_column_filter(ctx, values, chosen, MA_NULL_SELECTION_DROP, MA_EXECUTION_GPU, &result) == MA_OK);
    CHECK(info(result).length == selected);
    ma_column_release(result);
    const auto after = memory(ctx);
    CHECK(after.owned_bytes == before.owned_bytes && after.reserved_bytes == 0 &&
          after.allocation_count == before.allocation_count);
    ma_column_release(chosen);
    ma_column_release(values);
    ma_context_release(ctx);
}

// With no selected rows on a nullable column, this budget fits the packed
// route and source validity bitmap, but not both additional fused null-count
// scratch buffers. The operation must retry the three-batch route.
void fused_filter_budget_fallback() {
    const auto page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    const int64_t length = 262144;
    const auto capacity = [page](uint64_t bytes) { return (bytes + 64 + page - 1) / page * page; };
    const uint64_t words = (static_cast<uint64_t>(length) + 31) / 32;
    const uint64_t tiles = (words + 1023) / 1024;
    // Inputs (including source validity), two chunk tables, counts, words,
    // positions, scan sums/flag, and the minimum global-index allocation.
    const uint64_t budget = capacity(length * 8) + 2 * capacity((length + 7) / 8) + 2 * capacity(48) +
        capacity(words * 8) + capacity(words * 4) + capacity((words + 1) * 8) +
        capacity((tiles + 1) * 8) + capacity(4) + capacity(8);
    auto* ctx = gpu_context(MA_BUFFER_METAL, budget);
    Source source = fixed("l", length, 0.1);
    Source mask = boolean(length, 0.0);
    std::fill(mask.values.begin(), mask.values.end(), 0);
    ma_column* values = import_view(ctx, source, 0, length);
    ma_column* chosen = import_view(ctx, mask, 0, length);
    const auto before_memory = memory(ctx);
    const auto before = counters(ctx);
    ma_column* result = nullptr;
    current = "fused filter budget fallback";
    CHECK(ma_column_filter(ctx, values, chosen, MA_NULL_SELECTION_DROP, MA_EXECUTION_GPU, &result) == MA_OK);
    CHECK(info(result).length == 0);
    CHECK(counters(ctx).gpu_command_buffers - before.gpu_command_buffers == 3);
    ma_column_release(result);
    const auto after_memory = memory(ctx);
    CHECK(after_memory.owned_bytes == before_memory.owned_bytes && after_memory.reserved_bytes == 0 &&
          after_memory.allocation_count == before_memory.allocation_count);
    ma_column_release(chosen);
    ma_column_release(values);
    ma_context_release(ctx);
}

// Filtering valid columns under DROP skips fused_columns and fused_null_counts
// completely, succeeding in 2 command buffers under a zero-slack budget.
void fused_filter_valid_skips_null_scratch() {
    const auto page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    const int64_t length = 262144;
    const auto capacity = [page](uint64_t bytes) { return (bytes + 64 + page - 1) / page * page; };
    const uint64_t words = (static_cast<uint64_t>(length) + 31) / 32;
    const uint64_t tiles = (words + 1023) / 1024;
    const uint64_t base_budget = capacity(length * 8) + capacity((length + 7) / 8) + 2 * capacity(48) +
        capacity(words * 8) + capacity(words * 4) + capacity((words + 1) * 8) +
        capacity((tiles + 1) * 8) + capacity(4);
    for (const int64_t selected_rows : {int64_t{0}, int64_t{1}}) {
        const uint64_t budget = base_budget + (selected_rows ? capacity(8) : 0);
        auto* ctx = gpu_context(MA_BUFFER_METAL, budget);
        Source source = fixed("l", length, 0.0);
        Source mask = boolean(length, 0.0);
        std::fill(mask.values.begin(), mask.values.end(), 0);
        if (selected_rows) mask.values[0] = 1u;
        ma_column* values = import_view(ctx, source, 0, length);
        ma_column* chosen = import_view(ctx, mask, 0, length);
        const auto before_memory = memory(ctx);
        const auto before = counters(ctx);
        ma_column* result = nullptr;
        current = "fused filter valid skips null scratch selected " + std::to_string(selected_rows);
        CHECK(ma_column_filter(ctx, values, chosen, MA_NULL_SELECTION_DROP, MA_EXECUTION_GPU, &result) == MA_OK);
        CHECK(info(result).length == selected_rows && info(result).null_count == 0);
        CHECK(counters(ctx).gpu_command_buffers - before.gpu_command_buffers == 2);
        ma_column_release(result);
        const auto after_memory = memory(ctx);
        CHECK(after_memory.owned_bytes == before_memory.owned_bytes && after_memory.reserved_bytes == 0 &&
              after_memory.allocation_count == before_memory.allocation_count);
        ma_column_release(chosen);
        ma_column_release(values);
        ma_context_release(ctx);
    }
}

// Sweep admission boundaries for both null-mask policies. A failed output
// allocation must leave the caller's pointer untouched and release scratch;
// successful results still match the CPU route byte for byte.
void fused_filter_budget_sweep() {
    const int64_t length = 65537;
    Source source = fixed("l", length, 0.2), mask = boolean(length, 0.2);
    auto* reference_ctx = gpu_context();
    ma_column* reference_values = import_view(reference_ctx, source, 0, length);
    ma_column* reference_mask = import_view(reference_ctx, mask, 0, length);
    const uint64_t inputs = memory(reference_ctx).total_bytes;
    const auto page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    for (const uint32_t mode : {uint32_t{MA_NULL_SELECTION_DROP}, uint32_t{MA_NULL_SELECTION_EMIT_NULL}}) {
        ma_column* expected = nullptr;
        CHECK(ma_column_filter(reference_ctx, reference_values, reference_mask, mode, MA_EXECUTION_CPU, &expected) == MA_OK);
        bool saw_oom = false, saw_success = false;
        for (uint64_t pages = 0; pages <= 64; ++pages) {
            auto* ctx = gpu_context(MA_BUFFER_METAL, inputs + pages * page);
            ma_column* values = import_view(ctx, source, 0, length);
            ma_column* chosen = import_view(ctx, mask, 0, length);
            const auto before = memory(ctx);
            auto* const sentinel = reinterpret_cast<ma_column*>(uintptr_t{0x40});
            ma_column* result = sentinel;
            const auto status = ma_column_filter(ctx, values, chosen, mode, MA_EXECUTION_GPU, &result);
            if (status == MA_EOOM) {
                CHECK(!saw_success && result == sentinel);
                saw_oom = true;
            } else {
                CHECK(status == MA_OK && result != sentinel);
                same_column(expected, result);
                ma_column_release(result);
                saw_success = true;
            }
            const auto after = memory(ctx);
            CHECK(after.owned_bytes == before.owned_bytes && after.reserved_bytes == 0 &&
                  after.allocation_count == before.allocation_count);
            ma_column_release(chosen);
            ma_column_release(values);
            ma_context_release(ctx);
        }
        CHECK(saw_oom && saw_success);
        ma_column_release(expected);
    }
    ma_column_release(reference_mask);
    ma_column_release(reference_values);
    ma_context_release(reference_ctx);
}

// Sparse selections make many input words contribute to a single output
// validity word. Repeat both null-mask modes with sliced input and mixed
// nulls, including a two-row output whose bitmap occupies only one byte.
void direct_filter_validity_contention(ma_context* ctx) {
    for (const int64_t length : {int64_t{33}, int64_t{1025}, int64_t{32769}}) {
        Source source = fixed("l", length + 3, 0.0), mask = boolean(length + 3, 0.0);
        source.validity.assign(static_cast<size_t>((length + 10) / 8), 0xff);
        mask.validity.assign(source.validity.size(), 0xff);
        std::fill(mask.values.begin(), mask.values.end(), 0);
        for (int64_t row = 0; row < length; row += 32) {
            const auto physical = row + 3;
            const auto bit = static_cast<uint8_t>(1u << (physical % 8));
            mask.values[physical / 8] |= bit;
            if ((row / 32) % 3 == 0) source.validity[physical / 8] &= static_cast<uint8_t>(~bit);
            if ((row / 32) % 5 == 0) mask.validity[physical / 8] &= static_cast<uint8_t>(~bit);
        }
        ma_column* values = import_view(ctx, source, 3, length);
        ma_column* chosen = import_view(ctx, mask, 3, length);
        current = "direct scatter sparse validity rows " + std::to_string(length);
        for (int repetition = 0; repetition < 3; ++repetition)
            for (const uint32_t mode : {uint32_t{MA_NULL_SELECTION_DROP}, uint32_t{MA_NULL_SELECTION_EMIT_NULL}})
                CHECK(both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
                    return ma_column_filter(ctx, values, chosen, mode, run, out);
                }) == MA_OK);
        ma_column_release(chosen);
        ma_column_release(values);
    }
}

// The direct route fits this budget without a per-selected-row positions
// buffer; the earlier two-batch compaction route cannot fit the same inputs.
void direct_filter_bounded_scratch() {
    auto* ctx = gpu_context(MA_BUFFER_METAL, 7ull << 19);
    const int64_t length = 262144;
    Source source = fixed("l", length, 0.0), mask = boolean(length, 0.0);
    std::fill(mask.values.begin(), mask.values.end(), 0x55);
    ma_column* values = import_view(ctx, source, 0, length);
    ma_column* chosen = import_view(ctx, mask, 0, length);
    const auto before = counters(ctx);
    const auto before_memory = memory(ctx);
    ma_column* result = nullptr;
    current = "direct scatter bounded scratch";
    CHECK(ma_column_filter(ctx, values, chosen, MA_NULL_SELECTION_DROP, MA_EXECUTION_GPU, &result) == MA_OK);
    CHECK(info(result).length == length / 2);
    CHECK(counters(ctx).gpu_command_buffers - before.gpu_command_buffers == 2);
    Export output;
    CHECK(ma_column_export(result, &output.array, &output.schema) == MA_OK);
    CHECK(at<int64_t>(output.array.buffers[1], 0) == at<int64_t>(source.values.data(), 0));
    CHECK(at<int64_t>(output.array.buffers[1], length / 2 - 1) == at<int64_t>(source.values.data(), length - 2));
    output.array.release(&output.array);
    ma_column_release(result);
    const auto after_memory = memory(ctx);
    CHECK(after_memory.owned_bytes == before_memory.owned_bytes && after_memory.reserved_bytes == 0 &&
          after_memory.allocation_count == before_memory.allocation_count);
    ma_column_release(chosen);
    ma_column_release(values);
    ma_context_release(ctx);
}

void direct_filter_four_widths(ma_context* ctx) {
    const std::array<std::array<const char*, 4>, 3> layouts{{
        {{"c", "s", "i", "l"}}, {{"C", "S", "I", "L"}}, {{"w:16", "d:20,4", "f", "g"}}
    }};
    for (const int64_t length : {int64_t{33}, int64_t{8193}, int64_t{32769}}) {
        for (const auto& formats : layouts) {
            std::vector<std::unique_ptr<Collection>> storage;
            std::vector<ma_chunked_column*> columns;
            for (size_t column = 0; column < formats.size(); ++column) {
                Source source = fixed(formats[column], length, column == 0 ? 0.0 : 0.2 * column);
                storage.push_back(std::make_unique<Collection>(ctx, source, 1));
                columns.push_back(storage.back()->handle);
            }
            RootSchema root(columns);
            ma_table* table = nullptr;
            CHECK(ma_table_create(ctx, &root.root, columns.data(), columns.size(), length, &table) == MA_OK);
            Source mask = boolean(length, 0.25);
            Collection chosen(ctx, mask, 1);
            current = "direct four-column scatter rows " + std::to_string(length) + " first " + formats[0];
            for (const uint32_t mode : {uint32_t{MA_NULL_SELECTION_DROP}, uint32_t{MA_NULL_SELECTION_EMIT_NULL}})
                CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
                    return ma_table_filter(ctx, table, chosen.handle, mode, run, out);
                }) == MA_OK);
            ma_table_release(table);
        }
    }
}

// Four output columns fit, but the optional shared-rank descriptor does not.
// The route must use four independent scatters without adding a command buffer.
void direct_filter_four_budget_fallback() {
    const auto page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    const auto capacity = [page](uint64_t bytes) { return (bytes + 64 + page - 1) / page * page; };
    const uint64_t length = 65536, words = (length + 31) / 32, tiles = (words + 1023) / 1024;
    const uint64_t budget = 4 * capacity(length * 4) + capacity((length + 7) / 8) + 5 * capacity(48) +
        capacity(words * 8) + capacity(words * 4) + capacity((words + 1) * 8) +
        capacity((tiles + 1) * 8) + capacity(4) + 4 * capacity((length / 2) * 4);
    auto* ctx = gpu_context(MA_BUFFER_METAL, budget);
    {
        std::vector<std::unique_ptr<Collection>> storage;
        std::vector<ma_chunked_column*> columns;
        for (int index = 0; index < 4; ++index) {
            Source source = fixed("i", length, 0.0);
            storage.push_back(std::make_unique<Collection>(ctx, source, 1));
            columns.push_back(storage.back()->handle);
        }
        RootSchema root(columns);
        ma_table* table = nullptr;
        CHECK(ma_table_create(ctx, &root.root, columns.data(), columns.size(), length, &table) == MA_OK);
        Source mask = boolean(length, 0.0);
        std::fill(mask.values.begin(), mask.values.end(), 0x55);
        Collection chosen(ctx, mask, 1);
        const auto before_memory = memory(ctx);
        const auto before = counters(ctx);
        ma_table* result = nullptr;
        current = "direct four-column descriptor budget fallback";
        CHECK(ma_table_filter(ctx, table, chosen.handle, MA_NULL_SELECTION_DROP, MA_EXECUTION_GPU, &result) == MA_OK);
        const auto after = counters(ctx);
        CHECK(after.gpu_command_buffers - before.gpu_command_buffers == 2);
        CHECK(after.gpu_dispatches - before.gpu_dispatches == 8); // four scatters, not one fused scatter
        ma_table_info details{};
        details.struct_size = sizeof(details);
        details.abi_version = MA_ARROW_ABI_VERSION;
        CHECK(ma_table_get_info(result, &details) == MA_OK && details.num_rows == static_cast<int64_t>(length / 2));
        ma_table_release(result);
        const auto after_memory = memory(ctx);
        CHECK(after_memory.owned_bytes == before_memory.owned_bytes && after_memory.reserved_bytes == 0 &&
              after_memory.allocation_count == before_memory.allocation_count);
        ma_table_release(table);
    }
    ma_context_release(ctx);
}

// Fixed-width single-chunk tables use two batches for any column count.
// Non-fixed layouts keep the established three-batch path.
void fused_filter_columns(ma_context* ctx) {
    for (const int64_t length : {int64_t{1}, int64_t{31}, int64_t{32}, int64_t{33},
                                 int64_t{8191}, int64_t{8192}, int64_t{8193}, int64_t{32769}}) {
        for (int num_columns = 1; num_columns <= 5; ++num_columns) {
            const char* formats[] = {"l", "i", "g", "f", "L"};
            const double null_rates[] = {0.0, 0.15, 0.5, 1.0, 0.2};
            std::vector<std::unique_ptr<Collection>> storage;
            std::vector<ma_chunked_column*> columns;
            for (int column = 0; column < num_columns; ++column) {
                Source source = fixed(formats[column], length, null_rates[column]);
                storage.push_back(std::make_unique<Collection>(ctx, source, 1));
                columns.push_back(storage.back()->handle);
            }
            RootSchema root(columns);
            ma_table* table = nullptr;
            CHECK(ma_table_create(ctx, &root.root, columns.data(), columns.size(), length, &table) == MA_OK);
            for (int pattern = 0; pattern < 3; ++pattern) {
                Source mask = boolean(length, pattern == 0 ? 0.0 : pattern == 1 ? 0.25 : 1.0);
                Collection chosen(ctx, mask, 1);
                current = "fused filter rows " + std::to_string(length) + " columns " +
                          std::to_string(num_columns) + " pattern " + std::to_string(pattern);
                for (const uint32_t mode : {uint32_t{MA_NULL_SELECTION_DROP}, uint32_t{MA_NULL_SELECTION_EMIT_NULL}}) {
                    const auto before = counters(ctx);
                    CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
                        return ma_table_filter(ctx, table, chosen.handle, mode, run, out);
                    }) == MA_OK);
                    const auto after = counters(ctx);
                    CHECK(after.gpu_command_buffers - before.gpu_command_buffers == 2u);
                }
            }
            ma_table_release(table);
        }
    }
    Source a = fixed("l", 65, 0.1), b = boolean(65, 0.2), mask = boolean(65, 0.1);
    Collection first(ctx, a, 1), second(ctx, b, 1), chosen(ctx, mask, 1);
    std::vector<ma_chunked_column*> columns{first.handle, second.handle};
    RootSchema root(columns);
    ma_table* table = nullptr;
    CHECK(ma_table_create(ctx, &root.root, columns.data(), columns.size(), 65, &table) == MA_OK);
    const auto before = counters(ctx);
    CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
        return ma_table_filter(ctx, table, chosen.handle, MA_NULL_SELECTION_DROP, run, out);
    }) == MA_OK);
    CHECK(counters(ctx).gpu_command_buffers - before.gpu_command_buffers == 3);
    ma_table_release(table);
}

// Compare the predicate kernel against an independently constructed Boolean
// mask, including output chunk boundaries, validity bytes and null payloads.
void predicate_filter_routes(ma_context* ctx) {
    struct Case {
        int64_t length;
        int columns;
        bool split_key;
        bool all_payloads_valid = false;
        int32_t threshold = -1;
    };
    for (const Case test : {Case{31, 2, false}, Case{32, 2, false}, Case{33, 2, false},
                            Case{8193, 4, false}, Case{32768, 4, false}, Case{32769, 4, false},
                            Case{97, 5, false}, Case{129, 2, true}, Case{0, 2, true},
                            Case{32771, 5, true, true}, Case{257, 5, true, true, 4},
                            Case{258, 5, true, true, -3}}) {
        const auto length = test.length;
        Source key = fixed("i", length + 3, 0.24);
        Source mask = boolean(length, 0);
        std::fill(mask.values.begin(), mask.values.end(), 0);
        for (int64_t row = 0; row < length; ++row) {
            const auto at = row + 3;
            const int32_t value = static_cast<int32_t>(row % 7) - 3;
            std::memcpy(key.values.data() + at * sizeof(value), &value, sizeof(value));
            if ((key.validity[at / 8] & (1u << (at % 8))) && value >= test.threshold)
                mask.values[row / 8] |= static_cast<uint8_t>(1u << (row % 8));
        }
        // Slice from bit 3. Force an empty interior chunk and boundaries at
        // logical rows 1, 9, 31 and 32, spanning words and bitmap bytes.
        std::vector<int64_t> cuts = {3, 3 + length};
        if (test.split_key)
            cuts = length ? std::vector<int64_t>{3, 4, 12, 12, 34, 35, 3 + length}
                          : std::vector<int64_t>{3, 3, 3};
        std::vector<ma_column*> chunks;
        for (size_t i = 1; i < cuts.size(); ++i)
            chunks.push_back(import_view(ctx, key, cuts[i - 1], cuts[i] - cuts[i - 1]));
        auto* key_column = chunked(ctx, chunks.front(), chunks);
        for (auto* part : chunks) ma_column_release(part);

        std::vector<std::unique_ptr<Collection>> payloads;
        std::vector<ma_chunked_column*> columns;
        const char* formats[] = {"g", "i", "s", "w:16", "C"};
        for (int col = 0; col < test.columns; ++col) {
            if (col == 1) columns.push_back(key_column);
            else {
                auto source = fixed(formats[col], length, test.all_payloads_valid ? 0 : 0.3);
                payloads.push_back(std::make_unique<Collection>(ctx, source, test.split_key ? 3 : 1));
                columns.push_back(payloads.back()->handle);
            }
        }
        Collection chosen(ctx, mask, 1);
        RootSchema root(columns);
        ma_table* table = nullptr;
        CHECK(ma_table_create(ctx, &root.root, columns.data(), columns.size(), length, &table) == MA_OK);
        current = "predicate filter rows " + std::to_string(length) + " cols " + std::to_string(test.columns);
        const ma_predicate_options predicate{sizeof(ma_predicate_options), MA_ARROW_ABI_VERSION,
                                            MA_COMPARE_GE, 0, static_cast<uint64_t>(test.threshold), {0, 0}};
        const auto before = counters(ctx);
        CHECK(both<ma_table>(ctx, [&](ma_execution route, ma_table** out) {
            if (route == MA_EXECUTION_CPU)
                return ma_table_filter(ctx, table, chosen.handle, MA_NULL_SELECTION_DROP, route, out);
            return ma_table_filter_where(ctx, table, 1, &predicate, route, out);
        }) == MA_OK);
        if (length) {
            const uint64_t expected = !test.split_key || test.all_payloads_valid ? 2 : 3;
            CHECK(counters(ctx).gpu_command_buffers - before.gpu_command_buffers == expected);
        }
        ma_table_release(table);
        ma_chunked_release(key_column);
    }
}

void predicate_filter_admission() {
    const int64_t length = 32769;
    const Source source = fixed("i", length, 0.1);
    const uint64_t page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    uint64_t input_bytes;
    auto* reference = gpu_context();
    {
        Collection column(reference, source, 1);
        input_bytes = memory(reference).owned_bytes;
    }
    ma_context_release(reference);
    bool failed = false, succeeded = false;
    for (uint64_t extra : {0u, 4u, 8u, 12u, 16u, 32u}) {
        auto* ctx = gpu_context(MA_BUFFER_METAL, input_bytes + extra * page);
        {
            Collection key(ctx, source, 1);
            std::vector<ma_chunked_column*> columns{key.handle};
            RootSchema root(columns);
            ma_table* table = nullptr;
            CHECK(ma_table_create(ctx, &root.root, columns.data(), 1, length, &table) == MA_OK);
            const auto before = memory(ctx);
            auto* const sentinel = reinterpret_cast<ma_table*>(uintptr_t{0x40});
            ma_table* result = sentinel;
            const ma_predicate_options predicate{sizeof(ma_predicate_options), MA_ARROW_ABI_VERSION,
                                                MA_COMPARE_GE, 0, 0, {0, 0}};
            const auto status = ma_table_filter_where(ctx, table, 0, &predicate, MA_EXECUTION_GPU, &result);
            if (status == MA_EOOM) {
                CHECK(result == sentinel);
                failed = true;
            } else {
                CHECK(status == MA_OK && result != sentinel);
                ma_table_release(result);
                succeeded = true;
            }
            const auto after = memory(ctx);
            CHECK(after.owned_bytes == before.owned_bytes && after.reserved_bytes == 0 &&
                  after.allocation_count == before.allocation_count);
            ma_table_release(table);
        }
        ma_context_release(ctx);
    }
    CHECK(failed && succeeded);
}

// Tables of independently chunked columns, sharing one selection.
void table_routes(ma_context* ctx) {
    for (const int64_t length : {int64_t{0}, int64_t{50}, int64_t{4000}}) {
        current = "table rows " + std::to_string(length);
        auto sources = selectable_sources(length);
        std::vector<std::unique_ptr<Collection>> columns;
        std::vector<ma_chunked_column*> handles;
        for (size_t index = 0; index < sources.size(); ++index) {
            if (index % 3 && index + 1 != sources.size()) continue; // every third layout, and the last
            columns.push_back(std::make_unique<Collection>(ctx, sources[index], 1 + static_cast<int>(draw(4))));
            handles.push_back(columns.back()->handle);
        }
        RootSchema root(handles);
        ma_table* table = nullptr;
        CHECK(ma_table_create(ctx, &root.root, handles.data(), static_cast<int64_t>(handles.size()), length, &table) == MA_OK);
        Source indices = fixed("l", 500, 0.1);
        for (int64_t row = 0; row < indices.length; ++row) {
            const int64_t index = static_cast<int64_t>(draw(static_cast<uint64_t>(std::max<int64_t>(length, 1))));
            std::memcpy(indices.values.data() + row * 8, &index, 8);
        }
        if (!length) indices.validity = bits(indices.length, 1.0);
        Collection selection(ctx, indices, 3);
        Source mask = boolean(length, 0.2);
        Collection chosen(ctx, mask, 2);
        both<ma_table>(ctx, [&](ma_execution run, ma_table** out) { return ma_table_take(ctx, table, selection.handle, run, out); });
        for (const uint32_t mode : {uint32_t{MA_NULL_SELECTION_DROP}, uint32_t{MA_NULL_SELECTION_EMIT_NULL}})
            both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
                return ma_table_filter(ctx, table, chosen.handle, mode, run, out);
            });
        both<ma_table>(ctx, [&](ma_execution run, ma_table** out) { return ma_table_combine(ctx, table, run, out); });
        ma_table_release(table);
    }
}

// Failures in either route report the same status and message, and the GPU
// reports whichever failure the CPU's sequential scan meets first.
void selection_failures(ma_context* ctx) {
    Source values = fixed("l", 100, 0.1);
    values.format = "l";
    Collection column(ctx, values, 2);
    for (int trial = 0; trial < 60; ++trial) {
        current = "take failures trial " + std::to_string(trial);
        Source indices = fixed(trial % 2 ? "i" : "L", 400, trial % 3 ? 0.1 : 0.0);
        for (int64_t row = 0; row < indices.length; ++row) {
            const uint64_t index = draw(100);
            std::memcpy(indices.values.data() + row * indices.width, &index, indices.width);
        }
        // Up to two failures at random rows: negative (signed only) or out of range.
        for (int fault = 0; fault < 2; ++fault) {
            const auto row = draw(static_cast<uint64_t>(indices.length));
            const int64_t bad = trial % 2 && draw(2) ? -1 - static_cast<int64_t>(draw(5)) : 100 + static_cast<int64_t>(draw(5));
            std::memcpy(indices.values.data() + row * indices.width, &bad, indices.width);
            if (!indices.validity.empty() && draw(2)) indices.validity[row / 8] |= static_cast<uint8_t>(1u << (row % 8));
        }
        Collection selection(ctx, indices, 1 + static_cast<int>(draw(3)));
        both<ma_chunked_column>(ctx, [&](ma_execution run, ma_chunked_column** out) {
            return ma_chunked_take(ctx, column.handle, selection.handle, run, out);
        });
    }
    // A null index into a root without nulls fails at its row, before later range failures.
    current = "null index into a non-nullable root";
    Source strict = fixed("l", 10, 0.0);
    View view;
    Fixture* root = view.add(strict, 0, 10);
    root->schema.flags = 0;
    ma_column* required = import(ctx, *root);
    Source indices = fixed("l", 6, 0.0);
    const int64_t picks[] = {1, 2, 3, 99, 4, 5};
    std::memcpy(indices.values.data(), picks, sizeof(picks));
    indices.validity = bits(6, 0.0);
    indices.validity[0] &= static_cast<uint8_t>(~(1u << 1)); // row 1 null, before the out-of-range row 3
    ma_column* nulled = import_view(ctx, indices, 0, 6);
    CHECK(both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
        return ma_column_take(ctx, required, nulled, run, out);
    }) == MA_EINVAL);
    // An emitted null selection into a root without nulls.
    current = "emitted null into a non-nullable root";
    Source mask = boolean(10, 0.3);
    mask.validity[0] &= static_cast<uint8_t>(~1u); // at least one null selection row
    ma_column* nullable_mask = import_view(ctx, mask, 0, 10);
    CHECK(both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
        return ma_column_filter(ctx, required, nullable_mask, MA_NULL_SELECTION_EMIT_NULL, run, out);
    }) == MA_EINVAL);
    for (auto* handle : {required, nulled, nullable_mask}) ma_column_release(handle);

    // Different dictionaries: a conflict only when one output draws on both.
    current = "dictionary conflicts";
    auto first = std::make_shared<Source>(strings(4, 0.0)), second = std::make_shared<Source>(strings(4, 0.0));
    second->data += "x";
    second->offsets.back() += 1;
    Source a = encoded("c", 20, 0.1, first), b = encoded("c", 20, 0.1, second);
    ma_column* chunks[] = {import_view(ctx, a, 0, 20), import_view(ctx, b, 0, 20)};
    ma_chunked_column* mixed = chunked(ctx, chunks[0], {chunks[0], chunks[1]});
    for (const auto& picks : {std::vector<int64_t>{0, 5, 19}, std::vector<int64_t>{20, 39}, std::vector<int64_t>{3, 25}}) {
        Source chosen = fixed("l", static_cast<int64_t>(picks.size()), 0.0);
        std::memcpy(chosen.values.data(), picks.data(), picks.size() * 8);
        Collection selection(ctx, chosen, 1);
        both<ma_chunked_column>(ctx, [&](ma_execution run, ma_chunked_column** out) {
            return ma_chunked_take(ctx, mixed, selection.handle, run, out);
        });
    }
    both<ma_column>(ctx, [&](ma_execution run, ma_column** out) { return ma_chunked_combine(ctx, mixed, run, out); });
    ma_chunked_release(mixed);
    for (auto* chunk : chunks) ma_column_release(chunk);
    // The same rule for a dictionary under a struct.
    Source outer_a = structure(20, 0.2, {encoded("c", 20, 0.1, first)}), outer_b = structure(20, 0.2, {encoded("c", 20, 0.1, second)});
    ma_column* nested[] = {import_view(ctx, outer_a, 0, 20), import_view(ctx, outer_b, 0, 20)};
    ma_chunked_column* nested_mixed = chunked(ctx, nested[0], {nested[0], nested[1]});
    for (const auto& picks : {std::vector<int64_t>{0, 5, 19}, std::vector<int64_t>{20, 39}, std::vector<int64_t>{3, 25}}) {
        Source chosen = fixed("l", static_cast<int64_t>(picks.size()), 0.0);
        std::memcpy(chosen.values.data(), picks.data(), picks.size() * 8);
        Collection selection(ctx, chosen, 1);
        both<ma_chunked_column>(ctx, [&](ma_execution run, ma_chunked_column** out) {
            return ma_chunked_take(ctx, nested_mixed, selection.handle, run, out);
        });
    }
    both<ma_column>(ctx, [&](ma_execution run, ma_column** out) { return ma_chunked_combine(ctx, nested_mixed, run, out); });
    ma_chunked_release(nested_mixed);
    for (auto* chunk : nested) ma_column_release(chunk);

    // Zero-chunk collections: outputs build their own empty dictionaries.
    current = "zero chunks";
    Source none = encoded("i", 0, 0.0, first), no_rows = fixed("l", 0, 0.0);
    Collection empty_values(ctx, none, 0), empty_selection(ctx, boolean(0, 0.0), 0);
    Source null_picks = fixed("l", 3, 0.0);
    null_picks.validity = bits(3, 1.0); // every index null
    Collection all_null(ctx, null_picks, 2);
    both<ma_chunked_column>(ctx, [&](ma_execution run, ma_chunked_column** out) {
        return ma_chunked_take(ctx, empty_values.handle, all_null.handle, run, out);
    });
    for (const uint32_t mode : {uint32_t{MA_NULL_SELECTION_DROP}, uint32_t{MA_NULL_SELECTION_EMIT_NULL}})
        both<ma_chunked_column>(ctx, [&](ma_execution run, ma_chunked_column** out) {
            return ma_chunked_filter(ctx, empty_values.handle, empty_selection.handle, mode, run, out);
        });
    both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
        return ma_chunked_combine(ctx, empty_values.handle, run, out);
    });

    // A table with a non-nullable column: a null index fails in either route.
    current = "table with a non-nullable column";
    Source dense = fixed("i", 12, 0.0), loose = fixed("g", 12, 0.3);
    View dense_view;
    Fixture* dense_root = dense_view.add(dense, 0, 12);
    dense_root->schema.flags = 0;
    ma_column* dense_column = import(ctx, *dense_root);
    Collection loose_column(ctx, loose, 2);
    std::vector<ma_chunked_column*> fields{chunked(ctx, dense_column, {dense_column}), loose_column.handle};
    RootSchema strict_root(fields);
    ma_table* strict_table = nullptr;
    CHECK(ma_table_create(ctx, &strict_root.root, fields.data(), 2, 12, &strict_table) == MA_OK);
    Source some_null = fixed("l", 4, 0.0);
    for (int64_t row = 0; row < 4; ++row) std::memcpy(some_null.values.data() + row * 8, &row, 8);
    some_null.validity = bits(4, 0.0);
    some_null.validity[0] &= static_cast<uint8_t>(~(1u << 2)); // row 2 null
    Collection nullable_picks(ctx, some_null, 2);
    CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
        return ma_table_take(ctx, strict_table, nullable_picks.handle, run, out);
    }) == MA_EINVAL);
    some_null.validity.clear();
    Collection dense_picks(ctx, some_null, 2);
    both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
        return ma_table_take(ctx, strict_table, dense_picks.handle, run, out);
    });
    ma_table_release(strict_table);
    ma_chunked_release(fields[0]);
    ma_column_release(dense_column);

    // Layouts without a GPU route; CPU storage has none at all.
    current = "refusals";
    Source flist = fixed_list(2, 30, 0.1, fixed("l", 60, 0.1));
    ma_column* fixed_lists = import_view(ctx, flist, 0, 30);
    Source order = fixed("l", 5, 0.0);
    for (int64_t row = 0; row < 5; ++row) std::memcpy(order.values.data() + row * 8, &row, 8);
    ma_column* take_order = import_view(ctx, order, 0, 5);
    gpu_refuses<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
        return ma_column_take(ctx, fixed_lists, take_order, run, out);
    }, MA_ENOTSUP, "GPU selection supports fixed-width, binary, Boolean, null, list and struct columns");
    ma_column_release(fixed_lists);
    ma_column_release(take_order);
    ma_context* cpu = gpu_context(MA_BUFFER_CPU);
    ma_column* plain = import_view(cpu, values, 0, 100);
    ma_column* cpu_order = import_view(cpu, order, 0, 5);
    gpu_refuses<ma_column>(cpu, [&](ma_execution run, ma_column** out) {
        return ma_column_take(cpu, plain, cpu_order, run, out);
    }, MA_ENOTSUP, "GPU execution requires a Metal-storage context");
    ma_column_release(plain);
    ma_column_release(cpu_order);
    ma_context_release(cpu);
}

void sort_routes(ma_context* ctx) {
    auto dictionary = std::make_shared<Source>(fixed("g", 12, 0.2, 12)); // NaN and null entries
    for (const int64_t length : {int64_t{0}, int64_t{1}, int64_t{300}, int64_t{5000}, int64_t{70000}}) {
        std::vector<Source> keys;
        for (const char* format : {"c", "C", "s", "S", "i", "I", "l", "L", "f", "g", "tdD", "tsu:", "d:20,4", "d:40,4,256"})
            keys.push_back(fixed(format, length, draw(2) ? 0.2 : 0.0, 1 + draw(40)));
        keys.push_back(boolean(length, 0.2));
        keys.push_back(null_type(length));
        keys.push_back(encoded("s", length, 0.15, dictionary));
        keys.push_back(encoded("c", length, 0.0, std::make_shared<Source>(strings(7, 0.0))));
        for (auto& key : keys) {
            Collection column(ctx, key, 1 + static_cast<int>(draw(4)));
            for (uint32_t order = 0; order < 2; ++order)
                for (uint32_t placement = 0; placement < 2; ++placement) {
                    current = "sort " + key.format + (key.dictionary ? " dictionary" : "") + " rows " +
                              std::to_string(length) + " chunks " + std::to_string(column.chunks.size()) +
                              " order " + std::to_string(order) + " placement " + std::to_string(placement) +
                              (key.validity.empty() ? " no nulls" : " nulls");
                    if (column.chunks.size() == 1)
                        both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
                            return ma_column_sort_indices(ctx, column.chunks[0], order, placement, run, out);
                        });
                    both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
                        return ma_chunked_sort_indices(ctx, column.handle, order, placement, run, out);
                    });
                }
        }
        // Multi-key tables: ties in early keys are broken by later ones.
        std::vector<std::unique_ptr<Collection>> columns;
        std::vector<ma_chunked_column*> handles;
        for (const size_t pick : {size_t{6}, size_t{0}, size_t{9}, size_t{14}, size_t{16}, size_t{12}}) {
            columns.push_back(std::make_unique<Collection>(ctx, keys[pick], 1 + static_cast<int>(draw(3))));
            handles.push_back(columns.back()->handle);
        }
        RootSchema root(handles);
        ma_table* table = nullptr;
        CHECK(ma_table_create(ctx, &root.root, handles.data(), static_cast<int64_t>(handles.size()), length, &table) == MA_OK);
        for (int trial = 0; trial < 4; ++trial) {
            std::vector<ma_sort_key> sort_keys;
            for (int64_t column = 0; column < static_cast<int64_t>(handles.size()); ++column)
                if (draw(3)) sort_keys.push_back({column, static_cast<uint32_t>(draw(2)), 0});
            if (sort_keys.empty()) sort_keys.push_back({0, 0, 0});
            std::shuffle(sort_keys.begin(), sort_keys.end(), rng);
            const auto placement = static_cast<uint32_t>(draw(2));
            both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
                return ma_table_sort_indices(ctx, table, sort_keys.data(), static_cast<int64_t>(sort_keys.size()),
                                             placement, run, out);
            });
        }
        ma_table_release(table);
    }
    // Chunks with different, overlapping dictionaries are ranked together;
    // each chunk's codes index its own dictionary's ranks.
    auto left = std::make_shared<Source>(fixed("g", 10, 0.2, 10)), right = std::make_shared<Source>(fixed("g", 7, 0.3, 7));
    Source a = encoded("s", 300, 0.1, left), b = encoded("s", 500, 0.1, right), c = encoded("s", 200, 0.0, left);
    ma_column* parts[] = {import_view(ctx, a, 0, 300), import_view(ctx, b, 0, 500), import_view(ctx, c, 0, 200)};
    ma_chunked_column* ranked = chunked(ctx, parts[0], {parts[0], parts[1], parts[2]});
    Collection ties(ctx, fixed("i", 1000, 0.1, 4), 2);
    std::vector<ma_chunked_column*> pair{ranked, ties.handle};
    RootSchema pair_root(pair);
    ma_table* pair_table = nullptr;
    CHECK(ma_table_create(ctx, &pair_root.root, pair.data(), 2, 1000, &pair_table) == MA_OK);
    for (uint32_t order = 0; order < 2; ++order)
        for (uint32_t placement = 0; placement < 2; ++placement) {
            current = "sort differing dictionaries order " + std::to_string(order) + " placement " + std::to_string(placement);
            both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
                return ma_chunked_sort_indices(ctx, ranked, order, placement, run, out);
            });
            for (const auto& keys : {std::vector<ma_sort_key>{{0, order, 0}, {1, 1 - order, 0}},
                                     std::vector<ma_sort_key>{{1, order, 0}, {0, order, 0}}})
                both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
                    return ma_table_sort_indices(ctx, pair_table, keys.data(), 2, placement, run, out);
                });
        }
    ma_table_release(pair_table);
    ma_chunked_release(ranked);
    for (auto* part : parts) ma_column_release(part);

    // Keys without a GPU route, fixed-size binaries included.
    current = "sort refusals";
    Source text = strings(20, 0.1);
    ma_column* words = import_view(ctx, text, 0, 20);
    Source pairs = fixed("w:2", 20, 0.1);
    ma_column* binary = import_view(ctx, pairs, 0, 20);
    for (ma_column* key : {words, binary})
        gpu_refuses<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
            return ma_column_sort_indices(ctx, key, 0, 0, run, out);
        }, MA_ENOTSUP, "GPU sort supports numeric, temporal, decimal, Boolean, dictionary and null keys");
    ma_column_release(words);
    ma_column_release(binary);
}

void invert_routes(ma_context* ctx) {
    for (const char* format : {"c", "C", "s", "S", "i", "I", "l", "L"}) {
        const uint64_t width = width_of(format);
        for (const int64_t length : {int64_t{0}, int64_t{1}, int64_t{100}, int64_t{127}, int64_t{5000}}) {
            if (width == 1 && length > 127) continue;
            std::vector<uint64_t> permutation(static_cast<size_t>(length));
            std::iota(permutation.begin(), permutation.end(), uint64_t{0});
            std::shuffle(permutation.begin(), permutation.end(), rng);
            for (const double nulls : {0.0, 0.2}) {
                current = std::string("invert ") + format + " rows " + std::to_string(length) + " nulls " +
                          std::to_string(nulls);
                Source indices{format, length, width};
                indices.values.resize(static_cast<size_t>(length) * width);
                for (int64_t row = 0; row < length; ++row)
                    std::memcpy(indices.values.data() + row * width, &permutation[static_cast<size_t>(row)], width);
                maybe_nulls(indices, nulls);
                Collection column(ctx, indices, 1 + static_cast<int>(draw(3)));
                both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
                    return ma_chunked_invert_permutation(ctx, column.handle, run, out);
                });
                if (column.chunks.size() == 1)
                    both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
                        return ma_column_invert_permutation(ctx, column.chunks[0], run, out);
                    });
            }
        }
    }
    // Negative, out-of-range and repeated entries in random orders; nulls skipped.
    for (int trial = 0; trial < 80; ++trial) {
        current = "invert failures trial " + std::to_string(trial);
        const int64_t length = 2 + static_cast<int64_t>(draw(300));
        const char* format = trial % 2 ? "i" : "L";
        std::vector<int64_t> values(static_cast<size_t>(length));
        std::iota(values.begin(), values.end(), int64_t{0});
        std::shuffle(values.begin(), values.end(), rng);
        if (trial % 4 != 1) values[draw(static_cast<uint64_t>(length))] = length + static_cast<int64_t>(draw(3));
        if (trial % 4 != 0) values[draw(static_cast<uint64_t>(length))] = values[draw(static_cast<uint64_t>(length))];
        if (trial % 2 && trial % 3 == 0) values[draw(static_cast<uint64_t>(length))] = -1;
        Source indices{format, length, width_of(format)};
        indices.values.resize(static_cast<size_t>(length) * indices.width);
        for (int64_t row = 0; row < length; ++row)
            std::memcpy(indices.values.data() + row * indices.width, &values[static_cast<size_t>(row)], indices.width);
        maybe_nulls(indices, trial % 5 ? 0.0 : 0.1);
        Collection column(ctx, indices, 1 + static_cast<int>(draw(3)));
        both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
            return ma_chunked_invert_permutation(ctx, column.handle, run, out);
        });
    }
    // An index type too narrow for the positions fails before any GPU work.
    current = "invert too narrow";
    Source wide = fixed("c", 200, 0.0);
    Collection narrow(ctx, wide, 1);
    CHECK(both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
        return ma_chunked_invert_permutation(ctx, narrow.handle, run, out);
    }) == MA_EOVERFLOW);
}

// After one call, repeating a column route allocates nothing new.
// Command buffers per successful forced-GPU route (ADR 0009 plans combine
// 2 -> 1, sort_indices to 2 and filter 3 -> 2; any other change is a
// regression).
void command_buffer_counts(ma_context* ctx) {
    current = "command buffers";
    const int64_t rows = 50000;
    Source nullable = fixed("l", rows, 0.1), dense = fixed("l", rows, 0.0);
    Collection values(ctx, nullable, 3), complete(ctx, dense, 3);
    Source indices = fixed("l", 40000, 0.05);
    for (int64_t row = 0; row < indices.length; ++row) {
        const int64_t index = static_cast<int64_t>(draw(static_cast<uint64_t>(rows)));
        std::memcpy(indices.values.data() + row * 8, &index, 8);
    }
    Collection selection(ctx, indices, 2);
    Source mask = boolean(rows, 0.02);
    Collection chosen(ctx, mask, 2);
    std::vector<uint64_t> permutation(static_cast<size_t>(rows));
    std::iota(permutation.begin(), permutation.end(), uint64_t{0});
    std::shuffle(permutation.begin(), permutation.end(), rng);
    Source order{"l", rows, 8};
    order.values.resize(static_cast<size_t>(rows) * 8);
    std::memcpy(order.values.data(), permutation.data(), order.values.size());
    Collection inverse(ctx, order, 2);
    const auto committed = [&](const std::function<ma_status()>& run) {
        const auto before = counters(ctx);
        CHECK(run() == MA_OK);
        const auto after = counters(ctx);
        CHECK(after.gpu_operations == before.gpu_operations + 1);
        return after.gpu_command_buffers - before.gpu_command_buffers;
    };
    ma_chunked_column* chunked = nullptr;
    ma_column* column = nullptr;
    // Index checks and null counts; gathers.
    CHECK(committed([&] { return ma_chunked_take(ctx, values.handle, selection.handle, MA_EXECUTION_GPU, &chunked); }) == 2);
    ma_chunked_release(chunked);
    // Flags and their scan; compaction and null counts; gathers.
    CHECK(committed([&] { return ma_chunked_filter(ctx, values.handle, chosen.handle, MA_NULL_SELECTION_DROP, MA_EXECUTION_GPU, &chunked); }) == 3);
    ma_chunked_release(chunked);
    // Host null-count sum; gathers.
    CHECK(committed([&] { return ma_chunked_combine(ctx, values.handle, MA_EXECUTION_GPU, &column); }) == 1);
    ma_column_release(column);
    // Record encode and digit histograms across all slices; active radix passes.
    CHECK(committed([&] { return ma_chunked_sort_indices(ctx, values.handle, 0, 0, MA_EXECUTION_GPU, &column); }) == 2);
    ma_column_release(column);
    CHECK(committed([&] { return ma_chunked_sort_indices(ctx, complete.handle, 0, 0, MA_EXECUTION_GPU, &column); }) == 2);
    ma_column_release(column);
    // Range and repeat checks; scatter.
    CHECK(committed([&] { return ma_chunked_invert_permutation(ctx, inverse.handle, MA_EXECUTION_GPU, &column); }) == 2);
    ma_column_release(column);
}

void scalar_filter_count(ma_context* ctx) {
    // Concatenating many small masks can produce more partial words than
    // packing the same number of logical rows. Empty chunks contribute zero.
    std::vector<uint8_t> truth(8193, 0xff), valid(8193, 0x55);
    Fixture odd("b", 7, {valid.data(), truth.data()}, -1);
    odd.array.offset = 1; // three valid true bits
    Fixture full("b", 65537, {nullptr, truth.data()}), empty("b", 0, {nullptr, nullptr});
    auto* tiny = import(ctx, odd);
    auto* block = import(ctx, full);
    auto* blank = import(ctx, empty);
    std::vector<ma_column*> parts(515, tiny);
    parts.insert(parts.end(), {blank, block, blank});
    auto* fragmented = chunked(ctx, tiny, parts);
    auto* all_empty = chunked(ctx, tiny, {blank, blank});
    for (auto* mask : {fragmented, all_empty}) {
        const uint64_t expected = mask == fragmented ? 515 * 3 + 65537 : 0;
        const auto before = counters(ctx);
        for (auto execution : {MA_EXECUTION_AUTO, MA_EXECUTION_GPU}) {
            uint64_t result = UINT64_MAX;
            CHECK(ma_chunked_filter_count(ctx, mask, execution, &result) == MA_OK && result == expected);
        }
        const auto after = counters(ctx);
        CHECK(after.gpu_operations == before.gpu_operations + 1);
        CHECK(after.gpu_command_buffers == before.gpu_command_buffers + (expected != 0));
        CHECK(after.gpu_dispatches == before.gpu_dispatches + (expected != 0));
    }
    ma_chunked_release(fragmented);
    ma_chunked_release(all_empty);
    for (auto* column : {tiny, block, blank}) ma_column_release(column);
}

void filter_count_budget() {
    const uint64_t page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    // One page of mask, then room for up to two more pages of scratch. A
    // per-row position array for an all-true mask would be much larger.
    std::vector<uint8_t> truth(page / 2, 0xff); // payload plus Arrow padding fits one page
    const auto rows = truth.size() * 8;
    for (uint64_t extra = 0; extra <= 2; ++extra) {
        auto* ctx = gpu_context(MA_BUFFER_METAL, page * (1 + extra));
        Fixture input("b", static_cast<int64_t>(rows), {nullptr, truth.data()});
        auto* column = import(ctx, input);
        auto* mask = chunked(ctx, column, {column});
        const auto before = memory(ctx);
        uint64_t count = UINT64_MAX;
        const auto status = ma_chunked_filter_count(ctx, mask, MA_EXECUTION_GPU, &count);
        if (extra == 0) CHECK(status == MA_EOOM);
        if (extra == 2) CHECK(status == MA_OK);
        CHECK((status == MA_EOOM && count == UINT64_MAX) || (status == MA_OK && count == rows));
        CHECK(same_accounting(before, memory(ctx)));
        ma_chunked_release(mask);
        ma_column_release(column);
        ma_context_release(ctx);
    }
}

void scalar_predicate_count(ma_context* ctx) {
    const int16_t slice_values[]{-99, -3, -2, -1, 0, 1};
    const uint8_t valid[]{0x2e}; // physical slots 1, 2, 3, 5
    const std::array<int16_t, 33> zeros{};
    const std::array<uint8_t, 5> no_valid{};
    Fixture slice("s", 5, {valid, slice_values}, -1);
    slice.array.offset = 1; // selected values are -1 and 1; 0 is null
    Fixture full("s", 33, {nullptr, zeros.data()});
    Fixture none("s", 33, {no_valid.data(), nullptr}, 33);
    Fixture empty("s", 0, {nullptr, nullptr});
    auto* tiny = import(ctx, slice);
    auto* block = import(ctx, full);
    auto* nulls = import(ctx, none);
    auto* blank = import(ctx, empty);
    const ma_predicate_options options{sizeof(options), MA_ARROW_ABI_VERSION, MA_COMPARE_GE, 0, UINT64_MAX, {0, 0}};
    const auto check = [&](const std::vector<ma_column*>& chunks, uint64_t expected, bool nonempty) {
        auto* key = chunked(ctx, tiny, chunks);
        uint64_t count = UINT64_MAX;
        const auto before = counters(ctx);
        CHECK(ma_chunked_count_where(ctx, key, &options, MA_EXECUTION_GPU, &count) == MA_OK && count == expected);
        const auto after = counters(ctx);
        CHECK(after.gpu_operations == before.gpu_operations + 1);
        CHECK(after.gpu_dispatches == before.gpu_dispatches + nonempty);
        CHECK(after.gpu_command_buffers == before.gpu_command_buffers + nonempty);
        ma_chunked_release(key);
    };
    std::vector<ma_column*> fragmented;
    for (int i = 0; i < 257; ++i) fragmented.insert(fragmented.end(), {blank, tiny, nulls, block});
    check(fragmented, 257 * (2 + 33), true);
    check({block}, 33, true);
    check({blank, nulls, blank}, 0, true);
    check({blank, blank}, 0, false);
    check({}, 0, false);
    for (auto* column : {tiny, block, nulls, blank}) ma_column_release(column);
}

void predicate_count_budget() {
    const uint64_t page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    // The int8 key plus its padding occupies 32 pages. A single Boolean
    // mask for these rows would require four more. Only two are available.
    const uint64_t input_bytes = 32 * page;
    std::vector<int8_t> values(input_bytes - 65, -3);
    const ma_predicate_options options{sizeof(options), MA_ARROW_ABI_VERSION, MA_COMPARE_LT, 0, 0, {0, 0}};
    for (uint64_t extra = 0; extra <= 2; ++extra) {
        auto* ctx = gpu_context(MA_BUFFER_METAL, input_bytes + extra * page);
        Fixture input("c", static_cast<int64_t>(values.size()), {nullptr, values.data()});
        auto* column = import(ctx, input);
        auto* key = chunked(ctx, column, {column});
        const auto before = memory(ctx);
        uint64_t count = UINT64_MAX;
        const auto status = ma_chunked_count_where(ctx, key, &options, MA_EXECUTION_GPU, &count);
        if (!extra) CHECK(status == MA_EOOM);
        if (extra == 2) CHECK(status == MA_OK);
        CHECK((status == MA_EOOM && count == UINT64_MAX) || (status == MA_OK && count == values.size()));
        CHECK(same_accounting(before, memory(ctx)));
        ma_chunked_release(key);
        ma_column_release(column);
        ma_context_release(ctx);
    }
}

void steady_state(ma_context* ctx) {
    current = "steady state";
    Source values = fixed("g", 50000, 0.1);
    Collection column(ctx, values, 3);
    Source indices = fixed("l", 40000, 0.05);
    for (int64_t row = 0; row < indices.length; ++row) {
        const int64_t index = static_cast<int64_t>(draw(50000));
        std::memcpy(indices.values.data() + row * 8, &index, 8);
    }
    Collection selection(ctx, indices, 2);
    const std::vector<std::function<void()>> routes = {
        [&] { ma_chunked_column* out = nullptr; CHECK(ma_chunked_take(ctx, column.handle, selection.handle, MA_EXECUTION_GPU, &out) == MA_OK); ma_chunked_release(out); },
        [&] { ma_column* out = nullptr; CHECK(ma_chunked_sort_indices(ctx, column.handle, 0, 0, MA_EXECUTION_GPU, &out) == MA_OK); ma_column_release(out); },
        [&] { ma_column* out = nullptr; CHECK(ma_chunked_combine(ctx, column.handle, MA_EXECUTION_GPU, &out) == MA_OK); ma_column_release(out); },
    };
    for (const auto& route : routes) {
        route();
        const auto warm = counters(ctx);
        route();
        route();
        const auto after = counters(ctx);
        CHECK(after.native_allocations == warm.native_allocations && after.cached_reuses > warm.cached_reuses);
    }
}

void immutable_integer_import() {
    auto* ctx = gpu_context();
    const size_t page = static_cast<size_t>(getpagesize());
    auto* mapping = static_cast<uint8_t*>(mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE,
                                              MAP_PRIVATE | MAP_ANON, -1, 0));
    CHECK(mapping != MAP_FAILED);
    auto* values = mapping + 64;
    auto* valid = mapping + page + 16;
    for (uint8_t i = 0; i < 8; ++i) values[i] = i;
    *valid = 0x7f;
    Fixture input("C", 8, {valid, values}, 1);
    int releases = 0;
    input.array.private_data = &releases;
    input.array.release = [](ArrowArray* array) {
        ++*static_cast<int*>(array->private_data);
        array->release = nullptr;
    };
    const auto before = memory(ctx);
    auto* const sentinel = reinterpret_cast<ma_column*>(uintptr_t{1});
    ma_column* column = sentinel;
    // The values wrap first, then the short bitmap witness fails. The caller
    // still owns both roots, no MTLBuffer or admission survives the rollback.
    CHECK(ma_column_import_integer_nocopy(ctx, &input.array, &input.schema,
          mapping, page, valid, 1, &column) == MA_ENOTSUP);
    CHECK(column == sentinel && input.array.release && input.schema.release && !releases);
    CHECK(same_accounting(before, memory(ctx)) && memory(ctx).borrowed_bytes == before.borrowed_bytes);
    CHECK(ma_column_import_integer_nocopy(ctx, &input.array, &input.schema,
          mapping, page, mapping + page, page, &column) == MA_OK);
    CHECK(column && column != sentinel && !input.array.release && !input.schema.release && !releases);
    const auto live = memory(ctx);
    CHECK(live.borrowed_bytes == before.borrowed_bytes + 2 * page && live.owned_bytes == before.owned_bytes);
    const auto stats = info(column);
    CHECK(stats.copied_bytes == 0 && stats.owned_capacity_bytes == 0);
    ArrowArray exported{};
    ArrowSchema type{};
    CHECK(ma_column_export(column, &exported, &type) == MA_OK);
    ma_column_release(column);
    CHECK(exported.buffers[1] == values && exported.buffers[0] == valid && !releases);
    // Reimporting our own export still holds the original borrowed pages.
    CHECK(ma_column_import(ctx, &exported, &type, nullptr, &column) == MA_OK);
    CHECK(info(column).copied_bytes == 0 && info(column).owned_capacity_bytes == 0 && !releases);
    CHECK(memory(ctx).borrowed_bytes == live.borrowed_bytes);
    ma_column_release(column);
    CHECK(releases == 1 && same_accounting(before, memory(ctx)) && memory(ctx).borrowed_bytes == before.borrowed_bytes);
    // Values fit, but admission of the separate bitmap registration fails.
    auto* tight = gpu_context(MA_BUFFER_METAL, page);
    Fixture limited("C", 8, {valid, values}, 1);
    column = sentinel;
    CHECK(ma_column_import_integer_nocopy(tight, &limited.array, &limited.schema, mapping, page,
          mapping + page, page, &column) == MA_EOOM);
    CHECK(column == sentinel && limited.array.release && limited.schema.release);
    CHECK(memory(tight).borrowed_bytes == 0 && memory(tight).allocation_count == 0);
    ma_context_release(tight);
    // Both logical pages belong to the witness but their VM protections differ.
    CHECK(mprotect(mapping + page, page, PROT_READ) == 0);
    Fixture split("C", 2 * page, {nullptr, mapping});
    CHECK(ma_column_import_integer_nocopy(ctx, &split.array, &split.schema,
          mapping, 2 * page, nullptr, 0, &column) == MA_ENOTSUP);
    CHECK(column == sentinel && split.array.release && split.schema.release);
    // Nine bits need two bytes. Only the first is witnessed and readable;
    // the validator must reject the span before trying to count its bits.
    CHECK(mprotect(mapping + page, page, PROT_NONE) == 0);
    Fixture guard("C", 9, {mapping + page - 1, values}, -1);
    CHECK(ma_column_import_integer_nocopy(ctx, &guard.array, &guard.schema,
          mapping, page, mapping + page - 1, 1, &column) == MA_ENOTSUP);
    CHECK(column == sentinel && guard.array.release && guard.schema.release);
    CHECK(munmap(mapping, 2 * page) == 0);
    ma_context_release(ctx);
}

void abi_v1_table_routes(ma_context* ctx) {
    current = "abi v1 table routes";
    const int64_t n = 257;
    Source k32 = fixed("i", n, 0.12, 16);
    Source k64 = fixed("l", n, 0.1, 20);
    Source v32 = fixed("i", n, 0.15, 32);
    Source vf64 = fixed("g", n, 0.1, 24);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t code = static_cast<int32_t>(i % 13);
        std::memcpy(k32.values.data() + i * 4, &code, 4);
        const int32_t val = static_cast<int32_t>((i * 7) % 53) - 20;
        std::memcpy(v32.values.data() + i * 4, &val, 4);
    }
    Collection c_k32(ctx, k32, 3), c_k64(ctx, k64, 3), c_v32(ctx, v32, 3), c_vf64(ctx, vf64, 3);
    std::vector<ma_chunked_column*> raw_cols{c_k32.handle, c_k64.handle, c_v32.handle, c_vf64.handle};
    RootSchema raw_root(raw_cols);
    ma_table* raw_tbl = nullptr;
    CHECK(ma_table_create(ctx, &raw_root.root, raw_cols.data(), raw_cols.size(), n, &raw_tbl) == MA_OK);

    // Name columns via ma_table_project AND verify CPU == GPU on projection!
    const ma_expr_node proj_nodes[] = {
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 0, -1, 0, {0, 0}},
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 1, -1, 0, {0, 0}},
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 2, -1, 0, {0, 0}},
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 3, -1, 0, {0, 0}},
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_CAST_INT64, 0, 2, -1, 0, {0, 0}},
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_SCALAR_INT64, 0, -1, -1, 10, {0, 0}},
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_SUB, 0, 4, 5, 0, {0, 0}},
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_IS_NULL, 0, 3, -1, 0, {0, 0}},
    };
    const int64_t proj_outs[] = {0, 1, 2, 3, 6, 7};
    const char* proj_names[] = {"k32", "k64", "v32", "vf64", "diff64", "vf64_null"};
    const ma_project_options proj_opts{sizeof(ma_project_options), MA_ARROW_ABI_VERSION, MA_OVERFLOW_CHECKED, 0, {0, 0}};
    current = "abi v1 project";
    CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
        return ma_table_project(ctx, raw_tbl, proj_nodes, 8, proj_outs, proj_names, 6, &proj_opts, run, out);
    }) == MA_OK);

    ma_table* tbl = nullptr;
    CHECK(ma_table_project(ctx, raw_tbl, proj_nodes, 4, proj_outs, proj_names, 4, &proj_opts, MA_EXECUTION_CPU, &tbl) == MA_OK);
    ma_table_release(raw_tbl);

    // Top-K: bounded int32 + descending float64 k=2 fast route AND general k=3 route.
    const int64_t gk0 = 0;
    const ma_sort_key sk_f64_desc{3, MA_SORT_DESCENDING, 0};
    const ma_top_k_options top2_opts{sizeof(ma_top_k_options), MA_ARROW_ABI_VERSION,
                                     MA_FACTORIZE_SORTED, MA_NULLS_AT_END, MA_FLOAT_EQUIVALENCE_NUMERIC,
                                     MA_GROUP_DROP_NULL_KEYS | MA_TOP_K_DROP_NULL_ORDER, 2, 16, {0, 0}};
    current = "abi v1 top_k fast2";
    CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
        return ma_table_top_k(ctx, tbl, &gk0, 1, &sk_f64_desc, 1, &top2_opts, run, out);
    }) == MA_OK);
    const ma_top_k_options top3_opts{sizeof(ma_top_k_options), MA_ARROW_ABI_VERSION,
                                     MA_FACTORIZE_FIRST, MA_NULLS_AT_END, MA_FLOAT_EQUIVALENCE_NUMERIC,
                                     MA_GROUP_DROP_NULL_KEYS, 3, 0, {0, 0}};
    current = "abi v1 top_k gen3";
    CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
        return ma_table_top_k(ctx, tbl, &gk0, 1, &sk_f64_desc, 1, &top3_opts, run, out);
    }) == MA_OK);

    // Group aggregate: int64 sum fast route, int32 MAX+MIN extrema fast route, and multi-agg general route.
    const int64_t gk64 = 1;
    const ma_agg_spec sum_spec{sizeof(ma_agg_spec), MA_ARROW_ABI_VERSION, MA_AGG_SUM, 0, 2, -1, {0, 0}};
    const char* sum_name = "sum_v32";
    const ma_group_aggregate_options agg_opts{sizeof(ma_group_aggregate_options), MA_ARROW_ABI_VERSION,
                                              MA_FACTORIZE_FIRST, MA_OVERFLOW_CHECKED,
                                              MA_FLOAT_EQUIVALENCE_NUMERIC, MA_GROUP_DROP_NULL_KEYS, 0, {0, 0}};
    current = "abi v1 group sum_v32";
    CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
        return ma_table_group_aggregate(ctx, tbl, &gk64, 1, &sum_spec, &sum_name, 1, &agg_opts, run, out);
    }) == MA_OK);

    const ma_agg_spec extrema_specs[] = {
        {sizeof(ma_agg_spec), MA_ARROW_ABI_VERSION, MA_AGG_MAX, 0, 2, -1, {0, 0}},
        {sizeof(ma_agg_spec), MA_ARROW_ABI_VERSION, MA_AGG_MIN, 0, 2, -1, {0, 0}},
    };
    const char* extrema_names[] = {"max_v", "min_v"};
    current = "abi v1 group extrema first";
    CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
        return ma_table_group_aggregate(ctx, tbl, &gk0, 1, extrema_specs, extrema_names, 2, &agg_opts, run, out);
    }) == MA_OK);
    const ma_group_aggregate_options sorted_agg_opts{sizeof(ma_group_aggregate_options), MA_ARROW_ABI_VERSION,
                                                     MA_FACTORIZE_SORTED, MA_OVERFLOW_CHECKED,
                                                     MA_FLOAT_EQUIVALENCE_NUMERIC, MA_GROUP_DROP_NULL_KEYS, 16, {0, 0}};
    current = "abi v1 group extrema sorted";
    CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
        return ma_table_group_aggregate(ctx, tbl, &gk0, 1, extrema_specs, extrema_names, 2, &sorted_agg_opts, run, out);
    }) == MA_OK);

    // Relational join: unique int32 right build table across LEFT, INNER, SEMI, ANTI.
    Source rk = fixed("i", 12, 0.0, 12);
    Source rv = fixed("l", 12, 0.1, 12);
    for (int64_t i = 0; i < 12; ++i) {
        const int32_t code = static_cast<int32_t>(i * 2);
        std::memcpy(rk.values.data() + i * 4, &code, 4);
    }
    Collection c_rk(ctx, rk, 2), c_rv(ctx, rv, 2);
    std::vector<ma_chunked_column*> r_raw_cols{c_rk.handle, c_rv.handle};
    RootSchema r_raw_root(r_raw_cols);
    ma_table* r_raw_tbl = nullptr;
    CHECK(ma_table_create(ctx, &r_raw_root.root, r_raw_cols.data(), r_raw_cols.size(), 12, &r_raw_tbl) == MA_OK);
    const int64_t r_outs[] = {0, 1};
    const char* r_names[] = {"k32", "rv64"};
    ma_table* rtbl = nullptr;
    CHECK(ma_table_project(ctx, r_raw_tbl, proj_nodes, 2, r_outs, r_names, 2, &proj_opts, MA_EXECUTION_CPU, &rtbl) == MA_OK);
    ma_table_release(r_raw_tbl);

    for (const uint32_t kind : {uint32_t{MA_JOIN_INNER}, uint32_t{MA_JOIN_LEFT},
                                uint32_t{MA_JOIN_SEMI}, uint32_t{MA_JOIN_ANTI}}) {
        current = kind == MA_JOIN_INNER ? "abi v1 join inner"
                : kind == MA_JOIN_LEFT  ? "abi v1 join left"
                : kind == MA_JOIN_SEMI  ? "abi v1 join semi"
                                        : "abi v1 join anti";
        const ma_join_options jopts{sizeof(ma_join_options), MA_ARROW_ABI_VERSION, kind,
                                    MA_NULL_KEYS_NEVER, MA_JOIN_BUILD_UNIQUE, 0, 0, {0, 0}};
        CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
            return ma_table_join(ctx, tbl, rtbl, &gk0, &gk0, 1, "_l", "_r", &jopts, run, out);
        }) == MA_OK);
    }

    ma_table_release(rtbl);
    ma_table_release(tbl);
}

void zero_host_fill_bytes_on_warm_gpu_routes(ma_context* ctx) {
    current = "zero host_fill_bytes on warm GPU routes";
    const int64_t rows = 20000;
    Source s_val = fixed("l", rows, 0.1), s_idx = fixed("l", 15000, 0.05), s_mask = boolean(rows, 0.02);
    for (int64_t r = 0; r < s_idx.length; ++r) {
        const int64_t idx = static_cast<int64_t>(draw(static_cast<uint64_t>(rows)));
        std::memcpy(s_idx.values.data() + r * 8, &idx, 8);
    }
    Collection col(ctx, s_val, 3), sel(ctx, s_idx, 2), mask(ctx, s_mask, 1), single_col(ctx, s_val, 1);
    std::vector<ma_chunked_column*> t_cols{single_col.handle};
    RootSchema t_root(t_cols);
    ma_table* tbl = nullptr;
    CHECK(ma_table_create(ctx, &t_root.root, t_cols.data(), 1, rows, &tbl) == MA_OK);

    const ma_expr_node proj_nodes[] = {
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 0, -1, 0, {0, 0}},
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_SCALAR_INT64, 0, -1, -1, 5, {0, 0}},
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_ADD, 0, 0, 1, 0, {0, 0}},
    };
    const int64_t proj_out = 2;
    const char* proj_name = "sum";
    const ma_project_options proj_opts{sizeof(ma_project_options), MA_ARROW_ABI_VERSION, MA_OVERFLOW_WRAP, 0, {0, 0}};

    const std::vector<std::function<void()>> routes = {
        [&] {
            ma_column* out = nullptr;
            CHECK(ma_chunked_combine(ctx, col.handle, MA_EXECUTION_GPU, &out) == MA_OK);
            ma_column_release(out);
        },
        [&] {
            ma_chunked_column* out = nullptr;
            CHECK(ma_chunked_take(ctx, col.handle, sel.handle, MA_EXECUTION_GPU, &out) == MA_OK);
            ma_chunked_release(out);
        },
        [&] {
            ma_chunked_column* out = nullptr;
            CHECK(ma_chunked_filter(ctx, single_col.handle, mask.handle, MA_NULL_SELECTION_DROP, MA_EXECUTION_GPU, &out) == MA_OK);
            ma_chunked_release(out);
        },
        [&] {
            ma_column* out = nullptr;
            CHECK(ma_chunked_sort_indices(ctx, col.handle, 0, 0, MA_EXECUTION_GPU, &out) == MA_OK);
            ma_column_release(out);
        },
        [&] {
            ma_table* out = nullptr;
            CHECK(ma_table_project(ctx, tbl, proj_nodes, 3, &proj_out, &proj_name, 1, &proj_opts, MA_EXECUTION_GPU, &out) == MA_OK);
            ma_table_release(out);
        },
    };
    for (const auto& route : routes) {
        route();
        const auto warm = counters(ctx);
        route();
        const auto after = counters(ctx);
        CHECK(after.host_fill_bytes == warm.host_fill_bytes);
    }
    ma_table_release(tbl);
}

void multikey_sort_fusion_and_budget_fallback(ma_context* ctx) {
    current = "multikey sort 2-CB fusion";
    const int64_t rows = 20000;
    Source k0 = fixed("i", rows, 0.1, 16), k1 = fixed("g", rows, 0.15, 32), k2 = fixed("l", rows, 0.0, 1024);
    Collection c0(ctx, k0, 3), c1(ctx, k1, 2), c2(ctx, k2, 3);
    std::vector<ma_chunked_column*> cols{c0.handle, c1.handle, c2.handle};
    RootSchema root(cols);
    ma_table* tbl = nullptr;
    CHECK(ma_table_create(ctx, &root.root, cols.data(), cols.size(), rows, &tbl) == MA_OK);
    const ma_sort_key keys[] = {{0, MA_SORT_ASCENDING, 0}, {1, MA_SORT_DESCENDING, 0}, {2, MA_SORT_ASCENDING, 0}};
    const auto before = counters(ctx);
    ma_column* gpu_order = nullptr;
    CHECK(ma_table_sort_indices(ctx, tbl, keys, 3, MA_NULLS_AT_END, MA_EXECUTION_GPU, &gpu_order) == MA_OK);
    const auto after = counters(ctx);
    CHECK(after.gpu_operations == before.gpu_operations + 1);
    CHECK(after.gpu_command_buffers == before.gpu_command_buffers + 2);
    ma_column_release(gpu_order);
    CHECK(both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
        return ma_table_sort_indices(ctx, tbl, keys, 3, MA_NULLS_AT_END, run, out);
    }) == MA_OK);
    ma_table_release(tbl);

    // Tight-budget per-key fallback: 4 int64 keys of 40,000 rows (~320 KiB/key).
    // Sequential per-key sorting needs ~1 key's encoded slices + radix scratch + output (~2.6 MiB above inputs),
    // whereas simultaneous 4-key fusion needs all 4 keys' encoded value+class slices at once (~4.6 MiB above inputs).
    current = "multikey sort tight-budget fallback";
    const uint64_t page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    const int64_t f_rows = 40000;
    Source fk0 = fixed("l", f_rows, 0.1, 7), fk1 = fixed("l", f_rows, 0.1, 11),
           fk2 = fixed("l", f_rows, 0.1, 13), fk3 = fixed("l", f_rows, 0.0, 997);
    const ma_sort_key f_keys[] = {
        {0, MA_SORT_ASCENDING, 0}, {1, MA_SORT_DESCENDING, 0},
        {2, MA_SORT_ASCENDING, 0}, {3, MA_SORT_ASCENDING, 0},
    };
    bool observed_fallback = false;
    for (uint64_t extra_pages = 140; extra_pages <= 320; extra_pages += 12) {
        auto* probe = gpu_context(MA_BUFFER_METAL, (64ull << 20));
        Collection pc0(probe, fk0, 1), pc1(probe, fk1, 1), pc2(probe, fk2, 1), pc3(probe, fk3, 1);
        const uint64_t input_owned = memory(probe).owned_bytes;
        ma_context_release(probe);

        auto* tight = gpu_context(MA_BUFFER_METAL, input_owned + extra_pages * page);
        Collection tc0(tight, fk0, 1), tc1(tight, fk1, 1), tc2(tight, fk2, 1), tc3(tight, fk3, 1);
        std::vector<ma_chunked_column*> tcols{tc0.handle, tc1.handle, tc2.handle, tc3.handle};
        RootSchema troot(tcols);
        ma_table* ttbl = nullptr;
        CHECK(ma_table_create(tight, &troot.root, tcols.data(), tcols.size(), f_rows, &ttbl) == MA_OK);
        const auto c_before = counters(tight);
        ma_column* out_gpu = nullptr;
        const ma_status st = ma_table_sort_indices(tight, ttbl, f_keys, 4, MA_NULLS_AT_END, MA_EXECUTION_GPU, &out_gpu);
        if (st == MA_OK) {
            const auto c_after = counters(tight);
            const uint64_t cbs = c_after.gpu_command_buffers - c_before.gpu_command_buffers;
            ma_column* out_cpu = nullptr;
            CHECK(ma_table_sort_indices(tight, ttbl, f_keys, 4, MA_NULLS_AT_END, MA_EXECUTION_CPU, &out_cpu) == MA_OK);
            same_column(out_cpu, out_gpu);
            ma_column_release(out_cpu);
            ma_column_release(out_gpu);
            ma_table_release(ttbl);
            ma_context_release(tight);
            if (cbs > 2) {
                observed_fallback = true;
                break;
            }
        } else {
            CHECK(st == MA_EOOM);
            ma_table_release(ttbl);
            ma_context_release(tight);
        }
    }
    CHECK(observed_fallback);
}

void async_shared_event_chaining(ma_context* ctx) {
    current = "async shared event chaining";
    const int64_t rows = 65536;
    Source s_val = fixed("l", rows, 0.0, 1000), s_mask = boolean(rows, 0.0);
    Collection c_val(ctx, s_val, 4), c_mask(ctx, s_mask, 1);
    std::vector<ma_chunked_column*> cols{c_val.handle};
    RootSchema root(cols);
    ma_table* in_tbl = nullptr;
    CHECK(ma_table_create(ctx, &root.root, cols.data(), 1, rows, &in_tbl) == MA_OK);

    const ma_expr_node proj_nodes[] = {
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 0, -1, 0, {0, 0}},
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_SCALAR_INT64, 0, -1, -1, 17, {0, 0}},
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_ADD, 0, 0, 1, 0, {0, 0}},
    };
    const int64_t proj_out = 2;
    const char* proj_name = "shifted";
    const ma_project_options proj_opts{sizeof(ma_project_options), MA_ARROW_ABI_VERSION, MA_OVERFLOW_WRAP, 0, {0, 0}};

    // Warm up caches so combine -> project -> filter allocates zero fresh buffers.
    for (int round = 0; round < 2; ++round) {
        const auto start = counters(ctx);
        ma_table* combined = nullptr;
        CHECK(ma_table_combine(ctx, in_tbl, MA_EXECUTION_GPU, &combined) == MA_OK);
        ma_table* projected = nullptr;
        CHECK(ma_table_project(ctx, combined, proj_nodes, 3, &proj_out, &proj_name, 1, &proj_opts, MA_EXECUTION_GPU,
                               &projected) == MA_OK);
        ma_table_release(combined);
        ma_table* filtered = nullptr;
        CHECK(ma_table_filter(ctx, projected, c_mask.handle, MA_NULL_SELECTION_DROP, MA_EXECUTION_GPU, &filtered) ==
              MA_OK);
        ma_table_release(projected);
        const auto finish = counters(ctx);

        if (round == 1) {
            // combine (1 CB) + fused project (1 async CB) + single-chunk filter (2 CBs) = 4 CBs, 0 host fills.
            CHECK(finish.gpu_command_buffers - start.gpu_command_buffers == 4);
            CHECK(finish.host_fill_bytes == start.host_fill_bytes);

            ma_table* cpu_comb = nullptr;
            CHECK(ma_table_combine(ctx, in_tbl, MA_EXECUTION_CPU, &cpu_comb) == MA_OK);
            ma_table* cpu_proj = nullptr;
            CHECK(ma_table_project(ctx, cpu_comb, proj_nodes, 3, &proj_out, &proj_name, 1, &proj_opts,
                                   MA_EXECUTION_CPU, &cpu_proj) == MA_OK);
            ma_table_release(cpu_comb);
            ma_table* cpu_filt = nullptr;
            CHECK(ma_table_filter(ctx, cpu_proj, c_mask.handle, MA_NULL_SELECTION_DROP, MA_EXECUTION_CPU, &cpu_filt) ==
                  MA_OK);
            ma_table_release(cpu_proj);
            same_table(cpu_filt, filtered);
            ma_table_release(cpu_filt);
        }
        ma_table_release(filtered);
    }
    ma_table_release(in_tbl);
}

void multichunk_mask_and_many_column_filter(ma_context* ctx) {
    // 8 and 12 mixed-width fixed-width columns (valid and nullable) execute in 2 CBs
    // via ma_filter_null_tiles and ma_filter_scatter_columns.
    const char* formats[] = {"c", "s", "i", "l", "w:16", "C", "S", "I", "L", "f", "g", "d:20,4"};
    for (const int64_t length : {int64_t{33}, int64_t{8195}, int64_t{32771}}) {
        for (const int num_columns : {8, 12}) {
            for (const bool all_valid : {true, false}) {
                std::vector<std::unique_ptr<Collection>> storage;
                std::vector<ma_chunked_column*> columns;
                for (int c = 0; c < num_columns; ++c) {
                    const double rate = all_valid ? 0.0 : (c % 3 == 0 ? 0.0 : c == 5 ? 1.0 : 0.2);
                    Source src = fixed(formats[c], length, rate);
                    storage.push_back(std::make_unique<Collection>(ctx, src, 1));
                    columns.push_back(storage.back()->handle);
                }
                RootSchema root(columns);
                ma_table* table = nullptr;
                CHECK(ma_table_create(ctx, &root.root, columns.data(), columns.size(), length, &table) == MA_OK);
                Source mask = boolean(length, all_valid ? 0.0 : 0.2);
                Collection chosen(ctx, mask, 1);
                for (const uint32_t mode : {uint32_t{MA_NULL_SELECTION_DROP}, uint32_t{MA_NULL_SELECTION_EMIT_NULL}}) {
                    current = "many-column filter cols " + std::to_string(num_columns) + " rows " +
                              std::to_string(length) + " valid " + std::to_string(all_valid) + " mode " +
                              std::to_string(mode);
                    const auto before = counters(ctx);
                    CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
                        return ma_table_filter(ctx, table, chosen.handle, mode, run, out);
                    }) == MA_OK);
                    CHECK(counters(ctx).gpu_command_buffers - before.gpu_command_buffers == 2u);
                }
                const ma_predicate_options pred{sizeof(pred), MA_ARROW_ABI_VERSION, MA_COMPARE_GE, 0, 0, {0, 0}};
                current = "many-column filter_where cols " + std::to_string(num_columns) + " rows " +
                          std::to_string(length);
                const auto before_pred = counters(ctx);
                CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
                    return ma_table_filter_where(ctx, table, 2, &pred, run, out);
                }) == MA_OK);
                CHECK(counters(ctx).gpu_command_buffers - before_pred.gpu_command_buffers == 2u);
                ma_table_release(table);
            }
        }
    }

    // Multi-chunk Boolean masks with sliced unaligned bit offsets and empty interior
    // chunks filtering single-chunk tables in 2 CBs.
    for (const int64_t length : {int64_t{1}, int64_t{31}, int64_t{32}, int64_t{33}, int64_t{1025}, int64_t{32771}}) {
        for (const int num_columns : {1, 4, 8}) {
            std::vector<std::unique_ptr<Collection>> storage;
            std::vector<ma_chunked_column*> columns;
            for (int c = 0; c < num_columns; ++c) {
                Source src = fixed(formats[c], length, c % 2 ? 0.25 : 0.0);
                storage.push_back(std::make_unique<Collection>(ctx, src, 1));
                columns.push_back(storage.back()->handle);
            }
            RootSchema root(columns);
            ma_table* table = nullptr;
            CHECK(ma_table_create(ctx, &root.root, columns.data(), columns.size(), length, &table) == MA_OK);
            for (const double mask_nulls : {0.0, 0.25}) {
                Source raw_mask = boolean(length + 7, mask_nulls);
                std::vector<int64_t> cuts = {3, 3 + length};
                if (length >= 40)
                    cuts = {3, 3, 10, 19, 19, 36, 3 + length};
                else if (length >= 2)
                    cuts = {3, 3, 4, 3 + length};
                std::vector<ma_column*> mask_parts;
                for (size_t i = 1; i < cuts.size(); ++i)
                    mask_parts.push_back(import_view(ctx, raw_mask, cuts[i - 1], cuts[i] - cuts[i - 1]));
                ma_chunked_column* multi_mask = chunked(ctx, mask_parts.front(), mask_parts);
                for (auto* p : mask_parts) ma_column_release(p);
                for (const uint32_t mode : {uint32_t{MA_NULL_SELECTION_DROP}, uint32_t{MA_NULL_SELECTION_EMIT_NULL}}) {
                    current = "multichunk mask filter rows " + std::to_string(length) + " cols " +
                              std::to_string(num_columns) + " nulls " + std::to_string(mask_nulls) + " mode " +
                              std::to_string(mode);
                    const auto before = counters(ctx);
                    CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
                        return ma_table_filter(ctx, table, multi_mask, mode, run, out);
                    }) == MA_OK);
                    CHECK(counters(ctx).gpu_command_buffers - before.gpu_command_buffers == 2u);
                }
                ma_chunked_release(multi_mask);
            }
            ma_table_release(table);
        }
    }
}

void binary_and_list_routes(ma_context* ctx) {
    // Variable-width UTF-8 / binary: "u", "U", "z", "Z", empty-only (total_bytes == 0),
    // all-null, length-0 output, and >64B multi-stride SIMD copies.
    for (const char* fmt : {"u", "U", "z", "Z"}) {
        for (const int64_t length : {int64_t{0}, int64_t{1}, int64_t{41}, int64_t{600}}) {
            std::vector<Source> cases;
            cases.push_back(binary_source(fmt, length, 0.2, false));
            cases.push_back(binary_source(fmt, length, 0.15, true)); // all empty strings/binaries
            Source all_nulls = binary_source(fmt, length, 0.0, false);
            if (length) all_nulls.validity.assign(static_cast<size_t>((length + 7) / 8), 0);
            cases.push_back(std::move(all_nulls));

            for (size_t variant = 0; variant < cases.size(); ++variant) {
                const Source& src = cases[variant];
                Collection values(ctx, src, length ? 3 : 1);
                ma_column* single = import_view(ctx, src, 0, length);

                Source empty_mask = boolean(length, 0.0);
                std::fill(empty_mask.values.begin(), empty_mask.values.end(), 0);
                ma_column* zero_mask = import_view(ctx, empty_mask, 0, length);
                current = std::string("binary zero-length ") + fmt + " len " + std::to_string(length) +
                          " var " + std::to_string(variant);
                ma_column* zero_gpu = nullptr;
                CHECK(ma_column_filter(ctx, single, zero_mask, MA_NULL_SELECTION_DROP, MA_EXECUTION_GPU, &zero_gpu) ==
                      MA_OK);
                Export zero_exp;
                CHECK(ma_column_export(zero_gpu, &zero_exp.array, &zero_exp.schema) == MA_OK);
                CHECK(zero_exp.array.length == 0 && zero_exp.array.buffers[1] != nullptr &&
                      zero_exp.array.buffers[2] == nullptr);
                if (std::string_view(fmt) == "u" || std::string_view(fmt) == "z")
                    CHECK(at<int32_t>(zero_exp.array.buffers[1], 0) == 0);
                else
                    CHECK(at<int64_t>(zero_exp.array.buffers[1], 0) == 0);
                ma_column_release(zero_gpu);
                CHECK(both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
                    return ma_column_filter(ctx, single, zero_mask, MA_NULL_SELECTION_DROP, run, out);
                }) == MA_OK);
                ma_column_release(zero_mask);

                Source mask = boolean(length, 0.2);
                ma_column* single_mask = import_view(ctx, mask, 0, length);
                Collection chunked_mask(ctx, mask, length ? 3 : 1);
                for (const uint32_t mode : {uint32_t{MA_NULL_SELECTION_DROP}, uint32_t{MA_NULL_SELECTION_EMIT_NULL}}) {
                    current = std::string("binary filter ") + fmt + " len " + std::to_string(length) +
                              " var " + std::to_string(variant) + " mode " + std::to_string(mode);
                    CHECK(both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
                        return ma_column_filter(ctx, single, single_mask, mode, run, out);
                    }) == MA_OK);
                    CHECK(both<ma_chunked_column>(ctx, [&](ma_execution run, ma_chunked_column** out) {
                        return ma_chunked_filter(ctx, values.handle, chunked_mask.handle, mode, run, out);
                    }) == MA_OK);
                }
                if (variant >= 1 && length > 0) {
                    ma_column* empty_bytes_gpu = nullptr;
                    CHECK(ma_column_filter(ctx, single, single_mask, MA_NULL_SELECTION_DROP, MA_EXECUTION_GPU,
                                           &empty_bytes_gpu) == MA_OK);
                    Export eb_exp;
                    CHECK(ma_column_export(empty_bytes_gpu, &eb_exp.array, &eb_exp.schema) == MA_OK);
                    CHECK(eb_exp.array.buffers[2] == nullptr);
                    ma_column_release(empty_bytes_gpu);
                }
                ma_column_release(single_mask);

                current = std::string("binary combine ") + fmt + " len " + std::to_string(length) +
                          " var " + std::to_string(variant);
                CHECK(both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
                    return ma_chunked_combine(ctx, values.handle, run, out);
                }) == MA_OK);
                ma_column_release(single);
            }
        }
    }

    // Variable-length lists ("+l", "+L"), nested list<utf8>, list<list<int16>>,
    // struct<utf8, list<int32>>, and filter_where on tables containing them.
    for (const int64_t length : {int64_t{0}, int64_t{1}, int64_t{35}, int64_t{400}}) {
        std::vector<Source> list_cases;
        list_cases.push_back(list_source("+l", length, 0.2, [](int64_t n) { return fixed("l", n, 0.15); }));
        list_cases.push_back(list_source("+L", length, 0.2, [](int64_t n) { return binary_source("u", n, 0.2); }));
        list_cases.push_back(list_source("+l", length, 0.15, [](int64_t n) {
            return list_source("+l", n, 0.2, [](int64_t m) { return fixed("s", m, 0.1); }, 3);
        }, 3));
        list_cases.push_back(structure(
            length, 0.2,
            {binary_source("u", length, 0.15),
             list_source("+l", length, 0.2, [](int64_t n) { return binary_source("Z", n, 0.1); })}));

        // Null parent list rows with non-empty underlying child slices.
        if (length > 0) {
            Source non_empty_nulls{"+l", length};
            non_empty_nulls.offsets.push_back(0);
            for (int64_t r = 0; r < length; ++r) non_empty_nulls.offsets.push_back(static_cast<int32_t>((r + 1) * 3));
            non_empty_nulls.children.push_back(fixed("i", length * 3, 0.2));
            non_empty_nulls.validity = bits(length, 0.45);
            list_cases.push_back(std::move(non_empty_nulls));
        }

        for (size_t idx = 0; idx < list_cases.size(); ++idx) {
            const Source& src = list_cases[idx];
            Collection col(ctx, src, length ? 3 : 1);
            Source pick = fixed("i", length ? 75 : 4, 0.15);
            for (int64_t r = 0; r < pick.length; ++r) {
                const int32_t target = length ? static_cast<int32_t>(draw(static_cast<uint64_t>(length))) : 0;
                std::memcpy(pick.values.data() + r * 4, &target, 4);
            }
            if (!length) pick.validity.assign(1, 0);
            Collection sel(ctx, pick, 2);
            current = "nested list take case " + std::to_string(idx) + " len " + std::to_string(length);
            CHECK(both<ma_chunked_column>(ctx, [&](ma_execution run, ma_chunked_column** out) {
                return ma_chunked_take(ctx, col.handle, sel.handle, run, out);
            }) == MA_OK);

            Source mask = boolean(length, 0.2);
            Collection mcol(ctx, mask, length ? 3 : 1);
            for (const uint32_t mode : {uint32_t{MA_NULL_SELECTION_DROP}, uint32_t{MA_NULL_SELECTION_EMIT_NULL}}) {
                current = "nested list filter case " + std::to_string(idx) + " len " + std::to_string(length) +
                          " mode " + std::to_string(mode);
                CHECK(both<ma_chunked_column>(ctx, [&](ma_execution run, ma_chunked_column** out) {
                    return ma_chunked_filter(ctx, col.handle, mcol.handle, mode, run, out);
                }) == MA_OK);
            }
            current = "nested list combine case " + std::to_string(idx) + " len " + std::to_string(length);
            CHECK(both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
                return ma_chunked_combine(ctx, col.handle, run, out);
            }) == MA_OK);
        }

        // Predicate filter_where on a table with int32 key + utf8 + list<int64>.
        Source key_src = fixed("i", length, 0.15, 16);
        Source str_src = binary_source("u", length, 0.2);
        Source lst_src = list_source("+l", length, 0.2, [](int64_t n) { return fixed("l", n, 0.1); });
        Collection c_key(ctx, key_src, length ? 2 : 1), c_str(ctx, str_src, 1), c_lst(ctx, lst_src, 1);
        std::vector<ma_chunked_column*> tcols{c_key.handle, c_str.handle, c_lst.handle};
        RootSchema troot(tcols);
        ma_table* tbl = nullptr;
        CHECK(ma_table_create(ctx, &troot.root, tcols.data(), tcols.size(), length, &tbl) == MA_OK);
        const ma_predicate_options pred{sizeof(pred), MA_ARROW_ABI_VERSION, MA_COMPARE_GE, 0, 0, {0, 0}};
        current = "predicate filter_where binary+list len " + std::to_string(length);
        CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
            return ma_table_filter_where(ctx, tbl, 0, &pred, run, out);
        }) == MA_OK);
        ma_table_release(tbl);
    }

    // Multi-chunk list<dict<int8, utf8>>: unreferenced or empty/null parent lists in
    // conflicting chunk succeed; referenced conflicting child elements fail identically.
    auto dict_a = std::make_shared<Source>(strings(4, 0.0));
    auto dict_b = std::make_shared<Source>(strings(5, 0.0));
    dict_b->data += "_different_dict";
    dict_b->offsets.back() = static_cast<int32_t>(dict_b->data.size());

    Source chunk0{"+l", 3};
    chunk0.offsets = {0, 2, 2, 5}; // row 0 non-empty, row 1 empty, row 2 non-empty
    chunk0.children.push_back(encoded("c", 5, 0.0, dict_a));

    Source chunk1{"+l", 3};
    chunk1.offsets = {0, 0, 3, 5}; // row 0 (global 3) empty, row 1 (global 4) NULL with span 3, row 2 (global 5) non-empty
    chunk1.validity = {0x05};      // bit 0 valid, bit 1 NULL, bit 2 valid
    chunk1.children.push_back(encoded("c", 5, 0.0, dict_b));

    ma_column* c0 = import_view(ctx, chunk0, 0, 3);
    ma_column* c1 = import_view(ctx, chunk1, 0, 3);
    ma_chunked_column* mixed_list_dict = chunked(ctx, c0, {c0, c1});

    const auto make_indices = [&](std::initializer_list<int64_t> picks) {
        Source idx{"l", static_cast<int64_t>(picks.size()), 8};
        idx.values.resize(picks.size() * 8);
        size_t pos = 0;
        for (int64_t v : picks) {
            std::memcpy(idx.values.data() + pos * 8, &v, 8);
            ++pos;
        }
        return idx;
    };

    // Selecting row 0 (chunk 0 non-empty), row 3 (chunk 1 empty list), and row 4 (chunk 1 NULL list):
    // no child element from chunk 1 is referenced, so both CPU and GPU succeed and retain dict_a!
    {
        current = "list<dict> empty/null in conflicting chunk succeeds";
        Source ok_picks = make_indices({0, 3, 4, 2});
        Collection sel(ctx, ok_picks, 1);
        CHECK(both<ma_chunked_column>(ctx, [&](ma_execution run, ma_chunked_column** out) {
            return ma_chunked_take(ctx, mixed_list_dict, sel.handle, run, out);
        }) == MA_OK);
    }
    // Selecting only empty/null lists retains fallback dictionary cleanly.
    {
        current = "list<dict> zero child elements fallback dictionary";
        Source empty_picks = make_indices({1, 3, 4});
        Collection sel(ctx, empty_picks, 1);
        CHECK(both<ma_chunked_column>(ctx, [&](ma_execution run, ma_chunked_column** out) {
            return ma_chunked_take(ctx, mixed_list_dict, sel.handle, run, out);
        }) == MA_OK);
    }
    // Selecting row 0 (chunk 0 non-empty) and row 5 (chunk 1 non-empty) fails on both routes!
    {
        current = "list<dict> conflicting chunks fail identically";
        Source bad_picks = make_indices({0, 5});
        Collection sel(ctx, bad_picks, 1);
        CHECK(both<ma_chunked_column>(ctx, [&](ma_execution run, ma_chunked_column** out) {
            return ma_chunked_take(ctx, mixed_list_dict, sel.handle, run, out);
        }) == MA_ENOTSUP);
        CHECK(both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
            return ma_chunked_combine(ctx, mixed_list_dict, run, out);
        }) == MA_ENOTSUP);
    }
    ma_chunked_release(mixed_list_dict);
    ma_column_release(c0);
    ma_column_release(c1);
}

void narrow_multikey_sort_packing(ma_context* ctx) {
    // 1. All-valid and nullable narrow fixed/float/Boolean tuples packing into 1 u64 slice.
    for (const int64_t rows : {int64_t{0}, int64_t{1}, int64_t{257}, int64_t{15000}}) {
        for (const bool nullable : {false, true}) {
            const double rate = nullable ? 0.15 : 0.0;
            Source k_i32 = fixed("i", rows, rate, 12);
            Source k_f32 = fixed("f", rows, rate, 16); // includes NaN, -0.0, +0.0, +/-inf, subnormals
            Source k_u16 = fixed("S", rows, rate, 9);
            Source k_i16 = fixed("s", rows, rate, 9);
            Source k_i8 = fixed("c", rows, rate, 7);
            Source k_u8 = fixed("C", rows, rate, 7);
            Source k_b = boolean(rows, rate);
            Source k_i64 = fixed("l", rows, rate, 64);

            const int chunks = rows >= 10 ? 3 : 1;
            Collection c_i32(ctx, k_i32, chunks), c_f32(ctx, k_f32, chunks), c_u16(ctx, k_u16, chunks),
                c_i16(ctx, k_i16, chunks), c_i8(ctx, k_i8, chunks), c_u8(ctx, k_u8, chunks),
                c_b(ctx, k_b, chunks), c_i64(ctx, k_i64, chunks);
            std::vector<ma_chunked_column*> cols{c_i32.handle, c_f32.handle, c_u16.handle, c_i16.handle,
                                                 c_i8.handle, c_u8.handle, c_b.handle, c_i64.handle};
            RootSchema root(cols);
            ma_table* tbl = nullptr;
            CHECK(ma_table_create(ctx, &root.root, cols.data(), cols.size(), rows, &tbl) == MA_OK);

            const std::vector<std::vector<ma_sort_key>> key_sets = {
                // (int32, int16, bool): 49 bits all-valid / 52 bits nullable -> 1 u64 slice
                {{0, MA_SORT_ASCENDING, 0}, {3, MA_SORT_DESCENDING, 0}, {6, MA_SORT_ASCENDING, 0}},
                // (float32, uint16, int8): 60 bits nullable -> 1 u64 slice
                {{1, MA_SORT_DESCENDING, 0}, {2, MA_SORT_ASCENDING, 0}, {4, MA_SORT_DESCENDING, 0}},
                // 5 narrow fields + 1 wide int64 key: (uint16, int16, int8, uint8, bool, int64)
                {{2, MA_SORT_ASCENDING, 0}, {3, MA_SORT_DESCENDING, 0}, {4, MA_SORT_ASCENDING, 0},
                 {5, MA_SORT_DESCENDING, 0}, {6, MA_SORT_ASCENDING, 0}, {7, MA_SORT_DESCENDING, 0}},
                // Wide key first, then packed narrow suffix: (int64, float32, int16, bool)
                {{7, MA_SORT_ASCENDING, 0}, {1, MA_SORT_ASCENDING, 0}, {3, MA_SORT_DESCENDING, 0},
                 {6, MA_SORT_DESCENDING, 0}},
            };

            for (size_t s = 0; s < key_sets.size(); ++s) {
                for (const uint32_t placement : {uint32_t{MA_NULLS_AT_END}, uint32_t{MA_NULLS_AT_START}}) {
                    current = "narrow multikey sort rows " + std::to_string(rows) + " null " +
                              std::to_string(nullable) + " set " + std::to_string(s) + " place " +
                              std::to_string(placement);
                    const auto before = counters(ctx);
                    CHECK(both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
                        return ma_table_sort_indices(ctx, tbl, key_sets[s].data(),
                                                     static_cast<int64_t>(key_sets[s].size()), placement, run, out);
                    }) == MA_OK);
                    if (rows > 0) CHECK(counters(ctx).gpu_command_buffers - before.gpu_command_buffers == 2u);
                }
            }
            ma_table_release(tbl);
        }
    }

    // 2. Compact dictionary keys (including float64 dictionary with NaN & null entries,
    // differing chunk dictionaries, and int64 dictionary codes) packed with narrow keys.
    const int64_t rows = 4096;
    auto float_dict = std::make_shared<Source>(fixed("g", 10, 0.2, 10)); // NaN and null entries
    auto str_dict_1 = std::make_shared<Source>(strings(7, 0.15));
    auto str_dict_2 = std::make_shared<Source>(strings(6, 0.0));
    Source d_f64 = encoded("c", rows, 0.15, float_dict);
    Source d_str_a = encoded("s", rows / 2, 0.1, str_dict_1);
    Source d_str_b = encoded("s", rows - rows / 2, 0.1, str_dict_2);
    Source d_i64 = encoded("l", rows, 0.1, str_dict_1); // int64 code width with compact dictionary!
    Source k_u8 = fixed("C", rows, 0.1, 8);
    Source k_b = boolean(rows, 0.2);

    Collection c_df64(ctx, d_f64, 3), c_di64(ctx, d_i64, 2), c_u8(ctx, k_u8, 2), c_b(ctx, k_b, 3);
    ma_column* s_part0 = import_view(ctx, d_str_a, 0, d_str_a.length);
    ma_column* s_part1 = import_view(ctx, d_str_b, 0, d_str_b.length);
    ma_chunked_column* c_dstr = chunked(ctx, s_part0, {s_part0, s_part1});
    ma_column_release(s_part0);
    ma_column_release(s_part1);

    std::vector<ma_chunked_column*> cols{c_df64.handle, c_dstr, c_di64.handle, c_u8.handle, c_b.handle};
    RootSchema root(cols);
    ma_table* tbl = nullptr;
    CHECK(ma_table_create(ctx, &root.root, cols.data(), cols.size(), rows, &tbl) == MA_OK);

    const std::vector<std::vector<ma_sort_key>> dict_sets = {
        {{0, MA_SORT_ASCENDING, 0}, {1, MA_SORT_DESCENDING, 0}, {3, MA_SORT_ASCENDING, 0}, {4, MA_SORT_DESCENDING, 0}},
        {{2, MA_SORT_DESCENDING, 0}, {0, MA_SORT_DESCENDING, 0}, {3, MA_SORT_DESCENDING, 0}},
    };
    for (size_t s = 0; s < dict_sets.size(); ++s) {
        for (const uint32_t placement : {uint32_t{MA_NULLS_AT_END}, uint32_t{MA_NULLS_AT_START}}) {
            current = "narrow multikey dict sort set " + std::to_string(s) + " place " + std::to_string(placement);
            const auto before = counters(ctx);
            CHECK(both<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
                return ma_table_sort_indices(ctx, tbl, dict_sets[s].data(),
                                             static_cast<int64_t>(dict_sets[s].size()), placement, run, out);
            }) == MA_OK);
            CHECK(counters(ctx).gpu_command_buffers - before.gpu_command_buffers == 2u);
        }
    }
    ma_table_release(tbl);
    ma_chunked_release(c_dstr);
}
void phase4_fused_project_and_filter_expr(ma_context* ctx) {
    // 1. Single-pass multi-output projection (float64/float32 IEEE-754 specials, casts,
    // IF_ELSE, COALESCE, IS_NULL/IS_VALID on UTF-8, FixedList, Struct, Null):
    // 8 computed outputs in 1 single CB and 1 single kernel dispatch, with 0 host fills on warm repeat.
    const int64_t rows = 16387;
    Source s_f64 = fixed("g", rows, 0.15, 24);
    Source s_f32 = fixed("f", rows, 0.15, 24);
    Source s_i64 = fixed("l", rows, 0.15, 32);
    Source s_i32 = fixed("i", rows, 0.0, 32); // non-null fallback for COALESCE
    Source s_b = boolean(rows, 0.2);
    Source s_str = binary_source("u", rows, 0.25);
    Source s_flist = fixed_list(2, rows, 0.2, fixed("s", rows * 2, 0.1));
    Source s_null = null_type(rows);

    Collection c_f64(ctx, s_f64, 3), c_f32(ctx, s_f32, 2), c_i64(ctx, s_i64, 2), c_i32(ctx, s_i32, 1),
        c_b(ctx, s_b, 2), c_str(ctx, s_str, 2), c_flist(ctx, s_flist, 2), c_null(ctx, s_null, 1);
    std::vector<ma_chunked_column*> cols{c_f64.handle, c_f32.handle, c_i64.handle, c_i32.handle,
                                         c_b.handle,   c_str.handle, c_flist.handle, c_null.handle};
    RootSchema root(cols);
    ma_table* tbl = nullptr;
    CHECK(ma_table_create(ctx, &root.root, cols.data(), cols.size(), rows, &tbl) == MA_OK);

    uint64_t three_f64 = 0;
    const double d3 = 3.0;
    std::memcpy(&three_f64, &d3, 8);
    uint64_t seven_f64 = 0;
    const double d7 = 7.0;
    std::memcpy(&seven_f64, &d7, 8);

    const ma_expr_node nodes[] = {
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 0, -1, 0, {0, 0}},              // 0: f64
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 1, -1, 0, {0, 0}},              // 1: f32
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 2, -1, 0, {0, 0}},              // 2: i64
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 3, -1, 0, {0, 0}},              // 3: i32 (valid)
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 4, -1, 0, {0, 0}},              // 4: bool
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 5, -1, 0, {0, 0}},              // 5: utf8
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 6, -1, 0, {0, 0}},              // 6: fixed_list
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 7, -1, 0, {0, 0}},              // 7: null
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_SCALAR_FLOAT64, 0, -1, -1, three_f64, {0, 0}}, // 8: 3.0
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_DIV, 0, 0, 8, 0, {0, 0}},                  // 9: f64 / 3.0
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_CAST_FLOAT64, 0, 1, -1, 0, {0, 0}},        // 10: f64(f32)
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_ADD, 0, 9, 10, 0, {0, 0}},                 // 11: out0 f64
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_SCALAR_FLOAT64, 0, -1, -1, seven_f64, {0, 0}}, // 12: 7.0
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_CAST_FLOAT32, 0, 12, -1, 0, {0, 0}},       // 13: 7.0f
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_DIV, 0, 1, 13, 0, {0, 0}},                 // 14: f32 / 7.0f
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_CAST_FLOAT32, 0, 9, -1, 0, {0, 0}},        // 15: f32(f64/3)
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_SUB, 0, 14, 15, 0, {0, 0}},                // 16: out1 f32
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_IS_NULL, 0, 5, -1, 0, {0, 0}},             // 17: out2 str is_null
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_IS_VALID, 0, 6, -1, 0, {0, 0}},            // 18: flist is_valid
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_IS_VALID, 0, 7, -1, 0, {0, 0}},            // 19: null is_valid (all false)
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_OR, 0, 18, 19, 0, {0, 0}},                 // 20: out3 bool
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_CAST_INT64, 0, 3, -1, 0, {0, 0}},          // 21: i64(i32) (valid)
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COALESCE, 0, 2, 21, 0, {0, 0}},            // 22: out4 coalesce (non-null!)
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_CAST_INT32, 0, 22, -1, 0, {0, 0}},         // 23: out5 wrap cast_int32
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_SCALAR_BOOL, 0, -1, -1, 1, {0, 0}},        // 24: true
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_CAST_BOOL, 0, 0, -1, 0, {0, 0}},           // 25: bool(f64)
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_IF_ELSE, 0, 4, 25, 24, {0, 0}},            // 26: out6 if_else
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_MUL, 0, 0, 9, 0, {0, 0}},                  // 27: out7 f64 * (f64/3)
    };
    const int64_t out_nodes[8] = {11, 16, 17, 20, 22, 23, 26, 27};
    const char* out_names[8] = {"o0", "o1", "o2", "o3", "o4", "o5", "o6", "o7"};
    const ma_project_options wrap_opts{sizeof(ma_project_options), MA_ARROW_ABI_VERSION, MA_OVERFLOW_WRAP, 0, {0, 0}};

    current = "phase4 multi-output fused project";
    CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
        return ma_table_project(ctx, tbl, nodes, std::size(nodes), out_nodes, out_names, 8, &wrap_opts, run, out);
    }) == MA_OK);

    // Warm repeat: 8 computed outputs in 1 single CB, 1 single dispatch, 0 host_fill_bytes!
    {
        const auto before = counters(ctx);
        ma_table* gpu_out = nullptr;
        CHECK(ma_table_project(ctx, tbl, nodes, std::size(nodes), out_nodes, out_names, 8, &wrap_opts, MA_EXECUTION_GPU,
                               &gpu_out) == MA_OK);
        const auto after = counters(ctx);
        CHECK(after.gpu_command_buffers - before.gpu_command_buffers == 1u);
        CHECK(after.gpu_dispatches - before.gpu_dispatches == 1u);
        CHECK(after.host_fill_bytes == before.host_fill_bytes);
        ma_table_release(gpu_out);
    }

    // 2. Guarded IF_ELSE short-circuits checked divide-by-zero in dead branch!
    {
        const ma_project_options checked_opts{
            sizeof(ma_project_options), MA_ARROW_ABI_VERSION, MA_OVERFLOW_CHECKED, 0, {0, 0}};
        const ma_expr_node div_nodes[] = {
            {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 3, -1, 0, {0, 0}},       // 0: i32 (includes 0)
            {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_SCALAR_INT64, 0, -1, -1, 0, {0, 0}}, // 1: 0 (widens with i32? cast first)
            {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_CAST_INT64, 0, 0, -1, 0, {0, 0}},   // 2: i64(col3)
            {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_NE, 0, 2, 1, 0, {0, 0}},            // 3: col3 != 0
            {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_SCALAR_INT64, 0, -1, -1, 1000, {0, 0}}, // 4: 1000
            {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_DIV, 0, 4, 2, 0, {0, 0}},           // 5: 1000 / col3
            {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_IF_ELSE, 0, 3, 5, 1, {0, 0}},       // 6: col3 != 0 ? 1000/col3 : 0
        };
        const int64_t guarded_out = 6;
        const int64_t unguarded_out = 5;
        const char* qname = "q";
        current = "phase4 guarded checked division";
        CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
            return ma_table_project(ctx, tbl, div_nodes, std::size(div_nodes), &guarded_out, &qname, 1, &checked_opts,
                                    run, out);
        }) == MA_OK);
        current = "phase4 unguarded checked division error";
        CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
            return ma_table_project(ctx, tbl, div_nodes, std::size(div_nodes), &unguarded_out, &qname, 1, &checked_opts,
                                    run, out);
        }) == MA_EINVAL);
    }

    // 3. Fused ma_table_filter_expr & ma_table_count_expr:
    // Compound multi-column filter on an 8-column fixed-width table executes in 2 CBs (count_expr in 1 CB).
    ma_table_release(tbl);

    std::vector<std::unique_ptr<Collection>> fw_storage;
    std::vector<ma_chunked_column*> fw_cols;
    const char* fw_formats[8] = {"g", "f", "l", "i", "s", "c", "b", "I"};
    for (int c = 0; c < 8; ++c) {
        Source src = c == 6 ? boolean(rows, 0.2) : fixed(fw_formats[c], rows, c % 2 == 0 ? 0.15 : 0.0, 24);
        fw_storage.push_back(std::make_unique<Collection>(ctx, src, 1));
        fw_cols.push_back(fw_storage.back()->handle);
    }
    RootSchema fw_root(fw_cols);
    ma_table* fw_tbl = nullptr;
    CHECK(ma_table_create(ctx, &fw_root.root, fw_cols.data(), fw_cols.size(), rows, &fw_tbl) == MA_OK);

    uint64_t zero_f64 = 0;
    const ma_expr_node fexpr_nodes[] = {
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 0, -1, 0, {0, 0}},               // 0: f64
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 2, -1, 0, {0, 0}},               // 1: i64
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 6, -1, 0, {0, 0}},               // 2: bool
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_CAST_FLOAT64, 0, 1, -1, 0, {0, 0}},         // 3: f64(i64)
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_ADD, 0, 0, 3, 0, {0, 0}},                   // 4: f64 + f64(i64)
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_SCALAR_FLOAT64, 0, -1, -1, zero_f64, {0, 0}}, // 5: 0.0
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_GT, 0, 4, 5, 0, {0, 0}},                    // 6: sum > 0.0
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_AND, 0, 6, 2, 0, {0, 0}},                   // 7: (sum > 0.0) & bool
    };
    const ma_project_options checked_opts{
        sizeof(ma_project_options), MA_ARROW_ABI_VERSION, MA_OVERFLOW_CHECKED, 0, {0, 0}};

    for (const uint32_t sel : {uint32_t{MA_NULL_SELECTION_DROP}, uint32_t{MA_NULL_SELECTION_EMIT_NULL}}) {
        current = "phase4 filter_expr 8-col mode " + std::to_string(sel);
        const auto before = counters(ctx);
        CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
            return ma_table_filter_expr(ctx, fw_tbl, fexpr_nodes, std::size(fexpr_nodes), 7, sel, &checked_opts, run,
                                        out);
        }) == MA_OK);
        CHECK(counters(ctx).gpu_command_buffers - before.gpu_command_buffers == 2u);
    }

    // Verify ma_table_count_expr matches CPU in 1 CB and 1 dispatch.
    {
        uint64_t cpu_cnt = 0, gpu_cnt = 0;
        CHECK(ma_table_count_expr(ctx, fw_tbl, fexpr_nodes, std::size(fexpr_nodes), 7, &checked_opts, MA_EXECUTION_CPU,
                                  &cpu_cnt) == MA_OK);
        const auto before = counters(ctx);
        CHECK(ma_table_count_expr(ctx, fw_tbl, fexpr_nodes, std::size(fexpr_nodes), 7, &checked_opts, MA_EXECUTION_GPU,
                                  &gpu_cnt) == MA_OK);
        const auto after = counters(ctx);
        CHECK(cpu_cnt == gpu_cnt);
        CHECK(after.gpu_command_buffers - before.gpu_command_buffers == 1u);
        CHECK(after.gpu_dispatches - before.gpu_dispatches == 1u);
    }

    // Also verify single-integer-column fast path in ma_table_filter_expr & ma_table_count_expr.
    {
        const ma_expr_node int_pred_nodes[] = {
            {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 3, -1, 0, {0, 0}},        // 0: i32
            {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_CAST_INT64, 0, 0, -1, 0, {0, 0}},    // 1: i64(i32)
            {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_SCALAR_INT64, 0, -1, -1, 5, {0, 0}}, // 2: 5
            {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_GE, 0, 1, 2, 0, {0, 0}},             // 3: i32 >= 5
        };
        current = "phase4 filter_expr int fast path";
        const auto before = counters(ctx);
        CHECK(both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
            return ma_table_filter_expr(ctx, fw_tbl, int_pred_nodes, 4, 3, MA_NULL_SELECTION_DROP, &checked_opts, run,
                                        out);
        }) == MA_OK);
        CHECK(counters(ctx).gpu_command_buffers - before.gpu_command_buffers == 2u);

        uint64_t cpu_cnt = 0, gpu_cnt = 0;
        CHECK(ma_table_count_expr(ctx, fw_tbl, int_pred_nodes, 4, 3, &checked_opts, MA_EXECUTION_CPU, &cpu_cnt) ==
              MA_OK);
        CHECK(ma_table_count_expr(ctx, fw_tbl, int_pred_nodes, 4, 3, &checked_opts, MA_EXECUTION_GPU, &gpu_cnt) ==
              MA_OK);
        CHECK(cpu_cnt == gpu_cnt);
    }

    ma_table_release(fw_tbl);
}

// Expression DAGs as flat node lists, for the spill cases below.
struct Dag {
    std::vector<ma_expr_node> nodes;
    int64_t add(uint32_t op, int64_t lhs, int64_t rhs, uint64_t bits = 0) {
        nodes.push_back({sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, op, 0, lhs, rhs, bits, {0, 0}});
        return static_cast<int64_t>(nodes.size()) - 1;
    }
    int64_t column(int64_t index) { return add(MA_EXPR_COLUMN, index, -1); }
    int64_t i64(int64_t value) { return add(MA_EXPR_SCALAR_INT64, -1, -1, static_cast<uint64_t>(value)); }
    int64_t f64(double value) {
        uint64_t raw;
        std::memcpy(&raw, &value, 8);
        return add(MA_EXPR_SCALAR_FLOAT64, -1, -1, raw);
    }
    int64_t boolean(bool value) { return add(MA_EXPR_SCALAR_BOOL, -1, -1, value ? 1u : 0u); }
    int64_t if_else(int64_t condition, int64_t then_node, int64_t else_node) {
        return add(MA_EXPR_IF_ELSE, condition, then_node, static_cast<uint64_t>(else_node));
    }
    // node + step, depth times: deep enough chains exceed one stage's 64 instructions.
    int64_t chain(int64_t node, int64_t step, int depth) {
        for (int i = 0; i < depth; ++i) node = add(MA_EXPR_ADD, node, step);
        return node;
    }
    int64_t size() const { return static_cast<int64_t>(nodes.size()); }
};
Source doubles(const std::vector<double>& values) {
    Source source{"g", static_cast<int64_t>(values.size()), 8};
    source.values.resize(values.size() * 8);
    std::memcpy(source.values.data(), values.data(), values.size() * 8);
    return source;
}
Source int64s(const std::vector<int64_t>& values) {
    Source source{"l", static_cast<int64_t>(values.size()), 8};
    source.values.resize(values.size() * 8);
    std::memcpy(source.values.data(), values.data(), values.size() * 8);
    return source;
}
void set_null(Source& source, int64_t row) {
    if (source.validity.empty()) source.validity = bits(source.length, 0.0);
    source.validity[static_cast<size_t>(row / 8)] &= static_cast<uint8_t>(~(1u << (row % 8)));
}
bool is_valid(const Source& source, int64_t row) {
    return source.validity.empty() || ((source.validity[static_cast<size_t>(row / 8)] >> (row % 8)) & 1u) != 0;
}
// A table over sources (in pieces), the first `strict` of them non-nullable root fields.
struct SpillTable {
    std::vector<std::unique_ptr<Collection>> owned;
    std::vector<ma_column*> strict_columns;
    std::vector<ma_chunked_column*> strict_fields;
    ma_table* table = nullptr;
    SpillTable(ma_context* ctx, const std::vector<Source>& sources, int pieces, size_t strict = 0) {
        std::vector<ma_chunked_column*> fields;
        for (size_t index = 0; index < sources.size(); ++index) {
            if (index < strict) {
                View view;
                Fixture* root = view.add(sources[index], 0, sources[index].length);
                root->schema.flags = 0;
                strict_columns.push_back(import(ctx, *root));
                strict_fields.push_back(chunked(ctx, strict_columns.back(), {strict_columns.back()}));
                fields.push_back(strict_fields.back());
            } else {
                owned.push_back(std::make_unique<Collection>(ctx, sources[index], pieces));
                fields.push_back(owned.back()->handle);
            }
        }
        RootSchema root(fields);
        CHECK(ma_table_create(ctx, &root.root, fields.data(), static_cast<int64_t>(fields.size()),
                              sources.front().length, &table) == MA_OK);
    }
    ~SpillTable() {
        ma_table_release(table);
        for (auto* field : strict_fields) ma_chunked_release(field);
        for (auto* column : strict_columns) ma_column_release(column);
    }
    SpillTable(const SpillTable&) = delete;
};
// count_expr on both routes; both must succeed with the same count, or fail
// with the same status and message. Returns the CPU status.
ma_status both_counts(ma_context* ctx, ma_table* table, const Dag& dag, int64_t predicate,
                      const ma_project_options& options, uint64_t* count = nullptr) {
    uint64_t cpu = ~uint64_t{0}, gpu = ~uint64_t{0};
    const ma_status cpu_status =
        ma_table_count_expr(ctx, table, dag.nodes.data(), dag.size(), predicate, &options, MA_EXECUTION_CPU, &cpu);
    const std::string cpu_message = cpu_status ? diagnostic(ctx) : "";
    const ma_status gpu_status =
        ma_table_count_expr(ctx, table, dag.nodes.data(), dag.size(), predicate, &options, MA_EXECUTION_GPU, &gpu);
    const std::string gpu_message = gpu_status ? diagnostic(ctx) : "";
    if (cpu_status != gpu_status || cpu_message != gpu_message || (cpu_status == MA_OK && cpu != gpu)) {
        std::fprintf(stderr, "[%s] count CPU %d '%s' %llu / GPU %d '%s' %llu\n", current.c_str(), cpu_status,
                     cpu_message.c_str(), (unsigned long long)cpu, gpu_status, gpu_message.c_str(),
                     (unsigned long long)gpu);
        CHECK(false);
    }
    if (count) *count = cpu;
    ++comparisons;
    return cpu_status;
}
// both<> for an expression filter or projection; `message` receives the
// failure text (both<> checks that the routes agree on it).
ma_status both_filters(ma_context* ctx, ma_table* table, const Dag& dag, int64_t predicate, uint32_t mode,
                       const ma_project_options& options, std::string* message = nullptr) {
    return both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
        const ma_status status =
            ma_table_filter_expr(ctx, table, dag.nodes.data(), dag.size(), predicate, mode, &options, run, out);
        if (status && message) *message = diagnostic(ctx);
        return status;
    });
}
ma_status both_projects(ma_context* ctx, ma_table* table, const Dag& dag, const std::vector<int64_t>& outputs,
                        const ma_project_options& options, std::string* message = nullptr) {
    std::vector<std::string> names;
    for (size_t index = 0; index < outputs.size(); ++index) names.push_back("o" + std::to_string(index));
    std::vector<const char*> name_ptrs;
    for (const auto& name : names) name_ptrs.push_back(name.c_str());
    return both<ma_table>(ctx, [&](ma_execution run, ma_table** out) {
        const ma_status status = ma_table_project(ctx, table, dag.nodes.data(), dag.size(), outputs.data(),
                                                  name_ptrs.data(), static_cast<int64_t>(outputs.size()), &options,
                                                  run, out);
        if (status && message) *message = diagnostic(ctx);
        return status;
    });
}

// Expressions too large for one GPU stage (more than 64 instructions, 16
// registers or 24 inputs) spill subexpressions into temp stages. Temps count
// no nulls into the status words the host reads back, never write into the
// chunk table, and carry their checked-mode errors to the stages reading them,
// so counts, filters, projections and errors match the CPU route at any size.
void phase4_spilled_expression_stages(ma_context* ctx) {
    const ma_project_options checked{sizeof(ma_project_options), MA_ARROW_ABI_VERSION, MA_OVERFLOW_CHECKED, 0, {0, 0}};
    const ma_project_options wrap{sizeof(ma_project_options), MA_ARROW_ABI_VERSION, MA_OVERFLOW_WRAP, 0, {0, 0}};
    const uint32_t modes[] = {MA_NULL_SELECTION_DROP, MA_NULL_SELECTION_EMIT_NULL};

    // 1. A sum over 30 nullable columns (more than 24 inputs): the spilled
    //    prefix's null count used to land in count_expr's selected-row word.
    {
        const int64_t rows = 4099;
        std::vector<Source> sources;
        std::vector<double> sum(static_cast<size_t>(rows), 0.0);
        for (int c = 0; c < 30; ++c) {
            std::vector<double> values(static_cast<size_t>(rows));
            for (auto& value : values) value = static_cast<double>(static_cast<int64_t>(draw(21)) - 10);
            for (int64_t row = 0; row < rows; ++row) sum[static_cast<size_t>(row)] += values[static_cast<size_t>(row)];
            sources.push_back(doubles(values));
            sources.back().validity = bits(rows, 0.02);
        }
        uint64_t expected = 0;
        for (int64_t row = 0; row < rows; ++row) {
            bool valid = true;
            for (const auto& source : sources) valid = valid && is_valid(source, row);
            if (valid && sum[static_cast<size_t>(row)] > 0) ++expected;
        }
        SpillTable wide(ctx, sources, 2);
        Dag dag;
        int64_t acc = dag.column(0);
        for (int c = 1; c < 30; ++c) acc = dag.add(MA_EXPR_ADD, acc, dag.column(c));
        const int64_t predicate = dag.add(MA_EXPR_GT, acc, dag.f64(0.0));
        for (const auto* options : {&checked, &wrap}) {
            current = "spill wide count";
            uint64_t count = 0;
            CHECK(both_counts(ctx, wide.table, dag, predicate, *options, &count) == MA_OK);
            CHECK(count == expected);
            for (const uint32_t mode : modes) {
                current = "spill wide filter mode " + std::to_string(mode);
                CHECK(both_filters(ctx, wide.table, dag, predicate, mode, *options) == MA_OK);
            }
            current = "spill wide project";
            CHECK(both_projects(ctx, wide.table, dag, {acc, predicate}, *options) == MA_OK);
        }
    }

    // 2. emit_null into a non-nullable root after a spill: a predicate valid on
    //    every row used to report an emitted null (the temps' null counts).
    {
        const int64_t rows = 1000;
        std::vector<int64_t> ids(static_cast<size_t>(rows));
        std::iota(ids.begin(), ids.end(), 0);
        Source a = doubles(std::vector<double>(static_cast<size_t>(rows), 1.0));
        Source b = a;
        for (int64_t row = 0; row < 16; ++row) set_null(b, row);
        SpillTable strict(ctx, {int64s(ids), a, b}, 3, 1);
        for (const int depth : {10, 70, 140}) {
            Dag dag;
            const int64_t sum = dag.add(MA_EXPR_ADD, dag.column(1), dag.column(2));
            const int64_t positive = dag.add(MA_EXPR_GT, dag.chain(sum, dag.f64(1.0), depth), dag.f64(0.0));
            const int64_t always = dag.add(MA_EXPR_OR, positive, dag.boolean(true)); // Kleene: valid true
            for (const uint32_t mode : modes) {
                current = "spill emit_null valid depth " + std::to_string(depth) + " mode " + std::to_string(mode);
                CHECK(both_filters(ctx, strict.table, dag, always, mode, checked) == MA_OK);
            }
            uint64_t count = 0;
            current = "spill emit_null count depth " + std::to_string(depth);
            CHECK(both_counts(ctx, strict.table, dag, always, checked, &count) == MA_OK);
            CHECK(count == static_cast<uint64_t>(rows));
            CHECK(both_counts(ctx, strict.table, dag, positive, checked, &count) == MA_OK);
            CHECK(count == static_cast<uint64_t>(rows - 16));
            // A predicate that is null on some rows still reports them.
            current = "spill emit_null null predicate depth " + std::to_string(depth);
            std::string message;
            CHECK(both_filters(ctx, strict.table, dag, positive, MA_NULL_SELECTION_EMIT_NULL, checked, &message) ==
                  MA_EINVAL);
            CHECK(message == "emitted null selection would add a null to a non-nullable root field");
        }
    }

    // 3. No status words to read (float arithmetic, non-nullable results):
    //    temp null counts used to be added into the chunk table bound in the
    //    status buffer's place, here the first input's missing validity.
    {
        const int64_t rows = 100003;
        Source a = doubles(std::vector<double>(static_cast<size_t>(rows), 1.0));
        Source b = a;
        for (int64_t row = 0; row < rows; row += 32) set_null(b, row);
        SpillTable plain(ctx, {a, b}, 1);
        for (const int depth : {10, 70}) {
            Dag dag;
            const int64_t sum = dag.add(MA_EXPR_ADD, dag.column(0), dag.column(1));
            const int64_t deep = dag.chain(sum, dag.f64(1.0), depth);
            const int64_t filled = dag.add(MA_EXPR_COALESCE, deep, dag.f64(-1.0));
            const int64_t positive = dag.add(MA_EXPR_GT, deep, dag.f64(0.0));
            current = "spill no status project depth " + std::to_string(depth);
            CHECK(both_projects(ctx, plain.table, dag, {filled}, wrap) == MA_OK);
            current = "spill no status filter depth " + std::to_string(depth);
            CHECK(both_filters(ctx, plain.table, dag, positive, MA_NULL_SELECTION_DROP, wrap) == MA_OK);
            uint64_t count = 0;
            CHECK(both_counts(ctx, plain.table, dag, positive, wrap, &count) == MA_OK);
            CHECK(count == static_cast<uint64_t>(rows - (rows + 31) / 32));
        }
    }

    // 4. Checked errors in an unselected IF_ELSE branch (or after COALESCE's
    //    first valid operand) are dropped at every DAG size, also when the
    //    branch spills; unguarded errors fail the call at every size.
    {
        const int64_t rows = 4096;
        std::vector<int64_t> a(static_cast<size_t>(rows)), b(static_cast<size_t>(rows)), h(static_cast<size_t>(rows));
        for (int64_t row = 0; row < rows; ++row) {
            a[static_cast<size_t>(row)] = row * 3 + 1;
            b[static_cast<size_t>(row)] = row % 7 == 3 ? 0 : row % 5 + 1;
            h[static_cast<size_t>(row)] = row % 11 == 6 ? (int64_t{1} << 62) : row;
        }
        Source sb = int64s(b);
        set_null(sb, 9);
        SpillTable ints(ctx, {int64s(a), sb, int64s(h)}, 2);
        for (const int depth : {0, 40, 57, 70, 140}) {
            Dag dag;
            const int64_t one = dag.i64(1), zero = dag.i64(0);
            const int64_t col_a = dag.column(0), col_b = dag.column(1), col_h = dag.column(2);
            const int64_t quotient = dag.chain(dag.add(MA_EXPR_DIV, col_a, col_b), one, depth);
            const int64_t nonzero = dag.add(MA_EXPR_NE, col_b, zero);
            const int64_t guarded = dag.if_else(nonzero, quotient, dag.i64(-1));
            const int64_t guarded_else = dag.if_else(dag.add(MA_EXPR_EQ, col_b, zero), dag.i64(-1), quotient);
            const int64_t product = dag.chain(dag.add(MA_EXPR_MUL, col_h, dag.i64(4)), one, depth);
            const int64_t small = dag.add(MA_EXPR_LT, col_h, dag.i64(100000));
            const int64_t guarded_product = dag.if_else(small, product, zero);
            const int64_t fallback = dag.add(MA_EXPR_COALESCE, col_a, quotient);
            const std::string at = " depth " + std::to_string(depth);

            current = "spill guarded division" + at;
            CHECK(both_projects(ctx, ints.table, dag, {guarded, guarded_else, guarded_product, fallback}, checked) ==
                  MA_OK);
            current = "spill unguarded division" + at;
            std::string message;
            CHECK(both_projects(ctx, ints.table, dag, {guarded, quotient}, checked, &message) == MA_EINVAL);
            CHECK(message == "integer division by zero");
            current = "spill unguarded overflow" + at;
            CHECK(both_projects(ctx, ints.table, dag, {product}, checked) == MA_EOVERFLOW);
            current = "spill wrapped division" + at;
            CHECK(both_projects(ctx, ints.table, dag, {quotient, product}, wrap) == MA_OK);

            const int64_t guarded_positive = dag.add(MA_EXPR_GT, guarded, zero);
            const int64_t quotient_positive = dag.add(MA_EXPR_GT, quotient, zero);
            const int64_t product_positive = dag.add(MA_EXPR_GT, guarded_product, zero);
            const int64_t both_guards = dag.add(MA_EXPR_AND, guarded_positive, product_positive);
            for (const uint32_t mode : modes) {
                current = "spill guarded filter" + at + " mode " + std::to_string(mode);
                CHECK(both_filters(ctx, ints.table, dag, both_guards, mode, checked) == MA_OK);
                current = "spill unguarded filter" + at + " mode " + std::to_string(mode);
                CHECK(both_filters(ctx, ints.table, dag, quotient_positive, mode, checked) == MA_EINVAL);
            }
            current = "spill guarded count" + at;
            CHECK(both_counts(ctx, ints.table, dag, both_guards, checked) == MA_OK);
            current = "spill unguarded count" + at;
            CHECK(both_counts(ctx, ints.table, dag, quotient_positive, checked) == MA_EINVAL);
        }
    }

    // 5. Final outputs in two stages that fail on different rows: both routes
    //    report the first failing stage's error, as the CPU route evaluates.
    {
        const int64_t rows = 64;
        std::vector<int64_t> a(static_cast<size_t>(rows)), b(static_cast<size_t>(rows), 1);
        for (int64_t row = 0; row < rows; ++row) a[static_cast<size_t>(row)] = row + 1;
        a[40] = int64_t{1} << 62;
        b[5] = 0;
        SpillTable two(ctx, {int64s(a), int64s(b)}, 1);
        for (const bool overflow_first : {true, false}) {
            Dag dag;
            const int64_t col_a = dag.column(0), col_b = dag.column(1);
            const int64_t overflow = dag.add(MA_EXPR_MUL, col_a, dag.i64(4));
            const int64_t division = dag.add(MA_EXPR_DIV, col_a, col_b);
            std::vector<int64_t> outputs{overflow_first ? overflow : division};
            for (int k = 1; k < 19; ++k) outputs.push_back(dag.add(MA_EXPR_ADD, col_a, dag.i64(k)));
            outputs.push_back(overflow_first ? division : overflow);
            current = std::string("spill two failing stages ") + (overflow_first ? "overflow first" : "division first");
            CHECK(both_projects(ctx, two.table, dag, outputs, checked) == (overflow_first ? MA_EOVERFLOW : MA_EINVAL));
        }
    }
}
} // namespace

int main() {
    ma_context* ctx = gpu_context();
    take_routes(ctx);
    filter_routes(ctx);
    packed_filter_boundaries(ctx);
    packed_filter_bounded_scratch();
    fused_filter_columns(ctx);
    fused_filter_budget_fallback();
    fused_filter_valid_skips_null_scratch();
    fused_filter_budget_sweep();
    direct_filter_validity_contention(ctx);
    direct_filter_bounded_scratch();
    direct_filter_four_widths(ctx);
    direct_filter_four_budget_fallback();
    multichunk_mask_and_many_column_filter(ctx);
    binary_and_list_routes(ctx);
    table_routes(ctx);
    selection_failures(ctx);
    sort_routes(ctx);
    narrow_multikey_sort_packing(ctx);
    invert_routes(ctx);
    steady_state(ctx);
    command_buffer_counts(ctx);
    predicate_filter_routes(ctx);
    predicate_filter_admission();
    scalar_filter_count(ctx);
    filter_count_budget();
    scalar_predicate_count(ctx);
    predicate_count_budget();
    immutable_integer_import();
    abi_v1_table_routes(ctx);
    zero_host_fill_bytes_on_warm_gpu_routes(ctx);
    multikey_sort_fusion_and_budget_fallback(ctx);
    async_shared_event_chaining(ctx);
    phase4_fused_project_and_filter_expr(ctx);
    phase4_spilled_expression_stages(ctx);
    ma_context_release(ctx);
    std::printf("Column GPU routes matched the native CPU routes in %llu comparisons\n",
                static_cast<unsigned long long>(comparisons));
}
