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
#include <sys/wait.h>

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
    std::string format;
    int64_t length = 0;
    uint64_t width = 0;             // fixed bytes per value
    std::vector<uint8_t> validity;  // empty: no bitmap
    std::vector<uint8_t> values;    // fixed payload or Boolean bits
    std::vector<int32_t> offsets;   // utf8
    std::string data;               // utf8
    std::vector<Source> children;
    std::shared_ptr<Source> dictionary;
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
Source strings(int64_t length, double nulls) {
    static const char* words[] = {"", "a", "ab", "b", "\xc3\xa9", "z", "zz"};
    Source source{"u", length};
    source.offsets.push_back(0);
    for (int64_t row = 0; row < length; ++row) {
        source.data += words[draw(7)];
        source.offsets.push_back(static_cast<int32_t>(source.data.size()));
    }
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

// Fixtures over rows [offset, offset + length): struct children keep their full
// extent (Arrow applies a parent's offset to them); dictionaries are whole.
struct View {
    std::vector<std::unique_ptr<Fixture>> nodes;
    Fixture* add(const Source& source, int64_t offset, int64_t length) {
        const void* validity = source.validity.empty() ? nullptr : source.validity.data();
        std::unique_ptr<Fixture> node;
        if (source.format == "n") node = std::make_unique<Fixture>("n", length, std::initializer_list<const void*>{}, length);
        else if (source.format == "+s") node = std::make_unique<Fixture>("+s", length, std::initializer_list<const void*>{validity}, -1);
        else if (source.format == "u")
            node = std::make_unique<Fixture>("u", length, std::initializer_list<const void*>{validity, source.offsets.data(), source.data.data()}, -1);
        else node = std::make_unique<Fixture>(source.format.c_str(), length, std::initializer_list<const void*>{validity, source.values.data()}, -1);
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
        std::fprintf(stderr, "%s present on one route only (CPU %p, GPU %p)\n", what, left, right);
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
    else if (format == "u") {
        same_bytes(a.buffers[1], b.buffers[1], static_cast<uint64_t>(a.length + 1) * 4);
        const int32_t end = a.length ? at<int32_t>(a.buffers[1], a.length) : 0;
        same_bytes(a.buffers[2], b.buffers[2], static_cast<uint64_t>(end));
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

// With no selected rows this budget fits the old packed route but not both
// additional fused buffers. The operation must retry the three-batch route.
void fused_filter_budget_fallback() {
    const auto page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    const int64_t length = 262144;
    const auto capacity = [page](uint64_t bytes) { return (bytes + 64 + page - 1) / page * page; };
    const uint64_t words = (static_cast<uint64_t>(length) + 31) / 32;
    const uint64_t tiles = (words + 1023) / 1024;
    // Inputs, two chunk tables, counts, words, positions, scan sums/flag,
    // and the minimum global-index allocation (the mask selects no rows).
    const uint64_t budget = capacity(length * 8) + capacity((length + 7) / 8) + 2 * capacity(48) +
        capacity(words * 8) + capacity(words * 4) + capacity((words + 1) * 8) +
        capacity((tiles + 1) * 8) + capacity(4) + capacity(8);
    auto* ctx = gpu_context(MA_BUFFER_METAL, budget);
    Source source = fixed("l", length, 0.0);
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

// Fixed-width single-chunk tables use two batches for up to four columns.
// Five columns and non-fixed layouts keep the established three-batch path.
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
                    CHECK(after.gpu_command_buffers - before.gpu_command_buffers == (num_columns <= 4 ? 2u : 3u));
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
            const uint64_t expected = (!test.split_key && test.columns <= 4) || test.all_payloads_valid ? 2 : 3;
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
    Source text = strings(30, 0.1);
    ma_column* words = import_view(ctx, text, 0, 30);
    Source order = fixed("l", 5, 0.0);
    for (int64_t row = 0; row < 5; ++row) std::memcpy(order.values.data() + row * 8, &row, 8);
    ma_column* take_order = import_view(ctx, order, 0, 5);
    gpu_refuses<ma_column>(ctx, [&](ma_execution run, ma_column** out) {
        return ma_column_take(ctx, words, take_order, run, out);
    }, MA_ENOTSUP, "GPU selection supports fixed-width, Boolean, null and struct columns");
    ma_column_release(words);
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
    // Null counts; gathers.
    CHECK(committed([&] { return ma_chunked_combine(ctx, values.handle, MA_EXECUTION_GPU, &column); }) == 2);
    ma_column_release(column);
    // One record encode, then two command buffers per radix key: the 64-bit
    // value key, and with nulls a class key.
    CHECK(committed([&] { return ma_chunked_sort_indices(ctx, values.handle, 0, 0, MA_EXECUTION_GPU, &column); }) == 5);
    ma_column_release(column);
    CHECK(committed([&] { return ma_chunked_sort_indices(ctx, complete.handle, 0, 0, MA_EXECUTION_GPU, &column); }) == 3);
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
    std::array<ma_predicate_options, 12> options_batch;
    std::array<const ma_predicate_options*, options_batch.size()> pointers;
    for (size_t i = 0; i < pointers.size(); ++i) {
        options_batch[i] = options;
        options_batch[i].scalar_bits = static_cast<uint64_t>(static_cast<int64_t>(i) - 1);
        pointers[i] = &options_batch[i];
    }
    const auto check = [&](const std::vector<ma_column*>& chunks, uint64_t expected, bool nonempty) {
        auto* key = chunked(ctx, tiny, chunks);
        uint64_t count = UINT64_MAX;
        const auto before = counters(ctx);
        CHECK(ma_chunked_count_where(ctx, key, &options, MA_EXECUTION_GPU, &count) == MA_OK && count == expected);
        const auto after = counters(ctx);
        CHECK(after.gpu_operations == before.gpu_operations + 1);
        CHECK(after.gpu_dispatches == before.gpu_dispatches + nonempty);
        CHECK(after.gpu_command_buffers == before.gpu_command_buffers + nonempty);
        // Run both small-batch and histogram paths under shader validation,
        // including omitted all-null values and hundreds of sub-word tails.
        for (const size_t n : {size_t{2}, size_t{8}, pointers.size()}) {
            std::vector<uint64_t> cpu(n, UINT64_MAX), gpu(n, UINT64_MAX);
            CHECK(ma_chunked_count_where_many(ctx, key, pointers.data(), n, MA_EXECUTION_CPU, cpu.data()) == MA_OK);
            const auto start = counters(ctx);
            CHECK(ma_chunked_count_where_many(ctx, key, pointers.data(), n, MA_EXECUTION_GPU, gpu.data()) == MA_OK);
            CHECK(cpu == gpu && gpu.front() == expected);
            if (n > 2) CHECK(gpu.back() == 0);
            const auto end = counters(ctx);
            CHECK(end.gpu_dispatches == start.gpu_dispatches + nonempty);
            CHECK(end.gpu_command_buffers == start.gpu_command_buffers + nonempty);
        }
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
        if (!extra) {
            const ma_predicate_options* batch[]{&options, &options};
            uint64_t counts[]{111, 222};
            CHECK(ma_chunked_count_where_many(ctx, key, batch, 2, MA_EXECUTION_GPU, counts) == MA_EOOM);
            CHECK(counts[0] == 111 && counts[1] == 222);
            CHECK(same_accounting(before, memory(ctx)));
        }
        ma_chunked_release(key);
        ma_column_release(column);
        ma_context_release(ctx);
    }
}

void membership_single_batch(ma_context* ctx) {
    const auto run = [&](const std::vector<int64_t>& probe_values, const std::vector<int64_t>& build_values,
                         const std::vector<uint8_t>& probe_valid, const std::vector<uint8_t>& build_valid,
                         bool sparse) {
        const auto initial = memory(ctx);
        Fixture left("l", static_cast<int64_t>(probe_values.size()),
                     {probe_valid.empty() ? nullptr : probe_valid.data(), probe_values.data()},
                     probe_valid.empty() ? 0 : -1);
        Fixture right("l", static_cast<int64_t>(build_values.size()),
                      {build_valid.empty() ? nullptr : build_valid.data(), build_values.data()},
                      build_valid.empty() ? 0 : -1);
        Fixture empty("l", 0, {nullptr, nullptr});
        auto* l = import(ctx, left);
        auto* r = import(ctx, right);
        auto* blank = import(ctx, empty);
        auto* probe = chunked(ctx, l, {blank, l, blank});
        auto* build = chunked(ctx, r, {blank, r, blank});
        const auto valid = [](const std::vector<uint8_t>& mask, size_t row) {
            return mask.empty() || (mask[row / 8] & (1u << (row % 8)));
        };
        for (uint32_t nulls_equal : {0u, 1u}) {
            const ma_left_join_options options{sizeof(options), MA_ARROW_ABI_VERSION, nulls_equal, 0, {0, 0}};
            std::vector<uint8_t> expected((probe_values.size() + 7) / 8);
            for (size_t i = 0; i < probe_values.size(); ++i) {
                for (size_t j = 0; j < build_values.size(); ++j) {
                    const bool pv = valid(probe_valid, i), bv = valid(build_valid, j);
                    if ((pv && bv && probe_values[i] == build_values[j]) || (!pv && !bv && nulls_equal)) {
                        expected[i / 8] |= static_cast<uint8_t>(1u << (i % 8));
                        break;
                    }
                }
            }
            ma_column *cpu = nullptr, *gpu = nullptr;
            CHECK(ma_chunked_membership_i64_with_options(ctx, probe, build, &options, MA_EXECUTION_CPU, &cpu) == MA_OK);
            const auto before = counters(ctx);
            CHECK(ma_chunked_membership_i64_with_options(ctx, probe, build, &options, MA_EXECUTION_GPU, &gpu) == MA_OK);
            const auto after = counters(ctx);
            const auto commands = after.gpu_command_buffers - before.gpu_command_buffers;
            const auto dispatches = after.gpu_dispatches - before.gpu_dispatches;
            if (probe_values.empty()) CHECK(commands == 0 && dispatches == 0);
            else if (!sparse) CHECK(commands == 1 && dispatches == (build_values.empty() ? 1u : 2u));
            else CHECK(commands > 1 && dispatches > 2);
            same_column(cpu, gpu);
            {
                Export out;
                CHECK(ma_column_export(gpu, &out.array, &out.schema) == MA_OK);
                CHECK(std::string_view(out.schema.format) == "b" && out.schema.flags == 0);
                CHECK(out.array.null_count == 0 && out.array.offset == 0 && !out.array.buffers[0]);
                same_bytes(out.array.buffers[1], expected.empty() ? nullptr : expected.data(), expected.size(), "membership bits and tail");
            }
            ma_column_release(cpu);
            ma_column_release(gpu);
            ++comparisons;
        }
        ma_chunked_release(probe);
        ma_chunked_release(build);
        for (auto* column : {l, r, blank}) ma_column_release(column);
        CHECK(same_accounting(initial, memory(ctx)));
    };
    for (size_t rows : {0u, 1u, 7u, 8u, 9u, 31u, 32u, 33u, 255u, 256u, 257u}) {
        std::vector<int64_t> probe(rows);
        for (size_t i = 0; i < rows; ++i) probe[i] = static_cast<int64_t>(i % 11) - 1;
        std::vector<uint8_t> pv((rows + 7) / 8, 0xff);
        if (rows) pv[0] &= 0xfe;
        // Invalid slots contain out-of-domain words; they must not trigger the
        // sparse retry. Repeated nulls and repeated valid keys are both legal.
        run(probe, {0, 2, 2, INT64_MIN, 4, INT64_MAX, 6, 6}, pv, {0xd7}, false);
    }
    run({0, 1, 2}, {}, {}, {}, false);
    run({}, {INT64_MIN, INT64_MAX}, {}, {}, true);
    run(std::vector<int64_t>(17, 999), std::vector<int64_t>(9, INT64_MIN), {0, 0, 0}, {0, 0}, false);
    run({0, INT64_MIN, INT64_MAX, 7, INT64_MIN, 99, 2, 7, 0},
        {INT64_MAX, INT64_MIN, INT64_MIN, 7, 7, 0, INT64_MAX}, {0xfe, 0xff}, {0xfe}, true);
}

void membership_batch_budget() {
    const uint64_t page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    for (bool sparse : {false, true}) {
        bool saw_success = false, saw_failure = false, saw_retry_failure = false;
        // The sparse sorter needs a larger peak than the speculative dense
        // attempt. A tiny build would not exercise failure after its first wait.
        std::vector<int64_t> p(257, sparse ? INT64_MIN : 2), b(4097, sparse ? INT64_MIN : 2);
        auto* sizing = gpu_context();
        Fixture sizing_left("l", p.size(), {nullptr, p.data()}), sizing_right("l", b.size(), {nullptr, b.data()});
        auto* sl = import(sizing, sizing_left);
        auto* sr = import(sizing, sizing_right);
        const uint64_t inputs = memory(sizing).owned_bytes;
        ma_column_release(sl);
        ma_column_release(sr);
        ma_context_release(sizing);
        for (uint64_t extra = 0; extra <= 32; ++extra) {
            auto* ctx = gpu_context(MA_BUFFER_METAL, inputs + extra * page);
            Fixture left("l", p.size(), {nullptr, p.data()}), right("l", b.size(), {nullptr, b.data()});
            auto* l = import(ctx, left);
            auto* r = import(ctx, right);
            auto* probe = chunked(ctx, l, {l});
            auto* build = chunked(ctx, r, {r});
            const ma_left_join_options options{sizeof(options), MA_ARROW_ABI_VERSION, 0, 0, {0, 0}};
            auto* const sentinel = reinterpret_cast<ma_column*>(uintptr_t{0x40});
            auto* output = sentinel;
            const auto before = memory(ctx);
            const auto started = counters(ctx);
            const auto status = ma_chunked_membership_i64_with_options(ctx, probe, build, &options, MA_EXECUTION_GPU, &output);
            const auto commands = counters(ctx).gpu_command_buffers - started.gpu_command_buffers;
            CHECK(status == MA_OK || status == MA_EOOM);
            if (status == MA_OK) {
                saw_success = true;
                CHECK(output != sentinel);
                if (!sparse) CHECK(commands == 1);
                ma_column_release(output);
            } else {
                saw_failure = true;
                CHECK(output == sentinel);
                if (!sparse) CHECK(commands == 0); // every dense allocation precedes submission
                if (sparse && commands) saw_retry_failure = true;
            }
            CHECK(same_accounting(before, memory(ctx)) && memory(ctx).scratch_bytes == 0);
            ma_chunked_release(probe);
            ma_chunked_release(build);
            ma_column_release(l);
            ma_column_release(r);
            ma_context_release(ctx);
        }
        CHECK(saw_success && saw_failure);
        if (sparse) CHECK(saw_retry_failure);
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

void check_large_integer_snapshot(ma_context* ctx, bool from_cache) {
    // Offset plus an uneven tail exercises the last stripe. Overwrite the
    // producer in its release callback to verify the whole copy has joined.
    constexpr size_t rows = (13u << 20) + 137, offset = 5;
    std::vector<uint8_t> source(rows + offset);
    for (size_t i = 0; i < source.size(); ++i)
        source[i] = static_cast<uint8_t>(i * 37 + (i >> 16) + from_cache);
    const std::vector<uint8_t> expected(source.begin() + offset, source.end());
    Fixture input("C", rows, {nullptr, source.data()});
    input.array.offset = offset;
    input.array.private_data = &source;
    input.array.release = [](ArrowArray* array) {
        auto& bytes = *static_cast<std::vector<uint8_t>*>(array->private_data);
        std::fill(bytes.begin(), bytes.end(), 0);
        array->release = nullptr;
    };
    const ma_arrow_import_options never{sizeof(never), MA_ARROW_ABI_VERSION, MA_COPY_NEVER,
                                        0, MA_ARROW_MAX_CHUNKS, INT64_MAX, {0, 0}};
    ma_column* column = nullptr;
    CHECK(ma_column_import_for_execution(ctx, &input.array, &input.schema, &never,
                                         MA_EXECUTION_GPU, &column) == MA_ENOTSUP);
    CHECK(!column && input.array.release && input.schema.release);
    const auto before = counters(ctx);
    CHECK(ma_column_import_for_execution(ctx, &input.array, &input.schema, nullptr,
                                         MA_EXECUTION_GPU, &column) == MA_OK);
    CHECK(column && !input.array.release && !input.schema.release);
    CHECK(info(column).copied_bytes == rows);
    const auto after = counters(ctx);
    CHECK(after.native_allocations - before.native_allocations == (from_cache ? 0u : 1u));
    CHECK(after.cached_reuses - before.cached_reuses == (from_cache ? 1u : 0u));
    Export out;
    CHECK(ma_column_export(column, &out.array, &out.schema) == MA_OK);
    CHECK(out.array.offset == 0 && out.array.length == static_cast<int64_t>(rows));
    CHECK(std::memcmp(out.array.buffers[1], expected.data(), rows) == 0);
    ma_column* retained = nullptr;
    CHECK(ma_column_import_for_execution(ctx, &out.array, &out.schema, &never,
                                         MA_EXECUTION_GPU, &retained) == MA_OK);
    CHECK(info(retained).copied_bytes == 0);
    ma_column_release(retained);
    ma_column_release(column);
}

void large_integer_snapshot(ma_context* ctx) {
    CHECK(ma_context_trim(ctx) == MA_OK);
    check_large_integer_snapshot(ctx, false);
    check_large_integer_snapshot(ctx, true);
}

void prepared_dimension_fork_guard(ma_context* ctx) {
    Fixture type("l", 0, {nullptr, nullptr});
    ma_chunked_column* empty = nullptr;
    CHECK(ma_chunked_create(ctx, &type.schema, nullptr, 0, &empty) == MA_OK);
    ma_prepared_dimension* dimension = nullptr;
    CHECK(ma_prepare_dimension_i64(ctx, empty, empty, &dimension) == MA_OK);
    ma_chunked_release(empty);
    const auto child = fork();
    CHECK(child >= 0);
    if (!child) {
        alarm(5);
        // A new context avoids the inherited-context guard and exercises the
        // prepared handle's own PID guard before touching any Metal resource.
        auto* fresh = gpu_context(MA_BUFFER_CPU);
        ma_column* outputs[4]{};
        CHECK(ma_chunked_fused_star_prepared_i64(fresh, nullptr, nullptr, dimension, 0,
                                                 outputs, outputs+1, outputs+2, outputs+3) == MA_ESTATE);
        ma_prepared_dimension_release(dimension);
        ma_context_release(fresh);
        _exit(0);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    ma_prepared_dimension_release(dimension);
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
} // namespace

int main() {
    ma_context* ctx = gpu_context();
    take_routes(ctx);
    filter_routes(ctx);
    packed_filter_boundaries(ctx);
    packed_filter_bounded_scratch();
    fused_filter_columns(ctx);
    fused_filter_budget_fallback();
    fused_filter_budget_sweep();
    direct_filter_validity_contention(ctx);
    direct_filter_bounded_scratch();
    direct_filter_four_widths(ctx);
    direct_filter_four_budget_fallback();
    table_routes(ctx);
    selection_failures(ctx);
    sort_routes(ctx);
    invert_routes(ctx);
    steady_state(ctx);
    command_buffer_counts(ctx);
    predicate_filter_routes(ctx);
    predicate_filter_admission();
    scalar_filter_count(ctx);
    filter_count_budget();
    scalar_predicate_count(ctx);
    predicate_count_budget();
    membership_single_batch(ctx);
    membership_batch_budget();
    large_integer_snapshot(ctx);
    immutable_integer_import();
    prepared_dimension_fork_guard(ctx);
    ma_context_release(ctx);
    std::printf("Column GPU routes matched the native CPU routes in %llu comparisons\n",
                static_cast<unsigned long long>(comparisons));
}
