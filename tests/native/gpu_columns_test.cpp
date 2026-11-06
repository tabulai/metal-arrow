// Column, chunk and table GPU routes against the native CPU routes. Every case
// runs on the CPU route and then forced on the GPU; outputs must match as
// exported Arrow trees (schema, logical buffer bytes, retained dictionaries)
// with the same column accounting, and failures must match in status and
// message. Contexts poison unwritten output; ctest also runs this under the
// Metal API and shader validators.
#include "arrow_test_support.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string_view>

namespace {
std::mt19937_64 rng(20261022);
uint64_t draw(uint64_t bound) { return bound ? rng() % bound : 0; }
uint64_t comparisons = 0;
std::string current; // the case under test, for failure reports

ma_context* gpu_context(uint32_t kind = MA_BUFFER_METAL) {
    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = kind;
    options.flags = MA_CONTEXT_POISON_UNWRITTEN;
    options.memory_limit_bytes = 4ull << 30;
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
} // namespace

int main() {
    ma_context* ctx = gpu_context();
    take_routes(ctx);
    filter_routes(ctx);
    table_routes(ctx);
    selection_failures(ctx);
    sort_routes(ctx);
    invert_routes(ctx);
    steady_state(ctx);
    command_buffer_counts(ctx);
    ma_context_release(ctx);
    std::printf("Column GPU routes matched the native CPU routes in %llu comparisons\n",
                static_cast<unsigned long long>(comparisons));
}
