#include "ma_arrow.h"

#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "Arrow stream failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

static ma_context* context(uint64_t limit = 1 << 20) {
    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = MA_BUFFER_CPU;
    options.memory_limit_bytes = limit;
    ma_context* out = nullptr;
    CHECK(ma_context_create(&options, &out) == MA_OK);
    return out;
}
static ma_memory_info memory(ma_context* ctx) {
    ma_memory_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_memory_info(ctx, &info) == MA_OK);
    return info;
}
static ma_chunked_info info(const ma_chunked_column* column) {
    ma_chunked_info result{};
    result.struct_size = sizeof(result);
    result.abi_version = MA_ARROW_ABI_VERSION;
    CHECK(ma_chunked_get_info(column, &result) == MA_OK);
    return result;
}
static ma_arrow_import_options options(uint64_t chunks, int64_t rows) {
    ma_arrow_import_options result{};
    result.struct_size = sizeof(result);
    result.abi_version = MA_ARROW_ABI_VERSION;
    result.copy_policy = MA_COPY_AUTO;
    result.max_chunks = chunks;
    result.max_rows = rows;
    return result;
}
static std::string metadata(const std::string& value) {
    std::string result;
    auto word = [&](int32_t number) { result.append(reinterpret_cast<const char*>(&number), sizeof(number)); };
    const std::string key = "ARROW:extension:metadata";
    word(1);
    word(static_cast<int32_t>(key.size()));
    result += key;
    word(static_cast<int32_t>(value.size()));
    result += value;
    return result;
}

struct Producer {
    std::vector<std::vector<int64_t>> chunks;
    std::string meta = metadata(std::string("crs\0edge", 8));
    std::string name = "coordinates";
    size_t cursor = 0;
    int schema_calls = 0, next_calls = 0, schema_releases = 0, array_releases = 0, stream_releases = 0;
    int fail_schema = 0, fail_next_at = -1, error_code = EIO;
    std::string error;
};
struct SchemaOwner { Producer* producer; std::string meta, name; };
struct ArrayOwner { Producer* producer; std::vector<int64_t> values; std::array<const void*, 2> buffers; };
static void release_schema(ArrowSchema* schema) {
    auto* owner = static_cast<SchemaOwner*>(schema->private_data);
    ++owner->producer->schema_releases;
    owner->producer->error = "release overwrote producer error";
    schema->release = nullptr;
    schema->private_data = nullptr;
    delete owner;
}
static void release_array(ArrowArray* array) {
    auto* owner = static_cast<ArrayOwner*>(array->private_data);
    ++owner->producer->array_releases;
    owner->producer->error = "release overwrote producer error";
    array->release = nullptr;
    array->private_data = nullptr;
    delete owner;
}
static int get_schema(ArrowArrayStream* stream, ArrowSchema* out) {
    auto& producer = *static_cast<Producer*>(stream->private_data);
    ++producer.schema_calls;
    if (producer.fail_schema) {
        producer.error = "original schema failure";
        return producer.error_code;
    }
    auto owner = std::make_unique<SchemaOwner>(SchemaOwner{&producer, producer.meta, producer.name});
    *out = ArrowSchema{"l", owner->name.c_str(), owner->meta.data(), ARROW_FLAG_NULLABLE,
                       0, nullptr, nullptr, release_schema, owner.get()};
    owner.release();
    return 0;
}
static int get_next(ArrowArrayStream* stream, ArrowArray* out) {
    auto& producer = *static_cast<Producer*>(stream->private_data);
    ++producer.next_calls;
    if (static_cast<int>(producer.cursor) == producer.fail_next_at) {
        producer.error = "original stream failure";
        return producer.error_code;
    }
    if (producer.cursor == producer.chunks.size()) { *out = ArrowArray{}; return 0; }
    auto owner = std::make_unique<ArrayOwner>();
    owner->producer = &producer;
    owner->values.push_back(-999); // Every batch is a nonzero physical slice, even empties.
    const auto& values = producer.chunks[producer.cursor++];
    owner->values.insert(owner->values.end(), values.begin(), values.end());
    owner->buffers = {nullptr, owner->values.data()};
    *out = ArrowArray{static_cast<int64_t>(values.size()), 0, 1, 2, 0, owner->buffers.data(),
                      nullptr, nullptr, release_array, owner.get()};
    owner.release();
    return 0;
}
static const char* get_error(ArrowArrayStream* stream) {
    return static_cast<Producer*>(stream->private_data)->error.c_str();
}
static void release_stream(ArrowArrayStream* stream) {
    ++static_cast<Producer*>(stream->private_data)->stream_releases;
    stream->release = nullptr;
}
static ArrowArrayStream stream(Producer& producer) {
    return {get_schema, get_next, get_error, release_stream, &producer};
}
static ma_column* column(ma_context* ctx, const std::vector<int64_t>& values, const std::string& meta) {
    Producer producer;
    producer.chunks = {values};
    producer.meta = meta;
    auto source = stream(producer);
    ArrowSchema schema{};
    ArrowArray array{};
    CHECK(source.get_schema(&source, &schema) == 0);
    CHECK(source.get_next(&source, &array) == 0);
    ma_column* result = nullptr;
    CHECK(ma_column_import(ctx, &array, &schema, nullptr, &result) == MA_OK);
    CHECK(!array.release && !schema.release && producer.schema_releases == 1 && producer.array_releases == 1);
    source.release(&source);
    return result;
}
static void values_equal(const ArrowArray& array, const std::vector<int64_t>& expected) {
    CHECK(array.release && array.length == static_cast<int64_t>(expected.size()) && array.offset == 0);
    if (!expected.empty()) CHECK(std::memcmp(array.buffers[1], expected.data(), expected.size() * sizeof(int64_t)) == 0);
}
static void dummy_array_release(ArrowArray*) {}
static void dummy_schema_release(ArrowSchema*) {}

static void collection_and_independent_exports() {
    auto* ctx = context();
    const auto meta = metadata(std::string("crs\0edge", 8));
    const std::vector<std::vector<int64_t>> values{{}, {7, 8}, {}, {9}, {}};
    std::vector<ma_column*> chunks;
    for (const auto& data : values) chunks.push_back(column(ctx, data, meta));
    ArrowSchema schema{};
    CHECK(ma_column_export_schema(chunks[0], &schema) == MA_OK);
    ma_chunked_column* collection = nullptr;
    CHECK(ma_chunked_create(ctx, &schema, chunks.data(), chunks.size(), &collection) == MA_OK);
    schema.release(&schema);
    for (auto* chunk : chunks) ma_column_release(chunk);
    CHECK(info(collection).length == 3 && info(collection).num_chunks == 5);
    const std::array<int64_t, 6> offsets{0, 0, 2, 2, 3, 3};
    for (size_t index = 0; index < offsets.size(); ++index) {
        int64_t out = -1;
        CHECK(ma_chunked_chunk_offset(collection, index, &out) == MA_OK && out == offsets[index]);
    }
    for (int64_t index : {-1, 6}) {
        int64_t unchanged = 67;
        CHECK(ma_chunked_chunk_offset(collection, index, &unchanged) == MA_EINVAL && unchanged == 67);
    }
    for (int64_t index : {-1, 5}) {
        auto* unchanged = reinterpret_cast<ma_column*>(uintptr_t(1));
        CHECK(ma_chunked_get_chunk(collection, index, &unchanged) == MA_EINVAL);
        CHECK(unchanged == reinterpret_cast<ma_column*>(uintptr_t(1)));
    }
    ma_column* retained = nullptr;
    CHECK(ma_chunked_get_chunk(collection, 1, &retained) == MA_OK);
    ArrowArrayStream first{}, second{};
    CHECK(ma_chunked_export_stream(collection, &first) == MA_OK);
    CHECK(ma_chunked_export_stream(collection, &second) == MA_OK);
    CHECK(first.private_data != second.private_data);
    ma_chunked_retain(collection);
    ma_chunked_release(collection);
    ma_chunked_release(collection);
    ma_context_release(ctx);

    ArrowSchema first_schema{}, second_schema{};
    CHECK(first.get_schema(&first, &first_schema) == 0);
    CHECK(first.get_schema(&first, &second_schema) == 0);
    CHECK(first_schema.private_data != second_schema.private_data);
    CHECK(std::memcmp(first_schema.metadata, meta.data(), meta.size()) == 0);
    ArrowSchema occupied_schema{};
    occupied_schema.release = dummy_schema_release;
    CHECK(first.get_schema(&first, &occupied_schema) == EINVAL);
    CHECK(occupied_schema.release == dummy_schema_release);
    ArrowArray occupied{};
    occupied.release = dummy_array_release;
    occupied.length = 123;
    CHECK(first.get_next(&first, &occupied) == EINVAL);
    CHECK(occupied.release == dummy_array_release && occupied.length == 123);
    const char* error = first.get_last_error(&first);
    CHECK(error && std::strstr(error, "empty"));
    CHECK(std::strcmp(error, first.get_last_error(&first)) == 0);
    ArrowArray empty{}, kept{};
    CHECK(first.get_next(&first, &empty) == 0);
    values_equal(empty, {}); // The failed request did not advance this cursor.
    empty.release(&empty);
    CHECK(first.get_next(&first, &kept) == 0);
    values_equal(kept, {7, 8});
    first.release(&first);
    CHECK(!first.release);
    for (const auto& data : values) {
        ArrowArray result{};
        CHECK(second.get_next(&second, &result) == 0);
        values_equal(result, data);
        result.release(&result);
    }
    for (int repeat = 0; repeat < 2; ++repeat) {
        ArrowArray eof{};
        eof.length = 123;
        CHECK(second.get_next(&second, &eof) == 0 && !eof.release && eof.length == 0);
    }
    second.release(&second);
    values_equal(kept, {7, 8}); // Array and schemas outlive both streams and the context.
    ArrowArray moved = kept;
    kept.release = nullptr;
    moved.release(&moved);
    ArrowSchema moved_schema = second_schema;
    second_schema.release = nullptr;
    moved_schema.release(&moved_schema);
    first_schema.release(&first_schema);
    ArrowArray retained_array{};
    ArrowSchema retained_schema{};
    CHECK(ma_column_export(retained, &retained_array, &retained_schema) == MA_OK);
    ma_column_release(retained);
    values_equal(retained_array, {7, 8});
    retained_array.release(&retained_array);
    retained_schema.release(&retained_schema);
}

static void strict_schema_and_zero_chunks() {
    auto* ctx = context();
    auto* original = column(ctx, {}, metadata("one"));
    auto* different = column(ctx, {}, metadata("two"));
    ArrowSchema schema{};
    CHECK(ma_column_export_schema(original, &schema) == MA_OK);
    ma_column* chunks[]{original, different};
    auto* unchanged = reinterpret_cast<ma_chunked_column*>(uintptr_t(1));
    CHECK(ma_chunked_create(ctx, &schema, chunks, 2, &unchanged) == MA_EINVAL);
    CHECK(unchanged == reinterpret_cast<ma_chunked_column*>(uintptr_t(1)));
    // Reject before dereferencing entries or reserving unbounded control vectors.
    auto* inaccessible_chunks = reinterpret_cast<ma_column* const*>(uintptr_t(1));
    const auto before_limit = memory(ctx).total_bytes;
    CHECK(ma_chunked_create(ctx, &schema, inaccessible_chunks,
                            static_cast<int64_t>(MA_ARROW_MAX_CHUNKS) + 1, &unchanged) == MA_EOOM);
    CHECK(unchanged == reinterpret_cast<ma_chunked_column*>(uintptr_t(1)));
    CHECK(memory(ctx).total_bytes == before_limit && memory(ctx).reserved_bytes == 0);
    auto* other_context = context();
    CHECK(ma_chunked_create(other_context, &schema, chunks, 1, &unchanged) == MA_EINVAL);
    ma_context_release(other_context);
    ma_chunked_column* zero = nullptr;
    CHECK(ma_chunked_create(ctx, &schema, nullptr, 0, &zero) == MA_OK);
    CHECK(info(zero).length == 0 && info(zero).num_chunks == 0);
    ArrowArrayStream exported{};
    CHECK(ma_chunked_export_stream(zero, &exported) == MA_OK);
    ma_chunked_release(zero);
    ma_column_release(original);
    ma_column_release(different);
    schema.release(&schema);
    ArrowSchema preserved{};
    CHECK(exported.get_schema(&exported, &preserved) == 0);
    const auto expected = metadata("one");
    CHECK(std::memcmp(preserved.metadata, expected.data(), expected.size()) == 0);
    ArrowArray eof{};
    CHECK(exported.get_next(&exported, &eof) == 0 && !eof.release);
    exported.release(&exported);
    preserved.release(&preserved);
    CHECK(memory(ctx).total_bytes == 0);
    ma_context_release(ctx);
}

static void stream_snapshot_and_limits() {
    auto* ctx = context();
    Producer producer;
    producer.chunks = {{}, {1, 2}, {}, {3}, {}};
    auto source = stream(producer);
    ma_chunked_column* result = nullptr;
    auto limits = options(5, 3);
    CHECK(ma_chunked_import_stream(ctx, &source, &limits, &result) == MA_OK);
    CHECK(source.release && producer.stream_releases == 0);
    CHECK(producer.array_releases == 5 && producer.schema_releases == 1 && producer.next_calls == 6);
    CHECK(info(result).length == 3 && info(result).num_chunks == 5);
    source.release(&source);
    ArrowArrayStream snapshot{};
    CHECK(ma_chunked_export_stream(result, &snapshot) == MA_OK);
    ma_chunked_release(result);
    for (const auto& values : producer.chunks) {
        ArrowArray array{};
        CHECK(snapshot.get_next(&snapshot, &array) == 0);
        values_equal(array, values);
        array.release(&array);
    }
    snapshot.release(&snapshot);
    CHECK(memory(ctx).total_bytes == 0);

    for (bool chunk_limit : {false, true}) {
        Producer rejected;
        rejected.chunks = chunk_limit ? std::vector<std::vector<int64_t>>{{}, {}, {}} :
                                       std::vector<std::vector<int64_t>>{{1}, {2}};
        auto input = stream(rejected);
        auto bound = chunk_limit ? options(2, 0) : options(5, 1);
        auto* unchanged = reinterpret_cast<ma_chunked_column*>(uintptr_t(1));
        CHECK(ma_chunked_import_stream(ctx, &input, &bound, &unchanged) == MA_EOOM);
        CHECK(unchanged == reinterpret_cast<ma_chunked_column*>(uintptr_t(1)));
        CHECK(rejected.next_calls == (chunk_limit ? 3 : 2));
        CHECK(rejected.array_releases == rejected.next_calls && rejected.schema_releases == 1);
        CHECK(input.release && rejected.stream_releases == 0);
        CHECK(memory(ctx).total_bytes == 0 && memory(ctx).reserved_bytes == 0);
        input.release(&input);
    }
    Producer zero;
    auto input = stream(zero);
    limits = options(0, 0);
    CHECK(ma_chunked_import_stream(ctx, &input, &limits, &result) == MA_OK);
    CHECK(info(result).length == 0 && info(result).num_chunks == 0 && zero.schema_releases == 1);
    ma_chunked_release(result);
    input.release(&input);
    // NEVER admits only this context's own exports: a foreign chunk fails the
    // import at that chunk, releasing what the stream returned.
    Producer never;
    never.chunks = {{1, 2}};
    input = stream(never);
    limits = options(10, 10);
    limits.copy_policy = MA_COPY_NEVER;
    auto* unchanged = reinterpret_cast<ma_chunked_column*>(uintptr_t(1));
    CHECK(ma_chunked_import_stream(ctx, &input, &limits, &unchanged) == MA_ENOTSUP);
    CHECK(unchanged == reinterpret_cast<ma_chunked_column*>(uintptr_t(1)));
    CHECK(never.schema_calls == 1 && never.next_calls == 1 && never.schema_releases == 1);
    CHECK(never.array_releases == 1 && !never.stream_releases);
    CHECK(memory(ctx).owned_bytes == 0 && memory(ctx).reserved_bytes == 0);
    input.release(&input);
    ma_context_release(ctx);
}

static void failure_cleanup_and_error_lifetime() {
    auto* probe = context();
    auto* one = column(probe, {1, 2, 3}, metadata("size"));
    ma_column_info size{};
    size.struct_size = sizeof(size);
    size.abi_version = MA_ARROW_ABI_VERSION;
    CHECK(ma_column_get_info(one, &size) == MA_OK && size.owned_capacity_bytes > 0);
    ma_column_release(one);
    ma_context_release(probe);
    auto* tight = context(size.owned_capacity_bytes);
    Producer budget;
    budget.chunks = {{1, 2, 3}, {4, 5, 6}};
    auto input = stream(budget);
    auto* unchanged = reinterpret_cast<ma_chunked_column*>(uintptr_t(1));
    CHECK(ma_chunked_import_stream(tight, &input, nullptr, &unchanged) == MA_EOOM);
    CHECK(unchanged == reinterpret_cast<ma_chunked_column*>(uintptr_t(1)));
    CHECK(budget.next_calls == 2 && budget.array_releases == 2 && budget.schema_releases == 1);
    CHECK(memory(tight).total_bytes == 0 && memory(tight).reserved_bytes == 0);
    input.release(&input);
    ma_context_release(tight);

    auto* ctx = context();
    for (bool schema_failure : {false, true}) {
        Producer producer;
        producer.chunks = {{17}, {18}};
        producer.fail_schema = schema_failure;
        producer.fail_next_at = schema_failure ? -1 : 1;
        producer.error_code = schema_failure ? ENOMEM : EIO;
        input = stream(producer);
        CHECK(ma_chunked_import_stream(ctx, &input, nullptr, &unchanged) == (schema_failure ? MA_EOOM : MA_EBACKEND));
        CHECK(unchanged == reinterpret_cast<ma_chunked_column*>(uintptr_t(1)));
        char diagnostic[1024]{};
        CHECK(ma_context_error_copy(ctx, diagnostic, sizeof(diagnostic)) == MA_OK);
        CHECK(std::strstr(diagnostic, schema_failure ? "original schema failure" : "original stream failure"));
        CHECK(!std::strstr(diagnostic, "overwrote"));
        CHECK(producer.schema_releases == (schema_failure ? 0 : 1));
        CHECK(producer.array_releases == (schema_failure ? 0 : 1));
        CHECK(!producer.stream_releases && input.release && memory(ctx).total_bytes == 0);
        input.release(&input);
    }
    ma_context_release(ctx);
}

static void release_null_schema(ArrowSchema* value) { value->release = nullptr; }
static void release_null_array(ArrowArray* value) { value->release = nullptr; }
static void cumulative_overflow_and_fork() {
    auto* ctx = context();
    std::array<ma_column*, 2> chunks{};
    for (size_t index = 0; index < chunks.size(); ++index) {
        const int64_t length = index ? 1 : std::numeric_limits<int64_t>::max();
        ArrowSchema schema{"n", nullptr, nullptr, ARROW_FLAG_NULLABLE, 0, nullptr, nullptr, release_null_schema, nullptr};
        ArrowArray array{length, length, 0, 0, 0, nullptr, nullptr, nullptr, release_null_array, nullptr};
        CHECK(ma_column_import(ctx, &array, &schema, nullptr, &chunks[index]) == MA_OK);
    }
    ArrowSchema schema{};
    CHECK(ma_column_export_schema(chunks[0], &schema) == MA_OK);
    auto* unchanged = reinterpret_cast<ma_chunked_column*>(uintptr_t(1));
    CHECK(ma_chunked_create(ctx, &schema, chunks.data(), chunks.size(), &unchanged) == MA_EOVERFLOW);
    CHECK(unchanged == reinterpret_cast<ma_chunked_column*>(uintptr_t(1)));
    ma_chunked_column* collection = nullptr;
    CHECK(ma_chunked_create(ctx, &schema, chunks.data() + 1, 1, &collection) == MA_OK);
    schema.release(&schema);
    for (auto* value : chunks) ma_column_release(value);
    ArrowArrayStream exported{};
    CHECK(ma_chunked_export_stream(collection, &exported) == MA_OK);
    const auto child = fork();
    CHECK(child >= 0);
    if (!child) {
        alarm(5);
        ma_chunked_info untouched{};
        untouched.length = 456;
        CHECK(ma_chunked_get_info(collection, &untouched) == MA_ESTATE && untouched.length == 456);
        ArrowArray output{};
        output.length = 789;
        CHECK(exported.get_next(&exported, &output) == EIO && output.length == 789 && !output.release);
        CHECK(std::strstr(exported.get_last_error(&exported), "fork"));
        auto* fresh = context();
        CHECK(ma_chunked_import_stream(fresh, &exported, nullptr, &unchanged) == MA_ESTATE);
        CHECK(unchanged == reinterpret_cast<ma_chunked_column*>(uintptr_t(1)));
        ma_context_release(fresh);
        exported.release(&exported);
        CHECK(exported.release); // Inherited release is deliberately a no-op.
        ma_chunked_release(collection);
        _exit(0);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    exported.release(&exported);
    ma_chunked_release(collection);
    CHECK(memory(ctx).total_bytes == 0);
    ma_context_release(ctx);
}

static ma_column_info chunk_info(ma_chunked_column* collection, int64_t index) {
    ma_column* chunk = nullptr;
    CHECK(ma_chunked_get_chunk(collection, index, &chunk) == MA_OK);
    ma_column_info result{};
    result.struct_size = sizeof(result);
    result.abi_version = MA_ARROW_ABI_VERSION;
    CHECK(ma_column_get_info(chunk, &result) == MA_OK);
    ma_column_release(chunk);
    return result;
}
static void counted_stream_import_contract() {
    auto* ctx = context();
    for (bool empty : {false, true}) {
        Producer producer;
        if (!empty) producer.chunks = {{}, {1, 2}, {}, {3}, {}};
        auto input = stream(producer);
        ma_chunked_column* result = nullptr;
        uint64_t copied = 0xabcdef;
        CHECK(ma_chunked_import_stream_with_copy_count(ctx, &input, nullptr, &result, &copied) == MA_OK);
        CHECK(copied == (empty ? 0u : 24u));
        CHECK(info(result).num_chunks == (empty ? 0 : 5));
        CHECK(producer.array_releases == (empty ? 0 : 5) && producer.schema_releases == 1);
        CHECK(input.release && producer.stream_releases == 0);
        uint64_t summed = 0;
        for (int64_t i = 0; i < info(result).num_chunks; ++i) summed += chunk_info(result, i).copied_bytes;
        CHECK(copied == summed);
        input.release(&input);
        ma_chunked_release(result);
        CHECK(memory(ctx).owned_bytes == 0 && memory(ctx).reserved_bytes == 0);
    }
    // Invalid output locations fail before touching the producer.
    Producer invalid;
    invalid.chunks = {{1}};
    auto input = stream(invalid);
    auto* unchanged = reinterpret_cast<ma_chunked_column*>(uintptr_t(1));
    uint64_t count = 0xabcdef;
    CHECK(ma_chunked_import_stream_with_copy_count(ctx, &input, nullptr, nullptr, &count) == MA_EINVAL);
    CHECK(ma_chunked_import_stream_with_copy_count(ctx, &input, nullptr, &unchanged, nullptr) == MA_EINVAL);
    CHECK(ma_chunked_import_stream_with_copy_count(ctx, &input, nullptr, &unchanged,
        reinterpret_cast<uint64_t*>(&unchanged)) == MA_EINVAL);
    CHECK(unchanged == reinterpret_cast<ma_chunked_column*>(uintptr_t(1)) && count == 0xabcdef);
    CHECK(invalid.schema_calls == 0 && invalid.next_calls == 0);
    input.release(&input);

    // Even after an earlier chunk copied successfully, neither output changes.
    for (int failure = 0; failure < 5; ++failure) {
        Producer producer;
        producer.chunks = {{1, 2}, {}, {3, 4}};
        auto source = stream(producer);
        auto limits = options(10, 10);
        ma_status expected = MA_EOOM;
        if (failure == 0) limits.max_rows = 3;
        else if (failure == 1) limits.max_chunks = 1;
        else if (failure == 2) { producer.fail_next_at = 1; expected = MA_EBACKEND; }
        else if (failure == 3) { producer.fail_schema = 1; expected = MA_EBACKEND; }
        else { limits.reserved[0] = 1; expected = MA_EINVAL; }
        CHECK(ma_chunked_import_stream_with_copy_count(ctx, &source, &limits, &unchanged, &count) == expected);
        CHECK(unchanged == reinterpret_cast<ma_chunked_column*>(uintptr_t(1)) && count == 0xabcdef);
        CHECK(source.release && producer.stream_releases == 0);
        CHECK(producer.array_releases == static_cast<int>(producer.cursor));
        CHECK(memory(ctx).owned_bytes == 0 && memory(ctx).reserved_bytes == 0);
        source.release(&source);
    }
    ma_context_release(ctx);
    auto* tight = context(1);
    Producer budget;
    budget.chunks = {{1, 2}};
    auto limited = stream(budget);
    CHECK(ma_chunked_import_stream_with_copy_count(tight, &limited, nullptr, &unchanged, &count) == MA_EOOM);
    CHECK(unchanged == reinterpret_cast<ma_chunked_column*>(uintptr_t(1)) && count == 0xabcdef);
    CHECK(budget.array_releases == 1 && budget.schema_releases == 1 && !budget.stream_releases);
    CHECK(memory(tight).owned_bytes == 0 && memory(tight).reserved_bytes == 0);
    limited.release(&limited);
    ma_context_release(tight);
}
// Each chunk of an exported stream is recognized on its own: the context's own
// exports come back without copies (also under NEVER); another context copies.
static void own_stream_reimport_is_zero_copy() {
    auto* ctx = context();
    const auto meta = metadata("own");
    const std::vector<std::vector<int64_t>> values{{1, 2, 3}, {}, {4}};
    std::vector<ma_column*> chunks;
    for (const auto& data : values) chunks.push_back(column(ctx, data, meta));
    ArrowSchema schema{};
    CHECK(ma_column_export_schema(chunks[0], &schema) == MA_OK);
    ma_chunked_column* collection = nullptr;
    CHECK(ma_chunked_create(ctx, &schema, chunks.data(), chunks.size(), &collection) == MA_OK);
    schema.release(&schema);
    for (auto* chunk : chunks) ma_column_release(chunk);
    const auto before = memory(ctx);
    for (const bool counted : {false, true}) for (const uint32_t policy : {MA_COPY_AUTO, MA_COPY_NEVER}) {
        ArrowArrayStream exported{};
        CHECK(ma_chunked_export_stream(collection, &exported) == MA_OK);
        auto limits = options(10, 10);
        limits.copy_policy = policy;
        ma_chunked_column* again = nullptr;
        uint64_t copied = 0xabcdef;
        CHECK((counted ? ma_chunked_import_stream_with_copy_count(ctx, &exported, &limits, &again, &copied)
                       : ma_chunked_import_stream(ctx, &exported, &limits, &again)) == MA_OK);
        CHECK(copied == (counted ? 0u : 0xabcdefu));
        exported.release(&exported);
        CHECK(info(again).length == 4 && info(again).num_chunks == 3);
        for (int64_t index = 0; index < 3; ++index) CHECK(chunk_info(again, index).copied_bytes == 0);
        CHECK(memory(ctx).owned_bytes == before.owned_bytes && memory(ctx).allocation_count == before.allocation_count);
        ArrowArrayStream back{};
        CHECK(ma_chunked_export_stream(again, &back) == MA_OK);
        for (const auto& data : values) {
            ArrowArray chunk{};
            CHECK(back.get_next(&back, &chunk) == 0);
            values_equal(chunk, data);
            chunk.release(&chunk);
        }
        back.release(&back);
        ma_chunked_release(again);
    }
    auto* other = context();
    ArrowArrayStream exported{};
    CHECK(ma_chunked_export_stream(collection, &exported) == MA_OK);
    auto limits = options(10, 10);
    limits.copy_policy = MA_COPY_NEVER;
    auto* unchanged = reinterpret_cast<ma_chunked_column*>(uintptr_t(1));
    CHECK(ma_chunked_import_stream(other, &exported, &limits, &unchanged) == MA_ENOTSUP);
    CHECK(unchanged == reinterpret_cast<ma_chunked_column*>(uintptr_t(1)));
    CHECK(memory(other).owned_bytes == 0 && memory(other).reserved_bytes == 0);
    exported.release(&exported);
    CHECK(ma_chunked_export_stream(collection, &exported) == MA_OK);
    limits.copy_policy = MA_COPY_AUTO;
    ma_chunked_column* copied = nullptr;
    uint64_t copied_bytes = 0;
    CHECK(ma_chunked_import_stream_with_copy_count(other, &exported, &limits, &copied, &copied_bytes) == MA_OK);
    CHECK(copied_bytes == 32);
    exported.release(&exported);
    CHECK(chunk_info(copied, 0).copied_bytes == 24 && chunk_info(copied, 2).copied_bytes == 8);
    ma_chunked_release(copied);
    ma_context_release(other);
    ma_chunked_release(collection);
    CHECK(memory(ctx).owned_bytes == 0);
    ma_context_release(ctx);
}

int main() {
    collection_and_independent_exports();
    strict_schema_and_zero_chunks();
    stream_snapshot_and_limits();
    failure_cleanup_and_error_lifetime();
    counted_stream_import_contract();
    own_stream_reimport_is_zero_copy();
    cumulative_overflow_and_fork();
    std::puts("S1 chunk collections and Arrow streams: ownership, empties, bounds, rollback and fork guards passed");
}
