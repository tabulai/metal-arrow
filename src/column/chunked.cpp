#include "ma/detail/column.hpp"
#include "ma/detail/stream.hpp"

#include <atomic>
#include <limits>
#include <string>
#include <unistd.h>

using ma::detail::ArrayData;
using ma::detail::Error;
using ma::detail::Schema;

struct ma_chunked_column {
    std::atomic<uint64_t> refs{1};
    pid_t pid = getpid();
    ma_context* context;
    std::shared_ptr<const Schema> schema;
    std::vector<std::shared_ptr<const ArrayData>> chunks;
    std::vector<int64_t> offsets{0};

    ma_chunked_column(ma_context* ctx, std::shared_ptr<const Schema> type)
        : context(ctx), schema(std::move(type)) { ma_context_retain(context); }
    ~ma_chunked_column() { ma_context_release(context); }
};

namespace {
template<class Function>
ma_status chunked_api(const ma_chunked_column* column, Function&& function) noexcept {
    if (!column) return MA_EINVAL;
    if (column->pid != getpid()) return MA_ESTATE;
    return ma::detail::api(column->context, std::forward<Function>(function));
}

void append(ma_chunked_column& column, std::shared_ptr<const ArrayData> chunk) {
    if (!chunk || !chunk->schema || !ma::detail::equal_schema(*column.schema, *chunk->schema))
        throw Error(MA_EINVAL, "chunk schema differs from collection schema");
    if (chunk->length < 0) throw Error(MA_EINVAL, "negative chunk length");
    if (chunk->length > std::numeric_limits<int64_t>::max() - column.offsets.back())
        throw Error(MA_EOVERFLOW, "cumulative chunk row count exceeds int64");
    if (column.chunks.size() == static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        column.chunks.size() == column.chunks.max_size() || column.offsets.size() == column.offsets.max_size())
        throw Error(MA_EOVERFLOW, "chunk count exceeds representable collection size");
    const int64_t end = column.offsets.back() + chunk->length;
    column.chunks.push_back(std::move(chunk));
    column.offsets.push_back(end);
}

struct StreamOwner : ma::detail::StreamState {
    ma_chunked_column* column;
    size_t next = 0;
    explicit StreamOwner(ma_chunked_column* value) : column(value) { ma_chunked_retain(column); }
    ~StreamOwner() { ma_chunked_release(column); }
};
template<class Function> int stream_api(ArrowArrayStream* stream, Function&& function) noexcept {
    return ma::detail::stream_call<StreamOwner>(stream, std::forward<Function>(function));
}
int stream_schema(ArrowArrayStream* stream, ArrowSchema* out) noexcept {
    return stream_api(stream, [&](StreamOwner& owner) {
        ma::detail::export_schema(owner.column->schema, out);
    });
}
int stream_next(ArrowArrayStream* stream, ArrowArray* out) noexcept {
    return stream_api(stream, [&](StreamOwner& owner) {
        if (!out || out->release) throw Error(MA_EINVAL, "stream array output must be empty");
        if (owner.next == owner.column->chunks.size()) {
            *out = ArrowArray{};
            return;
        }
        ma::detail::export_array(owner.column->chunks[owner.next], out);
        ++owner.next; // Failed exports must not advance the cursor.
    });
}
// These are independently returned roots. Never release the caller's stream.
template<class Root> struct ReturnedRoot {
    Root value{};
    ~ReturnedRoot() noexcept {
        if (value.release) {
            try { value.release(&value); } catch (...) {}
        }
    }
};
[[noreturn]] void producer_error(ArrowArrayStream* stream, int code, const char* operation) {
    // Copy before any schema/array release callback can invalidate the message.
    const char* message = stream->get_last_error(stream);
    size_t size = 0;
    if (message) while (size < 1024 && message[size]) ++size;
    std::string copied = operation;
    copied += " failed: ";
    if (message && size) copied.append(message, size);
    else copied += "producer returned errno " + std::to_string(code);
    throw Error(ma::detail::errno_status(code), copied);
}
} // namespace

namespace ma::detail {
ChunkedView chunked_data(const ma_chunked_column* column, ma_context* expected) {
    if (!column) throw Error(MA_EINVAL, "null chunked column");
    if (column->pid != getpid()) throw Error(MA_ESTATE, "inherited chunked column is unusable after fork");
    check_context(expected);
    if (column->context != expected) throw Error(MA_EINVAL, "chunked column belongs to another context");
    return {column->schema, &column->chunks, &column->offsets};
}
ChunkedPtr make_chunked(ma_context* context, std::shared_ptr<const Schema> schema,
                        std::vector<std::shared_ptr<const ArrayData>> chunks) {
    check_context(context);
    if (chunks.size() > MA_ARROW_MAX_CHUNKS)
        throw Error(MA_EOOM, "chunk collection exceeds native control-allocation limit");
    ChunkedPtr result(new ma_chunked_column(context, std::move(schema)));
    result->chunks.reserve(chunks.size());
    result->offsets.reserve(chunks.size() + 1);
    for (auto& chunk : chunks) append(*result, std::move(chunk));
    return result;
}
ChunkedPtr import_stream_chunks(ma_context* context, ArrowArrayStream* stream,
                                const ma_arrow_import_options* options, bool record_batches) {
    if (!stream || !stream->release || !stream->get_schema || !stream->get_next || !stream->get_last_error)
        throw Error(MA_EINVAL, "invalid Arrow stream or output");
    if (stream->release == stream_release<StreamOwner>) {
        auto* owner = stream_owner<StreamOwner>(stream);
        if (!owner) throw Error(MA_EINVAL, "invalid native Arrow stream owner");
        if (owner->pid != getpid()) throw Error(MA_ESTATE, "inherited Arrow stream is unusable after fork");
    }
    // Chunks are recognized one by one: under MA_COPY_NEVER the first chunk
    // that is not an unmodified export of context fails the import.
    const auto limits = import_options(options);
    ReturnedRoot<ArrowSchema> source_schema;
    const int schema_status = stream->get_schema(stream, &source_schema.value);
    if (schema_status) producer_error(stream, schema_status, "get_schema");
    ChunkedPtr result(new ma_chunked_column(context, clone_schema(&source_schema.value)));
    if (record_batches && (result->schema->layout.kind != LayoutKind::Struct || result->schema->dictionary))
        throw Error(MA_EINVAL, "table stream requires a struct record batch schema");
    for (;;) {
        ReturnedRoot<ArrowArray> source;
        const int next_status = stream->get_next(stream, &source.value);
        if (next_status) producer_error(stream, next_status, "get_next");
        if (!source.value.release) break;
        if (result->chunks.size() >= limits.max_chunks || result->chunks.size() >= MA_ARROW_MAX_CHUNKS)
            throw Error(MA_EOOM, "Arrow stream exceeds max_chunks");
        if (source.value.length < 0) throw Error(MA_EINVAL, "negative stream chunk length");
        if (source.value.length > std::numeric_limits<int64_t>::max() - result->offsets.back())
            throw Error(MA_EOVERFLOW, "cumulative stream row count exceeds int64");
        if (source.value.length > limits.max_rows - result->offsets.back())
            throw Error(MA_EOOM, "Arrow stream exceeds max_rows");
        auto chunk = import_array_data(context, &source.value, result->schema, limits);
        // A record batch has no row validity; Arrow consumers reject null struct rows.
        if (record_batches && chunk->null_count)
            throw Error(MA_EINVAL, "record batch rows cannot be null");
        append(*result, std::move(chunk));
    }
    return result;
}
} // namespace ma::detail

extern "C" {
ma_status ma_chunked_create(ma_context* context, const ArrowSchema* schema,
                            ma_column* const* chunks, int64_t num_chunks, ma_chunked_column** out) {
    return ma::detail::api(context, [&] {
        if (!out || num_chunks < 0 || (num_chunks && !chunks))
            throw Error(MA_EINVAL, "invalid chunk collection arguments");
        if (static_cast<uint64_t>(num_chunks) > MA_ARROW_MAX_CHUNKS)
            throw Error(MA_EOOM, "chunk collection exceeds native control-allocation limit");
        auto result = std::make_unique<ma_chunked_column>(context, ma::detail::clone_schema(schema));
        if (static_cast<uint64_t>(num_chunks) > result->chunks.max_size() ||
            static_cast<uint64_t>(num_chunks) >= result->offsets.max_size())
            throw Error(MA_EOVERFLOW, "chunk count exceeds representable collection size");
        result->chunks.reserve(static_cast<size_t>(num_chunks));
        result->offsets.reserve(static_cast<size_t>(num_chunks) + 1);
        for (int64_t index = 0; index < num_chunks; ++index)
            append(*result, ma::detail::column_data(chunks[index], context));
        *out = result.release();
    });
}
void ma_chunked_retain(ma_chunked_column* column) {
    if (column && column->pid == getpid()) column->refs.fetch_add(1, std::memory_order_relaxed);
}
void ma_chunked_release(ma_chunked_column* column) {
    if (column && column->pid == getpid() && column->refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
        delete column;
}
ma_status ma_chunked_get_info(const ma_chunked_column* column, ma_chunked_info* out) {
    return chunked_api(column, [&] {
        if (!out || out->struct_size < sizeof(*out) || out->abi_version != MA_ARROW_ABI_VERSION)
            throw Error(MA_EINVAL, "chunked info requires initialized size and version");
        ma_chunked_info result{};
        result.struct_size = sizeof(result);
        result.abi_version = MA_ARROW_ABI_VERSION;
        result.length = column->offsets.back();
        result.num_chunks = static_cast<int64_t>(column->chunks.size());
        *out = result;
    });
}
ma_status ma_chunked_get_chunk(const ma_chunked_column* column, int64_t index, ma_column** out) {
    return chunked_api(column, [&] {
        if (!out || index < 0 || static_cast<uint64_t>(index) >= column->chunks.size())
            throw Error(MA_EINVAL, "chunk index outside collection");
        auto result = ma::detail::make_column(column->context, column->chunks[static_cast<size_t>(index)]);
        *out = result.release();
    });
}
ma_status ma_chunked_chunk_offset(const ma_chunked_column* column, int64_t index, int64_t* out) {
    return chunked_api(column, [&] {
        if (!out || index < 0 || static_cast<uint64_t>(index) >= column->offsets.size())
            throw Error(MA_EINVAL, "chunk offset index outside collection");
        *out = column->offsets[static_cast<size_t>(index)];
    });
}
ma_status ma_chunked_export_schema(const ma_chunked_column* column, ArrowSchema* out) {
    return chunked_api(column, [&] { ma::detail::export_schema(column->schema, out); });
}
ma_status ma_chunked_export_stream(const ma_chunked_column* column, ArrowArrayStream* out) {
    return chunked_api(column, [&] {
        if (!out || out->release) throw Error(MA_EINVAL, "stream output must be empty");
        auto owner = std::make_unique<StreamOwner>(const_cast<ma_chunked_column*>(column));
        ArrowArrayStream result{stream_schema, stream_next, ma::detail::stream_last_error<StreamOwner>,
                                ma::detail::stream_release<StreamOwner>, owner.get()};
        *out = result;
        owner.release();
    });
}
ma_status ma_chunked_import_stream(ma_context* context, ArrowArrayStream* stream,
                                   const ma_arrow_import_options* options, ma_chunked_column** out) {
    return ma::detail::api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "invalid Arrow stream or output");
        *out = ma::detail::import_stream_chunks(context, stream, options, false).release();
    });
}
ma_status ma_chunked_import_stream_with_copy_count(ma_context* context, ArrowArrayStream* stream,
                                   const ma_arrow_import_options* options, ma_chunked_column** out,
                                   uint64_t* copied_bytes) {
    return ma::detail::api(context, [&] {
        if (!out || !copied_bytes || static_cast<void*>(out) == static_cast<void*>(copied_bytes))
            throw Error(MA_EINVAL, "stream import requires distinct output locations");
        auto result = ma::detail::import_stream_chunks(context, stream, options, false);
        uint64_t total = 0;
        for (const auto& chunk : result->chunks) {
            if (chunk->copied_bytes > std::numeric_limits<uint64_t>::max() - total)
                throw Error(MA_EOVERFLOW, "stream copied byte count exceeds uint64");
            total += chunk->copied_bytes;
        }
        // No fallible work remains: publish the accounting and owner together.
        *copied_bytes = total;
        *out = result.release();
    });
}
} // extern C
