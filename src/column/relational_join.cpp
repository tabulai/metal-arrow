#include "ma/detail/keys.hpp"
#include "ma/detail/relational_join.hpp"

namespace {
using namespace ma::detail;

void check_key(const ChunkedView& column) {
    const auto& type = *column.schema;
    if (type.format != "l" || type.dictionary || extension(type))
        throw Error(MA_ENOTSUP, "left lookup requires plain int64 keys");
}

struct BuildRow {
    int64_t key, row;
};

BufferPtr output_buffer(ma_context* context, uint64_t bytes) {
    auto charge = reserve(context, padded_capacity(bytes, context));
    return allocate_reserved(context, charge, bytes, Fill::unfilled);
}

// Snapshot inputs have normalized offsets; native exports may retain a view.
// Read each chunk once, using memcpy for int64 values regardless of alignment.
template<class Visitor>
void visit_keys(ma_context* context, const Rows& rows, Visitor visit) {
    for (size_t chunk = 0; chunk < rows.count; ++chunk) {
        const auto& array = *rows.chunks[chunk];
        if (!array.length) continue;
        const uint8_t* validity = array.null_count ? read(array.buffers[0].get(), context).data : nullptr;
        const uint8_t* values = read(array.buffers[1].get(), context).data;
        visit(static_cast<uint64_t>(rows.offsets[chunk]), static_cast<uint64_t>(array.length), values, validity);
    }
}

int64_t load_key(const uint8_t* values, uint64_t index, uint32_t width = 8) {
    if (width == 4) {
        int32_t key;
        std::memcpy(&key, values + sizeof(key) * index, sizeof(key));
        return key;
    }
    int64_t key;
    std::memcpy(&key, values + sizeof(key) * index, sizeof(key));
    return key;
}

struct DenseRange {
    int64_t base;
    uint64_t slots;

    uint64_t offset(int64_t key) const {
        // Unsigned subtraction also works for intervals touching INT64_MIN/MAX.
        return static_cast<uint64_t>(key) - static_cast<uint64_t>(base);
    }
};

std::optional<DenseRange> dense_range(ma_context* context, const Rows& build) {
    // One-based source positions must fit the slot. Limit even a sparse or
    // hostile input to at most one slot per build row, with no signed overflow.
    const uint64_t rows = build.length();
    if (rows > UINT32_MAX) return std::nullopt;
    int64_t low = INT64_MAX, high = INT64_MIN;
    bool sparse = false;
    visit_keys(context, build, [&](uint64_t, uint64_t n, const uint8_t* values, const uint8_t* validity) {
        if (sparse) return;
        // Check range growth between blocks; widely spaced keys typically
        // rule out direct addressing in the first block of the first chunk.
        for (uint64_t first = 0; first < n; first += 512) {
            const auto end = std::min(n, first + 512);
            for (uint64_t i = first; i < end; ++i) {
                if (validity && !cpu::bit(validity, i)) continue;
                const auto key = load_key(values, i);
                low = std::min(low, key);
                high = std::max(high, key);
            }
            if (low <= high && static_cast<uint64_t>(high) - static_cast<uint64_t>(low) >= rows) {
                sparse = true;
                return;
            }
        }
    });
    if (sparse) return std::nullopt;
    const uint64_t span = low <= high ? static_cast<uint64_t>(high) - static_cast<uint64_t>(low) + 1 : 0;
    return DenseRange{low, span};
}

template<class Find>
gpu::LookupBuffers probe_index(ma_context* context, const Rows& probe, int64_t null_row, Find find,
                               uint32_t width = 8) {
    gpu::LookupBuffers result;
    const uint64_t rows = probe.length();
    if (!rows) return result;
    result.values = output_buffer(context, cpu::multiply(rows, 8, "left lookup size overflow"));
    auto* positions = reinterpret_cast<int64_t*>(mutable_data(result.values.get()));
    visit_keys(context, probe, [&](uint64_t start, uint64_t n, const uint8_t* values, const uint8_t* validity) {
        uint64_t missing = 0;
        for (uint64_t i = 0; i < n; ++i) {
            const int64_t match = validity && !cpu::bit(validity, i) ? null_row : find(load_key(values, i, width));
            positions[start + i] = match;
            missing += match < 0;
        }
        result.nulls += missing;
    });
    if (result.nulls) {
        result.validity = output_buffer(context, cpu::bitmap_bytes(rows));
        auto* bits = mutable_data(result.validity.get());
        for (uint64_t start = 0; start < rows; start += 8) {
            uint8_t byte = 0;
            const auto n = std::min<uint64_t>(8, rows - start);
            for (unsigned b = 0; b < n; ++b) byte |= uint8_t(positions[start + b] >= 0) << b;
            bits[start / 8] = byte;
        }
    }
    return result;
}

gpu::LookupBuffers dense_lookup(ma_context* context, const Rows& probe, const Rows& build, DenseRange range) {
    Scratch<uint32_t> slots(context, range.slots); // zero = absent; value = original row + 1
    int64_t null_row = -1;
    visit_keys(context, build, [&](uint64_t start, uint64_t n, const uint8_t* values, const uint8_t* validity) {
        for (uint64_t i = 0; i < n; ++i) {
            if (validity && !cpu::bit(validity, i)) {
                if (null_row >= 0) throw Error(MA_ENOTSUP, gpu::duplicate_lookup_key);
                null_row = static_cast<int64_t>(start + i);
            } else {
                auto& slot = slots[range.offset(load_key(values, i))];
                if (slot) throw Error(MA_ENOTSUP, gpu::duplicate_lookup_key);
                slot = static_cast<uint32_t>(start + i + 1);
            }
        }
    });
    return probe_index(context, probe, null_row, [&](int64_t key) -> int64_t {
        const auto offset = range.offset(key);
        return offset < range.slots ? static_cast<int64_t>(slots[offset]) - 1 : -1;
    });
}

gpu::LookupBuffers cpu_lookup(ma_context* context, const Rows& probe, const Rows& build) {
    if (const auto range = dense_range(context, build)) return dense_lookup(context, probe, build, *range);

    // Sparse domains retain the stable source positions inside sorted entries.
    Scratch<BuildRow> entries(context, build.length());
    uint64_t count = 0;
    int64_t null_row = -1;
    visit_keys(context, build, [&](uint64_t start, uint64_t n, const uint8_t* values, const uint8_t* validity) {
        for (uint64_t i = 0; i < n; ++i) {
            if (validity && !cpu::bit(validity, i)) {
                if (null_row >= 0) throw Error(MA_ENOTSUP, gpu::duplicate_lookup_key);
                null_row = static_cast<int64_t>(start + i);
            } else {
                entries[count++] = {load_key(values, i), static_cast<int64_t>(start + i)};
            }
        }
    });
    if (count > 1) {
        std::sort(entries.data(), entries.data() + count, [](const BuildRow& a, const BuildRow& b) {
            return a.key < b.key;
        });
        for (uint64_t i = 1; i < count; ++i)
            if (entries[i].key == entries[i - 1].key) throw Error(MA_ENOTSUP, gpu::duplicate_lookup_key);
    }
    return probe_index(context, probe, null_row, [&](int64_t key) -> int64_t {
        const BuildRow* begin = entries.data();
        const auto* end = begin + count;
        const auto* found = std::lower_bound(begin, end, key, [](const BuildRow& x, int64_t value) {
            return x.key < value;
        });
        return found != end && found->key == key ? found->row : -1;
    });
}

gpu::LookupBuffers cpu_lookup_i32(ma_context* context, const Rows& probe, const Rows& build, uint32_t cardinality) {
    Scratch<uint32_t> slots(context, cardinality);
    int64_t null_row = -1;
    bool duplicate = false, out_of_range = false;
    visit_keys(context, build, [&](uint64_t start, uint64_t n, const uint8_t* values, const uint8_t* validity) {
        for (uint64_t i = 0; i < n; ++i) {
            if (validity && !cpu::bit(validity, i)) {
                duplicate |= null_row >= 0;
                null_row = static_cast<int64_t>(start + i);
                continue;
            }
            const auto key = load_key(values, i, 4);
            if (key < 0 || static_cast<uint64_t>(key) >= cardinality) {
                out_of_range = true;
                continue;
            }
            auto& slot = slots[key];
            duplicate |= slot != 0;
            slot = static_cast<uint32_t>(start + i + 1);
        }
    });
    if (duplicate) throw Error(MA_ENOTSUP, gpu::duplicate_lookup_key);
    if (out_of_range) throw Error(MA_ENOTSUP, gpu::bounded_lookup_key);
    return probe_index(context, probe, null_row, [&](int64_t key) -> int64_t {
        return key >= 0 && static_cast<uint64_t>(key) < cardinality ? static_cast<int64_t>(slots[key]) - 1 : -1;
    }, 4);
}
} // namespace

extern "C" ma_status ma_chunked_left_lookup_i32(ma_context* context, const ma_chunked_column* probe,
                                               const ma_chunked_column* build, uint32_t cardinality,
                                               ma_execution execution, ma_column** out) {
    using namespace ma::detail;
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "left lookup output pointer is null");
        const bool on_gpu = cpu::gpu_route(execution);
        const auto left = chunked_data(probe, context), right = chunked_data(build, context);
        for (const auto* column : {&left, &right}) {
            const auto& type = *column->schema;
            if (type.format != "i" || type.dictionary || extension(type))
                throw Error(MA_ENOTSUP, "dense left lookup requires plain int32 keys");
        }
        const uint64_t left_rows = left.offsets->back(), right_rows = right.offsets->back();
        if (left_rows > UINT32_MAX || right_rows > UINT32_MAX)
            throw Error(MA_ENOTSUP, "dense left lookup supports fewer than 2^32 rows per side");
        if (!cardinality || uint64_t(cardinality) > 2 * right_rows + 1)
            throw Error(MA_ENOTSUP, "dense left lookup cardinality must be in [1, 2*build_rows+1]");
        auto result = on_gpu ? gpu::left_lookup_i32(context, left, right, cardinality)
                             : cpu_lookup_i32(context, rows_of(left), rows_of(right), cardinality);
        Schema type;
        type.format = "l";
        type.layout = {LayoutKind::Fixed, sizeof(int64_t)};
        auto array = result_array(context, result_schema(type, ARROW_FLAG_NULLABLE), left_rows, result.nulls,
                                  std::move(result.validity), std::move(result.values));
        *out = make_column(context, std::move(array)).release();
    });
}

extern "C" ma_status ma_chunked_left_lookup_i64(ma_context* context, const ma_chunked_column* probe,
                                               const ma_chunked_column* build, ma_execution execution,
                                               ma_column** out) {
    using namespace ma::detail;
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "left lookup output pointer is null");
        const bool on_gpu = cpu::gpu_route(execution);
        const auto left = chunked_data(probe, context);
        const auto right = chunked_data(build, context);
        check_key(left);
        check_key(right);
        auto result = on_gpu ? gpu::left_lookup_i64(context, left, right)
                             : cpu_lookup(context, rows_of(left), rows_of(right));
        auto array = result_array(context, result_schema(*right.schema, ARROW_FLAG_NULLABLE), left.offsets->back(),
                                  result.nulls, std::move(result.validity), std::move(result.values));
        *out = make_column(context, std::move(array)).release();
    });
}

extern "C" ma_status ma_chunked_inner_gather_i32(ma_context* context, const ma_chunked_column* probe,
                                                 const ma_chunked_column* build, uint32_t cardinality,
                                                 const ma_chunked_column* const* payloads, const uint32_t* sides,
                                                 uint32_t num_payloads, ma_execution execution, ma_table** out) {
    using namespace ma::detail;
    return api(context, [&] {
        if (!out || (num_payloads && (!payloads || !sides)))
            throw Error(MA_EINVAL, "invalid fused inner gather pointers");
        const bool on_gpu = cpu::gpu_route(execution);
        if (!on_gpu) throw Error(MA_ENOTSUP, "fused inner gather requires GPU execution");
        if (num_payloads > 32) throw Error(MA_ENOTSUP, "fused inner gather supports at most 32 payloads");
        const auto left = chunked_data(probe, context), right = chunked_data(build, context);
        for (const auto* column : {&left, &right}) {
            const auto& type = *column->schema;
            if (type.format != "i" || type.dictionary || extension(type))
                throw Error(MA_ENOTSUP, "dense left lookup requires plain int32 keys");
        }
        const uint64_t left_rows = left.offsets->back(), right_rows = right.offsets->back();
        if (left_rows > UINT32_MAX || right_rows > UINT32_MAX)
            throw Error(MA_ENOTSUP, "dense left lookup supports fewer than 2^32 rows per side");
        if (!cardinality || uint64_t(cardinality) > 2 * right_rows + 1)
            throw Error(MA_ENOTSUP, "dense left lookup cardinality must be in [1, 2*build_rows+1]");
        std::vector<ChunkedView> columns;
        columns.reserve(num_payloads);
        for (uint32_t index = 0; index < num_payloads; ++index) {
            if (sides[index] > 1) throw Error(MA_EINVAL, "fused inner gather side must be 0 or 1");
            const auto column = chunked_data(payloads[index], context);
            if (static_cast<uint64_t>(column.offsets->back()) != (sides[index] ? right_rows : left_rows))
                throw Error(MA_EINVAL, "fused inner gather payload row count differs from its side");
            const auto& type = *column.schema;
            const auto width = type.layout.byte_width;
            if (type.layout.kind != LayoutKind::Fixed || type.dictionary || extension(type) ||
                (width != 1 && width != 2 && width != 4 && width != 8))
                throw Error(MA_ENOTSUP, "fused inner gather requires plain fixed-width 1, 2, 4 or 8 byte payloads");
            for (const auto& chunk : *column.chunks)
                if (chunk->null_count) throw Error(MA_ENOTSUP, "fused inner gather requires non-null payloads");
            columns.push_back(column);
        }
        auto result = gpu::inner_gather_i32(context, left, right, cardinality, columns, sides);
        auto schema = std::make_shared<Schema>();
        schema->format = "+s";
        schema->layout.kind = LayoutKind::Struct;
        std::vector<ChunkedPtr> outputs;
        outputs.reserve(num_payloads);
        for (uint32_t index = 0; index < num_payloads; ++index) {
            auto array = result_array(context, columns[index].schema, result.rows, 0, nullptr,
                                      std::move(result.values[index]));
            schema->children.push_back(columns[index].schema);
            outputs.push_back(make_chunked(context, columns[index].schema, {std::move(array)}));
        }
        *out = make_table(context, std::move(schema), std::move(outputs), result.rows, {}).release();
    });
}

extern "C" ma_status ma_chunked_left_gather_i64(ma_context* context, const ma_chunked_column* probe,
                                                const ma_chunked_column* build, const ma_chunked_column* payload,
                                                ma_execution execution, ma_column** out) {
    using namespace ma::detail;
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "left gather output pointer is null");
        const bool on_gpu = cpu::gpu_route(execution);
        const auto left = chunked_data(probe, context);
        const auto right = chunked_data(build, context);
        const auto values = chunked_data(payload, context);
        check_key(left);
        check_key(right);
        if (values.schema->format != "l" || values.schema->dictionary || extension(*values.schema))
            throw Error(MA_ENOTSUP, "left gather requires a plain int64 payload");
        if (right.offsets->back() != values.offsets->back())
            throw Error(MA_EINVAL, "left gather build key and payload lengths differ");
        auto schema = result_schema(*values.schema, ARROW_FLAG_NULLABLE);
        const auto length = left.offsets->back();
        if (on_gpu) {
            auto result = gpu::left_lookup_i64(context, left, right, &values);
            auto array = result_array(context, schema, length, result.nulls,
                                      std::move(result.validity), std::move(result.values));
            *out = make_column(context, std::move(array)).release();
        } else {
            auto pos = cpu_lookup(context, rows_of(left), rows_of(right));
            auto indices = result_array(context, schema, length, pos.nulls, std::move(pos.validity), std::move(pos.values));
            *out = make_column(context, take_rows(context, values, *indices, schema, true)).release();
        }
    });
}
