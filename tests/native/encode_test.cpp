#include "column_data_support.hpp"

#include <map>
#include <optional>
#include <sys/wait.h>
#include <unistd.h>

// Independent reference: a std::map over each row's identity tuple, written over
// the original values. Sorted order stable-sorts first-occurrence
// representatives with the comparator Rule, so ties keep first occurrence.
using Raw = std::optional<std::string>; // a value's exact bytes; nullopt is null
static Raw raw(const Data& data, size_t row) {
    if (!data.valid[row]) return std::nullopt;
    switch (data.type) {
    case Type::Int64: return std::string(reinterpret_cast<const char*>(&data.ints[row]), 8);
    case Type::Double: return std::string(reinterpret_cast<const char*>(&data.reals[row]), 8);
    case Type::Utf8: return data.words[row];
    case Type::Bool: return std::string(1, data.truth[row] ? '1' : '0');
    }
    return std::nullopt;
}
// Equality identity; nullopt means missing.
static Raw identity(const Data& data, size_t row, bool numeric) {
    if (numeric && data.valid[row] && data.type == Type::Double) {
        double value = data.reals[row];
        if (std::isnan(value)) return std::nullopt;
        if (value == 0) value = 0.0; // -0 equals +0
        return std::string(reinterpret_cast<const char*>(&value), 8);
    }
    return raw(data, row);
}
struct Expected {
    std::vector<std::optional<int64_t>> codes; // nullopt: missing row
    std::vector<uint64_t> representatives;
};
static Expected reference(const std::vector<const Data*>& keys, size_t count, uint32_t order, uint32_t nulls, bool numeric) {
    Expected result;
    std::map<std::vector<Raw>, int64_t> seen;
    for (size_t row = 0; row < count; ++row) {
        std::vector<Raw> tuple;
        bool missing = false;
        for (const auto* key : keys) {
            tuple.push_back(identity(*key, row, numeric));
            missing |= !tuple.back();
        }
        if (missing && nulls != MA_FACTORIZE_NULLS_ENCODE) {
            result.codes.emplace_back();
            continue;
        }
        const auto [entry, inserted] = seen.emplace(tuple, static_cast<int64_t>(result.representatives.size()));
        if (inserted) result.representatives.push_back(row);
        result.codes.emplace_back(entry->second);
    }
    if (order == MA_FACTORIZE_SORTED) {
        std::vector<uint64_t> sorted(result.representatives.size());
        std::iota(sorted.begin(), sorted.end(), uint64_t{0});
        std::stable_sort(sorted.begin(), sorted.end(), [&](uint64_t a, uint64_t b) {
            for (const auto* key : keys)
                if (const int compared = Rule{false, false}.compare(*key, result.representatives[a], result.representatives[b]))
                    return compared < 0;
            return false;
        });
        std::vector<int64_t> position(sorted.size());
        std::vector<uint64_t> representatives;
        for (size_t index = 0; index < sorted.size(); ++index) {
            position[sorted[index]] = static_cast<int64_t>(index);
            representatives.push_back(result.representatives[sorted[index]]);
        }
        for (auto& code : result.codes) if (code) code = position[static_cast<size_t>(*code)];
        result.representatives = std::move(representatives);
    }
    return result;
}

// Exported rows of a native column as exact bytes, read like Raw.
static std::vector<Raw> rows_of(ma_column* column, Type type) {
    Export output;
    CHECK(ma_column_export(column, &output.array, &output.schema) == MA_OK);
    const auto& array = output.array;
    std::vector<Raw> result;
    for (int64_t row = 0; row < array.length; ++row) {
        const int64_t at_row = array.offset + row;
        const auto* validity = static_cast<const uint8_t*>(array.buffers[0]);
        if (validity && !((validity[at_row / 8] >> (at_row % 8)) & 1)) {
            result.emplace_back();
            continue;
        }
        if (type == Type::Utf8) {
            const auto begin = at<int32_t>(array.buffers[1], at_row), end = at<int32_t>(array.buffers[1], at_row + 1);
            result.emplace_back(std::string(static_cast<const char*>(array.buffers[2]) + begin, static_cast<size_t>(end - begin)));
        } else if (type == Type::Bool) {
            const auto bits = static_cast<const uint8_t*>(array.buffers[1]);
            result.emplace_back(std::string(1, ((bits[at_row / 8] >> (at_row % 8)) & 1) ? '1' : '0'));
        } else {
            result.emplace_back(std::string(static_cast<const char*>(array.buffers[1]) + at_row * 8, 8));
        }
    }
    return result;
}
static std::vector<int64_t> int64s(ma_column* column, std::vector<bool>* valid = nullptr) {
    Export output;
    CHECK(ma_column_export(column, &output.array, &output.schema) == MA_OK);
    std::vector<int64_t> result(static_cast<size_t>(output.array.length));
    if (!result.empty()) std::memcpy(result.data(), output.array.buffers[1], result.size() * 8);
    if (valid) {
        valid->clear();
        const auto* bits = static_cast<const uint8_t*>(output.array.buffers[0]);
        for (int64_t row = 0; row < output.array.length; ++row)
            valid->push_back(!bits || ((bits[row / 8] >> (row % 8)) & 1));
    }
    return result;
}
static ma_factorize_options options(uint32_t order, uint32_t nulls, bool numeric) {
    ma_factorize_options result{};
    result.struct_size = sizeof(result);
    result.abi_version = MA_ARROW_ABI_VERSION;
    result.order = order;
    result.null_policy = nulls;
    result.float_equivalence = numeric ? MA_FLOAT_EQUIVALENCE_NUMERIC : MA_FLOAT_EQUIVALENCE_BITWISE;
    return result;
}
// Codes, representatives and (for one key) uniques against the reference.
static void check_factorization(ma_column* codes, ma_column* representatives, const Expected& expected, uint32_t nulls) {
    std::vector<bool> valid;
    const auto values = int64s(codes, &valid);
    CHECK(values.size() == expected.codes.size());
    for (size_t row = 0; row < values.size(); ++row) {
        const auto& code = expected.codes[row];
        if (!code) CHECK(nulls == MA_FACTORIZE_NULLS_MASK ? !valid[row] : (valid[row] && values[row] == -1));
        else CHECK(valid[row] && values[row] == *code);
    }
    const auto positions = int64s(representatives);
    CHECK(std::vector<uint64_t>(positions.begin(), positions.end()) == expected.representatives);
}

static void column_factorization_against_reference() {
    auto* ctx = context(256 << 20);
    for (int round = 0; round < 96; ++round) {
        const auto type = static_cast<Type>(round % 4);
        const auto data = generate(type, draw(220));
        Buffers buffers(data);
        Chunked pieces(ctx, data, buffers);
        auto* whole = storage_kind == MA_BUFFER_METAL
            ? import_rows(ctx, data, buffers, 0, static_cast<int64_t>(data.size()))
            : nullptr;
        for (const uint32_t order : {0u, 1u})
            for (const uint32_t nulls : {0u, 1u, 2u})
                for (const bool numeric : {false, true}) {
                    const auto settings = options(order, nulls, numeric);
                    const auto expected = reference({&data}, data.size(), order, nulls, numeric);
                    ma_factorize_result result{};
                    CHECK(ma_chunked_factorize(ctx, pieces.collection, &settings, MA_EXECUTION_CPU, &result) == MA_OK);
                    CHECK(result.num_uniques == static_cast<int64_t>(expected.representatives.size()));
                    check_factorization(result.codes, result.representatives, expected, nulls);
                    const auto uniques = rows_of(result.uniques, type);
                    for (size_t code = 0; code < uniques.size(); ++code)
                        CHECK(uniques[code] == raw(data, expected.representatives[code]));
                    for (auto* column : {result.codes, result.uniques, result.representatives}) ma_column_release(column);

                    if (storage_kind == MA_BUFFER_METAL) {
                        ma_factorize_result gpu_res{};
                        gpu_res.num_uniques = -7;
                        if (type == Type::Utf8) {
                            CHECK(ma_chunked_factorize(ctx, pieces.collection, &settings, MA_EXECUTION_GPU, &gpu_res) == MA_ENOTSUP);
                            CHECK(gpu_res.num_uniques == -7);
                        } else {
                            CHECK(ma_chunked_factorize(ctx, pieces.collection, &settings, MA_EXECUTION_GPU, &gpu_res) == MA_OK);
                            CHECK(gpu_res.num_uniques == static_cast<int64_t>(expected.representatives.size()));
                            check_factorization(gpu_res.codes, gpu_res.representatives, expected, nulls);
                            const auto gpu_uniques = rows_of(gpu_res.uniques, type);
                            for (size_t code = 0; code < gpu_uniques.size(); ++code)
                                CHECK(gpu_uniques[code] == raw(data, expected.representatives[code]));
                            for (auto* column : {gpu_res.codes, gpu_res.uniques, gpu_res.representatives}) ma_column_release(column);

                            ma_factorize_result col_res{};
                            CHECK(ma_column_factorize(ctx, whole, &settings, MA_EXECUTION_GPU, &col_res) == MA_OK);
                            CHECK(col_res.num_uniques == static_cast<int64_t>(expected.representatives.size()));
                            check_factorization(col_res.codes, col_res.representatives, expected, nulls);
                            for (auto* column : {col_res.codes, col_res.uniques, col_res.representatives}) ma_column_release(column);
                        }
                    }
                }
        if (whole) ma_column_release(whole);
    }
    CHECK(memory(ctx).owned_bytes == 0 && memory(ctx).reserved_bytes == 0);
    ma_context_release(ctx);
}

static void table_factorization_against_reference() {
    auto* ctx = context(256 << 20);
    for (int round = 0; round < 48; ++round) {
        const size_t count = draw(160);
        std::vector<Data> columns;
        for (const auto type : {Type::Double, Type::Utf8, Type::Int64, Type::Bool}) columns.push_back(generate(type, count));
        std::vector<std::unique_ptr<Buffers>> buffers;
        std::vector<std::unique_ptr<Chunked>> pieces;
        std::vector<ma_chunked_column*> collections;
        for (const auto& data : columns) {
            buffers.push_back(std::make_unique<Buffers>(data));
            pieces.push_back(std::make_unique<Chunked>(ctx, data, *buffers.back()));
            collections.push_back(pieces.back()->collection);
        }
        RootSchema schema(collections);
        ma_table* table = nullptr;
        CHECK(ma_table_create(ctx, &schema.root, collections.data(), 4, static_cast<int64_t>(count), &table) == MA_OK);
        std::vector<int64_t> listed{static_cast<int64_t>(draw(4))};
        while (draw(2) && listed.size() < 3) {
            const auto candidate = static_cast<int64_t>(draw(4));
            if (std::find(listed.begin(), listed.end(), candidate) == listed.end()) listed.push_back(candidate);
        }
        std::vector<const Data*> keys;
        for (const auto column : listed) keys.push_back(&columns[static_cast<size_t>(column)]);
        const uint32_t order = draw(2), nulls = static_cast<uint32_t>(draw(3));
        const bool numeric = draw(2);
        const auto settings = options(order, nulls, numeric);
        const auto expected = reference(keys, count, order, nulls, numeric);
        ma_table_factorize_result result{};
        CHECK(ma_table_factorize(ctx, table, listed.data(), static_cast<int64_t>(listed.size()), &settings,
                                 MA_EXECUTION_CPU, &result) == MA_OK);
        check_factorization(result.codes, result.representatives, expected, nulls);
        for (size_t key = 0; key < keys.size(); ++key) {
            ma_chunked_column* column = nullptr;
            ma_column* chunk = nullptr;
            CHECK(ma_table_get_column(result.uniques, static_cast<int64_t>(key), &column) == MA_OK);
            CHECK(ma_chunked_get_chunk(column, 0, &chunk) == MA_OK);
            const auto uniques = rows_of(chunk, keys[key]->type);
            for (size_t code = 0; code < uniques.size(); ++code)
                CHECK(uniques[code] == raw(*keys[key], expected.representatives[code]));
            ma_column_release(chunk);
            ma_chunked_release(column);
        }
        for (auto* column : {result.codes, result.representatives}) ma_column_release(column);
        ma_table_release(result.uniques);

        if (storage_kind == MA_BUFFER_METAL) {
            const bool has_utf8 = std::any_of(keys.begin(), keys.end(), [](const Data* d) { return d->type == Type::Utf8; });
            ma_table_factorize_result gpu_res{};
            gpu_res.num_uniques = -7;
            if (has_utf8) {
                CHECK(ma_table_factorize(ctx, table, listed.data(), static_cast<int64_t>(listed.size()), &settings,
                                         MA_EXECUTION_GPU, &gpu_res) == MA_ENOTSUP);
                CHECK(gpu_res.num_uniques == -7);
            } else {
                CHECK(ma_table_factorize(ctx, table, listed.data(), static_cast<int64_t>(listed.size()), &settings,
                                         MA_EXECUTION_GPU, &gpu_res) == MA_OK);
                CHECK(gpu_res.num_uniques == static_cast<int64_t>(expected.representatives.size()));
                check_factorization(gpu_res.codes, gpu_res.representatives, expected, nulls);
                for (size_t key = 0; key < keys.size(); ++key) {
                    ma_chunked_column* column = nullptr;
                    ma_column* chunk = nullptr;
                    CHECK(ma_table_get_column(gpu_res.uniques, static_cast<int64_t>(key), &column) == MA_OK);
                    CHECK(ma_chunked_get_chunk(column, 0, &chunk) == MA_OK);
                    const auto uniques = rows_of(chunk, keys[key]->type);
                    for (size_t code = 0; code < uniques.size(); ++code)
                        CHECK(uniques[code] == raw(*keys[key], expected.representatives[code]));
                    ma_column_release(chunk);
                    ma_chunked_release(column);
                }
                for (auto* column : {gpu_res.codes, gpu_res.representatives}) ma_column_release(column);
                ma_table_release(gpu_res.uniques);
            }
        }
        ma_table_release(table);
    }
    CHECK(memory(ctx).owned_bytes == 0 && memory(ctx).reserved_bytes == 0);
    ma_context_release(ctx);
}

static void dictionary_encoding_round_trips() {
    auto* ctx = context(256 << 20);
    for (int round = 0; round < 64; ++round) {
        const auto type = static_cast<Type>(round % 4);
        const auto data = generate(type, draw(200));
        Buffers buffers(data);
        Chunked pieces(ctx, data, buffers);
        const uint32_t nulls = round % 3 == 0 ? MA_FACTORIZE_NULLS_ENCODE : MA_FACTORIZE_NULLS_MASK;
        const bool numeric = round % 5 == 0;
        const auto settings = options(MA_FACTORIZE_FIRST, nulls, numeric);
        const auto expected = reference({&data}, data.size(), MA_FACTORIZE_FIRST, nulls, numeric);
        ma_chunked_column* encoded = nullptr;
        CHECK(ma_chunked_dictionary_encode(ctx, pieces.collection, &settings, MA_EXECUTION_CPU, &encoded) == MA_OK);
        ma_chunked_info details{};
        details.struct_size = sizeof(details);
        details.abi_version = MA_ARROW_ABI_VERSION;
        CHECK(ma_chunked_get_info(encoded, &details) == MA_OK);
        CHECK(details.num_chunks == static_cast<int64_t>(pieces.chunks.size()));
        // Every chunk, including empty ones, shares one dictionary built over all chunks.
        const void* dictionary_storage = nullptr;
        size_t row = 0;
        for (int64_t index = 0; index < details.num_chunks; ++index) {
            ma_column* chunk = nullptr;
            CHECK(ma_chunked_get_chunk(encoded, index, &chunk) == MA_OK);
            Export output;
            CHECK(ma_column_export(chunk, &output.array, &output.schema) == MA_OK);
            CHECK(std::strcmp(output.schema.format, "i") == 0 && output.array.dictionary);
            CHECK(!(output.schema.flags & ARROW_FLAG_DICTIONARY_ORDERED)); // first occurrence claims no order
            CHECK(output.array.dictionary->length == static_cast<int64_t>(expected.representatives.size()));
            const auto* storage = output.array.dictionary->n_buffers > 1 ? output.array.dictionary->buffers[1] : nullptr;
            if (index == 0) dictionary_storage = storage;
            CHECK(storage == dictionary_storage);
            for (int64_t local = 0; local < output.array.length; ++local, ++row) {
                const auto* bits = static_cast<const uint8_t*>(output.array.buffers[0]);
                const bool valid = !bits || ((bits[local / 8] >> (local % 8)) & 1);
                CHECK(valid == expected.codes[row].has_value());
                if (valid) CHECK(at<int32_t>(output.array.buffers[1], local) == *expected.codes[row]);
            }
            ma_column_release(chunk);
        }
        ma_chunked_column* decoded = nullptr;
        CHECK(ma_chunked_dictionary_decode(ctx, encoded, MA_EXECUTION_AUTO, &decoded) == MA_OK);
        row = 0;
        for (int64_t index = 0; index < details.num_chunks; ++index) {
            ma_column* chunk = nullptr;
            CHECK(ma_chunked_get_chunk(decoded, index, &chunk) == MA_OK);
            // Decoding yields each row's group representative: the row itself under bitwise identity.
            for (const auto& value : rows_of(chunk, type)) {
                const auto& code = expected.codes[row++];
                CHECK(value == (code ? raw(data, expected.representatives[static_cast<size_t>(*code)]) : Raw{}));
            }
            ma_column_release(chunk);
        }
        ma_chunked_release(decoded);
        ma_chunked_release(encoded);
    }
    ma_context_release(ctx);
}

static void null_type_metadata_and_tables() {
    auto* ctx = context();
    // Pinned to PyArrow 20: non-empty null arrays encode against [null] even under MASK.
    Fixture nulls("n", 3, {}, 3);
    auto* null_column = import(ctx, nulls);
    for (const uint32_t policy : {0u, 2u}) {
        const auto settings = options(MA_FACTORIZE_FIRST, policy, false);
        ma_column* encoded = nullptr;
        CHECK(ma_column_dictionary_encode(ctx, null_column, &settings, MA_EXECUTION_CPU, &encoded) == MA_OK);
        Export output;
        CHECK(ma_column_export(encoded, &output.array, &output.schema) == MA_OK);
        CHECK(output.array.dictionary->length == 1 && output.array.dictionary->null_count == 1);
        CHECK(output.array.null_count == (policy == 0 ? 3 : 0));
        ma_column_release(encoded);
    }
    // Decoding keeps field metadata beside the value type's own (extension) metadata.
    auto metadata = [](const std::string& key, const std::string& value) {
        std::vector<char> bytes(12 + key.size() + value.size());
        const int32_t pairs = 1, key_size = static_cast<int32_t>(key.size()), value_size = static_cast<int32_t>(value.size());
        std::memcpy(bytes.data(), &pairs, 4);
        std::memcpy(bytes.data() + 4, &key_size, 4);
        std::memcpy(bytes.data() + 8, key.data(), key.size());
        std::memcpy(bytes.data() + 8 + key.size(), &value_size, 4);
        std::memcpy(bytes.data() + 12 + key.size(), value.data(), value.size());
        return bytes;
    };
    const auto field_metadata = metadata("origin", "field"), value_metadata = metadata("ARROW:extension:name", "example.id");
    const int64_t ids[] = {7, 9};
    const int8_t codes[] = {1, 0, 1};
    Fixture dictionary("l", 2, {nullptr, ids}), encoded("c", 3, {nullptr, codes});
    dictionary.schema.metadata = value_metadata.data();
    encoded.schema.metadata = field_metadata.data();
    encoded.schema.name = "ids";
    encoded.dictionary(dictionary);
    auto* encoded_column = import(ctx, encoded);
    ma_column* decoded = nullptr;
    CHECK(ma_column_dictionary_decode(ctx, encoded_column, MA_EXECUTION_CPU, &decoded) == MA_OK);
    Export output;
    CHECK(ma_column_export(decoded, &output.array, &output.schema) == MA_OK);
    int32_t pairs = 0;
    std::memcpy(&pairs, output.schema.metadata, 4);
    CHECK(pairs == 2 && std::strcmp(output.schema.format, "l") == 0 && std::strcmp(output.schema.name, "ids") == 0);
    CHECK(at<int64_t>(output.array.buffers[1], 0) == 9 && at<int64_t>(output.array.buffers[1], 2) == 9);
    // A decoded extension column is still not factorizable by its storage.
    auto* sentinel = reinterpret_cast<ma_column*>(uintptr_t{17});
    CHECK(ma_column_dictionary_encode(ctx, decoded, nullptr, MA_EXECUTION_CPU, &sentinel) == MA_ENOTSUP);

    // Table encode/decode replace only listed columns; others stay shared.
    auto* null_chunks = chunked(ctx, null_column, {null_column});
    auto* id_chunks = chunked(ctx, encoded_column, {encoded_column});
    RootSchema schema({id_chunks, null_chunks});
    ma_table* table = nullptr;
    CHECK(ma_table_create(ctx, &schema.root, std::vector<ma_chunked_column*>{id_chunks, null_chunks}.data(), 2, 3, &table) == MA_OK);
    const int64_t first = 0, second = 1;
    ma_table* plain = nullptr;
    CHECK(ma_table_dictionary_decode(ctx, table, &first, 1, MA_EXECUTION_CPU, &plain) == MA_OK);
    ma_chunked_column *kept = nullptr, *original = nullptr;
    CHECK(ma_table_get_column(plain, 1, &kept) == MA_OK && ma_table_get_column(table, 1, &original) == MA_OK);
    CHECK(kept == original);
    ma_table* sentinel_table = reinterpret_cast<ma_table*>(uintptr_t{17});
    CHECK(ma_table_dictionary_decode(ctx, table, &second, 1, MA_EXECUTION_CPU, &sentinel_table) == MA_EINVAL);
    ma_table* reencoded = nullptr;
    const auto settings = options(MA_FACTORIZE_FIRST, MA_FACTORIZE_NULLS_MASK, false);
    // Column 0 of the decoded table is an extension type: encoding it is rejected.
    CHECK(ma_table_dictionary_encode(ctx, plain, &first, 1, &settings, MA_EXECUTION_CPU, &reencoded) == MA_ENOTSUP);
    CHECK(ma_table_dictionary_encode(ctx, plain, &second, 1, &settings, MA_EXECUTION_CPU, &reencoded) == MA_OK);
    ma_chunked_column* reencoded_nulls = nullptr;
    CHECK(ma_table_get_column(reencoded, 1, &reencoded_nulls) == MA_OK);
    ArrowSchema field{};
    CHECK(ma_chunked_export_schema(reencoded_nulls, &field) == MA_OK);
    CHECK(std::strcmp(field.format, "i") == 0 && std::strcmp(field.dictionary->format, "n") == 0);
    field.release(&field);
    for (auto* collection : {kept, original, reencoded_nulls, null_chunks, id_chunks}) ma_chunked_release(collection);
    for (auto* handle : {table, plain, reencoded}) ma_table_release(handle);
    for (auto* column : {null_column, encoded_column, decoded}) ma_column_release(column);
    ma_context_release(ctx);
}

static void validation_and_accounting() {
    auto* ctx = context();
    const double reals[] = {1.0, -0.0, 0.0, 1.0};
    const uint16_t halves[] = {0x3c00, 0x3c00};
    const int64_t intervals[] = {1, 2, 1, 2};
    Fixture values("g", 4, {nullptr, reals}), half("e", 2, {nullptr, halves}), span("tin", 1, {nullptr, intervals});
    const int8_t codes[] = {0, 0};
    Fixture entries("l", 1, {nullptr, intervals}), encoded("c", 2, {nullptr, codes});
    encoded.dictionary(entries);
    ma_column* columns[] = {import(ctx, values), import(ctx, half), import(ctx, span), import(ctx, encoded)};
    const auto before = memory(ctx);
    ma_factorize_result untouched{reinterpret_cast<ma_column*>(uintptr_t{17}), nullptr, nullptr, -5};
    auto reject = [&](ma_status expected, ma_status actual) {
        CHECK(actual == expected && untouched.codes == reinterpret_cast<ma_column*>(uintptr_t{17}) && untouched.num_uniques == -5);
        CHECK(same_accounting(before, memory(ctx)) && memory(ctx).peak_bytes == before.peak_bytes);
    };
    auto settings = options(0, 0, false);
    if (storage_kind != MA_BUFFER_METAL)
        reject(MA_ENOTSUP, ma_column_factorize(ctx, columns[0], &settings, MA_EXECUTION_GPU, &untouched));
    for (auto bad : {&ma_factorize_options::order, &ma_factorize_options::null_policy,
                      &ma_factorize_options::float_equivalence, &ma_factorize_options::flags}) {
        auto invalid = settings;
        invalid.*bad = 3;
        reject(MA_EINVAL, ma_column_factorize(ctx, columns[0], &invalid, MA_EXECUTION_CPU, &untouched));
    }
    auto reserved = settings;
    reserved.reserved[1] = 1;
    reject(MA_EINVAL, ma_column_factorize(ctx, columns[0], &reserved, MA_EXECUTION_CPU, &untouched));
    auto truncated = settings;
    truncated.struct_size = 8;
    reject(MA_EINVAL, ma_column_factorize(ctx, columns[0], &truncated, MA_EXECUTION_CPU, &untouched));
    reject(MA_ENOTSUP, ma_column_factorize(ctx, columns[1], &settings, MA_EXECUTION_CPU, &untouched)); // float16
    reject(MA_ENOTSUP, ma_column_factorize(ctx, columns[1], &settings, MA_EXECUTION_GPU, &untouched)); // float16 GPU
    reject(MA_ENOTSUP, ma_column_factorize(ctx, columns[2], &settings, MA_EXECUTION_GPU, &untouched)); // interval GPU
    reject(MA_ENOTSUP, ma_column_factorize(ctx, columns[3], &settings, MA_EXECUTION_CPU, &untouched)); // dictionary
    reject(MA_ENOTSUP, ma_column_factorize(ctx, columns[3], &settings, MA_EXECUTION_GPU, &untouched)); // dictionary GPU
    auto sorted = options(MA_FACTORIZE_SORTED, 0, false);
    reject(MA_ENOTSUP, ma_column_factorize(ctx, columns[2], &sorted, MA_EXECUTION_CPU, &untouched)); // interval order
    auto* sentinel = reinterpret_cast<ma_column*>(uintptr_t{17});
    auto sentinel_codes = options(0, MA_FACTORIZE_NULLS_SENTINEL, false);
    CHECK(ma_column_dictionary_encode(ctx, columns[0], &sentinel_codes, MA_EXECUTION_CPU, &sentinel) == MA_EINVAL);
    CHECK(ma_column_dictionary_encode(ctx, columns[3], &sorted, MA_EXECUTION_CPU, &sentinel) == MA_ENOTSUP);
    if (storage_kind != MA_BUFFER_METAL)
        CHECK(ma_column_dictionary_encode(ctx, columns[0], &settings, MA_EXECUTION_GPU, &sentinel) == MA_ENOTSUP);
    CHECK(ma_column_dictionary_encode(ctx, columns[2], &settings, MA_EXECUTION_GPU, &sentinel) == MA_ENOTSUP); // interval GPU
    CHECK(ma_column_dictionary_decode(ctx, columns[0], MA_EXECUTION_CPU, &sentinel) == MA_EINVAL);
    CHECK(ma_column_dictionary_decode(ctx, columns[3], MA_EXECUTION_GPU, &sentinel) == MA_ENOTSUP);
    CHECK(sentinel == reinterpret_cast<ma_column*>(uintptr_t{17}) && same_accounting(before, memory(ctx)));

    // Intervals have an identity but no order: first-occurrence encoding works.
    ma_column* intervals_encoded = nullptr;
    CHECK(ma_column_dictionary_encode(ctx, columns[2], nullptr, MA_EXECUTION_CPU, &intervals_encoded) == MA_OK);
    // An existing dictionary passes through unchanged under FIRST, as in PyArrow.
    ma_column* passed = nullptr;
    CHECK(ma_column_dictionary_encode(ctx, columns[3], nullptr, MA_EXECUTION_CPU, &passed) == MA_OK);
    Export left, right;
    CHECK(ma_column_export(passed, &left.array, &left.schema) == MA_OK);
    CHECK(ma_column_export(columns[3], &right.array, &right.schema) == MA_OK);
    CHECK(left.array.buffers[1] == right.array.buffers[1] && left.array.dictionary->buffers[1] == right.array.dictionary->buffers[1]);

    // Scratch is charged beside the outputs; nothing stays reserved.
    const auto start = memory(ctx);
    auto numeric = options(MA_FACTORIZE_SORTED, MA_FACTORIZE_NULLS_SENTINEL, true);
    ma_factorize_result result{};
    CHECK(ma_column_factorize(ctx, columns[0], &numeric, MA_EXECUTION_CPU, &result) == MA_OK);
    const auto after = memory(ctx);
    const auto outputs = info(result.codes).owned_capacity_bytes + info(result.uniques).owned_capacity_bytes +
                         info(result.representatives).owned_capacity_bytes;
    CHECK(after.owned_bytes - start.owned_bytes == outputs && after.reserved_bytes == 0);
    // Factorization scratch is held beside the codes and representatives; the
    // uniques gather reads the 64-bit positions in place.
    CHECK(after.peak_bytes > start.total_bytes + info(result.codes).owned_capacity_bytes +
                                 info(result.representatives).owned_capacity_bytes);
    CHECK(int64s(result.codes) == (std::vector<int64_t>{1, 0, 0, 1}) && result.num_uniques == 2);
    for (auto* column : {result.codes, result.uniques, result.representatives}) ma_column_release(column);

    if (storage_kind == MA_BUFFER_METAL) {
        const auto start_gpu = memory(ctx);
        ma_factorize_result gpu_res{};
        CHECK(ma_column_factorize(ctx, columns[0], &numeric, MA_EXECUTION_GPU, &gpu_res) == MA_OK);
        const auto after_gpu = memory(ctx);
        const auto gpu_outputs = info(gpu_res.codes).owned_capacity_bytes + info(gpu_res.uniques).owned_capacity_bytes +
                                 info(gpu_res.representatives).owned_capacity_bytes;
        CHECK(after_gpu.owned_bytes - start_gpu.owned_bytes == gpu_outputs && after_gpu.reserved_bytes == 0);
        CHECK(int64s(gpu_res.codes) == (std::vector<int64_t>{1, 0, 0, 1}) && gpu_res.num_uniques == 2);
        for (auto* column : {gpu_res.codes, gpu_res.uniques, gpu_res.representatives}) ma_column_release(column);

        // Multi-width GPU factorization: float32 (-0/+0/NaN), decimal128, decimal256, and null.
        const float floats32[] = {-0.0f, 0.0f, std::numeric_limits<float>::quiet_NaN(), -0.0f, 2.5f};
        const uint64_t dec128[] = {5, 0, 5, 0, 5, 0, 5, ~uint64_t{0}, 5, 0};
        const uint64_t dec256[] = {9, 0, 0, 0, 9, 0, 0, 0, 9, 0, 0, 0, 9, 0, 0, 0, 1, 0, 0, ~uint64_t{0}};
        const uint8_t valid5[] = {0x1f};
        Fixture f32_fix("f", 5, {valid5, floats32}, 0);
        Fixture d128_fix("d:38,6", 5, {valid5, dec128}, 0);
        Fixture d256_fix("d:76,12,256", 5, {valid5, dec256}, 0);
        Fixture null_fix("n", 5, {}, 5);
        ma_column* mw_cols[] = {import(ctx, f32_fix), import(ctx, d128_fix), import(ctx, d256_fix), import(ctx, null_fix)};
        ma_chunked_column* mw_chunks[] = {
            chunked(ctx, mw_cols[0], {mw_cols[0]}), chunked(ctx, mw_cols[1], {mw_cols[1]}),
            chunked(ctx, mw_cols[2], {mw_cols[2]}), chunked(ctx, mw_cols[3], {mw_cols[3]})
        };
        RootSchema mw_schema({mw_chunks[0], mw_chunks[1], mw_chunks[2], mw_chunks[3]});
        ma_table* mw_tbl = nullptr;
        CHECK(ma_table_create(ctx, &mw_schema.root, mw_chunks, 4, 5, &mw_tbl) == MA_OK);
        const int64_t mw_keys[] = {0, 1, 2, 3};
        for (const uint32_t ord : {0u, 1u}) {
            for (const uint32_t np : {0u, 1u, 2u}) {
                for (const bool num : {false, true}) {
                    const auto mw_opt = options(ord, np, num);
                    ma_table_factorize_result cpu_mw{}, gpu_mw{};
                    CHECK(ma_table_factorize(ctx, mw_tbl, mw_keys, 4, &mw_opt, MA_EXECUTION_CPU, &cpu_mw) == MA_OK);
                    CHECK(ma_table_factorize(ctx, mw_tbl, mw_keys, 4, &mw_opt, MA_EXECUTION_GPU, &gpu_mw) == MA_OK);
                    std::vector<bool> vc, vg;
                    CHECK(cpu_mw.num_uniques == gpu_mw.num_uniques);
                    CHECK(int64s(cpu_mw.codes, &vc) == int64s(gpu_mw.codes, &vg) && vc == vg);
                    CHECK(int64s(cpu_mw.representatives) == int64s(gpu_mw.representatives));
                    for (auto* c : {cpu_mw.codes, cpu_mw.representatives, gpu_mw.codes, gpu_mw.representatives}) ma_column_release(c);
                    for (auto* t : {cpu_mw.uniques, gpu_mw.uniques}) ma_table_release(t);
                }
            }
        }
        ma_table_release(mw_tbl);
        for (auto* ch : mw_chunks) ma_chunked_release(ch);
        for (auto* col : mw_cols) ma_column_release(col);
    }
    for (auto* column : {intervals_encoded, passed}) ma_column_release(column);

    // Table column lists must be non-empty, in range and distinct.
    auto* collection = chunked(ctx, columns[0], {columns[0]});
    RootSchema schema({collection});
    ma_table* table = nullptr;
    CHECK(ma_table_create(ctx, &schema.root, &collection, 1, 4, &table) == MA_OK);
    const int64_t repeated[] = {0, 0}, outside[] = {1};
    ma_table_factorize_result table_result{};
    table_result.num_uniques = -5;
    for (const auto& [list, count] : {std::pair{repeated, int64_t{2}}, std::pair{outside, int64_t{1}}, std::pair{repeated, int64_t{0}}})
        CHECK(ma_table_factorize(ctx, table, list, count, nullptr, MA_EXECUTION_CPU, &table_result) == MA_EINVAL);
    CHECK(table_result.num_uniques == -5);
    ma_table_release(table);
    ma_chunked_release(collection);
    for (auto* column : columns) ma_column_release(column);
    ma_context_release(ctx);
}

static void fork_guards() {
    auto* ctx = context();
    const int64_t numbers[] = {2, 2, 1};
    Fixture values("l", 3, {nullptr, numbers});
    auto* column = import(ctx, values);
    const auto child = fork();
    CHECK(child >= 0);
    if (!child) {
        alarm(5);
        ma_factorize_result result{};
        result.num_uniques = -5;
        CHECK(ma_column_factorize(ctx, column, nullptr, MA_EXECUTION_CPU, &result) == MA_ESTATE && result.num_uniques == -5);
        storage_kind = MA_BUFFER_CPU;
        auto* fresh = context();
        auto* sentinel = reinterpret_cast<ma_column*>(uintptr_t{17});
        CHECK(ma_column_dictionary_encode(fresh, column, nullptr, MA_EXECUTION_CPU, &sentinel) == MA_ESTATE);
        CHECK(sentinel == reinterpret_cast<ma_column*>(uintptr_t{17}));
        ma_context_release(fresh);
        _exit(0);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    ma_column_release(column);
    ma_context_release(ctx);
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--metal") == 0) storage_kind = MA_BUFFER_METAL;
    column_factorization_against_reference();
    table_factorization_against_reference();
    dictionary_encoding_round_trips();
    null_type_metadata_and_tables();
    validation_and_accounting();
    fork_guards();
    std::puts("Native factorization, dictionary encode/decode, tables, metadata and limits passed");
}
