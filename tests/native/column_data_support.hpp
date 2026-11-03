// Random typed columns with Arrow buffers, random chunkings and an independent
// comparator, shared by the native sort and factorization tests.
#pragma once
#include "arrow_test_support.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <random>

// Independent oracle: std::stable_sort with a comparator written over the
// original values (never the byte-normalized records the core sorts).
enum class Type { Int64, Double, Utf8, Bool };
struct Data {
    Type type;
    std::vector<bool> valid;
    std::vector<int64_t> ints;
    std::vector<double> reals;
    std::vector<std::string> words;
    std::vector<bool> truth;
    size_t size() const { return valid.size(); }
};
inline std::mt19937_64 random_engine(20261021);
inline uint64_t draw(uint64_t bound) { return bound ? random_engine() % bound : 0; }
inline double special_double() {
    static const uint64_t nan_bits[] = {0x7ff8000000000000ull, 0xfff8000000000001ull, 0x7ff0000000000123ull};
    switch (draw(9)) {
    case 0: { double value; std::memcpy(&value, &nan_bits[draw(3)], 8); return value; }
    case 1: return -0.0;
    case 2: return 0.0;
    case 3: return draw(2) ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity();
    case 4: return std::numeric_limits<double>::denorm_min() * static_cast<double>(draw(3));
    default: return static_cast<double>(static_cast<int64_t>(draw(13)) - 6) / 2;
    }
}
inline Data generate(Type type, size_t count) {
    Data data{type, {}, {}, {}, {}, {}};
    static const int64_t extremes[] = {std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max(), -1, 0, 1};
    static const char* words[] = {"", "a", "a\0", "a\0b", "ab", "b", "\xc3\xa9", "z"};
    for (size_t row = 0; row < count; ++row) {
        data.valid.push_back(draw(5) != 0);
        data.ints.push_back(draw(3) ? static_cast<int64_t>(draw(7)) - 3 : extremes[draw(5)]);
        data.reals.push_back(special_double());
        const auto choice = draw(8);
        data.words.emplace_back(words[choice], choice == 2 ? 2 : choice == 3 ? 3 : std::strlen(words[choice]));
        data.truth.push_back(draw(2));
    }
    return data;
}
// The rule under test, stated directly. Classes: placement-dependent ranks of
// value, NaN and null; NaN only for doubles.
struct Rule {
    bool descending, nulls_first;
    int klass(const Data& data, size_t row) const {
        if (!data.valid[row]) return nulls_first ? 0 : 2;
        if (data.type == Type::Double && std::isnan(data.reals[row])) return 1;
        return nulls_first ? 2 : 0;
    }
    bool value_less(const Data& data, size_t a, size_t b) const {
        switch (data.type) {
        case Type::Int64: return data.ints[a] < data.ints[b];
        case Type::Double: return data.reals[a] < data.reals[b]; // -0 == +0
        case Type::Utf8: return data.words[a] < data.words[b];   // bytewise
        case Type::Bool: return !data.truth[a] && data.truth[b];
        }
        return false;
    }
    // -1, 0 or 1 under this key's direction and placement.
    int compare(const Data& data, size_t a, size_t b) const {
        const int left = klass(data, a), right = klass(data, b);
        if (left != right) return left < right ? -1 : 1;
        if (left != (nulls_first ? 2 : 0)) return 0;
        const bool less = value_less(data, a, b), greater = value_less(data, b, a);
        if (!less && !greater) return 0;
        return (less != descending) ? -1 : 1;
    }
};

// Arrow buffers for one Data, with every chunk as an offset view of them.
struct Buffers {
    std::vector<uint8_t> validity, truth;
    std::vector<int32_t> offsets{0};
    std::string text = "-";
    Buffers(const Data& data) {
        validity.assign(data.size() / 8 + 1, 0);
        truth.assign(data.size() / 8 + 1, 0);
        offsets[0] = 1; // a nonzero first offset must be rebased on import
        for (size_t row = 0; row < data.size(); ++row) {
            if (data.valid[row]) validity[row / 8] |= static_cast<uint8_t>(1u << (row % 8));
            if (data.truth[row]) truth[row / 8] |= static_cast<uint8_t>(1u << (row % 8));
            text += data.words[row];
            offsets.push_back(static_cast<int32_t>(text.size()));
        }
    }
};
inline ma_column* import_rows(ma_context* ctx, const Data& data, Buffers& buffers, int64_t offset, int64_t length) {
    const char* formats[] = {"l", "g", "u", "b"};
    const void* values = data.type == Type::Int64 ? static_cast<const void*>(data.ints.data())
                       : data.type == Type::Double ? static_cast<const void*>(data.reals.data())
                       : data.type == Type::Bool ? static_cast<const void*>(buffers.truth.data())
                                                 : static_cast<const void*>(buffers.offsets.data());
    Fixture fixture(formats[static_cast<int>(data.type)], length,
                    data.type == Type::Utf8 ? std::initializer_list<const void*>{buffers.validity.data(), values, buffers.text.data()}
                                            : std::initializer_list<const void*>{buffers.validity.data(), values}, -1);
    fixture.array.offset = offset;
    return import(ctx, fixture);
}
// Random chunking (including empty chunks) of the same rows.
struct Chunked {
    std::vector<ma_column*> chunks;
    ma_chunked_column* collection = nullptr;
    Chunked(ma_context* ctx, const Data& data, Buffers& buffers) {
        int64_t start = 0;
        const auto count = static_cast<int64_t>(data.size());
        do {
            const auto length = static_cast<int64_t>(draw(static_cast<uint64_t>(count - start) + 1));
            chunks.push_back(import_rows(ctx, data, buffers, start, length));
            start += length;
        } while (start < count || draw(3) == 0);
        collection = chunked(ctx, chunks[0], chunks);
    }
    ~Chunked() {
        ma_chunked_release(collection);
        for (auto* chunk : chunks) ma_column_release(chunk);
    }
};
inline std::vector<uint64_t> indices_of(ma_column* column) {
    Export output;
    CHECK(ma_column_export(column, &output.array, &output.schema) == MA_OK);
    CHECK(std::strcmp(output.schema.format, "L") == 0 && !(output.schema.flags & ARROW_FLAG_NULLABLE));
    CHECK(output.array.null_count == 0 && output.array.offset == 0);
    std::vector<uint64_t> result(static_cast<size_t>(output.array.length));
    if (!result.empty()) std::memcpy(result.data(), output.array.buffers[1], result.size() * 8);
    ma_column_release(column);
    return result;
}
inline std::vector<uint64_t> reference(size_t count, const std::vector<std::pair<const Data*, Rule>>& keys) {
    std::vector<uint64_t> order(count);
    std::iota(order.begin(), order.end(), uint64_t{0});
    std::stable_sort(order.begin(), order.end(), [&](uint64_t a, uint64_t b) {
        for (const auto& [data, rule] : keys)
            if (const int compared = rule.compare(*data, a, b)) return compared < 0;
        return false;
    });
    return order;
}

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
            for (auto& field : self->fields) if (field.release) field.release(&field);
            schema->release = nullptr;
        };
        root.private_data = this;
    }
    ~RootSchema() { if (root.release) root.release(&root); }
};

