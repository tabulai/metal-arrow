#pragma once

#include "ma/detail/backend.hpp"
#include "pages.hpp"

#include <parquet/column_reader.h>
#include <parquet/file_reader.h>
#include <parquet/column_page.h>
#include <parquet/encoding.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace ma::parquet_scan {

// Flat optional columns have definition level 0 or 1. A reduction lets the
// compiler check entire vectors at once, including files without statistics.
inline bool all_defined(const int16_t* levels, int64_t count) {
    int16_t invalid = 0;
    for (int64_t i = 0; i < count; ++i) invalid |= levels[i] ^ 1;
    return invalid == 0;
}

#if defined(__ARM_NEON)
// Reject rows missing the first three bytes of a literal. Each block tests
// 16 possible starting positions, touching 18 bytes. Overlap at the ends
// avoids a scalar tail. For fewer than 16 starts we may see extra candidates,
// but every positive result still goes through the exact ordered search.
inline bool possible_prefix(std::string_view text, std::string_view literal, size_t starts) {
    if (literal.size() < 3 || text.size() < 18) return true;
    const auto x = vdupq_n_u8(literal[0]);
    const auto y = vdupq_n_u8(literal[1]);
    const auto z = vdupq_n_u8(literal[2]);
    const auto block = [&](size_t index) {
        const auto* ptr = reinterpret_cast<const uint8_t*>(text.data()) + index;
        const auto a = vceqq_u8(vld1q_u8(ptr), x);
        const auto b = vceqq_u8(vld1q_u8(ptr + 1), y);
        const auto c = vceqq_u8(vld1q_u8(ptr + 2), z);
        return vandq_u8(vandq_u8(a, b), c);
    };
    const size_t last = starts > 16 ? starts - 16 : 0;
    auto mask = vorrq_u8(block(0), block(last));
    if (starts > 32) {
        mask = vorrq_u8(mask, vorrq_u8(block(16), block(last - 16)));
        for (size_t i = 32; i + 32 < starts; i += 16) {
            if (vmaxvq_u8(mask)) return true;
            mask = block(i);
        }
    }
    return vmaxvq_u8(mask) != 0;
}
#endif

inline int32_t ordered_match(std::string_view text, std::string_view first, std::string_view second) {
    if (text.size() < first.size() + second.size()) return -1;
#if defined(__ARM_NEON)
    // The first literal must leave room for the second, and vice versa.
    const size_t starts = text.size() - first.size() - second.size() + 1;
    if (!possible_prefix(text, first, starts) ||
        !possible_prefix(text.substr(first.size()), second, starts)) return -1;
#endif
    const auto pos = text.substr(0, text.size() - second.size()).find(first);
    return pos != text.npos && text.find(second, pos + first.size()) != text.npos ? 0 : -1;
}

// The first 'count' code points of valid UTF-8, like Arrow's
// utf8_slice_codeunits(text, 0, count). Continuation bytes never start one.
inline std::string_view utf8_prefix(std::string_view text, int32_t count) {
    size_t end = 0;
    for (int32_t seen = 0; end < text.size(); ++end) {
        if ((static_cast<uint8_t>(text[end]) & 0xC0) != 0x80 && seen++ == count) break;
    }
    return text.substr(0, end);
}

struct StringPredicate {
    std::string op;
    std::vector<std::string> args;
    int32_t prefix = 0; // code points compared by prefix_index_in

    // Ops that return an int32 label code with a validity bitmap.
    bool codes() const { return op == "index_in" || op == "prefix_index_in"; }

    // A nonnegative result is both a match and, for index_in, the first code.
    int32_t match(parquet::ByteArray bytes) const {
        auto text = bytes.len ? static_cast<std::string_view>(bytes) : std::string_view{};
        if (op == "prefix_index_in") text = utf8_prefix(text, prefix);
        if (op == "starts_with") return text.starts_with(args[0]) ? 0 : -1;
        if (op == "ends_with") return text.ends_with(args[0]) ? 0 : -1;
        if (op == "contains") return text.find(args[0]) != text.npos ? 0 : -1;
        if (op == "contains_in_order") return ordered_match(text, args[0], args[1]);
        const auto it = std::find(args.begin(), args.end(), text);
        return it == args.end() ? -1 : static_cast<int32_t>(it - args.begin());
    }
};

// Each worker owns whole bytes inside its range. Adjacent groups (or decoded
// batches) can meet in a partial byte, so merge only those edges atomically.
template<class Lookup>
inline int64_t write_matches(int64_t offset, int64_t count, uint8_t* bits, int32_t* codes, Lookup lookup) {
    int64_t misses = 0;
    auto pack = [&](int64_t i, int n) {
        uint8_t mask = 0;
        for (int j = 0; j < n; ++j) {
            const auto code = lookup(i + j);
            mask |= static_cast<unsigned>(code >= 0) << j;
            if (codes) codes[offset + i + j] = std::max(code, 0);
        }
        if (codes) misses += n - std::popcount(mask);
        return mask;
    };
    int64_t i = 0;
    auto edge = [&](int n) {
        const auto pos = offset + i;
        std::atomic_ref<uint8_t>(bits[pos / 8]).fetch_or(
            static_cast<uint8_t>(pack(i, n) << (pos % 8)), std::memory_order_relaxed);
        i += n;
    };
    if (offset % 8) edge(static_cast<int>(std::min(count, 8 - offset % 8)));
    for (; i + 8 <= count; i += 8) bits[(offset + i) / 8] = pack(i, 8);
    if (i < count) edge(static_cast<int>(count - i));
    return misses;
}

// V1 writers can emit a single dictionary-index page without encoding
// statistics. libparquet then hides the index stream from ColumnReader.
// Check the actual pages before writing. Other layouts use ColumnReader.
// Whether a column chunk can use decode_dictionary_strings at all.
inline bool string_dictionary_layout(const parquet::ColumnChunkMetaData& meta, const parquet::ColumnDescriptor& desc) {
    using parquet::Encoding;
    return meta.has_dictionary_page() && meta.encodings().size() == 1 &&
           meta.encodings().front() == Encoding::PLAIN_DICTIONARY &&
           desc.physical_type() == parquet::Type::BYTE_ARRAY && desc.max_definition_level() == 1 &&
           !desc.max_repetition_level();
}

// Match a dictionary once per label, then map one V1 index page. Returns
// -1 before writing anything for other layouts.
inline int64_t decode_dictionary_strings(const pages::Page& dict, const pages::Page& page,
                                         const parquet::ColumnDescriptor* desc, int64_t rows, int64_t offset,
                                         const StringPredicate& pred, uint8_t* output, uint8_t* validity) {
    using detail::Error;
    using parquet::Encoding;
    if (dict.kind != pages::Kind::dictionary || page.kind != pages::Kind::data) return -1;
    if (dict.values <= 0 || dict.values > 1024 || dict.values > dict.size / 4 ||
        (dict.encoding != Encoding::PLAIN && dict.encoding != Encoding::PLAIN_DICTIONARY)) return -1;
    if (page.size < 5 || page.values != rows || page.levels != Encoding::RLE ||
        (page.encoding != Encoding::PLAIN_DICTIONARY && page.encoding != Encoding::RLE_DICTIONARY)) return -1;
    auto plain = parquet::MakeTypedDecoder<parquet::ByteArrayType>(Encoding::PLAIN, desc);
    auto decoder = parquet::MakeDictDecoder<parquet::ByteArrayType>(desc);
    plain->SetData(dict.values, dict.data, static_cast<int>(dict.size));
    decoder->SetDict(plain.get());
    const parquet::ByteArray* labels = nullptr;
    int32_t size = 0;
    decoder->GetDictionary(&labels, &size);
    if (!labels || size != dict.values) throw Error(MA_EINVAL, "invalid Parquet dictionary");
    std::vector<int32_t> mapped(size);
    for (int i = 0; i < size; ++i) mapped[i] = pred.match(labels[i]);

    parquet::LevelDecoder levels;
    const int skip = levels.SetData(Encoding::RLE, 1, page.values, page.data, static_cast<int32_t>(page.size));
    if (skip < 4 || skip >= page.size || page.data[skip] > 32)
        throw Error(MA_EINVAL, "invalid Parquet level or dictionary bit width");
    decoder->SetData(page.values, page.data + skip, static_cast<int>(page.size - skip));
    std::array<int32_t, 4096> ids;
    std::array<int16_t, 4096> definitions;
    auto* codes = pred.codes() ? reinterpret_cast<int32_t*>(output) : nullptr;
    int64_t nulls = 0;
    for (int64_t done = 0; done < rows;) {
        const int n = static_cast<int>(std::min<int64_t>(rows - done, ids.size()));
        if (levels.Decode(n, definitions.data()) != n) throw Error(MA_EINVAL, "invalid Parquet levels");
        if (!all_defined(definitions.data(), n)) throw Error(MA_ENOTSUP, "nullable Parquet strings require PyArrow");
        if (decoder->DecodeIndices(n, ids.data()) != n) throw Error(MA_EINVAL, "missing Parquet indices");
        nulls += write_matches(offset + done, n, codes ? validity : output, codes, [&](int64_t i) {
            const auto id = static_cast<uint32_t>(ids[i]);
            if (id >= mapped.size()) throw Error(MA_EINVAL, "invalid Parquet dictionary index");
            return mapped[id];
        });
        done += n;
    }
    return nulls;
}

// V1 writers can emit a single dictionary-index page without encoding
// statistics. libparquet then hides the index stream from ColumnReader.
// Check the actual pages before writing. Other layouts use ColumnReader.
inline int64_t read_dictionary_page(parquet::RowGroupReader& group, int column, int64_t rows, int64_t offset,
                                    const StringPredicate& pred, uint8_t* output, uint8_t* validity) {
    using detail::Error;
    using parquet::PageType;
    const auto* desc = group.metadata()->schema()->Column(column);
    if (!string_dictionary_layout(*group.metadata()->ColumnChunk(column), *desc)) return -1;
    auto reader = group.GetColumnPageReader(column);
    const auto first = reader->NextPage();
    if (!first || first->type() != PageType::DICTIONARY_PAGE) return -1;
    const auto& d = static_cast<const parquet::DictionaryPage&>(*first);
    // libparquet decompresses every page into one reused buffer: keep the
    // dictionary bytes before reading the next page.
    const std::vector<uint8_t> bytes(d.data(), d.data() + d.size());
    const pages::Page dict{pages::Kind::dictionary, d.num_values(), d.encoding(), parquet::Encoding::RLE,
                           bytes.data(), static_cast<int64_t>(bytes.size())};
    const auto second = reader->NextPage();
    if (!second || second->type() != PageType::DATA_PAGE) return -1;
    const auto& v = static_cast<const parquet::DataPageV1&>(*second);
    const pages::Page page{pages::Kind::data, v.num_values(), v.encoding(), v.definition_level_encoding(), v.data(), v.size()};
    const auto nulls = decode_dictionary_strings(dict, page, desc, rows, offset, pred, output, validity);
    if (nulls >= 0 && reader->NextPage()) throw Error(MA_EINVAL, "extra rows in Parquet string column");
    return nulls;
}

// Fully defined PLAIN BYTE_ARRAY V1 pages, decoded in order. Returns -1
// for other layouts before writing anything.
inline int64_t plain_strings(const std::vector<pages::Page>& pages, int16_t max_def, int64_t rows, int64_t offset,
                             const StringPredicate& pred, uint8_t* output, uint8_t* validity) {
    using detail::Error;
    using parquet::Encoding;
    if (max_def > 1) return -1;
    struct Values { const uint8_t* data; int64_t size; int32_t count; };
    std::vector<Values> found;
    found.reserve(pages.size());
    int64_t total = 0;
    std::array<int16_t, 4096> definitions;
    for (const auto& page : pages) {
        if (page.kind != pages::Kind::data || page.encoding != Encoding::PLAIN) return -1;
        const uint8_t* data = page.data;
        int64_t size = page.size;
        if (max_def == 1) {
            if (page.levels != Encoding::RLE) return -1;
            parquet::LevelDecoder levels;
            const int skip = levels.SetData(Encoding::RLE, 1, page.values, data, static_cast<int32_t>(size));
            if (skip < 4 || skip > size) return -1;
            for (int64_t done = 0; done < page.values;) {
                const int n = static_cast<int>(std::min<int64_t>(page.values - done, definitions.size()));
                if (levels.Decode(n, definitions.data()) != n || !all_defined(definitions.data(), n)) return -1;
                done += n;
            }
            data += skip;
            size -= skip;
        }
        found.push_back({data, size, page.values});
        total += page.values;
    }
    if (total != rows) return -1;
    // Validate every length before writing so a bad page cannot leave
    // partial output behind.
    for (const auto& v : found) {
        int64_t pos = 0;
        for (int32_t i = 0; i < v.count; ++i) {
            uint32_t len = 0;
            if (v.size - pos < 4) return -1;
            std::memcpy(&len, v.data + pos, 4);
            pos += 4;
            if (static_cast<uint64_t>(v.size - pos) < len) return -1;
            pos += len;
        }
        if (pos != v.size) return -1;
    }
    auto* codes = pred.codes() ? reinterpret_cast<int32_t*>(output) : nullptr;
    int64_t nulls = 0, start = offset;
    for (const auto& v : found) {
        const uint8_t* cursor = v.data;
        // write_matches visits rows in increasing order.
        nulls += write_matches(start, v.count, codes ? validity : output, codes, [&](int64_t) {
            uint32_t len = 0;
            std::memcpy(&len, cursor, 4);
            const parquet::ByteArray value(len, cursor + 4);
            cursor += 4 + len;
            return pred.match(value);
        });
        start += v.count;
    }
    return nulls;
}

// Reject malformed predicates before any decoding route runs.
inline void check_predicate(const StringPredicate& pred) {
    using detail::Error;
    if (pred.codes() || pred.op == "is_in") {
        if (pred.args.size() > INT32_MAX) throw Error(MA_EOVERFLOW, "too many string labels");
        if (pred.op == "prefix_index_in" && pred.prefix < 1) throw Error(MA_EINVAL, "prefix length must be positive");
    } else if (pred.op == "contains_in_order") {
        if (pred.args.size() != 2) throw Error(MA_EINVAL, "expected two literal substrings");
    } else if (pred.args.size() != 1 || (pred.op != "equal" && pred.op != "starts_with" &&
               pred.op != "ends_with" && pred.op != "contains")) {
        throw Error(MA_EINVAL, "invalid string predicate");
    }
}

inline int64_t read_strings(parquet::RowGroupReader& group, int column, int64_t rows, int64_t offset,
                            const StringPredicate& pred, uint8_t* output, uint8_t* validity) {
    using detail::Error;
    using parquet::ExposedEncoding;
    const bool index = pred.codes();
    check_predicate(pred);
    if (!rows) return 0;
    const auto direct = read_dictionary_page(group, column, rows, offset, pred, output, validity);
    if (direct >= 0) return direct;
    auto source = group.ColumnWithExposeEncoding(column, ExposedEncoding::DICTIONARY);
    const auto level = source->descr()->max_definition_level();
    if (source->type() != parquet::Type::BYTE_ARRAY || level > 1 || source->descr()->max_repetition_level())
        throw Error(MA_ENOTSUP, "string predicate requires a flat BYTE_ARRAY");
    auto& reader = static_cast<parquet::ByteArrayReader&>(*source);
    const bool exposed = reader.GetExposedEncoding() == ExposedEncoding::DICTIONARY;
    const bool memoize = !exposed && group.metadata()->ColumnChunk(column)->has_dictionary_page();
    uint8_t* bits = index ? validity : output;
    auto* codes = index ? reinterpret_cast<int32_t*>(output) : nullptr;
    constexpr int64_t batch = 4096;
    std::array<int16_t, batch> definitions;
    std::array<int32_t, batch> ids;
    std::array<parquet::ByteArray, batch> values;
    std::vector<int32_t> mapped;
    int64_t nulls = 0;
    for (int64_t done = 0; done < rows;) {
        const auto limit = std::min(rows - done, batch);
        int64_t count = 0;
        const parquet::ByteArray* dict = nullptr;
        int32_t size = 0;
        auto* def = level ? definitions.data() : nullptr;
        const auto n = exposed
            ? reader.ReadBatchWithDictionary(limit, def, nullptr, ids.data(), &count, &dict, &size)
            : reader.ReadBatch(limit, def, nullptr, values.data(), &count);
        if (n <= 0 || n > limit) throw Error(MA_EINVAL, "invalid Parquet string batch length");
        if (count != n || (def && !all_defined(def, n)))
            throw Error(MA_ENOTSUP, "null Parquet strings require the Arrow reader");
        if (exposed) {
            if (mapped.empty()) {
                if (!dict || size <= 0) throw Error(MA_EINVAL, "missing Parquet dictionary");
                mapped.reserve(size);
                for (int32_t i = 0; i < size; ++i) mapped.push_back(pred.match(dict[i]));
            }
            nulls += write_matches(offset + done, n, bits, codes, [&](int64_t i) {
                const auto id = static_cast<uint32_t>(ids[i]);
                if (id >= mapped.size()) throw Error(MA_EINVAL, "Parquet dictionary index out of range");
                return mapped[id];
            });
        } else if (memoize) {
            // Writers without page encoding statistics (including DuckDB)
            // cannot expose indices. ReadBatch still reuses dictionary bytes.
            // Cache only within this batch: mixed/plain pages may reuse memory.
            struct Entry { const uint8_t* ptr; uint32_t len; int32_t code; };
            std::array<Entry, 256> cache{};
            nulls += write_matches(offset + done, n, bits, codes, [&](int64_t i) {
                const auto& v = values[i];
                auto& entry = cache[reinterpret_cast<uintptr_t>(v.ptr) % cache.size()];
                if (!v.ptr || entry.ptr != v.ptr || entry.len != v.len)
                    entry = {v.ptr, v.len, pred.match(v)};
                return entry.code;
            });
        } else if (pred.op == "contains_in_order") {
            const std::string_view first = pred.args[0], second = pred.args[1];
            write_matches(offset + done, n, bits, nullptr, [&](int64_t i) {
                const auto& v = values[i];
                return ordered_match(v.len ? static_cast<std::string_view>(v) : std::string_view{}, first, second);
            });
        } else {
            nulls += write_matches(offset + done, n, bits, codes,
                                   [&](int64_t i) { return pred.match(values[i]); });
        }
        done += n;
    }
    if (reader.HasNext()) throw Error(MA_EINVAL, "extra rows in Parquet string column");
    return nulls;
}

} // namespace ma::parquet_scan
