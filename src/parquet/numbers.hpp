#pragma once

#include "ma/detail/cpu.hpp"
#include "pages.hpp"

#include <parquet/column_page.h>
#include <parquet/column_reader.h>
#include <parquet/file_reader.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace ma::parquet_scan::numbers {

// Parquet's hybrid RLE / bit-packed stream starts each run with a
// variable-length unsigned integer. Zero indicates an invalid run.
inline uint32_t run_header(const uint8_t*& data, const uint8_t* end) {
    uint32_t result = 0;
    for (unsigned shift = 0; shift < 32 && data < end; shift += 7) {
        const uint8_t byte = *data++;
        if (shift == 28 && byte > 15) return 0;
        result |= uint32_t(byte & 127) << shift;
        if (!(byte & 128)) return result;
    }
    return 0;
}

// Fuse unpacking and dictionary lookup. The dictionary is padded out to
// 2^bits, so invalid indices cannot access uninitialized or unrelated data.
// Check the largest index before the output becomes visible.
template<unsigned bits, class T>
bool unpack(const uint8_t* data, const uint8_t* end, T* dest, int64_t rows, T* values, uint32_t size) {
    constexpr uint32_t mask = (1u << bits) - 1;
    if (size > mask + 1) return false;
    std::fill(values + size, values + mask + 1, T{});
    uint32_t largest = 0;
    while (rows > 0) {
        const auto header = run_header(data, end);
        const int64_t count = header >> 1;
        if (!count) return false;
        if (!(header & 1)) {
            constexpr int bytes = (bits + 7) / 8;
            if (end - data < bytes || count > rows) return false;
            uint32_t id = 0;
            std::memcpy(&id, data, bytes);
            data += bytes;
            if (id >= size) return false;
            std::fill_n(dest, count, values[id]);
            dest += count;
            rows -= count;
            continue;
        }

        // Each literal group stores eight indices in exactly 'bits' bytes.
        // Only the final group may be padded with up to seven dummy indices.
        if (end - data < count * bits || count * 8 > rows + 7) return false;
        const int64_t full = std::min(count, rows / 8);
        for (int64_t group = 0; group < full; ++group) {
            constexpr int per_word = bits <= 8 ? 8 : 4;
            constexpr int bytes = (per_word * bits + 7) / 8;
            for (int j = 0; j < 8; j += per_word) {
                uint64_t word = 0;
                std::memcpy(&word, data + (j * bits) / 8, bytes);
                word >>= (j * bits) % 8;
                for (int k = 0; k < per_word; ++k) {
                    const uint32_t id = (word >> (k * bits)) & mask;
                    largest = std::max(largest, id);
                    dest[j + k] = values[id];
                }
            }
            dest += 8;
            data += bits;
        }
        rows -= full * 8;
        if (full != count) {
            for (int64_t i = 0; i < rows; ++i) {
                const auto id = static_cast<uint32_t>(detail::cpu::load_bits(data, i * bits, bits));
                largest = std::max(largest, id);
                dest[i] = values[id];
            }
            data += bits;
            rows = 0;
        }
    }
    return data == end && largest < size;
}

// Proleptic Gregorian year of a signed day count since 1970-01-01, using
// Howard Hinnant's civil_from_days. Every int32 day count gives an int32 year.
inline int32_t year_from_days(int32_t days) {
    const int64_t z = int64_t{days} + 719468;
    const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    const auto doe = static_cast<uint32_t>(z - era * 146097);
    const uint32_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const uint32_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const uint32_t mp = (5 * doy + 2) / 153;
    return static_cast<int32_t>(int64_t{yoe} + era * 400 + (mp >= 10));
}

inline void years_in_place(int32_t* values, int64_t count) {
    for (int64_t i = 0; i < count; ++i) values[i] = year_from_days(values[i]);
}

// Decode one dictionary page followed by one flat, fully defined V1 index
// page (optional column, definition level 1). Returns false for any other
// layout, before or while writing; callers then decode the whole group again
// with ColumnReader, which rewrites every output value. Do not trust null
// counts or assume a particular writer's run sizes. 'years' converts each
// int32 dictionary entry once instead of every row.
template<class T>
bool decode_dictionary(const pages::Page& dict, const pages::Page& page, int64_t rows, T* output, int64_t divisor,
                       bool years = false) {
    using parquet::Encoding;
    if (dict.kind != pages::Kind::dictionary || page.kind != pages::Kind::data) return false;
    std::array<T, 4096> values;
    const auto size = dict.values;
    if (size <= 0 || size > int(values.size()) || dict.size != size * int64_t(sizeof(T)) ||
        (dict.encoding != Encoding::PLAIN && dict.encoding != Encoding::PLAIN_DICTIONARY)) return false;
    std::memcpy(values.data(), dict.data, static_cast<size_t>(dict.size));
    if (divisor != 1) {
        // Convert once per dictionary entry. A fractional entry could be
        // unused, so let the regular reader validate only referenced rows.
        for (int i = 0; i < size; ++i) {
            if (values[i] % divisor) return false;
            values[i] /= divisor;
        }
    }
    if constexpr (std::is_same_v<T, int32_t>) {
        if (years) years_in_place(values.data(), size);
    }
    if (page.size < 7 || page.values != rows || page.levels != Encoding::RLE ||
        (page.encoding != Encoding::PLAIN_DICTIONARY && page.encoding != Encoding::RLE_DICTIONARY)) return false;
    uint32_t levels = 0;
    std::memcpy(&levels, page.data, sizeof(levels));
    if (levels < 2 || levels > 6 || levels + 5 > uint64_t(page.size)) return false;
    const uint8_t* data = page.data + 4;
    auto* limit = data + levels;
    if (run_header(data, limit) != rows * 2 || data != limit - 1 || *data != 1) return false;

    // Resolve the bit width once per page so the compiler can unroll
    // every group and use fixed shifts and masks.
    static constexpr std::array unpackers{
        &unpack<1, T>, &unpack<2, T>, &unpack<3, T>, &unpack<4, T>,
        &unpack<5, T>, &unpack<6, T>, &unpack<7, T>, &unpack<8, T>,
        &unpack<9, T>, &unpack<10, T>, &unpack<11, T>, &unpack<12, T>,
    };
    const auto width = *limit;
    if (!width || width > unpackers.size()) return false;
    return unpackers[width - 1](limit + 1, page.data + page.size, output, rows, values.data(), size);
}

// Whether a column chunk can use decode_dictionary at all.
inline bool dictionary_layout(const parquet::ColumnChunkMetaData& meta, const parquet::ColumnDescriptor& desc) {
    return meta.has_dictionary_page() && meta.encodings().size() == 1 &&
           meta.encodings().front() == parquet::Encoding::PLAIN_DICTIONARY &&
           desc.max_definition_level() == 1 && !desc.max_repetition_level();
}

// The same decode from pages already decompressed by pages::Reader.
template<class T>
bool read_dictionary(const std::vector<pages::Page>& pages, int64_t rows, T* output, int64_t divisor,
                     bool years = false) {
    return pages.size() == 2 && decode_dictionary(pages[0], pages[1], rows, output, divisor, years);
}

// The same decode reading pages through libparquet.
template<class T>
bool read_dictionary(parquet::RowGroupReader& group, int column, int64_t rows, T* output, int64_t divisor,
                     bool years = false) {
    using parquet::PageType;
    if (!dictionary_layout(*group.metadata()->ColumnChunk(column), *group.metadata()->schema()->Column(column)))
        return false;
    auto reader = group.GetColumnPageReader(column);
    const auto first = reader->NextPage();
    if (!first || first->type() != PageType::DICTIONARY_PAGE) return false;
    const auto& d = static_cast<const parquet::DictionaryPage&>(*first);
    // libparquet decompresses every page into one reused buffer: keep the
    // dictionary bytes before reading the next page.
    const std::vector<uint8_t> bytes(d.data(), d.data() + d.size());
    const pages::Page dict{pages::Kind::dictionary, d.num_values(), d.encoding(), parquet::Encoding::RLE,
                           bytes.data(), static_cast<int64_t>(bytes.size())};
    const auto second = reader->NextPage();
    if (!second || second->type() != PageType::DATA_PAGE) return false;
    const auto& v = static_cast<const parquet::DataPageV1&>(*second);
    const pages::Page page{pages::Kind::data, v.num_values(), v.encoding(), v.definition_level_encoding(), v.data(), v.size()};
    return decode_dictionary(dict, page, rows, output, divisor, years) && !reader->NextPage();
}

} // namespace ma::parquet_scan::numbers
