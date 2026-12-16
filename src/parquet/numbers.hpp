#pragma once

#include "ma/detail/cpu.hpp"

#include <parquet/column_page.h>
#include <parquet/column_reader.h>
#include <parquet/file_reader.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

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

// Handle a single dictionary and one flat, fully defined V1 index page.
// Other layouts fall through to ColumnReader, which rewrites every output
// value. Do not trust null counts or assume a particular writer's run sizes.
template<class T>
bool read_dictionary(parquet::RowGroupReader& group, int column, int64_t rows, T* output, int64_t divisor) {
    using parquet::Encoding;
    using parquet::PageType;
    const auto meta = group.metadata()->ColumnChunk(column);
    if (!meta->has_dictionary_page() || meta->encodings().size() != 1 ||
        meta->encodings().front() != Encoding::PLAIN_DICTIONARY) return false;
    const auto* desc = group.metadata()->schema()->Column(column);
    if (desc->max_definition_level() != 1 || desc->max_repetition_level()) return false;
    auto pages = group.GetColumnPageReader(column);
    const auto first = pages->NextPage();
    if (!first || first->type() != PageType::DICTIONARY_PAGE) return false;
    const auto& dict = static_cast<const parquet::DictionaryPage&>(*first);
    std::array<T, 4096> values;
    const auto size = dict.num_values();
    if (size <= 0 || size > int(values.size()) || dict.size() != size * int(sizeof(T)) ||
        (dict.encoding() != Encoding::PLAIN && dict.encoding() != Encoding::PLAIN_DICTIONARY)) return false;
    std::memcpy(values.data(), dict.data(), dict.size());
    if (divisor != 1) {
        // Convert once per dictionary entry. A fractional entry could be
        // unused, so let the regular reader validate only referenced rows.
        for (int i = 0; i < size; ++i) {
            if (values[i] % divisor) return false;
            values[i] /= divisor;
        }
    }
    const auto second = pages->NextPage();
    if (!second || second->type() != PageType::DATA_PAGE) return false;
    const auto& page = static_cast<const parquet::DataPageV1&>(*second);
    if (page.size() < 7 || page.num_values() != rows || page.definition_level_encoding() != Encoding::RLE ||
        (page.encoding() != Encoding::PLAIN_DICTIONARY && page.encoding() != Encoding::RLE_DICTIONARY)) return false;
    uint32_t levels = 0;
    std::memcpy(&levels, page.data(), sizeof(levels));
    if (levels < 2 || levels > 6 || levels + 5 > uint32_t(page.size())) return false;
    const uint8_t* data = page.data() + 4;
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
    return unpackers[width - 1](limit + 1, page.data() + page.size(), output, rows, values.data(), size) &&
           !pages->NextPage();
}

} // namespace ma::parquet_scan::numbers
