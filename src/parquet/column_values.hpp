#pragma once
// Turns the pages of a column into the values that a reader wants, one for each row.

#include "column_pages.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <optional>
#include <string_view>
#include <vector>

namespace ma::parquet_scan::fast {

// What the values of a column's dictionary map to.
template<class Out> class IndexTable {
public:
    explicit IndexTable(const ColumnView& column) : count_(uint32_t(column.dictionary.rows)) {
        unsigned width = 0;
        for (const ColumnPart& part : column.parts) width = std::max<unsigned>(width, part.width);
        // map_indices() needs an entry for every index that it can read.
        const size_t size = std::max(size_t(count_), size_t(1) << std::min(width, kMaxTableWidth));
        if (size > small_.size()) large_.resize(size);
        std::fill(data() + count_, data() + size, Out{});
    }
    Out* data() noexcept { return large_.empty() ? small_.data() : large_.data(); }

    // Writes the entry of each row. False if the part is damaged.
    bool map(const ColumnPart& part, Out* out) noexcept {
        const Out* const entries = data();
        if (part.width <= kMaxTableWidth) return map_indices(part.indices(), entries, count_, out, part.rows);
        return map_each(part.indices(), count_, out, part.rows, [&](uint32_t index) { return entries[index]; });
    }

private:
    uint32_t count_;
    std::array<Out, 4096> small_;  // not initialized
    std::vector<Out> large_;
};

template<class T> inline T load_value(const uint8_t* values, int64_t i) noexcept {
    T value;
    std::memcpy(&value, values + size_t(i) * sizeof(T), sizeof(T));
    return value;
}

// Writes fn(value, valid) for each row of a row group of a number column. With a dictionary that is not
// large, fn runs once for each of its values, used or not. `valid` is true before each call; if fn clears it
// for any value, the column cannot be used. `rows` is the number of the row group or a RowRange.
template<class T, class Rows, class Out, class Fn>
inline bool read_rg_mapped(const MappedParquet& mp, const Rows& rows, int col, Out* dst, RowGroupPages& pages, Fn&& fn) {
    const ColumnView view = pages.get(mp, rows, col);
    if (!view || value_width(mp.column(col)) != sizeof(T)) return false;
    const ColumnPart& dictionary = view.dictionary;
    bool ok = true;
    // Copies of what lies in memory let the compiler use vector instructions.
    const auto map = [&](const ColumnPart& values, Out* out) {
        const uint8_t* const from = values.data;
        const int64_t count = values.rows;
        bool good = true;
        for (int64_t i = 0; i < count; ++i) {
            bool valid = true;
            out[i] = fn(load_value<T>(from, i), valid);
            good &= valid;
        }
        ok &= good;
    };
    int64_t indexed = 0;
    for (const ColumnPart& part : view.parts) indexed += part.plain ? 0 : part.rows;
    std::optional<IndexTable<Out>> table;
    if (indexed && dictionary.rows <= std::max<int64_t>(4096, indexed / 2)) {
        table.emplace(view);
        map(dictionary, table->data());
    }
    for (const ColumnPart& part : view.parts) {
        if (part.plain) {
            map(part, dst);
        } else if (!(table ? table->map(part, dst)
                           : map_each(part.indices(), uint32_t(dictionary.rows), dst, part.rows, [&](uint32_t index) {
                                 bool valid = true;
                                 const Out out = fn(load_value<T>(dictionary.data, index), valid);
                                 ok &= valid;
                                 return out;
                             }))) {
            return false;
        }
        dst += part.rows;
    }
    return ok;
}

// The same for a column of strings, which fn(string) gets. With a dictionary, it runs once for each of its values in
// order, used or not, before other rows.
template<class Rows, class Out, class Fn>
inline bool read_rg_mapped_str(const MappedParquet& mp, const Rows& rows, int col, Out* dst, RowGroupPages& pages, Fn&& fn) {
    const ColumnView view = pages.get(mp, rows, col);
    if (!view || mp.column(col).physical_type != PT_BYTE_ARRAY) return false;
    const auto map_strings = [&](const ColumnPart& part, Out* out) {
        const uint8_t* at = part.data;
        std::string_view text;
        for (int64_t i = 0; i < part.rows; ++i) {
            if (!next_string(at, part.end, text)) return false;
            out[i] = fn(text);
        }
        return at == part.end;
    };
    IndexTable<Out> table(view);
    if (!map_strings(view.dictionary, table.data())) return false;
    for (const ColumnPart& part : view.parts) {
        if (!(part.plain ? map_strings(part, dst) : table.map(part, dst))) return false;
        dst += part.rows;
    }
    return true;
}

} // namespace ma::parquet_scan::fast
