// The readers of single columns when the footer lies about them: contradictory or wrong statistics,
// unsigned numbers, decimals and impossible offsets, and then with any damage to files and compressed pages.
// Nothing here runs on the GPU, which must never decode damaged pages: it might not recover.
#include "../../src/parquet/tpch_common.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s failed line %d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

using namespace ma::parquet_scan::fast;
using namespace ma::parquet_scan::tpch;

namespace {

// Writes the compact protocol. All structs of a file have few fields, so each header takes one byte.
class Writer {
public:
    std::string out;

    void begin() { ids_.push_back(0); }
    void end() {
        out.push_back(0);
        ids_.pop_back();
    }
    void field(int id, uint8_t type) { out.push_back(char((id - std::exchange(ids_.back(), id)) << 4 | type)); }
    void varint(uint64_t v) {
        for (; v > 127; v >>= 7) out.push_back(char(v | 128));
        out.push_back(char(v));
    }
    void number(int id, uint8_t type, int64_t v) {
        field(id, type);
        varint(uint64_t(v) << 1 ^ uint64_t(v >> 63));
    }
    void text(int id, std::string_view s) {
        field(id, thrift::kBinary);
        varint(s.size());
        out += s;
    }
    void list(int id, size_t size) {
        field(id, thrift::kList);
        out.push_back(char(size << 4 | thrift::kStruct));
    }

private:
    std::vector<int> ids_;
};

std::string bytes_of(int64_t v, size_t size) { return {reinterpret_cast<const char*>(&v), size}; }

// A required column "x" with one row group.
struct Column {
    std::vector<int64_t> values{7, 7, 7, 7, 7, 7, 7, 7};
    std::vector<std::string> texts;  // if there are any, the column has these instead
    int level = 0;           // of Zstd, 0 for pages that are not compressed
    bool wide = false;       // INT64 instead of INT32
    bool dictionary = false;
    size_t pages = 1;        // that share the values, without a dictionary
    int converted_type = -1;
    int scale = 0;           // of a decimal
    int unsigned_bits = 0;   // of an unsigned logical type; 0 without one
    std::optional<std::pair<int64_t, int64_t>> range{{7, 7}};  // in the statistics
    std::optional<int64_t> dictionary_offset, data_offset, stored_size;  // instead of the right ones
};

std::string bytes_of(const Column& column) {
    const size_t width = column.wide ? 8 : 4;
    const int type = !column.texts.empty() ? PT_BYTE_ARRAY : column.wide ? PT_INT64 : PT_INT32;
    std::string file = "PAR1";
    auto page = [&](bool dictionary, int encoding, size_t count, const std::string& data) {
        std::string stored = data;
        if (column.level) {
            stored.resize(ZSTD_compressBound(data.size()));
            stored.resize(ZSTD_compress(stored.data(), stored.size(), data.data(), data.size(), column.level));
        }
        Writer w;
        w.begin();
        w.number(1, thrift::kI32, dictionary ? 2 : 0);
        w.number(2, thrift::kI32, int64_t(data.size()));
        w.number(3, thrift::kI32, int64_t(stored.size()));
        w.field(dictionary ? 7 : 5, thrift::kStruct);
        w.begin();
        w.number(1, thrift::kI32, int64_t(count));
        w.number(2, thrift::kI32, encoding);
        if (!dictionary) {
            w.number(3, thrift::kI32, ENC_RLE);
            w.number(4, thrift::kI32, ENC_RLE);
        }
        w.end();
        w.end();
        file += w.out + stored;
    };
    std::vector<int64_t> distinct;
    std::string plain, indices(1, 8);  // the indices take a byte each, in one bit-packed run
    CHECK(column.values.size() % 8 == 0 && column.values.size() < 512);
    indices.push_back(char(column.values.size() / 8 << 1 | 1));
    for (const int64_t v : column.values) {
        auto at = std::find(distinct.begin(), distinct.end(), v);
        if (at == distinct.end()) at = distinct.insert(at, v);
        indices.push_back(char(at - distinct.begin()));
        plain += bytes_of(v, width);
    }
    if (type == PT_BYTE_ARRAY) plain.clear();
    for (const std::string& text : column.texts) plain += bytes_of(int64_t(text.size()), 4) + text;
    const size_t count = type == PT_BYTE_ARRAY ? column.texts.size() : column.values.size();
    const auto begin = int64_t(file.size());
    if (column.dictionary) {
        std::string values;
        for (const int64_t v : distinct) values += bytes_of(v, width);
        page(true, ENC_PLAIN, distinct.size(), values);
    }
    const auto data = int64_t(file.size());
    if (column.dictionary) page(false, ENC_RLE_DICTIONARY, count, indices);
    else for (size_t part = plain.size() / column.pages, at = 0; at < plain.size(); at += part)
        page(false, ENC_PLAIN, count / column.pages, plain.substr(at, part));

    const auto rows = int64_t(count), size = int64_t(file.size()) - begin;
    Writer w;
    w.begin();
    w.number(1, thrift::kI32, 2);
    w.list(2, 2);
    w.begin();
    w.text(4, "schema");
    w.number(5, thrift::kI32, 1);
    w.end();
    w.begin();
    w.number(1, thrift::kI32, type);
    w.number(3, thrift::kI32, 0);
    w.text(4, "x");
    if (column.converted_type >= 0) w.number(6, thrift::kI32, column.converted_type);
    if (column.scale) w.number(7, thrift::kI32, column.scale);
    if (column.unsigned_bits) {
        w.field(10, thrift::kStruct);
        w.begin();
        w.field(10, thrift::kStruct);
        w.begin();
        w.field(1, thrift::kByte);
        w.out.push_back(char(column.unsigned_bits));
        w.field(2, thrift::kFalse);
        w.end();
        w.end();
    }
    w.end();
    w.number(3, thrift::kI64, rows);
    w.list(4, 1);
    w.begin();
    w.list(1, 1);
    w.begin();
    w.number(2, thrift::kI64, begin);
    w.field(3, thrift::kStruct);
    w.begin();
    w.number(1, thrift::kI32, type);
    w.number(4, thrift::kI32, column.level ? CODEC_ZSTD : CODEC_UNCOMPRESSED);
    w.number(5, thrift::kI64, rows);
    w.number(6, thrift::kI64, size);
    w.number(7, thrift::kI64, column.stored_size.value_or(size));
    w.number(9, thrift::kI64, column.data_offset.value_or(data));
    if (column.dictionary) w.number(11, thrift::kI64, column.dictionary_offset.value_or(begin));
    if (column.range) {
        w.field(12, thrift::kStruct);
        w.begin();
        w.number(3, thrift::kI64, 0);
        w.text(5, bytes_of(column.range->second, width));
        w.text(6, bytes_of(column.range->first, width));
        w.end();
    }
    w.end();
    w.end();
    w.number(2, thrift::kI64, size);
    w.number(3, thrift::kI64, rows);
    w.end();
    w.end();
    return file + w.out + bytes_of(int64_t(w.out.size()), 4) + "PAR1";
}

// Null if the file cannot be opened. It is open until the next call.
const MappedParquet* open(const std::string& file) {
    char path[] = "/tmp/ma_column_pages_XXXXXX";
    const int fd = ::mkstemp(path);
    CHECK(fd >= 0 && ::write(fd, file.data(), file.size()) == ssize_t(file.size()) && !::close(fd));
    static MappedParquet opened;
    const bool good = opened.open_file(path);
    CHECK(!::unlink(path));
    return good ? &opened : nullptr;
}

const MappedParquet& write(const Column& column) {
    const MappedParquet* const file = open(bytes_of(column));
    CHECK(file && file->num_rows() == int64_t(column.values.size()) && file->num_row_groups() == 1);
    return *file;
}

template <class Fn> bool declines(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const ma::detail::Error& error) {
        CHECK(error.status == MA_ENOTSUP);
        return true;
    }
}

// Plans make tables as large as the largest key, so it must not be below the smallest one.
void contradictory_statistics() {
    int64_t first = 0, last = 0;
    Column column{.values = {1, 2, 3, 4, 5, 6, 7, 8}, .wide = true, .range = {{1, 8}}};
    CHECK(read_minmax_i64(write(column), 0, first, last) && first == 1 && last == 8);
    for (const int64_t max : {int64_t(0), int64_t(-1), INT64_MIN, INT64_MIN + 5}) {
        column.range = {{1, max}};
        CHECK(!read_minmax_i64(write(column), 0, first, last));
    }
    column.range.reset();
    CHECK(!read_minmax_i64(write(column), 0, first, last));
}

// Unsigned numbers from half of their range on would turn negative.
void unsigned_numbers() {
    for (const auto [wide, logical] : {std::pair(false, false), {false, true}, {true, false}, {true, true}}) {
        const int64_t half = wide ? INT64_MIN : int64_t(1) << 31;
        Column column{.wide = wide};
        if (logical) column.unsigned_bits = wide ? 64 : 32;
        else column.converted_type = wide ? 14 : 13;
        const auto unusable = [&] {
            const bool out = declines([&] { require_col(write(column), "x", wide ? PT_INT64 : PT_INT32); });
            CHECK(out == declines([&] { require_int_col(write(column), "x"); }));
            return out;
        };
        CHECK(!unusable());
        column.range = {{7, half}};
        CHECK(unusable());
        column.range = {{half, half + 1}};
        CHECK(unusable());
        column.range.reset();
        CHECK(unusable());
        column.unsigned_bits = 0;
        column.converted_type = wide ? 10 : 9;  // signed
        CHECK(!unusable());
    }
}

// A decimal with places after the point is stored as a larger integer.
void decimal_numbers() {
    for (const bool wide : {false, true}) {
        Column column{.wide = wide, .converted_type = 5};
        const auto unusable = [&] {
            const bool out = declines([&] { require_col(write(column), "x", wide ? PT_INT64 : PT_INT32); });
            CHECK(out == declines([&] { require_int_col(write(column), "x"); }));
            return out;
        };
        CHECK(!unusable());
        column.scale = 2;
        CHECK(unusable());
        CHECK(!wide == declines([&] { require_decimal_i64(write(column), "x", 2); }));
        CHECK(declines([&] { require_decimal_i64(write(column), "x", 3); }));
    }
}

// The statistics say that a column has a single value.
void wrong_statistics() {
    std::vector<uint8_t> scratch;
    for (const bool dictionary : {false, true}) {
        Column column{.dictionary = dictionary};
        int32_t value = 0;
        CHECK(try_const_i32_col(write(column), 0, value) && value == 7);
        RowGroupPages pages, others;
        CHECK(has_only(write(column), 0, 0, value, scratch, pages));
        column.values.back() = 8;
        CHECK(try_const_i32_col(write(column), 0, value) && value == 7);
        CHECK(!has_only(write(column), 0, 0, value, scratch, others));
    }
}

// The first header of a chunk says whether it has several pages.
void several_pages() {
    for (const bool dictionary : {false, true})
        for (const int level : {0, 3})
            CHECK(may_be_one_page(write({.level = level, .dictionary = dictionary}), 0, 0));
    for (const size_t pages : {size_t(2), size_t(8)}) CHECK(!may_be_one_page(write({.pages = pages}), 0, 0));
    CHECK(!may_be_one_page(write({.stored_size = 0}), 0, 0));
}

void impossible_offsets() {
    Column column{.dictionary = true};
    const auto dictionary = [&] {
        PaddedBuffer stored, decoded;
        const uint8_t* values = nullptr;
        size_t bytes = 0;
        int32_t count = 0;
        return open_dict_page_only(write(column), 0, 0, stored, decoded, values, bytes, count) &&
               count == 1 && bytes == 4 && load_u32(values) == 7;
    };
    CHECK(dictionary());
    column.data_offset = int64_t(1) << 61;
    column.stored_size = int64_t(1) << 62;
    CHECK(!dictionary());
    column.dictionary_offset = INT64_MIN;
    CHECK(!dictionary());
    column.stored_size = INT64_MAX;
    column.data_offset = INT64_MAX;
    CHECK(!dictionary());
}

void damaged_files() {
    for (const bool dictionary : {false, true}) {
        const std::string intact = bytes_of(Column{.dictionary = dictionary});
        const size_t size = load_u32(intact.data() + intact.size() - 8);
        for (const size_t wrong : {size_t(0), size - 1, size + 1, intact.size() - 11, intact.size(), size_t(UINT32_MAX)})
            CHECK(!open(intact.substr(0, intact.size() - 8) + bytes_of(int64_t(wrong), 4) + "PAR1"));
        for (size_t cut = 0; cut < intact.size(); ++cut) CHECK(!open(intact.substr(0, cut)));

        // Whatever else is damaged, the readers stay within their memory. The numbers may differ.
        unsigned opened = 0, read = 0;
        for (size_t bit = 0; bit < intact.size() * 8; ++bit) {
            std::string damaged = intact;
            damaged[bit / 8] = char(damaged[bit / 8] ^ 1 << bit % 8);
            const MappedParquet* const file = open(damaged);
            if (!file || !file->num_columns()) continue;
            ++opened;
            for (int rg = 0; rg < file->num_row_groups(); ++rg) {
                if (file->row_group(rg).num_rows > 1000) continue;
                RowGroupPages pages;
                std::vector<int64_t> numbers(size_t(file->row_group(rg).num_rows));
                const bool good = read_rg_int(*file, rg, 0, numbers.data(), pages);
                CHECK(may_be_one_page(*file, rg, 0) || !good || numbers.empty());
                read += good;
                PaddedBuffer stored, decoded;
                const uint8_t* values = nullptr;
                size_t bytes = 0;
                int32_t count = 0;
                if (open_dict_page_only(*file, rg, 0, stored, decoded, values, bytes, count))
                    CHECK(std::count(values, values + bytes, 0) >= 0);  // reads them all
                RowPicker picker;
                int64_t number = 0;
                if (picker.open(*file, rg, 0, pages)) picker.get(uint32_t(numbers.size()) - 1, number);
            }
        }
        CHECK(opened > 100 && read > 100);
    }
}

// A few strings are found while their page is decoded, and it is only decoded that far.
void damaged_strings() {
    std::mt19937 random(7);
    const auto pick = [&](size_t end) { return size_t(random()) % end; };
    Column column{.range = {}};
    for (size_t i = 0; i < 6000; ++i) {
        std::string text(pick(40), ' ');
        for (char& c : text) c = char('a' + pick(26));
        for (size_t repeats = pick(4); repeats; --repeats) text += text.substr(0, pick(20));
        column.texts.push_back(std::move(text));
    }
    const std::vector<int64_t> rows{4500, 0, 4501, 17, 1, 2999};
    for (const int level : {1, 3, 19}) {
        column.level = level;
        const std::string intact = bytes_of(column);
        const size_t page = intact.size() - load_u32(intact.data() + intact.size() - 8) - 12;
        unsigned read = 0, refused = 0;
        for (unsigned round = 0; round < 1000; ++round) {
            std::string file = intact;
            if (round % 10 == 1) {
                const size_t at = pick(page);
                std::fill_n(file.begin() + ptrdiff_t(4 + at), std::min(page - at, 1 + pick(2000)), char(-1));
            } else if (round) {
                for (size_t bytes = 1 + pick(3); bytes; --bytes) file[4 + pick(page)] ^= char(1 + pick(255));
            }
            const MappedParquet* const opened = open(file);
            CHECK(opened);
            std::vector<std::string> found;
            const bool good = gather_multi_strings({{opened, 0, &rows, &found}});
            CHECK(good || round);
            for (size_t i = 0; good && i < rows.size(); ++i)
                CHECK(round ? found[i].size() < (1 << 20) : found[i] == column.texts[size_t(rows[i])]);
            ++(good ? read : refused);
        }
        CHECK(read > 100 && refused > 100);
    }
}

} // namespace

int main() {
    contradictory_statistics();
    unsigned_numbers();
    decimal_numbers();
    wrong_statistics();
    several_pages();
    impossible_offsets();
    damaged_files();
    damaged_strings();
    return 0;
}
