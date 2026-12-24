// The readers of single columns when the footer lies about them: contradictory or wrong statistics,
// unsigned numbers, decimals and impossible offsets, and then with any damage to files and compressed pages.
// Nothing here runs on the GPU, which must never decode damaged pages: it might not recover.
#include "../../src/parquet/string_gather.hpp"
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
    bool snappy = false;     // instead of Zstd
    bool wide = false;       // INT64 instead of INT32
    bool dictionary = false;
    size_t pages = 1;        // that share the values
    size_t plain_pages = 0;  // of them at the end, although there is a dictionary
    bool optional = false;   // with definition levels, but no nulls
    bool version2 = false;   // of the data pages
    size_t decimal_bytes = 0;  // of a big-endian decimal instead of INT32 or INT64
    int converted_type = -1;
    int scale = 0;           // of a decimal
    int unsigned_bits = 0;   // of an unsigned logical type; 0 without one
    std::optional<std::pair<int64_t, int64_t>> range{{7, 7}};  // in the statistics
    std::optional<int64_t> dictionary_offset, data_offset, stored_size;  // instead of the right ones
};

std::string bytes_of(const Column& column) {
    const size_t width = column.decimal_bytes ? column.decimal_bytes : column.wide ? 8 : 4;
    const int type = !column.texts.empty() ? PT_BYTE_ARRAY : column.decimal_bytes ? PT_FIXED_LEN_BYTE_ARRAY
                                           : column.wide ? PT_INT64 : PT_INT32;
    std::string file = "PAR1";
    const auto compress = [&](const std::string& data) {
        std::string stored = data;
        if (column.snappy) {  // short literals, and a copy where a value follows an equal one
            Writer w;
            w.varint(data.size());
            for (size_t at = 0; at < data.size();) {
                const size_t length = std::min<size_t>(data.size() - at, 8);
                const bool same = at >= 8 && length > 3 && !data.compare(at, length, data, at - 8, length);
                w.out += same ? std::string{char((length - 4) << 2 | 1), 8} : char((length - 1) << 2) + data.substr(at, length);
                at += length;
            }
            stored = w.out;
        } else if (column.level) {
            stored.resize(ZSTD_compressBound(data.size()));
            stored.resize(ZSTD_compress(stored.data(), stored.size(), data.data(), data.size(), column.level));
        }
        return stored;
    };
    auto page = [&](bool dictionary, int encoding, size_t count, const std::string& data) {
        std::string levels;
        if (column.optional && !dictionary) {
            Writer run;  // so many times level 1
            run.varint(count << 1);
            levels = run.out + '\1';
            if (!column.version2) levels = bytes_of(int64_t(levels.size()), 4) + levels;
        }
        const bool apart = column.version2 && !dictionary;  // levels that are not compressed
        const std::string stored = apart ? levels + compress(data) : compress(levels + data);
        Writer w;
        w.begin();
        w.number(1, thrift::kI32, dictionary ? PAGE_DICTIONARY : apart ? PAGE_DATA_V2 : PAGE_DATA_V1);
        w.number(2, thrift::kI32, int64_t(levels.size() + data.size()));
        w.number(3, thrift::kI32, int64_t(stored.size()));
        w.field(dictionary ? 7 : apart ? 8 : 5, thrift::kStruct);
        w.begin();
        w.number(1, thrift::kI32, int64_t(count));
        if (apart) {
            w.number(2, thrift::kI32, 0);
            w.number(3, thrift::kI32, int64_t(count));
            w.number(4, thrift::kI32, encoding);
            w.number(5, thrift::kI32, int64_t(levels.size()));
            w.number(6, thrift::kI32, 0);
        } else {
            w.number(2, thrift::kI32, encoding);
            if (!dictionary) {
                w.number(3, thrift::kI32, ENC_RLE);
                w.number(4, thrift::kI32, ENC_RLE);
            }
        }
        w.end();
        w.end();
        file += w.out + stored;
    };
    const auto stored_value = [&](int64_t v) {
        std::string out = bytes_of(v, std::min<size_t>(width, 8));
        out.resize(width, v < 0 ? '\xff' : '\0');
        if (column.decimal_bytes) std::reverse(out.begin(), out.end());
        return out;
    };
    std::vector<int64_t> distinct;
    std::vector<std::string> plain, indices;  // of each row; an index takes a byte
    for (const int64_t v : column.values) {
        auto at = std::find(distinct.begin(), distinct.end(), v);
        if (at == distinct.end()) at = distinct.insert(at, v);
        indices.emplace_back(1, char(at - distinct.begin()));
        plain.push_back(stored_value(v));
    }
    if (type == PT_BYTE_ARRAY) plain.clear();
    for (const std::string& text : column.texts) plain.push_back(bytes_of(int64_t(text.size()), 4) + text);
    const size_t count = plain.size(), each = count / column.pages;
    CHECK(count % column.pages == 0 && (!column.dictionary || (each % 8 == 0 && each < 512)));
    const auto begin = int64_t(file.size());
    if (column.dictionary) {
        std::string values;
        for (const int64_t v : distinct) values += stored_value(v);
        page(true, ENC_PLAIN, distinct.size(), values);
    }
    const auto data = int64_t(file.size());
    for (size_t part = 0; part < column.pages; ++part) {
        const bool indexed = column.dictionary && part + column.plain_pages < column.pages;
        std::string bytes;
        if (indexed) bytes = {8, char(each / 8 << 1 | 1)};  // one run of eight bits for each index
        for (size_t i = part * each; i < (part + 1) * each; ++i) bytes += indexed ? indices[i] : plain[i];
        page(false, indexed ? ENC_RLE_DICTIONARY : ENC_PLAIN, each, bytes);
    }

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
    if (column.decimal_bytes) w.number(2, thrift::kI32, int64_t(column.decimal_bytes));
    w.number(3, thrift::kI32, column.optional);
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
    w.number(4, thrift::kI32, column.snappy ? CODEC_SNAPPY : column.level ? CODEC_ZSTD : CODEC_UNCOMPRESSED);
    w.number(5, thrift::kI64, rows);
    w.number(6, thrift::kI64, size);
    w.number(7, thrift::kI64, column.stored_size.value_or(size));
    w.number(9, thrift::kI64, column.data_offset.value_or(data));
    if (column.dictionary) w.number(11, thrift::kI64, column.dictionary_offset.value_or(begin));
    if (column.range && !column.decimal_bytes) {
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

// Null if the file cannot be opened. It is open until the next call. Larger row groups than `most` are shown in pieces.
const MappedParquet* open(const std::string& file, int64_t most = INT64_MAX, int64_t piece = 1) {
    char path[] = "/tmp/ma_column_pages_XXXXXX";
    const int fd = ::mkstemp(path);
    CHECK(fd >= 0 && ::write(fd, file.data(), file.size()) == ssize_t(file.size()) && !::close(fd));
    static thread_local MappedParquet opened;
    const bool good = opened.open_file(path);
    CHECK(!::unlink(path));
    if (good) share_pages(opened, most, piece);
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

// Reads the numbers of a file in every way there is. False if a reader declines them.
bool read_numbers(const MappedParquet& file, std::vector<int64_t>& out) {
    out.assign(size_t(file.num_rows()), 0);
    bool good = true;
    RowGroupPages pages;
    for (int rg = 0; rg < file.num_row_groups(); ++rg) {
        const int64_t first = file.rg_offset(rg), rows = file.row_group(rg).num_rows;
        good &= read_rg_int(file, rg, 0, out.data() + first, pages);
        RowPicker picker;
        if (!picker.open(file, rg, 0, pages)) continue;
        int64_t number = 0;
        for (int64_t row = 0; row < rows; ++row) {
            const bool there = picker.get(uint32_t(row), number);
            CHECK(!good || (there && number == out[size_t(first + row)]));
        }
        CHECK(!picker.get(uint32_t(rows), number));
    }
    DecodedPage dictionary;
    if (file.stored_groups() && read_dictionary(file, 0, 0, dictionary))
        CHECK(std::count(dictionary.part.data, dictionary.part.end, 0) >= 0);  // reads all of it
    if (value_width(file.column(0)) != 8) return good;
    std::vector<int64_t> again(out.size());
    namespace het = ma::parquet_scan::het;
    het::JobList jobs;
    if (!jobs.add(file, 0, {8, reinterpret_cast<uint8_t*>(again.data()), 0})) return false;
    het::DecodeWave wave(nullptr, jobs.build(), {}, 0, [](const het::PageJob& job, RowGroupPages& own) {
        return read_rg_i64(*job.file, job.range(), job.column, reinterpret_cast<int64_t*>(job.host), own);
    });
    if (wave.finish()) CHECK(!good || again == out);
    else CHECK(!good);
    return good;
}

// Layouts of numbers that the readers know, with sixteen rows.
std::vector<Column> known_layouts() {
    std::vector<Column> out;
    for (const bool version2 : {false, true})
        for (const int codec : {0, 1, 2})
            for (const size_t decimal_bytes : {0, 7})
                for (const bool optional : {false, true})
                    for (const int kind : {0, 1, 2, 3}) {
                        Column column{.values = {}, .level = codec == 1 ? 3 : 0, .snappy = codec == 2, .wide = true,
                                      .dictionary = kind > 1, .pages = kind % 2 ? 2u : 1u, .plain_pages = kind == 3,
                                      .optional = optional, .version2 = version2, .decimal_bytes = decimal_bytes, .range = {}};
                        if (decimal_bytes) column.converted_type = 5;
                        for (int64_t i = 0; i < 16; ++i)
                            column.values.push_back((i % 5 ? i / 4 * 1000 : -i) << (decimal_bytes ? 30 : 40));
                        out.push_back(column);
                    }
    return out;
}

void layouts_of_numbers() {
    for (const Column& column : known_layouts())
        for (const int64_t piece : {16, 5, 3, 1}) {
            const MappedParquet* const file = open(bytes_of(column), piece, piece);
            CHECK(file && file->num_row_groups() == (16 + piece - 1) / piece);
            const auto& chunk = file->shared_pages()->chunk(*file, 0, 0);
            CHECK(chunk.good && chunk.layout.data.size() == column.pages && chunk.layout.has_dictionary == column.dictionary);
            std::vector<int64_t> numbers;
            CHECK(read_numbers(*file, numbers) && numbers == column.values);
        }
    // Decimals of every length, also the ones with nothing but sign bytes in front.
    for (size_t bytes = 1; bytes <= 8; ++bytes) {
        Column column{.values = {}, .decimal_bytes = bytes, .converted_type = 5, .range = {}};
        const int64_t highest = INT64_MAX >> (64 - 8 * bytes);
        for (int64_t i = 0; i < 24; ++i)
            column.values.push_back(i % 3 == 0 ? highest - i / 3 : i % 3 == 1 ? -highest - 1 + i / 3 : i - 12);
        std::vector<int64_t> numbers;
        CHECK(read_numbers(*open(bytes_of(column)), numbers) && numbers == column.values);
    }
    // Longer ones, and bytes that are no decimals, are not read.
    std::vector<int64_t> numbers;
    CHECK(!read_numbers(*open(bytes_of(Column{.decimal_bytes = 9, .converted_type = 5})), numbers));
    CHECK(!read_numbers(*open(bytes_of(Column{.decimal_bytes = 7})), numbers));
}

void impossible_offsets() {
    Column column{.dictionary = true};
    const auto dictionary = [&] {
        DecodedPage page;
        return read_dictionary(write(column), 0, 0, page) && page.part.rows == 1 &&
               page.part.end - page.part.data == 4 && load_u32(page.part.data) == 7;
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
    column = {.stored_size = 0};
    std::vector<int64_t> numbers;
    CHECK(!read_numbers(write(column), numbers));
}

void damaged_files() {
    for (const bool dictionary : {false, true}) {
        const std::string intact = bytes_of(Column{.dictionary = dictionary});
        const size_t size = load_u32(intact.data() + intact.size() - 8);
        for (const size_t wrong : {size_t(0), size - 1, size + 1, intact.size() - 11, intact.size(), size_t(UINT32_MAX)})
            CHECK(!open(intact.substr(0, intact.size() - 8) + bytes_of(int64_t(wrong), 4) + "PAR1"));
        for (size_t cut = 0; cut < intact.size(); ++cut) CHECK(!open(intact.substr(0, cut)));
    }
    // Whatever else is damaged, the readers stay within their memory. The numbers may differ.
    std::vector<Column> layouts = known_layouts();
    layouts.push_back({});
    layouts.push_back({.dictionary = true});
    std::atomic<size_t> next{0};
    ma::detail::parallel::run_lanes(8, [&](unsigned) {
        for (size_t i; (i = next++) < layouts.size();) {
            const std::string intact = bytes_of(layouts[i]);
            unsigned opened = 0, read = 0;
            for (size_t bit = i % 3; bit < intact.size() * 8; bit += 3) {
                std::string damaged = intact;
                damaged[bit / 8] = char(damaged[bit / 8] ^ 1 << bit % 8);
                // Whole row groups, or pieces that share pages.
                const MappedParquet* const file = open(damaged, bit % 3 ? 4 : INT64_MAX, 3);
                if (!file || !file->num_columns() || file->num_rows() > 1000) continue;
                ++opened;
                std::vector<int64_t> numbers;
                read += read_numbers(*file, numbers);
            }
            CHECK(opened > 50 && read > 50);
        }
    });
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
    for (const int level : {1, 3, 19, 4, 5}) {
        column.level = level;
        column.pages = level == 4 ? 3 : 1;
        column.version2 = level == 4;
        column.optional = level > 3;
        column.snappy = level == 5;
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
    layouts_of_numbers();
    impossible_offsets();
    damaged_files();
    damaged_strings();
    return 0;
}
