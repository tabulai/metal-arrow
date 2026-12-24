// The footer reader of the Parquet routes against a plain one, which first builds a tree of all values.
//
// Each footer is read in order, in several numbers of pieces, and the way open_file() does it. All must
// give what the plain reader gives: the same values, or a refusal. Reading in pieces may also give up.
// The footers imitate different writers; files can be named on the command line instead, which
// tests/s1/test_parquet_footer.py does with files of real ones. Damaged copies are cut off, have changed
// bytes, forged row groups, absurd numbers or deep nesting. A copy ends at an unreadable page, so that
// reading too far crashes.

#include "../../src/parquet/footer.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s failed line %d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

using namespace std::literals;
using namespace ma::parquet_scan::fast;
using namespace ma::parquet_scan::fast::thrift;

namespace {

using Random = std::mt19937_64;

// ---- the plain reader -------------------------------------------------------------------------------

struct Damaged {};
void require(bool condition) { if (!condition) throw Damaged{}; }

struct Value {
    uint8_t type = 0;
    int64_t number = 0;                         // of an integer or a byte
    std::string_view text;                      // of a string
    uint8_t element = 0;                        // of a list: the type of its items
    std::vector<Value> items;                   // of a list
    std::vector<std::pair<int, Value>> fields;  // of a struct, in the order of the file
};

class PlainReader {
public:
    explicit PlainReader(std::string_view data) : data_(data) {}

    Value value(uint8_t type, int depth = 0) {
        require(depth < 64);
        Value out;
        out.type = type;
        switch (type) {
            case kTrue: case kFalse: break;
            case kByte: out.number = byte(); break;
            case kI16: case kI32: case kI64: out.number = integer(); break;
            case kDouble: take(8); break;
            case kBinary: out.text = take(varint()); break;
            case kList: case kSet: {
                const uint8_t head = byte();
                out.element = head & 15;
                for (uint64_t n = head >> 4 == 15 ? varint() : head >> 4; n; --n) out.items.push_back(item(out.element, depth));
                break;
            }
            case kMap: {
                uint64_t n = varint();
                for (const uint8_t types = n ? byte() : 0; n; --n) {
                    item(types >> 4, depth);
                    item(types & 15, depth);
                }
                break;
            }
            case kStruct: {
                int id = 0;
                while (const uint8_t head = byte()) {
                    id = int16_t(head >> 4 ? id + (head >> 4) : integer());
                    out.fields.emplace_back(id, value(head & 15, depth + 1));
                }
                break;
            }
            default: throw Damaged{};
        }
        return out;
    }

private:
    Value item(uint8_t type, int depth) {
        require(type != kTrue && type != kFalse);  // no footer has booleans in a container
        return value(type, depth + 1);
    }
    std::string_view take(uint64_t size) {
        require(size <= data_.size());
        const std::string_view out = data_.substr(0, size);
        data_.remove_prefix(size);
        return out;
    }
    uint8_t byte() { return uint8_t(take(1)[0]); }
    uint64_t varint() {
        uint64_t out = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            const uint8_t next = byte();
            out |= uint64_t(next & 127) << shift;
            if (next < 128) return out;
        }
        throw Damaged{};
    }
    int64_t integer() {
        const uint64_t v = varint();
        return int64_t(v >> 1) ^ -int64_t(v & 1);
    }

    std::string_view data_;
};

struct Table {
    int64_t rows = 0;
    std::vector<ColumnMeta> columns;
    std::vector<int64_t> group_rows;
    std::vector<ChunkMeta> chunks;  // row group by row group
};

bool is(const std::pair<int, Value>& field, int id, uint8_t type) { return field.first == id && field.second.type == type; }

ColumnMeta plain_column(const Value& element) {
    ColumnMeta out;
    int32_t children = 0;
    for (const auto& field : element.fields) {
        const auto number = int32_t(field.second.number);
        if (is(field, 1, kI32)) out.physical_type = number;
        if (is(field, 3, kI32)) out.repetition_type = number;
        if (is(field, 4, kBinary)) out.name = field.second.text;
        if (is(field, 5, kI32)) children = number;
        if (is(field, 6, kI32)) out.converted_type = number;
        if (is(field, 7, kI32)) out.scale = number;
        if (is(field, 8, kI32)) out.precision = number;
        if (!is(field, 10, kStruct)) continue;
        for (const auto& logical : field.second.fields) {
            out.is_string |= is(logical, 1, kStruct);
            out.is_decimal |= is(logical, 5, kStruct);
            out.is_date |= is(logical, 6, kStruct);
            if (is(logical, 10, kStruct)) {
                int64_t bits = 0;
                bool is_unsigned = false;
                for (const auto& part : logical.second.fields) {
                    if (is(part, 1, kByte)) bits = part.second.number;
                    if (part.first == 2) is_unsigned = part.second.type == kFalse;
                }
                out.is_unsigned |= is_unsigned && bits >= 32;
            }
            if (!is(logical, 5, kStruct)) continue;
            for (const auto& part : logical.second.fields) {
                if (is(part, 1, kI32)) out.scale = int32_t(part.second.number);
                if (is(part, 2, kI32)) out.precision = int32_t(part.second.number);
            }
        }
    }
    require(!children && out.repetition_type != 2);
    out.is_string |= out.converted_type == 0;
    out.is_decimal |= out.converted_type == 5;
    out.is_date |= out.converted_type == 6;
    out.is_unsigned |= out.converted_type == 13 || out.converted_type == 14;
    return out;
}

void plain_statistics(const Value& statistics, ChunkMeta& out) {
    std::string_view min, max, old_min, old_max;
    for (const auto& field : statistics.fields) {
        if (is(field, 1, kBinary)) old_max = field.second.text;
        if (is(field, 2, kBinary)) old_min = field.second.text;
        if (is(field, 3, kI64)) out.has_zero_nulls = field.second.number == 0;
        if (is(field, 5, kBinary)) max = field.second.text;
        if (is(field, 6, kBinary)) min = field.second.text;
    }
    if (min.empty()) min = old_min;
    if (max.empty()) max = old_max;
    out.min_i64 = out.max_i64 = 0;
    out.min_i32 = out.max_i32 = 0;
    out.has_i64_minmax = min.size() == 8 && max.size() == 8;
    out.has_i32_minmax = min.size() == 4 && max.size() == 4;
    if (out.has_i64_minmax) {
        std::memcpy(&out.min_i64, min.data(), 8);
        std::memcpy(&out.max_i64, max.data(), 8);
    }
    if (out.has_i32_minmax) {
        std::memcpy(&out.min_i32, min.data(), 4);
        std::memcpy(&out.max_i32, max.data(), 4);
    }
}

ChunkMeta plain_chunk(const Value& chunk) {
    ChunkMeta out;
    for (const auto& part : chunk.fields) {
        if (!is(part, 3, kStruct)) continue;
        for (const auto& field : part.second.fields) {
            const int64_t number = field.second.number;
            if (is(field, 2, kList)) require(field.second.items.empty() || field.second.element == kI32);
            if (is(field, 4, kI32)) out.codec = int32_t(number);
            if (is(field, 7, kI64)) out.total_compressed_size = number;
            if (is(field, 9, kI64)) out.data_page_offset = number;
            if (is(field, 11, kI64)) out.dictionary_page_offset = number, out.has_dict_offset = true;
            if (is(field, 12, kStruct)) plain_statistics(field.second, out);
        }
    }
    return out;
}

void plain_schema(const Value& list, Table& out) {
    require(out.columns.empty() && !list.items.empty() && list.element == kStruct);
    int64_t children = -1;
    for (const auto& field : list.items[0].fields)
        if (is(field, 5, kI32)) children = field.second.number;
    require(children >= 0 && uint64_t(children) == list.items.size() - 1);
    for (size_t i = 1; i < list.items.size(); ++i) out.columns.push_back(plain_column(list.items[i]));
}

void plain_row_groups(const Value& list, Table& out) {
    require(out.group_rows.empty());
    require(list.items.empty() || (!out.columns.empty() && list.element == kStruct));
    for (const Value& group : list.items) {
        int64_t rows = 0;
        std::vector<ChunkMeta> chunks;
        for (const auto& field : group.fields) {
            if (is(field, 3, kI64)) rows = field.second.number;
            if (!is(field, 1, kList)) continue;
            const Value& columns = field.second;
            require(columns.items.size() == out.columns.size() && columns.element == kStruct);
            chunks.clear();
            for (const Value& chunk : columns.items) chunks.push_back(plain_chunk(chunk));
        }
        require(!chunks.empty());
        out.group_rows.push_back(rows);
        out.chunks.insert(out.chunks.end(), chunks.begin(), chunks.end());
    }
}

std::optional<Table> plain_read(std::string_view footer) {
    try {
        Table out;
        for (const auto& field : PlainReader(footer).value(kStruct).fields) {
            if (is(field, 2, kList)) plain_schema(field.second, out);
            if (is(field, 3, kI64)) out.rows = field.second.number;
            if (is(field, 4, kList)) plain_row_groups(field.second, out);
        }
        __int128 total = 0;
        for (const int64_t rows : out.group_rows) {
            require(rows >= 0);
            total += rows;
        }
        require(!out.columns.empty() && total == out.rows);
        return out;
    } catch (Damaged) {
        return std::nullopt;
    }
}

// ---- the comparison ---------------------------------------------------------------------------------

auto parts(const ChunkMeta& c) {
    return std::tie(c.total_compressed_size, c.data_page_offset, c.dictionary_page_offset, c.min_i64, c.max_i64, c.min_i32,
                    c.max_i32, c.codec, c.has_dict_offset, c.has_i64_minmax, c.has_i32_minmax, c.has_zero_nulls);
}
auto parts(const ColumnMeta& c) {
    return std::tie(c.name, c.physical_type, c.repetition_type, c.converted_type, c.scale, c.precision, c.is_date,
                    c.is_decimal, c.is_string, c.is_unsigned);
}

bool same(const Footer& found, const Table& expected) {
    const size_t columns = expected.columns.size(), groups = expected.group_rows.size();
    if (found.num_rows() != expected.rows || found.columns().size() != columns ||
        size_t(found.num_row_groups()) != groups) return false;
    for (size_t c = 0; c < columns; ++c)
        if (parts(found.columns()[c]) != parts(expected.columns[c])) return false;
    int64_t before = 0;
    for (size_t g = 0; g < groups; ++g) {
        const RowGroupView group = found.row_group(int(g));
        if (found.first_row(int(g)) != before || group.num_rows != expected.group_rows[g]) return false;
        before += group.num_rows;
        for (size_t c = 0; c < columns; ++c)
            if (parts(group.columns[c]) != parts(expected.chunks[g * columns + c])) return false;
    }
    return found.first_row(int(groups)) == expected.rows;
}

// A copy that ends where an unreadable page begins.
class Copy {
public:
    explicit Copy(std::string_view from) : size_(from.size()) {
        const size_t page = size_t(::sysconf(_SC_PAGESIZE));
        mapped_ = (size_ + page - 1) / page * page + page;
        base_ = static_cast<char*>(::mmap(nullptr, mapped_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0));
        CHECK(base_ != MAP_FAILED && !::mprotect(base_ + mapped_ - page, page, PROT_NONE));
        data = base_ + mapped_ - page - size_;
        std::copy(from.begin(), from.end(), data);
    }
    ~Copy() { ::munmap(base_, mapped_); }
    Copy(const Copy&) = delete;
    Copy& operator=(const Copy&) = delete;

    std::string_view view() const { return {data, size_}; }
    char* data = nullptr;

private:
    size_t size_, mapped_ = 0;
    char* base_ = nullptr;
};

struct Verdict {
    bool good = false;
    unsigned joined = 0;  // how often reading in pieces did not give up
};

// Reads the footer, which must be the end of a Copy, in all ways.
Verdict check(std::string_view footer, std::initializer_list<unsigned> piece_counts) {
    const std::optional<Table> expected = plain_read(footer);
    Verdict out{expected.has_value()};
    auto load = [&](size_t at, uint8_t* to, size_t size) {
        CHECK(at <= footer.size() && size <= footer.size() - at);
        std::copy_n(footer.data() + at, size, to);
        return true;
    };
    Footer found;
    CHECK(found.read(reinterpret_cast<const uint8_t*>(footer.data()), footer.size()) == out.good);
    CHECK(!out.good || same(found, *expected));
    CHECK(found.read(footer.size(), load) == out.good);
    CHECK(!out.good || same(found, *expected));
    for (const unsigned pieces : piece_counts) {
        if (!found.read_in_pieces(footer.size(), pieces, load)) continue;
        CHECK(out.good && same(found, *expected));
        ++out.joined;
    }
    return out;
}

// ---- footers ----------------------------------------------------------------------------------------

// Writes the compact protocol.
class Writer {
public:
    std::string out;

    void begin() { ids_.push_back(0); }
    void end() {
        out.push_back(0);
        ids_.pop_back();
    }
    void field(int id, uint8_t type) {
        const int step = id - std::exchange(ids_.back(), id);
        if (step > 0 && step < 16) return out.push_back(char(step << 4 | type));
        out.push_back(char(type));
        integer(id);
    }
    void varint(uint64_t v) {
        for (; v > 127; v >>= 7) out.push_back(char(v | 128));
        out.push_back(char(v));
    }
    void integer(int64_t v) { varint(uint64_t(v) << 1 ^ uint64_t(v >> 63)); }
    void integer(int id, uint8_t type, int64_t v) {
        field(id, type);
        integer(v);
    }
    void text(std::string_view s) {
        varint(s.size());
        out += s;
    }
    void text(int id, std::string_view s) {
        field(id, kBinary);
        text(s);
    }
    void list(uint8_t element, uint64_t size) {
        out.push_back(char(std::min<uint64_t>(size, 15) << 4 | element));
        if (size > 14) varint(size);
    }
    void list(int id, uint8_t element, uint64_t size) {
        field(id, kList);
        list(element, size);
    }

private:
    std::vector<int> ids_;
};

// How a writer fills its footers.
struct Style {
    int columns = 4, groups = 40;
    bool old_statistics = false;  // also in the fields of the first version
    bool all_fields = false;      // what readers rarely need: page indexes, histograms, sorting
    bool irregular = false;       // fields and the length of numbers change from chunk to chunk
    int64_t first_offset = 4;
    int64_t rows = 100;           // of each row group
    size_t longest_text = 24;     // of the statistics of string columns
    std::string text, metadata;   // instead of random strings
};

std::string random_text(Random& random, size_t longest) {
    std::string out(random() % (longest + 1), ' ');
    for (char& c : out) c = char(random());
    return out;
}

// A field that no reader knows, with values of every type.
void write_unknown(Writer& w, int id, Random& random) {
    w.field(id, kStruct);
    w.begin();
    w.field(1, kTrue);
    w.field(2, kDouble);
    w.out += "\1\2\3\4\0\0\0\0"sv;
    w.field(3, kByte);
    w.out.push_back(char(random()));
    w.field(20, kMap);
    w.varint(2);
    w.out.push_back(char(kBinary << 4 | kByte));
    for (int i = 0; i < 2; ++i) {
        w.text(random_text(random, 9));
        w.out.push_back(char(random()));
    }
    w.field(3, kSet);
    w.list(kDouble, 1);
    w.out += "\1\2\3\4\0\0\0\0"sv;
    w.list(4, kList, 2);
    w.list(kI16, 1);
    w.integer(int16_t(random()));
    w.list(kStruct, 0);
    w.field(5, kMap);
    w.varint(0);
    w.end();
}

class TableWriter : public Writer {
public:
    size_t text_end = 0;  // behind the largest string of the last column

    TableWriter(const Style& style, Random& random) : style_(style), random_(random), offset_(style.first_offset) {}

    void schema() {
        list(2, kStruct, size_t(style_.columns) + 1);
        begin();
        text(4, "schema");
        integer(5, kI32, style_.columns);
        end();
        for (int c = 0; c < style_.columns; ++c) {
            begin();
            integer(1, kI32, type(c));
            integer(3, kI32, c % 2);
            text(4, "column " + std::to_string(c));
            if (type(c) == 6) {
                integer(6, kI32, 0);
                field(10, kStruct);
                begin();
                field(1, kStruct);
                begin();
                end();
                end();
            } else if (type(c) == 2) {
                integer(6, kI32, 5);
                integer(7, kI32, 2);
                integer(8, kI32, 15);
                field(10, kStruct);
                begin();
                field(5, kStruct);
                begin();
                integer(1, kI32, 2);
                integer(2, kI32, 15);
                end();
                end();
            }
            end();
        }
    }

    void row_group() {
        begin();
        list(1, kStruct, size_t(style_.columns));
        for (int c = 0; c < style_.columns; ++c) chunk(c);
        integer(2, kI64, number());
        integer(3, kI64, style_.rows);
        if (style_.all_fields) {
            list(4, kStruct, 1);
            begin();
            integer(1, kI32, 0);
            field(2, kFalse);
            field(3, kTrue);
            end();
            integer(5, kI64, number());
            integer(7, kI16, int16_t(random_()));
        }
        end();
    }

private:
    int type(int column) const { return std::array{2, 1, 6, 2, 6}[size_t(column % 5)]; }
    bool sometimes() { return style_.irregular && random_() % 3 == 0; }
    int64_t number() { return style_.irregular ? int64_t(random_()) >> (random_() % 64) : int64_t(1000 + random_() % 1000); }

    void chunk(int c) {
        const int64_t size = number();
        const std::string min = value(c), max = value(c);
        begin();
        integer(2, kI64, offset_);
        field(3, kStruct);
        begin();
        integer(1, kI32, type(c));
        list(2, kI32, 2);
        integer(0);
        integer(3);
        list(3, kBinary, 1);
        text("column " + std::to_string(c));
        integer(4, kI32, sometimes() ? 0 : 6);
        integer(5, kI64, style_.rows);
        integer(6, kI64, number());
        integer(7, kI64, size);
        if (sometimes()) write_unknown(*this, 8, random_);
        integer(9, kI64, offset_ + 50);
        if (c % 3 == 1 && !sometimes()) integer(11, kI64, offset_);
        if (!sometimes()) statistics(c, min, max);
        if (style_.all_fields) {
            list(13, kStruct, 2);
            for (int i = 0; i < 2; ++i) {
                begin();
                integer(1, kI32, i);
                integer(2, kI32, 8);
                integer(3, kI32, 1);
                end();
            }
            field(16, kStruct);
            begin();
            integer(1, kI64, number());
            list(3, kI64, 2);
            integer(0);
            integer(style_.rows);
            end();
        }
        end();
        if (style_.all_fields) {
            integer(4, kI64, number());
            integer(5, kI32, 27);
            integer(6, kI64, number());
            integer(7, kI32, 31);
        }
        end();
        offset_ = style_.irregular ? number() / 2 : offset_ + size;
    }

    void statistics(int c, std::string_view min, std::string_view max) {
        field(12, kStruct);
        begin();
        if (style_.old_statistics) {
            text(1, max);
            text(2, min);
        }
        integer(3, kI64, sometimes() ? 3 : 0);
        if (!sometimes()) {
            if (sometimes()) integer(4, kI64, number());
            text(5, max);
            if (c + 1 == style_.columns) text_end = out.size();
            text(6, min);
            if (style_.all_fields) {
                field(7, kTrue);
                field(8, kFalse);
            }
        }
        end();
    }

    std::string value(int c) {
        if (type(c) == 6) return style_.text.empty() ? random_text(random_, style_.longest_text) : style_.text;
        std::string out(type(c) == 2 ? 8 : 4, 0);
        for (char& byte : out) byte = char(random_());
        return out;
    }

    const Style& style_;
    Random& random_;
    int64_t offset_;
};

std::string write_footer(const Style& style, Random& random) {
    TableWriter w(style, random);
    w.begin();
    w.integer(1, kI32, 2);
    w.schema();
    w.integer(3, kI64, style.rows * style.groups);
    w.list(4, kStruct, uint64_t(style.groups));
    for (int g = 0; g < style.groups; ++g) w.row_group();
    if (!style.metadata.empty()) {
        w.list(5, kStruct, 1);
        w.begin();
        w.text(1, "key");
        w.text(2, style.metadata);
        w.end();
    }
    w.text(6, "a writer");
    w.end();
    return w.out;
}

std::vector<Style> styles() {
    std::vector<Style> out(7);
    out[1].old_statistics = true;
    out[1].metadata = "value";
    out[2].all_fields = true;
    out[2].columns = 17;
    out[2].first_offset = 1'000'000'000;
    out[3].first_offset = int64_t(1) << 61;  // takes nine bytes
    out[4].irregular = true;
    out[5].irregular = out[5].all_fields = true;
    out[5].columns = 11;
    out[6].columns = 1;
    out[6].rows = 0;
    return out;
}

// ---- tests ------------------------------------------------------------------------------------------

void writers() {
    Random random(1);
    for (Style style : styles()) {
        for (const int groups : {0, 1, 2, 3, 40, 700}) {
            style.groups = groups;
            const Copy footer(write_footer(style, random));
            const Verdict verdict = check(footer.view(), {1, 2, 3, 4, 5, 7, 11, 16, 32, 100});
            CHECK(verdict.good);
            // Every lane finds the first row group of its piece in such footers.
            CHECK(groups < 40 || verdict.joined == 10);
        }
    }
}

void cut_off() {
    Random random(2);
    for (Style style : styles()) {
        style.groups = 2;
        const std::string footer = write_footer(style, random);
        for (size_t size = 1; size < footer.size(); ++size)
            CHECK(!check(Copy(std::string_view(footer).substr(0, size)).view(), {2}).good);
    }
}

void changed_bytes() {
    Random random(3);
    unsigned good = 0;
    for (Style style : styles()) {
        style.groups = 3;
        style.columns = std::min(style.columns, 3);
        Copy footer(write_footer(style, random));
        for (size_t i = 0; i < footer.view().size(); ++i) {
            const char before = footer.data[i];
            for (int change = 1; change < 512; change *= 2) {
                footer.data[i] = change < 256 ? char(before ^ change) : char(random());
                good += check(footer.view(), {3}).good;
            }
            footer.data[i] = before;
        }
        CHECK(check(footer.view(), {3}).good);
    }
    CHECK(good > 1000);  // many bytes are part of a value
}

// The largest string of a row group contains the beginning of another one, made so that both have the
// same end. Whoever begins there reads valid row groups up to the end of the footer.
void forged_row_groups() {
    Random random(4);
    Style style;
    style.columns = 3;  // the last one has strings
    style.groups = 60;
    TableWriter inner(style, random);
    inner.row_group();
    style.text = "x";
    TableWriter forged(style, random);
    forged.row_group();
    const std::string beginning = forged.out.substr(0, forged.text_end - 2) + '\0';
    style.text = std::string(3000, 'x') + '\0' + beginning;
    const Copy inside(write_footer(style, random));
    const Verdict verdict = check(inside.view(), {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 20, 24, 32});
    CHECK(verdict.good && verdict.joined < 5);  // most borders are in front of such a place

    // The same for a string with whole row groups, longer than a piece.
    style.text = '\0' + inner.out;
    for (int i = 0; i < 6; ++i) style.text += style.text;
    CHECK(check(Copy(write_footer(style, random)).view(), {2, 3, 5, 8, 16, 32, 100, 200}).good);
    style.metadata = std::exchange(style.text, "");
    CHECK(check(Copy(write_footer(style, random)).view(), {2, 3, 5, 8, 16, 32, 100, 200}).good);
}

void absurd_numbers() {
    Random random(5);
    const Style style;
    // Writes the beginning of a footer, and then 40 row groups that do not belong there.
    auto rejects = [&](auto&& write) {
        TableWriter w(style, random);
        w.begin();
        write(w);
        for (int g = 0; g < 40; ++g) w.row_group();
        w.end();
        CHECK(!check(Copy(w.out).view(), {2, 8}).good);
    };
    for (const uint64_t size : {uint64_t(1) << 20, uint64_t(1) << 31, uint64_t(1) << 59, ~uint64_t(0)}) {
        rejects([&](TableWriter& w) { w.schema(); w.integer(3, kI64, 4000); w.list(4, kStruct, size); });
        rejects([&](TableWriter& w) { w.schema(); w.list(4, kStruct, 40); w.begin(); w.list(1, kStruct, size); });
        rejects([&](TableWriter& w) { w.list(2, kStruct, size); });
        rejects([&](TableWriter& w) { w.schema(); w.list(9, kTrue, size); });
        rejects([&](TableWriter& w) { w.schema(); w.list(9, kStruct, size); });
        rejects([&](TableWriter& w) { w.schema(); w.text(9, ""); w.out.pop_back(); w.varint(size); });
        rejects([&](TableWriter& w) { w.schema(); w.field(9, kMap); w.varint(size); w.out.push_back(char(kTrue << 4 | kFalse)); });
    }
    rejects([&](TableWriter& w) { w.schema(); w.integer(3, kI64, 4000); w.list(4, kStruct, 41); });
    // The numbers of rows do not add up, or only if they wrap around.
    for (const auto& [total, rows] : std::initializer_list<std::pair<int64_t, std::vector<int64_t>>>{
             {99, {50, 50}}, {101, {50, 50}}, {0, {-1, 1}}, {-2, {INT64_MAX, INT64_MAX}}, {-5, {-5}}, {-1, {}}}) {
        Style sized = style;
        TableWriter w(sized, random);
        w.begin();
        w.schema();
        w.integer(3, kI64, total);
        w.list(4, kStruct, rows.size());
        for (const int64_t n : rows) {
            sized.rows = n;
            w.row_group();
        }
        w.end();
        CHECK(!check(Copy(w.out).view(), {1, 2}).good);
    }
}

void deep_nesting() {
    Random random(6);
    const Style style;
    for (const uint8_t type : {kStruct, kList}) {
        for (const size_t depth : {size_t(20), size_t(100), size_t(1) << 20}) {
            TableWriter w(style, random);
            w.begin();
            w.schema();
            w.field(9, type);
            w.out += std::string(depth, char(1 << 4 | type));  // a struct with a field, or a list with an item
            w.out += type == kList ? "\0"sv : ""sv;
            if (type == kStruct) w.out += std::string(depth + 1, '\0');
            w.end();
            const Copy footer(w.out);
            Footer found;
            CHECK(found.read(reinterpret_cast<const uint8_t*>(footer.data), footer.view().size()) == (depth == 20));
        }
    }
}

// Lists that a footer has only once, in the wrong order or twice.
void repeated_lists() {
    Random random(7);
    const Style style;
    auto good = [&](std::string_view order) {
        TableWriter w(style, random);
        w.begin();
        w.integer(3, kI64, style.rows * style.groups);
        for (const char part : order) {
            if (part == 's') w.schema();
            if (part == '0') w.list(4, kStruct, 0);
            if (part != 'g') continue;
            w.list(4, kStruct, uint64_t(style.groups));
            for (int g = 0; g < style.groups; ++g) w.row_group();
        }
        w.end();
        return check(Copy(w.out).view(), {1, 2, 5}).good;
    };
    CHECK(good("sg") && good("s0g") && good("0sg"));
    CHECK(!good("gs") && !good("sgs") && !good("ssg") && !good("sgg") && !good("sg0") && !good("g") && !good("s"));
}

// open_file() reads several files at once, each in pieces if its footer is long.
void side_by_side() {
    Random random(8);
    Style style;
    style.groups = 3000;
    const std::string footer = write_footer(style, random);
    CHECK(footer.size() > (512 << 10));
    const std::optional<Table> expected = plain_read(footer);
    auto load = [&](size_t at, uint8_t* to, size_t size) {
        std::copy_n(footer.data() + at, size, to);
        return true;
    };
    ma::detail::parallel::run_lanes(6, [&](unsigned) {
        for (int i = 0; i < 10; ++i) {
            Footer found;
            CHECK(found.read(footer.size(), load) && same(found, *expected));
            const Footer moved = std::move(found);
            CHECK(same(moved, *expected));
        }
    });
    for (const size_t unreadable : {size_t(0), footer.size() / 2, footer.size() - 1}) {
        Footer found;
        CHECK(!found.read(footer.size(), [&](size_t at, uint8_t* to, size_t size) {
            return (unreadable < at || unreadable >= at + size) && load(at, to, size);
        }));
    }
}

// Either of two types tells that integers are unsigned: the converted one or the logical one that replaces it.
void unsigned_columns() {
    struct Case { int converted, bits; bool is_signed, expected; };
    const std::vector<Case> cases{{-1, 0, true, false}, {13, 0, true, true}, {14, 0, true, true}, {12, 0, true, false},
                                  {10, 0, true, false}, {-1, 64, false, true}, {-1, 32, false, true}, {-1, 16, false, false},
                                  {-1, 64, true, false}, {13, 32, false, true}, {10, 64, true, false}};
    Writer w;
    w.begin();
    w.list(2, kStruct, cases.size() + 1);
    w.begin();
    w.integer(5, kI32, int64_t(cases.size()));
    w.end();
    for (const Case& column : cases) {
        w.begin();
        w.integer(1, kI32, 2);
        w.text(4, "x");
        if (column.converted >= 0) w.integer(6, kI32, column.converted);
        if (column.bits) {
            w.field(10, kStruct);
            w.begin();
            w.field(10, kStruct);
            w.begin();
            w.field(1, kByte);
            w.out.push_back(char(column.bits));
            w.field(2, column.is_signed ? kTrue : kFalse);
            w.end();
            w.end();
        }
        w.end();
    }
    w.integer(3, kI64, 0);
    w.list(4, kStruct, 0);
    w.end();
    const Copy footer(w.out);
    CHECK(check(footer.view(), {}).good);
    Footer found;
    CHECK(found.read(reinterpret_cast<const uint8_t*>(footer.data), w.out.size()));
    for (size_t c = 0; c < cases.size(); ++c) CHECK(found.columns()[c].is_unsigned == cases[c].expected);
    for (size_t size = 0; size < w.out.size(); ++size) check(Copy(std::string_view(w.out).substr(0, size)).view(), {});
}

// The last piece cannot be read. Without a row group of its own only what follows the last one is missing.
// Its memory may hold an older footer, here even the right bytes.
void unreadable_end() {
    Random random(10);
    Style style;
    style.groups = 8;
    style.metadata = std::string(300, 'm');  // so that some pieces begin inside the last row group
    const std::string footer = write_footer(style, random);
    for (unsigned pieces = 2; pieces < 60; ++pieces) {
        std::atomic<size_t> last{0};
        auto load = [&](size_t at, uint8_t* to, size_t size) {
            std::copy_n(footer.data() + at, size, to);
            for (size_t before = last; before < at && !last.compare_exchange_weak(before, at);) {}
            return true;
        };
        Footer found;
        found.read_in_pieces(footer.size(), pieces, load);
        const size_t unreadable = last;
        CHECK(unreadable > 0);
        CHECK(!found.read_in_pieces(footer.size(), pieces, [&](size_t at, uint8_t* to, size_t size) {
            return load(at, to, size) && at != unreadable;
        }));
    }
}

// The footer of a file, and damaged copies of it.
void check_file(const char* path) {
    std::ifstream file(path, std::ios::binary);
    const std::string bytes{std::istreambuf_iterator<char>(file), {}};
    CHECK(bytes.size() > 12 && bytes.ends_with("PAR1"));
    const size_t size = load_u32(bytes.data() + bytes.size() - 8);
    CHECK(size <= bytes.size() - 12);
    Copy footer(std::string_view(bytes).substr(bytes.size() - 8 - size, size));
    const Verdict verdict = check(footer.view(), {2, 3, 5, 8, 16});
    CHECK(verdict.good && (size < (100 << 10) || verdict.joined == 5));
    Random random(9);
    const size_t trials = std::min<size_t>(3000, (60 << 20) / size);
    for (size_t i = 0; i < trials; ++i) {
        char& byte = footer.data[random() % size];
        const char before = byte;
        byte = char(random());
        check(footer.view(), {5});
        byte = before;
        if (i % 4 == 0) CHECK(!check(Copy(footer.view().substr(0, 1 + random() % (size - 1))).view(), {5}).good);
    }
    std::printf("%s: %zu bytes, %zu damaged copies\n", path, size, trials);
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) check_file(argv[i]);
    if (argc > 1) return 0;
    writers();
    cut_off();
    changed_bytes();
    forged_row_groups();
    absurd_numbers();
    deep_nesting();
    repeated_lists();
    side_by_side();
    unsigned_columns();
    unreadable_end();
    return 0;
}
