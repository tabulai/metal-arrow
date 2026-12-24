#pragma once
// A Parquet file that Arrow C++ writes in a given layout of pages, and what it holds.

#include "../../src/parquet/tpch_common.hpp"

#include <arrow/io/file.h>
#include <parquet/api/writer.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

namespace ma_test {
using namespace ma::parquet_scan::fast;
using namespace ma::parquet_scan::tpch;
using Random = std::mt19937;
using Compression = ::parquet::Compression;

struct Layout {
    bool optional = false, dictionary = false;
    Compression::type codec = Compression::ZSTD;
    std::optional<Compression::type> names_codec = {};  // if it is another one there
    bool version2 = false;               // of the data pages
    int64_t page_bytes = 1 << 30;        // after which a page ends
    int64_t dictionary_bytes = 1 << 30;  // after which the rest of a chunk has plain pages
    int64_t null_row = -1;               // of the file, in all columns
    int64_t most = INT64_MAX, piece = 1; // shows larger row groups in pieces of so many rows
};

// One column of each kind that the readers know.
class Table {
public:
    enum { kKey, kSize, kPrice, kName, kColumns };
    static constexpr int kPriceBytes = 7;  // a decimal, as PyArrow stores those of TPC-H

    Table(std::vector<int64_t> groups, Layout layout, uint32_t seed) {
        Random random(seed);
        char name[] = "/tmp/ma-parquet-table-XXXXXX";
        const int fd = mkstemp(name);
        CHECK(fd >= 0);
        close(fd);
        path_ = name;
        std::vector<std::string> labels(60);
        for (std::string& label : labels) label = text(random);
        const bool few = layout.dictionary && layout.dictionary_bytes == Layout{}.dictionary_bytes;
        for (int64_t rows : groups)
            for (; rows; --rows) {
                keys.push_back(int64_t(random()) - (int64_t(1) << 31) + (random() % 9 ? 0 : int64_t(1) << 40));
                sizes.push_back(int32_t(random()));
                prices.push_back(int64_t(uint64_t(random()) << 32 | random()) >> (random() % 3 ? 8 : 44));
                names.push_back(few ? labels[random() % labels.size()] : text(random));
                if (few) keys.back() %= 100, sizes.back() %= 100, prices.back() %= 1000;
            }
        write(groups, layout);
        CHECK(file.open_file(path_.c_str()));
        CHECK(file.num_row_groups() == int(groups.size()) && file.num_rows() == int64_t(keys.size()));
        if (groups[0])
            for (int c = 0; c < kColumns; ++c) CHECK(file.row_group(0).columns[c].has_dict_offset == layout.dictionary);
        share_pages(file, layout.most, layout.piece);
    }
    ~Table() { unlink(path_.c_str()); }
    Table(const Table&) = delete;
    Table& operator=(const Table&) = delete;

    // Compares a column of one row group with what was written. False if the reader declines it.
    bool matches(int row_group, int column, RowGroupPages& pages) const {
        const size_t begin = size_t(file.rg_offset(row_group)), rows = size_t(file.row_group(row_group).num_rows);
        if (column == kName) {
            std::vector<size_t> found(rows);
            const std::hash<std::string_view> hash;
            if (!read_rg_mapped_str(file, row_group, column, found.data(), pages, hash)) return false;
            for (size_t i = 0; i < rows; ++i) CHECK(found[i] == hash(names[begin + i]));
        } else {
            std::vector<int64_t> found(rows);
            if (!read_rg_int(file, row_group, column, found.data(), pages)) return false;
            for (size_t i = 0; i < rows; ++i) CHECK(found[i] == number(column, begin + i));
        }
        return true;
    }
    void check(int row_group, int column, RowGroupPages& pages) const { CHECK(matches(row_group, column, pages)); }

    int64_t number(int column, size_t row) const {
        return column == kKey ? keys[row] : column == kSize ? int64_t(sizes[row]) : prices[row];
    }

    MappedParquet file;
    std::vector<int64_t> keys, prices;
    std::vector<int32_t> sizes;
    std::vector<std::string> names;

private:
    static std::string text(Random& random) {
        std::string out(random() % 8 ? random() % 20 : random() % 300, ' ');
        for (char& c : out) c = char(random());
        return out;
    }

    void write(const std::vector<int64_t>& groups, const Layout& layout) const {
        using namespace ::parquet;
        const auto repetition = layout.optional ? Repetition::OPTIONAL : Repetition::REQUIRED;
        const auto schema = std::static_pointer_cast<schema::GroupNode>(schema::GroupNode::Make(
            "schema", Repetition::REQUIRED,
            {schema::PrimitiveNode::Make("key", repetition, Type::INT64),
             schema::PrimitiveNode::Make("size", repetition, Type::INT32),
             schema::PrimitiveNode::Make("price", repetition, LogicalType::Decimal(15, 2), Type::FIXED_LEN_BYTE_ARRAY, kPriceBytes),
             schema::PrimitiveNode::Make("name", repetition, Type::BYTE_ARRAY)}));
        WriterProperties::Builder properties;
        properties.compression(layout.codec)->data_pagesize(layout.page_bytes)
            ->data_page_version(layout.version2 ? ParquetDataPageVersion::V2 : ParquetDataPageVersion::V1)
            ->dictionary_pagesize_limit(layout.dictionary_bytes)
            ->write_batch_size(layout.page_bytes == Layout{}.page_bytes && !layout.dictionary ? 1 << 30 : 16);
        // Newer versions of Arrow also limit the rows of a page. Here only `page_bytes` does.
        [](auto& p) { if constexpr (requires { p.max_rows_per_page(1 << 30); }) p.max_rows_per_page(1 << 30); }(properties);
        if (layout.names_codec) properties.compression("name", *layout.names_codec);
        layout.dictionary ? properties.enable_dictionary() : properties.disable_dictionary();
        auto out = ::arrow::io::FileOutputStream::Open(path_).ValueOrDie();
        auto writer = ParquetFileWriter::Open(out, schema, properties.build());
        size_t begin = 0;
        for (const int64_t rows : groups) {
            const size_t count = size_t(rows), end = begin + count;
            std::vector<int16_t> levels(count, 1);
            const auto null = layout.null_row - int64_t(begin);
            const bool any_null = null >= 0 && null < rows;
            if (any_null) levels[size_t(null)] = 0;
            const int16_t* const defined = layout.optional ? levels.data() : nullptr;
            // The writer wants no value for a null.
            const auto present = [&](auto values) {
                if (any_null) values.erase(values.begin() + null);
                return values;
            };
            std::vector<uint8_t> digits(count * kPriceBytes);
            std::vector<FixedLenByteArray> fixed;
            for (size_t i = 0; i < count; ++i) {
                for (int k = 0; k < kPriceBytes; ++k)
                    digits[i * kPriceBytes + size_t(k)] = uint8_t(prices[begin + i] >> (8 * (kPriceBytes - 1 - k)));
                fixed.emplace_back(digits.data() + i * kPriceBytes);
            }
            const auto part = [&](const auto& values) {
                return present(std::decay_t<decltype(values)>(values.begin() + ptrdiff_t(begin), values.begin() + ptrdiff_t(end)));
            };
            const std::vector<ByteArray> strings =
                present(std::vector<ByteArray>(names.begin() + ptrdiff_t(begin), names.begin() + ptrdiff_t(end)));
            auto* const group = writer->AppendRowGroup();
            static_cast<Int64Writer*>(group->NextColumn())->WriteBatch(rows, defined, nullptr, part(keys).data());
            static_cast<Int32Writer*>(group->NextColumn())->WriteBatch(rows, defined, nullptr, part(sizes).data());
            static_cast<FixedLenByteArrayWriter*>(group->NextColumn())->WriteBatch(rows, defined, nullptr, present(fixed).data());
            static_cast<ByteArrayWriter*>(group->NextColumn())->WriteBatch(rows, defined, nullptr, strings.data());
            begin = end;
        }
        writer->Close();
        CHECK(out->Close().ok());
    }

    std::string path_;
};

// Nothing promises that lanes run at the same time. So tests also run them one after the other, which never comes to
// an end if a lane waits for work that no running lane has taken.
enum class Order { one_by_one, together };

template <class Lane> void run_in_order(Order order, unsigned lanes, Lane&& lane) {
    if (order == Order::one_by_one) {
        for (unsigned i = 0; i < lanes; ++i) lane(i);
        return;
    }
    std::vector<std::thread> threads;
    for (unsigned i = 0; i < lanes; ++i) threads.emplace_back([&lane, i] { lane(i); });
    for (std::thread& thread : threads) thread.join();
}

} // namespace ma_test
