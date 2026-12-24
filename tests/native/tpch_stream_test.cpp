// Lanes that share row groups and look up single strings, src/parquet/tpch_stream.hpp and string_gather.hpp,
// with files that Arrow C++ writes.
//
// Nothing promises that lanes run at the same time. So the test also runs them one after the other, which never
// comes to an end if a lane waits for work that no running lane has taken.

#include "../../src/parquet/string_gather.hpp"
#include "../../src/parquet/tpch_stream.hpp"

#include <arrow/io/file.h>
#include <parquet/api/writer.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

namespace {
using namespace ma::parquet_scan::fast;
using namespace ma::parquet_scan::tpch;
using Random = std::mt19937;

struct Layout {
    bool optional, dictionary, compressed, snappy = false;
};
constexpr Layout kLayouts[] = {
    {false, false, true}, {true, false, true}, {false, true, true}, {true, true, false}, {true, false, false}};

// A file with one column of each kind, and what it holds.
class Table {
public:
    enum { kKey, kSize, kName, kColumns };

    Table(std::vector<int64_t> groups, Layout layout, uint32_t seed) {
        Random random(seed);
        char name[] = "/tmp/ma-tpch-stream-XXXXXX";
        const int fd = mkstemp(name);
        CHECK(fd >= 0);
        close(fd);
        path_ = name;
        std::vector<std::string> labels(60);
        for (std::string& label : labels) label = text(random);
        for (int64_t rows : groups)
            for (; rows; --rows) {
                keys.push_back(int64_t(random()) - (int64_t(1) << 31) + (random() % 9 ? 0 : int64_t(1) << 40));
                sizes.push_back(int32_t(random()));
                names.push_back(layout.dictionary ? labels[random() % labels.size()] : text(random));
                if (layout.dictionary) keys.back() %= 100, sizes.back() %= 100;
            }
        write(groups, layout);
        CHECK(file.open_file(path_.c_str()));
        CHECK(file.num_row_groups() == int(groups.size()) && file.num_rows() == int64_t(keys.size()));
        CHECK(!keys.empty() && file.row_group(0).columns[kName].has_dict_offset == layout.dictionary);
    }
    ~Table() { unlink(path_.c_str()); }
    Table(const Table&) = delete;
    Table& operator=(const Table&) = delete;

    // Compares a column of one row group with what was written.
    void check(int row_group, int column, RowGroupPages& pages) const {
        const size_t begin = size_t(file.rg_offset(row_group)), rows = size_t(file.row_group(row_group).num_rows);
        if (column == kName) {
            std::vector<size_t> found(rows);
            const std::hash<std::string_view> hash;
            CHECK(read_rg_mapped_str(file, row_group, column, found.data(), pages, hash));
            for (size_t i = 0; i < rows; ++i) CHECK(found[i] == hash(names[begin + i]));
        } else {
            std::vector<int64_t> found(rows);
            CHECK(read_rg_mapped_int(file, row_group, column, found.data(), pages, [](int64_t v) { return v ^ 5; }));
            for (size_t i = 0; i < rows; ++i)
                CHECK((found[i] ^ 5) == (column == kKey ? keys[begin + i] : sizes[begin + i]));
        }
    }

    MappedParquet file;
    std::vector<int64_t> keys;
    std::vector<int32_t> sizes;
    std::vector<std::string> names;

private:
    static std::string text(Random& random) {
        std::string out(random() % 8 ? random() % 20 : random() % 300, ' ');
        for (char& c : out) c = char(random());
        return out;
    }

    void write(const std::vector<int64_t>& groups, Layout layout) {
        using namespace ::parquet;
        const auto repetition = layout.optional ? Repetition::OPTIONAL : Repetition::REQUIRED;
        const auto schema = std::static_pointer_cast<schema::GroupNode>(schema::GroupNode::Make(
            "schema", Repetition::REQUIRED, {schema::PrimitiveNode::Make("key", repetition, Type::INT64),
                                             schema::PrimitiveNode::Make("size", repetition, Type::INT32),
                                             schema::PrimitiveNode::Make("name", repetition, Type::BYTE_ARRAY)}));
        WriterProperties::Builder properties;
        const auto zstd = layout.compressed ? Compression::ZSTD : Compression::UNCOMPRESSED;
        properties.compression(layout.snappy ? Compression::SNAPPY : zstd)
            ->data_page_version(ParquetDataPageVersion::V1)->data_pagesize(1 << 30)->write_batch_size(1 << 30);
        layout.dictionary ? properties.enable_dictionary() : properties.disable_dictionary();
        auto out = ::arrow::io::FileOutputStream::Open(path_).ValueOrDie();
        auto writer = ParquetFileWriter::Open(out, schema, properties.build());
        size_t begin = 0;
        for (const int64_t rows : groups) {
            const std::vector<int16_t> levels(size_t(rows), 1);
            const int16_t* const defined = layout.optional ? levels.data() : nullptr;
            const auto first = names.begin() + ptrdiff_t(begin);
            const std::vector<ByteArray> strings(first, first + rows);
            auto* const group = writer->AppendRowGroup();
            static_cast<Int64Writer*>(group->NextColumn())->WriteBatch(rows, defined, nullptr, keys.data() + begin);
            static_cast<Int32Writer*>(group->NextColumn())->WriteBatch(rows, defined, nullptr, sizes.data() + begin);
            static_cast<ByteArrayWriter*>(group->NextColumn())->WriteBatch(rows, defined, nullptr, strings.data());
            begin += size_t(rows);
        }
        writer->Close();
        CHECK(out->Close().ok());
    }

    std::string path_;
};

struct Failure {};
enum class Order { one_by_one, together };

// Runs lanes and returns how many of them failed.
template <class Lane> int run(Order order, unsigned lanes, Lane&& lane) {
    std::atomic<int> failed{0};
    const auto guarded = [&](unsigned i) {
        try {
            lane(i);
        } catch (const Failure&) {
            ++failed;
        }
    };
    if (order == Order::one_by_one) {
        for (unsigned i = 0; i < lanes; ++i) guarded(i);
    } else {
        std::vector<std::thread> threads;
        for (unsigned i = 0; i < lanes; ++i) threads.emplace_back(guarded, i);
        for (std::thread& thread : threads) thread.join();
    }
    return failed;
}

enum class Trouble { none, refused, thrown, not_taken };

// Two tables, of which the rows of the second are of no use before the first one is complete, like the parts and
// their offers. With trouble, one row group of the first table is never completed.
struct Share {
    const Table &first, &second;
    bool one_at_a_time;   // load_when_ready instead of stream_when_ready
    bool second_leads;    // its row groups are taken before those that they wait for
    unsigned lanes;
    Trouble trouble;
    uint32_t seed;

    void check(Order order) const {
        std::vector<RowGroupQueue::Table> tables{{&first.file, {Table::kKey, Table::kName}},
                                                 {&second.file, {Table::kSize}, /*waits=*/true}};
        if (second_leads) std::swap(tables[0], tables[1]);
        RowGroupQueue queue(std::move(tables), 0);
        const int firsts = first.file.num_row_groups(), bad = int(seed) % firsts;
        std::atomic<int> left{firsts};
        std::atomic<bool> ok{true};
        std::vector<std::atomic<int>> first_seen(static_cast<size_t>(firsts));
        std::vector<std::atomic<int>> second_seen(static_cast<size_t>(second.file.num_row_groups()));

        const int failed = run(order, lanes, [&](unsigned lane) {
            Random random(seed + lane);
            const auto take = [&](RowGroupRequest& request, bool no_wait) {
                if (!queue.take(request, no_wait)) return false;
                const bool is_bad = request.file == &first.file && request.row_group == bad;
                if (trouble == Trouble::not_taken && is_bad) throw Failure{};
                return true;
            };
            const auto ready = [&](const RowGroupRequest& request) {
                return request.file == &first.file || !left.load(std::memory_order_acquire);
            };
            const auto visit = [&](const RowGroupRequest& request, RowGroupPages& pages) {
                if (order == Order::together && random() % 4 == 0)
                    std::this_thread::sleep_for(std::chrono::microseconds(random() % 300));
                CHECK(ready(request));
                if (request.file == &second.file) {
                    second.check(request.row_group, Table::kSize, pages);
                    ++second_seen[size_t(request.row_group)];
                    return true;
                }
                if (request.row_group == bad && trouble == Trouble::refused) return false;
                if (request.row_group == bad && trouble == Trouble::thrown) throw Failure{};
                first.check(request.row_group, Table::kKey, pages);
                first.check(request.row_group, Table::kName, pages);
                ++first_seen[size_t(request.row_group)];
                left.fetch_sub(1, std::memory_order_release);
                return true;
            };
            one_at_a_time ? load_when_ready(ok, take, ready, visit) : stream_when_ready(ok, take, ready, visit);
        });

        CHECK(ok == (trouble == Trouble::none));
        CHECK(failed == (trouble == Trouble::thrown || trouble == Trouble::not_taken));
        for (int i = 0; i < firsts; ++i) CHECK(first_seen[size_t(i)] <= 1 && (first_seen[size_t(i)] == 1 || !ok));
        for (const auto& seen : second_seen) CHECK(seen == int(ok));
    }
};

void sharing_row_groups() {
    const Table few({200, 1, 0, 300, 7}, kLayouts[0], 1), many(std::vector<int64_t>(45, 60), kLayouts[1], 2),
        others(std::vector<int64_t>(70, 40), kLayouts[2], 3);
    uint32_t seed = 0;
    for (const auto& [first, second] : {std::pair(&few, &many), std::pair(&many, &few), std::pair(&many, &others)})
        for (const bool one_at_a_time : {false, true})
            for (const bool second_leads : {false, true})
                for (const Trouble trouble : {Trouble::none, Trouble::refused, Trouble::thrown, Trouble::not_taken})
                    for (const unsigned lanes : {1u, 2u, 9u}) {
                        const Share share{*first, *second, one_at_a_time, second_leads, lanes, trouble, ++seed};
                        share.check(Order::one_by_one);
                        for (int i = 0; i < 3; ++i) share.check(Order::together);
                    }
}

void sets_of_keys() {
    std::mt19937_64 random(3);
    for (const uint64_t last : {0, 1, 63, 64, 65, 1000, 40000}) {
        std::set<uint64_t> expected{last};
        KeySet keys(last);
        CHECK(!keys.holds(last) && keys.add(last));
        for (uint64_t i = 0; i < last / 3; ++i) {
            const uint64_t key = random() % (last + 1);
            CHECK(keys.add(key) == expected.insert(key).second);
        }
        CHECK(keys.enumerate() == expected.size());
        uint32_t smaller = 0;
        for (uint64_t key = 0; key <= last; ++key) {
            const bool there = expected.contains(key);
            CHECK(keys.holds(key) == there && keys.place(key) == smaller);
            smaller += there;
        }
        for (uint64_t key = last + 1; key < last + 300; ++key) CHECK(!keys.holds(key));
        for (int bit = 20; bit < 64; ++bit)
            CHECK(!keys.holds(last | uint64_t(1) << bit) && !keys.holds(uint64_t(-1) << bit));
    }
    // Of several lanes that add the same key, one is the first.
    KeySet keys(5000);
    std::atomic<int> added{0};
    run(Order::together, 8, [&](unsigned lane) {
        for (uint64_t i = 0; i <= 5000; ++i) added += keys.add(lane % 2 ? i : 5000 - i);
    });
    CHECK(added == 5001 && keys.enumerate() == 5001);
}

void numbers_of_labels() {
    const Table known({100, 100}, kLayouts[2], 4), plain({100}, kLayouts[0], 5);
    for (const Table* table : {&known, &plain}) {
        std::vector<std::string> labels(table->names);
        for (int i = 0; i < 500; ++i) labels.push_back("label " + std::to_string(i % 250));
        LabelNumbers numbers;
        numbers.prepare(table->file, Table::kName);
        std::vector<std::vector<uint16_t>> found(8, std::vector<uint16_t>(labels.size()));
        run(Order::together, 8, [&](unsigned lane) {
            for (size_t k = 0; k < labels.size(); ++k) {
                const size_t i = (k + lane) % labels.size();
                found[lane][i] = numbers.get(labels[i]);
            }
        });
        const std::set<std::string> expected(labels.begin(), labels.end());
        std::vector<uint32_t> place;
        const std::vector<std::string> sorted = numbers.sorted(place);
        // The first dictionary may have labels that no row has.
        CHECK(sorted.size() >= expected.size() && place.size() == sorted.size());
        CHECK(std::is_sorted(sorted.begin(), sorted.end()));
        for (const auto& lane : found)
            for (size_t i = 0; i < labels.size(); ++i) CHECK(sorted[place[lane[i]]] == labels[i]);
    }
    LabelNumbers numbers;
    for (int round = 0; round < 2; ++round)
        for (size_t i = 0; i < LabelNumbers::kMax; ++i) CHECK(numbers.get(std::to_string(i)) == i);
    try {
        numbers.get("one too many");
        CHECK(!"declined");
    } catch (const ma::detail::Error& error) {
        CHECK(error.status == MA_ENOTSUP);
    }
}

void single_strings() {
    Random random(6);
    std::vector<std::unique_ptr<Table>> tables;
    for (const Layout& layout : kLayouts)
        tables.push_back(
            std::make_unique<Table>(std::vector<int64_t>{63, 1, 0, 64, 65, 1000, 0, 200}, layout, random()));

    for (const auto& table : tables) {
        StringColumn names(table->file, Table::kName);
        std::atomic<int> next{0};
        run(Order::together, 4, [&](unsigned) {
            RowGroupPages pages;  // the column has to take what it needs from it
            for (int i; (i = next++) < table->file.num_row_groups();) {
                pages.load(table->file, i, {Table::kKey, Table::kName});
                CHECK(names.add(i, pages));
            }
        });
        for (size_t row = 0; row < table->names.size(); ++row) CHECK(names[int64_t(row)] == table->names[row]);
        RowGroupPages pages;
        CHECK(!StringColumn(table->file, 9).add(0, pages));
    }

    // Any rows in any order, from all files at once, while the lanes also have something else to do.
    for (int round = 0; round < 60; ++round) {
        std::vector<std::vector<int64_t>> rows(tables.size());
        std::vector<std::vector<std::string>> found(tables.size());
        std::vector<StringGatherReq> requests;
        for (size_t t = 0; t < tables.size(); ++t) {
            const size_t count = tables[t]->names.size();
            rows[t].resize(random() % (round % 2 ? 5 : 2 * count));
            for (int64_t& row : rows[t]) row = int64_t(random() % (round % 3 ? count : 100));
            requests.push_back({&tables[t]->file, Table::kName, &rows[t], &found[t]});
        }
        std::vector<std::atomic<int>> others(random() % 40);
        const auto other = [&](size_t i, RowGroupPages& pages) {
            tables[i % tables.size()]->check(5, Table::kKey, pages);
            ++others[i];
            return true;
        };
        CHECK(gather_multi_strings(requests, others.size(), other));
        for (const auto& times : others) CHECK(times == 1);
        for (size_t t = 0; t < tables.size(); ++t)
            for (size_t i = 0; i < rows[t].size(); ++i) CHECK(found[t][i] == tables[t]->names[size_t(rows[t][i])]);
    }
    std::vector<std::string> found;
    for (const auto& table : tables) {
        for (const int64_t row : {int64_t(-1), table->file.num_rows(), INT64_MAX, INT64_MIN}) {
            const std::vector<int64_t> rows{0, row};
            CHECK(!gather_multi_strings({{&table->file, Table::kName, &rows, &found}}));
        }
        const std::vector<int64_t> rows{0, 100}, none;
        CHECK(!gather_multi_strings({{&table->file, Table::kKey, &rows, &found}}));
        const auto fails = [](size_t i, RowGroupPages&) { return i != 3; };
        CHECK(!gather_multi_strings({{&table->file, Table::kName, &rows, &found}}, 5, fails));
        CHECK(gather_multi_strings({{&table->file, Table::kName, &none, &found}}) && found.empty());
    }
    // One row group among many has a codec that is not read here.
    for (const bool dictionary : {false, true}) {
        const Table other({300, 5}, {false, dictionary, true, true}, 9);
        const std::vector<int64_t> rows{4, 63, 200}, last{302};
        std::vector<std::string> all, one;
        const StringGatherReq good{&tables[0]->file, Table::kName, &rows, &all};
        CHECK(gather_multi_strings({good}) && all[2] == tables[0]->names[200]);
        CHECK(!gather_multi_strings({good, {&other.file, Table::kName, &last, &one}}));
        RowGroupPages pages;
        pages.load(other.file, 1, {Table::kName});
        CHECK(!StringColumn(other.file, Table::kName).add(1, pages));
    }
}

void searches() {
    Random random(7);
    for (uint32_t count = 0; count < 70; ++count) {
        std::vector<int64_t> values(count);
        std::vector<int32_t> keys(50);
        for (int64_t& value : values) value = int64_t(random() % 100) - 50;
        for (int32_t& key : keys) key = int32_t(random() % 120) - 60;
        std::sort(values.begin(), values.end());
        const std::vector<uint32_t> places = lower_bounds(values.data(), count, keys.data(), keys.size());
        for (size_t i = 0; i < keys.size(); ++i)
            CHECK(places[i] == std::lower_bound(values.begin(), values.end(), keys[i]) - values.begin());
    }
    const Table table({0, 0, 3, 1, 0, 0, 5, 0}, kLayouts[0], 8);
    const int expected[] = {2, 2, 2, 3, 6, 6, 6, 6, 6};
    for (int64_t row = 0; row < 9; ++row) {
        const int row_group = row_group_of(table.file, row);
        const int64_t at = row - table.file.rg_offset(row_group);
        CHECK(row_group == expected[row] && at >= 0 && at < table.file.row_group(row_group).num_rows);
    }
}

} // namespace

int main() {
    alarm(100);  // instead of waiting forever
    sharing_row_groups();
    sets_of_keys();
    numbers_of_labels();
    single_strings();
    searches();
    std::puts("tpch_stream_test: ok");
    return 0;
}
