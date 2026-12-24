// Reading the page layouts of different writers: src/parquet/column_pages.hpp and the readers on top of it, with files
// that Arrow C++ writes. Pages end at other rows in each column, dictionaries give way to plain pages in the middle of
// a chunk, and lanes share large row groups. Nothing here runs on the GPU.

#include "parquet_table.hpp"

#include "../../src/parquet/string_gather.hpp"
#include "../../src/parquet/tpch_stream.hpp"

#include <numeric>

namespace {
using namespace ma_test;
namespace het = ma::parquet_scan::het;

// Every mixture of these, each with small pages, small dictionaries, and pieces of row groups.
std::vector<Layout> all_layouts() {
    constexpr auto zstd = Compression::ZSTD, snappy = Compression::SNAPPY, none = Compression::UNCOMPRESSED;
    std::vector<Layout> out;
    for (const bool version2 : {false, true})
        for (const auto& [codec, names] : {std::pair(zstd, zstd), {snappy, snappy}, {none, none}, {zstd, snappy}, {snappy, zstd}})
            for (const bool optional : {false, true})
                for (const int pages : {0, 1, 2, 3}) {
                    Layout layout{.optional = optional, .dictionary = pages > 1, .codec = codec, .names_codec = names,
                                  .version2 = version2};
                    if (pages) layout.page_bytes = pages == 2 ? 150 : 1500;
                    if (pages == 3) layout.dictionary_bytes = 1200;
                    out.push_back(layout);
                }
    return out;
}

// Whether the writer did what the layout asks for.
void check_pages(const Table& table, const Layout& layout) {
    for (int group = 0; group < table.file.stored_groups(); ++group) {
        if (table.file.stored_group(group).num_rows < 2000) continue;
        for (int column = 0; column < Table::kColumns; ++column) {
            const auto& chunk = table.file.shared_pages()->chunk(table.file, group, column);
            CHECK(chunk.good && chunk.layout.has_dictionary == layout.dictionary);
            CHECK((chunk.layout.data.size() > 1) == (layout.page_bytes < 1 << 20));
            const auto is_plain = [](const PagePlace& page) { return page.header.encoding == ENC_PLAIN; };
            const auto plain = std::count_if(chunk.layout.data.begin(), chunk.layout.data.end(), is_plain);
            CHECK(bool(plain) == (!layout.dictionary || layout.dictionary_bytes < 1 << 20));
            CHECK((plain == ptrdiff_t(chunk.layout.data.size())) == !layout.dictionary);
            for (const PagePlace& page : chunk.layout.data)
                CHECK(page.header.type == (layout.version2 ? PAGE_DATA_V2 : PAGE_DATA_V1));
        }
    }
}

// The row groups are taken by several lanes, which read some columns with one call and others later.
void in_any_order(const Table& table, Order order, unsigned lanes) {
    std::atomic<int> next{0};
    const int groups = table.file.num_row_groups();
    run_in_order(order, lanes, [&](unsigned lane) {
        Random random(lane);
        RowGroupPages pages;
        for (int task; (task = next++) < groups;) {
            const int row_group = lane % 2 ? table.file.nth(task) : task;
            if (random() % 3) pages.load(table.file, row_group, {Table::kName, Table::kKey});
            for (const int column : {Table::kSize, Table::kKey, Table::kPrice, Table::kName})
                table.check(row_group, column, pages);
            RowPicker picker;
            const auto rows = uint32_t(table.file.row_group(row_group).num_rows);
            for (const int column : {Table::kKey, Table::kSize, Table::kPrice}) {
                CHECK(picker.open(table.file, row_group, column, pages));
                int64_t value = 0;
                CHECK(!picker.get(rows, value));
                for (uint32_t k = 0, row = 0; rows && k < 30; ++k) {
                    row = k % 7 ? row + uint32_t(random() % (rows - row)) : uint32_t(random() % rows);
                    CHECK(picker.get(row, value));
                    CHECK(value == table.number(column, size_t(table.file.rg_offset(row_group)) + row));
                }
            }
        }
    });
}

void streamed(const Table& table, Order order, unsigned lanes) {
    std::atomic<int> next{0}, visits{0};
    const int groups = table.file.num_row_groups();
    const std::array<int, 3> all{Table::kPrice, Table::kName, Table::kKey};
    RowGroupStream<> stream;
    run_in_order(order, lanes, [&](unsigned) {
        stream.run(
            [&](RowGroupRequest& request) {
                const int task = next++;
                if (task < groups) request = {&table.file, table.file.nth(task), std::span(all).first(size_t(task) % 3 + 1)};
                return task < groups;
            },
            [&](const RowGroupRequest& request, RowGroupPages& pages) {
                for (const int column : request.columns) table.check(request.row_group, column, pages);
                CHECK(!table.matches(request.row_group, Table::kSize, pages) || !table.file.row_group(request.row_group).num_rows);
                ++visits;
            });
    });
    CHECK(visits == groups);
}

// Whole columns through the queue of pages, of which some hold numbers and others need the general reader.
void in_a_wave(const Table& table, const Layout& layout) {
    for (const int column : {Table::kKey, Table::kPrice}) {
        std::vector<int64_t> values(size_t(table.file.num_rows()) + 1, 77);
        het::JobList list;
        CHECK(list.add(table.file, column, {8, reinterpret_cast<uint8_t*>(values.data()), 0}));
        std::vector<het::PageJob> jobs = list.build();
        const auto plain = std::count_if(jobs.begin(), jobs.end(), [](const het::PageJob& job) { return job.stored; });
        CHECK(!plain == (column == Table::kPrice || layout.codec != Compression::ZSTD ||
                         (layout.dictionary && layout.dictionary_bytes == Layout{}.dictionary_bytes)));
        int64_t rows = 0;
        for (const het::PageJob& job : jobs) rows += job.rows;
        CHECK(rows == table.file.num_rows());
        het::DecodeWave wave(nullptr, std::move(jobs), {}, 0, [](const het::PageJob& job, RowGroupPages& pages) {
            return read_rg_i64(*job.file, job.range(), job.column, reinterpret_cast<int64_t*>(job.host), pages);
        });
        CHECK(wave.finish());
        for (size_t row = 0; row < values.size(); ++row)
            CHECK(values[row] == (row + 1 < values.size() ? table.number(column, row) : 77));
    }
    het::JobList list;
    CHECK(!list.add(table.file, Table::kSize, {8, nullptr, 0}) && !list.add(table.file, Table::kName, {8, nullptr, 0}));
}

void single_strings(const Table& table, Order order, Random& random) {
    for (const size_t count : {size_t(1), size_t(30), table.names.size()}) {
        std::vector<int64_t> rows(count);
        for (int64_t& row : rows) row = int64_t(random() % table.names.size());
        std::vector<std::string> found;
        CHECK(gather_multi_strings({{&table.file, Table::kName, &rows, &found}}));
        for (size_t i = 0; i < count; ++i) CHECK(found[i] == table.names[size_t(rows[i])]);
    }
    StringColumn names(table.file, Table::kName);
    std::atomic<int> next{0};
    run_in_order(order, 4, [&](unsigned) {
        RowGroupPages pages;
        for (int task; (task = next++) < table.file.num_row_groups();) CHECK(names.add(table.file.nth(task), pages));
    });
    for (size_t row = 0; row < table.names.size(); ++row) CHECK(names[int64_t(row)] == table.names[row]);
}

void every_layout() {
    const std::vector<int64_t> groups{700, 0, 3001, 1, 64, 2500, 0};
    std::atomic<size_t> next{0};
    const std::vector<Layout> layouts = all_layouts();
    run_in_order(Order::together, 8, [&](unsigned) {
        for (size_t i; (i = next++) < layouts.size();) {
            Random random{uint32_t(i)};
            // Whole row groups, and pieces that end before, behind and at the borders of pages.
            for (const auto& [most, piece] : {std::pair(INT64_MAX, int64_t(1)), {500, 200}, {2600, 1024}, {63, 1 + int64_t(random() % 90)}}) {
                Layout layout = layouts[i];
                layout.most = most;
                layout.piece = piece;
                const Table table(groups, layout, uint32_t(i));
                CHECK((table.file.num_row_groups() > int(groups.size())) == (most < 5000));
                check_pages(table, layout);
                for (const Order order : {Order::one_by_one, Order::together}) {
                    in_any_order(table, order, 5);
                    streamed(table, order, 3);
                    single_strings(table, order, random);
                }
                in_a_wave(table, layout);
            }
        }
    });
}

// One null somewhere. Whoever needs its page has to decline, and nobody else gets wrong values.
void nulls() {
    Random random(5);
    for (const bool version2 : {false, true})
        for (const bool dictionary : {false, true})
            for (const int64_t page_bytes : {int64_t(1) << 30, int64_t(700)})
                for (const int64_t most : {INT64_MAX, int64_t(300)}) {
                    const std::vector<int64_t> groups{500, 1200, 90};
                    const int64_t null = int64_t(random() % 1790);
                    const Table table(groups, {.optional = true, .dictionary = dictionary, .version2 = version2,
                                               .page_bytes = page_bytes, .null_row = null, .most = most, .piece = 128}, 6);
                    const int with_null = table.file.range(row_group_of(table.file, null)).group;
                    int declined = 0;
                    RowGroupPages pages;
                    for (int rg = 0; rg < table.file.num_row_groups(); ++rg) {
                        const int64_t first = table.file.rg_offset(rg), end = first + table.file.row_group(rg).num_rows;
                        for (int column = 0; column < Table::kColumns; ++column) {
                            const bool good = table.matches(rg, column, pages);
                            CHECK(!good || null < first || null >= end);
                            CHECK(good || table.file.range(rg).group == with_null);
                            declined += !good;
                        }
                    }
                    CHECK(declined >= Table::kColumns);
                    const std::vector<int64_t> rows{null};
                    std::vector<std::string> found;
                    CHECK(!gather_multi_strings({{&table.file, Table::kName, &rows, &found}}));
                    std::vector<int64_t> values(size_t(table.file.num_rows()));
                    het::JobList list;
                    if (!list.add(table.file, Table::kKey, {8, reinterpret_cast<uint8_t*>(values.data()), 0})) continue;
                    het::DecodeWave wave(nullptr, list.build(), {}, 0, [](const het::PageJob& job, RowGroupPages& own) {
                        return read_rg_i64(*job.file, job.range(), job.column, reinterpret_cast<int64_t*>(job.host), own);
                    });
                    CHECK(!wave.finish());
                }
}

// Pages that lanes share are gone from memory once all their rows were read, and come back if somebody asks again.
void shared_pages_are_dropped() {
    const Table table({5000}, {.dictionary = true, .page_bytes = 3000, .dictionary_bytes = 9000, .most = 100, .piece = 77}, 7);
    for (const Order order : {Order::together, Order::one_by_one}) in_any_order(table, order, 4);
    for (int column = 0; column < Table::kColumns; ++column) {
        SharedPages::Chunk& chunk = table.file.shared_pages()->chunk(table.file, 0, column);
        CHECK(chunk.layout.data.size() > 1 && chunk.dictionary.claim());  // so nobody has it
        for (size_t i = 0; i < chunk.layout.data.size(); ++i) CHECK(chunk.data[i].claim());
    }
}

// The order in which lanes take the pieces has each of them once, and starts with different row groups.
void order_of_pieces() {
    for (const auto& groups : {std::vector<int64_t>{1000}, {10, 1000, 0, 400}, std::vector<int64_t>(40, 90)}) {
        const Table table(groups, {.most = 50, .piece = 20}, 8);
        std::vector<int> seen(size_t(table.file.num_row_groups()));
        int64_t rows = 0;
        for (int i = 0; i < int(seen.size()); ++i) {
            ++seen[size_t(table.file.nth(i))];
            const RowRange range = table.file.range(i);
            CHECK(table.file.rg_offset(i) == rows && table.file.first_row(range) == rows);
            CHECK(range.rows == table.file.row_group(i).num_rows && range.rows <= 50);
            rows += range.rows;
        }
        CHECK(rows == table.file.num_rows() && table.file.rg_offset(int(seen.size())) == rows);
        CHECK(std::count(seen.begin(), seen.end(), 1) == ptrdiff_t(seen.size()));
        for (int i = 0; i < std::min(int(groups.size()), MappedParquet::kGroupsAtATime); ++i)
            CHECK(table.file.range(table.file.nth(i)).group == i);
    }
}

} // namespace

int main() {
    alarm(200);  // instead of waiting forever
    every_layout();
    nulls();
    shared_pages_are_dropped();
    order_of_pieces();
    std::puts("page layouts: ok");
    return 0;
}
