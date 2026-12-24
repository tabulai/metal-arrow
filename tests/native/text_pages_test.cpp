// Reading a text column on the CPU and the GPU together, src/parquet/zstd_text.hpp.
//
// Every page has to reach one lane, once. If the GPU decoded its sequences, the text that the lane rebuilds has to be,
// at every step, the beginning of the text that was compressed. The test writes its files itself, so that it can ask
// libzstd for all kinds of frames. libzstd also decodes each one before the GPU does.

#define ZSTD_STATIC_LINKING_ONLY  // for one of the parameters
#include "../../src/parquet/zstd_text.hpp"

#include "ma_runtime.h"

#include <unistd.h>
#include <zstd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

namespace {
using namespace ma::detail;
namespace fast = ma::parquet_scan::fast;
namespace het = ma::parquet_scan::het;
using namespace fast::thrift;
using namespace std::chrono_literals;

enum class Kind { comments, letters, hex, phrase, one_letter, empty, some_long, long_pieces, changing, period, shorter,
                  far };
constexpr Kind kKinds[] = {Kind::comments, Kind::letters, Kind::hex, Kind::phrase, Kind::one_letter,
                           Kind::empty, Kind::some_long, Kind::long_pieces, Kind::changing};

std::string random_letters(std::mt19937& random, size_t count, uint32_t alphabet) {
    std::string out(count, ' ');
    for (char& c : out) c = char(33 + random() % alphabet);
    return out;
}

std::string make_text(Kind kind, std::mt19937& random, uint32_t row) {
    static const std::vector<std::string> words = {"carefully", "special", "requests", "final", "deposits", "sleep",
                                                   "quickly", "the", "ironic", "accounts", "about", "even", "é"};
    switch (kind) {
    case Kind::comments: {
        std::string out;
        for (uint32_t k = 3 + random() % 8; k; --k) out += words[random() % words.size()] + " ";
        return out;
    }
    case Kind::letters: return random_letters(random, random() % 200, 94);
    case Kind::hex: return random_letters(random, random() % 60, 16);
    case Kind::phrase: return "carefully final deposits detect slyly agai" + std::to_string(row);
    case Kind::one_letter: return std::string(random() % 300, 'a');
    // Only the zeros of the lengths, and once so many that whole blocks have nothing else.
    case Kind::empty: return std::string(row == 40 ? 300'000 : 0, '\0');
    // Literals and matches that are too long for the GPU's usual records, now and then or in each row.
    case Kind::some_long: return make_text(row % 40 ? Kind::comments : Kind::long_pieces, random, row);
    case Kind::long_pieces: return random_letters(random, 20 + random() % 100, 94) + words[1] + std::string(90, 'b');
    case Kind::changing: return make_text(kKinds[row / 1500 % 8], random, row);
    // At first this repeats after four bytes, then after eight.
    case Kind::period: return row ? "abcd" : "abcdabcdabcdabcdabcdabcdabcdabcd";
    // The same letters twice, but one is missing: two matches in a row, of which the second is one byte nearer.
    case Kind::shorter: {
        const std::string text = random_letters(random, 10, 94);
        return text + text.substr(0, 5) + text.substr(6);
    }
    // The last rows repeat the first ones, five in each. In between, one has more than 4 MB.
    case Kind::far: {
        const auto letters = [](uint32_t of, size_t count) {
            std::mt19937 own(of);
            return random_letters(own, count, 94);
        };
        if (row < 2500) return letters(row, 13);
        if (row == 2500) return letters(row, 4'200'000);
        std::string out;
        for (uint32_t k = 0; k < 5; ++k) out += letters((row - 2501) * 5 + k, 13);
        return out;
    }
    }
    return {};
}

struct Column {
    Kind kind;
    bool optional = false;
};

struct Compression {
    int level = 1;
    std::vector<std::pair<ZSTD_cParameter, int>> parameters;
};

// How each chunk is cut into pages.
struct Paging {
    uint32_t pages = 1;       // at least one row each
    bool version2 = false;
    bool dictionary = false;  // which the first page uses
};

// Writes the compact protocol of Thrift.
class Writer {
public:
    std::string out;

    void begin() { ids_.push_back(0); }
    void end() {
        out += '\0';
        ids_.pop_back();
    }
    void field(int id, uint8_t type) { out += char((id - std::exchange(ids_.back(), id)) << 4 | type); }
    void varint(uint64_t v) {
        for (; v > 127; v >>= 7) out += char(v | 128);
        out += char(v);
    }
    void number(int id, uint8_t type, uint64_t v) {
        field(id, type);
        varint(v << 1);
    }
    void text(std::string_view s) {
        varint(s.size());
        out += s;
    }
    void list(int id, uint8_t element, uint64_t size) {
        field(id, kList);
        out += char(std::min<uint64_t>(size, 15) << 4 | element);
        if (size > 14) varint(size);
    }

private:
    std::vector<int> ids_;
};

// A file of string columns without nulls, whose row groups have these sizes.
class File {
public:
    struct Page {
        uint32_t first = 0, rows = 0;  // in the row group
        std::string text, frame;
        bool plain = true, levels = false;  // whether the text starts with definition levels
    };

    File(const std::vector<Column>& columns, const std::vector<uint32_t>& groups, const Compression& compression,
         const Paging& paging = {}, uint32_t seed = 1) {
        std::mt19937 random(seed);
        std::string file = "PAR1";
        for (const uint32_t rows : groups)
            for (const Column& column : columns) {
                Chunk& chunk = chunks_.emplace_back();
                chunk.offset = chunk.data = file.size();
                if (!rows) continue;
                if (paging.dictionary) {
                    const std::string frame = compress(make_strings(column, 0, 9, random), compression);
                    file += header({0, 9, make_strings(column, 0, 9, random), frame}, kDictionary, "") + frame;
                    chunk.data = file.size();
                }
                for (uint32_t left = rows, pages = std::min(paging.pages, rows); pages; --pages) {
                    Page& page = chunk.pages.emplace_back();
                    page.first = rows - left;
                    page.rows = pages == 1 ? left : 1 + random() % (2 * (left / pages) - 1);
                    left -= page.rows;
                    page.plain = !paging.dictionary || page.first;
                    page.levels = column.optional && !paging.version2;
                    const std::string levels = column.optional ? make_levels(page.rows, paging.version2) : "";
                    // Nobody here decodes the pages with indices.
                    page.text = (page.levels ? levels : "") + make_strings(column, page.first, page.rows, random);
                    page.frame = compress(page.text, compression);
                    const std::string apart = paging.version2 ? levels : "";
                    file += header(page, paging.version2 ? kVersion2 : kVersion1, apart) + apart + page.frame;
                }
                chunk.stored = file.size() - chunk.offset;
            }
        columns_ = columns.size();
        const std::string end = footer(columns, groups);
        const auto size = uint32_t(end.size());
        file += end;
        file.append(reinterpret_cast<const char*>(&size), sizeof(size));
        file += "PAR1";

        char name[] = "/tmp/ma-text-pages-XXXXXX";
        const int fd = mkstemp(name);
        CHECK(fd >= 0);
        CHECK(::write(fd, file.data(), file.size()) == ssize_t(file.size()));
        close(fd);
        const bool opened = reader.open_file(name);
        unlink(name);
        CHECK(opened && reader.num_row_groups() == int(groups.size()));
        fast::share_pages(reader, INT64_MAX, 1);
    }

    const std::vector<Page>& pages(int row_group, int column) const {
        return chunks_[size_t(row_group) * columns_ + size_t(column)].pages;
    }
    size_t count_pages(int column) const {
        size_t count = 0;
        for (int rg = 0; rg < reader.num_row_groups(); ++rg) count += pages(rg, column).size();
        return count;
    }

    fast::MappedParquet reader;

private:
    struct Chunk {
        std::vector<Page> pages;
        uint64_t offset = 0, data = 0, stored = 0;  // of the chunk, of its first data page, and all of its bytes
    };
    enum { kVersion1 = 0, kDictionary = 2, kVersion2 = 3 };

    static std::string make_strings(const Column& column, uint32_t first, uint32_t rows, std::mt19937& random) {
        std::string out;
        for (uint32_t row = first; row < first + rows; ++row) {
            const std::string text = make_text(column.kind, random, row);
            const auto size = uint32_t(text.size());
            out.append(reinterpret_cast<const char*>(&size), sizeof(size));
            out += text;
        }
        return out;
    }
    // One run of definition levels. Version 1 has its size in front.
    static std::string make_levels(uint32_t rows, bool version2) {
        Writer w;
        w.varint(uint64_t(rows) << 1);
        w.out += '\1';
        const auto size = uint32_t(w.out.size());
        if (!version2) w.out.insert(0, reinterpret_cast<const char*>(&size), sizeof(size));
        return w.out;
    }
    static std::string compress(const std::string& text, const Compression& compression) {
        ZSTD_CCtx* const context = ZSTD_createCCtx();
        ZSTD_CCtx_setParameter(context, ZSTD_c_compressionLevel, compression.level);
        for (const auto& [parameter, value] : compression.parameters)
            CHECK(!ZSTD_isError(ZSTD_CCtx_setParameter(context, parameter, value)));
        std::string out(ZSTD_compressBound(text.size()), ' '), again(text.size(), ' ');
        const size_t size = ZSTD_compress2(context, out.data(), out.size(), text.data(), text.size());
        CHECK(!ZSTD_isError(size));
        ZSTD_freeCCtx(context);
        out.resize(size);
        CHECK(ZSTD_decompress(again.data(), again.size(), out.data(), size) == text.size() && again == text);
        return out;
    }
    // `levels` are stored in front of the frame.
    static std::string header(const Page& page, int type, const std::string& levels) {
        Writer w;
        w.begin();
        w.number(1, kI32, uint64_t(type));
        w.number(2, kI32, levels.size() + page.text.size());
        w.number(3, kI32, levels.size() + page.frame.size());
        w.field(type == kDictionary ? 7 : type == kVersion2 ? 8 : 5, kStruct);
        w.begin();
        w.number(1, kI32, page.rows);
        if (type == kVersion2) {
            w.number(2, kI32, 0);
            w.number(3, kI32, page.rows);
            w.number(4, kI32, page.plain ? 0 : 8);
            w.number(5, kI32, levels.size());
            w.number(6, kI32, 0);
        } else {
            w.number(2, kI32, page.plain ? 0 : 8);
            if (type == kVersion1) {
                w.number(3, kI32, 3);
                w.number(4, kI32, 3);
            }
        }
        w.end();
        w.end();
        return w.out;
    }
    std::string footer(const std::vector<Column>& columns, const std::vector<uint32_t>& groups) const {
        Writer w;
        w.begin();
        w.number(1, kI32, 1);
        w.list(2, kStruct, columns.size() + 1);
        w.begin();
        w.field(4, kBinary);
        w.text("schema");
        w.number(5, kI32, columns.size());
        w.end();
        for (size_t c = 0; c < columns.size(); ++c) {
            w.begin();
            w.number(1, kI32, 6);
            w.number(3, kI32, columns[c].optional);
            w.field(4, kBinary);
            w.text("c" + std::to_string(c));
            w.number(6, kI32, 0);
            w.end();
        }
        uint64_t rows = 0;
        for (const uint32_t count : groups) rows += count;
        w.number(3, kI64, rows);
        w.list(4, kStruct, groups.size());
        for (size_t g = 0; g < groups.size(); ++g) {
            w.begin();
            w.list(1, kStruct, columns.size());
            uint64_t bytes = 0;
            for (size_t c = 0; c < columns.size(); ++c) {
                const Chunk& chunk = chunks_[g * columns.size() + c];
                w.begin();
                w.number(2, kI64, chunk.offset);
                w.field(3, kStruct);
                w.begin();
                w.number(1, kI32, 6);
                w.list(2, kI32, 1);
                w.varint(0);
                w.list(3, kBinary, 1);
                w.text("c" + std::to_string(c));
                w.number(4, kI32, 6);
                w.number(5, kI64, groups[g]);
                w.number(6, kI64, chunk.stored);
                w.number(7, kI64, chunk.stored);
                w.number(9, kI64, chunk.data);
                if (chunk.data != chunk.offset) w.number(11, kI64, chunk.offset);
                w.end();
                w.end();
                bytes += chunk.stored;
            }
            w.number(2, kI64, bytes);
            w.number(3, kI64, groups[g]);
            w.end();
        }
        w.end();
        return w.out;
    }

    std::vector<Chunk> chunks_;
    size_t columns_ = 0;
};

// The kinds of blocks (0 to 2), of literals (10 to 13) and of the three tables (20 to 43) that were rebuilt.
std::atomic<bool> seen_kinds[44];

void note_kinds(const File::Page& page) {
    het::detail_zstd::BlockReader blocks;
    het::detail_zstd::BlockReader::Block block;
    CHECK(blocks.open(reinterpret_cast<const uint8_t*>(page.frame.data()), page.frame.size(), page.text.size()));
    while (!blocks.last) {
        CHECK(blocks.next(block));
        seen_kinds[block.type] = true;
        if (block.type == 2) seen_kinds[10 + block.literal_type] = true;
        for (int table = 0; block.sequences && table < 3; ++table)
            seen_kinds[20 + 10 * table + ((*block.rest >> (6 - 2 * table)) & 3)] = true;
    }
}

ma_context* make_context(uint64_t limit = uint64_t(2) << 30) {
    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = MA_BUFFER_METAL;
    options.memory_limit_bytes = limit;
    ma_context* context = nullptr;
    CHECK(ma_context_create(&options, &context) == MA_OK);
    return context;
}

struct Outcome {
    int rebuilt = 0, read = 0;  // pages
};

struct Settings {
    unsigned lanes = 4;
    bool one_by_one = false;  // the lanes run one after the other
    bool refuse = false;      // every other rebuilt page, halfway
    std::chrono::milliseconds head_start = 10ms;  // for the GPU, after a lane has prepared the pages
};

Outcome read_column(ma_context* context, const File& file, int column, const Settings& settings = {}) {
    std::mutex mutex;
    std::set<const File::Page*> visited;
    const auto visit = [&](const fast::RowRange& rows) -> const File::Page& {
        const std::vector<File::Page>& pages = file.pages(rows.group, column);
        const auto page = std::find_if(pages.begin(), pages.end(), [&](const auto& p) { return p.first == rows.first; });
        CHECK(page != pages.end() && page->rows == rows.rows);
        return *page;
    };
    const auto finish = [&](const File::Page& page) {
        std::lock_guard lock(mutex);
        CHECK(visited.insert(&page).second);
    };
    std::atomic<int> rebuilt{0}, read{0};
    // Without any latency, the GPU gets pages even if there are few.
    het::TextPages pages(context, file.reader, column, /*latency=*/0);
    pages.prepare();
    std::this_thread::sleep_for(settings.head_start);
    const auto lane = [&](unsigned) {
        pages.prepare();
        pages.run(
            [&](const fast::RowRange& rows, het::TextPages::Text& text) {
                const File::Page& expected = visit(rows);
                CHECK(expected.plain);
                size_t checked = 0;
                while (text.next()) {
                    CHECK(text.size() >= checked && text.size() <= expected.text.size());
                    CHECK(!std::memcmp(text.data() + checked, expected.text.data() + checked, text.size() - checked));
                    CHECK(text.levels() == expected.levels);
                    checked = text.size();
                    if (settings.refuse && rows.group % 2) return false;
                }
                if (!text.complete()) return false;
                CHECK(checked == expected.text.size());
                note_kinds(expected);
                finish(expected);
                ++rebuilt;
                return true;
            },
            [&](const fast::RowRange& rows) {
                finish(visit(rows));
                ++read;
            });
    };
    if (settings.one_by_one)
        for (unsigned k = 0; k < settings.lanes; ++k) lane(k);
    else
        parallel::run_lanes(settings.lanes, lane);
    CHECK(visited.size() == file.count_pages(column) && size_t(rebuilt + read) == visited.size());
    return {rebuilt, read};
}

// Reads a column whose pages the GPU can decode, so many of them. If it was late because of other programs, it gets
// more time.
void expect_rebuilt(int wanted, ma_context* context, const File& file, int column, Settings settings = {}) {
    while (read_column(context, file, column, settings).rebuilt < wanted) {
        settings.head_start *= 2;
        if (settings.head_start < 2s) continue;
        std::fprintf(stderr, "the GPU decoded less than %d pages of column %d\n", wanted, column);
        std::abort();
    }
}

void every_kind_of_text(ma_context* context) {
    std::vector<Column> columns;
    for (const Kind kind : kKinds) columns.push_back({kind, /*optional=*/int(kind) % 2 == 0});
    std::vector<uint32_t> groups(20, 700);
    for (const uint32_t rows : {1, 2, 9, 0, 5000, 63, 64, 12'000}) groups.push_back(rows);

    // The GPU leaves blocks in which many sequences are long to the lanes, and pages of very many blocks. These are
    // the kinds of text that it should decode.
    const std::vector<Kind> usual = {Kind::comments, Kind::phrase, Kind::empty, Kind::some_long, Kind::changing};
    struct Case {
        Compression compression;
        std::vector<Kind> by_gpu;
    };
    const Case cases[] = {
        {{1}, {Kind::comments, Kind::letters, Kind::hex, Kind::phrase, Kind::empty, Kind::some_long, Kind::changing}},
        {{-5}, usual},
        {{3}, usual},
        {{12}, usual},
        {{3, {{ZSTD_c_strategy, ZSTD_btopt}}}, usual},  // names all recent offsets
        {{3, {{ZSTD_c_literalCompressionMode, ZSTD_ps_disable}}}, usual},
        {{3, {{ZSTD_c_contentSizeFlag, 0}}}, usual},
        // Blocks that share tables. The smaller ones are too many in the larger pages.
        {{3, {{ZSTD_c_targetCBlockSize, 8000}}}, usual},
        {{3, {{ZSTD_c_targetCBlockSize, 1340}}}, {Kind::letters, Kind::empty}},
        {{3, {{ZSTD_c_windowLog, 10}}}, {Kind::letters, Kind::empty}},
    };
    for (const auto& [compression, by_gpu] : cases) {
        const File file(columns, groups, compression);
        for (size_t c = 0; c < columns.size(); ++c) {
            const bool expected = std::find(by_gpu.begin(), by_gpu.end(), columns[c].kind) != by_gpu.end();
            expect_rebuilt(expected ? 23 : 1, context, file, int(c));
        }
    }
    // The lanes have to read frames with a checksum.
    const File file(columns, groups, {3, {{ZSTD_c_checksumFlag, 1}}});
    for (size_t c = 0; c < columns.size(); ++c) CHECK(!read_column(context, file, int(c)).rebuilt);
    // Literals that are all the same, the offsets that are recent before there is any, and one less than the last.
    expect_rebuilt(20, context, File({{Kind::empty}}, std::vector<uint32_t>(20, 2), {19}), 0);
    expect_rebuilt(20, context, File({{Kind::period}}, std::vector<uint32_t>(20, 30), {19}), 0);
    expect_rebuilt(20, context, File({{Kind::shorter}}, std::vector<uint32_t>(20, 700), {19}), 0);
    for (const int kind : {0, 1, 2, 10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33, 40, 41, 42, 43})
        if (!seen_kinds[kind]) {
            std::fprintf(stderr, "no page has a block, literals or a table of kind %d\n", kind);
            std::abort();
        }

    // The records have no room for matches from as far back as those at the end of the largest page here. Their
    // length is odd, so that the lowest bit of the offset that does not fit would not change it.
    std::vector<uint32_t> sizes(20, 100);
    sizes[7] = 3000;
    const File large({{Kind::far}}, sizes, {3, {{ZSTD_c_windowLog, 23}}});
    expect_rebuilt(19, context, large, 0);
    CHECK(read_column(context, large, 0).read > 0);
}

// Chunks of several pages, of which some have indices of a dictionary. The GPU gets all others.
void several_pages(ma_context* context) {
    for (const bool version2 : {false, true})
        for (const bool dictionary : {false, true}) {
            const File file({{Kind::comments, true}, {Kind::phrase}, {Kind::some_long, true}}, {9000, 0, 7000, 1, 3, 12'000},
                            {3}, {.pages = 11, .version2 = version2, .dictionary = dictionary});
            for (int column = 0; column < 3; ++column) {
                int plain = 0;
                for (int rg = 0; rg < file.reader.num_row_groups(); ++rg)
                    for (const File::Page& page : file.pages(rg, column)) plain += page.plain;
                CHECK(file.count_pages(column) == 37 && plain == (dictionary ? 32 : 37));
                expect_rebuilt(plain, context, file, column);
                for (int round = 0; round < 5; ++round) read_column(context, file, column, {.lanes = 16, .head_start = 0ms});
            }
        }
}

// Lanes that run one after the other, a lane that does not want all of a page, many lanes, and few pages.
void other_callers(ma_context* context) {
    const File file({{Kind::comments}}, std::vector<uint32_t>(50, 3000), {});
    expect_rebuilt(45, context, file, 0, {.one_by_one = true});
    expect_rebuilt(45, context, file, 0, {.lanes = 1});
    CHECK(read_column(context, file, 0, {.refuse = true}).read >= 25);
    for (int round = 0; round < 30; ++round) read_column(context, file, 0, {.lanes = 16, .head_start = 0ms});
    CHECK(read_column(context, File({{Kind::comments}}, std::vector<uint32_t>(15, 3000), {}), 0).read == 15);
    CHECK(read_column(context, File({{Kind::comments}}, {}, {}), 0).read == 0);
}

// Without memory for the pages or for what the GPU writes, the lanes read the pages on their own.
void little_memory() {
    const File file({{Kind::comments, true}}, std::vector<uint32_t>(200, 1000), {});
    for (uint64_t limit = 1 << 10; limit < 64 << 20; limit += limit / 2) {
        ma_context* const context = make_context(limit);
        const Outcome out = read_column(context, file, 0);
        CHECK(limit > 1 << 10 || !out.rebuilt);
        ma_context_release(context);
    }
}

// If a lane fails, the others stop, and the error gets out although the GPU may still work.
void failing_lane(ma_context* context) {
    const File file({{Kind::comments}}, std::vector<uint32_t>(100, 3000), {});
    int stopped = 0;
    for (int failing = 0; failing < 40; failing += 2) {
        std::atomic<int> visits{0};
        const auto visit = [&] {
            if (visits.fetch_add(1) == failing) throw std::runtime_error("a lane fails");
            std::this_thread::sleep_for(100us);
        };
        bool caught = false;
        try {
            het::TextPages pages(context, file.reader, 0, /*latency=*/0);
            parallel::run_lanes(8, [&](unsigned) {
                pages.prepare();
                pages.run([&](const fast::RowRange&, het::TextPages::Text&) { visit(); return true; },
                          [&](const fast::RowRange&) { visit(); });
            });
        } catch (const std::runtime_error&) {
            caught = true;
        }
        CHECK(caught);
        stopped += visits < 100;
    }
    CHECK(stopped > 10);
}
} // namespace

int main() {
    ma_context* const context = make_context();
    every_kind_of_text(context);
    several_pages(context);
    other_callers(context);
    little_memory();
    failing_lane(context);
    ma_context_release(context);
    std::puts("text pages: ok");
}
