// Decoding whole columns on the CPU and the GPU together, src/parquet/zstd_het.hpp, with files that
// Arrow C++ writes.
//
//     ma_decode_wave_test [rounds with damaged pages] [--damaged-on-gpu]
//
// The CPU and the GPU get separate memory for their output, so that the test sees who decoded a page.
// Damaged pages are compared with what libzstd makes of them.

#include "../../src/parquet/tpch_common.hpp"
#include "../../src/parquet/zstd_het.hpp"

#include "ma_runtime.h"

#include <arrow/io/file.h>
#include <parquet/api/writer.h>
#include <unistd.h>

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

namespace {
using namespace ma::detail;
namespace fast = ma::parquet_scan::fast;
namespace het = ma::parquet_scan::het;
using fast::MappedParquet;
using Values = std::vector<int64_t>;

constexpr uint8_t kPoison = 0xA5;
constexpr double kBusy = 1e9;  // work of the caller that never ends, so the GPU gets all it can take

enum class Kind { sorted, random, price, constant, noise, periodic, sparse };
constexpr Kind kKinds[] = {Kind::sorted, Kind::random, Kind::price, Kind::constant, Kind::noise, Kind::periodic, Kind::sparse};

Values make_values(Kind kind, int64_t rows, uint32_t seed) {
    std::mt19937_64 random(seed);
    Values out(static_cast<size_t>(rows));
    int64_t key = int64_t(random() % 1000000);
    for (size_t i = 0; i < out.size(); ++i) {
        switch (kind) {
        case Kind::sorted: key += random() % 4 == 0 ? int64_t(1 + random() % 25) : 0; out[i] = key; break;
        case Kind::random: out[i] = 1 + int64_t(random() % 2000000); break;
        case Kind::price: out[i] = int64_t(1 + random() % 50) * int64_t(90000 + random() % 120000); break;
        case Kind::constant: out[i] = 0x0102030405060708; break;
        case Kind::noise: out[i] = int64_t(random()); break;
        case Kind::periodic: out[i] = i < 1777 || i % 3001 == 0 ? int64_t(random() >> 20) : out[i - 1777]; break;
        case Kind::sparse: out[i] = random() % 60 ? 0 : int64_t(random() % 100000); break;
        }
    }
    return out;
}

struct Column {
    Kind kind;
    bool optional = false, nulls = false, dictionary = false;
};

struct Paging {
    int64_t bytes = 1 << 30;             // after which a page ends
    bool version2 = false;
    int64_t dictionary_bytes = 1 << 30;  // after which the rest of a chunk has plain pages
};

// A file of INT64 columns and what they hold.
class File {
public:
    File(std::vector<Column> columns, std::vector<int64_t> groups, const Paging& paging = {}) : columns_(std::move(columns)) {
        char name[] = "/tmp/ma-decode-wave-XXXXXX";
        const int fd = mkstemp(name);
        CHECK(fd >= 0);
        close(fd);
        path_ = name;
        write(groups, paging);
        CHECK(reader.open_file(path_.c_str()));
        CHECK(reader.num_row_groups() == int(groups.size()));
        fast::share_pages(reader, INT64_MAX, 1);
    }
    ~File() { unlink(path_.c_str()); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    const std::vector<Column>& columns() const { return columns_; }
    const std::string& path() const { return path_; }
    const int64_t* values(const fast::RowRange& rows, int column) const {
        return expected_[size_t(column)].data() + reader.first_row(rows);
    }
    MappedParquet reader;

private:
    void write(const std::vector<int64_t>& groups, const Paging& paging) {
        ::parquet::schema::NodeVector fields;
        ::parquet::WriterProperties::Builder properties;
        properties.compression(::parquet::Compression::ZSTD)->version(::parquet::ParquetVersion::PARQUET_1_0)
            ->data_page_version(paging.version2 ? ::parquet::ParquetDataPageVersion::V2 : ::parquet::ParquetDataPageVersion::V1)
            ->data_pagesize(paging.bytes)->dictionary_pagesize_limit(paging.dictionary_bytes)
            ->write_batch_size(paging.bytes < 1 << 20 ? 512 : 1 << 30)->disable_dictionary();
        // Newer versions of Arrow also limit the rows of a page. Here only `paging` does.
        [](auto& p) { if constexpr (requires { p.max_rows_per_page(1 << 30); }) p.max_rows_per_page(1 << 30); }(properties);
        for (size_t c = 0; c < columns_.size(); ++c) {
            const std::string name = "c" + std::to_string(c);
            fields.push_back(::parquet::schema::PrimitiveNode::Make(
                name, columns_[c].optional ? ::parquet::Repetition::OPTIONAL : ::parquet::Repetition::REQUIRED, ::parquet::Type::INT64));
            if (columns_[c].dictionary) properties.enable_dictionary(name);
        }
        const auto schema = std::static_pointer_cast<::parquet::schema::GroupNode>(
            ::parquet::schema::GroupNode::Make("schema", ::parquet::Repetition::REQUIRED, fields));
        auto out = ::arrow::io::FileOutputStream::Open(path_).ValueOrDie();
        auto writer = ::parquet::ParquetFileWriter::Open(out, schema, properties.build());
        expected_.resize(columns_.size());
        uint32_t seed = 1;
        for (const int64_t rows : groups) {
            auto* const group = writer->AppendRowGroup();
            for (size_t c = 0; c < columns_.size(); ++c) {
                Values values = make_values(columns_[c].kind, rows, ++seed);
                auto* const column = static_cast<::parquet::Int64Writer*>(group->NextColumn());
                std::vector<int16_t> levels(values.size(), 1);
                if (columns_[c].nulls) levels[values.size() / 2] = 0;
                column->WriteBatch(rows, columns_[c].optional ? levels.data() : nullptr, nullptr, values.data());
                expected_[c].insert(expected_[c].end(), values.begin(), values.end());
            }
        }
        writer->Close();
        CHECK(out->Close().ok());
    }

    std::vector<Column> columns_;
    std::string path_;
    std::vector<Values> expected_;
};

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

// What became of the pages of a wave.
struct Outcome {
    bool ok = false;
    int by_gpu = 0, by_cpu = 0, by_general = 0;
};

struct Settings {
    bool gpu = true;
    size_t gpu_columns = 1000;  // the first ones
    double other_us = 0;
    int tasks = 0;         // of the caller
    int regions = 0;       // of the caller, before the last one
    std::function<void()> before_last = {};  // called between those regions and the last one
    bool whole_chunks = false;  // whose layout nobody has looked at before. The general reader knows what they hold.
    const std::vector<Values>* expected = nullptr;  // of each whole chunk, instead of the file's values
};

bool untouched(const uint8_t* at, size_t bytes) {
    return std::all_of(at, at + bytes, [](uint8_t b) { return b == kPoison; });
}

[[noreturn]] void report(const het::PageJob& job, const uint8_t* found, const uint8_t* expected, bool on_host) {
    const auto [a, b] = std::mismatch(found, found + job.bytes, expected);
    std::fprintf(stderr, "column %d, row group %d from row %lld on, decoded by the %s: byte %td is %u, not %u\n", job.column,
                 job.row_group, static_cast<long long>(job.first), on_host ? "CPU" : "GPU", a - found, *a, *b);
    if (const char* const path = std::getenv("MA_TEST_BAD_PAGE")) {
        std::vector<uint8_t> stored(job.stored);
        CHECK(job.file->pread_exact(job.offset, stored.data(), stored.size()));
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(stored.data()), std::streamsize(stored.size()));
    }
    std::abort();
}

Outcome decode(ma_context* context, const File& file, const Settings& settings) {
    const MappedParquet& mp = file.reader;
    const size_t bytes = size_t(mp.num_rows()) * 8, columns = file.columns().size();
    std::vector<std::vector<uint8_t>> host(columns, std::vector<uint8_t>(bytes, kPoison));
    std::vector<BufferPtr> device;
    std::vector<MTL::Buffer*> resources;
    std::vector<het::PageJob> jobs;
    het::JobList list;
    for (size_t c = 0; c < columns; ++c) {
        uint64_t address = 0;
        device.emplace_back();
        if (settings.gpu && c < settings.gpu_columns) {
            device.back() = gpu::scratch(context, std::max<size_t>(bytes, 16), Fill::unfilled);
            std::memset(mutable_data(device.back().get()), kPoison, bytes);
            address = gpu::address(device.back().get(), context);
            resources.push_back(gpu::resource(device.back().get(), context));
        }
        if (!settings.whole_chunks) CHECK(list.add(mp, int(c), {8, host[c].data(), address}));
        else
            for (int rg = 0; rg < mp.stored_groups(); ++rg)
                jobs.push_back(het::page_job(mp, rg, int(c), 8, host[c].data(), address));
    }
    if (!settings.whole_chunks) jobs = list.build();
    std::atomic<int> general{0};
    Outcome out;
    std::vector<uint32_t> work(100000, 7);
    std::vector<std::atomic<int>> seen(size_t(settings.tasks) + 1);
    {
        const auto copy = jobs;
        het::DecodeWave wave(context, std::move(jobs), resources, settings.other_us, [&](const het::PageJob& job, fast::RowGroupPages& pages) {
            if (settings.expected) return false;
            ++general;
            auto* const out = reinterpret_cast<int64_t*>(job.host);
            if (!settings.whole_chunks) return ma::parquet_scan::tpch::read_rg_i64(mp, job.range(), job.column, out, pages);
            std::memcpy(out, file.values(job.range(), job.column), size_t(job.rows) * 8);
            return true;
        });
        for (int r = 0; r < settings.regions; ++r) wave.zero(work.data(), work.size() * 4);
        if (settings.before_last) settings.before_last();
        std::atomic<int> next{0};
        wave.run(settings.tasks ? 4 : 0, [&](unsigned) {
            for (int task; (task = wave.next(next, settings.tasks)) < settings.tasks;) ++seen[size_t(task)];
        });
        out.ok = wave.finish();
        jobs = copy;
    }
    for (int task = 0; task < settings.tasks; ++task) CHECK(seen[size_t(task)] == 1);
    for (const uint32_t w : work) CHECK(w == (settings.regions ? 0u : 7u));
    out.by_general = general;
    if (!out.ok) return out;
    for (size_t j = 0; j < jobs.size(); ++j) {
        const het::PageJob& job = jobs[j];
        const size_t size = size_t(job.rows) * 8, place = size_t(mp.first_row(job.range())) * 8;
        const void* const expected = settings.expected ? static_cast<const void*>((*settings.expected)[j].data())
                                                       : file.values(job.range(), job.column);
        if (std::memcmp(job.host, expected, size) == 0) {
            ++out.by_cpu;  // the general reader's pages, too
            continue;
        }
        // Whoever did not decode the page has not written to it.
        const bool on_host = !untouched(job.host, size);
        CHECK(on_host || job.gpu);
        const uint8_t* const found = on_host ? job.host : mutable_data(device[size_t(job.column)].get()) + place;
        if (std::memcmp(found, expected, size)) report(job, found, static_cast<const uint8_t*>(expected), on_host);
        ++out.by_gpu;
    }
    out.by_cpu -= out.by_general;
    if (std::getenv("MA_TEST_VERBOSE"))
        std::printf("%zu pages: %d by the GPU, %d by the CPU, %d by the general reader\n", jobs.size(), out.by_gpu, out.by_cpu, out.by_general);
    return out;
}

std::vector<Column> all_kinds(bool optional = false) {
    std::vector<Column> out;
    for (const Kind kind : kKinds) out.push_back({kind, optional});
    return out;
}

// All kinds of data and page sizes, decoded by either side or both.
void every_kind_of_page(ma_context* context) {
    for (const bool optional : {false, true}) {
        // Levels of 8192 rows and more take eight bytes, which is what the kernels can skip.
        std::vector<int64_t> groups(45, 16384);
        groups[3] = 8192, groups[7] = 16383, groups[11] = 65536, groups[20] = 122880, groups[44] = 9001;
        const File file(all_kinds(optional), groups);
        const int pages = int(groups.size() * file.columns().size());
        Outcome out = decode(context, file, {.gpu = false});
        CHECK(out.ok && out.by_cpu == pages);
        out = decode(context, file, {.other_us = kBusy, .tasks = 500});
        CHECK(out.ok && out.by_general == 0 && out.by_gpu + out.by_cpu == pages);
        CHECK(out.by_gpu == pages);
        for (const int regions : {0, 1, 3}) {
            out = decode(context, file, {.other_us = kBusy, .regions = regions});
            CHECK(out.ok && out.by_gpu == pages);
        }
        // Both sides at once. The scheduler decides how they share the pages, unless some are not for the GPU.
        for (double other_us = 0; other_us < 16000; other_us += 1000) {
            out = decode(context, file, {.other_us = other_us, .tasks = 100, .regions = int(other_us / 1000) % 3});
            CHECK(out.ok && out.by_general == 0 && out.by_gpu + out.by_cpu == pages);
        }
        for (size_t columns = 1; columns < file.columns().size(); ++columns) {
            out = decode(context, file, {.gpu_columns = columns, .other_us = kBusy, .tasks = 100});
            CHECK(out.ok && out.by_general == 0 && out.by_gpu + out.by_cpu == pages);
            CHECK(out.by_gpu > 0 && out.by_gpu <= int(columns * groups.size()));
        }
    }
}

// One kind of page at a time, so that all blocks of a batch use the same features. The GPU takes all
// pages, and nobody but finish() is there to notice.
void one_kind_at_a_time(ma_context* context) {
    for (const Kind kind : kKinds) {
        const File file({{kind}}, std::vector<int64_t>(40, 65536));
        const Outcome out = decode(context, file, {.other_us = kBusy});
        CHECK(out.ok && out.by_gpu == 40);
    }
}

// Small and odd row counts, whose levels have other lengths or whose pages are only one block.
void small_pages(ma_context* context) {
    for (const bool optional : {false, true}) {
        std::vector<int64_t> groups;
        for (int i = 0; i < 60; ++i) groups.push_back(1 + i * i * 3);
        const File file({{Kind::random, optional}, {Kind::sorted, optional}}, groups);
        for (const double other_us : {0.0, kBusy}) {
            const Outcome out = decode(context, file, {.other_us = other_us});
            CHECK(out.ok && out.by_general == 0 && out.by_gpu + out.by_cpu == 120);
        }
    }
}

// Chunks that turn out not to be one plain page without nulls go to the general reader, whoever took them first.
void other_layouts(ma_context* context) {
    const std::vector<int64_t> groups(40, 16384);
    for (const double other_us : {0.0, kBusy}) {
        const Settings settings{.other_us = other_us, .whole_chunks = true};
        Outcome out = decode(context, File({{Kind::random, true, true}, {Kind::random, true}}, groups), settings);
        CHECK(out.ok && out.by_general == 40 && out.by_gpu + out.by_cpu == 40);
        out = decode(context, File({{Kind::sparse, false, false, true}, {Kind::random}}, groups), settings);
        CHECK(out.ok && out.by_general == 40 && out.by_gpu + out.by_cpu == 40);
        out = decode(context, File({{Kind::random}}, groups, {.bytes = 10000}), settings);
        CHECK(out.ok && out.by_general == 40);
        // The first chunk of a column stands for all others, but here only that one has a single page.
        out = decode(context, File({{Kind::random}, {Kind::price, true}}, {100, 30000, 50, 20000, 65536}, {.bytes = 90000}),
                     {.other_us = other_us});
        CHECK(out.ok && out.by_general == 2 * 3 && out.by_gpu + out.by_cpu == 2 * 2);
    }
}

// Chunks of several pages. The general reader gets those that are coded with a dictionary, and those of version 2 that
// did not become smaller and are therefore not compressed. Of the others, the GPU decodes all but the ones that are so
// small that their definition levels have another size than the kernels can skip.
void several_pages(ma_context* context) {
    for (const int layout : {0, 1, 2, 3, 4, 5, 6, 7}) {
        const bool optional = layout & 1, version2 = layout & 2, dictionary = layout & 4;
        std::vector<Column> columns = all_kinds(optional);
        for (Column& column : columns) column.dictionary = dictionary;
        File file(columns, {70000, 5, 0, 140000, 1, 9999, 65536},
                  {.bytes = 100000, .version2 = version2, .dictionary_bytes = 30000});
        // The jobs do not depend on how the row groups are shown to the plans.
        if (version2) fast::share_pages(file.reader, 30000, 7000);
        int plain = 0, for_gpu = 0, others = 0;
        for (int rg = 0; rg < file.reader.stored_groups(); ++rg)
            for (int c = 0; file.reader.stored_group(rg).num_rows && c < int(columns.size()); ++c) {
                const auto& chunk = file.reader.shared_pages()->chunk(file.reader, rg, c);
                CHECK(chunk.good);
                for (const fast::PagePlace& page : chunk.layout.data) {
                    const bool is_plain = page.header.encoding == fast::ENC_PLAIN && page.header.compressed;
                    plain += is_plain;
                    others += !is_plain;
                    for_gpu += is_plain && (!optional || version2 || page.header.num_values >= 8192);
                }
            }
        CHECK(for_gpu > 60 && bool(others) == (dictionary || version2));
        Outcome out = decode(context, file, {.gpu = false});
        CHECK(out.ok && out.by_cpu == plain && bool(out.by_general) == bool(others));
        out = decode(context, file, {.other_us = kBusy, .tasks = 100});
        CHECK(out.ok && out.by_gpu == for_gpu && out.by_cpu == plain - for_gpu);
        for (double other_us = 0; other_us < 6000; other_us += 1000) {
            out = decode(context, file, {.other_us = other_us, .regions = int(other_us / 1000) % 3});
            CHECK(out.ok && out.by_gpu <= for_gpu && out.by_gpu + out.by_cpu == plain);
        }
    }
}

// Lanes share the pages for the general reader. One lane alone finds most of them, because it takes no
// time to see what they are, and here the first one to read a page waits for all others. If it is known from the
// start that they are for the general reader, a lane has two of them under way.
void general_pages_are_shared(ma_context* context) {
    for (const bool nulls : {false, true}) {
        const int others = nulls ? 199 : 198;
        const File file({{Kind::sparse, nulls, nulls, !nulls}}, std::vector<int64_t>(200, 4096));
        std::vector<het::PageJob> jobs;
        std::vector<int64_t> values(size_t(file.reader.num_rows()));
        for (int rg = 0; rg < 200; ++rg) jobs.push_back(het::page_job(file.reader, rg, 0, 8, reinterpret_cast<uint8_t*>(values.data()), 0));
        std::mutex mutex;
        std::condition_variable changed;
        int begun = 0, done = 0;
        bool in_time = false;
        het::DecodeWave wave(context, std::move(jobs), {}, 0, [&](const het::PageJob&, fast::RowGroupPages&) {
            std::unique_lock lock(mutex);
            if (!begun++) in_time = changed.wait_for(lock, std::chrono::seconds(20), [&] { return done >= others; });
            ++done;
            changed.notify_all();
            return true;
        });
        CHECK(wave.finish());
        CHECK(done == 200 && in_time);
    }
}

// Without enough memory for the GPU's part, the CPU decodes the pages, whatever is missing.
void little_memory() {
    const File file({{Kind::random}, {Kind::sorted}}, std::vector<int64_t>(40, 16384));
    const uint64_t outputs = 2 * 40 * 16384 * 8;
    int without = 0, with = 0;
    for (uint64_t extra = 1 << 20; extra < 64 << 20; extra += extra / 3) {
        ma_context* const context = make_context(outputs + extra);
        const Outcome out = decode(context, file, {.other_us = kBusy});
        CHECK(out.ok && out.by_gpu + out.by_cpu == 80);
        ++(out.by_gpu ? with : without);
        ma_context_release(context);
    }
    CHECK(with && without);
}

// A wave that found no memory for a batch leaves its pages to the CPU, even if there is memory later.
void memory_comes_back() {
    const File file({{Kind::random}}, std::vector<int64_t>(40, 16384));
    const uint64_t outputs = 40 * 16384 * 8, limit = 64 << 20;
    ma_context* const context = make_context(limit);
    BufferPtr other = gpu::scratch(context, limit - outputs - (1 << 20), Fill::unfilled);
    alarm(60);  // instead of waiting forever for pages that nobody decodes
    const Outcome out = decode(context, file, {.other_us = kBusy, .regions = 1, .before_last = [&] { other.reset(); }});
    alarm(0);
    CHECK(out.ok && out.by_cpu == 40);
    ma_context_release(context);
}

// Flips bits in the stored pages. A page then decodes to what libzstd makes of it, or not at all.
//
// The GPU only gets such pages on request, because a kernel that never ends takes the whole Mac down with it.
// zstd_kernels_test runs the kernels on the CPU with damaged pages; try that first after a change to them.
void damaged_pages(ma_context* context, int rounds, bool on_gpu) {
    std::mt19937 random(5);
    const File good({{Kind::random}, {Kind::price}, {Kind::sorted}, {Kind::periodic}}, std::vector<int64_t>(36, 16384));
    std::ifstream in(good.path(), std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(in)), {});
    const int pages = 4 * 36;
    int refused = 0, changed = 0, by_gpu = 0;
    for (int round = 0; round < rounds; ++round) {
        // Several pages in some rounds, one in others.
        std::vector<char> damaged = bytes;
        std::vector<int> hit;
        for (int k = round % 3 ? 1 : 6; k; --k) hit.push_back(int(random() % uint32_t(pages)));
        for (const int page : hit) {
            const auto& chunk = good.reader.row_group(page % 36).columns[page / 36];
            for (uint32_t flips = 1 + random() % 2; flips; --flips) {
                // Mostly near the start, where the headers and tables are.
                const uint64_t size = uint64_t(chunk.total_compressed_size), at = random() % 2 ? random() % size : random() % 400;
                damaged[size_t(chunk.data_page_offset) + size_t(at)] ^= char(1u << random() % 8);
            }
        }
        const File file(good.columns(), {8});  // only for its name
        std::ofstream(file.path(), std::ios::binary | std::ios::trunc).write(damaged.data(), std::streamsize(damaged.size()));
        File& target = const_cast<File&>(file);
        CHECK(target.reader.open_file(file.path().c_str()));

        bool all = true;
        std::vector<Values> expected;
        for (int page = 0; page < pages; ++page) {
            expected.emplace_back(16384);
            Values& out = expected.back();
            het::PageJob job = het::page_job(file.reader, page % 36, page / 36, 8, reinterpret_cast<uint8_t*>(out.data()), 0);
            job.host = reinterpret_cast<uint8_t*>(out.data());  // without the other row groups
            std::vector<uint8_t> stored, raw;
            if (!het::decode_page(job, stored, raw)) all = false;
            else if (std::memcmp(out.data(), good.values(job.range(), page / 36), 16384 * 8)) ++changed;
        }
        for (const bool gpu : {false, true}) {
            if (gpu && !on_gpu) continue;
            const Outcome out = decode(context, file, {.gpu = gpu, .other_us = gpu ? kBusy : 0, .whole_chunks = true, .expected = &expected});
            CHECK(out.ok == all);
            by_gpu += out.by_gpu;
        }
        refused += !all;
    }
    CHECK(refused && changed && bool(by_gpu) == on_gpu);
}
} // namespace

int main(int argc, char** argv) {
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 60;
    const bool damaged_on_gpu = argc > 2 && std::strcmp(argv[2], "--damaged-on-gpu") == 0;
    ma_context* const context = make_context();
    every_kind_of_page(context);
    one_kind_at_a_time(context);
    small_pages(context);
    other_layouts(context);
    several_pages(context);
    general_pages_are_shared(context);
    little_memory();
    memory_comes_back();
    damaged_pages(context, rounds, damaged_on_gpu);
    ma_context_release(context);
    std::puts("decode wave: ok");
}
