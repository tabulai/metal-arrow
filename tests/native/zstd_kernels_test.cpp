// The GPU's Zstd kernels, run on the CPU with pages that a GPU must never see.
//
//     ma_zstd_kernels_test [library with libzstd's compressor] [rounds] [first round]
//
// The pages go through the code that prepares them for the GPU, DecodeWave (src/parquet/zstd_het.hpp) and TextPages
// (src/parquet/zstd_text.hpp). Below it, runtime_on_cpu.hpp takes the place of the library's runtime and runs the
// kernels with metal_on_cpu.hpp. That stops the program if a loop takes more rounds than it should, if the threads
// of a SIMD group part ways, or, with the address sanitizer, if one touches memory that it was not given.
//
// Every page that the GPU's side accepts must have the bytes that libzstd makes of it. Damaged pages may be refused at
// any point. Valid ones may not, unless they exceed a limit that the code states.
//
// Everything follows from the number of the round, except how lanes meet that run at the same time. With
// MA_TEST_BAD_PAGE=path, a page that fails is written to that file. MA_TEST_VERBOSE=1 lists the special pages and the
// loops of the kernels.
#define NS_PRIVATE_IMPLEMENTATION
#define MA_ENABLE_METAL 1
#include "runtime_on_cpu.hpp"

#include "../../src/parquet/zstd_het.hpp"
#include "../../src/parquet/zstd_text.hpp"
#include "zstd_sequence_frames.hpp"

#define ZSTD_STATIC_LINKING_ONLY
#include "zstd.h"

#include <dlfcn.h>
#include <signal.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace sequence_frames;
namespace het = ma::parquet_scan::het;
namespace fast = ma::parquet_scan::fast;

#ifdef MA_RUNTIME_ON_CPU_TSAN
constexpr bool kOnlyLanes = true;  // everything else has one thread and would take minutes with this sanitizer
#else
constexpr bool kOnlyLanes = false;
#endif

void hung(int) {
    const char text[] = "no end: ";
    (void)!write(2, text, sizeof(text) - 1);
    (void)!write(2, current, std::strlen(current));
    _exit(1);
}

// Names what comes next. If it takes too long, the code around the kernels does not come to an end.
void begin(const std::string& name) {
    std::snprintf(current, sizeof(current), "%s", name.c_str());
    alarm(100);
}

// What libzstd makes of a frame, if it is valid and has this size.
std::optional<Bytes> reference(const uint8_t* frame, size_t stored, size_t size) {
    Bytes out(size + 1);
    if (ZSTD_decompress(out.data(), size, frame, stored) != size) return std::nullopt;
    out.resize(size);
    return out;
}

// ---- Pages

// Numbers and the heads of fields in Thrift's compact protocol. `step` is the distance to the field before.
void varint(Bytes& to, uint64_t v) {
    for (; v >= 128; v >>= 7) to.push_back(uint8_t(v) | 128);
    to.push_back(uint8_t(v));
}
void field(Bytes& to, int step, uint8_t type) { to.push_back(uint8_t(step << 4 | type)); }
void number(Bytes& to, int step, uint8_t type, int64_t v) {
    field(to, step, type);
    varint(to, uint64_t(v) << 1 ^ uint64_t(v >> 63));
}
constexpr uint8_t kI32 = 5, kI64 = 6, kBinary = 8, kList = 9, kStruct = 12;

// A chunk that is one page.
struct Page {
    std::string name;
    Bytes stored;              // the page header and the frame
    uint32_t bytes = 0;        // of the values, as the footer has it
    int64_t rows = 0;
    bool optional = false;     // there are definition levels in front of the values
    bool required = false;     // the GPU has to decode it as a page of values
    bool text_required = false;  // and its sequences as a page of strings
    bool too_large = false;    // to rebuild it on the GPU
};

Bytes page_header(size_t raw, size_t stored, int64_t rows) {
    Bytes out;
    number(out, 1, kI32, 0);  // a data page
    number(out, 1, kI32, int64_t(raw));
    number(out, 1, kI32, int64_t(stored));
    field(out, 2, kStruct);
    number(out, 1, kI32, rows);
    number(out, 1, kI32, 0);  // plain values
    number(out, 1, kI32, 3);  // run lengths for both kinds of levels
    number(out, 1, kI32, 3);
    append(out, {0, 0});
    return out;
}

// The definition levels of a page without null values.
Bytes all_defined(int64_t rows) {
    Bytes run;
    varint(run, uint64_t(rows) * 2);
    run.push_back(1);
    Bytes out;
    append(out, run.size(), 4);
    append(out, run);
    return out;
}

Page make_page(std::string name, const Bytes& frame, size_t raw, int64_t rows, bool optional) {
    Page p;
    p.name = std::move(name);
    p.stored = page_header(raw, frame.size(), rows);
    append(p.stored, frame);
    p.optional = optional;
    p.bytes = uint32_t(raw - std::min<size_t>(raw, optional ? 8 : 0));
    p.rows = rows;
    return p;
}

// What a page holds according to libzstd, if all is well with it.
std::optional<Bytes> text_of(const Page& page) {
    fast::PageHeader head;
    const Bytes& s = page.stored;
    if (!fast::parse_page_header(s.data(), s.size(), head) || head.hdr_len + size_t(head.compressed_size) != s.size() ||
        head.type != fast::PAGE_DATA_V1 || head.encoding != fast::ENC_PLAIN || head.num_values != page.rows ||
        (page.optional && head.def_level_encoding != fast::ENC_RLE)) return std::nullopt;
    return reference(s.data() + head.hdr_len, size_t(head.compressed_size), size_t(head.uncompressed_size));
}
// And its values, if all of them are there.
std::optional<Bytes> values_of(const Page& page) {
    auto out = text_of(page);
    if (!out || out->size() < page.bytes) return std::nullopt;
    const size_t strip = out->size() - page.bytes;
    if (page.optional ? fast::check_v1_all_defined(out->data(), out->size(), page.rows) != strip : strip != 0) return std::nullopt;
    out->erase(out->begin(), out->begin() + ptrdiff_t(strip));
    return out;
}

// A file with these pages, each in a row group of its own.
class File {
public:
    explicit File(const std::vector<Page>& pages) {
        Bytes all = {'P', 'A', 'R', '1'}, groups;
        int64_t rows = 0;
        for (const Page& p : pages) {
            offsets.push_back(all.size());
            append(all, p.stored);
            rows += p.rows;
            field(groups, 1, kList);
            groups.push_back(1 << 4 | kStruct);
            field(groups, 3, kStruct);
            number(groups, 4, kI32, 6);  // Zstd
            number(groups, 3, kI64, int64_t(p.stored.size()));
            number(groups, 2, kI64, int64_t(offsets.back()));
            append(groups, {0, 0});
            number(groups, 2, kI64, p.rows);
            groups.push_back(0);
        }
        const size_t footer = all.size();
        number(all, 1, kI32, 1);
        field(all, 1, kList);
        all.push_back(2 << 4 | kStruct);
        number(all, 5, kI32, 1);     // the root, with one column
        all.push_back(0);
        number(all, 1, kI32, 6);     // which has strings
        number(all, 2, kI32, !pages.empty() && pages[0].optional);
        field(all, 1, kBinary);
        append(all, {1, 'c', 0});
        number(all, 1, kI64, rows);
        field(all, 1, kList);
        all.push_back(0xf << 4 | kStruct);
        varint(all, pages.size());
        append(all, groups);
        all.push_back(0);
        append(all, all.size() - footer, 4);
        append(all, {'P', 'A', 'R', '1'});

        char name[] = "/tmp/ma-zstd-kernels-XXXXXX";
        const int fd = mkstemp(name);
        CHECK(fd >= 0 && write(fd, all.data(), all.size()) == ssize_t(all.size()));
        close(fd);
        CHECK(reader.open_file(name));
        fast::share_pages(reader, INT64_MAX, 1);
        unlink(name);
    }
    fast::MappedParquet reader;
    std::vector<uint64_t> offsets;
};

// ---- Decoding

struct Counts {
    struct Pages {
        uint64_t all = 0, accepted = 0, invalid = 0;
        uint64_t batches = 0, full = 0;  // that got to the GPU, and waves that needed more room than there was
    } values, texts;
} counts;

// Compares what was decoded with the right bytes. A page without these must not get here.
void compare(const std::optional<Bytes>& right, const uint8_t* found, const Page& page) {
    if (right && std::equal(right->begin(), right->end(), found)) return;
    if (right) {
        const size_t at = size_t(std::mismatch(right->begin(), right->end(), found).second - found);
        std::fprintf(stderr, "%s: byte %zu of %zu is %u, not %u\n", current, at, right->size(), found[at], (*right)[at]);
    } else {
        std::fprintf(stderr, "%s: accepted, but invalid\n", current);
    }
    // To look at the page.
    if (const char* const path = std::getenv("MA_TEST_BAD_PAGE"))
        if (std::FILE* const file = std::fopen(path, "wb")) {
            std::fwrite(page.stored.data(), 1, page.stored.size(), file);
            std::fclose(file);
        }
    std::abort();
}

struct Setup {
    int most_polls = 0;          // see ma_context
    int allocations = INT_MAX;   // before memory runs out
    int failing = -1;            // the batch whose command fails
    int tasks = 0;               // of the caller, which the wave has to share the lanes with
    double latency = 0;          // that TextPages expects of the GPU, in microseconds
    unsigned lanes = 1;          // that read the pages of TextPages
};

// Counts who had each page.
struct Follower : het::PageFollower {
    std::vector<int> by_gpu, by_cpu;
    explicit Follower(size_t pages) : by_gpu(pages), by_cpu(pages) {}
    void submitted(std::vector<const het::PageJob*> jobs, std::shared_ptr<ma::detail::gpu::Fence>) override {
        for (const het::PageJob* const job : jobs) ++by_gpu[size_t(job->row_group)];
    }
    void decoded(unsigned, const het::PageJob& job) override { ++by_cpu[size_t(job.row_group)]; }
};

// Entries in the arrays that the pages of a batch share: see DecodeWave::open_batch() for what each page adds to the
// room, and DecodeWave::describe() for what it takes.
struct Room {
    uint64_t blocks = 0, tables = 0, literals = 0;
    void add(const Room& r) { blocks += r.blocks; tables += r.tables; literals += r.literals; }
    bool holds(const Room& r) const { return r.blocks <= blocks && r.tables <= tables && r.literals <= literals; }
};
Room brought_by(const Page& p) {
    const uint64_t n = p.bytes / (128 << 10) + 2;
    return {2 * n, n, std::min<uint64_t>(p.bytes, p.stored.size() + (16 << 10))};
}
Room needed_by(const Page& p) {
    fast::PageHeader head;
    entropy::BlockReader reader;
    entropy::BlockReader::Block block;
    if (!fast::parse_page_header(p.stored.data(), p.stored.size(), head) || head.hdr_len + size_t(head.compressed_size) != p.stored.size() ||
        !reader.open(p.stored.data() + head.hdr_len, size_t(head.compressed_size), uint64_t(head.uncompressed_size))) return {};
    Room out;
    do {
        if (!reader.next(block)) return {};
        const bool repeats = block.type == 1 || (block.type == 2 && block.literal_type == 1);
        out.add({1, block.sequences != 0, repeats ? 16u : block.literal_type ? (block.size + 7) & ~7u : 0u});
    } while (!reader.last);
    return out;
}

// Whether the error of a failed command gets out.
template <class Work>
bool fails(Work&& work) {
    try {
        work();
    } catch (const ma::detail::Error& error) {
        CHECK(error.status == MA_EBACKEND);
        return true;
    }
    return false;
}

// Decodes the pages as fixed-width values, in one wave.
void decode_values(const std::vector<Page>& pages, const Setup& setup) {
    const std::string name = current;
    const File file(pages);
    ma_context context(rng());
    context.most_polls = setup.most_polls;
    context.allocations_left = setup.allocations;
    context.failing = setup.failing;
    lane_order.seed(rng());
    std::vector<GuardedBytes> host, device;
    std::vector<MTL::Buffer*> outputs;
    std::vector<het::PageJob> jobs;
    host.reserve(pages.size());
    device.reserve(pages.size());
    for (size_t i = 0; i < pages.size(); ++i) {
        const Page& p = pages[i];
        // The CPU and the GPU get different places, to see who has written what. The values of a page follow those of
        // the page before, so that four-byte values may start at any multiple of four. After the last page comes the
        // padding of the buffer.
        host.emplace_back(p.bytes, 0, 8, context.random);
        device.emplace_back(p.bytes, 64, one_in(2) ? 4 : 8, context.random);
        outputs.push_back(reinterpret_cast<MTL::Buffer*>(&device.back()));
        het::PageJob job;
        job.file = &file.reader;
        job.offset = file.offsets[i];
        job.stored = uint32_t(p.stored.size());
        job.bytes = p.bytes;
        job.rows = p.rows;
        job.host = host.back().data();
        job.gpu = reinterpret_cast<uint64_t>(device.back().data());
        job.optional = p.optional;
        job.row_group = int(i);
        jobs.push_back(job);
    }
    Follower follower(pages.size());
    std::vector<int> given_up(pages.size());
    bool failed;
    {
        // The caller claims to have so much work of its own that the GPU gets all pages.
        het::DecodeWave wave(&context, std::move(jobs), outputs, 1e9, [&](const het::PageJob& job, fast::RowGroupPages&) {
            ++given_up[size_t(job.row_group)];
            return true;
        });
        wave.set_follower(follower);
        std::atomic<int> next{0};
        failed = fails([&] {
            wave.run(setup.tasks ? 1 : 0, [&](unsigned) {
                while (wave.next(next, setup.tasks) < setup.tasks) std::this_thread::sleep_for(std::chrono::microseconds(400));
            });
            CHECK(wave.finish());
        });
    }
    CHECK(!context.live);
    counts.values.batches += uint64_t(context.batches);
    CHECK(failed == (setup.failing >= 0 && setup.failing < context.batches));
    if (failed) return;
    // One batch takes all pages here, unless there are very many.
    Room room, need;
    for (const Page& p : pages) if (!p.too_large) room.add(brought_by(p)), need.add(needed_by(p));
    const bool all_fit = setup.allocations == INT_MAX && pages.size() <= 400 && room.holds(need);
    counts.values.full += !all_fit;
    for (size_t i = 0; i < pages.size(); ++i) {
        const Page& p = pages[i];
        begin(name + ", values of " + p.name);
        CHECK(host[i].intact() && device[i].intact());
        CHECK(follower.by_gpu[i] <= 1 && follower.by_cpu[i] <= 1 && follower.by_gpu[i] + follower.by_cpu[i] >= 1);
        if (!follower.by_gpu[i]) CHECK(device[i].untouched());
        CHECK(!p.too_large || !follower.by_gpu[i]);
        // The CPU gets the pages that the GPU's side refuses.
        const bool accepted = !follower.by_cpu[i];
        const std::optional<Bytes> values = values_of(p);
        if (accepted) compare(values, device[i].data(), p);
        else if (!given_up[i]) compare(values, host[i].data(), p);
        CHECK(!accepted || host[i].untouched());
        CHECK(accepted || !p.required || !all_fit);
        ++counts.values.all;
        counts.values.accepted += accepted;
        counts.values.invalid += !values;
    }
    begin(name);
}

// Decodes the pages as strings.
void decode_texts(const std::vector<Page>& pages, const Setup& setup) {
    const std::string name = current;
    const File file(pages);
    ma_context context(rng());
    context.most_polls = setup.most_polls;
    context.allocations_left = setup.allocations;
    context.failing = setup.failing;
    std::vector<int> by_gpu(pages.size()), by_cpu(pages.size());
    std::atomic<bool> wrong = false;
    bool failed;
    {
        het::TextPages texts(&context, file.reader, 0, setup.latency);
        const auto read_decoded = [&](const fast::RowRange& rows, het::TextPages::Text& text) {
            const int page = rows.group;
            while (text.next()) {}
            if (!text.complete()) return false;
            const Page& p = pages[size_t(page)];
            if (setup.lanes == 1) begin(name + ", text of " + p.name);
            const std::optional<Bytes> right = text_of(p);
            CHECK(!right || right->size() == text.size());
            if (setup.failing < 0) compare(right, text.data(), p);
            else if (!right || !std::equal(right->begin(), right->end(), text.data())) wrong = true;
            ++by_gpu[size_t(page)];
            if (setup.lanes == 1) begin(name);
            return true;
        };
        failed = fails([&] {
            ma::detail::parallel::run_lanes(setup.lanes, [&](unsigned) {
                texts.prepare();
                texts.run(read_decoded, [&](const fast::RowRange& rows) {
                    ++by_cpu[size_t(rows.group)];
                    // Otherwise the lanes would have read these small pages before the first batch is decoded.
                    if (setup.lanes > 1) std::this_thread::sleep_for(std::chrono::microseconds(150));
                });
            });
        });
    }
    CHECK(!context.live);
    counts.texts.batches += uint64_t(context.batches);
    // After a failed command lanes may see wrong bytes, but then the error has to follow. There is none if they have
    // read all pages of the batch on their own, which they do not if the GPU is done at once.
    const bool one_failed = setup.failing >= 0 && setup.failing < context.batches;
    CHECK(failed ? one_failed : !wrong);
    CHECK(failed || !one_failed || setup.most_polls || setup.lanes > 1);
    if (failed) return;
    // Lanes do not wait long for the GPU, so they only leave it all pages if it is done at once.
    const bool all_fit = setup.allocations == INT_MAX && !setup.most_polls && !setup.latency && setup.lanes == 1;
    for (size_t i = 0; i < pages.size(); ++i) {
        begin(name + ", text of " + pages[i].name);
        CHECK(by_gpu[i] + by_cpu[i] == 1);
        CHECK(by_gpu[i] || !pages[i].text_required || !all_fit);
        ++counts.texts.all;
        counts.texts.accepted += uint64_t(by_gpu[i]);
        counts.texts.invalid += !text_of(pages[i]);
    }
    begin(name);
}

// ---- Making pages

// The blocks of a page, before they are written as a frame.
struct Made {
    std::vector<Block> blocks;
    int64_t rows = 1;
    bool optional = false;

    size_t size() const {
        size_t n = 0;
        for (const Block& b : blocks) n += b.size();
        return n;
    }
};

// The limits of stage 2 and of the records of stage 1. A block must not hold more than `largest` bytes. libzstd does
// not always check that.
constexpr size_t kLargest = 128 << 10;
bool within_limits(const Made& m, size_t largest = kLargest) {
    for (const Block& b : m.blocks) {
        if (b.size() > largest) return false;
        for (const Sequence& s : b.sequences) if (s.value >= 1 << 20) return false;
    }
    return true;
}
// The limits of TextPages::describe() and of a record of ma_zstd_text_sequences.
bool within_text_limits(const Made& m, const Page& page, size_t largest = kLargest) {
    size_t with_sequences = 0;
    for (const Block& b : m.blocks) {
        if (b.size() > largest) return false;
        size_t longs = 0;
        for (const Sequence& s : b.sequences) {
            if (s.value >> MA_TEXT_VALUE_BITS) return false;
            longs += s.literals > MA_TEXT_MAX_LITERALS || s.match > MA_TEXT_MAX_MATCH;
        }
        if (longs > b.sequences.size() / 32 + 16) return false;
        with_sequences += !b.sequences.empty();
    }
    return with_sequences <= page.stored.size() / (8 << 10) + 4;
}

Page write_page(const Made& m, std::string name) {
    Page p = make_page(std::move(name), Writer().write(m.blocks, m.size()).bytes, m.size(), m.rows, m.optional);
    CHECK(values_of(p));  // or the writer is wrong
    p.required = within_limits(m);
    p.text_required = within_text_limits(m, p);
    return p;
}

// Levels take the eight bytes that the kernels can leave out if there are 8,192 rows or more, but less than 2^20.
int64_t some_rows(bool optional) {
    return optional ? int64_t(8192 + pick(one_in(2) ? 10 : (1 << 20) - 8192)) : int64_t(1 + pick(100000));
}
Made random_blocks(bool optional, size_t most_blocks) {
    Made m;
    m.optional = optional;
    m.rows = some_rows(optional);
    const Bytes levels = optional ? all_defined(m.rows) : Bytes();
    size_t size;  // a few bytes, close to a multiple of a window of 1 KiB, or several windows
    switch (pick(8)) {
    case 0: size = pick(20); break;
    case 1: size = 1024 * (1 + pick(3)) + pick(17) - 8; break;
    case 2: case 3: size = pick(1200); break;
    case 4: size = pick(20000); break;
    default: size = pick(5000); break;
    }
    m.blocks = Composer().compose(size + levels.size(), levels, most_blocks);
    return m;
}

// Frames of libzstd's compressor, looked up in a library that exports it. They bring Huffman codes.
class Compressor {
    decltype(&ZSTD_createCCtx) create_ = nullptr;
    decltype(&ZSTD_CCtx_reset) reset_ = nullptr;
    decltype(&ZSTD_CCtx_setParameter) set_ = nullptr;
    decltype(&ZSTD_compress2) compress_ = nullptr;
    ZSTD_CCtx* context_ = nullptr;

public:
    bool open(const char* path) {
        void* const library = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : nullptr;
        if (!library) return false;
        auto find = [&](auto& function, const char* name) {
            function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(dlsym(library, name));
        };
        find(create_, "ZSTD_createCCtx");
        find(reset_, "ZSTD_CCtx_reset");
        find(set_, "ZSTD_CCtx_setParameter");
        find(compress_, "ZSTD_compress2");
        if (!create_ || !reset_ || !set_ || !compress_) return false;
        context_ = create_();
        return context_;
    }
    explicit operator bool() const { return context_; }

    Frame write(const Bytes& data) {
        reset_(context_, ZSTD_reset_session_and_parameters);
        set_(context_, ZSTD_c_compressionLevel, int(1 + pick(12)));
        if (one_in(3)) set_(context_, ZSTD_c_literalCompressionMode, int(ZSTD_ps_enable));
        if (one_in(3)) set_(context_, ZSTD_c_minMatch, 3);
        if (one_in(3)) set_(context_, ZSTD_c_targetCBlockSize, 1340);  // more blocks, with repeated tables
        Frame out;
        out.bytes.resize(data.size() + data.size() / 100 + 1000);
        const size_t n = compress_(context_, out.bytes.data(), out.bytes.size(), data.data(), data.size());
        CHECK(!ZSTD_isError(n));
        out.bytes.resize(n);
        entropy::BlockReader reader;
        entropy::BlockReader::Block block;
        CHECK(reader.open(out.bytes.data(), n, data.size()));
        auto mark = [&](const uint8_t* at) { out.marks.push_back(size_t(at - out.bytes.data())); };
        out.marks = {4, 5};
        do {
            mark(reader.at);
            CHECK(reader.next(block));
            mark(block.data);
            if (block.sequences) for (const uint8_t* const at : {block.rest, block.rest + 1, block.end - 1}) mark(at);
        } while (!reader.last);
        return out;
    }
} compressor;

// Values, keys, dates or words.
Bytes some_data(size_t n, const Bytes& start) {
    static const char* const words[] = {"the ", "carefully ", "final ", "deposits ", "quickly ", "regular, ", "accounts. ", "ironic "};
    Bytes out = start;
    const uint64_t kind = pick(5);
    for (uint64_t key = pick(100000); out.size() < n;) {
        switch (kind) {
        case 0: append(out, 90000 + pick(10000000), 8); break;
        case 1: append(out, key += pick(3), 8); break;
        case 2: append(out, 8000 + pick(2500), 4); break;
        case 3: append(out, key / 300, 4); ++key; break;
        default: for (const char* c = words[pick(8)]; *c; ++c) out.push_back(uint8_t(*c)); break;
        }
    }
    out.resize(n);
    return out;
}

// ---- Damage

// Changes sequences, literals or the order of blocks. The bit streams stay sound, so that the kernels get to see the
// wrong lengths and offsets. Returns the size that the page claims to have.
size_t damage_blocks(Made& m, const std::vector<Block>& others) {
    const size_t size = m.size();
    const bool offsets_only = one_in(2);  // the page keeps its size
    auto change = [&](Sequence& s) {
        switch (pick(offsets_only ? 5 : 9)) {
        case 0: case 1: s.value = uint32_t(1 + pick(3)); break;
        case 2: s.value = uint32_t(4 + pick(size + 10)); break;
        case 3: s.value = uint32_t(4 + pick(uint64_t(1) << pick(22))); break;
        case 4: s.value = uint32_t(std::max(1, int(s.value + pick(9)) - 4)); break;
        case 5: s.literals = uint32_t(pick(one_in(4) ? 70000 : 20)); break;
        case 6: s.match = uint32_t(3 + pick(one_in(4) ? 70000 : 20)); break;
        case 7: ++s.literals; break;
        default: ++s.match; break;
        }
    };
    for (uint64_t times = 1 + pick(3); times; --times) {
        const size_t k = pick(m.blocks.size());
        Block& b = m.blocks[k];
        if (!b.sequences.empty() && (offsets_only || !one_in(4))) {
            const size_t i = pick(b.sequences.size());
            const auto place = b.sequences.begin() + ptrdiff_t(i);
            switch (offsets_only ? 9 : pick(10)) {
            case 0: b.sequences.erase(place); break;
            case 1: b.sequences.insert(place, Sequence(*place)); break;
            case 2: std::swap(*place, b.sequences[pick(b.sequences.size())]); break;
            default: change(*place); break;
            }
        } else {
            const auto place = m.blocks.begin() + ptrdiff_t(k);
            const uint64_t kind = pick(6);
            if (kind == 0 && m.blocks.size() > 1) m.blocks.erase(place);
            else if (kind == 1) m.blocks.insert(place, Block(others[pick(others.size())]));
            else if (kind == 2) b = Block(others[pick(others.size())]);
            else if (kind == 3) std::swap(b, m.blocks[pick(m.blocks.size())]);
            else if (b.type != Block::repeated) b.literals.resize(kind == 4 ? pick(b.literals.size() + 1) : b.literals.size() + 1 + pick(20));
        }
    }
    return one_in(2) ? size : m.size();
}

// Changes bytes of a frame, mostly in headers, table descriptions and at the end of the bit streams.
void damage_frame(Frame& f, const Bytes& other) {
    Bytes& b = f.bytes;
    for (uint64_t times = 1 + pick(2); times && !b.empty(); --times) {
        const size_t at = std::min<size_t>(b.size() - 1, one_in(4) ? pick(b.size()) : f.marks[pick(f.marks.size())] + pick(4));
        const auto place = b.begin() + ptrdiff_t(at);
        const size_t n = std::min<size_t>(1 + pick(one_in(4) ? 40 : 3), b.size() - at);
        switch (pick(10)) {
        case 0: b.resize(at); break;
        case 1: for (size_t i = 0; i < n; ++i) place[ptrdiff_t(i)] = uint8_t(rng()); break;
        case 2: std::fill_n(place, n, uint8_t(one_in(2) ? 0 : 0xff)); break;
        case 3: b.erase(place, place + ptrdiff_t(n)); break;
        case 4: b.insert(place, n, uint8_t(rng())); break;
        case 5:  // the end of another frame
            b.resize(at);
            b.insert(b.end(), other.begin() + ptrdiff_t(pick(other.size())), other.end());
            break;
        default: *place ^= uint8_t(1 << pick(8)); break;
        }
    }
}

// Changes what the footer and the page header say.
void damage_header(Page& p) {
    switch (pick(4)) {
    case 0: p.stored[pick(std::min<size_t>(p.stored.size(), 30))] ^= uint8_t(1 << pick(8)); break;
    case 1: p.bytes = uint32_t(std::max(0, int(p.bytes + pick(17)) - 8)); break;
    case 2: p.rows += pick(2) ? 1 : 8192; break;
    default: p.stored.resize(1 + pick(p.stored.size())); break;
    }
}

// ---- What is checked

void check(const std::vector<Page>& pages, const Setup& setup = {}) {
    decode_values(pages, setup);
    decode_texts(pages, setup);
}

Bytes random_bytes(size_t n) {
    Bytes out(n);
    for (uint8_t& b : out) b = uint8_t(rng());
    return out;
}
Block raw(Bytes bytes) {
    Block b;
    b.literals = std::move(bytes);
    return b;
}
Block repeated(uint32_t count) {
    Block b;
    b.type = Block::repeated;
    b.literals = random_bytes(1);
    b.count = count;
    return b;
}
// A block with these sequences and `more` literals behind them.
Block matches(std::vector<Sequence> sequences, size_t more = 0) {
    Block b;
    b.type = Block::compressed;
    for (const Sequence& s : sequences) more += s.literals;
    b.literals = random_bytes(more);
    b.sequences = std::move(sequences);
    return b;
}

// Adds a zero to the last block of a frame at this place, or takes a byte away. The block's header says so.
void resize_block(Frame& f, size_t at, bool longer) {
    const size_t header = f.marks.end()[-2];
    uint32_t word = 0;
    for (uint32_t i = 0; i < 3; ++i) word |= uint32_t(f.bytes[header + i]) << (8 * i);
    word = longer ? word + 8 : word - 8;
    for (uint32_t i = 0; i < 3; ++i) f.bytes[header + i] = uint8_t(word >> (8 * i));
    const auto place = f.bytes.begin() + ptrdiff_t(at);
    if (longer) f.bytes.insert(place, 0);
    else f.bytes.erase(place);
}

// Changes the table for one kind of codes in the last block. False if that is not one for a single symbol.
bool change_symbol(Frame& f, int kind) {
    if ((f.bytes[f.marks.end()[-7]] >> (6 - 2 * kind) & 3) != 1) return false;
    f.bytes[f.marks.end()[kind - 6]] |= 64;
    return true;
}

// Pages that spell out what the random ones hit rarely. Offsets are given as the values that the format has for them.
std::vector<Page> special_pages(bool optional) {
    std::vector<Page> pages;
    Writer writer;
    // `change` damages the frame. It returns false if it needs one with other tables.
    auto add = [&](std::string name, std::vector<Block> blocks, int window = -1, const std::function<bool(Frame&)>& change = {}) {
        Made m;
        m.optional = optional;
        m.rows = some_rows(optional);
        if (optional) blocks.insert(blocks.begin(), raw(all_defined(m.rows)));
        m.blocks = std::move(blocks);
        Frame frame;
        do frame = writer.write(m.blocks, m.size(), window); while (change && !change(frame));
        Page p = make_page(std::move(name), frame.bytes, m.size(), m.rows, m.optional);
        if (values_of(p)) {
            const uint64_t largest = window < 0 ? kLargest : std::min<uint64_t>(kLargest, uint64_t(8 + (window & 7)) << (7 + (window >> 3)));
            p.required = within_limits(m, largest);
            p.text_required = within_text_limits(m, p, largest);
        }
        pages.push_back(std::move(p));
    };
    // The same behind a block of a few bytes, four times, so that the sequences of the last block begin at every place in a
    // word. TextPages puts the pages into the kernel's input one after the other, from byte 32 on.
    auto add_everywhere = [&](const std::string& name, std::vector<Block> blocks, const std::function<bool(Frame&)>& change) {
        blocks.insert(blocks.begin(), Block());
        for (size_t place = 0; place < 4;) {
            size_t behind = 0;  // bytes from their beginning to the end of the page
            blocks[0] = raw(random_bytes(5 + pick(4)));
            add(name + ", " + std::to_string(place), blocks, -1, [&](Frame& f) {
                if (!change(f)) return false;
                behind = f.bytes.size() - f.marks.end()[-7];
                return true;
            });
            size_t end = 32;
            for (const Page& p : pages) end += p.stored.size();
            if ((end - behind) % 4 == place) ++place;
            else pages.pop_back();
        }
    };
    constexpr uint32_t kBlock = 128 << 10;

    // Values that repeat the levels, which are not stored with them: right behind them, and further on.
    if (optional) {
        for (const uint32_t n : {8, 13, 500, 1016, 1500}) add("repeats the levels, " + std::to_string(n), {matches({{0, 8 + 3, n}})});
        add("repeats the levels later", {matches({{3, 8 + 3, 50}, {0, 61 + 3, 9}, {5, 64 + 3, 30}}, 3)});
        add("repeats parts of the levels", {matches({{1, 3 + 3, 7}, {0, 13 + 3, 8}, {0, 20 + 3, 40}})});
    }
    // The first match must not reach back too far, by one byte.
    const uint32_t start = optional ? 8 : 0;
    add("reaches the first byte", {matches({{9, start + 9 + 3, 20}})});
    add("reaches too far", {matches({{9, start + 10 + 3, 20}})});
    add("reaches too far without literals", {matches({{9, start + 9 + 3, 20}, {0, start + 30 + 3, 8}})});

    // One less than the most recent offset, again and again: across the records that a window looks at, and down to an
    // offset of zero, which is invalid.
    for (const uint32_t times : {2, 9, 15, 16, 17, 31, 40, 130, 300}) {
        std::vector<Sequence> s = {{1000, 700 + 3, 5}};
        for (uint32_t i = 0; i < times; ++i) s.push_back({0, 3, 3 + i % 6});
        s.insert(s.end(), {{2, 1, 9}, {0, 1, 4}, {1, 2, 5}, {0, 2, 6}, {7, 3, 7}});
        add("one less, " + std::to_string(times) + " times", {matches(s, 5)});
        s[0].value = times + 1 + 3;
        add("one less down to one, " + std::to_string(times) + " times", {matches(s, 5)});
        s[0].value = times + 3;
        add("one less down to zero, " + std::to_string(times) + " times", {matches(s, 5)});
        s[0].value = times / 2 + 1 + 3;
        add("one less beyond zero, " + std::to_string(times) + " times", {matches(s, 5)});
    }
    // The same in a window that has three new offsets behind it, so that no trace of it is left for the next one. The
    // match is long, and no literals may be loaded for the words that it covers.
    add("one less beyond zero, then new ones", {matches({{100, 1 + 3, 5}, {0, 3, 3}, {0, 3, 880}, {1, 50 + 3, 3}, {1, 60 + 3, 3}, {1, 70 + 3, 3}})});

    // Three new offsets that are far apart, so that each comes from another lane. All others repeat the most recent one
    // behind literals, until a later window asks for the older two.
    std::vector<Sequence> sparse(127, {1, 1, 3});
    sparse[0] = {200, 150 + 3, 5};
    sparse[31].value = 60 + 3;
    sparse[90].value = 70 + 3;
    sparse.insert(sparse.end(), {{1, 3, 9}, {2, 2, 7}, {0, 2, 6}});
    add("third offset of a window before", {matches(sparse, 5)});

    // Words that wait for the word before them, for as long as possible: constant 32-bit values, and matches of three
    // bytes that each repeat the one before.
    add("32-bit values", {matches({{4, 4 + 3, 5000}})});
    add("64-bit values", {matches({{8, 8 + 3, 5000}})});
    std::vector<Sequence> chain(3000, {0, 3 + 3, 3});
    chain[0].literals = 3;
    add("chain of short matches", {matches(chain, 1)});
    chain.assign(3000, {0, 1, 3});
    chain[0] = {5, 5 + 3, 3};
    add("chain of recent offsets", {matches(chain, 1)});
    chain[0] = {1, 1 + 3, 1000};
    add("chain behind a long match", {matches(chain, 1)});

    // Blocks that decode to 128 KiB and to more. Records of long sequences have a limit that follows from it.
    const Block tail = matches({{1, 100 + 3, 2000}});
    add("full block", {matches({{100, 90 + 3, 60000}, {100, 1, kBlock - 60300}}, 100), tail});
    add("block with a byte too many", {matches({{100, 90 + 3, 60000}, {101, 1, kBlock - 60300}}, 100), tail});
    add("block with a longer match", {matches({{100, 90 + 3, 65000}, {100, 1, 65000}, {100, 1, 65000}}, 100), tail});
    for (const uint32_t count : optional ? std::vector<uint32_t>{43691} : std::vector<uint32_t>{43690, 43691, 98047}) {
        std::vector<Sequence> s(count, {0, 1, 3});
        s[0] = {1, 1 + 3, 3};
        add(std::to_string(count) + " sequences", {matches(s), tail, repeated(kBlock), repeated(kBlock)});
    }
    // As many long sequences as a block can have, at 19 bytes each, and more than that. These must not end up behind the
    // list for them. The block has to fit into 128 KiB in the file, too.
    add("most long sequences", {matches(std::vector<Sequence>(6898, {16, 10 + 3, 3}), 10), tail}, -1,
        [](Frame& f) { return f.bytes.size() < 125000; });
    add("too many long sequences", {matches(std::vector<Sequence>(7000, {4, 4 + 3, 35})), tail});
    std::vector<Sequence> longs(3500, {1, 3000 + 3, 35});
    longs[0] = {4000, 3000 + 3, 5};
    add("long matches", {matches(longs), tail});
    // The same for text, where a list has places for one in 32 sequences and 16 more.
    for (const size_t count : {26, 27}) {
        std::vector<Sequence> s(320, {3, 5 + 3, 8});
        for (size_t i = 0; i < count; ++i) s[i * 12] = i % 2 ? Sequence{16, 5 + 3, 8} : Sequence{6, 5 + 3, 64};
        add(std::to_string(count) + " long sequences of 320", {matches(s, 3)});
    }

    // Offsets around 2^20, where the values no longer fit into a record, and recent offsets behind them.
    std::vector<Block> far = {raw(random_bytes(kBlock))};
    for (int i = 0; i < 7; ++i) far.push_back(repeated(kBlock));
    far.push_back(raw(random_bytes(3000)));
    const uint32_t reach = (1 << 20) + 3000 + start;
    for (const uint32_t value : {(1u << 20) - 18, (1u << 20) - 10, (1u << 20) - 1, 1u << 20, reach + 3, reach + 4}) {
        if (optional && value != (1u << 20) - 1) continue;
        std::vector<Sequence> s = {{0, value, 30}, {4, 1, 5}, {0, 3, 30}, {0, 3, 30}, {0, 1, 7}, {3, 2, 9}, {0, 2, 11}, {1, 3, 30}, {0, 3, 9}};
        far.push_back(matches(s, 3));
        add("offset value " + std::to_string(value), far);
        far.pop_back();
    }

    // Values that need one bit more than a record has. The lengths next to it have this bit set, so that without a check
    // the record would be that of a valid sequence.
    for (const uint32_t bit : {20u, MA_TEXT_VALUE_BITS})
        add("offset value with bit " + std::to_string(bit), {matches({{101, 50 + 3, 5}, {3, (1u << bit) + 50 + 3, 5}}, 9)});

    // Sequences that take the most bits: more than are loaded at once.
    writer.rare = true;
    std::vector<Sequence> wide;
    for (int i = 0; i < 12; ++i) wide.push_back({uint32_t(4096 + pick(4096)), uint32_t((1 << 17) - pick(60000)), uint32_t(2051 + pick(2048))});
    add("wide sequences", {raw(random_bytes(kBlock)), matches(wide, 9)});
    std::vector<Sequence> wider(12, {5, 1, 6});
    wider[1] = {60000, (1 << 17) - 5, 60000};
    add("wider sequence", {raw(random_bytes(kBlock)), matches(wider, 9)});
    writer.rare = false;

    // Bit streams that are not used up, or too short, or do not have a mark at their end. The rest would do.
    const std::vector<Block> plain = {matches({{101, 50 + 3, 5}, {3, 60 + 3, 5}, {0, 1, 40}, {17, 2, 5}, {2, 70 + 3, 9}}, 9)};
    add("a byte before the stream", plain, -1, [](Frame& f) {
        resize_block(f, f.marks.end()[-3], true);
        return true;
    });
    // The text kernel stops a little in front of the stream. That must not look like its beginning.
    add_everywhere("the stream's first byte is missing", plain, [](Frame& f) {
        resize_block(f, f.marks.end()[-3], false);
        return true;
    });
    add("the mark is missing", plain, -1, [](Frame& f) { return std::exchange(f.bytes.back(), uint8_t(0)) == 1; });
    add("the mark is a byte too early", plain, -1, [](Frame& f) {
        const bool marked = f.bytes.back() >= 128;
        resize_block(f, f.bytes.size(), true);
        return marked;
    });
    add("no stream", plain, -1, [](Frame& f) {
        while (f.bytes.size() > f.marks.end()[-3]) resize_block(f, f.bytes.size() - 1, false);
        return true;
    });

    // Codes that there are not, in tables for a single symbol. Without the highest bit they would be right.
    const std::vector<Block> alike = {matches(std::vector<Sequence>(5, {6, 5 + 3, 7}), 9)};
    add("no such literal length", alike, -1, [](Frame& f) { return change_symbol(f, 0); });
    add("no such offset", alike, -1, [](Frame& f) { return change_symbol(f, 1); });
    add("no such match length", alike, -1, [](Frame& f) { return change_symbol(f, 2); });
    // The longest codes, for which the stream has far too few bits. The kernels then look for them as far in front of the
    // block as they ever do: it has the tables of the block before, so that its bits follow right behind its first byte.
    const Block five = matches(std::vector<Sequence>(5, {0, 5 + 3, 7}));
    add_everywhere("longest codes without bits", {five, five}, [](Frame& f) {
        const auto first = f.marks.end() - 15, second = f.marks.end() - 7;
        if (f.bytes[*first] != 0b01010100 || f.bytes[*second] != 0b11111100) return false;
        f.bytes[first[1]] = 35;
        f.bytes[first[2]] = 31;
        f.bytes[first[3]] = 52;
        return true;
    });
    // Bits and a type of block that the format reserves.
    add("reserved bits", plain, -1, [](Frame& f) {
        f.bytes[f.marks.end()[-7]] |= 2;
        return true;
    });
    add("reserved type", {plain[0], raw(random_bytes(20))}, -1, [](Frame& f) {
        f.bytes[f.marks.end()[-2]] |= 3 << 1;
        return true;
    });
    add("a byte behind literals only", {plain[0], matches({}, 20)}, -1, [](Frame& f) {
        resize_block(f, f.bytes.size(), true);
        return true;
    });
    // What the first byte behind the magic number may say: there is a checksum, a reserved bit, a dictionary.
    for (const int bit : {2, 3, 0, 1})
        add("frame flag " + std::to_string(bit), {plain[0]}, -1, [=](Frame& f) {
            f.bytes[4] ^= uint8_t(1 << bit);
            return true;
        });
    // More literals than a block can have, and far more than it has.
    Block many = matches({{3, 1 + 3, 5}});
    many.literals.assign(1000000, 7);
    add("too many literals", {many});
    Block few = matches(std::vector<Sequence>(5000, {15, 150 + 3, 3}));
    few.literals.resize(20);
    add("too few literals", {raw(random_bytes(200)), few, repeated(80000)});

    // Blocks that are larger than the window, before and after decoding.
    writer.rare = true;
    add("compressed block larger than the window", {raw(random_bytes(50)), matches(std::vector<Sequence>(330, {0, 40 + 3, 3}))}, 0);
    writer.rare = false;
    add("literals larger than the window", {matches({{1100, 50 + 3, 20}}, 9)}, 0);
    add("decoded block larger than the window", {matches({{100, 50 + 3, 1100}}, 9)}, 0);
    add("block as large as the window", {matches({{100, 50 + 3, 900}}, 24)}, 0);
    add("raw block larger than the window", {raw(random_bytes(1025))}, 0);
    add("repeated block larger than the window", {repeated(1025)}, 0);
    // The largest window that libzstd accepts, and one that is larger.
    add("window of 3.75 GiB", {matches({{100, 50 + 3, 20}}, 9)}, 21 << 3 | 7);
    add("window of 4 GiB", {matches({{100, 50 + 3, 20}}, 9)}, 22 << 3);

    // A page that would keep the GPU busy for too long.
    std::vector<Block> large;
    while (large.size() < 64) large.push_back(repeated(kBlock));
    large.push_back(matches({{4, 1, 3}}, 1));
    add("more than 8 MiB", large);
    pages.back().too_large = true;
    pages.back().required = false;
    return pages;
}

void check_special_pages() {
    for (const bool optional : {false, true}) {
        begin(optional ? "special pages with levels" : "special pages");
        std::vector<Page> pages = special_pages(optional);
        // Says which pages libzstd refuses, and which others the GPU does not have to decode.
        for (const Page& p : pages)
            if (std::getenv("MA_TEST_VERBOSE"))
                std::printf("%-50s %7zu bytes %s %s\n", p.name.c_str(), size_t(p.bytes), !text_of(p) ? "invalid" : p.required ? "" : "not as values",
                            !text_of(p) || p.text_required ? "" : "not as text");
        check(pages);
    }
}

// Pages that need more room in the arrays of a batch than others of their size do. Not all of them get it.
void check_little_room() {
    for (const char* const kind : {"blocks", "tables", "literals"}) {
        begin(std::string("little room for ") + kind);
        std::vector<Page> pages;
        for (int i = 0; i < 40; ++i) {
            Made m;
            Writer writer;
            if (*kind == 'b') {
                while (m.blocks.size() < 30) m.blocks.push_back(raw(random_bytes(1 + pick(3))));
            } else if (*kind == 't') {
                writer.rare = true;  // they are as large as they can be
                while (m.blocks.size() < 6) m.blocks.push_back(matches({{uint32_t(1 + pick(4)), 1 + 3, 3}, {2, 2 + 3, 4}}, pick(3)));
            } else {
                while (m.blocks.size() < 4) m.blocks.push_back(repeated(2));  // takes 16 bytes
            }
            pages.push_back(make_page("page " + std::to_string(i), writer.write(m.blocks, m.size()).bytes, m.size(), 1, false));
        }
        const uint64_t before = counts.values.accepted;
        check(pages);
        const uint64_t accepted = counts.values.accepted - before;
        CHECK(accepted && accepted < pages.size());
    }
}

void check_valid_pages() {
    for (int wave = 0; wave < 8; ++wave) {
        begin("valid pages " + std::to_string(wave));
        std::vector<Page> pages;
        while (pages.size() < 32 + size_t(wave) * 6)
            pages.push_back(write_page(random_blocks(wave % 2, 2 + pick(2)), "page " + std::to_string(pages.size())));
        check(pages, {.most_polls = wave % 3 * 5});
    }
}

void check_compressed_pages() {
    for (int wave = 0; compressor && wave < 4; ++wave) {
        begin("compressed pages " + std::to_string(wave));
        std::vector<Page> pages;
        for (int i = 0; i < 40; ++i) {
            const int64_t rows = some_rows(wave % 2);
            const Bytes data = some_data(8 + pick(12000), wave % 2 ? all_defined(rows) : Bytes());
            Frame frame = compressor.write(data);
            const bool damaged = one_in(2);
            if (damaged) damage_frame(frame, Bytes(frame.bytes));
            pages.push_back(make_page("page " + std::to_string(i), frame.bytes, data.size(), rows, wave % 2));
            pages.back().required = !damaged;
        }
        check(pages);
    }
}

std::vector<Page> damaged_pages(bool optional, size_t count) {
    std::vector<Page> pages;
    std::vector<Block> blocks;
    std::vector<Made> made;
    for (int i = 0; i < 12; ++i) {
        made.push_back(random_blocks(optional, 1 + pick(3)));
        for (const Block& b : made.back().blocks) blocks.push_back(b);
    }
    Bytes last = {0};
    while (pages.size() < count) {
        Made m = made[pick(made.size())];
        const std::string name = "page " + std::to_string(pages.size());
        const uint64_t kind = pick(10);
        const size_t size = kind < 5 ? damage_blocks(m, blocks) : m.size();
        Frame frame = Writer().write(m.blocks, size);
        const Bytes intact = frame.bytes;
        if (kind >= 4 && kind < 8) damage_frame(frame, last);
        last = intact;
        Page p = make_page(name, frame.bytes, size, m.rows, m.optional);
        if (kind == 8) damage_header(p);
        pages.push_back(std::move(p));
    }
    return pages;
}

void check_damaged_pages() {
    for (int wave = 0; wave < 20; ++wave) {
        begin("damaged pages " + std::to_string(wave));
        check(damaged_pages(wave % 2, 80), {.most_polls = wave % 3 * 5, .latency = wave % 4 == 3 ? 100.0 : 0.0});
    }
}

// Pages reach the CPU if there is no memory for the GPU's part, whichever allocation fails.
void check_without_memory() {
    std::vector<Page> pages;
    for (int i = 0; i < 40; ++i) pages.push_back(write_page(random_blocks(false, 3), "page " + std::to_string(i)));
    for (int allocations = 0; allocations < 4; ++allocations) {
        begin("memory for " + std::to_string(allocations) + " buffers");
        check(pages, {.allocations = allocations});
    }
}

// A command fails, and what it has written is not to be trusted. In the block with many sequences it could lead far
// away. Whatever the lanes have made of it, the caller has to hear of the error.
void check_failing_commands() {
    std::vector<Page> pages;
    for (int i = 0; i < 40; ++i) pages.push_back(write_page(random_blocks(false, 3), "page " + std::to_string(i)));
    Made many;
    many.blocks = {raw(random_bytes(20)), matches(std::vector<Sequence>(40000, {0, 8 + 3, 3}))};
    pages.push_back(write_page(many, "many sequences"));
    for (int i = 0; i < 9; ++i) {
        begin("command fails, " + std::to_string(i));
        const Setup setup{.most_polls = i % 3 * 2, .failing = 0};
        if (i < 3) decode_values(pages, setup);
        decode_texts(pages, setup);
    }
}

// Lanes with threads of their own. One has to wait for a batch while others still read its pages, and if its command
// has failed, one of them has to say so.
void check_lanes_at_once() {
    const Counts before = counts;
    lanes_at_once = true;
    int failed = 0, used = 0;
    for (int wave = 0; wave < 60; ++wave) {
        begin("lanes at once " + std::to_string(wave));
        Setup setup{.most_polls = int(pick(6)), .tasks = int(pick(8)), .lanes = unsigned(2 + pick(12))};
        if (one_in(2)) setup.failing = one_in(4);
        if (one_in(8)) setup.allocations = int(pick(8));
        if (one_in(4)) setup.latency = double(pick(200));
        const uint64_t batches = counts.texts.batches, accepted = counts.texts.accepted;
        check(damaged_pages(wave % 2, 60 + pick(150)), setup);
        failed += setup.failing >= 0 && uint64_t(setup.failing) < counts.texts.batches - batches;
        used += counts.texts.accepted > accepted;
    }
    CHECK(failed >= 5 && used >= 5);
    lanes_at_once = false;
    counts = before;
    if (std::getenv("MA_TEST_VERBOSE")) std::printf("lanes at once, texts: %d waves with a failed command, %d others with results of the GPU\n", failed, used);
}

// More pages than a batch takes, while the caller and the GPU are busy.
void check_many_pages() {
    begin("many pages");
    std::vector<Page> pages;
    for (int i = 0; i < 900; ++i) {
        Made m;
        m.blocks = {matches({{uint32_t(1 + pick(8)), uint32_t(1 + pick(9)), uint32_t(3 + pick(60))}}, pick(9))};
        pages.push_back(make_page("page " + std::to_string(i), Writer().write(m.blocks, m.size()).bytes, m.size(), 1, false));
    }
    for (const int most_polls : {0, 3}) check(pages, {.most_polls = most_polls, .tasks = 20, .latency = 50});
    begin("many pages, the second command fails");
    check(pages, {.most_polls = 3, .failing = 1, .latency = 50});
}
} // namespace

int main(int argc, char** argv) {
    signal(SIGALRM, hung);
#ifdef MA_RUNTIME_ON_CPU_ASAN
    // The sanitizers do not know which page it was.
    __sanitizer_set_death_callback([] { std::fprintf(stderr, "zstd_kernels: stopped at %s\n", current); });
#endif
    if (argc > 1 && !compressor.open(argv[1])) std::printf("zstd_kernels: %s has no compressor\n", argv[1]);
    const int rounds = argc > 2 ? std::atoi(argv[2]) : 1, first = argc > 3 ? std::atoi(argv[3]) : 0;
    for (int round = first; round < first + rounds; ++round) {
        rng.seed(uint64_t(round));
        check_lanes_at_once();
        if (kOnlyLanes) continue;
        check_special_pages();
        check_little_room();
        check_valid_pages();
        check_compressed_pages();
        check_damaged_pages();
        check_without_memory();
        check_failing_commands();
        check_many_pages();
        if (rounds > 1) std::printf("round %d passed\n", round);
    }
    if (kOnlyLanes) return 0;
    const zstd_on_cpu::Totals& t = zstd_on_cpu::totals();
    std::printf("zstd_kernels: %llu pages of values, %llu accepted, %llu invalid; %llu of text, %llu accepted, %llu invalid\n",
                counts.values.all, counts.values.accepted, counts.values.invalid, counts.texts.all, counts.texts.accepted, counts.texts.invalid);
    std::printf("stage 1: %llu blocks, %llu sequences, %llu pages refused; stage 2: %llu pages, %llu more refused; "
                "text: %llu blocks, %llu refused; %llu batches, %llu waves without enough room; %llu meetings\n",
                t.blocks, t.sequences, t.refused_blocks, t.pages, t.refused_pages, t.text_blocks, t.refused_text_blocks,
                counts.values.batches + counts.texts.batches, counts.values.full, t.meetings);
    if (std::getenv("MA_TEST_VERBOSE")) zstd_on_cpu::print_loops();
    // The damage has to get past the preparation, and past stage 1, often enough for the test to mean something.
    CHECK(zstd_on_cpu::every_loop_ran());
    CHECK(t.refused_blocks >= uint64_t(40 * rounds) && t.refused_pages >= uint64_t(300 * rounds) && t.refused_text_blocks >= uint64_t(100 * rounds));
    CHECK(counts.values.accepted * 4 > counts.values.all && counts.texts.accepted * 8 > counts.texts.all);
    // Nine waves of a round are made to have too little room or memory, or too many pages. In most of the others, the GPU
    // must have got every page that it can decode.
    CHECK(counts.values.full <= uint64_t(12 * rounds));
    return 0;
}
