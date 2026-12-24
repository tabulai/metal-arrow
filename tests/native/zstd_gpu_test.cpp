// Zstd pages of every kind on the GPU against libzstd, byte for byte.
//
//     ma_zstd_gpu_test [library with libzstd's compressor] [rounds] [first round]
//
// Two decoders use the GPU: DecodeWave (src/parquet/zstd_het.hpp) for columns of numbers, with the kernels in
// src/kernels/zstd_decode.metal, and TextPages (src/parquet/zstd_text.hpp) for strings, with the kernel in
// src/kernels/zstd_text.metal. The pages of the small Parquet files that this test writes hold frames of
// zstd_frames.hpp: planned ones with one feature of the format at a time, random ones, and those of libzstd's
// compressor.
//
// The caller of DecodeWave claims to have endless other work, so that the GPU gets every page that it can take, and
// the CPU and the GPU have separate memory for their output, so that the test sees who decoded a page. TextPages
// tells that by itself, if its lanes give the GPU enough time. Pages that the GPU has to decode may not come from
// the CPU.
//
// An invalid page could make a GPU hang. Therefore libzstd first decodes what every file holds, and nothing is given
// to a decoder unless that is exactly what the test expects. A GPU that takes more than ten seconds ends the process.
#include "../../src/parquet/zstd_het.hpp"
#include "../../src/parquet/zstd_text.hpp"

#include "ma_runtime.h"
#include "zstd_frames.hpp"

#include <atomic>
#include <functional>
#include <memory>

namespace {
using namespace zstd_frames;
using namespace ma::detail;
namespace fast = ma::parquet_scan::fast;
namespace het = ma::parquet_scan::het;
namespace thrift = ma::parquet_scan::fast::thrift;

constexpr uint8_t poison = 0xA5;  // where nothing has been written
constexpr double endless = 1e9;   // microseconds of the caller's own work
constexpr size_t most_pages = 400;  // that the GPU takes at once
constexpr size_t largest_page = 4 << 20;  // bytes of values of one for the GPU
#if defined(__has_feature) && (__has_feature(address_sanitizer) || __has_feature(thread_sanitizer))
constexpr unsigned patience = 40;   // seconds until the GPU counts as hung. Metal's cache of kernels opens slowly here.
#else
constexpr unsigned patience = 10;
#endif

// ---- Pages and files ----

// What a frame consists of.
struct Features {
    size_t blocks = 0, raw = 0, repeated = 0, empty = 0;
    size_t with_sequences = 0, without_sequences = 0;  // compressed blocks
    size_t literal_types[4] = {}, streams[2] = {};
    size_t modes[64] = {};       // of the three tables
    size_t uses[6] = {};         // of the last offsets: values 1 to 3 without literals and with some
    size_t sequences = 0, most_sequences = 0;  // of all blocks and of one
    uint32_t most_bits = 0;      // that a sequence takes
    size_t unpacked = 0;         // bytes of literals that DecodeWave has to store for the GPU
    uint64_t largest_value = 0;  // that stands for an offset, which is the offset + 3
    bool many_long = false;      // whether a block has more long sequences than TextPages expects

    Features() = default;
    explicit Features(const Case& c) {
        std::array<Fse, 3> tables;
        entropy::BlockReader reader;
        entropy::BlockReader::Block b;
        CHECK(reader.open(c.frame.data(), c.frame.size(), c.raw_len));
        do {
            CHECK(reader.next(b));
            ++blocks;
            empty += !b.size && !b.sequences;
            if (b.type < 2) {
                ++(b.type ? repeated : raw);
                unpacked += 16 * b.type;
                continue;
            }
            ++literal_types[b.literal_type];
            if (b.literal_type > 1) ++streams[b.four_streams];
            if (b.literal_type) unpacked += b.size + 16;
            ++(b.sequences ? with_sequences : without_sequences);
            if (!b.sequences) continue;
            ++modes[*b.rest >> 2];
            sequences += b.sequences;
            most_sequences = std::max<size_t>(most_sequences, b.sequences);
            size_t longer = 0;
            for (const Step& s : read_sequences(b, tables)) {
                largest_value = std::max(largest_value, s.value);
                most_bits = std::max(most_bits, s.bits);
                if (s.value <= 3) ++uses[s.value - 1 + 3 * (s.literals != 0)];
                longer += s.literals > MA_TEXT_MAX_LITERALS || s.match > MA_TEXT_MAX_MATCH;
            }
            many_long |= longer > b.sequences / 32 + 16;
        } while (!reader.last);
    }
    void add(const Features& o) {
        blocks += o.blocks, raw += o.raw, repeated += o.repeated, empty += o.empty, sequences += o.sequences;
        with_sequences += o.with_sequences, without_sequences += o.without_sequences;
        for (size_t i = 0; i < 4; ++i) literal_types[i] += o.literal_types[i];
        for (size_t i = 0; i < 2; ++i) streams[i] += o.streams[i];
        for (size_t i = 0; i < 64; ++i) modes[i] += o.modes[i];
        for (size_t i = 0; i < 6; ++i) uses[i] += o.uses[i];
        most_sequences = std::max(most_sequences, o.most_sequences);
        largest_value = std::max(largest_value, o.largest_value);
        most_bits = std::max(most_bits, o.most_bits);
    }
    // Whether nothing that the format allows is missing, with the largest offsets that a kernel can hold and sequences
    // of more bits than it reads at once.
    bool complete(uint64_t values) const {
        const auto all = [](const auto& counts) { return std::find(std::begin(counts), std::end(counts), 0u) == std::end(counts); };
        return raw && repeated && empty && without_sequences && all(literal_types) && all(streams) && all(modes) && all(uses) &&
               most_sequences >= block_max / 3 && largest_value == values - 1 && most_bits > 64;
    }
};

// A page and what the test knows about it.
struct Page {
    Case frame;
    uint32_t width = 8;     // of a value
    bool optional = false;  // starts with eight bytes of definition levels
    Features features{frame};
    // Whether the GPU must be able to decode it. For numbers it knows offsets below 2^20 - 3, and the tables of a
    // page must not be too far apart, which those of 51 blocks cannot be. A batch has no room for very many blocks.
    bool for_gpu = features.largest_value < 1 << 20 && features.with_sequences <= 51 && features.blocks < 1000 &&
                   rows() * width <= largest_page;
    bool null = false;      // has one, so that only the caller's own reader can take it

    size_t rows() const { return (frame.raw_len - 8 * optional) / width; }
};
using Pages = std::vector<Page>;

// Writes structs of Thrift's compact protocol.
class Thrift {
    std::vector<int> ids_;  // the last field of every open struct
  public:
    Bytes out;
    void begin() { ids_.push_back(0); }
    void end() {
        out.push_back(0);
        ids_.pop_back();
    }
    void varint(uint64_t v) {
        for (; v > 127; v >>= 7) out.push_back(uint8_t(v | 128));
        out.push_back(uint8_t(v));
    }
    void integer(int64_t v) { varint(uint64_t(v) << 1 ^ uint64_t(v >> 63)); }
    void field(int id, uint8_t type) { out.push_back(uint8_t((id - std::exchange(ids_.back(), id)) << 4 | type)); }
    void integer(int id, uint8_t type, int64_t v) {
        field(id, type);
        integer(v);
    }
    void text(const std::string& s) {
        varint(s.size());
        out.insert(out.end(), s.begin(), s.end());
    }
    void list(int id, uint8_t element, uint64_t size) {
        field(id, thrift::kList);
        out.push_back(uint8_t(std::min<uint64_t>(size, 15) << 4 | element));
        if (size > 14) varint(size);
    }
};

// A Parquet file with one column, in which every page is a row group.
class File {
  public:
    fast::MappedParquet reader;

    File(int32_t type, bool optional, const std::vector<const Page*>& pages) {
        Bytes bytes = {'P', 'A', 'R', '1'};
        std::vector<std::pair<size_t, size_t>> chunks;  // where each one starts, and its size
        int64_t rows = 0;
        for (const Page* page : pages) {
            Thrift head;
            head.begin();
            head.integer(1, thrift::kI32, fast::PAGE_DATA_V1);
            head.integer(2, thrift::kI32, int64_t(page->frame.raw_len));
            head.integer(3, thrift::kI32, int64_t(page->frame.frame.size()));
            head.field(5, thrift::kStruct);
            head.begin();
            head.integer(1, thrift::kI32, int64_t(page->rows()));
            head.integer(2, thrift::kI32, fast::ENC_PLAIN);
            head.integer(3, thrift::kI32, fast::ENC_RLE);
            head.integer(4, thrift::kI32, fast::ENC_RLE);
            head.end();
            head.end();
            chunks.emplace_back(bytes.size(), head.out.size() + page->frame.frame.size());
            append(bytes, head.out);
            append(bytes, page->frame.frame);
            rows += int64_t(page->rows());
        }
        Thrift foot;
        foot.begin();
        foot.integer(1, thrift::kI32, 1);
        foot.list(2, thrift::kStruct, 2);
        foot.begin();
        foot.field(4, thrift::kBinary);
        foot.text("schema");
        foot.integer(5, thrift::kI32, 1);
        foot.end();
        foot.begin();
        foot.integer(1, thrift::kI32, type);
        foot.integer(3, thrift::kI32, optional);
        foot.field(4, thrift::kBinary);
        foot.text("c");
        foot.end();
        foot.integer(3, thrift::kI64, rows);
        foot.list(4, thrift::kStruct, pages.size());
        for (size_t i = 0; i < pages.size(); ++i) {
            const auto [place, size] = chunks[i];
            foot.begin();
            foot.list(1, thrift::kStruct, 1);
            foot.begin();
            foot.integer(2, thrift::kI64, int64_t(place));
            foot.field(3, thrift::kStruct);
            foot.begin();
            foot.integer(1, thrift::kI32, type);
            foot.list(2, thrift::kI32, 1);
            foot.integer(fast::ENC_PLAIN);
            foot.list(3, thrift::kBinary, 1);
            foot.text("c");
            foot.integer(4, thrift::kI32, fast::CODEC_ZSTD);
            foot.integer(5, thrift::kI64, int64_t(pages[i]->rows()));
            foot.integer(6, thrift::kI64, int64_t(pages[i]->frame.raw_len));
            foot.integer(7, thrift::kI64, int64_t(size));
            foot.integer(9, thrift::kI64, int64_t(place));
            foot.end();
            foot.end();
            foot.integer(2, thrift::kI64, int64_t(size));
            foot.integer(3, thrift::kI64, int64_t(pages[i]->rows()));
            foot.end();
        }
        foot.end();
        append(bytes, foot.out);
        append(bytes, foot.out.size(), 4);
        append(bytes, {'P', 'A', 'R', '1'});

        char path[] = "/tmp/ma-zstd-gpu-XXXXXX";
        const int file = mkstemp(path);
        CHECK(file >= 0);
        for (size_t at = 0; at < bytes.size();) {
            const ssize_t n = write(file, bytes.data() + at, bytes.size() - at);
            CHECK(n > 0);
            at += size_t(n);
        }
        close(file);
        CHECK(reader.open_file(path));
        fast::share_pages(reader, INT64_MAX, 1);
        unlink(path);
        CHECK(reader.num_row_groups() == int(pages.size()) && reader.num_rows() == rows);
        for (size_t i = 0; i < pages.size(); ++i) check_stored(int(i), *pages[i]);
    }

  private:
    // Decodes a page of the file with libzstd, before anything else may read it.
    void check_stored(int row_group, const Page& page) const {
        announce("libzstd reads " + page.frame.name);
        const auto& chunk = reader.row_group(row_group).columns[0];
        Bytes stored(size_t(chunk.total_compressed_size));
        CHECK(reader.pread_exact(size_t(chunk.data_page_offset), stored.data(), stored.size()));
        fast::PageHeader head;
        CHECK(fast::parse_page_header(stored.data(), stored.size(), head));
        CHECK(head.hdr_len + size_t(head.compressed_size) == stored.size());
        const Bytes frame(stored.begin() + ptrdiff_t(head.hdr_len), stored.end());
        const std::optional<Bytes> raw = reference(frame, size_t(head.uncompressed_size));
        CHECK(raw && page.frame.raw && *raw == *page.frame.raw);
    }
};

// ---- Planned pages ----

// Definition levels that say that all values are there. They take eight bytes for 8192 up to 2^20 - 1 rows.
Bytes levels(size_t rows) {
    return {4, 0, 0, 0, uint8_t(rows * 2 | 128), uint8_t(rows >> 6 | 128), uint8_t(rows >> 13), 1};
}

// Starts a frame with them. They can be blocks of their own or the first literals of a block.
void add_levels(FrameWriter& w, size_t rows) {
    const Bytes all = levels(rows);
    const uint32_t more = uint32_t(pick(100));
    const auto cut = all.begin() + 1 + ptrdiff_t(pick(7));
    switch (pick(6)) {
    case 0: return w.raw_block(all);
    case 1: return w.planned_block({}, {.tail = 8 + more}, all);
    case 2: return w.planned_block({{8, 3 + more, 3 + 8}, {more, 40, 3 + 5}}, {}, all);
    case 3: return w.planned_block({{8 + more, 20, 3 + 1}, {0, 9, 3 + 8 + more}}, {}, all);
    case 4:
        w.raw_block(Bytes(all.begin(), cut));
        return w.raw_block(Bytes(cut, all.end()));
    default:
        w.raw_block(Bytes{4});
        w.repeated_block(3, 0);
        w.raw_block(Bytes(all.begin() + 4, all.end()));
    }
}

using Content = std::function<void(FrameWriter&)>;

// A page with what `fill` writes, and random blocks up to the next whole row. An optional page begins with the number
// of its rows, which is only known at the end, so that such a page is written again until it is right.
Page make_page(const std::string& name, uint32_t width, bool optional, const Content& fill) {
    announce("writing " + name);
    const uint64_t seed = rng();
    // The levels of a multiple of 8192 rows have no byte above 128, which the Huffman codes of the writer need.
    const size_t strip = optional ? 8 : 0, unit = optional && one_in(4) ? 8192 : 1;
    for (size_t rows = optional ? 8192 : 1;;) {
        FrameWriter w;
        rng.seed(seed);
        if (optional) add_levels(w, rows);
        rng.seed(seed + 1);
        fill(w);
        const size_t values = (w.raw.size() - strip + width - 1) / width;
        const size_t needed = std::max((values + unit - 1) / unit * unit, rows);
        if (std::exchange(rows, needed) != needed && optional) continue;
        w.fill_to(strip + rows * width);
        return {w.finish(name), width, optional};
    }
}

// Collects sequences and stores them in blocks of up to 128 KiB.
class Blocks {
    FrameWriter& w_;
    Steps steps_;
    size_t most_;  // sequences in a block
  public:
    explicit Blocks(FrameWriter& w, size_t most = 200 + pick(20000)) : w_(w), steps_(w.steps()), most_(most) {}
    ~Blocks() { flush(); }
    Blocks(const Blocks&) = delete;
    size_t at() const { return steps_.at(); }
    bool add(size_t literals, size_t match, uint64_t value) {
        if (steps_.list.size() == most_ || steps_.at() + literals + match > w_.raw.size() + block_max) flush();
        return steps_.add(uint32_t(literals), uint32_t(match), value);
    }
    void flush() {
        if (!steps_.list.empty()) w_.planned_block(steps_.list);
        steps_ = w_.steps();
    }
};

// The ways to use one of the last three offsets. What a value means depends on whether there are literals.
struct Use { uint32_t literals; uint64_t value; };
constexpr Use uses[6] = {{1, 1}, {1, 2}, {1, 3}, {0, 1}, {0, 2}, {0, 3}};
constexpr Use minus_one = uses[5];

// Uses all three offsets, so that a wrong one shows.
void recall(Blocks& b) {
    for (const uint64_t value : {1, 2, 3}) b.add(1, 3, value);
}

// Any two uses, this many sequences apart. A lane of the kernel takes 4 sequences and a window up to 127, unless
// they are long.
Content two_uses(uint32_t first, uint32_t last, uint32_t longest) {
    return [=](FrameWriter& w) {
        w.raw_block(4000);
        Blocks b(w);
        for (uint32_t distance = first; distance < last; ++distance)
            for (const Use& one : uses)
                for (const Use& other : uses) {
                    for (int i = 0; i < 3; ++i) CHECK(b.add(1 + pick(4), 3 + pick(4), 3 + 300 + pick(b.at() - 300)));
                    CHECK(b.add(one.literals, 3, one.value));
                    for (uint32_t k = 1; k < distance; ++k) CHECK(b.add(1, 3 + pick(longest), 1));  // changes nothing
                    CHECK(b.add(other.literals, 3, other.value));
                    recall(b);
                    for (uint64_t k = pick(5); k; --k) b.add(1, 3, 1);
                }
    };
}

// One less than the last offset, up to 400 times in a row, or with other uses in between.
Content minus_ones(uint64_t others) {
    return [=](FrameWriter& w) {
        w.raw_block(3000);
        Blocks b(w);
        for (uint32_t times = 1; times < 400; times += 1 + times / 20) {
            for (int i = 0; i < 3; ++i) CHECK(b.add(1 + pick(4), 3 + pick(4), 3 + 2 * times + 2 + pick(1000)));
            for (uint32_t i = 0; i < times; ++i) {
                CHECK(b.add(minus_one.literals, 3, minus_one.value));
                if (!others || !one_in(others)) continue;
                const Use use = uses[pick(6)];
                CHECK(b.add(use.literals, 3, use.value));
            }
            recall(b);
        }
    };
}

// Uses in any order, and a new offset every now and then or never.
void walk(Blocks& b, size_t count, uint64_t fresh, uint32_t longest) {
    const Use favourite = uses[pick(6)];
    for (size_t i = 0; i < count; ++i) {
        const Use use = one_in(2) ? favourite : uses[pick(6)];
        if (fresh && one_in(fresh) && b.at()) b.add(pick(3), 3 + pick(longest), 3 + 1 + pick(b.at()));
        else b.add(use.literals * (1 + pick(2)), 3 + pick(longest), use.value);
    }
}
Content any_uses(uint64_t fresh, uint32_t longest) {
    return [=](FrameWriter& w) {
        if (one_in(2)) w.raw_block(pick(3000));
        Blocks b(w);
        walk(b, 6000, fresh, longest);
    };
}

// Blocks of few sequences, which use offsets of the blocks before, and blocks of other kinds in between.
void small_blocks(FrameWriter& w) {
    w.raw_block(1000 + pick(100));
    for (int i = 0; i < 25; ++i) {
        {
            Blocks b(w);
            walk(b, 1 + pick(9), 4, 20);
        }
        switch (pick(9)) {
        case 0: w.raw_block(0); break;
        case 1: w.repeated_block(0); break;
        case 2: w.raw_block(pick(40)); break;
        case 3: w.repeated_block(pick(40)); break;
        case 4: w.planned_block({}); break;
        case 5: w.planned_block({}, {.tail = uint32_t(pick(300))}); break;
        default: break;
        }
    }
}

// Blocks of a few bytes with short sequences. In half of the pages these end with a word of eight bytes and copy from
// whole words before, as in sorted numbers. The words often wait for one another, and windows end anywhere.
void short_sequences(FrameWriter& w) {
    const bool words = one_in(2);
    const uint64_t farthest = uint64_t(1) << pick(9), longest = uint64_t(1) << pick(9);
    const uint64_t most = one_in(3) ? 200 : 1 + pick(8), fresh = 1 + pick(5), others = 2 + pick(6), none = 1 + pick(4);
    const size_t end = w.raw.size() + 1 + pick(one_in(4) ? 4000 : 300);
    while (w.raw.size() < end && w.blocks() < 60) {
        if (one_in(others)) {
            const size_t n = pick(one_in(3) ? 1100 : 20);
            one_in(2) ? w.raw_block(n) : w.repeated_block(n);
            continue;
        }
        Steps s = w.steps();
        for (uint64_t n = pick(most + 1); n && s.at() < end; --n) {
            uint64_t literals = one_in(none) ? 0 : pick(one_in(8) ? 40 : 9), match = 3 + pick(longest);
            if (!s.at() && !literals) literals = 1 + pick(8);
            const uint64_t reach = s.at() + literals;
            if (words) match += (0 - reach - match) % 8;
            uint64_t offset = 1 + pick(std::min(reach, farthest));
            if (words && reach > 7) offset = std::min((offset + 7) / 8, reach / 8) * 8;
            s.add(uint32_t(literals), uint32_t(match), one_in(fresh) ? 1 + pick(3) : 3 + offset);
        }
        w.planned_block(s.list, {.tail = uint32_t(one_in(2) ? 0 : pick(10))});
    }
}

// All combinations of the ways to describe the three tables, from one to another. The block before each of them has
// tables with all of the symbols, and the two after it repeat all tables, which can come from different blocks. Many
// sequences are longer than TextPages expects, or none is.
Content table_modes(int first, int last, bool longer) {
    return [=](FrameWriter& w) {
        static constexpr uint32_t literal_lengths[2][10] = {{0, 1, 2, 3, 4, 5, 9, 11, 14, 15}, {0, 1, 2, 5, 15, 16, 20, 40, 70, 300}};
        static constexpr uint32_t match_lengths[2][10] = {{3, 4, 8, 20, 33, 34, 35, 40, 50, 63}, {3, 4, 8, 20, 34, 35, 40, 50, 70, 300}};
        static constexpr uint64_t values[] = {1, 2, 3, 4, 7, 11, 19, 100, 1000, 4000};
        const uint32_t *const literals = literal_lengths[longer], *const matches = match_lengths[longer];
        w.raw_block(5000);
        for (int combination = first; combination < last; ++combination) {
            Steps all = w.steps();
            for (size_t i = 0; i < 10; ++i) CHECK(all.add(literals[9 - i], matches[i], values[9 - i]));
            w.planned_block(all.list, {.modes = {2, 2, 2}});
            const std::array<int, 3> modes = {combination >> 4, combination >> 2 & 3, combination & 3};
            const uint64_t only[3] = {pick(10), pick(10), pick(10)};  // for tables of one symbol
            const auto index = [&](size_t kind) { return modes[kind] == 1 ? only[kind] : pick(10); };
            Steps s = w.steps();
            // A block has room for 200 sequences of up to 600 bytes.
            for (uint64_t tries = 1 + pick(200); tries || s.list.empty(); tries -= tries != 0)
                s.add(literals[index(0)], matches[index(2)], values[index(1)]);
            w.planned_block(s.list, {.modes = modes});
            for (int i = 0; i < 2; ++i) {
                Steps again = w.steps();
                for (const Step& step : s.list) again.add(step.literals, step.match, step.value);
                w.planned_block(again.list, {.modes = {3, 3, 3}});
            }
        }
    };
}

// Many blocks that use the literal lengths' table of the first one and describe the others. They are for the CPU if
// the last tables are more than 2^16 entries behind the first.
Content distant_tables(int blocks) {
    return [=](FrameWriter& w) {
        w.raw_block(500);
        for (int i = 0; i < blocks; ++i) {
            Steps s = w.steps();
            for (uint32_t k = 0; k < 8; ++k) CHECK(s.add(1 + k, 3 + uint32_t(pick(30)), 4 + pick(400)));
            w.planned_block(s.list, {.modes = {i ? 3 : 2, 2, 2}});
        }
    };
}

// Lengths of every code: the shortest, the longest and any other.
Content all_lengths(bool of_literals) {
    return [=](FrameWriter& w) {
        w.raw_block(3000 + pick(8));
        Blocks b(w, 1 + pick(8));
        for (size_t code = 0; code < (of_literals ? 36 : 53); ++code) {
            const uint32_t least = of_literals ? zfast::kLitBase[code] : zfast::kMatchBase[code];
            const uint32_t extra = (1u << (of_literals ? entropy::LL_BITS[code] : entropy::ML_BITS[code])) - 1;
            for (const uint64_t more : {uint64_t(0), uint64_t(extra), pick(extra + 1)}) {
                const uint64_t offset = 1 + pick(one_in(2) ? 50 : b.at());
                if (of_literals) b.add(std::min<size_t>(least + more, block_max - 3), 3, 3 + offset);
                else b.add(least + more < block_max ? pick(4) : 0, std::min<size_t>(least + more, block_max), 3 + offset);
            }
        }
    };
}

// Copies that overlap themselves or nearly do, to every place within a word of eight bytes.
Content overlaps(uint32_t longest) {
    return [=](FrameWriter& w) {
        w.raw_block(40 + pick(8));
        Blocks b(w);
        for (uint32_t offset = 1; offset <= 24; ++offset)
            for (size_t place = 0; place < 16; ++place)
                b.add(((place - b.at()) & 7) + 8 * one_in(8), 3 + pick(longest), 3 + offset);
    };
}

// Copies from the first bytes of the page.
Content first_bytes(uint32_t longest) {
    return [=](FrameWriter& w) {
        if (one_in(2)) w.raw_block(1 + pick(20));
        Blocks b(w);
        for (int i = 0; i < 700; ++i) {
            const size_t literals = pick(4), at = b.at() + literals;
            if (at) b.add(literals, 3 + pick(longest), 3 + at - pick(one_in(2) ? 1 : std::min<size_t>(at, 20)));
        }
    };
}

// Like sorted numbers of eight bytes: every sequence goes back eight, and most end where a number does.
Content sorted_numbers(uint64_t others) {
    return [=](FrameWriter& w) {
        w.raw_block(8 + (-w.raw.size() & 7));
        Blocks b(w);
        for (int i = 0; i < 4000; ++i) {
            const size_t total = 8 * (1 + pick(one_in(50) ? 400 : 3)) + (others && one_in(others) ? pick(8) : 0);
            const size_t literals = 1 + pick(5);
            b.add(literals, total - literals, i && !one_in(9) ? 1 : 3 + 8);
        }
    };
}

// Blocks with so many sequences of three bytes.
Content sequence_counts(const std::vector<size_t>& counts) {
    return [=](FrameWriter& w) {
        w.raw_block(2000);
        for (const size_t count : counts) {
            Steps s = w.steps();
            while (s.list.size() < count) s.add(count < 1000 ? uint32_t(pick(2)) : 0, 3, one_in(3) ? 1 + pick(3) : 4 + pick(60));
            w.planned_block(s.list);
        }
    };
}

// Blocks of exactly 128 KiB with as many sequences as possible whose literals take extra bits, between so many others.
Content most_extra_bits(size_t others) {
    return [=](FrameWriter& w) {
        w.raw_block(2000);
        Bytes lengthy((block_max - 3 * others) / 19, 1);
        lengthy.resize(lengthy.size() + others);
        std::shuffle(lengthy.begin(), lengthy.end(), rng);
        Steps s = w.steps();
        for (const uint8_t more : lengthy) CHECK(s.add(more ? 16 : 0, 3, 4 + pick(500)));
        CHECK(s.at() <= w.raw.size() + block_max && s.at() + 19 > w.raw.size() + block_max);
        w.planned_block(s.list);
    };
}

// Sequences of 60 to 68 bits: far offsets, long lengths, and tables in which every step to the next state reads the
// most. A block has so few of them that TextPages has room for all lengths.
void most_bits(FrameWriter& w) {
    while (w.raw.size() < 600000) w.raw_block(50000 + pick(70000));
    for (int i = 0; i < 12; ++i) {
        Steps s = w.steps();
        for (uint64_t n = 9 + pick(8); n; --n) {
            const uint64_t literals = 256 << pick(5), match = 128 << pick(5);
            if (s.at() + 2 * (literals + match) > w.raw.size() + block_max) continue;
            CHECK(s.add(uint32_t(literals + pick(literals)), uint32_t(3 + match + pick(match)), (1 << 19) + pick(50000)));
        }
        w.planned_block(s.list, {.modes = {2, 2, 2}, .rare = true});
    }
}

// A last block of more than 128 KiB. The format does not allow it, but libzstd takes some with up to 64 KiB of literals.
void long_block(FrameWriter& w) {
    w.raw_block(2000);
    Steps s = w.steps();
    uint32_t literals = 0;
    for (size_t matches = 0; matches < 120000; matches += s.list.back().match) {
        CHECK(s.add(uint32_t(pick(one_in(20) ? 100 : 7)), 3 + uint32_t(pick(one_in(20) ? 300 : 10)), 4 + pick(2000)));
        literals += s.list.back().literals;
    }
    CHECK(literals < 64 << 10);
    w.planned_block(s.list, {.tail = (64 << 10) - literals - uint32_t(pick(2000))});
}

// Literals of many sizes, as the format can store them.
Content all_literals(int type, int streams) {
    return [=](FrameWriter& w) {
        w.planned_block({}, {.tail = 500, .literal_type = 2});
        for (const uint32_t size : {1, 2, 5, 6, 7, 8, 9, 31, 32, 33, 1000, 1023, 1024, 1025, 4095, 4096, 4097, 16383, 16384, 16385, 40000}) {
            Steps s = w.steps();
            for (uint32_t used = 0; used + 40 < size && one_in(4) == 0;) {
                const uint32_t literals = uint32_t(pick(40));
                if (s.add(literals, 3 + uint32_t(pick(30)), 3 + 1 + pick(w.raw.size()))) used += literals;
            }
            uint32_t used = 0;
            for (const Step& step : s.list) used += step.literals;
            w.planned_block(s.list, {.tail = size - used, .literal_type = type, .streams = streams});
        }
    };
}

// Offsets around `most`, which is the largest one that a kernel can hold, in all uses. The page has `size` bytes. All
// that such a sequence can copy is random. The kernels keep offsets in one word with the lengths. If these are `odd`,
// with one literal and odd matches, an offset that is too large by a bit does not change them.
Content far_offsets(size_t size, size_t most, bool odd = false) {
    return [=](FrameWriter& w) {
        const size_t reach = std::min(size, most) - 300, random = 6000 + pick(8) + size - reach;
        while (w.raw.size() < random) w.raw_block(std::min(random - w.raw.size(), block_max));
        while (w.raw.size() < reach) w.repeated_block(std::min(reach - w.raw.size(), block_max));
        Blocks b(w, 1 + pick(200) + (size - reach) / 500);
        while (size - b.at() > 3) {
            const size_t room = size - b.at(), literals = odd ? 1 : pick(std::min<size_t>(room - 2, 4));
            size_t match = 3 + pick(std::min<size_t>(room - literals - 2, 30));
            if (odd) match = (match - 1) | 1;
            const uint64_t farthest = std::min(b.at() + literals, most);
            const Use use = uses[pick(6)];
            if (one_in(3)) b.add(literals, match, 3 + farthest - pick(one_in(2) ? 14 : 3));
            else b.add(std::min<size_t>(use.literals, literals), match, use.value);
        }
    };
}

using NamedContents = std::vector<std::pair<std::string, Content>>;

// Everything that numbers and strings have in common.
NamedContents planned_contents() {
    NamedContents out;
    const auto add = [&](const std::string& name, const Content& fill) { out.emplace_back(name, fill); };
    for (uint32_t distance = 1; distance < 140; distance += 10)
        add("two uses, from " + std::to_string(distance) + " apart", two_uses(distance, distance + 10, distance % 20 == 1 ? 1 : 30));
    for (const uint64_t others : {0, 40, 4}) add("minus ones, others " + std::to_string(others), minus_ones(others));
    for (const uint64_t fresh : {0, 200, 40, 10, 4, 2, 1})
        for (const uint32_t longest : {1, 10, 200})
            add("any uses, new " + std::to_string(fresh) + ", longest " + std::to_string(longest), any_uses(fresh, longest));
    for (int i = 0; i < 4; ++i) add("small blocks", small_blocks);
    for (int i = 0; i < 64; i += 8)
        for (const bool longer : {false, true}) add("table modes from " + std::to_string(i), table_modes(i, i + 8, longer));
    for (const int blocks : {130, 330}) add("tables of " + std::to_string(blocks) + " blocks", distant_tables(blocks));
    for (const bool of_literals : {false, true}) add(of_literals ? "all literal lengths" : "all match lengths", all_lengths(of_literals));
    for (const uint32_t longest : {1, 6, 30, 400, 3000}) {
        add("overlaps, longest " + std::to_string(longest), overlaps(longest));
        add("first bytes, longest " + std::to_string(longest), first_bytes(longest));
    }
    for (const uint64_t others : {0, 40}) add("sorted numbers, others " + std::to_string(others), sorted_numbers(others));
    std::vector<size_t> counts;
    for (size_t n = 1; n < 260; n += n < 12 || (n > 120 && n < 136) || n > 252 ? 1 : 9) counts.push_back(n);
    add("few sequences", sequence_counts(counts));
    for (const size_t n : {0x7eff, 0x7f00, 0x7f01, 43690}) add(std::to_string(n) + " sequences", sequence_counts({n}));
    for (const size_t n : {0, 24697}) add("most extra bits, others " + std::to_string(n), most_extra_bits(n));
    add("most bits", most_bits);
    for (int type = 0; type < 4; ++type)
        for (const int streams : {1, 4})
            if (type > 1 || streams == 1) add("literals " + std::to_string(type) + ", " + std::to_string(streams) + " streams", all_literals(type, streams));
    return out;
}

// About as many sequences with extra bits as fit into 128 KiB, which are 6898, or more, so that DecodeWave has no room
// for the bits of all. Lengths next to each other differ, so that two that are mixed up have the right sum.
Content many_long_matches(size_t count) {
    return [=](FrameWriter& w) {
        w.raw_block(2000);
        const uint64_t first = pick(2);
        Steps s = w.steps();
        while (s.list.size() < count) CHECK(s.add(0, 35 + uint32_t(s.list.size() + first) % 2, 4 + pick(1900)));
        w.planned_block(s.list, {.literal_type = 0});  // libzstd refuses some others
    };
}

// Blocks that libzstd takes although they have more than 128 KiB. The decoders may leave them to the CPU.
NamedContents too_large_contents() {
    NamedContents out;
    for (const size_t n : {43691, 43692, 43696, 43701}) out.emplace_back(std::to_string(n) + " sequences", sequence_counts({n}));
    for (int i = 0; i < 4; ++i) out.emplace_back("a block of more than 128 KiB", long_block);
    for (const size_t n : {6898, 6899, 6900, 6901, 6901, 6901, 6901, 6901, 6902, 7000})
        out.emplace_back(std::to_string(n) + " long matches", many_long_matches(n));
    return out;
}

// ---- Numbers ----

ma_context* make_context() {
    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = MA_BUFFER_METAL;
    options.memory_limit_bytes = uint64_t(3) << 30;
    ma_context* context = nullptr;
    CHECK(ma_context_create(&options, &context) == MA_OK);
    return context;
}

// What the GPU has decoded
struct Tally {
    Features features;
    size_t pages = 0;
    size_t shared = 0;  // batches with memory that is a part of larger allocations
} numbers, text;

// Small buffers are parts of larger allocations (src/runtime/storage.cpp). There is one for parts of up to 32 KiB
// and one for others up to 256 KiB, both with 64 bytes of padding.
constexpr size_t largest_parts[] = {(32 << 10) - 64, (256 << 10) - 64};

// The first parts of both, so that all others start somewhere behind them. They are zero: a decoder that forgets where
// its own part starts gives the GPU nothing to do, and no garbage.
std::array<BufferPtr, 2> first_parts(ma_context* context) {
    std::array<BufferPtr, 2> out;
    for (size_t i = 0; i < 2; ++i) {
        out[i] = gpu::scratch(context, largest_parts[i], Fill::unfilled);
        std::memset(mutable_data(out[i].get()), 0, largest_parts[i]);
        CHECK(is_scratch_slice(out[i].get()) && !gpu::bind_new(out[i], context).offset);
    }
    return out;
}

// How the caller of a wave behaves.
struct Settings {
    bool gpu = true;
    bool everything = false;     // the GPU has to decode all pages that it can
    double other_us = endless;
    int tasks = 0, regions = 0;  // of the caller
    unsigned wait = 2;           // milliseconds in which the lanes leave all pages to the GPU if it has to decode them
};

// Pages in the order in which a wave gets them, in a file for every type and repetition.
struct Table {
    std::vector<const Page*> pages;
    std::vector<std::unique_ptr<File>> files;
    std::vector<std::pair<const File*, int>> places;  // file and row group of every page

    explicit Table(const std::vector<const Page*>& all) {
        for (const uint32_t width : {8u, 4u})
            for (const bool optional : {false, true}) {
                std::vector<const Page*> some;
                for (const Page* page : all) if (page->width == width && page->optional == optional) some.push_back(page);
                if (some.empty()) continue;
                files.push_back(std::make_unique<File>(width == 8 ? fast::PT_INT64 : fast::PT_INT32, optional, some));
                for (size_t k = 0; k < some.size(); ++k) places.emplace_back(files.back().get(), int(k));
                pages.insert(pages.end(), some.begin(), some.end());
            }
    }
};

[[noreturn]] void report(const Page& page, const uint8_t* found, const uint8_t* expected, size_t bytes, const char* by) {
    const auto [a, b] = std::mismatch(found, found + bytes, expected);
    std::fprintf(stderr, "%s, %zu bytes of %u, %s, decoded by the %s: byte %td is %u, not %u\n", page.frame.name.c_str(),
                 bytes, page.width, page.optional ? "optional" : "required", by, a - found, *a, *b);
    std::exit(1);
}

// Decodes all pages with one wave and checks them. Returns how many of them the GPU decoded, or nothing if the lanes
// did not leave it all that it has to decode.
std::optional<size_t> try_decode(ma_context* context, const Table& table, const std::string& name, const Settings& settings) {
    // Every page has bytes around it that must stay as they are.
    std::vector<size_t> at;
    size_t size = 32;
    for (const Page* page : table.pages) {
        at.push_back(size);
        size += page->rows() * page->width + 20 + 4 * pick(4);
    }
    Bytes host(size, poison);
    const auto before = first_parts(context);
    const BufferPtr device = gpu::scratch(context, size, Fill::unfilled);
    std::memset(mutable_data(device.get()), poison, size);
    const bool shared = is_scratch_slice(device.get());
    CHECK(shared == (size <= largest_parts[1]) && (!shared || gpu::bind_new(device, context).offset));
    const uint64_t address = settings.gpu ? gpu::address(device.get(), context) : 0;
    std::vector<MTL::Buffer*> resources;
    if (settings.gpu) resources.push_back(gpu::resource(device.get(), context));

    std::vector<het::PageJob> jobs;
    for (size_t i = 0; i < table.pages.size(); ++i) {
        const Page& page = *table.pages[i];
        const auto [file, row_group] = table.places[i];
        het::PageJob job = het::page_job(file->reader, row_group, 0, page.width, host.data(), address);
        CHECK(job.stored && job.bytes == page.rows() * page.width && job.optional == page.optional);
        job.host = host.data() + at[i];
        if (settings.gpu) job.gpu = address + at[i];
        jobs.push_back(job);
    }

    std::vector<uint32_t> cleared(100000, 7);
    std::vector<std::atomic<int>> seen(size_t(settings.tasks) + 1);
    std::atomic<int64_t> nulls{0};
    announce("the GPU decodes " + name, patience);
    {
        het::DecodeWave wave(context, std::move(jobs), resources, settings.other_us, [&](const het::PageJob&, fast::RowGroupPages&) {
            ++nulls;
            return true;
        });
        for (int i = 0; i < settings.regions; ++i) wave.zero(cleared.data(), cleared.size() * 4);
        std::atomic<int> next{0};
        wave.run(settings.everything ? parallel::hardware_lanes() : settings.tasks ? 4 : 0, [&](unsigned) {
            // The GPU gets another batch only a little later. Until then no lane is free for the pages in it.
            for (unsigned i = 0; i < 10 * settings.wait && settings.everything; ++i) {
                wave.poll();
                usleep(100);
            }
            for (int task; (task = wave.next(next, settings.tasks)) < settings.tasks;) ++seen[size_t(task)];
        });
        CHECK(wave.finish());
    }
    announce("results of " + name);
    CHECK(nulls == std::count_if(table.pages.begin(), table.pages.end(), [](const Page* page) { return page->null; }));
    for (int task = 0; task < settings.tasks; ++task) CHECK(seen[size_t(task)] == 1);
    for (const uint32_t v : cleared) CHECK(v == (settings.regions ? 0u : 7u));

    const uint8_t* const rebuilt = mutable_data(device.get());
    size_t by_gpu = 0, end = 0;
    bool all = true;
    Features features;
    for (size_t i = 0; i <= table.pages.size(); ++i) {
        const size_t begins = i < table.pages.size() ? at[i] : size;
        for (size_t k = end; k < begins; ++k)
            if (host[k] != poison || rebuilt[k] != poison) {
                std::fprintf(stderr, "%s: written %zu bytes after %s\n", name.c_str(), k - end,
                             i ? table.pages[i - 1]->frame.name.c_str() : "nothing");
                std::exit(1);
            }
        if (i == table.pages.size()) break;
        const Page& page = *table.pages[i];
        const size_t bytes = page.rows() * page.width;
        end = begins + bytes;
        const uint8_t* const expected = page.frame.raw->data() + page.frame.raw_len - bytes;
        // Whoever did not decode a page has not written to it, except that the GPU may have begun.
        const auto written = [&](const uint8_t* at) { return std::any_of(at, at + bytes, [](uint8_t b) { return b != poison; }); };
        const bool on_host = !settings.gpu || written(host.data() + begins);
        const uint8_t* const found = (on_host ? host.data() : rebuilt) + begins;
        if (std::memcmp(found, expected, bytes)) report(page, found, expected, bytes, on_host ? "CPU" : "GPU");
        if (on_host && settings.everything && page.for_gpu) {
            if (settings.wait > 1000) std::fprintf(stderr, "%s: the GPU did not decode %s\n", name.c_str(), page.frame.name.c_str());
            all = false;
        }
        if (on_host || !written(found)) continue;  // a page of nothing but poison does not tell who decoded it
        ++by_gpu;
        features.add(page.features);
    }
    if (!all) return {};
    numbers.features.add(features);
    numbers.pages += by_gpu;
    numbers.shared += by_gpu && shared;
    return by_gpu;
}

// The same until the GPU gets all of these pages. The lanes of a busy machine may be faster and have to wait longer.
size_t decode(ma_context* context, const Table& table, const std::string& name, Settings settings) {
    for (const auto random = rng;; settings.wait *= 4) {
        if (const auto by_gpu = try_decode(context, table, name, settings)) return *by_gpu;
        CHECK(settings.wait <= 1000);
        rng = random;
    }
}

// The memory of a batch suits usual pages. Raw pages, which need little, make up for others that need more.
class Room {
    int64_t blocks_ = 0, tables_ = 0, literals_ = 0;  // what the pages need more than there is for them
  public:
    void add(const Page& page) {
        blocks_ += int64_t(page.features.blocks) - 4;
        tables_ += int64_t(page.features.with_sequences) - 2;
        literals_ += int64_t(page.features.unpacked) - int64_t(std::min(page.frame.raw_len, page.frame.frame.size()));
    }
    size_t raw_pages(size_t pages) const {
        return size_t(std::max({int64_t(1), 40 - int64_t(pages), blocks_ / 3 + 1, tables_ / 2 + 1, literals_ / 100000 + 1}));
    }
    // One that has enough bytes if there are as many as needed.
    Page raw_page(size_t pages, bool optional) const {
        const size_t least = size_t(std::max<int64_t>(literals_ / int64_t(raw_pages(pages)), 0)) + 512;
        const size_t rows = std::max<size_t>(least / 4, optional ? 8192 : 1);
        Bytes data = optional ? levels(rows) : Bytes();
        for (size_t i = 0; i < 4 * rows; ++i) data.push_back(uint8_t(rng()));
        FrameWriter w;
        for (auto at = data.begin(); at != data.end();) {
            const auto end = at + std::min(data.end() - at, ptrdiff_t(block_max));
            w.raw_block(Bytes(at, end));
            at = end;
        }
        return {w.finish("raw page"), 4, optional};
    }
};

// Decodes pages of numbers with the CPU alone, and with the GPU as far as it can.
void check_numbers(ma_context* context, const std::string& name, const Pages& all) {
    // The GPU skips levels in all pages of a batch or in none.
    for (const bool optional : {false, true}) {
        std::vector<const Page*> same;
        for (const Page& page : all) if (page.optional == optional) same.push_back(&page);
        for (size_t first = 0; first < same.size();) {
            std::vector<const Page*> pages;
            Room room;
            for (size_t bytes = 0; first < same.size() && bytes < 40 << 20; ++first) {
                Room more = room;
                more.add(*same[first]);
                if (!pages.empty() && pages.size() + 1 + more.raw_pages(pages.size() + 1) > most_pages) break;
                room = more;
                pages.push_back(same[first]);
                bytes += same[first]->frame.raw_len;
            }
            const size_t others = room.raw_pages(pages.size()), possible = most_pages - pages.size();
            Page other = room.raw_page(pages.size(), optional);
            other.for_gpu = others <= possible;  // a single page of very many blocks can take their place
            pages.insert(pages.end(), std::min(others, possible), &other);
            const Table table(pages);
            decode(context, table, name, {.gpu = false});
            decode(context, table, name, {.everything = true});
        }
    }
}

// Decodes any of the pages in one wave. The scheduler decides how both sides share them, unless the caller is busy.
// Returns how many the GPU decoded.
size_t check_mixture(ma_context* context, const Pages& all) {
    std::vector<const Page*> pages;
    size_t bytes = 0;
    for (uint64_t count = 40 + pick(700); count && bytes < 60 << 20; --count) {
        pages.push_back(&all[pick(all.size())]);
        bytes += pages.back()->frame.raw_len;
    }
    const Table table(pages);
    size_t by_gpu = decode(context, table, "mixed pages", {});
    for (int i = 0; i < 3; ++i)
        by_gpu += decode(context, table, "mixed pages", {.other_us = double(pick(16000)), .tasks = int(pick(3)) * 100, .regions = int(pick(3))});
    return by_gpu;
}

// ---- Text ----

// Whether the GPU must decode the sequences of a page of text. The memory for a batch has room for one block more
// than every 8 KiB of a page, for four of them, and for long sequences if they are rare.
bool text_for_gpu(const Page& page) {
    const Features& f = page.features;
    return f.most_sequences <= block_max / 3 && !f.many_long && f.with_sequences <= page.frame.frame.size() / 8192 + 4 &&
           f.largest_value < 1 << MA_TEXT_VALUE_BITS;
}

// A page of text with these contents. It gets as many raw bytes as the GPU's memory for its blocks depends on.
Page make_text(const std::string& name, const Content& content) {
    Page page = make_page(name, 1, false, [&](FrameWriter& w) {
        content(w);
        for (size_t i = w.blocks(); i > 4; --i) w.raw_block(8 << 10);
    });
    page.for_gpu = text_for_gpu(page);
    return page;
}

// Decodes text with all lanes, which first give the GPU some milliseconds, and notes which pages it did.
void decode_text(ma_context* context, const File& file, const std::vector<const Page*>& pages, const std::string& name,
                   unsigned wait, double latency, std::vector<uint8_t>& by_gpu) {
    std::vector<std::atomic<int>> seen(pages.size());
    announce("the GPU decodes " + name, patience);
    het::TextPages text(context, file.reader, 0, latency);
    parallel::run_lanes(parallel::hardware_lanes(), [&](unsigned) {
        text.prepare();
        usleep(wait * 1000);
        text.run(
            [&](const fast::RowRange& rows, het::TextPages::Text& out) {
                const Case& c = pages[size_t(rows.group)]->frame;
                size_t checked = 0;
                for (; out.next(); checked = out.size()) {
                    CHECK(out.size() <= c.raw_len);
                    if (!std::memcmp(out.data() + checked, c.raw->data() + checked, out.size() - checked)) continue;
                    const auto [a, b] = std::mismatch(out.data() + checked, out.data() + out.size(), c.raw->data() + checked);
                    std::fprintf(stderr, "text, %s: byte %td of %zu is %u, not %u\n", c.name.c_str(), a - out.data(), c.raw_len, *a, *b);
                    std::exit(1);
                }
                if (!out.complete()) return false;
                CHECK(out.size() == c.raw_len);
                by_gpu[size_t(rows.group)] = 1;
                ++seen[size_t(rows.group)];
                return true;
            },
            [&](const fast::RowRange& rows) { ++seen[size_t(rows.group)]; });
    });
    announce("results of " + name);
    for (const auto& times : seen) CHECK(times == 1);
}

// Decodes the text of a file with the GPU as far as it can, and then with both sides at once.
void check_text(ma_context* context, const std::string& name, std::vector<const Page*> pages) {
    for (size_t i = 0; pages.size() < 16; ++i) pages.push_back(pages[i]);  // the least that the GPU gets
    const File file(fast::PT_BYTE_ARRAY, one_in(2), pages);
    const auto before = first_parts(context);

    // The lanes read a page on their own if the GPU is not done in time. They wait longer until that is not so.
    std::vector<uint8_t> by_gpu;
    for (unsigned wait = 2;; wait *= 4) {
        by_gpu.assign(pages.size(), 0);
        decode_text(context, file, pages, name, wait, 0, by_gpu);
        bool done = true;
        for (size_t i = 0; i < pages.size(); ++i) {
            if (!pages[i]->for_gpu || by_gpu[i]) continue;
            if (wait > 1000) std::fprintf(stderr, "%s: the GPU did not decode %s\n", name.c_str(), pages[i]->frame.name.c_str());
            done = false;
        }
        if (done) break;
        CHECK(wait <= 1000);
    }
    Features batch;
    size_t stored = 0;
    for (size_t i = 0; i < pages.size(); ++i) {
        batch.add(pages[i]->features);
        stored += pages[i]->frame.frame.size();
        if (!by_gpu[i]) continue;
        text.features.add(pages[i]->features);
        ++text.pages;
    }
    // One of the decoder's two buffers has the pages, the other one tables, records and lists of long sequences.
    text.shared += std::max(stored + 20000, 3000 * batch.with_sequences + 5 * batch.sequences) < largest_parts[1];
    decode_text(context, file, pages, name, 0, one_in(2) ? 0 : 6000, by_gpu);
}

// The same in files of up to `most` pages.
void check_text(ma_context* context, const std::string& name, const Pages& all, size_t most) {
    for (size_t first = 0; first < all.size(); first += most) {
        std::vector<const Page*> pages;
        for (size_t i = first; i < std::min(first + most, all.size()); ++i) pages.push_back(&all[i]);
        check_text(context, name, pages);
    }
}

// ---- Other pages ----

Content random_blocks(size_t size) {
    return [=](FrameWriter& w) { w.fill_to(size); };
}

// Pages with any number of rows from `first` on.
Pages small_pages(uint32_t first, uint32_t last) {
    Pages out;
    for (uint32_t rows = first; rows < last; ++rows)
        out.push_back(make_page(std::to_string(rows) + " rows", 4, false, random_blocks(4 * rows)));
    return out;
}

// Pages that begin with short sequences, with and without levels. The others are no longer than that.
Pages short_pages(int count) {
    Pages out;
    for (int i = 0; i < count; ++i) out.push_back(make_page("a short page", one_in(2) ? 8 : 4, i % 4 == 0, short_sequences));
    return out;
}

// Random pages, and some that end near the end of a window.
Pages random_pages(int count) {
    Pages out;
    for (int i = 0; i < count; ++i) {
        const bool optional = one_in(2);
        const size_t size = one_in(4) ? 1024 * (1 + pick(100)) - 12 + 4 * pick(7) : 4 * (1 + pick(25000));
        out.push_back(make_page("random page " + std::to_string(i), one_in(2) ? 8 : 4, optional, random_blocks(size)));
    }
    return out;
}

// Pages whose first block has nothing but the levels, which the next one repeats from its first word on.
Pages repeated_levels() {
    Pages out;
    for (uint32_t literals = 0; literals < 8; ++literals)
        for (uint32_t offset = 1; offset <= 8 + literals; ++offset) {
            FrameWriter w;
            w.raw_block(levels(8192));
            w.planned_block({{literals, uint32_t(3 + pick(3000)), 3 + offset}});
            w.fill_to(8 + 8192 * 4);
            out.push_back({w.finish("repeated levels"), 4, true});
        }
    return out;
}

// Pages of about 1 to 2 MiB with the largest offsets that the GPU can use, and with larger ones for the CPU.
Pages far_pages() {
    Pages out;
    constexpr size_t mib = 1 << 20;
    for (const size_t more : {0, 0, 0, 8, 8, 16, 1000, 1 << 18, 1 << 20})
        for (const bool optional : {false, true})
            out.push_back(make_page("far offsets", one_in(2) ? 8 : 4, optional, far_offsets(mib + more + 8 * optional, mib - 4)));
    for (const size_t more : {8, 1000, 1 << 20})
        out.push_back(make_page("offsets that are too far", 8, false, far_offsets(mib + more, 2 * mib, true)));
    return out;
}

// Valid pages that only libzstd decodes: two frames, a frame with one next to it that has no content, or one with a
// checksum.
Pages other_frames(Compressor* compressor, size_t count) {
    Pages out;
    const auto random = [](size_t size) {
        FrameWriter w;
        w.fill_to(size);
        return w.finish("unusual frames");
    };
    for (size_t i = 0; i < count; ++i) {
        const size_t size = 8 * (2 + pick(3000));
        const uint64_t kind = i % (compressor ? 4 : 3);
        if (kind == 3) {
            out.push_back({compressor->make("checksum", make_data(4, size), {{ZSTD_c_checksumFlag, 1}}, false), 8, false, {}, false});
            continue;
        }
        Case c = random(kind ? size : 1 + pick(size - 1));
        Bytes other;
        if (kind) {
            const Bytes ignored(pick(100), uint8_t(rng()));
            append(other, ZSTD_MAGIC_SKIPPABLE_START + pick(16), 4);
            append(other, ignored.size(), 4);
            append(other, ignored);
        } else {
            const Case more = random(size - c.raw_len);
            other = more.frame;
            append(*c.raw, *more.raw);
            c.raw_len = size;
        }
        if (kind == 2) std::swap(c.frame, other);
        append(c.frame, other);
        out.push_back({std::move(c), 8, false, {}, false});
    }
    return out;
}

// Pages with levels and others without, which the GPU gets in different batches. In some of them a value is missing
// and the levels take its four bytes more: only they tell that this is not a page without nulls.
void check_levels(ma_context* context) {
    const Page required = Room().raw_page(200, false), optional = Room().raw_page(200, true);
    FrameWriter w;
    w.raw_block({8, 0, 0, 0, 0x90, 0x4E, 1, 2, 0, 0x90, 0x4E, 1});  // 5000 values, a null and 5000 values
    w.raw_block(40000);
    const Page null{w.finish("a null"), 4, true, {}, false, true};
    std::vector<const Page*> pages(200, &required);
    pages.insert(pages.end(), 200, &optional);
    for (const size_t i : {200, 201, 333, 399}) pages[i] = &null;
    const Table table(pages);
    decode(context, table, "pages with and without levels", {.gpu = false});
    decode(context, table, "pages with and without levels", {.everything = true});
}

// The GPU works on a page step by step, and gets none that could take it long.
void check_large_pages(ma_context* context) {
    const Page small = Room().raw_page(40, false);
    const auto repeated = [](size_t size) {
        FrameWriter w;
        while (w.raw.size() < size) w.repeated_block(std::min(size - w.raw.size(), block_max), 0);
        return Page{w.finish("a repeated byte"), 8, false};
    };
    const Page fits = repeated(largest_page), large = repeated(largest_page + 8);
    std::vector<const Page*> pages(40, &small);
    pages.insert(pages.end(), {&fits, &large, &fits, &large});
    CHECK(decode(context, Table(pages), "large pages", {.everything = true}) == 42);
}

// Pages of numbers that libzstd's compressor made of data with typical patterns.
Pages compressed_pages(Compressor& compressor, size_t count) {
    Pages out;
    for (size_t i = 0; i < count; ++i) {
        const uint32_t width = one_in(2) ? 8 : 4;
        const bool optional = one_in(2);
        const size_t rows = (optional ? 8192 : 1) + pick(one_in(20) ? 260000 : 30000);
        Bytes data = optional ? levels(rows) : Bytes();
        append(data, make_data(i % data_kinds, rows * width));
        out.push_back({compressor.make("data " + std::to_string(i % data_kinds), data, some_settings(), false), width, optional});
    }
    return out;
}

// Strings behind their lengths, as Parquet stores them: words, names or random characters, short or long, and some
// of them again and again.
Bytes make_strings(size_t size) {
    const uint64_t kind = 8 + pick(3), longest = uint64_t(1) << (1 + pick(14)), again = pick(4);
    std::vector<Bytes> before;
    Bytes out;
    while (out.size() < size) {
        if (before.empty() || pick(4) >= again) before.push_back(make_data(kind, 1 + pick(longest)));
        const Bytes& next = before[pick(before.size())];
        append(out, next.size(), 4);
        append(out, next);
    }
    out.resize(size);
    return out;
}

Pages compressed_text(Compressor& compressor, size_t count) {
    Pages out;
    for (size_t i = 0; i < count; ++i) {
        const size_t size = 1 + pick(i % 30 == 0 ? 4 << 20 : one_in(3) ? 3000 : 400000);
        const uint64_t kind = 8 + pick(data_kinds - 8);
        const Bytes data = one_in(3) ? make_data(kind, size) : make_strings(size);
        out.push_back({compressor.make("text", data, some_settings(), false), 1, false});
        out.back().for_gpu = text_for_gpu(out.back());
    }
    return out;
}
} // namespace

int main(int argc, char** argv) {
    signal(SIGALRM, hung);
    Compressor compressor;
    const bool have_compressor = compressor.open(argc > 1 ? argv[1] : nullptr);
    if (!have_compressor) std::printf("no compressor: only written frames are checked\n");
    const int rounds = argc > 2 ? std::atoi(argv[2]) : 1, first = argc > 3 ? std::atoi(argv[3]) : 0;
    ma_context* const context = make_context();
    for (int round = first; round < first + rounds; ++round) {
        rng.seed(uint64_t(round));
        const NamedContents contents = planned_contents(), too_large = too_large_contents();
        Pages all;
        const auto check = [&](const std::string& name, Pages pages) {
            check_numbers(context, name, pages);
            std::move(pages.begin(), pages.end(), std::back_inserter(all));
        };
        Pages pages;
        for (const auto& [name, content] : contents)
            for (const bool optional : {false, true}) pages.push_back(make_page(name, one_in(2) ? 8 : 4, optional, content));
        check("planned pages", std::move(pages));
        pages.clear();
        for (const auto& [name, content] : too_large) {
            pages.push_back(make_page(name, one_in(2) ? 8 : 4, false, content));
            pages.back().for_gpu = false;
        }
        check("too large blocks", std::move(pages));
        // All sizes up to a little more than a window of the kernel, which has 1024 bytes. The pages of a wave are so
        // small together that their memory is a part of a larger allocation.
        for (const uint32_t rows : {1, 88, 175}) check("small pages", small_pages(rows, rows + 87));
        check("short pages", short_pages(600));
        check("random pages", random_pages(200));
        check("repeated levels", repeated_levels());
        check("far offsets", far_pages());
        check_levels(context);
        check_large_pages(context);
        const Pages unusual = other_frames(have_compressor ? &compressor : nullptr, 40);
        check("unusual frames", unusual);
        if (have_compressor) check("compressed pages", compressed_pages(compressor, 200));
        for (int i = 0; i < 3; ++i) check_mixture(context, all);
        CHECK(!check_mixture(context, unusual));

        pages.clear();
        for (const auto& [name, content] : contents) pages.push_back(make_text(name, content));
        check_text(context, "planned text", pages, 100);
        pages.clear();
        for (const auto& [name, content] : too_large) {
            pages.push_back(make_text(name, content));
            pages.back().for_gpu = false;
        }
        check_text(context, "text with too large blocks", pages, 100);
        pages.clear();
        for (uint32_t size = 1; size <= 160; ++size) pages.push_back(make_text(std::to_string(size) + " bytes", random_blocks(size)));
        check_text(context, "short text", pages, 16);
        pages.clear();
        for (int i = 0; i < 100; ++i) pages.push_back(make_text("text of short sequences", short_sequences));
        check_text(context, "text of short sequences", pages, 100);
        pages.clear();
        for (int i = 0; i < 60; ++i) pages.push_back(make_text("random text " + std::to_string(i), random_blocks(1 + pick(100000))));
        check_text(context, "random text", pages, 60);
        // So much text that the GPU gets a second batch
        FrameWriter w;
        for (int i = 0; i < 8; ++i) w.raw_block(block_max);
        const Page large{w.finish("1 MiB"), 1, false};
        std::vector<const Page*> many(90, &large);
        for (const Page& page : pages) many.insert(many.begin() + ptrdiff_t(pick(many.size())), &page);
        check_text(context, "much text", many);
        pages.clear();
        constexpr size_t mib = 1 << 20;
        for (const size_t more : {0, 1, 8, 5000}) pages.push_back(make_text("far offsets", far_offsets(4 * mib + more, 4 * mib - 4)));
        for (const size_t more : {1, 5000}) pages.push_back(make_text("offsets that are too far", far_offsets(4 * mib + more, 8 * mib, true)));
        check_text(context, "text with far offsets", pages, 100);
        check_text(context, "unusual frames", unusual, 40);
        if (have_compressor) check_text(context, "compressed text", compressed_text(compressor, 100), 50);
        if (rounds > 1) std::printf("round %d passed\n", round);
    }
    ma_context_release(context);
    announce("what the GPU has decoded");
    CHECK(numbers.features.complete(1 << 20) && numbers.shared);
    CHECK(text.features.complete(1 << MA_TEXT_VALUE_BITS) && text.shared);
    std::printf("zstd_gpu: the GPU decoded %zu pages of numbers and %zu of text like libzstd\n", numbers.pages, text.pages);
    return 0;
}
