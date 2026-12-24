// The Zstd decoder for Parquet pages (src/parquet/zstd_fast.hpp) against libzstd, byte for byte.
//
//     ma_zstd_fast_test [library with libzstd's compressor] [rounds]
//
// Valid frames come from zstd_frames.hpp: from a writer that combines the features of the format freely, and
// from libzstd's compressor with many settings. Arrow C++ exports that compressor; without it only the written
// frames are checked. Damaged frames must not crash or hang the decoder or make it touch memory outside the
// output, and it may only accept those that libzstd accepts, with the same result. Every round has its own
// frames.
#include "zstd_fast.hpp"

#include <cstdio>

#if defined(__aarch64__)
#include "zstd_frames.hpp"

// An internal function of libzstd that reads the weights of a Huffman code.
extern "C" size_t HUF_readStats(uint8_t* weights, size_t capacity, uint32_t* ranks, uint32_t* symbols, uint32_t* log,
                                const void* src, size_t size);

namespace {
using namespace zstd_frames;

// Bytes around every output that must stay as they are. The address sanitizer watches that memory itself.
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define MA_TEST_GUARD 0
#endif
#endif
#ifndef MA_TEST_GUARD
#define MA_TEST_GUARD 4096
#endif
constexpr size_t guard = MA_TEST_GUARD;

Bytes guarded(size_t n) { return Bytes(std::max<size_t>(n, 1) + 2 * guard, 0xA5); }
bool intact(const Bytes& output) {
    size_t changed = 0;
    for (size_t i = 0; i < guard; ++i) changed += output[i] != 0xA5 || output[output.size() - 1 - i] != 0xA5;
    return !changed;
}

size_t accepted = 0, damaged_accepted = 0, damaged_total = 0;

// Decodes the cases in their order, so that neighbours share the two lanes, and checks every one.
void decode(const std::vector<const Case*>& cases) {
    struct Buffers { Bytes input, output; };
    std::vector<Buffers> buffers(cases.size());
    size_t started = 0, finished = 0;
    zfast::decode_frames(
        [&](zfast::Lane& lane, zfast::Frame& frame) {
            if (started == cases.size()) return false;
            const Case& c = *cases[started];
            Buffers& b = buffers[started];
            announce(c.name);
            b.output = guarded(c.raw_len - c.strip);
            const uint8_t* src;
            if (one_in(4)) {
                uint8_t* const p = lane.input(c.frame.size());
                CHECK(p);
                std::copy(c.frame.begin(), c.frame.end(), p);
                src = p;
            } else {
                b.input.assign(zfast::kFrontPad + c.frame.size() + zfast::kBackPad, uint8_t(one_in(2) ? 0 : rng()));
                std::copy(c.frame.begin(), c.frame.end(), b.input.begin() + zfast::kFrontPad);
                src = b.input.data() + zfast::kFrontPad;
            }
            frame = {src, c.frame.size(), b.output.data() + guard, c.raw_len, c.strip, int64_t(started++)};
            return true;
        },
        [&](const zfast::Frame& frame, bool ok, const uint8_t* header) {
            const Case& c = *cases[size_t(frame.tag)];
            Buffers& b = buffers[size_t(frame.tag)];
            announce(c.name);
            CHECK(intact(b.output));
            if (ok) {
                CHECK(c.raw);
                CHECK(std::equal(header, header + c.strip, c.raw->begin()));
                CHECK(std::equal(c.raw->begin() + c.strip, c.raw->end(), frame.dst));
                ++accepted;
            } else {
                CHECK(!c.required);
            }
            b = {};
            ++finished;
        });
    CHECK(finished == cases.size());
}

// A lane keeps its tables from one frame to the next. The second frame relies on those of the first one, which
// makes it invalid.
void check_leftovers() {
    for (int i = 0; i < 300; ++i) {
        FrameWriter w;
        w.compressed_block(Style(i % int(Style::repeat)), 1 + pick(300));
        w.compressed_block(Style::repeat, 1 + pick(300));
        const Case whole = w.finish("whole frame " + std::to_string(i));
        const Case rest = w.finish("without its first block " + std::to_string(i), Defect::missing_block);
        decode({&whole});
        decode({&rest});
    }
}

// Frames that promise more sequences than they have bits or literals for, or than the page has room for, so that
// the decoder runs as far as it can before it looks.
std::vector<Case> greedy_cases() {
    // `n` states for one symbol, the others for another one.
    const auto two = [](uint32_t log, uint32_t a, int n, uint32_t b) {
        std::vector<int> count(std::max(a, b) + 1);
        count[a] = n;
        count[b] = (1 << log) - n;
        return Fse(log, count);
    };
    // Bits that are all set lead to the rare symbol again and again.
    const auto rare = [](uint32_t log, uint32_t symbol) {
        std::vector<int> count(symbol + 1);
        count[0] = (1 << log) - 1;
        count[symbol] = -1;
        return Fse(log, count);
    };
    std::vector<Case> cases;
    const auto add_block = [&](size_t room, const Bytes& block) {
        Case c;
        c.name = "greedy " + std::to_string(cases.size());
        append(c.frame, 0xFD2FB528u, 4);
        append(c.frame, 10 << 11, 2);  // a window of 1 MiB, no content size
        for (uint64_t i = 0; i < 5; ++i) append(c.frame, 1 << 1 | block_max << 3 | i << 24, 4);
        append(c.frame, 1 | 2 << 1 | block.size() << 3, 3);
        append(c.frame, block);
        c.raw_len = 5 * block_max + room;
        c.raw = reference(c.frame, c.raw_len);
        cases.push_back(std::move(c));
    };
    const auto add = [&](size_t room, uint64_t literals, const Fse& ll, const Fse& of, const Fse& ml,
                         const Bytes& bits) {
        Bytes block;
        append(block, (literals > 1) | 3 << 2 | literals << 4, 4);  // one stored byte, or many equal ones
        append(block, 255 + ((40000 - 0x7f00) << 8), 3);
        block.push_back(2 << 6 | 2 << 4 | 2 << 2);
        for (const Fse* t : {&ll, &of, &ml}) append(block, t->description());
        append(block, bits);
        add_block(room, block);
    };
    // Zeros in front of the bits lead to the rare symbols, which take the most bits.
    add(1000000, 60000, two(9, 1, 1, 2), two(8, 17, 1, 18), two(9, 40, 1, 41), {0, 0, 0, 0, 0, 1});
    for (int i = 0; i < 40; ++i) {
        Bytes bits(5000 + 4000 * (i % 2));
        for (uint8_t& b : bits) b = uint8_t(rng()) | 1;
        const Fse lengths = i % 2 ? two(6, 15, 32, 25) : two(5, 14, 1, 15);
        add(1000000, 1, lengths, two(5, 5, 20, 6), two(5, 0, 20, 1), bits);
    }
    // The longest sequences that each loop takes.
    for (int i = 0; i < 60; ++i)
        add(500 + pick(300), 100000, rare(9, i % 3 == 2 ? 25 : 15), rare(8, 5), two(9, 0, 1, i % 3 ? 41 : 13),
            Bytes(9000, 0xff));
    // Literals said to be stored far beyond the end of the frame: a code of two symbols and four streams.
    Bytes block = huffman_header(2, true, 100000, (1 << 18) - 1);
    append(block, {128, 0x10, 1, 0, 1, 0, 1, 0, 0xff, 0xff, 0xff, 0xff, 0xff});
    add_block(100000, block);
    return cases;
}

// The literals of a block without the rest of the decoder, in memory that ends where they end.
void check_literals() {
    for (int i = 0; i < 6000; ++i) {
        announce("literals " + std::to_string(i));
        const Huffman huffman(2 + uint32_t(pick(one_in(2) ? 128 : 12)));
        Bytes literals(1 + pick(size_t(8) << pick(14)));
        for (uint8_t& b : literals) b = huffman.table[pick(huffman.table.size())];
        size_t n = literals.size();
        const bool four = n >= 6 && !(n < 1000 && one_in(2));
        Bytes content = huffman.description();
        if (four) {
            const size_t part = (n + 3) / 4;
            Bytes streams;
            for (size_t k = 0; k < 4; ++k) {
                const Bytes s = huffman.encode(literals.data() + k * part, k < 3 ? part : n - 3 * part);
                if (k < 3) append(content, s.size(), 2);
                append(streams, s);
            }
            append(content, streams);
        } else {
            append(content, huffman.encode(literals.data(), n));
        }
        const uint64_t damage = pick(6);
        const size_t place = pick(one_in(2) ? content.size() : std::min<size_t>(content.size(), 80));
        if (damage == 0) content[place] ^= uint8_t(1 << pick(8));
        if (damage == 1) content.resize(1 + place);
        if (damage == 2) n = 1 + pick(one_in(2) ? 8 : 2 * n);

        // The smallest headers that a frame and its first block can have in front of them.
        Bytes frame = {0x28, 0xb5, 0x2f, 0xfd, 0, 7 << 3};
        Bytes section = huffman_header(2, four, n, content.size());
        if (section.empty()) continue;
        const size_t before = frame.size() + 3 + section.size();
        append(section, content);
        append(frame, 1 | 2 << 1 | (section.size() + 1) << 3, 3);
        append(frame, section);
        Bytes whole = frame;
        whole.push_back(0);  // no sequences
        const std::optional<Bytes> expected = reference(whole, n);
        CHECK(damage <= 2 || (expected && *expected == literals));

        frame.shrink_to_fit();
        Bytes out = guarded(n);
        entropy::CpuHuffTable table;
        const bool ok = entropy::decode_huff_block_cpu(frame.data() + before, uint32_t(content.size()),
                                                       out.data() + guard, uint32_t(n), four, true, table);
        // libzstd does not always notice bits that are left over, so it accepts more than this decoder.
        CHECK(ok ? expected.has_value() : damage <= 2);
        if (ok) CHECK(std::equal(expected->begin(), expected->end(), out.begin() + guard));
        CHECK(intact(out));
    }
}

// ---- Compressed frames ----

std::vector<Case> compressed_cases(Compressor& compressor) {
    std::vector<Case> cases;
    auto add = [&](uint64_t kind, size_t size, const Compressor::Settings& settings) {
        cases.push_back(compressor.make("data " + std::to_string(kind), make_data(kind, size), settings, one_in(3)));
    };
    const auto level = [](int n) { return Compressor::Settings{{ZSTD_c_compressionLevel, n}}; };
    for (int n = -6; n <= 22; ++n)
        for (uint64_t kind = 0; kind < data_kinds; ++kind)
            add(kind, pick(n > 18 ? 40000 : 300000), level(n < 0 ? n * n * -3 : n));
    for (size_t size = 0; size < 300; ++size) add(pick(data_kinds), size, level(int(1 + pick(12))));
    for (const size_t blocks : {1, 2, 9})
        for (const size_t more : {-1, 0, 1})
            for (uint64_t kind = 0; kind < data_kinds; ++kind) add(kind, blocks * block_max + more, level(3));
    for (int i = 0; i < 400; ++i) {
        Compressor::Settings settings = {{ZSTD_c_compressionLevel, int(1 + pick(9))},
                                         {ZSTD_c_contentSizeFlag, int(pick(2))},
                                         {ZSTD_c_checksumFlag, int(one_in(8))},
                                         {ZSTD_c_windowLog, int(10 + pick(12))}};
        const std::pair<ZSTD_cParameter, int> optional[] = {{ZSTD_c_strategy, int(1 + pick(9))},
                                                            {ZSTD_c_minMatch, int(3 + pick(5))},
                                                            {ZSTD_c_targetLength, int(pick(200))},
                                                            {ZSTD_c_searchLog, int(1 + pick(6))},
                                                            {ZSTD_c_enableLongDistanceMatching, 1},
                                                            {ZSTD_c_literalCompressionMode, int(pick(3))},
                                                            {ZSTD_c_targetCBlockSize, int(1340 + pick(3000))}};
        for (const auto& o : optional) if (one_in(3)) settings.push_back(o);
        add(pick(data_kinds), pick(one_in(8) ? 1500000 : 200000), settings);
    }
    return cases;
}

// ---- Damage ----

Case damaged(const Case& from) {
    Case c = from;
    c.name += ", damaged";
    c.required = false;
    Bytes& f = c.frame;
    // Half of the damage goes to the front, where most headers are.
    auto place = [&] { return pick(one_in(2) ? std::min<size_t>(f.size(), 60) : f.size()); };
    for (uint64_t times = 1 + pick(3); times && !f.empty(); --times) {
        const size_t at = place(), n = std::min<size_t>(1 + pick(one_in(4) ? 300 : 4), f.size() - at);
        const auto begin = f.begin() + ptrdiff_t(at);
        switch (pick(8)) {
        case 0: f.resize(at); break;
        case 1: case 2: case 3: f[at] ^= uint8_t(1 << pick(8)); break;
        case 4: for (size_t i = 0; i < n; ++i) begin[ptrdiff_t(i)] = uint8_t(rng()); break;
        case 5: std::fill_n(begin, n, uint8_t(one_in(2) ? 0 : 0xff)); break;
        case 6: f.erase(begin, begin + ptrdiff_t(n)); break;
        default: f.insert(begin, n, uint8_t(rng())); break;
        }
    }
    if (one_in(10)) c.raw_len = one_in(2) ? c.raw_len + pick(100000) : std::max<size_t>(pick(c.raw_len + 1), c.strip);
    c.raw = reference(f, c.raw_len);
    ++damaged_total;
    damaged_accepted += c.raw.has_value();
    return c;
}

// Decodes every case next to others and some alone, first as they are and then among damaged ones.
void check(const std::vector<Case>& cases, int copies) {
    std::vector<const Case*> order;
    for (const Case& c : cases) order.push_back(&c);
    decode(order);
    for (const Case& c : cases) if (one_in(3)) decode({&c});
    std::shuffle(order.begin(), order.end(), rng);
    decode(order);
    for (size_t at = 0; at < order.size(); at += 50) {
        std::vector<Case> some;
        for (size_t i = at; i < std::min(at + 50, order.size()); ++i) {
            some.push_back(*order[i]);
            for (int k = 0; k < copies; ++k) some.push_back(damaged(*order[i]));
        }
        std::vector<const Case*> mixed;
        for (const Case& c : some) mixed.push_back(&c);
        std::shuffle(mixed.begin(), mixed.end(), rng);
        decode(mixed);
        for (size_t i = 0; i < mixed.size(); i += 4) decode({mixed[i]});
    }
}

// ---- Table descriptions ----

// Random and damaged descriptions, read by both decoders.
void check_table_readers() {
    announce("table descriptions");
    size_t distributions = 0, codes = 0;
    for (int i = 0; i < 100000; ++i) {
        const uint32_t max_symbol = one_in(2) ? 52 : 11, max_log = max_symbol == 52 ? 9 : 6;
        Bytes text = one_in(4) ? Bytes() : random_fse(max_log, max_symbol + 1).description();
        while (one_in(2)) text.push_back(uint8_t(rng()));
        if (!text.empty() && one_in(2)) text[pick(text.size())] ^= uint8_t(1 << pick(8));
        if (one_in(8)) text.resize(pick(text.size() + 1));
        text.shrink_to_fit();
        entropy::Norm norm;
        if (const size_t used = entropy::read_norm(text.data(), text.size(), max_symbol, max_log, norm)) {
            short counts[256] = {};
            unsigned symbols = max_symbol, log = 0;
            CHECK(FSE_readNCount(counts, &symbols, &log, text.data(), text.size()) == used);
            CHECK(log == norm.log && symbols + 1 == norm.symbols);
            CHECK(std::equal(counts, counts + symbols + 1, norm.count));
            ++distributions;
        }

        // Weights of Huffman codes: as they are, or as a stream of two states that needs a distribution.
        Bytes weights = one_in(4) ? Huffman(2 + uint32_t(pick(127))).description() : Bytes();
        if (weights.empty()) {
            weights = one_in(4) ? Bytes() : random_fse(6, 1 + uint32_t(pick(13)), one_in(2) ? 0 : -1).description();
            for (uint64_t n = pick(one_in(2) ? 5 : 60); n; --n) weights.push_back(uint8_t(rng()));
            weights.insert(weights.begin(), uint8_t(weights.size()));
        } else if (one_in(4)) {
            weights[pick(weights.size())] ^= uint8_t(1 << pick(8));
        }
        weights.shrink_to_fit();
        static entropy::CpuHuffTable table;
        if (const uint32_t used = entropy::decode_huff_table_cpu(weights.data(), uint32_t(weights.size()), table)) {
            uint8_t weight[256] = {};
            uint32_t ranks[13], symbols = 0, log = 0;
            CHECK(HUF_readStats(weight, sizeof(weight), ranks, &symbols, &log, weights.data(), weights.size()) == used);
            CHECK(table.valid && table.max_bits == log);
            uint32_t at = 0;
            for (uint32_t w = 1; w <= log; ++w)
                for (uint32_t s = 0; s < symbols; ++s) {
                    if (weight[s] != w) continue;
                    const uint32_t entry = s << 8 | (log + 1 - w);
                    const uint32_t end = at + (1u << (w - 1 + entropy::CpuHuffTable::index_bits - log));
                    for (; at < end; ++at) CHECK(table.tbl[at] == entry);
                }
            CHECK(at == 1u << entropy::CpuHuffTable::index_bits);
            ++codes;
        }
    }
    CHECK(distributions > 10000 && codes > 10000);
}
} // namespace

int main(int argc, char** argv) {
    signal(SIGALRM, hung);
    Compressor compressor;
    const bool have_compressor = compressor.open(argc > 1 ? argv[1] : nullptr);
    if (!have_compressor) std::printf("no compressor: only written frames are checked\n");
    const int rounds = argc > 2 ? std::atoi(argv[2]) : 1;
    rng.seed(20261216);
    const Case far = far_case();
    decode({&far});
    for (const Case& c : greedy_cases()) for (int i = 0; i < 4; ++i) decode({&c});
    for (int round = 0; round < rounds; ++round) {
        rng.seed(uint64_t(round));
        check_table_readers();
        check_leftovers();
        check_literals();
        std::vector<Case> cases;
        for (int i = 0; i < 1000; ++i) cases.push_back(written_case(i));
        check(cases, 7);
        cases.clear();
        for (int i = 0; i < 1500; ++i) cases.push_back(written_case(i, Defect(1 + pick(uint64_t(Defect::count) - 1))));
        check(cases, 1);
        if (have_compressor) check(compressed_cases(compressor), 5);
        CHECK(damaged_accepted * 50 > damaged_total);  // damage that no check notices is worth testing too
        if (rounds > 1) std::printf("round %d passed\n", round);
    }
    std::printf("zstd_fast: %zu frames decoded like libzstd, %zu of %zu damaged ones are still valid\n", accepted,
                damaged_accepted, damaged_total);
    return 0;
}
#else
int main() {
    std::printf("zstd_fast: this decoder needs an ARM CPU\n");
    return 0;
}
#endif
