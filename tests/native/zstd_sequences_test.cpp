// The CPU's Zstd decoder on frames made of random sequences: alone, in pairs, stopped early and
// damaged. libzstd decodes the same frames.
#include "../../src/parquet/zstd_fast.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s failed line %d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

#if defined(__aarch64__)

namespace {
using Bytes = std::vector<uint8_t>;
namespace zfast = ma::parquet_scan::zfast;
namespace entropy = ma::parquet_scan::het::detail_zstd;

struct Rng {
    std::mt19937_64 engine;
    uint32_t below(uint32_t n) { return uint32_t(engine() % n); }
    uint32_t between(uint32_t low, uint32_t high) { return low + below(high - low + 1); }
    bool chance(uint32_t percent) { return below(100) < percent; }
};

// What the sequences of a frame look like. Each range includes both ends.
struct Shape {
    uint32_t literals[2], match[2], offset[2];
    uint32_t repeats;      // percent of the sequences that use a recent offset
    uint32_t odd;          // percent whose lengths and offset are up to 3000 instead
    bool own_tables;       // with as many bits for a state as the format has
    uint32_t before;       // plain bytes in front of the first sequence
};
constexpr Shape numbers{{0, 8}, {3, 16}, {16, 4000}, 60, 0, false, 8};
constexpr Shape text{{16, 60}, {3, 12}, {8, 90000}, 10, 0, true, 8};
constexpr Shape longest{{48, 127}, {3, 98}, {16, 100000}, 20, 0, false, 8};
constexpr Shape shapes[] = {
    numbers,
    {{0, 16}, {16, 98}, {8, 60}, 50, 1, false, 8},  // long matches and runs of one value
    text,
    longest,
    {{17, 30}, {3, 15}, {1, 15}, 30, 0, false, 8},  // offsets shorter than a copy
    {{0, 200}, {3, 200}, {1, 50000}, 30, 5, true, 8},
    {{64, 127}, {67, 98}, {(1 << 21) - 3, (1 << 21) + 9000}, 0, 0, true, (1 << 21) + 9000},  // most bits in a sequence
};

class ForwardBits {
public:
    explicit ForwardBits(Bytes& out) : out_(out) {}
    ~ForwardBits() { if (used_) out_.push_back(uint8_t(word_)); }
    void put(uint64_t value, uint32_t bits) {
        word_ |= value << used_;
        for (used_ += bits; used_ >= 8; used_ -= 8, word_ >>= 8) out_.push_back(uint8_t(word_));
    }
private:
    Bytes& out_;
    uint64_t word_ = 0;
    uint32_t used_ = 0;
};

// The predefined tables, or ones in which most states lead to code 0, so that all others take the most bits.
struct Table {
    uint32_t log;
    std::vector<uint16_t> entries;  // with the layout for the GPU, see src/kernels/zstd_decode.h
    Bytes description;
    Table(bool own, const int16_t* counts, uint32_t symbols, uint32_t log_, int kind)
        : log(own ? kind == 1 ? 8 : 9 : log_), entries(size_t(1) << log) {
        std::vector<int16_t> steep(symbols, int16_t(1));
        steep[0] = int16_t((1u << log) - symbols + 1);
        if (own) describe(steep);
        entropy::build_fse_packed(own ? steep.data() : counts, symbols, log, entries.data());
    }
    // Writes counts that are all above zero.
    void describe(const std::vector<int16_t>& counts) {
        ForwardBits bits(description);
        bits.put(log - 5, 4);
        int remaining = (1 << log) + 1, threshold = 1 << log;
        uint32_t width = log + 1;
        for (const int16_t count : counts) {
            const int cutoff = 2 * threshold - 1 - remaining, value = count + 1;
            if (value < cutoff) bits.put(uint32_t(value), width - 1);
            else bits.put(uint32_t(value < threshold ? value : value + cutoff), width);
            for (remaining -= count; remaining < threshold; threshold >>= 1) --width;
        }
    }
    uint32_t entry(uint32_t state) const {
        const size_t slot = 2 * size_t(state), size = entries.size();
        return entries[slot < size ? slot : slot - size + 1];
    }
    static uint32_t symbol(uint32_t entry) { return entry >> 10; }
    static uint32_t bits(uint32_t entry) { return uint32_t(std::countr_one(entry)); }
    static uint32_t base(uint32_t entry) { return (entry & 1023) >> (bits(entry) + 1) << bits(entry); }
    // A state with this symbol from which the decoder can go on to `next`, or any if next is negative.
    uint32_t before(uint32_t code, int64_t next) const {
        for (uint32_t s = 0; s < entries.size(); ++s) {
            const uint32_t e = entry(s);
            if (symbol(e) == code && (next < 0 || (next >= base(e) && next < base(e) + (1u << bits(e))))) return s;
        }
        CHECK(!"the table lacks a symbol");
        return 0;
    }
};

// A code with its extra bits.
struct Coded { uint32_t code, extra, bits; };
Coded code_of(uint32_t value, const uint32_t* bases, const uint8_t* bits, uint32_t codes) {
    uint32_t c = codes - 1;
    while (bases[c] > value) --c;
    return {c, value - bases[c], bits[c]};
}
Coded literal_code(uint32_t length) {
    uint32_t bases[36], base = 0;
    for (uint32_t c = 0; c < 36; ++c) { bases[c] = base; base += 1u << entropy::LL_BITS[c]; }
    return code_of(length, bases, entropy::LL_BITS, 36);
}
Coded match_code(uint32_t length) {
    uint32_t bases[53], base = 3;
    for (uint32_t c = 0; c < 53; ++c) { bases[c] = base; base += 1u << entropy::ML_BITS[c]; }
    return code_of(length, bases, entropy::ML_BITS, 53);
}

// Collects bits in the order in which the decoder reads them, which is from the end of the stream.
class BitWriter {
public:
    void put(uint32_t value, uint32_t bits) { fields_.push_back({value, bits}); }
    void append_to(Bytes& out) const {
        ForwardBits bits(out);
        for (auto f = fields_.rbegin(); f != fields_.rend(); ++f) bits.put(f->value, f->bits);
        bits.put(1, 1);
    }
private:
    struct Field { uint32_t value, bits; };
    std::vector<Field> fields_;
};

// A frame and what it decodes to.
struct Frame {
    Bytes padded, text;
    size_t size = 0;
    std::vector<size_t> blocks;  // size of the text after each block
    const uint8_t* data() const { return padded.data() + zfast::kFrontPad; }
    void set(const Bytes& packed) {
        size = packed.size();
        padded.assign(zfast::kFrontPad + size + zfast::kBackPad, 0);
        std::memcpy(padded.data() + zfast::kFrontPad, packed.data(), size);
    }
};

void append(Bytes& out, uint64_t value, int bytes) {
    for (int i = 0; i < bytes; ++i) out.push_back(uint8_t(value >> (8 * i)));
}

// `stored` percent of the literals of each block are in the frame.
Frame make_frame(Rng& rng, const Shape& shape, int blocks, uint32_t sequences, uint32_t stored = 100) {
    const bool own = shape.own_tables;
    const Table literal_table(own, entropy::LL_DEF, 36, 6, 0), offset_table(own, entropy::OF_DEF, 29, 5, 1),
        match_table(own, entropy::ML_DEF, 53, 6, 2);
    Frame frame;
    Bytes body, &text = frame.text;
    uint32_t recent[3] = {1, 4, 8};
    while (text.size() < shape.before) {
        const uint32_t size = std::min<uint32_t>(shape.before - uint32_t(text.size()), 128 << 10);
        append(body, uint64_t(size) << 3, 3);
        for (uint32_t i = 0; i < size; ++i) {
            text.push_back(uint8_t(rng.engine()));
            body.push_back(text.back());
        }
        frame.blocks.push_back(text.size());
    }
    for (int block = 0; block < blocks; ++block) {
        struct Step { Coded literals, offset, match; };
        std::vector<Step> steps;
        Bytes literals;
        const size_t start = text.size();
        auto add_literals = [&](uint32_t n) {
            for (uint32_t i = 0; i < n; ++i) literals.push_back(uint8_t(rng.engine()));
            text.insert(text.end(), literals.end() - n, literals.end());
        };
        while (steps.size() < sequences && text.size() - start < (120 << 10)) {
            const bool odd = rng.chance(shape.odd);
            auto pick = [&](const uint32_t (&range)[2]) { return odd ? rng.between(range[0], 3000) : rng.between(range[0], range[1]); };
            const uint32_t run = pick(shape.literals), match = pick(shape.match);
            add_literals(run);
            uint32_t value = 1 + rng.below(3), offset = 0;
            if (rng.chance(shape.repeats)) {
                const uint32_t slot = value - 1 + (run == 0);
                offset = slot < 3 ? recent[slot] : recent[0] - 1;
                if (slot > 1) recent[2] = recent[1];
                if (slot > 0) { recent[1] = recent[0]; recent[0] = offset; }
            }
            if (!offset || offset > text.size()) {
                offset = std::min(pick(shape.offset), uint32_t(text.size()));
                value = offset + 3;
                recent[2] = recent[1];
                recent[1] = recent[0];
                recent[0] = offset;
            }
            for (uint32_t i = 0; i < match; ++i) text.push_back(text[text.size() - offset]);
            const uint32_t power = 31 - __builtin_clz(value);
            steps.push_back({literal_code(run), {power, value - (1u << power), power}, match_code(match)});
        }
        add_literals(rng.below(40));
        frame.blocks.push_back(text.size());

        // States are chosen from the last sequence to the first.
        struct States { uint32_t literals, offset, match; };
        std::vector<States> states(steps.size());
        for (size_t i = steps.size(); i-- > 0;) {
            const bool last = i + 1 == steps.size();
            states[i] = {literal_table.before(steps[i].literals.code, last ? -1 : int64_t(states[i + 1].literals)),
                         offset_table.before(steps[i].offset.code, last ? -1 : int64_t(states[i + 1].offset)),
                         match_table.before(steps[i].match.code, last ? -1 : int64_t(states[i + 1].match))};
        }
        BitWriter bits;
        bits.put(states[0].literals, literal_table.log);
        bits.put(states[0].offset, offset_table.log);
        bits.put(states[0].match, match_table.log);
        for (size_t i = 0; i < steps.size(); ++i) {
            for (const Coded& c : {steps[i].offset, steps[i].match, steps[i].literals}) bits.put(c.extra, c.bits);
            if (i + 1 == steps.size()) break;
            auto move = [&](const Table& table, uint32_t from, uint32_t to) {
                bits.put(to - Table::base(table.entry(from)), Table::bits(table.entry(from)));
            };
            move(literal_table, states[i].literals, states[i + 1].literals);
            move(match_table, states[i].match, states[i + 1].match);
            move(offset_table, states[i].offset, states[i + 1].offset);
        }

        Bytes packed;
        literals.resize(literals.size() * stored / 100);
        append(packed, uint64_t(literals.size()) << 4 | 3 << 2, 3);  // stored as they are
        packed.insert(packed.end(), literals.begin(), literals.end());
        const uint32_t count = uint32_t(steps.size());
        if (count < 128) packed.push_back(uint8_t(count));
        else if (count < 0x7f00) { packed.push_back(uint8_t((count >> 8) + 128)); packed.push_back(uint8_t(count)); }
        else { packed.push_back(255); append(packed, count - 0x7f00, 2); }
        packed.push_back(own ? 0xA8 : 0);  // where the tables come from
        for (const Table* t : {&literal_table, &offset_table, &match_table})
            packed.insert(packed.end(), t->description.begin(), t->description.end());
        bits.append_to(packed);
        append(body, uint64_t(packed.size()) << 3 | 2 << 1 | (block + 1 == blocks), 3);
        body.insert(body.end(), packed.begin(), packed.end());
    }
    Bytes packed;
    append(packed, 0xFD2FB528u, 4);
    packed.push_back(0xA0);  // one segment, with its size in four bytes
    append(packed, text.size(), 4);
    packed.insert(packed.end(), body.begin(), body.end());
    frame.set(packed);
    return frame;
}

// Decodes the frames on one thread. A frame with a stop ends at the first block that reaches it.
// Checks that every frame is accepted and right, unless `damaged` tells that they may be refused.
void check(const std::vector<const Frame*>& frames, const std::vector<size_t>& stops = {}, bool damaged = false) {
    constexpr size_t kGuard = 4096;
    std::vector<Bytes> out;
    for (const Frame* f : frames) out.emplace_back(f->text.size() + kGuard, uint8_t(0xA5));
    std::vector<size_t> reached(frames.size(), 0);
    size_t next = 0, done = 0;
    zfast::decode_frames(
        [&](zfast::Lane&, zfast::Frame& f) {
            if (next == frames.size()) return false;
            f = {frames[next]->data(), frames[next]->size, out[next].data(), frames[next]->text.size(), 0, int64_t(next)};
            ++next;
            return true;
        },
        [&](const zfast::Frame& f, bool ok, const uint8_t*) {
            ++done;
            const Bytes& text = frames[size_t(f.tag)]->text;
            const size_t size = stops.empty() ? text.size() : reached[size_t(f.tag)];
            if (!damaged) {
                CHECK(ok);
                CHECK(!std::memcmp(f.dst, text.data(), size));
            } else if (ok) {
                Bytes other(text.size() + 1);
                const size_t n = ZSTD_decompress(other.data(), text.size(), frames[size_t(f.tag)]->data(), frames[size_t(f.tag)]->size);
                CHECK(n == text.size() && !std::memcmp(f.dst, other.data(), n));
            }
        },
        [&](const zfast::Frame& f, size_t size) noexcept {
            if (stops.empty()) return false;
            reached[size_t(f.tag)] = size;
            return size >= stops[size_t(f.tag)];
        });
    CHECK(done == frames.size());
    for (const Bytes& bytes : out) CHECK(std::count(bytes.end() - kGuard, bytes.end(), uint8_t(0xA5)) == kGuard);
    if (stops.empty() || damaged) return;
    for (size_t i = 0; i < frames.size(); ++i) {
        const std::vector<size_t>& ends = frames[i]->blocks;
        CHECK(reached[i] == (stops[i] ? *std::lower_bound(ends.begin(), ends.end(), stops[i]) : 0));
    }
}

void test_shapes() {
    Rng rng{std::mt19937_64(7)};
    std::vector<Frame> frames;
    for (const Shape& shape : shapes) {
        for (const uint32_t sequences : {1u, 3u, 40u, 5000u}) {
            Frame frame = make_frame(rng, shape, 1 + int(rng.below(4)), sequences);
            Bytes other(frame.text.size() + 1);
            const size_t n = ZSTD_decompress(other.data(), frame.text.size(), frame.data(), frame.size);
            CHECK(n == frame.text.size() && !std::memcmp(other.data(), frame.text.data(), n));
            check({&frame});
            frames.push_back(std::move(frame));
        }
    }
    // Two frames share a loop, whatever each one is like.
    std::vector<const Frame*> all;
    for (const Frame& a : frames) {
        all.push_back(&a);
        for (const Frame& b : frames)
            if (a.text.size() + b.text.size() < (3 << 20)) check({&a, &b});
    }
    check(all);
}

void test_early_stop() {
    Rng rng{std::mt19937_64(8)};
    const Frame a = make_frame(rng, text, 6, 2000), b = make_frame(rng, numbers, 5, 9000);
    for (const size_t end : a.blocks) {
        check({&a, &b}, {end, b.text.size()});
        check({&b, &a}, {b.text.size() / 2, end - 1});
        check({&a}, {end});
    }
    check({&a, &b, &a}, {0, 1, a.text.size()});
}

// The frame says that it is shorter than what its sequences produce.
void test_too_much_output() {
    Rng rng{std::mt19937_64(10)};
    for (const Shape& shape : shapes) {
        const Frame whole = make_frame(rng, shape, 2, 5000);
        for (int round = 0; round < 40; ++round) {
            Frame cut;
            Bytes bytes(whole.data(), whole.data() + whole.size);
            const uint32_t size = shape.before + rng.below(uint32_t(whole.text.size()) - shape.before);
            std::memcpy(bytes.data() + 5, &size, 4);
            cut.text.assign(whole.text.begin(), whole.text.begin() + size);
            cut.set(bytes);
            check({&cut}, {}, true);
            check({&cut, &whole}, {}, true);
        }
    }
}

// The sequences take more literals than the frame has, up to its very end.
void test_too_few_literals() {
    Rng rng{std::mt19937_64(11)};
    for (const Shape& shape : shapes)
        for (const uint32_t stored : {0u, 1u, 50u, 99u}) {
            const Frame frame = make_frame(rng, shape, 1, 40000, stored);
            check({&frame}, {}, true);
        }
}

void test_damage() {
    Rng rng{std::mt19937_64(9)};
    for (const Shape& shape : shapes) {
        const Frame whole = make_frame(rng, shape, 2, 3000);
        const Bytes packed(whole.data(), whole.data() + whole.size);
        for (int round = 0; round < 40; ++round) {
            Frame broken;
            broken.text = whole.text;
            Bytes bytes = packed;
            if (rng.chance(20)) bytes.resize(1 + rng.below(uint32_t(bytes.size())));
            // Most of the time after the literals, where the sequences are.
            for (uint32_t k = rng.between(1, 3); k--;)
                bytes[rng.chance(80) ? bytes.size() - 1 - rng.below(uint32_t(bytes.size() / 4 + 1)) : rng.below(uint32_t(bytes.size()))] ^= uint8_t(1u << rng.below(8));
            broken.set(bytes);
            check({&broken, &whole}, {}, true);
        }
    }
}
} // namespace

int main() {
    test_shapes();
    test_early_stop();
    test_too_much_output();
    test_too_few_literals();
    test_damage();
    std::puts("zstd sequences ok");
}

#else
int main() { std::puts("zstd sequences skipped: the decoder needs arm64"); }
#endif
