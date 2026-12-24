// Zstd frames for the tests of the decoders for Parquet pages.
//
// They come from a writer that combines the features of the format freely, and from libzstd's compressor with
// many settings. Arrow C++ exports that compressor. libzstd's decoder says which frames are valid and what is
// in them. The writer makes random blocks, also damaged ones, and blocks with sequences that a test plans.
#pragma once
#include "../../src/parquet/zstd_fast.hpp"

#define ZSTD_STATIC_LINKING_ONLY
#include "zstd.h"

#include <dlfcn.h>
#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#define CHECK(condition)                                                                    \
    do {                                                                                    \
        if (!(condition)) {                                                                 \
            std::fprintf(stderr, "%s:%d: check failed: %s (%s)\n", __FILE__, __LINE__, #condition,  \
                         current);                                                          \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

// An internal function of libzstd that reads the description of a table.
extern "C" size_t FSE_readNCount(short* counts, unsigned* max_symbol, unsigned* log, const void* src, size_t size);

namespace zstd_frames {
namespace zfast = ma::parquet_scan::zfast;
namespace entropy = ma::parquet_scan::het::detail_zstd;
using Bytes = std::vector<uint8_t>;
constexpr size_t block_max = 128 * 1024;

inline char current[200] = "start";  // what is being checked
inline std::mt19937_64 rng;

inline uint64_t pick(uint64_t n) { return rng() % n; }
inline bool one_in(uint64_t n) { return pick(n) == 0; }

inline void hung(int) {
    const char text[] = "the decoder hangs: ";
    (void)!write(2, text, sizeof(text) - 1);
    (void)!write(2, current, std::strlen(current));
    _exit(1);
}

struct Case {
    std::string name;
    Bytes frame;
    size_t raw_len = 0;
    std::optional<Bytes> raw;  // what libzstd makes of the frame, if it accepts it
    uint32_t strip = 0;
    bool required = false;     // the decoder must not leave this one to libzstd
};

// Names what comes next. If it takes too long, the decoder does not come to an end.
inline void announce(const std::string& name, unsigned seconds = 100) {
    std::snprintf(current, sizeof(current), "%s", name.c_str());
    alarm(seconds);
}

// What libzstd makes of a frame, if it is valid and has this size.
inline std::optional<Bytes> reference(const Bytes& frame, size_t raw_len) {
    Bytes out(raw_len + 1);
    if (ZSTD_decompress(out.data(), raw_len, frame.data(), frame.size()) != raw_len) return std::nullopt;
    out.resize(raw_len);
    return out;
}

// ---- Written frames ----

// Collects bits from the lowest to the highest.
class BitWriter {
    Bytes out_;
    uint64_t bits_ = 0;
    uint32_t count_ = 0;
  public:
    void put(uint64_t value, uint32_t bits) {
        bits_ |= value << count_;
        for (count_ += bits; count_ >= 8; count_ -= 8, bits_ >>= 8) out_.push_back(uint8_t(bits_));
    }
    Bytes finish() {
        if (count_) out_.push_back(uint8_t(bits_));
        return std::move(out_);
    }
    // For a stream that is read from its end, which the highest set bit marks.
    Bytes finish_marked() {
        put(1, 1);
        return finish();
    }
};

inline void append(Bytes& to, const Bytes& more) { to.insert(to.end(), more.begin(), more.end()); }
inline void append(Bytes& to, uint64_t value, size_t bytes) {
    for (size_t i = 0; i < bytes; ++i) to.push_back(uint8_t(value >> (8 * i)));
}

// A distribution of symbols with the decoding states that the format derives from it.
struct Fse {
    struct State { uint32_t symbol = 0, bits = 0, next = 0; };
    uint32_t log = 0;
    std::vector<int> count;       // -1: rare, one state that reads all bits
    std::vector<State> states;
    std::vector<uint16_t> from;   // [symbol << log | next state]: the state to come from

    Fse() = default;
    Fse(uint32_t table_log, std::vector<int> counts) : log(table_log), count(std::move(counts)) {
        const uint32_t size = 1u << log;
        states.resize(size);
        from.resize(count.size() << log);
        std::vector<uint32_t> next(count.size());
        uint32_t high = size, at = 0;
        for (uint32_t s = 0; s < count.size(); ++s) {
            next[s] = uint32_t(std::abs(count[s]));
            if (count[s] < 0) states[--high].symbol = s;
        }
        for (uint32_t s = 0; s < count.size(); ++s)
            for (int i = 0; i < count[s]; ++i) {
                states[at].symbol = s;
                do at = (at + (size >> 1) + (size >> 3) + 3) & (size - 1); while (at >= high && log);
            }
        for (uint32_t i = 0; i < size; ++i) {
            State& state = states[i];
            const uint32_t n = next[state.symbol]++;
            state.bits = log + 1 - uint32_t(std::bit_width(n));
            state.next = (n << state.bits) - size;
            for (uint32_t k = 0; k < 1u << state.bits; ++k) from[state.symbol << log | (state.next + k)] = uint16_t(i);
        }
    }
    static Fse single(uint32_t symbol) {
        std::vector<int> counts(symbol + 1);
        counts[symbol] = 1;
        return Fse(0, counts);
    }
    // As often as the distribution says, or all alike.
    uint32_t sample(bool alike) const {
        uint32_t s = states[pick(states.size())].symbol;
        if (alike) do s = uint32_t(pick(count.size())); while (!count[s]);
        return s;
    }
    // The smallest symbol, or the largest one below `limit`.
    uint32_t edge(bool largest, uint32_t limit) const {
        uint32_t found = UINT32_MAX;
        for (uint32_t s = 0; s < std::min<size_t>(count.size(), limit); ++s)
            if (count[s] && (largest || found == UINT32_MAX)) found = s;
        return found;
    }
    uint32_t state_of(uint32_t symbol) const { return from[symbol << log | pick(states.size())]; }

    Bytes description() const {
        BitWriter bits;
        bits.put(log - 5, 4);
        int remaining = (1 << log) + 1, threshold = 1 << log;
        uint32_t width = log + 1;
        for (size_t s = 0; s < count.size() && remaining > 1;) {
            const int most = 2 * threshold - 1 - remaining;
            int value = count[s] + 1;
            remaining -= std::abs(count[s]);
            if (value >= threshold) value += most;
            bits.put(uint64_t(value), width - (value < most));
            while (remaining < threshold) { --width; threshold >>= 1; }
            if (count[s++]) continue;
            // Zeros after a zero are counted in pairs of bits.
            size_t zeros = 0;
            for (; s < count.size() && !count[s]; ++s) ++zeros;
            for (; zeros >= 3; zeros -= 3) bits.put(3, 2);
            bits.put(zeros, 2);
        }
        return bits.finish();
    }
};

// A distribution over some of the first `symbols` symbols. The favourite, if there is one, gets most of it.
inline Fse random_fse(uint32_t max_log, uint32_t symbols, int favourite = -1) {
    const uint32_t log = one_in(3) ? max_log : 5 + uint32_t(pick(max_log - 4));
    std::vector<uint32_t> chosen(symbols);
    for (uint32_t s = 0; s < symbols; ++s) chosen[s] = s;
    std::shuffle(chosen.begin(), chosen.end(), rng);
    int left = 1 << log;
    chosen.resize(1 + pick(std::min<size_t>(symbols, size_t(left))));
    if (favourite >= 0) {
        std::erase(chosen, uint32_t(favourite));
        chosen.insert(chosen.begin(), uint32_t(favourite));
        if (chosen.size() > size_t(left)) chosen.pop_back();
    }
    std::vector<int> count(*std::max_element(chosen.begin(), chosen.end()) + 1);
    for (const uint32_t s : chosen) count[s] = one_in(3) ? 1 : -1;
    left -= int(chosen.size());
    auto give = [&](uint32_t s, int n) {
        if (n) count[s] = std::abs(count[s]) + n;
        left -= n;
    };
    if (favourite >= 0) give(uint32_t(favourite), left * int(50 + pick(51)) / 100);
    while (left) give(chosen[pick(1 + pick(chosen.size()))], int(1 + pick(uint64_t(left))));
    return Fse(log, count);
}

// A distribution for symbols that occur this often. Some of the others get a state, too.
inline Fse fitting_fse(uint32_t max_log, const std::vector<int>& uses) {
    const int distinct = int(std::count_if(uses.begin(), uses.end(), [](int n) { return n != 0; }));
    const uint32_t least = std::max(5u, uint32_t(std::bit_width(uint32_t(distinct) - 1)));
    const uint32_t log = least + uint32_t(pick(max_log - least + 1));
    std::vector<int> count(uses.size());
    int left = (1 << log) - distinct;
    for (size_t s = 0; s < uses.size(); ++s) {
        const bool unused = !uses[s] && left && one_in(8);
        left -= unused;
        if (uses[s] || unused) count[s] = one_in(2) ? 1 : -1;
    }
    auto give = [&](size_t s, int n) {
        if (n) count[s] = std::abs(count[s]) + n;
        left -= n;
    };
    const int64_t total = std::accumulate(uses.begin(), uses.end(), int64_t(0)), room = left;
    for (size_t s = 0; s < uses.size(); ++s) give(s, int(room * uses[s] / total));
    give(size_t(std::max_element(uses.begin(), uses.end()) - uses.begin()), left);
    while (!count.back()) count.pop_back();
    return Fse(log, count);
}

// The largest table for symbols that occur this often in which each has one state, so that every step from it reads the
// most bits. The other states belong to a symbol that does not occur.
inline Fse rare_fse(uint32_t max_log, const std::vector<int>& uses) {
    std::vector<int> count(uses.size());
    int left = 1 << max_log;
    for (size_t s = 0; s < uses.size(); ++s) {
        left -= uses[s] != 0;
        if (uses[s]) count[s] = one_in(2) ? 1 : -1;
    }
    const auto other = std::find(uses.begin(), uses.end(), 0);
    CHECK(other != uses.end());
    count[size_t(other - uses.begin())] = left;
    while (!count.back()) count.pop_back();
    return Fse(max_log, count);
}

// The distributions that the format defines for literal lengths, offsets and match lengths.
inline Fse predefined_fse(size_t kind) {
    return kind == 0 ? Fse(6, {std::begin(entropy::LL_DEF), std::end(entropy::LL_DEF)})
         : kind == 1 ? Fse(5, {std::begin(entropy::OF_DEF), std::end(entropy::OF_DEF)})
                     : Fse(6, {std::begin(entropy::ML_DEF), std::end(entropy::ML_DEF)});
}

// A complete prefix code of at most eleven bits for some of the symbols up to 128.
struct Huffman {
    uint32_t bits = 0;
    std::array<uint8_t, 256> weight{};
    std::array<uint16_t, 256> code{};
    Bytes table;  // symbol for every value of the next `bits` bits

    Huffman() = default;
    explicit Huffman(uint32_t symbols) {
        std::vector<uint32_t> depth = {1, 1};
        const uint32_t least = uint32_t(std::bit_width(symbols - 1)), limit = least + uint32_t(pick(12 - least));
        while (depth.size() < symbols) {
            uint32_t& d = depth[pick(depth.size())];
            if (d < limit) depth.push_back(++d);
        }
        bits = *std::max_element(depth.begin(), depth.end());
        Bytes alphabet(129);
        for (size_t s = 0; s < alphabet.size(); ++s) alphabet[s] = uint8_t(s);
        std::shuffle(alphabet.begin(), alphabet.end(), rng);
        for (uint32_t i = 0; i < symbols; ++i) weight[alphabet[i]] = uint8_t(bits + 1 - depth[i]);
        for (uint32_t w = 1; w <= bits; ++w)
            for (uint32_t s = 0; s < 129; ++s)
                if (weight[s] == w) {
                    code[s] = uint16_t(table.size() >> (w - 1));
                    table.insert(table.end(), size_t(1) << (w - 1), uint8_t(s));
                }
    }
    // The weights of all symbols but the last, which follows from them.
    Bytes description() const {
        uint32_t last = 128;
        while (!weight[last]) --last;
        Bytes out = {uint8_t(127 + last)};
        for (uint32_t s = 0; s < last; s += 2)
            out.push_back(uint8_t(weight[s] << 4 | (s + 1 < last ? weight[s + 1] : 0)));
        return out;
    }
    uint8_t sample() const { return table[pick(table.size())]; }
    Bytes encode(const uint8_t* p, size_t n) const {
        BitWriter out;
        while (n--) out.put(code[p[n]], bits + 1 - weight[p[n]]);
        return out.finish_marked();
    }
};

// The header of Huffman literals. Empty if the sizes do not fit one that has the wanted number of streams.
inline Bytes huffman_header(uint32_t type, bool four, size_t count, size_t stored) {
    const size_t larger = std::max(count, stored);
    const uint32_t format = !four ? 0 : larger < 1 << 10 && !one_in(4) ? 1 : larger < 1 << 14 && !one_in(4) ? 2 : 3;
    const uint32_t width = format < 2 ? 10 : format == 2 ? 14 : 18;
    Bytes out;
    if (!count || larger >= size_t(1) << width) return out;
    const uint64_t sizes = count | uint64_t(stored) << width;
    append(out, type | format << 2 | sizes << 4, format < 2 ? 3 : format + 2);
    return out;
}

// The offset that the value in a sequence stands for, or 0 if it is invalid, and the last three offsets after it.
inline uint64_t offset_of(uint64_t value, bool no_literals, std::array<uint64_t, 3>& recent) {
    if (value > 3) {
        recent = {value - 3, recent[0], recent[1]};
        return recent[0];
    }
    const uint64_t slot = value - 1 + no_literals;
    const uint64_t offset = slot < 3 ? recent[slot] : recent[0] - 1;
    if (slot) recent = {offset, recent[0], slot == 1 ? recent[2] : recent[1]};
    return offset;
}

// A sequence that a test asks for: new bytes and then a copy of earlier ones. A value of 1 to 3 names one of the
// last offsets, any other is the offset + 3.
struct Step {
    uint32_t literals = 0, match = 3;
    uint64_t value = 1;
    uint32_t bits = 0;  // that it takes in a block, with the step to the next one, if it comes from there
};

// Collects the sequences of a block and knows which ones are valid there.
class Steps {
    size_t at_;  // where the next literals go
    std::array<uint64_t, 3> recent_;
  public:
    std::vector<Step> list;

    Steps(size_t at, const std::array<uint64_t, 3>& recent) : at_(at), recent_(recent) {}
    size_t at() const { return at_; }
    // Adds nothing and says so if the offset would be 0 or reach back too far.
    bool add(uint32_t literals, uint32_t match, uint64_t value) {
        std::array<uint64_t, 3> recent = recent_;
        const uint64_t offset = offset_of(value, literals == 0, recent);
        if (!offset || offset > at_ + literals) return false;
        recent_ = recent;
        at_ += literals + match;
        list.push_back({literals, match, value, 0});
        return true;
    }
};

// How a planned block is stored. The writer decides about what is -1 or impossible for the content.
struct Plan {
    uint32_t tail = 0;                        // literals after the last match
    int literal_type = -1;                    // 0 as they are, 1 all the same, 2 with a Huffman table, 3 with the last one
    int streams = -1;                         // of the Huffman code: 1 or 4
    std::array<int, 3> modes = {-1, -1, -1};  // of the tables for literal lengths, offsets and match lengths:
                                              // 0 predefined, 1 for one symbol, 2 described, 3 that of the last block
    bool rare = false;                        // described tables are those of rare_fse()
};

// Reads the sequences of a block in the plainest way. The tables are those of the block before.
inline std::vector<Step> read_sequences(const entropy::BlockReader::Block& block, std::array<Fse, 3>& tables) {
    const uint8_t* p = block.rest;
    const uint32_t modes = *p++;
    for (size_t kind = 0; kind < 3; ++kind) {
        const uint32_t mode = modes >> (6 - 2 * kind) & 3;
        if (mode == 0) tables[kind] = predefined_fse(kind);
        if (mode == 1) tables[kind] = Fse::single(*p++);
        if (mode == 2) {
            short counts[53];
            unsigned symbols = kind == 0 ? 35 : kind == 1 ? 31 : 52, log = 0;
            const size_t used = FSE_readNCount(counts, &symbols, &log, p, size_t(block.end - p));
            CHECK(!ZSTD_isError(used));
            tables[kind] = Fse(log, {counts, counts + symbols + 1});
            p += used;
        }
    }
    Bytes stream(p, block.end);
    size_t at = 8 * stream.size() - 1 - size_t(std::countl_zero(stream.back()));
    stream.resize(stream.size() + 8);
    const auto take = [&](uint32_t bits) {
        CHECK(bits <= at);
        at -= bits;
        uint64_t word;
        std::memcpy(&word, stream.data() + at / 8, 8);
        return uint32_t(word >> (at & 7) & ((uint64_t(1) << bits) - 1));
    };
    std::array<uint32_t, 3> state;
    for (size_t kind = 0; kind < 3; ++kind) state[kind] = take(tables[kind].log);
    std::vector<Step> out(block.sequences);
    for (Step& s : out) {
        const size_t before = at;
        const auto code = [&](size_t kind) { return tables[kind].states[state[kind]].symbol; };
        s.value = (uint64_t(1) << code(1)) + take(code(1));
        s.match = zfast::kMatchBase[code(2)] + take(entropy::ML_BITS[code(2)]);
        s.literals = zfast::kLitBase[code(0)] + take(entropy::LL_BITS[code(0)]);
        if (&s == &out.back()) break;
        for (const size_t kind : {0, 2, 1}) {
            const Fse::State& now = tables[kind].states[state[kind]];
            state[kind] = now.next + take(now.bits);
        }
        s.bits = uint32_t(before - at);
    }
    CHECK(at == 0);
    return out;
}

// What a block consists of. The first three are made for the three loops of the decoder. `large` has the largest
// tables, whose rare symbols take the most bits, `many` as many sequences as a block can have, and `repeat`
// uses the tables of the block before but none of its data.
enum class Style { narrow, wide, sorted, large, any, many, repeat, count };
// How the last block is wrong, or the frame around it.
enum class Defect {
    none, few_literals, sequence_count, far_offset, literal_count, random_tree, small_output, missing_block,
    small_window, count
};

// Writes a frame block by block, with what it decodes to.
class FrameWriter {
    struct Sequence { std::array<uint32_t, 3> code, extra; };  // literal length, offset, match length
    Bytes body_;
    std::vector<size_t> starts_;  // of the blocks
    size_t largest_ = 0;          // compressed block
    size_t first_literals_ = 0;   // before the first match, in the first block
    size_t first_block_ = 0;      // decoded
    // What later blocks can use again.
    std::array<Fse, 3> tables_;
    bool have_tables_ = false, have_tree_ = false;
    Huffman huffman_;
    std::array<uint64_t, 3> recent_ = {1, 4, 8};

    void block(uint32_t type, size_t size, const Bytes& content) {
        if (starts_.empty()) first_block_ = raw.size();
        starts_.push_back(body_.size());
        append(body_, type << 1 | size << 3, 3);
        append(body_, content);
    }

    // The four streams of some literals, behind their sizes. A defect gives them other lengths.
    Bytes four_streams(const Bytes& literals, bool defect) const {
        const size_t part = (literals.size() + 3) / 4;
        Bytes sizes, streams;
        for (size_t k = 0; k < 4; ++k) {
            const auto from = literals.begin() + ptrdiff_t(k * part);
            Bytes own(from, k < 3 ? from + ptrdiff_t(part) : literals.end());
            if (defect) {
                own.resize(pick(size_t(256) << pick(8)));
                for (uint8_t& b : own) b = huffman_.sample();
            }
            const Bytes stream = huffman_.encode(own.data(), own.size());
            if (k < 3) append(sizes, stream.size(), 2);
            append(streams, stream);
        }
        append(sizes, streams);
        return sizes;
    }

    Bytes literal_section(const Bytes& literals, uint32_t type, Defect defect, int streams = -1) {
        size_t n = literals.size();
        if (type >= 2) {
            Bytes stored;
            if (type == 2 && defect == Defect::random_tree) {
                stored = {uint8_t(1 + pick(20))};
                for (int i = stored[0]; i; --i) stored.push_back(uint8_t(rng()));
            } else if (type == 2) {
                stored = huffman_.description();
            }
            const bool wrong = defect == Defect::literal_count;
            const bool four = n >= 6 && (streams < 0 ? !(n < 1000 && one_in(2)) : streams == 4);
            append(stored, four ? four_streams(literals, wrong && one_in(2)) : huffman_.encode(literals.data(), n));
            if (wrong) n = 6 + pick(size_t(256) << pick(10));
            Bytes out = huffman_header(type, four, n, stored.size());
            if (!out.empty()) {
                have_tree_ = true;
                append(out, stored);
                return out;
            }
            n = literals.size();
            type = 0;
        }
        Bytes out;
        const uint32_t format = n < 32 && !one_in(4) ? 0 : n < 4096 && !one_in(4) ? 1 : 3;
        append(out, format ? type | format << 2 | n << 4 : type | n << 3, format ? (format + 3) / 2 : 1);
        if (type == 0) append(out, literals);
        else out.push_back(literals.empty() ? 0 : literals[0]);
        return out;
    }

    static uint32_t extra_bits(int kind, uint32_t code) {
        return kind == 0 ? entropy::LL_BITS[code] : kind == 1 ? code : entropy::ML_BITS[code];
    }

    // Picks tables for the three kinds of symbols: predefined, one symbol, described, or those of the block before.
    // Returns their part of the block.
    Bytes choose_tables(Style style) {
        const bool favourites = style == Style::sorted || one_in(3);
        const bool hot = style == Style::wide || style == Style::large || style == Style::sorted;
        const uint32_t symbols[3] = {
            style == Style::narrow ? 16u : style == Style::sorted && !one_in(4) ? 8u : hot ? 26u : 36u,
            std::min(32u, uint32_t(std::bit_width(raw.size() + 100))),
            style == Style::narrow ? 14u : hot ? 42u : 53u};
        Bytes out = {0};
        for (size_t kind = 0; kind < 3; ++kind) {
            uint32_t mode = uint32_t(one_in(2) ? 2 : pick(have_tables_ ? 4 : 3));
            if (style == Style::many && kind != 1) mode = 1;
            if (style == Style::large) mode = 2;
            if (style == Style::repeat) mode = 3;
            Fse& t = tables_[kind];
            if (mode == 0) {
                t = predefined_fse(kind);
            } else if (mode == 1) {
                const uint32_t s = style == Style::many ? 0 : uint32_t(pick(symbols[kind]));
                t = Fse::single(s);
                out.push_back(uint8_t(s));
            } else if (mode == 2) {
                // Sorted columns mostly repeat the last offset and have few literals.
                const uint32_t last = std::min(symbols[kind], style == Style::sorted ? kind == 1 ? 1 : 8
                                                            : style == Style::wide   ? 99u : 16u);
                const int favourite = favourites ? int(last - 1 - pick(std::min(last, 8u))) : -1;
                const uint32_t max_log = kind == 1 ? 8 : 9;
                do t = random_fse(max_log, symbols[kind], favourite); while (style == Style::large && t.log < max_log);
                append(out, t.description());
            }
            out[0] |= uint8_t(mode << (6 - 2 * kind));
        }
        return out;
    }

    // Tables that know all symbols of a block, with the wanted modes if these can do that.
    Bytes fitting_tables(const std::array<std::vector<int>, 3>& uses, const Plan& plan) {
        Bytes out = {0};
        for (size_t kind = 0; kind < 3; ++kind) {
            const std::vector<int>& used = uses[kind];
            const auto suits = [&](const Fse& t) {
                for (size_t s = 0; s < used.size(); ++s)
                    if (used[s] && (s >= t.count.size() || !t.count[s])) return false;
                return true;
            };
            const auto symbol = std::find_if(used.begin(), used.end(), [](int n) { return n != 0; });
            Fse& t = tables_[kind];
            const bool possible[4] = {suits(predefined_fse(kind)),
                                      std::all_of(symbol + 1, used.end(), [](int n) { return n == 0; }), true,
                                      have_tables_ && suits(t)};
            uint32_t mode = uint32_t(plan.modes[kind]);
            while (mode > 3 || !possible[mode]) mode = uint32_t(pick(4));
            if (mode == 0) t = predefined_fse(kind);
            if (mode == 1) {
                t = Fse::single(uint32_t(symbol - used.begin()));
                out.push_back(uint8_t(symbol - used.begin()));
            }
            if (mode == 2) {
                t = (plan.rare ? rare_fse : fitting_fse)(kind == 1 ? 8 : 9, used);
                append(out, t.description());
            }
            out[0] |= uint8_t(mode << (6 - 2 * kind));
        }
        return out;
    }

    Sequence random_sequence(Style style, bool alike) const {
        Sequence q;
        for (int kind = 0; kind < 3; ++kind) {
            q.code[size_t(kind)] = tables_[size_t(kind)].sample(alike);
            q.extra[size_t(kind)] = uint32_t(pick(uint64_t(1) << extra_bits(kind, q.code[size_t(kind)])));
        }
        // The offset and the match length with the most extra bits.
        if (style == Style::large && one_in(4)) {
            q.code = {q.code[0], tables_[1].edge(true, 32), tables_[2].edge(true, 42)};
            q.extra = {q.extra[0], 0, (1u << extra_bits(2, q.code[2])) - 1};
        }
        if (const uint64_t least = uint64_t(1) << q.code[1]; least < raw.size() && !one_in(8))
            q.extra[1] = uint32_t(pick(std::min<uint64_t>(least, raw.size() - least)));
        return q;
    }

    static Bytes sequence_bits(const std::vector<Sequence>& list, const std::array<Fse, 3>& tables) {
        BitWriter bits;
        std::array<uint32_t, 3> state{};
        for (size_t i = list.size(); i-- > 0;) {
            const Sequence& q = list[i];
            for (const int kind : {1, 2, 0}) {
                const Fse& t = tables[size_t(kind)];
                uint32_t& s = state[size_t(kind)];
                if (i + 1 == list.size()) {
                    s = t.state_of(q.code[size_t(kind)]);
                    continue;
                }
                const uint32_t before = t.from[q.code[size_t(kind)] << t.log | s];
                bits.put(s - t.states[before].next, t.states[before].bits);
                s = before;
            }
            for (const int kind : {0, 2, 1}) bits.put(q.extra[size_t(kind)], extra_bits(kind, q.code[size_t(kind)]));
        }
        for (const int kind : {2, 1, 0}) bits.put(state[size_t(kind)], tables[size_t(kind)].log);
        return bits.finish_marked();
    }

    // The number of sequences, and what describes them.
    void append_sequences(Bytes& content, size_t n, const Bytes& tables, const std::vector<Sequence>& list) {
        if (n < 128 && !one_in(8)) append(content, n, 1);
        else if (n < 0x7f00) append(content, 128 + (n >> 8) + ((n & 255) << 8), 2);
        else append(content, 255 + ((n - 0x7f00) << 8), 3);
        if (!n) return;
        have_tables_ = true;
        append(content, tables);
        append(content, sequence_bits(list, tables_));
    }

  public:
    Bytes raw;
    size_t limit = SIZE_MAX;  // random compressed blocks do not make the content larger than this

    size_t blocks() const { return starts_.size(); }

    void raw_block(size_t n) {
        Bytes data(n);
        for (uint8_t& b : data) b = uint8_t(rng());
        raw_block(data);
    }
    void raw_block(const Bytes& data) {
        if (starts_.empty()) first_literals_ = data.size();
        append(raw, data);
        block(0, data.size(), data);
    }
    void repeated_block(size_t n) { repeated_block(n, uint8_t(rng())); }
    void repeated_block(size_t n, uint8_t value) {
        raw.insert(raw.end(), n, value);
        block(1, n, {value});
    }

    void compressed_block(Style style, size_t most, Defect defect = Defect::none) {
        const auto saved = std::make_tuple(tables_, have_tables_, have_tree_, huffman_, recent_, first_literals_);
        const size_t begin = raw.size(), end = std::min(begin + block_max, limit);
        if (style == Style::repeat && !have_tables_) style = Style::any;
        Bytes tables = choose_tables(style);
        const bool alike = style == Style::large || one_in(4);

        uint32_t literal_type = have_tree_ && style == Style::repeat ? 3 : uint32_t(pick(have_tree_ ? 4 : 3));
        if (defect == Defect::literal_count || defect == Defect::random_tree) literal_type = 2;
        if (literal_type == 2) huffman_ = Huffman(2 + uint32_t(pick(one_in(2) ? 128 : 12)));
        const uint8_t repeated = uint8_t(rng());
        Bytes literals;
        std::vector<Sequence> list;
        auto add_literals = [&](size_t n) {
            if (list.empty() && starts_.empty()) first_literals_ = n;
            for (; n; --n) {
                literals.push_back(literal_type > 1 ? huffman_.sample() : literal_type ? repeated : uint8_t(rng()));
                raw.push_back(literals.back());
            }
        };
        const size_t far = defect == Defect::far_offset ? pick(most) : SIZE_MAX;
        auto add = [&](const Sequence& q) {
            const size_t before = zfast::kLitBase[q.code[0]] + q.extra[0];
            const size_t match = zfast::kMatchBase[q.code[2]] + q.extra[2];
            std::array<uint64_t, 3> recent = recent_;
            const uint64_t offset = offset_of((uint64_t(1) << q.code[1]) + q.extra[1], before == 0, recent);
            const bool out_of_reach = !offset || offset > raw.size() + before - (style == Style::repeat ? begin : 0);
            if (raw.size() + before + match > end || (out_of_reach && list.size() < far)) return false;
            add_literals(before);
            for (size_t i = 0; i < match; ++i) raw.push_back(out_of_reach ? 0 : raw[raw.size() - offset]);
            recent_ = recent;
            list.push_back(q);
            return true;
        };
        // A sorted block starts by going back eight bytes.
        if (style == Style::sorted && tables_[1].count.size() > 3 && tables_[1].count[3]) {
            Sequence q = random_sequence(style, alike);
            q.code[1] = q.extra[1] = 3;
            add(q);
        }
        for (int misses = 0; list.size() < most && misses < 200;) misses += !add(random_sequence(style, alike));
        // Many literals and short matches make the copies reach farthest past the last sequence.
        const uint32_t longest = tables_[0].edge(true, 26);
        if (one_in(2) && longest != UINT32_MAX) {
            for (int i = 0; i < 4; ++i) {
                Sequence q = random_sequence(style, alike);
                q.code = {longest, q.code[1], tables_[2].edge(false, 53)};
                q.extra = {(1u << extra_bits(0, longest)) - 1, q.extra[1], 0};
                add(q);
            }
        } else if (one_in(2)) {
            add_literals(std::min(size_t(pick(one_in(4) ? 20000 : 40)), end - raw.size()));
        }

        if (defect == Defect::few_literals) literals.resize(pick(literals.size() + 1) / (one_in(2) ? 1 : 100));
        Bytes content = literal_section(literals, literal_type, defect);
        if ((content[0] & 3) != 2) huffman_ = std::get<Huffman>(saved);
        size_t n = list.size();
        if (defect == Defect::sequence_count) n = one_in(2) ? pick(n + 1) : n + pick(30000);
        append_sequences(content, n, tables, list);
        if (!n) tables_ = std::get<0>(saved);
        if (content.size() > block_max) {
            std::tie(tables_, have_tables_, have_tree_, huffman_, recent_, first_literals_) = saved;
            raw.resize(begin);
            return;
        }
        largest_ = std::max(largest_, content.size());
        block(2, content.size(), content);
    }

    // What the sequences of the next block start from.
    Steps steps() const { return {raw.size(), recent_}; }

    // A block with these sequences. Its first literals can be given, the others are random. Given ones up to 128
    // can be stored with a Huffman table.
    void planned_block(const std::vector<Step>& steps, const Plan& plan = {}, const Bytes& first = {}) {
        std::vector<Sequence> list;
        std::array<std::vector<int>, 3> uses = {std::vector<int>(36), std::vector<int>(32), std::vector<int>(53)};
        size_t count = plan.tail;
        for (const Step& s : steps) {
            const auto code_of = [](const auto& base, uint32_t length) {
                return uint32_t(std::upper_bound(std::begin(base), std::end(base), length) - std::begin(base)) - 1;
            };
            Sequence q;
            q.code = {code_of(zfast::kLitBase, s.literals), uint32_t(std::bit_width(s.value)) - 1,
                      code_of(zfast::kMatchBase, s.match)};
            q.extra = {s.literals - zfast::kLitBase[q.code[0]], uint32_t(s.value - (uint64_t(1) << q.code[1])),
                       s.match - zfast::kMatchBase[q.code[2]]};
            for (size_t kind = 0; kind < 3; ++kind) ++uses[kind][q.code[kind]];
            count += s.literals;
            list.push_back(q);
        }

        uint32_t type = plan.literal_type < 0 ? uint32_t(pick(4)) : uint32_t(plan.literal_type);
        if (!first.empty() && type) type = *std::max_element(first.begin(), first.end()) > 128 ? 0 : 2;
        if (first.empty() && !type && count > 100000) type = 1 + uint32_t(pick(2));  // a block must fit into 128 KiB
        if (type == 3 && !have_tree_) type = 2;
        const Huffman saved = huffman_;
        if (type == 2) huffman_ = Huffman(!first.empty() ? 129 : 2 + uint32_t(pick(one_in(2) ? 128 : 12)));
        const uint8_t repeated = uint8_t(rng());
        Bytes literals = first;
        while (literals.size() < count) literals.push_back(type > 1 ? huffman_.sample() : type ? repeated : uint8_t(rng()));
        CHECK(literals.size() == count);
        Bytes content = literal_section(literals, type, Defect::none, plan.streams);
        if ((content[0] & 3) != 2) huffman_ = saved;

        if (starts_.empty()) first_literals_ = steps.empty() ? count : steps[0].literals;
        auto literal = literals.begin();
        for (const Step& s : steps) {
            raw.insert(raw.end(), literal, literal + s.literals);
            literal += s.literals;
            const uint64_t offset = offset_of(s.value, s.literals == 0, recent_);
            CHECK(offset && offset <= raw.size());
            for (uint32_t i = 0; i < s.match; ++i) raw.push_back(raw[raw.size() - offset]);
        }
        raw.insert(raw.end(), literal, literals.end());

        append_sequences(content, list.size(), list.empty() ? Bytes() : fitting_tables(uses, plan), list);
        CHECK(content.size() <= block_max);
        largest_ = std::max(largest_, content.size());
        block(2, content.size(), content);
    }

    // Random blocks until the content has this size.
    void fill_to(size_t size) {
        limit = size;
        while (raw.size() < size) {
            const size_t room = std::min(size - raw.size(), block_max), n = one_in(3) ? room : 1 + pick(room);
            const uint64_t kind = blocks() > size / 1000 + 4 ? 1 : pick(8);
            if (kind == 0) repeated_block(n);
            else if (kind == 1) raw_block(n);
            else compressed_block(Style(pick(uint64_t(Style::count))), 1 + pick(one_in(4) ? 30000 : 600));
        }
        limit = SIZE_MAX;
    }

    Case finish(std::string name, Defect defect = Defect::none) {
        Case c;
        c.name = std::move(name);
        if (starts_.empty()) raw_block(0);
        body_[starts_.back()] |= 1;
        size_t n = raw.size();
        if (defect == Defect::missing_block && starts_.size() > 1) {
            body_.erase(body_.begin(), body_.begin() + ptrdiff_t(starts_[1]));
            n -= first_block_;
        }
        const bool sound = defect == Defect::none;
        // The content size can take 1, 2, 4 or 8 bytes. If it is there it can also stand for the window.
        const bool sized = (sound || defect == Defect::small_window) && one_in(2);
        const bool single = sized && (defect == Defect::small_window || (largest_ <= n && one_in(2)));
        uint32_t flag = 0;
        if (sized) {
            flag = n >= 256 && n < 256 + 65536 && one_in(2) ? 1 : 2 + uint32_t(pick(2));
            if (single && n < 256 && one_in(2)) flag = 0;
        }
        append(c.frame, 0xFD2FB528u, 4);
        c.frame.push_back(uint8_t(flag << 6 | uint32_t(single) << 5));
        const uint64_t window_log = defect == Defect::small_window ? 10 + pick(7) : 17 + pick(12);
        if (!single) c.frame.push_back(uint8_t((window_log - 10) << 3 | pick(8)));
        if (sized) append(c.frame, flag == 1 ? n - 256 : n, size_t(1) << flag);
        append(c.frame, body_);
        c.raw_len = defect == Defect::small_output ? pick(n + 1)
                  : sound || defect >= Defect::missing_block || one_in(2) ? n : n + pick(1 << 20);
        c.strip = uint32_t(one_in(3) ? pick(std::min<size_t>(c.raw_len, 16) + 1) : 0);
        c.raw = reference(c.frame, c.raw_len);
        if (sound) {
            announce(c.name);
            CHECK(c.raw && *c.raw == raw);
            c.required = c.strip <= first_literals_;
        }
        return c;
    }
};

inline Case written_case(int i, Defect defect = Defect::none) {
    FrameWriter w;
    for (uint64_t blocks = pick(5); blocks; --blocks) {
        const uint64_t kind = pick(10);
        const size_t n = one_in(4) ? pick(block_max + 1) : pick(3000);
        if (kind == 0) w.repeated_block(n);
        else if (kind < 4) w.raw_block(n);
        else w.compressed_block(Style(pick(uint64_t(Style::count))), 1 + pick(one_in(4) ? 30000 : 600));
    }
    const Style style = Style(pick(uint64_t(Style::count)));
    w.compressed_block(style, style == Style::many ? 43000 : 1 + pick(one_in(4) ? 30000 : 600), defect);
    if (defect == Defect::none && one_in(4)) w.raw_block(pick(300));
    return w.finish("written frame " + std::to_string(i) + ", defect " + std::to_string(int(defect)), defect);
}

// Offsets of more than 64 and 128 MiB, whose extra bits leave little room for the others.
inline Case far_case() {
    FrameWriter w;
    w.raw_block(block_max);
    for (int i = 0; i < 1050; ++i) w.repeated_block(block_max);
    for (int i = 0; i < 80; ++i) w.compressed_block(i % 2 ? Style::large : Style(pick(uint64_t(Style::many))), 3000);
    return w.finish("far offsets");
}

// ---- Compressed frames ----

// Data like that of Parquet pages, and other kinds that make a compressor use different features.
inline Bytes make_data(uint64_t kind, size_t n) {
    static const char* const words[] = {
        "the ", "carefully ", "final ", "deposits ", "sleep ", "quickly ", "above ", "regular, ", "even ", "accounts. ",
        "requests ", "haggle ", "furiously ", "ironic ", "packages ", "blithely ", "among ", "express ", "foxes ",
        "bold "};
    Bytes out;
    out.reserve(n + 4096);
    uint64_t key = pick(100000);
    const size_t period = 1 + pick(40);
    auto text = [&](const std::string& s) { out.insert(out.end(), s.begin(), s.end()); };
    while (out.size() < n) {
        switch (kind) {
        case 0: out.push_back(0); break;
        case 1: out.insert(out.end(), 1 + pick(3000), uint8_t(pick(4))); break;
        case 2: out.push_back(uint8_t(rng())); break;
        case 3: append(out, 90000 + pick(10000000), 8); break;                      // prices
        case 4: append(out, key += one_in(4) ? 1 + pick(5) : 0, 8); break;          // sorted keys with repeats
        case 5: append(out, ++key, 8); break;                                       // dense keys
        case 6: append(out, 8000 + pick(2500), 4); break;                           // dates
        case 7: out.push_back(uint8_t(0x1b * pick(3) + one_in(20) * pick(256))); break;  // packed indices
        case 8: text(words[pick(20)]); break;
        case 9: append(out, 18, 4); text("Customer#" + std::to_string(1000000000 + ++key).substr(1)); break;
        case 10: for (uint64_t i = 10 + pick(30); i; --i) out.push_back(uint8_t(' ' + pick(64))); break;  // addresses
        case 11: out.push_back(out.size() < period || one_in(200) ? uint8_t(rng()) : out[out.size() - period]); break;
        case 12: {                                                                  // copies from anywhere before
            if (out.size() < 100 || one_in(3)) { append(out, rng(), 8); break; }
            const size_t length = 3 + pick(one_in(10) ? 3000 : 40), from = pick(out.size());
            for (size_t i = 0; i < length; ++i) out.push_back(out[from + i]);
            break;
        }
        default: append(out, make_data(pick(13), 1 + pick(60000))); break;
        }
    }
    out.resize(n);
    return out;
}
constexpr uint64_t data_kinds = 14;

// libzstd's compressor, looked up in a library that exports it.
class Compressor {
    decltype(&ZSTD_createCCtx) create_ = nullptr;
    decltype(&ZSTD_CCtx_reset) reset_ = nullptr;
    decltype(&ZSTD_CCtx_setParameter) set_ = nullptr;
    decltype(&ZSTD_compress2) compress_ = nullptr;
    ZSTD_CCtx* context_ = nullptr;
  public:
    using Settings = std::vector<std::pair<ZSTD_cParameter, int>>;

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

    Case make(std::string name, const Bytes& data, const Settings& settings, bool strip) {
        reset_(context_, ZSTD_reset_session_and_parameters);
        Case c;
        for (const auto& [parameter, value] : settings) {
            set_(context_, parameter, value);
            name += " " + std::to_string(int(parameter)) + "=" + std::to_string(value);
        }
        c.name = std::move(name) + " size " + std::to_string(data.size());
        announce(c.name);
        c.frame.resize(data.size() + data.size() / 100 + 1000);
        const size_t n = compress_(context_, c.frame.data(), c.frame.size(), data.data(), data.size());
        CHECK(!ZSTD_isError(n));
        c.frame.resize(n);
        c.raw_len = data.size();
        c.raw = reference(c.frame, c.raw_len);
        CHECK(c.raw && *c.raw == data);
        c.strip = strip ? uint32_t(pick(std::min<size_t>(data.size(), 16) + 1)) : 0;
        const bool checksum = c.frame[4] & 4;
        c.required = !checksum && !c.strip && n >= 9;
        return c;
    }
};

// Settings of any kind for data up to a few MiB. The frames have no checksum, which the decoders would refuse.
inline Compressor::Settings some_settings() {
    Compressor::Settings out = {{ZSTD_c_compressionLevel, int(1 + pick(one_in(4) ? 19 : 9))},
                                {ZSTD_c_contentSizeFlag, int(pick(2))}};
    const std::pair<ZSTD_cParameter, int> optional[] = {{ZSTD_c_windowLog, int(10 + pick(12))},
                                                        {ZSTD_c_strategy, int(1 + pick(9))},
                                                        {ZSTD_c_minMatch, int(3 + pick(5))},
                                                        {ZSTD_c_targetLength, int(pick(200))},
                                                        {ZSTD_c_searchLog, int(1 + pick(6))},
                                                        {ZSTD_c_enableLongDistanceMatching, 1},
                                                        {ZSTD_c_literalCompressionMode, int(pick(3))},
                                                        {ZSTD_c_targetCBlockSize, int(1340 + pick(3000))},
                                                        {ZSTD_c_maxBlockSize, int(1024 << pick(7))}};
    for (const auto& o : optional) if (one_in(4)) out.push_back(o);
    return out;
}
} // namespace zstd_frames
