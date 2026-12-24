#pragma once
// Writes Zstd frames from blocks and sequences that a test chooses, valid or not. The entropy coding around them is
// always sound, with tables picked at random among those that hold the needed symbols. Such frames get past every
// check of the bit streams, so that wrong offsets, lengths and sizes are left for the code behind.

#include "../../src/parquet/zstd_fast.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace sequence_frames {
namespace zfast = ma::parquet_scan::zfast;
namespace entropy = ma::parquet_scan::het::detail_zstd;
using Bytes = std::vector<uint8_t>;

inline std::mt19937_64 rng;
inline uint64_t pick(uint64_t n) { return rng() % n; }
inline bool one_in(uint64_t n) { return pick(n) == 0; }

inline void append(Bytes& to, const Bytes& more) { to.insert(to.end(), more.begin(), more.end()); }
inline void append(Bytes& to, uint64_t value, size_t bytes) {
    for (size_t i = 0; i < bytes; ++i) to.push_back(uint8_t(value >> (8 * i)));
}

// Collects bits from the lowest to the highest.
class Bits {
public:
    void put(uint64_t value, uint32_t bits) {
        bits_ |= value << count_;
        for (count_ += bits; count_ >= 8; count_ -= 8, bits_ >>= 8) out_.push_back(uint8_t(bits_));
    }
    Bytes finish() {
        if (count_) out_.push_back(uint8_t(bits_));
        return std::move(out_);
    }

private:
    Bytes out_;
    uint64_t bits_ = 0;
    uint32_t count_ = 0;
};

// A distribution of symbols, with the states of its decoder.
struct Table {
    struct State { uint32_t symbol = 0, bits = 0, next = 0; };
    uint32_t log = 0;
    std::vector<int> count;       // -1: too rare for a state of its own, but it gets one
    std::vector<State> states;
    std::vector<uint16_t> from;   // [symbol << log | next state]: the state to come from

    Table() = default;
    Table(uint32_t table_log, std::vector<int> counts) : log(table_log), count(std::move(counts)) {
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
    static Table single(uint32_t symbol) {
        std::vector<int> counts(symbol + 1);
        counts[symbol] = 1;
        return Table(0, std::move(counts));
    }
    // One with these symbols and maybe some more of the first `symbols`.
    static Table random(const std::vector<bool>& used, uint32_t max_log, uint32_t symbols) {
        std::vector<uint32_t> chosen;
        for (uint32_t s = 0; s < used.size(); ++s) if (used[s]) chosen.push_back(s);
        const size_t needed = chosen.size();
        for (uint64_t more = one_in(2) ? pick(6) : 0; more; --more) {
            const uint32_t s = uint32_t(pick(symbols));
            if (std::find(chosen.begin(), chosen.end(), s) == chosen.end()) chosen.push_back(s);
        }
        const uint32_t least = std::max(5u, uint32_t(std::bit_width(chosen.size() - 1)));
        const uint32_t log = one_in(3) ? max_log : least + uint32_t(pick(max_log - least + 1));
        std::vector<int> count(*std::max_element(chosen.begin(), chosen.end()) + 1);
        int left = 1 << log;
        for (const uint32_t s : chosen) count[s] = one_in(3) ? 1 : -1;
        left -= int(chosen.size());
        while (left) {
            const int n = int(1 + pick(uint64_t(left)));
            int& c = count[chosen[pick(one_in(4) ? chosen.size() : needed)]];
            c = std::abs(c) + n;
            left -= n;
        }
        return Table(log, std::move(count));
    }
    // The largest one, where each of these symbols has a single state, so that every step to another state takes the most
    // bits. Some other symbol has the rest.
    static Table rare(const std::vector<bool>& used, uint32_t max_log) {
        std::vector<int> count(used.begin(), used.end());
        *std::find(count.begin(), count.end(), 0) = (1 << max_log) - int(std::count(used.begin(), used.end(), true));
        return Table(max_log, std::move(count));
    }
    bool holds(const std::vector<bool>& used) const {
        for (size_t s = 0; s < used.size(); ++s) if (used[s] && (s >= count.size() || !count[s])) return false;
        return true;
    }
    uint32_t state_of(uint32_t symbol) const { return from[symbol << log | pick(states.size())]; }

    Bytes description() const {
        Bits bits;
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

// Literals, and then a match, as the format sees them. The values 1 to 3 name a recent offset, others are the
// offset + 3.
struct Sequence {
    uint32_t literals = 0, value = 0, match = 0;
};

struct Block {
    enum Type { raw, repeated, compressed } type = raw;
    Bytes literals;           // or the bytes of a raw block
    uint32_t count = 0;       // how often a repeated block has its byte, literals[0]
    std::vector<Sequence> sequences;

    // What it decodes to.
    size_t size() const {
        size_t n = type == repeated ? count : literals.size();
        for (const Sequence& s : sequences) n += s.match;
        return n;
    }
};

// Where the parts of a frame are that are worth damaging. If the last block has sequences, the last seven are the modes
// of its tables, the three tables, its bit stream, its header and its last byte.
struct Frame {
    Bytes bytes;
    std::vector<size_t> marks;
};

class Writer {
public:
    bool rare = false;  // whether all symbols are rare ones
    // `size` is what the frame says it decodes to, if it says so. The window is one that fits, or that of `window_byte`.
    Frame write(const std::vector<Block>& blocks, uint64_t size, int window_byte = -1) {
        Frame body;
        have_tables_ = false;
        size_t largest = 0;  // of the blocks, stored or decoded, which the window has to hold
        for (size_t i = 0; i < blocks.size(); ++i) {
            const Block& b = blocks[i];
            const Bytes content = b.type == Block::compressed ? compressed(b, body, body.bytes.size() + 3) : b.literals;
            body.marks.push_back(body.bytes.size());
            const size_t count = b.type == Block::repeated ? b.count : content.size();
            append(body.bytes, uint64_t(i + 1 == blocks.size()) | uint64_t(b.type) << 1 | count << 3, 3);
            append(body.bytes, content);
            body.marks.push_back(body.bytes.size() - 1);
            largest = std::max({largest, count, b.size()});
        }
        largest = std::min<size_t>(largest, 128 << 10);

        // The size is missing or takes 1, 2, 4 or 8 bytes. If the content is the window, there is always a size.
        const bool single = window_byte < 0 && largest <= size && one_in(3);
        uint32_t format = uint32_t(pick(4));
        if ((format == 0 && single && size > 255) || (format == 1 && (size < 256 || size >= 65536 + 256))) format = 2;
        Frame out;
        append(out.bytes, 0xFD2FB528u, 4);
        out.bytes.push_back(uint8_t(format << 6 | uint32_t(single) << 5));
        if (!single) {
            uint32_t window;  // of 1 KiB to 3.75 GiB
            do window = uint32_t(pick(22 << 3)); while ((uint64_t(8 + (window & 7)) << (7 + (window >> 3))) < largest);
            out.bytes.push_back(uint8_t(window_byte < 0 ? window : uint32_t(window_byte)));
        }
        if (format || single) append(out.bytes, format == 1 ? size - 256 : size, size_t(1) << format);
        out.marks = {4, 5};
        for (const size_t mark : body.marks) out.marks.push_back(out.bytes.size() + mark);
        append(out.bytes, body.bytes);
        return out;
    }

private:
    struct Codes { std::array<uint32_t, 3> code, extra; };  // literal length, offset, match length

    static uint32_t extra_bits(int kind, uint32_t code) {
        return kind == 0 ? entropy::LL_BITS[code] : kind == 1 ? code : entropy::ML_BITS[code];
    }
    template <size_t N>
    static uint32_t code_of(const uint32_t (&base)[N], uint32_t length) {
        return uint32_t(std::upper_bound(base, base + N, length) - base) - 1;
    }
    static Codes codes_of(const Sequence& s) {
        Codes c;
        c.code = {code_of(zfast::kLitBase, s.literals), uint32_t(std::bit_width(s.value)) - 1, code_of(zfast::kMatchBase, s.match)};
        c.extra = {s.literals - zfast::kLitBase[c.code[0]], s.value - (1u << c.code[1]), s.match - zfast::kMatchBase[c.code[2]]};
        return c;
    }

    Bytes compressed(const Block& b, Frame& frame, size_t begin) {
        Bytes out;
        const size_t n = b.literals.size();
        const bool alike = n && std::all_of(b.literals.begin(), b.literals.end(), [&](uint8_t c) { return c == b.literals[0]; });
        const uint32_t type = n ? alike && !one_in(4) : one_in(8), format = n < 32 && !one_in(4) ? 0 : n < 4096 && !one_in(4) ? 1 : 3;
        append(out, format ? type | format << 2 | n << 4 : type | n << 3, format ? (format + 3) / 2 : 1);
        if (type) out.push_back(n ? b.literals[0] : uint8_t(rng()));
        else append(out, b.literals);
        const size_t count = b.sequences.size();
        frame.marks.push_back(begin + out.size());
        if (count < 128 && !one_in(8)) append(out, count, 1);
        else if (count < 0x7f00) append(out, 128 + (count >> 8) + ((count & 255) << 8), 2);
        else append(out, 255 + ((count - 0x7f00) << 8), 3);
        if (!count) return out;

        std::vector<Codes> codes;
        std::vector<bool> used[3] = {std::vector<bool>(36), std::vector<bool>(32), std::vector<bool>(53)};
        for (const Sequence& s : b.sequences) {
            codes.push_back(codes_of(s));
            for (size_t kind = 0; kind < 3; ++kind) used[kind][codes.back().code[kind]] = true;
        }
        frame.marks.push_back(begin + out.size());
        const size_t modes = out.size();
        out.push_back(0);
        for (size_t kind = 0; kind < 3; ++kind) {
            frame.marks.push_back(begin + out.size());
            out[modes] |= uint8_t(choose(kind, used[kind], out) << (6 - 2 * kind));
        }
        have_tables_ = true;
        frame.marks.push_back(begin + out.size());
        append(out, sequence_bits(codes));
        return out;
    }

    // Picks a table for one kind of symbols and says in `out` what it is. Returns its mode.
    uint32_t choose(size_t kind, const std::vector<bool>& used, Bytes& out) {
        Table& t = tables_[kind];
        const uint32_t max_log = kind == 1 ? 8 : 9;
        if (rare) {
            t = Table::rare(used, max_log);
            append(out, t.description());
            return 2;
        }
        if (have_tables_ && one_in(2) && t.holds(used)) return 3;
        if (one_in(2)) {
            Table standard = kind == 0 ? Table(6, {std::begin(entropy::LL_DEF), std::end(entropy::LL_DEF)})
                           : kind == 1 ? Table(5, {std::begin(entropy::OF_DEF), std::end(entropy::OF_DEF)})
                                       : Table(6, {std::begin(entropy::ML_DEF), std::end(entropy::ML_DEF)});
            if (standard.holds(used)) {
                t = std::move(standard);
                return 0;
            }
        }
        if (one_in(2) && std::count(used.begin(), used.end(), true) == 1) {
            const uint32_t s = uint32_t(std::find(used.begin(), used.end(), true) - used.begin());
            t = Table::single(s);
            out.push_back(uint8_t(s));
            return 1;
        }
        t = Table::random(used, max_log, uint32_t(used.size()));
        append(out, t.description());
        return 2;
    }

    Bytes sequence_bits(const std::vector<Codes>& codes) const {
        Bits bits;
        std::array<uint32_t, 3> state{};
        for (size_t i = codes.size(); i-- > 0;) {
            const Codes& c = codes[i];
            for (const size_t kind : {1, 2, 0}) {
                const Table& t = tables_[kind];
                uint32_t& s = state[kind];
                if (i + 1 == codes.size()) {
                    s = t.state_of(c.code[kind]);
                    continue;
                }
                const uint32_t before = t.from[c.code[kind] << t.log | s];
                bits.put(s - t.states[before].next, t.states[before].bits);
                s = before;
            }
            for (const int kind : {0, 2, 1}) bits.put(c.extra[size_t(kind)], extra_bits(kind, c.code[size_t(kind)]));
        }
        for (const size_t kind : {2, 1, 0}) bits.put(state[kind], tables_[kind].log);
        bits.put(1, 1);  // marks the end, where reading begins
        return bits.finish();
    }

    std::array<Table, 3> tables_;
    bool have_tables_ = false;
};

// Makes up blocks that together decode to `size` bytes. `start` is what these begin with.
class Composer {
public:
    std::vector<Block> compose(size_t size, const Bytes& start, size_t most_blocks) {
        size_ = size;
        start_ = start;
        at_ = 0;
        recent_ = {1, 4, 8};
        std::vector<Block> blocks;
        choose_profile();
        while (at_ < size || blocks.empty()) {
            const size_t left = size - at_;
            const bool last = blocks.size() + 1 >= most_blocks;
            size_t n = last || one_in(2) ? left : pick(left + 1);
            n = std::min<size_t>(n, 128 << 10);
            const uint64_t kind = pick(12);
            // A raw block takes the room of its bytes in the file, and repeated bytes cannot be the start.
            if (kind == 0 || (at_ < start.size() && n < 16)) blocks.push_back(raw(n));
            else if (kind == 1 && at_ >= start.size()) blocks.push_back(repeated(n));
            else blocks.push_back(compressed(n));
            if (blocks.size() >= most_blocks && at_ < size) {  // cannot happen for pages of at most 128 KiB
                most_blocks = blocks.size() + 1;
            }
            if (one_in(5)) choose_profile();
        }
        return blocks;
    }
    uint32_t largest_value = 0;  // of all blocks so far

private:
    // Which lengths and offsets a block prefers. Each list has a few, so that whole windows can be alike.
    struct Profile {
        std::vector<uint32_t> literals, matches, offsets;
        uint64_t recent = 1;    // one in so many offsets is a recent one
        uint32_t alphabet = 256;
    } profile_;

    static std::vector<uint32_t> some(uint32_t kinds) {
        std::vector<uint32_t> out(1 + pick(3));
        for (uint32_t& k : out) k = uint32_t(pick(kinds));
        return out;
    }
    void choose_profile() {
        profile_ = {some(7), some(7), some(9), 1 + pick(one_in(2) ? 2 : 10), one_in(3) ? 1u : one_in(2) ? 4u : 256u};
        if (one_in(6)) profile_ = {{0}, {uint32_t(pick(3))}, some(9), 1, 256};     // only recent offsets, without literals
        if (one_in(6)) profile_ = {{0, 4}, {4, 5}, {1}, 1 + pick(3), 256};         // values that repeat
    }
    static uint32_t length(uint32_t kind) {
        switch (kind) {
        case 0: return 0;
        case 1: return uint32_t(pick(4));
        case 2: return uint32_t(pick(16));
        case 3: return uint32_t(pick(80));
        case 4: return uint32_t(8 * pick(20));
        case 5: return uint32_t(pick(one_in(3) ? 3000 : 300));
        default: return one_in(20) ? uint32_t(pick(70000)) : uint32_t(pick(40));
        }
    }
    uint32_t offset() const {
        const uint64_t at = at_;
        uint64_t out;
        switch (profile_.offsets[pick(profile_.offsets.size())]) {
        case 0: out = 1 + pick(8); break;                       // copies its own bytes within a word
        case 1: out = 8; break;
        case 2: out = 8 * (1 + pick(16)); break;
        case 3: out = 1 + pick(40); break;
        case 4: out = at - pick(std::min<uint64_t>(at, 12)); break;  // from the first bytes of the page
        case 5: out = 1 + pick(at); break;
        case 6: out = 1 + pick(1100); break;                    // from the window before
        case 7: out = 8 * (1 + pick(at / 8 + 1)); break;
        default: out = (at & 1023) + pick(17) - 8; break;       // around the start of the window
        }
        return uint32_t(out >= 1 && out <= at ? out : at);
    }
    uint8_t literal() {
        const uint8_t b = at_ < start_.size() ? start_[at_] : profile_.alphabet == 1 ? same_ : uint8_t(pick(profile_.alphabet));
        ++at_;
        return b;
    }
    // The offset that a value names, which becomes the most recent one. 0 if there is none.
    static uint32_t resolve(uint32_t value, bool no_literals, std::array<uint32_t, 3>& recent) {
        if (value > 3) {
            recent = {value - 3, recent[0], recent[1]};
            return recent[0];
        }
        const uint32_t slot = value - 1 + no_literals, offset = slot < 3 ? recent[slot] : recent[0] - 1;
        if (slot) recent = {offset, recent[0], slot == 1 ? recent[2] : recent[1]};
        return offset;
    }

    Block raw(size_t n) {
        Block b;
        while (n--) b.literals.push_back(literal());
        return b;
    }
    Block repeated(size_t n) {
        Block b;
        b.type = Block::repeated;
        b.count = uint32_t(n);
        b.literals = {uint8_t(rng())};
        at_ += n;
        return b;
    }
    Block compressed(size_t n) {
        Block b;
        b.type = Block::compressed;
        same_ = uint8_t(rng());
        const size_t end = at_ + n;
        for (int misses = 0; misses < 8;) {
            Sequence s;
            s.literals = length(profile_.literals[pick(profile_.literals.size())]);
            if (at_ + s.literals < std::max<size_t>(start_.size(), 1)) s.literals = uint32_t(std::max<size_t>(start_.size(), 1) - at_);
            s.match = std::max(3u, length(profile_.matches[pick(profile_.matches.size())]));
            const size_t room = end - at_;
            if (s.literals + 3 > room) { ++misses; continue; }
            s.match = uint32_t(std::min<size_t>(s.match, room - s.literals));
            for (uint32_t i = 0; i < s.literals; ++i) b.literals.push_back(literal());
            std::array<uint32_t, 3> recent = recent_;
            s.value = one_in(profile_.recent) ? uint32_t(1 + pick(3)) : offset() + 3;
            uint32_t distance = resolve(s.value, !s.literals, recent);
            if (!distance || distance > at_) {
                recent = recent_;
                s.value = offset() + 3;
                distance = resolve(s.value, !s.literals, recent);
            }
            recent_ = recent;
            largest_value = std::max(largest_value, s.value);
            at_ += s.match;
            b.sequences.push_back(s);
            if (one_in(2000)) break;
        }
        // What is left are literals. Many of them would make the frame large, so a long rest repeats one byte.
        if (end - at_ > 2000) profile_.alphabet = 1;
        while (at_ < end) b.literals.push_back(literal());
        return b;
    }

    size_t size_ = 0, at_ = 0;
    Bytes start_;
    std::array<uint32_t, 3> recent_{};
    uint8_t same_ = 0;
};

} // namespace sequence_frames
