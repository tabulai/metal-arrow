#pragma once
// Decodes raw Snappy blocks, the default compression of many Parquet writers.
//
// A block is a list of elements, each either literal bytes or a copy of earlier output. In a page of
// numbers most elements have less than 16 bytes, and whether one is a copy is close to random. So the
// hot loop does not branch on it: a table says for every first byte how long the element is and where
// its bytes come from, and 16 bytes are moved at a time. An element has to wait for the first byte of the
// one before, which says where it starts. So two blocks are decoded together. The ends of the blocks and
// rare elements take a step that checks everything.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ma::parquet_scan::fast {

// A block to decode, which must have exactly `dst_len` bytes of output.
struct SnappyBlock {
    const uint8_t* src = nullptr;
    size_t src_len = 0;
    uint8_t* dst = nullptr;
    size_t dst_len = 0;
    size_t tag = 0;  // caller's identifier
};

namespace detail_snappy {

struct Element {
    uint16_t length;      // of its output
    uint16_t base, mask;  // offset of a copy: the base plus these bits of the two bytes after the first
    uint16_t literal;     // all bits or none
};

// An offset that is smaller than the length sends an element to the careful step. Copies have one if they overlap
// their output, and here all elements get one that say their length or offset in more than two bytes.
inline constexpr std::array<Element, 256> kElements = [] {
    std::array<Element, 256> out{};
    for (unsigned tag = 0; tag < 256; ++tag) {
        const unsigned high = tag >> 2;
        const auto length = uint16_t(high + 1);
        switch (tag & 3) {
        case 0: out[tag] = {length, uint16_t(length > 60 ? 0 : 64), 0, 0xffff}; break;
        case 1: out[tag] = {uint16_t((high & 7) + 4), uint16_t((tag >> 5) << 8), 0xff, 0}; break;
        case 2: out[tag] = {length, 0, 0xffff, 0}; break;
        case 3: out[tag] = {length, 0, 0, 0}; break;
        }
    }
    return out;
}();

// How far a block is decoded.
struct State {
    const uint8_t *in = nullptr, *in_end = nullptr;
    uint8_t *begin = nullptr, *out = nullptr, *out_end = nullptr;
    bool good = false;  // or damaged

    State() = default;
    explicit State(const SnappyBlock& block) noexcept
        : in(block.src), in_end(in + block.src_len), begin(block.dst), out(begin), out_end(begin + block.dst_len) {
        // The block starts with the size of its output, seven bits in each byte.
        uint64_t size = 0;
        unsigned shift = 0;
        do {
            if (in == in_end || shift > 28) return;
            size |= uint64_t(*in & 127) << shift;
            shift += 7;
        } while (*in++ & 128);
        good = size == block.dst_len;
    }
};

// Takes one element with every check.
__attribute__((noinline)) inline void careful_step(State& s) noexcept {
    s.good = false;
    const uint8_t tag = *s.in++;
    const size_t type = tag & 3;
    size_t length = size_t(tag >> 2) + 1;
    const size_t more = type == 0 ? (length > 60 ? length - 60 : 0) : type == 3 ? 4 : type;  // bytes after the tag
    if (size_t(s.in_end - s.in) < more) return;
    uint32_t number = 0;
    std::memcpy(&number, s.in, more);
    s.in += more;
    if (type == 0) {
        if (more) length = size_t(number) + 1;
        if (length > size_t(s.in_end - s.in) || length > size_t(s.out_end - s.out)) return;
        std::memcpy(s.out, s.in, length);
        s.in += length;
    } else {
        if (type == 1) length = ((tag >> 2) & 7) + 4;
        const size_t offset = type == 1 ? size_t(tag >> 5) << 8 | number : number;
        if (!offset || offset > size_t(s.out - s.begin) || length > size_t(s.out_end - s.out)) return;
        // One after the other, because they may be among those that are being written.
        for (size_t i = 0; i < length; ++i) s.out[i] = (s.out - offset)[i];
    }
    s.out += length;
    s.good = true;
}

// Decodes the rest of a block. False if it is damaged.
inline bool finish(State& s) noexcept {
    while (s.good && s.in < s.in_end) careful_step(s);
    return s.good && s.out == s.out_end;
}

// The hot loop reads at most this many bytes of the block for an element, and writes at most so many.
inline constexpr ptrdiff_t kMostRead = 65, kMostWritten = 64;

inline bool has_room(const State& s) noexcept {
    return s.good && s.in_end - s.in >= kMostRead && s.out_end - s.out >= kMostWritten;
}

inline void copy16(uint8_t* to, const uint8_t* from) noexcept {
    uint64_t bytes[2];
    std::memcpy(bytes, from, 16);
    std::memcpy(to, bytes, 16);
}

// The hot loop's own copy of a state. Everything here has to be inlined, or the compiler keeps it in memory.
class Cursor {
public:
    [[gnu::always_inline]] explicit Cursor(State& state) noexcept
        : state_(state), in_last_(state.in_end - kMostRead + 1), out_last_(state.out_end - kMostWritten) { load(); }
    [[gnu::always_inline]] bool has_room() const noexcept { return (in_ <= in_last_) & (out_ <= out_last_); }
    [[gnu::always_inline]] void save() const noexcept {
        state_.in = in_ - 1;
        state_.out = out_;
    }

    // Takes one element. False if the block is damaged.
    [[gnu::always_inline]] bool step() noexcept {
        Element e;
        std::memcpy(&e, &kElements[tag_], sizeof(e));
        uint16_t bytes;
        std::memcpy(&bytes, in_, 2);
        const size_t length = e.length, offset = size_t(e.base) + (bytes & e.mask);
        const size_t made = size_t(out_ - state_.begin) | e.literal;
        const size_t type = tag_ & 3, literal = (tag_ >> 2) + 1;
        const size_t more = type ? type : literal;
        if (__builtin_expect((offset < length) | (offset > made), 0)) {
            if (offset != 8 || made < 8) {
                save();
                careful_step(state_);
                load();
                return state_.good;
            }
            // The same 64-bit number again and again.
            uint64_t number;
            std::memcpy(&number, out_ - 8, 8);
            for (size_t i = 0; i < 64; i += 8) std::memcpy(out_ + i, &number, 8);
        } else {
            const uint8_t* const from = type ? out_ - offset : in_;
            copy16(out_, from);
            if (__builtin_expect(length > 16, 0))
                for (size_t i = 16; i < 64; i += 16) copy16(out_ + i, from + i);
        }
        tag_ = in_[more];
        in_ += more + 1;
        out_ += length;
        return true;
    }

private:
    [[gnu::always_inline]] void load() noexcept {
        tag_ = state_.in < state_.in_end ? *state_.in : 0;
        in_ = state_.in + 1;
        out_ = state_.out;
    }

    State& state_;
    const uint8_t *const in_last_, *const out_last_;
    const uint8_t* in_;  // behind the first byte of the next element
    size_t tag_;         // which is this one
    uint8_t* out_;
};

// Decodes blocks that have room until one of them has none.
inline void run(State& state) noexcept {
    Cursor at(state);
    do {
        if (!at.step()) break;
    } while (at.has_room());
    at.save();
}
inline void run(State& first, State& second) noexcept {
    Cursor a(first), b(second);
    do {
        if (!a.step() || !b.step()) break;
    } while (a.has_room() && b.has_room());
    a.save();
    b.save();
}

} // namespace detail_snappy

// Decodes blocks on the calling thread, two at a time. Never reads or writes outside of a block and its output.
//   next(SnappyBlock&) -> bool      supplies a block, or false after the last one
//   done(const SnappyBlock&, bool)  whether it could be decoded
template <class Next, class Done>
void decompress_snappy_blocks(Next&& next, Done&& done) {
    using namespace detail_snappy;
    struct Work {
        SnappyBlock block;
        State state;
    };
    Work work[2];
    Work* active[2];
    int count = 0;
    bool more = true;
    // Takes blocks until one is large enough for the hot loop.
    const auto refill = [&](Work& w) {
        while (more && (more = next(w.block))) {
            w.state = State(w.block);
            if (has_room(w.state)) return true;
            done(w.block, finish(w.state));
        }
        return false;
    };
    for (Work& w : work)
        if (refill(w)) active[count++] = &w;
    while (count) {
        if (count == 2) run(active[0]->state, active[1]->state);
        else run(active[0]->state);
        for (int k = count - 1; k >= 0; --k) {
            Work& w = *active[k];
            if (has_room(w.state)) continue;
            done(w.block, finish(w.state));
            if (!refill(w)) active[k] = active[--count];
        }
    }
}

// Decodes a single block. False if it is damaged.
inline bool decompress_snappy(const SnappyBlock& block) noexcept {
    detail_snappy::State state(block);
    if (detail_snappy::has_room(state)) detail_snappy::run(state);
    return detail_snappy::finish(state);
}

} // namespace ma::parquet_scan::fast
