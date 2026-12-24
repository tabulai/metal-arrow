// Raw Snappy blocks: src/parquet/snappy.hpp against a plain decoder that takes one byte at a time.
//
// Blocks and outputs lie right behind and right before unreadable pages, so any access outside of them ends the test.
// Each block is decoded alone and together with others.

#include "../../src/parquet/snappy.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <random>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

namespace {
using namespace ma::parquet_scan::fast;
using Bytes = std::vector<uint8_t>;
using Random = std::mt19937;

uint32_t below(Random& random, uint32_t limit) { return uint32_t(random() % limit); }

// Memory between two unreadable pages.
class Guarded {
public:
    explicit Guarded(size_t capacity) : page_(size_t(getpagesize())), bytes_((capacity / page_ + 1) * page_) {
        base_ = static_cast<uint8_t*>(mmap(nullptr, bytes_ + 2 * page_, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0));
        CHECK(base_ != MAP_FAILED);
        CHECK(!mprotect(base_, page_, PROT_NONE) && !mprotect(base_ + page_ + bytes_, page_, PROT_NONE));
    }
    ~Guarded() { munmap(base_, bytes_ + 2 * page_); }
    Guarded(const Guarded&) = delete;
    Guarded& operator=(const Guarded&) = delete;
    uint8_t* first() { return base_ + page_; }
    uint8_t* last(size_t bytes) { CHECK(bytes <= bytes_); return base_ + page_ + bytes_ - bytes; }

private:
    size_t page_, bytes_;
    uint8_t* base_;
};

void put_size(Bytes& block, uint64_t size) {
    for (; size > 127; size >>= 7) block.push_back(uint8_t(size | 128));
    block.push_back(uint8_t(size));
}
void put_number(Bytes& block, uint32_t number, unsigned bytes) {
    for (; bytes; --bytes, number >>= 8) block.push_back(uint8_t(number));
}
// `more` bytes hold the length. None are needed up to 60.
void put_literal(Bytes& block, const Bytes& text, unsigned more) {
    const auto length = uint32_t(text.size() - 1);
    block.push_back(uint8_t((more ? 59 + more : length) << 2));
    put_number(block, length, more);
    block.insert(block.end(), text.begin(), text.end());
}
// `bytes` hold the offset, or all of it that the first byte has no room for.
void put_copy(Bytes& block, uint32_t offset, uint32_t length, unsigned bytes) {
    if (bytes == 1) block.push_back(uint8_t(offset >> 8 << 5 | (length - 4) << 2 | 1));
    else block.push_back(uint8_t((length - 1) << 2 | (bytes == 2 ? 2 : 3)));
    put_number(block, offset, bytes);
}

// What the format says, or nothing if the block is damaged.
std::optional<Bytes> decode(const Bytes& block, size_t size) {
    size_t at = 0;
    uint64_t announced = 0;
    for (unsigned shift = 0;; shift += 7) {
        if (at == block.size() || shift > 28) return {};
        announced |= uint64_t(block[at] & 127) << shift;
        if (!(block[at++] & 128)) break;
    }
    if (announced != size) return {};
    Bytes out;
    const auto number = [&](unsigned bytes, uint64_t& to) {
        if (bytes > block.size() - at) return false;
        to = 0;
        for (unsigned i = 0; i < bytes; ++i) to |= uint64_t(block[at++]) << (8 * i);
        return true;
    };
    while (at < block.size()) {
        const uint8_t tag = block[at++];
        uint64_t length = (tag >> 2) + 1u, offset = 0;
        if ((tag & 3) == 0) {
            if (length > 60) {
                if (!number(unsigned(length - 60), length)) return {};
                ++length;
            }
            if (length > block.size() - at || length > size - out.size()) return {};
            for (; length; --length) out.push_back(block[at++]);
            continue;
        }
        if ((tag & 3) == 1) {
            length = ((tag >> 2) & 7) + 4;
            if (!number(1, offset)) return {};
            offset |= uint64_t(tag >> 5) << 8;
        } else if (!number((tag & 3) == 2 ? 2 : 4, offset)) {
            return {};
        }
        if (!offset || offset > out.size() || length > size - out.size()) return {};
        for (; length; --length) out.push_back(out[out.size() - offset]);
    }
    if (out.size() != size) return {};
    return out;
}

struct Block {
    Bytes bytes;
    size_t size = 0;
};

// Room for a block and its output, at one end of the memory or at the other.
class Place {
public:
    static constexpr size_t kMost = 1 << 20;

    SnappyBlock put(const Block& block, bool front, size_t tag) {
        block_ = &block;
        in_ = front ? input_.first() : input_.last(block.bytes.size());
        out_ = front ? output_.first() : output_.last(block.size);
        std::copy(block.bytes.begin(), block.bytes.end(), in_);
        // What lies on the other side of the output has to stay as it is.
        room_ = std::min<size_t>(kMost - block.size, 200);
        other_ = front ? out_ + block.size : out_ - room_;
        std::fill_n(other_, room_, uint8_t(0xA5));
        return {in_, block.bytes.size(), out_, block.size, tag};
    }
    // Compares the result with the plain decoder's.
    void check(bool good) const {
        const auto expected = decode(block_->bytes, block_->size);
        CHECK(good == expected.has_value());
        CHECK(!good || std::equal(expected->begin(), expected->end(), out_));
        CHECK(std::all_of(other_, other_ + room_, [](uint8_t b) { return b == 0xA5; }));
    }

private:
    Guarded input_{2 * kMost}, output_{kMost};
    const Block* block_ = nullptr;
    uint8_t *in_ = nullptr, *out_ = nullptr, *other_ = nullptr;
    size_t room_ = 0;
};

// Compares both decoders and returns whether they accepted the block.
bool compare(const Bytes& bytes, size_t size) {
    static Place place;
    const Block block{bytes, size};
    bool good = false;
    for (const bool front : {false, true}) {
        good = decompress_snappy(place.put(block, front, 0));
        place.check(good);
    }
    return good;
}

// The same for many blocks at once, of which two are under way at any time.
void compare_all(const std::vector<Block>& blocks, Random& random) {
    static Place places[2];
    const Block* busy[2]{};
    size_t next = 0, done = 0;
    decompress_snappy_blocks(
        [&](SnappyBlock& out) {
            CHECK(next <= blocks.size());  // nobody asks again after the last one
            if (next == blocks.size()) return ++next, false;
            const size_t at = busy[0] ? 1 : 0;
            CHECK(!busy[at]);
            busy[at] = &blocks[next];
            out = places[at].put(blocks[next++], random() & 1, at);
            return true;
        },
        [&](const SnappyBlock& block, bool good) {
            places[block.tag].check(good);
            CHECK(busy[block.tag] && block.dst_len == busy[block.tag]->size);
            busy[block.tag] = nullptr;
            ++done;
        });
    CHECK(done == blocks.size() && next == blocks.size() + 1);
}

// Elements of all kinds with random bytes. `most` limits literals.
Block random_block(Random& random, size_t size, uint32_t most) {
    Bytes elements;
    size_t made = 0;
    while (made < size) {
        const auto left = uint32_t(size - made);
        if (!made || below(random, 5) < 2) {
            Bytes text(1 + below(random, std::min(below(random, 4) ? std::min(most, 20u) : most, left)));
            for (uint8_t& byte : text) byte = uint8_t(random());
            const auto length = uint32_t(text.size() - 1);
            const unsigned least = length < 60 ? 0 : length < 256 ? 1 : length < 65536 ? 2 : 3;
            put_literal(elements, text, least + below(random, 5 - least));  // more bytes than needed are allowed
            made += text.size();
            continue;
        }
        uint32_t offset = 1 + below(random, uint32_t(below(random, 3) ? std::min<size_t>(made, 70) : made));
        if (below(random, 6) == 0) offset = uint32_t(std::min<size_t>(made, 8));
        uint32_t length = std::min(1 + below(random, 64), left);
        const bool shortest = offset < 2048 && length >= 4 && length < 12 && below(random, 4);
        put_copy(elements, offset, length, shortest ? 1 : offset < 65536 && below(random, 8) ? 2 : 4);
        made += length;
    }
    Block out{{}, size};
    put_size(out.bytes, size);
    out.bytes.insert(out.bytes.end(), elements.begin(), elements.end());
    return out;
}

void all_kinds_of_elements() {
    Random random(1);
    for (uint32_t round = 0; round < 4000; ++round) {
        const size_t size = round % 40 == 0 ? below(random, 400000) : below(random, round % 2 ? 3000 : 200);
        const Block block = random_block(random, size, round % 7 ? 100 : 70000);
        CHECK(compare(block.bytes, size));
        CHECK(!compare(block.bytes, size + 1) && (!size || !compare(block.bytes, size - 1)));
    }
}

// Every length of a copy with every short distance, right at the ends of the output and far from them.
void overlapping_copies() {
    Random random(2);
    for (uint32_t offset = 1; offset < 70; ++offset)
        for (uint32_t length = 1; length <= 64; ++length)
            for (const uint32_t behind : {0u, 1u, 63u, 300u}) {
                Bytes text(offset), rest(behind);
                for (Bytes* const bytes : {&text, &rest})
                    for (uint8_t& byte : *bytes) byte = uint8_t(random());
                Block block{{}, offset + length + behind};
                put_size(block.bytes, block.size);
                put_literal(block.bytes, text, offset > 60);
                put_copy(block.bytes, offset, length, 1 + (length < 4 || length > 11));
                if (behind) put_literal(block.bytes, rest, behind > 256 ? 2 : behind > 60);
                CHECK(compare(block.bytes, block.size));
            }
}

void damaged_blocks() {
    CHECK(compare({0}, 0) && !compare({}, 0) && !compare({0, 0, 1}, 0) && !compare({128, 128, 128, 128, 128, 0}, 0));
    CHECK(!compare({1}, 1) && compare({1, 0, 7}, 1) && !compare({1, 0}, 1) && !compare({1, 1, 1}, 1));
    // Lengths and offsets that do not fit in 32 bits once they are added to something.
    CHECK(!compare({4, 252, 255, 255, 255, 255, 1, 2, 3, 4}, 4));
    CHECK(!compare({8, 0, 9, 3, 255, 255, 255, 255}, 8));
    Random random(3);
    int accepted = 0;
    const int rounds = 60000;
    for (int round = 0; round < rounds; ++round) {
        Block block = random_block(random, 1 + below(random, round % 20 ? 300 : 3000), 100);
        if (round % 3 == 0) {
            block.bytes.resize(below(random, uint32_t(block.bytes.size())));
        } else if (round % 3 == 1) {
            for (uint32_t flips = 1 + below(random, 2); flips; --flips)
                block.bytes[below(random, uint32_t(block.bytes.size()))] ^= uint8_t(1u << below(random, 8));
        } else {
            for (size_t i = 2; i < block.bytes.size(); ++i)
                if (below(random, 60) == 0) block.bytes[i] = uint8_t(random());
        }
        accepted += compare(block.bytes, block.size);
    }
    CHECK(accepted > rounds / 20 && accepted < rounds / 2);
}

void many_blocks() {
    Random random(4);
    for (int round = 0; round < 1500; ++round) {
        std::vector<Block> blocks(below(random, 8));
        for (Block& block : blocks) {
            const uint32_t kind = below(random, 8);  // some are empty, some are small and some are damaged
            block = random_block(random, kind ? below(random, kind < 3 ? 100 : kind < 7 ? 5000 : 100000) : 0, 200);
            if (below(random, 6)) continue;
            if (random() & 1) block.bytes.resize(below(random, uint32_t(block.bytes.size())));
            else block.bytes[below(random, uint32_t(block.bytes.size()))] ^= uint8_t(1u << below(random, 8));
        }
        compare_all(blocks, random);
    }
}
} // namespace

int main() {
    all_kinds_of_elements();
    overlapping_copies();
    damaged_blocks();
    many_blocks();
    std::puts("snappy: ok");
}
