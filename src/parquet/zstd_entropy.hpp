#pragma once
// Zstd entropy decoding on the CPU: FSE tables and Huffman literals.

#include "fast_parquet.hpp"

#include <algorithm>
#include <iterator>
#include <utility>

namespace ma::parquet_scan::het {

using namespace fast;

namespace detail_zstd {

static constexpr uint8_t LL_BITS[36] = {
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    1,1,1,1,2,2,3,3,4,6,7,8,9,10,11,12,
    13,14,15,16
};
static constexpr uint8_t ML_BITS[53] = {
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    1,1,1,1,2,2,3,3,4,4,5,7,8,9,10,11,
    12,13,14,15,16
};
static constexpr int16_t LL_DEF[36] = {
    4,3,2,2,2,2,2,2,2,2,2,2,2,1,1,1,2,2,
    2,2,2,2,2,2,2,3,2,1,1,1,1,1,-1,-1,-1,-1
};
static constexpr int16_t ML_DEF[53] = {
    1,4,3,2,2,2,2,2,2,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1
};
static constexpr int16_t OF_DEF[29] = {
    1,1,1,1,1,1,2,2,2,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,-1,-1,-1,-1,-1
};

// Writes the entry of state `state` in a table of 1 << log entries: the decoder emits `symbol`, reads
// `bits` bits and adds them to `next`. The layout is the one that zstd_decode.h describes.
inline void put_entry(uint16_t* table, uint32_t log, uint32_t state, uint32_t symbol, uint32_t bits, uint32_t next) noexcept {
    const uint32_t size = 1u << log, slot = 2 * state;
    table[slot < size ? slot : slot - size + 1] = uint16_t(symbol << 10 | 2 * next | ((1u << bits) - 1));
}

// Builds the table of a valid distribution of up to 53 symbols, with up to 512 states.
inline void build_fse_packed(const int16_t* norm, uint32_t nsyms, uint32_t tlog, uint16_t* tbl) noexcept {
    const uint32_t tsz = 1u << tlog;
    uint32_t high = tsz - 1u;
    uint16_t snext[256];
    uint8_t spos[512];
    for (uint32_t s = 0; s < nsyms; ++s) {
        if (norm[s] == -1) { spos[high--] = uint8_t(s); snext[s] = 1; }
        else snext[s] = uint16_t(norm[s]);
    }
    const uint32_t step = (tsz >> 1) + (tsz >> 3) + 3u;
    const uint32_t mask = tsz - 1u;
    uint32_t pos = 0;
    for (uint32_t s = 0; s < nsyms; ++s) {
        for (int i = 0; i < norm[s]; ++i) {
            spos[pos] = uint8_t(s);
            do { pos = (pos + step) & mask; } while (pos > high);
        }
    }
    for (uint32_t i = 0; i < tsz; ++i) {
        const uint8_t s = spos[i];
        const uint32_t ns = snext[s]++;
        const uint32_t nb = tlog - (31u - __builtin_clz(ns));
        put_entry(tbl, tlog, i, s, nb, (ns << nb) - tsz);
    }
}

struct Norm {
    int16_t count[64];
    uint32_t symbols = 0, log = 0;
};

// Parses an FSE distribution of at most 64 symbols. Returns the bytes used, or 0 if it is invalid.
inline size_t read_norm(const uint8_t* src, size_t len, uint32_t max_symbol, uint32_t max_log, Norm& out) noexcept {
    size_t bit = 0;
    auto peek = [&](uint32_t n) noexcept -> uint32_t {
        const size_t byte = bit >> 3;
        uint32_t v = 0;
        if (byte + 4 <= len) v = load_u32(src + byte);
        else for (size_t i = 0; i < 4 && byte + i < len; ++i) v |= uint32_t(src[byte + i]) << (i * 8);
        return (v >> (bit & 7)) & ((1u << n) - 1);
    };
    if (!len) return 0;
    out.log = peek(4) + 5;
    bit += 4;
    if (out.log > max_log) return 0;
    std::fill(std::begin(out.count), std::end(out.count), int16_t(0));
    int remaining = (1 << out.log) + 1;
    int threshold = 1 << out.log;
    uint32_t width = out.log + 1, symbol = 0;
    bool previous_zero = false;
    while (remaining > 1 && symbol <= max_symbol) {
        if (previous_zero) {
            uint32_t repeat;
            do {
                repeat = peek(2);
                bit += 2;
                symbol += repeat;
            } while (repeat == 3 && symbol <= max_symbol);
            if (symbol > max_symbol) return 0;
        }
        const uint32_t cutoff = uint32_t(2 * threshold - 1 - remaining);
        uint32_t value = peek(width - 1);
        if (value < cutoff) {
            bit += width - 1;
        } else {
            value = peek(width);
            bit += width;
            if (value >= uint32_t(threshold)) value -= cutoff;
        }
        const int count = int(value) - 1;
        remaining -= count < 0 ? 1 : count;
        out.count[symbol++] = int16_t(count);
        previous_zero = count == 0;
        while (remaining < threshold) {
            --width;
            threshold >>= 1;
        }
    }
    const size_t bytes = (bit + 7) >> 3;
    if (remaining != 1 || bytes > len) return 0;
    out.symbols = symbol;
    return bytes;
}

// Reads a distribution and builds its table. Returns the bytes used, or 0 if it is invalid.
inline size_t read_fse_packed(const uint8_t* src, size_t len, uint32_t max_symbol, uint32_t max_log,
                              uint16_t* table, Norm& norm) noexcept {
    const size_t used = read_norm(src, len, max_symbol, max_log, norm);
    if (used) build_fse_packed(norm.count, norm.symbols, norm.log, table);
    return used;
}

// Fast CPU backward bitstream reader for Huffman literals.
struct CpuRevBits {
    const uint8_t* start = nullptr;
    const uint8_t* ptr = nullptr;
    uint64_t bitC = 0;
    uint32_t bitsConsumed = 0;

    bool init(const uint8_t* p, size_t len) noexcept {
        if (len == 0 || p[len - 1] == 0) return false;
        start = p;
        const uint32_t top = 31u - __builtin_clz(uint32_t(p[len - 1]));
        if (len >= 8) {
            ptr = p + len - 8;
            bitC = load_u64(ptr);
            bitsConsumed = 8u - top;
        } else {
            ptr = p;
            uint64_t v = 0;
            for (size_t i = 0; i < len; ++i) v |= uint64_t(p[i]) << (i * 8u);
            bitC = v;
            bitsConsumed = 64u - uint32_t((len - 1u) * 8u + top);
        }
        return true;
    }
    inline void reload() noexcept {
        const uint32_t bytes = bitsConsumed >> 3;
        if (ptr >= start + bytes) {
            ptr -= bytes;
            bitsConsumed &= 7u;
            bitC = load_u64(ptr);
        } else if (ptr > start) {
            const uint32_t avail = static_cast<uint32_t>(ptr - start);
            ptr = start;
            bitsConsumed -= avail << 3;
            bitC = load_u64(ptr);
        }
    }
    inline uint32_t peek(uint32_t nb) const noexcept {
        return nb ? static_cast<uint32_t>((bitC << bitsConsumed) >> (64u - nb)) : 0u;
    }
    inline void consume(uint32_t nb) noexcept { bitsConsumed += nb; }
    inline uint32_t read(uint32_t nb) noexcept {
        const uint32_t v = peek(nb);
        bitsConsumed += nb;
        return v;
    }
    inline bool at_end_and_insufficient(uint32_t nb) const noexcept {
        return ptr == start && bitsConsumed + nb > 64u;
    }
};

// Indexed by the next eleven bits; shorter codes fill several entries.
struct CpuHuffTable {
    static constexpr uint32_t index_bits = 11;
    uint16_t tbl[(1 << index_bits) + 8]; // (sym << 8) | nb_bits; filling it may write past the last entry
    uint32_t max_bits = 0;
    bool valid = false;
};

// Decodes Huffman weights, which two FSE states produce in turn until the bits run out. Returns their
// number, or 0 if the stream is invalid.
inline uint32_t decode_huff_weights(const uint8_t* src, size_t len, uint8_t (&weights)[256]) noexcept {
    struct Entry { uint8_t next, weight, bits, back; };  // back is 63 - bits
    Norm norm;
    // Codes have at most eleven bits, so there is no weight above eleven.
    const size_t head = read_norm(src, len, 11, 6, norm);
    if (!head || head >= len) return 0;
    Entry table[64];
    const uint32_t size = 1u << norm.log, mask = size - 1, step = (size >> 1) + (size >> 3) + 3;
    uint8_t spread[64], next[12];
    uint32_t high = size - 1;
    for (uint32_t s = 0; s < norm.symbols; ++s) {
        next[s] = uint8_t(norm.count[s] == -1 ? 1 : norm.count[s]);
        if (norm.count[s] == -1) spread[high--] = uint8_t(s);
    }
    for (uint32_t s = 0, p = 0; s < norm.symbols; ++s)
        for (int i = 0; i < norm.count[s]; ++i) {
            spread[p] = uint8_t(s);
            do p = (p + step) & mask; while (p > high);
        }
    for (uint32_t i = 0; i < size; ++i) {
        const uint32_t s = spread[i], n = next[s]++, bits = norm.log - (31 - uint32_t(__builtin_clz(n)));
        table[i] = {uint8_t((n << bits) - size), uint8_t(s), uint8_t(bits), uint8_t(63 - bits)};
    }

    const uint8_t* const start = src + head;
    CpuRevBits rb;
    if (!rb.init(start, len - head) || rb.at_end_and_insufficient(2 * norm.log)) return 0;
    uint32_t a = rb.read(norm.log), b = rb.read(norm.log), n = 0;
    rb.reload();
    // Four pairs use at most 48 bits.
    while (rb.ptr > start && n < 240) {
        uint64_t w = rb.bitC << rb.bitsConsumed;
        uint32_t used = 0;
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const Entry ea = table[a], eb = table[b];
            weights[n++] = ea.weight;
            weights[n++] = eb.weight;
            a = ea.next + uint32_t((w >> 1) >> ea.back);
            w <<= ea.bits;
            b = eb.next + uint32_t((w >> 1) >> eb.back);
            w <<= eb.bits;
            used += ea.bits + eb.bits;
        }
        rb.consume(used);
        rb.reload();
    }
    for (;; std::swap(a, b)) {
        if (n >= 254) return 0;
        const Entry e = table[a];
        weights[n++] = e.weight;
        if (rb.at_end_and_insufficient(e.bits)) {
            weights[n++] = table[b].weight;
            return n;
        }
        a = e.next + rb.read(e.bits);
        rb.reload();
    }
}

inline uint32_t decode_huff_table_cpu(const uint8_t* src, uint32_t sz, CpuHuffTable& out) noexcept {
    out.valid = false;
    if (sz < 1) return 0;
    const uint32_t head = src[0];
    const uint32_t stored = head < 128 ? head : (head - 126) / 2;
    if (1 + stored > sz) return 0;
    uint8_t weights[256] = {};
    uint32_t symbols = head - 127;
    if (head < 128) {
        symbols = decode_huff_weights(src + 1, stored, weights);
        if (!symbols) return 0;
    } else {
        for (uint32_t i = 0; i < symbols; ++i) weights[i] = i & 1 ? src[1 + i / 2] & 15 : src[1 + i / 2] >> 4;
    }
    // Lists of the symbols by weight. Each quarter of the alphabet has its own, because with one row of
    // sizes every symbol would wait for the one before.
    uint8_t list[4][16][64], size[4][16] = {};
    for (uint32_t i = 0; i < 64; ++i)
        for (uint32_t q = 0; q < 4; ++q) {
            const uint8_t w = weights[64 * q + i];
            list[q][w][size[q][w]++] = uint8_t(64 * q + i);
        }
    // A code of weight w > 0 covers 2^(w - 1) entries. The last symbol fills up what the others leave.
    uint32_t total = 0;
    for (uint32_t w = 1; w < 16; ++w) total += uint32_t(size[0][w] + size[1][w] + size[2][w] + size[3][w]) << (w - 1);
    if (!total) return 0;
    const uint32_t bits = 32 - uint32_t(__builtin_clz(total));
    const uint32_t left = (1u << bits) - total;
    if (bits > CpuHuffTable::index_bits || (left & (left - 1))) return 0;
    const uint32_t last = 32 - uint32_t(__builtin_clz(left)), quarter = symbols / 64;
    list[quarter][last][size[quarter][last]++] = uint8_t(symbols);

    uint16_t* entry = out.tbl;
    for (uint32_t w = 1; w <= bits; ++w) {
        uint8_t order[256];
        uint32_t n = 0;
        for (uint32_t q = 0; q < 4; ++q) {
            std::memcpy(order + n, list[q][w], 64);
            n += size[q][w];
        }
        if (w == 1 && n < 2) return 0;
        const uint32_t entries = 1u << (w - 1 + CpuHuffTable::index_bits - bits);
        for (uint32_t i = 0; i < n; ++i, entry += entries) {
            const uint64_t four = (uint64_t(order[i]) << 8 | (bits + 1 - w)) * 0x0001000100010001ull;
            for (uint32_t k = 0; k < entries; k += 8) {
                std::memcpy(entry + k, &four, 8);
                std::memcpy(entry + k + 4, &four, 8);
            }
        }
    }
    out.max_bits = bits;
    out.valid = true;
    return 1 + stored;
}

// One Huffman stream, decoded from its last byte to its first. The next bit is at the top of `bits`;
// the lowest set bit marks how many have been used, so it survives every shift.
struct HuffStream {
    const uint8_t* ip = nullptr;     // where `bits` came from
    uint64_t bits = 0;
    uint8_t* op = nullptr;
    uint8_t* end = nullptr;
    const uint8_t* floor = nullptr;  // full rounds keep `ip` at or above it

    // Enters a stream below `top`, leaving out the `skip` highest bits.
    void enter(const uint8_t* top, uint32_t skip) noexcept {
        ip = top - 8;
        bits = (load_u64(ip) | 1) << skip;
        refill();
    }
    // The highest set bit of the last byte marks the end of the stream.
    bool open(const uint8_t* src, size_t len, uint8_t* out, size_t count) noexcept {
        if (!len || !src[len - 1]) return false;
        enter(src + len, uint32_t(__builtin_clz(uint32_t(src[len - 1]))) - 23);
        op = out;
        end = out + count;
        floor = src - 7;
        return true;
    }
    // Leaves at least 56 bits to decode.
    void refill() noexcept {
        const uint32_t used = uint32_t(__builtin_ctzll(bits));
        ip -= used >> 3;
        bits = (load_u64(ip) | 1) << (used & 7);
    }
    // Decodes one symbol and returns its table entry.
    uint32_t take(const uint16_t* tbl) noexcept {
        const uint32_t e = tbl[bits >> (64 - CpuHuffTable::index_bits)];
        bits <<= e & 63;
        return e;
    }
    // Bits between `at` and the next bit to decode.
    int64_t above(const uint8_t* at) const noexcept { return (ip - at) * 8 + 64 - __builtin_ctzll(bits); }
    // Rounds that use at most seven bytes, write `width` bytes and pass neither `floor` nor `end`.
    size_t rounds(size_t width) const noexcept {
        return std::min(size_t(std::max<ptrdiff_t>(ip - floor, 0)) / 7, size_t(end - op) / width);
    }
};

// Decodes rounds on all streams until one of them has no full round left. The first `Plain` streams
// store symbols, the others whole table entries. The streams are interleaved so that each one's table
// lookup hides the others' latency.
template <int Plain, int Entries, int Symbols>
inline void decode_huff_rounds(HuffStream* streams, const uint16_t* tbl) noexcept {
    constexpr int all = Plain + Entries;
    for (;;) {
        size_t n = streams[0].rounds(Symbols);
        for (int k = 1; k < all; ++k) n = std::min(n, streams[k].rounds(k < Plain ? Symbols : 2 * Symbols));
        if (!n) return;
        HuffStream s[all];
        for (int k = 0; k < all; ++k) s[k] = streams[k];
        for (; n; --n) {
#pragma clang loop unroll(full)
            for (int i = 0; i < Symbols; ++i) {
                uint32_t e[all];
#pragma clang loop unroll(full)
                for (int k = 0; k < all; ++k) e[k] = s[k].take(tbl);
#pragma clang loop unroll(full)
                for (int k = 0; k < all; ++k) {
                    if (k < Plain) s[k].op[i] = uint8_t(e[k] >> 8);
                    else { const uint16_t entry = uint16_t(e[k]); std::memcpy(s[k].op + 2 * i, &entry, 2); }
                }
            }
#pragma clang loop unroll(full)
            for (int k = 0; k < all; ++k) {
                s[k].op += k < Plain ? Symbols : 2 * Symbols;
                s[k].refill();
            }
        }
        for (int k = 0; k < all; ++k) streams[k] = s[k];
    }
}
// Rounds take as many symbols as 56 bits are sure to hold.
template <int Plain, int Entries>
inline void decode_huff_rounds(HuffStream* streams, const CpuHuffTable& ht) noexcept {
    if (ht.max_bits <= 8) decode_huff_rounds<Plain, Entries, 7>(streams, ht.tbl);
    else if (ht.max_bits == 9) decode_huff_rounds<Plain, Entries, 6>(streams, ht.tbl);
    else decode_huff_rounds<Plain, Entries, 5>(streams, ht.tbl);
}

// Decodes the rest of a stream, which must end at `start`.
inline bool finish_huff_stream(HuffStream& s, const uint8_t* start, const CpuHuffTable& ht) noexcept {
    decode_huff_rounds<1, 0, 5>(&s, ht.tbl);
    while (s.op < s.end) {
        *s.op++ = uint8_t(s.take(ht.tbl) >> 8);
        if (s.above(start) < 0) return false;
        s.refill();
    }
    return s.above(start) == 0;
}

// Decodes the upper part of each of four streams down to `bottom`, as far as that goes in full rounds.
// Four streams alone leave the core partly idle, so each part is also entered in its middle, at a bit
// that need not start a code. Huffman codes usually fall in step after a few symbols: once the upper
// decoder reaches a bit where the lower one has been, the lower one's symbols are the right ones.
// Returns false if a stream has more symbols than it should.
inline bool decode_huff_halves(HuffStream (&s)[4], const uint8_t* const (&split)[4], const uint8_t* const (&bottom)[4],
                               const CpuHuffTable& ht) noexcept {
    constexpr size_t most = 8 * 1024;
    uint16_t entries[4][most];
    HuffStream part[8];
    for (int k = 0; k < 4; ++k) {
        part[k] = s[k];
        part[k].floor = split[k] - 32;  // long enough for most streams to fall in step
        HuffStream& lower = part[4 + k];
        lower.enter(split[k], 0);
        lower.op = reinterpret_cast<uint8_t*>(entries[k]);
        lower.end = reinterpret_cast<uint8_t*>(entries[k] + most);
        lower.floor = bottom[k] - 7;
    }
    decode_huff_rounds<4, 4>(part, ht);
    decode_huff_rounds<4, 0>(part, ht);
    for (int k = 0; k < 4; ++k) {
        HuffStream &upper = part[k], &lower = part[4 + k];
        decode_huff_rounds<1, 0, 5>(&upper, ht.tbl);
        upper.floor = bottom[k] - 7;
        const size_t decoded = size_t(reinterpret_cast<uint16_t*>(lower.op) - entries[k]);
        size_t at = 0;
        // How far the lower decoder, before entry `at`, was above the upper one.
        int64_t gap = -upper.above(split[k]);
        for (;;) {
            for (; gap > 0 && at < decoded; ++at) gap -= entries[k][at] & 63;
            if (gap == 0 || at == decoded || !upper.rounds(5)) break;
            for (int i = 0; i < 5; ++i) {
                const uint32_t e = upper.take(ht.tbl);
                *upper.op++ = uint8_t(e >> 8);
                gap += e & 63;
            }
            upper.refill();
        }
        if (gap == 0) {
            const size_t rest = decoded - at;
            if (rest > size_t(upper.end - upper.op)) return false;
            const uint16_t* const from = entries[k] + at;
            uint8_t* const to = upper.op;
            for (size_t i = 0; i < rest; ++i) to[i] = uint8_t(from[i] >> 8);
            lower.op = to + rest;
            lower.end = upper.end;
            upper = lower;
        }
        upper.floor = s[k].floor;
        s[k] = upper;
    }
    return true;
}

// `p` must have the headers of its block and frame in front of it, at least twelve bytes.
inline bool decode_four_huff_streams(const uint8_t* p, size_t len, uint8_t* dst, size_t count,
                                     const CpuHuffTable& ht) noexcept {
    const size_t part = (count + 3) / 4;
    if (len < 6 || count < 6) return false;
    const uint8_t* start[4];
    HuffStream s[4];
    for (size_t k = 0, at = 6; k < 4; ++k) {
        const size_t size = k < 3 ? size_t(p[2 * k]) | size_t(p[2 * k + 1]) << 8 : len - at;
        if (size > len - at) return false;
        start[k] = p + at;
        if (!s[k].open(start[k], size, dst + k * part, k < 3 ? part : count - 3 * part)) return false;
        // Whatever precedes a stream, there are the sizes of the four as well, so rounds may run into it.
        // A valid stream takes its last symbols that way.
        s[k].floor = start[k] - 18;
        at += size;
    }
    for (;;) {
        constexpr ptrdiff_t largest = 4096, smallest = 128;
        const uint8_t *split[4], *bottom[4];
        ptrdiff_t least = largest;
        for (int k = 0; k < 4; ++k) {
            const uint8_t* const top = s[k].ip + 8;
            const ptrdiff_t half = std::min((top - start[k]) / 2, largest);
            // Two halves hold more symbols than that, and every pass must have room for some.
            if (s[k].end - s[k].op < half) return false;
            split[k] = top - half;
            bottom[k] = split[k] - half;
            least = std::min(least, half);
        }
        if (least < smallest) break;
        if (!decode_huff_halves(s, split, bottom, ht)) return false;
    }
    decode_huff_rounds<4, 0>(s, ht);
    for (int k = 0; k < 4; ++k) if (!finish_huff_stream(s[k], start[k], ht)) return false;
    return true;
}

// Decodes the Huffman literals of a block, which starts at least twelve bytes into its frame.
inline bool decode_huff_block_cpu(const uint8_t* hp, uint32_t hrem, uint8_t* dst, uint32_t lregen,
                                  bool four_streams, bool has_tree, CpuHuffTable& ht) noexcept {
    if (has_tree) {
        const uint32_t tsz = decode_huff_table_cpu(hp, hrem, ht);
        if (!tsz || tsz > hrem) return false;
        hp += tsz;
        hrem -= tsz;
    } else if (!ht.valid) {
        return false;
    }
    if (four_streams) return decode_four_huff_streams(hp, hrem, dst, lregen, ht);
    HuffStream s;
    return lregen && s.open(hp, hrem, dst, lregen) && finish_huff_stream(s, hp, ht);
}

// Walks the blocks of a Zstd frame that has no checksum and needs no dictionary.
struct BlockReader {
    struct Block {
        uint32_t type = 0;               // 0 raw, 1 one repeated byte, 2 compressed
        const uint8_t* data = nullptr;   // raw bytes, the repeated byte, or the stored literals
        uint32_t size = 0;               // decoded bytes, or decoded literals of a compressed block
        // Compressed blocks only.
        uint32_t literal_type = 0;       // 0 raw, 1 one repeated byte, 2 Huffman with a table, 3 Huffman reusing one
        uint32_t literal_stored = 0;
        bool four_streams = false;
        uint32_t sequences = 0;
        const uint8_t* rest = nullptr;   // follows the sequence count
        const uint8_t* end = nullptr;
    };

    const uint8_t* at = nullptr;
    const uint8_t* end = nullptr;
    bool last = false;
    uint32_t largest_block = 0;  // no block may hold more bytes, neither stored nor decoded

    // False if the frame cannot be read here, or if it says that it does not hold `size` bytes.
    bool open(const uint8_t* frame, size_t len, uint64_t size) noexcept {
        if (len < 6 || load_u32(frame) != 0xFD2FB528u) return false;
        const uint32_t descriptor = frame[4];
        if (descriptor & 0b1111) return false; // checksum, reserved bit or dictionary
        const bool single_segment = descriptor & 0x20;
        const uint32_t size_flag = descriptor >> 6;
        const size_t size_bytes = size_flag ? size_t(1) << size_flag : single_segment;
        const size_t head = 5 + !single_segment + size_bytes;
        if (head > len) return false;
        uint64_t stated = 0, window = size;
        std::memcpy(&stated, frame + head - size_bytes, size_bytes);
        if (size_bytes && stated + (size_bytes == 2 ? 256 : 0) != size) return false;
        if (!single_segment) {
            if (frame[5] >> 3 > 21) return false; // more than libzstd accepts: 2^31 bytes and seven eighths of that
            window = uint64_t(8 + (frame[5] & 7)) << (7 + (frame[5] >> 3));
        }
        largest_block = uint32_t(std::min<uint64_t>(window, 128 * 1024));
        at = frame + head;
        end = frame + len;
        last = false;
        return true;
    }
    bool finished() const noexcept { return last && at == end; }

    bool next(Block& b) noexcept {
        if (last || end - at < 3) return false;
        const uint32_t head = at[0] | uint32_t(at[1]) << 8 | uint32_t(at[2]) << 16;
        at += 3;
        last = head & 1;
        b = Block{};
        b.type = (head >> 1) & 3;
        const uint32_t size = head >> 3;
        const uint32_t stored = b.type == 1 ? 1 : size;
        if (b.type == 3 || size > largest_block || stored > size_t(end - at)) return false;
        b.data = at;
        b.size = size;
        at += stored;
        return b.type != 2 || compressed(b, b.data, size);
    }

private:
    bool compressed(Block& b, const uint8_t* p, uint32_t size) const noexcept {
        if (size < 2) return false;
        b.end = p + size;
        b.literal_type = p[0] & 3;
        const uint32_t format = (p[0] >> 2) & 3;
        uint64_t head = 0;
        std::memcpy(&head, p, std::min<uint32_t>(size, 5));
        uint32_t head_size;
        if (b.literal_type < 2) {
            head_size = format == 1 ? 2 : format == 3 ? 3 : 1;
            b.size = format == 1 ? (head >> 4) & 0xfff : format == 3 ? (head >> 4) & 0xfffff : (head >> 3) & 0x1f;
            b.literal_stored = b.literal_type == 1 ? 1 : b.size;
        } else {
            const uint32_t width = format < 2 ? 10 : format == 2 ? 14 : 18;
            head_size = format < 2 ? 3 : format == 2 ? 4 : 5;
            b.size = (head >> 4) & ((1u << width) - 1);
            b.literal_stored = (head >> (4 + width)) & ((1u << width) - 1);
            b.four_streams = format != 0;
        }
        if (b.size > largest_block || head_size + b.literal_stored >= size) return false;
        b.data = p + head_size;
        p = b.data + b.literal_stored;
        b.sequences = *p++;
        if (b.sequences >= 128) {
            const int more = b.sequences == 255 ? 2 : 1;
            if (b.end - p < more) return false;
            b.sequences = more == 2 ? p[0] + (uint32_t(p[1]) << 8) + 0x7f00 : ((b.sequences - 128) << 8) + p[0];
            p += more;
        }
        b.rest = p;
        return b.sequences ? p < b.end : p == b.end;
    }
};

} // namespace detail_zstd
} // namespace ma::parquet_scan::het
