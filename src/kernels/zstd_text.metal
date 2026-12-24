// Decodes the entropy-coded sequences of Zstd blocks into the records of zstd_text.h.
#include <metal_stdlib>
#include "zstd_text.h"
using namespace metal;

constant uint MA_TEXT_LITERAL_BASE[36] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,   10,  11,  12,   13,   14,   15,   16,   18,
    20, 22, 24, 28, 32, 40, 48, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536};
constant uint MA_TEXT_MATCH_BASE[53] = {
    3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18,  19,  20,  21,   22,   23,   24,   25,   26,    27,    28, 29,
    30, 31, 32, 33, 34, 35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027, 2051, 4099, 8195, 16387, 32771, 65539};
constant uchar MA_TEXT_LITERAL_BITS[36] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
constant uchar MA_TEXT_MATCH_BITS_OF[53] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};

// The three kinds of symbols are literal lengths, offset codes and match lengths.
constant uint MA_TEXT_KINDS = 3;
constant uint MA_TEXT_MAX_SYMBOL[MA_TEXT_KINDS] = {35, 31, 52};
constant uint MA_TEXT_MAX_LOG[MA_TEXT_KINDS] = {9, 8, 9};
constant uint MA_TEXT_TABLE_PLACE[MA_TEXT_KINDS] = {0, 512, 512 + 256};

// The tables that the format defines. Their counts are in one row, because the Metal compiler misplaces the rows
// of a two-dimensional array that end in zeros.
constant uint MA_TEXT_DEFAULT_LOG[MA_TEXT_KINDS] = {6, 5, 6};
constant uint MA_TEXT_DEFAULT_SYMBOLS[MA_TEXT_KINDS] = {36, 29, 53};
constant uint MA_TEXT_DEFAULT_PLACE[MA_TEXT_KINDS] = {0, 36, 36 + 29};
constant char MA_TEXT_DEFAULT_COUNTS[36 + 29 + 53] = {
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1,
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1};

// An entry of a decoding table takes 16 bits, because small tables keep more blocks in the GPU's caches:
//   bits [0..9]   : n, from which the next state follows: it takes the b = log - floor(log2(n)) next bits
//                   and is (n << b) - size of the table + those bits
//   bits [10..15] : the symbol, which is three more for match lengths
constant uint MA_TEXT_STATE_BITS = 10;

struct MATextTable {
    device const ushort* entries;
    uint log;

    // How many bits follow a state with the entry's count, and the first state they can lead to.
    uint bits(uint count) const { return log - (31 - clz(count)); }
    uint first(uint count, uint bits) const { return (count << bits) - (1u << log); }
};

// 32 bits from a position on, which counts from a word boundary. The first one is the lowest.
inline uint ma_text_bits_from(device const uint* words, uint position) {
    const uint2 w = uint2(*(device const packed_uint2*)(words + (position >> 5)));
    const uint shift = position & 31;
    return (w.x >> shift) | ((w.y << 1) << (31 - shift));
}

// How many states of a table each symbol has. A symbol that is too rare for one has -1 and gets one anyway.
struct MATextCounts {
    short counts[53];
    uint symbols = 0, log = 0;

    // Reads what a block says about a table. Returns the first byte after that, or null if it is invalid.
    device const uchar* read(device const uchar* at, uint kind, uint mode) {
        const uint limit = MA_TEXT_MAX_SYMBOL[kind] + 1;
        if (mode == 3) return at;  // the same table as before
        if (mode == 0) {
            log = MA_TEXT_DEFAULT_LOG[kind];
            symbols = MA_TEXT_DEFAULT_SYMBOLS[kind];
            for (uint s = 0; s < symbols; ++s) counts[s] = MA_TEXT_DEFAULT_COUNTS[MA_TEXT_DEFAULT_PLACE[kind] + s];
            return at;
        }
        if (mode == 1) {  // always the same symbol
            log = 0;
            symbols = min(uint(*at), limit) + 1;
            if (symbols > limit) return nullptr;
            for (uint s = 0; s < symbols; ++s) counts[s] = s + 1 == symbols;
            return at + 1;
        }
        device const uint* const words = (device const uint*)(ulong(at) & ~3ul);
        const uint begin = uint(ulong(at) & 3) * 8;
        uint bit = begin + 4;
        log = (ma_text_bits_from(words, begin) & 15) + 5;
        if (log > MA_TEXT_MAX_LOG[kind]) return nullptr;
        symbols = 0;
        uint left = (1u << log) + 1;  // one more than the states that no symbol has yet
        for (uint width = log; left > 1;) {
            if (symbols >= limit) return nullptr;
            // A number up to `left`. The small ones take `width` bits and the others one more.
            const uint next = ma_text_bits_from(words, bit), small = (2u << width) - 1 - left;
            uint value = next & ((1u << width) - 1);
            bit += width;
            if (value >= small) {
                value = next & ((2u << width) - 1);
                if (value >= 1u << width) value -= small;
                ++bit;
            }
            const int count = int(value) - 1;
            counts[symbols++] = short(count);
            left -= uint(abs(count));
            // After a zero, two bits say how many more there are. Three means that this goes on.
            for (uint more = count ? 0 : 3; more == 3 && symbols < limit;) {
                more = ma_text_bits_from(words, bit) & 3;
                bit += 2;
                for (uint i = 0; i < more && symbols < limit; ++i) counts[symbols++] = 0;
            }
            while (left < 1u << width) --width;
        }
        return at + ((bit - begin + 7) >> 3);
    }

    MATextTable build(device ushort* out, uint kind) {
        const uint size = 1u << log, step = (size >> 1) + (size >> 3) + 3, add = kind == 2 ? 3 : 0;
        // The rare symbols have the last states, and the others are spread over the rest.
        uint high = size - 1;
        for (uint s = 0; s < symbols; ++s)
            if (counts[s] < 0) out[high--] = ushort(s);
        for (uint s = 0, at = 0; s < symbols; ++s)
            for (int i = 0; i < counts[s]; ++i) {
                out[at] = ushort(s);
                do at = (at + step) & (size - 1); while (at > high);
            }
        for (uint i = 0; i < size; ++i) {
            const uint s = out[i], n = uint(abs(counts[s]));
            counts[s] = short(n + 1);
            out[i] = ushort(n | (s + add) << MA_TEXT_STATE_BITS);
        }
        return {out, log};
    }
};

// One block being decoded. The bits are read backwards. Their positions count from a word boundary at least
// 160 bits before the first one and stay above 127, so a damaged block cannot read what is before the input.
struct MATextDecoder {
    MATextTable literals, offsets, matches;
    device const uint* words;
    device MATextLong* longs;
    uint begin, at;
    uint literal_state, offset_state, match_state;
    uint largest_offset = 0, long_count = 0, max_longs;

    MATextDecoder(const thread MATextTable* tables, device const uchar* bits, uint bit_count,
                  device MATextLong* block_longs, uint block_max_longs)
        : literals(tables[0]), offsets(tables[1]), matches(tables[2]), longs(block_longs), max_longs(block_max_longs) {
        words = (device const uint*)(ulong(bits) & ~3ul) - 5;
        begin = uint(ulong(bits) & 3) * 8 + 160;
        at = begin + bit_count;
        literal_state = take(literals.log);
        offset_state = take(offsets.log);
        match_state = take(matches.log);
    }

    // The 64 bits before a position, the last one at the top of x.
    uint2 window(uint position) const {
        const uint3 w = uint3(*(device const packed_uint3*)(words + ((position - 1) >> 5) - 2));
        const uint shift = (position - 1) & 31;
        return uint2((w.z << (31 - shift)) | ((w.y >> 1) >> shift), (w.y << (31 - shift)) | ((w.x >> 1) >> shift));
    }
    uint take(uint count) {
        const uint value = (window(at).x >> 1) >> (31 - count);
        at = max(at - count, 128u);
        return value;
    }

    // Decodes a sequence and, unless it is the last one, the states of the next.
    uint next(bool last) {
        const uint literal = literals.entries[literal_state];
        const uint offset = offsets.entries[offset_state];
        const uint match = matches.entries[match_state];
        const uint2 w = window(at);
        const uint code = offset >> MA_TEXT_STATE_BITS;
        const uint value = ((w.x >> 1) | 0x80000000u) >> (31 - code);
        largest_offset = max(largest_offset, offset);
        const uint literal_symbol = literal >> MA_TEXT_STATE_BITS, match_symbol = match >> MA_TEXT_STATE_BITS;
        uint record = value | match_symbol << MA_TEXT_VALUE_BITS | literal_symbol << 28;
        uint states = (w.x << code) | ((w.y >> 1) >> (31 - code));  // the bits that follow
        uint used = code;
        if (literal_symbol > MA_TEXT_MAX_LITERALS || match_symbol > 34) {
            // Lengths with extra bits, those of the match first.
            const uint match_bits = MA_TEXT_MATCH_BITS_OF[match_symbol - 3];
            const uint match_length = MA_TEXT_MATCH_BASE[match_symbol - 3] + ((states >> 1) >> (31 - match_bits));
            used += match_bits;
            const uint literal_bits = MA_TEXT_LITERAL_BITS[literal_symbol];
            const uint literal_length = MA_TEXT_LITERAL_BASE[literal_symbol] + ((window(at - used).x >> 1) >> (31 - literal_bits));
            used += literal_bits;
            states = window(at - used).x;
            if (literal_length > MA_TEXT_MAX_LITERALS || match_length > MA_TEXT_MAX_MATCH) {
                if (long_count < max_longs) longs[long_count] = MATextLong{value, literal_length, match_length, 0};
                ++long_count;
                record = 0;
            } else {
                record = value | match_length << MA_TEXT_VALUE_BITS | literal_length << 28;
            }
        }
        if (!last) {
            const uint literal_count = literal & 1023, offset_count = offset & 1023, match_count = match & 1023;
            const uint literal_bits = literals.bits(literal_count), offset_bits = offsets.bits(offset_count);
            const uint match_bits = matches.bits(match_count);
            const uint state_bits = literal_bits + match_bits + offset_bits;
            const uint v = (states >> 1) >> (31 - state_bits);
            literal_state = literals.first(literal_count, literal_bits) + (v >> (match_bits + offset_bits));
            match_state = matches.first(match_count, match_bits) + ((v >> offset_bits) & ((1u << match_bits) - 1));
            offset_state = offsets.first(offset_count, offset_bits) + (v & ((1u << offset_bits) - 1));
            used += state_bits;
        }
        at = max(at - used, 128u);
        return record;
    }

    bool valid() const {
        return at == begin && long_count <= max_longs && largest_offset < MA_TEXT_VALUE_BITS << MA_TEXT_STATE_BITS;
    }
};

// One thread decodes one block. Few lanes per SIMD group do, because their tables compete for the caches.
kernel void ma_zstd_text_sequences(constant MATextParams& params [[buffer(0)]],
                                   device const uchar* input [[buffer(1)]],
                                   device const MATextBlock* blocks [[buffer(2)]],
                                   device ushort* table_room [[buffer(3)]],
                                   device uint4* records [[buffer(4)]],
                                   device MATextLong* longs [[buffer(5)]],
                                   device uint* results [[buffer(6)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint local = lane * MA_GPU_SIMD_GROUPS + simd;
    const uint index = group * params.per_group + local;
    if (local >= params.per_group || index >= params.blocks) return;
    const MATextBlock block = blocks[index];
    if (!block.sequences) return;

    device const uchar* const start = input + block.start;
    device const uchar* at = start + 1;
    MATextTable tables[MA_TEXT_KINDS];
    for (uint kind = 0; kind < MA_TEXT_KINDS; ++kind) {
        MATextCounts counts;
        const uint mode = (*start >> (6 - 2 * kind)) & 3;
        if (mode == 3) {
            // An earlier block describes this table, after those of the kinds before.
            device const uchar* other = start - block.back[kind];
            const uint modes = *other++;
            for (uint k = 0; k <= kind && other; ++k) other = counts.read(other, k, (modes >> (6 - 2 * k)) & 3);
            if (!other) return;
        } else {
            at = counts.read(at, kind, mode);
            if (!at) return;
        }
        tables[kind] = counts.build(table_room + index * MA_TEXT_TABLE_ENTRIES + MA_TEXT_TABLE_PLACE[kind], kind);
    }
    const uint size = block.size - min(block.size, uint(at - start)), last = start[block.size - 1];
    if (!size || !last) return;

    MATextDecoder decoder(tables, at, size * 8 - 1 - clz(uchar(last)), longs + block.longs, block.max_longs);
    device uint4* out = records + block.records;
    uint left = block.sequences;
    for (; left > 4; left -= 4) {
        uint4 four;
#pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) four[i] = decoder.next(false);
        *out++ = four;
    }
    uint4 four = 0;
    for (uint i = 0; i < left; ++i) four[i] = decoder.next(i + 1 == left);
    *out = four;
    if (decoder.valid()) results[index] = 1 + decoder.long_count;
}
