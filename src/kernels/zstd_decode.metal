#include <metal_stdlib>
#include "zstd_decode.h"
using namespace metal;

constant uint LENGTHS_LL[36] = {
#define L(base, extra) ((base) | (extra) << 20)
    L(0u,0u),L(1u,0u),L(2u,0u),L(3u,0u),L(4u,0u),L(5u,0u),L(6u,0u),L(7u,0u),L(8u,0u),L(9u,0u),L(10u,0u),L(11u,0u),L(12u,0u),L(13u,0u),L(14u,0u),L(15u,0u),
    L(16u,1u),L(18u,1u),L(20u,1u),L(22u,1u),L(24u,2u),L(28u,2u),L(32u,3u),L(40u,3u),L(48u,4u),L(64u,6u),L(128u,7u),L(256u,8u),L(512u,9u),L(1024u,10u),L(2048u,11u),L(4096u,12u),L(8192u,13u),L(16384u,14u),L(32768u,15u),L(65536u,16u)};
constant uint LENGTHS_ML[53] = {
    L(3u,0u),L(4u,0u),L(5u,0u),L(6u,0u),L(7u,0u),L(8u,0u),L(9u,0u),L(10u,0u),L(11u,0u),L(12u,0u),L(13u,0u),L(14u,0u),L(15u,0u),L(16u,0u),L(17u,0u),L(18u,0u),
    L(19u,0u),L(20u,0u),L(21u,0u),L(22u,0u),L(23u,0u),L(24u,0u),L(25u,0u),L(26u,0u),L(27u,0u),L(28u,0u),L(29u,0u),L(30u,0u),L(31u,0u),L(32u,0u),L(33u,0u),L(34u,0u),
    L(35u,1u),L(37u,1u),L(39u,1u),L(41u,1u),L(43u,2u),L(47u,2u),L(51u,3u),L(59u,3u),L(67u,4u),L(83u,4u),L(99u,5u),L(131u,7u),L(259u,8u),L(515u,9u),L(1027u,10u),L(2051u,11u),L(4099u,12u),L(8195u,13u),L(16387u,14u),L(32771u,15u),L(65539u,16u)};
#undef L
// Stage 1: one thread decodes the sequences of one block.
//
// Record of a sequence: offset value (20 bits) | literal length code << 20 | match length code << 26.
// A sequence whose lengths have extra bits (codes from 16 and 32 on) also appends an entry to a second list. Its low bits
// are the literal length's extra bits, then come the match length's; the rest is noise.
//
// Table entries: symbol << 10 | 2 * base | ones, with as many ones as the step to the next state reads bits; the bit
// above the ones is 0. The entry for state s is at 2s, or at 2s - size + 1 when that is past the end of the table.
constant uint LONG_LITERALS = 16u << 10, LONG_MATCH = 32u << 10;     // first entries with extra bits
constant uint HUGE_LITERALS = 32u << 10, HUGE_MATCH = 48u << 10;     // first ones that extra_bits() does not know
// Bits [n, n + 32) of hi:lo, for n < 64. This is one instruction; a right shift by a variable takes two.
inline uint funnel(uint hi, uint lo, uint n) { return uint(as_type<ulong>(uint2(lo, hi)) >> n); }
inline uint slot_of(uint twice, uint last) { return twice - select(0u, last, twice > last); }
// Relaxed atomic stores go around the first-level cache, which plain stores would fill: the tables have to stay in it.
inline void put(device uint* to, uint value) { atomic_store_explicit((device atomic_uint*)to, value, memory_order_relaxed); }

struct Tables { device const ushort* ll; device const ushort* of; device const ushort* ml; uint ll_last, of_last, ml_last; };
struct States { uint ll, of, ml; int at; };          // table slots, and the bits left in the stream
struct Entries { uint ll, of, ml; };
struct Window { uint hi, lo; };                      // the next 64 bits, from the top
struct Output { device uint* records; device uint* longs; uint count, limit, seen; };
inline Window window_at(device const uint* words, int at) {
    const uint a = uint(max(at, 64)), r = a & 31u;
    const uint3 v = uint3(*(device const packed_uint3*)(words + (a >> 5)));
    return {funnel(v.z, v.y, r), funnel(v.y, v.x, r)};
}
inline Entries entries_at(thread const Tables& t, thread const States& s) { return {t.ll[s.ll], t.of[s.of], t.ml[s.ml]}; }
// Moves to the next states after `skip` bits of the window were used.
inline void next_states(thread States& s, thread const Tables& t, Entries e, Window w, uint skip) {
    const uint lp = e.ll + 1u, mp = e.ml + 1u, op = e.of + 1u;
    const uint lm = e.ll & ~lp, mm = e.ml & ~mp, om = e.of & ~op;         // ones
    const uint ql = 63u - skip - popcount(lm), qm = ql - popcount(mm), qo = qm - popcount(om);
    s.at += int(qo) - 63;
    s.ll = slot_of((e.ll & lp & 1023u) + (funnel(w.hi, w.lo, ql) & (lm + lm)), t.ll_last);
    s.ml = slot_of((e.ml & mp & 1023u) + (funnel(w.hi, w.lo, qm) & (mm + mm)), t.ml_last);
    s.of = slot_of((e.of & op & 1023u) + (funnel(w.hi, w.lo, qo) & (om + om)), t.of_last);
}
inline uint record_of(uint value, Entries e) {
    const ushort2 v = as_type<ushort2>(value);
    return as_type<uint>(ushort2(v.x, v.y | (ushort(e.ml) & ushort(0xfc00)) | ((ushort(e.ll) >> 6) & ushort(0x3f0))));
}
// Extra bits of both lengths, for entries that are not huge.
inline uint extra_bits(Entries e) {
    const uint match = funnel(0xba987544u, 0x33221111u, (e.ml >> 8) & 60u) & 15u;
    const uint run = funnel(0xcba98764u, 0x33221111u, (e.ll >> 8) & 60u) & 15u;
    return select(0u, match, e.ml >= LONG_MATCH) + select(0u, run, e.ll >= LONG_LITERALS);
}
// Reads one sequence of any kind.
inline void read_one(thread States& s, thread const Tables& t, device const uint* words, thread Output& o, bool more) {
    const Entries e = entries_at(t, s);
    const uint code = e.of >> 10, value = funnel(1u, window_at(words, s.at).hi, 32u - code);
    const uint extra = (LENGTHS_ML[e.ml >> 10] >> 20) + (LENGTHS_LL[e.ll >> 10] >> 20);
    s.at -= int(code + extra);
    put(o.records++, record_of(value, e));
    put(o.longs + o.count, window_at(words, s.at + 32).hi);
    o.count = min(o.count + uint(extra != 0u), o.limit);
    o.seen |= value;
    if (more) next_states(s, t, e, window_at(words, s.at), 0u);
}
constant uint STEPS = 8u, AHEAD = 32u;
kernel void ma_zstd_sequences(constant MAZstdSequencesParams& p [[buffer(0)]], device const uchar* in [[buffer(1)]], device const ushort* tables [[buffer(2)]],
                 device const MAZstdBlock* blocks [[buffer(3)]], device const uint* active [[buffer(4)]], device uint* records [[buffer(5)]],
                 device uchar* state [[buffer(6)]], uint group [[threadgroup_position_in_grid]],
                 uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint per_group = p.shape >> 16, simds = p.shape & 0xffffu;
    const uint local = lane * simds + simd, slot = group * per_group + local;
    if (simd >= simds || local >= per_group || slot >= p.blocks) return;
    const MAZstdBlock b = blocks[active[slot]];
    device const uchar* stream = in + b.stream;
    // Window loads address two words before the one that holds the first unread bit.
    device const uint* words = (device const uint*)((ulong(stream) - 12ul) & ~3ul);
    const int first = int(uint(ulong(stream) - ulong(words)) * 8u);
    words -= 2;
    const uint last = stream[b.stream_bytes - 1u];
    const uint ll_log = b.logs & 255u, of_log = (b.logs >> 8) & 255u, ml_log = (b.logs >> 16) & 255u;
    Tables t;
    t.ll = tables + b.tables; t.of = t.ll + (b.more_tables & 0xffffu); t.ml = t.ll + (b.more_tables >> 16);
    t.ll_last = (1u << ll_log) - 1u; t.of_last = (1u << of_log) - 1u; t.ml_last = (1u << ml_log) - 1u;
    States s;
    s.at = first + int((b.stream_bytes - 1u) * 8u + 31u - clz(last | 1u));
    const uint start = window_at(words, s.at).hi;
    s.ll = slot_of(2u * funnel(0u, start, 32u - ll_log), t.ll_last);
    s.of = slot_of(2u * funnel(0u, start << ll_log, 32u - of_log), t.of_last);
    s.ml = slot_of(2u * funnel(0u, start << (ll_log + of_log), 32u - ml_log), t.ml_last);
    s.at -= int(ll_log + of_log + ml_log);
    Output o = {records + b.records, records + b.records + ((b.sequences + 3u) & ~3u), 0u, ma_zstd_long_limit(b.sequences), 0u};
    uint left = b.sequences;
    bool extras = false;                     // expect extra bits
    while (left > STEPS) {
        const States saved = s;
        const uint touched = words[max((s.at >> 5) - int(AHEAD), 0)];    // brings the stream closer
        uint most_ll = 0u, most_ml = 0u, most = 0u, any = 0u, count = o.count;
        if (!extras) {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < STEPS; ++k) {
                const Entries e = entries_at(t, s);
                const Window w = window_at(words, s.at);
                const uint code = e.of >> 10, value = funnel(1u, w.hi, 32u - code);
                next_states(s, t, e, w, code);
                put(o.records + k, record_of(value, e));
                most_ll = max(most_ll, e.ll); most_ml = max(most_ml, e.ml); any |= value;
            }
            extras = most_ll >= LONG_LITERALS || most_ml >= LONG_MATCH;
            if (extras) { s = saved; continue; }
        } else {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < STEPS; ++k) {
                const Entries e = entries_at(t, s);
                const Window w = window_at(words, s.at);
                const uint code = e.of >> 10, value = funnel(1u, w.hi, 32u - code), extra = extra_bits(e), used = code + extra;
                next_states(s, t, e, w, used);
                put(o.records + k, record_of(value, e));
                put(o.longs + count, funnel(w.hi, w.lo, 64u - used));
                count = min(count + uint(extra != 0u), o.limit);
                most_ll = max(most_ll, e.ll); most_ml = max(most_ml, e.ml); most = max(most, used); any |= value;
            }
            if (most_ll >= HUGE_LITERALS || most_ml >= HUGE_MATCH || most > 37u) {
                s = saved;
                read_one(s, t, words, o, true);
                --left;
                continue;
            }
            extras = count != o.count;
        }
        o.records += STEPS; o.count = count; o.seen |= any | (touched & 1u);
        left -= STEPS;
    }
    for (; left != 0u; --left) read_one(s, t, words, o, left != 1u);
    if (last == 0u || s.at != first || (o.seen >> 20) != 0u || o.count == o.limit) state[b.page] = 1u;
}
// Stage 2: one SIMD group rebuilds one page from the records, in windows of up to 256 words of 8 bytes.
//
// Within a window everything is laid out so that a lane handles 8 consecutive records or words.
constant uint LANE = 4u, WORDS = 32u * LANE, WINDOW = WORDS * 8u, SPARE = WORDS + 7u;
constant uint PIECES = WORDS - 1u;            // sequences per window: piece numbers fit a byte, and 0 is the piece carried over

struct WindowMemory {
    // For each piece: distance | end of its literals << 20;  place of its literals | first byte << 20.
    // The place is that of the window's first byte if the literals went back that far, plus WINDOW.
    uint2 piece[WORDS + 8u];
    uint list[WORDS + 8u];                    // words to finish: word | piece at its first byte << 8 | first piece inside << 16
    alignas(8) uchar cover[WORDS + 8u];       // by word: the piece that begins to cover first bytes of words here, or 0
    alignas(8) uchar inside[WORDS + 8u];      // by word: the first piece that begins inside it, or 0
    uchar open[WORDS + 8u];                   // by word: 1 while its bytes are not final
    uint2 tail, top;                          // the incomplete last word; the frame's first word
};
inline uint lanes_with(bool here) { return uint(simd_vote::vote_t(simd_ballot(here))); }
inline uint highest(uint lanes) { return 31u - clz(lanes); }
// The low n bytes of a word, for n up to 8
inline uint2 low_bytes(uint n) { return uint2(funnel(0u, ~0u, uint(max(32 - int(8u * n), 0))), funnel(0u, ~0u, min(64u - 8u * n, 63u))); }
struct Literals { device const uchar* at; uint mask; };
// 8 bytes from any address; reads up to 11 bytes
inline uint2 load_bytes(device const uchar* at) {
    const uint3 v = uint3(*(device const packed_uint3*)(ulong(at) & ~3ul));
    const uint r = (uint(ulong(at)) & 3u) * 8u;
    return uint2(funnel(v.y, v.x, r), funnel(v.z, v.y, r));
}
inline uint2 load_literals(Literals l, int at) { return load_bytes(l.at + (l.mask != 0u ? at : 0)); }
inline uint byte_of(uint2 v, uint k) { return ((k < 4u ? v.x : v.y) >> (8u * (k & 3u))) & 255u; }
inline uint2 with_byte(uint2 v, uint k, uint b) {
    const uint s = 8u * (k & 3u);
    return k < 4u ? uint2((v.x & ~(255u << s)) | b << s, v.y) : uint2(v.x, (v.y & ~(255u << s)) | b << s);
}

// Offsets that depend on the ones before the lane's records: OLD + which of the last three + 4 * how much less.
constant uint OLD = 1u << 24;                 // more than any offset
inline uint settle(uint offset, uint3 before) {
    if (offset < OLD) return offset;
    const uint which = offset & 3u, less = (offset - OLD) >> 2;
    const uint v = which == 0u ? before.x : which == 1u ? before.y : before.z;
    return v >= OLD ? v + 4u * less : v - less;
}
inline uint3 settle(uint3 offsets, uint3 before) { return uint3(settle(offsets.x, before), settle(offsets.y, before), settle(offsets.z, before)); }

// The latest offsets after a lane's new ones, of which there may be fewer than three.
inline uint3 with_offsets(uint3 last, uint3 fresh) {
    return fresh.z != 0u ? fresh : fresh.y != 0u ? uint3(fresh.xy, last.x) : uint3(fresh.x, last.xy);
}

struct Page { device uchar* values; uint bytes, strip, largest_block; };
// Bytes of the page from position `at` on, which may be before its start: those bytes have no meaning.
inline uint2 page_bytes(Page page, threadgroup const WindowMemory& t, int at) {
    const int place = at - int(page.strip);
    if (place >= 0) return load_bytes(page.values + place);
    uint2 v = 0u;
    for (int k = 0; k < 8; ++k) if (at + k >= 0) v = with_byte(v, uint(k), at + k < int(page.strip) ? byte_of(t.top, uint(at + k)) : uint(page.values[place + k]));
    return v;
}

// The part of a piece that lies in word w.
struct Part { uint start, stop, distance; int literal, from; };     // bytes; literal and source for the word's first byte
inline Part part_of(uint2 q, uint w, uint base) {
    const int at = int(8u * w), start = max(int(q.y >> 20) - at, 0);
    return {uint(start), uint(clamp(int(q.x >> 20) - at, start, 8)), q.x & 0xfffffu, int(q.y & 0xfffffu) + at - int(WINDOW), int(base) + at - int(q.x & 0xfffffu)};
}
// Whether the source of a part is final. Words after w are never asked for.
inline bool is_final(threadgroup const WindowMemory& t, Part p, uint w, uint base) {
    const int near = (p.from + int(p.stop) - int(base)) >> 3, end = (p.from + 7 - int(base)) >> 3;
    const uint a = t.open[near >= 0 && near < int(w) ? uint(near) : SPARE], b = t.open[end >= 0 && end < int(w) ? uint(end) : SPARE];
    return p.stop == 8u || (a | b) == 0u;
}
// One word made of any pieces, byte by byte where needed.
inline uint2 build_word(threadgroup const WindowMemory& t, Page page, Literals literals, uint base, uint2 v, uint piece, uint inside, uint pieces, uint w, bool opening,
                        thread bool& ready) {
    piece = opening ? inside : piece;
    do {
        const Part p = part_of(t.piece[piece], w, base);
        for (uint k = p.start; k < p.stop; ++k) v = with_byte(v, k, literals.at[uint(p.literal + int(k)) & literals.mask]);
        if (p.stop < 8u) {
            ready = ready && is_final(t, p, w, base);
            const uint2 source = page_bytes(page, t, p.from);
            for (uint k = p.stop; k < 8u; ++k) v = with_byte(v, k, k < p.distance ? byte_of(source, k) : byte_of(v, k - p.distance));
        }
        piece = piece >= inside ? piece + 1u : inside;
    } while (inside != 0u && piece <= pieces && (t.piece[piece].y >> 23) == w);
    return v;
}
// Finishes the words of t.list, in order.
inline void finish_words(threadgroup WindowMemory& t, Page page, Literals literals, uint base, bool careful, uint head, uint2 head_word,
                         uint pieces, uint full, uint count, uint lane) {
    for (uint done = 0u; done < count; done += 32u) {
        bool todo = done + lane < count;
        const uint entry = t.list[todo ? done + lane : SPARE], w = entry & 255u, first = (entry >> 8) & 255u, inside = entry >> 16;
        const uint2 q0 = t.piece[first], q1 = t.piece[inside], q2 = t.piece[inside + 1u];
        const bool opening = w == 0u && head != 0u, two = inside != 0u;
        const Part a = part_of(q0, w, base), b = part_of(q1, w, base);
        // More than two pieces, a repeat of fewer than 8 bytes, or bytes from the frame's first word
        const bool rare = todo && ((two && inside < pieces && (q2.y >> 23) == w) || (a.stop < 8u && !opening && (a.distance < 8u || a.from < int(page.strip)))
                                   || (two && b.stop < 8u && (b.distance < 8u || b.from < int(page.strip))));
        const bool copy_a = todo && !rare && !opening && a.stop < 8u, copy_b = todo && !rare && two && b.stop < 8u;
        const uint2 la = load_literals(literals, todo && a.stop != 0u && !opening ? a.literal : 0), lb = load_literals(literals, todo && two && b.stop != b.start ? b.literal : 0);
        const uint2 stop_a = low_bytes(a.stop), start_b = low_bytes(two ? b.start : 8u), stop_b = low_bytes(two ? b.stop : 8u);
        while (simd_any(todo)) {
            const bool ready_a = is_final(t, a, w, base) || opening, ready_b = is_final(t, b, w, base) || !two;
            const uint2 sa = load_bytes(page.values + (copy_a ? a.from - int(page.strip) : 0)), sb = load_bytes(page.values + (copy_b ? b.from - int(page.strip) : 0));
            uint2 v = opening ? head_word : (la & stop_a) | (sa & ~stop_a);
            v = (v & start_b) | (((lb & stop_b) | (sb & ~stop_b)) & ~start_b);
            bool ready = todo && ready_a && ready_b;
            if (simd_any(todo && rare)) {
                if (todo && rare) { ready = true; v = build_word(t, page, literals, base, head_word, first, inside, pieces, w, opening, ready); }
            }
            const uint at = base + 8u * w;
            if (careful) {
                if (ready && at < page.strip) t.top = v;
                else if (ready && at + 8u <= page.bytes) *(device packed_uint2*)(page.values + (at - page.strip)) = packed_uint2(v);
                if (ready && w == full) t.tail = v;
            } else if (ready) *(device packed_uint2*)(page.values + (at - page.strip)) = packed_uint2(v);
            t.open[ready ? w : SPARE] = 0u;
            todo = todo && !ready;
            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }
}

inline bool rebuild_page(threadgroup WindowMemory& t, Page page, device const uchar* in, device const MAZstdBlock* blocks, uint first_block, uint block_count,
                         device const uint* all_records, uint lane) {
    const uint below = (1u << lane) - 1u, mine = lane * LANE;
    uint base = 0u, head = 0u;                 // the window's first byte, a multiple of 8, and the bytes known of its first word
    uint2 head_word = 0u;
    uint3 last = uint3(1u, 4u, 8u);            // the latest offsets
    for (uint block = first_block; block < first_block + block_count; ++block) {
        const MAZstdBlock b = blocks[block];
        const Literals literals = {in + b.literals, b.literal_mask};
        device const uint* records = all_records + b.records;
        device const uint* longs = records + ((b.sequences + 3u) & ~3u);
        const uint begin = base + head;
        uint used = 0u;                        // literals
        uint next = 0u;                        // sequence; the one after the last stands for the remaining literals
        uint rest = 0u, rest_literals = 0u, rest_place = 0u, rest_distance = 0u;   // of a sequence that did not fit
        while (next <= b.sequences || rest != 0u) {
            // ---- Lengths
            const uint available = min(PIECES, b.sequences + 1u - next);
            uint record[LANE], run[LANE], size[LANE];
            {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < LANE; j += 4u) {
                    const uint4 r = uint4(*(device const packed_uint4*)(records + next + mine + j));
                    record[j] = r.x; record[j + 1u] = r.y; record[j + 2u] = r.z; record[j + 3u] = r.w;
                }
            }
            bool extras = false;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < LANE; ++k) {
                const bool real = mine + k < min(available, b.sequences - next);
                const uint ll = (record[k] >> 20) & 63u, ml = record[k] >> 26;
                record[k] = real ? record[k] : 1u | 1u << 20;       // no effect on offsets
                run[k] = real ? ll : 0u; size[k] = real ? ll + ml + 3u : 0u;
                extras = extras || (real && (ll >= 16u || ml >= 32u));
            }
            uint long_before[LANE];
            if (simd_any(extras)) {
                uint n = 0u;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < LANE; ++k) { long_before[k] = n; n += uint(size[k] != 0u && (((record[k] >> 20) & 63u) >= 16u || (record[k] >> 26) >= 32u)); }
                const uint offset = simd_prefix_exclusive_sum(n);
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < LANE; ++k) {
                    long_before[k] += offset;
                    const uint x = longs[long_before[k]], ll = LENGTHS_LL[min((record[k] >> 20) & 63u, 35u)], ml = LENGTHS_ML[min(record[k] >> 26, 52u)];
                    const uint lx = ll >> 20, mx = ml >> 20;
                    const uint literal_run = (ll & 0xfffffu) + (x & ((1u << lx) - 1u)), match = (ml & 0xfffffu) + (funnel(0u, x, lx) & ((1u << mx) - 1u));
                    run[k] = size[k] != 0u ? literal_run : 0u; size[k] = size[k] != 0u ? literal_run + match : 0u;
                }
            }
            // ---- Positions
            uint begin[LANE], place[LANE];
            uint bytes = 0u, runs = 0u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < LANE; ++k) { begin[k] = bytes; place[k] = runs; bytes += min(size[k], 2u * WINDOW); runs += min(run[k], 2u * WINDOW); }
            const uint start = simd_prefix_exclusive_sum(bytes) + head + min(rest, 2u * WINDOW), runs_before = simd_prefix_exclusive_sum(runs) + used;
            uint taken = 0u, end = 0u, literal_end = 0u, place_end = 0u, last_place = 0u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < LANE; ++k) {
                begin[k] += start; place[k] += runs_before;
                if (mine + k + next == b.sequences) { run[k] = b.literal_count - min(place[k], b.literal_count); size[k] = run[k]; }   // remaining literals
                const bool fits = mine + k < available && begin[k] < WINDOW;
                taken += uint(fits);
                end = fits ? begin[k] + size[k] : end; literal_end = fits ? begin[k] + run[k] : literal_end;
                place_end = fits ? place[k] + run[k] : place_end; last_place = fits ? place[k] - begin[k] : last_place;
                size[k] = fits ? size[k] : 0u;
            }
            const uint count = simd_sum(taken);
            const uint last_lane = count != 0u ? (count - 1u) / LANE : 0u;
            // ---- Offsets
            uint offset[LANE];
            uint3 now;
            bool other = false;
            {
                uint3 f = 0u;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < LANE; ++k) {
                    const uint value = record[k] & 0xfffffu;
                    const bool fits = mine + k < count, fresh = fits && value > 3u;
                    f = fresh ? uint3(value - 3u, f.xy) : f;
                    offset[k] = f.x;
                    other = other || (fits && !fresh && (value != 1u || (record[k] & (63u << 20)) == 0u));
                }
                now = f;
            }
            if (!simd_any(other)) {
                const uint with = lanes_with(now.x != 0u);
                const uint earlier = with & below;
                const uint shared_offset = simd_shuffle(now.x, earlier ? highest(earlier) : 0u);
                const uint incoming = earlier ? shared_offset : last.x;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < LANE; ++k) offset[k] = offset[k] != 0u ? offset[k] : incoming;
                if (with != 0u) {
                    const uint a = highest(with), rest_a = with ^ (1u << a), b = rest_a != 0u ? highest(rest_a) : a, rest_b = rest_a & ~(1u << b), c = rest_b != 0u ? highest(rest_b) : a;
                    const uint3 fa = simd_broadcast(now, a), fb = simd_broadcast(now, b), fc = simd_broadcast(now, c);
                    if (rest_b != 0u) last = with_offsets(last, fc);
                    if (rest_a != 0u) last = with_offsets(last, fb);
                    last = with_offsets(last, fa);
                }
            } else {
                uint3 s = uint3(OLD, OLD + 1u, OLD + 2u);
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < LANE; ++k) {
                    const uint value = record[k] & 0xfffffu;
                    if (mine + k < count) {
                        const uint which = value > 3u ? 4u : value - 1u + uint((record[k] & (63u << 20)) == 0u);
                        const uint o = which == 4u ? value - 3u : which == 0u ? s.x : which == 1u ? s.y : which == 2u ? s.z : (s.x >= OLD ? s.x + 4u : s.x - 1u);
                        if (which != 0u) s = uint3(o, s.x, which == 1u ? s.z : s.y);
                    }
                    offset[k] = s.x;
                }
                // What the lanes up to this one do to the offsets
                for (uint step = 1u; step < 32u; step *= 2u) {
                    const uint3 earlier = simd_shuffle(s, (lane - step) & 31u);
                    if (lane >= step) s = settle(s, earlier);
                }
                const uint3 before = simd_shuffle(s, (lane - 1u) & 31u);
                const uint3 incoming = lane == 0u ? last : settle(before, last);
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < LANE; ++k) offset[k] = settle(offset[k], incoming);
                last = settle(simd_broadcast(s, 31u), last);
                if (any(last >= OLD)) return false;
            }
            // ---- What does not fit is left for the next window
            uint total = head + rest;
            uint literal_stop = head + rest_literals, distance = rest_distance, shift = rest_place - head;      // of the last piece
            t.piece[0] = uint2(rest_distance | min(literal_stop, WINDOW) << 20, ((shift + WINDOW) & 0xfffffu) | head << 20);
            if (count != 0u) {
                total = simd_broadcast_first(simd_shuffle(end, last_lane)); literal_stop = simd_shuffle(literal_end, last_lane);
                distance = last.x; shift = simd_shuffle(last_place, last_lane);
                used = simd_shuffle(place_end, last_lane);
                if (used > b.literal_count) return false;
                next += count;
            }
            if (simd_any(extras)) {
                uint n = 0u;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < LANE; ++k) n += uint(mine + k < count && (((record[k] >> 20) & 63u) >= 16u || (record[k] >> 26) >= 32u));
                longs += simd_sum(n);
            }
            rest = total > WINDOW ? total - WINDOW : 0u;
            rest_literals = literal_stop > WINDOW ? literal_stop - WINDOW : 0u;
            rest_place = shift + WINDOW; rest_distance = distance;
            const uint window = min(total, WINDOW), full = window >> 3, live = (window + 7u) >> 3;
            if (window > page.bytes - base) return false;
            // ---- Pieces
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < LANE; j += 4u) { *(threadgroup uint*)(t.cover + mine + j) = 0u; *(threadgroup uint*)(t.inside + mine + j) = 0u; }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint from_before = simd_shuffle(begin[LANE - 1u], (lane - 1u) & 31u);
            uint previous = lane != 0u ? from_before : 0u;
            bool bad = false;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < LANE; ++k) {
                const uint number = mine + k + 1u, whole = (begin[k] + 7u) & ~7u;
                bad = bad || (run[k] < size[k] && offset[k] - 1u >= base + begin[k] + run[k]);
                // An invalid offset must not spill into the end of the literals: they are loaded before the check for `bad`.
                t.piece[number] = uint2(insert_bits(offset[k], min(begin[k] + run[k], WINDOW), 20u, 12u), ((place[k] + WINDOW - begin[k]) & 0xfffffu) | begin[k] << 20);
                t.cover[whole < begin[k] + size[k] ? min(whole >> 3, SPARE) : SPARE] = uchar(number);
                t.inside[size[k] != 0u && whole != begin[k] && previous + 8u <= whole ? (whole >> 3) - 1u : SPARE] = uchar(number);
                previous = begin[k];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            // ---- Words
            uint cover[LANE], inside[LANE];
            {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < LANE; j += 4u) {
                    const uint4 c = uint4(uchar4(*(threadgroup const packed_uchar4*)(t.cover + mine + j))), i = uint4(uchar4(*(threadgroup const packed_uchar4*)(t.inside + mine + j)));
                    cover[j] = c.x; cover[j + 1u] = c.y; cover[j + 2u] = c.z; cover[j + 3u] = c.w;
                    inside[j] = i.x; inside[j + 1u] = i.y; inside[j + 2u] = i.z; inside[j + 3u] = i.w;
                }
                #pragma clang loop unroll(full)
                for (uint k = 1u; k < LANE; ++k) cover[k] = max(cover[k], cover[k - 1u]);
                const uint earlier = lanes_with(cover[LANE - 1u] != 0u) & below;
                const uint shared_cover = simd_shuffle(cover[LANE - 1u], earlier ? highest(earlier) : 0u);
                const uint incoming = earlier ? shared_cover : 0u;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < LANE; ++k) cover[k] = cover[k] != 0u ? cover[k] : incoming;
            }
            uint3 l[LANE]; uint2 v[LANE]; uint2 info[LANE];
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < LANE; ++k) info[k] = t.piece[cover[k]];
            uint known[LANE], from[LANE];
            bool waits[LANE];
            bool linked = true, some = false;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < LANE; ++k) {
                const uint w = mine + k, at = 8u * w, d = info[k].x & 0xfffffu;
                const bool here = w < live, opening = w == 0u && head != 0u;
                known[k] = here && !opening ? uint(clamp(int(info[k].x >> 20) - int(at), 0, 8)) : 8u;
                const bool copies = known[k] < 8u;
                const bool outside = (d & 7u) == 0u && d >= at + 8u && base + at >= d + page.strip;
                bad = bad || (copies && d - 1u >= base + at + known[k]);
                waits[k] = (copies && !outside) || inside[k] != 0u;
                linked = linked && (!waits[k] || (inside[k] == 0u && d == 8u));
                some = some || waits[k];
                from[k] = known[k] != 0u && here && !opening ? ((info[k].y & 0xfffffu) + at - WINDOW) & literals.mask : 0u;
                l[k] = uint3(*(device const packed_uint3*)(ulong(literals.at + from[k]) & ~3ul));
                v[k] = uint2(*(device const packed_uint2*)(page.values + (copies && outside ? base + at - d - page.strip : 0u)));
                known[k] = !waits[k] && copies ? known[k] | 16u : known[k];
            }
            if (simd_any(bad)) return false;
            const uint skew = uint(ulong(literals.at));
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < LANE; ++k) {
                const uint r = ((skew + from[k]) & 3u) * 8u;
                const uint2 literal = uint2(funnel(l[k].y, l[k].x, r), funnel(l[k].z, l[k].y, r)), low = low_bytes(known[k] & 15u);
                v[k] = (literal & low) | (v[k] & ~low);
            }
            if (lane == 0u && head != 0u) v[0] = head_word;
            some = simd_any(some);
            if (some && simd_all(linked && (lane != 0u || !waits[0]))) {
                // Every open word repeats the upper bytes of the word before it. Word 0 has none in the window: it only
                // waits if it repeats the levels, which are not stored with the values.
                uint2 run_value = 0u; uint run_known = 0u;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < LANE; ++k) {
                    const uint n = waits[k] ? known[k] & 15u : 8u;
                    const uint2 low = low_bytes(n);
                    run_value = (v[k] & low) | (run_value & ~low); run_known = max(run_known, n);
                    v[k] = run_value; known[k] = run_known;
                }
                uint2 scan = run_value; uint scan_known = run_known;
                for (uint step = 1u; step < 32u; step *= 2u) {
                    const uint2 other_value = simd_shuffle(scan, (lane - step) & 31u); const uint other_known = simd_shuffle(scan_known, (lane - step) & 31u);
                    if (lane >= step) { const uint2 low = low_bytes(scan_known); scan = (scan & low) | (other_value & ~low); scan_known = max(scan_known, other_known); }
                }
                const uint2 incoming = simd_shuffle(scan, (lane - 1u) & 31u);
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < LANE; ++k) { const uint2 low = low_bytes(known[k]); v[k] = (v[k] & low) | (incoming & ~low); }
                some = false;
            }
            // ---- Store
            // Words past the end of the window are stored too: the next window replaces them.
            const bool careful = base < page.strip || base + WINDOW > page.bytes;
            if (!careful) {
                device packed_uint4* to = (device packed_uint4*)(page.values + (base + 8u * mine - page.strip));
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < LANE; k += 2u) to[k / 2u] = packed_uint4(uint4(v[k], v[k + 1u]));
            } else {
                if (base == 0u && lane == 0u) t.top = v[0];
                for (uint k = 0u; k < LANE; ++k) {
                    const uint at = base + 8u * (mine + k);
                    if (mine + k < full && at >= page.strip) *(device packed_uint2*)(page.values + (at - page.strip)) = packed_uint2(v[k]);
                    if (mine + k == full) t.tail = v[k];
                }
            }
            if (some) {
                uint n = 0u;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < LANE; ++k) n += uint(waits[k]);
                uint slot = simd_prefix_exclusive_sum(n);
                const uint waiting = simd_broadcast(slot + n, 31u);
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < LANE; ++k) {
                    t.list[waits[k] ? slot : SPARE] = (mine + k) | cover[k] << 8 | inside[k] << 16;
                    t.open[mine + k] = uchar(waits[k]);
                    slot += uint(waits[k]);
                }
                simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                t.list[SPARE] = 0u; t.open[SPARE] = 0u;
                finish_words(t, page, literals, base, careful, head, head_word, count, full, waiting, lane);
            }
            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            base += full * 8u; head = window & 7u;
            if (head != 0u) head_word = careful ? t.tail : uint2(*(device const packed_uint2*)(page.values + (base - page.strip)));
        }
        if (base + head - begin > page.largest_block) return false;
    }
    if (base + head != page.bytes) return false;
    for (uint k = lane; k < head; k += 32u) page.values[base - page.strip + k] = uchar(byte_of(head_word, k));
    return true;
}
constant uint SIMDS = 2u;
kernel void ma_zstd_pages(constant MAZstdPagesParams& p [[buffer(0)]], device const uchar* in [[buffer(1)]], device const MAZstdBlock* blocks [[buffer(2)]],
                 device const uint* records [[buffer(3)]], device const MAZstdPage* pages [[buffer(4)]],
                 device uchar* state [[buffer(5)]], device ulong* heads [[buffer(6)]], device atomic_uint* next [[buffer(7)]],
                 uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup WindowMemory memory[SIMDS];
    if (simd >= SIMDS) return;
    for (;;) {
        const uint page = simd_broadcast(lane == 0u ? atomic_fetch_add_explicit(next, 1u, memory_order_relaxed) : 0u, 0u);
        if (page >= p.pages) return;
        if (state[page] != 0u) continue;
        const MAZstdPage out = pages[page];
        const Page to = {out.values, out.bytes, p.strip, out.largest_block};
        if (rebuild_page(memory[simd], to, in, blocks, out.first_block, out.blocks, records, lane)) {
            if (lane == 0u && p.strip != 0u) heads[page] = ulong(memory[simd].top.x) | ulong(memory[simd].top.y) << 32;
        } else if (lane == 0u) state[page] = 1u;
    }
}
