#pragma once
// Zstd frame decoder tuned for Parquet pages of fixed-width values.
//
// In a numeric page nearly every sequence rebuilds one value, and whether it
// reuses a recent offset is close to random. libzstd branches on that, so it
// mispredicts constantly and also waits on one serial state chain. Here the
// offset history is updated with a byte shuffle instead of a branch, and two
// pages are decoded together so each one hides the other's latency.
//
// The hot loop only handles common sequences. Everything else takes a fully
// checked scalar step, and a frame this decoder refuses is left to libzstd.

#include "zstd_entropy.hpp"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <new>
#include <utility>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace ma::parquet_scan::zfast {

struct Frame {
    const uint8_t* src = nullptr;  // from Lane::input(), or with kFrontPad and kBackPad readable around it
    size_t src_len = 0;
    uint8_t* dst = nullptr;        // receives decoded bytes [strip, raw_len)
    size_t raw_len = 0;
    uint32_t strip = 0;            // leading page-header bytes returned separately (at most 16)
    int64_t tag = -1;              // caller's identifier
};

#if defined(__aarch64__)

namespace entropy = ma::parquet_scan::het::detail_zstd;

#define MA_ZFAST_INLINE inline __attribute__((always_inline))
#define MA_ZFAST_NOINLINE __attribute__((noinline))

inline constexpr size_t kMaxBlock = 128 * 1024;
// A corrupt block can run the hot loop past its input until the next check. One
// batch reads at most 7 bytes of bits and 16 bytes of literals per sequence.
inline constexpr size_t kBatch = 4096;
inline constexpr size_t kFrontPad = kBatch * 8;
inline constexpr size_t kBackPad = kBatch * 16 + 64;

inline constexpr uint32_t kLitBase[36] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40,
    48, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536};
inline constexpr uint32_t kMatchBase[53] = {
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
    29, 30, 31, 32, 33, 34, 35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027, 2051,
    4099, 8195, 16387, 32771, 65539};

// One decoding state. Fields of the three active entries are summed, and the wide loop adds a match
// length's field at bit 40 to the rotation, so every field below bit 32 has headroom for its addends.
//   [0:8)   rotation (mod 64) that brings a state field to bit 4
//   [8:16)  bits consumed: state bits plus extra bits
//   [16:24) literal or match length
//   [24:32) row of the offset shuffle: 4 new offset, 8 no literals, 16 needs the wide loop, 64 scalar only
//   [32:33) nothing to look up: one to seven literals or the last offset, and no state bits; set for
//           every match length that the wide loop takes
//   [33:40) extra-bit mask of a length
//   [40:48) offsets: minus the state bits; lengths: minus the extra bits (mod 64)
//   [48:64) state-bit mask, scaled to the 16-byte entry size
struct alignas(16) Entry {
    uint64_t fields;
    const Entry* next;  // first successor; the state bits select one
};
static_assert(sizeof(Entry) == 16);

struct Tables {
    Entry lit[512], match[512], offset[256];
    uint8_t lit_sym[512], match_sym[512], offset_sym[256];
};

enum class Kind { literal, offset, match };

// What a hot loop takes. Each one also takes what the one before does, but slower.
//   narrow  fewer than 16 literals, then a match of at most 16 bytes from at least 16 bytes back
//   wide    lengths with up to six extra bits, and matches from eight bytes back
//   sorted  is quick at repeating the last eight bytes with some of the lowest ones changed
enum class Loop { narrow, wide, sorted };

inline constexpr uint64_t kWideOnly = 16, kScalarOnly = 64;
inline constexpr uint64_t kSteady = 1ull << 32, kExtraMask = 0xfeull << 32;

// Symbol-dependent half of an entry.
inline uint64_t symbol_fields(Kind kind, uint32_t s) noexcept {
    auto pack = [](uint64_t rot, uint64_t bits, uint64_t len, uint64_t row, uint64_t mask, uint64_t aux) {
        return rot | bits << 8 | len << 16 | row << 24 | mask << 32 | aux << 40;
    };
    // Up to code 26 all bits of a sequence but the extra ones of its literal length fit into 56.
    if (kind == Kind::offset) return pack(63 - s, s, 0, s > 26 ? kScalarOnly : s >= 2 ? 4 : 0, 0, 0);
    if (kind == Kind::literal) {
        const uint32_t extra = entropy::LL_BITS[s];
        if (extra > 6) return pack(0, extra, 0, kScalarOnly, 0, 0);
        // The state's part of the rotation is at least 52, so the sum of both stays below 64.
        return pack(0, extra, kLitBase[s], extra ? kWideOnly : kLitBase[s] ? 0 : 8,
                    ((1u << extra) - 1) << 1, (0 - extra) & 63) - extra;
    }
    const uint32_t extra = entropy::ML_BITS[s];
    if (extra > 4) return pack(0, extra, 0, kScalarOnly, 0, 0);
    return pack(0, extra, kMatchBase[s], extra || kMatchBase[s] > 16 ? kWideOnly : 0,
                ((1u << extra) - 1) << 1 | 1, (0 - extra) & 63);
}

// Whether a symbol leaves nothing to look up when its state reads no bits either.
inline bool steady_symbol(Kind kind, uint32_t s) noexcept {
    return kind == Kind::literal ? s >= 1 && s <= 7 : kind == Kind::offset && s == 0;
}

// State-bit-dependent half of an entry.
inline uint64_t state_fields(Kind kind, uint32_t bits) noexcept {
    const uint64_t back = (0 - bits) & 63;
    const uint64_t rot = kind == Kind::literal ? (0 - 3 - bits) & 63 : kind == Kind::match ? back : 0;
    return rot | uint64_t(bits) << 8 | (kind == Kind::offset ? back << 40 : 0) | uint64_t(((1u << bits) - 1) << 4) << 48;
}

inline void build_table(Kind kind, const int16_t* count, uint32_t symbols, uint32_t log,
                        Entry* out, uint8_t* sym) noexcept {
    const uint32_t size = 1u << log, mask = size - 1, step = (size >> 1) + (size >> 3) + 3;
    uint16_t next[64];
    uint64_t fields[64], state[10];
    uint32_t high = size - 1;
    for (uint32_t s = 0; s < symbols; ++s) {
        next[s] = uint16_t(count[s] == -1 ? 1 : count[s]);
        if (count[s] == -1) sym[high--] = uint8_t(s);
        if (count[s]) fields[s] = symbol_fields(kind, s);
    }
    for (uint32_t b = 0; b <= log; ++b) state[b] = state_fields(kind, b);
    // Only a symbol with more than half of the table has states that read no bits.
    for (uint32_t s = 0; s < 8 && s < symbols; ++s)
        if (count[s] > int(size / 2) && steady_symbol(kind, s)) state[0] |= kSteady;
    if (high == size - 1) {
        // No low-probability symbols: lay the runs out in order, then scatter them.
        uint8_t runs[512 + 8];
        size_t at = 0;
        for (uint32_t s = 0; s < symbols; ++s) {
            const uint64_t fill = s * 0x0101010101010101ull;
            for (int i = 0; i < count[s]; i += 8) std::memcpy(runs + at + i, &fill, 8);
            at += size_t(count[s]);
        }
        for (uint32_t i = 0, p = 0; i < size; i += 2, p = (p + 2 * step) & mask) {
            sym[p] = runs[i];
            sym[(p + step) & mask] = runs[i + 1];
        }
    } else {
        uint32_t p = 0;
        for (uint32_t s = 0; s < symbols; ++s)
            for (int i = 0; i < count[s]; ++i) {
                sym[p] = uint8_t(s);
                do p = (p + step) & mask; while (p > high);
            }
    }
    for (uint32_t i = 0; i < size; ++i) {
        const uint32_t s = sym[i], n = next[s]++, b = log - (31 - uint32_t(__builtin_clz(n)));
        out[i].fields = fields[s] + state[b];
        out[i].next = out + ((n << b) - size);
    }
}

// The three recent offsets, biased by +3, plus the candidate in the last
// element. Row bits 0-1 are the low bits of the offset value; see Entry for the
// rest. Rows the hot loop cannot take produce offset 0, which fails its check.
struct Shuffles {
    alignas(64) uint8_t row[256][16];
    // For a word that repeats: a mask of its first n bytes, and the shuffle that turns it by n bytes.
    uint8_t first[8][16], turn[8][16];
};
constexpr Shuffles make_shuffles() {
    Shuffles t{};
    for (int n = 0; n < 8; ++n)
        for (int i = 0; i < 16; ++i) {
            t.first[n][i] = i % 8 < n ? 0xff : 0;
            t.turn[n][i] = uint8_t((i + n) % 8);
        }
    for (auto& r : t.row) for (auto& b : r) b = 0xff;
    auto set = [&](int row, int a, int b, int c) {
        const int from[4] = {a, b, c, 3};
        for (int i = 0; i < 4; ++i) for (int k = 0; k < 4; ++k) t.row[row][i * 4 + k] = uint8_t(from[i] * 4 + k);
    };
    set(1, 0, 1, 2);
    set(2, 1, 0, 2);
    set(3, 2, 0, 1);
    set(8 + 1, 1, 0, 2);
    set(8 + 2, 2, 0, 1);  // 8 + 3 is "last offset minus one", left to the scalar step
    for (int low = 0; low < 4; ++low) {
        set(4 + low, 3, 0, 1);
        set(8 + 4 + low, 3, 0, 1);
    }
    return t;
}
inline constexpr Shuffles kShuffles = make_shuffles();

class Lane {
  public:
    // Padded input space for one compressed frame; nullptr if out of memory.
    uint8_t* input(size_t len) noexcept {
        if (len > input_size_) {
            const size_t want = len + len / 4;
            input_.reset(static_cast<uint8_t*>(std::calloc(1, want + kFrontPad + kBackPad)));
            input_size_ = input_ ? want : 0;
        }
        return input_ ? input_.get() + kFrontPad : nullptr;
    }

  private:
    struct Free { void operator()(void* p) const noexcept { std::free(p); } };
    std::unique_ptr<uint8_t, Free> input_, literals_;
    size_t input_size_ = 0;
    std::unique_ptr<Tables> tables_;
    entropy::CpuHuffTable huffman_;

    // Hot state. `pos` counts the bits left in the sequence stream at `bits`.
    const uint8_t* bits_ = nullptr;
    int64_t pos_ = 0;
    const Entry *lit_ = nullptr, *match_ = nullptr, *offset_ = nullptr;
    uint8_t* op_ = nullptr;
    const uint8_t* lp_ = nullptr;
    uint32x4_t recent_{};

    Frame frame_;
    const uint8_t *src_ = nullptr, *src_end_ = nullptr, *lit_end_ = nullptr;
    uint8_t* out_end_ = nullptr;
    uint32_t left_ = 0;  // sequences left in this block, including the last
    uint32_t taken_ = 0, misses_ = 0;
    uint32_t lit_log_ = 0, match_log_ = 0, offset_log_ = 0;
    bool have_lit_ = false, have_match_ = false, have_offset_ = false;
    bool last_block_ = false;
    size_t max_block_ = 0;     // the window limits the size of a block, stored and decoded
    size_t block_limit_ = 0;   // offset in dst that the current block may not pass
    Loop loop_ = Loop::narrow;
    // About the current tables: whether literal lengths can have extra bits, whether lengths that only
    // the wide loop takes are common, and whether nearly every offset is the last one.
    bool wordy_ = false, wide_literals_ = false, wide_matches_ = false, last_offset_ = false;
    uint8_t header_[16] = {};

    bool prepare() noexcept {
        if (!tables_) tables_.reset(new (std::nothrow) Tables);
        if (!literals_) literals_.reset(static_cast<uint8_t*>(std::calloc(1, kMaxBlock + kBackPad)));
        return tables_ && literals_;
    }

    static MA_ZFAST_INLINE uint64_t load64(const void* p) noexcept { uint64_t v; std::memcpy(&v, p, 8); return v; }
    static MA_ZFAST_INLINE void store64(void* p, uint64_t v) noexcept { std::memcpy(p, &v, 8); }

    uint64_t read_bits(uint32_t n) noexcept {
        pos_ -= n;
        if (pos_ < 0 || !n) return 0;
        return (load64(bits_ + (pos_ >> 3)) >> (pos_ & 7)) & ((1ull << n) - 1);
    }

    struct Hot {
        uint64_t pos;  // absolute bit address of the next unread bit
        const Entry *lit, *match, *offset;
        uint8_t* op;
        const uint8_t* lp;
        uint32x4_t recent;
        uint8x16_t last;  // sorted loop: the eight bytes before op, twice
    };

    static MA_ZFAST_INLINE const Entry* successor(const Entry* base, uint64_t scaled) noexcept {
        return reinterpret_cast<const Entry*>(reinterpret_cast<const char*>(base) + scaled);
    }
    static MA_ZFAST_INLINE void load_entry(const Entry* e, uint64_t& fields, const Entry*& next) noexcept {
        // One paired load; the compiler splits this into two on its own.
        asm("ldp %0, %1, [%2]" : "=&r"(fields), "=r"(next) : "r"(e), "m"(*e));
    }

    // The eight bytes at p in both halves.
    static MA_ZFAST_INLINE uint8x16_t twice(const uint8_t* p) noexcept {
        return vreinterpretq_u8_u64(vld1q_dup_u64(reinterpret_cast<const uint64_t*>(p)));
    }

    // Decodes one sequence, or returns false with the state untouched.
    template <Loop L>
    static MA_ZFAST_INLINE bool step(Hot& h, const Lane& lane, const uint8_t* dst3, const Shuffles* shuffles,
                                     uint64_t top) noexcept {
        constexpr bool Wide = L != Loop::narrow;
        uint64_t fl, fm, fo;
        const Entry *nl, *nm, *no;
        load_entry(h.lit, fl, nl);
        load_entry(h.match, fm, nm);
        load_entry(h.offset, fo, no);
        // The next unread bit goes to the top; at least 56 bits below it are valid.
        const uint64_t word = load64(reinterpret_cast<const uint8_t*>(h.pos >> 3) - 7);
        const uint64_t w = __builtin_rotateright64(word, h.pos | 56);
        const uint64_t s1 = Wide ? fo + ((fm >> 40) & 0x3f) : fo;
        const uint64_t s2 = s1 + fl, s3 = s2 + fm, s4 = s3 + (fo >> 40);
        uint64_t ll = (fl >> 16) & 0xff;
        uint64_t len = (s3 >> 16) & 0xff;
        if constexpr (Wide) len += ((__builtin_rotateright64(w, s1) & (fm >> 32)) & 0xfe) >> 1;
        if constexpr (L == Loop::sorted) {
            if ((fl & fm & fo & kSteady) && vgetq_lane_u32(h.recent, 0) == 8 + 3) {
                // A sorted column: the last value again but for its lowest bytes, and repeated.
                const uint8x16_t v = vbslq_u8(vld1q_u8(shuffles->first[ll]), twice(h.lp), h.last);
                for (int i = 0; i < 64; i += 16) vst1q_u8(h.op + i, v);
                for (uint64_t i = 64; __builtin_expect(i < len, 0); i += 16) vst1q_u8(h.op + i, v);
                h.last = vqtbl1q_u8(v, vld1q_u8(shuffles->turn[len & 7]));
                h.lit = nl;
                h.match = nm;
                h.offset = no;
                // Only the match length can take bits. Its state often repeats too, and the branch keeps
                // the next sequence from waiting for bits that there are not.
                if (const uint64_t bits = (fm >> 8) & 0xff) {
                    h.match = successor(nm, __builtin_rotateright64(w, 60 - bits) & (fm >> 48));
                    h.pos -= bits;
                }
                h.op += len;
                h.lp += ll;
                return true;
            }
        }
        const uint64_t value = (top | (w >> 1)) >> (fo & 63);  // offset value: implicit one, then the extra bits
        uint64_t row = Wide ? (s3 >> 24) & 0x0f : (s3 >> 24) & 0xff;
        asm("bfxil %0, %1, #0, #2" : "+r"(row) : "r"(value));
        const uint8x16_t recent = vqtbl1q_u8(vreinterpretq_u8_u32(vsetq_lane_u32(uint32_t(value), h.recent, 3)),
                                            vld1q_u8(shuffles->row[row]));
        const uint64_t off3 = vgetq_lane_u32(vreinterpretq_u32_u8(recent), 0);  // offset + 3
        if constexpr (!Wide) {
            uint8_t* const mp = h.op + ll;
            const uint8_t* const from3 = mp - off3;  // match source - 3
            if (__builtin_expect((off3 < 16 + 3) | (from3 < dst3), 0)) return false;
            vst1q_u8(h.op, vld1q_u8(h.lp));
            vst1q_u8(mp, vld1q_u8(from3 + 3));
        } else {
            if (__builtin_expect(((s3 >> 24) & 0xc0) != 0, 0)) return false;
            const uint64_t more = fl & kExtraMask;
            if (__builtin_expect(more != 0, 0)) {
                const uint64_t extra = ((__builtin_rotateright64(w, s1 + ((fl >> 40) & 0x3f)) & (more >> 32)) & 0xfe) >> 1;
                ll += extra;
                len += extra;
                if (((s3 >> 8) & 0xff) > 56 || int64_t(ll) > lane.lit_end_ - h.lp) return false;
            }
            uint8_t* const mp = h.op + ll;
            const uint8_t* const from3 = mp - off3;
            if (__builtin_expect(off3 < 8 + 3 || from3 < dst3, 0)) return false;
            if (off3 == 8 + 3) {
                // Runs of one value: blend the new low bytes in once and repeat the word.
                if (__builtin_expect(ll > 7, 0)) return false;
                const uint64_t keep = ~0ull << (ll * 8);
                const uint64_t v = (load64(h.op - 8) & keep) | (load64(h.lp) & ~keep);
                for (int i = 0; i < 64; i += 8) store64(h.op + i, v);
                for (uint64_t i = 64; __builtin_expect(i < len, 0); i += 8) store64(h.op + i, v);
            } else {
                if (__builtin_expect(off3 < 16 + 3, 0)) return false;
                vst1q_u8(h.op, vld1q_u8(h.lp));
                for (uint64_t i = 16; __builtin_expect(i < ll, 0); i += 16) vst1q_u8(h.op + i, vld1q_u8(h.lp + i));
                vst1q_u8(mp, vld1q_u8(from3 + 3));
                vst1q_u8(mp + 16, vld1q_u8(from3 + 19));
                for (uint64_t i = 32; __builtin_expect(ll + i < len, 0); i += 16)
                    vst1q_u8(mp + i, vld1q_u8(from3 + 3 + i));
            }
        }
        h.lit = successor(nl, __builtin_rotateright64(w, s2) & (fl >> 48));
        h.match = successor(nm, __builtin_rotateright64(w, s3) & (fm >> 48));
        h.offset = successor(no, __builtin_rotateright64(w, s4) & (fo >> 48));
        h.pos -= (s3 >> 8) & 0xff;
        h.op += len;
        h.lp += ll;
        h.recent = vreinterpretq_u32_u8(recent);
        if constexpr (L == Loop::sorted) h.last = twice(h.op - 8);
        return true;
    }

    // Runs up to n sequences on one lane or two, each in its own kind of loop. Returns the
    // lane that needs the scalar step, or -1. Every lane's position is written back.
    template <int K, Loop L0, Loop L1 = L0>
    static MA_ZFAST_NOINLINE int run(Lane* const* lanes, uint32_t n) noexcept {
        Hot h[K];
        const uint8_t* dst3[K];
        for (int k = 0; k < K; ++k) {
            const Lane& l = *lanes[k];
            h[k] = {(uint64_t(reinterpret_cast<uintptr_t>(l.bits_)) << 3) + uint64_t(l.pos_),
                    l.lit_, l.match_, l.offset_, l.op_, l.lp_, l.recent_, twice(l.op_ - 8)};
            dst3[k] = l.frame_.dst - 3;
        }
        const Shuffles* shuffles = &kShuffles;
        uint64_t top = 1ull << 63;
        asm("" : "+r"(shuffles), "+r"(top));  // keep both in registers
        uint64_t todo = n;
        int stopped = -1;
        for (; todo; --todo) {
            if (__builtin_expect(!step<L0>(h[0], *lanes[0], dst3[0], shuffles, top), 0)) { stopped = 0; break; }
            if constexpr (K > 1)
                if (__builtin_expect(!step<L1>(h[1], *lanes[1], dst3[1], shuffles, top), 0)) { stopped = 1; break; }
        }
        for (int k = 0; k < K; ++k) {
            Lane& l = *lanes[k];
            const uint32_t done = uint32_t(n - todo) + (k < stopped ? 1 : 0);
            l.pos_ = int64_t(h[k].pos - (uint64_t(reinterpret_cast<uintptr_t>(l.bits_)) << 3));
            l.lit_ = h[k].lit;
            l.match_ = h[k].match;
            l.offset_ = h[k].offset;
            l.op_ = h[k].op;
            l.lp_ = h[k].lp;
            l.recent_ = h[k].recent;
            l.left_ -= done;
            l.taken_ += done;
        }
        return stopped;
    }

    // Runs one or two lanes, the one with the narrower loop first.
    static int run_loops(Lane* const* lanes, int count) noexcept {
        using enum Loop;
        const Lane &a = *lanes[0], &b = *lanes[count - 1];
        const uint32_t n = std::min(a.hot_budget(), b.hot_budget());
        if (count == 1) {
            if (a.loop_ == narrow) return run<1, narrow>(lanes, n);
            return a.loop_ == wide ? run<1, wide>(lanes, n) : run<1, sorted>(lanes, n);
        }
        if (a.loop_ == narrow) {
            if (b.loop_ == narrow) return run<2, narrow>(lanes, n);
            return b.loop_ == wide ? run<2, narrow, wide>(lanes, n) : run<2, narrow, sorted>(lanes, n);
        }
        return b.loop_ == wide ? run<2, wide>(lanes, n) : run<2, sorted>(lanes, n);
    }

    uint32_t hot_budget() const noexcept {
        // What one sequence can add, and where its last copy can end.
        const size_t adds = loop_ == Loop::narrow ? 16 + 16 : wordy_ ? 127 + 98 : 16 + 98;
        const size_t writes = loop_ == Loop::narrow ? 32 : adds + 16;
        const size_t room = size_t(out_end_ - op_);
        // The run fill reads the eight bytes before op, so the frame must have started.
        if (left_ <= 1 || room < writes || op_ - frame_.dst < 8) return 0;
        return uint32_t(std::min<size_t>({left_ - 1, kBatch, (room - writes) / adds + 1}));
    }
    bool hot_valid() const noexcept { return pos_ >= 0 && lp_ <= lit_end_; }

    // One sequence with every check. Also resolves matches into the stripped header.
    MA_ZFAST_NOINLINE bool scalar_step() noexcept {
        const Tables& t = *tables_;
        const uint32_t ls = t.lit_sym[lit_ - t.lit], ms = t.match_sym[match_ - t.match], os = t.offset_sym[offset_ - t.offset];
        const uint64_t value = (1ull << os) + read_bits(os);
        const uint64_t ml = kMatchBase[ms] + read_bits(entropy::ML_BITS[ms]);
        const uint64_t ll = kLitBase[ls] + read_bits(entropy::LL_BITS[ls]);
        if (left_ > 1) {
            const Entry *l = lit_, *m = match_, *o = offset_;
            lit_ = l->next + read_bits(uint32_t(__builtin_popcountll(l->fields >> 48)));
            match_ = m->next + read_bits(uint32_t(__builtin_popcountll(m->fields >> 48)));
            offset_ = o->next + read_bits(uint32_t(__builtin_popcountll(o->fields >> 48)));
        }
        if (pos_ < 0) return false;
        uint32_t r[4];
        vst1q_u32(r, vsubq_u32(recent_, vdupq_n_u32(3)));
        uint64_t off = value - 3;
        uint64_t slot = 2;
        if (value <= 3) {
            const uint64_t i = value - 1 + (ll == 0);
            off = i < 3 ? r[i] : uint64_t(r[0]) - 1;
            slot = std::min<uint64_t>(i, 2);
        }
        // The offset moves to the front; those ahead of its old slot shift back.
        if (slot > 1) r[2] = r[1];
        if (slot > 0) r[1] = r[0];
        r[0] = uint32_t(off);
        return execute(ll, ml, off, r);
    }

    // The scalar step for a sequence the hot loop refused. Changes the loop if many offsets
    // are too short for the narrow one, which the tables of the block do not tell.
    bool stopped_step() noexcept {
        if (!scalar_step()) return false;
        const uint32_t off3 = vgetq_lane_u32(recent_, 0);
        if (off3 >= 8 + 3 && off3 < 16 + 3) {
            if (sorted()) loop_ = Loop::sorted;
            else if (loop_ == Loop::narrow && ++misses_ >= 16 && misses_ * 64 > taken_) loop_ = Loop::wide;
        }
        return true;
    }
    bool sorted() const noexcept { return last_offset_ && vgetq_lane_u32(recent_, 0) == 8 + 3; }

    bool execute(uint64_t ll, uint64_t ml, uint64_t off, const uint32_t* recent) noexcept {
        const uint64_t room = uint64_t(out_end_ - op_);
        // The page header is the start of the first literals and is kept aside.
        const uint64_t skip = std::exchange(pending_header_, 0u);
        if (!off || off > UINT32_MAX - 3 || lp_ > lit_end_ || ll > uint64_t(lit_end_ - lp_) || ll < skip ||
            ll - skip + ml > room) return false;
        recent_ = vaddq_u32(vld1q_u32(recent), vdupq_n_u32(3));
        std::memcpy(header_, lp_, skip);
        std::memcpy(op_, lp_ + skip, ll - skip);
        op_ += ll - skip;
        lp_ += ll;
        int64_t from = (op_ - frame_.dst) - int64_t(off);
        if (from < -int64_t(frame_.strip)) return false;
        uint64_t n = ml;
        for (; n && from < 0; ++from, --n) *op_++ = header_[int64_t(frame_.strip) + from];
        const uint8_t* src = op_ - off;
        if (off >= n) {
            std::memcpy(op_, src, n);
            op_ += n;
        } else {
            while (n--) *op_++ = *src++;
        }
        --left_;
        ++taken_;
        return true;
    }
    uint32_t pending_header_ = 0;

    bool emit(const uint8_t* p, size_t n) noexcept {
        if (const uint32_t skip = std::exchange(pending_header_, 0u)) {
            if (n < skip) return false;
            std::memcpy(header_, p, skip);
            p += skip;
            n -= skip;
        }
        if (n > size_t(out_end_ - op_)) return false;
        std::memcpy(op_, p, n);
        op_ += n;
        return true;
    }

    bool start(const Frame& f) noexcept {
        if (!prepare() || !f.src || f.src_len < 9 || f.strip > sizeof(header_) || f.raw_len < f.strip ||
            fast::load_u32(f.src) != 0xFD2FB528u) return false;
        const uint8_t descriptor = f.src[4];
        if (descriptor & 0x0f) return false;  // checksum, dictionary or reserved bits: libzstd
        const uint32_t size_flag = descriptor >> 6;
        const bool single = (descriptor >> 5) & 1;  // the content is the window
        const uint32_t window_log = single ? 0 : 10 + (f.src[5] >> 3);
        if (window_log > 31) return false;
        const uint64_t window = single ? f.raw_len : (8ull + (f.src[5] & 7)) << (window_log - 3);
        max_block_ = size_t(std::min<uint64_t>(window, kMaxBlock));
        size_t p = 5 + (single ? 0 : 1);
        const size_t size_bytes = size_flag ? size_t(1) << size_flag : single ? 1 : 0;
        if (p + size_bytes > f.src_len) return false;
        if (size_bytes) {
            uint64_t size = 0;
            std::memcpy(&size, f.src + p, size_bytes);
            if (size_bytes == 2) size += 256;
            if (size != f.raw_len) return false;
        }
        frame_ = f;
        src_ = f.src + p + size_bytes;
        src_end_ = f.src + f.src_len;
        op_ = f.dst;
        out_end_ = f.dst + (f.raw_len - f.strip);
        pending_header_ = f.strip;
        const uint32_t initial[4] = {1 + 3, 4 + 3, 8 + 3, 0};
        recent_ = vld1q_u32(initial);
        left_ = 0;
        last_block_ = have_lit_ = have_match_ = have_offset_ = false;
        huffman_.valid = false;
        return true;
    }

    bool literals(const uint8_t* b, const uint8_t* end, const uint8_t*& sequences) noexcept {
        const size_t size = size_t(end - b);
        const uint32_t type = b[0] & 3, format = (b[0] >> 2) & 3;
        uint64_t head = 0;
        std::memcpy(&head, b, std::min<size_t>(size, 5));
        size_t head_size, regenerated, stored;
        if (type < 2) {
            if (format == 1) { head_size = 2; regenerated = (head >> 4) & 0xfff; }
            else if (format == 3) { head_size = 3; regenerated = (head >> 4) & 0xfffff; }
            else { head_size = 1; regenerated = (head >> 3) & 0x1f; }
            stored = type == 1 ? 1 : regenerated;
        } else {
            const uint32_t width = format < 2 ? 10 : format == 2 ? 14 : 18;
            head_size = format < 2 ? 3 : format == 2 ? 4 : 5;
            regenerated = (head >> 4) & ((1u << width) - 1);
            stored = (head >> (4 + width)) & ((1u << width) - 1);
        }
        if (regenerated > max_block_ || head_size + stored > size) return false;
        const uint8_t* p = b + head_size;
        sequences = p + stored;
        lp_ = type == 0 ? p : literals_.get();
        lit_end_ = lp_ + regenerated;
        if (type == 0) return true;
        if (type == 1) {
            std::memset(literals_.get(), *p, regenerated);
            return true;
        }
        return entropy::decode_huff_block_cpu(p, uint32_t(stored), literals_.get(), uint32_t(regenerated),
                                              format != 0, type == 2, huffman_);
    }

    bool table(Kind kind, uint32_t mode, const uint8_t*& p, const uint8_t* end) noexcept {
        Tables& t = *tables_;
        Entry* out = kind == Kind::literal ? t.lit : kind == Kind::match ? t.match : t.offset;
        uint8_t* sym = kind == Kind::literal ? t.lit_sym : kind == Kind::match ? t.match_sym : t.offset_sym;
        uint32_t& log = kind == Kind::literal ? lit_log_ : kind == Kind::match ? match_log_ : offset_log_;
        bool& have = kind == Kind::literal ? have_lit_ : kind == Kind::match ? have_match_ : have_offset_;
        const uint32_t max_symbol = kind == Kind::literal ? 35 : kind == Kind::match ? 52 : 31;
        if (mode == 3) return have;
        have = true;
        if (mode == 0) {
            log = kind == Kind::offset ? 5 : 6;
            const int16_t* count = kind == Kind::literal ? entropy::LL_DEF : kind == Kind::match ? entropy::ML_DEF : entropy::OF_DEF;
            const uint32_t symbols = kind == Kind::literal ? 36 : kind == Kind::match ? 53 : 29;
            build_table(kind, count, symbols, log, out, sym);
            judge(kind, count, symbols, log);
            return true;
        }
        if (mode == 1) {
            if (p >= end || *p > max_symbol) return false;
            const uint32_t s = sym[0] = *p++;
            int16_t count[53] = {};
            count[s] = 1;
            log = 0;
            judge(kind, count, s + 1, log);
            out[0] = {symbol_fields(kind, s) + state_fields(kind, 0) + (steady_symbol(kind, s) ? kSteady : 0), out};
            return true;
        }
        entropy::Norm norm;
        const size_t used = entropy::read_norm(p, size_t(end - p), max_symbol, kind == Kind::offset ? 8 : 9, norm);
        if (!used) return false;
        p += used;
        log = norm.log;
        build_table(kind, norm.count, norm.symbols, log, out, sym);
        judge(kind, norm.count, norm.symbols, log);
        return true;
    }

    // Notes what a table makes the loops expect.
    void judge(Kind kind, const int16_t* count, uint32_t symbols, uint32_t log) noexcept {
        const int size = 1 << log;
        if (kind == Kind::offset) {
            last_offset_ = count[0] > size / 8 * 7;
            return;
        }
        // Lengths that only the wide loop takes. Refusing one costs as much as taking a hundred. A
        // single entry can stand for much less than its share, so it does not count.
        const uint32_t first = kind == Kind::literal ? 16 : 14, last = kind == Kind::literal ? 26 : 42;
        int share = 0;
        bool any = false;
        for (uint32_t s = first; s < std::min(symbols, last); ++s) {
            any |= count[s] != 0;
            if (count[s] > 1 || log == 0) share += count[s];
        }
        if (kind == Kind::literal) wordy_ = any;
        (kind == Kind::literal ? wide_literals_ : wide_matches_) = share * 100 > size;
    }

    enum class Block { ready, finished, failed };

    // Moves to the next block that has sequences, copying plain blocks on the way.
    template <class Enough> Block next_block(const Enough& enough) noexcept {
        for (;;) {
            if (enough(frame_, size_t(op_ - frame_.dst))) return Block::finished;
            if (last_block_) return op_ == out_end_ && src_ == src_end_ && !pending_header_ ? Block::finished : Block::failed;
            if (src_end_ - src_ < 3) return Block::failed;
            const uint32_t head = src_[0] | uint32_t(src_[1]) << 8 | uint32_t(src_[2]) << 16;
            const uint32_t type = (head >> 1) & 3;
            const size_t size = head >> 3;
            src_ += 3;
            last_block_ = head & 1;
            if (type == 3 || size > kMaxBlock) return Block::failed;
            const size_t available = size_t(src_end_ - src_);
            if (type == 0) {
                if (size > available || !emit(src_, size)) return Block::failed;
                src_ += size;
                continue;
            }
            if (type == 1) {
                if (!available || pending_header_ || size > size_t(out_end_ - op_)) return Block::failed;
                std::memset(op_, *src_++, size);
                op_ += size;
                continue;
            }
            if (size > available || size > max_block_ || size < 2) return Block::failed;
            block_limit_ = size_t(op_ - frame_.dst) + max_block_ - pending_header_;
            const uint8_t* const end = src_ + size;
            const uint8_t* p = nullptr;
            if (!literals(src_, end, p) || p >= end) return Block::failed;
            src_ = end;
            uint32_t count = *p++;
            if (count >= 128) {
                const size_t more = count == 255 ? 2 : 1;
                if (size_t(end - p) < more) return Block::failed;
                count = count == 255 ? p[0] + (uint32_t(p[1]) << 8) + 0x7f00 : ((count - 128) << 8) + p[0];
                p += more;
            }
            if (!count) {
                if (p != end || !emit(lp_, size_t(lit_end_ - lp_))) return Block::failed;
                continue;
            }
            if (p >= end) return Block::failed;
            const uint8_t modes = *p++;
            if ((modes & 3) || !table(Kind::literal, modes >> 6, p, end) || !table(Kind::offset, (modes >> 4) & 3, p, end) ||
                !table(Kind::match, (modes >> 2) & 3, p, end) || p >= end || !end[-1]) return Block::failed;
            bits_ = p;
            pos_ = int64_t(end - p - 1) * 8 + (31 - __builtin_clz(end[-1]));
            const Tables& t = *tables_;
            lit_ = t.lit + read_bits(lit_log_);
            offset_ = t.offset + read_bits(offset_log_);
            match_ = t.match + read_bits(match_log_);
            if (pos_ < 0) return Block::failed;
            left_ = count;
            taken_ = misses_ = 0;
            loop_ = sorted() ? Loop::sorted : wide_literals_ || wide_matches_ ? Loop::wide : Loop::narrow;
            return Block::ready;
        }
    }

    bool finish_block() noexcept {
        return pos_ == 0 && lp_ <= lit_end_ && emit(lp_, size_t(lit_end_ - lp_)) &&
               size_t(op_ - frame_.dst) <= block_limit_;
    }

    // Takes scalar steps until the hot loop can run. Leaves left_ == 0 when the frame ended.
    template <class Enough> Block advance(const Enough& enough) noexcept {
        for (;;) {
            if (!left_) {
                if (!finish_block()) return Block::failed;
                const Block b = next_block(enough);
                if (b != Block::ready) return b;
            }
            if (hot_budget()) return Block::ready;
            if (!scalar_step()) return Block::failed;
        }
    }

    template <class Next, class Done, class Enough>
    friend void decode_frames(Next&& next, Done&& done, const Enough& enough);
};

inline Lane* thread_lanes() noexcept {
    static thread_local Lane lanes[2];
    return lanes;
}

// Decodes frames on the calling thread, two at a time. The callbacks must not call this again.
//   next(Lane&, Frame&) -> bool   supplies a frame whose bytes are in lane.input() or padded like it;
//                                 false when drained
//   done(const Frame&, bool ok, const uint8_t* header)   ok is false when libzstd must decode the frame
//   enough(const Frame&, size_t size) -> bool   called between blocks, when the first `size` bytes at
//                                               dst are final; true ends the frame there. Must not throw.
template <class Next, class Done, class Enough>
void decode_frames(Next&& next, Done&& done, const Enough& enough) {
    Lane* const storage = thread_lanes();
    Lane* active[2];
    int count = 0;
    bool drained = false;
    auto finish = [&](Lane& l, Lane::Block b) { done(l.frame_, b == Lane::Block::finished, l.header_); };
    // Loads frames until one needs the hot loop.
    auto refill = [&](Lane& l) -> bool {
        while (!drained) {
            Frame f;
            if (!next(l, f)) { drained = true; break; }
            if (!l.start(f)) { done(f, false, l.header_); continue; }
            Lane::Block b = l.next_block(enough);
            if (b == Lane::Block::ready) b = l.advance(enough);
            if (b == Lane::Block::ready) return true;
            finish(l, b);
        }
        return false;
    };
    for (int k = 0; k < 2; ++k) if (refill(storage[k])) active[count++] = &storage[k];
    while (count) {
        if (count == 2 && active[1]->loop_ < active[0]->loop_) std::swap(active[0], active[1]);
        const int stopped = Lane::run_loops(active, count);
        for (int k = count - 1; k >= 0; --k) {
            Lane& l = *active[k];
            Lane::Block b = l.hot_valid() ? Lane::Block::ready : Lane::Block::failed;
            if (b == Lane::Block::ready && k == stopped && !l.stopped_step()) b = Lane::Block::failed;
            if (b == Lane::Block::ready) b = l.advance(enough);
            if (b == Lane::Block::ready) continue;
            finish(l, b);
            if (!refill(l)) active[k] = active[--count];
        }
    }
}

template <class Next, class Done>
void decode_frames(Next&& next, Done&& done) {
    decode_frames(next, done, [](const Frame&, size_t) noexcept { return false; });
}

#undef MA_ZFAST_INLINE
#undef MA_ZFAST_NOINLINE

#endif // __aarch64__

} // namespace ma::parquet_scan::zfast
