// The GPU's Zstd kernels, compiled for the CPU.
#include "zstd_kernels_on_cpu.hpp"

#include <algorithm>
#include <memory>
#include <numeric>

#include "metal_on_cpu.hpp"

#define __METAL_VERSION__ 320
namespace kernels {
using namespace metal;
// ma_zstd_pages declares `threadgroup WindowMemory memory[SIMDS];`. This turns it into the declaration of a function
// that returns the memory of the threadgroup, and every use of the name into a call.
#define memory (*memory())
#include "../../src/kernels/zstd_decode.metal"
#undef memory
#include "../../src/kernels/zstd_text.metal"
} // namespace kernels
// C++ again
#undef constant
#undef device
#undef thread
#undef threadgroup
#undef kernel
#undef for
#undef while

namespace zstd_on_cpu {
namespace {
using namespace kernels;
using metal_on_cpu::Bound;
using metal_on_cpu::Work;
using metal_on_cpu::machine;

// ---- Why the loops end
//
// The most rounds of each loop, for the work that its thread has. The machine stops a loop that takes more.

template <uint64_t Rounds> uint64_t at_most(const Work&) { return Rounds; }

constexpr Bound kBounds[] = {
    // ---- Stage 1. A thread has one block, whose sequence count is at most 98,047.
    // A round takes one sequence or eight, or it only sets `extras`. That is cleared by rounds that take eight, so
    // there are at most as many of the third kind as of the second, and one more.
    {"ma_zstd_sequences", "left > STEPS", [](const Work& w) { return w.sequences; }},
    {"ma_zstd_sequences", "uint k = 0u; k < STEPS; ++k", at_most<8>},
    // Counts down what the loop before has left.
    {"ma_zstd_sequences", "; left != 0u; --left", at_most<8>},

    // ---- Stage 2
    // Every round takes a number from a counter that only grows, and the first one that is no page ends the loop.
    {"ma_zstd_pages", ";;", [](const Work& w) { return w.pages + 1; }},
    {"rebuild_page", "uint block = first_block; block < first_block + block_count; ++block", [](const Work& w) { return w.blocks; }},
    // A round that does not reach the end of its window takes all sequences it looks at: 127, or the block's last ones,
    // which ends the loop. The others move `base` on by a window, and the page's size limits these: `window > page.bytes - base`
    // gives up when the page would become too long.
    {"rebuild_page", "next <= b.sequences || rest != 0u", [](const Work& w) { return w.bytes / 1024 + (w.sequences + 1) / 127 + 1; }},
    {"rebuild_page", "uint j = 0u; j < LANE; j += 4u", at_most<1>},
    {"rebuild_page", "uint k = 0u; k < LANE; ++k", at_most<4>},
    {"rebuild_page", "uint k = 1u; k < LANE; ++k", at_most<3>},
    {"rebuild_page", "uint k = 0u; k < LANE; k += 2u", at_most<2>},
    {"rebuild_page", "uint step = 1u; step < 32u; step *= 2u", at_most<5>},
    {"rebuild_page", "uint k = lane; k < head; k += 32u", at_most<1>},
    // The list has at most the 128 words of a window.
    {"finish_words", "uint done = 0u; done < count; done += 32u", at_most<4>},
    // Each round finishes at least the first word that is left: the list is in the order of the words, and is_final() only
    // waits for words before the one it is asked about. All of these are finished, because they come earlier in the list
    // or never were in it, and `open` says so after the barrier.
    {"finish_words", "simd_any(todo)", at_most<32>},
    // Pieces that begin in one word: each takes at least three bytes, except for the block's last literals.
    {"build_word", "inside != 0u && piece <= pieces && (t.piece[piece].y >> 23) == w", at_most<4>},
    {"build_word", "uint k = p.start; k < p.stop; ++k", at_most<8>},
    {"build_word", "uint k = p.stop; k < 8u; ++k", at_most<8>},
    {"page_bytes", "int k = 0; k < 8; ++k", at_most<8>},

    // ---- Text. A thread has one block here, too.
    {"ma_zstd_text_sequences", "uint kind = 0; kind < MA_TEXT_KINDS; ++kind", at_most<3>},
    {"ma_zstd_text_sequences", "uint k = 0; k <= kind && other; ++k", at_most<3>},
    {"ma_zstd_text_sequences", "; left > 4; left -= 4", [](const Work& w) { return w.sequences / 4; }},
    {"ma_zstd_text_sequences", "uint i = 0; i < 4; ++i", at_most<4>},
    {"ma_zstd_text_sequences", "uint i = 0; i < left; ++i", at_most<4>},
    // There are at most 53 symbols. Every round describes at least one, or finds that there are too many.
    {"read", "uint s = 0; s < symbols; ++s", at_most<53>},
    {"read", "uint width = log; left > 1;", at_most<54>},
    // Three zeros per round, up to the most symbols.
    {"read", "uint more = count ? 0 : 3; more == 3 && symbols < limit;", at_most<18>},
    {"read", "uint i = 0; i < more && symbols < limit; ++i", at_most<3>},
    // `left` is at least 1 here, so the width stops at 0.
    {"read", "left < 1u << width", at_most<9>},
    {"build", "uint s = 0; s < symbols; ++s", at_most<53>},
    {"build", "uint s = 0, at = 0; s < symbols; ++s", at_most<53>},
    {"build", "int i = 0; i < counts[s]; ++i", at_most<512>},
    // The step is odd, so it comes to every state before it comes to one again. Those above `high` belong to rare
    // symbols, and if these have all states, no other symbol has a count.
    {"build", "at > high", at_most<53>},
    {"build", "uint i = 0; i < size; ++i", at_most<512>},
};

// ---- What the kernels may touch

[[maybe_unused]] void poison(const void* begin, const void* end) {
#ifdef MA_ON_CPU_ASAN
    __asan_poison_memory_region(begin, size_t(static_cast<const uint8_t*>(end) - static_cast<const uint8_t*>(begin)));
#endif
    (void)begin, (void)end;
}
[[maybe_unused]] void unpoison(const void* begin, const void* end) {
#ifdef MA_ON_CPU_ASAN
    __asan_unpoison_memory_region(begin, size_t(static_cast<const uint8_t*>(end) - static_cast<const uint8_t*>(begin)));
#endif
    (void)begin, (void)end;
}

// Takes the bound buffers away from the kernel, except for the parts of the arrays that it may use.
class Access {
public:
    explicit Access(const std::vector<Binding>& bindings) : bindings_(bindings) {
        for (const Binding& b : bindings_) poison(b.begin, b.end);
    }
    ~Access() {
        for (const Binding& b : bindings_) unpoison(b.begin, b.end);
    }
    Access(const Access&) = delete;
    Access& operator=(const Access&) = delete;

    // The bytes of binding i in [first, end), counted from where it starts. They have to be in its buffer.
    void allow(size_t i, uint64_t first, uint64_t end) const {
        const Binding& b = bindings_[i];
        if (first > end || end > uint64_t(b.end - b.at))
            metal_on_cpu::fail("binding %zu needs bytes %llu to %llu, but there are only %llu", i + 1, static_cast<unsigned long long>(first),
                               static_cast<unsigned long long>(end), static_cast<unsigned long long>(b.end - b.at));
        unpoison(b.at + first, b.at + end);
    }
    void forbid(size_t i, uint64_t first, uint64_t end) const { poison(bindings_[i].at + first, bindings_[i].at + end); }
    template <class T> T* get(size_t i) const { return reinterpret_cast<T*>(bindings_[i].at); }

private:
    const std::vector<Binding>& bindings_;
};

// Gives each block its own part of an array, with gaps between them that no one may touch. A block that writes past
// its part would overwrite records of the next one, which is not certain to change a page.
template <class T>
class Apart {
public:
    static constexpr size_t kGap = 64 / sizeof(T);

    // Returns where `count` entries are that replace those from `first` on.
    ma_u32 add(uint64_t first, uint64_t count) {
        size_ += kGap;
        parts_.push_back({first, size_, count});
        size_ += (count + 7) & ~uint64_t(7);
        return ma_u32(parts_.back().at);
    }
    // Makes the memory, whose contents a kernel must not rely on.
    T* open(metal_on_cpu::Random& random) {
        memory_ = std::make_unique<uint32_t[]>((size_ + kGap) * (sizeof(T) / 4));
        const size_t words = (size_ + kGap) * (sizeof(T) / 4);
        for (size_t i = 0; i < words; ++i) memory_[i] = random.below(UINT32_MAX);
        T* const at = reinterpret_cast<T*>(memory_.get());
        gaps_ = {memory_.get(), memory_.get() + words};
        poison(at, at + size_ + kGap);
        for (const Part& p : parts_) unpoison(at + p.at, at + p.at + p.count);
        return at;
    }
    // Moves what the blocks have written to its place in the array.
    void close(T* array) {
        T* const at = reinterpret_cast<T*>(memory_.get());
        unpoison(at, at + size_ + kGap);
        std::sort(parts_.begin(), parts_.end(), [](const Part& a, const Part& b) { return a.first < b.first; });
        for (size_t i = 1; i < parts_.size(); ++i)
            if (parts_[i - 1].first + parts_[i - 1].count > parts_[i].first) metal_on_cpu::fail("two blocks have the same records");
        for (const Part& p : parts_) {
            std::memcpy(reinterpret_cast<uint8_t*>(array + p.first), at + p.at, p.count * sizeof(T));
            std::memcpy(gaps_.data() + p.at * (sizeof(T) / 4), at + p.at, p.count * sizeof(T));
        }
        if (std::memcmp(gaps_.data(), at, gaps_.size() * 4)) metal_on_cpu::fail("a block has written outside of its records");
    }

private:
    struct Part { uint64_t first, at, count; };
    std::vector<Part> parts_;
    std::unique_ptr<uint32_t[]> memory_;
    std::vector<uint32_t> gaps_;  // the contents at the start
    uint64_t size_ = 0;
};

// Gives each block its own copy of what it may read of a buffer, with gaps around it. In the buffer the blocks follow one
// another, so that a load that goes too far would mostly end in the next one.
class Inputs {
public:
    static constexpr size_t kGap = 2048;

    Inputs(const Access& access, size_t binding) : access_(access), binding_(binding) {}
    ~Inputs() { if (memory_) unpoison(memory_.get(), memory_.get() + words()); }
    Inputs(const Inputs&) = delete;
    Inputs& operator=(const Inputs&) = delete;

    // Returns where byte `at` of the binding is in the copy, which has the bytes from `at - before` to `end`. Words stay
    // aligned. The first one begins at a multiple of 8, because the sanitizer cannot guard less than that in front.
    uint64_t add(uint64_t at, uint64_t before, uint64_t end) {
        if (before > at) metal_on_cpu::fail("a block may read %llu bytes before binding %zu", static_cast<unsigned long long>(before - at), binding_ + 1);
        const uint64_t first = at - before;
        access_.allow(binding_, first, end);
        size_ = ((size_ + kGap) & ~uint64_t(15)) + first % 4;
        parts_.push_back({first, size_, end - first});
        size_ += end - first;
        return parts_.back().at + before;
    }
    template <class T> const T* open() {
        memory_ = std::make_unique<uint32_t[]>(words());
        uint8_t* const to = reinterpret_cast<uint8_t*>(memory_.get());
        std::memset(to, 0xa5, words() * 4);
        for (const Part& p : parts_) std::memcpy(to + p.at, access_.get<uint8_t>(binding_) + p.first, p.count);
        poison(to, to + words() * 4);
        for (const Part& p : parts_) unpoison(to + (p.at & ~uint64_t(7)), to + p.at + p.count);
        return reinterpret_cast<const T*>(to);
    }

private:
    struct Part { uint64_t first, at, count; };
    size_t words() const { return (size_ + kGap) / 4; }

    const Access& access_;
    const size_t binding_;
    std::vector<Part> parts_;
    std::unique_ptr<uint32_t[]> memory_;
    uint64_t size_ = 0;
};

// ---- Threadgroups

constexpr uint32_t kSimds = MA_GPU_SIMD_GROUPS;
constexpr uint32_t kMostAlive = metal_on_cpu::kMostSimds / kSimds;  // threadgroups that run at the same time

WindowMemory (*window_memory[kMostAlive])[SIMDS];

// Runs body(group, simd, lane) for all threads. `first` and `next` say how much work they have.
void run(uint64_t groups, metal_on_cpu::Random& random, const std::function<void(uint32_t, uint32_t, uint32_t)>& body,
         const std::function<Work(uint32_t group)>& first, const std::function<Work(uint32_t number)>& next = {}) {
    std::vector<uint32_t> order(groups);
    std::iota(order.begin(), order.end(), 0u);
    for (uint32_t i = 0; i < groups; ++i) std::swap(order[i], order[random.below(i + 1)]);
    for (size_t at = 0; at < order.size();) {
        const uint32_t alive = std::min(1 + random.below(kMostAlive), uint32_t(order.size() - at));
        const uint32_t* const group = order.data() + at;
        const metal_on_cpu::Machine::Job job = {
            [&](uint32_t simd, uint32_t lane) { body(group[simd / kSimds], simd % kSimds, lane); },
            [&](uint32_t simd, uint32_t) { return first(group[simd / kSimds]); }, next};
        machine.run(job, alive * kSimds, random.below(UINT32_MAX));
        at += alive;
    }
}

Totals all;

// Entries that stage 1 writes for a block. The list of long sequences begins at a multiple of four. The place behind the
// last of them is written too, unless it stands for a sequence that there is not.
uint64_t records_of(const MAZstdBlock& b) {
    return ((b.sequences + 3) & ~3u) + std::min(b.sequences, ma_zstd_long_limit(b.sequences) + 1);
}

void run_sequences(const MAZstdSequencesParams& p, const Access& access, uint64_t groups, metal_on_cpu::Random& random) {
    const uint32_t per_group = p.shape >> 16, simds = p.shape & 0xffff;
    if (!per_group || !simds || simds > kSimds || per_group > simds * 32) metal_on_cpu::fail("%u blocks for %u SIMD groups", per_group, simds);
    if (groups * per_group < p.blocks) metal_on_cpu::fail("no threads for %u blocks", p.blocks);
    access.allow(3, 0, p.blocks * sizeof(uint32_t));
    const uint32_t* const active = access.get<uint32_t>(3);
    const uint32_t blocks = *std::max_element(active, active + p.blocks) + 1;
    access.allow(2, 0, blocks * sizeof(MAZstdBlock));
    // A copy of the blocks, whose records are somewhere else.
    const MAZstdBlock* const described = access.get<MAZstdBlock>(2);
    std::vector<MAZstdBlock> moved(described, described + blocks);
    Apart<uint32_t> records;
    Inputs streams(access, 0);
    uint32_t pages = 0;
    for (uint32_t i = 0; i < p.blocks; ++i) {
        MAZstdBlock& b = moved[active[i]];
        b.records = records.add(b.records, records_of(b));
        pages = std::max(pages, b.page + 1);
        if (!b.stream_bytes || !b.sequences) metal_on_cpu::fail("a block without sequences or bits");
        // The kernel loads whole words, which may begin up to 23 bytes before the stream and end up to 7 bytes behind it.
        b.stream = uint32_t(streams.add(b.stream, 23, uint64_t(b.stream) + b.stream_bytes + 7));
        all.sequences += b.sequences;
    }
    const auto tables = [&](const MAZstdBlock& b, auto function) {
        const uint32_t starts[3] = {0, b.more_tables & 0xffff, b.more_tables >> 16};
        for (int kind = 0; kind < 3; ++kind) {
            const uint64_t start = b.tables + starts[kind];
            function(2 * start, 2 * (start + (1u << (b.logs >> (8 * kind) & 255))));
        }
    };
    all.blocks += p.blocks;
    access.allow(5, 0, pages);
    const uint8_t* const input = streams.open<uint8_t>();
    uint32_t* const written = records.open(random);
    uint8_t* const state = access.get<uint8_t>(5);
    run(groups, random,
        [&](uint32_t group, uint32_t simd, uint32_t lane) {
            // Lanes do not wait for each other in this kernel, so no other one runs until this one is through.
            const uint64_t slot = uint64_t(group) * per_group + lane * simds + simd;
            const MAZstdBlock* const own = simd < simds && lane * simds + simd < per_group && slot < p.blocks ? &moved[active[slot]] : nullptr;
            if (own) tables(*own, [&](uint64_t first, uint64_t end) { access.allow(1, first, end); });
            ma_zstd_sequences(p, input, access.get<uint16_t>(1), moved.data(), active, written, state, group, simd, lane);
            if (own) tables(*own, [&](uint64_t first, uint64_t end) { access.forbid(1, first, end); });
        },
        [&](uint32_t group) {
            Work work;
            for (uint32_t i = group * per_group; i < std::min((group + 1) * per_group, p.blocks); ++i)
                work.sequences = std::max<uint64_t>(work.sequences, moved[active[i]].sequences);
            return work;
        });
    all.refused_blocks += uint64_t(std::count_if(state, state + pages, [](uint8_t s) { return s != 0; }));
    // The records go to where stage 2 looks for them.
    for (uint32_t i = 0; i < p.blocks; ++i) {
        const MAZstdBlock& b = described[active[i]];
        access.allow(4, 4 * uint64_t(b.records), 4 * (b.records + records_of(b)));
    }
    records.close(access.get<uint32_t>(4));
}

void run_pages(const MAZstdPagesParams& p, const Access& access, uint64_t groups, metal_on_cpu::Random& random) {
    if (!groups) metal_on_cpu::fail("no threads for %u pages", p.pages);
    access.allow(3, 0, p.pages * sizeof(MAZstdPage));
    const MAZstdPage* const pages = access.get<MAZstdPage>(3);
    uint32_t blocks = 0;
    for (uint32_t i = 0; i < p.pages; ++i) blocks = std::max(blocks, pages[i].first_block + pages[i].blocks);
    access.allow(1, 0, blocks * sizeof(MAZstdBlock));
    const MAZstdBlock* const described = access.get<MAZstdBlock>(1);
    std::vector<MAZstdBlock> moved(described, described + blocks);
    Inputs literals(access, 0), records(access, 2);
    for (uint32_t i = 0; i < p.pages; ++i)
        for (uint32_t k = pages[i].first_block; k < pages[i].first_block + pages[i].blocks; ++k) {
            MAZstdBlock& b = moved[k];
            // The kernel loads three words, beginning with the one of the first literal that it needs, or of a byte up to 7
            // before that. If all literals are the same byte, it is stored 16 times.
            b.literals = uint32_t(literals.add(b.literals, 10, uint64_t(b.literals) + (b.literal_mask ? std::max(b.literal_count, 1u) + 11 : 16)));
            // It loads 128 records at once, also behind the piece that stands for the remaining literals, and an entry of
            // the second list for each of them. That may be the one behind the last, of which there are less than the limit.
            const uint32_t longs = std::min(b.sequences + 1, ma_zstd_long_limit(b.sequences));
            const uint64_t count = std::max(b.sequences + 1 + 128, ((b.sequences + 3) & ~3u) + longs);
            b.records = uint32_t(records.add(4 * uint64_t(b.records), 0, 4 * (b.records + count)) / 4);
        }
    const uint8_t* const input = literals.open<uint8_t>();
    const uint32_t* const all_records = records.open<uint32_t>();
    access.allow(4, 0, p.pages);
    access.allow(5, 0, p.strip ? 8 * uint64_t(p.pages) : 0);
    access.allow(6, 0, 4);
    uint8_t* const state = access.get<uint8_t>(4);
    // Stage 2 reads an entry of the second list for each long sequence, so stage 1 must refuse blocks with too many.
    for (uint32_t i = 0; i < p.pages; ++i)
        for (uint32_t k = pages[i].first_block; !state[i] && k < pages[i].first_block + pages[i].blocks; ++k) {
            const uint32_t* const first = all_records + moved[k].records;
            const auto longs = std::count_if(first, first + described[k].sequences,
                                             [](uint32_t r) { return (r >> 20 & 63) >= 16 || r >> 26 >= 32; });
            if (uint64_t(longs) >= ma_zstd_long_limit(described[k].sequences))
                metal_on_cpu::fail("%llu long sequences", static_cast<unsigned long long>(longs));
        }
    const auto refused = [&] { return uint64_t(std::count_if(state, state + p.pages, [](uint8_t s) { return s != 0; })); };
    const uint64_t before = refused();
    std::unique_ptr<uint8_t[]> memory[kMostAlive];
    for (uint32_t i = 0; i < kMostAlive; ++i) {
        // Exactly what the kernel declares, with contents that it must not rely on.
        memory[i] = std::make_unique<uint8_t[]>(sizeof(WindowMemory[SIMDS]));
        window_memory[i] = reinterpret_cast<WindowMemory(*)[SIMDS]>(memory[i].get());
        const uint32_t kind = random.below(5);
        for (size_t k = 0; k < sizeof(WindowMemory[SIMDS]); ++k)
            memory[i][k] = kind == 0 ? 0 : kind == 1 ? 0xff : kind == 2 ? 1 : uint8_t(random.below(256));
    }
    run(groups, random,
        [&](uint32_t, uint32_t simd, uint32_t lane) {
            ma_zstd_pages(p, input, moved.data(), all_records, pages, state, access.get<ulong>(5),
                          access.get<atomic_uint>(6), simd, lane);
        },
        [&](uint32_t) { return Work{.pages = p.pages}; },
        [&](uint32_t number) {
            Work work;
            if (number >= p.pages) return work;
            const MAZstdPage& page = pages[number];
            work.blocks = page.blocks;
            work.bytes = page.bytes;
            for (uint32_t k = page.first_block; k < page.first_block + page.blocks; ++k)
                work.sequences = std::max<uint64_t>(work.sequences, described[k].sequences);
            return work;
        });
    all.pages += p.pages;
    all.refused_pages += refused() - before;
}

void run_text(const MATextParams& p, const Access& access, uint64_t groups, metal_on_cpu::Random& random) {
    if (!p.per_group || p.per_group > MA_GPU_THREADS || groups * p.per_group < p.blocks) metal_on_cpu::fail("no threads for %u blocks", p.blocks);
    access.allow(1, 0, p.blocks * sizeof(MATextBlock));
    const MATextBlock* const described = access.get<MATextBlock>(1);
    std::vector<MATextBlock> moved(described, described + p.blocks);
    Apart<uint4> records;
    Apart<MATextLong> longs;
    Inputs inputs(access, 0);
    for (MATextBlock& b : moved) {
        if (!b.sequences) continue;
        b.records = records.add(b.records, (b.sequences + 3) / 4);
        b.longs = longs.add(b.longs, b.max_longs);
        // The kernel loads three words of the bits, which begin behind the first byte. Where the bits run out, the words may
        // begin up to 23 bytes before them. Of the three tables' descriptions, with at most 80 bytes each, it loads two
        // words. These may be those of an earlier block.
        const uint64_t start = uint64_t(b.start), back = *std::max_element(b.back, b.back + 3);
        b.start = inputs.add(start, std::max<uint64_t>(back + 2, 22), start + std::max<uint64_t>(b.size + 3, 1 + 3 * 80 + 8));
        all.sequences += b.sequences;
        ++all.text_blocks;
    }
    const uint8_t* const input = inputs.open<uint8_t>();
    constexpr uint64_t kTables = MA_TEXT_TABLE_ENTRIES * sizeof(uint16_t);  // of a block
    access.allow(2, 0, p.blocks * kTables);
    access.forbid(2, 0, p.blocks * kTables);
    access.allow(5, 0, 4 * uint64_t(p.blocks));
    uint4* const written = records.open(random);
    MATextLong* const written_longs = longs.open(random);
    uint32_t* const results = access.get<uint32_t>(5);
    run(groups, random,
        [&](uint32_t group, uint32_t simd, uint32_t lane) {
            // No other lane runs here either until this one is through. On a GPU they do, so a block must leave the tables of
            // the others alone.
            const uint64_t block = uint64_t(group) * p.per_group + lane * kSimds + simd;
            if (block < p.blocks) access.allow(2, block * kTables, (block + 1) * kTables);
            ma_zstd_text_sequences(p, input, moved.data(), access.get<uint16_t>(2), written, written_longs, results, group, simd, lane);
            if (block < p.blocks) access.forbid(2, block * kTables, (block + 1) * kTables);
        },
        [&](uint32_t group) {
            Work work;
            for (uint32_t i = group * p.per_group; i < std::min((group + 1) * p.per_group, p.blocks); ++i)
                work.sequences = std::max<uint64_t>(work.sequences, moved[i].sequences);
            return work;
        });
    for (uint32_t i = 0; i < p.blocks; ++i) {
        const MATextBlock& b = described[i];
        if (!b.sequences) continue;
        all.refused_text_blocks += !results[i];
        // The host reads as many as the result says.
        if (results[i] > b.max_longs + 1) metal_on_cpu::fail("%u long sequences in a list for %u", results[i] - 1, b.max_longs);
        access.allow(3, sizeof(uint4) * b.records, sizeof(uint4) * (uint64_t(b.records) + (b.sequences + 3) / 4));
        access.allow(4, sizeof(MATextLong) * b.longs, sizeof(MATextLong) * (uint64_t(b.longs) + b.max_longs));
    }
    records.close(access.get<uint4>(3));
    longs.close(access.get<MATextLong>(4));
}
} // namespace

void name_subject(const char* name) { std::snprintf(metal_on_cpu::subject, sizeof(metal_on_cpu::subject), "%s", name); }
const Totals& totals() {
    all.meetings = machine.meetings;
    return all;
}

void dispatch(std::string_view kernel, const void* params, const std::vector<Binding>& bindings, uint64_t groups, uint64_t seed) {
    metal_on_cpu::bounds = kBounds;
    metal_on_cpu::Random random(seed);
    const Access access(bindings);
    const auto expect = [&](size_t count) {
        if (bindings.size() != count) metal_on_cpu::fail("%zu buffers instead of %zu", bindings.size(), count);
    };
    if (kernel == "ma_zstd_sequences") {
        expect(6);
        run_sequences(*static_cast<const MAZstdSequencesParams*>(params), access, groups, random);
    } else if (kernel == "ma_zstd_pages") {
        expect(7);
        run_pages(*static_cast<const MAZstdPagesParams*>(params), access, groups, random);
    } else if (kernel == "ma_zstd_text_sequences") {
        expect(6);
        run_text(*static_cast<const MATextParams*>(params), access, groups, random);
    } else {
        metal_on_cpu::fail("unknown kernel %.*s", int(kernel.size()), kernel.data());
    }
}

bool every_loop_ran() {
    const auto& loops = metal_on_cpu::Loop::all();
    for (const Bound& b : kBounds) {
        const auto same = [&](const auto* loop) { return loop->most && !std::strcmp(loop->head, b.head) && !std::strcmp(loop->function, b.function); };
        if (std::any_of(loops.begin(), loops.end(), same)) continue;
        std::fprintf(stderr, "the loop (%s) in %s never ran\n", b.head, b.function);
        return false;
    }
    return true;
}
void print_loops() {
    auto loops = metal_on_cpu::Loop::all();
    std::sort(loops.begin(), loops.end(), [](const auto* a, const auto* b) {
        return std::pair(std::string_view(a->function), a->line) < std::pair(std::string_view(b->function), b->line);
    });
    for (const auto* loop : loops)
        std::printf("%-24s line %3u: %6llu rounds of (%s)\n", loop->function, loop->line, static_cast<unsigned long long>(loop->most), loop->head);
    for (const auto& shift : metal_on_cpu::long_shifts)
        std::printf("line %u shifts 64 bits by up to %u, %llu times\n", shift.line, shift.largest, static_cast<unsigned long long>(shift.times));
}
} // namespace zstd_on_cpu

kernels::WindowMemory (*kernels::memory())[kernels::SIMDS] {
    return zstd_on_cpu::window_memory[metal_on_cpu::machine.current().simd / MA_GPU_SIMD_GROUPS];
}
