#pragma once
// Finds the strings of a PLAIN page that contain one word and, after its end, another.
//
// The page is searched for the first word as a whole, which can happen piece by piece while it is being
// decoded. Then a walk over the lengths in front of the strings finds those where the second word may follow,
// and only they are looked at on their own. A common word turns up in many strings at random, so the loops
// note such places instead of branching on them. Only for Apple Silicon, like the Metal plans that use it.

#include "fast_parquet.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

namespace ma::parquet_scan::fast {

// Finds a word by comparing two of its letters at 64 places at a time. For speed that is only the lower half of
// each, so what it finds may be other letters until matches() says that it is the word. The text needs 64
// readable bytes after its end.
class WordFilter {
public:
    explicit WordFilter(std::string_view word) : word_(word) {
        std::memcpy(&head_, word.data(), std::min<size_t>(word.size(), 8));
        if (word.size() < 8) mask_ = (uint64_t(1) << (8 * word.size())) - 1;
        choose(0, word.size() > 1 ? 1 : 0);
    }

    std::string_view word() const noexcept { return word_; }
    size_t size() const noexcept { return word_.size(); }

    // Chooses the two letters that leave the fewest places in the first bytes of a text.
    void tune(const uint8_t* text, size_t size) noexcept {
        const size_t letters = std::min<size_t>(word_.size(), 8);
        uint32_t places[8][8] = {};
        for (size_t at = 0; at + 64 <= std::min(size, kSample); at += 64) {
            uint64_t equal[8];
            for (size_t i = 0; i < letters; ++i) equal[i] = WordFilter(word_, i, i).candidates(text + at);
            for (size_t j = 1; j < letters; ++j)
                for (size_t i = 0; i < j; ++i) places[i][j] += uint32_t(__builtin_popcountll(equal[i] & equal[j]));
        }
        for (size_t j = 1; j < letters; ++j)
            for (size_t i = 0; i < j; ++i)
                if (places[i][j] < places[a_][b_]) choose(i, j);
    }

    // Whether the word may start in the 64 places from `text` on.
    bool any(const uint8_t* text) const noexcept {
        const uint8x16_t all = vorrq_u8(vorrq_u8(both(text), both(text + 16)), vorrq_u8(both(text + 32), both(text + 48)));
        return vgetq_lane_u64(vreinterpretq_u64_u8(vpmaxq_u8(all, all)), 0) != 0;
    }
    // Bit i is set if the word may start at text + i.
    uint64_t candidates(const uint8_t* text) const noexcept {
        return detail::simd::pack_mask64_u8(both(text), both(text + 16), both(text + 32), both(text + 48));
    }
    bool matches(const uint8_t* text) const noexcept {
        return ((load_u64(text) ^ head_) & mask_) == 0 &&
               (word_.size() <= 8 || !std::memcmp(text + 8, word_.data() + 8, word_.size() - 8));
    }

    // The first place in [from, end) that has the whole word, or SIZE_MAX. An empty word is everywhere.
    size_t find(const uint8_t* text, size_t from, size_t end) const noexcept {
        if (!size()) return from;
        for (; from + size() <= end; from += 64)
            for (uint64_t places = candidates(text + from); places; places &= places - 1) {
                const size_t at = from + size_t(__builtin_ctzll(places));
                if (at + size() > end) break;
                if (matches(text + at)) return at;
            }
        return SIZE_MAX;
    }

private:
    static constexpr size_t kSample = 16 << 10;

    WordFilter(std::string_view word, size_t a, size_t b) noexcept : word_(word) { choose(a, b); }

    void choose(size_t a, size_t b) noexcept {
        a_ = a;
        b_ = b;
        auto half = [&](size_t i) { return i < size() ? uint8_t(word_[i]) & 15 : 0; };
        halves_ = vdupq_n_u8(uint8_t(half(a) | half(b) << 4));
    }
    // Which of the 16 places from `text` on have both letters.
    uint8x16_t both(const uint8_t* text) const noexcept {
        return vceqq_u8(vsliq_n_u8(vld1q_u8(text + a_), vld1q_u8(text + b_), 4), halves_);
    }

    std::string_view word_;
    size_t a_ = 0, b_ = 0;                     // where the two letters are in the word
    uint8x16_t halves_;                        // of both, the second one above the first
    uint64_t head_ = 0, mask_ = ~uint64_t(0);  // the first eight bytes of the word, and which of them it has
};

class OrderedWords {
public:
    static constexpr size_t kPad = 64;  // readable bytes after the text

    // An empty word is in every string. The words must stay where they are.
    OrderedWords(std::string_view first, std::string_view second)
        : first_(first.empty() ? second : first), second_(first.empty() ? first : second),
          longest_(uint32_t(std::min<size_t>(63 + first.size() + second.size(), UINT32_MAX))) {}

    // Whether one string has both words, for strings that are not in a page.
    bool in(std::string_view text) const noexcept {
        const size_t at = text.find(first_.word());
        return at != std::string_view::npos && text.find(second_.word(), at + first_.size()) != std::string_view::npos;
    }

    // Begins a page under 4 GB whose strings start at `begin`. Sets found[i] to 1 for the strings that have both
    // words and to 0 for the others.
    void start(size_t begin, int64_t rows, uint8_t* found) {
        searched_ = walked_ = begin;
        row_ = used_ = 0;
        rows_ = uint64_t(rows);
        found_ = found;
        std::memset(found, first_.size() ? 0 : 1, size_t(rows));  // without any word, all strings
    }

    // Looks at the strings that are complete in the first `size` bytes of the page. False if there are more
    // strings than rows.
    bool more(const uint8_t* text, size_t size) {
        if (size < walked_) return true;
        search(text, size);
        keep_followed(text, size);
        // Following the lengths takes one load after the other, so several walks run at once. All but the
        // first start at a guess, which is right if the walk before ends exactly there.
        std::array<size_t, kWalks> starts{walked_};
        for (size_t k = 1; k < kWalks; ++k) {
            starts[k] = guess(text, walked_ + (size - walked_) / kWalks * k, size);
            if (starts[k] == SIZE_MAX || starts[k] <= starts[k - 1]) return walk(text, std::array{walked_}, size);
        }
        return walk(text, starts, size) || walk(text, std::array{walked_}, size);
    }

    // Whether the strings fill a page of `size` bytes exactly.
    bool filled(size_t size) const noexcept { return walked_ == size && row_ == rows_; }

private:
    static constexpr size_t kChunks = 512, kWalks = 4;

    struct Walk {
        size_t at;
        const uint32_t* place;  // the first one that lies in a string not passed yet
    };

    // Notes where the first word is in the bytes that are new.
    void search(const uint8_t* text, size_t size) {
        if (!first_.size() || size < first_.size()) return;
        if (!tuned_) {
            first_.tune(text, size);
            if (second_.size()) second_.tune(text, size);
            tuned_ = true;
        }
        const WordFilter word = first_;  // nothing that the loops write can change a local copy
        for (const size_t stop = size - word.size() + 1; searched_ < stop;) {
            const size_t end = std::min(stop, searched_ + 64 * kChunks);
            std::array<uint32_t, kChunks> chunks;
            size_t count = 0;
            for (size_t at = searched_; at < end; at += 64) {
                chunks[count] = uint32_t(at);
                count += word.any(text + at);
            }
            for (size_t i = 0; i < count; ++i) {
                uint64_t places = word.candidates(text + chunks[i]);
                if (end - chunks[i] < 64) places &= (uint64_t(1) << (end - chunks[i])) - 1;
                if (used_ + 64 >= places_.size()) places_.resize(2 * places_.size() + 1024);
                uint32_t* out = places_.data() + used_;
                for (; places; places &= places - 1) {
                    *out = chunks[i] + uint32_t(__builtin_ctzll(places));
                    out += word.matches(text + *out);
                }
                used_ = size_t(out - places_.data());
            }
            searched_ = end;
        }
    }

    // Drops the places that the second word does not follow within 64 bytes. In a string of at most
    // `longest_` bytes it cannot come later. Places near the end of the text stay for the next time.
    void keep_followed(const uint8_t* text, size_t size) {
        if (places_.size() <= used_) places_.resize(used_ + 1);
        const WordFilter word = second_;
        uint32_t *const places = places_.data(), *kept = places;
        for (size_t i = 0; i < used_; ++i) {
            const size_t after = places[i] + first_.size();
            *kept = places[i];
            kept += after + 64 + word.size() > size || !word.size() || word.any(text + after);
        }
        *kept = UINT32_MAX;
        used_ = size_t(kept - places);
    }

    // A place after `from` where a string probably starts, or SIZE_MAX. It comes after several strings whose
    // lengths look right, because even if the first was none, the next ones are likely to be.
    static size_t guess(const uint8_t* text, size_t from, size_t size) noexcept {
        for (size_t at = from; at < from + 4096; ++at) {
            size_t end = at;
            int strings = 0;
            for (; strings < 8 && end + 4 <= size; ++strings) {
                const uint32_t length = load_u32(text + end);
                if (length > 65535) break;
                end += 4 + size_t(length);
            }
            if (strings == 8) return end <= size ? end : SIZE_MAX;
        }
        return SIZE_MAX;
    }

    // Passes one string, unless it ends after `size`. The loops keep their walks in registers, so nothing takes
    // the address of one.
    inline __attribute__((always_inline)) bool step(Walk& w, const uint8_t* text, size_t size, uint32_t longest,
                                                    uint32_t row, std::vector<uint32_t>& hits) const {
        const uint32_t length = load_u32(text + w.at);
        const size_t next = w.at + 4 + length;
        if (__builtin_expect((*w.place < next) | (length > longest), 0)) {
            if (next > size) return false;
            w.place = look(text, w.at + 4, next, w.place, row, hits);
        }
        w.at = next;
        return true;
    }

    // Checks the string in [at, end) on its own and returns the first place after it.
    __attribute__((noinline)) const uint32_t* look(const uint8_t* text, size_t at, size_t end, const uint32_t* place,
                                                   uint32_t row, std::vector<uint32_t>& hits) const {
        while (*place < at) ++place;
        // The places in long strings are not complete.
        const size_t first = end - at > longest_ ? first_.find(text, at, end) : *place;
        if (first < end && first_.size() <= end - first && second_.find(text, first + first_.size(), end) != SIZE_MAX)
            hits.push_back(row);
        while (*place < end) ++place;
        return place;
    }

    // Follows the lengths from each start up to the next one, and from the last as long as strings are complete.
    // Changes nothing and returns false if a start is wrong or there are too many strings.
    template <size_t N>
    bool walk(const uint8_t* text, const std::array<size_t, N>& starts, size_t size) {
        const uint32_t* const places = places_.data();
        std::array<Walk, N> walks;
        std::array<uint32_t, N> passed;
        for (size_t k = 0; k < N; ++k) {
            walks[k] = {starts[k], std::lower_bound(places, places + used_, starts[k])};
            hits_[k].clear();
        }
        const uint32_t longest = longest_;
        uint32_t row = 0;
        if constexpr (N == kWalks) {
            Walk a = walks[0], b = walks[1], c = walks[2], d = walks[3];
            const size_t a_stop = starts[1], b_stop = starts[2], c_stop = starts[3];
            // Strings that start before this place are complete, or so long that step() checks.
            const size_t d_stop = size - std::min<size_t>(size, 4 + size_t(longest));
            for (; (a.at < a_stop) & (b.at < b_stop) & (c.at < c_stop) & (d.at < d_stop); ++row) {
                if (!step(d, text, size, longest, row, hits_[3])) break;
                if (!step(a, text, size, longest, row, hits_[0]) || !step(b, text, size, longest, row, hits_[1]) ||
                    !step(c, text, size, longest, row, hits_[2])) return false;
            }
            walks = {a, b, c, d};
        }
        uint64_t total = 0;
        for (size_t k = 0; k + 1 < N; total += passed[k++]) {
            for (passed[k] = row; walks[k].at < starts[k + 1]; ++passed[k])
                if (!step(walks[k], text, size, longest, passed[k], hits_[k])) return false;
            if (walks[k].at != starts[k + 1]) return false;
        }
        Walk last = walks[N - 1];
        for (; last.at + 4 <= size && last.at + 4 + load_u32(text + last.at) <= size; ++row)
            step(last, text, size, longest, row, hits_[N - 1]);
        passed[N - 1] = row;
        total += row;
        if (row_ + total > rows_) return false;
        for (size_t k = 0; k < N; row_ += passed[k++])
            for (const uint32_t hit : hits_[k]) found_[row_ + hit] = 1;
        walked_ = last.at;
        used_ = size_t(std::copy(last.place, places + used_, places_.begin()) - places_.begin());
        return true;
    }

    WordFilter first_, second_;
    uint32_t longest_;
    bool tuned_ = false;
    // Of the current page.
    size_t searched_ = 0, walked_ = 0;  // the first word was searched and strings were passed up to here
    uint64_t row_ = 0, rows_ = 0;
    uint8_t* found_ = nullptr;
    std::vector<uint32_t> places_;      // of the first word from `walked_` on, in order
    size_t used_ = 0;                   // how many of them hold a place
    std::array<std::vector<uint32_t>, kWalks> hits_;
};

} // namespace ma::parquet_scan::fast
