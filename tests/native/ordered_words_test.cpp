// Q13's search for two words in order, src/parquet/ordered_words.hpp, against the plain definition.

#include "../../src/parquet/ordered_words.hpp"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

namespace {
using ma::parquet_scan::fast::OrderedWords;
using Random = std::mt19937;
using Strings = std::vector<std::string>;

struct Words {
    std::string first, second;
};

// Whether the first word ends somewhere and the second one follows after that place.
bool in_order(std::string_view text, const Words& words) {
    for (size_t cut = 0; cut <= text.size(); ++cut)
        if (text.substr(0, cut).ends_with(words.first) && text.substr(cut).find(words.second) != text.npos) return true;
    return false;
}

std::string plain_page(const Strings& strings) {
    std::string out;
    for (const std::string& s : strings) {
        const uint32_t size = uint32_t(s.size());
        out.append(reinterpret_cast<const char*>(&size), 4).append(s);
    }
    return out;
}

// A page that is decoded piece by piece, as the search sees it. The bytes behind a piece hold something else
// until the next one comes: the words, which must not be found there. The memory ends where the search has to stop.
class GrowingPage {
public:
    GrowingPage(const std::string& page, const Words& words, size_t begin)
        : size_(begin + page.size()), bytes_(new uint8_t[size_ + OrderedWords::kPad]) {
        const std::string both = words.first + words.second + "#";
        for (size_t i = 0; i < size_ + OrderedWords::kPad; ++i) bytes_[i] = uint8_t(both[i % both.size()]);
        text_ = std::string(bytes_.get(), bytes_.get() + begin) + page;
    }
    const uint8_t* grow(size_t size) {
        std::memcpy(bytes_.get(), text_.data(), size);
        return bytes_.get();
    }
    size_t size() const { return size_; }

private:
    size_t size_;
    std::unique_ptr<uint8_t[]> bytes_;
    std::string text_;
};

// Searches a page in pieces of up to `piece` bytes and compares each string. The same search goes from page to page,
// also after a page that it did not see to the end.
void check(OrderedWords& search, const Words& words, const Strings& strings, size_t begin, size_t piece, Random& random) {
    GrowingPage page(plain_page(strings), words, begin);
    std::vector<uint8_t> found(strings.size() + 1, 77);
    if (const size_t part = random() % (2 * page.size() + 1); part >= begin && part < page.size()) {
        search.start(begin, int64_t(strings.size()), found.data());
        CHECK(search.more(GrowingPage(plain_page(strings), words, begin).grow(part), part));
    }
    search.start(begin, int64_t(strings.size()), found.data());
    for (size_t size = begin; size < page.size();) {
        size = std::min(page.size(), size + 1 + random() % piece);
        CHECK(search.more(page.grow(size), size));
    }
    CHECK(search.filled(page.size()) && found.back() == 77);
    for (size_t i = 0; i < strings.size(); ++i) {
        const bool expected = in_order(strings[i], words);
        if (found[i] != expected)
            std::fprintf(stderr, "'%s' and '%s' in string %zu of %zu bytes: %d, not %d\n", words.first.c_str(),
                         words.second.c_str(), i, strings[i].size(), found[i], expected);
        CHECK(found[i] == expected && search.in(strings[i]) == expected);
    }
}

// Letters of which several have the same lower half, by which the search looks for them first. The length of a
// string is in front of it, so 'a', 'q' and zero also turn up there.
std::string noise(size_t size, Random& random) {
    static constexpr char kLetters[] = {'a', 'q', 'A', 'Q', '1', 'b', 'r', ' ', '\0'};
    std::string out(size, ' ');
    for (char& c : out) c = kLetters[random() % sizeof(kLetters)];
    return out;
}

// Strings of noise and of the words, whole, cut and one after the other, so that many almost have both.
Strings make_strings(const Words& words, size_t count, size_t longest, Random& random) {
    Strings out(count);
    for (std::string& s : out) {
        const size_t size = random() % 4 ? random() % 130 : random() % (longest + 1);
        while (s.size() < size) {
            const std::string& word = random() % 2 ? words.first : words.second;
            const size_t skip = random() % 3 ? 0 : random() % (word.size() + 1);
            s += word.substr(skip, random() % 3 ? word.npos : random() % (word.size() + 1));
            if (random() % 2) s += noise(1 + random() % (random() % 4 ? 9 : 90), random);
        }
        if (random() % 3) s.resize(size);
    }
    return out;
}

const std::vector<Words>& all_words() {
    static const std::vector<Words> out{
        {"special", "requests"}, {"requests", "special"}, {"a", "q"},     {"q", "a"},       {"a", "a"},
        {"ab", "ba"},            {"aba", "ab"},           {"ab", "aba"},  {"aaaa", "aa"},   {"", "a"},
        {"ab", ""},              {"", ""},                {"\xc3\xa9", "e\xcc\x81"},        {"eightlet", "nineletts"},
        {"nineletts", "eightlet"}, {std::string(63, 'a') + "b", "a"},     {"b", std::string(70, 'a')},
        {std::string(200, 'a'), std::string(300, 'a')}};
    return out;
}

void random_pages() {
    Random random(1);
    for (const Words& words : all_words()) {
        OrderedWords search(words.first, words.second);
        for (int round = 0; round < 60; ++round) {
            const size_t count = random() % 3 ? random() % 40 : random() % 1500;
            const size_t longest = std::array<size_t, 4>{3, 130, 700, 5000}[random() % 4];
            const size_t piece = std::array<size_t, 4>{1 << 30, 40000, 3000, 70}[count > 100 ? random() % 3 : random() % 4];
            check(search, words, make_strings(words, count, longest, random), random() % 9, piece, random);
        }
    }
}

// Every distance between the words, and every distance from the end of the first word to the end of a piece.
void all_distances() {
    const Words words{"special", "requests"};
    OrderedWords search(words.first, words.second);
    Random random(2);
    for (size_t gap = 0; gap < 200; ++gap) {
        const std::string between(gap, '.');
        const Strings strings{words.first + between + words.second, words.first + between, words.second,
                              words.second + between + words.first, words.first + between + "request", "s"};
        check(search, words, strings, 0, 1 << 30, random);
        for (const size_t piece : {1, 8, 64, 100}) check(search, words, strings, 0, piece, random);
    }
}

// The walk over the lengths starts at several places of a large page at once. It guesses them, and strings that
// look like a series of others mislead it: a few such strings in some places, or empty ones, or very long strings.
void misleading_strings() {
    const Words words{"special", "requests"};
    OrderedWords search(words.first, words.second);
    Random random(3);
    const std::string nested = plain_page(Strings(40, "special requests"));
    for (int round = 0; round < 60; ++round) {
        Strings strings = make_strings(words, 2000, 60, random);
        for (std::string& s : strings) {
            if (random() % 12) continue;
            if (round % 3 == 0) s = nested.substr(random() % 30) + noise(random() % 9, random);
            else if (round % 3 == 1) s = std::string(random() % 400, '\0');
            else if (random() % 20 == 0) s = std::string(65530 + random() % 12, 'x') + s;
        }
        check(search, words, strings, 0, round % 2 ? 1 << 30 : 50000, random);
    }
}

// A page that holds more or fewer strings than it should, or ends within one.
void wrong_counts() {
    const Words words{"special", "requests"};
    OrderedWords search(words.first, words.second);
    Random random(4);
    for (const size_t count : {size_t(1), size_t(9), size_t(2000)}) {
        const std::string page = plain_page(make_strings(words, count, 100, random));
        GrowingPage memory(page, words, 0);
        const uint8_t* const text = memory.grow(page.size());
        std::vector<uint8_t> found(count + 2, 77);
        search.start(0, int64_t(count) - 1, found.data());
        CHECK(!search.more(text, page.size()) || !search.filled(page.size()));
        CHECK(found[count - 1] == 77);
        search.start(0, int64_t(count) + 1, found.data());
        CHECK(!search.more(text, page.size()) || !search.filled(page.size()));
        CHECK(found[count + 1] == 77);
        search.start(0, int64_t(count), found.data());
        CHECK(!search.more(text, page.size() - 1) || !search.filled(page.size() - 1));
    }
}

} // namespace

int main() {
    random_pages();
    all_distances();
    misleading_strings();
    wrong_counts();
    std::puts("ordered words passed");
}
