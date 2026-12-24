// Row filters over decoded columns, src/parquet/row_filters.hpp, against row-by-row loops.

#include "../../src/parquet/row_filters.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

namespace {
using namespace ma::parquet_scan::fast;
using Random = std::mt19937;

bool bit(const std::vector<uint32_t>& bits, uint64_t i) { return bits[i / 32] >> (i % 32) & 1; }

void masks_and_values() {
    CHECK(mask_if(true) == 255 && mask_if(false) == 0);
    Random random(1);
    for (int64_t rows = 0; rows < 200; ++rows) {
        std::vector<uint8_t> mask(size_t(rows) + 1), other(mask.size()), out(mask.size(), 77);
        for (auto& m : mask) m = mask_if(random() % 2);
        for (auto& o : other) o = uint8_t(random() % 200);
        // The result says whether a wanted row, and only such a row, has the invalid value.
        for (const uint8_t invalid : {uint8_t(255), uint8_t(7)}) {
            bool expected = true;
            for (int64_t i = 0; i < rows; ++i) expected &= !(mask[size_t(i)] && other[size_t(i)] == invalid);
            CHECK(select_values(mask.data(), other.data(), rows, 3, invalid, out.data()) == expected);
            for (int64_t i = 0; i < rows; ++i) CHECK(out[size_t(i)] == (mask[size_t(i)] ? other[size_t(i)] : 3));
            CHECK(out[size_t(rows)] == 77);
        }
        std::vector<uint8_t> both = mask;
        keep_common(both.data(), other.data(), rows);
        for (int64_t i = 0; i < rows; ++i) CHECK(both[size_t(i)] == (mask[size_t(i)] & other[size_t(i)]));
        CHECK(both[size_t(rows)] == mask[size_t(rows)]);
    }
}

void rows_are_visited_in_order() {
    Random random(2);
    for (int64_t rows = 0; rows < 300; ++rows) {
        const uint32_t one_in = 1 + random() % 40;
        std::vector<uint8_t> bytes(size_t(rows) + 1, 1);  // the row after the last one is not visited
        std::vector<int64_t> expected, seen;
        for (int64_t i = 0; i < rows; ++i) {
            bytes[size_t(i)] = random() % one_in ? 0 : uint8_t(1 + random() % 255);
            if (bytes[size_t(i)]) expected.push_back(i);
        }
        CHECK(for_each_row(bytes.data(), rows, [&](int64_t i) { seen.push_back(i); return true; }));
        CHECK(seen == expected);
        // It stops when it is told to.
        for (size_t stop = 1; stop <= expected.size(); stop += 1 + random() % 7) {
            size_t calls = 0;
            CHECK(!for_each_row(bytes.data(), rows, [&](int64_t) { return ++calls < stop; }));
            CHECK(calls == stop);
        }
    }
}

// The rows of a table are cut into groups anywhere, and each group is marked by itself. Words with rows
// of a single group may hold anything before, all others have to be zero.
void marks_at_every_alignment() {
    Random random(3);
    for (int round = 0; round < 4000; ++round) {
        const uint64_t first = random() % 130;
        const int64_t rows = int64_t(random() % 400);
        std::vector<uint16_t> a(static_cast<size_t>(rows)), b(a.size());
        for (size_t i = 0; i < a.size(); ++i) {
            // Close values, so that equal ones are common, and also far apart ones above the sign bit.
            a[i] = uint16_t(random() % 4 ? 32766 + random() % 4 : random());
            b[i] = uint16_t(random() % 4 ? 32766 + random() % 4 : random());
        }
        const uint64_t end = first + uint64_t(rows);
        std::vector<uint32_t> bits(end / 32 + 2, 0), before;
        for (uint64_t i = 0; i < bits.size() * 32; ++i)  // the bits of other rows
            if ((i < first || i >= end) && random() % 2) bits[i / 32] |= 1u << (i % 32);
        if (first % 32 == 0)
            for (uint64_t word = first / 32; word < end / 32; ++word) bits[word] = uint32_t(random());
        before = bits;
        mark_less(a.data(), b.data(), rows, bits.data(), first);
        for (uint64_t i = 0; i < bits.size() * 32; ++i)
            CHECK(bit(bits, i) == (i < first || i >= end ? bit(before, i) : a[i - first] < b[i - first]));
    }
}

// Neighbouring groups that share words, marked by several threads at once.
void groups_share_words() {
    constexpr int64_t kRows = 1000003, kGroup = 1009;
    Random random(4);
    std::vector<uint16_t> a(kRows), b(kRows);
    for (size_t i = 0; i < a.size(); ++i) a[i] = uint16_t(random()), b[i] = uint16_t(random());
    std::vector<uint32_t> bits(kRows / 32 + 1, 0);
    std::atomic<int64_t> next{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t)
        threads.emplace_back([&] {
            for (int64_t at; (at = next.fetch_add(kGroup)) < kRows;)
                mark_less(&a[size_t(at)], &b[size_t(at)], std::min(kGroup, kRows - at), bits.data(), uint64_t(at));
        });
    for (auto& thread : threads) thread.join();
    for (uint64_t i = 0; i < kRows; ++i) CHECK(bit(bits, i) == (a[i] < b[i]));
}
} // namespace

int main() {
    masks_and_values();
    rows_are_visited_in_order();
    marks_at_every_alignment();
    groups_share_words();
    std::puts("row filters: ok");
}
