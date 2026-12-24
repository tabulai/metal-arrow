// Dictionary indices of Parquet data pages: src/parquet/dict_indices.hpp against a plain decoder
// that reads one bit at a time.
//
// Inputs end right before an unreadable page, after the padding that the header asks for, and outputs
// end right before one, too. So any access outside of what is allowed ends the test.

#include "../../src/parquet/dict_indices.hpp"

#include <sys/mman.h>
#include <unistd.h>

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

// Memory that ends right before an unreadable page.
class Guarded {
public:
    explicit Guarded(size_t capacity) : page_(size_t(getpagesize())), bytes_((capacity / page_ + 1) * page_) {
        base_ = static_cast<uint8_t*>(mmap(nullptr, bytes_ + page_, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0));
        CHECK(base_ != MAP_FAILED);
        CHECK(mprotect(base_ + bytes_, page_, PROT_NONE) == 0);
    }
    ~Guarded() { munmap(base_, bytes_ + page_); }
    Guarded(const Guarded&) = delete;
    Guarded& operator=(const Guarded&) = delete;
    uint8_t* last(size_t bytes) { CHECK(bytes <= bytes_); return base_ + bytes_ - bytes; }

private:
    size_t page_, bytes_;
    uint8_t* base_;
};

void put_header(Bytes& out, uint32_t header) {
    for (; header >= 128; header >>= 7) out.push_back(uint8_t(header | 128));
    out.push_back(uint8_t(header));
}
// `indices` has a multiple of eight entries.
void put_packed(Bytes& out, unsigned width, const std::vector<uint32_t>& indices) {
    put_header(out, uint32_t(indices.size() / 8) << 1 | 1);
    const size_t start = out.size();
    out.resize(start + indices.size() / 8 * width);
    for (size_t i = 0; i < indices.size(); ++i)
        for (unsigned b = 0; b < width; ++b)
            if (indices[i] >> b & 1) out[start + (i * width + b) / 8] |= uint8_t(1u << ((i * width + b) % 8));
}
void put_repeated(Bytes& out, unsigned width, uint32_t index, uint32_t count) {
    put_header(out, count << 1);
    for (unsigned b = 0; b < width; b += 8) out.push_back(uint8_t(index >> b));
}

// What the format says, one bit at a time: the indices, or nothing if the data is damaged.
std::optional<std::vector<uint32_t>> decode(unsigned width, const Bytes& data, uint32_t size, int64_t rows) {
    std::vector<uint32_t> out;
    if (!size) return {};
    if (!width) return std::vector<uint32_t>(size_t(rows), 0u);
    size_t at = 0;
    while (int64_t(out.size()) < rows) {
        uint64_t header = 0;
        for (unsigned shift = 0;; shift += 7) {
            if (at == data.size() || shift > 28) return {};
            const uint8_t byte = data[at++];
            header |= uint64_t(byte & 127) << shift;
            if (!(byte & 128)) break;
        }
        if (header > UINT32_MAX) return {};
        const uint64_t count = header >> 1, left = uint64_t(rows) - out.size();
        if (!count) return {};
        if (header & 1) {
            if (count * width > data.size() - at) return {};
            if (count * 8 > left && at + count * width != data.size()) return {};
            for (uint64_t i = 0; i < std::min(count * 8, left); ++i) {
                uint32_t index = 0;
                for (unsigned b = 0; b < width; ++b)
                    index |= uint32_t(data[at + (i * width + b) / 8] >> ((i * width + b) % 8) & 1) << b;
                if (index >= size) return {};
                out.push_back(index);
            }
            at += count * width;
        } else {
            const size_t bytes = (width + 7) / 8;
            if (count > left || bytes > data.size() - at) return {};
            uint32_t index = 0;
            for (size_t b = 0; b < bytes; ++b) index |= uint32_t(data[at + b]) << (8 * b);
            at += bytes;
            if (index >= size) return {};
            out.insert(out.end(), size_t(count), index);
        }
    }
    if (at != data.size()) return {};
    return out;
}

template<class Out> Out value_of(uint32_t index) { return Out(index * 0x9E3779B1u >> 7) ^ Out(index); }

// Puts indices right before an unreadable page.
IndexRuns place(unsigned width, const Bytes& data) {
    static Guarded input(1 << 20);
    uint8_t* const at = input.last(data.size() + kIndexPadding);
    std::copy(data.begin(), data.end(), at);
    std::fill_n(at + data.size(), kIndexPadding, uint8_t(0xEE));
    return {at, at + data.size(), width};
}

// Compares map_indices() and map_each() with decode() for the rows of a page from `first` to `end`, and returns whether
// they accepted the data. Without the last rows of the page, nobody looks at what follows.
template<class Out>
bool compare(unsigned width, const Bytes& data, uint32_t size, int64_t rows, int64_t first, int64_t end) {
    static Guarded output(sizeof(Out) << 17), table_memory(sizeof(Out) << 16);
    const size_t entries = size_t(1) << std::min(width, 16u), count = size_t(end - first);
    Out* const table = reinterpret_cast<Out*>(table_memory.last(entries * sizeof(Out)));
    for (size_t i = 0; i < entries; ++i) table[i] = value_of<Out>(uint32_t(i));
    constexpr size_t kFront = 8;  // entries before the output, which must keep their value
    Out* const front = reinterpret_cast<Out*>(output.last((count + kFront) * sizeof(Out)));
    std::fill_n(front, kFront + count, Out(0x5A));

    const auto expected = decode(width, data, size, rows);
    IndexRuns indices = place(width, data);
    indices.to_end = end == rows;
    const bool there = skip_indices(indices, first);
    bool ok = false;
    const auto check = [&](bool accepted) {
        CHECK(accepted == expected.has_value() || (!expected && count < size_t(rows)));
        for (size_t i = 0; i < kFront; ++i) CHECK(front[i] == Out(0x5A));
        for (size_t i = 0; expected && i < count; ++i)
            CHECK(front[kFront + i] == value_of<Out>((*expected)[size_t(first) + i]));
        ok = accepted;
    };
    if (width <= kMaxTableWidth) check(there && map_indices(indices, table, size, front + kFront, end - first));
    else CHECK(!map_indices(indices, table, size, front + kFront, end - first));
    std::fill_n(front, kFront + count, Out(0x5A));
    check(there && map_each(indices, size, front + kFront, end - first, value_of<Out>));
    return ok;
}
template<class Out> bool compare(unsigned width, const Bytes& data, uint32_t size, int64_t rows) {
    return compare<Out>(width, data, size, rows, 0, rows);
}
bool compare_all(unsigned width, const Bytes& data, uint32_t size, int64_t rows) {
    const bool ok = compare<uint8_t>(width, data, size, rows);
    CHECK(compare<int8_t>(width, data, size, rows) == ok);
    CHECK(compare<uint16_t>(width, data, size, rows) == ok);
    CHECK(compare<int32_t>(width, data, size, rows) == ok);
    CHECK(compare<int64_t>(width, data, size, rows) == ok);
    return ok;
}

// Random runs of both kinds with indices below `size`. The last one may be padded to eight.
Bytes random_page(Random& random, unsigned width, uint32_t size, int64_t rows, uint32_t max_groups) {
    Bytes out;
    for (int64_t left = rows; left > 0;) {
        if (below(random, 3) == 0) {
            const auto count = uint32_t(1 + below(random, uint32_t(std::min<int64_t>(left, 300))));
            put_repeated(out, width, below(random, size), count);
            left -= count;
        } else {
            const uint32_t groups = std::min(1 + below(random, max_groups), uint32_t((left + 7) / 8));
            if (groups * 8 > left && below(random, 2)) {  // whole groups only, for once
                const auto count = uint32_t(left % 8);
                put_repeated(out, width, below(random, size), count);
                left -= count;
                continue;
            }
            std::vector<uint32_t> indices(groups * 8);
            for (auto& index : indices) index = below(random, size);
            put_packed(out, width, indices);
            left -= groups * 8;
        }
    }
    return out;
}

void every_width_and_run_layout() {
    Random random(1);
    for (unsigned width = 0; width <= 16; ++width) {
        for (int round = 0; round < 60; ++round) {
            const uint32_t all = 1u << width;
            const uint32_t size = round % 3 == 0 ? all : 1 + below(random, all);
            const int64_t rows = 1 + below(random, round % 2 ? 3000 : 40);
            const Bytes data = width ? random_page(random, width, size, rows, round % 5 ? 80 : 3) : Bytes{};
            CHECK(compare_all(width, data, size, rows));
        }
    }
    // What DuckDB and PyArrow write: packed runs of one length, the last one padded.
    for (const uint32_t groups : {63u, 32u})
        for (unsigned width = 1; width <= 16; ++width) {
            Bytes data;
            const int64_t rows = 20011;
            for (int64_t left = rows; left > 0; left -= groups * 8) {
                std::vector<uint32_t> indices(std::min<size_t>(groups, size_t(left + 7) / 8) * 8);
                for (auto& index : indices) index = below(random, 1u << width);
                put_packed(data, width, indices);
            }
            CHECK(compare_all(width, data, 1u << width, rows));
        }
}

// One index that the dictionary does not have, at every place in a page.
void unknown_index_is_refused() {
    for (unsigned width = 1; width <= 16; ++width) {
        const uint32_t size = (1u << width) - 1;  // so only the largest index is unknown
        constexpr int64_t rows = 53;
        for (int64_t bad = 0; bad < rows + 3; ++bad) {
            std::vector<uint32_t> indices(56, 0);
            indices[size_t(bad)] = size;
            Bytes data;
            put_packed(data, width, indices);
            CHECK(compare_all(width, data, size, rows) == (bad >= rows));  // the padding may hold anything
        }
        Bytes repeated;
        put_repeated(repeated, width, size, rows);
        CHECK(!compare_all(width, repeated, size, rows));
    }
}

void damaged_pages_are_refused() {
    Random random(2);
    for (unsigned width = 1; width <= 16; ++width) {
        const uint32_t size = 1u << width;
        const int64_t rows = 200 + width;
        const Bytes good = random_page(random, width, size, rows, 6);
        CHECK(compare_all(width, good, size, rows));
        for (size_t length = 0; length < good.size(); ++length)
            CHECK(!compare_all(width, Bytes(good.begin(), good.begin() + long(length)), size, rows));
        Bytes longer = good;
        longer.push_back(0);
        CHECK(!compare_all(width, longer, size, rows));
        CHECK(!compare_all(width, good, 0, rows));
    }
    CHECK(!compare_all(17, {3, 0, 0, 0}, 1, 1));
    CHECK(!compare_all(0, {}, 0, 5));
    // A dictionary may have more values than the indices of an early page can express.
    CHECK(compare_all(2, {3, 0b11'10'01'00, 0b00'01'10'11}, 200, 8));
    // A header beyond 32 bits, whose lower bits would describe the run that follows.
    CHECK(compare_all(8, {131, 128, 128, 128, 0, 1, 2, 3, 4, 5, 6, 7, 8}, 256, 8));
    CHECK(!compare_all(8, {131, 128, 128, 128, 16, 1, 2, 3, 4, 5, 6, 7, 8}, 256, 8));
    // A run with more groups than rows, and another run after it.
    CHECK(!compare_all(8, {5, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 2, 1}, 256, 8));
    // Runs without rows, and headers that do not end or do not fit in 32 bits.
    for (const Bytes& data : {Bytes{0, 0}, Bytes{1}, Bytes{128, 128, 128, 128, 128, 1}, Bytes{128, 128, 128, 128, 16, 0},
                              Bytes{255, 255, 255, 255, 15}, Bytes{254, 255, 255, 255, 15, 0}})
        CHECK(!compare_all(8, data, 256, 100));
}

// Rows that begin and end anywhere in the runs of a page, with indices of any width.
void parts_of_pages() {
    Random random(4);
    for (int round = 0; round < 6000; ++round) {
        const unsigned width = below(random, round % 4 ? 21 : 33);
        const uint32_t all = width < 32 ? (1u << width) - 1 : UINT32_MAX - 1;
        const uint32_t size = round % 3 ? 1 + below(random, std::max(all, 1u)) : std::max(all, 1u);
        const int64_t rows = 1 + below(random, round % 2 ? 2000 : 60);
        const Bytes data = width ? random_page(random, width, size, rows, round % 5 ? 20 : 3) : Bytes{};
        const int64_t first = below(random, uint32_t(rows)), end = first + 1 + below(random, uint32_t(rows - first));
        for (const auto& [from, to] : {std::pair(first, end), {int64_t(0), end}, {first, rows}}) {
            CHECK(compare<uint8_t>(width, data, size, rows, from, to));
            CHECK(compare<int64_t>(width, data, size, rows, from, to));
        }
    }
    // Damaged ones, too. Readers may accept them if the rows do not reach the damage.
    int accepted = 0;
    for (int round = 0; round < 20000; ++round) {
        const unsigned width = 1 + below(random, 20);
        const uint32_t size = 1 + below(random, 1u << width);
        const int64_t rows = 2 + below(random, 200);
        Bytes data = random_page(random, width, size, rows, 6);
        if (round % 2) data.resize(below(random, uint32_t(data.size())));
        else data[below(random, uint32_t(data.size()))] ^= uint8_t(1u << below(random, 8));
        const int64_t first = below(random, uint32_t(rows)), end = first + 1 + below(random, uint32_t(rows - first));
        accepted += compare<uint16_t>(width, data, size, rows, first, end);
    }
    CHECK(accepted > 1000 && accepted < 19000);
}

// Random bytes and damaged pages: both decoders have to agree on which ones to accept.
void random_bytes() {
    Random random(3);
    int accepted = 0;
    for (int round = 0; round < 60000; ++round) {
        const unsigned width = 1 + below(random, 16);
        const uint32_t size = below(random, 4) ? 1u << width : 1 + below(random, 1u << width);
        const int64_t rows = 1 + below(random, 90);
        Bytes data;
        if (round % 2) {
            data.resize(below(random, 60));
            for (auto& byte : data) byte = uint8_t(random());
            if (!data.empty()) data[0] &= 31;  // short runs fit more often
        } else {
            data = random_page(random, width, size, rows, 4);
            for (uint32_t changes = below(random, 3); changes; --changes)
                data[below(random, uint32_t(data.size()))] ^= uint8_t(1u << below(random, 8));
        }
        accepted += compare_all(width, data, size, rows);
    }
    CHECK(accepted > 5000 && accepted < 55000);
}
} // namespace

int main() {
    every_width_and_run_layout();
    unknown_index_is_refused();
    damaged_pages_are_refused();
    parts_of_pages();
    random_bytes();
    std::puts("dictionary indices: ok");
}
