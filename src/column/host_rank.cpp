// Fused ingestion (ADR 0022): ranks computed from caller memory.
//
// Keys spanning few values are counted on the host: one pass for the extent,
// one for the counts and one that looks each row's rank up.
//
// Other keys are sorted by a prefix: the whole offset from the smallest key
// when that fits 32 bits, and its top 32 bits otherwise. Rows whose prefixes
// tie are then ordered by their whole keys. A sample of prefixes decides
// beforehand whether that is worth trying, and when too many rows tie the
// whole 64-bit offsets are sorted instead.
//
// Small inputs, and every input of a call that asked for the CPU, are sorted
// on the host: the rows are split into 256 buckets by the top bits of their
// prefixes, and each core sorts a bucket in its cache and writes its ranks.
// No step waits for a GPU, whose round trips cost a small input more than its
// sort.
//
// Larger inputs are sorted on the GPU, as 32-bit prefixes with 32-bit
// positions. The host settles the tied prefixes while the GPU is already
// inverting the sorted positions. A leading sentinel row makes every sorted
// place a rank, so the inverse permutation of a sort without equal keys is the
// result itself. With equal keys the host writes one rank per sorted place and
// a gather puts them in row order.
#include "host_view.hpp"
#include "ma/detail/options.hpp"
#include "ma/detail/sort.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory_resource>
#include <mutex>
#include <thread>
#include <vector>

namespace {
using namespace ma::detail;

constexpr uint64_t narrow_bins = 65536;  // most distinct key values the counting route takes
constexpr uint64_t piece_rows = 262144;  // fewest rows worth a thread of their own
constexpr uint64_t fill_rows = 131072;   // rows per piece of a streaming pass
constexpr uint64_t sample_rows = 1024;   // keys inspected before the extent or a prefix sort
constexpr uint64_t longest_tie = 1024;   // most rows of one prefix that are ordered by their whole keys

template<class T> [[gnu::always_inline]] inline T load(const uint8_t* data, uint64_t row) noexcept {
    T value;
    std::memcpy(&value, data + row * sizeof(T), sizeof(T));
    return value;
}
template<class T> [[gnu::always_inline]] inline void store(uint8_t* data, uint64_t row, T value) noexcept {
    std::memcpy(data + row * sizeof(T), &value, sizeof(T));
}
// A key's distance from the smallest key; sign extension makes this exact for signed types.
template<class T> [[gnu::always_inline]] inline uint64_t offset_of(T value, T low) noexcept {
    return static_cast<uint64_t>(value) - static_cast<uint64_t>(low);
}

template<class T> std::pair<T, T> extent(const host::View& keys) {
    host::Bounds bounds;
    const unsigned pieces = host::split(keys.length, piece_rows, 1, bounds);
    std::array<T, parallel::max_lanes> lows{}, highs{};
    parallel::run_lanes(pieces, [&](unsigned piece) {
        T low = std::numeric_limits<T>::max(), high = std::numeric_limits<T>::lowest();
        for (uint64_t row = bounds[piece]; row < bounds[piece + 1]; ++row) {
            const T value = load<T>(keys.values, row);
            low = std::min(low, value);
            high = std::max(high, value);
        }
        lows[piece] = low;
        highs[piece] = high;
    });
    T low = lows[0], high = highs[0];
    for (unsigned piece = 1; piece < pieces; ++piece) {
        low = std::min(low, lows[piece]);
        high = std::max(high, highs[piece]);
    }
    return {low, high};
}

BufferPtr owned(ma_context* context, uint64_t bytes) {
    auto charge = reserve(context, padded_capacity(bytes, context));
    return allocate_reserved(context, charge, bytes, Fill::unfilled);
}

// The tie lists grow with the number of collisions. Keep each vector allocation
// charged while it lives, including both allocations during a vector's growth.
class TieScratch final : public std::pmr::memory_resource {
public:
    explicit TieScratch(ma_context* context) : context_(context) {}

private:
    static size_t header_size(size_t alignment) noexcept {
        return (sizeof(Reservation) + alignment - 1) & ~(alignment - 1);
    }

    void* do_allocate(size_t bytes, size_t alignment) override {
        alignment = std::max(alignment, alignof(Reservation));
        const size_t header = header_size(alignment);
        if (bytes > std::numeric_limits<size_t>::max() - header)
            throw Error(MA_EOVERFLOW, "rank scratch size overflow");
        auto charge = reserve(context_, header + bytes);
        auto* storage = static_cast<uint8_t*>(std::pmr::new_delete_resource()->allocate(header + bytes, alignment));
        std::construct_at(reinterpret_cast<Reservation*>(storage), std::move(charge));
        return storage + header;
    }

    void do_deallocate(void* pointer, size_t bytes, size_t alignment) override {
        alignment = std::max(alignment, alignof(Reservation));
        const size_t header = header_size(alignment);
        auto* storage = static_cast<uint8_t*>(pointer) - header;
        auto* reservation = reinterpret_cast<Reservation*>(storage);
        auto charge = std::move(*reservation);
        std::destroy_at(reservation);
        std::pmr::new_delete_resource()->deallocate(storage, header + bytes, alignment);
    }

    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override { return this == &other; }

    ma_context* context_;
};

// ---- Counting: keys spanning at most narrow_bins values ----
template<class T>
BufferPtr rank_counted(ma_context* context, const host::View& keys, T low, uint64_t bins, uint32_t method) {
    const uint64_t rows = keys.length;
    host::Bounds bounds;
    const unsigned pieces = host::split(rows, piece_rows, 1, bounds);
    // One table of counts per piece, charged while the call runs.
    Scratch<uint32_t> counts(context, pieces * bins);
    // The extent was read in an earlier pass. A caller that broke the contract by
    // writing to the keys meanwhile must get an error, not a write outside a table.
    std::atomic<bool> moved{false};
    auto bin_of = [&](uint64_t row, bool& local_moved) __attribute__((always_inline)) noexcept {
        const uint64_t bin = offset_of(load<T>(keys.values, row), low);
        if (bin < bins) return bin;
        local_moved = true;
        return uint64_t{0};
    };
    auto check_unmoved = [&] {
        if (moved.load(std::memory_order_relaxed)) throw Error(MA_EINVAL, "host rank keys changed during the call");
    };
    parallel::run_lanes(pieces, [&](unsigned piece) {
        uint32_t* table = counts.data() + piece * bins;
        bool local_moved = false;
        for (uint64_t row = bounds[piece]; row < bounds[piece + 1]; ++row) ++table[bin_of(row, local_moved)];
        if (local_moved) moved.store(true, std::memory_order_relaxed);
    });
    check_unmoved();
    // before[v]: how many keys are smaller than value v.
    Scratch<uint32_t> before(context, bins), total(context, bins);
    if (pieces > 1 && bins >= 4096) {
        uint32_t* total_ptr = total.data();
        const uint32_t* counts_ptr = counts.data();
        parallel::parallel_for(bins, 4096, [&](unsigned, uint64_t b_begin, uint64_t b_end) {
            for (unsigned piece = 0; piece < pieces; ++piece) {
                const uint32_t* src = counts_ptr + piece * bins;
                for (uint64_t bin = b_begin; bin < b_end; ++bin) total_ptr[bin] += src[bin];
            }
        });
    } else {
        for (unsigned piece = 0; piece < pieces; ++piece)
            for (uint64_t bin = 0; bin < bins; ++bin) total[bin] += counts[piece * bins + bin];
    }
    uint32_t running = 0;
    for (uint64_t bin = 0; bin < bins; ++bin) {
        before[bin] = running;
        running += total[bin];
    }
    const bool floating = method == MA_RANK_AVERAGE;
    auto result = owned(context, rows * (floating ? sizeof(double) : sizeof(uint32_t)));
    uint8_t* out = mutable_data(result.get());
    if (method == MA_RANK_ORDINAL) {
        // Each piece's table becomes the rank of its next row with that value.
        if (pieces > 1 && bins >= 4096) {
            uint32_t* before_ptr = before.data();
            uint32_t* counts_ptr = counts.data();
            parallel::parallel_for(bins, 4096, [&](unsigned, uint64_t b_begin, uint64_t b_end) {
                for (unsigned piece = 0; piece < pieces; ++piece) {
                    uint32_t* dst = counts_ptr + piece * bins;
                    for (uint64_t bin = b_begin; bin < b_end; ++bin) {
                        const uint32_t here = dst[bin];
                        dst[bin] = before_ptr[bin];
                        before_ptr[bin] += here;
                    }
                }
            });
        } else {
            for (unsigned piece = 0; piece < pieces; ++piece)
                for (uint64_t bin = 0; bin < bins; ++bin) {
                    const uint32_t here = counts[piece * bins + bin];
                    counts[piece * bins + bin] = before[bin];
                    before[bin] += here;
                }
        }
        parallel::run_lanes(pieces, [&](unsigned piece) {
            uint32_t* table = counts.data() + piece * bins;
            bool local_moved = false;
            for (uint64_t row = bounds[piece]; row < bounds[piece + 1]; ++row)
                store<uint32_t>(out, row, ++table[bin_of(row, local_moved)]);
            if (local_moved) moved.store(true, std::memory_order_relaxed);
        });
        check_unmoved();
        return result;
    }
    if (floating) {
        Scratch<double> rank(context, bins);
        if (bins >= 8192) {
            double* rank_ptr = rank.data();
            const uint32_t* before_ptr = before.data();
            const uint32_t* total_ptr = total.data();
            parallel::parallel_for(bins, 4096, [&](unsigned, uint64_t b_begin, uint64_t b_end) {
                for (uint64_t bin = b_begin; bin < b_end; ++bin)
                    rank_ptr[bin] = static_cast<double>(before_ptr[bin]) + (static_cast<double>(total_ptr[bin]) + 1.0) / 2.0;
            });
        } else {
            for (uint64_t bin = 0; bin < bins; ++bin)
                rank[bin] = static_cast<double>(before[bin]) + (static_cast<double>(total[bin]) + 1.0) / 2.0;
        }
        parallel::run_lanes(pieces, [&](unsigned piece) {
            bool local_moved = false;
            for (uint64_t row = bounds[piece]; row < bounds[piece + 1]; ++row)
                store<double>(out, row, rank[bin_of(row, local_moved)]);
            if (local_moved) moved.store(true, std::memory_order_relaxed);
        });
        check_unmoved();
        return result;
    }
    uint32_t dense = 0;
    for (uint64_t bin = 0; bin < bins; ++bin) {
        dense += total[bin] != 0;
        before[bin] = method == MA_RANK_MIN ? before[bin] + 1 : method == MA_RANK_MAX ? before[bin] + total[bin] : dense;
    }
    parallel::run_lanes(pieces, [&](unsigned piece) {
        bool local_moved = false;
        for (uint64_t row = bounds[piece]; row < bounds[piece + 1]; ++row)
            store<uint32_t>(out, row, before[bin_of(row, local_moved)]);
        if (local_moved) moved.store(true, std::memory_order_relaxed);
    });
    check_unmoved();
    return result;
}

// ---- Sorting on the host ----
//
// One pass over the keys counts and a second scatters (prefix, row) pairs,
// packed in 64 bits, into 256 buckets by the top eight bits of their prefixes.
// A bucket then fits a core's cache. The core that takes it sorts it by the
// rest of the prefix and orders the rows whose prefixes tie by their whole
// keys, which gives every row of the bucket its rank.
//
// Writing the ranks straight to their rows would have every core write all
// over the result, and the cores would spend their time taking cache lines
// from each other. So a bucket's ranks go back into the bucket first, grouped
// by the stretch of rows each belongs to, and a last pass per stretch of rows
// writes them where only the core that has that stretch writes.
//
// It gives up before sorting when a bucket would hold too many rows for that
// (`skewed`), and while sorting when more rows share one prefix than are worth
// ordering by their whole keys there (`tied`).
enum class Bucketed { done, skewed, tied };

// Entries are written to 256 shares of an array at once, each from where it starts.
// Shares of equal size, as dense keys give, start whole fractions of a page apart, and
// then more of the 256 lines being written fall into one set of the cache than it has
// room for. Whether the shares starting at these indices are placed like that.
#if defined(__APPLE__) && defined(__aarch64__)
constexpr size_t kCacheLineBytes = 128;
constexpr uint32_t kLineEntries = 16;
constexpr unsigned kLineShift = 7;
constexpr uintptr_t kSetMask = 0x7F;
constexpr size_t kSetCount = 128;
#else
constexpr size_t kCacheLineBytes = 64;
constexpr uint32_t kLineEntries = 8;
constexpr unsigned kLineShift = 6;
constexpr uintptr_t kSetMask = 0xFF;
constexpr size_t kSetCount = 256;
#endif

inline bool crowded(const uint8_t* array, const uint32_t* starts, const uint32_t* sizes) noexcept {
    uint8_t sets[kSetCount] = {};
    bool found = false;
    for (unsigned share = 0; share < 256; ++share)
        if (sizes[share])
            found |= ++sets[(reinterpret_cast<uintptr_t>(array + starts[share] * sizeof(uint64_t)) >> kLineShift) & kSetMask] > 8;
    return found;
}

// The remedy: each share's entries are collected in a line of its own, side by side with
// the other shares' lines, and written out one cache line at a time (16 entries = 128 B
// on Apple Silicon, 32 KiB total fitting both P- and E-core L1D).
struct Lines {
    static constexpr uint32_t kMask = kLineEntries - 1;
    alignas(kCacheLineBytes) uint64_t line[256][kLineEntries];
    uint32_t origin[256]; // the first index of each share
    uint8_t* array;

    Lines(uint8_t* target, const uint32_t* starts) noexcept : array(target) { std::memcpy(origin, starts, sizeof(origin)); }
    // Entry `place` of `share`; places of a share ascend.
    [[gnu::always_inline]] void put(unsigned share, uint32_t place, uint64_t entry) noexcept {
        line[share][place & kMask] = entry;
        if ((place & kMask) == kMask) flush(share, place + 1);
    }
    // Writes out the entries of the line that ends before `stop`, or at it.
    [[gnu::always_inline]] void flush(unsigned share, uint32_t stop) noexcept {
        const uint32_t first = (stop - 1) & ~kMask, start = std::max(first, origin[share]);
        std::memcpy(array + start * sizeof(uint64_t), &line[share][start & kMask], (stop - start) * sizeof(uint64_t));
    }
    // After the last put: `next` holds one past each share's last place.
    void finish(const uint32_t* next) noexcept {
        for (unsigned share = 0; share < 256; ++share)
            if ((next[share] & kMask) && next[share] != origin[share]) flush(share, next[share]);
    }
};
constexpr uint64_t bucketed_rows = uint64_t{1} << 31; // a staged rank keeps its row in 31 bits

template<class T>
Bucketed rank_bucketed(ma_context* context, const host::View& keys, T low, uint64_t range, uint32_t bits,
                       uint32_t method, BufferPtr& result) {
    constexpr uint64_t buckets = 256;
    constexpr uint64_t most_pieces = 1025;
    constexpr uint64_t serial = 16384; // rows below which one core does everything
    const uint64_t rows = keys.length;
    // Rows per piece of the passes over the keys and of the pass that writes the result: a
    // power of two, and few enough pieces that a small input wakes only a few cores.
    const uint64_t span = std::bit_ceil(std::max<uint64_t>(131072, rows / (most_pieces - 1)));
    const auto span_shift = static_cast<unsigned>(std::countr_zero(span));
    const uint64_t pieces = rows / span + (rows % span != 0);
    const uint32_t prefix_bits = std::min<uint32_t>(bits, 32), shift = bits - prefix_bits;
    const uint32_t bucket_shift = prefix_bits > 8 ? prefix_bits - 8 : 0;
    const uint64_t most_rows = std::max<uint64_t>(rows / 32, 32768); // in one bucket

    // The extent was read in an earlier pass and the keys are read twice more here. A
    // caller that broke the contract by writing to them meanwhile must get an error,
    // not a write outside a bucket.
    std::atomic<bool> moved{false};
    auto prefix_of = [&](uint64_t row, bool& local_moved) __attribute__((always_inline)) noexcept {
        const uint64_t offset = offset_of(load<T>(keys.values, row), low);
        if (offset <= range) return offset >> shift;
        local_moved = true;
        return uint64_t{0};
    };
    auto check_unmoved = [&] {
        if (moved.load(std::memory_order_relaxed)) throw Error(MA_EINVAL, "host rank keys changed during the call");
    };
    // step(piece, begin, end) for every piece of rows, on every core.
    auto each_piece = [&](auto&& step) {
        host::for_pieces(rows, span, [&](uint64_t begin, uint64_t end) {
            for (uint64_t at = begin; at < end; at += span) step(at >> span_shift, at, std::min(end, at + span));
        });
    };

    // counts[piece][bucket], then where each piece's share of each bucket starts.
    const uint64_t cells = pieces * buckets;
    Scratch<uint32_t> counts(context, cells), starts(context, cells);
    each_piece([&](uint64_t piece, uint64_t begin, uint64_t end) {
        // Four tables in turn: a count then seldom has to wait for the one before it.
        uint32_t part[4][buckets] = {};
        bool local_moved = false;
        uint64_t row = begin;
        for (; row + 4 <= end; row += 4) {
            ++part[0][prefix_of(row, local_moved) >> bucket_shift];
            ++part[1][prefix_of(row + 1, local_moved) >> bucket_shift];
            ++part[2][prefix_of(row + 2, local_moved) >> bucket_shift];
            ++part[3][prefix_of(row + 3, local_moved) >> bucket_shift];
        }
        for (; row < end; ++row) ++part[0][prefix_of(row, local_moved) >> bucket_shift];
        uint32_t* table = counts.data() + piece * buckets;
        for (uint64_t bucket = 0; bucket < buckets; ++bucket)
            table[bucket] = part[0][bucket] + part[1][bucket] + part[2][bucket] + part[3][bucket];
        if (local_moved) moved.store(true, std::memory_order_relaxed);
    });
    check_unmoved();
    std::array<uint64_t, buckets + 1> first{}; // first[bucket]: the place before its first row
    for (uint64_t piece = 0; piece < pieces; ++piece)
        for (uint64_t bucket = 0; bucket < buckets; ++bucket) first[bucket + 1] += counts[piece * buckets + bucket];
    for (uint64_t bucket = 0; bucket < buckets; ++bucket) {
        if (first[bucket + 1] > most_rows) return Bucketed::skewed;
        first[bucket + 1] += first[bucket];
    }
    {
        std::array<uint32_t, buckets> next;
        for (uint64_t bucket = 0; bucket < buckets; ++bucket) next[bucket] = static_cast<uint32_t>(first[bucket]);
        for (uint64_t piece = 0; piece < pieces; ++piece)
            for (uint64_t bucket = 0; bucket < buckets; ++bucket) {
                starts[piece * buckets + bucket] = next[bucket];
                next[bucket] += counts[piece * buckets + bucket];
            }
    }

    // Pieces fill their shares in row order, so rows ascend within a bucket.
    auto packed = owned(context, rows * sizeof(uint64_t)), spare = owned(context, rows * sizeof(uint64_t));
    uint8_t* packed_data = mutable_data(packed.get());
    uint8_t* spare_data = mutable_data(spare.get());
    each_piece([&](uint64_t piece, uint64_t begin, uint64_t end) {
        std::array<uint32_t, buckets> next, stop;
        for (uint64_t bucket = 0; bucket < buckets; ++bucket) {
            next[bucket] = starts[piece * buckets + bucket];
            stop[bucket] = next[bucket] + counts[piece * buckets + bucket];
        }
        bool changed = false;
        if (!crowded(packed_data, next.data(), counts.data() + piece * buckets)) {
            for (uint64_t row = begin; row < end; ++row) {
                const uint64_t prefix = prefix_of(row, changed);
                const uint64_t bucket = prefix >> bucket_shift;
                const uint32_t at = next[bucket];
                if (at == stop[bucket]) {
                    changed = true; // more rows of this bucket than the first pass counted
                    continue;
                }
                store<uint64_t>(packed_data, at, prefix << 32 | row);
                next[bucket] = at + 1;
            }
        } else {
            Lines lines(packed_data, next.data());
            for (uint64_t row = begin; row < end; ++row) {
                const uint64_t prefix = prefix_of(row, changed);
                const uint64_t bucket = prefix >> bucket_shift;
                const uint32_t at = next[bucket];
                if (at == stop[bucket]) {
                    changed = true;
                    continue;
                }
                next[bucket] = at + 1;
                lines.put(static_cast<unsigned>(bucket), at, prefix << 32 | row);
            }
            lines.finish(next.data());
        }
        for (uint64_t bucket = 0; bucket < buckets; ++bucket) changed |= next[bucket] != stop[bucket];
        if (changed) moved.store(true, std::memory_order_relaxed);
    });
    check_unmoved();

    // What a row's staged entry holds above its row: its rank, twice its rank for the
    // average, or for the dense ranking its key's number within the bucket.
    std::array<uint32_t, buckets> groups{}; // distinct keys in each bucket
    std::array<uint8_t, buckets> in_spare{}; // which array holds the bucket's staged entries
    std::atomic<bool> abandoned{false};
    auto sort_bucket = [&](uint64_t bucket) {
        const uint64_t begin = first[bucket], count = first[bucket + 1] - begin;
        if (!count || abandoned.load(std::memory_order_relaxed)) return;
        // 1x 8-bit MSD scatter into 256 L1D-hot sub-buckets (~2 KiB each at 16M rows),
        // followed by in-L1D sort on the remaining <= 16 prefix bits. Since the low 32
        // bits hold the distinct ascending source row index, uint64 order is stable.
        uint8_t* from = packed_data + begin * sizeof(uint64_t);
        uint8_t* to = spare_data + begin * sizeof(uint64_t);
        if (count > 1) {
            auto scatter_byte = [](uint8_t* dst, const uint8_t* src, uint64_t n, unsigned bit_shift,
                                   uint32_t* next, const uint32_t* sizes, bool check_crowd) noexcept {
                if (!check_crowd || !crowded(dst, next, sizes)) {
                    for (uint64_t index = 0; index < n; ++index) {
                        const uint64_t entry = load<uint64_t>(src, index);
                        store<uint64_t>(dst, next[(entry >> bit_shift) & 0xFFu]++, entry);
                    }
                } else {
                    Lines lines(dst, next);
                    for (uint64_t index = 0; index < n; ++index) {
                        const uint64_t entry = load<uint64_t>(src, index);
                        const unsigned digit = static_cast<unsigned>((entry >> bit_shift) & 0xFFu);
                        lines.put(digit, next[digit]++, entry);
                    }
                    lines.finish(next);
                }
            };
            auto hist_byte = [](const uint8_t* src, uint64_t n, unsigned bit_shift, uint32_t* out_counts) noexcept {
                uint32_t p[4][256] = {};
                uint64_t index = 0;
                for (; index + 4 <= n; index += 4) {
                    ++p[0][(load<uint64_t>(src, index) >> bit_shift) & 0xFFu];
                    ++p[1][(load<uint64_t>(src, index + 1) >> bit_shift) & 0xFFu];
                    ++p[2][(load<uint64_t>(src, index + 2) >> bit_shift) & 0xFFu];
                    ++p[3][(load<uint64_t>(src, index + 3) >> bit_shift) & 0xFFu];
                }
                for (; index < n; ++index) ++p[0][(load<uint64_t>(src, index) >> bit_shift) & 0xFFu];
                for (unsigned d = 0; d < 256; ++d) out_counts[d] = p[0][d] + p[1][d] + p[2][d] + p[3][d];
            };

            uint32_t rem_bits = bucket_shift;
            while (rem_bits > 0) {
                if (count <= 64) {
                    uint64_t local[64];
                    std::memcpy(local, from, static_cast<size_t>(count * sizeof(uint64_t)));
                    std::sort(local, local + count);
                    std::memcpy(from, local, static_cast<size_t>(count * sizeof(uint64_t)));
                    break;
                }
                if (rem_bits <= 8) {
                    uint32_t sizes[256], next[256];
                    hist_byte(from, count, 32, sizes);
                    if (sizes[(load<uint64_t>(from, 0) >> 32) & 0xFFu] == count) break;
                    uint32_t running = 0;
                    for (unsigned d = 0; d < 256; ++d) {
                        next[d] = running;
                        running += sizes[d];
                    }
                    scatter_byte(to, from, count, 32, next, sizes, count >= 4096);
                    std::swap(from, to);
                    break;
                }
                if (count < 131072) {
                    // Bucket fits inside M4 Max shared L2 (<= 1 MiB): 1-pass histogram + up to 3x 8b LSD
                    // avoids 256 per-sub-bucket histogram resets when sub-buckets are ~256 entries.
                    const unsigned npasses = (rem_bits + 7) / 8; // 2 or 3
                    uint32_t digits[3][256] = {};
                    if (npasses == 2) {
                        for (uint64_t index = 0; index < count; ++index) {
                            const uint64_t prefix = load<uint64_t>(from, index) >> 32;
                            ++digits[0][prefix & 0xFFu];
                            ++digits[1][(prefix >> 8) & 0xFFu];
                        }
                    } else {
                        for (uint64_t index = 0; index < count; ++index) {
                            const uint64_t prefix = load<uint64_t>(from, index) >> 32;
                            ++digits[0][prefix & 0xFFu];
                            ++digits[1][(prefix >> 8) & 0xFFu];
                            ++digits[2][(prefix >> 16) & 0xFFu];
                        }
                    }
                    bool ordered = false;
                    for (unsigned pass = 0; pass < npasses; ++pass) {
                        const unsigned at = 32 + 8 * pass;
                        uint32_t* next = digits[pass];
                        if (next[(load<uint64_t>(from, 0) >> at) & 0xFFu] == count) continue;
                        uint32_t sizes[256];
                        uint32_t running = 0;
                        for (unsigned digit = 0; digit < 256; ++digit) {
                            sizes[digit] = next[digit];
                            next[digit] = running;
                            running += sizes[digit];
                        }
                        scatter_byte(to, from, count, at, next, sizes, ordered);
                        ordered = true;
                        std::swap(from, to);
                    }
                    break;
                }
                const unsigned msd_shift = 32 + rem_bits - 8;
                uint32_t sizes[256], next[256], sub_starts[256];
                hist_byte(from, count, msd_shift, sizes);
                if (sizes[(load<uint64_t>(from, 0) >> msd_shift) & 0xFFu] == count) {
                    rem_bits -= 8;
                    continue;
                }
                uint32_t running = 0;
                for (unsigned d = 0; d < 256; ++d) {
                    sub_starts[d] = running;
                    next[d] = running;
                    running += sizes[d];
                }
                scatter_byte(to, from, count, msd_shift, next, sizes, false);
                const uint32_t low_bits = rem_bits - 8;
                const unsigned npasses = (low_bits + 7) / 8; // 1 or 2
                for (unsigned sb = 0; sb < 256; ++sb) {
                    const uint32_t sc = sizes[sb];
                    if (sc <= 1) continue;
                    uint8_t* sf = to + static_cast<uint64_t>(sub_starts[sb]) * sizeof(uint64_t);
                    uint8_t* st = from + static_cast<uint64_t>(sub_starts[sb]) * sizeof(uint64_t);
                    if (sc <= 32) {
                        uint64_t local[32];
                        std::memcpy(local, sf, static_cast<size_t>(sc * sizeof(uint64_t)));
                        for (uint32_t i = 1; i < sc; ++i) {
                            const uint64_t v = local[i];
                            uint32_t j = i;
                            while (j > 0 && v < local[j - 1]) { local[j] = local[j - 1]; --j; }
                            local[j] = v;
                        }
                        std::memcpy(sf, local, static_cast<size_t>(sc * sizeof(uint64_t)));
                        continue;
                    }
                    if (sc < 65536) {
                        uint16_t dhist[2][256] = {};
                        if (npasses == 1) {
                            for (uint32_t i = 0; i < sc; ++i)
                                ++dhist[0][(load<uint64_t>(sf, i) >> 32) & 0xFFu];
                        } else {
                            for (uint32_t i = 0; i < sc; ++i) {
                                const uint64_t p = load<uint64_t>(sf, i) >> 32;
                                ++dhist[0][p & 0xFFu];
                                ++dhist[1][(p >> 8) & 0xFFu];
                            }
                        }
                        uint8_t* cur_from = sf;
                        uint8_t* cur_to = st;
                        for (unsigned pass = 0; pass < npasses; ++pass) {
                            const unsigned bit_shift = 32 + 8 * pass;
                            uint16_t* h = dhist[pass];
                            if (h[(load<uint64_t>(cur_from, 0) >> bit_shift) & 0xFFu] == sc) continue;
                            uint16_t r = 0;
                            for (unsigned d = 0; d < 256; ++d) {
                                const uint16_t c = h[d];
                                h[d] = r;
                                r = static_cast<uint16_t>(r + c);
                            }
                            for (uint32_t i = 0; i < sc; ++i) {
                                const uint64_t e = load<uint64_t>(cur_from, i);
                                store<uint64_t>(cur_to, h[(e >> bit_shift) & 0xFFu]++, e);
                            }
                            std::swap(cur_from, cur_to);
                        }
                        if (cur_from != sf)
                            std::memcpy(sf, cur_from, static_cast<size_t>(sc * sizeof(uint64_t)));
                        continue;
                    }
                    uint32_t dhist[2][256] = {};
                    if (npasses == 1) {
                        for (uint32_t i = 0; i < sc; ++i)
                            ++dhist[0][(load<uint64_t>(sf, i) >> 32) & 0xFFu];
                    } else {
                        for (uint32_t i = 0; i < sc; ++i) {
                            const uint64_t p = load<uint64_t>(sf, i) >> 32;
                            ++dhist[0][p & 0xFFu];
                            ++dhist[1][(p >> 8) & 0xFFu];
                        }
                    }
                    uint8_t* cur_from = sf;
                    uint8_t* cur_to = st;
                    for (unsigned pass = 0; pass < npasses; ++pass) {
                        const unsigned bit_shift = 32 + 8 * pass;
                        uint32_t* h = dhist[pass];
                        if (h[(load<uint64_t>(cur_from, 0) >> bit_shift) & 0xFFu] == sc) continue;
                        uint32_t r = 0;
                        for (unsigned d = 0; d < 256; ++d) {
                            const uint32_t c = h[d];
                            h[d] = r;
                            r += c;
                        }
                        for (uint32_t i = 0; i < sc; ++i) {
                            const uint64_t e = load<uint64_t>(cur_from, i);
                            store<uint64_t>(cur_to, h[(e >> bit_shift) & 0xFFu]++, e);
                        }
                        std::swap(cur_from, cur_to);
                    }
                    if (cur_from != sf)
                        std::memcpy(sf, cur_from, static_cast<size_t>(sc * sizeof(uint64_t)));
                }
                std::swap(from, to);
                break;
            }
        }
        // The sorted rows are in `from`. Their ranks are staged in `to`, where the rows of
        // each piece have the same share of the bucket as they had when it was filled.
        in_spare[bucket] = to != packed_data + begin * sizeof(uint64_t);
        std::array<uint32_t, most_pieces> next;
        for (uint64_t piece = 0; piece < pieces; ++piece)
            next[piece] = starts[piece * buckets + bucket] - static_cast<uint32_t>(begin);
        // A row's rank is staged in the share of its piece. Places [low_place, high_place]
        // hold one key and `place` is the row's own.
        uint32_t found = 0;
        auto stage = [&](uint32_t row, uint64_t value) __attribute__((always_inline)) noexcept {
            store<uint64_t>(to, next[row >> span_shift]++, value << 31 | row);
        };
        auto value_of = [&](uint64_t low_place, uint64_t high_place, uint64_t place)
                            __attribute__((always_inline)) noexcept -> uint64_t {
            switch (method) {
            case MA_RANK_AVERAGE: return low_place + high_place;
            case MA_RANK_MIN: return low_place;
            case MA_RANK_MAX: return high_place;
            case MA_RANK_DENSE: return found;
            default: return place;
            }
        };
        struct Entry {
            uint64_t offset;
            uint32_t row;
        };
        Entry run[longest_tie]; // filled below; not initialized here
        const bool dense = method == MA_RANK_DENSE;
        const unsigned twice = method == MA_RANK_AVERAGE;
        const uint64_t base = begin + 1; // the rank of the bucket's first place
        uint64_t entry = load<uint64_t>(from, 0);
        for (uint64_t index = 0; index < count;) {
            // Nearly every prefix is some row's alone, and that row needs no more than this.
            const uint64_t following = index + 1 < count ? load<uint64_t>(from, index + 1) : ~entry;
            if ((entry ^ following) >> 32) {
                ++found;
                stage(static_cast<uint32_t>(entry), dense ? found : (base + index) << twice);
                entry = following;
                ++index;
                continue;
            }
            uint64_t stop = index + 2;
            while (stop < count && load<uint64_t>(from, stop) >> 32 == entry >> 32) ++stop;
            if (!shift) { // the prefix is the whole offset: one key
                ++found;
                for (uint64_t at = index; at < stop; ++at)
                    stage(static_cast<uint32_t>(load<uint64_t>(from, at)),
                          value_of(base + index, base + stop - 1, base + at));
            } else {
                const uint64_t ties = stop - index;
                if (ties > longest_tie) {
                    abandoned.store(true, std::memory_order_relaxed);
                    return;
                }
                for (uint64_t at = 0; at < ties; ++at) {
                    const auto row = static_cast<uint32_t>(load<uint64_t>(from, index + at));
                    run[at] = {offset_of(load<T>(keys.values, row), low), row};
                }
                // Rows ascend among equal offsets, so ordering by (offset, row) is the stable order.
                std::sort(run, run + ties, [](const Entry& a, const Entry& b) {
                    return a.offset != b.offset ? a.offset < b.offset : a.row < b.row;
                });
                for (uint64_t head = 0; head < ties;) {
                    uint64_t tail = head + 1;
                    while (tail < ties && run[tail].offset == run[head].offset) ++tail;
                    ++found;
                    for (uint64_t at = head; at < tail; ++at)
                        stage(run[at].row, value_of(base + index + head, base + index + tail - 1, base + index + at));
                    head = tail;
                }
            }
            index = stop;
            if (index < count) entry = load<uint64_t>(from, index);
        }
        groups[bucket] = found;
    };
    host::for_pieces(buckets, rows < serial ? buckets : 1, [&](uint64_t begin, uint64_t end) {
        for (uint64_t bucket = begin; bucket < end; ++bucket) sort_bucket(bucket);
    });
    if (abandoned.load(std::memory_order_relaxed)) return Bucketed::tied;

    std::array<uint32_t, buckets> before{}; // for the dense ranking: distinct keys in the buckets before
    if (method == MA_RANK_DENSE)
        for (uint64_t bucket = 1; bucket < buckets; ++bucket) before[bucket] = before[bucket - 1] + groups[bucket - 1];
    const bool floating = method == MA_RANK_AVERAGE;
    const uint64_t width = floating ? sizeof(double) : sizeof(uint32_t);
    result = owned(context, rows * width);
    uint8_t* out = mutable_data(result.get());
    each_piece([&](uint64_t piece, uint64_t, uint64_t) {
        for (uint64_t bucket = 0; bucket < buckets; ++bucket) {
            const uint8_t* staged = in_spare[bucket] ? spare_data : packed_data;
            const uint64_t start = starts[piece * buckets + bucket], stop = start + counts[piece * buckets + bucket];
            constexpr uint64_t kPrefetchDist = 16;
            if (floating) {
                for (uint64_t index = start; index < stop; ++index) {
                    if (index + kPrefetchDist < stop) {
                        const uint64_t next_row = load<uint64_t>(staged, index + kPrefetchDist) & (bucketed_rows - 1);
                        __builtin_prefetch(out + next_row * sizeof(double), 1, 0);
                    }
                    const uint64_t entry = load<uint64_t>(staged, index);
                    store<double>(out, entry & (bucketed_rows - 1), static_cast<double>(entry >> 31) / 2.0);
                }
            } else {
                const uint64_t add = before[bucket];
                for (uint64_t index = start; index < stop; ++index) {
                    if (index + kPrefetchDist < stop) {
                        const uint64_t next_row = load<uint64_t>(staged, index + kPrefetchDist) & (bucketed_rows - 1);
                        __builtin_prefetch(out + next_row * sizeof(uint32_t), 1, 0);
                    }
                    const uint64_t entry = load<uint64_t>(staged, index);
                    store<uint32_t>(out, entry & (bucketed_rows - 1), static_cast<uint32_t>((entry >> 31) + add));
                }
            }
        }
    });
    return Bucketed::done;
}

// ---- Sorting on the GPU, or with the library's CPU sort ----
void must(ma_context* context, ma_status status) {
    if (status == MA_OK) return;
    char text[512] = "rank primitive failed";
    (void)ma_context_error_copy(context, text, sizeof(text));
    throw Error(status, text);
}

ma_fixed_width_view fixed(ma_buffer* buffer, uint64_t length, uint32_t width, uint64_t offset = 0) {
    return {sizeof(ma_fixed_width_view), MA_RUNTIME_ABI_VERSION, buffer, nullptr, offset, 0, length, width, 0};
}

// Sorted keys and their source positions (uint32), each with the sentinel first.
struct Sorted {
    BufferPtr keys, positions;
};

Sorted sort_pairs(ma_context* context, const BufferPtr& keys, uint32_t key_width, uint32_t key_bits,
                  const BufferPtr& places, uint64_t entries, ma_execution route) {
    const auto key_view = fixed(keys.get(), entries, key_width);
    const auto place_view = fixed(places.get(), entries, sizeof(uint32_t));
    ma_sort_pairs_result sorted{};
    must(context, ma_cpu_sort_pairs(context, &key_view, &place_view, key_bits, route, &sorted));
    return {BufferPtr(sorted.keys), BufferPtr(sorted.values)};
}

// Runs of equal keys over the sorted places [1, rows]; place 0 is the sentinel.
// A set bit in `splits` separates a place from the one before it although
// their sorted keys are equal: the keys were prefixes and the whole keys differ.
template<class K> struct Runs {
    struct Piece {
        uint64_t starts = 0;     // runs that begin in the piece
        uint64_t head_end = 0;   // one past the run of the piece's first place, within the piece
        uint64_t tail_start = 0; // first place of the run of the piece's last place, within the piece
    };
    const uint8_t* keys;
    const uint64_t* splits;
    uint64_t rows;
    host::Bounds bounds; // places
    unsigned pieces;
    std::array<Piece, parallel::max_lanes> piece;
    uint64_t starts = 0;

    // Whether `place` (2 or more) continues the run of the place before it.
    [[gnu::always_inline]] bool same(uint64_t place) const noexcept {
        return load<K>(keys, place) == load<K>(keys, place - 1) &&
               !(splits && ((splits[place >> 6] >> (place & 63)) & 1));
    }

    Runs(const uint8_t* sorted_keys, uint64_t count, const uint64_t* split_bits = nullptr)
        : keys(sorted_keys), splits(split_bits), rows(count) {
        pieces = host::split(rows, piece_rows, 1, bounds);
        for (unsigned index = 0; index <= pieces; ++index) ++bounds[index];
        parallel::run_lanes(pieces, [&](unsigned index) {
            const uint64_t begin = bounds[index], end = bounds[index + 1];
            Piece found;
            for (uint64_t place = begin; place < end; ++place) found.starts += place == 1 || !same(place);
            found.head_end = begin + 1;
            while (found.head_end < end && same(found.head_end)) ++found.head_end;
            found.tail_start = end - 1;
            while (found.tail_start > begin && same(found.tail_start)) --found.tail_start;
            piece[index] = found;
        });
        for (unsigned index = 0; index < pieces; ++index) starts += piece[index].starts;
    }
    bool distinct() const noexcept { return starts == rows; }

    // One rank per sorted place, as uint32 or (for the average) float64.
    BufferPtr ranks(ma_context* context, uint32_t method) const {
        const bool floating = method == MA_RANK_AVERAGE;
        auto result = owned(context, (rows + 1) * (floating ? sizeof(double) : sizeof(uint32_t)));
        uint8_t* out = mutable_data(result.get());
        if (floating) store<double>(out, 0, 0.0);
        else store<uint32_t>(out, 0, 0);
        // Where the run of each piece's first place really starts, where the run of its
        // last place really ends, and how many runs start before the piece.
        std::array<uint64_t, parallel::max_lanes + 1> first{}, last{}, dense{}, tail_first{}, head_last{};
        for (unsigned index = 0; index < pieces; ++index) {
            const uint64_t begin = bounds[index];
            first[index] = begin == 1 || !same(begin) ? begin : tail_first[index - 1];
            tail_first[index] = piece[index].tail_start > begin ? piece[index].tail_start : first[index];
            dense[index] = index ? dense[index - 1] + piece[index - 1].starts : 0;
        }
        for (unsigned index = pieces; index-- > 0;) {
            const uint64_t end = bounds[index + 1];
            last[index] = end == rows + 1 || !same(end) ? end : head_last[index + 1];
            head_last[index] = piece[index].head_end < end ? piece[index].head_end : last[index];
        }
        parallel::run_lanes(pieces, [&](unsigned index) {
            const uint64_t begin = bounds[index], end = bounds[index + 1];
            uint64_t ordinal = dense[index];
            for (uint64_t run = begin; run < end;) {
                uint64_t stop = run + 1;
                while (stop < end && same(stop)) ++stop;
                const uint64_t low = run == begin ? first[index] : run;
                const uint64_t high = (stop == end ? last[index] : stop) - 1;
                ordinal += run != begin || low == begin;
                if (floating) {
                    const double rank = (static_cast<double>(low) + static_cast<double>(high)) / 2.0;
                    for (uint64_t place = run; place < stop; ++place) store<double>(out, place, rank);
                } else {
                    const uint64_t rank = method == MA_RANK_MIN ? low : method == MA_RANK_MAX ? high : ordinal;
                    for (uint64_t place = run; place < stop; ++place)
                        store<uint32_t>(out, place, static_cast<uint32_t>(rank));
                }
                run = stop;
            }
        });
        return result;
    }
};

// The inverse of the sorted positions: for every row, with the sentinel first,
// its sorted place. `host` runs on this thread meanwhile when the GPU does the
// inversion, so that the host's share of the work costs no time of its own.
template<class F>
BufferPtr invert_while(ma_context* context, const BufferPtr& positions, uint64_t entries, ma_execution route,
                       F&& host) {
    const auto place_view = fixed(positions.get(), entries, sizeof(uint32_t));
    ma_buffer* raw = nullptr;
    if (route != MA_EXECUTION_GPU) {
        host();
        must(context, ma_cpu_invert_permutation(context, &place_view, route, &raw));
        return BufferPtr(raw);
    }
    ma_status status = MA_OK;
    char text[512] = "rank primitive failed";
    std::thread worker([&] {
        status = ma_cpu_invert_permutation(context, &place_view, route, &raw);
        if (status != MA_OK) (void)ma_context_error_copy(context, text, sizeof(text));
    });
    try {
        host();
    } catch (...) {
        worker.join();
        if (raw) ma_buffer_release(raw);
        throw;
    }
    worker.join();
    if (status != MA_OK) throw Error(status, text);
    return BufferPtr(raw);
}

// The result from the inverse permutation. `per_place` holds one rank per
// sorted place, or is null when every place is its own rank: then the inverse,
// without its sentinel, is the result (converted for the average).
BufferPtr in_row_order(ma_context* context, BufferPtr inverse, const BufferPtr& per_place, uint64_t rows,
                       uint32_t method, ma_execution route) {
    ma_buffer* raw = nullptr;
    if (per_place) {
        const uint32_t width = method == MA_RANK_AVERAGE ? sizeof(double) : sizeof(uint32_t);
        const auto values = fixed(per_place.get(), rows + 1, width);
        const auto indices = fixed(inverse.get(), rows, sizeof(uint32_t), sizeof(uint32_t));
        must(context, ma_cpu_gather(context, &values, &indices, route, &raw));
        return BufferPtr(raw);
    }
    if (method != MA_RANK_AVERAGE) {
        must(context, ma_buffer_slice(inverse.get(), sizeof(uint32_t), rows * sizeof(uint32_t), &raw));
        return BufferPtr(raw);
    }
    auto result = owned(context, rows * sizeof(double));
    const uint8_t* places = read(inverse.get(), context).data;
    uint8_t* out = mutable_data(result.get());
    host::for_pieces(rows, fill_rows, [&](uint64_t begin, uint64_t end) {
        for (uint64_t row = begin; row < end; ++row)
            store<double>(out, row, static_cast<double>(load<uint32_t>(places, row + 1)));
    });
    return result;
}

// Ranks from keys sorted exactly: equal sorted keys are equal keys.
template<class K>
BufferPtr from_exact(ma_context* context, const Sorted& sorted, uint64_t rows, uint32_t method, ma_execution route) {
    BufferPtr per_place;
    auto inverse = invert_while(context, sorted.positions, rows + 1, route, [&] {
        if (method == MA_RANK_ORDINAL) return;
        const Runs<K> runs(read(sorted.keys.get(), context).data, rows);
        if (!runs.distinct()) per_place = runs.ranks(context, method);
    });
    return in_row_order(context, std::move(inverse), per_place, rows, method, route);
}

// Ranks from keys sorted by their top 32 bits. While the positions are being
// inverted, the host finds the rows whose prefixes tie and orders each such run
// by whole offset; afterwards it writes those rows' places into the inverse.
// Returns null when so many rows tie that sorting the whole offsets is better.
template<class T>
BufferPtr from_prefixes(ma_context* context, const host::View& keys, T low, const Sorted& sorted, uint64_t rows,
                        uint32_t method, ma_execution route) {
    constexpr uint64_t longest = longest_tie;
    constexpr uint64_t span = 65536; // places per piece: short, since the cost per tie varies between cores
    const uint64_t entries = rows + 1, most = rows / 16;
    const uint8_t* prefixes = read(sorted.keys.get(), context).data;
    const uint8_t* places = read(sorted.positions.get(), context).data;
    struct Moved {
        uint32_t row, place;
    };
    TieScratch scratch(context);
    std::pmr::vector<Moved> moved(&scratch); // rows whose place differs from the one the prefix sort gave them
    Scratch<uint64_t> splits(context, (entries + 63) / 64);
    std::mutex gather_moved;
    std::atomic<uint64_t> tied{0};
    std::atomic<bool> duplicates{false}, abandoned{false};
    BufferPtr per_place;

    auto tie = [&](uint64_t place) noexcept {
        return load<uint32_t>(prefixes, place) == load<uint32_t>(prefixes, place - 1);
    };
    // The first place in [place, end) whose prefix equals the one before it, or end.
    // Ties are rare, so whole blocks of places are ruled out at once.
    auto next_tie = [&](uint64_t place, uint64_t end) noexcept {
#if defined(__ARM_NEON)
        for (; place + 16 <= end; place += 16) {
            const uint8_t* at = prefixes + place * sizeof(uint32_t);
            uint32x4_t equal = vdupq_n_u32(0);
            for (unsigned part = 0; part < 64; part += 16)
                equal = vorrq_u32(equal, vceqq_u32(vreinterpretq_u32_u8(vld1q_u8(at + part)),
                                                    vreinterpretq_u32_u8(vld1q_u8(at + part - sizeof(uint32_t)))));
            if (vmaxvq_u32(equal)) break;
        }
#endif
        while (place < end && !tie(place)) ++place;
        return place;
    };
    // Orders the places [first, stop), all of one prefix, by whole offset and row.
    auto settle = [&](uint64_t first, uint64_t stop, std::pmr::vector<Moved>& out) {
        struct Entry {
            uint64_t offset;
            uint32_t row;
        };
        Entry run[longest]; // filled below; not initialized here
        const uint64_t count = stop - first;
        for (uint64_t index = 0; index < count; ++index) {
            const uint32_t row = load<uint32_t>(places, first + index);
            run[index] = {offset_of(load<T>(keys.values, row - 1), low), row};
        }
        // Rows ascend among equal offsets, so ordering by (offset, row) is the stable order.
        std::sort(run, run + count, [](const Entry& a, const Entry& b) {
            return a.offset != b.offset ? a.offset < b.offset : a.row < b.row;
        });
        for (uint64_t index = 0; index < count; ++index) {
            if (run[index].row != load<uint32_t>(places, first + index))
                out.push_back({run[index].row, static_cast<uint32_t>(first + index)});
            if (!index) continue;
            if (run[index].offset != run[index - 1].offset)
                splits[(first + index) >> 6] |= uint64_t{1} << ((first + index) & 63);
            else duplicates.store(true, std::memory_order_relaxed);
        }
    };
    // Whether [first, stop) may be settled: short enough, and few enough rows tie overall.
    auto admit = [&](uint64_t first, uint64_t stop) {
        const uint64_t count = stop - first;
        if (count <= longest && tied.fetch_add(count, std::memory_order_relaxed) + count <= most) return true;
        abandoned.store(true, std::memory_order_relaxed);
        return false;
    };
    auto host = [&] {
        // Pieces begin on 64-place boundaries, so each writes whole words of `splits`. A
        // piece settles the runs inside it; runs across a boundary follow below.
        host::for_pieces(entries, span, [&](uint64_t from, uint64_t end) {
            const uint64_t begin = std::max<uint64_t>(from, 1);
            uint64_t place = begin + 1; // the first place that can tie with one before it in this piece
            if (begin > 1) {            // past the rest of a run that started in an earlier piece
                for (place = begin; place < end && tie(place); ++place) {}
                ++place;
            }
            // The keys of tied rows lie anywhere in the caller's column. Asking for all of a
            // piece's at once lets those reads overlap instead of each waiting for the last.
            std::pmr::vector<std::pair<uint64_t, uint64_t>> runs(&scratch);
            while ((place = next_tie(place, end)) < end) {
                const uint64_t first = place - 1;
                while (place < end && tie(place)) ++place;
                if (place == end && end < entries && tie(end)) break; // runs on into the next piece
                if (!admit(first, place)) return;
                for (uint64_t at = first; at < place; ++at)
                    __builtin_prefetch(keys.values + (load<uint32_t>(places, at) - uint64_t{1}) * sizeof(T));
                runs.emplace_back(first, place);
            }
            if (runs.empty() || abandoned.load(std::memory_order_relaxed)) return;
            std::pmr::vector<Moved> local(&scratch);
            for (const auto& [first, stop] : runs) settle(first, stop, local);
            if (local.empty()) return;
            std::lock_guard lock(gather_moved);
            moved.insert(moved.end(), local.begin(), local.end());
        });
        for (uint64_t edge = span; edge < entries && !abandoned.load(std::memory_order_relaxed); edge += span) {
            if (!tie(edge)) continue;
            if (edge > span && tie(edge - span)) {
                // The run also crosses the previous edge; it was settled from there if it reaches this one.
                uint64_t back = edge - 1;
                while (back > edge - span && tie(back)) --back;
                if (back == edge - span) continue;
            }
            uint64_t first = edge - 1, stop = edge + 1;
            while (first > 1 && tie(first) && edge - first <= longest) --first;
            while (stop < entries && tie(stop) && stop - first <= longest) ++stop;
            if (admit(first, stop)) settle(first, stop, moved);
        }
        if (!abandoned.load(std::memory_order_relaxed) && method != MA_RANK_ORDINAL &&
            duplicates.load(std::memory_order_relaxed))
            per_place = Runs<uint32_t>(prefixes, rows, splits.data()).ranks(context, method);
    };
    auto inverse = invert_while(context, sorted.positions, entries, route, host);
    if (abandoned.load(std::memory_order_relaxed)) return nullptr;
    if (!moved.empty()) {
        uint8_t* place_of = mutable_data(inverse.get()); // this route holds the only reference
        host::for_pieces(moved.size(), 4096, [&](uint64_t begin, uint64_t end) {
            for (uint64_t index = begin; index < end; ++index) {
                if (index + 8 < end) __builtin_prefetch(place_of + moved[index + 8].row * sizeof(uint32_t), 1);
                store<uint32_t>(place_of, moved[index].row, moved[index].place);
            }
        });
    }
    return in_row_order(context, std::move(inverse), per_place, rows, method, route);
}

// `bucketed` tries the host's own sort first; `route` is where the library's sort runs.
template<class T>
BufferPtr rank_sorted(ma_context* context, const host::View& keys, T low, uint64_t range, uint32_t method,
                      ma_execution route, bool bucketed) {
    const uint64_t rows = keys.length, entries = rows + 1;
    const auto bits = static_cast<uint32_t>(std::bit_width(range));
    bool whole = false; // sort the whole 64-bit offsets without trying their prefixes
    if (bits > 32) {
        // A few prefixes tell whether sorting by prefixes is worth trying.
        const uint32_t shift = bits - 32;
        const uint64_t stride = std::max<uint64_t>(1, rows / sample_rows);
        const uint64_t sample_count = (rows - 1) / stride + 1;
        Scratch<uint32_t> sample(context, sample_count);
        for (uint64_t index = 0; index < sample_count; ++index)
            sample[index] = static_cast<uint32_t>(offset_of(load<T>(keys.values, index * stride), low) >> shift);
        uint32_t* const end = sample.data() + sample_count;
        std::sort(sample.data(), end);
        whole = std::adjacent_find(sample.data(), end) != end;
    }
    if (!whole && bucketed) {
        BufferPtr result;
        switch (rank_bucketed<T>(context, keys, low, range, bits, method, result)) {
        case Bucketed::done: return result;
        case Bucketed::tied: whole = true; break; // the library's prefix sort would give up as well
        case Bucketed::skewed: break;
        }
    }
    host::Bounds bounds;
    const unsigned pieces = host::split(rows, piece_rows, 1, bounds);
    auto places = owned(context, entries * sizeof(uint32_t));
    uint8_t* place_data = mutable_data(places.get());
    store<uint32_t>(place_data, 0, 0);
    if (!whole) {
        const uint32_t shift = bits > 32 ? bits - 32 : 0;
        auto prefixes = owned(context, entries * sizeof(uint32_t));
        uint8_t* prefix_data = mutable_data(prefixes.get());
        store<uint32_t>(prefix_data, 0, 0);
        host::for_pieces(rows, fill_rows, [&](uint64_t begin, uint64_t end) {
            for (uint64_t row = begin; row < end; ++row) {
                store<uint32_t>(prefix_data, row + 1,
                                static_cast<uint32_t>(offset_of(load<T>(keys.values, row), low) >> shift));
                store<uint32_t>(place_data, row + 1, static_cast<uint32_t>(row + 1));
            }
        });
        const Sorted sorted = sort_pairs(context, prefixes, sizeof(uint32_t), std::clamp<uint32_t>(bits, 1, 32), places,
                                         entries, route);
        prefixes.reset();
        if (!shift) return from_exact<uint32_t>(context, sorted, rows, method, route);
        if (auto result = from_prefixes<T>(context, keys, low, sorted, rows, method, route)) return result;
        // Too many prefixes tie. The positions written above serve the sort below as well.
    }
    auto offsets = owned(context, entries * sizeof(uint64_t));
    uint8_t* offset_data = mutable_data(offsets.get());
    store<uint64_t>(offset_data, 0, 0);
    parallel::run_lanes(pieces, [&](unsigned piece) {
        for (uint64_t row = bounds[piece]; row < bounds[piece + 1]; ++row) {
            store<uint64_t>(offset_data, row + 1, offset_of(load<T>(keys.values, row), low));
            if (whole) store<uint32_t>(place_data, row + 1, static_cast<uint32_t>(row + 1));
        }
    });
    const Sorted sorted = sort_pairs(context, offsets, sizeof(uint64_t), std::max<uint32_t>(bits, 1), places, entries,
                                     route);
    offsets.reset();
    return from_exact<uint64_t>(context, sorted, rows, method, route);
}

template<class T>
BufferPtr rank(ma_context* context, const host::View& keys, uint32_t method, ma_execution execution) {
    const bool metal = storage_kind(context) == MA_BUFFER_METAL;
    // The host's own sort comes first unless the GPU was asked for.
    const bool bucketed = execution != MA_EXECUTION_GPU && keys.length < bucketed_rows;
    auto sorted = [&](T low, uint64_t range) {
        if (execution != MA_EXECUTION_AUTO) return rank_sorted<T>(context, keys, low, range, method, execution, bucketed);
        if (metal) {
            try {
                return rank_sorted<T>(context, keys, low, range, method, MA_EXECUTION_GPU, bucketed);
            } catch (const Error& error) {
                if (error.status != MA_ENOTSUP) throw;
            }
        }
        return rank_sorted<T>(context, keys, low, range, method, MA_EXECUTION_CPU, bucketed);
    };
    if constexpr (sizeof(T) == 8) {
        // Keys that span at least a quarter of all 64-bit values need no exact extent: their
        // offsets from the type's smallest value order them, and the top 32 bits of those
        // offsets tell nearly all of them apart.
        if (keys.length >= 64 * sample_rows) {
            const uint64_t stride = keys.length / sample_rows;
            T low = load<T>(keys.values, 0), high = low;
            for (uint64_t row = stride; row < keys.length; row += stride) {
                const T value = load<T>(keys.values, row);
                low = std::min(low, value);
                high = std::max(high, value);
            }
            if (std::bit_width(offset_of(high, low)) >= 63) return sorted(std::numeric_limits<T>::lowest(), UINT64_MAX);
        }
    }
    const auto [low, high] = extent<T>(keys);
    const uint64_t range = offset_of(high, low);
    if (execution != MA_EXECUTION_GPU && range < narrow_bins)
        return rank_counted<T>(context, keys, low, range + 1, method);
    return sorted(low, range);
}
} // namespace

extern "C" ma_status ma_host_rank(ma_context* context, const ma_host_view* keys, const ma_host_rank_options* options,
                                  ma_execution execution, ma_buffer** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "host rank output pointer is null");
        if (execution != MA_EXECUTION_CPU && execution != MA_EXECUTION_GPU && execution != MA_EXECUTION_AUTO)
            throw Error(MA_EINVAL, "invalid execution mode");
        const host::View view = host::checked_view(keys);
        const auto& opts = checked_options(options, MA_ARROW_ABI_VERSION);
        if (opts.method > MA_RANK_ORDINAL) throw Error(MA_ENOTSUP, "unknown rank method");
        if (view.value_class == MA_HOST_FLOAT) throw Error(MA_ENOTSUP, "host rank takes integer keys");
        if (view.validity) throw Error(MA_ENOTSUP, "host rank does not take validity");
        if (view.length >= UINT32_MAX) throw Error(MA_ENOTSUP, "host rank takes fewer than 2^32 - 1 rows");
        BufferPtr result;
        if (!view.length) {
            result = owned(context, 0);
        } else {
            const bool is_signed = view.value_class == MA_HOST_SIGNED;
            switch (view.width) {
            case 1: result = is_signed ? rank<int8_t>(context, view, opts.method, execution)
                                       : rank<uint8_t>(context, view, opts.method, execution); break;
            case 2: result = is_signed ? rank<int16_t>(context, view, opts.method, execution)
                                       : rank<uint16_t>(context, view, opts.method, execution); break;
            case 4: result = is_signed ? rank<int32_t>(context, view, opts.method, execution)
                                       : rank<uint32_t>(context, view, opts.method, execution); break;
            default: result = is_signed ? rank<int64_t>(context, view, opts.method, execution)
                                        : rank<uint64_t>(context, view, opts.method, execution); break;
            }
        }
        *out = result.release();
    });
}
