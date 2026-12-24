#pragma once
// Helpers for plans that filter and join tables on the CPU while decoding them.

#include "tpch_common.hpp"

#include <atomic>
#include <bit>
#include <map>
#include <mutex>
#include <numeric>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#ifdef __APPLE__
#include <pthread.h>
#include <sys/sysctl.h>
#endif

namespace ma::parquet_scan::tpch {

// Whether the calling thread is on one of the faster cores, as far as one can tell: macOS counts the
// slower ones first. It may be moved at any time.
inline bool on_fast_core() noexcept {
#ifdef __APPLE__
    static const size_t slow_cores = [] {
        int count = 0;
        size_t size = sizeof count;
        return ::sysctlbyname("hw.perflevel1.logicalcpu", &count, &size, nullptr, 0) ? size_t(0) : size_t(count);
    }();
    size_t core = 0;
    return ::pthread_cpu_number_np(&core) || core >= slow_cores;
#else
    return true;
#endif
}

// The row groups of several tables as tasks for lanes. They are taken in the given order, but the
// slower cores begin with the table `slow_first`, so that nobody has to wait for what they take.
class RowGroupQueue {
public:
    struct Table {
        const MappedParquet* file;
        std::vector<int> columns;
        bool waits = false;  // whether its rows are of no use before all tables without this are read
    };

    RowGroupQueue(std::vector<Table> tables, size_t slow_first)
        : tables_(std::move(tables)), next_(tables_.size()), slow_first_(slow_first) {
        for (const Table& table : tables_) tasks_ += table.file->num_row_groups();
    }
    // As many lanes as can have a task.
    unsigned lanes() const noexcept {
        return std::min(static_cast<unsigned>(tasks_), parallel::hardware_lanes());
    }

    // Any lane may take tasks. False if there are none left, or with `no_wait` none but those of tables
    // that wait.
    bool take(RowGroupRequest& request, bool no_wait) noexcept {
        const size_t first = on_fast_core() ? 0 : slow_first_;
        for (size_t k = 0; k < tables_.size(); ++k) {
            const size_t i = (first + k) % tables_.size();
            if (no_wait && tables_[i].waits) continue;
            const int row_groups = tables_[i].file->num_row_groups();
            if (next_[i].load(std::memory_order_relaxed) >= row_groups) continue;
            const int task = next_[i].fetch_add(1, std::memory_order_relaxed);
            if (task >= row_groups) continue;
            request = {tables_[i].file, tables_[i].file->nth(task), tables_[i].columns};
            return true;
        }
        return false;
    }
    // The same for the lanes of `wave`. The tasks of one table say nothing about how long others take.
    bool take(RowGroupRequest& request, bool no_wait, het::DecodeWave& wave) {
        wave.next(taken_, tasks_, /*alike=*/tasks_);
        return take(request, no_wait);
    }

private:
    std::vector<Table> tables_;
    std::vector<std::atomic<int>> next_;  // row group of each table
    std::atomic<int> taken_{0};           // about how many tasks, for the wave
    int tasks_ = 0;
    size_t slow_first_;
};

// Streams row groups on one of several lanes, which share `stream`. Those that are not ready once they
// are decoded are set aside. With a few of them the lane only takes tasks that wait for nothing. Once
// none is left, other lanes are finishing the last of those, and the lane waits for them. If `ok`
// becomes false, as it does when a lane fails, all lanes stop.
//   take(RowGroupRequest&, bool no_wait) -> bool            false if there is no such task
//   ready(const RowGroupRequest&) -> bool                   whether visit() has what it needs
//   visit(const RowGroupRequest&, RowGroupPages&) -> bool   false if the plan cannot go on
template <class Take, class Ready, class Visit>
void stream_when_ready(RowGroupStream<>& stream, std::atomic<bool>& ok, Take&& take, Ready&& ready, Visit&& visit) try {
    constexpr size_t kMaxEarly = 8;
    std::vector<std::pair<RowGroupRequest, RowGroupPages>> early;
    const auto visit_if_ok = [&](const RowGroupRequest& request, RowGroupPages& pages) {
        if (ok.load(std::memory_order_relaxed) && !visit(request, pages)) ok = false;
    };
    for (bool more = true; more && ok.load(std::memory_order_relaxed); early.clear()) {
        stream.run(
            [&](RowGroupRequest& request) {
                if (!ok.load(std::memory_order_relaxed)) return false;
                const bool no_wait = early.size() >= kMaxEarly;
                if (take(request, no_wait)) return true;
                if (!no_wait) more = false;
                return false;
            },
            [&](const RowGroupRequest& request, RowGroupPages& pages) {
                if (ready(request)) visit_if_ok(request, pages);
                else early.emplace_back(request, pages.take());
            });
        for (auto& [request, pages] : early) {
            while (!ready(request) && ok.load(std::memory_order_relaxed)) std::this_thread::yield();
            visit_if_ok(request, pages);
        }
    }
} catch (...) {
    ok = false;
    throw;
}

// The same with one row group after the other. A lane that has taken one finishes it before it does
// anything else, also before it prepares pages for the GPU, so that others do not wait as long. If that
// one has to wait, the lane keeps it and takes only tasks that wait for nothing until none is left.
template <class Take, class Ready, class Visit>
void load_when_ready(std::atomic<bool>& ok, Take&& take, Ready&& ready, Visit&& visit) try {
    RowGroupRequest request, kept;
    RowGroupPages pages, kept_pages;
    const auto visit_if_ok = [&](const RowGroupRequest& which, RowGroupPages& its_pages) {
        if (ok.load(std::memory_order_relaxed) && !visit(which, its_pages)) ok = false;
    };
    for (bool waits = false; ok.load(std::memory_order_relaxed);) {
        if (waits && ready(kept)) {
            waits = false;
            visit_if_ok(kept, kept_pages);
        } else if (take(request, /*no_wait=*/waits)) {
            pages.load(*request.file, request.row_group, request.columns);
            if (ready(request)) {
                visit_if_ok(request, pages);
            } else {
                kept = request;
                kept_pages = pages.take();
                waits = true;
            }
        } else if (waits) {
            // Other lanes are finishing the last of what this one waits for.
            while (!ready(kept) && ok.load(std::memory_order_relaxed)) std::this_thread::yield();
        } else {
            return;
        }
    }
} catch (...) {
    ok = false;
    throw;
}

// Lists the rows in [0, rows) that `keep` accepts, without branching on the answer. `out` needs room
// for all of them.
template <class Keep>
size_t select_rows(int64_t rows, uint32_t* out, Keep&& keep) {
    size_t count = 0;
    for (int64_t i = 0; i < rows; ++i) {
        out[count] = static_cast<uint32_t>(i);
        count += static_cast<size_t>(keep(i));
    }
    return count;
}

// For each key the place of the first of `count` ascending values that is not below it. The searches
// go on side by side, so that they wait for memory together.
template <class Key>
std::vector<uint32_t> lower_bounds(const int64_t* values, uint32_t count, const Key* keys, size_t searches) {
    std::vector<uint32_t> place(searches, 0);
    for (uint32_t left = count; left; left /= 2) {
        const uint32_t half = left - left / 2;
        for (size_t i = 0; i < searches; ++i)
            if (values[place[i] + half - 1] < int64_t(keys[i])) place[i] += half;
    }
    return place;
}

// The row group of a row.
inline int row_group_of(const MappedParquet& file, int64_t row) noexcept {
    int first = 0, last = file.num_row_groups() - 1;
    while (first < last) {
        const int middle = (first + last + 1) / 2;
        if (file.rg_offset(middle) <= row) first = middle;
        else last = middle - 1;
    }
    return first;
}

// Maps one row group of an integer column of either width with fn(int64_t).
template <class Out, class Fn>
bool read_rg_mapped_int(const MappedParquet& file, int row_group, int column, Out* out, RowGroupPages& pages, Fn&& fn) {
    if (file.column(column).physical_type == PT_INT32)
        return read_rg_mapped_i32(file, row_group, column, out, pages, [&](int32_t value) { return fn(int64_t(value)); });
    return read_rg_mapped_i64(file, row_group, column, out, pages, [&](int64_t value, bool&) { return fn(value); });
}

// A set of keys from 0 to `last`. Lanes may add keys at the same time.
class KeySet {
public:
    explicit KeySet(uint64_t last) : words_(last / 64 + 2) {}

    // False if the key was there already. It must not be above the last one.
    bool add(uint64_t key) noexcept {
        const uint64_t bit = uint64_t(1) << (key % 64);
        return !(std::atomic_ref<uint64_t>(words_[key / 64]).fetch_or(bit, std::memory_order_relaxed) & bit);
    }
    // For any number: those above the last key find the empty word at the end.
    bool holds(uint64_t key) const noexcept {
        return words_[std::min<uint64_t>(key / 64, words_.size() - 1)] >> (key % 64) & 1;
    }

    // Counts the keys, once all are there. Then place() is the number of smaller keys in the set.
    uint32_t enumerate() {
        before_.resize(words_.size());
        uint32_t count = 0;
        for (size_t i = 0; i < words_.size(); ++i)
            before_[i] = std::exchange(count, count + static_cast<uint32_t>(std::popcount(words_[i])));
        return count;
    }
    uint32_t place(uint64_t key) const noexcept {
        const uint64_t smaller = words_[key / 64] & ((uint64_t(1) << (key % 64)) - 1);
        return before_[key / 64] + static_cast<uint32_t>(std::popcount(smaller));
    }

private:
    std::vector<uint64_t> words_;
    std::vector<uint32_t> before_;
};

// These fill the entry of a key that has one row at most. False if it is filled already: two rows with
// one key would each need a row of the join. Lanes may do this at the same time.
template <class T>
bool set_once(T& entry, std::type_identity_t<T> value) noexcept {  // other than 0
    return !std::atomic_ref<T>(entry).exchange(value, std::memory_order_relaxed);
}
inline bool set_bit_once(uint32_t* bits, uint64_t key) noexcept {
    const uint32_t bit = uint32_t(1) << (key % 32);
    return !(std::atomic_ref<uint32_t>(bits[key / 32]).fetch_or(bit, std::memory_order_relaxed) & bit);
}

// Whether the keys of a table are all different and from 0 to `last`.
inline bool distinct_keys(const MappedParquet& file, int column, uint64_t last) {
    KeySet seen(last);
    const int row_groups = file.num_row_groups();
    std::atomic<int> next{0};
    std::atomic<bool> ok{true};
    RowGroupStream<> stream;
    parallel::run_lanes(std::min(static_cast<unsigned>(row_groups), parallel::hardware_lanes()), [&](unsigned) {
        std::vector<int64_t> copy;
        stream.run(
            [&](RowGroupRequest& request) {
                const int task = next.fetch_add(1, std::memory_order_relaxed);
                if (task >= row_groups || !ok.load(std::memory_order_relaxed)) return false;
                request = {&file, file.nth(task), {&column, 1}};
                return true;
            },
            [&](const RowGroupRequest& request, RowGroupPages& pages) {
                const int64_t rows = file.row_group(request.row_group).num_rows;
                const int64_t* keys = nullptr;
                bool good = open_rg_i64_view(file, request.row_group, column, keys, copy, pages);
                for (int64_t i = 0; good && i < rows; ++i) good = uint64_t(keys[i]) <= last && seen.add(uint64_t(keys[i]));
                if (!good) ok = false;
            });
    });
    return ok.load();
}

// Numbers labels in the order in which they turn up, the same for all lanes.
class LabelNumbers {
public:
    static constexpr size_t kMax = 4096;
    static constexpr uint16_t kNone = UINT16_MAX;  // not the number of any label

    // Numbers the labels in the column's first dictionary, which are often all there are. Lanes find
    // these without a lock. Must not run at the same time as get().
    void prepare(const MappedParquet& file, int column) {
        DecodedPage page;
        if (!file.stored_groups() || !read_dictionary(file, 0, column, page)) return;
        const uint8_t* at = page.part.data;
        std::string_view label;
        for (int64_t i = 0; i < page.part.rows && known_.size() < kMax && next_string(at, page.part.end, label); ++i)
            known_.try_emplace(std::string(label), static_cast<uint16_t>(known_.size()));
    }

    uint16_t get(std::string_view label) {
        if (const auto known = known_.find(label); known != known_.end()) return known->second;
        std::lock_guard lock(mutex_);
        if (const auto other = others_.find(label); other != others_.end()) return other->second;
        const size_t number = known_.size() + others_.size();
        if (number == kMax) throw Error(MA_ENOTSUP, "too many different labels");
        return others_.emplace(label, static_cast<uint16_t>(number)).first->second;
    }

    // All labels in ascending order, and the place of each number among them.
    std::vector<std::string> sorted(std::vector<uint32_t>& place) const {
        Numbers all = known_;
        all.insert(others_.begin(), others_.end());
        std::vector<std::string> labels;
        place.resize(all.size());
        for (const auto& [label, number] : all) {
            place[number] = static_cast<uint32_t>(labels.size());
            labels.push_back(label);
        }
        return labels;
    }

private:
    using Numbers = std::map<std::string, uint16_t, std::less<>>;
    Numbers known_;
    std::mutex mutex_;
    Numbers others_;  // needs mutex_
};

// A string column in memory, for looking up single rows. Lanes may add different row groups at the
// same time.
class StringColumn {
public:
    StringColumn(const MappedParquet& file, int column)
        : file_(&file), column_(column), groups_(static_cast<size_t>(file.num_row_groups())) {}

    int column() const noexcept { return column_; }

    // Keeps the pages of one row group. False if they are damaged or of another kind.
    bool add(int row_group, RowGroupPages& pages) {
        const ColumnView view = pages.get(*file_, row_group, column_);
        if (!view || file_->column(column_).physical_type != PT_BYTE_ARRAY) return false;
        Group& group = groups_[static_cast<size_t>(row_group)];
        if (!add_strings(view.dictionary, group)) return false;
        // Without a dictionary and other pages, the number of a string is that of its row.
        const bool labels = view.parts.size() > 1 || view.dictionary.rows;
        if (labels) group.label.resize(static_cast<size_t>(file_->row_group(row_group).num_rows));
        uint32_t* label = group.label.data();
        for (const ColumnPart& part : view.parts) {
            const auto first = static_cast<uint32_t>(group.places.size()) * kStep;
            if (part.plain) {
                if (!add_strings(part, group)) return false;
                if (labels) std::iota(label, label + part.rows, first);
            } else if (!map_each(part.indices(), static_cast<uint32_t>(view.dictionary.rows), label, part.rows,
                                 [](uint32_t index) { return index; })) {
                return false;
            }
            label += labels ? part.rows : 0;
        }
        group.pages = pages.take();
        return true;
    }

    // Valid as long as this object. All row groups must be there.
    std::string_view operator[](int64_t row) const noexcept {
        const int row_group = row_group_of(*file_, row);
        const Group& group = groups_[static_cast<size_t>(row_group)];
        size_t string = static_cast<size_t>(row - file_->rg_offset(row_group));
        if (!group.label.empty()) string = group.label[string];
        const uint8_t* at = group.places[string / kStep];
        for (size_t i = string % kStep; i; --i) at += 4 + load_u32(at);
        return {reinterpret_cast<const char*>(at + 4), load_u32(at)};
    }

private:
    static constexpr uint32_t kStep = 64;
    struct Group {
        RowGroupPages pages;
        // All strings are numbered, those of the dictionary first. Each page starts with a multiple of kStep.
        std::vector<const uint8_t*> places;  // of every kStep-th string, with its length in front
        std::vector<uint32_t> label;         // the string of each row, or empty if they have the same numbers
    };

    static bool add_strings(const ColumnPart& part, Group& group) {
        const uint8_t* at = part.data;
        std::string_view text;
        for (int64_t i = 0; i < part.rows; ++i) {
            if (i % kStep == 0) group.places.push_back(at);
            if (!next_string(at, part.end, text)) return false;
        }
        return at == part.end;
    }

    const MappedParquet* file_;
    int column_;
    std::vector<Group> groups_;
};

} // namespace ma::parquet_scan::tpch
