#pragma once
// Fetches the strings of a few rows, for plans that know late which rows they want.
//
// A PLAIN page of strings has no index: finding a row means walking the lengths of all rows before
// it, so a page has to be decoded from the front. It is decoded only as far as its last wanted row.

#include "column_pages.hpp"
#include "ma/detail/parallel.hpp"

#include <atomic>
#include <functional>
#include <string>
#include <string_view>

namespace ma::parquet_scan::fast {

// (*out)[i] becomes the string of row (*row_ids)[i], counted over the whole file.
struct StringGatherReq {
    const MappedParquet* mp;
    int col;
    const std::vector<int64_t>* row_ids;
    std::vector<std::string>* out;
};

namespace gather {

struct WantedString {
    int64_t row;                // in the row group
    size_t index;               // in the result
    std::string_view text = {};  // in the decoded page
};

// The strings wanted from one column chunk, by ascending row.
struct ChunkStrings {
    const MappedParquet* file;
    int row_group, column;
    std::vector<std::string>* out;
    std::vector<WantedString> wanted;

    const ChunkMeta& chunk() const noexcept { return file->row_group(row_group).columns[column]; }
    int64_t rows() const noexcept { return file->row_group(row_group).num_rows; }
    // Grows with the time it takes to decode up to the last wanted row.
    double work() const noexcept {
        return double(chunk().total_compressed_size) * double(wanted.back().row + 1) / double(rows());
    }
    void store() const {
        for (const WantedString& w : wanted) (*out)[w.index].assign(w.text);
    }
};

// Finds the wanted rows of a PLAIN page while the page is decoded from front to back.
class PageScan {
public:
    explicit PageScan(ChunkStrings* task = nullptr) noexcept : task_(task) {}

    // Goes on with the first `size` bytes of the page. True once every wanted row was found.
    bool advance(const uint8_t* page, size_t size) noexcept {
        if (!started_ && !start(page, size)) return false;
        for (std::vector<WantedString>& wanted = task_->wanted; next_ < wanted.size(); ++next_) {
            const int64_t row = wanted[next_].row;
            for (; row_ < row && at_ + 4 <= size; ++row_) at_ += 4 + size_t(load_u32(page + at_));
            if (at_ + 4 > size) return false;
            const size_t length = load_u32(page + at_);
            if (length > size - at_ - 4) return false;
            wanted[next_].text = {reinterpret_cast<const char*>(page + at_ + 4), length};
        }
        return true;
    }

private:
    // Skips the definition levels. They and the length of the first string take at least ten bytes.
    bool start(const uint8_t* page, size_t size) noexcept {
        if (task_->file->column(task_->column).repetition_type == 1) {
            if (size < 10) return false;
            at_ = check_v1_all_defined(page, size, task_->rows());
            if (!at_) return false;
        }
        return started_ = true;
    }

    ChunkStrings* task_;
    size_t next_ = 0;   // in the wanted rows
    int64_t row_ = 0;   // the row whose length is at `at_`
    size_t at_ = 0;
    bool started_ = false;
};

// Takes pages from `next_page(busy)`, which returns null when there are none left, and stores their
// wanted strings. Two pages are decoded together; `busy` tells that the lane still has another one.
template <class NextPage> bool scan_plain_pages(NextPage&& next_page) {
    struct Slot {
        PaddedBuffer stored, decoded;
        ChunkStrings* task = nullptr;
        PageScan scan;
        ZstdFrame frame{};
        bool found = false;
    };
    std::array<Slot, 2> slots;
    bool good = true;
    // Takes the next page that needs decoding.
    auto open = [&](Slot& slot, bool busy) {
        while (good && (slot.task = next_page(busy))) {
            const ChunkStrings& task = *slot.task;
            PageHeader header;
            const uint8_t* const src = read_plain_page(*task.file, task.row_group, task.column, slot.stored, header);
            if (!src) {
                good = false;
                break;
            }
            slot.scan = PageScan(slot.task);
            slot.found = false;
            const size_t src_len = size_t(header.compressed_size), raw_len = size_t(header.uncompressed_size);
            if (task.chunk().codec == CODEC_ZSTD) {
                slot.frame = {src, src_len, slot.decoded.reserve(raw_len), raw_len};
                return true;
            }
            if (src_len != raw_len || !slot.scan.advance(src, raw_len)) good = false;
            else task.store();
        }
        slot.task = nullptr;
        return false;
    };
    auto close = [&](Slot& slot) {
        // libzstd writes the same bytes again, so the scan goes on where it was.
        if (!slot.found)
            slot.found = decompress_with_library(slot.frame) && slot.scan.advance(slot.frame.dst, slot.frame.dst_len);
        if (slot.found) slot.task->store();
        else good = false;
        slot.task = nullptr;
    };
#if defined(__aarch64__)
    zfast::decode_frames(
        [&](zfast::Lane&, zfast::Frame& out) {
            const size_t at = slots[0].task ? 1 : 0;
            Slot& slot = slots[at];
            if (!open(slot, slots[1 - at].task != nullptr)) return false;
            out = {slot.frame.src, slot.frame.src_len, slot.frame.dst, slot.frame.dst_len, 0, int64_t(at)};
            return true;
        },
        [&](const zfast::Frame& f, bool, const uint8_t*) { close(slots[size_t(f.tag)]); },
        [&](const zfast::Frame& f, size_t size) noexcept {
            Slot& slot = slots[size_t(f.tag)];
            return slot.found = slot.scan.advance(f.dst, size);
        });
#else
    while (open(slots[0], false)) close(slots[0]);
#endif
    return good;
}

inline bool read_dictionary_strings(const ChunkStrings& task, RowGroupPages& pages) {
    DictChunkView view{};
    if (!open_dict_chunk(*task.file, task.row_group, task.column, pages, view)) return false;
    std::vector<std::string_view> labels;
    labels.reserve(size_t(view.dict_count));
    const uint8_t* at = view.dict_data;
    const uint8_t* const end = at + view.dict_size;
    for (int32_t k = 0; k < view.dict_count; ++k) {
        if (end - at < 4) return false;
        const size_t length = load_u32(at);
        at += 4;
        if (size_t(end - at) < length) return false;
        labels.emplace_back(reinterpret_cast<const char*>(at), length);
        at += length;
    }
    std::vector<uint32_t> codes(size_t(1) << view.bit_width, 0), ids(size_t(task.rows()));
    for (int32_t k = 0; k < view.dict_count; ++k) codes[size_t(k)] = uint32_t(k);
    if (!map_indices(view.bit_width, view.idx_data, view.idx_end, codes.data(), uint32_t(view.dict_count), ids.data(),
                     task.rows())) return false;
    for (const WantedString& w : task.wanted) (*task.out)[w.index].assign(labels[ids[size_t(w.row)]]);
    return true;
}

// Appends one task per column chunk that has wanted rows.
inline bool split_by_chunk(const StringGatherReq& request, std::vector<ChunkStrings>& tasks) {
    const MappedParquet& file = *request.mp;
    const std::vector<int64_t>& row_ids = *request.row_ids;
    request.out->assign(row_ids.size(), std::string{});
    if (row_ids.empty()) return true;
    if (file.column(request.col).physical_type != PT_BYTE_ARRAY || file.column(request.col).repetition_type == 2)
        return false;
    std::vector<size_t> order(row_ids.size());
    for (size_t i = 0; i < order.size(); ++i) {
        if (row_ids[i] < 0 || row_ids[i] >= file.num_rows()) return false;
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return row_ids[a] < row_ids[b]; });
    int row_group = 0;
    bool open = false;
    for (const size_t i : order) {
        while (row_ids[i] >= file.rg_offset(row_group) + file.row_group(row_group).num_rows) {
            ++row_group;
            open = false;
        }
        if (!open) tasks.push_back({request.mp, row_group, request.col, request.out, {}});
        open = true;
        tasks.back().wanted.push_back({row_ids[i] - file.rg_offset(row_group), i});
    }
    return true;
}

} // namespace gather

// Serves all requests in one parallel region. The same lanes also run other(task, pages) for each of
// `other_tasks`, after the long pages. False if a page cannot be read or a task fails.
inline bool gather_multi_strings(const std::vector<StringGatherReq>& requests, size_t other_tasks = 0,
                                 const std::function<bool(size_t, RowGroupPages&)>& other = {}) {
    std::vector<gather::ChunkStrings> tasks;
    for (const StringGatherReq& request : requests)
        if (!gather::split_by_chunk(request, tasks)) return false;
    // PLAIN pages come first, those that take longest in front.
    const size_t plain = size_t(std::partition(tasks.begin(), tasks.end(), [](const gather::ChunkStrings& task) {
        return !task.chunk().has_dict_offset;
    }) - tasks.begin());
    std::sort(tasks.begin(), tasks.begin() + ptrdiff_t(plain),
              [](const gather::ChunkStrings& a, const gather::ChunkStrings& b) { return a.work() > b.work(); });
    const size_t total = tasks.size() + other_tasks;
    const size_t lanes = std::min<size_t>(total, detail::parallel::hardware_lanes());
    // Every lane gets one page before any lane gets a second.
    const size_t firsts = std::min(plain, lanes);
    std::atomic<size_t> next_first{0}, next_page{firsts}, next_other{plain};
    std::atomic<bool> ok{true};
    detail::parallel::run_lanes(unsigned(lanes), [&](unsigned) {
        auto take = [&](std::atomic<size_t>& next, size_t end) {
            const size_t i = ok.load(std::memory_order_relaxed) ? next.fetch_add(1, std::memory_order_relaxed) : end;
            return std::min(i, end);
        };
        const bool good = gather::scan_plain_pages([&](bool busy) -> gather::ChunkStrings* {
            size_t i = busy ? firsts : take(next_first, firsts);
            if (i == firsts) i = take(next_page, plain);
            return i == plain ? nullptr : &tasks[i];
        });
        if (!good) ok = false;
        RowGroupPages pages;
        for (size_t i; (i = take(next_other, total)) != total;)
            if (!(i < tasks.size() ? gather::read_dictionary_strings(tasks[i], pages) : other(i - tasks.size(), pages)))
                ok = false;
    });
    return ok.load();
}

} // namespace ma::parquet_scan::fast
