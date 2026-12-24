#pragma once
// Fetches the strings of a few rows, for plans that know late which rows they want.
//
// A PLAIN page of strings has no index: finding a row means walking the lengths of all rows before
// it, so a page has to be decoded from the front. It is decoded only as far as its last wanted row.

#include "column_pages.hpp"
#include "ma/detail/parallel.hpp"

#include <atomic>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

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
    int64_t row;                 // of the page
    size_t index;                // in the result
    std::string_view text = {};  // in the decoded page
};

// The strings wanted from one page, by ascending row. That may also be a whole chunk, if chunks of the column seem to
// have one page each.
struct PageStrings {
    const MappedParquet* file;
    int column;
    std::vector<std::string>* out;
    RowRange rows;        // of the page
    uint64_t offset = 0;  // of its header in the file
    uint64_t stored = 0;  // its bytes with the header; 0 if it is not PLAIN
    std::vector<WantedString> wanted = {};

    const ChunkMeta& chunk() const noexcept { return file->stored_group(rows.group).columns[column]; }
    // Grows with the time it takes to decode up to the last wanted row.
    double work() const noexcept { return double(stored) * double(wanted.back().row + 1) / double(rows.rows); }
    void store() const {
        for (const WantedString& w : wanted) (*out)[w.index].assign(w.text);
    }
};

// Finds the wanted rows of a PLAIN page while the page is decoded from front to back.
class PageScan {
public:
    // `levels` tells whether the page starts with definition levels.
    explicit PageScan(PageStrings* task = nullptr, bool levels = false) noexcept : task_(task), started_(!levels) {}

    // Goes on with the first `size` bytes of the page. True once every wanted row was found.
    bool advance(const uint8_t* page, size_t size) noexcept {
        if (!started_ && !skip_levels(page, size)) return false;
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
    // They and the length of the first string take at least ten bytes.
    bool skip_levels(const uint8_t* page, size_t size) noexcept {
        if (size >= 10) at_ = check_v1_all_defined(page, size, task_->rows.rows);
        return started_ = at_ != 0;
    }

    PageStrings* task_;
    size_t next_ = 0;   // in the wanted rows
    int64_t row_ = 0;   // the row whose length is at `at_`
    size_t at_ = 0;
    bool started_;
};

// Looks up the strings in any page that RowGroupPages can read.
inline bool read_strings(const PageStrings& task, RowGroupPages& pages) {
    const ColumnView view = pages.get(*task.file, task.rows, task.column);
    if (!view) return false;
    std::string_view text;
    std::vector<std::string_view> labels;  // the dictionary
    labels.reserve(size_t(view.dictionary.rows));
    for (const uint8_t* at = view.dictionary.data; int64_t(labels.size()) < view.dictionary.rows; labels.push_back(text))
        if (!next_string(at, view.dictionary.end, text)) return false;
    std::vector<uint32_t> ids;
    size_t next = 0;
    int64_t begin = 0;
    for (const ColumnPart& part : view.parts) {
        const size_t first = next;
        while (next < task.wanted.size() && task.wanted[next].row < begin + part.rows) ++next;
        const auto wanted = std::span(task.wanted).subspan(first, next - first);
        if (part.plain) {
            const uint8_t* at = part.data;
            int64_t row = begin;  // the next one
            for (const WantedString& w : wanted) {
                for (; row <= w.row; ++row)
                    if (!next_string(at, part.end, text)) return false;
                (*task.out)[w.index].assign(text);
            }
        } else if (!wanted.empty()) {
            ids.resize(size_t(wanted.back().row - begin + 1));
            if (!IndexReader(part.indices()).read(ids.data(), ids.size())) return false;
            for (const WantedString& w : wanted) {
                const uint32_t id = ids[size_t(w.row - begin)];
                if (id >= labels.size()) return false;
                (*task.out)[w.index].assign(labels[id]);
            }
        }
        begin += part.rows;
    }
    return next == task.wanted.size();
}

// Takes PLAIN pages from `next_page(busy)`, which returns null when there are none left, and stores their
// wanted strings. Two pages are decoded together; `busy` tells that the lane still has another one. Those that
// turn out to be different or cannot be decoded here are added to `others`.
template <class NextPage> void scan_plain_pages(NextPage&& next_page, std::vector<const PageStrings*>& others) {
    struct Slot {
        PaddedBuffer stored, decoded;
        PageStrings* task = nullptr;
        PageScan scan;
        CompressedBlock block;
        bool found = false;
    };
    std::array<Slot, 2> slots;
    const auto close = [&](Slot& slot, bool found) {
        if (found) slot.task->store();
        else others.push_back(slot.task);
        slot.task = nullptr;
    };
    enum class Page { other, there, compressed };
    // Reads a page and says whether there is a Zstd frame to decompress or what else it is.
    const auto read = [&](Slot& slot) {
        const PageStrings& task = *slot.task;
        const MappedParquet& file = *task.file;
        uint8_t* const at = slot.stored.reserve(task.stored);
        PageHeader header;
        if (!file.pread_exact(task.offset, at, task.stored) || !parse_page_header(at, task.stored, header) ||
            !header.is_data() || header.encoding != ENC_PLAIN || header.num_values != task.rows.rows || header.num_nulls ||
            header.hdr_len + size_t(header.compressed_size) != task.stored) return Page::other;
        const bool levels = header.type == PAGE_DATA_V1 && file.column(task.column).repetition_type == 1;
        if (levels && header.def_level_encoding != ENC_RLE) return Page::other;
        uint8_t* const src = at + header.hdr_len + size_t(header.level_bytes);
        const size_t stored = size_t(header.compressed_size - header.level_bytes), size = header.value_bytes();
        slot.scan = PageScan(slot.task, levels);
        slot.found = false;
        if (!header.compressed || task.chunk().codec == CODEC_UNCOMPRESSED) {
            slot.block = {src, stored, src, size};
            return stored == size ? Page::there : Page::other;
        }
        slot.block = {src, stored, slot.decoded.reserve(size), size};
        if (task.chunk().codec == CODEC_ZSTD) return Page::compressed;
        return decompress_snappy({src, stored, slot.block.dst, size}) ? Page::there : Page::other;
    };
    // Takes the next page that needs decompressing.
    const auto open = [&](Slot& slot, bool busy) {
        while ((slot.task = next_page(busy))) {
            const Page page = read(slot);
            if (page == Page::compressed) return true;
            close(slot, page == Page::there && slot.scan.advance(slot.block.dst, slot.block.dst_len));
        }
        return false;
    };
#if defined(__aarch64__)
    zfast::decode_frames(
        [&](zfast::Lane&, zfast::Frame& out) {
            const size_t at = slots[0].task ? 1 : 0;
            Slot& slot = slots[at];
            if (!open(slot, slots[1 - at].task != nullptr)) return false;
            out = {slot.block.src, slot.block.src_len, slot.block.dst, slot.block.dst_len, 0, int64_t(at)};
            return true;
        },
        [&](const zfast::Frame& f, bool, const uint8_t*) {
            Slot& slot = slots[size_t(f.tag)];
            // libzstd writes the same bytes again, so the scan goes on where it was.
            close(slot, slot.found || (decompress_with_library(slot.block) &&
                                       slot.scan.advance(slot.block.dst, slot.block.dst_len)));
        },
        [&](const zfast::Frame& f, size_t size) noexcept {
            Slot& slot = slots[size_t(f.tag)];
            return slot.found = slot.scan.advance(f.dst, size);
        });
#else
    while (open(slots[0], false))
        close(slots[0], decompress_with_library(slots[0].block) &&
                        slots[0].scan.advance(slots[0].block.dst, slots[0].block.dst_len));
#endif
}

// The strings of one request that lie in one column chunk.
struct ChunkStrings {
    const StringGatherReq* request;
    int group;
    std::vector<WantedString> wanted;  // rows of the row group
};

// Sorts the wanted rows and assigns them to chunks.
inline bool split_by_chunk(const StringGatherReq& request, std::vector<ChunkStrings>& chunks) {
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
    int group = -1;
    int64_t begin = 0, end = 0;  // its rows
    for (const size_t i : order) {
        if (row_ids[i] >= end) {
            for (; row_ids[i] >= end; begin = std::exchange(end, end + file.stored_group(++group).num_rows)) {}
            chunks.push_back({&request, group, {}});
        }
        chunks.back().wanted.push_back({row_ids[i] - begin, i});
    }
    return true;
}

// Splits the wanted strings by page. A chunk that may be a single page is described from the footer alone.
inline bool split_by_page(const std::vector<StringGatherReq>& requests, std::vector<PageStrings>& tasks) {
    std::vector<ChunkStrings> chunks;
    std::vector<ChunkPlace> unknown;
    std::vector<bool> known;  // for each request, whether its chunks may be single pages
    for (const StringGatherReq& request : requests) {
        const size_t before = chunks.size();
        if (!split_by_chunk(request, chunks)) return false;
        const SharedPages::Chunk* const first = chunks.size() > before ? first_chunk(*request.mp, request.col) : nullptr;
        if (first && !first->good) return false;
        known.push_back(!first || first->layout.data.size() == 1);
        for (size_t i = before; !known.back() && i < chunks.size(); ++i)
            unknown.push_back({request.mp, chunks[i].group, request.col});
    }
    read_layouts(unknown);
    for (ChunkStrings& strings : chunks) {
        const StringGatherReq& request = *strings.request;
        const RowGroupView group = request.mp->stored_group(strings.group);
        const ChunkMeta& chunk = group.columns[request.col];
        PageStrings task{request.mp, request.col, request.out, {strings.group, 0, group.num_rows}};
        if (known[size_t(&request - requests.data())]) {
            if (!readable(chunk, request.mp->file_size())) return false;
            task.offset = uint64_t(chunk.data_page_offset);
            task.stored = chunk.has_dict_offset ? 0 : uint64_t(chunk.total_compressed_size);
            task.wanted = std::move(strings.wanted);
            tasks.push_back(std::move(task));
            continue;
        }
        const SharedPages::Chunk& pages = ChunkPlace{request.mp, strings.group, request.col}.pages();
        if (!pages.good) return false;
        auto page = pages.layout.data.begin();
        for (const WantedString& w : strings.wanted) {
            if (task.wanted.empty() || w.row >= page->end()) {
                if (!task.wanted.empty()) tasks.push_back(std::exchange(task, {request.mp, request.col, request.out, {}}));
                while (w.row >= page->end()) ++page;
                task.rows = {strings.group, page->first, page->header.num_values};
                task.offset = chunk_begin(chunk) + page->header_at();
                task.stored = page->header.encoding == ENC_PLAIN ? page->stored() : 0;
            }
            task.wanted.push_back({w.row - page->first, w.index});
        }
        tasks.push_back(std::move(task));
    }
    return true;
}

} // namespace gather

// Serves all requests in one parallel region. The same lanes also run other(task, pages) for each of
// `other_tasks`, after the long pages. False if a page cannot be read or a task fails.
inline bool gather_multi_strings(const std::vector<StringGatherReq>& requests, size_t other_tasks = 0,
                                 const std::function<bool(size_t, RowGroupPages&)>& other = {}) {
    std::vector<gather::PageStrings> tasks;
    if (!gather::split_by_page(requests, tasks)) return false;
    // PLAIN pages come first, those that take longest in front.
    const size_t plain = size_t(std::partition(tasks.begin(), tasks.end(), [](const gather::PageStrings& task) {
        return task.stored != 0;
    }) - tasks.begin());
    std::sort(tasks.begin(), tasks.begin() + ptrdiff_t(plain),
              [](const gather::PageStrings& a, const gather::PageStrings& b) { return a.work() > b.work(); });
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
        std::vector<const gather::PageStrings*> left;
        gather::scan_plain_pages([&](bool busy) -> gather::PageStrings* {
            size_t i = busy ? firsts : take(next_first, firsts);
            if (i == firsts) i = take(next_page, plain);
            return i == plain ? nullptr : &tasks[i];
        }, left);
        RowGroupPages pages;
        for (const gather::PageStrings* const task : left)
            if (!gather::read_strings(*task, pages)) ok = false;
        for (size_t i; (i = take(next_other, total)) != total;)
            if (!(i < tasks.size() ? gather::read_strings(tasks[i], pages) : other(i - tasks.size(), pages))) ok = false;
    });
    return ok.load();
}

} // namespace ma::parquet_scan::fast
