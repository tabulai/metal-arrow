#pragma once
// Decodes whole columns of plain, Zstd-compressed Parquet pages with the CPU
// and the GPU together.
//
// Columns that are stored in other ways take part, too, but only the CPU decodes them.
//
// A DecodeWave holds the pages of all columns a query needs in one queue. Its
// threads first unpack entropy tables and literals for some pages, so that the
// GPU can rebuild them, then run the caller's own work, then decode pages from
// the other end of the queue. Nobody waits until the queue is empty, and the
// GPU's share is chosen so that both sides finish together.

#include "column_pages.hpp"
#include "zstd_entropy.hpp"
#include "zstd_fast.hpp"
#include "ma/detail/parallel.hpp"

#ifdef MA_ENABLE_METAL
#include "../kernels/zstd_decode.h"
#include "../runtime/gpu_support.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <tuple>
#include <vector>

namespace ma::parquet_scan::het {

using namespace fast;

// Rows of one column chunk with fixed-width values: those of a page of plain, Zstd-compressed values, or some that
// only the general reader can decode.
struct PageJob {
    const MappedParquet* file = nullptr;
    uint64_t offset = 0;      // of the page header; the Zstd frame follows it
    uint32_t stored = 0;      // bytes of both in the file; 0 if the general reader has to decode these rows
    uint32_t bytes = 0;       // of decoded values, without definition levels
    uint32_t page_bytes = 0;  // roughly, of the pages behind these rows once they are decompressed
    int64_t rows = 0;
    uint8_t* host = nullptr;  // where the values go
    uint64_t gpu = 0;         // the same place for kernels; 0 keeps the page on the CPU
    bool optional = false;    // the page starts with definition levels
    int row_group = 0;        // as it is stored
    int column = 0;
    int64_t first = 0;        // row of the row group

    RowRange range() const noexcept { return {row_group, first, rows}; }
};

// Where the values of a column go. They are `width` bytes wide.
struct Destination {
    size_t width = 0;
    uint8_t* host = nullptr;
    uint64_t gpu = 0;  // the same place for kernels, or 0
};

// Describes some rows for the general reader.
inline PageJob general_job(const MappedParquet& mp, const RowRange& rows, int column, const Destination& to) noexcept {
    PageJob job;
    job.file = &mp;
    job.bytes = job.page_bytes = uint32_t(uint64_t(rows.rows) * to.width);
    job.rows = rows.rows;
    job.host = to.host + uint64_t(mp.first_row(rows)) * to.width;
    job.row_group = rows.group;
    job.column = column;
    job.first = rows.first;
    return job;
}

// Definition levels of a version 1 page without nulls: a length, one run header and the level.
inline uint32_t level_bytes(int64_t rows) noexcept {
    uint32_t bytes = 4 + 1 + 1;
    for (uint64_t run = uint64_t(rows) * 2; run >= 128; run >>= 7) ++bytes;
    return bytes;
}

// Describes a page of `stored` bytes with its header at `offset`, or leaves it to the general reader if it is too large.
// `levels` tells whether it starts with definition levels.
inline PageJob page_job(const MappedParquet& mp, const RowRange& rows, int column, const Destination& to, uint64_t offset,
                        uint64_t stored, bool levels) noexcept {
    constexpr uint64_t limit = 1 << 30;
    PageJob job = general_job(mp, rows, column, to);
    if (uint64_t(rows.rows) > limit / to.width || stored > limit) return job;
    job.offset = offset;
    job.stored = uint32_t(stored);
    job.gpu = to.gpu ? to.gpu + uint64_t(mp.first_row(rows)) * to.width : 0;
    job.optional = levels;
    return job;
}

// Describes a whole chunk from the footer alone, as one page if it can be one.
inline PageJob page_job(const MappedParquet& mp, int row_group, int column, size_t width, uint8_t* host,
                        uint64_t gpu_base) noexcept {
    const RowGroupView group = mp.stored_group(row_group);
    const ChunkMeta& chunk = group.columns[column];
    const ColumnMeta& schema = mp.column(column);
    const RowRange rows{row_group, 0, group.num_rows};
    const Destination to{width, host, gpu_base};
    if (rows.rows <= 0 || chunk.has_dict_offset || chunk.codec != CODEC_ZSTD || chunk.data_page_offset < 0 ||
        chunk.total_compressed_size <= 0 || schema.repetition_type < 0 || schema.repetition_type > 1 ||
        schema.physical_type == PT_FIXED_LEN_BYTE_ARRAY) return general_job(mp, rows, column, to);
    return page_job(mp, rows, column, to, uint64_t(chunk.data_page_offset), uint64_t(chunk.total_compressed_size),
                    schema.repetition_type == 1);
}

// Splits columns into jobs.
class JobList {
public:
    // False if the first pages of the column show that nothing here can read it.
    bool add(const MappedParquet& file, int column, const Destination& to) {
        Column added{&file, column, to};
        if (value_width(file.column(column)) != to.width) return false;
        const SharedPages::Chunk* const first = first_chunk(file, column);
        if (!first) return true;
        if (!first->good) return false;
        const ChunkLayout& layout = first->layout;
        size_t bytes = layout.has_dictionary ? layout.dictionary.header.value_bytes() : 0;
        for (const PagePlace& page : layout.data) {
            if (page.header.num_nulls || (page.header.encoding != ENC_PLAIN && !layout.has_dictionary)) return false;
            bytes += page.header.value_bytes();
        }
        added.page_bytes = double(bytes) / double(layout.data.back().end());
        added.one_page = layout.data.size() == 1;
        added.version2 = layout.data.front().header.type == PAGE_DATA_V2;
        columns_.push_back(added);
        return true;
    }

    std::vector<PageJob> build() const {
        std::vector<ChunkPlace> unknown;
        each_chunk([&](const Column& column, const RowRange& rows) {
            if (!column.one_page && may_have_jobs(column, rows)) unknown.push_back({column.file, rows.group, column.column});
        });
        read_layouts(unknown);
        std::vector<PageJob> jobs;
        each_chunk([&](const Column& column, const RowRange& rows) {
            if (!may_have_jobs(column, rows)) add_general(column, rows, jobs);
            else if (column.one_page) add_chunk(column, rows, jobs);
            else add_pages(column, rows, jobs);
        });
        return jobs;
    }

private:
    static constexpr int64_t kMostRows = 128 << 10, kRows = 64 << 10;  // of a job for the general reader

    struct Column {
        const MappedParquet* file;
        int column;
        Destination to;
        // As in the first chunk.
        double page_bytes = 0;  // for each row
        bool one_page = false, version2 = false;
    };

    template <class Fn> void each_chunk(Fn&& fn) const {
        for (const Column& column : columns_)
            for (int group = 0; group < column.file->stored_groups(); ++group)
                if (const int64_t rows = column.file->stored_group(group).num_rows) fn(column, RowRange{group, 0, rows});
    }
    // Whether a chunk has pages with a codec and a type for which there are jobs.
    static bool may_have_jobs(const Column& column, const RowRange& rows) noexcept {
        return column.file->column(column.column).physical_type != PT_FIXED_LEN_BYTE_ARRAY &&
               column.file->stored_group(rows.group).columns[column.column].codec == CODEC_ZSTD;
    }

    static void add_chunk(const Column& column, const RowRange& rows, std::vector<PageJob>& jobs) {
        PageJob job = page_job(*column.file, rows.group, column.column, column.to.width, column.to.host, column.to.gpu);
        if (!job.stored) return add_general(column, rows, jobs);
        job.optional = job.optional && !column.version2;
        jobs.push_back(job);
    }

    static void add_pages(const Column& column, const RowRange& rows, std::vector<PageJob>& jobs) {
        const MappedParquet& file = *column.file;
        const SharedPages::Chunk& pages = ChunkPlace{&file, rows.group, column.column}.pages();
        if (!pages.good) return add_general(column, rows, jobs);
        const size_t begin = chunk_begin(file.stored_group(rows.group).columns[column.column]);
        int64_t from = 0;  // the first row that has no job yet
        for (const PagePlace& page : pages.layout.data) {
            const PageHeader& header = page.header;
            const bool levels = file.column(column.column).repetition_type == 1 && header.type == PAGE_DATA_V1;
            const size_t bytes = size_t(header.num_values) * column.to.width + (levels ? level_bytes(header.num_values) : 0);
            if (header.encoding != ENC_PLAIN || !header.compressed || header.value_bytes() != bytes) continue;
            if (from < page.first) add_general(column, {rows.group, from, page.first - from}, jobs);
            from = page.end();
            jobs.push_back(page_job(file, {rows.group, page.first, header.num_values}, column.column, column.to,
                                    begin + page.header_at(), page.stored(), levels));
        }
        if (from < rows.rows) add_general(column, {rows.group, from, rows.rows - from}, jobs);
    }

    static void add_general(const Column& column, const RowRange& rows, std::vector<PageJob>& jobs) {
        const int64_t step = rows.rows > kMostRows ? kRows : rows.rows;
        for (int64_t first = 0; first < rows.rows; first += step) {
            jobs.push_back(general_job(*column.file, {rows.group, rows.first + first, std::min(step, rows.rows - first)},
                                       column.column, column.to));
            jobs.back().page_bytes = uint32_t(std::min(column.page_bytes * double(jobs.back().rows), double(UINT32_MAX)));
        }
    }

    std::vector<Column> columns_;
};

// Where the frame starts in what a job reads, and what it decodes to.
struct PageFrame {
    size_t start = 0, stored = 0, raw = 0;
    uint32_t strip = 0;  // bytes of definition levels before the values
};

// Reads a page into `at` and checks that it is the one its job describes.
inline bool read_page(const PageJob& job, uint8_t* at, PageFrame& out) noexcept {
    if (!job.stored || !job.file->pread_exact(job.offset, at, job.stored)) return false;
    PageHeader head;
    if (!parse_page_header(at, job.stored, head) || !head.is_data() || head.num_values != job.rows || head.num_nulls ||
        head.encoding != ENC_PLAIN || !head.compressed || head.hdr_len + size_t(head.compressed_size) != job.stored ||
        head.value_bytes() < job.bytes) return false;
    out = {head.hdr_len + size_t(head.level_bytes), size_t(head.compressed_size - head.level_bytes), head.value_bytes(),
           uint32_t(head.value_bytes() - job.bytes)};
    return job.optional ? out.strip >= 6 && out.strip <= 10 && head.def_level_encoding == ENC_RLE : out.strip == 0;
}

// Decodes one page with libzstd, for the frames that the tuned decoders refuse.
inline bool decode_page(const PageJob& job, std::vector<uint8_t>& stored, std::vector<uint8_t>& raw) {
    if (stored.size() < job.stored) stored.resize(job.stored);
    PageFrame frame;
    if (!read_page(job, stored.data(), frame)) return false;
    if (raw.size() < frame.raw) raw.resize(frame.raw);
    const size_t size = ZSTD_decompressDCtx(thread_dctx(), raw.data(), frame.raw, stored.data() + frame.start, frame.stored);
    if (ZSTD_isError(size) || size != frame.raw) return false;
    if (job.optional && check_v1_all_defined(raw.data(), size, job.rows) != frame.strip) return false;
    std::memcpy(job.host, raw.data() + frame.strip, job.bytes);
    return true;
}

#ifdef MA_ENABLE_METAL

// Uses the pages of a wave while others are still being decoded.
class PageFollower {
public:
    virtual ~PageFollower() = default;
    // A lane has decoded the rows of a job, whose values are in its cache.
    virtual void decoded(unsigned lane, const PageJob& job) = 0;
    // The GPU got these pages, and kernels that wait for `done` can read them. A page that the GPU
    // cannot decode has other bytes at that point and reaches decoded() later.
    virtual void submitted(std::vector<const PageJob*> jobs, std::shared_ptr<detail::gpu::Fence> done) = 0;
};

class DecodeWave {
public:
    // Reads the rows of a job that is not a single plain page, whatever the others in the file are. Any thread may
    // call it, each with pages of its own.
    using General = std::function<bool(const PageJob&, RowGroupPages&)>;

    // `outputs` holds the buffers behind PageJob::gpu. `other_us` estimates the caller's own work, in
    // microseconds with every core busy, so that the GPU gets its fair share. It counts until enough
    // tasks have been timed.
    DecodeWave(ma_context* context, std::vector<PageJob> jobs, const std::vector<MTL::Buffer*>& outputs,
               double other_us, General general)
        : context_(context), jobs_(std::move(jobs)), general_(std::move(general)), other_us_(other_us) {
        order_pages(!outputs.empty() && detail::storage_kind(context) == MA_BUFFER_METAL);
        if (gpu_pages_) {
            detail::gpu::require_gpu(context_, 1);
            residency_.emplace(outputs);
        }
    }
    DecodeWave(const DecodeWave&) = delete;
    DecodeWave& operator=(const DecodeWave&) = delete;

    // Tells `follower` about every page. Call this before run(). The follower must outlive the wave.
    void set_follower(PageFollower& follower) { follower_ = &follower; }
    // All jobs, among them those that the follower hears of.
    std::span<const PageJob> jobs() const noexcept { return jobs_; }

    // Runs body(lane) for each lane in [0, lanes). Its threads prepare pages for the GPU first and
    // decode pages afterwards. Pass `more` if other regions follow: this one then ends early, after
    // preparing no more than one batch.
    template <class Body>
    void run(unsigned lanes, Body&& body, bool more = false) {
        if (gpu_pages_) {
            std::lock_guard lock(mutex_);
            if (!open_.load(std::memory_order_relaxed)) open_batch();
        }
        body_lanes_.store(std::max(lanes, 1u), std::memory_order_relaxed);
        tasks_timed_ = 0;
        const unsigned for_pages = unsigned(std::min<size_t>(pages_left_.load(), detail::parallel::hardware_lanes()));
        detail::parallel::run_lanes(std::max(lanes, for_pages), [&](unsigned lane) {
            task_timer() = {};
            if (more) prepare_open();
            else poll();
            if (lane < lanes) body(lane);
            if (!more) decode_pages(lane);
        });
    }

    // Clears memory with all threads.
    void zero(void* at, size_t bytes) {
        const unsigned lanes = bytes < (2u << 20) ? 1 : detail::parallel::hardware_lanes();
        run(lanes, [&](unsigned lane) {
            const size_t first = bytes / lanes * lane, end = lane + 1 == lanes ? bytes : bytes / lanes * (lane + 1);
            std::memset(static_cast<uint8_t*>(at) + first, 0, end - first);
        }, /*more=*/true);
    }

    // The next task of a shared counter; the caller stops at `tasks`. Bodies take their tasks here so
    // that the GPU does not run dry in the meantime. The time of tasks from number `alike` on says how
    // long the rest will take.
    int next(std::atomic<int>& counter, int tasks, int alike = 0) {
        Timer& timer = task_timer();
        if (timer.since) add_task_time(now_us() - timer.since, timer.alike);
        poll();
        const int task = counter.fetch_add(1, std::memory_order_relaxed);
        tasks_left_.store(std::max(0, tasks - task), std::memory_order_relaxed);
        timer = {now_us(), task >= alike};
        return task;
    }

    // Prepares pages if the GPU can take some.
    void poll() {
        while (!gpu_drained_.load(std::memory_order_relaxed)) {
            Batch* const batch = prepare_open();
            if (now_us() < next_check_.load(std::memory_order_relaxed)) return;
            std::lock_guard lock(mutex_);
            // Another thread may have opened a batch while this one waited.
            if (open_.load(std::memory_order_relaxed) == batch && !open_batch()) return;
        }
    }

    // Decodes pages until none is left. A body calls this if it has work that should come later.
    void decode(unsigned lane) { decode_pages(lane); }
    // Whether the GPU got pages. They are only checked in finish().
    bool uses_gpu() {
        std::lock_guard lock(mutex_);
        return !batches_.empty();
    }

    // Decodes what is left and checks the GPU's pages. False if a page could not be read.
    bool finish() {
        do {
            if (pages_left_.load()) run(0, [](unsigned) {});
            for (auto& batch : batches_) settle(*batch);
        } while (pages_left_.load() && !failed_.load());
        if (!batches_.empty()) detail::record_gpu(context_, 1, 0, 0, 0);
        return !failed_.load();
    }

private:
    // Microseconds that a page takes, measured on an M4 Max with 512 KiB pages while both sides were busy:
    // `cpu` to decode it and `prepare` to hand it to the GPU, with every core busy, and `gpu` to rebuild
    // it there. Pages that compress well hold fewer sequences. The general reader also has to look up values.
    struct Cost {
        double cpu, gpu, prepare;
        explicit Cost(const PageJob& job) noexcept {
            const double pages = job.bytes / 524288.0, ratio = double(job.stored) / std::max(job.bytes, 1u);
            cpu = job.stored ? pages * std::min(13.0, 2 + 100 * ratio) : pages * 1.5 + job.page_bytes / 524288.0 * 13.0;
            gpu = pages * std::min(15.0, 10 + 50 * ratio);
            prepare = pages * (0.3 + 8 * ratio);
        }
    };
    // The GPU has a batch ready this long after it could have started on the next one, because most of a
    // page has to be rebuilt in order.
    static constexpr double kGpuLatency = 5600;     // of 512 KiB pages
    static constexpr double kGpuWakeUp = 2500;      // more for the first batch
    static constexpr double kAhead = 10000;         // the GPU needs no more pages while it has work for so long
    static constexpr double kSettled = 8000;        // time of the lanes that a measured speed must outweigh
    static constexpr double kRecheck = 300;         // before asking again whether the GPU needs pages
    static constexpr uint32_t kMinPages = 32;
    static constexpr uint32_t kMinMorePages = 160;  // for batches after the first
    static constexpr uint32_t kMaxPages = 400;
    // Larger pages stay with the CPU. One SIMD group rebuilds a page from front to back. If every word repeats the one
    // before, it needs up to a second for this many bytes, and the screen stands still during a command of many seconds.
    static constexpr uint32_t kMaxPageBytes = 4 << 20;
    static constexpr uint64_t kMaxStored = 128 << 20;
    static constexpr uint32_t kMaxInFlight = 6;
    static constexpr int kTasks = 32;               // of the caller, to average their time over
    // Smaller scratch buffers share an allocation, and Metal orders batches that share one.
    static constexpr uint64_t kOwnAllocation = 256 << 10;

    // Entries used in the arrays that the pages of a batch share.
    struct Usage {
        uint64_t blocks = 0, tables = 0, literals = 0, records = 0;
    };

    // An array inside one of a batch's allocations.
    template <class T>
    struct Array {
        T* host = nullptr;
        uint64_t offset = 0;
    };

    // Pages that the GPU rebuilds with one command buffer.
    struct Batch {
        uint32_t first = 0, count = 0, strip = 0;
        std::vector<uint64_t> place;  // of each chunk in `packed`
        std::vector<uint32_t> page;   // of each entry in `pages`
        detail::BufferPtr inputs, records, results;
        Array<uint8_t> packed, literals;
        Array<uint16_t> tables;
        Array<uint32_t> active;       // blocks with sequences
        Array<MAZstdBlock> blocks;
        Array<MAZstdPage> pages;
        Array<uint8_t> state;         // in `results`, like the first bytes of each page
        Array<uint8_t> heads;
        Array<uint32_t> taken;        // pages that stage 2 has begun
        std::mutex mutex;             // guards the next three
        Usage used;
        uint32_t active_blocks = 0, ready = 0;
        Usage limit;
        std::atomic<uint32_t> next{0}, left{0};
        double cost = 0;              // expected microseconds on the GPU
        bool first_in_line = false;   // the GPU was idle before
        std::unique_ptr<detail::gpu::OverlappedBatch> work;  // last, so that it is waited for first
    };
    // Asks for the rows of a job that only the general reader can decode.
    struct GeneralRequest {
        const PageJob* job = nullptr;
        const MappedParquet* file = nullptr;
        std::span<const int> columns;

        RowRange range() const noexcept { return job->range(); }
    };
    // The task that this thread is working on: when it took it, or zero, and whether the later ones are alike.
    struct Timer { double since = 0; bool alike = false; };
    static Timer& task_timer() noexcept {
        static thread_local Timer timer;
        return timer;
    }
    // Averages over about the last kTasks tasks. Lanes may overwrite each other's updates.
    void add_task_time(double us, bool alike) noexcept {
        spent_.fetch_add(uint64_t(1e3 * us), std::memory_order_relaxed);
        if (!alike) return;
        const int timed = tasks_timed_.fetch_add(1, std::memory_order_relaxed);
        const double average = timed ? task_us_.load(std::memory_order_relaxed) : 0;
        task_us_.store(average + (us - average) / std::min(timed + 1, kTasks), std::memory_order_relaxed);
    }
    // What is left of the caller's own work, in microseconds with every core busy.
    double other_left_us() const noexcept {
        if (decoding_only_.load(std::memory_order_relaxed)) return 0;
        const int lanes = body_lanes_.load(std::memory_order_relaxed);
        if (tasks_timed_.load(std::memory_order_relaxed) < kTasks)
            return std::max(0.0, other_us_ - spent_.load(std::memory_order_relaxed) / 1e3 / lanes);
        // Those that the lanes are working on are half done.
        return task_us_.load(std::memory_order_relaxed) * (tasks_left_.load(std::memory_order_relaxed) + lanes / 2) / lanes;
    }

    // How much slower than expected the lanes decode pages, as far as they have.
    double cpu_slowdown() const noexcept {
        const double measured = decoding_.load(std::memory_order_relaxed) / 1e3;
        const double expected = decoded_.load(std::memory_order_relaxed) / 1e3;
        return std::clamp((measured + kSettled) / (expected + kSettled), 0.5, 4.0);
    }

    static double now_us() noexcept {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    static uint32_t expected_strip(const PageJob& job) noexcept { return job.optional ? level_bytes(job.rows) : 0; }

    // Queues the columns that save the most CPU time per GPU time first. The GPU takes pages from
    // the front and the CPU from the back, where the pages that only it can decode are. Behind those are the
    // jobs for the general reader, which have a queue of their own.
    void order_pages(bool gpu) {
        const uint32_t count = uint32_t(jobs_.size());
        auto usable = [&](const PageJob& job) {
            const uint32_t strip = expected_strip(job);
            return gpu && job.stored && job.gpu && job.bytes <= kMaxPageBytes && (strip == 0 || strip == 8);
        };
        struct Run { uint32_t begin, end; double gain; };
        std::vector<Run> runs;
        for (uint32_t i = 0; i < count;) {
            Run run{i, i, 0};
            double saved = 0, spent = 0;
            for (; i < count && jobs_[i].file == jobs_[run.begin].file && jobs_[i].column == jobs_[run.begin].column; ++i) {
                if (!usable(jobs_[i])) continue;
                const Cost cost(jobs_[i]);
                saved += cost.cpu - cost.prepare;
                spent += cost.gpu;
                largest_page_ = std::max(largest_page_, jobs_[i].bytes);
            }
            run.end = i;
            run.gain = spent > 0 ? saved / spent : 0;
            runs.push_back(run);
        }
        std::stable_sort(runs.begin(), runs.end(), [](const Run& a, const Run& b) { return a.gain > b.gain; });
        std::vector<uint32_t> cpu_only, general;
        order_.reserve(count);
        for (const Run& run : runs)
            for (uint32_t i = run.begin; i < run.end; ++i)
                (usable(jobs_[i]) ? order_ : jobs_[i].stored ? cpu_only : general).push_back(i);
        gpu_pages_ = uint32_t(order_.size());
        order_.insert(order_.end(), cpu_only.begin(), cpu_only.end());
        uint64_t total = 0;
        for (const PageJob& job : jobs_) total += job.page_bytes;
        const auto is_short = [&](uint32_t i) { return uint64_t(jobs_[i].page_bytes) * count < total; };
        // One piece of each row group in turn, as MappedParquet orders them.
        const auto turn = [&](uint32_t i) {
            const PageJob& job = jobs_[i];
            const int groups = job.row_group / MappedParquet::kGroupsAtATime;
            return std::tuple(is_short(i), job.file, groups, job.first, job.row_group, job.column);
        };
        std::sort(general.begin(), general.end(), [&](uint32_t a, uint32_t b) { return turn(a) < turn(b); });
        range_ = next_general_ = uint32_t(order_.size());
        order_.insert(order_.end(), general.begin(), general.end());
        short_begin_ = uint32_t(count - std::count_if(general.begin(), general.end(), is_short));
        cpu_before_.resize(count + 1);
        for (uint32_t i = 0; i < count; ++i) cpu_before_[i + 1] = cpu_before_[i] + Cost(jobs_[order_[i]]).cpu;
        pages_left_ = count;
        gpu_drained_ = gpu_pages_ == 0;
    }

    // Pages that any lane may take.
    class PageList {
    public:
        void push(uint32_t page) {
            std::lock_guard lock(mutex_);
            pages_.push_back(page);
            size_.store(pages_.size(), std::memory_order_relaxed);
        }
        // -1 if there is none.
        int64_t pop() {
            if (!size_.load(std::memory_order_relaxed)) return -1;
            std::lock_guard lock(mutex_);
            if (pages_.empty()) return -1;
            const uint32_t page = pages_.back();
            pages_.pop_back();
            size_.store(pages_.size(), std::memory_order_relaxed);
            return page;
        }

    private:
        std::mutex mutex_;
        std::vector<uint32_t> pages_;
        std::atomic<size_t> size_{0};
    };

    // The next page for the CPU, or -1.
    int64_t take_page() {
        if (failed_.load(std::memory_order_relaxed)) return -1;
        uint64_t range = range_.load(std::memory_order_relaxed);
        while (uint32_t(range >> 32) < uint32_t(range)) {
            if (!range_.compare_exchange_weak(range, range - 1, std::memory_order_relaxed)) continue;
            pages_left_.fetch_sub(1, std::memory_order_relaxed);
            return order_[uint32_t(range) - 1];
        }
        const int64_t page = refused_.pop();
        if (page >= 0) pages_left_.fetch_sub(1, std::memory_order_relaxed);
        return page;
    }
    // The next job for the general reader, if its place in `order_` is before `end`, or -1.
    int64_t take_general(uint32_t end) {
        uint32_t place = next_general_.load(std::memory_order_relaxed);
        while (place < end && !failed_.load(std::memory_order_relaxed)) {
            if (!next_general_.compare_exchange_weak(place, place + 1, std::memory_order_relaxed)) continue;
            pages_left_.fetch_sub(1, std::memory_order_relaxed);
            return order_[place];
        }
        return -1;
    }
    // Hands a page that was meant for the GPU to the CPU.
    void refuse(uint32_t page) {
        pages_left_.fetch_add(1, std::memory_order_relaxed);
        refused_.push(page);
    }

    void decode_pages(unsigned lane) {
        decoding_only_.store(true, std::memory_order_relaxed);
        std::vector<uint8_t> stored, raw;
        RowGroupPages pages;
        auto decoded = [&](const PageJob& job) {
            if (follower_) follower_->decoded(lane, job);
        };
        auto decode_slowly = [&](const PageJob& job) {
            if (decode_page(job, stored, raw) || (general_ && general_(job, pages))) decoded(job);
            else failed_ = true;
        };
        const auto read_general = [&](const GeneralRequest& request, RowGroupPages& found) {
            if (general_ && general_(*request.job, found)) decoded(*request.job);
            else failed_ = true;
        };
        const auto decode_general = [&](uint32_t end) {
            general_jobs_.start([&](GeneralRequest& request) {
                poll();
                const int64_t job = take_general(end);
                if (job < 0) return false;
                request = {&jobs_[size_t(job)], jobs_[size_t(job)].file, std::span(&jobs_[size_t(job)].column, 1)};
                return true;
            }, read_general);
        };
        // The lanes finish together if the longest jobs come first and the short ones last. But what the GPU cannot
        // take always comes before the pages if it takes part.
        const auto all = uint32_t(order_.size());
        decode_general(uses_gpu() ? all : short_begin_);
#if defined(__aarch64__)
        const double lanes = detail::parallel::hardware_lanes();
        double since = 0;           // when this lane finished its last page, without what it did for the GPU
        zfast::decode_frames(
            [&](zfast::Lane& input, zfast::Frame& frame) {
                const double before = now_us();
                poll();
                if (since) since += now_us() - before;
                for (int64_t page; (page = take_page()) >= 0;) {
                    const PageJob& job = jobs_[page];
                    uint8_t* const at = input.input(job.stored);
                    PageFrame found;
                    if (at && read_page(job, at, found)) {
                        frame = {at + found.start, found.stored, job.host, found.raw, found.strip, page};
                        return true;
                    }
                    slow_.push(uint32_t(page));
                }
                return false;
            },
            [&](const zfast::Frame& frame, bool ok, const uint8_t* levels) {
                const PageJob& job = jobs_[frame.tag];
                const double now = now_us();
                if (since) {
                    decoding_.fetch_add(uint64_t(1e3 * std::max(now - since, 0.0)), std::memory_order_relaxed);
                    decoded_.fetch_add(uint64_t(1e3 * lanes * Cost(job).cpu), std::memory_order_relaxed);
                }
                since = now;
                if (ok && frame.strip) ok = check_v1_all_defined(levels, frame.strip, job.rows) == frame.strip;
                if (ok) decoded(job);
                else slow_.push(uint32_t(frame.tag));
            });
        // Whoever put a page there comes by here, so none is left behind.
        for (int64_t page; (page = slow_.pop()) >= 0;) decode_slowly(jobs_[page]);
#else
        for (;;) {
            poll();
            const int64_t page = take_page();
            if (page < 0) break;
            decode_slowly(jobs_[page]);
        }
#endif
        decode_general(all);
        general_jobs_.finish(read_general);
    }

    // Opens a batch if the GPU would still finish before the CPU with more pages. Needs mutex_.
    bool open_batch() {
        // The lanes prepare no pages once this is set, so those of another batch would never be decoded.
        if (gpu_drained_.load(std::memory_order_relaxed)) return false;
        const double now = now_us();
        const double latency = kGpuLatency * largest_page_ / 524288.0;
        uint32_t in_flight = 0;
        for (auto& batch : batches_) {
            if (batch->work && batch->work->finished()) {
                settle(*batch);
                gpu_done_ += batch->cost;
                gpu_slowdown_ = std::clamp((now - gpu_start_) / (gpu_done_ + latency), 0.5, 4.0);
            }
            in_flight += batch->inputs != nullptr;
        }
        if (!in_flight) gpu_queued_ = gpu_done_ = 0;
        open_.store(nullptr, std::memory_order_relaxed);
        uint64_t range = range_.load(std::memory_order_relaxed);
        const uint32_t first = uint32_t(range >> 32), end = std::min(gpu_pages_, uint32_t(range));
        if (first >= end || failed_.load(std::memory_order_relaxed)) {
            gpu_drained_.store(true, std::memory_order_relaxed);
            return false;
        }
        next_check_.store(now + kRecheck, std::memory_order_relaxed);
        const double free = in_flight ? gpu_start_ + gpu_slowdown_ * gpu_queued_ : now;
        if (in_flight >= kMaxInFlight || free > now + kAhead) return false;

        const double slowdown = cpu_slowdown();
        const double pages = cpu_before_[uint32_t(range)] - cpu_before_[first];
        const double general = cpu_before_.back() - cpu_before_[next_general_.load(std::memory_order_relaxed)];
        double cpu = now + other_left_us() + slowdown * (pages + general);
        double gpu = latency + (batches_.empty() ? kGpuWakeUp : 0), ready = now;
        uint32_t wanted = 0;
        while (first + wanted < end) {
            const Cost cost(jobs_[order_[first + wanted]]);
            gpu += cost.gpu;
            cpu += cost.prepare - slowdown * cost.cpu;
            if (wanted < kMaxPages) ready += cost.prepare;  // of the next batch, by all lanes
            if (std::max(free, ready) + gpu_slowdown_ * gpu > cpu) break;
            ++wanted;
        }
        if (wanted < (batches_.empty() ? kMinPages : kMinMorePages)) return false;
        const uint32_t batches = (wanted + kMaxPages - 1) / kMaxPages;
        uint32_t count = (wanted + batches - 1) / batches;

        auto batch = std::make_unique<Batch>();
        batch->first = first;
        batch->strip = expected_strip(jobs_[order_[first]]);
        batch->place.reserve(count);
        // Zeros around the chunks keep the kernels' wide loads inside the buffer.
        uint64_t place = 16;
        for (uint32_t i = 0; i < count; ++i) {
            const PageJob& job = jobs_[order_[first + i]];
            if (expected_strip(job) != batch->strip || (i && place + job.stored > kMaxStored)) {
                count = i;
                break;
            }
            batch->place.push_back(place);
            place += (uint64_t(job.stored) + 15) & ~uint64_t(15);
            const uint64_t blocks = job.bytes / (128 << 10) + 2;
            batch->limit.blocks += 2 * blocks;
            batch->limit.tables += kTables * blocks;
            batch->limit.literals += std::min<uint64_t>(job.bytes, uint64_t(job.stored) + (16 << 10));
            batch->cost += Cost(job).gpu;
        }
        batch->count = count;
        batch->left = count;
        batch->page.resize(count);
        try {
            allocate(*batch, place + 16);
        } catch (const detail::Error& error) {
            if (error.status != MA_EOOM) throw;
            gpu_drained_.store(true, std::memory_order_relaxed);
            return false;
        }
        do {
            if (first + count > uint32_t(range)) return false;  // the CPU got there first
        } while (!range_.compare_exchange_weak(range, uint64_t(first + count) << 32 | uint32_t(range),
                                               std::memory_order_relaxed));
        if (!in_flight) gpu_start_ = ready;
        gpu_queued_ += batch->cost;
        batch->first_in_line = !in_flight;
        batches_.push_back(std::move(batch));
        open_.store(batches_.back().get(), std::memory_order_release);
        return true;
    }

    void allocate(Batch& b, uint64_t packed_bytes) {
        uint64_t size = 0;
        auto place = [&](auto& array, uint64_t count) {
            array.offset = size;
            size += (count * sizeof(*array.host) + 255) & ~uint64_t(255);
        };
        auto create = [&](detail::BufferPtr& buffer, auto&... arrays) {
            buffer = detail::gpu::scratch(context_, std::max(size, kOwnAllocation), detail::Fill::unfilled);
            uint8_t* const host = detail::mutable_data(buffer.get());
            ((arrays.host = reinterpret_cast<decltype(arrays.host)>(host + arrays.offset)), ...);
            size = 0;
        };
        place(b.packed, packed_bytes);
        place(b.literals, b.limit.literals + 16);
        place(b.tables, b.limit.tables);
        place(b.blocks, b.limit.blocks);
        place(b.active, b.limit.blocks);
        place(b.pages, b.count);
        create(b.inputs, b.packed, b.literals, b.tables, b.blocks, b.active, b.pages);
        place(b.state, b.count);
        place(b.heads, uint64_t(b.count) * 8);
        place(b.taken, 1);
        create(b.results, b.state, b.heads, b.taken);
        std::memset(b.packed.host, 0, 16);
        std::memset(b.packed.host + packed_bytes - 16, 0, 16);
        std::memset(b.state.host, 0, b.count);
        *b.taken.host = 0;
    }

    // Helps to prepare the open batch, if there is one, and returns it.
    Batch* prepare_open() {
        Batch* const batch = open_.load(std::memory_order_acquire);
        while (batch) {
            const uint32_t page = batch->next.fetch_add(1, std::memory_order_relaxed);
            if (page >= batch->count) break;
            prepare(*batch, page);
        }
        return batch;
    }

    void prepare(Batch& b, uint32_t page) {
        const uint32_t index = order_[b.first + page];
        const PageJob& job = jobs_[index];
        uint8_t* const at = b.packed.host + b.place[page];
        PageFrame frame;
        if (!read_page(job, at, frame) || frame.strip != b.strip ||
            !describe(b, page, job.gpu, at + frame.start, frame)) refuse(index);
        pages_left_.fetch_sub(1, std::memory_order_relaxed);
        if (b.left.fetch_sub(1, std::memory_order_acq_rel) == 1) commit(b);
    }

    // Unpacks the literals and entropy tables of one frame and describes its blocks to the GPU.
    bool describe(Batch& b, uint32_t page, uint64_t destination, const uint8_t* at, const PageFrame& frame) {
        namespace zstd = detail_zstd;
        zstd::BlockReader reader;
        zstd::BlockReader::Block block;
        if (!reader.open(at, frame.stored, frame.raw)) return false;
        Usage need;
        uint32_t active_blocks = 0;
        do {
            if (!reader.next(block) || 3 * uint64_t(block.sequences) > std::min<uint64_t>(frame.raw, reader.largest_block)) return false;
            ++need.blocks;
            if (repeats(block)) need.literals += 16;
            else if (block.literal_type) need.literals += (block.size + 7) & ~7u;
            if (!block.sequences) continue;
            ++active_blocks;
            need.records += records_of(block.sequences);
            need.tables += kTables;
        } while (!reader.last);
        if (!reader.finished()) return false;
        Usage next;
        {
            std::lock_guard lock(b.mutex);
            next = b.used;
            const Usage used{next.blocks + need.blocks, next.tables + need.tables, next.literals + need.literals, next.records + need.records};
            if (used.blocks > b.limit.blocks || used.tables > b.limit.tables || used.literals > b.limit.literals || used.records > UINT32_MAX) return false;
            b.used = used;
        }

        // Tables of literal lengths, offsets and match lengths. Blocks may repeat the previous one.
        Table tables[3];
        zstd::CpuHuffTable huffman;
        const uint32_t first = uint32_t(next.blocks);
        reader.open(at, frame.stored, frame.raw);
        for (uint32_t k = first; k < first + need.blocks; ++k) {
            reader.next(block);
            MAZstdBlock& desc = b.blocks.host[k] = {};
            desc.literal_count = block.size;
            desc.literal_mask = ~0u;
            desc.sequences = block.sequences;
            const uint8_t* literals = block.data;
            if (repeats(block) || block.literal_type) {
                uint8_t* const out = b.literals.host + next.literals;
                if (repeats(block)) {
                    std::memset(out, *block.data, 16);
                    desc.literal_mask = 0;
                    next.literals += 16;
                } else {
                    if (!zstd::decode_huff_block_cpu(block.data, block.literal_stored, out, block.size,
                                                     block.four_streams, block.literal_type == 2, huffman)) return false;
                    next.literals += (block.size + 7) & ~7u;
                }
                literals = out;
            }
            desc.literals = uint32_t(literals - b.packed.host);
            if (!block.sequences) continue;
            const uint8_t* p = block.rest;
            const uint32_t modes = *p++;
            if (modes & 3) return false;
            for (int kind = 0; kind < 3; ++kind) {
                const size_t used = read_table(b, next.tables, (modes >> (6 - 2 * kind)) & 3, kind, p, block.end, tables[kind]);
                if (used == SIZE_MAX) return false;
                p += used;
            }
            // The kernels address the other two tables forward from the first.
            for (int kind = 1; kind < 3; ++kind) {
                Table& t = tables[kind];
                if (t.start >= tables[0].start) continue;
                std::memcpy(b.tables.host + next.tables, b.tables.host + t.start, sizeof(uint16_t) << t.log);
                t.start = uint32_t(next.tables);
                next.tables += uint64_t(1) << t.log;
            }
            const uint32_t offsets = tables[1].start - tables[0].start, matches = tables[2].start - tables[0].start;
            if (p >= block.end || offsets > UINT16_MAX || matches > UINT16_MAX) return false;
            desc.tables = tables[0].start;
            desc.more_tables = offsets | matches << 16;
            desc.logs = tables[0].log | tables[1].log << 8 | tables[2].log << 16;
            desc.stream = uint32_t(p - b.packed.host);
            desc.stream_bytes = uint32_t(block.end - p);
            desc.records = uint32_t(next.records);
            next.records += records_of(block.sequences);
        }
        // Every block is valid, so the page takes its place among those that the GPU rebuilds.
        uint32_t entry, active;
        {
            std::lock_guard lock(b.mutex);
            entry = b.ready++;
            active = b.active_blocks;
            b.active_blocks += active_blocks;
        }
        for (uint32_t k = first; k < first + need.blocks; ++k) {
            b.blocks.host[k].page = entry;
            if (b.blocks.host[k].sequences) b.active.host[active++] = k;
        }
        b.pages.host[entry] = {destination, first, uint32_t(need.blocks), uint32_t(frame.raw), reader.largest_block};
        b.page[entry] = page;
        return true;
    }
    // Whether a block's literals are all the same byte.
    static bool repeats(const detail_zstd::BlockReader::Block& block) noexcept {
        return block.type == 1 || (block.type == 2 && block.literal_type == 1);
    }
    // Records that stage 1 may write for a block, with those of the second list.
    static uint32_t records_of(uint32_t sequences) noexcept {
        return ((sequences + 3) & ~3u) + std::min(sequences, ma_zstd_long_limit(sequences)) + 1;
    }

    static constexpr uint32_t kTables = 512 + 256 + 512;  // entries of a block's largest tables
    struct Table { uint32_t start = 0, log = 0; bool valid = false; };

    // Writes one entropy table at `at`, if the block has its own. Returns the bytes it takes in the
    // block, or SIZE_MAX if it is invalid.
    static size_t read_table(Batch& b, uint64_t& at, uint32_t mode, int kind, const uint8_t* p, const uint8_t* end, Table& t) {
        namespace zstd = detail_zstd;
        static constexpr uint32_t max_symbol[3] = {35, 31, 52}, max_log[3] = {9, 8, 9};
        if (mode == 3) return t.valid ? 0 : SIZE_MAX;
        uint16_t* const out = b.tables.host + at;
        size_t used = 0;
        if (mode == 0) {
            static constexpr const int16_t* counts[3] = {zstd::LL_DEF, zstd::OF_DEF, zstd::ML_DEF};
            static constexpr uint32_t symbols[3] = {36, 29, 53}, logs[3] = {6, 5, 6};
            zstd::build_fse_packed(counts[kind], symbols[kind], logs[kind], out);
            t.log = logs[kind];
        } else if (mode == 1) {
            if (p >= end || *p > max_symbol[kind]) return SIZE_MAX;
            zstd::put_entry(out, 0, 0, *p, 0, 0);
            t.log = 0;
            used = 1;
        } else {
            zstd::Norm norm;
            used = zstd::read_fse_packed(p, size_t(end - p), max_symbol[kind], max_log[kind], out, norm);
            if (!used) return SIZE_MAX;
            t.log = norm.log;
        }
        t.start = uint32_t(at);
        t.valid = true;
        at += uint64_t(1) << t.log;
        return used;
    }

    void commit(Batch& b) {
        namespace gpu = detail::gpu;
        if (!b.ready) return drop(b);
        try {
            // Stage 2 loads whole windows of records, also past the end of a block.
            const uint64_t bytes = (b.used.records + 256) * sizeof(uint32_t);
            b.records = gpu::scratch(context_, std::max(bytes, kOwnAllocation), detail::Fill::device_unfilled);
        } catch (const detail::Error& error) {
            if (error.status != MA_EOOM) throw;
            for (uint32_t entry = 0; entry < b.ready; ++entry) refuse(order_[b.first + b.page[entry]]);
            b.ready = 0;
            return drop(b);
        }
        gpu::Batch batch(context_, /*concurrent=*/true);
        batch.use(*residency_);
        auto bind = [&](const detail::BufferPtr& buffer, uint64_t offset) {
            gpu::Binding binding = gpu::bind_new(buffer, context_);
            binding.offset += offset;
            return binding;
        };
        auto input = [&](const auto& array) { return bind(b.inputs, array.offset); };
        auto result = [&](const auto& array) { return bind(b.results, array.offset); };
        if (b.active_blocks) {
            const uint32_t per_group = b.active_blocks <= 640 ? 8 : 20, simds = b.active_blocks <= 640 ? 8 : 4;
            batch.dispatch("ma_zstd_sequences", MAZstdSequencesParams{b.active_blocks, per_group << 16 | simds},
                           {input(b.packed), input(b.tables), input(b.blocks), input(b.active), bind(b.records, 0), result(b.state)},
                           gpu::groups(b.active_blocks, per_group));
            batch.barrier();
        }
        batch.dispatch("ma_zstd_pages", MAZstdPagesParams{b.ready, b.strip},
                       {input(b.packed), input(b.blocks), bind(b.records, 0), input(b.pages), result(b.state), result(b.heads), result(b.taken)},
                       gpu::groups(std::min(b.ready, 400u), 2));
        std::shared_ptr<gpu::Fence> done;
        if (follower_) {
            done = std::make_shared<gpu::Fence>();
            batch.signal(*done);
        }
        auto work = batch.commit_overlapped();
        if (follower_) {
            std::vector<const PageJob*> jobs;
            for (uint32_t entry = 0; entry < b.ready; ++entry) jobs.push_back(&jobs_[order_[b.first + b.page[entry]]]);
            follower_->submitted(std::move(jobs), std::move(done));
        }
        std::lock_guard lock(mutex_);
        if (b.first_in_line) gpu_start_ = now_us();
        b.work = std::move(work);
    }

    // Forgets a batch without any page for the GPU.
    void drop(Batch& b) {
        std::lock_guard lock(mutex_);
        gpu_queued_ -= b.cost;
        b.inputs.reset();
        b.results.reset();
    }

    // Waits for a batch and hands the pages that the GPU could not decode to the CPU.
    void settle(Batch& b) {
        if (b.work) {
            b.work->wait();
            (void)detail::read(b.results.get(), context_);
            for (uint32_t entry = 0; entry < b.ready; ++entry) {
                const uint32_t page = order_[b.first + b.page[entry]];
                // A kernel sets the state of a page that it cannot decode.
                if (b.state.host[entry] ||
                    (b.strip && check_v1_all_defined(b.heads.host + 8 * entry, 8, jobs_[page].rows) != 8)) refuse(page);
            }
            b.work.reset();
        }
        b.inputs.reset();
        b.records.reset();
        b.results.reset();
    }

    ma_context* context_;
    std::vector<PageJob> jobs_;
    General general_;
    PageFollower* follower_ = nullptr;
    double other_us_;
    std::atomic<bool> decoding_only_{false};  // a lane has found none of that work left
    std::atomic<uint64_t> spent_{0};     // nanoseconds that lanes have spent on tasks
    std::atomic<double> task_us_{0};     // that a lane needs for a task
    std::atomic<int> tasks_timed_{0}, tasks_left_{0};
    std::atomic<unsigned> body_lanes_{1};
    std::atomic<uint64_t> decoding_{0};  // nanoseconds that lanes have spent on decoding pages
    std::atomic<uint64_t> decoded_{0};   // and what those pages should take
    std::atomic<bool> failed_{false};

    // Pages in the order they are taken, and the CPU time of all pages before each.
    std::vector<uint32_t> order_;
    std::vector<double> cpu_before_;
    uint32_t gpu_pages_ = 0;          // pages at the front that the GPU may take
    uint32_t largest_page_ = 0;
    std::atomic<uint64_t> range_{0};  // of the pages in `order_` that nobody has taken: first << 32 | end
    std::atomic<uint32_t> next_general_{0};  // the place there of the next job for the general reader
    uint32_t short_begin_ = 0;        // the place of the first short one
    RowGroupStream<GeneralRequest> general_jobs_;
    std::atomic<size_t> pages_left_{0};  // to decode or to prepare, including refused ones

    PageList refused_;  // pages that came back from the GPU's side
    // Pages for libzstd or the general reader. It may use decode_frames() itself, so they wait until that
    // is through. All lanes share them, because one lane can come upon a whole column of them.
    PageList slow_;

    std::optional<detail::gpu::Residency> residency_;
    std::mutex mutex_;                // guards the batches and what follows
    std::vector<std::unique_ptr<Batch>> batches_;
    // The batches since the GPU was last idle: when the first of them started, what they should take, and
    // how much of that is done.
    double gpu_start_ = 0, gpu_queued_ = 0, gpu_done_ = 0;
    double gpu_slowdown_ = 1;         // measured time over expected time
    std::atomic<Batch*> open_{nullptr};
    std::atomic<double> next_check_{0};
    std::atomic<bool> gpu_drained_{true};
};

#endif // MA_ENABLE_METAL

} // namespace ma::parquet_scan::het
