#pragma once
// Decodes the Zstd-compressed pages of a text column with the CPU and the GPU together.
//
// Text compresses into many short matches, and most of the time goes into decoding the sequences that
// describe them, because each one starts where the one before it ended. Only blocks start anew, so the GPU
// decodes the sequences of thousands of blocks side by side. Copying the matches has to happen in order
// within a page. That is the CPU's part, and it is fast as long as the text stays in a core's cache, so the
// caller gets to see each block right after it was rebuilt.

#include "column_pages.hpp"
#include "zstd_entropy.hpp"
#include "../kernels/zstd_text.h"
#include "../runtime/gpu_support.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace ma::parquet_scan::het {

using namespace fast;

// Rebuilds a page from its literals and the records of its sequences (see zstd_text.h).
class TextWriter {
public:
    // Literals must be readable this far behind their end. The page needs the room of a PaddedBuffer.
    static constexpr size_t kLiteralPad = 8 << 10;

    void start(uint8_t* page, size_t size) noexcept {
        begin_ = at_ = page;
        end_ = page + size;
        recent_[0] = 1;
        recent_[1] = 4;
        recent_[2] = 8;
        left_ = 0;
    }
    const uint8_t* data() const noexcept { return begin_; }
    size_t size() const noexcept { return size_t(at_ - begin_); }
    bool full() const noexcept { return at_ == end_; }

    // These add to the page. False if it has no room or if the sequences are invalid.
    bool append(const uint8_t* bytes, size_t count) noexcept {
        if (count > size_t(end_ - at_)) return false;
        std::memcpy(at_, bytes, count);
        at_ += count;
        return true;
    }
    bool fill(uint8_t byte, size_t count) noexcept {
        if (count > size_t(end_ - at_)) return false;
        std::memset(at_, byte, count);
        at_ += count;
        return true;
    }
    // Starts on a block with sequences, which execute() then adds piece by piece. It must not make more than
    // `largest` bytes.
    void open(const uint32_t* records, uint32_t count, const MATextLong* longs, const MATextLong* longs_end,
              const uint8_t* literals, const uint8_t* literals_end, size_t largest) noexcept {
        records_ = records;
        left_ = count;
        longs_ = longs;
        longs_end_ = longs_end;
        literals_ = literals;
        literals_end_ = literals_end;
        block_end_ = at_ + std::min(largest, size_t(end_ - at_));
    }
    uint32_t sequences_left() const noexcept { return left_; }
    bool execute(uint32_t most) noexcept {
        const uint32_t* const records = records_;
        const uint32_t count = std::min(left_, most);
        const uint8_t* const literals_end = literals_end_;
        const MATextLong* longs = longs_;
        Cursors c{at_, literals_};
        const uint8_t* const lowest = begin_ - 3;
        uint32_t known = 0;  // recent_ has the offsets of the records before this one
        for (uint32_t i = 0; i < count;) {
            if (c.out > block_end_ || c.literals > literals_end) return false;
            for (const uint32_t stop = std::min(count, i + kUnchecked); i < stop; ++i) {
                const uint32_t record = records[i];
                const uint64_t value = record & kValue, run = record >> 28;
                const uint64_t match = (record >> MA_TEXT_VALUE_BITS) & MA_TEXT_MAX_MATCH;
                uint8_t* const to = c.out + run;
                const uint8_t* const from = to - value;  // three bytes before the match's source
                if (__builtin_expect(value < 16 + 3 || from < lowest, 0)) {
                    remember(records, known, i);
                    known = i + 1;
                    c = single(c, record, longs, literals_end);
                    if (!c.out) return false;
                    continue;
                }
                vst1q_u8(c.out, vld1q_u8(c.literals));
                vst1q_u8(to, vld1q_u8(from + 3));
                vst1q_u8(to + 16, vld1q_u8(from + 19));
                if (__builtin_expect(match > 32, 0)) {
                    vst1q_u8(to + 32, vld1q_u8(from + 35));
                    vst1q_u8(to + 48, vld1q_u8(from + 51));
                }
                c.out = to + match;
                c.literals += run;
            }
        }
        remember(records, known, count);
        if (c.out > block_end_ || c.literals > literals_end) return false;
        at_ = c.out;
        records_ += count;
        left_ -= count;
        longs_ = longs;
        literals_ = c.literals;
        return left_ || (append(c.literals, size_t(literals_end - c.literals)) && at_ <= block_end_);
    }

private:
    static constexpr uint32_t kValue = (1u << MA_TEXT_VALUE_BITS) - 1;
    // Records between two checks of the bounds. They move at most 40 KB, which the pads have room for.
    static constexpr uint32_t kUnchecked = 512;
    static_assert(kUnchecked * MA_TEXT_MAX_LITERALS + 16 <= kLiteralPad);
    static_assert(kUnchecked * (MA_TEXT_MAX_LITERALS + MA_TEXT_MAX_MATCH) + 80 <= PaddedBuffer::kBack);

    struct Cursors {
        uint8_t* out;
        const uint8_t* literals;
    };

    // Takes one sequence with every check. `out` is null afterwards if it is invalid.
    __attribute__((noinline)) Cursors single(Cursors c, uint32_t record, const MATextLong*& longs,
                                             const uint8_t* literals_end) noexcept {
        MATextLong s{record & kValue, record >> 28, (record >> MA_TEXT_VALUE_BITS) & MA_TEXT_MAX_MATCH, 0};
        if (!record) {
            if (longs == longs_end_) return {};  // only if the GPU's command failed
            s = *longs++;
        }
        if (c.out > block_end_ || uint64_t(s.literals) + s.match > uint64_t(block_end_ - c.out) || c.literals > literals_end ||
            s.literals > size_t(literals_end - c.literals)) return {};
        std::memcpy(c.out, c.literals, s.literals);
        c.out += s.literals;
        c.literals += s.literals;
        const uint32_t offset = resolve(s.value, !s.literals);
        if (!offset || offset > size_t(c.out - begin_)) return {};
        if (offset >= 16)
            for (uint32_t i = 0; i < s.match; i += 16) vst1q_u8(c.out + i, vld1q_u8(c.out + i - offset));
        else
            for (uint32_t i = 0; i < s.match; ++i) c.out[i] = c.out[int64_t(i) - offset];
        c.out += s.match;
        return c;
    }

    // The offset that a value stands for, which becomes the most recent one.
    uint32_t resolve(uint32_t value, bool no_literals) noexcept {
        const uint32_t slot = value > 3 ? 3 : value - 1 + no_literals;
        const uint32_t offset = value > 3 ? value - 3 : slot < 3 ? recent_[slot] : recent_[0] - 1;
        if (slot > 1) recent_[2] = recent_[1];
        if (slot > 0) recent_[1] = recent_[0];
        return recent_[0] = offset;
    }
    // Catches up with records that have new offsets.
    void remember(const uint32_t* records, uint32_t first, uint32_t end) noexcept {
        for (uint32_t i = std::max(first + 3, end) - 3; i < end; ++i) resolve(records[i] & kValue, false);
    }

    uint8_t *begin_ = nullptr, *at_ = nullptr, *end_ = nullptr;
    uint32_t recent_[3] = {};
    // What is left of the current block.
    const uint32_t* records_ = nullptr;
    uint32_t left_ = 0;
    const MATextLong *longs_ = nullptr, *longs_end_ = nullptr;
    const uint8_t *literals_ = nullptr, *literals_end_ = nullptr;
    const uint8_t* block_end_ = nullptr;  // where it has to stop
};

// Items of a list that lanes take from both ends.
class SharedRange {
public:
    void set(uint32_t first, uint32_t end) noexcept { range_.store(uint64_t(first) << 32 | end, std::memory_order_relaxed); }
    uint32_t first() const noexcept { return uint32_t(range_.load(std::memory_order_relaxed) >> 32); }
    uint32_t left() const noexcept { return left(range_.load(std::memory_order_relaxed)); }

    // Takes `count` items if as many are left.
    bool take_first(uint32_t count, uint32_t& first) noexcept {
        uint64_t range = range_.load(std::memory_order_relaxed);
        do {
            if (left(range) < count) return false;
        } while (!range_.compare_exchange_weak(range, range + (uint64_t(count) << 32), std::memory_order_relaxed));
        first = uint32_t(range >> 32);
        return true;
    }
    bool take_last(uint32_t& last) noexcept {
        uint64_t range = range_.load(std::memory_order_relaxed);
        do {
            if (!left(range)) return false;
        } while (!range_.compare_exchange_weak(range, range - 1, std::memory_order_relaxed));
        last = uint32_t(range) - 1;
        return true;
    }

private:
    static uint32_t left(uint64_t range) noexcept { return uint32_t(range) - uint32_t(range >> 32); }

    std::atomic<uint64_t> range_{0};  // first << 32 | end
};

// Reads a string column with all lanes and the GPU.
//
// The GPU takes pages from the front of a queue, in batches, and the lanes rebuild those that it has finished.
// While there are none, they read pages from the other end on their own. When the queue is empty, a lane
// waits for the GPU only as long as that is worth it and then reads a page of an unfinished batch.
class TextPages {
    struct Page;
    struct Batch;

public:
    // The text of one page, which grows block by block.
    class Text {
    public:
        // Rebuilds one more piece. False at the end of the page and if it cannot be decoded here.
        bool next() noexcept {
            if (!good_ || complete()) return false;
            detail_zstd::BlockReader::Block block;
            if (!writer_.sequences_left()) good_ = blocks_.next(block) && decode(block);
            if (writer_.sequences_left()) good_ = writer_.execute(kPiece);
            if (complete()) good_ = blocks_.finished() && writer_.full();
            return good_;
        }
        const uint8_t* data() const noexcept { return writer_.data(); }
        size_t size() const noexcept { return writer_.size(); }
        // Whether it starts with definition levels.
        bool levels() const noexcept { return levels_; }
        // Whether all of the page is there.
        bool complete() const noexcept { return good_ && blocks_.last && !writer_.sequences_left(); }

    private:
        friend class TextPages;

        // Sequences that are rebuilt before the caller looks at them. Most have less than 16 bytes, so this is
        // a part of the first-level cache.
        static constexpr uint32_t kPiece = 4096;

        void start(const Batch& batch, const Page& page) {
            batch_ = &batch;
            block_ = page.first_block;
            blocks_ = {};
            huffman_.valid = false;
            levels_ = page.levels;
            good_ = page.usable && batch.decoded(page) &&
                    blocks_.open(batch.input + page.at + page.frame, page.stored - page.frame, page.size);
            if (!good_) return;
            literals_ = literal_buffer_.reserve((128 << 10) + TextWriter::kLiteralPad);
            writer_.start(buffer_.reserve(page.size), page.size);
        }

        bool decode(const detail_zstd::BlockReader::Block& block) noexcept {
            if (block.type == 0) return writer_.append(block.data, block.size);
            if (block.type == 1) return writer_.fill(*block.data, block.size);
            const uint8_t* literals = block.data;
            if (block.literal_type) {
                literals = literals_;
                if (block.literal_type == 1) std::memset(literals_, *block.data, block.size);
                else if (!detail_zstd::decode_huff_block_cpu(block.data, block.literal_stored, literals_, block.size,
                                                             block.four_streams, block.literal_type == 2, huffman_)) return false;
            }
            if (!block.sequences) return writer_.append(literals, block.size);
            const MATextBlock& b = batch_->blocks[block_++];
            const MATextLong* const longs = batch_->longs + b.longs;
            writer_.open(batch_->records + 4 * uint64_t(b.records), b.sequences, longs, longs + b.max_longs, literals,
                         literals + block.size, blocks_.largest_block);
            return true;
        }

        const Batch* batch_ = nullptr;
        uint32_t block_ = 0;  // the next one with sequences
        detail_zstd::BlockReader blocks_;
        detail_zstd::CpuHuffTable huffman_;
        TextWriter writer_;
        PaddedBuffer buffer_, literal_buffer_;
        uint8_t* literals_ = nullptr;
        bool levels_ = false, good_ = false;
    };

    // `latency` says how many microseconds the GPU takes for a batch. It only gets pages if there are others that
    // keep the lanes busy until then.
    TextPages(ma_context* context, const MappedParquet& file, int column, double latency = kGpuLatency)
        : context_(context), file_(file), column_(column), latency_(latency) {
        pages_ = find_pages();
        const auto others = std::stable_partition(pages_.begin(), pages_.end(), [](const Page& page) { return page.stored; });
        gpu_pages_ = uint32_t(others - pages_.begin());
        for (const Page& page : pages_) stored_ += page.stored;
        queue_.set(0, uint32_t(pages_.size()));
        if (gpu_pages_ < kMinPages) return;

        batches_ = std::vector<Batch>(gpu_pages_ / kMinPages);
        const double each = (kRead - kRebuild) * double(stored_) / (1 << 20) / gpu_pages_;
        most_polls_ = uint32_t(each * detail::parallel::hardware_lanes() / kPoll);
        uint64_t blocks = 0;
        for (uint32_t i = 0; i < gpu_pages_; ++i) {
            pages_[i].result = blocks;
            blocks += max_blocks(pages_[i]);
        }
        results_ = allocate(blocks * sizeof(uint32_t));
        if (results_) std::memset(detail::mutable_data(results_.get()), 0, blocks * sizeof(uint32_t));
    }
    TextPages(const TextPages&) = delete;
    TextPages& operator=(const TextPages&) = delete;

    // Hands pages to the GPU while it needs more. All lanes should call this before any other work.
    void prepare() {
        guard([&] { fill_batches(); });
    }

    // Passes the rows of each page to one of the lanes that call this. If the GPU decoded its sequences, that lane
    // calls rebuild(const RowRange&, Text&). If this returns false, and for all other pages, it calls
    // read(const RowRange&).
    template <class Rebuild, class Read>
    void run(Rebuild&& rebuild, Read&& read) {
        guard([&] {
            Text text;
            uint32_t polls = 0;
            while (!failed_.load(std::memory_order_relaxed)) {
                fill_batches();
                if (const auto [batch, page] = take_decoded(); batch) {
                    text.start(*batch, *page);
                    if (!rebuild(page->rows, text)) read(page->rows);
                    finish_page(*batch);
                    polls = 0;
                } else if (const Page* const other = take_undecoded(polls >= most_polls_)) {
                    read(other->rows);
                    polls = 0;
                } else if (waiting()) {
                    ++polls;
                    std::this_thread::sleep_for(std::chrono::microseconds(kPoll));
                } else {
                    return;
                }
            }
        });
    }

private:
    // Microseconds of all lanes per MB of stored text, measured on an M4 Max.
    static constexpr double kRead = 115;              // for the CPU alone
    static constexpr double kRebuild = 50;            // after the GPU
    static constexpr double kGpuLatency = 6000;       // microseconds
    static constexpr int kPoll = 30;                  // microseconds between two looks at the GPU
    static constexpr uint64_t kBatchBytes = 66 << 20;
    static constexpr uint32_t kMinPages = 16;         // of a batch
    static constexpr uint32_t kMaxRunning = 2;        // batches that the GPU has, so that it always has a next one
    static constexpr uint32_t kMaxHeld = 4;           // batches in memory
    static constexpr uint32_t kBlocksPerGroup = 32;   // threads that work on a GPU core at a time
    static constexpr int64_t kMaxStored = 16 << 20;   // of a page
    static constexpr uint32_t kMaxSequences = (128 << 10) / 3;  // of a block, as a match has at least three bytes

    struct Page {
        RowRange rows;
        uint32_t stored = 0;       // bytes with the page header; 0 if the GPU cannot help
        uint64_t offset = 0;       // in the file
        uint64_t result = 0;       // where the results of its batch start, if it is the first page
        // Known once it is prepared.
        uint64_t at = 0;           // in the batch's input
        uint32_t frame = 0;        // where the Zstd frame starts
        uint32_t size = 0;         // of the text
        uint32_t first_block = 0;  // of those with sequences
        uint32_t blocks = 0;       // how many there are
        bool levels = false;       // whether the text starts with definition levels
        bool usable = false;
    };

    // Pages whose sequences the GPU decodes with one command buffer.
    struct Batch {
        bool decoded(const Page& page) const noexcept {
            const uint32_t* const first = results + page.first_block;
            return std::find(first, first + page.blocks, 0u) == first + page.blocks;
        }
        void release() noexcept {
            work.reset();
            input_buffer.reset();
            output_buffer.reset();
        }

        SharedRange unprepared, waiting;  // pages that no lane has begun to prepare, and to rebuild or read
        std::atomic<uint32_t> to_prepare{0}, to_finish{0};
        std::atomic<bool> committed{false}, ready{false};
        std::atomic<uint32_t> used_blocks{0};
        detail::BufferPtr input_buffer, output_buffer;
        uint64_t block_offset = 0;   // in the input buffer
        uint64_t result_offset = 0;  // in the results of all batches
        uint8_t* input = nullptr;
        MATextBlock* blocks = nullptr;
        const uint32_t* results = nullptr;
        const uint32_t* records = nullptr;
        const MATextLong* longs = nullptr;
        std::unique_ptr<detail::gpu::OverlappedBatch> work;  // last, so that it is waited for first
    };

    // Tells the other lanes to stop if this one fails.
    template <class Work>
    void guard(Work&& work) {
        try {
            work();
        } catch (...) {
            failed_.store(true);
            throw;
        }
    }

    // All data pages of the column. A chunk that may be a single one is described from the footer alone.
    std::vector<Page> find_pages() const {
        const SharedPages::Chunk* const first = first_chunk(file_, column_);
        const bool one_page = !first || !first->good || first->layout.data.size() == 1;
        std::vector<ChunkPlace> chunks;
        for (int group = 0; group < file_.stored_groups(); ++group)
            if (file_.stored_group(group).num_rows) chunks.push_back({&file_, group, column_});
        if (!one_page) read_layouts(chunks);
        std::vector<Page> pages;
        for (const ChunkPlace& place : chunks) {
            const RowGroupView group = file_.stored_group(place.group);
            const ChunkMeta& chunk = group.columns[column_];
            const auto add = [&](const RowRange& rows, uint64_t offset, uint64_t stored, bool plain) {
                Page page;
                page.rows = rows;
                page.offset = offset;
                if (plain && chunk.codec == CODEC_ZSTD && stored <= kMaxStored) page.stored = uint32_t(stored);
                pages.push_back(page);
            };
            if (one_page || !place.pages().good) {
                add({place.group, 0, group.num_rows}, uint64_t(chunk.data_page_offset), uint64_t(chunk.total_compressed_size),
                    !chunk.has_dict_offset && chunk.data_page_offset >= 0 && chunk.total_compressed_size > 0);
                continue;
            }
            for (const PagePlace& page : place.pages().layout.data)
                add({place.group, page.first, page.header.num_values}, chunk_begin(chunk) + page.header_at(), page.stored(),
                    page.header.encoding == ENC_PLAIN && page.header.compressed);
        }
        return pages;
    }

    // A page whose sequences are decoded, if there is one.
    std::pair<Batch*, const Page*> take_decoded() noexcept {
        for (uint32_t k = 0; k < opened_.load(std::memory_order_acquire); ++k) {
            Batch& b = batches_[k];
            uint32_t i;
            if (b.ready.load(std::memory_order_acquire) && b.waiting.take_first(1, i)) return {&b, &pages_[i]};
        }
        return {};
    }
    // A page for a lane to read on its own, or null. With `any` it may be one that the GPU has.
    const Page* take_undecoded(bool any) {
        uint32_t i;
        if (queue_.take_last(i)) return &pages_[i];
        for (uint32_t k = any ? opened_.load(std::memory_order_acquire) : 0; k-- > 0;)
            if (batches_[k].waiting.take_last(i)) {
                finish_page(batches_[k]);
                return &pages_[i];
            }
        return nullptr;
    }
    // Whether a batch has pages that no lane has taken.
    bool waiting() const noexcept {
        for (uint32_t k = 0; k < opened_.load(std::memory_order_acquire); ++k)
            if (batches_[k].waiting.left()) return true;
        return false;
    }
    // The last page of a batch gives its memory back, unless the GPU still uses it.
    static void finish_page(Batch& b) {
        if (b.to_finish.fetch_sub(1, std::memory_order_acq_rel) != 1 || !b.ready.load(std::memory_order_acquire)) return;
        // Throws if the command failed. Then nobody knows what the results are worth that the lanes have used.
        if (b.work) b.work->wait();
        b.release();
    }

    // Prepares pages until the GPU has enough.
    void fill_batches() {
        do {
            const uint32_t opened = opened_.load(std::memory_order_acquire);
            if (!opened) continue;
            Batch& b = batches_[opened - 1];
            for (uint32_t i; b.unprepared.take_first(1, i);) {
                pages_[i].usable = describe(b, pages_[i]);
                if (b.to_prepare.fetch_sub(1, std::memory_order_acq_rel) == 1) commit(b);
            }
        } while (open_batch());
    }

    // Opens another batch if the GPU should get more pages. True if there are pages to prepare.
    bool open_batch() {
        std::lock_guard lock(mutex_);
        const uint32_t opened = opened_.load(std::memory_order_relaxed);
        uint32_t running = 0, held = 0, decoded = 0;  // batches, and pages
        for (uint32_t k = 0; k < opened; ++k) {
            Batch& b = batches_[k];
            check(b);
            const uint32_t left = b.waiting.left();
            running += !b.ready.load(std::memory_order_relaxed);
            held += left != 0;
            decoded += left;
        }
        if (opened && batches_[opened - 1].unprepared.left()) return true;
        if (!results_ || out_of_memory_ || running == kMaxRunning || held == kMaxHeld || opened == batches_.size()) return false;

        // The lanes should have other pages until the GPU is done with the new ones.
        const uint32_t first = queue_.first(), end = std::min(gpu_pages_, first + queue_.left());
        const double page_mb = double(stored_) / gpu_pages_ / (1 << 20);
        const double others = std::max(0.0, latency_ / page_mb - decoded * kRebuild) / kRead;
        const double wanted = std::min(double(end) - first - others, std::ceil(kBatchBytes / page_mb / (1 << 20)));
        if (wanted < kMinPages) return false;
        const uint32_t count = uint32_t(wanted);
        Batch& b = batches_[opened];
        out_of_memory_ = !place(b, first, count);
        uint32_t taken;
        if (out_of_memory_ || !queue_.take_first(count, taken)) return false;  // the lanes may get there first
        opened_.store(opened + 1, std::memory_order_release);
        return true;
    }
    // Notes if the GPU has finished a batch, or given it up: see finish_page().
    static void check(Batch& b) noexcept {
        if (!b.ready.load(std::memory_order_relaxed) && b.committed.load(std::memory_order_acquire) &&
            (!b.work || b.work->finished())) b.ready.store(true, std::memory_order_release);
    }

    // Blocks with sequences that a page may have. Most have 128 KB of text and more than 20 KB in the file.
    static uint32_t max_blocks(const Page& page) noexcept { return page.stored / (8 << 10) + 4; }

    // Memory for the GPU, or null if there is not enough.
    detail::BufferPtr allocate(uint64_t bytes) const {
        try {
            return detail::gpu::scratch(context_, bytes, detail::Fill::unfilled);
        } catch (const detail::Error& error) {
            if (error.status != MA_EOOM) throw;
            return nullptr;
        }
    }
    // Appends an array to a buffer of `size` bytes and returns where it starts.
    static uint64_t append(uint64_t& size, uint64_t bytes) noexcept {
        const uint64_t at = (size + 255) & ~uint64_t(255);
        size = at + bytes;
        return at;
    }

    // Gives a batch its pages and room for them. False if there is not enough memory.
    bool place(Batch& b, uint32_t first, uint32_t count) {
        uint64_t size = 32, blocks = 0;  // the kernel may read a little before the bits of a block
        for (uint32_t i = first; i < first + count; ++i) {
            pages_[i].at = size;
            size += pages_[i].stored;
            blocks += max_blocks(pages_[i]);
        }
        size += TextWriter::kLiteralPad;
        b.block_offset = append(size, blocks * sizeof(MATextBlock));
        b.input_buffer = allocate(size);
        if (!b.input_buffer) return false;
        b.input = detail::mutable_data(b.input_buffer.get());
        b.blocks = reinterpret_cast<MATextBlock*>(b.input + b.block_offset);
        b.result_offset = pages_[first].result * sizeof(uint32_t);
        b.results = reinterpret_cast<const uint32_t*>(detail::mutable_data(results_.get()) + b.result_offset);
        std::memset(b.input, 0, 32);
        std::memset(b.blocks, 0, blocks * sizeof(MATextBlock));
        b.to_prepare = b.to_finish = count;
        b.unprepared.set(first, first + count);
        b.waiting.set(first, first + count);
        return true;
    }

    // Reads a page and describes the sequences of its blocks to the GPU. False if the page is not one that can
    // be decoded here. Blocks that were described before that was clear do no harm.
    bool describe(Batch& b, Page& page) {
        namespace zstd = detail_zstd;
        uint8_t* const at = b.input + page.at;
        PageHeader head;
        if (!file_.pread_exact(page.offset, at, page.stored) || !parse_page_header(at, page.stored, head) ||
            !head.is_data() || head.num_values != page.rows.rows || head.num_nulls || head.encoding != ENC_PLAIN ||
            !head.compressed || head.hdr_len + size_t(head.compressed_size) != page.stored) return false;
        page.levels = head.type == PAGE_DATA_V1 && file_.column(column_).repetition_type == 1;
        if (page.levels && head.def_level_encoding != ENC_RLE) return false;
        page.frame = uint32_t(head.hdr_len + size_t(head.level_bytes));
        page.size = uint32_t(head.value_bytes());
        zstd::BlockReader reader;
        zstd::BlockReader::Block block;
        if (!reader.open(at + page.frame, page.stored - page.frame, page.size)) return false;
        do {
            if (!reader.next(block) || block.sequences > kMaxSequences) return false;
            page.blocks += block.sequences != 0;
        } while (!reader.last);
        if (!reader.finished() || page.blocks > max_blocks(page)) return false;
        page.first_block = b.used_blocks.fetch_add(page.blocks, std::memory_order_relaxed);

        std::array<const uint8_t*, 3> tables{};  // for each kind of table, the last block that describes one
        uint32_t index = page.first_block;
        for (reader.open(at + page.frame, page.stored - page.frame, page.size); !reader.last;) {
            reader.next(block);
            if (!block.sequences) continue;
            const uint8_t* const start = block.rest;
            if (*start & 3) return false;
            MATextBlock d{};
            d.start = uint64_t(start - b.input);
            d.size = uint32_t(block.end - start);
            d.sequences = block.sequences;
            d.max_longs = block.sequences / 32 + 16;
            for (int kind = 0; kind < 3; ++kind) {
                if (((*start >> (6 - 2 * kind)) & 3) != 3) tables[kind] = start;
                if (!tables[kind]) return false;
                d.back[kind] = uint32_t(start - tables[kind]);
            }
            b.blocks[index++] = d;
        }
        return true;
    }

    void commit(Batch& b) {
        namespace gpu = detail::gpu;
        const uint32_t blocks = b.used_blocks.load(std::memory_order_relaxed);
        uint64_t records = 0, longs = 0;
        for (MATextBlock* d = b.blocks; d < b.blocks + blocks; ++d) {
            d->records = uint32_t(records);
            d->longs = uint32_t(longs);
            records += (d->sequences + 3) / 4;
            longs += d->max_longs;
        }
        uint64_t size = records * sizeof(uint32_t[4]);
        const uint64_t long_offset = append(size, longs * sizeof(MATextLong));
        const uint64_t table_offset = append(size, uint64_t(blocks) * MA_TEXT_TABLE_ENTRIES * sizeof(uint16_t));
        // The kernel counts all of these with 32 bits. Without output, the lanes find no results and read the pages on their own.
        const bool countable = std::max(records, longs) <= UINT32_MAX && blocks <= UINT32_MAX / MA_TEXT_TABLE_ENTRIES;
        if (records && countable && (b.output_buffer = allocate(size))) {
            const uint8_t* const output = detail::mutable_data(b.output_buffer.get());
            b.records = reinterpret_cast<const uint32_t*>(output);
            b.longs = reinterpret_cast<const MATextLong*>(output + long_offset);
            auto bind = [&](const detail::BufferPtr& buffer, uint64_t offset = 0) {
                gpu::Binding binding = gpu::bind_new(buffer, context_);
                binding.offset += offset;
                return binding;
            };
            gpu::Batch batch(context_, /*concurrent=*/true);
            batch.dispatch("ma_zstd_text_sequences", MATextParams{blocks, kBlocksPerGroup},
                           {bind(b.input_buffer), bind(b.input_buffer, b.block_offset), bind(b.output_buffer, table_offset),
                            bind(b.output_buffer), bind(b.output_buffer, long_offset),
                            bind(results_, b.result_offset)},
                           gpu::groups(blocks, kBlocksPerGroup));
            b.work = batch.commit_overlapped();
        }
        b.committed.store(true, std::memory_order_release);
    }

    ma_context* const context_;
    const MappedParquet& file_;
    const int column_;
    const double latency_;
    std::vector<Page> pages_;             // those that the GPU can help with come first
    uint32_t gpu_pages_ = 0;              // how many these are
    uint64_t stored_ = 0;                 // and their bytes
    SharedRange queue_;                   // the pages that are in no batch and that no lane has taken
    uint32_t most_polls_ = 0;             // before a lane reads a page that the GPU has
    // The results of all batches are in one buffer. As they all write to it, Metal runs them one after the other,
    // which is faster than several at a time, because the decoding tables compete for the GPU's caches.
    detail::BufferPtr results_;
    std::vector<Batch> batches_;
    bool out_of_memory_ = false;          // for more batches
    std::atomic<uint32_t> opened_{0};     // of the batches
    std::atomic<bool> failed_{false};
    std::mutex mutex_;                    // for opening and checking batches
};

} // namespace ma::parquet_scan::het
