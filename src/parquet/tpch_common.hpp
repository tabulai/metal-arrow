#pragma once
// Helpers that the fused TPC-H plans share, from Parquet files to Metal buffers.
// The plans read their files anew on every call and keep nothing for the next one. They check what
// they assume about schemas, values and overflow, and throw Error(MA_ENOTSUP) if it does not hold.
// The caller then runs an earlier plan.

#include "column_values.hpp"
#include "ordered_words.hpp"
#include "row_filters.hpp"
#include "string_gather.hpp"
#include "zstd_het.hpp"
#include "../kernels/tpch_fused.h"
#include "../runtime/gpu_support.hpp"

#include <arrow/builder.h>
#include <arrow/c/bridge.h>
#include <arrow/record_batch.h>
#include <arrow/type.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

namespace ma::parquet_scan::tpch {

using namespace ma::detail;
using namespace ma::parquet_scan::fast;

// Open `<root>/<name>.parquet` via direct pread MappedParquet. Plans open their files side by side in
// a few lanes, and lineitem in the first one, which starts earliest: its footer is by far the longest.
inline MappedParquet open_table(const char* root, const char* name) {
    if (!root || !name) throw Error(MA_EINVAL, "null path");
    std::string path(root);
    if (!path.empty() && path.back() != '/') path.push_back('/');
    path += name;
    path += ".parquet";
    MappedParquet mp;
    if (!mp.open_file(path.c_str()))
        throw Error(MA_ENOTSUP, std::string("failed to open parquet fast path: ") + path);
    // Some writers put a million rows into a row group, too many for one lane at a time.
    share_pages(mp, 128 << 10, 64 << 10);
    return mp;
}

// The plans read unsigned numbers as signed ones. That is the same only below half of their range.
inline void require_signed_range(const MappedParquet& mp, int col) {
    if (!mp.column(col).is_unsigned) return;
    for (int rg = 0; rg < mp.num_row_groups(); ++rg) {
        if (!mp.row_group(rg).num_rows) continue;
        const auto& cm = mp.row_group(rg).columns[col];
        if (mp.column(col).physical_type == PT_INT32 ? !cm.has_i32_minmax || cm.min_i32 < 0 || cm.max_i32 < 0
                                                     : !cm.has_i64_minmax || cm.min_i64 < 0 || cm.max_i64 < 0)
            throw Error(MA_ENOTSUP, "unsigned parquet numbers may exceed the signed range");
    }
}

// The plans compare and return the stored integers, so a decimal column must have the given scale.
inline int require_col(const MappedParquet& mp, std::string_view name, int32_t phys_type, int32_t scale = 0) {
    const int idx = mp.find_column(name);
    if (idx < 0) throw Error(MA_ENOTSUP, "missing expected parquet column");
    const auto& cm = mp.column(idx);
    if (cm.physical_type != phys_type || cm.repetition_type == 2)
        throw Error(MA_ENOTSUP, "unexpected parquet column physical type or nesting");
    if (cm.is_decimal && cm.scale != scale)
        throw Error(MA_ENOTSUP, "unexpected parquet decimal scale");
    require_signed_range(mp, idx);
    return idx;
}

inline int require_int_col(const MappedParquet& mp, std::string_view name) {
    const int idx = mp.find_column(name);
    return require_col(mp, name, idx >= 0 && mp.column(idx).physical_type == PT_INT32 ? PT_INT32 : PT_INT64);
}

// A decimal column whose stored integers fit 64 bits. The readers present them as such, however they are stored.
inline int require_decimal_i64(const MappedParquet& mp, std::string_view name, int32_t scale) {
    const int found = mp.find_column(name);
    const bool fixed = found >= 0 && is_fixed_decimal(mp.column(found));
    const int idx = require_col(mp, name, fixed ? PT_FIXED_LEN_BYTE_ARRAY : PT_INT64, scale);
    if (!mp.column(idx).is_decimal) throw Error(MA_ENOTSUP, "expected decimal parquet column");
    return idx;
}

// For a column that a plan only needs if it has NULLs. Without statistics that is unknown.
inline void require_no_nulls(const MappedParquet& mp, std::string_view name) {
    const int col = mp.find_column(name);
    if (col < 0 || mp.column(col).repetition_type == 0) return;
    for (int rg = 0; rg < mp.num_row_groups(); ++rg)
        if (mp.row_group(rg).num_rows && !mp.row_group(rg).columns[col].has_zero_nulls)
            throw Error(MA_ENOTSUP, "column may have NULLs");
}

inline int require_date_i32(const MappedParquet& mp, std::string_view name) {
    const int idx = require_col(mp, name, PT_INT32);
    const auto& cm = mp.column(idx);
    if (!cm.is_date) throw Error(MA_ENOTSUP, "expected date32 parquet column");
    return idx;
}

inline bool read_minmax_i64(const MappedParquet& mp, int col, int64_t& min_out, int64_t& max_out) noexcept {
    bool any = false;
    int64_t mn = INT64_MAX, mx = INT64_MIN;
    for (int rg = 0; rg < mp.num_row_groups(); ++rg) {
        if (!mp.row_group(rg).num_rows) continue;
        const auto& cm = mp.row_group(rg).columns[col];
        if (!cm.has_i64_minmax || cm.min_i64 > cm.max_i64) return false;
        mn = std::min(mn, cm.min_i64);
        mx = std::max(mx, cm.max_i64);
        any = true;
    }
    if (!any) { min_out = 0; max_out = 0; return true; }
    min_out = mn;
    max_out = mx;
    return true;
}

// TPC-H order keys are sparse (SF100 reaches 600,000,000). Keep the
// kernels' actual uint32 key limit and avoid allocating a prefix of unused
// slots for files whose keys start high. Gaps within the range stay distinct.
inline MAOrderKeyRange order_key_range(const MappedParquet& orders, int col) {
    int64_t first = 0, last = 0;
    if (!read_minmax_i64(orders, col, first, last) || first <= 0 || last < first || last > UINT32_MAX)
        throw Error(MA_ENOTSUP, "orders require positive uint32 keys with Parquet min/max statistics");
    return {static_cast<uint32_t>(first), static_cast<uint32_t>(last)};
}

inline uint64_t order_key_span(MAOrderKeyRange keys) noexcept {
    return uint64_t(keys.last) - keys.first + 1;
}

// Bytes of the table from order keys to classes; see MAOrderClassParams.
inline uint64_t order_class_bytes(MAOrderKeyRange keys) noexcept {
    return (order_key_span(keys) + 7) / 8 * sizeof(uint32_t);
}

// Fills the table of order classes, which must be zero before. An order's class comes from its row,
// from its customer, or from both; the source that is not used is null.
inline void encode_order_classes(gpu::Batch& batch, ma_context* ctx, MAOrderKeyRange keys, int64_t rows,
                                 const BufferPtr& o_orderkey, const ma_buffer* row_class,
                                 const ma_buffer* o_custkey, const ma_buffer* cust_class, uint32_t max_custkey,
                                 const BufferPtr& table, const BufferPtr& error) {
    const MAOrderClassParams params{keys, static_cast<uint32_t>(rows), max_custkey,
                                    (row_class ? MA_TPCH_ORDER_ROW_CLASS : 0u) |
                                        (cust_class ? MA_TPCH_ORDER_CUST_CLASS : 0u),
                                    0u};
    auto bind = [&](const ma_buffer* buffer) { return gpu::bind_new(buffer ? buffer : o_orderkey.get(), ctx); };
    batch.dispatch("ma_tpch_order_classes", params,
                   {bind(o_orderkey.get()), bind(o_custkey), bind(row_class), bind(cust_class),
                    bind(table.get()), bind(error.get())},
                   gpu::groups(static_cast<uint64_t>(rows), MA_GPU_THREADS * MA_TPCH_ROUNDS));
}

// The sums per bin of `groups` threadgroups.
template<size_t Bins>
inline std::array<__uint128_t, Bins> add_parts(const BufferPtr& parts, ma_context* ctx, uint64_t groups, uint32_t bins) {
    const auto* values = reinterpret_cast<const uint64_t*>(read(parts.get(), ctx).data);
    std::array<__uint128_t, Bins> sums{};
    for (uint64_t g = 0; g < groups; ++g)
        for (uint32_t b = 0; b < bins; ++b) sums[b] += values[g * bins + b];
    return sums;
}

inline uint64_t top_block_bytes(uint64_t slots) noexcept {
    return gpu::groups(slots, MA_TPCH_TOP_BLOCK) * sizeof(uint64_t);
}

// Finds the largest sum of each block of a table of sums, for top_rows.
inline void encode_top_blocks(gpu::Batch& batch, ma_context* ctx, uint32_t slots, const BufferPtr& lo,
                              const BufferPtr& hi, const BufferPtr& zero_hits, const BufferPtr& blocks) {
    batch.dispatch("ma_tpch_top_blocks", MATopBlocksParams{slots, 0u},
                   {gpu::bind_new(lo, ctx), gpu::bind_new(hi, ctx), gpu::bind_new(zero_hits, ctx),
                    gpu::bind_new(blocks, ctx)},
                   gpu::groups(slots, uint64_t(MA_TPCH_TOP_BLOCK) * MA_GPU_SIMD_GROUPS));
}

// The best `count` rows of a table of sums, best first. `load(slot, row)` returns false for an empty
// slot and sets row.rev, by which `better` orders first. Visits the blocks by falling maximum, until
// no other block can hold a better row.
template<class Row, class Load, class Better>
inline std::vector<Row> top_rows(const BufferPtr& block_buf, ma_context* ctx, uint32_t slots, size_t count,
                                 Load&& load, Better&& better) {
    const auto* blocks = reinterpret_cast<const uint64_t*>(read(block_buf.get(), ctx).data);
    std::vector<uint32_t> heap;
    for (uint32_t b = 0; b < gpu::groups(slots, MA_TPCH_TOP_BLOCK); ++b)
        if (blocks[b]) heap.push_back(b);
    auto lower = [&](uint32_t a, uint32_t b) { return blocks[a] < blocks[b]; };
    std::make_heap(heap.begin(), heap.end(), lower);
    if (!heap.empty() && blocks[heap.front()] - 1 > static_cast<uint64_t>(INT64_MAX))
        throw Error(MA_EOVERFLOW, "revenue exceeds int64");
    std::vector<Row> top;
    // Rows that tie with the last one can still be better by their other columns.
    while (!heap.empty() && (top.size() < count || blocks[heap.front()] - 1 >= top.back().rev)) {
        const uint64_t first = uint64_t(heap.front()) * MA_TPCH_TOP_BLOCK;
        for (uint64_t slot = first; slot < std::min<uint64_t>(first + MA_TPCH_TOP_BLOCK, slots); ++slot) {
            Row row;
            if (!load(static_cast<uint32_t>(slot), row)) continue;
            if (top.size() == count) {
                if (!better(row, top.back())) continue;
                top.pop_back();
            }
            top.insert(std::upper_bound(top.begin(), top.end(), row, better), row);
        }
        std::pop_heap(heap.begin(), heap.end(), lower);
        heap.pop_back();
    }
    return top;
}

inline bool try_const_i32_col(const MappedParquet& mp, int col, int32_t& out_val) noexcept {
    if (mp.column(col).physical_type != PT_INT32) return false;
    bool first = true;
    int32_t val = 0;
    for (int rg = 0; rg < mp.num_row_groups(); ++rg) {
        if (!mp.row_group(rg).num_rows) continue;
        const auto& cm = mp.row_group(rg).columns[col];
        if (!cm.has_i32_minmax || !cm.has_zero_nulls || cm.min_i32 != cm.max_i32) return false;
        if (first) { val = cm.min_i32; first = false; }
        else if (cm.min_i32 != val) return false;
    }
    if (first) return false;
    out_val = val;
    return true;
}

inline void parallel_zero(void* ptr, size_t bytes) {
    if (bytes < (2u << 20)) {
        std::memset(ptr, 0, bytes);
        return;
    }
    auto* base = static_cast<uint8_t*>(ptr);
    const unsigned lanes = parallel::hardware_lanes();
    parallel::run_lanes(lanes, [&](unsigned lane) {
        const size_t beg = (bytes * lane) / lanes;
        const size_t end = (bytes * (lane + 1)) / lanes;
        if (beg < end) std::memset(base + beg, 0, end - beg);
    });
}

template<class Out, class Fn>
inline bool read_rg_mapped_i32(const MappedParquet& mp, int rg, int col, Out* dst, RowGroupPages& pages, Fn&& fn) {
    return read_rg_mapped<int32_t>(mp, rg, col, dst, pages, [&](int32_t v, bool&) { return Out(fn(v)); });
}

template<class Out, class Fn>
inline bool read_rg_mapped_i64(const MappedParquet& mp, int rg, int col, Out* dst, RowGroupPages& pages, Fn&& fn) {
    return read_rg_mapped<int64_t>(mp, rg, col, dst, pages, fn);
}

// False if a row group of an INT32 column has another number than this one, whatever its statistics say.
inline bool has_only(const MappedParquet& mp, int rg, int col, int32_t value, std::vector<uint8_t>& scratch,
                     RowGroupPages& pages) {
    if (scratch.size() < size_t(mp.row_group(rg).num_rows)) scratch.resize(size_t(mp.row_group(rg).num_rows));
    return read_rg_mapped<int32_t>(mp, rg, col, scratch.data(), pages, [value](int32_t v, bool& valid) {
        valid = v == value;
        return uint8_t(0);
    });
}

inline bool read_rg_i32(const MappedParquet& mp, int rg, int col, int32_t* dst, RowGroupPages& pages) {
    return read_rg_mapped<int32_t>(mp, rg, col, dst, pages, [](int32_t v, bool&) { return v; });
}

template<class Rows>
inline bool read_rg_i64(const MappedParquet& mp, const Rows& rows, int col, int64_t* dst, RowGroupPages& pages) {
    return read_rg_mapped<int64_t>(mp, rows, col, dst, pages, [](int64_t v, bool&) { return v; });
}

// One row group of an INT32 or INT64 column.
inline bool read_rg_int(const MappedParquet& mp, int rg, int col, int64_t* dst, RowGroupPages& pages) {
    if (mp.column(col).physical_type != PT_INT32) return read_rg_i64(mp, rg, col, dst, pages);
    return read_rg_mapped<int32_t>(mp, rg, col, dst, pages, [](int32_t v, bool&) { return int64_t(v); });
}

// One row group of a column of 64-bit values. Points into `pages` if they lie there one after the other, and
// into `copy` otherwise.
inline bool open_rg_i64_view(const MappedParquet& mp, int rg, int col, const int64_t*& out,
                             std::vector<int64_t>& copy, RowGroupPages& pages) {
    out = nullptr;
    const ColumnView view = pages.get(mp, rg, col);
    if (!view || value_width(mp.column(col)) != sizeof(int64_t)) return false;
    if (view.parts.empty()) return true;
    const ColumnPart& first = view.parts.front();
    if (view.parts.size() == 1 && first.plain && reinterpret_cast<uintptr_t>(first.data) % alignof(int64_t) == 0) {
        out = reinterpret_cast<const int64_t*>(first.data);
        return true;
    }
    const int64_t rows = mp.row_group(rg).num_rows;
    if (copy.size() < size_t(rows)) copy.resize(size_t(rows));
    out = copy.data();
    return read_rg_i64(mp, rg, col, copy.data(), pages);
}

// Zeroes the words of a bit for each row that need it before mark_less() runs for all row groups.
inline void clear_shared_words(const MappedParquet& mp, uint32_t* bits) {
    for (int rg = 0; rg < mp.num_row_groups(); ++rg) {
        const auto first = uint64_t(mp.rg_offset(rg)), last = first + uint64_t(mp.row_group(rg).num_rows);
        if (first % 32) std::memset(bits + first / 32, 0, ((last + 31) / 32 - first / 32) * 4);
        else if (last % 32) bits[last / 32] = 0;
    }
}

// Date columns of one row group, as days since the earliest date in any of them.
class DayColumns {
public:
    // False if a column cannot be read or the dates are more than 65535 days apart.
    bool read(const MappedParquet& mp, int rg, std::initializer_list<int> columns, RowGroupPages& pages) {
        int32_t first = INT32_MAX, last = INT32_MIN;
        const auto widen = [&](const ColumnPart& dates) {
            const uint8_t* const from = dates.data;
            const int64_t count = dates.rows;
            int32_t low = first, high = last;  // not in memory, for the sake of vector instructions
            for (int64_t i = 0; i < count; ++i) {
                low = std::min(low, load_value<int32_t>(from, i));
                high = std::max(high, load_value<int32_t>(from, i));
            }
            first = low;
            last = high;
        };
        for (const int col : columns) {
            const ColumnView view = pages.get(mp, rg, col);
            if (!view || value_width(mp.column(col)) != sizeof(int32_t)) return false;
            widen(view.dictionary);
            for (const ColumnPart& part : view.parts)
                if (part.plain) widen(part);
        }
        if (int64_t(last) - first > UINT16_MAX) return false;
        first_ = first;
        rows_ = size_t(mp.row_group(rg).num_rows);
        if (days_.size() < columns.size() * rows_) days_.resize(columns.size() * rows_);
        uint16_t* out = days_.data();
        for (const int col : columns) {
            if (!read_rg_mapped<int32_t>(mp, rg, col, out, pages,
                    [first](int32_t date, bool&) { return uint16_t(date - first); })) return false;
            out += rows_;
        }
        return true;
    }

    int64_t first() const noexcept { return first_; }  // the date that is day 0
    const uint16_t* operator[](size_t column) const noexcept { return days_.data() + column * rows_; }

private:
    std::vector<uint16_t> days_;
    size_t rows_ = 0;
    int32_t first_ = 0;
};

inline bool read_col_int_parallel(const MappedParquet& mp, int col, int64_t* dst) {
    const int nrg = mp.num_row_groups();
    if (!nrg) return true;
    std::atomic<int> next{0};
    std::atomic<bool> ok{true};
    const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(nrg), parallel::hardware_lanes());
    parallel::run_lanes(lanes, [&](unsigned) {
        RowGroupPages pages;
        for (;;) {
            const int task = next.fetch_add(1, std::memory_order_relaxed);
            if (task >= nrg || !ok.load(std::memory_order_relaxed)) break;
            const int rg = mp.nth(task);
            if (!read_rg_int(mp, rg, col, dst + mp.rg_offset(rg), pages))
                ok = false;
        }
    });
    return ok.load();
}

// Sets found[i] to 1 for the strings of a part of a column that have both words in order, and to 0 for the others.
inline bool find_in_order(const ColumnPart& strings, uint8_t* found, OrderedWords& words) {
    static_assert(OrderedWords::kPad <= PaddedBuffer::kBack);
    const size_t bytes = size_t(strings.end - strings.data);
    words.start(0, strings.rows, found);
    return words.more(strings.data, bytes) && words.filled(bytes);
}

// The same for one row group or RowRange.
template<class Rows>
inline bool read_rg_in_order_str(const MappedParquet& mp, const Rows& rows, int col, uint8_t* found,
                                 OrderedWords& words, RowGroupPages& pages) {
    const ColumnView view = pages.get(mp, rows, col);
    if (!view || mp.column(col).physical_type != PT_BYTE_ARRAY) return false;
    IndexTable<uint8_t> table(view);
    if (view.dictionary.rows && !find_in_order(view.dictionary, table.data(), words)) return false;
    for (const ColumnPart& part : view.parts) {
        if (!(part.plain ? find_in_order(part, found, words) : table.map(part, found))) return false;
        found += part.rows;
    }
    return true;
}

// All strings of a small table's column.
inline bool read_all_strings(const MappedParquet& mp, int col, std::vector<std::string>& out) {
    out.clear();
    RowGroupPages pages;
    std::vector<std::string> values;  // of the dictionary, or of all rows
    std::vector<uint32_t> ids;
    for (int rg = 0; rg < mp.num_row_groups(); ++rg) {
        values.clear();
        ids.resize(size_t(mp.row_group(rg).num_rows));
        if (!read_rg_mapped_str(mp, rg, col, ids.data(), pages, [&](std::string_view s) {
                values.emplace_back(s);
                return uint32_t(values.size() - 1);
            })) return false;
        for (uint32_t id : ids) out.push_back(values[id]);
    }
    return true;
}

// A column of 64-bit values.
struct WideColumn {
    const MappedParquet* file = nullptr;
    int column = -1;
};

// Decodes whole columns, one buffer each, on the CPU and the GPU together. The query's own work on
// the other columns belongs in `meanwhile(wave)`, which runs it with wave.run() and returns false if
// it fails. `other_us` estimates that work in microseconds with every core busy.
template <class Meanwhile>
bool load_columns(ma_context* ctx, const std::vector<WideColumn>& columns, std::vector<BufferPtr>& out,
                  double other_us, Meanwhile&& meanwhile) {
    out.clear();
    std::vector<MTL::Buffer*> resources;
    het::JobList jobs;
    for (const auto& [file, column] : columns) {
        auto buffer = gpu::scratch(ctx, std::max<uint64_t>(16, uint64_t(file->num_rows()) * 8), Fill::unfilled);
        const uint64_t address = gpu::address(buffer.get(), ctx);
        if (!jobs.add(*file, column, {8, mutable_data(buffer.get()), address})) return false;
        if (address) resources.push_back(gpu::resource(buffer.get(), ctx));
        out.push_back(std::move(buffer));
    }
    het::DecodeWave wave(ctx, jobs.build(), resources, other_us, [](const het::PageJob& job, RowGroupPages& pages) {
        return read_rg_i64(*job.file, job.range(), job.column, reinterpret_cast<int64_t*>(job.host), pages);
    });
    return meanwhile(wave) && wave.finish();
}

// How many row groups of 65,536 rows make as much work as a table. Estimates are per such row group. Smaller ones count
// as much, because each of them has to be found, read and set up.
inline double row_group_units(const MappedParquet& mp) noexcept {
    return std::max(double(mp.num_rows()) / (64 << 10), double(mp.num_row_groups()));
}

// Single rows of one row group of a column of 32-bit or 64-bit integers, for when few are needed. Asking for them
// in increasing order is fastest.
class RowPicker {
public:
    bool open(const MappedParquet& mp, int rg, int col, RowGroupPages& pages) {
        *this = {};
        view_ = pages.get(mp, rg, col);
        wide_ = value_width(mp.column(col)) == 8;
        start(0, 0);
        const int32_t type = mp.column(col).physical_type;
        return view_ && (type == PT_INT32 || type == PT_INT64 || is_fixed_decimal(mp.column(col)));
    }

    // False if the column is damaged or has no such row.
    bool get(uint32_t row, int64_t& out) noexcept {
        if (row < begin_) start(0, 0);
        while (part_ < view_.parts.size() && row - begin_ >= uint64_t(view_.parts[part_].rows))
            start(part_ + 1, begin_ + uint64_t(view_.parts[part_].rows));
        if (part_ == view_.parts.size()) return false;
        const ColumnPart& part = view_.parts[part_];
        const uint64_t place = row - begin_;
        if (part.plain) return load(part, place, out);
        uint32_t index = 0;
        return find_index(part, place + part.skip, index) && load(view_.dictionary, index, out);
    }

private:
    void start(size_t part, uint64_t row) noexcept {
        part_ = part;
        begin_ = row;
        run_begin_ = run_end_ = 0;
        if (part < view_.parts.size()) next_ = view_.parts[part].data;
    }
    bool load(const ColumnPart& values, uint64_t i, int64_t& out) const noexcept {
        if (i >= uint64_t(values.rows)) return false;
        out = wide_ ? load_value<int64_t>(values.data, int64_t(i)) : load_value<int32_t>(values.data, int64_t(i));
        return true;
    }
    // Index number `at`, counted from the start of the part's first run.
    bool find_index(const ColumnPart& part, uint64_t at, uint32_t& out) noexcept {
        if (!part.width) return true;  // all indices are 0
        if (at < run_begin_) start(part_, begin_);
        while (at >= run_end_)
            if (!next_run(part)) return false;
        out = repeated_;
        if (run_) {
            const uint64_t bit = (at - run_begin_) * part.width;
            out = uint32_t(load_u64(run_ + bit / 8) >> bit % 8 & ((uint64_t(1) << part.width) - 1));
        }
        return true;
    }
    bool next_run(const ColumnPart& part) noexcept {
        const uint32_t header = rle_header(next_, part.end);
        const uint64_t count = header >> 1;
        const uint64_t bytes = header & 1u ? count * part.width : (part.width + 7) / 8;
        if (!count || uint64_t(part.end - next_) < bytes) return false;
        run_begin_ = run_end_;
        run_end_ += header & 1u ? count * 8 : count;
        run_ = header & 1u ? next_ : nullptr;
        repeated_ = 0;
        if (!run_) std::memcpy(&repeated_, next_, bytes);
        next_ += bytes;
        return true;
    }

    ColumnView view_;
    bool wide_ = false;
    size_t part_ = 0;                       // the current one
    uint64_t begin_ = 0;                    // its first row
    const uint8_t* next_ = nullptr;         // its runs after the current one
    const uint8_t* run_ = nullptr;          // the indices of the current run if they are bit-packed
    uint32_t repeated_ = 0;                 // its index otherwise
    uint64_t run_begin_ = 0, run_end_ = 0;  // its indices, from the start of the part's first run
};

// Helper to build Arrow arrays & export a RecordBatch via Arrow C Data Interface.
inline void check_arrow(const arrow::Status& st) {
    if (!st.ok()) throw Error(MA_EINVAL, st.ToString());
}

inline std::shared_ptr<arrow::Array> make_i64_array(const std::vector<int64_t>& vals) {
    arrow::Int64Builder b;
    check_arrow(b.Reserve(static_cast<int64_t>(vals.size())));
    if (!vals.empty()) check_arrow(b.AppendValues(vals.data(), static_cast<int64_t>(vals.size())));
    std::shared_ptr<arrow::Array> arr;
    check_arrow(b.Finish(&arr));
    return arr;
}

inline std::shared_ptr<arrow::Array> make_i32_array(const std::vector<int32_t>& vals) {
    arrow::Int32Builder b;
    check_arrow(b.Reserve(static_cast<int64_t>(vals.size())));
    if (!vals.empty()) check_arrow(b.AppendValues(vals.data(), static_cast<int64_t>(vals.size())));
    std::shared_ptr<arrow::Array> arr;
    check_arrow(b.Finish(&arr));
    return arr;
}

inline std::shared_ptr<arrow::Array> make_f64_array(const std::vector<double>& vals) {
    arrow::DoubleBuilder b;
    check_arrow(b.Reserve(static_cast<int64_t>(vals.size())));
    if (!vals.empty()) check_arrow(b.AppendValues(vals.data(), static_cast<int64_t>(vals.size())));
    std::shared_ptr<arrow::Array> arr;
    check_arrow(b.Finish(&arr));
    return arr;
}

inline std::shared_ptr<arrow::Array> make_str_array(const std::vector<std::string>& vals) {
    arrow::StringBuilder b;
    check_arrow(b.Reserve(static_cast<int64_t>(vals.size())));
    for (const auto& s : vals) check_arrow(b.Append(s));
    std::shared_ptr<arrow::Array> arr;
    check_arrow(b.Finish(&arr));
    return arr;
}

inline std::shared_ptr<arrow::Array> make_decimal128_array(const std::vector<int64_t>& vals,
                                                           int32_t precision, int32_t scale) {
    arrow::Decimal128Builder b(arrow::decimal128(precision, scale));
    check_arrow(b.Reserve(static_cast<int64_t>(vals.size())));
    for (int64_t v : vals) check_arrow(b.Append(arrow::Decimal128(v)));
    std::shared_ptr<arrow::Array> arr;
    check_arrow(b.Finish(&arr));
    return arr;
}

inline void export_batch(const std::vector<std::shared_ptr<arrow::Field>>& fields,
                         const std::vector<std::shared_ptr<arrow::Array>>& arrays,
                         int64_t rows, ArrowSchema* out_schema, ArrowArray* out_array) {
    if (!out_schema || !out_array) throw Error(MA_EINVAL, "null Arrow export target");
    auto schema = arrow::schema(fields);
    auto batch = arrow::RecordBatch::Make(std::move(schema), rows, arrays);
    check_arrow(arrow::ExportRecordBatch(*batch, out_array, out_schema));
}

// Helper to load dense small region/nation tables (returns nationkey -> nation name for matching region).
struct RegionNations {
    int64_t max_nationkey = 0;
    std::vector<uint8_t> nation_code; // nationkey -> 0 (not in region) or 1..K
    std::vector<std::string> code_name; // code_name[c - 1] = n_name for code c
    std::vector<int64_t> code_nationkey; // code_nationkey[c - 1] = n_nationkey
};

inline RegionNations load_region_nations(const char* root, std::string_view region_name) {
    auto r_mp = open_table(root, "region");
    const int r_key_c = require_int_col(r_mp, "r_regionkey");
    const int r_name_c = require_col(r_mp, "r_name", PT_BYTE_ARRAY);
    const int64_t r_rows = r_mp.num_rows();
    std::vector<int64_t> r_keys(static_cast<size_t>(r_rows));
    std::vector<std::string> r_names;
    if (!read_col_int_parallel(r_mp, r_key_c, r_keys.data()) ||
        !read_all_strings(r_mp, r_name_c, r_names))
        throw Error(MA_ENOTSUP, "failed reading region");

    std::vector<int64_t> match_rkeys;
    for (int64_t i = 0; i < r_rows; ++i) {
        if (r_names[i] != region_name) continue;
        // Two regions with one key would each need a row of the join.
        if (std::find(match_rkeys.begin(), match_rkeys.end(), r_keys[i]) != match_rkeys.end())
            throw Error(MA_ENOTSUP, "duplicate regionkey");
        match_rkeys.push_back(r_keys[i]);
    }

    auto n_mp = open_table(root, "nation");
    const int n_key_c = require_int_col(n_mp, "n_nationkey");
    const int n_reg_c = require_int_col(n_mp, "n_regionkey");
    const int n_name_c = require_col(n_mp, "n_name", PT_BYTE_ARRAY);
    const int64_t n_rows = n_mp.num_rows();
    std::vector<int64_t> n_keys(static_cast<size_t>(n_rows));
    std::vector<int64_t> n_regs(static_cast<size_t>(n_rows));
    std::vector<std::string> n_names;
    if (!read_col_int_parallel(n_mp, n_key_c, n_keys.data()) ||
        !read_col_int_parallel(n_mp, n_reg_c, n_regs.data()) ||
        !read_all_strings(n_mp, n_name_c, n_names))
        throw Error(MA_ENOTSUP, "failed reading nation");

    int64_t max_nk = 0;
    for (int64_t i = 0; i < n_rows; ++i) {
        if (n_keys[i] < 0 || n_keys[i] > 4096) throw Error(MA_ENOTSUP, "non-dense nationkey");
        max_nk = std::max(max_nk, n_keys[i]);
    }
    RegionNations out;
    out.max_nationkey = max_nk;
    out.nation_code.assign(static_cast<size_t>(max_nk + 1), 0u);
    for (int64_t i = 0; i < n_rows; ++i) {
        if (std::find(match_rkeys.begin(), match_rkeys.end(), n_regs[i]) != match_rkeys.end()) {
            if (out.nation_code[n_keys[i]] != 0u) throw Error(MA_ENOTSUP, "duplicate nationkey");
            if (out.code_name.size() >= 254) throw Error(MA_ENOTSUP, "too many nations in region");
            out.code_name.push_back(n_names[i]);
            out.code_nationkey.push_back(n_keys[i]);
            out.nation_code[n_keys[i]] = static_cast<uint8_t>(out.code_name.size());
        }
    }
    return out;
}

} // namespace ma::parquet_scan::tpch
