#pragma once
// The two halves of TPC-H Q1. The CPU turns six columns into one 16-bit code per row and adds up
// what does not depend on prices. The prices are added up by code while the wave still decodes
// others: each page on the side that decoded it.

#include "zstd_het.hpp"
#include "../kernels/tpch_fused.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <span>
#include <vector>
#ifdef __ARM_FEATURE_DOTPROD
#include <arm_neon.h>
#endif

namespace ma::parquet_scan::tpch::q01 {

using namespace ma::detail;

// The sums of a category, in the order in which the plan returns them.
struct Sums {
    __uint128_t units, price, discounted, charge, discount, rows;
};
using Totals = std::array<Sums, MA_Q01_CATEGORIES>;

// The columns of a row group, a byte per row.
struct Columns {
    std::vector<uint8_t> kept;                  // 0 for rows that the date leaves out
    std::vector<uint8_t> flag, status;          // below 3 and 2; the category is 2 * flag + status
    std::vector<uint8_t> units, discount, tax;  // the rates in hundredths, below MA_Q01_RATES

    void resize(size_t rows) {
        for (auto* column : {&kept, &flag, &status, &units, &discount, &tax})
            if (column->size() < rows) column->resize(rows);
    }
};

// By category, what does not depend on prices.
struct Counts {
    std::array<uint64_t, MA_Q01_CATEGORIES> units{}, discount{}, rows{};
    uint8_t highest_rate = 0;  // of all discounts and taxes

    void add_to(Totals& totals) const {
        for (uint32_t k = 0; k < MA_Q01_CATEGORIES; ++k) {
            totals[k].units += units[k];
            totals[k].discount += discount[k];
            totals[k].rows += rows[k];
        }
    }
};

// Writes the code of each row and adds the rows to `counts`.
inline void encode(const Columns& in, size_t rows, uint16_t* codes, Counts& counts) {
    size_t i = 0;
#ifdef __ARM_FEATURE_DOTPROD
    const uint8x16_t one = vdupq_n_u8(1), rates = vdupq_n_u8(MA_Q01_RATES);
    uint8x16_t highest = vdupq_n_u8(0);
    while (rows - i >= 16) {
        // Short enough for sums of 32 bits.
        const size_t end = i + std::min<size_t>(rows - i, 1 << 20) / 16 * 16;
        uint32x4_t unit_sums[MA_Q01_CATEGORIES] = {}, discount_sums[MA_Q01_CATEGORIES] = {};
        uint32x4_t row_sums[MA_Q01_CATEGORIES] = {};
        for (; i < end; i += 16) {
            const uint8x16_t left_out = vceqzq_u8(vld1q_u8(&in.kept[i]));
            const uint8x16_t category = vsliq_n_u8(vld1q_u8(&in.status[i]), vld1q_u8(&in.flag[i]), 1);
            const uint8x16_t units = vld1q_u8(&in.units[i]);
            const uint8x16_t discount = vld1q_u8(&in.discount[i]), tax = vld1q_u8(&in.tax[i]);
            highest = vmaxq_u8(highest, vmaxq_u8(discount, tax));
            const uint8x16_t counted = vorrq_u8(category, left_out);
            for (uint32_t k = 0; k < MA_Q01_CATEGORIES; ++k) {
                const uint8x16_t mine = vandq_u8(vceqq_u8(counted, vdupq_n_u8(uint8_t(k))), one);
                unit_sums[k] = vdotq_u32(unit_sums[k], mine, units);
                discount_sums[k] = vdotq_u32(discount_sums[k], mine, discount);
                row_sums[k] = vdotq_u32(row_sums[k], mine, one);
            }
            uint16x8_t low = vaddw_u8(vmull_u8(vget_low_u8(category), vget_low_u8(rates)), vget_low_u8(discount));
            uint16x8_t high = vaddw_high_u8(vmull_high_u8(category, rates), discount);
            low = vaddw_u8(vmulq_n_u16(low, MA_Q01_RATES), vget_low_u8(tax));
            high = vaddw_high_u8(vmulq_n_u16(high, MA_Q01_RATES), tax);
            // All bits set is MA_Q01_LEFT_OUT.
            vst1q_u16(codes + i, vorrq_u16(low, vreinterpretq_u16_u8(vzip1q_u8(left_out, left_out))));
            vst1q_u16(codes + i + 8, vorrq_u16(high, vreinterpretq_u16_u8(vzip2q_u8(left_out, left_out))));
        }
        for (uint32_t k = 0; k < MA_Q01_CATEGORIES; ++k) {
            counts.units[k] += vaddlvq_u32(unit_sums[k]);
            counts.discount[k] += vaddlvq_u32(discount_sums[k]);
            counts.rows[k] += vaddlvq_u32(row_sums[k]);
        }
    }
    counts.highest_rate = std::max(counts.highest_rate, vmaxvq_u8(highest));
#endif
    for (; i < rows; ++i) {
        counts.highest_rate = std::max({counts.highest_rate, in.discount[i], in.tax[i]});
        if (!in.kept[i]) {
            codes[i] = MA_Q01_LEFT_OUT;
            continue;
        }
        const uint32_t category = in.flag[i] * 2u + in.status[i];
        codes[i] = uint16_t((category * MA_Q01_RATES + in.discount[i]) * MA_Q01_RATES + in.tax[i]);
        counts.units[category] += in.units[i];
        counts.discount[category] += in.discount[i];
        ++counts.rows[category];
    }
}

// Adds each price to the sum of its code. False if a price is negative or too large.
inline bool add_prices(const uint16_t* codes, const int64_t* prices, size_t rows, uint64_t* sums) {
    uint64_t largest = 0;
    size_t i = 0;
    for (; i + 4 <= rows; i += 4) {
        uint64_t next;  // one load for four codes
        std::memcpy(&next, codes + i, sizeof(next));
        for (size_t k = 0; k < 4; ++k, next >>= 16) {
            const uint64_t price = uint64_t(prices[i + k]);
            largest = std::max(largest, price);
            sums[uint16_t(next)] += price;
        }
    }
    for (; i < rows; ++i) {
        largest = std::max(largest, uint64_t(prices[i]));
        sums[codes[i]] += uint64_t(prices[i]);
    }
    return largest <= MA_Q01_MAX_PRICE;
}

// Adds up the prices of each job of a wave once the codes of its rows are written and its page is decoded: on
// the lane that finds both ready, or for pages of the GPU in a kernel behind the batch that decodes them.
class PriceSums final : public het::PageFollower {
public:
    // Both buffers hold a value for each row, and must outlive this like the jobs, which have all rows between them.
    PriceSums(ma_context* context, const ma_buffer* codes, const ma_buffer* prices, std::span<const het::PageJob> jobs)
        : context_(context), codes_(codes), prices_(prices),
          code_(reinterpret_cast<const uint16_t*>(read(codes, context).data)),
          price_(reinterpret_cast<const int64_t*>(read(prices, context).data)),
          jobs_(jobs), by_row_(jobs.size()), states_(jobs.size()), parts_(jobs.size()) {
        std::iota(by_row_.begin(), by_row_.end(), size_t(0));
        std::sort(by_row_.begin(), by_row_.end(), [&](size_t a, size_t b) { return jobs[a].host < jobs[b].host; });
        for (size_t i = 0; i < jobs.size(); ++i) states_[i] = uint64_t(jobs[i].rows);
    }

    // The codes of these rows are written.
    void encoded(unsigned lane, int64_t first, int64_t rows) {
        const int64_t end = first + rows;
        auto job = std::partition_point(by_row_.begin(), by_row_.end(),
                                        [&](size_t i) { return first_row(jobs_[i]) + jobs_[i].rows <= first; });
        for (; job != by_row_.end() && first_row(jobs_[*job]) < end; ++job) {
            const int64_t begin = first_row(jobs_[*job]);
            const uint64_t new_codes = uint64_t(std::min(end, begin + jobs_[*job].rows) - std::max(first, begin));
            const uint64_t before = states_[*job].fetch_sub(new_codes, std::memory_order_acq_rel);
            if (!new_codes || (before & kMissing) != new_codes) continue;
            if (before & kDecoded) add(lane, jobs_[*job]);
            if (before >= kPart) start_when_ready(*parts_[before / kPart - 1], 1);
        }
    }
    void decoded(unsigned lane, const het::PageJob& job) override {
        if (!(states_[index(job)].fetch_or(kDecoded, std::memory_order_acq_rel) & kMissing)) add(lane, job);
    }
    void submitted(std::vector<const het::PageJob*> jobs, std::shared_ptr<gpu::Fence> done) override {
        for (size_t first = 0; first < jobs.size(); first += kPartPages)
            submit(std::span(jobs).subspan(first, std::min(jobs.size() - first, kPartPages)), done);
    }

    // Adds all sums to the totals once the wave is over. False if a price is negative or too large.
    bool add_to(Totals& totals, uint32_t highest_rate) {
        bool valid = valid_.load();
        const uint32_t parts = part_count_.load();
        for (uint32_t i = 0; i < parts; ++i) {
            Part& part = *parts_[i];
            part.work->wait();
            const auto* tasks = reinterpret_cast<const MAQ01Task*>(read(part.tasks.get(), context_).data);
            for (size_t t = 0; t < part.jobs.size(); ++t) {
                // The CPU has added up the pages that came back from the GPU.
                if (states_[part.jobs[t]].load() & kDecoded) continue;
                valid &= !tasks[t].invalid;
                for (uint32_t k = 0; k < MA_Q01_CATEGORIES; ++k) {
                    totals[k].price += tasks[t].sums[k].price;
                    totals[k].discounted += tasks[t].sums[k].discounted;
                    totals[k].charge += tasks[t].sums[k].charge;
                }
            }
        }
        for (const auto& sums : lane_sums_)
            if (!sums.empty()) add_codes(sums, highest_rate, totals);
        if (parts) record_gpu(context_, 1, 0, 0, 0);
        return valid;
    }

private:
    // Pages of a GPU batch that one kernel adds up, once the codes of all are written. With the pages
    // of a whole batch, one late page would hold back all others.
    struct Part {
        std::vector<size_t> jobs;  // of each task
        BufferPtr tasks;
        std::shared_ptr<gpu::Fence> decoded;
        std::atomic<uint32_t> missing{0};  // pages without all codes
        std::unique_ptr<gpu::OverlappedBatch> work;  // last, so that it is waited for first
    };
    static constexpr size_t kPartPages = 100;
    // The state of a job is the number of its rows without codes, plus kDecoded once its page is there, plus kPart
    // times the number of its part, from 1 on.
    static constexpr uint64_t kDecoded = uint64_t(1) << 32, kMissing = kDecoded - 1, kPart = 2 * kDecoded;

    size_t index(const het::PageJob& job) const noexcept { return size_t(&job - jobs_.data()); }
    int64_t first_row(const het::PageJob& job) const { return reinterpret_cast<const int64_t*>(job.host) - price_; }

    void submit(std::span<const het::PageJob* const> jobs, const std::shared_ptr<gpu::Fence>& decoded) {
        const uint32_t place = part_count_.fetch_add(1);
        parts_[place] = std::make_unique<Part>();
        Part& part = *parts_[place];
        part.decoded = decoded;
        part.missing = uint32_t(jobs.size());
        std::vector<MAQ01Task> tasks;
        for (const het::PageJob* job : jobs) {
            const int64_t end = first_row(*job) + job->rows;
            for (int64_t first = first_row(*job); first < end; first += MA_Q01_MAX_ROWS) {
                tasks.push_back({uint32_t(first), uint32_t(std::min<int64_t>(end - first, MA_Q01_MAX_ROWS)), 0, {}});
                part.jobs.push_back(index(*job));
            }
        }
        part.tasks = gpu::scratch(context_, tasks.size() * sizeof(MAQ01Task), Fill::unfilled);
        std::memcpy(mutable_data(part.tasks.get()), tasks.data(), tasks.size() * sizeof(MAQ01Task));
        const uint64_t number = (place + 1) * kPart;
        uint32_t ready = 0;
        for (const het::PageJob* job : jobs)
            ready += !(states_[index(*job)].fetch_or(number, std::memory_order_acq_rel) & kMissing);
        if (ready) start_when_ready(part, ready);
    }

    // The codes of so many more pages are written. The last ones start the kernel.
    void start_when_ready(Part& part, uint32_t pages) {
        if (part.missing.fetch_sub(pages, std::memory_order_acq_rel) != pages) return;
        const uint32_t tasks = uint32_t(part.jobs.size());
        gpu::Batch batch(context_);
        batch.wait(*part.decoded);
        batch.dispatch("ma_q01_sums", MAQ01Params{tasks, 0},
                       {gpu::bind_new(codes_, context_), gpu::bind_new(prices_, context_),
                        gpu::bind_new(part.tasks, context_)}, tasks);
        part.work = batch.commit_overlapped();
    }

    void add(unsigned lane, const het::PageJob& job) {
        auto& sums = lane_sums_[lane];
        if (sums.empty()) sums.resize(MA_Q01_LEFT_OUT + 1);
        const int64_t first = first_row(job);
        if (!add_prices(code_ + first, price_ + first, size_t(job.rows), sums.data())) valid_ = false;
    }

    static void add_codes(const std::vector<uint64_t>& sums, uint32_t highest_rate, Totals& totals) {
        for (uint32_t k = 0; k < MA_Q01_CATEGORIES; ++k)
            for (uint32_t discount = 0; discount <= highest_rate; ++discount)
                for (uint32_t tax = 0; tax <= highest_rate; ++tax) {
                    const uint64_t price = sums[(k * MA_Q01_RATES + discount) * MA_Q01_RATES + tax];
                    const __uint128_t discounted = __uint128_t(price) * (100 - discount);
                    totals[k].price += price;
                    totals[k].discounted += discounted;
                    totals[k].charge += discounted * (100 + tax);
                }
    }

    ma_context* context_;
    const ma_buffer *codes_, *prices_;
    const uint16_t* code_;
    const int64_t* price_;
    std::span<const het::PageJob> jobs_;
    std::vector<size_t> by_row_;                 // the jobs in the order of their rows
    std::vector<std::atomic<uint64_t>> states_;  // of the jobs
    std::vector<std::unique_ptr<Part>> parts_;   // at most one per job
    std::atomic<uint32_t> part_count_{0};
    std::array<std::vector<uint64_t>, parallel::max_lanes> lane_sums_;  // by code
    std::atomic<bool> valid_{true};
};

} // namespace ma::parquet_scan::tpch::q01
