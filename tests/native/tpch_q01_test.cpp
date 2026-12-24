// Both halves of TPC-H Q1 (src/parquet/tpch_q01.hpp) against a plain loop over the same rows: the
// codes and counts, and the sums of prices for pages that the CPU decodes, pages that the GPU
// decodes and pages that the GPU hands back, in any order and from several threads. Links the
// core's internal C++ symbols; Metal builds with the Parquet plugin only.
#include "tpch_q01.hpp"
#include "ma_runtime.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <utility>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s failed line %d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

namespace {
using namespace ma::detail;
using namespace ma::parquet_scan;
using namespace ma::parquet_scan::tpch;

// The limits of the fast path, as numbers so that a changed constant is caught.
constexpr int64_t highest_price = 42949672;
constexpr uint32_t highest_rate = 100, all_units = 255;

struct Rows {
    q01::Columns columns;
    std::vector<int64_t> prices;
    size_t size() const { return prices.size(); }
};

// Random rows of every category. Some have the largest values that are allowed.
Rows random_rows(size_t rows, uint32_t rates, std::mt19937& random) {
    Rows out;
    out.columns.resize(rows);
    out.prices.resize(rows);
    for (size_t i = 0; i < rows; ++i) {
        const bool extreme = random() % 8 == 0;
        out.columns.kept[i] = random() % 4 != 0;
        out.columns.flag[i] = uint8_t(random() % 3);
        out.columns.status[i] = uint8_t(random() % 2);
        out.columns.units[i] = uint8_t(extreme ? all_units : random() % (all_units + 1));
        out.columns.discount[i] = uint8_t(extreme ? 0 : random() % (rates + 1));
        out.columns.tax[i] = uint8_t(extreme ? rates : random() % (rates + 1));
        out.prices[i] = extreme ? highest_price : int64_t(random() % (highest_price + 1));
    }
    return out;
}

q01::Totals plain_totals(const Rows& in) {
    q01::Totals totals{};
    for (size_t i = 0; i < in.size(); ++i) {
        if (!in.columns.kept[i]) continue;
        q01::Sums& sums = totals[in.columns.flag[i] * 2 + in.columns.status[i]];
        const __uint128_t price = __uint128_t(in.prices[i]), discounted = price * (100 - in.columns.discount[i]);
        sums.units += in.columns.units[i];
        sums.price += price;
        sums.discounted += discounted;
        sums.charge += discounted * (100 + in.columns.tax[i]);
        sums.discount += in.columns.discount[i];
        ++sums.rows;
    }
    return totals;
}

// Both have no padding, so equal bytes are equal sums.
bool same(const q01::Totals& a, const q01::Totals& b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

void codes_and_counts() {
    std::mt19937 random(1);
    for (const size_t rows : {0, 1, 15, 16, 17, 255, 1000, (1 << 20) + 21}) {
        const Rows in = random_rows(rows, highest_rate, random);
        std::vector<uint16_t> codes(rows + 1, 7);
        q01::Counts counts;
        q01::encode(in.columns, rows, codes.data(), counts);
        CHECK(codes[rows] == 7);
        uint8_t highest = 0;
        for (size_t i = 0; i < rows; ++i) {
            const uint32_t category = in.columns.flag[i] * 2 + in.columns.status[i];
            const uint32_t discount = in.columns.discount[i], tax = in.columns.tax[i];
            CHECK(codes[i] == (in.columns.kept[i] ? (category * 101 + discount) * 101 + tax : 65535));
            highest = std::max({highest, in.columns.discount[i], in.columns.tax[i]});
        }
        CHECK(counts.highest_rate == highest);
        q01::Totals totals{};
        counts.add_to(totals);
        q01::Totals wanted = plain_totals(in);
        for (q01::Sums& sums : wanted) sums.price = sums.discounted = sums.charge = 0;
        CHECK(same(totals, wanted));
    }
}

// Who decodes a page. The GPU cannot decode a page that comes back, so its kernel reads wrong prices, and a lane
// decodes the page again before or after its codes are written.
enum class Page { cpu, gpu, back_early, back_late };

// Plays the wave for a table whose prices are cut into pages of these sizes. The codes come in `parts`.
class Wave {
public:
    Wave(ma_context* context, const Rows& rows, std::vector<size_t> sizes, std::vector<Page> pages,
         const std::vector<size_t>& parts)
        : context_(context), rows_(rows), pages_(std::move(pages)),
          codes_(gpu::scratch(context, rows.size() * sizeof(uint16_t), Fill::unfilled)),
          prices_(gpu::scratch(context, rows.size() * sizeof(int64_t), Fill::unfilled)), jobs_(sizes.size()),
          counts_(parallel::max_lanes) {
        auto* const prices = reinterpret_cast<int64_t*>(mutable_data(prices_.get()));
        // The jobs of a wave need not be in the order of their rows.
        size_t first = 0;
        for (size_t i = 0; i < sizes.size(); ++i) {
            het::PageJob& job = jobs_[(i + 5) % sizes.size()];
            job.rows = int64_t(sizes[i]);
            job.host = reinterpret_cast<uint8_t*>(prices + first);
            first += sizes[i];
        }
        CHECK(first == rows.size());
        for (size_t j = 0; j < jobs_.size(); ++j)
            if (pages_[j] == Page::gpu) decode(j);
            else std::fill_n(prices + first_row(j), jobs_[j].rows, -1);
        for (const size_t part : parts) begins_.push_back(begins_.back() + part);
        CHECK(begins_.back() == rows.size());
        sums_.emplace(context, codes_.get(), prices_.get(), jobs_);
    }
    Wave(ma_context* context, const Rows& rows, std::vector<size_t> sizes, std::vector<Page> pages)
        : Wave(context, rows, sizes, std::move(pages), sizes) {}

    // What happens in a wave: a number for each page, one for the batch with all pages of the GPU, and one for each
    // part of the codes.
    std::vector<size_t> events() const {
        std::vector<size_t> all(jobs_.size() + begins_.size());
        for (size_t i = 0; i < all.size(); ++i) all[i] = i;
        return all;
    }
    // Lets it happen in the given order on so many lanes, and adds everything up.
    bool run(const std::vector<size_t>& events, unsigned lanes, q01::Totals& totals) {
        std::atomic<size_t> next{0};
        parallel::run_lanes(lanes, [&](unsigned lane) {
            for (size_t i; (i = next.fetch_add(1)) < events.size();) {
                const size_t event = events[i];
                if (event > jobs_.size()) encode(lane, begins_[event - jobs_.size() - 1], begins_[event - jobs_.size()]);
                else if (event == jobs_.size()) submit(lane);
                else if (pages_[event] == Page::cpu) decoded(lane, event);
            }
        });
        // Long enough for the kernels to read the wrong prices of the pages that come back.
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        for (size_t j = 0; j < jobs_.size(); ++j)
            if (pages_[j] == Page::back_late) decoded(unsigned(j) % lanes, j);
        uint8_t highest = 0;
        for (const q01::Counts& counts : counts_) {
            counts.add_to(totals);
            highest = std::max(highest, counts.highest_rate);
        }
        return sums_->add_to(totals, highest);
    }

private:
    size_t first_row(size_t job) const { return size_t(jobs_[job].host - mutable_data(prices_.get())) / sizeof(int64_t); }
    void decode(size_t job) { std::memcpy(jobs_[job].host, &rows_.prices[first_row(job)], size_t(jobs_[job].rows) * 8); }
    void decoded(unsigned lane, size_t job) {
        decode(job);
        sums_->decoded(lane, jobs_[job]);
    }
    void encode(unsigned lane, size_t first, size_t end) {
        const size_t rows = end - first;
        q01::Columns in;
        in.resize(rows);
        auto copy = [&](std::vector<uint8_t> q01::Columns::* column) {
            std::memcpy((in.*column).data(), (rows_.columns.*column).data() + first, rows);
        };
        copy(&q01::Columns::kept);
        copy(&q01::Columns::flag);
        copy(&q01::Columns::status);
        copy(&q01::Columns::units);
        copy(&q01::Columns::discount);
        copy(&q01::Columns::tax);
        q01::encode(in, rows, reinterpret_cast<uint16_t*>(mutable_data(codes_.get())) + first, counts_[lane]);
        sums_->encoded(lane, int64_t(first), int64_t(rows));
    }
    void submit(unsigned lane) {
        std::vector<const het::PageJob*> jobs;
        for (size_t j = 0; j < jobs_.size(); ++j)
            if (pages_[j] != Page::cpu) jobs.push_back(&jobs_[j]);
        if (jobs.empty()) return;
        auto done = std::make_shared<gpu::Fence>();
        gpu::Batch batch(context_);
        batch.signal(*done);
        decoding_ = batch.commit_overlapped();
        sums_->submitted(std::move(jobs), std::move(done));
        for (size_t j = 0; j < jobs_.size(); ++j)
            if (pages_[j] == Page::back_early) decoded(lane, j);
    }

    ma_context* context_;
    const Rows& rows_;
    std::vector<Page> pages_;
    BufferPtr codes_, prices_;
    std::vector<het::PageJob> jobs_;
    std::vector<size_t> begins_{0};  // of the parts of the codes, and the end
    std::optional<q01::PriceSums> sums_;
    std::vector<q01::Counts> counts_;  // of each lane
    std::unique_ptr<gpu::OverlappedBatch> decoding_;
};

void sums_in_any_order(ma_context* context) {
    std::mt19937 random(2);
    for (int round = 0; round < 40; ++round) {
        // Several hundred pages take more than one kernel. Large ones take more than one task.
        std::vector<size_t> sizes(round % 4 == 0 ? 350 : 24);
        std::vector<Page> pages;
        size_t rows = 0;
        for (size_t& size : sizes) {
            size = 1 + random() % (sizes.size() > 100 ? 300 : 9000);
            if (random() % 24 == 0) size = 65535 + random() % 3;
            if (random() % 48 == 0) size = 150000;
            rows += size;
            pages.push_back(Page(round % 5 == 4 ? random() % 2 : random() % 4));
        }
        const Rows table = random_rows(rows, round % 2 ? 10 : highest_rate, random);
        // The codes come with the rows of a page, or with others, among them none.
        std::vector<size_t> parts;
        for (size_t left = round % 3 ? rows : 0; left; left -= parts.back())
            parts.push_back(std::min<size_t>(left, random() % (round % 5 ? 12000 : 70000)));
        Wave wave(context, table, sizes, pages, parts.empty() ? sizes : parts);
        auto events = wave.events();
        std::shuffle(events.begin(), events.end(), random);
        q01::Totals totals{};
        CHECK(wave.run(events, round % 3 == 0 ? 1 : 8, totals));
        CHECK(same(totals, plain_totals(table)));
    }
}

// 65536 rows of the largest values fill the kernel's 32-bit cells, and the sums of all rows need
// more than 64 bits.
void largest_sums(ma_context* context) {
    const size_t rows = 22'000'000;
    Rows table;
    table.columns.resize(rows);
    std::fill_n(table.columns.kept.begin(), rows, 1);
    std::fill_n(table.columns.units.begin(), rows, all_units);
    std::fill_n(table.columns.tax.begin(), rows, highest_rate);
    table.prices.assign(rows, highest_price);
    for (const Page page : {Page::cpu, Page::gpu}) {
        Wave wave(context, table, {rows / 2, rows / 2}, {page, page});
        q01::Totals totals{};
        CHECK(wave.run(wave.events(), 2, totals));
        CHECK(totals[0].charge == __uint128_t(rows) * highest_price * 100 * 200 && totals[0].charge >> 64 == 1);
        CHECK(same(totals, plain_totals(table)));
    }
}

// A price that is out of bounds is found on both sides, also in rows that the date leaves out.
void prices_out_of_bounds(ma_context* context) {
    std::mt19937 random(3);
    Rows table = random_rows(3000, 10, random);
    for (const Page page : {Page::cpu, Page::gpu, Page::back_early, Page::back_late}) {
        for (const int64_t price : {int64_t{-1}, highest_price + 1, int64_t{1} << 32, INT64_MAX, INT64_MIN}) {
            for (const uint8_t kept : {0, 1}) {
                const size_t row = random() % table.size();
                const int64_t valid = std::exchange(table.prices[row], price);
                table.columns.kept[row] = kept;
                Wave wave(context, table, {1000, 2000}, {page, page});
                q01::Totals totals{};
                CHECK(!wave.run(wave.events(), 1, totals));
                table.prices[row] = valid;
            }
        }
        Wave wave(context, table, {1000, 2000}, {page, page});
        q01::Totals totals{};
        CHECK(wave.run(wave.events(), 1, totals));
        CHECK(same(totals, plain_totals(table)));
    }
}
} // namespace

int main() {
    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = MA_BUFFER_METAL;
    options.flags = MA_CONTEXT_POISON_UNWRITTEN;
    options.memory_limit_bytes = 1ull << 30;
    ma_context* context = nullptr;
    CHECK(ma_context_create(&options, &context) == MA_OK);
    codes_and_counts();
    sums_in_any_order(context);
    largest_sums(context);
    prices_out_of_bounds(context);
    ma_context_release(context);
    std::printf("tpch q01: codes, counts and sums match plain loops\n");
    return 0;
}
