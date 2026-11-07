// Independent groups can be reduced in parallel once their row order is known.
#include "ma/detail/sort.hpp"
#include "ma/detail/views.hpp"
#include "ma/detail/correlation.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <thread>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

namespace {
using namespace ma::detail;
using cpu::ValidatedView;

constexpr unsigned max_lanes = 32;
constexpr double quiet_nan = std::bit_cast<double>(uint64_t{0x7ff8000000000000});

ValidatedView index_view(ma_context* ctx, const ma_fixed_width_view* input) {
    auto view = cpu::plain_view(ctx, input, "segment indices cannot have validity");
    if (input->byte_width != 4 && input->byte_width != 8)
        throw Error(MA_EINVAL, "segment indices require unsigned 4- or 8-byte storage");
    return view;
}

template<class T> T at(const uint8_t* base, uint64_t row) {
    T value;
    std::memcpy(&value, base + row * sizeof(T), sizeof(T));
    return value;
}

double median_of(double* values, uint64_t count) {
    // NaNs are already absent. Make the ordering of signed zeros deterministic.
    const auto less = [](double a, double b) {
        return a < b || (a == 0 && b == 0 && std::signbit(a) && !std::signbit(b));
    };
    auto* middle = values + count / 2;
    std::nth_element(values, middle, values + count, less);
    if (count % 2) return *middle;
    const double lower = *std::max_element(values, middle, less);
    const double result = std::midpoint(lower, *middle);
    return std::isnan(result) ? quiet_nan : result;
}

template<class Term> double compensated_sum(uint64_t count, Term term) {
    double total = 0, error = 0;
    for (uint64_t i = 0; i < count; ++i) {
        const double adjusted = term(i) - error;
        const double next = total + adjusted;
        error = (next - total) - adjusted;
        total = next;
    }
    return total;
}

double sample_stddev(const double* values, uint64_t count, double low, double high) {
    if (!std::isfinite(low) || !std::isfinite(high)) return quiet_nan;
    if (low == high) return 0;
    // A shifted two-pass mean retains the spread of closely spaced values at
    // large offsets. For extreme magnitudes normalize BEFORE squaring, so a
    // representable deviation can survive even if its variance cannot.
    const double center = std::midpoint(low, high);
    const double spread = std::max(high - center, center - low);
    const double scale = spread > 0x1p400 || spread < 0x1p-400 ? spread : 1.;
    const auto delta = [&](uint64_t i) { return (values[i] - center) / scale; };
    const double mean = compensated_sum(count, delta) / static_cast<double>(count);
    const auto square = [&](uint64_t i) {
        const double residual = delta(i) - mean;
        return residual * residual;
    };
    return scale * std::sqrt(compensated_sum(count, square) / static_cast<double>(count - 1));
}

struct Lane {
    uint64_t begin = 0, end = 0, scratch_offset = 0;
    bool bad_position = false;
};

unsigned lane_count(uint64_t rows, uint64_t groups) {
    return static_cast<unsigned>(std::max<uint64_t>(1, std::min({rows / 8192 + 1, groups,
            uint64_t(max_lanes), uint64_t(std::thread::hardware_concurrency())})));
}

template<class F> void parallel_lanes(unsigned lanes, F& run) {
    if (lanes == 1) {
        run(0);
        return;
    }
#ifdef __APPLE__
    dispatch_apply_f(lanes, DISPATCH_APPLY_AUTO, &run, [](void* fn, size_t i) { (*static_cast<F*>(fn))(i); });
#else
    std::array<std::jthread, max_lanes - 1> threads;
    for (unsigned i = 1; i < lanes; ++i) threads[i - 1] = std::jthread([&run, i] { run(i); });
    run(0);
#endif
}

// Own the buffers until both results and their validity bitmaps are complete.
struct Output {
    ma_fixed_width_result* destination;
    BufferPtr values, validity;
    uint64_t nulls = 0;

    static BufferPtr buffer(ma_context* ctx, uint64_t bytes, Fill fill) {
        auto capacity = reserve(ctx, padded_capacity(bytes, ctx));
        return allocate_reserved(ctx, capacity, bytes, fill);
    }

    Output(ma_context* ctx, ma_fixed_width_result* dest, uint64_t groups) : destination(dest) {
        if (dest) values = buffer(ctx, cpu::multiply(groups, 8, "segment output size overflow"), Fill::unfilled);
    }
    double* data() const { return values ? reinterpret_cast<double*>(mutable_data(values.get())) : nullptr; }

    void mask(ma_context* ctx, uint64_t groups, const uint8_t* observations, uint8_t required) {
        if (!destination) return;
        for (uint64_t i = 0; i < groups; ++i) nulls += observations[i] < required;
        if (!nulls) return;
        validity = buffer(ctx, cpu::bitmap_bytes(groups), Fill::zero);
        auto* bits = mutable_data(validity.get());
        for (uint64_t i = 0; i < groups; ++i)
            if (observations[i] >= required) cpu::set_bit(bits, i);
    }
    void publish(uint64_t groups) {
        if (destination) *destination = {values.release(), validity.release(), groups, nulls};
    }
};
} // namespace

extern "C" ma_status ma_cpu_segment_median_stddev(ma_context* ctx, const ma_fixed_width_view* offsets,
                                                  const ma_fixed_width_view* positions, const ma_fixed_width_view* values,
                                                  ma_execution mode, ma_fixed_width_result* median,
                                                  ma_fixed_width_result* stddev) {
    using namespace ma::detail;
    return api(ctx, [&] {
        if ((!median && !stddev) || median == stddev)
            throw Error(MA_EINVAL, "request at least one distinct segment result");
        const bool gpu = cpu::gpu_route(mode);
        const auto bounds = index_view(ctx, offsets);
        const auto order = positions ? index_view(ctx, positions) : ValidatedView{};
        const auto source = cpu::validate(ctx, values, false);
        if (values->byte_width != 4 && values->byte_width != 8)
            throw Error(MA_EINVAL, "segment statistics require int32 or float64 values");
        if (!offsets->length) throw Error(MA_EINVAL, "segment offsets need at least one entry");
        if (gpu) throw Error(MA_ENOTSUP, "median and standard deviation require CPU execution");
        const auto offset = [&](uint64_t i) { return cpu::unsigned_at(bounds.value(i), offsets->byte_width); };
        const uint64_t groups = offsets->length - 1;
        const uint64_t first = offset(0), stop = offset(groups);
        if (stop < first || stop > (positions ? positions->length : values->length))
            throw Error(MA_EINVAL, "segment offsets exceed the row order or decrease");

        std::array<Lane, max_lanes> plan{};
        const auto lanes = lane_count(stop - first, groups);
        uint64_t next_group = 0, scratch_size = 0;
        for (unsigned i = 0; i < lanes; ++i) {
            auto& lane = plan[i];
            lane.begin = next_group;
            next_group += groups / lanes + (i < groups % lanes);
            lane.end = next_group;
            lane.scratch_offset = scratch_size;
            uint64_t maximum = 0, last = offset(lane.begin);
            for (uint64_t g = lane.begin; g < lane.end; ++g) {
                const uint64_t end = offset(g + 1);
                if (end < last || end > stop) throw Error(MA_EINVAL, "segment offsets decrease");
                maximum = std::max(maximum, end - last);
                last = end;
            }
            scratch_size += maximum; // disjoint groups, sum of maxima <= stop-first
        }

        Output med(ctx, median, groups), sd(ctx, stddev, groups);
        auto* medians = med.data();
        auto* deviations = sd.data();
        Scratch<uint8_t> observations(ctx, groups);
        {
            // One reusable segment per worker, even for millions of groups.
            Scratch<double> scratch(ctx, scratch_size);
            const auto reduce = [&]<class T, class Position>(T, Position position) {
                auto run = [&](size_t worker) {
                    auto& lane = plan[worker];
                    double* work = scratch_size ? scratch.data() + lane.scratch_offset : nullptr;
                    uint64_t begin = offset(lane.begin);
                    for (uint64_t group = lane.begin; group < lane.end; ++group) {
                        const uint64_t end = offset(group + 1);
                        uint64_t n = 0;
                        double low = std::numeric_limits<double>::infinity(), high = -low;
                        for (uint64_t i = begin; i < end; ++i) {
                            const uint64_t row = position(i);
                            if (row >= values->length) {
                                lane.bad_position = true;
                                return;
                            }
                            if (!source.valid(row)) continue;
                            const double x = at<T>(source.base(), row);
                            if (std::isnan(x)) continue;
                            work[n++] = x;
                            if (deviations) {
                                low = std::min(low, x);
                                high = std::max(high, x);
                            }
                        }
                        begin = end;
                        observations[group] = static_cast<uint8_t>(std::min<uint64_t>(n, 2));
                        if (deviations) deviations[group] = n < 2 ? 0 : sample_stddev(work, n, low, high);
                        if (medians) medians[group] = n ? median_of(work, n) : 0;
                    }
                };
                parallel_lanes(lanes, run);
            };
            const auto typed = [&](auto position) {
                if (values->byte_width == 4) reduce(int32_t{}, position);
                else reduce(double{}, position);
            };
            if (!positions) typed([](uint64_t i) { return i; });
            else if (positions->byte_width == 4) typed([&](uint64_t i) { return at<uint32_t>(order.base(), i); });
            else typed([&](uint64_t i) { return at<uint64_t>(order.base(), i); });
            for (const auto& lane : plan)
                if (lane.bad_position) throw Error(MA_EINVAL, "segment position exceeds input rows");
        }
        med.mask(ctx, groups, observations.data(), 1);
        sd.mask(ctx, groups, observations.data(), 2);
        med.publish(groups);
        sd.publish(groups);
    });
}

extern "C" ma_status ma_cpu_segment_corr_squared_i32(ma_context* ctx, const ma_fixed_width_view* offsets,
                                                      const ma_fixed_width_view* positions, const ma_fixed_width_view* x,
                                                      const ma_fixed_width_view* y, ma_execution mode,
                                                      ma_fixed_width_result* out) {
    using namespace ma::detail;
    return api(ctx, [&] {
        if (!out) throw Error(MA_EINVAL, "missing segment correlation output");
        const bool gpu = cpu::gpu_route(mode);
        const auto bounds = index_view(ctx, offsets);
        const auto order = positions ? index_view(ctx, positions) : ValidatedView{};
        const auto xs = cpu::validate(ctx, x, false), ys = cpu::validate(ctx, y, false);
        if (x->byte_width != 4 || y->byte_width != 4 || x->length != y->length)
            throw Error(MA_EINVAL, "segment correlation requires two equally long int32 views");
        if (!offsets->length) throw Error(MA_EINVAL, "segment offsets need at least one entry");
        if (gpu) throw Error(MA_ENOTSUP, "segment correlation requires CPU execution");

        const auto offset = [&](uint64_t i) { return cpu::unsigned_at(bounds.value(i), offsets->byte_width); };
        const uint64_t groups = offsets->length - 1, first = offset(0), stop = offset(groups);
        if (stop < first || stop > (positions ? positions->length : x->length))
            throw Error(MA_EINVAL, "segment offsets exceed the row order or decrease");
        if (x->length > UINT32_MAX || stop - first > UINT32_MAX)
            throw Error(MA_ENOTSUP, "segment correlation supports fewer than 2^32 rows");
        uint64_t previous = first;
        for (uint64_t g = 1; g <= groups; ++g) {
            const uint64_t end = offset(g);
            if (end < previous || end > stop) throw Error(MA_EINVAL, "segment offsets decrease");
            previous = end;
        }

        Output result(ctx, out, groups);
        double* scores = result.data();
        Scratch<uint8_t> valid(ctx, groups);
        const auto lanes = lane_count(stop - first, groups);
        std::array<bool, max_lanes> invalid_positions{};
        const auto reduce = [&](auto position) {
            auto run = [&](size_t lane) {
                for (uint64_t g = lane; g < groups; g += lanes) {
                    IntegerMoments moments;
                    const uint64_t end = offset(g + 1);
                    for (uint64_t i = offset(g); i < end; ++i) {
                        const uint64_t row = position(i);
                        if (row >= x->length) {
                            invalid_positions[lane] = true;
                            return;
                        }
                        if (xs.valid(row) && ys.valid(row))
                            moments.add(at<int32_t>(xs.base(), row), at<int32_t>(ys.base(), row));
                    }
                    const double r2 = moments.squared_correlation();
                    valid[g] = r2 >= 0;
                    scores[g] = valid[g] ? r2 : 0.;
                }
            };
            parallel_lanes(lanes, run);
        };
        if (!positions) reduce([](uint64_t i) { return i; });
        else if (positions->byte_width == 4) reduce([&](uint64_t i) { return at<uint32_t>(order.base(), i); });
        else reduce([&](uint64_t i) { return at<uint64_t>(order.base(), i); });
        if (std::any_of(invalid_positions.begin(), invalid_positions.end(), [](bool bad) { return bad; }))
            throw Error(MA_EINVAL, "segment position exceeds input rows");
        result.mask(ctx, groups, valid.data(), 1);
        result.publish(groups);
    });
}
