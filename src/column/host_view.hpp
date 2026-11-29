#pragma once
// Fused ingestion (ADR 0022): caller memory described by ma_host_view, checked
// once and read in place by the host routes.
#include "ma_arrow.h"
#include "ma/detail/backend.hpp"
#include "ma/detail/cpu.hpp"
#include "ma/detail/parallel.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <new>

namespace ma::detail::host {
struct View {
    const uint8_t* values;
    const uint8_t* validity;
    uint64_t validity_offset;
    uint64_t length;
    uint32_t width;
    uint32_t value_class;
};

inline View checked_view(const ma_host_view* view) {
    if (!view || view->struct_size < sizeof(ma_host_view))
        throw Error(MA_EINVAL, "host view is missing or structurally incomplete");
    if (view->abi_version != MA_ARROW_ABI_VERSION || view->reserved != 0)
        throw Error(MA_ENOTSUP, "unsupported host view version or reserved field");
    const bool wide = view->byte_width == 4 || view->byte_width == 8;
    const bool narrow = view->byte_width == 1 || view->byte_width == 2;
    if (view->value_class > MA_HOST_FLOAT || !(wide || (narrow && view->value_class != MA_HOST_FLOAT)))
        throw Error(MA_ENOTSUP, "unsupported host view width or value class");
    if (view->length && !view->values) throw Error(MA_EINVAL, "nonempty host view requires values");
    (void)cpu::multiply(view->length, view->byte_width, "host view size overflow");
    if (view->validity) (void)cpu::add(view->validity_bit_offset, view->length, "host validity range overflow");
    else if (view->validity_bit_offset) throw Error(MA_EINVAL, "host validity offset without a bitmap");
    return {static_cast<const uint8_t*>(view->values), static_cast<const uint8_t*>(view->validity),
            view->validity_bit_offset, view->length, view->byte_width, view->value_class};
}

// [0, count) as consecutive pieces whose inner boundaries are multiples of
// `alignment`: bounds[p] to bounds[p + 1] is piece p. There are up to
// parallel::max_lanes pieces of at least `least` rows, more than there are
// cores, so that the faster cores take more of them. Returns how many.
using Bounds = std::array<uint64_t, parallel::max_lanes + 1>;
inline unsigned split(uint64_t count, uint64_t least, uint64_t alignment, Bounds& bounds) noexcept {
    const uint64_t units = (count + alignment - 1) / alignment;
    const uint64_t least_units = std::max<uint64_t>(1, (least + alignment - 1) / alignment);
    const unsigned pieces = parallel::hardware_lanes() == 1
        ? 1u : static_cast<unsigned>(std::clamp<uint64_t>(units / least_units, 1, parallel::max_lanes));
    for (unsigned piece = 0; piece <= pieces; ++piece)
        bounds[piece] = std::min(count, (units * piece / pieces) * alignment);
    bounds[pieces] = count;
    return pieces;
}

// fn(begin, end) for [0, count) in consecutive pieces of `length` rows, on every
// core. Unlike split(), the number of pieces has no bound: work whose cost per
// row varies between cores (random reads, or the slower efficiency cores) wants
// many short pieces so that no core is left finishing a long one.
template<class F> void for_pieces(uint64_t count, uint64_t length, F&& fn) {
    const uint64_t pieces = count / length + (count % length != 0);
    if (pieces <= 1 || parallel::hardware_lanes() == 1) {
        if (count) fn(uint64_t{0}, count);
        return;
    }
    parallel::EarliestError failed;
    auto step = [&](uint64_t piece) noexcept {
        try {
            fn(piece * length, std::min(count, (piece + 1) * length));
        } catch (const Error& error) {
            failed.record(piece, error.status, error.what());
        } catch (const std::bad_alloc&) {
            failed.record(piece, MA_EOOM, "native allocation failed");
        } catch (const std::exception& error) {
            failed.record(piece, MA_EBACKEND, error.what());
        } catch (...) {
            failed.record(piece, MA_EBACKEND, "unknown native exception");
        }
    };
#ifdef __APPLE__
    using Step = decltype(step);
    dispatch_apply_f(static_cast<size_t>(pieces), static_cast<dispatch_queue_t>(nullptr), &step,
                     [](void* context, size_t piece) noexcept { (*static_cast<Step*>(context))(piece); });
#else
    std::atomic<uint64_t> next{0};
    parallel::run_lanes(parallel::hardware_lanes(), [&](unsigned) {
        for (uint64_t piece; (piece = next.fetch_add(1, std::memory_order_relaxed)) < pieces;) step(piece);
    });
#endif
    failed.rethrow();
}

inline void check_execution(ma_execution execution) {
    if (execution != MA_EXECUTION_CPU && execution != MA_EXECUTION_GPU && execution != MA_EXECUTION_AUTO)
        throw Error(MA_EINVAL, "invalid execution mode");
    if (execution == MA_EXECUTION_GPU) throw Error(MA_ENOTSUP, "host routes run on the CPU");
}
} // namespace ma::detail::host
