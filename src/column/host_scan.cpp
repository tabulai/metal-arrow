// Fused ingestion (ADR 0022): running sums computed straight from caller memory.
#include "host_view.hpp"
#include "ma/detail/options.hpp"
#include "ma/detail/storage.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

namespace {
using namespace ma::detail;

// A first pass adds up each piece, a second writes the running sums with the
// total of the pieces before. Sums wrap, so unsigned arithmetic serves signed
// and unsigned columns alike. The input is read twice and the output written
// once, which moves less memory than adding the carries to the output later.
//
// Each piece goes to whichever core is free, so the slower efficiency cores and
// a core that is busy elsewhere hold nothing up. Shorter pieces than these cost
// a small column more in waking cores than they save.
template<class U> void cum_sum(const uint8_t* in, uint8_t* out, uint64_t length) {
    constexpr uint64_t most = 4096; // pieces
    const uint64_t span = std::max<uint64_t>(131072, length / most + (length % most != 0));
    std::array<U, most + 1> before{}; // before[piece]: the total of the pieces before it
    if (length > span) {
        host::for_pieces(length, span, [&](uint64_t begin, uint64_t end) {
            U sum = 0;
            for (uint64_t row = begin; row < end; ++row) {
                U value;
                std::memcpy(&value, in + row * sizeof(U), sizeof(U));
                sum = static_cast<U>(sum + value);
            }
            before[begin / span + 1] = sum;
        });
        for (uint64_t piece = 1; piece <= most; ++piece) before[piece] = static_cast<U>(before[piece] + before[piece - 1]);
    }
    host::for_pieces(length, span, [&](uint64_t begin, uint64_t end) {
        U sum = before[begin / span];
        for (uint64_t row = begin; row < end; ++row) {
            U value;
            std::memcpy(&value, in + row * sizeof(U), sizeof(U));
            sum = static_cast<U>(sum + value);
            std::memcpy(out + row * sizeof(U), &sum, sizeof(U));
        }
    });
}
} // namespace

extern "C" ma_status ma_host_cum_sum(ma_context* context, const ma_host_view* values,
                                     const ma_host_scan_options* options, ma_execution execution, ma_buffer** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "host cum_sum output pointer is null");
        host::check_execution(execution);
        const host::View view = host::checked_view(values);
        const auto& opts = checked_options(options, MA_ARROW_ABI_VERSION);
        if (opts.overflow != MA_OVERFLOW_WRAP) throw Error(MA_ENOTSUP, "host cum_sum only wraps on overflow");
        if (view.value_class == MA_HOST_FLOAT || view.width < 4)
            throw Error(MA_ENOTSUP, "host cum_sum takes 4- or 8-byte integers");
        if (view.validity) throw Error(MA_ENOTSUP, "host cum_sum does not take validity");
        const uint64_t bytes = view.length * view.width; // checked by checked_view
        auto charge = reserve(context, padded_capacity(bytes, context));
        auto result = allocate_reserved(context, charge, bytes, Fill::unfilled);
        if (bytes) {
            if (view.width == 4) cum_sum<uint32_t>(view.values, mutable_data(result.get()), view.length);
            else cum_sum<uint64_t>(view.values, mutable_data(result.get()), view.length);
        }
        *out = result.release();
    });
}
