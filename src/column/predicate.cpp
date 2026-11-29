#include "host_view.hpp"
#include "selection_internal.hpp"
#include "ma/detail/gpu.hpp"
#include "ma/detail/keys.hpp"
#include "ma/detail/options.hpp"
#include "ma/detail/policy.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <type_traits>
#include <vector>

namespace {
using namespace ma::detail;
using namespace ma::detail::selection;

void check_execution(ma_execution execution) {
    if (execution != MA_EXECUTION_CPU && execution != MA_EXECUTION_GPU && execution != MA_EXECUTION_AUTO)
        throw Error(MA_EINVAL, "invalid execution mode");
}

const ma_predicate_options& checked_comparison(const ma_predicate_options* options) {
    const auto& opts = checked_options(options, MA_ARROW_ABI_VERSION);
    if (opts.op > MA_COMPARE_GE) throw Error(MA_ENOTSUP, "unknown integer comparison operator");
    return opts;
}

template<class F> void with_integer_key(const ChunkedView& key, F&& run) {
    if (!integer_storage(*key.schema) || extension(*key.schema))
        throw Error(MA_ENOTSUP, "predicate requires a plain integer column");
    visit_integer_type(key.schema->layout.byte_width, key.schema->format[0] >= 'a', run);
}

template<class T> T checked_scalar(uint64_t bits) {
    const auto scalar = static_cast<T>(bits);
    if (static_cast<uint64_t>(scalar) != bits)
        throw Error(MA_EINVAL, "predicate scalar is outside the column type's range");
    return scalar;
}

template<class F> void with_predicate(const ChunkedView& key, const ma_predicate_options* options, F&& run) {
    const auto& opts = checked_comparison(options);
    with_integer_key(key, [&](auto zero) { run(opts, checked_scalar<decltype(zero)>(opts.scalar_bits)); });
}

template<class T> T value_at(const uint8_t* values, uint64_t row) noexcept {
    T value;
    std::memcpy(&value, values + row * sizeof(T), sizeof(T));
    return value;
}

template<uint32_t Op, class T> [[gnu::always_inline]] bool eval_scalar(T v, T scalar) noexcept {
    if constexpr (Op == MA_COMPARE_EQ) return v == scalar;
    else if constexpr (Op == MA_COMPARE_NE) return v != scalar;
    else if constexpr (Op == MA_COMPARE_LT) return v < scalar;
    else if constexpr (Op == MA_COMPARE_LE) return v <= scalar;
    else if constexpr (Op == MA_COMPARE_GT) return v > scalar;
    else return v >= scalar;
}

template<uint32_t Op, class T>
uint64_t compare_partial(const uint8_t* bytes, unsigned count, T scalar) noexcept {
    uint64_t mask = 0;
    for (unsigned lane = 0; lane < count; ++lane) {
        mask |= static_cast<uint64_t>(eval_scalar<Op, T>(value_at<T>(bytes, lane), scalar)) << lane;
    }
    return mask;
}

#if defined(__ARM_NEON)
template<uint32_t BaseOp, class T>
[[gnu::always_inline]] uint64_t compare64_base_neon(const uint8_t* bytes, T scalar) noexcept {
    if constexpr (std::is_same_v<T, int8_t>) {
        const int8x16_t s = vdupq_n_s8(scalar);
        auto cmp = [&](size_t off) noexcept -> uint8x16_t {
            const int8x16_t v = vreinterpretq_s8_u8(vld1q_u8(bytes + off));
            if constexpr (BaseOp == MA_COMPARE_EQ) return vceqq_s8(v, s);
            else if constexpr (BaseOp == MA_COMPARE_LT) return vcltq_s8(v, s);
            else return vcgtq_s8(v, s);
        };
        return simd::pack_mask64_u8(cmp(0), cmp(16), cmp(32), cmp(48));
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        const uint8x16_t s = vdupq_n_u8(scalar);
        auto cmp = [&](size_t off) noexcept -> uint8x16_t {
            const uint8x16_t v = vld1q_u8(bytes + off);
            if constexpr (BaseOp == MA_COMPARE_EQ) return vceqq_u8(v, s);
            else if constexpr (BaseOp == MA_COMPARE_LT) return vcltq_u8(v, s);
            else return vcgtq_u8(v, s);
        };
        return simd::pack_mask64_u8(cmp(0), cmp(16), cmp(32), cmp(48));
    } else if constexpr (std::is_same_v<T, int16_t>) {
        const int16x8_t s = vdupq_n_s16(scalar);
        auto cmp = [&](size_t off) noexcept -> uint16x8_t {
            const int16x8_t v = vreinterpretq_s16_u8(vld1q_u8(bytes + off));
            if constexpr (BaseOp == MA_COMPARE_EQ) return vceqq_s16(v, s);
            else if constexpr (BaseOp == MA_COMPARE_LT) return vcltq_s16(v, s);
            else return vcgtq_s16(v, s);
        };
        return simd::pack_mask64_u8(simd::narrow_mask_u16(cmp(0), cmp(16)),
                                    simd::narrow_mask_u16(cmp(32), cmp(48)),
                                    simd::narrow_mask_u16(cmp(64), cmp(80)),
                                    simd::narrow_mask_u16(cmp(96), cmp(112)));
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        const uint16x8_t s = vdupq_n_u16(scalar);
        auto cmp = [&](size_t off) noexcept -> uint16x8_t {
            const uint16x8_t v = vreinterpretq_u16_u8(vld1q_u8(bytes + off));
            if constexpr (BaseOp == MA_COMPARE_EQ) return vceqq_u16(v, s);
            else if constexpr (BaseOp == MA_COMPARE_LT) return vcltq_u16(v, s);
            else return vcgtq_u16(v, s);
        };
        return simd::pack_mask64_u8(simd::narrow_mask_u16(cmp(0), cmp(16)),
                                    simd::narrow_mask_u16(cmp(32), cmp(48)),
                                    simd::narrow_mask_u16(cmp(64), cmp(80)),
                                    simd::narrow_mask_u16(cmp(96), cmp(112)));
    } else if constexpr (std::is_same_v<T, int32_t>) {
        const int32x4_t s = vdupq_n_s32(scalar);
        auto cmp = [&](size_t off) noexcept -> uint32x4_t {
            const int32x4_t v = vreinterpretq_s32_u8(vld1q_u8(bytes + off));
            if constexpr (BaseOp == MA_COMPARE_EQ) return vceqq_s32(v, s);
            else if constexpr (BaseOp == MA_COMPARE_LT) return vcltq_s32(v, s);
            else return vcgtq_s32(v, s);
        };
        auto cmp16 = [&](size_t off) noexcept -> uint8x16_t {
            return simd::narrow_mask_u32(cmp(off), cmp(off + 16), cmp(off + 32), cmp(off + 48));
        };
        return simd::pack_mask64_u8(cmp16(0), cmp16(64), cmp16(128), cmp16(192));
    } else if constexpr (std::is_same_v<T, uint32_t>) {
        const uint32x4_t s = vdupq_n_u32(scalar);
        auto cmp = [&](size_t off) noexcept -> uint32x4_t {
            const uint32x4_t v = vreinterpretq_u32_u8(vld1q_u8(bytes + off));
            if constexpr (BaseOp == MA_COMPARE_EQ) return vceqq_u32(v, s);
            else if constexpr (BaseOp == MA_COMPARE_LT) return vcltq_u32(v, s);
            else return vcgtq_u32(v, s);
        };
        auto cmp16 = [&](size_t off) noexcept -> uint8x16_t {
            return simd::narrow_mask_u32(cmp(off), cmp(off + 16), cmp(off + 32), cmp(off + 48));
        };
        return simd::pack_mask64_u8(cmp16(0), cmp16(64), cmp16(128), cmp16(192));
    } else if constexpr (std::is_same_v<T, int64_t>) {
        const int64x2_t s = vdupq_n_s64(scalar);
        auto cmp = [&](size_t off) noexcept -> uint64x2_t {
            const int64x2_t v = vreinterpretq_s64_u8(vld1q_u8(bytes + off));
            if constexpr (BaseOp == MA_COMPARE_EQ) return vceqq_s64(v, s);
            else if constexpr (BaseOp == MA_COMPARE_LT) return vcltq_s64(v, s);
            else return vcgtq_s64(v, s);
        };
        auto cmp16 = [&](size_t off) noexcept -> uint8x16_t {
            return simd::narrow_mask_u64(cmp(off), cmp(off + 16), cmp(off + 32), cmp(off + 48),
                                         cmp(off + 64), cmp(off + 80), cmp(off + 96), cmp(off + 112));
        };
        return simd::pack_mask64_u8(cmp16(0), cmp16(128), cmp16(256), cmp16(384));
    } else {
        static_assert(std::is_same_v<T, uint64_t>);
        const uint64x2_t s = vdupq_n_u64(scalar);
        auto cmp = [&](size_t off) noexcept -> uint64x2_t {
            const uint64x2_t v = vreinterpretq_u64_u8(vld1q_u8(bytes + off));
            if constexpr (BaseOp == MA_COMPARE_EQ) return vceqq_u64(v, s);
            else if constexpr (BaseOp == MA_COMPARE_LT) return vcltq_u64(v, s);
            else return vcgtq_u64(v, s);
        };
        auto cmp16 = [&](size_t off) noexcept -> uint8x16_t {
            return simd::narrow_mask_u64(cmp(off), cmp(off + 16), cmp(off + 32), cmp(off + 48),
                                         cmp(off + 64), cmp(off + 80), cmp(off + 96), cmp(off + 112));
        };
        return simd::pack_mask64_u8(cmp16(0), cmp16(128), cmp16(256), cmp16(384));
    }
}
#endif

template<uint32_t Op, class T>
[[gnu::always_inline]] uint64_t compare64(const uint8_t* bytes, T scalar) noexcept {
#if defined(__ARM_NEON)
    if constexpr (Op == MA_COMPARE_EQ) return compare64_base_neon<MA_COMPARE_EQ, T>(bytes, scalar);
    else if constexpr (Op == MA_COMPARE_NE) return ~compare64_base_neon<MA_COMPARE_EQ, T>(bytes, scalar);
    else if constexpr (Op == MA_COMPARE_LT) return compare64_base_neon<MA_COMPARE_LT, T>(bytes, scalar);
    else if constexpr (Op == MA_COMPARE_LE) return ~compare64_base_neon<MA_COMPARE_GT, T>(bytes, scalar);
    else if constexpr (Op == MA_COMPARE_GT) return compare64_base_neon<MA_COMPARE_GT, T>(bytes, scalar);
    else return ~compare64_base_neon<MA_COMPARE_LT, T>(bytes, scalar);
#else
    return compare_partial<Op, T>(bytes, 64, scalar);
#endif
}

struct PredChunk {
    const uint8_t* validity;
    const uint8_t* values;
    uint64_t begin;
    uint64_t end;
    bool all_null;
};

std::vector<PredChunk> resolve_pred_chunks(ma_context* context, const ChunkedView& key) {
    std::vector<PredChunk> result;
    result.reserve(key.chunks->size());
    for (size_t i = 0; i < key.chunks->size(); ++i) {
        const auto& chunk = *(*key.chunks)[i];
        const uint64_t b = static_cast<uint64_t>((*key.offsets)[i]);
        const uint64_t e = static_cast<uint64_t>((*key.offsets)[i + 1]);
        if (b == e) continue;
        const bool all_null = chunk.null_count == chunk.length;
        const auto r = all_null ? selection::Rows{} : rows_of(context, chunk);
        if (!all_null && !r.values) throw Error(MA_EBACKEND, "internal integer predicate column has no values");
        const uint8_t* val_bm = (!all_null && chunk.null_count != 0) ? r.validity : nullptr;
        result.push_back({val_bm, r.values, b, e, all_null});
    }
    return result;
}

// Builds one budgeted bitmap for all payload columns, writing 64-bit aligned
// words in parallel across chunk boundaries (including odd-length chunks).
template<uint32_t Op, class T>
OneChunk cpu_predicate_mask_op(ma_context* context, const ChunkedView& key, T scalar) {
    const auto length = chunks_of(key).rows();
    const auto bytes = cpu::bitmap_bytes(length);
    BufferPtr values;
    if (bytes) {
        const auto chunks = resolve_pred_chunks(context, key);
        auto charge = reserve(context, padded_capacity(bytes, context));
        values = allocate_reserved(context, charge, bytes, Fill::unfilled);
        uint8_t* out = mutable_data(values.get());
        parallel::parallel_ranges(length, 32768, 64, [&](unsigned, uint64_t begin, uint64_t end) {
            auto it = std::upper_bound(chunks.begin(), chunks.end(), begin,
                                       [](uint64_t r, const PredChunk& c) { return r < c.end; });
            for (uint64_t row = begin; row < end;) {
                const auto count = static_cast<unsigned>(std::min<uint64_t>(64, end - row));
                while (it->end <= row) ++it;
                if (count == 64 && row + 64 <= it->end) {
                    uint64_t word = 0;
                    if (!it->all_null) {
                        const uint64_t local = row - it->begin;
                        word = compare64<Op, T>(it->values + local * sizeof(T), scalar);
                        if (it->validity) word &= cpu::load_bits(it->validity, local, 64);
                    }
                    std::memcpy(out + row / 8, &word, sizeof(word));
                    row += 64;
                    continue;
                }
                uint64_t word = 0;
                unsigned filled = 0;
                while (filled < count) {
                    while (it->end <= row + filled) ++it;
                    const auto sub = static_cast<unsigned>(std::min<uint64_t>(count - filled, it->end - (row + filled)));
                    if (!it->all_null) {
                        const uint64_t local = (row + filled) - it->begin;
                        uint64_t sub_bits = compare_partial<Op, T>(it->values + local * sizeof(T), sub, scalar);
                        if (it->validity) sub_bits &= cpu::load_bits(it->validity, local, sub);
                        word |= sub_bits << filled;
                    }
                    filled += sub;
                }
                std::memcpy(out + row / 8, &word, (count + 7) / 8);
                row += count;
            }
        });
    }
    auto schema = std::make_shared<Schema>();
    schema->format = "b";
    schema->layout.kind = LayoutKind::Boolean;
    return OneChunk(result_array(context, std::move(schema), length, 0, nullptr, std::move(values)));
}

template<class T> OneChunk cpu_predicate_mask(ma_context* context, const ChunkedView& key, uint32_t op, T scalar) {
    switch (op) {
    case MA_COMPARE_EQ: return cpu_predicate_mask_op<MA_COMPARE_EQ>(context, key, scalar);
    case MA_COMPARE_NE: return cpu_predicate_mask_op<MA_COMPARE_NE>(context, key, scalar);
    case MA_COMPARE_LT: return cpu_predicate_mask_op<MA_COMPARE_LT>(context, key, scalar);
    case MA_COMPARE_LE: return cpu_predicate_mask_op<MA_COMPARE_LE>(context, key, scalar);
    case MA_COMPARE_GT: return cpu_predicate_mask_op<MA_COMPARE_GT>(context, key, scalar);
    default: return cpu_predicate_mask_op<MA_COMPARE_GE>(context, key, scalar);
    }
}

template<uint32_t Op, class T>
uint64_t cpu_predicate_count_op(ma_context* context, const ChunkedView& key, T scalar) {
    const auto length = chunks_of(key).rows();
    if (!length) return 0;
    const auto chunks = resolve_pred_chunks(context, key);
    std::array<uint64_t, parallel::max_lanes> partials{};
    const unsigned lanes = parallel::parallel_ranges(length, 32768, 64, [&](unsigned lane, uint64_t begin, uint64_t end) {
        uint64_t acc = 0;
        auto it = std::upper_bound(chunks.begin(), chunks.end(), begin,
                                   [](uint64_t r, const PredChunk& c) { return r < c.end; });
        for (uint64_t row = begin; row < end && it != chunks.end();) {
            const uint64_t stop = std::min(end, it->end);
            if (!it->all_null) {
                const uint64_t local0 = row - it->begin;
                const uint64_t sub_len = stop - row;
                uint64_t pos = 0;
                for (; pos + 64 <= sub_len; pos += 64) {
                    uint64_t w = compare64<Op, T>(it->values + (local0 + pos) * sizeof(T), scalar);
                    if (it->validity) w &= cpu::load_bits(it->validity, local0 + pos, 64);
                    acc += static_cast<uint64_t>(std::popcount(w));
                }
                const auto rem = static_cast<unsigned>(sub_len - pos);
                if (rem) {
                    uint64_t w = compare_partial<Op, T>(it->values + (local0 + pos) * sizeof(T), rem, scalar);
                    if (it->validity) w &= cpu::load_bits(it->validity, local0 + pos, rem);
                    acc += static_cast<uint64_t>(std::popcount(w));
                }
            }
            row = stop;
            if (row == it->end) ++it;
        }
        partials[lane] = acc;
    });
    uint64_t total = 0;
    for (unsigned l = 0; l < lanes; ++l) total += partials[l];
    return total;
}

template<class T> uint64_t cpu_predicate_count(ma_context* context, const ChunkedView& key, uint32_t op, T scalar) {
    switch (op) {
    case MA_COMPARE_EQ: return cpu_predicate_count_op<MA_COMPARE_EQ>(context, key, scalar);
    case MA_COMPARE_NE: return cpu_predicate_count_op<MA_COMPARE_NE>(context, key, scalar);
    case MA_COMPARE_LT: return cpu_predicate_count_op<MA_COMPARE_LT>(context, key, scalar);
    case MA_COMPARE_LE: return cpu_predicate_count_op<MA_COMPARE_LE>(context, key, scalar);
    case MA_COMPARE_GT: return cpu_predicate_count_op<MA_COMPARE_GT>(context, key, scalar);
    default: return cpu_predicate_count_op<MA_COMPARE_GE>(context, key, scalar);
    }
}
} // namespace

namespace {
// ---- Fused ingestion (ADR 0022): the same comparisons over caller memory ----
// The count and the select read every input byte once. The filter writes the
// comparison's bitmap in a first pass and sizes its outputs from it, so its
// second pass cannot write more than was counted, whatever the columns hold
// by then.
constexpr uint64_t host_block = 4096;  // rows whose 64 mask words stay in L1
constexpr uint64_t host_piece = 131072; // rows per piece: a multiple of host_block, short enough that
                                       // no core is left finishing a long piece

using HostView = host::View;

template<class F> void with_host_predicate(const HostView& key, const ma_predicate_options* options, F&& run) {
    const auto& opts = checked_comparison(options);
    if (key.value_class == MA_HOST_FLOAT) throw Error(MA_ENOTSUP, "predicate requires an integer key");
    visit_integer_type(key.width, key.value_class == MA_HOST_SIGNED,
                       [&](auto zero) { run(opts.op, checked_scalar<decltype(zero)>(opts.scalar_bits)); });
}

// The comparison results of `rows` (at most host_block) key rows from `row`,
// one bit each, with invalid rows cleared.
template<uint32_t Op, class T>
void host_mask_op(const HostView& key, uint64_t row, uint64_t rows, T scalar, uint64_t* words) noexcept {
    const uint8_t* values = key.values + row * sizeof(T);
    uint64_t done = 0;
    size_t count = 0;
    for (; done + 64 <= rows; done += 64) words[count++] = compare64<Op, T>(values + done * sizeof(T), scalar);
    if (done < rows)
        words[count++] = compare_partial<Op, T>(values + done * sizeof(T), static_cast<unsigned>(rows - done), scalar);
    if (key.validity)
        for (size_t word = 0; word < count; ++word)
            words[word] &= cpu::load_bits(key.validity, key.validity_offset + row + word * 64,
                                          static_cast<unsigned>(std::min<uint64_t>(64, rows - word * 64)));
}

template<class T>
void host_mask(uint32_t op, const HostView& key, uint64_t row, uint64_t rows, T scalar, uint64_t* words) noexcept {
    switch (op) {
    case MA_COMPARE_EQ: return host_mask_op<MA_COMPARE_EQ>(key, row, rows, scalar, words);
    case MA_COMPARE_NE: return host_mask_op<MA_COMPARE_NE>(key, row, rows, scalar, words);
    case MA_COMPARE_LT: return host_mask_op<MA_COMPARE_LT>(key, row, rows, scalar, words);
    case MA_COMPARE_LE: return host_mask_op<MA_COMPARE_LE>(key, row, rows, scalar, words);
    case MA_COMPARE_GT: return host_mask_op<MA_COMPARE_GT>(key, row, rows, scalar, words);
    default: return host_mask_op<MA_COMPARE_GE>(key, row, rows, scalar, words);
    }
}

template<class T> uint64_t host_count(uint32_t op, const HostView& key, T scalar) {
    std::atomic<uint64_t> total{0};
    host::for_pieces(key.length, host_piece, [&](uint64_t begin, uint64_t end) {
        uint64_t words[host_block / 64];
        uint64_t matched = 0;
        for (uint64_t row = begin; row < end; row += host_block) {
            const uint64_t rows = std::min<uint64_t>(host_block, end - row);
            host_mask(op, key, row, rows, scalar, words);
            for (uint64_t word = 0; word < (rows + 63) / 64; ++word)
                matched += static_cast<uint64_t>(std::popcount(words[word]));
        }
        total.fetch_add(matched, std::memory_order_relaxed);
    });
    return total.load(std::memory_order_relaxed);
}

// out[r] = bit r of words ? a[r] : b[r] for `rows` values of V's width.
template<class V>
void host_blend(const uint64_t* words, uint64_t rows, const uint8_t* a, const uint8_t* b, uint8_t* out) noexcept {
    for (uint64_t row = 0; row < rows; ++row) {
        V chosen, other;
        std::memcpy(&chosen, a + row * sizeof(V), sizeof(V));
        std::memcpy(&other, b + row * sizeof(V), sizeof(V));
        if (!((words[row >> 6] >> (row & 63)) & 1)) chosen = other;
        std::memcpy(out + row * sizeof(V), &chosen, sizeof(V));
    }
}

template<class T>
void host_select(uint32_t op, const HostView& key, T scalar, const HostView& a, const HostView& b, uint8_t* out) {
    host::for_pieces(key.length, host_piece, [&](uint64_t begin, uint64_t end) {
        uint64_t words[host_block / 64];
        for (uint64_t row = begin; row < end; row += host_block) {
            const uint64_t rows = std::min<uint64_t>(host_block, end - row);
            host_mask(op, key, row, rows, scalar, words);
            const uint64_t at = row * a.width;
            switch (a.width) {
            case 1: host_blend<uint8_t>(words, rows, a.values + at, b.values + at, out + at); break;
            case 2: host_blend<uint16_t>(words, rows, a.values + at, b.values + at, out + at); break;
            case 4: host_blend<uint32_t>(words, rows, a.values + at, b.values + at, out + at); break;
            default: host_blend<uint64_t>(words, rows, a.values + at, b.values + at, out + at); break;
            }
        }
    });
}

// Appends the rows of [0, rows) whose mask bit is set to dst and returns how
// many. `room` is how many values dst may still receive. The dense loop stores
// up to 64 values ahead of the ones it keeps, so it runs only while that many
// fit and only on complete words; a trailing partial word has no set bit past
// `rows`, so its exact loop reads no row beyond the input.
template<class V>
uint64_t host_compact(const uint64_t* words, uint64_t rows, const uint8_t* src, uint8_t* dst, uint64_t room) noexcept {
    uint64_t kept = 0;
    for (uint64_t first = 0; first < rows; first += 64) {
        uint64_t bits = words[first >> 6];
        if (!bits) continue;
        const uint8_t* values = src + first * sizeof(V);
        const bool complete = first + 64 <= rows;
        if (bits == ~uint64_t{0} && complete) {
            std::memcpy(dst + kept * sizeof(V), values, 64 * sizeof(V));
            kept += 64;
        } else if (complete && std::popcount(bits) > 16 && kept + 64 <= room) {
            for (unsigned row = 0; row < 64; ++row) {
                V value;
                std::memcpy(&value, values + row * sizeof(V), sizeof(V));
                std::memcpy(dst + kept * sizeof(V), &value, sizeof(V));
                kept += (bits >> row) & 1;
            }
        } else {
            for (; bits; bits &= bits - 1) {
                V value;
                std::memcpy(&value, values + static_cast<unsigned>(std::countr_zero(bits)) * sizeof(V), sizeof(V));
                std::memcpy(dst + kept * sizeof(V), &value, sizeof(V));
                ++kept;
            }
        }
    }
    return kept;
}

uint64_t host_compact_width(uint32_t width, const uint64_t* words, uint64_t rows, const uint8_t* src, uint8_t* dst,
                            uint64_t room) noexcept {
    switch (width) {
    case 1: return host_compact<uint8_t>(words, rows, src, dst, room);
    case 2: return host_compact<uint16_t>(words, rows, src, dst, room);
    case 4: return host_compact<uint32_t>(words, rows, src, dst, room);
    default: return host_compact<uint64_t>(words, rows, src, dst, room);
    }
}
} // namespace

extern "C" ma_status ma_host_count_where(ma_context* context, const ma_host_view* key,
                                         const ma_predicate_options* options, ma_execution execution, uint64_t* out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "host count_where output pointer is null");
        host::check_execution(execution);
        const HostView view = host::checked_view(key);
        with_host_predicate(view, options, [&](uint32_t op, auto scalar) { *out = host_count(op, view, scalar); });
    });
}

extern "C" ma_status ma_host_select_where(ma_context* context, const ma_host_view* key, const ma_host_view* when_true,
                                          const ma_host_view* when_false, const ma_predicate_options* options,
                                          ma_execution execution, ma_buffer** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "host select_where output pointer is null");
        host::check_execution(execution);
        const HostView view = host::checked_view(key), a = host::checked_view(when_true), b = host::checked_view(when_false);
        if (a.length != view.length || b.length != view.length || a.width != b.width)
            throw Error(MA_EINVAL, "host select_where views must share a length and the values a width");
        if (view.validity || a.validity || b.validity)
            throw Error(MA_ENOTSUP, "host select_where does not take validity");
        with_host_predicate(view, options, [&](uint32_t op, auto scalar) {
            const uint64_t bytes = cpu::multiply(view.length, a.width, "host select_where output size overflow");
            auto charge = reserve(context, padded_capacity(bytes, context));
            auto result = allocate_reserved(context, charge, bytes, Fill::unfilled);
            if (bytes) host_select(op, view, scalar, a, b, mutable_data(result.get()));
            *out = result.release();
        });
    });
}

extern "C" ma_status ma_host_filter_where(ma_context* context, const ma_host_view* key, const ma_host_view* columns,
                                          uint64_t num_columns, const ma_predicate_options* options,
                                          ma_execution execution, ma_buffer** out_columns, uint64_t* out_rows) {
    return api(context, [&] {
        if (!out_columns || !out_rows) throw Error(MA_EINVAL, "host filter_where output pointer is null");
        host::check_execution(execution);
        const HostView view = host::checked_view(key);
        if (!columns || !num_columns) throw Error(MA_EINVAL, "host filter_where requires at least one column");
        std::vector<HostView> payload;
        if (num_columns > std::numeric_limits<size_t>::max() / sizeof(ma_host_view) ||
            num_columns > payload.max_size())
            throw Error(MA_EOVERFLOW, "host filter_where column array size overflow");
        payload.reserve(static_cast<size_t>(num_columns));
        for (uint64_t index = 0; index < num_columns; ++index) {
            payload.push_back(host::checked_view(columns + index));
            if (payload.back().length != view.length)
                throw Error(MA_EINVAL, "host filter_where columns must have the key's length");
            if (payload.back().validity) throw Error(MA_ENOTSUP, "host filter_where columns do not take validity");
        }
        with_host_predicate(view, options, [&](uint32_t op, auto scalar) {
            // One bit per row, written a lane at a time on 64-row boundaries.
            const uint64_t mask_bytes = cpu::multiply((view.length + 63) / 64, sizeof(uint64_t),
                                                      "host filter_where scratch size overflow");
            auto mask_charge = reserve(context, padded_capacity(mask_bytes, context));
            auto mask = allocate_reserved(context, mask_charge, mask_bytes, Fill::unfilled);
            auto* words = mask_bytes ? reinterpret_cast<uint64_t*>(mutable_data(mask.get())) : nullptr;
            host::Bounds bounds;
            const unsigned pieces = host::split(view.length, host_piece, host_block, bounds);
            std::array<uint64_t, parallel::max_lanes> kept{}, firsts{};
            parallel::run_lanes(pieces, [&](unsigned piece) {
                uint64_t matched = 0;
                for (uint64_t row = bounds[piece]; row < bounds[piece + 1]; row += host_block) {
                    const uint64_t rows = std::min<uint64_t>(host_block, bounds[piece + 1] - row);
                    host_mask(op, view, row, rows, scalar, words + row / 64);
                    for (uint64_t word = 0; word < (rows + 63) / 64; ++word)
                        matched += static_cast<uint64_t>(std::popcount(words[row / 64 + word]));
                }
                kept[piece] = matched;
            });
            uint64_t total = 0;
            for (unsigned piece = 0; piece < pieces; ++piece) {
                firsts[piece] = total;
                total += kept[piece];
            }
            uint64_t capacity = 0;
            for (const auto& column : payload)
                capacity = cpu::add(capacity, padded_capacity(cpu::multiply(total, column.width,
                                                                            "host filter_where output size overflow"),
                                                              context),
                                    "host filter_where output size overflow");
            auto charge = reserve(context, capacity);
            std::vector<BufferPtr> results;
            results.reserve(payload.size());
            for (const auto& column : payload)
                results.push_back(allocate_reserved(context, charge, total * column.width, Fill::unfilled));
            if (total)
                parallel::run_lanes(pieces, [&](unsigned piece) {
                    const uint64_t begin = bounds[piece], rows = bounds[piece + 1] - begin;
                    if (!kept[piece]) return;
                    for (size_t index = 0; index < payload.size(); ++index) {
                        const auto& column = payload[index];
                        const uint64_t written = host_compact_width(
                            column.width, words + begin / 64, rows, column.values + begin * column.width,
                            mutable_data(results[index].get()) + firsts[piece] * column.width, kept[piece]);
                        if (written != kept[piece]) throw Error(MA_EBACKEND, "host filter_where piece count changed");
                    }
                });
            for (size_t index = 0; index < results.size(); ++index) out_columns[index] = results[index].release();
            *out_rows = total;
        });
    });
}

extern "C" ma_status ma_table_filter_where(ma_context* context, const ma_table* table, int64_t column,
                                const ma_predicate_options* options, ma_execution execution, ma_table** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "filter_where output pointer is null");
        check_execution(execution);
        const auto source = table_data(table, context);
        if (column < 0 || static_cast<uint64_t>(column) >= source.columns.size())
            throw Error(MA_EINVAL, "predicate column index is out of range");
        const auto& key = source.columns[static_cast<size_t>(column)];
        with_predicate(key, options, [&](const auto& opts, auto scalar) {
            const uint32_t complexity = static_cast<uint32_t>(std::max<size_t>(1, source.columns.size()));
            policy::Workload workload{policy::OpKind::Select, static_cast<uint64_t>(source.rows), 0, complexity};
            policy::inspect_table(source, workload);
            if (policy::resolve_execution(context, execution, workload)) {
                try {
                    const gpu::IntegerPredicate predicate{opts.op, opts.scalar_bits};
                    *out = filter_table(context, source, key, MA_NULL_SELECTION_DROP, true, &predicate).release();
                    return;
                } catch (const Error& err) {
                    if (!policy::should_fallback_to_cpu(execution, err)) throw;
                }
            }
            const auto mask = cpu_predicate_mask(context, key, opts.op, scalar);
            *out = filter_table(context, source, mask.view(), MA_NULL_SELECTION_DROP, false).release();
        });
    });
}

extern "C" ma_status ma_chunked_count_where(ma_context* context, const ma_chunked_column* column,
                                const ma_predicate_options* options, ma_execution execution, uint64_t* out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "count_where output pointer is null");
        check_execution(execution);
        const auto key = chunked_data(column, context);
        with_predicate(key, options, [&](const auto& opts, auto scalar) {
            policy::Workload workload{policy::OpKind::Scan, chunks_of(key).rows(), 0, 1};
            policy::inspect_chunked(key, workload);
            if (policy::resolve_execution(context, execution, workload)) {
                try {
                    *out = gpu::count_where(context, key, {opts.op, opts.scalar_bits});
                    return;
                } catch (const Error& err) {
                    if (!policy::should_fallback_to_cpu(execution, err)) throw;
                }
            }
            *out = cpu_predicate_count(context, key, opts.op, scalar);
        });
    });
}
