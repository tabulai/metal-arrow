// Construction and segment primitives (ADR 0006): histogram, stable positions,
// gather, COO symmetrization, COO -> CSR, segment boundaries and segment
// reductions. The native routes here define the results, statuses and
// messages the forced-GPU routes reproduce.
#include "ma/detail/cpu.hpp"
#include "ma/detail/gpu.hpp"
#include "ma/detail/policy.hpp"
#include "ma/detail/sort.hpp"
#include "ma/detail/storage.hpp"
#include "ma/detail/views.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>

namespace {
using ma::detail::Error;
using ma::detail::Fill;
using ma::detail::cpu::add;
using ma::detail::cpu::multiply;
using ma::detail::cpu::plain_view;
using ma::detail::cpu::validate;
using ma::detail::cpu::ValidatedView;
namespace gpu = ma::detail::gpu;
namespace parallel = ma::detail::parallel;
namespace policy = ma::detail::policy;
namespace simd = ma::detail::simd;

struct Bytes16 {
    uint64_t low, high;
    bool operator==(const Bytes16&) const = default;
};
static_assert(sizeof(Bytes16) == 16, "Bytes16 must be 16 bytes without padding");

template<class T> T load(const uint8_t* base, uint64_t row) noexcept {
    T value;
    std::memcpy(&value, base + row * sizeof(T), sizeof(T));
    return value;
}
template<class T> void store(uint8_t* base, uint64_t row, T value) noexcept {
    std::memcpy(base + row * sizeof(T), &value, sizeof(T));
}
// Calls f with a value of the unsigned type of a 4- or 8-byte width.
template<class F> void by_unsigned(uint32_t width, F&& f) {
    if (width == 4) f(uint32_t{});
    else f(uint64_t{});
}
// Calls f with a value of the type moving one element of width 1-16.
template<class F> void by_width(uint32_t width, F&& f) {
    switch (width) {
    case 1: f(uint8_t{}); break;
    case 2: f(uint16_t{}); break;
    case 4: f(uint32_t{}); break;
    case 8: f(uint64_t{}); break;
    default: f(Bytes16{}); break;
    }
}
void check_execution(ma_execution execution) {
    if (execution != MA_EXECUTION_CPU && execution != MA_EXECUTION_GPU && execution != MA_EXECUTION_AUTO)
        throw Error(MA_EINVAL, "invalid execution mode");
}
void materialize_host(ma_context* context, ValidatedView& view) {
    if (view.description->values != nullptr)
        view.values = ma::detail::read(view.description->values, context);
    if (view.description->validity != nullptr)
        view.validity = ma::detail::read(view.description->validity, context);
}
ValidatedView unsigned_view(ma_context* context, const ma_fixed_width_view* view, const char* validity_message,
                            const char* width_message, bool host_read = true) {
    auto result = plain_view(context, view, validity_message, host_read);
    if (view->byte_width != 4 && view->byte_width != 8) throw Error(MA_EINVAL, width_message);
    return result;
}
// Reserves the summed capacities of every output, then allocates each in order.
template<size_t N> std::array<ma::detail::BufferPtr, N> allocate_outputs(ma_context* context,
                                                                         const std::array<uint64_t, N>& bytes,
                                                                         const std::array<bool, N>& present,
                                                                         Fill fill) {
    uint64_t capacity = 0;
    for (size_t index = 0; index < N; ++index)
        if (present[index])
            capacity = add(capacity, ma::detail::padded_capacity(bytes[index], context), "output capacity overflow");
    auto reservation = ma::detail::reserve(context, capacity);
    std::array<ma::detail::BufferPtr, N> result;
    for (size_t index = 0; index < N; ++index)
        if (present[index]) result[index] = ma::detail::allocate_reserved(context, reservation, bytes[index], fill);
    return result;
}
uint8_t* data(const ma::detail::BufferPtr& buffer) { return ma::detail::mutable_data(buffer.get()); }
} // namespace

extern "C" ma_status ma_cpu_histogram(ma_context* context, const ma_fixed_width_view* keys, uint64_t bins,
                                      uint32_t count_width, ma_execution execution, ma_buffer** out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "histogram output pointer is null");
        check_execution(execution);
        const bool eager_host = (execution == MA_EXECUTION_CPU);
        auto source = unsigned_view(context, keys, "histogram keys cannot have validity",
                                    "histogram keys require unsigned 4- or 8-byte storage", eager_host);
        if (count_width != 4 && count_width != 8) throw Error(MA_EINVAL, "histogram count width must be 4 or 8");
        const uint64_t bytes = multiply(bins, count_width, "histogram output size overflow");
        if (count_width == 4 && keys->length > UINT32_MAX)
            throw Error(MA_EOVERFLOW, "histogram counts exceed 4-byte storage");

        policy::Workload workload;
        workload.kind = policy::OpKind::Scan;
        workload.rows = keys->length;
        policy::inspect_buffer(keys->values, workload);

        if (policy::resolve_execution(context, execution, workload)) {
            try {
                *out = gpu::histogram(context, *keys, bins, count_width).release();
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }
        if (!eager_host) materialize_host(context, source);

        const uint8_t* base = source.base();
        const uint64_t length = keys->length;
        if (length != 0) {
            std::atomic<bool> bad_key{false};
            by_unsigned(keys->byte_width, [&]<class K>(K) {
                parallel::parallel_for(length, 32768, [&](unsigned, uint64_t begin, uint64_t end) {
                    if (bad_key.load(std::memory_order_relaxed)) return;
                    for (uint64_t row = begin; row < end; ++row) {
                        if (load<K>(base, row) >= bins) {
                            bad_key.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                });
            });
            if (bad_key.load(std::memory_order_relaxed))
                throw Error(MA_EINVAL, "histogram key is outside the bin count");
        }

        if (bins == 0) {
            auto [result] = allocate_outputs<1>(context, {0}, {true}, Fill::unfilled);
            *out = result.release();
            return;
        }

        if (length == 0) {
            auto [result] = allocate_outputs<1>(context, {bytes}, {true}, Fill::zero);
            *out = result.release();
            return;
        }

        const unsigned hw_lanes = parallel::choose_lanes(length, 16384);
        if (hw_lanes <= 1u) {
            auto [result] = allocate_outputs<1>(context, {bytes}, {true}, Fill::zero);
            uint8_t* counts = data(result);
            by_unsigned(keys->byte_width, [&]<class K>(K) {
                by_unsigned(count_width, [&]<class C>(C) {
                    C* bin = reinterpret_cast<C*>(counts); // owned storage is 64-byte aligned
                    for (uint64_t row = 0; row < length; ++row) ++bin[load<K>(base, row)];
                });
            });
            *out = result.release();
            return;
        }

        // Small bin counts: per-lane private histograms + parallel merge (<= 512 KiB).
        const uint64_t max_private_entries = (512ull << 10) / count_width;
        if (bins <= max_private_entries / 2) {
            const unsigned lanes = std::min<unsigned>(hw_lanes, static_cast<unsigned>(max_private_entries / bins));
            if (lanes >= 2u) {
                auto [result] = allocate_outputs<1>(context, {bytes}, {true}, Fill::unfilled);
                uint8_t* counts = data(result);
                const uint64_t total_local = uint64_t(lanes) * bins;
                const uint64_t base_chunk = length / lanes;
                const uint64_t remainder = length % lanes;

                by_unsigned(keys->byte_width, [&]<class K>(K) {
                    by_unsigned(count_width, [&]<class C>(C) {
                        C stack_hist[8192];
                        std::unique_ptr<C[]> heap_hist;
                        C* local_all = stack_hist;
                        if (total_local > 8192) {
                            heap_hist = std::make_unique_for_overwrite<C[]>(static_cast<size_t>(total_local));
                            local_all = heap_hist.get();
                        }

                        parallel::run_lanes(lanes, [&](unsigned l) {
                            C* local = local_all + uint64_t(l) * bins;
                            std::memset(local, 0, static_cast<size_t>(bins * sizeof(C)));
                            const uint64_t b = base_chunk * l + std::min<uint64_t>(l, remainder);
                            const uint64_t e = base_chunk * (l + 1) + std::min<uint64_t>(l + 1, remainder);
                            for (uint64_t row = b; row < e; ++row) ++local[load<K>(base, row)];
                        });

                        C* bin = reinterpret_cast<C*>(counts);
                        if (bins >= 2048) {
                            parallel::parallel_for(bins, 1024, [&](unsigned, uint64_t bb, uint64_t be) {
                                for (uint64_t bucket = bb; bucket < be; ++bucket) {
                                    C sum = 0;
                                    for (unsigned l = 0; l < lanes; ++l)
                                        sum += local_all[uint64_t(l) * bins + bucket];
                                    bin[bucket] = sum;
                                }
                            });
                        } else {
                            for (uint64_t bucket = 0; bucket < bins; ++bucket) {
                                C sum = 0;
                                for (unsigned l = 0; l < lanes; ++l)
                                    sum += local_all[uint64_t(l) * bins + bucket];
                                bin[bucket] = sum;
                            }
                        }
                    });
                });
                *out = result.release();
                return;
            }
        }

        // Large bin counts (including bins >= 65,536): 64-way power-of-2 range-partitioned
        // zero-atomic histogram when scratch headroom permits and keys aren't dominated by
        // a single bucket; otherwise zero-scratch parallel relaxed atomics with L1D combining.
        auto [result] = allocate_outputs<1>(context, {bytes}, {true}, Fill::zero);
        uint8_t* counts = data(result);
        const uint64_t base_chunk = length / hw_lanes;
        const uint64_t remainder = length % hw_lanes;

        by_unsigned(keys->byte_width, [&]<class K>(K) {
            by_unsigned(count_width, [&]<class C>(C) {
                C* bin = reinterpret_cast<C*>(counts);
                constexpr unsigned kParts = 64;
                const uint64_t part_scratch_bytes = length * sizeof(K);
                bool done = false;
                if (length >= 131072 && bins >= 16384 &&
                    ma::detail::available_headroom_bytes(context) >= part_scratch_bytes + (1ull << 20)) {
                    const unsigned bshift = static_cast<unsigned>(std::bit_width(bins - 1)) - 6u;
                    alignas(64) uint64_t tile_counts[parallel::max_lanes][kParts]{};
                    parallel::run_lanes(hw_lanes, [&](unsigned l) {
                        uint64_t* h = tile_counts[l];
                        const uint64_t b = base_chunk * l + std::min<uint64_t>(l, remainder);
                        const uint64_t e = base_chunk * (l + 1) + std::min<uint64_t>(l + 1, remainder);
                        for (uint64_t row = b; row < e; ++row) ++h[load<K>(base, row) >> bshift];
                    });
                    uint64_t part_starts[kParts + 1]{};
                    alignas(64) uint64_t tile_offs[parallel::max_lanes][kParts];
                    uint64_t running = 0, max_part = 0;
                    for (unsigned p = 0; p < kParts; ++p) {
                        part_starts[p] = running;
                        uint64_t sz = 0;
                        for (unsigned l = 0; l < hw_lanes; ++l) {
                            tile_offs[l][p] = running;
                            const uint64_t c = tile_counts[l][p];
                            running += c;
                            sz += c;
                        }
                        max_part = std::max(max_part, sz);
                    }
                    part_starts[kParts] = running;
                    if (max_part <= length / 2) {
                        ma::detail::UninitializedScratch<K> partitioned(context, length);
                        K* pdata = partitioned.data();
                        parallel::run_lanes(hw_lanes, [&](unsigned l) {
                            uint64_t* offs = tile_offs[l];
                            const uint64_t b = base_chunk * l + std::min<uint64_t>(l, remainder);
                            const uint64_t e = base_chunk * (l + 1) + std::min<uint64_t>(l + 1, remainder);
                            constexpr unsigned kBuf = 16;
                            K buf[kParts][kBuf];
                            uint8_t fill[kParts]{};
                            for (uint64_t row = b; row < e; ++row) {
                                const K k = load<K>(base, row);
                                const unsigned p = static_cast<unsigned>(k >> bshift);
                                const unsigned slot = fill[p]++;
                                buf[p][slot] = k;
                                if (slot + 1 == kBuf) {
                                    const uint64_t dst = offs[p];
                                    offs[p] = dst + kBuf;
                                    std::memcpy(pdata + dst, buf[p], kBuf * sizeof(K));
                                    fill[p] = 0;
                                }
                            }
                            for (unsigned p = 0; p < kParts; ++p) {
                                if (fill[p]) std::memcpy(pdata + offs[p], buf[p], fill[p] * sizeof(K));
                            }
                        });
                        std::atomic<unsigned> next_p{0};
                        parallel::run_lanes(hw_lanes, [&](unsigned) {
                            for (;;) {
                                const unsigned p = next_p.fetch_add(1, std::memory_order_relaxed);
                                if (p >= kParts) break;
                                const uint64_t ps = part_starts[p], pe = part_starts[p + 1];
                                for (uint64_t i = ps; i < pe; ++i) ++bin[pdata[i]];
                            }
                        });
                        done = true;
                    }
                }
                if (!done) {
                    // Quick strided sample to detect skew (hot keys benefit from a 512-slot
                    // L1D combining cache to avoid cross-core atomic contention).
                    constexpr unsigned kCacheSize = 512;
                    constexpr unsigned kCacheMask = kCacheSize - 1;
                    uint64_t seen[256];
                    std::memset(seen, 0xFF, sizeof(seen));
                    unsigned sample_hits = 0;
                    const uint64_t step = std::max<uint64_t>(1, length / 256);
                    for (uint64_t s = 0, r = 0; s < 256 && r < length; ++s, r += step) {
                        const uint64_t k = static_cast<uint64_t>(load<K>(base, r));
                        const unsigned h = static_cast<unsigned>((k * 0x9e3779b97f4a7c15ull) >> 56);
                        if (seen[h] == k) ++sample_hits;
                        else seen[h] = k;
                    }
                    const bool skewed = sample_hits >= 16;
                    parallel::run_lanes(hw_lanes, [&](unsigned l) {
                        const uint64_t b = base_chunk * l + std::min<uint64_t>(l, remainder);
                        const uint64_t e = base_chunk * (l + 1) + std::min<uint64_t>(l + 1, remainder);
                        if (b >= e) return;
                        if (skewed) {
                            K ckey[kCacheSize]{};
                            C ccnt[kCacheSize]{};
                            for (uint64_t row = b; row < e; ++row) {
                                const K k = load<K>(base, row);
                                const unsigned slot = static_cast<unsigned>((uint64_t(k) * 0x9e3779b97f4a7c15ull) >> 55) & kCacheMask;
                                if (ccnt[slot] != 0 && ckey[slot] == k) {
                                    ++ccnt[slot];
                                } else {
                                    if (ccnt[slot] != 0)
                                        __atomic_fetch_add(&bin[ckey[slot]], ccnt[slot], __ATOMIC_RELAXED);
                                    ckey[slot] = k;
                                    ccnt[slot] = 1;
                                }
                            }
                            for (unsigned s = 0; s < kCacheSize; ++s) {
                                if (ccnt[s] != 0)
                                    __atomic_fetch_add(&bin[ckey[s]], ccnt[s], __ATOMIC_RELAXED);
                            }
                        } else {
                            K prev = load<K>(base, b);
                            C run = 1;
                            for (uint64_t row = b + 1; row < e; ++row) {
                                const K k = load<K>(base, row);
                                if (k == prev) {
                                    ++run;
                                } else {
                                    __atomic_fetch_add(&bin[prev], run, __ATOMIC_RELAXED);
                                    prev = k;
                                    run = 1;
                                }
                            }
                            __atomic_fetch_add(&bin[prev], run, __ATOMIC_RELAXED);
                        }
                    });
                }
            });
        });
        *out = result.release();
    });
}

extern "C" ma_status ma_cpu_sort_positions(ma_context* context, const ma_fixed_width_view* keys, uint32_t key_bits,
                                           uint32_t order, uint32_t position_width, ma_execution execution,
                                           ma_buffer** out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "sort output pointer is null");
        check_execution(execution);
        const bool eager_host = (execution == MA_EXECUTION_CPU);
        auto source = unsigned_view(context, keys, "raw sort keys cannot have validity",
                                    "sort keys require unsigned 4- or 8-byte storage", eager_host);
        if (key_bits == 0 || key_bits > keys->byte_width * 8u)
            throw Error(MA_EINVAL, "invalid significant key bit count");
        if (order != MA_SORT_ASCENDING && order != MA_SORT_DESCENDING) throw Error(MA_EINVAL, "invalid sort order");
        if (position_width != 4 && position_width != 8) throw Error(MA_EINVAL, "sort position width must be 4 or 8");
        const uint64_t count = keys->length, key_width = keys->byte_width;
        const uint64_t key_bytes = multiply(count, key_width, "sort key size overflow");
        const uint64_t position_bytes = multiply(count, position_width, "sort output size overflow");
        if (position_width == 4 && count > (uint64_t{1} << 32))
            throw Error(MA_EOVERFLOW, "sort positions exceed 4-byte storage");

        policy::Workload workload;
        workload.kind = policy::OpKind::Sort;
        workload.rows = count;
        workload.complexity = (key_bits + 7u) / 8u;
        policy::inspect_buffer(keys->values, workload);

        if (policy::resolve_execution(context, execution, workload)) {
            try {
                *out = gpu::positions(context, *keys, key_bits, order == MA_SORT_DESCENDING, position_width).release();
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }
        if (!eager_host) materialize_host(context, source);

        const uint8_t* key_src = source.base();
        if (key_bits < key_width * 8u && count != 0) {
            std::atomic<bool> bad_key{false};
            parallel::parallel_for(count, 32768, [&](unsigned, uint64_t begin, uint64_t end) {
                if (bad_key.load(std::memory_order_relaxed)) return;
                if (key_width == 4) {
                    const uint32_t mask = ~((uint32_t{1} << key_bits) - 1u);
                    for (uint64_t row = begin; row < end; ++row) {
                        if (load<uint32_t>(key_src, row) & mask) {
                            bad_key.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                } else {
                    const uint64_t mask = ~((uint64_t{1} << key_bits) - 1u);
                    for (uint64_t row = begin; row < end; ++row) {
                        if (load<uint64_t>(key_src, row) & mask) {
                            bad_key.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            });
            if (bad_key.load(std::memory_order_relaxed))
                throw Error(MA_EINVAL, "sort key has bits above key_bits");
        }

        ma::detail::UninitializedScratch<uint8_t> sorted_keys(context, key_bytes), key_scratch(context, key_bytes),
            position_scratch(context, position_bytes);
        auto [result] = allocate_outputs<1>(context, {position_bytes}, {true}, Fill::unfilled);
        uint8_t* positions = data(result);
        uint8_t* sorted_key_ptr = sorted_keys.data();

        if (count != 0) {
            by_unsigned(position_width, [&]<class P>(P) {
                parallel::parallel_for(count, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
                    const uint64_t n = end - begin;
                    std::memcpy(sorted_key_ptr + begin * key_width, key_src + begin * key_width,
                                static_cast<size_t>(n * key_width));
                    for (uint64_t row = begin; row < end; ++row) {
                        store<P>(positions, row, static_cast<P>(row));
                    }
                });
            });
        }

        ma::detail::cpu::radix_sort(sorted_key_ptr, key_scratch.data(), key_width, (key_bits + 7) / 8, positions,
                                    position_scratch.data(), position_width, count,
                                    order == MA_SORT_DESCENDING ? 0xFF : 0);
        *out = result.release();
    });
}

extern "C" ma_status ma_cpu_gather(ma_context* context, const ma_fixed_width_view* values,
                                   const ma_fixed_width_view* indices, ma_execution execution, ma_buffer** out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "gather output pointer is null");
        check_execution(execution);
        const bool eager_host = (execution == MA_EXECUTION_CPU);
        auto source = plain_view(context, values, "gather values cannot have validity", eager_host);
        auto selection = unsigned_view(context, indices, "gather indices cannot have validity",
                                       "gather indices require unsigned 4- or 8-byte storage", eager_host);
        const uint64_t bytes = multiply(indices->length, values->byte_width, "gather output size overflow");

        policy::Workload workload;
        workload.kind = policy::OpKind::Select;
        workload.rows = indices->length;
        policy::inspect_buffer(values->values, workload);
        policy::inspect_buffer(indices->values, workload);

        if (policy::resolve_execution(context, execution, workload)) {
            try {
                *out = gpu::gather(context, *values, *indices).release();
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }
        if (!eager_host) {
            materialize_host(context, source);
            materialize_host(context, selection);
        }

        const uint8_t* index_base = selection.base();
        const uint64_t out_len = indices->length;
        const uint64_t src_len = values->length;
        if (out_len != 0) {
            std::atomic<bool> bad_index{false};
            by_unsigned(indices->byte_width, [&]<class I>(I) {
                parallel::parallel_for(out_len, 32768, [&](unsigned, uint64_t begin, uint64_t end) {
                    if (bad_index.load(std::memory_order_relaxed)) return;
                    for (uint64_t row = begin; row < end; ++row) {
                        if (load<I>(index_base, row) >= src_len) {
                            bad_index.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                });
            });
            if (bad_index.load(std::memory_order_relaxed))
                throw Error(MA_EINVAL, "gather index is outside the source range");
        }

        auto [result] = allocate_outputs<1>(context, {bytes}, {true}, Fill::unfilled);
        uint8_t* target = data(result);
        const uint8_t* value_base = source.base();
        if (out_len != 0) {
            by_unsigned(indices->byte_width, [&]<class I>(I) {
                by_width(values->byte_width, [&]<class V>(V) {
                    parallel::parallel_for(out_len, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
                        for (uint64_t row = begin; row < end; ++row)
                            store<V>(target, row, load<V>(value_base, load<I>(index_base, row)));
                    });
                });
            });
        }
        *out = result.release();
    });
}

extern "C" ma_status ma_cpu_symmetrize_coo(ma_context* context, const ma_fixed_width_view* rows,
                                           const ma_fixed_width_view* columns, const ma_fixed_width_view* values,
                                           uint64_t vertices, uint64_t max_entries, uint32_t id_width,
                                           ma_execution execution, ma_coo_result* out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "symmetrize output pointer is null");
        check_execution(execution);
        const bool eager_host = (execution == MA_EXECUTION_CPU);
        const char* width_message = "COO endpoints require unsigned 4- or 8-byte storage";
        auto first = unsigned_view(context, rows, "COO rows cannot have validity", width_message, eager_host);
        auto second = unsigned_view(context, columns, "COO columns cannot have validity", width_message, eager_host);
        if (columns->byte_width != rows->byte_width) throw Error(MA_EINVAL, "COO columns width differs from rows");
        if (columns->length != rows->length) throw Error(MA_EINVAL, "COO columns length differs from rows");
        ValidatedView payload{};
        if (values != nullptr) {
            payload = plain_view(context, values, "COO values cannot have validity", eager_host);
            if (values->length != rows->length) throw Error(MA_EINVAL, "COO values length differs from rows");
        }
        if (id_width != 4 && id_width != 8) throw Error(MA_EINVAL, "COO id width must be 4 or 8");
        const uint64_t length = rows->length, width = rows->byte_width;
        const uint64_t value_width = values ? values->byte_width : 0;
        const uint64_t most = multiply(length, 2, "symmetrized entry count overflow");
        multiply(most, std::max<uint64_t>({width, value_width, id_width}), "symmetrized output size overflow");
        if (id_width == 4 && length > (uint64_t{1} << 32)) throw Error(MA_EOVERFLOW, "COO ids exceed 4-byte storage");

        policy::Workload workload;
        workload.kind = policy::OpKind::GroupReduce;
        workload.rows = length;
        policy::inspect_buffer(rows->values, workload);
        policy::inspect_buffer(columns->values, workload);
        if (values != nullptr) policy::inspect_buffer(values->values, workload);

        if (policy::resolve_execution(context, execution, workload)) {
            try {
                gpu::symmetrize_coo(context, *rows, *columns, values, vertices, max_entries, id_width, *out);
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }
        if (!eager_host) {
            materialize_host(context, first);
            materialize_host(context, second);
            if (values != nullptr) materialize_host(context, payload);
        }

        const uint8_t *row_base = first.base(), *column_base = second.base();
        const unsigned lanes = parallel::choose_lanes(length, 16384);
        std::array<uint64_t, parallel::max_lanes + 1> tile_bounds{};
        const uint64_t base_chunk = length / lanes;
        const uint64_t remainder = length % lanes;
        for (unsigned l = 0; l <= lanes; ++l) {
            tile_bounds[l] = base_chunk * l + std::min<uint64_t>(l, remainder);
        }

        std::array<uint64_t, parallel::max_lanes> lane_loops{};
        std::atomic<bool> bad_endpoint{false};
        if (length != 0) {
            by_unsigned(rows->byte_width, [&]<class E>(E) {
                parallel::run_lanes(lanes, [&](unsigned l) {
                    const uint64_t b = tile_bounds[l];
                    const uint64_t e = tile_bounds[l + 1];
                    uint64_t local_loops = 0;
                    for (uint64_t row = b; row < e; ++row) {
                        const E src = load<E>(row_base, row), dst = load<E>(column_base, row);
                        if (src >= vertices || dst >= vertices) {
                            bad_endpoint.store(true, std::memory_order_relaxed);
                            return;
                        }
                        local_loops += (src == dst);
                    }
                    lane_loops[l] = local_loops;
                });
            });
            if (bad_endpoint.load(std::memory_order_relaxed))
                throw Error(MA_EINVAL, "edge endpoint is outside the vertex count");
        }

        std::array<uint64_t, parallel::max_lanes> lane_slots{};
        uint64_t loops = 0;
        uint64_t running_slot = 0;
        for (unsigned l = 0; l < lanes; ++l) {
            lane_slots[l] = running_slot;
            const uint64_t tile_rows = tile_bounds[l + 1] - tile_bounds[l];
            running_slot += 2 * tile_rows - lane_loops[l];
            loops += lane_loops[l];
        }
        const uint64_t entries = most - loops;
        if (entries > max_entries) throw Error(MA_EOVERFLOW, "symmetrized entry count exceeds max_entries");

        auto [out_rows, out_columns, out_values, out_ids] = allocate_outputs<4>(
            context, {entries * width, entries * width, entries * value_width, entries * id_width},
            {true, true, values != nullptr, true}, Fill::unfilled);

        if (length != 0) {
            uint8_t *target_rows = data(out_rows), *target_columns = data(out_columns), *ids = data(out_ids);
            by_unsigned(rows->byte_width, [&]<class E>(E) {
                by_unsigned(id_width, [&]<class D>(D) {
                    parallel::run_lanes(lanes, [&](unsigned l) {
                        const uint64_t b = tile_bounds[l];
                        const uint64_t e = tile_bounds[l + 1];
                        uint64_t slot = lane_slots[l];
                        for (uint64_t row = b; row < e; ++row) {
                            const E src = load<E>(row_base, row), dst = load<E>(column_base, row);
                            store<E>(target_rows, slot, src);
                            store<E>(target_columns, slot, dst);
                            store<D>(ids, slot++, static_cast<D>(row));
                            if (src == dst) continue;
                            store<E>(target_rows, slot, dst);
                            store<E>(target_columns, slot, src);
                            store<D>(ids, slot++, static_cast<D>(row));
                        }
                    });
                });
            });
            if (values != nullptr) {
                uint8_t* target_values = data(out_values);
                const uint8_t* value_base = payload.base();
                by_unsigned(rows->byte_width, [&]<class E>(E) {
                    by_width(values->byte_width, [&]<class V>(V) {
                        parallel::run_lanes(lanes, [&](unsigned l) {
                            const uint64_t b = tile_bounds[l];
                            const uint64_t e = tile_bounds[l + 1];
                            uint64_t slot = lane_slots[l];
                            for (uint64_t row = b; row < e; ++row) {
                                const V value = load<V>(value_base, row);
                                store<V>(target_values, slot++, value);
                                if (load<E>(row_base, row) != load<E>(column_base, row))
                                    store<V>(target_values, slot++, value);
                            }
                        });
                    });
                });
            }
        }
        *out = {out_rows.release(), out_columns.release(), out_values.release(), out_ids.release(), entries};
    });
}

namespace {
void check_csr_options(const ma_coo_to_csr_options* options) {
    if (options == nullptr || options->struct_size < sizeof(ma_coo_to_csr_options))
        throw Error(MA_EINVAL, "CSR options are missing or structurally incomplete");
    if (options->abi_version != MA_RUNTIME_ABI_VERSION || options->flags != 0 || options->reserved0 != 0 ||
        options->reserved[0] != 0 || options->reserved[1] != 0)
        throw Error(MA_ENOTSUP, "unsupported CSR options version, flags or reserved field");
    if (options->offset_width != 4 && options->offset_width != 8)
        throw Error(MA_EINVAL, "CSR offset width must be 4 or 8");
    if (options->position_width != 0 && options->position_width != 4 && options->position_width != 8)
        throw Error(MA_EINVAL, "CSR position width must be 0, 4 or 8");
}

template<class K, class O>
void write_sorted_csr_offsets(const uint8_t* sorted_row_base, uint64_t entries, uint64_t num_rows, uint8_t* offsets_out) {
    O* offsets = reinterpret_cast<O*>(offsets_out);
    if (entries == 0) {
        const uint64_t offset_count = num_rows + 1;
        parallel::parallel_for(offset_count, 32768, [&](unsigned, uint64_t begin, uint64_t end) {
            std::fill(offsets + begin, offsets + end, O{0});
        });
        return;
    }
    const uint64_t first_row = load<K>(sorted_row_base, 0);
    const uint64_t last_row = load<K>(sorted_row_base, entries - 1);
    std::fill(offsets, offsets + (first_row + 1), O{0});
    if (entries > 1) {
        parallel::parallel_for(entries - 1, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
            for (uint64_t idx = begin; idx < end; ++idx) {
                const uint64_t prev = load<K>(sorted_row_base, idx);
                const uint64_t curr = load<K>(sorted_row_base, idx + 1);
                if (curr > prev) {
                    const O val = static_cast<O>(idx + 1);
                    std::fill(offsets + (prev + 1), offsets + (curr + 1), val);
                }
            }
        });
    }
    if (last_row < num_rows) {
        std::fill(offsets + (last_row + 1), offsets + (num_rows + 1), static_cast<O>(entries));
    }
}
} // namespace

extern "C" ma_status ma_cpu_coo_to_csr(ma_context* context, const ma_fixed_width_view* rows,
                                       const ma_fixed_width_view* columns, const ma_fixed_width_view* values,
                                       const ma_coo_to_csr_options* options, ma_execution execution,
                                       ma_csr_result* out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "CSR output pointer is null");
        check_execution(execution);
        const bool eager_host = (execution == MA_EXECUTION_CPU);
        auto keys = unsigned_view(context, rows, "CSR rows cannot have validity",
                                  "CSR rows require unsigned 4- or 8-byte storage", eager_host);
        auto targets = unsigned_view(context, columns, "CSR columns cannot have validity",
                                     "CSR columns require unsigned 4- or 8-byte storage", eager_host);
        if (columns->length != rows->length) throw Error(MA_EINVAL, "CSR columns length differs from rows");
        ValidatedView payload{};
        if (values != nullptr) {
            payload = plain_view(context, values, "CSR values cannot have validity", eager_host);
            if (values->length != rows->length) throw Error(MA_EINVAL, "CSR values length differs from rows");
        }
        check_csr_options(options);
        const uint64_t entries = rows->length, num_rows = options->num_rows, num_columns = options->num_columns;
        const uint64_t offset_count = add(num_rows, 1, "CSR offset count overflow");
        const uint64_t offset_bytes = multiply(offset_count, options->offset_width, "CSR offsets size overflow");
        multiply(offset_count, sizeof(uint64_t), "CSR row count size overflow");
        const uint64_t value_width = values ? values->byte_width : 0;
        const uint64_t column_bytes = multiply(entries, columns->byte_width, "CSR output size overflow");
        const uint64_t value_bytes = multiply(entries, value_width, "CSR output size overflow");
        const uint64_t position_bytes = multiply(entries, options->position_width, "CSR output size overflow");
        if (options->offset_width == 4 && entries > UINT32_MAX)
            throw Error(MA_EOVERFLOW, "CSR entries exceed 4-byte offsets");
        if (options->position_width == 4 && entries > (uint64_t{1} << 32))
            throw Error(MA_EOVERFLOW, "CSR positions exceed 4-byte storage");

        policy::Workload workload;
        workload.kind = policy::OpKind::GroupReduce;
        workload.rows = entries;
        policy::inspect_buffer(rows->values, workload);
        policy::inspect_buffer(columns->values, workload);
        if (values != nullptr) policy::inspect_buffer(values->values, workload);

        if (policy::resolve_execution(context, execution, workload)) {
            try {
                gpu::coo_to_csr(context, *rows, *columns, values, *options, *out);
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }
        if (!eager_host) {
            materialize_host(context, keys);
            materialize_host(context, targets);
            if (values != nullptr) materialize_host(context, payload);
        }

        const uint8_t *row_base = keys.base(), *column_base = targets.base();
        bool already_sorted = true;
        if (entries != 0) {
            const unsigned lanes = parallel::choose_lanes(entries, 16384);
            std::array<uint64_t, parallel::max_lanes + 1> tile_bounds{};
            const uint64_t base_chunk = entries / lanes;
            const uint64_t remainder = entries % lanes;
            for (unsigned l = 0; l <= lanes; ++l) {
                tile_bounds[l] = base_chunk * l + std::min<uint64_t>(l, remainder);
            }

            std::array<uint64_t, parallel::max_lanes> lane_bad_entry;
            lane_bad_entry.fill(UINT64_MAX);
            std::array<bool, parallel::max_lanes> lane_bad_is_col{};
            std::array<bool, parallel::max_lanes> lane_sorted;
            lane_sorted.fill(true);

            by_unsigned(rows->byte_width, [&]<class R>(R) {
                by_unsigned(columns->byte_width, [&]<class C>(C) {
                    parallel::run_lanes(lanes, [&](unsigned l) {
                        const uint64_t b = tile_bounds[l];
                        const uint64_t e = tile_bounds[l + 1];
                        if (b >= e) return;
                        bool local_sorted = true;
                        R prev_r = 0;
                        for (uint64_t entry = b; entry < e; ++entry) {
                            const R r = load<R>(row_base, entry);
                            if (r >= num_rows) {
                                lane_bad_entry[l] = entry;
                                lane_bad_is_col[l] = false;
                                return;
                            }
                            const C c = load<C>(column_base, entry);
                            if (c >= num_columns) {
                                lane_bad_entry[l] = entry;
                                lane_bad_is_col[l] = true;
                                return;
                            }
                            if (entry > b && r < prev_r) local_sorted = false;
                            prev_r = r;
                        }
                        lane_sorted[l] = local_sorted;
                    });
                });
            });

            uint64_t min_bad = UINT64_MAX;
            bool bad_is_col = false;
            for (unsigned l = 0; l < lanes; ++l) {
                if (lane_bad_entry[l] < min_bad) {
                    min_bad = lane_bad_entry[l];
                    bad_is_col = lane_bad_is_col[l];
                }
                if (!lane_sorted[l]) already_sorted = false;
            }
            if (min_bad != UINT64_MAX) {
                throw Error(MA_EINVAL, bad_is_col ? "CSR column is outside the column count"
                                                  : "CSR row key is outside the row count");
            }
            if (already_sorted && lanes > 1u) {
                by_unsigned(rows->byte_width, [&]<class R>(R) {
                    for (unsigned l = 1; l < lanes; ++l) {
                        const uint64_t prev_end = tile_bounds[l];
                        if (prev_end > 0 && prev_end < entries) {
                            if (load<R>(row_base, prev_end) < load<R>(row_base, prev_end - 1)) {
                                already_sorted = false;
                                break;
                            }
                        }
                    }
                });
            }
        }

        // Charge the canonical CSR cursor scratch before allocating outputs so budget
        // admission matches the ABI contract regardless of data ordering.
        auto cursors = std::make_unique<ma::detail::UninitializedScratch<uint64_t>>(context, offset_count);
        auto [out_offsets, out_columns, out_values, out_positions] = allocate_outputs<4>(
            context, {offset_bytes, column_bytes, value_bytes, position_bytes},
            {true, true, values != nullptr, options->position_width != 0}, Fill::unfilled);

        if (already_sorted) {
            cursors.reset();
            by_unsigned(rows->byte_width, [&]<class R>(R) {
                by_unsigned(options->offset_width, [&]<class O>(O) {
                    write_sorted_csr_offsets<R, O>(row_base, entries, num_rows, data(out_offsets));
                });
            });
            if (entries != 0) {
                uint8_t* targets_out = data(out_columns);
                uint8_t* values_out = values != nullptr ? data(out_values) : nullptr;
                const uint8_t* value_base = values != nullptr ? payload.base() : nullptr;
                uint8_t* positions_out = options->position_width != 0 ? data(out_positions) : nullptr;
                const uint32_t col_w = columns->byte_width;
                const uint32_t pos_w = options->position_width;
                parallel::parallel_for(entries, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
                    const uint64_t n = end - begin;
                    std::memcpy(targets_out + begin * col_w, column_base + begin * col_w,
                                static_cast<size_t>(n * col_w));
                    if (values_out != nullptr) {
                        std::memcpy(values_out + begin * value_width, value_base + begin * value_width,
                                    static_cast<size_t>(n * value_width));
                    }
                    if (pos_w == 4) {
                        for (uint64_t row = begin; row < end; ++row)
                            store<uint32_t>(positions_out, row, static_cast<uint32_t>(row));
                    } else if (pos_w == 8) {
                        for (uint64_t row = begin; row < end; ++row)
                            store<uint64_t>(positions_out, row, row);
                    }
                });
            }
            *out = {out_offsets.release(), out_columns.release(), out_values.release(), out_positions.release(),
                    entries};
            return;
        }

        const uint32_t sort_kw = (num_rows - 1 <= UINT32_MAX) ? 4u : 8u;
        const uint32_t sort_pw = options->position_width != 0
            ? options->position_width
            : (entries <= UINT32_MAX ? 4u : 8u);
        const uint64_t radix_extra = entries * (2ull * sort_kw + (options->position_width == 0 ? 2ull : 1ull) * sort_pw);
        const uint64_t cursor_bytes = offset_count * sizeof(uint64_t);

        if (entries >= 16384 &&
            ma::detail::available_headroom_bytes(context) + cursor_bytes >= radix_extra) {
            cursors.reset();
            const uint32_t key_bits = 64u - static_cast<uint32_t>(std::countl_zero(num_rows - 1));
            const uint64_t digits = (key_bits + 7u) / 8u;

            ma::detail::UninitializedScratch<uint8_t> sorted_keys(context, entries * sort_kw);
            ma::detail::UninitializedScratch<uint8_t> key_scratch(context, entries * sort_kw);
            ma::detail::UninitializedScratch<uint8_t> pos_scratch(context, entries * sort_pw);
            std::unique_ptr<ma::detail::UninitializedScratch<uint8_t>> local_pos;
            uint8_t* pos_ptr = nullptr;
            if (options->position_width != 0) {
                pos_ptr = data(out_positions);
            } else {
                local_pos = std::make_unique<ma::detail::UninitializedScratch<uint8_t>>(context, entries * sort_pw);
                pos_ptr = local_pos->data();
            }
            uint8_t* sk_ptr = sorted_keys.data();

            by_unsigned(rows->byte_width, [&]<class R>(R) {
                by_unsigned(sort_kw, [&]<class SK>(SK) {
                    by_unsigned(sort_pw, [&]<class P>(P) {
                        parallel::parallel_for(entries, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
                            if constexpr (std::is_same_v<R, SK>) {
                                std::memcpy(sk_ptr + begin * sizeof(SK), row_base + begin * sizeof(R),
                                            static_cast<size_t>((end - begin) * sizeof(SK)));
                            } else {
                                for (uint64_t row = begin; row < end; ++row)
                                    store<SK>(sk_ptr, row, static_cast<SK>(load<R>(row_base, row)));
                            }
                            for (uint64_t row = begin; row < end; ++row) {
                                store<P>(pos_ptr, row, static_cast<P>(row));
                            }
                        });
                    });
                });
            });

            ma::detail::cpu::radix_sort(sk_ptr, key_scratch.data(), sort_kw, digits,
                                        pos_ptr, pos_scratch.data(), sort_pw, entries);

            by_unsigned(sort_kw, [&]<class SK>(SK) {
                by_unsigned(options->offset_width, [&]<class O>(O) {
                    write_sorted_csr_offsets<SK, O>(sk_ptr, entries, num_rows, data(out_offsets));
                });
            });

            uint8_t* targets_out = data(out_columns);
            by_unsigned(sort_pw, [&]<class P>(P) {
                by_unsigned(columns->byte_width, [&]<class C>(C) {
                    if (values == nullptr) {
                        parallel::parallel_for(entries, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
                            for (uint64_t slot = begin; slot < end; ++slot) {
                                const uint64_t src_idx = load<P>(pos_ptr, slot);
                                store<C>(targets_out, slot, load<C>(column_base, src_idx));
                            }
                        });
                    } else {
                        uint8_t* values_out = data(out_values);
                        const uint8_t* value_base = payload.base();
                        by_width(values->byte_width, [&]<class V>(V) {
                            parallel::parallel_for(entries, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
                                for (uint64_t slot = begin; slot < end; ++slot) {
                                    const uint64_t src_idx = load<P>(pos_ptr, slot);
                                    store<C>(targets_out, slot, load<C>(column_base, src_idx));
                                    store<V>(values_out, slot, load<V>(value_base, src_idx));
                                }
                            });
                        });
                    }
                });
            });

            *out = {out_offsets.release(), out_columns.release(), out_values.release(), out_positions.release(),
                    entries};
            return;
        }

        // Fallback counting fill using only the already-reserved cursors array.
        uint64_t* cur = cursors->data();
        std::memset(cur, 0, static_cast<size_t>(cursor_bytes));
        by_unsigned(rows->byte_width, [&]<class R>(R) {
            for (uint64_t entry = 0; entry < entries; ++entry) ++cur[uint64_t{load<R>(row_base, entry)} + 1];
        });
        by_unsigned(options->offset_width, [&]<class O>(O) {
            uint8_t* offsets = data(out_offsets);
            uint64_t running = 0;
            for (uint64_t row = 0; row < offset_count; ++row) {
                running += cur[row];
                cur[row] = running;
                store<O>(offsets, row, static_cast<O>(running));
            }
        });
        const auto fill = [&](auto&& place) {
            by_unsigned(rows->byte_width, [&]<class R>(R) {
                for (uint64_t entry = 0; entry < entries; ++entry) place(entry, cur[load<R>(row_base, entry)]++);
            });
        };
        by_unsigned(columns->byte_width, [&]<class C>(C) {
            uint8_t* targets_out = data(out_columns);
            if (options->position_width == 0) {
                fill([&](uint64_t entry, uint64_t slot) { store<C>(targets_out, slot, load<C>(column_base, entry)); });
                return;
            }
            by_unsigned(options->position_width, [&]<class P>(P) {
                uint8_t* positions = data(out_positions);
                fill([&](uint64_t entry, uint64_t slot) {
                    store<C>(targets_out, slot, load<C>(column_base, entry));
                    store<P>(positions, slot, static_cast<P>(entry));
                });
            });
        });
        if (values != nullptr) {
            for (uint64_t row = num_rows; row > 0; --row) cur[row] = cur[row - 1];
            cur[0] = 0;
            by_width(values->byte_width, [&]<class V>(V) {
                uint8_t* target = data(out_values);
                const uint8_t* value_base = payload.base();
                fill([&](uint64_t entry, uint64_t slot) { store<V>(target, slot, load<V>(value_base, entry)); });
            });
        }
        *out = {out_offsets.release(), out_columns.release(), out_values.release(), out_positions.release(),
                entries};
    });
}

namespace {
#if defined(__ARM_NEON)
inline uint16x8_t load_u16_unaligned(const uint8_t* p) noexcept {
    return vreinterpretq_u16_u8(vld1q_u8(p));
}
inline uint32x4_t load_u32_unaligned(const uint8_t* p) noexcept {
    return vreinterpretq_u32_u8(vld1q_u8(p));
}
inline uint64x2_t load_u64_unaligned(const uint8_t* p) noexcept {
    return vreinterpretq_u64_u8(vld1q_u8(p));
}
inline uint64x2_t eq_pair_b16(const uint8_t* cur, const uint8_t* prev) noexcept {
    const uint64x2_t e0 = vceqq_u64(load_u64_unaligned(cur), load_u64_unaligned(prev));
    const uint64x2_t e1 = vceqq_u64(load_u64_unaligned(cur + 16), load_u64_unaligned(prev + 16));
    return vandq_u64(vuzp1q_u64(e0, e1), vuzp2q_u64(e0, e1));
}

template<class K>
uint64_t boundary_word64_neon(const uint8_t* base, uint64_t block) noexcept {
    if constexpr (sizeof(K) == 1) {
        const uint8_t* cur = base + block;
        const uint8_t* prev = cur - 1;
        const uint8x16_t m0 = vmvnq_u8(vceqq_u8(vld1q_u8(cur + 0), vld1q_u8(prev + 0)));
        const uint8x16_t m1 = vmvnq_u8(vceqq_u8(vld1q_u8(cur + 16), vld1q_u8(prev + 16)));
        const uint8x16_t m2 = vmvnq_u8(vceqq_u8(vld1q_u8(cur + 32), vld1q_u8(prev + 32)));
        const uint8x16_t m3 = vmvnq_u8(vceqq_u8(vld1q_u8(cur + 48), vld1q_u8(prev + 48)));
        return simd::pack_mask64_u8(m0, m1, m2, m3);
    } else if constexpr (sizeof(K) == 2) {
        const uint8_t* cur = base + block * 2;
        const uint8_t* prev = cur - 2;
        uint8x16_t m[4];
        for (int k = 0; k < 4; ++k) {
            const uint16x8_t a = vceqq_u16(load_u16_unaligned(cur + k * 32), load_u16_unaligned(prev + k * 32));
            const uint16x8_t b = vceqq_u16(load_u16_unaligned(cur + k * 32 + 16), load_u16_unaligned(prev + k * 32 + 16));
            m[k] = vmvnq_u8(simd::narrow_mask_u16(a, b));
        }
        return simd::pack_mask64_u8(m[0], m[1], m[2], m[3]);
    } else if constexpr (sizeof(K) == 4) {
        const uint8_t* cur = base + block * 4;
        const uint8_t* prev = cur - 4;
        uint8x16_t m[4];
        for (int k = 0; k < 4; ++k) {
            const uint8_t* c = cur + k * 64;
            const uint8_t* p = prev + k * 64;
            const uint32x4_t q0 = vceqq_u32(load_u32_unaligned(c + 0), load_u32_unaligned(p + 0));
            const uint32x4_t q1 = vceqq_u32(load_u32_unaligned(c + 16), load_u32_unaligned(p + 16));
            const uint32x4_t q2 = vceqq_u32(load_u32_unaligned(c + 32), load_u32_unaligned(p + 32));
            const uint32x4_t q3 = vceqq_u32(load_u32_unaligned(c + 48), load_u32_unaligned(p + 48));
            m[k] = vmvnq_u8(simd::narrow_mask_u32(q0, q1, q2, q3));
        }
        return simd::pack_mask64_u8(m[0], m[1], m[2], m[3]);
    } else if constexpr (sizeof(K) == 8) {
        const uint8_t* cur = base + block * 8;
        const uint8_t* prev = cur - 8;
        uint8x16_t m[4];
        for (int k = 0; k < 4; ++k) {
            const uint8_t* c = cur + k * 128;
            const uint8_t* p = prev + k * 128;
            m[k] = vmvnq_u8(simd::narrow_mask_u64(
                vceqq_u64(load_u64_unaligned(c + 0), load_u64_unaligned(p + 0)),
                vceqq_u64(load_u64_unaligned(c + 16), load_u64_unaligned(p + 16)),
                vceqq_u64(load_u64_unaligned(c + 32), load_u64_unaligned(p + 32)),
                vceqq_u64(load_u64_unaligned(c + 48), load_u64_unaligned(p + 48)),
                vceqq_u64(load_u64_unaligned(c + 64), load_u64_unaligned(p + 64)),
                vceqq_u64(load_u64_unaligned(c + 80), load_u64_unaligned(p + 80)),
                vceqq_u64(load_u64_unaligned(c + 96), load_u64_unaligned(p + 96)),
                vceqq_u64(load_u64_unaligned(c + 112), load_u64_unaligned(p + 112))));
        }
        return simd::pack_mask64_u8(m[0], m[1], m[2], m[3]);
    } else {
        const uint8_t* cur = base + block * 16;
        const uint8_t* prev = cur - 16;
        uint8x16_t m[4];
        for (int k = 0; k < 4; ++k) {
            const uint8_t* c = cur + k * 256;
            const uint8_t* p = prev + k * 256;
            m[k] = vmvnq_u8(simd::narrow_mask_u64(
                eq_pair_b16(c + 0, p + 0),
                eq_pair_b16(c + 32, p + 32),
                eq_pair_b16(c + 64, p + 64),
                eq_pair_b16(c + 96, p + 96),
                eq_pair_b16(c + 128, p + 128),
                eq_pair_b16(c + 160, p + 160),
                eq_pair_b16(c + 192, p + 192),
                eq_pair_b16(c + 224, p + 224)));
        }
        return simd::pack_mask64_u8(m[0], m[1], m[2], m[3]);
    }
}
#endif
} // namespace

extern "C" ma_status ma_cpu_segment_boundaries(ma_context* context, const ma_fixed_width_view* keys,
                                               ma_execution execution, ma_buffer** out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "boundaries output pointer is null");
        check_execution(execution);
        const bool eager_host = (execution == MA_EXECUTION_CPU);
        auto source = plain_view(context, keys, "segment keys cannot have validity", eager_host);
        const uint64_t count = keys->length;
        multiply(add(count, 1, "boundary output size overflow"), sizeof(uint64_t), "boundary output size overflow");

        policy::Workload workload;
        workload.kind = policy::OpKind::Scan;
        workload.rows = count;
        policy::inspect_buffer(keys->values, workload);

        if (policy::resolve_execution(context, execution, workload)) {
            try {
                *out = gpu::segment_boundaries(context, *keys).release();
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }
        if (!eager_host) materialize_host(context, source);

        if (count == 0) {
            auto [result] = allocate_outputs<1>(context, {sizeof(uint64_t)}, {true}, Fill::unfilled);
            store<uint64_t>(data(result), 0, 0);
            *out = result.release();
            return;
        }

        const uint8_t* base = source.base();
        const uint64_t num_words = (count + 63) / 64;
        uint64_t stack_words[64];
        std::unique_ptr<uint64_t[]> heap_words;
        uint64_t* words = stack_words;
        if (num_words > 64) {
            heap_words = std::make_unique_for_overwrite<uint64_t[]>(static_cast<size_t>(num_words));
            words = heap_words.get();
        }

        std::array<uint64_t, parallel::max_lanes> lane_runs{};
        std::array<uint64_t, parallel::max_lanes> lane_w_begin{};
        std::array<uint64_t, parallel::max_lanes> lane_w_end{};

        const unsigned lanes = [&]() {
            unsigned used_lanes = 1u;
            by_width(keys->byte_width, [&]<class K>(K) {
                used_lanes = parallel::parallel_ranges(count, 16384, 64, [&](unsigned lane, uint64_t begin, uint64_t end) {
                    const uint64_t w_start = begin / 64;
                    const uint64_t w_stop = (end + 63) / 64;
                    lane_w_begin[lane] = w_start;
                    lane_w_end[lane] = w_stop;
                    uint64_t local_runs = 0;
                    for (uint64_t block = begin; block < end; block += 64) {
                        const unsigned n = static_cast<unsigned>(std::min<uint64_t>(64, end - block));
                        uint64_t mask = 0;
#if defined(__ARM_NEON)
                        if (block > 0 && n == 64) {
                            mask = boundary_word64_neon<K>(base, block);
                        } else
#endif
                        {
                            for (unsigned b = 0; b < n; ++b) {
                                const uint64_t row = block + b;
                                if (row == 0 || !(load<K>(base, row) == load<K>(base, row - 1))) {
                                    mask |= (uint64_t{1} << b);
                                }
                            }
                        }
                        words[block / 64] = mask;
                        local_runs += static_cast<uint64_t>(std::popcount(mask));
                    }
                    lane_runs[lane] = local_runs;
                });
            });
            return used_lanes;
        }();

        std::array<uint64_t, parallel::max_lanes> lane_offsets{};
        uint64_t runs = 0;
        for (unsigned l = 0; l < lanes; ++l) {
            lane_offsets[l] = runs;
            runs += lane_runs[l];
        }

        auto [result] = allocate_outputs<1>(context, {(runs + 1) * sizeof(uint64_t)}, {true}, Fill::unfilled);
        uint8_t* starts = data(result);

        parallel::run_lanes(lanes, [&](unsigned l) {
            const uint64_t w_start = lane_w_begin[l];
            const uint64_t w_stop = lane_w_end[l];
            uint64_t out_pos = lane_offsets[l];
            for (uint64_t w = w_start; w < w_stop; ++w) {
                uint64_t mask = words[w];
                const uint64_t row_base = w * 64;
                while (mask != 0) {
                    const unsigned bit = static_cast<unsigned>(std::countr_zero(mask));
                    store<uint64_t>(starts, out_pos++, row_base + bit);
                    mask &= (mask - 1);
                }
            }
        });
        store<uint64_t>(starts, runs, count);
        *out = result.release();
    });
}

namespace {
uint32_t type_width(uint32_t type) {
    switch (type) {
    case MA_VALUE_INT32: case MA_VALUE_UINT32: case MA_VALUE_FLOAT32: return 4;
    case MA_VALUE_INT64: case MA_VALUE_UINT64: case MA_VALUE_FLOAT64: return 8;
    default: return 0;
    }
}
bool floating(uint32_t type) { return type == MA_VALUE_FLOAT32 || type == MA_VALUE_FLOAT64; }
bool signed_type(uint32_t type) { return type == MA_VALUE_INT32 || type == MA_VALUE_INT64; }
// Calls f with a value of the C type of an ma_value_type.
template<class F> void by_type(uint32_t type, F&& f) {
    switch (type) {
    case MA_VALUE_INT32: f(int32_t{}); break;
    case MA_VALUE_INT64: f(int64_t{}); break;
    case MA_VALUE_UINT32: f(uint32_t{}); break;
    case MA_VALUE_UINT64: f(uint64_t{}); break;
    case MA_VALUE_FLOAT32: f(float{}); break;
    default: f(double{}); break;
    }
}
void check_segment_options(const ma_segment_reduce_options* options, uint32_t width) {
    if (options == nullptr || options->struct_size < sizeof(ma_segment_reduce_options))
        throw Error(MA_EINVAL, "segment options are missing or structurally incomplete");
    if (options->abi_version != MA_RUNTIME_ABI_VERSION || options->flags != 0 || options->reserved0 != 0 ||
        options->reserved[0] != 0 || options->reserved[1] != 0)
        throw Error(MA_ENOTSUP, "unsupported segment options version, flags or reserved field");
    if (options->op > MA_SEGMENT_MAX) throw Error(MA_EINVAL, "invalid segment operation");
    if (type_width(options->value_type) == 0) throw Error(MA_EINVAL, "invalid segment value type");
    if (type_width(options->value_type) != width)
        throw Error(MA_EINVAL, "segment value type does not match the value width");
    if (floating(options->value_type) && options->op != MA_SEGMENT_SUM)
        throw Error(MA_ENOTSUP, "segment min and max do not support floating values");
}

template<class F> F canonical(F value) noexcept {
    if (!std::isnan(value)) return value;
    if constexpr (sizeof(F) == 4) return std::bit_cast<float>(uint32_t{0x7FC00000});
    else return std::bit_cast<double>(uint64_t{0x7FF8000000000000});
}

// Folds num_blocks >= 1 block partials using ADR 0006's exact level-by-level
// pairwise binary tree (odd last node carried up at each level).
template<class F>
F fold_tree_partials(const F* partials, uint64_t num_blocks) noexcept {
    F nodes[64];
    unsigned levels[64], depth = 0;
    for (uint64_t b = 0; b < num_blocks; ++b) {
        F partial = partials[b];
        unsigned level = 0;
        for (; depth && levels[depth - 1] == level; ++level) partial = nodes[--depth] + partial;
        nodes[depth] = partial;
        levels[depth++] = level;
    }
    F result = nodes[depth - 1];
    while (--depth) result = nodes[depth - 1] + result;
    return result;
}

// Single-pass sequential ADR 0006 tree sum + valid count over [begin, end).
template<class F>
std::pair<F, uint64_t> tree_sum_counted(const ValidatedView& values, uint64_t begin, uint64_t end) noexcept {
    if (begin >= end) return {F(0), 0};
    F nodes[64];
    unsigned levels[64], depth = 0;
    const uint8_t* base = values.base();
    const bool has_validity = values.description->validity != nullptr;
    const uint8_t* val_bits = values.validity.data;
    const uint64_t bit_off = values.description->validity_bit_offset;
    uint64_t valid = 0;

    for (uint64_t block = begin; block < end; block += 64) {
        const unsigned count = static_cast<unsigned>(std::min<uint64_t>(64, end - block));
        F partial = -F(0);
        if (!has_validity) {
            valid += count;
            for (unsigned k = 0; k < count; ++k) partial += load<F>(base, block + k);
        } else {
            uint64_t vmask = ma::detail::cpu::load_bits(val_bits, bit_off + block, count);
            valid += static_cast<uint64_t>(std::popcount(vmask));
            if (vmask == ~uint64_t{0}) {
                for (unsigned k = 0; k < 64; ++k) partial += load<F>(base, block + k);
            } else {
                while (vmask != 0) {
                    const unsigned k = static_cast<unsigned>(std::countr_zero(vmask));
                    vmask &= (vmask - 1);
                    partial += load<F>(base, block + k);
                }
            }
        }
        unsigned level = 0;
        for (; depth && levels[depth - 1] == level; ++level) partial = nodes[--depth] + partial;
        nodes[depth] = partial;
        levels[depth++] = level;
    }
    F result = nodes[depth - 1];
    while (--depth) result = nodes[depth - 1] + result;
    return {result, valid};
}

// Parallel Case B ADR 0006 tree sum + valid count over a huge segment [begin, end).
// Computes 64-element block partials in parallel and folds them via fold_tree_partials
// so every IEEE-754 bit matches sequential tree_sum_counted identically.
template<class F>
std::pair<F, uint64_t> tree_sum_parallel(const ValidatedView& values, uint64_t begin, uint64_t end) {
    const uint64_t seg_len = end - begin;
    const uint64_t num_blocks = (seg_len + 63) / 64;
    const unsigned b_lanes = parallel::choose_lanes(seg_len, 16384);
    if (b_lanes <= 1u) return tree_sum_counted<F>(values, begin, end);

    auto partials = std::make_unique_for_overwrite<F[]>(static_cast<size_t>(num_blocks));
    std::array<uint64_t, parallel::max_lanes> lane_valid{};
    const uint8_t* base = values.base();
    const bool has_validity = values.description->validity != nullptr;
    const uint8_t* val_bits = values.validity.data;
    const uint64_t bit_off = values.description->validity_bit_offset;

    const uint64_t blocks_per_lane = num_blocks / b_lanes;
    const uint64_t rem_blocks = num_blocks % b_lanes;
    parallel::run_lanes(b_lanes, [&](unsigned l) {
        const uint64_t b_start = blocks_per_lane * l + std::min<uint64_t>(l, rem_blocks);
        const uint64_t b_stop = blocks_per_lane * (l + 1) + std::min<uint64_t>(l + 1, rem_blocks);
        uint64_t local_valid = 0;
        for (uint64_t b = b_start; b < b_stop; ++b) {
            const uint64_t block = begin + b * 64;
            const unsigned count = static_cast<unsigned>(std::min<uint64_t>(64, end - block));
            F partial = -F(0);
            if (!has_validity) {
                local_valid += count;
                for (unsigned k = 0; k < count; ++k) partial += load<F>(base, block + k);
            } else {
                uint64_t vmask = ma::detail::cpu::load_bits(val_bits, bit_off + block, count);
                local_valid += static_cast<uint64_t>(std::popcount(vmask));
                if (vmask == ~uint64_t{0}) {
                    for (unsigned k = 0; k < 64; ++k) partial += load<F>(base, block + k);
                } else {
                    while (vmask != 0) {
                        const unsigned k = static_cast<unsigned>(std::countr_zero(vmask));
                        vmask &= (vmask - 1);
                        partial += load<F>(base, block + k);
                    }
                }
            }
            partials[b] = partial;
        }
        lane_valid[l] = local_valid;
    });

    uint64_t total_valid = 0;
    for (unsigned l = 0; l < b_lanes; ++l) total_valid += lane_valid[l];
    if (total_valid == 0) return {F(0), 0};
    return {fold_tree_partials<F>(partials.get(), num_blocks), total_valid};
}

template<class T>
std::pair<__int128, uint64_t> int_sum_counted(const ValidatedView& values, uint64_t begin, uint64_t end) noexcept {
    __int128 sum = 0;
    const uint8_t* base = values.base();
    if (values.description->validity == nullptr) {
        for (uint64_t row = begin; row < end; ++row) sum += load<T>(base, row);
        return {sum, end - begin};
    }
    const uint8_t* val_bits = values.validity.data;
    const uint64_t bit_off = values.description->validity_bit_offset;
    uint64_t valid = 0;
    for (uint64_t block = begin; block < end; block += 64) {
        const unsigned count = static_cast<unsigned>(std::min<uint64_t>(64, end - block));
        uint64_t vmask = ma::detail::cpu::load_bits(val_bits, bit_off + block, count);
        valid += static_cast<uint64_t>(std::popcount(vmask));
        if (vmask == ~uint64_t{0}) {
            for (unsigned k = 0; k < 64; ++k) sum += load<T>(base, block + k);
        } else {
            while (vmask != 0) {
                const unsigned k = static_cast<unsigned>(std::countr_zero(vmask));
                vmask &= (vmask - 1);
                sum += load<T>(base, block + k);
            }
        }
    }
    return {sum, valid};
}

template<class T>
std::pair<__int128, uint64_t> int_sum_parallel(const ValidatedView& values, uint64_t begin, uint64_t end) {
    const uint64_t seg_len = end - begin;
    const unsigned lanes = parallel::choose_lanes(seg_len, 16384);
    if (lanes <= 1u) return int_sum_counted<T>(values, begin, end);

    std::array<__int128, parallel::max_lanes> lane_sums{};
    std::array<uint64_t, parallel::max_lanes> lane_valid{};
    const uint64_t chunk = seg_len / lanes;
    const uint64_t rem = seg_len % lanes;
    parallel::run_lanes(lanes, [&](unsigned l) {
        const uint64_t b = begin + chunk * l + std::min<uint64_t>(l, rem);
        const uint64_t e = begin + chunk * (l + 1) + std::min<uint64_t>(l + 1, rem);
        const auto [s, v] = int_sum_counted<T>(values, b, e);
        lane_sums[l] = s;
        lane_valid[l] = v;
    });
    __int128 total_sum = 0;
    uint64_t total_valid = 0;
    for (unsigned l = 0; l < lanes; ++l) {
        total_sum += lane_sums[l];
        total_valid += lane_valid[l];
    }
    return {total_sum, total_valid};
}

template<class T>
struct MinMaxRes {
    T best{};
    uint64_t valid = 0;
};

template<class T>
MinMaxRes<T> int_minmax_counted(const ValidatedView& values, uint64_t begin, uint64_t end, bool is_min) noexcept {
    T best{};
    bool found = false;
    const uint8_t* base = values.base();
    if (values.description->validity == nullptr) {
        const uint64_t n = end - begin;
        if (n == 0) return {T{}, 0};
        best = load<T>(base, begin);
        if (is_min) {
            for (uint64_t row = begin + 1; row < end; ++row) {
                const T v = load<T>(base, row);
                if (v < best) best = v;
            }
        } else {
            for (uint64_t row = begin + 1; row < end; ++row) {
                const T v = load<T>(base, row);
                if (best < v) best = v;
            }
        }
        return {best, n};
    }
    const uint8_t* val_bits = values.validity.data;
    const uint64_t bit_off = values.description->validity_bit_offset;
    uint64_t valid = 0;
    for (uint64_t block = begin; block < end; block += 64) {
        const unsigned count = static_cast<unsigned>(std::min<uint64_t>(64, end - block));
        uint64_t vmask = ma::detail::cpu::load_bits(val_bits, bit_off + block, count);
        valid += static_cast<uint64_t>(std::popcount(vmask));
        while (vmask != 0) {
            const unsigned k = static_cast<unsigned>(std::countr_zero(vmask));
            vmask &= (vmask - 1);
            const T v = load<T>(base, block + k);
            if (!found || (is_min ? v < best : best < v)) best = v;
            found = true;
        }
    }
    return {best, valid};
}

template<class T>
MinMaxRes<T> int_minmax_parallel(const ValidatedView& values, uint64_t begin, uint64_t end, bool is_min) {
    const uint64_t seg_len = end - begin;
    const unsigned lanes = parallel::choose_lanes(seg_len, 16384);
    if (lanes <= 1u) return int_minmax_counted<T>(values, begin, end, is_min);

    std::array<T, parallel::max_lanes> lane_best{};
    std::array<uint64_t, parallel::max_lanes> lane_valid{};
    const uint64_t chunk = seg_len / lanes;
    const uint64_t rem = seg_len % lanes;
    parallel::run_lanes(lanes, [&](unsigned l) {
        const uint64_t b = begin + chunk * l + std::min<uint64_t>(l, rem);
        const uint64_t e = begin + chunk * (l + 1) + std::min<uint64_t>(l + 1, rem);
        const auto res = int_minmax_counted<T>(values, b, e, is_min);
        lane_best[l] = res.best;
        lane_valid[l] = res.valid;
    });
    T best{};
    bool found = false;
    uint64_t total_valid = 0;
    for (unsigned l = 0; l < lanes; ++l) {
        if (lane_valid[l] != 0) {
            if (!found || (is_min ? lane_best[l] < best : best < lane_best[l])) best = lane_best[l];
            found = true;
            total_valid += lane_valid[l];
        }
    }
    return {best, total_valid};
}

} // namespace

extern "C" ma_status ma_cpu_segment_reduce(ma_context* context, const ma_fixed_width_view* offsets,
                                           const ma_fixed_width_view* values,
                                           const ma_segment_reduce_options* options, ma_execution execution,
                                           ma_fixed_width_result* out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "segment output pointer is null");
        check_execution(execution);
        const bool eager_host = (execution == MA_EXECUTION_CPU);
        auto bounds = unsigned_view(context, offsets, "segment offsets cannot have validity",
                                    "segment offsets require unsigned 4- or 8-byte storage", eager_host);
        if (offsets->length == 0) throw Error(MA_EINVAL, "segment offsets need at least one entry");
        auto source = validate(context, values, false, eager_host);
        check_segment_options(options, values->byte_width);
        const uint32_t type = options->value_type, op = options->op;
        const uint64_t segments = offsets->length - 1;
        const uint32_t result_width = op == MA_SEGMENT_SUM ? 8 - 4 * (type == MA_VALUE_FLOAT32) : values->byte_width;
        const uint64_t result_bytes = multiply(segments, result_width, "segment output size overflow");

        policy::Workload workload;
        workload.kind = policy::OpKind::GroupReduce;
        workload.rows = values->length;
        workload.complexity = 1;
        policy::inspect_buffer(offsets->values, workload);
        policy::inspect_buffer(values->values, workload);
        policy::inspect_buffer(values->validity, workload);

        bool use_gpu = policy::resolve_execution(context, execution, workload);
        if (execution == MA_EXECUTION_AUTO && type == MA_VALUE_FLOAT64) use_gpu = false;
        if (use_gpu) {
            try {
                gpu::segment_reduce(context, *offsets, *values, *options, *out);
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }
        if (!eager_host) {
            materialize_host(context, bounds);
            materialize_host(context, source);
        }

        const uint8_t* off_base = bounds.base();
        const uint32_t off_width = offsets->byte_width;
        const auto offset = [&](uint64_t index) noexcept -> uint64_t {
            return off_width == 4 ? uint64_t{load<uint32_t>(off_base, index)} : load<uint64_t>(off_base, index);
        };

        if (segments != 0) {
            std::atomic<bool> bad_order{false};
            parallel::parallel_for(segments, 32768, [&](unsigned, uint64_t begin, uint64_t end) {
                if (bad_order.load(std::memory_order_relaxed)) return;
                for (uint64_t index = begin; index < end; ++index) {
                    if (offset(index + 1) < offset(index)) {
                        bad_order.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            });
            if (bad_order.load(std::memory_order_relaxed))
                throw Error(MA_EINVAL, "segment offsets decrease");
        }
        if (offset(segments) > values->length) throw Error(MA_EINVAL, "segment offsets exceed the values");

        if (segments == 0) {
            auto [result_values, result_validity] = allocate_outputs<2>(context, {0, 0}, {true, false}, Fill::unfilled);
            *out = {result_values.release(), result_validity.release(), 0, 0};
            return;
        }

        const auto is_null = [&](uint64_t valid) noexcept {
            return (op != MA_SEGMENT_SUM && valid == 0) || valid < options->min_count;
        };
        const auto fits = [&](__int128 sum) noexcept {
            return signed_type(type) ? sum >= INT64_MIN && sum <= INT64_MAX
                                     : sum >= 0 && sum <= static_cast<__int128>(UINT64_MAX);
        };
        // Fewer than 2^32 32-bit values cannot leave a 64-bit sum.
        const bool check_sums = op == MA_SEGMENT_SUM && !floating(type) &&
                                (values->byte_width == 8 || values->length > UINT32_MAX);

        // Evaluates one segment [begin, end), writing its result slot into target_bytes
        // and returning {null_flag, overflow_flag}. Uses Case B parallel block reduction
        // when allow_inner_parallel is true and end - begin >= 32768.
        const auto eval_segment = [&]<class T>(T, uint64_t index, uint64_t begin, uint64_t end,
                                               uint8_t* target_bytes, bool allow_inner_parallel)
            -> std::pair<bool, bool> {
            const bool huge = allow_inner_parallel && (end - begin >= 32768);
            if constexpr (std::is_floating_point_v<T>) {
                const auto [raw_sum, valid] = huge ? tree_sum_parallel<T>(source, begin, end)
                                                   : tree_sum_counted<T>(source, begin, end);
                const bool null = is_null(valid);
                store<T>(target_bytes, index, (null || valid == 0) ? T(0) : canonical(raw_sum));
                return {null, false};
            } else {
                if (op == MA_SEGMENT_SUM) {
                    const auto [sum, valid] = huge ? int_sum_parallel<T>(source, begin, end)
                                                   : int_sum_counted<T>(source, begin, end);
                    const bool null = is_null(valid);
                    if (check_sums && !null && !fits(sum)) return {null, true};
                    if (signed_type(type)) store<int64_t>(target_bytes, index, null ? int64_t{0} : static_cast<int64_t>(sum));
                    else store<uint64_t>(target_bytes, index, null ? uint64_t{0} : static_cast<uint64_t>(sum));
                    return {null, false};
                }
                const bool is_min = (op == MA_SEGMENT_MIN);
                const auto res = huge ? int_minmax_parallel<T>(source, begin, end, is_min)
                                      : int_minmax_counted<T>(source, begin, end, is_min);
                const bool null = is_null(res.valid);
                store<T>(target_bytes, index, null ? T{} : res.best);
                return {null, false};
            }
        };

        // Computes 8-segment-aligned (byte-disjoint bitmap) partition boundaries balanced
        // by row + segment weight, falling back to Case B inner parallelism if a single
        // 8-segment unit holds > 2/3 of active_rows inside a >= 32768-row segment.
        const uint64_t first_off = offset(0);
        const uint64_t last_off = offset(segments);
        const uint64_t active_rows = last_off - first_off;
        const uint64_t num_seg_units = (segments + 7) / 8;
        unsigned seg_lanes = (segments >= 8 && (active_rows + segments) >= 16384)
            ? std::min<unsigned>(parallel::choose_lanes(active_rows + segments, 16384),
                                 static_cast<unsigned>(std::min<uint64_t>(num_seg_units, parallel::max_lanes)))
            : 1u;

        std::array<uint64_t, parallel::max_lanes + 1> seg_bounds{};
        if (seg_lanes > 1u) {
            const uint64_t total_weight = active_rows + segments;
            seg_bounds[0] = 0;
            seg_bounds[seg_lanes] = segments;
            uint64_t lo_u = 0;
            for (unsigned l = 1; l < seg_lanes; ++l) {
                const uint64_t target_w = (total_weight / seg_lanes) * l;
                uint64_t left = lo_u, right = num_seg_units;
                while (left < right) {
                    const uint64_t mid = left + (right - left) / 2;
                    const uint64_t seg_pos = std::min<uint64_t>(mid * 8, segments);
                    const uint64_t w = (offset(seg_pos) - first_off) + seg_pos;
                    if (w < target_w) left = mid + 1;
                    else right = mid;
                }
                lo_u = left;
                seg_bounds[l] = std::min<uint64_t>(left * 8, segments);
            }
            uint64_t max_lane_rows = 0;
            unsigned heavy_l = 0;
            for (unsigned l = 0; l < seg_lanes; ++l) {
                const uint64_t lr = offset(seg_bounds[l + 1]) - offset(seg_bounds[l]);
                if (lr > max_lane_rows) {
                    max_lane_rows = lr;
                    heavy_l = l;
                }
            }
            if (max_lane_rows >= 32768 && max_lane_rows / 2 > active_rows / 3) {
                const uint64_t u_end = (seg_bounds[heavy_l + 1] + 7) / 8;
                const uint64_t u_start = u_end > 0 ? (u_end - 1) * 8 : 0;
                const uint64_t u_stop = std::min<uint64_t>(u_start + 8, segments);
                for (uint64_t s = u_start; s < u_stop; ++s) {
                    if (offset(s + 1) - offset(s) >= 32768) {
                        seg_lanes = 1u;
                        break;
                    }
                }
            }
        }

        // Executes all segments into target_bytes and optional bitmap_out (writing
        // byte-disjoint words with zeroed tail bits), returning {null_count, overflowed}.
        const auto run_all_segments = [&](uint8_t* target_bytes, uint8_t* bitmap_out) -> std::pair<uint64_t, bool> {
            if (seg_lanes <= 1u) {
                uint64_t nulls = 0;
                bool overflowed = false;
                by_type(type, [&]<class T>(T) {
                    for (uint64_t blk = 0; blk < segments; blk += 64) {
                        const unsigned count = static_cast<unsigned>(std::min<uint64_t>(64, segments - blk));
                        uint64_t valid_word = 0;
                        for (unsigned b = 0; b < count; ++b) {
                            const uint64_t s = blk + b;
                            const auto [null, ovf] = eval_segment(T{}, s, offset(s), offset(s + 1), target_bytes, true);
                            if (ovf) {
                                overflowed = true;
                                return;
                            }
                            if (null) ++nulls;
                            else valid_word |= (uint64_t{1} << b);
                        }
                        if (bitmap_out != nullptr) {
                            std::memcpy(bitmap_out + (blk / 8), &valid_word, (count + 7) / 8);
                        }
                    }
                });
                return {nulls, overflowed};
            }

            std::array<uint64_t, parallel::max_lanes> lane_nulls{};
            std::atomic<bool> overflowed{false};
            by_type(type, [&]<class T>(T) {
                parallel::run_lanes(seg_lanes, [&](unsigned l) {
                    const uint64_t s_begin = seg_bounds[l];
                    const uint64_t s_end = seg_bounds[l + 1];
                    uint64_t local_nulls = 0;
                    for (uint64_t blk = s_begin; blk < s_end; blk += 64) {
                        if (overflowed.load(std::memory_order_relaxed)) return;
                        const unsigned count = static_cast<unsigned>(std::min<uint64_t>(64, s_end - blk));
                        uint64_t valid_word = 0;
                        for (unsigned b = 0; b < count; ++b) {
                            const uint64_t s = blk + b;
                            const auto [null, ovf] = eval_segment(T{}, s, offset(s), offset(s + 1), target_bytes, false);
                            if (ovf) {
                                overflowed.store(true, std::memory_order_relaxed);
                                return;
                            }
                            if (null) ++local_nulls;
                            else valid_word |= (uint64_t{1} << b);
                        }
                        if (bitmap_out != nullptr) {
                            std::memcpy(bitmap_out + (blk / 8), &valid_word, (count + 7) / 8);
                        }
                    }
                    lane_nulls[l] = local_nulls;
                });
            });
            uint64_t total_nulls = 0;
            for (unsigned l = 0; l < seg_lanes; ++l) total_nulls += lane_nulls[l];
            return {total_nulls, overflowed.load(std::memory_order_relaxed)};
        };

        // Fast Path 1: No integer-sum overflow check required AND null_count is known
        // without scanning values (either SUM with min_count == 0, or non-nullable values).
        if (!check_sums && ((op == MA_SEGMENT_SUM && options->min_count == 0) || values->validity == nullptr)) {
            uint64_t null_count = 0;
            if (!(op == MA_SEGMENT_SUM && options->min_count == 0)) {
                std::array<uint64_t, parallel::max_lanes> lane_nulls{};
                const unsigned n_lanes = parallel::parallel_for(segments, 32768, [&](unsigned lane, uint64_t begin, uint64_t end) {
                    uint64_t local = 0;
                    for (uint64_t s = begin; s < end; ++s) local += is_null(offset(s + 1) - offset(s));
                    lane_nulls[lane] = local;
                });
                for (unsigned l = 0; l < n_lanes; ++l) null_count += lane_nulls[l];
            }
            const uint64_t validity_bytes = null_count ? ma::detail::cpu::bitmap_bytes(segments) : 0;
            auto [result_values, result_validity] = allocate_outputs<2>(
                context, {result_bytes, validity_bytes}, {true, null_count != 0}, Fill::unfilled);
            run_all_segments(data(result_values), null_count ? data(result_validity) : nullptr);
            *out = {result_values.release(), result_validity.release(), segments, null_count};
            return;
        }

        // Fast Path 2: Single-pass buffered reduction (evaluates all segments once, verifies
        // no integer SUM overflow and discovers exact null_count before reserving context outputs).
        if (segments <= 4'194'304) {
            const uint64_t full_validity_bytes = ma::detail::cpu::bitmap_bytes(segments);
            auto temp_values = std::make_unique_for_overwrite<uint8_t[]>(static_cast<size_t>(result_bytes));
            auto temp_validity = std::make_unique_for_overwrite<uint8_t[]>(static_cast<size_t>(full_validity_bytes));
            const auto [null_count, overflowed] = run_all_segments(temp_values.get(), temp_validity.get());
            if (overflowed) throw Error(MA_EOVERFLOW, "segment sum overflows its result type");

            const uint64_t validity_bytes = null_count ? full_validity_bytes : 0;
            auto [result_values, result_validity] = allocate_outputs<2>(
                context, {result_bytes, validity_bytes}, {true, null_count != 0}, Fill::unfilled);
            std::memcpy(data(result_values), temp_values.get(), static_cast<size_t>(result_bytes));
            if (null_count) {
                std::memcpy(data(result_validity), temp_validity.get(), static_cast<size_t>(validity_bytes));
            }
            *out = {result_values.release(), result_validity.release(), segments, null_count};
            return;
        }

        // Fallback for > 4M segments when overflow/null preflight cannot buffer all segment outputs.
        uint64_t null_count = 0;
        {
            std::array<uint64_t, parallel::max_lanes> lane_nulls{};
            std::atomic<bool> overflowed{false};
            const unsigned p_lanes = parallel::parallel_for(segments, 16384, [&](unsigned lane, uint64_t begin, uint64_t end) {
                uint64_t local_nulls = 0;
                by_type(type, [&]<class T>(T) {
                    for (uint64_t s = begin; s < end; ++s) {
                        if (overflowed.load(std::memory_order_relaxed)) return;
                        const uint64_t b = offset(s), e = offset(s + 1);
                        if constexpr (std::is_integral_v<T>) {
                            if (check_sums) {
                                const auto [sum, valid] = int_sum_counted<T>(source, b, e);
                                const bool null = is_null(valid);
                                local_nulls += null;
                                if (!null && !fits(sum)) {
                                    overflowed.store(true, std::memory_order_relaxed);
                                    return;
                                }
                                continue;
                            }
                        }
                        const uint64_t valid = values->validity
                            ? ma::detail::cpu::count_set(source.validity.data, values->validity_bit_offset + b, e - b)
                            : e - b;
                        local_nulls += is_null(valid);
                    }
                });
                lane_nulls[lane] = local_nulls;
            });
            if (overflowed.load(std::memory_order_relaxed))
                throw Error(MA_EOVERFLOW, "segment sum overflows its result type");
            for (unsigned l = 0; l < p_lanes; ++l) null_count += lane_nulls[l];
        }

        const uint64_t validity_bytes = null_count ? ma::detail::cpu::bitmap_bytes(segments) : 0;
        auto [result_values, result_validity] = allocate_outputs<2>(
            context, {result_bytes, validity_bytes}, {true, null_count != 0}, Fill::unfilled);
        run_all_segments(data(result_values), null_count ? data(result_validity) : nullptr);
        *out = {result_values.release(), result_validity.release(), segments, null_count};
    });
}
