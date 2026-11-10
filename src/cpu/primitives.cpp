#include "ma/detail/cpu.hpp"
#include "ma/detail/gpu.hpp"
#include "ma/detail/policy.hpp"
#include "ma/detail/sort.hpp"
#include "ma/detail/storage.hpp"
#include "ma/detail/views.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace ma::detail::cpu {
ValidatedView validate(ma_context* context, const ma_fixed_width_view* description, bool indices, bool host_read) {
    if (description == nullptr || description->struct_size < sizeof(ma_fixed_width_view))
        throw Error(MA_EINVAL, "fixed-width view is missing or structurally incomplete");
    if (description->abi_version != MA_RUNTIME_ABI_VERSION || description->reserved != 0)
        throw Error(MA_ENOTSUP, "unsupported fixed-width view version or reserved field");
    if (indices && description->byte_width != sizeof(int64_t))
        throw Error(MA_EINVAL, "take indices require signed int64 storage");
    if (!supported_width(description->byte_width))
        throw Error(MA_ENOTSUP, "unsupported fixed-width storage width");

    const uint64_t payload = multiply(description->length, description->byte_width,
                                      "fixed-width payload size overflow");
    const uint64_t end = add(description->values_offset, payload,
                             "fixed-width values range overflow");
    ReadView values{nullptr, 0};
    if (description->values != nullptr) {
        values = host_read ? ma::detail::read(description->values, context)
                           : ReadView{nullptr, ma::detail::buffer_size(description->values, context)};
    } else if (description->length != 0 || description->values_offset != 0)
        throw Error(MA_EINVAL, "nonempty or offset fixed-width view requires a values buffer");
    if (end > values.size) throw Error(MA_EINVAL, "fixed-width values range exceeds buffer");

    ReadView validity{nullptr, 0};
    if (description->validity != nullptr) {
        const uint64_t bit_end = add(description->validity_bit_offset, description->length,
                                     "fixed-width validity range overflow");
        validity = host_read ? ma::detail::read(description->validity, context)
                             : ReadView{nullptr, ma::detail::buffer_size(description->validity, context)};
        if (bitmap_bytes(bit_end) > validity.size)
            throw Error(MA_EINVAL, "fixed-width validity range exceeds buffer");
    }
    return {description, values, validity};
}
ValidatedView plain_view(ma_context* context, const ma_fixed_width_view* view, const char* role, bool host_read) {
    const auto result = validate(context, view, false, host_read);
    if (view->validity != nullptr) throw Error(MA_EINVAL, role);
    return result;
}
} // namespace ma::detail::cpu

namespace {
using ma::detail::BufferPtr;
using ma::detail::Error;
using ma::detail::Fill;
using ma::detail::ReadView;
using ma::detail::cpu::add;
using ma::detail::cpu::bitmap_bytes;
using ma::detail::cpu::multiply;
using ma::detail::cpu::plain_view;
using ma::detail::cpu::unsigned_at;
using ma::detail::cpu::validate;
using ma::detail::cpu::ValidatedView;
namespace parallel = ma::detail::parallel;
namespace policy = ma::detail::policy;

struct B16 {
    uint64_t lo;
    uint64_t hi;
};
static_assert(sizeof(B16) == 16, "B16 must be 16 bytes without padding");

template<class T>
T load_elem(const uint8_t* base, uint64_t row) noexcept {
    T value;
    std::memcpy(&value, base + row * sizeof(T), sizeof(T));
    return value;
}

template<class T>
void store_elem(uint8_t* base, uint64_t row, T value) noexcept {
    std::memcpy(base + row * sizeof(T), &value, sizeof(T));
}

template<class F>
void dispatch_width(uint32_t width, F&& fn) {
    switch (width) {
    case 1: fn(uint8_t{}); break;
    case 2: fn(uint16_t{}); break;
    case 4: fn(uint32_t{}); break;
    case 8: fn(uint64_t{}); break;
    default: fn(B16{}); break;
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

int64_t index_at(const ValidatedView& indices, uint64_t row) noexcept {
    int64_t value;
    std::memcpy(&value, indices.value(row), sizeof(value));
    return value;
}
uint64_t u64_at(const uint8_t* values, uint64_t row) noexcept {
    uint64_t value;
    std::memcpy(&value, values + row * sizeof(value), sizeof(value));
    return value;
}
void write_u64(uint8_t* values, uint64_t row, uint64_t value) noexcept {
    std::memcpy(values + row * sizeof(value), &value, sizeof(value));
}
} // namespace

extern "C" ma_status ma_cpu_take(ma_context* context,
                                  const ma_fixed_width_view* values,
                                  const ma_fixed_width_view* indices,
                                  ma_execution execution,
                                  ma_fixed_width_result* out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "take output pointer is null");
        check_execution(execution);
        const bool eager_host = (execution == MA_EXECUTION_CPU);
        auto source = validate(context, values, false, eager_host);
        auto selection = validate(context, indices, true, eager_host);
        const uint64_t output_bytes = multiply(indices->length, values->byte_width,
                                               "take output size overflow");

        policy::Workload workload;
        workload.kind = policy::OpKind::Select;
        workload.rows = indices->length;
        policy::inspect_buffer(values->values, workload);
        policy::inspect_buffer(values->validity, workload);
        policy::inspect_buffer(indices->values, workload);
        policy::inspect_buffer(indices->validity, workload);

        if (policy::resolve_execution(context, execution, workload)) {
            try {
                ma::detail::gpu::take(context, *values, *indices, *out);
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }
        if (!eager_host) {
            materialize_host(context, source);
            materialize_host(context, selection);
        }

        // Validate every non-null index before reserving or allocating output.
        // Null indices have unspecified payloads; never interpret those bytes.
        const uint64_t out_len = indices->length;
        const uint64_t src_len = values->length;
        std::array<uint64_t, parallel::max_lanes> lane_nulls{};
        std::array<uint64_t, parallel::max_lanes> lane_bad_row;
        lane_bad_row.fill(UINT64_MAX);

        const unsigned val_lanes = parallel::parallel_for(out_len, 32768, [&](unsigned lane, uint64_t begin, uint64_t end) {
            uint64_t local_nulls = 0;
            if (indices->validity == nullptr && values->validity == nullptr) {
                const uint8_t* idx_base = selection.base();
                for (uint64_t row = begin; row < end; ++row) {
                    const int64_t index = load_elem<int64_t>(idx_base, row);
                    if (index < 0 || static_cast<uint64_t>(index) >= src_len) {
                        lane_bad_row[lane] = row;
                        return;
                    }
                }
            } else {
                for (uint64_t row = begin; row < end; ++row) {
                    if (!selection.valid(row)) {
                        ++local_nulls;
                        continue;
                    }
                    const int64_t index = index_at(selection, row);
                    if (index < 0 || static_cast<uint64_t>(index) >= src_len) {
                        lane_bad_row[lane] = row;
                        return;
                    }
                    if (!source.valid(static_cast<uint64_t>(index))) ++local_nulls;
                }
            }
            lane_nulls[lane] = local_nulls;
        });

        uint64_t min_bad_row = UINT64_MAX;
        uint64_t null_count = 0;
        for (unsigned l = 0; l < val_lanes; ++l) {
            min_bad_row = std::min(min_bad_row, lane_bad_row[l]);
            null_count += lane_nulls[l];
        }
        if (min_bad_row != UINT64_MAX) {
            const int64_t bad = index_at(selection, min_bad_row);
            if (bad < 0 || static_cast<uint64_t>(bad) >= src_len)
                throw Error(MA_EINVAL, "take index is negative or outside the logical source range");
        }

        const uint64_t validity_bytes = null_count != 0 ? bitmap_bytes(out_len) : 0;
        uint64_t capacity = ma::detail::padded_capacity(output_bytes, context);
        if (null_count != 0)
            capacity = add(capacity, ma::detail::padded_capacity(validity_bytes, context),
                           "take combined output capacity overflow");
        auto reservation = ma::detail::reserve(context, capacity);
        // Every output byte is written below, null slots and bitmap included.
        auto result_values = ma::detail::allocate_reserved(context, reservation, output_bytes, Fill::unfilled);
        BufferPtr result_validity;
        if (null_count != 0)
            result_validity = ma::detail::allocate_reserved(context, reservation, validity_bytes, Fill::unfilled);
        auto* payload = ma::detail::mutable_data(result_values.get());
        auto* bitmap = result_validity ? ma::detail::mutable_data(result_validity.get()) : nullptr;

        if (out_len != 0) {
            const uint8_t* src_base = source.base();
            const uint8_t* idx_base = selection.base();
            dispatch_width(values->byte_width, [&]<class T>(T) {
                if (bitmap == nullptr) {
                    // Every output row was verified valid in Pass 1.
                    parallel::parallel_ranges(out_len, 16384, 64, [&](unsigned, uint64_t begin, uint64_t end) {
                        for (uint64_t row = begin; row < end; ++row) {
                            const uint64_t idx = static_cast<uint64_t>(load_elem<int64_t>(idx_base, row));
                            store_elem<T>(payload, row, load_elem<T>(src_base, idx));
                        }
                    });
                } else {
                    // 64-row alignment ensures interior lanes write whole 8-byte validity words without contention.
                    parallel::parallel_ranges(out_len, 16384, 64, [&](unsigned, uint64_t begin, uint64_t end) {
                        for (uint64_t block = begin; block < end; block += 64) {
                            const unsigned count = static_cast<unsigned>(std::min<uint64_t>(64, end - block));
                            uint64_t valid_word = 0;
                            for (unsigned bit = 0; bit < count; ++bit) {
                                const uint64_t row = block + bit;
                                if (selection.valid(row)) {
                                    const uint64_t idx = static_cast<uint64_t>(load_elem<int64_t>(idx_base, row));
                                    if (source.valid(idx)) {
                                        store_elem<T>(payload, row, load_elem<T>(src_base, idx));
                                        valid_word |= (uint64_t{1} << bit);
                                    } else {
                                        store_elem<T>(payload, row, T{});
                                    }
                                } else {
                                    store_elem<T>(payload, row, T{});
                                }
                            }
                            std::memcpy(bitmap + (block / 8), &valid_word, (count + 7) / 8);
                        }
                    });
                }
            });
        }

        // Only publish after both allocations and all materialization succeed.
        const ma_fixed_width_result result{result_values.get(), result_validity.get(),
                                            out_len, null_count};
        *out = result;
        result_values.release();
        result_validity.release();
    });
}

extern "C" ma_status ma_cpu_exclusive_scan_u64(ma_context* context,
                                               const ma_buffer* values,
                                               uint64_t byte_offset,
                                               uint64_t length,
                                               uint32_t include_total,
                                               ma_execution execution,
                                               ma_buffer** out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "scan output pointer is null");
        check_execution(execution);
        if (include_total > 1) throw Error(MA_EINVAL, "scan include_total must be zero or one");
        const uint64_t input_bytes = multiply(length, sizeof(uint64_t), "scan input size overflow");
        const uint64_t end = add(byte_offset, input_bytes, "scan input range overflow");
        const uint64_t output_length = add(length, include_total, "scan output length overflow");
        const uint64_t output_bytes = multiply(output_length, sizeof(uint64_t), "scan output size overflow");

        const bool eager_host = (execution == MA_EXECUTION_CPU);
        ReadView input = eager_host ? ma::detail::read(values, context)
                                    : ReadView{nullptr, ma::detail::buffer_size(values, context)};
        if (end > input.size) throw Error(MA_EINVAL, "scan input range exceeds buffer");

        policy::Workload workload;
        workload.kind = policy::OpKind::Scan;
        workload.rows = length;
        policy::inspect_buffer(values, workload);

        if (policy::resolve_execution(context, execution, workload)) {
            try {
                *out = ma::detail::gpu::exclusive_scan_u64(context, values, byte_offset, length, include_total).release();
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }
        if (!eager_host) input = ma::detail::read(values, context);

        const auto* data = length != 0 ? input.data + byte_offset : nullptr;
        const unsigned lanes = length >= 32768 ? parallel::choose_lanes(length, 16384) : 1u;

        if (lanes <= 1u) {
            uint64_t total = 0;
            for (uint64_t row = 0; row < length; ++row)
                total = add(total, u64_at(data, row), "uint64 scan total overflow");

            auto reservation = ma::detail::reserve(context, ma::detail::padded_capacity(output_bytes, context));
            auto result = ma::detail::allocate_reserved(context, reservation, output_bytes, Fill::unfilled);
            auto* destination = ma::detail::mutable_data(result.get());
            uint64_t prefix = 0;
            for (uint64_t row = 0; row < length; ++row) {
                write_u64(destination, row, prefix);
                prefix += u64_at(data, row);
            }
            if (include_total) write_u64(destination, length, prefix);
            *out = result.release();
            return;
        }

        std::array<uint64_t, parallel::max_lanes + 1> bounds{};
        const uint64_t base_chunk = length / lanes;
        const uint64_t remainder = length % lanes;
        for (unsigned l = 0; l <= lanes; ++l) {
            bounds[l] = base_chunk * l + std::min<uint64_t>(l, remainder);
        }

        std::array<uint64_t, parallel::max_lanes> lane_sums{};
        std::atomic<bool> overflowed{false};
        parallel::run_lanes(lanes, [&](unsigned l) {
            const uint64_t b = bounds[l];
            const uint64_t e = bounds[l + 1];
            uint64_t sum = 0;
            for (uint64_t row = b; row < e; ++row) {
                const uint64_t v = u64_at(data, row);
                if (sum > UINT64_MAX - v) {
                    overflowed.store(true, std::memory_order_relaxed);
                    return;
                }
                sum += v;
            }
            lane_sums[l] = sum;
        });
        if (overflowed.load(std::memory_order_relaxed))
            throw Error(MA_EOVERFLOW, "uint64 scan total overflow");

        std::array<uint64_t, parallel::max_lanes> lane_prefixes{};
        uint64_t total = 0;
        for (unsigned l = 0; l < lanes; ++l) {
            lane_prefixes[l] = total;
            total = add(total, lane_sums[l], "uint64 scan total overflow");
        }

        auto reservation = ma::detail::reserve(context, ma::detail::padded_capacity(output_bytes, context));
        auto result = ma::detail::allocate_reserved(context, reservation, output_bytes, Fill::unfilled);
        auto* destination = ma::detail::mutable_data(result.get());

        parallel::run_lanes(lanes, [&](unsigned l) {
            const uint64_t b = bounds[l];
            const uint64_t e = bounds[l + 1];
            uint64_t prefix = lane_prefixes[l];
            for (uint64_t row = b; row < e; ++row) {
                write_u64(destination, row, prefix);
                prefix += u64_at(data, row);
            }
        });
        if (include_total) write_u64(destination, length, total);
        *out = result.release();
    });
}

extern "C" ma_status ma_cpu_sort_pairs(ma_context* context, const ma_fixed_width_view* keys,
                                      const ma_fixed_width_view* values, uint32_t key_bits,
                                      ma_execution execution, ma_sort_pairs_result* out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "sort output pointer is null");
        check_execution(execution);
        const bool eager_host = (execution == MA_EXECUTION_CPU);
        auto source = plain_view(context, keys, "raw sort keys cannot have validity", eager_host);
        if (keys->byte_width != 4 && keys->byte_width != 8)
            throw Error(MA_EINVAL, "sort keys require unsigned 4- or 8-byte storage");
        if (key_bits == 0 || key_bits > keys->byte_width * 8u)
            throw Error(MA_EINVAL, "invalid significant key bit count");
        const uint64_t count = keys->length, key_width = keys->byte_width;
        uint64_t value_width = sizeof(uint64_t);
        ValidatedView payload{};
        if (values != nullptr) {
            payload = plain_view(context, values, "raw sort values cannot have validity", eager_host);
            if (values->length != count) throw Error(MA_EINVAL, "sort values length differs from keys");
            value_width = values->byte_width;
        }

        policy::Workload workload;
        workload.kind = policy::OpKind::Sort;
        workload.rows = count;
        workload.complexity = (key_bits + 7u) / 8u;
        policy::inspect_buffer(keys->values, workload);
        if (values != nullptr) policy::inspect_buffer(values->values, workload);

        if (policy::resolve_execution(context, execution, workload)) {
            try {
                ma::detail::gpu::sort_pairs(context, *keys, values, key_bits, *out);
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }
        if (!eager_host) {
            materialize_host(context, source);
            if (values != nullptr) materialize_host(context, payload);
        }

        // Check every key before reserving anything.
        if (key_bits < key_width * 8u && count != 0) {
            std::atomic<bool> bad_key{false};
            const uint8_t* key_src = source.base();
            parallel::parallel_for(count, 32768, [&](unsigned, uint64_t begin, uint64_t end) {
                if (bad_key.load(std::memory_order_relaxed)) return;
                if (key_width == 4) {
                    const uint32_t mask = ~((uint32_t{1} << key_bits) - 1u);
                    for (uint64_t row = begin; row < end; ++row) {
                        if (load_elem<uint32_t>(key_src, row) & mask) {
                            bad_key.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                } else {
                    const uint64_t mask = ~((uint64_t{1} << key_bits) - 1u);
                    for (uint64_t row = begin; row < end; ++row) {
                        if (load_elem<uint64_t>(key_src, row) & mask) {
                            bad_key.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            });
            if (bad_key.load(std::memory_order_relaxed))
                throw Error(MA_EINVAL, "sort key has bits above key_bits");
        }

        const uint64_t key_bytes = multiply(count, key_width, "sort key size overflow");
        const uint64_t value_bytes = multiply(count, value_width, "sort value size overflow");
        ma::detail::UninitializedScratch<uint8_t> key_scratch(context, key_bytes), value_scratch(context, value_bytes);
        auto reservation = ma::detail::reserve(context, add(ma::detail::padded_capacity(key_bytes, context),
                                                           ma::detail::padded_capacity(value_bytes, context),
                                                           "sort output capacity overflow"));
        auto sorted_keys = ma::detail::allocate_reserved(context, reservation, key_bytes, Fill::unfilled);
        auto sorted_values = ma::detail::allocate_reserved(context, reservation, value_bytes, Fill::unfilled);
        auto* key_data = ma::detail::mutable_data(sorted_keys.get());
        auto* value_data = ma::detail::mutable_data(sorted_values.get());

        if (count != 0) {
            const uint8_t* key_src = source.base();
            const uint8_t* val_src = values != nullptr ? payload.base() : nullptr;
            parallel::parallel_for(count, 16384, [&](unsigned, uint64_t begin, uint64_t end) {
                const uint64_t n = end - begin;
                std::memcpy(key_data + begin * key_width, key_src + begin * key_width,
                            static_cast<size_t>(n * key_width));
                if (values != nullptr) {
                    std::memcpy(value_data + begin * value_width, val_src + begin * value_width,
                                static_cast<size_t>(n * value_width));
                } else {
                    for (uint64_t row = begin; row < end; ++row) {
                        store_elem<uint64_t>(value_data, row, row);
                    }
                }
            });
        }

        ma::detail::cpu::radix_sort(key_data, key_scratch.data(), key_width, (key_bits + 7) / 8,
                                    value_data, value_scratch.data(), value_width, count);
        *out = {sorted_keys.release(), sorted_values.release(), count};
    });
}

extern "C" ma_status ma_cpu_invert_permutation(ma_context* context, const ma_fixed_width_view* permutation,
                                              ma_execution execution, ma_buffer** out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "inversion output pointer is null");
        check_execution(execution);
        const bool eager_host = (execution == MA_EXECUTION_CPU);
        auto source = plain_view(context, permutation, "raw permutation cannot have validity", eager_host);
        if (permutation->byte_width != 4 && permutation->byte_width != 8)
            throw Error(MA_EINVAL, "permutation requires unsigned 4- or 8-byte storage");

        policy::Workload workload;
        workload.kind = policy::OpKind::Select;
        workload.rows = permutation->length;
        policy::inspect_buffer(permutation->values, workload);
        policy::inspect_buffer(permutation->validity, workload);

        if (policy::resolve_execution(context, execution, workload)) {
            try {
                *out = ma::detail::gpu::invert_permutation(context, *permutation).release();
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }
        if (!eager_host) materialize_host(context, source);

        const uint64_t count = permutation->length;
        const uint32_t width = permutation->byte_width;
        const uint64_t seen_bytes = bitmap_bytes(count);
        const uint64_t bytes = multiply(count, width, "inversion output size overflow");
        const uint8_t* src_base = source.base();

        if (count < 65536 || parallel::choose_lanes(count, 32768) <= 1u) {
            ma::detail::Scratch<uint8_t> seen(context, seen_bytes);
            for (uint64_t row = 0; row < count; ++row) {
                const uint64_t position = unsigned_at(source.value(row), width);
                if (position >= count) throw Error(MA_EINVAL, "permutation entry is outside its length");
                if (ma::detail::cpu::bit(seen.data(), position)) throw Error(MA_EINVAL, "permutation repeats an entry");
                ma::detail::cpu::set_bit(seen.data(), position);
            }
            auto reservation = ma::detail::reserve(context, ma::detail::padded_capacity(bytes, context));
            auto result = ma::detail::allocate_reserved(context, reservation, bytes, Fill::unfilled);
            auto* data = ma::detail::mutable_data(result.get());
            if (width == 4) {
                for (uint64_t row = 0; row < count; ++row) {
                    const uint32_t pos = load_elem<uint32_t>(src_base, row);
                    store_elem<uint32_t>(data, pos, static_cast<uint32_t>(row));
                }
            } else {
                for (uint64_t row = 0; row < count; ++row) {
                    const uint64_t pos = load_elem<uint64_t>(src_base, row);
                    store_elem<uint64_t>(data, pos, row);
                }
            }
            *out = result.release();
            return;
        }

        ma::detail::UninitializedScratch<uint8_t> seen(context, seen_bytes);
        uint8_t* seen_ptr = seen.data();
        parallel::parallel_for(seen_bytes, 32768, [&](unsigned, uint64_t begin, uint64_t end) {
            std::memset(seen_ptr + begin, 0, static_cast<size_t>(end - begin));
        });

        std::atomic<bool> has_error{false};
        parallel::parallel_for(count, 32768, [&](unsigned, uint64_t begin, uint64_t end) {
            if (has_error.load(std::memory_order_relaxed)) return;
            if (width == 4) {
                for (uint64_t row = begin; row < end; ++row) {
                    const uint64_t pos = load_elem<uint32_t>(src_base, row);
                    if (pos >= count) {
                        has_error.store(true, std::memory_order_relaxed);
                        return;
                    }
                    const uint8_t mask = static_cast<uint8_t>(1u << (pos & 7u));
                    if (__atomic_fetch_or(seen_ptr + (pos >> 3), mask, __ATOMIC_RELAXED) & mask) {
                        has_error.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            } else {
                for (uint64_t row = begin; row < end; ++row) {
                    const uint64_t pos = load_elem<uint64_t>(src_base, row);
                    if (pos >= count) {
                        has_error.store(true, std::memory_order_relaxed);
                        return;
                    }
                    const uint8_t mask = static_cast<uint8_t>(1u << (pos & 7u));
                    if (__atomic_fetch_or(seen_ptr + (pos >> 3), mask, __ATOMIC_RELAXED) & mask) {
                        has_error.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        });

        if (has_error.load(std::memory_order_relaxed)) {
            // Re-scan sequentially to report the exact first error in row order.
            std::memset(seen_ptr, 0, static_cast<size_t>(seen_bytes));
            for (uint64_t row = 0; row < count; ++row) {
                const uint64_t position = unsigned_at(source.value(row), width);
                if (position >= count) throw Error(MA_EINVAL, "permutation entry is outside its length");
                if (ma::detail::cpu::bit(seen_ptr, position)) throw Error(MA_EINVAL, "permutation repeats an entry");
                ma::detail::cpu::set_bit(seen_ptr, position);
            }
        }

        auto reservation = ma::detail::reserve(context, ma::detail::padded_capacity(bytes, context));
        // A complete permutation writes every position.
        auto result = ma::detail::allocate_reserved(context, reservation, bytes, Fill::unfilled);
        auto* data = ma::detail::mutable_data(result.get());
        parallel::parallel_for(count, 32768, [&](unsigned, uint64_t begin, uint64_t end) {
            if (width == 4) {
                for (uint64_t row = begin; row < end; ++row) {
                    const uint32_t pos = load_elem<uint32_t>(src_base, row);
                    store_elem<uint32_t>(data, pos, static_cast<uint32_t>(row));
                }
            } else {
                for (uint64_t row = begin; row < end; ++row) {
                    const uint64_t pos = load_elem<uint64_t>(src_base, row);
                    store_elem<uint64_t>(data, pos, row);
                }
            }
        });
        *out = result.release();
    });
}
