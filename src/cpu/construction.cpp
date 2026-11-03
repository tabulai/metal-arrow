// Construction and segment primitives (ADR 0006): histogram, stable positions,
// gather, COO symmetrization, COO -> CSR, segment boundaries and segment
// reductions. The native routes here define the results, statuses and
// messages the forced-GPU routes reproduce.
#include "ma/detail/cpu.hpp"
#include "ma/detail/gpu.hpp"
#include "ma/detail/sort.hpp"
#include "ma/detail/storage.hpp"
#include "ma/detail/views.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace {
using ma::detail::Error;
using ma::detail::Fill;
using ma::detail::cpu::add;
using ma::detail::cpu::gpu_route;
using ma::detail::cpu::multiply;
using ma::detail::cpu::plain_view;
using ma::detail::cpu::validate;
using ma::detail::cpu::ValidatedView;
namespace gpu = ma::detail::gpu;

struct Bytes16 {
    uint64_t low, high;
    bool operator==(const Bytes16&) const = default;
};
template<class T> T load(const uint8_t* base, uint64_t row) {
    T value;
    std::memcpy(&value, base + row * sizeof(T), sizeof(T));
    return value;
}
template<class T> void store(uint8_t* base, uint64_t row, T value) {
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
ValidatedView unsigned_view(ma_context* context, const ma_fixed_width_view* view, const char* validity_message,
                            const char* width_message) {
    auto result = plain_view(context, view, validity_message);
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
        const bool use_gpu = gpu_route(execution);
        const auto source = unsigned_view(context, keys, "histogram keys cannot have validity",
                                          "histogram keys require unsigned 4- or 8-byte storage");
        if (count_width != 4 && count_width != 8) throw Error(MA_EINVAL, "histogram count width must be 4 or 8");
        const uint64_t bytes = multiply(bins, count_width, "histogram output size overflow");
        if (count_width == 4 && keys->length > UINT32_MAX)
            throw Error(MA_EOVERFLOW, "histogram counts exceed 4-byte storage");
        if (use_gpu) {
            *out = gpu::histogram(context, *keys, bins, count_width).release();
            return;
        }
        const uint8_t* base = source.base();
        by_unsigned(keys->byte_width, [&]<class K>(K) {
            for (uint64_t row = 0; row < keys->length; ++row)
                if (load<K>(base, row) >= bins) throw Error(MA_EINVAL, "histogram key is outside the bin count");
        });
        auto [result] = allocate_outputs<1>(context, {bytes}, {true}, Fill::zero);
        uint8_t* counts = data(result);
        by_unsigned(keys->byte_width, [&]<class K>(K) {
            by_unsigned(count_width, [&]<class C>(C) {
                C* bin = reinterpret_cast<C*>(counts); // owned storage is 64-byte aligned
                for (uint64_t row = 0; row < keys->length; ++row) ++bin[load<K>(base, row)];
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
        const bool use_gpu = gpu_route(execution);
        const auto source = unsigned_view(context, keys, "raw sort keys cannot have validity",
                                          "sort keys require unsigned 4- or 8-byte storage");
        if (key_bits == 0 || key_bits > keys->byte_width * 8u)
            throw Error(MA_EINVAL, "invalid significant key bit count");
        if (order != MA_SORT_ASCENDING && order != MA_SORT_DESCENDING) throw Error(MA_EINVAL, "invalid sort order");
        if (position_width != 4 && position_width != 8) throw Error(MA_EINVAL, "sort position width must be 4 or 8");
        const uint64_t count = keys->length, key_width = keys->byte_width;
        const uint64_t key_bytes = multiply(count, key_width, "sort key size overflow");
        const uint64_t position_bytes = multiply(count, position_width, "sort output size overflow");
        if (position_width == 4 && count > (uint64_t{1} << 32))
            throw Error(MA_EOVERFLOW, "sort positions exceed 4-byte storage");
        if (use_gpu) {
            *out = gpu::positions(context, *keys, key_bits, order == MA_SORT_DESCENDING, position_width).release();
            return;
        }
        for (uint64_t row = 0; row < count; ++row)
            if (key_bits < 64 && (ma::detail::cpu::unsigned_at(source.value(row), keys->byte_width) >> key_bits) != 0)
                throw Error(MA_EINVAL, "sort key has bits above key_bits");

        ma::detail::Scratch<uint8_t> sorted_keys(context, key_bytes), key_scratch(context, key_bytes),
            position_scratch(context, position_bytes);
        auto [result] = allocate_outputs<1>(context, {position_bytes}, {true}, Fill::unfilled);
        uint8_t* positions = data(result);
        if (key_bytes) std::memcpy(sorted_keys.data(), source.base(), static_cast<size_t>(key_bytes));
        by_unsigned(position_width, [&]<class P>(P) {
            for (uint64_t row = 0; row < count; ++row) store<P>(positions, row, static_cast<P>(row));
        });
        ma::detail::cpu::radix_sort(sorted_keys.data(), key_scratch.data(), key_width, (key_bits + 7) / 8, positions,
                                    position_scratch.data(), position_width, count,
                                    order == MA_SORT_DESCENDING ? 0xFF : 0);
        *out = result.release();
    });
}

extern "C" ma_status ma_cpu_gather(ma_context* context, const ma_fixed_width_view* values,
                                   const ma_fixed_width_view* indices, ma_execution execution, ma_buffer** out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "gather output pointer is null");
        const bool use_gpu = gpu_route(execution);
        const auto source = plain_view(context, values, "gather values cannot have validity");
        const auto selection = unsigned_view(context, indices, "gather indices cannot have validity",
                                             "gather indices require unsigned 4- or 8-byte storage");
        const uint64_t bytes = multiply(indices->length, values->byte_width, "gather output size overflow");
        if (use_gpu) {
            *out = gpu::gather(context, *values, *indices).release();
            return;
        }
        const uint8_t* index_base = selection.base();
        by_unsigned(indices->byte_width, [&]<class I>(I) {
            for (uint64_t row = 0; row < indices->length; ++row)
                if (load<I>(index_base, row) >= values->length)
                    throw Error(MA_EINVAL, "gather index is outside the source range");
        });
        auto [result] = allocate_outputs<1>(context, {bytes}, {true}, Fill::unfilled);
        uint8_t* target = data(result);
        const uint8_t* value_base = source.base();
        by_unsigned(indices->byte_width, [&]<class I>(I) {
            by_width(values->byte_width, [&]<class V>(V) {
                for (uint64_t row = 0; row < indices->length; ++row)
                    store<V>(target, row, load<V>(value_base, load<I>(index_base, row)));
            });
        });
        *out = result.release();
    });
}

extern "C" ma_status ma_cpu_symmetrize_coo(ma_context* context, const ma_fixed_width_view* rows,
                                           const ma_fixed_width_view* columns, const ma_fixed_width_view* values,
                                           uint64_t vertices, uint64_t max_entries, uint32_t id_width,
                                           ma_execution execution, ma_coo_result* out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "symmetrize output pointer is null");
        const bool use_gpu = gpu_route(execution);
        const char* width_message = "COO endpoints require unsigned 4- or 8-byte storage";
        const auto first = unsigned_view(context, rows, "COO rows cannot have validity", width_message);
        const auto second = unsigned_view(context, columns, "COO columns cannot have validity", width_message);
        if (columns->byte_width != rows->byte_width) throw Error(MA_EINVAL, "COO columns width differs from rows");
        if (columns->length != rows->length) throw Error(MA_EINVAL, "COO columns length differs from rows");
        ValidatedView payload{};
        if (values != nullptr) {
            payload = plain_view(context, values, "COO values cannot have validity");
            if (values->length != rows->length) throw Error(MA_EINVAL, "COO values length differs from rows");
        }
        if (id_width != 4 && id_width != 8) throw Error(MA_EINVAL, "COO id width must be 4 or 8");
        const uint64_t length = rows->length, width = rows->byte_width;
        const uint64_t value_width = values ? values->byte_width : 0;
        const uint64_t most = multiply(length, 2, "symmetrized entry count overflow");
        multiply(most, std::max<uint64_t>({width, value_width, id_width}), "symmetrized output size overflow");
        if (id_width == 4 && length > (uint64_t{1} << 32)) throw Error(MA_EOVERFLOW, "COO ids exceed 4-byte storage");
        if (use_gpu) {
            gpu::symmetrize_coo(context, *rows, *columns, values, vertices, max_entries, id_width, *out);
            return;
        }
        const uint8_t *row_base = first.base(), *column_base = second.base();
        uint64_t loops = 0;
        by_unsigned(rows->byte_width, [&]<class E>(E) {
            for (uint64_t row = 0; row < length; ++row) {
                const E source = load<E>(row_base, row), target = load<E>(column_base, row);
                if (source >= vertices || target >= vertices)
                    throw Error(MA_EINVAL, "edge endpoint is outside the vertex count");
                loops += source == target;
            }
        });
        const uint64_t entries = most - loops;
        if (entries > max_entries) throw Error(MA_EOVERFLOW, "symmetrized entry count exceeds max_entries");

        auto [out_rows, out_columns, out_values, out_ids] = allocate_outputs<4>(
            context, {entries * width, entries * width, entries * value_width, entries * id_width},
            {true, true, values != nullptr, true}, Fill::unfilled);
        by_unsigned(rows->byte_width, [&]<class E>(E) {
            by_unsigned(id_width, [&]<class D>(D) {
                uint8_t *target_rows = data(out_rows), *target_columns = data(out_columns), *ids = data(out_ids);
                uint64_t slot = 0;
                for (uint64_t row = 0; row < length; ++row) {
                    const E source = load<E>(row_base, row), target = load<E>(column_base, row);
                    store<E>(target_rows, slot, source);
                    store<E>(target_columns, slot, target);
                    store<D>(ids, slot++, static_cast<D>(row));
                    if (source == target) continue;
                    store<E>(target_rows, slot, target);
                    store<E>(target_columns, slot, source);
                    store<D>(ids, slot++, static_cast<D>(row));
                }
            });
        });
        if (values != nullptr) {
            by_unsigned(rows->byte_width, [&]<class E>(E) {
                by_width(values->byte_width, [&]<class V>(V) {
                    uint8_t* target_values = data(out_values);
                    const uint8_t* value_base = payload.base();
                    uint64_t slot = 0;
                    for (uint64_t row = 0; row < length; ++row) {
                        const V value = load<V>(value_base, row);
                        store<V>(target_values, slot++, value);
                        if (load<E>(row_base, row) != load<E>(column_base, row)) store<V>(target_values, slot++, value);
                    }
                });
            });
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
} // namespace

extern "C" ma_status ma_cpu_coo_to_csr(ma_context* context, const ma_fixed_width_view* rows,
                                       const ma_fixed_width_view* columns, const ma_fixed_width_view* values,
                                       const ma_coo_to_csr_options* options, ma_execution execution,
                                       ma_csr_result* out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "CSR output pointer is null");
        const bool use_gpu = gpu_route(execution);
        const auto keys = unsigned_view(context, rows, "CSR rows cannot have validity",
                                        "CSR rows require unsigned 4- or 8-byte storage");
        const auto targets = unsigned_view(context, columns, "CSR columns cannot have validity",
                                           "CSR columns require unsigned 4- or 8-byte storage");
        if (columns->length != rows->length) throw Error(MA_EINVAL, "CSR columns length differs from rows");
        ValidatedView payload{};
        if (values != nullptr) {
            payload = plain_view(context, values, "CSR values cannot have validity");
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
        if (use_gpu) {
            gpu::coo_to_csr(context, *rows, *columns, values, *options, *out);
            return;
        }
        const uint8_t *row_base = keys.base(), *column_base = targets.base();
        by_unsigned(rows->byte_width, [&]<class R>(R) {
            by_unsigned(columns->byte_width, [&]<class C>(C) {
                for (uint64_t entry = 0; entry < entries; ++entry) {
                    if (load<R>(row_base, entry) >= num_rows)
                        throw Error(MA_EINVAL, "CSR row key is outside the row count");
                    if (load<C>(column_base, entry) >= num_columns)
                        throw Error(MA_EINVAL, "CSR column is outside the column count");
                }
            });
        });

        // A counting fill: row sizes, their prefix sums (cursors[r] becomes row
        // r's start), then one cursor per row advanced in input order.
        ma::detail::Scratch<uint64_t> cursors(context, offset_count);
        auto [out_offsets, out_columns, out_values, out_positions] = allocate_outputs<4>(
            context, {offset_bytes, column_bytes, value_bytes, position_bytes},
            {true, true, values != nullptr, options->position_width != 0}, Fill::unfilled);
        by_unsigned(rows->byte_width, [&]<class R>(R) {
            for (uint64_t entry = 0; entry < entries; ++entry) ++cursors[uint64_t{load<R>(row_base, entry)} + 1];
        });
        by_unsigned(options->offset_width, [&]<class O>(O) {
            uint8_t* offsets = data(out_offsets);
            uint64_t running = 0;
            for (uint64_t row = 0; row < offset_count; ++row) {
                running += cursors[row];
                cursors[row] = running;
                store<O>(offsets, row, static_cast<O>(running));
            }
        });
        // Places every entry at its row cursor, in input order.
        const auto fill = [&](auto&& place) {
            by_unsigned(rows->byte_width, [&]<class R>(R) {
                for (uint64_t entry = 0; entry < entries; ++entry) place(entry, cursors[load<R>(row_base, entry)]++);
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
            // The first pass left cursors[r] at row r's end, which is row r+1's start.
            for (uint64_t row = num_rows; row > 0; --row) cursors[row] = cursors[row - 1];
            cursors[0] = 0;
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

extern "C" ma_status ma_cpu_segment_boundaries(ma_context* context, const ma_fixed_width_view* keys,
                                               ma_execution execution, ma_buffer** out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "boundaries output pointer is null");
        const bool use_gpu = gpu_route(execution);
        const auto source = plain_view(context, keys, "segment keys cannot have validity");
        const uint64_t count = keys->length;
        multiply(add(count, 1, "boundary output size overflow"), sizeof(uint64_t), "boundary output size overflow");
        if (use_gpu) {
            *out = gpu::segment_boundaries(context, *keys).release();
            return;
        }
        const uint8_t* base = source.base();
        uint64_t runs = 0;
        by_width(keys->byte_width, [&]<class K>(K) {
            for (uint64_t row = 0; row < count; ++row) runs += row == 0 || !(load<K>(base, row) == load<K>(base, row - 1));
        });
        auto [result] = allocate_outputs<1>(context, {(runs + 1) * sizeof(uint64_t)}, {true}, Fill::unfilled);
        uint8_t* starts = data(result);
        uint64_t run = 0;
        by_width(keys->byte_width, [&]<class K>(K) {
            for (uint64_t row = 0; row < count; ++row)
                if (row == 0 || !(load<K>(base, row) == load<K>(base, row - 1))) store<uint64_t>(starts, run++, row);
        });
        store<uint64_t>(starts, run, count);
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
// The positional tree of ADR 0006: blocks of 64 positions from begin, each
// -0.0 plus its valid values left to right, combined level by level with an
// odd last node carried up. Folding blocks as a binary counter, then the
// remaining nodes from the right, builds exactly that tree.
template<class F> F tree_sum(const ValidatedView& values, uint64_t begin, uint64_t end) {
    F nodes[64];
    unsigned levels[64], depth = 0;
    const uint8_t* base = values.base();
    for (uint64_t block = begin; block < end; block += 64) {
        const uint64_t stop = std::min(end, block + 64);
        F partial = -F(0);
        for (uint64_t row = block; row < stop; ++row)
            if (values.valid(row)) partial += load<F>(base, row);
        unsigned level = 0;
        for (; depth && levels[depth - 1] == level; ++level) partial = nodes[--depth] + partial;
        nodes[depth] = partial;
        levels[depth++] = level;
    }
    F result = nodes[depth - 1];
    while (--depth) result = nodes[depth - 1] + result;
    return result;
}
template<class F> F canonical(F value) {
    if (!std::isnan(value)) return value;
    if constexpr (sizeof(F) == 4) return std::bit_cast<float>(uint32_t{0x7FC00000});
    else return std::bit_cast<double>(uint64_t{0x7FF8000000000000});
}
} // namespace

extern "C" ma_status ma_cpu_segment_reduce(ma_context* context, const ma_fixed_width_view* offsets,
                                           const ma_fixed_width_view* values,
                                           const ma_segment_reduce_options* options, ma_execution execution,
                                           ma_fixed_width_result* out) {
    return ma::detail::api(context, [&] {
        if (out == nullptr) throw Error(MA_EINVAL, "segment output pointer is null");
        const bool use_gpu = gpu_route(execution);
        const auto bounds = unsigned_view(context, offsets, "segment offsets cannot have validity",
                                          "segment offsets require unsigned 4- or 8-byte storage");
        if (offsets->length == 0) throw Error(MA_EINVAL, "segment offsets need at least one entry");
        const auto source = validate(context, values, false);
        check_segment_options(options, values->byte_width);
        const uint32_t type = options->value_type, op = options->op;
        const uint64_t segments = offsets->length - 1;
        const uint32_t result_width = op == MA_SEGMENT_SUM ? 8 - 4 * (type == MA_VALUE_FLOAT32) : values->byte_width;
        const uint64_t result_bytes = multiply(segments, result_width, "segment output size overflow");
        if (use_gpu) {
            gpu::segment_reduce(context, *offsets, *values, *options, *out);
            return;
        }
        const auto offset = [&](uint64_t index) {
            return ma::detail::cpu::unsigned_at(bounds.value(index), offsets->byte_width);
        };
        for (uint64_t index = 0; index < segments; ++index)
            if (offset(index + 1) < offset(index)) throw Error(MA_EINVAL, "segment offsets decrease");
        if (offset(segments) > values->length) throw Error(MA_EINVAL, "segment offsets exceed the values");

        const auto valid_count = [&](uint64_t begin, uint64_t end) {
            return values->validity ? ma::detail::cpu::count_set(source.validity.data,
                                                                 values->validity_bit_offset + begin, end - begin)
                                    : end - begin;
        };
        const auto is_null = [&](uint64_t valid) {
            return (op != MA_SEGMENT_SUM && valid == 0) || valid < options->min_count;
        };
        // Exact integer sums: 128-bit accumulation, one range check per segment.
        const auto exact_sum = [&]<class T>(T, uint64_t begin, uint64_t end) {
            __int128 sum = 0;
            for (uint64_t row = begin; row < end; ++row)
                if (source.valid(row)) sum += load<T>(source.base(), row);
            return sum;
        };
        const auto fits = [&](__int128 sum) {
            return signed_type(type) ? sum >= INT64_MIN && sum <= INT64_MAX
                                     : sum >= 0 && sum <= static_cast<__int128>(UINT64_MAX);
        };
        uint64_t null_count = 0;
        // Fewer than 2^32 32-bit values cannot leave a 64-bit sum.
        const bool check_sums = op == MA_SEGMENT_SUM && !floating(type) &&
                                (values->byte_width == 8 || values->length > UINT32_MAX);
        for (uint64_t index = 0; index < segments; ++index) {
            const uint64_t begin = offset(index), end = offset(index + 1);
            const bool null = is_null(valid_count(begin, end));
            null_count += null;
            if (check_sums && !null) // a null segment publishes no sum
                by_type(type, [&]<class T>(T) {
                    if constexpr (std::is_integral_v<T>)
                        if (!fits(exact_sum(T{}, begin, end)))
                            throw Error(MA_EOVERFLOW, "segment sum overflows its result type");
                });
        }

        const uint64_t validity_bytes = null_count ? ma::detail::cpu::bitmap_bytes(segments) : 0;
        auto [result_values, result_validity] = allocate_outputs<2>(context, {result_bytes, validity_bytes},
                                                                    {true, null_count != 0}, Fill::unfilled);
        uint8_t* target = data(result_values);
        ma::detail::cpu::BitWriter bits(null_count ? data(result_validity) : nullptr);
        by_type(type, [&]<class T>(T) {
            for (uint64_t index = 0; index < segments; ++index) {
                const uint64_t begin = offset(index), end = offset(index + 1);
                const uint64_t valid = valid_count(begin, end);
                const bool null = is_null(valid);
                if (null_count) bits.append(null ? 0 : 1, 1);
                if constexpr (std::is_floating_point_v<T>) {
                    store<T>(target, index, null ? T(0) : valid == 0 ? T(0) : canonical(tree_sum<T>(source, begin, end)));
                } else if (op == MA_SEGMENT_SUM) {
                    const __int128 sum = null ? 0 : exact_sum(T{}, begin, end);
                    if (signed_type(type)) store<int64_t>(target, index, static_cast<int64_t>(sum));
                    else store<uint64_t>(target, index, static_cast<uint64_t>(sum));
                } else {
                    T best{};
                    bool found = false;
                    for (uint64_t row = begin; row < end && !null; ++row) {
                        if (!source.valid(row)) continue;
                        const T value = load<T>(source.base(), row);
                        if (!found || (op == MA_SEGMENT_MIN ? value < best : best < value)) best = value;
                        found = true;
                    }
                    store<T>(target, index, null ? T{} : best);
                }
            }
        });
        if (null_count) bits.finish();
        *out = {result_values.release(), result_validity.release(), segments, null_count};
    });
}
