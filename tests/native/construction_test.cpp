// Construction and segment primitives (ADR 0006): the native CPU routes
// against simple references and, when the core has Metal and the context Metal
// storage, forced GPU against the CPU route: identical statuses, messages and
// bytes, without leaks. Contexts poison storage that routes promise to
// overwrite, so an unwritten byte shows up as a difference. ctest runs this on
// CPU storage, on Metal storage and under the Metal API and shader validators.
#include "ma_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

#include "route_harness.hpp"

namespace {
using namespace route_harness;
template<class T> Bytes raw(const std::vector<T>& values) {
    Bytes result(values.size() * sizeof(T));
    if (!values.empty()) std::memcpy(result.data(), values.data(), result.size());
    return result;
}
template<class T> std::vector<T> as(const Bytes& data) {
    CHECK(data.size() % sizeof(T) == 0);
    std::vector<T> result(data.size() / sizeof(T));
    if (!data.empty()) std::memcpy(result.data(), data.data(), data.size());
    return result;
}
// Input bytes after one element of 0xA5 filler, so routes honour values_offset.
struct Input {
    Buffer buffer;
    ma_fixed_width_view view{};
    Input(ma_context* context, const Bytes& data, uint32_t width, const Bytes* validity = nullptr,
          Buffer* bitmap = nullptr) {
        Bytes padded(width, 0xa5);
        padded.insert(padded.end(), data.begin(), data.end());
        CHECK(ma_buffer_copy_from_host(context, padded.data(), padded.size(), &buffer.handle) == MA_OK);
        view.struct_size = sizeof(view);
        view.abi_version = MA_RUNTIME_ABI_VERSION;
        view.values = buffer.handle;
        view.values_offset = width;
        view.length = data.size() / width;
        view.byte_width = width;
        if (validity) {
            CHECK(ma_buffer_copy_from_host(context, validity->data(), validity->size(), &bitmap->handle) == MA_OK);
            view.validity = bitmap->handle;
        }
    }
};

ma_buffer* const sentinel = reinterpret_cast<ma_buffer*>(uintptr_t{0x1110});

Outcome histogram(ma_context* context, const ma_fixed_width_view& keys, uint64_t bins, uint32_t width,
                  ma_execution mode) {
    ma_buffer* out = sentinel;
    Outcome outcome;
    outcome.status = ma_cpu_histogram(context, &keys, bins, width, mode, &out);
    if (outcome.status == MA_OK) outcome.keep(out);
    else CHECK(out == sentinel);
    return outcome;
}
Outcome positions(ma_context* context, const ma_fixed_width_view& keys, uint32_t bits, uint32_t order,
                  uint32_t width, ma_execution mode) {
    ma_buffer* out = sentinel;
    Outcome outcome;
    outcome.status = ma_cpu_sort_positions(context, &keys, bits, order, width, mode, &out);
    if (outcome.status == MA_OK) outcome.keep(out);
    else CHECK(out == sentinel);
    return outcome;
}
Outcome gather(ma_context* context, const ma_fixed_width_view& values, const ma_fixed_width_view& indices,
               ma_execution mode) {
    ma_buffer* out = sentinel;
    Outcome outcome;
    outcome.status = ma_cpu_gather(context, &values, &indices, mode, &out);
    if (outcome.status == MA_OK) outcome.keep(out);
    else CHECK(out == sentinel);
    return outcome;
}
Outcome symmetrize(ma_context* context, const ma_fixed_width_view& rows, const ma_fixed_width_view& columns,
                   const ma_fixed_width_view* values, uint64_t vertices, uint64_t limit, uint32_t id_width,
                   ma_execution mode) {
    ma_coo_result out{sentinel, sentinel, sentinel, sentinel, 99};
    Outcome outcome;
    outcome.status = ma_cpu_symmetrize_coo(context, &rows, &columns, values, vertices, limit, id_width, mode, &out);
    if (outcome.status != MA_OK) {
        CHECK(out.rows == sentinel && out.columns == sentinel && out.values == sentinel && out.ids == sentinel);
        CHECK(out.entries == 99);
        return outcome;
    }
    outcome.length = out.entries;
    for (ma_buffer* buffer : {out.rows, out.columns, out.values, out.ids}) outcome.keep(buffer);
    return outcome;
}
ma_coo_to_csr_options csr_options(uint64_t rows, uint64_t columns, uint32_t offset_width, uint32_t position_width) {
    ma_coo_to_csr_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.num_rows = rows;
    options.num_columns = columns;
    options.offset_width = offset_width;
    options.position_width = position_width;
    return options;
}
Outcome csr(ma_context* context, const ma_fixed_width_view& rows, const ma_fixed_width_view& columns,
            const ma_fixed_width_view* values, const ma_coo_to_csr_options& options, ma_execution mode) {
    ma_csr_result out{sentinel, sentinel, sentinel, sentinel, 99};
    Outcome outcome;
    outcome.status = ma_cpu_coo_to_csr(context, &rows, &columns, values, &options, mode, &out);
    if (outcome.status != MA_OK) {
        CHECK(out.offsets == sentinel && out.columns == sentinel && out.values == sentinel &&
              out.positions == sentinel && out.entries == 99);
        return outcome;
    }
    outcome.length = out.entries;
    for (ma_buffer* buffer : {out.offsets, out.columns, out.values, out.positions}) outcome.keep(buffer);
    return outcome;
}
Outcome boundaries(ma_context* context, const ma_fixed_width_view& keys, ma_execution mode) {
    ma_buffer* out = sentinel;
    Outcome outcome;
    outcome.status = ma_cpu_segment_boundaries(context, &keys, mode, &out);
    if (outcome.status == MA_OK) outcome.keep(out);
    else CHECK(out == sentinel);
    return outcome;
}
ma_segment_reduce_options segment_options(uint32_t op, uint32_t type, uint64_t min_count) {
    ma_segment_reduce_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.op = op;
    options.value_type = type;
    options.min_count = min_count;
    return options;
}
Outcome reduce(ma_context* context, const ma_fixed_width_view& offsets, const ma_fixed_width_view& values,
               const ma_segment_reduce_options& options, ma_execution mode) {
    ma_fixed_width_result out{sentinel, sentinel, 99, 98};
    Outcome outcome;
    outcome.status = ma_cpu_segment_reduce(context, &offsets, &values, &options, mode, &out);
    if (outcome.status != MA_OK) {
        CHECK(out.values == sentinel && out.validity == sentinel && out.length == 99 && out.null_count == 98);
        return outcome;
    }
    outcome.length = out.length;
    outcome.nulls = out.null_count;
    CHECK((out.validity == nullptr) == (out.null_count == 0));
    outcome.keep(out.values);
    outcome.keep(out.validity);
    return outcome;
}

template<class T> std::vector<T> random_values(std::mt19937_64& rng, uint64_t count, uint64_t bound) {
    std::vector<T> result(count);
    for (auto& value : result) value = static_cast<T>(bound ? rng() % bound : rng());
    return result;
}
const uint64_t sizes[] = {0, 1, 255, 256, 257, 4096, 4097, 70001};

void histogram_routes() {
    Context context;
    std::mt19937_64 rng(11);
    for (uint64_t count : sizes) {
        for (uint64_t bins : {1ull, 37ull, 5000ull}) {
            auto keys = random_values<uint32_t>(rng, count, bins);
            for (uint64_t row = 0; row < count; row += 3) keys[row] = static_cast<uint32_t>(bins - 1); // a hub
            std::vector<uint64_t> expected(bins);
            for (uint32_t key : keys) ++expected[key];
            Input input(context.handle, raw(keys), 4);
            for (uint32_t width : {4u, 8u}) {
                const auto outcome = both(context.handle, [&](ma_execution mode) {
                    return histogram(context.handle, input.view, bins, width, mode);
                });
                CHECK(outcome.status == MA_OK);
                if (width == 8) CHECK(as<uint64_t>(outcome[0]) == expected);
                else CHECK(as<uint32_t>(outcome[0]) == std::vector<uint32_t>(expected.begin(), expected.end()));
            }
        }
    }
    const std::vector<uint64_t> bad{0, 4, 1};
    Input input(context.handle, raw(bad), 8);
    expect(both(context.handle, [&](ma_execution mode) { return histogram(context.handle, input.view, 4, 4, mode); }),
           MA_EINVAL, "histogram key is outside the bin count");
}

void positions_routes() {
    Context context;
    std::mt19937_64 rng(12);
    for (uint64_t count : sizes) {
        for (uint32_t bits : {1u, 9u, 32u}) {
            auto keys = random_values<uint32_t>(rng, count, bits == 32 ? 0 : 1ull << bits);
            if (bits == 32) for (uint64_t row = 0; row < count; row += 2) keys[row] = 5; // many ties
            Input input(context.handle, raw(keys), 4);
            for (uint32_t order : {0u, 1u}) {
                std::vector<uint64_t> expected(count);
                std::iota(expected.begin(), expected.end(), 0);
                std::stable_sort(expected.begin(), expected.end(), [&](uint64_t a, uint64_t b) {
                    return order ? keys[a] > keys[b] : keys[a] < keys[b];
                });
                for (uint32_t width : {4u, 8u}) {
                    const auto outcome = both(context.handle, [&](ma_execution mode) {
                        return positions(context.handle, input.view, bits, order, width, mode);
                    });
                    CHECK(outcome.status == MA_OK);
                    if (width == 8) CHECK(as<uint64_t>(outcome[0]) == expected);
                    else CHECK(as<uint32_t>(outcome[0]) == std::vector<uint32_t>(expected.begin(), expected.end()));
                }
            }
        }
    }
    // A key with a bit above key_bits is refused before any output, on both
    // routes, wherever it sits (the GPU checks it in the digit-histogram pass).
    for (const uint64_t count : {1ull, 4097ull, 70001ull}) {
        for (const uint64_t row : {uint64_t{0}, count / 2, count - 1}) {
            auto keys = random_values<uint32_t>(rng, count, 1ull << 9);
            keys[row] = 1u << 9;
            Input input(context.handle, raw(keys), 4);
            expect(both(context.handle, [&](ma_execution mode) {
                       return positions(context.handle, input.view, 9, 0, 8, mode);
                   }),
                   MA_EINVAL, "sort key has bits above key_bits");
        }
    }
}

void gather_routes() {
    Context context;
    std::mt19937_64 rng(13);
    for (uint64_t count : sizes) {
        for (uint32_t width : {1u, 2u, 4u, 8u, 16u}) {
            const uint64_t rows = 1 + rng() % 3000;
            Bytes values(rows * width);
            for (auto& byte : values) byte = static_cast<uint8_t>(rng());
            const auto indices = random_values<uint32_t>(rng, count, rows);
            Input source(context.handle, values, width), selection(context.handle, raw(indices), 4);
            const auto outcome = both(context.handle, [&](ma_execution mode) {
                return gather(context.handle, source.view, selection.view, mode);
            });
            Bytes expected;
            for (uint32_t index : indices)
                expected.insert(expected.end(), values.begin() + index * width, values.begin() + (index + 1) * width);
            CHECK(outcome.status == MA_OK && outcome[0] == expected);
            // An index equal to the source length is the first one outside it.
            if (count) {
                for (const uint64_t row : {uint64_t{0}, count - 1}) {
                    for (const uint32_t index_width : {4u, 8u}) {
                        Bytes outside;
                        if (index_width == 4) {
                            auto narrow = indices;
                            narrow[row] = static_cast<uint32_t>(rows);
                            outside = raw(narrow);
                        } else {
                            std::vector<uint64_t> wide(indices.begin(), indices.end());
                            wide[row] = rows;
                            outside = raw(wide);
                        }
                        Input bad(context.handle, outside, index_width);
                        expect(both(context.handle, [&](ma_execution mode) {
                                   return gather(context.handle, source.view, bad.view, mode);
                               }),
                               MA_EINVAL, "gather index is outside the source range");
                    }
                }
            }
        }
    }
}

void symmetrize_routes() {
    Context context;
    std::mt19937_64 rng(14);
    for (uint64_t count : sizes) {
        const uint64_t vertices = 1 + rng() % 40;
        auto rows = random_values<uint64_t>(rng, count, vertices), columns = random_values<uint64_t>(rng, count, vertices);
        for (uint64_t row = 0; row < count; row += 5) columns[row] = rows[row]; // self-loops
        const auto weights = random_values<uint32_t>(rng, count, 0);
        Input first(context.handle, raw(rows), 8), second(context.handle, raw(columns), 8);
        Input values(context.handle, raw(weights), 4);
        std::vector<uint64_t> out_rows, out_columns, ids;
        std::vector<uint32_t> out_values;
        for (uint64_t row = 0; row < count; ++row) {
            out_rows.push_back(rows[row]), out_columns.push_back(columns[row]), ids.push_back(row);
            out_values.push_back(weights[row]);
            if (rows[row] == columns[row]) continue;
            out_rows.push_back(columns[row]), out_columns.push_back(rows[row]), ids.push_back(row);
            out_values.push_back(weights[row]);
        }
        const auto outcome = both(context.handle, [&](ma_execution mode) {
            return symmetrize(context.handle, first.view, second.view, &values.view, vertices, UINT64_MAX, 8, mode);
        });
        CHECK(outcome.status == MA_OK && outcome.length == out_rows.size());
        CHECK(as<uint64_t>(outcome[0]) == out_rows && as<uint64_t>(outcome[1]) == out_columns);
        CHECK(as<uint32_t>(outcome[2]) == out_values && as<uint64_t>(outcome[3]) == ids);
        // A limit equal to the entry count admits it; one less refuses it.
        const auto exact = both(context.handle, [&](ma_execution mode) {
            return symmetrize(context.handle, first.view, second.view, &values.view, vertices, out_rows.size(), 8, mode);
        });
        CHECK(exact == outcome);
        if (count) {
            expect(both(context.handle, [&](ma_execution mode) {
                       return symmetrize(context.handle, first.view, second.view, nullptr, vertices, out_rows.size() - 1,
                                         4, mode);
                   }),
                   MA_EOVERFLOW, "symmetrized entry count exceeds max_entries");
        }
    }
}

void csr_routes() {
    Context context;
    std::mt19937_64 rng(15);
    for (uint64_t count : sizes) {
        for (uint64_t num_rows : {1ull, 300ull, 70000ull}) {
            auto rows = random_values<uint32_t>(rng, count, num_rows);
            for (uint64_t row = 0; row < count; row += 4) rows[row] = static_cast<uint32_t>(num_rows / 2); // a hub
            const auto columns = random_values<uint64_t>(rng, count, 1000);
            const auto weights = random_values<uint16_t>(rng, count, 0);
            Input keys(context.handle, raw(rows), 4), targets(context.handle, raw(columns), 8);
            Input values(context.handle, raw(weights), 2);
            std::vector<uint64_t> order(count), offsets(num_rows + 1);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](uint64_t a, uint64_t b) { return rows[a] < rows[b]; });
            for (uint32_t row : rows) ++offsets[row + 1];
            std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
            std::vector<uint64_t> expected_columns;
            std::vector<uint16_t> expected_values;
            for (uint64_t slot : order) expected_columns.push_back(columns[slot]), expected_values.push_back(weights[slot]);
            for (const auto& [offset_width, position_width] : {std::pair{4u, 4u}, std::pair{8u, 0u}, std::pair{4u, 8u}}) {
                const auto options = csr_options(num_rows, 1000, offset_width, position_width);
                const auto outcome = both(context.handle, [&](ma_execution mode) {
                    return csr(context.handle, keys.view, targets.view, &values.view, options, mode);
                });
                CHECK(outcome.status == MA_OK && outcome.length == count);
                if (offset_width == 8) CHECK(as<uint64_t>(outcome[0]) == offsets);
                else CHECK(as<uint32_t>(outcome[0]) == std::vector<uint32_t>(offsets.begin(), offsets.end()));
                CHECK(as<uint64_t>(outcome[1]) == expected_columns && as<uint16_t>(outcome[2]) == expected_values);
                CHECK(outcome.present[3] == (position_width != 0));
                if (position_width == 8) CHECK(as<uint64_t>(outcome[3]) == order);
                if (position_width == 4) CHECK(as<uint32_t>(outcome[3]) == std::vector<uint32_t>(order.begin(), order.end()));
            }
            if (count > 10) {
                // A bad column before a bad row key wins, and the other way round.
                auto bad_rows = rows;
                auto bad_columns = columns;
                bad_rows[count - 1] = static_cast<uint32_t>(num_rows);
                bad_columns[count / 2] = 1000;
                Input first(context.handle, raw(bad_rows), 4), second(context.handle, raw(bad_columns), 8);
                const auto options = csr_options(num_rows, 1000, 4, 4);
                expect(both(context.handle, [&](ma_execution mode) {
                           return csr(context.handle, first.view, second.view, nullptr, options, mode);
                       }),
                       MA_EINVAL, "CSR column is outside the column count");
                expect(both(context.handle, [&](ma_execution mode) {
                           return csr(context.handle, first.view, targets.view, nullptr, options, mode);
                       }),
                       MA_EINVAL, "CSR row key is outside the row count");
            }
        }
    }
}

void boundary_routes() {
    Context context;
    std::mt19937_64 rng(16);
    for (uint64_t count : sizes) {
        for (uint32_t width : {1u, 2u, 4u, 8u, 16u}) {
            Bytes keys(count * width, 0);
            std::vector<uint64_t> expected;
            for (uint64_t row = 0; row < count; ++row) {
                if (row && rng() % 4) std::memcpy(&keys[row * width], &keys[(row - 1) * width], width);
                else keys[row * width + rng() % width] = static_cast<uint8_t>(rng());
                if (!row || std::memcmp(&keys[row * width], &keys[(row - 1) * width], width)) expected.push_back(row);
            }
            expected.push_back(count);
            Input input(context.handle, keys, width);
            const auto outcome = both(context.handle, [&](ma_execution mode) {
                return boundaries(context.handle, input.view, mode);
            });
            CHECK(outcome.status == MA_OK && as<uint64_t>(outcome[0]) == expected);
        }
    }
}

// ADR 0006's tree, level by level.
template<class F> F tree(const std::vector<F>& values, const std::vector<bool>& valid, uint64_t begin, uint64_t end) {
    std::vector<F> nodes;
    for (uint64_t block = begin; block < end; block += 64) {
        F partial = -F(0);
        for (uint64_t row = block; row < std::min(end, block + 64); ++row)
            if (valid[row]) partial += values[row];
        nodes.push_back(partial);
    }
    while (nodes.size() > 1) {
        std::vector<F> next;
        for (size_t index = 0; index + 1 < nodes.size(); index += 2) next.push_back(nodes[index] + nodes[index + 1]);
        if (nodes.size() % 2) next.push_back(nodes.back());
        nodes = std::move(next);
    }
    return nodes.at(0);
}

void segment_routes() {
    Context context;
    std::mt19937_64 rng(17);
    for (uint64_t count : sizes) {
        for (uint64_t segments : {0ull, 1ull, 7ull, 500ull}) {
            std::vector<uint64_t> offsets(segments + 1);
            for (auto& offset : offsets) offset = count ? rng() % (count + 1) : 0;
            std::sort(offsets.begin(), offsets.end());
            std::vector<int64_t> values(count);
            for (auto& value : values) value = static_cast<int64_t>(rng() >> 24) - (int64_t{1} << 39); // sums fit
            std::vector<bool> valid(count);
            Bytes bitmap((count + 7) / 8 + 1, 0);
            for (uint64_t row = 0; row < count; ++row)
                if ((valid[row] = rng() % 5 != 0)) bitmap[row / 8] |= static_cast<uint8_t>(1u << (row % 8));
            Buffer bits;
            Input bounds(context.handle, raw(offsets), 8), source(context.handle, raw(values), 8, &bitmap, &bits);
            for (uint32_t op : {MA_SEGMENT_SUM, MA_SEGMENT_MIN, MA_SEGMENT_MAX}) {
                for (uint64_t min_count : {0ull, 2ull}) {
                    const auto options = segment_options(op, MA_VALUE_INT64, min_count);
                    const auto outcome = both(context.handle, [&](ma_execution mode) {
                        return reduce(context.handle, bounds.view, source.view, options, mode);
                    });
                    CHECK(outcome.status == MA_OK && outcome.length == segments);
                    const auto results = as<int64_t>(outcome[0]);
                    uint64_t nulls = 0;
                    for (uint64_t segment = 0; segment < segments; ++segment) {
                        __int128 sum = 0;
                        int64_t best = 0;
                        uint64_t seen = 0;
                        for (uint64_t row = offsets[segment]; row < offsets[segment + 1]; ++row) {
                            if (!valid[row]) continue;
                            sum += values[row];
                            if (!seen++ || (op == MA_SEGMENT_MIN ? values[row] < best : values[row] > best))
                                best = values[row];
                        }
                        const bool null = (op != MA_SEGMENT_SUM && seen == 0) || seen < min_count;
                        nulls += null;
                        CHECK(results[segment] == (null ? 0 : op == MA_SEGMENT_SUM ? static_cast<int64_t>(sum) : best));
                        if (outcome.nulls)
                            CHECK(((outcome[1][segment / 8] >> (segment % 8)) & 1) == !null);
                    }
                    CHECK(outcome.nulls == nulls);
                }
            }
            // Float32 sums on both CPU and forced GPU, bit-for-bit against the level-by-level tree.
            std::vector<uint32_t> offsets32(offsets.begin(), offsets.end());
            std::vector<float> floats(count);
            for (auto& value : floats) value = std::ldexp(static_cast<float>(rng() % 2000) - 1000.0f,
                                                          static_cast<int>(rng() % 60) - 30);
            Input bounds32(context.handle, raw(offsets32), 4);
            Input float_source(context.handle, raw(floats), 4, &bitmap, &bits);
            for (uint64_t min_count : {0ull, 2ull}) {
                const auto& off_view = min_count ? bounds32.view : bounds.view;
                const auto options = segment_options(MA_SEGMENT_SUM, MA_VALUE_FLOAT32, min_count);
                const auto outcome = both(context.handle, [&](ma_execution mode) {
                    return reduce(context.handle, off_view, float_source.view, options, mode);
                });
                CHECK(outcome.status == MA_OK && outcome.length == segments);
                const auto sums = as<float>(outcome[0]);
                uint64_t nulls = 0;
                for (uint64_t segment = 0; segment < segments; ++segment) {
                    const uint64_t begin = offsets[segment], end = offsets[segment + 1];
                    uint64_t seen = 0;
                    for (uint64_t row = begin; row < end; ++row) seen += valid[row];
                    const bool null = seen < min_count;
                    nulls += null;
                    const float expected = (null || seen == 0) ? 0.0f : tree(floats, valid, begin, end);
                    CHECK(std::memcmp(&sums[segment], &expected, sizeof(float)) == 0);
                    if (outcome.nulls)
                        CHECK(((outcome[1][segment / 8] >> (segment % 8)) & 1) == !null);
                }
                CHECK(outcome.nulls == nulls);
            }
        }
    }
    {
        // Exercise all integer partial kernels across 4- and 8-byte offsets and 32/64-bit signed/unsigned values.
        const uint64_t count = 300;
        const std::vector<uint64_t> offsets64{0, 1, 64, 64, 129, 257, 300};
        const std::vector<uint32_t> offsets32(offsets64.begin(), offsets64.end());
        Bytes bitmap((count + 7) / 8 + 1, 0);
        for (uint64_t row = 0; row < count; ++row)
            if (row % 7 != 0) bitmap[row / 8] |= static_cast<uint8_t>(1u << (row % 8));
        Input off64(context.handle, raw(offsets64), 8), off32(context.handle, raw(offsets32), 4);
        std::vector<int32_t> i32(count);
        std::vector<uint32_t> u32(count);
        std::vector<uint64_t> u64(count);
        for (uint64_t row = 0; row < count; ++row) {
            i32[row] = static_cast<int32_t>((row * 37) % 500) - 250;
            u32[row] = static_cast<uint32_t>((row * 53) % 1000) + 1u;
            u64[row] = ((row * 97) % 10000) + 1ull;
        }
        Buffer b_i32, b_u32, b_u64;
        Input s_i32(context.handle, raw(i32), 4, &bitmap, &b_i32);
        Input s_u32(context.handle, raw(u32), 4, &bitmap, &b_u32);
        Input s_u64(context.handle, raw(u64), 8, &bitmap, &b_u64);
        for (const auto* off_view : {&off32.view, &off64.view}) {
            for (uint32_t op : {MA_SEGMENT_SUM, MA_SEGMENT_MIN, MA_SEGMENT_MAX}) {
                for (uint64_t min_count : {0ull, 2ull}) {
                    CHECK(both(context.handle, [&](ma_execution mode) {
                        return reduce(context.handle, *off_view, s_i32.view, segment_options(op, MA_VALUE_INT32, min_count), mode);
                    }).status == MA_OK);
                    CHECK(both(context.handle, [&](ma_execution mode) {
                        return reduce(context.handle, *off_view, s_u32.view, segment_options(op, MA_VALUE_UINT32, min_count), mode);
                    }).status == MA_OK);
                    CHECK(both(context.handle, [&](ma_execution mode) {
                        return reduce(context.handle, *off_view, s_u64.view, segment_options(op, MA_VALUE_UINT64, min_count), mode);
                    }).status == MA_OK);
                }
            }
        }
    }
    {
        // Validity from bit 5 after alternating filler bits. From bit 5,
        // segment 0 holds INT64_MAX and 1; from bit 0 it would hold INT64_MAX
        // alone. With min_count 3 the segment is null, and a null segment's
        // overflowing sum is no error; with min_count 0 it overflows.
        const std::vector<int64_t> values{INT64_MAX, 1, 5, -3, 9, 2};
        const bool valid[] = {true, true, true, false, true, true};
        Bytes bits(3, 0);
        for (unsigned bit = 0; bit < 5; bit += 2) bits[0] |= static_cast<uint8_t>(1u << bit);
        for (unsigned row = 0; row < 6; ++row)
            if (valid[row]) bits[(5 + row) / 8] |= static_cast<uint8_t>(1u << ((5 + row) % 8));
        Buffer bitmap;
        Input source(context.handle, raw(values), 8, &bits, &bitmap);
        source.view.validity_bit_offset = 5;
        const std::vector<uint64_t> offsets{0, 2, 6};
        Input bounds(context.handle, raw(offsets), 8);
        const auto options = segment_options(MA_SEGMENT_SUM, MA_VALUE_INT64, 3);
        const auto outcome = both(context.handle, [&](ma_execution mode) {
            return reduce(context.handle, bounds.view, source.view, options, mode);
        });
        CHECK(outcome.status == MA_OK && outcome.nulls == 1);
        CHECK(as<int64_t>(outcome[0]) == (std::vector<int64_t>{0, 16}) && (outcome[1].at(0) & 3) == 2);
        const auto counted = segment_options(MA_SEGMENT_SUM, MA_VALUE_INT64, 0);
        expect(both(context.handle, [&](ma_execution mode) {
                   return reduce(context.handle, bounds.view, source.view, counted, mode);
               }),
               MA_EOVERFLOW, "segment sum overflows its result type");
        // The data depends on the offset: read from bit 0, the same call succeeds.
        source.view.validity_bit_offset = 0;
        CHECK(reduce(context.handle, bounds.view, source.view, counted, MA_EXECUTION_CPU).status == MA_OK);
    }
    {
        // Float32 sums keep subnormals unflushed, overflow to infinity without
        // MA_EOVERFLOW, preserve -0.0f across empty interior 64-value blocks,
        // canonicalize NaNs to 0x7fc00000u, and match bit-for-bit on forced GPU;
        // forced GPU refuses float64 reductions with MA_ENOTSUP.
        const auto f32_bits = [](float v) {
            uint32_t u = 0;
            std::memcpy(&u, &v, sizeof(u));
            return u;
        };
        const auto f32_from_bits = [](uint32_t u) {
            float v = 0.0f;
            std::memcpy(&v, &u, sizeof(v));
            return v;
        };
        const float tiny = std::numeric_limits<float>::min(), top = std::numeric_limits<float>::max();
        const float sub = std::numeric_limits<float>::denorm_min();
        const float inf = std::numeric_limits<float>::infinity();
        const std::vector<float> values{
            1.5f * tiny, -tiny,                 // [0, 2): subnormal result 0.5 * min_normal
            top, top,                           // [2, 4): +inf without MA_EOVERFLOW
            sub, sub, -sub,                     // [4, 7): denorm_min preserved
            -0.0f,                              // [7, 8): -0.0f survives
            -0.0f, 0.0f,                        // [8, 10): +0.0f wins tie
            f32_from_bits(0xffc00123u), 1.0f,   // [10, 12): negative payload qNaN -> 0x7fc00000u
            f32_from_bits(0x7f800001u), 2.0f,   // [12, 14): sNaN -> 0x7fc00000u
            inf, -inf,                          // [14, 16): inf + -inf -> 0x7fc00000u
        };
        const std::vector<uint64_t> offsets{0, 2, 4, 7, 8, 10, 10, 12, 14, 16};
        Input bounds(context.handle, raw(offsets), 8), source(context.handle, raw(values), 4);
        const auto options = segment_options(MA_SEGMENT_SUM, MA_VALUE_FLOAT32, 0);
        const auto outcome = both(context.handle, [&](ma_execution mode) {
            return reduce(context.handle, bounds.view, source.view, options, mode);
        });
        CHECK(outcome.status == MA_OK);
        const auto sums = as<float>(outcome[0]);
        CHECK(sums[0] == 0.5f * tiny && sums[0] != 0.0f);
        CHECK(f32_bits(sums[1]) == 0x7f800000u);
        CHECK(f32_bits(sums[2]) == f32_bits(sub));
        CHECK(f32_bits(sums[3]) == 0x80000000u);
        CHECK(f32_bits(sums[4]) == 0x00000000u);
        CHECK(f32_bits(sums[5]) == 0x00000000u);
        CHECK(f32_bits(sums[6]) == 0x7fc00000u);
        CHECK(f32_bits(sums[7]) == 0x7fc00000u);
        CHECK(f32_bits(sums[8]) == 0x7fc00000u);

        // Three 64-position blocks where block 1 is wholly invalid (holding NaNs)
        // and block 2 is an odd trailing all-invalid block: block 0's -0.0f must survive,
        // while an all-invalid segment emits +0.0f (and becomes null when min_count > 0).
        std::vector<float> blocked(200, f32_from_bits(0xffc00123u));
        Bytes blocked_bits((blocked.size() + 7) / 8 + 1, 0);
        blocked[5] = -0.0f;
        blocked_bits[5 / 8] |= static_cast<uint8_t>(1u << (5 % 8));
        Buffer blocked_bitmap;
        Input blocked_source(context.handle, raw(blocked), 4, &blocked_bits, &blocked_bitmap);
        const std::vector<uint32_t> blocked_offsets{0, 192, 200};
        Input blocked_bounds(context.handle, raw(blocked_offsets), 4);
        for (uint64_t min_count : {0ull, 1ull}) {
            const auto res = both(context.handle, [&](ma_execution mode) {
                return reduce(context.handle, blocked_bounds.view, blocked_source.view,
                              segment_options(MA_SEGMENT_SUM, MA_VALUE_FLOAT32, min_count), mode);
            });
            CHECK(res.status == MA_OK && res.nulls == min_count);
            const auto bsums = as<float>(res[0]);
            CHECK(f32_bits(bsums[0]) == 0x80000000u && f32_bits(bsums[1]) == 0x00000000u);
        }

        const std::vector<double> doubles{1.5, -0.5, 2.0, 3.0};
        const std::vector<uint64_t> f64_offsets{0, 2, 4};
        Input f64_bounds(context.handle, raw(f64_offsets), 8), f64_source(context.handle, raw(doubles), 8);
        const auto f64_options = segment_options(MA_SEGMENT_SUM, MA_VALUE_FLOAT64, 0);
        gpu_rejects(context.handle,
                    [&](ma_execution mode) { return reduce(context.handle, f64_bounds.view, f64_source.view, f64_options, mode); },
                    MA_ENOTSUP, "GPU segment reductions do not support float64 values");
    }
    // A hub segment spanning many tree levels, and an exact overflow.
    std::vector<int64_t> values(300000, 3);
    values[0] = INT64_MAX - 3 * 299999 + 1; // joined, the exact sum is INT64_MAX + 1
    const std::vector<uint64_t> offsets{0, 1, 300000};
    Input bounds(context.handle, raw(offsets), 8), source(context.handle, raw(values), 8);
    const auto sum = segment_options(MA_SEGMENT_SUM, MA_VALUE_INT64, 0);
    CHECK(both(context.handle, [&](ma_execution mode) {
              return reduce(context.handle, bounds.view, source.view, sum, mode);
          }).status == MA_OK);
    const std::vector<uint64_t> joined{0, 300000};
    Input whole(context.handle, raw(joined), 8);
    expect(both(context.handle, [&](ma_execution mode) { return reduce(context.handle, whole.view, source.view, sum, mode); }),
           MA_EOVERFLOW, "segment sum overflows its result type");
}

// Tight budgets fail the same way on both routes, without leaks.
void budget_failures() {
    Context context(1 << 20);
    const std::vector<uint32_t> rows{0, 1, 2}, columns{1, 2, 0};
    Input keys(context.handle, raw(rows), 4), targets(context.handle, raw(columns), 4);
    const auto options = csr_options(1ull << 30, 3, 4, 4);
    const auto outcome = both(context.handle, [&](ma_execution mode) {
        return csr(context.handle, keys.view, targets.view, nullptr, options, mode);
    });
    CHECK(outcome.status == MA_EOOM);
    expect(both(context.handle, [&](ma_execution mode) { return histogram(context.handle, keys.view, 1ull << 30, 4, mode); }),
           MA_EOOM, outcome.message.c_str());
}

// Command buffers per successful forced-GPU route: one per host wait at a
// data-dependent boundary (ADR 0009). The command-buffer diet (X2) lowers
// several of these on purpose; a change anywhere else is a regression.
void command_buffer_counts() {
    Context context;
    std::mt19937_64 rng(31);
    const uint64_t count = 70001, vertices = 5000;
    const auto keys = random_values<uint32_t>(rng, count, vertices), targets = random_values<uint32_t>(rng, count, vertices);
    const auto weights = random_values<uint64_t>(rng, count, 1000);
    Input key_input(context.handle, raw(keys), 4), target_input(context.handle, raw(targets), 4);
    Input weight_input(context.handle, raw(weights), 8);
    std::vector<uint32_t> sorted = keys;
    std::sort(sorted.begin(), sorted.end());
    Input sorted_input(context.handle, raw(sorted), 4);
    std::vector<uint64_t> offsets{0};
    for (uint64_t end = 7; end < count; end += 1 + rng() % 13) offsets.push_back(end);
    offsets.push_back(count);
    Input offset_input(context.handle, raw(offsets), 8);
    const auto ok = [&](auto&& run) { CHECK(both(context.handle, run).status == MA_OK); };
    {
        const auto scope = expect_command_buffers(1); // S4b fused check + count (global)
        ok([&](ma_execution mode) { return histogram(context.handle, key_input.view, vertices, 4, mode); });
    }
    {
        const auto tg_keys = random_values<uint32_t>(rng, count, 512);
        Input tg_input(context.handle, raw(tg_keys), 4);
        const auto scope = expect_command_buffers(1); // S4b fused check + count (TG)
        ok([&](ma_execution mode) { return histogram(context.handle, tg_input.view, 512, 4, mode); });
    }
    {
        const auto scope = expect_command_buffers(2); // digit histograms; radix passes
        ok([&](ma_execution mode) { return positions(context.handle, key_input.view, 13, 0, 8, mode); });
    }
    {
        const auto scope = expect_command_buffers(1); // S4b fused check + gather
        ok([&](ma_execution mode) { return gather(context.handle, weight_input.view, key_input.view, mode); });
    }
    {
        const auto scope = expect_command_buffers(2); // check, tile counts and scan; emit
        ok([&](ma_execution mode) {
            return symmetrize(context.handle, key_input.view, target_input.view, &weight_input.view, vertices,
                              UINT64_MAX, 8, mode);
        });
    }
    {
        const auto scope = expect_command_buffers(2); // check, row counts/scan and digit histograms; radix passes and gathers
        const auto options = csr_options(vertices, vertices, 4, 4);
        ok([&](ma_execution mode) {
            return csr(context.handle, key_input.view, target_input.view, &weight_input.view, options, mode);
        });
    }
    {
        const auto scope = expect_command_buffers(2); // run counts and scan; emit
        ok([&](ma_execution mode) { return boundaries(context.handle, sorted_input.view, mode); });
    }
    {
        const auto scope = expect_command_buffers(3); // order check and block starts; partials and levels; write
        const auto options = segment_options(MA_SEGMENT_SUM, MA_VALUE_INT64, 0);
        ok([&](ma_execution mode) { return reduce(context.handle, offset_input.view, weight_input.view, options, mode); });
        std::vector<float> float_weights(count, 1.25f);
        Input float_input(context.handle, raw(float_weights), 4);
        const auto f32_options = segment_options(MA_SEGMENT_SUM, MA_VALUE_FLOAT32, 0);
        ok([&](ma_execution mode) { return reduce(context.handle, offset_input.view, float_input.view, f32_options, mode); });
    }
}

// Every limit from "inputs only" to generous: identical outcomes or MA_EOOM
// that publishes and leaks nothing, monotone in the limit.
void budget_sweeps() {
    std::mt19937_64 rng(32);
    const uint64_t count = 40000, vertices = 3000;
    const auto keys = random_values<uint32_t>(rng, count, vertices);
    const auto targets = random_values<uint64_t>(rng, count, vertices);
    std::vector<uint64_t> extras; // every 16 KiB page up to 2 MiB, then generous
    for (uint64_t extra = 0; extra <= (2ull << 20); extra += 16384) extras.push_back(extra);
    extras.push_back(64ull << 20);
    const auto csr_admission = budget_sweep(
        [&](ma_context* context) {
            auto rows = std::make_shared<Input>(context, raw(keys), 4);
            auto columns = std::make_shared<Input>(context, raw(targets), 8);
            return [=](ma_execution mode) {
                return csr(context, rows->view, columns->view, nullptr, csr_options(vertices, vertices, 8, 4), mode);
            };
        },
        extras);
    const auto sort_admission = budget_sweep(
        [&](ma_context* context) {
            auto rows = std::make_shared<Input>(context, raw(keys), 4);
            return [=](ma_execution mode) { return positions(context, rows->view, 12, 1, 4, mode); };
        },
        extras);
    if (settings().gpu_available)
        std::printf("budget sweeps: admitted at %llu (CPU) / %llu (GPU) bytes above the inputs for CSR, %llu / %llu "
                    "for sort positions\n",
                    static_cast<unsigned long long>(csr_admission.cpu), static_cast<unsigned long long>(csr_admission.gpu),
                    static_cast<unsigned long long>(sort_admission.cpu),
                    static_cast<unsigned long long>(sort_admission.gpu));
    // GPU scratch is strictly charged: CSR charges more than output alone, and
    // 2-pass GPU radix_order omits final_keys + uses u32 offsets (smaller than
    // CPU's 4-buffer scratch), while still charging key+position+offset scratch.
    if (settings().gpu_available) {
        CHECK(csr_admission.gpu >= csr_admission.cpu);
        CHECK(sort_admission.gpu >= 3 * count * 4);
    }
}

// Repeated forced-GPU calls: identical bytes, no native allocation once warm,
// and identical bytes again while the buffer cache churns.
void steady_states() {
    Context context;
    std::mt19937_64 rng(33);
    const uint64_t count = 100003, vertices = 7000;
    const auto keys = random_values<uint32_t>(rng, count, vertices);
    const auto targets = random_values<uint64_t>(rng, count, vertices);
    Input rows(context.handle, raw(keys), 4), columns(context.handle, raw(targets), 8);
    const auto options = csr_options(vertices, vertices, 4, 8);
    const auto build = [&](ma_execution mode) { return csr(context.handle, rows.view, columns.view, nullptr, options, mode); };
    const auto sort = [&](ma_execution mode) { return positions(context.handle, rows.view, 13, 0, 8, mode); };
    steady_state(context.handle, build);
    steady_state(context.handle, sort);
    jittered_steady_state(context.handle, build, 12, 34);
    jittered_steady_state(context.handle, sort, 12, 35);
}

void device_fills_and_tight_budget_invalid_inputs() {
    if (!settings().gpu_available) return;

    // 1. Warm GPU calls perform zero host memset bytes (device fills run via MTLBlitCommandEncoder).
    {
        Context context;
        std::mt19937_64 rng(99);
        const uint64_t count = 30000, vertices = 2000;
        const auto keys = random_values<uint32_t>(rng, count, vertices);
        const auto targets = random_values<uint32_t>(rng, count, vertices);
        const auto weights = random_values<int64_t>(rng, count, 1000);
        std::vector<uint64_t> offsets{0};
        for (uint64_t end = 8; end < count; end += 11) offsets.push_back(end);
        offsets.push_back(count);
        const std::vector<float> f32_weights(count, 0.5f);
        Input row_in(context.handle, raw(keys), 4), col_in(context.handle, raw(targets), 4);
        Input val_in(context.handle, raw(weights), 8), f32_in(context.handle, raw(f32_weights), 4);
        Input off_in(context.handle, raw(offsets), 8);
        const auto csr_opts = csr_options(vertices, vertices, 4, 4);
        const auto seg_opts = segment_options(MA_SEGMENT_SUM, MA_VALUE_INT64, 0);
        const auto f32_opts = segment_options(MA_SEGMENT_SUM, MA_VALUE_FLOAT32, 0);

        const std::vector<std::function<Outcome()>> routes = {
            [&] { return symmetrize(context.handle, row_in.view, col_in.view, &val_in.view, vertices, UINT64_MAX, 8, MA_EXECUTION_GPU); },
            [&] { return csr(context.handle, row_in.view, col_in.view, &val_in.view, csr_opts, MA_EXECUTION_GPU); },
            [&] { return reduce(context.handle, off_in.view, val_in.view, seg_opts, MA_EXECUTION_GPU); },
            [&] { return reduce(context.handle, off_in.view, f32_in.view, f32_opts, MA_EXECUTION_GPU); },
        };
        for (const auto& route : routes) {
            CHECK(route().status == MA_OK);
            const auto warm = counters(context.handle);
            CHECK(route().status == MA_OK);
            const auto after = counters(context.handle);
            CHECK(after.host_fill_bytes == warm.host_fill_bytes);
        }
    }

    // 2. Tight budgets that reject fused tile/row/block scratch still surface MA_EINVAL on invalid inputs
    // via each fused route's minimal check-only fallback.
    const uint64_t page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    {
        std::vector<uint32_t> bad_rows(20000, 0), cols(20000, 1);
        bad_rows[12345] = 5000; // >= vertices
        // Each input buffer takes 5 pages (80,004 + 64 -> 81,920 bytes = 5 pages -> 10 pages total);
        // 13 pages admits inputs + minimal check flags while rejecting fused CSR/symmetrize scratch + outputs.
        Context tight(13 * page);
        Input r_in(tight.handle, raw(bad_rows), 4), c_in(tight.handle, raw(cols), 4);
        expect(both(tight.handle, [&](ma_execution mode) {
            return symmetrize(tight.handle, r_in.view, c_in.view, nullptr, 5000, UINT64_MAX, 4, mode);
        }), MA_EINVAL, "edge endpoint is outside the vertex count");
        expect(both(tight.handle, [&](ma_execution mode) {
            return csr(tight.handle, r_in.view, c_in.view, nullptr, csr_options(5000, 5000, 4, 0), mode);
        }), MA_EINVAL, "CSR row key is outside the row count");
    }
    {
        std::vector<uint64_t> bad_offsets(10000, 0);
        for (size_t i = 0; i < bad_offsets.size(); ++i) bad_offsets[i] = i;
        bad_offsets[5000] = 4998; // decreasing offset
        std::vector<int64_t> vals(10000, 1);
        // Each input buffer takes 5 pages (10 pages total); 13 pages admits inputs + 2-word check fallback
        // while rejecting fused block_counts + starts (10+ extra pages).
        Context tight(13 * page);
        Input off_in(tight.handle, raw(bad_offsets), 8), val_in(tight.handle, raw(vals), 8);
        expect(both(tight.handle, [&](ma_execution mode) {
            return reduce(tight.handle, off_in.view, val_in.view, segment_options(MA_SEGMENT_SUM, MA_VALUE_INT64, 0), mode);
        }), MA_EINVAL, "segment offsets decrease");

        std::vector<float> f32_vals(10000, 1.0f);
        Context tight_f32(10 * page);
        Input off_f32(tight_f32.handle, raw(bad_offsets), 8), val_f32(tight_f32.handle, raw(f32_vals), 4);
        expect(both(tight_f32.handle, [&](ma_execution mode) {
            return reduce(tight_f32.handle, off_f32.view, val_f32.view, segment_options(MA_SEGMENT_SUM, MA_VALUE_FLOAT32, 0), mode);
        }), MA_EINVAL, "segment offsets decrease");
    }
    // S4b TRAP #1: k8 histogram keys with upper 32 bits non-zero must not truncate to uint32.
    {
        Context ctx;
        std::vector<uint64_t> hi_keys(4096, 5ull);
        hi_keys[2049] = (1ull << 33) | 5ull;
        Input hi_in(ctx.handle, raw(hi_keys), 8);
        expect(both(ctx.handle, [&](ma_execution mode) {
            return histogram(ctx.handle, hi_in.view, 1024, 4, mode); // TG path (bins <= 2048)
        }), MA_EINVAL, "histogram key is outside the bin count");
        expect(both(ctx.handle, [&](ma_execution mode) {
            return histogram(ctx.handle, hi_in.view, 4096, 8, mode); // global path (bins > 2048)
        }), MA_EINVAL, "histogram key is outside the bin count");
    }
    // S4b: MA_EINVAL beats MA_EOOM when speculative histogram/gather output exceeds budget.
    {
        std::vector<uint64_t> bad_keys(256, 1ull);
        bad_keys[123] = 999999ull;
        Context tight_hist(4 * page); // fits input + 1-word flag, rejects 65536*8 = 512 KiB output
        Input bad_in(tight_hist.handle, raw(bad_keys), 8);
        expect(both(tight_hist.handle, [&](ma_execution mode) {
            return histogram(tight_hist.handle, bad_in.view, 65536, 8, mode);
        }), MA_EINVAL, "histogram key is outside the bin count");

        std::vector<uint64_t> src_vals(16, 42ull);
        std::vector<uint32_t> bad_idx(16384, 0u); // 64 KiB (4 pages) input, 128 KiB (8 pages) u64 output
        bad_idx[9000] = 16u;
        Context tight_gather(8 * page); // fits inputs (5 pages) + flag (1 page), rejects 8-page output
        Input sv(tight_gather.handle, raw(src_vals), 8), bi(tight_gather.handle, raw(bad_idx), 4);
        expect(both(tight_gather.handle, [&](ma_execution mode) {
            return gather(tight_gather.handle, sv.view, bi.view, mode);
        }), MA_EINVAL, "gather index is outside the source range");
    }
}
} // namespace

int main(int argc, char** argv) {
    auto& state = settings();
    if (argc == 2 && std::strcmp(argv[1], "--metal") == 0) state.storage = MA_BUFFER_METAL;
    else if (argc != 1) return 2;
    if (state.storage == MA_BUFFER_METAL) {
        state.gpu_available = metal_available();
        CHECK(state.gpu_available);
    }
    histogram_routes();
    positions_routes();
    gather_routes();
    symmetrize_routes();
    csr_routes();
    boundary_routes();
    segment_routes();
    budget_failures();
    command_buffer_counts();
    budget_sweeps();
    steady_states();
    device_fills_and_tight_budget_invalid_inputs();
    std::printf("construction routes: %llu comparisons (%s)\n", static_cast<unsigned long long>(state.comparisons),
                state.gpu_available ? "CPU and forced GPU" : "CPU; forced GPU refused");
    return 0;
}
