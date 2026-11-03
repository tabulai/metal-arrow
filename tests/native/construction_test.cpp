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
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s failed line %d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

namespace {
using Bytes = std::vector<uint8_t>;
uint32_t storage = MA_BUFFER_CPU;
bool gpu_available = false;
uint64_t comparisons = 0;

struct Context {
    ma_context* handle = nullptr;
    explicit Context(uint64_t limit = 2ull << 30) {
        ma_context_options options{};
        options.struct_size = sizeof(options);
        options.abi_version = MA_RUNTIME_ABI_VERSION;
        options.storage_kind = storage;
        options.flags = MA_CONTEXT_POISON_UNWRITTEN;
        options.memory_limit_bytes = limit;
        CHECK(ma_context_create(&options, &handle) == MA_OK);
    }
    ~Context() { ma_context_release(handle); }
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
};
struct Buffer {
    ma_buffer* handle = nullptr;
    Buffer() = default;
    Buffer(Buffer&& other) noexcept : handle(std::exchange(other.handle, nullptr)) {}
    Buffer& operator=(Buffer&& other) noexcept {
        std::swap(handle, other.handle);
        return *this;
    }
    ~Buffer() { ma_buffer_release(handle); }
};
Bytes bytes(const ma_buffer* buffer) {
    const void* data = nullptr;
    uint64_t size = 0;
    CHECK(ma_buffer_data(buffer, &data, &size) == MA_OK);
    const auto* begin = static_cast<const uint8_t*>(data);
    return size ? Bytes(begin, begin + size) : Bytes{};
}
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
std::string diagnostic(ma_context* context) {
    char text[512];
    CHECK(ma_context_error_copy(context, text, sizeof(text)) == MA_OK);
    return text;
}
ma_memory_info memory(ma_context* context) {
    ma_memory_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_memory_info(context, &info) == MA_OK);
    return info;
}
uint64_t gpu_operations(ma_context* context) {
    ma_execution_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_execution_info(context, &info) == MA_OK);
    return info.gpu_operations;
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

// One route's observable result: status, diagnostic and every output's bytes.
struct Outcome {
    ma_status status = MA_OK;
    std::string message;
    std::vector<Bytes> outputs;
    std::vector<bool> present;
    uint64_t length = 0, nulls = 0;
    bool operator==(const Outcome&) const = default;
    void keep(ma_buffer* buffer) {
        present.push_back(buffer != nullptr);
        outputs.push_back(buffer ? bytes(buffer) : Bytes{});
        ma_buffer_release(buffer);
    }
    const Bytes& operator[](size_t index) const { return outputs[index]; }
};
void explain(const Outcome& cpu, const Outcome& gpu) {
    std::fprintf(stderr, "CPU %d '%s' / GPU %d '%s'\n", cpu.status, cpu.message.c_str(), gpu.status,
                 gpu.message.c_str());
    for (size_t index = 0; index < std::min(cpu.outputs.size(), gpu.outputs.size()); ++index) {
        const auto& left = cpu.outputs[index];
        const auto& right = gpu.outputs[index];
        if (left.size() != right.size()) {
            std::fprintf(stderr, "output %zu: %zu vs %zu bytes\n", index, left.size(), right.size());
            continue;
        }
        const auto difference = std::mismatch(left.begin(), left.end(), right.begin());
        if (difference.first != left.end())
            std::fprintf(stderr, "output %zu: first difference at byte %td (%u vs %u)\n", index,
                         difference.first - left.begin(), *difference.first, *difference.second);
    }
}
// The CPU route, then forced GPU: identical outcomes when the GPU is
// available, MA_ENOTSUP or the CPU's own structural failure otherwise; GPU
// counters move only for a successful GPU route; no storage leaks.
template<class Run> Outcome both(ma_context* context, Run&& run) {
    const auto baseline = memory(context);
    const uint64_t before = gpu_operations(context);
    Outcome cpu = run(MA_EXECUTION_CPU);
    if (cpu.status != MA_OK) cpu.message = diagnostic(context);
    CHECK(gpu_operations(context) == before);
    Outcome gpu = run(MA_EXECUTION_GPU);
    if (gpu.status != MA_OK) gpu.message = diagnostic(context);
    if (gpu_available) {
        if (!(gpu == cpu)) {
            explain(cpu, gpu);
            CHECK(gpu == cpu);
        }
        CHECK(gpu_operations(context) == before + (gpu.status == MA_OK));
    } else {
        CHECK(gpu.status == MA_ENOTSUP || (gpu.status == cpu.status && gpu.message == cpu.message));
    }
    const auto end = memory(context);
    CHECK(end.owned_bytes == baseline.owned_bytes && end.reserved_bytes == 0);
    CHECK(end.allocation_count == baseline.allocation_count);
    ++comparisons;
    return cpu;
}
void expect(const Outcome& outcome, ma_status status, const char* message) {
    if (outcome.status != status || outcome.message != message) {
        std::fprintf(stderr, "got %d '%s', expected %d '%s'\n", outcome.status, outcome.message.c_str(), status,
                     message);
        CHECK(false);
    }
}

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
            // Float sums: CPU only for now, against the level-by-level tree.
            std::vector<float> floats(count);
            for (auto& value : floats) value = std::ldexp(static_cast<float>(rng() % 2000) - 1000.0f,
                                                          static_cast<int>(rng() % 60) - 30);
            Input float_source(context.handle, raw(floats), 4, &bitmap, &bits);
            ma_fixed_width_result out{};
            const auto options = segment_options(MA_SEGMENT_SUM, MA_VALUE_FLOAT32, 0);
            CHECK(ma_cpu_segment_reduce(context.handle, &bounds.view, &float_source.view, &options, MA_EXECUTION_CPU,
                                        &out) == MA_OK);
            const auto sums = as<float>(bytes(out.values));
            for (uint64_t segment = 0; segment < segments; ++segment) {
                const uint64_t begin = offsets[segment], end = offsets[segment + 1];
                const bool any = std::any_of(valid.begin() + begin, valid.begin() + end, [](bool bit) { return bit; });
                const float expected = any ? tree(floats, valid, begin, end) : 0.0f;
                CHECK(std::memcmp(&sums[segment], &expected, sizeof(float)) == 0);
            }
            ma_buffer_release(out.values);
            ma_buffer_release(out.validity);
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
        // Float sums keep a subnormal result unflushed and overflow to
        // infinity; forced GPU refuses float reductions.
        const float tiny = std::numeric_limits<float>::min(), top = std::numeric_limits<float>::max();
        const std::vector<float> values{1.5f * tiny, -tiny, top, top};
        const std::vector<uint64_t> offsets{0, 2, 4};
        Input bounds(context.handle, raw(offsets), 8), source(context.handle, raw(values), 4);
        const auto options = segment_options(MA_SEGMENT_SUM, MA_VALUE_FLOAT32, 0);
        const auto cpu = reduce(context.handle, bounds.view, source.view, options, MA_EXECUTION_CPU);
        CHECK(cpu.status == MA_OK);
        const auto sums = as<float>(cpu[0]);
        CHECK(sums[0] == 0.5f * tiny && sums[0] != 0.0f && std::isinf(sums[1]) && sums[1] > 0);
        auto gpu = reduce(context.handle, bounds.view, source.view, options, MA_EXECUTION_GPU);
        CHECK(gpu.status == MA_ENOTSUP);
        if (gpu_available) CHECK(diagnostic(context.handle) == "GPU segment reductions support integer values");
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
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--metal") == 0) storage = MA_BUFFER_METAL;
    else if (argc != 1) return 2;
    if (storage == MA_BUFFER_METAL) {
        // A core without Metal refuses Metal storage; then only the CPU route runs.
        ma_context_options options{};
        options.struct_size = sizeof(options);
        options.abi_version = MA_RUNTIME_ABI_VERSION;
        options.storage_kind = MA_BUFFER_METAL;
        options.memory_limit_bytes = 1 << 20;
        ma_context* probe = nullptr;
        CHECK(ma_context_create(&options, &probe) == MA_OK);
        ma_buffer* buffer = nullptr;
        gpu_available = ma_buffer_zeros(probe, 8, &buffer) == MA_OK;
        ma_buffer_release(buffer);
        ma_context_release(probe);
        CHECK(gpu_available);
    }
    histogram_routes();
    positions_routes();
    gather_routes();
    symmetrize_routes();
    csr_routes();
    boundary_routes();
    segment_routes();
    budget_failures();
    std::printf("construction routes: %llu comparisons (%s)\n", static_cast<unsigned long long>(comparisons),
                gpu_available ? "CPU and forced GPU" : "CPU; forced GPU refused");
    return 0;
}
