#include "column_data_support.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <sys/wait.h>
#include <unistd.h>

static void column_and_chunked_sorts_against_reference() {
    auto* ctx = context(256 << 20);
    for (int round = 0; round < 160; ++round) {
        const auto type = static_cast<Type>(round % 4);
        const auto data = generate(type, draw(300));
        Buffers buffers(data);
        const Rule rule{draw(2) == 1, draw(2) == 1};
        const auto expected = reference(data.size(), {{&data, rule}});
        auto* whole = import_rows(ctx, data, buffers, 0, static_cast<int64_t>(data.size()));
        ma_column* sorted = nullptr;
        CHECK(ma_column_sort_indices(ctx, whole, rule.descending, rule.nulls_first, MA_EXECUTION_CPU, &sorted) == MA_OK);
        CHECK(indices_of(sorted) == expected);
        Chunked pieces(ctx, data, buffers);
        CHECK(ma_chunked_sort_indices(ctx, pieces.collection, rule.descending, rule.nulls_first,
                                      MA_EXECUTION_AUTO, &sorted) == MA_OK);
        CHECK(indices_of(sorted) == expected);
        ma_column_release(whole);
    }
    CHECK(memory(ctx).owned_bytes == 0 && memory(ctx).reserved_bytes == 0);
    ma_context_release(ctx);
}

static void table_multi_key_sorts_against_reference() {
    auto* ctx = context(256 << 20);
    for (int round = 0; round < 80; ++round) {
        const size_t count = draw(200);
        std::vector<Data> columns;
        for (const auto type : {Type::Int64, Type::Double, Type::Utf8, Type::Bool}) columns.push_back(generate(type, count));
        std::vector<std::unique_ptr<Buffers>> buffers;
        std::vector<std::unique_ptr<Chunked>> pieces;
        std::vector<ma_chunked_column*> collections;
        for (const auto& data : columns) {
            buffers.push_back(std::make_unique<Buffers>(data));
            pieces.push_back(std::make_unique<Chunked>(ctx, data, *buffers.back()));
            collections.push_back(pieces.back()->collection);
        }
        RootSchema schema(collections);
        ma_table* table = nullptr;
        CHECK(ma_table_create(ctx, &schema.root, collections.data(), 4, static_cast<int64_t>(count), &table) == MA_OK);
        const bool nulls_first = draw(2);
        std::vector<ma_sort_key> keys;
        std::vector<std::pair<const Data*, Rule>> rules;
        for (uint64_t key = 0, total = 1 + draw(4); key < total; ++key) {
            const auto column = static_cast<int64_t>(draw(4));
            const auto order = static_cast<uint32_t>(draw(2));
            keys.push_back({column, order, 0});
            rules.push_back({&columns[static_cast<size_t>(column)], Rule{order == 1, nulls_first}});
        }
        ma_column* sorted = nullptr;
        CHECK(ma_table_sort_indices(ctx, table, keys.data(), static_cast<int64_t>(keys.size()), nulls_first,
                                    MA_EXECUTION_CPU, &sorted) == MA_OK);
        CHECK(indices_of(sorted) == reference(count, rules));
        ma_table_release(table);
    }
    ma_context_release(ctx);
}

// Dictionary values ranked ascending with NaN above every number; -0 ties +0;
// ranks then follow the order and only nulls follow the placement.
static void dictionary_ranks_span_chunks() {
    auto* ctx = context();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double first_values[] = {nan, 1.0, 0.0, -0.0, 5.0};
    const double second_values[] = {-0.0, 2.0, nan, 1.0};
    const uint8_t first_valid[] = {0x1f}, second_valid[] = {0x0b}; // second entry 2 is null
    const int16_t first_codes[] = {0, 1, 2, 3, 4, 1, 0}, second_codes[] = {3, 2, 0, 1, 2, 0};
    const uint8_t first_rows[] = {0x7f}, second_rows[] = {0x3d}; // second row 1 null
    Fixture first_dictionary("g", 5, {first_valid, first_values}, 0);
    Fixture second_dictionary("g", 4, {second_valid, second_values}, 1);
    Fixture first("s", 7, {first_rows, first_codes}, 0), second("s", 6, {second_rows, second_codes}, 1);
    first.dictionary(first_dictionary);
    second.dictionary(second_dictionary);
    ma_column* chunks[] = {import(ctx, first), import(ctx, second)};
    auto* values = chunked(ctx, chunks[0], {chunks[0], chunks[1]});
    // Decoded rows; nullopt is null, NaN stays NaN.
    std::vector<std::optional<double>> rows;
    for (int row = 0; row < 7; ++row) rows.push_back(first_values[first_codes[row]]);
    for (int row = 0; row < 6; ++row) {
        const bool null = row == 1 || second_codes[row] == 2;
        rows.push_back(null ? std::nullopt : std::optional<double>(second_values[second_codes[row]]));
    }
    for (const bool descending : {false, true})
        for (const bool nulls_first : {false, true}) {
            std::vector<uint64_t> expected(rows.size());
            std::iota(expected.begin(), expected.end(), uint64_t{0});
            // NaN outranks every value and ties with NaN; -0 ties with +0.
            auto value_less = [](double a, double b) {
                if (std::isnan(a) || std::isnan(b)) return !std::isnan(a) && std::isnan(b);
                return a < b;
            };
            std::stable_sort(expected.begin(), expected.end(), [&](uint64_t a, uint64_t b) {
                if (rows[a].has_value() != rows[b].has_value()) return nulls_first ? !rows[a] : rows[a].has_value();
                if (!rows[a]) return false;
                return descending ? value_less(*rows[b], *rows[a]) : value_less(*rows[a], *rows[b]);
            });
            ma_column* sorted = nullptr;
            CHECK(ma_chunked_sort_indices(ctx, values, descending, nulls_first, MA_EXECUTION_CPU, &sorted) == MA_OK);
            CHECK(indices_of(sorted) == expected);
        }
    ma_chunked_release(values);
    for (auto* chunk : chunks) ma_column_release(chunk);
    ma_context_release(ctx);
}

static void raw_sort_pairs_and_inversion() {
    auto* ctx = context();
    for (const uint32_t width : {4u, 8u}) {
        for (const uint32_t bits : {1u, 9u, width * 8}) {
            const size_t count = 1 + draw(500);
            std::vector<uint64_t> keys(count);
            std::vector<uint8_t> key_bytes(count * width), payload(count * 16);
            for (size_t row = 0; row < count; ++row) {
                // A shared high byte forces a skipped digit pass when bits allow it.
                keys[row] = (bits >= 16 ? uint64_t{0xab} << (bits - 8) : 0) | (draw(uint64_t{1} << std::min(bits, 7u)));
                if (bits < 64) keys[row] &= (uint64_t{1} << bits) - 1;
                std::memcpy(key_bytes.data() + row * width, &keys[row], width);
                for (size_t byte = 0; byte < 16; ++byte) payload[row * 16 + byte] = static_cast<uint8_t>(draw(256));
            }
            ma_buffer *key_buffer = nullptr, *value_buffer = nullptr;
            CHECK(ma_buffer_copy_from_host(ctx, key_bytes.data(), key_bytes.size(), &key_buffer) == MA_OK);
            CHECK(ma_buffer_copy_from_host(ctx, payload.data(), payload.size(), &value_buffer) == MA_OK);
            ma_fixed_width_view key_view{sizeof(key_view), MA_RUNTIME_ABI_VERSION, key_buffer, nullptr, 0, 0, count, width, 0};
            ma_fixed_width_view value_view{sizeof(value_view), MA_RUNTIME_ABI_VERSION, value_buffer, nullptr, 0, 0, count, 16, 0};
            std::vector<uint64_t> expected(count);
            std::iota(expected.begin(), expected.end(), uint64_t{0});
            std::stable_sort(expected.begin(), expected.end(), [&](uint64_t a, uint64_t b) { return keys[a] < keys[b]; });
            ma_sort_pairs_result moved{}, positions{};
            CHECK(ma_cpu_sort_pairs(ctx, &key_view, &value_view, bits, MA_EXECUTION_CPU, &moved) == MA_OK);
            CHECK(ma_cpu_sort_pairs(ctx, &key_view, nullptr, bits, MA_EXECUTION_AUTO, &positions) == MA_OK);
            const void *sorted_keys, *sorted_values, *permutation;
            uint64_t size;
            CHECK(ma_buffer_data(moved.keys, &sorted_keys, &size) == MA_OK && size == count * width);
            CHECK(ma_buffer_data(moved.values, &sorted_values, &size) == MA_OK && size == count * 16);
            CHECK(ma_buffer_data(positions.values, &permutation, &size) == MA_OK && size == count * 8);
            for (size_t row = 0; row < count; ++row) {
                uint64_t key = 0;
                std::memcpy(&key, static_cast<const uint8_t*>(sorted_keys) + row * width, width);
                CHECK(key == keys[expected[row]]);
                CHECK(std::memcmp(static_cast<const uint8_t*>(sorted_values) + row * 16, payload.data() + expected[row] * 16, 16) == 0);
                CHECK(at<uint64_t>(permutation, static_cast<int64_t>(row)) == expected[row]);
            }
            // Inverting the sorting permutation gives each row's sorted position.
            ma_fixed_width_view permutation_view{sizeof(permutation_view), MA_RUNTIME_ABI_VERSION, positions.values,
                                                 nullptr, 0, 0, count, 8, 0};
            ma_buffer* inverse = nullptr;
            CHECK(ma_cpu_invert_permutation(ctx, &permutation_view, MA_EXECUTION_CPU, &inverse) == MA_OK);
            const void* inverse_data;
            CHECK(ma_buffer_data(inverse, &inverse_data, &size) == MA_OK && size == count * 8);
            for (size_t row = 0; row < count; ++row)
                CHECK(at<uint64_t>(inverse_data, static_cast<int64_t>(expected[row])) == row);
            if (bits == width * 8) {
                // The shared 0xab high byte lies above 8 bits: rejected before any reservation.
                const auto before = memory(ctx);
                ma_sort_pairs_result rejected{};
                CHECK(ma_cpu_sort_pairs(ctx, &key_view, nullptr, 8, MA_EXECUTION_CPU, &rejected) == MA_EINVAL);
                CHECK(!rejected.keys && same_accounting(before, memory(ctx)) && memory(ctx).peak_bytes == before.peak_bytes);
            }
            for (auto* buffer : {key_buffer, value_buffer, moved.keys, moved.values, positions.keys, positions.values, inverse})
                ma_buffer_release(buffer);
        }
    }
    const uint32_t repeated[] = {2, 0, 2}, outside[] = {0, 3, 1};
    for (const auto* values : {repeated, outside}) {
        ma_buffer* buffer = nullptr;
        CHECK(ma_buffer_copy_from_host(ctx, values, sizeof(repeated), &buffer) == MA_OK);
        ma_fixed_width_view view{sizeof(view), MA_RUNTIME_ABI_VERSION, buffer, nullptr, 0, 0, 3, 4, 0};
        auto* output = reinterpret_cast<ma_buffer*>(uintptr_t{17});
        const auto before = memory(ctx);
        CHECK(ma_cpu_invert_permutation(ctx, &view, MA_EXECUTION_CPU, &output) == MA_EINVAL);
        CHECK(output == reinterpret_cast<ma_buffer*>(uintptr_t{17}) && same_accounting(before, memory(ctx)));
        // Forced GPU rejects like the CPU on Metal storage; CPU storage has no GPU route.
        CHECK(ma_cpu_invert_permutation(ctx, &view, MA_EXECUTION_GPU, &output) ==
              (storage_kind == MA_BUFFER_METAL ? MA_EINVAL : MA_ENOTSUP));
        CHECK(output == reinterpret_cast<ma_buffer*>(uintptr_t{17}));
        ma_buffer_release(buffer);
    }
    CHECK(memory(ctx).owned_bytes == 0);
    ma_context_release(ctx);
}

static void validation_and_accounting() {
    auto* ctx = context();
    const int64_t numbers[] = {3, 1, 2, 0, 3};
    const uint16_t halves[] = {0x3c00, 0x4000};
    const int64_t interval[] = {1, 2, 3, 4};
    Fixture values("l", 5, {nullptr, numbers}), half("e", 2, {nullptr, halves}), span("tin", 2, {nullptr, interval});
    Fixture item("l", 5, {nullptr, numbers});
    const int32_t list_offsets[] = {0, 2, 5};
    Fixture list("+l", 2, {nullptr, list_offsets});
    list.children({&item});
    // Extension storage must not be sorted as its physical type.
    const std::string name = "ARROW:extension:name", label = "example.ext";
    std::vector<char> metadata(4 + 4 + name.size() + 4 + label.size());
    const int32_t pairs = 1, name_size = static_cast<int32_t>(name.size()), label_size = static_cast<int32_t>(label.size());
    std::memcpy(metadata.data(), &pairs, 4);
    std::memcpy(metadata.data() + 4, &name_size, 4);
    std::memcpy(metadata.data() + 8, name.data(), name.size());
    std::memcpy(metadata.data() + 8 + name.size(), &label_size, 4);
    std::memcpy(metadata.data() + 12 + name.size(), label.data(), label.size());
    Fixture extended("l", 5, {nullptr, numbers});
    extended.schema.metadata = metadata.data();
    ma_column* columns[] = {import(ctx, values), import(ctx, half), import(ctx, span), import(ctx, list), import(ctx, extended)};
    auto* sentinel = reinterpret_cast<ma_column*>(uintptr_t{17});
    const auto before = memory(ctx);
    auto reject = [&](ma_status expected, ma_status actual) {
        CHECK(actual == expected && sentinel == reinterpret_cast<ma_column*>(uintptr_t{17}));
        CHECK(same_accounting(before, memory(ctx)) && memory(ctx).peak_bytes == before.peak_bytes);
    };
    if (storage_kind != MA_BUFFER_METAL)
        reject(MA_ENOTSUP, ma_column_sort_indices(ctx, columns[0], 0, 0, MA_EXECUTION_GPU, &sentinel));
    reject(MA_EINVAL, ma_column_sort_indices(ctx, columns[0], 2, 0, MA_EXECUTION_CPU, &sentinel));
    reject(MA_EINVAL, ma_column_sort_indices(ctx, columns[0], 0, 7, MA_EXECUTION_CPU, &sentinel));
    for (int index = 1; index < 5; ++index)
        reject(MA_ENOTSUP, ma_column_sort_indices(ctx, columns[index], 0, 0, MA_EXECUTION_CPU, &sentinel));
    // A repeated 3 is found while marking a charged seen-bitmap; nothing is published.
    CHECK(ma_column_invert_permutation(ctx, columns[0], MA_EXECUTION_CPU, &sentinel) == MA_EINVAL);
    CHECK(sentinel == reinterpret_cast<ma_column*>(uintptr_t{17}) && same_accounting(before, memory(ctx)));

    auto* collection = chunked(ctx, columns[0], {columns[0]});
    RootSchema schema({collection});
    ma_table* table = nullptr;
    CHECK(ma_table_create(ctx, &schema.root, &collection, 1, 5, &table) == MA_OK);
    const auto with_table = memory(ctx);
    const ma_sort_key outside{1, 0, 0}, reserved{0, 0, 1}, backwards{0, 3, 0};
    auto* table_sentinel = reinterpret_cast<ma_column*>(uintptr_t{17});
    for (const auto* key : {&outside, &reserved, &backwards})
        CHECK(ma_table_sort_indices(ctx, table, key, 1, 0, MA_EXECUTION_CPU, &table_sentinel) == MA_EINVAL);
    CHECK(ma_table_sort_indices(ctx, table, &outside, 0, 0, MA_EXECUTION_CPU, &table_sentinel) == MA_EINVAL);
    CHECK(table_sentinel == reinterpret_cast<ma_column*>(uintptr_t{17}) && same_accounting(with_table, memory(ctx)));

    // Output and scratch: the peak holds the record arrays beside the output.
    ma_column* sorted = nullptr;
    CHECK(ma_column_sort_indices(ctx, columns[0], 1, 0, MA_EXECUTION_CPU, &sorted) == MA_OK);
    const auto after = memory(ctx);
    CHECK(after.owned_bytes - with_table.owned_bytes == info(sorted).owned_capacity_bytes);
    CHECK(after.peak_bytes > with_table.total_bytes + info(sorted).owned_capacity_bytes && after.reserved_bytes == 0);
    CHECK(indices_of(sorted) == (std::vector<uint64_t>{0, 4, 2, 1, 3}));
    if (storage_kind == MA_BUFFER_METAL) { // a real GPU route; gpu_columns_test compares it with the CPU
        ma_column* on_gpu = nullptr;
        CHECK(ma_column_sort_indices(ctx, columns[0], 1, 0, MA_EXECUTION_GPU, &on_gpu) == MA_OK);
        CHECK(indices_of(on_gpu) == (std::vector<uint64_t>{0, 4, 2, 1, 3})); // releases on_gpu
    }
    ma_table_release(table);
    ma_chunked_release(collection);
    for (auto* column : columns) ma_column_release(column);
    ma_context_release(ctx);
}

static void fork_guards() {
    auto* ctx = context();
    const int64_t numbers[] = {2, 0, 1};
    Fixture values("l", 3, {nullptr, numbers});
    auto* column = import(ctx, values);
    const auto child = fork();
    CHECK(child >= 0);
    if (!child) {
        alarm(5);
        auto* sentinel = reinterpret_cast<ma_column*>(uintptr_t{17});
        CHECK(ma_column_sort_indices(ctx, column, 0, 0, MA_EXECUTION_CPU, &sentinel) == MA_ESTATE);
        storage_kind = MA_BUFFER_CPU;
        auto* fresh = context();
        CHECK(ma_column_invert_permutation(fresh, column, MA_EXECUTION_CPU, &sentinel) == MA_ESTATE);
        CHECK(sentinel == reinterpret_cast<ma_column*>(uintptr_t{17}));
        ma_context_release(fresh);
        _exit(0);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    ma_column_release(column);
    ma_context_release(ctx);
}

static ma_execution_info exec_info(ma_context* ctx) {
    ma_execution_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_execution_info(ctx, &info) == MA_OK);
    return info;
}

static void check_gpu_matches_cpu_column(ma_context* ctx, ma_column* col, uint32_t desc, uint32_t nf,
                                         uint64_t expected_cbs = 0, const char* label = "") {
    ma_column* cpu_out = nullptr;
    ma_column* gpu_out = nullptr;
    CHECK(ma_column_sort_indices(ctx, col, desc, nf, MA_EXECUTION_CPU, &cpu_out) == MA_OK);
    const auto before = exec_info(ctx);
    CHECK(ma_column_sort_indices(ctx, col, desc, nf, MA_EXECUTION_GPU, &gpu_out) == MA_OK);
    const auto after = exec_info(ctx);
    CHECK(indices_of(gpu_out) == indices_of(cpu_out));
    if (expected_cbs != 0 && after.gpu_command_buffers - before.gpu_command_buffers != expected_cbs) {
        std::fprintf(stderr, "CBS mismatch [%s]: got %llu expected %llu (disp=%llu, desc=%u, nf=%u)\n", label,
                     static_cast<unsigned long long>(after.gpu_command_buffers - before.gpu_command_buffers),
                     static_cast<unsigned long long>(expected_cbs),
                     static_cast<unsigned long long>(after.gpu_dispatches - before.gpu_dispatches), desc, nf);
        CHECK(after.gpu_command_buffers - before.gpu_command_buffers == expected_cbs);
    }
}

// S6: 2-level 8b+8b + indirect Pass 2b MSD GPU radix sort & S5a concurrent batch1 tests.
static void msd_gpu_sort_suite() {
    if (storage_kind != MA_BUFFER_METAL) return;
    auto* ctx = context(2ull << 30);
    std::mt19937_64 rng(0x56a6d507ull);

    // 1. Uniform i32, i64, u64, f32, f64 above the 262,144 MSD admission threshold.
    {
        const size_t n = 300000;
        std::vector<int32_t> vi32(n);
        std::vector<int64_t> vi64(n);
        std::vector<uint64_t> vu64(n);
        std::vector<float> vf32(n);
        std::vector<double> vf64(n);
        for (size_t i = 0; i < n; ++i) {
            vi32[i] = static_cast<int32_t>(rng());
            vi64[i] = static_cast<int64_t>(rng());
            vu64[i] = rng();
            const uint32_t fbits = static_cast<uint32_t>(rng());
            std::memcpy(&vf32[i], &fbits, 4);
            const uint64_t dbits = rng();
            std::memcpy(&vf64[i], &dbits, 8);
            if (i % 997 == 0) {
                vf32[i] = (i % 1994 == 0) ? -0.0f : 0.0f;
                vf64[i] = (i % 1994 == 0) ? -0.0 : 0.0;
            }
            // Inject duplicate runs to verify strict equal-key stability.
            if (i > 0 && (i % 53 == 0)) {
                vi32[i] = vi32[i - 1];
                vi64[i] = vi64[i - 1];
                vu64[i] = vu64[i - 1];
                vf32[i] = vf32[i - 1];
                vf64[i] = vf64[i - 1];
            }
        }
        auto run_typed = [&](const char* fmt, const void* ptr, uint64_t cbs) {
            Fixture fx(fmt, static_cast<int64_t>(n), {nullptr, ptr});
            ma_column* col = import(ctx, fx);
            for (uint32_t desc : {0u, 1u}) check_gpu_matches_cpu_column(ctx, col, desc, 0u, cbs, fmt);
            ma_column_release(col);
        };
        run_typed("i", vi32.data(), 2u);
        run_typed("l", vi64.data(), 2u);
        run_typed("L", vu64.data(), 2u);
        run_typed("f", vf32.data(), 2u);
        run_typed("g", vf64.data(), 2u);
    }

    // 2a. f64_null10 (finite + ±0.0 + ±inf + subnormals + 10% NULLs = ~52,428 > 16,384):
    //     verifies sub_or == sub_and constant NULL sub-bucket skip (2 CBs, zero CB3!).
    {
        const size_t n = 524288;
        std::vector<double> vals(n);
        std::vector<uint8_t> valid((n + 7) / 8, 0xff);
        int64_t nulls = 0;
        for (size_t i = 0; i < n; ++i) {
            if (i % 10 == 0) {
                valid[i >> 3] &= static_cast<uint8_t>(~(1u << (i & 7)));
                vals[i] = 123.456; // garbage payload under null must be ignored
                ++nulls;
            } else if (i % 5000 == 2) {
                vals[i] = -0.0;
            } else if (i % 5000 == 3) {
                vals[i] = 0.0;
            } else if (i % 5000 == 4) {
                vals[i] = -std::numeric_limits<double>::infinity();
            } else if (i % 5000 == 5) {
                vals[i] = std::numeric_limits<double>::infinity();
            } else if (i % 5000 == 6) {
                vals[i] = std::numeric_limits<double>::denorm_min();
            } else {
                uint64_t bits = rng();
                // Avoid random NaNs (0xfff...fffe shares (0xff,0xff) with NULL 0xfff...ffff).
                if ((bits & 0x7ff0000000000000ull) == 0x7ff0000000000000ull) bits ^= 0x0010000000000000ull;
                std::memcpy(&vals[i], &bits, 8);
            }
        }
        Fixture fx("g", static_cast<int64_t>(n), {valid.data(), vals.data()}, nulls);
        ma_column* col = import(ctx, fx);
        for (uint32_t desc : {0u, 1u}) {
            for (uint32_t nf : {0u, 1u}) {
                check_gpu_matches_cpu_column(ctx, col, desc, nf, 2u, "f64_null10");
            }
        }
        ma_column_release(col);

        // 2b. Adding NaNs shares (0xff, 0xff) with NULLs (bit 0 differs) -> exact parity via CB3.
        for (size_t i = 1; i < n; i += 1000) vals[i] = std::numeric_limits<double>::quiet_NaN();
        Fixture fx_nan("g", static_cast<int64_t>(n), {valid.data(), vals.data()}, nulls);
        ma_column* col_nan = import(ctx, fx_nan);
        for (uint32_t desc : {0u, 1u}) {
            for (uint32_t nf : {0u, 1u}) {
                check_gpu_matches_cpu_column(ctx, col_nan, desc, nf, 0u, "f64_null10_nan");
            }
        }
        ma_column_release(col_nan);
    }

    // 3. Exact L1/L2 & Pass 2b boundaries: 256, 257, 1024, 1025, 3072, 3073,
    // 12288, 12289, 16384 (including 6-bit round with all 256 rows in digit 0
    // to catch any uchar gc overflow!), plus constant sub-buckets & 1-bit split.
    {
        std::vector<uint64_t> keys;
        keys.reserve(524288);
        auto make_key = [](uint64_t b1, uint64_t b2, uint64_t tail) {
            return (b1 << 56) | (b2 << 48) | (tail & 0x0000ffffffffffffull);
        };
        auto add_uniform_sub = [&](uint64_t b1, uint64_t b2, size_t cnt, bool force_256_same_top6 = false) {
            for (size_t i = 0; i < cnt; ++i) {
                uint64_t tail = rng() & 0x0000ffffffffffffull;
                if (force_256_same_top6) {
                    const uint64_t top6 = (i < 256) ? 0ull : (1ull + ((i - 256) % 63ull));
                    tail = (top6 << 42) | (tail & ((1ull << 42) - 1ull));
                } else {
                    // Spread top 6 bits evenly so Pass 2b produces all children <= 1024 (no CB3).
                    const uint64_t top6 = (i * 29ull) & 63ull;
                    tail = (top6 << 42) | (tail & ((1ull << 42) - 1ull));
                }
                if (i > 0 && (i % 37 == 0)) tail = keys.back() & 0x0000ffffffffffffull; // stability ties
                keys.push_back(make_key(b1, b2, tail));
            }
        };
        // L1 direct-to-Pass-3 buckets (src = A): 256, 257, 1024.
        for (size_t i = 0; i < 256; ++i) keys.push_back(make_key(0, i & 255, rng()));
        for (size_t i = 0; i < 257; ++i) keys.push_back(make_key(1, (i * 7) & 255, rng()));
        for (size_t i = 0; i < 1024; ++i) keys.push_back(make_key(2, (i * 13) & 255, (i % 5 == 0) ? 42ull : rng()));
        // L1 l2_small single-TG buckets: 1025 and exact 8192 boundary.
        add_uniform_sub(3, 1, 1025);
        add_uniform_sub(4, 0, 256);
        add_uniform_sub(4, 1, 257);
        add_uniform_sub(4, 2, 1024);
        add_uniform_sub(4, 3, 1025);
        add_uniform_sub(4, 4, 3072);
        for (size_t i = 0; i < 2558; ++i) keys.push_back(make_key(4, 5, 0x112233445566ull)); // const in l2_small
        // L1 l2_tiles boundary: exact 8193.
        for (size_t i = 0; i < 8193; ++i) keys.push_back(make_key(5, i & 255, rng()));
        // L1 bucket 6 (tiled Pass 2 + Pass 2b 2b/4b/6b exact boundaries, total <= 131,072).
        add_uniform_sub(6, 0, 256);
        add_uniform_sub(6, 1, 257);
        add_uniform_sub(6, 2, 1024);
        add_uniform_sub(6, 3, 1025);         // 2-bit split min
        add_uniform_sub(6, 4, 3072);         // 2-bit split max
        add_uniform_sub(6, 5, 3073);         // 4-bit split min
        add_uniform_sub(6, 6, 12288);        // 4-bit split max
        add_uniform_sub(6, 7, 12289, true);  // 6-bit split min + 256 in digit 0!
        add_uniform_sub(6, 8, 16384, true);  // 6-bit split max + 256 in digit 0!
        for (size_t i = 0; i < 20000; ++i) keys.push_back(make_key(6, 9, 0xdeadbeefcafeull)); // const > 16384
        // Pass 2b with top_bit == 0: 1-bit split into two constant 6,000-row children -> work_copy!
        for (size_t i = 0; i < 12000; ++i) keys.push_back(make_key(6, 10, (i & 1ull)));
        // Non-byte-aligned split_shift inside bucket 7 (only bits 33..0 vary).
        for (size_t i = 0; i < 14000; ++i) {
            const uint64_t top6 = (i < 256) ? 63ull : ((i - 256) % 63ull);
            const uint64_t tail = (top6 << 28) | (rng() & ((1ull << 28) - 1ull));
            keys.push_back(make_key(7, 3, tail));
        }
        // Fill remaining rows up to 524,288 across L1 buckets 8..255 so non_empty >= 32 & max_l1 <= N/4.
        size_t b = 8;
        while (keys.size() < 524288) {
            keys.push_back(make_key(b, (keys.size() * 17) & 255, rng()));
            if (++b == 256) b = 8;
        }
        Fixture fx("L", static_cast<int64_t>(keys.size()), {nullptr, keys.data()});
        ma_column* col = import(ctx, fx);
        check_gpu_matches_cpu_column(ctx, col, 0u, 0u, 2u, "boundaries");
        check_gpu_matches_cpu_column(ctx, col, 1u, 0u, 2u, "boundaries");
        ma_column_release(col);
    }

    // 4. Adversarial single-prefix skew triggering CB3 (> 16,384 non-const rows in 1 L2 bucket)
    //    AND Pass 2b abort-to-parent (> 1 child exceeding 1,024 rows).
    {
        const size_t n = 300000;
        std::vector<uint64_t> u64_keys(n);
        std::vector<uint32_t> u32_keys(n);
        for (size_t i = 0; i < n; ++i) {
            if (i < 40000) {
                // Single (b=7, d2=19) sub-bucket of 40,000 non-constant rows with duplicate ties -> CB3!
                const uint64_t low = (i % 7 == 0) ? 0x123456ull : (rng() & 0x0000ffffffffffffull);
                u64_keys[i] = (7ull << 56) | (19ull << 48) | low;
                u32_keys[i] = (7u << 24) | (19u << 16) | static_cast<uint32_t>(low & 0xffffu);
            } else if (i < 50000) {
                // 10,000 rows in (b=8, d2=20) with 2 children of 5,000 non-const rows -> Pass 2b abort-to-parent -> CB3!
                const uint64_t bit = (i & 1ull) << 47;
                u64_keys[i] = (8ull << 56) | (20ull << 48) | bit | (rng() & ((1ull << 40) - 1ull));
                u32_keys[i] = (8u << 24) | (20u << 16) | static_cast<uint32_t>((i & 1u) << 15) |
                              static_cast<uint32_t>(rng() & 0x7fffu);
            } else {
                const uint64_t b = 9ull + (i % 247ull);
                u64_keys[i] = (b << 56) | (rng() & 0x00ffffffffffffffull);
                u32_keys[i] = (static_cast<uint32_t>(b) << 24) | (static_cast<uint32_t>(rng()) & 0x00ffffffu);
            }
        }
        Fixture f64("L", static_cast<int64_t>(n), {nullptr, u64_keys.data()});
        ma_column* c64 = import(ctx, f64);
        check_gpu_matches_cpu_column(ctx, c64, 0u, 0u, 3u, "skew_u64");
        check_gpu_matches_cpu_column(ctx, c64, 1u, 0u, 3u, "skew_u64");
        ma_column_release(c64);

        Fixture f32("I", static_cast<int64_t>(n), {nullptr, u32_keys.data()});
        ma_column* c32 = import(ctx, f32);
        check_gpu_matches_cpu_column(ctx, c32, 0u, 0u, 3u, "skew_u32");
        check_gpu_matches_cpu_column(ctx, c32, 1u, 0u, 3u, "skew_u32");
        ma_column_release(c32);
    }

    // 5. Multi-key table sort exercising S5a concurrent batch1 + barrier() + multi-slice MSD stability.
    {
        const size_t n = 262144;
        std::vector<int64_t> k0(n);
        std::vector<double> k1(n);
        std::vector<int32_t> k2(n);
        std::vector<uint8_t> v1((n + 7) / 8, 0xff);
        int64_t n1 = 0;
        for (size_t i = 0; i < n; ++i) {
            // 64 distinct top bytes with repeated full keys so k1 and k2 break ties!
            const uint64_t bucket = (rng() & 63ull) * 4ull;
            k0[i] = static_cast<int64_t>((bucket << 56) | ((rng() % 4096ull) << 16) | (rng() % 16ull));
            if (i % 12 == 0) {
                v1[i >> 3] &= static_cast<uint8_t>(~(1u << (i & 7)));
                k1[i] = 0.0;
                ++n1;
            } else {
                k1[i] = static_cast<double>(static_cast<int64_t>(rng() % 200) - 100) * 0.25;
            }
            k2[i] = static_cast<int32_t>(rng());
        }
        Fixture f0("l", static_cast<int64_t>(n), {nullptr, k0.data()});
        Fixture f1("g", static_cast<int64_t>(n), {v1.data(), k1.data()}, n1);
        Fixture f2("i", static_cast<int64_t>(n), {nullptr, k2.data()});
        ma_column* cols[] = {import(ctx, f0), import(ctx, f1), import(ctx, f2)};
        ma_chunked_column* ch[] = {chunked(ctx, cols[0], {cols[0]}), chunked(ctx, cols[1], {cols[1]}),
                                   chunked(ctx, cols[2], {cols[2]})};
        RootSchema root({ch[0], ch[1], ch[2]});
        ma_table* tbl = nullptr;
        CHECK(ma_table_create(ctx, &root.root, ch, 3, static_cast<int64_t>(n), &tbl) == MA_OK);
        const ma_sort_key sk[] = {{0, MA_SORT_ASCENDING, 0}, {1, MA_SORT_DESCENDING, 0}, {2, MA_SORT_ASCENDING, 0}};
        ma_column* cpu_out = nullptr;
        ma_column* gpu_out = nullptr;
        CHECK(ma_table_sort_indices(ctx, tbl, sk, 3, MA_NULLS_AT_END, MA_EXECUTION_CPU, &cpu_out) == MA_OK);
        CHECK(ma_table_sort_indices(ctx, tbl, sk, 3, MA_NULLS_AT_END, MA_EXECUTION_GPU, &gpu_out) == MA_OK);
        CHECK(indices_of(gpu_out) == indices_of(cpu_out));
        ma_table_release(tbl);
        for (auto* c : ch) ma_chunked_release(c);
        for (auto* c : cols) ma_column_release(c);
    }

    // 6. Raw ma_cpu_sort_pairs (K=4,8; V=1,2,4,8,16 + nullptr, commit_async + CB3 skew)
    //    and ma_cpu_sort_positions (radix_order, pos_width=4,8).
    {
        const size_t n = 262144;
        std::vector<uint64_t> k64(n);
        std::vector<uint32_t> k32(n);
        for (size_t i = 0; i < n; ++i) {
            if (i < 20000) {
                k64[i] = (3ull << 56) | (11ull << 48) | (rng() & 0x0000ffffffffffffull);
                k32[i] = (3u << 24) | (11u << 16) | static_cast<uint32_t>(rng() & 0xffffu);
            } else {
                k64[i] = rng();
                k32[i] = static_cast<uint32_t>(rng());
            }
            if (i > 0 && (i % 61 == 0)) {
                k64[i] = k64[i - 1];
                k32[i] = k32[i - 1];
            }
        }
        ma_buffer* bk64 = nullptr;
        ma_buffer* bk32 = nullptr;
        CHECK(ma_buffer_copy_from_host(ctx, k64.data(), k64.size() * 8, &bk64) == MA_OK);
        CHECK(ma_buffer_copy_from_host(ctx, k32.data(), k32.size() * 4, &bk32) == MA_OK);
        std::vector<uint8_t> pay(n * 16);
        for (size_t i = 0; i < n; ++i) {
            const uint64_t lo = static_cast<uint64_t>(i);
            const uint64_t hi = ~lo;
            std::memcpy(pay.data() + i * 16, &lo, 8);
            std::memcpy(pay.data() + i * 16 + 8, &hi, 8);
        }
        for (uint32_t kw : {4u, 8u}) {
            ma_fixed_width_view kv{sizeof(kv), MA_RUNTIME_ABI_VERSION, kw == 8 ? bk64 : bk32, nullptr, 0, 0, n, kw, 0};
            for (uint32_t vw : {0u, 1u, 2u, 4u, 8u, 16u}) {
                ma_buffer* bv = nullptr;
                ma_fixed_width_view vv{};
                if (vw != 0) {
                    std::vector<uint8_t> vp(n * vw);
                    for (size_t i = 0; i < n; ++i) std::memcpy(vp.data() + i * vw, pay.data() + i * 16, vw);
                    CHECK(ma_buffer_copy_from_host(ctx, vp.data(), vp.size(), &bv) == MA_OK);
                    vv = {sizeof(vv), MA_RUNTIME_ABI_VERSION, bv, nullptr, 0, 0, n, vw, 0};
                }
                ma_sort_pairs_result cr{}, gr{};
                CHECK(ma_cpu_sort_pairs(ctx, &kv, vw ? &vv : nullptr, kw * 8, MA_EXECUTION_CPU, &cr) == MA_OK);
                CHECK(ma_cpu_sort_pairs(ctx, &kv, vw ? &vv : nullptr, kw * 8, MA_EXECUTION_GPU, &gr) == MA_OK);
                const void *ck, *gk, *cv, *gv;
                uint64_t cks, gks, cvs, gvs;
                CHECK(ma_buffer_data(cr.keys, &ck, &cks) == MA_OK && ma_buffer_data(gr.keys, &gk, &gks) == MA_OK);
                CHECK(cks == gks && std::memcmp(ck, gk, cks) == 0);
                CHECK(ma_buffer_data(cr.values, &cv, &cvs) == MA_OK && ma_buffer_data(gr.values, &gv, &gvs) == MA_OK);
                CHECK(cvs == gvs && std::memcmp(cv, gv, cvs) == 0);
                ma_buffer_release(cr.keys);
                ma_buffer_release(cr.values);
                ma_buffer_release(gr.keys);
                ma_buffer_release(gr.values);
                if (bv) ma_buffer_release(bv);
            }
            for (uint32_t pw : {4u, 8u}) {
                for (uint32_t ord : {0u, 1u}) {
                    ma_buffer *cp = nullptr, *gp = nullptr;
                    CHECK(ma_cpu_sort_positions(ctx, &kv, kw * 8, ord, pw, MA_EXECUTION_CPU, &cp) == MA_OK);
                    CHECK(ma_cpu_sort_positions(ctx, &kv, kw * 8, ord, pw, MA_EXECUTION_GPU, &gp) == MA_OK);
                    const void *cd, *gd;
                    uint64_t cs, gs;
                    CHECK(ma_buffer_data(cp, &cd, &cs) == MA_OK && ma_buffer_data(gp, &gd, &gs) == MA_OK);
                    CHECK(cs == gs && std::memcmp(cd, gd, cs) == 0);
                    ma_buffer_release(cp);
                    ma_buffer_release(gp);
                }
            }
        }
        ma_buffer_release(bk64);
        ma_buffer_release(bk32);
    }

    CHECK(memory(ctx).owned_bytes == 0 && memory(ctx).reserved_bytes == 0);
    ma_context_release(ctx);

    // 7. MA_EOOM fallback from MSD to LSD: sweep budget so fused LSD succeeds while MSD scratch OOMs.
    {
        const size_t n = 262144; // 2 MiB input i64; LSD needs ~7.5 MiB extra, MSD needs ~12.5 MiB extra
        std::vector<int64_t> data(n);
        for (size_t i = 0; i < n; ++i) data[i] = static_cast<int64_t>(rng());
        Fixture fx("l", static_cast<int64_t>(n), {nullptr, data.data()});

        auto* ref_ctx = context(256ull << 20);
        ma_column* ref_col = import(ref_ctx, fx);
        ma_column* ref_out = nullptr;
        CHECK(ma_column_sort_indices(ref_ctx, ref_col, 0u, 0u, MA_EXECUTION_CPU, &ref_out) == MA_OK);
        const auto expected = indices_of(ref_out);
        // Measure baseline MSD peak & LSD dispatch count difference (MSD has fewer dispatches than 8-pass LSD).
        const auto mb = exec_info(ref_ctx);
        ma_column* msd_out = nullptr;
        CHECK(ma_column_sort_indices(ref_ctx, ref_col, 0u, 0u, MA_EXECUTION_GPU, &msd_out) == MA_OK);
        const auto ma_after = exec_info(ref_ctx);
        const uint64_t msd_dispatches = ma_after.gpu_dispatches - mb.gpu_dispatches;
        CHECK(indices_of(msd_out) == expected);
        ma_column_release(ref_col);
        ma_context_release(ref_ctx);

        bool observed_lsd_fallback = false;
        for (uint64_t limit_mb = 9; limit_mb <= 20; ++limit_mb) {
            auto* tight = context(limit_mb << 20);
            Fixture tfx("l", static_cast<int64_t>(n), {nullptr, data.data()});
            ma_column* tcol = import(tight, tfx);
            const auto tb = exec_info(tight);
            ma_column* tout = nullptr;
            const ma_status st = ma_column_sort_indices(tight, tcol, 0u, 0u, MA_EXECUTION_GPU, &tout);
            if (st == MA_OK) {
                const auto ta = exec_info(tight);
                const uint64_t disp = ta.gpu_dispatches - tb.gpu_dispatches;
                CHECK(ta.gpu_command_buffers - tb.gpu_command_buffers == 2u);
                CHECK(indices_of(tout) == expected);
                // 8-pass LSD runs ~40 dispatches vs MSD's ~10-12 dispatches!
                if (disp > msd_dispatches + 10) observed_lsd_fallback = true;
            } else {
                CHECK(st == MA_EOOM);
            }
            ma_column_release(tcol);
            CHECK(memory(tight).owned_bytes == 0 && memory(tight).reserved_bytes == 0);
            ma_context_release(tight);
            if (observed_lsd_fallback) break;
        }
        CHECK(observed_lsd_fallback);
    }

    // 8. Low-entropy d2 (packed multi-key style: 100 uniform d_top buckets, 2 d2 values)
    //    must be rejected by msd_admitted and stay on clean 2-CB LSD without CB3 explosion.
    auto* ctx2 = context(2ull << 30);
    {
        const size_t n = 300000;
        std::vector<uint64_t> packed(n);
        for (size_t i = 0; i < n; ++i) {
            const uint64_t id5 = (i % 100ull) + 1ull;        // byte 4: 100 values
            const uint64_t id6 = (rng() % 100000ull) + 1ull; // bytes 0..2: byte 2 has only {0, 1}
            packed[i] = (id5 << 32) | id6;
        }
        Fixture fx("L", static_cast<int64_t>(n), {nullptr, packed.data()});
        ma_column* col = import(ctx2, fx);
        const auto b0 = exec_info(ctx2);
        check_gpu_matches_cpu_column(ctx2, col, 0u, 0u, 2u, "low_entropy_d2");
        const auto a0 = exec_info(ctx2);
        // 4 active digits on LSD = 1 hist + 4*5 = 21 dispatches (never ~2,000!).
        CHECK(a0.gpu_dispatches - b0.gpu_dispatches <= 30u);
        ma_column_release(col);
    }

    // 9. Correlated (d_top, d2) skew bypassing marginal histograms (32 buckets of ~18,750 rows
    //    where d2 == d_top -> huge_cnt == 32 > 16) plus small init_256 (100) and init_1k (500)
    //    buckets: exercises CB3 full-array LSD fallback with bounded dispatches and stability.
    {
        const size_t n = 600600;
        std::vector<uint64_t> corr(n);
        size_t pos = 0;
        for (size_t i = 0; i < 100; ++i) {
            const uint64_t tail = (i % 7 == 0) ? 0xabcdu : (rng() & 0x0000ffffffffffffull);
            corr[pos++] = (32ull << 56) | (32ull << 48) | tail; // init_256
        }
        for (size_t i = 0; i < 500; ++i) {
            const uint64_t tail = (i % 11 == 0) ? 0x1234u : (rng() & 0x0000ffffffffffffull);
            corr[pos++] = (33ull << 56) | (33ull << 48) | tail; // init_1k
        }
        for (; pos < n; ++pos) {
            const uint64_t b = pos & 31ull; // 32 buckets x 18,750 rows > 16,384 -> 32 work_huge tasks
            const uint64_t tail = (pos % 19 == 0) ? 0x5555u : (rng() & 0x0000ffffffffffffull);
            corr[pos] = (b << 56) | (b << 48) | tail;
        }
        Fixture fx("L", static_cast<int64_t>(n), {nullptr, corr.data()});
        ma_column* col = import(ctx2, fx);
        for (uint32_t desc : {0u, 1u}) {
            const auto b0 = exec_info(ctx2);
            check_gpu_matches_cpu_column(ctx2, col, desc, 0u, 3u, "corr_huge_full_lsd");
            const auto a0 = exec_info(ctx2);
            // Must stay bounded (~12 MSD + 1 init copy + 40 LSD <= 64), NOT 32 * 30 = 960!
            CHECK(a0.gpu_dispatches - b0.gpu_dispatches <= 64u);
        }
        ma_column_release(col);

        // Also test sort_pairs (write_final_keys=true, value_width=8) on the same correlated skew.
        ma_buffer* kbuf = nullptr;
        CHECK(ma_buffer_copy_from_host(ctx2, corr.data(), corr.size() * sizeof(uint64_t), &kbuf) == MA_OK);
        const ma_fixed_width_view kview{sizeof(ma_fixed_width_view), MA_RUNTIME_ABI_VERSION, kbuf, nullptr, 0, 0,
                                        static_cast<uint64_t>(n), sizeof(uint64_t), 0};
        ma_sort_pairs_result gres{};
        const auto pb0 = exec_info(ctx2);
        CHECK(ma_cpu_sort_pairs(ctx2, &kview, nullptr, 64, MA_EXECUTION_GPU, &gres) == MA_OK);
        const auto pa0 = exec_info(ctx2);
        CHECK(pa0.gpu_command_buffers - pb0.gpu_command_buffers == 3u);
        CHECK(pa0.gpu_dispatches - pb0.gpu_dispatches <= 64u);
        ma_sort_pairs_result cres{};
        CHECK(ma_cpu_sort_pairs(ctx2, &kview, nullptr, 64, MA_EXECUTION_CPU, &cres) == MA_OK);
        const void *ck = nullptr, *gk = nullptr, *cv = nullptr, *gv = nullptr;
        uint64_t cks = 0, gks = 0, cvs = 0, gvs = 0;
        CHECK(ma_buffer_data(cres.keys, &ck, &cks) == MA_OK && ma_buffer_data(gres.keys, &gk, &gks) == MA_OK);
        CHECK(cks == gks && std::memcmp(ck, gk, cks) == 0);
        CHECK(ma_buffer_data(cres.values, &cv, &cvs) == MA_OK && ma_buffer_data(gres.values, &gv, &gvs) == MA_OK);
        CHECK(cvs == gvs && std::memcmp(cv, gv, cvs) == 0);
        ma_buffer_release(gres.keys);
        ma_buffer_release(gres.values);
        ma_buffer_release(cres.keys);
        ma_buffer_release(cres.values);
        ma_buffer_release(kbuf);
    }

    // 10. Comprehensive CB3 full-LSD fallback matrix: k4 (uint32_t, 4 active digits),
    //     k8 odd active digits (5 and 7), value_width in {1, 2, 4, 8, 16}, radix_order
    //     (pos_width=4,8, asc/desc), all 4 L1 bucket classes (init_256, init_1k, l2_small,
    //     l2_tiles with constant sub-buckets + Pass 2b mid splits + Pass 2b abort-to-huge),
    //     and multi-slice m > 0 table sort (intermediate odd slice + final even slice).
    {
        // Build mix: init_256 (100), init_1k (500), l2_small (2048), constant l2_tiles (20000),
        // work_mid (4000), and 20 buckets of 18,000 rows where d2 == d_top -> huge_cnt >= 20 > 16,
        // plus 4 buckets of 9,000 rows that split 2x4,500 in Pass 2b (abort-to-parent -> work_huge).
        std::vector<uint64_t> mix64;
        mix64.reserve(430000);
        for (size_t i = 0; i < 100; ++i) {
            const uint64_t t = (i % 5 == 0) ? 0x1122ull : (rng() & 0x0000ffffffffffffull);
            mix64.push_back((40ull << 56) | (40ull << 48) | t); // init_256
        }
        for (size_t i = 0; i < 500; ++i) {
            const uint64_t t = (i % 9 == 0) ? 0x3344ull : (rng() & 0x0000ffffffffffffull);
            mix64.push_back((41ull << 56) | (41ull << 48) | t); // init_1k
        }
        for (size_t i = 0; i < 2048; ++i) {
            const uint64_t t = (i % 13 == 0) ? 0x5566ull : (rng() & 0x0000ffffffffffffull);
            mix64.push_back((42ull << 56) | ((42ull + (i & 3ull)) << 48) | t); // l2_small
        }
        for (size_t i = 0; i < 20000; ++i) {
            mix64.push_back((43ull << 56) | (43ull << 48) | 0x0000deadbeef1234ull); // constant l2_tiles
        }
        for (size_t i = 0; i < 4000; ++i) {
            mix64.push_back((44ull << 56) | (44ull << 48) | (rng() & 0x0000ffffffffffffull)); // work_mid
        }
        for (uint64_t b = 0; b < 20; ++b) {
            for (size_t i = 0; i < 18000; ++i) {
                const uint64_t t = (i % 17 == 0) ? 0x7788ull : (rng() & 0x0000ffffffffffffull);
                mix64.push_back((b << 56) | (b << 48) | t); // 20 work_huge (> 16,384)
            }
        }
        for (uint64_t b = 20; b < 24; ++b) {
            for (size_t i = 0; i < 9000; ++i) {
                const uint64_t bit = (i & 1ull) << 47;
                mix64.push_back((b << 56) | (b << 48) | bit | (rng() & 0x000000ffffffffffull)); // Pass 2b abort
            }
        }
        for (uint64_t b = 45; b < 56; ++b) {
            for (size_t i = 0; i < 64; ++i) {
                mix64.push_back((b << 56) | (b << 48) | (rng() & 0x0000ffffffffffffull)); // ensure ne1, ne2 >= 32
            }
        }
        const size_t mn = mix64.size();

        // Odd active digits for k8: 5 active digits (bytes 7,6,3,1,0) and 7 active digits (bytes 7,6,5,3,2,1,0).
        const uint64_t odd_masks[2] = {0xffff0000ff00ffffull, 0xffffff00ffffffffull};
        for (uint64_t mask : odd_masks) {
            std::vector<uint64_t> odd(mn);
            for (size_t i = 0; i < mn; ++i) odd[i] = mix64[i] & mask;
            Fixture fx("L", static_cast<int64_t>(mn), {nullptr, odd.data()});
            ma_column* col = import(ctx2, fx);
            for (uint32_t desc : {0u, 1u}) {
                const auto b0 = exec_info(ctx2);
                check_gpu_matches_cpu_column(ctx2, col, desc, 0u, 3u, "corr_odd_full_lsd");
                const auto a0 = exec_info(ctx2);
                CHECK(a0.gpu_dispatches - b0.gpu_dispatches <= 64u);
            }
            ma_column_release(col);

            ma_buffer* kbuf = nullptr;
            CHECK(ma_buffer_copy_from_host(ctx2, odd.data(), odd.size() * sizeof(uint64_t), &kbuf) == MA_OK);
            const ma_fixed_width_view kv{sizeof(kv), MA_RUNTIME_ABI_VERSION, kbuf, nullptr, 0, 0, mn, 8, 0};
            for (uint32_t vw : {1u, 2u, 4u, 8u, 16u}) {
                std::vector<uint8_t> vp(mn * vw);
                for (size_t i = 0; i < mn; ++i) {
                    const uint64_t lo = static_cast<uint64_t>(i);
                    const uint64_t hi = ~lo;
                    if (vw <= 8u) {
                        std::memcpy(vp.data() + i * vw, &lo, vw);
                    } else {
                        std::memcpy(vp.data() + i * vw, &lo, 8);
                        std::memcpy(vp.data() + i * vw + 8, &hi, 8);
                    }
                }
                ma_buffer* vbuf = nullptr;
                CHECK(ma_buffer_copy_from_host(ctx2, vp.data(), vp.size(), &vbuf) == MA_OK);
                const ma_fixed_width_view vv{sizeof(vv), MA_RUNTIME_ABI_VERSION, vbuf, nullptr, 0, 0, mn, vw, 0};
                ma_sort_pairs_result cr{}, gr{};
                const auto pb0 = exec_info(ctx2);
                CHECK(ma_cpu_sort_pairs(ctx2, &kv, &vv, 64, MA_EXECUTION_GPU, &gr) == MA_OK);
                const auto pa0 = exec_info(ctx2);
                CHECK(pa0.gpu_command_buffers - pb0.gpu_command_buffers == 3u);
                CHECK(pa0.gpu_dispatches - pb0.gpu_dispatches <= 64u);
                CHECK(ma_cpu_sort_pairs(ctx2, &kv, &vv, 64, MA_EXECUTION_CPU, &cr) == MA_OK);
                const void *ck = nullptr, *gk = nullptr, *cv = nullptr, *gv = nullptr;
                uint64_t cks = 0, gks = 0, cvs = 0, gvs = 0;
                CHECK(ma_buffer_data(cr.keys, &ck, &cks) == MA_OK && ma_buffer_data(gr.keys, &gk, &gks) == MA_OK);
                CHECK(cks == gks && std::memcmp(ck, gk, cks) == 0);
                CHECK(ma_buffer_data(cr.values, &cv, &cvs) == MA_OK && ma_buffer_data(gr.values, &gv, &gvs) == MA_OK);
                CHECK(cvs == gvs && std::memcmp(cv, gv, cvs) == 0);
                ma_buffer_release(cr.keys);
                ma_buffer_release(cr.values);
                ma_buffer_release(gr.keys);
                ma_buffer_release(gr.values);
                ma_buffer_release(vbuf);
            }
            for (uint32_t pw : {4u, 8u}) {
                for (uint32_t ord : {0u, 1u}) {
                    ma_buffer *cp = nullptr, *gp = nullptr;
                    const auto rb0 = exec_info(ctx2);
                    CHECK(ma_cpu_sort_positions(ctx2, &kv, 64, ord, pw, MA_EXECUTION_GPU, &gp) == MA_OK);
                    const auto ra0 = exec_info(ctx2);
                    CHECK(ra0.gpu_command_buffers - rb0.gpu_command_buffers == 3u);
                    CHECK(ra0.gpu_dispatches - rb0.gpu_dispatches <= 64u);
                    CHECK(ma_cpu_sort_positions(ctx2, &kv, 64, ord, pw, MA_EXECUTION_CPU, &cp) == MA_OK);
                    const void *cd = nullptr, *gd = nullptr;
                    uint64_t cs = 0, gs = 0;
                    CHECK(ma_buffer_data(cp, &cd, &cs) == MA_OK && ma_buffer_data(gp, &gd, &gs) == MA_OK);
                    CHECK(cs == gs && std::memcmp(cd, gd, cs) == 0);
                    ma_buffer_release(cp);
                    ma_buffer_release(gp);
                }
            }
            ma_buffer_release(kbuf);
        }

        // k4 (uint32_t, 4 active digits) full-LSD fallback on sort_indices, sort_pairs (v1/v16), radix_order.
        std::vector<uint32_t> mix32(mn);
        for (size_t i = 0; i < mn; ++i) {
            mix32[i] = static_cast<uint32_t>((mix64[i] >> 32) & 0xffff0000u) |
                       static_cast<uint32_t>(mix64[i] & 0x0000ffffu);
        }
        {
            Fixture fx32("I", static_cast<int64_t>(mn), {nullptr, mix32.data()});
            ma_column* c32 = import(ctx2, fx32);
            for (uint32_t desc : {0u, 1u}) {
                const auto b0 = exec_info(ctx2);
                check_gpu_matches_cpu_column(ctx2, c32, desc, 0u, 3u, "corr_k4_full_lsd");
                const auto a0 = exec_info(ctx2);
                CHECK(a0.gpu_dispatches - b0.gpu_dispatches <= 48u);
            }
            ma_column_release(c32);
        }

        // Multi-slice m > 0 table sort: key0 (final slice, k4) and key1 (intermediate slice m=1, odd 5-digit k8)
        // both hit CB3 full-LSD fallback, with key2 (tie-breaker u32) as slice m=0!
        {
            std::vector<uint64_t> odd5(mn);
            std::vector<uint32_t> tie(mn);
            for (size_t i = 0; i < mn; ++i) {
                odd5[i] = mix64[i] & 0xffff0000ff00ffffull;
                tie[i] = static_cast<uint32_t>(rng());
            }
            Fixture f0("I", static_cast<int64_t>(mn), {nullptr, mix32.data()});
            Fixture f1("L", static_cast<int64_t>(mn), {nullptr, odd5.data()});
            Fixture f2("I", static_cast<int64_t>(mn), {nullptr, tie.data()});
            ma_column* cols[] = {import(ctx2, f0), import(ctx2, f1), import(ctx2, f2)};
            ma_chunked_column* ch[] = {chunked(ctx2, cols[0], {cols[0]}), chunked(ctx2, cols[1], {cols[1]}),
                                       chunked(ctx2, cols[2], {cols[2]})};
            RootSchema root({ch[0], ch[1], ch[2]});
            ma_table* tbl = nullptr;
            CHECK(ma_table_create(ctx2, &root.root, ch, 3, static_cast<int64_t>(mn), &tbl) == MA_OK);
            const ma_sort_key sk[] = {{0, MA_SORT_ASCENDING, 0}, {1, MA_SORT_DESCENDING, 0}, {2, MA_SORT_ASCENDING, 0}};
            ma_column *cout_p = nullptr, *gout_p = nullptr;
            const auto mb0 = exec_info(ctx2);
            CHECK(ma_table_sort_indices(ctx2, tbl, sk, 3, MA_NULLS_AT_END, MA_EXECUTION_GPU, &gout_p) == MA_OK);
            const auto ma0 = exec_info(ctx2);
            CHECK(ma0.gpu_dispatches - mb0.gpu_dispatches <= 160u);
            CHECK(ma_table_sort_indices(ctx2, tbl, sk, 3, MA_NULLS_AT_END, MA_EXECUTION_CPU, &cout_p) == MA_OK);
            CHECK(indices_of(gout_p) == indices_of(cout_p));
            ma_table_release(tbl);
            for (auto* c : ch) ma_chunked_release(c);
            for (auto* c : cols) ma_column_release(c);
        }
    }

    // 11. Bimodal hot-bucket skew (est_weighted_l2 <= 16,384 yet 20 marginal L2 cells > 16,384):
    //     must be rejected by msd_admitted up front (2-CB LSD, <= 45 dispatches) rather than
    //     wasting an MSD pass before falling back to CB3 full-array LSD.
    {
        const size_t n = 2000000;
        std::vector<uint64_t> bim(n);
        for (size_t i = 0; i < n; ++i) {
            const uint64_t b1 = (i < 480000) ? 0ull : (1ull + (i % 255ull)); // 24% hot bucket
            const uint64_t b2 = (i % 200 < 190) ? (i % 20ull) : (20ull + (i % 12ull)); // 20 hot x 95k + 12 x 8.3k
            bim[i] = (b1 << 56) | (b2 << 48) | (rng() & 0x0000ffffffffffffull);
        }
        Fixture fx("L", static_cast<int64_t>(n), {nullptr, bim.data()});
        ma_column* col = import(ctx2, fx);
        const auto b0 = exec_info(ctx2);
        check_gpu_matches_cpu_column(ctx2, col, 0u, 0u, 2u, "bimodal_hot_bucket_lsd");
        const auto a0 = exec_info(ctx2);
        CHECK(a0.gpu_dispatches - b0.gpu_dispatches <= 45u);
        ma_column_release(col);
    }
    CHECK(memory(ctx2).owned_bytes == 0 && memory(ctx2).reserved_bytes == 0);
    ma_context_release(ctx2);
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--metal") == 0) storage_kind = MA_BUFFER_METAL;
    raw_sort_pairs_and_inversion();
    column_and_chunked_sorts_against_reference();
    table_multi_key_sorts_against_reference();
    dictionary_ranks_span_chunks();
    validation_and_accounting();
    msd_gpu_sort_suite();
    fork_guards();
    std::puts("Native stable sorts, multi-key tables, dictionary ranks, raw pairs, inversion and limits passed");
}
