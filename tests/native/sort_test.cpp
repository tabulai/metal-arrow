#include "column_data_support.hpp"

#include <algorithm>
#include <cmath>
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

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--metal") == 0) storage_kind = MA_BUFFER_METAL;
    raw_sort_pairs_and_inversion();
    column_and_chunked_sorts_against_reference();
    table_multi_key_sorts_against_reference();
    dictionary_ranks_span_chunks();
    validation_and_accounting();
    fork_guards();
    std::puts("Native stable sorts, multi-key tables, dictionary ranks, raw pairs, inversion and limits passed");
}
