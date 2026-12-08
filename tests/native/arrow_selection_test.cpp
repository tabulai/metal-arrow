#include "arrow_test_support.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

static void canonical_payloads_and_shared_dictionaries() {
    auto* ctx = context();
    // Source null slots carry nonzero payload/value bits; outputs must not.
    const uint8_t validity[] = {0x0d}; // row 1 null
    const int32_t numbers[] = {7, 0x7f7f7f7f, 9, 10};
    const uint8_t truth[] = {0x0f};
    Fixture values("i", 4, {validity, numbers}, 1);
    Fixture flags("b", 4, {validity, truth}, 1);
    const uint8_t index_validity[] = {0x3b}; // row 2 null
    const uint16_t positions[] = {1, 3, 0xffff, 0, 2, 1};
    Fixture indices("S", 6, {index_validity, positions}, 1);
    auto* number_column = import(ctx, values);
    auto* flag_column = import(ctx, flags);
    auto* index_column = import(ctx, indices);

    const auto before = memory(ctx);
    auto* taken = take(ctx, number_column, index_column);
    const auto taken_info = info(taken);
    CHECK(taken_info.length == 6 && taken_info.null_count == 3 && taken_info.offset == 0);
    CHECK(memory(ctx).owned_bytes - before.owned_bytes == taken_info.owned_capacity_bytes);
    CHECK(memory(ctx).reserved_bytes == 0);
    Export output;
    CHECK(ma_column_export(taken, &output.array, &output.schema) == MA_OK);
    CHECK(output.array.null_count == 3 && at<uint8_t>(output.array.buffers[0], 0) == 0x1a);
    const int32_t expected[] = {0, 10, 0, 7, 9, 0};
    CHECK(std::memcmp(output.array.buffers[1], expected, sizeof(expected)) == 0);

    ma_column* flagged = take(ctx, flag_column, index_column);
    Export flag_output;
    CHECK(ma_column_export(flagged, &flag_output.array, &flag_output.schema) == MA_OK);
    CHECK(at<uint8_t>(flag_output.array.buffers[0], 0) == 0x1a && at<uint8_t>(flag_output.array.buffers[1], 0) == 0x1a);

    // A retained dictionary shares input storage instead of being copied.
    const int32_t offsets[] = {0, 1, 3, 6};
    const char text[] = "abbccc";
    const int8_t codes[] = {2, 0, 1, 2};
    Fixture dictionary("u", 3, {nullptr, offsets, text});
    Fixture encoded("c", 4, {nullptr, codes});
    encoded.dictionary(dictionary);
    encoded.schema.flags |= ARROW_FLAG_DICTIONARY_ORDERED;
    auto* encoded_column = import(ctx, encoded);
    const int64_t reverse[] = {3, 2, 1, 0};
    Fixture reverse_indices("l", 4, {nullptr, reverse});
    auto* reverse_column = import(ctx, reverse_indices);
    Export source;
    CHECK(ma_column_export(encoded_column, &source.array, &source.schema) == MA_OK);
    const auto before_dictionary = memory(ctx);
    auto* decoded = take(ctx, encoded_column, reverse_column);
    const auto decoded_info = info(decoded);
    const auto added = memory(ctx).owned_bytes - before_dictionary.owned_bytes;
    CHECK(added > 0 && added < decoded_info.owned_capacity_bytes);
    CHECK(decoded_info.copied_bytes == sizeof(codes));
    Export dictionary_output;
    CHECK(ma_column_export(decoded, &dictionary_output.array, &dictionary_output.schema) == MA_OK);
    CHECK(dictionary_output.schema.flags & ARROW_FLAG_DICTIONARY_ORDERED);
    CHECK(dictionary_output.array.dictionary->buffers[2] == source.array.dictionary->buffers[2]);
    CHECK(at<int8_t>(dictionary_output.array.buffers[1], 0) == 2 && at<int8_t>(dictionary_output.array.buffers[1], 3) == 2);

    for (auto* column : {number_column, flag_column, index_column, taken, flagged, encoded_column,
                         reverse_column, decoded})
        ma_column_release(column);
    ma_context_release(ctx);
}

static void validation_preserves_outputs_and_accounting() {
    auto* ctx = context();
    auto* other = context();
    const int64_t numbers[] = {1, 2, 3};
    const double reals[] = {0.0, 1.0};
    const uint8_t truth[] = {0x05};
    Fixture values("l", 3, {nullptr, numbers});
    Fixture floating("g", 2, {nullptr, reals});
    Fixture selection("b", 3, {nullptr, truth});
    Fixture short_selection("b", 2, {nullptr, truth});
    Fixture foreign("l", 3, {nullptr, numbers});
    auto* value_column = import(ctx, values);
    auto* float_column = import(ctx, floating);
    auto* selection_column = import(ctx, selection);
    auto* short_column = import(ctx, short_selection);
    auto* foreign_column = import(other, foreign);
    auto* sentinel = reinterpret_cast<ma_column*>(uintptr_t{17});
    const auto before = memory(ctx);
    auto reject = [&](ma_status expected, ma_status actual) {
        CHECK(actual == expected && sentinel == reinterpret_cast<ma_column*>(uintptr_t{17}));
        // Read the diagnostic before memory_info replaces the latest context status.
        char message[256];
        CHECK(ma_context_error_copy(ctx, message, sizeof(message)) == MA_OK && message[0]);
        if (expected == MA_ENOTSUP) CHECK(std::strstr(message, "GPU"));
        CHECK(same_accounting(before, memory(ctx)));
    };
    // CPU storage has no GPU route; on Metal storage forced GPU rejects index 3 as the CPU does.
    reject(storage_kind == MA_BUFFER_METAL ? MA_EINVAL : MA_ENOTSUP,
           ma_column_take(ctx, value_column, value_column, MA_EXECUTION_GPU, &sentinel));
    reject(MA_EINVAL, ma_column_take(ctx, value_column, value_column, static_cast<ma_execution>(0), &sentinel));
    CHECK(ma_column_take(ctx, value_column, value_column, MA_EXECUTION_CPU, nullptr) == MA_EINVAL);
    reject(MA_EINVAL, ma_column_take(ctx, value_column, value_column, MA_EXECUTION_CPU, &sentinel)); // index 3
    reject(MA_EINVAL, ma_column_take(ctx, value_column, float_column, MA_EXECUTION_AUTO, &sentinel));
    reject(MA_EINVAL, ma_column_take(ctx, value_column, selection_column, MA_EXECUTION_CPU, &sentinel));
    reject(MA_EINVAL, ma_column_take(ctx, foreign_column, selection_column, MA_EXECUTION_CPU, &sentinel));
    reject(MA_EINVAL, ma_column_filter(ctx, value_column, value_column, MA_NULL_SELECTION_DROP,
                                       MA_EXECUTION_CPU, &sentinel));
    reject(MA_EINVAL, ma_column_filter(ctx, value_column, short_column, MA_NULL_SELECTION_DROP,
                                       MA_EXECUTION_CPU, &sentinel));
    reject(MA_EINVAL, ma_column_filter(ctx, value_column, selection_column, 5u,
                                       MA_EXECUTION_CPU, &sentinel));
    if (storage_kind == MA_BUFFER_METAL) {
        ma_column* on_gpu = nullptr;
        CHECK(ma_column_filter(ctx, value_column, selection_column, MA_NULL_SELECTION_DROP, MA_EXECUTION_GPU,
                               &on_gpu) == MA_OK);
        ma_column_release(on_gpu);
    } else {
        reject(MA_ENOTSUP, ma_column_filter(ctx, value_column, selection_column, MA_NULL_SELECTION_DROP,
                                            MA_EXECUTION_GPU, &sentinel));
    }

    ma_column* filtered = nullptr;
    CHECK(ma_column_filter(ctx, value_column, selection_column, MA_NULL_SELECTION_DROP,
                           MA_EXECUTION_AUTO, &filtered) == MA_OK);
    Export output;
    CHECK(ma_column_export(filtered, &output.array, &output.schema) == MA_OK);
    CHECK(output.array.length == 2 && at<int64_t>(output.array.buffers[1], 1) == 3);
    for (auto* column : {value_column, float_column, selection_column, short_column, filtered})
        ma_column_release(column);
    ma_column_release(foreign_column);
    ma_context_release(other);
    ma_context_release(ctx);
}

static void filter_count_validation_and_width() {
    auto* ctx = context();
    auto* other = context();
    const int32_t number = 3;
    Fixture wrong_type("i", 1, {nullptr, &number});
    auto* number_column = import(ctx, wrong_type);
    auto* invalid = chunked(ctx, number_column, {number_column});

    // Aliased chunks make 2^32 logical true bits using just one payload.
    constexpr int64_t rows = 1 << 20;
    std::vector<uint8_t> truth(rows / 8, 0xff);
    Fixture boolean("b", rows, {nullptr, truth.data()});
    auto* column = import(ctx, boolean);
    auto* mask = chunked(ctx, column, std::vector<ma_column*>(4096, column));
    auto* empty = chunked(ctx, column, {});
    const auto before = memory(ctx);
    uint64_t result = UINT64_MAX;
    CHECK(ma_chunked_filter_count(ctx, mask, static_cast<ma_execution>(0), &result) == MA_EINVAL);
    CHECK(ma_chunked_filter_count(ctx, mask, MA_EXECUTION_CPU, nullptr) == MA_EINVAL);
    CHECK(ma_chunked_filter_count(ctx, nullptr, MA_EXECUTION_CPU, &result) == MA_EINVAL);
    CHECK(ma_chunked_filter_count(other, mask, MA_EXECUTION_CPU, &result) == MA_EINVAL);
    CHECK(ma_chunked_filter_count(ctx, invalid, MA_EXECUTION_GPU, &result) == MA_EINVAL);
    CHECK(ma_chunked_filter_count(ctx, mask, MA_EXECUTION_GPU, &result) == MA_ENOTSUP);
    CHECK(result == UINT64_MAX);
    CHECK(ma_chunked_filter_count(ctx, mask, MA_EXECUTION_CPU, &result) == MA_OK && result == (uint64_t{1} << 32));
    CHECK(ma_chunked_filter_count(ctx, empty, MA_EXECUTION_AUTO, &result) == MA_OK && result == 0);
    CHECK(same_accounting(before, memory(ctx)) && memory(ctx).peak_bytes == before.peak_bytes);
    for (auto* collection : {invalid, mask, empty}) ma_chunked_release(collection);
    ma_column_release(column);
    ma_column_release(number_column);
    ma_context_release(other);
    ma_context_release(ctx);
}

static void integer_count_inputs() {
    auto* ctx = context();
    auto* other = context();
    const ma_predicate_options options{sizeof(options), MA_ARROW_ABI_VERSION, MA_COMPARE_EQ, 0, 7, {0, 0}};
    const uint8_t values[] = {7, 7, 8, 7};
    const uint8_t valid[] = {0b1101}; // row 1 holds seven in a null slot
    Fixture key_fixture("C", 4, {valid, values}, 1), mask_fixture("b", 4, {nullptr, valid});
    auto* key = import(ctx, key_fixture);
    auto* mask = import(ctx, mask_fixture);
    auto* keys = chunked(ctx, key, {key, key});
    auto* empty = chunked(ctx, key, {});
    auto* booleans = chunked(ctx, mask, {mask});
    const auto before = memory(ctx);
    uint64_t total = UINT64_MAX;
    CHECK(ma_chunked_count_where(ctx, keys, &options, MA_EXECUTION_CPU, nullptr) == MA_EINVAL);
    CHECK(ma_chunked_count_where(ctx, keys, &options, static_cast<ma_execution>(0), &total) == MA_EINVAL);
    CHECK(ma_chunked_count_where(ctx, nullptr, &options, MA_EXECUTION_CPU, &total) == MA_EINVAL);
    CHECK(ma_chunked_count_where(other, keys, &options, MA_EXECUTION_CPU, &total) == MA_EINVAL);
    CHECK(ma_chunked_count_where(ctx, booleans, &options, MA_EXECUTION_GPU, &total) == MA_ENOTSUP);
    CHECK(total == UINT64_MAX);
    CHECK(ma_chunked_count_where(ctx, keys, &options, MA_EXECUTION_CPU, &total) == MA_OK && total == 4);
    CHECK(ma_chunked_count_where(ctx, empty, &options, MA_EXECUTION_AUTO, &total) == MA_OK && total == 0);
    CHECK(same_accounting(before, memory(ctx)) && memory(ctx).peak_bytes == before.peak_bytes);
    for (auto* collection : {keys, empty, booleans}) ma_chunked_release(collection);
    ma_column_release(key);
    ma_column_release(mask);
    ma_context_release(other);
    ma_context_release(ctx);
}

static void scratch_and_offset_limits_are_checked_before_allocation() {
    auto* ctx = context();
    const int64_t numbers[] = {10, 11, 12, 13, 14, 15};
    const int32_t scattered[] = {5, 3, 1, 4, 2, 0};
    const int64_t wide[] = {5, 3, 1, 4, 2, 0};
    Fixture values("l", 6, {nullptr, numbers});
    Fixture indices("i", 6, {nullptr, scattered});
    Fixture wide_indices("l", 6, {nullptr, wide});
    auto* value_column = import(ctx, values);
    auto* index_column = import(ctx, indices);
    auto* wide_column = import(ctx, wide_indices);
    const auto before = memory(ctx);
    auto* taken = take(ctx, value_column, index_column);
    const auto after = memory(ctx);
    // Peak includes the six widened int32 picks alongside the output reservation.
    CHECK(after.peak_bytes >= before.total_bytes + info(taken).owned_capacity_bytes + 6 * sizeof(uint64_t));
    CHECK(after.reserved_bytes == 0);
    ma_column_release(taken);
    // 64-bit indices are read in place: no row scratch at all.
    const auto quiet = memory(ctx);
    taken = take(ctx, value_column, wide_column);
    CHECK(memory(ctx).peak_bytes == std::max(quiet.peak_bytes, quiet.total_bytes + info(taken).owned_capacity_bytes));
    ma_column_release(wide_column);

    std::vector<char> large(1 << 20, 'x');
    const int32_t small_offsets[] = {0, 1 << 20};
    const int64_t large_offsets[] = {0, 1 << 20};
    std::vector<int64_t> repeated(2049, 0);
    Fixture strings("u", 1, {nullptr, small_offsets, large.data()});
    Fixture large_strings("U", 1, {nullptr, large_offsets, large.data()});
    Fixture repeat("l", 2049, {nullptr, repeated.data()});
    auto* string_column = import(ctx, strings);
    auto* large_column = import(ctx, large_strings);
    auto* repeat_column = import(ctx, repeat);
    const auto before_overflow = memory(ctx);
    ma_column* output = nullptr;
    CHECK(ma_column_take(ctx, string_column, repeat_column, MA_EXECUTION_CPU, &output) == MA_EOVERFLOW && !output);
    CHECK(same_accounting(before_overflow, memory(ctx)));
    // 64-bit offsets can represent 2 GiB; this context budget cannot.
    CHECK(ma_column_take(ctx, large_column, repeat_column, MA_EXECUTION_CPU, &output) == MA_EOOM && !output);
    CHECK(same_accounting(before_overflow, memory(ctx)));
    for (auto* column : {value_column, index_column, taken, string_column, large_column, repeat_column})
        ma_column_release(column);
    ma_context_release(ctx);
}

// Index failures report the first failing row in scan order, whichever 64-row
// block holds it, before any scratch or output exists. Null index slots may
// hold any payload: 64-bit indices are read in place but never followed there.
static void index_failures_keep_row_order_and_null_slots_stay_unread() {
    auto* ctx = context();
    std::vector<int64_t> numbers(200);
    for (size_t row = 0; row < numbers.size(); ++row) numbers[row] = static_cast<int64_t>(row) * 3;
    Fixture loose("l", 200, {nullptr, numbers.data()});
    Fixture strict("l", 200, {nullptr, numbers.data()});
    strict.schema.flags = 0;
    auto* loose_column = import(ctx, loose);
    auto* strict_column = import(ctx, strict);
    auto* sentinel = reinterpret_cast<ma_column*>(uintptr_t{17});
    auto expect = [&](ma_column* values, const Fixture& indices, const char* message) {
        auto* index_column = import(ctx, const_cast<Fixture&>(indices));
        const auto before = memory(ctx);
        auto* output = sentinel;
        CHECK(ma_column_take(ctx, values, index_column, MA_EXECUTION_CPU, &output) == MA_EINVAL && output == sentinel);
        char text[256];
        CHECK(ma_context_error_copy(ctx, text, sizeof(text)) == MA_OK);
        if (std::strcmp(text, message)) {
            std::fprintf(stderr, "got '%s', expected '%s'\n", text, message);
            CHECK(false);
        }
        const auto after = memory(ctx);
        CHECK(same_accounting(before, after) && after.peak_bytes == before.peak_bytes);
        ma_column_release(index_column);
    };
    auto valid_bits = [](size_t rows, std::initializer_list<size_t> nulls) {
        std::vector<uint8_t> bits((rows + 7) / 8, 0xff);
        for (const auto row : nulls) bits[row / 8] &= static_cast<uint8_t>(~(1u << (row % 8)));
        return bits;
    };
    std::vector<int64_t> wide(128, 1);
    // Rows 70 (outside) and 100 (null into a non-nullable root) share a block.
    wide[70] = 200;
    auto bits = valid_bits(128, {100});
    expect(strict_column, Fixture("l", 128, {bits.data(), wide.data()}, -1), "take index is outside the logical values range");
    wide[70] = 1;
    wide[100] = 200;
    bits = valid_bits(128, {70});
    expect(strict_column, Fixture("l", 128, {bits.data(), wide.data()}, -1),
           "null take index would add a null to a non-nullable root field");
    // A negative index at the end of one block before a null in the next.
    wide.assign(128, 1);
    wide[63] = -1;
    bits = valid_bits(128, {64});
    expect(strict_column, Fixture("l", 128, {bits.data(), wide.data()}, -1), "take index is negative");
    // Narrow types sign-extend; unsigned ones never read as negative.
    std::vector<int8_t> small(70, 2);
    small[66] = -1;
    expect(loose_column, Fixture("c", 70, {nullptr, small.data()}), "take index is negative");
    std::vector<uint8_t> tiny(70, 2);
    tiny[5] = 255;
    expect(loose_column, Fixture("C", 70, {nullptr, tiny.data()}), "take index is outside the logical values range");
    std::vector<int16_t> shorts(130, 4);
    shorts[129] = -2;
    expect(loose_column, Fixture("s", 130, {nullptr, shorts.data()}), "take index is negative");
    std::vector<uint32_t> words(65, 0);
    words[64] = 0xffffffffu;
    expect(loose_column, Fixture("I", 65, {nullptr, words.data()}), "take index is outside the logical values range");

    // Only the second index chunk fails; the collection is checked before any output.
    std::vector<int64_t> first(64, 3), second(64, 5);
    second[40] = -7;
    Fixture head("l", 64, {nullptr, first.data()}), tail("l", 64, {nullptr, second.data()});
    auto* head_column = import(ctx, head);
    auto* tail_column = import(ctx, tail);
    auto* collection = chunked(ctx, loose_column, {loose_column});
    auto* indices = chunked(ctx, head_column, {head_column, tail_column});
    const auto before = memory(ctx);
    ma_chunked_column* chunked_output = nullptr;
    CHECK(ma_chunked_take(ctx, collection, indices, MA_EXECUTION_CPU, &chunked_output) == MA_EINVAL && !chunked_output);
    char text[256];
    CHECK(ma_context_error_copy(ctx, text, sizeof(text)) == MA_OK && std::strcmp(text, "take index is negative") == 0);
    CHECK(same_accounting(before, memory(ctx)) && memory(ctx).peak_bytes == before.peak_bytes);

    // Garbage under null index slots, read in place (64-bit) or widened.
    std::vector<int64_t> signed_garbage = {4, -1, std::numeric_limits<int64_t>::max(), 9, std::numeric_limits<int64_t>::min()};
    std::vector<uint64_t> unsigned_garbage = {4, std::numeric_limits<uint64_t>::max(), 1ull << 63, 9, 777};
    std::vector<int32_t> narrow_garbage = {4, -1, std::numeric_limits<int32_t>::max(), 9, std::numeric_limits<int32_t>::min()};
    const auto holes = valid_bits(5, {1, 2, 4});
    for (auto* garbage : {static_cast<const void*>(signed_garbage.data()), static_cast<const void*>(unsigned_garbage.data()),
                          static_cast<const void*>(narrow_garbage.data())}) {
        const char* format = garbage == signed_garbage.data() ? "l" : garbage == unsigned_garbage.data() ? "L" : "i";
        Fixture gappy(format, 5, {holes.data(), garbage}, -1);
        auto* gap_column = import(ctx, gappy);
        auto* taken = take(ctx, loose_column, gap_column);
        Export output;
        CHECK(ma_column_export(taken, &output.array, &output.schema) == MA_OK);
        CHECK(output.array.length == 5 && output.array.null_count == 3);
        CHECK(at<int64_t>(output.array.buffers[1], 0) == 12 && at<int64_t>(output.array.buffers[1], 3) == 27);
        for (const int64_t row : {1, 2, 4}) CHECK(at<int64_t>(output.array.buffers[1], row) == 0);
        ma_column_release(taken);
        ma_column_release(gap_column);
    }
    // The same over three value chunks, with enough picks to reach the
    // prefetch, which must skip null slots too.
    std::vector<int64_t> long_garbage(300);
    std::vector<uint8_t> long_holes((long_garbage.size() + 7) / 8, 0xff);
    for (size_t row = 0; row < long_garbage.size(); ++row) {
        long_garbage[row] = static_cast<int64_t>(row * 13 % 200);
        if (row % 3 == 1) {
            long_garbage[row] = row % 2 ? std::numeric_limits<int64_t>::max() : -1;
            long_holes[row / 8] &= static_cast<uint8_t>(~(1u << (row % 8)));
        }
    }
    Fixture spread("l", static_cast<int64_t>(long_garbage.size()), {long_holes.data(), long_garbage.data()}, -1);
    auto* spread_column = import(ctx, spread);
    auto* spread_indices = chunked(ctx, spread_column, {spread_column});
    std::vector<ma_column*> thirds;
    for (const auto& [start, length] : {std::pair<int64_t, int64_t>{0, 70}, {70, 60}, {130, 70}}) {
        Fixture third("l", length, {nullptr, numbers.data() + start});
        thirds.push_back(import(ctx, third));
    }
    auto* split = chunked(ctx, thirds[0], thirds);
    ma_chunked_column* spread_output = nullptr;
    CHECK(ma_chunked_take(ctx, split, spread_indices, MA_EXECUTION_CPU, &spread_output) == MA_OK);
    ma_column* spread_taken = nullptr;
    CHECK(ma_chunked_get_chunk(spread_output, 0, &spread_taken) == MA_OK);
    Export spread_export;
    CHECK(ma_column_export(spread_taken, &spread_export.array, &spread_export.schema) == MA_OK);
    CHECK(spread_export.array.null_count == 100);
    for (size_t row = 0; row < long_garbage.size(); ++row)
        CHECK(at<int64_t>(spread_export.array.buffers[1], static_cast<int64_t>(row)) ==
              (row % 3 == 1 ? 0 : static_cast<int64_t>(row * 13 % 200) * 3));
    ma_column_release(spread_taken);
    ma_chunked_release(spread_output);
    ma_chunked_release(split);
    for (auto* third : thirds) ma_column_release(third);
    ma_chunked_release(spread_indices);
    ma_column_release(spread_column);
    ma_chunked_release(indices);
    ma_chunked_release(collection);
    for (auto* column : {loose_column, strict_column, head_column, tail_column}) ma_column_release(column);
    ma_context_release(ctx);
}

// Takes over many chunks address logical rows through the chunk directory and
// per-tree chunk ids (1 byte up to 256 chunks, 2 up to 65536, a search
// beyond). Indices hit every chunk's first and last row; runs of empty chunks
// sit inside one directory bucket. Narrow negative indices must sign-extend
// even when the widened value would be in range.
static void many_chunks_and_wide_tables() {
    // Metal storage page-rounds every chunk, so 70000 chunks need over 1 GiB.
    auto* ctx = context(uint64_t{2} << 30);
    std::mt19937 random(20261021);
    for (const size_t pieces : {size_t{3}, size_t{300}, size_t{70000}}) {
        const int64_t rows = pieces == 70000 ? 70000 : 100000;
        std::vector<int64_t> numbers(static_cast<size_t>(rows));
        for (int64_t row = 0; row < rows; ++row) numbers[static_cast<size_t>(row)] = row * 7 + 1;
        std::vector<int64_t> cuts{0, rows};
        if (pieces == 70000) {
            for (int64_t row = 1; row < rows; ++row) cuts.push_back(row);
        } else {
            for (size_t cut = 1; cut < pieces; ++cut) cuts.push_back(static_cast<int64_t>(random() % static_cast<uint32_t>(rows)));
        }
        for (int run = 0; run < 3; ++run) // runs of empty chunks
            cuts.insert(cuts.end(), 20, cuts[1 + random() % (cuts.size() - 1)]);
        std::sort(cuts.begin(), cuts.end());
        Fixture whole("l", rows, {nullptr, numbers.data()});
        std::vector<ma_column*> chunks;
        for (size_t index = 0; index + 1 < cuts.size(); ++index) {
            Fixture slice("l", cuts[index + 1] - cuts[index], {nullptr, numbers.data() + cuts[index]});
            chunks.push_back(import(ctx, slice));
        }
        auto* type = import(ctx, whole);
        auto* collection = chunked(ctx, type, chunks);
        std::vector<int64_t> picks;
        for (size_t index = 0; index + 1 < cuts.size(); ++index)
            if (cuts[index + 1] > cuts[index]) picks.insert(picks.end(), {cuts[index], cuts[index + 1] - 1});
        for (int extra = 0; extra < 5000; ++extra) picks.push_back(static_cast<int64_t>(random() % static_cast<uint32_t>(rows)));
        std::shuffle(picks.begin(), picks.end(), random);
        const auto count = static_cast<int64_t>(picks.size());
        std::vector<int32_t> narrow(picks.begin(), picks.end());
        // A short take (far fewer picks than chunks: sources resolve lazily)
        // and a mid-size one (too sparse for a contiguous copy: chunk ids, or
        // a search beyond 65536 chunks).
        std::vector<int64_t> few(picks.begin(), picks.begin() + 10), mid(picks.begin(), picks.begin() + 2000);
        Fixture wide_indices("l", count, {nullptr, picks.data()});
        Fixture narrow_indices("i", count, {nullptr, narrow.data()});
        Fixture few_indices("l", 10, {nullptr, few.data()}), mid_indices("l", 2000, {nullptr, mid.data()});
        for (Fixture* indices : {&wide_indices, &narrow_indices, &few_indices, &mid_indices}) {
            const auto& expected = indices == &few_indices ? few : indices == &mid_indices ? mid : picks;
            auto* index_column = import(ctx, *indices);
            auto* index_collection = chunked(ctx, index_column, {index_column});
            ma_chunked_column* output = nullptr;
            CHECK(ma_chunked_take(ctx, collection, index_collection, MA_EXECUTION_CPU, &output) == MA_OK);
            ma_column* taken = nullptr;
            CHECK(ma_chunked_get_chunk(output, 0, &taken) == MA_OK);
            Export exported;
            CHECK(ma_column_export(taken, &exported.array, &exported.schema) == MA_OK);
            CHECK(exported.array.length == static_cast<int64_t>(expected.size()));
            for (int64_t row = 0; row < exported.array.length; ++row)
                CHECK(at<int64_t>(exported.array.buffers[1], row) == expected[static_cast<size_t>(row)] * 7 + 1);
            ma_column_release(taken);
            ma_chunked_release(output);
            ma_chunked_release(index_collection);
            ma_column_release(index_column);
        }
        ma_chunked_release(collection);
        ma_column_release(type);
        for (auto* chunk : chunks) ma_column_release(chunk);
    }
    // A widened negative index is negative even below the row count; unsigned
    // indices with their top bit set are plain high rows.
    std::vector<int64_t> many(70000);
    for (size_t row = 0; row < many.size(); ++row) many[row] = static_cast<int64_t>(row) * 7 + 1;
    Fixture values("l", 70000, {nullptr, many.data()});
    auto* value_column = import(ctx, values);
    const uint8_t high8[] = {200, 255, 128};
    const uint16_t high16[] = {40000, 65535, 32768};
    const uint32_t high32[] = {69999, 0x8000u, 65536};
    Fixture high8_indices("C", 3, {nullptr, high8}), high16_indices("S", 3, {nullptr, high16}),
        high32_indices("I", 3, {nullptr, high32});
    for (Fixture* indices : {&high8_indices, &high16_indices, &high32_indices}) {
        auto* index_column = import(ctx, *indices);
        auto* taken = take(ctx, value_column, index_column);
        Export exported;
        CHECK(ma_column_export(taken, &exported.array, &exported.schema) == MA_OK && exported.array.length == 3);
        for (int64_t row = 0; row < 3; ++row) {
            uint64_t position = 0;
            if (indices == &high8_indices) position = high8[row];
            else if (indices == &high16_indices) position = high16[row];
            else position = high32[row];
            CHECK(at<int64_t>(exported.array.buffers[1], row) == static_cast<int64_t>(position) * 7 + 1);
        }
        ma_column_release(taken);
        ma_column_release(index_column);
    }
    const int8_t small[] = {3, -1};
    const int16_t medium[] = {3, -1};
    Fixture small_indices("c", 2, {nullptr, small}), medium_indices("s", 2, {nullptr, medium});
    for (Fixture* indices : {&small_indices, &medium_indices}) {
        auto* index_column = import(ctx, *indices);
        auto* sentinel = reinterpret_cast<ma_column*>(uintptr_t{17}), *output = sentinel;
        CHECK(ma_column_take(ctx, value_column, index_column, MA_EXECUTION_CPU, &output) == MA_EINVAL && output == sentinel);
        char text[256];
        CHECK(ma_context_error_copy(ctx, text, sizeof(text)) == MA_OK && std::strcmp(text, "take index is negative") == 0);
        ma_column_release(index_column);
    }
    ma_column_release(value_column);
    ma_context_release(ctx);
}

// Scratch follows the documented form: a dense filter holds one run, a sparse
// one holds 8-byte picks, and a struct's variable-width children share one
// run list converted from the take's picks. Each call runs in a fresh context,
// so its peak is its inputs, its output and the scratch held beside it.
static void selection_scratch_follows_its_form() {
    std::vector<int64_t> numbers(4096);
    for (size_t row = 0; row < numbers.size(); ++row) numbers[row] = static_cast<int64_t>(row) * 11 + 3;
    std::vector<uint8_t> all(512, 0xff), alternate(512, 0x55);
    auto filter_scratch = [&](const std::vector<uint8_t>& bits) {
        auto* ctx = context();
        Fixture values("l", 4096, {nullptr, numbers.data()}), mask("b", 4096, {nullptr, bits.data()});
        auto* value_column = import(ctx, values);
        auto* mask_column = import(ctx, mask);
        const auto before = memory(ctx);
        ma_column* output = nullptr;
        CHECK(ma_column_filter(ctx, value_column, mask_column, MA_NULL_SELECTION_DROP, MA_EXECUTION_CPU, &output) == MA_OK);
        const auto held = memory(ctx).peak_bytes - before.total_bytes - info(output).owned_capacity_bytes;
        for (auto* column : {output, value_column, mask_column}) ma_column_release(column);
        ma_context_release(ctx);
        return held;
    };
    CHECK(filter_scratch(all) == 24);             // one run
    CHECK(filter_scratch(alternate) == 2048 * 8); // 2048 picks, where runs would need 2048 * 24
    // struct<utf8, utf8> taken by scattered int64 indices (read in place).
    std::vector<int32_t> offsets(4097);
    for (int row = 0; row <= 4096; ++row) offsets[static_cast<size_t>(row)] = row;
    std::string text(4096, 'x');
    Fixture left("u", 4096, {nullptr, offsets.data(), text.data()}), right("u", 4096, {nullptr, offsets.data(), text.data()});
    Fixture pair("+s", 4096, {nullptr});
    pair.children({&left, &right});
    std::vector<int64_t> scattered(1000);
    for (size_t row = 0; row < scattered.size(); ++row) scattered[row] = static_cast<int64_t>(row * 37 % 4096);
    Fixture indices("l", 1000, {nullptr, scattered.data()});
    auto* ctx = context();
    auto* pair_column = import(ctx, pair);
    auto* index_column = import(ctx, indices);
    const auto before = memory(ctx);
    ma_column* output = nullptr;
    CHECK(ma_column_take(ctx, pair_column, index_column, MA_EXECUTION_CPU, &output) == MA_OK);
    const auto held = memory(ctx).peak_bytes - before.total_bytes - info(output).owned_capacity_bytes;
    CHECK(held == 0); // binary gathers directly from in-place int64 picks without building Run lists
    // struct<list<int32>, list<int32>> (empty lists) still converts picks once into one shared Run list.
    std::vector<int32_t> empty_list_offsets(4097, 0);
    Fixture lchild_a("i", 0, {nullptr, nullptr}), lchild_b("i", 0, {nullptr, nullptr});
    Fixture lleft("+l", 4096, {nullptr, empty_list_offsets.data()});
    Fixture lright("+l", 4096, {nullptr, empty_list_offsets.data()});
    lleft.children({&lchild_a});
    lright.children({&lchild_b});
    Fixture lpair("+s", 4096, {nullptr});
    lpair.children({&lleft, &lright});
    Fixture lindices("l", 1000, {nullptr, scattered.data()});
    auto* lctx = context();
    auto* lpair_column = import(lctx, lpair);
    auto* lindex_column = import(lctx, lindices);
    const auto lbefore = memory(lctx);
    ma_column* loutput = nullptr;
    CHECK(ma_column_take(lctx, lpair_column, lindex_column, MA_EXECUTION_CPU, &loutput) == MA_OK);
    const auto lheld = memory(lctx).peak_bytes - lbefore.total_bytes - info(loutput).owned_capacity_bytes;
    CHECK(lheld == 1000 * 24); // one shared list of 1000 single-row runs
    for (auto* column : {loutput, lpair_column, lindex_column}) ma_column_release(column);
    ma_context_release(lctx);
    for (auto* column : {output, pair_column, index_column}) ma_column_release(column);
    ma_context_release(ctx);
    // A take over three chunks: a dense one (picks at least a quarter of the
    // rows) gathers from a contiguous copy of the values and their validity;
    // a sparse one holds 1-byte chunk ids. Either holds 1 bit per pick of
    // output validity when the values have nulls.
    std::vector<uint8_t> sevenths(512, 0xff);
    for (size_t row = 0; row < 4096; row += 7) sevenths[row / 8] &= static_cast<uint8_t>(~(1u << (row % 8)));
    std::vector<int64_t> order(4096);
    for (size_t row = 0; row < order.size(); ++row) order[row] = static_cast<int64_t>(row * 2654435761u % 4096);
    for (const bool nulls : {false, true})
        for (const int64_t picks : {int64_t{4096}, int64_t{512}}) {
            auto* fresh = context();
            std::vector<ma_column*> parts;
            for (const auto& [start, length] : {std::pair<int64_t, int64_t>{0, 1000}, {1000, 2000}, {3000, 1096}}) {
                // Whole-byte starts keep the validity slices simple.
                std::vector<uint8_t> bits(sevenths.begin() + start / 8, sevenths.end());
                Fixture part("l", length, {nulls ? bits.data() : nullptr, numbers.data() + start}, nulls ? -1 : 0);
                parts.push_back(import(fresh, part));
            }
            auto* values_collection = chunked(fresh, parts[0], parts);
            Fixture positions("l", picks, {nullptr, order.data()});
            auto* position_column = import(fresh, positions);
            auto* position_collection = chunked(fresh, position_column, {position_column});
            const auto start = memory(fresh);
            ma_chunked_column* taken = nullptr;
            CHECK(ma_chunked_take(fresh, values_collection, position_collection, MA_EXECUTION_CPU, &taken) == MA_OK);
            ma_column* first = nullptr;
            CHECK(ma_chunked_get_chunk(taken, 0, &first) == MA_OK);
            const auto scratch = memory(fresh).peak_bytes - start.total_bytes - info(first).owned_capacity_bytes;
            const uint64_t words = nulls ? static_cast<uint64_t>(picks) / 8 : 0;
            const uint64_t form = picks == 4096 ? 4096 * 8 + (nulls ? 4096 / 8 : 0) : static_cast<uint64_t>(picks);
            CHECK(scratch == form + words);
            Export exported;
            CHECK(ma_column_export(first, &exported.array, &exported.schema) == MA_OK);
            for (int64_t row = 0; row < picks; ++row) {
                const auto source = static_cast<size_t>(order[static_cast<size_t>(row)]);
                CHECK(at<int64_t>(exported.array.buffers[1], row) == (nulls && source % 7 == 0 ? 0 : numbers[source]));
            }
            ma_column_release(first);
            ma_chunked_release(taken);
            ma_chunked_release(position_collection);
            ma_column_release(position_column);
            ma_chunked_release(values_collection);
            for (auto* part : parts) ma_column_release(part);
            ma_context_release(fresh);
        }
    // The copy is built once per column: two dense index chunks share it, so
    // the peak holds one copy plus one tree's validity words. A take of exactly
    // a quarter of the rows copies; one pick fewer locates chunks instead.
    for (const auto& [first_picks, second_picks] : {std::pair<int64_t, int64_t>{2048, 2048}, {1024, 0}, {1023, 0}}) {
        auto* fresh = context();
        std::vector<ma_column*> parts;
        for (const auto& [start, length] : {std::pair<int64_t, int64_t>{0, 1000}, {1000, 2000}, {3000, 1096}}) {
            std::vector<uint8_t> bits(sevenths.begin() + start / 8, sevenths.end());
            Fixture part("l", length, {bits.data(), numbers.data() + start}, -1);
            parts.push_back(import(fresh, part));
        }
        auto* values_collection = chunked(fresh, parts[0], parts);
        Fixture head("l", first_picks, {nullptr, order.data()}), tail("l", second_picks, {nullptr, order.data() + first_picks});
        auto* head_column = import(fresh, head);
        auto* tail_column = import(fresh, tail);
        auto* index_collection = second_picks ? chunked(fresh, head_column, {head_column, tail_column})
                                              : chunked(fresh, head_column, {head_column});
        const auto start = memory(fresh);
        ma_chunked_column* taken = nullptr;
        CHECK(ma_chunked_take(fresh, values_collection, index_collection, MA_EXECUTION_CPU, &taken) == MA_OK);
        uint64_t outputs = 0;
        for (int64_t chunk = 0; chunk < (second_picks ? 2 : 1); ++chunk) {
            ma_column* output = nullptr;
            CHECK(ma_chunked_get_chunk(taken, chunk, &output) == MA_OK);
            outputs += info(output).owned_capacity_bytes;
            ma_column_release(output);
        }
        const auto scratch = memory(fresh).peak_bytes - start.total_bytes - outputs;
        const uint64_t words = static_cast<uint64_t>(first_picks) / 64 * 8 + (first_picks % 64 ? 8 : 0);
        const uint64_t form = first_picks >= 1024 ? 4096 * 8 + 4096 / 8 : static_cast<uint64_t>(first_picks);
        CHECK(scratch == form + words);
        ma_chunked_release(taken);
        ma_chunked_release(index_collection);
        for (auto* column : {head_column, tail_column}) ma_column_release(column);
        ma_chunked_release(values_collection);
        for (auto* part : parts) ma_column_release(part);
        ma_context_release(fresh);
    }
}

// Runs (dense filters and combine) write every output byte: null slots of
// fixed-width values are zero whatever their source held, Boolean value bits
// are cleared at nulls, and runs of emitted nulls are zero.
static void runs_form_payloads_are_canonical() {
    auto* ctx = context();
    std::vector<int64_t> numbers(64);
    std::vector<uint8_t> fifths(8, 0xff), thirds(8, 0xff), ones(8, 0xff), mask_valid(8, 0xff);
    for (int row = 0; row < 64; ++row) {
        numbers[static_cast<size_t>(row)] = 1000 + row; // payload stays under nulls
        if (row % 5 == 0) fifths[static_cast<size_t>(row / 8)] &= static_cast<uint8_t>(~(1u << (row % 8)));
        if (row % 3 == 0) thirds[static_cast<size_t>(row / 8)] &= static_cast<uint8_t>(~(1u << (row % 8)));
    }
    mask_valid[1] &= static_cast<uint8_t>(~(1u << 2)); // row 10: an emitted null run
    Fixture values("l", 64, {fifths.data(), numbers.data()}, -1);
    Fixture flags("b", 64, {thirds.data(), ones.data()}, -1);
    Fixture mask("b", 64, {mask_valid.data(), ones.data()}, -1);
    auto* value_column = import(ctx, values);
    auto* flag_column = import(ctx, flags);
    auto* mask_column = import(ctx, mask);
    auto bit_at = [](const void* bits, int64_t row) {
        return !bits || ((static_cast<const uint8_t*>(bits)[row / 8] >> (row % 8)) & 1u) != 0;
    };
    auto valid_row = [&](const Export& output, int64_t row) { return bit_at(output.array.buffers[0], row); };
    ma_column* filtered = nullptr;
    CHECK(ma_column_filter(ctx, value_column, mask_column, MA_NULL_SELECTION_EMIT_NULL, MA_EXECUTION_CPU, &filtered) == MA_OK);
    Export fixed;
    CHECK(ma_column_export(filtered, &fixed.array, &fixed.schema) == MA_OK && fixed.array.length == 64);
    for (int64_t row = 0; row < 64; ++row) {
        const bool valid = row != 10 && row % 5 != 0;
        CHECK(valid_row(fixed, row) == valid);
        CHECK(at<int64_t>(fixed.array.buffers[1], row) == (valid ? 1000 + row : 0));
    }
    ma_column* bits = nullptr;
    CHECK(ma_column_filter(ctx, flag_column, mask_column, MA_NULL_SELECTION_EMIT_NULL, MA_EXECUTION_CPU, &bits) == MA_OK);
    Export boolean;
    CHECK(ma_column_export(bits, &boolean.array, &boolean.schema) == MA_OK);
    for (int64_t row = 0; row < 64; ++row) {
        const bool valid = row != 10 && row % 3 != 0;
        CHECK(valid_row(boolean, row) == valid && bit_at(boolean.array.buffers[1], row) == valid);
    }
    // Combine: runs at odd chunk boundaries keep the same canonical bytes.
    std::vector<ma_column*> pieces;
    for (const auto& [start, length] : {std::pair<int64_t, int64_t>{0, 13}, {13, 30}, {43, 21}}) {
        std::vector<uint8_t> bits_at(8, 0);
        for (int64_t row = 0; row < length; ++row)
            if ((start + row) % 5) bits_at[static_cast<size_t>(row / 8)] |= static_cast<uint8_t>(1u << (row % 8));
        Fixture piece("l", length, {bits_at.data(), numbers.data() + start}, -1);
        pieces.push_back(import(ctx, piece));
    }
    auto* collection = chunked(ctx, pieces[0], pieces);
    ma_column* combined = nullptr;
    CHECK(ma_chunked_combine(ctx, collection, MA_EXECUTION_CPU, &combined) == MA_OK);
    Export joined;
    CHECK(ma_column_export(combined, &joined.array, &joined.schema) == MA_OK);
    for (int64_t row = 0; row < 64; ++row)
        CHECK(at<int64_t>(joined.array.buffers[1], row) == (row % 5 ? 1000 + row : 0) && valid_row(joined, row) == (row % 5 != 0));
    // The same for 1-, 2- and 16-byte values, each zeroed with a typed store.
    std::vector<uint8_t> bytes(64 * 16, 0xab);
    for (const auto& [format, width] : {std::pair<const char*, int64_t>{"c", 1}, {"s", 2}, {"w:16", 16}}) {
        std::vector<ma_column*> narrow_pieces;
        for (const auto& [start, length] : {std::pair<int64_t, int64_t>{0, 13}, {13, 30}, {43, 21}}) {
            std::vector<uint8_t> bits_at(8, 0);
            for (int64_t row = 0; row < length; ++row)
                if ((start + row) % 5) bits_at[static_cast<size_t>(row / 8)] |= static_cast<uint8_t>(1u << (row % 8));
            Fixture piece(format, length, {bits_at.data(), bytes.data() + start * width}, -1);
            narrow_pieces.push_back(import(ctx, piece));
        }
        auto* narrow_collection = chunked(ctx, narrow_pieces[0], narrow_pieces);
        ma_column* narrow_combined = nullptr;
        CHECK(ma_chunked_combine(ctx, narrow_collection, MA_EXECUTION_CPU, &narrow_combined) == MA_OK);
        Export narrow_joined;
        CHECK(ma_column_export(narrow_combined, &narrow_joined.array, &narrow_joined.schema) == MA_OK);
        const auto* payload = static_cast<const uint8_t*>(narrow_joined.array.buffers[1]);
        for (int64_t byte = 0; byte < 64 * width; ++byte)
            CHECK(payload[byte] == ((byte / width) % 5 ? 0xab : 0));
        ma_column_release(narrow_combined);
        ma_chunked_release(narrow_collection);
        for (auto* piece : narrow_pieces) ma_column_release(piece);
    }
    for (auto* column : {filtered, bits, combined, value_column, flag_column, mask_column}) ma_column_release(column);
    for (auto* piece : pieces) ma_column_release(piece);
    ma_chunked_release(collection);
    ma_context_release(ctx);
}

static void chunked_dictionaries_require_identity_or_explicit_unification() {
    auto* ctx = context();
    const int32_t offsets[] = {0, 1, 2};
    const char shared_text[] = "ab", other_text[] = "zy";
    const int8_t codes[] = {0, 1};
    Fixture first_dictionary("u", 2, {nullptr, offsets, shared_text});
    Fixture second_dictionary("u", 2, {nullptr, offsets, shared_text});
    Fixture third_dictionary("u", 2, {nullptr, offsets, other_text});
    Fixture first("c", 2, {nullptr, codes}), second("c", 2, {nullptr, codes}), third("c", 2, {nullptr, codes});
    first.dictionary(first_dictionary);
    second.dictionary(second_dictionary);
    third.dictionary(third_dictionary);
    ma_column* chunks[] = {import(ctx, first), import(ctx, second), import(ctx, third)};
    auto* values = chunked(ctx, chunks[0], {chunks[0], chunks[1], chunks[2]});

    const int64_t identical_rows[] = {3, 0, 2}, mixed_rows[] = {1, 4}, local_rows[] = {5, 4};
    Fixture identical("l", 3, {nullptr, identical_rows}), mixed("l", 2, {nullptr, mixed_rows});
    Fixture local("l", 2, {nullptr, local_rows});
    ma_column* index_columns[] = {import(ctx, identical), import(ctx, mixed), import(ctx, local)};
    auto* identical_indices = chunked(ctx, index_columns[0], {index_columns[0]});
    auto* mixed_indices = chunked(ctx, index_columns[0], {index_columns[1]});
    auto* local_indices = chunked(ctx, index_columns[0], {index_columns[2], index_columns[0]});

    ma_chunked_column* output = nullptr;
    CHECK(ma_chunked_take(ctx, values, identical_indices, MA_EXECUTION_CPU, &output) == MA_OK);
    ma_column* chunk = nullptr;
    CHECK(ma_chunked_get_chunk(output, 0, &chunk) == MA_OK);
    Export taken, source;
    CHECK(ma_column_export(chunk, &taken.array, &taken.schema) == MA_OK);
    CHECK(ma_column_export(chunks[1], &source.array, &source.schema) == MA_OK);
    CHECK(taken.array.length == 3 && taken.array.dictionary->buffers[2] == source.array.dictionary->buffers[2]);
    ma_column_release(chunk);
    ma_chunked_release(output);

    const auto before = memory(ctx);
    output = reinterpret_cast<ma_chunked_column*>(uintptr_t{17});
    CHECK(ma_chunked_take(ctx, values, mixed_indices, MA_EXECUTION_CPU, &output) == MA_ENOTSUP);
    CHECK(output == reinterpret_cast<ma_chunked_column*>(uintptr_t{17}) && same_accounting(before, memory(ctx)));
    // Output chunk 0 draws only on value chunk 2; output chunk 1 draws on the
    // byte-identical dictionaries of chunks 1 and 0.
    CHECK(ma_chunked_take(ctx, values, local_indices, MA_EXECUTION_CPU, &output) == MA_OK);
    ma_chunked_info details{};
    details.struct_size = sizeof(details);
    details.abi_version = MA_ARROW_ABI_VERSION;
    CHECK(ma_chunked_get_info(output, &details) == MA_OK && details.num_chunks == 2 && details.length == 5);
    ma_chunked_release(output);

    // Without any value chunk, null indices still need a canonical dictionary.
    auto* empty_values = chunked(ctx, chunks[0], {});
    const uint8_t no_rows_valid[] = {0};
    const int64_t ignored[] = {99, 99};
    Fixture null_rows("l", 2, {no_rows_valid, ignored}, 2);
    auto* null_column = import(ctx, null_rows);
    auto* null_indices = chunked(ctx, null_column, {null_column});
    CHECK(ma_chunked_take(ctx, empty_values, null_indices, MA_EXECUTION_CPU, &output) == MA_OK);
    CHECK(ma_chunked_get_chunk(output, 0, &chunk) == MA_OK);
    Export empty;
    CHECK(ma_column_export(chunk, &empty.array, &empty.schema) == MA_OK);
    CHECK(empty.array.null_count == 2 && empty.array.dictionary->length == 0);
    CHECK(empty.array.dictionary->buffers[1] && at<int32_t>(empty.array.dictionary->buffers[1], 0) == 0);
    ma_column_release(chunk);
    ma_chunked_release(output);

    for (auto* collection : {values, identical_indices, mixed_indices, local_indices, empty_values, null_indices})
        ma_chunked_release(collection);
    for (auto* column : chunks) ma_column_release(column);
    for (auto* column : index_columns) ma_column_release(column);
    ma_column_release(null_column);
    ma_context_release(ctx);
}

static void concurrent_selection_outlives_inputs() {
    auto* ctx = context();
    std::vector<int32_t> offsets{0}, numbers;
    std::string text;
    for (int row = 0; row < 512; ++row) {
        text += std::to_string(row);
        offsets.push_back(static_cast<int32_t>(text.size()));
        numbers.push_back(row);
    }
    std::vector<uint8_t> chosen(64);
    for (int row = 0; row < 512; ++row) if (row % 3 == 0) chosen[row / 8] |= static_cast<uint8_t>(1u << (row % 8));
    Fixture integers("i", 512, {nullptr, numbers.data()});
    Fixture strings("u", 512, {nullptr, offsets.data(), text.data()});
    Fixture root("+s", 512, {nullptr});
    root.children({&integers, &strings});
    Fixture selection("b", 512, {nullptr, chosen.data()});
    auto* values = import(ctx, root);
    auto* mask = import(ctx, selection);
    std::vector<ma_column*> outputs(8);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    for (size_t worker = 0; worker < outputs.size(); ++worker) {
        workers.emplace_back([&, worker] {
            for (int round = 0; round < 25; ++round) {
                ma_column* result = nullptr;
                if (ma_column_filter(ctx, values, mask, MA_NULL_SELECTION_DROP, MA_EXECUTION_CPU, &result) != MA_OK) {
                    ++failures;
                    return;
                }
                if (outputs[worker]) ma_column_release(outputs[worker]);
                outputs[worker] = result;
            }
        });
    }
    for (auto& thread : workers) thread.join();
    CHECK(failures == 0);
    std::vector<Export> exports(outputs.size());
    for (size_t index = 0; index < outputs.size(); ++index) {
        CHECK(ma_column_export(outputs[index], &exports[index].array, &exports[index].schema) == MA_OK);
        ma_column_release(outputs[index]);
    }
    ma_column_release(values);
    ma_column_release(mask);
    ma_context_release(ctx);
    for (const auto& output : exports) {
        CHECK(output.array.length == 171 && output.array.n_children == 2);
        const auto* string_child = output.array.children[1];
        CHECK(at<int32_t>(output.array.children[0]->buffers[1], 170) == 510);
        const auto begin = at<int32_t>(string_child->buffers[1], 170);
        CHECK(at<int32_t>(string_child->buffers[1], 171) - begin == 3);
        CHECK(std::memcmp(static_cast<const char*>(string_child->buffers[2]) + begin, "510", 3) == 0);
    }
}

// Randomized list<struct<int32, utf8>> against an independent reference model.
// Sources deliberately include sliced parents, null structs with defined child
// values and null list rows that keep nonempty segments; sanitizer builds then
// cover every gather path on shapes PyArrow builders do not produce.
using Item = std::optional<std::pair<std::optional<int32_t>, std::optional<std::string>>>;
using Row = std::optional<std::vector<Item>>;
static void put_bit(std::vector<uint8_t>& bits, int64_t index, bool value) {
    if (bits.size() <= static_cast<size_t>(index / 8)) bits.resize(static_cast<size_t>(index / 8) + 1);
    if (value) bits[static_cast<size_t>(index / 8)] |= static_cast<uint8_t>(1u << (index % 8));
}
static bool get_bit(const void* bits, int64_t index) {
    return !bits || ((static_cast<const uint8_t*>(bits)[index / 8] >> (index % 8)) & 1u);
}
struct NestedSource {
    // String offsets start after a placeholder byte: data is never NULL, and
    // the importer must rebase a nonzero first offset.
    std::vector<int32_t> list_offsets{0}, ints, string_offsets{1};
    std::vector<uint8_t> list_valid, struct_valid, int_valid, string_valid;
    std::string text = "-";
    std::vector<Row> rows;
    int64_t items = 0;
    NestedSource(std::mt19937& random, int64_t count) {
        auto chance = [&](int percent) { return static_cast<int>(random() % 100) < percent; };
        for (int64_t row = 0; row < count; ++row) {
            const bool valid = !chance(20);
            const int width = static_cast<int>(random() % 4);
            std::vector<Item> logical;
            if (valid || chance(50)) {
                for (int item = 0; item < width; ++item) {
                    const bool present = !chance(15), number = !chance(20), word = !chance(20);
                    const auto value = static_cast<int32_t>(random() % 2001) - 1000;
                    const std::string label(random() % 5, static_cast<char>('a' + random() % 26));
                    put_bit(struct_valid, items, present);
                    put_bit(int_valid, items, number);
                    put_bit(string_valid, items, word);
                    ints.push_back(value);
                    text += label;
                    string_offsets.push_back(static_cast<int32_t>(text.size()));
                    logical.push_back(present ? Item{{number ? std::optional<int32_t>(value) : std::nullopt,
                                                      word ? std::optional<std::string>(label) : std::nullopt}}
                                              : Item{});
                    ++items;
                }
            }
            put_bit(list_valid, row, valid);
            list_offsets.push_back(static_cast<int32_t>(items));
            rows.push_back(valid ? Row{std::move(logical)} : Row{});
        }
        for (auto* bits : {&list_valid, &struct_valid, &int_valid, &string_valid}) put_bit(*bits, std::max<int64_t>(count, items), false);
        ints.push_back(0);
    }
};
struct NestedFixture {
    Fixture integers, strings, items, list;
    NestedFixture(NestedSource& source, int64_t offset, int64_t length)
        : integers("i", source.items, {source.int_valid.data(), source.ints.data()}, -1),
          strings("u", source.items, {source.string_valid.data(), source.string_offsets.data(), source.text.data()}, -1),
          items("+s", source.items, {source.struct_valid.data()}, -1),
          list("+l", length, {source.list_valid.data(), source.list_offsets.data()}, -1) {
        items.children({&integers, &strings});
        list.children({&items});
        list.array.offset = offset;
    }
};
static std::vector<Row> decode(const ArrowArray& list) {
    CHECK(list.offset == 0 && list.n_children == 1);
    const auto& items = *list.children[0];
    const auto& integers = *items.children[0];
    const auto& strings = *items.children[1];
    const auto* offsets = static_cast<const int32_t*>(list.buffers[1]);
    const auto* string_offsets = static_cast<const int32_t*>(strings.buffers[1]);
    std::vector<Row> result;
    int64_t nulls = 0;
    for (int64_t row = 0; row < list.length; ++row) {
        if (!get_bit(list.buffers[0], row)) {
            CHECK(offsets[row] == offsets[row + 1]); // canonical empty null segment
            result.emplace_back();
            ++nulls;
            continue;
        }
        std::vector<Item> logical;
        for (int32_t item = offsets[row]; item < offsets[row + 1]; ++item) {
            std::optional<int32_t> number;
            std::optional<std::string> word;
            const int32_t value = at<int32_t>(integers.buffers[1], item);
            if (get_bit(integers.buffers[0], item)) number = value;
            else CHECK(value == 0); // zero payload in an output null slot
            const auto begin = string_offsets[item], end = string_offsets[item + 1];
            if (!get_bit(strings.buffers[0], item)) CHECK(begin == end);
            else if (begin == end) word = std::string();
            else word = std::string(static_cast<const char*>(strings.buffers[2]) + begin, static_cast<size_t>(end - begin));
            logical.push_back(get_bit(items.buffers[0], item) ? Item{{number, word}} : Item{});
        }
        result.emplace_back(std::move(logical));
    }
    CHECK(list.null_count == nulls);
    return result;
}
static std::vector<Row> exported_rows(ma_column* column) {
    Export output;
    CHECK(ma_column_export(column, &output.array, &output.schema) == MA_OK);
    return decode(output.array);
}

static void randomized_nested_against_reference() {
    std::mt19937 random(20261020);
    auto* ctx = context(256 << 20);
    for (int round = 0; round < 300; ++round) {
        const int64_t offset = random() % 4, length = random() % 41;
        NestedSource source(random, offset + length);
        const std::vector<Row> rows(source.rows.begin() + offset, source.rows.end());
        auto whole = std::make_unique<NestedFixture>(source, offset, length);
        auto* values = import(ctx, whole->list);

        std::vector<int32_t> positions;
        std::vector<uint8_t> position_valid;
        std::vector<Row> taken;
        const int64_t count = length ? random() % 61 : random() % 3;
        for (int64_t row = 0; row < count; ++row) {
            const bool valid = length && random() % 5;
            positions.push_back(valid ? static_cast<int32_t>(random() % length) : -7);
            put_bit(position_valid, row, valid);
            taken.push_back(valid ? rows[static_cast<size_t>(positions.back())] : Row{});
        }
        put_bit(position_valid, count, false);
        positions.push_back(0);
        Fixture index_fixture("i", count, {position_valid.data(), positions.data()}, -1);
        auto* indices = import(ctx, index_fixture);
        auto* single = take(ctx, values, indices);
        CHECK(exported_rows(single) == taken);

        std::vector<uint8_t> mask_valid, mask_values;
        for (int64_t row = 0; row < length; ++row) {
            put_bit(mask_valid, row, random() % 4);
            put_bit(mask_values, row, random() % 2);
        }
        put_bit(mask_valid, length, false);
        put_bit(mask_values, length, false);
        Fixture mask_fixture("b", length, {mask_valid.data(), mask_values.data()}, -1);
        auto* mask = import(ctx, mask_fixture);
        for (const uint32_t mode : {0u, 1u}) {
            std::vector<Row> expected;
            for (int64_t row = 0; row < length; ++row) {
                if (!get_bit(mask_valid.data(), row)) {
                    if (mode == MA_NULL_SELECTION_EMIT_NULL) expected.emplace_back();
                } else if (get_bit(mask_values.data(), row)) expected.push_back(rows[static_cast<size_t>(row)]);
            }
            ma_column* filtered = nullptr;
            CHECK(ma_column_filter(ctx, values, mask, mode, MA_EXECUTION_CPU, &filtered) == MA_OK);
            CHECK(exported_rows(filtered) == expected);
            ma_column_release(filtered);
        }

        // The same rows as up to three chunks; take/filter must cross chunk boundaries.
        std::vector<std::unique_ptr<NestedFixture>> pieces;
        std::vector<ma_column*> chunks;
        for (int64_t start = 0; start < length || chunks.empty();) {
            const int64_t size = std::min<int64_t>(length - start, random() % (length + 1));
            pieces.push_back(std::make_unique<NestedFixture>(source, offset + start, size));
            chunks.push_back(import(ctx, pieces.back()->list));
            start += size;
            if (chunks.size() == 3 && start < length) {
                pieces.push_back(std::make_unique<NestedFixture>(source, offset + start, length - start));
                chunks.push_back(import(ctx, pieces.back()->list));
                break;
            }
        }
        auto* collection = chunked(ctx, chunks[0], chunks);
        auto* index_collection = chunked(ctx, indices, {indices});
        auto* mask_collection = chunked(ctx, mask, {mask});
        ma_chunked_column* chunked_output = nullptr;
        CHECK(ma_chunked_take(ctx, collection, index_collection, MA_EXECUTION_CPU, &chunked_output) == MA_OK);
        ma_column* first = nullptr;
        CHECK(ma_chunked_get_chunk(chunked_output, 0, &first) == MA_OK);
        CHECK(exported_rows(first) == taken);
        ma_column_release(first);
        ma_chunked_release(chunked_output);
        CHECK(ma_chunked_filter(ctx, collection, mask_collection, MA_NULL_SELECTION_EMIT_NULL,
                                MA_EXECUTION_CPU, &chunked_output) == MA_OK);
        std::vector<Row> combined;
        for (size_t index = 0; index < chunks.size(); ++index) {
            ma_column* piece = nullptr;
            CHECK(ma_chunked_get_chunk(chunked_output, static_cast<int64_t>(index), &piece) == MA_OK);
            for (auto& row : exported_rows(piece)) combined.push_back(std::move(row));
            ma_column_release(piece);
        }
        std::vector<Row> expected;
        for (int64_t row = 0; row < length; ++row) {
            if (!get_bit(mask_valid.data(), row)) expected.emplace_back();
            else if (get_bit(mask_values.data(), row)) expected.push_back(rows[static_cast<size_t>(row)]);
        }
        CHECK(combined == expected);
        ma_chunked_release(chunked_output);
        for (auto* collection_handle : {collection, index_collection, mask_collection}) ma_chunked_release(collection_handle);
        for (auto* chunk : chunks) ma_column_release(chunk);
        for (auto* column : {values, indices, single, mask}) ma_column_release(column);
    }
    CHECK(memory(ctx).owned_bytes == 0 && memory(ctx).reserved_bytes == 0);
    ma_context_release(ctx);
}

static void fork_guards() {
    auto* ctx = context();
    const int32_t numbers[] = {7, 8};
    const int64_t positions[] = {1, 0};
    Fixture values("i", 2, {nullptr, numbers});
    Fixture indices("l", 2, {nullptr, positions});
    auto* value_column = import(ctx, values);
    auto* index_column = import(ctx, indices);
    const auto child = fork();
    CHECK(child >= 0);
    if (!child) {
        alarm(5);
        auto* output = reinterpret_cast<ma_column*>(uintptr_t{17});
        CHECK(ma_column_take(ctx, value_column, index_column, MA_EXECUTION_CPU, &output) == MA_ESTATE);
        storage_kind = MA_BUFFER_CPU;
        auto* fresh = context();
        CHECK(ma_column_take(fresh, value_column, index_column, MA_EXECUTION_CPU, &output) == MA_ESTATE);
        CHECK(output == reinterpret_cast<ma_column*>(uintptr_t{17}));
        ma_context_release(fresh);
        _exit(0);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    ma_column_release(value_column);
    ma_column_release(index_column);
    ma_context_release(ctx);
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--metal") == 0) storage_kind = MA_BUFFER_METAL;
    canonical_payloads_and_shared_dictionaries();
    validation_preserves_outputs_and_accounting();
    filter_count_validation_and_width();
    integer_count_inputs();
    scratch_and_offset_limits_are_checked_before_allocation();
    index_failures_keep_row_order_and_null_slots_stay_unread();
    many_chunks_and_wide_tables();
    selection_scratch_follows_its_form();
    runs_form_payloads_are_canonical();
    chunked_dictionaries_require_identity_or_explicit_unification();
    concurrent_selection_outlives_inputs();
    randomized_nested_against_reference();
    fork_guards();
    std::puts("Native Arrow take/filter payloads, dictionaries, limits, chunks, threads, randomized nesting and fork guards passed");
}
