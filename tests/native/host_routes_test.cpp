// Fused ingestion (ADR 0022): the host routes against plain reference loops.
//
//     ma_host_routes_test [--metal]
//
// Every route is checked on CPU storage or, with --metal, on Metal storage,
// where the rank route also sorts on the GPU. MA_TEST_POISON_UNWRITTEN=1
// poisons unwritten output bytes.
#include "ma_arrow.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <type_traits>
#include <vector>

#define CHECK(condition)                                                                    \
    do {                                                                                    \
        if (!(condition)) {                                                                 \
            std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #condition); \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

namespace {
uint32_t storage_kind = MA_BUFFER_CPU;
std::mt19937_64 rng(20261124);

ma_context* make_context(uint64_t limit = uint64_t{8} << 30, uint32_t kind = storage_kind) {
    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = kind;
    options.flags = std::getenv("MA_TEST_POISON_UNWRITTEN") ? MA_CONTEXT_POISON_UNWRITTEN : 0;
    options.memory_limit_bytes = limit;
    ma_context* context = nullptr;
    CHECK(ma_context_create(&options, &context) == MA_OK);
    return context;
}

uint64_t owned_bytes(ma_context* context) {
    ma_memory_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_memory_info(context, &info) == MA_OK);
    CHECK(info.reserved_bytes == 0);
    return info.owned_bytes;
}

template<class T> uint32_t class_of() {
    return std::is_floating_point_v<T> ? MA_HOST_FLOAT : std::is_signed_v<T> ? MA_HOST_SIGNED : MA_HOST_UNSIGNED;
}

template<class T> ma_host_view view_of(const std::vector<T>& values) {
    ma_host_view view{};
    view.struct_size = sizeof(view);
    view.abi_version = MA_ARROW_ABI_VERSION;
    view.values = values.empty() ? nullptr : values.data();
    view.length = values.size();
    view.byte_width = sizeof(T);
    view.value_class = class_of<T>();
    return view;
}

template<class T> ma_predicate_options predicate(uint32_t op, T scalar) {
    ma_predicate_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_ARROW_ABI_VERSION;
    options.op = op;
    options.scalar_bits = static_cast<uint64_t>(scalar); // sign-extended for signed types
    return options;
}

template<class T> bool holds(uint32_t op, T value, T scalar) {
    switch (op) {
    case MA_COMPARE_EQ: return value == scalar;
    case MA_COMPARE_NE: return value != scalar;
    case MA_COMPARE_LT: return value < scalar;
    case MA_COMPARE_LE: return value <= scalar;
    case MA_COMPARE_GT: return value > scalar;
    default: return value >= scalar;
    }
}

// A buffer's bytes as values of T, released afterwards.
template<class T> std::vector<T> take(ma_buffer* buffer, uint64_t count) {
    const void* data = nullptr;
    uint64_t bytes = 0;
    CHECK(buffer && ma_buffer_data(buffer, &data, &bytes) == MA_OK);
    CHECK(bytes == count * sizeof(T));
    std::vector<T> values(static_cast<size_t>(count));
    if (count) std::memcpy(values.data(), data, bytes);
    ma_buffer_release(buffer);
    return values;
}

template<class T> std::vector<T> random_values(uint64_t count, int64_t low, int64_t high) {
    std::vector<T> values(static_cast<size_t>(count));
    std::uniform_int_distribution<int64_t> any(low, high);
    for (auto& value : values) value = static_cast<T>(any(rng));
    return values;
}

const uint64_t sizes[] = {0, 1, 2, 63, 64, 65, 127, 128, 4095, 4096, 4097, 65535, 65536, 65537,
                          131071, 131072, 131073, 300007, 1048576 + 3};

template<class K> void predicates(ma_context* context) {
    const int64_t low = std::max<int64_t>(std::numeric_limits<K>::lowest() < 0 ? -90 : 0, -90);
    for (uint64_t rows : sizes) {
        const auto key = random_values<K>(rows, low, 90);
        const auto a = random_values<int64_t>(rows, -1000000, 1000000);
        const auto b = random_values<int64_t>(rows, -1000000, 1000000);
        const auto narrow = random_values<uint8_t>(rows, 0, 255);
        std::vector<float> floats(a.begin(), a.end());
        // One key row in seven is null, behind a bitmap that starts three bits in.
        std::vector<uint8_t> bitmap(static_cast<size_t>((rows + 3 + 7) / 8), 0);
        for (uint64_t row = 0; row < rows; ++row)
            if (row % 7 != 3) bitmap[(row + 3) / 8] |= static_cast<uint8_t>(1u << ((row + 3) % 8));
        for (uint32_t op = MA_COMPARE_EQ; op <= MA_COMPARE_GE; ++op) {
            const auto scalar = static_cast<K>(std::uniform_int_distribution<int64_t>(low, 90)(rng));
            const auto options = predicate(op, scalar);
            auto key_view = view_of(key);
            for (bool nullable : {false, true}) {
                if (nullable) {
                    key_view.validity = bitmap.data();
                    key_view.validity_bit_offset = 3;
                }
                auto kept = [&](uint64_t row) { return holds(op, key[row], scalar) && !(nullable && row % 7 == 3); };
                uint64_t expected = 0;
                for (uint64_t row = 0; row < rows; ++row) expected += kept(row);
                for (ma_execution mode : {MA_EXECUTION_CPU, MA_EXECUTION_AUTO}) {
                    uint64_t count = ~uint64_t{0};
                    CHECK(ma_host_count_where(context, &key_view, &options, mode, &count) == MA_OK);
                    CHECK(count == expected);
                }
                const ma_host_view columns[] = {view_of(key), view_of(a), view_of(narrow), view_of(floats)};
                ma_buffer* outputs[4] = {};
                uint64_t out_rows = ~uint64_t{0};
                CHECK(ma_host_filter_where(context, &key_view, columns, 4, &options, MA_EXECUTION_CPU, outputs,
                                           &out_rows) == MA_OK);
                CHECK(out_rows == expected);
                const auto got_key = take<K>(outputs[0], out_rows);
                const auto got_a = take<int64_t>(outputs[1], out_rows);
                const auto got_narrow = take<uint8_t>(outputs[2], out_rows);
                const auto got_floats = take<float>(outputs[3], out_rows);
                uint64_t at = 0;
                for (uint64_t row = 0; row < rows; ++row) {
                    if (!kept(row)) continue;
                    CHECK(got_key[at] == key[row] && got_a[at] == a[row] && got_narrow[at] == narrow[row] &&
                          std::memcmp(&got_floats[at], &floats[row], sizeof(float)) == 0);
                    ++at;
                }
                CHECK(at == expected);
            }
            ma_buffer* out = nullptr;
            const auto plain = view_of(key), then_view = view_of(a), else_view = view_of(b);
            CHECK(ma_host_select_where(context, &plain, &then_view, &else_view, &options, MA_EXECUTION_AUTO, &out) ==
                  MA_OK);
            const auto chosen = take<int64_t>(out, rows);
            for (uint64_t row = 0; row < rows; ++row)
                CHECK(chosen[row] == (holds(op, key[row], scalar) ? a[row] : b[row]));
            const auto narrow_then = view_of(narrow), narrow_else = view_of(narrow);
            CHECK(ma_host_select_where(context, &plain, &narrow_then, &narrow_else, &options, MA_EXECUTION_CPU, &out) ==
                  MA_OK);
            CHECK(take<uint8_t>(out, rows) == narrow);
        }
    }
}

void wide_filter(ma_context* context) {
    const std::vector<int8_t> values = {0, 3};
    const auto key = view_of(values);
    const auto options = predicate<int8_t>(MA_COMPARE_GT, 0);
    std::vector<ma_host_view> columns(4097, key);
    std::vector<ma_buffer*> outputs(columns.size(), nullptr);
    uint64_t rows = 77;
    CHECK(ma_host_filter_where(context, &key, columns.data(), std::numeric_limits<uint64_t>::max(),
                               &options, MA_EXECUTION_CPU, outputs.data(), &rows) == MA_EOVERFLOW);
    CHECK(rows == 77 && std::all_of(outputs.begin(), outputs.end(), [](auto* out) { return out == nullptr; }));
    CHECK(ma_host_filter_where(context, &key, columns.data(), columns.size(), &options, MA_EXECUTION_CPU,
                               outputs.data(), &rows) == MA_OK);
    CHECK(rows == 1);
    for (auto* out : outputs) CHECK(take<int8_t>(out, rows) == std::vector<int8_t>{3});
}

template<class T> void running_sums(ma_context* context) {
    ma_host_scan_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_ARROW_ABI_VERSION;
    options.overflow = MA_OVERFLOW_WRAP;
    using U = std::make_unsigned_t<T>;
    for (uint64_t rows : sizes) {
        // Values from the whole range, so the sums wrap.
        std::vector<T> values(static_cast<size_t>(rows));
        for (auto& value : values) value = static_cast<T>(rng());
        const auto view = view_of(values);
        ma_buffer* out = nullptr;
        CHECK(ma_host_cum_sum(context, &view, &options, MA_EXECUTION_AUTO, &out) == MA_OK);
        const auto sums = take<T>(out, rows);
        U sum = 0;
        for (uint64_t row = 0; row < rows; ++row) {
            sum = static_cast<U>(sum + static_cast<U>(values[row]));
            CHECK(static_cast<U>(sums[row]) == sum);
        }
    }
}

// The five rankings of `keys`, from one stable sort.
template<class T> std::array<std::vector<double>, 5> reference_ranks(const std::vector<T>& keys) {
    const size_t rows = keys.size();
    std::vector<size_t> order(rows);
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return keys[a] < keys[b]; });
    std::array<std::vector<double>, 5> ranks;
    for (auto& method : ranks) method.resize(rows);
    size_t dense = 0;
    for (size_t first = 0; first < rows;) {
        size_t stop = first + 1;
        while (stop < rows && keys[order[stop]] == keys[order[first]]) ++stop;
        ++dense;
        for (size_t place = first; place < stop; ++place) {
            const size_t row = order[place];
            ranks[MA_RANK_AVERAGE][row] = (static_cast<double>(first + 1) + static_cast<double>(stop)) / 2.0;
            ranks[MA_RANK_MIN][row] = static_cast<double>(first + 1);
            ranks[MA_RANK_MAX][row] = static_cast<double>(stop);
            ranks[MA_RANK_DENSE][row] = static_cast<double>(dense);
            ranks[MA_RANK_ORDINAL][row] = static_cast<double>(place + 1);
        }
        first = stop;
    }
    return ranks;
}

template<class T> void check_ranks(ma_context* context, const std::vector<T>& keys) {
    const auto view = view_of(keys);
    const uint64_t rows = keys.size();
    const auto expected = reference_ranks(keys);
    for (uint32_t method = MA_RANK_AVERAGE; method <= MA_RANK_ORDINAL; ++method) {
        ma_host_rank_options options{};
        options.struct_size = sizeof(options);
        options.abi_version = MA_ARROW_ABI_VERSION;
        options.method = method;
        for (ma_execution mode : {MA_EXECUTION_CPU, MA_EXECUTION_AUTO, MA_EXECUTION_GPU}) {
            if (mode == MA_EXECUTION_GPU && storage_kind != MA_BUFFER_METAL) continue;
            ma_buffer* out = nullptr;
            CHECK(ma_host_rank(context, &view, &options, mode, &out) == MA_OK);
            if (method == MA_RANK_AVERAGE) {
                CHECK(take<double>(out, rows) == expected[method]);
            } else {
                const auto ranks = take<uint32_t>(out, rows);
                for (uint64_t row = 0; row < rows; ++row)
                    CHECK(static_cast<double>(ranks[row]) == expected[method][row]);
            }
        }
    }
}

template<class T> void ranks(ma_context* context) {
    const int64_t lowest = static_cast<int64_t>(std::numeric_limits<T>::lowest());
    const auto highest = static_cast<uint64_t>(std::numeric_limits<T>::max());
    for (uint64_t rows : {uint64_t{0}, uint64_t{1}, uint64_t{2}, uint64_t{17}, uint64_t{1000}, uint64_t{65537},
                          uint64_t{300007}}) {
        for (uint64_t span : {uint64_t{0}, uint64_t{1}, uint64_t{50}, uint64_t{70000}, uint64_t{1} << 20,
                              uint64_t{1} << 33, uint64_t{1} << 62}) {
            const int64_t low = std::max<int64_t>(lowest, -static_cast<int64_t>(span / 2));
            const auto high = static_cast<int64_t>(std::min<uint64_t>(highest, static_cast<uint64_t>(low) + span));
            check_ranks(context, random_values<T>(rows, low, std::max(low, high)));
        }
    }
    check_ranks(context, std::vector<T>{std::numeric_limits<T>::max(), std::numeric_limits<T>::lowest(), T{0},
                                        std::numeric_limits<T>::max(), std::numeric_limits<T>::lowest()});
}

// 64-bit keys whose top halves tie: in a few rows, in most rows, and exactly.
void prefix_ties(ma_context* context) {
    for (uint64_t rows : {uint64_t{1000}, uint64_t{70001}, uint64_t{600011}}) {
        std::vector<uint64_t> keys(static_cast<size_t>(rows));
        for (auto& key : keys) key = rng();
        check_ranks(context, keys); // no two top halves alike, or very few
        auto hidden = keys;
        hidden[rows / 3 + 1] = hidden[rows / 3] ^ 5; // one pair of rows shares its top half
        hidden[rows - 1] = hidden[rows / 3];         // and one key occurs twice
        check_ranks(context, hidden);
        std::vector<int64_t> few(keys.size());
        for (size_t row = 0; row < keys.size(); ++row)
            few[row] = static_cast<int64_t>(((keys[row] & 3) << 61) | (keys[row] >> 32)) - (int64_t{1} << 62);
        check_ranks(context, few); // four top halves: the whole offsets are sorted
        auto doubled = keys;
        for (size_t row = 1; row < doubled.size(); row += 2) doubled[row] = doubled[row - 1];
        check_ranks(context, doubled); // every key twice
        std::sort(keys.begin(), keys.end());
        check_ranks(context, keys);
        std::reverse(keys.begin(), keys.end());
        check_ranks(context, keys);
    }
}

// Keys that take the host sort through its less common steps.
void bucketed_ranks(ma_context* context) {
    // Sixteen dense groups of ids, dealt out in turn: the shares of every scatter are of one
    // size and start a whole number of pages apart, so their lines crowd the cache sets and
    // are collected first. The drift makes the shares start and end within lines; the second
    // variant has every key twice.
    for (const uint64_t repeat : {uint64_t{1}, uint64_t{2}}) {
        const uint64_t rows = 16 * 15 * 2048;
        std::vector<uint32_t> keys(static_cast<size_t>(rows));
        std::array<uint32_t, 16> seen{};
        for (uint64_t row = 0; row < rows; ++row) {
            const auto group = static_cast<uint32_t>((row + row / 1000) % 16);
            keys[row] = (group << 24) + static_cast<uint32_t>(seen[group]++ / repeat);
        }
        check_ranks(context, keys);
        std::vector<int64_t> wide(keys.begin(), keys.end());
        std::reverse(wide.begin(), wide.end());
        check_ranks(context, wide);
    }
    // One bucket would hold nearly every row, so the host sort leaves the keys to the library's.
    {
        std::vector<uint64_t> keys(200003);
        for (auto& key : keys) key = rng() >> 12;
        keys[777] = UINT64_MAX - 5;
        check_ranks(context, keys);
        std::vector<int32_t> narrow(keys.size());
        for (size_t row = 0; row < keys.size(); ++row) narrow[row] = static_cast<int32_t>(keys[row] & 0xFFFFF);
        narrow[4] = std::numeric_limits<int32_t>::max();
        narrow[5] = std::numeric_limits<int32_t>::lowest();
        check_ranks(context, narrow);
    }
    // More rows share one top half than are ordered by their whole keys in place.
    {
        std::vector<uint64_t> keys(150001);
        for (auto& key : keys) key = rng();
        // At rows no sample of every 146th row reads, so the sort finds them itself.
        for (size_t row = 0; row < 3000; ++row)
            keys[row * 50 + 7] = (uint64_t{0xABCDEF01} << 32) | (rng() & 0xFFFFFFFF);
        check_ranks(context, keys);
    }
    // Every top half five times with different low halves, and every key three times.
    {
        std::vector<uint64_t> keys(150000);
        for (size_t row = 0; row < keys.size(); row += 5) {
            const uint64_t top = rng() & 0xFFFFFFFF00000000;
            for (size_t at = 0; at < 5; ++at) keys[row + at] = top | (rng() & 0xFFFFFFFF);
        }
        std::shuffle(keys.begin(), keys.end(), rng);
        check_ranks(context, keys);
        for (size_t row = 0; row + 2 < keys.size(); row += 3) keys[row + 1] = keys[row + 2] = keys[row];
        std::shuffle(keys.begin(), keys.end(), rng);
        check_ranks(context, keys);
    }
    // Rows on both sides of a piece boundary, in 64- and 32-bit keys with and without repeats.
    for (const uint64_t rows : {uint64_t{131071}, uint64_t{131073}, uint64_t{262145}}) {
        std::vector<int64_t> keys(static_cast<size_t>(rows));
        for (auto& key : keys) key = static_cast<int64_t>(rng());
        check_ranks(context, keys);
        std::vector<uint32_t> narrow(keys.size());
        for (size_t row = 0; row < keys.size(); ++row) narrow[row] = static_cast<uint32_t>(rng() % 90000);
        check_ranks(context, narrow);
    }
}

void rank_scratch_budget() {
    // The first counting table fits, but the remaining tables exceed this budget.
    ma_context* context = make_context(512 * 1024, MA_BUFFER_CPU);
    const std::vector<int32_t> wide = {0, 65535};
    const auto wide_view = view_of(wide);
    const ma_host_rank_options options{sizeof(ma_host_rank_options), MA_ARROW_ABI_VERSION, MA_RANK_AVERAGE, 0, {0, 0}};
    ma_buffer* output = nullptr;
    CHECK(ma_host_rank(context, &wide_view, &options, MA_EXECUTION_CPU, &output) == MA_EOOM);
    CHECK(output == nullptr && owned_bytes(context) == 0);

    // The failed call returned its reservation and a small-range rank can still run.
    const std::vector<int32_t> narrow = {1, 0, 1};
    const auto narrow_view = view_of(narrow);
    const std::vector<double> expected = {2.5, 1.0, 2.5};
    CHECK(ma_host_rank(context, &narrow_view, &options, MA_EXECUTION_CPU, &output) == MA_OK);
    CHECK(take<double>(output, narrow.size()) == expected);
    CHECK(owned_bytes(context) == 0);
    ma_context_release(context);
}

void rejections(ma_context* context) {
    const std::vector<int64_t> key = {3, 1, 2}, other = {7, 8, 9};
    const std::vector<double> floats = {1.5, 2.5, 3.5};
    const uint8_t bitmap[] = {0x07};
    const auto options = predicate<int64_t>(MA_COMPARE_GE, 2);
    const auto key_view = view_of(key), other_view = view_of(other), float_view = view_of(floats);
    uint64_t count = 77, rows = 77;
    ma_buffer* out = nullptr;
    ma_buffer* outputs[2] = {};
    CHECK(ma_host_count_where(context, &key_view, &options, MA_EXECUTION_CPU, nullptr) == MA_EINVAL);
    CHECK(ma_host_count_where(context, &key_view, &options, static_cast<ma_execution>(0), &count) == MA_EINVAL);
    CHECK(ma_host_count_where(context, &key_view, &options, MA_EXECUTION_GPU, &count) == MA_ENOTSUP);
    CHECK(ma_host_count_where(context, nullptr, &options, MA_EXECUTION_CPU, &count) == MA_EINVAL);
    CHECK(ma_host_count_where(context, &key_view, nullptr, MA_EXECUTION_CPU, &count) == MA_EINVAL);
    CHECK(ma_host_count_where(context, &float_view, &options, MA_EXECUTION_CPU, &count) == MA_ENOTSUP);
    auto broken = key_view;
    broken.struct_size = sizeof(ma_host_view) - 1;
    CHECK(ma_host_count_where(context, &broken, &options, MA_EXECUTION_CPU, &count) == MA_EINVAL);
    broken = key_view;
    broken.abi_version = 2;
    CHECK(ma_host_count_where(context, &broken, &options, MA_EXECUTION_CPU, &count) == MA_ENOTSUP);
    broken = key_view;
    broken.reserved = 1;
    CHECK(ma_host_count_where(context, &broken, &options, MA_EXECUTION_CPU, &count) == MA_ENOTSUP);
    broken = key_view;
    broken.byte_width = 3;
    CHECK(ma_host_count_where(context, &broken, &options, MA_EXECUTION_CPU, &count) == MA_ENOTSUP);
    broken = key_view;
    broken.value_class = 3;
    CHECK(ma_host_count_where(context, &broken, &options, MA_EXECUTION_CPU, &count) == MA_ENOTSUP);
    broken = key_view;
    broken.values = nullptr;
    CHECK(ma_host_count_where(context, &broken, &options, MA_EXECUTION_CPU, &count) == MA_EINVAL);
    broken = key_view;
    broken.validity_bit_offset = 1;
    CHECK(ma_host_count_where(context, &broken, &options, MA_EXECUTION_CPU, &count) == MA_EINVAL);
    auto bad_options = options;
    bad_options.op = 6;
    CHECK(ma_host_count_where(context, &key_view, &bad_options, MA_EXECUTION_CPU, &count) == MA_ENOTSUP);
    CHECK(count == 77);

    auto nullable = other_view;
    nullable.validity = bitmap;
    const std::vector<int64_t> shorter = {1, 2};
    const ma_host_view short_view = view_of(shorter);
    CHECK(ma_host_select_where(context, &key_view, &other_view, &other_view, &options, MA_EXECUTION_CPU, nullptr) ==
          MA_EINVAL);
    CHECK(ma_host_select_where(context, &key_view, &other_view, &other_view, &options, MA_EXECUTION_GPU, &out) ==
          MA_ENOTSUP);
    CHECK(ma_host_select_where(context, &key_view, &nullable, &other_view, &options, MA_EXECUTION_CPU, &out) ==
          MA_ENOTSUP);
    const std::vector<int32_t> narrow = {1, 2, 3};
    const auto narrow_view = view_of(narrow);
    CHECK(ma_host_select_where(context, &key_view, &other_view, &narrow_view, &options, MA_EXECUTION_CPU, &out) ==
          MA_EINVAL);
    CHECK(out == nullptr);

    const ma_host_view columns[] = {key_view, other_view}, with_null[] = {key_view, nullable};
    CHECK(ma_host_filter_where(context, &key_view, columns, 2, &options, MA_EXECUTION_GPU, outputs, &rows) ==
          MA_ENOTSUP);
    CHECK(ma_host_filter_where(context, &key_view, columns, 0, &options, MA_EXECUTION_CPU, outputs, &rows) ==
          MA_EINVAL);
    CHECK(ma_host_filter_where(context, &key_view, nullptr, 2, &options, MA_EXECUTION_CPU, outputs, &rows) ==
          MA_EINVAL);
    CHECK(ma_host_filter_where(context, &key_view, columns, 2, &options, MA_EXECUTION_CPU, nullptr, &rows) ==
          MA_EINVAL);
    CHECK(ma_host_filter_where(context, &key_view, columns, 2, &options, MA_EXECUTION_CPU, outputs, nullptr) ==
          MA_EINVAL);
    CHECK(ma_host_filter_where(context, &key_view, with_null, 2, &options, MA_EXECUTION_CPU, outputs, &rows) ==
          MA_ENOTSUP);
    const ma_host_view uneven[] = {key_view, short_view};
    CHECK(ma_host_filter_where(context, &key_view, uneven, 2, &options, MA_EXECUTION_CPU, outputs, &rows) ==
          MA_EINVAL);
    CHECK(outputs[0] == nullptr && outputs[1] == nullptr && rows == 77);

    ma_host_scan_options scan{};
    scan.struct_size = sizeof(scan);
    scan.abi_version = MA_ARROW_ABI_VERSION;
    scan.overflow = MA_OVERFLOW_WRAP;
    CHECK(ma_host_cum_sum(context, &key_view, &scan, MA_EXECUTION_GPU, &out) == MA_ENOTSUP);
    CHECK(ma_host_cum_sum(context, &key_view, &scan, MA_EXECUTION_CPU, nullptr) == MA_EINVAL);
    CHECK(ma_host_cum_sum(context, &key_view, nullptr, MA_EXECUTION_CPU, &out) == MA_EINVAL);
    CHECK(ma_host_cum_sum(context, &float_view, &scan, MA_EXECUTION_CPU, &out) == MA_ENOTSUP);
    CHECK(ma_host_cum_sum(context, &nullable, &scan, MA_EXECUTION_CPU, &out) == MA_ENOTSUP);
    const std::vector<int16_t> small = {1, 2};
    const auto small_view = view_of(small);
    CHECK(ma_host_cum_sum(context, &small_view, &scan, MA_EXECUTION_CPU, &out) == MA_ENOTSUP);
    scan.overflow = MA_OVERFLOW_CHECKED;
    CHECK(ma_host_cum_sum(context, &key_view, &scan, MA_EXECUTION_CPU, &out) == MA_ENOTSUP);
    scan.overflow = MA_OVERFLOW_WRAP;
    scan.flags = 1;
    CHECK(ma_host_cum_sum(context, &key_view, &scan, MA_EXECUTION_CPU, &out) == MA_ENOTSUP);

    ma_host_rank_options rank{};
    rank.struct_size = sizeof(rank);
    rank.abi_version = MA_ARROW_ABI_VERSION;
    CHECK(ma_host_rank(context, &key_view, &rank, MA_EXECUTION_CPU, nullptr) == MA_EINVAL);
    CHECK(ma_host_rank(context, &key_view, &rank, static_cast<ma_execution>(0), &out) == MA_EINVAL);
    CHECK(ma_host_rank(context, &key_view, nullptr, MA_EXECUTION_CPU, &out) == MA_EINVAL);
    CHECK(ma_host_rank(context, &float_view, &rank, MA_EXECUTION_CPU, &out) == MA_ENOTSUP);
    CHECK(ma_host_rank(context, &nullable, &rank, MA_EXECUTION_CPU, &out) == MA_ENOTSUP);
    rank.method = 5;
    CHECK(ma_host_rank(context, &key_view, &rank, MA_EXECUTION_CPU, &out) == MA_ENOTSUP);
    rank.method = MA_RANK_MIN;
    rank.reserved[1] = 1;
    CHECK(ma_host_rank(context, &key_view, &rank, MA_EXECUTION_CPU, &out) == MA_ENOTSUP);
    if (storage_kind != MA_BUFFER_METAL) {
        rank.reserved[1] = 0;
        CHECK(ma_host_rank(context, &key_view, &rank, MA_EXECUTION_GPU, &out) == MA_ENOTSUP);
    }
    CHECK(out == nullptr);
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--metal") == 0) storage_kind = MA_BUFFER_METAL;
    ma_context* context = make_context();
    const uint64_t before = owned_bytes(context);
    predicates<int8_t>(context);
    predicates<uint8_t>(context);
    predicates<int16_t>(context);
    predicates<uint16_t>(context);
    predicates<int32_t>(context);
    predicates<uint32_t>(context);
    predicates<int64_t>(context);
    predicates<uint64_t>(context);
    wide_filter(context);
    running_sums<int32_t>(context);
    running_sums<uint32_t>(context);
    running_sums<int64_t>(context);
    running_sums<uint64_t>(context);
    ranks<int8_t>(context);
    ranks<uint8_t>(context);
    ranks<int16_t>(context);
    ranks<uint16_t>(context);
    ranks<int32_t>(context);
    ranks<uint32_t>(context);
    ranks<int64_t>(context);
    ranks<uint64_t>(context);
    bucketed_ranks(context);
    prefix_ties(context);
    rank_scratch_budget();
    rejections(context);
    CHECK(owned_bytes(context) == before); // every output and scratch buffer was released
    ma_context_release(context);
    std::puts("Host count, select, filter, running-sum and rank routes passed");
}
