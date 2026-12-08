// The fused star aggregation against a scalar reference: groups in the order
// of their first surviving fact row, row counts and wrapping sums. Cases cover
// the 256 dense slots, a hash table sized once from the dense pass and finished
// in several host lanes, and regions hidden from that size estimate. ctest also
// runs this under the Metal validators and the sanitizer presets.
#include "arrow_test_support.hpp"

#include <algorithm>
#include <cinttypes>
#include <limits>
#include <optional>
#include <random>
#include <unordered_map>

namespace {
using Values = std::vector<std::optional<int64_t>>;

ma_context* gpu_context(uint64_t limit = 4ull << 30) {
    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = MA_BUFFER_METAL;
    options.flags = MA_CONTEXT_POISON_UNWRITTEN;
    options.memory_limit_bytes = limit;
    ma_context* result = nullptr;
    CHECK(ma_context_create(&options, &result) == MA_OK);
    return result;
}
uint64_t dispatches(ma_context* ctx) {
    ma_execution_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_execution_info(ctx, &info) == MA_OK);
    return info.gpu_dispatches;
}

// Imports nullable int64 values as `pieces` chunks. Imports snapshot the input.
ma_chunked_column* int64_chunks(ma_context* ctx, const Values& data, size_t pieces) {
    std::vector<ma_column*> chunks;
    for (size_t piece = 0; piece < pieces; ++piece) {
        const size_t begin = data.size() * piece / pieces, end = data.size() * (piece + 1) / pieces;
        std::vector<int64_t> values(end - begin);
        std::vector<uint8_t> validity((end - begin + 7) / 8, 0);
        int64_t nulls = 0;
        for (size_t row = begin; row < end; ++row) {
            if (data[row]) {
                values[row - begin] = *data[row];
                validity[(row - begin) / 8] |= static_cast<uint8_t>(1u << ((row - begin) % 8));
            } else {
                ++nulls;
            }
        }
        static const int64_t no_rows = 0; // an empty chunk still needs a values buffer
        Fixture fixture("l", static_cast<int64_t>(end - begin),
                        {nulls ? static_cast<const void*>(validity.data()) : nullptr,
                         values.empty() ? static_cast<const void*>(&no_rows) : values.data()}, nulls);
        chunks.push_back(import(ctx, fixture));
    }
    auto* result = chunked(ctx, chunks[0], chunks);
    for (auto* chunk : chunks) ma_column_release(chunk);
    return result;
}

struct Groups {
    Values keys;
    std::vector<uint32_t> rows;
    std::vector<uint64_t> sums;
};
// The contract of ma_chunked_fused_star_i64, one fact row at a time.
Groups reference(const Values& fact_keys, const Values& amounts, const Values& dim_keys, const Values& regions,
                 int64_t threshold) {
    std::unordered_map<int64_t, size_t> dimension;
    for (size_t row = 0; row < dim_keys.size(); ++row)
        if (dim_keys[row]) CHECK(dimension.emplace(*dim_keys[row], row).second);
    std::unordered_map<int64_t, size_t> group_of;
    std::optional<size_t> null_group;
    Groups out;
    const auto add_group = [&](std::optional<int64_t> key) {
        out.keys.push_back(key);
        out.rows.push_back(0);
        out.sums.push_back(0);
        return out.keys.size() - 1;
    };
    for (size_t row = 0; row < fact_keys.size(); ++row) {
        if (!amounts[row] || *amounts[row] <= threshold) continue;
        std::optional<int64_t> region;
        if (fact_keys[row]) {
            const auto match = dimension.find(*fact_keys[row]);
            if (match != dimension.end()) region = regions[match->second];
        }
        size_t group;
        if (region) {
            const auto found = group_of.find(*region);
            group = found != group_of.end() ? found->second : (group_of[*region] = add_group(region));
        } else {
            if (!null_group) null_group = add_group(std::nullopt);
            group = *null_group;
        }
        ++out.rows[group];
        out.sums[group] += static_cast<uint64_t>(*amounts[row]);
    }
    return out;
}

// Returns the GPU dispatches of the call after checking every output value.
uint64_t check_star(ma_context* ctx, const char* name, const Values& fact_keys, const Values& amounts,
                    const Values& dim_keys, const Values& regions, int64_t threshold, size_t pieces = 3) {
    auto* facts = int64_chunks(ctx, fact_keys, pieces);
    auto* amount = int64_chunks(ctx, amounts, pieces);
    auto* dims = int64_chunks(ctx, dim_keys, pieces == 1 ? 1 : 2);
    auto* region = int64_chunks(ctx, regions, pieces == 1 ? 1 : 2);
    const auto ready = memory(ctx);
    const auto before = dispatches(ctx);
    ma_column* outputs[4] = {};
    const auto status = ma_chunked_fused_star_i64(ctx, facts, amount, dims, region, threshold, &outputs[0],
                                                  &outputs[1], &outputs[2], &outputs[3]);
    if (status != MA_OK) {
        char text[512];
        CHECK(ma_context_error_copy(ctx, text, sizeof(text)) == MA_OK);
        std::fprintf(stderr, "%s: status %d: %s\n", name, static_cast<int>(status), text);
        std::abort();
    }
    const auto used = dispatches(ctx) - before;
    const auto expected = reference(fact_keys, amounts, dim_keys, regions, threshold);
    const auto count = static_cast<int64_t>(expected.keys.size());
    {
        Export keys, rows, valid, sums;
        CHECK(ma_column_export(outputs[0], &keys.array, &keys.schema) == MA_OK);
        CHECK(ma_column_export(outputs[1], &rows.array, &rows.schema) == MA_OK);
        CHECK(ma_column_export(outputs[2], &valid.array, &valid.schema) == MA_OK);
        CHECK(ma_column_export(outputs[3], &sums.array, &sums.schema) == MA_OK);
        for (const auto* array : {&keys.array, &rows.array, &valid.array, &sums.array}) {
            if (array->length != count) {
                std::fprintf(stderr, "%s: %" PRId64 " groups, expected %" PRId64 "\n", name, array->length, count);
                std::abort();
            }
        }
        CHECK(std::string(keys.schema.format) == "l" && std::string(sums.schema.format) == "l");
        CHECK(std::string(rows.schema.format) == "I" && std::string(valid.schema.format) == "I");
        CHECK(rows.array.null_count == 0 && valid.array.null_count == 0 && sums.array.null_count == 0);
        const auto* key_bits = static_cast<const uint8_t*>(keys.array.buffers[0]);
        int64_t nulls = 0;
        for (int64_t row = 0; row < count; ++row) {
            const bool present = !key_bits || (key_bits[row / 8] >> (row % 8) & 1);
            const auto& key = expected.keys[static_cast<size_t>(row)];
            const bool same = present == key.has_value() &&
                (!present || at<int64_t>(keys.array.buffers[1], row) == *key) &&
                at<uint32_t>(rows.array.buffers[1], row) == expected.rows[static_cast<size_t>(row)] &&
                at<uint32_t>(valid.array.buffers[1], row) == expected.rows[static_cast<size_t>(row)] &&
                at<uint64_t>(sums.array.buffers[1], row) == expected.sums[static_cast<size_t>(row)];
            if (!same) {
                std::fprintf(stderr, "%s: group %" PRId64 " of %" PRId64 " differs from the reference\n", name, row, count);
                std::abort();
            }
            nulls += !present;
        }
        CHECK(keys.array.null_count == nulls && nulls <= 1);
    }
    for (auto* output : outputs) ma_column_release(output);
    CHECK(same_accounting(memory(ctx), ready));
    for (auto* column : {facts, amount, dims, region}) ma_chunked_release(column);
    std::printf("%-34s %8" PRId64 " groups, %2llu GPU dispatches\n", name, count, static_cast<unsigned long long>(used));
    return used;
}

// The inverse of the kernels' ma_join_hash64, which is a bijection.
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ x >> 33;
}
uint64_t unmix(uint64_t x) {
    x ^= x >> 33;
    x *= 0x9cb4b2f8129337dbull;
    x ^= x >> 33;
    x *= 0x4f74430c22a54005ull;
    return x ^ x >> 33;
}

struct Star {
    Values fact_keys, amounts, dim_keys, regions;
};
// `region_of(customer)` is nullopt for a null region. A hundredth of the fact
// keys and amounts are null, and an eighth of the keys match no customer.
template<class Region> Star make_star(std::mt19937_64& rng, size_t rows, size_t customers, Region region_of) {
    Star star;
    std::vector<int64_t> order(customers);
    for (size_t index = 0; index < customers; ++index) order[index] = static_cast<int64_t>(index);
    std::shuffle(order.begin(), order.end(), rng);
    for (const auto customer : order) {
        star.dim_keys.push_back(customer);
        star.regions.push_back(region_of(static_cast<uint64_t>(customer)));
    }
    for (size_t row = 0; row < rows; ++row) {
        const auto key = static_cast<int64_t>(rng() % (customers + customers / 8 + 1));
        const auto amount = static_cast<int64_t>(rng() % (1ull << 62)) - 1000;
        star.fact_keys.push_back(rng() % 100 ? std::optional<int64_t>(key) : std::nullopt);
        star.amounts.push_back(rng() % 100 ? std::optional<int64_t>(amount) : std::nullopt);
    }
    return star;
}
uint64_t check_star(ma_context* ctx, const char* name, const Star& star, int64_t threshold, size_t pieces = 3) {
    return check_star(ctx, name, star.fact_keys, star.amounts, star.dim_keys, star.regions, threshold, pieces);
}

void dense_slots(ma_context* ctx, std::mt19937_64& rng) {
    const auto star = make_star(rng, 6000, 700, [](uint64_t customer) {
        return customer % 37 ? std::optional<int64_t>(static_cast<int64_t>(customer % 256)) : std::nullopt;
    });
    CHECK(check_star(ctx, "dense slots", star, 0) == 2); // the dimension index and one dense pass
    CHECK(check_star(ctx, "dense slots, one chunk", star, -1001, 1) == 2);
    CHECK(check_star(ctx, "no surviving fact", star, std::numeric_limits<int64_t>::max()) == 2);
    Star empty = star;
    empty.fact_keys.clear();
    empty.amounts.clear();
    check_star(ctx, "no fact rows", empty, 0);
}

// Past the dense slots: the dimension index, the rejected dense pass and one
// hash pass, whether a few hundred regions or one per customer survive.
void sized_hash_table(ma_context* ctx, std::mt19937_64& rng) {
    const auto few = make_star(rng, 12000, 4000, [](uint64_t customer) {
        return std::optional<int64_t>(static_cast<int64_t>(customer % 300) * 3 + 256);
    });
    // Dim-side HLL (<= 65,536 gate) skips the discarded dense pass: 2 dispatches (build + hash).
    CHECK(check_star(ctx, "300 regions", few, 0) == 2);
    const auto some = make_star(rng, 120000, 40000, [](uint64_t customer) {
        return customer % 53 ? std::optional<int64_t>(-static_cast<int64_t>(customer % 5000) - 1) : std::nullopt;
    });
    CHECK(check_star(ctx, "5,000 negative regions", some, 0) == 2);
    // Enough groups for several lanes in the host finish.
    const auto many = make_star(rng, 900000, 300000, [](uint64_t customer) {
        return customer % 97 ? std::optional<int64_t>(static_cast<int64_t>(customer * 7919) - (1ll << 40))
                             : std::nullopt;
    });
    CHECK(check_star(ctx, "one region per customer", many, 0) == 3);
    CHECK(check_star(ctx, "one region per customer, 1 chunk", many, 1ll << 61, 1) == 3);
}

// Every region lands in one sketch register with one rank, so the estimate
// sees a single region. The table must grow until all of them fit.
void regions_hidden_from_the_estimate(ma_context* ctx, std::mt19937_64& rng) {
    const auto hidden = make_star(rng, 60000, 20000, [](uint64_t customer) {
        const uint64_t hash = 1ull << 51 | (customer * 0x9e3779b97f4a7c15ull >> 13); // the top twelve bits stay zero
        CHECK(mix(unmix(hash)) == hash && hash >> 52 == 0);
        return std::optional<int64_t>(static_cast<int64_t>(unmix(hash)));
    });
    CHECK(check_star(ctx, "regions hidden from the estimate", hidden, 0) > 3);
}
} // namespace

int main() {
    std::mt19937_64 rng(20261123);
    ma_context* ctx = gpu_context();
    dense_slots(ctx, rng);
    sized_hash_table(ctx, rng);
    regions_hidden_from_the_estimate(ctx, rng);
    ma_context_release(ctx);
    std::printf("Fused star aggregation matched the scalar reference\n");
}
