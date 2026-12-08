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

// Sparse int64 dimension keys hitting Slot A (ma_lookup_build_hash64 + ma_star_build_hash)
// with 1-hop bit-31 inline regions [0, 2^30), row+1 fallback regions (< 0 or >= 2^30),
// gated dim-side HLL sketch (<= 65,536), null dim keys, duplicate key -> MA_ENOTSUP,
// and tight-budget MA_EOOM fallback to sort_indices.
void sparse_dimension_hash(ma_context* ctx, std::mt19937_64& rng) {
    auto make_sparse = [&](size_t rows, size_t customers, auto region_of) {
        Star star;
        std::vector<int64_t> keys;
        keys.reserve(customers);
        for (size_t i = 0; i < customers; ++i) {
            int64_t k = static_cast<int64_t>(mix(i + 1) ^ 0x5a5a5a5a5a5a5a5aull);
            if (i == 0) k = 0;
            else if (i == 1) k = -1;
            else if (i == 2) k = std::numeric_limits<int64_t>::min();
            else if (i == 3) k = std::numeric_limits<int64_t>::max();
            keys.push_back(k);
        }
        std::shuffle(keys.begin(), keys.end(), rng);
        for (size_t i = 0; i < customers; ++i) {
            // Multiple NULL dim keys are ignored and must not raise duplicate error.
            if (i == 7 || i == 19) {
                star.dim_keys.push_back(std::nullopt);
                star.regions.push_back(999999999ll);
            } else {
                star.dim_keys.push_back(keys[i]);
                star.regions.push_back(region_of(i));
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            std::optional<int64_t> fk;
            if (r % 97 != 0) {
                if (r % 9 == 0) fk = static_cast<int64_t>(mix(customers + r + 100)); // unmatched sparse key
                else fk = keys[rng() % customers];
            }
            const auto amount = static_cast<int64_t>(rng() % (1ull << 60)) - 500;
            star.fact_keys.push_back(fk);
            star.amounts.push_back(r % 101 ? std::optional<int64_t>(amount) : std::nullopt);
        }
        return star;
    };

    // 1. Dense regions [0, 512) with sparse keys: build_dense (RANGE) + build_hash64 + star_build_hash + star_dense = 4.
    const auto sdense = make_sparse(12000, 1500, [](size_t i) -> std::optional<int64_t> {
        return i % 29 ? std::optional<int64_t>(static_cast<int64_t>(i % 256)) : std::nullopt;
    });
    CHECK(check_star(ctx, "sparse dim, dense regions", sdense, 0) == 4);

    // 2. Mixed inline [512, 2^30) and fallback (< 0, >= 2^30) with <= 65,536 distinct regions:
    // dim-side HLL skips discarded dense pass -> 4 dispatches.
    const auto smixed = make_sparse(36000, 4000, [](size_t i) -> std::optional<int64_t> {
        if (i % 41 == 0) return std::nullopt;
        if (i % 3 == 0) return static_cast<int64_t>((i % 300) * 1000 + 600);           // inline [512, 2^30)
        if (i % 3 == 1) return -static_cast<int64_t>(i % 200) - 1;                     // fallback < 0
        return (int64_t{1} << 30) + static_cast<int64_t>(i % 150);                     // fallback >= 2^30
    });
    CHECK(check_star(ctx, "sparse dim, inline+fallback", smixed, 0) == 4);

    // 3. > 65,536 distinct regions: dim HLL gate bypassed -> discarded dense + 1 hash pass = 5 dispatches.
    const auto smany = make_sparse(240000, 100000, [](size_t i) -> std::optional<int64_t> {
        return i % 73 ? std::optional<int64_t>(static_cast<int64_t>(i * 7919) - (1ll << 40)) : std::nullopt;
    });
    CHECK(check_star(ctx, "sparse dim, >65k regions", smany, 0) == 5);

    // 4. Duplicate sparse dim key -> MA_ENOTSUP ("left lookup requires unique build keys"), even on empty facts.
    {
        Values dk{1000000000000ll, -500000000000ll, std::nullopt, std::nullopt, 1000000000000ll};
        Values reg{1, 2, 3, 4, 5};
        Values fk{}, amt{};
        auto* fc = int64_chunks(ctx, fk, 1);
        auto* ac = int64_chunks(ctx, amt, 1);
        auto* dc = int64_chunks(ctx, dk, 2);
        auto* rc = int64_chunks(ctx, reg, 2);
        ma_column* outs[4] = {};
        const ma_status st = ma_chunked_fused_star_i64(ctx, fc, ac, dc, rc, 0, &outs[0], &outs[1], &outs[2], &outs[3]);
        CHECK(st == MA_ENOTSUP);
        char msg[256]{};
        CHECK(ma_context_error_copy(ctx, msg, sizeof(msg)) == MA_OK);
        CHECK(std::string(msg) == "left lookup requires unique build keys");
        for (auto* c : {fc, ac, dc, rc}) ma_chunked_release(c);
    }

    // 5. Tight-budget MA_EOOM fallback from Slot A (8 MiB for B = 131,073 -> 524,288 slots) to sort_indices.
    {
        const size_t dims = (1u << 17) + 1u; // bit_ceil(2 * dims) = 2^19 -> Slot A = 8 MiB
        Values dk(dims), reg(dims);
        for (size_t i = 0; i < dims; ++i) {
            dk[i] = static_cast<int64_t>(i) * 1000003ll - 5000000000ll;
            reg[i] = static_cast<int64_t>(i % 64);
        }
        Values fk{dk[0], dk[dims - 1], dk[12345], 42ll, std::nullopt};
        Values amt{10, 20, 30, 40, 50};
        ma_context* tight = gpu_context();
        auto* fc = int64_chunks(tight, fk, 1);
        auto* ac = int64_chunks(tight, amt, 1);
        auto* dc = int64_chunks(tight, dk, 1);
        auto* rc = int64_chunks(tight, reg, 1);
        const uint64_t owned = memory(tight).owned_bytes;
        for (auto* c : {fc, ac, dc, rc}) ma_chunked_release(c);
        ma_context_release(tight);

        // 7 MiB headroom: fits dense (0.5 MiB) and sort_indices, rejects Slot A (8 MiB).
        ma_context* oom_ctx = gpu_context(owned + (7ull << 20));
        const uint64_t used = check_star(oom_ctx, "sparse dim, OOM->sort", fk, amt, dk, reg, 0, 1);
        CHECK(used > 4); // sort_indices fallback executes strictly more dispatches than Slot A (4)
        ma_context_release(oom_ctx);
    }
}
} // namespace

int main() {
    std::mt19937_64 rng(20261123);
    ma_context* ctx = gpu_context();
    dense_slots(ctx, rng);
    sized_hash_table(ctx, rng);
    regions_hidden_from_the_estimate(ctx, rng);
    sparse_dimension_hash(ctx, rng);
    ma_context_release(ctx);
    std::printf("Fused star aggregation matched the scalar reference\n");
}
