#include "ma/detail/gpu.hpp"
#include "ma/detail/keys.hpp"
#include "ma/detail/policy.hpp"
#include "ma/detail/relational_group.hpp"

#include <array>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>

// Factorization and dictionary encoding by sorted grouping. A stable sort by
// identity records makes equal key tuples contiguous, earliest row first; a
// group starts wherever any key's record changes. First-occurrence order ranks
// groups by that earliest row. Sorted order re-sorts those representatives with
// the pinned comparator, so distinct values that tie under it keep
// first-occurrence order. Uniques are a schema-preserving take of the
// representatives, and decoding is a take of each dictionary by its indices.
namespace {
using namespace ma::detail;
using cpu::add;
using cpu::multiply;

constexpr uint64_t missing_code = std::numeric_limits<uint64_t>::max();

void check_execution(ma_execution execution) {
    if (execution != MA_EXECUTION_CPU && execution != MA_EXECUTION_GPU && execution != MA_EXECUTION_AUTO)
        throw Error(MA_EINVAL, "invalid execution mode");
}

ma_factorize_options options_of(const ma_factorize_options* input, bool encoding) {
    ma_factorize_options result{};
    result.struct_size = sizeof(result);
    result.abi_version = MA_ARROW_ABI_VERSION;
    result.order = MA_FACTORIZE_FIRST;
    result.null_policy = MA_FACTORIZE_NULLS_MASK;
    result.float_equivalence = MA_FLOAT_EQUIVALENCE_BITWISE;
    if (input) {
        if (input->struct_size < sizeof(*input) || input->abi_version != MA_ARROW_ABI_VERSION || input->flags ||
            input->reserved[0] || input->reserved[1])
            throw Error(MA_EINVAL, "invalid factorize options");
        result = *input;
    }
    if (result.order != MA_FACTORIZE_FIRST && result.order != MA_FACTORIZE_SORTED)
        throw Error(MA_EINVAL, "invalid factorize order");
    if (result.null_policy > MA_FACTORIZE_NULLS_ENCODE) throw Error(MA_EINVAL, "invalid factorize null policy");
    if (result.float_equivalence > MA_FLOAT_EQUIVALENCE_NUMERIC) throw Error(MA_EINVAL, "invalid float equivalence");
    if (encoding && result.null_policy == MA_FACTORIZE_NULLS_SENTINEL)
        throw Error(MA_EINVAL, "dictionary indices cannot hold a -1 sentinel");
    return result;
}

// A single column viewed as a one-chunk collection. Not copyable: the view
// points at its own members.
struct OneChunk {
    std::vector<std::shared_ptr<const ArrayData>> chunks;
    std::vector<int64_t> offsets;
    ChunkedView view;
    explicit OneChunk(const std::shared_ptr<const ArrayData>& data)
        : chunks{data}, offsets{0, data->length}, view{data->schema, &chunks, &offsets} {}
    OneChunk(const OneChunk&) = delete;
    OneChunk& operator=(const OneChunk&) = delete;
};

struct Keys {
    std::vector<Key> identity, ordering;
};
// Builds and validates every key before anything is reserved.
Keys keys_for(const std::vector<const ChunkedView*>& columns, const ma_factorize_options& options) {
    Keys result;
    const auto floats = options.float_equivalence == MA_FLOAT_EQUIVALENCE_NUMERIC ? FloatMode::NanMissing
                                                                                   : FloatMode::Bitwise;
    for (const auto* column : columns) {
        const auto* schema = column->schema.get();
        result.identity.push_back({rows_of(*column), identity_spec_of(*schema), schema, false, floats});
        if (options.order == MA_FACTORIZE_SORTED) result.ordering.push_back({rows_of(*column), spec_of(*schema), schema});
    }
    return result;
}

struct Factorization {
    std::unique_ptr<UninitializedScratch<uint64_t>> codes;           // per row: code, or missing_code
    std::unique_ptr<UninitializedScratch<uint64_t>> representatives; // per code: first-occurrence row
    uint64_t uniques = 0, missing = 0;
};

inline uint64_t mix64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

void sort_and_remap_representatives(ma_context* context, const Keys& keys, uint64_t count,
                                    Factorization& result) {
    if (result.uniques <= 1) return;
    const auto classes = classes_for(MA_NULLS_AT_END);
    auto& codes = *result.codes;
    auto& representatives = *result.representatives;
    UninitializedScratch<uint64_t> scratch(context, result.uniques);
    UninitializedScratch<uint64_t> remap(context, result.uniques);
    for (auto key = keys.ordering.rbegin(); key != keys.ordering.rend(); ++key)
        sort_by(context, *key, classes, representatives.data(), scratch.data(), result.uniques, nullptr);
    for (uint64_t code = 0; code < result.uniques; ++code)
        remap[codes[representatives[code]]] = code;
    uint64_t* codes_ptr = codes.data();
    const uint64_t* remap_ptr = remap.data();
    parallel::parallel_for(count, 32768, [&](unsigned, uint64_t begin, uint64_t end) {
        for (uint64_t row = begin; row < end; ++row) {
            if (codes_ptr[row] != missing_code) codes_ptr[row] = remap_ptr[codes_ptr[row]];
        }
    });
}

struct HashSlot {
    uint64_t key;
    uint64_t code;
};

template<uint64_t Width, bool IsFloat, bool NanMissing>
void scan_hash_fixed(ma_context* context, const ResolvedRows& resolved, uint64_t count, bool encode_nulls,
                     uint64_t* codes_ptr, Factorization& result) {
    constexpr uint64_t kSentinelKey = std::numeric_limits<uint64_t>::max();
    uint64_t cap = count < 512 ? std::max<uint64_t>(64, std::bit_ceil(count * 2)) : uint64_t{1024};
    auto slots = std::make_unique<UninitializedScratch<HashSlot>>(context, cap);
    std::memset(slots->data(), 0xFF, static_cast<size_t>(cap * sizeof(HashSlot)));

    uint64_t reps_cap = std::min<uint64_t>(count, 512);
    auto reps_buf = std::make_unique<UninitializedScratch<uint64_t>>(context, reps_cap);

    uint64_t uniques = 0, missing = 0, table_entries = 0;
    uint64_t sentinel_key_code = missing_code;
    uint64_t null_key_code = missing_code;

    auto push_rep = [&](uint64_t row) -> uint64_t {
        if (uniques == reps_cap) {
            const uint64_t next_cap = std::min<uint64_t>(count, std::max<uint64_t>(reps_cap * 2, 64));
            auto next_reps = std::make_unique<UninitializedScratch<uint64_t>>(context, next_cap);
            if (uniques)
                std::memcpy(next_reps->data(), reps_buf->data(), static_cast<size_t>(uniques * sizeof(uint64_t)));
            reps_buf = std::move(next_reps);
            reps_cap = next_cap;
        }
        const uint64_t assigned = uniques++;
        (*reps_buf)[assigned] = row;
        return assigned;
    };

    auto grow_table = [&]() {
        const uint64_t next_cap = multiply(cap, 2, "factorize hash capacity overflow");
        auto next_slots = std::make_unique<UninitializedScratch<HashSlot>>(context, next_cap);
        HashSlot* dst = next_slots->data();
        std::memset(dst, 0xFF, static_cast<size_t>(next_cap * sizeof(HashSlot)));
        const uint64_t next_mask = next_cap - 1;
        const HashSlot* src = slots->data();
        for (uint64_t i = 0; i < cap; ++i) {
            const uint64_t k = src[i].key;
            if (k == kSentinelKey) continue;
            uint64_t pos = mix64(k) & next_mask;
            while (dst[pos].key != kSentinelKey) pos = (pos + 1) & next_mask;
            dst[pos] = src[i];
        }
        slots = std::move(next_slots);
        cap = next_cap;
    };

    auto lookup_or_insert = [&](uint64_t val, uint64_t row) -> uint64_t {
        if (val == kSentinelKey) {
            if (sentinel_key_code == missing_code) sentinel_key_code = push_rep(row);
            return sentinel_key_code;
        }
        uint64_t mask = cap - 1;
        HashSlot* table = slots->data();
        uint64_t pos = mix64(val) & mask;
        for (;;) {
            const uint64_t existing = table[pos].key;
            if (existing == val) return table[pos].code;
            if (existing == kSentinelKey) break;
            pos = (pos + 1) & mask;
        }
        const uint64_t assigned = push_rep(row);
        table[pos] = {val, assigned};
        ++table_entries;
        if (table_entries * 2 >= cap) grow_table();
        return assigned;
    };

    auto handle_missing = [&](uint64_t row) -> uint64_t {
        if (encode_nulls) {
            if (null_key_code == missing_code) null_key_code = push_rep(row);
            return null_key_code;
        }
        ++missing;
        return missing_code;
    };

    auto extract_value = [&](const uint8_t* ptr, uint64_t& out_val) noexcept -> bool {
        if constexpr (Width == 2) {
            uint16_t v;
            std::memcpy(&v, ptr, 2);
            out_val = v;
            return true;
        } else if constexpr (Width == 4) {
            uint32_t v;
            std::memcpy(&v, ptr, 4);
            if constexpr (IsFloat && NanMissing) {
                if ((v & 0x7fffffffu) > 0x7f800000u) return false;
                if (v == 0x80000000u) v = 0;
            }
            out_val = v;
            return true;
        } else {
            uint64_t v;
            std::memcpy(&v, ptr, 8);
            if constexpr (IsFloat && NanMissing) {
                if ((v & 0x7fffffffffffffffull) > 0x7ff0000000000000ull) return false;
                if (v == 0x8000000000000000ull) v = 0;
            }
            out_val = v;
            return true;
        }
    };

    for (const auto& c : resolved.chunks()) {
        const uint64_t len = c.end - c.begin;
        if (!c.validity) {
            for (uint64_t i = 0; i < len; ++i) {
                const uint64_t row = c.begin + i;
                uint64_t val = 0;
                if (!extract_value(c.values + i * Width, val)) {
                    codes_ptr[row] = handle_missing(row);
                } else {
                    codes_ptr[row] = lookup_or_insert(val, row);
                }
            }
        } else {
            for (uint64_t i = 0; i < len; ++i) {
                const uint64_t row = c.begin + i;
                if (!cpu::bit(c.validity, i)) {
                    codes_ptr[row] = handle_missing(row);
                    continue;
                }
                uint64_t val = 0;
                if (!extract_value(c.values + i * Width, val)) {
                    codes_ptr[row] = handle_missing(row);
                } else {
                    codes_ptr[row] = lookup_or_insert(val, row);
                }
            }
        }
    }

    slots.reset();
    result.representatives = std::make_unique<UninitializedScratch<uint64_t>>(context, uniques);
    if (uniques)
        std::memcpy(result.representatives->data(), reps_buf->data(), static_cast<size_t>(uniques * sizeof(uint64_t)));
    reps_buf.reset();
    result.uniques = uniques;
    result.missing = missing;
}

bool try_factorize_single(ma_context* context, const Keys& keys, uint64_t count,
                          const ma_factorize_options& options, Factorization& result) {
    if (keys.identity.size() != 1) return false;
    const Key& key = keys.identity[0];
    if (count == 0) {
        result.codes = std::make_unique<UninitializedScratch<uint64_t>>(context, 0);
        result.representatives = std::make_unique<UninitializedScratch<uint64_t>>(context, 0);
        result.uniques = 0;
        result.missing = 0;
        return true;
    }
    const bool encode_nulls = options.null_policy == MA_FACTORIZE_NULLS_ENCODE;
    if (key.spec.kind == Kind::Null) {
        result.codes = std::make_unique<UninitializedScratch<uint64_t>>(context, count);
        uint64_t* codes_ptr = result.codes->data();
        if (encode_nulls) {
            parallel::parallel_for(count, 65536, [&](unsigned, uint64_t begin, uint64_t end) {
                std::memset(codes_ptr + begin, 0, static_cast<size_t>((end - begin) * sizeof(uint64_t)));
            });
            result.representatives = std::make_unique<UninitializedScratch<uint64_t>>(context, 1);
            (*result.representatives)[0] = 0;
            result.uniques = 1;
            result.missing = 0;
        } else {
            parallel::parallel_for(count, 65536, [&](unsigned, uint64_t begin, uint64_t end) {
                std::memset(codes_ptr + begin, 0xFF, static_cast<size_t>((end - begin) * sizeof(uint64_t)));
            });
            result.representatives = std::make_unique<UninitializedScratch<uint64_t>>(context, 0);
            result.uniques = 0;
            result.missing = count;
        }
        return true;
    }
    if (key.spec.kind != Kind::Fixed) return false;

    const uint64_t width = key.spec.width;
    if (key.spec.transform == Transform::Boolean) {
        ResolvedRows resolved(context, key.rows);
        result.codes = std::make_unique<UninitializedScratch<uint64_t>>(context, count);
        uint64_t* codes_ptr = result.codes->data();
        std::array<int32_t, 3> lut{-1, -1, -1};
        std::array<uint64_t, 3> reps_buf{};
        uint64_t uniques = 0, missing = 0;
        for (const auto& c : resolved.chunks()) {
            const uint64_t len = c.end - c.begin;
            if (!c.validity) {
                for (uint64_t i = 0; i < len; ++i) {
                    const unsigned b = cpu::bit(c.values, i) ? 1u : 0u;
                    int32_t code = lut[b];
                    if (code < 0) {
                        code = static_cast<int32_t>(uniques);
                        lut[b] = code;
                        reps_buf[uniques++] = c.begin + i;
                    }
                    codes_ptr[c.begin + i] = static_cast<uint64_t>(code);
                }
            } else {
                for (uint64_t i = 0; i < len; ++i) {
                    const uint64_t row = c.begin + i;
                    if (!cpu::bit(c.validity, i)) {
                        if (encode_nulls) {
                            int32_t code = lut[2];
                            if (code < 0) {
                                code = static_cast<int32_t>(uniques);
                                lut[2] = code;
                                reps_buf[uniques++] = row;
                            }
                            codes_ptr[row] = static_cast<uint64_t>(code);
                        } else {
                            codes_ptr[row] = missing_code;
                            ++missing;
                        }
                        continue;
                    }
                    const unsigned b = cpu::bit(c.values, i) ? 1u : 0u;
                    int32_t code = lut[b];
                    if (code < 0) {
                        code = static_cast<int32_t>(uniques);
                        lut[b] = code;
                        reps_buf[uniques++] = row;
                    }
                    codes_ptr[row] = static_cast<uint64_t>(code);
                }
            }
        }
        result.representatives = std::make_unique<UninitializedScratch<uint64_t>>(context, uniques);
        for (uint64_t i = 0; i < uniques; ++i) (*result.representatives)[i] = reps_buf[i];
        result.uniques = uniques;
        result.missing = missing;
        if (options.order == MA_FACTORIZE_SORTED) sort_and_remap_representatives(context, keys, count, result);
        return true;
    }

    if (width == 1) {
        ResolvedRows resolved(context, key.rows);
        result.codes = std::make_unique<UninitializedScratch<uint64_t>>(context, count);
        uint64_t* codes_ptr = result.codes->data();
        std::array<int32_t, 257> lut;
        lut.fill(-1);
        std::array<uint64_t, 257> reps_buf{};
        uint64_t uniques = 0, missing = 0;
        for (const auto& c : resolved.chunks()) {
            const uint64_t len = c.end - c.begin;
            if (!c.validity) {
                for (uint64_t i = 0; i < len; ++i) {
                    const unsigned b = c.values[i];
                    int32_t code = lut[b];
                    if (code < 0) {
                        code = static_cast<int32_t>(uniques);
                        lut[b] = code;
                        reps_buf[uniques++] = c.begin + i;
                    }
                    codes_ptr[c.begin + i] = static_cast<uint64_t>(code);
                }
            } else {
                for (uint64_t i = 0; i < len; ++i) {
                    const uint64_t row = c.begin + i;
                    if (!cpu::bit(c.validity, i)) {
                        if (encode_nulls) {
                            int32_t code = lut[256];
                            if (code < 0) {
                                code = static_cast<int32_t>(uniques);
                                lut[256] = code;
                                reps_buf[uniques++] = row;
                            }
                            codes_ptr[row] = static_cast<uint64_t>(code);
                        } else {
                            codes_ptr[row] = missing_code;
                            ++missing;
                        }
                        continue;
                    }
                    const unsigned b = c.values[i];
                    int32_t code = lut[b];
                    if (code < 0) {
                        code = static_cast<int32_t>(uniques);
                        lut[b] = code;
                        reps_buf[uniques++] = row;
                    }
                    codes_ptr[row] = static_cast<uint64_t>(code);
                }
            }
        }
        result.representatives = std::make_unique<UninitializedScratch<uint64_t>>(context, uniques);
        if (uniques)
            std::memcpy(result.representatives->data(), reps_buf.data(), static_cast<size_t>(uniques * sizeof(uint64_t)));
        result.uniques = uniques;
        result.missing = missing;
        if (options.order == MA_FACTORIZE_SORTED) sort_and_remap_representatives(context, keys, count, result);
        return true;
    }

    if (width != 2 && width != 4 && width != 8) return false;

    ResolvedRows resolved(context, key.rows);
    if (width == 2 && count >= 16384) {
        try {
            result.codes = std::make_unique<UninitializedScratch<uint64_t>>(context, count);
            uint64_t* codes_ptr = result.codes->data();
            auto lut = std::make_unique<UninitializedScratch<int32_t>>(context, 65536);
            std::memset(lut->data(), 0xFF, 65536 * sizeof(int32_t));
            int32_t* lut_ptr = lut->data();
            auto reps_buf = std::make_unique<UninitializedScratch<uint64_t>>(context, std::min<uint64_t>(count, 65537));
            uint64_t* reps_ptr = reps_buf->data();
            int32_t null_code = -1;
            uint64_t uniques = 0, missing = 0;
            for (const auto& c : resolved.chunks()) {
                const uint64_t len = c.end - c.begin;
                if (!c.validity) {
                    for (uint64_t i = 0; i < len; ++i) {
                        uint16_t v;
                        std::memcpy(&v, c.values + i * 2, 2);
                        int32_t code = lut_ptr[v];
                        if (code < 0) {
                            code = static_cast<int32_t>(uniques);
                            lut_ptr[v] = code;
                            reps_ptr[uniques++] = c.begin + i;
                        }
                        codes_ptr[c.begin + i] = static_cast<uint64_t>(code);
                    }
                } else {
                    for (uint64_t i = 0; i < len; ++i) {
                        const uint64_t row = c.begin + i;
                        if (!cpu::bit(c.validity, i)) {
                            if (encode_nulls) {
                                if (null_code < 0) {
                                    null_code = static_cast<int32_t>(uniques);
                                    reps_ptr[uniques++] = row;
                                }
                                codes_ptr[row] = static_cast<uint64_t>(null_code);
                            } else {
                                codes_ptr[row] = missing_code;
                                ++missing;
                            }
                            continue;
                        }
                        uint16_t v;
                        std::memcpy(&v, c.values + i * 2, 2);
                        int32_t code = lut_ptr[v];
                        if (code < 0) {
                            code = static_cast<int32_t>(uniques);
                            lut_ptr[v] = code;
                            reps_ptr[uniques++] = row;
                        }
                        codes_ptr[row] = static_cast<uint64_t>(code);
                    }
                }
            }
            lut.reset();
            result.representatives = std::make_unique<UninitializedScratch<uint64_t>>(context, uniques);
            if (uniques)
                std::memcpy(result.representatives->data(), reps_ptr, static_cast<size_t>(uniques * sizeof(uint64_t)));
            reps_buf.reset();
            result.uniques = uniques;
            result.missing = missing;
        } catch (const Error& err) {
            if (err.status != MA_EOOM) throw;
            result = Factorization{};
            return false;
        }
        if (options.order == MA_FACTORIZE_SORTED) sort_and_remap_representatives(context, keys, count, result);
        return true;
    }

    try {
        result.codes = std::make_unique<UninitializedScratch<uint64_t>>(context, count);
        uint64_t* codes_ptr = result.codes->data();
        const bool is_float = key.spec.transform == Transform::Float;
        const bool nan_missing = key.floats == FloatMode::NanMissing;
        if (width == 2) {
            scan_hash_fixed<2, false, false>(context, resolved, count, encode_nulls, codes_ptr, result);
        } else if (width == 4) {
            if (is_float && nan_missing)
                scan_hash_fixed<4, true, true>(context, resolved, count, encode_nulls, codes_ptr, result);
            else
                scan_hash_fixed<4, false, false>(context, resolved, count, encode_nulls, codes_ptr, result);
        } else {
            if (is_float && nan_missing)
                scan_hash_fixed<8, true, true>(context, resolved, count, encode_nulls, codes_ptr, result);
            else
                scan_hash_fixed<8, false, false>(context, resolved, count, encode_nulls, codes_ptr, result);
        }
    } catch (const Error& err) {
        if (err.status != MA_EOOM) throw;
        result = Factorization{};
        return false;
    }
    if (options.order == MA_FACTORIZE_SORTED) sort_and_remap_representatives(context, keys, count, result);
    return true;
}

Factorization factorize_rows(ma_context* context, const Keys& keys, uint64_t count, const ma_factorize_options& options) {
    Factorization result;
    if (try_factorize_single(context, keys, count, options, result)) return result;

    const auto classes = classes_for(MA_NULLS_AT_END);
    result.codes = std::make_unique<UninitializedScratch<uint64_t>>(context, count);
    auto& codes = *result.codes;
    {
        UninitializedScratch<uint64_t> permutation(context, count), scratch(context, count);
        uint64_t* perm_ptr = permutation.data();
        parallel::parallel_for(count, 32768, [&](unsigned, uint64_t begin, uint64_t end) {
            std::iota(perm_ptr + begin, perm_ptr + end, begin);
        });
        for (auto key = keys.identity.rbegin(); key != keys.identity.rend(); ++key)
            sort_by(context, *key, classes, permutation.data(), scratch.data(), count, nullptr);
        Scratch<uint8_t> starts(context, count);
        std::unique_ptr<Scratch<uint8_t>> missing;
        if (options.null_policy != MA_FACTORIZE_NULLS_ENCODE) missing = std::make_unique<Scratch<uint8_t>>(context, count);
        if (count) starts[0] = 1;
        for (const auto& key : keys.identity)
            mark_changes(context, key, classes, permutation.data(), count, starts.data(), missing ? missing->data() : nullptr);
        // A missing tuple's record differs from every present one, so dropping
        // missing positions never merges two present groups.
        for (uint64_t position = 0; position < count; ++position) {
            const uint64_t row = permutation[position];
            if (missing && (*missing)[position]) {
                codes[row] = missing_code;
                ++result.missing;
                continue;
            }
            result.uniques += starts[position];
            codes[row] = result.uniques - 1;
        }
    }
    result.representatives = std::make_unique<UninitializedScratch<uint64_t>>(context, result.uniques);
    auto& representatives = *result.representatives;
    UninitializedScratch<uint64_t> remap(context, result.uniques);
    if (result.uniques)
        std::memset(remap.data(), 0xFF, static_cast<size_t>(result.uniques * sizeof(uint64_t)));
    // Scanning rows in order meets every group first at its earliest row.
    uint64_t next = 0;
    for (uint64_t row = 0; row < count; ++row) {
        const uint64_t group = codes[row];
        if (group == missing_code || remap[group] != missing_code) continue;
        remap[group] = next;
        representatives[next++] = row;
    }
    if (options.order == MA_FACTORIZE_SORTED) {
        // A stable comparator sort of first-occurrence representatives: ties keep that order.
        UninitializedScratch<uint64_t> scratch(context, result.uniques);
        for (auto key = keys.ordering.rbegin(); key != keys.ordering.rend(); ++key)
            sort_by(context, *key, classes, representatives.data(), scratch.data(), result.uniques, nullptr);
        for (uint64_t code = 0; code < result.uniques; ++code) remap[codes[representatives[code]]] = code;
    }
    uint64_t* codes_ptr = codes.data();
    const uint64_t* remap_ptr = remap.data();
    parallel::parallel_for(count, 32768, [&](unsigned, uint64_t begin, uint64_t end) {
        for (uint64_t row = begin; row < end; ++row) {
            if (codes_ptr[row] != missing_code) codes_ptr[row] = remap_ptr[codes_ptr[row]];
        }
    });
    return result;
}

// int64 codes: MASK leaves missing rows null; SENTINEL writes -1.
std::shared_ptr<const ArrayData> codes_array(ma_context* context, const Factorization& factors, uint64_t count,
                                             uint32_t null_policy) {
    const bool masked = null_policy == MA_FACTORIZE_NULLS_MASK && factors.missing;
    const uint64_t bytes = multiply(count, sizeof(int64_t), "code output size overflow");
    const uint64_t validity_bytes = masked ? cpu::bitmap_bytes(count) : 0;
    uint64_t capacity = bytes ? padded_capacity(bytes, context) : 0;
    if (validity_bytes) capacity = add(capacity, padded_capacity(validity_bytes, context), "code capacity overflow");
    auto reservation = reserve(context, capacity);
    BufferPtr values, validity;
    if (bytes) values = allocate_reserved(context, reservation, bytes, Fill::unfilled);
    if (validity_bytes) validity = allocate_reserved(context, reservation, validity_bytes, Fill::unfilled);
    if (count > 0) {
        uint8_t* val_ptr = mutable_data(values.get());
        uint8_t* valid_ptr = validity ? mutable_data(validity.get()) : nullptr;
        const uint64_t* src_codes = factors.codes->data();
        const int64_t missing_fill = null_policy == MA_FACTORIZE_NULLS_SENTINEL ? int64_t{-1} : int64_t{0};
        if (!factors.missing) {
            parallel::parallel_for(count, 65536, [&](unsigned, uint64_t begin, uint64_t end) {
                std::memcpy(val_ptr + begin * 8, src_codes + begin,
                            static_cast<size_t>((end - begin) * sizeof(uint64_t)));
            });
        } else {
            parallel::parallel_ranges(count, 32768, 64, [&](unsigned, uint64_t begin, uint64_t end) {
                for (uint64_t base = begin; base < end; base += 64) {
                    const auto block = static_cast<unsigned>(std::min<uint64_t>(64, end - base));
                    uint64_t valid_word = 0;
                    for (unsigned lane = 0; lane < block; ++lane) {
                        const uint64_t code = src_codes[base + lane];
                        if (code == missing_code) {
                            std::memcpy(val_ptr + (base + lane) * 8, &missing_fill, 8);
                        } else {
                            std::memcpy(val_ptr + (base + lane) * 8, &code, 8);
                            valid_word |= uint64_t{1} << lane;
                        }
                    }
                    if (valid_ptr) {
                        const size_t nbytes = block == 64 ? 8u : static_cast<size_t>((block + 7) / 8);
                        std::memcpy(valid_ptr + (base / 64) * 8, &valid_word, nbytes);
                    }
                }
            });
        }
    }
    Schema type;
    type.format = "l";
    type.layout = {LayoutKind::Fixed, 8};
    return result_array(context, result_schema(type, null_policy == MA_FACTORIZE_NULLS_MASK ? ARROW_FLAG_NULLABLE : 0),
                        count, masked ? factors.missing : 0, std::move(validity), std::move(values));
}
std::shared_ptr<const ArrayData> positions_array(ma_context* context, const UninitializedScratch<uint64_t>& rows,
                                                 uint64_t count) {
    const uint64_t bytes = multiply(count, sizeof(uint64_t), "position output size overflow");
    BufferPtr values;
    if (bytes) {
        auto reservation = reserve(context, padded_capacity(bytes, context));
        values = allocate_reserved(context, reservation, bytes, Fill::unfilled);
        std::memcpy(mutable_data(values.get()), rows.data(), static_cast<size_t>(bytes));
    }
    Schema type;
    type.format = "L";
    type.layout = {LayoutKind::Fixed, 8};
    return result_array(context, result_schema(type, 0), count, 0, nullptr, std::move(values));
}

struct Factorized {
    ColumnPtr codes, representatives;
    std::shared_ptr<const ArrayData> positions;
    uint64_t uniques;
};
Factorized factorize_with_keys(ma_context* context, const Keys& keys, uint64_t count,
                               const ma_factorize_options& options) {
    const auto factors = factorize_rows(context, keys, count, options);
    Factorized result;
    result.codes = make_column(context, codes_array(context, factors, count, options.null_policy));
    result.positions = positions_array(context, *factors.representatives, factors.uniques);
    result.representatives = make_column(context, result.positions);
    result.uniques = factors.uniques;
    return result;
}

// Distinct, in-range column indices of a table; at least one.
std::vector<size_t> column_list(const TableView& table, const int64_t* columns, int64_t count) {
    if (count <= 0 || !columns) throw Error(MA_EINVAL, "table operation requires one or more columns");
    std::vector<size_t> result;
    std::vector<bool> seen(table.columns.size());
    for (int64_t index = 0; index < count; ++index) {
        if (columns[index] < 0 || static_cast<uint64_t>(columns[index]) >= table.columns.size())
            throw Error(MA_EINVAL, "column index outside table");
        const auto column = static_cast<size_t>(columns[index]);
        if (seen[column]) throw Error(MA_EINVAL, "column listed more than once");
        seen[column] = true;
        result.push_back(column);
    }
    return result;
}
// The table with some columns replaced; unchanged columns are shared.
TablePtr derived_table(ma_context* context, const TableView& source, std::vector<ChunkedPtr> replaced) {
    auto root = std::make_shared<Schema>(*source.schema);
    std::vector<ChunkedPtr> columns;
    for (size_t index = 0; index < replaced.size(); ++index) {
        if (replaced[index]) {
            root->children[index] = chunked_data(replaced[index].get(), context).schema;
            columns.push_back(std::move(replaced[index]));
        } else {
            auto* handle = (*source.handles)[index].get();
            ma_chunked_retain(handle);
            columns.emplace_back(handle);
        }
    }
    return make_table(context, std::move(root), std::move(columns), source.rows, {});
}

// Arrow's dictionary field: int32 indices carry the field; the value field is anonymous.
std::shared_ptr<const Schema> encoded_schema(const Schema& field) {
    auto values = std::make_shared<Schema>();
    values->format = field.format;
    values->layout = field.layout;
    values->children = field.children;
    values->name = "";
    values->flags = ARROW_FLAG_NULLABLE;
    auto result = std::make_shared<Schema>();
    result->format = "i";
    result->layout = {LayoutKind::Fixed, 4};
    result->name = field.name;
    result->metadata = field.metadata;
    result->flags = field.flags & ~ARROW_FLAG_DICTIONARY_ORDERED;
    result->dictionary = std::move(values);
    return result;
}
void check_encodable(const Schema& schema, const ma_factorize_options& options) {
    if (schema.dictionary) {
        if (options.order != MA_FACTORIZE_FIRST)
            throw Error(MA_ENOTSUP, "sorted re-encoding of a dictionary needs dictionary unification");
        return;
    }
    identity_spec_of(schema);
    if (options.order == MA_FACTORIZE_SORTED) spec_of(schema);
}
std::shared_ptr<const ArrayData> indices_chunk(ma_context* context, const std::shared_ptr<const Schema>& schema,
                                               const Factorization& factors, uint64_t begin, uint64_t length,
                                               const std::shared_ptr<const ArrayData>& dictionary) {
    const uint64_t* src_codes = factors.codes->data() + begin;
    uint64_t nulls = 0;
    if (factors.missing) {
        std::array<uint64_t, parallel::max_lanes> partials{};
        const unsigned lanes = parallel::parallel_for(length, 65536, [&](unsigned lane, uint64_t b, uint64_t e) {
            uint64_t local_nulls = 0;
            for (uint64_t i = b; i < e; ++i) local_nulls += src_codes[i] == missing_code;
            partials[lane] = local_nulls;
        });
        for (unsigned lane = 0; lane < lanes; ++lane) nulls += partials[lane];
    }
    const uint64_t bytes = multiply(length, sizeof(int32_t), "index output size overflow");
    const uint64_t validity_bytes = nulls ? cpu::bitmap_bytes(length) : 0;
    uint64_t capacity = bytes ? padded_capacity(bytes, context) : 0;
    if (validity_bytes) capacity = add(capacity, padded_capacity(validity_bytes, context), "index capacity overflow");
    auto reservation = reserve(context, capacity);
    BufferPtr values, validity;
    if (bytes) values = allocate_reserved(context, reservation, bytes, Fill::unfilled);
    if (validity_bytes) validity = allocate_reserved(context, reservation, validity_bytes, Fill::unfilled);
    if (length > 0) {
        uint8_t* val_ptr = mutable_data(values.get());
        uint8_t* valid_ptr = validity ? mutable_data(validity.get()) : nullptr;
        parallel::parallel_ranges(length, 32768, 64, [&](unsigned, uint64_t b, uint64_t e) {
            for (uint64_t base = b; base < e; base += 64) {
                const auto block = static_cast<unsigned>(std::min<uint64_t>(64, e - base));
                uint64_t valid_word = 0;
                for (unsigned lane = 0; lane < block; ++lane) {
                    const uint64_t code = src_codes[base + lane];
                    int32_t index = 0;
                    if (code != missing_code) {
                        index = static_cast<int32_t>(code);
                        valid_word |= uint64_t{1} << lane;
                    }
                    std::memcpy(val_ptr + (base + lane) * 4, &index, 4);
                }
                if (valid_ptr) {
                    const size_t nbytes = block == 64 ? 8u : static_cast<size_t>((block + 7) / 8);
                    std::memcpy(valid_ptr + (base / 64) * 8, &valid_word, nbytes);
                }
            }
        });
    }
    auto result = std::make_shared<ArrayData>();
    result->schema = schema;
    result->length = static_cast<int64_t>(length);
    result->null_count = static_cast<int64_t>(nulls);
    result->copied_bytes = bytes + validity_bytes;
    result->owned_capacity_bytes = add(capacity, dictionary->owned_capacity_bytes, "index capacity overflow");
    result->normalized_empty_arrays = length == 0;
    result->buffers.emplace_back(std::move(validity));
    result->buffers.emplace_back(std::move(values));
    result->dictionary = dictionary;
    return result;
}
// The encoded chunks of values, one per input chunk, sharing one dictionary.
ChunkedPtr encode(ma_context* context, const ChunkedView& values, const ma_factorize_options& options) {
    if (values.schema->dictionary) return make_chunked(context, values.schema, *values.chunks); // unchanged, as PyArrow 20
    const uint64_t count = rows_of(values).length();
    const auto factors = factorize_rows(context, keys_for({&values}, options), count, options);
    if (factors.uniques > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
        throw Error(MA_EOVERFLOW, "dictionary needs more than INT32_MAX entries");
    const auto schema = encoded_schema(*values.schema);
    std::shared_ptr<const ArrayData> dictionary;
    if (values.schema->layout.kind == LayoutKind::Null && options.null_policy == MA_FACTORIZE_NULLS_MASK && count) {
        // Pinned to PyArrow 20: a non-empty null array encodes against a one-entry null dictionary.
        auto entry = std::make_shared<ArrayData>();
        entry->schema = schema->dictionary;
        entry->length = entry->null_count = 1;
        dictionary = std::move(entry);
    } else {
        dictionary = take_rows(context, values, *positions_array(context, *factors.representatives, factors.uniques),
                               schema->dictionary, false);
    }
    std::vector<std::shared_ptr<const ArrayData>> chunks;
    chunks.reserve(values.chunks->size());
    for (size_t index = 0; index < values.chunks->size(); ++index)
        chunks.push_back(indices_chunk(context, schema, factors, static_cast<uint64_t>((*values.offsets)[index]),
                                       static_cast<uint64_t>((*values.chunks)[index]->length), dictionary));
    return make_chunked(context, schema, std::move(chunks));
}

std::optional<std::vector<char>> merged_metadata(const std::optional<std::vector<char>>& first,
                                                 const std::optional<std::vector<char>>& second) {
    if (!first) return second;
    if (!second) return first;
    int32_t left, right;
    std::memcpy(&left, first->data(), sizeof(left));
    std::memcpy(&right, second->data(), sizeof(right));
    if (static_cast<uint64_t>(left) + static_cast<uint64_t>(right) > schema_max_metadata_pairs ||
        first->size() + second->size() - sizeof(int32_t) > schema_max_metadata_bytes)
        throw Error(MA_EINVAL, "decoded field metadata exceeds the schema limit");
    std::vector<char> result(sizeof(int32_t));
    const int32_t pairs = left + right;
    std::memcpy(result.data(), &pairs, sizeof(pairs));
    result.insert(result.end(), first->begin() + sizeof(int32_t), first->end());
    result.insert(result.end(), second->begin() + sizeof(int32_t), second->end());
    return result;
}
// The value field under the dictionary field's name, nullability and metadata.
std::shared_ptr<const Schema> decoded_schema(const Schema& field) {
    if (!field.dictionary) throw Error(MA_EINVAL, "dictionary decode requires a dictionary column");
    auto result = std::make_shared<Schema>(*field.dictionary);
    result->name = field.name;
    result->flags = field.flags & ~ARROW_FLAG_DICTIONARY_ORDERED;
    result->metadata = merged_metadata(field.metadata, field.dictionary->metadata);
    return result;
}
std::shared_ptr<const ArrayData> decode_chunk(ma_context* context, const std::shared_ptr<const ArrayData>& chunk,
                                              const std::shared_ptr<const Schema>& schema) {
    if (!chunk->dictionary) throw Error(MA_EBACKEND, "internal dictionary array has no dictionary");
    // The chunk's own indices, read as a plain integer column.
    auto index_type = std::make_shared<Schema>();
    index_type->format = chunk->schema->format;
    index_type->layout = chunk->schema->layout;
    auto indices = std::make_shared<ArrayData>(*chunk);
    indices->schema = std::move(index_type);
    indices->dictionary = nullptr;
    std::vector<std::shared_ptr<const ArrayData>> dictionaries{chunk->dictionary};
    std::vector<int64_t> offsets{0, chunk->dictionary->length};
    const ChunkedView values{chunk->dictionary->schema, &dictionaries, &offsets};
    return take_rows(context, values, *indices, schema, true);
}
ChunkedPtr decode(ma_context* context, const ChunkedView& values) {
    const auto schema = decoded_schema(*values.schema);
    std::vector<std::shared_ptr<const ArrayData>> chunks;
    chunks.reserve(values.chunks->size());
    for (const auto& chunk : *values.chunks) chunks.push_back(decode_chunk(context, chunk, schema));
    return make_chunked(context, schema, std::move(chunks));
}
} // namespace

extern "C" {
ma_status ma_column_factorize(ma_context* context, const ma_column* column, const ma_factorize_options* options,
                              ma_execution execution, ma_factorize_result* out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "factorize output pointer is null");
        check_execution(execution);
        const auto settings = options_of(options, false);
        const OneChunk source(column_data(column, context));
        const auto count = static_cast<uint64_t>(source.offsets[1]);
        const auto parsed_keys = keys_for({&source.view}, settings);
        policy::Workload workload{policy::OpKind::Factorize, count, 0, 1};
        policy::inspect_array(*source.chunks[0], workload);
        if (policy::resolve_execution(context, execution, workload)) {
            try {
                GpuOperationScope gpu_scope(context, true);
                auto result = gpu::factorize_table(context, {&source.view}, count, settings);
                const OneChunk rep_one(result.positions);
                auto taken = gpu::take(context, {source.view}, count, rep_one.view, false);
                flush_async_gpu(context);
                auto uniques = make_column(context, std::move(taken[0][0]));
                *out = {result.codes.release(), uniques.release(), result.representatives.release(),
                        static_cast<int64_t>(result.uniques)};
                gpu_scope.complete();
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }
        auto result = factorize_with_keys(context, parsed_keys, count, settings);
        auto uniques = make_column(context, take_rows(context, source.view, *result.positions, source.view.schema, false));
        *out = {result.codes.release(), uniques.release(), result.representatives.release(),
                static_cast<int64_t>(result.uniques)};
    });
}
ma_status ma_chunked_factorize(ma_context* context, const ma_chunked_column* column, const ma_factorize_options* options,
                               ma_execution execution, ma_factorize_result* out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "factorize output pointer is null");
        check_execution(execution);
        const auto settings = options_of(options, false);
        const auto source = chunked_data(column, context);
        const auto count = rows_of(source).length();
        const auto parsed_keys = keys_for({&source}, settings);
        policy::Workload workload{policy::OpKind::Factorize, count, 0, 1};
        policy::inspect_chunked(source, workload);
        if (policy::resolve_execution(context, execution, workload)) {
            try {
                GpuOperationScope gpu_scope(context, true);
                auto result = gpu::factorize_table(context, {&source}, count, settings);
                const OneChunk rep_one(result.positions);
                auto taken = gpu::take(context, {source}, count, rep_one.view, false);
                flush_async_gpu(context);
                auto uniques = make_column(context, std::move(taken[0][0]));
                *out = {result.codes.release(), uniques.release(), result.representatives.release(),
                        static_cast<int64_t>(result.uniques)};
                gpu_scope.complete();
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }
        auto result = factorize_with_keys(context, parsed_keys, count, settings);
        auto uniques = make_column(context, take_rows(context, source, *result.positions, source.schema, false));
        *out = {result.codes.release(), uniques.release(), result.representatives.release(),
                static_cast<int64_t>(result.uniques)};
    });
}
ma_status ma_table_factorize(ma_context* context, const ma_table* table, const int64_t* columns, int64_t num_columns,
                             const ma_factorize_options* options, ma_execution execution, ma_table_factorize_result* out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "factorize output pointer is null");
        check_execution(execution);
        const auto settings = options_of(options, false);
        const auto source = table_data(table, context);
        const auto listed = column_list(source, columns, num_columns);
        std::vector<const ChunkedView*> keys;
        keys.reserve(listed.size());
        for (const auto index : listed) keys.push_back(&source.columns[index]);
        const auto count = static_cast<uint64_t>(source.rows);
        const auto parsed_keys = keys_for(keys, settings);
        policy::Workload workload{policy::OpKind::Factorize, count, 0, static_cast<uint32_t>(keys.size())};
        for (const auto* key : keys) policy::inspect_chunked(*key, workload);
        if (policy::resolve_execution(context, execution, workload)) {
            try {
                GpuOperationScope gpu_scope(context, true);
                auto result = gpu::factorize_table(context, keys, count, settings);
                std::vector<ChunkedView> key_views;
                key_views.reserve(keys.size());
                for (const auto* key : keys) key_views.push_back(*key);
                const OneChunk rep_one(result.positions);
                auto taken = gpu::take(context, key_views, count, rep_one.view, false);
                flush_async_gpu(context);
                auto root = std::make_shared<Schema>();
                root->format = "+s";
                root->layout = {LayoutKind::Struct};
                std::vector<ChunkedPtr> uniques;
                uniques.reserve(keys.size());
                for (size_t i = 0; i < keys.size(); ++i) {
                    root->children.push_back(keys[i]->schema);
                    uniques.push_back(make_chunked(context, keys[i]->schema, {std::move(taken[i][0])}));
                }
                auto unique_table = make_table(context, std::move(root), std::move(uniques),
                                               static_cast<int64_t>(result.uniques), {});
                *out = {result.codes.release(), unique_table.release(), result.representatives.release(),
                        static_cast<int64_t>(result.uniques)};
                gpu_scope.complete();
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }
        auto result = factorize_with_keys(context, parsed_keys, count, settings);
        auto root = std::make_shared<Schema>();
        root->format = "+s";
        root->layout = {LayoutKind::Struct};
        std::vector<ChunkedPtr> uniques;
        for (const auto* key : keys) {
            root->children.push_back(key->schema);
            uniques.push_back(make_chunked(context, key->schema, {take_rows(context, *key, *result.positions, key->schema, false)}));
        }
        auto unique_table = make_table(context, std::move(root), std::move(uniques), static_cast<int64_t>(result.uniques), {});
        *out = {result.codes.release(), unique_table.release(), result.representatives.release(),
                static_cast<int64_t>(result.uniques)};
    });
}
ma_status ma_column_dictionary_encode(ma_context* context, const ma_column* column, const ma_factorize_options* options,
                                      ma_execution execution, ma_column** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "encode output pointer is null");
        cpu::require_cpu(execution);
        const auto settings = options_of(options, true);
        const OneChunk source(column_data(column, context));
        check_encodable(*source.view.schema, settings);
        const auto encoded = encode(context, source.view, settings);
        *out = make_column(context, (*chunked_data(encoded.get(), context).chunks)[0]).release();
    });
}
ma_status ma_chunked_dictionary_encode(ma_context* context, const ma_chunked_column* column,
                                       const ma_factorize_options* options, ma_execution execution,
                                       ma_chunked_column** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "encode output pointer is null");
        cpu::require_cpu(execution);
        const auto settings = options_of(options, true);
        const auto source = chunked_data(column, context);
        check_encodable(*source.schema, settings);
        *out = encode(context, source, settings).release();
    });
}
ma_status ma_table_dictionary_encode(ma_context* context, const ma_table* table, const int64_t* columns,
                                     int64_t num_columns, const ma_factorize_options* options, ma_execution execution,
                                     ma_table** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "encode output pointer is null");
        cpu::require_cpu(execution);
        const auto settings = options_of(options, true);
        const auto source = table_data(table, context);
        const auto listed = column_list(source, columns, num_columns);
        for (const auto index : listed) check_encodable(*source.columns[index].schema, settings);
        std::vector<ChunkedPtr> replaced(source.columns.size());
        for (const auto index : listed) replaced[index] = encode(context, source.columns[index], settings);
        *out = derived_table(context, source, std::move(replaced)).release();
    });
}
ma_status ma_column_dictionary_decode(ma_context* context, const ma_column* column, ma_execution execution,
                                      ma_column** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "decode output pointer is null");
        cpu::require_cpu(execution);
        const auto& data = column_data(column, context);
        auto result = make_column(context, decode_chunk(context, data, decoded_schema(*data->schema)));
        *out = result.release();
    });
}
ma_status ma_chunked_dictionary_decode(ma_context* context, const ma_chunked_column* column, ma_execution execution,
                                       ma_chunked_column** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "decode output pointer is null");
        cpu::require_cpu(execution);
        *out = decode(context, chunked_data(column, context)).release();
    });
}
ma_status ma_table_dictionary_decode(ma_context* context, const ma_table* table, const int64_t* columns,
                                     int64_t num_columns, ma_execution execution, ma_table** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "decode output pointer is null");
        cpu::require_cpu(execution);
        const auto source = table_data(table, context);
        const auto listed = column_list(source, columns, num_columns);
        for (const auto index : listed) decoded_schema(*source.columns[index].schema);
        std::vector<ChunkedPtr> replaced(source.columns.size());
        for (const auto index : listed) replaced[index] = decode(context, source.columns[index]);
        *out = derived_table(context, source, std::move(replaced)).release();
    });
}
} // extern "C"
