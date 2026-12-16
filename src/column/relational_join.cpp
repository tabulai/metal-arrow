#include "ma/detail/cpu.hpp"
#include "ma/detail/gpu.hpp"
#include "ma/detail/keys.hpp"
#include "ma/detail/options.hpp"
#include "ma/detail/parallel.hpp"
#include "ma/detail/policy.hpp"
#include "ma/detail/relational_join.hpp"
#include "../kernels/ma_relational_join.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

// This handle deliberately has no immutable column/Arrow export operation.
// Its sole buffer stays private to the writable consumer, and cannot return to
// the context's cache until the final lease is released.
struct ma_writable_buffer {
    std::atomic<uint64_t> refs{1};
    pid_t pid = getpid();
    ma_context* context;
    ma::detail::BufferPtr values;

    explicit ma_writable_buffer(ma_context* ctx) : context(ctx) { ma_context_retain(context); }
    ~ma_writable_buffer() {
        values.reset();
        ma_context_release(context);
    }
};

#if defined(MA_ENABLE_METAL)
#include "../runtime/gpu_scan_u32.hpp"
namespace ma::detail::gpu {
LookupBuffers left_lookup_i64_skip_dense(ma_context*, const ChunkedView& probe, const ChunkedView& build,
                                         const ChunkedView* payload, bool match_nulls, bool need_validity);
LookupBuffers multikey_unique_lookup(ma_context*, const std::vector<ChunkedView>& left_cols,
                                     const std::vector<ChunkedView>& right_cols,
                                     uint64_t probe_rows, uint64_t build_rows,
                                     bool match_nulls, bool need_validity);
MultimapJoinBuffers multikey_multimap_join(ma_context*, const std::vector<ChunkedView>& left_cols,
                                           const std::vector<ChunkedView>& right_cols,
                                           uint64_t probe_rows, uint64_t build_rows,
                                           uint32_t kind, bool match_nulls, uint64_t max_output_rows);
InnerGatherBuffers anti_gather_i32(ma_context*, const ChunkedView& probe, const ChunkedView& build,
                                   uint32_t cardinality, const std::vector<ChunkedView>& payloads,
                                   const uint32_t* sides, bool match_nulls);
InnerGatherBuffers inner_gather_i64(ma_context*, const ChunkedView& probe, const ChunkedView& build,
                                    const std::vector<ChunkedView>& payloads,
                                    const uint32_t* sides, bool match_nulls, bool invert_match = false);
void left_lookup_gather_multi(ma_context*, const ChunkedView& probe, const ChunkedView& build,
                              uint32_t key_width, uint64_t dense_slots,
                              const std::vector<ChunkedView>& payloads,
                              const std::vector<uint32_t>& fill_modes,
                              bool match_nulls, bool count_unmatched,
                              std::vector<BufferPtr>& out_values,
                              std::vector<BufferPtr>& out_validity,
                              std::vector<uint64_t>& out_nulls,
                              std::vector<uint8_t>& out_widened,
                              uint64_t& out_unmatched);
} // namespace ma::detail::gpu
#endif

namespace {
using namespace ma::detail;

constexpr uint64_t missing_code = std::numeric_limits<uint64_t>::max();

bool overlapping_outputs(const void* first, uint64_t first_size, const void* second, uint64_t second_size) {
    if (!first || !second || !first_size || !second_size) return false;
    const auto a = reinterpret_cast<uintptr_t>(first), b = reinterpret_cast<uintptr_t>(second);
    return a <= b ? b - a < first_size : a - b < second_size;
}

void check_status(ma_context* ctx, ma_status st) {
    if (st != MA_OK) {
        char buf[512]{};
        if (ma_context_error_copy(ctx, buf, sizeof(buf)) == MA_OK && buf[0])
            throw Error(st, buf);
        throw Error(st, "internal join call failed");
    }
}

BufferPtr output_buffer(ma_context* context, uint64_t bytes) {
    auto charge = reserve(context, padded_capacity(bytes, context));
    return allocate_reserved(context, charge, bytes, Fill::unfilled);
}

uint64_t total_nulls(const ChunkedView& col) {
    uint64_t n = 0;
    for (const auto& ch : *col.chunks) n += static_cast<uint64_t>(ch->null_count);
    return n;
}

bool gpu_selectable(const Schema& sc) {
    switch (sc.layout.kind) {
    case LayoutKind::Null:
    case LayoutKind::Boolean:
    case LayoutKind::Fixed:
    case LayoutKind::Binary:
        return true;
    case LayoutKind::List:
        return !sc.children.empty() && gpu_selectable(*sc.children[0]);
    case LayoutKind::Struct:
        return std::all_of(sc.children.begin(), sc.children.end(),
                           [](const auto& ch) { return gpu_selectable(*ch); });
    default:
        return false;
    }
}

std::optional<std::vector<char>> strip_pandas_metadata(const std::optional<std::vector<char>>& raw) {
    if (!raw || raw->size() < sizeof(int32_t)) return raw;
    int32_t count = 0;
    std::memcpy(&count, raw->data(), sizeof(count));
    if (count <= 0) return raw;
    std::vector<char> out(sizeof(int32_t));
    int32_t kept = 0;
    size_t pos = sizeof(int32_t);
    const size_t total = raw->size();
    bool removed_any = false;
    for (int32_t i = 0; i < count && pos + sizeof(int32_t) <= total; ++i) {
        int32_t klen = 0;
        std::memcpy(&klen, raw->data() + pos, sizeof(klen));
        if (klen < 0 || pos + sizeof(int32_t) + static_cast<size_t>(klen) + sizeof(int32_t) > total) return raw;
        const size_t kstart = pos + sizeof(int32_t);
        int32_t vlen = 0;
        std::memcpy(&vlen, raw->data() + kstart + static_cast<size_t>(klen), sizeof(vlen));
        const size_t entry_end = kstart + static_cast<size_t>(klen) + sizeof(int32_t) +
                                 static_cast<size_t>(std::max<int32_t>(0, vlen));
        if (vlen < 0 || entry_end > total) return raw;
        const std::string_view key(raw->data() + kstart, static_cast<size_t>(klen));
        if (key == "pandas" || key == "ma:left_fill" || key == "ma:skip_left_leases") {
            removed_any = true;
        } else {
            out.insert(out.end(), raw->begin() + static_cast<std::ptrdiff_t>(pos),
                       raw->begin() + static_cast<std::ptrdiff_t>(entry_end));
            ++kept;
        }
        pos = entry_end;
    }
    if (!removed_any) return raw;
    if (kept == 0) return std::nullopt;
    std::memcpy(out.data(), &kept, sizeof(kept));
    return out;
}

std::optional<std::string_view> find_metadata_value(const std::optional<std::vector<char>>& raw,
                                                    std::string_view target) {
    if (!raw || raw->size() < sizeof(int32_t)) return std::nullopt;
    int32_t count = 0;
    std::memcpy(&count, raw->data(), sizeof(count));
    if (count <= 0) return std::nullopt;
    size_t pos = sizeof(int32_t);
    const size_t total = raw->size();
    for (int32_t i = 0; i < count && pos + sizeof(int32_t) <= total; ++i) {
        int32_t klen = 0;
        std::memcpy(&klen, raw->data() + pos, sizeof(klen));
        if (klen < 0 || pos + sizeof(int32_t) + static_cast<size_t>(klen) + sizeof(int32_t) > total)
            return std::nullopt;
        const size_t kstart = pos + sizeof(int32_t);
        int32_t vlen = 0;
        std::memcpy(&vlen, raw->data() + kstart + static_cast<size_t>(klen), sizeof(vlen));
        const size_t vstart = kstart + static_cast<size_t>(klen) + sizeof(int32_t);
        if (vlen < 0 || vstart + static_cast<size_t>(vlen) > total) return std::nullopt;
        if (std::string_view(raw->data() + kstart, static_cast<size_t>(klen)) == target) {
            return std::string_view(raw->data() + vstart, static_cast<size_t>(vlen));
        }
        pos = vstart + static_cast<size_t>(vlen);
    }
    return std::nullopt;
}

ChunkedPtr rename_chunked_zero_copy(ma_context* ctx, const ChunkedView& src, ma_chunked_column* handle,
                                    const std::string& new_name) {
    if (handle && src.schema->name.has_value() && *src.schema->name == new_name) {
        ma_chunked_retain(handle);
        return ChunkedPtr(handle);
    }
    auto sc = std::make_shared<Schema>(*src.schema);
    sc->name = new_name;
    std::vector<std::shared_ptr<const ArrayData>> chunks;
    chunks.reserve(src.chunks->size());
    for (const auto& ch : *src.chunks) {
        auto copy = std::make_shared<ArrayData>(*ch);
        copy->schema = sc;
        chunks.push_back(std::move(copy));
    }
    return make_chunked(ctx, std::move(sc), std::move(chunks));
}

// ---- CPU lookup fast paths --------------------------------------------------

struct BuildRow {
    int64_t key, row;
};

struct HashLookupSlot {
    int64_t key;
    int32_t row;
    int32_t pad;
};

struct ResolvedKeyChunk {
    uint64_t begin;
    uint64_t end;
    const uint8_t* values;
    const uint8_t* validity;
};

inline uint64_t hash_u64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

std::vector<ResolvedKeyChunk> resolve_key_chunks(ma_context* context, const Rows& rows) {
    std::vector<ResolvedKeyChunk> out;
    out.reserve(rows.count);
    for (size_t chunk = 0; chunk < rows.count; ++chunk) {
        const auto& array = *rows.chunks[chunk];
        if (!array.length) continue;
        const auto start = static_cast<uint64_t>(rows.offsets[chunk]);
        const auto len = static_cast<uint64_t>(array.length);
        const uint8_t* validity = (!array.buffers.empty() && array.buffers[0] && array.null_count)
            ? read(array.buffers[0].get(), context).data
            : nullptr;
        const uint8_t* values = array.buffers.size() > 1 && array.buffers[1]
            ? read(array.buffers[1].get(), context).data
            : nullptr;
        out.push_back({start, start + len, values, validity});
    }
    return out;
}

template<class Visitor>
void visit_keys(ma_context* context, const Rows& rows, Visitor visit) {
    for (size_t chunk = 0; chunk < rows.count; ++chunk) {
        const auto& array = *rows.chunks[chunk];
        if (!array.length) continue;
        const uint8_t* validity = (!array.buffers.empty() && array.buffers[0] && array.null_count)
            ? read(array.buffers[0].get(), context).data
            : nullptr;
        const uint8_t* values = read(array.buffers[1].get(), context).data;
        visit(static_cast<uint64_t>(rows.offsets[chunk]), static_cast<uint64_t>(array.length), values, validity);
    }
}

inline int64_t load_key(const uint8_t* values, uint64_t index, uint32_t width = 8) noexcept {
    if (width == 4) {
        int32_t key;
        std::memcpy(&key, values + sizeof(key) * index, sizeof(key));
        return key;
    }
    int64_t key;
    std::memcpy(&key, values + sizeof(key) * index, sizeof(key));
    return key;
}

struct DenseRange {
    int64_t base;
    uint64_t slots;

    uint64_t offset(int64_t key) const noexcept {
        return static_cast<uint64_t>(key) - static_cast<uint64_t>(base);
    }
};

std::optional<DenseRange> dense_range(ma_context* context, const Rows& build) {
    const uint64_t rows = build.length();
    if (rows == 0) return DenseRange{0, 0};
    if (rows > UINT32_MAX) return std::nullopt;
    const uint64_t max_slots = std::min<uint64_t>(rows * 4, uint64_t{1} << 22);
    int64_t low = INT64_MAX, high = INT64_MIN;
    bool sparse = false;
    visit_keys(context, build, [&](uint64_t, uint64_t n, const uint8_t* values, const uint8_t* validity) {
        if (sparse) return;
        for (uint64_t first = 0; first < n; first += 512) {
            const auto end = std::min(n, first + 512);
            for (uint64_t i = first; i < end; ++i) {
                if (validity && !cpu::bit(validity, i)) continue;
                const auto key = load_key(values, i);
                low = std::min(low, key);
                high = std::max(high, key);
            }
            if (low <= high && static_cast<uint64_t>(high) - static_cast<uint64_t>(low) >= max_slots) {
                sparse = true;
                return;
            }
        }
    });
    if (sparse) return std::nullopt;
    const uint64_t span = low <= high ? static_cast<uint64_t>(high) - static_cast<uint64_t>(low) + 1 : 0;
    return DenseRange{low, span};
}

void pack_nonneg_validity(const int64_t* positions, uint64_t rows, uint8_t* bits) {
    parallel::parallel_ranges(rows, 65536, 64, [&](unsigned, uint64_t begin, uint64_t end) {
        uint64_t i = begin;
        for (; i + 64 <= end; i += 64) {
            uint64_t word = 0;
            for (unsigned b = 0; b < 64; ++b) {
                word |= static_cast<uint64_t>(positions[i + b] >= 0) << b;
            }
            std::memcpy(bits + (i / 8), &word, sizeof(word));
        }
        for (; i < end; i += 8) {
            uint8_t byte = 0;
            const auto n = static_cast<unsigned>(std::min<uint64_t>(8, end - i));
            for (unsigned b = 0; b < n; ++b) {
                byte |= static_cast<uint8_t>(positions[i + b] >= 0) << b;
            }
            bits[i / 8] = byte;
        }
    });
}

template<class Find>
gpu::LookupBuffers probe_positions(ma_context* context, const Rows& probe, int64_t null_row, Find find,
                                   uint32_t width = 8) {
    gpu::LookupBuffers result;
    const uint64_t rows = probe.length();
    if (!rows) return result;
    const auto chunks = resolve_key_chunks(context, probe);
    result.values = output_buffer(context, cpu::multiply(rows, 8, "left lookup size overflow"));
    auto* positions = reinterpret_cast<int64_t*>(mutable_data(result.values.get()));
    std::array<uint64_t, parallel::max_lanes> lane_missing{};
    parallel::parallel_for(rows, 16384, [&](unsigned lane, uint64_t begin, uint64_t end) {
        if (begin >= end) return;
        auto it = std::upper_bound(chunks.begin(), chunks.end(), begin,
                                   [](uint64_t pos, const ResolvedKeyChunk& c) { return pos < c.end; });
        uint64_t missing = 0;
        for (; it != chunks.end() && it->begin < end; ++it) {
            const uint64_t seg_begin = std::max(begin, it->begin);
            const uint64_t seg_end = std::min(end, it->end);
            const uint64_t local_start = seg_begin - it->begin;
            const uint64_t local_end = seg_end - it->begin;
            const uint8_t* values = it->values;
            const uint8_t* validity = it->validity;
            if (!validity) {
                for (uint64_t i = local_start; i < local_end; ++i) {
                    const int64_t match = find(load_key(values, i, width));
                    positions[it->begin + i] = match;
                    missing += match < 0;
                }
            } else {
                for (uint64_t i = local_start; i < local_end; ++i) {
                    const int64_t match = !cpu::bit(validity, i) ? null_row : find(load_key(values, i, width));
                    positions[it->begin + i] = match;
                    missing += match < 0;
                }
            }
        }
        lane_missing[lane] = missing;
    });
    for (uint64_t m : lane_missing) result.nulls += m;
    return result;
}

void finalize_lookup_validity(ma_context* context, gpu::LookupBuffers& result, uint64_t rows, bool need_validity) {
    if (rows && result.nulls && need_validity) {
        const auto* positions = reinterpret_cast<const int64_t*>(read(result.values.get(), context).data);
        result.validity = output_buffer(context, cpu::bitmap_bytes(rows));
        pack_nonneg_validity(positions, rows, mutable_data(result.validity.get()));
    }
}

gpu::LookupBuffers dense_lookup(ma_context* context, const Rows& probe, const Rows& build,
                                DenseRange range, bool match_nulls, bool need_validity = true) {
    gpu::LookupBuffers result;
    {
        Scratch<uint32_t> slots(context, range.slots);
        int64_t null_row = -1;
        visit_keys(context, build, [&](uint64_t start, uint64_t n, const uint8_t* values, const uint8_t* validity) {
            for (uint64_t i = 0; i < n; ++i) {
                if (validity && !cpu::bit(validity, i)) {
                    if (match_nulls) {
                        if (null_row >= 0) throw Error(MA_ENOTSUP, gpu::duplicate_lookup_key);
                        null_row = static_cast<int64_t>(start + i);
                    }
                } else {
                    auto& slot = slots[range.offset(load_key(values, i))];
                    if (slot) throw Error(MA_ENOTSUP, gpu::duplicate_lookup_key);
                    slot = static_cast<uint32_t>(start + i + 1);
                }
            }
        });
        const uint32_t* slot_ptr = slots.data();
        result = probe_positions(context, probe, null_row, [slot_ptr, range](int64_t key) noexcept -> int64_t {
            const auto offset = range.offset(key);
            return offset < range.slots ? static_cast<int64_t>(slot_ptr[offset]) - 1 : -1;
        });
    }
    finalize_lookup_validity(context, result, probe.length(), need_validity);
    return result;
}

gpu::LookupBuffers cpu_lookup(ma_context* context, const Rows& probe, const Rows& build,
                              bool match_nulls = true, bool need_validity = true) {
    const uint64_t build_rows = build.length();
    if (const auto range = dense_range(context, build)) {
        if (range->slots <= build_rows) {
            return dense_lookup(context, probe, build, *range, match_nulls, need_validity);
        }
        try {
            return dense_lookup(context, probe, build, *range, match_nulls, need_validity);
        } catch (const Error& err) {
            if (err.status != MA_EOOM) throw;
        }
    }

    if (build_rows <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        try {
            const uint64_t slots = std::bit_ceil(std::max<uint64_t>(build_rows * 2, 64));
            const uint64_t mask = slots - 1;
            gpu::LookupBuffers result;
            {
                UninitializedScratch<HashLookupSlot> ht(context, slots);
                std::memset(ht.data(), 0xFF, static_cast<size_t>(slots * sizeof(HashLookupSlot)));
                int64_t null_row = -1;
                visit_keys(context, build, [&](uint64_t start, uint64_t n, const uint8_t* values, const uint8_t* validity) {
                    for (uint64_t i = 0; i < n; ++i) {
                        if (validity && !cpu::bit(validity, i)) {
                            if (match_nulls) {
                                if (null_row >= 0) throw Error(MA_ENOTSUP, gpu::duplicate_lookup_key);
                                null_row = static_cast<int64_t>(start + i);
                            }
                            continue;
                        }
                        const int64_t key = load_key(values, i);
                        uint64_t idx = hash_u64(static_cast<uint64_t>(key)) & mask;
                        for (;;) {
                            auto& slot = ht[idx];
                            if (slot.row < 0) {
                                slot.key = key;
                                slot.row = static_cast<int32_t>(start + i);
                                break;
                            }
                            if (slot.key == key) throw Error(MA_ENOTSUP, gpu::duplicate_lookup_key);
                            idx = (idx + 1) & mask;
                        }
                    }
                });
                const HashLookupSlot* table = ht.data();
                result = probe_positions(context, probe, null_row, [table, mask](int64_t key) noexcept -> int64_t {
                    uint64_t idx = hash_u64(static_cast<uint64_t>(key)) & mask;
                    for (;;) {
                        const auto& slot = table[idx];
                        if (slot.row < 0) return -1;
                        if (slot.key == key) return slot.row;
                        idx = (idx + 1) & mask;
                    }
                });
            }
            finalize_lookup_validity(context, result, probe.length(), need_validity);
            return result;
        } catch (const Error& err) {
            if (err.status != MA_EOOM) throw;
        }
    }

    gpu::LookupBuffers result;
    {
        Scratch<BuildRow> entries(context, build_rows);
        uint64_t count = 0;
        int64_t null_row = -1;
        visit_keys(context, build, [&](uint64_t start, uint64_t n, const uint8_t* values, const uint8_t* validity) {
            for (uint64_t i = 0; i < n; ++i) {
                if (validity && !cpu::bit(validity, i)) {
                    if (match_nulls) {
                        if (null_row >= 0) throw Error(MA_ENOTSUP, gpu::duplicate_lookup_key);
                        null_row = static_cast<int64_t>(start + i);
                    }
                } else {
                    entries[count++] = {load_key(values, i), static_cast<int64_t>(start + i)};
                }
            }
        });
        if (count > 1) {
            std::sort(entries.data(), entries.data() + count, [](const BuildRow& a, const BuildRow& b) {
                return a.key < b.key;
            });
            for (uint64_t i = 1; i < count; ++i)
                if (entries[i].key == entries[i - 1].key) throw Error(MA_ENOTSUP, gpu::duplicate_lookup_key);
        }
        const BuildRow* begin = entries.data();
        const BuildRow* end = begin + count;
        result = probe_positions(context, probe, null_row, [begin, end](int64_t key) noexcept -> int64_t {
            const auto* found = std::lower_bound(begin, end, key, [](const BuildRow& x, int64_t value) {
                return x.key < value;
            });
            return found != end && found->key == key ? found->row : -1;
        });
    }
    finalize_lookup_validity(context, result, probe.length(), need_validity);
    return result;
}

gpu::LookupBuffers cpu_lookup_i32(ma_context* context, const Rows& probe, const Rows& build,
                                  uint32_t cardinality, bool match_nulls = true, bool need_validity = true) {
    gpu::LookupBuffers result;
    {
        Scratch<uint32_t> slots(context, cardinality);
        int64_t null_row = -1;
        bool duplicate = false, out_of_range = false;
        visit_keys(context, build, [&](uint64_t start, uint64_t n, const uint8_t* values, const uint8_t* validity) {
            for (uint64_t i = 0; i < n; ++i) {
                if (validity && !cpu::bit(validity, i)) {
                    if (match_nulls) {
                        duplicate |= null_row >= 0;
                        null_row = static_cast<int64_t>(start + i);
                    }
                    continue;
                }
                const auto key = load_key(values, i, 4);
                if (key < 0 || static_cast<uint64_t>(key) >= cardinality) {
                    out_of_range = true;
                    continue;
                }
                auto& slot = slots[key];
                duplicate |= slot != 0;
                slot = static_cast<uint32_t>(start + i + 1);
            }
        });
        if (duplicate) throw Error(MA_ENOTSUP, gpu::duplicate_lookup_key);
        if (out_of_range) throw Error(MA_ENOTSUP, gpu::bounded_lookup_key);
        const uint32_t* slot_ptr = slots.data();
        result = probe_positions(context, probe, null_row, [slot_ptr, cardinality](int64_t key) noexcept -> int64_t {
            return key >= 0 && static_cast<uint64_t>(key) < cardinality ? static_cast<int64_t>(slot_ptr[key]) - 1 : -1;
        }, 4);
    }
    finalize_lookup_validity(context, result, probe.length(), need_validity);
    return result;
}

// ---- Key compatibility & normalization --------------------------------------

enum class KeyDomain {
    SignedInt,
    UnsignedInt,
    Float,
    Utf8,
    Binary,
    Other
};

KeyDomain domain_of(const Schema& sc) {
    if (sc.layout.kind == LayoutKind::Fixed && sc.format.size() == 1) {
        switch (sc.format[0]) {
        case 'c': case 's': case 'i': case 'l': return KeyDomain::SignedInt;
        case 'C': case 'S': case 'I': case 'L': return KeyDomain::UnsignedInt;
        case 'f': case 'g': return KeyDomain::Float;
        default: break;
        }
    }
    if (sc.layout.kind == LayoutKind::Binary) {
        if (sc.format == "u" || sc.format == "U") return KeyDomain::Utf8;
        if (sc.format == "z" || sc.format == "Z") return KeyDomain::Binary;
    }
    return KeyDomain::Other;
}

void check_key_pair_compatible(const ChunkedView& lk, const ChunkedView& rk) {
    if (extension(*lk.schema) || extension(*rk.schema))
        throw Error(MA_ENOTSUP, "extension join keys are not supported");
    const Schema& ls = lk.schema->dictionary ? *lk.schema->dictionary : *lk.schema;
    const Schema& rs = rk.schema->dictionary ? *rk.schema->dictionary : *rk.schema;
    if (extension(ls) || extension(rs))
        throw Error(MA_ENOTSUP, "extension dictionary join keys are not supported");
    (void)identity_spec_of(ls);
    (void)identity_spec_of(rs);

    const auto ld = domain_of(ls), rd = domain_of(rs);
    if (ld != rd)
        throw Error(MA_ENOTSUP, "incompatible join key types");
    if (ld == KeyDomain::Other) {
        if (ls.format != rs.format || ls.layout != rs.layout || ls.children.size() != rs.children.size())
            throw Error(MA_ENOTSUP, "incompatible join key types");
    }
}

ChunkedPtr widen_numeric_chunks(ma_context* ctx, const ChunkedView& src, const std::string& target_fmt,
                                uint64_t target_w) {
    auto out_sc = std::make_shared<Schema>();
    out_sc->format = target_fmt;
    out_sc->layout = {LayoutKind::Fixed, target_w};
    out_sc->flags = src.schema->flags & ARROW_FLAG_NULLABLE;

    const auto src_d = domain_of(*src.schema);
    const uint64_t src_w = src.schema->layout.byte_width;

    std::vector<std::shared_ptr<const ArrayData>> chunks;
    chunks.reserve(src.chunks->size());
    for (const auto& ch : *src.chunks) {
        const auto len = static_cast<uint64_t>(ch->length);
        if (src.schema->format == target_fmt && src_w == target_w) {
            auto copy = std::make_shared<ArrayData>(*ch);
            copy->schema = out_sc;
            copy->copied_bytes = 0;
            copy->owned_capacity_bytes = 0;
            copy->normalized_empty_arrays = 0;
            chunks.push_back(std::move(copy));
            continue;
        }
        BufferPtr vals;
        if (len) {
            const uint64_t bytes = cpu::multiply(len, target_w, "widened key size overflow");
            auto res = reserve(ctx, padded_capacity(bytes, ctx));
            vals = allocate_reserved(ctx, res, bytes, Fill::zero);
            auto* dst = mutable_data(vals.get());
            const uint8_t* valid = ch->null_count ? read(ch->buffers[0].get(), ctx).data : nullptr;
            const uint8_t* raw = read(ch->buffers[1].get(), ctx).data;
            for (uint64_t i = 0; i < len; ++i) {
                if (valid && !cpu::bit(valid, i)) continue;
                if (src_d == KeyDomain::SignedInt) {
                    const int64_t v = signed_value(raw + i * src_w, src_w);
                    if (target_w == 4) {
                        const auto v32 = static_cast<int32_t>(v);
                        std::memcpy(dst + i * 4, &v32, 4);
                    } else {
                        std::memcpy(dst + i * 8, &v, 8);
                    }
                } else if (src_d == KeyDomain::UnsignedInt) {
                    const uint64_t v = unsigned_value(raw + i * src_w, src_w);
                    if (target_w == 4) {
                        const auto v32 = static_cast<uint32_t>(v);
                        std::memcpy(dst + i * 4, &v32, 4);
                    } else {
                        std::memcpy(dst + i * 8, &v, 8);
                    }
                } else {
                    float f32 = 0.0f;
                    std::memcpy(&f32, raw + i * 4, 4);
                    const double f64 = static_cast<double>(f32);
                    std::memcpy(dst + i * 8, &f64, 8);
                }
            }
        }
        SharedBuffer valid_buf = ch->null_count ? ch->buffers[0] : nullptr;
        auto arr = std::make_shared<ArrayData>();
        arr->schema = out_sc;
        arr->length = ch->length;
        arr->null_count = ch->null_count;
        arr->buffers = {std::move(valid_buf), std::move(vals)};
        chunks.push_back(std::move(arr));
    }
    return make_chunked(ctx, std::move(out_sc), std::move(chunks));
}

ChunkedPtr widen_binary_offsets(ma_context* ctx, const ChunkedView& src, const std::string& target_fmt) {
    auto out_sc = std::make_shared<Schema>();
    out_sc->format = target_fmt;
    out_sc->layout = {LayoutKind::Binary, 0, 8, 0};
    out_sc->flags = src.schema->flags & ARROW_FLAG_NULLABLE;

    std::vector<std::shared_ptr<const ArrayData>> chunks;
    chunks.reserve(src.chunks->size());
    for (const auto& ch : *src.chunks) {
        if (src.schema->format == target_fmt) {
            auto copy = std::make_shared<ArrayData>(*ch);
            copy->schema = out_sc;
            copy->copied_bytes = 0;
            copy->owned_capacity_bytes = 0;
            copy->normalized_empty_arrays = 0;
            chunks.push_back(std::move(copy));
            continue;
        }
        const auto len = static_cast<uint64_t>(ch->length);
        const uint64_t bytes = cpu::multiply(len + 1, sizeof(int64_t), "widened string offsets overflow");
        auto res = reserve(ctx, padded_capacity(bytes, ctx));
        auto offs = allocate_reserved(ctx, res, bytes, Fill::unfilled);
        auto* dst = reinterpret_cast<int64_t*>(mutable_data(offs.get()));
        if (len == 0) {
            dst[0] = 0;
        } else {
            const auto* src_offs = reinterpret_cast<const int32_t*>(read(ch->buffers[1].get(), ctx).data);
            for (uint64_t i = 0; i <= len; ++i) dst[i] = static_cast<int64_t>(src_offs[i]);
        }
        SharedBuffer valid_buf = ch->null_count ? ch->buffers[0] : nullptr;
        SharedBuffer data_buf = ch->buffers.size() > 2 ? ch->buffers[2] : nullptr;
        auto arr = std::make_shared<ArrayData>();
        arr->schema = out_sc;
        arr->length = ch->length;
        arr->null_count = ch->null_count;
        arr->buffers = {std::move(valid_buf), std::move(offs), std::move(data_buf)};
        chunks.push_back(std::move(arr));
    }
    return make_chunked(ctx, std::move(out_sc), std::move(chunks));
}

ChunkedPtr normalize_one_side(ma_context* ctx, const ChunkedView& col, ma_chunked_column* handle) {
    if (col.schema->dictionary) {
        ma_chunked_column* dec = nullptr;
        check_status(ctx, ma_chunked_dictionary_decode(ctx, handle, MA_EXECUTION_CPU, &dec));
        return ChunkedPtr(dec);
    }
    ma_chunked_retain(handle);
    return ChunkedPtr(handle);
}

std::pair<ChunkedPtr, ChunkedPtr> normalize_key_pair(ma_context* ctx, const ChunkedView& lk, ma_chunked_column* lh,
                                                     const ChunkedView& rk, ma_chunked_column* rh) {
    auto lp = normalize_one_side(ctx, lk, lh);
    auto rp = normalize_one_side(ctx, rk, rh);
    const auto lv = chunked_data(lp.get(), ctx);
    const auto rv = chunked_data(rp.get(), ctx);
    if (lv.schema->format == rv.schema->format) return {std::move(lp), std::move(rp)};

    const auto dom = domain_of(*lv.schema);
    if (dom == KeyDomain::SignedInt) {
        const uint64_t w = std::max<uint64_t>(4, std::max(lv.schema->layout.byte_width, rv.schema->layout.byte_width));
        const std::string fmt = w == 4 ? "i" : "l";
        return {widen_numeric_chunks(ctx, lv, fmt, w), widen_numeric_chunks(ctx, rv, fmt, w)};
    }
    if (dom == KeyDomain::UnsignedInt) {
        const uint64_t w = std::max<uint64_t>(4, std::max(lv.schema->layout.byte_width, rv.schema->layout.byte_width));
        const std::string fmt = w == 4 ? "I" : "L";
        return {widen_numeric_chunks(ctx, lv, fmt, w), widen_numeric_chunks(ctx, rv, fmt, w)};
    }
    if (dom == KeyDomain::Float) {
        return {widen_numeric_chunks(ctx, lv, "g", 8), widen_numeric_chunks(ctx, rv, "g", 8)};
    }
    if (dom == KeyDomain::Utf8) {
        return {widen_binary_offsets(ctx, lv, "U"), widen_binary_offsets(ctx, rv, "U")};
    }
    if (dom == KeyDomain::Binary) {
        return {widen_binary_offsets(ctx, lv, "Z"), widen_binary_offsets(ctx, rv, "Z")};
    }
    return {std::move(lp), std::move(rp)};
}

// Reinterprets plain uint32/uint64 as int32/int64 zero-copy for equality joins.
ChunkedPtr reinterpret_as_signed(ma_context* ctx, const ChunkedView& src) {
    auto sc = std::make_shared<Schema>();
    sc->format = src.schema->layout.byte_width == 4 ? "i" : "l";
    sc->layout = src.schema->layout;
    sc->flags = src.schema->flags & ARROW_FLAG_NULLABLE;
    std::vector<std::shared_ptr<const ArrayData>> chunks;
    chunks.reserve(src.chunks->size());
    for (const auto& ch : *src.chunks) {
        auto copy = std::make_shared<ArrayData>(*ch);
        copy->schema = sc;
        copy->copied_bytes = 0;
        copy->owned_capacity_bytes = 0;
        copy->normalized_empty_arrays = 0;
        chunks.push_back(std::move(copy));
    }
    return make_chunked(ctx, std::move(sc), std::move(chunks));
}

// Fast single-key alignment into plain int32 or int64 when possible.
struct FastSingleKey {
    ChunkedPtr left_holder, right_holder;
    ChunkedView left_view, right_view;
    uint32_t dense_i32_cardinality = 0; // >0 when int32 domain [0, card) is known
};

std::optional<FastSingleKey> try_align_single_integer_key(ma_context* ctx, const ChunkedView& lk, ma_chunked_column* lh,
                                                          const ChunkedView& rk, ma_chunked_column* rh) {
    if (lk.schema->dictionary || rk.schema->dictionary) return std::nullopt;
    const auto ld = domain_of(*lk.schema), rd = domain_of(*rk.schema);
    if (ld != rd || (ld != KeyDomain::SignedInt && ld != KeyDomain::UnsignedInt)) return std::nullopt;

    if (lk.schema->format == "i" && rk.schema->format == "i") {
        return FastSingleKey{nullptr, nullptr, lk, rk, 0};
    }
    if (lk.schema->format == "l" && rk.schema->format == "l") {
        return FastSingleKey{nullptr, nullptr, lk, rk, 0};
    }

    if (ld == KeyDomain::SignedInt) {
        const uint64_t w = std::max<uint64_t>(4, std::max(lk.schema->layout.byte_width, rk.schema->layout.byte_width));
        const std::string fmt = w == 4 ? "i" : "l";
        auto lp = widen_numeric_chunks(ctx, lk, fmt, w);
        auto rp = widen_numeric_chunks(ctx, rk, fmt, w);
        const auto lv = chunked_data(lp.get(), ctx);
        const auto rv = chunked_data(rp.get(), ctx);
        return FastSingleKey{std::move(lp), std::move(rp), lv, rv, 0};
    }

    // UnsignedInt: uint8/uint16 fit non-negative int32; uint32 fits non-negative int64;
    // uint64 equality is identical to int64 bit-pattern equality in sorted/hash lookup.
    const uint64_t max_w = std::max(lk.schema->layout.byte_width, rk.schema->layout.byte_width);
    if (max_w <= 2) {
        auto lp = widen_numeric_chunks(ctx, lk, "I", 4);
        auto rp = widen_numeric_chunks(ctx, rk, "I", 4);
        lp = reinterpret_as_signed(ctx, chunked_data(lp.get(), ctx));
        rp = reinterpret_as_signed(ctx, chunked_data(rp.get(), ctx));
        const auto lv = chunked_data(lp.get(), ctx);
        const auto rv = chunked_data(rp.get(), ctx);
        return FastSingleKey{std::move(lp), std::move(rp), lv, rv, max_w == 1 ? 256u : 65536u};
    }
    auto lp = widen_numeric_chunks(ctx, lk, "L", 8);
    auto rp = widen_numeric_chunks(ctx, rk, "L", 8);
    lp = reinterpret_as_signed(ctx, chunked_data(lp.get(), ctx));
    rp = reinterpret_as_signed(ctx, chunked_data(rp.get(), ctx));
    const auto lv = chunked_data(lp.get(), ctx);
    const auto rv = chunked_data(rp.get(), ctx);
    (void)lh;
    (void)rh;
    return FastSingleKey{std::move(lp), std::move(rp), lv, rv, 0};
}

std::optional<uint32_t> dense_i32_cardinality_of(ma_context* ctx, const ChunkedView& build, uint32_t preset) {
    if (preset > 0) return preset;
    const auto build_rows = rows_of(build);
    const uint64_t rrows = build_rows.length();
    if (rrows == 0) return 1u;
    const uint64_t max_card = std::min<uint64_t>(std::max<uint64_t>(65536u, 4 * rrows), uint64_t{1} << 31);
    const uint32_t limit = static_cast<uint32_t>(std::min<uint64_t>(max_card, uint64_t{std::numeric_limits<int32_t>::max()} + 1));
    const auto chunks = resolve_key_chunks(ctx, build_rows);
    std::atomic<bool> ok{true};
    int64_t high = -1;
    for (const auto& ch : chunks) {
        if (!ok.load(std::memory_order_relaxed)) return std::nullopt;
        const uint64_t n = ch.end - ch.begin;
        if (n == 0) continue;
        const bool aligned = (reinterpret_cast<uintptr_t>(ch.values) & (alignof(int32_t) - 1)) == 0;
        const auto* typed = aligned ? reinterpret_cast<const int32_t*>(ch.values) : nullptr;
        const uint8_t* raw = ch.values;
        const uint8_t* validity = ch.validity;
        const unsigned lanes = parallel::choose_lanes(n, 32768);
        std::array<int64_t, parallel::max_lanes> lane_high{};
        lane_high.fill(-1);
        auto scan_range = [&](unsigned lane, uint64_t begin, uint64_t end) {
            int64_t local_high = -1;
            constexpr uint64_t block = 4096;
            for (uint64_t b = begin; b < end; b += block) {
                if (!ok.load(std::memory_order_relaxed)) return;
                const uint64_t e = std::min(b + block, end);
                if (!validity) {
                    if (typed) {
                        uint32_t umax = 0;
                        bool any = false;
                        for (uint64_t i = b; i < e; ++i) {
                            const uint32_t uk = static_cast<uint32_t>(typed[i]);
                            if (uk >= limit) {
                                ok.store(false, std::memory_order_relaxed);
                                return;
                            }
                            if (!any || uk > umax) { umax = uk; any = true; }
                        }
                        if (any && static_cast<int64_t>(umax) > local_high) local_high = static_cast<int64_t>(umax);
                    } else {
                        for (uint64_t i = b; i < e; ++i) {
                            int32_t key;
                            std::memcpy(&key, raw + sizeof(key) * i, sizeof(key));
                            const uint32_t uk = static_cast<uint32_t>(key);
                            if (uk >= limit) {
                                ok.store(false, std::memory_order_relaxed);
                                return;
                            }
                            if (static_cast<int64_t>(uk) > local_high) local_high = static_cast<int64_t>(uk);
                        }
                    }
                } else {
                    for (uint64_t i = b; i < e; ++i) {
                        if (!cpu::bit(validity, i)) continue;
                        int32_t key;
                        if (typed) key = typed[i];
                        else std::memcpy(&key, raw + sizeof(key) * i, sizeof(key));
                        const uint32_t uk = static_cast<uint32_t>(key);
                        if (uk >= limit) {
                            ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                        if (static_cast<int64_t>(uk) > local_high) local_high = static_cast<int64_t>(uk);
                    }
                }
            }
            lane_high[lane] = local_high;
        };
        if (lanes <= 1u) {
            scan_range(0, 0, n);
        } else {
            parallel::run_lanes(lanes, [&](unsigned lane) {
                scan_range(lane, (n * lane) / lanes, (n * (lane + 1)) / lanes);
            });
        }
        if (!ok.load(std::memory_order_relaxed)) return std::nullopt;
        for (unsigned lane = 0; lane < lanes; ++lane) {
            if (lane_high[lane] > high) high = lane_high[lane];
        }
    }
    return static_cast<uint32_t>(high < 0 ? 1 : high + 1);
}

// ---- Validation & Join Planning ---------------------------------------------

struct JoinPlan {
    TableView left, right;
    ma_join_options opts{};
    std::vector<size_t> left_keys, right_keys;
    std::vector<size_t> right_payloads;
    std::vector<std::string> out_names;
    std::shared_ptr<Schema> out_schema; // populated for ma_table_join / writable
    bool on_gpu = false;
};

JoinPlan validate_join_common(ma_context* context, const ma_table* left, const ma_table* right,
                              const int64_t* left_keys, const int64_t* right_keys, int64_t num_keys,
                              const ma_join_options* options, ma_execution execution,
                              bool build_schema, const char* left_suffix, const char* right_suffix,
                              bool allow_writable_right_indexer = false) {
    if (execution != MA_EXECUTION_CPU && execution != MA_EXECUTION_GPU && execution != MA_EXECUTION_AUTO)
        throw Error(MA_EINVAL, "invalid execution mode");
    JoinPlan plan;
    plan.left = table_data(left, context);
    plan.right = table_data(right, context);
    if (num_keys <= 0 || !left_keys || !right_keys)
        throw Error(MA_EINVAL, "join requires one or more key columns");

    std::vector<bool> seen_l(plan.left.columns.size(), false);
    std::vector<bool> seen_r(plan.right.columns.size(), false);
    plan.left_keys.reserve(static_cast<size_t>(num_keys));
    plan.right_keys.reserve(static_cast<size_t>(num_keys));
    for (int64_t i = 0; i < num_keys; ++i) {
        const int64_t lk = left_keys[i], rk = right_keys[i];
        if (lk < 0 || static_cast<uint64_t>(lk) >= plan.left.columns.size() || seen_l[static_cast<size_t>(lk)])
            throw Error(MA_EINVAL, "invalid or duplicate left join key index");
        if (rk < 0 || static_cast<uint64_t>(rk) >= plan.right.columns.size() || seen_r[static_cast<size_t>(rk)])
            throw Error(MA_EINVAL, "invalid or duplicate right join key index");
        seen_l[static_cast<size_t>(lk)] = true;
        seen_r[static_cast<size_t>(rk)] = true;
        plan.left_keys.push_back(static_cast<size_t>(lk));
        plan.right_keys.push_back(static_cast<size_t>(rk));
    }

    policy::Workload workload;
    workload.kind = policy::OpKind::Join;
    workload.rows = static_cast<uint64_t>(plan.left.rows) + static_cast<uint64_t>(plan.right.rows);
    workload.complexity = static_cast<uint32_t>(std::min<uint64_t>(
        UINT32_MAX, static_cast<uint64_t>(num_keys) + plan.left.columns.size() + plan.right.columns.size()));
    policy::inspect_table(plan.left, workload);
    policy::inspect_table(plan.right, workload);
    plan.on_gpu = policy::resolve_execution(context, execution, workload);

    plan.opts = checked_options(options, MA_ARROW_ABI_VERSION, MA_JOIN_WRITABLE_RIGHT_INDEXER);
    if (plan.opts.kind > MA_JOIN_ANTI ||
        plan.opts.null_keys > MA_NULL_KEYS_NEVER ||
        plan.opts.uniqueness > MA_JOIN_BUILD_UNIQUE)
        throw Error(MA_ENOTSUP, "unknown join option enum value");

    if (plan.opts.flags & MA_JOIN_WRITABLE_RIGHT_INDEXER) {
        if (!allow_writable_right_indexer)
            throw Error(MA_EINVAL, "MA_JOIN_WRITABLE_RIGHT_INDEXER is only valid on ma_table_join_writable");
        if (plan.opts.kind != MA_JOIN_LEFT || plan.opts.uniqueness != MA_JOIN_BUILD_UNIQUE)
            throw Error(MA_ENOTSUP, "MA_JOIN_WRITABLE_RIGHT_INDEXER requires MA_JOIN_LEFT and MA_JOIN_BUILD_UNIQUE");
    }

    for (size_t j = 0; j < plan.right.columns.size(); ++j) {
        if (!seen_r[j]) plan.right_payloads.push_back(j);
    }

    if (build_schema) {
        auto root = std::make_shared<Schema>();
        root->format = "+s";
        root->layout.kind = LayoutKind::Struct;
        root->metadata = strip_pandas_metadata(plan.left.schema->metadata);

        if (plan.opts.flags & MA_JOIN_WRITABLE_RIGHT_INDEXER) {
            auto idx_field = std::make_shared<Schema>();
            idx_field->format = "l";
            idx_field->name = "right_indices";
            idx_field->flags = 0;
            idx_field->layout = {LayoutKind::Fixed, sizeof(int64_t)};
            plan.out_names.push_back("right_indices");
            root->children.push_back(std::move(idx_field));
        } else if (plan.opts.kind == MA_JOIN_SEMI || plan.opts.kind == MA_JOIN_ANTI) {
            for (const auto& col : plan.left.columns) {
                plan.out_names.push_back(col.schema->name.value_or(""));
                root->children.push_back(col.schema);
            }
        } else {
            if (!left_suffix || !right_suffix)
                throw Error(MA_EINVAL, "join suffixes must not be null");
            std::set<std::string> left_set, right_set;
            for (const auto& col : plan.left.columns) left_set.insert(col.schema->name.value_or(""));
            for (size_t rj : plan.right_payloads) right_set.insert(plan.right.columns[rj].schema->name.value_or(""));

            std::set<std::string> overlap;
            for (const auto& nm : left_set) {
                if (right_set.count(nm)) overlap.insert(nm);
            }

            std::set<std::string> final_seen;
            for (const auto& col : plan.left.columns) {
                std::string nm = col.schema->name.value_or("");
                if (overlap.count(nm)) nm += left_suffix;
                if (!final_seen.insert(nm).second)
                    throw Error(MA_EINVAL, "join output column names must be distinct");
                plan.out_names.push_back(nm);
                auto f = std::make_shared<Schema>(*col.schema);
                f->name = nm;
                root->children.push_back(std::move(f));
            }
            for (size_t rj : plan.right_payloads) {
                const auto& rcol = plan.right.columns[rj];
                std::string nm = rcol.schema->name.value_or("");
                if (overlap.count(nm)) nm += right_suffix;
                if (!final_seen.insert(nm).second)
                    throw Error(MA_EINVAL, "join output column names must be distinct");
                plan.out_names.push_back(nm);
                auto f = std::make_shared<Schema>(*rcol.schema);
                f->name = nm;
                if (plan.opts.kind == MA_JOIN_LEFT) f->flags |= ARROW_FLAG_NULLABLE;
                root->children.push_back(std::move(f));
            }
        }
        plan.out_schema = std::move(root);
    }

    for (size_t k = 0; k < plan.left_keys.size(); ++k) {
        check_key_pair_compatible(plan.left.columns[plan.left_keys[k]],
                                  plan.right.columns[plan.right_keys[k]]);
    }

    return plan;
}

void check_gpu_join_capability(ma_context* context, const JoinPlan& plan, bool check_payload_selectability) {
    if (!plan.on_gpu) return;
#if MA_ENABLE_METAL
    const auto lrows = static_cast<uint64_t>(plan.left.rows);
    const auto rrows = static_cast<uint64_t>(plan.right.rows);
    if (storage_kind(context) != MA_BUFFER_METAL || lrows > UINT32_MAX || rrows > UINT32_MAX)
        throw Error(MA_ENOTSUP, "GPU join requires Metal shared storage and fewer than 2^32 rows per side");
    if (check_payload_selectability) {
        const bool retain_left = plan.opts.kind == MA_JOIN_LEFT && plan.opts.uniqueness == MA_JOIN_BUILD_UNIQUE;
        if (!retain_left) {
            for (const auto& col : plan.left.columns) {
                if (!gpu_selectable(*col.schema))
                    throw Error(MA_ENOTSUP, "GPU selection supports fixed-width, Boolean, null, binary, list and struct columns");
            }
        }
        if (plan.opts.kind == MA_JOIN_INNER || plan.opts.kind == MA_JOIN_LEFT) {
            for (size_t rj : plan.right_payloads) {
                if (!gpu_selectable(*plan.right.columns[rj].schema))
                    throw Error(MA_ENOTSUP, "GPU selection supports fixed-width, Boolean, null, binary, list and struct columns");
            }
        }
    }
#else
    (void)context;
    (void)check_payload_selectability;
    throw Error(MA_ENOTSUP, "GPU execution is disabled in this build");
#endif
}

// ---- Core Indexers Engine ---------------------------------------------------

struct OwnedIndexers {
    ColumnPtr left_indices;
    ColumnPtr right_indices;
    int64_t num_rows = 0;
};

ColumnPtr make_i64_index_column(ma_context* ctx, uint64_t rows, uint64_t nulls, BufferPtr validity,
                                BufferPtr values, bool nullable) {
    Schema type;
    type.format = "l";
    type.layout = {LayoutKind::Fixed, sizeof(int64_t)};
    return make_column(ctx, result_array(ctx, result_schema(type, nullable ? ARROW_FLAG_NULLABLE : 0),
                                         rows, nulls, std::move(validity), std::move(values)));
}

OwnedIndexers build_indexers_from_unique_lookup(ma_context* ctx, const JoinPlan& plan, gpu::LookupBuffers pos) {
    const auto lrows = static_cast<uint64_t>(plan.left.rows);
    if (plan.opts.kind == MA_JOIN_LEFT) {
        if (plan.opts.max_output_rows > 0 && lrows > plan.opts.max_output_rows)
            throw Error(MA_EOVERFLOW, "join output exceeds max_output_rows");
        if (plan.on_gpu && lrows > UINT32_MAX)
            throw Error(MA_ENOTSUP, "GPU join supports fewer than 2^32 output rows");
        return {nullptr,
                make_i64_index_column(ctx, lrows, pos.nulls, std::move(pos.validity), std::move(pos.values), true),
                static_cast<int64_t>(lrows)};
    }

    const uint64_t matched = lrows - pos.nulls;
    const uint64_t out_rows = plan.opts.kind == MA_JOIN_ANTI ? pos.nulls : matched;
    if (plan.opts.max_output_rows > 0 && out_rows > plan.opts.max_output_rows)
        throw Error(MA_EOVERFLOW, "join output exceeds max_output_rows");
    if (plan.on_gpu && out_rows > UINT32_MAX)
        throw Error(MA_ENOTSUP, "GPU join supports fewer than 2^32 output rows");

    if (plan.on_gpu) {
        if (plan.opts.kind == MA_JOIN_SEMI || plan.opts.kind == MA_JOIN_ANTI) {
            auto compacted = gpu::compact_unique_lookup(ctx, pos.values.get(), lrows, out_rows,
                                                        plan.opts.kind == MA_JOIN_SEMI, false);
            return {make_i64_index_column(ctx, out_rows, 0, nullptr, std::move(compacted.left_indices), false),
                    nullptr,
                    static_cast<int64_t>(out_rows)};
        }
        if (pos.nulls == 0) {
            auto lbuf = gpu::iota_i64(ctx, out_rows);
            return {make_i64_index_column(ctx, out_rows, 0, nullptr, std::move(lbuf), false),
                    make_i64_index_column(ctx, out_rows, 0, nullptr, std::move(pos.values), false),
                    static_cast<int64_t>(out_rows)};
        }
        auto compacted = gpu::compact_unique_lookup(ctx, pos.values.get(), lrows, out_rows, true, true);
        return {make_i64_index_column(ctx, out_rows, 0, nullptr, std::move(compacted.left_indices), false),
                make_i64_index_column(ctx, out_rows, 0, nullptr, std::move(compacted.right_indices), false),
                static_cast<int64_t>(out_rows)};
    }

    const int64_t* rpos = lrows ? reinterpret_cast<const int64_t*>(read(pos.values.get(), ctx).data) : nullptr;
    if (plan.opts.kind == MA_JOIN_SEMI || plan.opts.kind == MA_JOIN_ANTI) {
        const bool want_match = plan.opts.kind == MA_JOIN_SEMI;
        BufferPtr lbuf;
        if (out_rows) {
            lbuf = output_buffer(ctx, cpu::multiply(out_rows, sizeof(int64_t), "join indexer size overflow"));
            auto* dst = reinterpret_cast<int64_t*>(mutable_data(lbuf.get()));
            const unsigned lanes = parallel::choose_lanes(lrows, 16384);
            if (lanes <= 1u) {
                uint64_t w = 0;
                for (uint64_t i = 0; i < lrows; ++i) {
                    if ((rpos[i] >= 0) == want_match) dst[w++] = static_cast<int64_t>(i);
                }
            } else {
                std::array<uint64_t, parallel::max_lanes + 1> offs{};
                parallel::run_lanes(lanes, [&](unsigned lane) {
                    const uint64_t b = (uint64_t(lane) * lrows) / lanes;
                    const uint64_t e = (uint64_t(lane + 1) * lrows) / lanes;
                    uint64_t c = 0;
                    for (uint64_t i = b; i < e; ++i) c += ((rpos[i] >= 0) == want_match);
                    offs[lane + 1] = c;
                });
                for (unsigned l = 0; l < lanes; ++l) offs[l + 1] += offs[l];
                parallel::run_lanes(lanes, [&](unsigned lane) {
                    const uint64_t b = (uint64_t(lane) * lrows) / lanes;
                    const uint64_t e = (uint64_t(lane + 1) * lrows) / lanes;
                    uint64_t w = offs[lane];
                    for (uint64_t i = b; i < e; ++i) {
                        if ((rpos[i] >= 0) == want_match) dst[w++] = static_cast<int64_t>(i);
                    }
                });
            }
        }
        return {make_i64_index_column(ctx, out_rows, 0, nullptr, std::move(lbuf), false),
                nullptr,
                static_cast<int64_t>(out_rows)};
    }

    // MA_JOIN_INNER with BUILD_UNIQUE: if all probe rows matched, reuse pos.values directly!
    if (pos.nulls == 0) {
        BufferPtr lbuf;
        if (out_rows) {
            lbuf = output_buffer(ctx, cpu::multiply(out_rows, sizeof(int64_t), "join indexer size overflow"));
            auto* dst = reinterpret_cast<int64_t*>(mutable_data(lbuf.get()));
            parallel::parallel_for(out_rows, 32768, [&](unsigned, uint64_t b, uint64_t e) {
                for (uint64_t i = b; i < e; ++i) dst[i] = static_cast<int64_t>(i);
            });
        }
        return {make_i64_index_column(ctx, out_rows, 0, nullptr, std::move(lbuf), false),
                make_i64_index_column(ctx, out_rows, 0, nullptr, std::move(pos.values), false),
                static_cast<int64_t>(out_rows)};
    }

    BufferPtr lbuf, rbuf;
    if (out_rows) {
        const uint64_t bytes = cpu::multiply(out_rows, sizeof(int64_t), "join indexer size overflow");
        auto res = reserve(ctx, cpu::multiply(padded_capacity(bytes, ctx), 2, "join indexer capacity overflow"));
        lbuf = allocate_reserved(ctx, res, bytes, Fill::unfilled);
        rbuf = allocate_reserved(ctx, res, bytes, Fill::unfilled);
        auto* ldst = reinterpret_cast<int64_t*>(mutable_data(lbuf.get()));
        auto* rdst = reinterpret_cast<int64_t*>(mutable_data(rbuf.get()));
        const unsigned lanes = parallel::choose_lanes(lrows, 16384);
        if (lanes <= 1u) {
            uint64_t w = 0;
            for (uint64_t i = 0; i < lrows; ++i) {
                if (rpos[i] >= 0) {
                    ldst[w] = static_cast<int64_t>(i);
                    rdst[w] = rpos[i];
                    ++w;
                }
            }
        } else {
            std::array<uint64_t, parallel::max_lanes + 1> offs{};
            parallel::run_lanes(lanes, [&](unsigned lane) {
                const uint64_t b = (uint64_t(lane) * lrows) / lanes;
                const uint64_t e = (uint64_t(lane + 1) * lrows) / lanes;
                uint64_t c = 0;
                for (uint64_t i = b; i < e; ++i) c += (rpos[i] >= 0);
                offs[lane + 1] = c;
            });
            for (unsigned l = 0; l < lanes; ++l) offs[l + 1] += offs[l];
            parallel::run_lanes(lanes, [&](unsigned lane) {
                const uint64_t b = (uint64_t(lane) * lrows) / lanes;
                const uint64_t e = (uint64_t(lane + 1) * lrows) / lanes;
                uint64_t w = offs[lane];
                for (uint64_t i = b; i < e; ++i) {
                    if (rpos[i] >= 0) {
                        ldst[w] = static_cast<int64_t>(i);
                        rdst[w] = rpos[i];
                        ++w;
                    }
                }
            });
        }
    }
    return {make_i64_index_column(ctx, out_rows, 0, nullptr, std::move(lbuf), false),
            make_i64_index_column(ctx, out_rows, 0, nullptr, std::move(rbuf), false),
            static_cast<int64_t>(out_rows)};
}

OwnedIndexers build_indexers_from_multimap(ma_context* ctx, const JoinPlan& plan, gpu::MultimapJoinBuffers mm) {
    if (plan.opts.kind == MA_JOIN_SEMI || plan.opts.kind == MA_JOIN_ANTI) {
        return {make_i64_index_column(ctx, mm.rows, 0, nullptr, std::move(mm.left_indices), false),
                nullptr,
                static_cast<int64_t>(mm.rows)};
    }
    const bool r_nullable = plan.opts.kind == MA_JOIN_LEFT;
    return {make_i64_index_column(ctx, mm.rows, 0, nullptr, std::move(mm.left_indices), false),
            make_i64_index_column(ctx, mm.rows, r_nullable ? mm.right_nulls : 0,
                                  std::move(mm.right_validity), std::move(mm.right_indices), r_nullable),
            static_cast<int64_t>(mm.rows)};
}

struct CombinedKeyColumn {
    ChunkedPtr left_norm, right_norm;
    std::vector<std::shared_ptr<const ArrayData>> chunks;
    std::vector<int64_t> offsets;
    std::shared_ptr<const Schema> schema;
};

struct CombinedJoinKeys {
    std::vector<CombinedKeyColumn> columns;
    std::vector<Key> keys;
    uint64_t total_rows = 0;
    bool has_bytes_key = false;
};

CombinedJoinKeys prepare_combined_keys(ma_context* ctx, const JoinPlan& plan) {
    const auto lrows = static_cast<uint64_t>(plan.left.rows);
    const auto rrows = static_cast<uint64_t>(plan.right.rows);
    CombinedJoinKeys out;
    out.total_rows = cpu::add(lrows, rrows, "join combined key row count overflow");
    out.columns.resize(plan.left_keys.size());
    const auto fmode = plan.opts.null_keys == MA_NULL_KEYS_MATCH ? FloatMode::Order : FloatMode::NanMissing;

    for (size_t k = 0; k < plan.left_keys.size(); ++k) {
        const auto lk_idx = plan.left_keys[k], rk_idx = plan.right_keys[k];
        auto [lp, rp] = normalize_key_pair(ctx, plan.left.columns[lk_idx], (*plan.left.handles)[lk_idx].get(),
                                           plan.right.columns[rk_idx], (*plan.right.handles)[rk_idx].get());
        const auto lv = chunked_data(lp.get(), ctx);
        const auto rv = chunked_data(rp.get(), ctx);
        auto& ck = out.columns[k];
        ck.schema = lv.schema;
        ck.offsets.push_back(0);
        for (const auto& ch : *lv.chunks) {
            ck.chunks.push_back(ch);
            ck.offsets.push_back(ck.offsets.back() + ch->length);
        }
        for (const auto& ch : *rv.chunks) {
            ck.chunks.push_back(ch);
            ck.offsets.push_back(ck.offsets.back() + ch->length);
        }
        ck.left_norm = std::move(lp);
        ck.right_norm = std::move(rp);
    }

    out.keys.reserve(out.columns.size());
    for (const auto& ck : out.columns) {
        const Rows rows{ck.chunks.data(), ck.offsets.data(), ck.chunks.size()};
        const auto spec = identity_spec_of(*ck.schema);
        const bool gpu_fixed_ok = spec.kind == Kind::Null ||
            (spec.kind == Kind::Fixed &&
             (spec.transform == Transform::Boolean ||
              ((spec.width == 1 || spec.width == 2 || spec.width == 4 ||
                spec.width == 8 || spec.width == 16 || spec.width == 32) &&
               !(spec.transform == Transform::Float && spec.width < 4))));
        if (!gpu_fixed_ok) out.has_bytes_key = true;
        out.keys.push_back({rows, spec, ck.schema.get(), false, fmode});
    }
    return out;
}

struct CpuEquivCodes {
    Scratch<uint64_t> codes;
    uint64_t uniques = 0;
};

CpuEquivCodes cpu_equivalence_codes(ma_context* ctx, const CombinedJoinKeys& ck, uint32_t null_keys_mode) {
    CpuEquivCodes out{Scratch<uint64_t>(ctx, ck.total_rows), 0};
    if (ck.total_rows == 0) return out;
    const auto classes = classes_for(MA_NULLS_AT_END);
    Scratch<uint64_t> perm(ctx, ck.total_rows), scratch(ctx, ck.total_rows);
    std::iota(perm.data(), perm.data() + ck.total_rows, uint64_t{0});
    for (auto it = ck.keys.rbegin(); it != ck.keys.rend(); ++it) {
        sort_by(ctx, *it, classes, perm.data(), scratch.data(), ck.total_rows, nullptr);
    }
    Scratch<uint8_t> starts(ctx, ck.total_rows);
    std::unique_ptr<Scratch<uint8_t>> missing;
    if (null_keys_mode == MA_NULL_KEYS_NEVER) {
        missing = std::make_unique<Scratch<uint8_t>>(ctx, ck.total_rows);
    }
    starts[0] = 1;
    for (const auto& key : ck.keys) {
        mark_changes(ctx, key, classes, perm.data(), ck.total_rows, starts.data(),
                     missing ? missing->data() : nullptr);
    }
    for (uint64_t p = 0; p < ck.total_rows; ++p) {
        const uint64_t r = perm[p];
        if (missing && (*missing)[p]) {
            out.codes[r] = missing_code;
            continue;
        }
        out.uniques += starts[p];
        out.codes[r] = out.uniques - 1;
    }
    return out;
}

ChunkedPtr wrap_codes_for_gpu(ma_context* ctx, const Scratch<uint64_t>& codes, uint64_t start, uint64_t len) {
    Schema i64_sc;
    i64_sc.format = "l";
    i64_sc.layout = {LayoutKind::Fixed, 8};
    auto sc_ptr = result_schema(i64_sc, ARROW_FLAG_NULLABLE);

    uint64_t n_miss = 0;
    for (uint64_t i = 0; i < len; ++i) n_miss += codes[start + i] == missing_code;
    BufferPtr vals, bits;
    if (len) {
        const uint64_t vb = len * 8;
        const uint64_t bb = n_miss ? cpu::bitmap_bytes(len) : 0;
        auto res = reserve(ctx, padded_capacity(vb, ctx) + (bb ? padded_capacity(bb, ctx) : 0));
        vals = allocate_reserved(ctx, res, vb, Fill::unfilled);
        if (bb) bits = allocate_reserved(ctx, res, bb, Fill::zero);
        auto* dst = reinterpret_cast<int64_t*>(mutable_data(vals.get()));
        auto* bdst = bits ? mutable_data(bits.get()) : nullptr;
        for (uint64_t i = 0; i < len; ++i) {
            const uint64_t c = codes[start + i];
            if (c == missing_code) {
                dst[i] = -1;
            } else {
                dst[i] = static_cast<int64_t>(c);
                if (bdst) cpu::set_bit(bdst, i);
            }
        }
    }
    auto arr = result_array(ctx, sc_ptr, len, n_miss, std::move(bits), std::move(vals));
    return make_chunked(ctx, sc_ptr, {std::move(arr)});
}

std::optional<gpu::PackedJoinKeyPair> try_gpu_pack_plan_keys(ma_context* ctx, const JoinPlan& plan) {
    const auto lrows = static_cast<uint64_t>(plan.left.rows);
    const auto rrows = static_cast<uint64_t>(plan.right.rows);
    const bool match_nulls = plan.opts.null_keys == MA_NULL_KEYS_MATCH;
    std::vector<ChunkedPtr> l_holders, r_holders;
    std::vector<ChunkedView> l_views, r_views;
    l_holders.reserve(plan.left_keys.size());
    r_holders.reserve(plan.right_keys.size());
    l_views.reserve(plan.left_keys.size());
    r_views.reserve(plan.right_keys.size());
    for (size_t k = 0; k < plan.left_keys.size(); ++k) {
        const auto lk_idx = plan.left_keys[k], rk_idx = plan.right_keys[k];
        l_holders.push_back(normalize_one_side(ctx, plan.left.columns[lk_idx], (*plan.left.handles)[lk_idx].get()));
        r_holders.push_back(normalize_one_side(ctx, plan.right.columns[rk_idx], (*plan.right.handles)[rk_idx].get()));
        l_views.push_back(chunked_data(l_holders.back().get(), ctx));
        r_views.push_back(chunked_data(r_holders.back().get(), ctx));
    }
    return gpu::try_pack_join_keys(ctx, l_views, r_views, lrows, rrows, match_nulls);
}

#if defined(MA_ENABLE_METAL)
// Verify normalize_key_pair decoded all dictionaries (no residual multi-chunk dictionary/ranks indirection).
bool can_use_multikey_gpu_hash(const CombinedJoinKeys& ck) {
    if (ck.columns.empty() || ck.has_bytes_key) return false;
    for (size_t k = 0; k < ck.columns.size(); ++k) {
        if (ck.columns[k].schema->dictionary || ck.keys[k].spec.kind == Kind::Dictionary ||
            ck.keys[k].ranks != nullptr) {
            return false;
        }
    }
    return true;
}
#endif

gpu::LookupBuffers compute_unique_lookup_positions(ma_context* ctx, const JoinPlan& plan, bool need_validity) {
    const auto lrows = static_cast<uint64_t>(plan.left.rows);
    const auto rrows = static_cast<uint64_t>(plan.right.rows);
    const bool match_nulls = plan.opts.null_keys == MA_NULL_KEYS_MATCH;

    if (plan.left_keys.size() == 1) {
        const auto lk_idx = plan.left_keys[0], rk_idx = plan.right_keys[0];
        const auto& lk = plan.left.columns[lk_idx];
        const auto& rk = plan.right.columns[rk_idx];
        if (plan.on_gpu) {
            if (!lk.schema->dictionary && !rk.schema->dictionary) {
                if (lk.schema->format == "i" && rk.schema->format == "i") {
                    const auto card = dense_i32_cardinality_of(ctx, rk, 0);
#if defined(MA_ENABLE_METAL)
                    return gpu::left_lookup_i32(ctx, lk, rk, card.value_or(0u), match_nulls, need_validity);
#else
                    if (card) return gpu::left_lookup_i32(ctx, lk, rk, *card, match_nulls, need_validity);
#endif
                } else if (lk.schema->format == "I" && rk.schema->format == "I") {
#if defined(MA_ENABLE_METAL)
                    auto lp = reinterpret_as_signed(ctx, lk);
                    auto rp = reinterpret_as_signed(ctx, rk);
                    const auto rv = chunked_data(rp.get(), ctx);
                    const auto card = dense_i32_cardinality_of(ctx, rv, 0);
                    return gpu::left_lookup_i32(ctx, chunked_data(lp.get(), ctx), rv, card.value_or(0u),
                                                match_nulls, need_validity);
#endif
                } else if (lk.schema->format == "l" && rk.schema->format == "l") {
                    return gpu::left_lookup_i64(ctx, lk, rk, nullptr, match_nulls, need_validity);
                } else if (lk.schema->format == "L" && rk.schema->format == "L") {
                    auto lp = reinterpret_as_signed(ctx, lk);
                    auto rp = reinterpret_as_signed(ctx, rk);
                    return gpu::left_lookup_i64(ctx, chunked_data(lp.get(), ctx),
                                                chunked_data(rp.get(), ctx), nullptr, match_nulls, need_validity);
                }
            }
        } else if (auto fast = try_align_single_integer_key(ctx, lk, (*plan.left.handles)[lk_idx].get(),
                                                            rk, (*plan.right.handles)[rk_idx].get())) {
            if (fast->left_view.schema->format == "i" && lrows <= UINT32_MAX && rrows <= UINT32_MAX) {
                if (const auto card = dense_i32_cardinality_of(ctx, fast->right_view, fast->dense_i32_cardinality))
                    return cpu_lookup_i32(ctx, rows_of(fast->left_view), rows_of(fast->right_view),
                                          *card, match_nulls, need_validity);
                auto lp = widen_numeric_chunks(ctx, fast->left_view, "l", 8);
                auto rp = widen_numeric_chunks(ctx, fast->right_view, "l", 8);
                return cpu_lookup(ctx, rows_of(chunked_data(lp.get(), ctx)),
                                  rows_of(chunked_data(rp.get(), ctx)), match_nulls, need_validity);
            }
            if (fast->left_view.schema->format == "l") {
                return cpu_lookup(ctx, rows_of(fast->left_view), rows_of(fast->right_view), match_nulls, need_validity);
            }
        }
    }

    if (plan.on_gpu) {
        if (auto packed = try_gpu_pack_plan_keys(ctx, plan)) {
#if defined(MA_ENABLE_METAL)
            return gpu::left_lookup_i64_skip_dense(ctx, chunked_data(packed->left.get(), ctx),
                                                   chunked_data(packed->right.get(), ctx), nullptr,
                                                   match_nulls, need_validity);
#else
            return gpu::left_lookup_i64(ctx, chunked_data(packed->left.get(), ctx),
                                        chunked_data(packed->right.get(), ctx), nullptr, match_nulls, need_validity);
#endif
        }
    }

    auto ck = prepare_combined_keys(ctx, plan);
    if (plan.on_gpu && !ck.has_bytes_key) {
#if defined(MA_ENABLE_METAL)
        if (can_use_multikey_gpu_hash(ck) && rrows <= (uint64_t{1} << 30)) {
            std::vector<ChunkedView> lviews, rviews;
            lviews.reserve(ck.columns.size());
            rviews.reserve(ck.columns.size());
            for (const auto& col : ck.columns) {
                lviews.push_back(chunked_data(col.left_norm.get(), ctx));
                rviews.push_back(chunked_data(col.right_norm.get(), ctx));
            }
            try {
                return gpu::multikey_unique_lookup(ctx, lviews, rviews, lrows, rrows, match_nulls, need_validity);
            } catch (const Error& err) {
                if (err.status != MA_EOOM) throw;
            }
        }
#endif
        auto eq = gpu::equiv_join_keys(ctx, ck.keys, lrows, rrows, match_nulls);
        return gpu::left_lookup_i64(ctx, chunked_data(eq.left.get(), ctx),
                                    chunked_data(eq.right.get(), ctx), nullptr, match_nulls,
                                    need_validity, eq.uniques);
    }

    const auto eq_cpu = cpu_equivalence_codes(ctx, ck, plan.opts.null_keys);
    if (plan.on_gpu) {
        auto lp = wrap_codes_for_gpu(ctx, eq_cpu.codes, 0, lrows);
        auto rp = wrap_codes_for_gpu(ctx, eq_cpu.codes, lrows, rrows);
        return gpu::left_lookup_i64(ctx, chunked_data(lp.get(), ctx), chunked_data(rp.get(), ctx),
                                    nullptr, match_nulls, need_validity, eq_cpu.uniques);
    }

    Scratch<uint64_t> right_row_plus_one(ctx, eq_cpu.uniques);
    for (uint64_t r = 0; r < rrows; ++r) {
        const uint64_t g = eq_cpu.codes[lrows + r];
        if (g == missing_code) continue;
        if (right_row_plus_one[g] > 0) throw Error(MA_ENOTSUP, gpu::duplicate_lookup_key);
        right_row_plus_one[g] = r + 1;
    }

    gpu::LookupBuffers pos;
    if (!lrows) return pos;
    uint64_t unmatched = 0;
    for (uint64_t l = 0; l < lrows; ++l) {
        const uint64_t g = eq_cpu.codes[l];
        if (g == missing_code || right_row_plus_one[g] == 0) ++unmatched;
    }
    pos.nulls = unmatched;
    const uint64_t vb = cpu::multiply(lrows, sizeof(int64_t), "join indexer size overflow");
    const uint64_t bb = (unmatched && need_validity) ? cpu::bitmap_bytes(lrows) : 0;
    auto res = reserve(ctx, padded_capacity(vb, ctx) + (bb ? padded_capacity(bb, ctx) : 0));
    pos.values = allocate_reserved(ctx, res, vb, Fill::unfilled);
    if (bb) pos.validity = allocate_reserved(ctx, res, bb, Fill::zero);
    auto* rdst = reinterpret_cast<int64_t*>(mutable_data(pos.values.get()));
    auto* bdst = pos.validity ? mutable_data(pos.validity.get()) : nullptr;
    for (uint64_t l = 0; l < lrows; ++l) {
        const uint64_t g = eq_cpu.codes[l];
        if (g != missing_code && right_row_plus_one[g] > 0) {
            rdst[l] = static_cast<int64_t>(right_row_plus_one[g] - 1);
            if (bdst) cpu::set_bit(bdst, l);
        } else {
            rdst[l] = -1;
        }
    }
    return pos;
}

struct MultimapSlot {
    uint64_t key;
    uint32_t group;
    uint32_t pad;
};

struct PackKeyColumn {
    ChunkedPtr left_holder;
    ChunkedPtr right_holder;
    std::vector<ResolvedKeyChunk> left_chunks;
    std::vector<ResolvedKeyChunk> right_chunks;
    KeySpec spec;
    uint32_t bit_offset = 0;
    uint32_t value_bits = 0;
    int32_t null_bit = -1;
    bool always_null = false;
};

inline bool extract_value_bits(const KeySpec& spec, const uint8_t* values, uint64_t local_i,
                               bool match_nulls, uint64_t& out_bits) noexcept {
    if (spec.transform == Transform::Boolean) {
        out_bits = cpu::bit(values, local_i) ? 1ULL : 0ULL;
        return true;
    }
    if (spec.transform == Transform::Float) {
        if (spec.width == 4) {
            uint32_t bits = 0;
            std::memcpy(&bits, values + local_i * 4, 4);
            if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u) {
                if (!match_nulls) return false;
                out_bits = 0x7fc00000ULL;
                return true;
            }
            out_bits = ((bits & 0x7fffffffu) == 0u) ? 0ULL : static_cast<uint64_t>(bits);
            return true;
        }
        uint64_t bits = 0;
        std::memcpy(&bits, values + local_i * 8, 8);
        if ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL &&
            (bits & 0x000fffffffffffffULL) != 0ULL) {
            if (!match_nulls) return false;
            out_bits = 0x7ff8000000000000ULL;
            return true;
        }
        out_bits = ((bits & 0x7fffffffffffffffULL) == 0ULL) ? 0ULL : bits;
        return true;
    }
    switch (spec.width) {
    case 1:
        out_bits = values[local_i];
        return true;
    case 2: {
        uint16_t v = 0;
        std::memcpy(&v, values + local_i * 2, 2);
        out_bits = v;
        return true;
    }
    case 4: {
        uint32_t v = 0;
        std::memcpy(&v, values + local_i * 4, 4);
        out_bits = v;
        return true;
    }
    default: {
        uint64_t v = 0;
        std::memcpy(&v, values + local_i * 8, 8);
        out_bits = v;
        return true;
    }
    }
}

std::optional<OwnedIndexers> try_cpu_hash_multimap_join(ma_context* ctx, const JoinPlan& plan) {
    const auto lrows = static_cast<uint64_t>(plan.left.rows);
    const auto rrows = static_cast<uint64_t>(plan.right.rows);
    if (rrows >= UINT32_MAX) return std::nullopt;

    const bool is_semi_anti = (plan.opts.kind == MA_JOIN_SEMI || plan.opts.kind == MA_JOIN_ANTI);
    const bool r_nullable = (plan.opts.kind == MA_JOIN_LEFT);

    // Fast trivial empty-side exits that apply regardless of key representation.
    if (lrows == 0) {
        return OwnedIndexers{
            make_i64_index_column(ctx, 0, 0, nullptr, nullptr, false),
            is_semi_anti ? nullptr : make_i64_index_column(ctx, 0, 0, nullptr, nullptr, r_nullable),
            0};
    }
    if (rrows == 0) {
        if (plan.opts.kind == MA_JOIN_INNER || plan.opts.kind == MA_JOIN_SEMI) {
            return OwnedIndexers{
                make_i64_index_column(ctx, 0, 0, nullptr, nullptr, false),
                is_semi_anti ? nullptr : make_i64_index_column(ctx, 0, 0, nullptr, nullptr, false),
                0};
        }
        if (plan.opts.max_output_rows > 0 && lrows > plan.opts.max_output_rows)
            throw Error(MA_EOVERFLOW, "join output exceeds max_output_rows");
        if (plan.opts.kind == MA_JOIN_ANTI) {
            auto lbuf = output_buffer(ctx, cpu::multiply(lrows, sizeof(int64_t), "join indexer size overflow"));
            auto* ldst = reinterpret_cast<int64_t*>(mutable_data(lbuf.get()));
            parallel::parallel_for(lrows, 32768, [&](unsigned, uint64_t b, uint64_t e) {
                for (uint64_t i = b; i < e; ++i) ldst[i] = static_cast<int64_t>(i);
            });
            return OwnedIndexers{
                make_i64_index_column(ctx, lrows, 0, nullptr, std::move(lbuf), false),
                nullptr,
                static_cast<int64_t>(lrows)};
        }
        // MA_JOIN_LEFT with empty right side: every left row is unmatched.
        const uint64_t vb = cpu::multiply(lrows, sizeof(int64_t), "join indexer size overflow");
        const uint64_t bb = cpu::bitmap_bytes(lrows);
        uint64_t cap = cpu::multiply(padded_capacity(vb, ctx), 2, "join indexer capacity overflow");
        cap = cpu::add(cap, padded_capacity(bb, ctx), "join indexer capacity overflow");
        auto res = reserve(ctx, cap);
        auto lbuf = allocate_reserved(ctx, res, vb, Fill::unfilled);
        auto rbuf = allocate_reserved(ctx, res, vb, Fill::unfilled);
        auto rbits = allocate_reserved(ctx, res, bb, Fill::zero);
        auto* ldst = reinterpret_cast<int64_t*>(mutable_data(lbuf.get()));
        auto* rdst = reinterpret_cast<int64_t*>(mutable_data(rbuf.get()));
        parallel::parallel_for(lrows, 32768, [&](unsigned, uint64_t b, uint64_t e) {
            for (uint64_t i = b; i < e; ++i) {
                ldst[i] = static_cast<int64_t>(i);
                rdst[i] = -1;
            }
        });
        return OwnedIndexers{
            make_i64_index_column(ctx, lrows, 0, nullptr, std::move(lbuf), false),
            make_i64_index_column(ctx, lrows, lrows, std::move(rbits), std::move(rbuf), true),
            static_cast<int64_t>(lrows)};
    }

    const size_t num_keys = plan.left_keys.size();
    const bool match_nulls = (plan.opts.null_keys == MA_NULL_KEYS_MATCH);

    // Pre-check key specs before normalizing/decoding so unsupported string/wide keys exit at zero cost.
    for (size_t k = 0; k < num_keys; ++k) {
        const auto& lk = plan.left.columns[plan.left_keys[k]];
        const auto& rk = plan.right.columns[plan.right_keys[k]];
        const Schema& ls = lk.schema->dictionary ? *lk.schema->dictionary : *lk.schema;
        const Schema& rs = rk.schema->dictionary ? *rk.schema->dictionary : *rk.schema;
        const auto lspec = identity_spec_of(ls);
        const auto rspec = identity_spec_of(rs);
        auto fixed_ok = [](const KeySpec& sp) {
            if (sp.kind == Kind::Null) return true;
            if (sp.kind != Kind::Fixed) return false;
            if (sp.transform == Transform::Boolean) return true;
            if (sp.transform == Transform::Float && sp.width < 4) return false;
            return sp.width == 1 || sp.width == 2 || sp.width == 4 || sp.width == 8;
        };
        if (!fixed_ok(lspec) || !fixed_ok(rspec)) return std::nullopt;
    }

    try {
        std::vector<PackKeyColumn> cols(num_keys);
        uint32_t bit_cursor = 0;
        for (size_t k = 0; k < num_keys; ++k) {
            const auto lk_idx = plan.left_keys[k], rk_idx = plan.right_keys[k];
            auto [lp, rp] = normalize_key_pair(ctx, plan.left.columns[lk_idx], (*plan.left.handles)[lk_idx].get(),
                                               plan.right.columns[rk_idx], (*plan.right.handles)[rk_idx].get());
            const auto lv = chunked_data(lp.get(), ctx);
            const auto rv = chunked_data(rp.get(), ctx);
            const auto spec = identity_spec_of(*lv.schema);
            auto& pk = cols[k];
            pk.spec = spec;
            if (spec.kind == Kind::Null) {
                pk.always_null = true;
                pk.value_bits = 0;
            } else if (spec.transform == Transform::Boolean) {
                pk.value_bits = 1;
            } else if (spec.kind == Kind::Fixed &&
                       (spec.width == 1 || spec.width == 2 || spec.width == 4 || spec.width == 8) &&
                       !(spec.transform == Transform::Float && spec.width < 4)) {
                pk.value_bits = static_cast<uint32_t>(spec.width * 8);
            } else {
                return std::nullopt;
            }

            pk.bit_offset = bit_cursor;
            bit_cursor += pk.value_bits;
            if (num_keys >= 2 && match_nulls && !pk.always_null && (total_nulls(lv) > 0 || total_nulls(rv) > 0)) {
                pk.null_bit = static_cast<int32_t>(bit_cursor);
                bit_cursor += 1;
            }
            if (bit_cursor > 64) return std::nullopt;

            pk.left_chunks = resolve_key_chunks(ctx, rows_of(lv));
            pk.right_chunks = resolve_key_chunks(ctx, rows_of(rv));
            pk.left_holder = std::move(lp);
            pk.right_holder = std::move(rp);
        }

        const uint64_t slots = std::bit_ceil(std::max<uint64_t>(rrows * 2, 64));
        const uint64_t mask = slots - 1;
        auto ht_holder = std::make_unique<UninitializedScratch<MultimapSlot>>(ctx, slots);
        std::memset(ht_holder->data(), 0xFF, static_cast<size_t>(slots * sizeof(MultimapSlot)));
        uint32_t null_group = UINT32_MAX;
        uint32_t num_uniques = 0;

        auto insert_key = [&](uint64_t key, bool is_null_row, Scratch<uint32_t>& counts) -> uint32_t {
            if (is_null_row) {
                if (null_group == UINT32_MAX) null_group = num_uniques++;
                ++counts[null_group];
                return null_group;
            }
            MultimapSlot* table = ht_holder->data();
            uint64_t idx = hash_u64(key) & mask;
            for (;;) {
                auto& slot = table[idx];
                if (slot.group == UINT32_MAX) {
                    const uint32_t g = num_uniques++;
                    slot.key = key;
                    slot.group = g;
                    ++counts[g];
                    return g;
                }
                if (slot.key == key) {
                    ++counts[slot.group];
                    return slot.group;
                }
                idx = (idx + 1) & mask;
            }
        };

        std::unique_ptr<UninitializedScratch<uint32_t>> csr_offsets_ptr;
        std::unique_ptr<UninitializedScratch<uint32_t>> csr_rows_ptr;
        {
            UninitializedScratch<uint32_t> right_group(ctx, rrows);
            Scratch<uint32_t> counts(ctx, rrows);
            if (num_keys == 1) {
                const auto& pk = cols[0];
                for (const auto& ch : pk.right_chunks) {
                    for (uint64_t r = ch.begin; r < ch.end; ++r) {
                        const uint64_t li = r - ch.begin;
                        if (pk.always_null || (ch.validity && !cpu::bit(ch.validity, li))) {
                            right_group[r] = match_nulls ? insert_key(0, true, counts) : UINT32_MAX;
                            continue;
                        }
                        uint64_t key = 0;
                        if (!extract_value_bits(pk.spec, ch.values, li, match_nulls, key)) {
                            right_group[r] = UINT32_MAX;
                            continue;
                        }
                        right_group[r] = insert_key(key, false, counts);
                    }
                }
            } else {
                std::vector<size_t> cidx(num_keys, 0);
                for (uint64_t r = 0; r < rrows; ++r) {
                    uint64_t packed = 0;
                    bool ok = true;
                    for (size_t k = 0; k < num_keys; ++k) {
                        const auto& pk = cols[k];
                        while (r >= pk.right_chunks[cidx[k]].end) ++cidx[k];
                        const auto& ch = pk.right_chunks[cidx[k]];
                        const uint64_t li = r - ch.begin;
                        if (pk.always_null || (ch.validity && !cpu::bit(ch.validity, li))) {
                            if (!match_nulls) {
                                ok = false;
                                break;
                            }
                            if (pk.null_bit >= 0) packed |= (uint64_t{1} << pk.null_bit);
                            continue;
                        }
                        uint64_t v = 0;
                        if (!extract_value_bits(pk.spec, ch.values, li, match_nulls, v)) {
                            ok = false;
                            break;
                        }
                        packed |= (v << pk.bit_offset);
                    }
                    right_group[r] = ok ? insert_key(packed, false, counts) : UINT32_MAX;
                }
            }

            csr_offsets_ptr = std::make_unique<UninitializedScratch<uint32_t>>(ctx, static_cast<uint64_t>(num_uniques) + 1);
            auto& csr_offsets = *csr_offsets_ptr;
            csr_offsets[0] = 0;
            for (uint32_t g = 0; g < num_uniques; ++g) {
                csr_offsets[g + 1] = csr_offsets[g] + counts[g];
                counts[g] = csr_offsets[g];
            }
            const uint32_t active_rrows = csr_offsets[num_uniques];
            csr_rows_ptr = std::make_unique<UninitializedScratch<uint32_t>>(ctx, active_rrows);
            auto& csr_rows = *csr_rows_ptr;
            if (active_rrows > 0) {
                for (uint64_t r = 0; r < rrows; ++r) {
                    const uint32_t g = right_group[r];
                    if (g != UINT32_MAX) csr_rows[counts[g]++] = static_cast<uint32_t>(r);
                }
            }
        }

        const MultimapSlot* table = ht_holder->data();
        auto probe_key = [table, mask, null_group](uint64_t key, bool is_null_row) noexcept -> uint32_t {
            if (is_null_row) return null_group;
            uint64_t idx = hash_u64(key) & mask;
            for (;;) {
                const auto& slot = table[idx];
                if (slot.group == UINT32_MAX) return UINT32_MAX;
                if (slot.key == key) return slot.group;
                idx = (idx + 1) & mask;
            }
        };

        auto probe_left_range = [&](uint64_t begin, uint64_t end, auto&& on_row) {
            if (begin >= end) return;
            if (num_keys == 1) {
                const auto& pk = cols[0];
                auto it = std::upper_bound(pk.left_chunks.begin(), pk.left_chunks.end(), begin,
                                           [](uint64_t pos, const ResolvedKeyChunk& c) { return pos < c.end; });
                for (; it != pk.left_chunks.end() && it->begin < end; ++it) {
                    const uint64_t sb = std::max(begin, it->begin);
                    const uint64_t se = std::min(end, it->end);
                    for (uint64_t l = sb; l < se; ++l) {
                        const uint64_t li = l - it->begin;
                        uint32_t g = UINT32_MAX;
                        if (pk.always_null || (it->validity && !cpu::bit(it->validity, li))) {
                            if (match_nulls) g = null_group;
                        } else {
                            uint64_t key = 0;
                            if (extract_value_bits(pk.spec, it->values, li, match_nulls, key)) {
                                g = probe_key(key, false);
                            }
                        }
                        on_row(l, g);
                    }
                }
            } else {
                std::vector<size_t> cidx(num_keys, 0);
                for (size_t k = 0; k < num_keys; ++k) {
                    const auto& lch = cols[k].left_chunks;
                    auto it = std::upper_bound(lch.begin(), lch.end(), begin,
                                               [](uint64_t pos, const ResolvedKeyChunk& c) { return pos < c.end; });
                    cidx[k] = static_cast<size_t>(it - lch.begin());
                }
                for (uint64_t l = begin; l < end; ++l) {
                    uint64_t packed = 0;
                    bool ok = true;
                    for (size_t k = 0; k < num_keys; ++k) {
                        const auto& pk = cols[k];
                        while (l >= pk.left_chunks[cidx[k]].end) ++cidx[k];
                        const auto& ch = pk.left_chunks[cidx[k]];
                        const uint64_t li = l - ch.begin;
                        if (pk.always_null || (ch.validity && !cpu::bit(ch.validity, li))) {
                            if (!match_nulls) {
                                ok = false;
                                break;
                            }
                            if (pk.null_bit >= 0) packed |= (uint64_t{1} << pk.null_bit);
                            continue;
                        }
                        uint64_t v = 0;
                        if (!extract_value_bits(pk.spec, ch.values, li, match_nulls, v)) {
                            ok = false;
                            break;
                        }
                        packed |= (v << pk.bit_offset);
                    }
                    on_row(l, ok ? probe_key(packed, false) : UINT32_MAX);
                }
            }
        };

        const unsigned lanes = parallel::choose_lanes(lrows, 16384);

        if (is_semi_anti) {
            const bool want_match = (plan.opts.kind == MA_JOIN_SEMI);
            UninitializedScratch<uint8_t> keep(ctx, lrows);
            std::array<uint64_t, parallel::max_lanes + 1> lane_offs{};
            parallel::run_lanes(lanes, [&](unsigned lane) {
                const uint64_t b = (uint64_t(lane) * lrows) / lanes;
                const uint64_t e = (uint64_t(lane + 1) * lrows) / lanes;
                uint64_t local_cnt = 0;
                probe_left_range(b, e, [&](uint64_t l, uint32_t g) {
                    const bool emit = ((g != UINT32_MAX) == want_match);
                    keep[l] = static_cast<uint8_t>(emit);
                    local_cnt += emit;
                });
                lane_offs[lane + 1] = local_cnt;
            });
            ht_holder.reset();
            csr_rows_ptr.reset();
            csr_offsets_ptr.reset();
            cols.clear();

            for (unsigned l = 0; l < lanes; ++l) lane_offs[l + 1] += lane_offs[l];
            const uint64_t out_rows = lane_offs[lanes];
            if (plan.opts.max_output_rows > 0 && out_rows > plan.opts.max_output_rows)
                throw Error(MA_EOVERFLOW, "join output exceeds max_output_rows");

            BufferPtr lbuf;
            if (out_rows) {
                lbuf = output_buffer(ctx, cpu::multiply(out_rows, sizeof(int64_t), "join indexer size overflow"));
                auto* dst = reinterpret_cast<int64_t*>(mutable_data(lbuf.get()));
                parallel::run_lanes(lanes, [&](unsigned lane) {
                    const uint64_t b = (uint64_t(lane) * lrows) / lanes;
                    const uint64_t e = (uint64_t(lane + 1) * lrows) / lanes;
                    uint64_t w = lane_offs[lane];
                    for (uint64_t l = b; l < e; ++l) {
                        if (keep[l]) dst[w++] = static_cast<int64_t>(l);
                    }
                });
            }
            return OwnedIndexers{
                make_i64_index_column(ctx, out_rows, 0, nullptr, std::move(lbuf), false),
                nullptr,
                static_cast<int64_t>(out_rows)};
        }

        // INNER or LEFT join: Pass 1 records matched group per left row and per-lane output row counts.
        UninitializedScratch<uint32_t> left_group(ctx, lrows);
        const uint32_t* csr_offsets = csr_offsets_ptr->data();
        std::array<uint64_t, parallel::max_lanes + 1> lane_offs{};
        std::array<uint64_t, parallel::max_lanes> lane_unmatched{};
        std::atomic<bool> count_overflow{false};

        parallel::run_lanes(lanes, [&](unsigned lane) {
            const uint64_t b = (uint64_t(lane) * lrows) / lanes;
            const uint64_t e = (uint64_t(lane + 1) * lrows) / lanes;
            uint64_t local_out = 0;
            uint64_t local_unmatched = 0;
            bool ovf = false;
            probe_left_range(b, e, [&](uint64_t l, uint32_t g) {
                left_group[l] = g;
                const uint64_t m = (g == UINT32_MAX) ? 0 : static_cast<uint64_t>(csr_offsets[g + 1] - csr_offsets[g]);
                const uint64_t add_rows = r_nullable ? (m ? m : 1) : m;
                local_unmatched += (r_nullable && m == 0);
                uint64_t next = 0;
                if (ma_checked_add(local_out, add_rows, &next) != MA_OK) {
                    ovf = true;
                } else {
                    local_out = next;
                }
            });
            if (ovf) count_overflow.store(true, std::memory_order_relaxed);
            lane_offs[lane + 1] = local_out;
            lane_unmatched[lane] = local_unmatched;
        });

        ht_holder.reset();
        cols.clear();

        if (count_overflow.load(std::memory_order_relaxed))
            throw Error(MA_EOVERFLOW, "join output row count overflow");

        uint64_t unmatched_left = 0;
        for (unsigned l = 0; l < lanes; ++l) {
            lane_offs[l + 1] = cpu::add(lane_offs[l], lane_offs[l + 1], "join output row count overflow");
            unmatched_left += lane_unmatched[l];
        }
        const uint64_t out_rows = lane_offs[lanes];
        if (out_rows > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
            throw Error(MA_EOVERFLOW, "join output exceeds INT64_MAX rows");
        if (plan.opts.max_output_rows > 0 && out_rows > plan.opts.max_output_rows)
            throw Error(MA_EOVERFLOW, "join output exceeds max_output_rows");

        BufferPtr lbuf, rbuf, rbits;
        if (out_rows) {
            const uint64_t vb = cpu::multiply(out_rows, sizeof(int64_t), "join indexer size overflow");
            const uint64_t bb = (r_nullable && unmatched_left) ? cpu::bitmap_bytes(out_rows) : 0;
            uint64_t cap = cpu::multiply(padded_capacity(vb, ctx), 2, "join indexer capacity overflow");
            if (bb) cap = cpu::add(cap, padded_capacity(bb, ctx), "join indexer capacity overflow");
            auto res = reserve(ctx, cap);
            lbuf = allocate_reserved(ctx, res, vb, Fill::unfilled);
            rbuf = allocate_reserved(ctx, res, vb, Fill::unfilled);
            if (bb) rbits = allocate_reserved(ctx, res, bb, Fill::unfilled);

            auto* ldst = reinterpret_cast<int64_t*>(mutable_data(lbuf.get()));
            auto* rdst = reinterpret_cast<int64_t*>(mutable_data(rbuf.get()));
            const uint32_t* csr_rows = csr_rows_ptr->data();

            parallel::run_lanes(lanes, [&](unsigned lane) {
                const uint64_t b = (uint64_t(lane) * lrows) / lanes;
                const uint64_t e = (uint64_t(lane + 1) * lrows) / lanes;
                uint64_t w = lane_offs[lane];
                for (uint64_t l = b; l < e; ++l) {
                    const uint32_t g = left_group[l];
                    if (g != UINT32_MAX) {
                        const uint32_t start = csr_offsets[g];
                        const uint32_t end_off = csr_offsets[g + 1];
                        for (uint32_t p = start; p < end_off; ++p) {
                            ldst[w] = static_cast<int64_t>(l);
                            rdst[w] = static_cast<int64_t>(csr_rows[p]);
                            ++w;
                        }
                    } else if (r_nullable) {
                        ldst[w] = static_cast<int64_t>(l);
                        rdst[w] = -1;
                        ++w;
                    }
                }
            });

            csr_rows_ptr.reset();
            csr_offsets_ptr.reset();

            if (rbits) {
                pack_nonneg_validity(rdst, out_rows, mutable_data(rbits.get()));
            }
        }

        return OwnedIndexers{
            make_i64_index_column(ctx, out_rows, 0, nullptr, std::move(lbuf), false),
            make_i64_index_column(ctx, out_rows, r_nullable ? unmatched_left : 0, std::move(rbits),
                                  std::move(rbuf), r_nullable),
            static_cast<int64_t>(out_rows)};
    } catch (const Error& err) {
        if (err.status == MA_EOOM) return std::nullopt;
        throw;
    }
}

OwnedIndexers compute_join_indexers(ma_context* ctx, const JoinPlan& plan) {
    if (plan.opts.uniqueness == MA_JOIN_BUILD_UNIQUE) {
        const bool need_validity = (plan.opts.kind == MA_JOIN_LEFT);
        return build_indexers_from_unique_lookup(ctx, plan, compute_unique_lookup_positions(ctx, plan, need_validity));
    }

    const auto lrows = static_cast<uint64_t>(plan.left.rows);
    const auto rrows = static_cast<uint64_t>(plan.right.rows);
    const bool match_nulls = plan.opts.null_keys == MA_NULL_KEYS_MATCH;

    if (plan.on_gpu) {
        if (plan.left_keys.size() == 1) {
            const auto lk_idx = plan.left_keys[0], rk_idx = plan.right_keys[0];
            const auto& lk = plan.left.columns[lk_idx];
            const auto& rk = plan.right.columns[rk_idx];
            if (!lk.schema->dictionary && !rk.schema->dictionary) {
                if ((lk.schema->format == "i" && rk.schema->format == "i") ||
                    (lk.schema->format == "I" && rk.schema->format == "I")) {
                    return build_indexers_from_multimap(
                        ctx, plan, gpu::multimap_join(ctx, lk, rk, 4, plan.opts.kind, match_nulls, plan.opts.max_output_rows));
                }
                if ((lk.schema->format == "l" && rk.schema->format == "l") ||
                    (lk.schema->format == "L" && rk.schema->format == "L")) {
                    return build_indexers_from_multimap(
                        ctx, plan, gpu::multimap_join(ctx, lk, rk, 8, plan.opts.kind, match_nulls, plan.opts.max_output_rows));
                }
            }
        }
        if (auto packed = try_gpu_pack_plan_keys(ctx, plan)) {
            return build_indexers_from_multimap(
                ctx, plan, gpu::multimap_join(ctx, chunked_data(packed->left.get(), ctx),
                                              chunked_data(packed->right.get(), ctx),
                                              8, plan.opts.kind, match_nulls, plan.opts.max_output_rows));
        }
    } else {
        if (auto fast = try_cpu_hash_multimap_join(ctx, plan)) {
            return std::move(*fast);
        }
    }

    auto ck = prepare_combined_keys(ctx, plan);
    if (plan.on_gpu && !ck.has_bytes_key) {
#if defined(MA_ENABLE_METAL)
        if (can_use_multikey_gpu_hash(ck) && rrows <= (uint64_t{1} << 30)) {
            std::vector<ChunkedView> lviews, rviews;
            lviews.reserve(ck.columns.size());
            rviews.reserve(ck.columns.size());
            for (const auto& col : ck.columns) {
                lviews.push_back(chunked_data(col.left_norm.get(), ctx));
                rviews.push_back(chunked_data(col.right_norm.get(), ctx));
            }
            try {
                return build_indexers_from_multimap(
                    ctx, plan,
                    gpu::multikey_multimap_join(ctx, lviews, rviews, lrows, rrows, plan.opts.kind,
                                                match_nulls, plan.opts.max_output_rows));
            } catch (const Error& err) {
                if (err.status != MA_EOOM) throw;
            }
        }
#endif
        auto eq = gpu::equiv_join_keys(ctx, ck.keys, lrows, rrows, match_nulls);
        return build_indexers_from_multimap(
            ctx, plan, gpu::multimap_join(ctx, chunked_data(eq.left.get(), ctx),
                                          chunked_data(eq.right.get(), ctx),
                                          8, plan.opts.kind, match_nulls, plan.opts.max_output_rows));
    }

    const auto eq_cpu = cpu_equivalence_codes(ctx, ck, plan.opts.null_keys);
    if (plan.on_gpu) {
        auto lp = wrap_codes_for_gpu(ctx, eq_cpu.codes, 0, lrows);
        auto rp = wrap_codes_for_gpu(ctx, eq_cpu.codes, lrows, rrows);
        return build_indexers_from_multimap(
            ctx, plan, gpu::multimap_join(ctx, chunked_data(lp.get(), ctx),
                                          chunked_data(rp.get(), ctx),
                                          8, plan.opts.kind, match_nulls, plan.opts.max_output_rows));
    }

    Scratch<uint64_t> counts(ctx, eq_cpu.uniques);
    for (uint64_t r = 0; r < rrows; ++r) {
        const uint64_t g = eq_cpu.codes[lrows + r];
        if (g != missing_code) ++counts[g];
    }

    Scratch<uint64_t> offsets(ctx, eq_cpu.uniques + 1);
    for (uint64_t g = 0; g < eq_cpu.uniques; ++g) offsets[g + 1] = offsets[g] + counts[g];
    Scratch<uint64_t> cursor(ctx, eq_cpu.uniques);
    if (eq_cpu.uniques) std::memcpy(cursor.data(), offsets.data(), static_cast<size_t>(eq_cpu.uniques * sizeof(uint64_t)));
    Scratch<uint64_t> right_bucket_rows(ctx, offsets[eq_cpu.uniques]);
    for (uint64_t r = 0; r < rrows; ++r) {
        const uint64_t g = eq_cpu.codes[lrows + r];
        if (g != missing_code) right_bucket_rows[cursor[g]++] = r;
    }

    uint64_t out_rows = 0;
    uint64_t unmatched_left = 0;
    for (uint64_t l = 0; l < lrows; ++l) {
        const uint64_t g = eq_cpu.codes[l];
        const uint64_t m = g == missing_code ? 0 : counts[g];
        uint64_t add_rows = 0;
        switch (plan.opts.kind) {
        case MA_JOIN_INNER: add_rows = m; break;
        case MA_JOIN_LEFT:  add_rows = m ? m : 1; unmatched_left += (m == 0); break;
        case MA_JOIN_SEMI:  add_rows = m ? 1 : 0; break;
        case MA_JOIN_ANTI:  add_rows = m ? 0 : 1; break;
        }
        out_rows = cpu::add(out_rows, add_rows, "join output row count overflow");
        if (out_rows > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
            throw Error(MA_EOVERFLOW, "join output exceeds INT64_MAX rows");
        if (plan.opts.max_output_rows > 0 && out_rows > plan.opts.max_output_rows)
            throw Error(MA_EOVERFLOW, "join output exceeds max_output_rows");
    }

    if (plan.opts.kind == MA_JOIN_SEMI || plan.opts.kind == MA_JOIN_ANTI) {
        const bool want_match = plan.opts.kind == MA_JOIN_SEMI;
        BufferPtr lbuf;
        if (out_rows) {
            lbuf = output_buffer(ctx, cpu::multiply(out_rows, sizeof(int64_t), "join indexer size overflow"));
            auto* dst = reinterpret_cast<int64_t*>(mutable_data(lbuf.get()));
            uint64_t w = 0;
            for (uint64_t l = 0; l < lrows; ++l) {
                const uint64_t g = eq_cpu.codes[l];
                const bool has_match = g != missing_code && counts[g] > 0;
                if (has_match == want_match) dst[w++] = static_cast<int64_t>(l);
            }
        }
        return {make_i64_index_column(ctx, out_rows, 0, nullptr, std::move(lbuf), false),
                nullptr,
                static_cast<int64_t>(out_rows)};
    }

    BufferPtr lbuf, rbuf, rbits;
    if (out_rows) {
        const uint64_t vb = cpu::multiply(out_rows, sizeof(int64_t), "join indexer size overflow");
        const uint64_t bb = (plan.opts.kind == MA_JOIN_LEFT && unmatched_left) ? cpu::bitmap_bytes(out_rows) : 0;
        uint64_t cap = cpu::multiply(padded_capacity(vb, ctx), 2, "join indexer capacity overflow");
        if (bb) cap = cpu::add(cap, padded_capacity(bb, ctx), "join indexer capacity overflow");
        auto res = reserve(ctx, cap);
        lbuf = allocate_reserved(ctx, res, vb, Fill::unfilled);
        rbuf = allocate_reserved(ctx, res, vb, Fill::unfilled);
        if (bb) rbits = allocate_reserved(ctx, res, bb, Fill::zero);
        auto* ldst = reinterpret_cast<int64_t*>(mutable_data(lbuf.get()));
        auto* rdst = reinterpret_cast<int64_t*>(mutable_data(rbuf.get()));
        auto* bdst = rbits ? mutable_data(rbits.get()) : nullptr;
        uint64_t w = 0;
        for (uint64_t l = 0; l < lrows; ++l) {
            const uint64_t g = eq_cpu.codes[l];
            const uint64_t m = g == missing_code ? 0 : counts[g];
            if (m > 0) {
                const uint64_t base = offsets[g];
                for (uint64_t k = 0; k < m; ++k) {
                    ldst[w] = static_cast<int64_t>(l);
                    rdst[w] = static_cast<int64_t>(right_bucket_rows[base + k]);
                    if (bdst) cpu::set_bit(bdst, w);
                    ++w;
                }
            } else if (plan.opts.kind == MA_JOIN_LEFT) {
                ldst[w] = static_cast<int64_t>(l);
                rdst[w] = -1;
                ++w;
            }
        }
    }
    const bool r_nullable = plan.opts.kind == MA_JOIN_LEFT;
    return {make_i64_index_column(ctx, out_rows, 0, nullptr, std::move(lbuf), false),
            make_i64_index_column(ctx, out_rows, r_nullable ? unmatched_left : 0, std::move(rbits),
                                  std::move(rbuf), r_nullable),
            static_cast<int64_t>(out_rows)};
}

std::vector<ChunkedPtr> gather_columns(ma_context* ctx, const std::vector<ChunkedView>& cols,
                                       const std::vector<std::shared_ptr<const Schema>>& target_schemas,
                                       uint64_t source_rows, const ColumnPtr& idx_col,
                                       bool nullable_indices, bool on_gpu) {
    std::vector<ChunkedPtr> result;
    if (cols.empty()) return result;
    result.reserve(cols.size());
    const auto& idx_arr = column_data(idx_col.get(), ctx);
    auto idx_chunked = make_chunked(ctx, idx_arr->schema, {idx_arr});
    const auto idx_view = chunked_data(idx_chunked.get(), ctx);

    std::vector<ChunkedView> renamed_views;
    renamed_views.reserve(cols.size());
    for (size_t i = 0; i < cols.size(); ++i) {
        renamed_views.push_back({target_schemas[i], cols[i].chunks, cols[i].offsets});
    }

    if (on_gpu) {
#if defined(MA_ENABLE_METAL)
        auto has_dict = [](auto&& self, const Schema& sc) -> bool {
            if (sc.dictionary) return true;
            for (const auto& ch : sc.children) {
                if (self(self, *ch)) return true;
            }
            return false;
        };
        bool unchecked_ok = true;
        for (const auto& v : renamed_views) {
            if (v.chunks->size() > 1 && has_dict(has_dict, *v.schema)) {
                unchecked_ok = false;
                break;
            }
        }
        if (unchecked_ok) {
            const ma_buffer* idx_buf = (idx_arr->buffers.size() > 1) ? idx_arr->buffers[1].get() : nullptr;
            const bool may_null = nullable_indices && idx_arr->null_count != 0;
            auto taken = gpu::gather_unchecked(ctx, renamed_views, source_rows, idx_buf, 0,
                                               static_cast<uint64_t>(idx_arr->length), may_null);
            for (size_t i = 0; i < cols.size(); ++i) {
                result.push_back(make_chunked(ctx, target_schemas[i], {std::move(taken[i])}));
            }
            return result;
        }
#endif
        auto taken = gpu::take(ctx, renamed_views, source_rows, idx_view, nullable_indices);
        for (size_t i = 0; i < cols.size(); ++i) {
            result.push_back(make_chunked(ctx, target_schemas[i], std::move(taken[i])));
        }
        return result;
    }

    for (size_t i = 0; i < cols.size(); ++i) {
        auto arr = take_rows(ctx, renamed_views[i], *idx_arr, target_schemas[i], nullable_indices);
        result.push_back(make_chunked(ctx, target_schemas[i], {std::move(arr)}));
    }
    return result;
}

// Check if fast fused GPU inner_gather (i32 dense or i64 dense/sorted) applies to this JoinPlan.
struct FusedInnerPlan {
    FastSingleKey keys;
    std::vector<ChunkedView> payloads;
    std::vector<uint32_t> sides;
    uint32_t cardinality = 1;
    bool is_i64 = false;
    bool is_anti = false;
};

std::optional<FusedInnerPlan> try_plan_fused_inner(ma_context* ctx, const JoinPlan& plan,
                                                   bool allow_semi_anti = false) {
    const bool is_inner = plan.opts.kind == MA_JOIN_INNER;
    const bool is_semi = allow_semi_anti && plan.opts.kind == MA_JOIN_SEMI;
    const bool is_anti = allow_semi_anti && plan.opts.kind == MA_JOIN_ANTI;
    if (!plan.on_gpu || (!is_inner && !is_semi && !is_anti) ||
        plan.opts.uniqueness != MA_JOIN_BUILD_UNIQUE || plan.left_keys.size() != 1)
        return std::nullopt;
    const uint64_t total_cols = plan.left.columns.size() + (is_inner ? plan.right_payloads.size() : 0);
    if (total_cols > 32) return std::nullopt;
    const auto lrows = static_cast<uint64_t>(plan.left.rows);
    const auto rrows = static_cast<uint64_t>(plan.right.rows);
    if (lrows > UINT32_MAX || rrows > UINT32_MAX) return std::nullopt;
    if (is_anti && rrows == 0) return std::nullopt;
    if ((is_semi || is_anti) && plan.opts.max_output_rows > 0 && lrows > plan.opts.max_output_rows)
        return std::nullopt;

    const auto lk_idx = plan.left_keys[0], rk_idx = plan.right_keys[0];
    const auto& lk_col = plan.left.columns[lk_idx];
    const auto& rk_col = plan.right.columns[rk_idx];
    if (lk_col.schema->dictionary || rk_col.schema->dictionary) return std::nullopt;
    const auto ld = domain_of(*lk_col.schema), rd = domain_of(*rk_col.schema);
    if (ld != rd || (ld != KeyDomain::SignedInt && ld != KeyDomain::UnsignedInt)) return std::nullopt;

    // Q1: Hoist ALL payload type and nullability checks ABOVE key alignment and
    // dense_i32_cardinality_of so rejected schemas never run a 100M-row scan.
    const bool right_key_has_nulls = total_nulls(rk_col) > 0;
    std::vector<ChunkedView> payloads;
    std::vector<uint32_t> sides;
    payloads.reserve(static_cast<size_t>(total_cols));
    sides.reserve(static_cast<size_t>(total_cols));
    for (size_t i = 0; i < plan.left.columns.size(); ++i) {
        const auto& col = plan.left.columns[i];
        const auto w = col.schema->layout.byte_width;
        if (col.schema->layout.kind != LayoutKind::Fixed || col.schema->dictionary || extension(*col.schema) ||
            (w != 1 && w != 2 && w != 4 && w != 8))
            return std::nullopt;
        if (total_nulls(col) > 0) {
            const bool key_cannot_match_null = !is_anti && (i == lk_idx) &&
                (plan.opts.null_keys == MA_NULL_KEYS_NEVER || !right_key_has_nulls);
            if (!key_cannot_match_null) return std::nullopt;
        }
        payloads.push_back(col);
        sides.push_back(0);
    }
    if (is_inner) {
        for (size_t rj : plan.right_payloads) {
            const auto& col = plan.right.columns[rj];
            const auto w = col.schema->layout.byte_width;
            if (col.schema->layout.kind != LayoutKind::Fixed || col.schema->dictionary || extension(*col.schema) ||
                (w != 1 && w != 2 && w != 4 && w != 8) || total_nulls(col) > 0)
                return std::nullopt;
            payloads.push_back(col);
            sides.push_back(1);
        }
    }

    auto fast = try_align_single_integer_key(ctx, lk_col, (*plan.left.handles)[lk_idx].get(),
                                             rk_col, (*plan.right.handles)[rk_idx].get());
    if (!fast) return std::nullopt;
    if (fast->left_view.schema->format == "i") {
        const auto card = dense_i32_cardinality_of(ctx, fast->right_view, fast->dense_i32_cardinality);
#if defined(MA_ENABLE_METAL)
        // cardinality == 0 signals sparse i32 -> skip dense and build Slot A32 directly.
        return FusedInnerPlan{std::move(*fast), std::move(payloads), std::move(sides), card.value_or(0u), false, is_anti};
#else
        if (!card) return std::nullopt;
        return FusedInnerPlan{std::move(*fast), std::move(payloads), std::move(sides), *card, false, is_anti};
#endif
    }
#if defined(MA_ENABLE_METAL)
    if (fast->left_view.schema->format == "l") {
        return FusedInnerPlan{std::move(*fast), std::move(payloads), std::move(sides), 0, true, is_anti};
    }
#endif
    return std::nullopt;
}

template<class Src, class Dst>
void gather_left_sentinel_typed(const std::vector<ResolvedKeyChunk>& chunks, const int64_t* indices,
                                uint64_t out_rows, uint8_t* raw_dst, Dst sentinel) {
    auto* dst = reinterpret_cast<Dst*>(raw_dst);
    if (chunks.size() == 1 && !chunks[0].validity) {
        const auto* src = reinterpret_cast<const Src*>(chunks[0].values);
        parallel::parallel_for(out_rows, 16384, [&](unsigned, uint64_t b, uint64_t e) {
            for (uint64_t i = b; i < e; ++i) {
                const int64_t pos = indices[i];
                dst[i] = pos >= 0 ? static_cast<Dst>(src[static_cast<uint64_t>(pos)]) : sentinel;
            }
        });
        return;
    }
    parallel::parallel_for(out_rows, 16384, [&](unsigned, uint64_t b, uint64_t e) {
        size_t ci = 0;
        for (uint64_t i = b; i < e; ++i) {
            const int64_t raw_pos = indices[i];
            if (raw_pos < 0) {
                dst[i] = sentinel;
                continue;
            }
            const auto pos = static_cast<uint64_t>(raw_pos);
            if (pos < chunks[ci].begin || pos >= chunks[ci].end) {
                auto it = std::upper_bound(chunks.begin(), chunks.end(), pos,
                                           [](uint64_t p, const ResolvedKeyChunk& c) { return p < c.end; });
                ci = static_cast<size_t>(it - chunks.begin());
            }
            const uint64_t local = pos - chunks[ci].begin;
            if (chunks[ci].validity && !cpu::bit(chunks[ci].validity, local)) {
                dst[i] = sentinel;
            } else {
                const auto* src = reinterpret_cast<const Src*>(chunks[ci].values);
                dst[i] = static_cast<Dst>(src[local]);
            }
        }
    });
}

void gather_left_sentinel_cpu(ma_context* ctx, const ChunkedView& col, const int64_t* indices,
                              uint64_t out_rows, uint32_t fill_mode, bool widen_f64, uint8_t* dst) {
    if (!out_rows) return;
    const auto chunks = resolve_key_chunks(ctx, rows_of(col));
    const uint64_t w = col.schema->layout.byte_width;
    const double qnan64 = std::numeric_limits<double>::quiet_NaN();
    const float qnan32 = std::numeric_limits<float>::quiet_NaN();
    if (widen_f64) {
        if (fill_mode == MA_LOOKUP_FILL_SINT_F64) {
            if (w == 1) gather_left_sentinel_typed<int8_t, double>(chunks, indices, out_rows, dst, qnan64);
            else if (w == 2) gather_left_sentinel_typed<int16_t, double>(chunks, indices, out_rows, dst, qnan64);
            else gather_left_sentinel_typed<int32_t, double>(chunks, indices, out_rows, dst, qnan64);
        } else {
            if (w == 1) gather_left_sentinel_typed<uint8_t, double>(chunks, indices, out_rows, dst, qnan64);
            else if (w == 2) gather_left_sentinel_typed<uint16_t, double>(chunks, indices, out_rows, dst, qnan64);
            else gather_left_sentinel_typed<uint32_t, double>(chunks, indices, out_rows, dst, qnan64);
        }
        return;
    }
    if (fill_mode == MA_LOOKUP_FILL_NAN) {
        if (w == 4) gather_left_sentinel_typed<float, float>(chunks, indices, out_rows, dst, qnan32);
        else gather_left_sentinel_typed<double, double>(chunks, indices, out_rows, dst, qnan64);
        return;
    }
    // minus_one or non-widened exact match (sentinel never written when all match)
    switch (w) {
    case 1: gather_left_sentinel_typed<int8_t, int8_t>(chunks, indices, out_rows, dst, int8_t{-1}); return;
    case 2: gather_left_sentinel_typed<int16_t, int16_t>(chunks, indices, out_rows, dst, int16_t{-1}); return;
    case 4: gather_left_sentinel_typed<int32_t, int32_t>(chunks, indices, out_rows, dst, int32_t{-1}); return;
    case 8: gather_left_sentinel_typed<int64_t, int64_t>(chunks, indices, out_rows, dst, int64_t{-1}); return;
    }
}

struct Bytes16 {
    uint64_t lo;
    uint64_t hi;
};

template<class Elem>
void gather_fixed_typed(const std::vector<ResolvedKeyChunk>& chunks, const int64_t* indices,
                        uint64_t out_rows, uint8_t* raw_dst) {
    auto* dst = reinterpret_cast<Elem*>(raw_dst);
    if (chunks.size() == 1) {
        const auto* src = reinterpret_cast<const Elem*>(chunks[0].values);
        parallel::parallel_for(out_rows, 16384, [&](unsigned, uint64_t b, uint64_t e) {
            for (uint64_t i = b; i < e; ++i) {
                dst[i] = src[static_cast<uint64_t>(indices[i])];
            }
        });
        return;
    }
    parallel::parallel_for(out_rows, 16384, [&](unsigned, uint64_t b, uint64_t e) {
        size_t ci = 0;
        for (uint64_t i = b; i < e; ++i) {
            const auto pos = static_cast<uint64_t>(indices[i]);
            if (pos < chunks[ci].begin || pos >= chunks[ci].end) {
                auto it = std::upper_bound(chunks.begin(), chunks.end(), pos,
                                           [](uint64_t p, const ResolvedKeyChunk& c) { return p < c.end; });
                ci = static_cast<size_t>(it - chunks.begin());
            }
            const auto* src = reinterpret_cast<const Elem*>(chunks[ci].values);
            dst[i] = src[pos - chunks[ci].begin];
        }
    });
}

void gather_fixed_into_buffer(ma_context* ctx, const ChunkedView& col, const int64_t* indices,
                              uint64_t out_rows, uint8_t* dst) {
    if (!out_rows) return;
    const uint64_t w = col.schema->layout.byte_width;
    const auto chunks = resolve_key_chunks(ctx, rows_of(col));
    if (!indices) {
        for (const auto& ch : chunks) {
            const uint64_t bytes = (ch.end - ch.begin) * w;
            std::memcpy(dst + ch.begin * w, ch.values, static_cast<size_t>(bytes));
        }
        return;
    }
    switch (w) {
    case 1:
        gather_fixed_typed<uint8_t>(chunks, indices, out_rows, dst);
        return;
    case 2:
        gather_fixed_typed<uint16_t>(chunks, indices, out_rows, dst);
        return;
    case 4:
        gather_fixed_typed<uint32_t>(chunks, indices, out_rows, dst);
        return;
    case 8:
        gather_fixed_typed<uint64_t>(chunks, indices, out_rows, dst);
        return;
    case 16:
        gather_fixed_typed<Bytes16>(chunks, indices, out_rows, dst);
        return;
    default:
        parallel::parallel_for(out_rows, 16384, [&](unsigned, uint64_t b, uint64_t e) {
            size_t ci = 0;
            for (uint64_t i = b; i < e; ++i) {
                const auto pos = static_cast<uint64_t>(indices[i]);
                if (pos < chunks[ci].begin || pos >= chunks[ci].end) {
                    auto it = std::upper_bound(chunks.begin(), chunks.end(), pos,
                                               [](uint64_t p, const ResolvedKeyChunk& c) { return p < c.end; });
                    ci = static_cast<size_t>(it - chunks.begin());
                }
                std::memcpy(dst + i * w, chunks[ci].values + (pos - chunks[ci].begin) * w, static_cast<size_t>(w));
            }
        });
    }
}

bool can_fallback_join_to_cpu(ma_execution execution, const Error& err) noexcept {
    if (!policy::should_fallback_to_cpu(execution, err)) return false;
    return std::string_view(err.what()) != gpu::duplicate_lookup_key;
}
} // namespace

extern "C" {

ma_status ma_table_join_indexers(ma_context* context, const ma_table* left, const ma_table* right,
                                 const int64_t* left_keys, const int64_t* right_keys, int64_t num_keys,
                                 const ma_join_options* options, ma_execution execution,
                                 ma_join_indexers_result* out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "join indexers output pointer is null");
        auto plan = validate_join_common(context, left, right, left_keys, right_keys, num_keys,
                                         options, execution, false, nullptr, nullptr);
        auto run = [&](const JoinPlan& p) {
            check_gpu_join_capability(context, p, false);
            GpuOperationScope gpu_scope(context, p.on_gpu);
            auto res = compute_join_indexers(context, p);
            gpu_scope.complete();
            *out = {res.left_indices.release(), res.right_indices.release(), res.num_rows};
        };
        if (plan.on_gpu && execution == MA_EXECUTION_AUTO) {
            try {
                run(plan);
                return;
            } catch (const Error& err) {
                if (!can_fallback_join_to_cpu(execution, err)) throw;
            }
            plan.on_gpu = false;
        }
        run(plan);
    });
}

ma_status ma_table_join(ma_context* context, const ma_table* left, const ma_table* right,
                        const int64_t* left_keys, const int64_t* right_keys, int64_t num_keys,
                        const char* left_suffix, const char* right_suffix,
                        const ma_join_options* options, ma_execution execution, ma_table** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "join output pointer is null");
        auto plan = validate_join_common(context, left, right, left_keys, right_keys, num_keys,
                                         options, execution, true, left_suffix, right_suffix);
        auto run = [&](const JoinPlan& p) {
            check_gpu_join_capability(context, p, true);
            GpuOperationScope gpu_scope(context, p.on_gpu);
            [&] {
                const bool match_nulls = p.opts.null_keys == MA_NULL_KEYS_MATCH;
                // Fast GPU Route A: fused inner/semi/anti gather (i32 dense or i64 dense/sorted).
                if (auto fused = try_plan_fused_inner(context, p, true)) {
                    try {
#if defined(MA_ENABLE_METAL)
                        auto gathered = fused->is_i64
                            ? gpu::inner_gather_i64(context, fused->keys.left_view, fused->keys.right_view,
                                                    fused->payloads, fused->sides.data(), match_nulls, fused->is_anti)
                            : (fused->is_anti
                                   ? gpu::anti_gather_i32(context, fused->keys.left_view, fused->keys.right_view,
                                                          fused->cardinality, fused->payloads, fused->sides.data(),
                                                          match_nulls)
                                   : gpu::inner_gather_i32(context, fused->keys.left_view, fused->keys.right_view,
                                                           fused->cardinality, fused->payloads, fused->sides.data(),
                                                           match_nulls));
#else
                        auto gathered = gpu::inner_gather_i32(context, fused->keys.left_view, fused->keys.right_view,
                                                              fused->cardinality, fused->payloads, fused->sides.data(),
                                                              match_nulls);
#endif
                        if (p.opts.max_output_rows > 0 && gathered.rows > p.opts.max_output_rows)
                            throw Error(MA_EOVERFLOW, "join output exceeds max_output_rows");
                        std::vector<ChunkedPtr> out_cols;
                        out_cols.reserve(fused->payloads.size());
                        for (size_t i = 0; i < fused->payloads.size(); ++i) {
                            const auto& f_sc = p.out_schema->children[i];
                            auto arr = result_array(context, f_sc, gathered.rows, 0, nullptr, std::move(gathered.values[i]));
                            out_cols.push_back(make_chunked(context, f_sc, {std::move(arr)}));
                        }
                        *out = make_table(context, p.out_schema, std::move(out_cols),
                                          static_cast<int64_t>(gathered.rows), {}).release();
                        return;
                    } catch (const Error& err) {
                        if (err.status != MA_ENOTSUP || std::string_view(err.what()) != gpu::bounded_lookup_key)
                            throw;
                    }
                }

                // Fast GPU Route B: fused single/multi-payload unique LEFT join gather (C5, with MA_EOOM fallback).
                if (p.on_gpu && p.opts.kind == MA_JOIN_LEFT && p.opts.uniqueness == MA_JOIN_BUILD_UNIQUE &&
                    p.left_keys.size() == 1 && !p.right_payloads.empty() && p.right_payloads.size() <= 32) {
                    const auto lrows = static_cast<uint64_t>(p.left.rows);
                    const auto rrows = static_cast<uint64_t>(p.right.rows);
                    if (lrows <= UINT32_MAX && rrows <= UINT32_MAX &&
                        (p.opts.max_output_rows == 0 || lrows <= p.opts.max_output_rows)) {
                        bool all_plain_fixed = true;
                        for (size_t rj : p.right_payloads) {
                            const auto& col = p.right.columns[rj];
                            const auto w = col.schema->layout.byte_width;
                            if (col.schema->layout.kind != LayoutKind::Fixed || col.schema->dictionary ||
                                extension(*col.schema) || (w != 1 && w != 2 && w != 4 && w != 8)) {
                                all_plain_fixed = false;
                                break;
                            }
                        }
                        if (all_plain_fixed) {
                            const auto lk_idx = p.left_keys[0], rk_idx = p.right_keys[0];
                            if (auto fast = try_align_single_integer_key(context, p.left.columns[lk_idx],
                                                                         (*p.left.handles)[lk_idx].get(),
                                                                         p.right.columns[rk_idx],
                                                                         (*p.right.handles)[rk_idx].get())) {
                                const bool is_i64 = (fast->left_view.schema->format == "l");
                                const bool is_single_i64 = is_i64 && p.right_payloads.size() == 1 &&
                                    p.right.columns[p.right_payloads[0]].schema->format == "l";
                                if (is_single_i64) {
                                    const auto& rpay = p.right.columns[p.right_payloads[0]];
                                    try {
                                        auto gathered = gpu::left_lookup_i64(context, fast->left_view, fast->right_view,
                                                                             &rpay, match_nulls);
                                        std::vector<ChunkedPtr> out_cols;
                                        out_cols.reserve(p.left.columns.size() + 1);
                                        auto root = std::make_shared<Schema>(*p.out_schema);
                                        root->children.clear();
                                        for (size_t i = 0; i < p.left.columns.size(); ++i) {
                                            auto col = rename_chunked_zero_copy(context, p.left.columns[i],
                                                                                (*p.left.handles)[i].get(), p.out_names[i]);
                                            root->children.push_back(chunked_data(col.get(), context).schema);
                                            out_cols.push_back(std::move(col));
                                        }
                                        const auto& pay_sc = p.out_schema->children.back();
                                        auto arr = result_array(context, pay_sc, lrows, gathered.nulls,
                                                                std::move(gathered.validity), std::move(gathered.values));
                                        root->children.push_back(pay_sc);
                                        out_cols.push_back(make_chunked(context, pay_sc, {std::move(arr)}));
                                        *out = make_table(context, std::move(root), std::move(out_cols),
                                                          p.left.rows, {}).release();
                                        return;
                                    } catch (const Error& err) {
                                        if (err.status != MA_EOOM) throw;
                                    }
                                }
#if defined(MA_ENABLE_METAL)
                                else {
                                    uint64_t dense_slots = 0;
                                    if (is_i64) {
                                        dense_slots = rrows;
                                    } else if (auto card = dense_i32_cardinality_of(
                                                   context, fast->right_view, fast->dense_i32_cardinality)) {
                                        dense_slots = *card;
                                    }
                                    // dense_slots == 0 on i32 signals sparse key -> Slot A32 hash directly.
                                    {
                                        std::vector<ChunkedView> rviews;
                                        rviews.reserve(p.right_payloads.size());
                                        for (size_t rj : p.right_payloads) rviews.push_back(p.right.columns[rj]);
                                        std::vector<uint32_t> fmodes(rviews.size(), MA_LOOKUP_FILL_ARROW);
                                        std::vector<BufferPtr> vals, valid;
                                        std::vector<uint64_t> nulls;
                                        std::vector<uint8_t> widened;
                                        uint64_t unmatched = 0;
                                        try {
                                            gpu::left_lookup_gather_multi(
                                                context, fast->left_view, fast->right_view,
                                                is_i64 ? 8u : 4u, dense_slots,
                                                rviews, fmodes, match_nulls, false,
                                                vals, valid, nulls, widened, unmatched);
                                            const size_t n_left = p.left.columns.size();
                                            std::vector<ChunkedPtr> out_cols;
                                            out_cols.reserve(n_left + rviews.size());
                                            auto root = std::make_shared<Schema>(*p.out_schema);
                                            root->children.clear();
                                            for (size_t i = 0; i < n_left; ++i) {
                                                auto col = rename_chunked_zero_copy(
                                                    context, p.left.columns[i], (*p.left.handles)[i].get(), p.out_names[i]);
                                                root->children.push_back(chunked_data(col.get(), context).schema);
                                                out_cols.push_back(std::move(col));
                                            }
                                            for (size_t j = 0; j < rviews.size(); ++j) {
                                                const auto& pay_sc = p.out_schema->children[n_left + j];
                                                auto arr = result_array(context, pay_sc, lrows, nulls[j],
                                                                        std::move(valid[j]), std::move(vals[j]));
                                                root->children.push_back(pay_sc);
                                                out_cols.push_back(make_chunked(context, pay_sc, {std::move(arr)}));
                                            }
                                            *out = make_table(context, std::move(root), std::move(out_cols),
                                                              p.left.rows, {}).release();
                                            return;
                                        } catch (const Error& err) {
                                            if (err.status != MA_EOOM &&
                                                !(err.status == MA_ENOTSUP &&
                                                  std::string_view(err.what()) == gpu::bounded_lookup_key)) {
                                                throw;
                                            }
                                        }
                                    }
                                }
#endif
                            }
                        }
                    }
                }

                auto idx = compute_join_indexers(context, p);
                std::vector<ChunkedPtr> out_cols;

                if (p.opts.kind == MA_JOIN_SEMI || p.opts.kind == MA_JOIN_ANTI) {
                    out_cols = gather_columns(context, p.left.columns, p.out_schema->children,
                                              static_cast<uint64_t>(p.left.rows), idx.left_indices, false, p.on_gpu);
                    *out = make_table(context, p.out_schema, std::move(out_cols), idx.num_rows, {}).release();
                    return;
                }

                const size_t n_left = p.left.columns.size();
                out_cols.reserve(n_left + p.right_payloads.size());

                std::vector<std::shared_ptr<const Schema>> left_target_schemas(
                    p.out_schema->children.begin(), p.out_schema->children.begin() + static_cast<std::ptrdiff_t>(n_left));
                std::vector<std::shared_ptr<const Schema>> right_target_schemas(
                    p.out_schema->children.begin() + static_cast<std::ptrdiff_t>(n_left), p.out_schema->children.end());
                std::vector<ChunkedView> right_views;
                right_views.reserve(p.right_payloads.size());
                for (size_t rj : p.right_payloads) right_views.push_back(p.right.columns[rj]);

                if (!idx.left_indices) {
                    // LEFT + BUILD_UNIQUE: retain left columns zero-copy!
                    auto root = std::make_shared<Schema>(*p.out_schema);
                    root->children.clear();
                    for (size_t i = 0; i < n_left; ++i) {
                        auto col = rename_chunked_zero_copy(context, p.left.columns[i],
                                                            (*p.left.handles)[i].get(), p.out_names[i]);
                        root->children.push_back(chunked_data(col.get(), context).schema);
                        out_cols.push_back(std::move(col));
                    }
                    auto r_cols = gather_columns(context, right_views, right_target_schemas,
                                                 static_cast<uint64_t>(p.right.rows), idx.right_indices, true, p.on_gpu);
                    for (size_t j = 0; j < r_cols.size(); ++j) {
                        root->children.push_back(right_target_schemas[j]);
                        out_cols.push_back(std::move(r_cols[j]));
                    }
                    *out = make_table(context, std::move(root), std::move(out_cols), idx.num_rows, {}).release();
                    return;
                }

                auto l_cols = gather_columns(context, p.left.columns, left_target_schemas,
                                             static_cast<uint64_t>(p.left.rows), idx.left_indices, false, p.on_gpu);
                auto r_cols = gather_columns(context, right_views, right_target_schemas,
                                             static_cast<uint64_t>(p.right.rows), idx.right_indices,
                                             p.opts.kind == MA_JOIN_LEFT, p.on_gpu);
                for (auto& c : l_cols) out_cols.push_back(std::move(c));
                for (auto& c : r_cols) out_cols.push_back(std::move(c));
                *out = make_table(context, p.out_schema, std::move(out_cols), idx.num_rows, {}).release();
            }();
            gpu_scope.complete();
        };

        if (plan.on_gpu && execution == MA_EXECUTION_AUTO) {
            try {
                run(plan);
                return;
            } catch (const Error& err) {
                if (!can_fallback_join_to_cpu(execution, err)) throw;
            }
            plan.on_gpu = false;
        }
        run(plan);
    });
}

ma_status ma_table_join_writable(ma_context* context, const ma_table* left, const ma_table* right,
                                 const int64_t* left_keys, const int64_t* right_keys, int64_t num_keys,
                                 const char* left_suffix, const char* right_suffix,
                                 const ma_join_options* options, ma_execution execution,
                                 struct ArrowSchema* out_schema, ma_writable_buffer** out_leases,
                                 int64_t num_leases, int64_t* out_num_rows) {
    return api(context, [&] {
        if (!out_num_rows || num_leases < 0 || (num_leases > 0 && !out_leases))
            throw Error(MA_EINVAL, "invalid writable join output pointers");
        if (out_schema && out_schema->release)
            throw Error(MA_EINVAL, "writable join out_schema must be empty");
        const uint64_t leases_bytes = static_cast<uint64_t>(num_leases) * sizeof(*out_leases);
        if (overlapping_outputs(out_num_rows, sizeof(*out_num_rows), out_leases, leases_bytes) ||
            overlapping_outputs(out_schema, sizeof(*out_schema), out_num_rows, sizeof(*out_num_rows)) ||
            overlapping_outputs(out_schema, sizeof(*out_schema), out_leases, leases_bytes))
            throw Error(MA_EINVAL, "writable join requires distinct output locations");

        auto plan = validate_join_common(context, left, right, left_keys, right_keys, num_keys,
                                         options, execution, true, left_suffix, right_suffix, true);
        if (static_cast<size_t>(num_leases) != plan.out_schema->children.size())
            throw Error(MA_EINVAL, "writable join num_leases does not match output column count");

        if (plan.opts.flags & MA_JOIN_WRITABLE_RIGHT_INDEXER) {
            auto run_indexer = [&](const JoinPlan& p) {
                check_gpu_join_capability(context, p, false);
                GpuOperationScope gpu_scope(context, p.on_gpu);
                auto owner = std::make_unique<ma_writable_buffer>(context);
                auto pos = compute_unique_lookup_positions(context, p, false);
                const auto lrows = static_cast<uint64_t>(p.left.rows);
                if (p.opts.max_output_rows > 0 && lrows > p.opts.max_output_rows)
                    throw Error(MA_EOVERFLOW, "join output exceeds max_output_rows");
                if (p.on_gpu && lrows > UINT32_MAX)
                    throw Error(MA_ENOTSUP, "GPU join supports fewer than 2^32 output rows");
                owner->values = std::move(pos.values);
                if (out_schema) export_schema(p.out_schema, out_schema);
                out_leases[0] = owner.release();
                *out_num_rows = p.left.rows;
                gpu_scope.complete();
            };
            if (plan.on_gpu && execution == MA_EXECUTION_AUTO) {
                try {
                    run_indexer(plan);
                    return;
                } catch (const Error& err) {
                    if (!can_fallback_join_to_cpu(execution, err)) throw;
                }
                plan.on_gpu = false;
            }
            run_indexer(plan);
            return;
        }

        // H6: Optional right-only / sentinel-filled writable LEFT + BUILD_UNIQUE join gather
        // requested via internal root schema metadata `ma:left_fill` (keeps plain ABI v1 ENOTSUP unchanged).
        const auto left_fill_meta = (plan.opts.kind == MA_JOIN_LEFT &&
                                     plan.opts.uniqueness == MA_JOIN_BUILD_UNIQUE &&
                                     !plan.right_payloads.empty())
            ? find_metadata_value(plan.right.schema->metadata, "ma:left_fill")
            : std::nullopt;
        if (left_fill_meta) {
            std::vector<uint32_t> fill_modes;
            fill_modes.reserve(plan.right_payloads.size());
            size_t start = 0;
            while (start <= left_fill_meta->size()) {
                const size_t comma = left_fill_meta->find(',', start);
                const auto tok = comma == std::string_view::npos
                    ? left_fill_meta->substr(start)
                    : left_fill_meta->substr(start, comma - start);
                if (tok == "m1") fill_modes.push_back(MA_LOOKUP_FILL_MINUS_ONE);
                else if (tok == "nan") fill_modes.push_back(MA_LOOKUP_FILL_NAN);
                else if (tok == "f64") fill_modes.push_back(MA_LOOKUP_FILL_SINT_F64); // refined per sign below
                else throw Error(MA_ENOTSUP, "unsupported ma:left_fill token");
                if (comma == std::string_view::npos) break;
                start = comma + 1;
            }
            if (fill_modes.size() != plan.right_payloads.size() || fill_modes.size() > 32)
                throw Error(MA_ENOTSUP, "ma:left_fill length does not match right payload count");
            for (size_t j = 0; j < plan.right_payloads.size(); ++j) {
                const auto& sc = *plan.right.columns[plan.right_payloads[j]].schema;
                const auto w = sc.layout.byte_width;
                if (sc.layout.kind != LayoutKind::Fixed || sc.dictionary || extension(sc))
                    throw Error(MA_ENOTSUP, "writable left fill requires plain fixed-width right payloads");
                if (fill_modes[j] == MA_LOOKUP_FILL_MINUS_ONE) {
                    if (sc.format != "c" && sc.format != "s" && sc.format != "i" && sc.format != "l")
                        throw Error(MA_ENOTSUP, "minus_one fill requires signed integer column");
                } else if (fill_modes[j] == MA_LOOKUP_FILL_NAN) {
                    if ((sc.format != "f" && sc.format != "g") || (w != 4 && w != 8))
                        throw Error(MA_ENOTSUP, "nan fill requires float32 or float64 column");
                } else {
                    if (sc.format == "c" || sc.format == "s" || sc.format == "i") {
                        fill_modes[j] = MA_LOOKUP_FILL_SINT_F64;
                    } else if (sc.format == "C" || sc.format == "S" || sc.format == "I") {
                        fill_modes[j] = MA_LOOKUP_FILL_UINT_F64;
                    } else {
                        throw Error(MA_ENOTSUP, "f64 fill requires 1, 2 or 4 byte integer column");
                    }
                }
            }
            const bool skip_left =
                find_metadata_value(plan.left.schema->metadata, "ma:skip_left_leases") == std::string_view("1");
            if (!skip_left) {
                for (size_t i = 0; i < plan.left.columns.size(); ++i) {
                    const auto& sc = *plan.left.columns[i].schema;
                    const auto w = sc.layout.byte_width;
                    if (sc.layout.kind != LayoutKind::Fixed || sc.dictionary || extension(sc) ||
                        (w != 1 && w != 2 && w != 4 && w != 8 && w != 16) || total_nulls(plan.left.columns[i]) > 0)
                        throw Error(MA_ENOTSUP, "writable join requires non-null fixed-width left columns");
                }
            }
            auto run_left_sentinel = [&](const JoinPlan& p) {
                check_gpu_join_capability(context, p, false);
                GpuOperationScope gpu_scope(context, p.on_gpu);
                const auto lrows = static_cast<uint64_t>(p.left.rows);
                const auto rrows = static_cast<uint64_t>(p.right.rows);
                if (p.opts.max_output_rows > 0 && lrows > p.opts.max_output_rows)
                    throw Error(MA_EOVERFLOW, "join output exceeds max_output_rows");
                if (p.on_gpu && (lrows > UINT32_MAX || rrows > UINT32_MAX))
                    throw Error(MA_ENOTSUP, "GPU join supports fewer than 2^32 rows");

                const size_t n_left = p.left.columns.size();
                const size_t n_right = p.right_payloads.size();
                std::vector<std::unique_ptr<ma_writable_buffer>> owners;
                owners.reserve(static_cast<size_t>(num_leases));
                for (int64_t i = 0; i < num_leases; ++i)
                    owners.push_back(std::make_unique<ma_writable_buffer>(context));
                auto export_root = std::make_shared<Schema>(*p.out_schema);
                for (auto& ch_const : export_root->children) {
                    auto ch = std::make_shared<Schema>(*ch_const);
                    ch->flags &= ~ARROW_FLAG_NULLABLE;
                    ch_const = std::move(ch);
                }

                std::vector<uint8_t> widened(n_right, 0);
                bool used_gpu_fused = false;
#if defined(MA_ENABLE_METAL)
                if (p.on_gpu && skip_left && p.left_keys.size() == 1) {
                    const auto lk_idx = p.left_keys[0], rk_idx = p.right_keys[0];
                    if (auto fast = try_align_single_integer_key(context, p.left.columns[lk_idx],
                                                                 (*p.left.handles)[lk_idx].get(),
                                                                 p.right.columns[rk_idx],
                                                                 (*p.right.handles)[rk_idx].get())) {
                        const bool is_i64 = (fast->left_view.schema->format == "l");
                        uint64_t dense_slots = 0;
                        if (is_i64) dense_slots = rrows;
                        else if (auto card = dense_i32_cardinality_of(
                                     context, fast->right_view, fast->dense_i32_cardinality))
                            dense_slots = *card;
                        // dense_slots == 0 on i32 signals sparse key -> Slot A32 hash directly.
                        {
                            std::vector<ChunkedView> rviews;
                            rviews.reserve(n_right);
                            for (size_t rj : p.right_payloads) rviews.push_back(p.right.columns[rj]);
                            std::vector<BufferPtr> vals, valid;
                            std::vector<uint64_t> nulls;
                            uint64_t unmatched = 0;
                            try {
                                gpu::left_lookup_gather_multi(
                                    context, fast->left_view, fast->right_view,
                                    is_i64 ? 8u : 4u, dense_slots,
                                    rviews, fill_modes, p.opts.null_keys == MA_NULL_KEYS_MATCH, false,
                                    vals, valid, nulls, widened, unmatched);
                                for (size_t j = 0; j < n_right; ++j)
                                    owners[n_left + j]->values = std::move(vals[j]);
                                used_gpu_fused = true;
                            } catch (const Error& err) {
                                if (err.status != MA_ENOTSUP ||
                                    std::string_view(err.what()) != gpu::bounded_lookup_key)
                                    throw;
                            }
                        }
                    }
                }
#endif
                if (!used_gpu_fused) {
                    auto pos = compute_unique_lookup_positions(context, p, false);
                    if (lrows > 0) {
                        const int64_t* r_ptr = reinterpret_cast<const int64_t*>(read(pos.values.get(), context).data);
                        uint64_t total_cap = 0;
                        std::vector<uint64_t> byte_sizes(static_cast<size_t>(num_leases), 0);
                        if (!skip_left) {
                            for (size_t i = 0; i < n_left; ++i) {
                                const uint64_t b = cpu::multiply(lrows, p.left.columns[i].schema->layout.byte_width,
                                                                 "writable left join size overflow");
                                byte_sizes[i] = b;
                                total_cap = cpu::add(total_cap, padded_capacity(b, context),
                                                     "writable left join capacity overflow");
                            }
                        }
                        for (size_t j = 0; j < n_right; ++j) {
                            const auto& col = p.right.columns[p.right_payloads[j]];
                            const bool can_widen = (fill_modes[j] == MA_LOOKUP_FILL_SINT_F64 ||
                                                    fill_modes[j] == MA_LOOKUP_FILL_UINT_F64);
                            const bool do_widen = can_widen && (pos.nulls > 0 || total_nulls(col) > 0);
                            widened[j] = do_widen ? 1 : 0;
                            const uint64_t out_w = do_widen ? sizeof(double) : col.schema->layout.byte_width;
                            const uint64_t b = cpu::multiply(lrows, out_w, "writable left join size overflow");
                            byte_sizes[n_left + j] = b;
                            total_cap = cpu::add(total_cap, padded_capacity(b, context),
                                                 "writable left join capacity overflow");
                        }
                        auto res = reserve(context, total_cap);
                        for (size_t i = 0; i < static_cast<size_t>(num_leases); ++i) {
                            if (byte_sizes[i] > 0)
                                owners[i]->values = allocate_reserved(context, res, byte_sizes[i], Fill::unfilled);
                        }
                        if (!skip_left) {
                            for (size_t i = 0; i < n_left; ++i) {
                                gather_fixed_into_buffer(context, p.left.columns[i], nullptr, lrows,
                                                         mutable_data(owners[i]->values.get()));
                            }
                        }
                        for (size_t j = 0; j < n_right; ++j) {
                            gather_left_sentinel_cpu(context, p.right.columns[p.right_payloads[j]], r_ptr, lrows,
                                                     fill_modes[j], widened[j] != 0,
                                                     mutable_data(owners[n_left + j]->values.get()));
                        }
                    }
                }
                for (size_t j = 0; j < n_right; ++j) {
                    if (widened[j]) {
                        auto f64_sc = std::make_shared<Schema>(*export_root->children[n_left + j]);
                        f64_sc->format = "g";
                        f64_sc->layout = {LayoutKind::Fixed, sizeof(double)};
                        f64_sc->flags &= ~ARROW_FLAG_NULLABLE;
                        export_root->children[n_left + j] = std::move(f64_sc);
                    }
                }
                if (out_schema) export_schema(export_root, out_schema);
                for (size_t i = 0; i < owners.size(); ++i)
                    out_leases[i] = owners[i].release();
                *out_num_rows = p.left.rows;
                gpu_scope.complete();
            };
            if (plan.on_gpu && execution == MA_EXECUTION_AUTO) {
                try {
                    run_left_sentinel(plan);
                    return;
                } catch (const Error& err) {
                    if (!can_fallback_join_to_cpu(execution, err)) throw;
                }
                plan.on_gpu = false;
            }
            run_left_sentinel(plan);
            return;
        }

        if (plan.opts.kind == MA_JOIN_LEFT && !plan.right_payloads.empty())
            throw Error(MA_ENOTSUP, "writable join requires non-nullable fixed-width output columns");

        auto check_writable_col = [&](const ChunkedView& col, bool key_exempt_null) {
            const auto& sc = *col.schema;
            const auto w = sc.layout.byte_width;
            if (sc.layout.kind != LayoutKind::Fixed || sc.dictionary || extension(sc) ||
                (w != 1 && w != 2 && w != 4 && w != 8 && w != 16))
                throw Error(MA_ENOTSUP, "writable join requires plain fixed-width 1, 2, 4, 8 or 16 byte columns");
            if (!key_exempt_null && total_nulls(col) > 0)
                throw Error(MA_ENOTSUP, "writable join requires non-null output columns");
        };

        for (size_t i = 0; i < plan.left.columns.size(); ++i) {
            bool exempt = false;
            if (plan.opts.kind == MA_JOIN_INNER) {
                for (size_t k = 0; k < plan.left_keys.size(); ++k) {
                    if (plan.left_keys[k] == i &&
                        (plan.opts.null_keys == MA_NULL_KEYS_NEVER ||
                         total_nulls(plan.right.columns[plan.right_keys[k]]) == 0)) {
                        exempt = true;
                        break;
                    }
                }
            }
            check_writable_col(plan.left.columns[i], exempt);
        }
        if (plan.opts.kind == MA_JOIN_INNER) {
            for (size_t rj : plan.right_payloads) check_writable_col(plan.right.columns[rj], false);
        }

        for (auto& child_const : plan.out_schema->children) {
            auto child = std::make_shared<Schema>(*child_const);
            child->flags &= ~ARROW_FLAG_NULLABLE;
            child_const = std::move(child);
        }

        auto run_writable = [&](const JoinPlan& p) {
            check_gpu_join_capability(context, p, true);
            GpuOperationScope gpu_scope(context, p.on_gpu);
            [&] {
                std::vector<std::unique_ptr<ma_writable_buffer>> owners;
                owners.reserve(static_cast<size_t>(num_leases));
                for (int64_t i = 0; i < num_leases; ++i)
                    owners.push_back(std::make_unique<ma_writable_buffer>(context));

                // Fast GPU Route: fused inner_gather (i32 dense or i64 dense/sorted) directly into private leases!
                if (auto fused = try_plan_fused_inner(context, p)) {
                    try {
#if defined(MA_ENABLE_METAL)
                        auto gathered = fused->is_i64
                            ? gpu::inner_gather_i64(context, fused->keys.left_view, fused->keys.right_view,
                                                    fused->payloads, fused->sides.data(),
                                                    p.opts.null_keys == MA_NULL_KEYS_MATCH)
                            : gpu::inner_gather_i32(context, fused->keys.left_view, fused->keys.right_view,
                                                    fused->cardinality, fused->payloads, fused->sides.data(),
                                                    p.opts.null_keys == MA_NULL_KEYS_MATCH);
#else
                        auto gathered = gpu::inner_gather_i32(context, fused->keys.left_view, fused->keys.right_view,
                                                              fused->cardinality, fused->payloads, fused->sides.data(),
                                                              p.opts.null_keys == MA_NULL_KEYS_MATCH);
#endif
                        if (p.opts.max_output_rows > 0 && gathered.rows > p.opts.max_output_rows)
                            throw Error(MA_EOVERFLOW, "join output exceeds max_output_rows");
                        for (size_t i = 0; i < owners.size(); ++i)
                            owners[i]->values = std::move(gathered.values[i]);
                        if (out_schema) export_schema(p.out_schema, out_schema);
                        for (size_t i = 0; i < owners.size(); ++i)
                            out_leases[i] = owners[i].release();
                        *out_num_rows = static_cast<int64_t>(gathered.rows);
                        return;
                    } catch (const Error& err) {
                        if (err.status != MA_ENOTSUP || std::string_view(err.what()) != gpu::bounded_lookup_key)
                            throw;
                    }
                }

                // General Route: compute indexers and gather into private owned buffers.
                auto idx = compute_join_indexers(context, p);
                const auto rows = static_cast<uint64_t>(idx.num_rows);
                if (rows > 0 && num_leases > 0) {
                    uint64_t total_cap = 0;
                    std::vector<uint64_t> byte_sizes(static_cast<size_t>(num_leases));
                    for (int64_t i = 0; i < num_leases; ++i) {
                        const uint64_t w = p.out_schema->children[static_cast<size_t>(i)]->layout.byte_width;
                        const uint64_t b = cpu::multiply(rows, w, "writable join output size overflow");
                        byte_sizes[static_cast<size_t>(i)] = b;
                        total_cap = cpu::add(total_cap, padded_capacity(b, context), "writable join capacity overflow");
                    }
                    auto res = reserve(context, total_cap);
                    const Fill out_fill = p.on_gpu ? Fill::device_unfilled : Fill::unfilled;
                    for (int64_t i = 0; i < num_leases; ++i) {
                        owners[static_cast<size_t>(i)]->values =
                            allocate_reserved(context, res, byte_sizes[static_cast<size_t>(i)], out_fill);
                    }

                    if (p.on_gpu) {
                        std::vector<ChunkedView> gather_cols;
                        std::vector<uint32_t> sides;
                        std::vector<ma_buffer*> out_bufs;
                        gather_cols.reserve(static_cast<size_t>(num_leases));
                        sides.reserve(static_cast<size_t>(num_leases));
                        out_bufs.reserve(static_cast<size_t>(num_leases));
                        const size_t n_left = p.left.columns.size();
                        for (size_t i = 0; i < n_left; ++i) {
                            gather_cols.push_back(p.left.columns[i]);
                            sides.push_back(0);
                            out_bufs.push_back(owners[i]->values.get());
                        }
                        if (p.opts.kind == MA_JOIN_INNER) {
                            for (size_t j = 0; j < p.right_payloads.size(); ++j) {
                                gather_cols.push_back(p.right.columns[p.right_payloads[j]]);
                                sides.push_back(1);
                                out_bufs.push_back(owners[n_left + j]->values.get());
                            }
                        }
                        const ma_buffer* l_buf = idx.left_indices
                            ? column_data(idx.left_indices.get(), context)->buffers[1].get()
                            : nullptr;
                        const ma_buffer* r_buf = idx.right_indices
                            ? column_data(idx.right_indices.get(), context)->buffers[1].get()
                            : nullptr;
                        gpu::gather_writable_fixed(context, gather_cols, sides, l_buf, r_buf, rows, out_bufs);
                    } else {
                        const int64_t* l_ptr = idx.left_indices
                            ? reinterpret_cast<const int64_t*>(
                                read(column_data(idx.left_indices.get(), context)->buffers[1].get(), context).data)
                            : nullptr;
                        const int64_t* r_ptr = idx.right_indices
                            ? reinterpret_cast<const int64_t*>(
                                read(column_data(idx.right_indices.get(), context)->buffers[1].get(), context).data)
                            : nullptr;

                        const size_t n_left = p.left.columns.size();
                        for (size_t i = 0; i < n_left; ++i) {
                            gather_fixed_into_buffer(context, p.left.columns[i], l_ptr, rows,
                                                     mutable_data(owners[i]->values.get()));
                        }
                        if (p.opts.kind == MA_JOIN_INNER) {
                            for (size_t j = 0; j < p.right_payloads.size(); ++j) {
                                const size_t rj = p.right_payloads[j];
                                gather_fixed_into_buffer(context, p.right.columns[rj], r_ptr, rows,
                                                         mutable_data(owners[n_left + j]->values.get()));
                            }
                        }
                    }
                }

                if (out_schema) export_schema(p.out_schema, out_schema);
                for (size_t i = 0; i < owners.size(); ++i)
                    out_leases[i] = owners[i].release();
                *out_num_rows = idx.num_rows;
            }();
            gpu_scope.complete();
        };

        if (plan.on_gpu && execution == MA_EXECUTION_AUTO) {
            try {
                run_writable(plan);
                return;
            } catch (const Error& err) {
                if (!can_fallback_join_to_cpu(execution, err)) throw;
            }
            plan.on_gpu = false;
        }
        run_writable(plan);
    });
}

void ma_writable_buffer_retain(ma_writable_buffer* buffer) {
    if (buffer && buffer->pid == getpid()) buffer->refs.fetch_add(1, std::memory_order_relaxed);
}

void ma_writable_buffer_release(ma_writable_buffer* buffer) {
    if (buffer && buffer->pid == getpid() && buffer->refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
        delete buffer;
}

ma_status ma_writable_buffer_data(const ma_writable_buffer* buffer, void** data, uint64_t* bytes) {
    if (!buffer) return MA_EINVAL;
    if (buffer->pid != getpid()) return MA_ESTATE;
    return api(buffer->context, [&] {
        if (!data || !bytes || overlapping_outputs(data, sizeof(*data), bytes, sizeof(*bytes)))
            throw Error(MA_EINVAL, "writable buffer data requires distinct output locations");
        const auto view = buffer->values ? read(buffer->values.get(), buffer->context) : ReadView{nullptr, 0};
        void* pointer = buffer->values ? mutable_data(buffer->values.get()) : nullptr;
        *data = pointer;
        *bytes = view.size;
    });
}

ma_status ma_chunked_fused_star_i64(ma_context* context, const ma_chunked_column* fact_keys,
                                    const ma_chunked_column* amount, const ma_chunked_column* dim_keys,
                                    const ma_chunked_column* region, int64_t threshold,
                                    ma_column** group_keys, ma_column** row_counts,
                                    ma_column** valid_counts, ma_column** sums) {
    return api(context, [&] {
        ma_column** outputs[] = {group_keys, row_counts, valid_counts, sums};
        for (size_t i = 0; i < std::size(outputs); ++i) {
            if (!outputs[i]) throw Error(MA_EINVAL, "group stats requires four distinct output locations");
            for (size_t j = 0; j < i; ++j)
                if (overlapping_outputs(outputs[i], sizeof(ma_column*), outputs[j], sizeof(ma_column*)))
                    throw Error(MA_EINVAL, "group stats requires four distinct output locations");
        }
        const auto facts = chunked_data(fact_keys, context), amounts = chunked_data(amount, context);
        const auto dims = chunked_data(dim_keys, context), regions = chunked_data(region, context);
        for (const auto* input : {&facts, &amounts, &dims, &regions}) {
            const auto& schema = *input->schema;
            if (schema.format != "l" || schema.dictionary || extension(schema))
                throw Error(MA_ENOTSUP, "fused star requires plain int64 inputs");
        }
        if (facts.offsets->back() != amounts.offsets->back())
            throw Error(MA_EINVAL, "fact key and amount lengths differ");
        if (dims.offsets->back() != regions.offsets->back())
            throw Error(MA_EINVAL, "dimension key and region lengths differ");

        auto result = gpu::fused_star_i64(context, facts, amounts, dims, regions, threshold);
        *group_keys = result.keys.release();
        *row_counts = result.rows.release();
        *valid_counts = result.valid.release();
        *sums = result.sums.release();
    });
}
} // extern "C"
