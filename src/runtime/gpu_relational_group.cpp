#include "gpu_group_detail.hpp"
#include "gpu_internal.hpp"
#include "gpu_scan_u32.hpp"
#include "ma/detail/keys.hpp"
#include "ma/detail/parallel.hpp"
#include "ma/detail/relational_group.hpp"
#include "ma/detail/sort.hpp"
#include "../kernels/relational_group.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

namespace ma::detail::gpu {
namespace {
using cpu::multiply;

uint64_t read_u64(const BufferPtr& buffer, ma_context* context, uint64_t index) {
    uint64_t value = 0;
    std::memcpy(&value, read(buffer.get(), context).data + index * sizeof(value), sizeof(value));
    return value;
}

bool col_has_any_null(const ChunkedView& col) {
    if (!col.chunks) return false;
    for (const auto& ch : *col.chunks) {
        if (!ch || !ch->length) continue;
        if (ch->null_count > 0) return true;
        if (ch->null_count < 0 && !ch->buffers.empty() && ch->buffers[0]) return true;
    }
    return false;
}

uint32_t estimate_hash_slots_from_hll(ma_context* context, const BufferPtr& hll, uint64_t maximum) {
    const auto* regs = reinterpret_cast<const uint32_t*>(read(hll.get(), context).data);
    constexpr double m = static_cast<double>(MA_GROUP_HLL_REGS);
    constexpr double alpha_m = 0.7213 / (1.0 + 1.079 / m);
    double inv_sum = 0.0;
    uint32_t zeros = 0;
    for (uint32_t i = 0; i < MA_GROUP_HLL_REGS; ++i) {
        const uint32_t r = regs[i];
        if (r == 0) ++zeros;
        inv_sum += std::ldexp(1.0, -static_cast<int>(r));
    }
    double est = (alpha_m * m * m) / inv_sum;
    if (est <= 2.5 * m && zeros > 0) {
        est = m * std::log(m / static_cast<double>(zeros));
    }
    // Add 256 to cover any dense-only tiles whose keys (<256) did not touch HLL.
    const double padded = (est + 256.0) * 2.5;
    uint64_t target = std::bit_ceil(std::max<uint64_t>(512, static_cast<uint64_t>(std::ceil(padded))));
    const uint64_t headroom = available_headroom_bytes(context);
    const uint64_t budget_slots = headroom / (sizeof(MAGroupSlot) * 2);
    if (budget_slots >= 512 && target > budget_slots) {
        target = std::bit_floor(budget_slots);
    }
    return static_cast<uint32_t>(std::min<uint64_t>(maximum, std::max<uint64_t>(512, target)));
}

struct OneChunkView {
    std::vector<ArrayPtr> chunks;
    std::vector<int64_t> offsets;
    ChunkedView view;
    explicit OneChunkView(ArrayPtr data)
        : chunks{std::move(data)}, offsets{0, chunks[0]->length}, view{chunks[0]->schema, &chunks, &offsets} {}
    OneChunkView(const OneChunkView&) = delete;
    OneChunkView& operator=(const OneChunkView&) = delete;
};

void ensure_blocks_64(ma_context* context, uint64_t num_groups, const ma_buffer* seg_offsets, GroupAggCache& cache) {
    if (cache.has_blocks_64) return;
    auto block_counts = scratch(context, multiply(num_groups, sizeof(uint64_t), "agg scratch overflow"),
                                Fill::device_unfilled);
    auto block_starts = scratch(context, multiply(num_groups + 1, sizeof(uint64_t), "agg scratch overflow"),
                                Fill::device_unfilled);
    auto max_blocks = scratch(context, sizeof(uint32_t), Fill::device_zero);
    auto scan_flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
    const Scan scan_segs = prepare_scan(context, num_groups);
    const MAGroupCsrParams cp{num_groups, 0, 0, 0, 0, 0, 0};
    {
        Batch batch(context);
        batch.dispatch("ma_group_block_counts_64", cp,
                       {bind_new(seg_offsets, context), bind_new(block_counts, context),
                        bind_new(max_blocks, context)},
                       groups(num_groups, MA_GPU_THREADS));
        encode_scan(batch, context, scan_segs, bind_new(block_counts, context), bind_new(block_starts, context),
                    bind_new(scan_flags, context));
        batch.commit_and_wait();
    }
    cache.total_blocks_64 = read_u64(block_starts, context, num_groups);
    cache.widest_block_64 = word(max_blocks, context, 0);
    cache.block_starts_64 = std::move(block_starts);
    cache.block_counts_64 = std::move(block_counts);
    cache.has_blocks_64 = true;
}

const GroupAggCache::CachedColumn* find_cached_col(const GroupAggCache& cache, const ChunkedView* col,
                                                   uint32_t gather_width) {
    for (const auto& entry : cache.cols) {
        if (entry.col == col && entry.byte_width == gather_width) return &entry;
    }
    return nullptr;
}

const GroupAggCache::CachedColumn& get_or_gather_col(ma_context* context, const ChunkedView* col,
                                                     uint32_t in_width, uint32_t gather_width, uint32_t kind,
                                                     uint64_t num_groups, const ma_buffer* seg_positions,
                                                     uint64_t active_rows, GroupAggCache& cache) {
    if (const auto* existing = find_cached_col(cache, col, gather_width)) return *existing;

    const uint64_t align = kind == MA_PAYLOAD_BOOL ? 1 : in_width;
    std::vector<MTL::Buffer*> resources;
    Table tbl = make_table(context, arrays_of(*col->chunks), col->offsets->data(), align, resources);
    const bool has_nulls = tbl.validity && col_has_any_null(*col);

    auto gathered_buf = scratch(context, multiply(active_rows, gather_width, "agg scratch overflow"),
                                Fill::device_unfilled);
    BufferPtr gathered_val;
    uint64_t g_nulls = 0;

    if (!has_nulls) {
        const Binding pos_bind = seg_positions ? bind_new(seg_positions, context) : bind_new(gathered_buf, context);
        const MAGroupPayloadParams pp{active_rows, num_groups, tbl.count, in_width, gather_width, kind,
                                      0u, seg_positions ? 1u : 0u, 0u, 0u};
        Batch batch(context);
        batch.use(resources);
        batch.dispatch("ma_group_gather_nonnull", pp,
                       {bind_new(tbl.entries, context), pos_bind, bind_new(gathered_buf, context)},
                       groups(active_rows, MA_GPU_THREADS));
        batch.commit_and_wait();
    } else {
        const uint64_t g_vbytes = cpu::bitmap_bytes(active_rows);
        gathered_val = scratch(context, g_vbytes, Fill::device_unfilled);
        auto null_total = scratch(context, sizeof(uint32_t), Fill::device_zero);
        const Binding pos_bind = seg_positions ? bind_new(seg_positions, context) : bind_new(null_total, context);
        const MAGroupPayloadParams pp{active_rows, num_groups, tbl.count, in_width, gather_width, kind,
                                      0u, seg_positions ? 1u : 0u, static_cast<uint32_t>(g_vbytes), 0u};
        Batch batch(context);
        batch.use(resources);
        batch.dispatch("ma_group_gather_payload", pp,
                       {bind_new(tbl.entries, context), pos_bind, bind_new(gathered_val, context),
                        bind_new(gathered_buf, context), bind_new(null_total, context)},
                       groups(g_vbytes, MA_GPU_THREADS));
        batch.commit_and_wait();
        g_nulls = word(null_total, context, 0);
        if (!g_nulls) gathered_val.reset();
    }

    cache.cols.push_back({col, gather_width, g_nulls != 0, std::move(gathered_buf), std::move(gathered_val)});
    return cache.cols.back();
}

// Shared key prep + sort used by both `factorize_table` and `factorize_to_csr`.
struct SortedFactorizeKeys {
    std::vector<MTL::Buffer*> resources;
    BufferPtr sorted_rows;
    BufferPtr key_descs_buf;
    BufferPtr all_chunks_buf;
    bool has_float = false;
};

SortedFactorizeKeys prepare_and_sort_factorize_keys(ma_context* context,
                                                    const std::vector<const ChunkedView*>& columns,
                                                    uint64_t count, bool encode_nulls, bool numeric_floats) {
    SortedFactorizeKeys out;
    std::vector<Table> col_tables(columns.size());
    std::vector<MAFactorizeKeyDesc> host_descs(columns.size());
    std::vector<MAChunk> host_chunks;
    std::vector<std::unique_ptr<SingleRows>> norm_holders;
    std::vector<Key> id_keys;
    id_keys.reserve(columns.size());

    {
        bool any_norm_dispatched = false;
        Batch norm_batch(context);
        const uint32_t norm_vbytes = static_cast<uint32_t>(cpu::bitmap_bytes(count));

        for (size_t k = 0; k < columns.size(); ++k) {
            const auto* col = columns[k];
            const Schema& sc = *col->schema;
            MAFactorizeKeyDesc desc{};
            if (sc.layout.kind == LayoutKind::Null) {
                desc.kind = MA_FACTORIZE_KIND_NULL;
                id_keys.push_back({rows_of(*col), {Kind::Null}, &sc, false, FloatMode::Order});
                host_descs[k] = desc;
                continue;
            }
            const bool is_bool = sc.layout.kind == LayoutKind::Boolean;
            const bool is_flt = !is_bool && (sc.format == "f" || sc.format == "g");
            if (is_flt) out.has_float = true;
            const uint32_t bw = is_bool ? 1u : static_cast<uint32_t>(sc.layout.byte_width);
            const uint64_t align = is_bool ? 1u : std::min<uint64_t>(bw, 8);
            col_tables[k] = make_table(context, arrays_of(*col->chunks), col->offsets->data(), align, out.resources);
            desc.chunk_offset = static_cast<uint32_t>(host_chunks.size());
            desc.chunk_count = col_tables[k].count;
            desc.kind = is_bool ? MA_FACTORIZE_KIND_BOOL
                                : (is_flt ? MA_FACTORIZE_KIND_FLOAT : MA_FACTORIZE_KIND_FIXED);
            desc.byte_width = bw;
            host_descs[k] = desc;

            if (col_tables[k].count > 0) {
                const auto* raw = reinterpret_cast<const MAChunk*>(read(col_tables[k].entries.get(), context).data);
                host_chunks.insert(host_chunks.end(), raw, raw + col_tables[k].count);
            }

            if (is_flt) {
                if (!numeric_floats) {
                    id_keys.push_back({rows_of(*col), {Kind::Fixed, Transform::Unsigned, bw}, &sc, false, FloatMode::Bitwise});
                } else if (encode_nulls) {
                    auto norm_val = scratch(context, norm_vbytes, Fill::device_unfilled);
                    auto norm_buf = scratch(context, multiply(count, bw, "factorize scratch size overflow"), Fill::device_unfilled);
                    const MAFactorizeNormParams np{static_cast<uint32_t>(count), col_tables[k].count, bw, norm_vbytes};
                    norm_batch.dispatch("ma_factorize_norm_float", np,
                                        {bind_new(col_tables[k].entries, context),
                                         bind_new(norm_val, context), bind_new(norm_buf, context)},
                                        groups(norm_vbytes, MA_GPU_THREADS));
                    any_norm_dispatched = true;
                    auto arr = std::make_shared<ArrayData>();
                    arr->schema = col->schema;
                    arr->length = static_cast<int64_t>(count);
                    arr->null_count = -1;
                    arr->buffers.push_back(std::move(norm_val));
                    arr->buffers.push_back(std::move(norm_buf));
                    norm_holders.push_back(std::make_unique<SingleRows>(std::move(arr)));
                    id_keys.push_back({norm_holders.back()->rows(), {Kind::Fixed, Transform::Float, bw}, &sc, false, FloatMode::Order});
                } else {
                    id_keys.push_back({rows_of(*col), {Kind::Fixed, Transform::Float, bw}, &sc, false, FloatMode::Order});
                }
            } else {
                id_keys.push_back({rows_of(*col), identity_spec_of(sc), &sc, false, FloatMode::Order});
            }
        }
        if (any_norm_dispatched) {
            norm_batch.use(out.resources);
            norm_batch.commit_and_wait();
        }
    }

    out.sorted_rows = sort_indices_u32(context, id_keys, count, MA_NULLS_AT_END);

    out.key_descs_buf = allocate_scratch(
        context, multiply(std::max<size_t>(host_descs.size(), 1), sizeof(MAFactorizeKeyDesc), "factorize scratch overflow"),
        Fill::unfilled);
    if (!host_descs.empty())
        std::memcpy(mutable_data(out.key_descs_buf.get()), host_descs.data(), host_descs.size() * sizeof(MAFactorizeKeyDesc));

    out.all_chunks_buf = allocate_scratch(
        context, multiply(std::max<size_t>(host_chunks.size(), 1), sizeof(MAChunk), "factorize scratch overflow"),
        Fill::unfilled);
    if (!host_chunks.empty()) {
        std::memcpy(mutable_data(out.all_chunks_buf.get()), host_chunks.data(), host_chunks.size() * sizeof(MAChunk));
    } else {
        const MAChunk empty{};
        std::memcpy(mutable_data(out.all_chunks_buf.get()), &empty, sizeof(empty));
    }
    return out;
}
} // namespace

std::pair<ColumnPtr, ColumnPtr> group_sum_i64_inline(ma_context* context, const ChunkedView& keys,
                                                     const ChunkedView& values, bool checked,
                                                     bool drop_null_keys) {
    const auto rows = static_cast<uint64_t>(keys.offsets->back());
    require_gpu(context, rows);
    if (!rows) {
        auto out = relational::finish_groups(context, keys, values, nullptr, 0, checked);
        record_gpu(context, 1, 0, 0, 0);
        return out;
    }

    const auto value_width = static_cast<uint32_t>(values.schema->layout.byte_width);
    if (value_width != 1u && value_width != 2u && value_width != 4u && value_width != 8u) {
        throw Error(MA_ENOTSUP, "group_sum_i64 supports 1, 2, 4, or 8 byte signed integers");
    }

    std::vector<MTL::Buffer*> resources;
    auto key_table = make_table(context, arrays_of(*keys.chunks), keys.offsets->data(), 8, resources);
    auto value_table = make_table(context, arrays_of(*values.chunks), values.offsets->data(), value_width, resources);
    // Pass 1 tries a slim 16 B/slot dense 256-key TG kernel (4,116 B TG = 4 TG/core)
    // with an embedded 1,024-register HLL sketch populated only if a key falls
    // outside [0, 256). On retry, HLL sizes the sparse hash table in 1 jump
    // (cutting 8-9 CBs down to 2 CBs at G = 1M) with probe_cap = 4096.
    const uint64_t maximum = std::bit_ceil(std::min<uint64_t>(2 * rows, uint64_t{1} << 31));
    uint32_t slots = MA_GPU_THREADS;
    bool dense = true;
    BufferPtr table;
    for (;;) {
        table = scratch(context, (uint64_t(slots) + 1) * sizeof(MAGroupSlot), Fill::device_zero);
        auto retry = scratch(context, sizeof(uint32_t), Fill::device_zero);
        BufferPtr hll;
        // HLL sketch is an optimization: skip when context headroom is razor-tight
        // so the initial dense dispatch still runs under tight memory budgets.
        if (dense && available_headroom_bytes(context) >= 32768u) {
            hll = scratch(context, MA_GROUP_HLL_REGS * sizeof(uint32_t), Fill::device_zero);
        }
        const MAGroupSumParams params{static_cast<uint32_t>(rows), key_table.count, value_table.count, slots,
                                      slots >= maximum ? slots : std::min(slots, 4096u),
                                      drop_null_keys ? 0u : 1u, value_width, hll ? 1u : 0u};
        Batch batch(context);
        batch.use(resources);
        if (dense) {
            const Binding hll_bind = hll ? bind_new(hll, context) : bind_new(retry, context);
            batch.dispatch("ma_group_i64_dense", params,
                           {bind_new(key_table.entries, context), bind_new(value_table.entries, context),
                            bind_new(table, context), bind_new(retry, context), hll_bind},
                           groups(rows, MA_GROUP_TILE));
        } else {
            batch.dispatch("ma_group_i64_hash", params,
                           {bind_new(key_table.entries, context), bind_new(value_table.entries, context),
                            bind_new(table, context), bind_new(retry, context)},
                           groups(rows, MA_GPU_THREADS));
        }
        batch.commit_and_wait();
        if (!word(retry, context)) break;
        table.reset();
        if (!dense && slots == maximum) throw Error(MA_ENOTSUP, "group hash exceeds Metal slot limit");
        if (dense) {
            slots = hll ? estimate_hash_slots_from_hll(context, hll, maximum)
                        : static_cast<uint32_t>(std::min(maximum, uint64_t(slots) * 2));
            dense = false;
        } else {
            slots = static_cast<uint32_t>(std::min(maximum, uint64_t(slots) * 4));
        }
    }

    const auto* cells = reinterpret_cast<const MAGroupSlot*>(read(table.get(), context).data);
    const bool has_null = !drop_null_keys && cells[slots].first_inv != 0;
    const unsigned lanes = parallel::choose_lanes(slots, 32768);
    std::array<uint64_t, parallel::max_lanes> lane_counts{};
    parallel::run_lanes(lanes, [&](unsigned lane) {
        const uint64_t begin = (uint64_t(lane) * slots) / lanes;
        const uint64_t end = (uint64_t(lane + 1) * slots) / lanes;
        uint64_t c = 0;
        for (uint64_t s = begin; s < end; ++s) c += cells[s].first_inv != 0;
        lane_counts[lane] = c;
    });
    std::array<uint64_t, parallel::max_lanes> lane_off{};
    uint64_t count = 0;
    for (unsigned l = 0; l < lanes; ++l) {
        lane_off[l] = count;
        count += lane_counts[l];
    }
    const uint64_t total_count = count + (has_null ? 1u : 0u);

    UninitializedScratch<relational::Group> packed(context, total_count);
    relational::Group* packed_ptr = packed.data();
    parallel::run_lanes(lanes, [&](unsigned lane) {
        const uint64_t begin = (uint64_t(lane) * slots) / lanes;
        const uint64_t end = (uint64_t(lane + 1) * slots) / lanes;
        uint64_t dst = lane_off[lane];
        for (uint64_t s = begin; s < end; ++s) {
            const auto& cell = cells[s];
            if (!cell.first_inv) continue;
            const uint32_t first = ~cell.first_inv;
            int64_t id = static_cast<int64_t>(s);
            if (!dense) {
                const uint64_t bits = uint64_t(cell.tag0 & 0x3fffffu) |
                                      (uint64_t(cell.tag1 & 0x3fffffu) << 22) |
                                      (uint64_t(cell.tag2 & 0xfffffu) << 44);
                id = std::bit_cast<int64_t>(bits);
            }
            const uint64_t low = (uint64_t(cell.mid) << 32) | cell.lo;
            const __int128_t high = std::bit_cast<int32_t>(cell.hi);
            packed_ptr[dst++] = {uint64_t(first) + 1, id, high * (__int128_t{1} << 64) + low, false};
        }
    });
    if (has_null) {
        const auto& cell = cells[slots];
        const uint32_t first = ~cell.first_inv;
        const uint64_t low = (uint64_t(cell.mid) << 32) | cell.lo;
        const __int128_t high = std::bit_cast<int32_t>(cell.hi);
        packed_ptr[count] = {uint64_t(first) + 1, 0, high * (__int128_t{1} << 64) + low, true};
    }
    table.reset();
    auto result = relational::finish_groups(context, keys, values, packed_ptr, total_count, checked);
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

std::pair<ColumnPtr, ColumnPtr> group_sum_i64(ma_context* context, const ChunkedView& keys,
                                              const ChunkedView& values, bool checked,
                                              bool drop_null_keys) {
    return group_sum_i64_inline(context, keys, values, checked, drop_null_keys);
}

relational::GroupOutput group_sum_codes_i32(ma_context* context, const ChunkedView& keys, const ChunkedView& values,
                                            uint32_t cardinality) {
    static_assert(MA_GROUP_CODE_MAX_GROUPS <= MA_GPU_THREADS);
    const uint64_t rows = static_cast<uint64_t>(keys.offsets->back());
    require_gpu(context, rows);
    if (!rows) {
        auto result = relational::finish_groups(context, keys, values, nullptr, 0, false);
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    const auto width = static_cast<uint32_t>(keys.schema->layout.byte_width);
    auto slots = scratch(context, uint64_t{cardinality} * sizeof(MACodePairSlot), Fill::device_zero);
    {
        std::vector<MTL::Buffer*> resources;
        const auto k = make_table(context, arrays_of(*keys.chunks), keys.offsets->data(), width, resources);
        const auto v = make_table(context, arrays_of(*values.chunks), values.offsets->data(), 4, resources);
        const auto error = scratch(context, sizeof(uint32_t), Fill::device_zero);
        const MACodeSumParams params{static_cast<uint32_t>(rows), cardinality, k.count, v.count, width, 0};
        const bool contiguous = k.count == 1 && v.count == 1 && !k.validity && !v.validity;
        const std::string name = contiguous
            ? kernel(cardinality <= 128u ? "ma_single_code_sum_r8_w" : "ma_single_code_sum_w", width)
            : std::string("ma_single_code_sum_chunked");
        Batch batch(context);
        batch.use(resources);
        batch.dispatch(name.c_str(), params, {bind_new(k.entries, context), bind_new(v.entries, context),
                       bind_new(slots, context), bind_new(error, context)}, groups(rows, MA_GROUP_TILE));
        batch.commit_and_wait();
        if (word(error, context)) throw Error(MA_EINVAL, "categorical code outside declared domain");
    }
    const auto* cells = reinterpret_cast<const MACodePairSlot*>(read(slots.get(), context).data);
    UninitializedScratch<relational::Group> found(context, cardinality);
    uint32_t used = 0;
    for (uint32_t code = 0; code < cardinality; ++code) {
        const auto& cell = cells[code];
        if (!cell.first_inv) continue;
        const uint64_t bits = (uint64_t{cell.hi} << 32) | cell.lo;
        found[used++] = {uint64_t{~cell.first_inv} + 1, code, std::bit_cast<int64_t>(bits), false};
    }
    slots.reset();
    auto result = relational::finish_groups(context, keys, values, found.data(), used, false);
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

relational::CodePairOutput group_sum_codes2_i32(ma_context* context, const ChunkedView& key0, const ChunkedView& key1,
                                                const ChunkedView& values, uint32_t card0, uint32_t card1) {
    const auto rows = static_cast<uint64_t>(values.offsets->back());
    require_gpu(context, rows);
    if (rows == 0) {
        auto result = relational::finish_code_pairs(context, key0, key1, nullptr, 0, card1);
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }

    const auto width0 = static_cast<uint32_t>(key0.schema->layout.byte_width);
    const auto width1 = static_cast<uint32_t>(key1.schema->layout.byte_width);
    // The public wrapper has bounded the product and checked the key/value types.
    const uint32_t slots = card0 * card1;
    BufferPtr table;
    {
        std::vector<MTL::Buffer*> resources;
        const auto a = make_table(context, arrays_of(*key0.chunks), key0.offsets->data(), width0, resources);
        const auto b = make_table(context, arrays_of(*key1.chunks), key1.offsets->data(), width1, resources);
        const auto v = make_table(context, arrays_of(*values.chunks), values.offsets->data(), 4, resources);
        auto error = scratch(context, sizeof(uint32_t), Fill::device_zero);
        const bool contiguous = a.count == 1 && b.count == 1 && v.count == 1 && width0 == width1 &&
                                !a.validity && !b.validity && !v.validity;
        const bool use_tg = contiguous && slots <= MA_CODE_PAIR_TG_MAX;
        const uint64_t full_grid = groups(rows, MA_GPU_THREADS);
        uint32_t replicas = 1u;
        if (!use_tg && slots > MA_CODE_PAIR_TG_MAX && slots <= 65536u && rows >= uint64_t(slots) * 16) {
            const uint64_t rep_bytes = uint64_t(slots) * sizeof(MACodePairSlot);
            const uint64_t hw_budget = gpu_atomic_table_budget_bytes();
            const uint64_t safe_budget = std::min(hw_budget, available_headroom_bytes(context) / 4);
            const uint64_t max_r = std::min<uint64_t>({16u, safe_budget / rep_bytes, full_grid});
            replicas = static_cast<uint32_t>(std::max<uint64_t>(1u, max_r));
        }
        const uint64_t grid = use_tg
            ? std::max<uint64_t>(1u, std::min<uint64_t>(groups(rows, MA_GPU_THREADS * 8), 2048u))
            : full_grid;
        table = scratch(context, uint64_t(replicas) * uint64_t(slots) * sizeof(MACodePairSlot), Fill::device_zero);
        const MACodePairParams params{static_cast<uint32_t>(rows), card0, card1, a.count, b.count, v.count,
                                      width0, width1, slots, replicas, static_cast<uint32_t>(grid), 0u};
        const std::string name = use_tg
            ? kernel("ma_code_pair_sum_tg_w", width0)
            : (contiguous ? kernel("ma_code_pair_sum_w", width0) : std::string("ma_code_pair_sum_general"));
        Batch batch(context);
        batch.use(resources);
        batch.dispatch(name.c_str(), params,
                       {bind_new(a.entries, context), bind_new(b.entries, context),
                        bind_new(v.entries, context), bind_new(table, context), bind_new(error, context)},
                       grid);
        if (replicas > 1u) {
            batch.dispatch("ma_code_pair_merge", params, {bind_new(table, context)}, groups(slots, MA_GPU_THREADS));
        }
        batch.commit_and_wait();
        if (word(error, context)) throw Error(MA_EINVAL, "categorical code outside declared domain");
    }

    const auto* cells = reinterpret_cast<const MACodePairSlot*>(read(table.get(), context).data);
    const unsigned lanes = parallel::choose_lanes(slots, 32768);
    std::array<uint64_t, parallel::max_lanes> lane_counts{};
    parallel::run_lanes(lanes, [&](unsigned lane) {
        const uint64_t begin = (uint64_t(lane) * slots) / lanes;
        const uint64_t end = (uint64_t(lane + 1) * slots) / lanes;
        uint64_t c = 0;
        for (uint64_t s = begin; s < end; ++s) c += cells[s].first_inv != 0;
        lane_counts[lane] = c;
    });
    std::array<uint64_t, parallel::max_lanes> lane_off{};
    uint64_t count = 0;
    for (unsigned l = 0; l < lanes; ++l) {
        lane_off[l] = count;
        count += lane_counts[l];
    }
    UninitializedScratch<relational::Group> groups_found(context, count);
    relational::Group* gptr = groups_found.data();
    parallel::run_lanes(lanes, [&](unsigned lane) {
        const uint64_t begin = (uint64_t(lane) * slots) / lanes;
        const uint64_t end = (uint64_t(lane + 1) * slots) / lanes;
        uint64_t dst = lane_off[lane];
        for (uint64_t s = begin; s < end; ++s) {
            const auto& cell = cells[s];
            if (!cell.first_inv) continue;
            const uint64_t bits = (uint64_t{cell.hi} << 32) | cell.lo;
            gptr[dst++] = {uint64_t{~cell.first_inv} + 1, static_cast<int64_t>(s),
                           std::bit_cast<int64_t>(bits), false};
        }
    });
    table.reset();
    auto result = relational::finish_code_pairs(context, key0, key1, gptr, count, card1);
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

FactorizeCsrBuffers factorize_to_csr(ma_context* context, const std::vector<const ChunkedView*>& columns,
                                     uint64_t count, const ma_factorize_options& options,
                                     bool allow_singleton_identity) {
    require_gpu(context, count);
    for (const auto* col : columns) {
        if (!can_factorize_schema(*col->schema))
            throw Error(MA_ENOTSUP, "GPU factorization supports numeric, temporal, decimal, Boolean and null keys");
    }
    if (count == 0) {
        auto offsets = allocate(context, sizeof(uint64_t), Fill::zero);
        record_gpu(context, 1, 0, 0, 0);
        return {std::move(offsets), nullptr, nullptr, nullptr, 0, 0, false};
    }

    const bool encode_nulls = options.null_policy == MA_FACTORIZE_NULLS_ENCODE;
    const bool numeric_floats = options.float_equivalence == MA_FLOAT_EQUIVALENCE_NUMERIC;
    auto prep = prepare_and_sort_factorize_keys(context, columns, count, encode_nulls, numeric_floats);

    const uint64_t num_words = (count + 31u) / 32u;
    auto run_words = scratch(context, multiply(num_words, sizeof(uint32_t), "factorize scratch overflow"),
                             Fill::scratch_uninitialized);
    auto excl_words = scratch(context, multiply(num_words, sizeof(uint32_t), "factorize scratch overflow"),
                              Fill::scratch_uninitialized);
    auto run_word_counts = scratch(context, multiply(num_words, sizeof(uint32_t), "factorize scratch overflow"),
                                   Fill::scratch_uninitialized);
    auto active_word_counts = scratch(context, multiply(num_words, sizeof(uint32_t), "factorize scratch overflow"),
                                      Fill::scratch_uninitialized);
    auto run_word_offsets = scratch(context, multiply(num_words + 1, sizeof(uint32_t), "factorize scratch overflow"),
                                    Fill::scratch_uninitialized);
    BufferPtr active_word_offsets;
    if (!encode_nulls) {
        active_word_offsets = scratch(context, multiply(num_words + 1, sizeof(uint32_t), "factorize scratch overflow"),
                                      Fill::scratch_uninitialized);
    }
    auto missing_total = scratch(context, sizeof(uint32_t), Fill::device_zero);
    auto scan_flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
    {
        const ScanU32 run_scan = prepare_scan_u32(context, num_words, true);
        std::optional<ScanU32> act_scan;
        if (!encode_nulls) act_scan.emplace(prepare_scan_u32(context, num_words, true));
        const MAFactorizeParams mp{static_cast<uint32_t>(count), static_cast<uint32_t>(columns.size()),
                                   encode_nulls ? 1u : 0u, numeric_floats ? 1u : 0u,
                                   options.null_policy, 0u, 0u, 0u};
        Batch batch(context);
        batch.use(prep.resources);
        batch.dispatch("ma_factorize_mark_runs_ballot", mp,
                       {bind_new(prep.key_descs_buf, context), bind_new(prep.all_chunks_buf, context),
                        bind_new(prep.sorted_rows, context), bind_new(run_words, context),
                        bind_new(excl_words, context), bind_new(run_word_counts, context),
                        bind_new(active_word_counts, context), bind_new(missing_total, context)},
                       groups(count, MA_GPU_THREADS));
        encode_scan_u32(batch, context, run_scan, bind_new(run_word_counts, context),
                        bind_new(run_word_offsets, context), bind_new(scan_flags, context));
        if (!encode_nulls) {
            encode_scan_u32(batch, context, *act_scan, bind_new(active_word_counts, context),
                            bind_new(active_word_offsets, context), bind_new(scan_flags, context));
        }
        batch.commit_and_wait();
    }

    const uint64_t G = word(run_word_offsets, context, num_words);
    const uint64_t missing = word(missing_total, context, 0);
    const uint64_t active_rows = count - missing;
    prep.key_descs_buf.reset();
    prep.all_chunks_buf.reset();
    run_word_counts.reset();
    active_word_counts.reset();
    missing_total.reset();
    scan_flags.reset();

    if (G == 0) {
        auto offsets = allocate(context, sizeof(uint64_t), Fill::zero);
        record_gpu(context, 1, 0, 0, 0);
        return {std::move(offsets), nullptr, nullptr, nullptr, 0, 0, false};
    }

    // Mathematical identity: when every input row is an active singleton group
    // (G == count, missing == 0), MA_FACTORIZE_FIRST order IS the identity
    // sequence 0..count-1. Skip collect_csr, the 2nd G-row radix_order, and
    // output permutation completely.
    if (allow_singleton_identity && G == count && missing == 0 && options.order == MA_FACTORIZE_FIRST) {
        record_gpu(context, 1, 0, 0, 0);
        return {nullptr, nullptr, nullptr, nullptr, G, active_rows, true};
    }

    auto seg_offsets = scratch(context, multiply(G + 1, sizeof(uint64_t), "CSR offsets size overflow"),
                               Fill::device_unfilled);
    auto first_reps = scratch(context, multiply(G, sizeof(uint64_t), "factorize scratch overflow"),
                              Fill::device_unfilled);
    BufferPtr seg_positions;
    {
        const MAFactorizeParams cp{static_cast<uint32_t>(count), 0, 0, 0, 0, 0, 0, static_cast<uint32_t>(G)};
        Batch batch(context);
        if (missing == 0) {
            // sorted_rows is u32 (-400 MB @ 100M during sort & ballot scan); widen to u64
            // seg_positions here so FactorizeCsr's u64 contract stays unchanged.
            seg_positions = scratch(context, multiply(count, sizeof(uint64_t), "CSR positions size overflow"),
                                    Fill::device_unfilled);
            batch.dispatch("ma_factorize_collect_csr_direct", cp,
                           {bind_new(prep.sorted_rows, context), bind_new(run_words, context),
                            bind_new(run_word_offsets, context), bind_new(first_reps, context),
                            bind_new(seg_offsets, context), bind_new(seg_positions, context)},
                           groups(count, MA_GPU_THREADS));
        } else {
            seg_positions = scratch(context, multiply(active_rows, sizeof(uint64_t), "CSR positions size overflow"),
                                    Fill::device_unfilled);
            batch.dispatch("ma_factorize_compact_csr", cp,
                           {bind_new(prep.sorted_rows, context), bind_new(run_words, context),
                            bind_new(excl_words, context), bind_new(run_word_offsets, context),
                            bind_new(active_word_offsets, context), bind_new(first_reps, context),
                            bind_new(seg_offsets, context), bind_new(seg_positions, context)},
                           groups(count, MA_GPU_THREADS));
        }
        batch.commit_and_wait();
    }
    prep.sorted_rows.reset();
    run_words.reset();
    excl_words.reset();
    run_word_offsets.reset();
    active_word_offsets.reset();

    const bool need_float_resort = (options.order == MA_FACTORIZE_SORTED) &&
                                   prep.has_float && (!numeric_floats || encode_nulls);
    const bool direct_reps = (G == 1) || (options.order == MA_FACTORIZE_SORTED && !need_float_resort);

    BufferPtr final_reps;
    BufferPtr first_perm;
    if (direct_reps) {
        final_reps = std::move(first_reps);
    } else if (options.order == MA_FACTORIZE_FIRST) {
        const uint32_t key_bits = static_cast<uint32_t>(std::bit_width(count - 1));
        BufferPtr run_perm = radix_order(context, bind_new(first_reps, context), 0, sizeof(uint64_t),
                                         key_bits, 0, sizeof(uint32_t), G);
        final_reps = scratch(context, multiply(G, sizeof(uint64_t), "position output size overflow"),
                             Fill::device_unfilled);
        first_perm = scratch(context, multiply(G, sizeof(uint64_t), "factorize scratch overflow"),
                             Fill::device_unfilled);
        const MAFactorizeParams pp{static_cast<uint32_t>(count), 0, 0, 0, 0, 0, 0, static_cast<uint32_t>(G)};
        Batch batch(context);
        batch.dispatch("ma_factorize_widen_perm", pp,
                       {bind_new(run_perm, context), bind_new(first_reps, context),
                        bind_new(first_perm, context), bind_new(final_reps, context)},
                       groups(G, MA_GPU_THREADS));
        batch.commit_and_wait();
    } else {
        // MA_FACTORIZE_SORTED with float tie/class ordering.
        const uint32_t key_bits = static_cast<uint32_t>(std::bit_width(count - 1));
        BufferPtr run_perm = radix_order(context, bind_new(first_reps, context), 0, sizeof(uint64_t),
                                         key_bits, 0, sizeof(uint32_t), G);
        auto first_ordered_reps = scratch(context, multiply(G, sizeof(uint64_t), "factorize scratch overflow"),
                                          Fill::device_unfilled);
        auto first_ordered_runs = scratch(context, multiply(G, sizeof(uint32_t), "factorize scratch overflow"),
                                          Fill::device_unfilled);
        {
            const MAFactorizeParams pp{static_cast<uint32_t>(count), 0, 0, 0, 0, 0u, 0, static_cast<uint32_t>(G)};
            Batch batch(context);
            batch.dispatch("ma_factorize_apply_perm_u32", pp,
                           {bind_new(first_reps, context), bind_new(run_perm, context),
                            bind_new(first_ordered_reps, context), bind_new(first_ordered_runs, context)},
                           groups(G, MA_GPU_THREADS));
            batch.commit_and_wait();
        }
        first_reps.reset();
        run_perm.reset();

        std::vector<ChunkedView> key_views;
        key_views.reserve(columns.size());
        for (const auto* col : columns) key_views.push_back(*col);

        BufferPtr ord;
        {
            auto taken = gather_unchecked(context, key_views, count, first_ordered_reps.get(), 0, G, false);

            std::vector<std::unique_ptr<SingleRows>> rep_holders;
            std::vector<Key> order_keys;
            rep_holders.reserve(columns.size());
            order_keys.reserve(columns.size());
            for (size_t k = 0; k < columns.size(); ++k) {
                rep_holders.push_back(std::make_unique<SingleRows>(std::move(taken[k])));
                order_keys.push_back({rep_holders.back()->rows(), spec_of(*columns[k]->schema), columns[k]->schema.get()});
            }
            ord = sort_indices_u32(context, order_keys, G, MA_NULLS_AT_END);
        }

        final_reps = scratch(context, multiply(G, sizeof(uint64_t), "position output size overflow"),
                             Fill::device_unfilled);
        first_perm = scratch(context, multiply(G, sizeof(uint64_t), "factorize scratch overflow"),
                             Fill::device_unfilled);
        const MAFactorizeParams pp{static_cast<uint32_t>(count), 0, 0, 0, 0, 0, 0, static_cast<uint32_t>(G)};
        Batch batch(context);
        batch.dispatch("ma_factorize_compose_perm_u64", pp,
                       {bind_new(first_ordered_reps, context), bind_new(first_ordered_runs, context),
                        bind_new(ord, context), bind_new(final_reps, context), bind_new(first_perm, context)},
                       groups(G, MA_GPU_THREADS));
        batch.commit_and_wait();
    }

    record_gpu(context, 1, 0, 0, 0);
    return {std::move(seg_offsets), std::move(seg_positions), std::move(final_reps), std::move(first_perm), G, active_rows};
}

std::vector<ColumnPtr> permute_group_columns_gpu(ma_context* context, const std::vector<ColumnPtr>& columns,
                                                 const ma_buffer* perm_u64, uint64_t num_groups) {
    if (columns.empty() || !perm_u64 || num_groups <= 1) {
        std::vector<ColumnPtr> same;
        same.reserve(columns.size());
        for (const auto& c : columns) {
            ma_column* h = c.get();
            ma_column_retain(h);
            same.emplace_back(h);
        }
        return same;
    }
    std::vector<std::unique_ptr<OneChunkView>> holders;
    std::vector<ChunkedView> views;
    std::vector<std::shared_ptr<const Schema>> orig_schemas;
    holders.reserve(columns.size());
    views.reserve(columns.size());
    orig_schemas.reserve(columns.size());
    for (const auto& c : columns) {
        auto arr = column_data(c.get(), context);
        orig_schemas.push_back(arr->schema);
        holders.push_back(std::make_unique<OneChunkView>(std::move(arr)));
        views.push_back(holders.back()->view);
    }

    auto taken = gather_unchecked(context, views, num_groups, perm_u64, 0, num_groups, false);
    std::vector<ColumnPtr> out;
    out.reserve(columns.size());
    for (size_t i = 0; i < columns.size(); ++i) {
        auto arr = std::make_shared<ArrayData>(*taken[i]);
        arr->schema = std::move(orig_schemas[i]);
        out.push_back(make_column(context, std::move(arr)));
    }
    return out;
}

FactorizeBuffers factorize_table(ma_context* context, const std::vector<const ChunkedView*>& columns,
                                 uint64_t count, const ma_factorize_options& options) {
    require_gpu(context, count);
    for (const auto* col : columns) {
        if (!can_factorize_schema(*col->schema))
            throw Error(MA_ENOTSUP, "GPU factorization supports numeric, temporal, decimal, Boolean and null keys");
    }

    Schema code_type;
    code_type.format = "l";
    code_type.layout = {LayoutKind::Fixed, 8};
    const int64_t code_flags = options.null_policy == MA_FACTORIZE_NULLS_MASK ? ARROW_FLAG_NULLABLE : 0;
    Schema pos_type;
    pos_type.format = "L";
    pos_type.layout = {LayoutKind::Fixed, 8};
    auto pos_schema = result_schema(pos_type, 0);

    if (count == 0) {
        FactorizeBuffers out;
        out.codes = make_column(context, result_array(context, result_schema(code_type, code_flags), 0, 0, nullptr, nullptr));
        out.positions = result_array(context, pos_schema, 0, 0, nullptr, nullptr);
        out.representatives = make_column(context, out.positions);
        out.uniques = 0;
        record_gpu(context, 1, 0, 0, 0);
        return out;
    }

    const bool encode_nulls = options.null_policy == MA_FACTORIZE_NULLS_ENCODE;
    const bool numeric_floats = options.float_equivalence == MA_FLOAT_EQUIVALENCE_NUMERIC;
    auto prep = prepare_and_sort_factorize_keys(context, columns, count, encode_nulls, numeric_floats);
    const bool has_float = prep.has_float;

    const uint64_t num_words = (count + 31u) / 32u;
    auto run_words = scratch(context, multiply(num_words, sizeof(uint32_t), "factorize scratch overflow"),
                             Fill::scratch_uninitialized);
    auto excl_words = scratch(context, multiply(num_words, sizeof(uint32_t), "factorize scratch overflow"),
                              Fill::scratch_uninitialized);
    auto run_word_counts = scratch(context, multiply(num_words, sizeof(uint32_t), "factorize scratch overflow"),
                                   Fill::scratch_uninitialized);
    auto active_word_counts = scratch(context, multiply(num_words, sizeof(uint32_t), "factorize scratch overflow"),
                                      Fill::scratch_uninitialized);
    auto run_word_offsets = scratch(context, multiply(num_words + 1, sizeof(uint32_t), "factorize scratch overflow"),
                                    Fill::scratch_uninitialized);
    auto missing_total = scratch(context, sizeof(uint32_t), Fill::device_zero);
    auto scan_flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
    {
        const ScanU32 scan = prepare_scan_u32(context, num_words, true);
        const MAFactorizeParams mp{static_cast<uint32_t>(count), static_cast<uint32_t>(columns.size()),
                                   encode_nulls ? 1u : 0u, numeric_floats ? 1u : 0u,
                                   options.null_policy, 0u, 0u, 0u};
        Batch batch(context);
        batch.use(prep.resources);
        batch.dispatch("ma_factorize_mark_runs_ballot", mp,
                       {bind_new(prep.key_descs_buf, context), bind_new(prep.all_chunks_buf, context),
                        bind_new(prep.sorted_rows, context), bind_new(run_words, context),
                        bind_new(excl_words, context), bind_new(run_word_counts, context),
                        bind_new(active_word_counts, context), bind_new(missing_total, context)},
                       groups(count, MA_GPU_THREADS));
        encode_scan_u32(batch, context, scan, bind_new(run_word_counts, context),
                        bind_new(run_word_offsets, context), bind_new(scan_flags, context));
        batch.commit_and_wait();
    }
    const uint64_t G = word(run_word_offsets, context, num_words);
    const uint64_t missing = word(missing_total, context, 0);
    prep.key_descs_buf.reset();
    prep.all_chunks_buf.reset();
    run_word_counts.reset();
    active_word_counts.reset();
    missing_total.reset();
    scan_flags.reset();

    if (G == 0) {
        excl_words.reset();
        run_words.reset();
        run_word_offsets.reset();
        prep.sorted_rows.reset();

        const bool masked = options.null_policy == MA_FACTORIZE_NULLS_MASK;
        const uint64_t code_bytes = multiply(count, sizeof(int64_t), "code output size overflow");
        const uint64_t valid_bytes = masked ? cpu::bitmap_bytes(count) : 0;
        auto [codes_values, codes_validity] =
            outputs<2>(context, {code_bytes, valid_bytes}, {true, masked}, Fill::device_unfilled);
        {
            Batch batch(context);
            batch.fill(codes_values.get(), 0, code_bytes, masked ? 0x00 : 0xff);
            if (masked) batch.fill(codes_validity.get(), 0, valid_bytes, 0x00);
            batch.commit_and_wait();
        }
        FactorizeBuffers out;
        out.codes = make_column(context, result_array(context, result_schema(code_type, code_flags),
                                                      count, masked ? count : 0,
                                                      std::move(codes_validity), std::move(codes_values)));
        out.positions = result_array(context, pos_schema, 0, 0, nullptr, nullptr);
        out.representatives = make_column(context, out.positions);
        out.uniques = 0;
        record_gpu(context, 1, 0, 0, 0);
        return out;
    }

    const bool need_float_resort = (options.order == MA_FACTORIZE_SORTED) &&
                                   has_float && (!numeric_floats || encode_nulls);
    const bool direct_reps = (G == 1) || (options.order == MA_FACTORIZE_SORTED && !need_float_resort);

    BufferPtr rep_values;
    BufferPtr remap;
    bool has_remap = false;

    if (direct_reps) {
        rep_values = allocate(context, multiply(G, sizeof(uint64_t), "position output size overflow"), Fill::device_unfilled);
        const MAFactorizeParams cp{static_cast<uint32_t>(count), 0, 0, 0, 0, 0, 0, static_cast<uint32_t>(G)};
        Batch batch(context);
        batch.dispatch("ma_factorize_collect_reps", cp,
                       {bind_new(prep.sorted_rows, context), bind_new(run_words, context),
                        bind_new(run_word_offsets, context), bind_new(rep_values, context)},
                       groups(count, MA_GPU_THREADS));
        batch.commit_and_wait();
    } else if (options.order == MA_FACTORIZE_FIRST) {
        auto first_reps = scratch(context, multiply(G, sizeof(uint64_t), "factorize scratch overflow"), Fill::device_unfilled);
        {
            const MAFactorizeParams cp{static_cast<uint32_t>(count), 0, 0, 0, 0, 0, 0, static_cast<uint32_t>(G)};
            Batch batch(context);
            batch.dispatch("ma_factorize_collect_reps", cp,
                           {bind_new(prep.sorted_rows, context), bind_new(run_words, context),
                            bind_new(run_word_offsets, context), bind_new(first_reps, context)},
                           groups(count, MA_GPU_THREADS));
            batch.commit_and_wait();
        }
        const uint32_t key_bits = static_cast<uint32_t>(std::bit_width(count - 1));
        BufferPtr run_perm = radix_order(context, bind_new(first_reps, context), 0, sizeof(uint64_t),
                                         key_bits, 0, sizeof(uint32_t), G);
        rep_values = allocate(context, multiply(G, sizeof(uint64_t), "position output size overflow"), Fill::device_unfilled);
        remap = scratch(context, multiply(G, sizeof(uint32_t), "factorize scratch overflow"), Fill::device_unfilled);
        has_remap = true;
        {
            const MAFactorizeParams pp{static_cast<uint32_t>(count), 0, 0, 0, 0, 1u, 0, static_cast<uint32_t>(G)};
            Batch batch(context);
            batch.dispatch("ma_factorize_apply_perm_u32", pp,
                           {bind_new(first_reps, context), bind_new(run_perm, context),
                            bind_new(rep_values, context), bind_new(remap, context)},
                           groups(G, MA_GPU_THREADS));
            batch.commit_and_wait();
        }
    } else {
        auto first_reps = scratch(context, multiply(G, sizeof(uint64_t), "factorize scratch overflow"), Fill::device_unfilled);
        {
            const MAFactorizeParams cp{static_cast<uint32_t>(count), 0, 0, 0, 0, 0, 0, static_cast<uint32_t>(G)};
            Batch batch(context);
            batch.dispatch("ma_factorize_collect_reps", cp,
                           {bind_new(prep.sorted_rows, context), bind_new(run_words, context),
                            bind_new(run_word_offsets, context), bind_new(first_reps, context)},
                           groups(count, MA_GPU_THREADS));
            batch.commit_and_wait();
        }
        const uint32_t key_bits = static_cast<uint32_t>(std::bit_width(count - 1));
        BufferPtr run_perm = radix_order(context, bind_new(first_reps, context), 0, sizeof(uint64_t),
                                         key_bits, 0, sizeof(uint32_t), G);
        auto first_ordered_reps = scratch(context, multiply(G, sizeof(uint64_t), "factorize scratch overflow"), Fill::device_unfilled);
        auto first_ordered_runs = scratch(context, multiply(G, sizeof(uint32_t), "factorize scratch overflow"), Fill::device_unfilled);
        {
            const MAFactorizeParams pp{static_cast<uint32_t>(count), 0, 0, 0, 0, 0u, 0, static_cast<uint32_t>(G)};
            Batch batch(context);
            batch.dispatch("ma_factorize_apply_perm_u32", pp,
                           {bind_new(first_reps, context), bind_new(run_perm, context),
                            bind_new(first_ordered_reps, context), bind_new(first_ordered_runs, context)},
                           groups(G, MA_GPU_THREADS));
            batch.commit_and_wait();
        }
        first_reps.reset();
        run_perm.reset();

        std::vector<ChunkedView> key_views;
        key_views.reserve(columns.size());
        for (const auto* col : columns) key_views.push_back(*col);

        BufferPtr ord;
        {
            auto taken = gather_unchecked(context, key_views, count, first_ordered_reps.get(), 0, G, false);

            std::vector<std::unique_ptr<SingleRows>> rep_holders;
            std::vector<Key> order_keys;
            rep_holders.reserve(columns.size());
            order_keys.reserve(columns.size());
            for (size_t k = 0; k < columns.size(); ++k) {
                rep_holders.push_back(std::make_unique<SingleRows>(std::move(taken[k])));
                order_keys.push_back({rep_holders.back()->rows(), spec_of(*columns[k]->schema), columns[k]->schema.get()});
            }
            ord = sort_indices_u32(context, order_keys, G, MA_NULLS_AT_END);
        }

        rep_values = allocate(context, multiply(G, sizeof(uint64_t), "position output size overflow"), Fill::device_unfilled);
        remap = scratch(context, multiply(G, sizeof(uint32_t), "factorize scratch overflow"), Fill::device_unfilled);
        has_remap = true;
        {
            const MAFactorizeParams pp{static_cast<uint32_t>(count), 0, 0, 0, 0, 1u, 0, static_cast<uint32_t>(G)};
            Batch batch(context);
            batch.dispatch("ma_factorize_apply_perm_u64", pp,
                           {bind_new(first_ordered_reps, context), bind_new(first_ordered_runs, context),
                            bind_new(ord, context), bind_new(rep_values, context), bind_new(remap, context)},
                           groups(G, MA_GPU_THREADS));
            batch.commit_and_wait();
        }
    }

    const bool masked = options.null_policy == MA_FACTORIZE_NULLS_MASK && missing > 0;
    const uint64_t code_bytes = multiply(count, sizeof(int64_t), "code output size overflow");
    const uint64_t valid_bytes = masked ? cpu::bitmap_bytes(count) : 0;
    auto [codes_values, codes_validity] =
        outputs<2>(context, {code_bytes, valid_bytes}, {true, masked}, Fill::device_unfilled);
    {
        const uint32_t vb32 = static_cast<uint32_t>(valid_bytes);
        const MAFactorizeParams sp{static_cast<uint32_t>(count), 0, 0, 0, options.null_policy,
                                   has_remap ? 1u : 0u, vb32, static_cast<uint32_t>(G)};
        const Binding remap_bind = has_remap ? bind_new(remap, context) : bind_new(run_word_offsets, context);
        Batch batch(context);
        batch.dispatch("ma_factorize_scatter_codes", sp,
                       {bind_new(prep.sorted_rows, context), bind_new(excl_words, context),
                        bind_new(run_words, context), bind_new(run_word_offsets, context),
                        remap_bind, bind_new(codes_values, context)},
                       groups(count, MA_GPU_THREADS));
        if (masked) {
            batch.dispatch("ma_factorize_pack_validity", sp,
                           {bind_new(codes_values, context), bind_new(codes_validity, context)},
                           groups(valid_bytes, MA_GPU_THREADS));
        }
        batch.commit_and_wait();
    }

    FactorizeBuffers out;
    out.codes = make_column(context, result_array(context, result_schema(code_type, code_flags),
                                                  count, masked ? missing : 0,
                                                  std::move(codes_validity), std::move(codes_values)));
    out.positions = result_array(context, pos_schema, G, 0, nullptr, std::move(rep_values));
    out.representatives = make_column(context, out.positions);
    out.uniques = G;
    record_gpu(context, 1, 0, 0, 0);
    return out;
}

GroupCsrBuffers build_group_csr(ma_context* context, const ma_buffer* codes, uint64_t rows, uint64_t num_groups) {
    require_gpu(context, std::max(rows, num_groups));
    const uint64_t off_bytes = multiply(num_groups + 1, sizeof(uint64_t), "CSR offsets size overflow");
    if (rows == 0 || num_groups == 0) {
        auto offsets = allocate(context, off_bytes, Fill::device_unfilled);
        Batch batch(context);
        batch.fill(offsets.get(), 0, off_bytes, 0);
        batch.commit_and_wait();
        record_gpu(context, 1, 0, 0, 0);
        return {std::move(offsets), nullptr, 0};
    }

    auto flags = scratch(context, multiply(rows, sizeof(uint64_t), "CSR scratch size overflow"), Fill::device_unfilled);
    auto scan_out = scratch(context, multiply(rows + 1, sizeof(uint64_t), "CSR scratch size overflow"), Fill::device_unfilled);
    auto scan_flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
    {
        const Scan scan = prepare_scan(context, rows);
        const MAGroupCsrParams p{num_groups, 0, 0, static_cast<uint32_t>(rows), 0, 0, 0};
        Batch batch(context);
        batch.dispatch("ma_group_csr_flags", p, {bind_new(codes, context), bind_new(flags, context)},
                       groups(rows, MA_GPU_THREADS));
        encode_scan(batch, context, scan, bind_new(flags, context), bind_new(scan_out, context),
                    bind_new(scan_flags, context));
        batch.commit_and_wait();
    }
    const uint64_t active_rows = read_u64(scan_out, context, rows);
    flags.reset();
    scan_flags.reset();

    if (active_rows == 0) {
        scan_out.reset();
        auto offsets = allocate(context, off_bytes, Fill::device_unfilled);
        Batch batch(context);
        batch.fill(offsets.get(), 0, off_bytes, 0);
        batch.commit_and_wait();
        record_gpu(context, 1, 0, 0, 0);
        return {std::move(offsets), nullptr, 0};
    }

    auto active_groups = scratch(context, multiply(active_rows, sizeof(uint32_t), "CSR scratch size overflow"), Fill::device_unfilled);
    auto active_row_ids = scratch(context, multiply(active_rows, sizeof(uint64_t), "CSR scratch size overflow"), Fill::device_unfilled);
    {
        const MAGroupCsrParams p{num_groups, active_rows, 0, static_cast<uint32_t>(rows), 0, 0, 0};
        Batch batch(context);
        batch.dispatch("ma_group_csr_compact", p,
                       {bind_new(codes, context), bind_new(scan_out, context),
                        bind_new(active_groups, context), bind_new(active_row_ids, context)},
                       groups(rows, MA_GPU_THREADS));
        batch.commit_and_wait();
    }
    scan_out.reset();

    ma_fixed_width_view row_view{};
    row_view.struct_size = sizeof(row_view);
    row_view.abi_version = MA_RUNTIME_ABI_VERSION;
    row_view.values = active_groups.get();
    row_view.length = active_rows;
    row_view.byte_width = sizeof(uint32_t);

    ma_fixed_width_view col_view{};
    col_view.struct_size = sizeof(col_view);
    col_view.abi_version = MA_RUNTIME_ABI_VERSION;
    col_view.values = active_row_ids.get();
    col_view.length = active_rows;
    col_view.byte_width = sizeof(uint64_t);

    ma_coo_to_csr_options csr_opts{};
    csr_opts.struct_size = sizeof(csr_opts);
    csr_opts.abi_version = MA_RUNTIME_ABI_VERSION;
    csr_opts.num_rows = num_groups;
    csr_opts.num_columns = rows;
    csr_opts.offset_width = sizeof(uint64_t);
    csr_opts.position_width = 0;

    ma_csr_result csr{};
    coo_to_csr(context, row_view, col_view, nullptr, csr_opts, csr);
    BufferPtr out_offsets(csr.offsets);
    BufferPtr out_positions(csr.columns);
    return {std::move(out_offsets), std::move(out_positions), active_rows};
}

ColumnPtr eval_group_agg_gpu_cached(ma_context* context, const ChunkedView* col, std::shared_ptr<const Schema> out_schema,
                                    uint32_t op, bool checked, bool skip_nan, uint64_t source_rows, uint64_t num_groups,
                                    const ma_buffer* seg_offsets, const ma_buffer* seg_positions, uint64_t active_rows,
                                    GroupAggCache& cache) {
    if (num_groups == 0) return nullptr;
    require_gpu(context, std::max({source_rows, num_groups, active_rows}));

    auto emit_count_all = [&]() -> ColumnPtr {
        auto vals = allocate(context, multiply(num_groups, sizeof(int64_t), "count output size overflow"),
                             Fill::device_unfilled);
        const MAGroupCsrParams cp{num_groups, active_rows, 0, 0, 0, 0, 0};
        Batch batch(context);
        batch.dispatch("ma_group_count_all", cp,
                       {bind_new(seg_offsets, context), bind_new(vals, context)},
                       groups(num_groups, MA_GPU_THREADS));
        batch.commit_and_wait();
        record_gpu(context, 1, 0, 0, 0);
        return make_column(context, result_array(context, std::move(out_schema), num_groups, 0, nullptr, std::move(vals)));
    };

    if (op == MA_AGG_COUNT_ALL) return emit_count_all();
    if (!col) return nullptr;
    const Schema& col_sc = *col->schema;
    const bool has_nulls = col_sc.layout.kind == LayoutKind::Null || col_has_any_null(*col);
    const bool is_plain_f32 = !col_sc.dictionary && col_sc.format == "f";
    const bool is_plain_f64 = !col_sc.dictionary && col_sc.format == "g";
    const bool needs_nan_filter = skip_nan && (is_plain_f32 || is_plain_f64);

    if (op == MA_AGG_COUNT_VALID) {
        const uint64_t out_bytes = multiply(num_groups, sizeof(int64_t), "count output size overflow");
        if (col_sc.layout.kind == LayoutKind::Null || active_rows == 0) {
            auto vals = allocate(context, out_bytes, Fill::device_unfilled);
            Batch batch(context);
            batch.fill(vals.get(), 0, out_bytes, 0);
            batch.commit_and_wait();
            record_gpu(context, 1, 0, 0, 0);
            return make_column(context, result_array(context, std::move(out_schema), num_groups, 0, nullptr, std::move(vals)));
        }
        // Short-circuit non-null COUNT_VALID -> COUNT_ALL (0 B scratch, 0 payload reads!).
        if (!has_nulls && !needs_nan_filter) return emit_count_all();

        uint32_t kind = MA_PAYLOAD_ANY;
        uint64_t align = 1;
        if (is_plain_f32) { kind = MA_PAYLOAD_FLOAT32; align = 4; }
        else if (is_plain_f64) { kind = MA_PAYLOAD_FLOAT64; align = 8; }
        std::vector<MTL::Buffer*> resources;
        Table tbl = make_table(context, arrays_of(*col->chunks), col->offsets->data(), align, resources);
        auto valid_flags = scratch(context, multiply(active_rows, sizeof(uint64_t), "agg scratch overflow"), Fill::device_unfilled);
        auto prefix_valid = scratch(context, multiply(active_rows + 1, sizeof(uint64_t), "agg scratch overflow"), Fill::device_unfilled);
        auto scan_flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
        const Scan scan = prepare_scan(context, active_rows);
        auto vals = allocate(context, out_bytes, Fill::device_unfilled);
        {
            const Binding pos_bind = seg_positions ? bind_new(seg_positions, context) : bind_new(scan_flags, context);
            const MAGroupPayloadParams pp{active_rows, num_groups, tbl.count, 0, 0, kind,
                                          skip_nan ? 1u : 0u, seg_positions ? 1u : 0u, 0, 0};
            const MAGroupCsrParams cp{num_groups, active_rows, 0, 0, 0, 0, 0};
            Batch batch(context);
            batch.use(resources);
            batch.dispatch("ma_group_valid_flags", pp,
                           {bind_new(tbl.entries, context), pos_bind, bind_new(valid_flags, context)},
                           groups(active_rows, MA_GPU_THREADS));
            encode_scan(batch, context, scan, bind_new(valid_flags, context), bind_new(prefix_valid, context),
                        bind_new(scan_flags, context));
            batch.dispatch("ma_group_count_valid", cp,
                           {bind_new(seg_offsets, context), bind_new(prefix_valid, context), bind_new(vals, context)},
                           groups(num_groups, MA_GPU_THREADS));
            batch.commit_and_wait();
        }
        record_gpu(context, 1, 0, 0, 0);
        return make_column(context, result_array(context, std::move(out_schema), num_groups, 0, nullptr, std::move(vals)));
    }

    if (op == MA_AGG_FIRST || op == MA_AGG_LAST) {
        if (!selectable(col_sc) || col_sc.layout.kind == LayoutKind::Null) return nullptr;
        uint32_t kind = MA_PAYLOAD_ANY;
        uint64_t align = 1;
        if (is_plain_f32) { kind = MA_PAYLOAD_FLOAT32; align = 4; }
        else if (is_plain_f64) { kind = MA_PAYLOAD_FLOAT64; align = 8; }

        BufferPtr idx_buf = allocate(context, multiply(num_groups, sizeof(int64_t), "agg index overflow"), Fill::device_unfilled);
        BufferPtr idx_val;
        uint64_t nulls = 0;

        if (active_rows == 0) {
            nulls = num_groups;
            const uint64_t vbytes = cpu::bitmap_bytes(num_groups);
            idx_val = allocate(context, vbytes, Fill::device_unfilled);
            Batch batch(context);
            batch.fill(idx_buf.get(), 0, num_groups * sizeof(int64_t), 0xff);
            batch.fill(idx_val.get(), 0, vbytes, 0x00);
            batch.commit_and_wait();
        } else if (!has_nulls && !needs_nan_filter) {
            // O(G) direct FIRST/LAST: no valid_flags, no full-N scan, no compaction!
            auto null_total = scratch(context, sizeof(uint32_t), Fill::device_zero);
            const Binding pos_bind = seg_positions ? bind_new(seg_positions, context) : bind_new(seg_offsets, context);
            const MAGroupCsrParams cp{num_groups, active_rows, 0, 0, 0,
                                      op == MA_AGG_FIRST ? 0u : 1u, seg_positions ? 1u : 0u};
            {
                Batch batch(context);
                batch.dispatch("ma_group_first_last_direct", cp,
                               {bind_new(seg_offsets, context), pos_bind, bind_new(idx_buf, context),
                                bind_new(null_total, context)},
                               groups(num_groups, MA_GPU_THREADS));
                batch.commit_and_wait();
            }
            nulls = word(null_total, context, 0);
            if (nulls > 0) {
                const uint64_t vbytes = cpu::bitmap_bytes(num_groups);
                idx_val = allocate(context, vbytes, Fill::device_unfilled);
                const MAGroupCsrParams cp2{num_groups, 0, 0, 0, static_cast<uint32_t>(vbytes), 0, 0};
                Batch b2(context);
                b2.dispatch("ma_group_idx_validity", cp2,
                            {bind_new(idx_buf, context), bind_new(idx_val, context)},
                            groups(vbytes, MA_GPU_THREADS));
                b2.commit_and_wait();
            }
        } else {
            std::vector<MTL::Buffer*> resources;
            Table tbl = make_table(context, arrays_of(*col->chunks), col->offsets->data(), align, resources);
            auto valid_flags = scratch(context, multiply(active_rows, sizeof(uint64_t), "agg scratch overflow"), Fill::device_unfilled);
            auto prefix_valid = scratch(context, multiply(active_rows + 1, sizeof(uint64_t), "agg scratch overflow"), Fill::device_unfilled);
            auto valid_rows = scratch(context, multiply(active_rows, sizeof(uint64_t), "agg scratch overflow"), Fill::device_unfilled);
            auto scan_flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
            auto null_total = scratch(context, sizeof(uint32_t), Fill::device_zero);
            const Scan scan = prepare_scan(context, active_rows);
            {
                const Binding pos_bind = seg_positions ? bind_new(seg_positions, context) : bind_new(scan_flags, context);
                const MAGroupPayloadParams pp{active_rows, num_groups, tbl.count, 0, 0, kind,
                                              skip_nan ? 1u : 0u, seg_positions ? 1u : 0u, 0, 0};
                const MAGroupCsrParams cp{num_groups, active_rows, 0, 0, 0, op == MA_AGG_FIRST ? 0u : 1u, 0};
                Batch batch(context);
                batch.use(resources);
                batch.dispatch("ma_group_valid_flags", pp,
                               {bind_new(tbl.entries, context), pos_bind, bind_new(valid_flags, context)},
                               groups(active_rows, MA_GPU_THREADS));
                encode_scan(batch, context, scan, bind_new(valid_flags, context), bind_new(prefix_valid, context),
                            bind_new(scan_flags, context));
                batch.dispatch("ma_group_compact_valid_rows", pp,
                               {pos_bind, bind_new(valid_flags, context),
                                bind_new(prefix_valid, context), bind_new(valid_rows, context)},
                               groups(active_rows, MA_GPU_THREADS));
                batch.dispatch("ma_group_first_last_idx", cp,
                               {bind_new(seg_offsets, context), bind_new(prefix_valid, context),
                                bind_new(valid_rows, context), bind_new(idx_buf, context),
                                bind_new(null_total, context)},
                               groups(num_groups, MA_GPU_THREADS));
                batch.commit_and_wait();
            }
            nulls = word(null_total, context, 0);
            if (nulls > 0) {
                const uint64_t vbytes = cpu::bitmap_bytes(num_groups);
                idx_val = allocate(context, vbytes, Fill::device_unfilled);
                const MAGroupCsrParams cp2{num_groups, 0, 0, 0, static_cast<uint32_t>(vbytes), 0, 0};
                Batch b2(context);
                b2.dispatch("ma_group_idx_validity", cp2,
                            {bind_new(idx_buf, context), bind_new(idx_val, context)},
                            groups(vbytes, MA_GPU_THREADS));
                b2.commit_and_wait();
            }
        }

        Schema i64_type;
        i64_type.format = "l";
        i64_type.layout = {LayoutKind::Fixed, 8};
        ArrayPtr taken_arr;
        {
            auto idx_arr = result_array(context, result_schema(i64_type, ARROW_FLAG_NULLABLE),
                                        num_groups, nulls, std::move(idx_val), std::move(idx_buf));
            OneChunkView idx_one(std::move(idx_arr));
            auto taken = take(context, {*col}, source_rows, idx_one.view, true);
            taken_arr = std::move(taken[0][0]);
        }
        auto arr = std::make_shared<ArrayData>(*taken_arr);
        arr->schema = std::move(out_schema);
        return make_column(context, std::move(arr));
    }

    if (col_sc.dictionary || extension(col_sc)) return nullptr;

    // Exact float32 pairwise-block tree SUM matching tree_float_sum<float>,
    // using 32-lane SIMD cooperative 64-float `-0.0f` left-to-right fold.
    if (op == MA_AGG_SUM && col_sc.format == "f") {
        const uint64_t out_bytes = multiply(num_groups, sizeof(float), "agg output size overflow");
        if (active_rows == 0) {
            auto vals = allocate(context, out_bytes, Fill::device_unfilled);
            Batch batch(context);
            batch.fill(vals.get(), 0, out_bytes, 0);
            batch.commit_and_wait();
            record_gpu(context, 1, 0, 0, 0);
            return make_column(context, result_array(context, std::move(out_schema), num_groups, 0, nullptr, std::move(vals)));
        }

        std::vector<MTL::Buffer*> resources;
        Table tbl = make_table(context, arrays_of(*col->chunks), col->offsets->data(), 4, resources);
        const bool direct_f32 = !has_nulls && !skip_nan;

        BufferPtr valid_seg_offsets, compact_f32, local_block_starts;
        const ma_buffer* bstarts_ptr = nullptr;
        uint64_t total_blocks = 0;
        uint32_t widest = 0;

        if (direct_f32) {
            ensure_blocks_64(context, num_groups, seg_offsets, cache);
            bstarts_ptr = cache.block_starts_64.get();
            total_blocks = cache.total_blocks_64;
            widest = cache.widest_block_64;
        } else {
            auto valid_flags = scratch(context, multiply(active_rows, sizeof(uint64_t), "agg scratch overflow"), Fill::device_unfilled);
            auto prefix_valid = scratch(context, multiply(active_rows + 1, sizeof(uint64_t), "agg scratch overflow"), Fill::device_unfilled);
            compact_f32 = scratch(context, multiply(active_rows, sizeof(float), "agg scratch overflow"), Fill::device_unfilled);
            valid_seg_offsets = scratch(context, multiply(num_groups + 1, sizeof(uint64_t), "agg scratch overflow"), Fill::device_unfilled);
            auto block_counts = scratch(context, multiply(num_groups, sizeof(uint64_t), "agg scratch overflow"), Fill::device_unfilled);
            local_block_starts = scratch(context, multiply(num_groups + 1, sizeof(uint64_t), "agg scratch overflow"), Fill::device_unfilled);
            auto max_blocks = scratch(context, sizeof(uint32_t), Fill::device_zero);
            auto scan_flags1 = scratch(context, sizeof(uint32_t), Fill::device_zero);
            auto scan_flags2 = scratch(context, sizeof(uint32_t), Fill::device_zero);
            const Scan scan_rows = prepare_scan(context, active_rows);
            const Scan scan_segs = prepare_scan(context, num_groups);
            const Binding pos_bind = seg_positions ? bind_new(seg_positions, context) : bind_new(scan_flags1, context);
            const MAGroupPayloadParams pp{active_rows, num_groups, tbl.count, 4, 4, MA_PAYLOAD_FLOAT32,
                                          skip_nan ? 1u : 0u, seg_positions ? 1u : 0u, 0, 0};
            const MAGroupCsrParams cp{num_groups, active_rows, 0, 0, 0, 0, 0};
            Batch batch(context);
            batch.use(resources);
            batch.dispatch("ma_group_valid_flags", pp,
                           {bind_new(tbl.entries, context), pos_bind, bind_new(valid_flags, context)},
                           groups(active_rows, MA_GPU_THREADS));
            encode_scan(batch, context, scan_rows, bind_new(valid_flags, context), bind_new(prefix_valid, context),
                        bind_new(scan_flags1, context));
            batch.dispatch("ma_group_f32_compact", pp,
                           {bind_new(tbl.entries, context), pos_bind, bind_new(valid_flags, context),
                            bind_new(prefix_valid, context), bind_new(compact_f32, context)},
                           groups(active_rows, MA_GPU_THREADS));
            batch.dispatch("ma_group_f32_seg_offsets", cp,
                           {bind_new(seg_offsets, context), bind_new(prefix_valid, context),
                            bind_new(valid_seg_offsets, context), bind_new(block_counts, context),
                            bind_new(max_blocks, context)},
                           groups(num_groups + 1, MA_GPU_THREADS));
            encode_scan(batch, context, scan_segs, bind_new(block_counts, context), bind_new(local_block_starts, context),
                        bind_new(scan_flags2, context));
            batch.commit_and_wait();
            total_blocks = read_u64(local_block_starts, context, num_groups);
            widest = word(max_blocks, context, 0);
            bstarts_ptr = local_block_starts.get();
            tbl = {};
        }

        auto vals = allocate(context, out_bytes, Fill::device_unfilled);
        if (total_blocks == 0) {
            Batch b2(context);
            b2.fill(vals.get(), 0, out_bytes, 0);
            b2.commit_and_wait();
        } else {
            auto partials_a = scratch(context, multiply(total_blocks, sizeof(float), "agg scratch overflow"), Fill::device_unfilled);
            auto owners = scratch(context, multiply(total_blocks, sizeof(uint32_t), "agg scratch overflow"), Fill::device_unfilled);
            BufferPtr partials_b;
            if (widest > 1)
                partials_b = scratch(context, multiply(total_blocks, sizeof(float), "agg scratch overflow"), Fill::device_unfilled);

            Batch b2(context);
            const MAGroupCsrParams pp{num_groups, 0, total_blocks, 0, 0, 0, 0};
            const uint64_t simd_grid = groups(total_blocks, MA_GPU_SIMD_GROUPS);
            if (direct_f32) {
                b2.use(resources);
                const Binding pos_bind = seg_positions ? bind_new(seg_positions, context) : bind_new(seg_offsets, context);
                const MAGroupPayloadParams dp{total_blocks, num_groups, tbl.count, 4, 4, MA_PAYLOAD_FLOAT32,
                                              0u, seg_positions ? 1u : 0u, 0, 0};
                b2.dispatch("ma_group_f32_partial_direct", dp,
                            {bind_new(tbl.entries, context), bind_new(seg_offsets, context), pos_bind,
                             bind_new(bstarts_ptr, context), bind_new(partials_a, context), bind_new(owners, context)},
                            simd_grid);
            } else {
                b2.dispatch("ma_group_f32_partial", pp,
                            {bind_new(valid_seg_offsets, context), bind_new(bstarts_ptr, context),
                             bind_new(compact_f32, context), bind_new(partials_a, context), bind_new(owners, context)},
                            simd_grid);
            }
            uint32_t level = 0;
            uint32_t cur_widest = widest;
            bool in_a = true;
            while (cur_widest > 1) {
                const MAGroupCsrParams lp{num_groups, 0, total_blocks, 0, 0, 0, level};
                b2.dispatch("ma_group_f32_level", lp,
                            {bind_new(bstarts_ptr, context), bind_new(owners, context),
                             bind_new(in_a ? partials_a : partials_b, context),
                             bind_new(in_a ? partials_b : partials_a, context)},
                            groups(total_blocks, MA_GPU_THREADS));
                cur_widest = cur_widest / 2 + (cur_widest & 1u);
                in_a = !in_a;
                ++level;
            }
            b2.dispatch("ma_group_f32_write", pp,
                        {bind_new(bstarts_ptr, context),
                         bind_new(in_a ? partials_a : partials_b, context),
                         bind_new(vals, context)},
                        groups(num_groups, MA_GPU_THREADS));
            b2.commit_and_wait();
        }
        record_gpu(context, 1, 0, 0, 0);
        return make_column(context, result_array(context, std::move(out_schema), num_groups, 0, nullptr, std::move(vals)));
    }

    if (op != MA_AGG_SUM && op != MA_AGG_MIN && op != MA_AGG_MAX) return nullptr;

    const std::string_view fmt = col_sc.format;
    bool is_signed = false;
    uint32_t kind = MA_PAYLOAD_SIGNED;
    uint32_t in_width = 0;
    if (fmt.size() == 1 && std::string_view("csil").find(fmt[0]) != std::string_view::npos) {
        is_signed = true;
        kind = MA_PAYLOAD_SIGNED;
        in_width = static_cast<uint32_t>(col_sc.layout.byte_width);
    } else if (fmt.size() == 1 && std::string_view("CSIL").find(fmt[0]) != std::string_view::npos) {
        is_signed = false;
        kind = MA_PAYLOAD_UNSIGNED;
        in_width = static_cast<uint32_t>(col_sc.layout.byte_width);
    } else if (fmt == "b" && op == MA_AGG_SUM) {
        is_signed = true;
        kind = MA_PAYLOAD_BOOL;
        in_width = 1;
    } else {
        return nullptr;
    }

    if (active_rows == 0) {
        if (op == MA_AGG_SUM) {
            const uint64_t out_bytes = multiply(num_groups, sizeof(uint64_t), "agg output size overflow");
            auto vals = allocate(context, out_bytes, Fill::device_unfilled);
            Batch batch(context);
            batch.fill(vals.get(), 0, out_bytes, 0);
            batch.commit_and_wait();
            record_gpu(context, 1, 0, 0, 0);
            return make_column(context, result_array(context, std::move(out_schema), num_groups, 0, nullptr, std::move(vals)));
        }
        const uint64_t out_w = out_schema->layout.byte_width;
        const uint64_t out_bytes = multiply(num_groups, out_w, "agg output size overflow");
        const uint64_t vbytes = cpu::bitmap_bytes(num_groups);
        auto [vals, val_bits] = outputs<2>(context, {out_bytes, vbytes}, {true, true}, Fill::device_unfilled);
        Batch batch(context);
        batch.fill(vals.get(), 0, out_bytes, 0);
        batch.fill(val_bits.get(), 0, vbytes, 0);
        batch.commit_and_wait();
        record_gpu(context, 1, 0, 0, 0);
        return make_column(context, result_array(context, std::move(out_schema), num_groups, num_groups,
                                                 std::move(val_bits), std::move(vals)));
    }

    // Modular 64-bit wraparound SUM on int64 / uint64:
    // Uses 1-dispatch grid-stride whole-table reducer when num_groups == 1,
    // otherwise indirect/cached 64-row SIMD-coop block sum (drops dead
    // `gathered_val` write AND full-N `prefix_sum` scan!).
    if (op == MA_AGG_SUM && !checked && in_width == 8) {
        auto vals = allocate(context, multiply(num_groups, sizeof(uint64_t), "agg output size overflow"),
                             Fill::device_zero);
        if (num_groups == 1) {
            std::vector<MTL::Buffer*> resources;
            Table tbl = make_table(context, arrays_of(*col->chunks), col->offsets->data(), 8, resources);
            const uint64_t grid = std::max<uint64_t>(1u, std::min<uint64_t>(groups(active_rows, MA_GPU_THREADS * 4), 1024u));
            const Binding pos_bind = seg_positions ? bind_new(seg_positions, context) : bind_new(vals, context);
            const MAGroupPayloadParams pp{active_rows, 1, tbl.count, 8, 8, kind,
                                          0u, seg_positions ? 1u : 0u, 0u, static_cast<uint32_t>(grid)};
            Batch batch(context);
            batch.use(resources);
            batch.dispatch("ma_group_wrap_sum_whole", pp,
                           {bind_new(tbl.entries, context), pos_bind, bind_new(vals, context)}, grid);
            batch.commit_and_wait();
            record_gpu(context, 1, 0, 0, 0);
            return make_column(context, result_array(context, std::move(out_schema), num_groups, 0, nullptr, std::move(vals)));
        }
        ensure_blocks_64(context, num_groups, seg_offsets, cache);
        if (cache.total_blocks_64 > 0) {
            const uint64_t simd_grid = groups(cache.total_blocks_64, MA_GPU_SIMD_GROUPS);
            if (const auto* cached = find_cached_col(cache, col, 8u)) {
                const MAGroupCsrParams cp{num_groups, active_rows, cache.total_blocks_64, 0, 0, 0, 0};
                Batch batch(context);
                batch.dispatch("ma_group_wrap_sum_cached", cp,
                               {bind_new(seg_offsets, context), bind_new(cache.block_starts_64, context),
                                bind_new(cached->values, context), bind_new(vals, context)},
                               simd_grid);
                batch.commit_and_wait();
            } else {
                std::vector<MTL::Buffer*> resources;
                Table tbl = make_table(context, arrays_of(*col->chunks), col->offsets->data(), 8, resources);
                const Binding pos_bind = seg_positions ? bind_new(seg_positions, context) : bind_new(seg_offsets, context);
                const MAGroupPayloadParams pp{cache.total_blocks_64, num_groups, tbl.count, 8, 8, kind,
                                              0u, seg_positions ? 1u : 0u, 0u, 0u};
                Batch batch(context);
                batch.use(resources);
                batch.dispatch("ma_group_wrap_sum_blocks", pp,
                               {bind_new(tbl.entries, context), bind_new(seg_offsets, context), pos_bind,
                                bind_new(cache.block_starts_64, context), bind_new(vals, context)},
                               simd_grid);
                batch.commit_and_wait();
            }
        }
        record_gpu(context, 1, 0, 0, 0);
        return make_column(context, result_array(context, std::move(out_schema), num_groups, 0, nullptr, std::move(vals)));
    }

    const uint32_t gather_width = in_width == 8 ? 8u : 4u;
    ma_buffer* vals_buf_ptr = nullptr;
    ma_buffer* val_bmp_ptr = nullptr;

    // Whole-table zero-gather fast path when input is a single contiguous aligned non-null chunk.
    if (!seg_positions && !has_nulls && in_width == gather_width && kind != MA_PAYLOAD_BOOL &&
        col->chunks->size() == 1 && (*col->chunks)[0] &&
        static_cast<uint64_t>((*col->chunks)[0]->length) == active_rows &&
        (*col->chunks)[0]->buffers.size() > 1 && (*col->chunks)[0]->buffers[1]) {
        ma_buffer* raw_buf = (*col->chunks)[0]->buffers[1].get();
        if (device_view(raw_buf, context).offset == 0) {
            vals_buf_ptr = raw_buf;
        }
    }
    if (!vals_buf_ptr) {
        const auto& cached = get_or_gather_col(context, col, in_width, gather_width, kind,
                                               num_groups, seg_positions, active_rows, cache);
        vals_buf_ptr = cached.values.get();
        val_bmp_ptr = cached.has_validity ? cached.validity.get() : nullptr;
    }

    ma_fixed_width_view offsets_view{};
    offsets_view.struct_size = sizeof(offsets_view);
    offsets_view.abi_version = MA_RUNTIME_ABI_VERSION;
    offsets_view.values = const_cast<ma_buffer*>(seg_offsets);
    offsets_view.length = num_groups + 1;
    offsets_view.byte_width = sizeof(uint64_t);

    ma_fixed_width_view vals_view{};
    vals_view.struct_size = sizeof(vals_view);
    vals_view.abi_version = MA_RUNTIME_ABI_VERSION;
    vals_view.values = vals_buf_ptr;
    vals_view.validity = val_bmp_ptr;
    vals_view.length = active_rows;
    vals_view.byte_width = gather_width;

    ma_segment_reduce_options s_opts{};
    s_opts.struct_size = sizeof(s_opts);
    s_opts.abi_version = MA_RUNTIME_ABI_VERSION;
    s_opts.op = op == MA_AGG_SUM ? MA_SEGMENT_SUM : (op == MA_AGG_MIN ? MA_SEGMENT_MIN : MA_SEGMENT_MAX);
    s_opts.value_type = is_signed ? (gather_width == 8 ? MA_VALUE_INT64 : MA_VALUE_INT32)
                                  : (gather_width == 8 ? MA_VALUE_UINT64 : MA_VALUE_UINT32);
    s_opts.min_count = op == MA_AGG_SUM ? 0u : 1u;

    ma_fixed_width_result s_res{};
    segment_reduce(context, offsets_view, vals_view, s_opts, s_res);
    BufferPtr res_vals(s_res.values);
    BufferPtr res_val_bits(s_res.validity);

    if (op != MA_AGG_SUM && in_width < 4) {
        auto narrow_vals = allocate(context, multiply(num_groups, in_width, "agg output size overflow"), Fill::device_unfilled);
        const MAGroupCsrParams np{num_groups, 0, 0, 0, 0, 0, 0};
        Batch nb(context);
        nb.dispatch(in_width == 1 ? "ma_group_narrow_w1" : "ma_group_narrow_w2", np,
                    {bind_new(res_vals, context), bind_new(narrow_vals, context)},
                    groups(num_groups, MA_GPU_THREADS));
        nb.commit_and_wait();
        res_vals = std::move(narrow_vals);
    }
    return make_column(context, result_array(context, std::move(out_schema), num_groups, s_res.null_count,
                                             std::move(res_val_bits), std::move(res_vals)));
}

ColumnPtr eval_group_agg_gpu(ma_context* context, const ChunkedView* col, std::shared_ptr<const Schema> out_schema,
                             uint32_t op, bool checked, bool skip_nan, uint64_t source_rows, uint64_t num_groups,
                             const ma_buffer* seg_offsets, const ma_buffer* seg_positions, uint64_t active_rows) {
    GroupAggCache local_cache;
    return eval_group_agg_gpu_cached(context, col, std::move(out_schema), op, checked, skip_nan,
                                     source_rows, num_groups, seg_offsets, seg_positions, active_rows, local_cache);
}

namespace {
bool classify_hash_key_schema(const Schema& sc, uint32_t& width, bool& is_signed) noexcept {
    if (sc.dictionary || sc.layout.kind != LayoutKind::Fixed) return false;
    if (sc.format.size() != 1) return false;
    switch (sc.format[0]) {
    case 'c': width = 1; is_signed = true;  return true;
    case 's': width = 2; is_signed = true;  return true;
    case 'i': width = 4; is_signed = true;  return true;
    case 'l': width = 8; is_signed = true;  return true;
    case 'C': width = 1; is_signed = false; return true;
    case 'S': width = 2; is_signed = false; return true;
    case 'I': width = 4; is_signed = false; return true;
    case 'L': width = 8; is_signed = false; return true;
    default: return false;
    }
}

bool classify_hash_val_schema(const Schema& sc, uint32_t& width, uint32_t& kind) noexcept {
    if (sc.dictionary) return false;
    if (sc.layout.kind == LayoutKind::Boolean) {
        width = 1;
        kind = MA_HASH_TYPE_BOOL;
        return true;
    }
    if (sc.layout.kind != LayoutKind::Fixed || sc.format.size() != 1) return false;
    switch (sc.format[0]) {
    case 'c': width = 1; kind = MA_HASH_TYPE_SIGNED;   return true;
    case 's': width = 2; kind = MA_HASH_TYPE_SIGNED;   return true;
    case 'i': width = 4; kind = MA_HASH_TYPE_SIGNED;   return true;
    case 'l': width = 8; kind = MA_HASH_TYPE_SIGNED;   return true;
    case 'C': width = 1; kind = MA_HASH_TYPE_UNSIGNED; return true;
    case 'S': width = 2; kind = MA_HASH_TYPE_UNSIGNED; return true;
    case 'I': width = 4; kind = MA_HASH_TYPE_UNSIGNED; return true;
    case 'L': width = 8; kind = MA_HASH_TYPE_UNSIGNED; return true;
    case 'f': width = 4; kind = MA_HASH_TYPE_F32;      return true;
    case 'g': width = 8; kind = MA_HASH_TYPE_F64;      return true;
    default: return false;
    }
}

struct HostU64Chunks {
    std::vector<const uint64_t*> ptrs;
    std::vector<uint64_t> starts;
    std::vector<uint64_t> ends;
    uint64_t load(uint64_t row) const noexcept {
        if (ptrs.size() == 1) return ptrs[0][row];
        const auto it = std::upper_bound(ends.begin(), ends.end(), row);
        const size_t i = static_cast<size_t>(it - ends.begin());
        return ptrs[i][row - starts[i]];
    }
};

HostU64Chunks resolve_host_u64_chunks(ma_context* context, const ChunkedView& col) {
    HostU64Chunks out;
    out.ptrs.reserve(col.chunks->size());
    out.starts.reserve(col.chunks->size());
    out.ends.reserve(col.chunks->size());
    for (size_t i = 0; i < col.chunks->size(); ++i) {
        const auto& arr = *(*col.chunks)[i];
        if (!arr.length) continue;
        out.ptrs.push_back(reinterpret_cast<const uint64_t*>(read(arr.buffers[1].get(), context).data));
        out.starts.push_back(static_cast<uint64_t>((*col.offsets)[i]));
        out.ends.push_back(static_cast<uint64_t>((*col.offsets)[i + 1]));
    }
    return out;
}
} // namespace

std::optional<HashMultiResult> try_group_hash_multi(ma_context* context, const ChunkedView& key_col,
                                                    const std::vector<HashMultiAggSpec>& aggs,
                                                    uint64_t rows, bool sorted_order, bool drop_null_keys,
                                                    bool checked_overflow, bool skip_nan) {
    if (rows < 4096 || rows >= UINT32_MAX || aggs.empty() || aggs.size() > MA_HASH_MULTI_MAX_AGGS)
        return std::nullopt;
    uint32_t key_width = 0;
    bool key_signed = false;
    if (!classify_hash_key_schema(*key_col.schema, key_width, key_signed)) return std::nullopt;

    struct PlannedCol {
        const ChunkedView* view = nullptr;
        uint32_t width = 0;
        uint32_t kind = 0;
    };
    struct PlannedAgg {
        size_t orig_idx = 0;
        uint32_t hash_op = 0;
        uint32_t col_idx = 0;
        uint32_t word_offset = 0;
        uint32_t width = 0;
        uint32_t kind = 0;
        uint32_t exec_idx = 0;
    };

    std::vector<PlannedCol> pcols;
    std::vector<PlannedAgg> paggs;
    paggs.reserve(aggs.size());
    bool need_count = false;

    for (size_t i = 0; i < aggs.size(); ++i) {
        const auto& sp = aggs[i];
        PlannedAgg pa{};
        pa.orig_idx = i;
        if (sp.op == MA_AGG_COUNT_ALL) {
            pa.hash_op = MA_HASH_OP_COUNT_ALL;
            need_count = true;
            paggs.push_back(pa);
            continue;
        }
        if (!sp.column) return std::nullopt;
        uint32_t vw = 0, vk = 0;
        if (!classify_hash_val_schema(*sp.column->schema, vw, vk)) return std::nullopt;
        if (sp.op == MA_AGG_COUNT_VALID) {
            pa.hash_op = MA_HASH_OP_COUNT_VALID;
        } else if (sp.op == MA_AGG_SUM) {
            if (vk == MA_HASH_TYPE_SIGNED) pa.hash_op = MA_HASH_OP_SUM_SIGNED;
            else if (vk == MA_HASH_TYPE_UNSIGNED) pa.hash_op = MA_HASH_OP_SUM_UNSIGNED;
            else return std::nullopt;
        } else if (sp.op == MA_AGG_MIN || sp.op == MA_AGG_MAX) {
            if (vk == MA_HASH_TYPE_BOOL) return std::nullopt;
            pa.hash_op = (sp.op == MA_AGG_MIN) ? MA_HASH_OP_MIN : MA_HASH_OP_MAX;
        } else {
            return std::nullopt;
        }
        uint32_t cidx = UINT32_MAX;
        for (uint32_t c = 0; c < pcols.size(); ++c) {
            if (pcols[c].view->chunks == sp.column->chunks &&
                pcols[c].width == vw && pcols[c].kind == vk) {
                cidx = c;
                break;
            }
        }
        if (cidx == UINT32_MAX) {
            if (pcols.size() >= MA_HASH_MULTI_MAX_COLS) return std::nullopt;
            cidx = static_cast<uint32_t>(pcols.size());
            pcols.push_back({sp.column, vw, vk});
        }
        pa.col_idx = cidx;
        pa.width = vw;
        pa.kind = vk;
        paggs.push_back(pa);
    }

    // Group aggs sharing the same source column adjacently so the GPU kernel
    // loads each input column once per row into a scalar register.
    std::stable_sort(paggs.begin(), paggs.end(), [](const PlannedAgg& a, const PlannedAgg& b) {
        const uint32_t ca = (a.hash_op == MA_HASH_OP_COUNT_ALL) ? UINT32_MAX : a.col_idx;
        const uint32_t cb = (b.hash_op == MA_HASH_OP_COUNT_ALL) ? UINT32_MAX : b.col_idx;
        return ca < cb;
    });

    uint32_t word_cursor = MA_HASH_MULTI_HDR_WORDS;
    for (uint32_t a = 0; a < paggs.size(); ++a) {
        paggs[a].exec_idx = a;
        paggs[a].word_offset = word_cursor;
        switch (paggs[a].hash_op) {
        case MA_HASH_OP_COUNT_ALL: break;
        case MA_HASH_OP_COUNT_VALID: word_cursor += 1u; break;
        case MA_HASH_OP_SUM_SIGNED:
        case MA_HASH_OP_SUM_UNSIGNED: word_cursor += 3u; break;
        case MA_HASH_OP_MIN:
        case MA_HASH_OP_MAX: word_cursor += (paggs[a].width == 8u) ? 2u : 1u; break;
        }
    }
    // Round slot size to 16 B (or 64 B when 13..16 words) so slots stay cache-line-friendly.
    const uint32_t slot_words = (word_cursor + 3u) & ~3u;
    const uint64_t slot_bytes = uint64_t(slot_words) * sizeof(uint32_t);

    BufferPtr table;
    uint32_t slots = 0;
    try {
        require_gpu(context, rows);
        std::vector<MTL::Buffer*> resources;
        auto key_table = make_table(context, arrays_of(*key_col.chunks), key_col.offsets->data(), key_width, resources);
        std::vector<Table> val_tables(pcols.size());
        std::vector<MAChunk> host_chunks;
        MAHashMultiParams params{};
        params.rows = static_cast<uint32_t>(rows);
        params.key_chunks = key_table.count;
        params.key_width = key_width;
        params.key_signed = key_signed ? 1u : 0u;
        params.keep_null_keys = drop_null_keys ? 0u : 1u;
        params.slot_words = slot_words;
        params.num_cols = static_cast<uint32_t>(pcols.size());
        params.num_aggs = static_cast<uint32_t>(paggs.size());
        params.need_count = need_count ? 1u : 0u;
        for (size_t c = 0; c < pcols.size(); ++c) {
            const uint64_t align = (pcols[c].kind == MA_HASH_TYPE_BOOL) ? 1u : pcols[c].width;
            val_tables[c] = make_table(context, arrays_of(*pcols[c].view->chunks), pcols[c].view->offsets->data(),
                                       align, resources);
            params.cols[c] = {static_cast<uint32_t>(host_chunks.size()), val_tables[c].count,
                              pcols[c].width, pcols[c].kind};
            if (val_tables[c].count > 0) {
                const auto* raw = reinterpret_cast<const MAChunk*>(read(val_tables[c].entries.get(), context).data);
                host_chunks.insert(host_chunks.end(), raw, raw + val_tables[c].count);
            }
        }
        if (host_chunks.empty()) host_chunks.push_back(MAChunk{});
        for (uint32_t a = 0; a < paggs.size(); ++a) {
            params.aggs[a] = {paggs[a].hash_op, paggs[a].col_idx, paggs[a].word_offset, skip_nan ? 1u : 0u};
        }

        // CB1: TG-privatized 1,024-register HLL sketch over keys only (4 KiB TG).
        auto hll = scratch(context, MA_GROUP_HLL_REGS * sizeof(uint32_t), Fill::device_zero);
        {
            const uint64_t sketch_grid = std::min<uint64_t>(groups(rows, MA_GPU_THREADS), 1024u);
            Batch batch(context);
            batch.use(resources);
            batch.dispatch("ma_group_hll_sketch", params,
                           {bind_new(key_table.entries, context), bind_new(hll, context)}, sketch_grid);
            batch.commit_and_wait();
        }
        const auto* regs = reinterpret_cast<const uint32_t*>(read(hll.get(), context).data);
        constexpr double m = static_cast<double>(MA_GROUP_HLL_REGS);
        constexpr double alpha_m = 0.7213 / (1.0 + 1.079 / m);
        double inv_sum = 0.0;
        uint32_t zeros = 0;
        for (uint32_t i = 0; i < MA_GROUP_HLL_REGS; ++i) {
            if (regs[i] == 0) ++zeros;
            inv_sum += std::ldexp(1.0, -static_cast<int>(regs[i]));
        }
        double est = (alpha_m * m * m) / inv_sum;
        if (est <= 2.5 * m && zeros > 0) est = m * std::log(m / static_cast<double>(zeros));
        hll.reset();

        constexpr double kMaxHashGroups = 2000000.0;
        if (est > kMaxHashGroups) return std::nullopt;

        const uint64_t max_bytes = std::min<uint64_t>(available_headroom_bytes(context) / 2u, 256ull << 20);
        constexpr uint64_t kMaxSlots = 4ull << 20;
        uint64_t target = std::bit_ceil(std::max<uint64_t>(256u, static_cast<uint64_t>(std::ceil(est * 2.5 + 32.0))));
        if (target > kMaxSlots || (target + 1u) * slot_bytes > max_bytes) return std::nullopt;

        auto all_chunks_buf = allocate_scratch(context, host_chunks.size() * sizeof(MAChunk), Fill::unfilled);
        std::memcpy(mutable_data(all_chunks_buf.get()), host_chunks.data(), host_chunks.size() * sizeof(MAChunk));
        auto retry = scratch(context, sizeof(uint32_t), Fill::device_zero);

        bool succeeded = false;
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (target > kMaxSlots || (target + 1u) * slot_bytes > max_bytes) break;
            slots = static_cast<uint32_t>(target);
            table = scratch(context, (uint64_t(slots) + 1u) * slot_bytes, Fill::device_zero);
            if (attempt > 0) {
                Batch zb(context);
                zb.fill(retry.get(), 0, sizeof(uint32_t), 0);
                zb.commit_and_wait();
            }
            params.slots = slots;
            params.probe_limit = std::min<uint32_t>(slots, 4096u);
            Batch batch(context);
            batch.use(resources);
            batch.dispatch("ma_group_hash_multi", params,
                           {bind_new(key_table.entries, context), bind_new(all_chunks_buf, context),
                            bind_new(table, context), bind_new(retry, context)},
                           groups(rows, MA_GPU_THREADS));
            batch.commit_and_wait();
            if (!word(retry, context)) {
                succeeded = true;
                break;
            }
            table.reset();
            target *= 2u;
        }
        if (!succeeded) return std::nullopt;
    } catch (const Error& err) {
        if (err.status == MA_EOOM) return std::nullopt;
        throw;
    }

    // Parallel host compaction of observed slots.
    const auto* raw_slots = reinterpret_cast<const uint32_t*>(read(table.get(), context).data);
    const bool has_null = !drop_null_keys && raw_slots[uint64_t(slots) * slot_words + 3u] != 0u;
    const unsigned lanes = parallel::choose_lanes(slots, 32768);
    std::array<uint32_t, parallel::max_lanes> lane_counts{};
    parallel::run_lanes(lanes, [&](unsigned lane) {
        const uint32_t b = static_cast<uint32_t>((uint64_t(lane) * slots) / lanes);
        const uint32_t e = static_cast<uint32_t>((uint64_t(lane + 1) * slots) / lanes);
        uint32_t c = 0;
        for (uint32_t s = b; s < e; ++s) c += raw_slots[uint64_t(s) * slot_words + 3u] != 0u;
        lane_counts[lane] = c;
    });
    std::array<uint32_t, parallel::max_lanes> lane_off{};
    uint32_t nonnull_count = 0;
    for (unsigned l = 0; l < lanes; ++l) {
        lane_off[l] = nonnull_count;
        nonnull_count += lane_counts[l];
    }
    const uint64_t total_count = uint64_t(nonnull_count) + (has_null ? 1u : 0u);

    if (total_count == 0) {
        HashMultiResult empty;
        empty.key_col = make_column(context, result_array(context, key_col.schema, 0, 0, nullptr, nullptr));
        empty.agg_cols.reserve(aggs.size());
        for (const auto& sp : aggs) {
            empty.agg_cols.push_back(make_column(context, result_array(context, sp.out_schema, 0, 0, nullptr, nullptr)));
        }
        record_gpu(context, 1, 0, 0, 0);
        return empty;
    }

    struct SlotOrder {
        uint64_t sort_key;
        uint32_t slot;
        uint32_t is_null;
    };
    UninitializedScratch<SlotOrder> order_a(context, total_count);
    SlotOrder* ord = order_a.data();
    parallel::run_lanes(lanes, [&](unsigned lane) {
        const uint32_t b = static_cast<uint32_t>((uint64_t(lane) * slots) / lanes);
        const uint32_t e = static_cast<uint32_t>((uint64_t(lane + 1) * slots) / lanes);
        uint32_t dst = lane_off[lane];
        for (uint32_t s = b; s < e; ++s) {
            const uint32_t* sl = raw_slots + uint64_t(s) * slot_words;
            if (!sl[3]) continue;
            if (sorted_order) {
                const uint64_t kbits = uint64_t(sl[0] & 0x3fffffu) |
                                       (uint64_t(sl[1] & 0x3fffffu) << 22) |
                                       (uint64_t(sl[2] & 0xfffffu) << 44);
                ord[dst++] = {kbits, s, 0u};
            } else {
                ord[dst++] = {uint64_t(~sl[3]), s, 0u};
            }
        }
    });
    if (has_null) {
        const uint32_t* nsl = raw_slots + uint64_t(slots) * slot_words;
        ord[nonnull_count] = {sorted_order ? 0ull : uint64_t(~nsl[3]), slots, 1u};
    }

    if (total_count > 1) {
        if (!sorted_order && total_count >= 4096) {
            // Parallel 8-bit LSD radix sort on 32-bit `first` row.
            UninitializedScratch<SlotOrder> order_b(context, total_count);
            SlotOrder* src = order_a.data();
            SlotOrder* dst = order_b.data();
            const unsigned rlanes = parallel::choose_lanes(total_count, 32768);
            for (uint32_t shift = 0; shift < 32; shift += 8) {
                std::vector<std::array<uint32_t, 256>> lhist(rlanes);
                parallel::run_lanes(rlanes, [&](unsigned lane) {
                    auto& h = lhist[lane];
                    h.fill(0);
                    const uint64_t b = (uint64_t(lane) * total_count) / rlanes;
                    const uint64_t e = (uint64_t(lane + 1) * total_count) / rlanes;
                    for (uint64_t i = b; i < e; ++i) ++h[(src[i].sort_key >> shift) & 0xffu];
                });
                bool constant = false;
                for (uint32_t bk = 0; bk < 256; ++bk) {
                    uint32_t sum = 0;
                    for (unsigned l = 0; l < rlanes; ++l) sum += lhist[l][bk];
                    if (sum == total_count) {
                        constant = true;
                        break;
                    }
                }
                if (constant) continue;
                uint32_t running = 0;
                for (uint32_t bk = 0; bk < 256; ++bk) {
                    for (unsigned l = 0; l < rlanes; ++l) {
                        const uint32_t c = lhist[l][bk];
                        lhist[l][bk] = running;
                        running += c;
                    }
                }
                parallel::run_lanes(rlanes, [&](unsigned lane) {
                    auto& h = lhist[lane];
                    const uint64_t b = (uint64_t(lane) * total_count) / rlanes;
                    const uint64_t e = (uint64_t(lane + 1) * total_count) / rlanes;
                    for (uint64_t i = b; i < e; ++i) dst[h[(src[i].sort_key >> shift) & 0xffu]++] = src[i];
                });
                std::swap(src, dst);
            }
            if (src != order_a.data()) {
                std::memcpy(order_a.data(), src, static_cast<size_t>(total_count * sizeof(SlotOrder)));
            }
            ord = order_a.data();
        } else if (!sorted_order) {
            std::sort(ord, ord + total_count,
                      [](const SlotOrder& a, const SlotOrder& b) { return a.sort_key < b.sort_key; });
        } else {
            // Null group (if any) stays strictly last at ord[nonnull_count].
            std::sort(ord, ord + nonnull_count, [&](const SlotOrder& a, const SlotOrder& b) {
                return key_signed ? (std::bit_cast<int64_t>(a.sort_key) < std::bit_cast<int64_t>(b.sort_key))
                                  : (a.sort_key < b.sort_key);
            });
        }
    }

    // Check checked-SUM overflow before materializing outputs.
    if (checked_overflow) {
        for (const auto& pa : paggs) {
            if (pa.hash_op != MA_HASH_OP_SUM_SIGNED && pa.hash_op != MA_HASH_OP_SUM_UNSIGNED) continue;
            const bool is_u = (pa.hash_op == MA_HASH_OP_SUM_UNSIGNED);
            const uint32_t wo = pa.word_offset;
            std::atomic<bool> ovf{false};
            parallel::parallel_for(total_count, 32768, [&](unsigned, uint64_t b, uint64_t e) {
                for (uint64_t i = b; i < e; ++i) {
                    if (ovf.load(std::memory_order_relaxed)) return;
                    const uint32_t* sl = raw_slots + uint64_t(ord[i].slot) * slot_words;
                    const uint32_t mid = sl[wo + 1u], hi = sl[wo + 2u];
                    const bool bad = is_u ? (hi != 0u)
                                          : !((hi == 0u && (mid >> 31) == 0u) ||
                                              (hi == 0xffffffffu && (mid >> 31) == 1u));
                    if (bad) {
                        ovf.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            });
            if (ovf.load(std::memory_order_relaxed)) {
                throw Error(MA_EOVERFLOW, is_u ? "uint64 grouped sum overflow" : "int64 grouped sum overflow");
            }
        }
    }

    // Materialize key output column.
    const uint64_t k_bytes = multiply(total_count, key_width, "key output size overflow");
    const uint64_t k_bmp = has_null ? cpu::bitmap_bytes(total_count) : 0;
    auto k_res = reserve(context, padded_capacity(k_bytes, context) + (k_bmp ? padded_capacity(k_bmp, context) : 0));
    auto k_vals = allocate_reserved(context, k_res, k_bytes, Fill::unfilled);
    auto k_bits = k_bmp ? allocate_reserved(context, k_res, k_bmp, Fill::zero) : nullptr;
    uint8_t* kdst = mutable_data(k_vals.get());
    uint8_t* kb = k_bits ? mutable_data(k_bits.get()) : nullptr;
    parallel::parallel_ranges(total_count, 32768, 64, [&](unsigned, uint64_t b, uint64_t e) {
        for (uint64_t i = b; i < e; ++i) {
            if (ord[i].is_null) {
                std::memset(kdst + i * key_width, 0, key_width);
            } else {
                const uint32_t* sl = raw_slots + uint64_t(ord[i].slot) * slot_words;
                const uint64_t kbits = uint64_t(sl[0] & 0x3fffffu) |
                                       (uint64_t(sl[1] & 0x3fffffu) << 22) |
                                       (uint64_t(sl[2] & 0xfffffu) << 44);
                std::memcpy(kdst + i * key_width, &kbits, key_width);
                if (kb) cpu::set_bit(kb, i);
            }
        }
    });
    auto k_sc = std::make_shared<Schema>(*key_col.schema);
    if (has_null) k_sc->flags |= ARROW_FLAG_NULLABLE;

    HashMultiResult res;
    res.num_groups = total_count;
    res.key_col = make_column(context, result_array(context, std::move(k_sc), static_cast<int64_t>(total_count),
                                                    has_null ? 1 : 0, std::move(k_bits), std::move(k_vals)));
    res.agg_cols.resize(aggs.size());

    // Pre-resolve host pointers only for 8-byte columns referenced by MIN/MAX.
    std::vector<std::optional<HostU64Chunks>> host_u64(pcols.size());
    for (const auto& pa : paggs) {
        if ((pa.hash_op == MA_HASH_OP_MIN || pa.hash_op == MA_HASH_OP_MAX) && pa.width == 8u &&
            !host_u64[pa.col_idx].has_value()) {
            host_u64[pa.col_idx] = resolve_host_u64_chunks(context, *pcols[pa.col_idx].view);
        }
    }

    constexpr uint64_t kQNaN64 = 0x7ff8000000000000ull;
    constexpr uint32_t kQNaN32 = 0x7fc00000u;

    for (const auto& pa : paggs) {
        const auto& out_sc = aggs[pa.orig_idx].out_schema;
        const uint32_t wo = pa.word_offset;
        if (pa.hash_op == MA_HASH_OP_COUNT_ALL || pa.hash_op == MA_HASH_OP_COUNT_VALID) {
            const uint64_t ab = multiply(total_count, sizeof(int64_t), "agg output size overflow");
            auto ares = reserve(context, padded_capacity(ab, context));
            auto avals = allocate_reserved(context, ares, ab, Fill::unfilled);
            auto* dst = reinterpret_cast<int64_t*>(mutable_data(avals.get()));
            const uint32_t widx = (pa.hash_op == MA_HASH_OP_COUNT_ALL) ? 4u : wo;
            parallel::parallel_for(total_count, 32768, [&](unsigned, uint64_t b, uint64_t e) {
                for (uint64_t i = b; i < e; ++i)
                    dst[i] = static_cast<int64_t>(raw_slots[uint64_t(ord[i].slot) * slot_words + widx]);
            });
            res.agg_cols[pa.orig_idx] = make_column(
                context, result_array(context, out_sc, static_cast<int64_t>(total_count), 0, nullptr, std::move(avals)));
        } else if (pa.hash_op == MA_HASH_OP_SUM_SIGNED || pa.hash_op == MA_HASH_OP_SUM_UNSIGNED) {
            const uint64_t ab = multiply(total_count, sizeof(uint64_t), "agg output size overflow");
            auto ares = reserve(context, padded_capacity(ab, context));
            auto avals = allocate_reserved(context, ares, ab, Fill::unfilled);
            auto* dst = reinterpret_cast<uint64_t*>(mutable_data(avals.get()));
            parallel::parallel_for(total_count, 32768, [&](unsigned, uint64_t b, uint64_t e) {
                for (uint64_t i = b; i < e; ++i) {
                    const uint32_t* sl = raw_slots + uint64_t(ord[i].slot) * slot_words;
                    dst[i] = uint64_t(sl[wo]) | (uint64_t(sl[wo + 1u]) << 32);
                }
            });
            res.agg_cols[pa.orig_idx] = make_column(
                context, result_array(context, out_sc, static_cast<int64_t>(total_count), 0, nullptr, std::move(avals)));
        } else {
            // MIN / MAX
            const bool want_max = (pa.hash_op == MA_HASH_OP_MAX);
            const uint32_t out_w = pa.width;
            const uint32_t zero_bit = 1u << pa.exec_idx;
            const uint32_t nan_bit = 1u << (8u + pa.exec_idx);
            const uint64_t ab = multiply(total_count, out_w, "agg output size overflow");
            const uint64_t bmp = cpu::bitmap_bytes(total_count);
            auto ares = reserve(context, padded_capacity(ab, context) + padded_capacity(bmp, context));
            auto avals = allocate_reserved(context, ares, ab, Fill::zero);
            auto abits = allocate_reserved(context, ares, bmp, Fill::zero);
            uint8_t* dst = mutable_data(avals.get());
            uint8_t* bits = mutable_data(abits.get());
            const HostU64Chunks* u64c = (out_w == 8u) ? &(*host_u64[pa.col_idx]) : nullptr;
            std::array<uint64_t, parallel::max_lanes> lnulls{};
            parallel::parallel_ranges(total_count, 32768, 64, [&](unsigned lane, uint64_t b, uint64_t e) {
                uint64_t ln = 0;
                for (uint64_t i = b; i < e; ++i) {
                    const uint32_t* sl = raw_slots + uint64_t(ord[i].slot) * slot_words;
                    const uint32_t vmask = sl[5];
                    const uint32_t fast32 = sl[wo];
                    if (pa.kind == MA_HASH_TYPE_SIGNED) {
                        const bool has_n = (fast32 != 0u) || ((vmask & zero_bit) != 0u);
                        const uint32_t wrow = (out_w == 8u) ? sl[wo + 1u] : 0u;
                        if (!has_n && !wrow) { ++ln; continue; }
                        int64_t best = 0;
                        if (has_n) {
                            const uint32_t ord32 = want_max ? fast32 : ~fast32;
                            best = static_cast<int64_t>(static_cast<int32_t>(ord32 ^ 0x80000000u));
                        }
                        if (wrow) {
                            const int64_t wv = std::bit_cast<int64_t>(u64c->load(wrow - 1u));
                            if (!has_n || (want_max ? (wv > best) : (wv < best))) best = wv;
                        }
                        std::memcpy(dst + i * out_w, &best, out_w);
                        cpu::set_bit(bits, i);
                    } else if (pa.kind == MA_HASH_TYPE_UNSIGNED) {
                        const bool has_n = (fast32 != 0u) || ((vmask & zero_bit) != 0u);
                        const uint32_t wrow = (out_w == 8u) ? sl[wo + 1u] : 0u;
                        if (!has_n && !wrow) { ++ln; continue; }
                        uint64_t best = 0;
                        if (has_n) best = static_cast<uint64_t>(want_max ? fast32 : ~fast32);
                        if (wrow) {
                            const uint64_t wv = u64c->load(wrow - 1u);
                            if (!has_n || (want_max ? (wv > best) : (wv < best))) best = wv;
                        }
                        std::memcpy(dst + i * out_w, &best, out_w);
                        cpu::set_bit(bits, i);
                    } else if (pa.kind == MA_HASH_TYPE_F32) {
                        if (vmask & nan_bit) {
                            std::memcpy(dst + i * 4, &kQNaN32, 4);
                            cpu::set_bit(bits, i);
                        } else if (fast32 != 0u || (vmask & zero_bit) != 0u) {
                            const uint32_t ord32 = want_max ? fast32 : ~fast32;
                            const uint32_t fb = (ord32 & 0x80000000u) ? (ord32 ^ 0x80000000u) : ~ord32;
                            std::memcpy(dst + i * 4, &fb, 4);
                            cpu::set_bit(bits, i);
                        } else {
                            ++ln;
                        }
                    } else { // MA_HASH_TYPE_F64
                        const uint32_t wrow = sl[wo + 1u];
                        if (vmask & nan_bit) {
                            std::memcpy(dst + i * 8, &kQNaN64, 8);
                            cpu::set_bit(bits, i);
                        } else if (wrow) {
                            const uint64_t db = u64c->load(wrow - 1u);
                            std::memcpy(dst + i * 8, &db, 8);
                            cpu::set_bit(bits, i);
                        } else {
                            ++ln;
                        }
                    }
                }
                lnulls[lane] = ln;
            });
            uint64_t nulls = 0;
            for (uint64_t n : lnulls) nulls += n;
            if (!nulls) abits.reset();
            res.agg_cols[pa.orig_idx] = make_column(
                context, result_array(context, out_sc, static_cast<int64_t>(total_count),
                                      static_cast<int64_t>(nulls), std::move(abits), std::move(avals)));
        }
    }

    record_gpu(context, 1, 0, 0, 0);
    return res;
}
} // namespace ma::detail::gpu
