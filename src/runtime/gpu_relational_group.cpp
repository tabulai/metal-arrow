#include "gpu_internal.hpp"
#include "ma/detail/relational_group.hpp"
#include "ma/detail/keys.hpp"
#include "../kernels/relational_group.h"

#include <algorithm>
#include <bit>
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

struct OneChunkView {
    std::vector<ArrayPtr> chunks;
    std::vector<int64_t> offsets;
    ChunkedView view;
    explicit OneChunkView(ArrayPtr data)
        : chunks{std::move(data)}, offsets{0, chunks[0]->length}, view{chunks[0]->schema, &chunks, &offsets} {}
    OneChunkView(const OneChunkView&) = delete;
    OneChunkView& operator=(const OneChunkView&) = delete;
};
} // namespace

std::pair<ColumnPtr, ColumnPtr> group_sum_i64(ma_context* context, const ChunkedView& keys,
                                              const ChunkedView& values, bool checked,
                                              bool drop_null_keys) {
    const auto rows = static_cast<uint64_t>(keys.offsets->back());
    require_gpu(context, rows);
    if (!rows) {
        auto out = relational::finish_groups(context, keys, values, nullptr, 0, checked);
        record_gpu(context, 1, 0, 0, 0);
        return out;
    }

    std::vector<MTL::Buffer*> resources;
    auto key_table = make_table(context, arrays_of(*keys.chunks), keys.offsets->data(), 8, resources);
    auto value_table = make_table(context, arrays_of(*values.chunks), values.offsets->data(), 8, resources);
    // A dense 256-key group array is small and handles the P2 workload. If any
    // key falls outside it, re-run the *whole* input through a sparse hash.
    // Grow only when probe limits are reached. Discard partial counts on retry.
    // Slot `slots` holds the optional null-key group when !drop_null_keys.
    const uint64_t maximum = std::bit_ceil(std::min<uint64_t>(2 * rows, uint64_t{1} << 31));
    uint32_t slots = MA_GPU_THREADS;
    bool dense = true;
    BufferPtr table;
    for (;;) {
        table = scratch(context, (uint64_t(slots) + 1) * sizeof(MAGroupSlot), Fill::device_zero);
        auto retry = scratch(context, sizeof(uint32_t), Fill::device_zero);
        const MAGroupSumParams params{static_cast<uint32_t>(rows), key_table.count, value_table.count, slots,
                                      slots >= maximum ? slots : std::min(slots, 64u),
                                      drop_null_keys ? 0u : 1u};
        Batch batch(context);
        batch.use(resources);
        batch.dispatch(dense ? "ma_group_i64_dense" : "ma_group_i64_hash", params,
                       {bind_new(key_table.entries, context), bind_new(value_table.entries, context),
                        bind_new(table, context), bind_new(retry, context)},
                       groups(rows, dense ? MA_GROUP_TILE : MA_GPU_THREADS));
        batch.commit_and_wait();
        if (!word(retry, context)) break;
        table.reset();
        if (!dense && slots == maximum) throw Error(MA_ENOTSUP, "group hash exceeds Metal slot limit");
        slots = static_cast<uint32_t>(std::min(maximum, dense ? uint64_t{512} : uint64_t(slots) * 4));
        dense = false;
    }

    const auto* cells = reinterpret_cast<const MAGroupSlot*>(read(table.get(), context).data);
    uint64_t count = 0;
    for (uint32_t slot = 0; slot < slots; ++slot) count += cells[slot].first_inv != 0;
    const bool has_null = !drop_null_keys && cells[slots].first_inv != 0;
    count += has_null ? 1u : 0u;
    Scratch<relational::Group> packed(context, count);
    uint64_t output = 0;
    for (uint32_t slot = 0; slot < slots; ++slot) {
        const auto& cell = cells[slot];
        if (!cell.first_inv) continue;
        const uint32_t first = ~cell.first_inv;
        int64_t id = static_cast<int64_t>(slot);
        if (!dense) {
            const uint64_t bits = uint64_t(cell.tag1) | (uint64_t(cell.tag2) << 32);
            id = std::bit_cast<int64_t>(bits);
        }
        const uint64_t low = (uint64_t(cell.mid) << 32) | cell.lo;
        const __int128_t high = std::bit_cast<int32_t>(cell.hi);
        packed[output++] = {uint64_t(first) + 1, id, high * (__int128_t{1} << 64) + low, false};
    }
    if (has_null) {
        const auto& cell = cells[slots];
        const uint32_t first = ~cell.first_inv;
        const uint64_t low = (uint64_t(cell.mid) << 32) | cell.lo;
        const __int128_t high = std::bit_cast<int32_t>(cell.hi);
        packed[output++] = {uint64_t(first) + 1, 0, high * (__int128_t{1} << 64) + low, true};
    }
    table.reset();
    auto result = relational::finish_groups(context, keys, values, packed.data(), count, checked);
    record_gpu(context, 1, 0, 0, 0);
    return result;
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
        const auto name = contiguous ? kernel("ma_single_code_sum_w", width) : "ma_single_code_sum_chunked";
        Batch batch(context);
        batch.use(resources);
        batch.dispatch(name.c_str(), params, {bind_new(k.entries, context), bind_new(v.entries, context),
                       bind_new(slots, context), bind_new(error, context)}, groups(rows, MA_GROUP_TILE));
        batch.commit_and_wait();
        if (word(error, context)) throw Error(MA_EINVAL, "categorical code outside declared domain");
    }
    const auto* cells = reinterpret_cast<const MACodePairSlot*>(read(slots.get(), context).data);
    Scratch<relational::Group> found(context, cardinality);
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
    auto table = scratch(context, uint64_t{slots} * sizeof(MACodePairSlot), Fill::device_zero);
    {
        std::vector<MTL::Buffer*> resources;
        const auto a = make_table(context, arrays_of(*key0.chunks), key0.offsets->data(), width0, resources);
        const auto b = make_table(context, arrays_of(*key1.chunks), key1.offsets->data(), width1, resources);
        const auto v = make_table(context, arrays_of(*values.chunks), values.offsets->data(), 4, resources);
        auto error = scratch(context, sizeof(uint32_t), Fill::device_zero);
        const MACodePairParams params{static_cast<uint32_t>(rows), card0, card1, a.count, b.count, v.count,
                                      width0, width1};
        const bool contiguous = a.count == 1 && b.count == 1 && v.count == 1 && width0 == width1 &&
                                !a.validity && !b.validity && !v.validity;
        const auto name = contiguous ? kernel("ma_code_pair_sum_w", width0) : "ma_code_pair_sum_general";
        Batch batch(context);
        batch.use(resources);
        batch.dispatch(name.c_str(), params, {bind_new(a.entries, context), bind_new(b.entries, context),
                       bind_new(v.entries, context), bind_new(table, context), bind_new(error, context)},
                       groups(rows, MA_GPU_THREADS));
        batch.commit_and_wait();
        if (word(error, context)) throw Error(MA_EINVAL, "categorical code outside declared domain");
    }

    const auto* cells = reinterpret_cast<const MACodePairSlot*>(read(table.get(), context).data);
    uint32_t count = 0;
    for (uint32_t slot = 0; slot < slots; ++slot) count += cells[slot].first_inv != 0;
    Scratch<relational::Group> groups_found(context, count);
    uint32_t output = 0;
    for (uint32_t slot = 0; slot < slots; ++slot) {
        const auto& cell = cells[slot];
        if (!cell.first_inv) continue;
        const uint64_t bits = (uint64_t{cell.hi} << 32) | cell.lo;
        groups_found[output++] = {uint64_t{~cell.first_inv} + 1, slot, std::bit_cast<int64_t>(bits), false};
    }
    table.reset();
    auto result = relational::finish_code_pairs(context, key0, key1, groups_found.data(), count, card1);
    record_gpu(context, 1, 0, 0, 0);
    return result;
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
    bool has_float = false;

    std::vector<MTL::Buffer*> resources;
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
            if (is_flt) has_float = true;
            const uint32_t bw = is_bool ? 1u : static_cast<uint32_t>(sc.layout.byte_width);
            const uint64_t align = is_bool ? 1u : std::min<uint64_t>(bw, 8);
            col_tables[k] = make_table(context, arrays_of(*col->chunks), col->offsets->data(), align, resources);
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
            norm_batch.use(resources);
            norm_batch.commit_and_wait();
        }
    }

    BufferPtr sorted_rows = sort_indices(context, id_keys, count, MA_NULLS_AT_END);
    id_keys.clear();
    norm_holders.clear();
    col_tables.clear();

    auto key_descs_buf = allocate_scratch(
        context, multiply(std::max<size_t>(host_descs.size(), 1), sizeof(MAFactorizeKeyDesc), "factorize scratch overflow"),
        Fill::unfilled);
    if (!host_descs.empty())
        std::memcpy(mutable_data(key_descs_buf.get()), host_descs.data(), host_descs.size() * sizeof(MAFactorizeKeyDesc));

    auto all_chunks_buf = allocate_scratch(
        context, multiply(std::max<size_t>(host_chunks.size(), 1), sizeof(MAChunk), "factorize scratch overflow"),
        Fill::unfilled);
    if (!host_chunks.empty()) {
        std::memcpy(mutable_data(all_chunks_buf.get()), host_chunks.data(), host_chunks.size() * sizeof(MAChunk));
    } else {
        const MAChunk empty{};
        std::memcpy(mutable_data(all_chunks_buf.get()), &empty, sizeof(empty));
    }

    auto excluded_flags = scratch(context, count, Fill::device_unfilled);
    auto run_flags = scratch(context, multiply(count, sizeof(uint64_t), "factorize scratch overflow"), Fill::device_unfilled);
    auto scan_out = scratch(context, multiply(count + 1, sizeof(uint64_t), "factorize scratch overflow"), Fill::device_unfilled);
    auto missing_total = scratch(context, sizeof(uint32_t), Fill::device_zero);
    auto scan_flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
    {
        const Scan scan = prepare_scan(context, count);
        const MAFactorizeParams mp{static_cast<uint32_t>(count), static_cast<uint32_t>(columns.size()),
                                   encode_nulls ? 1u : 0u, numeric_floats ? 1u : 0u,
                                   options.null_policy, 0u, 0u, 0u};
        Batch batch(context);
        batch.use(resources);
        batch.dispatch("ma_factorize_mark_runs", mp,
                       {bind_new(key_descs_buf, context), bind_new(all_chunks_buf, context),
                        bind_new(sorted_rows, context), bind_new(excluded_flags, context),
                        bind_new(run_flags, context), bind_new(missing_total, context)},
                       groups(count, MA_GPU_THREADS));
        encode_scan(batch, context, scan, bind_new(run_flags, context), bind_new(scan_out, context),
                    bind_new(scan_flags, context));
        batch.commit_and_wait();
    }
    const uint64_t G = read_u64(scan_out, context, count);
    const uint64_t missing = word(missing_total, context, 0);
    key_descs_buf.reset();
    all_chunks_buf.reset();
    missing_total.reset();
    scan_flags.reset();

    if (G == 0) {
        excluded_flags.reset();
        run_flags.reset();
        scan_out.reset();
        sorted_rows.reset();
        flush_async_gpu(context);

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
                       {bind_new(sorted_rows, context), bind_new(run_flags, context),
                        bind_new(scan_out, context), bind_new(rep_values, context)},
                       groups(count, MA_GPU_THREADS));
        batch.commit_and_wait();
    } else if (options.order == MA_FACTORIZE_FIRST) {
        auto first_reps = scratch(context, multiply(G, sizeof(uint64_t), "factorize scratch overflow"), Fill::device_unfilled);
        {
            const MAFactorizeParams cp{static_cast<uint32_t>(count), 0, 0, 0, 0, 0, 0, static_cast<uint32_t>(G)};
            Batch batch(context);
            batch.dispatch("ma_factorize_collect_reps", cp,
                           {bind_new(sorted_rows, context), bind_new(run_flags, context),
                            bind_new(scan_out, context), bind_new(first_reps, context)},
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
        first_reps.reset();
        run_perm.reset();
        flush_async_gpu(context);
    } else {
        // MA_FACTORIZE_SORTED with float tie/class ordering: order representatives by
        // first occurrence first, then stably sort those G unique tuples on GPU.
        auto first_reps = scratch(context, multiply(G, sizeof(uint64_t), "factorize scratch overflow"), Fill::device_unfilled);
        {
            const MAFactorizeParams cp{static_cast<uint32_t>(count), 0, 0, 0, 0, 0, 0, static_cast<uint32_t>(G)};
            Batch batch(context);
            batch.dispatch("ma_factorize_collect_reps", cp,
                           {bind_new(sorted_rows, context), bind_new(run_flags, context),
                            bind_new(scan_out, context), bind_new(first_reps, context)},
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
        flush_async_gpu(context);

        std::vector<ChunkedView> key_views;
        key_views.reserve(columns.size());
        for (const auto* col : columns) key_views.push_back(*col);

        BufferPtr ord;
        {
            auto tmp_idx = std::make_shared<ArrayData>();
            tmp_idx->schema = pos_schema;
            tmp_idx->length = static_cast<int64_t>(G);
            tmp_idx->null_count = 0;
            tmp_idx->buffers.push_back(nullptr);
            ma_buffer_retain(first_ordered_reps.get());
            tmp_idx->buffers.emplace_back(first_ordered_reps.get(), BufferDeleter{});
            OneChunkView idx_one(std::move(tmp_idx));
            auto taken = take(context, key_views, count, idx_one.view, false);

            std::vector<std::unique_ptr<SingleRows>> rep_holders;
            std::vector<Key> order_keys;
            rep_holders.reserve(columns.size());
            order_keys.reserve(columns.size());
            for (size_t k = 0; k < columns.size(); ++k) {
                rep_holders.push_back(std::make_unique<SingleRows>(std::move(taken[k][0])));
                order_keys.push_back({rep_holders.back()->rows(), spec_of(*columns[k]->schema), columns[k]->schema.get()});
            }
            ord = sort_indices(context, order_keys, G, MA_NULLS_AT_END);
        }
        flush_async_gpu(context);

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
        first_ordered_reps.reset();
        first_ordered_runs.reset();
        ord.reset();
        flush_async_gpu(context);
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
        const Binding remap_bind = has_remap ? bind_new(remap, context) : bind_new(scan_out, context);
        Batch batch(context);
        batch.dispatch("ma_factorize_scatter_codes", sp,
                       {bind_new(sorted_rows, context), bind_new(excluded_flags, context),
                        bind_new(run_flags, context), bind_new(scan_out, context),
                        remap_bind, bind_new(codes_values, context)},
                       groups(count, MA_GPU_THREADS));
        if (masked) {
            batch.dispatch("ma_factorize_pack_validity", sp,
                           {bind_new(codes_values, context), bind_new(codes_validity, context)},
                           groups(valid_bytes, MA_GPU_THREADS));
        }
        batch.commit_and_wait();
    }

    sorted_rows.reset();
    excluded_flags.reset();
    run_flags.reset();
    scan_out.reset();
    remap.reset();
    flush_async_gpu(context);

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
    active_groups.reset();
    active_row_ids.reset();
    flush_async_gpu(context);
    return {std::move(out_offsets), std::move(out_positions), active_rows};
}

ColumnPtr eval_group_agg_gpu(ma_context* context, const ChunkedView* col, std::shared_ptr<const Schema> out_schema,
                             uint32_t op, bool checked, bool skip_nan, uint64_t source_rows, uint64_t num_groups,
                             const ma_buffer* seg_offsets, const ma_buffer* seg_positions, uint64_t active_rows) {
    if (num_groups == 0) return nullptr;
    require_gpu(context, std::max({source_rows, num_groups, active_rows}));

    if (op == MA_AGG_COUNT_ALL) {
        auto vals = allocate(context, multiply(num_groups, sizeof(int64_t), "count output size overflow"), Fill::device_unfilled);
        const MAGroupCsrParams cp{num_groups, active_rows, 0, 0, 0, 0, 0};
        Batch batch(context);
        batch.dispatch("ma_group_count_all", cp,
                       {bind_new(seg_offsets, context), bind_new(vals, context)},
                       groups(num_groups, MA_GPU_THREADS));
        batch.commit_and_wait();
        record_gpu(context, 1, 0, 0, 0);
        return make_column(context, result_array(context, std::move(out_schema), num_groups, 0, nullptr, std::move(vals)));
    }

    if (!col) return nullptr;
    const Schema& col_sc = *col->schema;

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
        uint32_t kind = MA_PAYLOAD_ANY;
        uint64_t align = 1;
        if (!col_sc.dictionary && col_sc.format == "f") {
            kind = MA_PAYLOAD_FLOAT32;
            align = 4;
        } else if (!col_sc.dictionary && col_sc.format == "g") {
            kind = MA_PAYLOAD_FLOAT64;
            align = 8;
        }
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
        if (!col_sc.dictionary && col_sc.format == "f") {
            kind = MA_PAYLOAD_FLOAT32;
            align = 4;
        } else if (!col_sc.dictionary && col_sc.format == "g") {
            kind = MA_PAYLOAD_FLOAT64;
            align = 8;
        }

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
        flush_async_gpu(context);
        auto arr = std::make_shared<ArrayData>(*taken_arr);
        arr->schema = std::move(out_schema);
        return make_column(context, std::move(arr));
    }

    if (col_sc.dictionary || extension(col_sc)) return nullptr;

    // Exact float32 pairwise-block tree SUM matching tree_float_sum<float>.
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
        auto valid_flags = scratch(context, multiply(active_rows, sizeof(uint64_t), "agg scratch overflow"), Fill::device_unfilled);
        auto prefix_valid = scratch(context, multiply(active_rows + 1, sizeof(uint64_t), "agg scratch overflow"), Fill::device_unfilled);
        auto compact_f32 = scratch(context, multiply(active_rows, sizeof(float), "agg scratch overflow"), Fill::device_unfilled);
        auto valid_seg_offsets = scratch(context, multiply(num_groups + 1, sizeof(uint64_t), "agg scratch overflow"), Fill::device_unfilled);
        auto block_counts = scratch(context, multiply(num_groups, sizeof(uint64_t), "agg scratch overflow"), Fill::device_unfilled);
        auto block_starts = scratch(context, multiply(num_groups + 1, sizeof(uint64_t), "agg scratch overflow"), Fill::device_unfilled);
        auto max_blocks = scratch(context, sizeof(uint32_t), Fill::device_zero);
        auto scan_flags1 = scratch(context, sizeof(uint32_t), Fill::device_zero);
        auto scan_flags2 = scratch(context, sizeof(uint32_t), Fill::device_zero);
        {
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
            encode_scan(batch, context, scan_segs, bind_new(block_counts, context), bind_new(block_starts, context),
                        bind_new(scan_flags2, context));
            batch.commit_and_wait();
        }
        const uint64_t total_blocks = read_u64(block_starts, context, num_groups);
        const uint32_t widest = word(max_blocks, context, 0);
        valid_flags.reset();
        prefix_valid.reset();
        block_counts.reset();
        max_blocks.reset();
        scan_flags1.reset();
        scan_flags2.reset();
        tbl = {};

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
            b2.dispatch("ma_group_f32_partial", pp,
                        {bind_new(valid_seg_offsets, context), bind_new(block_starts, context),
                         bind_new(compact_f32, context), bind_new(partials_a, context), bind_new(owners, context)},
                        groups(total_blocks, MA_GPU_THREADS));
            uint32_t level = 0;
            uint32_t cur_widest = widest;
            bool in_a = true;
            while (cur_widest > 1) {
                const MAGroupCsrParams lp{num_groups, 0, total_blocks, 0, 0, 0, level};
                b2.dispatch("ma_group_f32_level", lp,
                            {bind_new(block_starts, context), bind_new(owners, context),
                             bind_new(in_a ? partials_a : partials_b, context),
                             bind_new(in_a ? partials_b : partials_a, context)},
                            groups(total_blocks, MA_GPU_THREADS));
                cur_widest = cur_widest / 2 + (cur_widest & 1u);
                in_a = !in_a;
                ++level;
            }
            b2.dispatch("ma_group_f32_write", pp,
                        {bind_new(block_starts, context),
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

    const uint64_t align = kind == MA_PAYLOAD_BOOL ? 1 : in_width;
    std::vector<MTL::Buffer*> resources;
    Table tbl = make_table(context, arrays_of(*col->chunks), col->offsets->data(), align, resources);
    const uint64_t g_vbytes = cpu::bitmap_bytes(active_rows);

    // Modular 64-bit wraparound SUM on int64 / uint64 via prefix scan.
    if (op == MA_AGG_SUM && !checked && in_width == 8) {
        auto gathered_val = scratch(context, g_vbytes, Fill::device_unfilled);
        auto gathered_buf = scratch(context, multiply(active_rows, sizeof(uint64_t), "agg scratch overflow"), Fill::device_unfilled);
        auto prefix_sum = scratch(context, multiply(active_rows + 1, sizeof(uint64_t), "agg scratch overflow"), Fill::device_unfilled);
        auto null_total = scratch(context, sizeof(uint32_t), Fill::device_zero);
        auto scan_flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
        const Scan scan = prepare_scan(context, active_rows);
        auto vals = allocate(context, multiply(num_groups, sizeof(uint64_t), "agg output size overflow"), Fill::device_unfilled);
        {
            const Binding pos_bind = seg_positions ? bind_new(seg_positions, context) : bind_new(scan_flags, context);
            const MAGroupPayloadParams pp{active_rows, num_groups, tbl.count, in_width, 8u, kind,
                                          0u, seg_positions ? 1u : 0u, static_cast<uint32_t>(g_vbytes), 0};
            const MAGroupCsrParams cp{num_groups, active_rows, 0, 0, 0, 0, 0};
            Batch batch(context);
            batch.use(resources);
            batch.dispatch("ma_group_gather_payload", pp,
                           {bind_new(tbl.entries, context), pos_bind, bind_new(gathered_val, context),
                            bind_new(gathered_buf, context), bind_new(null_total, context)},
                           groups(g_vbytes, MA_GPU_THREADS));
            encode_scan(batch, context, scan, bind_new(gathered_buf, context), bind_new(prefix_sum, context),
                        bind_new(scan_flags, context));
            batch.dispatch("ma_group_wrap_sum", cp,
                           {bind_new(seg_offsets, context), bind_new(prefix_sum, context), bind_new(vals, context)},
                           groups(num_groups, MA_GPU_THREADS));
            batch.commit_and_wait();
        }
        record_gpu(context, 1, 0, 0, 0);
        return make_column(context, result_array(context, std::move(out_schema), num_groups, 0, nullptr, std::move(vals)));
    }

    const uint32_t gather_width = in_width == 8 ? 8u : 4u;
    auto gathered_val = scratch(context, g_vbytes, Fill::device_unfilled);
    auto gathered_buf = scratch(context, multiply(active_rows, gather_width, "agg scratch overflow"), Fill::device_unfilled);
    auto null_total = scratch(context, sizeof(uint32_t), Fill::device_zero);
    {
        const Binding pos_bind = seg_positions ? bind_new(seg_positions, context) : bind_new(null_total, context);
        const MAGroupPayloadParams pp{active_rows, num_groups, tbl.count, in_width, gather_width, kind,
                                      0u, seg_positions ? 1u : 0u, static_cast<uint32_t>(g_vbytes), 0};
        Batch batch(context);
        batch.use(resources);
        batch.dispatch("ma_group_gather_payload", pp,
                       {bind_new(tbl.entries, context), pos_bind, bind_new(gathered_val, context),
                        bind_new(gathered_buf, context), bind_new(null_total, context)},
                       groups(g_vbytes, MA_GPU_THREADS));
        batch.commit_and_wait();
    }
    const uint64_t g_nulls = word(null_total, context, 0);
    tbl = {};
    null_total.reset();

    ma_fixed_width_view offsets_view{};
    offsets_view.struct_size = sizeof(offsets_view);
    offsets_view.abi_version = MA_RUNTIME_ABI_VERSION;
    offsets_view.values = const_cast<ma_buffer*>(seg_offsets);
    offsets_view.length = num_groups + 1;
    offsets_view.byte_width = sizeof(uint64_t);

    ma_fixed_width_view vals_view{};
    vals_view.struct_size = sizeof(vals_view);
    vals_view.abi_version = MA_RUNTIME_ABI_VERSION;
    vals_view.values = gathered_buf.get();
    vals_view.validity = g_nulls ? gathered_val.get() : nullptr;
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
    gathered_val.reset();
    gathered_buf.reset();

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
    flush_async_gpu(context);
    return make_column(context, result_array(context, std::move(out_schema), num_groups, s_res.null_count,
                                             std::move(res_val_bits), std::move(res_vals)));
}
} // namespace ma::detail::gpu
