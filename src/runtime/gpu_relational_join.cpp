#include "gpu_internal.hpp"
#include "gpu_scan_u32.hpp"
#include "metal_device.hpp"
#include "../kernels/ma_relational_join.h"
#include "ma/detail/relational_join.hpp"
#include "ma/detail/parallel.hpp"
#include "ma/detail/sort.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>

namespace ma::detail::gpu {
namespace {
BufferPtr build_index(ma_context* context, const ChunkedView& build, const Table& table,
                      const std::vector<MTL::Buffer*>& resources, MALeftLookupParams& params,
                      bool skip_dense = false) {
    // Int64 lookup tries the ordinary shuffled dimension [0, build_rows) unless skip_dense.
    // The int32 entry point supplies a bounded domain (or 0 to skip dense for sparse keys).
    // On MA_GPU_ERROR_RANGE or skip_dense: build Slot A (16 B, i64) or Slot A32 (8 B, i32),
    // catching MA_EOOM to fall back to stable sort_indices (index_mode = 1).
    // A one-word dummy is bound but never indexed for an empty build side.
    if (!params.build_rows) {
        return scratch(context, sizeof(uint32_t) * std::max<uint64_t>(1, params.dense_slots), Fill::zero);
    }
    const uint64_t orig_dense_slots = params.dense_slots;
    const auto group_count = groups(params.build_rows, MA_GPU_THREADS);
    BufferPtr index;
    if (!skip_dense && params.dense_slots > 0) {
        index = scratch(context, sizeof(uint32_t) * params.dense_slots, Fill::device_zero);
        auto state = scratch(context, 2 * sizeof(uint32_t), Fill::device_zero); // flags, null row + 1
        {
            Batch batch(context);
            batch.use(resources);
            batch.dispatch("ma_lookup_build_dense", params,
                           {bind_new(table.entries, context), bind_new(index, context), bind_new(state, context)},
                           group_count);
            batch.commit_and_wait();
        }
        const auto flags = word(state, context);
        if (flags & MA_GPU_ERROR_REPEAT) throw Error(MA_ENOTSUP, duplicate_lookup_key);
        params.null_row_plus_one = word(state, context, 1);
        if (!(flags & MA_GPU_ERROR_RANGE)) return index;
        index.reset();
    }

    // Open-addressed hash table: Slot A (16 B) for i64, Slot A32 (8 B) for i32.
    if (params.build_rows <= (uint64_t{1} << 30)) {
        const uint64_t slots = std::max<uint64_t>(16, std::bit_ceil(params.build_rows * 2));
        const uint64_t slot_bytes = (params.key_width == 4)
            ? sizeof(MAUniqueHashSlot32) : sizeof(MAUniqueHashSlot64);
        try {
            index = scratch(context, cpu::multiply(slots, slot_bytes, "lookup hash table size overflow"),
                            Fill::device_zero);
            auto hash_state = scratch(context, 2 * sizeof(uint32_t), Fill::device_zero);
            params.dense_slots = slots;
            params.index_mode = (params.key_width == 4) ? MA_LOOKUP_INDEX_HASH32 : MA_LOOKUP_INDEX_HASH64;
            {
                Batch batch(context);
                batch.use(resources);
                batch.dispatch(params.key_width == 4 ? "ma_lookup_build_hash32" : "ma_lookup_build_hash64",
                               params,
                               {bind_new(table.entries, context), bind_new(index, context),
                                bind_new(hash_state, context)},
                               group_count);
                batch.commit_and_wait();
            }
            const auto hflags = word(hash_state, context);
            if (hflags & MA_GPU_ERROR_REPEAT) throw Error(MA_ENOTSUP, duplicate_lookup_key);
            params.null_row_plus_one = word(hash_state, context, 1);
            return index;
        } catch (const Error& err) {
            if (err.status != MA_EOOM) throw;
            index.reset();
        }
    }

    // OOM (or build_rows > 2^30) fallback: reuse the stable GPU sort + adjacent uniqueness check.
    if (params.match_nulls && params.build_nulls > 1) {
        throw Error(MA_ENOTSUP, duplicate_lookup_key);
    }
    params.dense_slots = orig_dense_slots;
    params.index_mode = MA_LOOKUP_INDEX_SORTED;
    std::vector<Key> keys{{rows_of(build), spec_of(*build.schema), build.schema.get()}};
    index = sort_indices(context, keys, params.build_rows, MA_NULLS_AT_END);
    auto check_state = scratch(context, sizeof(uint32_t), Fill::device_zero);
    {
        Batch check(context);
        check.use(resources);
        check.dispatch("ma_lookup_check_sorted", params,
                       {bind_new(table.entries, context), bind_new(index, context),
                        bind_new(check_state, context)},
                       group_count);
        check.commit_and_wait();
    }
    if (word(check_state, context) & MA_GPU_ERROR_REPEAT) throw Error(MA_ENOTSUP, duplicate_lookup_key);
    if (params.match_nulls && params.build_nulls == 1 && params.null_row_plus_one == 0) {
        uint64_t null_row = 0;
        std::memcpy(&null_row,
                    read(index.get(), context).data + (params.build_rows - 1) * sizeof(uint64_t),
                    sizeof(null_row));
        params.null_row_plus_one = static_cast<uint32_t>(null_row + 1);
    }
    return index;
}
uint64_t count_nulls_u64(const ChunkedView& col) {
    uint64_t n = 0;
    for (const auto& ch : *col.chunks) n += static_cast<uint64_t>(ch->null_count);
    return n;
}
uint32_t count_nulls(const ChunkedView& col) {
    return static_cast<uint32_t>(count_nulls_u64(col));
}

LookupBuffers left_lookup(ma_context* context, const ChunkedView& probe, const ChunkedView& build,
                          const ChunkedView* payload, uint32_t width, uint64_t dense_slots,
                          bool match_nulls, bool need_validity, bool skip_dense = false) {
    const uint64_t probe_rows = probe.offsets->back(), build_rows = build.offsets->back();
    require_gpu(context, std::max(probe_rows, build_rows));
    LookupBuffers result;
    if (!probe_rows && !build_rows) {
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    std::vector<MTL::Buffer*> resources;
    const auto build_table = make_table(context, arrays_of(*build.chunks), build.offsets->data(), width, resources);
    MALeftLookupParams params{probe_rows, build_rows, dense_slots, 0, build_table.count, 0,
                              MA_LOOKUP_INDEX_DENSE, 0, width, match_nulls ? 1u : 0u, count_nulls(build)};
    auto index = build_index(context, build, build_table, resources, params, skip_dense);
    if (probe_rows) {
        // The build passed uniqueness, so exactly one output slot per probe.
        const auto probe_table = make_table(context, arrays_of(*probe.chunks), probe.offsets->data(), width, resources);
        params.probe_chunks = probe_table.count;
        result.values = allocate(context, probe_rows * sizeof(int64_t), Fill::device_unfilled);
        auto null_count = scratch(context, sizeof(uint32_t), Fill::device_zero);
        Table payload_table;
        if (payload) {
            payload_table = make_table(context, arrays_of(*payload->chunks), payload->offsets->data(), 8, resources);
            params.payload_chunks = payload_table.count;
            // The probe writes values and packed validity together. Only
            // publish the bitmap if the reduction found a missing value.
            result.validity = allocate(context, cpu::bitmap_bytes(probe_rows), Fill::device_unfilled);
        }
        {
            Batch batch(context);
            batch.use(resources);
            const auto probe_entries = bind_new(probe_table.entries, context);
            const auto build_entries = bind_new(build_table.entries, context);
            const auto lookup = bind_new(index, context);
            const auto output = bind_new(result.values, context);
            const auto count = bind_new(null_count, context);
            if (payload)
                batch.dispatch("ma_lookup_gather_i64", params,
                               {probe_entries, build_entries, lookup, bind_new(payload_table.entries, context),
                                output, bind_new(result.validity, context), count}, groups(probe_rows, MA_GPU_THREADS));
            else
                batch.dispatch("ma_lookup_probe", params, {probe_entries, build_entries, lookup, output, count},
                               groups(probe_rows, MA_GPU_THREADS));
            batch.commit_and_wait();
        }
        result.nulls = word(null_count, context);
    }
    index.reset();
    if (payload && !result.nulls) result.validity.reset();
    if (!payload && result.nulls && need_validity) {
        const auto bytes = cpu::bitmap_bytes(probe_rows);
        result.validity = allocate(context, bytes, Fill::device_unfilled);
        Batch batch(context);
        batch.dispatch("ma_lookup_validity", params, {bind_new(result.values, context), bind_new(result.validity, context)},
                       groups(bytes, MA_GPU_THREADS));
        batch.commit_async({result.validity.get()});
    }
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

ChunkedPtr wrap_i64_chunked(ma_context* context, uint64_t rows, uint64_t nulls, BufferPtr validity, BufferPtr values) {
    Schema type;
    type.format = "l";
    type.layout = {LayoutKind::Fixed, sizeof(int64_t)};
    auto sc = result_schema(type, ARROW_FLAG_NULLABLE);
    auto arr = result_array(context, sc, rows, nulls, std::move(validity), std::move(values));
    return make_chunked(context, std::move(sc), {std::move(arr)});
}
} // namespace

LookupBuffers left_lookup_i64(ma_context* context, const ChunkedView& probe, const ChunkedView& build,
                              const ChunkedView* payload, bool match_nulls) {
    return left_lookup(context, probe, build, payload, 8, build.offsets->back(), match_nulls, true);
}

LookupBuffers left_lookup_i64(ma_context* context, const ChunkedView& probe, const ChunkedView& build,
                              const ChunkedView* payload, bool match_nulls, bool need_validity,
                              uint64_t dense_slots_override) {
    const uint64_t slots = dense_slots_override ? dense_slots_override : static_cast<uint64_t>(build.offsets->back());
    return left_lookup(context, probe, build, payload, 8, slots, match_nulls, need_validity);
}

LookupBuffers left_lookup_i64_skip_dense(ma_context* context, const ChunkedView& probe, const ChunkedView& build,
                                         const ChunkedView* payload, bool match_nulls, bool need_validity) {
    return left_lookup(context, probe, build, payload, 8, 0, match_nulls, need_validity, true);
}

LookupBuffers left_lookup_i32(ma_context* context, const ChunkedView& probe, const ChunkedView& build,
                              uint32_t cardinality, bool match_nulls) {
    return left_lookup(context, probe, build, nullptr, 4, cardinality, match_nulls, true, cardinality == 0);
}

LookupBuffers left_lookup_i32(ma_context* context, const ChunkedView& probe, const ChunkedView& build,
                              uint32_t cardinality, bool match_nulls, bool need_validity) {
    return left_lookup(context, probe, build, nullptr, 4, cardinality, match_nulls, need_validity, cardinality == 0);
}

void left_lookup_gather_multi(ma_context* context, const ChunkedView& probe, const ChunkedView& build,
                              uint32_t key_width, uint64_t dense_slots,
                              const std::vector<ChunkedView>& payloads,
                              const std::vector<uint32_t>& fill_modes,
                              bool match_nulls, bool count_unmatched,
                              std::vector<BufferPtr>& out_values,
                              std::vector<BufferPtr>& out_validity,
                              std::vector<uint64_t>& out_nulls,
                              std::vector<uint8_t>& out_widened,
                              uint64_t& out_unmatched) {
    const uint64_t probe_rows = probe.offsets->back(), build_rows = build.offsets->back();
    const size_t ncols = payloads.size();
    require_gpu(context, std::max(probe_rows, build_rows));
    out_values.clear();
    out_values.resize(ncols);
    out_validity.clear();
    out_validity.resize(ncols);
    out_nulls.assign(ncols, 0);
    out_widened.assign(ncols, 0);
    out_unmatched = 0;

    std::vector<MTL::Buffer*> resources;
    const auto build_table = make_table(context, arrays_of(*build.chunks), build.offsets->data(), key_width, resources);
    MALeftLookupParams lookup{probe_rows, build_rows, dense_slots, 0, build_table.count, 0,
                              MA_LOOKUP_INDEX_DENSE, 0, key_width, match_nulls ? 1u : 0u, count_nulls(build)};
    const bool skip_dense = (key_width == 4 && dense_slots == 0);
    auto index = build_index(context, build, build_table, resources, lookup, skip_dense);
    if (!probe_rows || ncols == 0) {
        record_gpu(context, 1, 0, 0, 0);
        return;
    }

    const auto probe_table = make_table(context, arrays_of(*probe.chunks), probe.offsets->data(), key_width, resources);
    lookup.probe_chunks = probe_table.count;

    const uint64_t val_bitmap_bytes = cpu::bitmap_bytes(probe_rows);
    uint64_t capacity = 0;
    std::vector<uint64_t> byte_sizes(ncols);
    bool any_validity = false;
    bool any_widen = false;
    for (size_t i = 0; i < ncols; ++i) {
        const uint32_t fm = fill_modes[i];
        const bool widen = (fm == MA_LOOKUP_FILL_SINT_F64 || fm == MA_LOOKUP_FILL_UINT_F64);
        const uint64_t out_w = widen ? sizeof(double) : payloads[i].schema->layout.byte_width;
        const uint64_t b = cpu::multiply(probe_rows, out_w, "left lookup gather size overflow");
        byte_sizes[i] = b;
        capacity = cpu::add(capacity, padded_capacity(b, context), "left lookup gather capacity overflow");
        if (fm == MA_LOOKUP_FILL_ARROW) {
            any_validity = true;
            capacity = cpu::add(capacity, padded_capacity(val_bitmap_bytes, context),
                                "left lookup validity capacity overflow");
        }
        if (widen) any_widen = true;
    }
    auto reservation = reserve(context, capacity);

    std::vector<Table> pay_tables;
    pay_tables.reserve(ncols);
    std::vector<MALookupGatherColumn> descriptors;
    descriptors.reserve(ncols);
    std::vector<MTL::Buffer*> written;
    std::vector<const ma_buffer*> async_outs;
    for (size_t i = 0; i < ncols; ++i) {
        const uint32_t fm = fill_modes[i];
        const uint64_t src_w = payloads[i].schema->layout.byte_width;
        pay_tables.push_back(make_table(context, arrays_of(*payloads[i].chunks), payloads[i].offsets->data(), src_w, resources));
        const auto& tbl = pay_tables.back();
        resources.push_back(resource(tbl.entries.get(), context));
        out_values[i] = allocate_reserved(context, reservation, byte_sizes[i], Fill::device_unfilled);
        written.push_back(resource(out_values[i].get(), context));
        async_outs.push_back(out_values[i].get());
        uint64_t vaddr = 0;
        if (fm == MA_LOOKUP_FILL_ARROW) {
            out_validity[i] = allocate_reserved(context, reservation, val_bitmap_bytes, Fill::device_unfilled);
            written.push_back(resource(out_validity[i].get(), context));
            async_outs.push_back(out_validity[i].get());
            vaddr = address(out_validity[i].get(), context);
        }
        descriptors.push_back({address(tbl.entries.get(), context),
                               address(out_values[i].get(), context),
                               vaddr, tbl.count, static_cast<uint32_t>(src_w),
                               fm, fm == MA_LOOKUP_FILL_ARROW ? 1u : 0u});
    }
    auto columns_buf = allocate_scratch(context, descriptors.size() * sizeof(MALookupGatherColumn), Fill::unfilled);
    std::memcpy(mutable_data(columns_buf.get()), descriptors.data(), descriptors.size() * sizeof(MALookupGatherColumn));

    const bool need_counts = any_validity || any_widen || count_unmatched;
    auto nulls_buf = scratch(context, (ncols + 1) * sizeof(uint32_t), Fill::device_zero);
    const MALookupGatherParams params{lookup, static_cast<uint32_t>(ncols), count_unmatched ? 1u : 0u};
    {
        Batch batch(context);
        batch.use(resources);
        batch.use(written, MTL::ResourceUsageWrite);
        batch.dispatch("ma_lookup_gather_multi", params,
                       {bind_new(probe_table.entries, context), bind_new(build_table.entries, context),
                        bind_new(index, context), bind_new(columns_buf, context), bind_new(nulls_buf, context)},
                       groups(probe_rows, MA_GPU_THREADS));
        if (need_counts) {
            batch.commit_and_wait();
        } else {
            batch.commit_async(async_outs);
        }
    }
    index.reset();

    if (need_counts) {
        const auto* cnts = reinterpret_cast<const uint32_t*>(read(nulls_buf.get(), context).data);
        if (count_unmatched) out_unmatched = cnts[ncols];
        std::vector<size_t> to_narrow;
        for (size_t i = 0; i < ncols; ++i) {
            out_nulls[i] = cnts[i];
            const uint32_t fm = fill_modes[i];
            if (fm == MA_LOOKUP_FILL_ARROW && cnts[i] == 0) {
                out_validity[i].reset();
            } else if (fm == MA_LOOKUP_FILL_SINT_F64 || fm == MA_LOOKUP_FILL_UINT_F64) {
                if (cnts[i] > 0) {
                    out_widened[i] = 1;
                } else {
                    to_narrow.push_back(i);
                }
            }
        }
        // Rare 100%-matched integer right payload in pandas writable LEFT join:
        // narrow exact binary64 back to native 1/2/4-byte integer sequentially.
        if (!to_narrow.empty()) {
            uint64_t ncap = 0;
            std::vector<uint64_t> nbytes(to_narrow.size());
            for (size_t k = 0; k < to_narrow.size(); ++k) {
                const uint64_t w = payloads[to_narrow[k]].schema->layout.byte_width;
                nbytes[k] = cpu::multiply(probe_rows, w, "left lookup narrow size overflow");
                ncap = cpu::add(ncap, padded_capacity(nbytes[k], context), "left lookup narrow capacity overflow");
            }
            auto nres = reserve(context, ncap);
            std::vector<BufferPtr> narrowed(to_narrow.size());
            std::vector<const ma_buffer*> narrow_async;
            narrow_async.reserve(to_narrow.size());
            Batch batch(context);
            for (size_t k = 0; k < to_narrow.size(); ++k) {
                const size_t col = to_narrow[k];
                const uint32_t w = static_cast<uint32_t>(payloads[col].schema->layout.byte_width);
                narrowed[k] = allocate_reserved(context, nres, nbytes[k], Fill::device_unfilled);
                narrow_async.push_back(narrowed[k].get());
                const MANarrowParams np{probe_rows, w, 0u};
                batch.dispatch("ma_narrow_f64_to_int", np,
                               {bind_new(out_values[col], context), bind_new(narrowed[k], context)},
                               groups(probe_rows, MA_GPU_THREADS));
            }
            batch.commit_async(narrow_async);
            for (size_t k = 0; k < to_narrow.size(); ++k) {
                out_values[to_narrow[k]] = std::move(narrowed[k]);
            }
        }
    }
    record_gpu(context, 1, 0, 0, 0);
}

namespace {
uint64_t gpu_gather_cap_bytes() {
    static const uint64_t cap = []() -> uint64_t {
        const auto& dev = shared_device();
        if (dev && dev->device && dev->device->supportsFamily(MTL::GPUFamilyApple9)) {
            return uint64_t{12} << 20;
        }
        return uint64_t{2} << 20;
    }();
    return cap;
}

InnerGatherBuffers inner_gather_impl(ma_context* context, const ChunkedView& probe, const ChunkedView& build,
                                     uint32_t key_width, uint64_t dense_slots,
                                     const std::vector<ChunkedView>& payloads,
                                     const uint32_t* sides, bool match_nulls, bool invert_match = false) {
    const uint64_t probe_rows = probe.offsets->back(), build_rows = build.offsets->back();
    require_gpu(context, std::max(probe_rows, build_rows));
    const bool any_right = !payloads.empty() &&
        std::any_of(sides, sides + payloads.size(), [](uint32_t s) { return s != 0u; });
    if (invert_match && any_right)
        throw Error(MA_EINVAL, "anti gather cannot project right-side payloads");
    if (invert_match && probe_rows && !build_rows)
        throw Error(MA_EINVAL, "anti gather requires non-empty build side");
    InnerGatherBuffers result;
    result.values.resize(payloads.size());
    std::vector<MTL::Buffer*> resources;
    const auto build_table = make_table(context, arrays_of(*build.chunks), build.offsets->data(), key_width, resources);
    MALeftLookupParams params{probe_rows, build_rows, dense_slots, 0, build_table.count, 0,
                              MA_LOOKUP_INDEX_DENSE, 0, key_width, match_nulls ? 1u : 0u, count_nulls(build)};
    // The complete RHS is validated before any output allocation, even when
    // the probe is empty. Sparse i32 (dense_slots == 0) builds Slot A32 directly.
    const bool skip_dense = (key_width == 4 && dense_slots == 0);
    auto index = build_index(context, build, build_table, resources, params, skip_dense);
    if (!probe_rows || !build_rows) {
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    const auto probe_table = make_table(context, arrays_of(*probe.chunks), probe.offsets->data(), key_width, resources);
    params.probe_chunks = probe_table.count;
    const uint64_t words = groups(probe_rows, 32);
    auto selected = scratch(context, words * sizeof(uint32_t), Fill::scratch_uninitialized);
    auto offsets = scratch(context, (words + 1) * sizeof(uint32_t), Fill::scratch_uninitialized);

    // Save sequential u32 matched_row[P] when the dense/hash index exceeds the GPU
    // family gather cache cap (12 MiB on Apple9+, 2 MiB on Apple7/8) or when probing
    // a sorted index (avoids 2nd O(log B) search). SEMI/ANTI have zero right payloads.
    BufferPtr matched_rows;
    uint64_t index_bytes = 0;
    if (params.index_mode == MA_LOOKUP_INDEX_DENSE) {
        index_bytes = params.dense_slots * sizeof(uint32_t);
    } else if (params.index_mode == MA_LOOKUP_INDEX_HASH32) {
        index_bytes = params.dense_slots * sizeof(MAUniqueHashSlot32);
    } else if (params.index_mode == MA_LOOKUP_INDEX_HASH64) {
        index_bytes = params.dense_slots * sizeof(MAUniqueHashSlot64);
    }
    const bool want_save = any_right &&
        (params.index_mode == MA_LOOKUP_INDEX_SORTED || index_bytes > gpu_gather_cap_bytes());
    if (want_save) {
        try {
            matched_rows = scratch(context, cpu::multiply(probe_rows, sizeof(uint32_t), "inner gather match size overflow"),
                                   Fill::scratch_uninitialized);
        } catch (const Error& error) {
            if (error.status != MA_EOOM) throw;
        }
    }
    {
        auto counts = scratch(context, words * sizeof(uint32_t), Fill::scratch_uninitialized);
        auto flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
        const auto scan = prepare_scan_u32(context, words, true);
        Batch batch(context);
        batch.use(resources);
        if (matched_rows) {
            batch.dispatch("ma_inner_gather_count_save", params,
                           {bind_new(probe_table.entries, context), bind_new(build_table.entries, context),
                            bind_new(index, context), bind_new(selected, context), bind_new(counts, context),
                            bind_new(matched_rows, context)},
                           groups(probe_rows, MA_GPU_THREADS));
        } else {
            batch.dispatch(invert_match ? "ma_inner_gather_count_anti" : "ma_inner_gather_count", params,
                           {bind_new(probe_table.entries, context), bind_new(build_table.entries, context),
                            bind_new(index, context), bind_new(selected, context), bind_new(counts, context)},
                           groups(probe_rows, MA_GPU_THREADS));
        }
        encode_scan_u32(batch, context, scan, bind_new(counts, context), bind_new(offsets, context),
                        bind_new(flags, context));
        batch.commit_and_wait();
        if (word(flags, context)) throw Error(MA_EBACKEND, "fused inner gather scan overflow");
        result.rows = word(offsets, context, words);
        if (result.rows > probe_rows) throw Error(MA_EBACKEND, "fused inner gather selected count exceeds probe rows");
    }
    if (matched_rows || !any_right) index.reset();
    if (!result.rows || payloads.empty()) {
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }

    // Reserve all result storage together. Inputs, descriptors and the dense
    // index (when not superseded by matched_rows) remain owned until completion.
    uint64_t capacity = 0;
    std::vector<uint64_t> sizes;
    for (const auto& payload : payloads) {
        const auto bytes = cpu::multiply(result.rows, payload.schema->layout.byte_width, "inner gather size overflow");
        sizes.push_back(bytes);
        capacity = cpu::add(capacity, padded_capacity(bytes, context), "inner gather capacity overflow");
    }
    auto reservation = reserve(context, capacity);
    std::vector<Table> tables;
    std::vector<MAInnerGatherColumn> descriptors;
    std::vector<MTL::Buffer*> written;
    std::vector<const ma_buffer*> async_outputs;
    async_outputs.reserve(payloads.size());
    for (size_t column = 0; column < payloads.size(); ++column) {
        const auto& payload = payloads[column];
        const auto width = payload.schema->layout.byte_width;
        tables.push_back(make_table(context, arrays_of(*payload.chunks), payload.offsets->data(), width, resources));
        const auto& table = tables.back();
        resources.push_back(resource(table.entries.get(), context));
        result.values[column] = allocate_reserved(context, reservation, sizes[column], Fill::device_unfilled);
        written.push_back(resource(result.values[column].get(), context));
        async_outputs.push_back(result.values[column].get());
        descriptors.push_back({address(table.entries.get(), context), address(result.values[column].get(), context),
                               table.count, static_cast<uint32_t>(width), sides[column], 0});
    }
    auto columns = allocate_scratch(context, descriptors.size() * sizeof(MAInnerGatherColumn), Fill::unfilled);

    BufferPtr packed;
    uint32_t packed_stride = 0;
    std::vector<size_t> right_columns;
    for (size_t column = 0; column < payloads.size(); ++column)
        if (sides[column]) right_columns.push_back(column);
    if (build_rows >= (uint64_t{1} << 20) && result.rows >= (build_rows + 1) / 2 && right_columns.size() >= 3) {
        std::stable_sort(right_columns.begin(), right_columns.end(), [&](size_t a, size_t b) {
            return descriptors[a].width > descriptors[b].width;
        });
        auto packed_descriptors = descriptors;
        uint32_t bytes = 0;
        for (const auto column : right_columns) {
            packed_descriptors[column].packed_offset = bytes;
            bytes += descriptors[column].width;
        }
        const uint32_t stride = (bytes + 7u) & ~7u;
        try {
            packed = scratch(context, cpu::multiply(build_rows, stride, "inner gather record size overflow"),
                             Fill::device_unfilled);
        } catch (const Error& error) {
            if (error.status != MA_EOOM) throw;
        }
        if (packed) {
            descriptors = std::move(packed_descriptors);
            packed_stride = stride;
        }
    }
    std::memcpy(mutable_data(columns.get()), descriptors.data(), descriptors.size() * sizeof(MAInnerGatherColumn));
    {
        Batch batch(context);
        batch.use(resources);
        batch.use(written, MTL::ResourceUsageWrite);
        const MAInnerGatherParams gather{params, static_cast<uint32_t>(payloads.size()), packed_stride,
                                         packed ? address(packed.get(), context) : 0};
        if (packed) {
            batch.use({resource(packed.get(), context)}, MTL::ResourceUsageRead | MTL::ResourceUsageWrite);
            batch.dispatch("ma_inner_gather_pack", gather,
                           {bind_new(columns, context), bind_new(packed, context)}, groups(build_rows, MA_GPU_THREADS));
        }
        if (matched_rows) {
            batch.dispatch("ma_inner_gather_payloads_saved", gather,
                           {bind_new(matched_rows, context), bind_new(selected, context), bind_new(offsets, context),
                            bind_new(columns, context)}, groups(probe_rows, MA_GPU_THREADS));
        } else {
            batch.dispatch("ma_inner_gather_payloads", gather,
                           {bind_new(probe_table.entries, context), bind_new(build_table.entries, context),
                            bind_new(index ? index : selected, context), bind_new(selected, context),
                            bind_new(offsets, context), bind_new(columns, context)},
                           groups(probe_rows, MA_GPU_THREADS));
        }
        batch.commit_async(async_outputs);
    }
    record_gpu(context, 1, 0, 0, 0);
    return result;
}
} // namespace

InnerGatherBuffers inner_gather_i32(ma_context* context, const ChunkedView& probe, const ChunkedView& build,
                                    uint32_t cardinality, const std::vector<ChunkedView>& payloads,
                                    const uint32_t* sides, bool match_nulls) {
    return inner_gather_impl(context, probe, build, 4, cardinality, payloads, sides, match_nulls, false);
}

InnerGatherBuffers anti_gather_i32(ma_context* context, const ChunkedView& probe, const ChunkedView& build,
                                   uint32_t cardinality, const std::vector<ChunkedView>& payloads,
                                   const uint32_t* sides, bool match_nulls) {
    return inner_gather_impl(context, probe, build, 4, cardinality, payloads, sides, match_nulls, true);
}

InnerGatherBuffers inner_gather_i64(ma_context* context, const ChunkedView& probe, const ChunkedView& build,
                                    const std::vector<ChunkedView>& payloads,
                                    const uint32_t* sides, bool match_nulls, bool invert_match) {
    return inner_gather_impl(context, probe, build, 8, build.offsets->back(), payloads, sides, match_nulls,
                             invert_match);
}

BufferPtr iota_i64(ma_context* context, uint64_t rows) {
    require_gpu(context, rows);
    if (!rows) {
        record_gpu(context, 1, 0, 0, 0);
        return nullptr;
    }
    auto out = allocate(context, cpu::multiply(rows, sizeof(int64_t), "join indexer size overflow"),
                        Fill::device_unfilled);
    const MALookupCompactParams params{rows, 0, 0};
    Batch batch(context);
    batch.dispatch("ma_join_iota_i64", params, {bind_new(out, context)}, groups(rows, MA_GPU_THREADS));
    batch.commit_async({out.get()});
    record_gpu(context, 1, 0, 0, 0);
    return out;
}

CompactIndexersBuffers compact_unique_lookup(ma_context* context, const ma_buffer* positions,
                                             uint64_t probe_rows, uint64_t out_rows,
                                             bool want_match, bool write_right) {
    require_gpu(context, std::max(probe_rows, out_rows));
    CompactIndexersBuffers result;
    if (!out_rows || !probe_rows) {
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    const uint64_t words = groups(probe_rows, 32);
    auto selected = scratch(context, words * sizeof(uint32_t), Fill::scratch_uninitialized);
    auto counts = scratch(context, words * sizeof(uint32_t), Fill::scratch_uninitialized);
    auto offsets = scratch(context, (words + 1) * sizeof(uint32_t), Fill::scratch_uninitialized);
    auto flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
    const auto scan = prepare_scan_u32(context, words, true);

    const uint64_t idx_bytes = cpu::multiply(out_rows, sizeof(int64_t), "join indexer size overflow");
    uint64_t cap = padded_capacity(idx_bytes, context);
    if (write_right) cap = cpu::add(cap, cap, "join indexer capacity overflow");
    auto res = reserve(context, cap);
    result.left_indices = allocate_reserved(context, res, idx_bytes, Fill::device_unfilled);
    if (write_right) result.right_indices = allocate_reserved(context, res, idx_bytes, Fill::device_unfilled);

    const MALookupCompactParams params{probe_rows, want_match ? 1u : 0u, write_right ? 1u : 0u};
    std::vector<const ma_buffer*> async_outs{result.left_indices.get()};
    if (result.right_indices) async_outs.push_back(result.right_indices.get());
    {
        Batch batch(context);
        batch.dispatch("ma_lookup_compact_count", params,
                       {bind_new(positions, context), bind_new(selected, context), bind_new(counts, context)},
                       groups(probe_rows, MA_GPU_THREADS));
        encode_scan_u32(batch, context, scan, bind_new(counts, context), bind_new(offsets, context),
                        bind_new(flags, context));
        batch.dispatch("ma_lookup_compact_scatter", params,
                       {bind_new(positions, context), bind_new(selected, context), bind_new(offsets, context),
                        bind_new(result.left_indices, context),
                        bind_new(write_right ? result.right_indices : result.left_indices, context)},
                       groups(probe_rows, MA_GPU_THREADS));
        batch.commit_async(async_outs);
    }
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

namespace {
MultimapJoinBuffers empty_build_multimap(ma_context* context, uint64_t probe_rows, uint32_t kind,
                                         uint64_t max_output_rows) {
    MultimapJoinBuffers result;
    if (kind == MA_JOIN_INNER || kind == MA_JOIN_SEMI) {
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    if (max_output_rows > 0 && probe_rows > max_output_rows)
        throw Error(MA_EOVERFLOW, "join output exceeds max_output_rows");
    if (kind == MA_JOIN_ANTI) {
        result.rows = probe_rows;
        result.left_indices = iota_i64(context, probe_rows);
        return result;
    }
    result.rows = probe_rows;
    result.right_nulls = probe_rows;
    const uint64_t idx_bytes = cpu::multiply(probe_rows, sizeof(int64_t), "join indexer size overflow");
    const uint64_t val_bytes = cpu::bitmap_bytes(probe_rows);
    uint64_t cap = cpu::multiply(padded_capacity(idx_bytes, context), 2, "join indexer capacity overflow");
    cap = cpu::add(cap, padded_capacity(val_bytes, context), "join indexer capacity overflow");
    auto res = reserve(context, cap);
    result.left_indices = allocate_reserved(context, res, idx_bytes, Fill::device_unfilled);
    result.right_indices = allocate_reserved(context, res, idx_bytes, Fill::device_unfilled);
    result.right_validity = allocate_reserved(context, res, val_bytes, Fill::device_zero);
    {
        Batch batch(context);
        batch.fill(result.right_indices.get(), 0, idx_bytes, 0xff);
        batch.dispatch("ma_join_iota_i64", MALookupCompactParams{probe_rows, 0, 0},
                       {bind_new(result.left_indices, context)}, groups(probe_rows, MA_GPU_THREADS));
        batch.commit_async({result.left_indices.get(), result.right_indices.get(), result.right_validity.get()});
    }
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

MultimapJoinBuffers finish_multimap_csr(ma_context* context, MAMultimapParams params, uint32_t kind,
                                        uint64_t max_output_rows, bool is_slot128,
                                        BufferPtr& table, BufferPtr& build_slot, BufferPtr& match_slot,
                                        BufferPtr& emit_counts, BufferPtr& out_offsets,
                                        BufferPtr& unmatched_buf, BufferPtr& max_count_buf,
                                        BufferPtr& scan_flags) {
    const uint64_t probe_rows = params.probe_rows;
    const uint64_t build_rows = params.build_rows;
    const uint64_t slots = params.slots;
    if (word(scan_flags, context) & MA_GPU_ERROR_OVERFLOW) {
        if (max_output_rows > 0 && max_output_rows <= UINT32_MAX)
            throw Error(MA_EOVERFLOW, "join output exceeds max_output_rows");
        const auto* ec = reinterpret_cast<const uint32_t*>(read(emit_counts.get(), context).data);
        unsigned __int128 exact = 0;
        for (uint64_t r = 0; r < probe_rows; ++r) exact += ec[r];
        if (exact > static_cast<unsigned __int128>(std::numeric_limits<int64_t>::max()))
            throw Error(MA_EOVERFLOW, "join output exceeds INT64_MAX rows");
        if (max_output_rows > 0 && exact > max_output_rows)
            throw Error(MA_EOVERFLOW, "join output exceeds max_output_rows");
        throw Error(MA_ENOTSUP, "GPU join supports fewer than 2^32 output rows");
    }
    const uint64_t out_rows = word(out_offsets, context, probe_rows);
    if (max_output_rows > 0 && out_rows > max_output_rows)
        throw Error(MA_EOVERFLOW, "join output exceeds max_output_rows");
    const uint64_t unmatched_left = (kind == MA_JOIN_LEFT) ? word(unmatched_buf, context) : 0;
    const uint32_t max_bucket = word(max_count_buf, context);

    emit_counts.reset();
    max_count_buf.reset();

    MultimapJoinBuffers result;
    if (!out_rows) {
        return result;
    }

    result.rows = out_rows;
    result.right_nulls = unmatched_left;
    const uint64_t idx_bytes = cpu::multiply(out_rows, sizeof(int64_t), "join indexer size overflow");
    const bool write_val = (kind == MA_JOIN_LEFT && unmatched_left > 0);
    const uint64_t val_bytes = write_val ? cpu::bitmap_bytes(out_rows) : 0;
    uint64_t cap = cpu::multiply(padded_capacity(idx_bytes, context), 2, "join indexer capacity overflow");
    if (write_val) cap = cpu::add(cap, padded_capacity(val_bytes, context), "join indexer capacity overflow");

    params.out_rows = out_rows;
    params.write_validity = write_val ? 1u : 0u;

    auto allocate_outputs = [&](Reservation& res) {
        result.left_indices = allocate_reserved(context, res, idx_bytes, Fill::device_unfilled);
        result.right_indices = allocate_reserved(context, res, idx_bytes, Fill::device_unfilled);
        if (write_val) result.right_validity = allocate_reserved(context, res, val_bytes, Fill::device_unfilled);
        std::vector<const ma_buffer*> async_outs{result.left_indices.get(), result.right_indices.get()};
        if (result.right_validity) async_outs.push_back(result.right_validity.get());
        return async_outs;
    };

    const bool all_unmatched = (kind == MA_JOIN_LEFT && unmatched_left == out_rows);
    if (all_unmatched || max_bucket <= 1u) {
        build_slot.reset();
        if (all_unmatched || slots < 0x80000000ull) table.reset();
        auto res = reserve(context, cap);
        auto async_outs = allocate_outputs(res);
        params.unique_buckets = 1u;
        Batch batch(context);
        batch.dispatch("ma_join_multimap_expand", params,
                       {bind_new(out_offsets, context),
                        bind_new(match_slot, context),
                        bind_new(table ? table : unmatched_buf, context),
                        bind_new(result.left_indices, context),
                        bind_new(result.right_indices, context),
                        bind_new(write_val ? result.right_validity : result.left_indices, context),
                        bind_new(unmatched_buf, context)},
                       groups(out_rows, MA_GPU_THREADS));
        batch.commit_async(async_outs);
        return result;
    }

    const char* widen_kernel = is_slot128 ? "ma_join_mk_widen_counts_128" : "ma_join_multimap_widen_counts";
    const char* sort_kernel = is_slot128 ? "ma_join_mk_sort_buckets_128" : "ma_join_multimap_sort_buckets";

    auto counts_u32 = scratch(context, (slots + 1) * sizeof(uint32_t), Fill::scratch_uninitialized);
    auto bucket_offsets = scratch(context, (slots + 2) * sizeof(uint32_t), Fill::scratch_uninitialized);
    auto bucket_scan = prepare_scan_u32(context, slots + 1, true);
    BufferPtr sorted_build_rows;

    if (max_bucket <= 1024u) {
        // Tier 2 (2..1024): 1-pass atomic cursor scatter + per-bucket ascending sort (skew-safe, exact stability).
        auto cursors = scratch(context, (slots + 1) * sizeof(uint32_t), Fill::device_zero);
        sorted_build_rows = scratch(context, build_rows * sizeof(uint32_t), Fill::scratch_uninitialized);

        std::optional<Reservation> fused_res;
        try {
            fused_res.emplace(reserve(context, cap));
        } catch (const Error& err) {
            if (err.status != MA_EOOM) throw;
        }
        if (fused_res) {
            auto async_outs = allocate_outputs(*fused_res);
            params.unique_buckets = 0u;
            Batch batch(context);
            batch.dispatch(widen_kernel, params,
                           {bind_new(table, context), bind_new(counts_u32, context)},
                           groups(slots + 1, MA_GPU_THREADS));
            encode_scan_u32(batch, context, bucket_scan, bind_new(counts_u32, context),
                            bind_new(bucket_offsets, context), bind_new(scan_flags, context));
            batch.dispatch("ma_join_multimap_scatter_csr", params,
                           {bind_new(build_slot, context), bind_new(bucket_offsets, context),
                            bind_new(cursors, context), bind_new(sorted_build_rows, context)},
                           groups(build_rows, MA_GPU_THREADS));
            batch.dispatch(sort_kernel, params,
                           {bind_new(table, context), bind_new(bucket_offsets, context),
                            bind_new(sorted_build_rows, context)},
                           groups(slots + 1, MA_GPU_THREADS));
            batch.dispatch("ma_join_multimap_expand", params,
                           {bind_new(out_offsets, context),
                            bind_new(match_slot, context),
                            bind_new(sorted_build_rows, context),
                            bind_new(result.left_indices, context),
                            bind_new(result.right_indices, context),
                            bind_new(write_val ? result.right_validity : result.left_indices, context),
                            bind_new(bucket_offsets, context)},
                           groups(out_rows, MA_GPU_THREADS));
            batch.commit_async(async_outs);
            return result;
        }
        // Tight-budget path: finish CSR build and release scratch before reserving outputs.
        {
            Batch batch(context);
            batch.dispatch(widen_kernel, params,
                           {bind_new(table, context), bind_new(counts_u32, context)},
                           groups(slots + 1, MA_GPU_THREADS));
            encode_scan_u32(batch, context, bucket_scan, bind_new(counts_u32, context),
                            bind_new(bucket_offsets, context), bind_new(scan_flags, context));
            batch.dispatch("ma_join_multimap_scatter_csr", params,
                           {bind_new(build_slot, context), bind_new(bucket_offsets, context),
                            bind_new(cursors, context), bind_new(sorted_build_rows, context)},
                           groups(build_rows, MA_GPU_THREADS));
            batch.dispatch(sort_kernel, params,
                           {bind_new(table, context), bind_new(bucket_offsets, context),
                            bind_new(sorted_build_rows, context)},
                           groups(slots + 1, MA_GPU_THREADS));
            batch.commit_and_wait();
        }
        table.reset();
        counts_u32.reset();
        cursors.reset();
        build_slot.reset();
    } else {
        // Tier 3 (> 1024): extreme skew fallback to existing stable radix_order.
        {
            Batch batch(context);
            batch.dispatch(widen_kernel, params,
                           {bind_new(table, context), bind_new(counts_u32, context)},
                           groups(slots + 1, MA_GPU_THREADS));
            encode_scan_u32(batch, context, bucket_scan, bind_new(counts_u32, context),
                            bind_new(bucket_offsets, context), bind_new(scan_flags, context));
            batch.commit_and_wait();
        }
        table.reset();
        counts_u32.reset();
        const uint32_t key_bits = std::max<uint32_t>(1, static_cast<uint32_t>(std::bit_width(slots + 1)));
        sorted_build_rows = radix_order(context, bind_new(build_slot, context), 0, 4, key_bits, 0, 4, build_rows);
        build_slot.reset();
    }

    auto res = reserve(context, cap);
    auto async_outs = allocate_outputs(res);
    params.unique_buckets = 0u;
    {
        Batch batch(context);
        batch.dispatch("ma_join_multimap_expand", params,
                       {bind_new(out_offsets, context),
                        bind_new(match_slot, context),
                        bind_new(sorted_build_rows, context),
                        bind_new(result.left_indices, context),
                        bind_new(result.right_indices, context),
                        bind_new(write_val ? result.right_validity : result.left_indices, context),
                        bind_new(bucket_offsets, context)},
                       groups(out_rows, MA_GPU_THREADS));
        batch.commit_async(async_outs);
    }
    return result;
}

struct PreparedMkFields {
    std::vector<Table> tables;
    BufferPtr buf;
};

PreparedMkFields make_mk_fields(ma_context* context, const std::vector<ChunkedView>& cols,
                                std::vector<MTL::Buffer*>& resources) {
    PreparedMkFields out;
    out.tables.reserve(cols.size());
    std::vector<MAJoinKeyField> descriptors;
    descriptors.reserve(cols.size());
    for (const auto& col : cols) {
        const Schema& sc = *col.schema;
        if (sc.layout.kind == LayoutKind::Null) {
            descriptors.push_back({0, 0, 0, MA_JOIN_KEY_NULL, 0, 0, 0, 0, 0});
            continue;
        }
        const auto spec = identity_spec_of(sc);
        const uint32_t transform = spec.transform == Transform::Signed  ? MA_JOIN_KEY_SIGNED
                                 : spec.transform == Transform::Float   ? MA_JOIN_KEY_FLOAT
                                 : spec.transform == Transform::Boolean ? MA_JOIN_KEY_BOOLEAN
                                                                        : MA_JOIN_KEY_UNSIGNED;
        const uint64_t width = spec.transform == Transform::Boolean ? 1 : spec.width;
        out.tables.push_back(make_table(context, arrays_of(*col.chunks), col.offsets->data(),
                                        std::min<uint64_t>(width, 8), resources));
        const auto& tbl = out.tables.back();
        resources.push_back(resource(tbl.entries.get(), context));
        descriptors.push_back({address(tbl.entries.get(), context), tbl.count,
                               static_cast<uint32_t>(width), transform, 0, 0, 0, 0, 0});
    }
    out.buf = allocate_scratch(context, descriptors.size() * sizeof(MAJoinKeyField), Fill::unfilled);
    std::memcpy(mutable_data(out.buf.get()), descriptors.data(), descriptors.size() * sizeof(MAJoinKeyField));
    return out;
}

bool can_use_slot_c(const std::vector<ChunkedView>& cols) {
    auto col_le8_ok = [](const Schema& sc) {
        if (sc.layout.kind == LayoutKind::Null || sc.layout.kind == LayoutKind::Boolean) return true;
        if (sc.layout.kind != LayoutKind::Fixed) return false;
        const auto spec = identity_spec_of(sc);
        if (spec.kind != Kind::Fixed) return false;
        const uint64_t w = spec.width;
        if (spec.transform == Transform::Float) return w == 4 || w == 8;
        return w == 1 || w == 2 || w == 4 || w == 8;
    };
    if (cols.size() == 1) {
        const Schema& sc = *cols[0].schema;
        if (sc.layout.kind == LayoutKind::Fixed && sc.layout.byte_width == 16) {
            return identity_spec_of(sc).kind == Kind::Fixed;
        }
        return col_le8_ok(sc);
    }
    if (cols.size() == 2) {
        return col_le8_ok(*cols[0].schema) && col_le8_ok(*cols[1].schema);
    }
    return false;
}
} // namespace

MultimapJoinBuffers multimap_join(ma_context* context, const ChunkedView& probe, const ChunkedView& build,
                                  uint32_t width, uint32_t kind, bool match_nulls,
                                  uint64_t max_output_rows) {
    const uint64_t probe_rows = probe.offsets->back(), build_rows = build.offsets->back();
    require_gpu(context, std::max(probe_rows, build_rows));
    if (build_rows > (uint64_t{1} << 30))
        throw Error(MA_ENOTSUP, "GPU multimap join supports at most 2^30 build rows");

    std::vector<MTL::Buffer*> resources;
    const auto build_table = make_table(context, arrays_of(*build.chunks), build.offsets->data(), width, resources);
    const auto probe_table = make_table(context, arrays_of(*probe.chunks), probe.offsets->data(), width, resources);

    MultimapJoinBuffers result;
    if (!probe_rows) {
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    if (!build_rows) {
        return empty_build_multimap(context, probe_rows, kind, max_output_rows);
    }

    const bool write_slots = (kind == MA_JOIN_INNER || kind == MA_JOIN_LEFT);
    const uint64_t slots = std::max<uint64_t>(16, std::bit_ceil(build_rows * 2));

    auto table = scratch(context, cpu::multiply(slots + 1, 4 * sizeof(uint32_t), "multimap table size overflow"),
                         Fill::device_zero);
    auto max_count_buf = scratch(context, sizeof(uint32_t), Fill::device_zero);
    auto scan_flags = scratch(context, sizeof(uint32_t), Fill::device_zero);

    MAMultimapParams params{probe_rows, build_rows, 0, slots, probe_table.count, build_table.count,
                            width, kind, match_nulls ? 1u : 0u, write_slots ? 1u : 0u, 0u, 0u};

    // SEMI / ANTI: 32-bit ballot words + native u32 exclusive scan.
    if (!write_slots) {
        const uint64_t words = groups(probe_rows, 32);
        auto selected = scratch(context, words * sizeof(uint32_t), Fill::scratch_uninitialized);
        auto word_counts = scratch(context, words * sizeof(uint32_t), Fill::scratch_uninitialized);
        auto word_offsets = scratch(context, (words + 1) * sizeof(uint32_t), Fill::scratch_uninitialized);
        const auto word_scan = prepare_scan_u32(context, words, true);
        {
            Batch batch(context);
            batch.use(resources);
            batch.dispatch("ma_join_multimap_insert", params,
                           {bind_new(build_table.entries, context), bind_new(table, context),
                            bind_new(max_count_buf, context), bind_new(max_count_buf, context)},
                           groups(build_rows, MA_GPU_THREADS));
            batch.dispatch("ma_join_multimap_probe_semi", params,
                           {bind_new(probe_table.entries, context), bind_new(table, context),
                            bind_new(selected, context), bind_new(word_counts, context)},
                           groups(probe_rows, MA_GPU_THREADS));
            encode_scan_u32(batch, context, word_scan, bind_new(word_counts, context),
                            bind_new(word_offsets, context), bind_new(scan_flags, context));
            batch.commit_and_wait();
        }
        if (word(scan_flags, context) & MA_GPU_ERROR_OVERFLOW)
            throw Error(MA_EOVERFLOW, "join output row count overflow");
        const uint64_t out_rows = word(word_offsets, context, words);
        if (max_output_rows > 0 && out_rows > max_output_rows)
            throw Error(MA_EOVERFLOW, "join output exceeds max_output_rows");
        if (out_rows > UINT32_MAX)
            throw Error(MA_ENOTSUP, "GPU join supports fewer than 2^32 output rows");
        table.reset();
        word_counts.reset();
        max_count_buf.reset();
        if (!out_rows) {
            record_gpu(context, 1, 0, 0, 0);
            return result;
        }
        result.rows = out_rows;
        const uint64_t idx_bytes = cpu::multiply(out_rows, sizeof(int64_t), "join indexer size overflow");
        result.left_indices = allocate(context, idx_bytes, Fill::device_unfilled);
        {
            Batch batch(context);
            batch.dispatch("ma_join_multimap_semi_scatter", params,
                           {bind_new(selected, context), bind_new(word_offsets, context),
                            bind_new(result.left_indices, context)},
                           groups(probe_rows, MA_GPU_THREADS));
            batch.commit_async({result.left_indices.get()});
        }
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }

    auto unmatched_buf = scratch(context, sizeof(uint32_t), Fill::device_zero);
    auto build_slot = scratch(context, build_rows * sizeof(uint32_t), Fill::scratch_uninitialized);
    auto match_slot = scratch(context, probe_rows * sizeof(uint32_t), Fill::scratch_uninitialized);
    auto emit_counts = scratch(context, probe_rows * sizeof(uint32_t), Fill::scratch_uninitialized);
    auto out_offsets = scratch(context, (probe_rows + 1) * sizeof(uint32_t), Fill::scratch_uninitialized);
    const auto out_scan = prepare_scan_u32(context, probe_rows, true);
    {
        Batch batch(context);
        batch.use(resources);
        batch.dispatch("ma_join_multimap_insert", params,
                       {bind_new(build_table.entries, context), bind_new(table, context),
                        bind_new(build_slot, context), bind_new(max_count_buf, context)},
                       groups(build_rows, MA_GPU_THREADS));
        batch.dispatch("ma_join_multimap_probe_count", params,
                       {bind_new(probe_table.entries, context), bind_new(table, context),
                        bind_new(match_slot, context), bind_new(emit_counts, context),
                        bind_new(unmatched_buf, context)},
                       groups(probe_rows, MA_GPU_THREADS));
        encode_scan_u32(batch, context, out_scan, bind_new(emit_counts, context),
                        bind_new(out_offsets, context), bind_new(scan_flags, context));
        batch.commit_and_wait();
    }

    result = finish_multimap_csr(context, params, kind, max_output_rows, false,
                                 table, build_slot, match_slot, emit_counts, out_offsets,
                                 unmatched_buf, max_count_buf, scan_flags);
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

// Multi-key (>64b / Decimal128/256) BUILD_UNIQUE open-addressed GPU hash lookup.
// OOM fallback chain: Slot C (32 B) -> catch(MA_EOOM) -> Slot B (16 B) -> rethrow MA_EOOM.
LookupBuffers multikey_unique_lookup(ma_context* context, const std::vector<ChunkedView>& left_cols,
                                     const std::vector<ChunkedView>& right_cols,
                                     uint64_t probe_rows, uint64_t build_rows,
                                     bool match_nulls, bool need_validity) {
    require_gpu(context, std::max(probe_rows, build_rows));
    LookupBuffers result;
    if (!probe_rows && !build_rows) {
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }
    if (build_rows > (uint64_t{1} << 30)) {
        throw Error(MA_EOOM, "multi-key hash table exceeds 2^30 build rows");
    }

    const uint32_t num_keys = static_cast<uint32_t>(left_cols.size());
    std::vector<MTL::Buffer*> resources;
    const auto build_fields = make_mk_fields(context, right_cols, resources);
    PreparedMkFields probe_fields;
    if (probe_rows) {
        probe_fields = make_mk_fields(context, left_cols, resources);
    }

    // Empty build with non-empty probe: probe a tiny 16-slot zeroed Slot B table
    // so positions are -1, nulls == probe_rows, and dispatch accounting stays uniform.
    if (!build_rows) {
        const uint64_t slots = 16;
        auto table = scratch(context, slots * sizeof(MAMultiKeyHashSlot), Fill::device_zero);
        result.values = allocate(context, cpu::multiply(probe_rows, sizeof(int64_t), "lookup size overflow"),
                                 Fill::device_unfilled);
        auto null_count = scratch(context, sizeof(uint32_t), Fill::device_zero);
        const MAMultiKeyHashParams p{probe_rows, 0, slots, num_keys, MA_JOIN_KIND_LEFT,
                                     match_nulls ? 1u : 0u, 1u, 0u, 0u};
        {
            Batch batch(context);
            batch.use(resources);
            batch.dispatch("ma_join_mk_probe_unique_general", p,
                           {bind_new(probe_fields.buf, context), bind_new(build_fields.buf, context),
                            bind_new(table, context), bind_new(result.values, context),
                            bind_new(null_count, context)},
                           groups(probe_rows, MA_GPU_THREADS));
            batch.commit_and_wait();
        }
        result.nulls = word(null_count, context);
        table.reset();
        if (result.nulls && need_validity) {
            const uint64_t bytes = cpu::bitmap_bytes(probe_rows);
            result.validity = allocate(context, bytes, Fill::device_unfilled);
            MALeftLookupParams vp{};
            vp.probe_rows = probe_rows;
            Batch batch(context);
            batch.dispatch("ma_lookup_validity", vp,
                           {bind_new(result.values, context), bind_new(result.validity, context)},
                           groups(bytes, MA_GPU_THREADS));
            batch.commit_async({result.validity.get()});
        }
        record_gpu(context, 1, 0, 0, 0);
        return result;
    }

    const uint64_t slots = std::max<uint64_t>(16, std::bit_ceil(build_rows * 2));
    const bool try_slot_c = can_use_slot_c(right_cols) && build_rows <= (uint64_t{1} << 29);

    auto run_attempt = [&](bool use_slot_c) -> LookupBuffers {
        const uint64_t slot_bytes = use_slot_c ? sizeof(MAHashSlot128) : sizeof(MAMultiKeyHashSlot);
        auto table = scratch(context, cpu::multiply(slots, slot_bytes, "multi-key hash table size overflow"),
                             Fill::device_zero);
        auto state = scratch(context, sizeof(uint32_t), Fill::device_zero);
        const MAMultiKeyHashParams p{probe_rows, build_rows, slots, num_keys, MA_JOIN_KIND_LEFT,
                                     match_nulls ? 1u : 0u, 1u, 0u, 0u};
        {
            Batch batch(context);
            batch.use(resources);
            batch.dispatch(use_slot_c ? "ma_join_mk_build_128" : "ma_join_mk_build_general", p,
                           {bind_new(build_fields.buf, context), bind_new(table, context),
                            bind_new(state, context), bind_new(state, context)},
                           groups(build_rows, MA_GPU_THREADS));
            batch.commit_and_wait();
        }
        if (word(state, context) & MA_GPU_ERROR_REPEAT) {
            throw Error(MA_ENOTSUP, duplicate_lookup_key);
        }
        LookupBuffers local_res;
        if (probe_rows) {
            local_res.values = allocate(context, cpu::multiply(probe_rows, sizeof(int64_t), "lookup size overflow"),
                                        Fill::device_unfilled);
            auto null_count = scratch(context, sizeof(uint32_t), Fill::device_zero);
            {
                Batch batch(context);
                batch.use(resources);
                if (use_slot_c) {
                    batch.dispatch("ma_join_mk_probe_unique_128", p,
                                   {bind_new(probe_fields.buf, context), bind_new(table, context),
                                    bind_new(local_res.values, context), bind_new(null_count, context)},
                                   groups(probe_rows, MA_GPU_THREADS));
                } else {
                    batch.dispatch("ma_join_mk_probe_unique_general", p,
                                   {bind_new(probe_fields.buf, context), bind_new(build_fields.buf, context),
                                    bind_new(table, context), bind_new(local_res.values, context),
                                    bind_new(null_count, context)},
                                   groups(probe_rows, MA_GPU_THREADS));
                }
                batch.commit_and_wait();
            }
            local_res.nulls = word(null_count, context);
        }
        return local_res;
    };

    if (try_slot_c) {
        try {
            result = run_attempt(true);
        } catch (const Error& err) {
            if (err.status != MA_EOOM) throw;
            result = run_attempt(false);
        }
    } else {
        result = run_attempt(false);
    }

    if (probe_rows && result.nulls && need_validity) {
        const uint64_t bytes = cpu::bitmap_bytes(probe_rows);
        result.validity = allocate(context, bytes, Fill::device_unfilled);
        MALeftLookupParams vp{};
        vp.probe_rows = probe_rows;
        Batch batch(context);
        batch.dispatch("ma_lookup_validity", vp,
                       {bind_new(result.values, context), bind_new(result.validity, context)},
                       groups(bytes, MA_GPU_THREADS));
        batch.commit_async({result.validity.get()});
    }
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

// Multi-key (>64b / Decimal128/256) BUILD_ANY open-addressed GPU hash join feeding 3-tier CSR.
// OOM fallback chain: Slot C (32 B) -> catch(MA_EOOM) -> Slot B (16 B) -> rethrow MA_EOOM.
MultimapJoinBuffers multikey_multimap_join(ma_context* context, const std::vector<ChunkedView>& left_cols,
                                           const std::vector<ChunkedView>& right_cols,
                                           uint64_t probe_rows, uint64_t build_rows,
                                           uint32_t kind, bool match_nulls, uint64_t max_output_rows) {
    require_gpu(context, std::max(probe_rows, build_rows));
    if (!probe_rows) {
        record_gpu(context, 1, 0, 0, 0);
        return {};
    }
    if (!build_rows) {
        return empty_build_multimap(context, probe_rows, kind, max_output_rows);
    }
    if (build_rows > (uint64_t{1} << 30)) {
        throw Error(MA_EOOM, "multi-key hash table exceeds 2^30 build rows");
    }

    const uint32_t num_keys = static_cast<uint32_t>(left_cols.size());
    std::vector<MTL::Buffer*> resources;
    const auto build_fields = make_mk_fields(context, right_cols, resources);
    const auto probe_fields = make_mk_fields(context, left_cols, resources);

    const bool write_slots = (kind == MA_JOIN_INNER || kind == MA_JOIN_LEFT);
    const uint64_t slots = std::max<uint64_t>(16, std::bit_ceil(build_rows * 2));
    // Gate Slot C to build_rows <= 2^29 so slots <= 2^30 < 0x80000000 (Tier 1 bit-31 inline owner).
    const bool try_slot_c = can_use_slot_c(right_cols) && build_rows <= (uint64_t{1} << 29);

    auto run_attempt = [&](bool use_slot_c) -> MultimapJoinBuffers {
        const uint64_t slot_bytes = use_slot_c ? sizeof(MAHashSlot128) : sizeof(MAMultiKeyHashSlot);
        auto table = scratch(context, cpu::multiply(slots + 1, slot_bytes, "multi-key multimap size overflow"),
                             Fill::device_zero);
        auto max_count_buf = scratch(context, sizeof(uint32_t), Fill::device_zero);
        auto scan_flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
        const MAMultiKeyHashParams mkp{probe_rows, build_rows, slots, num_keys, kind,
                                       match_nulls ? 1u : 0u, 0u, write_slots ? 1u : 0u, 0u};
        const MAMultimapParams mmp{probe_rows, build_rows, 0, slots, 0, 0,
                                   8u, kind, match_nulls ? 1u : 0u, write_slots ? 1u : 0u, 0u, 0u};

        if (!write_slots) {
            const uint64_t words = groups(probe_rows, 32);
            auto selected = scratch(context, words * sizeof(uint32_t), Fill::scratch_uninitialized);
            auto word_counts = scratch(context, words * sizeof(uint32_t), Fill::scratch_uninitialized);
            auto word_offsets = scratch(context, (words + 1) * sizeof(uint32_t), Fill::scratch_uninitialized);
            const auto word_scan = prepare_scan_u32(context, words, true);
            {
                Batch batch(context);
                batch.use(resources);
                batch.dispatch(use_slot_c ? "ma_join_mk_build_128" : "ma_join_mk_build_general", mkp,
                               {bind_new(build_fields.buf, context), bind_new(table, context),
                                bind_new(max_count_buf, context), bind_new(max_count_buf, context)},
                               groups(build_rows, MA_GPU_THREADS));
                if (use_slot_c) {
                    batch.dispatch("ma_join_mk_probe_semi_128", mkp,
                                   {bind_new(probe_fields.buf, context), bind_new(table, context),
                                    bind_new(selected, context), bind_new(word_counts, context)},
                                   groups(probe_rows, MA_GPU_THREADS));
                } else {
                    batch.dispatch("ma_join_mk_probe_semi_general", mkp,
                                   {bind_new(probe_fields.buf, context), bind_new(build_fields.buf, context),
                                    bind_new(table, context), bind_new(selected, context),
                                    bind_new(word_counts, context)},
                                   groups(probe_rows, MA_GPU_THREADS));
                }
                encode_scan_u32(batch, context, word_scan, bind_new(word_counts, context),
                                bind_new(word_offsets, context), bind_new(scan_flags, context));
                batch.commit_and_wait();
            }
            if (word(scan_flags, context) & MA_GPU_ERROR_OVERFLOW)
                throw Error(MA_EOVERFLOW, "join output row count overflow");
            const uint64_t out_rows = word(word_offsets, context, words);
            if (max_output_rows > 0 && out_rows > max_output_rows)
                throw Error(MA_EOVERFLOW, "join output exceeds max_output_rows");
            if (out_rows > UINT32_MAX)
                throw Error(MA_ENOTSUP, "GPU join supports fewer than 2^32 output rows");
            table.reset();
            word_counts.reset();
            max_count_buf.reset();
            MultimapJoinBuffers out;
            if (!out_rows) return out;
            out.rows = out_rows;
            const uint64_t idx_bytes = cpu::multiply(out_rows, sizeof(int64_t), "join indexer size overflow");
            out.left_indices = allocate(context, idx_bytes, Fill::device_unfilled);
            {
                Batch batch(context);
                batch.dispatch("ma_join_multimap_semi_scatter", mmp,
                               {bind_new(selected, context), bind_new(word_offsets, context),
                                bind_new(out.left_indices, context)},
                               groups(probe_rows, MA_GPU_THREADS));
                batch.commit_async({out.left_indices.get()});
            }
            return out;
        }

        auto unmatched_buf = scratch(context, sizeof(uint32_t), Fill::device_zero);
        auto build_slot = scratch(context, build_rows * sizeof(uint32_t), Fill::scratch_uninitialized);
        auto match_slot = scratch(context, probe_rows * sizeof(uint32_t), Fill::scratch_uninitialized);
        auto emit_counts = scratch(context, probe_rows * sizeof(uint32_t), Fill::scratch_uninitialized);
        auto out_offsets = scratch(context, (probe_rows + 1) * sizeof(uint32_t), Fill::scratch_uninitialized);
        const auto out_scan = prepare_scan_u32(context, probe_rows, true);
        {
            Batch batch(context);
            batch.use(resources);
            batch.dispatch(use_slot_c ? "ma_join_mk_build_128" : "ma_join_mk_build_general", mkp,
                           {bind_new(build_fields.buf, context), bind_new(table, context),
                            bind_new(build_slot, context), bind_new(max_count_buf, context)},
                           groups(build_rows, MA_GPU_THREADS));
            if (use_slot_c) {
                batch.dispatch("ma_join_mk_probe_count_128", mkp,
                               {bind_new(probe_fields.buf, context), bind_new(table, context),
                                bind_new(match_slot, context), bind_new(emit_counts, context),
                                bind_new(unmatched_buf, context)},
                               groups(probe_rows, MA_GPU_THREADS));
            } else {
                batch.dispatch("ma_join_mk_probe_count_general", mkp,
                               {bind_new(probe_fields.buf, context), bind_new(build_fields.buf, context),
                                bind_new(table, context), bind_new(match_slot, context),
                                bind_new(emit_counts, context), bind_new(unmatched_buf, context)},
                               groups(probe_rows, MA_GPU_THREADS));
            }
            encode_scan_u32(batch, context, out_scan, bind_new(emit_counts, context),
                            bind_new(out_offsets, context), bind_new(scan_flags, context));
            batch.commit_and_wait();
        }
        return finish_multimap_csr(context, mmp, kind, max_output_rows, use_slot_c,
                                   table, build_slot, match_slot, emit_counts, out_offsets,
                                   unmatched_buf, max_count_buf, scan_flags);
    };

    MultimapJoinBuffers result;
    if (try_slot_c) {
        try {
            result = run_attempt(true);
        } catch (const Error& err) {
            if (err.status != MA_EOOM) throw;
            result = run_attempt(false);
        }
    } else {
        result = run_attempt(false);
    }
    record_gpu(context, 1, 0, 0, 0);
    return result;
}

std::optional<PackedJoinKeyPair> try_pack_join_keys(ma_context* context, const std::vector<ChunkedView>& left_cols,
                                                    const std::vector<ChunkedView>& right_cols,
                                                    uint64_t left_rows, uint64_t right_rows,
                                                    bool match_nulls) {
    const size_t num_keys = left_cols.size();
    if (num_keys == 0 || num_keys > 64 || right_cols.size() != num_keys) return std::nullopt;
    require_gpu(context, std::max(left_rows, right_rows));

    struct KeyLayout {
        uint32_t transform = 0;
        uint32_t bit_offset = 0;
        uint32_t value_bits = 0;
        uint32_t has_null_bit = 0;
        uint32_t null_bit_offset = 0;
    };
    std::vector<KeyLayout> layouts(num_keys);
    uint32_t bit_cursor = 0;
    bool has_float = false;

    for (size_t k = 0; k < num_keys; ++k) {
        const Schema& ls = *left_cols[k].schema;
        const Schema& rs = *right_cols[k].schema;
        auto& lay = layouts[k];
        if (ls.layout.kind == LayoutKind::Null) {
            lay.transform = MA_JOIN_KEY_NULL;
            lay.value_bits = 0;
            lay.has_null_bit = 0;
            continue;
        }
        if (ls.layout.kind == LayoutKind::Boolean) {
            lay.transform = MA_JOIN_KEY_BOOLEAN;
            lay.value_bits = 1;
        } else if (ls.layout.kind == LayoutKind::Fixed && rs.layout.kind == LayoutKind::Fixed) {
            const auto spec = identity_spec_of(ls);
            if (spec.kind != Kind::Fixed) return std::nullopt;
            const uint64_t lw = ls.layout.byte_width, rw = rs.layout.byte_width;
            auto pow2_le8 = [](uint64_t w) { return w == 1 || w == 2 || w == 4 || w == 8; };
            if (!pow2_le8(lw) || !pow2_le8(rw)) return std::nullopt;
            if (spec.transform == Transform::Float && (lw < 4 || rw < 4)) return std::nullopt;
            const uint64_t max_w = std::max(lw, rw);
            lay.value_bits = static_cast<uint32_t>(max_w * 8);
            if (spec.transform == Transform::Signed) lay.transform = MA_JOIN_KEY_SIGNED;
            else if (spec.transform == Transform::Float) { lay.transform = MA_JOIN_KEY_FLOAT; has_float = true; }
            else lay.transform = MA_JOIN_KEY_UNSIGNED;
        } else {
            return std::nullopt;
        }

        lay.bit_offset = bit_cursor;
        bit_cursor += lay.value_bits;
        if (match_nulls && num_keys >= 2 &&
            (count_nulls_u64(left_cols[k]) + count_nulls_u64(right_cols[k])) > 0) {
            lay.has_null_bit = 1;
            lay.null_bit_offset = bit_cursor;
            bit_cursor += 1;
        }
        if (bit_cursor > 64) return std::nullopt;
    }

    // Fuse left + right key packing into a single command buffer when possible.
    struct PreparedSide {
        uint64_t rows = 0;
        bool may_have_invalid = false;
        std::vector<Table> tables;
        BufferPtr fields_buf, vals, bits, null_cnt;
        MAJoinPackKeysParams params{};
    };
    std::vector<MTL::Buffer*> all_resources;
    auto prepare_side = [&](const std::vector<ChunkedView>& cols, uint64_t rows) -> PreparedSide {
        PreparedSide s;
        s.rows = rows;
        if (!rows) return s;
        if (match_nulls) {
            if (num_keys == 1) {
                s.may_have_invalid = cols[0].schema->layout.kind == LayoutKind::Null || count_nulls_u64(cols[0]) > 0;
            }
        } else {
            if (has_float) s.may_have_invalid = true;
            for (size_t k = 0; k < num_keys && !s.may_have_invalid; ++k) {
                if (cols[k].schema->layout.kind == LayoutKind::Null || count_nulls_u64(cols[k]) > 0)
                    s.may_have_invalid = true;
            }
        }
        s.tables.reserve(num_keys);
        std::vector<MAJoinKeyField> descriptors;
        descriptors.reserve(num_keys);
        for (size_t k = 0; k < num_keys; ++k) {
            const auto& col = cols[k];
            const auto& lay = layouts[k];
            if (lay.transform == MA_JOIN_KEY_NULL) {
                descriptors.push_back({0, 0, 0, lay.transform, lay.bit_offset, lay.value_bits,
                                       lay.has_null_bit, lay.null_bit_offset, 0});
                continue;
            }
            const uint64_t width = lay.transform == MA_JOIN_KEY_BOOLEAN ? 1 : col.schema->layout.byte_width;
            s.tables.push_back(make_table(context, arrays_of(*col.chunks), col.offsets->data(),
                                          std::min<uint64_t>(width, 8), all_resources));
            const auto& tbl = s.tables.back();
            all_resources.push_back(resource(tbl.entries.get(), context));
            descriptors.push_back({address(tbl.entries.get(), context), tbl.count, static_cast<uint32_t>(width),
                                   lay.transform, lay.bit_offset, lay.value_bits,
                                   lay.has_null_bit, lay.null_bit_offset, 0});
        }
        s.fields_buf = allocate_scratch(context, descriptors.size() * sizeof(MAJoinKeyField), Fill::unfilled);
        std::memcpy(mutable_data(s.fields_buf.get()), descriptors.data(), descriptors.size() * sizeof(MAJoinKeyField));

        const uint64_t val_bytes = cpu::multiply(rows, sizeof(uint64_t), "packed key size overflow");
        const uint64_t bit_bytes = s.may_have_invalid ? cpu::bitmap_bytes(rows) : 0;
        uint64_t cap = padded_capacity(val_bytes, context);
        if (bit_bytes) cap = cpu::add(cap, padded_capacity(bit_bytes, context), "packed key capacity overflow");
        auto res = reserve(context, cap);
        s.vals = allocate_reserved(context, res, val_bytes, Fill::device_unfilled);
        if (bit_bytes) s.bits = allocate_reserved(context, res, bit_bytes, Fill::device_unfilled);
        if (s.may_have_invalid) s.null_cnt = scratch(context, sizeof(uint32_t), Fill::device_zero);
        s.params = MAJoinPackKeysParams{rows, static_cast<uint32_t>(num_keys),
                                        match_nulls ? 1u : 0u, s.may_have_invalid ? 1u : 0u, 0u};
        return s;
    };

    auto ls = prepare_side(left_cols, left_rows);
    auto rs = prepare_side(right_cols, right_rows);
    if (ls.rows || rs.rows) {
        Batch batch(context);
        batch.use(all_resources);
        auto encode_side = [&](const PreparedSide& s) {
            if (!s.rows) return;
            batch.dispatch("ma_join_pack_keys", s.params,
                           {bind_new(s.fields_buf, context), bind_new(s.vals, context),
                            bind_new(s.may_have_invalid ? s.bits : s.vals, context),
                            bind_new(s.may_have_invalid ? s.null_cnt : s.vals, context)},
                           groups(s.rows, MA_GPU_THREADS));
        };
        encode_side(ls);
        encode_side(rs);
        if (ls.may_have_invalid || rs.may_have_invalid) {
            batch.commit_and_wait();
        } else {
            std::vector<const ma_buffer*> async_outs;
            if (ls.vals) async_outs.push_back(ls.vals.get());
            if (rs.vals) async_outs.push_back(rs.vals.get());
            batch.commit_async(async_outs);
        }
    }
    auto finish_side = [&](PreparedSide& s) -> ChunkedPtr {
        if (!s.rows) return wrap_i64_chunked(context, 0, 0, nullptr, nullptr);
        uint64_t n_nulls = 0;
        if (s.may_have_invalid) {
            n_nulls = word(s.null_cnt, context);
            if (!n_nulls) s.bits.reset();
        }
        return wrap_i64_chunked(context, s.rows, n_nulls, std::move(s.bits), std::move(s.vals));
    };

    auto left_packed = finish_side(ls);
    auto right_packed = finish_side(rs);
    record_gpu(context, 1, 0, 0, 0);
    return PackedJoinKeyPair{std::move(left_packed), std::move(right_packed)};
}

EquivJoinKeys equiv_join_keys(ma_context* context, std::vector<Key>& combined_keys,
                              uint64_t left_rows, uint64_t right_rows, bool match_nulls) {
    const uint64_t total_rows = cpu::add(left_rows, right_rows, "join combined key row count overflow");
    require_gpu(context, total_rows);
    if (!total_rows) {
        record_gpu(context, 1, 0, 0, 0);
        return {wrap_i64_chunked(context, 0, 0, nullptr, nullptr),
                wrap_i64_chunked(context, 0, 0, nullptr, nullptr), 0};
    }

    auto perm = sort_indices_u32(context, combined_keys, total_rows, MA_NULLS_AT_END);

    std::vector<MTL::Buffer*> resources;
    std::vector<Table> tables;
    tables.reserve(combined_keys.size());
    std::vector<MAJoinKeyField> descriptors;
    descriptors.reserve(combined_keys.size());
    for (const auto& key : combined_keys) {
        if (key.spec.kind == Kind::Null) {
            descriptors.push_back({0, 0, 0, MA_JOIN_KEY_NULL, 0, 0, 0, 0, 0});
            continue;
        }
        const uint32_t transform = key.spec.transform == Transform::Signed  ? MA_JOIN_KEY_SIGNED
                                 : key.spec.transform == Transform::Float   ? MA_JOIN_KEY_FLOAT
                                 : key.spec.transform == Transform::Boolean ? MA_JOIN_KEY_BOOLEAN
                                                                            : MA_JOIN_KEY_UNSIGNED;
        const uint64_t width = key.spec.transform == Transform::Boolean ? 1 : key.spec.width;
        std::vector<const ArrayData*> arrays(key.rows.count);
        for (size_t i = 0; i < key.rows.count; ++i) arrays[i] = key.rows.chunks[i].get();
        tables.push_back(make_table(context, arrays, key.rows.offsets, std::min<uint64_t>(width, 8), resources));
        const auto& tbl = tables.back();
        resources.push_back(resource(tbl.entries.get(), context));
        descriptors.push_back({address(tbl.entries.get(), context), tbl.count,
                               static_cast<uint32_t>(width), transform, 0, 0, 0, 0, 0});
    }
    auto fields_buf = allocate_scratch(context, descriptors.size() * sizeof(MAJoinKeyField), Fill::unfilled);
    std::memcpy(mutable_data(fields_buf.get()), descriptors.data(), descriptors.size() * sizeof(MAJoinKeyField));

    auto starts = scratch(context, total_rows * sizeof(uint32_t), Fill::device_unfilled);
    auto prefix = scratch(context, (total_rows + 1) * sizeof(uint32_t), Fill::device_unfilled);
    auto missing = scratch(context, total_rows * sizeof(uint8_t), Fill::device_unfilled);
    auto scan_flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
    auto null_counts = scratch(context, 2 * sizeof(uint32_t), Fill::device_zero);
    const auto scan = prepare_scan_u32(context, total_rows, true);

    const uint64_t l_bytes = left_rows * sizeof(int64_t);
    const uint64_t r_bytes = right_rows * sizeof(int64_t);
    uint64_t cap = 0;
    if (l_bytes) cap = cpu::add(cap, padded_capacity(l_bytes, context), "equiv key capacity overflow");
    if (r_bytes) cap = cpu::add(cap, padded_capacity(r_bytes, context), "equiv key capacity overflow");
    auto res = reserve(context, cap);
    BufferPtr left_vals = l_bytes ? allocate_reserved(context, res, l_bytes, Fill::device_unfilled) : nullptr;
    BufferPtr right_vals = r_bytes ? allocate_reserved(context, res, r_bytes, Fill::device_unfilled) : nullptr;

    const MAJoinEquivParams params{total_rows, left_rows, static_cast<uint32_t>(combined_keys.size()),
                                   match_nulls ? 1u : 0u};
    {
        Batch batch(context);
        batch.use(resources);
        batch.dispatch("ma_join_mark_changes", params,
                       {bind_new(fields_buf, context), bind_new(perm, context),
                        bind_new(starts, context), bind_new(missing, context)},
                       groups(total_rows, MA_GPU_THREADS));
        encode_scan_u32(batch, context, scan, bind_new(starts, context),
                        bind_new(prefix, context), bind_new(scan_flags, context));
        batch.dispatch("ma_join_scatter_codes", params,
                       {bind_new(perm, context), bind_new(prefix, context), bind_new(missing, context),
                        bind_new(left_vals ? left_vals : null_counts, context),
                        bind_new(right_vals ? right_vals : null_counts, context),
                        bind_new(null_counts, context)},
                       groups(total_rows, MA_GPU_THREADS));
        batch.commit_and_wait();
    }
    if (word(scan_flags, context) & MA_GPU_ERROR_OVERFLOW)
        throw Error(MA_EOVERFLOW, "join equivalence scan overflow");

    const uint64_t uniques = word(prefix, context, total_rows);
    const uint64_t left_nulls = word(null_counts, context, 0);
    const uint64_t right_nulls = word(null_counts, context, 1);

    perm.reset();
    starts.reset();
    prefix.reset();
    missing.reset();

    BufferPtr left_bits, right_bits;
    if (left_nulls || right_nulls) {
        const uint64_t lb = left_nulls ? cpu::bitmap_bytes(left_rows) : 0;
        const uint64_t rb = right_nulls ? cpu::bitmap_bytes(right_rows) : 0;
        uint64_t bcap = 0;
        if (lb) bcap = cpu::add(bcap, padded_capacity(lb, context), "equiv validity capacity overflow");
        if (rb) bcap = cpu::add(bcap, padded_capacity(rb, context), "equiv validity capacity overflow");
        auto bres = reserve(context, bcap);
        if (lb) left_bits = allocate_reserved(context, bres, lb, Fill::device_unfilled);
        if (rb) right_bits = allocate_reserved(context, bres, rb, Fill::device_unfilled);

        Batch batch(context);
        std::vector<const ma_buffer*> async_outs;
        if (lb) {
            MALeftLookupParams lp{};
            lp.probe_rows = left_rows;
            batch.dispatch("ma_lookup_validity", lp,
                           {bind_new(left_vals, context), bind_new(left_bits, context)},
                           groups(lb, MA_GPU_THREADS));
            async_outs.push_back(left_bits.get());
        }
        if (rb) {
            MALeftLookupParams rp{};
            rp.probe_rows = right_rows;
            batch.dispatch("ma_lookup_validity", rp,
                           {bind_new(right_vals, context), bind_new(right_bits, context)},
                           groups(rb, MA_GPU_THREADS));
            async_outs.push_back(right_bits.get());
        }
        batch.commit_async(async_outs);
    }

    record_gpu(context, 1, 0, 0, 0);
    return {wrap_i64_chunked(context, left_rows, left_nulls, std::move(left_bits), std::move(left_vals)),
            wrap_i64_chunked(context, right_rows, right_nulls, std::move(right_bits), std::move(right_vals)),
            uniques};
}

void gather_writable_fixed(ma_context* context, const std::vector<ChunkedView>& cols,
                           const std::vector<uint32_t>& sides,
                           const ma_buffer* left_indices, const ma_buffer* right_indices,
                           uint64_t out_rows, const std::vector<ma_buffer*>& outputs) {
    require_gpu(context, out_rows);
    if (!out_rows || cols.empty()) {
        record_gpu(context, 1, 0, 0, 0);
        return;
    }
    std::vector<MTL::Buffer*> resources;
    std::vector<MTL::Buffer*> written;
    std::vector<Table> tables;
    std::vector<MAInnerGatherColumn> descriptors;
    tables.reserve(cols.size());
    descriptors.reserve(cols.size());
    written.reserve(cols.size());

    for (size_t i = 0; i < cols.size(); ++i) {
        const auto& col = cols[i];
        const uint64_t width = col.schema->layout.byte_width;
        tables.push_back(make_table(context, arrays_of(*col.chunks), col.offsets->data(),
                                    std::min<uint64_t>(width, 8), resources));
        const auto& tbl = tables.back();
        resources.push_back(resource(tbl.entries.get(), context));
        written.push_back(resource(outputs[i], context));
        descriptors.push_back({address(tbl.entries.get(), context), address(outputs[i], context),
                               tbl.count, static_cast<uint32_t>(width), sides[i], 0});
    }
    auto columns_buf = allocate_scratch(context, descriptors.size() * sizeof(MAInnerGatherColumn), Fill::unfilled);
    std::memcpy(mutable_data(columns_buf.get()), descriptors.data(), descriptors.size() * sizeof(MAInnerGatherColumn));

    std::vector<const ma_buffer*> async_outs(outputs.begin(), outputs.end());
    const MAWritableGatherParams params{out_rows, static_cast<uint32_t>(cols.size()), left_indices ? 1u : 0u};
    {
        Batch batch(context);
        batch.use(resources);
        batch.use(written, MTL::ResourceUsageWrite);
        batch.dispatch("ma_writable_gather_columns", params,
                       {bind_new(left_indices ? left_indices : columns_buf.get(), context),
                        bind_new(right_indices ? right_indices : columns_buf.get(), context),
                        bind_new(columns_buf, context)},
                       groups(out_rows, MA_GPU_THREADS));
        batch.commit_async(async_outs);
    }
    record_gpu(context, 1, 0, 0, 0);
}

namespace {
// The index validates every non-null dimension key, even if no fact will probe it.
struct StarGroups {
    BufferPtr table;
    uint32_t slots = MA_STAR_DENSE_SLOTS;
    bool dense = true;
    bool tagged = false;
};

// HyperLogLog estimate of the distinct regions recorded by ma_star_sketch.
// Its standard error with 1024 registers is about 3%; few regions are counted
// from the empty registers instead, which is nearly exact. Registers are
// tallied by rank first to keep the pause between the two GPU passes short:
// with one ldexp per register the GPU time of the whole call rose by a tenth.
uint64_t estimate_star_regions(const uint32_t* registers) {
    constexpr double m = MA_STAR_SKETCH;
    std::array<uint32_t, 65> ranks{};
    for (uint32_t index = 0; index < MA_STAR_SKETCH; ++index) ++ranks[std::min<uint32_t>(registers[index], 64)];
    double inverse = 0;
    for (int rank = 0; rank <= 64; ++rank) inverse += std::ldexp(static_cast<double>(ranks[rank]), -rank);
    double estimate = 0.7213 / (1.0 + 1.079 / m) * m * m / inverse;
    if (estimate <= 2.5 * m && ranks[0]) estimate = m * std::log(m / ranks[0]);
    // Fewer than 2^32 rows reach the kernel, so no more regions can exist.
    return static_cast<uint64_t>(std::ceil(std::min(estimate, 4294967296.0)));
}

// Slots that leave the table at most half full: the estimate with an eighth
// of headroom for its error, plus dense slots when dense regions may appear.
uint64_t star_slots_for(uint64_t rejected_regions, bool include_dense = true) {
    const uint64_t groups = rejected_regions + rejected_regions / 8 +
                            (include_dense ? MA_STAR_DENSE_SLOTS : 0u) + 16;
    return std::max<uint64_t>(512, std::bit_ceil(2 * groups));
}

// Gate dim-side HLL bypass to <= 65,536 distinct regions so sparse-hit workloads
// (e.g. 300 hit out of 2M dim regions) never over-allocate an 80 MiB hash table.
constexpr uint64_t star_dim_hll_gate = 65536;

StarGroups scan_star(ma_context* context, const ChunkedView& fact_keys, const ChunkedView& amount,
                     const ChunkedView& dim_keys, const ChunkedView& region, int64_t threshold) {
    const uint64_t facts = fact_keys.offsets->back(), dims = dim_keys.offsets->back();
    std::vector<MTL::Buffer*> resources;
    const auto chunks = [&](const ChunkedView& view) {
        return make_table(context, arrays_of(*view.chunks), view.offsets->data(), 8, resources);
    };
    const auto dim_table = chunks(dim_keys);
    const auto region_table = chunks(region);
    MALeftLookupParams lookup{facts, dims, dims, 0, dim_table.count, 0, 0, 0, 8, 0, count_nulls(dim_keys)};
    StarGroups result;
    uint32_t probe_cap = 64;
    BufferPtr index;
    bool dim_has_outside = false;
    bool dim_has_dense = true;
    uint64_t dim_hll_est = 0;

    if (dims > 0 && dims < (uint64_t{1} << 31)) {
        // 1-hop per-entry bit-31 tagged build + gated dim-side HLL sketch.
        index = scratch(context, sizeof(uint32_t) * dims, Fill::device_zero);
        auto state = scratch(context, (2 + MA_STAR_SKETCH) * sizeof(uint32_t), Fill::device_zero);
        const auto group_count = groups(dims, MA_GPU_THREADS);
        const MAFusedStarParams build_params{lookup, 0, 0, region_table.count, MA_STAR_DENSE_SLOTS, 0};
        {
            Batch batch(context);
            batch.use(resources);
            batch.dispatch("ma_star_build_dense", build_params,
                           {bind_new(dim_table.entries, context), bind_new(region_table.entries, context),
                            bind_new(index, context), bind_new(state, context)},
                           group_count);
            batch.commit_and_wait();
        }
        const auto flags = word(state, context);
        if (flags & MA_GPU_ERROR_REPEAT) throw Error(MA_ENOTSUP, duplicate_lookup_key);
        if (!(flags & MA_GPU_ERROR_RANGE)) {
            lookup.payload_chunks = 1u; // enable 1-hop bit-31 tag decode
            result.tagged = true;
            if (flags & MA_STAR_DIM_HAS_OUTSIDE) {
                dim_has_outside = true;
                dim_has_dense = (flags & MA_STAR_DIM_HAS_DENSE) != 0;
                const auto* dim_regs = reinterpret_cast<const uint32_t*>(read(state.get(), context).data) + 2;
                dim_hll_est = estimate_star_regions(dim_regs);
            }
        } else {
            index.reset();
            state.reset();
            bool built_hash = false;
            if (dims <= (uint64_t{1} << 30)) {
                const uint64_t slots = std::max<uint64_t>(16, std::bit_ceil(dims * 2));
                try {
                    index = scratch(context, cpu::multiply(slots, sizeof(MAUniqueHashSlot64),
                                                           "star hash table size overflow"),
                                    Fill::device_zero);
                    auto hstate = scratch(context, (2 + MA_STAR_SKETCH) * sizeof(uint32_t), Fill::device_zero);
                    lookup.dense_slots = slots;
                    lookup.index_mode = MA_LOOKUP_INDEX_HASH64;
                    const MAFusedStarParams hparams{lookup, 0, 0, region_table.count, MA_STAR_DENSE_SLOTS, 0};
                    {
                        Batch batch(context);
                        batch.use(resources);
                        batch.dispatch("ma_lookup_build_hash64", lookup,
                                       {bind_new(dim_table.entries, context), bind_new(index, context),
                                        bind_new(hstate, context)},
                                       group_count);
                        batch.dispatch("ma_star_build_hash", hparams,
                                       {bind_new(region_table.entries, context), bind_new(index, context),
                                        bind_new(hstate, context)},
                                       groups(slots, MA_GPU_THREADS));
                        batch.commit_and_wait();
                    }
                    const auto hflags = word(hstate, context);
                    if (hflags & MA_GPU_ERROR_REPEAT) throw Error(MA_ENOTSUP, duplicate_lookup_key);
                    lookup.payload_chunks = 1u; // enable 1-hop bit-31 tag decode
                    result.tagged = true;
                    if (hflags & MA_STAR_DIM_HAS_OUTSIDE) {
                        dim_has_outside = true;
                        dim_has_dense = (hflags & MA_STAR_DIM_HAS_DENSE) != 0;
                        const auto* dim_regs = reinterpret_cast<const uint32_t*>(read(hstate.get(), context).data) + 2;
                        dim_hll_est = estimate_star_regions(dim_regs);
                    }
                    built_hash = true;
                } catch (const Error& err) {
                    if (err.status != MA_EOOM) throw;
                    index.reset();
                }
            }
            if (!built_hash) {
                lookup.dense_slots = dims;
                lookup.index_mode = MA_LOOKUP_INDEX_SORTED;
                lookup.payload_chunks = 0u;
                result.tagged = false;
                std::vector<Key> keys{{rows_of(dim_keys), spec_of(*dim_keys.schema), dim_keys.schema.get()}};
                index = sort_indices(context, keys, dims, MA_NULLS_AT_END);
                auto check_state = scratch(context, sizeof(uint32_t), Fill::device_zero);
                Batch check(context);
                check.use(resources);
                check.dispatch("ma_lookup_check_sorted", lookup,
                               {bind_new(dim_table.entries, context), bind_new(index, context),
                                bind_new(check_state, context)},
                               group_count);
                check.commit_and_wait();
                if (word(check_state, context) & MA_GPU_ERROR_REPEAT) throw Error(MA_ENOTSUP, duplicate_lookup_key);
            }
        }
    } else {
        // Empty dimension or wide rebuild (dims >= 2^31): untagged row + 1 format.
        index = build_index(context, dim_keys, dim_table, resources, lookup);
    }

    if (!facts) return {};
    const auto key_table = chunks(fact_keys);
    const auto amount_table = chunks(amount);
    lookup.probe_chunks = key_table.count;
    // Only matched dimension rows can introduce a non-null region.
    const uint64_t maximum = std::bit_ceil(std::min<uint64_t>(2 * std::min(facts, dims), uint64_t{1} << 31));
    if (dim_has_outside && dim_hll_est <= star_dim_hll_gate) {
        result.dense = false;
        result.slots = static_cast<uint32_t>(std::min(maximum, star_slots_for(dim_hll_est, dim_has_dense)));
        probe_cap = 4096;
    }
    for (;;) {
        result.table = scratch(context, (uint64_t(result.slots) + 1) * sizeof(MAStarSlot), Fill::zero);
        auto retry = scratch(context, sizeof(uint32_t) * (result.dense ? 1 + MA_STAR_SKETCH : 1), Fill::zero);
        const auto probe_limit = result.slots >= maximum ? result.slots : std::min(result.slots, probe_cap);
        const MAFusedStarParams params{lookup, std::bit_cast<uint64_t>(threshold), amount_table.count,
                                       region_table.count, result.slots, probe_limit};
        Batch batch(context);
        batch.use(resources);
        batch.dispatch(result.dense ? "ma_star_i64_dense" : "ma_star_i64_sparse", params,
                       {bind_new(key_table.entries, context), bind_new(amount_table.entries, context),
                        bind_new(dim_table.entries, context), bind_new(region_table.entries, context),
                        bind_new(index, context), bind_new(result.table, context), bind_new(retry, context)},
                       groups(facts, result.dense ? MA_STAR_TILE : MA_GPU_THREADS));
        batch.commit_and_wait();
        if (!word(retry, context)) break;
        result.table.reset(); // never keep partial sums across a retry
        if (!result.dense && result.slots == maximum) throw Error(MA_ENOTSUP, "fused star hash exceeds Metal slot limit");
        if (result.dense) {
            // The dense pass saw every surviving row. Size the hash table once
            // from its sketch instead of growing through discarded passes.
            const auto* registers = reinterpret_cast<const uint32_t*>(read(retry.get(), context).data) + 1;
            result.slots = static_cast<uint32_t>(std::min(maximum, star_slots_for(estimate_star_regions(registers), true)));
            probe_cap = 4096;
        } else {
            result.slots = static_cast<uint32_t>(std::min(maximum, uint64_t(result.slots) * 4));
        }
        result.dense = false;
    }
    return result;
}

// With millions of groups the host finish was the largest cost of the call,
// so its scans and gathers run in lanes once they are large enough.
constexpr uint64_t star_slots_per_lane = uint64_t{1} << 16, star_groups_per_lane = uint64_t{1} << 14;

StarOutput finish_star(ma_context* context, const ChunkedView& region, const ChunkedView& amount,
                       StarGroups groups) {
    const auto* cells = groups.table
        ? reinterpret_cast<const MAStarSlot*>(read(groups.table.get(), context).data) : nullptr;
    // The final slot is the null group shared by unmatched rows and null regions.
    const uint64_t slots = cells ? uint64_t(groups.slots) + 1 : 0;
    const unsigned lanes = parallel::choose_lanes(slots, star_slots_per_lane);
    const auto lane_begin = [&](unsigned lane) { return slots * lane / lanes; };
    std::array<uint64_t, parallel::max_lanes + 1> lane_groups{}; // populated slots before each lane
    if (slots) {
        parallel::run_lanes(lanes, [&](unsigned lane) {
            uint64_t populated = 0;
            for (uint64_t slot = lane_begin(lane), end = lane_begin(lane + 1); slot < end; ++slot)
                populated += cells[slot].first_inv != 0;
            lane_groups[lane + 1] = populated;
        });
        for (unsigned lane = 0; lane < lanes; ++lane) lane_groups[lane + 1] += lane_groups[lane];
    }
    const uint64_t count = lane_groups[lanes];
    const bool has_null = cells && cells[groups.slots].first_inv;
    BufferPtr key_data, count_data, sum_data, valid_bits;
    if (count) {
        // Order populated slots by their first surviving fact row. Each row
        // belongs to one group, so the keys are distinct and an ascending radix
        // sort is exactly first-surviving-row order.
        UninitializedScratch<uint32_t> first_rows(context, count), order(context, count);
        parallel::run_lanes(lanes, [&](unsigned lane) {
            uint64_t next = lane_groups[lane];
            for (uint64_t slot = lane_begin(lane), end = lane_begin(lane + 1); slot < end; ++slot) {
                const uint32_t first_inv = cells[slot].first_inv;
                if (!first_inv) continue;
                first_rows[next] = ~first_inv;
                order[next++] = static_cast<uint32_t>(slot);
            }
        });
        if (count > 1) {
            UninitializedScratch<uint32_t> row_scratch(context, count), order_scratch(context, count);
            cpu::radix_sort(reinterpret_cast<uint8_t*>(first_rows.data()),
                            reinterpret_cast<uint8_t*>(row_scratch.data()), sizeof(uint32_t), sizeof(uint32_t),
                            reinterpret_cast<uint8_t*>(order.data()),
                            reinterpret_cast<uint8_t*>(order_scratch.data()), sizeof(uint32_t), count);
        }
        const uint64_t bytes = count * sizeof(int64_t), count_bytes = count * sizeof(uint32_t);
        const uint64_t bitmap_bytes = has_null ? cpu::bitmap_bytes(count) : 0;
        uint64_t capacity = 2 * padded_capacity(bytes, context) + padded_capacity(count_bytes, context);
        if (has_null) capacity += padded_capacity(bitmap_bytes, context);
        auto reservation = reserve(context, capacity);
        key_data = allocate_reserved(context, reservation, bytes, Fill::unfilled);
        count_data = allocate_reserved(context, reservation, count_bytes, Fill::unfilled);
        sum_data = allocate_reserved(context, reservation, bytes, Fill::unfilled);
        if (has_null) valid_bits = allocate_reserved(context, reservation, bitmap_bytes, Fill::zero);
        auto* keys = reinterpret_cast<int64_t*>(mutable_data(key_data.get()));
        auto* counts = reinterpret_cast<uint32_t*>(mutable_data(count_data.get()));
        auto* sums = reinterpret_cast<uint64_t*>(mutable_data(sum_data.get()));
        auto* bitmap = has_null ? mutable_data(valid_bits.get()) : nullptr;
        // Host pointers are resolved here so the lanes never call read(). Lane
        // boundaries fall on 64 groups, so no two lanes share a bitmap byte.
        std::optional<ResolvedRows> regions;
        if (!groups.dense) regions.emplace(context, rows_of(region));
        parallel::parallel_ranges(count, star_groups_per_lane, 64, [&](unsigned, uint64_t begin, uint64_t end) {
            for (uint64_t row = begin; row < end; ++row) {
                const auto slot = order[row];
                const auto& cell = cells[slot];
                if (slot == groups.slots) {
                    keys[row] = 0;
                } else {
                    if (groups.dense) keys[row] = static_cast<int64_t>(slot);
                    else if (groups.tagged && (cell.owner & MA_STAR_TAG_INLINE)) {
                        keys[row] = static_cast<int64_t>(cell.owner & MA_STAR_TAG_MASK);
                    } else {
                        const auto witness = regions->at(cell.owner - 1);
                        keys[row] = signed_value(witness.values + 8 * witness.row, 8);
                    }
                    if (bitmap) cpu::set_bit(bitmap, row);
                }
                counts[row] = cell.rows;
                sums[row] = (uint64_t(cell.hi) << 32) | cell.lo;
            }
        });
    }
    auto key_schema = region.schema;
    if (has_null && !(key_schema->flags & ARROW_FLAG_NULLABLE)) {
        auto nullable = std::make_shared<Schema>(*key_schema);
        nullable->flags |= ARROW_FLAG_NULLABLE;
        key_schema = std::move(nullable);
    }
    auto keys = result_array(context, key_schema, count, has_null, std::move(valid_bits), std::move(key_data));
    Schema u32;
    u32.format = "I";
    u32.layout = {LayoutKind::Fixed, sizeof(uint32_t)};
    // The filter drops null amounts, so len and count share immutable Arrow storage.
    auto counts = result_array(context, result_schema(u32, 0), count, 0, nullptr, std::move(count_data));
    auto sums = result_array(context, amount.schema, count, 0, nullptr, std::move(sum_data));
    return {make_column(context, std::move(keys)), make_column(context, counts),
            make_column(context, std::move(counts)), make_column(context, std::move(sums))};
}
} // namespace

StarOutput fused_star_i64(ma_context* context, const ChunkedView& fact_keys, const ChunkedView& amount,
                          const ChunkedView& dim_keys, const ChunkedView& region, int64_t threshold) {
    require_gpu(context, std::max(fact_keys.offsets->back(), dim_keys.offsets->back()));
    auto groups = scan_star(context, fact_keys, amount, dim_keys, region, threshold);
    auto result = finish_star(context, region, amount, std::move(groups));
    record_gpu(context, 1, 0, 0, 0);
    return result;
}
} // namespace ma::detail::gpu
