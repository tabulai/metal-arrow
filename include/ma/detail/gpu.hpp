#pragma once
#include "ma/detail/column.hpp"
#include "ma/detail/keys.hpp"
#include "ma/detail/storage.hpp"

#include <vector>

// Forced-GPU routes. Callers validate their inputs first with the CPU route's
// checks. Each route needs a Metal-storage context, element-aligned offsets and
// fewer than 2^32 rows, otherwise MA_ENOTSUP. Inputs are rejected exactly as on
// the CPU, before any output allocation; results are complete before return.
// CPU-only builds return MA_ENOTSUP.
namespace ma::detail::gpu {
// Raw primitives.
void take(ma_context*, const ma_fixed_width_view& values, const ma_fixed_width_view& indices,
          ma_fixed_width_result& out);
BufferPtr exclusive_scan_u64(ma_context*, const ma_buffer* values, uint64_t byte_offset, uint64_t length,
                             bool include_total);
void sort_pairs(ma_context*, const ma_fixed_width_view& keys, const ma_fixed_width_view* values,
                uint32_t key_bits, ma_sort_pairs_result& out);
BufferPtr invert_permutation(ma_context*, const ma_fixed_width_view& permutation);
// Construction and segment primitives (ADR 0006), after the CPU route's
// structural checks.
BufferPtr histogram(ma_context*, const ma_fixed_width_view& keys, uint64_t bins, uint32_t count_width);
BufferPtr positions(ma_context*, const ma_fixed_width_view& keys, uint32_t key_bits, bool descending,
                    uint32_t position_width);
BufferPtr gather(ma_context*, const ma_fixed_width_view& values, const ma_fixed_width_view& indices);
void symmetrize_coo(ma_context*, const ma_fixed_width_view& rows, const ma_fixed_width_view& columns,
                    const ma_fixed_width_view* values, uint64_t vertices, uint64_t max_entries, uint32_t id_width,
                    ma_coo_result& out);
void coo_to_csr(ma_context*, const ma_fixed_width_view& rows, const ma_fixed_width_view& columns,
                const ma_fixed_width_view* values, const ma_coo_to_csr_options&, ma_csr_result& out);
BufferPtr segment_boundaries(ma_context*, const ma_fixed_width_view& keys);
void segment_reduce(ma_context*, const ma_fixed_width_view& offsets, const ma_fixed_width_view& values,
                    const ma_segment_reduce_options&, ma_fixed_width_result& out);
// Stably reorders positions (uint64 per row; null for the identity) by 4- or
// 8-byte keys in logical row order whose bits above key_bits are zero.
void sort_positions(ma_context*, const ma_buffer* keys, uint32_t key_width, uint32_t key_bits,
                    BufferPtr& positions, uint64_t count);

// Column, chunk and table routes. Selection supports fixed-width, Boolean, null
// and struct layouts, including dictionary codes; sorting supports fixed-width,
// Boolean, dictionary and null keys. Outputs match the CPU builders' layout,
// dictionaries and accounting.
using ArrayPtr = std::shared_ptr<const ArrayData>;
// Per column: one output per indices chunk. rows is the logical value rows.
std::vector<std::vector<ArrayPtr>> take(ma_context*, const std::vector<ChunkedView>& columns, uint64_t rows,
                                       const ChunkedView& indices, bool nullable);
struct Filtered {
    std::vector<std::vector<ArrayPtr>> columns; // per column: one output per values chunk
    uint64_t rows;                              // selected rows, emitted nulls included
};
struct IntegerPredicate {
    uint32_t op;     // MA_COMPARE_* operator
    uint64_t scalar; // in the selection column's integer type, signed values sign-extended
};
// With a predicate, selection is its integer operand. Drop null predicate rows.
Filtered filter(ma_context*, const std::vector<ChunkedView>& columns, const ChunkedView& selection, uint32_t mode,
                const IntegerPredicate* predicate = nullptr);
// Count true, valid mask rows without materializing a selection or payload.
uint64_t filter_count(ma_context*, const ChunkedView& mask);
// Count valid integer keys matching the scalar predicate; no column output.
uint64_t count_where(ma_context*, const ChunkedView& key, const IntegerPredicate& predicate);
// Count each predicate in caller order with one traversal of the key.
void count_where_many(ma_context*, const ChunkedView& key, const std::vector<IntegerPredicate>&, uint64_t* out);
std::vector<ArrayPtr> combine(ma_context*, const std::vector<ChunkedView>& columns);
// Sorting positions of count rows, keys most significant first; null for no rows.
BufferPtr sort_indices(ma_context*, std::vector<Key>& keys, uint64_t count, uint32_t null_placement);
struct Inverted {
    BufferPtr values, validity;
    uint64_t nulls;
};
// After the CPU route's index type checks.
Inverted invert_permutation(ma_context*, const Rows& rows, const Schema& schema);
} // namespace ma::detail::gpu
