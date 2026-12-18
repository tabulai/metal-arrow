#include "ma/detail/backend.hpp"
#include "ma/detail/gpu.hpp"
#include "ma/detail/relational_group.hpp"
#include "ma/detail/relational_join.hpp"
#include "gpu_expr_sinks.hpp"

namespace ma::detail {
RawAllocation allocate_metal(uint64_t) {
    throw Error(MA_ENOTSUP, "Metal storage is disabled in this build");
}
void prepare_cached_metal(RawAllocation&) {
    throw Error(MA_ENOTSUP, "Metal storage is disabled in this build");
}
void discard_cached_metal(RawAllocation&) {
    throw Error(MA_ENOTSUP, "Metal storage is disabled in this build");
}
RawAllocation wrap_metal_pages(const void*, uint64_t, std::shared_ptr<void>, bool) {
    throw Error(MA_ENOTSUP, "Metal no-copy storage is disabled in this build");
}
bool metal_event_complete(void* event, uint64_t value) noexcept {
    return !event || !value;
}
uint64_t wait_metal_event(void*, uint64_t) {
    throw Error(MA_ENOTSUP, "Metal storage is disabled in this build");
}
void verify_metal_import(const ma_buffer_view&) {
    throw Error(MA_ENOTSUP, "Metal storage is disabled in this build");
}
} // namespace ma::detail

namespace ma::detail::gpu {
namespace {
[[noreturn]] void disabled() { throw Error(MA_ENOTSUP, "GPU execution is disabled in this build"); }
} // namespace
LookupBuffers left_lookup_i64(ma_context*, const ChunkedView&, const ChunkedView&, const ChunkedView*, bool) {
    disabled();
}
LookupBuffers left_lookup_i64(ma_context*, const ChunkedView&, const ChunkedView&, const ChunkedView*, bool, bool,
                              uint64_t) {
    disabled();
}
LookupBuffers left_lookup_i32(ma_context*, const ChunkedView&, const ChunkedView&, uint32_t, bool) { disabled(); }
LookupBuffers left_lookup_i32(ma_context*, const ChunkedView&, const ChunkedView&, uint32_t, bool, bool) { disabled(); }
StarOutput fused_star_i64(ma_context*, const ChunkedView&, const ChunkedView&, const ChunkedView&,
                          const ChunkedView&, int64_t) { disabled(); }
InnerGatherBuffers inner_gather_i32(ma_context*, const ChunkedView&, const ChunkedView&, uint32_t,
                                    const std::vector<ChunkedView>&, const uint32_t*, bool) { disabled(); }
MultimapJoinBuffers multimap_join(ma_context*, const ChunkedView&, const ChunkedView&, uint32_t, uint32_t, bool,
                                  uint64_t) {
    disabled();
}
std::optional<PackedJoinKeyPair> try_pack_join_keys(ma_context*, const std::vector<ChunkedView>&,
                                                    const std::vector<ChunkedView>&, uint64_t, uint64_t, bool) {
    disabled();
}
EquivJoinKeys equiv_join_keys(ma_context*, std::vector<Key>&, uint64_t, uint64_t, bool) { disabled(); }
CompactIndexersBuffers compact_unique_lookup(ma_context*, const ma_buffer*, uint64_t, uint64_t, bool, bool) {
    disabled();
}
BufferPtr iota_i64(ma_context*, uint64_t) { disabled(); }
void gather_writable_fixed(ma_context*, const std::vector<ChunkedView>&, const std::vector<uint32_t>&, const ma_buffer*,
                           const ma_buffer*, uint64_t, const std::vector<ma_buffer*>&) {
    disabled();
}
relational::GroupOutput group_sum_codes_i32(ma_context*, const ChunkedView&, const ChunkedView&, uint32_t) {
    disabled();
}
relational::CodePairOutput group_sum_codes2_i32(ma_context*, const ChunkedView&, const ChunkedView&,
                                                const ChunkedView&, uint32_t, uint32_t) {
    disabled();
}
std::pair<ColumnPtr, ColumnPtr> group_sum_i64(ma_context*, const ChunkedView&, const ChunkedView&, bool, bool) {
    disabled();
}
ColumnPtr group_top2_positions_f64(ma_context*, const ChunkedView&, const ChunkedView&, uint32_t) { disabled(); }
relational::ExtremaOutput group_extrema_i32(ma_context*, const ChunkedView&, const ChunkedView*,
                                            const ChunkedView*, uint32_t) { disabled(); }
BufferPtr dense_reduce(ma_context*, const ma_fixed_width_view&, const ma_fixed_width_view&,
                       const ma_fixed_width_view&, const ma_fixed_width_view&, uint32_t,
                       const uint8_t*, const uint8_t*) { disabled(); }
OrderedLayout ordered_layout(ma_context*, const ma_fixed_width_view&, const ma_fixed_width_view&,
                             const ma_fixed_width_view&, uint32_t, uint32_t) { disabled(); }
void correlate(ma_context*, const ma_fixed_width_view&, const ma_fixed_width_view&,
               const ma_fixed_width_view&, const ma_fixed_width_view&, uint32_t, uint32_t,
               uint32_t, BufferPtr&, ma_fixed_width_result&) { disabled(); }
FactorizeBuffers factorize_table(ma_context*, const std::vector<const ChunkedView*>&, uint64_t,
                                 const ma_factorize_options&) {
    disabled();
}
GroupCsrBuffers build_group_csr(ma_context*, const ma_buffer*, uint64_t, uint64_t) { disabled(); }
ColumnPtr eval_group_agg_gpu(ma_context*, const ChunkedView*, std::shared_ptr<const Schema>, uint32_t, bool, bool,
                             uint64_t, uint64_t, const ma_buffer*, const ma_buffer*, uint64_t) {
    disabled();
}
void take(ma_context*, const ma_fixed_width_view&, const ma_fixed_width_view&, ma_fixed_width_result&) { disabled(); }
BufferPtr exclusive_scan_u64(ma_context*, const ma_buffer*, uint64_t, uint64_t, bool) { disabled(); }
void sort_pairs(ma_context*, const ma_fixed_width_view&, const ma_fixed_width_view*, uint32_t, ma_sort_pairs_result&) {
    disabled();
}
BufferPtr invert_permutation(ma_context*, const ma_fixed_width_view&) { disabled(); }
void sort_positions(ma_context*, const ma_buffer*, uint32_t, uint32_t, BufferPtr&, uint64_t) { disabled(); }
BufferPtr histogram(ma_context*, const ma_fixed_width_view&, uint64_t, uint32_t) { disabled(); }
BufferPtr positions(ma_context*, const ma_fixed_width_view&, uint32_t, bool, uint32_t) { disabled(); }
BufferPtr gather(ma_context*, const ma_fixed_width_view&, const ma_fixed_width_view&) { disabled(); }
void symmetrize_coo(ma_context*, const ma_fixed_width_view&, const ma_fixed_width_view&, const ma_fixed_width_view*,
                    uint64_t, uint64_t, uint32_t, ma_coo_result&) {
    disabled();
}
void coo_to_csr(ma_context*, const ma_fixed_width_view&, const ma_fixed_width_view&, const ma_fixed_width_view*,
                const ma_coo_to_csr_options&, ma_csr_result&) {
    disabled();
}
BufferPtr segment_boundaries(ma_context*, const ma_fixed_width_view&) { disabled(); }
void segment_reduce(ma_context*, const ma_fixed_width_view&, const ma_fixed_width_view&,
                    const ma_segment_reduce_options&, ma_fixed_width_result&) {
    disabled();
}
std::vector<std::vector<ArrayPtr>> take(ma_context*, const std::vector<ChunkedView>&, uint64_t, const ChunkedView&,
                                       bool) {
    disabled();
}
Filtered filter(ma_context*, const std::vector<ChunkedView>&, const ChunkedView&, uint32_t, const IntegerPredicate*) {
    disabled();
}
uint64_t filter_count(ma_context*, const ChunkedView&) { disabled(); }
uint64_t count_where(ma_context*, const ChunkedView&, const IntegerPredicate&) { disabled(); }
BufferPtr conjunction_mask(ma_context*, const std::vector<ChunkedView>&, const std::vector<uint32_t>&,
                           const std::vector<ConjunctionTerm>&, uint64_t) {
    disabled();
}
void check_project_input(ma_context*, const ChunkedView&, uint32_t) { disabled(); }
std::vector<ArrayPtr> project_stages(ma_context*, uint64_t, uint32_t, uint32_t, const std::vector<ProjectStageSpec>&) {
    disabled();
}
Filtered filter_expr(ma_context*, const std::vector<ChunkedView>&, uint64_t, uint32_t, bool, const ExprFilterPlan&) {
    disabled();
}
uint64_t count_expr(ma_context*, uint64_t, const ExprFilterPlan&) { disabled(); }
FilterProjectSinkResult expr_filter_project(ma_context*, uint64_t, const FilterProjectSinkPlan&) { disabled(); }
std::optional<AggSinkResult> expr_global_agg(ma_context*, uint64_t, const GlobalAggSinkPlan&) { disabled(); }
std::optional<AggSinkResult> expr_group_agg(ma_context*, uint64_t, const GroupAggSinkPlan&) { disabled(); }
std::optional<AggSinkResult> star_expr_agg(ma_context*, uint64_t, uint64_t, const StarExprAggSinkPlan&) { disabled(); }
bool project_has_fast_f32_path(ma_context*, uint64_t, uint32_t, const std::vector<ProjectStageSpec>&) { return false; }
std::vector<ArrayPtr> combine(ma_context*, const std::vector<ChunkedView>&) { disabled(); }
BufferPtr sort_indices(ma_context*, std::vector<Key>&, uint64_t, uint32_t) { disabled(); }
Inverted invert_permutation(ma_context*, const Rows&, const Schema&) { disabled(); }
} // namespace ma::detail::gpu
