# Polars relational coverage

Metal Arrow provides explicit Polars operations and an opt-in lazy engine.
Its most developed end-to-end path is an integer fact/dimension query.
Select [MetalEngine](polars-engine.md) to route that lazy query on Polars
1.44.2. Calling `prepare_polars()` initializes the native context.

## Available operations

| Family | Explicit adapter support | Main limits and delegation |
|---|---|---|
| Positional selection | `take` with negative and null indices | Eager numeric Series/DataFrames: signed/unsigned 8–64-bit integers and Float32/Float64. |
| Filtering | Boolean `filter`; integer-scalar `filter_where` with six comparisons | Materialized payloads must be numeric. Null predicates are dropped. Scalar-mask broadcasts use Polars. No general expression compiler. |
| Counting | `filter_count`, `count_where`, reusable `prepare_count_where`, fused batches of predicates | Only the selector/key is imported, so unrelated payloads may have any dtype. Batched counts are independent predicates on one integer key, not a general compound filter expression. |
| Key joins | `join(..., how="left" | "inner" | "semi" | "anti")` | One equally named Int64 key on each side. Native semi/anti membership accepts duplicate right keys. Native left/inner lookup requires unique matchable right keys; duplicate builds use stock Polars for default/`auto`, while forced CPU/GPU reports unsupported. |
| Grouped aggregation | `group_agg` with `Aggregate("len")`, `Aggregate("count", column)`, `Aggregate("sum", column)` | One Int64 grouping key and one Int64 measure per call. Retains one null-key group and first-seen group order. No min/max/mean or multiple measures yet. |
| Fused star query | `fused_star_agg`; reusable `prepare_dimension` | Metal-only specialization: amount above a scalar threshold, unique-dimension left join, then region row count/non-null count/sum. Four Int64 inputs and a fixed result shape; not arbitrary operator fusion. |
| Distinct, set operations, sorting and sorted merge | No dedicated Polars adapter APIs | Lower-level Arrow/Metal selection and sorting primitives are available, but that does not establish Polars-level semantic coverage. |
| Temporal joins, windows and reshape | Not implemented in the Polars adapter | As-of/range joins, `over`, rolling/dynamic groups, ranking, pivot and explode remain separate work. |
| Lazy execution and routing | `MetalEngine` can execute the fused star query from ordinary lazy expressions | Synchronous collection of a specific in-memory plan on Polars 1.44.2. Other plans run with Polars. |

`execution=None` selects Metal when a Metal context is available, otherwise
native CPU. Explicit `execution="auto"` currently follows the native AUTO
policy, which selects CPU. It is not an adaptive performance router. The fused
star and prepared-dimension APIs require Metal.

## Join contract and native work

The native join paths snapshot the two key columns. Left/inner lookup checks
uniqueness across the whole build side, including keys that no left row probes.
With `nulls_equal=False`, null keys do not match and repeated right nulls do not
violate that check. With `nulls_equal=True`, null can match null and a repeated
right null disqualifies the unique-key left/inner route. Semi/anti membership
accepts duplicates, including repeated right nulls under either null policy.
Repeated left keys are supported and keep their multiplicity.

All four modes preserve left-row order. Inner joins retain a matched row even
when every right payload is null. Semi joins return matching left rows only;
anti joins return unmatched left rows only. Semi/anti never import right
payload columns or apply right-column suffix collision checks.

A left join with one Int64 right payload can gather that payload inside the
native lookup. Other left layouts and all inner joins use native right-row
positions followed by Polars payload gathering. Semi/anti produce a non-null,
packed Boolean membership mask directly in native CPU or Metal code and use
Polars to filter the left frame; anti inverts that mask. Mixed and nested
payloads therefore need not have a GPU-native scatter implementation. This is
GPU key lookup with host materialization, not an entirely GPU-resident join.

For left/inner joins, default/`auto` execution delegates duplicate builds to
stock Polars for the correct expanded multiplicity. Forced execution rejects
those builds. Older Polars inner fallback uses a temporary left ordinal and a
stable sort to preserve the same left-order contract. Semi/anti return each
qualifying left row once, regardless of the number of right matches, without
that fallback. CPU uses a presence bitmap for compact signed ranges; Metal
uses one for keys in `0..build_rows-1`. Other domains use native sorting and
search. Metal performs both stages on the GPU.
Semi/anti require a native core exporting the membership operation and report
unsupported when paired with an older core that lacks it.

`validate="m:1"` follows the installed version's rules. Both qualified versions
(1.3.0 and 1.44.2) reject that validation mode for semi/anti. Older inner-join
validation involving ignored right nulls can depend on the actual probe size,
so that case validates the actual key frames with Polars before native lookup.
This work belongs in end-to-end timings.

## Remaining breadth

The main gaps are native duplicate-expanding joins, right/full/cross joins,
independent left/right key names, composite and string/categorical/temporal
keys, richer aggregates and multiple measures, distinct/set operations,
ordering/`merge_sorted`, temporal joins, windows, and additional lazy plans.
Grouped Int64 sums wrap on overflow; floating-point aggregation and its
precision/NaN contract are not covered by the grouped API.

Duplicate-tolerant membership is now available for semi/anti joins without an
Int64 position output. General inner/outer duplicate joins still need
checked output cardinality, pair offsets and memory admission before rows are
materialized. Grouped min/max and multiple measures are a separate expansion.

## Evidence and scope

The adapter is tested on Polars 1.3.0 and 1.44.2. Tests cover admitted null
policies, chunking/slices, ordering, dtype/schema preservation, mutation,
ownership, validation errors and actual native dispatch. Startup, selection,
counts, imports and lifecycle tests also contribute to the test total; that
total is not a measure of relational feature completeness.

The long-running star-query benchmarks establish performance for a narrow
integer workload, including its null-region group. More repetitions, fresh
frames and startup studies strengthen that evidence without adding operator
coverage. Join benchmarks must materialize the complete result, charge
imports and host gathering, and state the ordering contract used for stock
Polars. A speedup on one admitted shape is not a promise for every join.
The [duplicate-membership comparison](../bench/results/polars-relational/m4-max-2026-11-07-duplicate-membership.md)
includes startup and imports against PR #27 and stock, with unique-key, null-equal
and sparse-key controls. Native duplicate support expands coverage; some small
and sparse workloads remain slower, including unique-key repeat regressions
against PR #27 on Polars 1.44.2.
The [subsequent import/filter investigation](../bench/results/polars-relational/m4-max-2026-11-07-membership-import.md)
did not qualify a fix for that regression. It preserves the exact PR #28
runtime, including native duplicate-key membership. The import prototype's
16M gains did not offset failed 1M and duplicate guards; direct per-column
materialization also lost at 16M. That investigation added benchmark evidence, not
relational coverage or an adopted performance change.

The [direct-stream and single-submission follow-up](../bench/results/polars-relational/m4-max-2026-11-08-membership-batch.md)
reduces dense GPU membership to one command buffer, with unchanged duplicate
and null semantics. Its 1M/16M comparison against PR #28 and stock Polars includes
startup, fresh key snapshots and full materialization on both versions.
All 16 duplicate guards pass, but none of the four unique-key restoration
targets passes. The prototype improves most measured calls and sustained 1M
throughput; it does not resolve the original first/repeat regression.
The default implementation remains PR #28's, with the prototypes and complete
results preserved for reproduction.

See the [join implementation](../python/metal_arrow/_polars_join.py),
[grouped API](../python/metal_arrow/_polars_group.py),
[adapter](../python/metal_arrow/polars.py), and
[benchmark index](../bench/results/README.md) for exact contracts and results.
