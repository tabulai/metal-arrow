# Polars relational acceleration plan

**Recommendation.** Build a Polars-facing relational library on the existing Arrow and Metal runtime. Start with a complete query that filters a fact table, joins a dimension and aggregates revenue. Deliver both the individual functions and a way to keep their intermediates on the device. Then use the same row positions, key policies and group membership to support general joins, reductions, distinct, sorting and windows. Qualify acceleration against **one optimized stock Polars query** for each workload.

The first release candidate is an opt-in set of eager functions and a composable query path for ordinary Polars frames. Support for unchanged `LazyFrame` queries is a separate integration milestone. The project's v0.1 plan explicitly deferred a Polars engine and general plan compiler. Record the new scope in a Polars architecture decision record before introducing a public execution interface. All timings below described as targets are proposed release criteria. [Existing project scope](implementation-plan-v0.1.md)

## What the project can reuse

| Available today | What to carry into Polars | Work needed |
|---|---|---|
| The Polars adapter has numeric take and filter, integer predicate filters, filter counts, and prepared fused counts. | Its Polars input/output handling, owned snapshots, guarded immutable IPC imports and end-to-end harness. | General relational operations, mixed payloads, expression semantics and fusion across operations. [Polars adapter](../python/metal_arrow/polars.py) |
| The pandas project has explicit Arrow functions for integer filtering, verified unique-right left joins and grouped Int64 sums. A one-payload join can probe and gather directly. | The CPU and GPU lookup machinery, exact uniqueness checks, output construction and grouped reduction. | Polars-specific null, order, dtype and naming policies. The current lookup matches null to null. The current grouped sum drops null keys. [Arrow functions](../python/metal_arrow/relational.py) · [Native ABI](../include/ma_arrow.h) |
| The runtime has chunk tables, scans, stable sort, gathers, run boundaries, CPU factorization, buffer accounting and checked ownership. | Implement new operations using these primitives and compare native CPU with Metal at every stage. | Multi-key Polars equality, stable member positions for duplicate keys, wider payload coverage and bounded output expansion. [Factorization](s1/factorization.md) · [GPU column coverage](s1/gpu-columns.md) |

In pandas, disabling the unique-key join cost 319–413 ms on the repeated 16M-row pipeline. Yet both M4 configurations remained opt-in because 41–42 of 90 latency controls exceeded the limit. In Polars, the snapshot repeat benchmark beat stock in all four processes for every predicate count from 2 through 8 on fresh 16.8M-row inputs. On an existing frame of the same size, only the two-predicate case won in all four processes. These results justify investigating joins first and measuring input lifetime separately. A Polars join speedup still has to be earned. [Pandas qualification](../bench/results/pandas-dropin/r4-m4-max-2026-11-06/README.md) · [Polars snapshot results](../bench/results/polars-poc/m4-max-2026-11-06-owned-snapshot-repeat.md)

## The first query and its acceptance fixture

Use the existing P2 generator's draws, seed, null-mask positions and independent column cuts. Construct ordinary Polars frames directly over those arrays. The binding case has 16,777,216 fact rows and 2,097,152 shuffled unique dimension keys. Separate all-valid dimension keys in the performance fixture from adversarial null and duplicate fixtures. Run the equivalent eager chain as a diagnostic and the following lazy query as the performance incumbent. Both arms must produce the same sorted, materialized DataFrame. [P2 generator](../bench/pandas_dropin/p2_fixture.py) · [Frozen inputs](../bench/workloads/pandas-p2.json)

```python
query = (
    fact.lazy()
    .filter(pl.col("amount") > 0)
    .join(dim.lazy(), on="customer_id", how="left")
    .group_by("region_id")
    .agg(
        pl.len().alias("rows"),
        pl.col("amount").count().alias("valid"),
        pl.col("amount").sum().alias("revenue"),
    )
    .sort("region_id", nulls_last=True)
)
result = query.collect()
```

**Verified reference result.** Stock Polars 1.3.0 and 1.44.2 produced identical rows and schema on this fixture. A separate NumPy dimension lookup, row count and exact integer accumulation agreed for every group. There are 8,116,520 selected fact rows, 128 named regions and one null region. The last row is `(None, 902452, 902452, 1848307749)`. The output types on both tested wheels are `Int64, UInt32, UInt32, Int64`. The SHA-256 of the ordered rows serialized with `json.dumps(result.rows(), separators=(",", ":")).encode()` is `5399541f5aea4f36635c6bd83a1e2351ddc6bb377eb99d3a1b9eb2f0c7e72585`. This verifies the proposed workload, independently of any candidate timings.

Keep two companion queries. One returns the entire enriched table, including unmatched left rows and nullable right payloads. Its timer catches a fast aggregate that conceals expensive or incorrect join materialization. The other drops null regions explicitly and returns the pandas comparison's first-seen group order using a defined source ordinal. Run a separate aggregation fixture with null **values** in surviving rows so row count and non-null count can disagree.

## Function coverage and delivery order

“Merge” has two distinct user-facing meanings here. A pandas-style key merge maps to Polars `join` with explicit join kind and key options. Polars `merge_sorted` interleaves rows from two already sorted, schema-compatible frames and retains duplicates. Give each a separate function, test suite and benchmark. [Polars join](https://docs.pola.rs/api/python/stable/reference/dataframe/api/polars.DataFrame.join.html) · [Polars sorted merge](https://docs.pola.rs/api/python/stable/reference/dataframe/api/polars.DataFrame.merge_sorted.html)

| Family | First delivery | Expansion after the first delivery passes |
|---|---|---|
| Projection, expressions and filtering | Column selection, aliases, typed literals, integer comparisons, Boolean masks, `is_null`, `is_not_null`, conjunction and disjunction. Preserve source row order. | Negation, `is_in`, ranges, column-to-column comparisons, conditional expressions, casts and selected arithmetic. Build a selection vector once for multiple projected columns. |
| Key joins | Single Int64 key, verified many-to-one left and inner, existence-based semi and anti. Allow independent left/right key names. | Duplicate matches, composite keys, right/full joins, cross joins, key expressions, all supported validation modes, key coalescing, suffixes and explicit order policies. |
| Grouping and reductions | Global and grouped `len`, non-null `count`, `sum`, `min`, `max`. Return several aggregates from one grouping. | `mean`, first/last including nulls, `n_unique`, Boolean any/all, variance/std with `ddof`, then exact median/quantile and list aggregation under separate memory gates. Computed keys and multiple measures. |
| Distinct and set operations | `unique(subset, keep, maintain_order)`, duplicate masks, vertical concat and union-all. | Union-distinct, intersection and difference with explicit distinct or multiset multiplicity. Relaxed and diagonal concat add coercion and null filling. Use semi/anti on distinct inputs only when the specified multiplicity permits it. |
| Ordering and merging | Sort/argsort on multiple keys, independent direction and null placement, stable ties where requested, slice/head, `merge_sorted`. | Top/bottom-k with deterministic tie policy when promised, ordered grouped limits and multi-column sorted merge where the installed version supports it. |
| Temporal and inequality joins | Backward/forward as-of on a sorted integer or timestamp key, partitioned by optional equality keys. | Nearest, ties, exact-match flags, tolerances, time units and timezone/calendar behavior. Follow with bounded range and interval joins. General non-equi predicates get a distinct fanout and memory gate. |
| Windows and reshape | Broadcast a grouped aggregate back to rows with `over`. Add grouped cumulative count/sum and shift on an explicit order. | Ranking/ties, bounded rolling and dynamic time groups, explode, unpivot, then pivot with a known output domain. Introduce each once its ordering, output schema and worst-case expansion are specified. |

The first dtype target is nullable Int64 for joins and sums and the existing supported numeric payloads. Next come the remaining integer widths, Boolean, dates and fixed-unit temporal keys. String/binary and categorical keys need exact equality and collision resolution. Admit floating keys and reductions separately once NaN, signed zero, float64 device capability and precision contracts pass. For wide strings, lists, structs, decimals and extension types, first use Polars to gather untouched payloads by native-produced positions. Qualify GPU-native materialization per layout and include every boundary in the timing.

## Architecture and implementation milestones

### M0 — Freeze the contract, incumbent and feasibility budget

Create a versioned Polars workload manifest, stock eager/lazy runners, an independent reference and a capability matrix keyed by operation, options, dtype and Polars version. Pin compiler, macOS, machine, thread count, dependency lock, selected index width, library hash and fixture hashes. Capture stock's optimized plan, output size, conversion and materialization timings, and native lookup/aggregate timings separately. Subtract the measured cost of indispensable imports and exports from the stock time before budgeting kernel work.

**Exit.** Both installed versions reproduce the 129-row fixture. A second developer can regenerate the fixture and oracle without running Metal. Pick a concrete bottleneck. If import plus final materialization already uses the entire speed budget, prioritize projected imports and a resident pipeline before implementing another join kernel.

### M1 — Publish the Polars contracts and add row-position primitives

Start with explicit `metal_arrow.polars` functions. Proposed interfaces include `join(left, right, on=..., how=..., execution=...)`, `group_agg(frame, by=..., aggs=..., execution=...)`, and `merge_sorted(left, right, key=..., execution=...)`. Define a small typed aggregate specification with input, operation and output alias. Preserve the existing `filter_where` and prepared-count APIs. An optional plan/session accepts declared operations and exports a real Polars DataFrame at `collect()`. Specify which errors are semantic errors, when an explicit GPU call reports an unsupported capability, and when an opt-in automatic route delegates to stock.

Represent each selected row with an ordinal into a specific input, each outer-join pair with separately nullable left/right ordinals, and each group with a representative row plus offsets into its member ordinals. Preserve all positions for a repeated key. Preserve payload names, column order, validity and dtypes on gather. Add versioned native options for key equality, null groups and ordering. Keep the existing pandas entry points and semantics stable. Use the small native CPU reference as a debugger throughout.

For example, the intended eager call sequence below uses an explicit aggregate specification and ends at a normal Polars DataFrame. These are proposed signatures. Prove ordinary join semantics first, then provide prepared-dimension reuse through a separate handle. Preserve the existing meaning of `execution="auto"` on the shipped adapter. Give any new cost-based routing an explicit policy and a per-operation disable switch.

```python
selected = mapl.filter_where(fact, "amount", ">", 0, execution="gpu")
enriched = mapl.join(selected, dim, on="customer_id", how="left", execution="gpu")
totals = mapl.group_agg(enriched, by=["region_id"], aggs=[
    mapl.Aggregate("len", alias="rows"),
    mapl.Aggregate("count", "amount", alias="valid"),
    mapl.Aggregate("sum", "amount", alias="revenue"),
], execution="gpu")
result = totals.sort("region_id", nulls_last=True)
```

**Exit.** Differential tests cover empty sides, null-only keys, filtered slices, independent chunk cuts, mismatched schemas and duplicate output names. Verify the old native library still works for previously supported calls. Run the pandas relational and original Polars adapter suites.

### M2 — Ship the dimension joins and grouped aggregates separately

Extend the existing unique-key lookup with per-join null matching and validation. Verify uniqueness during every ordinary import, including when the probe is empty if stock validates. If duplicates disqualify the fast path, route an ordinary `m:m` request to a general implementation or stock. A user-requested `m:1` violation receives stock's error. Reuse the direct payload gather for one projected right Int64 column. Reuse the indexer for multiple payload columns, including a Polars gather when appropriate. Semi and anti joins emit a left selection without allocating a pair per matching right row.

Extend grouped sum to retain Polars' null group. Introduce shared labels for row count, valid count and multiple measures. Carry an observed flag, valid count and typed aggregate state so an empty input, an absent group, an all-null group and a legitimate zero are distinguishable. Keep group creation order and within-group row order separate. Share labels before adding specialized reduction kernels.

**Exit.** The materialized join and aggregation separately match stock in schema, values and promised order. Verify actual GPU work, all nullable payloads and total copy bytes. At this point publish explicit functions as experimental, with measured per-operator envelopes.

### M3 — Fuse the star query and qualify the first release candidate

Execute the M0 query in one native session. Project and snapshot just `amount`, both `customer_id` columns and `region_id`. Measure three successive changes.

1. **Resident composition.** Pass native result handles from filter to join to group and export only the final 129 rows. This isolates the benefit of removing intermediate Polars/Arrow frame construction.
2. **Predicate and probe.** Evaluate the amount predicate while probing the verified dimension. Emit selected row IDs only if a later consumer needs them. An unmatched selected fact contributes to the null group in a left join.
3. **Probe and reduce.** Accumulate row count, valid count and revenue using the dimension group ID. Compare dense group accumulators with partitioned reduction under skew. Carry presence separately from the numeric state and test overflow at the result dtype. Use the materializing path whenever payload rows or row order are observable.

Benchmark each change alone and in combination, including the cost of the uniqueness proof and the final sort. Give reusable dimensions an explicitly owned `prepare_dimension` handle with close/release. Report its build, break-even reuse count, and peak memory separately. An ordinary mutable frame gets fresh validation/import on each public call.

Initially let Polars sort the small final frame and charge that step to the candidate. For dimension lookup, compare a bounded dense array for compact integer domains with the general hash path. Base the decision on range, distinct count, projected bytes and skew. For a prepared index costing B to build with query time P, report the first measured reuse count k for which B + kP beats k ordinary queries. If P already exceeds the incumbent, report that there is no crossover in that regime.

**Exit.** Stock Polars and an independently composed materializing route agree with the fused result and intermediate oracles. A route-disabled replay identifies where the gain comes from. If only the prepared dimension wins, ship that explicit API with its measured break-even and keep ordinary automatic routing disabled.

### M4 — Implement general equijoins and exact output planning

Build a CPU reference for inner, left, right, full and cross joins with arbitrary multiplicity. Implement a stable sort/range GPU baseline using key plus source ordinal. Store all member positions. For right keys `[7, 9, 7]`, a left `7` must match positions 0 and 2. Add a hash/partitioned implementation only when profiles justify it. Verify full keys after hash matches and expose the choice of build side in diagnostics.

Count matches per row, compute checked wide prefix offsets and emit row-ID pairs into bounded ranges. For inner joins, expected cardinality is the sum of `left_frequency × right_frequency` over matching keys. Add unmatched rows for each preserved side of an outer join. Null-key contributions follow the active null policy. Cross joins use checked multiplication. Check index-width fit, pair bytes, output validity and variable-width payload bytes before committing allocations. Tile heavy duplicate runs, track matched build rows for right/full output, and preserve the promised order across tiles. A tiny final aggregation can bypass pair materialization only with a multiplicity-preserving proof.

**Exit.** Scattered duplicates, all-to-all single-key joins, nulls on either side, skew, zero matches and near-overflow cardinalities pass. A budget rejection leaves no partial output or leaked allocation. Validate a mixed-payload outer join including synthesized null columns. Benchmark per input row **and** per emitted row so radically different fanouts remain visible.

### M5 — Extend the type system, set operations and ordered execution

Implement a shared composite-key encoding with validity **per component**. Distinguish `(null, 1)`, `(null, 2)` and `(1, null)`. Remap differing categorical dictionaries or compare logical values. Validate string lengths and bytes after hashes. Preserve logical temporal units. Use those policies for joins, grouping and distinct with operation-specific equality where Polars differs. Reuse one group-membership computation for duplicate detection, grouped aggregates and window broadcasts.

Implement stable multi-key sorting, distinct keep policies, vertical union and merge of sorted inputs. Keep original ordinals available for first/last, ties and group-order restoration. Add top-k and partial selection against full sort on low and high k. Evaluate a Polars-native gather for wide variable-length payloads before writing full GPU scatter support.

**Exit.** Type-and-order conformance passes independently for each admitted operation. Publish a matrix showing which keys run on Metal, which payloads can pass through, which options are delegated and which Polars versions expose them.

### M6 — Temporal joins, range joins and analytical windows

For as-of joins, build or verify sorted per-group ranges, then apply lower/upper-bound search or segmented merge. Qualify backward, forward and nearest separately. Include duplicate timestamps, empty groups, exact matches, tolerance endpoints, tie direction and out-of-range timestamps. Include any required sorting in end-to-end timing. For band and interval joins, select an equality partition and sorted bounds or an inequality join algorithm. Count the output before expanding, with adversarial intervals that overlap every row.

For `over`, rolling and dynamic groups, define partition identity, window order, frame boundaries, null treatment and scatter back to source order before adding kernels. Rolling extrema and means can share boundaries but require different state. Test calendar intervals through daylight-saving transitions separately from fixed-duration windows. Treat pivot, list aggregation and explode as output-expanding operations with their own size and schema contracts.

**Exit.** Ship independently qualified operator families. Data-dependent temporal/reshape outputs that exceed an admitted memory budget delegate before GPU execution where delegation is safe. Large-index support, disk spilling and general out-of-core execution each require their own design and qualification.

### M7 — Integrate with lazy Polars and release per capability

Pursue two paths in parallel after M1. The deliverable under our control is explicit composition with typed, projectable inputs and one terminal materialization. Investigate a versioned route from an **unchanged** Polars lazy query to a supported relational subtree. Require a stable public or upstream-agreed integration surface, a declared schema, supported expressions and evidence that projection, predicate and slice pushdown survive. Use optimizer text only for diagnostics. A Python batch callback requires proof that results compose across batches. Grouping, distinct and most joins require global state. Polars' documented expression plugins and NVIDIA/cuDF GPU execution have different roles. [Polars optimizer](https://docs.pola.rs/user-guide/lazy/optimizations/) · [Expression plugins](https://docs.pola.rs/user-guide/plugins/expr_plugins/) · [Batch callback contract](https://docs.pola.rs/api/python/stable/reference/lazyframe/api/polars.LazyFrame.map_batches.html) · [GPU execution](https://docs.pola.rs/user-guide/lazy/gpu/)

For admitted execution, publish an explain/debug report with projected columns, algorithm, rejected options, copies, reusable state and synchronization boundaries. Compare whole-query delegation with one measured CPU/GPU boundary. Nodes with side effects, Python UDFs, dynamic output schema or an unsupported expression stay on stock by default. Fallback must preserve errors, avoid re-executing side effects and release native resources before retry. Explicit forced-GPU execution identifies the first unsupported operation. Calibrate automatic routing offline on each qualified host and version using cheap signals available at execution time, including row count, projected width, layout and prepared state. Charge any required scan for uniqueness, selectivity or key range to the candidate. Delegate when plausible fanout or import cost exceeds the qualified range.

**Exit.** Allowlist exact host/version/operator combinations that pass. Provide a per-route disable switch. If a stable lazy bridge is unavailable, release the explicit library on its own merits and keep ordinary `LazyFrame.collect()` under Polars' control.

## Semantic and systems test plan

| Risk | Required examples and oracle |
|---|---|
| Selection or optimizer changes the answer | Test nullable Boolean truth tables, scalar mask broadcast, empty masks and conjunctions/disjunctions with null operands. `filter` retains only true rows. Distinguish a predicate applied after a left join from the same predicate pushed onto its right input. Validate both on unmatched rows before allowing a rewrite. |
| Join semantics change across versions | On the installed wheels, 1.3.0 exposes `join_nulls` and 1.44.2 exposes `nulls_equal` plus ordering options. With repeated null keys, null matching disabled and `validate="m:1"`, the older version raised and the newer one accepted a zero-match inner join. Freeze each version's result/error, options and available methods. Test coalesced keys, suffix collision, expression keys and full-join unmatched rows. [Join API](https://docs.pola.rs/api/python/stable/reference/dataframe/api/polars.DataFrame.join.html) |
| Wrong aggregate values or schema | Test `len` vs `count` vs `n_unique`, all-null sums, means with zero valid rows, null groups, representable limits, signed/unsigned promotion, NaN and ±0. Distinguish grouped empty output from an ungrouped aggregate over empty input. In these wheels small integer sums widen to Int64 and the normal index type is UInt32. Match actual output schema and exception class. |
| Order and multiplicity | Exact row/column equality when order is promised. For unspecified group/join ordering compare multisets of full rows **with multiplicity**. Test every exposed keep/order mode, stable ties, null placement, and within-group first/last/list order. A sort in the business query belongs inside both timers. |
| Layout and lifetime | Independently chunked keys and payloads, empty chunks, offset slices, bitmap bit offsets, names, categorical domains, nested/null payloads and released producers. Mutate a writable NumPy/Arrow value and validity after a call and between calls. Test retained result, context close, fork and concurrent contexts. Cache only proven immutable buffers or owned snapshots, including all metadata used in the proof. |
| Capacity and failure | The present GPU lookup has fewer-than-2³² rows per side. Test arithmetic near and across that boundary without allocating fictitious frames. Budget persistent inputs, scratch, index pairs, validity, payload and retained output. Check CPU/GPU errors and rollback at allocation boundaries. Only fuse waits where status and exact sizing permit it. [Storage contract](s1/storage-cpu-foundation.md) · [Host-planned outputs](adr/0005-chunk-tables-and-host-planned-outputs.md) · [Proposed fusion rules](adr/0009-route-composition-and-command-buffer-fusion.md) |

Generate randomized small cases and shrink failures to replayable fixtures. Include metamorphic tests for splitting/rechunking, CPU vs Metal, fused vs unfused, and partitioned vs single-pass execution. Use a simple independent implementation for joins and aggregations plus pinned stock Polars as the compatibility oracle. Audit input/output schema, nulls, exact integer values, row order where required and every materialized column. Define per-operation float tolerances and reproducibility before admitting floating reductions. Run native validation layers, ASan/UBSan, targeted TSan and the existing pandas/Polars suites.

## Benchmark program and release decision

| Workload | What it qualifies |
|---|---|
| Star query above, plus full enriched table | Ordinary end-to-end benefit, projected vs wide output, cost of producing the null bucket, value of fusion versus separate calls. |
| Duplicated fact-to-fact join | Uniform, Zipf and one-hot keys with 0%, partial and complete overlap. Exercise 1:1, 1:m and m:m. Separate output size from input size. |
| Sessions and market ticks | As-of by entity, sorted and unsorted input, repeated timestamps and several tolerances. Compare against stock `join_asof`. [As-of API](https://docs.pola.rs/api/python/stable/reference/dataframe/api/polars.DataFrame.join_asof.html) |
| Distinct and multi-aggregate | 1, 128, √N and near-N distinct groups, null-heavy and skewed keys, several measures. Compare one stock `group_by().agg(...)` with one native grouping. |
| Wide analytics and scan | Numeric and string payloads, select 2 of 40 columns versus returning all 40. Add a Parquet scan with row-group pruning to test the cost of a lost pushdown. For this arm start the timer at scan execution. |
| Regression controls | Empty to 64K rows, 1M, 4M, 16M and a budgeted 64M scaling case. Cover all/none/rare matches, warmed and post-idle calls, prepared vs ordinary inputs, retained outputs and each routing threshold at T−1/T/T+1. Retain existing take/filter/fused-count benchmarks. |

**Comparison arms.** Run stock eager, stock optimized lazy, the current adapter where it can express the operation, explicit native CPU, forced Metal, and the candidate with its actual routing. Benchmark stock streaming separately for scan and memory-limited workloads when supported. Time from ordinary Polars input to a materialized Polars result, including import, conversion, uniqueness/sortedness checks, device work, waits, export and result assembly. For first process use, include adapter initialization. Report warm pipelines with independent fresh buffers, existing mutable frames, retained outputs, and explicitly prepared immutable dimensions as separate regimes. Charge preparation to the first use and show the measured reuse crossover.

**Proposed release gates to freeze in M0.** For default routing, require at least 1.25× median speedup on the 16M star workload against stock optimized lazy in both first-process and repeated ordinary-frame runs. Require the simultaneous 95% lower confidence bound to exceed parity and a gain over any viable incumbent adapter. Use at least 20 randomized paired process blocks per binding cell, block-wise bootstrap and prespecified correction across gating contrasts. Keep p50 and p95 regression upper bounds within 1.10× stock on small, threshold and idle controls. An explicit operator can remain available while automatic routing is held. A **2×** star-query speedup and a win with wide payloads are stretch goals.

Start from the pandas P2 **proposed** 16M ceilings of 8 GiB native-accounted memory and 16 GiB process footprint. Freeze or revise them against stock measurements before candidate tuning. Budget high-fanout output cases separately. Record host footprint and native charges independently, projected and copied bytes, output rows/bytes, hash/range table size, dispatches, command buffers, device time, host waits and fallback reasons. Ablate each new operator and each fusion. Preserve raw samples, exact input/output hashes and source/library provenance.

Target M4 Max and M1 Ultra, using pinned Polars 1.3.0 and 1.44.2 as the initial compatibility endpoints. A method missing from an older version gets an explicit matrix entry. Qualify additional minor versions before enabling automatic routes there. Report unavailable hosts as unqualified. A single-machine or prepared-only win can qualify a correspondingly narrow opt-in pilot.

## Staffing, sequencing and first pull requests

Planning estimate with two native/runtime engineers, one Polars/benchmark engineer and access to both Macs. Re-estimate after the first stock profiles and again after the general join memory gate.

| Target window | Engineering deliverable | Decision |
|---|---|---|
| Weeks 1–2 | M0 contracts, manifest, oracles and costs. Run the lazy-integration feasibility spike alongside the first native design. | Set the first query’s time budget and decide whether a public lazy integration is feasible. |
| Weeks 3–6 | M1–M2 eager functions. One native lane owns joins and indices, one owns groups and reductions, the adapter lane handles semantics, baselines and packaging. | Demonstrate exact materialized join, aggregate and composed CPU/GPU results. |
| Weeks 7–10 | M3 resident/fused pipeline, ablations, ordinary and prepared inputs, two-host pilot qualification. | Promote only qualified cells or publish the narrower explicit API. |
| Weeks 11–18 | M4 duplicate joins, full-join outputs, admission and skew tests. Extend M2 semi/anti to additional key types as M5 lands. Start M5 distinct and sorting as key policies stabilize. | Release general equijoins by supported type, mode and payload. |
| Months 5–8 | Wider types, temporal/range joins, windows, scan workloads and staged lazy integration. | Qualify each family separately. Budget spilling, arbitrary expressions and broader planner integration as follow-on projects. |

**First three pull requests**

1. **Workload and oracle.** Add a proposed `bench/workloads/polars-relational-star.json`, direct Polars fixture producer and stock eager/lazy runners. Check the 129 rows and hash above, the full joined table and the explicit drop-null variant. Publish a baseline with phase timings and peak memory.
2. **Null-aware unique join.** Define additive join options in `include/ma_arrow.h`, extend `src/column/relational_join.cpp` and the GPU lookup, and add `join` for one Int64 dimension in `python/metal_arrow/polars.py`. Include nonmatching nulls, the version-dependent validation case, duplicate fallback and unmatched payload validity. Keep the pandas ABI tests green.
3. **Grouped states and first composition.** Add null-group retention and shared row/valid/sum state in `src/column/relational_group.cpp`, expose `group_agg`, and run the first query with explicit operator boundaries. Compare with stock before choosing whether to remove an import/export boundary, fuse probe and reduce, or change the lookup algorithm. The highest-priority optimization is the one that saves time on the complete query.
