# Pandas readiness review — 2026-10-23

The latest S1 work is sufficient for explicit pandas GPU selection and numeric
sorting experiments. It is not yet a pandas backend. This review inspected the
current native APIs, routing and ownership code, tests, contracts and recorded
benchmark evidence, then exercised the new pandas examples on the local M4 Max.

## Improvements relevant to consumers

| Improvement | Practical consequence |
|---|---|
| Owned Arrow snapshots, independent exports, exact schemas and independently chunked tables | Pandas metadata, timezones and dictionaries can accompany native row operations without requiring one common chunk layout |
| Faster CPU take/filter/combine | A credible fallback and comparison baseline; the old 9–180x GPU/CPU ratios refer to an earlier, much slower CPU implementation |
| GPU raw primitives and column/table selection, sort and inversion | Real Metal computation is available behind explicit GPU requests; counters distinguish it from CPU computation on shared Metal storage |
| Per-context buffer reuse and admission accounting | Repeated resident operations can avoid new allocations; live exported arrays retain storage and delay reuse |
| Factorization and dictionary encode/decode | Useful pandas/graph groundwork, currently CPU-only; categorical ordering still requires adapter semantics |
| Histogram, gather, segment and COO→CSR construction | Broadens the shared foundation for metal-graph; integer GPU reductions do not imply a general pandas groupby or float64 arithmetic backend |

The construction report records byte-level parity with metal-graph's build.
GeoArrow schemas and fixed-width coordinate payloads benefit from the storage
and selection foundation, but GPU selection over variable-width/list geometry
trees and a production mlx-geospatial adapter remain later work.

## Findings and changes in this review

1. **Empty categorical results need adapter metadata.** A table stream emits no
   batches at zero rows, so its schema cannot supply the dictionary's category
   values. The new pandas tests reproduced lost categories on empty take/filter
   results and empty inputs. The example bridge now carries empty pandas
   templates across row operations, including zero-chunk outputs. It also keeps
   empty Arrow-backed Boolean masks explicitly Boolean. Native stream behavior
   is unchanged.
2. **Pandas index and ordering semantics need explicit coverage.** Physical index
   columns are selected with every row operation; tests cover nondefault labels,
   duplicates and numeric MultiIndex. Mask indices must match exactly. Sort
   examples use numeric/temporal keys; pandas categorical code ordering must not
   be replaced by Arrow dictionary value ordering.
3. **Historical evidence was described as current.** The column-route document
   said its recorded hashes matched the tree, despite later changes. That
   statement is corrected. New examples record and recheck current source and
   library hashes, include sorting's final gather, fail on pandas disagreement,
   and time result destruction consistently outside each comparison.
4. **Pipeline cache insertion was not exception-safe (fixed below).** In
   [`metal_compute.cpp`](../../src/runtime/metal_compute.cpp), `pipeline()` owned a
   retained `ComputePipelineState*` after `newComputePipelineState`, but had no
   RAII guard before mutex acquisition and `state.pipelines.emplace`. An exception,
   particularly host allocation failure during insertion, could leak the new
   pipeline. The fix keeps a releasing owner until successful cache transfer.
   This is a source-review finding, not a fault-injected reproduction; the
   native implementation was not changed in this examples task.

## Validation and remaining work

- At review time, the Metal-enabled native suite: **32/32 passed**, including Metal API and
  shader validation configurations.
- At review time, the S1 Python suite: **137/137 passed**, including **15 new pandas tests**.
  The new tests poison unwritten output, assert GPU dispatch for nonempty work,
  check CPU/AUTO do not dispatch, and verify exports after native teardown.
- Against the CPU-only library, the new suite has **3 passes and 12 explicit
  GPU skips**. Skips are not GPU qualification.
- Initial S0 rerun: 82 tests passed, but the graph class failed setup before seven
  additional tests could run; its build-provenance record needs refreshing after
  the sibling source changed. These
  S1 passes do not supersede the historical S0 evidence or qualify a release.

See the [runnable examples](../../examples/README.md) and
[fresh measurements](../../bench/results/pandas-showcase/README.md). All new
measurements are local M4 Max, with warmed processes and fixed synthetic inputs.
The latest GPU additions have not been qualified on the second Mac by this task.

The next pandas work should prioritize the explicit adapter's index/category
contract and reducing repeated import/export costs, then measure size-dependent
routing with real workflows and multiple input distributions. General pandas
method interception, string/list GPU routes and CPU/GPU threshold claims should
wait for their own semantic and end-to-end evidence.

## Follow-up fixes — 2026-10-23

Both outstanding review issues are resolved locally:

- The runtime now holds each newly created pipeline in a releasing RAII owner
  through capability validation, mutex acquisition and cache insertion. Only a
  successful insertion transfers ownership to the cache; duplicate candidates
  and exceptions release it. A new native regression injects map allocation
  failures and checks recovery, existing entries and eight concurrent duplicate
  insertions. Fault injection uses test pipelines through the production cache
  helper; the normal and Metal-validated GPU suites exercise real pipelines.
- The existing isolated graph builder refreshed and verified provenance against
  the current sibling checkout. This exposed a stale boundary probe: external-ID
  properties now allocate temporary int64 arrays. The probe now inspects the
  retained uint32 endpoint snapshots and verifies their values and independence,
  preserving the correct 40-byte copy count. Its regression rejects accesses to
  those lazy properties. All seven previously blocked graph tests now pass.

Fresh validation passed **33 Metal native tests**, **20 CPU-only native tests**,
**137 S1 Python tests** and **89 S0 Python tests**, with no skips. The pipeline
cache and GPU primitive tests also passed ASan/UBSan. The S1 graph oracle was
rebuilt against the same sibling revision before testing. See the
[follow-up evidence](../../bench/results/review-fixes-2026-10-23/README.md).
These results are local M4 Max correctness evidence; the historical benchmark
and S0 closure records retain their original hashes and scope.
