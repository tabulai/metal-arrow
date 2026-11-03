# Implementation progress

## 2026-10-23 — Remaining pandas review fixes

The [pandas readiness review](s1/pandas-review-2026-10-23.md) follow-up fixes
pipeline-cache exception safety and restores the blocked S0 graph validation.
Newly created Metal pipelines stay under RAII ownership until cache insertion
succeeds. Regression coverage injects cache allocation failures and races eight
duplicate insertions, checking that failed candidates are released and the
cached winner remains alive.

The graph consumer was rebuilt with the existing provenance checks. Its
external-ID properties now materialize temporary arrays, so the boundary probe
was updated to inspect retained uint32 endpoint snapshots. It still verifies
40 copied bytes and now rejects lazy-property reads in its regression. The S1
graph oracle was also refreshed against the current sibling checkout.

Local validation passed 33 Metal native tests, 20 CPU-only native tests,
137 S1 Python tests and all 89 S0 Python tests, with no skips. Focused pipeline
cache and GPU primitive tests also passed ASan/UBSan. The
[new evidence record](../bench/results/review-fixes-2026-10-23/README.md)
preserves the initially exposed probe failure and the successful reruns;
historical closure and performance reports are unchanged.

## 2026-10-23 — pandas GPU examples and readiness review

Three [checkout examples](../examples/README.md) exercise forced-GPU table take,
nullable-mask filter and stable multi-key sort followed by gather. Both pandas
nullable and Arrow-backed frames are checked exactly against pandas, including
index labels, dtypes, categories and timezones. Execution counters prove GPU
dispatch; CPU/AUTO controls prove shared Metal storage alone is not GPU compute.

The 15 new tests found empty-result category loss through zero-batch streams.
The example bridge now carries empty pandas metadata templates and preserves
the type of empty Arrow Boolean masks. This does not change the native stream
contract or introduce a production pandas API.

[Fresh M4 measurements](../bench/results/pandas-showcase/README.md) include
input snapshots and conversion back to pandas. At one million rows, sort round
trips are 2.33x faster for Arrow-backed dtypes and 1.99x for nullable dtypes in
these fixtures. Take/filter are faster resident but slower end to end. At 1,024
rows all three GPU examples lose. These warmed, five-sample synthetic runs do
not establish general speedups or AUTO thresholds.

Validation: 32/32 native Metal-enabled tests and 137/137 S1 Python tests pass.
The new suite against the CPU-only library has 3 passes and 12 GPU skips. S0
passes 82 tests; graph setup still fails on stale build provenance before seven
tests can run. The [review](s1/pandas-review-2026-10-23.md) also identifies a
remaining pipeline-cache insertion exception-safety issue. No native runtime or
GPU kernel was changed in this task. S1 remains in progress.

## 2026-10-22 — S1 construction and segment primitives; metal-graph CSR build

Seven raw primitives, each with a native CPU route and a forced-GPU route, give
the S1 gate's construction and segment operations
([contract](s1/construction.md), [ADR 0006](adr/0006-segments-and-csr-construction.md)):

- `ma_cpu_histogram`: 4- or 8-byte counts; the GPU merges a SIMD group's
  equal keys into one atomic add.
- `ma_cpu_sort_positions`: stable ascending or descending positions, 4- or
  8-byte; descending complements each radix digit on both routes.
- `ma_cpu_gather`: unsigned 4/8-byte indices.
- `ma_cpu_symmetrize_coo`: metal-graph's undirected storage order, with input
  ids and an entry limit.
- `ma_cpu_coo_to_csr`: a stable counting fill on the CPU, a stable radix order
  on the GPU; row-before-column first-failure reporting.
- `ma_cpu_segment_boundaries`.
- `ma_cpu_segment_reduce`: exact 128-bit integer sums with min/max,
  `min_count` and nulls on both routes; float32/float64 sums on the CPU along
  one positional 64-block pairwise tree. GPU float sums wait for a recorded
  subnormal probe on both reference machines.

`ma_sort_order` moved to `ma_runtime.h`. Composed with the existing inversion,
the primitives reproduce metal-graph's `Graph::build`: permutations, canonical
edge list and ids, OUT CSR with weights and edge ids, and a directed graph's IN
CSR. An opt-in suite compares them byte for byte with `Graph::build`, linked in
an out-of-process oracle from the metal-graph checkout (08daf25, linked sources
committed), on both routes. That covers 234 subtests: empty and isolated
vertices, self-loops, duplicates, ties, tile-boundary sizes, a hub past
`MG_BIN_HUGE_MIN`, one and many threads, rejected endpoints and weights alone
and mixed, and overflowing out-weight sums.

Findings:

- **Review, round 1.** A read-only multi-agent review confirmed 13 findings
  (nine distinct issues), all fixed:
  - **CPU and GPU disagreements:** the CPU raised `MA_EOVERFLOW` for a segment
    that `min_count` makes null, and the GPU did not; null segments are now
    exempt on both routes. The GPU checked values alignment after its data
    checks.
  - **CPU bug:** a 4-byte row key of `0xFFFFFFFF` wrapped in the CSR cursor
    index when `num_rows` exceeds 2^32.
  - **Check order:** the GPU reserved per-segment scratch before reading the
    order flag.
  - **Composition:** it missed metal-graph's post-CSR out-weight-sum check (now
    host step A2: exact sequential float32 sums where a bound cannot rule out
    overflow), and reported a weight error where metal-graph reports the first
    failing edge's endpoint.
  - **Tests and docs:** test gaps, and header text.
- **Review, round 2.** Twelve findings, eleven confirmed by both verifiers;
  all addressed:
  - GPU symmetrization now checks endpoints and the entry limit from two words
    before any tile scratch.
  - Independent float-sum accuracy tests check the γ_k bound against exact
    rationals, with every case the S0 freeze lists.
  - The benchmark reports GPU times with and without the buffer cache, and
    hashes every module it imports.
  - Several tests could not fail as intended and now can.
- **Mutations.** 43, then 50, then 52 seeded mutations of the
  CPU, GPU and composition code; each run caught every non-equivalent mutant.
  One mutant is equivalent (a null min/max row's payload is already zero).

Local results on the M4 Max:

- **Native tests:** 32 Metal-enabled, 32 Metal ASan/UBSan, 32 ThreadSanitizer,
  19 CPU-only and 19 CPU ASan/UBSan. Construction runs 546 comparisons on each
  storage kind and under the Metal API and shader validators, with no reports.
- **Python:** 122 S1 tests, also against the CPU-only library, and 67 on Metal
  storage, each plainly and poisoned.
- **S0:** 82 of the 89 regressions pass. The other seven, the graph probe's
  integration class, stop in setup by design: its recorded build evidence no
  longer matches the metal-graph checkout, which was updated today
  (a686118…08daf25). They run again once that evidence is re-recorded.

[Measurements](../bench/results/s1-construction/m4/csr-build.md) against
`Graph::build` at its default 16 threads, at 64M edges:

- **Forced-GPU composition:** 11–30x faster with the buffer cache, 6.8–19x
  without it.
- **Single-threaded CPU composition:** 0.79–2.9x of metal-graph's speed; the
  CPU COO→CSR fill is 60–85% of its time.
- **Peaks:** below metal-graph's for directed graphs, about 11% above for
  undirected ones.

## 2026-10-21 — S1 multi-chunk CPU takes and combines

The second pass over the native CPU selection routes targets the cases that
still trailed PyArrow: takes over several chunks, and combines
([selection contract](s1/selection.md#performance-rewrite)).

- **Inline part lookups.** Profiles showed every pick calling out of line into
  the part table and the chunk directory. Both are now inline, with rare
  fallbacks kept out of line.
- **Contiguous copy.** A take touching at least a quarter as many rows as
  several chunks hold gathers from a contiguous copy of each node's values and
  validity, as PyArrow concatenates chunked values. The copy is built once per
  column, shared by its index chunks and charged as scratch until that column's
  take finishes. Sparse takes still locate chunks.
- **Faster runs.** Runs zero their null slots with typed stores instead of a
  `memset` call per slot, and `load_bits` reads full words with a fixed-size load.

Findings:

- **Review.** A read-only multi-agent review found no output defect. It flagged a
  zero-row multi-chunk take calling `memcpy` on a null destination with size
  zero, now guarded. It also flagged an incomplete-type `unique_ptr` member,
  imprecise wording, and test gaps: copy reuse, the exact quarter threshold, and
  typed widths. All are now fixed.
- **Prefetch.** A 32 MiB prefetch threshold added on an untested assumption made
  the 1M take slower; prefetching is now unconditional. A remaining 4% on the
  single-chunk take bisected to code layout: built with 64-byte loop alignment,
  the first-pass source matches the final one.

Local results on the M4 Max:

- **Differential:** 78,216 calls against the original library matched, on both
  storage kinds, plainly and poisoned.
- **Native tests:** 29 Metal-enabled, 29 Metal ASan/UBSan, 29 ThreadSanitizer,
  18 CPU-only and 18 CPU ASan/UBSan.
- **Python:** 89 S1 tests, also against the CPU-only library, and 67 on Metal
  storage, each plainly and poisoned; 89 S0 regressions. The shader-validated
  GPU run had no reports.
- **Mutations:** all 39 seeded mutations are caught by the native tests.

[Measurements](../bench/results/s1-cpu-selection/m4/multi-chunk.md) against the
first pass:

- **This pass:** chunked takes are 1.5-2.2x faster, table takes 1.6-2.2x and
  combines 1.5-2.4x.
- **Against PyArrow 20, at 16M-64M rows:** every take, filter and combine is now
  faster: takes 1.37-1.49x, filters 1.66-3.86x, combines 1.11-1.51x.
- **At 1M rows:** PyArrow still leads multi-chunk takes by 1.15-1.25x and
  combines by 1.4-1.7x. Against the [original routes](../bench/results/s1-cpu-selection/m4/comparison.md),
  selection is 5.7-18.8x faster.

## 2026-10-21 — S1 native CPU selection rewrite

The native CPU take, filter and combine on columns, chunks and tables are
rewritten for speed with unchanged behaviour
([selection contract](s1/selection.md#performance-rewrite)). A profile showed
the run-list version spending most of its time validating buffers once per run,
including a fork-guard `getpid` call for every row of a random take.

- **Picks and runs.** Takes and sparse filters name one source row per output
  row ("picks"): 64-bit indices are read in place and narrower ones widened
  once. Combine, dense filters and variable-width layouts keep coalesced runs.
  Filters choose the form that needs less scratch.
- **Gathers.** Source buffers are resolved once per array. A directory of row
  buckets locates chunks, and per-tree chunk ids spare later passes the lookup.
  Output validity is gathered once while planning. Typed gathers prefetch ahead
  and write every byte, so outputs skip the zero fill.
- **Validation.** Indices are checked 64 rows at a time, with an exact rescan at
  the first failing block, so the reported row is unchanged.
- **Bitmap helpers.** `load_bits` and `BitWriter` replace bit-by-bit copies.

Findings:

- **Review.** A read-only multi-agent review confirmed parity, memory safety and
  error ordering. It flagged per-tree work proportional to the value-chunk
  count, now sparse, and validity gathering for nodes that cannot have nulls,
  now skipped. It also flagged stale wording and test gaps, now fixed.
- **Mutations.** The first mutation pass showed that no in-repo test reached
  more than 256 chunks or narrow negative indices above 255 rows. Tests now
  cover takes over 3, 300 and 70000 chunks, short takes over many chunks, the
  scratch of each form, and runs-form bytes.

Local results on the M4 Max:

- **Differential:** 78,216 calls against the previous library matched: every
  status, message, buffer byte, accounting value and retained dictionary, on
  both storage kinds, plainly and poisoned.
- **Native tests:** 29 Metal-enabled, 29 Metal ASan/UBSan, 29 ThreadSanitizer,
  18 CPU-only and 18 CPU ASan/UBSan, including new poisoned runs of the
  selection, table and encode suites.
- **Python:** 89 S1 tests, also against the CPU-only library (16 GPU skips); 67
  on Metal storage; and the same suites again under `MA_S1_POISON=1`. Also 89 S0
  regressions, and the shader-validated GPU run had no reports.
- **Mutations:** all 29 seeded mutations are caught by the native tests.

[Measurements](../bench/results/s1-cpu-selection/m4/first-pass/comparison.md):

- **Speed-up:** selection is 3.8-17x faster at 1M-64M rows. The 64M column take
  went from 3122 to 297 ms and the table take from 16.0 to 1.85 s.
- **Against PyArrow 20, at 16M-64M rows:** column take is 1.5x faster and
  filters 1.5-3.5x faster; table combine is level. Chunked and table takes and
  the dictionary combine trail by 9-28%.
- **At 1M rows:** PyArrow still wins multi-chunk takes and combines by 2.5-3.2x.
- **Control:** the untouched sorts moved by at most 3%.

Polars is not measured, so no CPU speedup claim beyond these references is made.

## 2026-10-21 — S1 GPU column routes: selection, sorting and inversion

The ninth increment gives column, chunk and table operations forced-GPU routes
([contract](s1/gpu-columns.md), [ADR 0005](adr/0005-chunk-tables-and-host-planned-outputs.md)).

- **Routes.** Take, filter, combine, `sort_indices` and permutation inversion
  run Metal kernels for null, Boolean, fixed-width and struct trees, including
  dictionary codes, and for numeric, temporal, decimal, Boolean, dictionary and
  null sort keys. Other layouts, string and binary sort keys, CPU storage and
  2^32 or more rows return `MA_ENOTSUP`. AUTO still selects the CPU.
- **Chunk tables.** Kernels read chunked inputs through tables of Metal GPU
  addresses, with residency declared per batch, so one dispatch covers any
  chunking.
- **CPU parity.** Data checks and null counts run on the GPU first. Outputs are
  then planned, reserved and accounted exactly as the CPU builders do, so
  results match byte for byte: null slots, accounting, retained dictionary
  objects, statuses, messages and first-failure order. Sort keys are encoded on
  the GPU into the CPU's byte-normalized records and sorted by the raw radix
  primitive.

Findings:

- **Python suite.** The first mutation pass showed the Python suite comparing
  only logical values. It now compares buffer bytes, dictionary identity and
  failure diagnostics, with fixtures that hold garbage under nulls.
- **Review.** A read-only multi-agent review, with two independent verifiers
  per finding, found one defect. Forced-GPU selection of a non-empty zero-width
  fixed binary column failed with `MA_EINVAL` "null buffer" while the CPU
  succeeded; it is now fixed. The review also found wrong command-buffer counts
  in the docs, missing struct-size assertions, a sort diagnostic that named
  fixed-width keys while refusing fixed-size binaries, and five test gaps. All
  are fixed, and each test-gap fix was confirmed by a mutation.

Local results on the M4 Max:

- **Native tests:** 26 Metal-enabled, 26 Metal ASan/UBSan, 26 ThreadSanitizer,
  15 CPU-only and 15 CPU ASan/UBSan. The column GPU binary passed 2428
  CPU-vs-GPU comparisons, plainly and under Metal API and shader validation.
- **Python:** 89 S1 tests on CPU storage against the Metal library. The same 89
  run against the CPU-only library, which skips the 16 GPU tests. The suite
  also ran 67 tests on Metal storage and 89 S0 regressions. The GPU Python
  tests produced no shader-validation report.
- **Mutations:** 30 seeded kernel, route and runtime mutations. The native,
  validated and Python suites each caught 29. The survivor is equivalent.

[Measurements](../bench/results/s1-columns/m4/gpu-columns.md) at 16M-64M rows:

- **Against PyArrow:** forced GPU is 10.9-17.8x ahead for take, filter and
  inversion, and 1.5-2.5x ahead for combine. Sort ratios of 36-99x measure the
  comparison sort, not the device.
- **At 1M rows,** PyArrow's combines still win.
- **Host time:** warm calls allocate nothing new and finish within 0.1-3.1 ms
  of GPU busy time.
- **Native CPU:** the native CPU selection routes are 3.5-4.8x slower than the
  raw CPU take on random indices and 7.2x slower than PyArrow. They are the next
  CPU-side optimization target.

Polars was not measured and there is no M1 Ultra run, so AUTO keeps the CPU and
no speedup is claimed.

S1 remains in progress: membership, histogram and segment operations, CSR
construction, strings and lists on the GPU, GPU factorization, faster CPU
selection builders, measured AUTO routing, size classes or slabs for small
buffers, and cross-library coordination.

## 2026-10-21 — S1 buffer cache: reusing Metal storage

The eighth increment removes fresh-allocation costs from GPU routes
([contract](s1/buffer-cache.md), [ADR 0004](adr/0004-context-buffer-cache.md)).

- **Pooling.** Each Metal-storage context caches released owned storage and
  reuses it for allocations of the same page-rounded capacity, most recently
  cached first, under a new allocation ID.
- **Accounting.** Cached bytes stay charged (`cached_bytes`, inside
  `total_bytes`). Eviction is least recently cached first: before an admission
  fails, beyond the cache limit (a quarter of the budget by default) and when
  Metal refuses an allocation. `ma_context_set_cache_limit` and
  `ma_context_trim` control the cache; CPU storage does not cache.
- **Fill policy.** GPU outputs, kernel-overwritten scratch, raw CPU primitive
  outputs and host copies now skip the zero fill; only their padding is zeroed.
- **Debugging and counters.** `MA_CONTEXT_POISON_UNWRITTEN` fills unfilled bytes
  with 0xA5, so unwritten output fails differential tests. Execution info
  counts native allocations and cache reuses.

Findings: the first mutation pass found a test gap. A dirty buffer reused for
the same logical size never exposed unzeroed padding; the test now reuses dirty
storage for a shorter zeroed request. Under budget pressure, admission evicts
before reuse can claim cached storage. That limitation is documented.

Local results on the M4 Max:

- **Native tests:** 24 Metal-enabled, 24 Metal ASan/UBSan, 15 CPU-only and 15
  CPU ASan/UBSan. The cache, storage and GPU tests are also clean under
  ThreadSanitizer.
- **Python:** 79 S1 tests on CPU storage against both libraries; the CPU-only
  library skips the 6 GPU tests. 67 tests on Metal storage, and 89 S0
  regressions.
- **Mutations:** all 16 seeded cache, fill and producer mutations are caught.

[Same-session measurements](../bench/results/s1-reuse/m4/comparison.md):

- Warm GPU calls allocate nothing and run within 0.2-0.7 ms of GPU busy time
  at 16M-64M rows.
- At 64M rows they are 2.0-8.1x faster than before. Skipping the zero fill gives
  60-68% of that and reuse the rest.
- Idle gaps (9-32 ms at 16M rows after 3.5 s) and first calls (6-9 ms) remain.

S1 remains in progress: membership, histogram and segment operations, CSR
construction, strings, column-level GPU routes, measured AUTO routing, size
classes or slabs for small buffers, and cross-library coordination.

## 2026-10-21 — S1 GPU execution: Metal runtime and first forced-GPU routes

The seventh increment runs the first kernels on the GPU ([contract](s1/gpu-execution.md),
[ADR 0003](adr/0003-synchronous-gpu-routes.md)). A Metal compute runtime joins the
native core: kernels compiled without fast math, embedded in the library, loaded on
first GPU use, cached pipelines and synchronous command batches. The raw take,
checked exclusive scan, stable key/value radix sort and permutation inversion
gain forced-GPU routes. They need Metal storage, element-aligned offsets and fewer
than 2^32 rows, otherwise they return `MA_ENOTSUP`; they never fall back to the CPU.
Data checks run as a GPU pass before outputs are reserved, so results, statuses and
messages equal the CPU's, including which of two permutation errors comes first.
AUTO still selects the CPU, and column, chunk and table operations remain CPU-only.
`ma_context_execution_info` counts completed GPU operations, command buffers,
dispatches and GPU time.

Findings: Metal shader validation only logs an invalid access and lets the command
buffer complete. A seeded out-of-bounds store passed both test runs until ctest
was made to fail on validation reports. Successful counter and memory queries
clear the context's last diagnostic, so tests read it first.

Local results on the M4 Max:

- **Native tests:** 22 Metal-enabled, 22 Metal ASan/UBSan, 14 CPU-only and 14
  CPU ASan/UBSan. The GPU binary passed 1162 CPU-vs-GPU comparisons, plainly
  and under validation.
- **Python:** 78 S1 tests on CPU storage against both libraries; the CPU-only
  library skips the 5 GPU differential tests and asserts its refusals. 67 tests
  on Metal storage, and 89 S0 regressions.
- **Mutations:** 32 seeded kernel, route and runtime mutations. The plain native
  run caught 30, the validated run 31 and Python 26. The survivor removes a fork
  guard that storage allocation duplicates today.

[Measurements](../bench/results/s1-gpu/m4/gpu-primitives.md) at 16M-64M rows put
forced GPU 4.8-20x ahead of the single-threaded native CPU routes. Excluding
comparison sorts, it is 2.7-12x ahead of the faster of NumPy and PyArrow. At 1M
rows PyArrow's take still wins. Wall time is 2-6.5x the GPU busy time, and fresh
Metal allocation (29 GB/s zero fill) is most of the difference. Polars was not
measured and there is no M1 Ultra run, so AUTO keeps the CPU and no speedup is
claimed.

S1 remains in progress: membership, histogram and segment operations, CSR
construction, strings, column-level GPU routes, measured AUTO routing, allocation
reuse and cross-library coordination.

## 2026-10-21 — S1 factorization and dictionary encoding

The sixth increment adds [factorization and dictionary encode/decode](s1/factorization.md)
on columns, chunks and tables, built on the sort. Rows are grouped by sorting
identity records rather than hashing, so no fingerprint or cardinality cap
applies. First-occurrence order ranks groups by their earliest row; sorted order
re-sorts those representatives with the pinned comparator. Each result returns
codes, uniques that keep the key's field, and the first-occurrence row of every
unique. Sort and factorization now share one key layer (`src/column/keys.cpp`).

Float equivalence is pinned per consumer. `BITWISE` matches PyArrow 20 hashing,
where -0 and +0 and every NaN payload are distinct. `NUMERIC` matches pandas numpy
floats, where -0 equals +0 and NaN is missing. Missing rows get a null code, -1 or
one encoded value. Chunked factorization is global, so one call on a collection of
both endpoint columns reproduces metal-graph's sorted `np.unique` IDs. Table
factorization matches `groupby(...).ngroup()`.

Dictionary encode matches PyArrow 20, including null encoding, int32 indices and
two quirks: the one-entry null dictionary for null-typed input, and pass-through of
existing dictionaries. Chunked output keeps empty chunks, which PyArrow drops, and
shares one dictionary. Decode takes each chunk's own dictionary and merges field
with value-type metadata. Table variants replace only the listed columns.

Findings: pandas 3.0.5 object-dtype `factorize` truncates strings at NUL (`"a\x00"`
equals `"a"`); its `str` and Arrow dtypes do not, and the core keeps bytes exact.
macOS make's one-second timestamps let a fast mutation loop reuse stale objects;
all 37 mutations across selection, tables, sort and encoding were rerun with
forced recompilation and every conclusion held.

Local results on the M4 Max: 20 Metal-enabled, 14 CPU-only and 14 ASan/UBSan
native tests; 72 S1 Python tests on CPU storage against both libraries; 67 on
Metal storage; 89 S0 regressions. Twelve encoding mutations were each caught by
both suites. There is no M1 Ultra run or hashed evidence bundle, and no
performance claim.

S1 remains in progress: membership, histogram and segment operations, CSR
construction, strings, GPU routes, allocation reuse and cross-library coordination.

## 2026-10-21 — S1 stable sorting and permutation inversion

The fifth increment adds the plan's ordering family as native CPU code; see the
[sorting contract](s1/sorting.md). `ma_cpu_sort_pairs` is a stable LSD radix sort
of unsigned 4/8-byte keys over their significant bits, moving 1-16 byte values
or returning positions. `ma_cpu_invert_permutation` inverts complete
permutations. `ma_column_sort_indices`, `ma_chunked_sort_indices` and
`ma_table_sort_indices` return uint64 row positions under PyArrow 20's pinned
comparator. Nulls follow placement, NaN sits between nulls and values, -0 ties
+0, and strings sort bytewise. Dictionaries sort by value with NaN above every
value. Multi-key table sorts compose stably. Column and chunk permutation
inversion follow PyArrow's null semantics but reject duplicates.

Fixed-width keys become byte-normalized records with a class byte for the radix
sort; variable-width keys use a stable merge sort, which the plan allows on the
CPU. All scratch is charged to the context. Float16, nested, interval and
extension keys are rejected rather than reinterpreted.

Local results on the M4 Max: 18 Metal-enabled, 13 CPU-only and 13 ASan/UBSan
native tests; 61 S1 Python tests on CPU storage against both libraries; 56
Arrow/selection/sort/table Python tests on Metal storage; 89 S0 regressions.
Eleven seeded mutations of the sort code were each caught by both suites. A
one-off check matched PyArrow exactly at 4M rows; it is not benchmark evidence.
There is no M1 Ultra run or hashed evidence bundle, and no performance claim.

At that point S1 still needed factorization and dictionary encoding, histogram
and segment operations, CSR construction, strings, GPU routes, allocation reuse
and cross-library coordination.

## 2026-10-20 — S1 tables over independently chunked columns

The fourth increment adds [native tables](s1/tables.md): a struct root schema
with table metadata, one retained chunked column per field and an explicit row
count. Column chunk boundaries stay independent. Aligned ranges, the nonempty
intervals between the union of all column boundaries, are available as a
lookup (`ma_table_get_range`). They are also a record batch stream whose
children are Arrow C offset views sharing chunk buffers, so alignment copies
nothing. Explicit coalescing (`ma_chunked_combine`, `ma_table_combine`) is the
only copying route and reports its copies.

`ma_table_import_stream` snapshots record batch streams, rejecting batches with
null rows. `ma_table_take` and `ma_table_filter` apply the chunked selection
rules per column. Take output is aligned to index chunks and filter output keeps
each column's chunks. A null row requires every field to be nullable, checked
before any allocation. Stream plumbing is now shared between chunk and table
producers, and the native tests share one fixture header.

Documented differences from PyArrow 20: no empty batches, so the empty-sliced-chunk
failure cannot arise. A null take or emitted null into a non-nullable field is
rejected. A zero-column table's take yields one row per index, where PyArrow
yields none.

Local results on the M4 Max: 16 Metal-enabled, 12 CPU-only and 12 ASan/UBSan
native tests; 52 S1 Python tests on CPU storage against both libraries; 47
Arrow/selection/table Python tests on Metal storage; 89 S0 regressions. Eight
seeded table-code mutations were all caught. Two first survived and exposed test
gaps, now closed; rejection tests now also require an unchanged peak. There is
no M1 Ultra run or hashed evidence bundle for this increment, and no performance
claim.

At that point S1 still needed the remaining CPU inventory (sort, factorization,
histogram, segments, CSR, strings), GPU routes, allocation reuse and
cross-library coordination.

## 2026-10-20 — S1 schema-preserving take and filter on columns and chunks

The third increment adds [native CPU take/filter](s1/selection.md) on Arrow
columns and chunk collections: `ma_column_take`, `ma_column_filter`,
`ma_chunked_take` and `ma_chunked_filter`. Every imported layout is selectable
recursively, and outputs reuse the values schema exactly. Dictionaries are
retained by reference, never copied or unified. Raw-buffer primitives and the
column path now share `ma/detail/cpu.hpp` bit/arithmetic kernels.

Both operations compile to coalesced runs of source rows and share one gather
that plans and reserves each output tree before allocation. Run scratch is
charged to the context. Indices, selections and introduced nulls are validated
before any output allocation, and 32-bit offset overflow fails before
allocation. Output null slots are canonical, including from sources whose null
list rows keep nonempty segments. Chunked take follows indices chunks; chunked
filter follows value chunks with independently chunked selections.

Deliberate differences from PyArrow 20 are documented: nulls cannot be
introduced into a non-nullable root, including record-batch roots. Differing
dictionaries across chunks return `MA_ENOTSUP` instead of being unified.
Chunked filter keeps value-chunk boundaries instead of aligned pieces.

Local results on the M4 Max: 14 Metal-enabled, 11 CPU-only and 11 ASan/UBSan
native tests; 40 S1 Python tests on CPU storage against both libraries; 35
Arrow/selection Python tests on Metal storage; 89 S0 regressions. Six seeded
mutations of the selection code were each caught. There is no M1 Ultra run or
hashed evidence bundle for this increment yet, and no performance claim.

At that point S1 still needed independently chunked table alignment, the
remaining CPU inventory and GPU routes, allocation reuse and cross-library
coordination.

## 2026-10-20 — S1 Arrow columns, chunks, schema and C ownership

The second increment adds [native Arrow columns](s1/arrow-columns.md) and ordered
chunk collections through [ma_arrow.h](../include/ma_arrow.h). It preserves
names, flags/nullability, binary metadata, time zones, extension metadata,
nested fields and ordered dictionaries. Snapshot imports normalize offsets and
empty variable-width children; repeated exports independently retain native
storage. The core still has no Python/libarrow/MLX linkage.

Arrow array/schema import consumes both producer roots only on success; failure
leaves them and the public output unchanged. Native owners support moved
roots/children/dictionaries, thread release and lifetimes beyond original
handles/contexts. Chunk collections retain exact schemas and empty boundaries,
with checked cumulative offsets. Independent Arrow streams preserve returned
owner lifetimes; materializing stream imports enforce row/chunk/budget limits
and roll back partial results without pretending input can be rewound.

AUTO/ALWAYS import makes an explicit owned snapshot; NEVER rejects. Output tree
payload capacity is reserved atomically. Foreign source heaps still require
external headroom because Arrow C supplies no physical allocation capacities.
Schema/control structures have separate bounds and remain outside payload
counters. See [ADR 0002](adr/0002-arrow-snapshot-ownership.md).

The [validation record](../bench/results/s1-arrow/validation.md) covers M4 Max
and M1 Ultra with identical tested source hashes. Each passes 12 Metal-enabled
native tests, 10 CPU native tests, 26 S1 Python tests, 21 Arrow Python tests using
Metal storage and 89 S0 regressions. The M4 also passes 10 CPU ASan/UBSan native
tests. Real PyArrow/pandas tests include masked non-nullable child nulls,
independent parent/child offsets, nested GeoArrow metadata and the empty-chunk
concat/take regression. macOS 15 runtime remains unqualified despite target 15.0
builds; these results make no performance or release claim.

S1 remains in progress: connect primitives to columns/chunks, add independent
table-column alignment and the remaining CPU/GPU operations, then allocation
reuse and cross-library coordination. Production consumer adapters remain S2.

## 2026-10-20 — S1 started: shared storage and native CPU foundations

The first S1 increment provides `macore` / `libmetalarrow` and an experimental
[C runtime ABI](../include/ma_runtime.h). It preserves the S0 descriptor layout
and adds retained immutable buffers/slices, independent exports, CPU import
borrow/snapshot policies, aligned CPU storage and optional owned shared Metal
storage. Native admission charges full padded capacities, deduplicates aliases,
reserves outputs atomically and rolls back failures. Metal capacities round to
VM pages and verify the actual native allocation fits the reservation.

Native CPU fixed-width take handles sliced payloads/bitmaps, nullable int64
indices and exact fp64 movement. Checked uint64 exclusive scan supports a
terminal offset and empty input. Both work on CPU or shared Metal storage;
forced GPU execution explicitly rejects. Inputs must be admitted to the
operation's context so their capacity joins its budget.

See the [foundation contract](s1/storage-cpu-foundation.md) and
[validation record](../bench/results/s1/validation.md). Tests cover lifetimes,
concurrent admission, callback reentrancy, fork rejection, overflow, failure
rollback, independent PyArrow results and a real Arrow consumer retaining native
storage after the originating handles/context are released.

This checkpoint preceded the Arrow representation increment above. The remaining
CPU inventory, GPU kernels, slab/scratch reuse and coordinated cross-library
admission remain open. The three production adapters remain S2. No acceleration
or release claim is made by this increment.

## 2026-10-20 — S0 complete for the two reference environments

The [consolidated closure record](../bench/results/s0-closure.json) and its
[readable summary](../bench/results/s0-closure.md) record the gate checks and
hashes of the final evidence. S0 is complete for the named M4 Max and M1 Ultra
environments. S1 had not started at this closure checkpoint.

The PyArrow 20 empty-sliced-chunk issue is handled by an explicit
[import compatibility boundary](../bench/s0/arrow_compat.py). It recursively
canonicalizes empty chunks to offset zero, retains nonempty buffers and
dictionary payloads, preserves types/metadata and imported chunk boundaries,
and reports new empty offset allocations. The raw upstream failure remains a
diagnostic; the supported normalized path must pass. Unsupported nested layouts
raise an explicit error. Eight dedicated adversarial tests cover the boundary.

The completed S0 work includes:

- Actual retained native `ma_buffer_view` prototypes through existing graph and
  geometry APIs, with nonzero offsets, producer destruction, exact ownership,
  canonical fp64 geometry and copy accounting.
- A reproducible isolated graph build with verified source, headers, tools,
  configuration, package and loaded binary.
- Pinned real airport/route/country fixtures for pandas, metal-graph and
  mlx-geospatial, alongside the frozen synthetic stress workloads.
- A checked, concurrent reservation reference model; physical shared-allocation
  alias accounting; and isolated process RSS/allocator observations under
  declared budgets.
- The required CPU/GPU primitive inventory, numerical/ownership policies,
  boundary decisions and stage estimates. The [scope reconciliation](s0/closure-scope.md)
  distinguishes these S0 prototypes from production S1/S2 implementations.

Validation passed on both hosts:

| Environment | Python/native checks | Workload evidence |
|---|---|---|
| Apple M4 Max, 128 GiB, macOS 26.6.2 | 89 Python tests, 2 native tests; native CPU tests also pass ASan/UBSan | [Smoke](../bench/results/s0-closure-m4-smoke.md), [medium](../bench/results/s0-closure-m4-medium.md), [large](../bench/results/s0-closure-m4-large.md) |
| Apple M1 Ultra, 128 GiB, macOS 26.5.1 | 89 Python tests, 2 native tests | [Smoke](../bench/results/m1-ultra/s0-closure-m1-smoke.md), [medium](../bench/results/m1-ultra/s0-closure-m1-medium.md), [large](../bench/results/m1-ultra/s0-closure-m1-large.md) |

Each full report passes 32 contract checks and all six synthetic/real pipelines.
Smoke/large runs use three repetitions; medium uses twenty. Separate
[M4](../bench/results/s0-profile-m4-medium.md) and
[M1](../bench/results/m1-ultra/s0-profile-m1-medium.md) profiles use three fresh
processes per suite. Large profiles and forced graph CPU profiles are recorded
separately. Source identity is unchanged during every run, and the three source
trees match across hosts; native binaries and toolchains are recorded per host.

An additional interoperability finding affects the design: MLX 0.32.2 can
donate and mutate a temporary borrowed input, including storage exposed through
a read-only NumPy view. The tested safe policy copies immutable canonical inputs
before arbitrary MLX computation and accounts for that copy. Aliasing/lifetime
tests alone do not qualify a read-only computation route.

This closes feasibility and baseline selection, not release qualification.
macOS 15 runtime and physically lower-memory machines remain untested. Small
reservation budgets and RSS observations do not establish production memory
pressure behavior or complete cross-allocator accounting. Optional Arrow hooks
are excluded. No accelerated backend, speedup, production adapter, global Arrow
interception or S1 engine kernel is claimed.

## Historical evidence

The earlier [smoke](../bench/results/s0-2026-10-20-smoke.md) and
[medium](../bench/results/s0-2026-10-20-medium.md) reports intentionally retain
the original empty-chunk failure. They are superseded for closure, not rewritten.
`bench/results/preliminary/` retains P1 timing revision 1 with checksum
serialization inside the timer; final evidence uses timing revision 2 and
must not be compared directly with those preliminary timings.
