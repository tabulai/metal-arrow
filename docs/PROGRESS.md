# Implementation progress

## 2026-11-04 — X0: correctness fixes, composition seams and the route test platform

Stage X0 of the relational-operations plan prepares the code that the filtering,
aggregation, join and reads lanes build on. It changes no kernel: the embedded
metallib is byte-identical to abbea92's (SHA-256 `119f2594…`).

- **Correctness.**
  - The drop-in's multi-key sort now falls back when a float key holds both
    -0.0 and +0.0, so it raises pandas 3.0.5's `ValueError` exactly as the
    unpatched call does (`python/metal_arrow/pandas/_patch.py`). The new test
    covers float64 and float32, the recorded fallback reason, and a key with one
    zero sign, which still sorts natively. This closes the gap noted in the
    previous entry.
  - The GPU filter no longer zero-fills its positions scratch on the host. The
    scan writes every entry, and with no rows the host writes the zero total
    itself.
  - GPU column inversion sums its per-tile null counts from one host view, not
    one read per tile. Its seen bitmap starts zero-filled by storage, and the
    host clears it only before a re-check.
  - On a core built without Metal, the Python shared context accepted Metal
    storage and then failed on the first allocation, which broke the explicit
    API and the drop-in. It now probes an allocation in a throwaway context and
    otherwise falls back to CPU storage (`python/metal_arrow/_context.py`).
- **Seams.** `src/runtime/gpu_internal.hpp` declares the chunk tables, the
  `Out`/`Segment` planner, the record encoder, the scan helpers, `outputs<N>`
  and `radix_order`; their definitions left the anonymous namespaces. The LSD
  radix sort is split into `encode_global_histograms`, `radix_pass_digits` and
  `encode_radix_passes`, which `sort_pairs`, `sort_positions` and `radix_order`
  now share instead of three copies of the pass loop.
  `src/column/selection_internal.hpp` exposes the CPU selection walk, chunk
  directory and gather planner. Both seams are pure refactors: same bytes,
  statuses, allocation order and command buffers. abbea92 and X0 commit the same
  number of command buffers on every route, measured on both libraries.
- **Batch guards and telemetry.**
  - Typed dispatches `static_assert` that parameters are trivially copyable, a
    multiple of 8 bytes and at most 4 KiB; the `batch_params_*` tests build one
    misuse per rule and require its message. The raw overload checks the same
    at run time, and more than 30 bound buffers return `MA_EBACKEND` before
    anything is encoded. `use()` takes a resource usage and declares each
    resource once.
  - The two reserved words of `ma_execution_info` become `host_wait_ns` and
    `host_fill_bytes`, with the layout unchanged; the Python `status()`
    counters gain both keys. The plan's submission-to-start and end-to-wake
    split needs more counters than the struct has room for, so it moves to X2's
    info v2.
  - The plan put the 16 KiB static threadgroup-memory check at pipeline
    creation. X0 enforces it in the kernel inventory test instead, because
    shader validation reports every kernel's static allocation at exactly twice
    its size: 57 of 57 kernels measured, for example 9,216 bytes plain and
    18,432 validated for `ma_radix_scatter_*`
    ([kernel conventions](s1/kernel-conventions.md#threadgroup-memory)).
- **Build.** metal-cpp is vendored in `third_party/metal-cpp` (upstream
  27c4382b, Apache-2.0), so a clean checkout builds without `../metal-graph`.
  Build trees configured before X0 that cached the sibling default move to the
  vendored copy on their next configure. `CMakePresets.json` adds `metal`,
  `metal-asan-ubsan`, `metal-tsan`, `cpu-only` and `cpu-asan-ubsan`. Kernel
  headers are globbed, and `cmake/EmbedMetallib.cmake` takes a symbol name for a
  second metallib. `ma_add_gpu_test()` registers a test's plain, poisoned,
  Metal-storage and validated variants; the validated variant sets
  `MA_ASSERT_INTERNAL=1`, reserved for routes that will skip checks on their
  own data (ADR 0009).
- **Python bindings.** `metal_arrow._ffi` binds all 78 exports; 42 were unbound.
  `metal_arrow.primitives` wraps the raw primitives over NumPy for prototyping.
  `tests/s1/test_abi_coverage.py` checks that every export is bound with its
  prototype's types and that every struct mirror matches the C layout; its
  allowlist is empty. `tests/s1/test_bindings.py` (25 tests) exercises every
  newly bound export.
- **Test platform.**
  - `tests/native/route_harness.hpp` gives every family the same CPU-versus-GPU
    comparison. `both` covers routes that succeed. `gpu_rejects` covers GPU
    refusals, which must happen before any GPU work, allocation or cache reuse.
    It also offers command-buffer scopes, memory budget sweeps and steady-state
    checks. The jittered check runs under a small cache limit, so the cache
    reuses, misses and evicts.
  - `construction_test.cpp` now uses the harness. The native tests pin today's
    command buffers per route, the counts ADR 0009 plans to lower:
    - `construction_test`: histogram, sort positions, gather and segment
      boundaries 2; symmetrize 3; COO-to-CSR and segment reduce 4.
    - `gpu_test`: raw take, scan, sort pairs and inversion 2 each.
    - `gpu_columns_test`: take, combine and inversion 2; filter 3;
      `sort_indices` on int64 3, or 5 with nulls.
  - Budget sweeps step every 16 KiB page from the inputs alone to 2 MiB above
    them, with identical outcomes or `MA_EOOM` at every limit.
  - New native cases cover sort keys above `key_bits`, symmetrize at exactly
    `max_entries` and a gather index equal to the source length.
  - `batch_guards` drives `Batch` directly. `abi_layout` pins every public
    struct field, enumerator and version macro at compile time.
    `abi_conformance` pins 447 status probes across the options and info
    structs. `kernel_inventory` checks all 155 kernels; the largest static
    threadgroup allocation is 9,216 bytes. Its self-tests feed it a fixture
    with an unprefixed kernel and a 20 KiB threadgroup kernel.
- **Mutation testing.** `tests/mutation/run.py` builds each mutant in a private
  copy, rebuilding the metallib from source for kernel mutants, and checks that
  the listed tests notice it ([mutations](s1/mutations.md)).
  - `seed.json` holds 16 mutants, all killed.
  - `x0.json` holds 24 mutants over this stage's changes, compile-time ones
    included. All are killed except two argued equivalents: the `use()` dedupe,
    and the write usage, which no route needs before F2b.
  - Earlier survivors were test gaps, and the tests above now close them.
- **Review.** A read-only multi-agent review covered the whole diff: five
  lenses, each with a refute-by-default verifier, plus a completeness critic. It
  found no correctness defect in the native refactors or the runtime changes.
  The confirmed findings were in tests, tooling and docs, and they are fixed,
  with integration results recorded at the end of this entry.
- **Docs.** [Kernel conventions](s1/kernel-conventions.md),
  [ABI conventions](s1/abi-conventions.md), the [ownership map](s1/ownership.md),
  [mutations](s1/mutations.md) and
  [ADR 0009](adr/0009-route-composition-and-command-buffer-fusion.md)
  (proposed: one host wait per data-dependent allocation boundary).

GPU routes of `bench/s1/gpu_columns.py`, X0 against abbea92 on the M4 Max:
medians of 40 warm calls per side, from two interleaved processes per library
(3 warm-ups and 20 calls each). Before timing, each GPU result was checked equal
to the native CPU route. The CI is a bootstrap 95% interval of the change in
medians. `column_filter_i64` at 64M gains 2.85 ms, above the 1.5 ms the plan
asked for. Filters and inversion lose most of their host time (wall minus busy)
and run 7-19% faster, outside the plan's ±5% equivalence band in the improving
direction; every other case is within 1.5%. The table was measured before the
review fixes, which touched only tests, tooling, docs and the Python context;
the library code it timed is unchanged.

| Case | Rows | abbea92 ms | X0 ms | Change ms | Change | 95% CI ms | Wall minus busy ms |
|---|---:|---:|---:|---:|---:|---|---|
| column_take_i64 | 16M | 5.78 | 5.74 | -0.03 | -0.6% | -0.09 to +0.04 | 0.35 to 0.32 |
| column_take_i64 | 64M | 28.73 | 28.59 | -0.14 | -0.5% | -0.37 to -0.01 | 0.47 to 0.47 |
| chunked_take_f64 | 16M | 5.98 | 5.96 | -0.02 | -0.3% | -0.12 to +0.10 | 0.34 to 0.35 |
| chunked_take_f64 | 64M | 29.41 | 29.08 | -0.33 | -1.1% | -0.45 to -0.20 | 0.56 to 0.46 |
| column_filter_i64 | 16M | 5.12 | 4.55 | -0.57 | -11.2% | -0.70 to -0.51 | 1.01 to 0.53 |
| column_filter_i64 | 64M | 19.34 | 16.48 | -2.85 | -14.8% | -3.44 to -2.68 | 1.72 to 0.60 |
| chunked_filter_bool | 16M | 5.06 | 4.60 | -0.46 | -9.2% | -0.59 to -0.33 | 1.13 to 0.61 |
| chunked_filter_bool | 64M | 19.39 | 15.72 | -3.67 | -18.9% | -5.01 to -2.99 | 2.32 to 0.64 |
| chunked_combine_dictionary | 16M | 2.52 | 2.55 | +0.03 | +1.3% | -0.09 to +0.10 | 0.35 to 0.36 |
| chunked_combine_dictionary | 64M | 8.80 | 8.80 | +0.00 | +0.0% | -0.12 to +0.04 | 0.37 to 0.41 |
| table_take | 16M | 30.04 | 30.13 | +0.10 | +0.3% | -0.06 to +0.26 | 0.49 to 0.45 |
| table_take | 64M | 148.23 | 146.88 | -1.36 | -0.9% | -2.06 to -0.69 | 0.88 to 0.77 |
| table_filter | 16M | 9.34 | 8.38 | -0.96 | -10.3% | -1.32 to -0.54 | 1.65 to 0.72 |
| table_filter | 64M | 32.84 | 29.77 | -3.07 | -9.4% | -3.58 to -2.66 | 3.62 to 0.75 |
| table_combine | 16M | 8.02 | 8.06 | +0.04 | +0.5% | -0.02 to +0.14 | 0.42 to 0.46 |
| table_combine | 64M | 30.62 | 30.45 | -0.17 | -0.6% | -0.29 to +0.01 | 0.52 to 0.54 |
| column_sort_i64 | 16M | 29.10 | 29.20 | +0.10 | +0.3% | -0.23 to +0.29 | 0.99 to 1.01 |
| column_sort_i64 | 64M | 119.21 | 117.65 | -1.55 | -1.3% | -1.95 to -0.87 | 1.20 to 1.10 |
| chunked_sort_f64_desc | 16M | 27.78 | 27.91 | +0.13 | +0.5% | -0.09 to +0.32 | 0.99 to 0.97 |
| chunked_sort_f64_desc | 64M | 113.41 | 112.75 | -0.66 | -0.6% | -0.97 to +0.47 | 1.43 to 1.35 |
| chunked_sort_dictionary | 16M | 9.92 | 9.78 | -0.14 | -1.5% | -0.80 to +0.50 | 1.35 to 1.54 |
| chunked_sort_dictionary | 64M | 33.60 | 33.41 | -0.20 | -0.6% | -0.29 to -0.05 | 1.28 to 1.32 |
| table_sort_2key | 16M | 37.98 | 37.59 | -0.39 | -1.0% | -0.49 to -0.22 | 1.60 to 1.45 |
| table_sort_2key | 64M | 157.24 | 156.04 | -1.20 | -0.8% | -1.85 to +0.01 | 2.43 to 2.11 |
| chunked_invert_i64 | 16M | 5.37 | 4.99 | -0.38 | -7.2% | -0.71 to -0.25 | 0.70 to 0.36 |
| chunked_invert_i64 | 64M | 21.86 | 20.21 | -1.65 | -7.5% | -1.80 to -1.40 | 1.76 to 0.49 |

Validation on the M4 Max (macOS 26.6.2, Xcode 26.4, Python 3.13.3, PyArrow
20.0.0, NumPy 2.5.2), after the review fixes:

| Check | Result |
|---|---|
| Metal build, every ctest variant (plain, poisoned, Metal storage, validated) | 43/43 |
| `cpu-only`, `cpu-asan-ubsan` presets | 22/22 each |
| `metal-asan-ubsan`, `metal-tsan` presets | 43/43 each |
| `tests/s1`, `tests/pandas` on the Metal library | 175 and 13 passed |
| `tests/s1`, `tests/pandas` on the CPU-only library | 175 (29 GPU skips) and 13 (1 skip) passed |
| Clean copy without `../metal-graph` | builds, 43/43, metallib unchanged |
| Mutation suites | `seed.json` 16/16 killed (95 s); `x0.json` 22 killed, 2 argued equivalents (136 s) |

### November 6 integration checks

Review of [PR #3](https://github.com/tabulai/metal-arrow/pull/3) found two
additional problems. The Python primitives now reject integer options that
would wrap at the C boundary. They also check input dimensions before NumPy
can turn a scalar into a one-element array. The mutation runner resolves each
target inside its private source copy before reading or editing it. This also
covers symlinks in parent directories.

The owner accepted the measured 7–19% speedups outside the ±5% band for X0.
The largest slower median was 1.3%.

Both the M4 Max (macOS 26.6.2) and the M1 Ultra (macOS 26.5.1) passed all
173 native tests across the five presets. The Metal, Metal ASan/UBSan and
Metal TSan runs each passed 43 tests. CPU-only and CPU ASan/UBSan each passed 22.
On the M1, Xcode 16.3 built the regular tests and compiled the Metal kernels.
Its sanitizers failed during process startup. The three sanitizer presets passed
with Xcode 26.4's C/C++ compiler and matching runtime on the same M1, using the
Xcode 16.3 SDK and Metal compiler. The [build instructions](s1/ownership.md#merge-rule)
record how to select this combination.

With the Python fixes, each host ran 176 S1 and 13 pandas tests on both the
Metal and CPU-only libraries, including the poisoned-storage runs. All passed
on Metal. The CPU-only runs skipped 29 S1 and one pandas test requiring a GPU.
At commit `4217cff`, both hosts caught all 16 seed mutations and 22 of 24 X0
mutations. The two survivors match the existing equivalence arguments.

On each Mac, all 35,660 upstream pandas 3.0.5 test cases produced the same
outcome with and without acceleration. The comparison covered Arrow and
string extension arrays, DataFrame sorting, iloc, loc and frame indexing.
Each run recorded 32,346 passes, 2,726 skips, 551 expected failures and 37
unexpected passes, with zero failures or errors.

## 2026-11-04 — Transparent pandas acceleration; zero-copy re-import of own exports

Commit 9254250, merged as PR #2, makes the checkout an installable Python
package and adds `metal_arrow.pandas`, which routes unchanged pandas code on
Arrow-backed dtypes through the native core
([README](../README.md#transparent-pandas-acceleration-experimental)). Importing
the module changes nothing; `enable()` installs the patches.

- **Package.** `pip install .` builds a wheel through scikit-build-core that
  bundles `libmetalarrow` with Metal enabled (`pyproject.toml` and the `SKBUILD`
  install rule in `CMakeLists.txt`). It needs pandas 3.0.x, PyArrow 20 or later,
  NumPy 2 or later and Python 3.11 or later. `metal_arrow._ffi` declares the
  ctypes signatures. `_context` holds one process-wide context, on Metal storage
  when available and CPU storage otherwise, behind one lock. `_residency` keeps
  imported columns and exported native results resident between calls, keyed by
  type and buffer addresses and evicted least recently used first, within
  `MA_RESIDENCY_BYTES` (default half the native memory limit). The explicit API
  offers `take`, `filter` and `sort_indices` on PyArrow arrays.
- **Patches.** `enable()` patches `ArrowExtensionArray.take`, `__getitem__` with
  a NumPy Boolean mask, `argsort` and `pandas.core.sorting.lexsort_indexer`. It
  also scopes a memo around `BaseBlockManager.take`, so a frame's columns import
  one indexer once. Each patch checks the operation, row count, type and options
  and otherwise calls the saved original. Multi-key sorts with a NaN float key, a
  string key or a `Categorical` key keep pandas' path. Native errors fall back
  unless `MA_PANDAS_STRICT=1`. On Metal storage the drop-in forces GPU execution
  (`MA_PANDAS_EXECUTION` overrides it); native AUTO still selects the CPU.
  `status()` reports native and fallback calls with their reasons, residency
  hits and GPU counters.
- **Thresholds.** `bench/pandas_dropin/sweep.py --write` records, per chip, the
  smallest tested size from which the native route won at every larger tested
  size, in `python/metal_arrow/pandas/thresholds.json`. For the Apple M4 Max:
  multi-key sort 262,144 rows, take 2,097,152, single-key argsort 4,194,304, and
  Series mask filter never (stored as 2^62: the native route did not win at the
  largest tested size, 4,194,304 rows). The sweep's timings are not checked in.
  Every other chip, the M1 Ultra included, uses the unmeasured defaults in
  `python/metal_arrow/pandas/_routing.py`: 262,144 rows for take and filter,
  32,768 for argsort and multi-key sort.
- **Own exports re-import without copying**
  ([ADR 0007](adr/0007-own-export-reimport.md), amending the copy policy of
  [ADR 0002](adr/0002-arrow-snapshot-ownership.md)). Each live exported buffer
  is registered by its first byte. After the usual full validation, an imported
  buffer whose normalized bytes are exactly a registered buffer of the same
  context and process is retained, not copied, and not reserved again.
  `copied_bytes` counts only copied bytes. `MA_COPY_NEVER` now succeeds when
  nothing would be copied and otherwise returns `MA_ENOTSUP` without consuming
  the roots; stream imports decide chunk by chunk. A PyArrow slice of an export
  still copies the buffers it moves ([Arrow columns](s1/arrow-columns.md)).

Tests:

- **Native.** Column, stream and table tests re-import exports directly, after a
  consumer moved the root, and under each copy policy. They check copied bytes,
  accounting and buffer identity, and that other contexts, consumer slices, set
  tail bits and substituted buffers are snapshotted
  (`tests/native/arrow_column_test.cpp`, `arrow_stream_test.cpp`,
  `arrow_table_test.cpp`).
- **Python.** Six new tests in `tests/s1/test_native_arrow.py` cover
  PyArrow-held exports, chained takes, cross-context imports, slices, foreign
  arrays and record-batch streams. `tests/pandas/test_dropin.py` has 12 tests:
  results equal to unpatched pandas with native-dispatch counters, exact
  fallbacks, NaN and signed zeros in single-key sorts, thresholds, residency
  reuse, four threads and GPU dispatch.
- **pandas suites.** `tests/pandas/pandas_suite_plugin.py` runs pandas' own
  suites with threshold 0 and strict mode. The README reports 31,853 passed with
  no difference from an unpatched run. No log of that run, and no native or
  Python suite totals, were recorded with the commit.

[Drop-in pipeline measurements](../bench/results/pandas-dropin/m4-max-2026-11-04/README.md),
with every sample in the JSON companion, time one unmodified pandas pipeline
(filter, two-key sort, `iloc` sample, timestamp sort, `head(1000)`) on
Arrow-backed dtypes, with and without `enable()`. They are medians of five calls
after one warm-up per route, conversions included, with outputs checked equal
first. "Cold" clears the residency cache before every call and "warm" keeps it;
the native buffer cache stays warm in both. As recorded:

| Rows | pandas ms | patched cold ms | patched warm ms | cold speedup | warm speedup |
|---:|---:|---:|---:|---:|---:|
| 1M | 86.8 | 36.2 | 35.7 | 2.40× | 2.43× |
| 4M | 366.8 | 184.9 | 141.8 | 1.98× | 2.59× |
| 16M | 2054.1 | 739.1 | 585.6 | 2.78× | 3.51× |
| 64M | 13853.6 | 1824.4 | 1105.1 | 7.59× | 12.54× |

Per pipeline call (`calls_per_pipeline` in `pipeline.json`), the two-key sort
ran natively at every size. At 1M rows it was the only native call: 20 takes,
one argsort and 10 Boolean-mask `__getitem__` calls fell back. At 4M rows 5 of
the 20 takes ran natively, at 16M all 20, and at 64M the argsort as well. The
Boolean-mask calls fell back at every size.

These are single-host, single-run results on the M4 Max, recorded at 4ffc9f1
with uncommitted changes, before the commit, using pandas 3.0.5, PyArrow 20.0.0,
NumPy 2.5.2, Python 3.13.3 and macOS 26.6.2. There is no M1 Ultra drop-in
record. They do not establish general speedups.

Known gap, found while planning X0: the multi-key sort gate checks float keys
for NaN but not for a key that holds both -0.0 and +0.0. Unpatched pandas 3.0.5
raises `ValueError` for such a sort, while the patched `lexsort_indexer` returns
a permutation and the sort succeeds. X0 adds the fallback.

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
