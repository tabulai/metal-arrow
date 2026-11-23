# Recorded evidence

The [Polars engine qualification](polars-engine/README.md) checks unchanged
lazy star queries against independent references up to 16M rows and on real
airline routes. On a 40-core M4 Max the in-memory 16M-row engine collection
beat stock Polars by 2.07× on first use and 7.33× after one warm-up. The
report includes per-trial GPU dispatch counts and upstream Polars conformance.

The [direct-stream and batched semi/anti investigation](polars-relational/m4-max-2026-11-08-membership-batch.md)
compares 1M/16M complete first-use and repeat queries against exact PR #28 and
stock Polars 1.3.0/1.44.2, including startup, imports and host materialization.
The selected prototype submits dense build/probe together, improves 31 of 32
main repeat medians against PR #28 and passes all 16 duplicate guards. It still
fails all four unique-key restoration targets against PR #27, so the default
runtime is restored. All 16M first-use medians beat stock; all 1M first calls
lose. Separate steady runs, the discarded stream-only screen, full correctness
and ownership validation, and the original steady run's audit overlap are
preserved alongside the isolated repeat of that diagnostic.

The [1M semi/anti regression investigation](polars-relational/m4-max-2026-11-07-membership-import.md)
compares complete first-use and repeat calls with exact PR #28 and stock Polars
on both versions, with PR #27 unique-key anchors. The import-only prototype
fails all four restoration targets and two duplicate guards despite faster
16M repeats. A direct per-column filter prototype is also rejected. PR #28's
runtime and duplicate support are retained; the 1M regression remains unresolved.
The report includes the failed candidates and distinguishes GC-sensitive
second-call measurements from the separate steady batches.

The [native duplicate-key semi/anti comparison](polars-relational/m4-max-2026-11-07-duplicate-membership.md)
includes startup, input copies and complete materialization against exact PR #27
and stock Polars on both versions. Main duplicate cases beat PR #27 in every
paired trial; all 16M main cases also beat stock on first use and repeats.
The report preserves 1M first-use losses, near-parity current-version repeats,
unique-key regressions against PR #27, and sparse-key limitations.

The [PR #27 inner, semi and anti join comparison](polars-relational/m4-max-2026-11-07-join-modes.md)
extends explicit Polars relational coverage using native unique-key lookup and
host materialization. It compares ordered stock queries with complete first-use
and repeat calls on both versions, including imports, CPU diagnostics and
match-rate controls. All 50%-match repeat medians improve; all 1M first calls
and a high-match current-version inner repeat control lose. See the
[capability matrix](../../docs/polars-relational-coverage.md) for the full scope.

The [stock Polars relational baseline](polars-relational/m4-max-2026-11-06-stock.md)
times a filter, left join and grouped aggregation on Polars 1.3.0 and 1.44.2.
It includes the materialized join, stage timings, memory peaks and reproduction commands.
The [unique-dimension join comparison](polars-relational/m4-max-2026-11-06-left-join.md)
measures that materialized output with stock Polars, native CPU and Metal.
The [grouped aggregation comparison](polars-relational/m4-max-2026-11-06-grouped-star.md)
times the complete query and isolates the cost of row count, non-null count
and sum over the joined regions, including the null region.
The [fused query comparison](polars-relational/m4-max-2026-11-06-fused-star.md)
reruns PR #9 and stock Polars alongside a Metal query that skips both
intermediate frames. It reports first-use input import, repeated latency and peak memory.
The [fused input-import benchmark](polars-relational/m4-max-2026-11-06-fused-import.md)
measures copying ordinary mutable inputs into reused Metal buffers and checks repeat wins
against both earlier Metal paths and stock Polars.
The [prepared dimension benchmark](polars-relational/m4-max-2026-11-06-prepared-dimension.md)
measures how many fresh fact frames amortize one dimension snapshot and index,
including startup and preparation, against PR #11 and stock Polars.
The [zero-copy fact benchmark](polars-relational/m4-max-2026-11-06-zero-copy-facts.md)
compares borrowing both fresh fact columns with PR #12 and stock, including
dimension preparation and a separate ordinary-input staging control.
The [direct snapshot benchmark](polars-relational/m4-max-2026-11-06-direct-snapshot.md)
measures when ordinary mutable 1M- and 16M-row fact frames repay dimension preparation
against PR #13 and stock on both Polars versions.
The [startup and preparation benchmark](polars-relational/m4-max-2026-11-07-startup-preparation.md)
profiles cold device selection and dimension import, then measures crossover
against PR #14 and stock with the full cold cost on both versions.
The [pipeline startup benchmark](polars-relational/m4-max-2026-11-07-pipeline-startup.md)
measures build-time pipeline archives against PR #15 and stock, including archive loading,
first-use compilation or fallback, and every fresh fact import on both versions.
The [context startup benchmark](polars-relational/m4-max-2026-11-07-context-startup.md)
profiles native loading and joined initialization work, then checks fresh-frame
crossover against PR #16 and stock Polars with all startup costs included.
The [further context reduction benchmark](polars-relational/m4-max-2026-11-07-context-overlap.md)
compares application-metadata overlap and deferred Python bindings against PR #17
and stock, distinguishing three-frame median crossover from reliable wins.
The [application-metadata launch-order qualification](polars-relational/m4-max-2026-11-07-context-metadata.md)
tests further startup scheduling against PR #18 and stock. It records the rejected
prototype and confirms that reliable 1M crossover across both versions remains four frames.
The [concurrent OS-version startup benchmark](polars-relational/m4-max-2026-11-07-context-concurrent.md)
retains a small 1M first-use improvement against PR #19 after six predeclared checks.
Reliable crossover across both versions remains four frames, and 16M comparisons are mixed.
The [worker QoS qualification against PR #20](polars-relational/m4-max-2026-11-07-context-critical.md)
rejects a caller-bounded startup-priority prototype after only one of six predeclared checks passes.
PR #20 startup is restored; reliable 1M crossover remains four frames across both versions.
The [explicit companion bootstrap against PR #21](polars-relational/m4-max-2026-11-07-context-bootstrap.md)
fails four of six qualification checks and leaves production unchanged. In this round,
the unchanged baseline reaches sustained 90% stock wins at three 1M frames in all four
version/schedule cells; the prototype needs four in three cells. Prior-round variability
prevents attributing the baseline's result to a new optimization.
The [caller-probe/import overlap qualification against PR #22](polars-relational/m4-max-2026-11-07-context-prepare.md)
passes all six predeclared end-to-end checks. The explicit benchmark prototype
reaches sustained 90% stock wins from three 1M frames in all four version/schedule
cells, with all import/probe/join costs included. Production remains unchanged;
the report retains mixed 16M comparisons and later-prefix losses.

The [production opt-in startup API against PR #23](polars-relational/m4-max-2026-11-07-startup-api.md)
retains sustained 90% stock wins from three 1M frames and one 16M frame on both
versions, as does the successful PR #23 prototype in this round. API startup is
0.031–0.237 ms slower across all eight cells; the report includes all 96 prefix
rows, confirmation regressions and native ownership/packaging validation.

The [startup-overhead reduction against the PR #24 public API](polars-relational/m4-max-2026-11-07-startup-overhead.md)
passes all four prespecified 1M startup checks and saves 0.101–0.219 ms across
all eight startup cells with explicit library selection. Both arms retain
three-frame 1M and one-frame 16M crossovers; four first-result and two final-prefix
medians regress. The report preserves all 96 prefix rows and the shared-native proof.

The [startup helper consolidation and early Context bindings against PR #25](polars-relational/m4-max-2026-11-07-startup-binding.md)
pass all four strict 1M startup checks, saving 0.077–0.129 ms. Seven of eight
startup medians improve; three first-result and four final-prefix medians regress.
Both APIs retain three-frame 1M and one-frame 16M stock crossovers. All 96 prefixes
and the unchanged PR #24-origin native-core provenance are included.

The [R4 pandas qualification on the M4 Max](pandas-dropin/r4-m4-max-2026-11-06/README.md)
covers pandas 3.0.5 and 3.1.1. Both versions passed the frozen 16M pipeline
target and exceeded the latency limit on smaller controls. The report links
the stock comparisons, single-route ablations and default-policy repeats.

The [2–8 predicate sweep](polars-poc/m4-max-2026-11-06-small-count.md)
compares the optimized Metal kernel with one Polars query, including a fresh
key import on every call. The [matched baseline](polars-poc/m4-max-2026-11-06-small-count-before.md)
uses the previous kernel. The [second seed](polars-poc/m4-max-2026-11-06-small-count-confirmation.md)
and [101-repetition 1M-row run](polars-poc/m4-max-2026-11-06-small-count-1m-repeat.md)
show the variability near a tie. Separate runs cover
[fresh IPC owners](polars-poc/m4-max-2026-11-06-small-count-fresh.md) and
[ordinary Polars input](polars-poc/m4-max-2026-11-06-small-count-ordinary.md).
The [two-Mac comparison](polars-poc/2026-11-06-small-count-paired.md)
alternates main and the experiment and includes separate M4 control runs.

The [zero-copy integer-key benchmark](polars-poc/m4-max-2026-11-06-zero-copy-count.md)
compares a fresh guarded Metal registration, a copying Metal import, and a single
Polars query on the same immutable IPC-backed frame. The
[confirmation run](polars-poc/m4-max-2026-11-06-zero-copy-count-confirmation.md)
repeats the crossover with a second seed. Separate controls cover
[first use of fresh IPC owners](polars-poc/m4-max-2026-11-06-zero-copy-count-fresh.md),
[freezing an ordinary key inside the timer](polars-poc/m4-max-2026-11-06-zero-copy-count-ordinary.md),
and [skewed keys](polars-poc/m4-max-2026-11-06-zero-copy-count-skewed.md).

The [fused predicate-count benchmark](polars-poc/m4-max-2026-11-06-fused-count-many.md)
compares one GPU scan with one Polars query and repeated prepared Metal calls.
Each Metal measurement includes a fresh key import and release. A
[second sweep](polars-poc/m4-max-2026-11-06-fused-count-many-confirmation.md)
measures each batch size from one through 20, plus larger batches. The
[skewed-key run](polars-poc/m4-max-2026-11-06-fused-count-many-skewed.md) sets
about 95% of valid keys to zero and tests batches up to 1,024 predicates.

The [prepared integer-key benchmark](polars-poc/m4-max-2026-11-06-prepared-count-where.md)
measures a fresh key import, repeated scalar counts and release as one Metal
batch. It compares the batch against successive Polars Series sums and a
single Polars query evaluating the same predicates. A [second run](polars-poc/m4-max-2026-11-06-prepared-count-where-confirmation.md)
uses another data and scheduling seed with 31 repetitions near the crossover.
The [larger batches](polars-poc/m4-max-2026-11-06-prepared-count-where-large-batches.md)
extend the comparison to 128 and 256 predicates.

The [direct integer predicate count](polars-poc/m4-max-2026-11-06-count-where.md)
times the full path from a Polars frame to a scalar at 1M, 4M and 16M rows.
It includes two native Polars sums, both filter-and-height routes, and a
fresh Polars mask passed to Metal. The 4M-row [sparse](polars-poc/m4-max-2026-11-06-count-where-sparse.md)
and [dense](polars-poc/m4-max-2026-11-06-count-where-dense.md) runs vary the
match rate.

The [row-count benchmark](polars-poc/m4-max-2026-11-06-filter-count.md)
times native Polars and adapter routes at 1M, 4M and 16M rows with a shared
Boolean mask. A [fresh-mask comparison](polars-poc/m4-max-2026-11-06-filter-count-fresh.md)
wraps the same packed buffers in a new mask object before each call.
Separate 4M-row runs cover [1%](polars-poc/m4-max-2026-11-06-filter-count-sparse.md)
and [99%](polars-poc/m4-max-2026-11-06-filter-count-dense.md) mask density.

The [16M-row integer predicate benchmark](polars-poc/m4-max-2026-11-06-predicate.md)
compares native Polars, a fresh Polars mask passed to Metal, and the fused
Metal predicate. All routes return a materialized Polars result. Additional
4M-row runs cover [sparse](polars-poc/m4-max-2026-11-06-predicate-sparse.md)
and [dense](polars-poc/m4-max-2026-11-06-predicate-dense.md) predicates.

The [interleaved direct-scatter prototype](polars-poc/m4-max-2026-11-05-scatter-four-interleaved.md)
compares the previous fused filter with direct scatter at 16M rows. Separate
4M-row runs cover [no nulls](polars-poc/m4-max-2026-11-05-scatter-nonnullable.md),
[1% selection](polars-poc/m4-max-2026-11-05-scatter-sparse.md) and
[99% selection](polars-poc/m4-max-2026-11-05-scatter-dense.md); raw samples
and timing boundaries accompany every run.

The [interleaved fused-filter prototype](polars-poc/m4-max-2026-11-05-fused-interleaved.md)
alternates the packed and two-command-buffer libraries at 16M rows. Its paired
[sequential matrix](polars-poc/m4-max-2026-11-05-fused-comparison.md) reports
1M, 4M and 16M workloads and preserves individual samples and source hashes.

The [interleaved packed-filter comparison](polars-poc/m4-max-2026-11-05-filter-interleaved.md)
alternates before and after libraries on 16M-row Polars workloads. A separate
[sequential matrix](polars-poc/m4-max-2026-11-05-filter-comparison.md) reports
1M, 4M and 16M cases; the two runs have different absolute timings, so both are
retained with their raw samples and timing boundaries.

The [2026-11-05 Polars import comparison](polars-poc/m4-max-2026-11-05-import-comparison.md)
compares eager numeric Series and DataFrame take/filter end to end on the M4 Max
before and after faster bitmap import. Afterward Metal was faster on the measured
4M- and 16M-row takes, while Polars remained faster on filters. The linked
records include raw samples, GPU dispatch checks, source hashes and timing
boundaries. The [original proof-of-concept run](polars-poc/m4-max-2026-11-05/README.md)
is retained separately.

The [2026-11-03 M1 Ultra benchmark run](m1-ultra-2026-11-03/README.md) adds
all S1 suites, pandas examples and S0 workloads/profiles alongside the M4 Max
records below. Its forced GPU route beats PyArrow 23 in 34 of 36 matched
column/table comparisons, including every case at 16M and 64M rows. Full pandas
round trips accelerate the one-million-row sorts by 2.13–2.51×; take/filter
remain slower after conversion. The [comparison](m1-ultra-2026-11-03/comparison.md),
[chart](m1-ultra-2026-11-03/comparison-speedup.png) and
[audit](m1-ultra-2026-11-03/audit.md) retain the exact scope, raw samples and
validation. Original S0 pandas dtype failures are preserved separately from the
successful pandas 3.0.5 replay. Different package and source versions make the
two hosts' records independent measurements rather than a controlled hardware test.

The [2026-10-23 review follow-up](review-fixes-2026-10-23/README.md) records
pipeline-cache exception-safety regressions, refreshed graph build provenance
and passing native/S0/S1 correctness suites. It also records the boundary-probe
fix needed to measure retained endpoint copies in the updated graph consumer.

The [CSR construction measurements](s1-construction/m4/csr-build.md) time the
composition of metal-graph's `Graph::build` from the construction primitives,
on the native CPU route and forced on the GPU with the buffer cache on and off,
against `Graph::build` itself on the M4 Max, from `bench/s1/csr_build.py`. Every
case first matched `Graph::build`'s arrays byte for byte. The JSON companion has
every sample, per-build counters, source hashes and the metal-graph oracle's
provenance. They are routing inputs, not a release or speedup claim.

The [native CPU selection comparison](s1-cpu-selection/m4/comparison.md) sets
the rewritten CPU take, filter and combine routes against the original record,
by case and size. It comes from `bench/s1/compare_columns.py`, using the
[final record](s1-cpu-selection/m4/gpu-columns.md) and the GPU column record
below. The [first pass](s1-cpu-selection/m4/first-pass/comparison.md) keeps its
own record. The [multi-chunk comparison](s1-cpu-selection/m4/multi-chunk.md)
sets the final record against the first pass. Sorts and inversion, which did
not change, serve as a noise check.

The [S1 GPU column route measurements](s1-columns/m4/gpu-columns.md) time the
forced-GPU column, chunk and table routes against the native CPU routes and
PyArrow on the M4 Max, from `bench/s1/gpu_columns.py`. Each case first checks
that the GPU and CPU results are equal; the JSON companion has every sample and
the source and library hashes. They are routing inputs, not a speedup claim.

The [buffer cache comparison](s1-reuse/m4/comparison.md) records same-session
before, after and cache-disabled runs of the native routes on the M4 Max,
generated by `bench/s1/compare.py` from their JSON records.

The [S1 GPU primitive measurements](s1-gpu/m4/gpu-primitives.md) time the first
forced-GPU routes against the native CPU route, NumPy and PyArrow on the M4 Max.
The [M1 Ultra primitive run](m1-ultra-2026-11-03/s1-primitives/gpu-primitives.md)
provides the corresponding three-size matrix on that host. Their JSON companions
have every sample, output digests and source hashes. Raw scan/sort baselines have
documented semantic differences; these are routing inputs, not release claims.

The [Arrow representation validation](s1-arrow/validation.md) records the next
S1 increment: columns, chunks, schema preservation and native Arrow C ownership.
It preserves the earlier foundation evidence below as a historical checkpoint.

The [S1 validation record](s1/validation.md) covers the first shared storage and
native CPU increment. It records correctness checks, not a performance result
or completion of S1. The S0 reports below retain their original source hashes.

[S0 closure summary](s0-closure.md) and [gate/hash record](s0-closure.json)
identify the final validated S0 reference scope.

| Host | Full contracts and six incumbent pipelines | Isolated process/RSS profiles |
|---|---|---|
| M4 Max | [smoke](s0-closure-m4-smoke.md), [medium](s0-closure-m4-medium.md), [large](s0-closure-m4-large.md) | [medium](s0-profile-m4-medium.md), [large](s0-profile-m4-large.md), [graph CPU](s0-profile-m4-graph-cpu.md) |
| M1 Ultra | [smoke](m1-ultra/s0-closure-m1-smoke.md), [medium](m1-ultra/s0-closure-m1-medium.md), [large](m1-ultra/s0-closure-m1-large.md) | [medium](m1-ultra/s0-profile-m1-medium.md), [graph CPU](m1-ultra/s0-profile-m1-graph-cpu.md) |

Each Markdown report has a JSON companion with individual samples, source and
binary hashes, checksums, timing boundaries, copy accounting and limitations.
The graph extensions have verified isolated build records for their respective
hosts. Performance suites run sequentially on each machine.

The earlier `s0-2026-10-20-{smoke,medium}` files retain the raw PyArrow 20
empty-sliced-chunk failure. Closure uses the explicit normalization route and
tests that it succeeds; the upstream raw behavior remains diagnostic.

`preliminary/` retains P1 timing revision 1, which included Python checksum
serialization inside the timer. Closure uses timing revision 2. Do not compare
these timing boundaries directly. No slow samples were discarded.

The capability manifest was frozen before final runs and therefore retains
`pending_final_reports`. Its resolved gate decisions are in `s0-closure.json`;
the frozen input is preserved so its hashes remain reproducible.

Both hosts have 128 GiB and run macOS 26. No S0 closure report establishes macOS 15 runtime,
physical low-memory behavior, a production Metal Arrow engine, accelerated
speedup or release acceptance. The memory model and RSS observations are
explicitly narrower than production allocation admission.
