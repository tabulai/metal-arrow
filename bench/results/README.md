# Recorded evidence

The host routes compute `cum_sum`, the integer `where` operations and `rank`
straight from Polars buffers. Against the routes they replace, back to back at
16,777,216 rows on the M4 Max, `cum_sum` went from 5.72 ms to 1.60 ms,
`count_where` from 1.95 ms to 0.62 ms, a one-column filter from 3.88 ms to
1.51 ms and an `if_else` select from 8.04 ms to 2.07 ms. The average rank of
distinct 64-bit keys went from 50.5 ms to 11.1 ms, and of keys with 1,000
distinct values from 24.1 ms to 4.64 ms. Of 55 measured cases, 50 reached
twice the speed back to back and 51 after main-thread work. Those that did not
back to back are the filters at that size that keep half or nearly all of the
rows (1.4 to 1.9 times) and the ordinal rank of 1,048,576 distinct keys
(1.8 times).
[Host-route results](polars-poc/m4-max-2026-11-24-host-routes.md)

The record below predates the host routes.
On the M4 Max at 16,777,216 rows, Polars' `cum_sum` took 45.7 ms on a UInt64
column. The native prefix-sum scan returned the same sums in 5.8 ms from a
Polars Series to a Polars Series (7.8 times as fast), and in 1.8 to 4.0 ms on
its own with the data already in native buffers. After 200 ms of main-thread
work the Series-to-Series gain was 5.9 times, and at 262,144 rows the GPU
route was slower than Polars. Neither the Polars engine nor pandas accelerator
mode routes `cum_sum`, so this measures the primitive and not unchanged code.
[Polars `cum_sum` results](polars-poc/m4-max-2026-11-24-cum-sum.md)

In pandas accelerator mode on the M4 Max, a 16,777,216-row default frame
sorts 15 to 68 times faster, merges with a lookup table 5.5 to 14 times faster
and counts its groups 8.9 times faster. A group-by with a sum and a mean runs
2.0 times faster, and one on two keys is unchanged. [Default-frame results](pandas-accelerator/README.md)

The Polars engine qualification measures first use and repeat collection for a
16M-row star query on the M4 Max. It records native GPU dispatches and verifies
every result against an independent reference. [Polars engine results](polars-engine/README.md)

The November 8 M4 Max semi/anti join experiment compared Arrow C-stream
imports and batched Metal membership against the exact PR #27 and #28
builds and stock Polars. The candidate improved 31 of 32 repeat medians
against PR #28 and passed all 16 duplicate-key guards. It missed all four
1M unique-key restoration targets and was retired. The raw observations,
policy, and audits are preserved for those historical builds.
[Membership batching report and evidence](polars-relational/m4-max-2026-11-08-membership-batch.md)

For a fresh clone, fetch the archived PR head with
`git fetch origin refs/pull/30/head` before following the report's worktree
commands. The coordinator and worker run from the pinned revisions listed
there. [Historical benchmark coordinator](https://github.com/tabulai/metal-arrow/blob/a86ad86a90840af9e2b0f0538ecfef5ed3551c26/bench/polars_relational/membership_stream.py)

The November 7 M1 Ultra run measures all ten H2O group-by queries on merged commit `9736954`, from shared pandas input through pandas output. Metal Arrow recorded the lowest median in all 20 cases at 10M and 100M rows. All 492 reported outputs passed validation. [Complete comparison, raw samples and replay](h2o-merged-m1-ultra-2026-11-07/README.md)

At 100M rows on the M1 Ultra, H2O Q9 took 86.01 ms with Metal Arrow, 117.16 ms with DuckDB and 349.25 ms with PyArrow, from a shared pandas frame to a pandas result. [Q9 timings at both scales, accuracy checks and replay](h2o-q9-pandas-m1-ultra-2026-11-06/README.md)

On 100M rows from a prepared pandas 3.0.5 frame, the fused Metal paths took 11.81 ms for the single-key sum (Q1), 45.17 ms for three means (Q4) and 310.64 ms for three sums (Q5). DuckDB took 30.92, 74.92 and 496.33 ms. [Paired Q1/Q4/Q5 comparison, raw samples and replay](h2o-fused-q1-q4-q5-m1-ultra-2026-11-06/README.md)

The full M1 Ultra comparison covers eight H2O group-by queries from pandas input through pandas output. At 100M rows, Metal Arrow cut Q1 from 457.37 to 50.64 ms and Q10 from 10.65 to 3.81 s. Metal recorded lower median times than PyArrow on all eight queries at both sizes. DuckDB led Q1, Q4 and Q5 at both sizes. [Full suite results, per-query timings and replay](h2o-full-pandas-m1-ultra-2026-11-06/README.md)

The M1 Ultra completed the 100M-row H2O two-key sum in 40.87 ms and grouped top two in 98.09 ms from pandas 3.0.5 input through pandas output. DuckDB took 96.78 ms and 817.88 ms respectively. [Q2 and Q8 comparison across pandas versions, raw samples and replay](h2o-q2-q8-pandas-m1-ultra-2026-11-06/README.md)

Starting from a categorical pandas 3.0.5 frame, the optimized H2O Q7 path
on the M1 Ultra took 13.30 ms at 10M rows and 150.43 ms at 100M rows,
including pandas output. At 100M the previous Metal path took 603.93 ms,
DuckDB 1,315.59 ms and PyArrow 1,818.71 ms.
[Paired timings on both pandas versions, import profiles and replay](h2o-q7-import-m1-ultra-2026-11-06/README.md)

At 100M prepared rows on the M1 Ultra, H2O Q7 grouped maximum minus minimum
took 43.81 ms with fused Metal, 565.82 ms with the previous Metal sort,
483.22 ms with DuckDB and 1,449.88 ms with PyArrow. From the same prepared
pandas frame through pandas output, Metal took 605.87 ms, DuckDB 957.06 ms
and PyArrow 1,824.52 ms. [10M and 100M Q7 timings, checks and replay](h2o-q7-m1-ultra-2026-11-06/README.md)

At 100M rows on the M1 Ultra, H2O Q8 took 58.43 ms with grouped top-two
selection, 911.40 ms with the previous Metal sort, 885.02 ms with DuckDB,
and 35,413.95 ms with PyArrow. The timings include materializing both winners.
[10M and 100M Q8 samples, pandas timings and replay](h2o-q8-m1-ultra-2026-11-06/README.md)

On the M1 Ultra, H2O's 100M-row two-key sum took 18.64 ms with resident Metal
inputs and 285.03 ms from a pandas frame through pandas output. Corresponding
PyArrow times were 65.34 ms and 308.92 ms. [10M and 100M timings, controls and replay](h2o-two-key-m1-ultra-2026-11-06/README.md)

The [ordinary Polars snapshot sweep](polars-poc/m4-max-2026-11-06-owned-snapshot.md)
and [independent repeat](polars-poc/m4-max-2026-11-06-owned-snapshot-repeat.md)
compare parallel and serial copies of integer keys, including import, GPU count and
release against one Polars query. The [four-chunk IPC control](polars-poc/m4-max-2026-11-06-owned-snapshot-ipc.md)
also times strict zero-copy. The [copy probe and build patches](polars-poc/m4-max-2026-11-06-owned-snapshot-copy.json.gz)
record the choice of copy size and concurrency.

The [R4 pandas qualification on the M4 Max](pandas-dropin/r4-m4-max-2026-11-06/README.md)
covers pandas 3.0.5 and 3.1.1. Both versions passed the frozen 16M pipeline
target and exceeded the latency limit on smaller controls. The report links
the stock comparisons, single-route ablations and default-policy repeats.

The [first-read sweep](polars-poc/m4-max-2026-11-06-first-read.md) and
[independent repeat](polars-poc/m4-max-2026-11-06-first-read-repeat.md)
measure fresh IPC allocations with the shorter VM check against the previous
residency-enabled importer and a single Polars query. The
[disjoint-address control](polars-poc/m4-max-2026-11-06-fresh-read-distinct.md)
holds earlier inputs alive so their virtual ranges cannot recur.
[Import and command timings](polars-poc/m4-max-2026-11-06-fresh-read-import-profile.md)
separate page validation from the first GPU read.
The [independent-input comparison](polars-poc/m4-max-2026-11-06-fresh-read-independent.md)
also gives Polars first access to its own input and measures a parallel-copy
Metal prototype.

The [command submission comparison](polars-poc/m4-max-2026-11-06-submission-wait.md)
alternates the old and optimized importers across four pairs of runs. Its
two tables give end-to-end timings against one Polars query and the part of
the host wait spent outside GPU execution. Controls cover
[new IPC owners](polars-poc/m4-max-2026-11-06-submission-wait-fresh.md),
[a longer first-use repeat](polars-poc/m4-max-2026-11-06-submission-wait-first-use-repeat.md) and
[ordinary frames](polars-poc/m4-max-2026-11-06-submission-wait-ordinary.md).
The separate command profiles compare first and repeated reads of each key
using Metal's driver and GPU timestamps.
[Before](polars-poc/m4-max-2026-11-06-command-timeline-before.json) and
[after](polars-poc/m4-max-2026-11-06-command-timeline-after.json).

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
