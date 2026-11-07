# Materialized Polars inner, semi and anti joins

The adapter now implements ordered inner, semi and anti joins for one same-named `Int64` key with unique matchable right keys. Existing native lookup supplies row positions; Polars performs host filtering and, for inner joins, payload gathering. This adds supported relational operations, not a general GPU join engine or a new automatic-routing policy.

On the nominal 50%-match fixtures, every repeat median beats the equivalent ordered stock query across both sizes and versions, in both the 10-block primary and five-block confirmation schedules. Primary repeat speedups range from **1.06× to 4.34×**; confirmation ranges from **1.13× to 4.13×**. Across those repeat comparisons, GPU wins 179/180 matched trials. Repeats still copy/import the ordinary input keys and rebuild the lookup; no prepared join index is reused.

First use is substantially less favorable. **Every 1M first-call median loses to stock**, at roughly 25–28.4 ms versus 4.7–8.4 ms on the 50% fixtures, including initialization and lazy join import. At 16M, first calls win for semi/anti on both versions and inner on Polars 1.3.0, but **Polars 1.44.2 inner loses**: 111.545 versus 88.842 ms primary and 113.089 versus 92.454 ms confirmation. Its repeat gain is also small: 1.06× primary, with 9/10 paired wins, and 1.13× confirmation.

Match rate changes the conclusion. In the three-block **1M/90%-match/Polars 1.44.2 inner** control, the GPU repeat is slower: **6.199 versus 4.014 ms**, with 0/3 paired wins. The 10%-match current-version anti repeat is nearly tied at 1.04× and 2/3 wins. All match-control first calls lose. These controls and the full CPU/unordered comparisons appear below; they prevent a blanket claim that these modes are always faster.

The separate 16M inner replay spends about **33 ms on host gathering in Polars 1.3.0 and 44 ms in 1.44.2**, versus about 13 ms in the lookup/import/export interval. This identifies host payload materialization as a concrete next optimization target. The intervals are instrumented host wall spans, not native device timings. Ordered old-version inner stock also pays for a source ordinal, sort and drop inside its query; the unordered stock diagnostic makes that cost visible without using a different output contract as the speedup baseline.

All **960 timed materialized outputs and 12 separate replay outputs** match the independent frozen NumPy oracle. The complete source/HEAD/native-origin/archive guard passes. The timed performance scope is a dense unique integer build domain with nullable numeric payloads and no right-key nulls; mixed payloads, sparse/null matching, duplicates and validation behavior are semantic tests, not large-scale performance claims. The feature is retained for its verified supported semantics, with the measured slower cells explicit.

## Primary and confirmation: complete ordered results

All times are milliseconds. First use includes the shipped startup API and lazy join-module import; repeats reimport/reindex the existing frames. `×` is stock/GPU marginal-median ratio; above 1 favors GPU. `Δ paired` is the median of GPU minus matched stock, so a negative value favors GPU. Wins are individual matched blocks. Values are rounded only for display; raw results retain full precision.

### Primary (10 matched blocks)

| Rows | Polars | Mode | Call | Stock ms | GPU ms | × | GPU wins | Δ paired ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1M | 1.3.0 | inner | first | 8.403 | 27.562 | 0.30 | 0/10 | 19.203 |
| 1M | 1.3.0 | inner | repeat | 6.947 | 4.142 | 1.68 | 10/10 | -2.790 |
| 1M | 1.3.0 | semi | first | 6.254 | 25.893 | 0.24 | 0/10 | 19.561 |
| 1M | 1.3.0 | semi | repeat | 5.436 | 2.402 | 2.26 | 10/10 | -3.241 |
| 1M | 1.3.0 | anti | first | 6.197 | 25.304 | 0.24 | 0/10 | 19.135 |
| 1M | 1.3.0 | anti | repeat | 5.429 | 2.263 | 2.40 | 10/10 | -3.106 |
| 1M | 1.44.2 | inner | first | 5.842 | 28.397 | 0.21 | 0/10 | 22.746 |
| 1M | 1.44.2 | inner | repeat | 4.773 | 3.959 | 1.21 | 10/10 | -0.728 |
| 1M | 1.44.2 | semi | first | 4.875 | 25.896 | 0.19 | 0/10 | 21.116 |
| 1M | 1.44.2 | semi | repeat | 3.479 | 2.159 | 1.61 | 10/10 | -1.361 |
| 1M | 1.44.2 | anti | first | 4.716 | 25.729 | 0.18 | 0/10 | 21.089 |
| 1M | 1.44.2 | anti | repeat | 3.422 | 2.306 | 1.48 | 10/10 | -1.108 |
| 16M | 1.3.0 | inner | first | 155.725 | 102.382 | 1.52 | 10/10 | -52.969 |
| 16M | 1.3.0 | inner | repeat | 148.318 | 63.234 | 2.35 | 10/10 | -85.945 |
| 16M | 1.3.0 | semi | first | 95.238 | 53.996 | 1.76 | 10/10 | -40.749 |
| 16M | 1.3.0 | semi | repeat | 88.440 | 20.620 | 4.29 | 10/10 | -67.662 |
| 16M | 1.3.0 | anti | first | 95.293 | 53.618 | 1.78 | 10/10 | -42.145 |
| 16M | 1.3.0 | anti | repeat | 89.322 | 20.604 | 4.34 | 10/10 | -68.747 |
| 16M | 1.44.2 | inner | first | 88.842 | 111.545 | 0.80 | 0/10 | 24.811 |
| 16M | 1.44.2 | inner | repeat | 77.198 | 72.514 | 1.06 | 9/10 | -4.942 |
| 16M | 1.44.2 | semi | first | 68.706 | 53.858 | 1.28 | 10/10 | -14.394 |
| 16M | 1.44.2 | semi | repeat | 61.688 | 21.368 | 2.89 | 10/10 | -40.907 |
| 16M | 1.44.2 | anti | first | 69.169 | 53.957 | 1.28 | 10/10 | -15.513 |
| 16M | 1.44.2 | anti | repeat | 61.834 | 20.693 | 2.99 | 10/10 | -41.305 |

### Confirmation (5 matched blocks)

| Rows | Polars | Mode | Call | Stock ms | GPU ms | × | GPU wins | Δ paired ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1M | 1.3.0 | inner | first | 8.301 | 27.535 | 0.30 | 0/5 | 19.167 |
| 1M | 1.3.0 | inner | repeat | 7.224 | 4.221 | 1.71 | 5/5 | -3.001 |
| 1M | 1.3.0 | semi | first | 6.112 | 25.633 | 0.24 | 0/5 | 19.579 |
| 1M | 1.3.0 | semi | repeat | 5.567 | 2.344 | 2.38 | 5/5 | -3.438 |
| 1M | 1.3.0 | anti | first | 6.235 | 25.303 | 0.25 | 0/5 | 19.236 |
| 1M | 1.3.0 | anti | repeat | 5.574 | 1.959 | 2.85 | 5/5 | -3.543 |
| 1M | 1.44.2 | inner | first | 5.905 | 27.971 | 0.21 | 0/5 | 22.159 |
| 1M | 1.44.2 | inner | repeat | 4.857 | 4.070 | 1.19 | 5/5 | -0.788 |
| 1M | 1.44.2 | semi | first | 4.751 | 26.804 | 0.18 | 0/5 | 21.899 |
| 1M | 1.44.2 | semi | repeat | 3.540 | 2.090 | 1.69 | 5/5 | -1.456 |
| 1M | 1.44.2 | anti | first | 4.671 | 25.766 | 0.18 | 0/5 | 21.104 |
| 1M | 1.44.2 | anti | repeat | 3.642 | 2.344 | 1.55 | 5/5 | -1.326 |
| 16M | 1.3.0 | inner | first | 156.040 | 99.350 | 1.57 | 5/5 | -53.998 |
| 16M | 1.3.0 | inner | repeat | 146.293 | 62.330 | 2.35 | 5/5 | -84.985 |
| 16M | 1.3.0 | semi | first | 94.683 | 53.795 | 1.76 | 5/5 | -43.343 |
| 16M | 1.3.0 | semi | repeat | 85.924 | 20.828 | 4.13 | 5/5 | -64.551 |
| 16M | 1.3.0 | anti | first | 93.342 | 54.994 | 1.70 | 5/5 | -37.896 |
| 16M | 1.3.0 | anti | repeat | 88.108 | 21.701 | 4.06 | 5/5 | -66.344 |
| 16M | 1.44.2 | inner | first | 92.454 | 113.089 | 0.82 | 0/5 | 20.391 |
| 16M | 1.44.2 | inner | repeat | 80.342 | 70.890 | 1.13 | 5/5 | -7.347 |
| 16M | 1.44.2 | semi | first | 66.277 | 54.730 | 1.21 | 5/5 | -11.796 |
| 16M | 1.44.2 | semi | repeat | 65.074 | 21.112 | 3.08 | 5/5 | -42.970 |
| 16M | 1.44.2 | anti | first | 70.054 | 54.659 | 1.28 | 5/5 | -15.638 |
| 16M | 1.44.2 | anti | repeat | 60.454 | 22.174 | 2.73 | 5/5 | -39.299 |

## Match-rate controls (three matched blocks, 1M)

These are descriptive sensitivity controls using the primary fixture seed. Nominal rates exclude the additional effect of null left keys; exact matching counts appear below.

| Nominal matches | Polars | Mode | Call | Stock ms | GPU ms | × | GPU wins | Δ paired ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10% | 1.3.0 | inner | first | 6.228 | 26.156 | 0.24 | 0/3 | 19.928 |
| 10% | 1.3.0 | inner | repeat | 5.558 | 2.681 | 2.07 | 3/3 | -2.678 |
| 10% | 1.3.0 | semi | first | 4.640 | 24.807 | 0.19 | 0/3 | 20.123 |
| 10% | 1.3.0 | semi | repeat | 4.084 | 1.894 | 2.16 | 3/3 | -2.361 |
| 10% | 1.3.0 | anti | first | 6.006 | 25.825 | 0.23 | 0/3 | 19.721 |
| 10% | 1.3.0 | anti | repeat | 5.731 | 1.987 | 2.88 | 3/3 | -3.744 |
| 10% | 1.44.2 | inner | first | 5.614 | 26.710 | 0.21 | 0/3 | 20.938 |
| 10% | 1.44.2 | inner | repeat | 4.312 | 2.590 | 1.67 | 3/3 | -1.808 |
| 10% | 1.44.2 | semi | first | 3.668 | 25.546 | 0.14 | 0/3 | 21.882 |
| 10% | 1.44.2 | semi | repeat | 2.646 | 1.627 | 1.63 | 3/3 | -0.916 |
| 10% | 1.44.2 | anti | first | 4.503 | 25.720 | 0.18 | 0/3 | 21.187 |
| 10% | 1.44.2 | anti | repeat | 3.033 | 2.922 | 1.04 | 2/3 | -0.111 |
| 90% | 1.3.0 | inner | first | 9.626 | 28.984 | 0.33 | 0/3 | 19.376 |
| 90% | 1.3.0 | inner | repeat | 8.595 | 5.548 | 1.55 | 3/3 | -2.896 |
| 90% | 1.3.0 | semi | first | 6.041 | 25.680 | 0.24 | 0/3 | 19.639 |
| 90% | 1.3.0 | semi | repeat | 5.945 | 2.761 | 2.15 | 3/3 | -3.184 |
| 90% | 1.3.0 | anti | first | 4.496 | 25.737 | 0.17 | 0/3 | 20.904 |
| 90% | 1.3.0 | anti | repeat | 3.999 | 2.040 | 1.96 | 3/3 | -1.950 |
| 90% | 1.44.2 | inner | first | 5.576 | 30.392 | 0.18 | 0/3 | 24.739 |
| 90% | 1.44.2 | inner | repeat | 4.014 | 6.199 | 0.65 | 0/3 | 1.800 |
| 90% | 1.44.2 | semi | first | 4.403 | 25.747 | 0.17 | 0/3 | 21.394 |
| 90% | 1.44.2 | semi | repeat | 3.139 | 2.317 | 1.35 | 3/3 | -0.941 |
| 90% | 1.44.2 | anti | first | 3.810 | 26.270 | 0.15 | 0/3 | 22.208 |
| 90% | 1.44.2 | anti | repeat | 2.867 | 2.089 | 1.37 | 3/3 | -0.804 |

## Forced CPU diagnostic (three matched primary blocks)

The CPU route uses the same Metal-capable startup context, then executes the native lookup on CPU. Stock medians here use the same first three primary blocks, rather than the ten-block primary median. These are small diagnostics, not CPU-only startup results.

| Rows | Polars | Mode | Call | Matched stock ms | CPU ms | × | CPU wins | Δ paired ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1M | 1.3.0 | inner | first | 8.504 | 16.219 | 0.52 | 0/3 | 7.715 |
| 1M | 1.3.0 | inner | repeat | 6.957 | 6.013 | 1.16 | 3/3 | -0.945 |
| 1M | 1.3.0 | semi | first | 6.170 | 14.033 | 0.44 | 0/3 | 7.863 |
| 1M | 1.3.0 | semi | repeat | 5.374 | 4.086 | 1.32 | 3/3 | -1.315 |
| 1M | 1.3.0 | anti | first | 6.234 | 14.236 | 0.44 | 0/3 | 8.035 |
| 1M | 1.3.0 | anti | repeat | 5.437 | 4.131 | 1.32 | 3/3 | -1.230 |
| 1M | 1.44.2 | inner | first | 5.714 | 17.195 | 0.33 | 0/3 | 11.482 |
| 1M | 1.44.2 | inner | repeat | 4.641 | 6.067 | 0.76 | 0/3 | 1.426 |
| 1M | 1.44.2 | semi | first | 5.039 | 14.297 | 0.35 | 0/3 | 9.258 |
| 1M | 1.44.2 | semi | repeat | 3.471 | 4.239 | 0.82 | 0/3 | 0.807 |
| 1M | 1.44.2 | anti | first | 4.646 | 14.301 | 0.32 | 0/3 | 9.713 |
| 1M | 1.44.2 | anti | repeat | 3.418 | 4.319 | 0.79 | 0/3 | 0.894 |
| 16M | 1.3.0 | inner | first | 155.766 | 134.132 | 1.16 | 3/3 | -21.482 |
| 16M | 1.3.0 | inner | repeat | 149.015 | 107.029 | 1.39 | 3/3 | -41.986 |
| 16M | 1.3.0 | semi | first | 94.934 | 89.851 | 1.06 | 3/3 | -5.236 |
| 16M | 1.3.0 | semi | repeat | 88.441 | 68.695 | 1.29 | 3/3 | -18.809 |
| 16M | 1.3.0 | anti | first | 95.272 | 91.083 | 1.05 | 3/3 | -4.189 |
| 16M | 1.3.0 | anti | repeat | 87.631 | 66.648 | 1.31 | 3/3 | -19.854 |
| 16M | 1.44.2 | inner | first | 88.969 | 140.650 | 0.63 | 0/3 | 51.681 |
| 16M | 1.44.2 | inner | repeat | 77.235 | 117.529 | 0.66 | 0/3 | 40.293 |
| 16M | 1.44.2 | semi | first | 68.909 | 89.535 | 0.77 | 0/3 | 22.003 |
| 16M | 1.44.2 | semi | repeat | 60.139 | 68.772 | 0.87 | 0/3 | 7.533 |
| 16M | 1.44.2 | anti | first | 66.581 | 91.035 | 0.73 | 0/3 | 21.652 |
| 16M | 1.44.2 | anti | repeat | 65.150 | 66.418 | 0.98 | 1/3 | 2.980 |

## Unordered stock-inner diagnostic

The requested adapter contract preserves left order. This diagnostic deliberately removes that requirement from stock; it therefore has no GPU speedup column. Ordered and unordered values below use the same three primary blocks. Their difference includes any plan changes caused by ordering, and does not isolate a sort kernel.

| Rows | Polars | Call | Ordered stock ms | Unordered stock ms | Ordered policy |
| --- | --- | --- | --- | --- | --- |
| 1M | 1.3.0 | first | 8.504 | 6.529 | ordinal_sort_drop |
| 1M | 1.3.0 | repeat | 6.957 | 5.939 | ordinal_sort_drop |
| 1M | 1.44.2 | first | 5.714 | 6.203 | maintain_order_left |
| 1M | 1.44.2 | repeat | 4.641 | 4.733 | maintain_order_left |
| 16M | 1.3.0 | first | 155.766 | 124.046 | ordinal_sort_drop |
| 16M | 1.3.0 | repeat | 149.015 | 116.482 | ordinal_sort_drop |
| 16M | 1.44.2 | first | 88.969 | 85.710 | maintain_order_left |
| 16M | 1.44.2 | repeat | 77.235 | 78.216 | maintain_order_left |

## Separate host-phase replay and counters

Each row is one instrumented warm GPU replay, after a verified untimed warmup. Intervals include wrapper overhead and are not substituted into first/repeat performance numbers. Lookup includes native imports, build, dispatch/wait and row-position export; filtering/gathering/assembly remains Polars host work. The spans do not cover every Python/Polars operation and must not be read as native GPU-device timing.

| Rows | Polars | Mode | Replay ms | Lookup ms | Filter ms | Gather ms | Assemble ms | GPU dispatches | Copied MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1M | 1.3.0 | inner | 3.822 | 1.387 | 0.610 | 1.374 | 0.002 | 3 | 9.568 |
| 1M | 1.3.0 | semi | 2.148 | 1.500 | 0.573 | 0.000 | 0.000 | 3 | 9.568 |
| 1M | 1.3.0 | anti | 2.629 | 1.983 | 0.567 | 0.000 | 0.000 | 3 | 9.568 |
| 1M | 1.44.2 | inner | 3.522 | 1.166 | 0.425 | 1.636 | 0.003 | 3 | 9.568 |
| 1M | 1.44.2 | semi | 1.954 | 1.244 | 0.601 | 0.000 | 0.000 | 3 | 9.568 |
| 1M | 1.44.2 | anti | 2.410 | 1.871 | 0.417 | 0.000 | 0.000 | 3 | 9.568 |
| 16M | 1.3.0 | inner | 62.003 | 12.643 | 8.174 | 33.390 | 0.007 | 3 | 153.092 |
| 16M | 1.3.0 | semi | 22.935 | 14.587 | 8.232 | 0.000 | 0.000 | 3 | 153.092 |
| 16M | 1.3.0 | anti | 21.036 | 12.402 | 8.299 | 0.000 | 0.000 | 3 | 153.092 |
| 16M | 1.44.2 | inner | 73.019 | 13.406 | 8.092 | 44.032 | 0.012 | 3 | 153.092 |
| 16M | 1.44.2 | semi | 20.436 | 12.078 | 8.223 | 0.000 | 0.000 | 3 | 153.092 |
| 16M | 1.44.2 | anti | 21.344 | 13.151 | 7.969 | 0.000 | 0.000 | 3 | 153.092 |

## Fixture cardinalities

Inner and semi have the same matching-row cardinality because the right key is unique. Anti keeps every unmatched left row, including null keys. Full schema/null/input/output digests and optimized stock plans are in the oracle bank.

| Fixture | Left rows | Right rows | Inner/semi rows | Anti rows |
| --- | --- | --- | --- | --- |
| primary-1m-50 | 1048576 | 131072 | 523110 | 525466 |
| primary-16m-50 | 16777216 | 2097152 | 8357791 | 8419425 |
| confirmation-1m-50 | 1048576 | 131072 | 521936 | 526640 |
| confirmation-16m-50 | 16777216 | 2097152 | 8355517 | 8421699 |
| match-10 | 1048576 | 131072 | 104402 | 944174 |
| match-90 | 1048576 | 131072 | 940343 | 108233 |

## Implemented coverage and limits

The public eager `metal_arrow.polars.join` now accepts `how="inner"`, `"semi"`, and `"anti"`, alongside the existing left join. The native route supports one same-named `Int64` key and a fully verified unique matchable right key domain. It obtains nullable row positions from the existing native lookup. Polars filters the left frame stably; inner joins also gather right payloads and assemble the output on the host. Semi and anti joins ignore right payload columns. A matching right row with a null payload is still a match because membership comes from its row position.

Default and `execution="auto"` requests delegate duplicate `m:m` builds to stock Polars. Explicit CPU/GPU requests reject unsupported duplicate builds, including semi/anti requests whose membership could in principle tolerate duplicates. No new native membership kernel, duplicate expansion, prepared join index, independent left/right key names, composite-key support or lazy execution engine is introduced. All native and duplicate-fallback results preserve left source order. Installed-version validation behavior remains explicit, including unsupported semi/anti validation and the older inner-join null-key validation case. The [coverage guide](../../../docs/polars-relational-coverage.md) separates this increment from the broader relational roadmap.

## Method and timing contract

The completed matrix contains 480 fresh timing processes and 960 fully materialized first/repeat results, followed by 12 separate instrumented GPU replays. Each of the three join modes has 10 primary and five confirmation stock/GPU blocks on both sizes and Polars versions. Primary CPU diagnostics use three blocks per cell. Nominal 10% and 90% match controls use three stock/GPU blocks per mode/version at 1M. Unordered stock-inner diagnostics use three blocks per size/version. The fixed randomized schedule seed is `20270212`; primary and confirmation fixture seeds are `20270210` and `20270211`. All timed subprocesses run sequentially, with other heavy jobs stopped. Symmetric native CPU/GPU preflights and bytecode compilation occur before the timing matrix.

Both arms begin with the same ordinary source frames and common dependencies already present. The first native timer starts before importing the shipped `prepare_polars()` API and includes its initialization, lazy resolution of `adapter.join`, input conversion/copies, right-key validation and indexing, lookup, waiting, host filtering/gathering and complete materialization. No adapter or context is imported before that timer. Stock executes one lazy join query and `.collect()`. Counters are read only after each timed call. The first result is verified and released before the repeat; repeats reuse the ordinary frames but reimport their keys and rebuild the native lookup every time. They do not use a prepared join index. Output/input hashing and oracle verification are outside timers. Memory observations are process-lifetime peaks including fixture preparation, not isolated incremental operator memory.

The authoritative result contract includes left source order. Polars 1.3.0 lacks an inner-join left-order option, so its stock query creates a left ordinal, joins, sorts and drops that ordinal inside the timer. Polars 1.44.2 requests `maintain_order="left"`. Stock semi/anti preserve left order on the measured versions. The separate unordered-inner diagnostic omits the ordering requirement; it is normalized only after its clock for value/multiplicity verification and is never an equivalent speedup comparator. Its timings show how much the requested ordered contract can matter, without isolating sorting alone from the different query plan.

The CPU diagnostic uses the same Metal-capable context and `prepare_polars()` API, followed by `execution="cpu"`. Its first-call startup therefore is not a CPU-only startup measurement. The three-block CPU, match-rate and unordered controls are descriptive. Reported speedups are ratios of matched marginal medians; paired differences and win counts retain the actual block pairing. They are not medians of per-trial ratios. There is no numerical performance retention gate or new automatic route selection; this increment is retained for supported relational semantics, with slower cells disclosed.

The large fixtures have 1,048,576 or 16,777,216 left rows and one-eighth as many right rows. Right keys are shuffled but span the dense unique domain `0..D-1`, contain no nulls, and use `nulls_equal=False`. Left keys contain nulls and out-of-domain values. Payloads are nullable `Int64`: left `amount` plus an independent source `row_id`, and right `region`. Columns have independent chunk boundaries. Approximate match rates are nominal generation settings; actual output cardinalities are preserved below. These measurements do not cover wide/mixed payload performance, sparse build keys, null-equal matching, duplicate expansion, or general many-to-many relational workloads. Small semantic tests cover the supported edge cases and fallback/refusal behavior separately.

An independent NumPy oracle indexes the actual shuffled dimension keys and selects rows from the original arrays without calling a Polars join or the adapter. It produces full ordered per-column SHA-256 digests, row counts, schemas and null counts. Both installed Polars versions match every frozen expected output before timing. Every timed first/repeat result and diagnostic replay is checked against the same bank; all worker source-frame digests must also match. The outer run guard pins the source commit, tracked implementation and harness, native input sources, library, selected/generated archive, immutable origin receipt, validation/equivalence receipts, policy and oracle bank before and after the run.

The separate warm replay wraps native lookup/import/export and Polars filtering/gathering/assembly. Its host spans include instrumentation and native waits; they are diagnostic wall intervals, not measured GPU-device stages. The timed samples themselves have no wrappers. Native counters establish that the GPU route dispatches lookup work and the forced CPU query route does not. Every measured GPU query records three dispatches; each native call copies 9,568,258 bytes at 1M or 153,092,098 bytes at 16M, including repeats. They do not turn host Polars materialization into a GPU operation.

## Correctness and build provenance

The [validation manifest](m4-max-2026-11-07-join-modes-validation.json) records 14 focused join tests on both native backends and both Polars versions. The full Metal suites run 111 tests per version; CPU suites run 96 with 17 expected skips each. Correctness-only native harness smokes verify 48 complete outputs across all three modes, both sizes, both versions and both execution routes. The full-suite unchanged archive-placement test initially used the previous wheel; the newly built complete wheel then passed package/source equality, actual native placement and join checks on both versions. Its separate packaged native artifact is identified in the manifest and is not the shared benchmark core.

The measured adapter is commit `ab245a7a8405b99c267abb9922e5983d73bf0d6d`, based on PR #26 commit `780f70589ff7919bd766638433795da6c90b6d83`. This is a new-operation comparison against stock Polars, not an acceleration comparison against an older adapter that lacks these modes. The benchmark core is reused unchanged from its exact PR #24 origin `05d5bdc341edc759c588707f8138db1fd1ead14e`. The [native-equivalence receipt](m4-max-2026-11-07-join-modes-native-equivalence.json) proves all 211 shared-build native inputs match origin, PR #26 and candidate sources, along with the 242 prior native/test inputs. Prior Metal 45/45 and CPU 24/24 CTest evidence is reused explicitly; no fresh common-core build or CTest run is claimed here. The complete new candidate wheel has its own build and smoke evidence.

## Environment and identities

| Item | Value |
| --- | --- |
| Machine | Apple M4 Max, macOS-26.6.2-arm64-arm-64bit-Mach-O |
| Python / NumPy / PyArrow | 3.13.3 / 2.5.2 / 20.0.0 |
| Polars | 1.3.0 and 1.44.2; UInt32 index; 16 threads |
| Measured commit | ab245a7a8405b99c267abb9922e5983d73bf0d6d |
| Native library SHA-256 | b48dad2fd0b7e50e87b9f6a954dd185133c70572a5698bc24899e2590fd7d220 |
| Selected/generated pipeline archive SHA-256 | 0d4fb791a0e8a8d83ae6ed063bb17a3c3a33c80a4c9c597ba8f4eeb136304d96 |
| Formal UTC | 2026-11-07T23:25:46.727453+00:00 to 2026-11-07T23:31:27.561288+00:00 |
| Verified formal outputs | 960 timed + 12 separate replay |

## Reproduction

Use the measured implementation and original common-core source as separate clean worktrees. These instructions regenerate the stock-verified oracle bank and the entire prespecified matrix; use unused output paths. The archived raw results and native receipt identify the exact binaries measured. A new build may differ in bytes across toolchains; record its own source/compiler/library/archive hashes instead of relabeling it as the original artifact.

```sh
repo_root="$(git rev-parse --show-toplevel)"
git worktree add --detach "$repo_root/.build/jm27-reproduce" ab245a7a8405b99c267abb9922e5983d73bf0d6d
git worktree add --detach "$repo_root/.build/jm27-core-origin" 05d5bdc341edc759c588707f8138db1fd1ead14e
cmake -S "$repo_root/.build/jm27-core-origin" -B "$repo_root/.build/jm27-reproduce-metal" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake --build "$repo_root/.build/jm27-reproduce-metal" --target macore -j 8
python3 -m venv "$repo_root/.build/jm27-reproduce-min"
python3 -m venv "$repo_root/.build/jm27-reproduce-current"
"$repo_root/.build/jm27-reproduce-min/bin/python" -m pip install numpy==2.5.2 pyarrow==20.0.0 polars==1.3.0
"$repo_root/.build/jm27-reproduce-current/bin/python" -m pip install numpy==2.5.2 pyarrow==20.0.0 polars==1.44.2
cd "$repo_root/.build/jm27-reproduce"
"$repo_root/.build/jm27-reproduce-current/bin/python" -B -m bench.polars_relational.join_modes \
  --python "$repo_root/.build/jm27-reproduce-min/bin/python" \
  --python "$repo_root/.build/jm27-reproduce-current/bin/python" \
  --freeze-oracles "$repo_root/.build/jm27-reproduce-oracles.json.gz" --threads 16
"$repo_root/.build/jm27-reproduce-current/bin/python" -B -m bench.polars_relational.join_modes \
  --python "$repo_root/.build/jm27-reproduce-min/bin/python" \
  --python "$repo_root/.build/jm27-reproduce-current/bin/python" \
  --library "$repo_root/.build/jm27-reproduce-metal/libmetalarrow.dylib" \
  --oracle-bank "$repo_root/.build/jm27-reproduce-oracles.json.gz" \
  --primary-blocks 10 --confirmation-blocks 5 --diagnostic-blocks 3 \
  --seed 20270212 --threads 16 --out "$repo_root/.build/jm27-reproduced.json.gz"
```

The coordinator clears inherited native/Polars settings, sets the requested thread count and source path, checks dependency identities against the bank, compiles package bytecode, and runs symmetric CPU/GPU preflights in fresh processes. It refuses an existing output file. Preserve an immutable build receipt next to the selected library, and use the archived outer driver to reproduce the additional exact-source/HEAD/receipt/archive before/after guard with appropriately updated local paths. The original `MA_LIBRARY` route deliberately selects the recorded common core; this is not a package-discovery or native rebuild performance comparison.

## Inspectable evidence

- [Complete samples, environments and counters](m4-max-2026-11-07-join-modes.json.gz)
- [Independent NumPy bank and both-version stock plans](m4-max-2026-11-07-join-modes-oracles.json.gz)
- [Independent audit summary](m4-max-2026-11-07-join-modes-audit-summary.json)
- [Prespecified performance policy](m4-max-2026-11-07-join-modes-policy.json)
- [Final before/after identity guard](m4-max-2026-11-07-join-modes-identities.json)
- [Validation and new-wheel manifest](m4-max-2026-11-07-join-modes-validation.json)
- [Unchanged common-native-core proof](m4-max-2026-11-07-join-modes-native-equivalence.json)
- [Original common-core build receipt](m4-max-2026-11-07-join-modes-reference-build.json)
- [Installed-version semantic probes](m4-max-2026-11-07-join-modes-semantics.json.gz)
- [Additional semantic probes](m4-max-2026-11-07-join-modes-semantics-extra.json.gz)
- [Semantic findings](m4-max-2026-11-07-join-modes-semantics-summary.json)
- [Complete new-wheel smoke](m4-max-2026-11-07-join-modes-wheel-smoke.json)
- [New-wheel placement checks](m4-max-2026-11-07-join-modes-wheel-placement.json)
- [Executed audit/orchestration/source bundle](m4-max-2026-11-07-join-modes-audit-evidence.json.gz)
- [Independent raw audit](m4-max-2026-11-07-join-modes-independent-audit.json)
