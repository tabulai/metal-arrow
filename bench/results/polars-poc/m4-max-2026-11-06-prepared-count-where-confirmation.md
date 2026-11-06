# Prepared integer count break-even on Apple M4 Max

Median total milliseconds for a batch of distinct integer predicates, from an eager Polars frame to an ordered tuple of Python counts. 31 shuffled repetitions per workload after 3 warmups. Each Metal batch includes a fresh key snapshot and release.

| Rows | Predicates | Prepared Metal | Prepare portion | Polars Series loop | Polars one query | One-shot Metal loop |
|---:|---:|---:|---:|---:|---:|---:|
| 4,194,304 | 1 | 0.917 | 0.492 | 0.501 | 0.662 | 0.781 |
| 4,194,304 | 2 | 1.060 | 0.490 | 0.990 | 0.726 | 1.450 |
| 4,194,304 | 3 | 1.725 | 0.494 | 1.482 | 0.695 | 2.731 |
| 4,194,304 | 4 | 2.098 | 0.483 | 1.943 | 0.734 | 3.323 |
| 4,194,304 | 5 | 2.041 | 0.491 | 2.355 | 0.732 | 4.232 |
| 4,194,304 | 6 | 2.306 | 0.503 | 2.825 | 0.769 | 4.786 |
| 4,194,304 | 7 | 3.306 | 0.495 | 3.320 | 0.796 | 6.178 |
| 4,194,304 | 8 | 2.942 | 0.501 | 3.778 | 0.789 | 6.347 |
| 4,194,304 | 12 | 3.103 | 0.493 | 5.577 | 0.855 | 8.789 |
| 4,194,304 | 16 | 6.753 | 0.508 | 7.459 | 1.336 | 12.388 |
| 4,194,304 | 20 | 5.664 | 0.505 | 9.348 | 1.475 | 14.921 |
| 4,194,304 | 24 | 7.685 | 0.504 | 11.094 | 1.521 | 19.970 |
| 4,194,304 | 32 | 10.097 | 0.510 | 14.799 | 2.101 | 24.129 |
| 4,194,304 | 64 | 17.633 | 0.501 | 29.295 | 3.787 | 47.178 |
| 16,777,216 | 1 | 3.156 | 1.997 | 2.035 | 1.995 | 3.245 |
| 16,777,216 | 2 | 3.692 | 2.026 | 4.025 | 2.123 | 6.337 |
| 16,777,216 | 3 | 4.213 | 1.998 | 6.003 | 2.186 | 9.587 |
| 16,777,216 | 4 | 4.761 | 2.014 | 7.999 | 2.251 | 12.849 |
| 16,777,216 | 5 | 5.119 | 2.005 | 9.947 | 2.273 | 16.087 |
| 16,777,216 | 6 | 6.329 | 1.993 | 11.900 | 2.342 | 18.834 |
| 16,777,216 | 7 | 6.747 | 2.008 | 13.880 | 2.437 | 22.317 |
| 16,777,216 | 8 | 7.185 | 1.996 | 15.865 | 2.537 | 25.755 |
| 16,777,216 | 12 | 10.507 | 1.996 | 23.804 | 3.645 | 38.201 |
| 16,777,216 | 16 | 10.925 | 2.004 | 31.719 | 5.578 | 50.229 |
| 16,777,216 | 20 | 14.445 | 2.015 | 39.483 | 6.208 | 62.316 |
| 16,777,216 | 24 | 13.718 | 1.992 | 47.260 | 6.772 | 75.644 |
| 16,777,216 | 32 | 18.626 | 2.002 | 63.029 | 8.981 | 99.250 |
| 16,777,216 | 64 | 42.750 | 2.001 | 125.606 | 17.969 | 196.601 |

Each cell below gives the first tested batch size where prepared Metal had a lower median, followed by the first size where it won at every remaining tested size. A dash means no such size was observed. Comparisons use unrounded medians.

| Rows | Versus Series loop | Versus one query | Versus both |
|---:|---:|---:|---:|
| 4,194,304 | 5 / 5 | — / — | — / — |
| 16,777,216 | 2 / 2 | — / — | — / — |

The four-column input has a single-chunk Int64 key with about 5% nulls and uniform integers in [-1,000,000, 1,000,000). Every route receives the same prefix of a fixed sequence of comparisons cycling through `>=`, `<`, `>`, `<=`, `==`, and `!=` with a different threshold for each. The first predicate is `i64 >= 0`. Null keys contribute zero. PyArrow independently verifies each count.

Prepared Metal synchronously returns one scalar per predicate. Preflight checks the single key import and zero column exports. Device counters verify one dispatch and command buffer per predicate for both Metal routes. The prepare portion is timed inside the same prepared call. The Series loop selects the key once inside the timer and sums each Boolean comparison. The single Polars query evaluates prebuilt aliased sum expressions together. All routes build their tuple of scalar results inside the timer.

Polars 1.44.2 with 16 threads, PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2. The JSON includes raw samples, GPU counters, thresholds, expected counts, source and loaded library hashes.
