# Prepared integer count break-even on Apple M4 Max

Median total milliseconds for a batch of distinct integer predicates, from an eager Polars frame to an ordered tuple of Python counts. 11 shuffled repetitions per workload after 2 warmups. Each Metal batch includes a fresh key snapshot and release.

| Rows | Predicates | Prepared Metal | Prepare portion | Polars Series loop | Polars one query | One-shot Metal loop |
|---:|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 128 | 17.580 | 0.144 | 13.934 | 1.731 | 36.113 |
| 1,048,576 | 256 | 33.910 | 0.139 | 27.977 | 3.170 | 68.963 |
| 4,194,304 | 128 | 32.761 | 0.528 | 57.938 | 7.235 | 99.161 |
| 4,194,304 | 256 | 59.842 | 0.520 | 114.101 | 14.010 | 196.352 |
| 16,777,216 | 128 | 76.100 | 2.006 | 247.314 | 33.298 | 392.340 |
| 16,777,216 | 256 | 136.136 | 2.008 | 497.746 | 71.675 | 785.880 |

Each cell below gives the first tested batch size where prepared Metal had a lower median, followed by the first size where it won at every remaining tested size. A dash means no such size was observed. Comparisons use unrounded medians.

| Rows | Versus Series loop | Versus one query | Versus both |
|---:|---:|---:|---:|
| 1,048,576 | — / — | — / — | — / — |
| 4,194,304 | 128 / 128 | — / — | — / — |
| 16,777,216 | 128 / 128 | — / — | — / — |

The four-column input has a single-chunk Int64 key with about 5% nulls and uniform integers in [-1,000,000, 1,000,000). Every route receives the same prefix of a fixed sequence of comparisons cycling through `>=`, `<`, `>`, `<=`, `==`, and `!=` with a different threshold for each. The first predicate is `i64 >= 0`. Null keys contribute zero. PyArrow independently verifies each count.

Prepared Metal synchronously returns one scalar per predicate. Preflight checks the single key import and zero column exports. Device counters verify one dispatch and command buffer per predicate for both Metal routes. The prepare portion is timed inside the same prepared call. The Series loop selects the key once inside the timer and sums each Boolean comparison. The single Polars query evaluates prebuilt aliased sum expressions together. All routes build their tuple of scalar results inside the timer.

Polars 1.44.2 with 16 threads, PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2. The JSON includes raw samples, GPU counters, thresholds, expected counts, source and loaded library hashes.
