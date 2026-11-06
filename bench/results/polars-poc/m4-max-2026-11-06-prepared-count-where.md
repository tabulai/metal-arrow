# Prepared integer count break-even on Apple M4 Max

Median total milliseconds for a batch of distinct integer predicates, from an eager Polars frame to an ordered tuple of Python counts. 15 shuffled repetitions per workload after 2 warmups. Each Metal batch includes a fresh key snapshot and release.

| Rows | Predicates | Prepared Metal | Prepare portion | Polars Series loop | Polars one query | One-shot Metal loop |
|---:|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 1 | 0.301 | 0.132 | 0.116 | 0.293 | 0.298 |
| 1,048,576 | 2 | 0.470 | 0.133 | 0.237 | 0.330 | 0.578 |
| 1,048,576 | 3 | 0.602 | 0.132 | 0.330 | 0.330 | 0.856 |
| 1,048,576 | 4 | 0.774 | 0.131 | 0.440 | 0.345 | 1.120 |
| 1,048,576 | 5 | 0.922 | 0.136 | 0.533 | 0.344 | 1.367 |
| 1,048,576 | 6 | 1.096 | 0.128 | 0.601 | 0.313 | 1.706 |
| 1,048,576 | 7 | 1.264 | 0.130 | 0.714 | 0.307 | 2.041 |
| 1,048,576 | 8 | 1.429 | 0.137 | 0.852 | 0.336 | 2.272 |
| 1,048,576 | 10 | 1.825 | 0.132 | 1.048 | 0.359 | 2.923 |
| 1,048,576 | 12 | 2.078 | 0.136 | 1.228 | 0.447 | 3.599 |
| 1,048,576 | 16 | 2.974 | 0.127 | 1.639 | 0.508 | 4.604 |
| 1,048,576 | 24 | 3.891 | 0.137 | 2.488 | 0.547 | 7.394 |
| 1,048,576 | 32 | 5.337 | 0.142 | 3.242 | 0.674 | 9.631 |
| 1,048,576 | 48 | 8.401 | 0.135 | 4.902 | 0.799 | 14.384 |
| 1,048,576 | 64 | 10.372 | 0.143 | 6.561 | 0.980 | 18.476 |
| 4,194,304 | 1 | 0.748 | 0.475 | 0.494 | 0.671 | 0.911 |
| 4,194,304 | 2 | 1.185 | 0.479 | 0.944 | 0.740 | 1.476 |
| 4,194,304 | 3 | 1.203 | 0.472 | 1.383 | 0.684 | 2.202 |
| 4,194,304 | 4 | 2.076 | 0.479 | 1.812 | 0.753 | 3.354 |
| 4,194,304 | 5 | 1.549 | 0.478 | 2.283 | 0.732 | 4.036 |
| 4,194,304 | 6 | 2.055 | 0.482 | 2.747 | 0.752 | 4.985 |
| 4,194,304 | 7 | 2.519 | 0.482 | 3.146 | 0.778 | 5.065 |
| 4,194,304 | 8 | 3.103 | 0.485 | 3.623 | 0.812 | 6.532 |
| 4,194,304 | 10 | 3.305 | 0.479 | 4.541 | 0.835 | 7.701 |
| 4,194,304 | 12 | 4.065 | 0.505 | 5.315 | 0.863 | 10.271 |
| 4,194,304 | 16 | 7.138 | 0.495 | 7.095 | 1.320 | 13.289 |
| 4,194,304 | 24 | 7.543 | 0.511 | 10.609 | 1.528 | 18.090 |
| 4,194,304 | 32 | 8.677 | 0.496 | 14.230 | 2.111 | 24.007 |
| 4,194,304 | 48 | 11.293 | 0.493 | 21.219 | 2.749 | 35.609 |
| 4,194,304 | 64 | 16.441 | 0.493 | 28.236 | 3.800 | 49.665 |
| 16,777,216 | 1 | 3.255 | 1.992 | 1.997 | 1.946 | 3.172 |
| 16,777,216 | 2 | 3.666 | 1.999 | 3.998 | 2.213 | 6.408 |
| 16,777,216 | 3 | 4.119 | 1.999 | 5.939 | 2.141 | 9.569 |
| 16,777,216 | 4 | 7.187 | 2.054 | 7.838 | 2.191 | 13.630 |
| 16,777,216 | 5 | 5.896 | 2.011 | 9.826 | 2.204 | 15.721 |
| 16,777,216 | 6 | 7.166 | 2.036 | 11.708 | 2.308 | 19.420 |
| 16,777,216 | 7 | 6.645 | 2.000 | 13.460 | 2.485 | 22.044 |
| 16,777,216 | 8 | 7.394 | 1.994 | 15.569 | 2.470 | 25.519 |
| 16,777,216 | 10 | 8.381 | 2.026 | 19.448 | 2.714 | 31.041 |
| 16,777,216 | 12 | 8.523 | 2.007 | 23.641 | 3.532 | 37.180 |
| 16,777,216 | 16 | 13.726 | 2.042 | 30.712 | 5.521 | 49.167 |
| 16,777,216 | 24 | 15.157 | 2.025 | 46.697 | 6.230 | 75.454 |
| 16,777,216 | 32 | 28.514 | 2.008 | 62.784 | 8.871 | 97.124 |
| 16,777,216 | 48 | 23.807 | 1.976 | 93.902 | 13.013 | 146.406 |
| 16,777,216 | 64 | 38.546 | 2.018 | 122.521 | 18.187 | 191.971 |

Each cell below gives the first tested batch size where prepared Metal had a lower median, followed by the first size where it won at every remaining tested size. A dash means no such size was observed. Comparisons use unrounded medians.

| Rows | Versus Series loop | Versus one query | Versus both |
|---:|---:|---:|---:|
| 1,048,576 | — / — | — / — | — / — |
| 4,194,304 | 3 / 24 | — / — | — / — |
| 16,777,216 | 2 / 2 | — / — | — / — |

The four-column input has a single-chunk Int64 key with about 5% nulls and uniform integers in [-1,000,000, 1,000,000). Every route receives the same prefix of a fixed sequence of comparisons cycling through `>=`, `<`, `>`, `<=`, `==`, and `!=` with a different threshold for each. The first predicate is `i64 >= 0`. Null keys contribute zero. PyArrow independently verifies each count.

Prepared Metal synchronously returns one scalar per predicate. Preflight checks the single key import and zero column exports. Device counters verify one dispatch and command buffer per predicate for both Metal routes. The prepare portion is timed inside the same prepared call. The Series loop selects the key once inside the timer and sums each Boolean comparison. The single Polars query evaluates prebuilt aliased sum expressions together. All routes build their tuple of scalar results inside the timer.

Polars 1.44.2 with 16 threads, PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2. The JSON includes raw samples, GPU counters, thresholds, expected counts, source and loaded library hashes.
