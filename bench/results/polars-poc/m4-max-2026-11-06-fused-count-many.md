# Fused integer predicate counts on Apple M4 Max

Median end-to-end milliseconds over 15 measured batches per route after 2 warmups. Both Metal routes start with a fresh key import and finish after the ordered tuple of counts is available and the snapshot is released.

| Rows | Predicates | Fused Metal | Import portion | Single Polars query | Separate Metal calls |
|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 1 | 0.300 | 0.140 | 0.343 | 0.321 |
| 1,048,576 | 2 | 0.369 | 0.149 | 0.357 | 0.440 |
| 1,048,576 | 4 | 0.414 | 0.150 | 0.352 | 0.855 |
| 1,048,576 | 8 | 0.421 | 0.143 | 0.321 | 1.485 |
| 1,048,576 | 9 | 0.329 | 0.144 | 0.336 | 1.419 |
| 1,048,576 | 12 | 0.393 | 0.151 | 0.593 | 1.849 |
| 1,048,576 | 16 | 0.387 | 0.150 | 0.500 | 2.320 |
| 1,048,576 | 20 | 0.356 | 0.148 | 0.512 | 2.819 |
| 1,048,576 | 24 | 0.414 | 0.153 | 0.554 | 3.543 |
| 1,048,576 | 32 | 0.422 | 0.156 | 0.630 | 4.762 |
| 1,048,576 | 48 | 0.434 | 0.151 | 0.839 | 6.680 |
| 1,048,576 | 64 | 0.465 | 0.154 | 1.043 | 9.770 |
| 1,048,576 | 96 | 0.537 | 0.172 | 1.453 | 13.164 |
| 1,048,576 | 128 | 0.580 | 0.159 | 1.776 | 17.840 |
| 1,048,576 | 192 | 0.694 | 0.159 | 2.534 | 27.230 |
| 1,048,576 | 256 | 0.786 | 0.182 | 3.256 | 36.032 |
| 4,194,304 | 1 | 1.012 | 0.583 | 0.761 | 0.972 |
| 4,194,304 | 2 | 1.158 | 0.568 | 0.791 | 1.339 |
| 4,194,304 | 4 | 1.190 | 0.575 | 0.845 | 2.130 |
| 4,194,304 | 8 | 1.205 | 0.594 | 1.306 | 2.885 |
| 4,194,304 | 9 | 1.122 | 0.579 | 1.351 | 3.955 |
| 4,194,304 | 12 | 1.008 | 0.579 | 1.507 | 3.892 |
| 4,194,304 | 16 | 0.998 | 0.592 | 1.823 | 4.897 |
| 4,194,304 | 20 | 1.264 | 0.595 | 2.075 | 6.067 |
| 4,194,304 | 24 | 1.134 | 0.595 | 2.362 | 7.311 |
| 4,194,304 | 32 | 1.078 | 0.589 | 2.856 | 9.848 |
| 4,194,304 | 48 | 1.346 | 0.589 | 4.047 | 18.767 |
| 4,194,304 | 64 | 1.171 | 0.597 | 4.951 | 17.729 |
| 4,194,304 | 96 | 1.315 | 0.607 | 7.290 | 27.397 |
| 4,194,304 | 128 | 1.548 | 0.602 | 9.481 | 37.284 |
| 4,194,304 | 192 | 1.346 | 0.611 | 14.996 | 51.639 |
| 4,194,304 | 256 | 1.554 | 0.595 | 18.657 | 74.502 |
| 16,777,216 | 1 | 3.088 | 2.120 | 2.220 | 3.086 |
| 16,777,216 | 2 | 4.001 | 2.110 | 2.254 | 3.554 |
| 16,777,216 | 4 | 3.714 | 2.143 | 2.406 | 4.710 |
| 16,777,216 | 8 | 3.775 | 2.113 | 3.213 | 6.845 |
| 16,777,216 | 9 | 3.361 | 2.228 | 3.516 | 7.221 |
| 16,777,216 | 12 | 3.313 | 2.156 | 4.445 | 9.021 |
| 16,777,216 | 16 | 3.642 | 2.152 | 6.354 | 14.210 |
| 16,777,216 | 20 | 3.472 | 2.206 | 7.569 | 13.502 |
| 16,777,216 | 24 | 3.291 | 2.140 | 7.900 | 15.730 |
| 16,777,216 | 32 | 3.537 | 2.130 | 10.066 | 20.541 |
| 16,777,216 | 48 | 3.566 | 2.194 | 15.181 | 27.835 |
| 16,777,216 | 64 | 3.578 | 2.162 | 19.959 | 47.381 |
| 16,777,216 | 96 | 3.649 | 2.143 | 30.570 | 61.583 |
| 16,777,216 | 128 | 3.663 | 2.147 | 42.795 | 66.258 |
| 16,777,216 | 192 | 3.924 | 2.171 | 63.211 | 113.496 |
| 16,777,216 | 256 | 3.981 | 2.237 | 88.836 | 167.625 |

The crossover uses unrounded medians. The first number is the first tested win over the single Polars query. The second is the first size that won at all remaining sampled sizes. A dash indicates no such size in this run.

| Rows | First win / win at every larger tested size |
|---:|---:|
| 1,048,576 | 1 / 9 |
| 4,194,304 | 8 / 8 |
| 16,777,216 | 9 / 9 |

The four-column Polars frame has a single-chunk Int64 key with about 5% nulls. Valid keys are uniform integers in [-1,000,000, 1,000,000). Each batch uses a prefix of the same distinct thresholds cycling through `>=`, `<`, `>`, `<=`, `==`, and `!=`. Null keys are skipped. The input, predicate specifications and Polars expressions are prepared outside the timer. The process, GPU pipeline and allocator are warm. Route and batch-size order are shuffled each repetition.

Polars evaluates all expressions in one `frame.select(exprs).row(0)` call. Metal imports only the integer key. Fused Metal constructs the native predicate batch inside the timer. Separate Metal calls share the same fresh snapshot, counting each predicate synchronously. An untimed preflight verifies exactly one key import and zero exported columns. Each ordered tuple is checked against PyArrow, and counters verify one GPU dispatch in one command buffer for every fused batch.

Polars 1.44.2 (16 threads), PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2. The companion JSON contains samples, import times, GPU counters, expected counts, thresholds and library/source hashes.
