# Fused integer predicate counts on Apple M4 Max

Median end-to-end milliseconds over 31 measured batches per route after 3 warmups. Both Metal routes start with a fresh key import and finish after the ordered tuple of counts is available and the snapshot is released.

| Rows | Predicates | Fused Metal | Import portion | Single Polars query | Separate Metal calls |
|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 1 | 0.311 | 0.138 | 0.317 | 0.282 |
| 1,048,576 | 2 | 0.357 | 0.138 | 0.321 | 0.419 |
| 1,048,576 | 3 | 0.367 | 0.143 | 0.332 | 0.567 |
| 1,048,576 | 4 | 0.374 | 0.144 | 0.330 | 0.694 |
| 1,048,576 | 5 | 0.377 | 0.144 | 0.341 | 0.846 |
| 1,048,576 | 6 | 0.381 | 0.140 | 0.325 | 0.975 |
| 1,048,576 | 7 | 0.371 | 0.146 | 0.311 | 1.080 |
| 1,048,576 | 8 | 0.380 | 0.145 | 0.331 | 1.281 |
| 1,048,576 | 9 | 0.345 | 0.149 | 0.369 | 1.362 |
| 1,048,576 | 10 | 0.334 | 0.140 | 0.355 | 1.577 |
| 1,048,576 | 11 | 0.367 | 0.142 | 0.458 | 1.617 |
| 1,048,576 | 12 | 0.367 | 0.146 | 0.489 | 1.928 |
| 1,048,576 | 13 | 0.360 | 0.151 | 0.553 | 1.989 |
| 1,048,576 | 14 | 0.344 | 0.146 | 0.580 | 2.178 |
| 1,048,576 | 15 | 0.376 | 0.155 | 0.554 | 2.282 |
| 1,048,576 | 16 | 0.395 | 0.141 | 0.501 | 2.596 |
| 1,048,576 | 17 | 0.375 | 0.151 | 0.513 | 2.504 |
| 1,048,576 | 18 | 0.353 | 0.146 | 0.536 | 2.562 |
| 1,048,576 | 19 | 0.375 | 0.148 | 0.546 | 2.745 |
| 1,048,576 | 20 | 0.358 | 0.154 | 0.555 | 3.047 |
| 1,048,576 | 24 | 0.369 | 0.146 | 0.583 | 3.381 |
| 1,048,576 | 32 | 0.383 | 0.151 | 0.675 | 4.376 |
| 1,048,576 | 64 | 0.475 | 0.157 | 1.093 | 8.972 |
| 1,048,576 | 256 | 0.804 | 0.185 | 3.461 | 35.144 |
| 4,194,304 | 1 | 0.930 | 0.528 | 0.714 | 0.942 |
| 4,194,304 | 2 | 1.411 | 0.530 | 0.752 | 1.342 |
| 4,194,304 | 3 | 1.414 | 0.532 | 0.770 | 1.713 |
| 4,194,304 | 4 | 1.457 | 0.537 | 0.791 | 2.148 |
| 4,194,304 | 5 | 1.468 | 0.537 | 0.777 | 2.530 |
| 4,194,304 | 6 | 1.452 | 0.541 | 0.807 | 2.909 |
| 4,194,304 | 7 | 1.459 | 0.549 | 0.857 | 3.248 |
| 4,194,304 | 8 | 1.460 | 0.548 | 0.911 | 3.647 |
| 4,194,304 | 9 | 1.103 | 0.532 | 1.052 | 4.060 |
| 4,194,304 | 10 | 1.142 | 0.531 | 1.125 | 4.524 |
| 4,194,304 | 11 | 1.135 | 0.538 | 1.208 | 4.802 |
| 4,194,304 | 12 | 1.160 | 0.536 | 1.278 | 5.316 |
| 4,194,304 | 13 | 1.171 | 0.537 | 1.404 | 5.643 |
| 4,194,304 | 14 | 1.174 | 0.544 | 1.456 | 6.395 |
| 4,194,304 | 15 | 1.143 | 0.537 | 1.514 | 6.540 |
| 4,194,304 | 16 | 1.209 | 0.548 | 1.556 | 6.938 |
| 4,194,304 | 17 | 1.208 | 0.541 | 1.630 | 7.277 |
| 4,194,304 | 18 | 1.226 | 0.547 | 1.658 | 7.693 |
| 4,194,304 | 19 | 1.261 | 0.557 | 1.705 | 8.117 |
| 4,194,304 | 20 | 1.224 | 0.545 | 1.689 | 8.446 |
| 4,194,304 | 24 | 1.189 | 0.545 | 1.820 | 6.939 |
| 4,194,304 | 32 | 1.395 | 0.554 | 2.280 | 13.244 |
| 4,194,304 | 64 | 1.363 | 0.555 | 4.200 | 26.181 |
| 4,194,304 | 256 | 1.784 | 0.556 | 15.156 | 104.170 |
| 16,777,216 | 1 | 3.032 | 2.088 | 2.193 | 3.002 |
| 16,777,216 | 2 | 3.924 | 2.071 | 2.188 | 3.822 |
| 16,777,216 | 3 | 3.804 | 2.098 | 2.250 | 4.237 |
| 16,777,216 | 4 | 3.942 | 2.106 | 2.314 | 4.818 |
| 16,777,216 | 5 | 3.908 | 2.070 | 2.337 | 5.689 |
| 16,777,216 | 6 | 3.948 | 2.095 | 2.439 | 6.382 |
| 16,777,216 | 7 | 3.900 | 2.102 | 2.536 | 6.506 |
| 16,777,216 | 8 | 4.040 | 2.133 | 2.666 | 6.802 |
| 16,777,216 | 9 | 3.343 | 2.124 | 2.748 | 7.392 |
| 16,777,216 | 10 | 3.503 | 2.112 | 3.570 | 9.338 |
| 16,777,216 | 11 | 3.367 | 2.118 | 3.793 | 8.535 |
| 16,777,216 | 12 | 3.295 | 2.100 | 4.022 | 9.633 |
| 16,777,216 | 13 | 3.473 | 2.087 | 4.472 | 11.067 |
| 16,777,216 | 14 | 3.384 | 2.088 | 4.819 | 12.295 |
| 16,777,216 | 15 | 3.252 | 2.100 | 5.452 | 12.597 |
| 16,777,216 | 16 | 3.417 | 2.108 | 5.798 | 11.682 |
| 16,777,216 | 17 | 3.454 | 2.110 | 6.174 | 12.156 |
| 16,777,216 | 18 | 3.330 | 2.112 | 6.216 | 15.189 |
| 16,777,216 | 19 | 3.479 | 2.111 | 6.460 | 14.383 |
| 16,777,216 | 20 | 3.435 | 2.120 | 6.445 | 15.580 |
| 16,777,216 | 24 | 3.390 | 2.071 | 7.895 | 17.561 |
| 16,777,216 | 32 | 3.512 | 2.113 | 9.627 | 23.658 |
| 16,777,216 | 64 | 3.571 | 2.120 | 20.035 | 45.487 |
| 16,777,216 | 256 | 4.230 | 2.165 | 84.461 | 162.139 |

The crossover uses unrounded medians. The first number is the first tested win over the single Polars query. The second is the first size that won at all remaining sampled sizes. A dash indicates no such size in this run.

| Rows | First win / win at every larger tested size |
|---:|---:|
| 1,048,576 | 1 / 9 |
| 4,194,304 | 11 / 11 |
| 16,777,216 | 10 / 10 |

The four-column Polars frame has a single-chunk Int64 key with about 5% nulls. Valid keys are uniform integers in [-1,000,000, 1,000,000). Each batch uses a prefix of the same distinct thresholds cycling through `>=`, `<`, `>`, `<=`, `==`, and `!=`. Null keys are skipped. The input, predicate specifications and Polars expressions are prepared outside the timer. The process, GPU pipeline and allocator are warm. Route and batch-size order are shuffled each repetition.

Polars evaluates all expressions in one `frame.select(exprs).row(0)` call. Metal imports only the integer key. Fused Metal constructs the native predicate batch inside the timer. Separate Metal calls share the same fresh snapshot, counting each predicate synchronously. An untimed preflight verifies exactly one key import and zero exported columns. Each ordered tuple is checked against PyArrow, and counters verify one GPU dispatch in one command buffer for every fused batch.

Polars 1.44.2 (16 threads), PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2. The companion JSON contains samples, import times, GPU counters, expected counts, thresholds and library/source hashes.
