# Fused counts from an ordinary frame on Apple M4 Max

Median end-to-end milliseconds over 15 shuffled repetitions after 2 warmups. Each Metal measurement includes fresh preparation, one fused GPU dispatch, scalar readback and release. Polars evaluates all sums in one query and returns the same tuple.

| Rows | Predicates | Freeze + zero-copy | Its prepare portion | Automatic snapshot | Single Polars query |
|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 1 | 0.450 | 0.201 | 0.328 | 0.256 |
| 1,048,576 | 2 | 0.490 | 0.199 | 0.409 | 0.278 |
| 1,048,576 | 4 | 0.620 | 0.194 | 0.474 | 0.305 |
| 1,048,576 | 8 | 0.623 | 0.197 | 0.512 | 0.283 |
| 1,048,576 | 9 | 0.500 | 0.195 | 0.386 | 0.294 |
| 1,048,576 | 10 | 0.470 | 0.197 | 0.351 | 0.288 |
| 1,048,576 | 11 | 0.490 | 0.204 | 0.360 | 0.296 |
| 1,048,576 | 12 | 0.489 | 0.197 | 0.359 | 0.318 |
| 1,048,576 | 13 | 0.540 | 0.193 | 0.398 | 0.495 |
| 1,048,576 | 14 | 0.509 | 0.197 | 0.404 | 0.514 |
| 1,048,576 | 15 | 0.499 | 0.198 | 0.397 | 0.508 |
| 1,048,576 | 16 | 0.548 | 0.207 | 0.415 | 0.436 |
| 1,048,576 | 18 | 0.522 | 0.202 | 0.420 | 0.434 |
| 1,048,576 | 20 | 0.511 | 0.197 | 0.415 | 0.463 |
| 1,048,576 | 24 | 0.510 | 0.196 | 0.416 | 0.479 |
| 1,048,576 | 32 | 0.572 | 0.209 | 0.453 | 0.587 |
| 1,048,576 | 64 | 0.674 | 0.211 | 0.535 | 0.914 |
| 1,048,576 | 256 | 0.874 | 0.200 | 0.833 | 2.976 |
| 4,194,304 | 1 | 1.369 | 0.687 | 0.984 | 0.700 |
| 4,194,304 | 2 | 1.977 | 0.697 | 1.475 | 0.719 |
| 4,194,304 | 4 | 1.984 | 0.671 | 1.506 | 0.745 |
| 4,194,304 | 8 | 2.042 | 0.720 | 1.502 | 0.800 |
| 4,194,304 | 9 | 1.667 | 0.700 | 1.207 | 0.825 |
| 4,194,304 | 10 | 1.662 | 0.671 | 1.215 | 0.922 |
| 4,194,304 | 11 | 1.578 | 0.670 | 1.182 | 1.162 |
| 4,194,304 | 12 | 1.613 | 0.661 | 1.257 | 1.117 |
| 4,194,304 | 13 | 1.758 | 0.709 | 1.182 | 1.203 |
| 4,194,304 | 14 | 1.536 | 0.686 | 1.192 | 1.308 |
| 4,194,304 | 15 | 1.815 | 0.695 | 1.244 | 1.355 |
| 4,194,304 | 16 | 1.719 | 0.715 | 1.225 | 1.443 |
| 4,194,304 | 18 | 1.673 | 0.700 | 1.343 | 1.438 |
| 4,194,304 | 20 | 1.664 | 0.694 | 1.268 | 1.412 |
| 4,194,304 | 24 | 1.793 | 0.700 | 1.228 | 1.567 |
| 4,194,304 | 32 | 1.786 | 0.721 | 1.481 | 2.026 |
| 4,194,304 | 64 | 1.834 | 0.700 | 1.506 | 3.672 |
| 4,194,304 | 256 | 2.297 | 0.718 | 1.792 | 14.199 |
| 16,777,216 | 1 | 5.721 | 2.683 | 3.493 | 2.107 |
| 16,777,216 | 2 | 7.426 | 2.629 | 5.479 | 2.285 |
| 16,777,216 | 4 | 6.519 | 2.634 | 5.410 | 2.199 |
| 16,777,216 | 8 | 7.054 | 2.618 | 5.548 | 2.862 |
| 16,777,216 | 9 | 6.083 | 2.569 | 4.167 | 2.497 |
| 16,777,216 | 10 | 6.139 | 2.617 | 4.189 | 2.750 |
| 16,777,216 | 11 | 6.118 | 2.631 | 4.202 | 3.312 |
| 16,777,216 | 12 | 6.257 | 2.625 | 4.286 | 3.468 |
| 16,777,216 | 13 | 6.234 | 2.641 | 4.209 | 3.820 |
| 16,777,216 | 14 | 5.899 | 2.601 | 4.233 | 3.959 |
| 16,777,216 | 15 | 5.449 | 2.616 | 3.879 | 4.439 |
| 16,777,216 | 16 | 6.192 | 2.629 | 4.338 | 5.040 |
| 16,777,216 | 18 | 5.858 | 2.610 | 4.272 | 5.810 |
| 16,777,216 | 20 | 5.850 | 2.650 | 4.083 | 5.824 |
| 16,777,216 | 24 | 6.278 | 2.636 | 4.180 | 6.549 |
| 16,777,216 | 32 | 6.355 | 2.629 | 4.466 | 8.459 |
| 16,777,216 | 64 | 6.859 | 2.623 | 4.777 | 16.996 |
| 16,777,216 | 256 | 7.201 | 2.640 | 5.464 | 74.583 |

First median win over one Polars query, followed by the first batch size that wins at every remaining sampled size. A dash means no such win in this run.

| Rows | Freeze + zero-copy | Automatic snapshot |
|---:|---:|---:|
| 1,048,576 | 14 / 32 | 13 / 13 |
| 4,194,304 | 32 / 32 | 13 / 13 |
| 16,777,216 | 24 / 24 | 15 / 15 |

| Rows | Source key chunks | Registered key chunks | IPC source files |
|---:|---:|---:|---:|
| 1,048,576 | 1 | 1 | 0 |
| 4,194,304 | 1 | 1 | 0 |
| 16,777,216 | 1 | 4 | 0 |

All routes start with the same ordinary single-chunk eager frame. The freeze route splits just the key into blocks of at most 4,194,304 rows, copies each block's values and validity into a fresh immutable bytes allocation with padding for page registration, wraps them in a chunked Series, imports it and drops it inside the timer. The automatic route takes the normal snapshot of the original key. The reported zero-copy byte counter starts at the native import boundary. The wall time includes the preceding Python-side freeze.

The Int64 key has about 5% nulls. Valid keys are uniform random integers. The same distinct thresholds cycle through all six operators. Query expressions and predicate specifications are prepared outside the timer. The process, allocator and pipelines are warm. Each call checks against PyArrow and verifies native import byte counts and GPU counters outside the timer. The JSON retains individual samples, seed, expected results, source hashes and the loaded library hash.

Polars 1.44.2 (16 threads), PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2.
