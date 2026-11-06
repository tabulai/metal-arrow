# Fused counts from an ordinary frame on Apple M4 Max

Median end-to-end milliseconds over 31 shuffled repetitions after 3 warmups. Each Metal measurement includes fresh preparation, one fused GPU dispatch, scalar readback and release. Polars evaluates all sums in one query and returns the same tuple.

| Rows | Predicates | Freeze + zero-copy | Its prepare portion | Automatic snapshot | Single Polars query |
|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.502 | 0.231 | 0.330 | 0.327 |
| 1,048,576 | 3 | 0.518 | 0.227 | 0.346 | 0.338 |
| 1,048,576 | 4 | 0.498 | 0.227 | 0.360 | 0.343 |
| 1,048,576 | 5 | 0.530 | 0.235 | 0.362 | 0.334 |
| 1,048,576 | 6 | 0.551 | 0.244 | 0.366 | 0.297 |
| 1,048,576 | 7 | 0.525 | 0.231 | 0.368 | 0.328 |
| 1,048,576 | 8 | 0.520 | 0.234 | 0.360 | 0.490 |
| 4,194,304 | 2 | 1.357 | 0.727 | 0.872 | 0.727 |
| 4,194,304 | 3 | 1.340 | 0.736 | 0.862 | 0.733 |
| 4,194,304 | 4 | 1.407 | 0.732 | 0.872 | 0.781 |
| 4,194,304 | 5 | 1.404 | 0.735 | 0.912 | 0.780 |
| 4,194,304 | 6 | 1.480 | 0.744 | 0.907 | 0.790 |
| 4,194,304 | 7 | 1.421 | 0.722 | 0.904 | 0.825 |
| 4,194,304 | 8 | 1.435 | 0.731 | 0.927 | 0.870 |
| 16,777,216 | 2 | 4.636 | 2.614 | 2.893 | 2.273 |
| 16,777,216 | 3 | 4.802 | 2.627 | 2.954 | 2.173 |
| 16,777,216 | 4 | 4.680 | 2.618 | 2.970 | 2.219 |
| 16,777,216 | 5 | 4.817 | 2.624 | 3.063 | 2.269 |
| 16,777,216 | 6 | 4.880 | 2.648 | 3.026 | 2.338 |
| 16,777,216 | 7 | 4.811 | 2.625 | 3.051 | 2.411 |
| 16,777,216 | 8 | 4.888 | 2.636 | 3.053 | 2.470 |

First median win over one Polars query, followed by the first batch size that wins at every remaining sampled size. A dash means no such win in this run.

| Rows | Freeze + zero-copy | Automatic snapshot |
|---:|---:|---:|
| 1,048,576 | — / — | 8 / 8 |
| 4,194,304 | — / — | — / — |
| 16,777,216 | — / — | — / — |

Metal command-buffer GPU time in milliseconds, measured on the device. The end-to-end table above also includes key preparation, submission, waiting, readback and release.

| Rows | Predicates | Freeze + zero-copy GPU ms | Automatic snapshot GPU ms |
|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.044 | 0.042 |
| 1,048,576 | 3 | 0.048 | 0.047 |
| 1,048,576 | 4 | 0.049 | 0.047 |
| 1,048,576 | 5 | 0.063 | 0.062 |
| 1,048,576 | 6 | 0.063 | 0.061 |
| 1,048,576 | 7 | 0.063 | 0.061 |
| 1,048,576 | 8 | 0.063 | 0.061 |
| 4,194,304 | 2 | 0.134 | 0.134 |
| 4,194,304 | 3 | 0.139 | 0.138 |
| 4,194,304 | 4 | 0.139 | 0.137 |
| 4,194,304 | 5 | 0.176 | 0.173 |
| 4,194,304 | 6 | 0.176 | 0.174 |
| 4,194,304 | 7 | 0.176 | 0.173 |
| 4,194,304 | 8 | 0.176 | 0.173 |
| 16,777,216 | 2 | 0.465 | 0.466 |
| 16,777,216 | 3 | 0.488 | 0.480 |
| 16,777,216 | 4 | 0.483 | 0.465 |
| 16,777,216 | 5 | 0.613 | 0.570 |
| 16,777,216 | 6 | 0.612 | 0.570 |
| 16,777,216 | 7 | 0.613 | 0.570 |
| 16,777,216 | 8 | 0.613 | 0.570 |

| Rows | Source key chunks | Registered key chunks | IPC source files |
|---:|---:|---:|---:|
| 1,048,576 | 1 | 1 | 0 |
| 4,194,304 | 1 | 1 | 0 |
| 16,777,216 | 1 | 4 | 0 |

All routes start with the same ordinary single-chunk eager frame. The freeze route splits just the key into blocks of at most 4,194,304 rows, copies each block's values and validity into a fresh immutable bytes allocation with padding for page registration, wraps them in a chunked Series, imports it and drops it inside the timer. The automatic route takes the normal snapshot of the original key. The reported zero-copy byte counter starts at the native import boundary. The wall time includes the preceding Python-side freeze.

The Int64 key has about 5% nulls. Valid keys are uniform random integers. The same distinct thresholds cycle through all six operators. Query expressions and predicate specifications are prepared outside the timer. The process, allocator and pipelines are warm. Each call checks against PyArrow and verifies native import byte counts and GPU counters outside the timer. The JSON retains individual samples, seed, expected results, source hashes and the loaded library hash.

Polars 1.44.2 (16 threads), PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2.
