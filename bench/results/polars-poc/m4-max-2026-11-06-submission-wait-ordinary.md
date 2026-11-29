# Fused counts from an ordinary frame on Apple M4 Max

Median end-to-end milliseconds over 21 shuffled repetitions after 3 warmups. Each Metal measurement includes fresh preparation, one fused GPU dispatch, scalar readback and release. Polars evaluates all sums in one query and returns the same tuple.

| Rows | Predicates | Freeze + zero-copy | Its prepare portion | Automatic snapshot | Single Polars query |
|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.413 | 0.193 | 0.304 | 0.272 |
| 1,048,576 | 3 | 0.417 | 0.187 | 0.303 | 0.304 |
| 1,048,576 | 4 | 0.428 | 0.196 | 0.317 | 0.315 |
| 1,048,576 | 5 | 0.432 | 0.189 | 0.328 | 0.309 |
| 1,048,576 | 6 | 0.430 | 0.188 | 0.332 | 0.312 |
| 1,048,576 | 7 | 0.423 | 0.186 | 0.329 | 0.271 |
| 1,048,576 | 8 | 0.421 | 0.189 | 0.336 | 0.279 |
| 4,194,304 | 2 | 1.182 | 0.664 | 0.784 | 0.670 |
| 4,194,304 | 3 | 1.193 | 0.658 | 0.819 | 0.672 |
| 4,194,304 | 4 | 1.168 | 0.672 | 0.801 | 0.671 |
| 4,194,304 | 5 | 1.267 | 0.684 | 0.861 | 0.732 |
| 4,194,304 | 6 | 1.254 | 0.665 | 0.853 | 0.719 |
| 4,194,304 | 7 | 1.248 | 0.674 | 0.865 | 0.765 |
| 4,194,304 | 8 | 1.224 | 0.672 | 0.870 | 0.756 |
| 16,777,216 | 2 | 3.871 | 2.567 | 3.065 | 2.279 |
| 16,777,216 | 3 | 4.340 | 2.576 | 3.318 | 2.073 |
| 16,777,216 | 4 | 4.110 | 2.554 | 3.268 | 2.218 |
| 16,777,216 | 5 | 4.080 | 2.617 | 3.037 | 2.194 |
| 16,777,216 | 6 | 4.221 | 2.583 | 3.156 | 2.234 |
| 16,777,216 | 7 | 4.093 | 2.627 | 3.288 | 2.288 |
| 16,777,216 | 8 | 4.092 | 2.589 | 3.295 | 2.366 |

First median win over one Polars query, followed by the first batch size that wins at every remaining sampled size. A dash means no such win in this run.

| Rows | Freeze + zero-copy | Automatic snapshot |
|---:|---:|---:|
| 1,048,576 | — / — | 3 / — |
| 4,194,304 | — / — | — / — |
| 16,777,216 | — / — | — / — |

Metal command-buffer GPU time in milliseconds, measured on the device. The end-to-end table above also includes key preparation, submission, waiting, readback and release.

| Rows | Predicates | Freeze + zero-copy GPU ms | Automatic snapshot GPU ms |
|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.044 | 0.044 |
| 1,048,576 | 3 | 0.048 | 0.047 |
| 1,048,576 | 4 | 0.048 | 0.047 |
| 1,048,576 | 5 | 0.063 | 0.062 |
| 1,048,576 | 6 | 0.063 | 0.062 |
| 1,048,576 | 7 | 0.064 | 0.063 |
| 1,048,576 | 8 | 0.062 | 0.062 |
| 4,194,304 | 2 | 0.134 | 0.132 |
| 4,194,304 | 3 | 0.139 | 0.138 |
| 4,194,304 | 4 | 0.139 | 0.137 |
| 4,194,304 | 5 | 0.179 | 0.173 |
| 4,194,304 | 6 | 0.177 | 0.173 |
| 4,194,304 | 7 | 0.176 | 0.173 |
| 4,194,304 | 8 | 0.177 | 0.173 |
| 16,777,216 | 2 | 0.558 | 0.601 |
| 16,777,216 | 3 | 0.659 | 0.783 |
| 16,777,216 | 4 | 0.635 | 0.766 |
| 16,777,216 | 5 | 0.680 | 0.661 |
| 16,777,216 | 6 | 0.714 | 0.652 |
| 16,777,216 | 7 | 0.731 | 0.786 |
| 16,777,216 | 8 | 0.691 | 0.717 |

| Rows | Source key chunks | Registered key chunks | IPC source files |
|---:|---:|---:|---:|
| 1,048,576 | 1 | 1 | 0 |
| 4,194,304 | 1 | 1 | 0 |
| 16,777,216 | 1 | 4 | 0 |

All routes start with the same ordinary single-chunk eager frame. The freeze route splits just the key into blocks of at most 4,194,304 rows, copies each block's values and validity into a fresh immutable bytes allocation with padding for page registration, wraps them in a chunked Series, imports it and drops it inside the timer. The automatic route takes the normal snapshot of the original key. The reported zero-copy byte counter starts at the native import boundary. The wall time includes the preceding Python-side freeze.

The Int64 key has about 5% nulls. Valid keys are uniform random integers. The same distinct thresholds cycle through all six operators. Query expressions and predicate specifications are prepared outside the timer. The process, allocator and pipelines are warm. Each call checks against PyArrow and verifies native import byte counts and GPU counters outside the timer. The JSON retains individual samples, seed, expected results, source hashes and the loaded library hash.

Polars 1.44.2 (16 threads), PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2.
