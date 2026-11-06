# Fused counts from immutable Arrow IPC bytes on Apple M4 Max

Median end-to-end milliseconds over 31 shuffled repetitions after 3 warmups. Each Metal measurement includes fresh preparation, one fused GPU dispatch, scalar readback and release. Polars evaluates all sums in one query and returns the same tuple.

| Rows | Predicates | Zero-copy Metal | Its prepare portion | Snapshot Metal | Single Polars query |
|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.343 | 0.088 | 0.343 | 0.313 |
| 1,048,576 | 3 | 0.358 | 0.100 | 0.348 | 0.325 |
| 1,048,576 | 4 | 0.369 | 0.094 | 0.339 | 0.344 |
| 1,048,576 | 5 | 0.385 | 0.092 | 0.370 | 0.332 |
| 1,048,576 | 6 | 0.393 | 0.102 | 0.368 | 0.303 |
| 1,048,576 | 7 | 0.399 | 0.102 | 0.362 | 0.402 |
| 1,048,576 | 8 | 0.395 | 0.099 | 0.362 | 0.465 |
| 4,194,304 | 2 | 0.802 | 0.245 | 0.787 | 0.688 |
| 4,194,304 | 3 | 0.807 | 0.247 | 0.800 | 0.655 |
| 4,194,304 | 4 | 0.815 | 0.241 | 0.814 | 0.697 |
| 4,194,304 | 5 | 0.905 | 0.268 | 0.839 | 0.713 |
| 4,194,304 | 6 | 0.898 | 0.270 | 0.850 | 0.724 |
| 4,194,304 | 7 | 0.879 | 0.263 | 0.838 | 0.736 |
| 4,194,304 | 8 | 0.876 | 0.250 | 0.861 | 0.778 |
| 16,777,216 | 2 | 2.933 | 1.053 | 2.997 | 2.278 |
| 16,777,216 | 3 | 2.868 | 1.048 | 2.934 | 2.154 |
| 16,777,216 | 4 | 2.896 | 1.060 | 3.018 | 2.274 |
| 16,777,216 | 5 | 3.138 | 1.097 | 3.094 | 2.281 |
| 16,777,216 | 6 | 3.114 | 1.085 | 3.122 | 2.357 |
| 16,777,216 | 7 | 3.137 | 1.111 | 3.157 | 2.449 |
| 16,777,216 | 8 | 3.117 | 1.088 | 3.173 | 2.604 |

First median win over one Polars query, followed by the first batch size that wins at every remaining sampled size. A dash means no such win in this run.

| Rows | Zero-copy Metal | Snapshot Metal |
|---:|---:|---:|
| 1,048,576 | 7 / 7 | 4 / 7 |
| 4,194,304 | — / — | — / — |
| 16,777,216 | — / — | — / — |

Metal command-buffer GPU time in milliseconds, measured on the device. The end-to-end table above also includes key preparation, submission, waiting, readback and release.

| Rows | Predicates | Zero-copy Metal GPU ms | Snapshot Metal GPU ms |
|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.045 | 0.042 |
| 1,048,576 | 3 | 0.048 | 0.047 |
| 1,048,576 | 4 | 0.051 | 0.047 |
| 1,048,576 | 5 | 0.064 | 0.061 |
| 1,048,576 | 6 | 0.064 | 0.061 |
| 1,048,576 | 7 | 0.068 | 0.061 |
| 1,048,576 | 8 | 0.063 | 0.061 |
| 4,194,304 | 2 | 0.133 | 0.132 |
| 4,194,304 | 3 | 0.137 | 0.137 |
| 4,194,304 | 4 | 0.137 | 0.137 |
| 4,194,304 | 5 | 0.179 | 0.172 |
| 4,194,304 | 6 | 0.178 | 0.173 |
| 4,194,304 | 7 | 0.177 | 0.172 |
| 4,194,304 | 8 | 0.175 | 0.172 |
| 16,777,216 | 2 | 0.465 | 0.452 |
| 16,777,216 | 3 | 0.476 | 0.491 |
| 16,777,216 | 4 | 0.465 | 0.474 |
| 16,777,216 | 5 | 0.613 | 0.613 |
| 16,777,216 | 6 | 0.611 | 0.612 |
| 16,777,216 | 7 | 0.613 | 0.612 |
| 16,777,216 | 8 | 0.611 | 0.612 |

| Rows | Source key chunks | Registered key chunks | IPC source files |
|---:|---:|---:|---:|
| 1,048,576 | 1 | 1 | 1 |
| 4,194,304 | 1 | 1 | 1 |
| 16,777,216 | 4 | 4 | 4 |

All routes start with the same eager Polars frame backed by independent uncompressed Arrow IPC files in immutable Python bytes, one per chunk of up to 4,194,304 rows. The files are joined without rechunking. Dataset creation and IPC decoding occur before timing for all three routes. Each zero-copy preparation receives the original owner and checks the physical input spans. The snapshot route copies from the identical frame.

The Int64 key has about 5% nulls. Valid keys are uniform random integers. The same distinct thresholds cycle through all six operators. Query expressions and predicate specifications are prepared outside the timer. The process, allocator and pipelines are warm. Each call checks against PyArrow and verifies native import byte counts and GPU counters outside the timer. The JSON retains individual samples, seed, expected results, source hashes and the loaded library hash.

Polars 1.44.2 (16 threads), PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2.
