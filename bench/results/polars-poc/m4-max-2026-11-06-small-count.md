# Fused counts from immutable Arrow IPC bytes on Apple M4 Max

Median end-to-end milliseconds over 31 shuffled repetitions after 3 warmups. Each Metal measurement includes fresh preparation, one fused GPU dispatch, scalar readback and release. Polars evaluates all sums in one query and returns the same tuple.

| Rows | Predicates | Zero-copy Metal | Its prepare portion | Snapshot Metal | Single Polars query |
|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.337 | 0.080 | 0.312 | 0.293 |
| 1,048,576 | 3 | 0.328 | 0.070 | 0.321 | 0.299 |
| 1,048,576 | 4 | 0.340 | 0.075 | 0.326 | 0.304 |
| 1,048,576 | 5 | 0.348 | 0.073 | 0.348 | 0.319 |
| 1,048,576 | 6 | 0.353 | 0.083 | 0.338 | 0.298 |
| 1,048,576 | 7 | 0.366 | 0.078 | 0.342 | 0.275 |
| 1,048,576 | 8 | 0.349 | 0.078 | 0.346 | 0.290 |
| 4,194,304 | 2 | 0.928 | 0.333 | 0.838 | 0.735 |
| 4,194,304 | 3 | 0.918 | 0.306 | 0.850 | 0.753 |
| 4,194,304 | 4 | 0.890 | 0.301 | 0.854 | 0.795 |
| 4,194,304 | 5 | 0.976 | 0.336 | 0.907 | 0.782 |
| 4,194,304 | 6 | 0.973 | 0.318 | 0.879 | 0.795 |
| 4,194,304 | 7 | 0.936 | 0.297 | 0.878 | 0.823 |
| 4,194,304 | 8 | 0.968 | 0.312 | 0.924 | 0.865 |
| 16,777,216 | 2 | 3.022 | 1.128 | 2.983 | 2.210 |
| 16,777,216 | 3 | 3.160 | 1.177 | 2.993 | 2.255 |
| 16,777,216 | 4 | 3.117 | 1.185 | 3.088 | 2.304 |
| 16,777,216 | 5 | 3.157 | 1.221 | 3.085 | 2.353 |
| 16,777,216 | 6 | 3.177 | 1.208 | 3.102 | 2.427 |
| 16,777,216 | 7 | 3.248 | 1.180 | 3.163 | 2.694 |
| 16,777,216 | 8 | 3.217 | 1.197 | 3.175 | 2.884 |

First median win over one Polars query, followed by the first batch size that wins at every remaining sampled size. A dash means no such win in this run.

| Rows | Zero-copy Metal | Snapshot Metal |
|---:|---:|---:|
| 1,048,576 | — / — | — / — |
| 4,194,304 | — / — | — / — |
| 16,777,216 | — / — | — / — |

Metal command-buffer GPU time in milliseconds, measured on the device. The end-to-end table above also includes key preparation, submission, waiting, readback and release.

| Rows | Predicates | Zero-copy Metal GPU ms | Snapshot Metal GPU ms |
|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.049 | 0.042 |
| 1,048,576 | 3 | 0.051 | 0.047 |
| 1,048,576 | 4 | 0.053 | 0.046 |
| 1,048,576 | 5 | 0.066 | 0.061 |
| 1,048,576 | 6 | 0.068 | 0.061 |
| 1,048,576 | 7 | 0.065 | 0.061 |
| 1,048,576 | 8 | 0.064 | 0.061 |
| 4,194,304 | 2 | 0.134 | 0.134 |
| 4,194,304 | 3 | 0.138 | 0.138 |
| 4,194,304 | 4 | 0.138 | 0.139 |
| 4,194,304 | 5 | 0.175 | 0.173 |
| 4,194,304 | 6 | 0.176 | 0.173 |
| 4,194,304 | 7 | 0.175 | 0.173 |
| 4,194,304 | 8 | 0.175 | 0.172 |
| 16,777,216 | 2 | 0.344 | 0.348 |
| 16,777,216 | 3 | 0.338 | 0.349 |
| 16,777,216 | 4 | 0.340 | 0.351 |
| 16,777,216 | 5 | 0.369 | 0.380 |
| 16,777,216 | 6 | 0.350 | 0.359 |
| 16,777,216 | 7 | 0.351 | 0.370 |
| 16,777,216 | 8 | 0.360 | 0.371 |

| Rows | Source key chunks | Registered key chunks | IPC source files |
|---:|---:|---:|---:|
| 1,048,576 | 1 | 1 | 1 |
| 4,194,304 | 1 | 1 | 1 |
| 16,777,216 | 4 | 4 | 4 |

All routes start with the same eager Polars frame backed by independent uncompressed Arrow IPC files in immutable Python bytes, one per chunk of up to 4,194,304 rows. The files are joined without rechunking. Dataset creation and IPC decoding occur before timing for all three routes. Each zero-copy preparation receives the original owner and checks the physical input spans. The snapshot route copies from the identical frame.

The Int64 key has about 5% nulls. Valid keys are uniform random integers. The same distinct thresholds cycle through all six operators. Query expressions and predicate specifications are prepared outside the timer. The process, allocator and pipelines are warm. Each call checks against PyArrow and verifies native import byte counts and GPU counters outside the timer. The JSON retains individual samples, seed, expected results, source hashes and the loaded library hash.

Polars 1.44.2 (16 threads), PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2.
