# Fused counts from immutable Arrow IPC bytes on Apple M4 Max

Median end-to-end milliseconds over 101 shuffled repetitions after 5 warmups. Each Metal measurement includes fresh preparation, one fused GPU dispatch, scalar readback and release. Polars evaluates all sums in one query and returns the same tuple.

| Rows | Predicates | Zero-copy Metal | Its prepare portion | Snapshot Metal | Single Polars query |
|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.310 | 0.065 | 0.300 | 0.307 |
| 1,048,576 | 3 | 0.309 | 0.063 | 0.299 | 0.305 |
| 1,048,576 | 4 | 0.309 | 0.064 | 0.306 | 0.314 |
| 1,048,576 | 5 | 0.329 | 0.067 | 0.322 | 0.326 |
| 1,048,576 | 6 | 0.333 | 0.067 | 0.320 | 0.310 |
| 1,048,576 | 7 | 0.337 | 0.069 | 0.320 | 0.297 |
| 1,048,576 | 8 | 0.337 | 0.070 | 0.329 | 0.295 |

First median win over one Polars query, followed by the first batch size that wins at every remaining sampled size. A dash means no such win in this run.

| Rows | Zero-copy Metal | Snapshot Metal |
|---:|---:|---:|
| 1,048,576 | 4 / — | 2 / — |

Metal command-buffer GPU time in milliseconds, measured on the device. The end-to-end table above also includes key preparation, submission, waiting, readback and release.

| Rows | Predicates | Zero-copy Metal GPU ms | Snapshot Metal GPU ms |
|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.049 | 0.042 |
| 1,048,576 | 3 | 0.051 | 0.046 |
| 1,048,576 | 4 | 0.053 | 0.046 |
| 1,048,576 | 5 | 0.065 | 0.061 |
| 1,048,576 | 6 | 0.064 | 0.060 |
| 1,048,576 | 7 | 0.064 | 0.060 |
| 1,048,576 | 8 | 0.067 | 0.060 |

| Rows | Source key chunks | Registered key chunks | IPC source files |
|---:|---:|---:|---:|
| 1,048,576 | 1 | 1 | 1 |

All routes start with the same eager Polars frame backed by independent uncompressed Arrow IPC files in immutable Python bytes, one per chunk of up to 4,194,304 rows. The files are joined without rechunking. Dataset creation and IPC decoding occur before timing for all three routes. Each zero-copy preparation receives the original owner and checks the physical input spans. The snapshot route copies from the identical frame.

The Int64 key has about 5% nulls. Valid keys are uniform random integers. The same distinct thresholds cycle through all six operators. Query expressions and predicate specifications are prepared outside the timer. The process, allocator and pipelines are warm. Each call checks against PyArrow and verifies native import byte counts and GPU counters outside the timer. The JSON retains individual samples, seed, expected results, source hashes and the loaded library hash.

Polars 1.44.2 (16 threads), PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2.
