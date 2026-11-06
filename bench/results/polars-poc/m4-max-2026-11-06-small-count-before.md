# Fused counts from immutable Arrow IPC bytes on Apple M4 Max

Median end-to-end milliseconds over 31 shuffled repetitions after 3 warmups. Each Metal measurement includes fresh preparation, one fused GPU dispatch, scalar readback and release. Polars evaluates all sums in one query and returns the same tuple.

| Rows | Predicates | Zero-copy Metal | Its prepare portion | Snapshot Metal | Single Polars query |
|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.340 | 0.064 | 0.341 | 0.302 |
| 1,048,576 | 3 | 0.341 | 0.064 | 0.338 | 0.312 |
| 1,048,576 | 4 | 0.345 | 0.066 | 0.339 | 0.316 |
| 1,048,576 | 5 | 0.345 | 0.064 | 0.347 | 0.318 |
| 1,048,576 | 6 | 0.355 | 0.067 | 0.352 | 0.315 |
| 1,048,576 | 7 | 0.361 | 0.067 | 0.351 | 0.297 |
| 1,048,576 | 8 | 0.349 | 0.067 | 0.356 | 0.285 |
| 4,194,304 | 2 | 1.430 | 0.268 | 1.407 | 0.712 |
| 4,194,304 | 3 | 1.471 | 0.290 | 1.432 | 0.698 |
| 4,194,304 | 4 | 1.488 | 0.283 | 1.468 | 0.742 |
| 4,194,304 | 5 | 1.532 | 0.311 | 1.452 | 0.726 |
| 4,194,304 | 6 | 1.541 | 0.304 | 1.460 | 0.740 |
| 4,194,304 | 7 | 1.480 | 0.245 | 1.463 | 0.773 |
| 4,194,304 | 8 | 1.498 | 0.276 | 1.460 | 0.775 |
| 16,777,216 | 2 | 6.086 | 1.180 | 5.926 | 2.434 |
| 16,777,216 | 3 | 6.042 | 1.157 | 5.880 | 2.194 |
| 16,777,216 | 4 | 6.152 | 1.160 | 5.890 | 2.330 |
| 16,777,216 | 5 | 6.041 | 1.211 | 5.970 | 2.316 |
| 16,777,216 | 6 | 6.126 | 1.165 | 5.858 | 2.379 |
| 16,777,216 | 7 | 6.080 | 1.192 | 5.944 | 2.469 |
| 16,777,216 | 8 | 6.168 | 1.181 | 5.969 | 2.520 |

First median win over one Polars query, followed by the first batch size that wins at every remaining sampled size. A dash means no such win in this run.

| Rows | Zero-copy Metal | Snapshot Metal |
|---:|---:|---:|
| 1,048,576 | — / — | — / — |
| 4,194,304 | — / — | — / — |
| 16,777,216 | — / — | — / — |

| Rows | Source key chunks | Registered key chunks | IPC source files |
|---:|---:|---:|---:|
| 1,048,576 | 1 | 1 | 1 |
| 4,194,304 | 1 | 1 | 1 |
| 16,777,216 | 4 | 4 | 4 |

All routes start with the same eager Polars frame backed by independent uncompressed Arrow IPC files in immutable Python bytes, one per chunk of up to 4,194,304 rows. The files are joined without rechunking. Dataset creation and IPC decoding occur before timing for all three routes. Each zero-copy preparation receives the original owner and checks the physical input spans. The snapshot route copies from the identical frame.

The Int64 key has about 5% nulls. Valid keys are uniform random integers. The same distinct thresholds cycle through all six operators. Query expressions and predicate specifications are prepared outside the timer. The process, allocator and pipelines are warm. Each call checks against PyArrow and verifies native import byte counts and GPU counters outside the timer. The JSON retains individual samples, seed, expected results, source hashes and the loaded library hash.

Polars 1.44.2 (16 threads), PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2.
