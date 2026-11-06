# Fused counts from immutable Arrow IPC bytes on Apple M4 Max

Median end-to-end milliseconds over 11 shuffled repetitions after 2 warmups. Each Metal measurement includes fresh preparation, one fused GPU dispatch, scalar readback and release. Polars evaluates all sums in one query and returns the same tuple.

| Rows | Predicates | Zero-copy Metal | Its prepare portion | Snapshot Metal | Single Polars query |
|---:|---:|---:|---:|---:|---:|
| 16,777,216 | 1 | 4.185 | 1.137 | 3.505 | 2.161 |
| 16,777,216 | 8 | 6.209 | 1.196 | 5.914 | 2.444 |
| 16,777,216 | 9 | 5.043 | 1.171 | 4.884 | 2.944 |
| 16,777,216 | 12 | 5.012 | 1.177 | 4.763 | 3.951 |
| 16,777,216 | 16 | 5.402 | 1.127 | 5.218 | 5.143 |
| 16,777,216 | 20 | 4.389 | 1.167 | 4.872 | 5.801 |
| 16,777,216 | 32 | 5.138 | 1.130 | 4.527 | 9.024 |
| 16,777,216 | 64 | 5.533 | 1.222 | 5.307 | 19.906 |
| 16,777,216 | 128 | 5.679 | 1.166 | 5.560 | 41.904 |
| 16,777,216 | 256 | 5.843 | 1.173 | 6.054 | 87.021 |
| 16,777,216 | 1024 | 7.472 | 1.187 | 7.559 | 365.197 |

First median win over one Polars query, followed by the first batch size that wins at every remaining sampled size. A dash means no such win in this run.

| Rows | Zero-copy Metal | Snapshot Metal |
|---:|---:|---:|
| 16,777,216 | 20 / 20 | 20 / 20 |

| Rows | Source key chunks | Registered key chunks | IPC source files |
|---:|---:|---:|---:|
| 16,777,216 | 4 | 4 | 4 |

All routes start with the same eager Polars frame backed by independent uncompressed Arrow IPC files in immutable Python bytes, one per chunk of up to 4,194,304 rows. The files are joined without rechunking. Dataset creation and IPC decoding occur before timing for all three routes. Each zero-copy preparation receives the original owner and checks the physical input spans. The snapshot route copies from the identical frame.

The Int64 key has about 5% nulls. About 95% of valid keys are zero. The same distinct thresholds cycle through all six operators. Query expressions and predicate specifications are prepared outside the timer. The process, allocator and pipelines are warm. Each call checks against PyArrow and verifies native import byte counts and GPU counters outside the timer. The JSON retains individual samples, seed, expected results, source hashes and the loaded library hash.

Polars 1.44.2 (16 threads), PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2.
