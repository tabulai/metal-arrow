# Fused counts from immutable Arrow IPC bytes on Apple M4 Max

Median end-to-end milliseconds over 21 shuffled repetitions after 3 warmups. Each Metal measurement includes fresh preparation, one fused GPU dispatch, scalar readback and release. Polars evaluates all sums in one query and returns the same tuple.

| Rows | Predicates | Zero-copy Metal | Its prepare portion | Snapshot Metal | Single Polars query |
|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.332 | 0.077 | 0.328 | 0.297 |
| 1,048,576 | 3 | 0.341 | 0.074 | 0.333 | 0.299 |
| 1,048,576 | 4 | 0.355 | 0.079 | 0.329 | 0.302 |
| 1,048,576 | 5 | 0.373 | 0.078 | 0.348 | 0.294 |
| 1,048,576 | 6 | 0.374 | 0.085 | 0.343 | 0.303 |
| 1,048,576 | 7 | 0.374 | 0.085 | 0.354 | 0.286 |
| 1,048,576 | 8 | 0.370 | 0.085 | 0.353 | 0.323 |
| 4,194,304 | 2 | 1.054 | 0.342 | 0.924 | 0.714 |
| 4,194,304 | 3 | 1.116 | 0.340 | 0.906 | 0.727 |
| 4,194,304 | 4 | 0.995 | 0.322 | 0.910 | 0.740 |
| 4,194,304 | 5 | 1.050 | 0.346 | 1.132 | 0.760 |
| 4,194,304 | 6 | 1.084 | 0.341 | 0.981 | 0.779 |
| 4,194,304 | 7 | 1.111 | 0.333 | 0.968 | 0.788 |
| 4,194,304 | 8 | 1.206 | 0.334 | 0.934 | 0.793 |
| 16,777,216 | 2 | 3.188 | 1.164 | 3.019 | 2.158 |
| 16,777,216 | 3 | 3.286 | 1.206 | 2.994 | 2.183 |
| 16,777,216 | 4 | 3.356 | 1.169 | 3.048 | 2.222 |
| 16,777,216 | 5 | 3.483 | 1.201 | 3.169 | 2.232 |
| 16,777,216 | 6 | 3.475 | 1.174 | 3.202 | 2.301 |
| 16,777,216 | 7 | 3.494 | 1.200 | 3.212 | 2.376 |
| 16,777,216 | 8 | 3.377 | 1.182 | 3.212 | 2.424 |

First median win over one Polars query, followed by the first batch size that wins at every remaining sampled size. A dash means no such win in this run.

| Rows | Zero-copy Metal | Snapshot Metal |
|---:|---:|---:|
| 1,048,576 | — / — | — / — |
| 4,194,304 | — / — | — / — |
| 16,777,216 | — / — | — / — |

Metal command-buffer GPU time in milliseconds, measured on the device. The end-to-end table above also includes key preparation, submission, waiting, readback and release.

| Rows | Predicates | Zero-copy Metal GPU ms | Snapshot Metal GPU ms |
|---:|---:|---:|---:|
| 1,048,576 | 2 | 0.047 | 0.043 |
| 1,048,576 | 3 | 0.050 | 0.048 |
| 1,048,576 | 4 | 0.050 | 0.047 |
| 1,048,576 | 5 | 0.072 | 0.062 |
| 1,048,576 | 6 | 0.069 | 0.062 |
| 1,048,576 | 7 | 0.065 | 0.061 |
| 1,048,576 | 8 | 0.064 | 0.062 |
| 4,194,304 | 2 | 0.134 | 0.136 |
| 4,194,304 | 3 | 0.139 | 0.141 |
| 4,194,304 | 4 | 0.139 | 0.139 |
| 4,194,304 | 5 | 0.177 | 0.176 |
| 4,194,304 | 6 | 0.176 | 0.175 |
| 4,194,304 | 7 | 0.177 | 0.175 |
| 4,194,304 | 8 | 0.177 | 0.173 |
| 16,777,216 | 2 | 0.476 | 0.491 |
| 16,777,216 | 3 | 0.493 | 0.497 |
| 16,777,216 | 4 | 0.492 | 0.486 |
| 16,777,216 | 5 | 0.614 | 0.613 |
| 16,777,216 | 6 | 0.613 | 0.613 |
| 16,777,216 | 7 | 0.614 | 0.612 |
| 16,777,216 | 8 | 0.613 | 0.614 |

| Rows | Source key chunks | Registered key chunks | IPC source files |
|---:|---:|---:|---:|
| 1,048,576 | 1 | 1 | 1 |
| 4,194,304 | 1 | 1 | 1 |
| 16,777,216 | 4 | 4 | 4 |

For each repetition and batch size, the harness copies each IPC file into a fresh immutable bytes allocation and opens one new eager Polars frame over those files. This fixture setup occurs outside every timer. All three routes then use that same view in shuffled order. The strict route performs the only Metal registration of the original pages for that owner. Its first registration, first GPU read, scalar readback and release are all inside the timer. The snapshot route copies the key into separate Metal storage. The harness drops the fresh fixture after all three calls. The process and GPU pipelines stay warm. The allocator may recycle virtual addresses after owners are released.

| Rows | Fresh IPC owners including warmups | Distinct key VM page ranges |
|---:|---:|---:|
| 1,048,576 | 168 | 1 |
| 4,194,304 | 168 | 1 |
| 16,777,216 | 672 | 4 |

The Int64 key has about 5% nulls. Valid keys are uniform random integers. The same distinct thresholds cycle through all six operators. Query expressions and predicate specifications are prepared outside the timer. The process, allocator and pipelines are warm. Each call checks against PyArrow and verifies native import byte counts and GPU counters outside the timer. The JSON retains individual samples, seed, expected results, source hashes and the loaded library hash.

Polars 1.44.2 (16 threads), PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2.
