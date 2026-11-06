# Fused counts from immutable Arrow IPC bytes on Apple M4 Max

Median end-to-end milliseconds over 15 shuffled repetitions after 2 warmups. Each Metal measurement includes fresh preparation, one fused GPU dispatch, scalar readback and release. Polars evaluates all sums in one query and returns the same tuple.

| Rows | Predicates | Zero-copy Metal | Its prepare portion | Snapshot Metal | Single Polars query |
|---:|---:|---:|---:|---:|---:|
| 16,777,216 | 1 | 3.936 | 1.108 | 3.931 | 2.122 |
| 16,777,216 | 4 | 6.058 | 1.120 | 5.886 | 2.224 |
| 16,777,216 | 8 | 6.151 | 1.140 | 5.937 | 2.452 |
| 16,777,216 | 9 | 4.818 | 1.136 | 4.690 | 2.988 |
| 16,777,216 | 10 | 4.775 | 1.104 | 4.645 | 3.107 |
| 16,777,216 | 11 | 4.623 | 1.125 | 4.669 | 3.371 |
| 16,777,216 | 12 | 4.875 | 1.145 | 4.623 | 3.280 |
| 16,777,216 | 13 | 4.821 | 1.135 | 4.655 | 3.858 |
| 16,777,216 | 14 | 4.729 | 1.113 | 4.703 | 4.120 |
| 16,777,216 | 15 | 4.677 | 1.122 | 4.497 | 4.706 |
| 16,777,216 | 16 | 4.674 | 1.100 | 4.785 | 5.304 |
| 16,777,216 | 17 | 4.864 | 1.132 | 4.760 | 5.340 |
| 16,777,216 | 18 | 5.056 | 1.146 | 4.772 | 5.761 |
| 16,777,216 | 19 | 5.080 | 1.132 | 4.804 | 5.851 |
| 16,777,216 | 20 | 4.897 | 1.129 | 4.740 | 5.661 |
| 16,777,216 | 24 | 5.057 | 1.125 | 4.814 | 6.396 |
| 16,777,216 | 32 | 5.231 | 1.117 | 4.966 | 8.498 |
| 16,777,216 | 64 | 5.526 | 1.144 | 5.243 | 17.176 |
| 16,777,216 | 256 | 5.914 | 1.144 | 5.721 | 73.674 |

First median win over one Polars query, followed by the first batch size that wins at every remaining sampled size. A dash means no such win in this run.

| Rows | Zero-copy Metal | Snapshot Metal |
|---:|---:|---:|
| 16,777,216 | 15 / 15 | 15 / 15 |

| Rows | Source key chunks | Registered key chunks | IPC source files |
|---:|---:|---:|---:|
| 16,777,216 | 4 | 4 | 4 |

For each repetition and batch size, the harness copies each IPC file into a fresh immutable bytes allocation and opens one new eager Polars frame over those files. This fixture setup occurs outside every timer. All three routes then use that same view in shuffled order. The strict route performs the only Metal registration of the original pages for that owner. Its first registration, first GPU read, scalar readback and release are all inside the timer. The snapshot route copies the key into separate Metal storage. The harness drops the fresh fixture after all three calls. The process and GPU pipelines stay warm. The allocator may recycle virtual addresses after owners are released.

| Rows | Fresh IPC owners including warmups | Distinct key VM page ranges |
|---:|---:|---:|
| 16,777,216 | 1292 | 4 |

The Int64 key has about 5% nulls. Valid keys are uniform random integers. The same distinct thresholds cycle through all six operators. Query expressions and predicate specifications are prepared outside the timer. The process, allocator and pipelines are warm. Each call checks against PyArrow and verifies native import byte counts and GPU counters outside the timer. The JSON retains individual samples, seed, expected results, source hashes and the loaded library hash.

Polars 1.44.2 (16 threads), PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2.
