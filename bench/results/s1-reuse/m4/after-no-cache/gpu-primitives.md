# S1 GPU primitives: Apple M4 Max

Measured 2026-10-21 with `bench/s1/gpu_primitives.py`; source digest `2664c3d6aacc863d`, library `221db9c1e37fef8d`. Buffer cache: disabled. Medians of 20 warm calls after 3 warm-ups (baselines: 1 warm-up); NumPy and PyArrow baselines skipped. GPU outputs matched the native CPU outputs byte for byte in every case before timing. AUTO still selects the CPU; this is routing input, not a release claim.

| Primitive | Rows | GPU median (p95) ms | GPU busy ms | GPU buffers new/reused | Native CPU, Metal storage | Native CPU, CPU storage | NumPy | PyArrow |
|---|---|---|---|---|---|---|---|---|
| scan_u64 | 1M | 0.82 (1.08) | 0.15 | 3/0 | 1.98 | 2.55 | n/a | n/a |
| scan_u64 | 16M | 3.76 (5.02) | 1.19 | 3/0 | 35.43 | 41.17 | n/a | n/a |
| scan_u64 | 64M | 14.15 (16.42) | 4.31 | 3/0 | 137.24 | 161.35 | n/a | n/a |
| take_i64 | 1M | 1.00 (1.62) | 0.39 | 3/0 | 3.30 | 2.98 | n/a | n/a |
| take_i64 | 16M | 6.48 (6.72) | 3.70 | 3/0 | 159.67 | 154.99 | n/a | n/a |
| take_i64 | 64M | 29.17 (29.93) | 18.68 | 3/0 | 665.89 | 674.46 | n/a | n/a |
| take_i64_nulls | 1M | 1.06 (1.38) | 0.37 | 4/0 | 6.53 | 6.20 | n/a | n/a |
| take_i64_nulls | 16M | 7.04 (7.96) | 4.09 | 4/0 | 232.64 | 212.53 | n/a | n/a |
| take_i64_nulls | 64M | 33.07 (33.46) | 22.49 | 4/0 | 926.32 | 904.46 | n/a | n/a |
| sort_k32_positions | 1M | 2.32 (2.90) | 1.06 | 8/0 | 16.87 | 16.36 | n/a | n/a |
| sort_k32_positions | 16M | 17.32 (17.70) | 9.17 | 8/0 | 270.10 | 262.07 | n/a | n/a |
| sort_k32_positions | 64M | 70.27 (72.40) | 39.34 | 8/0 | 1077.30 | 1052.27 | n/a | n/a |
| sort_k64_positions | 1M | 1.75 (3.98) | 1.24 | 8/0 | 29.95 | 29.22 | n/a | n/a |
| sort_k64_positions | 16M | 34.91 (35.37) | 24.27 | 8/0 | 486.80 | 477.75 | n/a | n/a |
| sort_k64_positions | 64M | 142.49 (147.02) | 100.93 | 8/0 | 1953.08 | 1928.50 | n/a | n/a |
| invert_u64 | 1M | 1.06 (1.46) | 0.36 | 3/0 | 2.96 | 2.65 | n/a | n/a |
| invert_u64 | 16M | 7.28 (7.71) | 4.44 | 3/0 | 73.07 | 68.77 | n/a | n/a |
| invert_u64 | 64M | 30.69 (33.33) | 19.69 | 3/0 | 347.00 | 331.49 | n/a | n/a |

## Cold first use (fresh process, smallest size)

| Primitive | First call ms | Second call ms |
|---|---|---|
| scan_u64 | 6.23 | 1.01 |
| take_i64 | 6.53 | 0.92 |
| take_i64_nulls | 6.37 | 1.79 |
| sort_k32_positions | 8.09 | 3.03 |
| sort_k64_positions | 8.73 | 4.54 |
| invert_u64 | 6.56 | 1.32 |

## GPU call after 3.5 s idle

| Primitive | Rows | Samples ms | Warm median ms |
|---|---|---|---|
| scan_u64 | 16M | 18.47, 18.82, 17.66 | 3.76 |
| take_i64 | 16M | 30.84, 28.32, 29.45 | 6.48 |
| take_i64_nulls | 16M | 33.35, 34.59, 31.35 | 7.04 |
| sort_k32_positions | 16M | 33.48, 40.42, 39.02 | 17.32 |
| sort_k64_positions | 16M | 68.77, 60.05, 62.02 | 34.91 |
| invert_u64 | 16M | 29.03, 25.82, 28.39 | 7.28 |

## New zeroed buffer

| Storage | MiB | Median ms | GB/s |
|---|---|---|---|
| metal, fresh | 128 | 4.57 | 29.3 |
| metal, fresh | 512 | 19.56 | 27.4 |
| metal, fresh | 1024 | 38.16 | 28.1 |
| metal, reused | 128 | 0.51 | 261.7 |
| metal, reused | 512 | 2.06 | 260.2 |
| metal, reused | 1024 | 4.27 | 251.4 |
| cpu | 128 | 0.52 | 260.2 |
| cpu | 512 | 2.10 | 255.8 |
| cpu | 1024 | 4.23 | 253.6 |

Baseline semantics differ: NumPy's cumsum is inclusive and unchecked, PyArrow's cumulative_sum_checked is inclusive and checked; the native scan is exclusive, checked and appends the total. Sorts return stable uint64 positions (NumPy int64); NumPy and PyArrow sort these keys by comparison, the native routes by radix. Native routes allocate their outputs inside the timed region. The native CPU routes are single-threaded references; Polars, the plan's binding CPU baseline, is not measured here.
