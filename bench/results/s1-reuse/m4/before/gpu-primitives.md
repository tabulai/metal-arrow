# S1 GPU primitives: Apple M4 Max

Measured 2026-10-21 with `bench/s1/gpu_primitives.py`; source digest `05fb27b19df1b115`, library `ef68f30dd9501470`. Buffer cache: not in this library. Medians of 20 warm calls after 3 warm-ups (baselines: 1 warm-up); NumPy and PyArrow baselines skipped. GPU outputs matched the native CPU outputs byte for byte in every case before timing. AUTO still selects the CPU; this is routing input, not a release claim.

| Primitive | Rows | GPU median (p95) ms | GPU busy ms | GPU buffers new/reused | Native CPU, Metal storage | Native CPU, CPU storage | NumPy | PyArrow |
|---|---|---|---|---|---|---|---|---|
| scan_u64 | 1M | 0.88 (1.35) | 0.15 | n/a | 2.74 | 2.55 | n/a | n/a |
| scan_u64 | 16M | 8.53 (9.35) | 1.79 | n/a | 43.57 | 40.09 | n/a | n/a |
| scan_u64 | 64M | 32.54 (35.59) | 6.07 | n/a | 180.65 | 157.53 | n/a | n/a |
| take_i64 | 1M | 1.57 (1.89) | 0.36 | n/a | 3.10 | 2.87 | n/a | n/a |
| take_i64 | 16M | 10.17 (10.38) | 3.68 | n/a | 155.65 | 152.25 | n/a | n/a |
| take_i64 | 64M | 50.51 (53.79) | 19.67 | n/a | 667.43 | 651.35 | n/a | n/a |
| take_i64_nulls | 1M | 1.37 (1.88) | 0.36 | n/a | 6.55 | 6.10 | n/a | n/a |
| take_i64_nulls | 16M | 10.61 (11.50) | 4.13 | n/a | 211.09 | 206.42 | n/a | n/a |
| take_i64_nulls | 64M | 51.46 (55.11) | 22.45 | n/a | 897.21 | 888.96 | n/a | n/a |
| sort_k32_positions | 1M | 2.19 (3.49) | 0.76 | n/a | 16.64 | 16.30 | n/a | n/a |
| sort_k32_positions | 16M | 29.88 (32.60) | 9.97 | n/a | 270.31 | 263.83 | n/a | n/a |
| sort_k32_positions | 64M | 116.13 (117.39) | 39.23 | n/a | 1067.50 | 1051.41 | n/a | n/a |
| sort_k64_positions | 1M | 2.65 (3.01) | 0.86 | n/a | 30.16 | 29.41 | n/a | n/a |
| sort_k64_positions | 16M | 49.24 (50.27) | 24.14 | n/a | 483.02 | 482.55 | n/a | n/a |
| sort_k64_positions | 64M | 203.72 (212.61) | 100.96 | n/a | 1975.48 | 1931.83 | n/a | n/a |
| invert_u64 | 1M | 1.42 (1.80) | 0.37 | n/a | 2.95 | 2.68 | n/a | n/a |
| invert_u64 | 16M | 10.82 (11.42) | 4.25 | n/a | 71.00 | 67.30 | n/a | n/a |
| invert_u64 | 64M | 52.11 (58.96) | 21.98 | n/a | 340.41 | 325.28 | n/a | n/a |

## Cold first use (fresh process, smallest size)

| Primitive | First call ms | Second call ms |
|---|---|---|
| scan_u64 | 6.48 | 1.03 |
| take_i64 | 6.34 | 1.14 |
| take_i64_nulls | 6.34 | 1.32 |
| sort_k32_positions | 8.28 | 3.46 |
| sort_k64_positions | 9.82 | 5.26 |
| invert_u64 | 6.19 | 1.11 |

## GPU call after 3.5 s idle

| Primitive | Rows | Samples ms | Warm median ms |
|---|---|---|---|
| scan_u64 | 16M | 21.65, 25.46, 18.90 | 8.53 |
| take_i64 | 16M | 37.76, 30.37, 35.33 | 10.17 |
| take_i64_nulls | 16M | 32.42, 37.62, 37.25 | 10.61 |
| sort_k32_positions | 16M | 49.79, 53.41, 45.51 | 29.88 |
| sort_k64_positions | 16M | 85.38, 76.26, 78.69 | 49.24 |
| invert_u64 | 16M | 36.07, 36.81, 34.37 | 10.82 |

## New zeroed buffer

| Storage | MiB | Median ms | GB/s |
|---|---|---|---|
| metal, fresh | 128 | 4.34 | 31.0 |
| metal, fresh | 512 | 18.72 | 28.7 |
| metal, fresh | 1024 | 37.40 | 28.7 |
| cpu | 128 | 0.49 | 271.4 |
| cpu | 512 | 1.98 | 271.5 |
| cpu | 1024 | 3.90 | 275.5 |

Baseline semantics differ: NumPy's cumsum is inclusive and unchecked, PyArrow's cumulative_sum_checked is inclusive and checked; the native scan is exclusive, checked and appends the total. Sorts return stable uint64 positions (NumPy int64); NumPy and PyArrow sort these keys by comparison, the native routes by radix. Native routes allocate their outputs inside the timed region. The native CPU routes are single-threaded references; Polars, the plan's binding CPU baseline, is not measured here.
