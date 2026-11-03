# S1 GPU primitives: Apple M1 Ultra

Measured 2026-11-03 with `bench/s1/gpu_primitives.py`; source digest `6350e94ae69a8045`, library `a0bbbc29567aad73`. Buffer cache: library default. Medians of 20 warm calls after 3 warm-ups (baselines: 1 warm-up). GPU outputs matched the native CPU outputs byte for byte in every case before timing. AUTO still selects the CPU; this is routing input, not a release claim.

| Primitive | Rows | GPU median (p95) ms | GPU busy ms | GPU buffers new/reused | Native CPU, Metal storage | Native CPU, CPU storage | NumPy | PyArrow |
|---|---|---|---|---|---|---|---|---|
| scan_u64 | 1M | 0.66 (1.00) | 0.13 | 0/3 | 4.54 | 4.54 | 2.31 | 2.49 |
| scan_u64 | 16M | 1.67 (2.15) | 1.01 | 0/3 | 71.35 | 71.30 | 36.42 | 49.65 |
| scan_u64 | 64M | 3.58 (4.55) | 3.06 | 0/3 | 285.63 | 284.57 | 146.01 | 197.92 |
| take_i64 | 1M | 0.63 (0.80) | 0.12 | 0/3 | 7.43 | 8.12 | 5.13 | 1.57 |
| take_i64 | 16M | 16.58 (17.28) | 14.99 | 0/3 | 278.39 | 277.60 | 212.22 | 83.16 |
| take_i64 | 64M | 75.60 (76.92) | 73.61 | 0/3 | 1208.81 | 1216.62 | 917.76 | 395.37 |
| take_i64_nulls | 1M | 0.78 (1.30) | 0.29 | 0/4 | 12.24 | 12.21 | n/a | 7.38 |
| take_i64_nulls | 16M | 13.87 (14.72) | 13.02 | 0/4 | 353.27 | 352.53 | n/a | 229.09 |
| take_i64_nulls | 64M | 68.36 (69.82) | 67.20 | 0/4 | 1651.87 | 1643.97 | n/a | 997.55 |
| sort_k32_positions | 1M | 1.24 (2.08) | 0.67 | 0/8 | 29.88 | 29.83 | 104.66 | 87.56 |
| sort_k32_positions | 16M | 83.11 (85.62) | 82.23 | 0/8 | 479.53 | 480.01 | 6229.60 | 2029.50 |
| sort_k32_positions | 64M | 383.46 (385.18) | 381.74 | 0/8 | 1916.04 | 1916.86 | 43082.79 | 9819.65 |
| sort_k64_positions | 1M | 1.77 (2.31) | 1.23 | 0/8 | 39.66 | 39.77 | 131.75 | 92.92 |
| sort_k64_positions | 16M | 199.22 (205.28) | 198.48 | 0/8 | 698.27 | 720.40 | 8745.21 | 2183.06 |
| sort_k64_positions | 64M | 850.27 (861.27) | 849.69 | 0/8 | 3857.09 | 3930.44 | 51895.36 | 10382.17 |
| invert_u64 | 1M | 0.76 (0.85) | 0.24 | 0/3 | 3.45 | 3.41 | 2.53 | 3.29 |
| invert_u64 | 16M | 17.55 (18.09) | 16.28 | 0/3 | 86.32 | 88.52 | 95.51 | 134.51 |
| invert_u64 | 64M | 82.12 (83.39) | 79.67 | 0/3 | 500.59 | 505.40 | 442.62 | 631.76 |

## Cold first use (fresh process, smallest size)

| Primitive | First call ms | Second call ms |
|---|---|---|
| scan_u64 | 11.36 | 0.73 |
| take_i64 | 11.41 | 0.71 |
| take_i64_nulls | 12.25 | 0.94 |
| sort_k32_positions | 16.31 | 1.44 |
| sort_k64_positions | 15.43 | 2.51 |
| invert_u64 | 8.34 | 0.90 |

## GPU call after 3.5 s idle

| Primitive | Rows | Samples ms | Warm median ms |
|---|---|---|---|
| scan_u64 | 16M | 14.22, 8.97, 7.62 | 1.67 |
| take_i64 | 16M | 35.69, 32.92, 37.79 | 16.58 |
| take_i64_nulls | 16M | 29.10, 27.21, 28.19 | 13.87 |
| sort_k32_positions | 16M | 110.63, 102.88, 104.83 | 83.11 |
| sort_k64_positions | 16M | 224.25, 229.35, 228.18 | 199.22 |
| invert_u64 | 16M | 37.19, 30.51, 33.85 | 17.55 |

## New zeroed buffer

| Storage | MiB | Median ms | GB/s |
|---|---|---|---|
| metal, fresh | 128 | 9.01 | 14.9 |
| metal, fresh | 512 | 37.93 | 14.2 |
| metal, fresh | 1024 | 74.34 | 14.4 |
| metal, reused | 128 | 1.47 | 91.0 |
| metal, reused | 512 | 5.87 | 91.5 |
| metal, reused | 1024 | 11.75 | 91.4 |
| cpu | 128 | 1.46 | 92.2 |
| cpu | 512 | 5.89 | 91.1 |
| cpu | 1024 | 11.85 | 90.6 |

Baseline semantics differ: NumPy's cumsum is inclusive and unchecked, PyArrow's cumulative_sum_checked is inclusive and checked; the native scan is exclusive, checked and appends the total. Sorts return stable uint64 positions (NumPy int64); NumPy and PyArrow sort these keys by comparison, the native routes by radix. Native routes allocate their outputs inside the timed region. The native CPU routes are single-threaded references; Polars, the plan's binding CPU baseline, is not measured here.
