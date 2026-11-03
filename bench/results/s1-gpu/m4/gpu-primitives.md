# S1 GPU primitives: Apple M4 Max

Measured 2026-10-21 with `bench/s1/gpu_primitives.py`; source digest `2151c68f8db1d687`. Medians of 20 warm calls after 3 warm-ups (baselines: 1 warm-up). GPU outputs matched the native CPU outputs byte for byte in every case before timing. AUTO still selects the CPU; this is routing input, not a release claim.

| Primitive | Rows | GPU median (p95) ms | GPU busy ms | Native CPU, Metal storage | Native CPU, CPU storage | NumPy | PyArrow |
|---|---|---|---|---|---|---|---|
| scan_u64 | 1M | 1.01 (1.26) | 0.16 | 2.75 | 2.56 | 1.54 | 2.16 |
| scan_u64 | 16M | 9.05 (9.70) | 1.95 | 44.57 | 41.76 | 24.63 | 38.98 |
| scan_u64 | 64M | 35.00 (38.01) | 6.43 | 169.57 | 164.06 | 98.56 | 155.72 |
| take_i64 | 1M | 1.32 (1.84) | 0.39 | 3.24 | 2.99 | 1.84 | 0.82 |
| take_i64 | 16M | 10.30 (10.64) | 3.74 | 152.67 | 148.91 | 129.50 | 52.20 |
| take_i64 | 64M | 47.41 (50.11) | 18.97 | 656.77 | 641.15 | 560.91 | 254.92 |
| take_i64_nulls | 1M | 1.35 (2.06) | 0.43 | 6.69 | 6.38 | n/a | 3.70 |
| take_i64_nulls | 16M | 10.88 (11.73) | 4.14 | 216.93 | 210.59 | n/a | 133.29 |
| take_i64_nulls | 64M | 52.26 (54.25) | 22.69 | 923.94 | 904.46 | n/a | 570.42 |
| sort_k32_positions | 1M | 2.28 (3.53) | 0.80 | 16.88 | 16.06 | 82.73 | 68.32 |
| sort_k32_positions | 16M | 29.73 (38.35) | 10.38 | 268.05 | 260.96 | 3424.02 | 1483.84 |
| sort_k32_positions | 64M | 117.20 (119.98) | 39.31 | 1069.98 | 1049.23 | 26141.65 | 6956.73 |
| sort_k64_positions | 1M | 3.01 (4.99) | 1.14 | 30.30 | 29.72 | 91.26 | 68.71 |
| sort_k64_positions | 16M | 50.03 (55.33) | 24.44 | 482.22 | 478.38 | 5176.12 | 1549.66 |
| sort_k64_positions | 64M | 198.42 (206.04) | 100.82 | 1938.34 | 1901.83 | 32860.03 | 7262.63 |
| invert_u64 | 1M | 1.23 (1.75) | 0.36 | 2.96 | 2.60 | 1.96 | 2.84 |
| invert_u64 | 16M | 10.84 (11.05) | 4.26 | 70.84 | 68.03 | 60.32 | 78.33 |
| invert_u64 | 64M | 50.23 (58.92) | 21.33 | 344.51 | 332.57 | 280.61 | 355.91 |

## Cold first use (fresh process, smallest size)

| Primitive | First call ms | Second call ms |
|---|---|---|
| scan_u64 | 5.54 | 1.49 |
| take_i64 | 6.07 | 1.47 |
| take_i64_nulls | 6.64 | 1.30 |
| sort_k32_positions | 7.99 | 3.73 |
| sort_k64_positions | 9.73 | 5.56 |
| invert_u64 | 6.16 | 1.18 |

## GPU call after 3.5 s idle

| Primitive | Rows | Samples ms | Warm median ms |
|---|---|---|---|
| scan_u64 | 16M | 26.95, 25.05, 25.94 | 9.05 |
| take_i64 | 16M | 38.89, 34.71, 35.13 | 10.30 |
| take_i64_nulls | 16M | 41.05, 37.87, 37.00 | 10.88 |
| sort_k32_positions | 16M | 57.51, 37.26, 44.72 | 29.73 |
| sort_k64_positions | 16M | 79.55, 80.48, 78.61 | 50.03 |
| invert_u64 | 16M | 31.27, 34.42, 35.19 | 10.84 |

## New buffer: allocate and zero-fill

| Storage | MiB | Median ms | GB/s |
|---|---|---|---|
| metal | 128 | 4.43 | 30.3 |
| metal | 512 | 18.11 | 29.6 |
| metal | 1024 | 36.93 | 29.1 |
| cpu | 128 | 0.49 | 271.3 |
| cpu | 512 | 2.01 | 267.7 |
| cpu | 1024 | 4.06 | 264.4 |

Baseline semantics differ: NumPy's cumsum is inclusive and unchecked, PyArrow's cumulative_sum_checked is inclusive and checked; the native scan is exclusive, checked and appends the total. Sorts return stable uint64 positions (NumPy int64); NumPy and PyArrow sort these keys by comparison, the native routes by radix. Native routes allocate their outputs inside the timed region, including the zero fill every new buffer receives. The native CPU routes are single-threaded references; Polars, the plan's binding CPU baseline, is not measured here.
