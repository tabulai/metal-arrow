# S1 GPU primitives: Apple M4 Max

Measured 2026-10-21 with `bench/s1/gpu_primitives.py`; source digest `2664c3d6aacc863d`, library `221db9c1e37fef8d`. Buffer cache: library default. Medians of 20 warm calls after 3 warm-ups (baselines: 1 warm-up); NumPy and PyArrow baselines skipped. GPU outputs matched the native CPU outputs byte for byte in every case before timing. AUTO still selects the CPU; this is routing input, not a release claim.

| Primitive | Rows | GPU median (p95) ms | GPU busy ms | GPU buffers new/reused | Native CPU, Metal storage | Native CPU, CPU storage | NumPy | PyArrow |
|---|---|---|---|---|---|---|---|---|
| scan_u64 | 1M | 0.49 (0.75) | 0.15 | 0/3 | 2.45 | 2.48 | n/a | n/a |
| scan_u64 | 16M | 2.21 (2.77) | 1.58 | 0/3 | 39.73 | 40.64 | n/a | n/a |
| scan_u64 | 64M | 4.03 (4.78) | 3.82 | 0/3 | 155.25 | 156.84 | n/a | n/a |
| take_i64 | 1M | 0.87 (1.34) | 0.39 | 0/3 | 2.97 | 2.92 | n/a | n/a |
| take_i64 | 16M | 3.99 (4.71) | 3.67 | 0/3 | 151.28 | 151.55 | n/a | n/a |
| take_i64 | 64M | 19.03 (19.10) | 18.60 | 0/3 | 648.58 | 655.53 | n/a | n/a |
| take_i64_nulls | 1M | 0.93 (1.17) | 0.52 | 0/4 | 6.34 | 6.06 | n/a | n/a |
| take_i64_nulls | 16M | 4.44 (5.18) | 4.08 | 0/4 | 206.67 | 208.41 | n/a | n/a |
| take_i64_nulls | 64M | 22.93 (22.99) | 22.49 | 0/4 | 888.82 | 894.96 | n/a | n/a |
| sort_k32_positions | 1M | 1.79 (2.03) | 1.24 | 0/8 | 16.30 | 15.87 | n/a | n/a |
| sort_k32_positions | 16M | 9.45 (9.50) | 9.09 | 0/8 | 259.53 | 258.55 | n/a | n/a |
| sort_k32_positions | 64M | 39.64 (39.77) | 39.20 | 0/8 | 1040.95 | 1039.16 | n/a | n/a |
| sort_k64_positions | 1M | 1.64 (3.07) | 1.01 | 0/8 | 29.34 | 29.69 | n/a | n/a |
| sort_k64_positions | 16M | 24.58 (24.77) | 24.20 | 0/8 | 474.96 | 475.16 | n/a | n/a |
| sort_k64_positions | 64M | 101.47 (101.79) | 100.86 | 0/8 | 1893.45 | 1904.92 | n/a | n/a |
| invert_u64 | 1M | 0.74 (1.29) | 0.36 | 0/3 | 2.63 | 2.62 | n/a | n/a |
| invert_u64 | 16M | 4.74 (5.42) | 4.36 | 0/3 | 66.83 | 66.67 | n/a | n/a |
| invert_u64 | 64M | 19.72 (19.82) | 19.28 | 0/3 | 326.78 | 326.97 | n/a | n/a |

## Cold first use (fresh process, smallest size)

| Primitive | First call ms | Second call ms |
|---|---|---|
| scan_u64 | 6.55 | 1.33 |
| take_i64 | 6.25 | 0.74 |
| take_i64_nulls | 6.31 | 0.84 |
| sort_k32_positions | 7.55 | 1.74 |
| sort_k64_positions | 8.73 | 3.78 |
| invert_u64 | 5.96 | 1.08 |

## GPU call after 3.5 s idle

| Primitive | Rows | Samples ms | Warm median ms |
|---|---|---|---|
| scan_u64 | 16M | 15.92, 16.08, 11.72 | 2.21 |
| take_i64 | 16M | 27.21, 25.48, 26.48 | 3.99 |
| take_i64_nulls | 16M | 36.23, 29.23, 31.61 | 4.44 |
| sort_k32_positions | 16M | 32.19, 30.33, 37.56 | 9.45 |
| sort_k64_positions | 16M | 52.28, 54.46, 50.61 | 24.58 |
| invert_u64 | 16M | 25.29, 26.17, 27.48 | 4.74 |

## New zeroed buffer

| Storage | MiB | Median ms | GB/s |
|---|---|---|---|
| metal, fresh | 128 | 4.45 | 30.2 |
| metal, fresh | 512 | 18.08 | 29.7 |
| metal, fresh | 1024 | 37.08 | 29.0 |
| metal, reused | 128 | 0.51 | 265.4 |
| metal, reused | 512 | 2.00 | 267.8 |
| metal, reused | 1024 | 4.02 | 266.8 |
| cpu | 128 | 0.51 | 265.2 |
| cpu | 512 | 2.00 | 269.0 |
| cpu | 1024 | 3.99 | 268.9 |

Baseline semantics differ: NumPy's cumsum is inclusive and unchecked, PyArrow's cumulative_sum_checked is inclusive and checked; the native scan is exclusive, checked and appends the total. Sorts return stable uint64 positions (NumPy int64); NumPy and PyArrow sort these keys by comparison, the native routes by radix. Native routes allocate their outputs inside the timed region. The native CPU routes are single-threaded references; Polars, the plan's binding CPU baseline, is not measured here.
