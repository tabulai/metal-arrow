# S1 GPU column routes: Apple M4 Max

Measured 2026-10-21 with `bench/s1/gpu_columns.py`; source digest `d95ea2dea612a2d1`, library `bf853611adc0e08f`. Library-default buffer cache. Medians of 20 warm calls after 3 warm-ups (PyArrow: 1 warm-up). Before timing, every GPU result equalled the native CPU result (values and nulls, floats by bits, chunk lengths and accounting; capacities within one storage kind). AUTO still selects the CPU; this is routing input, not a release claim.

| Case | Rows | GPU median (p95) ms | GPU busy ms | Buffers new/reused | Native CPU, Metal storage | Native CPU, CPU storage | PyArrow | CPU/GPU | PyArrow agrees |
|---|---|---|---|---|---|---|---|---|---|
| column_take_i64 | 1M | 1.32 (1.67) | 0.72 | 0.0/7.0 | 1.79 | 1.79 | 2.05 | 1.36x | yes |
| column_take_i64 | 16M | 5.71 (5.83) | 5.33 | 0.0/7.0 | 68.04 | 67.54 | 99.27 | 11.83x | yes |
| column_take_i64 | 64M | 28.30 (28.39) | 27.87 | 0.0/7.0 | 307.61 | 307.86 | 435.19 | 10.88x | yes |
| chunked_take_f64 | 1M | 1.47 (2.01) | 0.93 | 0.0/16.0 | 2.74 | 2.75 | 2.21 | 1.87x | yes |
| chunked_take_f64 | 16M | 5.88 (5.95) | 5.52 | 0.0/16.0 | 70.29 | 70.86 | 104.12 | 12.06x | yes |
| chunked_take_f64 | 64M | 28.76 (28.82) | 28.33 | 0.0/16.0 | 345.31 | 345.65 | 473.66 | 12.02x | yes |
| column_filter_i64 | 1M | 1.25 (1.73) | 0.50 | 0.0/10.0 | 1.17 | 1.17 | 4.01 | 0.94x | yes |
| column_filter_i64 | 16M | 5.00 (5.09) | 3.87 | 0.0/10.0 | 18.51 | 18.30 | 70.56 | 3.66x | yes |
| column_filter_i64 | 64M | 18.82 (19.35) | 15.79 | 0.0/10.0 | 73.51 | 74.15 | 280.94 | 3.94x | yes |
| chunked_filter_bool | 1M | 1.04 (2.88) | 0.65 | 0.0/31.0 | 1.57 | 1.56 | 4.44 | 1.50x | yes |
| chunked_filter_bool | 16M | 4.98 (5.06) | 3.84 | 0.0/31.0 | 25.26 | 25.21 | 72.00 | 5.06x | yes |
| chunked_filter_bool | 64M | 17.99 (18.79) | 14.95 | 0.0/31.0 | 101.22 | 101.16 | 287.37 | 5.62x | yes |
| chunked_combine_dictionary | 1M | 0.82 (0.87) | 0.50 | 0.0/4.0 | 0.13 | 0.13 | 0.09 | 0.16x | yes |
| chunked_combine_dictionary | 16M | 2.53 (3.09) | 2.17 | 0.0/4.0 | 3.28 | 3.26 | 3.81 | 1.29x | yes |
| chunked_combine_dictionary | 64M | 8.76 (8.83) | 8.34 | 0.0/4.0 | 13.51 | 13.54 | 15.02 | 1.55x | yes |
| table_take | 1M | 2.22 (2.97) | 1.96 | 0.0/57.0 | 10.28 | 10.27 | 8.92 | 4.62x | yes |
| table_take | 16M | 29.62 (29.71) | 29.17 | 0.0/57.0 | 227.49 | 226.97 | 338.72 | 7.66x | yes |
| table_take | 64M | 145.83 (146.26) | 145.31 | 0.0/57.0 | 1156.61 | 1159.18 | 1587.37 | 7.95x | yes |
| table_filter | 1M | 1.61 (1.71) | 0.96 | 0.0/82.0 | 4.51 | 4.55 | 7.68 | 2.82x | yes |
| table_filter | 16M | 9.08 (9.78) | 7.55 | 0.0/82.0 | 71.86 | 72.16 | 119.69 | 7.95x | yes |
| table_filter | 64M | 32.02 (32.17) | 28.80 | 0.0/82.0 | 287.96 | 287.60 | 480.69 | 8.98x | yes |
| table_combine | 1M | 0.90 (2.64) | 0.90 | 0.0/16.0 | 0.81 | 0.79 | 0.46 | 0.88x | yes |
| table_combine | 16M | 7.91 (8.01) | 7.51 | 0.0/16.0 | 14.11 | 13.94 | 20.11 | 1.76x | yes |
| table_combine | 64M | 30.26 (30.37) | 29.78 | 0.0/16.0 | 56.16 | 56.18 | 84.84 | 1.86x | yes |
| column_sort_i64 | 1M | 1.79 (4.88) | 1.49 | 0.0/19.0 | 37.96 | 37.39 | 64.06 | 20.86x | yes |
| column_sort_i64 | 16M | 28.39 (28.60) | 27.49 | 0.0/19.0 | 609.69 | 607.33 | 1434.94 | 21.39x | yes |
| column_sort_i64 | 64M | 115.71 (116.26) | 114.69 | 0.0/19.0 | 2441.32 | 2437.04 | 6754.98 | 21.06x | yes |
| chunked_sort_f64_desc | 1M | 1.91 (4.68) | 1.27 | 0.0/19.0 | 40.92 | 40.89 | 80.13 | 21.43x | yes |
| chunked_sort_f64_desc | 16M | 27.23 (27.66) | 26.32 | 0.0/19.0 | 657.29 | 658.47 | 1750.32 | 24.19x | yes |
| chunked_sort_f64_desc | 64M | 110.71 (111.45) | 109.78 | 0.0/19.0 | 2637.93 | 2635.41 | 8880.29 | 23.80x | yes |
| chunked_sort_dictionary | 1M | 1.48 (2.69) | 0.73 | 0.0/12.0 | 24.15 | 24.34 | n/a | 16.47x | n/a |
| chunked_sort_dictionary | 16M | 8.98 (9.58) | 7.79 | 0.0/12.0 | 384.49 | 380.85 | n/a | 42.43x | n/a |
| chunked_sort_dictionary | 64M | 32.98 (33.57) | 31.78 | 0.0/12.0 | 1553.99 | 1538.77 | n/a | 46.65x | n/a |
| table_sort_2key | 1M | 2.67 (3.94) | 1.61 | 0.0/31.0 | 65.95 | 65.93 | 98.80 | 24.66x | yes |
| table_sort_2key | 16M | 36.95 (37.21) | 35.31 | 0.0/31.0 | 1226.20 | 1221.76 | 3072.59 | 33.06x | yes |
| table_sort_2key | 64M | 153.42 (154.15) | 151.84 | 0.0/31.0 | 5546.37 | 5541.97 | 15200.41 | 36.12x | yes |
| chunked_invert_i64 | 1M | 0.81 (0.83) | 0.45 | 0.0/5.0 | 15.25 | 15.24 | 2.87 | 18.71x | yes |
| chunked_invert_i64 | 16M | 5.02 (5.11) | 4.38 | 0.0/5.0 | 251.92 | 250.28 | 78.52 | 49.86x | yes |
| chunked_invert_i64 | 64M | 20.64 (20.72) | 19.21 | 0.0/5.0 | 1101.01 | 1102.11 | 357.76 | 53.40x | yes |

## Cases

- `column_take_i64`: column take, int64 values (10% null), int64 indices.
- `chunked_take_f64`: chunked take, float64 values in 8 chunks, indices in 4 chunks.
- `column_filter_i64`: column filter, int64 values, 50% selection with 2% null, drop.
- `chunked_filter_bool`: chunked filter, Boolean values in 8 chunks, selection in 6 chunks, emit null.
- `chunked_combine_dictionary`: chunked combine, dictionary<int32, string> codes in 8 chunks.
- `table_take`: table take, 4 columns (int64, float64, Boolean, dictionary), indices in 4 chunks.
- `table_filter`: table filter, the same table, drop.
- `table_combine`: table combine, the same table.
- `column_sort_i64`: column sort_indices, int64 with nulls, ascending, nulls at end.
- `chunked_sort_f64_desc`: chunked sort_indices, float64 with NaN, -0 and nulls, descending, nulls at start.
- `chunked_sort_dictionary`: chunked sort_indices, dictionary<int32, string> (1000 entries) in 8 chunks.
- `table_sort_2key`: table sort_indices, int32 (1000 groups) ascending then float64 descending.
- `chunked_invert_i64`: chunked invert_permutation, int64 permutation in 8 chunks.

## Cold first use (fresh process, smallest size)

| Case | First call ms | Second call ms |
|---|---|---|
| column_take_i64 | 7.05 | 1.08 |
| chunked_take_f64 | 7.28 | 1.80 |
| column_filter_i64 | 8.49 | 2.46 |
| chunked_filter_bool | 9.22 | 2.87 |
| chunked_combine_dictionary | 6.40 | 0.87 |
| table_take | 14.46 | 7.68 |
| table_filter | 10.92 | 4.46 |
| table_combine | 8.56 | 2.43 |
| column_sort_i64 | 11.44 | 5.12 |
| chunked_sort_f64_desc | 11.49 | 4.48 |
| chunked_sort_dictionary | 9.43 | 2.73 |
| table_sort_2key | 15.21 | 7.24 |
| chunked_invert_i64 | 6.52 | 1.15 |

CPU/GPU is the native CPU route on CPU storage over the GPU route, by median wall time. The native CPU routes are single-threaded references; PyArrow uses its default thread pool where its kernels are parallel. PyArrow chunks its outputs differently, so agreement is checked after combining chunks. PyArrow 20 has no sort_indices for dictionary chunked arrays. Polars, the plan's binding CPU baseline, is not measured here.
