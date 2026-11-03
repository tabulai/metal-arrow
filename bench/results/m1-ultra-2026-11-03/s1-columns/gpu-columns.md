# S1 GPU column routes: Apple M1 Ultra

Measured 2026-11-03 with `bench/s1/gpu_columns.py`; source digest `35a20b2a63945f30`, library `a0bbbc29567aad73`. Library-default buffer cache. Medians of 20 warm calls after 3 warm-ups (PyArrow: 1 warm-up). Before timing, every GPU result equalled the native CPU result (values and nulls, floats by bits, chunk lengths and accounting; capacities within one storage kind). AUTO still selects the CPU; this is routing input, not a release claim.

| Case | Rows | GPU median (p95) ms | GPU busy ms | Buffers new/reused | Native CPU, Metal storage | Native CPU, CPU storage | PyArrow | CPU/GPU | PyArrow agrees |
|---|---|---|---|---|---|---|---|---|---|
| column_take_i64 | 1M | 0.89 (1.11) | 0.33 | 0.0/7.0 | 3.19 | 3.04 | 4.68 | 3.41x | yes |
| column_take_i64 | 16M | 15.79 (16.66) | 14.66 | 0.0/7.0 | 90.12 | 90.30 | 170.28 | 5.72x | yes |
| column_take_i64 | 64M | 77.17 (78.83) | 75.84 | 0.0/7.0 | 492.88 | 496.24 | 780.79 | 6.43x | yes |
| chunked_take_f64 | 1M | 1.19 (1.48) | 0.60 | 0.0/16.0 | 4.40 | 4.41 | 4.77 | 3.70x | yes |
| chunked_take_f64 | 16M | 16.06 (16.77) | 15.01 | 0.0/16.0 | 95.96 | 94.52 | 185.62 | 5.88x | yes |
| chunked_take_f64 | 64M | 77.95 (79.08) | 76.53 | 0.0/16.0 | 575.58 | 572.09 | 852.03 | 7.34x | yes |
| column_filter_i64 | 1M | 1.20 (1.30) | 0.26 | 0.0/10.0 | 1.60 | 1.65 | 5.74 | 1.37x | yes |
| column_filter_i64 | 16M | 4.56 (5.84) | 2.21 | 0.0/10.0 | 26.25 | 26.14 | 98.16 | 5.73x | yes |
| column_filter_i64 | 64M | 17.79 (20.70) | 10.55 | 0.0/10.0 | 104.84 | 104.75 | 393.65 | 5.89x | yes |
| chunked_filter_bool | 1M | 1.83 (2.65) | 0.93 | 0.0/31.0 | 2.37 | 2.33 | 5.88 | 1.28x | yes |
| chunked_filter_bool | 16M | 5.26 (6.44) | 2.85 | 0.0/31.0 | 37.29 | 37.29 | 94.52 | 7.09x | yes |
| chunked_filter_bool | 64M | 17.47 (18.92) | 9.79 | 0.0/31.0 | 148.81 | 148.48 | 378.49 | 8.50x | yes |
| chunked_combine_dictionary | 1M | 0.72 (0.78) | 0.15 | 0.0/4.0 | 0.27 | 0.27 | 0.14 | 0.37x | yes |
| chunked_combine_dictionary | 16M | 1.44 (2.30) | 1.06 | 0.0/4.0 | 4.84 | 4.87 | 6.63 | 3.37x | yes |
| chunked_combine_dictionary | 64M | 3.83 (6.21) | 3.36 | 0.0/4.0 | 19.21 | 19.06 | 26.43 | 4.98x | yes |
| table_take | 1M | 3.41 (4.74) | 2.87 | 0.0/57.0 | 15.63 | 15.65 | 15.97 | 4.58x | yes |
| table_take | 16M | 70.46 (71.16) | 69.28 | 0.0/57.0 | 303.67 | 305.73 | 578.05 | 4.34x | yes |
| table_take | 64M | 341.03 (342.43) | 338.88 | 0.0/57.0 | 1986.13 | 2052.34 | 3061.58 | 6.02x | yes |
| table_filter | 1M | 2.66 (3.99) | 1.79 | 0.0/82.0 | 6.55 | 6.61 | 10.05 | 2.49x | yes |
| table_filter | 16M | 8.66 (8.87) | 5.79 | 0.0/82.0 | 103.37 | 103.48 | 153.80 | 11.95x | yes |
| table_filter | 64M | 31.13 (32.31) | 21.72 | 0.0/82.0 | 413.78 | 414.44 | 614.26 | 13.31x | yes |
| table_combine | 1M | 1.05 (1.63) | 0.56 | 0.0/16.0 | 1.35 | 1.33 | 0.69 | 1.27x | yes |
| table_combine | 16M | 4.15 (4.67) | 3.34 | 0.0/16.0 | 20.40 | 20.41 | 35.88 | 4.92x | yes |
| table_combine | 64M | 13.69 (14.39) | 12.60 | 0.0/16.0 | 81.76 | 81.63 | 144.71 | 5.96x | yes |
| column_sort_i64 | 1M | 2.60 (4.37) | 1.46 | 0.0/19.0 | 61.74 | 61.87 | 86.60 | 23.84x | yes |
| column_sort_i64 | 16M | 140.44 (141.79) | 138.37 | 0.0/19.0 | 990.62 | 990.57 | 2009.99 | 7.05x | yes |
| column_sort_i64 | 64M | 656.61 (677.81) | 656.84 | 0.0/19.0 | 3982.11 | 3981.62 | 9595.01 | 6.06x | yes |
| chunked_sort_f64_desc | 1M | 2.74 (3.42) | 1.43 | 0.0/19.0 | 66.23 | 65.98 | 107.38 | 24.07x | yes |
| chunked_sort_f64_desc | 16M | 119.20 (120.92) | 116.30 | 0.0/19.0 | 1063.16 | 1068.16 | 2515.14 | 8.96x | yes |
| chunked_sort_f64_desc | 64M | 585.72 (591.39) | 582.50 | 0.0/19.0 | 4248.96 | 4247.03 | 12930.73 | 7.25x | yes |
| chunked_sort_dictionary | 1M | 2.36 (3.60) | 0.56 | 0.0/12.0 | 39.01 | 39.35 | n/a | 16.66x | n/a |
| chunked_sort_dictionary | 16M | 23.62 (25.93) | 21.72 | 0.0/12.0 | 619.62 | 629.10 | n/a | 26.64x | n/a |
| chunked_sort_dictionary | 64M | 97.11 (100.04) | 94.17 | 0.0/12.0 | 2440.45 | 2449.61 | n/a | 25.23x | n/a |
| table_sort_2key | 1M | 3.79 (5.07) | 1.62 | 0.0/31.0 | 111.38 | 110.32 | 154.10 | 29.09x | yes |
| table_sort_2key | 16M | 162.28 (163.31) | 158.11 | 0.0/31.0 | 2106.32 | 2142.41 | 5190.46 | 13.20x | yes |
| table_sort_2key | 64M | 784.39 (792.82) | 778.33 | 0.0/31.0 | 9191.70 | 9211.99 | 24819.93 | 11.74x | yes |
| chunked_invert_i64 | 1M | 0.82 (1.09) | 0.25 | 0.0/5.0 | 18.66 | 18.66 | 3.27 | 22.69x | yes |
| chunked_invert_i64 | 16M | 18.45 (18.83) | 16.40 | 0.0/5.0 | 369.59 | 367.52 | 135.41 | 19.92x | yes |
| chunked_invert_i64 | 64M | 83.43 (84.41) | 79.88 | 0.0/5.0 | 1954.65 | 1950.24 | 635.71 | 23.38x | yes |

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
| column_take_i64 | 14.95 | 1.96 |
| chunked_take_f64 | 12.63 | 1.37 |
| column_filter_i64 | 18.68 | 1.33 |
| chunked_filter_bool | 22.80 | 2.63 |
| chunked_combine_dictionary | 11.69 | 0.77 |
| table_take | 19.08 | 5.09 |
| table_filter | 27.43 | 3.89 |
| table_combine | 12.98 | 1.40 |
| column_sort_i64 | 20.01 | 3.73 |
| chunked_sort_f64_desc | 21.72 | 3.60 |
| chunked_sort_dictionary | 71.42 | 2.59 |
| table_sort_2key | 21.09 | 4.98 |
| chunked_invert_i64 | 12.76 | 0.85 |

CPU/GPU is the native CPU route on CPU storage over the GPU route, by median wall time. The native CPU routes are single-threaded references; PyArrow uses its default thread pool where its kernels are parallel. PyArrow chunks its outputs differently, so agreement is checked after combining chunks. PyArrow 20 has no sort_indices for dictionary chunked arrays. Polars, the plan's binding CPU baseline, is not measured here.
