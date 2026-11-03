# S1 GPU column routes: Apple M4 Max

Measured 2026-10-21 with `bench/s1/gpu_columns.py`; source digest `42bf59d7db0e99a0`, library `6ea387f2dc3fc582`. Library-default buffer cache. Medians of 20 warm calls after 3 warm-ups (PyArrow: 1 warm-up). Before timing, every GPU result equalled the native CPU result (values and nulls, floats by bits, chunk lengths and accounting; capacities within one storage kind). AUTO still selects the CPU; this is routing input, not a release claim.

| Case | Rows | GPU median (p95) ms | GPU busy ms | Buffers new/reused | Native CPU, Metal storage | Native CPU, CPU storage | PyArrow | CPU/GPU | PyArrow agrees |
|---|---|---|---|---|---|---|---|---|---|
| column_take_i64 | 1M | 1.06 (1.42) | 0.71 | 0.0/7.0 | 30.68 | 30.61 | 2.06 | 29.00x | yes |
| column_take_i64 | 16M | 5.74 (5.80) | 5.35 | 0.0/7.0 | 746.42 | 747.36 | 100.91 | 130.26x | yes |
| column_take_i64 | 64M | 28.25 (28.36) | 27.87 | 0.0/7.0 | 3129.85 | 3122.52 | 436.48 | 110.52x | yes |
| chunked_take_f64 | 1M | 1.43 (1.81) | 0.78 | 0.0/16.0 | 51.48 | 51.26 | 2.21 | 35.87x | yes |
| chunked_take_f64 | 16M | 5.90 (6.00) | 5.50 | 0.0/16.0 | 1061.71 | 1061.86 | 105.21 | 179.89x | yes |
| chunked_take_f64 | 64M | 28.97 (29.05) | 28.55 | 0.0/16.0 | 4374.06 | 4386.95 | 468.24 | 151.42x | yes |
| column_filter_i64 | 1M | 1.34 (1.93) | 0.79 | 0.0/10.0 | 21.60 | 21.10 | 4.12 | 15.77x | yes |
| column_filter_i64 | 16M | 4.94 (5.74) | 3.93 | 0.0/10.0 | 338.66 | 343.29 | 70.47 | 69.43x | yes |
| column_filter_i64 | 64M | 18.70 (18.87) | 15.74 | 0.0/10.0 | 1361.63 | 1362.38 | 280.25 | 72.85x | yes |
| chunked_filter_bool | 1M | 1.03 (2.76) | 0.79 | 0.0/31.0 | 22.25 | 21.66 | 4.57 | 20.93x | yes |
| chunked_filter_bool | 16M | 5.01 (6.12) | 3.91 | 0.0/31.0 | 348.95 | 355.90 | 71.36 | 71.01x | yes |
| chunked_filter_bool | 64M | 18.08 (18.62) | 14.97 | 0.0/31.0 | 1400.60 | 1398.36 | 289.15 | 77.33x | yes |
| chunked_combine_dictionary | 1M | 0.80 (1.05) | 0.50 | 0.0/4.0 | 1.28 | 1.27 | 0.09 | 1.57x | yes |
| chunked_combine_dictionary | 16M | 2.49 (3.69) | 2.40 | 0.0/4.0 | 22.51 | 21.94 | 3.81 | 8.83x | yes |
| chunked_combine_dictionary | 64M | 8.72 (8.84) | 8.35 | 0.0/4.0 | 76.76 | 77.09 | 14.90 | 8.84x | yes |
| table_take | 1M | 2.32 (3.40) | 1.97 | 0.0/57.0 | 192.90 | 193.34 | 9.06 | 83.39x | yes |
| table_take | 16M | 29.68 (29.95) | 29.20 | 0.0/57.0 | 3786.33 | 3797.39 | 342.56 | 127.94x | yes |
| table_take | 64M | 146.47 (146.61) | 145.85 | 0.0/57.0 | 15951.50 | 16001.84 | 1590.16 | 109.25x | yes |
| table_filter | 1M | 1.59 (4.54) | 1.60 | 0.0/82.0 | 85.45 | 84.27 | 7.68 | 53.13x | yes |
| table_filter | 16M | 8.59 (9.03) | 7.43 | 0.0/82.0 | 1365.09 | 1355.95 | 119.64 | 157.77x | yes |
| table_filter | 64M | 31.91 (32.10) | 28.81 | 0.0/82.0 | 5426.28 | 5394.49 | 474.02 | 169.07x | yes |
| table_combine | 1M | 0.90 (2.61) | 1.14 | 0.0/16.0 | 8.93 | 8.90 | 0.46 | 9.83x | yes |
| table_combine | 16M | 7.99 (8.49) | 7.53 | 0.0/16.0 | 133.83 | 134.12 | 19.38 | 16.80x | yes |
| table_combine | 64M | 30.26 (30.34) | 29.78 | 0.0/16.0 | 483.18 | 481.64 | 76.88 | 15.92x | yes |
| column_sort_i64 | 1M | 1.79 (4.61) | 1.40 | 0.0/19.0 | 37.72 | 38.04 | 65.01 | 21.28x | yes |
| column_sort_i64 | 16M | 28.53 (28.74) | 27.65 | 0.0/19.0 | 603.69 | 606.33 | 1441.66 | 21.25x | yes |
| column_sort_i64 | 64M | 116.11 (116.48) | 115.20 | 0.0/19.0 | 2429.23 | 2422.36 | 6793.02 | 20.86x | yes |
| chunked_sort_f64_desc | 1M | 1.86 (4.91) | 1.51 | 0.0/19.0 | 41.31 | 41.62 | 80.63 | 22.40x | yes |
| chunked_sort_f64_desc | 16M | 27.32 (27.60) | 26.42 | 0.0/19.0 | 659.85 | 658.24 | 1764.33 | 24.10x | yes |
| chunked_sort_f64_desc | 64M | 111.40 (111.69) | 110.44 | 0.0/19.0 | 2644.57 | 2643.53 | 8985.79 | 23.73x | yes |
| chunked_sort_dictionary | 1M | 1.48 (2.99) | 0.74 | 0.0/12.0 | 25.01 | 25.41 | n/a | 17.15x | n/a |
| chunked_sort_dictionary | 16M | 8.95 (9.65) | 7.82 | 0.0/12.0 | 387.87 | 393.14 | n/a | 43.95x | n/a |
| chunked_sort_dictionary | 64M | 33.02 (33.24) | 31.82 | 0.0/12.0 | 1547.52 | 1550.01 | n/a | 46.94x | n/a |
| table_sort_2key | 1M | 2.61 (6.55) | 1.76 | 0.0/31.0 | 66.61 | 66.45 | 99.73 | 25.43x | yes |
| table_sort_2key | 16M | 37.32 (37.44) | 35.80 | 0.0/31.0 | 1257.01 | 1251.83 | 3140.52 | 33.54x | yes |
| table_sort_2key | 64M | 154.09 (154.60) | 152.59 | 0.0/31.0 | 5581.19 | 5564.82 | 15295.60 | 36.11x | yes |
| chunked_invert_i64 | 1M | 0.80 (1.20) | 0.45 | 0.0/5.0 | 15.31 | 15.32 | 2.90 | 19.20x | yes |
| chunked_invert_i64 | 16M | 5.12 (6.40) | 4.53 | 0.0/5.0 | 254.62 | 254.56 | 81.61 | 49.72x | yes |
| chunked_invert_i64 | 64M | 20.97 (21.18) | 19.54 | 0.0/5.0 | 1102.60 | 1102.08 | 359.44 | 52.56x | yes |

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
| column_take_i64 | 8.36 | 1.33 |
| chunked_take_f64 | 6.96 | 1.48 |
| column_filter_i64 | 8.89 | 1.33 |
| chunked_filter_bool | 8.81 | 3.57 |
| chunked_combine_dictionary | 6.64 | 1.63 |
| table_take | 14.66 | 7.66 |
| table_filter | 11.82 | 4.93 |
| table_combine | 8.77 | 2.72 |
| column_sort_i64 | 11.99 | 4.96 |
| chunked_sort_f64_desc | 12.79 | 4.90 |
| chunked_sort_dictionary | 10.08 | 2.83 |
| table_sort_2key | 14.51 | 6.37 |
| chunked_invert_i64 | 6.32 | 0.83 |

CPU/GPU is the native CPU route on CPU storage over the GPU route, by median wall time. The native CPU routes are single-threaded references; PyArrow uses its default thread pool where its kernels are parallel. PyArrow chunks its outputs differently, so agreement is checked after combining chunks. PyArrow 20 has no sort_indices for dictionary chunked arrays. Polars, the plan's binding CPU baseline, is not measured here.
