# S1 GPU column routes: Apple M4 Max

Measured 2026-10-21 with `bench/s1/gpu_columns.py`; source digest `5c460b9b611547d4`, library `a837bee70858518d`. Library-default buffer cache. Medians of 20 warm calls after 3 warm-ups (PyArrow: 1 warm-up). Before timing, every GPU result equalled the native CPU result (values and nulls, floats by bits, chunk lengths and accounting; capacities within one storage kind). AUTO still selects the CPU; this is routing input, not a release claim.

| Case | Rows | GPU median (p95) ms | GPU busy ms | Buffers new/reused | Native CPU, Metal storage | Native CPU, CPU storage | PyArrow | CPU/GPU | PyArrow agrees |
|---|---|---|---|---|---|---|---|---|---|
| column_take_i64 | 1M | 1.06 (1.57) | 0.53 | 0.0/7.0 | 1.80 | 1.79 | 2.04 | 1.69x | yes |
| column_take_i64 | 16M | 5.75 (6.71) | 5.36 | 0.0/7.0 | 65.49 | 65.18 | 100.31 | 11.33x | yes |
| column_take_i64 | 64M | 28.40 (28.54) | 28.00 | 0.0/7.0 | 298.15 | 297.05 | 439.79 | 10.46x | yes |
| chunked_take_f64 | 1M | 1.41 (1.86) | 0.68 | 0.0/16.0 | 6.23 | 6.09 | 2.20 | 4.31x | yes |
| chunked_take_f64 | 16M | 5.93 (6.84) | 5.54 | 0.0/16.0 | 120.75 | 122.75 | 105.61 | 20.69x | yes |
| chunked_take_f64 | 64M | 28.88 (29.09) | 28.47 | 0.0/16.0 | 513.61 | 512.41 | 473.72 | 17.74x | yes |
| column_filter_i64 | 1M | 1.54 (1.93) | 0.72 | 0.0/10.0 | 1.24 | 1.25 | 3.99 | 0.81x | yes |
| column_filter_i64 | 16M | 4.93 (5.11) | 3.89 | 0.0/10.0 | 20.24 | 20.22 | 70.94 | 4.10x | yes |
| column_filter_i64 | 64M | 19.00 (19.84) | 15.78 | 0.0/10.0 | 80.61 | 80.13 | 281.85 | 4.22x | yes |
| chunked_filter_bool | 1M | 1.05 (2.65) | 0.71 | 0.0/31.0 | 1.56 | 1.55 | 4.46 | 1.48x | yes |
| chunked_filter_bool | 16M | 4.89 (5.84) | 3.89 | 0.0/31.0 | 25.97 | 25.94 | 72.23 | 5.30x | yes |
| chunked_filter_bool | 64M | 18.99 (21.39) | 15.81 | 0.0/31.0 | 103.43 | 104.38 | 291.52 | 5.50x | yes |
| chunked_combine_dictionary | 1M | 1.04 (1.47) | 0.44 | 0.0/4.0 | 0.29 | 0.31 | 0.09 | 0.30x | yes |
| chunked_combine_dictionary | 16M | 2.50 (3.23) | 2.38 | 0.0/4.0 | 4.99 | 5.05 | 3.92 | 2.02x | yes |
| chunked_combine_dictionary | 64M | 8.80 (8.87) | 8.37 | 0.0/4.0 | 20.36 | 20.42 | 16.71 | 2.32x | yes |
| table_take | 1M | 2.24 (3.09) | 1.81 | 0.0/57.0 | 22.66 | 22.43 | 8.95 | 10.01x | yes |
| table_take | 16M | 29.64 (29.78) | 29.19 | 0.0/57.0 | 427.47 | 426.55 | 343.62 | 14.39x | yes |
| table_take | 64M | 146.20 (146.74) | 145.60 | 0.0/57.0 | 1842.58 | 1847.02 | 1587.09 | 12.63x | yes |
| table_filter | 1M | 1.59 (4.57) | 1.47 | 0.0/82.0 | 4.99 | 4.98 | 7.70 | 3.14x | yes |
| table_filter | 16M | 8.67 (9.36) | 7.47 | 0.0/82.0 | 78.99 | 79.22 | 121.17 | 9.14x | yes |
| table_filter | 64M | 32.19 (32.55) | 28.90 | 0.0/82.0 | 316.91 | 316.42 | 482.73 | 9.83x | yes |
| table_combine | 1M | 0.89 (2.61) | 0.72 | 0.0/16.0 | 1.33 | 1.31 | 0.44 | 1.47x | yes |
| table_combine | 16M | 7.96 (8.45) | 7.52 | 0.0/16.0 | 21.31 | 21.01 | 20.15 | 2.64x | yes |
| table_combine | 64M | 30.38 (30.50) | 29.89 | 0.0/16.0 | 84.47 | 84.79 | 83.89 | 2.79x | yes |
| column_sort_i64 | 1M | 1.81 (5.01) | 1.23 | 0.0/19.0 | 38.05 | 37.90 | 65.09 | 20.99x | yes |
| column_sort_i64 | 16M | 28.34 (28.63) | 27.43 | 0.0/19.0 | 609.24 | 610.25 | 1446.03 | 21.53x | yes |
| column_sort_i64 | 64M | 116.85 (117.30) | 115.71 | 0.0/19.0 | 2460.39 | 2462.87 | 6846.27 | 21.08x | yes |
| chunked_sort_f64_desc | 1M | 1.87 (4.73) | 1.31 | 0.0/19.0 | 41.35 | 41.16 | 80.65 | 21.98x | yes |
| chunked_sort_f64_desc | 16M | 27.20 (27.50) | 26.26 | 0.0/19.0 | 664.11 | 661.92 | 1760.73 | 24.34x | yes |
| chunked_sort_f64_desc | 64M | 111.45 (111.90) | 110.28 | 0.0/19.0 | 2655.27 | 2655.60 | 8937.77 | 23.83x | yes |
| chunked_sort_dictionary | 1M | 2.26 (3.30) | 0.82 | 0.0/12.0 | 24.67 | 24.61 | n/a | 10.88x | n/a |
| chunked_sort_dictionary | 16M | 8.94 (9.69) | 7.81 | 0.0/12.0 | 389.07 | 395.59 | n/a | 44.26x | n/a |
| chunked_sort_dictionary | 64M | 32.93 (33.13) | 31.75 | 0.0/12.0 | 1537.07 | 1555.63 | n/a | 47.24x | n/a |
| table_sort_2key | 1M | 2.55 (4.98) | 1.39 | 0.0/31.0 | 66.36 | 66.39 | 99.31 | 26.08x | yes |
| table_sort_2key | 16M | 37.17 (37.42) | 35.64 | 0.0/31.0 | 1258.49 | 1249.04 | 3120.19 | 33.60x | yes |
| table_sort_2key | 64M | 154.35 (155.34) | 152.30 | 0.0/31.0 | 5602.54 | 5590.53 | 15251.76 | 36.22x | yes |
| chunked_invert_i64 | 1M | 0.93 (1.53) | 0.29 | 0.0/5.0 | 15.29 | 15.31 | 2.89 | 16.48x | yes |
| chunked_invert_i64 | 16M | 5.04 (5.12) | 4.38 | 0.0/5.0 | 254.63 | 255.64 | 81.66 | 50.77x | yes |
| chunked_invert_i64 | 64M | 20.80 (20.91) | 19.37 | 0.0/5.0 | 1099.59 | 1099.25 | 358.19 | 52.84x | yes |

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
| column_take_i64 | 6.84 | 1.06 |
| chunked_take_f64 | 6.98 | 1.93 |
| column_filter_i64 | 7.64 | 1.39 |
| chunked_filter_bool | 9.19 | 3.30 |
| chunked_combine_dictionary | 6.81 | 1.04 |
| table_take | 13.97 | 7.83 |
| table_filter | 11.35 | 4.66 |
| table_combine | 7.87 | 2.81 |
| column_sort_i64 | 11.69 | 4.79 |
| chunked_sort_f64_desc | 11.37 | 5.50 |
| chunked_sort_dictionary | 9.59 | 3.95 |
| table_sort_2key | 15.36 | 7.12 |
| chunked_invert_i64 | 6.91 | 1.09 |

CPU/GPU is the native CPU route on CPU storage over the GPU route, by median wall time. The native CPU routes are single-threaded references; PyArrow uses its default thread pool where its kernels are parallel. PyArrow chunks its outputs differently, so agreement is checked after combining chunks. PyArrow 20 has no sort_indices for dictionary chunked arrays. Polars, the plan's binding CPU baseline, is not measured here.
