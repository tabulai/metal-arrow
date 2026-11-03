# Native CPU selection: before and after

| Record | Measured | Library | Source |
|---|---|---|---|
| before | 2026-10-21 | `a837bee70858518d` | `5c460b9b611547d4` |
| after | 2026-10-21 | `bf853611adc0e08f` | `d95ea2dea612a2d1` |

Medians of 20 warm calls. Every case first checked that the GPU and both native CPU routes return equal results.

| Case | Rows | CPU before ms | CPU after ms | Speedup | CPU after, Metal storage ms | PyArrow ms | PyArrow / CPU after | GPU before / after ms |
|---|---|---|---|---|---|---|---|---|
| column_take_i64 | 1M | 1.8 | 1.8 | 1.00x | 1.8 | 2.0 | 1.14x | 1.06 / 1.32 |
| column_take_i64 | 16M | 65.2 | 67.5 | 0.96x | 68.0 | 99.3 | 1.47x | 5.75 / 5.71 |
| column_take_i64 | 64M | 297.0 | 307.9 | 0.96x | 307.6 | 435.2 | 1.41x | 28.40 / 28.30 |
| chunked_take_f64 | 1M | 6.1 | 2.8 | 2.21x | 2.7 | 2.2 | 0.80x | 1.41 / 1.47 |
| chunked_take_f64 | 16M | 122.8 | 70.9 | 1.73x | 70.3 | 104.1 | 1.47x | 5.93 / 5.88 |
| chunked_take_f64 | 64M | 512.4 | 345.6 | 1.48x | 345.3 | 473.7 | 1.37x | 28.88 / 28.76 |
| column_filter_i64 | 1M | 1.2 | 1.2 | 1.07x | 1.2 | 4.0 | 3.42x | 1.54 / 1.25 |
| column_filter_i64 | 16M | 20.2 | 18.3 | 1.10x | 18.5 | 70.6 | 3.86x | 4.93 / 5.00 |
| column_filter_i64 | 64M | 80.1 | 74.2 | 1.08x | 73.5 | 280.9 | 3.79x | 19.00 / 18.82 |
| chunked_filter_bool | 1M | 1.5 | 1.6 | 0.99x | 1.6 | 4.4 | 2.85x | 1.05 / 1.04 |
| chunked_filter_bool | 16M | 25.9 | 25.2 | 1.03x | 25.3 | 72.0 | 2.86x | 4.89 / 4.98 |
| chunked_filter_bool | 64M | 104.4 | 101.2 | 1.03x | 101.2 | 287.4 | 2.84x | 18.99 / 17.99 |
| chunked_combine_dictionary | 1M | 0.3 | 0.1 | 2.40x | 0.1 | 0.1 | 0.73x | 1.04 / 0.82 |
| chunked_combine_dictionary | 16M | 5.1 | 3.3 | 1.55x | 3.3 | 3.8 | 1.17x | 2.50 / 2.53 |
| chunked_combine_dictionary | 64M | 20.4 | 13.5 | 1.51x | 13.5 | 15.0 | 1.11x | 8.80 / 8.76 |
| table_take | 1M | 22.4 | 10.3 | 2.18x | 10.3 | 8.9 | 0.87x | 2.24 / 2.22 |
| table_take | 16M | 426.5 | 227.0 | 1.88x | 227.5 | 338.7 | 1.49x | 29.64 / 29.62 |
| table_take | 64M | 1847.0 | 1159.2 | 1.59x | 1156.6 | 1587.4 | 1.37x | 146.20 / 145.83 |
| table_filter | 1M | 5.0 | 4.5 | 1.09x | 4.5 | 7.7 | 1.69x | 1.59 / 1.61 |
| table_filter | 16M | 79.2 | 72.2 | 1.10x | 71.9 | 119.7 | 1.66x | 8.67 / 9.08 |
| table_filter | 64M | 316.4 | 287.6 | 1.10x | 288.0 | 480.7 | 1.67x | 32.19 / 32.02 |
| table_combine | 1M | 1.3 | 0.8 | 1.66x | 0.8 | 0.5 | 0.58x | 0.89 / 0.90 |
| table_combine | 16M | 21.0 | 13.9 | 1.51x | 14.1 | 20.1 | 1.44x | 7.96 / 7.91 |
| table_combine | 64M | 84.8 | 56.2 | 1.51x | 56.2 | 84.8 | 1.51x | 30.38 / 30.26 |
| column_sort_i64 | 1M | 37.9 | 37.4 | 1.01x | 38.0 | 64.1 | 1.71x | 1.81 / 1.79 |
| column_sort_i64 | 16M | 610.3 | 607.3 | 1.00x | 609.7 | 1434.9 | 2.36x | 28.34 / 28.39 |
| column_sort_i64 | 64M | 2462.9 | 2437.0 | 1.01x | 2441.3 | 6755.0 | 2.77x | 116.85 / 115.71 |
| chunked_sort_f64_desc | 1M | 41.2 | 40.9 | 1.01x | 40.9 | 80.1 | 1.96x | 1.87 / 1.91 |
| chunked_sort_f64_desc | 16M | 661.9 | 658.5 | 1.01x | 657.3 | 1750.3 | 2.66x | 27.20 / 27.23 |
| chunked_sort_f64_desc | 64M | 2655.6 | 2635.4 | 1.01x | 2637.9 | 8880.3 | 3.37x | 111.45 / 110.71 |
| chunked_sort_dictionary | 1M | 24.6 | 24.3 | 1.01x | 24.2 | n/a | n/a | 2.26 / 1.48 |
| chunked_sort_dictionary | 16M | 395.6 | 380.8 | 1.04x | 384.5 | n/a | n/a | 8.94 / 8.98 |
| chunked_sort_dictionary | 64M | 1555.6 | 1538.8 | 1.01x | 1554.0 | n/a | n/a | 32.93 / 32.98 |
| table_sort_2key | 1M | 66.4 | 65.9 | 1.01x | 65.9 | 98.8 | 1.50x | 2.55 / 2.67 |
| table_sort_2key | 16M | 1249.0 | 1221.8 | 1.02x | 1226.2 | 3072.6 | 2.51x | 37.17 / 36.95 |
| table_sort_2key | 64M | 5590.5 | 5542.0 | 1.01x | 5546.4 | 15200.4 | 2.74x | 154.35 / 153.42 |
| chunked_invert_i64 | 1M | 15.3 | 15.2 | 1.00x | 15.3 | 2.9 | 0.19x | 0.93 / 0.81 |
| chunked_invert_i64 | 16M | 255.6 | 250.3 | 1.02x | 251.9 | 78.5 | 0.31x | 5.04 / 5.02 |
| chunked_invert_i64 | 64M | 1099.2 | 1102.1 | 1.00x | 1101.0 | 357.8 | 0.32x | 20.80 / 20.64 |
