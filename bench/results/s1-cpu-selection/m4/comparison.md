# Native CPU selection: before and after

| Record | Measured | Library | Source |
|---|---|---|---|
| before | 2026-10-21 | `6ea387f2dc3fc582` | `42bf59d7db0e99a0` |
| after | 2026-10-21 | `bf853611adc0e08f` | `d95ea2dea612a2d1` |

Medians of 20 warm calls. Every case first checked that the GPU and both native CPU routes return equal results.

| Case | Rows | CPU before ms | CPU after ms | Speedup | CPU after, Metal storage ms | PyArrow ms | PyArrow / CPU after | GPU before / after ms |
|---|---|---|---|---|---|---|---|---|
| column_take_i64 | 1M | 30.6 | 1.8 | 17.07x | 1.8 | 2.0 | 1.14x | 1.06 / 1.32 |
| column_take_i64 | 16M | 747.4 | 67.5 | 11.07x | 68.0 | 99.3 | 1.47x | 5.74 / 5.71 |
| column_take_i64 | 64M | 3122.5 | 307.9 | 10.14x | 307.6 | 435.2 | 1.41x | 28.25 / 28.30 |
| chunked_take_f64 | 1M | 51.3 | 2.8 | 18.62x | 2.7 | 2.2 | 0.80x | 1.43 / 1.47 |
| chunked_take_f64 | 16M | 1061.9 | 70.9 | 14.99x | 70.3 | 104.1 | 1.47x | 5.90 / 5.88 |
| chunked_take_f64 | 64M | 4386.9 | 345.6 | 12.69x | 345.3 | 473.7 | 1.37x | 28.97 / 28.76 |
| column_filter_i64 | 1M | 21.1 | 1.2 | 18.02x | 1.2 | 4.0 | 3.42x | 1.34 / 1.25 |
| column_filter_i64 | 16M | 343.3 | 18.3 | 18.76x | 18.5 | 70.6 | 3.86x | 4.94 / 5.00 |
| column_filter_i64 | 64M | 1362.4 | 74.2 | 18.37x | 73.5 | 280.9 | 3.79x | 18.70 / 18.82 |
| chunked_filter_bool | 1M | 21.7 | 1.6 | 13.88x | 1.6 | 4.4 | 2.85x | 1.03 / 1.04 |
| chunked_filter_bool | 16M | 355.9 | 25.2 | 14.12x | 25.3 | 72.0 | 2.86x | 5.01 / 4.98 |
| chunked_filter_bool | 64M | 1398.4 | 101.2 | 13.82x | 101.2 | 287.4 | 2.84x | 18.08 / 17.99 |
| chunked_combine_dictionary | 1M | 1.3 | 0.1 | 9.84x | 0.1 | 0.1 | 0.73x | 0.80 / 0.82 |
| chunked_combine_dictionary | 16M | 21.9 | 3.3 | 6.73x | 3.3 | 3.8 | 1.17x | 2.49 / 2.53 |
| chunked_combine_dictionary | 64M | 77.1 | 13.5 | 5.69x | 13.5 | 15.0 | 1.11x | 8.72 / 8.76 |
| table_take | 1M | 193.3 | 10.3 | 18.83x | 10.3 | 8.9 | 0.87x | 2.32 / 2.22 |
| table_take | 16M | 3797.4 | 227.0 | 16.73x | 227.5 | 338.7 | 1.49x | 29.68 / 29.62 |
| table_take | 64M | 16001.8 | 1159.2 | 13.80x | 1156.6 | 1587.4 | 1.37x | 146.47 / 145.83 |
| table_filter | 1M | 84.3 | 4.5 | 18.53x | 4.5 | 7.7 | 1.69x | 1.59 / 1.61 |
| table_filter | 16M | 1355.9 | 72.2 | 18.79x | 71.9 | 119.7 | 1.66x | 8.59 / 9.08 |
| table_filter | 64M | 5394.5 | 287.6 | 18.76x | 288.0 | 480.7 | 1.67x | 31.91 / 32.02 |
| table_combine | 1M | 8.9 | 0.8 | 11.27x | 0.8 | 0.5 | 0.58x | 0.90 / 0.90 |
| table_combine | 16M | 134.1 | 13.9 | 9.62x | 14.1 | 20.1 | 1.44x | 7.99 / 7.91 |
| table_combine | 64M | 481.6 | 56.2 | 8.57x | 56.2 | 84.8 | 1.51x | 30.26 / 30.26 |
| column_sort_i64 | 1M | 38.0 | 37.4 | 1.02x | 38.0 | 64.1 | 1.71x | 1.79 / 1.79 |
| column_sort_i64 | 16M | 606.3 | 607.3 | 1.00x | 609.7 | 1434.9 | 2.36x | 28.53 / 28.39 |
| column_sort_i64 | 64M | 2422.4 | 2437.0 | 0.99x | 2441.3 | 6755.0 | 2.77x | 116.11 / 115.71 |
| chunked_sort_f64_desc | 1M | 41.6 | 40.9 | 1.02x | 40.9 | 80.1 | 1.96x | 1.86 / 1.91 |
| chunked_sort_f64_desc | 16M | 658.2 | 658.5 | 1.00x | 657.3 | 1750.3 | 2.66x | 27.32 / 27.23 |
| chunked_sort_f64_desc | 64M | 2643.5 | 2635.4 | 1.00x | 2637.9 | 8880.3 | 3.37x | 111.40 / 110.71 |
| chunked_sort_dictionary | 1M | 25.4 | 24.3 | 1.04x | 24.2 | n/a | n/a | 1.48 / 1.48 |
| chunked_sort_dictionary | 16M | 393.1 | 380.8 | 1.03x | 384.5 | n/a | n/a | 8.95 / 8.98 |
| chunked_sort_dictionary | 64M | 1550.0 | 1538.8 | 1.01x | 1554.0 | n/a | n/a | 33.02 / 32.98 |
| table_sort_2key | 1M | 66.5 | 65.9 | 1.01x | 65.9 | 98.8 | 1.50x | 2.61 / 2.67 |
| table_sort_2key | 16M | 1251.8 | 1221.8 | 1.02x | 1226.2 | 3072.6 | 2.51x | 37.32 / 36.95 |
| table_sort_2key | 64M | 5564.8 | 5542.0 | 1.00x | 5546.4 | 15200.4 | 2.74x | 154.09 / 153.42 |
| chunked_invert_i64 | 1M | 15.3 | 15.2 | 1.01x | 15.3 | 2.9 | 0.19x | 0.80 / 0.81 |
| chunked_invert_i64 | 16M | 254.6 | 250.3 | 1.02x | 251.9 | 78.5 | 0.31x | 5.12 / 5.02 |
| chunked_invert_i64 | 64M | 1102.1 | 1102.1 | 1.00x | 1101.0 | 357.8 | 0.32x | 20.97 / 20.64 |
