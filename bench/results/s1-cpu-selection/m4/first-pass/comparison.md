# Native CPU selection: before and after

| Record | Measured | Library | Source |
|---|---|---|---|
| before | 2026-10-21 | `6ea387f2dc3fc582` | `42bf59d7db0e99a0` |
| after | 2026-10-21 | `a837bee70858518d` | `5c460b9b611547d4` |

Medians of 20 warm calls. Every case first checked that the GPU and both native CPU routes return equal results.

| Case | Rows | CPU before ms | CPU after ms | Speedup | CPU after, Metal storage ms | PyArrow ms | PyArrow / CPU after | GPU before / after ms |
|---|---|---|---|---|---|---|---|---|
| column_take_i64 | 1M | 30.6 | 1.8 | 17.08x | 1.8 | 2.0 | 1.14x | 1.06 / 1.06 |
| column_take_i64 | 16M | 747.4 | 65.2 | 11.47x | 65.5 | 100.3 | 1.54x | 5.74 / 5.75 |
| column_take_i64 | 64M | 3122.5 | 297.0 | 10.51x | 298.1 | 439.8 | 1.48x | 28.25 / 28.40 |
| chunked_take_f64 | 1M | 51.3 | 6.1 | 8.42x | 6.2 | 2.2 | 0.36x | 1.43 / 1.41 |
| chunked_take_f64 | 16M | 1061.9 | 122.8 | 8.65x | 120.8 | 105.6 | 0.86x | 5.90 / 5.93 |
| chunked_take_f64 | 64M | 4386.9 | 512.4 | 8.56x | 513.6 | 473.7 | 0.92x | 28.97 / 28.88 |
| column_filter_i64 | 1M | 21.1 | 1.2 | 16.92x | 1.2 | 4.0 | 3.20x | 1.34 / 1.54 |
| column_filter_i64 | 16M | 343.3 | 20.2 | 16.97x | 20.2 | 70.9 | 3.51x | 4.94 / 4.93 |
| column_filter_i64 | 64M | 1362.4 | 80.1 | 17.00x | 80.6 | 281.8 | 3.52x | 18.70 / 19.00 |
| chunked_filter_bool | 1M | 21.7 | 1.5 | 14.01x | 1.6 | 4.5 | 2.89x | 1.03 / 1.05 |
| chunked_filter_bool | 16M | 355.9 | 25.9 | 13.72x | 26.0 | 72.2 | 2.78x | 5.01 / 4.89 |
| chunked_filter_bool | 64M | 1398.4 | 104.4 | 13.40x | 103.4 | 291.5 | 2.79x | 18.08 / 18.99 |
| chunked_combine_dictionary | 1M | 1.3 | 0.3 | 4.10x | 0.3 | 0.1 | 0.31x | 0.80 / 1.04 |
| chunked_combine_dictionary | 16M | 21.9 | 5.1 | 4.34x | 5.0 | 3.9 | 0.78x | 2.49 / 2.50 |
| chunked_combine_dictionary | 64M | 77.1 | 20.4 | 3.78x | 20.4 | 16.7 | 0.82x | 8.72 / 8.80 |
| table_take | 1M | 193.3 | 22.4 | 8.62x | 22.7 | 9.0 | 0.40x | 2.32 / 2.24 |
| table_take | 16M | 3797.4 | 426.5 | 8.90x | 427.5 | 343.6 | 0.81x | 29.68 / 29.64 |
| table_take | 64M | 16001.8 | 1847.0 | 8.66x | 1842.6 | 1587.1 | 0.86x | 146.47 / 146.20 |
| table_filter | 1M | 84.3 | 5.0 | 16.92x | 5.0 | 7.7 | 1.55x | 1.59 / 1.59 |
| table_filter | 16M | 1355.9 | 79.2 | 17.12x | 79.0 | 121.2 | 1.53x | 8.59 / 8.67 |
| table_filter | 64M | 5394.5 | 316.4 | 17.05x | 316.9 | 482.7 | 1.53x | 31.91 / 32.19 |
| table_combine | 1M | 8.9 | 1.3 | 6.79x | 1.3 | 0.4 | 0.34x | 0.90 / 0.89 |
| table_combine | 16M | 134.1 | 21.0 | 6.38x | 21.3 | 20.1 | 0.96x | 7.99 / 7.96 |
| table_combine | 64M | 481.6 | 84.8 | 5.68x | 84.5 | 83.9 | 0.99x | 30.26 / 30.38 |
| column_sort_i64 | 1M | 38.0 | 37.9 | 1.00x | 38.0 | 65.1 | 1.72x | 1.79 / 1.81 |
| column_sort_i64 | 16M | 606.3 | 610.3 | 0.99x | 609.2 | 1446.0 | 2.37x | 28.53 / 28.34 |
| column_sort_i64 | 64M | 2422.4 | 2462.9 | 0.98x | 2460.4 | 6846.3 | 2.78x | 116.11 / 116.85 |
| chunked_sort_f64_desc | 1M | 41.6 | 41.2 | 1.01x | 41.4 | 80.7 | 1.96x | 1.86 / 1.87 |
| chunked_sort_f64_desc | 16M | 658.2 | 661.9 | 0.99x | 664.1 | 1760.7 | 2.66x | 27.32 / 27.20 |
| chunked_sort_f64_desc | 64M | 2643.5 | 2655.6 | 1.00x | 2655.3 | 8937.8 | 3.37x | 111.40 / 111.45 |
| chunked_sort_dictionary | 1M | 25.4 | 24.6 | 1.03x | 24.7 | n/a | n/a | 1.48 / 2.26 |
| chunked_sort_dictionary | 16M | 393.1 | 395.6 | 0.99x | 389.1 | n/a | n/a | 8.95 / 8.94 |
| chunked_sort_dictionary | 64M | 1550.0 | 1555.6 | 1.00x | 1537.1 | n/a | n/a | 33.02 / 32.93 |
| table_sort_2key | 1M | 66.5 | 66.4 | 1.00x | 66.4 | 99.3 | 1.50x | 2.61 / 2.55 |
| table_sort_2key | 16M | 1251.8 | 1249.0 | 1.00x | 1258.5 | 3120.2 | 2.50x | 37.32 / 37.17 |
| table_sort_2key | 64M | 5564.8 | 5590.5 | 1.00x | 5602.5 | 15251.8 | 2.73x | 154.09 / 154.35 |
| chunked_invert_i64 | 1M | 15.3 | 15.3 | 1.00x | 15.3 | 2.9 | 0.19x | 0.80 / 0.93 |
| chunked_invert_i64 | 16M | 254.6 | 255.6 | 1.00x | 254.6 | 81.7 | 0.32x | 5.12 / 5.04 |
| chunked_invert_i64 | 64M | 1102.1 | 1099.2 | 1.00x | 1099.6 | 358.2 | 0.33x | 20.97 / 20.80 |
