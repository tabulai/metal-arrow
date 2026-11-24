# Host routes for cum_sum, where and rank on Apple M4 Max

Times are milliseconds from a Polars Series or DataFrame to a Polars result. Before is the faster of the routes in use before the host routes (ADR 0022), named in parentheses. Gain is before over after. The last column is the baseline library over after.

## Back to back

`cum_sum` of a UInt64 column:

| Rows | Polars | Before | After | Gain | Over Polars |
|---:|---:|---:|---:|---:|---:|
| 262,144 | 0.645 | 0.336 (CPU) | 0.129 | 2.4× | 5.0× |
| 1,048,576 | 2.89 | 0.561 (CPU) | 0.221 | 2.1× | 13.1× |
| 4,194,304 | 11.8 | 1.52 (CPU) | 0.650 | 2.3× | 17.2× |
| 16,777,216 | 46.6 | 5.72 (CPU) | 1.60 | 3.6× | 28.2× |
| 67,108,864 | 183 | 21.0 (GPU) | 5.20 | 4.0× | 34.8× |

Where on Int64 columns, 1,048,576 rows, 524,478 matching (50%):

| Operation | NumPy | Polars | Before | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `count_where` | 0.104 | 0.089 | 0.227 (CPU) | 0.071 | 3.1× | 1.3× |
| `filter_where`, one column | 3.76 | 0.282 | 0.859 (CPU) | 0.189 | 4.2× | 1.5× |
| `filter_where`, four columns | 14.4 | 0.456 | 1.62 (GPU) | 0.366 | 4.3× | 1.2× |
| `if_else` select | 0.388 | 0.775 | 1.10 (CPU) | 0.214 | 4.9× | 3.6× |

Where on Int64 columns, 4,194,304 rows, 2,096,799 matching (50%):

| Operation | NumPy | Polars | Before | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `count_where` | 0.466 | 0.387 | 0.516 (CPU) | 0.220 | 2.3× | 1.7× |
| `filter_where`, one column | 15.4 | 2.00 | 2.07 (GPU) | 0.669 | 2.9× | 2.8× |
| `filter_where`, four columns | 58.9 | 2.32 | 3.48 (GPU) | 1.48 | 2.0× | 1.5× |
| `if_else` select | 1.69 | 2.73 | 2.78 (GPU) | 0.640 | 4.0× | 4.2× |

Where on Int64 columns, 16,777,216 rows, 8,388,040 matching (50%):

| Operation | NumPy | Polars | Before | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `count_where` | 2.07 | 1.61 | 1.95 (CPU) | 0.622 | 3.0× | 2.6× |
| `filter_where`, one column | 60.2 | 7.58 | 3.88 (GPU) | 1.51 | 1.9× | 5.0× |
| `filter_where`, four columns | 238 | 8.92 | 8.20 (GPU) | 4.10 | 1.7× | 2.1× |
| `if_else` select | 6.87 | 11.1 | 8.04 (GPU) | 2.07 | 3.2× | 5.2× |

Where on Int64 columns, 16,777,216 rows, 168,903 matching (1%):

| Operation | NumPy | Polars | Before | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `count_where` | 2.12 | 1.67 | 1.90 (CPU) | 0.610 | 3.1× | 2.7× |
| `filter_where`, one column | 8.10 | 2.93 | 3.86 (GPU) | 0.967 | 3.3× | 3.0× |
| `filter_where`, four columns | 31.4 | 3.38 | 7.88 (GPU) | 1.32 | 5.2× | 2.5× |
| `if_else` select | 16.8 | 11.2 | 7.72 (CPU) | 1.96 | 3.7× | 5.7× |

Where on Int64 columns, 16,777,216 rows, 16,609,339 matching (99%):

| Operation | NumPy | Polars | Before | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `count_where` | 2.11 | 1.62 | 1.91 (CPU) | 0.615 | 2.7× | 2.6× |
| `filter_where`, one column | 10.7 | 10.5 | 3.58 (GPU) | 1.89 | 1.7× | 5.4× |
| `filter_where`, four columns | 36.6 | 12.8 | 8.92 (GPU) | 5.37 | 1.4× | 2.4× |
| `if_else` select | 16.7 | 11.2 | 6.66 (CPU) | 1.91 | 3.4× | 5.7× |

`rank` of 1,048,576 UInt64 distinct 64-bit keys:

| Method | Polars | Before | GPU sort | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `average` | 9.30 | 4.74 (GPU) | 1.82 | 1.17 | 3.9× | 7.8× |
| `min` | 9.29 | 4.20 (GPU) | 1.50 | 1.11 | 3.8× | 7.9× |
| `max` | 8.86 | 3.76 (GPU) | 2.62 | 0.980 | 3.8× | 9.0× |
| `dense` | 8.97 | 3.59 (GPU) | 1.66 | 0.970 | 3.7× | 9.1× |
| `ordinal` | 6.98 | 2.92 (GPU) | 2.36 | 1.10 | 1.8× | 6.1× |

`rank` of 4,194,304 UInt64 distinct 64-bit keys:

| Method | Polars | Before | GPU sort | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `average` | 47.6 | 13.3 (GPU) | 3.81 | 3.02 | 4.3× | 15.2× |
| `min` | 42.7 | 11.8 (GPU) | 3.42 | 2.79 | 4.1× | 14.9× |
| `max` | 44.3 | 10.8 (GPU) | 3.17 | 2.88 | 3.7× | 14.2× |
| `dense` | 42.4 | 10.4 (GPU) | 3.62 | 2.83 | 3.7× | 15.0× |
| `ordinal` | 28.9 | 6.62 (GPU) | 3.30 | 2.84 | 2.3× | 9.9× |

`rank` of 16,777,216 UInt64 distinct 64-bit keys:

| Method | Polars | Before | GPU sort | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `average` | 241 | 50.5 (GPU) | 19.8 | 11.1 | 4.5× | 21.6× |
| `min` | 224 | 45.4 (GPU) | 15.6 | 10.6 | 4.3× | 20.5× |
| `max` | 227 | 42.1 (GPU) | 18.5 | 11.0 | 3.8× | 19.4× |
| `dense` | 226 | 40.7 (GPU) | 15.9 | 11.3 | 3.6× | 19.2× |
| `ordinal` | 153 | 26.6 (GPU) | 15.7 | 11.4 | 2.3× | 12.8× |

`rank` of 1,048,576 UInt64 keys with 1,000 distinct values:

| Method | Polars | Before | GPU sort | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `average` | 9.31 | 3.81 (GPU) | 2.18 | 0.718 | 5.2× | 12.7× |
| `min` | 9.20 | 3.89 (GPU) | 2.13 | 0.704 | 5.3× | 12.6× |
| `max` | 9.14 | 3.12 (GPU) | 2.68 | 0.708 | 4.0× | 12.8× |
| `dense` | 9.25 | 3.14 (GPU) | 1.91 | 0.717 | 4.1× | 12.4× |
| `ordinal` | 6.73 | 2.85 (GPU) | 2.12 | 0.821 | 2.3× | 8.1× |

`rank` of 4,194,304 UInt64 keys with 1,000 distinct values:

| Method | Polars | Before | GPU sort | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `average` | 46.7 | 7.46 (GPU) | 3.52 | 1.56 | 4.7× | 29.7× |
| `min` | 43.8 | 7.32 (GPU) | 3.70 | 1.43 | 5.0× | 28.5× |
| `max` | 42.5 | 6.48 (GPU) | 3.16 | 1.43 | 4.5× | 29.5× |
| `dense` | 42.2 | 6.14 (GPU) | 3.48 | 1.45 | 4.1× | 28.1× |
| `ordinal` | 29.2 | 3.33 (GPU) | 2.94 | 1.44 | 2.2× | 19.8× |

`rank` of 16,777,216 UInt64 keys with 1,000 distinct values:

| Method | Polars | Before | GPU sort | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `average` | 243 | 24.1 (GPU) | 13.6 | 4.64 | 5.2× | 49.7× |
| `min` | 222 | 24.0 (GPU) | 13.1 | 4.34 | 5.5× | 50.2× |
| `max` | 225 | 21.9 (GPU) | 14.1 | 4.43 | 4.9× | 48.8× |
| `dense` | 223 | 21.0 (GPU) | 12.3 | 4.37 | 4.8× | 49.4× |
| `ordinal` | 148 | 13.5 (GPU) | 10.5 | 4.59 | 2.9× | 32.0× |

## After main-thread work

`cum_sum` of a UInt64 column:

| Rows | Polars | Before | After | Gain | Over Polars |
|---:|---:|---:|---:|---:|---:|
| 262,144 | 0.855 | 0.416 (CPU) | 0.279 | 1.5× | 2.6× |
| 1,048,576 | 2.98 | 0.916 (CPU) | 0.344 | 1.8× | 8.5× |
| 4,194,304 | 11.4 | 1.68 (CPU) | 0.714 | 2.3× | 15.8× |
| 16,777,216 | 46.2 | 5.84 (CPU) | 1.94 | 3.0× | 23.8× |
| 67,108,864 | 185 | 23.2 (GPU) | 6.04 | 3.8× | 29.8× |

Where on Int64 columns, 1,048,576 rows, 524,478 matching (50%):

| Operation | NumPy | Polars | Before | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `count_where` | 0.161 | 0.165 | 0.413 (CPU) | 0.221 | 1.7× | 0.75× |
| `filter_where`, one column | 3.87 | 0.366 | 1.07 (CPU) | 0.408 | 2.6× | 0.87× |
| `filter_where`, four columns | 15.0 | 0.691 | 2.09 (CPU) | 0.624 | 3.3× | 1.0× |
| `if_else` select | 0.470 | 0.924 | 1.44 (CPU) | 0.466 | 3.1× | 2.0× |

Where on Int64 columns, 4,194,304 rows, 2,096,799 matching (50%):

| Operation | NumPy | Polars | Before | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `count_where` | 0.564 | 0.467 | 0.697 (CPU) | 0.299 | 2.3× | 1.6× |
| `filter_where`, one column | 15.6 | 2.09 | 2.54 (GPU) | 0.788 | 3.2× | 2.6× |
| `filter_where`, four columns | 61.0 | 2.54 | 4.22 (GPU) | 1.44 | 2.8× | 1.8× |
| `if_else` select | 1.87 | 3.00 | 3.63 (CPU) | 0.835 | 4.2× | 3.4× |

Where on Int64 columns, 16,777,216 rows, 8,388,040 matching (50%):

| Operation | NumPy | Polars | Before | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `count_where` | 2.16 | 1.78 | 2.46 (CPU) | 0.832 | 2.9× | 2.1× |
| `filter_where`, one column | 60.4 | 7.71 | 6.57 (GPU) | 1.97 | 3.3× | 3.9× |
| `filter_where`, four columns | 235 | 8.99 | 11.6 (GPU) | 4.62 | 2.3× | 1.9× |
| `if_else` select | 6.88 | 11.2 | 12.3 (CPU) | 2.36 | 4.7× | 4.7× |

Where on Int64 columns, 16,777,216 rows, 168,903 matching (1%):

| Operation | NumPy | Polars | Before | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `count_where` | 2.60 | 1.79 | 2.21 (CPU) | 0.738 | 2.8× | 2.4× |
| `filter_where`, one column | 9.24 | 3.37 | 4.25 (CPU) | 1.05 | 3.9× | 3.0× |
| `filter_where`, four columns | 31.4 | 3.57 | 8.82 (CPU) | 1.51 | 5.7× | 2.3× |
| `if_else` select | 17.8 | 11.0 | 8.60 (CPU) | 2.30 | 3.6× | 4.6× |

Where on Int64 columns, 16,777,216 rows, 16,609,339 matching (99%):

| Operation | NumPy | Polars | Before | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `count_where` | 2.21 | 1.74 | 2.12 (CPU) | 0.714 | 2.8× | 2.4× |
| `filter_where`, one column | 10.5 | 10.7 | 6.52 (GPU) | 2.07 | 3.0× | 5.0× |
| `filter_where`, four columns | 36.5 | 12.9 | 10.6 (GPU) | 6.20 | 1.7× | 2.1× |
| `if_else` select | 17.3 | 11.2 | 7.50 (CPU) | 2.24 | 3.3× | 4.8× |

`rank` of 1,048,576 UInt64 distinct 64-bit keys:

| Method | Polars | Before | GPU sort | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `average` | 9.49 | 12.0 (GPU) | 4.24 | 1.29 | 9.0× | 7.2× |
| `min` | 9.43 | 10.9 (GPU) | 3.85 | 1.43 | 7.6× | 6.3× |
| `max` | 9.46 | 10.0 (GPU) | 4.05 | 1.18 | 6.9× | 7.6× |
| `dense` | 9.31 | 9.26 (GPU) | 4.00 | 1.44 | 6.1× | 6.3× |
| `ordinal` | 7.31 | 5.71 (GPU) | 4.01 | 1.44 | 3.8× | 4.9× |

`rank` of 4,194,304 UInt64 distinct 64-bit keys:

| Method | Polars | Before | GPU sort | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `average` | 50.1 | 27.8 (GPU) | 9.45 | 3.01 | 8.8× | 15.8× |
| `min` | 42.3 | 26.8 (GPU) | 9.27 | 3.00 | 7.4× | 14.1× |
| `max` | 43.9 | 22.9 (GPU) | 9.05 | 3.07 | 6.7× | 13.5× |
| `dense` | 42.0 | 22.3 (GPU) | 9.07 | 2.95 | 6.3× | 14.2× |
| `ordinal` | 32.0 | 15.3 (GPU) | 9.03 | 2.94 | 4.7× | 10.3× |

`rank` of 16,777,216 UInt64 distinct 64-bit keys:

| Method | Polars | Before | GPU sort | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `average` | 240 | 57.1 (GPU) | 31.2 | 11.2 | 4.7× | 20.6× |
| `min` | 227 | 53.9 (GPU) | 26.4 | 11.0 | 4.5× | 20.0× |
| `max` | 223 | 48.8 (GPU) | 27.2 | 11.2 | 4.1× | 19.8× |
| `dense` | 223 | 43.7 (GPU) | 28.4 | 10.9 | 4.0× | 19.8× |
| `ordinal` | 152 | 30.9 (GPU) | 28.4 | 10.8 | 2.6× | 13.1× |

`rank` of 1,048,576 UInt64 keys with 1,000 distinct values:

| Method | Polars | Before | GPU sort | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `average` | 9.58 | 8.27 (GPU) | 3.91 | 0.903 | 9.0× | 10.3× |
| `min` | 9.47 | 7.49 (GPU) | 3.91 | 0.886 | 8.1× | 10.2× |
| `max` | 9.58 | 7.31 (GPU) | 3.85 | 0.898 | 7.1× | 10.4× |
| `dense` | 9.46 | 7.03 (GPU) | 3.73 | 0.915 | 7.4× | 10.0× |
| `ordinal` | 7.03 | 3.93 (GPU) | 3.15 | 0.928 | 3.8× | 7.3× |

`rank` of 4,194,304 UInt64 keys with 1,000 distinct values:

| Method | Polars | Before | GPU sort | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `average` | 48.1 | 17.9 (GPU) | 7.86 | 1.82 | 9.9× | 26.5× |
| `min` | 42.8 | 18.0 (GPU) | 8.19 | 1.65 | 10.5× | 25.1× |
| `max` | 41.4 | 15.3 (GPU) | 7.98 | 1.72 | 8.6× | 24.1× |
| `dense` | 42.8 | 15.9 (GPU) | 7.52 | 1.63 | 8.3× | 24.8× |
| `ordinal` | 29.8 | 8.74 (GPU) | 6.39 | 1.69 | 4.8× | 17.0× |

`rank` of 16,777,216 UInt64 keys with 1,000 distinct values:

| Method | Polars | Before | GPU sort | After | Gain | Over Polars |
|---|---:|---:|---:|---:|---:|---:|
| `average` | 235 | 39.6 (GPU) | 24.3 | 4.71 | 7.8× | 49.9× |
| `min` | 219 | 38.6 (GPU) | 25.1 | 4.54 | 8.5× | 47.3× |
| `max` | 227 | 37.6 (GPU) | 24.1 | 4.61 | 7.6× | 47.4× |
| `dense` | 232 | 36.2 (GPU) | 25.9 | 4.82 | 6.9× | 45.2× |
| `ordinal` | 143 | 25.0 (GPU) | 20.9 | 5.27 | 3.8× | 26.6× |

## Method

Before, `cum_sum` went through `primitives.exclusive_scan_u64`, which copies the column into a native buffer, scans it and copies the sums out. The where operations snapshotted every column they read; their GPU route still does, and their earlier CPU route is timed with the host routes switched off. There was no rank: its before route composes one from the raw GPU primitives through the C ABI, with a threaded host pass for the result type.

The host routes read the Polars buffers in place during one native call and return native buffers that Polars takes without a copy. `cum_sum`, `count_where`, `filter_where` and the select run on the CPU. So does `rank`: it counts keys that span at most 65,536 values and sorts other keys in buckets that fit a core's cache. GPU sort is the same call with `execution="gpu"`, which sorts with the library's radix sort on the GPU instead.

Every result is compared exactly with Polars' or NumPy's before timing. A case runs 3 passes with its routes in a new order each time. In a pass a route makes 3 untimed calls and 12 timed ones back to back, then 3 untimed calls and 5 timed ones that each follow 200 ms of main-thread work, which lets the GPU go idle. A time is the slowest pass's median. A gain is the smallest of the passes' gains, each from the two routes' medians in the same pass.

Polars 1.44.2 with 16 threads, NumPy 2.5.2, PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2. The JSON has every sample, the seed, and the source and library hashes.
