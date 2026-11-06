# Polars selection proof of concept — Apple M4 Max

Median end-to-end wall time in milliseconds; lower is better. Inputs and selectors are prepared before timing. Each adapter call snapshots the foreign inputs, performs the operation, and returns a Polars result. GPU, native allocation caches, and Python are warm. There is no native input residency across calls. Result destruction is outside the timed interval.

Random take uses half as many indices as input rows (with replacement). Filter masks are roughly 50% true with 2% null; values are 5% null. The single Series is Int64; the DataFrame has Int64, Float64, Int32 and UInt32 columns. All routes receive the same inputs. Outputs are compared exactly before timing and forced GPU dispatch is checked.

| Rows | Input | Operation | Polars ms | Adapter CPU ms | Adapter Metal ms | Metal / Polars |
|---:|---|---|---:|---:|---:|---:|
| 1,048,576 | series (1 col) | take | 1.54 | 1.51 | 1.40 | 0.91× |
| 1,048,576 | series (1 col) | filter | 0.29 | 1.38 | 1.75 | 6.14× |
| 1,048,576 | dataframe (4 col) | take | 1.87 | 5.16 | 2.58 | 1.38× |
| 1,048,576 | dataframe (4 col) | filter | 0.47 | 4.78 | 3.15 | 6.76× |
| 4,194,304 | series (1 col) | take | 10.75 | 8.14 | 3.48 | 0.32× |
| 4,194,304 | series (1 col) | filter | 1.84 | 5.06 | 4.38 | 2.38× |
| 4,194,304 | dataframe (4 col) | take | 11.86 | 27.41 | 8.29 | 0.70× |
| 4,194,304 | dataframe (4 col) | filter | 2.26 | 19.61 | 8.61 | 3.81× |
| 16,777,216 | series (1 col) | take | 53.11 | 39.26 | 14.27 | 0.27× |
| 16,777,216 | series (1 col) | filter | 6.94 | 20.20 | 14.65 | 2.11× |
| 16,777,216 | dataframe (4 col) | take | 55.84 | 141.60 | 25.77 | 0.46× |
| 16,777,216 | dataframe (4 col) | filter | 8.02 | 79.19 | 18.81 | 2.34× |

7 measured calls per route after 2 warmups; measurement order is shuffled per repetition. The ratio is adapter time divided by Polars time; values above 1 mean the adapter is slower.

Polars 1.44.2, PyArrow 20.0.0, NumPy 2.5.2, Python 3.13.3, macOS 26.6.2; Polars thread pool 16; git b58fb6d45799 (working tree modified). The JSON record includes individual timings, native library and source hashes, and dispatch counts.
