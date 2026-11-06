# Polars selection proof of concept — Apple M4 Max

Median end-to-end wall time in milliseconds; lower is better. Inputs and selectors are prepared before timing. Each adapter call snapshots the foreign inputs, performs the operation, and returns a Polars result. GPU, native allocation caches, and Python are warm. There is no native input residency across calls. Result destruction is outside the timed interval.

Random take uses half as many indices as input rows (with replacement). Filter masks are roughly 50% true with 2% null; values are 5% null. The single Series is Int64; the DataFrame has Int64, Float64, Int32 and UInt32 columns. All routes receive the same inputs. Outputs are compared exactly before timing and forced GPU dispatch is checked.

| Rows | Input | Operation | Polars ms | Adapter CPU ms | Adapter Metal ms | Metal / Polars |
|---:|---|---|---:|---:|---:|---:|
| 1,048,576 | series (1 col) | take | 1.23 | 1.38 | 1.34 | 1.09× |
| 1,048,576 | series (1 col) | filter | 0.32 | 1.47 | 1.45 | 4.59× |
| 1,048,576 | dataframe (4 col) | take | 1.89 | 5.38 | 2.64 | 1.40× |
| 1,048,576 | dataframe (4 col) | filter | 0.48 | 5.36 | 2.63 | 5.51× |
| 4,194,304 | series (1 col) | take | 12.22 | 9.18 | 3.32 | 0.27× |
| 4,194,304 | series (1 col) | filter | 1.84 | 5.42 | 2.92 | 1.59× |
| 4,194,304 | dataframe (4 col) | take | 12.47 | 28.09 | 8.11 | 0.65× |
| 4,194,304 | dataframe (4 col) | filter | 2.27 | 21.00 | 7.10 | 3.13× |
| 16,777,216 | series (1 col) | take | 56.50 | 41.92 | 13.87 | 0.25× |
| 16,777,216 | series (1 col) | filter | 7.41 | 21.24 | 9.79 | 1.32× |
| 16,777,216 | dataframe (4 col) | take | 57.30 | 149.62 | 27.02 | 0.47× |
| 16,777,216 | dataframe (4 col) | filter | 8.17 | 83.08 | 17.04 | 2.09× |

7 measured calls per route after 2 warmups; measurement order is shuffled per repetition. The ratio is adapter time divided by Polars time; values above 1 mean the adapter is slower.

Polars 1.44.2, PyArrow 20.0.0, NumPy 2.5.2, Python 3.13.3, macOS 26.6.2; Polars thread pool 16; git b58fb6d45799 (working tree modified). The JSON record includes individual timings, native library and source hashes, and dispatch counts.
