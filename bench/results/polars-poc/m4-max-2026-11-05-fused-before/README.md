# Polars selection proof of concept — Apple M4 Max

Median end-to-end wall time in milliseconds; lower is better. Inputs and selectors are prepared before timing. Each adapter call snapshots the foreign inputs, performs the operation, and returns a Polars result. GPU, native allocation caches, and Python are warm. There is no native input residency across calls. Result destruction is outside the timed interval.

Random take uses half as many indices as input rows (with replacement). Filter masks are roughly 50% true with 2% null; values are 5% null. The single Series is Int64; the DataFrame has Int64, Float64, Int32 and UInt32 columns. All routes receive the same inputs. Outputs are compared exactly before timing and forced GPU dispatch is checked.

| Rows | Input | Operation | Polars ms | Adapter CPU ms | Adapter Metal ms | Metal / Polars |
|---:|---|---|---:|---:|---:|---:|
| 1,048,576 | series (1 col) | take | 1.38 | 1.46 | 1.08 | 0.78× |
| 1,048,576 | series (1 col) | filter | 0.27 | 1.29 | 1.46 | 5.34× |
| 1,048,576 | dataframe (4 col) | take | 1.86 | 5.40 | 2.62 | 1.41× |
| 1,048,576 | dataframe (4 col) | filter | 0.50 | 4.92 | 2.74 | 5.49× |
| 4,194,304 | series (1 col) | take | 10.82 | 8.14 | 3.40 | 0.31× |
| 4,194,304 | series (1 col) | filter | 1.82 | 4.99 | 2.95 | 1.62× |
| 4,194,304 | dataframe (4 col) | take | 12.49 | 25.94 | 8.22 | 0.66× |
| 4,194,304 | dataframe (4 col) | filter | 2.17 | 19.10 | 7.40 | 3.41× |
| 16,777,216 | series (1 col) | take | 54.09 | 39.70 | 14.48 | 0.27× |
| 16,777,216 | series (1 col) | filter | 7.44 | 20.31 | 9.37 | 1.26× |
| 16,777,216 | dataframe (4 col) | take | 55.98 | 142.53 | 27.87 | 0.50× |
| 16,777,216 | dataframe (4 col) | filter | 8.49 | 79.11 | 22.95 | 2.70× |

7 measured calls per route after 2 warmups; measurement order is shuffled per repetition. The ratio is adapter time divided by Polars time; values above 1 mean the adapter is slower.

Polars 1.44.2, PyArrow 20.0.0, NumPy 2.5.2, Python 3.13.3, macOS 26.6.2; Polars thread pool 16; git b58fb6d45799 (working tree modified). The JSON record includes individual timings, native library and source hashes, and dispatch counts.
