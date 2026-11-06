# Polars selection proof of concept — Apple M4 Max

Median end-to-end wall time in milliseconds; lower is better. Inputs and selectors are prepared before timing. Each adapter call snapshots the foreign inputs, performs the operation, and returns a Polars result. GPU, native allocation caches, and Python are warm. There is no native input residency across calls. Result destruction is outside the timed interval.

Random take uses half as many indices as input rows (with replacement). Filter masks are roughly 50% true with 2% null; values are 5% null. The single Series is Int64; the DataFrame has Int64, Float64, Int32 and UInt32 columns. All routes receive the same inputs. Outputs are compared exactly before timing and forced GPU dispatch is checked.

| Rows | Input | Operation | Polars ms | Adapter CPU ms | Adapter Metal ms | Metal / Polars |
|---:|---|---|---:|---:|---:|---:|
| 1,048,576 | series (1 col) | take | 1.23 | 1.34 | 1.32 | 1.07× |
| 1,048,576 | series (1 col) | filter | 0.27 | 1.24 | 1.11 | 4.16× |
| 1,048,576 | dataframe (4 col) | take | 1.93 | 5.03 | 2.64 | 1.37× |
| 1,048,576 | dataframe (4 col) | filter | 0.48 | 4.76 | 2.15 | 4.45× |
| 4,194,304 | series (1 col) | take | 11.26 | 8.04 | 3.17 | 0.28× |
| 4,194,304 | series (1 col) | filter | 1.74 | 4.93 | 2.70 | 1.55× |
| 4,194,304 | dataframe (4 col) | take | 12.22 | 25.93 | 8.19 | 0.67× |
| 4,194,304 | dataframe (4 col) | filter | 2.22 | 19.44 | 5.81 | 2.62× |
| 16,777,216 | series (1 col) | take | 53.79 | 39.26 | 13.89 | 0.26× |
| 16,777,216 | series (1 col) | filter | 7.04 | 19.96 | 7.85 | 1.11× |
| 16,777,216 | dataframe (4 col) | take | 55.79 | 140.58 | 22.93 | 0.41× |
| 16,777,216 | dataframe (4 col) | filter | 8.30 | 79.06 | 18.07 | 2.18× |

7 measured calls per route after 2 warmups; measurement order is shuffled per repetition. The ratio is adapter time divided by Polars time; values above 1 mean the adapter is slower.

Polars 1.44.2, PyArrow 20.0.0, NumPy 2.5.2, Python 3.13.3, macOS 26.6.2; Polars thread pool 16; git b58fb6d45799 (working tree modified). The JSON record includes individual timings, native library and source hashes, and dispatch counts.
