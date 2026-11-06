# Polars selection proof of concept — Apple M4 Max

Median end-to-end wall time in milliseconds; lower is better. Inputs and selectors are prepared before timing. Each adapter call snapshots the foreign inputs, performs the operation, and returns a Polars result. GPU, native allocation caches, and Python are warm. There is no native input residency across calls. Result destruction is outside the timed interval.

Random take uses half as many indices as input rows (with replacement). Filter masks are roughly 50% true with 2% null; values are 5% null. The single Series is Int64; the DataFrame has Int64, Float64, Int32 and UInt32 columns. All routes receive the same inputs. Outputs are compared exactly before timing and forced GPU dispatch is checked.

| Rows | Input | Operation | Polars ms | Adapter CPU ms | Adapter Metal ms | Metal / Polars |
|---:|---|---|---:|---:|---:|---:|
| 1,048,576 | series (1 col) | take | 1.17 | 1.32 | 1.25 | 1.07× |
| 1,048,576 | series (1 col) | filter | 0.28 | 1.25 | 0.97 | 3.46× |
| 1,048,576 | dataframe (4 col) | take | 1.86 | 5.08 | 2.75 | 1.48× |
| 1,048,576 | dataframe (4 col) | filter | 0.44 | 4.82 | 1.57 | 3.58× |
| 4,194,304 | series (1 col) | take | 10.69 | 8.03 | 3.15 | 0.29× |
| 4,194,304 | series (1 col) | filter | 1.76 | 4.93 | 2.17 | 1.23× |
| 4,194,304 | dataframe (4 col) | take | 12.38 | 27.20 | 8.37 | 0.68× |
| 4,194,304 | dataframe (4 col) | filter | 2.11 | 19.76 | 3.69 | 1.75× |
| 16,777,216 | series (1 col) | take | 53.31 | 39.28 | 13.76 | 0.26× |
| 16,777,216 | series (1 col) | filter | 7.08 | 20.04 | 6.73 | 0.95× |
| 16,777,216 | dataframe (4 col) | take | 55.73 | 140.34 | 27.81 | 0.50× |
| 16,777,216 | dataframe (4 col) | filter | 8.25 | 78.91 | 11.26 | 1.37× |

7 measured calls per route after 2 warmups; measurement order is shuffled per repetition. The ratio is adapter time divided by Polars time; values above 1 mean the adapter is slower.

Polars 1.44.2, PyArrow 20.0.0, NumPy 2.5.2, Python 3.13.3, macOS 26.6.2; Polars thread pool 16; git b58fb6d45799 (working tree modified). The JSON record includes individual timings, native library and source hashes, and dispatch counts.
