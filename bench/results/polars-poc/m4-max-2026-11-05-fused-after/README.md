# Polars selection proof of concept — Apple M4 Max

Median end-to-end wall time in milliseconds; lower is better. Inputs and selectors are prepared before timing. Each adapter call snapshots the foreign inputs, performs the operation, and returns a Polars result. GPU, native allocation caches, and Python are warm. There is no native input residency across calls. Result destruction is outside the timed interval.

Random take uses half as many indices as input rows (with replacement). Filter masks are roughly 50% true with 2% null; values are 5% null. The single Series is Int64; the DataFrame has Int64, Float64, Int32 and UInt32 columns. All routes receive the same inputs. Outputs are compared exactly before timing and forced GPU dispatch is checked.

| Rows | Input | Operation | Polars ms | Adapter CPU ms | Adapter Metal ms | Metal / Polars |
|---:|---|---|---:|---:|---:|---:|
| 1,048,576 | series (1 col) | take | 1.21 | 1.33 | 1.59 | 1.31× |
| 1,048,576 | series (1 col) | filter | 0.28 | 1.22 | 1.02 | 3.70× |
| 1,048,576 | dataframe (4 col) | take | 1.96 | 5.15 | 2.69 | 1.37× |
| 1,048,576 | dataframe (4 col) | filter | 0.46 | 4.89 | 2.21 | 4.83× |
| 4,194,304 | series (1 col) | take | 10.46 | 8.00 | 3.44 | 0.33× |
| 4,194,304 | series (1 col) | filter | 1.74 | 4.97 | 2.76 | 1.58× |
| 4,194,304 | dataframe (4 col) | take | 12.29 | 26.21 | 8.49 | 0.69× |
| 4,194,304 | dataframe (4 col) | filter | 2.24 | 19.59 | 4.59 | 2.05× |
| 16,777,216 | series (1 col) | take | 53.43 | 39.10 | 14.38 | 0.27× |
| 16,777,216 | series (1 col) | filter | 7.12 | 19.92 | 6.04 | 0.85× |
| 16,777,216 | dataframe (4 col) | take | 55.62 | 140.92 | 24.56 | 0.44× |
| 16,777,216 | dataframe (4 col) | filter | 8.16 | 77.43 | 18.40 | 2.26× |

7 measured calls per route after 2 warmups; measurement order is shuffled per repetition. The ratio is adapter time divided by Polars time; values above 1 mean the adapter is slower.

Polars 1.44.2, PyArrow 20.0.0, NumPy 2.5.2, Python 3.13.3, macOS 26.6.2; Polars thread pool 16; git b58fb6d45799 (working tree modified). The JSON record includes individual timings, native library and source hashes, and dispatch counts.
