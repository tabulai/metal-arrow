# Polars selection proof of concept — Apple M4 Max

Median end-to-end wall time in milliseconds; lower is better. Inputs and selectors are prepared before timing. Each adapter call snapshots the foreign inputs, performs the operation, and returns a Polars result. GPU, native allocation caches, and Python are warm. There is no native input residency across calls. Result destruction is outside the timed interval.

Random take uses half as many indices as input rows (with replacement). Filter masks are roughly 50% true with 2% null; values are 5% null. The single Series is Int64; the DataFrame has Int64, Float64, Int32 and UInt32 columns. All routes receive the same inputs. Outputs are compared exactly before timing and forced GPU dispatch is checked.

| Rows | Input | Operation | Polars ms | Adapter CPU ms | Adapter Metal ms | Metal / Polars |
|---:|---|---|---:|---:|---:|---:|
| 1,048,576 | series (1 col) | take | 1.25 | 1.31 | 1.25 | 1.00× |
| 1,048,576 | series (1 col) | filter | 0.28 | 1.23 | 0.98 | 3.53× |
| 1,048,576 | dataframe (4 col) | take | 1.79 | 5.06 | 2.66 | 1.49× |
| 1,048,576 | dataframe (4 col) | filter | 0.46 | 4.86 | 2.23 | 4.85× |
| 4,194,304 | series (1 col) | take | 10.88 | 8.34 | 3.25 | 0.30× |
| 4,194,304 | series (1 col) | filter | 1.78 | 5.01 | 2.31 | 1.30× |
| 4,194,304 | dataframe (4 col) | take | 12.43 | 26.43 | 8.44 | 0.68× |
| 4,194,304 | dataframe (4 col) | filter | 2.12 | 19.04 | 5.90 | 2.78× |
| 16,777,216 | series (1 col) | take | 53.46 | 39.38 | 14.22 | 0.27× |
| 16,777,216 | series (1 col) | filter | 7.14 | 20.14 | 6.55 | 0.92× |
| 16,777,216 | dataframe (4 col) | take | 56.04 | 144.02 | 23.99 | 0.43× |
| 16,777,216 | dataframe (4 col) | filter | 8.34 | 78.94 | 19.51 | 2.34× |

7 measured calls per route after 2 warmups; measurement order is shuffled per repetition. The ratio is adapter time divided by Polars time; values above 1 mean the adapter is slower.

Polars 1.44.2, PyArrow 20.0.0, NumPy 2.5.2, Python 3.13.3, macOS 26.6.2; Polars thread pool 16; git b58fb6d45799 (working tree modified). The JSON record includes individual timings, native library and source hashes, and dispatch counts.
