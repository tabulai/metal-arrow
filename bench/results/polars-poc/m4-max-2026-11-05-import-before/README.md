# Polars selection proof of concept — Apple M4 Max

Median end-to-end wall time in milliseconds; lower is better. Inputs and selectors are prepared before timing. Each adapter call snapshots the foreign inputs, performs the operation, and returns a Polars result. GPU, native allocation caches, and Python are warm. There is no native input residency across calls. Result destruction is outside the timed interval.

Random take uses half as many indices as input rows (with replacement). Filter masks are roughly 50% true with 2% null; values are 5% null. The single Series is Int64; the DataFrame has Int64, Float64, Int32 and UInt32 columns. All routes receive the same inputs. Outputs are compared exactly before timing and forced GPU dispatch is checked.

| Rows | Input | Operation | Polars ms | Adapter CPU ms | Adapter Metal ms | Metal / Polars |
|---:|---|---|---:|---:|---:|---:|
| 1,048,576 | series (1 col) | take | 1.24 | 7.36 | 7.32 | 5.90× |
| 1,048,576 | series (1 col) | filter | 0.32 | 18.18 | 19.04 | 59.80× |
| 1,048,576 | dataframe (4 col) | take | 1.93 | 29.07 | 26.35 | 13.63× |
| 1,048,576 | dataframe (4 col) | filter | 0.48 | 39.28 | 38.38 | 79.57× |
| 4,194,304 | series (1 col) | take | 11.14 | 32.24 | 27.44 | 2.46× |
| 4,194,304 | series (1 col) | filter | 1.79 | 72.45 | 72.76 | 40.58× |
| 4,194,304 | dataframe (4 col) | take | 12.36 | 123.52 | 103.86 | 8.40× |
| 4,194,304 | dataframe (4 col) | filter | 2.13 | 161.60 | 150.32 | 70.60× |
| 16,777,216 | series (1 col) | take | 53.40 | 136.96 | 111.72 | 2.09× |
| 16,777,216 | series (1 col) | filter | 7.08 | 299.50 | 290.85 | 41.08× |
| 16,777,216 | dataframe (4 col) | take | 56.05 | 536.31 | 419.79 | 7.49× |
| 16,777,216 | dataframe (4 col) | filter | 8.29 | 653.55 | 607.13 | 73.25× |

7 measured calls per route after 2 warmups; measurement order is shuffled per repetition. The ratio is adapter time divided by Polars time; values above 1 mean the adapter is slower.

Polars 1.44.2, PyArrow 20.0.0, NumPy 2.5.2, Python 3.13.3, macOS 26.6.2; Polars thread pool 16; git b58fb6d45799 (working tree modified). The JSON record includes individual timings, native library and source hashes, and dispatch counts.
