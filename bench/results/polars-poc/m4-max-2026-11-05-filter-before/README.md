# Polars selection proof of concept — Apple M4 Max

Median end-to-end wall time in milliseconds; lower is better. Inputs and selectors are prepared before timing. Each adapter call snapshots the foreign inputs, performs the operation, and returns a Polars result. GPU, native allocation caches, and Python are warm. There is no native input residency across calls. Result destruction is outside the timed interval.

Random take uses half as many indices as input rows (with replacement). Filter masks are roughly 50% true with 2% null; values are 5% null. The single Series is Int64; the DataFrame has Int64, Float64, Int32 and UInt32 columns. All routes receive the same inputs. Outputs are compared exactly before timing and forced GPU dispatch is checked.

| Rows | Input | Operation | Polars ms | Adapter CPU ms | Adapter Metal ms | Metal / Polars |
|---:|---|---|---:|---:|---:|---:|
| 1,048,576 | series (1 col) | take | 1.57 | 1.50 | 1.36 | 0.87× |
| 1,048,576 | series (1 col) | filter | 0.29 | 1.38 | 1.71 | 5.87× |
| 1,048,576 | dataframe (4 col) | take | 1.82 | 5.65 | 2.67 | 1.47× |
| 1,048,576 | dataframe (4 col) | filter | 0.49 | 5.08 | 3.05 | 6.26× |
| 4,194,304 | series (1 col) | take | 12.03 | 8.45 | 3.46 | 0.29× |
| 4,194,304 | series (1 col) | filter | 1.79 | 5.14 | 4.26 | 2.38× |
| 4,194,304 | dataframe (4 col) | take | 12.31 | 27.69 | 8.54 | 0.69× |
| 4,194,304 | dataframe (4 col) | filter | 2.25 | 20.15 | 8.14 | 3.61× |
| 16,777,216 | series (1 col) | take | 56.40 | 41.21 | 13.92 | 0.25× |
| 16,777,216 | series (1 col) | filter | 7.61 | 21.46 | 13.20 | 1.74× |
| 16,777,216 | dataframe (4 col) | take | 57.20 | 148.05 | 23.93 | 0.42× |
| 16,777,216 | dataframe (4 col) | filter | 8.33 | 82.67 | 18.35 | 2.20× |

7 measured calls per route after 2 warmups; measurement order is shuffled per repetition. The ratio is adapter time divided by Polars time; values above 1 mean the adapter is slower.

Polars 1.44.2, PyArrow 20.0.0, NumPy 2.5.2, Python 3.13.3, macOS 26.6.2; Polars thread pool 16; git b58fb6d45799 (working tree modified). The JSON record includes individual timings, native library and source hashes, and dispatch counts.
