# Polars selection proof of concept — Apple M4 Max

Median end-to-end wall time in milliseconds; lower is better. Inputs and selectors are prepared before timing. Each adapter call snapshots the foreign inputs, performs the operation, and returns a Polars result. GPU, native allocation caches, and Python are warm. There is no native input residency across calls. Result destruction is outside the timed interval.

Random take uses half as many indices as input rows (with replacement). Filter masks are roughly 50% true with 2% null; values are 5% null. The single Series is Int64; the DataFrame has Int64, Float64, Int32 and UInt32 columns. All routes receive the same inputs. Outputs are compared exactly before timing and forced GPU dispatch is checked.

| Rows | Input | Operation | Polars ms | Adapter CPU ms | Adapter Metal ms | Metal / Polars |
|---:|---|---|---:|---:|---:|---:|
| 1,048,576 | series (1 col) | take | 1.34 | 7.09 | 6.60 | 4.91× |
| 1,048,576 | series (1 col) | filter | 0.29 | 16.03 | 17.12 | 58.14× |
| 1,048,576 | dataframe (4 col) | take | 2.07 | 28.85 | 25.39 | 12.26× |
| 1,048,576 | dataframe (4 col) | filter | 0.50 | 37.85 | 36.73 | 73.71× |
| 4,194,304 | series (1 col) | take | 10.96 | 31.88 | 27.30 | 2.49× |
| 4,194,304 | series (1 col) | filter | 1.82 | 73.88 | 67.53 | 37.09× |
| 4,194,304 | dataframe (4 col) | take | 12.39 | 118.25 | 106.22 | 8.57× |
| 4,194,304 | dataframe (4 col) | filter | 2.16 | 145.67 | 147.43 | 68.37× |
| 16,777,216 | series (1 col) | take | 53.69 | 138.16 | 104.99 | 1.96× |
| 16,777,216 | series (1 col) | filter | 7.20 | 278.61 | 278.46 | 38.68× |
| 16,777,216 | dataframe (4 col) | take | 56.33 | 514.34 | 408.21 | 7.25× |
| 16,777,216 | dataframe (4 col) | filter | 8.11 | 607.96 | 553.61 | 68.22× |

7 measured calls per route after 2 warmups; measurement order is shuffled per repetition. The ratio is adapter time divided by Polars time; values above 1 mean the adapter is slower.

Polars 1.44.2, PyArrow 20.0.0, NumPy 2.5.2, Python 3.13.3, macOS 26.6.2; Polars thread pool 16; git b58fb6d45799 (working tree modified). The JSON record includes individual timings, native library and source hashes, and dispatch counts.
