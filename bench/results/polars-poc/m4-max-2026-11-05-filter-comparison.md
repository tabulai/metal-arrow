# Packed GPU filtering — Apple M4 Max

The [before](m4-max-2026-11-05-filter-before/README.md) and [after](m4-max-2026-11-05-filter-after/README.md) runs use identical seeded inputs, Python adapter, benchmark script and software versions. They ran sequentially on the same machine, not interleaved; normal run-to-run variation applies. Each reports the median of 7 calls after 2 warmups, with conversion, input snapshots and returning an eager Polars result included. Input generation and result destruction are outside the timed interval. Both GPU routes were forced and dispatch was verified.

Inputs have approximately 5% null values; the Boolean filter selects about half the rows and has about 2% nulls. Take uses random indices, with replacement, equal to half the input length. The DataFrame has four numeric columns; the Series is Int64.

| Rows | Input | Operation | Polars before ms | Metal before ms | Polars after ms | Metal after ms | Metal improvement | After / Polars |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1,048,576 | series (1 col) | take | 1.57 | 1.36 | 1.23 | 1.34 | 1.01× | 1.09× |
| 1,048,576 | series (1 col) | filter | 0.29 | 1.71 | 0.32 | 1.45 | 1.18× | 4.59× |
| 1,048,576 | dataframe (4 col) | take | 1.82 | 2.67 | 1.89 | 2.64 | 1.01× | 1.40× |
| 1,048,576 | dataframe (4 col) | filter | 0.49 | 3.05 | 0.48 | 2.63 | 1.16× | 5.51× |
| 4,194,304 | series (1 col) | take | 12.03 | 3.46 | 12.22 | 3.32 | 1.04× | 0.27× |
| 4,194,304 | series (1 col) | filter | 1.79 | 4.26 | 1.84 | 2.92 | 1.46× | 1.59× |
| 4,194,304 | dataframe (4 col) | take | 12.31 | 8.54 | 12.47 | 8.11 | 1.05× | 0.65× |
| 4,194,304 | dataframe (4 col) | filter | 2.25 | 8.14 | 2.27 | 7.10 | 1.15× | 3.13× |
| 16,777,216 | series (1 col) | take | 56.40 | 13.92 | 56.50 | 13.87 | 1.00× | 0.25× |
| 16,777,216 | series (1 col) | filter | 7.61 | 13.20 | 7.41 | 9.79 | 1.35× | 1.32× |
| 16,777,216 | dataframe (4 col) | take | 57.20 | 23.93 | 57.30 | 27.02 | 0.89× | 0.47× |
| 16,777,216 | dataframe (4 col) | filter | 8.33 | 18.35 | 8.17 | 17.04 | 1.08× | 2.09× |

Metal improvement is before/after; after/Polars values below 1 mean the optimized adapter was faster than Polars in that after run. Per-call samples, CPU-adapter timings, and source and library hashes are in the JSON files linked by the two reports.

The runs used Polars 1.44.2, PyArrow 20.0.0, NumPy 2.5.2, Python 3.13.3, macOS 26.6.2 and a 16-thread Polars pool. This is one synthetic workload family on one machine; it does not establish a general Polars speedup.
