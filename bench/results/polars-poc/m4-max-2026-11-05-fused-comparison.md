# Fused output-null counting — Apple M4 Max

The [before](m4-max-2026-11-05-fused-before/README.md) and [after](m4-max-2026-11-05-fused-after/README.md) runs use identical seeded inputs, Python adapter, benchmark script and software versions. They ran sequentially on the same machine, not interleaved; normal run-to-run variation applies. Each reports the median of 7 calls after 2 warmups, with conversion, input snapshots and returning an eager Polars result included. Input generation and result destruction are outside the timed interval. Both GPU routes were forced and dispatch was verified.

Inputs have approximately 5% null values; the Boolean filter selects about half the rows and has about 2% nulls. Take uses random indices, with replacement, equal to half the input length. The DataFrame has four numeric columns; the Series is Int64.

| Rows | Input | Operation | Polars before ms | Metal before ms | Polars after ms | Metal after ms | Metal improvement | After / Polars |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1,048,576 | series (1 col) | take | 1.38 | 1.08 | 1.21 | 1.59 | 0.68× | 1.31× |
| 1,048,576 | series (1 col) | filter | 0.27 | 1.46 | 0.28 | 1.02 | 1.43× | 3.70× |
| 1,048,576 | dataframe (4 col) | take | 1.86 | 2.62 | 1.96 | 2.69 | 0.97× | 1.37× |
| 1,048,576 | dataframe (4 col) | filter | 0.50 | 2.74 | 0.46 | 2.21 | 1.24× | 4.83× |
| 4,194,304 | series (1 col) | take | 10.82 | 3.40 | 10.46 | 3.44 | 0.99× | 0.33× |
| 4,194,304 | series (1 col) | filter | 1.82 | 2.95 | 1.74 | 2.76 | 1.07× | 1.58× |
| 4,194,304 | dataframe (4 col) | take | 12.49 | 8.22 | 12.29 | 8.49 | 0.97× | 0.69× |
| 4,194,304 | dataframe (4 col) | filter | 2.17 | 7.40 | 2.24 | 4.59 | 1.61× | 2.05× |
| 16,777,216 | series (1 col) | take | 54.09 | 14.48 | 53.43 | 14.38 | 1.01× | 0.27× |
| 16,777,216 | series (1 col) | filter | 7.44 | 9.37 | 7.12 | 6.04 | 1.55× | 0.85× |
| 16,777,216 | dataframe (4 col) | take | 55.98 | 27.87 | 55.62 | 24.56 | 1.13× | 0.44× |
| 16,777,216 | dataframe (4 col) | filter | 8.49 | 22.95 | 8.16 | 18.40 | 1.25× | 2.26× |

Metal improvement is before/after; after/Polars values below 1 mean the optimized adapter was faster than Polars in that after run. Per-call samples, CPU-adapter timings, and source and library hashes are in the JSON files linked by the two reports.

The runs used Polars 1.44.2, PyArrow 20.0.0, NumPy 2.5.2, Python 3.13.3, macOS 26.6.2 and a 16-thread Polars pool. This is one synthetic workload family on one machine; it does not establish a general Polars speedup.
