# Direct filter scatter — Apple M4 Max

The [before](m4-max-2026-11-05-scatter-before/README.md) and [after](m4-max-2026-11-05-scatter-after/README.md) runs use identical seeded inputs, Python adapter, benchmark script and software versions. They ran sequentially on the same machine, not interleaved; normal run-to-run variation applies. Each reports the median of 7 calls after 2 warmups, with conversion, input snapshots and returning an eager Polars result included. Input generation and result destruction are outside the timed interval. Both GPU routes were forced and dispatch was verified.

Inputs have approximately 5% null values; the Boolean filter selects about half the rows and has about 2% nulls. Take uses random indices, with replacement, equal to half the input length. The DataFrame has four numeric columns; the Series is Int64.

| Rows | Input | Operation | Polars before ms | Metal before ms | Polars after ms | Metal after ms | Metal improvement | After / Polars |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1,048,576 | series (1 col) | take | 1.23 | 1.32 | 1.25 | 1.25 | 1.06× | 1.00× |
| 1,048,576 | series (1 col) | filter | 0.27 | 1.11 | 0.28 | 0.98 | 1.13× | 3.53× |
| 1,048,576 | dataframe (4 col) | take | 1.93 | 2.64 | 1.79 | 2.66 | 0.99× | 1.49× |
| 1,048,576 | dataframe (4 col) | filter | 0.48 | 2.15 | 0.46 | 2.23 | 0.96× | 4.85× |
| 4,194,304 | series (1 col) | take | 11.26 | 3.17 | 10.88 | 3.25 | 0.98× | 0.30× |
| 4,194,304 | series (1 col) | filter | 1.74 | 2.70 | 1.78 | 2.31 | 1.17× | 1.30× |
| 4,194,304 | dataframe (4 col) | take | 12.22 | 8.19 | 12.43 | 8.44 | 0.97× | 0.68× |
| 4,194,304 | dataframe (4 col) | filter | 2.22 | 5.81 | 2.12 | 5.90 | 0.99× | 2.78× |
| 16,777,216 | series (1 col) | take | 53.79 | 13.89 | 53.46 | 14.22 | 0.98× | 0.27× |
| 16,777,216 | series (1 col) | filter | 7.04 | 7.85 | 7.14 | 6.55 | 1.20× | 0.92× |
| 16,777,216 | dataframe (4 col) | take | 55.79 | 22.93 | 56.04 | 23.99 | 0.96× | 0.43× |
| 16,777,216 | dataframe (4 col) | filter | 8.30 | 18.07 | 8.34 | 19.51 | 0.93× | 2.34× |

Metal improvement is before/after; after/Polars values below 1 mean the optimized adapter was faster than Polars in that after run. Per-call samples, CPU-adapter timings, and source and library hashes are in the JSON files linked by the two reports.

The runs used Polars 1.44.2, PyArrow 20.0.0, NumPy 2.5.2, Python 3.13.3, macOS 26.6.2 and a 16-thread Polars pool. This is one synthetic workload family on one machine; it does not establish a general Polars speedup.
