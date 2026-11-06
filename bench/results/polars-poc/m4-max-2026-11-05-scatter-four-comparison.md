# Direct filter scatter — Apple M4 Max

The [before](m4-max-2026-11-05-scatter-before/README.md) and [after](m4-max-2026-11-05-scatter-four-after/README.md) runs use identical seeded inputs, Python adapter, benchmark script and software versions. They ran sequentially on the same machine, not interleaved; normal run-to-run variation applies. Each reports the median of 7 calls after 2 warmups, with conversion, input snapshots and returning an eager Polars result included. Input generation and result destruction are outside the timed interval. Both GPU routes were forced and dispatch was verified.

Inputs have approximately 5% null values; the Boolean filter selects about half the rows and has about 2% nulls. Take uses random indices, with replacement, equal to half the input length. The DataFrame has four numeric columns; the Series is Int64.

| Rows | Input | Operation | Polars before ms | Metal before ms | Polars after ms | Metal after ms | Metal improvement | After / Polars |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1,048,576 | series (1 col) | take | 1.23 | 1.32 | 1.17 | 1.25 | 1.06× | 1.07× |
| 1,048,576 | series (1 col) | filter | 0.27 | 1.11 | 0.28 | 0.97 | 1.14× | 3.46× |
| 1,048,576 | dataframe (4 col) | take | 1.93 | 2.64 | 1.86 | 2.75 | 0.96× | 1.48× |
| 1,048,576 | dataframe (4 col) | filter | 0.48 | 2.15 | 0.44 | 1.57 | 1.37× | 3.58× |
| 4,194,304 | series (1 col) | take | 11.26 | 3.17 | 10.69 | 3.15 | 1.01× | 0.29× |
| 4,194,304 | series (1 col) | filter | 1.74 | 2.70 | 1.76 | 2.17 | 1.25× | 1.23× |
| 4,194,304 | dataframe (4 col) | take | 12.22 | 8.19 | 12.38 | 8.37 | 0.98× | 0.68× |
| 4,194,304 | dataframe (4 col) | filter | 2.22 | 5.81 | 2.11 | 3.69 | 1.57× | 1.75× |
| 16,777,216 | series (1 col) | take | 53.79 | 13.89 | 53.31 | 13.76 | 1.01× | 0.26× |
| 16,777,216 | series (1 col) | filter | 7.04 | 7.85 | 7.08 | 6.73 | 1.17× | 0.95× |
| 16,777,216 | dataframe (4 col) | take | 55.79 | 22.93 | 55.73 | 27.81 | 0.82× | 0.50× |
| 16,777,216 | dataframe (4 col) | filter | 8.30 | 18.07 | 8.25 | 11.26 | 1.60× | 1.37× |

Metal improvement is before/after; after/Polars values below 1 mean the optimized adapter was faster than Polars in that after run. Per-call samples, CPU-adapter timings, and source and library hashes are in the JSON files linked by the two reports.

The runs used Polars 1.44.2, PyArrow 20.0.0, NumPy 2.5.2, Python 3.13.3, macOS 26.6.2 and a 16-thread Polars pool. This is one synthetic workload family on one machine; it does not establish a general Polars speedup.
