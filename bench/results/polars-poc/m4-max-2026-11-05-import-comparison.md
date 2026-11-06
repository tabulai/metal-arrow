# Polars input import optimization — Apple M4 Max

The [before](m4-max-2026-11-05-import-before/README.md) and [after](m4-max-2026-11-05-import-after/README.md) runs use identical seeded inputs, Python adapter, benchmark script and software versions. They ran sequentially on the same machine, not interleaved; normal run-to-run variation applies. Each reports the median of 7 calls after 2 warmups, with conversion, input snapshots and returning an eager Polars result included. Input generation and result destruction are outside the timed interval. Both GPU routes were forced and dispatch was verified.

Inputs have approximately 5% null values; the Boolean filter selects about half the rows and has about 2% nulls. Take uses random indices, with replacement, equal to half the input length. The DataFrame has four numeric columns; the Series is Int64.

| Rows | Input | Operation | Polars before ms | Metal before ms | Polars after ms | Metal after ms | Metal improvement | After / Polars |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1,048,576 | series (1 col) | take | 1.24 | 7.32 | 1.54 | 1.40 | 5.24× | 0.91× |
| 1,048,576 | series (1 col) | filter | 0.32 | 19.04 | 0.29 | 1.75 | 10.85× | 6.14× |
| 1,048,576 | dataframe (4 col) | take | 1.93 | 26.35 | 1.87 | 2.58 | 10.20× | 1.38× |
| 1,048,576 | dataframe (4 col) | filter | 0.48 | 38.38 | 0.47 | 3.15 | 12.20× | 6.76× |
| 4,194,304 | series (1 col) | take | 11.14 | 27.44 | 10.75 | 3.48 | 7.88× | 0.32× |
| 4,194,304 | series (1 col) | filter | 1.79 | 72.76 | 1.84 | 4.38 | 16.62× | 2.38× |
| 4,194,304 | dataframe (4 col) | take | 12.36 | 103.86 | 11.86 | 8.29 | 12.52× | 0.70× |
| 4,194,304 | dataframe (4 col) | filter | 2.13 | 150.32 | 2.26 | 8.61 | 17.46× | 3.81× |
| 16,777,216 | series (1 col) | take | 53.40 | 111.72 | 53.11 | 14.27 | 7.83× | 0.27× |
| 16,777,216 | series (1 col) | filter | 7.08 | 290.85 | 6.94 | 14.65 | 19.85× | 2.11× |
| 16,777,216 | dataframe (4 col) | take | 56.05 | 419.79 | 55.84 | 25.77 | 16.29× | 0.46× |
| 16,777,216 | dataframe (4 col) | filter | 8.29 | 607.13 | 8.02 | 18.81 | 32.28× | 2.34× |

Metal improvement is before/after; after/Polars values below 1 mean the optimized adapter was faster than Polars in that after run. Per-call samples, CPU-adapter timings, and source and library hashes are in the JSON files linked by the two reports.

The runs used Polars 1.44.2, PyArrow 20.0.0, NumPy 2.5.2, Python 3.13.3, macOS 26.6.2 and a 16-thread Polars pool. This is one synthetic workload family on one machine; it does not establish a general Polars speedup.
