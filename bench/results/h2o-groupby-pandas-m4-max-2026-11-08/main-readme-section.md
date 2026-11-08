## H2O group-by benchmarks on M4 Max

The November 8, 2026 run measured merged main `2b93117` with a fresh M4 native build. Times are median end-to-end wall-clock **milliseconds**, from prepared pandas inputs to fully materialized pandas results. Bold marks every engine tied for the fastest median at each size.

| Query | Operation | 10M Metal Arrow | 10M DuckDB | 10M PyArrow | 100M Metal Arrow | 100M DuckDB | 100M PyArrow |
|---|---|---:|---:|---:|---:|---:|---:|
| Q1 | Sum v1 by id1 | **2.29** | 3.03 | 19.02 | **9.38** | 21.16 | 181.01 |
| Q2 | Sum v1 by id1, id2 | **4.61** | 9.19 | 22.44 | **20.99** | 71.23 | 206.64 |
| Q3 | Sum v1 and mean v3 by id3 | **36.94** | 71.22 | 54.54 | **373.57** | 800.10 | 1,090.77 |
| Q4 | Mean of v1, v2, v3 by id4 | **5.15** | 7.06 | 23.43 | **25.55** | 59.36 | 227.47 |
| Q5 | Sum of v1, v2, v3 by id6 | **9.07** | 33.75 | 49.90 | **131.59** | 334.32 | 933.15 |
| Q6 | Median and sample std of v3 by id4, id5 | **24.48** | 40.22 | 147.26 | **199.14** | 375.18 | 1,225.91 |
| Q7 | Max v1 − min v2 by id3 | **9.20** | 68.91 | 49.18 | **100.31** | 773.58 | 1,029.50 |
| Q8 | Top two v3 by id6 | **8.97** | 44.15 | 92.60 | **60.30** | 517.52 | 1,573.88 |
| Q9 | Squared Pearson correlation of v1 and v2 by id2, id4 | **9.77** | 12.03 | 27.47 | **44.52** | 111.00 | 257.04 |
| Q10 | Sum v3 and count rows by all six IDs | **95.25** | 196.90 | 603.52 | **909.95** | 1,888.69 | 7,361.94 |

Lowest case medians, including ties: Metal Arrow 20/20; DuckDB 0/20; PyArrow 0/20. Sole-fastest timed rounds: Metal Arrow 142/144; DuckDB 2/144; PyArrow 0/144. Tied case medians: 0; tied rounds: 0.

Apple M4 Max: 16 CPU cores, 40 GPU cores, 128 GiB RAM, macOS 26.6.2. Python 3.14.2, NumPy 2.3.5, pandas 3.0.5, DuckDB 2.0.0, PyArrow 23.0.0 and Polars oracle 1.40.0. DuckDB, PyArrow and Polars use 16 threads; Metal has a 48 GiB native memory budget.

Metal Arrow includes fresh pandas input snapshots, native execution and fully materialized pandas output. PyArrow includes pandas-to-Arrow conversion and pandas output. **DuckDB registration is outside the timer**; the timed call executes the registered pandas scan and returns `.df()`. Shared input loading, frame/context setup, garbage collection, oracle preparation and validation are outside timing.

Q1–Q5, Q7 and Q8 use eight balanced timed rounds; Q10 uses four; Q6 and Q9 use all six three-engine permutations. One separately recorded warmup per arm is excluded from medians. The original schedules retain a historical Metal `540fdc2` arm for eight queries, built afresh on the M4 and excluded from the displayed results and winner counts. All **492 outputs from the three reported engines** passed full validation; **136 historical outputs** also passed (**628 total**). All samples are retained.

Q10/100M ranges: Metal Arrow **796.28–1,311.41 ms**; DuckDB **1,788.53–1,973.12 ms**; PyArrow **7,103.86–8,408.92 ms**.

Q6 uses GPU grouping with a native CPU exact-median/sample-standard-deviation finisher. PyArrow Q6 uses grouped lists and per-group exact quantiles (2 workers at 10M, 8 at 100M); Q8 retains its top-two adapter, and Q9 its streaming Acero integer-moment composition. An archived, checked shim changes only CPU thread settings and related diagnostic messages from 20 to 16; the Q6 quantile task partitioning follows that setting. Query logic, timing boundaries, validation and execution order are unchanged. Production Metal Arrow source is unmodified.

This was a shared, unisolated machine. The M1 and M4 tables are separate measurements with host-specific CPU thread counts (20 and 16); their differences do not isolate hardware effects. Raw timings, ranges and host load/power/GPU/swap snapshots are retained in the report.

[Full M4 results, ranges, validation and replay](bench/results/h2o-groupby-pandas-m4-max-2026-11-08/README.md)
