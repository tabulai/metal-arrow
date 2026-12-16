# TPC-H on an M4 Max

Quixote's hand-written plans finished first at both scales. At SF10,
Metal Arrow took **4.851 seconds** with parallel input conversion, or
2.09× the time of Quixote's plans, 1.79× Quixote SQL, 1.66× Polars and
1.29× DuckDB. All six configurations matched the reference answers on
all 22 queries at each scale.

These are sums of 22 per-query median wall times in seconds. Lower is
better. Each query starts with Parquet and ends with an Arrow result.

| Engine and interface | SF1 | SF10 |
| --- | ---: | ---: |
| Quixote 0.5.1, hand-written plans | **0.263** | **2.320** |
| Quixote 0.5.1, SQL | 0.291 | 2.703 |
| Polars 2.2.0, LazyFrame | 0.322 | 2.917 |
| DuckDB 2.0.1, SQL | 0.430 | 3.760 |
| Metal Arrow, parallel input conversion | 0.602 | 4.851 |
| Metal Arrow, serial input conversion | 0.948 | 8.860 |

## Where the differences show up

With parallel conversion, Metal Arrow had lower medians than DuckDB on
4 queries at SF1 and 7 at SF10 (Q2, Q11, Q13, Q17, Q18, Q21 and Q22).
It did not beat Quixote's hand-written plans on any query.

* **Q21, suppliers who kept orders waiting**, was the closest at SF10.
  Metal Arrow ran in 201.6 ms, near Quixote's 198.1 ms, ahead of Polars
  (240.5 ms), Quixote SQL (308.3 ms) and DuckDB (391.2 ms). The
  [Metal Arrow plan](../../tpch/metal_q13_22.py) narrows the candidate
  orders before checking all suppliers for each order.
* **Q1, Q19 and Q12** accounted for 846 ms of the 2,531 ms gap to
  Quixote's plans at SF10. All three read and classify strings across
  the lineitem table. For Q19 alone, the Metal Arrow adapter spent 227 ms
  reading Parquet, 91 ms converting columns and 45 ms importing the result.
  Quixote's entire Q19 plan took 117 ms.

![Median query times in milliseconds at SF1 and SF10, with the fastest time per row in bold](queries.png)

[Per-query medians and input times in CSV](queries.csv) ·
[SF1 raw samples](sf1/) · [SF10 raw samples](sf10/) ·
[Benchmark code and reproduction steps](../../tpch/README.md)

## Where Metal Arrow spent time

Parallelizing the benchmark's input adapter reduced total time by 36% at
SF1 and 45% at SF10. Both versions use the same Metal Arrow plans and
multithreaded PyArrow reader. The parallel version distributes independent
casts, fixed-point conversions and string predicates over batches of chunks.
The change is local to the benchmark.

| Scale and conversion | Parquet read | Conversion | Metal Arrow import | Remaining work | Input share |
| --- | ---: | ---: | ---: | ---: | ---: |
| SF1 serial | 0.263 s | 0.454 s | 0.075 s | 0.156 s | 83.6% |
| SF1 parallel | 0.263 s | 0.111 s | 0.076 s | 0.153 s | 74.5% |
| SF10 serial | 2.500 s | 4.590 s | 0.807 s | 0.963 s | 89.1% |
| SF10 parallel | 2.404 s | 0.791 s | 0.721 s | 0.935 s | 80.7% |

Each row sums the stages from the median trial of each query, with
independent rounding. Input share covers the first three columns.
Remaining work includes Python, CPU and GPU execution and output conversion.
Each timed Metal Arrow query issued at least one GPU dispatch. Dispatch
counts do not establish GPU utilization or kernel time.

The next experiment worth running is to decode decimals and evaluate
low-cardinality string predicates during the Parquet scan, starting with
Q1, Q19 and Q12. That would test how much time can be saved by avoiding
intermediate arrays and extra passes over the data.

## Measurement conditions

* **Machine** — Apple M4 Max, 16 CPU cores, 128 GiB unified memory,
  macOS 26.6.2, December 16, 2026. Python 3.13.3, PyArrow 20.0.0 and
  NumPy 2.5.2. Metal Arrow 0.1.0.dev0 used a local RelWithDebInfo build
  with Metal enabled, based on `9e1f502` plus local planner and top-K changes.
* **Data** — DuckDB 1.5.5 generated the tables, fixed query texts and
  expected results. All engines read identical Zstd Parquet files with
  6,001,215 line items at SF1 and 59,986,052 at SF10. Q11 uses a fixed
  coefficient of 0.0001 and returns no rows at SF10.
* **Plans** — Quixote and Polars used [Quixote's published builders](https://github.com/kenn-io/quixote/tree/1c91c98072e07932882e57e5f60553c4664ec02a/benchmarks/tpch).
  Quixote SQL had declared primary keys. DuckDB ran the same SQL against
  Parquet views. Metal Arrow used hand-written Python plans with PyArrow
  and NumPy input handling, native CPU and Metal operators, and some CPU
  result processing. These timings compare complete execution paths.
* **Runs** — Each configuration ran in a separate process, one at a time.
  DuckDB, Polars, Quixote and PyArrow used 16 CPU threads each when active.
  Metal Arrow used its default scheduling. The parallel adapter used up to
  16 workers. One warm-up preceded five timed executions of each query.
  The timer included plan construction, input and result materialization.
  Setup and answer checks were excluded. All 1,584 executions, including
  warm-ups, passed the [value and ordering checks](../../tpch/run.py).
* **Limits** — The filesystem cache was warm. The runs used normal macOS
  scheduling without core pinning. Small differences may reflect run-to-run
  variation. This local comparison uses fixed parameters at SF1 and SF10.
  It is unaudited and does not reproduce the published SF100 experiment.
