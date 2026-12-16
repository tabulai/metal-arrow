# Q1, Q16 and Q18 on the M4 Max

**Metal Arrow beat Quixote's hand-written plans at SF1 in both runs.
At SF10 it won the interleaved comparison and effectively tied in the
consecutive run**, where Quixote led by 1.1 ms over 22 queries. Metal
Arrow beat Quixote SQL under both schedules at both scales.

Metal Arrow used 49.9% less time on the three changed queries at SF10
in the interleaved comparison. Over all 22 queries the reduction was 8.6%.
These estimates compare two sets of hand-written plans on the same build
with the same Parquet reader. At SF1 the reductions were 44.5% and 5.3%.

**Other work on this Mac competed for CPU time.** A separate workload used
roughly 7.5 CPU cores in a spot check during the first run. The ranking
applies to this machine under those conditions. Even the prior plans beat
Quixote in that run. In the [earlier scan study](../tpch-parquet-m4-max-2026-12-16/README.md),
Quixote's plans took 3.165 s at SF10 and Metal Arrow took 3.576 s. Both
the reader and machine load changed between studies. The difference between
those totals and the new runs cannot isolate the effect of these edits.

## All 22 queries

Each entry sums 22 query medians, in seconds. Lower is better. The
interleaved comparison rotates the starting engine after each trial
of a query to reduce the effect of changes in load over time. The
consecutive comparison runs a whole suite for each engine in turn.
The schedules are reported separately and all samples are retained.

| Engine | SF1 interleaved | SF10 interleaved | SF1 consecutive | SF10 consecutive |
| --- | ---: | ---: | ---: | ---: |
| Metal Arrow, optimized | **0.680** | **5.064** | **0.746** | 5.833 |
| Metal Arrow, prior plans | 0.717 | 5.537 | 0.778 | 5.923 |
| Quixote 0.5.1, plans | 0.752 | 7.100 | 0.874 | **5.832** |
| Quixote 0.5.1, SQL | 0.827 | 7.519 | 0.926 | 8.311 |
| DuckDB 2.0.1, SQL | 1.070 | 6.800 | 0.971 | 8.190 |
| Polars 2.2.0, LazyFrame | 1.381 | 7.106 | 1.771 | 6.446 |

In the interleaved run, optimized Metal Arrow took 9.6% less time than
Quixote's hand-written plans at SF1 and 28.7% less at SF10. It had a
lower median on 13 of 22 queries at SF1 and 19 at SF10. Q2, Q13 and Q22
still favored Quixote at SF10. The lead over Quixote SQL was 17.8% at
SF1 and 32.7% at SF10.

With consecutive trials Metal Arrow used 14.6% less time than Quixote's
plans at SF1. At SF10 the totals were 5.8331 s for Metal Arrow and
5.8320 s for Quixote. That 0.02% difference is far smaller than the
variation between trials. The three changed queries fell from 826.1
to 503.5 ms combined, a 39.0% reduction. Quixote took 510.2 ms for those
three. It was quicker on Q16 and Q18, while Metal Arrow won Q1.

Input timing illustrates why the schedules matter. The consecutive SF10
runs used the same Q1 scan, but the median query trial spent 116 ms
reading inputs with the prior plan and 251 ms with the optimized plan.
Time outside the scan fell from 152 ms to 7 ms. For a comparison of
the plans under similar conditions, the interleaved run had Q1 input
times of 150 and 156 ms.

## What the three plans changed

The table shows the interleaved medians in milliseconds. Savings use
unrounded measurements from the prior and optimized Metal Arrow plans.

| Query | Prior plans | Optimized | Time saved | Quixote plans | Quixote SQL |
| --- | ---: | ---: | ---: | ---: | ---: |
| SF1 Q1 | 39.9 | 24.6 | 38.4% | 31.7 | 42.6 |
| SF1 Q16 | 25.6 | 14.9 | 42.0% | 10.8 | 38.9 |
| SF1 Q18 | 59.5 | 29.9 | 49.8% | 30.2 | 34.8 |
| **SF1 combined** | **125.0** | **69.3** | **44.5%** | **72.6** | **116.3** |
| SF10 Q1 | 326.3 | 191.3 | 41.4% | 384.3 | 363.9 |
| SF10 Q16 | 154.3 | 65.8 | 57.4% | 72.4 | 141.8 |
| SF10 Q18 | 416.8 | 192.6 | 53.8% | 276.7 | 274.4 |
| **SF10 combined** | **897.5** | **449.7** | **49.9%** | **733.4** | **780.1** |

* **[Q1](../../tpch/metal_q01_06.py)** combines the date filter, exact
  discounted price and tax arithmetic, and six grouped measures in
  [one Metal dispatch](../../../src/kernels/price_totals.metal).
  The CPU merges partial totals using 128-bit accumulators and checks
  their range. Unsupported layouts and out-of-domain inputs use the
  original expression plan. At SF10 the time outside the input adapter
  fell from 176.7 to 35.7 ms.
* **[Q16](../../tpch/metal_q16.py)** keeps Parquet dictionary indices for
  brand and type, orders labels across row groups and places excluded
  labels after accepted ones. This preserves the required sort order.
  SF10 conversion fell from 86.4 to 3.5 ms. Quixote's plan still won
  Q16 at SF1 in both schedules.
* **[Q18](../../tpch/metal_q18.py)** uses a [parallel CPU reduction](../../../src/parquet/ordered_sum.cpp)
  to sum adjacent quantities, checking key order along the way. Only
  orders over the threshold enter the join. The customer scan now starts
  after selecting the top 100 orders. The normal group-by handles
  unsorted, nullable or dense inputs. GPU dispatches fell from 101 to 18.
  SF10 time outside the input adapter fell from 287.1 to 55.1 ms.

The remaining 19 queries use identical plans. Their combined SF10
interleaved time varied from 4.640 to 4.614 s between the two Metal Arrow
runs. The three edits account for 448 ms of the observed 474 ms reduction.
The shared [reader](../../../src/parquet/strings.hpp) checks definition
levels in batches and can process DuckDB's single-page dictionary indices
directly. Both configurations use it for eligible columns. There were 57
native reads and 15 PyArrow reads per suite.

![Interleaved medians in milliseconds at SF1 and SF10](queries.png)

[Interleaved CSV](queries.csv) · [SF1 samples](sf1/) · [SF10 samples](sf10/)

[Consecutive chart](blocked/queries.png) · [CSV](blocked/queries.csv) · [SF1 samples](blocked/sf1/) · [SF10 samples](blocked/sf10/)

[Reproduction instructions](../../tpch/README.md) · [Runner](../../tpch/run.py) · [Interleaving code](../../tpch/compare.py)

## Measurement and correctness

* Apple M4 Max, 16 CPU cores, 128 GiB unified memory, macOS 26.6.2.
  Metal Arrow used the local RelWithDebInfo build with Metal and the
  optional Parquet reader enabled. Python 3.13.3 and PyArrow 20.0.0
  were common to the configurations. Each engine had its own process,
  with one benchmark query active at a time and 16 CPU workers configured.
* The same Zstd Parquet files contain 6,001,215 line items at SF1 and
  59,986,052 at SF10. DuckDB 1.5.5 generated both the data and independent
  answers from in-memory tables. The fixed Q11 parameter yields no rows
  at SF10. Quixote and Polars use the [upstream plan builders](https://github.com/kenn-io/quixote/tree/1c91c98072e07932882e57e5f60553c4664ec02a/benchmarks/tpch).
  Both SQL engines receive the same SQL. Quixote has declared primary keys.
* Each query had one warm-up and five measured executions per schedule.
  All 3,168 executions across the two schedules passed result checks for
  shape, values and order, allowing ties and a 1e-7 absolute or relative
  tolerance for floating averages and ratios. Every timed Metal Arrow
  query issued GPU work. Metal Arrow also uses CPU operators.
* Timings include plan construction, reads, conversion, import, execution
  and materialization as Arrow. Setup, registration, validation and
  coordination between processes are outside the timer. Filesystem caches
  were warm. No decoded tables were reused. Input breakdowns use the
  trial with the median elapsed time. This is a local engineering
  comparison with fixed query parameters, without an audited TPC-H score.
