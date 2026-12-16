# Direct Parquet reads on the M4 Max

**The new reader cut Metal Arrow's total time by 42.5% at SF10.**
Using the same query plans, the gap to Quixote's hand-written plans
shrank from 3.056 seconds to 0.411 seconds. That closes 86.5% of the
gap. At SF1 the reduction was 42.6%, closing 75.5% of the gap.

All 3,168 executions including warm-ups matched the reference answers.
Every timed Metal Arrow query issued at least one GPU dispatch.

| Engine and interface | SF1 | SF10 |
| --- | ---: | ---: |
| Quixote 0.5.1, hand-written plans | **0.262 s** | 3.165 s |
| Quixote 0.5.1, SQL | 0.303 s | **2.995 s** |
| Metal Arrow, direct scans where supported | 0.345 s | 3.576 s |
| Polars 2.2.0, LazyFrame | 0.337 s | 3.972 s |
| DuckDB 2.0.1, SQL | 0.449 s | 4.781 s |
| Metal Arrow, parallel PyArrow adapter | 0.602 s | 6.221 s |

At SF10 Metal Arrow took **13.0% longer than Quixote's plans** and
19.4% longer than Quixote SQL. It finished in 10.0% less time than
Polars and 25.2% less time than DuckDB. The new reader lowered the
median time on all 22 queries at both scales.

## Query timings

At SF10, Metal Arrow had lower medians than Quixote's hand-written
plans on Q2, Q15, Q17 and Q21. It also beat Polars on 13 queries and
DuckDB on 20. The two largest improvements from the previous adapter
were Q19 (533.3 to 194.7 ms) and Q1 (560.3 to 254.8 ms). Q12 fell from
376.8 to 114.6 ms. Q21 was the strongest result against Quixote's
hand-written plan at 152.5 versus 268.0 ms.

![TPC-H medians for all six configurations at two scales](queries.png)

[Per-query CSV](queries.csv) · [SF1 samples](sf1/) · [SF10 samples](sf10/) ·
[Reproduction instructions](../../tpch/README.md) · [Original benchmark](../tpch-m4-max-2026-12-16/README.md)

## Time spent on input

| Scale and reader | Direct reads | PyArrow reads, conversion and import | Other work | Input share |
| --- | ---: | ---: | ---: | ---: |
| SF1 parallel | — | 448 ms | 154 ms | 74.5% |
| SF1 native | 187 ms | 30 ms | 128 ms | 62.8% |
| SF10 parallel | — | 5,204 ms | 1,017 ms | 83.6% |
| SF10 native | 2,669 ms | 196 ms | 712 ms | 80.1% |

The SF10 input time fell from 5.204 to 2.865 seconds, accounting for
88% of the total time saved. Q1 and Q18 are the largest remaining gaps
to Quixote's plans. Together they account for 180 ms. Both spend more
than half their time outside input handling. Q16 still spends 59 ms
in fallback conversions, including global string category encoding.

## SF10 timing variation

These are sums of query medians for each independent round in seconds.
The pooled column uses all 15 times per query. Lower is better.

| Configuration | [First](sf10/) | [Second](sf10/round2/) | [Third](sf10/round3/) | Pooled |
| --- | ---: | ---: | ---: | ---: |
| Quixote plans | 2.572 | 3.322 | 3.386 | 3.165 |
| Quixote SQL | 2.673 | 3.297 | 3.147 | 2.995 |
| Metal Arrow native | 3.036 | 3.870 | 3.682 | 3.576 |
| Polars | 3.837 | 4.285 | 3.898 | 3.972 |
| DuckDB | 4.200 | 5.054 | 4.867 | 4.781 |
| Metal Arrow parallel | 6.835 | 6.431 | 6.202 | 6.221 |

Metal Arrow finished behind both Quixote configurations and ahead of
Polars and DuckDB in all three SF10 rounds. The two Quixote configurations
traded places. Absolute times varied substantially, so use the control
from these runs to estimate the gain. The earlier 4.851-second SF10 result
used different plans for Q4 and Q12 and ran under different system load.

## What changed

The [native reader](../../../src/parquet/scan.cpp) uses libparquet to
decode projected row groups in parallel into contiguous buffers owned by
Metal Arrow. The context reserves the output memory before any worker
writes to it. A table becomes visible only after every worker finishes.
There is no decoded input cache between trials.

* **Decimals** — The files store DECIMAL(15,2) values as INT64. For
  fixed-point arithmetic the reader keeps that coefficient and checks
  the scale, avoiding a Decimal128 array and a second copy. The quantity
  conversion checks divisibility before returning whole units.
* **String predicates** — The [decoder](../../../src/parquet/strings.hpp)
  produces packed Boolean masks or nullable int32 codes. If libparquet
  exposes dictionary indices, it evaluates the predicate once per entry.
  The DuckDB files here omit the page encoding statistics needed to
  expose indices. For those files the decoder reuses predicate results for
  repeated dictionary byte ranges within a batch. Plain text uses literal
  comparisons, including ordered substring searches for Q13 and Q16.
* **Coverage** — 57 of 72 table reads per suite used the direct path,
  including every lineitem scan. The other 15 used the original parallel
  adapter for full strings and custom transformations. Q4 now groups
  priority codes and Q12 evaluates membership before the join. The new
  control runs use these same query plans.

## How to interpret the numbers

* Apple M4 Max, 16 CPU cores, 128 GiB unified memory, macOS 26.6.2.
  The Metal build used RelWithDebInfo, Python 3.13.3, NumPy 2.5.2 and
  PyArrow 20.0.0. The optional reader links the matching Arrow C++ and
  Parquet libraries. The core can still be built without them.
* All configurations used the same Zstd Parquet files as the earlier
  comparison. SF1 has 6,001,215 line items and SF10 has 59,986,052.
  The test uses fixed DuckDB TPC-H extension parameters. Q11 has no
  result rows at SF10 with the fixed 0.0001 coefficient.
* Each configuration ran in its own process, one at a time, using up
  to 16 CPU workers per engine pool. Metal Arrow uses both CPU and GPU
  operators. Timings start before plan construction and include file
  reads, conversion, import, execution and Arrow output. Setup, data
  generation and validation are excluded. Filesystem caches were warm.
* Each round includes one warm-up and five measured executions per query.
  A slowdown during the first SF10 control run motivated two additional
  SF10 rounds with different engine orders. The table and chart sum 22
  query medians from five samples per query at SF1 and 15 at SF10.
  Every sample was retained. Input breakdowns use the same trial as
  each query's median. A native scan includes conversion and import.
* Quixote plans and Polars use [Quixote's upstream builders](https://github.com/kenn-io/quixote/tree/1c91c98072e07932882e57e5f60553c4664ec02a/benchmarks/tpch).
  Quixote SQL uses declared primary keys. DuckDB uses Parquet views.
  Both SQL paths get the same text. Each execution was checked against
  DuckDB 1.5.5 answers generated from the original tables. The
  [runner](../../tpch/run.py) checks values and ordering, allowing ties
  and a 1e-7 absolute or relative tolerance for floating averages and ratios.
* These local results are sensitive to other work on the machine. They
  describe complete queries on this checkout, with no claim about pure
  GPU kernel performance or an audited TPC-H score.
