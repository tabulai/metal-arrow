# SF10 after optimizing Q6 and Q13

**Metal Arrow won four of six quiet comparisons against Quixote's
hand-written plans, up from one of six in the previous study.** The
interleaved runs were effectively tied. Metal Arrow won all six
comparisons against Quixote SQL.

![All six SF10 comparisons on the M4 Max](comparison.png)

## Did the lead hold?

Each total sums 22 query medians. The times below are the medians of
three totals per schedule, in seconds. Wins use the unrounded totals
from each head-to-head run. Lower is better.

| Schedule | Metal Arrow | Quixote plans | Quixote SQL | Wins vs plans | Wins vs SQL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Interleaved | 2.321 | 2.319 | 2.526 | 2/3 | 3/3 |
| Consecutive | 2.321 | 2.443 | 2.581 | 2/3 | 3/3 |

Against the hand-written plans, Metal Arrow won the first interleaved
run by 12.1 ms, lost the second by 7.3 ms and won the third by 5.5 ms.
All three margins were within 0.52%. The median of three totals can
favor a different engine from the count of head-to-head wins.

The consecutive results were more variable. Metal Arrow won by 234.5 ms,
lost by 101.5 ms and won by 99.9 ms. Both losses occurred in the rotation
with Quixote plans first in the engine list. Six runs do not establish a
dependable lead. Against SQL, Metal Arrow used 6.3% to 18.8% less time.

[All six totals and CPU readings](rounds.csv) · [Per-query timings](queries.csv) ·
[Round 1 samples](round1/) · [Round 2 samples](round2/) · [Round 3 samples](round3/)

## Where the time went

The next table uses the median of **30 timed executions of each query**
across both schedules. The suite row sums those medians. The prior column
uses the [previous quiet SF10 benchmark](../tpch-idle-sf10-m4-max-2026-12-16/README.md)
on the same Mac and Parquet files. The Quixote columns use this run.

| Query | Prior Metal Arrow | New Metal Arrow | Time saved | Quixote plans | Quixote SQL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q6 | 96.07 ms | **58.55 ms** | 39.1% | 63.60 ms | 65.97 ms |
| Q13 | 141.96 ms | **72.40 ms** | 49.0% | 108.65 ms | 107.45 ms |
| Q6 + Q13 | 238.02 ms | **130.95 ms** | 45.0% | 172.26 ms | 173.42 ms |
| All 22 | 2.463 s | **2.311 s** | 6.2% | 2.338 s | 2.542 s |

Metal Arrow beat the hand-written plan on Q13 in all six runs and
on Q6 in five. Together these queries saved 107 ms out of a 152 ms
reduction in Metal Arrow's total. The shared decoder also affects
other queries, and the previous study ran at a different time. Changes
in the other 20 queries cannot be attributed to the new plans alone.

The pooled total was 1.2% lower than Quixote's plans. Pooling only
the interleaved trials gave 2,317.6 ms versus 2,318.0 ms, a difference
under half a millisecond. Metal Arrow had lower pooled times on 8 of 22
queries. Q21 alone saved 73.2 ms. Q10 and Q12 were slower in all six
runs, with pooled gaps of 22.5 and 17.8 ms respectively.

* **[Q6](../../tpch/metal_q01_06.py)** checks the date, discount and quantity
  as it sums price times discount in a [single Metal kernel](../../../src/kernels/price_totals.metal).
  The GPU emits exact partial sums and row counts. The CPU uses a checked
  128-bit merge. No matches produce a null sum. The [Parquet decoder](../../../src/parquet/numbers.hpp)
  unpacks dictionary indices directly and can convert whole-unit quantities
  once per label. Unsupported encodings and layouts use libparquet's
  regular column reader.
* **[Q13](../../tpch/metal_q13.py)** skips the order ID column because dbgen
  guarantees non-null primary keys. The [string matcher](../../../src/parquet/strings.hpp)
  checks possible literal starts with Arm NEON, then verifies exact order
  and non-overlap. [Two Metal dispatches](../../../src/kernels/customer_counts.metal)
  replace 46. The first counts qualifying orders per customer and the
  second builds the distribution, including customers with no qualifying
  orders. The kernels check the dense key range and histogram capacity.
  The plan uses the general left join when those checks fail.

For Q6, median input time dropped from 65.4 to 56.8 ms and median
time outside the input adapter dropped from 30.4 to 1.7 ms. For Q13
the corresponding changes were 123.0 to 71.5 ms and 18.8 to 0.9 ms.
These component medians are calculated separately and can sum to a
slightly different value from the median query time.

## Controls and validation

* The [runner](../../tpch/run.py) used the previous experiment’s fixed
  SF10 queries and Zstd Parquet files, including 59,986,052 line items
  and 15,000,000 orders. It timed plan construction, reads, conversion,
  execution and Arrow output. It excluded setup, coordination and result
  checking. Filesystem caches were warm. Each execution read its inputs
  again.
* The [idle monitor](../../tpch/idle.py) required a 30-second average of
  at least 90% idle CPU, with no five-second sample below 85%. It measured
  CPU time used by other processes about every two seconds, excluding
  the benchmark process group. The limit was 10% of total CPU capacity
  on average and 20% per interval of at least one second. All six
  attempts qualified. They began at 92.8–94.6% average idle CPU, and
  background CPU use averaged 2.7–3.4% during each run.
  These checks can miss short-lived processes and do not isolate GPU load
  or control chip temperature.
* Each round interleaved trials of a query across the three configurations,
  then ran complete suites consecutively. The engine list rotated across
  rounds. One benchmark was active at a time. Both schedules used one
  warm-up and five timed executions per query per configuration.
* All 2,376 executions in the accepted runs matched the DuckDB 1.5.5
  reference answers. The checks cover shape, order and values, allowing
  ties and a 1e-7 relative or absolute tolerance for floating means and
  ratios. Every timed Metal Arrow query used the GPU. Some work,
  including Parquet decoding, ran on the CPU.
* Apple M4 Max, 16 CPU cores, 128 GiB unified memory, macOS 26.6.2,
  Python 3.13.3 and PyArrow 20.0.0. Local Metal Arrow 0.1.0.dev0 used
  the RelWithDebInfo build with Metal and native Parquet enabled.
  Quixote 0.5.1 ran [upstream hand-written plans](https://github.com/kenn-io/quixote/tree/1c91c98072e07932882e57e5f60553c4664ec02a/benchmarks/tpch)
  and SQL with primary keys. Both engines used 16 CPU workers. These
  are local engineering measurements with fixed parameters.

[Reproduction instructions](../../tpch/README.md#repeat-sf10-on-a-quiet-mac)
