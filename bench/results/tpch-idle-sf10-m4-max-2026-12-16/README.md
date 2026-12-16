# Metal Arrow and Quixote at SF10 on a quiet M4 Max

**Metal Arrow beat Quixote’s hand-written plans once in six comparisons
and Quixote SQL five times in six.** The previous lead over the hand-written
plans under heavy CPU load did not hold up on a quiet machine.

![SF10 totals for six quiet comparisons](comparison.png)

## Results by schedule

Each time sums the median wall times for all 22 queries. The table shows
the median of three such totals for each schedule, in seconds. Wins count
rounds with a lower total in the same comparison, without a tolerance.

| Schedule | Metal Arrow | Quixote plans | Quixote SQL | Wins vs plans | Wins vs SQL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Interleaved | 2.499 | **2.318** | 2.532 | 0/3 | 3/3 |
| Consecutive | 2.453 | **2.349** | 2.564 | 1/3 | 2/3 |

In the interleaved comparisons Metal Arrow took 7.4–8.5% longer than
the hand-written Quixote plans and 0.9–1.3% less time than Quixote SQL.
With consecutive trials it beat the plans by 22 ms in the first round
and trailed by 211 and 97 ms in the next two. Its only loss to Quixote
SQL was by 3.5 ms, or 0.14%. Small margins can reverse between runs.

[Totals and CPU readings](rounds.csv) · [Query medians](queries.csv) ·
[Round 1](round1/) · [Round 2](round2/) · [Round 3](round3/)

## Which queries mattered

Across the 30 timed trials per query, the sum of pooled medians was
**2.463 s for Metal Arrow**, 2.327 s for Quixote plans and 2.516 s for
Quixote SQL. Metal Arrow took 5.9% longer than the plans and 2.1% less
time than SQL by this measure.

| Query | Metal Arrow | Quixote plans | Quixote SQL | Metal Arrow minus plans |
| --- | ---: | ---: | ---: | ---: |
| Q1 | 86.3 ms | 109.5 ms | 109.9 ms | −23.2 ms |
| Q16 | 25.8 ms | 25.4 ms | 58.6 ms | +0.3 ms |
| Q18 | 74.4 ms | 70.2 ms | 76.0 ms | +4.2 ms |
| Q21 | 128.5 ms | 195.8 ms | 297.2 ms | −67.3 ms |
| Q13 | 142.0 ms | 105.5 ms | 106.7 ms | +36.5 ms |
| Q6 | 96.1 ms | 64.9 ms | 65.8 ms | +31.2 ms |
| Q10 | 156.2 ms | 133.0 ms | 131.1 ms | +23.1 ms |
| Q12 | 88.4 ms | 65.7 ms | 67.6 ms | +22.7 ms |

Q21 alone saved 169 ms against SQL. The other 21 queries together cost
Metal Arrow 116 ms more than SQL. Against the hand-written plans, Q13
and Q6 were slower in all six comparisons and together accounted for
68 ms of the 136 ms pooled gap. Those are the clearest next profiling
targets. Input work, measured inside the adapter on each median trial,
accounted for 82–83% of Metal Arrow's total time.

The query CSV pools the 15 timed samples per query for each schedule and
30 samples in the combined view. Positive differences mean Metal Arrow
took longer. Summing these pooled medians can give a different total from
taking the median of three complete runs.

## When the machine was quiet

Before the six accepted runs, CPU idle time averaged 94.4–98.1% over
each 30-second window. Other processes used 1.1–3.2% of total CPU capacity
on average during each run. The [first attempt](round1/interleaved/attempt1/load.json)
started at 95.0% idle, then background CPU use averaged 24.4% and peaked
at 65.5%. Metal Arrow won that attempt. The entire attempt was excluded
and all three configurations were rerun.

The [monitor](../../tpch/idle.py) required six consecutive five-second
samples averaging at least 90% idle CPU with none below 85%. While each
benchmark ran it sampled cumulative process CPU times about every two
seconds, excluding the benchmark process group. It accepted a comparison
only if other processes averaged at most 10% of total CPU capacity and
stayed at or below 20% in every interval at least one second long. Each
attempt includes the raw samples in `load.json`. This can miss short-lived
processes and does not establish GPU or thermal isolation.

## Reproduction and validation

* Apple M4 Max, 16 CPU cores, 128 GiB unified memory, macOS 26.6.2.
  Local Metal Arrow 0.1.0.dev0 with Metal and native Parquet enabled,
  Quixote 0.5.1, Python 3.13.3, PyArrow 20.0.0. Each engine used a
  separate process with 16 CPU workers configured. Metal Arrow used its
  optimized hand-written plans with CPU and GPU operators. Quixote ran
  both [upstream plans](https://github.com/kenn-io/quixote/tree/1c91c98072e07932882e57e5f60553c4664ec02a/benchmarks/tpch)
  and SQL with declared primary keys.
* Each round ran the interleaved schedule first, then consecutive trials.
  Interleaving gives one engine at a time a turn on the same query and
  rotates which engine starts each trial. Consecutive runs give each
  engine the entire suite before switching. The engine list rotated
  across the three rounds, so each engine occupied each position once.
* The same SF10 Zstd Parquet files included 59,986,052 line items. The
  timer included plan construction, projected reads, conversions, execution
  and Arrow output. Registration, coordination and validation were outside
  the timer. Filesystem caches were warm and decoded tables were not shared.
* All 2,376 executions in the six accepted runs passed validation,
  including one warm-up and five timed trials per query. The excluded
  attempt also passed all 396 checks. The [runner](../../tpch/run.py) checked shape,
  values and ordering against DuckDB 1.5.5 answers, allowing tied sort keys
  and a 1e-7 absolute or relative tolerance for floating means and ratios.
  Every timed Metal Arrow query issued GPU work. These are local fixed-query
  measurements, without an audited TPC-H score.

[Reproduction instructions](../../tpch/README.md#repeat-sf10-on-a-quiet-mac) ·
[Earlier comparison under load](../tpch-fused-m4-max-2026-12-16/README.md)
