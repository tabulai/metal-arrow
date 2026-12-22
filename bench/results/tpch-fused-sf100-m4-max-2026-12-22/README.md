# TPC-H SF100 on the M4 Max

Metal Arrow completed all 22 queries in **13.181 s** on a 16-core M4 Max with 128 GiB of unified memory.
It used 58.8% less time than Quixote’s hand-written plans and had the lowest median on 22 of 22 queries.
Each suite time is the sum of 22 medians. Each median uses three timed executions after one untimed warm-up.
These are local measurements with warm filesystem caches. The engines used different memory limits.

![Suite times and the eight order-key queries on December 22, 2026](comparison.png)

| Engine | Version | Suite time | Time / Metal Arrow | Metal Arrow wins |
|---|---|---:|---:|---:|
| [Metal Arrow](metal_optimized/results.json) | 0.1.1 | 13.181 s | 1.00× | — |
| [Quixote plans](quixote/results.json) | 0.5.1 | 31.954 s | 2.42× | 22/22 |
| [Polars plans](polars/results.json) | 2.2.0 | 35.427 s | 2.69× | 22/22 |
| [DuckDB SQL](duckdb/results.json) | 2.0.1 | 45.171 s | 3.43× | 22/22 |

The largest advantage over Quixote was Q21 at 4.79× (585.1 vs 2800.8 ms).
The closest result was Q3 at 1.77× (784.3 vs 1389.9 ms). Wins compare the unrounded query medians.
For each query, even the slowest of the three final Metal Arrow trials finished before the
fastest recorded trial of any peer.
The [full table](queries.csv) includes every median, route, result row count and speed ratio.

## What changed in Metal Arrow

Q1 previously overflowed when it copied the final charge into a signed 64-bit integer.
The new plug-in returns the exact 128-bit totals. The Python adapter uses Decimal128 for totals
that exceed signed 64-bit range. Q1 returned **11,016,932,248,183.655467** for the N/O group
and took 508.5 ms. The old plug-in entry point remains available.

SF100 contains 150 million orders with keys as large as 600 million.
Eight plans previously rejected any maximum above 134,217,728 and ran their fallback plans.
Seven now allocate from the smallest to the largest key, with bounds checks before converting
to a 32-bit index. Q18 retains the original key when it compacts matching orders.
The plans accept positive 32-bit order keys. Large gaps still consume memory in the dense maps.

To measure those eight changes, the [control](control/metal_optimized/results.json) ran the
same suite with the earlier Q1-only fix on top of `cc63993`. The unmodified revision could
not complete Q1. All eight used the fallback in the control and the fused plan in the final build.
Their combined time fell from **10.333 s to 6.251 s**, a reduction of
4.083 s (39.5%). The full suite took 25.4% less time. The 13 unchanged queries also took
6.7% less time, so some of the improvement may reflect run-to-run variation.

| Metal Arrow query set | Q1-only control | Final build | Control / final |
|---|---:|---:|---:|
| Eight previously falling back | 10.333 s | 6.251 s | 1.65× |
| Other 13 excluding Q1 | 6.880 s | 6.422 s | 1.07× |
| All 22 | 17.661 s | 13.181 s | 1.34× |

| Query | Fallback ms | Fused ms | Fallback / fused | Quixote ms | Quixote / fused |
|---|---:|---:|---:|---:|---:|
| Q4 | 526.2 | 304.8 | 1.73× | 766.5 | 2.52× |
| Q5 | 1,520.8 | 911.9 | 1.67× | 1,872.3 | 2.05× |
| Q7 | 1,463.0 | 995.3 | 1.47× | 2,028.1 | 2.04× |
| Q8 | 1,927.8 | 1,280.9 | 1.51× | 2,583.5 | 2.02× |
| Q9 | 2,457.6 | 1,536.6 | 1.60× | 3,293.9 | 2.14× |
| Q12 | 670.3 | 327.9 | 2.04× | 922.8 | 2.81× |
| Q18 | 663.9 | 308.1 | 2.15× | 1,025.6 | 3.33× |
| Q21 | 1,103.7 | 585.1 | 1.89× | 2,800.8 | 4.79× |

## Verification and timing

* DuckDB 1.5.5 generated the data and reference answers in a separate database. All engines
  read the same 22.64 GiB of Zstd Parquet with a 65,536-row group target and 600,037,902 line items.
  Q11 retains the fixed 0.0001 fraction. These are fixed-parameter queries, outside official
  TPC-H power and throughput testing.
* All four engines passed all 352 answer checks, including warm-ups. The harness checks row counts,
  ordering with ties and values. It allows relative or absolute tolerance of 1e−7 only on designated
  floating-point columns. The 88 final Metal Arrow executions used fused plans. The 66 timed
  executions recorded 585 GPU dispatches. The fused plans also perform CPU work.
* One fresh process ran at a time with a 16-thread setting. Query time includes input reads and
  Arrow output. It excludes setup and validation. Quixote and Polars used the upstream plans.
  DuckDB ran SQL over Parquet views. Metal Arrow used its specialized TPC-H plans.
* The [preliminary Metal run](preliminary/results.json) took 9.640 s.
  It preceded a Q9 guard for oversized supplier lists and an extension of the Decimal128 check to
  all Q1 totals. The timing difference between the preliminary and final runs also affected unchanged
  queries. The four-engine comparison uses only the final build. Each run is reported separately.
* Metal Arrow used an 80 GiB context limit, Quixote a 16 GiB runtime limit and 8 GiB per query.
  DuckDB and Polars used their default memory policies. The results describe these configurations
  on one Mac. A single consecutive run per engine cannot establish variability across sessions.

## Background load in run order

Before each process, six five-second samples had to average at least 90% CPU idle, each at least 85%.
During each run, other processes had to average at most 10% CPU use with a peak of at most 20%
in intervals of one second or more. All passed. System swap was zero at the start and end of each
run. Process RSS sampled every two seconds can miss peaks and GPU allocations. The monitor does
not measure thermal throttling or unrelated GPU work.

| Run | Prior idle | Mean other CPU | Peak other CPU | Sampled peak RSS |
|---|---:|---:|---:|---:|
| [Preliminary Metal Arrow](preliminary/load.json) | 93.9% | 4.1% | 6.2% | 36.7 GiB |
| [Quixote plans](quixote/load.json) | 94.2% | 4.5% | 17.0% | 4.0 GiB |
| [DuckDB SQL](duckdb/load.json) | 92.5% | 4.5% | 12.8% | 11.0 GiB |
| [Polars plans](polars/load.json) | 92.6% | 4.2% | 9.5% | 11.3 GiB |
| [Q1-only control](control/metal_optimized/load.json) | 94.4% | 4.2% | 6.9% | 46.3 GiB |
| [Final Metal Arrow](metal_optimized/load.json) | 94.8% | 4.4% | 6.0% | 39.4 GiB |

[Build and reference checksums](build.json) · [Reproduction instructions](../../tpch/README.md#compare-four-engines-at-sf100)
