# SF10 after integrating the fused Metal Arrow plans

**Metal Arrow won all 22 queries in each of four quiet comparisons** against
Quixote 0.5.1’s hand-written plans on an M4 Max. Pooling all 28 timed samples
per query and engine gives **0.852 s for Metal Arrow and 2.519 s for Quixote**.
Metal Arrow used 66.2% less time.

![Suite times and query speedups on December 22](comparison.png)

## Consistency across runs

| Schedule and round | Metal Arrow | Quixote plans | Speedup | Metal wins | Other CPU, mean |
|---|---:|---:|---:|---:|---:|
| Interleaved 1 | 0.858 s | 2.491 s | 2.90× | 22/22 | 4.93% |
| Consecutive 1 | 0.827 s | 2.569 s | 3.11× | 22/22 | 4.09% |
| Interleaved 2 | 0.844 s | 2.422 s | 2.87× | 22/22 | 3.96% |
| Consecutive 2 | 1.087 s | 2.688 s | 2.47× | 22/22 | 4.43% |

A suite time is the sum of 22 query medians. Speedup divides Quixote time
by Metal Arrow time. The largest pooled advantage was Q21 at 5.86× (37.2 ms vs 218.2 ms).
The smallest was Q22 at 1.46× (19.1 ms vs 27.9 ms). Per-query wins compare unrounded medians,
so they do not imply that every individual trial was faster.

The interleaved schedule rotates which engine runs first after every trial.
The consecutive schedule runs one whole suite at a time. The engine list
started with Metal Arrow in round 1 and Quixote in round 2. Each of the four
runs passed the CPU checks on the first attempt. The monitor required 30
seconds averaging at least 90% idle before starting. During each attempt,
other CPU use had to average at most 10% and peak at most 20% in intervals
of at least one second. This check cannot rule out thermal variation or
unrelated GPU use.

[Individual totals and CPU loads](rounds.csv) · [Query medians](queries.csv) ·
[Round 1](round1/) · [Round 2](round2/) · [Build and checksums](build.json)

## Coverage

* The test used the same warm SF10 Zstd Parquet files for both engines,
  including 59,986,052 line items. Each worker kept its context or session
  open. Query time includes reading input and materializing the result.
  Answer checks and one warm-up per query were outside the measured times.
* The runner checked all 1,408 executions including warm-ups against the
  stored DuckDB answers. All 704 Metal Arrow calls used the fused query
  entry points. Each timed call recorded Metal dispatches. The entry points
  combine CPU work with GPU work and may decode individual pages on the CPU.
* The integrated code fixes missed comment groups in Q13, zero-revenue
  groups in Q3 and Q10, and concurrent membership updates in Q22.
  The public reader shares main’s Unicode prefix and full-range calendar
  conversions across both transform spellings. Separate checks covered
  the original synthetic failures, nine full SF10 columns against PyArrow,
  and all 22 ordinary scan plans at SF1 and SF10.
* The [December 16 study](../tpch-q6-q13-sf10-m4-max-2026-12-16/README.md)
  saw four wins in six comparisons. Its engine mix, timing and plans differed.
  This result applies to the benchmark’s specialized plans and tested data
  on this Mac. It is an unofficial TPC-H comparison.

## Reproduce

Use revision `2568f33` with the [build and data preparation instructions](../../tpch/README.md).
Use a fresh output directory. The Python environment needs psutil as well as
the benchmark dependencies.

```sh
python -m bench.tpch.idle .build/tpch/sf10 --out .build/tpch/neon-quiet \
    --threads 16 --engines metal_optimized quixote --repeats 7
```

Each accepted attempt stores its engine reports, load measurements and
verification log. To reproduce the pooled total, concatenate the four
arrays of seven measured times for each query, take the median of each
28-element array, then add those 22 medians.
