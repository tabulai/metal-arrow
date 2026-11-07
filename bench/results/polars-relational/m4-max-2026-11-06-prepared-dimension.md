# Reusing a prepared dimension across fresh Polars fact frames

On an Apple M4 Max, preparing a 2.1M-row dimension and running one fused query on a fresh 16.8M-row fact frame took **77.82 ms on Polars 1.3.0** and **78.93 ms on 1.44.2**, including adapter startup and preparation. Prepared Metal beat stock starting at one frame in every matched block. It also had a lower cumulative median than PR #11 starting at one frame on both wheels in both schedules. The first frame alone was a close comparison with PR #11. Across the 30 blocks it won 21 times on 1.3.0 and 17 times on 1.44.2.

For a more repeatable crossover against PR #11, prepared Metal first won at least 90% of blocks **in each schedule**, and continued to do so at every larger measured count, at **three frames on 1.3.0 and eight frames on 1.44.2**. At eight frames it won **29/30** and **30/30** respectively. Primary eight-frame medians were **132.54 vs 144.44 ms** and **134.98 vs 144.88 ms**, a 1.09× and 1.07× speedup over PR #11. Against stock they were 8.25× and 6.34×.

## Cumulative time from a cold process

Each cell is a median in milliseconds from before preparation through the requested number of sorted results. The final two columns compare times within matched blocks. [All 20-block primary samples](m4-max-2026-11-06-prepared-dimension.json.gz)

| Polars | Fresh frames | Prepared Metal ms | PR #11 ms | Stock lazy ms | Wins vs PR #11 | Wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 77.82 | 79.73 | 144.43 | 13/20 | 20/20 |
| 1.3.0 | 2 | 87.32 | 93.22 | 276.89 | 15/20 | 20/20 |
| 1.3.0 | 3 | 95.91 | 102.00 | 408.65 | 18/20 | 20/20 |
| 1.3.0 | 4 | 102.95 | 109.85 | 539.72 | 19/20 | 20/20 |
| 1.3.0 | 5 | 109.94 | 119.15 | 670.25 | 19/20 | 20/20 |
| 1.3.0 | 6 | 116.07 | 126.63 | 811.86 | 19/20 | 20/20 |
| 1.3.0 | 7 | 123.80 | 135.14 | 948.41 | 19/20 | 20/20 |
| 1.3.0 | 8 | 132.54 | 144.44 | 1093.12 | 19/20 | 20/20 |
| 1.44.2 | 1 | 78.93 | 81.23 | 115.23 | 13/20 | 20/20 |
| 1.44.2 | 2 | 89.17 | 95.40 | 222.37 | 17/20 | 20/20 |
| 1.44.2 | 3 | 96.85 | 104.33 | 324.84 | 17/20 | 20/20 |
| 1.44.2 | 4 | 104.90 | 112.80 | 429.27 | 18/20 | 20/20 |
| 1.44.2 | 5 | 111.68 | 120.12 | 534.06 | 18/20 | 20/20 |
| 1.44.2 | 6 | 118.22 | 127.79 | 640.59 | 19/20 | 20/20 |
| 1.44.2 | 7 | 126.83 | 135.93 | 751.11 | 19/20 | 20/20 |
| 1.44.2 | 8 | 134.98 | 144.88 | 855.38 | 20/20 | 20/20 |

## Confirmation with different fact data

Changing the run order and the data for frames two through eight reproduced the one-frame median crossover against both comparators. The first frame on Polars 1.44.2 shows why the median and paired counts are both useful. The prepared median was 1.12 ms faster than PR #11, while PR #11 won six of the ten matched first-frame comparisons. At eight frames, prepared Metal won all ten on each version. [All 10-block confirmation samples](m4-max-2026-11-06-prepared-dimension-confirmation.json.gz)

| Polars | Fresh frames | Prepared Metal ms | PR #11 ms | Stock lazy ms | Wins vs PR #11 | Wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 75.68 | 80.13 | 146.70 | 8/10 | 10/10 |
| 1.3.0 | 2 | 85.60 | 93.57 | 278.34 | 9/10 | 10/10 |
| 1.3.0 | 4 | 100.86 | 111.90 | 539.19 | 10/10 | 10/10 |
| 1.3.0 | 8 | 128.54 | 143.04 | 1090.95 | 10/10 | 10/10 |
| 1.44.2 | 1 | 81.67 | 82.79 | 115.34 | 4/10 | 10/10 |
| 1.44.2 | 2 | 91.59 | 96.10 | 221.46 | 5/10 | 10/10 |
| 1.44.2 | 4 | 108.76 | 113.08 | 428.75 | 7/10 | 10/10 |
| 1.44.2 | 8 | 138.91 | 148.61 | 853.55 | 10/10 | 10/10 |

## What reuse saves

For this dimension, preparation copies 33,554,432 bytes (32 MiB) and submits one GPU dispatch to validate keys and build the lookup. The handle owns **40.17 MiB** while live, including the key and region snapshots, index, chunk tables and allocation rounding. Each fresh fact frame still contributes **270,532,610 copied bytes** and one fused scan. At eight frames, the prototype copied 2,197,815,312 bytes and used 9 dispatches. PR #11 copied 2,432,696,336 bytes and used 16 dispatches. The saved 224 MiB and seven index builds accrue from frame two onward. The first query does the same amount of logical copying and submits two dispatches across preparation and execution.

Primary medians below separate setup from query execution. For later facts, each process contributes the median of its seven post-first queries. The cumulative comparison above uses the actual elapsed time of each complete sequence.

| Polars | Adapter and context ms | Dimension preparation ms | First fresh fact after preparation ms | Later fact, prepared ms | Later fact, PR #11 ms | Later fact, stock ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 35.73 | 16.05 | 25.87 | 7.76 | 8.93 | 132.38 |
| 1.44.2 | 35.62 | 16.24 | 26.51 | 7.99 | 9.00 | 104.61 |

Both Polars versions released all live native-owned bytes once the result and handle were released in the separate memory check. The context kept idle allocations in its buffer cache. Explicit handle close took a median of 0.014 ms on 1.3.0 and 0.012 ms on 1.44.2 in the primary run. These measurements use ordinary mutable inputs and the dense-key workload. The API also supports unique sparse signed keys and nullable regions, with separate correctness tests for the sorted lookup and grouping retries. [Python adapter](../../../python/metal_arrow/polars.py) · [Metal lookup and scan](../../../src/runtime/gpu_relational_join.cpp) · [Snapshot and reuse tests](../../../tests/polars/test_prepared_dimension.py)

## Smaller fact frames

A separate 10-block size control used 1,048,576 fresh fact rows and a 131,072-row dimension, with one to sixteen queries per process. Here the upfront cost mattered more. The sustained median crossover against stock was **10 frames on Polars 1.3.0** (63.30 ms prepared vs 65.23 ms stock) and **11 frames on 1.44.2** (63.80 vs 68.31 ms). Against PR #11 the corresponding counts were **seven** and **one**. At those PR #11 crossovers, the prepared path won six of ten blocks on each wheel. All three arms used the same cold start boundary as the larger benchmark. [All 1M-row samples and prefix medians](m4-max-2026-11-06-prepared-dimension-1m.json.gz)

| Polars | Fresh frames | Prepared Metal ms | PR #11 ms | Stock lazy ms | Wins vs PR #11 | Wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 50.79 | 48.47 | 8.65 | 3/10 | 0/10 |
| 1.3.0 | 4 | 55.21 | 54.27 | 28.50 | 4/10 | 0/10 |
| 1.3.0 | 8 | 60.92 | 61.50 | 53.03 | 7/10 | 0/10 |
| 1.3.0 | 16 | 70.61 | 76.48 | 102.31 | 10/10 | 10/10 |
| 1.44.2 | 1 | 49.69 | 51.10 | 8.45 | 6/10 | 0/10 |
| 1.44.2 | 4 | 53.86 | 56.33 | 27.32 | 6/10 | 0/10 |
| 1.44.2 | 8 | 60.00 | 62.28 | 50.83 | 7/10 | 0/10 |
| 1.44.2 | 16 | 72.65 | 78.12 | 97.95 | 9/10 | 10/10 |

## What the clock includes

The binding case uses one shuffled dimension with 2,097,152 unique Int64 keys and 128 regions. Each incoming fact frame has 16,777,216 rows, independently chunked keys and amounts, missing amounts and unmatched keys. Each query filters `amount > 0`, left joins on `customer_id`, computes row count, non-null amount count and sum by nullable region, and returns a Polars DataFrame sorted by region with null last. Stock constructs and collects one optimized lazy query for each arriving frame. PR #11 calls its ordinary fused API on each frame and the same dimension. The prototype calls `prepare_dimension` once, then calls the handle on each frame.

Each matched block runs the six combinations of version and implementation serially in randomized order, each in a fresh process. All eight ordinary fact frames and the dimension already exist when the timer starts. Successive fact frames have distinct contents and disjoint value and validity buffers. Each worker keeps the small result frames until the timed sequence ends. The clock for query count *k* starts before adapter import, Metal context initialization and dimension preparation and ends when the *k*th sorted result is available. It includes all fact imports, index work, GPU waits, result export and sorting. Interpreter startup, generating input frames, oracle work and final handle disposal are outside this interval. System and driver caches can carry across processes. All compared adapters have precompiled Python bytecode.

The primary schedule has 20 blocks. The 10-block confirmation changes both the randomized run order and the fact generator seed after the first frame. All three implementations see the same sequence within a schedule. Each worker checks every ordered row and exact dtype against an independently computed NumPy oracle after timing. Across the two 16M schedules and the 1M control, all 2,400 timed results matched. Adding each process’s measured final close time to its cumulative times preserves every reported median crossover. The first 16M frame also matches the frozen PR #11 input and result digests. It yields 129 groups, including a null region with 902,452 rows, 902,452 valid amounts and 1,848,307,749 revenue. Later frames have their own input and output hashes in the raw files.

The measured crossover is the smallest *k* at which the prepared median is lower than the comparator median and stays lower through the largest measured *k*. Matched wins count individual blocks in which the prepared cumulative time is lower. A median crossover can precede a consistent win across blocks. [Runner](../../polars_relational/prepared_dimension.py) · [Fixture and oracle](../../polars_relational/fixture.py) · [PR #11 reference measurements](m4-max-2026-11-06-fused-import.md)

## Reproduce

The host was an Apple M4 Max with 128 GiB of unified memory on macOS 26.6.2. Both wheels used 16 Polars threads, UInt32 indices, Python 3.13.3, PyArrow 20.0.0 and NumPy 2.5.2. The PR #11 reference ran from commit `3462b463ac56824513a2247923e0abcfd26a68ca` with the same library SHA-256 as its published benchmark. The raw files include the engine and benchmark sources' fingerprints and the packages' wheel-record hashes. [Environment setup](m4-max-2026-11-06-stock.md#reproduce)

```sh
git worktree add --detach .build/star-pr11 3462b463ac56824513a2247923e0abcfd26a68ca
cmake -S .build/star-pr11 -B .build/star-pr11-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON
cmake -S . -B .build/star-prepared-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON
cmake --build .build/star-pr11-metal --target macore -j 8
cmake --build .build/star-prepared-metal --target macore -j 8

run_prepared() {
  python3 -B -m bench.polars_relational.prepared_dimension \
    --python .build/star-pl130/bin/python --python .build/star-pl1442/bin/python \
    --library .build/star-prepared-metal/libmetalarrow.dylib \
    --reference-tree .build/star-pr11 --reference-library .build/star-pr11-metal/libmetalarrow.dylib \
    --threads 16 --host 'Apple M4 Max, 128 GiB' "$@"
}
run_prepared --size 16M --batches 8 --blocks 20 --out .build/prepared-primary.json.gz
run_prepared --size 16M --batches 8 --blocks 10 --seed 20261107 --fact-seed 20261109 \
  --out .build/prepared-confirmation.json.gz
run_prepared --size 1M --batches 16 --blocks 10 --seed 20261110 --out .build/prepared-1m.json.gz
```
