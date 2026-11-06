# Faster input import for the fused Polars star query on Apple M4 Max

Optimized fusion beat the materialized PR #9 pipeline and one optimized stock Polars query in **all 30 matched repeat blocks on each version** across two schedules. In the 20-block primary run, the 16.8M-row query took **11.99 ms on Polars 1.3.0** and **12.24 ms on 1.44.2**, including the full 304 MB input snapshot. PR #9 took 17.86 ms and 16.20 ms. First-use medians were 69.19 ms and 70.98 ms, close to the original fused implementation. These results cover ordinary frames on one M4 Max.

## End-to-end results

Each primary cell contains 20 independently timed processes. Times are milliseconds through the final sorted Polars DataFrame. P95 is nearest-rank. Peak memory is the highest lifetime process footprint through the result, including setup and any warm-up.

| Polars | Execution | First median ms | First p95 ms | Repeat median ms | Repeat p95 ms | Peak GiB first / repeat |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | Stock optimized lazy | 129.26 | 139.98 | 124.64 | 130.99 | 0.907 / 0.910 |
| 1.3.0 | Stock eager | 121.06 | 128.02 | 119.56 | 127.67 | 0.763 / 0.947 |
| 1.3.0 | PR #9 materialized Metal | 83.72 | 91.60 | 17.86 | 22.51 | 1.033 / 1.033 |
| 1.3.0 | PR #10 fused Metal | 70.27 | 75.90 | 18.48 | 21.39 | 0.843 / 0.844 |
| 1.3.0 | Optimized fused Metal | 69.19 | 76.64 | 11.99 | 13.01 | 0.843 / 0.845 |
| 1.44.2 | Stock optimized lazy | 106.93 | 112.69 | 103.34 | 109.52 | 0.781 / 1.000 |
| 1.44.2 | Stock eager | 106.54 | 111.71 | 103.47 | 112.52 | 0.783 / 1.049 |
| 1.44.2 | PR #9 materialized Metal | 83.55 | 90.78 | 16.20 | 21.20 | 1.039 / 1.041 |
| 1.44.2 | PR #10 fused Metal | 70.84 | 75.76 | 18.44 | 21.18 | 0.852 / 0.851 |
| 1.44.2 | Optimized fused Metal | 70.98 | 77.56 | 12.24 | 13.08 | 0.849 / 0.851 |

Against PR #9, the optimized path won **20/20 repeat blocks on each wheel**, with median speedups of **1.49× on 1.3.0 and 1.32× on 1.44.2**. It also beat both stock modes in every repeat block. Against one optimized lazy query, repeat speedups were **10.39× and 8.44×**. The direct import comparison against PR #10 saved **6.48 ms and 6.20 ms** per repeat and won all 20 blocks on each wheel.

First use also beat PR #9 and both stock modes in 20/20 blocks per wheel. Against PR #10, first-use times were close. The optimized import won 10/20 first-use blocks on 1.3.0 and 8/20 on 1.44.2. [Primary samples and source fingerprints](m4-max-2026-11-06-fused-import.json.gz)

## Input import

These medians come from three separately instrumented fresh-process profiles and three warmed replays per version and route. The first input-import column includes importing the buffers into the new context. The preceding adapter import and context initialization also count toward the end-to-end first-use time. The warm measurements start after one completed query and its oracle check.

| Polars | PR #10 first import ms | Optimized first import ms | PR #10 warm import ms | Optimized warm import ms | Warm import speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 16.36 | 16.36 | 14.07 | 6.87 | 2.05× |
| 1.44.2 | 15.89 | 16.27 | 13.16 | 6.66 | 1.98× |

The existing Python bytecode in the reference checkouts affected early first-use comparisons. In one pilot, importing the candidate adapter took about 8 ms while the previously compiled PR #10 adapter took about 1.5 ms. The runner now precompiles every compared adapter before starting any workers. A smoke check then measured 1.27 ms for each. All end-to-end times reported here use the corrected protocol and charge runtime adapter import. Earlier screening timings are excluded.

## Independent confirmation

A new 10-block schedule used fresh processes and a different randomized order. The optimized path again beat PR #9 in every repeat block on each version. Median timings follow. [Confirmation samples](m4-max-2026-11-06-fused-import-confirmation.json.gz)

| Polars | Run | Stock lazy ms | PR #9 ms | Optimized fused ms | Wins vs PR #9 | Wins vs stock |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | First use | 133.18 | 86.23 | 72.82 | 10/10 | 10/10 |
| 1.3.0 | Repeat | 127.18 | 17.06 | 10.49 | 10/10 | 10/10 |
| 1.44.2 | First use | 110.13 | 86.97 | 74.97 | 10/10 | 10/10 |
| 1.44.2 | Repeat | 104.67 | 15.98 | 12.31 | 10/10 | 10/10 |

## Fresh versus reused destinations

A separate six-block comparison tested parallel copying on every qualifying allocation against the final policy of parallel copying only into reused allocations. Both arms had identical bytecode preparation and kept the same snapshot, validation and GPU execution semantics. Each cell below gives median milliseconds for a complete verified query. [Copy-policy samples](m4-max-2026-11-06-fused-import-copy-policy.json.gz)

| Polars | Policy | First use ms | Repeat ms |
|---|---|---:|---:|
| 1.3.0 | Parallel for all large destinations | 72.24 | 11.29 |
| 1.3.0 | Parallel for reused destinations | 69.94 | 12.26 |
| 1.44.2 | Parallel for all large destinations | 74.84 | 11.53 |
| 1.44.2 | Parallel for reused destinations | 70.55 | 10.70 |

Keeping the serial copy for fresh buffers lowered first-use end-to-end medians on both versions. First-use input-import profiles fell from 18.29 to 16.52 ms on 1.3.0 and from 17.54 to 16.72 ms on 1.44.2. Both policies use parallel copying for the large buffers reused in the repeat regime.

## What changed in the import

Each fused call still validates the four projected Int64 columns, owns its snapshots and rebuilds the unique dimension index. For a Metal-bound values buffer of at least 8 MiB, the native importer divides the copy into up to 12 disjoint ranges when the destination allocation comes from the idle Metal buffer cache. It copies into freshly allocated destinations on the calling thread. The allocator returns the source of the actual destination on each successful allocation. It waits for every range before releasing the Arrow producer or making the buffer available to the GPU. Smaller chunks use the existing copy. A nonblocking, process-wide slot limits concurrent parallel copies. A caller using the previous native library uses its serial importer. [Native copy implementation](../../../src/runtime/metal_storage.cpp) · [Arrow import and ownership](../../../src/column/column.cpp)

The fixture has sixteen independently cut chunks across the four columns. Eight fact value chunks are large enough for parallel copying when their destinations are reused, covering 256 MiB. The dimension contributes 32 MiB of smaller value chunks. The amount validity buffers add 2,097,154 bytes. Both fused builds copied **304,087,042 bytes per measured query**, and both used one dimension-build dispatch and one fused fact scan. A repeated query reuses the original source frames and pays for fresh validated snapshots. Tests also mutate values and sliced bitmaps between calls, retain the old result and check the exact copied-byte receipts. [Regression tests](../../../tests/polars/test_fused_star.py)

## Benchmark and correctness

The primary comparison used 20 randomized blocks and five modes on Polars 1.3.0 and 1.44.2. Each block ran independent first-use and repeat processes for stock optimized lazy, stock eager, PR #9 with intermediate frames, PR #10 with the original fused import, and the optimized fused build. A second schedule with a different seed used 10 blocks for the candidate, PR #9 and stock optimized lazy. Both references ran from their own checkouts and their exact previously benchmarked native libraries. [PR #9 benchmark](m4-max-2026-11-06-grouped-star.md) · [PR #10 benchmark](m4-max-2026-11-06-fused-star.md)

Every timer starts with ordinary Polars fact and dimension DataFrames and stops after the sorted grouped result is available as a Polars DataFrame. First use includes Python adapter import, native context creation, input import, dimension validation, GPU work, waits, export and the final sort. The repeated regime executes the full query once, drops its result, then times the next call on the same source frames. Process startup, generating the frames and checking the result run outside the timer. OS and driver caches can carry across workers. [Workload manifest](../../workloads/polars-relational-star.json) · [Runner](../../polars_relational/baseline.py)

All 520 primary and confirmation results matched the independent oracle, including schema, order and the complete result digest. The 16,777,216-row fact table and 2,097,152-row dimension yielded 8,116,520 qualifying facts and 129 groups. The null-region result retained **902,452 rows, 902,452 valid amounts and 1,848,307,749 revenue**. Both Polars versions also matched the oracle at 257, 1,048,576 and 67,108,864 fact rows. [Oracle](../../polars_relational/fixture.py)

## Reproduce

Use the [two pinned Polars environments](m4-max-2026-11-06-stock.md#reproduce). The measurements used an Apple M4 Max with 128 GiB, macOS 26.6.2, Python 3.13.3, PyArrow 20.0.0, NumPy 2.5.2, UInt32 Polars indices and 16 Polars workers. The raw files include source, binary and wheel fingerprints.

```sh
git worktree add --detach .build/star-pr9 5d508af
git worktree add --detach .build/star-pr10 3c106b4
cmake -S .build/star-pr9 -B .build/star-pr9-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON
cmake -S .build/star-pr10 -B .build/star-pr10-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON
cmake -S . -B .build/star-import-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON
for build in star-pr9-metal star-pr10-metal star-import-metal; do
  cmake --build ".build/$build" --target macore -j 8
done

run_star() {
  python3 -B -m bench.polars_relational.baseline \
    --python .build/star-pl130/bin/python --python .build/star-pl1442/bin/python \
    --workloads star --size 16M --threads 16 --host "Apple M4 Max, 128 GiB" \
    --library .build/star-import-metal/libmetalarrow.dylib \
    --reference-tree .build/star-pr9 --reference-library .build/star-pr9-metal/libmetalarrow.dylib "$@"
}
run_star --modes lazy eager gpu previous-fused fused \
  --fused-reference-tree .build/star-pr10 --fused-reference-library .build/star-pr10-metal/libmetalarrow.dylib \
  --blocks 20 --seed 20261106 --out .build/fused-import.json.gz
run_star --modes lazy gpu fused --blocks 10 --seed 20261107 --out .build/fused-import-confirmation.json.gz
```

To reproduce the six-block copy-policy comparison, build the intermediate commit and run the two fused workers with the same input, thread count and two Python environments as above.

```sh
git worktree add --detach .build/star-parallel 6d072f1
cmake -S .build/star-parallel -B .build/star-parallel-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON
cmake --build .build/star-parallel-metal --target macore -j 8
python3 -B -m bench.polars_relational.baseline \
  --python .build/star-pl130/bin/python --python .build/star-pl1442/bin/python \
  --workloads star --size 16M --threads 16 --modes previous-fused fused \
  --library .build/star-import-metal/libmetalarrow.dylib \
  --fused-reference-tree .build/star-parallel --fused-reference-library .build/star-parallel-metal/libmetalarrow.dylib \
  --blocks 6 --seed 20261108 --host "Apple M4 Max, 128 GiB" --out .build/fused-import-copy-policy.json.gz
```
