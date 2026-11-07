# Direct snapshots of mutable facts in the fused Polars star query

With dimension preparation and adapter startup included, the optimized snapshot overtook stock Polars at **nine fresh 1M-row frames** on Polars 1.3.0 and 1.44.2 in both the primary and confirmation runs. PR #13 took **ten** on the same inputs. For sixteen frames the primary medians were 62.82 versus 69.76 ms on 1.3.0 and 62.27 versus 69.16 ms on 1.44.2 (optimized versus PR #13). Stock completed those sequences in 100.65 and 98.66 ms respectively.

At **16M rows**, the optimized query beat stock on the **first frame** and at every prefix through eight frames in all 30 matched blocks per version across the primary and confirmation runs. Primary first-result medians were **69.27 / 74.91 / 141.27 ms** on 1.3.0 and **69.96 / 76.81 / 113.09 ms** on 1.44.2 (optimized / PR #13 / stock). The median also beat PR #13 from frame one on both wheels in both runs. First-frame paired wins against PR #13 were 14/20 and 17/20 in the primary run. At eight frames the optimized median was 6.6% and 9.7% lower than PR #13 on the respective versions.

The 32-frame 1M run put the median crossover against PR #13 at frame **eight** on 1.3.0 and **one** on 1.44.2. At the final frame the optimized path won **20/20** and **17/20** paired blocks respectively. The sustained 90% paired-win threshold was reached at frame 24 on 1.3.0. The final 85% win rate on 1.44.2 fell short of that threshold. Against stock the nine-frame crossover held on both versions.

## How many fresh fact frames repay startup and dimension preparation?

The first entry in each comparison is the earliest frame count with a sustained lower cumulative median. The adjacent column requires a win in at least 90% of matched blocks at every remaining count. A dash means the schedule ended before reaching that threshold. The primary runs used 20 blocks per version, the confirmations used 10, and the extended 1M run used 20.

| Fact rows | Schedule | Polars | vs PR #13, median | vs PR #13, ≥90% wins | vs stock, median | vs stock, ≥90% wins |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1M | Primary | 1.3.0 | 1 | — | 9 | 10 |
| 1M | Primary | 1.44.2 | 1 | 12 | 9 | 10 |
| 16M | Primary | 1.3.0 | 1 | — | 1 | 1 |
| 16M | Primary | 1.44.2 | 1 | 2 | 1 | 1 |
| 1M | Confirmation | 1.3.0 | 1 | 15 | 9 | 10 |
| 1M | Confirmation | 1.44.2 | 1 | — | 9 | 11 |
| 16M | Confirmation | 1.3.0 | 1 | 3 | 1 | 1 |
| 16M | Confirmation | 1.44.2 | 1 | 1 | 1 | 1 |
| 1M | Extended | 1.3.0 | 8 | 24 | 9 | 10 |
| 1M | Extended | 1.44.2 | 1 | — | 9 | 10 |

On the same ordinary 1M frames, the median crossover against stock for **each** Metal path was as follows.

| 1M schedule | 1.3.0 PR #13 → optimized | 1.44.2 PR #13 → optimized |
| --- | ---: | ---: |
| Primary (16 frames) | 10 → 9 | 10 → 9 |
| Confirmation (16 frames) | 10 → 9 | 10 → 9 |
| Extended (32 frames) | 9 → 9 | 10 → 9 |

## Cumulative time from cold startup

Each entry includes one fully sorted output for every frame through the indicated count. Wins compare the optimized path with each baseline in the same randomized block. [1M primary samples](m4-max-2026-11-06-direct-snapshot-1m.json.gz) · [16M primary samples](m4-max-2026-11-06-direct-snapshot-16m.json.gz)

| Fact rows | Polars | Frames | Optimized ms | PR #13 ms | Stock ms | Wins vs PR #13 | Wins vs stock |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | 1 | 46.77 | 47.78 | 8.48 | 12/20 | 0/20 |
| 1M | 1.3.0 | 4 | 50.48 | 52.16 | 27.72 | 14/20 | 0/20 |
| 1M | 1.3.0 | 8 | 54.31 | 56.60 | 51.37 | 17/20 | 6/20 |
| 1M | 1.3.0 | 16 | 62.82 | 69.76 | 100.65 | 16/20 | 20/20 |
| 1M | 1.44.2 | 1 | 46.14 | 47.65 | 8.42 | 13/20 | 0/20 |
| 1M | 1.44.2 | 4 | 49.66 | 51.92 | 27.19 | 15/20 | 0/20 |
| 1M | 1.44.2 | 8 | 54.15 | 56.90 | 51.17 | 15/20 | 2/20 |
| 1M | 1.44.2 | 16 | 62.27 | 69.16 | 98.66 | 20/20 | 20/20 |
| 16M | 1.3.0 | 1 | 69.27 | 74.91 | 141.27 | 14/20 | 20/20 |
| 16M | 1.3.0 | 4 | 91.62 | 99.43 | 531.57 | 16/20 | 20/20 |
| 16M | 1.3.0 | 8 | 119.12 | 127.57 | 1,074.86 | 16/20 | 20/20 |
| 16M | 1.44.2 | 1 | 69.96 | 76.81 | 113.09 | 17/20 | 20/20 |
| 16M | 1.44.2 | 4 | 91.45 | 101.32 | 426.86 | 18/20 | 20/20 |
| 16M | 1.44.2 | 8 | 118.67 | 131.36 | 853.68 | 18/20 | 20/20 |

The confirmation changed both the run order and the fact seed. The longer 1M run checked the smaller difference between the two Metal implementations over 32 fresh frames. [1M confirmation](m4-max-2026-11-06-direct-snapshot-1m-confirmation.json.gz) · [16M confirmation](m4-max-2026-11-06-direct-snapshot-16m-confirmation.json.gz) · [1M extended samples](m4-max-2026-11-06-direct-snapshot-1m-extended.json.gz)

| Fact rows | Polars | Frames | Optimized ms | PR #13 ms | Stock ms | Wins vs PR #13 | Wins vs stock |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | 16 | 64.31 | 70.74 | 103.00 | 9/10 | 10/10 |
| 1M | 1.44.2 | 16 | 63.67 | 69.28 | 99.27 | 8/10 | 10/10 |
| 16M | 1.3.0 | 8 | 117.13 | 126.81 | 1,074.52 | 9/10 | 10/10 |
| 16M | 1.44.2 | 8 | 116.27 | 129.98 | 850.39 | 10/10 | 10/10 |
| 1M | 1.3.0 | 32 | 81.01 | 90.80 | 200.66 | 20/20 | 20/20 |
| 1M | 1.44.2 | 32 | 83.26 | 91.70 | 197.25 | 17/20 | 20/20 |

## Cost of preparation and each later query

The first two timings are optimized Metal medians from the primary runs. The last three are full later-query medians, first summarized within each sequence and then across blocks. Each cumulative result above is taken directly from elapsed time in its process.

| Fact rows | Polars | Adapter + context ms | Dimension preparation ms | Later optimized fact ms | Later PR #13 fact ms | Later stock fact ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | 31.90 | 12.45 | 1.17 | 1.33 | 6.10 |
| 1M | 1.44.2 | 30.32 | 12.32 | 1.14 | 1.43 | 6.01 |
| 16M | 1.3.0 | 33.92 | 16.20 | 6.78 | 7.40 | 132.29 |
| 16M | 1.44.2 | 33.95 | 16.12 | 6.67 | 7.76 | 105.51 |

## Where the snapshot got faster

The prepared query now passes the Arrow chunks for each Int64 fact column to one native call. That call validates the chunks, copies their values directly into an owned Metal buffer and packs their validity bits into a single bitmap. Mutating the source after the snapshot completes cannot change the query's inputs. The caller must keep the source stable during the copy. Large copies use up to four parallel stripes on newly allocated pages and up to twelve on reused buffers. A source layout that would take more retained memory when packed, or a recognized native export, uses the existing per-chunk path.

A separate three-block profile times both columns from Polars export through native import. “Later” is the median of frames two through four within each block, then the median across blocks. The four-chunk fixture went from twelve native allocations per first fact frame to three (key values, amount values and amount validity). The later frames reuse those buffers and physically copy both columns anew. [Per-column profile samples](m4-max-2026-11-06-direct-snapshot-profile.json.gz) · [Profiler](../../polars_relational/snapshot_profile.py)

| Fact rows | Polars | First snapshot, PR #13 → optimized (ms) | Later snapshot, PR #13 → optimized (ms) |
| --- | --- | ---: | ---: |
| 1M | 1.3.0 | 1.004 → 0.850 | 0.304 → 0.227 |
| 1M | 1.44.2 | 1.094 → 0.763 | 0.320 → 0.237 |
| 16M | 1.3.0 | 15.371 → 9.053 | 5.374 → 4.784 |
| 16M | 1.44.2 | 16.836 → 9.003 | 5.230 → 4.602 |

The optimized path copied 16,908,288 bytes per 1M fact and 270,532,608 per 16M fact. Coalescing the nullable bitmap saved two tail bytes per frame compared with PR #13. The shared dimension adds 2,097,152 or 33,554,432 bytes once per sequence. Receipts verified two direct snapshots per fresh frame, zero borrowed fact bytes, one dimension index build per sequence and one fused scan per frame.

## Timing and workload

For each incoming ordinary Polars fact frame, the workload filters on `amount > 0`, left joins the shared customer dimension and aggregates row count, non-null amount count and Int64 sum by region, retaining the null-region group. It returns a materialized Polars DataFrame sorted by region with null last. Stock collects one optimized lazy query per fresh fact. Both Metal arms use the default prepared-dimension API and its ordinary snapshot mode. The fact columns come directly from mutable NumPy/Arrow-backed frames with four independent chunks per column. Each frame has different data and disjoint buffers. All source frames remain live through the sequence.

Each block runs all three engines on both wheels, one process at a time in randomized order. Each cumulative clock starts before the Python adapter import, native context creation and dimension snapshot/index build. It includes every fresh fact snapshot, GPU submission and wait, result export and final sort through the requested frame. Generating input frames, interpreter startup, oracle comparisons and final disposal of the prepared dimension are outside the timer. Both native adapters start with precompiled Python bytecode. The host operating system and driver may retain caches across workers.

The 1M workload uses 1,048,576 fact rows and 131,072 dimension rows. The 16M workload uses 16,777,216 fact rows and 2,097,152 dimension rows. Both use the same deterministic first fact as PR #13. Later facts come from independent allocations with deterministic new draws. The confirmation changes the run order and fact seed. Every result is compared to an independent NumPy oracle in full, including schema, sorted rows and nulls. The first 16M result includes a null region with 902,452 rows, 902,452 valid amounts and revenue of 1,848,307,749. [Fixture and oracle](../../polars_relational/fixture.py) · [Break-even runner](../../polars_relational/prepared_dimension.py) · [PR #13 benchmark](m4-max-2026-11-06-zero-copy-facts.md)

The median break-even is the earliest measured count with a lower cumulative median than the comparator at that count and all larger counts in the schedule. The 90% column applies the same rule to the fraction of wins within matched blocks. All comparisons use elapsed time from cold startup. Stage profiles run separately from the break-even measurements.

The timed schedules produced 8,160 sorted results across 480 processes. Every result matched its NumPy oracle, including the null-region group. The separate import profile verified another 96 results. Measurements cover this four-chunk Int64 workload on one M4 Max.

## Reproduce

The Apple M4 Max has 128 GiB of unified memory. The experiment uses macOS 26.6.2, 16 Polars threads, UInt32 indices, Python 3.13.3, PyArrow 20.0.0 and NumPy 2.5.2. PR #13 runs from commit `d2f661aabb77365cc0d175525f2f1eccccaf624f` and the same native library, verified against the SHA-256 fingerprint in its report. The optimized build uses commit `15f820432ec437b82b2087a1a4bc52f19d8fef1a`. Raw results contain both builds' source and binary fingerprints, the wheel fingerprints, all per-frame measurements and oracle hashes. [Environment setup](m4-max-2026-11-06-stock.md#reproduce)

Run these commands from a checkout of the optimized implementation commit to reproduce the archived runner and adapter fingerprints.

```sh
git worktree add --detach .build/star-pr13 d2f661aabb77365cc0d175525f2f1eccccaf624f
cmake -S .build/star-pr13 -B .build/star-pr13-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON
cmake -S . -B .build/star-direct-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON
cmake --build .build/star-pr13-metal --target macore -j 8
cmake --build .build/star-direct-metal --target macore -j 8
run_direct() {
  python3 -B -m bench.polars_relational.prepared_dimension \
    --python .build/star-pl130/bin/python --python .build/star-pl1442/bin/python \
    --library .build/star-direct-metal/libmetalarrow.dylib --reference-tree .build/star-pr13 \
    --reference-library .build/star-pr13-metal/libmetalarrow.dylib --threads 16 \
    --host 'Apple M4 Max, 128 GiB' --fact-import direct "$@"
}
run_direct --size 1M --batches 16 --blocks 20 --seed 20261110 --out .build/direct-1m.json.gz
run_direct --size 16M --batches 8 --blocks 20 --seed 20261106 --out .build/direct-16m.json.gz
run_direct --size 1M --batches 16 --blocks 10 --seed 20261111 --fact-seed 20261109 --out .build/direct-1m-confirmation.json.gz
run_direct --size 16M --batches 8 --blocks 10 --seed 20261107 --fact-seed 20261109 --out .build/direct-16m-confirmation.json.gz
run_direct --size 1M --batches 32 --blocks 20 --seed 20261112 --fact-seed 20261109 --out .build/direct-1m-extended.json.gz

python3 -B -m bench.polars_relational.snapshot_profile \
  --python .build/star-pl130/bin/python --python .build/star-pl1442/bin/python \
  --build pr13 .build/star-pr13 .build/star-pr13-metal/libmetalarrow.dylib \
  --build direct_snapshot . .build/star-direct-metal/libmetalarrow.dylib \
  --blocks 3 --batches 4 --threads 16 --out .build/direct-profile.json.gz
```
