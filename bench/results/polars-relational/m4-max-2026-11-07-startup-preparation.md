# Metal startup and dimension preparation for fresh Polars fact frames

**The 1M median crossover against stock Polars was five fresh fact frames on both versions**, including Python adapter startup, native context creation and dimension preparation. In the primary run PR #14 crossed at nine frames. The confirmation reproduced the five-frame median crossover. PR #14 crossed at eight frames on 1.3.0 and nine on 1.44.2 in that second schedule. The stricter 90% paired-win threshold was five frames in the primary run on both wheels, then five on 1.3.0 and six on 1.44.2 in the confirmation. At frame six, the confirmation beat stock in all ten blocks on both versions.

First-result medians at 1M fell from **46.37 to 27.84 ms** on Polars 1.3.0 and from **45.97 to 28.30 ms** on 1.44.2 in the primary run. At five frames the optimized cumulative medians were **32.57 / 32.98 ms**, compared with **51.25 / 50.75 ms** for PR #14 and **34.55 / 34.27 ms** for stock.

At 16M, the primary first-result medians were **49.28 / 49.19 ms** for optimized Metal, **67.88 / 65.55 ms** for PR #14 and **143.52 / 116.81 ms** for stock (Polars 1.3.0 / 1.44.2). The optimized path won all 30 matched blocks per version across the primary and confirmation runs against both baselines, from frame one through eight.

## Break-even including startup and dimension preparation

The table compares when each Metal build's cumulative median overtook stock Polars. A crossover must hold at every subsequent frame count in that schedule. The primary and confirmation sequences run through sixteen fresh frames at 1M and eight at 16M.

| Fact rows | Schedule | Polars | PR #14 frames | Optimized frames |
| --- | --- | --- | ---: | ---: |
| 1M | Primary | 1.3.0 | 9 | 5 |
| 1M | Primary | 1.44.2 | 9 | 5 |
| 16M | Primary | 1.3.0 | 1 | 1 |
| 16M | Primary | 1.44.2 | 1 | 1 |
| 1M | Confirmation | 1.3.0 | 8 | 5 |
| 1M | Confirmation | 1.44.2 | 9 | 5 |
| 16M | Confirmation | 1.3.0 | 1 | 1 |
| 16M | Confirmation | 1.44.2 | 1 | 1 |

The next table directly compares the optimized build with each baseline. The 90% columns require wins in at least 90% of matched blocks at the stated frame and every larger count. A dash means the schedule ended before that threshold. Primary runs used 20 blocks per wheel and confirmations used 10.

| Fact rows | Schedule | Polars | vs PR #14, median | vs PR #14, ≥90% wins | vs stock, median | vs stock, ≥90% wins |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1M | Primary | 1.3.0 | 1 | 1 | 5 | 5 |
| 1M | Primary | 1.44.2 | 1 | 1 | 5 | 5 |
| 16M | Primary | 1.3.0 | 1 | 1 | 1 | 1 |
| 16M | Primary | 1.44.2 | 1 | 1 | 1 | 1 |
| 1M | Confirmation | 1.3.0 | 1 | 1 | 5 | 5 |
| 1M | Confirmation | 1.44.2 | 1 | 1 | 5 | 6 |
| 16M | Confirmation | 1.3.0 | 1 | 1 | 1 | 1 |
| 16M | Confirmation | 1.44.2 | 1 | 1 | 1 | 1 |

## Cumulative time from cold startup

Each entry includes a fully sorted output for every frame through the indicated count. Wins compare the optimized path with each baseline in the same randomized block. [1M primary samples](m4-max-2026-11-07-startup-preparation-1m.json.gz) · [16M primary samples](m4-max-2026-11-07-startup-preparation-16m.json.gz)

| Fact rows | Polars | Frames | Optimized ms | PR #14 ms | Stock ms | Wins vs PR #14 | Wins vs stock |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | 1 | 27.84 | 46.37 | 8.63 | 20/20 | 0/20 |
| 1M | 1.3.0 | 4 | 31.31 | 50.14 | 28.37 | 20/20 | 1/20 |
| 1M | 1.3.0 | 5 | 32.57 | 51.25 | 34.55 | 20/20 | 19/20 |
| 1M | 1.3.0 | 8 | 35.92 | 54.30 | 53.65 | 20/20 | 20/20 |
| 1M | 1.3.0 | 16 | 44.48 | 62.45 | 103.07 | 20/20 | 20/20 |
| 1M | 1.44.2 | 1 | 28.30 | 45.97 | 8.60 | 20/20 | 0/20 |
| 1M | 1.44.2 | 4 | 31.86 | 49.38 | 28.33 | 20/20 | 0/20 |
| 1M | 1.44.2 | 5 | 32.98 | 50.75 | 34.27 | 20/20 | 18/20 |
| 1M | 1.44.2 | 8 | 36.52 | 54.06 | 53.00 | 20/20 | 20/20 |
| 1M | 1.44.2 | 16 | 45.57 | 62.93 | 101.59 | 20/20 | 20/20 |
| 16M | 1.3.0 | 1 | 49.28 | 67.88 | 143.52 | 20/20 | 20/20 |
| 16M | 1.3.0 | 4 | 70.82 | 90.17 | 539.14 | 20/20 | 20/20 |
| 16M | 1.3.0 | 5 | 76.89 | 96.55 | 672.89 | 20/20 | 20/20 |
| 16M | 1.3.0 | 8 | 98.49 | 118.56 | 1,091.15 | 20/20 | 20/20 |
| 16M | 1.44.2 | 1 | 49.19 | 65.55 | 116.81 | 20/20 | 20/20 |
| 16M | 1.44.2 | 4 | 71.28 | 88.22 | 432.79 | 20/20 | 20/20 |
| 16M | 1.44.2 | 5 | 77.30 | 94.66 | 539.14 | 20/20 | 20/20 |
| 16M | 1.44.2 | 8 | 98.27 | 115.47 | 865.59 | 20/20 | 20/20 |

The confirmation changes the schedule and fact seed after the deterministic first frame. Final-prefix medians and matched wins follow. [1M confirmation samples](m4-max-2026-11-07-startup-preparation-1m-confirmation.json.gz) · [16M confirmation samples](m4-max-2026-11-07-startup-preparation-16m-confirmation.json.gz)

| Fact rows | Polars | Frames | Optimized ms | PR #14 ms | Stock ms | Wins vs PR #14 | Wins vs stock |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | 16 | 44.44 | 62.45 | 103.44 | 10/10 | 10/10 |
| 1M | 1.44.2 | 16 | 44.76 | 64.49 | 102.03 | 10/10 | 10/10 |
| 16M | 1.3.0 | 8 | 100.45 | 119.62 | 1,096.65 | 10/10 | 10/10 |
| 16M | 1.44.2 | 8 | 99.96 | 120.83 | 863.56 | 10/10 | 10/10 |

## Cost of preparation and later queries

The first two timings are optimized Metal medians from the primary runs. Later-query timings are medians within each sequence followed by medians across blocks. The cumulative table above uses each process's full elapsed time.

| Fact rows | Polars | Adapter + context ms | Dimension preparation ms | Later optimized fact ms | Later PR #14 fact ms | Later stock fact ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | 12.81 | 12.50 | 1.16 | 1.12 | 6.30 |
| 1M | 1.44.2 | 12.96 | 12.61 | 1.17 | 1.20 | 6.16 |
| 16M | 1.3.0 | 13.41 | 15.63 | 6.79 | 7.11 | 133.69 |
| 16M | 1.44.2 | 13.33 | 15.60 | 6.82 | 6.80 | 106.65 |

## Changes and cold-start profile

The runtime now enumerates available Metal devices and retains the sole device when exactly one is present. When enumeration returns another count, it uses system-default selection. On this M4 Max, a native regression test confirmed that all eight concurrent first allocations used the same registry ID as an independently queried system-default device. Apple's documentation describes a single GPU in Apple silicon Macs and provides the device-enumeration API. [Apple Metal device documentation](https://developer.apple.com/documentation/metal/finding-multiple-gpus-on-an-intel-based-mac) · [Device implementation](../../../src/runtime/metal_storage.cpp) · [Device, ownership and fork tests](../../../tests/native/metal_storage_test.cpp)

Prepared dimensions use the existing bulk Int64 snapshot importer to validate and pack each column into owned Metal storage. Recognized native exports take the private-copy fallback, as do layouts whose packed validity bitmap would require more retained capacity. Each prepared handle owns its dimension snapshot and index. [Python adapter](../../../python/metal_arrow/polars.py) · [Dimension lifetime and fallback tests](../../../tests/polars/test_prepared_dimension.py)

A separate three-block randomized profile runs both builds in fresh processes on each wheel and workload size. It times Python adapter import, native library binding, the first allocation probe, each dimension snapshot, native preparation and the first sorted query. The allocation probe is included in context initialization, and dimension snapshots are included in preparation. The cold phase sum uses the measured sum within each process before taking its median. Profiling wrappers and counters run separately from the end-to-end benchmarks. [Profile samples](m4-max-2026-11-07-startup-preparation-profile.json.gz) · [Profiler](../../polars_relational/startup_profile.py)

| Fact rows | Polars | Phase | PR #14 ms | Optimized ms |
| --- | --- | --- | ---: | ---: |
| 1M | 1.3.0 | Adapter import | 2.535 | 2.555 |
| 1M | 1.3.0 | Context initialization | 30.124 | 11.185 |
| 1M | 1.3.0 | Allocation probe | 27.841 | 8.828 |
| 1M | 1.3.0 | Dimension snapshots | 0.430 | 0.294 |
| 1M | 1.3.0 | Total dimension preparation | 12.759 | 12.001 |
| 1M | 1.3.0 | First sorted query | 2.390 | 2.214 |
| 1M | 1.3.0 | Cold phase sum | 47.391 | 27.958 |
| 1M | 1.44.2 | Adapter import | 1.578 | 1.420 |
| 1M | 1.44.2 | Context initialization | 31.612 | 11.287 |
| 1M | 1.44.2 | Allocation probe | 29.040 | 8.792 |
| 1M | 1.44.2 | Dimension snapshots | 0.431 | 0.289 |
| 1M | 1.44.2 | Total dimension preparation | 12.539 | 12.208 |
| 1M | 1.44.2 | First sorted query | 2.814 | 2.726 |
| 1M | 1.44.2 | Cold phase sum | 48.543 | 27.444 |
| 16M | 1.3.0 | Adapter import | 2.942 | 3.054 |
| 16M | 1.3.0 | Context initialization | 27.239 | 11.306 |
| 16M | 1.3.0 | Allocation probe | 24.823 | 8.952 |
| 16M | 1.3.0 | Dimension snapshots | 2.006 | 1.499 |
| 16M | 1.3.0 | Total dimension preparation | 16.011 | 15.200 |
| 16M | 1.3.0 | First sorted query | 17.459 | 17.436 |
| 16M | 1.3.0 | Cold phase sum | 64.229 | 48.261 |
| 16M | 1.44.2 | Adapter import | 1.610 | 1.536 |
| 16M | 1.44.2 | Context initialization | 28.866 | 11.389 |
| 16M | 1.44.2 | Allocation probe | 26.305 | 8.908 |
| 16M | 1.44.2 | Dimension snapshots | 2.152 | 1.374 |
| 16M | 1.44.2 | Total dimension preparation | 16.055 | 14.543 |
| 16M | 1.44.2 | First sorted query | 17.844 | 16.997 |
| 16M | 1.44.2 | Cold phase sum | 64.677 | 44.399 |

Context initialization fell from 27.2–31.6 ms to 11.2–11.4 ms in this profile. Dimension snapshot time fell from about 0.43 ms to 0.29 ms for 1M facts and from 2.01–2.15 ms to 1.37–1.50 ms for 16M facts. The complete first query remains included in the cold totals. A bounded CPU lookup-building prototype shifted most of its preparation saving into the first GPU query, so the selected implementation uses the GPU index builder.

## Timing and workload

For each incoming ordinary Polars fact frame, the workload filters on `amount > 0`, left joins the shared customer dimension and aggregates row count, non-null amount count and Int64 sum by region, retaining the null-region group. It returns a materialized Polars DataFrame sorted by region with null last. Stock collects one optimized lazy query per fresh fact. Both Metal arms use the default prepared-dimension API and its ordinary snapshot mode. The fact columns come directly from mutable NumPy/Arrow-backed frames with four independent chunks per column. Each frame has different data and disjoint buffers. All source frames remain live through the sequence.

Each block runs all three engines on both wheels, one process at a time in randomized order. Each cumulative clock starts before the Python adapter import, native context creation and dimension snapshot/index build. It includes every fresh fact snapshot, GPU submission and wait, result export and final sort through the requested frame. Generating input frames, interpreter startup, oracle comparisons and final disposal of the prepared dimension are outside the timer. Both native adapters start with precompiled Python bytecode. The host operating system and driver may retain caches across workers.

The 1M workload uses 1,048,576 fact rows and 131,072 dimension rows. The 16M workload uses 16,777,216 fact rows and 2,097,152 dimension rows. Both use the same deterministic first fact as PR #14. Later facts come from independent allocations with deterministic new draws. The confirmation changes the run order and fact seed. Every result is compared to an independent NumPy oracle in full, including schema, sorted rows and nulls. The first 16M result includes a null region with 902,452 rows, 902,452 valid amounts and revenue of 1,848,307,749. [Fixture and oracle](../../polars_relational/fixture.py) · [Break-even runner](../../polars_relational/prepared_dimension.py) · [PR #14 benchmark](m4-max-2026-11-06-direct-snapshot.md)

The median break-even is the earliest measured count with a lower cumulative median than the comparator at that count and all larger counts in the schedule. The 90% column applies the same rule to the fraction of wins within matched blocks. All comparisons use elapsed time from cold startup. Stage profiles run separately from the break-even measurements.

## Reproduce

The Apple M4 Max has 128 GiB of unified memory. The experiment uses macOS 26.6.2, 16 Polars threads, UInt32 indices, Python 3.13.3, PyArrow 20.0.0 and NumPy 2.5.2. PR #14 runs from commit `1ce962936cb962f9fc638e4b4bcb75ade8db32ab` and the same native library, verified against the SHA-256 fingerprint in its report. The optimized build uses commit `02a88e05628fe53edcf05f09a97cbab4c777db4c`. Raw results contain both builds' source and binary fingerprints, the wheel fingerprints, all per-frame measurements and oracle hashes. [Environment setup](m4-max-2026-11-06-stock.md#reproduce)

Run these commands from a checkout of the optimized implementation commit to reproduce the archived runner and adapter fingerprints.

```sh
git worktree add --detach .build/star-pr14 1ce962936cb962f9fc638e4b4bcb75ade8db32ab
cmake -S .build/star-pr14 -B .build/star-pr14-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON
cmake -S . -B .build/star-startup-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON
cmake --build .build/star-pr14-metal --target macore -j 8
cmake --build .build/star-startup-metal --target macore -j 8
run_startup() {
  python3 -B -m bench.polars_relational.prepared_dimension \
    --python .build/star-pl130/bin/python --python .build/star-pl1442/bin/python \
    --library .build/star-startup-metal/libmetalarrow.dylib --reference-tree .build/star-pr14 \
    --reference-library .build/star-pr14-metal/libmetalarrow.dylib --threads 16 \
    --host 'Apple M4 Max, 128 GiB' --fact-import direct --reference-label pr14 "$@"
}
run_startup --size 1M --batches 16 --blocks 20 --seed 20261110 --out .build/startup-1m.json.gz
run_startup --size 16M --batches 8 --blocks 20 --seed 20261106 --out .build/startup-16m.json.gz
run_startup --size 1M --batches 16 --blocks 10 --seed 20261111 --fact-seed 20261109 --out .build/startup-1m-confirmation.json.gz
run_startup --size 16M --batches 8 --blocks 10 --seed 20261107 --fact-seed 20261109 --out .build/startup-16m-confirmation.json.gz

python3 -B -m bench.polars_relational.startup_profile \
  --python .build/star-pl130/bin/python --python .build/star-pl1442/bin/python \
  --build pr14 .build/star-pr14 .build/star-pr14-metal/libmetalarrow.dylib \
  --build direct_snapshot . .build/star-startup-metal/libmetalarrow.dylib \
  --blocks 3 --batches 2 --threads 16 --out .build/startup-profile.json.gz
```

## Verification

The timed schedules produced **4,320 sorted results across 360 fresh processes**. Every result matched its previously published independent NumPy oracle, including the null-region group. The separate profile verified another 48 results. Copy receipts confirmed one private dimension snapshot per sequence and two fresh fact snapshots per frame, with zero borrowed fact bytes. Both native builds issued one GPU index build per sequence and one fused scan per fact.

The native Metal suite passed 43/43 tests. The native Python suite passed 151 tests with one expected skip, including poisoned-allocation checks. Both Polars versions passed all 76 Metal adapter tests. The device-selection regression checked the same single GPU as system-default selection across eight concurrent first allocations and exercised pre- and post-initialization fork guards. Compatibility tests used the actual PR #14 and PR #13 libraries with the new Python adapter.

The CPU build passed all 22 native tests and the Python native suite passed 125 tests with 27 expected skips. Both wheels passed the CPU Polars suite with 50 tests and 16 expected skips per wheel. ABI coverage passed 7/7 on each backend, and the Metal pandas suite passed 65/65.

Measurements cover the four-chunk Int64 workload on one M4 Max. The paired runs include operating-system and driver caches carried across fresh processes.
