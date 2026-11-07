# Precompiled Metal pipelines for prepared Polars queries

**Four fresh 1M fact frames repay Metal startup and preparation against stock Polars on both versions**, under both the sustained-median and ≥90% paired-win criteria. The primary and confirmation schedules agree. At frame four, the candidate won 20/20 primary blocks on each wheel; the confirmation won 10/10 on Polars 1.3.0 and 9/10 on 1.44.2, rising to 10/10 from frame five. PR #15's sustained median crossover was five frames on both primary runs, then five on 1.3.0 and six on 1.44.2 in confirmation.

Primary first-result medians at 1M fell from **27.50 to 21.14 ms** on Polars 1.3.0 and from **27.62 to 21.42 ms** on 1.44.2. These totals include archive loading, context creation, dimension preparation, the fresh fact snapshot and the sorted result.

At 16M, the candidate beat stock from the first result in every matched block of both schedules. Primary first-result medians were **42.00 / 43.85 ms**, versus **48.07 / 49.89 ms** for PR #15 and **143.74 / 114.84 ms** for stock (Polars 1.3.0 / 1.44.2). The candidate also met the sustained-median and ≥90% criteria against PR #15 from frame one. Individual losses against PR #15 remain visible in the tables below.

## Break-even including startup and preparation

Each crossover must hold at that frame count and every later count in its schedule. The median columns compare cumulative medians; the 90% columns require wins in at least 90% of matched randomized blocks. Primary schedules use 20 blocks per wheel; confirmations use 10.

| Fact rows | Schedule | Polars | vs stock, median frames | vs stock, ≥90% frames | vs PR #15, median frames | vs PR #15, ≥90% frames |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1M | Primary | 1.3.0 | 4 | 4 | 1 | 1 |
| 1M | Primary | 1.44.2 | 4 | 4 | 1 | 1 |
| 16M | Primary | 1.3.0 | 1 | 1 | 1 | 1 |
| 16M | Primary | 1.44.2 | 1 | 1 | 1 | 1 |
| 1M | Confirmation | 1.3.0 | 4 | 4 | 1 | 1 |
| 1M | Confirmation | 1.44.2 | 4 | 4 | 1 | 1 |
| 16M | Confirmation | 1.3.0 | 1 | 1 | 1 | 1 |
| 16M | Confirmation | 1.44.2 | 1 | 1 | 1 | 1 |

## Cumulative time from a fresh process

Every entry includes dimension preparation and a fully sorted output for each fact frame through the indicated count. Wins compare engines within the same randomized block. [1M primary samples](m4-max-2026-11-07-pipeline-startup-1m.json.gz) · [16M primary samples](m4-max-2026-11-07-pipeline-startup-16m.json.gz)

| Fact rows | Polars | Frames | Candidate ms | PR #15 ms | Stock ms | Wins vs PR #15 | Wins vs stock |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | 1 | 21.14 | 27.50 | 8.55 | 20/20 | 0/20 |
| 1M | 1.3.0 | 3 | 23.43 | 29.88 | 21.40 | 20/20 | 0/20 |
| 1M | 1.3.0 | 4 | 24.37 | 30.69 | 27.66 | 20/20 | 20/20 |
| 1M | 1.3.0 | 5 | 25.14 | 31.72 | 33.83 | 20/20 | 20/20 |
| 1M | 1.3.0 | 16 | 36.72 | 43.38 | 101.92 | 20/20 | 20/20 |
| 1M | 1.44.2 | 1 | 21.42 | 27.62 | 8.49 | 20/20 | 0/20 |
| 1M | 1.44.2 | 3 | 23.71 | 29.86 | 21.42 | 20/20 | 0/20 |
| 1M | 1.44.2 | 4 | 24.75 | 31.07 | 27.54 | 20/20 | 20/20 |
| 1M | 1.44.2 | 5 | 25.76 | 32.07 | 33.56 | 20/20 | 20/20 |
| 1M | 1.44.2 | 16 | 36.93 | 43.20 | 99.78 | 20/20 | 20/20 |
| 16M | 1.3.0 | 1 | 42.00 | 48.07 | 143.74 | 19/20 | 20/20 |
| 16M | 1.3.0 | 3 | 57.12 | 63.04 | 404.42 | 19/20 | 20/20 |
| 16M | 1.3.0 | 4 | 63.56 | 69.04 | 534.16 | 19/20 | 20/20 |
| 16M | 1.3.0 | 5 | 69.34 | 76.13 | 667.21 | 19/20 | 20/20 |
| 16M | 1.3.0 | 6 | 75.97 | 82.13 | 801.45 | 18/20 | 20/20 |
| 16M | 1.3.0 | 7 | 83.28 | 89.19 | 941.44 | 18/20 | 20/20 |
| 16M | 1.3.0 | 8 | 90.46 | 96.76 | 1,082.02 | 19/20 | 20/20 |
| 16M | 1.44.2 | 1 | 43.85 | 49.89 | 114.84 | 20/20 | 20/20 |
| 16M | 1.44.2 | 3 | 59.37 | 64.84 | 325.85 | 20/20 | 20/20 |
| 16M | 1.44.2 | 4 | 65.70 | 71.07 | 431.89 | 20/20 | 20/20 |
| 16M | 1.44.2 | 5 | 71.57 | 78.17 | 537.59 | 20/20 | 20/20 |
| 16M | 1.44.2 | 6 | 77.70 | 84.55 | 643.20 | 20/20 | 20/20 |
| 16M | 1.44.2 | 7 | 85.51 | 92.28 | 751.27 | 20/20 | 20/20 |
| 16M | 1.44.2 | 8 | 92.91 | 99.70 | 861.44 | 20/20 | 20/20 |

The confirmation changes both the scheduling seed and the later-fact seed. The table shows the counts around the stock crossover, the final prefix and later counts where PR #15 wins occurred. The margin is stock's cumulative median minus the candidate's; a negative margin means stock remains faster. [1M confirmation samples](m4-max-2026-11-07-pipeline-startup-1m-confirmation.json.gz) · [16M confirmation samples](m4-max-2026-11-07-pipeline-startup-16m-confirmation.json.gz)

| Fact rows | Polars | Frames | Candidate ms | PR #15 ms | Stock ms | Stock margin ms | Wins vs PR #15 | Wins vs stock |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | 3 | 23.99 | 30.39 | 21.48 | -2.50 | 10/10 | 0/10 |
| 1M | 1.3.0 | 4 | 24.88 | 31.23 | 27.64 | +2.75 | 10/10 | 10/10 |
| 1M | 1.3.0 | 5 | 25.76 | 32.28 | 33.94 | +8.18 | 10/10 | 10/10 |
| 1M | 1.3.0 | 16 | 36.83 | 42.49 | 100.56 | +63.73 | 10/10 | 10/10 |
| 1M | 1.44.2 | 3 | 24.46 | 31.19 | 21.08 | -3.39 | 10/10 | 0/10 |
| 1M | 1.44.2 | 4 | 25.56 | 32.35 | 27.36 | +1.80 | 10/10 | 9/10 |
| 1M | 1.44.2 | 5 | 26.70 | 33.34 | 33.12 | +6.43 | 10/10 | 10/10 |
| 1M | 1.44.2 | 16 | 37.49 | 43.26 | 98.79 | +61.30 | 10/10 | 10/10 |
| 16M | 1.3.0 | 1 | 42.25 | 49.51 | 142.12 | +99.86 | 10/10 | 10/10 |
| 16M | 1.3.0 | 5 | 69.28 | 77.09 | 672.95 | +603.67 | 10/10 | 10/10 |
| 16M | 1.3.0 | 6 | 76.23 | 82.98 | 810.71 | +734.48 | 9/10 | 10/10 |
| 16M | 1.3.0 | 7 | 84.34 | 90.64 | 949.11 | +864.76 | 9/10 | 10/10 |
| 16M | 1.3.0 | 8 | 91.63 | 98.68 | 1,092.82 | +1,001.20 | 9/10 | 10/10 |
| 16M | 1.44.2 | 1 | 43.85 | 50.15 | 113.79 | +69.94 | 10/10 | 10/10 |
| 16M | 1.44.2 | 5 | 71.82 | 76.86 | 537.12 | +465.29 | 10/10 | 10/10 |
| 16M | 1.44.2 | 6 | 78.67 | 84.28 | 642.16 | +563.49 | 10/10 | 10/10 |
| 16M | 1.44.2 | 7 | 86.63 | 91.82 | 754.56 | +667.93 | 9/10 | 10/10 |
| 16M | 1.44.2 | 8 | 93.96 | 99.27 | 863.63 | +769.67 | 9/10 | 10/10 |

## Preparation and later fact queries

Stage entries are primary-run medians. Later-query entries first take the median after the first query within each process, then the median across blocks. Cumulative comparisons above use each process's complete measured elapsed time.

| Fact rows | Polars | Candidate adapter + context ms | Candidate preparation ms | PR #15 preparation ms | Later candidate fact ms | Later PR #15 fact ms | Later stock fact ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | 12.81 | 6.03 | 12.29 | 1.02 | 1.05 | 6.15 |
| 1M | 1.44.2 | 12.81 | 5.99 | 12.27 | 1.04 | 1.05 | 6.01 |
| 16M | 1.3.0 | 13.25 | 8.93 | 15.49 | 6.67 | 6.95 | 133.11 |
| 16M | 1.44.2 | 14.42 | 8.99 | 15.50 | 6.81 | 6.87 | 106.34 |

## Where the startup saving comes from

A separate three-block profile uses the uninstrumented native libraries, two fresh facts per process, both sizes and both Polars wheels. Its total includes adapter import, context/device initialization, complete dimension preparation and the first sorted query. All timings below are milliseconds. [Phase samples](m4-max-2026-11-07-pipeline-startup-profile.json.gz) · [Profiler](../../polars_relational/startup_profile.py)

| Facts | Polars | Dimension PR15 | Dimension candidate | Cold total PR15 | Cold total candidate |
|---|---|---:|---:|---:|---:|
| 1M | 1.3.0 | 12.326 | 5.979 | 28.047 | 21.681 |
| 1M | 1.44.2 | 11.880 | 6.353 | 27.200 | 21.554 |
| 16M | 1.3.0 | 14.861 | 8.637 | 46.007 | 39.384 |
| 16M | 1.44.2 | 15.568 | 8.899 | 45.123 | 38.836 |

A separate native trace isolates API calls. The following ranges span per-size/per-wheel medians. Scopes are nested and must not be added. Archive loading is included in complete preparation, but is separate from the pipeline-state creation call. [Native trace, instrumentation and build provenance](m4-max-2026-11-07-pipeline-startup-native-profile.json.gz)

| Phase | PR15 | Candidate |
|---|---:|---:|
| First runtime | 0.945–1.011 | 0.903–1.002 |
| Queue | 0.421–0.438 | 0.389–0.456 |
| Portable library | 0.418–0.435 | 0.414–0.422 |
| newFunction | 0.007–0.009 | 0.007–0.008 |
| First lookup PSO | 7.049–7.431 | 0.076–0.099 |
| First commit | 0.025–0.030 | 0.018–0.025 |
| First wait | 2.991–4.559 | 3.350–4.444 |
| Archive load | — | 1.141–1.295 |

The first lookup pipeline-state call falls from 7.049–7.431 ms to 0.076–0.099 ms. Loading the archive costs 1.141–1.295 ms inside preparation. Compilation is performed at build time. The first GPU submission and wait remain inside preparation, and the total includes the complete first fact query.

Fallback traces used the same instrumented candidate library with either no sidecar or a valid archive that does not match the current driver. Missing-archive runs made zero strict archive attempts and eight compiler fallback calls across four processes. For valid archive misses, four processes made eight strict attempts and eight fallback calls. Each condition returned eight oracle-correct results. [Fallback traces](m4-max-2026-11-07-pipeline-startup-fallback-profile.json.gz)

## Build and runtime

The candidate is commit `1c808f012143d9d086e1d5ecf136198930068fbf`; the PR #15 reference is `0f99268da38381804e82bf46eabfc878328ab78f`. A handwritten pipeline configuration precompiles `ma_lookup_build_dense` and `ma_star_i64_dense` with their existing default descriptors. Apple documents this offline workflow in [Compiling binary archives from a custom configuration script](https://developer.apple.com/documentation/metal/compiling-binary-archives-from-a-custom-configuration-script).

The exact production archive took **10.205 seconds** to build with the compiler disk cache disabled. It contains **16,587,888 bytes (15.82 MiB)** and 14 Apple GPU architecture variants. AIR-TT 32023.883 used SDK 26.4, `-target air64-apple-macos26.4 -gpu-family apple7 -compress-resources`. Its SHA-256 is `0d4fb791a0e8a8d83ae6ed063bb17a3c3a33c80a4c9c597ba8f4eeb136304d96`, identical to the benchmark sidecar. This extra native-build cost is separate from runtime measurements, just as compilation of the existing embedded Metal library is. No query execution or device harvesting generates the artifact. [Exact build provenance](m4-max-2026-11-07-pipeline-archive-build.json.gz)

The runtime lazily opens the sibling archive only when either named pipeline is first requested. A once flag synchronizes loading across threads. Archive loading and first pipeline creation remain inside the timed query lifecycle. Missing, unreadable, incompatible or unmatched archives use the embedded IR and original pipeline compiler. Other kernels avoid archive loading. CPU execution and fork guards retain their existing behavior.

Archive compatibility depends on the compiler target and driver. On this macOS 26 machine, the target-15 archive loaded but failed strict lookup; the SDK-26.4 artifact strictly matched both kernels. Accordingly, CMake defaults the archive target to the selected SDK, while the library deployment target remains macOS 15. `MA_PIPELINE_ARCHIVE_TARGET` overrides the archive version. `MA_ENABLE_PIPELINE_ARCHIVE=OFF`, or an unavailable `metal-tt`, retains runtime compilation. Older OS/GPU combinations may therefore receive correct results without this startup improvement.

[Offline pipeline descriptions](../../../cmake/RelationalPipelines.mtlp-json) · [Build and packaging rules](../../../CMakeLists.txt) · [Lazy archive loading and fallback](../../../src/runtime/metal_compute.cpp)

## Timing and workload

Each fresh ordinary fact frame runs `amount > 0`, a left join, and grouped row count, non-null amount count and Int64 sum, preserving the null-region group. Stock Polars collects one lazy query; both Metal arms reuse one privately snapshotted dimension. The 1M/16M cases use 1,048,576/16,777,216 facts and 131,072/2,097,152 dimension rows. Inputs have four chunks per column, disjoint mutable fact buffers and different contents; all source frames remain live. Every materialized, region-sorted result is checked against the independent NumPy oracle.

Each randomized block runs candidate Metal, PR #15 and stock in separate fresh processes on Polars **1.3.0 and 1.44.2**, sequentially with 16 Polars threads. Cumulative clocks include adapter import, context/device initialization, dimension import/indexing, archive loading, pipeline creation, every fact snapshot, GPU submission/wait, export and sort. Input generation, interpreter startup, oracle comparison and final handle disposal are excluded. Python bytecode is precompiled consistently. OS and driver caches can persist across workers; each Metal worker opens its first context and pipelines inside the timer. Profiles and instrumented native traces run separately.

Median crossover requires lower cumulative time at the selected frame and every later measured frame. The 90% threshold applies that rule to matched-block win fractions. Controls cover missing/corrupt archives, valid archives that miss, unarchived kernels, explicit OFF with a stale sibling, missing compiler tooling, custom library output directories, wheel installation and CPU operation. The existing native suite covers concurrent initialization and fork guards.

[Fixture and oracle](../../polars_relational/fixture.py) · [Break-even runner](../../polars_relational/prepared_dimension.py) · [PR #15 benchmark](m4-max-2026-11-07-startup-preparation.md)

## Reproduce

The environment is Apple M4 Max, 128 GiB, macOS 26.6.2, Python 3.13.3, PyArrow 20.0.0 and NumPy 2.5.2. Use the [pinned wheel setup](m4-max-2026-11-06-stock.md#reproduce). From the candidate checkout:

```sh
git worktree add --detach .build/star-pr15 0f99268da38381804e82bf46eabfc878328ab78f
cmake -S .build/star-pr15 -B .build/star-pr15-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON
cmake -S . -B .build/star-pipeline-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON
cmake --build .build/star-pr15-metal --target macore -j 8
cmake --build .build/star-pipeline-metal --target macore -j 8
run_pipeline() {
  python3 -B -m bench.polars_relational.prepared_dimension \
    --python .build/star-pl130/bin/python --python .build/star-pl1442/bin/python \
    --library .build/star-pipeline-metal/libmetalarrow.dylib \
    --reference-tree .build/star-pr15 --reference-library .build/star-pr15-metal/libmetalarrow.dylib \
    --threads 16 --host 'Apple M4 Max, 128 GiB' --fact-import direct --reference-label pr15 "$@"
}
run_pipeline --size 1M --batches 16 --blocks 20 --seed 20261110 --fact-seed 20261108 --out .build/pipeline-1m.json.gz
run_pipeline --size 16M --batches 8 --blocks 20 --seed 20261106 --fact-seed 20261108 --out .build/pipeline-16m.json.gz
run_pipeline --size 1M --batches 16 --blocks 10 --seed 20261111 --fact-seed 20261109 --out .build/pipeline-1m-confirmation.json.gz
run_pipeline --size 16M --batches 8 --blocks 10 --seed 20261107 --fact-seed 20261109 --out .build/pipeline-16m-confirmation.json.gz
```

The separately timed phase profile uses the same builds and sidecars:

```sh
python3 -B -m bench.polars_relational.startup_profile \
  --python .build/star-pl130/bin/python --python .build/star-pl1442/bin/python \
  --build pr15 .build/star-pr15 .build/star-pr15-metal/libmetalarrow.dylib \
  --build direct_snapshot . .build/star-pipeline-metal/libmetalarrow.dylib \
  --blocks 3 --batches 2 --threads 16 --seed 20261115 --fact-seed 20261108 \
  --out .build/pipeline-profile.json.gz
```

Raw results record source commits, native library and archive checksums, archive size, wheel versions/fingerprints, per-frame timings and oracle hashes. Native trace metadata includes the instrumentation header and source patch. Keep `metal_arrow_pipelines.metalarc` beside the candidate dylib when relocating a build.

## Verification and scope

The four timed schedules produced **4,320 fully sorted results across 360 fresh processes**. Independent audit verified every output against the NumPy oracle, source/build fingerprints, snapshot receipts and the reported crossover calculations. The separate phase and native profiles each verified another 48 results; fallback controls verified 16. Both Metal arms used private dimension and fact snapshots, with zero borrowed fact bytes. Each Metal sequence built one GPU dimension index and executed one fused scan per fact.

Independent code review completed without outstanding findings. Metal CTest passed 43/43 tests and CPU CTest passed 22/22. Native Python suites ran 152 tests on each backend, with one expected Metal skip and 27 CPU skips. Both Polars wheels passed 81 Metal tests; the CPU Polars runs reported 66 tests and 17 skips per wheel. ABI tests passed 7/7 on each backend, and the Metal pandas suite passed 65/65.

The archive tests cover relocated valid, missing and corrupt sidecars, unarchived kernels, an older native library beside the new sidecar, and the actual built wheel. Build controls verified custom output directories and installation, graceful omission when `metal-tt` is unavailable, and an explicit-OFF binary that ignores a stale adjacent archive. Existing native tests exercise concurrent initialization, ownership, memory limits and fork guards. [Archive compatibility and packaging tests](../../../tests/polars/test_pipeline_archive.py)

These are fresh-process measurements on one M4 Max, not machine-cold measurements: the operating system and Metal driver may retain caches across workers. Results qualify this four-chunk Int64 workload on Polars 1.3.0 and 1.44.2. Archive hits and speedups on other GPUs or OS/compiler combinations are not established; the portable IR fallback preserves functionality when the optional artifact cannot be used. The optimization targets first-use compilation and leaves the steady-state query algorithm unchanged.
