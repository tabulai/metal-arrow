# Lower Metal context startup for prepared Polars queries

**Context initialization is faster, but the reliable 1M break-even remains four frames on both Polars versions.** Uninstrumented context medians fall from 11.21–11.77 ms to 9.36–9.79 ms. The three-frame median crossing on Polars 1.3.0 in the primary schedule did not repeat in confirmation.

At three frames, paired wins over stock were 13/20 and 6/20 in the primary run, then 4/10 and 3/10 in confirmation (Polars 1.3.0 and 1.44.2 respectively). The sustained ≥90% threshold is four frames in all four cells. At four frames, the candidate wins every matched block against stock. PR #16 retains a four-frame 1M crossover under both criteria in both schedules.

Primary first-result medians at 1M improve from 21.23 → 18.89 ms on 1.3.0 and 21.38 → 19.11 ms on 1.44.2. All context work, dimension preparation, input snapshots, GPU waits and sorted output remain included.

At 16M, the candidate still overtakes stock from the first frame on both versions and schedules. Comparisons with PR #16 are smaller and their individual paired losses are shown below.

## Break-even including startup and preparation

Each threshold must hold at that prefix and every later prefix in the schedule. Primary runs use 20 blocks per wheel; confirmations use ten. A dash means that the measured sequence did not establish the threshold.

| Fact rows | Schedule | Polars | vs stock, median frames | vs stock, ≥90% frames | vs PR #16, median frames | vs PR #16, ≥90% frames |
| --- | --- | --- | --- | --- | --- | --- |
| 1M | Primary | 1.3.0 | 3 | 4 | 1 | — |
| 1M | Primary | 1.44.2 | 4 | 4 | 1 | 1 |
| 16M | Primary | 1.3.0 | 1 | 1 | 1 | — |
| 16M | Primary | 1.44.2 | 1 | 1 | 1 | — |
| 1M | Confirmation | 1.3.0 | 4 | 4 | 1 | — |
| 1M | Confirmation | 1.44.2 | 4 | 4 | 1 | — |
| 16M | Confirmation | 1.3.0 | 1 | 1 | 1 | — |
| 16M | Confirmation | 1.44.2 | 1 | 1 | 1 | — |

## Cumulative time from a fresh process

The tables include the first result, the three/four-frame region, the final prefix and any additional prefixes with fewer than 90% wins against PR #16. Every prefix includes all sorted outputs through that frame count. [1M primary samples](m4-max-2026-11-07-context-startup-1m.json.gz) · [16M primary samples](m4-max-2026-11-07-context-startup-16m.json.gz)

| Fact rows | Polars | Frames | Candidate ms | PR #16 ms | Stock ms | Wins vs PR #16 | Wins vs stock |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1M | 1.3.0 | 1 | 18.89 | 21.23 | 8.48 | 18/20 | 0/20 |
| 1M | 1.3.0 | 3 | 21.06 | 23.58 | 21.18 | 18/20 | 13/20 |
| 1M | 1.3.0 | 4 | 22.08 | 24.61 | 27.10 | 18/20 | 20/20 |
| 1M | 1.3.0 | 11 | 29.66 | 32.31 | 69.07 | 17/20 | 20/20 |
| 1M | 1.3.0 | 12 | 30.74 | 33.53 | 75.13 | 17/20 | 20/20 |
| 1M | 1.3.0 | 13 | 31.77 | 34.57 | 81.22 | 17/20 | 20/20 |
| 1M | 1.3.0 | 14 | 32.77 | 35.51 | 87.20 | 17/20 | 20/20 |
| 1M | 1.3.0 | 15 | 33.91 | 36.80 | 93.63 | 17/20 | 20/20 |
| 1M | 1.3.0 | 16 | 35.16 | 38.03 | 100.14 | 17/20 | 20/20 |
| 1M | 1.44.2 | 1 | 19.11 | 21.38 | 8.37 | 20/20 | 0/20 |
| 1M | 1.44.2 | 3 | 21.63 | 23.83 | 21.51 | 20/20 | 6/20 |
| 1M | 1.44.2 | 4 | 22.81 | 25.01 | 27.66 | 20/20 | 20/20 |
| 1M | 1.44.2 | 16 | 35.97 | 38.19 | 98.94 | 18/20 | 20/20 |
| 16M | 1.3.0 | 1 | 39.17 | 40.85 | 140.88 | 17/20 | 20/20 |
| 16M | 1.3.0 | 2 | 47.75 | 49.20 | 270.59 | 17/20 | 20/20 |
| 16M | 1.3.0 | 3 | 54.46 | 56.33 | 401.83 | 16/20 | 20/20 |
| 16M | 1.3.0 | 4 | 60.90 | 62.36 | 530.32 | 15/20 | 20/20 |
| 16M | 1.3.0 | 5 | 66.99 | 68.31 | 663.05 | 13/20 | 20/20 |
| 16M | 1.3.0 | 6 | 72.63 | 74.14 | 796.41 | 14/20 | 20/20 |
| 16M | 1.3.0 | 7 | 79.67 | 80.85 | 932.44 | 12/20 | 20/20 |
| 16M | 1.3.0 | 8 | 87.02 | 88.53 | 1,072.84 | 12/20 | 20/20 |
| 16M | 1.44.2 | 1 | 39.85 | 43.06 | 110.38 | 19/20 | 20/20 |
| 16M | 1.44.2 | 3 | 55.05 | 57.38 | 320.64 | 19/20 | 20/20 |
| 16M | 1.44.2 | 4 | 61.51 | 63.93 | 423.98 | 17/20 | 20/20 |
| 16M | 1.44.2 | 5 | 67.58 | 70.43 | 529.46 | 17/20 | 20/20 |
| 16M | 1.44.2 | 6 | 73.72 | 76.78 | 635.59 | 16/20 | 20/20 |
| 16M | 1.44.2 | 7 | 80.62 | 83.44 | 742.13 | 16/20 | 20/20 |
| 16M | 1.44.2 | 8 | 87.84 | 90.25 | 849.29 | 17/20 | 20/20 |

The confirmation changes run order and later fact data. [1M confirmation samples](m4-max-2026-11-07-context-startup-1m-confirmation.json.gz) · [16M confirmation samples](m4-max-2026-11-07-context-startup-16m-confirmation.json.gz)

| Fact rows | Polars | Frames | Candidate ms | PR #16 ms | Stock ms | Wins vs PR #16 | Wins vs stock |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1M | 1.3.0 | 1 | 19.28 | 21.82 | 8.42 | 10/10 | 0/10 |
| 1M | 1.3.0 | 3 | 21.69 | 24.41 | 21.60 | 10/10 | 4/10 |
| 1M | 1.3.0 | 4 | 22.78 | 25.52 | 27.98 | 10/10 | 10/10 |
| 1M | 1.3.0 | 13 | 31.93 | 34.81 | 83.49 | 8/10 | 10/10 |
| 1M | 1.3.0 | 14 | 33.00 | 35.80 | 89.53 | 8/10 | 10/10 |
| 1M | 1.3.0 | 15 | 33.94 | 37.00 | 95.44 | 8/10 | 10/10 |
| 1M | 1.3.0 | 16 | 34.97 | 38.48 | 101.71 | 7/10 | 10/10 |
| 1M | 1.44.2 | 1 | 19.54 | 21.94 | 8.34 | 10/10 | 0/10 |
| 1M | 1.44.2 | 3 | 21.86 | 24.53 | 21.05 | 10/10 | 3/10 |
| 1M | 1.44.2 | 4 | 23.09 | 25.75 | 27.42 | 10/10 | 10/10 |
| 1M | 1.44.2 | 14 | 33.99 | 35.26 | 87.66 | 7/10 | 10/10 |
| 1M | 1.44.2 | 15 | 35.21 | 36.53 | 93.62 | 7/10 | 10/10 |
| 1M | 1.44.2 | 16 | 36.17 | 37.74 | 99.91 | 7/10 | 10/10 |
| 16M | 1.3.0 | 1 | 38.12 | 41.21 | 140.15 | 8/10 | 10/10 |
| 16M | 1.3.0 | 2 | 46.80 | 50.45 | 269.99 | 6/10 | 10/10 |
| 16M | 1.3.0 | 3 | 53.31 | 56.58 | 404.57 | 6/10 | 10/10 |
| 16M | 1.3.0 | 4 | 59.63 | 62.82 | 539.51 | 7/10 | 10/10 |
| 16M | 1.3.0 | 5 | 65.71 | 69.25 | 673.68 | 7/10 | 10/10 |
| 16M | 1.3.0 | 6 | 72.22 | 75.59 | 810.60 | 7/10 | 10/10 |
| 16M | 1.3.0 | 7 | 78.90 | 82.62 | 951.33 | 8/10 | 10/10 |
| 16M | 1.3.0 | 8 | 86.25 | 89.96 | 1,101.91 | 8/10 | 10/10 |
| 16M | 1.44.2 | 1 | 41.85 | 42.65 | 115.40 | 8/10 | 10/10 |
| 16M | 1.44.2 | 2 | 49.74 | 50.90 | 222.53 | 8/10 | 10/10 |
| 16M | 1.44.2 | 3 | 55.84 | 57.65 | 324.00 | 8/10 | 10/10 |
| 16M | 1.44.2 | 4 | 62.57 | 64.02 | 434.85 | 8/10 | 10/10 |
| 16M | 1.44.2 | 5 | 68.98 | 69.88 | 535.75 | 7/10 | 10/10 |
| 16M | 1.44.2 | 6 | 74.60 | 76.22 | 641.43 | 8/10 | 10/10 |
| 16M | 1.44.2 | 8 | 88.49 | 90.59 | 855.66 | 8/10 | 10/10 |

## Preparation and later fact queries

Stage entries are primary-run medians. Later-query entries take each process's median after its first query, then the median across blocks. Cumulative comparisons above use complete per-process elapsed time.

| Fact rows | Polars | Candidate adapter + context ms | PR #16 adapter + context ms | Candidate preparation ms | PR #16 preparation ms | Later candidate fact ms | Later PR #16 fact ms | Later stock fact ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1M | 1.3.0 | 11.14 | 12.74 | 5.46 | 6.26 | 1.15 | 1.12 | 6.13 |
| 1M | 1.44.2 | 11.13 | 12.74 | 5.34 | 6.21 | 1.15 | 1.16 | 5.95 |
| 16M | 1.3.0 | 11.43 | 13.17 | 7.99 | 8.94 | 6.68 | 6.50 | 131.73 |
| 16M | 1.44.2 | 12.55 | 14.42 | 8.03 | 8.87 | 6.76 | 6.65 | 105.45 |

The savings come from startup and preparation. Later 16M fact queries measure 6.68/6.76 ms for the candidate versus 6.50/6.65 ms for PR #16 (Polars 1.3.0/1.44.2); these runs establish no improvement in steady-state query throughput.

## Context profile and native trace

A separate three-block profile uses uninstrumented native libraries, both sizes and both versions. CDLL loading and the allocation probe are nested within context initialization. The cold phase sum is calculated within each process before taking its median; individual row medians need not add. [Phase samples](m4-max-2026-11-07-context-startup-profile.json.gz) · [Profiler](../../polars_relational/startup_profile.py)

Formal phase profile (3 processes per size/version/build, milliseconds; uninstrumented native libraries).

| Facts | Polars | Phase | PR16 | Candidate |
|---|---|---|---:|---:|
| 1M | 1.3.0 | Adapter import | 2.676 | 2.536 |
| 1M | 1.3.0 | Context | 11.211 | 9.394 |
| 1M | 1.3.0 | CDLL load | 2.237 | 1.556 |
| 1M | 1.3.0 | Device allocation probe | 8.681 | 7.593 |
| 1M | 1.3.0 | Dimension | 6.396 | 5.391 |
| 1M | 1.3.0 | First sorted query | 2.322 | 2.392 |
| 1M | 1.3.0 | Cold phase sum | 22.533 | 19.594 |
| 1M | 1.44.2 | Adapter import | 1.418 | 1.401 |
| 1M | 1.44.2 | Context | 11.772 | 9.778 |
| 1M | 1.44.2 | CDLL load | 2.166 | 1.558 |
| 1M | 1.44.2 | Device allocation probe | 9.281 | 7.919 |
| 1M | 1.44.2 | Dimension | 6.235 | 5.505 |
| 1M | 1.44.2 | First sorted query | 2.580 | 2.971 |
| 1M | 1.44.2 | Cold phase sum | 22.043 | 19.557 |
| 16M | 1.3.0 | Adapter import | 2.928 | 2.879 |
| 16M | 1.3.0 | Context | 11.542 | 9.361 |
| 16M | 1.3.0 | CDLL load | 2.240 | 1.509 |
| 16M | 1.3.0 | Device allocation probe | 8.913 | 7.618 |
| 16M | 1.3.0 | Dimension | 9.021 | 7.705 |
| 16M | 1.3.0 | First sorted query | 17.738 | 17.891 |
| 16M | 1.3.0 | Cold phase sum | 41.437 | 38.138 |
| 16M | 1.44.2 | Adapter import | 1.815 | 1.654 |
| 16M | 1.44.2 | Context | 11.366 | 9.793 |
| 16M | 1.44.2 | CDLL load | 2.220 | 1.562 |
| 16M | 1.44.2 | Device allocation probe | 8.753 | 7.852 |
| 16M | 1.44.2 | Dimension | 8.758 | 8.014 |
| 16M | 1.44.2 | First sorted query | 16.490 | 17.051 |
| 16M | 1.44.2 | Cold phase sum | 38.180 | 36.558 |

Native trace (ranges of per-cell medians, milliseconds; 3 samples per cell). Worker/API scopes overlap and must not be added. The runtime/archive union is calculated within each process before its median; it subtracts their intersection, so candidate archive work is counted only once.

| Phase | PR16 | Candidate |
|---|---:|---:|
| Complete first device initialization | 8.434–8.763 | 7.369–8.843 |
| Device enumeration | 8.421–8.753 | 7.326–8.794 |
| Prerequisite worker launch | — | 0.025–0.029 |
| Bundle/localization worker | — | 0.487–0.638 |
| Language-preferences worker | — | 0.354–0.481 |
| Cache-directory worker | — | 0.601–0.801 |
| Prerequisite join | — | 0.006–0.009 |
| Runtime initialization | 0.926–1.013 | 1.336–1.573 |
| Queue creation | 0.412–0.448 | 0.457–0.520 |
| Portable library creation | 0.414–0.441 | 0.468–0.482 |
| Archive loading | 1.206–1.338 | 1.295–1.445 |
| Runtime worker joins (sum) | — | 0.739–0.901 |
| Runtime and archive, counted once | 2.119–2.335 | 1.336–1.573 |
| First pipeline creation | 0.082–0.129 | 0.068–0.078 |
| First command commit | 0.017–0.025 | 0.017–0.021 |
| First command wait | 3.220–4.434 | 3.394–4.138 |

All 12 candidate native samples show overlap between prerequisite work and enumeration, and between GPU resource creation tasks. All three prerequisite workers end before the first allocation; both runtime workers end before runtime publication and the first encoded dispatch. Both kernels use their exact PR16 archive entries without compiler fallback. All 48 native outputs and 48 uninstrumented phase outputs match the pinned oracle; all trace/header/source/binary/archive fingerprints and ordering guards pass.


The uninstrumented context medians decrease in all four cells, from 11.211–11.772 ms to 9.361–9.793 ms. The instrumented device substage is less uniform: the 1M cells improve from 8.71–8.76 ms to 7.37–7.63 ms, while the 16M ranges overlap at 8.43–8.74 ms versus 8.38–8.84 ms. The native trace establishes overlap and completion ordering; it does not show an improvement in every device-initialization cell.

Native instrumentation is measured separately from the end-to-end benchmarks. Worker spans and joins overlap and must not be added. Whole device/runtime spans include all joined work. [Native trace and instrumentation](m4-max-2026-11-07-context-startup-native-profile.json.gz)

## What changed

The measured candidate is commit `543cebd9d67be542654d16570c6882d4e1ff84e9`; the exact PR #16 reference is `4de901cd3d05b91e2971c5a0ce28c5c712b41fab`. The native library initializes **63 class/selector bindings**, plus two public Metal entry points, for the runtime and its optional residency/timing integrations. This replaces eager registration of roughly two thousand unused metal-cpp bindings. The selected symbols retain their existing default export visibility. The vendored headers and public `ma_*` C ABI remain unchanged; adding a wrapper that needs an omitted binding fails at link time. [Selected bindings](../../../src/runtime/metal_bindings.cpp)

During the first Metal allocation, three bounded workers read the main bundle's localization metadata, the `AppleLanguages` application preference and the user-cache-directory path. Device enumeration runs concurrently through the same public API as PR #16. The reads do not select or configure the GPU. Every started worker joins before the device is published, including error unwinding; failure to create an optional worker leaves device discovery available. CPU-only builds and CPU-storage paths do not start this work. The existing process check precedes the one-time initialization guard. [Device initialization](../../../src/runtime/metal_storage.cpp)

For a nonempty prepared dimension, its known first kernel lets queue creation and optional archive loading overlap portable Metal-library creation. Required work falls back to sequential execution if a worker cannot start. The tasks join before runtime publication or exception propagation. Each worker owns an autorelease pool, and failures retain their descriptions safely. Other first GPU routes keep the existing lazy archive policy. [Runtime initialization](../../../src/runtime/metal_compute.cpp) · [Prepared-dimension hint](../../../src/runtime/gpu_relational_join.cpp)

Both measured engines use the identical PR #16 pipeline archive, including its **15.82 MiB** size and SHA-256 `0d4fb791a0e8a8d83ae6ed063bb17a3c3a33c80a4c9c597ba8f4eeb136304d96`. Its loading remains timed. The optional archive's build cost and compatibility limits are documented in the [PR #16 report](m4-max-2026-11-07-pipeline-startup.md). Missing, corrupt, incompatible and unmatched archives retain compiler fallback.

Apple documents that [CFPreferences is thread-safe](https://developer.apple.com/documentation/corefoundation/preferences-utilities?language=objc) and describes safe shared-object queries in its [Core Foundation threading guidance](https://developer.apple.com/library/archive/documentation/Cocoa/Conceptual/Multithreading/ThreadSafetySummary/ThreadSafetySummary.html). The warmups query and release metadata through public APIs; they do not modify preferences.

## Diagnostic basis and screening

The PR #16 trace placed 8.59–8.96 ms in first device initialization and only 0.018–0.022 ms in the first buffer allocation. The original throwaway allocation probe stays in place. A sampled native process showed Foundation bundle/preferences setup and driver loading on the enumeration path; stack samples identify work but do not partition elapsed time precisely.

Exploratory public-API controls did not justify replacing device enumeration with default-device, display-device or observer selection. The caller already had user-interactive QoS, and scoped QoS overrides did not improve complete initialization. Narrowing umbrella headers alone was also insufficient. Sequential Foundation warmups did not help; joined overlap justified the real-adapter experiment. A same-API GCD warmup variant did not improve complete first-query timing consistently, so the explicit bounded-thread implementation was retained. These screening runs used different loading contexts and are excluded from the final speedup and crossover claims.

## Timing and workload

Each fresh ordinary fact frame runs `amount > 0`, a left join to a shared customer dimension, and grouped row count, non-null amount count and Int64 sum, preserving the null-region group. Stock collects one optimized lazy query per frame. Both Metal arms prepare one owned dimension snapshot and GPU index, then snapshot each fresh fact key and amount. Inputs have four chunks per column, different data and disjoint mutable fact buffers; all original frames remain live throughout the sequence. The 1M/16M cases use 1,048,576/16,777,216 facts and 131,072/2,097,152 dimension rows.

Every randomized block runs all three engines on Polars 1.3.0 and 1.44.2 in separate fresh processes, sequentially with 16 Polars threads. The cumulative clock starts before adapter import and includes native loading, metadata setup, context/device initialization, all prerequisite workers and joins, dimension snapshots/indexing, queue/library/archive creation, every fact snapshot, GPU submission and wait, result export and final ordering. Interpreter startup, common dependency imports, fixture generation, oracle comparison and final dimension disposal are excluded consistently. Python bytecode is precompiled for both native arms. OS and driver caches may persist between processes.

Primary schedules use 20 blocks with sixteen 1M facts or eight 16M facts per worker. Confirmations use ten blocks and change both scheduling and later-fact seeds. Median crossover is the earliest measured prefix with a lower cumulative median at that prefix and every subsequent prefix. The 90% criterion applies the same sustained rule to paired wins. Every result is fully checked against the pinned independent NumPy oracle, including schema, order and nulls. [Fixture and oracle](../../polars_relational/fixture.py) · [Runner](../../polars_relational/prepared_dimension.py)

## Reproduce

Use the [pinned wheel setup](m4-max-2026-11-06-stock.md#reproduce). The recorded host is an Apple M4 Max with 128 GiB, macOS 26.6.2, Python 3.13.3, PyArrow 20.0.0, NumPy 2.5.2 and UInt32 Polars indices. From the frozen candidate checkout:

```sh
git worktree add --detach .build/star-pr16 4de901cd3d05b91e2971c5a0ce28c5c712b41fab
cmake -S .build/star-pr16 -B .build/star-pr16-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake -S . -B .build/star-context-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake --build .build/star-pr16-metal --target macore -j 8
cmake --build .build/star-context-metal --target macore -j 8
run_context() {
  python3 -B -m bench.polars_relational.prepared_dimension \
    --python .build/star-pl130/bin/python --python .build/star-pl1442/bin/python \
    --library .build/star-context-metal/libmetalarrow.dylib \
    --reference-tree .build/star-pr16 --reference-library .build/star-pr16-metal/libmetalarrow.dylib \
    --threads 16 --host 'Apple M4 Max, 128 GiB' --fact-import direct --reference-label pr16 "$@"
}
run_context --size 1M --batches 16 --blocks 20 --seed 20261110 --fact-seed 20261108 --out .build/context-1m.json.gz
run_context --size 16M --batches 8 --blocks 20 --seed 20261106 --fact-seed 20261108 --out .build/context-16m.json.gz
run_context --size 1M --batches 16 --blocks 10 --seed 20261111 --fact-seed 20261109 --out .build/context-1m-confirmation.json.gz
run_context --size 16M --batches 8 --blocks 10 --seed 20261107 --fact-seed 20261109 --out .build/context-16m-confirmation.json.gz

python3 -B -m bench.polars_relational.startup_profile \
  --python .build/star-pl130/bin/python --python .build/star-pl1442/bin/python \
  --build pr16 .build/star-pr16 .build/star-pr16-metal/libmetalarrow.dylib \
  --build direct_snapshot . .build/star-context-metal/libmetalarrow.dylib \
  --blocks 3 --batches 2 --threads 16 --seed 20261115 --fact-seed 20261108 \
  --out .build/context-profile.json.gz
```

Keep each `metal_arrow_pipelines.metalarc` beside its corresponding library when relocating a build. Runtime loading is timed; offline compilation of both native builds remains outside query timing. Raw files record source commits, source/library/archive fingerprints, wheel fingerprints, schedules, per-frame measurements and oracle hashes. Native-trace metadata includes its instrumentation header and source patch.

## Verification and scope

The four timed schedules produced **4,320 fully sorted results across 360 fresh processes**. Independent audit checked every result against the pinned PR #16 oracle, including the null-region group, and verified source/build fingerprints, copy receipts, dispatch counts, schedules, cumulative arithmetic and crossover calculations. Each Metal sequence issued one GPU dimension-index build and one fused scan per fact, with zero borrowed fact bytes. The formal phase profile and native-trace run each verified another 48 outputs.

Metal CTest passed 43/43 and CPU CTest passed 22/22. Full Python `tests/s1` discovery ran 207 tests per backend successfully, including two expected Metal skips and 42 CPU skips. Both Polars versions passed 81 Metal tests; CPU Polars ran 66 tests with 17 expected skips per wheel. The pandas suite passed 65/65. Actual wheel installation and the previous PR #15/#16 libraries were checked with the adapter.

Archive controls cover relocated valid, missing and corrupt assets, unarchived kernels, and compiler fallback. The explicit archive-OFF library passed its controls with a stale valid archive deliberately left beside it. Existing native tests cover concurrent first allocation, ownership, memory limits and fork guards; Polars tests cover empty and sparse dimensions and the null-region group. [Archive compatibility tests](../../../tests/polars/test_pipeline_archive.py)

These measurements qualify this four-chunk Int64 workload on one M4 Max. They measure fresh adapter processes while allowing OS and driver caches to persist. Gains on other GPUs, macOS versions and application preference states are not established. The query algorithm and input ownership remain the same; the optimization targets first-use host initialization and preparation.
