# Overlapping caller probing and adapter import against PR #22

**The explicit benchmark prototype passes all six predeclared checks and reaches sustained ≥90% stock wins from three 1M frames on both Polars versions in both schedules. Production remains unchanged at PR #22.**

The first-result median improves by 0.400–0.896 ms across the four 1M cells. Primary complete-startup medians fall from **9.469 → 8.656 ms** on Polars 1.3.0 and **9.339 → 8.678 ms** on 1.44.2. The improvement comes from overlapping adapter import with the caller’s initial native probe, including every import, probe, join and cleanup cost.

At three 1M frames the prototype beats stock in **20/20, 20/20, 10/10 and 9/10** matched blocks (59/60 overall). Each cell satisfies the prespecified sustained rule separately; pooling is not the criterion. The unchanged PR #22 baseline wins 20/20, 17/20, 10/10 and 9/10, so its sustained thresholds are 3, 4, 3 and 3 frames in this round. The prior round’s baseline reached three in all four cells; these results do not establish universal cross-round reliability.

This qualifies an explicitly selected **benchmark-only** implementation at [351603b](https://github.com/tabulai/metal-arrow/commit/351603b472f477e0feada72ed8df54f10764d078). It does not install or automatically enable a new startup path. Production integration and broader interruption/lifecycle hardening would be separate work.

The result is not a general throughput win. At 16M on current Polars, the primary first result regresses **36.851 → 37.468 ms**, and the eight-frame total regresses **84.578 → 85.205 ms**. On old Polars, the 1M confirmation’s final 16-frame median also regresses, **33.392 → 33.531 ms**. All losses and paired counts appear below. Both native arms still beat stock from the first 16M frame in every matched block.

## Predeclared end-to-end qualification

All six strict comparisons pass using full-precision medians. The two startup checks use the **20-block primary end-to-end `startup_ms`** values, not three-block diagnostic context or wall times. This choice was fixed before any screen results because overlap changes where context/import work is charged. [Final policy](m4-max-2026-11-07-context-prepare-qualification-policy.json) · [Preserved preliminary diagnostic draft](m4-max-2026-11-07-context-prepare-qualification-policy-draft-diagnostic.json) · [Exact evaluation](m4-max-2026-11-07-context-prepare-qualification-result.json)

| Cell | Metric | PR #22 ms | Prototype ms | Required improvement |
| --- | --- | --- | --- | --- |
| 1m/1.3.0 | first_result_ms | 17.168813 | 16.394125 | Pass |
| 1m/1.44.2 | first_result_ms | 17.148229 | 16.748708 | Pass |
| 1m-confirmation/1.3.0 | first_result_ms | 17.637813 | 16.741375 | Pass |
| 1m-confirmation/1.44.2 | first_result_ms | 17.485917 | 16.981542 | Pass |
| 1m/1.3.0 | startup_ms | 9.469230 | 8.655812 | Pass |
| 1m/1.44.2 | startup_ms | 9.339167 | 8.678104 | Pass |

## Three-frame reliability and sustained break-even

A threshold must hold at that prefix and every later measured prefix. A dash means no sustained threshold was established. The ≥90% rule is an empirical matched-block win rate, not a statistical confidence bound.

| 1M schedule | Polars | PR #22 frame-three wins vs stock | Prototype frame-three wins vs stock | PR #22 ≥90% threshold | Prototype ≥90% threshold |
| --- | --- | --- | --- | --- | --- |
| Primary | 1.3.0 | 20/20 | 20/20 | 3 | 3 |
| Primary | 1.44.2 | 17/20 | 20/20 | 4 | 3 |
| Confirmation | 1.3.0 | 10/10 | 10/10 | 3 | 3 |
| Confirmation | 1.44.2 | 9/10 | 9/10 | 3 | 3 |

| Facts | Schedule | Polars | Prototype vs stock median | Prototype vs stock ≥90% | Prototype vs PR #22 median | Prototype vs PR #22 ≥90% | PR #22 vs stock median / ≥90% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1M | Primary | 1.3.0 | 3 | 3 | 1 | 5 | 3 / 3 |
| 1M | Primary | 1.44.2 | 3 | 3 | 1 | — | 3 / 4 |
| 16M | Primary | 1.3.0 | 1 | 1 | 1 | — | 1 / 1 |
| 16M | Primary | 1.44.2 | 1 | 1 | — | — | 1 / 1 |
| 1M | Confirmation | 1.3.0 | 3 | 3 | — | — | 3 / 3 |
| 1M | Confirmation | 1.44.2 | 3 | 3 | 1 | — | 3 / 3 |
| 16M | Confirmation | 1.3.0 | 1 | 1 | 1 | — | 1 / 1 |
| 16M | Confirmation | 1.44.2 | 1 | 1 | 8 | — | 1 / 1 |

## First result and crossover region

Cumulative medians are milliseconds from before all helper/adapter imports, including complete startup and dimension preparation. Paired wins compare matching blocks. Differences of marginal medians and paired-win counts are distinct statistics.

| Facts | Schedule | Polars | Frames | Prototype | PR #22 | Stock | Wins vs PR #22 | Wins vs stock |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1M | Primary | 1.3.0 | 1 | 16.394 | 17.169 | 8.356 | 17/20 | 0/20 |
| 1M | Primary | 1.3.0 | 3 | 18.516 | 19.456 | 21.375 | 17/20 | 20/20 |
| 1M | Primary | 1.3.0 | 4 | 19.542 | 20.530 | 27.399 | 17/20 | 20/20 |
| 1M | Primary | 1.3.0 | 16 | 31.790 | 33.244 | 98.796 | 18/20 | 20/20 |
| 1M | Primary | 1.44.2 | 1 | 16.749 | 17.148 | 8.131 | 18/20 | 0/20 |
| 1M | Primary | 1.44.2 | 3 | 19.160 | 19.606 | 20.729 | 19/20 | 20/20 |
| 1M | Primary | 1.44.2 | 4 | 20.178 | 20.675 | 26.798 | 17/20 | 20/20 |
| 1M | Primary | 1.44.2 | 16 | 32.646 | 33.090 | 96.202 | 9/20 | 20/20 |
| 16M | Primary | 1.3.0 | 1 | 36.032 | 36.911 | 140.822 | 10/20 | 20/20 |
| 16M | Primary | 1.3.0 | 8 | 83.397 | 84.358 | 1075.509 | 14/20 | 20/20 |
| 16M | Primary | 1.44.2 | 1 | 37.468 | 36.851 | 113.599 | 8/20 | 20/20 |
| 16M | Primary | 1.44.2 | 8 | 85.205 | 84.578 | 845.081 | 10/20 | 20/20 |
| 1M | Confirmation | 1.3.0 | 1 | 16.741 | 17.638 | 8.191 | 9/10 | 0/10 |
| 1M | Confirmation | 1.3.0 | 3 | 19.060 | 19.814 | 20.853 | 7/10 | 10/10 |
| 1M | Confirmation | 1.3.0 | 4 | 20.277 | 20.953 | 27.108 | 8/10 | 10/10 |
| 1M | Confirmation | 1.3.0 | 16 | 33.531 | 33.392 | 98.931 | 4/10 | 10/10 |
| 1M | Confirmation | 1.44.2 | 1 | 16.982 | 17.486 | 8.400 | 7/10 | 0/10 |
| 1M | Confirmation | 1.44.2 | 3 | 19.485 | 19.685 | 20.604 | 7/10 | 9/10 |
| 1M | Confirmation | 1.44.2 | 4 | 20.554 | 20.870 | 26.444 | 7/10 | 10/10 |
| 1M | Confirmation | 1.44.2 | 16 | 33.107 | 34.018 | 97.805 | 8/10 | 10/10 |
| 16M | Confirmation | 1.3.0 | 1 | 35.916 | 37.503 | 141.894 | 6/10 | 10/10 |
| 16M | Confirmation | 1.3.0 | 8 | 83.344 | 85.127 | 1085.704 | 6/10 | 10/10 |
| 16M | Confirmation | 1.44.2 | 1 | 36.788 | 37.164 | 114.457 | 6/10 | 10/10 |
| 16M | Confirmation | 1.44.2 | 8 | 84.956 | 85.194 | 847.325 | 5/10 | 10/10 |

## Startup, preparation and later queries

Each later-query value is the median within each process after its first query, then the median across blocks. Stage medians do not add to cumulative medians. The query kernel and import algorithm are unchanged; later-query results and losses are reported without attributing them to a new throughput optimization.

| Facts | Schedule | Polars | Prototype startup | PR #22 startup | Prototype prepare | PR #22 prepare | Prototype later query | PR #22 later query | Stock later query |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1M | Primary | 1.3.0 | 8.656 | 9.469 | 5.547 | 5.526 | 1.073 | 1.156 | 6.048 |
| 1M | Primary | 1.44.2 | 8.678 | 9.339 | 5.499 | 5.402 | 1.131 | 1.099 | 5.809 |
| 16M | Primary | 1.3.0 | 8.928 | 9.763 | 8.055 | 7.956 | 6.628 | 6.866 | 132.455 |
| 16M | Primary | 1.44.2 | 8.949 | 9.574 | 8.065 | 7.990 | 6.657 | 6.718 | 104.010 |
| 1M | Confirmation | 1.3.0 | 9.000 | 9.712 | 5.344 | 5.500 | 1.174 | 1.100 | 6.043 |
| 1M | Confirmation | 1.44.2 | 8.912 | 9.507 | 5.592 | 5.288 | 1.122 | 1.102 | 5.916 |
| 16M | Confirmation | 1.3.0 | 9.174 | 9.959 | 8.213 | 7.984 | 6.739 | 6.793 | 133.736 |
| 16M | Confirmation | 1.44.2 | 9.116 | 9.721 | 7.947 | 8.251 | 6.780 | 6.956 | 103.942 |

## Diagnostic walls and nested spans

Three fresh processes per cell provide diagnostics; they do not decide qualification. Complete startup-ready wall, dimension and first query form the non-overlapping phase partition. Hook setup is inside startup wall; inter-stage gaps remain in cold wall. Import, raw probe and ordinary context spans can overlap or nest and cannot be added. [Phase samples](m4-max-2026-11-07-context-prepare-profile.json.gz)

| Facts | Polars | Build | Startup wall | Adapter span | Ordinary context | Hook setup | Dimension | First query | Phase sum | Inter-stage gaps | Cold wall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1M | 1.3.0 | PR #22 | 10.129 | 0.967 | 8.053 | 1.050 | 5.425 | 2.320 | 17.814 | 0.099 | 17.911 |
| 1M | 1.3.0 | Prototype | 8.727 | 2.447 | 0.246 | 0.026 | 5.679 | 2.245 | 16.585 | 0.068 | 16.653 |
| 1M | 1.44.2 | PR #22 | 9.132 | 0.987 | 8.123 | 0.022 | 5.165 | 2.667 | 16.995 | 0.112 | 17.108 |
| 1M | 1.44.2 | Prototype | 8.447 | 1.133 | 0.257 | 0.027 | 5.645 | 2.684 | 16.650 | 0.075 | 16.723 |
| 16M | 1.3.0 | PR #22 | 10.531 | 1.131 | 8.201 | 1.187 | 7.861 | 15.296 | 33.931 | 0.105 | 34.046 |
| 16M | 1.3.0 | Prototype | 8.829 | 2.621 | 0.250 | 0.025 | 8.001 | 16.592 | 33.172 | 0.076 | 33.257 |
| 16M | 1.44.2 | PR #22 | 9.964 | 1.285 | 8.621 | 0.026 | 8.117 | 17.981 | 35.407 | 0.127 | 35.515 |
| 16M | 1.44.2 | Prototype | 8.797 | 1.297 | 0.244 | 0.027 | 7.841 | 16.814 | 33.652 | 0.077 | 33.729 |

Old-Polars native-hook setup measures 1.050–1.187 ms in the reference and about 0.025 ms in the prototype, while its adapter span grows from 0.967–1.131 ms to 2.447–2.621 ms. Work shifts between import and diagnostic hook setup. Full walls retain the cost, and the formal policy uses uninstrumented end-to-end startup precisely to avoid qualifying on that profile artifact.

| Facts | Polars | Raw load | Raw bind | Raw create | Raw allocation | Join | Buffer release | Context release | Ordinary context | Import/probe overlap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1M | 1.3.0 | 1.514 | 0.027 | 0.005 | 6.561 | 0.007 | 0.004 | 0.011 | 0.246 | 2.447 |
| 1M | 1.44.2 | 1.469 | 0.028 | 0.006 | 6.340 | 0.007 | 0.004 | 0.010 | 0.257 | 1.133 |
| 16M | 1.3.0 | 1.561 | 0.033 | 0.007 | 6.523 | 0.007 | 0.004 | 0.010 | 0.250 | 2.621 |
| 16M | 1.44.2 | 1.556 | 0.029 | 0.006 | 6.474 | 0.010 | 0.004 | 0.011 | 0.244 | 1.297 |

## Native evidence for the mechanism

Both arms use one identical instrumented PR #22 core. All 24 processes/48 outputs pass independent source/header/patch/binary/archive, native-thread and absolute-timing audits. The prototype shows importer/probe and importer/device overlap in all 12 traces. [Raw native spans and instrumentation](m4-max-2026-11-07-context-prepare-native-profile.json.gz) · [Independent native summary](m4-max-2026-11-07-context-prepare-native-audit-summary.json)

| Facts | Polars | PR #22 device | Prototype device | PR #22 enumeration | Prototype enumeration | Import/probe overlap | Import/device overlap | Prerequisite join |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1M | 1.3.0 | 6.247 | 6.420 | 6.184 | 6.368 | 2.321 | 2.319 | 0.010 |
| 1M | 1.44.2 | 6.300 | 6.625 | 6.233 | 6.561 | 1.208 | 1.207 | 0.011 |
| 16M | 1.3.0 | 6.296 | 6.509 | 6.234 | 6.453 | 2.589 | 2.588 | 0.010 |
| 16M | 1.44.2 | 6.374 | 6.460 | 6.301 | 6.401 | 1.276 | 1.275 | 0.011 |

First-device time is **longer in all four prototype trace cells**, rather than reduced. The benefit is scheduling overlap with useful import work. The ordinary context’s roughly 0.25 ms is a second, cached path after the raw probe; it must not be described as eliminating the original device cost.

The first device and allocation stay on the caller’s native thread, distinct from the importer and the five native prerequisite workers. Those prerequisites join before the first allocation. The importer joins and both raw owners are released before ordinary context initialization and startup-ready return. One raw and one ordinary startup allocation are observed for the prototype, versus one ordinary allocation in the baseline. Runtime resource workers join before first dispatch; both archived kernels are used without fallback. All these spans remain inside their enclosing startup/dimension/query walls.

## Scope and mechanism

This is an explicit benchmark-only caller-probe/adapter-import experiment against exact PR #22 (`deb30b111d1927b39df8f537d92e1d566cc46b88`). Production Python, native source, build configuration and defaults remain unchanged. Both arms use the same freshly built PR #22 core library and archive. There is no companion native library and no automatically enabled production startup path.

The helper is imported only after the end-to-end startup timer begins. It starts an owned Python import thread behind a gate, loads the main core on the original caller, binds the small stable context/buffer ABI and creates a temporary raw context. The parallel strategy releases the import gate immediately before the caller's native buffer allocation, allowing full adapter import to overlap the first native device probe. A sequential control uses the same worker and probe, joining the importer before allocation. The raw buffer and context remain owned until the importer has joined, are then released, and the ordinary `get_context` path runs before returning. All module loading, thread/mask operations, both main-core loading/probe paths, native owner releases, joins and final cleanup are timed.

This is scheduling overlap, not a claim that Python bytecode executes on multiple cores simultaneously. Native diagnostics measure intersections of the importer interval with the caller's probe, device initialization and enumeration. An overlap can be real without an end-to-end gain. The ordinary context probe is expected to become short after the raw probe; this relocates work within startup and does not eliminate that work.

The helper remains experimental. Selected failure and injected KeyboardInterrupt cleanup paths and signal-mask restoration are tested. Caller-directed SIGINT deferral is implemented around thread startup; the tests do not establish immunity to arbitrary asynchronous interruption at every Python/native ownership transition. A measured sample must prove a completed, non-ambiguous thread start, distinct caller/importer native thread IDs in the same process, restored caller/worker signal masks, successful raw context/buffer probe, completed join and both native releases. Invalid or failed initialization cannot be counted as a successful fast sample. No production safety guarantee follows from this benchmark.

## Policy fixed before screening

Before any screen or formal result, the six-check qualification rule was updated to fit this mechanism: all four 1M first-result medians and both primary 1M **uninstrumented end-to-end `startup_ms` medians** must improve over exact PR #22. The startup comparisons use the same 20 primary matched blocks per wheel as the authoritative benchmark.

The prior rule required two isolated-context improvements. That boundary is unsuitable when import and probe work overlap, because ordinary context can shrink merely by moving work earlier. A preliminary draft proposed a complete diagnostic startup wall, but profiling-hook setup can shift work between imports and gaps. The final policy instead uses the authoritative end-to-end startup timer; all profile/context timings are diagnostic. This metric change and its rationale were recorded before selection data, and the four first-result checks and six total strict comparisons were preserved. No metric is selected after seeing results.

A reliable three-frame claim separately requires at least 90% matched-block wins over stock from frame three through every later measured prefix in all four 1M version/schedule cells. Apply the same rule to the ordinary PR #22 baseline. The threshold is an empirical win rate, not a statistical confidence bound. PR #22 already reached three frames in all four cells in its last round, although earlier rounds sometimes needed four; reaching three frames alone cannot establish a new code improvement or cross-round stability.

## Workload and reserved schedules

The first frozen fact frame is unchanged. Four independent NumPy oracle banks were generated from exact PR #22 before timing and cross-checked on Polars 1.3.0 and 1.44.2. Every later input and output differs from both the prior PR #22 bank and the other new schedule. Each bank retains generator/source/wheel hashes, complete expected rows and freezing time. Formal harnesses still compute their normal oracle; independent audits compare with the pre-timing banks.

| Schedule | Rows per frame | Frames | Blocks per wheel | Order seed | Later-fact seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primary | 1,048,576 | 16 | 20 | 20270102 | 20261230 |
| Primary | 16,777,216 | 8 | 20 | 20270103 | 20261230 |
| Confirmation | 1,048,576 | 16 | 10 | 20270104 | 20261231 |
| Confirmation | 16,777,216 | 8 | 10 | 20270105 | 20261231 |

The bounded three-arm screen uses previously exercised later-fact seed 20261220 and order seed 20261227, six blocks, two 1M frames and both wheels. Fresh held-out seeds are never used for exploratory choice. Formal phase/native profiles each use three blocks, two frames, both sizes/wheels and order seed 20270106 with fact seed 20261230.

The completed matrix contains 360 fresh processes/4,320 ordered query results, plus 48 profiling processes/96 results. Every frame runs the frozen positive-amount filter, left join and grouped row count/non-null count/Int64 sum, preserving the null-region group. Stock executes one optimized lazy query per frame. Both Metal arms prepare one dimension and import each ordinary mutable key/amount frame through the same snapshot path. Four chunks, distinct facts, disjoint mutable buffers and live original frames are preserved.

## Complete timing and diagnostics

Randomized matched blocks run stock, exact PR #22 and the explicit prototype sequentially in fresh processes, with 16 Polars threads. The cumulative clock starts before any candidate helper or adapter import and includes the complete startup path, dimension preparation/indexing, archive/pipeline loading, every fresh fact import, GPU submit/wait, export and ordered result materialization. Interpreter startup, common Polars/NumPy/PyArrow imports, fixture creation, oracle validation and final dimension disposal are excluded consistently. No candidate-specific preparatory work starts before the clock or survives its startup-ready boundary.

The profile partitions non-overlapping complete startup-ready wall, dimension and first query. The gaps between those stages and full cold wall are retained. Adapter import, raw main-core load/binding/create/allocation/release, join and ordinary context are nested diagnostic spans; never add them as separate savings. Native-hook setup is separately timed inside complete startup wall. Hooks for the ordinary context install only after the raw probe/importer cleanup; first device work is captured by the raw receipt and shared native trace instead. The common corrected `mach_absolute_time` clock permits cross-language containment checks.

Symmetric fresh-process preflights cover both wheels and every normal/diagnostic arm, with bounded child timeouts. First-ever OS signature validation is excluded symmetrically; persistent OS/driver caches remain. This is not reboot-cold measurement. Compilation, oracle generation and correctness testing finish before timing, and no heavy jobs overlap the root-owned performance slot. Before/after guards retain exact source/commit, both core variants, archive, trace header/patch and origin receipts.

## Shared-core provenance

The fresh exact-PR #22 normal build reproduced library SHA-256 `65fe95001fdb95e4f546f82e53653bde57e3a8e401ae442acbb80a74d0fcf3ba` and archive SHA-256 `0d4fb791a0e8a8d83ae6ed063bb17a3c3a33c80a4c9c597ba8f4eeb136304d96` naturally. No archive copy/substitution was needed in this round. Both normal arms use that same path. The fresh diagnostic core also reproduces its prior trace-library bytes and pinned archive; both diagnostic arms share it. There is no newly optimized candidate native binary.

The normal build receipt retains complete source hashes, build commands and generated/selected archive identity. The trace manifest retains original/instrumented/additional source hashes, complete header and patch, source commit, clock, binary and archive hashes. Formal guards verify those files before and after measurement. Installed production artifacts remain unmodified; no new wheel or packaged startup feature is claimed by this experiment.

## Reporting rules

The report retains the full-precision six-check evaluation, baseline and prototype crossover thresholds, all 96 cumulative prefix rows, every 16M cell and all paired losses. Differences of medians, median matched differences and win counts are identified separately. Stage medians do not add to cumulative medians. Validation executed for this round is distinguished from retained prior evidence. Native scheduling overlap is a mechanism check; only the complete end-to-end results decide whether it helps.

## Measured environment

| Component | Configuration |
| --- | --- |
| Host | Apple M4 Max, 128 GiB |
| OS / architecture | macOS 26.6.2 / arm64 |
| Python | 3.13.3 |
| Polars | 1.3.0 and 1.44.2, UInt32 indexes, 16 threads |
| PyArrow / NumPy | 20.0.0 / 2.5.2 |
| Compiler / deployment target | Apple clang 21.0.0 / macOS 15.0 |
| Normal core | Same exact PR #22 Release path in both arms |
| Diagnostic core | Same instrumented exact PR #22 path in both arms |
| Cache state | Fresh process per sample, symmetric preflight, persistent OS/driver caches |

## Prespecified screen

The single bounded screen used the frozen prototype `351603b472f477e0feada72ed8df54f10764d078`, the exact ordinary PR #22 reference, and a sequential ordering control. All three arms shared the same core and archive. It used previously exercised facts only: six randomized blocks, two 1M frames and both Polars versions, with the reserved order/fact seeds. Every one of 72 ordered outputs, complete source/binary/archive receipts, all timing arithmetic and worker/owner lifecycle checks passed. No tuning followed the screen; the held-out formal candidate stayed unchanged.

The sequential control incurred the same import worker, signal-mask/start/join operations, caller load/bind/probe and ordinary context initialization, but joined the importer before the raw allocation. Its importer/probe overlap was zero in all 12 samples. Parallel overlap was positive in all 12 samples, with median intersections of 2.458 ms on Polars 1.3.0 and 1.165 ms on 1.44.2. These intersections establish scheduling overlap; they do not by themselves establish CPU parallel execution or an end-to-end speedup.

| Polars | Arm | Complete startup wall ms | Complete cold wall ms | Paired startup saving vs PR #22 ms | Startup wins vs PR #22 | Paired cold-wall saving vs PR #22 ms | Cold-wall wins vs PR #22 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | PR #22 | 10.095 | 17.715 | — | — | — | — |
| 1.3.0 | Sequential | 10.704 | 18.432 | -0.635 | 0/6 | -0.500 | 0/6 |
| 1.3.0 | Parallel | 8.695 | 16.747 | +1.435 | 6/6 | +1.098 | 6/6 |
| 1.44.2 | PR #22 | 8.967 | 17.183 | — | — | — | — |
| 1.44.2 | Sequential | 9.442 | 17.448 | -0.444 | 1/6 | -0.428 | 1/6 |
| 1.44.2 | Parallel | 8.468 | 16.311 | +0.578 | 6/6 | +0.961 | 6/6 |

Against the sequential control, parallel complete-startup paired savings were 1.991 ms and 1.036 ms, with 6/6 wins per wheel. Complete cold-wall paired savings were 1.846 ms (6/6 wins) and 1.152 ms (5/6 wins), respectively. Paired savings are medians of matched differences, distinct from differences between displayed marginal medians. All screen timings include diagnostic hooks and are selection/mechanism evidence only; the six formal qualification checks use uninstrumented end-to-end first-result and primary startup timings.

[Complete screen samples, exact command and source/receipt snapshots](m4-max-2026-11-07-context-prepare-screen.json.gz)

## Provenance and verification

Measured benchmark prototype: `351603b472f477e0feada72ed8df54f10764d078`; exact PR #22 reference: `deb30b111d1927b39df8f537d92e1d566cc46b88`. The production baseline in PR #22’s historical archive is its `pr21` arm, not the rejected companion experiment. No production files changed here.

Independent audits verify **4,320 complete ordered results across 360 end-to-end processes**, **96 formal profiling outputs across 48 processes**, and **72 screening outputs**. They reconstruct randomized schedules, every prefix median/win vector, independent oracle/null-region rows, import/copy/dispatch receipts, ownership, gate/join/release ordering, caller/worker identities and absolute timing containment. A separate root recomputation agrees with the key results. There is no separate OS sampling run to infer from; raw native intervals are the direct mechanism evidence.

| Pre-timing oracle bank | SHA-256 |
| --- | --- |
| [1m](m4-max-2026-11-07-context-prepare-oracle-1m.json.gz) | `276977d387d0d8ef0f978cf7f4fd75a4f8534d039db9823a00374452ae469974` |
| [16m](m4-max-2026-11-07-context-prepare-oracle-16m.json.gz) | `936ae15ae8aa4b26bd284766c6d31f990923d4b673b38c8ef8c2e6e4e0853ac4` |
| [1m-confirmation](m4-max-2026-11-07-context-prepare-oracle-1m-confirmation.json.gz) | `cbce4a1f97ccc8dc53afb4c1b914d9b55266db56c733f7d34aa06138b5bc1da8` |
| [16m-confirmation](m4-max-2026-11-07-context-prepare-oracle-16m-confirmation.json.gz) | `3d32012cd5aac6b310dd9b968262bef8b59381030c90eb530101117fc1256088` |

[Validation manifest](m4-max-2026-11-07-context-prepare-validation-manifest.json) · [Production Polars checks](m4-max-2026-11-07-context-prepare-production-validation.json) · [Fresh exact-reference build](m4-max-2026-11-07-context-prepare-reference-build.json) · [Symmetric preflights](m4-max-2026-11-07-context-prepare-formal-preflight.json) · [Unchanged before/after identities](m4-max-2026-11-07-context-prepare-formal-identities.json) · [Root independent summary](m4-max-2026-11-07-context-prepare-root-summary.json) · [Separate native-agent E2E recomputation](m4-max-2026-11-07-context-prepare-independent-e2e-check.json) · [Executed audit/orchestration source and outputs](m4-max-2026-11-07-context-prepare-audit-evidence.json.gz)

Validation performed for this round:

- Twelve focused Python tests pass: ABI compatibility, both strategies and caller ownership, overlap opportunity, supported interruption/release/gate cleanup, fallback, importer failure, ambiguous/pre-start handling and fork guards.
- Eight real-core checks pass across both wheels: parallel success, sequential success, library-load failure and interruption cases.
- The existing production Polars Metal suite passes 83/83 per wheel. Prepared and profiling harness smokes each verify 12 outputs; those smokes are correctness evidence, not performance samples.
- Production Python/native/build configuration/defaults are unchanged. The reference core was freshly rebuilt, while the retained installed wheel remains unmodified. No new wheel build, main-core CTest, CPU matrix or pandas matrix is claimed.

The tested thread-start protection is deliberately limited; arbitrary asynchronous exceptions can still make ownership ambiguous. Such starts are rejected as invalid measurements. This prototype’s successful qualification does not establish production readiness or an automatic new default. The explicit implementation is [context_prepare.py](../../polars_relational/context_prepare.py).

## Reproduce the explicit prototype

Use the [pinned wheels](m4-max-2026-11-06-stock.md#reproduce) and recorded host configuration. Ordinary imports keep PR #22 behavior; the benchmark option must be selected explicitly. The following pins the measured code and uses one freshly built PR #22 core for both arms. Build and verify the common archive before comparing. The original normal/trace archives reproduced the pinned bytes naturally; a different freshly generated archive would be a new artifact whose identity must be reported.

```sh
prepare_repo_root="$(pwd)"
prepare_reference="$prepare_repo_root/.build/star-pr22"
prepare_prototype="$prepare_repo_root/.build/star-context-prepare"
prepare_core="$prepare_repo_root/.build/star-pr22-metal"
prepare_python_min="$prepare_repo_root/.build/star-pl130/bin/python"
prepare_python_current="$prepare_repo_root/.build/star-pl1442/bin/python"
git -C "$prepare_repo_root" worktree add --detach "$prepare_reference" deb30b111d1927b39df8f537d92e1d566cc46b88
git -C "$prepare_repo_root" worktree add --detach "$prepare_prototype" 351603b472f477e0feada72ed8df54f10764d078
cmake -S "$prepare_reference" -B "$prepare_core" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake --build "$prepare_core" --target macore -j 8
# Record the actual shared artifact identities; do not silently substitute one.
"$prepare_python_current" - "$prepare_core" "$prepare_reference" <<'IDENTITY'
from pathlib import Path
import hashlib, json, subprocess, sys
build, source = map(Path, sys.argv[1:])
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
archive = build / "metal_arrow_pipelines.metalarc"
receipt = {"git_head": "deb30b111d1927b39df8f537d92e1d566cc46b88", "source_tree": str(source),
    "library_sha256": sha(build / "libmetalarrow.dylib"),
    "pipeline_archive": {"file": archive.name, "size_bytes": archive.stat().st_size, "sha256": sha(archive)},
    "pipeline_archive_selection": {"fresh_output_sha256": sha(archive), "selected_sha256": sha(archive),
                                    "selection": "fresh build output"}}
(build / "build-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
IDENTITY
# Symmetric ordinary and explicit-prototype preflights in fresh processes.
"$prepare_python_current" - "$prepare_python_min" "$prepare_python_current" \
  "$prepare_reference" "$prepare_prototype" "$prepare_core" <<'PREFLIGHT'
import os, subprocess, sys
old, new, reference, prototype, core = sys.argv[1:]
env = {key: value for key, value in os.environ.items() if not key.startswith(("POLARS_", "MA_", "CB_", "CP_"))}
env.update(POLARS_MAX_THREADS="16", PYTHONNOUSERSITE="1")
env.pop("PYTHONPATH", None)
code = """import numpy, pyarrow, polars, sys
if sys.argv[1] == 'none':
    from metal_arrow._context import get_context
    assert get_context().metal
else:
    from bench.polars_relational.context_prepare import initialize_polars
    from bench.polars_relational.prepared_dimension import check_context_prepare_receipt
    adapter, context, receipt = initialize_polars(sys.argv[2], strategy='parallel')
    assert context.metal
    check_context_prepare_receipt(receipt)
"""
for python in (old, new):
    for tree, strategy in ((reference, "none"), (prototype, "parallel")):
        subprocess.run([python, "-B", "-c", code, strategy, core + "/libmetalarrow.dylib"], cwd=prototype,
            env={**env, "PYTHONPATH": tree + "/python", "MA_LIBRARY": core + "/libmetalarrow.dylib"},
            check=True, timeout=30)
PREFLIGHT
run_prepare() (
  cd "$prepare_prototype" || exit
  "$prepare_python_current" -B -m bench.polars_relational.prepared_dimension \
    --python "$prepare_python_min" --python "$prepare_python_current" \
    --library "$prepare_core/libmetalarrow.dylib" \
    --reference-tree "$prepare_reference" --reference-library "$prepare_core/libmetalarrow.dylib" \
    --context-prepare parallel --threads 16 --host 'Apple M4 Max, 128 GiB' \
    --fact-import direct --reference-label pr22 "$@"
)
run_prepare --size 1M --batches 16 --blocks 20 --seed 20270102 --fact-seed 20261230 --out "$prepare_repo_root/.build/prepare-1m.json.gz"
run_prepare --size 16M --batches 8 --blocks 20 --seed 20270103 --fact-seed 20261230 --out "$prepare_repo_root/.build/prepare-16m.json.gz"
run_prepare --size 1M --batches 16 --blocks 10 --seed 20270104 --fact-seed 20261231 --out "$prepare_repo_root/.build/prepare-1m-confirmation.json.gz"
run_prepare --size 16M --batches 8 --blocks 10 --seed 20270105 --fact-seed 20261231 --out "$prepare_repo_root/.build/prepare-16m-confirmation.json.gz"
(
  cd "$prepare_prototype" || exit
  "$prepare_python_current" -B -m bench.polars_relational.startup_profile \
    --python "$prepare_python_min" --python "$prepare_python_current" \
    --build pr22 "$prepare_reference" "$prepare_core/libmetalarrow.dylib" \
    --build direct_snapshot "$prepare_prototype" "$prepare_core/libmetalarrow.dylib" \
    --context-prepare direct_snapshot parallel \
    --blocks 3 --batches 2 --threads 16 --seed 20270106 --fact-seed 20261230 \
    --out "$prepare_repo_root/.build/prepare-profile.json.gz"
)
```

The screening archive retains the exact three-arm command and source snapshots for replaying the sequential ordering control. The native profile retains its shared-core trace header, patch and hashes; instrumented results are mechanism diagnostics, not replacements for the end-to-end schedules. The six-check policy can be evaluated using complete raw first-result and primary startup samples without any profile decomposition.

## Every cumulative prefix

All 96 version/prefix rows are retained. Medians are milliseconds; paired wins preserve every later loss and PR #22’s own stock comparison.

### 1M primary

[Raw samples](m4-max-2026-11-07-context-prepare-1m.json.gz) · 20 matched blocks per wheel

| Polars | Frames | Prototype | PR #22 | Stock | Prototype wins vs PR #22 | Prototype wins vs stock | PR #22 wins vs stock |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.3.0 | 1 | 16.394 | 17.169 | 8.356 | 17/20 | 0/20 | 0/20 |
| 1.3.0 | 2 | 17.525 | 18.384 | 15.085 | 17/20 | 0/20 | 0/20 |
| 1.3.0 | 3 | 18.516 | 19.456 | 21.375 | 17/20 | 20/20 | 20/20 |
| 1.3.0 | 4 | 19.542 | 20.530 | 27.399 | 17/20 | 20/20 | 20/20 |
| 1.3.0 | 5 | 20.559 | 21.600 | 33.396 | 18/20 | 20/20 | 20/20 |
| 1.3.0 | 6 | 21.543 | 22.745 | 39.201 | 18/20 | 20/20 | 20/20 |
| 1.3.0 | 7 | 22.560 | 23.902 | 45.045 | 18/20 | 20/20 | 20/20 |
| 1.3.0 | 8 | 23.658 | 24.874 | 51.101 | 18/20 | 20/20 | 20/20 |
| 1.3.0 | 9 | 24.713 | 26.094 | 57.322 | 19/20 | 20/20 | 20/20 |
| 1.3.0 | 10 | 25.756 | 27.300 | 63.296 | 19/20 | 20/20 | 20/20 |
| 1.3.0 | 11 | 26.849 | 28.423 | 69.069 | 19/20 | 20/20 | 20/20 |
| 1.3.0 | 12 | 27.762 | 29.559 | 74.845 | 19/20 | 20/20 | 20/20 |
| 1.3.0 | 13 | 28.671 | 30.484 | 80.949 | 18/20 | 20/20 | 20/20 |
| 1.3.0 | 14 | 29.687 | 31.147 | 86.770 | 18/20 | 20/20 | 20/20 |
| 1.3.0 | 15 | 30.656 | 32.103 | 92.755 | 18/20 | 20/20 | 20/20 |
| 1.3.0 | 16 | 31.790 | 33.244 | 98.796 | 18/20 | 20/20 | 20/20 |
| 1.44.2 | 1 | 16.749 | 17.148 | 8.131 | 18/20 | 0/20 | 0/20 |
| 1.44.2 | 2 | 18.057 | 18.435 | 14.685 | 18/20 | 0/20 | 0/20 |
| 1.44.2 | 3 | 19.160 | 19.606 | 20.729 | 19/20 | 20/20 | 17/20 |
| 1.44.2 | 4 | 20.178 | 20.675 | 26.798 | 17/20 | 20/20 | 20/20 |
| 1.44.2 | 5 | 21.247 | 21.785 | 32.641 | 16/20 | 20/20 | 20/20 |
| 1.44.2 | 6 | 22.181 | 22.737 | 38.536 | 14/20 | 20/20 | 20/20 |
| 1.44.2 | 7 | 23.066 | 23.760 | 44.339 | 14/20 | 20/20 | 20/20 |
| 1.44.2 | 8 | 24.183 | 24.674 | 50.186 | 15/20 | 20/20 | 20/20 |
| 1.44.2 | 9 | 25.286 | 25.547 | 55.860 | 14/20 | 20/20 | 20/20 |
| 1.44.2 | 10 | 26.551 | 26.791 | 61.586 | 14/20 | 20/20 | 20/20 |
| 1.44.2 | 11 | 27.726 | 27.780 | 67.437 | 12/20 | 20/20 | 20/20 |
| 1.44.2 | 12 | 28.542 | 28.945 | 73.513 | 13/20 | 20/20 | 20/20 |
| 1.44.2 | 13 | 29.595 | 29.856 | 79.134 | 13/20 | 20/20 | 20/20 |
| 1.44.2 | 14 | 30.542 | 30.865 | 84.702 | 11/20 | 20/20 | 20/20 |
| 1.44.2 | 15 | 31.517 | 32.015 | 90.495 | 11/20 | 20/20 | 20/20 |
| 1.44.2 | 16 | 32.646 | 33.090 | 96.202 | 9/20 | 20/20 | 20/20 |

### 16M primary

[Raw samples](m4-max-2026-11-07-context-prepare-16m.json.gz) · 20 matched blocks per wheel

| Polars | Frames | Prototype | PR #22 | Stock | Prototype wins vs PR #22 | Prototype wins vs stock | PR #22 wins vs stock |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.3.0 | 1 | 36.032 | 36.911 | 140.822 | 10/20 | 20/20 | 20/20 |
| 1.3.0 | 2 | 44.163 | 45.319 | 268.697 | 11/20 | 20/20 | 20/20 |
| 1.3.0 | 3 | 50.348 | 51.766 | 398.990 | 13/20 | 20/20 | 20/20 |
| 1.3.0 | 4 | 56.516 | 58.209 | 529.996 | 13/20 | 20/20 | 20/20 |
| 1.3.0 | 5 | 62.972 | 63.604 | 664.139 | 12/20 | 20/20 | 20/20 |
| 1.3.0 | 6 | 69.731 | 70.382 | 798.052 | 12/20 | 20/20 | 20/20 |
| 1.3.0 | 7 | 76.418 | 77.455 | 933.458 | 13/20 | 20/20 | 20/20 |
| 1.3.0 | 8 | 83.397 | 84.358 | 1075.509 | 14/20 | 20/20 | 20/20 |
| 1.44.2 | 1 | 37.468 | 36.851 | 113.599 | 8/20 | 20/20 | 20/20 |
| 1.44.2 | 2 | 45.884 | 45.762 | 217.834 | 9/20 | 20/20 | 20/20 |
| 1.44.2 | 3 | 52.540 | 51.779 | 321.881 | 8/20 | 20/20 | 20/20 |
| 1.44.2 | 4 | 58.822 | 59.036 | 422.909 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 5 | 64.863 | 64.954 | 526.343 | 8/20 | 20/20 | 20/20 |
| 1.44.2 | 6 | 71.024 | 70.642 | 627.458 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 7 | 78.139 | 77.548 | 736.269 | 11/20 | 20/20 | 20/20 |
| 1.44.2 | 8 | 85.205 | 84.578 | 845.081 | 10/20 | 20/20 | 20/20 |

### 1M confirmation

[Raw samples](m4-max-2026-11-07-context-prepare-1m-confirmation.json.gz) · 10 matched blocks per wheel

| Polars | Frames | Prototype | PR #22 | Stock | Prototype wins vs PR #22 | Prototype wins vs stock | PR #22 wins vs stock |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.3.0 | 1 | 16.741 | 17.638 | 8.191 | 9/10 | 0/10 | 0/10 |
| 1.3.0 | 2 | 17.841 | 18.834 | 14.830 | 9/10 | 0/10 | 0/10 |
| 1.3.0 | 3 | 19.060 | 19.814 | 20.853 | 7/10 | 10/10 | 10/10 |
| 1.3.0 | 4 | 20.277 | 20.953 | 27.108 | 8/10 | 10/10 | 10/10 |
| 1.3.0 | 5 | 21.354 | 22.000 | 33.229 | 8/10 | 10/10 | 10/10 |
| 1.3.0 | 6 | 22.522 | 22.786 | 39.243 | 7/10 | 10/10 | 10/10 |
| 1.3.0 | 7 | 23.770 | 23.622 | 45.174 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 8 | 24.872 | 24.479 | 51.246 | 4/10 | 10/10 | 10/10 |
| 1.3.0 | 9 | 25.803 | 25.555 | 57.335 | 4/10 | 10/10 | 10/10 |
| 1.3.0 | 10 | 26.986 | 26.581 | 63.352 | 4/10 | 10/10 | 10/10 |
| 1.3.0 | 11 | 28.037 | 27.762 | 69.316 | 5/10 | 10/10 | 10/10 |
| 1.3.0 | 12 | 29.132 | 28.848 | 75.522 | 5/10 | 10/10 | 10/10 |
| 1.3.0 | 13 | 30.302 | 30.078 | 81.509 | 4/10 | 10/10 | 10/10 |
| 1.3.0 | 14 | 31.382 | 31.129 | 87.244 | 5/10 | 10/10 | 10/10 |
| 1.3.0 | 15 | 32.490 | 32.327 | 93.086 | 4/10 | 10/10 | 10/10 |
| 1.3.0 | 16 | 33.531 | 33.392 | 98.931 | 4/10 | 10/10 | 10/10 |
| 1.44.2 | 1 | 16.982 | 17.486 | 8.400 | 7/10 | 0/10 | 0/10 |
| 1.44.2 | 2 | 18.230 | 18.508 | 14.650 | 7/10 | 0/10 | 0/10 |
| 1.44.2 | 3 | 19.485 | 19.685 | 20.604 | 7/10 | 9/10 | 9/10 |
| 1.44.2 | 4 | 20.554 | 20.870 | 26.444 | 7/10 | 10/10 | 10/10 |
| 1.44.2 | 5 | 21.541 | 22.101 | 32.311 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 6 | 22.442 | 23.314 | 38.294 | 9/10 | 10/10 | 10/10 |
| 1.44.2 | 7 | 23.285 | 24.418 | 44.180 | 10/10 | 10/10 | 10/10 |
| 1.44.2 | 8 | 24.299 | 25.528 | 49.926 | 10/10 | 10/10 | 10/10 |
| 1.44.2 | 9 | 25.453 | 26.609 | 55.882 | 9/10 | 10/10 | 10/10 |
| 1.44.2 | 10 | 26.466 | 27.644 | 61.585 | 9/10 | 10/10 | 10/10 |
| 1.44.2 | 11 | 27.747 | 28.731 | 67.558 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 12 | 28.875 | 29.799 | 73.556 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 13 | 29.876 | 30.825 | 79.527 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 14 | 30.818 | 32.002 | 85.455 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 15 | 31.916 | 33.034 | 91.578 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 16 | 33.107 | 34.018 | 97.805 | 8/10 | 10/10 | 10/10 |

### 16M confirmation

[Raw samples](m4-max-2026-11-07-context-prepare-16m-confirmation.json.gz) · 10 matched blocks per wheel

| Polars | Frames | Prototype | PR #22 | Stock | Prototype wins vs PR #22 | Prototype wins vs stock | PR #22 wins vs stock |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.3.0 | 1 | 35.916 | 37.503 | 141.894 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 2 | 43.420 | 45.072 | 269.589 | 7/10 | 10/10 | 10/10 |
| 1.3.0 | 3 | 49.360 | 51.231 | 406.320 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 4 | 56.542 | 56.971 | 540.547 | 5/10 | 10/10 | 10/10 |
| 1.3.0 | 5 | 63.108 | 64.106 | 675.983 | 5/10 | 10/10 | 10/10 |
| 1.3.0 | 6 | 69.398 | 71.668 | 808.318 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 7 | 76.105 | 78.334 | 944.608 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 8 | 83.344 | 85.127 | 1085.704 | 6/10 | 10/10 | 10/10 |
| 1.44.2 | 1 | 36.788 | 37.164 | 114.457 | 6/10 | 10/10 | 10/10 |
| 1.44.2 | 2 | 45.555 | 45.520 | 217.718 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 3 | 51.915 | 51.916 | 325.206 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 4 | 59.097 | 58.540 | 428.054 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 5 | 65.579 | 64.165 | 528.613 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 6 | 71.455 | 70.669 | 632.312 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 7 | 78.111 | 77.998 | 741.301 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 8 | 84.956 | 85.194 | 847.325 | 5/10 | 10/10 | 10/10 |
