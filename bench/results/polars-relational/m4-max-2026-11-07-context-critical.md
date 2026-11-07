# Caller-bounded startup worker QoS against PR #20

**The caller-bounded QoS prototype fails the predeclared retention test; the default retains PR #20 startup.**

It improves 0/4 of the required 1M first-result medians and 1/2 of the required 1M context medians. All six comparisons had to improve; 1/6 pass. The tested implementation remains reproducible at [prototype commit c4fa00e](https://github.com/tabulai/metal-arrow/commit/c4fa00e1550ccc7449a04dc66e7a9522ced793eb).

These runs do not establish reliable three-frame wins on both versions in both schedules. Median crossover and the ≥90% paired-win criterion are reported separately below.

Some cells improve, but the fixed retention rule rejects changing the default. This finding does not imply that the QoS policy is slower in every workload or sample.

At three 1M frames, candidate wins over stock are 18/20 (primary, Polars 1.3.0), 16/20 (primary, Polars 1.44.2), 8/10 (confirmation, Polars 1.3.0), 7/10 (confirmation, Polars 1.44.2).

No query kernel, input-snapshot algorithm or Python implementation changed. The intended effect is changing the scheduling of existing prerequisite work; all later-prefix results and paired losses remain in the appendix.

First-result median differences (PR #20 minus prototype) span -0.198 to -0.036 ms across the four 1M cells. Positive means the prototype is faster.

Formal 1M context medians (PR #20 → prototype) are 8.203 → 8.301 ms (1.3.0), 8.159 → 8.054 ms (1.44.2).

At 16M, the prototype improves first-result medians in 1/4 cells and final eight-frame medians in 1/4. All 16M paired losses and later-query medians are reported; this startup prototype does not establish a general throughput improvement.

The retained PR #20 baseline reaches sustained ≥90% stock wins at 3 frames (primary, 1.3.0), 4 frames (primary, 1.44.2), 3 frames (confirmation, 1.3.0), 4 frames (confirmation, 1.44.2).

## Predeclared retention test

The comparisons below use full-precision medians; displayed rounding does not determine the outcome. The rule was fixed before the formal results. [Policy](m4-max-2026-11-07-context-critical-retention-policy.json) · [Exact evaluation](m4-max-2026-11-07-context-critical-retention-result.json)

| Cell | Metric | PR #20 ms | Prototype ms | Required improvement |
| --- | --- | ---: | ---: | --- |
| 1m/1.3.0 | first_result_ms | 17.164500 | 17.362333 | Fail |
| 1m/1.44.2 | first_result_ms | 17.291646 | 17.385604 | Fail |
| 1m-confirmation/1.3.0 | first_result_ms | 17.631000 | 17.763896 | Fail |
| 1m-confirmation/1.44.2 | first_result_ms | 17.960521 | 17.996271 | Fail |
| 1M/1.3.0 | context_ms | 8.203375 | 8.301292 | Fail |
| 1M/1.44.2 | context_ms | 8.159042 | 8.053625 | Pass |

## Break-even including startup and preparation

Every threshold must hold at that prefix and every later measured prefix. A dash means no sustained threshold was established.

| Facts | Schedule | Polars | vs stock median | vs stock ≥90% | vs PR #20 median | vs PR #20 ≥90% |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1M | Primary | 1.3.0 | 3 | 3 | — | — |
| 1M | Primary | 1.44.2 | 3 | 4 | 3 | — |
| 16M | Primary | 1.3.0 | 1 | 1 | — | — |
| 16M | Primary | 1.44.2 | 1 | 1 | 1 | — |
| 1M | Confirmation | 1.3.0 | 3 | 4 | — | — |
| 1M | Confirmation | 1.44.2 | 3 | 4 | — | — |
| 16M | Confirmation | 1.3.0 | 1 | 1 | — | — |
| 16M | Confirmation | 1.44.2 | 1 | 1 | — | — |

| Facts | Schedule | Polars | PR #20 vs stock median | PR #20 vs stock ≥90% |
| --- | --- | --- | ---: | ---: |
| 1M | Primary | 1.3.0 | 3 | 3 |
| 1M | Primary | 1.44.2 | 3 | 4 |
| 16M | Primary | 1.3.0 | 1 | 1 |
| 16M | Primary | 1.44.2 | 1 | 1 |
| 1M | Confirmation | 1.3.0 | 3 | 3 |
| 1M | Confirmation | 1.44.2 | 3 | 4 |
| 16M | Confirmation | 1.3.0 | 1 | 1 |
| 16M | Confirmation | 1.44.2 | 1 | 1 |

## First result and crossover region

Times are cumulative medians in milliseconds from before adapter import. Paired wins compare matched blocks.

| Facts | Schedule | Polars | Frames | Prototype | PR #20 | Stock | Wins vs PR #20 | Wins vs stock |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | Primary | 1.3.0 | 1 | 17.362 | 17.164 | 8.191 | 10/20 | 0/20 |
| 1M | Primary | 1.3.0 | 3 | 19.643 | 19.450 | 20.808 | 9/20 | 18/20 |
| 1M | Primary | 1.3.0 | 4 | 20.535 | 20.524 | 26.785 | 10/20 | 20/20 |
| 1M | Primary | 1.3.0 | 16 | 32.992 | 32.885 | 97.707 | 10/20 | 20/20 |
| 1M | Primary | 1.44.2 | 1 | 17.386 | 17.292 | 8.085 | 8/20 | 0/20 |
| 1M | Primary | 1.44.2 | 3 | 19.586 | 19.736 | 20.508 | 11/20 | 16/20 |
| 1M | Primary | 1.44.2 | 4 | 20.551 | 20.890 | 26.498 | 12/20 | 20/20 |
| 1M | Primary | 1.44.2 | 16 | 32.406 | 33.313 | 96.680 | 12/20 | 20/20 |
| 16M | Primary | 1.3.0 | 1 | 37.254 | 36.482 | 141.527 | 12/20 | 20/20 |
| 16M | Primary | 1.3.0 | 8 | 83.740 | 83.265 | 1077.476 | 9/20 | 20/20 |
| 16M | Primary | 1.44.2 | 1 | 37.099 | 37.118 | 111.791 | 9/20 | 20/20 |
| 16M | Primary | 1.44.2 | 8 | 84.381 | 84.767 | 856.994 | 9/20 | 20/20 |
| 1M | Confirmation | 1.3.0 | 1 | 17.764 | 17.631 | 8.254 | 4/10 | 0/10 |
| 1M | Confirmation | 1.3.0 | 3 | 20.104 | 19.809 | 20.791 | 4/10 | 8/10 |
| 1M | Confirmation | 1.3.0 | 4 | 21.124 | 20.986 | 26.764 | 5/10 | 10/10 |
| 1M | Confirmation | 1.3.0 | 16 | 33.964 | 33.160 | 98.701 | 3/10 | 10/10 |
| 1M | Confirmation | 1.44.2 | 1 | 17.996 | 17.961 | 8.024 | 4/10 | 0/10 |
| 1M | Confirmation | 1.44.2 | 3 | 20.205 | 20.532 | 20.734 | 4/10 | 7/10 |
| 1M | Confirmation | 1.44.2 | 4 | 21.015 | 21.519 | 26.686 | 5/10 | 10/10 |
| 1M | Confirmation | 1.44.2 | 16 | 33.600 | 32.793 | 97.255 | 3/10 | 10/10 |
| 16M | Confirmation | 1.3.0 | 1 | 37.225 | 36.772 | 139.789 | 4/10 | 10/10 |
| 16M | Confirmation | 1.3.0 | 8 | 84.525 | 83.857 | 1075.978 | 4/10 | 10/10 |
| 16M | Confirmation | 1.44.2 | 1 | 37.471 | 35.919 | 117.251 | 2/10 | 10/10 |
| 16M | Confirmation | 1.44.2 | 8 | 85.251 | 82.634 | 853.832 | 2/10 | 10/10 |

## Startup, preparation and later queries

Each later-query entry is the median within each process after its first query, then the median across blocks. Individual stage medians do not add to a cumulative median. All schedules are included.

| Facts | Schedule | Polars | Prototype startup | PR #20 startup | Prototype prepare | PR #20 prepare | Prototype later query | PR #20 later query | Stock later query |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | Primary | 1.3.0 | 9.517 | 9.493 | 5.528 | 5.406 | 1.066 | 1.090 | 5.907 |
| 1M | Primary | 1.44.2 | 9.503 | 9.381 | 5.465 | 5.380 | 1.064 | 1.062 | 5.834 |
| 16M | Primary | 1.3.0 | 9.829 | 9.938 | 8.069 | 7.991 | 6.459 | 6.575 | 132.125 |
| 16M | Primary | 1.44.2 | 9.809 | 9.734 | 8.122 | 7.986 | 6.423 | 6.429 | 105.340 |
| 1M | Confirmation | 1.3.0 | 9.842 | 9.903 | 5.516 | 5.586 | 1.121 | 1.072 | 6.020 |
| 1M | Confirmation | 1.44.2 | 9.790 | 9.693 | 5.541 | 5.616 | 1.066 | 1.055 | 5.935 |
| 16M | Confirmation | 1.3.0 | 10.113 | 10.000 | 7.954 | 8.001 | 6.717 | 6.450 | 131.986 |
| 16M | Confirmation | 1.44.2 | 9.828 | 9.885 | 8.016 | 8.062 | 6.534 | 6.830 | 104.784 |

## Formal phase and native diagnostics

Each cell has three fresh processes. FFI setup and the allocation probe are nested inside context time. Cold wall includes all diagnostic setup gaps; phase sums exclude them. The phase profile is diagnostic, and the unmodified end-to-end measurements determine performance. [Phase samples](m4-max-2026-11-07-context-critical-profile.json.gz)

| Facts | Polars | Build | Import | FFI load | Context | Allocation probe | Cold phase sum | Gaps | Cold wall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | PR #20 | 1.024 | 1.667 | 8.203 | 6.523 | 17.594 | 1.195 | 18.789 |
| 1M | 1.3.0 | Prototype | 1.050 | 1.669 | 8.301 | 6.628 | 17.063 | 1.167 | 18.292 |
| 1M | 1.44.2 | PR #20 | 1.029 | 1.642 | 8.159 | 6.499 | 17.054 | 0.102 | 17.156 |
| 1M | 1.44.2 | Prototype | 1.067 | 1.630 | 8.054 | 6.384 | 17.147 | 0.099 | 17.246 |
| 16M | 1.3.0 | PR #20 | 1.179 | 1.764 | 8.242 | 6.402 | 34.230 | 1.247 | 35.477 |
| 16M | 1.3.0 | Prototype | 1.176 | 1.682 | 8.122 | 6.422 | 33.954 | 1.276 | 35.287 |
| 16M | 1.44.2 | PR #20 | 1.201 | 1.688 | 8.100 | 6.377 | 34.329 | 0.108 | 34.435 |
| 16M | 1.44.2 | Prototype | 1.164 | 1.734 | 8.296 | 6.545 | 32.313 | 0.102 | 32.411 |

The old Polars wheel retains substantial profiler setup gaps in both arms. Those gaps are included in cold wall and are not counted as saved work. Native spans overlap and cannot be added. All task labels refer to original work kind rather than launch ordinal. [Native trace and embedded instrumentation](m4-max-2026-11-07-context-critical-native-profile.json.gz)

| Facts | Polars | PR #20 device | Prototype device | QoS setter per worker | Prototype enumeration | PR #20 join | Prototype join |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | 6.432 | 6.408 | 0.001 | 6.304 | 0.008 | 0.009 |
| 1M | 1.44.2 | 6.377 | 6.471 | 0.001 | 6.414 | 0.010 | 0.009 |
| 16M | 1.3.0 | 6.425 | 6.437 | 0.001 | 6.372 | 0.009 | 0.009 |
| 16M | 1.44.2 | 6.400 | 6.461 | 0.001 | 6.398 | 0.011 | 0.010 |

All 12 native samples per build show prerequisite/enumeration overlap and resource-creation overlap. All five workers in each arm finish inside the context timer before the first allocation; runtime workers finish before the first dispatch. Five candidate setter spans remain inside those workers; PR #20 has none. Both kernels use their archived pipelines without fallback. These checks establish timing boundaries and ordering, not a larger speedup than the measured whole-context/result times.

## Measured implementation and scope

The frozen prototype is `c4fa00e1550ccc7449a04dc66e7a9522ced793eb`. The failed qualification restores PR #20 runtime byte for byte in [restore commit 47bd63f](https://github.com/tabulai/metal-arrow/commit/47bd63ff8b7de5bf0d20e5ffd0dfc1b83749490a). The measured prototype changes only the requested QoS of the runtime's five owned, short-lived prerequisite threads. At construction it reads the waiting caller's requested class and relative priority. A worker initially requesting default QoS (21) requests user-initiated (25) only when the caller requests user-initiated (25) or user-interactive (33). For a user-initiated caller, the worker's relative offset is capped at the caller's offset. Other worker classes, lower-priority/unspecified callers and failed reads keep ordinary startup. A failed setter is ignored. The caller's policy is never modified.

These APIs report and set **requested** QoS; they do not guarantee the OS's effective scheduling priority. The bound applies to the requested policy, and the proposed performance mechanism is a scheduling hypothesis. Apple documents those semantics in its [public pthread QoS header](https://github.com/apple-oss-distributions/libpthread/blob/main/include/pthread/qos.h) and explains the scheduling classes in its [task-level work-prioritization guide](https://developer.apple.com/library/archive/documentation/Performance/Conceptual/power_efficiency_guidelines_osx/PrioritizeWorkAtTheTaskLevel.html).

All five task bodies, their order, exception handling, autorelease pools, mandatory joins and original-process guard retain PR #20 behavior. The thread's requested policy ends with its owned thread. Device selection, resource initialization, Python imports/bindings, C ABI, input snapshots, query kernels and pipeline archives are unchanged. All setting/query calls and task joins are inside context initialization and the cumulative query timer.

A separate diagnostic checked 20 contexts and 100 workers across both promotion controls, both wheels, caller classes 33/25/21/17 and negative caller offsets. The caller's requested policy stayed unchanged; successful setters produced the expected requested class/offset, and lower-priority callers were left alone. This validates policy handling, not a performance gain. The formal native trace separately records the five candidate setter spans nested inside their joined prerequisite threads.

## Screening and rejected controls

Fresh samples of the actual PR #20 Python workload still found driver/IOSurface/LaunchServices/preference work. Sampling inflated startup and is used only for call paths. The caller requested class 33 while every baseline prerequisite worker requested class 21. This disproved the initial plan to lower workers to 25 or 21: both clamp controls were no-ops, so neither received a timing screen.

The first six-block screen compared PR #20 with promotions to 25 and 33 using exact PR #20 Python for all arms. Promote25 had positive paired context and complete cold-wall savings on both wheels; promote33 regressed the older wheel's paired complete cold wall. The second six-block screen compared PR #20, promote25, a weak-export relink and their combination. The second screen did **not** reproduce the first promote25 advantage: its complete cold wall lost all six old-wheel pairs and four of six current-wheel pairs. The weak-export controls also lacked a consistent whole-context or complete-wall gain. The QoS25-only prototype was submitted to the fixed formal retention rule despite this inconsistency; no further exploration or tuning used the held-out data.

The weak-export controls relink exactly the same 26 object/static-library inputs, hide only three identified weak data exports, and remove the Mach-O `WEAK_DEFINES` flag while preserving `BINDS_TO_WEAK`. No C ABI, native helper function or Foundation/Metal metadata export is removed. The raw screen embeds original and modified link commands, exact retained input/source/header hashes, complete before/after export lists and origin-build provenance. These controls were rejected, and the formal prototype keeps PR #20 linkage.

A separate loader-only diagnostic without GPU initialization compared the same PR #20 library through ctypes, `RTLD_LAZY` and `RTLD_NOW`, including a first typed native call. An initial run potentially overlapped compilation and is explicitly invalid for timing. In the clean exclusive run, load plus first typed call medians were 0.778 ms (ctypes), 0.831 ms (lazy) and 0.837 ms (now); lazy lost seven of eight paired blocks, and now lost all eight. The clean run supplied no useful lazy-loading advantage; no Python loader change was selected. These narrow diagnostics do not measure a complete Polars query.

The tables below preserve both contradictory screens. Values are milliseconds; positive paired savings mean the control was faster than the paired PR #20 process. Each control has six samples per wheel. First screen: 72 ordered outputs, schedule `20261207`. Second screen: 96 outputs, schedule `20261208`. Both use two 1M facts and the prior later-fact seed `20261130`; neither consumes the held-out formal banks. Exact source/native/archive metadata and symmetric preflights are retained in both archives.

### Requested-QoS screen

| Polars | Control | Context | Context paired saving | Context wins | Cold wall | Cold paired saving | Cold wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | pr20 | 8.243 | — | — | 18.213 | — | — |
| 1.3.0 | qos_promote25 | 8.046 | 0.275 | 4/6 | 17.772 | 0.793 | 5/6 |
| 1.3.0 | qos_inherit33 | 8.144 | 0.161 | 4/6 | 18.295 | -0.035 | 2/6 |
| 1.44.2 | pr20 | 8.162 | — | — | 17.274 | — | — |
| 1.44.2 | qos_promote25 | 8.133 | 0.105 | 4/6 | 17.051 | 0.196 | 5/6 |
| 1.44.2 | qos_inherit33 | 8.078 | 0.022 | 4/6 | 17.072 | 0.354 | 4/6 |

### QoS/weak-export screen

| Polars | Control | Context | Context paired saving | Context wins | Cold wall | Cold paired saving | Cold wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | pr20 | 8.025 | — | — | 17.713 | — | — |
| 1.3.0 | qos_promote25 | 8.181 | -0.109 | 3/6 | 18.649 | -0.761 | 0/6 |
| 1.3.0 | weak_hidden | 8.020 | -0.007 | 3/6 | 17.918 | -0.055 | 3/6 |
| 1.3.0 | weak_qos25 | 8.023 | 0.052 | 4/6 | 17.926 | -0.258 | 2/6 |
| 1.44.2 | pr20 | 8.020 | — | — | 17.096 | — | — |
| 1.44.2 | qos_promote25 | 8.081 | -0.104 | 2/6 | 17.189 | -0.275 | 2/6 |
| 1.44.2 | weak_hidden | 8.026 | -0.049 | 1/6 | 16.739 | 0.068 | 3/6 |
| 1.44.2 | weak_qos25 | 8.301 | -0.114 | 1/6 | 17.538 | -0.723 | 1/6 |

## Predeclared retention rule

Before formal measurements, retention was conditioned on six comparisons: the candidate must have a lower first-result median than PR #20 in all four 1M cells (both wheels in primary and confirmation schedules), and a lower formal context median in both 1M wheel cells. Failure means restoring the PR #20 default and preserving the measured prototype and negative findings. A reliable three-frame claim is separate: the sustained paired-win rate against stock must reach at least 90% from frame three in all four 1M cells. All 16M results, every cumulative prefix and all paired losses remain in the report. The policy is applied at full precision, without rounding before comparison.

## Measured environment

| Component | Configuration |
| --- | --- |
| Host | Apple M4 Max, 128 GiB |
| OS/architecture | macOS 26.6.2, arm64 |
| Python | 3.13.3 |
| Polars wheels | 1.3.0 and 1.44.2, UInt32 index type |
| PyArrow / NumPy | 20.0.0 / 2.5.2 |
| Polars threads | 16 |
| Native build | Release, Metal enabled, offline pipeline archive enabled |
| Compiler / deployment target | Apple clang 21.0.0 / macOS 15.0 |
| Process/OS cache state | Fresh process per sample; symmetric preflight and persistent OS/driver caches |

## Held-out qualification and timing

The formal primary and confirmation banks use separately reserved later-fact seeds 20261210 and 20261211. Their first fact frame is the unchanged frozen fixture; every later fact frame is regenerated and differs from both the PR #20 banks and the other formal schedule. Before formal timing, the independent NumPy oracle was generated from exact PR #20 commit `2ffd2155631e49aaabf70d551d3cf51787db31df`, cross-checked on Polars 1.3.0 and 1.44.2, and frozen with generator/source fingerprints. Each formal harness computes its oracle independently; the audit compares every result with the frozen bank. Screening uses the earlier seed 20261130 and does not consume the held-out formal data.

| Schedule | Facts per frame | Frames | Blocks per wheel | Order seed | Later-fact seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primary | 1,048,576 | 16 | 20 | 20261212 | 20261210 |
| Primary | 16,777,216 | 8 | 20 | 20261213 | 20261210 |
| Confirmation | 1,048,576 | 16 | 10 | 20261214 | 20261211 |
| Confirmation | 16,777,216 | 8 | 10 | 20261215 | 20261211 |

Each ordinary fresh fact frame runs `amount > 0`, a left join to the shared dimension, and grouped row count, non-null count and Int64 sum, including the null-region group. Stock collects one optimized lazy query per frame. Both Metal arms snapshot/index the dimension once and snapshot every fresh fact key and amount. Inputs retain four independent chunks, distinct data and disjoint mutable fact buffers; original frames remain live during the sequence.

Every randomized block runs stock Polars, exact PR #20 and the frozen prototype in sequential fresh processes on both pinned Polars wheels with 16 Polars threads. The cumulative timer starts before adapter import and includes native loading, all first symbol lookups, context/device initialization, every prerequisite and join, dimension imports/indexing, resource/archive setup, every fact snapshot, GPU submission and wait, result export and ordering. Interpreter startup, common imports, fixture generation, oracle validation and final dimension disposal remain outside consistently. Bytecode is precompiled for both native arms. Each library receives the same fresh-process context preflight on both wheels before timing, including common dependency imports and a Metal-context assertion. These preflights symmetrically exclude first-ever OS signature validation. OS/driver caches persist; these are fresh-process measurements, not reboot-cold measurements.

Median crossover is the earliest prefix with a lower cumulative median at that prefix and every later one. The 90% criterion applies the same sustained rule to paired wins. Complete prefix vectors are retained for both candidate-versus-stock and candidate-versus-PR #20 comparisons, plus PR #20's own crossover against stock. Stage medians do not add to a median cumulative total. A difference of separately computed medians and a paired-win count are different statistics and can favor different arms.

The phase and native profiles use three blocks, two facts per process, both sizes/wheels, schedule seed 20261216 and fact seed 20261210. Phase instrumentation preserves the full cold wall and explicitly reports hook-setup gaps; phase sums exclude those gaps and are not substituted for end-to-end timings. The native trace uses Python's `mach_absolute_time()` clock, records every prerequisite and join, and proves that context workers finish before the allocation probe returns and runtime resource workers finish before the first dispatch. Overlapping spans are not summed. Instrumentation source/header/clock and binary/archive fingerprints are embedded in the raw diagnostic archive.

The reference native build was rebuilt directly from exact PR #20 and reproduced the published library byte for byte: SHA-256 `65fe95001fdb95e4f546f82e53653bde57e3a8e401ae442acbb80a74d0fcf3ba`. Both arms keep the matching `metal_arrow_pipelines.metalarc` beside the library. Its loading is timed, while native/offline shader compilation is outside the query clock. The unchanged archive SHA-256 is `0d4fb791a0e8a8d83ae6ed063bb17a3c3a33c80a4c9c597ba8f4eeb136304d96`. These measurements do not establish gains on another driver, GPU or application/preference state.

## Reproduce

Use the [pinned wheels](m4-max-2026-11-06-stock.md#reproduce) on the recorded Apple M4 Max, 128 GiB host with 16 Polars threads. Create separate exact checkouts for both measured arms. The final default restores PR #20. Always run the explicitly pinned prototype checkout below to reproduce the measured candidate. The two exact source trees and their matching native binaries are separate.

```sh
critical_repo_root="$(pwd)"
critical_reference="$critical_repo_root/.build/star-pr20"
critical_prototype="$critical_repo_root/.build/star-critical-prototype"
critical_reference_build="$critical_repo_root/.build/star-pr20-metal"
critical_prototype_build="$critical_repo_root/.build/star-critical-metal"
critical_python_min="$critical_repo_root/.build/star-pl130/bin/python"
critical_python_current="$critical_repo_root/.build/star-pl1442/bin/python"
git -C "$critical_repo_root" worktree add --detach "$critical_reference" 2ffd2155631e49aaabf70d551d3cf51787db31df
git -C "$critical_repo_root" worktree add --detach "$critical_prototype" c4fa00e1550ccc7449a04dc66e7a9522ced793eb
cmake -S "$critical_reference" -B "$critical_reference_build" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake -S "$critical_prototype" -B "$critical_prototype_build" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake --build "$critical_reference_build" --target macore -j 8
cmake --build "$critical_prototype_build" --target macore -j 8
# Symmetric preflight before the fresh-process timing schedules.
"$critical_python_current" - "$critical_python_min" "$critical_python_current" \
  "$critical_reference" "$critical_reference_build" "$critical_prototype" "$critical_prototype_build" <<'PREFLIGHT'
import os, subprocess, sys
env = {key: value for key, value in os.environ.items() if not key.startswith(("POLARS_", "MA_"))}
env.update(POLARS_MAX_THREADS="16", PYTHONNOUSERSITE="1")
env.pop("PYTHONPATH", None)
for python in sys.argv[1:3]:
    for tree, build in ((sys.argv[3], sys.argv[4]), (sys.argv[5], sys.argv[6])):
        subprocess.run([python, "-B", "-c",
            "import numpy, pyarrow, polars; from metal_arrow._context import get_context; assert get_context().metal"],
            cwd=tree, env={**env, "PYTHONPATH": tree + "/python",
                           "MA_LIBRARY": build + "/libmetalarrow.dylib"}, check=True)
PREFLIGHT
run_critical() (
  cd "$critical_prototype" || exit
  "$critical_python_current" -B -m bench.polars_relational.prepared_dimension \
    --python "$critical_python_min" --python "$critical_python_current" \
    --library "$critical_prototype_build/libmetalarrow.dylib" \
    --reference-tree "$critical_reference" --reference-library "$critical_reference_build/libmetalarrow.dylib" \
    --threads 16 --host 'Apple M4 Max, 128 GiB' --fact-import direct --reference-label pr20 "$@"
)
run_critical --size 1M --batches 16 --blocks 20 --seed 20261212 --fact-seed 20261210 --out "$critical_repo_root/.build/critical-1m.json.gz"
run_critical --size 16M --batches 8 --blocks 20 --seed 20261213 --fact-seed 20261210 --out "$critical_repo_root/.build/critical-16m.json.gz"
run_critical --size 1M --batches 16 --blocks 10 --seed 20261214 --fact-seed 20261211 --out "$critical_repo_root/.build/critical-1m-confirmation.json.gz"
run_critical --size 16M --batches 8 --blocks 10 --seed 20261215 --fact-seed 20261211 --out "$critical_repo_root/.build/critical-16m-confirmation.json.gz"
(
  cd "$critical_prototype" || exit
  "$critical_python_current" -B -m bench.polars_relational.startup_profile \
    --python "$critical_python_min" --python "$critical_python_current" \
    --build pr20 "$critical_reference" "$critical_reference_build/libmetalarrow.dylib" \
    --build direct_snapshot "$critical_prototype" "$critical_prototype_build/libmetalarrow.dylib" \
    --blocks 3 --batches 2 --threads 16 --seed 20261216 --fact-seed 20261210 \
    --out "$critical_repo_root/.build/critical-profile.json.gz"
)
```

Keep the matching `metal_arrow_pipelines.metalarc` beside each library. Its loading is timed, while native/offline shader compilation is outside the query clock. The unchanged archive SHA-256 is `0d4fb791a0e8a8d83ae6ed063bb17a3c3a33c80a4c9c597ba8f4eeb136304d96`. This experiment does not establish gains on another driver, GPU or application/preference state.

## Screening evidence

The two six-block screens verify 72 and 96 outputs, respectively, and retain exact source/native/archive records, identical PR #20 Python and symmetric preflights. The weak controls also retain their original/relink command, object/source/header hashes and export-list provenance. [Requested-QoS controls](m4-max-2026-11-07-context-critical-qos-screen.json.gz) · [Weak-export controls](m4-max-2026-11-07-context-critical-weak-screen.json.gz)

[Sampled call graphs and scripts](m4-max-2026-11-07-context-critical-sampling-diagnostic.json.gz) · [Baseline worker diagnostic](m4-max-2026-11-07-context-critical-qos-diagnostic.json) · [100-worker policy verification](m4-max-2026-11-07-context-critical-qos-verification.json) · [Clean raw-loader control](m4-max-2026-11-07-context-critical-raw-load-screen-clean.json) · [Excluded contended loader batch](m4-max-2026-11-07-context-critical-raw-load-screen-contended.json) · [Diagnostic sources/artifact provenance](m4-max-2026-11-07-context-critical-diagnostic-provenance.json)

## Provenance and verification

The measured prototype is `c4fa00e1550ccc7449a04dc66e7a9522ced793eb`; exact PR #20 is `2ffd2155631e49aaabf70d551d3cf51787db31df`. Raw samples contain source, native-library, pipeline-archive and pinned-wheel fingerprints. Independent audits pass for **4,320 complete ordered query results** across 360 benchmark processes, plus **96 profiling results**. They reconstruct all schedules, cumulative arithmetic, every prefix median/win count, null-region outputs, copy receipts and dispatch counts.

The four pre-timing oracle banks retain the complete producer source, source hashes, wheel checks, timestamps and full expected rows. The first frame matches PR #20 exactly, and every later frame differs from PR #20 and from the other formal schedule.

| Bank | SHA-256 |
| --- | --- |
| [1m](m4-max-2026-11-07-context-critical-oracle-1m.json.gz) | `e046914f96fc27e5fc6158191a1f0f3a41cd19708b64009ed9208b5fd64a0edf` |
| [16m](m4-max-2026-11-07-context-critical-oracle-16m.json.gz) | `c32a2dcffd425fc955e30cec83981970f37cfa51f4402a5ec0dfe3145249382f` |
| [1m-confirmation](m4-max-2026-11-07-context-critical-oracle-1m-confirmation.json.gz) | `46283e6b12e6bf99db950b1ccdaef13d10dbeb1e25aaa5cd69faaad5a8d2dbfc` |
| [16m-confirmation](m4-max-2026-11-07-context-critical-oracle-16m-confirmation.json.gz) | `0a529bec0e1cfccad4ed5052e1d1f8d091bd47221f78341c16a6ebd4d7df6a24` |

[Validation and artifact fingerprints](m4-max-2026-11-07-context-critical-validation-manifest.json) · [Native build, CTest and trace receipt](m4-max-2026-11-07-context-critical-native-build-validation.json) · [Fresh exact-reference build](m4-max-2026-11-07-context-critical-reference-build.json) · [Formal symmetric preflights](m4-max-2026-11-07-context-critical-formal-preflight.json) · [Unchanged identities before/after timing](m4-max-2026-11-07-context-critical-formal-identities.json)

Validation of the measured implementation:

- Fresh Metal CTest: 43/43.
- Full `tests/s1`: 210 tests per backend, with two expected Metal skips and 42 expected CPU skips. The unchanged CPU implementation uses the retained `co-cpu` library; no new CPU CTest run is claimed.
- Polars: 83/83 Metal tests per wheel; 68 CPU tests per wheel with 17 expected skips.
- Pandas: 65/65. The complete built wheel passes smoke checks on both versions; actual PR #20/#19/#17/#16 and an older library lacking optional symbols pass compatibility checks.

## Every cumulative prefix

All medians are milliseconds. These tables preserve every later-prefix loss and PR #20’s own paired wins against stock.

### 1M primary

[Raw samples](m4-max-2026-11-07-context-critical-1m.json.gz) · 20 matched blocks per wheel

| Polars | Frames | Prototype | PR #20 | Stock | Prototype wins vs PR #20 | Prototype wins vs stock | PR #20 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 17.362 | 17.164 | 8.191 | 10/20 | 0/20 | 0/20 |
| 1.3.0 | 2 | 18.672 | 18.302 | 14.562 | 8/20 | 0/20 | 0/20 |
| 1.3.0 | 3 | 19.643 | 19.450 | 20.808 | 9/20 | 18/20 | 20/20 |
| 1.3.0 | 4 | 20.535 | 20.524 | 26.785 | 10/20 | 20/20 | 20/20 |
| 1.3.0 | 5 | 21.626 | 21.677 | 32.731 | 10/20 | 20/20 | 20/20 |
| 1.3.0 | 6 | 22.725 | 22.664 | 38.631 | 7/20 | 20/20 | 20/20 |
| 1.3.0 | 7 | 23.816 | 23.771 | 44.508 | 8/20 | 20/20 | 20/20 |
| 1.3.0 | 8 | 24.785 | 24.782 | 50.386 | 10/20 | 20/20 | 20/20 |
| 1.3.0 | 9 | 25.704 | 25.825 | 56.081 | 10/20 | 20/20 | 20/20 |
| 1.3.0 | 10 | 26.712 | 26.696 | 62.169 | 13/20 | 20/20 | 20/20 |
| 1.3.0 | 11 | 27.681 | 27.784 | 68.122 | 11/20 | 20/20 | 20/20 |
| 1.3.0 | 12 | 28.673 | 28.779 | 73.741 | 12/20 | 20/20 | 20/20 |
| 1.3.0 | 13 | 29.793 | 29.753 | 79.618 | 12/20 | 20/20 | 20/20 |
| 1.3.0 | 14 | 30.985 | 30.764 | 85.457 | 12/20 | 20/20 | 20/20 |
| 1.3.0 | 15 | 31.938 | 31.768 | 91.369 | 10/20 | 20/20 | 20/20 |
| 1.3.0 | 16 | 32.992 | 32.885 | 97.707 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 1 | 17.386 | 17.292 | 8.085 | 8/20 | 0/20 | 0/20 |
| 1.44.2 | 2 | 18.592 | 18.552 | 14.471 | 10/20 | 0/20 | 0/20 |
| 1.44.2 | 3 | 19.586 | 19.736 | 20.508 | 11/20 | 16/20 | 17/20 |
| 1.44.2 | 4 | 20.551 | 20.890 | 26.498 | 12/20 | 20/20 | 20/20 |
| 1.44.2 | 5 | 21.533 | 21.945 | 32.326 | 13/20 | 20/20 | 20/20 |
| 1.44.2 | 6 | 22.478 | 23.007 | 38.075 | 12/20 | 20/20 | 20/20 |
| 1.44.2 | 7 | 23.490 | 23.904 | 43.504 | 12/20 | 20/20 | 20/20 |
| 1.44.2 | 8 | 24.430 | 24.898 | 49.240 | 12/20 | 20/20 | 20/20 |
| 1.44.2 | 9 | 25.402 | 25.997 | 55.141 | 12/20 | 20/20 | 20/20 |
| 1.44.2 | 10 | 26.417 | 27.044 | 60.940 | 12/20 | 20/20 | 20/20 |
| 1.44.2 | 11 | 27.429 | 27.884 | 66.894 | 12/20 | 20/20 | 20/20 |
| 1.44.2 | 12 | 28.471 | 28.862 | 72.582 | 12/20 | 20/20 | 20/20 |
| 1.44.2 | 13 | 29.584 | 30.022 | 78.519 | 12/20 | 20/20 | 20/20 |
| 1.44.2 | 14 | 30.475 | 31.064 | 84.690 | 12/20 | 20/20 | 20/20 |
| 1.44.2 | 15 | 31.497 | 32.193 | 90.726 | 12/20 | 20/20 | 20/20 |
| 1.44.2 | 16 | 32.406 | 33.313 | 96.680 | 12/20 | 20/20 | 20/20 |

### 16M primary

[Raw samples](m4-max-2026-11-07-context-critical-16m.json.gz) · 20 matched blocks per wheel

| Polars | Frames | Prototype | PR #20 | Stock | Prototype wins vs PR #20 | Prototype wins vs stock | PR #20 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 37.254 | 36.482 | 141.527 | 12/20 | 20/20 | 20/20 |
| 1.3.0 | 2 | 45.491 | 44.313 | 269.164 | 11/20 | 20/20 | 20/20 |
| 1.3.0 | 3 | 51.623 | 50.394 | 400.010 | 11/20 | 20/20 | 20/20 |
| 1.3.0 | 4 | 57.543 | 56.971 | 534.198 | 12/20 | 20/20 | 20/20 |
| 1.3.0 | 5 | 63.394 | 62.976 | 665.469 | 11/20 | 20/20 | 20/20 |
| 1.3.0 | 6 | 69.467 | 69.025 | 800.831 | 10/20 | 20/20 | 20/20 |
| 1.3.0 | 7 | 76.331 | 75.993 | 936.647 | 8/20 | 20/20 | 20/20 |
| 1.3.0 | 8 | 83.740 | 83.265 | 1077.476 | 9/20 | 20/20 | 20/20 |
| 1.44.2 | 1 | 37.099 | 37.118 | 111.791 | 9/20 | 20/20 | 20/20 |
| 1.44.2 | 2 | 45.562 | 45.596 | 216.720 | 9/20 | 20/20 | 20/20 |
| 1.44.2 | 3 | 51.525 | 52.034 | 320.574 | 9/20 | 20/20 | 20/20 |
| 1.44.2 | 4 | 57.986 | 58.169 | 425.374 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 5 | 64.115 | 64.294 | 532.419 | 9/20 | 20/20 | 20/20 |
| 1.44.2 | 6 | 69.971 | 70.175 | 637.431 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 7 | 77.009 | 77.326 | 746.932 | 11/20 | 20/20 | 20/20 |
| 1.44.2 | 8 | 84.381 | 84.767 | 856.994 | 9/20 | 20/20 | 20/20 |

### 1M confirmation

[Raw samples](m4-max-2026-11-07-context-critical-1m-confirmation.json.gz) · 10 matched blocks per wheel

| Polars | Frames | Prototype | PR #20 | Stock | Prototype wins vs PR #20 | Prototype wins vs stock | PR #20 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 17.764 | 17.631 | 8.254 | 4/10 | 0/10 | 0/10 |
| 1.3.0 | 2 | 18.982 | 18.774 | 14.625 | 4/10 | 0/10 | 0/10 |
| 1.3.0 | 3 | 20.104 | 19.809 | 20.791 | 4/10 | 8/10 | 10/10 |
| 1.3.0 | 4 | 21.124 | 20.986 | 26.764 | 5/10 | 10/10 | 10/10 |
| 1.3.0 | 5 | 22.219 | 22.103 | 32.861 | 5/10 | 10/10 | 10/10 |
| 1.3.0 | 6 | 23.205 | 23.141 | 38.905 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 7 | 24.106 | 24.212 | 44.701 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 8 | 25.221 | 25.220 | 50.958 | 5/10 | 10/10 | 10/10 |
| 1.3.0 | 9 | 26.164 | 26.170 | 56.965 | 5/10 | 10/10 | 10/10 |
| 1.3.0 | 10 | 27.095 | 26.935 | 62.984 | 5/10 | 10/10 | 10/10 |
| 1.3.0 | 11 | 28.236 | 27.930 | 69.049 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 12 | 29.391 | 29.110 | 75.088 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 13 | 30.555 | 30.282 | 80.929 | 5/10 | 10/10 | 10/10 |
| 1.3.0 | 14 | 31.763 | 31.181 | 86.606 | 4/10 | 10/10 | 10/10 |
| 1.3.0 | 15 | 32.695 | 32.182 | 92.525 | 4/10 | 10/10 | 10/10 |
| 1.3.0 | 16 | 33.964 | 33.160 | 98.701 | 3/10 | 10/10 | 10/10 |
| 1.44.2 | 1 | 17.996 | 17.961 | 8.024 | 4/10 | 0/10 | 0/10 |
| 1.44.2 | 2 | 19.302 | 19.310 | 14.736 | 4/10 | 0/10 | 0/10 |
| 1.44.2 | 3 | 20.205 | 20.532 | 20.734 | 4/10 | 7/10 | 7/10 |
| 1.44.2 | 4 | 21.015 | 21.519 | 26.686 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 5 | 21.945 | 22.325 | 32.533 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 6 | 23.033 | 23.240 | 38.450 | 6/10 | 10/10 | 10/10 |
| 1.44.2 | 7 | 24.088 | 24.334 | 44.469 | 6/10 | 10/10 | 10/10 |
| 1.44.2 | 8 | 25.186 | 25.288 | 50.191 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 9 | 26.243 | 26.380 | 56.069 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 10 | 27.337 | 27.273 | 61.775 | 4/10 | 10/10 | 10/10 |
| 1.44.2 | 11 | 28.341 | 28.232 | 67.692 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 12 | 29.366 | 29.092 | 73.715 | 3/10 | 10/10 | 10/10 |
| 1.44.2 | 13 | 30.450 | 29.891 | 79.479 | 3/10 | 10/10 | 10/10 |
| 1.44.2 | 14 | 31.335 | 30.911 | 85.408 | 3/10 | 10/10 | 10/10 |
| 1.44.2 | 15 | 32.334 | 31.819 | 91.359 | 3/10 | 10/10 | 10/10 |
| 1.44.2 | 16 | 33.600 | 32.793 | 97.255 | 3/10 | 10/10 | 10/10 |

### 16M confirmation

[Raw samples](m4-max-2026-11-07-context-critical-16m-confirmation.json.gz) · 10 matched blocks per wheel

| Polars | Frames | Prototype | PR #20 | Stock | Prototype wins vs PR #20 | Prototype wins vs stock | PR #20 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 37.225 | 36.772 | 139.789 | 4/10 | 10/10 | 10/10 |
| 1.3.0 | 2 | 45.670 | 44.486 | 268.573 | 4/10 | 10/10 | 10/10 |
| 1.3.0 | 3 | 52.057 | 51.056 | 399.192 | 3/10 | 10/10 | 10/10 |
| 1.3.0 | 4 | 57.984 | 57.372 | 530.184 | 4/10 | 10/10 | 10/10 |
| 1.3.0 | 5 | 64.260 | 62.912 | 665.122 | 3/10 | 10/10 | 10/10 |
| 1.3.0 | 6 | 70.167 | 68.792 | 802.816 | 1/10 | 10/10 | 10/10 |
| 1.3.0 | 7 | 77.076 | 76.069 | 940.936 | 2/10 | 10/10 | 10/10 |
| 1.3.0 | 8 | 84.525 | 83.857 | 1075.978 | 4/10 | 10/10 | 10/10 |
| 1.44.2 | 1 | 37.471 | 35.919 | 117.251 | 2/10 | 10/10 | 10/10 |
| 1.44.2 | 2 | 45.983 | 43.964 | 221.487 | 3/10 | 10/10 | 10/10 |
| 1.44.2 | 3 | 52.448 | 50.118 | 327.475 | 1/10 | 10/10 | 10/10 |
| 1.44.2 | 4 | 58.829 | 56.775 | 427.313 | 3/10 | 10/10 | 10/10 |
| 1.44.2 | 5 | 65.331 | 63.597 | 532.159 | 2/10 | 10/10 | 10/10 |
| 1.44.2 | 6 | 71.711 | 69.891 | 635.657 | 3/10 | 10/10 | 10/10 |
| 1.44.2 | 7 | 78.085 | 75.643 | 742.861 | 3/10 | 10/10 | 10/10 |
| 1.44.2 | 8 | 85.251 | 82.634 | 853.832 | 2/10 | 10/10 | 10/10 |
