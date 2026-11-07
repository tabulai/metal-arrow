# Concurrent OS-version startup against PR #19

**Concurrent OS-version startup passes the retention test, but reliable 1M crossover across both Polars versions remains four frames.**

It improves 4/4 of the required 1M first-result medians and 2/2 of the required 1M context medians. All six comparisons had to improve; 6/6 pass. The tested implementation remains reproducible at [prototype commit f2e40b1](https://github.com/tabulai/metal-arrow/commit/f2e40b10fc9730aa44e10b749ee3de9f8cbcc50f).

These runs do not establish reliable three-frame wins on both versions in both schedules. Median crossover and the ≥90% paired-win criterion are reported separately below.

At three 1M frames, candidate wins over stock are 20/20 (primary, Polars 1.3.0), 17/20 (primary, Polars 1.44.2), 9/10 (confirmation, Polars 1.3.0), 8/10 (confirmation, Polars 1.44.2).

No query kernel, input-snapshot algorithm or Python implementation changed. The intended effect is overlapping metadata initialization; all later-prefix results and paired losses remain in the appendix.

The retained 1M first-result improvement is small: 0.105–0.357 ms across the four primary/confirmation cells. Formal 1M context medians improve from 8.309 → 8.095 ms on Polars 1.3.0 and 8.241 → 8.091 ms on 1.44.2. These gains meet the predeclared six-cell rule; they do not meet the separate reliable-three-frame target.

At 16M, all candidate runs beat stock from the first frame, but comparisons with PR #19 are mixed. The current-wheel primary first result regresses 37.095 → 37.438 ms. Confirmation improves first-result medians on both wheels (37.905 → 37.661 ms and 37.377 → 36.387 ms), while the primary eight-frame totals are slower on both. Repeat-query performance remains mixed; there is no overall throughput claim.

## Predeclared retention test

The comparisons below use full-precision medians; displayed rounding does not determine the outcome. The rule was fixed before the formal results. [Policy](m4-max-2026-11-07-context-concurrent-retention-policy.json) · [Exact evaluation](m4-max-2026-11-07-context-concurrent-retention-result.json)

| Cell | Metric | PR #19 ms | Prototype ms | Required improvement |
| --- | --- | ---: | ---: | --- |
| 1m/1.3.0 | first_result_ms | 17.478541 | 17.299729 | Pass |
| 1m/1.44.2 | first_result_ms | 17.538938 | 17.433916 | Pass |
| 1m-confirmation/1.3.0 | first_result_ms | 18.018500 | 17.661333 | Pass |
| 1m-confirmation/1.44.2 | first_result_ms | 17.998271 | 17.798834 | Pass |
| 1M/1.3.0 | context_ms | 8.309000 | 8.095125 | Pass |
| 1M/1.44.2 | context_ms | 8.241292 | 8.091416 | Pass |

## Break-even including startup and preparation

Every threshold must hold at that prefix and every later measured prefix. A dash means no sustained threshold was established.

| Facts | Schedule | Polars | vs stock median | vs stock ≥90% | vs PR #19 median | vs PR #19 ≥90% |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1M | Primary | 1.3.0 | 3 | 3 | — | — |
| 1M | Primary | 1.44.2 | 3 | 4 | 14 | — |
| 16M | Primary | 1.3.0 | 1 | 1 | — | — |
| 16M | Primary | 1.44.2 | 1 | 1 | — | — |
| 1M | Confirmation | 1.3.0 | 3 | 3 | 13 | — |
| 1M | Confirmation | 1.44.2 | 3 | 4 | — | — |
| 16M | Confirmation | 1.3.0 | 1 | 1 | 7 | — |
| 16M | Confirmation | 1.44.2 | 1 | 1 | 1 | — |

| Facts | Schedule | Polars | PR #19 vs stock median | PR #19 vs stock ≥90% |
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

| Facts | Schedule | Polars | Frames | Prototype | PR #19 | Stock | Wins vs PR #19 | Wins vs stock |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | Primary | 1.3.0 | 1 | 17.300 | 17.479 | 8.342 | 15/20 | 0/20 |
| 1M | Primary | 1.3.0 | 3 | 19.642 | 19.874 | 20.999 | 15/20 | 20/20 |
| 1M | Primary | 1.3.0 | 4 | 20.695 | 20.894 | 27.032 | 13/20 | 20/20 |
| 1M | Primary | 1.3.0 | 16 | 33.515 | 33.407 | 97.409 | 10/20 | 20/20 |
| 1M | Primary | 1.44.2 | 1 | 17.434 | 17.539 | 8.230 | 12/20 | 0/20 |
| 1M | Primary | 1.44.2 | 3 | 19.661 | 20.098 | 20.817 | 12/20 | 17/20 |
| 1M | Primary | 1.44.2 | 4 | 20.728 | 21.233 | 26.800 | 13/20 | 20/20 |
| 1M | Primary | 1.44.2 | 16 | 33.496 | 33.550 | 97.337 | 12/20 | 20/20 |
| 16M | Primary | 1.3.0 | 1 | 36.673 | 36.864 | 140.726 | 11/20 | 20/20 |
| 16M | Primary | 1.3.0 | 8 | 83.173 | 82.852 | 1079.934 | 9/20 | 20/20 |
| 16M | Primary | 1.44.2 | 1 | 37.438 | 37.095 | 113.947 | 8/20 | 20/20 |
| 16M | Primary | 1.44.2 | 8 | 84.176 | 83.744 | 862.224 | 8/20 | 20/20 |
| 1M | Confirmation | 1.3.0 | 1 | 17.661 | 18.018 | 8.244 | 7/10 | 0/10 |
| 1M | Confirmation | 1.3.0 | 3 | 19.670 | 20.027 | 20.860 | 8/10 | 9/10 |
| 1M | Confirmation | 1.3.0 | 4 | 20.644 | 21.065 | 27.297 | 7/10 | 10/10 |
| 1M | Confirmation | 1.3.0 | 16 | 32.535 | 32.859 | 99.509 | 7/10 | 10/10 |
| 1M | Confirmation | 1.44.2 | 1 | 17.799 | 17.998 | 7.899 | 6/10 | 0/10 |
| 1M | Confirmation | 1.44.2 | 3 | 20.294 | 20.276 | 20.651 | 5/10 | 8/10 |
| 1M | Confirmation | 1.44.2 | 4 | 21.334 | 21.314 | 26.587 | 5/10 | 10/10 |
| 1M | Confirmation | 1.44.2 | 16 | 33.020 | 32.751 | 97.409 | 3/10 | 10/10 |
| 16M | Confirmation | 1.3.0 | 1 | 37.661 | 37.905 | 143.756 | 5/10 | 10/10 |
| 16M | Confirmation | 1.3.0 | 8 | 84.071 | 84.111 | 1074.952 | 4/10 | 10/10 |
| 16M | Confirmation | 1.44.2 | 1 | 36.387 | 37.377 | 114.470 | 7/10 | 10/10 |
| 16M | Confirmation | 1.44.2 | 8 | 84.111 | 86.427 | 862.139 | 6/10 | 10/10 |

## Startup, preparation and later queries

Each later-query entry is the median within each process after its first query, then the median across blocks. Individual stage medians do not add to a cumulative median. All schedules are included.

| Facts | Schedule | Polars | Prototype startup | PR #19 startup | Prototype prepare | PR #19 prepare | Prototype later query | PR #19 later query | Stock later query |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | Primary | 1.3.0 | 9.548 | 9.769 | 5.417 | 5.395 | 1.137 | 1.136 | 5.995 |
| 1M | Primary | 1.44.2 | 9.405 | 9.548 | 5.418 | 5.396 | 1.126 | 1.120 | 5.901 |
| 16M | Primary | 1.3.0 | 9.873 | 10.268 | 7.995 | 8.100 | 6.312 | 6.212 | 132.656 |
| 16M | Primary | 1.44.2 | 9.791 | 10.093 | 8.127 | 8.129 | 6.492 | 6.512 | 106.323 |
| 1M | Confirmation | 1.3.0 | 9.981 | 10.265 | 5.508 | 5.451 | 1.038 | 1.020 | 6.018 |
| 1M | Confirmation | 1.44.2 | 9.765 | 10.020 | 5.310 | 5.412 | 1.078 | 1.069 | 5.924 |
| 16M | Confirmation | 1.3.0 | 9.927 | 10.236 | 8.198 | 8.079 | 6.697 | 6.668 | 132.178 |
| 16M | Confirmation | 1.44.2 | 9.867 | 10.118 | 8.229 | 8.257 | 6.608 | 6.745 | 106.300 |

## Formal phase and native diagnostics

Each cell has three fresh processes. FFI setup and the allocation probe are nested inside context time. Cold wall includes all diagnostic setup gaps; phase sums exclude them. The phase profile is diagnostic, and the unmodified end-to-end measurements determine performance. [Phase samples](m4-max-2026-11-07-context-concurrent-profile.json.gz)

| Facts | Polars | Build | Import | FFI load | Context | Allocation probe | Cold phase sum | Gaps | Cold wall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | PR #19 | 0.989 | 1.650 | 8.309 | 6.629 | 17.213 | 1.149 | 18.333 |
| 1M | 1.3.0 | Prototype | 0.985 | 1.623 | 8.095 | 6.398 | 16.788 | 1.186 | 18.021 |
| 1M | 1.44.2 | PR #19 | 0.991 | 1.641 | 8.241 | 6.573 | 17.314 | 0.102 | 17.416 |
| 1M | 1.44.2 | Prototype | 0.995 | 1.665 | 8.091 | 6.402 | 17.452 | 0.108 | 17.559 |
| 16M | 1.3.0 | PR #19 | 1.191 | 1.730 | 8.371 | 6.621 | 35.085 | 1.310 | 36.676 |
| 16M | 1.3.0 | Prototype | 1.176 | 1.678 | 8.242 | 6.486 | 33.239 | 1.256 | 34.467 |
| 16M | 1.44.2 | PR #19 | 1.132 | 1.736 | 8.348 | 6.586 | 33.985 | 0.100 | 34.085 |
| 16M | 1.44.2 | Prototype | 1.132 | 1.671 | 8.146 | 6.446 | 33.916 | 0.107 | 34.014 |

The old Polars wheel retains substantial profiler setup gaps in both arms. Those gaps are included in cold wall and are not counted as saved work. Native spans overlap and cannot be added. All task labels refer to original work kind rather than launch ordinal. [Native trace and embedded instrumentation](m4-max-2026-11-07-context-concurrent-native-profile.json.gz)

| Facts | Polars | PR #19 device | Prototype device | System-version worker | Nested API call | PR #19 join | Prototype join |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | 6.562 | 6.295 | 0.693 | 0.689 | 0.007 | 0.008 |
| 1M | 1.44.2 | 6.604 | 6.362 | 0.698 | 0.693 | 0.009 | 0.009 |
| 16M | 1.3.0 | 6.552 | 6.438 | 0.743 | 0.737 | 0.008 | 0.010 |
| 16M | 1.44.2 | 6.508 | 6.502 | 0.713 | 0.708 | 0.009 | 0.009 |

All 12 native samples per build show prerequisite/enumeration overlap and resource-creation overlap. All four reference workers and five candidate workers finish inside the context timer before the first allocation; runtime workers finish before the first dispatch. Both kernels use their archived pipelines without fallback. These checks establish timing boundaries and ordering, not a larger speedup than the measured whole-context/result times.

## Prototype and retention rule

The measured prototype retains PR #19's four original prerequisites and adds a fifth bounded worker that calls `NS::ProcessInfo::processInfo()->operatingSystemVersionString()`. Its returned string is ignored. The worker has the existing autorelease pool and exception handling; every started worker joins before device publication, including unwinding. The allocation probe, device policy, original-process guard, four original queries and their launch order remain unchanged. CPU-only builds and CPU-storage paths do not start this worker. Three selected Foundation metadata bindings support the two calls; the vendored headers and C ABI are unchanged.

Apple documents this value as a [localized display string](https://developer.apple.com/documentation/foundation/processinfo/operatingsystemversionstring) and describes [ProcessInfo as thread-safe on modern macOS](https://developer.apple.com/documentation/Foundation/ProcessInfo?changes=_1_5). Saved driver stacks show a localized version-dictionary path on the older wheel. The hypothesis is that the public query initializes shared metadata before enumeration reaches it; that cache relationship is an inference, not an Apple contract. The string is not parsed or used for device selection.

Python imports/bindings, input snapshots, query kernels, pipeline archives and the original eager framework linkage retain PR #19's implementation. All extra native work remains inside the context call and cumulative query timer.

Before generating formal performance results, the retention rule was fixed: all four 1M first-result medians (both wheels in primary and confirmation schedules) must improve over PR #19, and both 1M formal context medians must improve. If either requirement fails, the prototype remains in measurement history but the PR #19 production implementation is restored. A reliable three-frame claim is a separate requirement: the sustained paired-win rate against stock must be at least 90% in all four 1M cells. Later-prefix losses and all 16M results remain visible regardless of the retention decision.

## Screening and held-out qualification

The first different approach deferred the runtime's public Metal-framework binding until first GPU use and compared sequential loading with loading overlapped by the four existing prerequisites. Both controls used exact PR #19 Python. A public dyld-image check found Metal already present before adapter import, including an interpreter launched with `-S`; the assumed loading headroom was absent on this host. The six-block screen did not demonstrate an overlap advantage. Both variants were rejected, and the production framework linkage was restored before selecting the final prototype. The raw screen retains its exact source snapshots, dependencies and symmetric preflight records.

A second six-block screen compared PR #19 with a small private IOSurface allocation replacing the application-metadata worker and the additional system-version worker. The IOSurface control regressed context and was rejected. The system-version screen was mixed: old-wheel paired context gains were small and its paired complete cold wall regressed, while the current wheel improved. This was a reason for strict formal qualification, not evidence of an accepted end-to-end win. Sampling identifies call paths but perturbs startup; sampled elapsed times are not performance evidence.

Both screens used later-fact seed 20261120 and two 1M facts per process, with 72 verified outputs per screen. Screening did not use the newly reserved formal later-fact seeds. The formal primary and confirmation banks use separately reserved seeds 20261130 and 20261201. Their first fact frame is the unchanged frozen fixture; every later fact frame is regenerated and differs from both the PR #19 banks and the other formal schedule. The independent NumPy oracle was generated from exact PR #19 commit `40e636330d94db32fe3061207609edfbfca85fde`, cross-checked on both wheels, and frozen with generator/source fingerprints before formal timing. Each formal harness also computes its oracle independently; the audit compares every result with the previously frozen bank.

| Schedule | Facts per frame | Frames | Blocks per wheel | Order seed | Later-fact seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primary | 1,048,576 | 16 | 20 | 20261202 | 20261130 |
| Primary | 16,777,216 | 8 | 20 | 20261203 | 20261130 |
| Confirmation | 1,048,576 | 16 | 10 | 20261204 | 20261201 |
| Confirmation | 16,777,216 | 8 | 10 | 20261205 | 20261201 |

## Timing and comparison

Each ordinary fresh fact frame runs `amount > 0`, a left join to the shared dimension, and grouped row count, non-null count and Int64 sum, including the null-region group. Stock collects one optimized lazy query per frame. Both Metal arms snapshot/index the dimension once and snapshot every fresh fact key and amount. Inputs retain four independent chunks, distinct data and disjoint mutable fact buffers; original frames remain live during the sequence.

Every randomized block runs stock Polars, exact PR #19 and the frozen prototype in sequential fresh processes on Polars 1.3.0 and 1.44.2 with 16 Polars threads. The cumulative timer starts before adapter import and includes native loading, all first symbol lookups, context/device initialization, every prerequisite and join, dimension imports/indexing, resource/archive setup, every fact snapshot, GPU submission and wait, result export and ordering. Interpreter startup, common imports, fixture generation, oracle validation and final dimension disposal remain outside consistently. Bytecode is precompiled for both native arms. Before the formal schedules, each library receives the same fresh-process context preflight on both wheels, including common dependency imports and a Metal-context assertion. The archived preflight manifest verifies eight successful cases across the two native and two trace libraries. First-ever OS signature validation is excluded symmetrically by those preflights. OS/driver caches persist; these are fresh-process measurements, not reboot-cold measurements.

Median crossover is the earliest prefix with a lower cumulative median at that prefix and every later one. The 90% criterion applies the same sustained rule to paired wins. Complete prefix vectors are retained for both candidate-versus-stock and candidate-versus-PR #19 comparisons, plus PR #19's own crossover against stock. Stage medians do not add to a median cumulative total.

The formal phase and native profiles each use three blocks, two facts per process, both sizes/wheels, schedule seed 20261206 and fact seed 20261130. Phase instrumentation preserves the full cold wall and explicitly reports hook-setup gaps; phase sums exclude those gaps and are not substituted for end-to-end timings. The native trace uses Python's `mach_absolute_time()` clock and records all five candidate prerequisite spans, the nested system-version API call, whole device/runtime scopes, joins and dispatches. The reference retains four prerequisite spans. Overlapping spans are not summed. Instrumentation source/header/clock and binary/archive fingerprints are embedded in the raw diagnostic archive.

The roughly 0.7 ms system-version worker in the completed formal trace overlaps enumeration. Its duration is not the saved time; only the complete context and end-to-end comparisons quantify savings.

## Reproduce

Use the [pinned wheels](m4-max-2026-11-06-stock.md#reproduce) on the recorded Apple M4 Max, 128 GiB host with 16 Polars threads. Create separate exact checkouts for both measured arms. The retained implementation is pinned explicitly so the source and binary remain reproducible as the default evolves.

```sh
concurrent_repo_root="$(pwd)"
concurrent_reference="$concurrent_repo_root/.build/star-pr19"
concurrent_prototype="$concurrent_repo_root/.build/star-concurrent-prototype"
concurrent_reference_build="$concurrent_repo_root/.build/star-pr19-metal"
concurrent_prototype_build="$concurrent_repo_root/.build/star-concurrent-metal"
concurrent_python_min="$concurrent_repo_root/.build/star-pl130/bin/python"
concurrent_python_current="$concurrent_repo_root/.build/star-pl1442/bin/python"
git -C "$concurrent_repo_root" worktree add --detach "$concurrent_reference" 40e636330d94db32fe3061207609edfbfca85fde
git -C "$concurrent_repo_root" worktree add --detach "$concurrent_prototype" f2e40b10fc9730aa44e10b749ee3de9f8cbcc50f
cmake -S "$concurrent_reference" -B "$concurrent_reference_build" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake -S "$concurrent_prototype" -B "$concurrent_prototype_build" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake --build "$concurrent_reference_build" --target macore -j 8
cmake --build "$concurrent_prototype_build" --target macore -j 8
# Symmetric preflight before the fresh-process timing schedules.
"$concurrent_python_current" - "$concurrent_python_min" "$concurrent_python_current" \
  "$concurrent_reference" "$concurrent_reference_build" "$concurrent_prototype" "$concurrent_prototype_build" <<'PREFLIGHT'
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
run_concurrent() (
  cd "$concurrent_prototype" || exit
  "$concurrent_python_current" -B -m bench.polars_relational.prepared_dimension \
    --python "$concurrent_python_min" --python "$concurrent_python_current" \
    --library "$concurrent_prototype_build/libmetalarrow.dylib" \
    --reference-tree "$concurrent_reference" --reference-library "$concurrent_reference_build/libmetalarrow.dylib" \
    --threads 16 --host 'Apple M4 Max, 128 GiB' --fact-import direct --reference-label pr19 "$@"
)
run_concurrent --size 1M --batches 16 --blocks 20 --seed 20261202 --fact-seed 20261130 --out "$concurrent_repo_root/.build/concurrent-1m.json.gz"
run_concurrent --size 16M --batches 8 --blocks 20 --seed 20261203 --fact-seed 20261130 --out "$concurrent_repo_root/.build/concurrent-16m.json.gz"
run_concurrent --size 1M --batches 16 --blocks 10 --seed 20261204 --fact-seed 20261201 --out "$concurrent_repo_root/.build/concurrent-1m-confirmation.json.gz"
run_concurrent --size 16M --batches 8 --blocks 10 --seed 20261205 --fact-seed 20261201 --out "$concurrent_repo_root/.build/concurrent-16m-confirmation.json.gz"
(
  cd "$concurrent_prototype" || exit
  "$concurrent_python_current" -B -m bench.polars_relational.startup_profile \
    --python "$concurrent_python_min" --python "$concurrent_python_current" \
    --build pr19 "$concurrent_reference" "$concurrent_reference_build/libmetalarrow.dylib" \
    --build direct_snapshot "$concurrent_prototype" "$concurrent_prototype_build/libmetalarrow.dylib" \
    --blocks 3 --batches 2 --threads 16 --seed 20261206 --fact-seed 20261130 \
    --out "$concurrent_repo_root/.build/concurrent-profile.json.gz"
)
```

Keep the matching `metal_arrow_pipelines.metalarc` beside each library. Its loading is timed, while native/offline shader compilation is outside the query clock. The unchanged archive SHA-256 is `0d4fb791a0e8a8d83ae6ed063bb17a3c3a33c80a4c9c597ba8f4eeb136304d96`. This experiment does not establish gains on another driver, GPU or application/preference state.

## Screening evidence

The two six-block screens each verify 72 outputs and preserve exact native source snapshots, build/dependency records, identical reference-Python metadata and symmetric preflights. They use previously exercised later-fact data and are separate from the formal qualification. [Deferred-loading controls](m4-max-2026-11-07-context-concurrent-loading-screen.json.gz) · [IOSurface/system-version controls](m4-max-2026-11-07-context-concurrent-prerequisite-screen.json.gz)

## Provenance and verification

The measured prototype is `f2e40b10fc9730aa44e10b749ee3de9f8cbcc50f`; exact PR #19 is `40e636330d94db32fe3061207609edfbfca85fde`. Raw samples contain source, native-library, pipeline-archive and pinned-wheel fingerprints. Independent audits pass for **4,320 complete ordered query results** across 360 benchmark processes, plus **96 profiling results**. They reconstruct all schedules, cumulative arithmetic, every prefix median/win count, null-region outputs, copy receipts and dispatch counts.

The four pre-timing oracle banks retain the complete producer source, source hashes, wheel checks, timestamps and full expected rows. The first frame matches PR #19 exactly, and every later frame differs from PR #19 and from the other formal schedule.

| Bank | SHA-256 |
| --- | --- |
| [1m](m4-max-2026-11-07-context-concurrent-oracle-1m.json.gz) | `6f30cd9bc44daf6b81c2bf7ac839160ca51ead062311ca96e8530921e8a8793c` |
| [16m](m4-max-2026-11-07-context-concurrent-oracle-16m.json.gz) | `4b3f6f2823a05536a2091a816254dcdfa96546b46312fbff74e88c5f7c383b1d` |
| [1m-confirmation](m4-max-2026-11-07-context-concurrent-oracle-1m-confirmation.json.gz) | `cdce0dc318528f4bbdc7ad5e022bff780ae57a016d85307fe1e7884ddfbf602e` |
| [16m-confirmation](m4-max-2026-11-07-context-concurrent-oracle-16m-confirmation.json.gz) | `57b772cb70b54343d4d5a8fbc768cb08e0e3aa04a5357ff9ca43eeeabe74d7f9` |

[Validation and artifact fingerprints](m4-max-2026-11-07-context-concurrent-validation-manifest.json) · [Fresh exact-reference build](m4-max-2026-11-07-context-concurrent-reference-build.json) · [Formal symmetric preflights](m4-max-2026-11-07-context-concurrent-formal-preflight.json)

Validation of the measured implementation:

- Fresh Metal CTest: 43/43.
- Full `tests/s1`: 210 tests per backend, with two expected Metal skips and 42 expected CPU skips. The unchanged CPU implementation uses the retained PR #19 CPU library; no new CPU CTest run is claimed.
- Polars: 83/83 Metal tests per wheel; 68 CPU tests per wheel with 17 expected skips.
- Pandas: 65/65. The complete built wheel passes smoke checks on both versions; actual PR #19/#17/#16 and an older library lacking optional symbols pass compatibility checks.

## Every cumulative prefix

All medians are milliseconds. These tables preserve every later-prefix loss and PR #19’s own paired wins against stock.

### 1M primary

[Raw samples](m4-max-2026-11-07-context-concurrent-1m.json.gz) · 20 matched blocks per wheel

| Polars | Frames | Prototype | PR #19 | Stock | Prototype wins vs PR #19 | Prototype wins vs stock | PR #19 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 17.300 | 17.479 | 8.342 | 15/20 | 0/20 | 0/20 |
| 1.3.0 | 2 | 18.616 | 18.713 | 14.930 | 16/20 | 0/20 | 0/20 |
| 1.3.0 | 3 | 19.642 | 19.874 | 20.999 | 15/20 | 20/20 | 20/20 |
| 1.3.0 | 4 | 20.695 | 20.894 | 27.032 | 13/20 | 20/20 | 20/20 |
| 1.3.0 | 5 | 21.784 | 22.008 | 32.874 | 12/20 | 20/20 | 20/20 |
| 1.3.0 | 6 | 22.883 | 23.218 | 38.765 | 12/20 | 20/20 | 20/20 |
| 1.3.0 | 7 | 24.008 | 24.248 | 44.723 | 11/20 | 20/20 | 20/20 |
| 1.3.0 | 8 | 25.038 | 25.169 | 50.376 | 9/20 | 20/20 | 20/20 |
| 1.3.0 | 9 | 26.258 | 26.074 | 56.517 | 9/20 | 20/20 | 20/20 |
| 1.3.0 | 10 | 27.356 | 27.136 | 62.341 | 9/20 | 20/20 | 20/20 |
| 1.3.0 | 11 | 28.399 | 28.175 | 68.378 | 8/20 | 20/20 | 20/20 |
| 1.3.0 | 12 | 29.613 | 29.212 | 74.374 | 9/20 | 20/20 | 20/20 |
| 1.3.0 | 13 | 30.664 | 30.247 | 79.968 | 9/20 | 20/20 | 20/20 |
| 1.3.0 | 14 | 31.561 | 31.353 | 85.788 | 10/20 | 20/20 | 20/20 |
| 1.3.0 | 15 | 32.528 | 32.359 | 91.622 | 11/20 | 20/20 | 20/20 |
| 1.3.0 | 16 | 33.515 | 33.407 | 97.409 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 1 | 17.434 | 17.539 | 8.230 | 12/20 | 0/20 | 0/20 |
| 1.44.2 | 2 | 18.549 | 18.841 | 14.715 | 11/20 | 0/20 | 0/20 |
| 1.44.2 | 3 | 19.661 | 20.098 | 20.817 | 12/20 | 17/20 | 14/20 |
| 1.44.2 | 4 | 20.728 | 21.233 | 26.800 | 13/20 | 20/20 | 20/20 |
| 1.44.2 | 5 | 21.875 | 22.337 | 32.630 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 6 | 23.050 | 23.327 | 38.653 | 11/20 | 20/20 | 20/20 |
| 1.44.2 | 7 | 24.063 | 24.294 | 44.371 | 13/20 | 20/20 | 20/20 |
| 1.44.2 | 8 | 25.046 | 25.389 | 50.362 | 12/20 | 20/20 | 20/20 |
| 1.44.2 | 9 | 26.145 | 26.255 | 56.201 | 11/20 | 20/20 | 20/20 |
| 1.44.2 | 10 | 27.169 | 27.184 | 62.202 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 11 | 28.231 | 28.177 | 68.070 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 12 | 29.467 | 29.320 | 73.848 | 9/20 | 20/20 | 20/20 |
| 1.44.2 | 13 | 30.424 | 30.367 | 79.719 | 12/20 | 20/20 | 20/20 |
| 1.44.2 | 14 | 31.309 | 31.443 | 85.408 | 11/20 | 20/20 | 20/20 |
| 1.44.2 | 15 | 32.361 | 32.396 | 91.220 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 16 | 33.496 | 33.550 | 97.337 | 12/20 | 20/20 | 20/20 |

### 16M primary

[Raw samples](m4-max-2026-11-07-context-concurrent-16m.json.gz) · 20 matched blocks per wheel

| Polars | Frames | Prototype | PR #19 | Stock | Prototype wins vs PR #19 | Prototype wins vs stock | PR #19 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 36.673 | 36.864 | 140.726 | 11/20 | 20/20 | 20/20 |
| 1.3.0 | 2 | 44.549 | 44.745 | 270.732 | 10/20 | 20/20 | 20/20 |
| 1.3.0 | 3 | 50.860 | 50.712 | 398.564 | 8/20 | 20/20 | 20/20 |
| 1.3.0 | 4 | 56.989 | 56.725 | 532.366 | 8/20 | 20/20 | 20/20 |
| 1.3.0 | 5 | 62.938 | 63.559 | 671.417 | 8/20 | 20/20 | 20/20 |
| 1.3.0 | 6 | 69.040 | 69.091 | 804.440 | 10/20 | 20/20 | 20/20 |
| 1.3.0 | 7 | 75.685 | 75.491 | 939.587 | 10/20 | 20/20 | 20/20 |
| 1.3.0 | 8 | 83.173 | 82.852 | 1079.934 | 9/20 | 20/20 | 20/20 |
| 1.44.2 | 1 | 37.438 | 37.095 | 113.947 | 8/20 | 20/20 | 20/20 |
| 1.44.2 | 2 | 45.369 | 45.356 | 219.618 | 9/20 | 20/20 | 20/20 |
| 1.44.2 | 3 | 51.497 | 51.712 | 325.207 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 4 | 57.810 | 57.617 | 429.685 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 5 | 63.719 | 63.702 | 534.498 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 6 | 69.396 | 69.152 | 645.319 | 9/20 | 20/20 | 20/20 |
| 1.44.2 | 7 | 76.865 | 76.044 | 753.643 | 9/20 | 20/20 | 20/20 |
| 1.44.2 | 8 | 84.176 | 83.744 | 862.224 | 8/20 | 20/20 | 20/20 |

### 1M confirmation

[Raw samples](m4-max-2026-11-07-context-concurrent-1m-confirmation.json.gz) · 10 matched blocks per wheel

| Polars | Frames | Prototype | PR #19 | Stock | Prototype wins vs PR #19 | Prototype wins vs stock | PR #19 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 17.661 | 18.018 | 8.244 | 7/10 | 0/10 | 0/10 |
| 1.3.0 | 2 | 18.605 | 19.087 | 14.668 | 7/10 | 0/10 | 0/10 |
| 1.3.0 | 3 | 19.670 | 20.027 | 20.860 | 8/10 | 9/10 | 10/10 |
| 1.3.0 | 4 | 20.644 | 21.065 | 27.297 | 7/10 | 10/10 | 10/10 |
| 1.3.0 | 5 | 21.665 | 22.200 | 33.276 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 6 | 22.790 | 23.195 | 39.170 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 7 | 23.980 | 24.352 | 45.110 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 8 | 25.103 | 25.341 | 51.004 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 9 | 26.057 | 26.343 | 57.175 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 10 | 27.097 | 27.295 | 63.139 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 11 | 28.137 | 28.056 | 69.242 | 5/10 | 10/10 | 10/10 |
| 1.3.0 | 12 | 29.048 | 29.030 | 75.528 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 13 | 29.849 | 30.106 | 81.717 | 7/10 | 10/10 | 10/10 |
| 1.3.0 | 14 | 30.771 | 31.242 | 87.759 | 8/10 | 10/10 | 10/10 |
| 1.3.0 | 15 | 31.726 | 31.988 | 93.739 | 7/10 | 10/10 | 10/10 |
| 1.3.0 | 16 | 32.535 | 32.859 | 99.509 | 7/10 | 10/10 | 10/10 |
| 1.44.2 | 1 | 17.799 | 17.998 | 7.899 | 6/10 | 0/10 | 0/10 |
| 1.44.2 | 2 | 19.021 | 19.130 | 14.378 | 5/10 | 0/10 | 0/10 |
| 1.44.2 | 3 | 20.294 | 20.276 | 20.651 | 5/10 | 8/10 | 7/10 |
| 1.44.2 | 4 | 21.334 | 21.314 | 26.587 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 5 | 22.437 | 22.444 | 32.716 | 4/10 | 10/10 | 10/10 |
| 1.44.2 | 6 | 23.408 | 23.465 | 38.503 | 6/10 | 10/10 | 10/10 |
| 1.44.2 | 7 | 24.373 | 24.532 | 44.485 | 6/10 | 10/10 | 10/10 |
| 1.44.2 | 8 | 25.203 | 25.535 | 50.193 | 6/10 | 10/10 | 10/10 |
| 1.44.2 | 9 | 26.215 | 26.397 | 56.231 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 10 | 27.214 | 27.412 | 62.264 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 11 | 28.212 | 28.407 | 68.022 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 12 | 29.265 | 29.465 | 73.909 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 13 | 30.297 | 30.458 | 79.793 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 14 | 31.171 | 31.202 | 85.579 | 4/10 | 10/10 | 10/10 |
| 1.44.2 | 15 | 32.107 | 32.001 | 91.528 | 2/10 | 10/10 | 10/10 |
| 1.44.2 | 16 | 33.020 | 32.751 | 97.409 | 3/10 | 10/10 | 10/10 |

### 16M confirmation

[Raw samples](m4-max-2026-11-07-context-concurrent-16m-confirmation.json.gz) · 10 matched blocks per wheel

| Polars | Frames | Prototype | PR #19 | Stock | Prototype wins vs PR #19 | Prototype wins vs stock | PR #19 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 37.661 | 37.905 | 143.756 | 5/10 | 10/10 | 10/10 |
| 1.3.0 | 2 | 45.672 | 45.846 | 270.593 | 5/10 | 10/10 | 10/10 |
| 1.3.0 | 3 | 51.934 | 52.490 | 402.154 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 4 | 58.523 | 58.924 | 533.225 | 4/10 | 10/10 | 10/10 |
| 1.3.0 | 5 | 64.290 | 63.743 | 670.446 | 4/10 | 10/10 | 10/10 |
| 1.3.0 | 6 | 69.259 | 69.224 | 803.488 | 4/10 | 10/10 | 10/10 |
| 1.3.0 | 7 | 75.926 | 76.451 | 936.551 | 4/10 | 10/10 | 10/10 |
| 1.3.0 | 8 | 84.071 | 84.111 | 1074.952 | 4/10 | 10/10 | 10/10 |
| 1.44.2 | 1 | 36.387 | 37.377 | 114.470 | 7/10 | 10/10 | 10/10 |
| 1.44.2 | 2 | 44.895 | 45.365 | 221.346 | 6/10 | 10/10 | 10/10 |
| 1.44.2 | 3 | 51.104 | 51.857 | 327.261 | 7/10 | 10/10 | 10/10 |
| 1.44.2 | 4 | 57.619 | 58.248 | 434.353 | 7/10 | 10/10 | 10/10 |
| 1.44.2 | 5 | 64.170 | 64.212 | 540.461 | 7/10 | 10/10 | 10/10 |
| 1.44.2 | 6 | 69.857 | 70.631 | 645.389 | 7/10 | 10/10 | 10/10 |
| 1.44.2 | 7 | 77.040 | 78.837 | 751.401 | 6/10 | 10/10 | 10/10 |
| 1.44.2 | 8 | 84.111 | 86.427 | 862.139 | 6/10 | 10/10 | 10/10 |
