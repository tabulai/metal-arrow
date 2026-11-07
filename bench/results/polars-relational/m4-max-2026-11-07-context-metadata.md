# Application-metadata launch ordering against PR #18

**The launch-order prototype failed the predeclared retention test. PR #18’s production order has been restored.**

It improves 3/4 of the required 1M first-result medians and 1/2 of the required 1M context medians. All six comparisons had to improve; 4/6 pass. The tested implementation remains reproducible at [prototype commit 696469d](https://github.com/tabulai/metal-arrow/commit/696469d8f727175876be5b7e1e334e61294f1a57).

These runs do not establish reliable three-frame wins on both versions in both schedules. Median crossover and the ≥90% paired-win criterion are reported separately below.

At three 1M frames, candidate wins over stock are 19/20 (primary, Polars 1.3.0), 16/20 (primary, Polars 1.44.2), 10/10 (confirmation, Polars 1.3.0), 7/10 (confirmation, Polars 1.44.2).

No query kernel, input-snapshot algorithm or Python implementation changed. The intended effect is startup scheduling; all later-prefix results and paired losses remain in the appendix.

## Predeclared retention test

The comparisons below use full-precision medians; displayed rounding does not determine the outcome. The rule was fixed before the formal results. [Policy](m4-max-2026-11-07-context-metadata-retention-policy.json) · [Exact evaluation](m4-max-2026-11-07-context-metadata-retention-result.json)

| Cell | Metric | PR #18 ms | Prototype ms | Required improvement |
| --- | --- | ---: | ---: | --- |
| 1m/1.3.0 | first_result_ms | 17.159771 | 17.208854 | Fail |
| 1m/1.44.2 | first_result_ms | 17.426396 | 17.403146 | Pass |
| 1m-confirmation/1.3.0 | first_result_ms | 17.929229 | 17.800959 | Pass |
| 1m-confirmation/1.44.2 | first_result_ms | 18.164479 | 18.153520 | Pass |
| 1M/1.3.0 | context_ms | 8.503167 | 8.464625 | Pass |
| 1M/1.44.2 | context_ms | 8.358000 | 8.467666 | Fail |

## Break-even including startup and preparation

Every threshold must hold at that prefix and every later measured prefix. A dash means no sustained threshold was established.

| Facts | Schedule | Polars | vs stock median | vs stock ≥90% | vs PR #18 median | vs PR #18 ≥90% |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1M | Primary | 1.3.0 | 3 | 3 | — | — |
| 1M | Primary | 1.44.2 | 3 | 4 | — | — |
| 16M | Primary | 1.3.0 | 1 | 1 | — | — |
| 16M | Primary | 1.44.2 | 1 | 1 | 7 | — |
| 1M | Confirmation | 1.3.0 | 3 | 3 | — | — |
| 1M | Confirmation | 1.44.2 | 3 | 4 | 16 | — |
| 16M | Confirmation | 1.3.0 | 1 | 1 | 5 | — |
| 16M | Confirmation | 1.44.2 | 1 | 1 | 1 | — |

| Facts | Schedule | Polars | PR #18 vs stock median | PR #18 vs stock ≥90% |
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

| Facts | Schedule | Polars | Frames | Prototype | PR #18 | Stock | Wins vs PR #18 | Wins vs stock |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | Primary | 1.3.0 | 1 | 17.209 | 17.160 | 8.127 | 10/20 | 0/20 |
| 1M | Primary | 1.3.0 | 3 | 19.381 | 19.412 | 20.429 | 11/20 | 19/20 |
| 1M | Primary | 1.3.0 | 4 | 20.345 | 20.571 | 26.245 | 12/20 | 20/20 |
| 1M | Primary | 1.3.0 | 16 | 32.026 | 31.831 | 96.609 | 7/20 | 20/20 |
| 1M | Primary | 1.44.2 | 1 | 17.403 | 17.426 | 7.821 | 12/20 | 0/20 |
| 1M | Primary | 1.44.2 | 3 | 19.730 | 19.597 | 20.084 | 9/20 | 16/20 |
| 1M | Primary | 1.44.2 | 4 | 20.695 | 20.713 | 26.068 | 9/20 | 20/20 |
| 1M | Primary | 1.44.2 | 16 | 32.391 | 32.189 | 95.631 | 10/20 | 20/20 |
| 16M | Primary | 1.3.0 | 1 | 36.268 | 36.408 | 141.563 | 11/20 | 20/20 |
| 16M | Primary | 1.3.0 | 8 | 82.055 | 81.270 | 1064.448 | 9/20 | 20/20 |
| 16M | Primary | 1.44.2 | 1 | 36.714 | 36.461 | 112.306 | 7/20 | 20/20 |
| 16M | Primary | 1.44.2 | 8 | 80.502 | 81.332 | 846.130 | 13/20 | 20/20 |
| 1M | Confirmation | 1.3.0 | 1 | 17.801 | 17.929 | 8.231 | 5/10 | 0/10 |
| 1M | Confirmation | 1.3.0 | 3 | 19.920 | 20.051 | 20.559 | 6/10 | 10/10 |
| 1M | Confirmation | 1.3.0 | 4 | 20.718 | 21.113 | 26.709 | 6/10 | 10/10 |
| 1M | Confirmation | 1.3.0 | 16 | 32.372 | 32.366 | 98.771 | 7/10 | 10/10 |
| 1M | Confirmation | 1.44.2 | 1 | 18.154 | 18.164 | 8.059 | 7/10 | 0/10 |
| 1M | Confirmation | 1.44.2 | 3 | 20.219 | 20.357 | 20.675 | 8/10 | 7/10 |
| 1M | Confirmation | 1.44.2 | 4 | 21.267 | 21.316 | 26.697 | 8/10 | 10/10 |
| 1M | Confirmation | 1.44.2 | 16 | 33.126 | 33.307 | 96.866 | 6/10 | 10/10 |
| 16M | Confirmation | 1.3.0 | 1 | 36.601 | 36.103 | 142.002 | 2/10 | 10/10 |
| 16M | Confirmation | 1.3.0 | 8 | 80.770 | 81.022 | 1067.933 | 6/10 | 10/10 |
| 16M | Confirmation | 1.44.2 | 1 | 36.659 | 37.003 | 112.972 | 7/10 | 10/10 |
| 16M | Confirmation | 1.44.2 | 8 | 80.130 | 81.807 | 844.493 | 7/10 | 10/10 |

## Startup, preparation and later queries

Each later-query entry is the median within each process after its first query, then the median across blocks. Individual stage medians do not add to a cumulative median. All schedules are included.

| Facts | Schedule | Polars | Prototype startup | PR #18 startup | Prototype prepare | PR #18 prepare | Prototype later query | PR #18 later query | Stock later query |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | Primary | 1.3.0 | 9.742 | 9.743 | 5.180 | 5.265 | 0.978 | 0.905 | 5.867 |
| 1M | Primary | 1.44.2 | 9.626 | 9.566 | 5.381 | 5.424 | 1.016 | 1.024 | 5.793 |
| 16M | Primary | 1.3.0 | 10.005 | 10.157 | 8.026 | 7.889 | 6.195 | 5.863 | 130.794 |
| 16M | Primary | 1.44.2 | 9.907 | 9.925 | 8.033 | 8.035 | 5.845 | 6.014 | 104.273 |
| 1M | Confirmation | 1.3.0 | 10.100 | 10.151 | 5.465 | 5.545 | 0.894 | 0.991 | 6.022 |
| 1M | Confirmation | 1.44.2 | 10.097 | 10.069 | 5.583 | 5.631 | 1.042 | 0.942 | 5.872 |
| 16M | Confirmation | 1.3.0 | 10.270 | 10.226 | 8.041 | 8.066 | 5.856 | 6.138 | 131.571 |
| 16M | Confirmation | 1.44.2 | 10.209 | 10.145 | 8.144 | 8.087 | 5.901 | 6.079 | 103.603 |

## Formal phase and native diagnostics

Each cell has three fresh processes. FFI setup and the allocation probe are nested inside context time. Cold wall includes all diagnostic setup gaps; phase sums exclude them. The phase profile is diagnostic, and the unmodified end-to-end measurements determine performance. [Phase samples](m4-max-2026-11-07-context-metadata-profile.json.gz)

| Facts | Polars | Build | Import | FFI load | Context | Allocation probe | Cold phase sum | Gaps | Cold wall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | PR #18 | 0.979 | 1.651 | 8.503 | 6.826 | 16.691 | 1.203 | 17.897 |
| 1M | 1.3.0 | Prototype | 1.058 | 1.712 | 8.465 | 6.711 | 16.977 | 1.204 | 18.210 |
| 1M | 1.44.2 | PR #18 | 0.991 | 1.692 | 8.358 | 6.639 | 17.118 | 0.098 | 17.214 |
| 1M | 1.44.2 | Prototype | 1.006 | 1.692 | 8.468 | 6.731 | 17.213 | 0.100 | 17.314 |
| 16M | 1.3.0 | PR #18 | 1.179 | 1.669 | 8.419 | 6.723 | 32.571 | 1.266 | 33.837 |
| 16M | 1.3.0 | Prototype | 1.228 | 1.796 | 8.582 | 6.757 | 33.330 | 1.265 | 34.706 |
| 16M | 1.44.2 | PR #18 | 1.176 | 1.703 | 8.401 | 6.630 | 33.113 | 0.111 | 33.224 |
| 16M | 1.44.2 | Prototype | 1.269 | 1.727 | 8.500 | 6.738 | 32.293 | 0.103 | 32.407 |

The old Polars wheel retains substantial profiler setup gaps in both arms. Those gaps are included in cold wall and are not counted as saved work. Native spans overlap and cannot be added. All task labels refer to original work kind rather than launch ordinal. [Native trace and embedded instrumentation](m4-max-2026-11-07-context-metadata-native-profile.json.gz)

| Facts | Polars | PR #18 device | Prototype device | PR #18 application worker | Prototype application worker | PR #18 join | Prototype join |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | 6.504 | 6.485 | 1.482 | 1.503 | 0.007 | 0.008 |
| 1M | 1.44.2 | 6.585 | 6.536 | 1.513 | 1.505 | 0.007 | 0.010 |
| 16M | 1.3.0 | 6.667 | 6.657 | 1.508 | 1.541 | 0.007 | 0.007 |
| 16M | 1.44.2 | 6.843 | 6.753 | 1.531 | 1.528 | 0.007 | 0.007 |

All 12 native samples per build show prerequisite/enumeration overlap and resource-creation overlap. All four workers finish inside the context timer before the first allocation; runtime workers finish before the first dispatch. Both kernels use their archived pipelines without fallback. These checks establish timing boundaries and ordering, not a larger speedup than the measured whole-context/result times.

## Prototype and retention rule

The measured prototype changes only the launch order of PR #18's four existing Metal prerequisites. It starts application metadata first, then bundle localization, language preferences and the user-cache directory (`{3, 0, 1, 2}` in the original task-kind indices). Workers remain in their original indexed slots and execute the same public queries. Every started worker joins before device publication, including failure unwinding; the allocation probe, per-thread autorelease pools, original-process check and CPU behavior are unchanged. Python imports/bindings, input snapshots, GPU kernels and pipeline archives retain PR #18's implementation.

The hypothesis is that earlier application-metadata launch gives shared initialization more time to overlap device enumeration. Thread scheduling still determines actual execution order; starting a worker first does not guarantee that it runs first.

The native traces show that the application worker starts only 13–18 microseconds earlier. Device initialization medians improve by 0.009–0.091 ms, but whole-context time has no consistent improvement. Reordering this small launch window does not remove the remaining device-enumeration cost.

Before generating formal performance results, the retention rule was fixed: all four 1M first-result medians (both wheels in primary and confirmation schedules) must improve over PR #18, and both 1M formal context medians must improve. If either requirement fails, the prototype remains in measurement history but the production launch order is restored. A reliable three-frame claim is a separate requirement: the sustained paired-win rate against stock must be at least 90% in all four 1M cells. Later-prefix losses and all 16M results remain visible regardless of the retention decision.

## Screening and held-out qualification

Sampling the actual Python process after common dependency and adapter loading still placed public URL-property/application initialization inside the first Metal enumeration. Sampling overhead stretches startup and is not used as latency evidence. The screens retained bounded optional work, read-only public APIs and joined lifetimes.

Alternative screens substituted the scriptability property, batched application-property queries, combined batching with earlier application launch, moved localization last, or gated localization until private-URL creation. None established a consistent complete-query improvement that justified retaining it. Earlier application launch alone had the smallest plausible startup benefit, but the short screen did not establish a reliable end-to-end or repeat-query advantage. The formal qualification reported here rejected it.

Screening used the previous later-fact seed. The formal primary and confirmation banks use separately reserved seeds 20261120 and 20261121. Their first fact frame is the unchanged frozen fixture; every later fact frame is regenerated and differs from both the PR #18 banks and the other formal schedule. The independent NumPy oracle was generated from exact PR #18 commit `df93b31ea4f2b2773cce7b7f9b1db433b54a6c15`, cross-checked on both wheels, and frozen with generator/source fingerprints before formal timing. Each formal harness also computes its oracle independently; the audit compares every result with the previously frozen bank.

| Schedule | Facts per frame | Frames | Blocks per wheel | Order seed | Later-fact seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primary | 1,048,576 | 16 | 20 | 20261122 | 20261120 |
| Primary | 16,777,216 | 8 | 20 | 20261123 | 20261120 |
| Confirmation | 1,048,576 | 16 | 10 | 20261124 | 20261121 |
| Confirmation | 16,777,216 | 8 | 10 | 20261125 | 20261121 |

## Timing and comparison

Each ordinary fresh fact frame runs `amount > 0`, a left join to the shared dimension, and grouped row count, non-null count and Int64 sum, including the null-region group. Stock collects one optimized lazy query per frame. Both Metal arms snapshot/index the dimension once and snapshot every fresh fact key and amount. Inputs retain four independent chunks, distinct data and disjoint mutable fact buffers; original frames remain live during the sequence.

Every randomized block runs stock Polars, exact PR #18 and the frozen prototype in sequential fresh processes on Polars 1.3.0 and 1.44.2 with 16 Polars threads. The cumulative timer starts before adapter import and includes native loading, all first symbol lookups, context/device initialization, every prerequisite and join, dimension imports/indexing, resource/archive setup, every fact snapshot, GPU submission and wait, result export and ordering. Interpreter startup, common imports, fixture generation, oracle validation and final dimension disposal remain outside consistently. Bytecode is precompiled for both native arms. OS/driver caches persist; these are fresh-process measurements, not reboot-cold measurements.

Median crossover is the earliest prefix with a lower cumulative median at that prefix and every later one. The 90% criterion applies the same sustained rule to paired wins. Complete prefix vectors are retained for both candidate-versus-stock and candidate-versus-PR #18 comparisons, plus PR #18's own crossover against stock. Stage medians do not add to a median cumulative total.

Both libraries passed a preflight before timing. First-ever OS signature validation of a newly built library is therefore excluded symmetrically; all per-process initialization remains inside the clock.

The formal phase and native profiles each use three blocks, two facts per process, both sizes/wheels, schedule seed 20261126 and fact seed 20261120. Phase instrumentation preserves the full cold wall and explicitly reports hook-setup gaps; phase sums exclude those gaps and are not substituted for end-to-end timings. The native trace uses Python's `mach_absolute_time()` clock and records original task-kind labels, whole device/runtime scopes, joins and dispatches. Overlapping spans are not summed. Instrumentation source/header/clock and binary/archive fingerprints are embedded in the raw diagnostic archive.

## Reproduce

Use the [pinned wheels](m4-max-2026-11-06-stock.md#reproduce) on the recorded Apple M4 Max, 128 GiB host with 16 Polars threads. Create separate exact checkouts for both measured arms. The prototype commit must be used because the final default restores PR #18’s launch order.

```sh
metadata_repo_root="$(pwd)"
metadata_reference="$metadata_repo_root/.build/star-pr18"
metadata_prototype="$metadata_repo_root/.build/star-metadata-prototype"
metadata_reference_build="$metadata_repo_root/.build/star-pr18-metal"
metadata_prototype_build="$metadata_repo_root/.build/star-metadata-metal"
metadata_python_min="$metadata_repo_root/.build/star-pl130/bin/python"
metadata_python_current="$metadata_repo_root/.build/star-pl1442/bin/python"
git -C "$metadata_repo_root" worktree add --detach "$metadata_reference" df93b31ea4f2b2773cce7b7f9b1db433b54a6c15
git -C "$metadata_repo_root" worktree add --detach "$metadata_prototype" 696469d8f727175876be5b7e1e334e61294f1a57
cmake -S "$metadata_reference" -B "$metadata_reference_build" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake -S "$metadata_prototype" -B "$metadata_prototype_build" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake --build "$metadata_reference_build" --target macore -j 8
cmake --build "$metadata_prototype_build" --target macore -j 8
run_metadata() (
  cd "$metadata_prototype" || exit
  "$metadata_python_current" -B -m bench.polars_relational.prepared_dimension \
    --python "$metadata_python_min" --python "$metadata_python_current" \
    --library "$metadata_prototype_build/libmetalarrow.dylib" \
    --reference-tree "$metadata_reference" --reference-library "$metadata_reference_build/libmetalarrow.dylib" \
    --threads 16 --host 'Apple M4 Max, 128 GiB' --fact-import direct --reference-label pr18 "$@"
)
run_metadata --size 1M --batches 16 --blocks 20 --seed 20261122 --fact-seed 20261120 --out "$metadata_repo_root/.build/metadata-1m.json.gz"
run_metadata --size 16M --batches 8 --blocks 20 --seed 20261123 --fact-seed 20261120 --out "$metadata_repo_root/.build/metadata-16m.json.gz"
run_metadata --size 1M --batches 16 --blocks 10 --seed 20261124 --fact-seed 20261121 --out "$metadata_repo_root/.build/metadata-1m-confirmation.json.gz"
run_metadata --size 16M --batches 8 --blocks 10 --seed 20261125 --fact-seed 20261121 --out "$metadata_repo_root/.build/metadata-16m-confirmation.json.gz"
(
  cd "$metadata_prototype" || exit
  "$metadata_python_current" -B -m bench.polars_relational.startup_profile \
    --python "$metadata_python_min" --python "$metadata_python_current" \
    --build pr18 "$metadata_reference" "$metadata_reference_build/libmetalarrow.dylib" \
    --build direct_snapshot "$metadata_prototype" "$metadata_prototype_build/libmetalarrow.dylib" \
    --blocks 3 --batches 2 --threads 16 --seed 20261126 --fact-seed 20261120 \
    --out "$metadata_repo_root/.build/metadata-profile.json.gz"
)
```

Keep the matching `metal_arrow_pipelines.metalarc` beside each library. Its loading is timed, while native/offline shader compilation is outside the query clock. The unchanged archive SHA-256 is `0d4fb791a0e8a8d83ae6ed063bb17a3c3a33c80a4c9c597ba8f4eeb136304d96`. This experiment does not establish gains on another driver, GPU or application/preference state.

## Provenance and verification

The measured prototype is `696469d8f727175876be5b7e1e334e61294f1a57`; exact PR #18 is `df93b31ea4f2b2773cce7b7f9b1db433b54a6c15`. Commit `dd47e82` restores the production startup order; final runtime sources match PR #18. Raw samples contain source, native-library, pipeline-archive and pinned-wheel fingerprints. Independent audits pass for **4,320 complete ordered query results** across 360 benchmark processes, plus **96 profiling results**. They reconstruct all schedules, cumulative arithmetic, every prefix median/win count, null-region outputs, copy receipts and dispatch counts.

The four pre-timing oracle banks retain the complete producer source, source hashes, wheel checks, timestamps and full expected rows. The first frame matches PR #18 exactly, and every later frame differs from PR #18 and from the other formal schedule.

| Bank | SHA-256 |
| --- | --- |
| [1m](m4-max-2026-11-07-context-metadata-oracle-1m.json.gz) | `2d8ac55b3c201b3b6c6ed8176dfb0c2f9770e7d555187d6149fc4a0bf6668636` |
| [16m](m4-max-2026-11-07-context-metadata-oracle-16m.json.gz) | `34b403f82b456ec32890b62a80494bb2eb7b958aea4ac88cdbf2b53363c6de9f` |
| [1m-confirmation](m4-max-2026-11-07-context-metadata-oracle-1m-confirmation.json.gz) | `fa75137eeca9f94f848456e34f6588b17d8c5c301d49cd9eba3567d7532b8777` |
| [16m-confirmation](m4-max-2026-11-07-context-metadata-oracle-16m-confirmation.json.gz) | `b61c01b15cd40e798595535434626e509c7e5114beaa5e8d42111a31cecda984` |

Validation of the measured implementation:

- Fresh Metal CTest: 43/43.
- Full `tests/s1`: 210 tests per backend, with two expected Metal skips and 42 expected CPU skips. The unchanged CPU implementation uses the retained PR #18 CPU library; no new CPU CTest run is claimed.
- Polars: 83/83 Metal tests per wheel; 68 CPU tests per wheel with 17 expected skips.
- Pandas: 65/65. The complete built wheel passes smoke checks on both versions; actual PR #16/#17/#18 and an older library lacking optional symbols pass compatibility checks.

## Every cumulative prefix

All medians are milliseconds. These tables preserve every later-prefix loss and PR #18’s own paired wins against stock.

### 1M primary

[Raw samples](m4-max-2026-11-07-context-metadata-1m.json.gz) · 20 matched blocks per wheel

| Polars | Frames | Prototype | PR #18 | Stock | Prototype wins vs PR #18 | Prototype wins vs stock | PR #18 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 17.209 | 17.160 | 8.127 | 10/20 | 0/20 | 0/20 |
| 1.3.0 | 2 | 18.350 | 18.298 | 14.372 | 10/20 | 0/20 | 0/20 |
| 1.3.0 | 3 | 19.381 | 19.412 | 20.429 | 11/20 | 19/20 | 18/20 |
| 1.3.0 | 4 | 20.345 | 20.571 | 26.245 | 12/20 | 20/20 | 20/20 |
| 1.3.0 | 5 | 21.243 | 21.539 | 32.379 | 11/20 | 20/20 | 20/20 |
| 1.3.0 | 6 | 22.285 | 22.564 | 38.325 | 11/20 | 20/20 | 20/20 |
| 1.3.0 | 7 | 23.303 | 23.429 | 44.123 | 10/20 | 20/20 | 20/20 |
| 1.3.0 | 8 | 24.384 | 24.261 | 49.867 | 7/20 | 20/20 | 20/20 |
| 1.3.0 | 9 | 25.441 | 25.207 | 55.813 | 7/20 | 20/20 | 20/20 |
| 1.3.0 | 10 | 26.478 | 26.218 | 61.555 | 8/20 | 20/20 | 20/20 |
| 1.3.0 | 11 | 27.425 | 27.188 | 67.627 | 11/20 | 20/20 | 20/20 |
| 1.3.0 | 12 | 28.297 | 28.033 | 73.581 | 9/20 | 20/20 | 20/20 |
| 1.3.0 | 13 | 29.094 | 28.938 | 79.131 | 8/20 | 20/20 | 20/20 |
| 1.3.0 | 14 | 30.147 | 29.837 | 85.032 | 7/20 | 20/20 | 20/20 |
| 1.3.0 | 15 | 31.145 | 30.860 | 90.793 | 7/20 | 20/20 | 20/20 |
| 1.3.0 | 16 | 32.026 | 31.831 | 96.609 | 7/20 | 20/20 | 20/20 |
| 1.44.2 | 1 | 17.403 | 17.426 | 7.821 | 12/20 | 0/20 | 0/20 |
| 1.44.2 | 2 | 18.619 | 18.455 | 14.191 | 9/20 | 0/20 | 0/20 |
| 1.44.2 | 3 | 19.730 | 19.597 | 20.084 | 9/20 | 16/20 | 16/20 |
| 1.44.2 | 4 | 20.695 | 20.713 | 26.068 | 9/20 | 20/20 | 20/20 |
| 1.44.2 | 5 | 21.725 | 21.725 | 32.049 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 6 | 22.738 | 22.784 | 37.740 | 11/20 | 20/20 | 20/20 |
| 1.44.2 | 7 | 23.798 | 23.678 | 43.341 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 8 | 24.791 | 24.620 | 49.309 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 9 | 25.631 | 25.444 | 55.082 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 10 | 26.530 | 26.556 | 60.974 | 12/20 | 20/20 | 20/20 |
| 1.44.2 | 11 | 27.553 | 27.539 | 66.688 | 11/20 | 20/20 | 20/20 |
| 1.44.2 | 12 | 28.571 | 28.420 | 72.449 | 12/20 | 20/20 | 20/20 |
| 1.44.2 | 13 | 29.599 | 29.347 | 78.176 | 11/20 | 20/20 | 20/20 |
| 1.44.2 | 14 | 30.325 | 30.278 | 84.005 | 11/20 | 20/20 | 20/20 |
| 1.44.2 | 15 | 31.398 | 31.164 | 89.927 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 16 | 32.391 | 32.189 | 95.631 | 10/20 | 20/20 | 20/20 |

### 16M primary

[Raw samples](m4-max-2026-11-07-context-metadata-16m.json.gz) · 20 matched blocks per wheel

| Polars | Frames | Prototype | PR #18 | Stock | Prototype wins vs PR #18 | Prototype wins vs stock | PR #18 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 36.268 | 36.408 | 141.563 | 11/20 | 20/20 | 20/20 |
| 1.3.0 | 2 | 44.616 | 44.479 | 267.335 | 12/20 | 20/20 | 20/20 |
| 1.3.0 | 3 | 49.534 | 50.080 | 395.341 | 11/20 | 20/20 | 20/20 |
| 1.3.0 | 4 | 55.373 | 55.677 | 526.976 | 10/20 | 20/20 | 20/20 |
| 1.3.0 | 5 | 61.782 | 61.775 | 658.144 | 11/20 | 20/20 | 20/20 |
| 1.3.0 | 6 | 67.793 | 67.480 | 790.750 | 12/20 | 20/20 | 20/20 |
| 1.3.0 | 7 | 74.306 | 73.366 | 922.154 | 9/20 | 20/20 | 20/20 |
| 1.3.0 | 8 | 82.055 | 81.270 | 1064.448 | 9/20 | 20/20 | 20/20 |
| 1.44.2 | 1 | 36.714 | 36.461 | 112.306 | 7/20 | 20/20 | 20/20 |
| 1.44.2 | 2 | 44.484 | 44.178 | 215.395 | 8/20 | 20/20 | 20/20 |
| 1.44.2 | 3 | 50.126 | 49.662 | 317.630 | 8/20 | 20/20 | 20/20 |
| 1.44.2 | 4 | 55.665 | 55.437 | 420.240 | 8/20 | 20/20 | 20/20 |
| 1.44.2 | 5 | 61.515 | 61.560 | 526.774 | 8/20 | 20/20 | 20/20 |
| 1.44.2 | 6 | 67.310 | 67.285 | 630.747 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 7 | 73.627 | 73.770 | 735.364 | 13/20 | 20/20 | 20/20 |
| 1.44.2 | 8 | 80.502 | 81.332 | 846.130 | 13/20 | 20/20 | 20/20 |

### 1M confirmation

[Raw samples](m4-max-2026-11-07-context-metadata-1m-confirmation.json.gz) · 10 matched blocks per wheel

| Polars | Frames | Prototype | PR #18 | Stock | Prototype wins vs PR #18 | Prototype wins vs stock | PR #18 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 17.801 | 17.929 | 8.231 | 5/10 | 0/10 | 0/10 |
| 1.3.0 | 2 | 18.946 | 18.995 | 14.690 | 6/10 | 0/10 | 0/10 |
| 1.3.0 | 3 | 19.920 | 20.051 | 20.559 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 4 | 20.718 | 21.113 | 26.709 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 5 | 21.662 | 21.966 | 32.747 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 6 | 22.646 | 22.902 | 38.776 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 7 | 23.632 | 23.933 | 44.805 | 7/10 | 10/10 | 10/10 |
| 1.3.0 | 8 | 24.658 | 24.919 | 50.686 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 9 | 25.542 | 25.840 | 56.717 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 10 | 26.579 | 26.784 | 62.750 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 11 | 27.478 | 27.704 | 68.961 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 12 | 28.434 | 28.622 | 74.829 | 7/10 | 10/10 | 10/10 |
| 1.3.0 | 13 | 29.364 | 29.467 | 80.646 | 8/10 | 10/10 | 10/10 |
| 1.3.0 | 14 | 30.248 | 30.407 | 86.610 | 8/10 | 10/10 | 10/10 |
| 1.3.0 | 15 | 31.185 | 31.474 | 92.555 | 8/10 | 10/10 | 10/10 |
| 1.3.0 | 16 | 32.372 | 32.366 | 98.771 | 7/10 | 10/10 | 10/10 |
| 1.44.2 | 1 | 18.154 | 18.164 | 8.059 | 7/10 | 0/10 | 0/10 |
| 1.44.2 | 2 | 19.317 | 19.353 | 14.368 | 8/10 | 0/10 | 0/10 |
| 1.44.2 | 3 | 20.219 | 20.357 | 20.675 | 8/10 | 7/10 | 6/10 |
| 1.44.2 | 4 | 21.267 | 21.316 | 26.697 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 5 | 22.254 | 22.263 | 32.799 | 7/10 | 10/10 | 10/10 |
| 1.44.2 | 6 | 23.217 | 23.382 | 38.408 | 9/10 | 10/10 | 10/10 |
| 1.44.2 | 7 | 24.034 | 24.365 | 44.405 | 9/10 | 10/10 | 10/10 |
| 1.44.2 | 8 | 24.854 | 25.476 | 50.331 | 9/10 | 10/10 | 10/10 |
| 1.44.2 | 9 | 25.834 | 26.504 | 55.884 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 10 | 27.050 | 27.637 | 61.837 | 7/10 | 10/10 | 10/10 |
| 1.44.2 | 11 | 27.961 | 28.713 | 68.133 | 6/10 | 10/10 | 10/10 |
| 1.44.2 | 12 | 29.161 | 29.898 | 73.682 | 7/10 | 10/10 | 10/10 |
| 1.44.2 | 13 | 30.377 | 30.723 | 79.318 | 7/10 | 10/10 | 10/10 |
| 1.44.2 | 14 | 31.406 | 31.570 | 85.224 | 7/10 | 10/10 | 10/10 |
| 1.44.2 | 15 | 32.399 | 32.399 | 91.204 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 16 | 33.126 | 33.307 | 96.866 | 6/10 | 10/10 | 10/10 |

### 16M confirmation

[Raw samples](m4-max-2026-11-07-context-metadata-16m-confirmation.json.gz) · 10 matched blocks per wheel

| Polars | Frames | Prototype | PR #18 | Stock | Prototype wins vs PR #18 | Prototype wins vs stock | PR #18 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 36.601 | 36.103 | 142.002 | 2/10 | 10/10 | 10/10 |
| 1.3.0 | 2 | 44.135 | 43.905 | 270.646 | 5/10 | 10/10 | 10/10 |
| 1.3.0 | 3 | 49.814 | 49.547 | 397.700 | 5/10 | 10/10 | 10/10 |
| 1.3.0 | 4 | 55.430 | 55.205 | 526.080 | 5/10 | 10/10 | 10/10 |
| 1.3.0 | 5 | 61.278 | 61.497 | 657.935 | 7/10 | 10/10 | 10/10 |
| 1.3.0 | 6 | 66.863 | 67.673 | 792.123 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 7 | 73.217 | 73.833 | 927.123 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 8 | 80.770 | 81.022 | 1067.933 | 6/10 | 10/10 | 10/10 |
| 1.44.2 | 1 | 36.659 | 37.003 | 112.972 | 7/10 | 10/10 | 10/10 |
| 1.44.2 | 2 | 44.388 | 44.873 | 214.326 | 7/10 | 10/10 | 10/10 |
| 1.44.2 | 3 | 49.865 | 50.538 | 315.099 | 6/10 | 10/10 | 10/10 |
| 1.44.2 | 4 | 55.453 | 56.356 | 415.475 | 7/10 | 10/10 | 10/10 |
| 1.44.2 | 5 | 61.699 | 62.137 | 522.076 | 6/10 | 10/10 | 10/10 |
| 1.44.2 | 6 | 67.195 | 68.273 | 628.053 | 6/10 | 10/10 | 10/10 |
| 1.44.2 | 7 | 72.629 | 74.323 | 733.627 | 6/10 | 10/10 | 10/10 |
| 1.44.2 | 8 | 80.130 | 81.807 | 844.493 | 7/10 | 10/10 | 10/10 |
