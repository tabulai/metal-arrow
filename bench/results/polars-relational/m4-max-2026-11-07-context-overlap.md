# Reducing Polars Metal context startup

**Context initialization falls from 9.37–9.65 ms to 8.23–8.50 ms. The 1M median break-even is now three frames on both Polars versions in both schedules, but reliable crossover across both versions remains four frames: current-wheel confirmation wins only 8/10 blocks at three.**

At three frames, the candidate beats stock in 20/20 primary blocks on each version, then 9/10 confirmation blocks on Polars 1.3.0 and 8/10 on 1.44.2. All four-frame comparisons beat stock in every block. Thus these runs improve the median crossover, but do not establish uniformly reliable three-frame wins.

Primary 1M first-result medians improve from 18.85 → 17.54 ms on 1.3.0 and 19.33 → 17.82 ms on 1.44.2. The clock includes initial adapter/library loading, every first native-symbol lookup, device initialization and joins, dimension preparation, fact import and sorted output.

At 16M, Metal continues to beat stock from the first frame in every block. The benefit against PR #17 is smaller and can disappear on later frames: primary 1.3.0 ends at 88.92 ms versus PR #17’s 88.63 ms after eight frames. This is a startup optimization; it does not establish a consistent repeat-query throughput gain.

## Break-even including all startup costs

Each threshold must hold at that prefix and every later measured prefix. Primary schedules use 20 blocks per wheel; confirmations use ten. A dash means no sustained threshold was established.

| Facts | Schedule | Polars | vs stock median | vs stock ≥90% | vs PR #17 median | vs PR #17 ≥90% |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1M | Primary | 1.3.0 | 3 | 3 | 1 | 7 |
| 1M | Primary | 1.44.2 | 3 | 3 | 1 | — |
| 16M | Primary | 1.3.0 | 1 | 1 | — | — |
| 16M | Primary | 1.44.2 | 1 | 1 | 1 | — |
| 1M | Confirmation | 1.3.0 | 3 | 3 | 1 | 1 |
| 1M | Confirmation | 1.44.2 | 3 | 4 | 1 | — |
| 16M | Confirmation | 1.3.0 | 1 | 1 | 1 | — |
| 16M | Confirmation | 1.44.2 | 1 | 1 | 1 | — |

PR #17 itself has a three-frame median crossing in three of the four 1M cells and four frames in the current-wheel primary run. Its ≥90% threshold remains four frames in every 1M cell. Both PR #17 and the candidate cross against stock at one frame under both criteria at 16M. The same-session reference is shown rather than assuming the previous report’s timings will repeat.

## First result and the three/four-frame region

All values are cumulative medians in milliseconds. Counts compare matched blocks. Every measured prefix, including later losses against PR #17, appears in the appendix.

| Facts | Schedule | Polars | Frames | Candidate | PR #17 | Stock | Wins vs PR #17 | Wins vs stock |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | Primary | 1.3.0 | 1 | 17.54 | 18.85 | 8.57 | 20/20 | 0/20 |
| 1M | Primary | 1.3.0 | 3 | 19.75 | 20.90 | 21.64 | 20/20 | 20/20 |
| 1M | Primary | 1.3.0 | 4 | 20.71 | 22.01 | 28.18 | 18/20 | 20/20 |
| 1M | Primary | 1.3.0 | 16 | 33.00 | 34.17 | 102.73 | 18/20 | 20/20 |
| 1M | Primary | 1.44.2 | 1 | 17.82 | 19.33 | 8.47 | 20/20 | 0/20 |
| 1M | Primary | 1.44.2 | 3 | 20.11 | 21.82 | 21.78 | 19/20 | 20/20 |
| 1M | Primary | 1.44.2 | 4 | 21.14 | 22.93 | 27.84 | 20/20 | 20/20 |
| 1M | Primary | 1.44.2 | 16 | 33.83 | 34.69 | 101.43 | 16/20 | 20/20 |
| 16M | Primary | 1.3.0 | 1 | 39.01 | 40.21 | 143.67 | 15/20 | 20/20 |
| 16M | Primary | 1.3.0 | 8 | 88.92 | 88.63 | 1094.33 | 10/20 | 20/20 |
| 16M | Primary | 1.44.2 | 1 | 38.96 | 42.39 | 117.75 | 17/20 | 20/20 |
| 16M | Primary | 1.44.2 | 8 | 88.73 | 91.65 | 867.34 | 14/20 | 20/20 |
| 1M | Confirmation | 1.3.0 | 1 | 18.19 | 19.76 | 8.59 | 10/10 | 0/10 |
| 1M | Confirmation | 1.3.0 | 3 | 20.44 | 21.92 | 22.32 | 10/10 | 9/10 |
| 1M | Confirmation | 1.3.0 | 4 | 21.37 | 22.95 | 28.54 | 10/10 | 10/10 |
| 1M | Confirmation | 1.3.0 | 16 | 33.66 | 35.47 | 103.62 | 10/10 | 10/10 |
| 1M | Confirmation | 1.44.2 | 1 | 18.42 | 19.89 | 8.71 | 9/10 | 0/10 |
| 1M | Confirmation | 1.44.2 | 3 | 20.73 | 22.01 | 22.14 | 9/10 | 8/10 |
| 1M | Confirmation | 1.44.2 | 4 | 21.78 | 23.15 | 28.04 | 9/10 | 10/10 |
| 1M | Confirmation | 1.44.2 | 16 | 34.02 | 34.47 | 100.95 | 8/10 | 10/10 |
| 16M | Confirmation | 1.3.0 | 1 | 39.48 | 40.97 | 145.42 | 6/10 | 10/10 |
| 16M | Confirmation | 1.3.0 | 8 | 88.53 | 91.13 | 1101.78 | 8/10 | 10/10 |
| 16M | Confirmation | 1.44.2 | 1 | 40.52 | 42.73 | 117.77 | 8/10 | 10/10 |
| 16M | Confirmation | 1.44.2 | 8 | 89.76 | 92.45 | 872.92 | 8/10 | 10/10 |

## Preparation and repeat queries

Primary-run medians are shown below. Later-query entries take the median after the first query within each process, then the median across blocks. The cumulative tables use complete per-process elapsed time, not sums of these stage medians.

| Facts | Polars | Candidate startup | PR #17 startup | Candidate prepare | PR #17 prepare | Candidate later query | PR #17 later query | Stock later query |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | 9.816 | 11.288 | 5.347 | 5.232 | 1.016 | 1.046 | 6.189 |
| 1M | 1.44.2 | 9.782 | 11.186 | 5.438 | 5.511 | 1.031 | 0.992 | 6.149 |
| 16M | 1.3.0 | 10.196 | 11.691 | 7.970 | 8.045 | 6.984 | 6.493 | 133.805 |
| 16M | 1.44.2 | 9.995 | 12.945 | 8.166 | 7.977 | 7.019 | 7.019 | 106.698 |

The old-wheel 16M primary later-query median is 6.984 ms for the candidate versus 6.493 ms for PR #17, while confirmation reverses that comparison (6.449 versus 7.000 ms). No query kernel or fact-snapshot algorithm changed. The observations support a startup benefit and leave repeat-query performance variable; the full prefix tables preserve those reversals.

## Formal context and native profiles

The phase profile uses three fresh processes per size/version/build and uninstrumented native libraries. CDLL loading, FFI setup and the allocation probe are nested within context time. Each cold wall includes diagnostic hook-setup gaps, while the phase sum excludes them. Individual medians do not add. [Phase samples](m4-max-2026-11-07-context-overlap-profile.json.gz) · [Profiler](../../polars_relational/startup_profile.py)

| Facts | Polars | Build | Adapter import | FFI load | Context | Allocation probe |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | PR #17 | 2.517 | 1.753 | 9.372 | 7.629 |
| 1M | 1.3.0 | Candidate | 1.029 | 1.717 | 8.360 | 6.618 |
| 1M | 1.44.2 | PR #17 | 1.396 | 1.832 | 9.648 | 7.793 |
| 1M | 1.44.2 | Candidate | 1.021 | 1.626 | 8.226 | 6.575 |
| 16M | 1.3.0 | PR #17 | 2.959 | 1.780 | 9.462 | 7.675 |
| 16M | 1.3.0 | Candidate | 1.197 | 1.736 | 8.499 | 6.736 |
| 16M | 1.44.2 | PR #17 | 1.588 | 1.994 | 9.639 | 7.612 |
| 16M | 1.44.2 | Candidate | 1.247 | 1.691 | 8.462 | 6.743 |

| Facts | Polars | Build | Cold phase sum | Instrumentation gaps | Cold wall |
| --- | --- | --- | ---: | ---: | ---: |
| 1M | 1.3.0 | PR #17 | 19.324 | 0.091 | 19.415 |
| 1M | 1.3.0 | Candidate | 17.285 | 1.185 | 18.470 |
| 1M | 1.44.2 | PR #17 | 19.056 | 0.098 | 19.154 |
| 1M | 1.44.2 | Candidate | 17.011 | 0.098 | 17.109 |
| 16M | 1.3.0 | PR #17 | 38.232 | 0.104 | 38.336 |
| 16M | 1.3.0 | Candidate | 35.547 | 1.426 | 37.001 |
| 16M | 1.44.2 | PR #17 | 36.323 | 0.105 | 36.422 |
| 16M | 1.44.2 | Candidate | 36.713 | 0.111 | 36.823 |

The old-wheel candidate performs some deferred Python work during profiler setup, so its apparent adapter-import/phase-sum saving is partly a shift into the instrumentation gap. Those sums are not used as end-to-end savings. The full cold wall retains the gap, and the benchmark above has no such instrumentation. Context time itself remains fully bracketed and improves in all four cells. The small phase profile’s current-wheel 16M cold wall is slightly slower despite faster context; it is not substituted for the larger end-to-end schedules.

Native traces use the same `mach_absolute_time()` clock as Python, with the complete instrumentation header, patch and binary/archive checksums embedded. All four candidate prerequisite workers finish inside context creation, before the first buffer allocation. GPU resource workers finish inside preparation before the first dispatch. Worker spans overlap and cannot be summed. [Native trace](m4-max-2026-11-07-context-overlap-native-profile.json.gz)

| Facts | Polars | PR #17 device | Candidate device | Candidate application worker | PR #17 final join | Candidate final join |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | 7.664 | 6.601 | 1.446 | 0.006 | 0.007 |
| 1M | 1.44.2 | 7.481 | 6.570 | 1.524 | 0.006 | 0.008 |
| 16M | 1.3.0 | 7.734 | 6.806 | 1.552 | 0.007 | 0.008 |
| 16M | 1.44.2 | 7.709 | 6.581 | 1.492 | 0.008 | 0.010 |

All 12 samples per build show prerequisite/enumeration overlap and queue/library/archive overlap. Both kernels use their exact archived pipelines without compiler fallback. The native whole-device spans improve in all four cells, with every worker and join included. All 48 native and 48 phase outputs match the pinned oracle.

## Implementation

Importing the Polars adapter no longer imports the standalone join and grouped-aggregation implementations unless the caller requests `join`, `Aggregate` or `group_agg`. Module attribute access returns and caches the original objects, retaining their signatures, identities and pickling behavior. `dir()` and wildcard imports continue to expose the public names. The prepared fused query uses a small shared helper for the same four owned output columns, Arrow-to-Polars conversion, count-type conversion and result naming; its query algorithm is unchanged.

The native loader retains the complete signature catalogue but resolves a C entry point when the caller first requests it. A `ctypes.CDLL` subclass assigns the declared argument and return types before returning or caching that function, including release functions and pointer-returning status messages. Optional functions absent from an older library still raise `AttributeError`, preserving feature checks. This defers unused function lookup; it does not execute a native call with an untyped signature. Building the signature catalogue, loading the library and every first function lookup needed by context creation, preparation and queries remain inside their original timed call.

The first Metal allocation overlaps one additional read-only prerequisite with device enumeration. A fourth temporary worker queries the main bundle URL's `kCFURLIsApplicationKey` property through CoreFoundation. Apple documents the application flag as [read-only](https://developer.apple.com/documentation/foundation/urlresourcekey/isapplicationkey); the [resource-property query](https://developer.apple.com/documentation/corefoundation/cfurlcopyresourcepropertyforkey%28_%3A_%3A_%3A_%3A%29) synchronously retrieves and caches metadata. It creates a private file URL so the resource-property cache is not shared with other callers, and releases the copied path, URL, property value and error. The value does not affect device selection or query results. The existing destructor joins every started worker before publishing the device, including error unwinding. A failure to create a worker leaves the normal enumeration path available.

Context initialization remains synchronous and retains its allocation probe. All four prerequisite workers finish within the context call before the first buffer allocation. There is no preparatory Metal call before the timed adapter import. Queue/library/archive setup, input snapshots and query kernels retain PR #17's behavior. The runtime still has its pre-initialization fork check, and CPU execution does not start these Metal workers.

## Profiling basis and discarded alternatives

Sampling the actual Python adapter after fixture construction showed IOSurface requesting URL properties and entering LaunchServices initialization during device enumeration. This application-bundle path was absent from the standalone native executable. That observation motivated the additional public metadata query; it is a property of the sampled macOS/Python stack, not a guaranteed implementation detail of Metal. Sampling adds observer overhead, so sampled elapsed times and stack counts are not used as latency estimates.

Bounded screens also examined Objective-C equivalents of the existing prerequisites, a user-record lookup, additional preferences, an IOSurface property query and a temporary IOSurface. The user-record variant improved a native microprobe but failed the complete Python adapter screen and was removed. Both application and scriptability URL properties advanced through the small actual-adapter screen; the simpler application flag was selected because the scriptability variant did not establish a consistent complete-query advantage across both wheels. None of those screening timings replaces the formal combined-candidate comparison above.

## Timing, workload and crossover

The benchmark compares exact PR #17 commit `4284846c18576eb01b1e165890f9aa30eb5000d6`, its published native-library and archive fingerprints, and a separately frozen implementation commit for the candidate. The input fixtures, independent NumPy oracle and query semantics are unchanged.

Each ordinary fresh fact frame runs `amount > 0`, a left join to the shared customer dimension, and grouped row count, non-null amount count and Int64 sum, preserving the null-region group. Stock collects one optimized lazy query per fact frame. Both Metal arms prepare one private dimension snapshot and index, then take fresh owned snapshots of each fact key and amount. Fact frames have four chunks per column, distinct data and disjoint mutable buffers; all sources remain live through the timed sequence. The 1M/16M cases use 1,048,576/16,777,216 fact rows and 131,072/2,097,152 dimension rows.

A randomized block runs all three engines on Polars 1.3.0 and 1.44.2 in separate fresh processes, sequentially on one M4 Max with 16 Polars threads. The cumulative clock starts before adapter import. It includes native loading, metadata setup and all first symbol lookups, context/device initialization, all prerequisite workers and joins, dimension snapshots/indexing, queue/library/archive creation, every fact snapshot, GPU submission and wait, result export and final ordering. Interpreter startup, common dependency imports, fixture generation, oracle comparison and final dimension disposal are excluded consistently. OS and driver caches may persist between processes; this is not a machine-cold experiment.

The primary schedules use 20 blocks, with sixteen 1M facts or eight 16M facts per worker. Confirmations use ten blocks and change both run order and the later-fact seed. Median crossover is the earliest measured prefix with a lower cumulative median at that prefix and every later one. The 90% criterion applies the same sustained rule to paired wins. A lower crossover claim must hold in both the primary and independent confirmation schedules. The observed median and paired-win criteria are reported separately; a single marginal three-frame median is not a consistent three-frame result.

The formal phase profile uses uninstrumented native libraries in three matched blocks on both sizes and versions. A separate native trace records whole device/runtime scopes, all prerequisite spans and joins, API calls and thread IDs, including the new application-property worker. Absolute Python phase and query boundaries show that device initialization and its worker joins remain within the context timer, and runtime resources finish within dimension preparation before the first dispatch. The diagnostic cold wall includes instrumentation gaps; the sum of separately bracketed phases excludes them, so wall time must be retained when evaluating any overlapping work. Worker events overlap and must not be added. Source patches, instrumentation headers, source/library/archive fingerprints and raw timing records make this diagnostic reproducible. Native tracing is excluded from the end-to-end benchmark.

## Reproduce

Use the [pinned wheel setup](m4-max-2026-11-06-stock.md#reproduce). The recorded host is an Apple M4 Max with 128 GiB, macOS 26.6.2, Python 3.13.3, PyArrow 20.0.0, NumPy 2.5.2 and UInt32 Polars indices. From the frozen candidate checkout:

```sh
git worktree add --detach .build/star-pr17 4284846c18576eb01b1e165890f9aa30eb5000d6
cmake -S .build/star-pr17 -B .build/star-pr17-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake -S . -B .build/star-overlap-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake --build .build/star-pr17-metal --target macore -j 8
cmake --build .build/star-overlap-metal --target macore -j 8
run_overlap() {
  python3 -B -m bench.polars_relational.prepared_dimension \
    --python .build/star-pl130/bin/python --python .build/star-pl1442/bin/python \
    --library .build/star-overlap-metal/libmetalarrow.dylib \
    --reference-tree .build/star-pr17 --reference-library .build/star-pr17-metal/libmetalarrow.dylib \
    --threads 16 --host 'Apple M4 Max, 128 GiB' --fact-import direct --reference-label pr17 "$@"
}
run_overlap --size 1M --batches 16 --blocks 20 --seed 20261110 --fact-seed 20261108 --out .build/overlap-1m.json.gz
run_overlap --size 16M --batches 8 --blocks 20 --seed 20261106 --fact-seed 20261108 --out .build/overlap-16m.json.gz
run_overlap --size 1M --batches 16 --blocks 10 --seed 20261111 --fact-seed 20261109 --out .build/overlap-1m-confirmation.json.gz
run_overlap --size 16M --batches 8 --blocks 10 --seed 20261107 --fact-seed 20261109 --out .build/overlap-16m-confirmation.json.gz

python3 -B -m bench.polars_relational.startup_profile \
  --python .build/star-pl130/bin/python --python .build/star-pl1442/bin/python \
  --build pr17 .build/star-pr17 .build/star-pr17-metal/libmetalarrow.dylib \
  --build direct_snapshot . .build/star-overlap-metal/libmetalarrow.dylib \
  --blocks 3 --batches 2 --threads 16 --seed 20261115 --fact-seed 20261108 \
  --out .build/overlap-profile.json.gz
```

Keep each `metal_arrow_pipelines.metalarc` beside its corresponding native library when relocating the builds. The runtime measurements include loading it; offline compilation of both native builds remains outside query timing. Performance qualification covers this workload and host, and does not establish gains on other drivers, GPUs, or application preference states.

## Provenance, verification and limits

The measured implementation is `811f82f2a2ba768ce0c7e2a6f5d1e08c2c944bc0`; the exact PR #17 reference is `4284846c18576eb01b1e165890f9aa30eb5000d6`. The native pipeline archive is unchanged from PR #17: SHA-256 `0d4fb791a0e8a8d83ae6ed063bb17a3c3a33c80a4c9c597ba8f4eeb136304d96`. Raw files include exact wheel, adapter, harness, native-library and archive fingerprints. All four oracle banks, including independent later-fact seeds, equal their PR #17 snapshots.

Independent audits verify **4,320 full ordered results** across 360 fresh processes, plus **96 profiling results**. They reconstruct randomized schedules, all cumulative times, every prefix median and paired-win count, null-region results, dimension/fact copy receipts and dispatch counts. One dimension snapshot plus each fresh packed fact snapshot is charged; there is no borrowed zero-copy input in this comparison. The native trace additionally verifies all worker completion boundaries inside Python timers.

Validation completed for the implementation:

- Native CTest: 43/43 Metal tests and 22/22 CPU tests.
- Full `tests/s1`: 210 tests per backend, with two expected Metal skips and 42 expected CPU skips.
- Polars: 83/83 Metal tests on each wheel; 68 CPU tests on each wheel with 17 expected skips.
- Pandas: 65/65 tests. Legacy-library compatibility and a complete built-wheel import/query smoke check also pass on both Polars versions.

This host/workload comparison does not establish gains on another driver, GPU, application bundle or preference state. Fresh processes retain OS/driver caches; this is not a reboot-cold or first-ever binary-validation benchmark. The standalone group/join APIs remain available but are outside this prepared fused workload.

## Every cumulative prefix

These tables include all prefixes and all paired losses. Each result includes initialization and dimension preparation once, then all fresh-frame queries through the indicated prefix.

### 1M primary

[Raw samples](m4-max-2026-11-07-context-overlap-1m.json.gz) · 20 matched blocks per wheel

| Polars | Frames | Candidate ms | PR #17 ms | Stock ms | Candidate wins vs PR #17 | Candidate wins vs stock | PR #17 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 17.542 | 18.855 | 8.565 | 20/20 | 0/20 | 0/20 |
| 1.3.0 | 2 | 18.772 | 20.070 | 15.226 | 20/20 | 0/20 | 0/20 |
| 1.3.0 | 3 | 19.752 | 20.901 | 21.640 | 20/20 | 20/20 | 16/20 |
| 1.3.0 | 4 | 20.711 | 22.013 | 28.183 | 18/20 | 20/20 | 20/20 |
| 1.3.0 | 5 | 21.836 | 23.249 | 34.398 | 17/20 | 20/20 | 20/20 |
| 1.3.0 | 6 | 22.772 | 24.218 | 40.610 | 17/20 | 20/20 | 20/20 |
| 1.3.0 | 7 | 23.852 | 25.338 | 47.067 | 18/20 | 20/20 | 20/20 |
| 1.3.0 | 8 | 25.099 | 26.359 | 53.235 | 18/20 | 20/20 | 20/20 |
| 1.3.0 | 9 | 26.123 | 27.282 | 59.284 | 19/20 | 20/20 | 20/20 |
| 1.3.0 | 10 | 27.083 | 28.268 | 65.373 | 19/20 | 20/20 | 20/20 |
| 1.3.0 | 11 | 28.055 | 29.296 | 71.478 | 19/20 | 20/20 | 20/20 |
| 1.3.0 | 12 | 29.094 | 30.238 | 77.559 | 19/20 | 20/20 | 20/20 |
| 1.3.0 | 13 | 30.071 | 31.205 | 83.859 | 18/20 | 20/20 | 20/20 |
| 1.3.0 | 14 | 31.026 | 32.134 | 89.808 | 18/20 | 20/20 | 20/20 |
| 1.3.0 | 15 | 31.836 | 33.092 | 95.943 | 18/20 | 20/20 | 20/20 |
| 1.3.0 | 16 | 32.996 | 34.167 | 102.729 | 18/20 | 20/20 | 20/20 |
| 1.44.2 | 1 | 17.821 | 19.326 | 8.473 | 20/20 | 0/20 | 0/20 |
| 1.44.2 | 2 | 19.160 | 20.687 | 15.126 | 19/20 | 0/20 | 0/20 |
| 1.44.2 | 3 | 20.107 | 21.818 | 21.778 | 19/20 | 20/20 | 8/20 |
| 1.44.2 | 4 | 21.140 | 22.930 | 27.844 | 20/20 | 20/20 | 20/20 |
| 1.44.2 | 5 | 22.228 | 23.791 | 33.967 | 20/20 | 20/20 | 20/20 |
| 1.44.2 | 6 | 23.249 | 24.828 | 39.896 | 18/20 | 20/20 | 20/20 |
| 1.44.2 | 7 | 24.279 | 25.868 | 46.057 | 18/20 | 20/20 | 20/20 |
| 1.44.2 | 8 | 25.280 | 26.888 | 52.244 | 18/20 | 20/20 | 20/20 |
| 1.44.2 | 9 | 26.309 | 27.800 | 58.529 | 18/20 | 20/20 | 20/20 |
| 1.44.2 | 10 | 27.463 | 28.755 | 64.560 | 18/20 | 20/20 | 20/20 |
| 1.44.2 | 11 | 28.591 | 29.670 | 70.522 | 18/20 | 20/20 | 20/20 |
| 1.44.2 | 12 | 29.631 | 30.614 | 76.630 | 17/20 | 20/20 | 20/20 |
| 1.44.2 | 13 | 30.652 | 31.580 | 82.768 | 16/20 | 20/20 | 20/20 |
| 1.44.2 | 14 | 31.779 | 32.453 | 88.953 | 15/20 | 20/20 | 20/20 |
| 1.44.2 | 15 | 32.644 | 33.398 | 95.209 | 16/20 | 20/20 | 20/20 |
| 1.44.2 | 16 | 33.835 | 34.691 | 101.426 | 16/20 | 20/20 | 20/20 |

### 16M primary

[Raw samples](m4-max-2026-11-07-context-overlap-16m.json.gz) · 20 matched blocks per wheel

| Polars | Frames | Candidate ms | PR #17 ms | Stock ms | Candidate wins vs PR #17 | Candidate wins vs stock | PR #17 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 39.005 | 40.211 | 143.668 | 15/20 | 20/20 | 20/20 |
| 1.3.0 | 2 | 47.738 | 48.689 | 274.851 | 13/20 | 20/20 | 20/20 |
| 1.3.0 | 3 | 54.449 | 54.772 | 407.946 | 12/20 | 20/20 | 20/20 |
| 1.3.0 | 4 | 60.717 | 61.233 | 541.015 | 15/20 | 20/20 | 20/20 |
| 1.3.0 | 5 | 66.891 | 67.208 | 673.678 | 15/20 | 20/20 | 20/20 |
| 1.3.0 | 6 | 73.749 | 73.371 | 807.590 | 12/20 | 20/20 | 20/20 |
| 1.3.0 | 7 | 81.182 | 81.679 | 950.501 | 12/20 | 20/20 | 20/20 |
| 1.3.0 | 8 | 88.924 | 88.635 | 1094.328 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 1 | 38.960 | 42.394 | 117.752 | 17/20 | 20/20 | 20/20 |
| 1.44.2 | 2 | 47.837 | 51.349 | 225.455 | 17/20 | 20/20 | 20/20 |
| 1.44.2 | 3 | 54.121 | 57.546 | 331.859 | 16/20 | 20/20 | 20/20 |
| 1.44.2 | 4 | 60.561 | 63.878 | 434.678 | 17/20 | 20/20 | 20/20 |
| 1.44.2 | 5 | 66.105 | 69.961 | 541.543 | 18/20 | 20/20 | 20/20 |
| 1.44.2 | 6 | 73.081 | 76.897 | 645.519 | 18/20 | 20/20 | 20/20 |
| 1.44.2 | 7 | 81.130 | 84.410 | 755.768 | 14/20 | 20/20 | 20/20 |
| 1.44.2 | 8 | 88.727 | 91.647 | 867.339 | 14/20 | 20/20 | 20/20 |

### 1M confirmation

[Raw samples](m4-max-2026-11-07-context-overlap-1m-confirmation.json.gz) · 10 matched blocks per wheel

| Polars | Frames | Candidate ms | PR #17 ms | Stock ms | Candidate wins vs PR #17 | Candidate wins vs stock | PR #17 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 18.187 | 19.763 | 8.589 | 10/10 | 0/10 | 0/10 |
| 1.3.0 | 2 | 19.335 | 20.806 | 15.864 | 10/10 | 0/10 | 0/10 |
| 1.3.0 | 3 | 20.438 | 21.916 | 22.319 | 10/10 | 9/10 | 4/10 |
| 1.3.0 | 4 | 21.366 | 22.951 | 28.541 | 10/10 | 10/10 | 10/10 |
| 1.3.0 | 5 | 22.406 | 23.720 | 34.951 | 10/10 | 10/10 | 10/10 |
| 1.3.0 | 6 | 23.366 | 24.653 | 41.150 | 10/10 | 10/10 | 10/10 |
| 1.3.0 | 7 | 24.451 | 25.769 | 47.295 | 10/10 | 10/10 | 10/10 |
| 1.3.0 | 8 | 25.453 | 26.792 | 53.456 | 10/10 | 10/10 | 10/10 |
| 1.3.0 | 9 | 26.497 | 28.069 | 59.828 | 10/10 | 10/10 | 10/10 |
| 1.3.0 | 10 | 27.436 | 29.255 | 66.225 | 10/10 | 10/10 | 10/10 |
| 1.3.0 | 11 | 28.510 | 30.098 | 72.351 | 10/10 | 10/10 | 10/10 |
| 1.3.0 | 12 | 29.584 | 30.919 | 78.889 | 10/10 | 10/10 | 10/10 |
| 1.3.0 | 13 | 30.790 | 31.982 | 85.116 | 10/10 | 10/10 | 10/10 |
| 1.3.0 | 14 | 31.815 | 33.059 | 91.030 | 10/10 | 10/10 | 10/10 |
| 1.3.0 | 15 | 32.725 | 34.153 | 97.141 | 10/10 | 10/10 | 10/10 |
| 1.3.0 | 16 | 33.660 | 35.472 | 103.619 | 10/10 | 10/10 | 10/10 |
| 1.44.2 | 1 | 18.419 | 19.895 | 8.708 | 9/10 | 0/10 | 0/10 |
| 1.44.2 | 2 | 19.682 | 21.094 | 15.653 | 9/10 | 0/10 | 0/10 |
| 1.44.2 | 3 | 20.727 | 22.008 | 22.141 | 9/10 | 8/10 | 2/10 |
| 1.44.2 | 4 | 21.783 | 23.148 | 28.043 | 9/10 | 10/10 | 10/10 |
| 1.44.2 | 5 | 22.846 | 24.143 | 34.337 | 9/10 | 10/10 | 10/10 |
| 1.44.2 | 6 | 24.054 | 25.045 | 40.336 | 9/10 | 10/10 | 10/10 |
| 1.44.2 | 7 | 24.882 | 25.912 | 46.426 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 8 | 25.655 | 26.748 | 52.318 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 9 | 26.747 | 27.680 | 58.345 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 10 | 27.907 | 28.602 | 64.580 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 11 | 29.081 | 29.527 | 70.721 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 12 | 30.165 | 30.390 | 76.647 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 13 | 31.174 | 31.545 | 82.666 | 7/10 | 10/10 | 10/10 |
| 1.44.2 | 14 | 32.015 | 32.465 | 88.532 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 15 | 32.854 | 33.423 | 94.483 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 16 | 34.016 | 34.469 | 100.946 | 8/10 | 10/10 | 10/10 |

### 16M confirmation

[Raw samples](m4-max-2026-11-07-context-overlap-16m-confirmation.json.gz) · 10 matched blocks per wheel

| Polars | Frames | Candidate ms | PR #17 ms | Stock ms | Candidate wins vs PR #17 | Candidate wins vs stock | PR #17 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 39.483 | 40.966 | 145.425 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 2 | 48.148 | 49.684 | 281.678 | 7/10 | 10/10 | 10/10 |
| 1.3.0 | 3 | 54.414 | 55.803 | 411.844 | 7/10 | 10/10 | 10/10 |
| 1.3.0 | 4 | 60.514 | 61.511 | 544.963 | 7/10 | 10/10 | 10/10 |
| 1.3.0 | 5 | 66.636 | 67.713 | 676.346 | 8/10 | 10/10 | 10/10 |
| 1.3.0 | 6 | 73.605 | 75.306 | 810.443 | 8/10 | 10/10 | 10/10 |
| 1.3.0 | 7 | 81.079 | 83.518 | 956.230 | 8/10 | 10/10 | 10/10 |
| 1.3.0 | 8 | 88.527 | 91.134 | 1101.784 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 1 | 40.523 | 42.730 | 117.775 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 2 | 49.685 | 51.289 | 224.898 | 9/10 | 10/10 | 10/10 |
| 1.44.2 | 3 | 55.604 | 57.699 | 330.394 | 9/10 | 10/10 | 10/10 |
| 1.44.2 | 4 | 61.913 | 64.085 | 436.542 | 9/10 | 10/10 | 10/10 |
| 1.44.2 | 5 | 67.805 | 70.199 | 541.119 | 9/10 | 10/10 | 10/10 |
| 1.44.2 | 6 | 74.416 | 76.906 | 647.910 | 7/10 | 10/10 | 10/10 |
| 1.44.2 | 7 | 81.665 | 84.775 | 758.127 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 8 | 89.757 | 92.452 | 872.925 | 8/10 | 10/10 | 10/10 |
