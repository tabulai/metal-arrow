# Explicit companion bootstrap against PR #21

**The companion bootstrap fails qualification: only two of six required comparisons improve. Production remains unchanged at PR #21.**

In this round, the unchanged PR #21 baseline reaches sustained ≥90% wins over stock at three 1M frames in all four version/schedule cells. The prototype reaches that threshold at 3, 4, 4 and 4 frames, respectively. This is not a newly implemented three-frame speedup: earlier rounds needed four frames in some baseline cells, so stability across rounds is not established.

The prototype overlaps device initialization with loading the main library, but its extra companion load costs approximately 1.4–1.6 ms. Removing C++/weak-binding dependencies did not remove that cost. The final experiment improves only one of four 1M first-result medians and one of two 1M context medians. It remains an explicit benchmark option, not an installed production startup path.

At 16M, both native arms beat stock from the first frame in every matched block. The prototype improves just one of four first-result medians against PR #21; no cell establishes sustained ≥90% wins against PR #21. Later-prefix outcomes are mixed and are all reported below.

The measured implementation is pinned at [0389aca](https://github.com/tabulai/metal-arrow/commit/0389aca841d6fb82c6edec17741d1e3abc6e7751). All 4,320 end-to-end outputs, 96 formal profiling outputs and 168 exploratory screening outputs pass independent audits.

## Predeclared qualification result

All six comparisons had to improve using full-precision medians. Display rounding does not decide the outcome. Qualification would not automatically promote this benchmark-only implementation. [Policy](m4-max-2026-11-07-context-bootstrap-qualification-policy.json) · [Exact evaluation](m4-max-2026-11-07-context-bootstrap-qualification-result.json)

| Cell | Metric | PR #21 ms | Prototype ms | Required improvement |
| --- | --- | ---: | ---: | --- |
| 1m/1.3.0 | first_result_ms | 17.418208 | 17.528479 | Fail |
| 1m/1.44.2 | first_result_ms | 17.477291 | 17.561354 | Fail |
| 1m-confirmation/1.3.0 | first_result_ms | 17.742104 | 17.653438 | Pass |
| 1m-confirmation/1.44.2 | first_result_ms | 17.676646 | 17.836584 | Fail |
| 1M/1.3.0 | context_ms | 8.107500 | 8.270416 | Fail |
| 1M/1.44.2 | context_ms | 8.245041 | 8.199667 | Pass |

## Three-frame reliability and break-even

A threshold must hold at that prefix and every later measured prefix. A dash means no sustained threshold was established. The 90% criterion is a prespecified empirical win rate, not a statistical confidence bound.

| 1M schedule | Polars | PR #21 frame-three wins vs stock | Prototype frame-three wins vs stock | PR #21 ≥90% threshold | Prototype ≥90% threshold |
| --- | --- | ---: | ---: | ---: | ---: |
| Primary | 1.3.0 | 19/20 | 19/20 | 3 | 3 |
| Primary | 1.44.2 | 18/20 | 15/20 | 3 | 4 |
| Confirmation | 1.3.0 | 10/10 | 8/10 | 3 | 4 |
| Confirmation | 1.44.2 | 9/10 | 7/10 | 3 | 4 |

| Facts | Schedule | Polars | Prototype vs stock median | Prototype vs stock ≥90% | Prototype vs PR #21 median | Prototype vs PR #21 ≥90% | PR #21 vs stock median / ≥90% |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1M | Primary | 1.3.0 | 3 | 3 | — | — | 3 / 3 |
| 1M | Primary | 1.44.2 | 3 | 4 | — | — | 3 / 3 |
| 16M | Primary | 1.3.0 | 1 | 1 | — | — | 1 / 1 |
| 16M | Primary | 1.44.2 | 1 | 1 | 4 | — | 1 / 1 |
| 1M | Confirmation | 1.3.0 | 3 | 4 | 1 | — | 3 / 3 |
| 1M | Confirmation | 1.44.2 | 3 | 4 | 15 | — | 3 / 3 |
| 16M | Confirmation | 1.3.0 | 1 | 1 | 6 | — | 1 / 1 |
| 16M | Confirmation | 1.44.2 | 1 | 1 | — | — | 1 / 1 |

## First result and crossover region

Cumulative medians are milliseconds from before wrapper/adapter import, including all startup and preparation. Paired wins compare matched blocks.

| Facts | Schedule | Polars | Frames | Prototype | PR #21 | Stock | Wins vs PR #21 | Wins vs stock |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | Primary | 1.3.0 | 1 | 17.528 | 17.418 | 8.295 | 8/20 | 0/20 |
| 1M | Primary | 1.3.0 | 3 | 19.673 | 19.672 | 21.159 | 10/20 | 19/20 |
| 1M | Primary | 1.3.0 | 4 | 20.555 | 20.531 | 27.269 | 12/20 | 20/20 |
| 1M | Primary | 1.3.0 | 16 | 32.317 | 32.312 | 99.041 | 10/20 | 20/20 |
| 1M | Primary | 1.44.2 | 1 | 17.561 | 17.477 | 8.036 | 7/20 | 0/20 |
| 1M | Primary | 1.44.2 | 3 | 20.020 | 19.627 | 20.233 | 7/20 | 15/20 |
| 1M | Primary | 1.44.2 | 4 | 21.133 | 20.501 | 25.950 | 6/20 | 20/20 |
| 1M | Primary | 1.44.2 | 16 | 32.539 | 32.260 | 96.218 | 5/20 | 20/20 |
| 16M | Primary | 1.3.0 | 1 | 37.806 | 38.121 | 141.985 | 11/20 | 20/20 |
| 16M | Primary | 1.3.0 | 8 | 84.448 | 83.724 | 1080.267 | 10/20 | 20/20 |
| 16M | Primary | 1.44.2 | 1 | 38.100 | 37.768 | 113.373 | 9/20 | 20/20 |
| 16M | Primary | 1.44.2 | 8 | 84.621 | 84.886 | 858.355 | 13/20 | 20/20 |
| 1M | Confirmation | 1.3.0 | 1 | 17.653 | 17.742 | 8.285 | 4/10 | 0/10 |
| 1M | Confirmation | 1.3.0 | 3 | 19.402 | 19.616 | 20.640 | 6/10 | 8/10 |
| 1M | Confirmation | 1.3.0 | 4 | 20.257 | 20.552 | 27.068 | 6/10 | 10/10 |
| 1M | Confirmation | 1.3.0 | 16 | 31.750 | 32.423 | 100.319 | 8/10 | 10/10 |
| 1M | Confirmation | 1.44.2 | 1 | 17.837 | 17.677 | 8.232 | 4/10 | 0/10 |
| 1M | Confirmation | 1.44.2 | 3 | 20.151 | 19.663 | 20.415 | 3/10 | 7/10 |
| 1M | Confirmation | 1.44.2 | 4 | 21.152 | 20.752 | 26.404 | 2/10 | 10/10 |
| 1M | Confirmation | 1.44.2 | 16 | 32.033 | 32.056 | 96.486 | 5/10 | 10/10 |
| 16M | Confirmation | 1.3.0 | 1 | 38.388 | 37.895 | 143.643 | 5/10 | 10/10 |
| 16M | Confirmation | 1.3.0 | 8 | 84.740 | 85.781 | 1091.334 | 5/10 | 10/10 |
| 16M | Confirmation | 1.44.2 | 1 | 38.433 | 37.685 | 113.811 | 5/10 | 10/10 |
| 16M | Confirmation | 1.44.2 | 8 | 85.188 | 83.702 | 855.682 | 3/10 | 10/10 |

## Startup, preparation and later queries

Each later-query entry is the median within each process after its first query, then the median across blocks. Stage medians do not add to a cumulative median. The shared query kernel is unchanged; these measurements do not establish a general throughput gain.

| Facts | Schedule | Polars | Prototype startup | PR #21 startup | Prototype prepare | PR #21 prepare | Prototype later query | PR #21 later query | Stock later query |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | Primary | 1.3.0 | 9.829 | 9.722 | 5.463 | 5.422 | 0.984 | 1.012 | 6.005 |
| 1M | Primary | 1.44.2 | 9.732 | 9.552 | 5.319 | 5.481 | 1.024 | 0.970 | 5.844 |
| 16M | Primary | 1.3.0 | 10.257 | 10.001 | 8.102 | 8.029 | 6.548 | 6.555 | 132.471 |
| 16M | Primary | 1.44.2 | 10.041 | 9.907 | 8.037 | 7.951 | 6.569 | 6.432 | 105.926 |
| 1M | Confirmation | 1.3.0 | 10.196 | 10.028 | 5.346 | 5.527 | 0.878 | 0.996 | 6.076 |
| 1M | Confirmation | 1.44.2 | 10.091 | 9.886 | 5.295 | 5.489 | 0.883 | 1.016 | 5.854 |
| 16M | Confirmation | 1.3.0 | 10.349 | 10.217 | 8.193 | 8.265 | 6.281 | 6.358 | 134.470 |
| 16M | Confirmation | 1.44.2 | 10.201 | 10.017 | 8.222 | 8.137 | 6.449 | 6.304 | 105.496 |

## Formal phase and overlap diagnostics

Each cell has three fresh processes. Main-library/FFI loading, companion loading and the ordinary probe are inside context time. Cold wall includes every setup gap; phase sums exclude them. End-to-end schedules above determine performance. [Phase samples](m4-max-2026-11-07-context-bootstrap-profile.json.gz)

| Facts | Polars | Build | Import | Main FFI load | Context | Ordinary allocation probe | Cold phase sum | Gaps | Cold wall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | PR #21 | 1.026 | 1.674 | 8.107 | 6.422 | 17.019 | 1.207 | 18.221 |
| 1M | 1.3.0 | Prototype | 2.193 | 1.798 | 8.270 | 0.200 | 17.974 | 0.101 | 18.088 |
| 1M | 1.44.2 | PR #21 | 1.018 | 1.647 | 8.245 | 6.572 | 16.958 | 0.094 | 17.052 |
| 1M | 1.44.2 | Prototype | 1.086 | 1.806 | 8.200 | 0.189 | 17.519 | 0.089 | 17.612 |
| 16M | 1.3.0 | PR #21 | 1.231 | 1.728 | 8.263 | 6.505 | 33.892 | 1.338 | 35.230 |
| 16M | 1.3.0 | Prototype | 2.608 | 1.863 | 8.522 | 0.203 | 37.539 | 0.111 | 37.650 |
| 16M | 1.44.2 | PR #21 | 1.188 | 1.688 | 8.598 | 6.859 | 38.512 | 0.105 | 38.628 |
| 16M | 1.44.2 | Prototype | 1.373 | 1.845 | 8.353 | 0.209 | 33.506 | 0.097 | 33.603 |

Old-Polars profiler gaps shift from 1.207–1.338 ms in PR #21 to 0.101–0.111 ms in the prototype, while the adapter-import interval grows. Entering the scoped wrapper changes where existing setup work is charged. These are diagnostic boundary differences; phase-sum differences must not be presented as end-to-end savings. Full cold wall and the independent end-to-end worker keep that work included.

| Facts | Polars | Companion load | Begin | Main load | Wait | Policy check | Ordinary constructor/probe | Release | Whole context |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | 1.469 | 0.019 | 1.800 | 4.732 | 0.007 | 0.224 | 0.001 | 8.270 |
| 1M | 1.44.2 | 1.420 | 0.021 | 1.808 | 4.691 | 0.007 | 0.213 | 0.001 | 8.200 |
| 16M | 1.3.0 | 1.558 | 0.020 | 1.865 | 4.841 | 0.009 | 0.231 | 0.001 | 8.522 |
| 16M | 1.44.2 | 1.515 | 0.020 | 1.847 | 4.742 | 0.007 | 0.231 | 0.001 | 8.353 |

The native trace uses the same instrumented PR #21 main core in both arms, plus a separately instrumented companion only in the prototype. Overlapping spans cannot be added. [Native spans and embedded instrumentation](m4-max-2026-11-07-context-bootstrap-native-profile.json.gz)

| Facts | Polars | PR #21 core device | Prototype core device | Companion worker | Companion enumeration | Companion join | Enumeration/main-load overlap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 1.3.0 | 6.621 | 0.129 | 6.606 | 6.556 | 0.010 | 1.866 |
| 1M | 1.44.2 | 6.445 | 0.118 | 6.448 | 6.394 | 0.009 | 1.828 |
| 16M | 1.3.0 | 6.597 | 0.125 | 6.825 | 6.771 | 0.009 | 1.929 |
| 16M | 1.44.2 | 6.499 | 0.140 | 6.599 | 6.538 | 0.010 | 1.760 |

All 12 prototype traces show companion enumeration overlapping main-library loading. Its five prerequisite workers join before the companion worker returns; explicit wait, ordinary core probe and final release all finish inside the Python context interval. Release includes a second already-joined wait. Both arms retain their ordinary five core prerequisite workers and joined resource initialization before first dispatch. Every normal candidate sample also records successful ownership, matching requested worker policy and release.

The apparent core-device reduction to about 0.12–0.14 ms is relocated work: the companion still performs about 6.4–6.8 ms of device initialization inside the same context, and its own load is additional. It is not a six-millisecond end-to-end saving. The successful overlap proves the mechanism, while the whole-context and first-result data reject the proposed gain.

## Prototype scope and mechanism

The measured commit is `0389aca841d6fb82c6edec17741d1e3abc6e7751`. This is an explicit **benchmark-only prototype**. Production Python, native source, build configuration and defaults remain byte-for-byte PR #21 (`5e4917eb7feb2282fb8a485a7a957785a0ed0861`). Retained core and wheel artifacts are reused unmodified; no new wheel or packaged-helper feature is built. Qualification does not automatically promote a new production startup path; that would require a separate integration and validation.

A scoped benchmark wrapper installs the prototype constructor after the cold timer starts and before adapter import. During context initialization it loads a small companion library, starts an owned native worker, loads the unchanged main core while that worker runs, waits, then invokes the original constructor with the loaded library. The companion enumerates public Metal devices and performs the same five Foundation prerequisites already used by PR #21. It retains the selected device through the ordinary core allocation probe and retained-context creation. Release joins if needed and finishes before context returns. The original constructor is restored before the startup/context end timestamp. The ordinary query, input snapshot, prepared dimension and pipeline code are unchanged.

The worker requests the caller's requested QoS class and relative offset. Diagnostic receipts check that the worker's requested values match; this is not a claim about the OS's effective scheduling priority. Apple documents these semantics in the [public pthread QoS header](https://github.com/apple-oss-distributions/libpthread/blob/main/include/pthread/qos.h). The public Metal enumeration and ordinary core probe remain authoritative; the helper's device is not passed into a replacement query implementation.

The final companion uses Objective-C/C, pthreads and explicit allocation/ownership, with a versioned out-token ABI. Native begin writes ownership into a preallocated token slot so Python interruption at ctypes return cannot lose that token. Wait is repeatable; release joins before releasing retained state. Native lifecycle checks cover partial thread creation, failure and exception cleanup, repeated wait, caller policy, concurrent independent tokens and fork guards. Python checks cover scope restoration, constructor bypasses, cleanup interruption and forked-process behavior. Failed helper work or a CPU result invalidates this explicitly selected Metal experiment; it cannot be counted as a successful fast-path sample.

## Screening and rejected hypothesis

The first six-block screen used an Objective-C++ companion and compared exact PR #21, sequential `helper begin → wait → main load`, and overlapped `helper begin → main load → wait`. The main core/archive were identical in all arms, and the complete Python control sources were retained. Overlap consistently recovered time versus sequential orchestration, but loading the extra companion itself cost roughly 1.4–1.5 ms and removed the overall context benefit versus PR #21.

The final screen tested a lean Objective-C/C companion with no direct libc++ dependency, weak imports or Mach-O `BINDS_TO_WEAK` flag. Four arms compared PR #21, the unchanged earlier C++ overlap control, C sequential and C overlap. C-helper loading still took roughly 1.4–1.5 ms; the weak-binding hypothesis did not explain away the extra-library cost. C overlap lost paired whole-context medians against PR #21 on both wheels, despite winning every context pair against C sequential. The lean C implementation was frozen for the requested held-out qualification, without further exploratory tuning.

The screens use previously exercised later-fact seed `20261210`, two 1M frames per process, and order seeds `20261217` and `20261218`. Their 72 and 96 ordered outputs all pass independent oracle, source, binary, archive, scheduling and lifetime/timing audits. Each arm receives the same fresh-process context preflight. The earlier C++ helper and both original Python control packages remain captured in raw provenance. The first screen's exact harness source text was preserved against its recorded hashes before diagnostic-harness evolution; the second raw archive embeds its full harness source.

## Predeclared prototype qualification

Before formal measurements, the numerical rule was fixed: all four 1M first-result medians (both wheels in primary and confirmation schedules) and both 1M formal context medians must improve over PR #21. Clarifying the experiment as benchmark-only did not change those six comparisons. A reliable three-frame claim separately requires sustained paired wins against stock of at least 90% from frame three in all four 1M cells. Every 16M result and cumulative prefix remains visible, regardless of the outcome. Comparisons use full precision before display rounding.

## Measured environment

| Component | Configuration |
| --- | --- |
| Host | Apple M4 Max, 128 GiB |
| OS / architecture | macOS 26.6.2 / arm64 |
| Python | 3.13.3 |
| Polars | 1.3.0 and 1.44.2, UInt32 indexes, 16 threads |
| PyArrow / NumPy | 20.0.0 / 2.5.2 |
| Compiler / deployment target | Apple clang 21.0.0 / macOS 15.0 |
| Main core | Same exact PR #21 Release library path in both arms |
| Companion | Separate benchmark-only C library; diagnostic build separate |
| Cache state | Fresh process per sample, symmetric preflight, persistent OS/driver caches |

## Held-out workloads and timing

The frozen first fact frame is unchanged. New primary and confirmation banks use independently reserved later-fact seeds `20261220` and `20261221`; every later frame differs from PR #21's data and the other new schedule. Independent NumPy oracle banks were produced from exact PR #21, cross-checked on both wheels, and frozen with complete source/generator hashes before formal timing. Each formal harness recomputes its oracle; the audit compares all results with the pre-timing banks.

| Schedule | Facts per frame | Frames | Blocks per wheel | Order seed | Later-fact seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primary | 1,048,576 | 16 | 20 | 20261222 | 20261220 |
| Primary | 16,777,216 | 8 | 20 | 20261223 | 20261220 |
| Confirmation | 1,048,576 | 16 | 10 | 20261224 | 20261221 |
| Confirmation | 16,777,216 | 8 | 10 | 20261225 | 20261221 |

Every frame runs `amount > 0`, a left join, and grouped row count, non-null count and Int64 sum, preserving the null-region group. Stock collects one optimized lazy query per frame. Both native arms prepare the same dimension once and snapshot each ordinary mutable fact key and amount. Facts have four independent chunks, distinct data and disjoint mutable buffers, and original frames stay live throughout the sequence.

Each randomized block runs stock, exact PR #21 and the explicit prototype in sequential fresh processes. The cumulative clock starts before wrapper import/installation and adapter import. It includes companion and core loading, bindings, begin/wait/policy/release, every prerequisite and join, the ordinary allocation probe, constructor restoration, dimension preparation, pipeline/archive loading, fact imports, GPU submit/wait, exports and ordered results. Interpreter startup, common NumPy/PyArrow/Polars imports, fixture generation, validation and final dimension disposal are outside consistently. Bytecode is precompiled for both native adapters and the explicitly selected benchmark wrapper. Every candidate sample proves exactly one successful bootstrap, matching requested worker policy and completed release within its startup interval.

Eight symmetric preflights cover both wheels and both normal/diagnostic core variants, with the companion selected only for the prototype. They exclude first-ever OS signature validation symmetrically. This is fresh-process timing with persistent OS/driver caches, not reboot-cold measurement. Whole-run guards retain unchanged commits, source, main/companion binaries, archives and build receipts.

The two profiling schedules each use three blocks, two frames, both sizes/wheels, order seed `20261226` and fact seed `20261220`. Uninstrumented end-to-end runs determine performance. The phase profile records complete cold wall as well as phase sums and hook-setup gaps. On old Polars, entering the wrapper moves familiar setup work from the profiler gap into the adapter-import interval; a phase-sum difference is therefore not a cold-wall saving. The native profile uses one identical instrumented PR #21 core for both arms and a separately instrumented companion only for the prototype. All timestamps share Python's `mach_absolute_time()` clock. Helper enumeration/main-load overlap, prerequisite joins, ordinary probe, final release and first dispatch are checked as absolute intervals. Overlapping spans are never added as independent savings.

Median crossover is the first prefix with a lower cumulative median at that prefix and every later one. The ≥90% threshold uses the same sustained rule on matched-block wins. Difference of medians and paired-win counts are different statistics and can favor different arms. Stage medians do not add to a cumulative median.

## Shared main-core and archive provenance

Freshly rebuilding exact PR #21 reproduced the main library byte for byte: `65fe95001fdb95e4f546f82e53653bde57e3a8e401ae442acbb80a74d0fcf3ba`. This same path is used for both measured normal arms; it is not a newly optimized candidate core. The fresh build's archive had the same 16,587,888-byte length but differed in 110 bytes: generated SHA-256 `4840f7fd587f58084bda1feeeecd1bff9478a3add6902861c64bdea294ffd313`. It was preserved before explicitly copying the already pinned archive, SHA-256 `0d4fb791a0e8a8d83ae6ed063bb17a3c3a33c80a4c9c597ba8f4eeb136304d96`, beside the shared main library. No claim of archive reproducibility or functional equivalence of the differing output is needed. The build receipt records both hashes and the selected source. The fresh shared core-trace build naturally emitted the pinned archive; it required no substitution.

The final ordinary/diagnostic companions are separately fingerprinted, including their versioned ABI, source commit, compiler, link command, exports, dependencies and trace clock. Their sources are in the prototype's `bench/polars_relational/bootstrap_native`; no companion is added to the installed adapter package. Archive and companion loading are timed. Offline compilation is outside the query clock.

## Reproduce the explicit prototype

Use the [pinned wheels](m4-max-2026-11-06-stock.md#reproduce) and the recorded host configuration. The commands below explicitly select the measured prototype; ordinary imports never activate it. Both native arms use the same freshly built PR #21 core. Exact artifact reproduction also requires the retained pinned archive from the measured host; it is not embedded as a 16.6 MB binary in this report. If that retained artifact is unavailable, a fresh common archive can support a new comparison, but its identity must be reported instead of claiming these exact archived measurements.

```sh
bootstrap_repo_root="$(pwd)"
bootstrap_reference="$bootstrap_repo_root/.build/star-pr21"
bootstrap_prototype="$bootstrap_repo_root/.build/star-bootstrap-prototype"
bootstrap_core="$bootstrap_repo_root/.build/star-pr21-metal"
bootstrap_helper="$bootstrap_repo_root/.build/star-bootstrap-helper"
bootstrap_python_min="$bootstrap_repo_root/.build/star-pl130/bin/python"
bootstrap_python_current="$bootstrap_repo_root/.build/star-pl1442/bin/python"
bootstrap_pinned_archive="$bootstrap_repo_root/.build/cb-ref-metal/metal_arrow_pipelines.metalarc"
git -C "$bootstrap_repo_root" worktree add --detach "$bootstrap_reference" 5e4917eb7feb2282fb8a485a7a957785a0ed0861
git -C "$bootstrap_repo_root" worktree add --detach "$bootstrap_prototype" 0389aca841d6fb82c6edec17741d1e3abc6e7751
cmake -S "$bootstrap_reference" -B "$bootstrap_core" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake --build "$bootstrap_core" --target macore -j 8
"$bootstrap_python_current" "$bootstrap_prototype/bench/polars_relational/bootstrap_native/build.py" --output "$bootstrap_helper" --check
# Preserve generated output before choosing the measured common archive.
"$bootstrap_python_current" - "$bootstrap_core" "$bootstrap_pinned_archive" "$bootstrap_reference" <<'ARCHIVE'
from pathlib import Path
import hashlib, json, shutil, sys
build, pinned, source = map(Path, sys.argv[1:])
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
archive = build / "metal_arrow_pipelines.metalarc"
generated = sha(archive)
assert sha(pinned) == "0d4fb791a0e8a8d83ae6ed063bb17a3c3a33c80a4c9c597ba8f4eeb136304d96"
if generated != sha(pinned):
    shutil.copyfile(archive, build / "generated-original.metalarc")
    shutil.copyfile(pinned, archive)
receipt = {"git_head": "5e4917eb7feb2282fb8a485a7a957785a0ed0861", "source_tree": str(source),
    "library_sha256": sha(build / "libmetalarrow.dylib"),
    "pipeline_archive": {"file": archive.name, "size_bytes": archive.stat().st_size, "sha256": sha(archive)},
    "pipeline_archive_selection": {"fresh_output_sha256": generated, "selected_sha256": sha(archive),
                                    "selected_from": str(pinned)}}
(build / "build-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
ARCHIVE
# Symmetric preflights; each starts in a fresh process with common imports.
"$bootstrap_python_current" - "$bootstrap_python_min" "$bootstrap_python_current" \
  "$bootstrap_reference" "$bootstrap_prototype" "$bootstrap_core" "$bootstrap_helper" <<'PREFLIGHT'
import os, subprocess, sys
old, new, reference, prototype, core, helper = sys.argv[1:]
env = {key: value for key, value in os.environ.items() if not key.startswith(("POLARS_", "MA_", "CB_"))}
env.update(POLARS_MAX_THREADS="16", PYTHONNOUSERSITE="1")
env.pop("PYTHONPATH", None)
code = """import numpy, pyarrow, polars, sys
from metal_arrow._context import get_context
if sys.argv[1] == 'none':
    assert get_context().metal
else:
    from bench.polars_relational.bootstrap import bootstrap_context
    from bench.polars_relational.prepared_dimension import check_bootstrap_receipt
    with bootstrap_context(sys.argv[1]) as receipt:
        assert get_context().metal
    check_bootstrap_receipt(receipt)
"""
for python in (old, new):
    for tree, companion in ((reference, "none"), (prototype, helper + "/libmetalarrow_bootstrap.dylib")):
        subprocess.run([python, "-B", "-c", code, companion], cwd=prototype,
            env={**env, "PYTHONPATH": tree + "/python", "MA_LIBRARY": core + "/libmetalarrow.dylib"},
            check=True, timeout=30)
PREFLIGHT
run_bootstrap() (
  cd "$bootstrap_prototype" || exit
  "$bootstrap_python_current" -B -m bench.polars_relational.prepared_dimension \
    --python "$bootstrap_python_min" --python "$bootstrap_python_current" \
    --library "$bootstrap_core/libmetalarrow.dylib" \
    --reference-tree "$bootstrap_reference" --reference-library "$bootstrap_core/libmetalarrow.dylib" \
    --bootstrap-library "$bootstrap_helper/libmetalarrow_bootstrap.dylib" \
    --threads 16 --host 'Apple M4 Max, 128 GiB' --fact-import direct --reference-label pr21 "$@"
)
run_bootstrap --size 1M --batches 16 --blocks 20 --seed 20261222 --fact-seed 20261220 --out "$bootstrap_repo_root/.build/bootstrap-1m.json.gz"
run_bootstrap --size 16M --batches 8 --blocks 20 --seed 20261223 --fact-seed 20261220 --out "$bootstrap_repo_root/.build/bootstrap-16m.json.gz"
run_bootstrap --size 1M --batches 16 --blocks 10 --seed 20261224 --fact-seed 20261221 --out "$bootstrap_repo_root/.build/bootstrap-1m-confirmation.json.gz"
run_bootstrap --size 16M --batches 8 --blocks 10 --seed 20261225 --fact-seed 20261221 --out "$bootstrap_repo_root/.build/bootstrap-16m-confirmation.json.gz"
(
  cd "$bootstrap_prototype" || exit
  "$bootstrap_python_current" -B -m bench.polars_relational.startup_profile \
    --python "$bootstrap_python_min" --python "$bootstrap_python_current" \
    --build pr21 "$bootstrap_reference" "$bootstrap_core/libmetalarrow.dylib" \
    --build direct_snapshot "$bootstrap_prototype" "$bootstrap_core/libmetalarrow.dylib" \
    --bootstrap-library direct_snapshot "$bootstrap_helper/libmetalarrow_bootstrap.dylib" \
    --blocks 3 --batches 2 --threads 16 --seed 20261226 --fact-seed 20261220 \
    --out "$bootstrap_repo_root/.build/bootstrap-profile.json.gz"
)
```

The diagnostic helper can be rebuilt with `build.py --trace`; its receipt preserves the source, flags and clock. The published native profile also embeds the exact shared-core instrumentation header and patch. Instrumented results are diagnostics, not substitutes for the end-to-end schedules above. This qualification is specific to the recorded host, driver and cache state.

## Complete screening comparisons

Each row reports the median of six matched differences (reference minus arm), not the difference of displayed medians. Positive savings favor the arm. All controls are included.

| Screen | Polars | Arm | Context median | Companion load | Paired context saving vs PR #21 | Context wins | Paired cold-wall saving vs PR #21 | Cold-wall wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.3.0 | bootstrap_sequential | 9.913 | 1.427 | -1.743 | 0/6 | -1.999 | 1/6 |
| 1 | 1.3.0 | bootstrap_overlap | 8.287 | 1.471 | -0.125 | 2/6 | +0.210 | 4/6 |
| 1 | 1.44.2 | bootstrap_sequential | 9.743 | 1.478 | -1.412 | 1/6 | -1.160 | 2/6 |
| 1 | 1.44.2 | bootstrap_overlap | 8.307 | 1.507 | -0.059 | 3/6 | -0.293 | 2/6 |
| 2 | 1.3.0 | cpp_overlap | 8.160 | 1.452 | -0.039 | 3/6 | +0.235 | 4/6 |
| 2 | 1.3.0 | c_sequential | 9.768 | 1.456 | -1.668 | 0/6 | -1.797 | 0/6 |
| 2 | 1.3.0 | c_overlap | 8.141 | 1.412 | -0.087 | 2/6 | -0.115 | 2/6 |
| 2 | 1.44.2 | cpp_overlap | 8.127 | 1.446 | +0.041 | 4/6 | +0.160 | 4/6 |
| 2 | 1.44.2 | c_sequential | 9.849 | 1.449 | -1.635 | 0/6 | -1.687 | 0/6 |
| 2 | 1.44.2 | c_overlap | 8.257 | 1.425 | -0.086 | 2/6 | -0.118 | 3/6 |

C-overlap improves matched context time against C-sequential by 1.572 ms on Polars 1.3.0 and 1.550 ms on 1.44.2, winning 6/6 pairs on each. Yet it loses the paired median against PR #21 on each version and wins only 2/6 context pairs. The C-only helper still costs 1.412–1.456 ms to load across its controls. This rejects the proposed explanation that eliminating C++ weak-binding dependencies would remove the companion-load bottleneck; it does not claim that all library loads have a universal fixed cost.

The final versioned, interruption-safe scoped wrapper differs from the exploratory copied Python packages and unversioned helper. Those source sets and identities are retained separately. Formal results measure the final implementation directly; no screen timing is substituted for them.

[First screen: full raw samples, helper receipt/source and both Python control trees](m4-max-2026-11-07-context-bootstrap-bootstrap-screen.json.gz) · [First-screen exact harness snapshot](m4-max-2026-11-07-context-bootstrap-bootstrap-screen-harness.json) · [Second screen: full raw samples, both helper receipts/sources and exact harness](m4-max-2026-11-07-context-bootstrap-bootstrap-c-screen.json.gz)

## Provenance and verification

The measured prototype is `0389aca841d6fb82c6edec17741d1e3abc6e7751`; exact PR #21 is `5e4917eb7feb2282fb8a485a7a957785a0ed0861`. Raw data retain source, core/companion, archive and wheel fingerprints. The reference is PR #21’s retained production implementation, not its rejected QoS experiment. Before/after guards confirm all 116 pinned identities stayed unchanged through the formal run.

Independent audits pass for **4,320 complete ordered results across 360 benchmark processes**, plus **96 profiling outputs across 48 processes** and **168 screening outputs**. Audits reconstruct schedules, every cumulative prefix and paired win vector, oracle rows including the null-region group, copy receipts, dispatches, helper ownership and absolute timing boundaries. There was no separate OS sampling run in this round; raw native trace spans and their instrumentation are the direct mechanism evidence.

The four pre-timing oracle banks preserve complete producer source, hashes, wheel cross-checks, timestamps and expected rows. The first frame matches PR #21; every later frame differs from its earlier bank and the other new schedule.

| Bank | SHA-256 |
| --- | --- |
| [1m](m4-max-2026-11-07-context-bootstrap-oracle-1m.json.gz) | `495a318f5cad006adf42e3fd52d0086a7d8b82d47fdf51b32ee963ba337f10b6` |
| [16m](m4-max-2026-11-07-context-bootstrap-oracle-16m.json.gz) | `e91a93b5473506b3493ce0a2c5510349d8c28a502abc6f24a367ae9fd33caa6f` |
| [1m-confirmation](m4-max-2026-11-07-context-bootstrap-oracle-1m-confirmation.json.gz) | `8fc77054a4d9e9b7f21cc2307cfd65f335d0407fa40fb80c421c2ce00c622e7e` |
| [16m-confirmation](m4-max-2026-11-07-context-bootstrap-oracle-16m-confirmation.json.gz) | `7a4638f7797d9ce50d58ad6f2369b543c0c6530b20fda739469632e26a97d679` |

[Validation manifest and production equality proof](m4-max-2026-11-07-context-bootstrap-validation-manifest.json) · [Native final-build summary](m4-max-2026-11-07-context-bootstrap-native-final-build.json) · [Ordinary companion receipt](m4-max-2026-11-07-context-bootstrap-helper-build.json) · [Diagnostic companion receipt](m4-max-2026-11-07-context-bootstrap-helper-trace-build.json) · [Fresh shared-core build and archive selection](m4-max-2026-11-07-context-bootstrap-reference-build.json) · [Symmetric preflights](m4-max-2026-11-07-context-bootstrap-formal-preflight.json) · [Unchanged identities before/after timing](m4-max-2026-11-07-context-bootstrap-formal-identities.json) · [Audit/orchestration source and output snapshots](m4-max-2026-11-07-context-bootstrap-audit-evidence.json.gz)

Validation of this benchmark-only implementation:

- Thirteen focused Python lifecycle tests pass, including constructor restoration, cleanup interruption, explicit-constructor bypasses and fork guards.
- Actual-helper failure checks pass on both wheels for main-library load failure and interruption after native ownership publication.
- Existing production Polars Metal tests pass 83/83 on each wheel. Complete prepared and profile harness smoke checks verify 12 and 8 outputs, respectively; they are correctness evidence, not performance samples.
- Native fake-device lifecycle checks pass for pre-start failures, partial worker creation, exception cleanup, retained-device lifetime, repeated wait, caller policy, release without prior wait, eight concurrent tokens and fork rejection. The ordinary helper’s identical rebuild at the frozen commit repeats these checks.
- Production Python/native source, build configuration and defaults remain unchanged; retained core/wheel artifacts are reused unmodified. No new wheel build, main-core CTest, CPU matrix or pandas matrix is claimed in this experiment.

The benchmark implementation is documented in the [scoped wrapper](../../polars_relational/bootstrap.py) and [native companion instructions](../../polars_relational/bootstrap_native/README.md). The committed source, raw records and reproduction commands keep this unsuccessful approach reviewable without enabling it for ordinary users.

## Every cumulative prefix

All medians are milliseconds. All 96 version/prefix rows remain visible, including every later-prefix loss and PR #21’s own paired wins against stock.

### 1M primary

[Raw samples](m4-max-2026-11-07-context-bootstrap-1m.json.gz) · 20 matched blocks per wheel

| Polars | Frames | Prototype | PR #21 | Stock | Prototype wins vs PR #21 | Prototype wins vs stock | PR #21 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 17.528 | 17.418 | 8.295 | 8/20 | 0/20 | 0/20 |
| 1.3.0 | 2 | 18.645 | 18.581 | 14.773 | 8/20 | 0/20 | 0/20 |
| 1.3.0 | 3 | 19.673 | 19.672 | 21.159 | 10/20 | 19/20 | 19/20 |
| 1.3.0 | 4 | 20.555 | 20.531 | 27.269 | 12/20 | 20/20 | 20/20 |
| 1.3.0 | 5 | 21.541 | 21.368 | 33.510 | 11/20 | 20/20 | 20/20 |
| 1.3.0 | 6 | 22.574 | 22.419 | 39.613 | 9/20 | 20/20 | 20/20 |
| 1.3.0 | 7 | 23.537 | 23.280 | 45.698 | 9/20 | 20/20 | 20/20 |
| 1.3.0 | 8 | 24.455 | 24.169 | 51.543 | 9/20 | 20/20 | 20/20 |
| 1.3.0 | 9 | 25.542 | 25.061 | 57.695 | 8/20 | 20/20 | 20/20 |
| 1.3.0 | 10 | 26.417 | 26.113 | 63.516 | 8/20 | 20/20 | 20/20 |
| 1.3.0 | 11 | 27.315 | 27.308 | 69.255 | 8/20 | 20/20 | 20/20 |
| 1.3.0 | 12 | 28.227 | 28.475 | 75.192 | 7/20 | 20/20 | 20/20 |
| 1.3.0 | 13 | 29.268 | 29.453 | 81.314 | 8/20 | 20/20 | 20/20 |
| 1.3.0 | 14 | 30.193 | 30.355 | 87.145 | 10/20 | 20/20 | 20/20 |
| 1.3.0 | 15 | 31.314 | 31.291 | 93.080 | 10/20 | 20/20 | 20/20 |
| 1.3.0 | 16 | 32.317 | 32.312 | 99.041 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 1 | 17.561 | 17.477 | 8.036 | 7/20 | 0/20 | 0/20 |
| 1.44.2 | 2 | 18.962 | 18.659 | 14.308 | 7/20 | 0/20 | 0/20 |
| 1.44.2 | 3 | 20.020 | 19.627 | 20.233 | 7/20 | 15/20 | 18/20 |
| 1.44.2 | 4 | 21.133 | 20.501 | 25.950 | 6/20 | 20/20 | 20/20 |
| 1.44.2 | 5 | 22.045 | 21.559 | 31.911 | 7/20 | 20/20 | 20/20 |
| 1.44.2 | 6 | 23.030 | 22.627 | 37.725 | 8/20 | 20/20 | 20/20 |
| 1.44.2 | 7 | 24.116 | 23.508 | 43.650 | 6/20 | 20/20 | 20/20 |
| 1.44.2 | 8 | 25.138 | 24.466 | 49.517 | 3/20 | 20/20 | 20/20 |
| 1.44.2 | 9 | 26.132 | 25.652 | 55.407 | 4/20 | 20/20 | 20/20 |
| 1.44.2 | 10 | 27.004 | 26.541 | 61.164 | 6/20 | 20/20 | 20/20 |
| 1.44.2 | 11 | 27.898 | 27.576 | 67.108 | 6/20 | 20/20 | 20/20 |
| 1.44.2 | 12 | 28.837 | 28.470 | 73.098 | 6/20 | 20/20 | 20/20 |
| 1.44.2 | 13 | 29.867 | 29.202 | 78.904 | 5/20 | 20/20 | 20/20 |
| 1.44.2 | 14 | 30.633 | 30.284 | 84.543 | 5/20 | 20/20 | 20/20 |
| 1.44.2 | 15 | 31.475 | 31.404 | 90.396 | 6/20 | 20/20 | 20/20 |
| 1.44.2 | 16 | 32.539 | 32.260 | 96.218 | 5/20 | 20/20 | 20/20 |

### 16M primary

[Raw samples](m4-max-2026-11-07-context-bootstrap-16m.json.gz) · 20 matched blocks per wheel

| Polars | Frames | Prototype | PR #21 | Stock | Prototype wins vs PR #21 | Prototype wins vs stock | PR #21 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 37.806 | 38.121 | 141.985 | 11/20 | 20/20 | 20/20 |
| 1.3.0 | 2 | 45.723 | 46.392 | 269.592 | 12/20 | 20/20 | 20/20 |
| 1.3.0 | 3 | 52.163 | 52.588 | 400.835 | 12/20 | 20/20 | 20/20 |
| 1.3.0 | 4 | 58.177 | 58.311 | 532.433 | 12/20 | 20/20 | 20/20 |
| 1.3.0 | 5 | 64.049 | 63.617 | 666.208 | 11/20 | 20/20 | 20/20 |
| 1.3.0 | 6 | 70.028 | 69.600 | 798.774 | 10/20 | 20/20 | 20/20 |
| 1.3.0 | 7 | 76.915 | 76.464 | 937.123 | 10/20 | 20/20 | 20/20 |
| 1.3.0 | 8 | 84.448 | 83.724 | 1080.267 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 1 | 38.100 | 37.768 | 113.373 | 9/20 | 20/20 | 20/20 |
| 1.44.2 | 2 | 45.968 | 45.948 | 219.432 | 11/20 | 20/20 | 20/20 |
| 1.44.2 | 3 | 52.395 | 52.019 | 324.779 | 11/20 | 20/20 | 20/20 |
| 1.44.2 | 4 | 58.386 | 58.813 | 430.299 | 12/20 | 20/20 | 20/20 |
| 1.44.2 | 5 | 64.412 | 64.884 | 536.234 | 13/20 | 20/20 | 20/20 |
| 1.44.2 | 6 | 70.739 | 70.880 | 641.250 | 10/20 | 20/20 | 20/20 |
| 1.44.2 | 7 | 77.564 | 77.978 | 749.424 | 13/20 | 20/20 | 20/20 |
| 1.44.2 | 8 | 84.621 | 84.886 | 858.355 | 13/20 | 20/20 | 20/20 |

### 1M confirmation

[Raw samples](m4-max-2026-11-07-context-bootstrap-1m-confirmation.json.gz) · 10 matched blocks per wheel

| Polars | Frames | Prototype | PR #21 | Stock | Prototype wins vs PR #21 | Prototype wins vs stock | PR #21 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 17.653 | 17.742 | 8.285 | 4/10 | 0/10 | 0/10 |
| 1.3.0 | 2 | 18.595 | 18.658 | 14.450 | 6/10 | 0/10 | 0/10 |
| 1.3.0 | 3 | 19.402 | 19.616 | 20.640 | 6/10 | 8/10 | 10/10 |
| 1.3.0 | 4 | 20.257 | 20.552 | 27.068 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 5 | 21.211 | 21.610 | 33.061 | 7/10 | 10/10 | 10/10 |
| 1.3.0 | 6 | 22.195 | 22.694 | 39.266 | 8/10 | 10/10 | 10/10 |
| 1.3.0 | 7 | 23.334 | 23.782 | 45.279 | 9/10 | 10/10 | 10/10 |
| 1.3.0 | 8 | 24.296 | 24.703 | 51.428 | 9/10 | 10/10 | 10/10 |
| 1.3.0 | 9 | 25.144 | 25.615 | 57.338 | 8/10 | 10/10 | 10/10 |
| 1.3.0 | 10 | 25.892 | 26.488 | 63.315 | 7/10 | 10/10 | 10/10 |
| 1.3.0 | 11 | 26.842 | 27.291 | 69.706 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 12 | 27.964 | 28.276 | 75.656 | 7/10 | 10/10 | 10/10 |
| 1.3.0 | 13 | 28.861 | 29.384 | 81.532 | 8/10 | 10/10 | 10/10 |
| 1.3.0 | 14 | 29.695 | 30.393 | 88.228 | 8/10 | 10/10 | 10/10 |
| 1.3.0 | 15 | 30.691 | 31.434 | 94.300 | 8/10 | 10/10 | 10/10 |
| 1.3.0 | 16 | 31.750 | 32.423 | 100.319 | 8/10 | 10/10 | 10/10 |
| 1.44.2 | 1 | 17.837 | 17.677 | 8.232 | 4/10 | 0/10 | 0/10 |
| 1.44.2 | 2 | 19.014 | 18.770 | 14.623 | 4/10 | 0/10 | 0/10 |
| 1.44.2 | 3 | 20.151 | 19.663 | 20.415 | 3/10 | 7/10 | 9/10 |
| 1.44.2 | 4 | 21.152 | 20.752 | 26.404 | 2/10 | 10/10 | 10/10 |
| 1.44.2 | 5 | 22.087 | 21.735 | 32.366 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 6 | 22.939 | 22.673 | 38.329 | 2/10 | 10/10 | 10/10 |
| 1.44.2 | 7 | 24.089 | 23.752 | 43.951 | 2/10 | 10/10 | 10/10 |
| 1.44.2 | 8 | 24.944 | 24.620 | 49.763 | 3/10 | 10/10 | 10/10 |
| 1.44.2 | 9 | 26.056 | 25.609 | 55.710 | 3/10 | 10/10 | 10/10 |
| 1.44.2 | 10 | 26.988 | 26.550 | 61.483 | 3/10 | 10/10 | 10/10 |
| 1.44.2 | 11 | 27.776 | 27.583 | 67.319 | 4/10 | 10/10 | 10/10 |
| 1.44.2 | 12 | 28.499 | 28.492 | 73.034 | 7/10 | 10/10 | 10/10 |
| 1.44.2 | 13 | 29.257 | 29.201 | 78.732 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 14 | 30.281 | 30.206 | 84.651 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 15 | 31.070 | 31.330 | 90.521 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 16 | 32.033 | 32.056 | 96.486 | 5/10 | 10/10 | 10/10 |

### 16M confirmation

[Raw samples](m4-max-2026-11-07-context-bootstrap-16m-confirmation.json.gz) · 10 matched blocks per wheel

| Polars | Frames | Prototype | PR #21 | Stock | Prototype wins vs PR #21 | Prototype wins vs stock | PR #21 wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 1 | 38.388 | 37.895 | 143.643 | 5/10 | 10/10 | 10/10 |
| 1.3.0 | 2 | 46.181 | 46.304 | 279.635 | 7/10 | 10/10 | 10/10 |
| 1.3.0 | 3 | 52.985 | 52.600 | 412.051 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 4 | 59.082 | 58.527 | 546.469 | 6/10 | 10/10 | 10/10 |
| 1.3.0 | 5 | 65.420 | 64.513 | 677.735 | 3/10 | 10/10 | 10/10 |
| 1.3.0 | 6 | 70.563 | 70.791 | 811.418 | 4/10 | 10/10 | 10/10 |
| 1.3.0 | 7 | 76.892 | 78.639 | 949.311 | 5/10 | 10/10 | 10/10 |
| 1.3.0 | 8 | 84.740 | 85.781 | 1091.334 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 1 | 38.433 | 37.685 | 113.811 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 2 | 46.435 | 45.795 | 219.475 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 3 | 52.552 | 52.272 | 322.360 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 4 | 59.042 | 57.844 | 428.019 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 5 | 64.157 | 63.572 | 531.475 | 5/10 | 10/10 | 10/10 |
| 1.44.2 | 6 | 69.867 | 68.711 | 636.282 | 4/10 | 10/10 | 10/10 |
| 1.44.2 | 7 | 77.426 | 75.820 | 745.687 | 3/10 | 10/10 | 10/10 |
| 1.44.2 | 8 | 85.188 | 83.702 | 855.682 | 3/10 | 10/10 | 10/10 |
