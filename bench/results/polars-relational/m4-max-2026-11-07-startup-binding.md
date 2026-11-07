# Consolidated Polars startup and early Context bindings


The combined helper consolidation and early Context binding change passes all four predeclared 1M startup checks and is retained. Compared with PR #25's public `prepare_polars()`, complete startup medians fall by **0.077–0.129 ms (0.87–1.43%)** across both Polars versions and primary/confirmation schedules. The candidate wins 40/60 matched 1M startup comparisons, so the small median gain is not a per-process guarantee.

Startup improves in seven of eight size/version/schedule cells. The exception is 16M primary on Polars 1.44.2, which rises by 0.004 ms. End-to-end results remain mixed: three first-result medians and four final cumulative medians regress versus PR #25. All are reported below; this is a startup optimization, with no claim of whole-query non-regression or changed kernel throughput.

Including startup, dimension preparation and each fresh fact import, both APIs sustain at least 90% stock-Polars wins from **three 1M frames** and from **one 16M frame** in every measured cell. Candidate frame-three wins are 20/20, 20/20, 10/10 and 9/10, versus PR #25's 19/20, 18/20, 10/10 and 10/10. The aggregate 59/60 versus 57/60 does not establish improved reliability; the per-cell crossover thresholds are unchanged.

All 4,320 ordered end-to-end outputs and 48 diagnostic outputs match independent frozen oracles, including the null-region group. The full 96-prefix tables, source/oracle guards, paired outcomes and separate host-side phase diagnostics are retained. Both arms use one unchanged PR #24-origin native binary; the measured implementation changes Python startup organization and symbol-binding timing.


## Prespecified startup retention checks


4/4 strict uninstrumented 1M startup comparisons pass. The tested optimization meets the predeclared performance rule. Safety/contract checks are evaluated separately. This gate does not assert first-result or whole-query non-regression.


| Cell | PR25 startup | Candidate startup | Δ medians | Median paired Δ | Startup wins PR25 | Strict comparison |
| --- | --- | --- | --- | --- | --- | --- |
| 1m/1.3.0 | 8.634 | 8.526 | -0.108 | -0.048 | 15/20 | Pass |
| 1m/1.44.2 | 8.679 | 8.600 | -0.080 | -0.082 | 13/20 | Pass |
| 1m-confirmation/1.3.0 | 8.978 | 8.849 | -0.129 | -0.131 | 7/10 | Pass |
| 1m-confirmation/1.44.2 | 8.948 | 8.871 | -0.077 | -0.070 | 5/10 | Pass |


## First result and startup cost


Times are milliseconds. Every first result includes adapter/API startup, dimension preparation, the first fact import, execution and sorted materialization. Δ is candidate median minus PR #25 median; the paired median is the median of within-block differences. Negative values favor the optimization.


| Schedule | Polars | Stock first | PR25 first | Candidate first | Δ medians | Median paired Δ | Candidate wins PR25 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1m | 1.3.0 | 8.116 | 16.452 | 16.388 | -0.064 | -0.053 | 12/20 |
| 1m | 1.44.2 | 8.240 | 16.785 | 16.638 | -0.147 | -0.066 | 11/20 |
| 16m | 1.3.0 | 140.303 | 36.267 | 35.821 | -0.445 | -1.602 | 12/20 |
| 16m | 1.44.2 | 111.594 | 36.102 | 36.502 | 0.400 | 0.888 | 8/20 |
| 1m-confirmation | 1.3.0 | 8.748 | 17.093 | 16.819 | -0.274 | -0.181 | 6/10 |
| 1m-confirmation | 1.44.2 | 8.491 | 17.167 | 17.107 | -0.060 | 0.059 | 5/10 |
| 16m-confirmation | 1.3.0 | 141.847 | 36.089 | 36.390 | 0.302 | -0.017 | 5/10 |
| 16m-confirmation | 1.44.2 | 114.698 | 36.031 | 36.850 | 0.819 | 0.281 | 5/10 |


## Three-frame reliability


The predeclared rule requires at least 90% matched-block stock wins at frame three and every later prefix, separately for all four 1M cells. Thresholds below are the first prefix satisfying that sustained rule; a missing threshold means it was not reached within the measured frames. The rule is an empirical frequency, not a confidence bound.


| Schedule | Polars | PR25 frame-3 ms | Candidate frame-3 ms | PR25 frame-3 wins | Candidate frame-3 wins | PR25 sustained ≥90% | Candidate sustained ≥90% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1m | 1.3.0 | 18.802 | 18.541 | 19/20 | 20/20 | 3 | 3 |
| 1m | 1.44.2 | 19.078 | 19.163 | 18/20 | 20/20 | 3 | 3 |
| 1m-confirmation | 1.3.0 | 19.272 | 19.207 | 10/10 | 10/10 | 3 | 3 |
| 1m-confirmation | 1.44.2 | 19.550 | 19.474 | 10/10 | 9/10 | 3 | 3 |


## Preparation, subsequent queries and final cumulative time


The subsequent-query statistic is the median across processes of each process’s median query time after its first result. Startup and preparation are shown separately, but all remain in the cumulative total. This optimization does not change the relational query kernel; the later differences are reported without inferring an established throughput gain.


| Schedule | Polars | PR25 startup | Candidate startup | PR25 prepare | Candidate prepare | PR25 later query | Candidate later query | PR25 final prefix | Candidate final prefix | Candidate final wins PR25 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1m | 1.3.0 | 8.634 | 8.526 | 5.575 | 5.347 | 1.105 | 1.070 | 32.330 | 32.037 | 15/20 |
| 1m | 1.44.2 | 8.679 | 8.600 | 5.504 | 5.441 | 1.130 | 1.107 | 33.146 | 32.982 | 13/20 |
| 16m | 1.3.0 | 8.928 | 8.844 | 8.004 | 8.093 | 6.536 | 6.552 | 83.010 | 84.049 | 8/20 |
| 16m | 1.44.2 | 8.942 | 8.946 | 8.197 | 8.123 | 6.413 | 6.389 | 83.667 | 82.626 | 13/20 |
| 1m-confirmation | 1.3.0 | 8.978 | 8.849 | 5.641 | 5.457 | 1.098 | 1.191 | 33.405 | 33.751 | 4/10 |
| 1m-confirmation | 1.44.2 | 8.948 | 8.871 | 5.529 | 5.658 | 1.074 | 1.140 | 32.575 | 33.390 | 3/10 |
| 16m-confirmation | 1.3.0 | 9.093 | 8.929 | 8.077 | 8.166 | 6.417 | 6.390 | 82.259 | 82.406 | 4/10 |
| 16m-confirmation | 1.44.2 | 9.027 | 8.986 | 8.214 | 8.246 | 6.771 | 6.678 | 83.213 | 83.173 | 5/10 |


Observed median regressions versus PR #25: 16m / Polars 1.3.0 final cumulative result: 83.010 → 84.049 ms (+1.25%); 16m / Polars 1.44.2 first result: 36.102 → 36.502 ms (+1.11%); 1m-confirmation / Polars 1.3.0 final cumulative result: 33.405 → 33.751 ms (+1.04%); 1m-confirmation / Polars 1.44.2 final cumulative result: 32.575 → 33.390 ms (+2.50%); 16m-confirmation / Polars 1.3.0 first result: 36.089 → 36.390 ms (+0.84%); 16m-confirmation / Polars 1.3.0 final cumulative result: 82.259 → 82.406 ms (+0.18%); 16m-confirmation / Polars 1.44.2 first result: 36.031 → 36.850 ms (+2.27%).


## Diagnostic startup phases


The separate 48-output phase run uses the ordinary core binaries with Python hooks. Its complete startup wall includes root/API resolution, hook installation, all native start/wait/release and adapter work. It preserves PR #25’s original profiler. Subspans are nested and cannot be added as independent costs; hook/setup work can shift between phases. The uninstrumented matrix above decides performance.


| Size / Polars | PR25 startup wall | Candidate startup wall | PR25 first-result wall | Candidate first-result wall | PR25 hook setup | Candidate hook setup | PR25 inter-stage gap | Candidate inter-stage gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1M/1.3.0 | 8.517 | 8.453 | 16.462 | 16.651 | 0.030 | 0.033 | 0.105 | 0.109 |
| 1M/1.44.2 | 8.479 | 8.531 | 16.815 | 16.920 | 0.027 | 0.028 | 0.120 | 0.141 |
| 16M/1.3.0 | 8.827 | 8.722 | 33.018 | 33.835 | 0.028 | 0.030 | 0.123 | 0.121 |
| 16M/1.44.2 | 8.654 | 8.639 | 34.525 | 33.086 | 0.028 | 0.030 | 0.118 | 0.124 |


| Size / Polars | PR25 API resolution | Candidate API resolution | PR25 typed FFI | Candidate typed FFI + bindings | PR25 post-wait context | Candidate post-wait context | Candidate wait | Dispose |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1M/1.3.0 | 0.197 | 0.150 | 0.113 | 0.126 | 0.033 | 0.022 | 4.211 | 0.004 |
| 1M/1.44.2 | 0.190 | 0.151 | 0.130 | 0.137 | 0.039 | 0.026 | 5.553 | 0.006 |
| 16M/1.3.0 | 0.227 | 0.197 | 0.128 | 0.124 | 0.040 | 0.024 | 4.096 | 0.005 |
| 16M/1.44.2 | 0.241 | 0.174 | 0.133 | 0.149 | 0.045 | 0.028 | 5.396 | 0.006 |


Every candidate diagnostic sample records successful native API availability, begin and wait, followed by token disposal before shared-context publication and the end of startup. The diagnostics bracket the opportunity for native work to overlap caller imports; they do not directly measure the native worker’s CPU execution interval. A small wait or ordinary-context interval alone does not prove that device initialization became cheaper. Both arms already construct typed FFI metadata before waiting. The candidate additionally resolves three Context entry points there; context construction still follows token disposal. A smaller post-wait span represents relocated work, not omitted work. Consolidating lightweight helper definitions is also part of the combined implementation.


## Reference attribution and bounded screen

A six-process reference-only diagnostic enabled cProfile before `_begin_probe` and disabled it before the native worker started. On Polars 1.3.0 / 1.44.2, instrumented pre-begin wall medians were 2.190 / 2.029 ms, including 1.456 / 1.445 ms in `ctypes.dlopen`; `_runtime` module execution itself was 0.032 / 0.032 ms. These nested attributed times include instrumentation and are not additive or a candidate speed comparison. The executed driver, source/core fingerprints, all six profiles and derived analysis are retained. This diagnostic completed before fresh oracle generation; no candidate improvement is inferred from it.

One prespecified old-fact screen followed focused correctness checks: six matched blocks, two fresh 1M frames, both versions, stock/PR #25/candidate, order seed 20270127 and previously exercised fact seed 20270120. All 72 outputs and before/after source/policy guards passed. No held-out facts or formal schedule outcomes were used to tune the implementation.

| Polars | Metric | PR25 median ms | Candidate median ms | Δ medians ms | Median paired Δ ms | Candidate wins PR25 |
| --- | --- | --- | --- | --- | --- | --- |
| 1.3.0 | Startup | 8.255 | 8.238 | -0.018 | +0.036 | 2/6 |
| 1.44.2 | Startup | 8.271 | 8.261 | -0.010 | -0.017 | 4/6 |
| 1.3.0 | First result | 15.650 | 15.735 | +0.085 | +0.410 | 1/6 |
| 1.44.2 | First result | 16.491 | 16.389 | -0.103 | -0.068 | 3/6 |
| 1.3.0 | Two results | 16.748 | 17.052 | +0.304 | +0.495 | 1/6 |
| 1.44.2 | Two results | 17.731 | 17.604 | -0.127 | -0.127 | 4/6 |

The screen was mixed and small: its slightly lower marginal startup medians did not establish consistent paired improvement. The combined implementation proceeded unchanged to the prespecified held-out qualification, with no extra variants, retuning, or alteration of the four startup checks. All startup, adapter imports and cleanup remained inside the measured clocks in both arms.


## Measurement and policy

The exact reference is the PR #25 public `prepare_polars()` API at `f72d1096440319a5d683dacf19b0ab498be3a372`. Reference samples execute that commit's original prepared/profile worker from its own worktree, with its original `direct_snapshot` worker mode recorded under the coordinator label `pr25`. Both arms call the same public API inside the complete startup timer.

The measured implementation combines two changes. It consolidates lightweight library-path/options definitions into `_startup`, retaining `_runtime` compatibility aliases, and resolves three final Context entry points (`ma_context_create`, optional `ma_context_release_slot` and optional `ma_buffer_release_slot`) during the existing `_prepare_library` phase before the native wait. When a probe is owned, Context construction/publication still follows its wait and token disposal; synchronous fallback remains supported. The complete difference cannot be attributed solely to either module consolidation or symbol-binding scheduling. The benchmark selects its core explicitly with `MA_LIBRARY`; installed/default lookup is supported but requires its own performance measurement. Ordinary imports remain native-lazy and correctness-tested, but importing ordinary FFI code now initializes `_startup`'s Python lock and fork registration along with the consolidated definitions. This round measures only the explicit opt-in API and makes no claim of ordinary-import speedup.

The native binary, device-probe ownership, kernels and pipeline archive are unchanged. Both arms reuse the same core built from exact PR #24 source, also used by the PR #25 measurements. Its immutable origin receipt remains pinned to `05d5bdc341edc759c588707f8138db1fd1ead14e`. A separate native-equivalence proof checks every recorded native/CMake/header/vendor input against origin, reference and candidate git trees and worktrees, and verifies the actual shared library and its matching generated/selected archive. No common-core rebuild, archive replacement or native performance change is claimed by this comparison.

Before the single candidate screen, the retention rule was fixed to **four strict comparisons**: uninstrumented `startup_ms` median must be lower than PR #25 for both Polars versions in both 1M primary and confirmation schedules. All four must pass, alongside safety/correctness tests and preserved ownership/cleanup/fallback contracts. No tolerance or post-hoc criterion adjustment is allowed. A first-result non-regression gate was deliberately excluded because the expected startup change is smaller than dimension/query variation. All eight first-result comparisons, all four 16M startup comparisons, later-query costs, every prefix regression and all paired-win vectors are reported independently. Passing this startup rule does not establish whole-query non-regression.

The separate crossover rule requires at least 90% matched-block stock wins from frame three through every later measured prefix, in each of the four 1M version/schedule cells. PR #25 is evaluated by the identical rule. This is an empirical frequency, not a confidence bound; a pooled success count cannot replace the per-cell rule. Equal crossover thresholds do not establish improved reliability.

The complete timer starts before root/API imports and includes core loading, native begin, caller-side adapter import, typed FFI construction and selected symbol binding, wait/join/disposal, and final shared-context publication. Dimension import/indexing, each fresh fact snapshot, execution, waiting, export and sorted materialization remain in every cumulative result. No startup work starts before timing or remains outstanding when startup completes. Polars, PyArrow and NumPy are already loaded while generating existing input frames equally for all arms; this measures adapter/API startup on existing frames, not interpreter/dependency startup. Input generation, independent oracle computation and post-timing result checks are excluded equally. Dimension-handle close follows the last result and is reported separately.

Four fresh independent NumPy oracle banks were generated using exact PR #25 fixture/oracle code and cross-checked on both Polars wheels before formal timing. The frozen first frame stays identical to published PR #25. Every later input and expected result differs from previous banks and the other fresh schedule. Primary later-fact seed is 20270130; confirmation is 20270131. Order seeds 20270202, 20270203, 20270204 and 20270205 select 1M primary, 16M primary, 1M confirmation and 16M confirmation respectively.

Polars 1.3.0 and 1.44.2 use 16 threads. Primary schedules have 20 randomized matched blocks per version; confirmation schedules have 10. Within each block, stock, PR #25 and candidate run sequentially in fresh processes. There are 16 fresh fact frames per 1M process and eight per 16M process: the completed matrix contains 360 processes, 4,320 ordered outputs and 96 cumulative-prefix rows. Audits preserve all 129 groups including null region, row/non-null counts and sums, and verify copy/dispatch receipts, schedule ordering, source/core identities and cumulative arithmetic.

After correctness/build work stops, four symmetric bounded fresh-process preflights exercise both actual API routes on both wheels. Bytecode, oracle and build work finish before timing. First-ever OS signature validation is excluded symmetrically; OS, Metal and persistent disk caches are not evicted. This is fresh-process first-use adapter/import timing on this host, not a reboot-cold claim. Performance jobs used one exclusive slot with other heavy workloads stopped. Source/HEAD, shared-core/archive, native-equivalence proof, policy, banks and scripts stayed fixed through the complete run, with before/after identity checks.

The diagnostic phase run uses three blocks, two frames, both sizes and both wheels: 24 processes and 48 outputs, schedule seed 20270206 and the primary fact seed. Both the frozen reference profiler and candidate profiler record all seven private API spans, including `_prepare_library` between adapter import and wait. All phases and setup overhead remain inside full startup/cold walls. Nested spans cannot be added as independent costs or substituted for authoritative uninstrumented startup. No native worker/device start/end intervals are instrumented in this round, so the phase data describe host-side scheduling and waiting, not a measured reduction in device initialization or an exact native-overlap duration.


## Environment and identities


| Item | Measured value |
| --- | --- |
| Hardware | Apple M4 Max, 128 GiB |
| Platform | macOS-26.6.2-arm64-arm-64bit-Mach-O |
| Reference commit | `f72d1096440319a5d683dacf19b0ab498be3a372` |
| Measured API commit | `39ce943a8d9e587c019d05b794bc2972e3d8d5ea` |
| Shared PR24-origin core SHA-256 | b48dad2fd0b7e50e87b9f6a954dd185133c70572a5698bc24899e2590fd7d220 |
| Pipeline archive SHA-256 | 0d4fb791a0e8a8d83ae6ed063bb17a3c3a33c80a4c9c597ba8f4eeb136304d96 |
| Compiler | Apple clang version 21.0.0 (clang-2100.0.123.102) |
| Deployment target | 15.0 |
| Polars 1.3.0 environment | python=3.13.3; polars=1.3.0; numpy=2.5.2; pyarrow=20.0.0; index_type=UInt32; threads=16 |
| Polars 1.44.2 environment | python=3.13.3; polars=1.44.2; numpy=2.5.2; pyarrow=20.0.0; index_type=UInt32; threads=16 |


Exact installed wheel RECORD hashes are retained in every raw matrix and frozen oracle bank.


## Validation scope

The measured candidate passed the focused and broad correctness checks recorded in the validation manifest:

- Polars Metal: 103/103 tests on both 1.3.0 and 1.44.2, including 20 startup test methods. CPU ran 88 tests per version with 17 expected skips, leaving 71 passed.
- Six focused typed-FFI/path tests passed. The 20 startup tests also passed on both wheels against the older native library, exercising compatibility fallback.
- Python S1: 213 tests per backend, with two Metal skips and 42 CPU skips. Pandas: 65 tests per backend, with one CPU skip and none on Metal.
- The newly built candidate wheel's Python sources match the frozen implementation, and its public API/query path passed on both Polars versions. Its packaged native binary is identified separately from the shared benchmark core.
- Correctness-only harness smokes verified 12 prepared outputs and eight phase outputs using both public APIs and the shared reference core.

There was **no new native CTest run or common-core rebuild**. Native code and all recorded inputs are unchanged from PR #24 through PR #25 and this candidate. The native-equivalence proof explicitly reuses earlier Metal 45-test and CPU 24-test receipts, checks 211 shared-build inputs against all three frozen source revisions/worktrees and 242 prior native/test inputs against reference/candidate, and confirms the reused CPU artifact. The shared core remains `b48dad2fd0b7e50e87b9f6a954dd185133c70572a5698bc24899e2590fd7d220` with its matching `0d4fb791...` pipeline archive. The reused benchmark core is not relabeled as a new candidate build.

The three early bindings remain within the existing native-token cleanup scope, and resolving them creates no Context. Module/type aliases preserve the canonical `Options` identity, pickle/introspection name and library-path behavior. Tests cover binding failure/interruption cleanup, successful ordering before wait, final publication after token disposal, repeated/concurrent calls, fallback and selected-library ownership. Actual SIGINT delivery is tested at selected boundaries; scheduled-wait tests do not establish that a signal arrived inside a particular native call. Arbitrary asynchronous exception injection and process termination remain outside recoverable cancellation guarantees. Neither the API nor this change forcibly cancels a driver operation. Installed/default library lookup is tested for compatibility, without a separate timing claim.


## Every cumulative prefix


All 96 rows are included. Each time is a marginal median in milliseconds. Win counts compare matched blocks; PR25/stock is evaluated independently of API/stock. Marginal-median ordering and paired-win rates can disagree.


### 1m, Polars 1.3.0


| Frames | Stock | PR25 API | Candidate API | Candidate wins stock | Candidate wins PR25 | PR25 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 8.116 | 16.452 | 16.388 | 0/20 | 12/20 | 0/20 |
| 2 | 14.613 | 17.757 | 17.466 | 0/20 | 11/20 | 0/20 |
| 3 | 20.570 | 18.802 | 18.541 | 20/20 | 11/20 | 19/20 |
| 4 | 26.581 | 20.067 | 19.670 | 20/20 | 12/20 | 20/20 |
| 5 | 32.317 | 21.202 | 20.810 | 20/20 | 12/20 | 20/20 |
| 6 | 38.300 | 22.329 | 21.726 | 20/20 | 13/20 | 20/20 |
| 7 | 44.197 | 23.468 | 22.863 | 20/20 | 15/20 | 20/20 |
| 8 | 49.959 | 24.482 | 23.774 | 20/20 | 17/20 | 20/20 |
| 9 | 55.807 | 25.577 | 24.754 | 20/20 | 15/20 | 20/20 |
| 10 | 61.769 | 26.512 | 25.713 | 20/20 | 16/20 | 20/20 |
| 11 | 67.495 | 27.471 | 26.544 | 20/20 | 14/20 | 20/20 |
| 12 | 73.371 | 28.588 | 27.678 | 20/20 | 15/20 | 20/20 |
| 13 | 79.370 | 29.524 | 28.716 | 20/20 | 15/20 | 20/20 |
| 14 | 85.205 | 30.368 | 29.755 | 20/20 | 16/20 | 20/20 |
| 15 | 90.825 | 31.209 | 30.912 | 20/20 | 16/20 | 20/20 |
| 16 | 96.797 | 32.330 | 32.037 | 20/20 | 15/20 | 20/20 |


### 1m, Polars 1.44.2


| Frames | Stock | PR25 API | Candidate API | Candidate wins stock | Candidate wins PR25 | PR25 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 8.240 | 16.785 | 16.638 | 0/20 | 11/20 | 0/20 |
| 2 | 14.755 | 17.949 | 17.956 | 0/20 | 11/20 | 0/20 |
| 3 | 20.863 | 19.078 | 19.163 | 20/20 | 12/20 | 18/20 |
| 4 | 27.054 | 20.118 | 20.314 | 20/20 | 13/20 | 20/20 |
| 5 | 33.026 | 21.221 | 21.204 | 20/20 | 11/20 | 20/20 |
| 6 | 38.628 | 22.179 | 22.408 | 20/20 | 13/20 | 20/20 |
| 7 | 44.692 | 23.327 | 23.554 | 20/20 | 15/20 | 20/20 |
| 8 | 50.493 | 24.462 | 24.489 | 20/20 | 15/20 | 20/20 |
| 9 | 56.200 | 25.650 | 25.384 | 20/20 | 15/20 | 20/20 |
| 10 | 62.086 | 26.868 | 26.450 | 20/20 | 15/20 | 20/20 |
| 11 | 67.734 | 27.764 | 27.558 | 20/20 | 16/20 | 20/20 |
| 12 | 73.664 | 28.778 | 28.639 | 20/20 | 15/20 | 20/20 |
| 13 | 79.645 | 29.818 | 29.504 | 20/20 | 13/20 | 20/20 |
| 14 | 85.546 | 31.059 | 30.586 | 20/20 | 12/20 | 20/20 |
| 15 | 91.435 | 32.039 | 31.831 | 20/20 | 13/20 | 20/20 |
| 16 | 97.456 | 33.146 | 32.982 | 20/20 | 13/20 | 20/20 |


### 16m, Polars 1.3.0


| Frames | Stock | PR25 API | Candidate API | Candidate wins stock | Candidate wins PR25 | PR25 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 140.303 | 36.267 | 35.821 | 20/20 | 12/20 | 20/20 |
| 2 | 270.803 | 44.808 | 44.366 | 20/20 | 11/20 | 20/20 |
| 3 | 401.389 | 51.044 | 51.449 | 20/20 | 10/20 | 20/20 |
| 4 | 531.030 | 57.199 | 57.802 | 20/20 | 10/20 | 20/20 |
| 5 | 664.624 | 62.965 | 63.809 | 20/20 | 8/20 | 20/20 |
| 6 | 797.117 | 69.167 | 69.465 | 20/20 | 8/20 | 20/20 |
| 7 | 936.244 | 75.947 | 76.958 | 20/20 | 8/20 | 20/20 |
| 8 | 1077.591 | 83.010 | 84.049 | 20/20 | 8/20 | 20/20 |


### 16m, Polars 1.44.2


| Frames | Stock | PR25 API | Candidate API | Candidate wins stock | Candidate wins PR25 | PR25 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 111.594 | 36.102 | 36.502 | 20/20 | 8/20 | 20/20 |
| 2 | 217.167 | 44.317 | 44.812 | 20/20 | 8/20 | 20/20 |
| 3 | 323.201 | 50.889 | 50.929 | 20/20 | 10/20 | 20/20 |
| 4 | 428.199 | 57.752 | 56.988 | 20/20 | 12/20 | 20/20 |
| 5 | 531.671 | 63.907 | 62.980 | 20/20 | 12/20 | 20/20 |
| 6 | 633.645 | 69.740 | 68.356 | 20/20 | 12/20 | 20/20 |
| 7 | 738.675 | 76.251 | 75.508 | 20/20 | 13/20 | 20/20 |
| 8 | 847.897 | 83.667 | 82.626 | 20/20 | 13/20 | 20/20 |


### 1m-confirmation, Polars 1.3.0


| Frames | Stock | PR25 API | Candidate API | Candidate wins stock | Candidate wins PR25 | PR25 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 8.748 | 17.093 | 16.819 | 0/10 | 6/10 | 0/10 |
| 2 | 15.705 | 18.123 | 18.103 | 0/10 | 6/10 | 0/10 |
| 3 | 22.139 | 19.272 | 19.207 | 10/10 | 5/10 | 10/10 |
| 4 | 28.447 | 20.363 | 20.102 | 10/10 | 5/10 | 10/10 |
| 5 | 34.675 | 21.459 | 21.462 | 10/10 | 5/10 | 10/10 |
| 6 | 40.955 | 22.488 | 22.572 | 10/10 | 5/10 | 10/10 |
| 7 | 47.140 | 23.580 | 23.822 | 10/10 | 5/10 | 10/10 |
| 8 | 53.468 | 24.545 | 25.037 | 10/10 | 5/10 | 10/10 |
| 9 | 60.017 | 25.562 | 26.145 | 10/10 | 6/10 | 10/10 |
| 10 | 66.101 | 26.523 | 27.342 | 10/10 | 5/10 | 10/10 |
| 11 | 72.315 | 27.589 | 28.507 | 10/10 | 6/10 | 10/10 |
| 12 | 78.603 | 28.612 | 29.757 | 10/10 | 5/10 | 10/10 |
| 13 | 84.803 | 29.817 | 30.795 | 10/10 | 6/10 | 10/10 |
| 14 | 91.257 | 30.856 | 31.770 | 10/10 | 5/10 | 10/10 |
| 15 | 97.767 | 32.102 | 32.665 | 10/10 | 4/10 | 10/10 |
| 16 | 104.321 | 33.405 | 33.751 | 10/10 | 4/10 | 10/10 |


### 1m-confirmation, Polars 1.44.2


| Frames | Stock | PR25 API | Candidate API | Candidate wins stock | Candidate wins PR25 | PR25 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 8.491 | 17.167 | 17.107 | 0/10 | 5/10 | 0/10 |
| 2 | 15.625 | 18.425 | 18.416 | 0/10 | 4/10 | 0/10 |
| 3 | 22.083 | 19.550 | 19.474 | 9/10 | 3/10 | 10/10 |
| 4 | 28.134 | 20.703 | 20.657 | 10/10 | 5/10 | 10/10 |
| 5 | 34.286 | 21.816 | 21.752 | 10/10 | 4/10 | 10/10 |
| 6 | 40.090 | 22.683 | 23.000 | 10/10 | 4/10 | 10/10 |
| 7 | 46.157 | 23.690 | 24.175 | 10/10 | 5/10 | 10/10 |
| 8 | 52.239 | 24.881 | 25.388 | 10/10 | 5/10 | 10/10 |
| 9 | 58.151 | 26.006 | 26.349 | 10/10 | 5/10 | 10/10 |
| 10 | 64.800 | 27.082 | 27.655 | 10/10 | 4/10 | 10/10 |
| 11 | 70.790 | 28.325 | 28.912 | 10/10 | 3/10 | 10/10 |
| 12 | 76.873 | 29.127 | 29.982 | 10/10 | 3/10 | 10/10 |
| 13 | 83.178 | 29.841 | 30.763 | 10/10 | 3/10 | 10/10 |
| 14 | 89.777 | 30.619 | 31.577 | 10/10 | 3/10 | 10/10 |
| 15 | 96.111 | 31.662 | 32.411 | 10/10 | 3/10 | 10/10 |
| 16 | 102.450 | 32.575 | 33.390 | 10/10 | 3/10 | 10/10 |


### 16m-confirmation, Polars 1.3.0


| Frames | Stock | PR25 API | Candidate API | Candidate wins stock | Candidate wins PR25 | PR25 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 141.847 | 36.089 | 36.390 | 10/10 | 5/10 | 10/10 |
| 2 | 271.420 | 44.187 | 43.841 | 10/10 | 6/10 | 10/10 |
| 3 | 399.929 | 50.451 | 50.161 | 10/10 | 6/10 | 10/10 |
| 4 | 531.654 | 56.835 | 56.006 | 10/10 | 6/10 | 10/10 |
| 5 | 665.040 | 62.793 | 62.579 | 10/10 | 5/10 | 10/10 |
| 6 | 798.548 | 68.252 | 68.565 | 10/10 | 4/10 | 10/10 |
| 7 | 934.469 | 74.913 | 74.915 | 10/10 | 3/10 | 10/10 |
| 8 | 1077.978 | 82.259 | 82.406 | 10/10 | 4/10 | 10/10 |


### 16m-confirmation, Polars 1.44.2


| Frames | Stock | PR25 API | Candidate API | Candidate wins stock | Candidate wins PR25 | PR25 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 114.698 | 36.031 | 36.850 | 10/10 | 5/10 | 10/10 |
| 2 | 219.889 | 44.267 | 45.675 | 10/10 | 6/10 | 10/10 |
| 3 | 325.474 | 50.408 | 51.870 | 10/10 | 4/10 | 10/10 |
| 4 | 428.531 | 56.402 | 58.754 | 10/10 | 4/10 | 10/10 |
| 5 | 533.567 | 63.409 | 64.845 | 10/10 | 4/10 | 10/10 |
| 6 | 639.593 | 69.309 | 69.713 | 10/10 | 6/10 | 10/10 |
| 7 | 748.562 | 75.444 | 76.341 | 10/10 | 5/10 | 10/10 |
| 8 | 857.895 | 83.213 | 83.173 | 10/10 | 5/10 | 10/10 |


## Reproduce the exact measured candidate

Pin the exact measured optimization commit and its exact PR #25 reference. Both arms use the public API and the same reference-built native core. The reference coordinator option executes the original PR #25 worker from its own worktree.

```bash
repo_root="$PWD"
git worktree add --detach "$repo_root/.build/repro-sp26-ref" f72d1096440319a5d683dacf19b0ab498be3a372
git worktree add --detach "$repo_root/.build/repro-sp26-candidate" 39ce943a8d9e587c019d05b794bc2972e3d8d5ea
reference_root="$repo_root/.build/repro-sp26-ref"
candidate_root="$repo_root/.build/repro-sp26-candidate"
shared_build="$repo_root/.build/repro-sp26-native"
result_root="$repo_root/.build/repro-sp26-results"
mkdir -p "$result_root"
git diff f72d1096440319a5d683dacf19b0ab498be3a372 39ce943a8d9e587c019d05b794bc2972e3d8d5ea -- src include cmake CMakeLists.txt third_party
cmake -S "$reference_root" -B "$shared_build" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake --build "$shared_build" --target macore -j 8
python3.13 -m venv "$repo_root/.build/repro-sp26-old-venv"
python3.13 -m venv "$repo_root/.build/repro-sp26-new-venv"
old_python="$repo_root/.build/repro-sp26-old-venv/bin/python"
new_python="$repo_root/.build/repro-sp26-new-venv/bin/python"
"$old_python" -m pip install 'polars==1.3.0' 'pyarrow==20.0.0' 'numpy==2.5.2'
"$new_python" -m pip install 'polars==1.44.2' 'pyarrow==20.0.0' 'numpy==2.5.2'
```

The native diff must be empty. Record the source/library/archive hashes and retain the actual generated archive. These commands rebuild source-equivalent native code for reproduction; the recorded run reused the already built PR #24-origin core and its matching archive, with a separate three-tree equivalence proof. The shared benchmark core was not rebuilt for this round; the separate candidate wheel build is documented in validation. Stop other build/test workloads, then preflight both API routes symmetrically:

```bash
for startup_python in "$old_python" "$new_python"; do
  for startup_tree in "$reference_root" "$candidate_root"; do
    (cd "$startup_tree" && POLARS_MAX_THREADS=16 PYTHONNOUSERSITE=1 PYTHONPATH="$startup_tree/python" MA_LIBRARY="$shared_build/libmetalarrow.dylib" "$startup_python" -B -c 'import numpy, pyarrow, polars; from metal_arrow import prepare_polars; adapter, context = prepare_polars(); assert context.metal')
  done
done
```

Run the separate diagnostic profile first, as in the recorded formal sequence. It is not the authoritative startup comparison:

```bash
(cd "$candidate_root" && "$new_python" -B -m bench.polars_relational.startup_profile \
  --python "$old_python" --python "$new_python" \
  --build pr25 "$reference_root" "$shared_build/libmetalarrow.dylib" \
  --build direct_snapshot "$candidate_root" "$shared_build/libmetalarrow.dylib" \
  --prepare-polars pr25 --reference-worker pr25 --prepare-polars direct_snapshot \
  --blocks 3 --batches 2 --threads 16 --seed 20270206 --fact-seed 20270130 \
  --out "$result_root/profile.json.gz")
```

Then run all four end-to-end schedules sequentially, with no other heavy job. The coordinator precompiles bytecode and verifies both-wheel oracle agreement before its timed workers:

```bash
run_startup_benchmark() {
  (cd "$candidate_root" && "$new_python" -B -m bench.polars_relational.prepared_dimension \
    --python "$old_python" --python "$new_python" \
    --library "$shared_build/libmetalarrow.dylib" \
    --reference-tree "$reference_root" --reference-library "$shared_build/libmetalarrow.dylib" \
    --reference-label pr25 --reference-prepare-polars --prepare-polars \
    --fact-import direct --threads 16 --host 'reproduction host' \
    --size "$1" --batches "$2" --blocks "$3" --seed "$4" --fact-seed "$5" \
    --out "$result_root/$6.json.gz")
}
run_startup_benchmark 1M 16 20 20270202 20270130 1m
run_startup_benchmark 16M 8 20 20270203 20270130 16m
run_startup_benchmark 1M 16 10 20270204 20270131 1m-confirmation
run_startup_benchmark 16M 8 10 20270205 20270131 16m-confirmation
```

The evidence bundle retains executed orchestration, source snapshots, oracle producer and independent audits. Relocate their explicitly recorded local path constants when replaying elsewhere. Confirm every output and all prefixes, and check source/core/archive identities before and after. This reproduction uses the explicit `MA_LIBRARY` route that was measured; installed/default path resolution has different work and requires its own performance measurement.


## Raw results and evidence


- [1m raw matrix](m4-max-2026-11-07-startup-binding-1m.json.gz)

- [16m raw matrix](m4-max-2026-11-07-startup-binding-16m.json.gz)

- [1m-confirmation raw matrix](m4-max-2026-11-07-startup-binding-1m-confirmation.json.gz)

- [16m-confirmation raw matrix](m4-max-2026-11-07-startup-binding-16m-confirmation.json.gz)

- [phase profile](m4-max-2026-11-07-startup-binding-profile.json.gz)

- [predeclared performance policy](m4-max-2026-11-07-startup-binding-policy.json)

- [four-check retention evaluation and reliability](m4-max-2026-11-07-startup-binding-evaluation.json)

- [independent all-prefix audit](m4-max-2026-11-07-startup-binding-audit-summary.json)

- [diagnostic medians](m4-max-2026-11-07-startup-binding-profile-summary.json)

- [reused PR24-origin native build](m4-max-2026-11-07-startup-binding-reference-build.json)

- [shared native equivalence proof](m4-max-2026-11-07-startup-binding-native-equivalence.json)

- [correctness and packaging validation](m4-max-2026-11-07-startup-binding-validation.json)

- [symmetric preflights](m4-max-2026-11-07-startup-binding-preflight.json)

- [before/after identities](m4-max-2026-11-07-startup-binding-identities.json)

- [executed audit/oracle/method sources](m4-max-2026-11-07-startup-binding-audit-evidence.json.gz)

- [1m frozen oracle](m4-max-2026-11-07-startup-binding-oracle-1m.json.gz)

- [16m frozen oracle](m4-max-2026-11-07-startup-binding-oracle-16m.json.gz)

- [1m-confirmation frozen oracle](m4-max-2026-11-07-startup-binding-oracle-1m-confirmation.json.gz)

- [16m-confirmation frozen oracle](m4-max-2026-11-07-startup-binding-oracle-16m-confirmation.json.gz)

- [single bounded screen](m4-max-2026-11-07-startup-binding-screen.json.gz)

- [screen source/provenance snapshots](m4-max-2026-11-07-startup-binding-screen-manifest.json.gz)

- [independent screen audit](m4-max-2026-11-07-startup-binding-screen-audit.json)

- [reference-only cProfile diagnostic](m4-max-2026-11-07-startup-binding-prebegin-cprofile.json.gz)

- [diagnostic attribution analysis](m4-max-2026-11-07-startup-binding-prebegin-analysis.json)

- [existing suite regressions](m4-max-2026-11-07-startup-binding-regressions.json)

- [new wheel checks](m4-max-2026-11-07-startup-binding-wheel-smoke.json)

- [independent root recomputation](m4-max-2026-11-07-startup-binding-independent-summary.json)

- [independent native-agent raw checks](m4-max-2026-11-07-startup-binding-independent-e2e-check.json)
