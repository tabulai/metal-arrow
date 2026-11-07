# Reduce Polars startup overhead


Reduced the measured public `prepare_polars()` startup overhead against exact PR #24. **All four predeclared 1M startup checks pass**, and startup medians also improve in every 16M cell: **0.101–0.219 ms saved across all eight version/schedule cells**. The optimization is retained with the same public API and native ownership/cleanup contract.

Both Polars 1.3.0 and 1.44.2 retain the measured crossover at **three fresh 1M frames and one 16M frame**, including startup, dimension preparation and every fresh fact import. PR #24 reaches the same crossovers. Both implementations win against stock in **59/60** matched 1M blocks at frame three, with every individual cell meeting the sustained ≥90% rule; this round does not establish improved crossover reliability.

Complete first-result performance remains mixed: **four of eight first-result medians regress**, including both 1M confirmation cells, and two final-prefix medians regress. Those outcomes were deliberately outside the startup-only retention gate and are disclosed below. This is a small startup improvement, not a whole-query non-regression or kernel-throughput claim.

The measured implementation moves typed FFI preparation before the native wait and avoids unnecessary fallback-path resolution when `MA_LIBRARY` is set. The timing measures these changes together; installed/default library lookup still resolves once and has no separate performance claim here. Both arms use the identical PR #24 native core and pipeline archive. All **4,320** formal end-to-end outputs, **48** phase outputs and **72** bounded-screen outputs passed independent checks. All 96 formal cumulative-prefix rows follow.


## Prespecified startup retention checks


All four strict uninstrumented 1M startup comparisons pass. The tested ownership, cleanup and fallback contracts remain intact; the optimization is retained. This gate does not assert first-result or whole-query non-regression.


| Cell | PR24 startup | Optimized startup | Δ medians | Median paired Δ | Startup wins PR24 | Strict comparison |
| --- | --- | --- | --- | --- | --- | --- |
| 1m/1.3.0 | 8.904 | 8.764 | -0.140 | -0.230 | 18/20 | Pass |
| 1m/1.44.2 | 8.900 | 8.730 | -0.169 | -0.189 | 15/20 | Pass |
| 1m-confirmation/1.3.0 | 9.264 | 9.045 | -0.219 | -0.255 | 8/10 | Pass |
| 1m-confirmation/1.44.2 | 9.233 | 9.029 | -0.204 | -0.205 | 8/10 | Pass |


## First result and startup cost


Times are milliseconds. Every first result includes adapter/API startup, dimension preparation, the first fact import, execution and sorted materialization. Δ is optimized median minus PR #24 median; the paired median is the median of within-block differences. Negative values favor the optimization.


| Schedule | Polars | Stock first | PR24 first | Optimized first | Δ medians | Median paired Δ | Optimized wins PR24 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1m | 1.3.0 | 8.113 | 16.315 | 16.236 | -0.079 | -0.130 | 13/20 |
| 1m | 1.44.2 | 7.868 | 16.828 | 16.524 | -0.304 | -0.279 | 14/20 |
| 16m | 1.3.0 | 141.327 | 36.300 | 36.876 | 0.576 | 0.083 | 10/20 |
| 16m | 1.44.2 | 112.770 | 36.363 | 36.234 | -0.129 | 0.228 | 9/20 |
| 1m-confirmation | 1.3.0 | 8.261 | 16.715 | 16.747 | 0.032 | -0.059 | 5/10 |
| 1m-confirmation | 1.44.2 | 7.887 | 16.814 | 17.161 | 0.346 | -0.192 | 7/10 |
| 16m-confirmation | 1.3.0 | 142.642 | 36.242 | 35.968 | -0.274 | -0.446 | 7/10 |
| 16m-confirmation | 1.44.2 | 114.408 | 36.097 | 36.506 | 0.409 | 0.344 | 3/10 |


## Three-frame reliability


The predeclared rule requires at least 90% matched-block stock wins at frame three and every later prefix, separately for all four 1M cells. Thresholds below are the first prefix satisfying that sustained rule; a missing threshold means it was not reached within the measured frames. The rule is an empirical frequency, not a confidence bound.


| Schedule | Polars | PR24 frame-3 ms | Optimized frame-3 ms | PR24 frame-3 wins | Optimized frame-3 wins | PR24 sustained ≥90% | Optimized sustained ≥90% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1m | 1.3.0 | 18.548 | 18.501 | 19/20 | 20/20 | 3 | 3 |
| 1m | 1.44.2 | 18.905 | 18.739 | 20/20 | 20/20 | 3 | 3 |
| 1m-confirmation | 1.3.0 | 18.888 | 18.940 | 10/10 | 10/10 | 3 | 3 |
| 1m-confirmation | 1.44.2 | 19.141 | 19.399 | 10/10 | 9/10 | 3 | 3 |


## Preparation, subsequent queries and final cumulative time


The subsequent-query statistic is the median across processes of each process’s median query time after its first result. Startup and preparation are shown separately, but all remain in the cumulative total. This optimization does not change the relational query kernel; the later differences are reported without inferring an established throughput gain.


| Schedule | Polars | PR24 startup | Optimized startup | PR24 prepare | Optimized prepare | PR24 later query | Optimized later query | PR24 final prefix | Optimized final prefix | Optimized final wins PR24 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1m | 1.3.0 | 8.904 | 8.764 | 5.419 | 5.388 | 1.021 | 0.918 | 31.185 | 30.486 | 14/20 |
| 1m | 1.44.2 | 8.900 | 8.730 | 5.431 | 5.326 | 0.973 | 0.963 | 31.349 | 31.216 | 11/20 |
| 16m | 1.3.0 | 9.204 | 9.030 | 8.073 | 7.964 | 6.280 | 6.178 | 82.198 | 81.747 | 10/20 |
| 16m | 1.44.2 | 9.201 | 9.069 | 8.067 | 8.056 | 6.298 | 6.257 | 82.337 | 82.303 | 11/20 |
| 1m-confirmation | 1.3.0 | 9.264 | 9.045 | 5.338 | 5.623 | 0.905 | 0.975 | 31.134 | 31.208 | 5/10 |
| 1m-confirmation | 1.44.2 | 9.233 | 9.029 | 5.288 | 5.511 | 1.003 | 0.866 | 31.944 | 31.366 | 7/10 |
| 16m-confirmation | 1.3.0 | 9.260 | 9.159 | 8.076 | 7.840 | 6.251 | 6.310 | 82.705 | 81.150 | 6/10 |
| 16m-confirmation | 1.44.2 | 9.229 | 9.112 | 8.171 | 8.128 | 6.185 | 6.426 | 81.546 | 82.158 | 3/10 |


Observed median regressions versus PR #24: 16m / Polars 1.3.0 first result: 36.300 → 36.876 ms (+1.59%); 1m-confirmation / Polars 1.3.0 first result: 16.715 → 16.747 ms (+0.19%); 1m-confirmation / Polars 1.3.0 final cumulative result: 31.134 → 31.208 ms (+0.24%); 1m-confirmation / Polars 1.44.2 first result: 16.814 → 17.161 ms (+2.06%); 16m-confirmation / Polars 1.44.2 first result: 36.097 → 36.506 ms (+1.13%); 16m-confirmation / Polars 1.44.2 final cumulative result: 81.546 → 82.158 ms (+0.75%).


## Diagnostic startup phases


The separate 48-output phase run uses the ordinary core binaries with Python hooks. Its complete startup wall includes root/API resolution, hook installation, all native start/wait/release and adapter work. It preserves PR #24’s original profiler. Subspans are nested and cannot be added as independent costs; hook/setup work can shift between phases. The uninstrumented matrix above decides performance.


| Size / Polars | PR24 startup wall | Optimized startup wall | PR24 first-result wall | Optimized first-result wall | PR24 hook setup | Optimized hook setup | PR24 inter-stage gap | Optimized inter-stage gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1M/1.3.0 | 9.019 | 8.684 | 16.815 | 16.075 | 0.026 | 0.030 | 0.114 | 0.115 |
| 1M/1.44.2 | 8.807 | 8.638 | 16.761 | 17.111 | 0.026 | 0.028 | 0.102 | 0.114 |
| 16M/1.3.0 | 8.970 | 8.877 | 32.691 | 32.894 | 0.028 | 0.029 | 0.107 | 0.110 |
| 16M/1.44.2 | 8.952 | 8.733 | 32.639 | 32.538 | 0.028 | 0.030 | 0.110 | 0.114 |


| Size / Polars | PR24 API resolution | Optimized API resolution | Typed FFI before wait | PR24 post-wait context | Optimized post-wait context | Optimized wait | Dispose |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1M/1.3.0 | 0.255 | 0.191 | 0.120 | 0.169 | 0.036 | 4.279 | 0.005 |
| 1M/1.44.2 | 0.270 | 0.214 | 0.128 | 0.171 | 0.040 | 5.599 | 0.006 |
| 16M/1.3.0 | 0.319 | 0.235 | 0.116 | 0.162 | 0.033 | 4.277 | 0.004 |
| 16M/1.44.2 | 0.317 | 0.254 | 0.129 | 0.183 | 0.039 | 5.358 | 0.006 |


Every candidate diagnostic sample records successful native API availability, begin and wait, followed by token disposal before shared-context publication and the end of startup. The diagnostics bracket the opportunity for native work to overlap caller imports; they do not directly measure the native worker’s CPU execution interval. A small wait or ordinary-context interval alone does not prove that device initialization became cheaper. Typed FFI construction now occurs before waiting, and final context publication reuses the prepared wrapper. The post-wait reduction represents relocated work, not omitted work. Deferred path resolution is also part of the combined implementation.


## Bounded screen and attribution

The one predeclared candidate screen used previously exercised fact seed 20270110, two 1M frames, six blocks per version and order seed 20270117. It ran stock plus both public APIs with the shared PR #24 core; all 72 outputs, schedules, copy/dispatch receipts and source/policy guards passed independent checks. It did not use either fresh formal fact bank and did not select another variant after seeing results.

| Polars | PR24 startup median | Candidate startup median | Difference of medians | Median paired difference | Candidate startup wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 8.526 ms | 8.552 ms | +0.027 ms | −0.089 ms | 4/6 |
| 1.44.2 | 8.599 ms | 8.390 ms | −0.209 ms | −0.155 ms | 5/6 |

The screen was mixed. Old-Polars first-result medians improved from 16.432 to 16.193 ms but only three of six paired results won; current-Polars first results regressed from 16.299 to 16.510 ms, with one of six wins. Marginal median ordering and paired differences need not agree. These six-block observations did not replace the four-cell held-out startup retention rule.

A separate six-process reference-only cProfile diagnostic attributed about 0.125 ms of roughly 0.23–0.24 ms instrumented post-wait context work to typed signature metadata construction. It is an attribution diagnostic with profiler overhead, not an end-to-end saving estimate. The implementation also changes fallback-path resolution, so the formal combined result cannot isolate the effect of metadata scheduling alone.


## Measurement and policy

The exact reference is the PR #24 public `prepare_polars()` API at `05d5bdc341edc759c588707f8138db1fd1ead14e`. The measured candidate is `4dc999b06bc2f48150278c902c1afd5b6f9db8ce`. Reference samples execute that commit's original prepared/profile worker from its own worktree, with its original `direct_snapshot` worker mode recorded under the coordinator label `pr24`. This round does not compare against the PR #23 Python-thread prototype or an ordinary synchronous import path. Both arms call the same public API inside the complete startup timer.

The measured implementation combines two changes. It constructs typed FFI metadata after importing the adapter and before waiting for the native-owned probe, then passes the already prepared wrapper to final context publication. It also defers fallback library-path resolution until after environment overrides are checked and resolves the fallback root only once. The benchmark selects its native core explicitly with `MA_LIBRARY`: this route avoids both eager path resolutions present in PR #24. Installed/default lookup still performs one resolution. The measured total difference therefore cannot be attributed solely to FFI scheduling, and the same numerical saving is not promised for every library-lookup mode.

The native binary, device-probe ownership, kernels and pipeline archive are unchanged. Both arms use the same freshly built exact-PR #24 core. The immutable origin receipt remains pinned to PR #24; a separate native-equivalence proof checks every recorded native/CMake/header/vendor input against both frozen git trees and both worktrees. It also verifies the shared library and naturally generated/selected archive. Reusing this core is explicit; no candidate native rebuild or native performance change is claimed.

Before the single candidate screen, the retention rule was fixed to **four strict comparisons**: uninstrumented `startup_ms` median must be lower than PR #24 for both Polars versions in both 1M primary and confirmation schedules. All four must pass, alongside safety/correctness tests and preserved ownership/cleanup/fallback contracts. No tolerance or post-hoc criterion adjustment is allowed. A first-result non-regression gate was deliberately excluded before screening because the expected sub-millisecond startup change is smaller than dimension/query variation. All eight first-result comparisons, all four 16M startup comparisons, later-query costs, every prefix regression and all paired-win vectors are reported independently. Passing this startup rule does not establish whole-query non-regression.

The separate crossover rule requires at least 90% matched-block stock wins from frame three through every later measured prefix, in each of the four 1M version/schedule cells. PR #24 is evaluated by the identical rule. This is an empirical frequency, not a confidence bound; a pooled success count cannot replace the per-cell rule. Equal crossover thresholds do not establish improved reliability.

The complete timer starts before root/API imports and includes core loading, native begin, caller-side adapter import, typed FFI construction, wait/join/disposal, and final shared-context publication. Dimension import/indexing, each fresh fact snapshot, GPU submission and waiting, export and sorted materialization remain in every cumulative result. No startup work starts before timing or remains outstanding when startup completes. Polars, PyArrow and NumPy are already loaded while generating existing input frames equally for all arms; this measures adapter/API startup on existing frames, not interpreter/dependency startup. Input generation, independent oracle computation and post-timing result checks are excluded equally. Dimension-handle close follows the last result and is reported separately.

Four fresh independent NumPy oracle banks were generated using exact PR #24 fixture/oracle code and cross-checked on both Polars wheels before formal timing. The frozen first frame stays identical to published PR #24. Every later input and expected result differs from previous banks and the other fresh schedule. Primary later-fact seed is 20270120; confirmation is 20270121. Order seeds 20270122, 20270123, 20270124 and 20270125 select 1M primary, 16M primary, 1M confirmation and 16M confirmation respectively.

Polars 1.3.0 and 1.44.2 use 16 threads. Primary schedules have 20 randomized matched blocks per version; confirmation schedules have 10. Within each block, stock, PR #24 and candidate run sequentially in fresh processes. There are 16 fresh fact frames per 1M process and eight per 16M process: 360 processes, 4,320 ordered outputs and 96 cumulative-prefix rows. Audits preserve all 129 groups including null region, row/non-null counts and sums, and verify copy/dispatch receipts, schedule ordering, source/core identities and cumulative arithmetic.

After correctness/build work stops, four symmetric bounded fresh-process preflights exercise both actual API routes on both wheels. Bytecode, oracle and build work finish before timing. First-ever OS signature validation is excluded symmetrically; OS, Metal and persistent disk caches are not evicted. This is fresh-process first-use adapter/import timing on this host, not a reboot-cold claim. Performance jobs ran in one exclusive slot with other heavy workloads stopped. Source/HEAD, shared-core/archive, native-equivalence proof, policy, banks and scripts remain fixed through the complete run, with before/after identity checks.

The diagnostic phase run uses three blocks, two frames, both sizes and both wheels: 24 processes and 48 outputs, schedule seed 20270126 and the primary fact seed. The frozen reference profiler records its six private API spans; the candidate additionally records `_prepare_library` between adapter import and wait. All phases and setup overhead remain inside full startup/cold walls. Nested spans cannot be added as independent costs or substituted for authoritative uninstrumented startup. No native worker/device start/end intervals are instrumented in this round, so the phase data describe host-side scheduling and waiting, not a measured reduction in device initialization or an exact native-overlap duration.


## Environment and identities


| Item | Measured value |
| --- | --- |
| Hardware | Apple M4 Max, 128 GiB |
| Platform | macOS-26.6.2-arm64-arm-64bit-Mach-O |
| Reference commit | `05d5bdc341edc759c588707f8138db1fd1ead14e` |
| Measured API commit | `4dc999b06bc2f48150278c902c1afd5b6f9db8ce` |
| Shared PR24-origin core SHA-256 | b48dad2fd0b7e50e87b9f6a954dd185133c70572a5698bc24899e2590fd7d220 |
| Pipeline archive SHA-256 | 0d4fb791a0e8a8d83ae6ed063bb17a3c3a33c80a4c9c597ba8f4eeb136304d96 |
| Compiler | Apple clang version 21.0.0 (clang-2100.0.123.102) |
| Deployment target | 15.0 |
| Polars 1.3.0 environment | python=3.13.3; polars=1.3.0; numpy=2.5.2; pyarrow=20.0.0; index_type=UInt32; threads=16 |
| Polars 1.44.2 environment | python=3.13.3; polars=1.44.2; numpy=2.5.2; pyarrow=20.0.0; index_type=UInt32; threads=16 |


Exact installed wheel RECORD hashes are retained in every raw matrix and frozen oracle bank.


## Validation scope

The measured candidate passed the focused and broad correctness checks recorded in the validation manifest:

- Polars Metal: 100/100 tests on both 1.3.0 and 1.44.2, including 17 startup test methods. CPU ran 85 tests per version with 17 expected skips.
- Six focused typed-FFI/path tests passed. The 17 startup tests also passed on both wheels against the older native library, exercising compatibility fallback.
- Python S1: 213 tests per backend, with two Metal skips and 42 CPU skips. Pandas: 65 tests per backend, with one CPU skip and none on Metal.
- The newly built candidate wheel's Python sources match the frozen implementation, and its public API/query path passed on both Polars versions. Its separately built packaged native binary is identified independently from the shared benchmark core.
- Correctness-only harness smokes verified 12 prepared outputs and eight phase outputs using both public APIs and the shared reference core.

There was **no new native CTest run**. Native code and all recorded inputs are unchanged from PR #24. The native-equivalence proof explicitly reuses the earlier Metal 45-test and CPU 24-test receipts, checks the 211 shared-build source inputs and 242 prior native/test inputs against the frozen commits, and confirms the reused CPU artifact. The fresh common Metal build naturally reproduces `b48dad2fd0b7e50e87b9f6a954dd185133c70572a5698bc24899e2590fd7d220` and the same `0d4fb791...` pipeline archive without replacement; its origin remains PR #24.

The moved metadata construction remains within the existing native-token cleanup scope and before final context publication. Import/metadata failure, interruption cleanup, repeated/concurrent calls, fallback and selected-library ownership remain covered. Actual SIGINT delivery is tested at selected boundaries; scheduled-wait tests do not establish that a signal arrived inside a particular native call. Arbitrary asynchronous exception injection and process termination remain outside recoverable cancellation guarantees. Neither the API nor this change forcibly cancels a driver operation. Installed/default library lookup still resolves its fallback path once, so its numerical performance is not established by the explicit-override benchmark.


## Every cumulative prefix


All 96 rows are included. Each time is a marginal median in milliseconds. Win counts compare matched blocks; PR24/stock is evaluated independently of API/stock. Marginal-median ordering and paired-win rates can disagree.


### 1m, Polars 1.3.0


| Frames | Stock | PR24 API | Optimized API | Optimized wins stock | Optimized wins PR24 | PR24 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 8.113 | 16.315 | 16.236 | 0/20 | 13/20 | 0/20 |
| 2 | 14.491 | 17.526 | 17.444 | 0/20 | 12/20 | 0/20 |
| 3 | 20.288 | 18.548 | 18.501 | 20/20 | 11/20 | 19/20 |
| 4 | 26.294 | 19.515 | 19.421 | 20/20 | 10/20 | 20/20 |
| 5 | 32.256 | 20.410 | 20.327 | 20/20 | 10/20 | 20/20 |
| 6 | 38.004 | 21.386 | 21.339 | 20/20 | 10/20 | 20/20 |
| 7 | 44.022 | 22.269 | 22.148 | 20/20 | 10/20 | 20/20 |
| 8 | 49.659 | 23.344 | 23.089 | 20/20 | 13/20 | 20/20 |
| 9 | 55.563 | 24.397 | 24.148 | 20/20 | 12/20 | 20/20 |
| 10 | 61.416 | 25.259 | 25.263 | 20/20 | 14/20 | 20/20 |
| 11 | 67.593 | 26.385 | 26.147 | 20/20 | 14/20 | 20/20 |
| 12 | 73.435 | 27.494 | 27.156 | 20/20 | 14/20 | 20/20 |
| 13 | 79.040 | 28.412 | 28.135 | 20/20 | 15/20 | 20/20 |
| 14 | 84.741 | 29.324 | 28.855 | 20/20 | 14/20 | 20/20 |
| 15 | 90.660 | 30.319 | 29.752 | 20/20 | 13/20 | 20/20 |
| 16 | 96.310 | 31.185 | 30.486 | 20/20 | 14/20 | 20/20 |


### 1m, Polars 1.44.2


| Frames | Stock | PR24 API | Optimized API | Optimized wins stock | Optimized wins PR24 | PR24 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 7.868 | 16.828 | 16.524 | 0/20 | 14/20 | 0/20 |
| 2 | 14.325 | 17.892 | 17.732 | 1/20 | 12/20 | 1/20 |
| 3 | 20.285 | 18.905 | 18.739 | 20/20 | 13/20 | 20/20 |
| 4 | 26.150 | 19.940 | 19.687 | 20/20 | 14/20 | 20/20 |
| 5 | 31.893 | 20.913 | 20.712 | 20/20 | 12/20 | 20/20 |
| 6 | 37.686 | 21.909 | 21.684 | 20/20 | 13/20 | 20/20 |
| 7 | 43.406 | 22.803 | 22.675 | 20/20 | 11/20 | 20/20 |
| 8 | 49.266 | 23.763 | 23.622 | 20/20 | 14/20 | 20/20 |
| 9 | 55.031 | 24.879 | 24.611 | 20/20 | 14/20 | 20/20 |
| 10 | 60.755 | 25.960 | 25.517 | 20/20 | 14/20 | 20/20 |
| 11 | 66.466 | 26.990 | 26.504 | 20/20 | 15/20 | 20/20 |
| 12 | 72.279 | 27.976 | 27.398 | 20/20 | 15/20 | 20/20 |
| 13 | 78.100 | 28.824 | 28.319 | 20/20 | 14/20 | 20/20 |
| 14 | 83.760 | 29.630 | 29.456 | 20/20 | 13/20 | 20/20 |
| 15 | 89.610 | 30.476 | 30.343 | 20/20 | 13/20 | 20/20 |
| 16 | 95.170 | 31.349 | 31.216 | 20/20 | 11/20 | 20/20 |


### 16m, Polars 1.3.0


| Frames | Stock | PR24 API | Optimized API | Optimized wins stock | Optimized wins PR24 | PR24 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 141.327 | 36.300 | 36.876 | 20/20 | 10/20 | 20/20 |
| 2 | 267.513 | 44.176 | 44.672 | 20/20 | 10/20 | 20/20 |
| 3 | 394.622 | 49.851 | 50.334 | 20/20 | 11/20 | 20/20 |
| 4 | 525.215 | 55.688 | 56.537 | 20/20 | 9/20 | 20/20 |
| 5 | 656.846 | 61.704 | 62.317 | 20/20 | 9/20 | 20/20 |
| 6 | 791.351 | 67.482 | 67.597 | 20/20 | 10/20 | 20/20 |
| 7 | 926.602 | 74.565 | 74.027 | 20/20 | 11/20 | 20/20 |
| 8 | 1069.898 | 82.198 | 81.747 | 20/20 | 10/20 | 20/20 |


### 16m, Polars 1.44.2


| Frames | Stock | PR24 API | Optimized API | Optimized wins stock | Optimized wins PR24 | PR24 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 112.770 | 36.363 | 36.234 | 20/20 | 9/20 | 20/20 |
| 2 | 217.309 | 44.092 | 43.918 | 20/20 | 9/20 | 20/20 |
| 3 | 318.372 | 50.019 | 49.479 | 20/20 | 12/20 | 20/20 |
| 4 | 422.731 | 55.660 | 55.660 | 20/20 | 11/20 | 20/20 |
| 5 | 528.229 | 61.722 | 62.171 | 20/20 | 10/20 | 20/20 |
| 6 | 634.211 | 67.778 | 68.166 | 20/20 | 9/20 | 20/20 |
| 7 | 740.159 | 74.728 | 74.948 | 20/20 | 11/20 | 20/20 |
| 8 | 851.071 | 82.337 | 82.303 | 20/20 | 11/20 | 20/20 |


### 1m-confirmation, Polars 1.3.0


| Frames | Stock | PR24 API | Optimized API | Optimized wins stock | Optimized wins PR24 | PR24 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 8.261 | 16.715 | 16.747 | 0/10 | 5/10 | 0/10 |
| 2 | 14.887 | 17.887 | 17.747 | 0/10 | 6/10 | 0/10 |
| 3 | 20.911 | 18.888 | 18.940 | 10/10 | 6/10 | 10/10 |
| 4 | 27.043 | 19.920 | 19.897 | 10/10 | 6/10 | 10/10 |
| 5 | 33.019 | 20.871 | 20.751 | 10/10 | 5/10 | 10/10 |
| 6 | 39.110 | 21.927 | 21.700 | 10/10 | 6/10 | 10/10 |
| 7 | 44.897 | 22.960 | 22.695 | 10/10 | 7/10 | 10/10 |
| 8 | 50.977 | 23.742 | 23.593 | 10/10 | 6/10 | 10/10 |
| 9 | 56.898 | 24.538 | 24.432 | 10/10 | 6/10 | 10/10 |
| 10 | 63.184 | 25.324 | 25.308 | 10/10 | 6/10 | 10/10 |
| 11 | 68.874 | 26.235 | 26.228 | 10/10 | 6/10 | 10/10 |
| 12 | 74.653 | 27.288 | 27.329 | 10/10 | 7/10 | 10/10 |
| 13 | 80.566 | 28.447 | 28.380 | 10/10 | 7/10 | 10/10 |
| 14 | 86.268 | 29.381 | 29.378 | 10/10 | 7/10 | 10/10 |
| 15 | 92.223 | 30.264 | 30.187 | 10/10 | 6/10 | 10/10 |
| 16 | 98.307 | 31.134 | 31.208 | 10/10 | 5/10 | 10/10 |


### 1m-confirmation, Polars 1.44.2


| Frames | Stock | PR24 API | Optimized API | Optimized wins stock | Optimized wins PR24 | PR24 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 7.887 | 16.814 | 17.161 | 0/10 | 7/10 | 0/10 |
| 2 | 14.233 | 17.947 | 18.528 | 1/10 | 4/10 | 1/10 |
| 3 | 20.457 | 19.141 | 19.399 | 9/10 | 6/10 | 10/10 |
| 4 | 26.419 | 20.337 | 20.304 | 10/10 | 6/10 | 10/10 |
| 5 | 32.418 | 21.320 | 21.125 | 10/10 | 7/10 | 10/10 |
| 6 | 38.298 | 22.476 | 22.036 | 10/10 | 8/10 | 10/10 |
| 7 | 43.972 | 23.607 | 22.782 | 10/10 | 7/10 | 10/10 |
| 8 | 50.087 | 24.334 | 23.922 | 10/10 | 6/10 | 10/10 |
| 9 | 55.895 | 25.110 | 24.933 | 10/10 | 6/10 | 10/10 |
| 10 | 61.684 | 26.151 | 26.008 | 10/10 | 6/10 | 10/10 |
| 11 | 67.447 | 27.027 | 27.069 | 10/10 | 5/10 | 10/10 |
| 12 | 73.096 | 27.951 | 27.861 | 10/10 | 5/10 | 10/10 |
| 13 | 79.103 | 29.070 | 28.647 | 10/10 | 7/10 | 10/10 |
| 14 | 84.799 | 30.010 | 29.535 | 10/10 | 6/10 | 10/10 |
| 15 | 90.692 | 30.868 | 30.289 | 10/10 | 7/10 | 10/10 |
| 16 | 96.530 | 31.944 | 31.366 | 10/10 | 7/10 | 10/10 |


### 16m-confirmation, Polars 1.3.0


| Frames | Stock | PR24 API | Optimized API | Optimized wins stock | Optimized wins PR24 | PR24 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 142.642 | 36.242 | 35.968 | 10/10 | 7/10 | 10/10 |
| 2 | 270.357 | 44.349 | 43.758 | 10/10 | 7/10 | 10/10 |
| 3 | 400.955 | 49.881 | 49.305 | 10/10 | 6/10 | 10/10 |
| 4 | 530.161 | 56.070 | 55.390 | 10/10 | 7/10 | 10/10 |
| 5 | 663.480 | 62.833 | 61.316 | 10/10 | 7/10 | 10/10 |
| 6 | 796.779 | 69.138 | 66.663 | 10/10 | 8/10 | 10/10 |
| 7 | 933.195 | 75.321 | 73.145 | 10/10 | 7/10 | 10/10 |
| 8 | 1078.568 | 82.705 | 81.150 | 10/10 | 6/10 | 10/10 |


### 16m-confirmation, Polars 1.44.2


| Frames | Stock | PR24 API | Optimized API | Optimized wins stock | Optimized wins PR24 | PR24 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 114.408 | 36.097 | 36.506 | 10/10 | 3/10 | 10/10 |
| 2 | 217.727 | 43.788 | 44.433 | 10/10 | 3/10 | 10/10 |
| 3 | 321.580 | 49.679 | 49.924 | 10/10 | 2/10 | 10/10 |
| 4 | 427.159 | 55.889 | 55.683 | 10/10 | 4/10 | 10/10 |
| 5 | 531.771 | 61.962 | 62.142 | 10/10 | 2/10 | 10/10 |
| 6 | 635.832 | 68.165 | 68.623 | 10/10 | 2/10 | 10/10 |
| 7 | 739.810 | 74.256 | 75.012 | 10/10 | 3/10 | 10/10 |
| 8 | 851.559 | 81.546 | 82.158 | 10/10 | 3/10 | 10/10 |


## Reproduce the exact measured candidate

Pin the retained measured optimization commit and its exact PR #24 reference. Both arms use the public API and the same reference-built native core. The reference coordinator option executes the original PR #24 worker from its own worktree.

```bash
repo_root="$PWD"
git worktree add --detach "$repo_root/.build/repro-so-ref" 05d5bdc341edc759c588707f8138db1fd1ead14e
git worktree add --detach "$repo_root/.build/repro-so-candidate" 4dc999b06bc2f48150278c902c1afd5b6f9db8ce
reference_root="$repo_root/.build/repro-so-ref"
candidate_root="$repo_root/.build/repro-so-candidate"
shared_build="$repo_root/.build/repro-so-native"
result_root="$repo_root/.build/repro-so-results"
mkdir -p "$result_root"
git diff 05d5bdc341edc759c588707f8138db1fd1ead14e 4dc999b06bc2f48150278c902c1afd5b6f9db8ce -- src include cmake CMakeLists.txt third_party
cmake -S "$reference_root" -B "$shared_build" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake --build "$shared_build" --target macore -j 8
python3.13 -m venv "$repo_root/.build/repro-so-old-venv"
python3.13 -m venv "$repo_root/.build/repro-so-new-venv"
old_python="$repo_root/.build/repro-so-old-venv/bin/python"
new_python="$repo_root/.build/repro-so-new-venv/bin/python"
"$old_python" -m pip install 'polars==1.3.0' 'pyarrow==20.0.0' 'numpy==2.5.2'
"$new_python" -m pip install 'polars==1.44.2' 'pyarrow==20.0.0' 'numpy==2.5.2'
```

The native diff must be empty. Record the source/library/archive hashes and retain the actual generated archive; the recorded run used naturally reproduced identical bytes, without substitution. Stop other build/test workloads, then preflight both API routes symmetrically:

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
  --build pr24 "$reference_root" "$shared_build/libmetalarrow.dylib" \
  --build direct_snapshot "$candidate_root" "$shared_build/libmetalarrow.dylib" \
  --prepare-polars pr24 --reference-worker pr24 --prepare-polars direct_snapshot \
  --blocks 3 --batches 2 --threads 16 --seed 20270126 --fact-seed 20270120 \
  --out "$result_root/profile.json.gz")
```

Then run all four end-to-end schedules sequentially, with no other heavy job. The coordinator precompiles bytecode and verifies both-wheel oracle agreement before its timed workers:

```bash
run_startup_benchmark() {
  (cd "$candidate_root" && "$new_python" -B -m bench.polars_relational.prepared_dimension \
    --python "$old_python" --python "$new_python" \
    --library "$shared_build/libmetalarrow.dylib" \
    --reference-tree "$reference_root" --reference-library "$shared_build/libmetalarrow.dylib" \
    --reference-label pr24 --reference-prepare-polars --prepare-polars \
    --fact-import direct --threads 16 --host 'reproduction host' \
    --size "$1" --batches "$2" --blocks "$3" --seed "$4" --fact-seed "$5" \
    --out "$result_root/$6.json.gz")
}
run_startup_benchmark 1M 16 20 20270122 20270120 1m
run_startup_benchmark 16M 8 20 20270123 20270120 16m
run_startup_benchmark 1M 16 10 20270124 20270121 1m-confirmation
run_startup_benchmark 16M 8 10 20270125 20270121 16m-confirmation
```

The evidence bundle retains executed orchestration, source snapshots, oracle producer and independent audits. Relocate their explicitly recorded local path constants when replaying elsewhere. Confirm every output and all prefixes, and check source/core/archive identities before and after. This reproduction uses the explicit `MA_LIBRARY` route that was measured; installed/default path resolution has different work and requires its own performance measurement.


## Raw results and evidence


- [1m raw matrix](m4-max-2026-11-07-startup-overhead-1m.json.gz)

- [16m raw matrix](m4-max-2026-11-07-startup-overhead-16m.json.gz)

- [1m-confirmation raw matrix](m4-max-2026-11-07-startup-overhead-1m-confirmation.json.gz)

- [16m-confirmation raw matrix](m4-max-2026-11-07-startup-overhead-16m-confirmation.json.gz)

- [phase profile](m4-max-2026-11-07-startup-overhead-profile.json.gz)

- [predeclared performance policy](m4-max-2026-11-07-startup-overhead-policy.json)

- [four-check retention evaluation and reliability](m4-max-2026-11-07-startup-overhead-evaluation.json)

- [independent all-prefix audit](m4-max-2026-11-07-startup-overhead-audit-summary.json)

- [diagnostic medians](m4-max-2026-11-07-startup-overhead-profile-summary.json)

- [exact PR24 build](m4-max-2026-11-07-startup-overhead-reference-build.json)

- [shared native equivalence proof](m4-max-2026-11-07-startup-overhead-native-equivalence.json)

- [correctness and packaging validation](m4-max-2026-11-07-startup-overhead-validation.json)

- [symmetric preflights](m4-max-2026-11-07-startup-overhead-preflight.json)

- [before/after identities](m4-max-2026-11-07-startup-overhead-identities.json)

- [executed audit/oracle/method sources](m4-max-2026-11-07-startup-overhead-audit-evidence.json.gz)

- [1m frozen oracle](m4-max-2026-11-07-startup-overhead-oracle-1m.json.gz)

- [16m frozen oracle](m4-max-2026-11-07-startup-overhead-oracle-16m.json.gz)

- [1m-confirmation frozen oracle](m4-max-2026-11-07-startup-overhead-oracle-1m-confirmation.json.gz)

- [16m-confirmation frozen oracle](m4-max-2026-11-07-startup-overhead-oracle-16m-confirmation.json.gz)

- [single bounded screen](m4-max-2026-11-07-startup-overhead-screen.json.gz)

- [screen source/provenance snapshots](m4-max-2026-11-07-startup-overhead-screen-manifest.json.gz)

- [independent screen audit](m4-max-2026-11-07-startup-overhead-screen-audit.json)

- [reference-only cProfile diagnostic](m4-max-2026-11-07-startup-overhead-postwait-cprofile.json.gz)

- [diagnostic attribution analysis](m4-max-2026-11-07-startup-overhead-postwait-analysis.json)

- [existing suite regressions](m4-max-2026-11-07-startup-overhead-regressions.json)

- [new wheel checks](m4-max-2026-11-07-startup-overhead-wheel-smoke.json)

- [independent root recomputation](m4-max-2026-11-07-startup-overhead-independent-summary.json)

- [independent native-agent raw checks](m4-max-2026-11-07-startup-overhead-independent-e2e-check.json)
