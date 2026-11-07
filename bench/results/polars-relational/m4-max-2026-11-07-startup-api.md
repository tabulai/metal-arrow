# Production opt-in Polars startup API


Implemented the supported opt-in `from metal_arrow import prepare_polars; adapter, context = prepare_polars()` API. In the complete comparison against **PR #23's successful parallel prototype** and stock Polars, the API met the prespecified empirical crossover rule at **three fresh 1M frames and one 16M frame**, including startup, dimension preparation and every fresh fact import, on both Polars 1.3.0 and 1.44.2 in primary and confirmation schedules. PR #23 reached the same crossovers in this round.

This is an ownership and API hardening result, **not a faster-startup result**. API startup medians were **0.031–0.237 ms slower in all eight cells**. At three 1M frames the API won against stock in **58/60** matched blocks, versus **59/60** for PR #23; every individual cell met the ≥90% rule, but all four API three-frame medians were higher than the prototype's. The two primary 1M first-result medians improved by about 0.066/0.067 ms, while both confirmation medians regressed by 0.442/0.222 ms. The 16M comparisons were mixed, including a current-Polars primary first-result regression from 36.056 to 36.879 ms.

The public call owns native asynchronous initialization, imports the adapter on the caller, joins/disposes startup work before return, and reuses the selected loaded library and completed probe. Ordinary operations remain available without opting in. The predeclared policy retained API/ownership hardening independently of small performance differences and imposed no hidden noninferiority margin. All 4,320 end-to-end outputs and 48 diagnostic outputs passed independent checks; all 96 prefix rows, regressions and paired win counts follow. See the [API guide](../../../docs/polars-startup.md) for usage and lifecycle guarantees.


## First result and startup cost


Times are milliseconds. Every first result includes adapter/API startup, dimension preparation, the first fact import, GPU work and sorted materialization. Δ is API median minus PR #23 median; the paired median is the median of within-block differences. Negative values favor the API.


| Schedule | Polars | Stock first | PR23 first | API first | Δ medians | Median paired Δ | API wins PR23 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1m | 1.3.0 | 8.203 | 16.412 | 16.346 | -0.066 | -0.078 | 11/20 |
| 1m | 1.44.2 | 8.138 | 16.756 | 16.688 | -0.067 | 0.176 | 10/20 |
| 16m | 1.3.0 | 141.810 | 36.887 | 36.518 | -0.369 | -1.673 | 11/20 |
| 16m | 1.44.2 | 113.289 | 36.056 | 36.879 | 0.822 | -0.139 | 10/20 |
| 1m-confirmation | 1.3.0 | 8.301 | 16.683 | 17.126 | 0.442 | 0.489 | 3/10 |
| 1m-confirmation | 1.44.2 | 8.605 | 17.147 | 17.370 | 0.222 | 0.409 | 2/10 |
| 16m-confirmation | 1.3.0 | 144.944 | 38.813 | 37.280 | -1.533 | -0.429 | 6/10 |
| 16m-confirmation | 1.44.2 | 114.411 | 40.296 | 37.122 | -3.174 | -3.174 | 7/10 |


## Three-frame reliability


The predeclared rule requires at least 90% matched-block stock wins at frame three and every later prefix, separately for all four 1M cells. Thresholds below are the first prefix satisfying that sustained rule; a missing threshold means it was not reached within the measured frames. The rule is an empirical frequency, not a confidence bound.


| Schedule | Polars | PR23 frame-3 ms | API frame-3 ms | PR23 frame-3 wins | API frame-3 wins | PR23 sustained ≥90% | API sustained ≥90% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1m | 1.3.0 | 18.428 | 18.582 | 20/20 | 19/20 | 3 | 3 |
| 1m | 1.44.2 | 18.972 | 19.087 | 19/20 | 20/20 | 3 | 3 |
| 1m-confirmation | 1.3.0 | 19.254 | 19.354 | 10/10 | 9/10 | 3 | 3 |
| 1m-confirmation | 1.44.2 | 19.553 | 19.878 | 10/10 | 10/10 | 3 | 3 |


## Preparation, subsequent queries and final cumulative time


The subsequent-query statistic is the median across processes of each process’s median query time after its first result. Startup and preparation are shown separately, but all remain in the cumulative total. This startup API does not change the relational query kernel; report later differences without treating them as an established throughput gain.


| Schedule | Polars | PR23 startup | API startup | PR23 prepare | API prepare | PR23 later query | API later query | PR23 final prefix | API final prefix | API final wins PR23 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1m | 1.3.0 | 8.722 | 8.754 | 5.400 | 5.312 | 1.081 | 1.025 | 32.242 | 31.890 | 9/20 |
| 1m | 1.44.2 | 8.734 | 8.792 | 5.491 | 5.297 | 1.107 | 1.078 | 32.990 | 32.919 | 10/20 |
| 16m | 1.3.0 | 9.023 | 9.091 | 8.089 | 8.195 | 6.707 | 6.676 | 85.799 | 84.308 | 8/20 |
| 16m | 1.44.2 | 9.029 | 9.062 | 7.993 | 8.140 | 6.665 | 6.853 | 83.722 | 84.880 | 9/20 |
| 1m-confirmation | 1.3.0 | 9.076 | 9.168 | 5.530 | 5.464 | 1.125 | 1.078 | 33.127 | 32.831 | 5/10 |
| 1m-confirmation | 1.44.2 | 8.977 | 9.214 | 5.210 | 5.592 | 1.190 | 1.170 | 33.499 | 34.414 | 2/10 |
| 16m-confirmation | 1.3.0 | 9.166 | 9.363 | 8.239 | 8.123 | 6.614 | 6.889 | 87.445 | 87.195 | 5/10 |
| 16m-confirmation | 1.44.2 | 9.490 | 9.536 | 8.273 | 8.479 | 6.716 | 6.722 | 88.026 | 85.333 | 7/10 |


Observed median regressions versus PR #23: 16m / Polars 1.44.2 first result: 36.056 → 36.879 ms (+2.28%); 16m / Polars 1.44.2 final cumulative result: 83.722 → 84.880 ms (+1.38%); 1m-confirmation / Polars 1.3.0 first result: 16.683 → 17.126 ms (+2.65%); 1m-confirmation / Polars 1.44.2 first result: 17.147 → 17.370 ms (+1.30%); 1m-confirmation / Polars 1.44.2 final cumulative result: 33.499 → 34.414 ms (+2.73%).


## Diagnostic startup phases


The separate 48-output phase run uses the ordinary core binaries with Python hooks. Its complete startup wall includes root/API resolution, hook installation, all native start/wait/release and adapter work. It preserves PR #23’s original profiler. Subspans are nested and cannot be added as independent costs; hook/setup work can shift between phases. The uninstrumented matrix above decides performance.


| Size / Polars | PR23 startup wall | API startup wall | PR23 first-result wall | API first-result wall | PR23 hook setup | API hook setup | PR23 inter-stage gap | API inter-stage gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1M/1.3.0 | 8.736 | 8.725 | 16.505 | 16.640 | 0.028 | 0.026 | 0.072 | 0.110 |
| 1M/1.44.2 | 8.539 | 8.695 | 16.505 | 17.451 | 0.026 | 0.029 | 0.081 | 0.105 |
| 16M/1.3.0 | 8.909 | 9.056 | 34.575 | 34.789 | 0.028 | 0.035 | 0.075 | 0.103 |
| 16M/1.44.2 | 8.946 | 9.021 | 35.482 | 33.921 | 0.028 | 0.030 | 0.081 | 0.109 |


| Size / Polars | Root import | API resolution | Core load/bind | Begin | Caller adapter import | Wait | Dispose | Shared context |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1M/1.3.0 | 0.091 | 0.255 | 1.586 | 0.018 | 2.115 | 4.393 | 0.005 | 0.158 |
| 1M/1.44.2 | 0.105 | 0.263 | 1.605 | 0.018 | 0.967 | 5.483 | 0.005 | 0.171 |
| 16M/1.3.0 | 0.213 | 0.312 | 1.639 | 0.018 | 2.370 | 4.235 | 0.005 | 0.159 |
| 16M/1.44.2 | 0.188 | 0.309 | 1.603 | 0.021 | 0.979 | 5.543 | 0.006 | 0.184 |


Every candidate diagnostic sample records successful native API availability, begin and wait, followed by token disposal before shared-context publication and the end of startup. The diagnostics bracket the opportunity for native work to overlap caller imports; they do not directly measure the native worker’s CPU execution interval. A small wait or ordinary-context interval alone does not prove that device initialization became cheaper. Root laziness, avoiding a second library load, probe reuse and native ownership are combined in this implementation.


## Comparison and measurement method

The reference is the successful PR #23 parallel prototype, pinned to `e82da18d96c0d8903cfa302dea8c7499112886ea`. Each reference process runs that commit's original `prepared_dimension.py` or `startup_profile.py` from the reference worktree, including its original `context_prepare.py` import and clock. The worker's original mode is `direct_snapshot`; the coordinator records it as `pr23` and archives the reference worker/helper hashes separately. Thus the comparison includes the prototype's Python importer thread, caller-side allocation probe, join, release and ordinary context setup. It does not substitute PR #23's ordinary default.

The production implementation also keeps the initially loaded CDLL owner and reuses its handle through the typed FFI layer, avoiding the prototype's second library load. After a successful joined native probe, normal shared-context initialization skips the redundant allocation probe. The root package becomes lightweight enough to resolve the API before importing the adapter. These changes accompany moving the adapter import to the caller and probe ownership into native code; any measured difference is their combined effect and cannot be attributed quantitatively to the thread swap alone.

Candidate end-to-end workers call only the supported public entry point: `from metal_arrow import prepare_polars; adapter, context = prepare_polars()`. Both statements occur after the startup clock begins. The native token is started, waited and disposed within that public call; no candidate-specific initialization occurs before timing. Polars, PyArrow and NumPy are already loaded while creating the input frames for every arm; this measures adapter startup on existing Polars frames, not Python interpreter or dependency import startup. Both arms import the same input fixture before timing, prepare/index the dimension once after startup, then query successive distinct mutable fact frames. Every cumulative prefix includes startup, dimension preparation, fact import/snapshot, GPU submission and waiting, result conversion and sorting. The initial frame and null-region group stay frozen; later frames use separately reserved seeds. Input generation, independent NumPy oracle computation and result checking are excluded equally. Dimension-handle close occurs after the last result and is reported separately, as in the established workload.

Polars 1.3.0 and 1.44.2 each use 16 threads. The primary schedule has 20 matched randomized blocks per wheel and the confirmation schedule 10. Each block runs stock, PR #23 and the candidate in separate processes, sequentially. At 1M rows, each process handles 16 fresh fact frames; at 16M, eight. This yields 360 processes, 4,320 verified outputs and 96 cumulative-prefix rows. Primary later-fact seed is 20270110; confirmation is 20270111. Order seeds are 20270112, 20270113, 20270114 and 20270115 for 1M primary, 16M primary, 1M confirmation and 16M confirmation respectively.

Four oracle banks were independently generated with NumPy using the exact PR #23 fixture/oracle implementation before timing, then cross-checked on both wheels. The producer source and source/output hashes are preserved. The first frame matches PR #23 exactly; every later input/output differs from the previous banks and the other fresh schedule. Each worker checks all 129 ordered groups, including null region, row counts, non-null counts and sums. The audit additionally checks snapshot byte counts, zero-copy exclusion, one dimension dispatch plus one dispatch per fact frame, schedule order, complete cumulative arithmetic and source/build identities.

The performance policy was fixed before measurements. API hardening has no hidden numerical retention or noninferiority margin. Every startup/first-result/later-prefix comparison and regression against the successful prototype is reported. A reliable three-frame result requires at least 90% matched-block wins over stock at frame three and every later measured prefix in each of the four 1M version/schedule cells. The reference is evaluated by the identical rule. This empirical win rate is not a statistical confidence bound or a guarantee on another host.

Before the formal matrix, both actual startup routes and both wheels receive bounded fresh-process preflights. Builds, source hashes, bytecode compilation and oracle generation finish before timing; first-ever OS signature validation is excluded symmetrically. Kernels, OS/Metal caches and process scheduling are not reset or evicted. The claim is fresh-process startup on this host, including first-use imports, rather than a reboot-cold machine. All formal source, library, archive, policy and oracle identities are checked before and after the complete run. No heavy validation or concurrent timing job runs during the exclusive measurement slot.

The separate phase profile uses three blocks, two fresh frames and both sizes/wheels, with order seed 20270116 and primary fact seed 20270110: 24 processes and 48 verified outputs. Candidate diagnostics time root-package import, API resolution, the public call and private load/begin/import/wait/release/shared-context spans. The reference executes its frozen profiler and records the original worker/probe receipt. All nested spans, callback setup and joins remain in the complete startup wall; phase sums partition complete startup, dimension and first query, with inter-stage instrumentation gaps reported separately. Private hooks introduce overhead and their subspans are not interchangeable with the uninstrumented end-to-end timer. In particular, ordinary-context work may be skipped only after a completed successful native probe; a shorter ordinary-context span alone is not evidence that initialization disappeared. No instrumented native build or additional trace matrix is required for the timing claim.

The normal reference and candidate cores are separate builds from their exact source trees. The reference freshly reproduced the existing core and pipeline archive without substitution. The candidate build receipt likewise records fresh generation without substitution. Both measured archives match exactly.


## Environment and identities


| Item | Measured value |
| --- | --- |
| Hardware | Apple M4 Max, 128 GiB |
| Platform | macOS-26.6.2-arm64-arm-64bit-Mach-O |
| Reference commit | `e82da18d96c0d8903cfa302dea8c7499112886ea` |
| Measured API commit | `2870bef410ae12d817709b0a74af71918cf1c057` |
| Reference core SHA-256 | 65fe95001fdb95e4f546f82e53653bde57e3a8e401ae442acbb80a74d0fcf3ba |
| API core SHA-256 | b48dad2fd0b7e50e87b9f6a954dd185133c70572a5698bc24899e2590fd7d220 |
| Pipeline archive SHA-256 | 0d4fb791a0e8a8d83ae6ed063bb17a3c3a33c80a4c9c597ba8f4eeb136304d96 |
| Compiler | Apple clang version 21.0.0 (clang-2100.0.123.102) |
| Deployment target | 15.0 |
| Polars 1.3.0 environment | python=3.13.3; polars=1.3.0; numpy=2.5.2; pyarrow=20.0.0; index_type=UInt32; threads=16 |
| Polars 1.44.2 environment | python=3.13.3; polars=1.44.2; numpy=2.5.2; pyarrow=20.0.0; index_type=UInt32; threads=16 |


Exact installed wheel RECORD hashes are retained in every raw matrix and frozen oracle bank.


## Correctness and ownership validation

The measured source is commit `2870bef410ae12d817709b0a74af71918cf1c057`. The validation manifest records the exact native receipts, source hashes, commands, logs, final wheel and harness checks:

- Native CTest: 45/45 Metal and 24/24 CPU.
- Full Polars suite on each version: 98/98 Metal, including 15 focused startup test methods; CPU ran 83 tests with 17 expected skips.
- The 15 focused startup tests also passed against the older reference native library on both Polars versions, exercising compatibility fallback.
- Existing Python S1 suite: 210 tests on each backend, with two Metal skips and 42 CPU skips. Pandas: 65 tests on each backend, with one CPU skip and none on Metal.
- A newly built wheel was extracted and tested through its public API/query path with both Polars versions; its packaged Python sources match the validated source. Its separately built packaged native library is identified independently from the benchmark core.
- Correctness-only integration smokes verified 12 prepared-worker outputs and eight phase-worker outputs on both versions, including the exact PR #23 reference route.

Tests cover repeated/concurrent calls, import and native failures, cleanup/retry, actual signal delivery at selected boundaries, library selection, CPU/older-core fallback and fork protection. These do not turn process termination or arbitrary asynchronous exception injection into a recoverable cancellation mechanism. The scheduled-wait signal test does not claim to establish that a signal arrived inside a particular native call. The API does not forcibly cancel a driver operation; synchronous cleanup may delay interruption. See the [startup API guide](../../../docs/polars-startup.md) for the supported contract and limitations.

The native build receipt was rebound to the measured commit only after all 242 recorded input hashes matched both committed and on-disk source, preserving the exact previously compiled/tested library and archive hashes. No extra native rebuild or test run is implied by that receipt binding. The reference and candidate pipeline archives were generated naturally and match `0d4fb791a0e8a8d83ae6ed063bb17a3c3a33c80a4c9c597ba8f4eeb136304d96`; no archive replacement was performed for this round.


## Every cumulative prefix


All 96 rows are included. Each time is a marginal median in milliseconds. Win counts compare matched blocks; PR23/stock is evaluated independently of API/stock. Marginal-median ordering and paired-win rates can disagree.


### 1m, Polars 1.3.0


| Frames | Stock | PR23 prototype | API | API wins stock | API wins PR23 | PR23 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 8.203 | 16.412 | 16.346 | 0/20 | 11/20 | 0/20 |
| 2 | 14.761 | 17.425 | 17.651 | 0/20 | 11/20 | 0/20 |
| 3 | 20.870 | 18.428 | 18.582 | 19/20 | 10/20 | 20/20 |
| 4 | 26.958 | 19.412 | 19.690 | 19/20 | 7/20 | 20/20 |
| 5 | 32.839 | 20.552 | 20.736 | 19/20 | 8/20 | 20/20 |
| 6 | 38.785 | 21.682 | 21.682 | 19/20 | 7/20 | 20/20 |
| 7 | 44.648 | 22.575 | 22.563 | 19/20 | 7/20 | 20/20 |
| 8 | 50.611 | 23.732 | 23.604 | 19/20 | 7/20 | 20/20 |
| 9 | 56.617 | 24.673 | 24.545 | 19/20 | 9/20 | 20/20 |
| 10 | 62.727 | 25.890 | 25.675 | 20/20 | 9/20 | 20/20 |
| 11 | 68.704 | 27.080 | 26.761 | 20/20 | 9/20 | 20/20 |
| 12 | 74.745 | 28.230 | 27.840 | 20/20 | 9/20 | 20/20 |
| 13 | 80.532 | 29.411 | 28.857 | 20/20 | 10/20 | 20/20 |
| 14 | 86.575 | 30.437 | 30.050 | 20/20 | 11/20 | 20/20 |
| 15 | 92.617 | 31.346 | 31.131 | 20/20 | 10/20 | 20/20 |
| 16 | 98.607 | 32.242 | 31.890 | 20/20 | 9/20 | 20/20 |


### 1m, Polars 1.44.2


| Frames | Stock | PR23 prototype | API | API wins stock | API wins PR23 | PR23 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 8.138 | 16.756 | 16.688 | 0/20 | 10/20 | 0/20 |
| 2 | 14.795 | 17.841 | 17.935 | 0/20 | 10/20 | 0/20 |
| 3 | 20.716 | 18.972 | 19.087 | 20/20 | 11/20 | 19/20 |
| 4 | 26.740 | 20.172 | 20.202 | 20/20 | 10/20 | 20/20 |
| 5 | 32.741 | 21.105 | 21.283 | 20/20 | 9/20 | 20/20 |
| 6 | 38.712 | 22.021 | 22.466 | 20/20 | 10/20 | 20/20 |
| 7 | 44.569 | 23.175 | 23.513 | 20/20 | 10/20 | 20/20 |
| 8 | 50.529 | 24.333 | 24.323 | 20/20 | 10/20 | 20/20 |
| 9 | 56.267 | 25.416 | 25.148 | 20/20 | 10/20 | 20/20 |
| 10 | 62.289 | 26.558 | 26.356 | 20/20 | 10/20 | 20/20 |
| 11 | 67.957 | 27.801 | 27.413 | 20/20 | 11/20 | 20/20 |
| 12 | 73.700 | 28.874 | 28.499 | 20/20 | 11/20 | 20/20 |
| 13 | 79.489 | 29.728 | 29.547 | 20/20 | 11/20 | 20/20 |
| 14 | 85.261 | 30.821 | 30.604 | 20/20 | 10/20 | 20/20 |
| 15 | 91.502 | 31.903 | 31.714 | 20/20 | 10/20 | 20/20 |
| 16 | 97.328 | 32.990 | 32.919 | 20/20 | 10/20 | 20/20 |


### 16m, Polars 1.3.0


| Frames | Stock | PR23 prototype | API | API wins stock | API wins PR23 | PR23 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 141.810 | 36.887 | 36.518 | 20/20 | 11/20 | 20/20 |
| 2 | 272.577 | 45.321 | 44.738 | 20/20 | 11/20 | 20/20 |
| 3 | 403.748 | 51.332 | 51.010 | 20/20 | 11/20 | 20/20 |
| 4 | 538.342 | 57.789 | 58.133 | 20/20 | 9/20 | 20/20 |
| 5 | 669.543 | 64.117 | 64.360 | 20/20 | 8/20 | 20/20 |
| 6 | 803.114 | 71.137 | 70.925 | 20/20 | 10/20 | 20/20 |
| 7 | 942.096 | 78.250 | 76.885 | 20/20 | 10/20 | 20/20 |
| 8 | 1083.067 | 85.799 | 84.308 | 20/20 | 8/20 | 20/20 |


### 16m, Polars 1.44.2


| Frames | Stock | PR23 prototype | API | API wins stock | API wins PR23 | PR23 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 113.289 | 36.056 | 36.879 | 20/20 | 10/20 | 20/20 |
| 2 | 220.891 | 44.023 | 45.478 | 20/20 | 10/20 | 20/20 |
| 3 | 322.768 | 49.999 | 52.040 | 20/20 | 10/20 | 20/20 |
| 4 | 428.019 | 56.876 | 59.014 | 20/20 | 10/20 | 20/20 |
| 5 | 530.698 | 63.466 | 65.056 | 20/20 | 9/20 | 20/20 |
| 6 | 635.597 | 69.831 | 70.699 | 20/20 | 10/20 | 20/20 |
| 7 | 741.492 | 76.101 | 77.477 | 20/20 | 9/20 | 20/20 |
| 8 | 848.961 | 83.722 | 84.880 | 20/20 | 9/20 | 20/20 |


### 1m-confirmation, Polars 1.3.0


| Frames | Stock | PR23 prototype | API | API wins stock | API wins PR23 | PR23 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 8.301 | 16.683 | 17.126 | 0/10 | 3/10 | 0/10 |
| 2 | 15.027 | 18.081 | 18.332 | 0/10 | 4/10 | 0/10 |
| 3 | 21.169 | 19.254 | 19.354 | 9/10 | 4/10 | 10/10 |
| 4 | 27.239 | 20.273 | 20.368 | 10/10 | 4/10 | 10/10 |
| 5 | 33.182 | 21.055 | 21.440 | 10/10 | 4/10 | 10/10 |
| 6 | 39.357 | 22.168 | 22.661 | 10/10 | 3/10 | 10/10 |
| 7 | 45.270 | 23.244 | 23.811 | 10/10 | 3/10 | 10/10 |
| 8 | 51.734 | 24.230 | 25.027 | 10/10 | 3/10 | 10/10 |
| 9 | 57.758 | 25.445 | 26.121 | 10/10 | 3/10 | 10/10 |
| 10 | 63.677 | 26.606 | 27.170 | 10/10 | 3/10 | 10/10 |
| 11 | 69.771 | 27.577 | 28.126 | 10/10 | 4/10 | 10/10 |
| 12 | 75.893 | 28.583 | 28.951 | 10/10 | 4/10 | 10/10 |
| 13 | 81.928 | 29.692 | 29.725 | 10/10 | 5/10 | 10/10 |
| 14 | 88.426 | 30.747 | 30.769 | 10/10 | 5/10 | 10/10 |
| 15 | 94.409 | 31.970 | 31.827 | 10/10 | 5/10 | 10/10 |
| 16 | 100.946 | 33.127 | 32.831 | 10/10 | 5/10 | 10/10 |


### 1m-confirmation, Polars 1.44.2


| Frames | Stock | PR23 prototype | API | API wins stock | API wins PR23 | PR23 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 8.605 | 17.147 | 17.370 | 0/10 | 2/10 | 0/10 |
| 2 | 15.409 | 18.354 | 18.723 | 0/10 | 2/10 | 0/10 |
| 3 | 21.773 | 19.553 | 19.878 | 10/10 | 4/10 | 10/10 |
| 4 | 27.844 | 20.630 | 21.025 | 10/10 | 5/10 | 10/10 |
| 5 | 34.047 | 21.689 | 22.067 | 10/10 | 4/10 | 10/10 |
| 6 | 39.927 | 22.740 | 23.079 | 10/10 | 5/10 | 10/10 |
| 7 | 45.862 | 23.862 | 24.069 | 10/10 | 5/10 | 10/10 |
| 8 | 51.771 | 24.849 | 25.017 | 10/10 | 5/10 | 10/10 |
| 9 | 57.793 | 25.779 | 25.987 | 10/10 | 4/10 | 10/10 |
| 10 | 63.791 | 26.796 | 26.906 | 10/10 | 4/10 | 10/10 |
| 11 | 69.624 | 27.630 | 28.204 | 10/10 | 4/10 | 10/10 |
| 12 | 75.450 | 28.764 | 29.423 | 10/10 | 4/10 | 10/10 |
| 13 | 81.382 | 30.083 | 30.550 | 10/10 | 3/10 | 10/10 |
| 14 | 87.387 | 31.113 | 31.776 | 10/10 | 3/10 | 10/10 |
| 15 | 93.527 | 32.116 | 33.075 | 10/10 | 3/10 | 10/10 |
| 16 | 99.764 | 33.499 | 34.414 | 10/10 | 2/10 | 10/10 |


### 16m-confirmation, Polars 1.3.0


| Frames | Stock | PR23 prototype | API | API wins stock | API wins PR23 | PR23 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 144.944 | 38.813 | 37.280 | 10/10 | 6/10 | 10/10 |
| 2 | 277.345 | 47.751 | 45.654 | 10/10 | 6/10 | 10/10 |
| 3 | 411.484 | 53.930 | 52.326 | 10/10 | 6/10 | 10/10 |
| 4 | 546.227 | 60.254 | 59.552 | 10/10 | 4/10 | 10/10 |
| 5 | 681.004 | 66.549 | 66.186 | 10/10 | 5/10 | 10/10 |
| 6 | 812.935 | 72.264 | 73.002 | 10/10 | 3/10 | 10/10 |
| 7 | 951.991 | 79.643 | 80.149 | 10/10 | 4/10 | 10/10 |
| 8 | 1093.949 | 87.445 | 87.195 | 10/10 | 5/10 | 10/10 |


### 16m-confirmation, Polars 1.44.2


| Frames | Stock | PR23 prototype | API | API wins stock | API wins PR23 | PR23 wins stock |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 114.411 | 40.296 | 37.122 | 10/10 | 7/10 | 10/10 |
| 2 | 222.080 | 49.019 | 46.985 | 10/10 | 7/10 | 10/10 |
| 3 | 332.244 | 55.537 | 52.790 | 10/10 | 7/10 | 10/10 |
| 4 | 438.735 | 61.755 | 58.344 | 10/10 | 7/10 | 10/10 |
| 5 | 543.636 | 67.932 | 64.234 | 10/10 | 7/10 | 10/10 |
| 6 | 646.326 | 74.307 | 71.444 | 10/10 | 7/10 | 10/10 |
| 7 | 753.010 | 80.400 | 78.661 | 10/10 | 7/10 | 10/10 |
| 8 | 862.143 | 88.026 | 85.333 | 10/10 | 7/10 | 10/10 |


## Reproduce the measured comparison

Pin both trees. The reference must run PR #23's explicit parallel prototype; simply importing its adapter and calling `get_context()` measures a different baseline. The candidate pin below contains the public API and the coordinator's explicit reference-worker support.

```bash
repo_root="$PWD"
git worktree add --detach "$repo_root/.build/repro-sa-ref" e82da18d96c0d8903cfa302dea8c7499112886ea
git worktree add --detach "$repo_root/.build/repro-sa-api" 2870bef410ae12d817709b0a74af71918cf1c057
reference_root="$repo_root/.build/repro-sa-ref"
api_root="$repo_root/.build/repro-sa-api"
reference_build="$repo_root/.build/repro-sa-ref-metal"
api_build="$repo_root/.build/repro-sa-api-metal"
result_root="$repo_root/.build/repro-sa-results"
mkdir -p "$result_root"
cmake -S "$reference_root" -B "$reference_build" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake --build "$reference_build" --target macore -j 8
cmake -S "$api_root" -B "$api_build" -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON -DMA_ENABLE_PIPELINE_ARCHIVE=ON
cmake --build "$api_build" --target macore -j 8
python3.13 -m venv "$repo_root/.build/repro-sa-old-venv"
python3.13 -m venv "$repo_root/.build/repro-sa-new-venv"
old_python="$repo_root/.build/repro-sa-old-venv/bin/python"
new_python="$repo_root/.build/repro-sa-new-venv/bin/python"
"$old_python" -m pip install 'polars==1.3.0' 'pyarrow==20.0.0' 'numpy==2.5.2'
"$new_python" -m pip install 'polars==1.44.2' 'pyarrow==20.0.0' 'numpy==2.5.2'
```

Record the source/library/archive hashes before running. The measured reference and candidate naturally generated the same pinned archive; preserve and identify the actual fresh artifacts on a reproduction rather than silently substituting a cached archive. Run the symmetric preflights before measurements, after all builds/tests have stopped:

```bash
for startup_python in "$old_python" "$new_python"; do
  (cd "$reference_root" && POLARS_MAX_THREADS=16 PYTHONNOUSERSITE=1 PYTHONPATH="$reference_root/python" MA_LIBRARY="$reference_build/libmetalarrow.dylib" "$startup_python" -B -c 'import numpy, pyarrow, polars, os; from bench.polars_relational.context_prepare import initialize_polars; adapter, context, receipt = initialize_polars(os.environ["MA_LIBRARY"], strategy="parallel"); assert context.metal and receipt["joined"] and receipt["raw_success"]')
  (cd "$api_root" && POLARS_MAX_THREADS=16 PYTHONNOUSERSITE=1 PYTHONPATH="$api_root/python" MA_LIBRARY="$api_build/libmetalarrow.dylib" "$startup_python" -B -c 'import numpy, pyarrow, polars; from metal_arrow import prepare_polars; adapter, context = prepare_polars(); assert context.metal')
done
```

Execute the four end-to-end schedules sequentially with no other heavy job. The coordinator compiles bytecode, checks both-wheel oracles and runs the exact reference worker from its own worktree.

```bash
run_startup_benchmark() {
  (cd "$api_root" && "$new_python" -B -m bench.polars_relational.prepared_dimension \
    --python "$old_python" --python "$new_python" \
    --library "$api_build/libmetalarrow.dylib" \
    --reference-tree "$reference_root" --reference-library "$reference_build/libmetalarrow.dylib" \
    --reference-label pr23 --reference-context-prepare parallel --prepare-polars \
    --fact-import direct --threads 16 --host 'reproduction host' \
    --size "$1" --batches "$2" --blocks "$3" --seed "$4" --fact-seed "$5" \
    --out "$result_root/$6.json.gz")
}
run_startup_benchmark 1M 16 20 20270112 20270110 1m
run_startup_benchmark 16M 8 20 20270113 20270110 16m
run_startup_benchmark 1M 16 10 20270114 20270111 1m-confirmation
run_startup_benchmark 16M 8 10 20270115 20270111 16m-confirmation
```

The diagnostic phase command is separate from the authoritative matrix. In the recorded formal run it executed first, after the same symmetric preflights:

```bash
(cd "$api_root" && "$new_python" -B -m bench.polars_relational.startup_profile \
  --python "$old_python" --python "$new_python" \
  --build pr23 "$reference_root" "$reference_build/libmetalarrow.dylib" \
  --build direct_snapshot "$api_root" "$api_build/libmetalarrow.dylib" \
  --context-prepare pr23 parallel --reference-worker pr23 --prepare-polars direct_snapshot \
  --blocks 3 --batches 2 --threads 16 --seed 20270116 --fact-seed 20270110 \
  --out "$result_root/profile.json.gz")
```

The evidence bundle contains the exact executed orchestration, oracle producer, independent audits and source/identity guards. Audit scripts record this checkout's absolute paths; relocate those path constants explicitly when replaying elsewhere. Compare every ordered result and all prefixes, then verify the source/build hashes stayed unchanged throughout the run.


## Raw results and evidence


- [1m raw matrix](m4-max-2026-11-07-startup-api-1m.json.gz)

- [16m raw matrix](m4-max-2026-11-07-startup-api-16m.json.gz)

- [1m-confirmation raw matrix](m4-max-2026-11-07-startup-api-1m-confirmation.json.gz)

- [16m-confirmation raw matrix](m4-max-2026-11-07-startup-api-16m-confirmation.json.gz)

- [phase profile](m4-max-2026-11-07-startup-api-profile.json.gz)

- [predeclared performance policy](m4-max-2026-11-07-startup-api-policy.json)

- [descriptive evaluation and reliability](m4-max-2026-11-07-startup-api-evaluation.json)

- [independent all-prefix audit](m4-max-2026-11-07-startup-api-audit-summary.json)

- [diagnostic medians](m4-max-2026-11-07-startup-api-profile-summary.json)

- [exact PR23 build](m4-max-2026-11-07-startup-api-reference-build.json)

- [API native build](m4-max-2026-11-07-startup-api-native-build.json)

- [correctness and packaging validation](m4-max-2026-11-07-startup-api-validation.json)

- [symmetric preflights](m4-max-2026-11-07-startup-api-preflight.json)

- [before/after identities](m4-max-2026-11-07-startup-api-identities.json)

- [executed audit/oracle/method sources](m4-max-2026-11-07-startup-api-audit-evidence.json.gz)

- [1m frozen oracle](m4-max-2026-11-07-startup-api-oracle-1m.json.gz)

- [16m frozen oracle](m4-max-2026-11-07-startup-api-oracle-16m.json.gz)

- [1m-confirmation frozen oracle](m4-max-2026-11-07-startup-api-oracle-1m-confirmation.json.gz)

- [16m-confirmation frozen oracle](m4-max-2026-11-07-startup-api-oracle-16m-confirmation.json.gz)

- [native test/build summary](m4-max-2026-11-07-startup-api-native-summary.json)

- [existing suite regressions](m4-max-2026-11-07-startup-api-regressions.json)

- [new wheel checks](m4-max-2026-11-07-startup-api-wheel-smoke.json)

- [independent root recomputation](m4-max-2026-11-07-startup-api-independent-summary.json)

- [independent native-agent raw checks](m4-max-2026-11-07-startup-api-independent-e2e-check.json)

- [CPU native build receipt](m4-max-2026-11-07-startup-api-cpu-native-build.json)
