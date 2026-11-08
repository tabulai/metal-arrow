Initial H2O join input-copy and output-prefault diagnostics — M1 Ultra, 2026-11-07

These two completed 100M-row screens do not justify a production optimization yet. Serial copying did not improve J5 end-to-end time. Prefaulting reduced the reported CPU scheduling interval but increased the complete call time. Eight copy lanes showed a modest J4 signal that remains unconfirmed; the initial control had a large tail that disappeared before the final control. All measurements here are instrumented diagnostics, separate from the official uninstrumented benchmark suite.

The [J4 copy audit](j4-100m-copy-audit.json) and [J5 control audit](j5-100m-controls-audit.json) each passed all 33 complete output validations: 11 Metal calls, 11 DuckDB calls and 11 PyArrow calls, including one warmup per engine. Each audit checked all 33 Metal command buffers. Both original receipts and every slow sample are retained: [J4 raw receipt](j4-100m-copy.json), [J5 raw receipt](j5-100m-controls.json).

For J4, output prefault stayed off and copy lanes followed 4 → 1 → 2 → 8 → 4. The table pools identical policies across phases; n counts timed Metal calls. Times are milliseconds. Whole-call intervals show minimum and maximum; stage columns show medians. Medians of nested stages do not sum to the median complete call.

| Copy lanes | Prefault workers | n | Whole call ms: median [min, max] | Import ms | Native ms | Prefault ms | CPU scheduling ms | GPU ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0 | 4 | 545.233 [512.222, 3085.540] | 116.391 | 252.420 | 0.000 | 215.141 | 37.765 |
| 1 | 0 | 2 | 656.317 [596.264, 716.370] | 236.079 | 225.759 | 0.000 | 187.248 | 36.611 |
| 2 | 0 | 2 | 599.859 [560.306, 639.413] | 172.020 | 231.907 | 0.000 | 192.673 | 37.051 |
| 8 | 0 | 2 | 493.983 [451.388, 536.578] | 86.148 | 217.925 | 0.000 | 180.736 | 35.603 |

The phase table preserves the ordering and the first slow control:

| Phase | Copy lanes | Prefault workers | n | Whole call ms: median [min, max] |
|---:|---:|---:|---:|---:|
| 1 | 4 | 0 | 2 | 1802.878 [520.215, 3085.540] |
| 2 | 1 | 0 | 2 | 656.317 [596.264, 716.370] |
| 3 | 2 | 0 | 2 | 599.859 [560.306, 639.413] |
| 4 | 8 | 0 | 2 | 493.983 [451.388, 536.578] |
| 5 | 4 | 0 | 2 | 541.237 [512.222, 570.252] |

The first timed four-lane call took 3,085.540 ms, including 1,244.558 ms in import and 1,456.090 ms in the CPU scheduling interval, while GPU work took 38.586 ms. It remains in every summary. The repeated four-lane control was 541.237 ms versus 493.983 ms for eight lanes. This is an observation from two calls in each phase, with changing host memory conditions; it does not establish that eight lanes eliminate the original tail. One and two lanes did not improve the pooled four-lane median, so neither was selected from this screen.

For J5, the sequence was four-lane/off → serial/off → four-lane/one-worker-prefault → four-lane/four-worker-prefault → four-lane/off:

| Copy lanes | Prefault workers | n | Whole call ms: median [min, max] | Import ms | Native ms | Prefault ms | CPU scheduling ms | GPU ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0 | 4 | 5663.692 [5569.813, 5944.455] | 2573.259 | 2923.116 | 0.000 | 2221.353 | 578.433 |
| 1 | 0 | 2 | 5689.138 [5622.889, 5755.387] | 2756.696 | 2762.175 | 0.000 | 2058.780 | 579.378 |
| 4 | 1 | 2 | 5964.022 [5932.846, 5995.199] | 2519.593 | 3380.629 | 2432.636 | 237.064 | 581.508 |
| 4 | 4 | 2 | 6508.251 [6464.975, 6551.526] | 2518.288 | 3926.608 | 2972.647 | 248.015 | 580.873 |

| Phase | Copy lanes | Prefault workers | n | Whole call ms: median [min, max] |
|---:|---:|---:|---:|---:|
| 1 | 4 | 0 | 2 | 5793.108 [5641.761, 5944.455] |
| 2 | 1 | 0 | 2 | 5689.138 [5622.889, 5755.387] |
| 3 | 4 | 1 | 2 | 5964.022 [5932.846, 5995.199] |
| 4 | 4 | 4 | 2 | 6508.251 [6464.975, 6551.526] |
| 5 | 4 | 0 | 2 | 5627.718 [5569.813, 5685.623] |

Relative to the pooled four-lane/off median, serial copying was 0.45% slower, one-worker prefault was 5.30% slower, and four-worker prefault was 14.91% slower. These ratios describe this screen rather than a statistically established performance difference. Serial copying lowered process system CPU consumption substantially, but did not lower end-to-end latency; it was rejected as a latency optimization. Both prefault policies were rejected because their complete calls became slower despite the shorter scheduling interval.

Prefaulting actually visited 491,950 pages across 14 unpublished output/scratch buffers with 8,060,000,000 logical bytes, for every enabled call. The OS page size was 16,384 bytes; the helper touched one byte at each relevant page boundary. One worker spent a median 2,432.636 ms doing this work; four workers spent 2,972.647 ms. The scheduling interval then fell from a 2,221.353 ms control median to 237.064/248.015 ms. The intervention added a separately measured CPU step and shortened the scheduling interval, while total latency increased. It does not identify which OS mechanism caused the original scheduling delay.

J5 resource observations were:

| Copy lanes | Prefault workers | System CPU ms: median [min, max] | Minor faults: median [min, max] |
|---:|---:|---:|---:|
| 4 | 0 | 11088.496 [10755.646, 11811.660] | 547237 [501706, 635263] |
| 1 | 0 | 4734.084 [4660.492, 4807.677] | 559498 [501751, 617246] |
| 4 | 1 | 11208.947 [11136.660, 11281.235] | 961908 [894795, 1029021] |
| 4 | 4 | 19373.296 [19197.673, 19548.919] | 943108 [894659, 991557] |

All 20 timed Metal calls across both screens made zero native allocations. J4 reused 44 cached allocations per call; J5 reused 51. Fresh snapshots still copied 2,902,100,000 bytes in 12 imports for each J4 call and 5,800,000,000 bytes in 14 imports for each J5 call. Input residency hits and reused input-value bytes were zero. The retained warmups were 539.089 ms for J4 (42 new native allocations) and 5,587.627 ms for J5 (49 new native allocations); neither is included in the timed-mode medians.

The J5 process recorded zero major faults in all timed calls. Its system CPU time sums activity across all process threads and can exceed elapsed wall time. Host swap usage was 32,426.00M at the saved start snapshot and 39,432.69M at the end; J4's snapshots were 32,474.00M and 32,442.00M. These are host-wide observations, not proof that swapping, compression, or a particular lock caused the delays. Raw `vm_stat`, process RSS, load averages and aggregate GPU observations are retained per phase.

The experiment used the canonical H2O join inputs and complete eager pandas outputs on the 20-CPU-core/64-GPU-core M1 Ultra with 128 GiB RAM. The native context budget was 48 GiB. Pandas 3.0.5, NumPy 2.3.5, PyArrow 23.0.0, DuckDB 2.0.0 and Polars 1.40.0 matched the preserved fixtures/reference receipts. DuckDB and PyArrow used 20 threads, as did the Polars oracle. The fixed peer orders were DuckDB → PyArrow → Metal, then PyArrow → DuckDB → Metal, in every phase. Peers and their full validation/materialization paths created real memory churn before each Metal call. This short fixed phase order controls immediate peer order, but does not remove time trends or establish a causal OS diagnosis.

Each complete Metal timer includes every fresh pandas-to-native snapshot, native join and eager pandas output construction. Import/native/Python stage wrappers, `getrusage` and native trace instrumentation add diagnostic overhead inside that timer. Actual copy and prefault work also stays inside it. Policy setters, unchanged-policy copy-counter resets, allocator snapshots and phase host observations stay outside; setter/reset costs and before/after states are recorded. The full payload oracle checks every output column, categorical dictionary, dtype and null row after the call. J4 preserves three command buffers/six dispatches, and J5 preserves three command buffers/seven dispatches. Copy lanes are a maximum for large Metal snapshots: copies of at least 16 MiB use up to one lane per 8 MiB, capped by the requested policy; smaller copies can remain serial. The observed maximum lane count is checked independently for each complete call. Prefault worker and page counters are also verified for every call.

The receipts call the scheduling metric `driver_ms`. Its definition is the sum of `kernelEndTime - kernelStartTime` across the three command buffers. Apple defines these properties as the beginning and end of CPU command-buffer scheduling. The metric is not a timestamp for execution of a GPU compute kernel and does not isolate an OS lock or fault handler. See Apple's [kernelStartTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/kernelstarttime) and [kernelEndTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/kernelendtime) documentation. GPU duration separately sums `gpuEndTime - gpuStartTime`; values are read after completion, following Apple's [gpuStartTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime) and [gpuEndTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpuendtime) definitions. Host commit/wait times and the scheduling-to-GPU timestamp gaps are retained separately in every raw trace.

The frozen [diagnostic driver](peer_churn_probe.py), [independent auditor](audit_peer_churn.py), [complete source snapshot](probe-source.json), [native patch](native-probe.patch), and [qualification receipt](native-qualification.json) preserve the source and validation chain. No production implementation changed for these screens. The qualification receipt also preserves corrected setup attempts: pytest was unavailable; the direct-native test initially lacked its Python module path; a first direct-native run selected CPU storage and skipped GPU cases. The corrected native/focused suites passed before timing.

| Evidence | SHA-256 / identity |
|:---|:---|
| Base source commit | `c93d16a3fa183c3276f986707c9eb4062cc52a5a` |
| Full prototype source snapshot (423 files, including vendored dependencies) | `2d1c7fe77079d718bfc59a3fca316bc09ed7b09bf1cbb807cde68bf22ec1f4cf` |
| Native library | `971378028e755748be736c1ad4aac54d51a31eba11e1a3cb598c6abec2359d38` |
| Unchanged Metal shaders | `cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294` |
| Driver | `4164af54aebb54cef13f42d503cc81ab951ac534e21969d06ca5932169612865` |
| Auditor | `f0db096d27f23eb7178693e99d43cbfbfad2b7d09021ed1c21946ddb81fca25b` |
| Qualification receipt | `ee48cb7b61a2694a5724bbde820e19b284787390687b8b9662811f638cf6c809` |
| J4 raw receipt | `f40d313bd9272421ef758508a729c8de71194196f1184bd5f2c0ffe047d64ce1` |
| J5 raw receipt | `03ab14e30f64c1ab7ff4c531e2a9fbe14a3661389de9554538f44fc861895d22` |

Only the two completed copy/prefault screens are covered here. A separate idle-cache-discard fallback is outside this report; no performance result from it is included. No production optimization was selected from these two screens, and no official before/after gain is claimed.
