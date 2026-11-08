Conditional idle-cache discard diagnostic — H2O J4 and J5, 100M rows, M1 Ultra

The completed off → conditional → off → conditional J5 screen reduced the pooled median complete pandas call from **5780.440 ms to 3195.789 ms**: **1.809× faster, or 44.71% lower latency**. All four conditional calls were faster than all four disabled calls. The policy observed 798 explicit `PAGED_OUT` samples among 800 page queries and completed 100 guarded cache resets. These are actual benchmark observations, distinct from synthetic qualification tests.

J4 exercised the inexpensive skip path: all 480 queried samples were `PRESENT`, and no reset occurred. Its first timed disabled call took 2442.246 ms; later disabled calls became fast without any reset. The J4 data therefore do not establish a reset-path speedup or explain its earlier slow call. Together, the two screens show a policy that can decline resets for the observed warm buffers and trigger them for the observed J5 buffers. They remain instrumented screening experiments; the official production before/after and three-engine suite are separate.

The [J4 audit](j4-100m-page-audit.json) and [J5 audit](j5-100m-page-audit.json) each passed all 27 complete output validations: nine calls each for Metal, DuckDB and PyArrow, including one warmup per engine. Across both runs, 18 Metal calls and all 54 command buffers passed the trace, state, counter and timing checks. Raw receipts, complete logs and compact summaries are retained for [J4](j4-100m-page.json), [J4 log](j4-100m-page.log), [J4 summary](j4-100m-page-summary.md), [J5](j5-100m-page.json), [J5 log](j5-100m-page.log) and [J5 summary](j5-100m-page-summary.md).

Copy lanes remained four, output prefault remained off, and failure injection remained zero. Every timed sample is included below. All times are milliseconds; brackets are minima and maxima. Query and actual reset costs are **already included** in import/native and complete-call timing. Stage columns are medians; independent medians of nested stages are not additive.

| Query | Mode | n | Whole call ms: median [min, max] | Import ms | Native ms | CPU scheduling ms | GPU ms | Query ms | Reset ms |
|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| J4 | off | 4 | 560.745 [419.410, 2442.246] | 127.050 | 229.724 | 191.903 | 35.587 | 0.000 | 0.000 |
| J4 | conditional | 4 | 533.485 [468.658, 545.187] | 112.934 | 226.674 | 188.402 | 36.128 | 0.264 | 0.000 |
| J5 | off | 4 | 5780.440 [5619.253, 5855.512] | 2629.051 | 2963.231 | 2244.132 | 580.353 | 0.000 | 0.000 |
| J5 | conditional | 4 | 3195.789 [2972.528, 3342.555] | 1150.062 | 1832.118 | 499.432 | 580.036 | 0.598 | 1254.301 |

The full phase sequence preserves the reversal and the J4 transition:

| Query | Phase | Mode | n | Whole call ms: median [min, max] |
|:---:|---:|:---:|---:|---:|
| J4 | 1 | off | 2 | 1513.969 [585.691, 2442.246] |
| J4 | 2 | conditional | 2 | 533.485 [529.309, 537.662] |
| J4 | 3 | off | 2 | 477.604 [419.410, 535.798] |
| J4 | 4 | conditional | 2 | 506.923 [468.658, 545.187] |
| J5 | 1 | off | 2 | 5780.440 [5753.117, 5807.764] |
| J5 | 2 | conditional | 2 | 3195.789 [3099.866, 3291.713] |
| J5 | 3 | off | 2 | 5737.383 [5619.253, 5855.512] |
| J5 | 4 | conditional | 2 | 3157.541 [2972.528, 3342.555] |

For J5, the actual reset operation took a pooled median **1254.301 ms** (1196.754–1329.265 ms), and metadata queries took **0.598 ms** (0.539–0.834 ms). Both costs remain inside the reported 3195.789 ms. The import median fell from 2629.051 to 1150.062 ms and the CPU scheduling interval from 2244.132 to 499.432 ms; GPU execution stayed near 580 ms. The intervention changes the state of idle cached resources and is associated with lower host-side work here. These measurements do not identify the particular OS mechanism behind that reduction.

All individual timed Metal calls are retained:

| Query | Call | Mode | Whole ms | Eligible / queried | PAGED_OUT | Resets / skipped | Query ms | Reset ms |
|:---:|:---|:---:|---:|---:|---:|---:|---:|---:|
| J4 | phase1/cycle1 | off | 2442.246 | 0 / 0 | 0 | 0 / 0 | 0.000 | 0.000 |
| J4 | phase1/cycle2 | off | 585.691 | 0 / 0 | 0 | 0 / 0 | 0.000 | 0.000 |
| J4 | phase2/cycle1 | conditional | 537.662 | 15 / 120 | 0 | 0 / 15 | 0.235 | 0.000 |
| J4 | phase2/cycle2 | conditional | 529.309 | 15 / 120 | 0 | 0 / 15 | 0.286 | 0.000 |
| J4 | phase3/cycle1 | off | 535.798 | 0 / 0 | 0 | 0 / 0 | 0.000 | 0.000 |
| J4 | phase3/cycle2 | off | 419.410 | 0 / 0 | 0 | 0 / 0 | 0.000 | 0.000 |
| J4 | phase4/cycle1 | conditional | 468.658 | 15 / 120 | 0 | 0 / 15 | 0.264 | 0.000 |
| J4 | phase4/cycle2 | conditional | 545.187 | 15 / 120 | 0 | 0 / 15 | 0.264 | 0.000 |
| J5 | phase1/cycle1 | off | 5753.117 | 0 / 0 | 0 | 0 / 0 | 0.000 | 0.000 |
| J5 | phase1/cycle2 | off | 5807.764 | 0 / 0 | 0 | 0 / 0 | 0.000 | 0.000 |
| J5 | phase2/cycle1 | conditional | 3099.866 | 25 / 200 | 200 | 25 / 0 | 0.600 | 1267.498 |
| J5 | phase2/cycle2 | conditional | 3291.713 | 25 / 200 | 198 | 25 / 0 | 0.834 | 1329.265 |
| J5 | phase3/cycle1 | off | 5619.253 | 0 / 0 | 0 | 0 / 0 | 0.000 | 0.000 |
| J5 | phase3/cycle2 | off | 5855.512 | 0 / 0 | 0 | 0 / 0 | 0.000 | 0.000 |
| J5 | phase4/cycle1 | conditional | 2972.528 | 25 / 200 | 200 | 25 / 0 | 0.539 | 1196.754 |
| J5 | phase4/cycle2 | conditional | 3342.555 | 25 / 200 | 200 | 25 / 0 | 0.597 | 1241.104 |

The policy applies only after exclusive checkout of an idle owned Metal buffer, after releasing the cache lock and before initializing its new contents. Fresh allocations, CPU storage, live retained/exported/borrowed/aliased buffers, and capacities below 256 MiB are excluded. For each eligible buffer, it queries eight distinct interior host pages at evenly spaced locations. Host pages were 16 KiB. All eight queries are evaluated before deciding: at least two must explicitly report `PAGED_OUT`, all others must be known `PRESENT` or `PAGED_OUT`, and any failed or ambiguous query declines the reset. The auditor independently reconstructs offsets, flags, classifications and decisions from every raw trace.

Apple's published [Mach interface](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/mach/mach_vm.defs) exposes `mach_vm_page_query` with disposition and reference-count outputs. Its [page-query constants](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/mach/vm_statistics.h) define `PRESENT` as `0x1` and `PAGED_OUT` as `0x10`. This experiment treats those as observed per-page metadata flags, not a measurement of whole-buffer residency or proof that data came from disk or a particular compressed-memory path. Samples do not establish the state of unqueried pages. The conservative classifier rejects unknown extra flags, both/neither state bits, or nonzero return status; it permits only the known state, referenced, dirty and copied bits.

Each conditional J4 call examined 15 eligible checkouts (120 queries), skipped all 15, and excluded another 29 below the capacity threshold. Queries cost a median 0.264 ms, range 0.235–0.286 ms. Each conditional J5 call examined 25 eligible checkouts (200 queries), reset all 25, and excluded 26 smaller checkouts. Across J5, 798 samples were `PAGED_OUT`, two were `PRESENT`, and none failed or were ambiguous. The two `PRESENT` observations did not veto their buffer because its other known samples still met the threshold. Each J5 call reset 14,280,278,016 bytes of cumulative checkout capacity (13.300 GiB). This sums checkouts and does not measure unique physical resident memory.

Each selected resource transitions from NonVolatile to Empty and back to NonVolatile. All five recorded state checks, attempts and completions equaled 25 for each enabled J5 call, with no failures; disabled calls and J4 had no reset state changes. Apple documents [setPurgeableState](https://developer.apple.com/documentation/metal/mtlresource/setpurgeablestate(_:)) as returning the prior state and describes [Empty and NonVolatile](https://developer.apple.com/documentation/metal/mtlpurgeablestate) as content-discardability states. These API states are not physical-residency measurements. Resetting happens before reuse, when old contents are no longer needed; no reset occurs on release of a live output.

All 16 timed Metal calls made zero new native allocations. J4 reused 44 cached allocations and created 12 fresh input snapshots totaling 2,902,100,000 bytes per call; J5 reused 51 and created 14 fresh snapshots totaling 5,800,000,000 bytes. Input-value cache hits were zero. Allocation reuse does not reuse input values or cached query results. Full eager pandas outputs preserved exact values, category dictionaries, dtypes and null layout against the independent full-payload oracle. Every Metal call retained three command buffers, with six GPU dispatches for J4 and seven for J5. The separately retained disabled warmups were 545.757 ms for J4 (42 native allocations) and 5853.237 ms for J5 (49 native allocations); neither enters timed medians.

| Query | Mode | System CPU ms: median [min, max] | Minor faults: median [min, max] |
|:---:|:---:|---:|---:|
| J4 | off | 613.784 [337.557, 3756.270] | 197.5 [15, 131125] |
| J4 | conditional | 579.450 [385.336, 623.773] | 99.5 [7, 163] |
| J5 | off | 11308.603 [10829.490, 11557.248] | 568664.5 [501802, 635858] |
| J5 | conditional | 3754.601 [3312.334, 4309.627] | 546518.5 [501875, 635650] |

System CPU time sums all threads and can exceed wall time; minor faults remain substantial for J5 with resets enabled. Saved host swap usage changed from 36,184.56M to 34,316.19M during J4 and from 33,370.06M to 38,595.06M during J5. Phase snapshots retain raw `vm_stat`, RSS, load and aggregate GPU observations. Those host-wide values and per-call faults are context, not causal proof about a particular buffer.

The 20-core CPU/64-core GPU M1 Ultra and 128 GiB host used canonical inputs, a 48 GiB native budget, and 20 CPU threads for each peer and the Polars oracle. Every phase executed DuckDB → PyArrow → Metal, then PyArrow → DuckDB → Metal. Complete Metal call timing includes fresh input conversion, native work, metadata queries, resets and eager pandas output construction. Policy setters, unchanged-policy copy-counter resets, state observations and host snapshots remain outside, with their costs recorded. The fixed four-phase sequence and small sample count limit generalization to other joins, sizes and host memory states.

The trace field `driver_ms` sums `kernelEndTime - kernelStartTime`, Apple's CPU command-buffer scheduling interval. It does not measure GPU compute-kernel execution or an identified OS lock. GPU execution uses `gpuEndTime - gpuStartTime`; timestamps are collected after completion. See Apple's [kernelStartTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/kernelstarttime), [kernelEndTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/kernelendtime), and [gpuStartTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime) definitions.

The [qualification receipt](page-native-qualification.json) records 42 conditional-policy checks, 123 retained reset/safety checks, 43 CTest checks, 36 focused join checks and 21 copy checks passing. Before benchmarks, actual OS queries exercised only unknown (disposition 0) and resident (disposition 13) skip paths; reset predicates were tested synthetically and reset ownership/failure paths in unconditional mode. Qualification alone observed no actual `PAGED_OUT` page or mode-2 reset. The completed J5 benchmark supplies that missing real positive evidence. Focused prototype qualification remains distinct from the fresh full production qualification required for official runs.

The [frozen driver](page_peer_churn_probe.py), [independent auditor](audit_page_peer_churn.py), [native patch](page-native-probe.patch), and [source inventory](page-source-snapshot.json) preserve the exact prototype. The report includes both completed screens without substituting their instrumented timings for official production results.

| Evidence | SHA-256 / identity |
|:---|:---|
| Base source commit | `c93d16a3fa183c3276f986707c9eb4062cc52a5a` |
| Complete prototype source snapshot, 423 files | `4333e3288f11e17b60ee6c334804caa1a5c3eb918420f523cac39331be8beddd` |
| Native library | `f6178d8dd379e9b475fd45c0af6d0b03400e6bffd39cad7e4d656dd8224020de` |
| Unchanged Metal shaders | `cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294` |
| Driver | `e2f2ccde2c91772251ceb3231b271ec9bf20490166531633d4e20c608704ccc2` |
| Auditor | `ea6546034dd34444bcf7ded4429f5336626b158e8b4f94f27321c11c96fd792e` |
| Qualification receipt | `3bf9bdb5b7def692b711ccc0d2ed670ce6dfcca138ff624a4d2a1a68f38b5900` |
| J4 raw timing receipt | `71c1cf3068a7204b99f1190f7343119dbda24db326add783e62936c92c19ba83` |
| J5 raw timing receipt | `c4cdf1d20d339f683f06a86d193940da41500a1917d07bc1c7e5adf24c4291ba` |
