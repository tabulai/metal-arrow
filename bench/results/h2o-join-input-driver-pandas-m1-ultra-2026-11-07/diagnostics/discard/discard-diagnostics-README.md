Unconditional idle-cache discard diagnostic — H2O J5, 100M rows, M1 Ultra

The completed off → on → off → on screen reduced the pooled median complete pandas call from **5645.645 ms to 3022.916 ms**: **1.868× faster, or 46.46% lower latency**. All four enabled calls were faster than all four disabled calls. This is evidence for the isolated intervention under this 100M-row J5 peer-churn workload; it is not an official production before/after result. No production policy was selected from this experiment alone. A separate conditional policy is being investigated to avoid imposing reset costs on smaller or already-warm buffers.

The [independent audit](j5-100m-discard-audit.json) passed all 27 complete output validations: nine calls each for Metal, DuckDB and PyArrow, including one warmup per engine. All 27 Metal command buffers passed trace/counter checks. The [raw receipt](j5-100m-discard.json), [full execution log](j5-100m-discard.log), and [compact audit summary](j5-100m-discard-summary.md) retain every sample and state observation.

Copy lanes stayed four and output prefault stayed off. Identical policies are pooled below, using every timed Metal call. All times are milliseconds; brackets are minima and maxima. Stage columns show medians. Reset time is **already included** in the import/native and complete-call timings, and is not subtracted from the reported latency. Independent medians of nested stages are not additive.

| Discard | n | Whole call ms: median [min, max] | Import ms | Native ms | Reset ms | CPU scheduling ms | GPU ms |
|:---:|---:|---:|---:|---:|---:|---:|---:|
| off | 4 | 5645.645 [5436.229, 5804.957] | 2574.160 | 2906.482 | 0.000 | 2200.385 | 580.082 |
| on | 4 | 3022.916 [2850.268, 3148.949] | 1106.785 | 1748.393 | 1217.606 | 442.495 | 577.522 |

The phase order and return to the disabled policy remain visible:

| Phase | Discard | n | Whole call ms: median [min, max] | Reset ms: median [min, max] |
|---:|:---:|---:|---:|---:|
| 1 | off | 2 | 5620.593 [5436.229, 5804.957] | 0.000 [0.000, 0.000] |
| 2 | on | 2 | 3022.916 [3003.938, 3041.893] | 1231.695 [1186.251, 1277.139] |
| 3 | off | 2 | 5645.645 [5633.515, 5657.775] | 0.000 [0.000, 0.000] |
| 4 | on | 2 | 2999.608 [2850.268, 3148.949] | 1217.606 [1213.294, 1221.919] |

The pooled enabled median is 3,022.916 ms; 2,999.608 ms is the median of the final enabled phase alone. The actual reset operation took a pooled median **1,217.606 ms**, with a range of 1,186.251–1,277.139 ms. Even with that work included, both import and native-stage timings fell. GPU execution stayed near 0.58 seconds. The CPU scheduling interval fell from a 2,200.385 ms median to 442.495 ms.

Every individual timed call is retained:

| Timed sample | Discard | Whole call ms | Actual reset ms | Reset checkouts | Reset capacity bytes | Native allocations | Cached reuses |
|:---|:---:|---:|---:|---:|---:|---:|---:|
| phase1/cycle1/metal | off | 5436.229 | 0.000 | 0 | 0 | 0 | 51 |
| phase1/cycle2/metal | off | 5804.957 | 0.000 | 0 | 0 | 0 | 51 |
| phase2/cycle1/metal | on | 3003.938 | 1277.139 | 51 | 14,723,153,920 | 0 | 51 |
| phase2/cycle2/metal | on | 3041.893 | 1186.251 | 51 | 14,723,153,920 | 0 | 51 |
| phase3/cycle1/metal | off | 5633.515 | 0.000 | 0 | 0 | 0 | 51 |
| phase3/cycle2/metal | off | 5657.775 | 0.000 | 0 | 0 | 0 | 51 |
| phase4/cycle1/metal | on | 2850.268 | 1213.294 | 51 | 14,723,153,920 | 0 | 51 |
| phase4/cycle2/metal | on | 3148.949 | 1221.919 | 51 | 14,723,153,920 | 0 | 51 |

Each enabled call reset all 51 successful owned Metal cache checkouts, representing 14,723,153,920 bytes of cumulative allocation capacity. This is the sum across checkouts; it is not a measurement of unique physical resident memory. Every buffer capacity was a multiple of the observed 16 KiB host page size. For every completed reset, the recorded counts agree for all five state checks: initial NonVolatile, prior state returned when selecting Empty, observed Empty, prior Empty returned when restoring NonVolatile, and final NonVolatile. Attempts and completions both equal 51, with zero failures. Disabled calls have zero reset attempts, bytes, time and state changes in the diagnostic counters.

The helper acts only after taking ownership of an idle cached Metal buffer, after the cache lock is released and before its new contents are initialized. It changes that resource to Empty and then back to NonVolatile. It does not reset live retained/exported/borrowed/aliased buffers, fresh allocations, or CPU buffers, and it does not purge on output release. Apple documents Empty as marking contents unneeded/invalid, NonVolatile as preventing discard of needed contents, and `setPurgeableState` as returning the preceding state. These API states are not physical residency measurements. See Apple's [setPurgeableState](https://developer.apple.com/documentation/metal/mtlresource/setpurgeablestate(_:)) and [MTLPurgeableState](https://developer.apple.com/documentation/metal/mtlpurgeablestate) definitions.

All timed calls made zero new native allocations and still created 14 fresh input snapshots totaling 5,800,000,000 bytes. Input-value residency hits were zero. The retained disabled warmup took 3,479.074 ms and made 49 native allocations; it is excluded from policy medians. All outputs retained the canonical exact values, categorical dictionaries, dtypes and null layout through the independent full-payload oracle. Three command buffers and seven GPU dispatches per Metal call remained unchanged.

Resource observations were:

| Discard | System CPU ms: median [min, max] | Minor faults: median [min, max] |
|:---:|---:|---:|
| off | 11082.296 [10501.708, 11566.842] | 621854 [501949, 635762] |
| on | 3436.014 [3063.838, 3884.086] | 555494 [501957, 635484] |

System CPU time sums all threads and can exceed elapsed wall time. Minor faults remain substantial with resets enabled; the result does not show that faults were eliminated. The saved host swap snapshots rose from 36,706.75M to 39,315.56M during this run. Raw phase `vm_stat`, process RSS, load and aggregate GPU observations are preserved. Neither the swap snapshots nor the purgeable-state counters identify an OS lock, prove decompression, or establish a physical backing-memory cause.

The 20-core CPU/64-core GPU M1 Ultra and 128 GiB host used the same canonical inputs, complete eager pandas outputs and 48 GiB native budget as the initial copy/prefault screen. Every phase executed DuckDB → PyArrow → Metal, then PyArrow → DuckDB → Metal, with 20 CPU threads for each peer and the Polars oracle. All actual reset work stays inside the complete Metal call, including the affected import/native stages. Policy setters, unchanged-policy copy-counter resets, allocator observations and phase host snapshots stay outside; their costs and states are recorded. Failure-injection stages were explicitly zero before and after every timed call. The fixed four-phase reversal strengthens the observed policy association but does not quantify general performance across all joins, sizes, or host memory states.

The trace field `driver_ms` is the sum of CPU command-buffer scheduling intervals, `kernelEndTime - kernelStartTime`; it is not GPU compute-kernel execution or a measured OS lock. GPU execution uses `gpuEndTime - gpuStartTime`. Apple's [kernelStartTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/kernelstarttime), [kernelEndTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/kernelendtime), and [gpuStartTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime) document these distinct intervals. All timestamps are captured after command-buffer completion.

The [qualification receipt](purge-native-qualification.json) records 123 focused reset/safety checks, 43 native CTest checks, 36 focused join checks and 21 copy checks passing before timing. These cover retained and borrowed data, initialization/padding, excluded storage, reset failures and cleanup, budgets and fork guards. This focused prototype qualification is separate from the full fresh production qualification required before an official benchmark. The [frozen patch](purge-native-probe.patch), [driver](purge_peer_churn_probe.py) and [auditor](audit_purge_peer_churn.py) preserve the implementation and review boundary.

| Evidence | SHA-256 / identity |
|:---|:---|
| Base source commit | `c93d16a3fa183c3276f986707c9eb4062cc52a5a` |
| Complete prototype source snapshot, 423 files | `2f8ac9c755e44db4765a87353f0942b42f339d69a1590407d4fad86fb9b4f769` |
| Native library | `cbb4f1357a18f3b4f36aeec3d19b45168e975f15061647b9ad8b9e1bb57748bc` |
| Unchanged Metal shaders | `cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294` |
| Driver | `f40a1ec479f9c73632a7b55ea43da5786960f1c0110a2c6a862dfc4a9c733ec7` |
| Auditor | `538eb21cb34400ffcb14d30fcfe611d441d328d38a4418c4e23f8591b3bbda70` |
| Qualification receipt | `dbc6e3796def5cef3c8dafe9ca9634d7de643647599c5f90b034ce868d4792ff` |
| Raw timing receipt | `a050650d379f719a1ed4db716fdcf8498c31421eda853f50051b1295a6efe679` |

This report covers only the completed unconditional-discard screen. The [initial copy/prefault report](control-diagnostics-README.md) records the earlier rejected controls. Conditional page-metadata results and official uninstrumented suite results are outside this report.
