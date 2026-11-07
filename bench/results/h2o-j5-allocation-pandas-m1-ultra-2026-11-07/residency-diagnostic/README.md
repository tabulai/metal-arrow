# Isolated residency diagnostic: rejected prototype

This is a separately instrumented experiment, **not a production feature or an official benchmark result**. It used the automatic-cache implementation at `2036ba24fccc1c998a20a1fb73322fccbc2e7c3e` plus the four-file [native prototype patch](probe.patch). The requested owned-buffer residency set did not eliminate the long J5/100M calls after DuckDB and PyArrow. No residency feature from this prototype is included in the production implementation.

All **27 outputs in the completed run** validated exactly: one warmup for each of three engines and eight three-engine cycles. Those checks are distinct from the 246 official benchmark outputs and 12 cache-cap diagnostic outputs. The failed first attempt's one validated Metal warmup is preserved separately and is not added to these totals or statistics. All diagnostic samples are excluded from the official benchmark medians.

## Complete wall times and reversal order

The run used one context and four phases in fixed **off/on/off/on** order. Each phase ran `DuckDB → PyArrow → Metal` and `PyArrow → DuckDB → Metal`, so both CPU peers immediately preceded Metal in every request mode. Complete Metal wall times with requests off had median **5,612.60 ms**, range **5,520.00–5,770.64 ms**; with requests on, median **5,703.19 ms**, range **5,593.36–5,786.18 ms**. These are descriptive summaries of four instrumented calls per mode, not official benchmark estimates or confidence intervals.

| Phase / request | Immediate CPU peer | Complete Metal join, ms | Imports, ms | Native call, ms | GPU execution, ms | Driver timestamp interval, ms | Host commit + wait, ms | New allocations / reuses |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 / off | PyArrow | 5,634.45 | 2,538.04 | 2,929.67 | 582.76 | 2,217.79 | 2,801.79 | 0 / 51 |
| 1 / off | DuckDB | 5,770.64 | 2,660.16 | 2,943.11 | 578.22 | 2,224.19 | 2,803.56 | 0 / 51 |
| 2 / on | PyArrow | 5,593.36 | 2,484.69 | 2,940.67 | 586.74 | 2,228.40 | 2,816.72 | 0 / 51 |
| 2 / on | DuckDB | 5,786.18 | 2,626.20 | 2,988.89 | 578.93 | 2,284.70 | 2,865.12 | 0 / 51 |
| 3 / off | PyArrow | 5,520.00 | 2,470.69 | 2,884.85 | 578.11 | 2,180.14 | 2,759.56 | 0 / 51 |
| 3 / off | DuckDB | 5,590.75 | 2,493.51 | 2,931.19 | 581.10 | 2,222.06 | 2,804.30 | 0 / 51 |
| 4 / on | PyArrow | 5,622.05 | 2,532.48 | 2,925.27 | 578.03 | 2,216.34 | 2,795.47 | 0 / 51 |
| 4 / on | DuckDB | 5,784.33 | 2,594.74 | 3,021.33 | 585.12 | 2,296.32 | 2,882.92 | 0 / 51 |

The initial Metal warmup took 3,047.68 ms, with 49 new allocations and 2 reuses. DuckDB and PyArrow warmups took 13,578.52 and 9,639.43 ms respectively. All three warmups and all peer timings remain in the raw receipt. Phase timing and complete join wall time include tracing; stage and command-buffer intervals are nested and must not be added together.

| Phase | Request enabled | Toggle cost, ms | Tracked owned allocations | Set allocation accounting, GB |
|---|---|---:|---:|---:|
| 1 | false | 0.00 | 49 | 0.000 |
| 2 | true | 244.64 | 49 | 14.723 |
| 3 | false | 0.03 | 49 | 14.723 |
| 4 | true | 266.99 | 49 | 14.723 |

Before the first request, no residency set exists: phase 1 reports the tracked owned-buffer count and zero set allocation bytes. After creating the set, the probe verifies that its actual allocation count matches the owned registry. Toggle costs were observed separately from complete joins and are not hidden in a host-wait comparison. The initial setup can initialize the Metal device before its toggle timer. Per-allocation set updates remain in their actual allocation/destruction paths. The experiment retains every call and both reversals rather than selecting a fast request-on sample.

## What the probe establishes

The probe verifies actual set membership, matching owned-buffer accounting and request state. Cached owned buffers remain registered; eviction, trimming and final owner release remove allocations before releasing buffers. Foreign buffers are excluded, existing tracked-resource hazard declarations remain enabled, and the context budget is unchanged.

An enabled request and a populated set do **not** prove physical residency or guaranteed page pinning. Metal's request is advisory and may be deferred under competing memory needs; `allocatedSize` is allocation accounting, not measured resident memory or RSS. See Apple's [requestResidency documentation](https://developer.apple.com/documentation/metal/mtlresidencyset/requestresidency()) and [residency-set documentation](https://developer.apple.com/documentation/metal/mtlresidencyset).

The driver timestamp interval is `kernelEndTime - kernelStartTime`, not GPU execution; GPU execution uses `GPUEndTime - GPUStartTime`. Native host commit/wait and full join wall time are retained separately. The traces help localize observed delays but do not identify an underlying OS cause. The rejected prototype provides no basis for claiming that host scheduling or physical page residency explains all remaining variability.

## Qualification, provenance and failed attempt

The isolated prototype passed **43 native Metal CTests** with its request enabled, plus the focused lifecycle test under Metal API and GPU validation. That test checks actual set membership, cache retention, trimming, eviction, budget rejection, exported-view survival after context closure, foreign exclusion and first-batch setup. These prototype checks are separate from the full production qualification reported in the [main report](../README.md).

The first driver attempt stopped with `ResourceInUseException` during DuckDB setup after one fully validated Metal warmup. The corrected driver fully consumes the thread-setting query before registering inputs again. The preserved tiny CPU-only setup check was rerun **after** the completed diagnostic with stdout captured; it verifies the correction and is not evidence of a separately captured pre-run execution. The earlier transcribed note is retained and explicitly labeled as a note, separate from the actual captured post-run output.

| Artifact | SHA-256 |
|---|---|
| Completed diagnostic receipt | `d1bc8431ef0838ba2b9a13af91fa32ed6ff9b906d70f8ef1a2450090091b9216` |
| Frozen driver | `7e860e8e1d9a028b7485ba535ced2f00fee64e783b5a7e399fbd98ecff5ceaf5` |
| Prototype source manifest | `79041bf19f699a74234f5282048d6440d47cffe8ca3be7f263c9aa0bcd4817f7` |
| Prototype native library (external, not archived) | `bc1ad98a305e98dc3521eaf5a17c3b037e7b651e825c2c4eb8e59b8bf2e5a3bd` |
| Unchanged Metal shader library | `cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294` |

[Raw completed receipt](peer-churn-v2.json) · [Console log](peer-churn-v2.log) · [Frozen driver](peer_churn_probe.py) · [Independent audit](audit.json) · [Auditor](audit_peer_churn.py) · [Source snapshot](source.json) · [Native patch](probe.patch) · [Archive hashes](archive-manifest.json)

[Build log](qualification/build.log) · [43 CTests](qualification/ctest-residency.log) · [Focused validation log](qualification/probe-lifetime.log) · [Focused test source](qualification/probe_lifetime_test.cpp) · [Failed receipt](peer-churn.partial) · [Failed log](peer-churn.log) · [First driver](peer_churn_probe_attempt1.py) · [Prebuild source description](source-description-prebuild.json) · [Post-run CPU check](duckdb_setup_preflight.py) · [Captured check output](duckdb_setup_preflight.log) · [Earlier transcribed note](duckdb_setup_preflight.recorded-note.txt)

The archive contains text evidence and source, no native binaries. The read-only auditor can replay against the completed receipt and retained external checkout, native image, qualification executable and canonical fixtures using `python3 -B audit_peer_churn.py --receipt /absolute/path/to/peer-churn-v2.json`. Its original artifact paths and pinned hashes identify that measured environment. Source patch and build logs describe reconstruction; rebuilding alone is not a claim of reproducing the original binary or timings.
