# Initial Q4 diagnostic screens

These separate November 8, 2026 screens compare previous-main Python `c865a2b` with the first small-domain float-scan prototype `af2de6e` on the canonical 100M-row fixture. They are diagnostic observations, not the official 16-round comparison. All **46 outputs** passed complete Polars-oracle, schema/dtype and fresh-snapshot checks (13 baseline profile +13 candidate profile +20 uninstrumented four-arm screen). No sample was discarded.

The original published 100M Q4 run had slow warm calls with roughly 31–33 ms host waits despite approximately 4 ms GPU time. These short screens **did not reproduce that warm wait tail**. Removing the float64 operand from the first prototype’s GPU resource list and validation read lowered observed GPU/wait intervals, but did not establish an end-to-end benefit. Native-minus-wait is a residual, not an isolated CPU floating-point finisher measurement.

## Separate single-context profiles

Python wrappers instrumented the same public pandas operation. The sequence was warmups Metal/DuckDB/PyArrow, then Metal/Metal, DuckDB/PyArrow/Metal/Metal, PyArrow/DuckDB/Metal/Metal. Each Metal call copied fresh id4/v1/v2/v3 snapshots of 400/400/400/800 MB; allocation reuse did not reuse input values. All phases are inclusive/nested; raw events and exclusive times remain in the receipts. Resource accounting and wrapper overhead are included in the diagnostic whole-call time.

| Version | Whole median (range) ms | Imports median ms | Native median ms | Host-wait median ms | GPU median ms | pandas finish median ms |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 47.947 (45.337–48.753) | 26.985 | 19.187 | 4.767 | 4.102 | 0.457 |
| First prototype | 47.758 (46.574–50.063) | 27.320 | 19.293 | 4.121 | 3.568 | 0.470 |

Each row summarizes six timed Metal calls; the separately retained initial Metal warmups took **208.494 ms** before and **186.591 ms** in the first prototype. These initial calls include new allocations and are not pooled with warm repetitions. The native call encompasses GPU submission/wait and CPU floating-point finishing; their timing boundaries overlap the inclusive Python wrapper and are not added to it.

## Same-process four-arm screen

A separate uninstrumented process used independent previous/candidate contexts and one four-round Williams cycle, with both CPU peers and one warmup per arm. This tests a different memory/order setting from the single-context profiles.

| Arm | Four-call median ms | Minimum–maximum ms |
|---|---:|---:|
| before | 45.856 | 44.209–53.034 |
| candidate | 48.650 | 46.576–52.634 |
| duckdb | 72.003 | 69.944–83.630 |
| pyarrow | 265.858 | 265.306–273.941 |

The first prototype won **1/4** matched rounds and changed median latency by **+6.09%**. This screen does not support an end-to-end speedup or reduced warm-call variability. Both contexts continued to show short warm host waits. It does not establish a specific page, compression, disk, CPU-peer or driver-lock cause.

## Reproducible evidence

The original profile driver and provenance helper remain byte-identical for both profiles. Complete source snapshots and native pins were checked before/after each run. The separate [supplementary provenance receipt](supplementary-provenance.json) records post-run native/shader/tool checks and exact protected-source equality from qualified native source `4bf3f08` to baseline checkout `c865a2b`. The original profile driver did not separately hash its shader inside its own pre/post guard; that limitation is explicit. Candidate precommit build bytes were matched to committed `af2de6e`.

- [Baseline profile](baseline-100m-profile.json) and [log](baseline-100m-profile.log)
- [First-prototype profile](candidate-100m-profile.json) and [log](candidate-100m-profile.log)
- [Four-arm screen](paired-100m-screen.json) and [log](paired-100m-screen.log)
- [Profile driver](profile_q4.py), [screen driver](screen_q4.py) and [pins](q4_evidence.py)
