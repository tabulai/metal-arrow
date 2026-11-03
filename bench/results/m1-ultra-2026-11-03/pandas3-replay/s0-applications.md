# Metal Arrow S0 evidence

Generated: 2026-11-03T18:10:35.212937+00:00. Size: **smoke**. Overall: **pass**.

Reference pipelines and feasibility probes only. No accelerated backend or speedup is claimed. Timing includes the materialization boundaries described in each manifest.

## Contracts

| Suite | Contract | Status |
|---|---|---|
| harness | source_identity_unchanged | pass |
| applications | application.fixture_integrity | pass |
| applications | application.P1_REAL.oracle | pass |
| applications | application.G1_REAL.oracle | pass |
| applications | application.GEO1_REAL.oracle | pass |

## Incumbent baselines

| Workload | Status | Rows | Iterations | Median ms | p95 ms |
|---|---|---:|---:|---:|---:|
| P1_REAL | pass | 871 | 3 | 6.002 | 7.163 |
| G1_REAL | pass | 6554 | 3 | 0.550 | 43.335 |
| GEO1_REAL | pass | 871 | 3 | 8.584 | 26.554 |

P1 timings sum its three dtype variants; they are not a single-frame latency. G1 and GEO1 include the current consumer's construction and first query; reused queries are separate in JSON. Samples are sequential in one process, with no performance qualification or confidence interval for a speedup.

- P1_REAL output SHA-256: `38487504d4b2e5fdf4e9f254c5c22bc95a871118f02262a27a2daadd51496384`.
- G1_REAL output SHA-256: `3f7e1a4e07d20f35d28cc9c59dd55d8fa5f308196b690008559037f28dff23e3`.
- GEO1_REAL output SHA-256: `360d1f1424d1a622e1efdbfe7c46d9a54007170f101ea06176ae9d02ad74df60`.

## Physical calibration

Status: **not requested**.


## Scope and remaining gates

- Exact dependency, source, workload and native binary hashes are in the JSON companion.
- The all-suite run includes frozen synthetic fixtures and pinned real aviation data. Independent cold-process/RSS observations are recorded separately by bench.s0.profile.
- Native descriptor consumer prototypes and a reservation reference model are exercised; production adapters, cross-allocator admission and CPU/GPU algorithms belong to S1/S2. Optional Arrow hooks are excluded pending their safety experiments.
- Older supported macOS and physically modest-memory hardware remain unqualified. Constrained-budget tests do not replace testing those environments.
- Canonical immutable data requires a reported owned copy before arbitrary MLX compute: aliasing/lifetime success does not prove protection against MLX input donation.
- Process RSS is a cumulative high-water observation, not per-consumer GPU or cross-allocator live memory. See the decisions document for admission requirements.
