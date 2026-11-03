# Metal Arrow S0 evidence

Generated: 2026-11-03T18:00:50.434705+00:00. Size: **large**. Overall: **pass**.

Reference pipelines and feasibility probes only. No accelerated backend or speedup is claimed. Timing includes the materialization boundaries described in each manifest.

## Contracts

| Suite | Contract | Status |
|---|---|---|
| harness | source_identity_unchanged | pass |
| graph | graph.source_ingress_and_offset_gaps | pass |
| graph | graph.build_provenance | pass |
| graph | graph.sorted_exact_ids | pass |
| graph | graph.edges_snapshot_isolates | pass |
| graph | graph.checked_limits | pass |
| graph | graph.canonical_order_transpose | pass |
| graph | graph.proposed_adapter_gap | pass |
| graph | graph.native_descriptor_cpu_boundary | pass |

## Incumbent baselines

| Workload | Status | Rows | Iterations | Median ms | p95 ms |
|---|---|---:|---:|---:|---:|
| G1 | pass | 4194304 | 3 | 87.378 | 98.123 |

P1 timings sum its three dtype variants; they are not a single-frame latency. G1 and GEO1 include the current consumer's construction and first query; reused queries are separate in JSON. Samples are sequential in one process, with no performance qualification or confidence interval for a speedup.

- G1 output SHA-256: `0af3dab6f14172b556945012df114c9d376ec41ec83ec7872eaf60ed09d5288f`.

## Physical calibration

Status: **not requested**.


## Scope and remaining gates

- Exact dependency, source, workload and native binary hashes are in the JSON companion.
- The all-suite run includes frozen synthetic fixtures and pinned real aviation data. Independent cold-process/RSS observations are recorded separately by bench.s0.profile.
- Native descriptor consumer prototypes and a reservation reference model are exercised; production adapters, cross-allocator admission and CPU/GPU algorithms belong to S1/S2. Optional Arrow hooks are excluded pending their safety experiments.
- Older supported macOS and physically modest-memory hardware remain unqualified. Constrained-budget tests do not replace testing those environments.
- Canonical immutable data requires a reported owned copy before arbitrary MLX compute: aliasing/lifetime success does not prove protection against MLX input donation.
- Process RSS is a cumulative high-water observation, not per-consumer GPU or cross-allocator live memory. See the decisions document for admission requirements.
