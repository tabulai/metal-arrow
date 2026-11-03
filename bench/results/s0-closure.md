# S0 closure — 2026-10-20

**S0 is complete for the two named reference environments. S1 has not started.**

The [machine-readable record](s0-closure.json) hashes the evidence and verifies every required gate. All six full reports and six isolated process profiles pass. Sources, fixtures and output checksums agree across both Macs. This is feasibility and incumbent baseline evidence; no Metal Arrow acceleration or production adapter is claimed.

| Host | Environment | Tests | Full reports |
|---|---|---|---|
| M4 Max | 128 GiB; macOS 26.6.2; CPython 3.13.3 | 89 Python, 2 native; CPU ASan/UBSan pass | [Smoke](s0-closure-m4-smoke.md), [medium](s0-closure-m4-medium.md), [large](s0-closure-m4-large.md) |
| M1 Ultra | 128 GiB; macOS 26.5.1; CPython 3.13.11 | 89 Python, 2 native; no skips | [Smoke](m1-ultra/s0-closure-m1-smoke.md), [medium](m1-ultra/s0-closure-m1-medium.md), [large](m1-ultra/s0-closure-m1-large.md) |

Each full report passes 32 contracts and six pipelines: P1/G1/GEO1 plus their pinned real aviation counterparts. Smoke and large use three repetitions, medium twenty. All include physical allocation/wrapping, first-touch, warm/short-idle and bandwidth observations. Graph baseline telemetry reports its actual incumbent CPU route; this does not count as a new core GPU algorithm.

## Closed S0 work

- **Arrow empty chunks:** an explicit import helper canonicalizes empty sliced chunks while retaining nonempty buffers, dictionaries, schema and metadata. Raw PyArrow 20 failure remains diagnostic. Unsupported normalization layouts reject explicitly.
- **Consumer ownership:** real native descriptors with nonzero offsets survive producer deletion through graph/geometry boundary prototypes. Existing constructor/domain copies are disclosed.
- **Build provenance:** each graph extension matches recorded source, headers, tools, configuration and package.
- **Real workloads:** frozen airport/route/country data, licensing, independent oracles and checksums cover all three consumers.
- **Memory protocol:** checked reservation, concurrent admission, rollback and unique-allocation alias accounting are exercised as a reference model; actual shared allocations demonstrate ownership and counter gaps.
- **Interchange policy:** immutable canonical data is copied before arbitrary MLX computation. The pinned MLX version can mutate temporary borrowed inputs through donation; the safe copy route preserves the original.
- **Architecture decisions:** primitive/numerical inventory, ownership rules, estimates and all six original feasibility dispositions are recorded in the [scope](../../docs/s0/closure-scope.md) and [decisions](../../docs/s0/decisions.md).

## Process memory observations

Medium profiles use three fresh processes per suite with a 1 GiB RSS observation budget. Large profiles use a 4 GiB budget: three processes on M4, one on M1. The application fixture is fixed-size in both profiles. Extra graph CPU profiles use three processes. Cold process wall time includes interpreter/import/preparation/oracle overhead; pipeline timing remains separate.

| Host/size | pandas peak RSS MiB | graph | geospatial | real applications |
|---|---:|---:|---:|---:|
| [M4 medium](s0-profile-m4-medium.md) | 167.5 | 153.4 | 165.2 | 147.2 |
| [M4 large](s0-profile-m4-large.md) | 716.1 | 922.7 | 533.4 | 150.6 |
| [M1 medium](m1-ultra/s0-profile-m1-medium.md) | 168.9 | 156.7 | 164.8 | 149.7 |
| [M1 large](m1-ultra/s0-profile-m1-large.md) | 717.6 | 923.6 | 535.5 | 150.0 |

RSS budgets detect/terminate over-budget workers after allocation; they do not enforce GPU allocation admission. Arrow/MLX/RSS metrics overlap and are not summed. Unknown internal graph allocations remain unknown.

## Remaining qualifications

Both machines have 128 GiB and run macOS 26. Neither macOS 15 runtime nor physically lower-memory hardware is qualified. Production storage/allocator integration, native CPU/GPU primitives and three production adapters remain S1/S2 work. Speedup, pressure, contention, long-idle, packaging and soak acceptance remain later gates. Optional Arrow hooks and generic asynchronous interchange are excluded.

The pre-run [capability manifest](../workloads/s0-capabilities.json) retains pending status fields to preserve its frozen hash; this closure record resolves them. Historical failed and preliminary reports are retained as described in the [evidence index](README.md).
