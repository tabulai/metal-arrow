# Q4 diagnostic evidence

These diagnostic and regression-check results are separate from the official 136-output,16-round-per-size Q4 comparison. Every warmup, transition, slow call and completed result remains archived. The studies progressed from a non-reproducing short screen to the original historical-control setting, then a same-image copy-lane reversal and final qualified checks.

- [Initial profiles and short four-arm screen](initial/README.md): 46 fully validated outputs; the original warm wait tail was not reproduced.
- [Large-copy4→8→16→4 reversal](copy-lanes/README.md): 44 fully validated outputs and 25 focused copy checks; instrumented diagnostic scope.
- [Final ancillary audit](ancillary-audit.json):36 final historical-setting outputs plus 20 bounded J4/J5 outputs passed; full final production qualification remains in the parent report.

## Original-schedule replays

Each replay uses the exact unchanged published Q4 worker and original 8-round schedule, including its historical `540fd` raw-sort `before` control. The selected public Metal arm is named `candidate` by that old worker. Previous `c865`, first-prototype `af2` and final `b63` are separate runs; their statistics are not paired across runs or pooled with the official comparison.

| Selected public Metal arm | Median ms | Minimum–maximum ms | Host-wait minimum–maximum ms |
|---|---:|---:|---:|
| Previous c865 | 61.722 | 48.568–82.547 | 4.280–35.154 |
| First float-resource prototype af2 | 63.054 | 44.808–73.074 | 3.675–22.395 |
| Final optimized b63 | 42.920 | 34.431–57.750 | 3.973–22.887 |

The original setting reproduced long waits. Removing the float64 GPU operand shortened observed slow waits in the first prototype without lowering that separate-run median. The final combined change improves the observed whole-call times, but **four of its eight calls still have 20–23 ms host waits**. This does not identify an OS page, compression, disk or driver-lock cause.

- [Previous public-arm raw](original-baseline/q4-100m.json) and [manifest](original-baseline/run.json)
- [First-prototype raw](original-first-prototype/q4-100m.json) and [manifest](original-first-prototype/run.json)
- [Final public-arm raw](original-final/q4-100m.json) and [manifest](original-final/run.json)

## Bounded join checks

The shared copy route was checked on J4/J5 at 100M, using current `c865` and final `b63` public pandas APIs in separate contexts. Each query ran one warmup per arm plus four balanced AB/BA rounds: 20 complete payload validations in total. This scoped check does not establish a general join speedup or remove timing variability.

| Query | Previous median ms | Optimized median ms | Previous / optimized range ms | Optimized wins |
|---|---:|---:|---:|---:|
| J4 | 516.639 | 455.649 | 456.205–1589.659 / 363.551–570.279 | 3/4 |
| J5 | 2452.918 | 1661.728 | 1585.745–3683.693 / 1374.185–4683.539 | 3/4 |

The optimized J5 **4683.539 ms** sample remains included. Both versions retain variable join latency. [J4 raw](join-guards/j4-100m.json), [J5 raw](join-guards/j5-100m.json), [guard worker](join-guards/join_guard.py), [ancillary auditor](audit_q4_ancillary.py).

The original worker emits no raw wall-clock start/end fields; its frozen wrapper records the complete child interval. The ancillary audit checks that wrapper interval after the official run and checks serial bounded-guard timestamps. Complete payload validation runs outside call timers.

All diagnostic archives together contain 218 validated outputs: 46 initial +72 previous/first-prototype historical-setting+44 copy-lane+36 final historical-setting+20 joins. These are not counted in the official 136 outputs. No native binaries or multi-gigabyte fixtures are duplicated here. [File hash manifest](sha256.json).
