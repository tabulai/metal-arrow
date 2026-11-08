# H2O Q4 current-version comparison on M1 Ultra

Measured optimized version `b63bddbe0f9d8051184801a98fb2dd49804af0a8` against previous-main `c865a2beb6a2ecfc2cfd066379331bac29c68672` and CPU peers on November 8, 2026. This is a separate paired experiment; the earlier all-ten-query results are not pooled or revised. Times are wall-clock milliseconds from a prepared pandas frame through a fully materialized pandas result.

| Rows | Previous Metal Arrow | Optimized Metal Arrow | DuckDB | PyArrow |
|---|---:|---:|---:|---:|
| 10M | 8.18 | **8.09** | 10.10 | 30.22 |
| 100M | 46.90 | **34.47** | 74.81 | 267.50 |

The production change uses up to 16 copy workers for Metal payloads of at least 256 MiB, retaining the existing policy for smaller copies. Small dense grouped reductions omit the float64 operand from GPU resources and GPU NaN validation. The mandatory CPU scan validates NaNs and keeps the same exact floating-point reduction order; snapshots and public pandas semantics remain unchanged.

All four arms ran 16 balanced Williams rounds at each size, plus one retained warmup per arm: **128 timed outputs + 8 warmups =136 full validations**. All samples are retained; warmups are excluded from the statistics below.

| Rows | Engine | Median ms | Minimum–maximum ms | IQR ms | MAD ms |
|---|---|---:|---:|---:|---:|
| 10M | Previous Metal | 8.183 | 6.863–8.901 | 0.684 | 0.375 |
| 10M | Optimized Metal | 8.087 | 7.133–9.336 | 1.162 | 0.534 |
| 10M | DuckDB | 10.096 | 9.557–11.072 | 0.583 | 0.159 |
| 10M | PyArrow | 30.224 | 29.500–30.443 | 0.248 | 0.124 |
| 100M | Previous Metal | 46.898 | 43.214–97.236 | 5.112 | 2.382 |
| 100M | Optimized Metal | 34.467 | 33.037–37.651 | 1.029 | 0.514 |
| 100M | DuckDB | 74.809 | 68.464–80.268 | 3.943 | 2.237 |
| 100M | PyArrow | 267.501 | 264.677–272.111 | 1.941 | 1.110 |

![All 16 timed previous and optimized Metal calls at each size](q4-latency.svg)

IQR uses inclusive linear quartiles; MAD is the median absolute deviation from the sample median. These descriptive statistics summarize this run, not a population confidence interval.

| Rows | Compared with | Other/candidate median-time ratio | Median matched ratio | Optimized wins/ties/losses | Optimized latency change |
|---|---|---:|---:|---:|---:|
| 10M | Previous Metal | 1.012× | 1.041× | 10/0/6 | -1.18% |
| 10M | DuckDB | 1.248× | 1.272× | 16/0/0 | -19.90% |
| 10M | PyArrow | 3.738× | 3.735× | 16/0/0 | -73.25% |
| 100M | Previous Metal | 1.361× | 1.375× | 16/0/0 | -26.51% |
| 100M | DuckDB | 2.170× | 2.135× | 16/0/0 | -53.93% |
| 100M | PyArrow | 7.761× | 7.751× | 16/0/0 | -87.12% |

Ratios above 1 favor the optimized version; positive latency changes mean slower. Matched ratios compare calls in the same scheduled round. Engine calls are sequential, not simultaneous.

## Method and validation

The M1 Ultra has 20 CPU cores, 64 GPU cores and 128 GiB memory. Packages: pandas 3.0.5, NumPy 2.3.5, DuckDB 2.0.0, PyArrow 23.0.0; both peers use 20 threads. The machine is shared and unisolated. The [run manifest](run.json) retains load, aggregate GPU utilization and swap snapshots; no specific background-process count is inferred.

Canonical unsorted H2O fixtures use seed 108, K=100 and no source missing values. Q4 groups by int32 id4 and computes means of int32 v1, v2 and float64 v3, returning 100 groups. Both Metal arms use `group_aggregate(...,execution="gpu",output="pandas")` on the same frame, in separate Python namespaces and native contexts. Each call imports four fresh snapshots totaling 200 MB at 10M or 2 GB at 100M; zero input-value cache hits are required. Native allocation reuse does not reuse input values or answers.

Timing reuses the unchanged committed `public_call`, `arrow_call`, `duck_sql`, `record`, `SuiteOracle` and Williams schedule helpers. Metal snapshots/native work/pandas construction and PyArrow pandas-to-Arrow conversion/query/pandas output are timed. **DuckDB registration is outside timing**; its 20-thread pandas scan/query/`.df()` is timed. Fixture reads, common-frame/context setup, garbage collection and full validation are outside timing. No Python timing wrappers or native diagnostic instrumentation are present in official calls.

Each complete output is compared with the pinned Polars oracle. Keys/schema/dtypes are exact; means use the existing `atol=rtol=1e-11` check. Each Metal output also requires one GPU operation, one command buffer, two dispatches, four fresh imports, 20 bytes/row and zero input-value cache hits. The independent [audit](audit.json) checks every recorded validation, schedules, source/native identities and recomputes medians, spreads and paired comparisons.

Fresh candidate qualification recorded **787 passes, 95 explicit skips and no failures/errors**, across all eight CPU/Metal/native/Python/integration/compatibility scopes. Previous-main Python `c865a2b` reuses the qualified native image built from `4bf3f08`; exact Git mode/blob equality across runtime, Python, test, benchmark and vendored sources (excluding result archives) justifies that reuse. It is not described as a native build from `c865a2b`.

## Historical-setting replay and bounded join checks

The original eight-round Q4 schedule includes its historical `540fd` raw-sort control, which exercises a different memory/order setting from the current-baseline paired comparison. Separate replays retained all outputs; their medians are not pooled with the official table.

| Public Metal arm | 100M median ms | Minimum–maximum ms | Host-wait minimum–maximum ms |
|---|---:|---:|---:|
| Previous c865 | 61.722 | 48.568–82.547 | 4.280–35.154 |
| First float-resource prototype af2 | 63.054 | 44.808–73.074 | 3.675–22.395 |
| Final optimized b63 | 42.920 | 34.431–57.750 | 3.973–22.887 |

The final replay still had **4/8 host waits of at least 20 ms**. The earlier baseline replay reproduced the original warm wait tail. The first float-resource prototype shortened its slow-wait intervals but did not improve the separate-run median; the final combined change improved the observed whole-call times while leaving a long-wait regime. This evidence does not identify a specific page, compression, disk or driver-lock cause.

The initial single-context instrumented profiles and short current-baseline four-arm screen had not reproduced the tail; these negative findings remain archived. A separate 44-output instrumented same-image copy-cap reversal (4→8→16→4) found whole-call medians 50.072→45.090→35.268→49.125 ms and import medians 29.103→23.811→14.591→28.175 ms. Those fixed-order diagnostic samples are separate from the uninstrumented final comparison.

The shared copy change also received a bounded two-Metal-arm check on J4/J5 at 100M rows: one warmup per arm plus four balanced AB/BA rounds per query, **20 complete payload validations**. These checks are scoped to gross regressions and do not replace the full join suite.

| Join | Previous median ms | Optimized median ms | Previous / optimized ranges ms | Optimized wins |
|---|---:|---:|---:|---:|
| J4 /100M | 516.639 | 455.649 | 456.205–1,589.659 / 363.551–570.279 | 3/4 |
| J5 /100M | 2,452.918 | 1,661.728 | 1,585.745–3,683.693 / 1,374.185–4,683.539 | 3/4 |

[All diagnostic controls, qualifications, raw calls and replay](diagnostics/README.md)


## Provenance and replay

Candidate library SHA-256: `f7ae2b7251d4715e13ab2986da4eb778609897ed55104720f17666edb32a3f26`. Candidate shader SHA-256: `a81962de7e14510e62905467d735f153e15b720f9e6339e90ddfa3a4fdf7a0ba`. Previous library SHA-256: `c1e8826152c5a5b9cc9ff3753939702a00b70fad629761db85b8511bbe3f53cf`. Previous shader SHA-256: `cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294`. Candidate qualification SHA-256: `e07fa750a123252a1a02e08dc585121e1a8d6320a3a403b68a4ceea89ceb83e4`.

The [serial runner](run_q4.py), [worker](q4_worker.py), [pins](q4_evidence.py), [auditor](audit_q4.py), [candidate qualification](qualification/checks.json), [baseline qualification](baseline-qualification/checks.json) and exact start/end source snapshots are archived. `run.json` records every exact worker argv, environment settings, source/native/tool hashes, and logs. Replay requires the pinned source checkouts, native images and canonical fixtures at verified paths; the source and qualification guards must pass. Use a fresh output directory.

```sh
python -B audit_q4.py /absolute/path/to/report --rehash-large > /absolute/path/to/report/audit.json
python -B write_q4_report.py /absolute/path/to/report --check
```

[Retained diagnostic history](diagnostics/README.md)
[Earlier all-query suite](../h2o-merged-groupby-pandas-m1-ultra-2026-11-08/README.md)
