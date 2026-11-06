# R4 pandas qualification on Apple M4 Max

This run covers the frozen pandas 3.0.5 and 3.1.1 locks on the M4 Max.
The M1 Ultra was withheld by request. Each comparison uses the installed
version of stock pandas in a separate process. The candidate uses the R4
pilot switch with ordinary size thresholds. Each unique-key check, pandas
indexer, gather, conversion and result construction is inside the timer.
First use also includes importing and enabling the adapter.

**Keep the relational routes opt-in on both M4 versions.** The
16M speed gates passed, but 42 of 90 controls on 3.0.5 and 41 of 90 on
3.1.1 exceeded the 1.10 latency limit. All 6,712 timed trials matched
their oracles and met their memory budgets. At the original
262,144-row grouped-sum cutoff, the upper bound for the cache-miss p95
ratio was 1.14 on 3.0.5 and 1.13 on 3.1.1. At 1,048,576 rows on 3.1.1,
frame selection after idle took 17.96 ms versus 12.04 ms for stock. The
large-input speedups justify another round of small-input and idle routing
work. Keep broader joins, additional reductions and I/O outside that effort.

## 16M Arrow performance gate

Both pandas versions passed the binding speed gates on the M4 Max.
Times are end-to-end medians in milliseconds. Each interval is the
simultaneous 95% bound for the stock/candidate speedup.

| pandas | Regime | Stock | Shipped adapter | Candidate | Speedup | Simultaneous interval |
|---|---|---:|---:|---:|---:|---:|
| 3.0.5 | First use | 622.74 | 655.75 | 206.41 | 3.02× | 2.89–3.12× |
| 3.0.5 | Resident | 589.20 | 540.10 | 106.67 | 5.52× | 5.33–5.61× |
| 3.1.1 | First use | 521.49 | Unavailable | 203.29 | 2.57× | 2.53–2.61× |
| 3.1.1 | Resident | 492.73 | Unavailable | 107.32 | 4.59× | 4.50–4.75× |

On 3.0.5 the simultaneous lower bounds against the shipped adapter were
3.06× on first use and 4.89× on repeated use. The unique-key join accounted
for most of the gain on both versions. Disabling just that route raised the
resident median to 519.61 ms on 3.0.5 and 426.64 ms on 3.1.1. The 440
binding trials matched their frozen results and stock intermediate layouts.
[3.0.5 raw binding and ablations](305-binding.json.gz) · [3.1.1 raw binding and ablations](311-binding.json.gz)

| Route disabled | 3.0.5 first use | 3.0.5 resident | 3.1.1 first use | 3.1.1 resident |
|---|---:|---:|---:|---:|
| Frame filter | +6.52 ms | +6.01 ms | +3.67 ms | +3.36 ms |
| Unique-key left join | +424.43 ms | +412.94 ms | +328.32 ms | +319.33 ms |
| Grouped sum | +15.73 ms | +15.40 ms | +11.74 ms | +10.98 ms |

The table gives the change in the full pipeline's median when one route is
disabled. On both versions, each timed resident call took one hit on a native
export (64,932,160 bytes) and imported seven foreign inputs (369,019,202
bytes). The raw records separate process startup, input preparation, adapter
enablement, native accounting and process footprint.

At 64M rows, the resident median on 3.0.5 fell from 2,251 ms to 435 ms
(5.18×). On 3.1.1 it fell from 1,855 ms to 432 ms (4.30×). These are
two-pair diagnostics. The candidate peaked at about 4.75 GiB of process
footprint and 2.50 GiB of native charged memory on each version, within the
respective 48 and 24 GiB limits. Native allocations can contribute to the
process footprint, so these peaks are reported separately.
[3.0.5 scaling](305-scale.json.gz) · [3.1.1 scaling](311-scale.json.gz) ·
[3.0.5 miss, idle and retained output](305-diagnostics.json.gz) · [3.1.1 miss, idle and retained output](311-diagnostics.json.gz)

## Where the provisional cutoffs missed

| pandas | Miss controls passed | Resident passed | Idle passed | Decision |
|---|---:|---:|---:|---|
| 3.0.5 | 17/30 | 19/30 | 12/30 | Keep relational hooks opt-in |
| 3.1.1 | 20/30 | 17/30 | 12/30 | Keep the package range on 3.0.x |

Each version has all 90 comparisons at 20 paired trials. Twelve comparisons
per version sum the three P1 dtype times within a block. The two withheld
M1 cells are listed separately in the [machine-readable decision](gate.json).
The [fallback records](fallback/README.md) cover ordinary enablement after
the failed controls.

These are medians from 20 pairs after 3.5 seconds idle before each timed arm.
The last column is the upper 95% bound for candidate/stock p95 latency.

| pandas | Operation at its cutoff | Rows | Stock | Candidate | p95 upper bound |
|---|---|---:|---:|---:|---:|
| 3.0.5 | Frame filter | 1,048,576 | 11.79 ms | 16.33 ms | 1.60 |
| 3.1.1 | Frame filter | 1,048,576 | 12.04 ms | 17.96 ms | 1.55 |
| 3.0.5 | Unique-key left join | 262,144 | 17.32 ms | 16.51 ms | 1.095 |
| 3.1.1 | Unique-key left join | 262,144 | 14.31 ms | 16.61 ms | 1.28 |
| 3.0.5 | Grouped sum | 262,144 | 8.66 ms | 14.78 ms | 1.80 |
| 3.1.1 | Grouped sum | 262,144 | 8.87 ms | 14.41 ms | 1.72 |

The first follow-up worth funding is to find the smallest input where the
unique-key join still beats stock on each version after idle. It provided
the largest 16M gain and already cleared the idle cutoff on 3.0.5. The
filter and grouped sum should stay on pandas at the tested idle cutoffs.
[3.0.5 idle controls](305-idle.json.gz) · [3.1.1 idle controls](311-idle.json.gz)

## Decision rules

For each version, the 16M Arrow pipeline must beat stock by at least 1.25× on
both first use and repeated use. The simultaneous interval must exclude 1×.
On pandas 3.0.5 the candidate must also beat the pinned adapter by the
simultaneous-interval criterion. The existing package excludes 3.1.1 and
stock is its incumbent. Each binding result uses 20 randomized blocks.
The three single-route ablations retain the other relational and legacy
routes. Timed counters, per-trial input and output hashes, stage-oracle
checks, layouts, warnings and memory peaks are in the raw records.

The independent latency controls cover both P2 dtype variants at smoke and
1M, 16M default dtypes, the three frozen P1 sizes, P1_REAL and each
relational cutoff at T−1, T and T+1 rows. The upper 95% paired bootstrap
bound for **both** candidate/stock median and nearest-rank p95 must be
at most 1.10. Cache miss, resident and 3.5-second idle cases are judged
separately. The 64M workload is a scaling diagnostic. The statistical
procedure uses 100,000 paired resamples with seed 20261106 and a conservative
family of twelve simultaneous binding comparisons. [Frozen specification](../../../workloads/pandas-p2.json)
· [Scope ADR](../../../../docs/adr/0008-pandas-p2-relational-pilot.md)

## Sources and environments

Each version passed 65 local tests on Metal and 64 on the CPU-only M4
build, with the Metal-only check skipped there. The tests exercised a 1 MiB
native budget with same-context retry, the 32-bit row limit with shared Arrow
chunks, and skewed, fragmented data with nulls. The six selected upstream
pandas modules matched stock across all 31,962 outcomes on 3.0.5 and
all 30,308 on 3.1.1. Stock and the candidate both failed the same 72 pandas
3.1.1 plotting cases in this environment. [Validation record](validation.json)

Both environments used macOS 26.6.2, Python 3.13.3, PyArrow 20.0.0 and
NumPy 2.5.2. The R4 candidate is a working tree based on
`3eb13c4ff2f2a02b1b101ccc595ec685948c988e`. The measured Python package
SHA-256 is `2338d903173217c7890219e9f01a41556e27de211cac646ad7522f44b8eba3c1`
and the native library SHA-256 is
`f956e8d88900bcfa0be194800a825de4e743a0952720c96971bb8fca41e8a059`.
Each raw report carries the candidate, workload and measurement source
fingerprints. The pinned incumbent uses the clean commit and its own library.
The measurement checkout also contained independent Polars importer changes.
These hashes identify that historical checkout. A clean build of the pandas
changes has its own package and library fingerprints.
The R1-only cache change and the original 3.0.5 R3 measurements have separate
records. [R0/R1 baselines](../r0-r1-2026-11-06/README.md) ·
[R3 measurements on pandas 3.0.5](../r3-m4-max-2026-11-06/README.md)

## Reproduction

Use an isolated checkout containing this implementation. Keep the clean
shipped adapter in a separate checkout. The staged dependency edit admits
the pinned 3.1.1 wheel only for testing. Applying it reproduces the measured
`pyproject.toml` SHA-256
`12c0b0d16e3d200615b33a3249b7a20807127fb23da63184b72ef4a1b6ec5ad6`.
Set `P4_PY305`, `P4_PY311`, `P4_CANDIDATE_LIB`, `P4_BASELINE_ROOT`
and `P4_BASELINE_LIB` to the local paths. The driver checks the M4 Max and
the exact dependency versions before timing. [Matrix driver](../../../pandas_dropin/p4_matrix.sh)
· [Private staging edit](../../../pandas_dropin/r4-staging.patch)

```sh
git apply bench/pandas_dropin/r4-staging.patch
bench/pandas_dropin/p4_matrix.sh qualify all .build/r4-reproduction
```

The matrix driver uses one timing lane. The offline gate reads completed
reports, verifies their provenance, and assesses matched blocks and cell
coverage. It can audit future data from another host only under an explicit
policy declaring that host's own tested thresholds and baseline eligibility.
To replay the archived M4 decision from the repository root:

```sh
records=bench/results/pandas-dropin/r4-m4-max-2026-11-06
mkdir -p .build
python3 -B -m bench.pandas_dropin.p4_gate --source "$records/candidate-source.json" \
    --out .build/r4-archived-gate.json "$records"/*.json.gz
```
