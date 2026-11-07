# J5 allocation and buffer reuse on M1 Ultra

This run measures implementation **`2036ba24fccc1c998a20a1fb73322fccbc2e7c3e`** against merged baseline **`ad62b1549b498a5221629045035189865dd78062`**. It includes all five joins at 10M/100M against unchanged DuckDB/PyArrow adapters and a separate paired J5 before/after comparison. All **246 benchmark outputs** passed full validation; the separately instrumented cache-cap diagnostic adds 12 checked outputs. The separately instrumented rejected residency prototype adds 27 checked outputs; its timings are also excluded from all benchmark medians.

Metal Arrow had the lowest median in **all ten cases** and finished first in **60 of 60 timed rounds**. Times are median wall-clock **milliseconds** from pandas inputs through complete pandas output.

| Query | Operation | 10M Metal Arrow | 10M DuckDB | 10M PyArrow | 100M Metal Arrow | 100M DuckDB | 100M PyArrow |
|---|---|---:|---:|---:|---:|---:|---:|
| J1 | Small inner join on id1 | **28.56** | 252.29 | 120.83 | **264.48** | 2,326.97 | 1,058.83 |
| J2 | Medium inner join on id2 | **36.64** | 290.77 | 127.17 | **480.25** | 3,456.47 | 1,371.45 |
| J3 | Medium left join on id2 | **74.12** | 480.65 | 165.17 | **783.20** | 5,104.18 | 1,794.83 |
| J4 | Medium inner join on categorical id5 | **41.26** | 308.68 | 140.41 | **542.96** | 3,627.45 | 1,580.19 |
| J5 | Large inner join on id3 | **84.79** | 385.49 | 507.04 | **5,425.28** | 12,842.34 | 7,322.29 |

## Paired J5 before and after

In the separate paired J5 comparison, previous/current median ratios were **0.99× at 10M** and **2.57× at 100M**; ratios above 1 favor the new version.

| J5 size | Previous Metal, ms | Current Metal, ms | Previous / current median | Current paired wins | Previous range, ms | Current range, ms |
|---|---:|---:|---:|---:|---:|---:|
| 10M | 80.17 | 80.63 | 0.99× | 4/8 | 76.53–81.81 | 61.66–94.84 |
| 100M | 4,470.66 | 1,742.31 | 2.57× | 6/8 | 1,450.90–7,193.80 | 1,246.46–4,242.07 |

| J5 size / version | Native allocations / call | Cache reuses / call | GPU time range, ms | Host wait range, ms | Idle cache after output release, GB |
|---|---:|---:|---:|---:|---:|
| 10M / Previous Metal | 0 | 51 | 41.80–46.18 | 59.23–64.09 | 1.317 |
| 10M / Metal Arrow | 0 | 51 | 42.33–45.98 | 44.01–78.64 | 1.317 |
| 100M / Previous Metal | 3 | 48 | 577.29–592.50 | 1,022.00–6,626.53 | 11.498 |
| 100M / Metal Arrow | 0 | 51 | 578.54–588.85 | 913.55–2,846.05 | 14.723 |

Ratios above 1 favor current Metal. The displayed ratio divides medians; raw receipts also preserve every per-round ratio. The paired run contains eight rounds and two independently verified Metal contexts. Its current-version times differ from the three-engine suite because interleaving, retained memory and host conditions differ. Use the paired data for implementation gains. [Paired report](../h2o-j5-allocation-pandas-m1-ultra-2026-11-07-paired/README.md) · [Paired audit](../h2o-j5-allocation-pandas-m1-ultra-2026-11-07-paired/audit.json)

## Variability and the allocation diagnosis

**J5 at 100M still has timing tails:** its three-engine median was **5.425 s**, with a **1.09–5.65 s** range, despite zero fresh native allocations and 51 cache reuses in every timed call. The separate paired before/after medians were **4.47 → 1.74 s (2.57×)**. The paired improvement does not establish that variability in the three-engine workload has been resolved.

The earlier merged J5/100M run had three fresh native allocations and 48 reuses in every timed call, while GPU time stayed near 0.58 s. Its Metal wall times ranged from about 1.13 to 5.34 s; the slower samples also had larger host waits. Other warm query/size cases had zero new native allocations. The fixed 12 GiB cache could not retain J5's complete recurring buffer set.

The baseline 12/20/12/20 GiB intervention restores allocation churn when shrinking and removes it after the larger cache fills. It does not reproduce the earlier five-second warm tails, so it establishes an allocation cost without claiming all driver, paging or host-load causes have been isolated. [Instrumented diagnostic, all phases and checks](diagnostics/README.md)

| J5/100M three-engine run | Metal median, ms | Metal range, ms | Population SD, ms | Coefficient of variation |
|---|---:|---:|---:|---:|
| Previous merged run (separate session) | 5,243.32 | 1,127.07–5,335.36 | 1,948.43 | 49.8% |
| Current full suite | 5,425.28 | 1,094.34–5,653.36 | 1,939.29 | 46.5% |

These are descriptive statistics over six timed samples per run, collected in different sessions. Population SD and coefficient of variation summarize those samples; they are not confidence intervals or a controlled historical speedup. All samples, including tails, remain in the medians. The paired table supplies the controlled before/after comparison.

| Current J5/100M engine | Median, ms | Range, ms | Population SD, ms | Coefficient of variation |
|---|---:|---:|---:|---:|
| Metal Arrow | 5,425.28 | 1,094.34–5,653.36 | 1,939.29 | 46.5% |
| DuckDB | 12,842.34 | 9,457.66–13,995.00 | 1,662.00 | 13.6% |
| PyArrow | 7,322.29 | 5,511.56–8,716.26 | 1,258.42 | 17.6% |

This second table describes all three engines in the same current six-round run. Metal GPU execution ranged 578.29–580.53 ms while its synchronous host waits ranged 806.41–2,829.93 ms. GPU execution remained stable as wall time and host wait varied. These observations do not isolate driver scheduling, paging or competing host activity as the remaining cause. The allocation improvement is verified; the residual timing variation remains unresolved.

## Isolated residency experiment

The separately instrumented off/on/off/on prototype also retained long J5/100M calls: request-off median 5,612.60 ms (range 5,520.00–5,770.64), request-on median 5,703.19 ms (range 5,593.36–5,786.18). All 27 completed outputs validated. The prototype is rejected for production and archived with every sample, command-buffer trace, request toggle, source patch, qualification and failed first attempt. Its timings are excluded from the benchmark medians. Actual requested set membership does not establish physical residency or identify the OS cause of the remaining delays. [Separate diagnostic evidence](residency-diagnostic/README.md)


## Full-suite ranges and allocation behavior

| Case / receipt | Metal range, ms | DuckDB range, ms | PyArrow range, ms | DuckDB / Metal median | PyArrow / Metal median |
|---|---:|---:|---:|---:|---:|
| [J1 · 10M](j1-10m.json) | 12.60–34.39 | 237.28–297.20 | 100.48–126.42 | 8.83× | 4.23× |
| [J2 · 10M](j2-10m.json) | 15.38–48.59 | 279.57–347.85 | 107.07–139.12 | 7.94× | 3.47× |
| [J3 · 10M](j3-10m.json) | 72.00–77.50 | 458.99–508.12 | 139.20–177.53 | 6.48× | 2.23× |
| [J4 · 10M](j4-10m.json) | 34.36–59.46 | 254.48–369.94 | 121.95–151.37 | 7.48× | 3.40× |
| [J5 · 10M](j5-10m.json) | 79.92–91.38 | 361.05–477.09 | 470.15–550.34 | 4.55× | 5.98× |
| [J1 · 100M](j1-100m.json) | 243.21–287.67 | 2,201.26–2,736.47 | 1,030.02–1,098.28 | 8.80× | 4.00× |
| [J2 · 100M](j2-100m.json) | 374.73–553.32 | 3,261.46–3,663.83 | 1,229.41–2,270.47 | 7.20× | 2.86× |
| [J3 · 100M](j3-100m.json) | 745.22–892.48 | 4,985.49–5,500.72 | 1,684.33–2,940.82 | 6.52× | 2.29× |
| [J4 · 100M](j4-100m.json) | 355.43–1,105.69 | 3,459.79–3,973.41 | 1,224.09–2,583.13 | 6.68× | 2.91× |
| [J5 · 100M](j5-100m.json) | 1,094.34–5,653.36 | 9,457.66–13,995.00 | 5,511.56–8,716.26 | 2.37× | 1.35× |

Peer/Metal ratios divide medians. All six timed calls are retained. The raw receipts include native GPU/host-wait counters, per-call allocations and reuses, peer materialization stages, cache snapshots before and after each record, and complete validation results.

| Case | Fresh native allocations / timed call | Cache reuses / timed call | Cache limit after call, GiB | Idle cache after output release, GB |
|---|---:|---:|---:|---:|
| J1 · 10M | 0 | 38 | 12.000 | 0.601 |
| J2 · 10M | 0 | 44 | 12.000 | 0.655 |
| J3 · 10M | 0 | 9 | 12.000 | 0.121 |
| J4 · 10M | 0 | 45 | 12.000 | 0.713 |
| J5 · 10M | 0 | 51 | 12.000 | 1.317 |
| J1 · 100M | 0 | 38 | 12.000 | 6.383 |
| J2 · 100M | 0 | 44 | 12.000 | 7.106 |
| J3 · 100M | 0 | 9 | 12.000 | 1.214 |
| J4 · 100M | 0 | 44 | 12.000 | 7.106 |
| J5 · 100M | 0 | 51 | 13.712 | 14.723 |

GB means 10^9 bytes; GiB means 2^30 bytes. Cache measurements are after validation and output release, outside timing. Retained idle buffers are accounted native storage, not process RSS. [Audit](audit.json) · [Audit code](audit_results.py) · [Run and host snapshots](run.json)

## Implementation and memory tradeoff

The automatic context cache starts at one quarter of the memory budget after external reservations. After each successful owned allocation it can grow to the observed owned-plus-cached physical storage, capped at one half of that available budget. Idle scratch from earlier phases counts toward the recurring working set; pending reservations and borrowed storage do not. This avoids repeatedly evicting large buffers between J5 calls when the full working set is larger than the initial cache target.

The hard context budget, admission-before-reuse policy, exact-capacity matching, least-recently-cached eviction and buffer initialization remain unchanged. Explicit `ma_context_set_cache_limit` values disable automatic growth permanently for that context, including zero; trimming frees idle storage without changing the limit or policy. Varying shapes can grow retained idle storage toward the half-budget cap. This trades more retained memory for fewer allocations. The baseline intervention retained 14.723 GB instead of 11.498 GB after releasing the result, an increase of about 3.00 GiB; the benchmark tables show the actual new-policy retention. Cached bytes remain charged and yield to new admissions. Live outputs are never recycled. No process-wide pool or persistent input residency is introduced; J5/100M still imports 5.8 GB per call. Python ownership, grouped kernels and join kernels are unchanged.

[Cache contract](../../../docs/s1/buffer-cache.md) · [Design amendment](../../../docs/adr/0004-context-buffer-cache.md) · [Public API](../../../include/ma_runtime.h)

## Timing and validation

The full suite runs each query and size sequentially in a fresh process. Each engine has one warmup and six timed calls, covering all six engine permutations: every engine occupies each position twice, and every ordered within-round adjacent pair occurs twice. That yields 21 checked outputs per case and 210 overall.

The separate paired J5 run uses one warmup and eight balanced AB/BA rounds per arm at each size, four of each order: 18 checked outputs per size and 36 overall. Before and current packages have separate Python namespaces, native contexts and explicitly verified native binaries. Each context has a 48 GiB budget. Two Metal contexts in the paired process have a different footprint from the one-context three-engine suite, so their absolute timings are not interchangeable.

Timing starts with the same prepared pandas frames and ends with a complete eager pandas result. It includes fresh key snapshots and fused-inner payload snapshots, categorical key alignment, native execution and output construction. DuckDB registration, SQL execution, numeric `.df()` export and category reconstruction are inside timing. PyArrow numeric `Table.from_pandas`, the full-payload join, `.to_pandas()` and category reconstruction are inside timing. File reads, common categorical preparation, context creation, garbage collection and full validation are outside timing. Peer adapters and the underlying timing helper are unchanged. Added allocator snapshots occur outside the timer.

Every case rehashes the canonical input and independent Polars row-index reference. Every full result is compared against complete source payloads in bounded batches: values, null masks, columns, row count, unique-left-row coverage, pandas dtypes and categorical dictionaries must match. J3 uses float64/NaN for missing right integer payloads in every engine. Row ordering is reconciled for validation; Metal preserves left order.

Each Metal call must show the schema-derived fresh-import count and byte total, zero residency hits, one GPU operation and three command buffers: six dispatches for J1/J2/J4, seven for packed J5, and three for J3. Both versions use writable output owners. Live pandas/NumPy views remain owned and budgeted until release; cache snapshots after validation must show no remaining owned result storage. Source/native hashes, runtime module paths and actual native symbol bindings are checked. No slow sample is discarded.

[Harness](../../h2o_join_allocation.py) · [Shared timed boundary and validation](../../h2o_join_replay.py) · [Peer adapters](../../h2o_join_pandas.py) · [Materializer](../../h2o_join_materialize.py) · [Schema-derived contracts](metal-contract.json)

## Build, environment and provenance

The source gate verifies **281** native/build, Python, test and benchmark files before and after each case. The native build is `RelWithDebInfo` with `MA_ENABLE_METAL=ON`. Fresh qualification passed 43 Metal and 22 CPU native CTests; Python S1 passed 331 Metal tests with two skipped and 271 CPU tests with 59 skipped. pandas passed 33 with 32 skipped, Polars 33, and compatibility with the previous native library 18. [Qualification logs and counts](qualification/README.md)

| Artifact | SHA-256 |
|---|---|
| Current native library | `6431926e972a21553ab5526aec38b58b0d3be971ff503d36a49080b495fdb5ae` |
| Previous native library | `c11a35227822666291e0754b12b78083b398c073a53352d1203d85a4922ce16c` |
| Current Metal shader library | `cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294` |
| Current source manifest | `ddb8b9f632f6bb936c78cd37d41e5493744da1e7285b142f69c86aa296e7b838` |
| Shared peer materializer | `9540e25029d8f700773dc1ee3a42316050722b2e7a131a45bb096b938dcd4307` |
| Schema-derived contracts | `c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac` |
| 10M fixture manifest | `68bdc53c23328b03dac8d623cf3e5768460502baa6ff2cf89f5a0f42f4d3ff34` |
| 100M fixture manifest | `59ec05de98d761839e5fe57dc6b3c822e183c18b929e5e85b3ce0745cf3e0ee6` |

Host: Apple M1 Ultra, 20 CPU cores, 64 GPU cores, 128 GiB memory, macOS 26.5.1. Versions: Python 3.14.2, pandas 3.0.5, NumPy 2.3.5, DuckDB 2.0.0, PyArrow 23.0.0, Polars 1.40.0. CPU peers use 20 threads; each native context has a 48 GiB budget. Background CPU and desktop workloads stayed active. Recorded one-minute load averages ranged 9.54–12.74. The largest recorded native allocator peak was 18.24 GiB; accounting includes cached buffers and pending reservations, so this is not process RSS or simultaneous physical storage.

Canonical fixtures remain unsorted, unique on the right, with no missing source values and 90% common key domains. Results are complete payload joins, with about 90M output rows at the larger size (100M for J3). Arbitrary duplicate-right and missing-source workloads are outside this benchmark's scope. [Original fixture definitions](../h2o-joins-pandas-m1-ultra-2026-11-07/README.md) · [Previous merged report](../h2o-merged-j5-joins-pandas-m1-ultra-2026-11-07/README.md)

## Replay

Use `2036ba24fccc1c998a20a1fb73322fccbc2e7c3e` or a descendant retaining its source bytes, the pinned packages and canonical fixtures. Set absolute `PY`, `DATA`, `BUILD`, `CHECKS` and `OUT` paths for the interpreter, fixture directory, fresh native build, references and fresh results. Keep the baseline checkout at `ad62b1549b498a5221629045035189865dd78062` and use its pinned native image for the paired run.

```bash
cmake -S . -B "$BUILD" -DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "$BUILD" --target macore -j 8
unset MTL_DEBUG_LAYER MTL_SHADER_VALIDATION MA_POISON_FREED MA_S1_POISON MA_TEST_POISON_UNWRITTEN PYTHONOPTIMIZE
export PYTHONPATH="$PWD/python" POLARS_MAX_THREADS=20 MA_MEMORY_LIMIT=51539607552
"$PY" -B -m bench.h2o_join_contract --out "$BUILD/metal-contract.json"
SOURCE_COMMIT=2036ba24fccc1c998a20a1fb73322fccbc2e7c3e
LIBRARY_SHA256=$(shasum -a 256 "$BUILD/libmetalarrow.dylib" | cut -d ' ' -f 1)
mkdir -p "$CHECKS" "$OUT"
for tier in 10m 100m; do
  for query in j1 j2 j3 j4 j5; do
    "$PY" -B -m bench.h2o_join_allocation --mode suite \
      --source-commit "$SOURCE_COMMIT" --manifest "$DATA/$tier-manifest.json" --query "$query" \
      --library "$BUILD/libmetalarrow.dylib" --library-sha256 "$LIBRARY_SHA256" \
      --metal-contract "$BUILD/metal-contract.json" --scratch "$CHECKS" \
      --seed 20261107 --out "$OUT/$query-$tier.json" || exit
  done
done
```

For J5 pairs, use `--mode paired --query j5` with `--baseline-root` and `--baseline-library` and separate fresh output paths. [Archived runner](run_suite.py) preserves the measured original paths and writes run/host manifests. The audit requires the recorded native binaries and baseline checkout; large fixtures/reference files remain external. Normal auditing follows the already-verified large-file hash chains; `--rehash-large` rehashes those bytes after timing.

```bash
python3 -B bench/results/h2o-j5-allocation-pandas-m1-ultra-2026-11-07/audit_results.py --root "$PWD"
python3 -B bench/results/h2o-j5-allocation-pandas-m1-ultra-2026-11-07-paired/audit_results.py --root "$PWD" --mode paired
```
