# Merged J5 allocation reuse: H2O joins on M1 Ultra

This fresh November 7, 2026 rerun measures all five H2O joins at 10M and 100M rows on merged revision **`013f32478a5f002c0b9b259798a3b7d4227543f3`**, verified against `origin/main` before measurement. The implementation, shared peer adapters and validator are unchanged from `2036ba24fccc1c998a20a1fb73322fccbc2e7c3e`; the source gate verifies all **281** relevant native/build, Python, test and benchmark files against the merged Git blobs before and after every case.

Metal Arrow had the lowest median in **all ten cases** and finished first in **55 of 60 timed rounds**. All **210 warmup and timed outputs** passed complete validation. Times are median wall-clock **milliseconds** from prepared pandas inputs through complete pandas outputs, with the fastest engine at each size bolded.

| Query | Operation | 10M Metal Arrow | 10M DuckDB | 10M PyArrow | 100M Metal Arrow | 100M DuckDB | 100M PyArrow |
|---|---|---:|---:|---:|---:|---:|---:|
| J1 | Small inner join on id1 | **31.47** | 266.59 | 123.96 | **407.81** | 2,797.58 | 1,144.17 |
| J2 | Medium inner join on id2 | **38.69** | 286.76 | 128.93 | **696.30** | 3,998.88 | 2,103.04 |
| J3 | Medium left join on id2 | **72.92** | 506.94 | 170.48 | **828.65** | 5,490.58 | 2,033.97 |
| J4 | Medium inner join on categorical id5 | **46.74** | 345.80 | 147.80 | **1,721.05** | 3,852.64 | 1,775.30 |
| J5 | Large inner join on id3 | **83.03** | 396.66 | 524.51 | **5,648.40** | 13,020.06 | 8,592.50 |

Peer/Metal ratios divide the medians, rather than taking the median of per-round ratios. Ratios above 1 favor Metal Arrow. Every result includes all 9–13 output columns.

| Case | DuckDB / Metal median | PyArrow / Metal median | Output rows |
|---|---:|---:|---:|
| J1 · 10M | 8.47× | 3.94× | 8,998,860 |
| J2 · 10M | 7.41× | 3.33× | 8,998,412 |
| J3 · 10M | 6.95× | 2.34× | 10,000,000 |
| J4 · 10M | 7.40× | 3.16× | 8,998,412 |
| J5 · 10M | 4.78× | 6.32× | 9,000,000 |
| J1 · 100M | 6.86× | 2.81× | 89,997,128 |
| J2 · 100M | 5.74× | 3.02× | 89,995,511 |
| J3 · 100M | 6.63× | 2.45× | 100,000,000 |
| J4 · 100M | 2.24× | 1.03× | 89,995,511 |
| J5 · 100M | 2.31× | 1.52× | 90,000,000 |

## Sample ranges

| Case / raw receipt | Metal Arrow range, ms | DuckDB range, ms | PyArrow range, ms | Metal wins vs DuckDB / PyArrow |
|---|---:|---:|---:|---:|
| [J1 · 10M](j1-10m.json) | 23.45–43.02 | 239.55–301.10 | 105.61–127.94 | 6/6 / 6/6 |
| [J2 · 10M](j2-10m.json) | 25.17–48.55 | 286.08–350.58 | 110.71–141.85 | 6/6 / 6/6 |
| [J3 · 10M](j3-10m.json) | 72.26–77.11 | 470.74–530.25 | 140.60–177.94 | 6/6 / 6/6 |
| [J4 · 10M](j4-10m.json) | 34.73–64.74 | 307.10–373.26 | 122.38–168.71 | 6/6 / 6/6 |
| [J5 · 10M](j5-10m.json) | 80.24–94.32 | 360.94–494.69 | 506.28–536.01 | 6/6 / 6/6 |
| [J1 · 100M](j1-100m.json) | 285.09–558.27 | 2,456.90–2,822.19 | 1,069.98–2,415.33 | 6/6 / 6/6 |
| [J2 · 100M](j2-100m.json) | 510.01–2,974.42 | 3,771.14–4,350.04 | 1,493.60–3,671.49 | 6/6 / 5/6 |
| [J3 · 100M](j3-100m.json) | 801.95–974.41 | 5,334.89–5,735.58 | 1,694.08–3,456.94 | 6/6 / 6/6 |
| [J4 · 100M](j4-100m.json) | 302.60–3,346.83 | 3,663.07–4,211.56 | 1,303.57–4,534.15 | 6/6 / 3/6 |
| [J5 · 100M](j5-100m.json) | 1,262.15–5,762.64 | 9,514.85–14,610.60 | 5,741.21–9,121.55 | 6/6 / 5/6 |

All six timed calls are retained for every engine and case; no slow samples were excluded. The receipts preserve every sample, engine order, peer materialization stage, native counters and paired-ratio summary. [Complete audit](audit.json) · [Audit code](audit_results.py) · [Run and host snapshots](run.json)

Individual rounds also varied: J2/100M Metal ranged **510.01–2,974.42 ms**; PyArrow was faster in 1/6 rounds. J4/100M Metal ranged **302.60–3,346.83 ms**; PyArrow was faster in 3/6 rounds. J5/100M Metal ranged **1,262.15–5,762.64 ms**; PyArrow was faster in 1/6 rounds. All samples remain in the medians and ranges. These observations do not isolate a code regression from differences in host conditions between runs.

## J5 variability and allocation reuse

J5 at 100M had a **5.648 s** Metal median and a **1.26–5.76 s** range. Every timed call made **0 new native allocations** and **51 buffer reuses**. These six samples describe this rerun; they do not establish that the previously observed variability has been eliminated.

| J5/100M engine | Median, ms | Range, ms | Population SD, ms | Coefficient of variation |
|---|---:|---:|---:|---:|
| Metal Arrow | 5,648.40 | 1,262.15–5,762.64 | 1,907.23 | 43.7% |
| DuckDB | 13,020.06 | 9,514.85–14,610.60 | 1,736.72 | 13.9% |
| PyArrow | 8,592.50 | 5,741.21–9,121.55 | 1,284.30 | 16.2% |

Population SD and coefficient of variation are descriptive summaries of six timed samples per engine, not confidence intervals. Metal GPU execution ranged **573.06–580.24 ms** while synchronous host commit/wait ranged **845.07–2,862.05 ms**. Those counters distinguish GPU execution from host-side elapsed time; they do not identify an underlying OS cause for timing differences. All samples remain in the medians.

| Case | New native allocations / timed call | Buffer reuses / timed call | Cache limit, GiB | Idle cache after output release, GB |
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

GB means 10^9 bytes; GiB means 2^30 bytes. Cache observations occur outside the call timer, after validation and output release. Retained cache is accounted native storage, not measured RSS or physical residency. Live outputs remain charged and cannot be reused until their last owner releases them.

The merged automatic cache starts at a quarter of the memory budget after external reservations. Successful owned allocations can grow its limit to the observed owned-plus-cached storage, capped at half the available budget. Pending reservations and borrowed storage do not grow the target. Explicit limits disable automatic growth, including zero; trimming frees idle storage without changing policy. Cached bytes remain subject to the hard context budget and can be evicted for new admissions. [Cache contract](../../../docs/s1/buffer-cache.md) · [Design amendment](../../../docs/adr/0004-context-buffer-cache.md)

The previous [controlled J5 comparison](../h2o-j5-allocation-pandas-m1-ultra-2026-11-07-paired/README.md), [cache-cap intervention](../h2o-j5-allocation-pandas-m1-ultra-2026-11-07/diagnostics/README.md) and [rejected residency prototype](../h2o-j5-allocation-pandas-m1-ultra-2026-11-07/residency-diagnostic/README.md) are historical evidence preserved separately. They were not rerun here and their outputs are not included in this run's 210 checks. The prototype is not part of the measured production library.

## Timing and validation

Each query and size runs sequentially in a fresh process. Every engine runs one warmup and six timed calls, covering all six engine permutations exactly once. Every engine occupies each position twice, and every ordered within-round adjacent pair occurs twice. This yields 21 checked outputs per case and 210 overall. [Harness](../../h2o_join_allocation.py) · [Serial runner](run_suite.py)

Timing starts with the same prepared pandas frames and ends with an eager, complete pandas result. It includes fresh key snapshots and, for fused inner joins, payload snapshots, plus key-label alignment, native execution and pandas output construction. DuckDB registration, SQL execution, numeric `.df()` export and category reconstruction are timed. PyArrow's numeric `Table.from_pandas`, full-payload join, `.to_pandas()` and category reconstruction are timed. The peer adapters and read-only `Series.array.codes` access are unchanged. File reads, common categorical preparation, native/DuckDB context creation, garbage collection and validation are excluded. [Peer adapters](../../h2o_join_pandas.py) · [Shared materialization](../../h2o_join_materialize.py)

For J1, J2, J4 and J5, completed GPU output buffers transfer directly into writable pandas storage through independent column owners. Retained pandas/NumPy views keep their columns alive and included in the native allocation budget; they cannot be reused by the allocation cache while still live. Fresh input snapshots and normal categorical-code validation remain in the timed call. J5 at 100M still imports 5.8 GB per call. J3 retains the existing left-join route, including pandas copy-on-write sharing of unchanged left payloads. [Python ownership adapter](../../../python/metal_arrow/_join.py) · [Native public contract](../../../include/ma_arrow.h)

Each case rehashes the canonical inputs and independent Polars row-index reference. Every complete output is compared with all input payloads in bounded batches: every value, null mask, column, row count, unique-left-row coverage, pandas dtype and categorical dictionary must match. J3 uses float64/NaN for missing right integer payloads in every engine. Row ordering is reconciled for validation; Metal preserves left order. [Full-output replay](../../h2o_join_replay.py)

All Metal calls require the exact schema-derived number and byte total of fresh imports, with zero residency hits. Native counters must show one GPU operation and three command buffers per call, with six dispatches for J1/J2/J4, seven for packed J5 and three for J3. Source files and native library bytes are verified before and after each case; recorded runtime module mappings and native bindings are checked against the selected images. The writable gather/data/retain/release symbols must map to the new binary. [Snapshot contracts](metal-contract.json) · [Independent receipt audit](audit.json)

The unchanged harness retains `ad62b1549b498a5221629045035189865dd78062` as its historical fixture/reference baseline. The measured merged revision is `013f32478a5f002c0b9b259798a3b7d4227543f3`, verified against `origin/main` before the run. These identities serve different purposes; the historical baseline does not identify the library timed in this rerun.

## Build and qualification

The fresh build uses `RelWithDebInfo`, `MA_ENABLE_METAL=ON`. All **43 native Metal CTests passed**. Fresh Python S1 qualification ran **333 tests: 331 passed and two skipped**, with a positively verified Metal context and library identity. The wider prior CPU, pandas, Polars and old-library qualification remains historical evidence for the identical source files; it was not rerun or relabeled as fresh. [Qualification counts, provenance and logs](qualification/README.md)

| Artifact | SHA-256 |
|---|---|
| Fresh native library | `8bfc141a9382b4201a24fb0a05064442ff8bca401495acd64b40e70ac2b26aaa` |
| Metal shader library | `cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294` |
| Relevant source manifest | `ddb8b9f632f6bb936c78cd37d41e5493744da1e7285b142f69c86aa296e7b838` |
| Shared peer materializer | `9540e25029d8f700773dc1ee3a42316050722b2e7a131a45bb096b938dcd4307` |
| Schema-derived contracts | `c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac` |
| 10M fixture manifest | `68bdc53c23328b03dac8d623cf3e5768460502baa6ff2cf89f5a0f42f4d3ff34` |
| 100M fixture manifest | `59ec05de98d761839e5fe57dc6b3c822e183c18b929e5e85b3ce0745cf3e0ee6` |

The benchmark runs without Metal API/shader validation or poison instrumentation. The library's actual mapped path and bytes are recorded rather than inferred from a version string.

## Host and scope

The host was an Apple M1 Ultra with 20 CPU cores, 64 GPU cores, 128 GiB unified memory and macOS 26.5.1. Versions were Python 3.14.2, pandas 3.0.5, NumPy 2.3.5, DuckDB 2.0.0, PyArrow 23.0.0 and Polars 1.40.0. Both CPU peers used 20 compute threads. The native context had a 48 GiB allocation limit.

Background CPU and desktop workloads remained active. Recorded one-minute load averages ranged from **8.44 to 12.05**. Swap already in use at the start was **28.96 GiB**; this occupancy does not measure per-call swap I/O. The largest recorded native allocator peak was **18.24 GiB**. Native accounting includes cached buffers and pending reservations; it is not process RSS or simultaneous physical storage. [Host snapshots](run.json)

The canonical fixtures remain unsorted, with unique right keys, no missing source values and 90% common key domains. This measures prepared-pandas, full-payload joins on those fixtures. File loading and arbitrary duplicate-right or missing-source workloads are outside its scope. [Original fixtures and query definitions](../h2o-joins-pandas-m1-ultra-2026-11-07/README.md)

No implementation changed for this rerun. The [previous three-engine suite](../h2o-j5-allocation-pandas-m1-ultra-2026-11-07/README.md) and [controlled J5 before/after comparison](../h2o-j5-allocation-pandas-m1-ultra-2026-11-07-paired/README.md) are preserved. Fresh host conditions and allocation-cache histories can change absolute times. The paired comparison uses two independently verified Metal contexts, unlike this suite's single Metal context. Cross-run differences do not isolate a code improvement or regression.

## Replay

Start from `013f32478a5f002c0b9b259798a3b7d4227543f3` or a descendant retaining the same source bytes. Use the pinned package environment and original canonical manifests. Set `PY`, `DATA`, `BUILD`, `CHECKS` and `OUT` to the interpreter, existing fixture directory, a fresh build directory, external reference directory and a fresh result directory. Use absolute paths and the actual rebuilt library digest; never relabel new bytes with the archived digest.

```bash
cmake -S . -B "$BUILD" -DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "$BUILD" --target macore -j 8
unset MTL_DEBUG_LAYER MTL_SHADER_VALIDATION MA_POISON_FREED MA_S1_POISON MA_TEST_POISON_UNWRITTEN PYTHONOPTIMIZE
export PYTHONPATH="$PWD/python" POLARS_MAX_THREADS=20 MA_MEMORY_LIMIT=51539607552
"$PY" -B -m bench.h2o_join_contract --out "$BUILD/metal-contract.json"
SOURCE_COMMIT=013f32478a5f002c0b9b259798a3b7d4227543f3
LIBRARY_SHA256=$(shasum -a 256 "$BUILD/libmetalarrow.dylib" | cut -d ' ' -f 1)
mkdir -p "$CHECKS" "$OUT"
for tier in 10m 100m; do
  for query in j1 j2 j3 j4 j5; do
    "$PY" -B -m bench.h2o_join_allocation --mode suite \
      --source-commit "$SOURCE_COMMIT" \
      --manifest "$DATA/$tier-manifest.json" --query "$query" \
      --library "$BUILD/libmetalarrow.dylib" --library-sha256 "$LIBRARY_SHA256" \
      --metal-symbol ma_chunked_inner_gather_i32_writable \
      --metal-symbol ma_writable_buffer_data \
      --metal-symbol ma_writable_buffer_retain \
      --metal-symbol ma_writable_buffer_release \
      --metal-contract "$BUILD/metal-contract.json" \
      --scratch "$CHECKS" --seed 20261107 --out "$OUT/$query-$tier.json" || exit
  done
done
```

The archived [runner](run_suite.py) also records host snapshots and case hashes; it preserves the original local paths as provenance. The [audit](audit_results.py) requires the retained original native library and metallib at their recorded paths. Large fixture/reference files remain external; normal auditing follows their recorded verified hash chain. Add `--rehash-large` to stream those bytes again. From the repository root:

```bash
python3 -B bench/results/h2o-merged-j5-allocation-joins-pandas-m1-ultra-2026-11-07/audit_results.py --root "$PWD"
```
