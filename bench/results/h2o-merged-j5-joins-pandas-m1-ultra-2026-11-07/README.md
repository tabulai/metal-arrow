# Merged J5 pandas materialization: H2O joins on M1 Ultra

This fresh November 7, 2026 rerun measures all five H2O joins at 10M and 100M rows on merged revision **`3b1588e35e7ad13ce32fb2833b69a5622f4dee52`**, verified against `origin/main` before measurement. The implementation, shared peer adapters and validator are unchanged from `9e0664b98c05d586acd242930b5f5f5cc931d716`; the source gate verifies all **280** relevant native/build, Python, test and benchmark files against the merged Git blobs before and after every case.

Metal Arrow had the lowest median in **all ten cases** and finished first in **60 of 60 timed rounds**. All **210 warmup and timed outputs** passed complete validation. Times are median wall-clock **milliseconds** from prepared pandas inputs through complete pandas outputs, with the fastest engine at each size bolded.

| Query | Operation | 10M Metal Arrow | 10M DuckDB | 10M PyArrow | 100M Metal Arrow | 100M DuckDB | 100M PyArrow |
|---|---|---:|---:|---:|---:|---:|---:|
| J1 | Small inner join on id1 | **26.47** | 247.59 | 117.91 | **237.75** | 2,284.79 | 1,051.08 |
| J2 | Medium inner join on id2 | **37.40** | 284.12 | 131.98 | **477.46** | 3,489.96 | 1,454.57 |
| J3 | Medium left join on id2 | **73.07** | 481.27 | 165.51 | **772.27** | 4,994.64 | 1,639.43 |
| J4 | Medium inner join on categorical id5 | **36.89** | 307.22 | 144.97 | **517.95** | 3,486.30 | 1,249.06 |
| J5 | Large inner join on id3 | **82.07** | 360.48 | 519.38 | **5,243.32** | 11,310.18 | 6,271.91 |

Peer/Metal ratios divide the medians, rather than taking the median of per-round ratios. Ratios above 1 favor Metal Arrow. Every result includes all 9–13 output columns.

| Case | DuckDB / Metal median | PyArrow / Metal median | Output rows |
|---|---:|---:|---:|
| J1 · 10M | 9.35× | 4.45× | 8,998,860 |
| J2 · 10M | 7.60× | 3.53× | 8,998,412 |
| J3 · 10M | 6.59× | 2.27× | 10,000,000 |
| J4 · 10M | 8.33× | 3.93× | 8,998,412 |
| J5 · 10M | 4.39× | 6.33× | 9,000,000 |
| J1 · 100M | 9.61× | 4.42× | 89,997,128 |
| J2 · 100M | 7.31× | 3.05× | 89,995,511 |
| J3 · 100M | 6.47× | 2.12× | 100,000,000 |
| J4 · 100M | 6.73× | 2.41× | 89,995,511 |
| J5 · 100M | 2.16× | 1.20× | 90,000,000 |

## Sample ranges

| Case / raw receipt | Metal Arrow range, ms | DuckDB range, ms | PyArrow range, ms | Metal wins vs DuckDB / PyArrow |
|---|---:|---:|---:|---:|
| [J1 · 10M](j1-10m.json) | 13.73–39.68 | 239.40–285.29 | 107.54–123.24 | 6/6 / 6/6 |
| [J2 · 10M](j2-10m.json) | 25.10–50.18 | 272.03–337.65 | 110.92–137.04 | 6/6 / 6/6 |
| [J3 · 10M](j3-10m.json) | 72.36–77.14 | 411.14–506.23 | 137.52–172.25 | 6/6 / 6/6 |
| [J4 · 10M](j4-10m.json) | 33.10–61.17 | 251.04–360.20 | 122.67–164.70 | 6/6 / 6/6 |
| [J5 · 10M](j5-10m.json) | 79.97–90.28 | 346.67–457.61 | 490.80–532.80 | 6/6 / 6/6 |
| [J1 · 100M](j1-100m.json) | 179.69–290.47 | 2,155.67–2,720.45 | 1,020.93–1,100.78 | 6/6 / 6/6 |
| [J2 · 100M](j2-100m.json) | 356.71–532.60 | 3,333.03–3,815.80 | 1,215.54–1,811.32 | 6/6 / 6/6 |
| [J3 · 100M](j3-100m.json) | 706.50–805.20 | 4,904.17–5,194.49 | 1,624.12–1,892.93 | 6/6 / 6/6 |
| [J4 · 100M](j4-100m.json) | 344.41–536.53 | 3,453.50–3,703.34 | 1,198.72–2,358.94 | 6/6 / 6/6 |
| [J5 · 100M](j5-100m.json) | 1,127.07–5,335.36 | 9,133.56–13,992.03 | 5,463.03–7,907.42 | 6/6 / 6/6 |

All six timed calls are retained for every engine and case; no slow samples were excluded. The receipts preserve every sample, engine order, peer materialization stage, native counters and paired-ratio summary. [Complete audit](audit.json) · [Audit code](audit_results.py) · [Run and host snapshots](run.json)

## Timing and validation

Each query and size runs sequentially in a fresh process. Every engine runs one warmup and six timed calls, covering all six engine permutations exactly once. Every engine occupies each position twice, and every ordered within-round adjacent pair occurs twice. This yields 21 checked outputs per case and 210 overall. [Harness](../../h2o_join_j5.py) · [Serial runner](run_suite.py)

Timing starts with the same prepared pandas frames and ends with an eager, complete pandas result. It includes fresh key snapshots and, for fused inner joins, payload snapshots, plus key-label alignment, native execution and pandas output construction. DuckDB registration, SQL execution, numeric `.df()` export and category reconstruction are timed. PyArrow's numeric `Table.from_pandas`, full-payload join, `.to_pandas()` and category reconstruction are timed. The peer adapters and read-only `Series.array.codes` access are unchanged. File reads, common categorical preparation, native/DuckDB context creation, garbage collection and validation are excluded. [Peer adapters](../../h2o_join_pandas.py) · [Shared materialization](../../h2o_join_materialize.py)

For J1, J2, J4 and J5, completed private GPU buffers transfer directly into writable pandas storage through independent column owners. Retained pandas/NumPy views keep their columns alive and included in the native allocation budget; they cannot be reused by the allocation cache while still live. Fresh input snapshots and normal categorical-code validation remain in the timed call. J5 at 100M still imports 5.8 GB per call. J3 retains the existing left-join route, including pandas copy-on-write sharing of unchanged left payloads. [Python ownership adapter](../../../python/metal_arrow/_join.py) · [Native public contract](../../../include/ma_arrow.h)

Each case rehashes the canonical inputs and independent Polars row-index reference. Every complete output is compared with all input payloads in bounded batches: every value, null mask, column, row count, unique-left-row coverage, pandas dtype and categorical dictionary must match. J3 uses float64/NaN for missing right integer payloads in every engine. Row ordering is reconciled for validation; Metal preserves left order. [Full-output replay](../../h2o_join_replay.py)

All Metal calls require the exact schema-derived number and byte total of fresh imports, with zero residency hits. Native counters must show one GPU operation and three command buffers per call, with six dispatches for J1/J2/J4, seven for packed J5 and three for J3. Source files and native library bytes are verified before and after each case; recorded runtime module mappings and native bindings are checked against the selected images. The writable gather/data/retain/release symbols must map to the new binary. [Snapshot contracts](metal-contract.json) · [Independent receipt audit](audit.json)

## Build and qualification

The fresh build uses `RelWithDebInfo`, `MA_ENABLE_METAL=ON`. All **43 native Metal CTests passed**. Fresh Python S1 qualification ran **333 tests: 331 passed and two skipped**, with a positively verified Metal context and library identity. The wider prior CPU, pandas, Polars and old-library qualification remains historical evidence for the identical source files; it was not rerun or relabeled as fresh. [Qualification counts, provenance and logs](qualification/README.md)

| Artifact | SHA-256 |
|---|---|
| Fresh native library | `c11a35227822666291e0754b12b78083b398c073a53352d1203d85a4922ce16c` |
| Metal shader library | `cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294` |
| Relevant source manifest | `17fe812ecf65e5c43b98a0433ad75a352525ad514a2892dbf1b3f7865e6bf77d` |
| Shared peer materializer | `9540e25029d8f700773dc1ee3a42316050722b2e7a131a45bb096b938dcd4307` |
| Schema-derived contracts | `c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac` |
| 10M fixture manifest | `68bdc53c23328b03dac8d623cf3e5768460502baa6ff2cf89f5a0f42f4d3ff34` |
| 100M fixture manifest | `59ec05de98d761839e5fe57dc6b3c822e183c18b929e5e85b3ce0745cf3e0ee6` |

The benchmark runs without Metal API/shader validation or poison instrumentation. The library's actual mapped path and bytes are recorded rather than inferred from a version string.

## Host and scope

The host was an Apple M1 Ultra with 20 CPU cores, 64 GPU cores, 128 GiB unified memory and macOS 26.5.1. Versions were Python 3.14.2, pandas 3.0.5, NumPy 2.3.5, DuckDB 2.0.0, PyArrow 23.0.0 and Polars 1.40.0. Both CPU peers used 20 compute threads. The native context had a 48 GiB allocation limit.

Background CPU and desktop workloads remained active. Recorded one-minute load averages ranged from **6.81 to 10.50**. Swap already in use at the start was **32.58 GiB**; this occupancy does not measure per-call swap I/O. The largest recorded native allocator peak was **15.26 GiB**. Native accounting includes cached buffers and pending reservations; it is not process RSS or simultaneous physical storage. [Host snapshots](run.json)

The canonical fixtures remain unsorted, with unique right keys, no missing source values and 90% common key domains. This measures prepared-pandas, full-payload joins on those fixtures. File loading and arbitrary duplicate-right or missing-source workloads are outside its scope. [Original fixtures and query definitions](../h2o-joins-pandas-m1-ultra-2026-11-07/README.md)

No implementation changed for this rerun. The [previous three-engine suite](../h2o-j5-materialization-pandas-m1-ultra-2026-11-07/README.md) and [controlled J5 before/after comparison](../h2o-j5-materialization-pandas-m1-ultra-2026-11-07-paired/README.md) are preserved. Fresh host conditions and allocation-cache histories can change absolute times. The paired comparison uses two independently verified Metal contexts, unlike this suite's single Metal context. Cross-run differences do not isolate a code improvement or regression.

## Replay

Start from `3b1588e35e7ad13ce32fb2833b69a5622f4dee52` or a descendant retaining the same source bytes. Use the pinned package environment and original canonical manifests. Set `PY`, `DATA`, `BUILD`, `CHECKS` and `OUT` to the interpreter, existing fixture directory, a fresh build directory, external reference directory and a fresh result directory. Use absolute paths and the actual rebuilt library digest; never relabel new bytes with the archived digest.

```bash
cmake -S . -B "$BUILD" -DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "$BUILD" --target macore -j 8
unset MTL_DEBUG_LAYER MTL_SHADER_VALIDATION MA_POISON_FREED MA_S1_POISON MA_TEST_POISON_UNWRITTEN PYTHONOPTIMIZE
export PYTHONPATH="$PWD/python" POLARS_MAX_THREADS=20 MA_MEMORY_LIMIT=51539607552
"$PY" -B -m bench.h2o_join_contract --out "$BUILD/metal-contract.json"
SOURCE_COMMIT=3b1588e35e7ad13ce32fb2833b69a5622f4dee52
LIBRARY_SHA256=$(shasum -a 256 "$BUILD/libmetalarrow.dylib" | cut -d ' ' -f 1)
mkdir -p "$CHECKS" "$OUT"
for tier in 10m 100m; do
  for query in j1 j2 j3 j4 j5; do
    "$PY" -B -m bench.h2o_join_j5 --mode suite \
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
python3 -B bench/results/h2o-merged-j5-joins-pandas-m1-ultra-2026-11-07/audit_results.py --root "$PWD"
```
