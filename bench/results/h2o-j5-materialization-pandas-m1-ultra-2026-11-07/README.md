# J5 pandas output materialization on M1 Ultra

This run measures implementation **`9e0664b98c05d586acd242930b5f5f5cc931d716`** and compares J5 directly with the prior merged version **`7100577b8c96fe8e15b22ea84e7747619bde7c18`**. It also reruns all five H2O joins at 10M and 100M rows against unchanged DuckDB and PyArrow adapters. All **246 outputs** passed complete validation: 210 in the three-engine suite and 36 in the separate J5 before/after run.

Metal Arrow had the lowest median in **all ten cases** and finished first in **59 of 60 timed rounds**. The table shows median wall-clock **milliseconds** from prepared pandas frames through complete pandas output. Bold marks each size's fastest engine.

| Query | Operation | 10M Metal Arrow | 10M DuckDB | 10M PyArrow | 100M Metal Arrow | 100M DuckDB | 100M PyArrow |
|---|---|---:|---:|---:|---:|---:|---:|
| J1 | Small inner join on id1 | **26.25** | 244.87 | 118.73 | **264.97** | 2,653.81 | 1,097.70 |
| J2 | Medium inner join on id2 | **32.39** | 294.71 | 128.27 | **444.72** | 3,535.71 | 1,300.46 |
| J3 | Medium left join on id2 | **73.62** | 497.98 | 169.07 | **787.64** | 5,177.98 | 1,693.05 |
| J4 | Medium inner join on categorical id5 | **40.22** | 334.15 | 147.32 | **526.73** | 3,674.05 | 1,286.96 |
| J5 | Large inner join on id3 | **84.22** | 384.65 | 494.18 | **5,054.58** | 12,115.16 | 6,709.33 |

Peer/Metal ratios below divide the medians, rather than taking the median of per-round ratios. Ratios above 1 favor Metal Arrow.

| Case | DuckDB / Metal median | PyArrow / Metal median | Output rows |
|---|---:|---:|---:|
| J1 · 10M | 9.33× | 4.52× | 8,998,860 |
| J2 · 10M | 9.10× | 3.96× | 8,998,412 |
| J3 · 10M | 6.76× | 2.30× | 10,000,000 |
| J4 · 10M | 8.31× | 3.66× | 8,998,412 |
| J5 · 10M | 4.57× | 5.87× | 9,000,000 |
| J1 · 100M | 10.02× | 4.14× | 89,997,128 |
| J2 · 100M | 7.95× | 2.92× | 89,995,511 |
| J3 · 100M | 6.57× | 2.15× | 100,000,000 |
| J4 · 100M | 6.98× | 2.44× | 89,995,511 |
| J5 · 100M | 2.40× | 1.33× | 90,000,000 |

## J5 before and after

In the separate paired J5 comparison, the previous/current median ratio was **1.14× at 10M** and **1.24× at 100M**. The report includes all before/after samples and ranges; ratios above 1 favor the new version.

| J5 size | Previous Metal, ms | Current Metal, ms | Previous / current median | Current paired wins | Previous range, ms | Current range, ms |
|---|---:|---:|---:|---:|---:|---:|
| 10M | 92.40 | 80.73 | 1.14× | 7/8 | 72.18–111.07 | 60.07–84.76 |
| 100M | 2,087.22 | 1,684.08 | 1.24× | 8/8 | 1,750.62–6,278.65 | 1,390.53–1,750.69 |

| J5 size | Median paired previous/current ratio | Paired-ratio range | Output copy avoided per call |
|---|---:|---:|---:|
| 10M | 1.15× | 0.85–1.85× | 450,000,000 bytes |
| 100M | 1.24× | 1.03–4.02× | 4,860,000,000 bytes |

The paired run has eight timed rounds and two independently verified Metal contexts. The three-engine run has six timed rounds and one Metal context, plus DuckDB and PyArrow. Interleaving, allocation-cache footprints and host conditions differ. Use the paired rows above for before/after gains; differences between the two runs' absolute current-version timings do not isolate a code change. No slow samples were removed. [Paired report and receipts](../h2o-j5-materialization-pandas-m1-ultra-2026-11-07-paired/README.md) · [Paired audit](../h2o-j5-materialization-pandas-m1-ultra-2026-11-07-paired/audit.json)

## Full-suite sample ranges

| Case / raw receipt | Metal Arrow range, ms | DuckDB range, ms | PyArrow range, ms | Metal wins vs DuckDB / PyArrow |
|---|---:|---:|---:|---:|
| [J1 · 10M](j1-10m.json) | 13.61–30.72 | 240.79–267.50 | 97.87–140.15 | 6/6 / 6/6 |
| [J2 · 10M](j2-10m.json) | 30.25–37.63 | 265.81–333.94 | 107.07–161.57 | 6/6 / 6/6 |
| [J3 · 10M](j3-10m.json) | 72.21–76.20 | 463.68–522.52 | 134.58–177.38 | 6/6 / 6/6 |
| [J4 · 10M](j4-10m.json) | 31.80–52.11 | 298.65–363.90 | 118.99–151.85 | 6/6 / 6/6 |
| [J5 · 10M](j5-10m.json) | 80.09–95.93 | 367.39–458.14 | 487.12–499.03 | 6/6 / 6/6 |
| [J1 · 100M](j1-100m.json) | 249.49–279.38 | 2,271.32–2,774.70 | 1,016.86–1,170.87 | 6/6 / 6/6 |
| [J2 · 100M](j2-100m.json) | 360.41–492.94 | 3,370.09–3,815.58 | 1,230.96–1,921.19 | 6/6 / 6/6 |
| [J3 · 100M](j3-100m.json) | 753.88–824.76 | 5,093.03–5,354.36 | 1,667.28–1,965.44 | 6/6 / 6/6 |
| [J4 · 100M](j4-100m.json) | 361.91–1,111.08 | 3,539.66–3,795.95 | 1,241.09–2,467.84 | 6/6 / 6/6 |
| [J5 · 100M](j5-100m.json) | 1,167.12–5,503.16 | 7,799.73–13,769.21 | 5,429.27–8,957.45 | 6/6 / 5/6 |

Each range covers all six timed calls. The receipts preserve every sample, peer materialization stage, native counters and paired-ratio summary. [Complete audit](audit.json) · [Audit code](audit_results.py) · [Run and host snapshots](run.json)

## What changed

The fused GPU lookup/gather kernels and input snapshot boundary are unchanged. The new `ma_chunked_inner_gather_i32_writable` entry point returns independent opaque owners for its already-completed output buffers. These outputs have never been published through immutable Arrow arrays. Python attaches each owner to a ctypes buffer backing a NumPy view and builds pandas with `copy=False`. This removes the output Arrow round trip and one native-to-NumPy copy per column while preserving ordinary writable pandas behavior.

Every retained pandas or NumPy view pins its own column, independently of other columns and of the Python context wrapper. A live column cannot be reused by the native allocation cache. A finalizer releases its native owner when the last backing view dies; finalizers do not run merely because the interpreter starts its atexit sweep. Outputs remain usable by user exit callbacks and after explicit context closure. Exception paths release all successfully allocated owners. Tests cover slices, independent results, mutation, context closure, cache reuse, output-construction failures, malformed categorical codes, empty output and the previous-library fallback.

`Categorical.from_codes` still validates gathered codes. Source categorical dtypes/dictionaries and exact payload bits are preserved. Mutable outputs re-enter the library through fresh snapshots, and existing immutable Arrow result APIs retain their prior ownership contract. Older native libraries use the original copied-output fallback. J3 and other noneligible joins retain their previous paths.

The removed output copy totals **450,000,000 bytes at 10M** and **4,860,000,000 bytes at 100M**, derived from actual output rows times the physical widths in [metal-contract.json](metal-contract.json). This is avoided copy traffic, not a measured RSS reduction. Input imports remain fresh and unchanged: J5 at 100M still snapshots 5.8 GB per call. Live output owners now remain included in the native context's allocation budget until their last pandas/NumPy view is released; retaining many large results can therefore reach that limit sooner than the previous NumPy-copy path.

The pre-change instrumented J5/100M cProfile call took **1,824.60 ms**. NumPy copies accounted for **622.06 ms** across 14 calls, including the per-column output copies; `import_chunked` accounted for **132.39 ms**, and categorical construction for **59.78 ms**. These are inclusive diagnostic function timings, not the uninstrumented benchmark result and not an independently additive decomposition. This profile motivated removing the output copy while retaining validation. [Profile evidence](diagnostics/README.md)

The new C ABI consists of `ma_chunked_inner_gather_i32_writable`, `ma_writable_buffer_data`, `ma_writable_buffer_retain` and `ma_writable_buffer_release`. The first function returns a row count and one private owner per payload. `data` exposes that owner's writable address and byte count. Retain/release controls its lifetime; the owner retains its native context. Failure leaves caller output slots untouched. No new struct layout or change to the existing table-returning function is required. [Public contract](../../../include/ma_arrow.h) · [Python ownership adapter](../../../python/metal_arrow/_join.py)

## Timing and validation

Each query and size runs in a fresh process, sequentially. The full suite uses one warmup plus six timed calls per engine, covering all six permutations exactly once. Every engine occupies every position twice and every ordered within-round adjacent pair occurs twice. That gives 21 complete checked outputs per case and 210 overall.

The J5 before/after run uses separate Python module namespaces, native contexts and explicitly selected binaries for the previous and current versions. Each size has one warmup plus eight timed calls per arm, with four AB and four BA orders: 18 checked outputs per size and 36 total. The raw schedules are retained. This compares both implementations within the same process and host period; it does not remove all system noise. Each context has a 48 GiB native allocation limit.

Timing starts with the same prepared pandas frames and ends with an eager, complete pandas result. It includes fresh key snapshots and, for fused inner joins, payload snapshots, plus key-label alignment, native work and pandas output construction. DuckDB registration, SQL execution, numeric `.df()` export and category reconstruction are timed; PyArrow's numeric `Table.from_pandas`, full-payload join, `.to_pandas()` and category reconstruction are timed. Their adapters and read-only `Series.array.codes` access are unchanged. File reads, common categorical construction, native/DuckDB context creation, garbage collection and validation are excluded. J3 keeps its prior left-join route, including pandas copy-on-write sharing of unchanged left payloads.

Each case rehashes its canonical input and independent Polars row-index reference. Every output is compared with the complete input payloads in bounded batches: all values, null masks, columns, row count, unique-left-row coverage, pandas dtypes and categorical dictionaries must match. J3's missing right integer payloads are float64/NaN in every engine. Row ordering is reconciled for checking; Metal itself preserves left order.

Both Metal versions must import exactly the schema-derived count and byte total with zero residency hits. Every call must show one GPU operation and three command buffers, with six dispatches for J1/J2/J4, seven for packed J5 and three for J3. Source files and native library bytes are verified before and after every case; runtime module mappings and native bindings are recorded and checked. Full suite and paired results have separate audits.

[Harness](../../h2o_join_j5.py) · [Serial runner](run_suite.py) · [Peer adapters](../../h2o_join_pandas.py) · [Materialization](../../h2o_join_materialize.py) · [Full-output replay](../../h2o_join_replay.py)

## Build, qualification and host conditions

The source gate verifies 280 native/build, Python, test and benchmark files against `9e0664b`. The build uses `RelWithDebInfo`, `MA_ENABLE_METAL=ON`. Native Metal/CPU checks, Python ownership and ABI checks, pandas/Polars suites and previous-library compatibility all passed; [qualification counts and logs](qualification/README.md) preserve every skip and pass. The benchmark runs without Metal API/shader validation or poison instrumentation.

| Artifact | SHA-256 |
|---|---|
| Current native library | `90b53220cf505120f152ea0d44272c2b6f6c6b4eefb05a88af5f859294cee654` |
| Previous native library | `635748fee55fc3f84698ecd89f28952d8a400cd385ec59a859533c275dd50e12` |
| Metal shader library, unchanged | `cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294` |
| Peer materializer, unchanged | `9540e25029d8f700773dc1ee3a42316050722b2e7a131a45bb096b938dcd4307` |
| Schema-derived contracts, unchanged | `c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac` |
| 10M manifest | `68bdc53c23328b03dac8d623cf3e5768460502baa6ff2cf89f5a0f42f4d3ff34` |
| 100M manifest | `59ec05de98d761839e5fe57dc6b3c822e183c18b929e5e85b3ce0745cf3e0ee6` |

The host was an Apple M1 Ultra with 20 CPU cores, 64 GPU cores, 128 GiB memory and macOS 26.5.1. Versions remain Python 3.14.2, pandas 3.0.5, NumPy 2.3.5, DuckDB 2.0.0, PyArrow 23.0.0 and Polars 1.40.0. Both CPU peers use 20 compute threads. All native contexts use a 48 GiB budget.

Background CPU and desktop workloads remained active. The full suite recorded one-minute load averages of **8.48–11.56** and began with **31.67 GiB** of swap already in use. Swap occupancy does not measure per-call swap I/O. The highest recorded native allocator peak was **15.26 GiB**; it includes cached buffers and pending reservations and is not process RSS or simultaneous physical storage. [Suite host snapshots](run.json) · [Paired host snapshots](../h2o-j5-materialization-pandas-m1-ultra-2026-11-07-paired/run.json)

The canonical fixtures remain unsorted, with unique right keys, no missing source values and 90% common key domains. This is a prepared-pandas measurement on those full-payload joins, not a CSV-loading benchmark or a claim about arbitrary duplicate-right/missing-source workloads. [Original fixtures and query definitions](../h2o-joins-pandas-m1-ultra-2026-11-07/README.md) · [Previous merged-version run](../h2o-merged-joins-pandas-m1-ultra-2026-11-07/README.md)

## Replay

Start from `9e0664b98c05d586acd242930b5f5f5cc931d716` or a descendant retaining the same source bytes. Use the pinned package environment and original canonical manifests. Set `PY`, `DATA`, `BUILD`, `CHECKS` and `OUT` to the interpreter, existing fixture directory, a fresh build directory, external reference directory and a fresh results directory. Supply the actual rebuilt library digest; do not relabel rebuilt files with archived hashes. Paths should be absolute.

```bash
cmake -S . -B "$BUILD" -DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "$BUILD" --target macore -j 8
unset MTL_DEBUG_LAYER MTL_SHADER_VALIDATION MA_POISON_FREED PYTHONOPTIMIZE
export PYTHONPATH="$PWD/python" POLARS_MAX_THREADS=20 MA_MEMORY_LIMIT=51539607552
"$PY" -B -m bench.h2o_join_contract --out "$BUILD/metal-contract.json"
SOURCE_COMMIT=9e0664b98c05d586acd242930b5f5f5cc931d716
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

For the paired J5 replay, additionally set `BEFORE` to an unchanged checkout at `7100577b8c96fe8e15b22ea84e7747619bde7c18` and `BEFORE_LIB` to the retained previous native library with SHA-256 `635748fee55fc3f84698ecd89f28952d8a400cd385ec59a859533c275dd50e12`. Use a separate fresh `PAIR_OUT` directory. The baseline digest is deliberately pinned to the previous archived comparison.

```bash
mkdir -p "$PAIR_OUT"
for tier in 10m 100m; do
  "$PY" -B -m bench.h2o_join_j5 --mode paired \
    --source-commit "$SOURCE_COMMIT" \
    --manifest "$DATA/$tier-manifest.json" --query j5 \
    --library "$BUILD/libmetalarrow.dylib" --library-sha256 "$LIBRARY_SHA256" \
    --metal-symbol ma_chunked_inner_gather_i32_writable \
    --metal-symbol ma_writable_buffer_data \
    --metal-symbol ma_writable_buffer_retain \
    --metal-symbol ma_writable_buffer_release \
    --metal-contract "$BUILD/metal-contract.json" \
    --baseline-root "$BEFORE" --baseline-library "$BEFORE_LIB" \
    --scratch "$CHECKS" --seed 20261107 --out "$PAIR_OUT/j5-$tier.json" || exit
done
```

The archived runner also records per-case hashes and host snapshots; its original local paths are preserved as provenance. The audit requires the retained original native binaries/shader libraries and original baseline checkout at their recorded paths. Large fixtures/references are external; ordinary auditing follows their recorded verified hash chain, and `--rehash-large` streams their bytes again. From the repository root:

```bash
python3 -B bench/results/h2o-j5-materialization-pandas-m1-ultra-2026-11-07/audit_results.py --root "$PWD"
python3 -B bench/results/h2o-j5-materialization-pandas-m1-ultra-2026-11-07-paired/audit_results.py --root "$PWD" --mode paired
```
