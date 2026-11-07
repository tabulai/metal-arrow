# Merged-version H2O pandas joins on M1 Ultra

This fresh November 7, 2026 rerun measures all five H2O joins at 10M and 100M rows using merged implementation **`cb9209a1b8acf1a8328e0cff926ed029778153ac`**. The additional three-engine harness is committed at `b84b157faef1ac1dd508549e7b9f59ad9c651054`; it does not change the native implementation, Python package, peer adapters or validator. The harness verifies all 189 implementation and helper source files against the merged Git blobs before and after each case.

Metal Arrow had the lowest median in **all ten cases** and finished first in **53 of 60 timed rounds**. All **210 warmup and timed outputs** passed exact validation. Times below are median wall-clock **milliseconds** from prepared pandas inputs through complete pandas outputs, with each size's fastest engine bolded.

| Query | Operation | 10M Metal Arrow | 10M DuckDB | 10M PyArrow | 100M Metal Arrow | 100M DuckDB | 100M PyArrow |
|---|---|---:|---:|---:|---:|---:|---:|
| J1 | Small inner join on id1 | **106.56** | 232.17 | 118.87 | **804.39** | 1,960.79 | 1,065.39 |
| J2 | Medium inner join on id2 | **83.84** | 284.69 | 127.11 | **1,083.60** | 3,404.89 | 1,542.83 |
| J3 | Medium left join on id2 | **74.75** | 486.64 | 167.15 | **799.99** | 5,274.29 | 1,854.44 |
| J4 | Medium inner join on categorical id5 | **104.34** | 285.67 | 137.03 | **1,144.37** | 3,422.11 | 1,380.41 |
| J5 | Large inner join on id3 | **117.87** | 369.47 | 496.28 | **5,897.45** | 11,572.57 | 6,403.21 |

Ratios below divide each peer's median by Metal Arrow's median. They are ratios of medians, not medians of paired ratios. Every result includes all 9–13 output columns.

| Case | DuckDB / Metal median | PyArrow / Metal median | Output rows |
|---|---:|---:|---:|
| J1 · 10M | 2.18× | 1.12× | 8,998,860 |
| J2 · 10M | 3.40× | 1.52× | 8,998,412 |
| J3 · 10M | 6.51× | 2.24× | 10,000,000 |
| J4 · 10M | 2.74× | 1.31× | 8,998,412 |
| J5 · 10M | 3.13× | 4.21× | 9,000,000 |
| J1 · 100M | 2.44× | 1.32× | 89,997,128 |
| J2 · 100M | 3.14× | 1.42× | 89,995,511 |
| J3 · 100M | 6.59× | 2.32× | 100,000,000 |
| J4 · 100M | 2.99× | 1.21× | 89,995,511 |
| J5 · 100M | 1.96× | 1.09× | 90,000,000 |

All six timed samples are retained; no slow samples were excluded. Ranges and paired wins help show the observed variability. Each receipt also records paired-ratio medians and ranges.

| Case / raw receipt | Metal Arrow range, ms | DuckDB range, ms | PyArrow range, ms | Metal wins vs DuckDB / PyArrow |
|---|---:|---:|---:|---:|
| [J1 · 10M](j1-10m.json) | 54.25–123.67 | 204.61–267.60 | 102.31–127.03 | 6/6 / 4/6 |
| [J2 · 10M](j2-10m.json) | 45.39–120.27 | 251.18–329.09 | 111.28–138.61 | 6/6 / 6/6 |
| [J3 · 10M](j3-10m.json) | 71.93–76.46 | 453.79–524.45 | 143.78–173.96 | 6/6 / 6/6 |
| [J4 · 10M](j4-10m.json) | 65.43–167.04 | 273.51–321.18 | 120.30–144.06 | 6/6 / 5/6 |
| [J5 · 10M](j5-10m.json) | 91.32–145.32 | 317.24–432.07 | 478.15–507.21 | 6/6 / 6/6 |
| [J1 · 100M](j1-100m.json) | 601.65–927.37 | 1,853.53–2,776.92 | 1,008.08–1,391.98 | 6/6 / 6/6 |
| [J2 · 100M](j2-100m.json) | 730.86–1,773.23 | 3,271.86–3,858.35 | 1,238.45–2,692.57 | 6/6 / 5/6 |
| [J3 · 100M](j3-100m.json) | 741.17–872.73 | 5,116.10–5,395.04 | 1,637.84–2,549.32 | 6/6 / 6/6 |
| [J4 · 100M](j4-100m.json) | 876.00–2,289.67 | 3,107.38–3,547.97 | 1,182.05–2,103.27 | 6/6 / 4/6 |
| [J5 · 100M](j5-100m.json) | 1,569.53–6,119.79 | 8,480.59–12,810.03 | 5,740.26–9,106.44 | 6/6 / 5/6 |

## Method and validation

Each query and size runs in a separate process, sequentially. Each engine runs one warmup followed by six timed calls, covering all six engine permutations exactly once. Each engine occupies every position twice, and each ordered within-round adjacent pair occurs twice. This yields 21 checked outputs per case and 210 across the ten cases. [Harness](../../h2o_join_merged.py) · [Serial runner](run_suite.py)

Common pandas input preparation is outside timing. Each timed call includes fresh Metal input snapshots or peer conversion, categorical key-label alignment, DuckDB registration, the join, and complete pandas result construction. Metal's fused inner joins include the sequential copy from immutable native outputs to writable pandas storage. J3 keeps the existing left-join route, including pandas copy-on-write sharing of unchanged left payloads. DuckDB's `.df()` and PyArrow's `.to_pandas()` exports and categorical reconstruction are timed. File reads, native/context creation, garbage collection and validation are excluded. The existing adapters use read-only `Series.array.codes` views, as in the final optimization comparison. [Peer adapters](../../h2o_join_pandas.py) · [Shared materialization](../../h2o_join_materialize.py)

The fixtures and independent Polars row-index references are unchanged from the [original run](../h2o-joins-pandas-m1-ultra-2026-11-07/README.md). The replay rehashes every input and reference file used by each case, verifies its metadata and archived receipt, and checks every output column in bounded batches. Validation covers every payload value, null mask, row count, column name, pandas dtype, categorical dictionary and unique-left-row coverage. J3 uses float64/NaN for missing right integer payloads in all engines. Engine row ordering is reconciled for checking; Metal preserves left order. [Replay and validation](../../h2o_join_replay.py)

Native counters must show one GPU operation and three command buffers on every call, with six dispatches for J1/J2/J4, seven for the packed J5 path and three for J3. Exact snapshot counts and imported bytes are derived independently from the input shapes and physical dtypes. All calls require fresh snapshots and zero residency hits. Actual native symbol mappings, library/metallib hashes and a positive Metal-context flag are recorded. [Snapshot contracts](metal-contract.json) · [Independent receipt audit](audit.json) · [Audit script](audit_results.py)

## Host, source and build

The host was an Apple M1 Ultra with 20 CPU cores, 64 GPU cores and 128 GiB unified memory, running macOS 26.5.1. Python 3.14.2, pandas 3.0.5, NumPy 2.3.5, DuckDB 2.0.0, PyArrow 23.0.0 and Polars 1.40.0 match the previous run. DuckDB and PyArrow each use 20 compute threads. The native context has a 48 GiB allocation limit. The build is `RelWithDebInfo`, `MA_ENABLE_METAL=ON`; benchmark calls run without shader/API validation or poison instrumentation.

The fresh build passed seven relevant native CTests, including validated GPU columns, shared Metal storage, ABI conformance and kernel inventory checks. All 25 public join and benchmark-adapter tests passed with a positively verified Metal context. [Native checks](qualification/ctest.log) · [Python checks](qualification/python-joins.log) · [Configure log](qualification/configure.log) · [Build log](qualification/build.log)

| Artifact | SHA-256 |
|---|---|
| Native dylib | `635748fee55fc3f84698ecd89f28952d8a400cd385ec59a859533c275dd50e12` |
| Metal shader library | `cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294` |
| Shared peer materializer | `9540e25029d8f700773dc1ee3a42316050722b2e7a131a45bb096b938dcd4307` |
| Schema-derived contracts | `c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac` |
| 10M fixture manifest | `68bdc53c23328b03dac8d623cf3e5768460502baa6ff2cf89f5a0f42f4d3ff34` |
| 100M fixture manifest | `59ec05de98d761839e5fe57dc6b3c822e183c18b929e5e85b3ce0745cf3e0ee6` |

The working desktop retained its background CPU and desktop workloads. Recorded one-minute load averages ranged from **7.40 to 11.22**; [run.json](run.json) preserves load, GPU-utilization and swap snapshots. Swap already in use at the start was 29.55 GiB; this occupancy does not measure the swap I/O rate during a call. The largest recorded native allocator peak was **15.26 GiB**. This accounting includes cached buffers and pending reservations; it is not process RSS or simultaneous physical storage. Large outputs and host activity can affect latency. These measurements characterize this run on the shared machine.

The earlier [four-arm optimization comparison](../h2o-fused-joins-pandas-m1-ultra-2026-11-07/README.md) is preserved separately. This rerun has three engines and one Metal context, a different interleaving, six rather than eight timed calls, and fresh host conditions. The timed implementation is unchanged; differences between the reports do not establish a code regression or improvement.

## Replay

Start from harness commit `b84b157faef1ac1dd508549e7b9f59ad9c651054` or a descendant retaining the same implementation/helper sources. Use the pinned environment and existing canonical manifests from the original report. Set `PY`, `DATA`, `BUILD`, `CHECKS` and `OUT` to the interpreter, existing fixture directory, a fresh build directory, external oracle directory and a fresh output directory. The harness rejects altered source bytes and peer-adapter/contract hashes. Large fixtures and oracle files remain external; missing references can be independently regenerated by the replay.

```bash
cmake -S . -B "$BUILD" -DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "$BUILD" --target macore -j 8
unset MTL_DEBUG_LAYER MTL_SHADER_VALIDATION MA_POISON_FREED PYTHONOPTIMIZE
export PYTHONPATH="$PWD/python" POLARS_MAX_THREADS=20 MA_MEMORY_LIMIT=51539607552
"$PY" -B -m bench.h2o_join_contract --out "$BUILD/metal-contract.json"
mkdir -p "$CHECKS" "$OUT"
for tier in 10m 100m; do
  for query in j1 j2 j3 j4 j5; do
    "$PY" -B -m bench.h2o_join_merged \
      --manifest "$DATA/$tier-manifest.json" --query "$query" \
      --library "$BUILD/libmetalarrow.dylib" \
      --metal-contract "$BUILD/metal-contract.json" \
      --scratch "$CHECKS" --seed 20261107 \
      --out "$OUT/$query-$tier.json" || exit
  done
done
```

A rebuilt binary may have a different digest; each new receipt records its actual mapped library and hash. Do not relabel rebuilt files with archived hashes. The archived [runner](run_suite.py) also records host snapshots and case hashes, with the original local paths preserved as provenance.

The independent receipt audit can be run from the repository root with `python3 bench/results/h2o-merged-joins-pandas-m1-ultra-2026-11-07/audit_results.py --root "$PWD"`. It recomputes summaries and verifies source, native-image, contract, manifest and receipt hashes. The audit requires the original native dylib and metallib retained at their recorded external build paths. Add `--rehash-large` to reread the external input and reference files as well.
