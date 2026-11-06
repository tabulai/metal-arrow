# Fused Polars filter, left join and grouped aggregation on Apple M4 Max

For the full 16.8-million-row query, fusion cut first-use latency from **93.40 to 79.28 ms** on Polars 1.3.0 and from **94.88 to 76.64 ms** on 1.44.2, including the first import of ordinary input frames. It beat the materialized PR #9 implementation in all 20 first-use blocks on each version. On repeat they were effectively tied on 1.3.0, while PR #9 was 0.62 ms faster on 1.44.2. Fusion used about **18% less peak process memory** than PR #9 across both versions and regimes.

## End-to-end latency

Each cell contains 20 independent processes in randomized, matched blocks. The stock lazy arm collects one optimized query. PR #9 and the fused arm each return the same sorted Polars DataFrame. Times are milliseconds. P95 uses nearest rank. Footprint is the maximum lifetime peak physical footprint through the result, including fixture creation and any warm-up.

| Polars | Execution | First median | First p95 | Repeat median | Repeat p95 | Peak GiB first / repeat |
|---|---|---:|---:|---:|---:|---:|
| 1.3.0 | Stock optimized lazy | 136.86 | 148.38 | 127.37 | 138.09 | 0.860 / 0.915 |
| 1.3.0 | Stock eager | 133.36 | 142.64 | 120.85 | 131.20 | 0.753 / 0.826 |
| 1.3.0 | PR #9 materialized Metal | 93.40 | 105.29 | 19.48 | 25.33 | 1.036 / 1.035 |
| 1.3.0 | Fused Metal | 79.28 | 84.82 | 19.39 | 21.78 | 0.844 / 0.843 |
| 1.44.2 | Stock optimized lazy | 112.34 | 124.75 | 104.09 | 110.31 | 0.796 / 0.967 |
| 1.44.2 | Stock eager | 111.57 | 122.71 | 102.24 | 116.90 | 0.791 / 0.948 |
| 1.44.2 | PR #9 materialized Metal | 94.88 | 102.90 | 18.93 | 24.97 | 1.042 / 1.043 |
| 1.44.2 | Fused Metal | 76.64 | 93.61 | 19.55 | 23.09 | 0.850 / 0.851 |

Against one optimized stock query, first-use speedups were **1.73× and 1.47×**, and repeat speedups were **6.57× and 5.32×** (1.3.0 / 1.44.2). Fusion beat both stock modes in all 20 blocks of every comparison. Against PR #9 it won 12/20 repeat blocks on 1.3.0 and 7/20 on 1.44.2. Ratios use medians from this run. These results cover the measured workload and host.

## What fusion saved

On these inputs PR #9 dispatched 15 kernels across five command buffers. Fusion used two kernels in two command buffers. The first built and validated the unique dimension index. The second filtered, probed and reduced directly into group state. The host finalized group order and constructed the Arrow output. Device time and host waits fell in every regime. Their intervals overlap.

| Polars | Route | First device ms | Repeat device ms | First host wait ms | Repeat host wait ms |
|---|---|---:|---:|---:|---:|
| 1.3.0 | PR #9 | 11.32 | 5.63 | 22.98 | 7.80 |
| 1.3.0 | Fused | 4.08 | 3.99 | 11.47 | 4.76 |
| 1.44.2 | PR #9 | 11.18 | 5.10 | 22.76 | 7.21 |
| 1.44.2 | Fused | 4.09 | 3.97 | 11.47 | 4.71 |

Both arms copied **304,087,042 input bytes** per diagnostic replay. PR #9 imported the fact columns during filtering and the dimension columns during joining, then reused native outputs for grouping. Fusion removed the filtered and enriched frames while retaining the cost of safely importing ordinary, potentially mutable inputs. In three warmed replays per version, the fused importer took a median **13.55 ms** on 1.3.0 and **12.21 ms** on 1.44.2. This is the largest measured component of the warmed fused path.

### First-use import

Three additional fresh processes per version profiled first use after the primary run. The table separates importing the Python adapter, creating the native context, and importing the four Arrow columns. The remaining fused-call time includes Arrow wrapping, index validation, GPU submission and waits, and Polars result construction. The final sort is separate. Component medians from these instrumented processes can differ from the end-to-end medians above.

| Polars | Import adapter ms | Create context ms | Import input buffers ms | Rest of fused call ms | Sort ms |
|---|---:|---:|---:|---:|---:|
| 1.3.0 | 1.52 | 26.72 | 17.27 | 21.77 | 0.39 |
| 1.44.2 | 1.43 | 32.63 | 17.54 | 22.20 | 0.71 |

## Workload and verification

The benchmark begins with ordinary Polars frames containing 16,777,216 facts and a shuffled 2,097,152-row customer dimension. Each input column has four independently cut chunks. The query retains positive amounts, left joins on customer ID and returns row count, non-null amount count and the Int64 revenue sum per region, sorted by region with null last. The native APIs are explicit opt-ins. [Workload and independent oracle](../../polars_relational/fixture.py) · [Stock query](../../polars_relational/queries.py)

The predicate selected 8,116,520 rows. All 320 timed queries returned the same 129 ordered rows and dtypes. The null-region group held **902,452 rows, 902,452 valid amounts and 1,848,307,749 revenue**. Each measured output had ordered SHA-256 `5399541f5aea4f36635c6bd83a1e2351ddc6bb377eb99d3a1b9eb2f0c7e72585`. Both counts agree because missing amounts fail the filter. Differential tests cover matched null regions, unmatched and null fact keys, duplicate unused dimension keys, dense and sparse signed keys, independently sliced chunks, empty inputs and wrapped sums. Both Polars versions also matched the oracle on the 257-row, 1,048,576-row and 67,108,864-row fixtures. [Fused operator tests](../../../tests/polars/test_fused_star.py)

PR #9 materializes the filtered and enriched Polars frames before it aggregates. The fused implementation imports only the two fact columns and the two dimension columns, validates every non-null dimension key, then scans facts and accumulates directly into per-region state. For the benchmark's compact key domains, it builds one dense lookup and uses threadgroup-local accumulators for region IDs 0–255 plus a separate null slot. Sparse dimension keys use the existing sorted lookup. Sparse observed regions can trigger another fused fact scan with a growing hash table. Only the grouped result crosses back to Polars, which performs the same final sort as PR #9. [Kernel and runtime](../../../src/runtime/gpu_relational_join.cpp)

## Reproduce

Use the [two pinned Polars environments](m4-max-2026-11-06-stock.md#reproduce). The host was an Apple M4 Max with 128 GiB, macOS 26.6.2, Python 3.13.3, PyArrow 20.0.0, NumPy 2.5.2, UInt32 Polars indices and 16 Polars workers. The materialized arm used the original PR #9 source at `5d508af` and the exact library from its [published benchmark](m4-max-2026-11-06-grouped-star.md). The raw file identifies both builds and their library hashes.

```sh
git worktree add --detach .build/star-pr9 5d508af
cmake -S .build/star-pr9 -B .build/star-pr9-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON
cmake --build .build/star-pr9-metal --target macore -j 8
cmake -S . -B .build/star-fused-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON
cmake --build .build/star-fused-metal --target macore -j 8
python3 -B -m bench.polars_relational.baseline \
  --python .build/star-pl130/bin/python --python .build/star-pl1442/bin/python \
  --workloads star --modes lazy eager gpu fused --size 16M --blocks 20 --threads 16 \
  --library .build/star-fused-metal/libmetalarrow.dylib \
  --reference-tree .build/star-pr9 --reference-library .build/star-pr9-metal/libmetalarrow.dylib \
  --seed 20261106 --host "Apple M4 Max, 128 GiB" --out .build/fused-star.json.gz
```

Each timed sample runs in a separate process. A first-use worker constructs the ordinary input frames with the common dependencies loaded, then starts timing before the first query. It charges the Metal arms for importing the adapter, creating the context, importing input buffers, validating and building the lookup, dispatching, waiting, exporting and sorting. A repeat worker discards one complete result, then repeats on the same source frames with fresh input imports and a rebuilt dimension index. Fixture creation, interpreter startup and oracle checks are outside both timers. Driver and OS caches may carry across processes. [Runner](../../polars_relational/baseline.py) · [Raw timings, profiles and provenance](m4-max-2026-11-06-fused-star.json.gz)
