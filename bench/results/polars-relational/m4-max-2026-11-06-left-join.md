# Polars unique-dimension left join on Apple M4 Max

With input import, uniqueness validation and materialization included, the repeated filter → left join ran **2.23× faster than a single optimized Polars query on 1.3.0** and **1.99× faster on 1.44.2**. Metal won all 20 repeated blocks on each version. Stock lazy had the lower first-use median on both versions. All 320 timed outputs matched the frozen reference.

## End-to-end latency

Milliseconds from ordinary fact and dimension DataFrames to the materialized 8.1M-row result. Each cell has 20 fresh processes in randomized matched blocks. P95 is nearest-rank. Process memory is the maximum observed lifetime peak physical footprint through the result, including fixture construction and any warm-up.

| Polars | Execution | First median | First p95 | Repeated median | Repeated p95 | Peak GiB first / repeated |
|---|---|---:|---:|---:|---:|---:|
| 1.3.0 | Stock lazy | 87.60 | 95.22 | 84.12 | 87.41 | 0.861 / 0.883 |
| 1.3.0 | Stock eager | 88.95 | 93.63 | 85.96 | 90.46 | 0.773 / 0.820 |
| 1.3.0 | Native CPU join | 129.53 | 143.91 | 78.86 | 81.19 | 0.754 / 0.981 |
| 1.3.0 | Metal join | 93.94 | 112.25 | 37.72 | 39.86 | 0.843 / 1.094 |
| 1.44.2 | Stock lazy | 69.34 | 77.43 | 64.67 | 68.07 | 0.779 / 0.930 |
| 1.44.2 | Stock eager | 67.71 | 73.24 | 63.79 | 69.59 | 0.778 / 0.953 |
| 1.44.2 | Native CPU join | 124.34 | 133.80 | 73.51 | 76.97 | 0.761 / 0.993 |
| 1.44.2 | Metal join | 91.94 | 98.67 | 32.57 | 35.60 | 0.851 / 1.106 |

On first use Metal beat stock lazy in 2 of 20 blocks on 1.3.0 and 0 of 20 on 1.44.2. On repeat it returned the same table with higher process peak footprint. These are single-host measurements of the explicit join.

## Join cost

Median milliseconds in three separate stage-timed replays per cell, after initial execution. The join column includes conversion, input snapshots, uniqueness checks, lookup, payload gather and assembly for the native modes.

| Polars | Stock eager join | Native CPU join | Metal join | Polars filter before Metal join |
|---|---:|---:|---:|---:|
| 1.3.0 | 55.26 | 48.37 | 11.01 | 26.59 |
| 1.44.2 | 42.22 | 49.16 | 10.25 | 21.88 |

Every timed native call copied 98,486,592 input bytes. The three imported columns were the selected customer IDs, dimension IDs and region IDs. Each GPU call issued two dispatches in two command buffers. Median repeated GPU time was 2.18 ms on 1.3.0 and 2.16 ms on 1.44.2. The standalone eager filter now takes longer than the warmed Metal join on both versions. The next planned grouped-aggregation stage must also account for the unmatched rows retained by this left join.

## Workload

The input is the frozen 16,777,216-row fact table and 2,097,152-row shuffled dimension from the stock baseline. All four modes filter positive amounts and return the complete, left-ordered table of customer ID, amount and nullable region ID. Stock eager uses two DataFrame operations. Stock lazy collects one optimized query. The two adapter modes use the same eager Polars filter followed by `metal_arrow.polars.join(..., on="customer_id", how="left", execution=...)`. Each join uses the default `validate="m:m"`; the native path must prove uniqueness before returning. [Fixture and oracle](../../polars_relational/fixture.py) · [Stock baseline](m4-max-2026-11-06-stock.md)

First-use timing begins with ordinary, independently chunked Polars frames and includes adapter import, context creation, input snapshots, full dimension validation, device submission and waits where applicable, and Polars result assembly. In the repeated regime each worker first runs the entire operation once, releases its output, and repeats it on the same fact and dimension. The filter creates a new left input. The adapter imports the keys and dimension payload and rebuilds the index on every call. Polars and PyArrow are already imported. macOS and driver caches carry across worker processes. Fixture construction and result verification are outside each timer.

Each measured result must match the independent NumPy oracle for every output row in source order, including dtypes and null validity. The expected output has 8,116,520 rows, 902,452 unmatched rows and ordered SHA-256 `db934f8d448eeb5bbf514023d699b12cdf4db557bdba30a7ea575f1783e2089a`. The runner rejects a GPU sample without GPU dispatches or a CPU sample with GPU dispatches. Separate replay timings measure the eager filter and join individually and record the stock lazy node profile. [Benchmark runner](../../polars_relational/baseline.py) · [Raw samples and profiles](m4-max-2026-11-06-left-join.json.gz)

## Reproduce

Use the two pinned Python environments from the [stock baseline](m4-max-2026-11-06-stock.md#reproduce). This comparison uses an M4 Max with 128 GiB, macOS 26.6.2, CPython 3.13.3, NumPy 2.5.2, PyArrow 20.0.0, standard UInt32 Polars indices and 16 Polars threads. Build the library with the Apple Metal toolchain, then run from the repository root.

```sh
cmake -S . -B .build/join-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON
cmake --build .build/join-metal --target macore -j 8
python3.13 -B -m bench.polars_relational.baseline \
  --python .build/star-pl130/bin/python --python .build/star-pl1442/bin/python \
  --workloads enriched --modes lazy eager cpu gpu \
  --library .build/join-metal/libmetalarrow.dylib --size 16M --blocks 20 \
  --seed 20261106 --threads 16 --host "Apple M4 Max, 128 GiB" \
  --out .build/left-join.json.gz
```
