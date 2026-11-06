# Grouped row count, non-null count and sum on Apple M4 Max

On 16,777,216 fact rows, the complete Metal filter → left join → grouped aggregation took **12.76 ms on repeat with Polars 1.3.0** and **12.90 ms with 1.44.2**. One optimized stock Polars query took 115.01 ms and 93.15 ms respectively. On first use, including adapter initialization, Metal took 84.29 ms and 87.00 ms. All 400 timed results matched the independent oracle, including the null-region group. [Raw samples, plans and counters](m4-max-2026-11-06-grouped-star.json.gz)

## End-to-end latency

Each cell contains 20 fresh processes in randomized matched blocks. Times are milliseconds through the final sorted Polars DataFrame. P95 is nearest-rank. The final column gives the maximum lifetime peak physical footprint through the result in GiB, including setup and warm-up.

| Polars | Filter / join / group | First median | First p95 | Repeat median | Repeat p95 | Peak GiB first / repeat |
|---|---|---:|---:|---:|---:|---:|
| 1.3.0 | Stock optimized lazy | 115.87 | 119.20 | 115.01 | 119.51 | 0.884 / 0.916 |
| 1.3.0 | Stock eager | 108.43 | 112.02 | 108.04 | 113.46 | 0.771 / 0.833 |
| 1.3.0 | Native CPU | 217.14 | 229.94 | 157.41 | 159.20 | 0.942 / 0.943 |
| 1.3.0 | Metal with stock grouping | 126.03 | 132.26 | 52.32 | 55.18 | 1.222 / 1.230 |
| 1.3.0 | Metal throughout | 84.29 | 89.92 | 12.76 | 18.15 | 1.034 / 1.034 |
| 1.44.2 | Stock optimized lazy | 95.00 | 97.88 | 93.15 | 99.17 | 0.775 / 0.949 |
| 1.44.2 | Stock eager | 95.08 | 98.04 | 94.56 | 97.49 | 0.774 / 0.944 |
| 1.44.2 | Native CPU | 220.80 | 225.04 | 157.24 | 158.71 | 0.949 / 0.949 |
| 1.44.2 | Metal with stock grouping | 125.76 | 136.79 | 51.37 | 53.91 | 1.216 / 1.228 |
| 1.44.2 | Metal throughout | 87.00 | 97.70 | 12.90 | 16.53 | 1.041 / 1.041 |

Metal beat the single optimized stock query in **20/20 first-use blocks on 1.3.0** and **18/20 on 1.44.2**. The ratios of first-use medians were 1.37× and 1.09×. On repeat Metal won **20/20** on both versions, at 9.02× and 7.22×, with higher peak process memory than stock lazy. These measurements cover one M4 Max and the two pinned Polars wheels.

## Contribution of grouped aggregation

The two Metal arms use the same native filter and left join, the same intermediate Polars frames and the same final stock sort. Replacing stock grouping alone reduced full-query repeat time from **52.32 to 12.76 ms** on 1.3.0 and **51.37 to 12.90 ms** on 1.44.2. That is a **4.10×** and **3.98×** improvement. Native grouping won all 20 matched first-use and repeat blocks against this control on both wheels.

Median stage times in three separately instrumented replays follow. These replays run after result verification and describe a different memory/cache state from the timed repeat. Use the end-to-end table above for speedups.

| Polars | Execution | Filter ms | Join ms | Group ms | Sort ms |
|---|---|---:|---:|---:|---:|
| 1.3.0 | Stock eager | 22.63 | 55.43 | 26.90 | 0.13 |
| 1.3.0 | Metal with stock grouping | 12.83 | 4.06 | 35.30 | 0.15 |
| 1.3.0 | Metal throughout | 13.40 | 3.97 | 2.08 | 0.17 |
| 1.44.2 | Stock eager | 17.48 | 41.12 | 33.81 | 0.15 |
| 1.44.2 | Metal with stock grouping | 13.10 | 4.09 | 35.59 | 0.19 |
| 1.44.2 | Metal throughout | 13.26 | 3.99 | 2.03 | 0.21 |

On both versions every full Metal replay issued 12 filter dispatches, two join dispatches and one group dispatch. The grouping stage computed all three aggregates together. The importer reported **270,532,610 bytes copied for the filter**, **33,554,432 bytes for the join** and **zero bytes copied for grouping**. The joined region IDs and filtered amounts came from native output buffers that the importer could validate and reuse. Frames were materialized at each operator boundary. The filter had the largest measured stage time and input copy volume. [Benchmark runner](../../polars_relational/baseline.py)

## What was verified

The input has 2,097,152 shuffled dimension rows. Each input column starts in four independently cut chunks. Filtering positive amounts selected 8,116,520 fact rows. All paths returned the same 129 groups, sorted by region with null last, with ordered SHA-256 `5399541f5aea4f36635c6bd83a1e2351ddc6bb377eb99d3a1b9eb2f0c7e72585`. The oracle checks every group, validity and output dtype. Both native paths also matched the oracle on both Polars versions at 257, 1,048,576 and 67,108,864 fact rows. [Fixture and oracle](../../polars_relational/fixture.py) · [Stock query](../../polars_relational/queries.py)

| Region | Rows | Non-null amounts | Revenue |
|---|---:|---:|---:|
| null | 902,452 | 902,452 | 1,848,307,749 |

The positive-amount predicate removes null amounts before grouping, so the two counts agree in this particular query. Separate CPU and Metal tests keep null amounts in the input, distinguish null keys from zero, and verify that an all-null group yields its actual row count, zero valid amounts and zero sum. They also exercise empty tables, differently chunked keys and values, sparse signed keys, and Int64 wraparound. [Grouped aggregation tests](../../../tests/polars/test_relational_group.py)

## Reproduce

Use the two pinned environments from the [stock baseline](m4-max-2026-11-06-stock.md#reproduce). This run used an M4 Max with 128 GiB, macOS 26.6.2, Python 3.13.3, NumPy 2.5.2, PyArrow 20.0.0, UInt32 Polars indices and 16 Polars threads. The raw report records the measured code revision, workload source hashes, native library hash and wheel metadata.

```sh
cmake -S . -B .build/group-metal -DCMAKE_BUILD_TYPE=Release -DMA_ENABLE_METAL=ON
cmake --build .build/group-metal -j 8
python3 -B -m bench.polars_relational.baseline \
  --python .build/star-pl130/bin/python --python .build/star-pl1442/bin/python \
  --workloads star --modes lazy eager cpu gpu gpu-stock-group \
  --library .build/group-metal/libmetalarrow.dylib \
  --size 16M --threads 16 --blocks 20 --seed 20261106 \
  --host "Apple M4 Max, 128 GiB" --out .build/grouped-star.json.gz
```

Each sample starts from ordinary input DataFrames and includes input conversion, import, join uniqueness validation, execution, waits, export and final sorting. First use includes importing the adapter and creating its context. In a repeated sample the process first discards one complete result and runs the query again on the same fact and dimension, rebuilding the dimension lookup and all intermediate frames. Fixture construction and oracle verification run outside the timer. The separate [join comparison](m4-max-2026-11-06-left-join.md) measures the larger output when the caller requests every enriched row.
