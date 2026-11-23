# Polars star-query qualification, November 23, 2026

For two local Parquet inputs with 16,777,216 orders, stock Polars won all
first-use pairs. Metal won all fresh-file repeat pairs at 2.28× for revenue
and 2.33× with order count. Both paths preserved column projection and fact
row-group pruning. [End-to-end Parquet timings and reproduction commands](parquet-revenue.md)

The Parquet size sweep runs both queries from 4,096 to 67,108,864 orders
and checks the first-use and fresh-file crossover sizes with a second set
of inputs. [Parquet crossover measurements and raw trials](parquet-revenue-size-sweep.md)

The input-size sweep compares first use and repeats on freshly generated
fact and dimension frames at 15 sizes from 4,096 to 33,554,432 fact rows.
[M4 Max crossover results and raw timings](revenue-size-sweep.md)

All of the measurements above use at most 128 regions. With many result
groups MetalEngine used to be slower than stock Polars. After a change to how
the fused kernel sizes its hash table and orders its result, it was faster in
all 20 measured cases, including 3.50× with two million groups at 16,777,216
rows. [Group-count measurements](group-count.md)

## Revenue by region with an optional order count

On a 40-core Apple M4 Max, we compared each lazy query with its own stock
Polars 1.44.2 plan. Both sum positive transaction amounts by region after
a left join. The second also counts the orders contributing to each total.
Each trial started with 16,777,216 fact rows and 2,097,152 dimension rows
in memory and used 16 Polars threads.

| Aggregates | Collection | Stock Polars | MetalEngine | Paired speedup | Engine wins |
| --- | --- | ---: | ---: | ---: | ---: |
| Revenue | First use | 70.73 ms | 69.89 ms | 1.02× | 5/5 |
| Revenue | After one warm-up | 67.81 ms | 14.08 ms | 4.93× | 5/5 |
| Order count and revenue | First use | 71.62 ms | 68.52 ms | 1.03× | 5/5 |
| Order count and revenue | After one warm-up | 68.11 ms | 13.91 ms | 5.02× | 5/5 |

Times are medians across five randomized blocks. Speedups are medians of
the five within-block stock/engine ratios. Each timed collection ran in a
fresh process. Timing includes building the query and returning the sorted
DataFrame. First use includes adapter import and Metal initialization. The
repeat follows one untimed collection using the same frames and engine.

All 40 timed results matched their independent references in column names,
types, and all 129 ordered rows, including the null-region group. Each of
the 20 timed MetalEngine collections recorded two GPU dispatches. The raw
reports identify the measured commit (`fe22ebc`), native library, and
pipeline archive. [Revenue samples](m4-max-2026-11-23-revenue-16m.json) · [Order count and revenue samples](m4-max-2026-11-23-orders_revenue-16m.json)

## Main integration

On a 40-core Apple M4 Max, the integrated MetalEngine beat stock Polars
1.44.2 in every pair on the 16,777,216-row in-memory star query. All 30
timed collections matched the independent reference, including schema, row
order and the null-region group. The ten engine collections used the Metal
backend, and all twenty engine and direct fused trials recorded two GPU
dispatches each. [Raw measurements for `62b0810`](m4-max-2026-11-23-star-16m-main.json)

| Collection | Stock Polars | Direct fused Metal call | MetalEngine | Paired stock / MetalEngine | Engine wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| First use | 106.85 ms | 70.20 ms | 71.51 ms | **1.50×** | 5/5 |
| After one warm-up | 104.00 ms | 13.85 ms | 14.19 ms | **7.43×** | 5/5 |

Each time is the median of five fresh-process trials with 16 Polars threads.
The speedup is the median of the five within-block ratios. Timing starts with
materialized frames and includes query construction, result sorting and, on
first use, adapter import and native initialization. Repeats follow one
untimed collection on the same frames in the same process.

The initial integration measured 0.95× on first use and 7.62× on repeat.
The final integration selects the sole GPU directly on single-device Macs,
loads an optional archive containing the two dense Metal pipelines, and defers
Python imports for other APIs until first access. The archive, native library
and Python extension fingerprints are recorded in the final run.
[Initial integration measurements](m4-max-2026-11-23-star-16m-main-initial.json)

The integrated build also matched stock and the independent reference at
257, 1,048,576 and 16,777,216 fact rows for chunked frames, lazy Parquet scans
and frames loaded from Parquet. On the OpenFlights fixture it matched the
independent CSV calculation of 1,490 multi-carrier pairs and 4,005 carrier
listings. [Source checks](star-sources-main.json) · [OpenFlights results](real-openflights-main.json)

On the integrated build, all 45 Metal and 23 CPU-only CTest cases passed.
The Polars 1.44.2 suite passed 66 tests with one legacy-only skip. The S1
Python suite passed 336 tests with 18 skips, the pandas suite passed all 37,
and all three benchmark-verifier tests passed. The installed wheel returned
the expected example rows with physical GPU dispatch. On Polars 1.3.0 the
optional-engine import test passed. The wider 1.3.0 suite reported the same
22 existing plugin errors on both the integrated build and its main parent
(`f578b4e`).

## Original qualification and stacked PR

On a 40-core Apple M4 Max, MetalEngine ran the same 16,777,216-row lazy star
query **2.07× faster on first use** and **7.33× faster after one warm-up**
than stock Polars 1.44.2. The query filters the fact table, left-joins a
2,097,152-row dimension and aggregates by region. Rebuilding the native
library from engine commit `16c59e4` and running the same benchmark yielded
**2.05× on first use** and **8.08× after warm-up**. The original run used the
development checkout with additional local changes. Both runs matched the
independent reference in all 30 timed collections, including the schema and
all 129 ordered rows. [Original measurements](m4-max-2026-11-23-star-16m.json) · [Engine commit measurements](m4-max-2026-11-23-star-16m-pr.json)

| Run | Collection | Stock Polars | Direct fused Metal call | MetalEngine | Paired stock / MetalEngine | Engine wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | First use | 108.81 ms | 48.33 ms | 52.65 ms | 2.07× | 5/5 |
| Original | After one warm-up | 102.29 ms | 11.93 ms | 13.76 ms | 7.33× | 5/5 |
| Engine commit | First use | 107.93 ms | 50.85 ms | 52.93 ms | 2.05× | 5/5 |
| Engine commit | After one warm-up | 103.43 ms | 12.01 ms | 12.66 ms | 8.08× | 5/5 |

Times are medians across five randomized blocks with 16 Polars threads. Each
trial started in a fresh process with materialized input frames. First use
includes adapter import and initialization. The repeated trial warmed up once
on the same frames and reused the engine. Speedups are medians of the five
within-block ratios. In both runs, every timed engine collection reported a
Metal backend and recorded two native GPU dispatches. Every timed direct
fused call also recorded two dispatches. [Benchmark verifier](../../polars_relational/verify_engine.py)

## Earlier correctness and compatibility checks

| Check | Result |
| --- | --- |
| Frozen synthetic data | At 257, 1,048,576 and 16,777,216 fact rows, plain `.collect()` with engine affinity recorded two dispatches for both chunked frames and frames loaded from Parquet. Polars handled lazy Parquet scans. All nine results matched stock and the independent reference. [M4 Max](star-sources-metal.json) · [CPU fallback](star-sources.json) |
| Historical OpenFlights routes | Starting with 6,554 route records and 871 airports, the query counted 1,490 directional pairs served by multiple airlines and 4,005 carrier listings across nine origin countries. The engine recorded 15 GPU dispatches and matched stock Polars and an independent CSV calculation. [M4 Max](real-openflights-metal.json) · [CPU fallback](real-openflights.json) |
| Join and aggregation edge cases | 64 seeded datasets × four join-validation modes matched stock results or errors. These tests substitute native CPU operations for the fused operation to exercise the adapter. They cover null keys, duplicate keys, empty selections, signed 64-bit overflow and repeated collection after source mutation. A separate test requires physical GPU dispatch when a device is available. [Tests](../../../tests/polars/test_engine_qualification.py) |
| Parquet scans | Four files with ten row groups exercised projection and filter pushdown. Polars retained the lazy scans. Reading the columns into frames first let the engine recognize the same query. [Tests](../../../tests/polars/test_engine_parquet.py) |
| Upstream compatibility | 1,388 fast tests from five pinned upstream modules passed under stock Polars and with engine affinity, with identical per-test outcomes. The engine recorded 2,406 successful collections through Polars. The upstream selection excluded 3,008 cases. [Versions, source hashes and pytest arguments](upstream-1.44.2-2026-11-23.json) |

At the largest size, 8,116,520 fact rows passed the filter. Of those, 902,452
lacked a matching dimension key. They contributed 1,848,307,749 to the null
region's sum. All three input paths produced the same 129 groups.

On the engine commit, the Polars suite ran 138 tests per version. Polars
1.44.2 passed 135 with 3 skips, and 1.3.0 passed 115 with 23 skips. All
three benchmark-verifier tests passed. An earlier run of the broader
benchmark suite exposed seven failures or errors in the existing bootstrap
lifecycle tests. Those also reproduced in
isolation, where the test double lacks the context handle slot.

## Reproduce from the checkout

Use a Python environment with the `polars-engine` extra installed. On an
Apple silicon Mac with the Metal toolchain, build the checkout library with
`cmake --preset metal` and `cmake --build --preset metal`.
The source and OpenFlights checks require a positive native dispatch count
for eligible in-memory inputs whenever a Metal device is available.

```sh
export PYTHONPATH="$PWD/python"
export MA_LIBRARY="$PWD/.build/s1/libmetalarrow.dylib"
python -B -m bench.polars_relational.qualify_star
python -B -m bench.polars_relational.qualify_real_routes
python -B -m unittest discover -s tests/polars -p 'test_engine*.py'
```

Run the physical comparison in a process with access to the Mac's GPU. It
measures the same in-memory inputs with stock Polars, the direct fused call
and an unchanged query collected with MetalEngine.

```sh
python -B -m bench.polars_relational.baseline \
  --workloads star --modes lazy fused engine --size 16M --blocks 5 \
  --library .build/s1/libmetalarrow.dylib --out .build/polars-engine-benchmark.json
python -B -m bench.polars_relational.verify_engine \
  .build/polars-engine-benchmark.json
```

This loop times revenue alone and revenue with order count against their
respective stock queries.

```sh
for query in revenue orders_revenue; do
  python -B -m bench.polars_relational.baseline \
    --workloads "$query" --modes lazy engine --size 16M --blocks 5 \
    --library "$MA_LIBRARY" --out ".build/${query}-16m.json" &&
  python -B -m bench.polars_relational.verify_engine ".build/${query}-16m.json"
done
```

The verifier checks the frozen inputs, ordered result, schema and GPU dispatch
in each Metal trial. It reports paired speedups for first use and repeated
collection separately. The timings start with materialized source frames,
so they exclude reading Parquet from storage.

The same verifier can audit the integrated build and the earlier runs directly.

```sh
python -B -m bench.polars_relational.verify_engine \
  bench/results/polars-engine/m4-max-2026-11-23-star-16m.json
python -B -m bench.polars_relational.verify_engine \
  bench/results/polars-engine/m4-max-2026-11-23-star-16m-pr.json
python -B -m bench.polars_relational.verify_engine \
  bench/results/polars-engine/m4-max-2026-11-23-star-16m-main.json
```
