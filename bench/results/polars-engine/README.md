# Polars star-query qualification, November 23, 2026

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

## Correctness and compatibility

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
benchmark suite exposed seven failures
or errors in the existing bootstrap lifecycle tests. Those also reproduced in
isolation, where the test double lacks the context handle slot.

## Reproduce from the checkout

Use a Python environment with the `polars-engine` extra installed. On an
Apple silicon Mac with the Metal toolchain, build the checkout library with
`cmake --preset metal` and `cmake --build --preset metal --target macore`.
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

The verifier checks the frozen inputs, ordered result, schema and GPU dispatch
in each Metal trial. It reports paired speedups for first use and repeated
collection separately. The timings start with materialized source frames,
so they exclude reading Parquet from storage.

The same verifier can audit the archived runs directly.

```sh
python -B -m bench.polars_relational.verify_engine \
  bench/results/polars-engine/m4-max-2026-11-23-star-16m.json
python -B -m bench.polars_relational.verify_engine \
  bench/results/polars-engine/m4-max-2026-11-23-star-16m-pr.json
```
