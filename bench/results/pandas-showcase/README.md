# Explicit pandas GPU showcase — M4 Max, 2026-10-23

These are measurements of the current native library through the
[checkout examples](../../../examples/README.md), including conversion back to
pandas. They are synthetic examples, not transparent pandas acceleration or
general application benchmarks. [Review and remaining work](../../../docs/s1/pandas-review-2026-10-23.md).

Apple M4 Max; pandas 3.0.5, PyArrow 20.0.0, NumPy 2.5.2. Two warmups and five
measured calls per route; medians below. All returned DataFrames matched pandas.
Every nonempty GPU case recorded completed operations, command buffers and
dispatches. Each report includes samples, p95, hardware/package details and
source/library hashes. All three runs used source `13a0ac2e91de35a2` and library
`79d406cb630872ec` (full hashes in JSON).

## One million input rows

| Dtypes | Operation | pandas ms | Resident native CPU ms | Resident GPU ms | Full GPU round trip ms | pandas / full GPU |
|---|---|---:|---:|---:|---:|---:|
| Arrow | take | 4.364 | 3.832 | 3.132 | 30.191 | 0.14x |
| Arrow | filter | 4.010 | 3.792 | 1.846 | 39.733 | 0.10x |
| Arrow | sort + gather | 98.986 | 62.939 | 4.323 | 42.410 | 2.33x |
| nullable | take | 4.482 | 3.868 | 3.482 | 32.146 | 0.14x |
| nullable | filter | 3.423 | 3.828 | 1.787 | 42.239 | 0.08x |
| nullable | sort + gather | 94.576 | 62.748 | 4.633 | 47.579 | 1.99x |

Sources: [Arrow-backed run](m4/arrow-1m.json),
[nullable run](m4/nullable-1m.json). A ratio below 1 means pandas won. Take
selects 500,000 positions with replacement. Filter constructs a nullable
predicate over the amount and active columns. Sort uses group ascending and
amount descending, with stable ties and nulls last. All operations carry the
categorical, Boolean, timezone and physical index columns too.

Sorting is the useful end-to-end demonstration here. Selection wins at the
resident operation boundary but import/export costs make its full round trip
slower than pandas. Native CPU sorting uses the same radix-based family, so
the resident CPU comparison helps separate the algorithm from the device.

The five measured calls made **zero new native buffer allocations** on each
resident GPU route. Their counters recorded 115 cached reuses for take, 110
for filter and 270 for sort. These count buffers, not rows or bytes. Releasing
each native result allowed reuse; retaining exported DataFrames changes that
lifetime. Pipeline compilation is process-cached and outside these warm trials.

## Small input control

At [1,024 rows with nullable dtypes](m4/nullable-1024.json), pandas took
0.056/0.133/0.222 ms for take/filter/sort; complete GPU round trips took
2.165/2.523/4.747 ms. All three GPU routes are slower at this size, including
their resident timings. The examples therefore do not infer an AUTO threshold
or assert performance in tests.

## Reproduce and interpret

```sh
python3 -B -m examples.pandas_gpu --rows 1000000 --repeat 5 --backend arrow \
  --output .build/pandas-arrow-1m.json
python3 -B -m examples.pandas_gpu --rows 1000000 --repeat 5 --backend nullable \
  --output .build/pandas-nullable-1m.json
python3 -B -m examples.pandas_gpu --rows 1024 --repeat 5 --backend nullable \
  --output .build/pandas-nullable-1024.json
```

Resident timers include native output creation, but exclude import, pandas
conversion and result release. Full round trips include context creation,
snapshots, CPU mask construction, computation, pandas export and context close;
returned DataFrame destruction is outside every timer, as for pandas. Processes
are warm, and fresh-process cold start was not measured. Input generation and
the deliberate conversion to Arrow dtypes are outside all timers.

These are fixed-seed, fixed-route-order, single-process trials on one machine.
Five samples are illustrative, especially for p95. They do not qualify M1,
memory-constrained machines, other dtype mixes or production workloads. The
native budget is 2 GiB per context; it does not include pandas/PyArrow heaps.

Validation: [record](validation.json), [native log](m4/native-tests.log), [S1 Python log](m4/s1-tests.log),
[S0 Python log](m4/s0-tests.log). Native tests passed 32/32; S1 passed 137/137,
including the 15 new pandas tests. The CPU-only library passed the three
applicable new tests and skipped 12 GPU tests. S0 passed 82 tests, but its graph
integration class failed setup before seven more could run because its stored
build provenance no longer matches the sibling graph source.
