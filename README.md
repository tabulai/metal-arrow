# Metal Arrow

Metal Arrow runs operations on Apache Arrow tables using Metal and native CPU
code on Apple silicon. It works with [pandas](#pandas-integration),
[Polars](#run-a-polars-lazy-query-on-metal), metal-graph and mlx-geospatial.

## Native Parquet reads in [0.1.3](https://github.com/tabulai/metal-arrow/releases/tag/v0.1.3)

The [PyPI wheel](https://pypi.org/project/metal-arrow/0.1.3/) now includes a
**[native Parquet reader](#direct-parquet-reads)**. Existing `ma.read_parquet` calls
can decode selected columns from Snappy and Zstd files directly into Metal Arrow buffers.

On an M4 Max, the reader returned four columns from nearly 60 million rows in
**30–60 ms**. Across three file layouts, warm reads were **16.2× to 22.3× faster**
than with the 0.1.2 wheel.

![Median warm read times from 0.1.2 to 0.1.3 in milliseconds. DuckDB Zstd fell from 662.5 to 29.7, Polars defaults from 650.7 to 39.8, and PyArrow defaults from 966.2 to 59.6.](bench/results/tpch-parquet-wheel-m4-max-2026-12-24/projection.png)

The [0.1.3 benchmark build](bench/results/tpch-parquet-wheel-m4-max-2026-12-24/README.md#public-parquet-reads)
used the same native reader as the release. The 0.1.2 wheel used PyArrow for
all reads. All four columns matched PyArrow on each file.

Version 0.1.3 also [fixes a grouped-sum error](https://github.com/tabulai/metal-arrow/pull/47)
that affected M1 and M2 Macs running macOS 26.

### Install 0.1.3

On Apple silicon with macOS 26+ and CPython 3.11+, install the `native-parquet`
extra to select PyArrow 27 and enable the reader.

```sh
python -m pip install --upgrade \
  'metal-arrow[native-parquet]==0.1.3'
```

With other supported PyArrow versions or unsupported column layouts, reads
automatically fall back to PyArrow. See [direct Parquet reads](#direct-parquet-reads)
for examples of filtering rows and converting decimal prices to cents.

## TPC-H on M4 Max

Metal Arrow 0.1.3 had the lowest median time for all 22 queries at each scale
in this run. It used specialized CPU and GPU plans written for TPC-H.
Quixote used hand-written plans, DuckDB ran SQL and Polars used lazy queries.
All four engines read the same Zstd Parquet files at each scale.

![Sums of 22 query medians in seconds at SF1, SF10 and SF100 respectively. Metal Arrow 0.283, 1.036, 9.84. Quixote 1.084, 7.609, 64.87. DuckDB 1.346, 10.422, 90.38. Polars 1.347, 8.920, 75.47.](bench/results/tpch-four-engines-m4-max-2026-12-26/comparison.png)

This unofficial comparison ran on a **shared machine**. Other jobs used about
35% of CPU capacity during SF100, which can affect the engines differently.
All 1,056 answers passed verification, including warm-ups.
[See the timings, CPU load and reproduction steps.](bench/results/tpch-four-engines-m4-max-2026-12-26/README.md)

In a [separate SF10 comparison under lighter load](bench/results/tpch-fast-decoding-m4-max-2026-12-23/README.md),
faster Zstd decoding and moving small operations to the CPU cut the sum of
22 query medians by **47%** compared with 0.1.2, from 0.826 s to 0.440 s.

## Run a Polars lazy query on Metal

Install the engine with `python -m pip install 'metal-arrow[polars-engine]'`.
This selects Polars 1.44.2. Set the engine once before collecting lazy queries.

```python
import polars as pl
from metal_arrow.polars import MetalEngine

engine = MetalEngine()
pl.Config.set_engine_affinity(engine)
result = query.collect()
print(engine.last_execution)
```

MetalEngine can sum revenue by region, optionally counting orders with
`pl.len()`. Both queries accept in-memory frames or a pair of local
`pl.scan_parquet` inputs. They filter orders, left join a unique-key
customer dimension, aggregate, and sort by region. With in-memory frames
and unique non-null fact keys after filtering, the query can continue after
the aggregation with another sort order, a row limit, `with_columns` or a
`filter` on the totals.
Polars runs those steps on the Metal result. On a 40-core M4 Max with
16,777,216 in-memory fact rows, the two revenue queries ran about as fast as stock
Polars 1.44.2 on first use and about five times faster after one warm-up.
Each speedup is the median of five paired comparisons against the same
query on stock Polars. [Benchmark results and GPU dispatch counts](bench/results/polars-engine/README.md)

| Aggregates by region | First use | Repeat on the same frames |
| --- | ---: | ---: |
| Revenue | **1.02×** | **4.93×** |
| Order count and revenue | **1.03×** | **5.02×** |
| Row count, non-null amount count and revenue (PR #31) | 1.50× | 7.43× |

Across in-memory input sizes on the M4 Max, first use began to favor Metal at
15,728,640 fact rows for revenue alone and 16,777,216 with order count.
After warming the engine on different frames, the first median wins came
at 65,536 and 98,304 rows, respectively. By 262,144 rows, both queries
won all 12 fresh-frame comparisons across two runs. [Size sweep, timings and crossover checks](bench/results/polars-engine/revenue-size-sweep.md)

With **local Parquet scans** at 16,777,216 fact rows, stock Polars won all
first-use pairs. After warming the engine on a different file pair, Metal
won all five repeats for each query. Times below include building both
scans, reading and decoding the files, and returning the sorted result.
Both engines used a primed OS file cache, projected two of four columns
per table, and read 48 of 64 fact row groups. [Parquet benchmark and raw timings](bench/results/polars-engine/parquet-revenue.md)

| Aggregates by region | First use, stock / Metal | Paired speedup | Fresh-file repeat, stock / Metal | Paired speedup |
| --- | ---: | ---: | ---: | ---: |
| Revenue | 82.25 / 143.04 ms | 0.58× | 75.33 / 33.07 ms | **2.28×** |
| Order count and revenue | 81.84 / 144.70 ms | 0.56× | 77.52 / 33.35 ms | **2.33×** |

The M4 Max Parquet size sweep found the following crossovers with a primed
OS file cache. Each entry gives the smallest tested fact row count where the
median favored Metal and stayed ahead at larger tested sizes. Win counts
come from seven pairs on the finer grid.

| Aggregates by region | First-use crossover | Fresh-file repeat crossover |
| --- | ---: | ---: |
| Revenue | **32,505,856** rows · 1.023× · 7/7 wins | **262,144** rows · 1.015× · 4/7 wins |
| Order count and revenue | **32,505,856** rows · 1.026× · 7/7 wins | **294,912** rows · 1.022× · 5/7 wins |

At 31,457,280 rows, stock still narrowly led on first use for both queries.
At 524,288 rows, Metal won all 12 fresh-file repeat pairs per query across
the two runs. [Parquet size sweep, crossover brackets and raw timings](bench/results/polars-engine/parquet-revenue-size-sweep.md)

Polars handles other plans and machines without an available Metal device.
It also runs `LazyFrame.profile()` and every query collected with
`POLARS_PANIC_ON_ERR=1`. Each collection uses one plan. When the filtered
fact keys repeat, Metal supports a bare aggregation, an unsorted limit
pushed into the aggregation, or a direct ascending, nulls-last sort by
region. Polars handles other endings with repeated keys so the original
join can enforce `validate=`. [Using MetalEngine](docs/polars-engine.md)

## Project status

**S1 is in progress.** The experimental native shared library manages CPU and
Metal storage, checks allocation budgets and provides native CPU take and scan.

- [Arrow columns, chunks and native C import/export](docs/s1/arrow-columns.md),
  [take and filter](docs/s1/selection.md) and [tables](docs/s1/tables.md)
  preserve schemas, nested layouts, dictionaries and metadata across snapshot
  imports, independently retained exports, selection and table streams.
- The library supports [stable sorting and permutation inversion](docs/s1/sorting.md)
  and [factorization with dictionary encoding and decoding](docs/s1/factorization.md).
  [Lazy joins and top-K queries](#lazy-joins-and-top-k-queries) can skip unused
  input columns and gather only the leading rows of a stable sort.
- The [Metal runtime](docs/s1/gpu-execution.md) can force take, scan, sort and
  inversion onto the GPU. It reuses released storage through a [per-context
  buffer cache](docs/s1/buffer-cache.md). [GPU selection, sorting and inversion](docs/s1/gpu-columns.md)
  work on columns, chunks and tables. Metal can gather strings and lists.
  String sort keys still require CPU execution.
- [Construction and segment primitives](docs/s1/construction.md) reproduce
  metal-graph's `Graph::build` byte for byte. Both CPU and GPU support histograms,
  stable descending positions, gather, COO symmetrization, stable COO to CSR
  conversion, segment boundaries and integer reductions. Float segment sums run on the CPU.

**S0 is complete for two reference environments.** The [closure record](bench/results/s0-closure.md)
covers feasibility contracts, native interchange experiments and application baselines.
See the [implementation plan](docs/implementation-plan-v0.1.md),
[closure scope](docs/s0/closure-scope.md),
[capability inventory](bench/workloads/s0-capabilities.json) and
[S0 decisions](docs/s0/decisions.md).

## Build and test the native foundation

The core needs CMake and a C++20 compiler. It links neither Python, libarrow
nor MLX. CPU storage is the default; add `-DMA_ENABLE_METAL=ON` on Apple Silicon
to enable owned shared Metal buffers. The metal-cpp headers are vendored in
`third_party/metal-cpp` (see its `PINNED_VERSION.md`), so a clean checkout
builds without other repositories. `CMakePresets.json` names the same
configuration (`cmake --preset metal`) plus sanitizer and CPU-only trees:
`metal-asan-ubsan`, `metal-tsan`, `cpu-only` and `cpu-asan-ubsan`.

```sh
cmake -S . -B .build/s1 -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMA_ENABLE_METAL=ON
cmake --build .build/s1 -j 6
ctest --test-dir .build/s1 --output-on-failure
python3 -B -m unittest discover -s tests/s1 -v
PYTHONPATH=python MA_S1_ARROW_STORAGE=metal python3 -B -m unittest discover -s tests/s1 -p "test_native_*.py" -v
```

The final command uses PyArrow as an independent oracle and ctypes to call
`libmetalarrow`. With `MA_S1_POISON=1` the Python suites create contexts that
poison unwritten output bytes; ctest registers poisoned native runs too. See the [current Arrow validation evidence](bench/results/s1-arrow/validation.md)
and the [first foundation checkpoint](bench/results/s1/validation.md).
New GPU routes follow the [kernel conventions](docs/s1/kernel-conventions.md)
and [ABI conventions](docs/s1/abi-conventions.md). Their native tests build on
`tests/native/route_harness.hpp`, which compares the CPU route with forced GPU
and also checks command-buffer counts, memory budgets and steady-state reuse.

Build the release wheel once with Python 3.13 on Apple Silicon. The isolated
build uses PyArrow 27 headers and links to the versioned libraries supplied by
PyArrow at runtime. The core still loads independently of those libraries.

```sh
MACOSX_DEPLOYMENT_TARGET=26.0 python -m build --wheel --outdir .build/dist
```

Install that same wheel with PyArrow 27 in separate Python 3.11 through 3.14
environments. Unset `MA_LIBRARY` and `MA_S1_LIBRARY` so the tests load the
installed package. In each environment run both checks.

```sh
python -I tests/s1/test_python_abi_compat.py
python -I tests/check_parquet_wheel.py
```

In a separate environment with PyArrow 20, run
`python -I tests/check_parquet_wheel.py --expect-fallback` to verify that
the same wheel reads files without loading an incompatible plug-in.

The [mutation runner](docs/s1/mutations.md) checks that the tests notice
seeded bugs:

```sh
python3 tests/mutation/run.py --suite tests/mutation/seed.json
python3 tests/mutation/run.py --suite tests/mutation/x0.json
python3 tests/mutation/run.py --suite tests/mutation/parquet_footer.json
```
`include/ma_runtime.h` provides synchronous immutable storage, explicit import
copy policies, memory counters and checked operations. Forced GPU execution of
the raw primitives runs Metal kernels on Metal-storage contexts, matches the
native CPU route exactly and fails with an unsupported status anywhere else; `AUTO`
routes large or GPU-resident workloads to Metal and keeps small host-ready inputs on
the multicore CPU (see `src/runtime/policy.cpp`). See the
[GPU execution contract](docs/s1/gpu-execution.md); ctest also runs the GPU tests
under Metal API and shader validation. Metal-storage contexts cache released
buffers for reuse by later allocations of the same capacity; cached bytes stay
charged until reused, evicted or trimmed. The automatic cache limit starts at a
quarter of the available context budget and grows with the observed owned-buffer
footprint, up to half that budget. Explicit cache limits remain fixed, including
zero; trimming releases idle storage without changing the policy. This can retain
more idle memory between calls while preserving the hard allocation budget and
the lifetime of live outputs. See the [buffer cache contract](docs/s1/buffer-cache.md).
Column, chunk and table take, filter, combine, sort_indices and inversion also
have forced-GPU routes for null, Boolean, fixed-width, struct and dictionary
layouts. They read chunked inputs through tables of GPU addresses and match the
CPU results byte for byte, including accounting and retained dictionaries. See
the [GPU column routes](docs/s1/gpu-columns.md).
The construction and segment primitives in `ma_runtime.h` have native CPU and
forced-GPU routes; float segment sums are CPU-only for now. Their composition of
metal-graph's build is compared with `Graph::build` itself by an opt-in suite
that needs an oracle linked from the metal-graph checkout:

```sh
tests/oracle/build_mg_oracle.sh   # builds .build/mg-oracle/mg_build_oracle
python3 -B -m unittest discover -s tests/s1 -p test_metal_graph_csr.py -v
```

Without the oracle that suite is skipped as unavailable. See the
[construction contract](docs/s1/construction.md).
`include/ma_arrow.h` adds columns, exact schemas, chunk collections and Arrow C
arrays/streams. Foreign Arrow imports snapshot under AUTO/ALWAYS; NEVER succeeds
only when no copying is needed, such as a qualifying re-import of this context's
own exports. Exports share native storage and outlive their original handles. See the
[Arrow contract](docs/s1/arrow-columns.md) for supported layouts and memory limits.
Column and chunk take/filter keep the values schema exactly, retain dictionaries
and validate indices before allocating; see the [selection contract](docs/s1/selection.md)
for null, chunking and dictionary rules and where they differ from PyArrow. Its
native CPU routes were rewritten for speed and are measured against PyArrow in the
[selection comparison](bench/results/s1-cpu-selection/m4/comparison.md).
Tables keep each column's chunk boundaries; aligned ranges, zero-copy record batch
streams and explicit coalescing are described in the [table contract](docs/s1/tables.md).
Stable `sort_indices` on columns, chunks and multi-key tables follows PyArrow 20's
null, NaN, signed-zero and dictionary rules; raw key/value radix sorting and exact
permutation inversion serve graph-style buffers. See the [sorting contract](docs/s1/sorting.md).
Factorization groups by sorting, not hashing, with explicit first/sorted order, null
policy and PyArrow-bitwise or pandas-numeric float equivalence; dictionary
encode/decode match PyArrow 20. See the [factorization contract](docs/s1/factorization.md).

## Direct Parquet reads

The 0.1.3 wheel includes a native reader that decodes projected columns into
Metal Arrow's own buffers. It loads automatically with PyArrow 27. To request
that version when installing, use `python -m pip install 'metal-arrow[native-parquet]'`.
Other supported PyArrow versions use the Python fallback. Check which reader
is available with `metal_arrow.parquet.native_available()`.

The reader uses the Arrow C++ and Parquet libraries in your PyArrow installation.
Its own page readers take uncompressed, Snappy and Zstd pages of version 1
and 2 with plain or dictionary-encoded values, any number of them in a
column chunk. That covers the files that DuckDB, Polars and PyArrow write by
default. The CPU cores share the work on large row groups, which hold up to
a million rows in PyArrow's files. Column chunks with another layout go
through libparquet.
In large unfiltered projections on Metal, plain Zstd pages of numbers go
straight into their destination buffers. Metal and the CPU share these pages,
each with a decoder written for them. A bundled copy of Zstandard 1.5.7
([third_party/zstd](third_party/zstd/README.md)) reads what these decoders
leave.
Set `MA_PARQUET_LIBZSTD=1` to route public Parquet reads through libparquet.
Do this for files that may be damaged. The GPU decoders are written to refuse
damaged pages, but this has only been tested on the CPU.
To build against a different PyArrow version on Apple Silicon, use the same
Python that runs your queries.

```sh
cmake -S . -B .build/s1 -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMA_ENABLE_METAL=ON \
  -DMA_ENABLE_PARQUET=ON -DPython_EXECUTABLE="$(command -v python3)"
cmake --build .build/s1 --target ma_parquet -j 6
PYTHONPATH=python python3 -m unittest discover -s tests/s1 -p test_parquet_scan.py
```

```python
import metal_arrow as ma
from metal_arrow import parquet as mp

items = ma.read_parquet(
    "lineitem.parquet",
    ["l_orderkey", "l_extendedprice", "l_shipmode"],
    transforms={
        "l_extendedprice": mp.unscaled(scale=2),
        "l_shipmode": mp.is_in(["AIR", "AIR REG"]),
    },
)
air_shipments = items.filter(ma.col("l_shipmode"))
```

Transforms replace the selected column in place in the output schema.
For example, `unscaled(2)` returns 1234 for a price of 12.34. `whole(2)`
returns 12 for 12.00 and rejects fractional values. When a filter or `isin`
uses a `whole` column, every input value must be exact. For output-only
columns, only the retained rows must be exact. Both transforms check the scale
and accept decimal precision up to 18. `date_days()` returns signed days
since 1970-01-01, and `year()` returns the int32 calendar year, computed
once per dictionary entry when the dates are dictionary-encoded.
String operations include `equal`, `is_in`, `starts_with`,
`ends_with`, `contains`, `contains_in_order` and `index_in`. The last
returns the first zero-based label index or null for a miss.
`index_in(labels, prefix=2)` looks up only the first two code points,
like SQL's `substring(text, 1, 2)`.

The direct path reads one local file with flat, non-null data. It supports
signed int32, int64, date32, transformed decimals that are stored as INT64 or
in up to eight bytes, and transformed UTF-8 strings with up to 64 labels. It
decodes row groups in parallel and reuses predicate results for repeated
dictionary values. Other projections use PyArrow. `mp.native_available()`
checks for a compatible reader. Pass `engine="native"` to require a direct scan or
`engine="pyarrow"` to use the reference path. Rebuild the reader after
changing Arrow C++ versions.

Pass `filter` to keep only matching rows, and `isin` to keep rows whose
integer column holds one of a set of keys, for example the keys a later
join keeps. Filter-only columns may be left out of `columns`.

```python
small_parts = ma.read_parquet("part.parquet", ["p_partkey"], filter=ma.col("p_size") < 5)
items = ma.read_parquet(
    "lineitem.parquet", ["l_orderkey", "l_extendedprice"],
    transforms={"l_extendedprice": mp.unscaled(scale=2), "l_shipdate": mp.date_days()},
    filter=(ma.col("l_shipdate") >= 9131) & (ma.col("l_shipdate") < 9496),
    isin={"l_partkey": small_parts.column("p_partkey")},
)
```

The native reader evaluates an AND of comparisons with integer literals or
other columns, Boolean string transforms and their negation, `is_valid` on
label codes and key sets during the scan. For each row group it decodes the
filter columns first, skips the rest of a group without matches, and gathers
only matching rows of the other columns, directly from plain pages. Other
conditions apply after the scan. Every needed page is still decompressed,
so the gain comes from writing less and from smaller inputs to later steps.
Use it for selective filters: when most rows pass, the extra copy of each
group's rows makes a filtered scan slower than reading everything.

`ma.dataset(path)` also uses direct reads for eligible integer and date
projections on local files. Queries with a pushed-down filter, an explicit
input schema, or partitioned inputs retain the PyArrow dataset scanner.

## Lazy joins and top-K queries

Use `ma.dataset` to keep a query lazy until `collect()` or `to_arrow()`.
For example, with orders in Parquet and a customer dimension in an Arrow table,
this query returns the order IDs and regions of the ten largest orders.

```python
import metal_arrow as ma

query = (
    ma.dataset("orders.parquet", execution="auto")
    .join(customers, on="customer_id", how="inner")
    .sort_by("amount", ascending=False)
    .select("order_id", "region")
    .head(10)
)
print(query.projected_columns)
result = query.to_arrow()
```

The planner borrows two ideas from Quixote's
[column pruning](https://github.com/kenn-io/quixote/pull/136) and
[top-K planning](https://github.com/kenn-io/quixote/pull/128).
No Quixote installation is needed.

* The left scan skips unused columns across inner, left, semi and anti joins.
  It keeps keys, filter and sort inputs, and columns that affect join suffixes.
  If the planner cannot resolve the names safely, it reads the full schema.
  `projected_columns` reports the requested scan columns or `None` for all.
* A stable sort followed by `head(n)` or `slice(offset, length)` can gather
  just the first `n` or `offset + length` rows, even through a column selection
  or rename. Ties keep input order, and nulls and NaNs retain their sort
  positions. Small single-key CPU queries can also avoid a full sort.
  Metal still sorts the indices, then gathers only the requested prefix.

To measure both changes locally, run
`PYTHONPATH=python python3 bench/s1/dataset_planner.py --execution gpu`
or use `--execution cpu`. The [benchmark](bench/s1/dataset_planner.py)
compares warm runs against explicitly materializing the full sorted table
or scanning all Parquet columns. It checks each result against PyArrow.

The [TPC-H comparison on M4 Max](bench/results/tpch-parquet-m4-max-2026-12-16/README.md)
covers all 22 queries at SF1 and SF10 with Metal Arrow, Quixote, DuckDB
and Polars. It compares the new reader with the parallel PyArrow baseline
and includes Parquet reads, input conversion and Arrow output.
The [follow-up benchmark](bench/results/tpch-fused-m4-max-2026-12-16/README.md)
measures the effect of combining Q1's price calculations and totals in
one Metal kernel, retaining Q16's Parquet dictionaries and summing Q18's
orders in key order. Both Metal Arrow configurations use the same reader.
The [SF10 rerun on a quiet Mac](bench/results/tpch-idle-sf10-m4-max-2026-12-16/README.md)
compares Metal Arrow with Quixote's hand-written plans and SQL across
six runs with measured background CPU use.
The [Q6 and Q13 results](bench/results/tpch-q6-q13-sf10-m4-max-2026-12-16/README.md)
repeat this comparison after speeding up numeric dictionary decoding,
ordered substring matching and both query plans.
The [fused SF10 comparison](bench/results/tpch-neon-sf10-m4-max-2026-12-22/README.md)
measures the 22 specialized plans against Quixote 0.5.1’s hand-written
plans. Metal Arrow won all 22 queries in four runs on the M4 Max.
The sum of pooled per-query medians was 0.852 s versus 2.519 s.
The [four-engine SF100 comparison](bench/results/tpch-fused-sf100-m4-max-2026-12-22/README.md)
uses exact Q1 totals and supports the 600 million maximum order key. All 22
queries used fused plans. The sum of medians was 13.18 s for Metal Arrow,
31.95 s for Quixote's hand-written plans, 35.43 s for Polars and 45.17 s
for DuckDB on the same M4 Max with warm Parquet files.
The [comparison after speeding up the page decoders](bench/results/tpch-fast-decoding-m4-max-2026-12-23/README.md)
repeats the runs at SF1, SF10 and SF100 with new Zstd kernels and more of the
joins and sums on the CPU cores. At SF10 the sum of pooled per-query medians
was 0.440 s versus 2.148 s for Quixote's hand-written plans and 0.826 s for
release 0.1.2 in the same session. Metal Arrow won all 22 queries in each of
four runs. On small inputs some of these plans finish on the CPU without using
the GPU. At SF10 these are Q2, Q11, Q16 and Q22. The specialized plans are
programs for just these 22 queries, and no public function runs them.
The [comparison on files of DuckDB, Polars and PyArrow](bench/results/tpch-file-layouts-m4-max-2026-12-24/README.md)
runs the same plans on Parquet files as these programs write them by default.
Metal Arrow won all 22 queries on each kind of file at SF1 and SF10. At SF10
the sums of pooled per-query medians were 0.716 s versus 3.003 s on DuckDB's
files, 1.053 s versus 2.974 s on those of Polars and 0.951 s versus 6.743 s on
those of PyArrow. The pages have the details.

The [0.1.3 wheel checks](bench/results/tpch-parquet-wheel-m4-max-2026-12-24/README.md)
compare public `read_parquet` calls with the 0.1.2 PyPI wheel. They also verify
the installed reader on all 22 queries at SF1, SF10 and SF100.

## Pandas GPU examples

Three [runnable pandas examples](examples/README.md) demonstrate explicit GPU
take, nullable-mask filtering and stable multi-key sorting, with exact pandas
comparisons, dispatch assertions and separate resident/full-round-trip timings:

```sh
python3 -B -m examples.pandas_gpu --rows 1000000 --repeat 5 --backend arrow
python3 -B -m unittest discover -s tests/s1 -p test_pandas_gpu_examples.py -v
```

These use the C ABI v1 from this checkout (`AUTO` uses calibrated CPU/GPU routing).

### Explicit relational operations

`ABI v1` exposes four orthogonal relational operator families in `ma_arrow.h`
and `metal_arrow`: `ma.project` (`ma_table_project`), `ma.top_k`
(`ma_table_top_k`), `ma.group_aggregate` (`ma_table_group_aggregate`) and
`ma.join` (`ma_table_join_indexers`, `ma_table_join`, `ma_table_join_writable`).
Convenience wrappers (`left_join_unique`, `join_unique`, `group_sum`,
`group_top_two`, `group_corr_squared`, `group_max_minus_min`) lower onto those
four C ABI families.

Given Arrow tables `fact` and `dim`, the three calls below run the integer
filter, left join and grouped sum from the frozen pandas P2 workload. Each
also accepts an Arrow table stream producer.

```python
import metal_arrow as ma

selected = ma.filter_where(fact, "amount", ">", 0, execution="gpu")
enriched = ma.left_join_unique(selected, dim, on="customer_id", execution="gpu")
totals = ma.group_sum(enriched, "region_id", "amount", overflow="wrap", execution="gpu")
```

The filter drops rows with a null predicate and preserves input order. The
join checks every right-side int64 key, including null, on each call. A null
matches a single null. An unmatched key yields null right-side payloads.
Repeated right keys raise `NativeError` with status `MA_ENOTSUP`. Payload
names must be distinct and right-side payloads must support native take.

For pandas frames with an int32, int64 or string key, use `join_unique`
to return the complete inner or left join. String categoricals may use
different dictionaries on each side.

```python
joined = ma.join_unique(left, right, on="id2", how="inner",
                        suffixes=("_x", "_y"), execution="gpu", output="pandas")
```

The right key must be unique, including at most one null. Null keys match,
and left joins fill unmatched right payloads with missing values. Results
follow left row order, retain the left key once and suffix overlapping
payload names. Categories keep their source dictionaries. Each call takes
fresh snapshots of both keys. Eligible pandas inner joins also snapshot
fixed-width payloads, compact matches on the GPU and fuse lookup with gathering
all output columns. Large right-side payloads may be packed into aligned records
to reduce random memory reads; if that optional buffer cannot fit, the join
keeps its direct column gather. With current native libraries, completed outputs
transfer through independent column owners directly into writable pandas storage,
without an Arrow export or sequential copy. Retained pandas/NumPy views keep each
native allocation alive and counted against the context memory limit. Older native
libraries retain the copied-output path. Categorical code validation is preserved.
Other joins use pandas or Arrow payload gathering; a pandas left join can share
left blocks through copy-on-write. Arrow tables and streams are also accepted,
and `output="arrow"` is the default.

The single-key grouped sum takes one int64 key and one int64 value. It drops null keys,
emits groups in first-observed order and sums valid values, yielding zero
for an observed group whose values are all null. Its default `overflow="checked"`
raises on a final sum outside int64. The example requests pandas-compatible
wraparound. Each operation returns a PyArrow table by default and supports forced CPU
execution with `execution="cpu"`.

For a pandas frame with two categorical columns and an int32 measure, or an
equivalent Arrow table, pass both key names to the explicit operation:

```python
totals = ma.group_sum(frame, ["id1", "id2"], "v1", execution="gpu")
```

For up to 65,536 possible pairs (including unused categories), the kernel
reads signed int8, int16 or int32 dictionary indices and updates a bounded
table in one dispatch. Larger domains use the existing int64 grouped sum
with packed keys. The result carries the category labels, in order of first
observation, and exact int64 sums. Rows with either key missing are dropped.
Missing values contribute zero. The GPU supports fewer than 2³² input rows.
Use distinct, non-null category labels and a common ordering across chunks of
an ordered categorical. Calling this API on a foreign frame includes the cost
of importing its inputs. Ordinary pandas `groupby` uses its existing routing.

Use `group_top_two` for the two largest float64 values within each nonnegative
int32 group code, as in H2O Q8:

```python
winners = ma.group_top_two(frame, "id6", "v3", execution="gpu")
```

The result is an Arrow table with those two columns. Groups appear in ascending
code order, and values descend within each group. Equal maxima can occupy both
places, with earlier rows winning ties. A group with one eligible row returns
that row. Null keys, null values, and NaNs drop out. Infinities participate and
signed zeros retain their original bits. If the exclusive upper bound on codes
is known, pass it as `cardinality` to skip a scan for the maximum. The bound
can be up to 1,048,576 and the input must contain fewer than 2³² rows.

For pandas input and output, request a DataFrame from either operation:

```python
totals = ma.group_sum(frame, ["id1", "id2"], "v1", execution="gpu", output="pandas")
winners = ma.group_top_two(frame, "id6", "v3", execution="gpu", output="pandas")
```

For two string categoricals and a NumPy int32 measure, the sum reads the
original narrow categorical codes and builds its output from the observed pairs.
For a NumPy int32 key and float64 values, top-two reads those two columns
directly and lets the selection kernel skip NaNs. Both operations take fresh
input snapshots on every call. These input paths also apply to the default
Arrow output. The [Q2 and Q8 import benchmark](bench/results/h2o-q2-q8-pandas-m1-ultra-2026-11-06/README.md)
compares the pandas conversion paths before and after this change.

For one categorical key and an int32 measure, `group_sum` also accepts a
single column name. Use `group_aggregate` to share grouping work across
sums, means, row counts, medians and sample standard deviations.

```python
totals = ma.group_sum(frame, "id1", "v1", execution="gpu", output="pandas")
summary = ma.group_aggregate(frame, "id3", {"v1": ("v1", "sum"), "v3": ("v3", "mean")},
                             execution="gpu", output="pandas")
q6 = ma.group_aggregate(frame, ["id4", "id5"],
                        {"v3_median": ("v3", "median"), "v3_std": ("v3", "std")},
                        execution="gpu", output="pandas")
```

For multiple keys, pass their names as a list. Each call snapshots the selected
pandas columns and returns observed groups in order of first appearance.
Rows with missing keys are dropped. Sums and means skip missing measures
independently, while `size` counts every row in the group. Integer sums widen
to int64. For a small categorical domain, a Metal threadgroup now sums a tile
of rows before merging each observed key. When a dense int32 key groups two
int32 measures and a float64 measure, Metal computes both integer sums, group
sizes, and first-row positions together. The CPU adds each group’s float64
values using the same 64-position blocks and pairwise tree as the segmented
reducer. The [paired fusion benchmark](bench/results/h2o-fused-q1-q4-q5-m1-ultra-2026-11-06/README.md)
compares Q1, Q4 and Q5 with the previous kernels. The
[H2O benchmark results](#h2o-group-by-benchmarks-on-m1-ultra)
compare these pandas operations with DuckDB and PyArrow.

For two dense nonnegative int32 keys, Metal packs each pair and moves its
measure through a stable GPU radix sort. The native CPU reducer then reads
contiguous values for each group. Other key layouts can supply a sorted
array of row positions to the same reducer. It works on groups in parallel
and computes both statistics from the same observations. The median averages
the two middle values for even counts. Both operations skip nulls and NaNs
and return float64. A group with
no observations has a null median, and `std` requires at least two
observations because it uses the sample denominator (`n - 1`).

Use `group_corr_squared` for H2O Q9. It returns one float64 squared Pearson
correlation per observed key pair, in order of first appearance.

```python
q9 = ma.group_corr_squared(frame, ["id2", "id4"], "v1", "v2",
                           result_name="r2", execution="gpu", output="pandas")
```

Rows with a missing key drop out. A row contributes only when both measures
are present and neither is NaN. Fewer than two complete pairs or either
finite measure being constant yields a null result. With at least two
complete pairs, an infinity in either measure yields NaN. For Q9's
categorical and integer keys and two int32 measures, one Metal dispatch
accumulates the group counts, sums, squares and cross-products. The CPU
centers these exact integer totals before computing the float64 result.

For H2O Q7, compute the maximum of one int32 column minus the minimum of
another in a single pass over the rows:

```python
ranges = ma.group_max_minus_min(frame, "id3", "v1", "v2",
                                result_name="range_v1_v2", execution="gpu")
```

The result has one row per observed non-null key. Each aggregate skips
nulls independently; if a group has no value on either side, its difference
is null. Subtraction uses int64 and is exact over the full int32 input range.
The operation accepts pandas categoricals, Arrow dictionary or string keys,
and nonnegative int32 codes, with the same group and row limits as above.
Plain strings are dictionary-encoded on each call. Results follow code order
and retain their labels. Use the explicit function on a pandas frame and
call `ranges.to_pandas()` for a pandas result.

For a pandas DataFrame with a categorical key and NumPy int32 measures,
request pandas output directly to avoid converting category labels to Arrow
and back:

```python
ranges = ma.group_max_minus_min(frame, "id3", "v1", "v2",
                                result_name="range_v1_v2",
                                execution="gpu", output="pandas")
```

The adapter reads the categorical codes and the requested measure columns
directly. It takes fresh native snapshots on every call, so subsequent calls
see edits to the frame. The default `output="arrow"` retains the Arrow-table
return type and also benefits from the direct input path.
The [M1 Ultra Q7 measurements](bench/results/h2o-q7-import-m1-ultra-2026-11-06/README.md)
include pandas input conversion and result construction for Metal, DuckDB and PyArrow.

The M4 Max benchmarks include conversion from ordinary pandas frames through
the final pandas Series. The [paired speedup measurements](bench/results/pandas-dropin/r2-speedup-m4-max-2026-11-06/README.md)
compare the chunk-aware filter and direct join gather with the
[original R2 implementation](bench/results/pandas-dropin/r2-m4-max-2026-11-06/README.md).

## Polars selection (proof of concept)

Install the optional dependency with `pip install '.[polars]'`. The explicit
adapter supports eager Polars Series and DataFrames whose columns are 8–64 bit
integers or 32/64 bit floats:

```python
import polars as pl
from metal_arrow import polars as mapl

frame = pl.DataFrame({"a": [1, 2, None, 4], "b": [1.5, 2.5, 3.5, 4.5]})
taken = mapl.take(frame, [3, None, -4])
filtered = mapl.filter(frame, frame["a"] > 1)
filtered_on_gpu = mapl.filter_where(frame, "a", ">", 1, execution="gpu")
rows_kept = mapl.filter_count(frame, frame["a"] > 1, execution="gpu")
rows_from_predicate = mapl.count_where(frame, "a", ">", 1, execution="gpu")  # 2
```

`take` accepts integer positions, including negative and null positions;
`filter` accepts Boolean masks and drops null mask entries. A length-one mask
broadcasts through Polars. Results retain the Polars container type, names and
dtypes. These eager selection helpers take materialized inputs. For lazy
queries, see the [Polars engine guide](docs/polars-engine.md).

The November 8 M4 Max study of batched semi/anti membership recorded a
prototype that missed its 1M unique-key latency targets.
[Historical report and raw measurements](bench/results/polars-relational/m4-max-2026-11-08-membership-batch.md)

`filter_where` compares a named integer column with an in-range integer
scalar using `==`, `!=`, `<`, `<=`, `>` or `>=`. For a Series, pass its
name or `None`. A null predicate drops the row. Metal evaluates the comparison
while packing the selection bits, saving the Polars mask allocation and import.
Float payload columns are supported alongside an integer predicate.

`filter_count` returns a Python integer equivalent to the height of a filtered
DataFrame or the length of a filtered Series. It reads the input height and
snapshots only the Boolean mask, so any eager Polars payload dtype is supported.
True entries count, and false or null entries contribute zero. A length-one
mask broadcasts over the input.

`count_where` counts matches directly from an integer key and returns a Python
integer. It accepts the same comparisons as `filter_where`. Only the key is
snapshotted, so the other columns can have any dtype. Metal skips null keys
and reduces the matches in one dispatch. Empty input returns zero.

For several counts on the same data, prepare the key once. Each call reads
the snapshot taken at preparation, even if the original column's backing
memory changes. Leaving the `with` block releases the snapshot.

```python
with mapl.prepare_count_where(frame, "a", execution="gpu") as key:
    above_one = key.count_where(">", 1)   # 2
    below_four = key.count_where("<", 4)  # 2
```

For ordinary Polars inputs, GPU preparation can copy integer value buffers
of at least 8 MiB in parallel into the owned snapshot. The copy finishes
before the importer releases the source. [Snapshot preparation contract](docs/s1/arrow-columns.md)

If a frame already shares its integer key with immutable Python `bytes`,
Metal can import the key directly. One example is an uncompressed Arrow IPC
file already in memory.

```python
import pyarrow as pa

table = pa.ipc.open_file(pa.BufferReader(ipc_bytes)).read_all()
frame = pl.from_arrow(table, rechunk=False)
with mapl.prepare_count_where(frame, "amount", execution="gpu",
                              import_mode="auto", immutable_owner=ipc_bytes) as key:
    positive = key.count_where(">", 0)
    copied, shared = key.copied_bytes, key.zero_copy_bytes
```

`auto` checks the actual addresses of the values and validity bitmap and
snapshots any ineligible chunk. Use `import_mode="zero_copy"` to require
direct import. Each page span Metal wraps must fit in the supplied owner and
a readable VM region. Sliced bitmaps must already start on a byte boundary
and have zero unused tail bits. The default mode is `snapshot`. Holding a
prepared key can keep the entire IPC bytes object alive until close. The
counters above report logical key bytes.

By default the adapter requests Metal when available and CPU otherwise;
`execution="cpu"`, `"gpu"`, or `"auto"` explicitly selects a native route
(`"auto"` currently selects CPU). A requested GPU route does not silently fall
back. One-shot operations snapshot the foreign buffers they read because
Polars can share mutable NumPy memory. Polars handles scalar mask broadcasts
for materializing filters.

### Host routes: `cum_sum`, `rank` and faster `where`

With `execution="cpu"` or `"auto"`, `count_where`, `filter_where` and a
`project` of `if_else(column <cmp> integer, column, column)` compute straight
from the Polars buffers instead of snapshotting them first
([ADR 0022](docs/adr/0022-fused-ingestion-host-routes.md)). They apply when
every column involved is a single chunk of a fixed-width type without nulls.
The count also supports multiple chunks, and the count and filter take a
nullable key. Other inputs and explicit GPU requests use the snapshot route.

```python
import metal_arrow as ma
import polars as pl
from metal_arrow import polars as mapl

frame = pl.DataFrame({"a": [1, 2, 4, 2], "b": [10, 20, 40, 20], "c": [0, 0, 0, 0]})
rows = mapl.count_where(frame, "a", ">", 1, execution="auto")
kept = mapl.filter_where(frame, "a", ">", 1, execution="auto")
picked = mapl.project(frame, out=ma.if_else(ma.col("a") > 1, ma.col("b"), ma.col("c")), execution="auto")
running = mapl.cum_sum(frame["a"])          # Int32, Int64, UInt32 or UInt64 without nulls
ranks = mapl.rank(frame["a"], "dense")      # average, min, max, dense or ordinal
```

`cum_sum` returns the running sums of a 32- or 64-bit integer Series in its
own dtype, wrapping on overflow as Polars does. `rank` returns what
`Series.rank` returns for an integer Series without nulls, ascending. It counts
keys that span at most 65,536 values and sorts other keys in buckets that fit
a core's cache, both on the CPU. The default rank can use the GPU for
unevenly distributed keys, and `execution="gpu"` requests the GPU sort
directly. Both functions are also `s.ma` methods.

On the M4 Max at 16,777,216 rows, back to back, with the route each one
replaces:

| Call | Before | Host route | Polars |
|---|---:|---:|---:|
| `cum_sum` of a UInt64 column | 5.72 ms | 1.60 ms | 46.6 ms |
| `count_where`, half the rows matching | 1.95 ms | 0.62 ms | 1.61 ms |
| `filter_where`, one Int64 column | 3.88 ms | 1.51 ms | 7.58 ms |
| `filter_where`, four Int64 columns | 8.20 ms | 4.10 ms | 8.92 ms |
| `if_else` select | 8.04 ms | 2.07 ms | 11.1 ms |
| `rank("average")`, distinct 64-bit keys | 50.5 ms | 11.1 ms | 241 ms |
| `rank("average")`, 1,000 distinct values | 24.1 ms | 4.64 ms | 243 ms |

Rank had no native route before; its earlier figure composes one from the raw
GPU primitives. Of the 55 cases measured, 50 run at least twice as fast back to
back and 51 after main-thread work. Back to back the others are the filters at
this size that keep half or nearly all of the rows (1.4 to 1.9 times, at the
machine's memory bandwidth) and the ordinal rank of 1,048,576 distinct keys
(1.8 times). At roughly 1 million rows after main-thread work, Polars was
faster for `count_where` and the one-column filter in this run.
[Every size, method and the idle-GPU regime](bench/results/polars-poc/m4-max-2026-11-24-host-routes.md)

```sh
PYTHONPATH=python python3 -B -m unittest discover -s tests/polars -v
PYTHONPATH=python python3 -B -m bench.polars_poc.selection --rows 1M,4M,16M --repeat 7
PYTHONPATH=python python3 -B -m bench.polars_poc.predicate --rows 16M --density 0.5 --repeat 15
PYTHONPATH=python python3 -B -m bench.polars_poc.filter_count --rows 1M,4M,16M --repeat 15
PYTHONPATH=python python3 -B -m bench.polars_poc.count_where --rows 1M,4M,16M --density 0.5 --repeat 15
PYTHONPATH=python python3 -B -m bench.polars_poc.prepared_count_where --rows 1M,4M,16M --predicates 1,2,3,4,5,6,7,8,10,12,16,24,32,48,64 --repeat 15
PYTHONPATH=python python3 -B -m bench.polars_poc.zero_copy_count_where --rows 1M,4M,16M --repeat 15
PYTHONPATH=python python3 -B -m bench.polars_poc.host_routes --family cum_sum,where,rank
```

For separate scalar calls on the same 16.8M-row key, the initial snapshot took about
2 ms. Prepared Metal overtook successive Polars Series sums at two predicates
in both runs. At 4.2M rows the first win varied between three and five. At
1.05M rows successive Polars sums were faster across the tested sizes.
A single Polars query evaluating all predicates together was faster at every
tested size through 256 predicates.
[Prepared-key sweep](bench/results/polars-poc/m4-max-2026-11-06-prepared-count-where.md),
[confirmation run](bench/results/polars-poc/m4-max-2026-11-06-prepared-count-where-confirmation.md)
and [larger batches](bench/results/polars-poc/m4-max-2026-11-06-prepared-count-where-large-batches.md).

In the November 6 fused-count experiments on the M4 Max, fresh zero-copy
import, counting and release beat a single Polars query at two through eight
predicates on 16.8M rows in all eight processes that reused IPC addresses.
At eight predicates the pooled medians were 1.831 ms for Metal and 2.366 ms
for Polars. With disjoint IPC pages, they were 3.414 and 4.434 ms. At 1.05M
rows, results varied across the two sweeps. [First sweep](bench/results/polars-poc/m4-max-2026-11-06-first-read.md),
[repeat](bench/results/polars-poc/m4-max-2026-11-06-first-read-repeat.md),
[disjoint-page control](bench/results/polars-poc/m4-max-2026-11-06-fresh-read-distinct.md),
and [ordinary-frame snapshot sweep](bench/results/polars-poc/m4-max-2026-11-06-owned-snapshot.md).

The [direct predicate count benchmark](bench/results/polars-poc/m4-max-2026-11-06-count-where.md)
starts from the integer key on each call. At 16.8M rows on the M4 Max,
Metal took 3.517 ms to count matches directly and 11.762 ms to materialize the
filtered frame and read its height. Native Polars took 1.876 ms for
`(frame["i64"] >= 0).sum()`. Building the mask in Polars and counting it on
Metal took 2.364 ms.

The [row-count benchmark](bench/results/polars-poc/m4-max-2026-11-06-filter-count.md)
compares scalar counts with materializing a four-column filtered frame. At
16.8M rows Metal took 0.550 ms for the scalar and 10.260 ms for filter plus
height. Native Polars `mask.sum()` took 0.327 ms and the adapter CPU count
took 0.161 ms on that prebuilt mask.

The recorded M4 Max workloads show gains from faster imports, packed selection
and a direct-scatter filter prototype. The [interleaved benchmark](bench/results/polars-poc/m4-max-2026-11-05-scatter-four-interleaved.md)
and [sequential comparison](bench/results/polars-poc/m4-max-2026-11-05-scatter-four-comparison.md)
include the input shapes, timings, limitations and reproducibility details.
The [integer predicate benchmark](bench/results/polars-poc/m4-max-2026-11-06-predicate.md)
includes the comparison itself. At 16.8M rows, fusion reduced the Series
median from 5.80 to 5.06 ms and the four-column frame from 12.54 to 11.52 ms
versus building the predicate mask in Polars and passing it to Metal.

## Pandas integration

Metal Arrow supports **pandas 2.2+ and pandas 3.x** through two complementary
layers:

1. **Explicit resident relational pipelines** (`ma.from_pandas(df)` and the
   public `df.ma` / `s.ma` `pandas.api.extensions` accessors), keeping all
   intermediate tables and columns in shared Metal/CPU memory until terminal
   materialization.
2. **Accelerator mode for unchanged pandas code**. In Python, run both lines.

   ```python
   import metal_arrow.pandas as mp
   mp.install()
   ```

   You can also use `%load_ext metal_arrow.pandas` in IPython or
   `python -m metal_arrow.pandas script.py` from the command line.
   On pandas' default NumPy-backed columns it sorts on the GPU, gathers rows
   on several threads, matches merge keys through the native lookup and finds
   the groups of a group-by without hashing. The gather, merge and group-key
   hooks reach into private pandas internals. `pd.ArrowDtype` columns sort and
   select through metal-arrow as well.
   `metal_arrow.pandas.enable()` is the narrower mode: five
   signature-verified entry points and no patch of private relational or
   `BlockManager` internals, as long as `install()` has not run in the process
   or `uninstall()` has run since
   ([ADR 0010](docs/adr/0010-pandas-zero-hack-rescope.md),
   [ADR 0011](docs/adr/0011-pandas-accelerator-mode.md),
   [ADR 0012](docs/adr/0012-accelerator-mode-private-hooks.md)).

### Explicit zero-copy relational pipelines (`ma.from_pandas` & `df.ma` / `s.ma`)

Import any pandas `DataFrame` or `Series` into a Metal-resident `ma.Table` or
`ma.Column` via `ma.from_pandas(df, preserve_index=...)`, or chain operations
directly from pandas via `import metal_arrow.pandas` and the `df.ma` / `s.ma`
extension accessors:

```python
import metal_arrow as ma
import metal_arrow.pandas  # registers df.ma and s.ma via pandas.api.extensions

result = (
    orders.ma.filter(ma.col("amount") > 0)
    .with_columns(net_amount=ma.col("amount") * ma.lit(0.9))
    .join(customers, on="customer_id", how="left")
    .groupby("region_id")
    .agg(total_net=("net_amount", "sum"), order_count=("*", "count_all"))
    .sort_by("total_net", ascending=False)
    .top_k(10, order_by=[("total_net", "desc")])
    .to_pandas()
)
```

Equivalent pipelines can start with `ma.from_pandas(orders)` and pass explicit
`execution="gpu"`, `"cpu"` or `"auto"` per step:

- Intermediate steps return immutable `ma.Table` / `ma.Column` handles without
  materializing intermediate pandas `DataFrame`s.
- `preserve_index=False` (default) drops index levels cleanly; `preserve_index=True`
  materializes `Index` and `MultiIndex` levels as columns; `preserve_index=None`
  drops unnamed `RangeIndex` while keeping named or non-range indices.
- `.to_pandas()` materializes native pandas dtypes (`Categorical` with nulls and
  unused categories preserved, NumPy numeric/temporal dtypes, and version-native
  strings across pandas 2.x and 3.x).
- `.to_pandas(arrow_dtypes=True)` exports `pd.ArrowDtype` columns backed by
  registered native buffers (`_residency`), so subsequent `ma.from_pandas(df_arrow)`
  imports and `metal_arrow.pandas.enable()` operations reuse resident Metal
  storage zero-copy without re-copying or re-validating payload bytes.

### Accelerator mode for unchanged pandas code

Accelerator mode runs existing pandas code and sends the operations it
supports to metal-arrow. Switch it on in any of three ways, across pandas 2.2+
and pandas 3.x:

```python
%load_ext metal_arrow.pandas          # in a notebook, before the pandas work
```

```sh
python -m metal_arrow.pandas --report script.py   # also: -m module, -c "code", - (stdin)
```

The runner gives the program the `sys.argv`, `sys.path`, `__file__` and
`sys.modules["__main__"]` that `python` itself would, so paths next to the
script, pickling and `multiprocessing` behave as they do without it.

```python
import metal_arrow.pandas as mp

mp.install()
# unchanged pandas code: df.sort_values([...]), df[mask], df.iloc[pos], ...
```

What it accelerates today:

- **Sorting on default frames.** `sort_values`, `sort_index` and `argsort` on
  NumPy-backed integer, float, Boolean, `datetime64` and `timedelta64` columns,
  on masked integer arrays and on categoricals, with one key or several.
- **Selecting and reordering rows of default frames.** The gather behind
  `iloc`, `take`, Boolean filters, reindexing and the reordering after a sort
  runs on several threads for fixed-width NumPy-backed columns. Each thread
  runs pandas' own kernel on a tile of the block of at least 131,072 values,
  so a wide and short frame splits into a few tiles and is not slower than
  pandas.
- **Merges on default frames.** `merge` with `how="inner"` or `"left"` on one
  integer or datetime column whose values on the right are unique, the usual
  join of a fact table with a lookup table, and `join(..., how="inner")` on
  the right frame's index. The native GPU lookup matches the keys and the
  threaded gather builds the columns.
- **Group keys on default frames.** `groupby` on an integer key whose values
  span at most twice the row count, such as ids and small codes. The groups
  are found by counting in several threads instead of hashing. `pivot_table`,
  `crosstab` and `astype("category")` use the same step.
- **Selection and sorting on `pd.ArrowDtype` columns**: `take`, Boolean-mask
  `filter`, `argsort` and multi-key sorts.

On the M4 Max at 16,777,216 rows and five columns:

| Operation | pandas | Accelerator mode | Speedup |
| --- | ---: | ---: | ---: |
| `sort_values`, one int key | 1.95 s | 97 ms | 20.0× |
| `sort_values`, two keys | 8.74 s | 129 ms | 67.9× |
| `df.iloc[positions]` | 551 ms | 59 ms | 9.4× |
| `merge(customers, how="left")` | 630 ms | 45 ms | 14.1× |
| `merge(customers)` | 409 ms | 74 ms | 5.5× |
| `groupby(customer_id).size()` | 434 ms | 49 ms | 8.9× |
| `groupby(customer_id)`: sum, mean | 794 ms | 405 ms | 2.0× |
| `groupby([store, customer_id]).sum()` | 3.19 s | 2.78 s | 1.1× |

A group-by gains what its key step cost. The aggregation is pandas' own, and
with two keys pandas still combines them itself.
[Default-frame results](bench/results/pandas-accelerator/README.md)

Everything else runs on pandas exactly as before. That includes the
aggregation of a group-by, the combining of several group keys, group keys in
first-seen order (`sort=False`), merges on several keys or on text and float
keys, outer and right joins, and joins whose right-hand keys repeat. It also
includes left joins on the right frame's index, which is what
`DataFrame.join` does by default (`df.join(lookup, on="key")`), and joins of
two indexes: pandas matches those rows without the step accelerator mode
hooks.

`mp.enable()` is the narrower mode. It installs the sorts and the
`pd.ArrowDtype` operations but not the gather, merge and group-key hooks. Those
reach into private pandas internals and are installed only on the pandas
versions they were tested with, today the 3.0 series
([ADR 0012](docs/adr/0012-accelerator-mode-private-hooks.md)). `enable()` does
not remove hooks that `install()` put in place earlier in the process: call
`mp.uninstall()` first.

`mp.disabled()` runs a block on stock pandas. It covers the thread, or asyncio
task, that opens it, while other threads keep routing. After `mp.uninstall()`
a hooked function that code bound to a name earlier (`from pandas import
factorize`) runs pandas' original. During interpreter shutdown, in `atexit`
handlers and in threads still running after the main thread ended, the
thread pool takes no more work, and the gather, merge and group-key hooks hand
their calls to pandas. A merge does the same when the native library cannot
load.

Rows with equal sort keys keep their original order for every `kind`. pandas
promises that only for `mergesort` and `stable`; under its default `quicksort`
the order of equal keys is unspecified, so results can differ there from stock
pandas in the order of tied rows. pandas also sorts that way inside some
operations: a group-by `value_counts` can list equal counts within a group in
a different order.

`mp.report()`, `--report` or `%metal_arrow.pandas.report` shows which calls ran
where:

```text
metal_arrow.pandas accelerator mode is on: 14 of 22 calls it can route ran on metal-arrow
operation                  metal-arrow  seconds  pandas  seconds  why pandas ran it
sort, one key                        1    0.016       1    0.000  1 x below threshold
sort, several keys                   1    0.025       0    0.000
gather rows                         10    0.024       0    0.000
merge key matching                   1    0.030       0    0.000
group keys                           1    0.004       0    0.000
sort, one key (Arrow)                0    0.000       1    0.093  1 x below threshold
take by position (Arrow)             0    0.000       6    0.242  3 x type large_string, 3 x below threshold
```

That is a script that merges 4,000,000 orders with a customer table, groups
them by customer and by customer name, and sorts them twice. The last two
lines are the customers' names: text is sorted and gathered by PyArrow, not
by metal-arrow. The report covers only the calls accelerator mode can route, not
the rest of the program, and it counts the calls pandas makes internally as
well as the ones the program asks for.

`enable()` puts signature-guarded wrappers on exactly five entry points:

- `ArrowExtensionArray.take`
- `ArrowExtensionArray.__getitem__` (Boolean mask only)
- `ArrowExtensionArray.argsort`
- `pandas.core.sorting.lexsort_indexer`
- `pandas.core.sorting.nargsort`

`install()` adds three more, on tested pandas versions:

- `pandas.core.array_algos.take._take_nd_ndarray` (the gather)
- `pandas.core.reshape.merge.get_join_indexers` (merge key matching)
- `pandas.core.algorithms.factorize` (group keys)

`BaseBlockManager`, `_MergeOperation`, `DataFrame._getitem_bool_array`,
`SeriesGroupBy` and `Grouping._cache` are not patched by either
([ADR 0010](docs/adr/0010-pandas-zero-hack-rescope.md)).
Each wrapper verifies the target signature before installation and checks its
runtime inputs on every call. A call runs natively only when its dtype, options
and row count are supported; otherwise pandas' original implementation runs.
Native routes support fixed-width numeric, Boolean, temporal and decimal types,
plus dictionary-encoded columns for `take` and `filter`. Multi-key sorts with
Arrow-backed NaN float keys, string keys or `Categorical` keys keep pandas' own
ordering path, as do NumPy-backed multi-key sorts whose keys all have few
distinct values, which pandas sorts quickly.

Each call imports unregistered foreign inputs afresh so writes through a NumPy or
Arrow-pool alias remain visible. Chained operations and frames exported with
`.to_pandas(arrow_dtypes=True)` reuse live registered `ChunkedArray` handles in
`_residency`; sliced or rewrapped results go through the validating importer,
which still retains eligible native buffers ([ADR 0007](docs/adr/0007-own-export-reimport.md)).
`metal_arrow.pandas.status()` reports `operations` (`argsort`, `filter`,
`lexsort` and `take` for `pd.ArrowDtype` columns, `numpy_argsort`,
`numpy_lexsort` and, in accelerator mode, `numpy_take`, `numpy_join` and
`numpy_factorize` for NumPy-backed ones),
`accelerator_hooks`, native and fallback call counts and seconds, fallback
reasons, residency hits and native context counters. Native errors delegate to pandas unless `MA_PANDAS_STRICT=1`.

The row thresholds come from `bench/pandas_dropin/sweep.py`, which stores
them per chip in `python/metal_arrow/pandas/thresholds.json`. Only the M4 Max
has been measured so far. Every other chip uses conservative defaults: for
each operation the highest threshold a measured chip needed, which today are
the M4 Max's below. The defaults before them routed the Arrow-backed
`argsort` from 32,768 rows, where it was up to 20 times slower than PyArrow's
on an M1 Ultra. `mp.status()["min_rows"]` shows the thresholds in force. The
M4 Max measurements gave the following thresholds:

| Operation | Native from |
|---|---|
| Single-key sort, NumPy-backed | 128K rows |
| Multi-key sort, NumPy-backed | 64K rows, when a key has many distinct values |
| Gather, NumPy-backed | 512K gathered elements |
| Merge key matching, NumPy-backed | 1M rows, both sides together |
| Group keys, NumPy-backed | 512K rows |
| Multi-key sort, Arrow-backed | 256K rows |
| Take, Arrow-backed | 2,097,152 requested positions, regardless of source length |
| Single-key argsort, Arrow-backed | 4M rows |
| Series Boolean-mask filter, Arrow-backed | never (PyArrow was faster at every tested size) |

The NumPy-backed thresholds were measured with the main thread busy for
200 ms before every timed call, so that the GPU and the helper threads had
gone idle. The merge and group-key thresholds come from the inputs pandas
handles fastest, sorted merge keys and a group key with 50 distinct values;
other inputs gain from fewer rows than the threshold asks for.
`MA_PANDAS_MIN_ROWS` (a whole number of rows such as `0` or `1e6`; other
values are ignored with a warning) or `mp.install(min_rows=...)` overrides the
thresholds, and `mp.install(operations=...)` selects any subset of
`{"take", "filter", "argsort", "lexsort", "numpy_argsort", "numpy_lexsort", "numpy_take", "numpy_join", "numpy_factorize"}`.

### Selection and sorting benchmarks

```sh
pip install .            # builds libmetalarrow with Metal into the wheel
PYTHONPATH=python python3 -B -m unittest discover -s tests/pandas -v
PYTHONPATH=python python3 -B -m bench.pandas_dropin.pipeline --rows 1M,16M --repeat 5
```

The [drop-in pipeline benchmark](bench/results/pandas-dropin/m4-max-2026-11-04/README.md)
runs the same unmodified pandas code with and without `enable()`:
filter → two-key sort → `iloc` sample → timestamp sort → `head`. "Cold" clears
the residency cache before every call; "warm" keeps it. Times are median ms on
M4 Max, conversions included, outputs checked equal first:

| Rows | pandas | patched, cold | patched, warm |
|---:|---:|---:|---:|
| 1M | 86.8 ms | 36.2 ms (2.4×) | 35.7 ms (2.4×) |
| 16M | 2,054 ms | 739 ms (2.8×) | 586 ms (3.5×) |
| 64M | 13,854 ms | 1,824 ms (7.6×) | 1,105 ms (12.5×) |

Correctness evidence: pandas' own suites for Arrow and string extension arrays,
`sort_values`, `iloc`/`loc` and frame indexing were run with
`tests/pandas/pandas_suite_plugin.py` at threshold 0 and strict mode, matching
unpatched pandas across 31,853 cases, alongside multi-version verification across
pandas 2.x and pandas 3.x.

## H2O group-by benchmarks on M4 Max

The November 8, 2026 run measured merged main `2b93117` with a fresh M4 native build. Times are median end-to-end wall-clock **milliseconds**, from prepared pandas inputs to fully materialized pandas results. Bold marks every engine tied for the fastest median at each size.

| Query | Operation | 10M Metal Arrow | 10M DuckDB | 10M PyArrow | 100M Metal Arrow | 100M DuckDB | 100M PyArrow |
|---|---|---:|---:|---:|---:|---:|---:|
| Q1 | Sum v1 by id1 | **2.29** | 3.03 | 19.02 | **9.38** | 21.16 | 181.01 |
| Q2 | Sum v1 by id1, id2 | **4.61** | 9.19 | 22.44 | **20.99** | 71.23 | 206.64 |
| Q3 | Sum v1 and mean v3 by id3 | **36.94** | 71.22 | 54.54 | **373.57** | 800.10 | 1,090.77 |
| Q4 | Mean of v1, v2, v3 by id4 | **5.15** | 7.06 | 23.43 | **25.55** | 59.36 | 227.47 |
| Q5 | Sum of v1, v2, v3 by id6 | **9.07** | 33.75 | 49.90 | **131.59** | 334.32 | 933.15 |
| Q6 | Median and sample std of v3 by id4, id5 | **24.48** | 40.22 | 147.26 | **199.14** | 375.18 | 1,225.91 |
| Q7 | Max v1 − min v2 by id3 | **9.20** | 68.91 | 49.18 | **100.31** | 773.58 | 1,029.50 |
| Q8 | Top two v3 by id6 | **8.97** | 44.15 | 92.60 | **60.30** | 517.52 | 1,573.88 |
| Q9 | Squared Pearson correlation of v1 and v2 by id2, id4 | **9.77** | 12.03 | 27.47 | **44.52** | 111.00 | 257.04 |
| Q10 | Sum v3 and count rows by all six IDs | **95.25** | 196.90 | 603.52 | **909.95** | 1,888.69 | 7,361.94 |

Lowest case medians, including ties: Metal Arrow 20/20; DuckDB 0/20; PyArrow 0/20. Sole-fastest timed rounds: Metal Arrow 142/144; DuckDB 2/144; PyArrow 0/144. Tied case medians: 0; tied rounds: 0.

Apple M4 Max: 16 CPU cores, 40 GPU cores, 128 GiB RAM, macOS 26.6.2. Python 3.14.2, NumPy 2.3.5, pandas 3.0.5, DuckDB 2.0.0, PyArrow 23.0.0 and Polars oracle 1.40.0. DuckDB, PyArrow and Polars use 16 threads; Metal has a 48 GiB native memory budget.

Metal Arrow includes fresh pandas input snapshots, native execution and fully materialized pandas output. PyArrow includes pandas-to-Arrow conversion and pandas output. **DuckDB registration is outside the timer**; the timed call executes the registered pandas scan and returns `.df()`. Shared input loading, frame/context setup, garbage collection, oracle preparation and validation are outside timing.

Q1–Q5, Q7 and Q8 use eight balanced timed rounds; Q10 uses four; Q6 and Q9 use all six three-engine permutations. One separately recorded warmup per arm is excluded from medians. The original schedules retain a historical Metal `540fdc2` arm for eight queries, built afresh on the M4 and excluded from the displayed results and winner counts. All **492 outputs from the three reported engines** passed full validation; **136 historical outputs** also passed (**628 total**). All samples are retained.

Q10/100M ranges: Metal Arrow **796.28–1,311.41 ms**; DuckDB **1,788.53–1,973.12 ms**; PyArrow **7,103.86–8,408.92 ms**.

Q6 uses GPU grouping with a native CPU exact-median/sample-standard-deviation finisher. PyArrow Q6 uses grouped lists and per-group exact quantiles (2 workers at 10M, 8 at 100M); Q8 retains its top-two adapter, and Q9 its streaming Acero integer-moment composition. An archived, checked shim changes only CPU thread settings and related diagnostic messages from 20 to 16; the Q6 quantile task partitioning follows that setting. Query logic, timing boundaries, validation and execution order are unchanged. Production Metal Arrow source is unmodified.

This was a shared, unisolated machine. The M1 and M4 tables are separate measurements with host-specific CPU thread counts (20 and 16); their differences do not isolate hardware effects. Raw timings, ranges and host load/power/GPU/swap snapshots are retained in the report.

[Full M4 results, ranges, validation and replay](bench/results/h2o-groupby-pandas-m4-max-2026-11-08/README.md)

## H2O group-by benchmarks on M1 Ultra

The November 8, 2026 rerun measured merged main `7021e1f` on an M1 Ultra with 20 CPU cores, 64 GPU cores and 128 GiB memory. Metal Arrow had the lowest median in **20/20 cases** and was the sole fastest of the three reported engines in **144/144 timed rounds**. Timings are median wall-clock **milliseconds**, starting with prepared pandas inputs and ending with fully materialized pandas results; bold marks every engine tied for the fastest median at each size.

| Query | Operation | 10M Metal Arrow | 10M DuckDB | 10M PyArrow | 100M Metal Arrow | 100M DuckDB | 100M PyArrow |
|---|---|---:|---:|---:|---:|---:|---:|
| Q1 | Sum v1 by id1 | **2.96** | 5.39 | 32.13 | **9.99** | 34.61 | 283.20 |
| Q2 | Sum v1 by id1, id2 | **7.00** | 14.75 | 38.18 | **36.63** | 107.60 | 306.85 |
| Q3 | Sum v1 and mean v3 by id3 | **65.32** | 123.84 | 88.91 | **919.19** | 1,454.39 | 1,974.69 |
| Q4 | Mean of v1, v2, v3 by id4 | **8.03** | 11.56 | 31.89 | **52.48** | 85.31 | 277.09 |
| Q5 | Sum of v1, v2, v3 by id6 | **21.85** | 50.95 | 73.17 | **337.40** | 563.83 | 1,676.69 |
| Q6 | Median and sample std of v3 by id4, id5 | **39.90** | 62.77 | 233.78 | **412.49** | 597.82 | 1,962.69 |
| Q7 | Max v1 − min v2 by id3 | **13.01** | 118.06 | 84.04 | **143.47** | 1,381.27 | 1,941.28 |
| Q8 | Top two v3 by id6 | **8.02** | 74.22 | 133.93 | **83.27** | 932.99 | 3,049.13 |
| Q9 | Squared Pearson correlation of v1 and v2 by id2, id4 | **12.80** | 19.51 | 44.27 | **78.10** | 138.19 | 372.04 |
| Q10 | Sum v3 and count rows by all six IDs | **192.73** | 351.04 | 967.25 | **3,502.09** | 4,399.87 | 16,535.87 |

Inputs use the canonical unsorted H2O fixtures with seed 108, K=100 and no source missing values. Both Q10 fixtures have one distinct six-key tuple per input row, so Q10 materializes 10M/100M output rows and exercises the unique-group path.

Q10/100M ranges were Metal **3,152.20–3,733.52 ms**, DuckDB **3,513.35–6,221.50 ms**, and PyArrow **12,306.11–17,023.50 ms**.

The environment used pandas 3.0.5, DuckDB 2.0.0 and PyArrow 23.0.0; both peers used 20 threads. Metal timings include fresh input snapshots, native work and pandas output construction. PyArrow timings include pandas-to-Arrow conversion and pandas output. **DuckDB registration is outside the timer**; its timed work starts from the registered pandas scan and includes query execution and `.df()`. Input loading, preparing shared frames/contexts, garbage collection and validation are also outside timing.

Q1–Q5, Q7 and Q8 use eight timed rounds; Q10 uses four; Q6 and Q9 use six three-engine permutations. One separately recorded warmup per arm is excluded from medians. To preserve the original schedule, eight queries also execute a historical Metal `before` arm from `540fdc2`; it is excluded from the displayed three-engine medians and winner counts and is not the immediately previous rerun. All **492 outputs from the three reported engines** passed full validation, with **136 additional historical outputs** validated separately (**628 total**). Floating aggregates use documented tolerances; Q6 medians and integer/key results are exact. Q9 is checked against both Polars and exact rational centered moments.

Q6 uses GPU grouping followed by a native CPU exact-median/sample-standard-deviation finisher; PyArrow uses grouped lists plus exact per-group quantiles because it lacks the matching grouped exact-median operation. Q8 uses the preserved PyArrow top-two adapter. Q9 uses the preserved streaming Acero integer-moment composition. These adapters and timing boundaries are unchanged from the preceding published run.

This fresh measurement reuses the native binaries built and qualified from `b63bddb`. Exact protected-source mode/blob equality with merged `7021e1f` was verified before and after timing, including runtime, Python, tests, workers and vendored dependencies. The reused qualification recorded **787 passes and 95 explicit skips**, with no failures or errors; this was not a fresh build or test run from `7021e1f`.

Lowest case medians, including ties: Metal Arrow 20/20, DuckDB 0/20, PyArrow 0/20; 0 tied cases. Sole-fastest timed rounds: Metal Arrow 144/144, DuckDB 0/144, PyArrow 0/144; 0 tied rounds.

The machine was shared and unisolated. All samples and ranges remain in the report, together with load/GPU/swap snapshots. Differences from earlier runs do not isolate an implementation gain or regression. The historical control arm and the [earlier paired Q4 optimization evidence](#earlier-q4-optimization-comparison) remain separate.

[All results, ranges, validation and replay](bench/results/h2o-merged-q4-groupby-pandas-m1-ultra-2026-11-08/README.md) · [Previous all-ten-query run](bench/results/h2o-merged-groupby-pandas-m1-ultra-2026-11-08/README.md)

### Earlier Q4 optimization comparison

An earlier November 8, 2026 paired comparison measured Q4 (mean of v1, v2 and v3 by id4) with previous-main `c865a2b` and optimized `b63bddb`, alongside DuckDB and PyArrow. These figures belong to that separate optimization experiment and are not pooled with the merged `7021e1f` all-query rerun above. The table reports median end-to-end milliseconds over **16 balanced rounds per size**; both Metal arms use the public pandas API and independent contexts.

| Rows | Previous Metal Arrow | Optimized Metal Arrow | DuckDB | PyArrow |
|---|---:|---:|---:|---:|
| 10M | 8.18 | **8.09** | 10.10 | 30.22 |
| 100M | 46.90 | **34.47** | 74.81 | 267.50 |

Large Metal input copies now use up to 16 workers for payloads of at least 256 MiB; smaller copies retain the existing policy. For small dense grouped reductions, the GPU no longer binds or reads the float64 operand for NaN validation. The required CPU scan checks NaNs and retains the same exact floating-point reduction order; all four input snapshots remain fresh.

At 10M, previous/optimized ranges were 6.86–8.90 / 7.13–9.34 ms; IQRs were 0.68 / 1.16 ms. Optimized median latency changed by -1.18% and it won 10/16 matched rounds against the previous version.
At 100M, previous/optimized ranges were 43.21–97.24 / 33.04–37.65 ms; IQRs were 5.11 / 1.03 ms. Optimized median latency changed by -26.51% and it won 16/16 matched rounds against the previous version.

In the separately retained historical-control schedule, optimized 100M Q4 still ranged **34.43–57.75 ms** (median 42.92), with 4/8 host waits of at least 20 ms. The earlier baseline replay ranged 48.57–82.55 ms (median 61.72). These separate eight-round replays are not pooled with the paired table; timing variability remains.

All **136 outputs**, including separately retained warmups, passed full Polars-oracle, dtype and fresh-input validation. Every Metal call snapshots four columns (20 bytes per row). DuckDB registration stays outside timing; Metal/PyArrow conversion and fully materialized pandas outputs stay inside. All samples remain included. These shared-machine measurements do not establish an OS-level cause for timing variability.

[Q4 results, ranges, validation, diagnostics and replay](bench/results/h2o-q4-variability-pandas-m1-ultra-2026-11-08/README.md)

## H2O join benchmarks on M1 Ultra

The November 7, 2026 fresh rerun measured merged version `af42894` against DuckDB and PyArrow at 10M and 100M rows. Metal Arrow had the lowest median in **10/10 cases** and was the sole fastest engine in **60/60 timed rounds**. Times are median wall-clock **milliseconds**, starting with the same prepared pandas frames and ending with complete pandas results. Bold marks the fastest engine at each size; each join returns all 9–13 result columns.

| Query | Operation | 10M Metal Arrow | 10M DuckDB | 10M PyArrow | 100M Metal Arrow | 100M DuckDB | 100M PyArrow |
|---|---|---:|---:|---:|---:|---:|---:|
| J1 | Small inner join on id1 | **28.87** | 257.40 | 119.42 | **342.44** | 2,562.89 | 1,110.44 |
| J2 | Medium inner join on id2 | **30.56** | 291.01 | 127.97 | **521.28** | 3,689.16 | 1,618.85 |
| J3 | Medium left join on id2 | **73.92** | 492.18 | 167.70 | **788.05** | 5,355.24 | 1,824.35 |
| J4 | Medium inner join on categorical id5 | **35.82** | 321.80 | 149.23 | **509.89** | 3,661.34 | 1,672.68 |
| J5 | Large inner join on id3 | **82.23** | 391.08 | 491.87 | **2,853.60** | 11,561.20 | 6,926.35 |

All six timed samples per engine remain in the medians and ranges. Variability at 100M rows remained visible in J2, J4 and J5:

| Query, 100M rows | Metal median ms | Metal minimum–maximum ms | Metal faster than DuckDB / PyArrow |
|---|---:|---:|---:|
| J2 | 521.28 | 339.08–1,311.11 | 6/6 / 6/6 rounds |
| J4 | 509.89 | 342.40–1,338.09 | 6/6 / 6/6 rounds |
| J5 | 2,853.60 | 1,297.98–2,993.97 | 6/6 / 6/6 rounds |

For J5/100M, DuckDB/Metal and PyArrow/Metal median-time ratios were **4.05×** and **2.43×**, respectively. Ratios above 1 favor Metal Arrow. These compare engines in this rerun; they do not measure a code improvement from the previous suite.

Every timed Metal call made **0 new native allocations**. Each still imported fresh input values with zero input-value cache hits. Allocation reuse does not cache input values or query answers.

This rerun changes no implementation. Fresh CPU/Metal builds and qualification were bound to merged `af42894`; the protected runtime, Python, benchmark, test and vendor files match the preceding measured implementation. The merged policy checks eight interior page dispositions when reusing an exclusively owned cached Metal buffer of at least 256 MiB. It resets obsolete contents only when all samples are known and at least two explicitly report `PAGED_OUT`. Failed or ambiguous queries keep ordinary reuse; live outputs remain protected. Query/reset costs remain inside timing and cached capacity remains budgeted.

Earlier optimization evidence remains historical: the eight-round previous/candidate comparison found nearly unchanged warm medians (J2 2.73% slower, J4 1.06% faster, J5 1.39% faster; 12/24 candidate wins). A separate instrumented J5 peer-churn reversal reduced median latency by 44.71%, including reset cost, while J4 exercised only the resident skip path. Those experiments use different memory/load schedules and are not pooled into this rerun. They do not establish a general per-call speedup or a specific disk, compression or driver-lock cause.

The M1 Ultra had 20 CPU cores, 64 GPU cores and 128 GiB memory. Packages were pandas 3.0.5, DuckDB 2.0.0 and PyArrow 23.0.0; both peers used 20 threads. The unchanged unsorted H2O fixtures have unique right keys, no missing source values and 90% shared key domains. String columns are categoricals. The 100M cases return roughly 90M rows, or all 100M for J3.

Timing includes fresh snapshots/conversion, categorical alignment, registration, full joins and eager pandas output construction. File reads, preparing common frames/contexts, garbage collection and validation are outside timing. Each engine ran one separately recorded warmup and six timed calls covering all six engine-order permutations. All **210 outputs** passed exact full-payload, missing-value, dtype and categorical-dictionary validation. Fresh qualification recorded **780 passes**, **93 explicit skips** and no failures or errors. The production image has no diagnostic tracing or probe controls.

Background CPU and desktop workloads remained active. The report retains all samples, ranges, allocation counters, host-load observations and provenance. These measurements describe the observed M1 Ultra conditions; differences from previous runs do not isolate an implementation change, and timing variability remains visible.

[Merged rerun and replay](bench/results/h2o-merged-input-driver-joins-pandas-m1-ultra-2026-11-07/README.md) · [Previous optimization suite](bench/results/h2o-join-input-driver-pandas-m1-ultra-2026-11-07/README.md) · [Historical paired comparison](bench/results/h2o-join-input-driver-pandas-m1-ultra-2026-11-07-paired/README.md) · [Controlled diagnostics](bench/results/h2o-join-input-driver-pandas-m1-ultra-2026-11-07/diagnostics/README.md)

## Benchmarks against PyArrow

The [M1 Ultra run](bench/results/m1-ultra-2026-11-03/README.md) complements the
[M4 Max column measurements](bench/results/s1-cpu-selection/m4/gpu-columns.md).
Both recorded GPU runs were faster than their local PyArrow baseline in **34 of
36 comparable column/table cases**, with matching results in all 36. Each also
includes three dictionary-sort cases without a direct PyArrow baseline. The GPU
won every comparable case at 16M and 64M rows; PyArrow won dictionary and table
chunk combining at 1M.

| Recorded environment | GPU cores | RAM | NumPy | PyArrow | Column measurements |
|---|---:|---:|---|---|---|
| M4 Max, 2026-10-21 | 40 | 128 GiB | 2.5.2 | 20.0.0 | [Full results](bench/results/s1-cpu-selection/m4/gpu-columns.md) |
| M1 Ultra, 2026-11-03 | 64 | 128 GiB | 2.3.5 | 23.0.0 | [Full results](bench/results/m1-ultra-2026-11-03/comparison.md) · [Chart](bench/results/m1-ultra-2026-11-03/comparison-speedup.png) |

Selected **64M-row** results (67,108,864 rows), in median wall milliseconds:

| Operation | M4 GPU ms | M4 PyArrow ms | M4 speedup | M1 GPU ms | M1 PyArrow ms | M1 speedup |
|---|---:|---:|---:|---:|---:|---:|
| Integer column take | 28.30 | 435.19 | 15.38× | 77.17 | 780.79 | 10.12× |
| Integer column filter | 18.82 | 280.94 | 14.93× | 17.79 | 393.65 | 22.12× |
| Table take | 145.83 | 1,587.37 | 10.88× | 341.03 | 3,061.58 | 8.98× |
| Two-key table sort indices | 153.42 | 15,200.41 | 99.08× | 784.39 | 24,819.93 | 31.64× |

Each speedup is **that host's PyArrow time divided by its forced-GPU time**.
These are separate measurements with different software versions and
source/library hashes, not a controlled M1-versus-M4 hardware comparison.
Each column case uses 20 measured calls after three native warmups and one
PyArrow warmup. Inputs are already imported and output creation is timed;
import/export is excluded, and the GPU context reuses cached buffers. The
reports retain every sample, p95, equality checks and provenance. The M1 run was
on a working desktop with background activity. AUTO still selects the CPU.

**Conversion costs matter.** In the one-million-row pandas examples, complete
GPU round trips accelerated sorting by **2.13–2.51× on M1 Ultra** and
**1.99–2.33× on M4 Max**, across nullable and Arrow dtypes. Take and filter were
slower than pandas on both hosts once conversion and context setup were included;
all tested 1,024-row round trips were slower too. See the
[M4 pandas showcase](bench/results/pandas-showcase/README.md) and
[M1 round-trip results](bench/results/m1-ultra-2026-11-03/README.md#full-pandas-round-trips-at-1000000-rows).
The M4 examples use five measured calls; the M1 examples use 20, both after two
warmups. These measurements cover the documented fixtures and execution paths.

The M1 evidence also includes all 18 raw primitive cases, 12 CSR construction
cases, 12 pandas example cases, S0 workloads and process profiles. All S1 and
pandas output checks passed. Legacy S0 string-storage dtype failures with pandas
2.3.3 passed an isolated replay using the repository's pinned pandas 3.0.5;
the original failures remain recorded. See the
[audit](bench/results/m1-ultra-2026-11-03/audit.md) for validation and timing
boundaries, including raw scan/sort semantic differences and the separate
metal-graph reference used for CSR construction.

## Build and test S0

CPU-only C ABI/range checks need CMake and a C++20 compiler:

```sh
cmake -S . -B .build/s0 -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build .build/s0 -j 6
ctest --test-dir .build/s0 --output-on-failure
```

The physical Metal probe requires Apple Silicon, Xcode, nanobind and PyArrow
headers. It uses the vendored metal-cpp headers in `third_party/metal-cpp` by default.
Neither libarrow nor MLX is linked into the native probe.

```sh
cmake -S . -B .build/s0 \
  -DMA_S0_METAL_PROBE=ON \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build .build/s0 -j 6
python3 -B -m bench.s0.build_graph
python3 -B -m unittest discover -s tests/s0 -v
python3 -B -m bench.s0.run --size smoke --repeat 3 \
  --output bench/results/s0-smoke.json
```

Set `-DMA_METAL_CPP_DIR=/absolute/path/to/metal-cpp` for other header locations;
set `MA_METAL_CPP_DIR` to the same directory when recording a report. Select the
Python interpreter with CMake's `-DPython_EXECUTABLE=...` if necessary.
`requirements-s0.txt` records the tested Python versions; installation is not
performed by any probe.

The graph builder compiles the existing sibling source into a fresh directory
under `.build/s0-graph`, with a copied importable Python package and a provenance
record. It hashes source, headers, tools and configuration before/after the build,
then checks package and binary identity at import. It does not edit or install
the downstream consumer. The default verified record is selected automatically;
unverified existing extensions can support behavior checks but cannot pass the
build-provenance contract.

Consumer and native locations can be selected explicitly:

- `MA_S0_GRAPH_SOURCE`: metal-graph checkout; default `../metal-graph`.
- `MA_S0_GRAPH_PROVENANCE`: verified graph build record; default
  `.build/s0-graph/provenance.json` when present.
- `MA_S0_GEOSPATIAL_SOURCE`: mlx-geospatial checkout; default `../mlx-spatial`.
- `MA_S0_NATIVE_DIR`: built probe module directory; default `.build/s0/python`.

`--suite pandas|graph|geo|interop|memory|applications` narrows the run.
`--contracts-only` omits timed workloads. Synthetic stress fixtures have
`smoke`, `medium` and `large` sizes; the real application fixture has one fixed
size. Run performance suites sequentially. `MG_FORCE_CPU=1 ... --suite graph`
forces the incumbent graph CPU path in a fresh process; the separate descriptor
boundary check still creates controlled Metal buffers.

Every run writes JSON and a Markdown summary (`--output` must end in `.json`).
Source/package/build/workload identity is checked before and after execution.
Exit **0** means all requested
checks passed, **1** means a correctness/capability failure, and **2** means a
required dependency was unavailable. `--allow-unavailable` relaxes only exit 2.
Unittest skips for absent optional dependencies do not qualify a GPU environment.
Green unit tests alone do not establish that all closure gates passed.

## Current S0 boundaries

The [graph](docs/s0/graph-contract.md) and
[geometry](docs/s0/geospatial-contract.md) prototypes use actual retained
`ma_buffer_view` descriptors, nonzero offsets and native ownership callbacks.
They exercise existing consumer APIs through CPU/Arrow views, preserve canonical
data and record known copies. Direct graph native-buffer adoption, a production
GeoArrow adapter and complete internal-copy accounting remain later work.

An explicit Arrow compatibility helper normalizes empty sliced chunks at offset
zero while preserving values, types, metadata and imported chunk structure.
The pinned PyArrow 20 raw-import failure remains diagnostic evidence; the
contract now requires the normalized route to work. This is a local import
policy, with unsupported layouts rejected, not a dependency patch or global
monkeypatch.

**Immutable MLX inputs require an owned copy.** Experiments with MLX 0.32.2
observed input donation mutate shared producer storage during computation, even
when the NumPy view reported `writeable=False`. The initial DLPack policy is
`mx.from_dlpack(producer, copy=True)` for immutable canonical inputs. Alias and
lifetime checks do not enforce read-only access. `copy=False` is confined to
controlled exchange experiments or an explicitly mutable, exclusive allocation.
The real geometry pipeline takes a separately accounted label snapshot before
MLX feature computation.

[Frozen aviation data](docs/s0/application-workloads.md) supplies real pandas,
graph and geometry pipelines alongside synthetic stress fixtures. Source hashes,
licenses, selection rules, independent oracles, expected outputs and declared
fixture budgets are checked in. Runs use local data and perform no downloads.

The admission reference model tests reservations, alias accounting, rollback,
overflow and contention, plus a controlled physical shared allocation. It does
not intercept consumer allocations. Fresh-process profiling separately records
RSS high-water/samples and Arrow/MLX counters under
[declared observation budgets](bench/workloads/s0-profile-policy.json):

```sh
python3 -B -m bench.s0.profile --suite all --size medium --processes 3 \
  --output bench/results/s0-profile-m4-medium.json
```

RSS limits detect and terminate observed overruns; they are not GPU allocation
admission. Overlapping counters must not be summed, and unknown graph/foreign
memory remains an explicit gap.

## Closure evidence

The validated local outputs are the
[smoke](bench/results/s0-closure-m4-smoke.json),
[medium](bench/results/s0-closure-m4-medium.json) and
[large](bench/results/s0-closure-m4-large.json) reports, with separate
[medium](bench/results/s0-profile-m4-medium.json) and
[large](bench/results/s0-profile-m4-large.json) fresh-process profiles.
The [closure record](bench/results/s0-closure.json) records verified
evidence hashes and gate statuses. The [M1 Ultra evidence](bench/results/m1-ultra/validation-receipt.json)
also passes, with matching source and output checksums. macOS 15 runtime and
low-memory release qualification remain open.

No S0 benchmark establishes an accelerated-backend speedup. Reports disclose
input generation, conversion, materialization, cache/reuse, copy and memory
accounting boundaries. The S1 measurements above cover experimental resident
routes and explicit pandas examples; they do not establish general production
acceleration. The S0 probes remain separate from the new S1 core.
The complete primitive inventory, adapters and cross-allocator admission
remain S1/S2 work.
