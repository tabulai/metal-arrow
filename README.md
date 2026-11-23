# Metal Arrow

Metal Arrow accelerates selected pandas and Polars operations on Apple silicon
using an Arrow-compatible Metal runtime. The native primitives also support
work on metal-graph and mlx-geospatial. **S1 is in progress** with an experimental native shared library:
retained CPU/Metal storage, allocation admission, native CPU take/scan,
[Arrow columns, chunks and native C import/export](docs/s1/arrow-columns.md),
[schema-preserving column/chunk take and filter](docs/s1/selection.md),
[tables over independently chunked columns](docs/s1/tables.md),
[stable sorting and permutation inversion](docs/s1/sorting.md),
[factorization with dictionary encode/decode](docs/s1/factorization.md), a
[Metal compute runtime with forced-GPU routes](docs/s1/gpu-execution.md) for the
raw take, scan, sort and inversion primitives, a
[per-context Metal buffer cache](docs/s1/buffer-cache.md) that reuses released storage,
[forced-GPU column, chunk and table routes](docs/s1/gpu-columns.md) for
selection, sorting and inversion, and
[construction and segment primitives](docs/s1/construction.md) (histogram,
stable descending positions, gather, COO symmetrization, stable COO→CSR,
segment boundaries and integer reductions on both routes; float segment sums on
the CPU), whose composition reproduces metal-graph's `Graph::build` byte for
byte.
Schemas, nested layouts, dictionaries and metadata survive owned snapshot
imports, independently retained exports, native selection and table streams.
GPU routes for strings, lists and factorization, measured AUTO routing and
production consumer adapters are still to come.

**S0 is complete for two reference environments**: feasibility contracts,
native interchange experiments and incumbent application baselines. The
[closure record](bench/results/s0-closure.md) preserves that evidence and its limits.

Read the [implementation plan](docs/implementation-plan-v0.1.md),
[closure scope](docs/s0/closure-scope.md),
[capability inventory](bench/workloads/s0-capabilities.json), and
[S0 decisions](docs/s0/decisions.md).

## Use Metal with existing dataframe code

On Polars 1.44.2, install with `python -m pip install '.[polars-engine]'` and
select the engine once before collecting normal lazy queries:

```python
import polars as pl
from metal_arrow.polars import MetalEngine

engine = MetalEngine()
pl.Config.set_engine_affinity(engine)
result = query.collect()
print(engine.last_execution)
```

The first accelerated plan filters an in-memory fact table, left joins a
unique-key dimension, aggregates counts and sums, and sorts by the group key.
On a 40-core M4 Max with 16,777,216 fact rows already in memory, MetalEngine
beat stock Polars 1.44.2 in every timed pair. Each speedup below is the median
of five paired measurements. [Benchmark results and GPU dispatch counts](bench/results/polars-engine/README.md)

| M4 Max run | First use | Repeat after one warm-up |
| --- | ---: | ---: |
| Original qualification | **2.07×** | **7.33×** |
| Rebuilt from the engine commit | **2.05×** | **8.08×** |

Polars handles other plans and machines without an available Metal device.
The [engine guide](docs/polars-engine.md) includes a runnable query and
per-query activation. For pandas, call `metal_arrow.pandas.enable()` to route
eligible Arrow-backed operations in ordinary pandas code. [pandas coverage](#transparent-pandas-acceleration-experimental)

## Build and test the native foundation

The core needs CMake and a C++20 compiler. It links neither Python, libarrow
nor MLX. CPU storage is the default; add `-DMA_ENABLE_METAL=ON` on Apple Silicon
to enable owned shared Metal buffers. The metal-cpp headers are vendored in
`third_party/metal-cpp` (see its `PINNED_VERSION.md`), so a clean checkout
builds without other repositories. `CMakePresets.json` names the same
configuration (`cmake --preset metal`) plus sanitizer and CPU-only trees:
`metal-asan-ubsan`, `metal-tsan`, `cpu-only` and `cpu-asan-ubsan`.

When Apple's `metal-tt` is available, Metal builds also precompile the dense
relational lookup and fused aggregation pipelines. The optional
`metal_arrow_pipelines.metalarc` stays beside the native library and is included
in wheels. It loads on first use of a dense relational route; missing or incompatible
entries use the embedded Metal library's runtime compiler. Preparing a nonempty
dimension initializes the queue, library and archive concurrently and joins
that work before proceeding. Set
`-DMA_ENABLE_PIPELINE_ARCHIVE=OFF` to disable it. The archive targets the selected
SDK version by default, independently of the library's macOS deployment target;
`MA_PIPELINE_ARCHIVE_TARGET` overrides that archive version. Archive performance
depends on compatibility with the device and driver.

```sh
cmake -S . -B .build/s1 -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMA_ENABLE_METAL=ON
cmake --build .build/s1 -j 6
ctest --test-dir .build/s1 --output-on-failure
python3 -B -m unittest discover -s tests/s1 -v
MA_S1_ARROW_STORAGE=metal python3 -B -m unittest discover -s tests/s1 -p "test_native_[aest]*.py" -v
```

The final command uses PyArrow as an independent oracle and ctypes to call
`libmetalarrow`. With `MA_S1_POISON=1` the Python suites create contexts that
poison unwritten output bytes; ctest registers poisoned native runs too. See the [current Arrow validation evidence](bench/results/s1-arrow/validation.md)
and the [first foundation checkpoint](bench/results/s1/validation.md).
New GPU routes follow the [kernel conventions](docs/s1/kernel-conventions.md)
and [ABI conventions](docs/s1/abi-conventions.md). Their native tests build on
`tests/native/route_harness.hpp`, which compares the CPU route with forced GPU
and also checks command-buffer counts, memory budgets and steady-state reuse.
The [mutation runner](docs/s1/mutations.md) checks that the tests notice
seeded bugs:

```sh
python3 tests/mutation/run.py --suite tests/mutation/seed.json
python3 tests/mutation/run.py --suite tests/mutation/x0.json
```
`include/ma_runtime.h` provides synchronous immutable storage, explicit import
copy policies, memory counters and checked operations. Forced GPU execution of
the raw primitives runs Metal kernels on Metal-storage contexts, matches the
native CPU route exactly and fails with an unsupported status anywhere else; AUTO
selects the CPU until measured routing constants exist. See the
[GPU execution contract](docs/s1/gpu-execution.md); ctest also runs the GPU tests
under Metal API and shader validation. Metal-storage contexts cache released
buffers for reuse by later allocations of the same capacity; cached bytes stay
charged until reused, evicted or trimmed. See the [buffer cache contract](docs/s1/buffer-cache.md).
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

## Pandas GPU examples

Three [runnable pandas examples](examples/README.md) demonstrate explicit GPU
take, nullable-mask filtering and stable multi-key sorting, with exact pandas
comparisons, dispatch assertions and separate resident/full-round-trip timings:

```sh
python3 -B -m examples.pandas_gpu --rows 1000000 --repeat 5 --backend arrow
python3 -B -m unittest discover -s tests/s1 -p test_pandas_gpu_examples.py -v
```

These use the experimental C ABI from this checkout. AUTO continues to select CPU.

### Explicit relational operations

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

The grouped sum takes one int64 key and one int64 value. It drops null keys,
emits groups in first-observed order and sums valid values, yielding zero
for an observed group whose values are all null. Its default `overflow="checked"`
raises on a final sum outside int64. The example requests pandas-compatible
wraparound. Each operation returns a PyArrow table and supports forced CPU
execution with `execution="cpu"`.

The M4 Max benchmarks include conversion from ordinary pandas frames through
the final pandas Series. The [paired speedup measurements](bench/results/pandas-dropin/r2-speedup-m4-max-2026-11-06/README.md)
compare the chunk-aware filter and direct join gather with the
[original R2 implementation](bench/results/pandas-dropin/r2-m4-max-2026-11-06/README.md).

## Polars key joins (experimental)

Use `metal_arrow.polars.join` to enrich an eager Polars DataFrame with a
dimension keyed by a single, equally named `Int64` column. Supported modes are
`left`, `inner`, `semi` and `anti`. All modes preserve left input order.
Native left/inner lookup requires unique right keys; native semi/anti membership
accepts duplicate right keys.

```python
import polars as pl
from metal_arrow import polars as mapl

sales = pl.DataFrame({"customer_id": [2, 7, None], "amount": [15, 30, 8]})
locations = pl.DataFrame({"customer_id": [2, 5], "region_id": [4, 9]})
enriched = mapl.join(sales, locations, on="customer_id", how="left",
                     validate="m:1", execution="gpu")
# enriched["region_id"].to_list() == [4, None, None]

matched = mapl.join(sales, locations, on="customer_id", how="inner", execution="gpu")
present = mapl.join(sales, locations, on="customer_id", how="semi", execution="gpu")
missing = mapl.join(sales, locations, on="customer_id", how="anti", execution="gpu")
# matched has the customer 2 row plus region_id; present has that left row only.
# missing contains the original customer 7 and null-key rows.
```

Null keys are unequal by default. Set `nulls_equal=True` to match them.
For a left join with one Int64 dimension payload Metal can gather the value
while looking up the key. For other payloads the native lookup returns row
positions and Polars gathers the values. For left/inner joins with the default
`validate="m:m"`, duplicate matchable dimension keys delegate to stock Polars when execution is omitted
or set to `"auto"`. Forced `"cpu"` and `"gpu"` report an unsupported
native join in that case. Use `validate="m:1"` to enforce the installed
Polars version's many-to-one rule for left/inner joins. The two qualified
versions reject `m:1` validation for semi/anti joins.

Inner matches use key-index validity, so a matched null payload is retained.
Semi/anti import only the two keys and return only left columns; right payload
names and dtypes do not affect those results. Their native CPU/Metal operation
produces a packed Boolean membership mask, accepting duplicate right keys and
repeated nulls under the requested null policy. Polars filters the left frame
with that mask (inverted for anti). These modes require a membership-capable
native core and report unsupported with an older core that lacks the export.
Inner joins gather right payloads and filter left rows with Polars after native
lookup. Duplicate left/inner builds still need stock fallback. Older Polars
inner fallback uses a temporary left ordinal and stable sort to preserve order.
The native index is rebuilt on each call; `prepare_dimension` serves the
specialized fused aggregation, not these materialized join modes.

See the [relational capability matrix](docs/polars-relational-coverage.md) for
supported types, delegation and the remaining operations. This is an explicit
eager adapter, not an engine for arbitrary Polars lazy queries.
[Materialized join timings, including import and validation](bench/results/polars-relational/m4-max-2026-11-06-left-join.md).
[PR #27 inner/semi/anti benchmarks](bench/results/polars-relational/m4-max-2026-11-07-join-modes.md)
cover both versions at 1M/16M with full materialization and import costs.
The 50%-match repeat medians improve, while all 1M first calls lose and
high-match current-version inner joins can also lose on repeats.
[Native duplicate-key semi/anti benchmarks](bench/results/polars-relational/m4-max-2026-11-07-duplicate-membership.md)
compare complete first-use and repeat calls against PR #27 and stock Polars.
The main duplicate workloads improve over PR #27, and 16M cases beat stock;
1M first use, sparse cases and some unique-key repeats retain documented losses.
The [1M regression investigation](bench/results/polars-relational/m4-max-2026-11-07-membership-import.md)
retains PR #28's implementation and duplicate support. GPU-aware imports
improved 16M repeats but failed the predeclared 1M and duplicate-performance
checks; direct per-column filtering was also rejected. The 1M regression
remains unresolved, and the report separates GC-sensitive second-call results
from steady batches instead of claiming a general throughput gain.

The [direct-stream and single-submission follow-up](bench/results/polars-relational/m4-max-2026-11-08-membership-batch.md)
imports Polars keys through Arrow streams and submits dense membership build
and probe together. The prototype improves 31 of 32 main repeat medians against
PR #28 and passes all 16 duplicate-performance guards, but fails all four
unique-key restoration targets against PR #27. First-use timings include startup
and imports: all 16M main medians beat stock Polars, while all 1M first calls lose.
The tested prototypes remain reproducible in history; the adapter retains
PR #28's implementation and native duplicate support.

## Polars grouped aggregation (experimental)

Group an eager DataFrame by one Int64 key and compute several aggregates over
one Int64 measure. The key appears first, followed by the requested aggregates
in their declared order. In the sales example, the two unmatched customers
contribute to the same region.

```python
by_region = mapl.group_agg(enriched, by="region_id", aggs=[
    mapl.Aggregate("len", alias="rows"),
    mapl.Aggregate("count", "amount", alias="valid"),
    mapl.Aggregate("sum", "amount", alias="revenue"),
], execution="gpu")
# by_region.rows() == [(4, 1, 1, 15), (None, 2, 2, 38)]
```

CPU and Metal share group membership across the three outputs. Null keys form
one group in first-observed order, so unmatched sales contribute to the null
region. Row count includes every row, non-null count skips missing amounts,
and a group with only missing amounts sums to zero. Empty input returns an
empty frame with the requested schema. Counts use the installed Polars index
dtype and support up to 2³² − 1 rows per group. The GPU accepts fewer than
2³² total input rows. Int64 sums wrap on overflow.
[End-to-end timings and the null-region oracle result](bench/results/polars-relational/m4-max-2026-11-06-grouped-star.md).

## Fused Polars filter, left join and grouped aggregation (experimental)

When the caller needs only regional totals, pass the original fact and dimension
frames to `fused_star_agg`. For the sales and locations above, this query keeps
amounts strictly greater than 10 and returns one row per observed region.

```python
totals = mapl.fused_star_agg(sales, locations, on="customer_id",
                            amount="amount", region="region_id", threshold=10)
# totals.rows() == [(4, 1, 1, 15), (None, 1, 1, 30)]
```

The Metal adapter imports the four projected Int64 columns on each call and
validates uniqueness of the non-null dimension keys. For ordinary inputs, it
copies into fresh Metal buffers on the calling thread. When a destination
buffer comes from the context’s cache, copies of at least 8 MiB can run in parallel.
All copies finish before the importer releases the source, so a subsequent
call sees changes to the original frame. The fact scan tests each
amount, looks up its customer's region and accumulates counts and sums directly.
An unmatched customer and a customer with a missing region belong to the same
null group. Missing amounts fail the predicate, so `rows` and `valid` agree.
Groups follow their first qualifying fact row. Use
`totals.sort("region_id", nulls_last=True)` for region order.
[First-use and repeat measurements against PR #9 and stock Polars](bench/results/polars-relational/m4-max-2026-11-06-fused-star.md).
The [optimized input-import benchmark](bench/results/polars-relational/m4-max-2026-11-06-fused-import.md)
compares the current implementation with both earlier Metal paths and stock Polars.

For a sequence of fresh fact frames that share a dimension, prepare its two
Int64 columns once. Preparation copies the keys, regions and validity into a
private snapshot, checks uniqueness and builds the Metal lookup. Each query
then imports its own fact key and amount. Reprepare when you want changes to
the dimension to take effect. The context manager releases the snapshot and
index after the last query. On systems with one GPU, Metal startup selects the
enumerated device directly. Preparation also packs each dimension column into
an owned snapshot, with a per-chunk fallback when needed.
The first device initialization overlaps five read-only macOS setup calls,
including application and localized system-version metadata, with device
discovery. Every worker joins before the device is published.
The native library initializes only the Metal bindings used by the runtime
and its optional residency/timing integrations.
Python resolves native functions with their declared signatures on first
access. Standalone Polars join and group APIs load when requested, while
retaining their original public objects and signatures.
For explicit startup before importing the adapter, use
`from metal_arrow import prepare_polars; mapl, context = prepare_polars()`.
The [startup API guide](docs/polars-startup.md) describes native ownership,
completion, interruption and compatibility.
[Startup and preparation break-even against PR #14](bench/results/polars-relational/m4-max-2026-11-07-startup-preparation.md).
[Pipeline startup break-even against PR #15, including archive loading](bench/results/polars-relational/m4-max-2026-11-07-pipeline-startup.md).
[Context startup and preparation comparison against PR #16 and stock Polars](bench/results/polars-relational/m4-max-2026-11-07-context-startup.md).
[Further context reduction against PR #17: three-frame median, four-frame reliable crossover](bench/results/polars-relational/m4-max-2026-11-07-context-overlap.md).
[Application-metadata launch-order qualification against PR #18](bench/results/polars-relational/m4-max-2026-11-07-context-metadata.md).
[Concurrent OS-version startup against PR #19: small first-use gains, four-frame reliable crossover](bench/results/polars-relational/m4-max-2026-11-07-context-concurrent.md).
[Worker QoS qualification against PR #20: rejected prototype, four-frame reliable crossover](bench/results/polars-relational/m4-max-2026-11-07-context-critical.md).
[Companion bootstrap against PR #21: unsuccessful benchmark-only prototype;
unchanged baseline reaches three frames in this round](bench/results/polars-relational/m4-max-2026-11-07-context-bootstrap.md).
[Caller-probe/import overlap against PR #22: qualified benchmark-only prototype,
three-frame crossover on both versions](bench/results/polars-relational/m4-max-2026-11-07-context-prepare.md).
[Production opt-in startup API against the PR #23 parallel prototype: three-frame
1M crossover retained, with measured startup overhead](bench/results/polars-relational/m4-max-2026-11-07-startup-api.md).
[Startup overhead reduction against the PR #24 API: 0.101–0.219 ms lower startup,
unchanged three-frame 1M crossover and mixed first-result timings](bench/results/polars-relational/m4-max-2026-11-07-startup-overhead.md).
[Consolidated startup and early Context bindings against PR #25: 0.077–0.129 ms
lower 1M startup, unchanged stock crossovers and mixed cumulative results](bench/results/polars-relational/m4-max-2026-11-07-startup-binding.md).
[Measured break-even on fresh fact frames](bench/results/polars-relational/m4-max-2026-11-06-prepared-dimension.md).

```python
with mapl.prepare_dimension(locations, on="customer_id", region="region_id") as dimension:
    for sales in daily_sales_frames:
        totals = dimension.fused_star_agg(sales, amount="amount", threshold=10)
        consume(totals.sort("region_id", nulls_last=True))
```

With ordinary mutable fact frames, the default importer validates all Arrow
chunks of each Int64 fact column in one native call. It copies values into a
Metal buffer owned by the adapter and packs nullable chunks into one validity bitmap. A new
query takes a fresh snapshot, even when its source is the same DataFrame.
Recognized native exports and inputs that require more memory to pack use the
existing per-chunk importer.
[Mutable fact break-even against PR #13 and stock Polars](bench/results/polars-relational/m4-max-2026-11-06-direct-snapshot.md).

When an incoming fact frame already points into immutable Python `bytes`, pass
those original owners to borrow the fact columns for one synchronous query:

```python
with mapl.prepare_dimension(locations) as dimension:
    totals = dimension.fused_star_agg(sales, import_mode="zero_copy", immutable_owner=owners)
```

The owners can be one `bytes` object or a tuple. They must cover the actual
key and amount buffers, including any validity bitmaps and the full pages
Metal will register. Nullable chunks need byte-aligned validity and zero
unused tail bits. Strict mode rejects ineligible chunks. Use
`import_mode="auto"` for per-chunk snapshot fallback. The default keeps the
ordinary snapshot behavior. Constructing an immutable copy from a mutable
frame has its own cost.
[Break-even including dimension preparation and fact staging](bench/results/polars-relational/m4-max-2026-11-06-zero-copy-facts.md).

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
dtypes. Expressions, lazy queries and other dtypes are outside this experiment.
There is no patching or automatic acceleration of Polars operations.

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
    counts = key.count_where_many([(">", 1), ("<", 4), ("==", 4)])  # (2, 2, 1)
```

`count_where_many` accepts up to 1,024 comparisons and returns a tuple of
Python integers in the supplied order. On Metal a nonempty batch reads the
key in one pass and returns all counts together. Null keys contribute zero.

If a frame already shares its integer key with immutable Python `bytes`,
Metal can import the key directly. One example is an uncompressed Arrow IPC
file already in memory.

```python
import pyarrow as pa

table = pa.ipc.open_file(pa.BufferReader(ipc_bytes)).read_all()
frame = pl.from_arrow(table, rechunk=False)
with mapl.prepare_count_where(frame, "amount", execution="gpu",
                              import_mode="auto", immutable_owner=ipc_bytes) as key:
    counts = key.count_where_many([(">", 0), ("==", 42)])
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

```sh
PYTHONPATH=python python3 -B -m unittest discover -s tests/polars -v
PYTHONPATH=python python3 -B -m bench.polars_poc.selection --rows 1M,4M,16M --repeat 7
PYTHONPATH=python python3 -B -m bench.polars_poc.predicate --rows 16M --density 0.5 --repeat 15
PYTHONPATH=python python3 -B -m bench.polars_poc.filter_count --rows 1M,4M,16M --repeat 15
PYTHONPATH=python python3 -B -m bench.polars_poc.count_where --rows 1M,4M,16M --density 0.5 --repeat 15
PYTHONPATH=python python3 -B -m bench.polars_poc.prepared_count_where --rows 1M,4M,16M --predicates 1,2,3,4,5,6,7,8,10,12,16,24,32,48,64 --repeat 15
PYTHONPATH=python python3 -B -m bench.polars_poc.prepared_count_where --fused --rows 1M,4M,16M --predicates 1,2,4,8,16,32,64,128,256 --repeat 15
PYTHONPATH=python python3 -B -m bench.polars_poc.zero_copy_count_where --rows 1M,4M,16M --repeat 15
PYTHONPATH=python python3 -B -m bench.polars_poc.zero_copy_count_where --rows 1M,4M,16M --predicates 2,3,4,5,6,7,8 --warmup 3 --repeat 31
```

For batches of two through eight predicates, Metal now compares eight keys per
lane using one validity byte. At 16.8M rows and eight predicates on the M4 Max,
this cut zero-copy GPU time from 3.25 to 0.36 ms in a matched sweep. Including
fresh import and readback, the call took 3.22 ms versus 2.88 ms for one Polars
query. Polars led throughout the 2–8 range at 4.2M and 16.8M rows in both
seeded sweeps. The winner at 1.05M rows varied between runs.
[Measurements and input controls](docs/PROGRESS.md#2026-11-06--small-batches-of-fused-integer-predicates)

In the earlier full-range sweep on a 16.8M-row IPC-backed frame, guarded zero-copy Metal first beat a single
Polars query at 12 and 14 predicates in two runs. Registering fresh IPC owners
for the first time put the crossover at 15 for both zero-copy and copying
Metal imports. All three routes used the same four-chunk key. With ordinary
single-chunk input, explicitly freezing the key before borrowing it first won
at a tested size of 24. The normal snapshot first won at 15 in that control.
[Zero-copy sweep](bench/results/polars-poc/m4-max-2026-11-06-zero-copy-count.md),
[first-use control](bench/results/polars-poc/m4-max-2026-11-06-zero-copy-count-fresh.md)
and [ordinary-frame control](bench/results/polars-poc/m4-max-2026-11-06-zero-copy-count-ordinary.md).

With a single-chunk 16.8M-row Int64 key on the M4 Max, the fused batch overtook one
Polars query at nine predicates in the first sweep and ten in the second.
At 64 predicates, the confirmation medians were 3.57 ms on Metal including
the import and 20.04 ms in Polars. At 256 they were 4.23 ms and 84.46 ms.
[Fused benchmark](bench/results/polars-poc/m4-max-2026-11-06-fused-count-many.md)
and [confirmation run](bench/results/polars-poc/m4-max-2026-11-06-fused-count-many-confirmation.md).

For separate scalar calls on the same 16.8M-row key, the initial snapshot took about
2 ms. Prepared Metal overtook successive Polars Series sums at two predicates
in both runs. At 4.2M rows the first win varied between three and five. At
1.05M rows successive Polars sums were faster across the tested sizes.
A single Polars query evaluating all predicates together was faster at every
tested size through 256 predicates.
[Prepared-key sweep](bench/results/polars-poc/m4-max-2026-11-06-prepared-count-where.md),
[confirmation run](bench/results/polars-poc/m4-max-2026-11-06-prepared-count-where-confirmation.md)
and [larger batches](bench/results/polars-poc/m4-max-2026-11-06-prepared-count-where-large-batches.md).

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

## Transparent pandas acceleration (experimental)

`metal_arrow.pandas` speeds up existing pandas code on Arrow-backed dtypes
(`pd.ArrowDtype`, `dtype_backend="pyarrow"`) without changing it:

```python
import metal_arrow.pandas
metal_arrow.pandas.enable()
# unchanged pandas code: df[mask], df.iloc[pos], df.sort_values([...]), reindex, ...
```

`enable()` routes row selection and sorting through four pandas entry points.

- `ArrowExtensionArray.take`
- `ArrowExtensionArray.__getitem__` (Boolean mask only)
- `ArrowExtensionArray.argsort`
- `pandas.core.sorting.lexsort_indexer`

Each patched call checks its input first. A call runs natively only when its
dtype, options and size are supported; otherwise pandas' original code runs.
Native routes support fixed-width numeric, Boolean, temporal and decimal types,
plus dictionary-encoded columns for take and filter. Multi-key sorts with NaN
float keys, string keys or `Categorical` keys keep pandas' own ordering path.

Each call imports foreign inputs afresh so writes through a NumPy or Arrow-pool
alias are visible. Chained operations can reuse the exact live Arrow object
returned by the adapter. Rewrapped or sliced results go through the validating
importer, which can still share eligible native buffers.
`metal_arrow.pandas.status()` reports native calls, fallbacks, residency hits,
unregistered imports and copied bytes. Native errors delegate to pandas unless
`MA_PANDAS_STRICT=1`.

The size thresholds for these four routes come from `bench/pandas_dropin/sweep.py`
and are stored per chip in `python/metal_arrow/pandas/thresholds.json`.
The M4 Max measurements gave the following thresholds.

| Operation | Native from |
|---|---|
| Multi-key sort | 256K rows |
| Take | 2M rows |
| Single-key argsort | 4M rows |
| Series Boolean-mask filter | never (PyArrow was faster at every tested size) |

`MA_PANDAS_MIN_ROWS` overrides all row thresholds. When the frame-level
filter is ineligible, pandas computes positions and can still use the
existing per-column take route.

### Relational pilot for ordinary pandas calls

The pilot hooks into three calls in an ordinary pandas filter, left merge
and grouped sum. The explicit R2 API accepts Arrow tables and lets callers
request each native operation directly. With R3, pandas evaluates the
expression below and the adapter handles the eligible parts. [Explicit R2 operations](#explicit-relational-operations)

```python
selected = fact[fact["amount"] > 0]
joined = selected.merge(dim, on="customer_id", how="left", sort=False)
totals = joined.groupby("region_id", sort=False, dropna=True)["amount"].sum(min_count=0)
```

| Switch | Eligible work | Provisional minimum |
|---|---|---:|
| `frame_filter` | Given an aligned Arrow Boolean Series and a frame of Arrow int64 columns, computes the selected row positions and gathers all columns in one native table call. Pandas evaluates the comparison and keeps the row labels. An all-true mask takes pandas' shallow-copy path. | 1,048,576 frame rows |
| `left_join` | For a left merge on one shared Arrow int64 key with `sort=False`, checks the right keys for uniqueness and computes matching row positions. Pandas assembles the result. Duplicate right keys, including repeated nulls, delegate to pandas. | 262,144 left rows |
| `group_sum` | Sums one Arrow int64 value column by one in-frame Arrow int64 key with `sort=False`, `dropna=True` and `min_count=0`. It skips missing values and preserves first-seen group order and pandas integer overflow behavior. Other aggregations, options or previously factorized groups use pandas. | 262,144 grouped input rows |

R4 stages the relational hooks on **Apple M4 Max with Python 3.13.3, pandas
3.0.5 or 3.1.1, PyArrow 20.0.0 and NumPy 2.5.2**. To try the candidate, set
`MA_PANDAS_R4_PILOT=1` before calling `metal_arrow.pandas.enable()` in a fresh
process. The switch uses the normal row thresholds. Each hook checks its pandas
method signature and native library symbol. Ordinary enablement on pandas
3.0.x retains the previously shipped selection and sorting routes. On
pandas 3.1.1, ordinary enablement delegates to pandas. The published dependency
range stays on pandas 3.0.x. To test 3.1.1, use the isolated checkout described
in the [R4 reproduction instructions](bench/results/pandas-dropin/r4-m4-max-2026-11-06/README.md#reproduction).
`metal_arrow.pandas.status()["relational_hooks"]` shows which hooks installed
and why others were skipped. The same status report includes native calls,
GPU dispatches by route and fallback reasons.

`enable(operations=...)` or `configure(operations=...)` selects the full set
of active switches. For example, to try the grouped sum alongside the four
existing selection and sorting routes, call
`metal_arrow.pandas.enable(operations=["take", "filter", "argsort", "lexsort", "group_sum"])`.
The pilot thresholds are provisional. The M4 Max reports compare the full
expression with stock pandas, disable each route in turn, and track the
release decision separately for each version. [R3 pandas pilot measurements](bench/results/pandas-dropin/r3-m4-max-2026-11-06/README.md) · [R4 qualification](bench/results/pandas-dropin/r4-m4-max-2026-11-06/README.md)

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
sort_values, iloc/loc and frame indexing were run with
`tests/pandas/pandas_suite_plugin.py`. The plugin sets threshold 0 and strict
mode, so every supported call goes native. The patched run gave the same
results as an unpatched run: 31,853 passed, 0 differences, with tens of
thousands of native take, filter and argsort calls. Requires pandas 3.0.x,
because the patches target its internals.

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
