# Metal Arrow

An Arrow-compatible Metal backend in development for pandas, metal-graph and
mlx-geospatial. **S1 is in progress** with an experimental native shared library:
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

## H2O group-by benchmarks on M1 Ultra

Metal Arrow had the lowest median on all ten H2O group-by queries at both 10 million and 100 million rows. The November 6, 2026 suite measured eight queries on merged commit `66f7eaa`. Separate three-engine runs measured Q6 on `a5715b3` and Q9 on `dde5c27`. Times are median wall-clock **milliseconds**, starting with the same prepared pandas frame and ending with a fully materialized pandas result. Bold marks the fastest engine at each size.

| Query | Operation | 10M Metal Arrow | 10M DuckDB | 10M PyArrow | 100M Metal Arrow | 100M DuckDB | 100M PyArrow |
|---|---|---:|---:|---:|---:|---:|---:|
| Q1 | Sum v1 by id1 | **3.22** | 4.77 | 30.73 | **13.91** | 29.33 | 276.69 |
| Q2 | Sum v1 by id1, id2 | **7.40** | 13.74 | 36.79 | **39.31** | 94.64 | 301.13 |
| Q3 | Sum v1 and mean v3 by id3 | **63.82** | 119.52 | 85.70 | **873.87** | 1,377.72 | 1,875.74 |
| Q4 | Mean of v1, v2, v3 by id4 | **8.25** | 10.48 | 30.57 | **61.08** | 74.07 | 266.43 |
| Q5 | Sum of v1, v2, v3 by id6 | **21.08** | 46.50 | 69.36 | **318.64** | 503.05 | 1,598.42 |
| [Q6](bench/results/h2o-q6-pandas-m1-ultra-2026-11-06/README.md) | Median and sample std of v3 by id4, id5 | **38.94** | 54.03 | 218.27 | **380.54** | 527.23 | 1,875.99 |
| Q7 | Max v1 − min v2 by id3 | **12.94** | 112.13 | 80.23 | **151.30** | 1,321.46 | 1,826.94 |
| Q8 | Top two v3 by id6 | **8.15** | 63.15 | 130.11 | **83.00** | 804.85 | 2,892.25 |
| [Q9](bench/results/h2o-q9-pandas-m1-ultra-2026-11-06/README.md) | Squared Pearson correlation of v1 and v2 by id2, id4 | **12.70** | 16.14 | 41.52 | **86.01** | 117.16 | 349.25 |
| Q10 | Sum v3 and count rows by all six IDs | **192.78** | 335.03 | 975.58 | **3,503.85** | 4,013.76 | 14,710.61 |

The M1 Ultra had 20 CPU cores, 64 GPU cores and 128 GiB of unified memory. Metal Arrow used its explicit GPU operations with pandas 3.0.5. DuckDB 2.0.0 and PyArrow 23.0.0 each used 20 threads. The timer includes input snapshots or conversion, execution and output construction. Reading the fixture, preparing the shared frame, creating contexts and registering the frame with DuckDB took place before timing.

Each engine ran one warm-up, then eight timed calls per case, six for Q6 and Q9, or four for Q10. Every output was checked against Polars. On Q6, Metal Arrow beat both peers in all six rounds at each size. The three engines returned exactly matching medians across all 10,000 groups. [Q6 results, validation and replay](bench/results/h2o-q6-pandas-m1-ultra-2026-11-06/README.md)

On Q9, one Metal dispatch accumulated the statistics for all 10,000 groups. At 100M rows, Metal Arrow was **1.36× faster than DuckDB** and **4.06× faster than PyArrow** end to end. It finished first in every round at both sizes. All three engines also passed a group-by-group check against an exact-rational reference. [Q9 timings, validation and replay](bench/results/h2o-q9-pandas-m1-ultra-2026-11-06/README.md)

Both Q10 fixtures had one distinct six-key group per input row, so the 100M case also materialized a 100M-row result. Metal Arrow took 3.02–3.92 s and DuckDB took 3.45–5.79 s. Metal Arrow finished ahead of DuckDB in three of four rounds. The H2O join suite is outside the scope of these measurements. [Original eight-query results, validation and replay](bench/results/h2o-merged-m1-ultra-2026-11-06/README.md)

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
