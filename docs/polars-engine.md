# Run a Polars lazy query with Metal

`MetalEngine` lets a program keep its Polars expressions and select Metal at
`LazyFrame.collect()`. The first supported query enriches transactions from a
customer table and computes totals by region. Polars executes whatever the
query does with those totals afterwards. The result is an ordinary Polars
DataFrame. Install the engine's supported Polars version from this checkout:

```sh
python -m pip install '.[polars-engine]'
```

## Use it for one query

```python
import polars as pl
from metal_arrow.polars import MetalEngine

sales = pl.DataFrame({"customer_id": [1, 2, 2, 3], "amount": [8, 10, -1, 5]})
customers = pl.DataFrame({"customer_id": [1, 2], "region_id": [7, 7]})

query = (
    sales.lazy()
    .filter(pl.col("amount") > 0)
    .join(customers.lazy(), on="customer_id", how="left")
    .group_by("region_id")
    .agg(pl.col("amount").sum().alias("revenue"))
    .sort("region_id", nulls_last=True)
)

engine = MetalEngine()
result = query.collect(engine=engine)
assert result.rows() == [(7, 18), (None, 5)]
print(engine.last_execution)
```

To include the number of orders contributing to each region's revenue, use
`.agg(pl.len().alias("orders"), pl.col("amount").sum().alias("revenue"))`.
For these inputs the rows are `[(7, 2, 18), (None, 1, 5)]`. You can put
revenue first or give either aggregate a different name.

## Continue after the aggregation

The query does not have to end with that sort. Metal computes the totals by
region, and Polars runs every later step on them:

```python
top_regions = (
    sales.lazy()
    .filter(pl.col("amount") > 0)
    .join(customers.lazy(), on="customer_id", how="left")
    .group_by("region_id")
    .agg(pl.len().alias("orders"), pl.col("amount").sum().alias("revenue"))
    .with_columns((pl.col("revenue") / pl.col("orders")).alias("average_order"))
    .filter(pl.col("revenue") > 4)
    .sort("revenue", descending=True)
    .head(10)
)
result = top_regions.collect(engine=engine)
assert result.rows() == [(7, 2, 18, 9.0), (None, 1, 5, 5.0)]
assert engine.last_execution["backend"] == "metal"
```

With in-memory frames, the query can end at the aggregation or continue
with these steps in any combination:

- `sort` by region or by an aggregate, in either direction and null order,
  also with `head`, `tail`, `slice` or `top_k`
- `with_columns`, `filter` on an aggregate, `select`, `rename`, `drop`,
  `unique` and `with_row_index`
- `map_batches` and a second `group_by`

Polars' optimizer moves two kinds of later steps into the aggregation or
below it: a `filter` on the region column, and a `select` or `drop` that
discards the sum. Polars then executes the whole query.

Polars does not define the row order of a `group_by`. Sort the result when
the order matters. Without a sort, and among rows with equal sort keys, the
rows can arrive in a different order than stock Polars returns them. A
`head(n)` without a sort keeps `n` regions, which need not be the ones stock
Polars keeps. Polars also drops `maintain_order=True` from this `group_by`,
because the default join before it has no defined row order.

## Scan revenue from Parquet

Use ordinary `pl.scan_parquet` calls for the orders and customers. This
example reads local files and counts the orders contributing to each sum.
For revenue alone, use `.agg(pl.col("amount").sum().alias("revenue"))`.

```python
sales = pl.scan_parquet("sales/*.parquet")
customers = pl.scan_parquet("customers/*.parquet")
query = (
    sales.filter(pl.col("amount") > 0)
    .join(customers, on="customer_id", how="left")
    .group_by("region_id")
    .agg(pl.len().alias("orders"), pl.col("amount").sum().alias("revenue"))
    .sort("region_id", nulls_last=True)
)
result = query.collect(engine=engine)
```

Polars reads the join key and one value column from each source. It applies
the amount predicate in the fact scan and can skip row groups using their
Parquet statistics. Metal receives the projected frames for the join and
grouped aggregation.

Use a local path, a list of local paths, or a glob for each table. A
Parquet query runs on Metal only when it ends with this ascending,
nulls-last sort by region. Polars executes Parquet queries with any other
ending, mixed file/in-memory joins, Hive partition columns, and scans with
a row index or a row limit.

On the M4 Max at 16,777,216 fact rows, stock Polars was faster on first use.
After warming the engine on separate Parquet files, the paired speedups
were 2.28× for revenue and 2.33× with order count.
[End-to-end Parquet benchmark](../bench/results/polars-engine/parquet-revenue.md)

## Check execution or set engine affinity

After a synchronous `collect()`, `engine.last_execution["backend"]` is
`"metal"` or `"polars"`, and `engine.last_execution["reason"]` explains the
choice. A `"metal"` report means the fused operation ran on Metal. Polars
executes the steps after the aggregation and enforces join validation. The
reason says so when Polars executed later steps.
The report describes the most recent synchronous collection on the calling
thread. Before its first collection, the value is `None`.

In a notebook or script that already uses plain `.collect()`, set the
preference once before running the existing queries:

```python
pl.Config.set_engine_affinity(engine)
try:
    result = query.collect()
finally:
    pl.Config.set_engine_affinity(None)
```

Eager calls such as `sales.join(customers, ...)` continue to use Polars.
Polars also handles asynchronous, batch, and sink operations. Use the engine
object for Metal. Polars reserves the string `"gpu"` for its cuDF integration.

## Which queries run on Metal?

The engine examines the optimized plan on Polars 1.44.2. Starting at the
end of the query, it looks past steps that have a single input until it
reaches a grouped aggregation. It can submit the following operations
together:

1. Start from two in-memory DataFrames or, for the revenue queries, two
   local Parquet scans. Filter the fact table on an `Int64` measure strictly
   greater than an integer literal.
2. Left-join one equally named `Int64` key from each table. The dimension's
   non-null keys must be unique. Use the default Polars null-key behavior.
3. Group by the dimension's `Int64` region and sum the filtered measure.
   Optionally include the row count (`pl.len()`) in either column order.
   In-memory inputs also support the original three-aggregate form with
   row count, non-null measure count, and measure sum in that order.
4. Finish with any steps that take the aggregation as their only input.
   Polars executes them on the Metal result. With Parquet inputs, the only
   such step is a sort by region, ascending with nulls last.

An unmatched sale contributes to the null-region group. A null amount fails
the filter. A left join with duplicate dimension keys goes through Polars so
all matching rows participate. Other plans, including CSV scans and
different aggregates, also go through Polars. So do queries that join or
concatenate the totals with another frame. If the machine has no usable
Metal device the query can run through Polars.

A join's `validate=` setting behaves as it does on stock Polars. The engine
checks it by running the original join on a few stand-in rows. A query that
fails validation raises the same error, before any later step runs.

The engine plans a query once when it ends at the aggregation, at a
`head`, `tail` or `slice` without a sort, or at
`.sort("region_id", nulls_last=True)`. When Polars has other steps to
execute after the aggregation, the engine plans the query twice: once for
the validation check and once to run the later steps on the Metal result.
Those steps execute once, on the real totals. Anything that Polars
evaluates during planning runs in both passes, for example a function
passed to `pipe_with_schema`, and the later steps come from the second
plan. Such a function should return the same plan each time. If it must
run only once, collect that query with `engine="in-memory"`.

Polars also executes the whole query in these cases:

- `POLARS_PANIC_ON_ERR=1` is set when the query is collected. The
  validation check can end in a Polars error that the engine catches, and
  this debugging switch turns every Polars error into a panic.
- `LazyFrame.profile()`. It runs Polars' own profiler and never calls the
  engine, so the timings describe stock execution.
- The engine cannot inspect the plan. Polars does not expose every plan
  node and expression to Python. An unexposed part, or an error while the
  engine matches the plan, sends the query to Polars instead of failing it,
  and `last_execution["reason"]` names the cause.

The fused operation imports the projected input columns. To time the calling
application, include input preparation, `collect()`, and any output conversion
it requires. This opt-in engine has no minimum row count, so GPU setup can
cost more than a small query saves. On the M4 Max with 16M fact rows, the
paired speedups over stock Polars were 1.02× on first use and 4.93× after
one warm-up on the same frames for revenue alone. With order count included
they were 1.03× and 5.02×. These benchmarks, and the others in this guide,
timed queries that end with the nulls-last sort by region. Other endings add
the second planning pass and the time Polars spends on the later steps.
[Timings and reproduction commands](../bench/results/polars-engine/README.md)

For applications that load new data for each query, a separate M4 Max
sweep warmed the engine on different fact and dimension frames. Both queries
consistently favored Metal at 262,144 rows on fresh repeats. First use
crossed over around 16 million rows. [Per-query crossover sizes and win counts](../bench/results/polars-engine/revenue-size-sweep.md)

Run the local engine comparisons from the checkout with Polars 1.44.2 installed.

```sh
PYTHONPATH=python python -m unittest discover -s tests/polars -p 'test_engine*.py' -v
```

On a Mac with a Metal device, compare the default Polars engine, the explicit
fused call, and the unchanged lazy query with `MetalEngine`. Use Python with
Polars 1.44.2 and the native library built from the same checkout:

```sh
python -B -m bench.polars_relational.baseline \
  --workloads star --modes lazy fused engine --size 16M --blocks 5 \
  --library .build/s1/libmetalarrow.dylib --out .build/polars-engine-benchmark.json
```

Each mode uses the same materialized inputs and checks its result against an
independent oracle. The first-use measurement includes engine initialization.
The repeat measurement reuses the engine and source frames after one untimed
collection. For the engine mode, the benchmark requires both a Metal execution
report and an increase in the native GPU dispatch count.

Metal builds can precompile the dense dimension lookup and fused aggregation
with Xcode’s `metal-tt`. The build and wheel place
`metal_arrow_pipelines.metalarc` beside `libmetalarrow.dylib`. The runtime
uses the embedded Metal library when the archive is absent or has no matching
entry for the device. Set the CMake option `MA_ENABLE_PIPELINE_ARCHIVE=OFF` to
build with runtime pipeline compilation only.
