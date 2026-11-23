# Run a Polars lazy query with Metal

`MetalEngine` lets a program keep its Polars expressions and select Metal at
`LazyFrame.collect()`. The first supported query enriches transactions from a
customer table and computes totals by region. It returns an ordinary Polars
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
    .agg(
        pl.len().alias("rows"),
        pl.col("amount").count().alias("valid"),
        pl.col("amount").sum().alias("revenue"),
    )
    .sort("region_id", nulls_last=True)
)

engine = MetalEngine()
result = query.collect(engine=engine)
assert result.rows() == [(7, 2, 2, 18), (None, 1, 1, 5)]
print(engine.last_execution)
```

After a synchronous `collect()`, `engine.last_execution["backend"]` is
`"metal"` or `"polars"`, and `engine.last_execution["reason"]` explains the
choice. A `"metal"` report means the fused filter, join and aggregation ran
on Metal. Polars sorts the grouped result and enforces join validation.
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

The engine examines the optimized plan on Polars 1.44.2. It can submit the
following operations together:

1. Start from two in-memory DataFrames. Filter the fact table on an `Int64`
   measure strictly greater than an integer literal.
2. Left-join one equally named `Int64` key from each table. The dimension's
   non-null keys must be unique. Use the default Polars null-key behavior.
3. Group by the dimension's `Int64` region. In order, calculate the row
   count, the non-null count of the filtered measure, and its sum.
4. Sort by region ascending with nulls last.

An unmatched sale contributes to the null-region group. A null amount fails
the filter. A left join with duplicate dimension keys goes through Polars so
all matching rows participate. Other plans, including file scans, different
aggregates, and descending sorts, also go through Polars. If the machine has
no usable Metal device the query can run through Polars.

The fused operation imports the projected input columns. To time the calling
application, include input preparation, `collect()`, and any output conversion
it requires. This opt-in engine has no minimum row count, so GPU setup can
cost more than a small query saves. On the 40-core M4 Max, the 16M-row
in-memory star query ran 2.07× faster than stock Polars on first use and
7.33× faster after one warm-up. Both figures are median paired speedups over
five blocks. The report also covers real-data correctness and upstream Polars
conformance. [Engine qualification](../bench/results/polars-engine/README.md) · [Direct fused operation benchmark](../bench/results/polars-relational/m4-max-2026-11-06-fused-import.md)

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

## Using pandas in the same program

Pandas has its own opt-in adapter for ordinary frame and Series operations:

```python
import metal_arrow.pandas as metal_pandas

metal_pandas.enable()
# Run the existing pandas code.
print(metal_pandas.status())
```

On pandas 3.0.x the adapter accelerates eligible selection and sorting of
Arrow-backed data. Existing NumPy-backed inputs keep their original dtypes.
Filter, left merge, and grouped sum on Arrow-backed inputs are available as a
separate relational pilot on specific M4 Max dependency versions. See the
[pandas activation and compatibility guide](../README.md#transparent-pandas-acceleration-experimental).
