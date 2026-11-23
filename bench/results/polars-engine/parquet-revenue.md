# Revenue by region from local Parquet on the M4 Max

Both queries read orders and customers with `pl.scan_parquet`, keep orders
with a positive amount, left-join on customer ID, and sum revenue by region.
The second query also counts the contributing orders with `pl.len()`. Both
return a sorted Polars DataFrame with the null-region group last.

On the M4 Max, stock Polars won every first-use pair. After a warm-up on
different files, Metal took about 33 ms per query and won every pair.

| Query | Collection | Stock Polars | MetalEngine | Paired stock / Metal | Metal wins |
| --- | --- | ---: | ---: | ---: | ---: |
| Revenue | First use | 82.25 ms | 143.04 ms | 0.58× | 0/5 |
| Revenue | Repeat on fresh files | 75.33 ms | 33.07 ms | 2.28× | 5/5 |
| Order count and revenue | First use | 81.84 ms | 144.70 ms | 0.56× | 0/5 |
| Order count and revenue | Repeat on fresh files | 77.52 ms | 33.35 ms | 2.33× | 5/5 |

Times are medians across five blocks. Each ratio is the median of the five
within-block stock/Metal ratios. All 20 timed Metal collections and all
10 Metal warm-ups recorded two physical GPU dispatches each. The report
contains every timing, file fingerprint, ordered result digest, and dispatch
count. [Raw measurements (compressed JSON)](m4-max-2026-11-23-parquet-revenue.json.gz)

The November 23, 2026 run used an Apple M4 Max with 16 CPU cores, 40 GPU
cores and 128 GiB of unified memory, running macOS 26.6.2. Polars 1.44.2
used 16 threads with Python 3.13.3, NumPy 2.5.2, and PyArrow 20.0.0.
[Source commit used for timing](https://github.com/tabulai/metal-arrow/commit/97edd3d648d648833354a582f407f9f7d26274a5)

## What was timed

Each file pair contains 16,777,216 orders and 2,097,152 customers. Each
table has four columns, Zstandard compression and statistics for every
262,144-row group. Every fourth fact row group contains only null or
nonpositive amounts. The other groups mix qualifying and excluded rows.
Inputs include orders whose customer is absent from the dimension.

Each timed query ran in a fresh Python process with Polars already imported.
The clock started before building either scan and stopped when the sorted
DataFrame returned. It included Parquet reading and decoding, the filter,
join, aggregation, and sort. On first use it also included the Metal adapter
import and native initialization. For a repeat, the worker first ran one
untimed query on a separate, same-sized file pair, then built new scans on
the timed pair. Stock workers used ordinary `.collect()`.

The runner scheduled five adjacent stock/Metal pairs in random order per
query and regime. Each pair used byte-identical files, with different seeds
across blocks. Before each worker started, the parent read and hashed the
files to prime the shared OS page cache, with the timed pair read last.
These timings cover a primed filesystem cache. Fixture generation, process
launch, and output verification were outside the timer.

## What the readers did

In separate verbose collections on the first timed file pair, both engines
read only `customer_id` and `amount` from orders and `customer_id` and
`region_id` from customers. The orders reader skipped 16 of 64 row groups.
The following lines came from the revenue-only Metal run. The stock run and
both order-count runs reported the same projections and pruning.

```text
[ParquetFileReader]: project: 2 / 4, pre_slice: None, resolved_pre_slice: None, row_index: None, predicate: None
[ParquetFileReader]: project: 2 / 4, pre_slice: None, resolved_pre_slice: None, row_index: None, predicate: Some("<predicate>")
[ParquetFileReader]: Predicate pushdown: reading 48 / 64 row groups
```

Polars handled the reads and applied the predicate before Metal received the
frames. Each timed result and each warm-up matched an independent PyArrow
and NumPy calculation on the corresponding files, including column types,
counts, revenue totals, and null-region ordering. The regression tests also
exercise projection and pruning across multiple files and honor disabled
Parquet statistics. [Parquet engine tests](../../../tests/polars/test_engine_parquet.py)

## Reproduce

From the repository root on a Metal-capable Mac, run the following commands
in a Python environment. The default fixture uses about 1.5 GiB of local
storage.

```sh
python -m pip install '.[polars-engine]' 'numpy==2.5.2' 'pyarrow==20.0.0'
cmake --preset metal
cmake --build --preset metal
python -B -m bench.polars_relational.parquet_revenue_fixture \
  --directory .build/parquet-revenue-inputs
python -B -m bench.polars_relational.parquet_revenue \
  --directory .build/parquet-revenue-inputs --library .build/s1/libmetalarrow.dylib \
  --out .build/parquet-revenue.json.gz
python -B -m bench.polars_relational.parquet_revenue_verify .build/parquet-revenue.json.gz
```

To verify the published run directly, pass
`bench/results/polars-engine/m4-max-2026-11-23-parquet-revenue.json.gz` to
the verifier. For the query and supported scan options, see the
[engine guide](../../../docs/polars-engine.md#scan-revenue-from-parquet).
