# Metal Arrow

Metal Arrow runs selected operations on Apple Silicon GPUs using Metal. It accepts PyArrow tables, provides an opt-in pandas accelerator, and includes a Polars engine for supported lazy queries. The package also uses native CPU code for operations such as gathering rows.

## Install

Metal Arrow 0.1.2 targets macOS 26 or later on Apple Silicon and requires CPython 3.11 or later. The wheel includes the native library and compiled Metal kernels.

```sh
python -m pip install metal-arrow
```

The distribution name is `metal-arrow` and the Python import name is `metal_arrow`. NumPy, PyArrow and pandas are installed as dependencies.

## What's new in 0.1.2

Use `ma.read_parquet` to select columns and filter rows from a local Parquet file. This release also improves query planning, joins and grouped aggregations.

```python
import metal_arrow as ma

orders = ma.read_parquet("orders.parquet", ["order_id", "amount"], filter=ma.col("amount") > 0)
```

The wheel reads Parquet through PyArrow. The optional native reader and the fused TPC-H benchmark plans require a [local build against your installed PyArrow libraries](https://github.com/tabulai/metal-arrow#direct-parquet-reads).

## Sort a PyArrow table on the GPU

```python
import pyarrow as pa
import metal_arrow as ma

table = pa.table({"x": [3, 1, 2]})
result = ma.from_arrow(table).sort_by("x", execution="gpu").to_arrow()
print(result.to_pydict())  # {'x': [1, 2, 3]}
```

## Enable the dataframe integrations

For pandas, call `import metal_arrow.pandas as mp` and then `mp.install()` before running ordinary dataframe code. Eligible operations run through the accelerator. Other operations follow the normal pandas path.

For Polars, install `python -m pip install 'metal-arrow[polars-engine]'`. This extra selects Polars 1.44.2. Use `from metal_arrow.polars import MetalEngine` and pass `engine=MetalEngine()` to a lazy query's `collect()` method. Supported queries include filtering orders, joining customers, and summing revenue by region.
