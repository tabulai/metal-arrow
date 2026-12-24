# Metal Arrow

Metal Arrow runs selected operations on Apple Silicon GPUs using Metal. It accepts PyArrow tables, provides an opt-in pandas accelerator, and includes a Polars engine for supported lazy queries. The package also uses native CPU code for operations such as gathering rows.

## Install

Metal Arrow 0.1.3 targets macOS 26 or later on Apple Silicon and requires CPython 3.11 or later. The wheel includes the native library, compiled Metal kernels and a Parquet reader built for PyArrow 27.

```sh
python -m pip install metal-arrow
```

The distribution name is `metal-arrow` and the Python import name is `metal_arrow`. NumPy, PyArrow and pandas are installed as dependencies.

## Native Parquet reads in 0.1.3

Use `ma.read_parquet` to select columns and filter rows from a local file. With PyArrow 27, eligible reads use the native reader automatically. It decodes Snappy and Zstd pages, including multiple pages per column chunk, and can convert fixed-length decimals directly to integer cents.

```sh
python -m pip install 'metal-arrow[native-parquet]'
```

```python
import metal_arrow as ma
from metal_arrow import parquet as mp

print(mp.native_available())
orders = ma.read_parquet(
    "orders.parquet", ["order_id", "amount"],
    transforms={"amount": mp.unscaled(2)},  # DECIMAL(15, 2) to cents
    filter=ma.col("amount") > 0,
)
```

The extra selects a compatible PyArrow version. The standard install supports PyArrow 20 and newer. With a different Arrow C++ ABI, or for unsupported projections such as columns containing nulls, reads fall back to PyArrow. Use `engine="native"` to require native execution. For potentially damaged files, use `engine="pyarrow"`. See [direct Parquet reads](https://github.com/tabulai/metal-arrow#direct-parquet-reads) for supported types and build instructions.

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
