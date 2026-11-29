# Metal Arrow

Metal Arrow runs selected operations on Apple Silicon GPUs using Metal. It accepts PyArrow tables, provides an opt-in pandas accelerator, and includes a Polars engine for supported lazy queries. The package also uses native CPU code for operations such as gathering rows.

## Install

The first development wheel targets macOS 26 or later on Apple Silicon and requires CPython 3.11 or later. It was tested on CPython 3.11, 3.12 and 3.13. The wheel includes the native library and compiled Metal kernels.

```sh
python -m pip install --pre metal-arrow
```

The distribution name is `metal-arrow` and the Python import name is `metal_arrow`. NumPy, PyArrow and pandas are installed as dependencies.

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

For Polars, install `python -m pip install --pre 'metal-arrow[polars-engine]'`. This extra selects Polars 1.44.2. Use `from metal_arrow.polars import MetalEngine` and pass `engine=MetalEngine()` to a lazy query's `collect()` method. Supported queries include filtering orders, joining customers, and summing revenue by region.
