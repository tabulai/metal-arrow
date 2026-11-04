# metal_arrow.pandas drop-in pipeline — Apple M4 Max

filter → two-key sort → iloc sample → sort by timestamp → head(1000), Arrow-backed dtypes.
Median wall ms over the measured calls, conversions included.

| Rows | pandas ms | patched cold ms | patched warm ms | cold speedup | warm speedup |
|---:|---:|---:|---:|---:|---:|
| 1M | 86.8 | 36.2 | 35.7 | 2.40× | 2.43× |
| 4M | 366.8 | 184.9 | 141.8 | 1.98× | 2.59× |
| 16M | 2054.1 | 739.1 | 585.6 | 2.78× | 3.51× |
| 64M | 13853.6 | 1824.4 | 1105.1 | 7.59× | 12.54× |

pandas 3.0.5, PyArrow 20.0.0, NumPy 2.5.2, Python 3.13.3, macOS 26.6.2, git 4ffc9f1bc523 (dirty). 5 measured calls after one warmup per route; outputs checked equal first.
