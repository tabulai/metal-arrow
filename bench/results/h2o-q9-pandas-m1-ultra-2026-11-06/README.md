# H2O Q9 on the M1 Ultra

Q9 computes the squared Pearson correlation of `v1` and `v2` within each observed `(id2, id4)` pair. Metal Arrow finished first in all six rounds at both sizes, including the cost of taking fresh pandas input snapshots and returning a pandas DataFrame. Both fixtures produced 10,000 groups. [Upstream Q9 definition](https://github.com/duckdblabs/db-benchmark/blob/2f05a6fca95116ab65e9cf8af53f9dc144a8023f/polars/groupby-polars.py#L246-L250)

| Rows | Metal Arrow | DuckDB | PyArrow | DuckDB / Metal | PyArrow / Metal |
|---|---:|---:|---:|---:|---:|
| [10M](10m.json) | **12.70 ms** | 16.14 ms | 41.52 ms | 1.27× | 3.27× |
| [100M](100m.json) | **86.01 ms** | 117.16 ms | 349.25 ms | 1.36× | 4.06× |

The table reports median wall-clock times. At 100M, individual calls ranged from 81.44 to 87.72 ms for Metal Arrow, 114.76 to 120.06 ms for DuckDB and 345.29 to 359.13 ms for PyArrow. [100M round-by-round timings](100m.json)

## How the three engines ran Q9

- **Metal Arrow** imported four columns on every call, totaling 13 bytes per row for one int8 categorical code and three int32 columns. A single Metal dispatch counted rows per key pair, recorded the first row of each group and accumulated five integer sums (`x`, `y`, `x²`, `xy`, `y²`). The CPU used wide integer arithmetic to compute the centered terms, divided in float64 and returned groups in order of first appearance. Median GPU command-buffer time was 6.94 ms at 10M and 60.21 ms at 100M. [Metal kernel](../../../src/kernels/group_correlation.metal) · [Native reducer](../../../src/runtime/group_correlation.cpp)
- **DuckDB** scanned the same registered pandas frame, calculated `power(corr(v1, v2), 2)` grouped by the two keys and materialized the result with `.df()`. The recorded plans confirm a pandas scan. [Query and plan](100m.json)
- **PyArrow** converted the pandas frame to a table and ran a threaded Acero plan over zero-copy batches of up to 32,768 rows. A single hash group-by computed the count and five integer sums. A final projection centered the moments, computed R² and returned the result to pandas. The harness checked the input bounds to ensure that the products and centered integer terms fit their types on both fixtures. [Three-engine harness](../../h2o_q9_pandas.py)

## Measurement and validation

The November 6, 2026 run used a Mac Studio with an Apple M1 Ultra, 20 CPU cores, 64 GPU cores and 128 GiB of unified memory on macOS 26.5.1. The environment used Python 3.14.2, pandas 3.0.5, NumPy 2.3.5, DuckDB 2.0.0 and PyArrow 23.0.0. Both CPU engines used 20 threads. The unsorted, no-missing-value Feather inputs matched the SHA-256 digests from the earlier suite. [Input recipe](../../h2o_input.py) · [Earlier suite](../h2o-merged-m1-ultra-2026-11-06/README.md)

Each size ran in its own process with one warm-up per engine, followed by six rounds covering all permutations of engine order. Each timed call started with the same prepared pandas frame and ended with a fully materialized pandas result. Reading the fixture, preparing the common frame, creating contexts, registering the frame with DuckDB and validating the results happened outside the timer.

All 42 warm-up and timed outputs matched Polars 1.40.0 on group keys, row counts and squared correlations within tolerance. Each result also passed comparison with an exact-rational R² computed from integer moments and rounded to float64. At 10M, Metal matched that rounded value in every group. At 100M, its largest absolute R² difference was 2.17 × 10⁻¹⁹. Validation compared the square roots of R² with relative tolerance 10⁻¹¹ and absolute tolerance 2 × 10⁻¹⁴ to preserve sensitivity near zero. The reference files contain both Polars and exact-rational values for every group. [10M reference](10m-polars.feather) · [100M reference](100m-polars.feather)

## Replay

The measured implementation was `dde5c27acf96bbe0a9af747dae2050a7804716b4`. With the versions above, set `PY` to the Python interpreter, `DATA` to the directory containing the canonical fixtures and `OUT` to a fresh results directory. The JSON receipts include individual timings, setup costs, GPU and import counters, validation errors and source and binary hashes.

```bash
cmake -S . -B .build/q9 -DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build .build/q9 --target macore -j 8
export PYTHONPATH="$PWD/python" MA_MEMORY_LIMIT=51539607552
for tier in 10m 100m; do
  if [[ "$tier" == 10m ]]; then scale=1e7; else scale=1e8; fi
  "$PY" -B -m bench.h2o_q9_pandas --tier "$tier" \
    --input "$DATA/G1_${scale}_1e2_0_0.feather" --library "$PWD/.build/q9/libmetalarrow.dylib" \
    --out "$OUT/$tier.json"
done
```
