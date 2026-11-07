# H2O Q6 on the M1 Ultra

Metal Arrow returned the exact median and sample standard deviation of `v3` for each `(id4, id5)` pair in **38.94 ms at 10M rows** and **380.54 ms at 100M**. Both inputs produced 10,000 groups. The times include the work from a prepared pandas frame through a complete pandas result. [Upstream Q6 definition](https://github.com/duckdblabs/db-benchmark/blob/2f05a6fca95116ab65e9cf8af53f9dc144a8023f/polars/groupby-polars.py#L171-L175)

| Rows | Metal Arrow | DuckDB | PyArrow | DuckDB / Metal | PyArrow / Metal |
|---|---:|---:|---:|---:|---:|
| [10M](10m.json) | **38.94 ms** | 54.03 ms | 218.27 ms | 1.39× | 5.61× |
| [100M](100m.json) | **380.54 ms** | 527.23 ms | 1,875.99 ms | 1.39× | 4.93× |

Each entry is a median of six timed calls. Metal Arrow finished first in all six rounds at each size. Its 100M calls ranged from 325.36 to 390.34 ms, compared with 497.45–600.97 ms in DuckDB and 1,765.21–2,022.50 ms in PyArrow. [100M round-by-round results](100m.json)

## How the three engines ran Q6

- **Metal Arrow** took fresh snapshots of the two int32 keys and the float64 measure. For the bounded key pairs in Q6, the GPU packed the keys, recorded the first input position of each pair, and carried the measure through a stable radix sort. A native CPU reducer selected the middle value or middle pair and computed the sample standard deviation using shifted, compensated sums. Groups ran in parallel. The public pandas API restores first-appearance order. Every measured call snapshotted 16 bytes per input row and issued 13 GPU dispatches. Median GPU command-buffer time was 13.73 ms at 10M and 148.92 ms at 100M. [GPU grouping](../../../src/runtime/group_layout.cpp) · [Native statistics](../../../src/cpu/segment_stats.cpp)
- **DuckDB** scanned the same registered frame, grouped by both keys, ran `median(v3)` and `stddev_samp(v3)`, and materialized the full result with `.df()`. The recorded query plan confirms the pandas scan. [10M query plan and timings](10m.json)
- **PyArrow** converted the pandas frame to a table and computed each group's value list and sample standard deviation in one threaded aggregation. PyArrow 23 offers an approximate grouped median, so this comparison applied its exact linear quantile kernel to each group's list. The grouping used 20 compute threads. The per-list quantile stage used two workers at 10M and eight at 100M. Conversion back to pandas was timed. [Three-engine harness](../../h2o_q6_pandas.py)

An earlier implementation sorted group keys on the GPU and passed row positions to the CPU reducer. Its median was 64.67 ms at 10M and 697.32 ms at 100M. Moving the values with the keys reduced the median by 40% and 45%, respectively, across the two runs. The earlier path remains available for inputs such as negative keys or sparse key domains. A separate untimed comparison on both fixtures returned the same key order, dtypes and bit-identical float64 results on both paths. [Earlier 10M run](segmented/10m.json) · [Earlier 100M run](segmented/100m.json)

## Measurement and validation

The November 6, 2026 run used a Mac Studio with an Apple M1 Ultra, 20 CPU cores, 64 GPU cores and 128 GiB unified memory, running macOS 26.5.1. Python 3.14.2 used pandas 3.0.5, NumPy 2.3.5, DuckDB 2.0.0 and PyArrow 23.0.0. The two unsorted, no-missing-value fixtures were checked against the SHA-256 digests from the previous full suite. [Input recipe](../../h2o_input.py) · [Previous suite](../h2o-merged-m1-ultra-2026-11-06/README.md)

Each size ran in a separate process. The engines each got one warm-up, then ran once in each of all six possible engine orders. File reads, building the common pandas frame, creating the native and DuckDB contexts, registering the frame with DuckDB, and checking outputs occurred outside the timer. Input conversion or snapshots, query execution, and constructing the pandas result were timed. The JSON files include the individual warm-ups, timings, setup costs, source and library hashes, and input and output dtypes.

All 42 warm-up and timed results matched the independent Polars 1.40.0 reference across all 10,000 groups. Both keys and the median matched exactly. The largest absolute differences in sample standard deviation were 5.33 × 10⁻¹⁴ at 10M and 1.53 × 10⁻¹³ at 100M, within the relative and absolute tolerances of 10⁻¹¹. [10M reference](10m-polars.feather) · [100M reference](100m-polars.feather)

## Replay

The measured commit was `a5715b3b3533f04426f32ba4d09855c3c715a729`. Use the versions above, set `PY` to that Python interpreter, `DATA` to the directory with the canonical Feather fixtures and `OUT` to a fresh results directory. The harness verifies the loaded library, fixture hashes, GPU work and final outputs.

```bash
cmake -S . -B .build/q6 -DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build .build/q6 --target macore -j 8
export PYTHONPATH="$PWD/python" MA_MEMORY_LIMIT=51539607552
for tier in 10m 100m; do
  if [[ "$tier" == 10m ]]; then scale=1e7; else scale=1e8; fi
  "$PY" -B -m bench.h2o_q6_pandas --tier "$tier" \
    --input "$DATA/G1_${scale}_1e2_0_0.feather" --library "$PWD/.build/q6/libmetalarrow.dylib" \
    --out "$OUT/$tier.json"
done
```
