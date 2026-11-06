# H2O Q1, Q4 and Q5 from pandas on the M1 Ultra

On 100 million rows with pandas 3.0.5, Metal Arrow returned the categorical sum (Q1) in **11.81 ms**, the three grouped means (Q4) in **45.17 ms**, and the three grouped sums (Q5) in **310.64 ms**. DuckDB took 30.92, 74.92 and 496.33 ms respectively.

Median wall-clock milliseconds from a prepared pandas frame through a complete pandas result. Speedups divide each comparator’s median by the candidate median. The last column counts individual rounds where the candidate beat DuckDB.

| Query / raw samples | Rows | Previous Metal | Candidate Metal | DuckDB | PyArrow | vs previous | vs DuckDB | vs PyArrow | Wins vs DuckDB |
|---|---|---|---|---|---|---|---|---|---|
| [Q1](q1-10m.json) | 10M | 8.65 | 3.17 | 5.05 | 30.89 | 2.731× | 1.595× | 9.755× | 8/8 |
| [Q4](q4-10m.json) | 10M | 27.13 | 8.16 | 10.06 | 30.27 | 3.325× | 1.233× | 3.710× | 8/8 |
| [Q5](q5-10m.json) | 10M | 66.13 | 21.83 | 46.67 | 67.76 | 3.029× | 2.138× | 3.104× | 8/8 |
| [Q1](q1-100m.json) | 100M | 47.39 | 11.81 | 30.92 | 275.46 | 4.014× | 2.619× | 23.328× | 8/8 |
| [Q4](q4-100m.json) | 100M | 196.65 | 45.17 | 74.92 | 268.66 | 4.354× | 1.659× | 5.948× | 8/8 |
| [Q5](q5-100m.json) | 100M | 1,004.11 | 310.64 | 496.33 | 1,619.70 | 3.232× | 1.598× | 5.214× | 8/8 |

Metal Arrow finished ahead of its previous implementation, DuckDB and PyArrow in all 48 paired rounds. All 216 timed and warm-up results passed full verification. A separate untimed comparison of the two Metal implementations matched every output row and column in the same order, with identical pandas dtypes and index. All three Q4 means and the Q5 float64 sums were bit-for-bit identical. [Output equivalence checks](previous-output-equivalence.json)

## Dispatch and variability

| Query | Rows | Previous dispatches | Previous GPU ms | Candidate dispatches | Candidate GPU ms | Candidate wall range (ms) | DuckDB wall range (ms) |
|---|---|---|---|---|---|---|---|
| Q1 | 10M | 1 | 5.07 | 1 | 0.23 | 2.88–4.46 | 4.95–5.39 |
| Q4 | 10M | 57 | 7.26 | 2 | 0.75 | 7.56–9.00 | 9.46–10.37 |
| Q5 | 10M | 49 | 36.12 | 6 | 12.59 | 20.95–22.70 | 43.14–49.67 |
| Q1 | 100M | 1 | 35.51 | 1 | 1.32 | 10.67–13.88 | 29.00–32.90 |
| Q4 | 100M | 63 | 73.79 | 2 | 4.04 | 41.29–72.89 | 70.78–81.28 |
| Q5 | 100M | 49 | 610.05 | 6 | 184.07 | 299.87–365.53 | 484.57–580.60 |

GPU milliseconds are medians of the execution times reported by Metal command buffers. Host conversion, synchronization and pandas output also contribute to wall-clock time.

The measured candidate source was `35eef460ebf83480e6031f28054337d3b2549501`. Its native SHA-256 was `6e0d5967c66f965daf6313d46ce73408925722d8b8f457d827d7790f6533fe7e`. The baseline native SHA-256 was `77bb60fbf78ea611305d5682d08e867305461ce54cea7bc9b2268a4bc54fbc4e`.

## Measurement

Each query starts from an already constructed pandas DataFrame and returns a complete pandas DataFrame. Q1 uses `group_sum` to sum int32 `v1` by the categorical string key `id1`. Q4 uses `group_aggregate` for the means of `v1`, `v2` and `v3` by int32 `id4`. Q5 uses the same API for their sums by int32 `id6`. The two integer measures are int32 and `v3` is float64. Q1 and Q4 return 100 groups at either size. Q5 returns 100,000 groups at 10M rows and one million groups at 100M.

Each Metal arm runs its genuine Python package against its own dylib and native context. Both explicitly request `execution="gpu", output="pandas"`. The previous package comes from `cca2cc2`, the checkout that published the full suite. Its package contents and native image match the prior receipt. The two Metal arms must take fresh input snapshots on every call, totaling 5 bytes per row for Q1 and 20 bytes per row for Q4 and Q5. Query-specific setup and output materialization take place inside each timing. [Full-suite baseline](../h2o-full-pandas-m1-ultra-2026-11-06/README.md)

The previous Q1 path summed one categorical key by passing its codes twice to the two-key operator. The candidate uses a dedicated one-key kernel that reads each code and value, combines sums within GPU threadgroups and merges their totals. For Q4 and Q5 the candidate computes group counts and integer sums together on the GPU. Q4 sums float64 values on the CPU in their original within-group order, using the GPU's per-slice counts. Q5 uses one stable partition by high key bits to keep later CPU float64 reductions local while preserving within-group order. Both retain the existing floating-point reduction order. The Python wrapper orders completed groups by first input position. [Q1 Metal kernel](../../../src/kernels/relational_group.metal) · [Fused GPU and CPU reduction](../../../src/runtime/dense_group_reduce.cpp) · [Float64 accumulation](../../../src/runtime/dense_group_float.hpp)

DuckDB registers the same projected frame once, then groups a fresh scan of that frame and materializes the result with `.df()` on each call. PyArrow converts the frame with `Table.from_pandas`, runs one threaded grouped aggregation per query and converts its result back to pandas. Both CPU engines run with 20 threads. The benchmark excludes reading Feather, building the frame, creating contexts, registering the frame and verifying the finished results.

Each engine has one validated warm-up followed by eight timed calls. Every block of four rounds balances engine position and the immediately preceding engine. Each output is checked against the entire Polars reference. The checker compares all key labels and exact integer values, verifies column dtypes and the pandas RangeIndex, and uses `rtol=atol=1e-11` for float64 aggregates. The JSON files contain every sample and check, the recorded maximum float errors, dispatch counts and input snapshot bytes, along with SHA-256 digests linking the source packages, dylibs, harness, fixture, oracle and original full-suite receipt. [Benchmark harness](../../h2o_suite_pandas.py) · [Full output checks](../../h2o_suite_oracle.py)

## Replay

The host is an Apple M1 Ultra Mac Studio with 20 CPU cores, 64 GPU cores and 128 GiB of unified memory. Use macOS with Metal enabled, Python 3.14.2, pandas 3.0.5, NumPy 2.3.5, PyArrow 23.0.0, DuckDB 2.0.0 and Polars 1.40.0. Build the baseline and candidate dylibs with `-DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo`. Generate the canonical unsorted, no-NA H2O K=100 Feather fixtures and the Q1/Q4/Q5 Polars references using the prior suite’s recipe. [Fixture recipe](../../h2o_input.py) · [Oracle replay](../h2o-full-pandas-m1-ultra-2026-11-06/README.md)

From the candidate checkout in Bash, set `PY` to the benchmark interpreter, `BASELINE` to a clean detached checkout of `cca2cc2`, `BASE_LIB` and `LIB` to the respective dylibs, `DATA` and `CHECKS` to the input and reference directories, and `OUT` to a new directory. The default check pins the measured baseline binary. For a verified rebuild from the same baseline source, set `BASE_LIB_SHA256` to its digest.

```bash
export PYTHONPATH="$PWD/python" MA_MEMORY_LIMIT=51539607552
mkdir -p "$OUT"
flags=()
if [[ -n "${BASE_LIB_SHA256:-}" ]]; then flags=(--baseline-sha256 "$BASE_LIB_SHA256"); fi
for tier in 10m 100m; do
  if [[ "$tier" == 10m ]]; then scale=1e7; else scale=1e8; fi
  for query in q1 q4 q5; do
    "$PY" -B -m bench.h2o_suite_pandas --comparison fused-q1-q4-q5 \
      --query "$query" --tier "$tier" --cycles 2 --seed 20261106 \
      --input "$DATA/G1_${scale}_1e2_0_0.feather" --scratch "$CHECKS" \
      --baseline-checkout "$BASELINE" --baseline-library "$BASE_LIB" "${flags[@]}" \
      --library "$LIB" --out "$OUT/$query-$tier.json"
  done
done
"$PY" -B -m bench.h2o_fused_output_check "$OUT" --input-dir "$DATA" \
  --baseline-checkout "$BASELINE" --baseline-library "$BASE_LIB" --library "$LIB"
```
