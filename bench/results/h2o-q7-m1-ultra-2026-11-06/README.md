# H2O Q7 grouped maximum minus minimum on Apple M1 Ultra

## Four-engine results

With 100 million prepared rows, fused Metal Arrow returned one million labeled groups in **43.81 ms**. The previous Metal sort took 565.82 ms, DuckDB took 483.22 ms and PyArrow took 1,449.88 ms. Starting from memory-mapped Feather, encoding the raw string keys and importing the three native inputs took fused Metal another 0.30 seconds at 10M and 9.68 seconds at 100M. At 100M, PyArrow spent 9.67 seconds preparing its dictionary and DuckDB spent 0.27 seconds creating its table with text keys.

| Input rows | Fused Metal | Previous Metal | DuckDB | PyArrow | Speedup vs previous / DuckDB / PyArrow |
|---|---:|---:|---:|---:|---:|
| 10M | 2.75 ms | 36.28 ms | 46.21 ms | 37.71 ms | 13.19× / 16.80× / 13.71× |
| 100M | 43.81 ms | 565.82 ms | 483.22 ms | 1,449.88 ms | 12.92× / 11.03× / 33.10× |

The table shows median elapsed time across eight rounds per tier after one warm-up per engine. Each four-round block placed each engine once in every position and each ordered pair once in adjacent positions. Speedups divide the comparator median by the fused median. Fused Metal finished first in all eight rounds at each size. Its individual calls ranged from 2.19–3.43 ms at 10M and 16.78–57.61 ms at 100M. [10M raw samples](10m.json) · [100M raw samples](100m.json)

At both sizes the previous route issued 49 GPU dispatches per query and the fused route issued six. At 100M rows, median GPU command-buffer time fell from 489.21 ms to 14.80 ms. Both routes started with 1.20 GB of native input snapshots at 100M. The native allocator peaked at 1.24 GB for fused Metal and 4.95 GB for the sort. These per-context high-water marks include inputs and cached native buffers. Process-wide memory falls outside this counter.

## From pandas input to pandas output

All three engines started from the same prepared pandas frame with a categorical string key and two int32 measures, and returned a pandas frame with a categorical key and an int64 difference. Each engine ran once as a warm-up, then once in each of the six possible engine orders. Fused Metal finished first in all six rounds at both sizes. Every full output matched the same Polars reference.

| Input rows | Metal Arrow | DuckDB | PyArrow | Speedup vs DuckDB / PyArrow |
|---|---:|---:|---:|---:|
| 10M | 49.60 ms | 76.34 ms | 78.96 ms | 1.54× / 1.59× |
| 100M | 605.87 ms | 957.06 ms | 1,824.52 ms | 1.58× / 3.01× |

Metal Arrow timed `ma.group_max_minus_min(frame, "id3", "v1", "v2", result_name="range_v1_v2", execution="gpu").to_pandas()`. Each call imported three native snapshots totaling 120 MB at 10M or 1.20 GB at 100M. PyArrow converted the frame with `Table.from_pandas`, grouped on its categorical codes, subtracted the two extrema as int64 and converted back to pandas. DuckDB registered the frame during setup, scanned it on each query and materialized the pandas result with `.df()`. Frame construction, DuckDB registration and Metal context setup were timed separately. [10M matched rounds](10m-from-pandas.json) · [100M matched rounds](100m-from-pandas.json) · [Pandas comparison harness](../../h2o_q7_from_pandas.py)

An additional Metal-only diagnostic in the primary run measured three repeated public calls after one warm-up. Its medians were 50.75 ms at 10M and 570.42 ms at 100M. Creating those categorical frames from the raw strings took 0.31 and 9.15 seconds respectively. [10M diagnostic](10m.json) · [100M diagnostic](100m.json)

## What was timed

The H2O group-by generator's unsorted, no-NA fixtures contain 10 million and 100 million rows, with 100,000 and one million distinct string `id3` labels. Q7 returns each observed label and `max(v1) - min(v2)`. The two extrema can come from different rows. Both measures are int32. The generated values span 1–5 for `v1` and 1–15 for `v2`. The harness compared every key and signed integer difference in every warm-up and timed output with the complete Polars reference, after decoding labels, widening the difference to int64 and sorting by label. [Oracle sizes and digests](oracles.json) · [Validation code](../../h2o_q7_paired.py)

Each engine started with its own prepared inputs. Both Metal routes independently encoded the labels, uploaded contiguous int32 codes and measures, and returned an Arrow table with labeled dictionary keys. The previous route sorted codes, identified group boundaries, gathered the measures, reduced maximum and minimum separately and subtracted the group-sized outputs. The fused route read the three inputs in one row pass, updated the extrema for each code, compacted the observed codes and emitted int64 differences. Both timers included wrapping the output codes with their string dictionary. [Previous composition](../../h2o_metal.py) · [GPU kernel](../../../src/kernels/group_range.metal) · [Native operation](../../../src/runtime/gpu_group_range.cpp)

PyArrow used a shared string dictionary, one grouped aggregation for both extrema, and a subtraction on the grouped result. DuckDB kept `id3` as VARCHAR and repeatedly executed `CREATE OR REPLACE TEMP TABLE answer AS SELECT id3, max(v1) - min(v2) AS range_v1_v2 FROM x GROUP BY id3`. Its timer included replacing and fully materializing the answer table. Median DuckDB export to Arrow for verification took another 1.67 ms at 10M and 2.56 ms at 100M. The repeated query times exclude loading Feather, per-engine setup, the first query and result verification. Both CPU engines used 20 threads. [Peer operations](../../h2o_peers.py)

## Reproduce

The Mac Studio had an Apple M1 Ultra with 20 CPU cores, 64 GPU cores and 128 GiB of unified memory. The baseline checkout was `deffe5b`, which contains native code from `d5987ae`. The fused operator was built from `efb7324`. Both libraries were built with `-DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo`. The raw files include the loaded library paths and SHA-256 digests of the libraries, fixtures, Polars references and benchmark harness. The benchmark used macOS 26.5.1, Python 3.14.2, NumPy 2.3.5, PyArrow 23.0.0, DuckDB 2.0.0, pandas 2.3.3 and Polars 1.40.0. The candidate passed 43 CTest cases and 47 Python tests, including 22 direct native tests with Metal API and shader validation and poisoned output buffers. Seven Q7 tests also passed on a CPU-only build.

Generate the two Feather fixtures with the pinned H2O generator and conversion commands in the input helper. Run the commands below in Bash from the candidate checkout. Set `BENCH_PYTHON` to the benchmark interpreter, `H2O_DATA` to the fixture directory, and `H2O_CHECKS` and `RUN_OUT` to scratch directories. Set `BASELINE_LIBRARY` and `CANDIDATE_LIBRARY` to the two dylibs. The default baseline check uses the measured binary's digest. For a verified rebuild from baseline source, set `BASELINE_SHA256` to its digest. [Fixture generator and conversion](../../h2o_input.py) · [Benchmark harness](../../h2o_q7_paired.py)

```bash
export PYTHONPATH="$PWD/python"
mkdir -p "$H2O_CHECKS" "$RUN_OUT"
baseline_opt=()
if [[ -n "${BASELINE_SHA256:-}" ]]; then baseline_opt=(--baseline-sha256 "$BASELINE_SHA256"); fi
for tier in 10m 100m; do
  if [[ "$tier" == 10m ]]; then scale=1e7; else scale=1e8; fi
  input="$H2O_DATA/G1_${scale}_1e2_0_0.feather"
  "$BENCH_PYTHON" -B -m bench.h2o_run --engine polars --queries q7 --repeat 1 \
    --input "$input" --scratch "$H2O_CHECKS" --out "$RUN_OUT/$tier-polars.json"
  "$BENCH_PYTHON" -B -m bench.h2o_q7_paired --input "$input" --scratch "$H2O_CHECKS" \
    --baseline-library "$BASELINE_LIBRARY" "${baseline_opt[@]}" --library "$CANDIDATE_LIBRARY" \
    --cycles 2 --seed 20261106 --pandas-repeats 3 --out "$RUN_OUT/$tier.json"
  "$BENCH_PYTHON" -B -m bench.h2o_q7_from_pandas --primary "$RUN_OUT/$tier.json" \
    --scratch "$H2O_CHECKS" --out "$RUN_OUT/$tier-from-pandas.json"
done
```
