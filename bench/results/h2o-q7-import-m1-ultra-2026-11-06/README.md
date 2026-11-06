# H2O Q7 from pandas input through pandas output on M1 Ultra

Each timed query starts with the same pandas DataFrame and ends with an eager pandas DataFrame containing the group label and the int64 difference `max(v1) - min(v2)`. The previous Metal implementation is the fused Q7 implementation at `a0a48e6`. The candidate at `eb177ff` uses the same GPU reduction. The comparison measures the changes to input conversion, native snapshots and result construction. [Previous Q7 evidence](../h2o-q7-m1-ultra-2026-11-06/README.md)

## End-to-end time

| pandas | Rows and raw timings | New Metal (ms) | Previous Metal (ms) | DuckDB (ms) | PyArrow (ms) | Speedup vs previous / DuckDB / PyArrow |
|---|---:|---:|---:|---:|---:|---:|
| 2.3.3 | [10M](pandas233-10m.json) | **12.62** | 48.66 | 75.31 | 80.05 | 3.86× / 5.97× / 6.34× |
| 2.3.3 | [100M](pandas233-100m.json) | **147.29** | 583.45 | 928.74 | 1,796.35 | 3.96× / 6.31× / 12.20× |
| 3.0.5 | [10M](pandas305-10m.json) | **13.30** | 52.57 | 118.35 | 83.97 | 3.95× / 8.90× / 6.31× |
| 3.0.5 | [100M](pandas305-100m.json) | **150.43** | 603.93 | 1,315.59 | 1,818.71 | 4.01× / 8.75× / 12.09× |

Fused Metal with direct pandas output finished first in all eight rounds of every comparison.

Each row reports medians from eight balanced rounds following one warm-up per engine. The speedups divide each comparator median by the new Metal median. The pandas 2.3.3 runs reproduce the dependency versions of the previous Q7 comparison. The pandas 3.0.5 runs use a version in the project's declared pandas range. Each version used the same Python 3.14.2, NumPy 2.3.5, DuckDB 2.0.0 and PyArrow 23.0.0 on the same Mac Studio with a 20-core CPU, 64-core GPU, 128 GiB unified memory and macOS 26.5.1.

## Using the optimized path

```python
result = ma.group_max_minus_min(frame, "id3", "v1", "v2",
                                result_name="range_v1_v2",
                                execution="gpu", output="pandas")
```

On a pandas frame with string categories and NumPy int32 measures, the adapter reads the categorical codes and requested measures directly. It snapshots the labels, preserves their order, and constructs the output categorical from the returned group codes. It copies Arrow-backed label buffers directly when pandas already stores the strings in Arrow. A mutable input is read afresh on every call. Each Metal arm recorded three native input snapshots totaling 120 MB at 10M rows and 1.20 GB at 100M. For ordinary copy payloads of at least 16 MiB in shared Metal storage, the importer can copy disjoint spans concurrently using up to four workers. [Pandas adapter](../../../python/metal_arrow/_pandas_group.py) · [Native snapshot copy](../../../src/column/column.cpp)

| pandas | Rows | Default Arrow output through pandas (ms) | Previous native imports (ms, profiled) | New native imports (ms, profiled) |
|---|---:|---:|---:|---:|
| 2.3.3 | 10M | 24.50 | 2.67 | 2.12 |
| 2.3.3 | 100M | 324.93 | 36.79 | 19.20 |
| 3.0.5 | 10M | 26.07 | 2.68 | 2.59 |
| 3.0.5 | 100M | 337.97 | 28.14 | 17.98 |

The default-output diagnostic timed the candidate's public Arrow result followed immediately by `.to_pandas()`, including the entire output conversion. Each median uses three calls after a separate warm-up, outside the balanced rounds. The profiles each recorded one extra paired benchmark call per Metal implementation, also outside the timed rounds. The native import measurement includes the three calls to the Python wrapper around the native array importer.

## Timing and correctness

The two fixtures are the H2O generator's unsorted, no-NA data with K=100. They contain 100,000 and 1,000,000 observed string groups, respectively. Frame construction, including conversion of raw strings into a pandas categorical, is timed separately in each JSON. The benchmarks start after that shared frame exists. DuckDB registers the frame once and scans it on each query with 20 threads, ending with `.df()`. PyArrow starts each call with `Table.from_pandas`, performs a threaded grouped maximum and minimum, subtracts in int64, and returns through `.to_pandas()`. The benchmark loads each Metal package and its native library in the same process with separate contexts, checks each baseline Python file against its Git blob, and records package and binary hashes. Both Metal arms must report one GPU operation and the expected number of freshly imported bytes on every call.

After timing, the harness decoded the categorical labels, sorted by label, and compared every key and difference with the complete Polars reference. It also checked the pandas index and column dtypes. The regression suite covers reversed slices, missing codes, distinct extrema, unused categories, mutation through NumPy and Arrow aliases, and a 32 MiB native snapshot with an unaligned source and partial final span. All 43 CTest cases passed. The public relational and pandas regression suites passed on pandas 2.3.3 and 3.0.5. The native import, relational and ABI suites passed on the Metal build, and the pandas group tests passed on the CPU-only build. [Public regression tests](../../../tests/s1/test_pandas_group.py) · [Polars reference digests](../h2o-q7-m1-ultra-2026-11-06/oracles.json)

## Replay

Build the candidate and the `a0a48e6` baseline with `-DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo`. Use the earlier Q7 report's fixture instructions to obtain the Feather inputs and full Polars references. Run from the candidate checkout in Bash. Set `DATA` and `CHECKS` to those directories, `BASELINE` to the detached baseline checkout, and `OLD_LIB` and `NEW_LIB` to the native libraries. Set `PY233` and `PY305` to the two benchmark interpreters and `OUT` to a new results directory. By default the harness verifies the old library against the archived binary digest. To replay a rebuild from the pinned baseline source, pass its verified digest using `--baseline-sha256`. [Paired benchmark](../../h2o_q7_import_paired.py) · [Fixture generator](../../h2o_input.py)

```bash
export PYTHONPATH="$PWD/python"
mkdir -p "$OUT"
for version in pandas233 pandas305; do
  if [[ "$version" == pandas233 ]]; then py="$PY233"; flags=(); else py="$PY305"; flags=(--allow-pandas-version-change); fi
  for tier in 10m 100m; do
    if [[ "$tier" == 10m ]]; then scale=1e7; else scale=1e8; fi
    "$py" -B -m bench.h2o_q7_import_paired \
      --primary "bench/results/h2o-q7-m1-ultra-2026-11-06/$tier.json" \
      --input "$DATA/G1_${scale}_1e2_0_0.feather" --scratch "$CHECKS" \
      --baseline-checkout "$BASELINE" --baseline-library "$OLD_LIB" --library "$NEW_LIB" \
      --cycles 2 --arrow-output-repeats 3 --profile "${flags[@]}" --out "$OUT/$version-$tier.json"
  done
done
```
