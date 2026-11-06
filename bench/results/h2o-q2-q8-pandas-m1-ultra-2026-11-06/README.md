# H2O two-key sum and grouped top two from pandas on the M1 Ultra

On 100 million rows with pandas 3.0.5, Metal Arrow returned the complete Q2 grouped sum in **40.87 ms** and the Q8 top-two result in **98.09 ms**. Those calls were 6.77× and 3.09× as fast as the previous public Metal calls on the same machine.

Median elapsed milliseconds from the prepared pandas frame through pandas output. The three speedups divide each comparator’s median by the candidate’s. Each query link opens its raw samples.

| Query / samples | Rows | pandas | Candidate Metal | Previous Metal | DuckDB | PyArrow | vs previous | vs DuckDB | vs PyArrow |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [Q2](pandas233-q2-10m.json) | 10M | 2.3.3 | 6.60 | 30.71 | 12.36 | 34.56 | 4.65× | 1.87× | 5.24× |
| [Q2](pandas233-q2-100m.json) | 100M | 2.3.3 | 38.72 | 271.83 | 88.57 | 294.02 | 7.02× | 2.29× | 7.59× |
| [Q8](pandas233-q8-10m.json) | 10M | 2.3.3 | 8.13 | 30.17 | 63.65 | 134.46 | 3.71× | 7.83× | 16.53× |
| [Q8](pandas233-q8-100m.json) | 100M | 2.3.3 | 97.94 | 304.21 | 802.68 | 2,893.17 | 3.11× | 8.20× | 29.54× |
| [Q2](pandas305-q2-10m.json) | 10M | 3.0.5 | 6.98 | 31.79 | 13.16 | 35.46 | 4.56× | 1.89× | 5.08× |
| [Q2](pandas305-q2-100m.json) | 100M | 3.0.5 | 40.87 | 276.57 | 96.78 | 300.73 | 6.77× | 2.37× | 7.36× |
| [Q8](pandas305-q8-10m.json) | 10M | 3.0.5 | 8.43 | 30.59 | 64.88 | 134.89 | 3.63× | 7.69× | 15.99× |
| [Q8](pandas305-q8-100m.json) | 100M | 3.0.5 | 98.09 | 303.53 | 817.88 | 2,902.80 | 3.09× | 8.34× | 29.59× |

Across the 64 paired rounds, the candidate was faster than previous Metal in 64, DuckDB in 64 and PyArrow in 64.

## What each call includes

All four engines start with the same pandas DataFrame and return a complete pandas DataFrame. The timers include each engine's input conversion, grouped operation and output materialization. Frame preparation, DuckDB registration, Metal context creation and result verification are measured or performed separately.

- **Q2** sums int32 `v1` by the categorical string columns `id1` and `id2`. Both Metal implementations snapshot two int8 code columns and the measure on each call (6 bytes per input row). The previous public API returns an Arrow table and calls `.to_pandas()`. The candidate projects the pandas codes and measures and requests `output="pandas"`. Its group-sized result owns writable pandas columns with the original category labels. DuckDB uses `CAST(sum(v1) AS BIGINT)`. PyArrow uses `Table.from_pandas`, a two-key grouped sum and `.to_pandas()`. All four return categorical keys and int64 sums. [Two-key pandas implementation](../../../python/metal_arrow/_pandas_sum.py)
- **Q8** returns up to two `v3` values per `id6`, counting duplicate winners. Both Metal arms infer the group-code bound on every call, snapshot the int32 key and float64 measure (12 bytes per row), select the winning positions and gather both output columns. The candidate reads the two NumPy-backed pandas columns directly and requests pandas output. DuckDB uses `unnest(max(v3, 2))` per group. The main PyArrow comparison computes each group's maximum, then counts occurrences of the maximum and finds the largest lower value. A repeated maximum takes both positions. A singleton contributes one row. A separate historical PyArrow diagnostic sorts the entire table by group and descending value before selecting winners. [Grouped PyArrow implementation](../../h2o_arrow_top_two.py) · [Historical PyArrow sort](../../h2o_peers.py) · [Metal pandas input](../../../python/metal_arrow/_pandas_top_two.py)

DuckDB registers the frame once, then scans it for every timed query and materializes the result with `.df()`. DuckDB and PyArrow both use 20 threads. Each four-round block places every engine once in each position and every ordered pair once in adjacent positions. Each engine receives one warm-up before the measured rounds. The baseline is the genuine Python package from `8edaf9a`, loaded beside the `27ab040` candidate under a separate package name. Each query, input size and pandas version uses two balanced blocks, eight timed calls per engine. Both use independent contexts on the same Metal dylib from the prior Q7 import optimization. All Metal calls use `execution="gpu"`. [Benchmark harness](../../h2o_q2_q8_pandas_import.py) · [Shared native build](../h2o-q7-import-m1-ultra-2026-11-06/README.md)

## Inputs and checks

The H2O group-by generator's K=100, unsorted, no-NA fixtures contain 10 million and 100 million rows. Q2 returns 10,000 observed pairs at both sizes. Q8 returns 200,000 and two million winning rows respectively. All 324 warm-up, measured and supplemental outputs matched their full Polars references. The checks compare every labeled Q2 group and sum, and the complete Q8 multiset of key/value pairs including multiplicities. They also require the expected pandas column types and a RangeIndex. Both Metal versions issued one GPU dispatch per Q2 call and ten per Q8 call. They imported the same number of input bytes on every call. The raw records include the input, oracle, Python package, native library and benchmark source digests. [Independent oracle checks and digests](oracles.json)

The eight Q2/Q8 regression tests and 18 public relational tests passed on the GPU under both pandas versions. The eight Q2/Q8 tests also passed on a CPU-only build, and 22 native relational tests passed with Metal API and shader validation. [Q2 regression tests](../../../tests/s1/test_pandas_group_sum.py) · [Q8 regression tests](../../../tests/s1/test_pandas_top_two.py)

## Additional timings

The candidate’s default public API returns an Arrow table. The harness also timed that call followed by `.to_pandas()` three times after a separate warm-up. These consecutive calls ran after the four-engine rounds. For Q8 both APIs perform the same pandas output conversion. The differing schedules, and the ranges in the primary runs, matter when comparing their medians.

| pandas | Query | Rows | Interleaved candidate range (ms) | Consecutive Arrow output through pandas median (ms) |
|---|---:|---:|---:|---:|
| 2.3.3 | Q2 | 10M | 6.30–7.62 | 6.88 |
| 2.3.3 | Q2 | 100M | 33.75–52.62 | 44.23 |
| 2.3.3 | Q8 | 10M | 7.37–9.78 | 8.08 |
| 2.3.3 | Q8 | 100M | 51.66–116.35 | 60.71 |
| 3.0.5 | Q2 | 10M | 6.74–7.47 | 7.03 |
| 3.0.5 | Q2 | 100M | 34.96–48.03 | 39.46 |
| 3.0.5 | Q8 | 10M | 7.36–10.28 | 8.01 |
| 3.0.5 | Q8 | 100M | 61.33–119.45 | 61.98 |

On pandas 3.0.5 the historical Q8 PyArrow sort took 1,490.76 ms compared with 134.89 ms at 10M and 20,310.00 ms compared with 2,902.80 ms at 100M. The historical sort had one warm-up and one timed observation per size. The grouped maxima implementation used all eight balanced rounds.

## Replay

Use a Mac with Metal enabled. The measured host is a Mac Studio with an M1 Ultra, 20 CPU cores, 64 GPU cores and 128 GiB of unified memory. The runs used macOS 26.5.1, Python 3.14.2, PyArrow 23.0.0, DuckDB 2.0.0 and pandas 2.3.3 or 3.0.5. The oracle used Polars 1.40.0. From the candidate checkout, set `BASELINE` to a detached checkout of `8edaf9a`, `LIB` to the shared native dylib, and `PY233` and `PY305` to the two benchmark interpreters. Set `DATA` to the Feather fixture directory, `CHECKS` to a directory for the complete Polars Q2/Q8 outputs, and `OUT` to a new output directory. Create the input files with the pinned recipe in the fixture helper. The default library check requires the archived shared binary. To replay a verified rebuild of `8edaf9a` using `-DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo`, set `LIB_SHA256` to that binary’s SHA-256. [Fixture generation](../../h2o_input.py)

```bash
export PYTHONPATH="$PWD/python"
mkdir -p "$CHECKS" "$OUT"
lib_flags=()
if [[ -n "${LIB_SHA256:-}" ]]; then lib_flags=(--library-sha256 "$LIB_SHA256"); fi
for tier in 10m 100m; do
  if [[ "$tier" == 10m ]]; then scale=1e7; else scale=1e8; fi
  input="$DATA/G1_${scale}_1e2_0_0.feather"
  "$PY305" -B -m bench.h2o_run --engine polars --queries q2 q8 --repeat 1 \
    --input "$input" --scratch "$CHECKS" --out "$OUT/$tier-polars.json"
  for version in pandas233 pandas305; do
    if [[ "$version" == pandas233 ]]; then py="$PY233"; else py="$PY305"; fi
    for query in q2 q8; do
      flags=()
      if [[ "$version" == pandas305 && "$query" == q8 ]]; then flags=(--q8-pyarrow-sort-repeats 1); fi
      "$py" -B -m bench.h2o_q2_q8_pandas_import --query "$query" --tier "$tier" \
        --input "$input" --scratch "$CHECKS" --baseline-checkout "$BASELINE" --library "$LIB" \
        --cycles 2 --seed 20261106 --arrow-output-repeats 3 "${flags[@]}" "${lib_flags[@]}" \
        --out "$OUT/$version-$query-$tier.json"
    done
  done
done
```
