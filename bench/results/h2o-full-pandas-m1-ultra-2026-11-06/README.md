# H2O.ai group-by queries on M1 Ultra, from pandas input to pandas output

Metal Arrow had the lowest median of the three current engines on **5 of eight queries at 10 million rows** and **5 of eight at 100 million**. For Q10, which returned every input row as a distinct group, the current Metal median was 3.81 s versus 10.65 s on the previous Metal path, 4.34 s in DuckDB and 13.82 s in PyArrow. [100M Q10 samples](q10-100m.json)

Each table reports median wall-clock time in milliseconds. Lower is faster. Bold marks the fastest of current Metal, DuckDB and PyArrow. Both ratios divide the comparison time by current Metal time, so values above 1 favor Metal. Each query link opens the individual timings and validation records. [Machine-readable medians and paired wins](summary.json)

## 10 million rows

| Query | Operation | Before Metal | Current Metal | DuckDB | PyArrow | Before / current | Fastest peer / current |
|---|---|---:|---:|---:|---:|---:|---:|
| [Q1](q1-10m.json) | Sum v1 by id1 | 47.85 | 8.20 | **4.71** | 30.82 | 5.84× | 0.57× |
| [Q2](q2-10m.json) | Sum v1 by id1, id2 | 7.09 | **7.17** | 13.24 | 35.64 | 0.99× | 1.85× |
| [Q3](q3-10m.json) | Sum v1 and mean v3 by id3 | 98.68 | **64.39** | 119.28 | 86.55 | 1.53× | 1.34× |
| [Q4](q4-10m.json) | Three means by id4 | 57.76 | 26.44 | **10.44** | 30.07 | 2.18× | 0.39× |
| [Q5](q5-10m.json) | Three sums by id6 | 87.25 | 65.71 | **45.73** | 68.41 | 1.33× | 0.70× |
| [Q7](q7-10m.json) | Max v1 − min v2 by id3 | 13.10 | **13.08** | 112.97 | 80.93 | 1.00× | 6.19× |
| [Q8](q8-10m.json) | Top two v3 by id6 | 8.57 | **8.35** | 64.56 | 129.86 | 1.03× | 7.73× |
| [Q10](q10-10m.json) | Sum v3 and size by all six IDs | 364.64 | **210.40** | 340.37 | 1027.19 | 1.73× | 1.62× |

## 100 million rows

| Query | Operation | Before Metal | Current Metal | DuckDB | PyArrow | Before / current | Fastest peer / current |
|---|---|---:|---:|---:|---:|---:|---:|
| [Q1](q1-100m.json) | Sum v1 by id1 | 457.37 | 50.64 | **31.04** | 276.93 | 9.03× | 0.61× |
| [Q2](q2-100m.json) | Sum v1 by id1, id2 | 41.01 | **40.38** | 93.65 | 301.82 | 1.02× | 2.32× |
| [Q3](q3-100m.json) | Sum v1 and mean v3 by id3 | 1221.04 | **867.89** | 1380.33 | 1891.24 | 1.41× | 1.59× |
| [Q4](q4-100m.json) | Three means by id4 | 543.82 | 258.49 | **77.02** | 268.18 | 2.10× | 0.30× |
| [Q5](q5-100m.json) | Three sums by id6 | 1123.99 | 1036.18 | **505.20** | 1598.92 | 1.08× | 0.49× |
| [Q7](q7-100m.json) | Max v1 − min v2 by id3 | 154.05 | **152.26** | 1321.62 | 1842.17 | 1.01× | 8.68× |
| [Q8](q8-100m.json) | Top two v3 by id6 | 85.15 | **88.75** | 809.23 | 2926.23 | 0.96× | 9.12× |
| [Q10](q10-100m.json) | Sum v3 and size by all six IDs | 10650.58 | **3807.14** | 4342.87 | 13823.14 | 2.80× | 1.14× |

Metal led both peers on Q2, Q3, Q7, Q8, Q10 at both scales. DuckDB was faster than Metal on Q1 (1.74× at 10M, 1.63× at 100M), Q4 (2.53× at 10M, 3.36× at 100M), Q5 (1.44× at 10M, 2.05× at 100M).

On 100M Q10, the four timed Metal runs took 3.57–4.06 s and DuckDB took 3.29–4.94 s. Metal beat DuckDB in 3 of four paired rounds. [Round-by-round results](q10-100m.json)

Current Metal had a lower median than PyArrow on all 16 query/size combinations. Q5 at 10M was close, with overlapping timed ranges of 64.47–72.22 ms for Metal and 66.46–80.50 ms for PyArrow. [Q5 samples](q5-10m.json)

For the five changed Metal paths, the before/current ratios ranged from 1.08× to 9.03×. Before/current ratios for the unchanged Q2, Q7 and Q8 paths ranged from 0.96× to 1.03×. Interpret differences of that scale in light of run variability.

## What ran

The November 6, 2026 run used a Mac Studio with an M1 Ultra, 20 CPU cores, 64 GPU cores and 128 GiB of unified memory. It ran macOS 26.5.1, Python 3.14.2, pandas 3.0.5, NumPy 2.3.5, DuckDB 2.0.0 and PyArrow 23.0.0. Both fixtures use the upstream generator’s unsorted, no-missing-values data with `K=100` and seed 108. The frame stores string IDs as pandas categoricals, numeric IDs and `v1`/`v2` as int32, and `v3` as float64. Coverage is the eight supported H2O group-by queries. Q6 (median and standard deviation), Q9 (squared correlation) and the join suite are outside this run. [Original H2O.ai benchmark](https://github.com/h2oai/db-benchmark) · [Pinned generator](https://github.com/duckdblabs/db-benchmark/blob/2f05a6fca95116ab65e9cf8af53f9dc144a8023f/_data/groupby-datagen.R)

Each query and tier ran in a separate process. The two Metal versions, DuckDB and PyArrow started with the same pandas frame containing only the columns used by that query. The timer covered input conversion or native snapshots, execution and full pandas output materialization. Frame construction from Feather, context creation, DuckDB registration, garbage collection and result verification were outside the timer. DuckDB used a persistent 20-thread connection with a verified `PANDAS_SCAN` and returned `.df()`. PyArrow used 20 compute threads, starting with `Table.from_pandas` and ending with `.to_pandas()`. DuckDB Q8 used `max(v3, 2)` and PyArrow used two grouped maxima that preserve ties. Polars 1.40.0 supplied the independent reference. The comparison is specific to pandas input and output. Resident-frame timings for other libraries have different setup costs. [Four-engine harness](../../h2o_suite_pandas.py) · [PyArrow Q8](../../h2o_arrow_top_two.py)

The two Metal arms explicitly requested GPU execution, used separate live contexts and verified the native library loaded in each context. Each arm had one validated warm-up, followed by eight timed calls (four for Q10). Across both scales that yields 480 timed results and 64 warm-ups. Each four-round cycle ran all arms once per round, balancing position and immediate predecessor. The seed was `20261106`. Every Metal sample records positive GPU operations and dispatches plus the input snapshot size, with a 48 GiB native budget per context. The tables show medians, and each query label links to the raw samples, setup times, query plan, counters and digests. These runs used a shared host. [Schedule](../../h2o_q8_paired.py)

**Before and current Metal paths**

- **Q1.** The baseline wrapped its public int64 grouped sum with category-to-code conversion, widened the inputs and reconstructed the labels. The current `group_sum` accepts the pandas categorical and int32 measure directly. It snapshots 5 bytes per row, down from 16, and avoids widening both columns and converting the entire frame through Arrow. Median device time rose from 0.43 to 5.05 ms at 10M and from 3.01 to 37.08 ms at 100M. The lower end-to-end times therefore reflect savings outside the GPU kernel. [10M counters](q1-10m.json) · [100M counters](q1-100m.json)
- **Q3, Q4 and Q5.** The baseline ran its archived sort/gather/segment query with fresh uploads of the projected columns. The current `group_aggregate` reuses the same native sort order, segment boundaries and available input buffers across the measures. Integer reductions can run on Metal. Both versions use the native CPU reducer for float64 sums, including those used for means.
- **Q10.** The baseline ran its archived packed-key sort and segmented sum/count. The current path packs the six key codes, uses a native radix sort, and compares remaining key words exactly where needed. When every tuple is distinct, it returns the observed values with count one. The independent Polars reference found exactly one group per input row on both fixtures. Q10 therefore measures the cost of proving uniqueness and materializing a very large result. Datasets with repeated six-key tuples exercise more reduction work.
- **Q2, Q7 and Q8.** Both arms called the same public pandas algorithms. Their before/current differences provide controls for timing variability.

The baseline checkout was `540fdc2bcd5f1fb0f7f5c2711a73eb98e721ca89` and the candidate checkout was `433ea91486dd3ff7daa7ad52c8091359b9f8dd95`. The baseline dylib SHA-256 was `d4db726ca820d0e9a974b95fdfd6bf49b2b5a34585eb708f346db672d8798ff0` and the candidate’s was `77bb60fbf78ea611305d5682d08e867305461ce54cea7bc9b2268a4bc54fbc4e`. [Grouped aggregation](../../../python/metal_arrow/_aggregate.py) · [Single-key native composition](../../../python/metal_arrow/_segment_native.py) · [Historical Metal queries](../../h2o_metal.py)

## Correctness

Every warm-up and timed call returned a fully materialized pandas DataFrame with the expected columns, dtypes, row count and RangeIndex. The harness compared each result to Polars outside the timer. Integer keys, counts and sums match exactly. Q8 checks the full multiset of group/value pairs, including ties. Floating-point aggregates use absolute and relative tolerance of `1e-11`, with the largest absolute difference recorded per sample. The largest recorded absolute difference across all checks was 1.0004e-11.

Q10 verifies all six key values, the integer count and the float64 sum for **every output row** at both scales. Every Q10 sum matched Polars exactly across all four arms. The Polars oracle groups input in 16 partitions split by a full grouping key and saves the label dictionaries. The checker verifies reference file digests, maps categorical labels into the reference dictionaries, uses a hash index to locate candidates, compares the actual values, and requires every expected row to be visited. The smaller partitioned oracle also agreed with the prior flat Polars reference. Changing a sum, changing a count or injecting a duplicate caused the checker to reject the result. Polars can emit groups in different orders, so regenerated shard files can have different byte digests while representing the same rows. [Verification code](../../h2o_suite_oracle.py) · [10M manifest](q10-oracle-10m.json) · [100M manifest](q10-oracle-100m.json)

## Reproduce

Use the archived harness and candidate Python sources, the baseline Python checkout, and separately built Metal-enabled native libraries (`-DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo`). Set `PY` to the benchmark interpreter, `DATA` to the directory with the two canonical Feather files, `BASELINE` to the baseline checkout, `BASE_LIB` and `LIB` to the respective dylibs, and `CHECKS` and `OUT` to writable directories. Generate the Feather fixtures with the pinned recipe. The harness checks their SHA-256 values against the archived input receipts. [Fixture recipe](../../h2o_input.py) · [Input receipts](../h2o-q2-q8-pandas-m1-ultra-2026-11-06/README.md)

```bash
export PYTHONPATH="$PWD/python"
export MA_MEMORY_LIMIT=51539607552
mkdir -p "$CHECKS" "$OUT"
baseline_flags=()
# Set BASE_LIB_SHA256 only for a verified rebuild of the baseline checkout.
if [[ -n "${BASE_LIB_SHA256:-}" ]]; then baseline_flags=(--baseline-sha256 "$BASE_LIB_SHA256"); fi
for tier in 10m 100m; do
  if [[ "$tier" == 10m ]]; then scale=1e7; else scale=1e8; fi
  stem="G1_${scale}_1e2_0_0"
  input="$DATA/$stem.feather"
  "$PY" -B -m bench.h2o_run --engine polars --queries q1 q2 q3 q4 q5 q7 q8 --repeat 1 \
    --input "$input" --scratch "$CHECKS" --out "$OUT/$tier-polars.json"
  # The oracle writer expects a new destination. Keep it for repeat runs.
  if [[ ! -d "$CHECKS/$stem-q10-polars" ]]; then
    "$PY" -B -m bench.h2o_suite_oracle "$input" "$CHECKS/$stem-q10-polars"
  fi
  for query in q1 q2 q3 q4 q5 q7 q8 q10; do
    cycles=2
    if [[ "$query" == q10 ]]; then cycles=1; fi
    "$PY" -B -m bench.h2o_suite_pandas --tier "$tier" --query "$query" --cycles "$cycles" \
      --seed 20261106 --input "$input" --scratch "$CHECKS" --baseline-checkout "$BASELINE" \
      --baseline-library "$BASE_LIB" --library "$LIB" "${baseline_flags[@]}" --out "$OUT/$query-$tier.json"
  done
done
```
