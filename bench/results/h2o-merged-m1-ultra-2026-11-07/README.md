# All ten H2O group-by queries on the M1 Ultra

This November 7, 2026 run measures all ten queries at 10 million and 100 million rows from the same merged Metal Arrow commit, `973695438c0b7e1720ef4643e686b540a4b2955e`. The project README contains the median wall-clock times from prepared pandas input through a fully materialized pandas result. [Comparative table](../../../README.md#h2o-group-by-benchmarks-on-m1-ultra)

| Query | 10 million rows | 100 million rows |
|---|---|---|
| Q1 | [samples](q1-10m.json) | [samples](q1-100m.json) |
| Q2 | [samples](q2-10m.json) | [samples](q2-100m.json) |
| Q3 | [samples](q3-10m.json) | [samples](q3-100m.json) |
| Q4 | [samples](q4-10m.json) | [samples](q4-100m.json) |
| Q5 | [samples](q5-10m.json) | [samples](q5-100m.json) |
| Q6 | [samples](q6-10m.json) | [samples](q6-100m.json) |
| Q7 | [samples](q7-10m.json) | [samples](q7-100m.json) |
| Q8 | [samples](q8-10m.json) | [samples](q8-100m.json) |
| Q9 | [samples](q9-10m.json) | [samples](q9-100m.json) |
| Q10 | [samples](q10-10m.json) | [samples](q10-100m.json) |

All 492 warm-up and timed outputs from the three reported engines passed validation. Metal Arrow recorded the lowest median in all 20 cases and finished first in 143 of 144 paired rounds. DuckDB won one 100M Q4 round. [Q4 samples](q4-100m.json)

## Measurement

The host was a Mac Studio with an M1 Ultra, 20 CPU cores, 64 GPU cores and 128 GiB unified memory, running macOS 26.5.1. The environment used Python 3.14.2, pandas 3.0.5, NumPy 2.3.5, DuckDB 2.0.0, PyArrow 23.0.0 and Polars 1.40.0. Metal was enabled in a fresh `RelWithDebInfo` build of the merged source. Each native context had a 48 GiB memory budget.

Each query and size ran in a separate process, with benchmark processes executed sequentially. The three engines shared the same projected pandas input. String keys were categorical, integer keys and measures were int32, and `v3` was float64. The input files came from H2O's unsorted generator with seed 108, 100 groups for low-cardinality keys and no missing values. Both fixture hashes and the saved reference files matched the prior suite. [Fixture recipe](../../h2o_input.py)

The timer included fresh input snapshots or conversion, execution and construction of the complete pandas result. Reading the fixture, preparing the common frame, creating reusable contexts, registering the frame with DuckDB, garbage collection and checking results occurred outside the timer. DuckDB and PyArrow used 20 compute threads.

Each engine received one warm-up, then eight timed calls per query, six for Q6 and Q9, or four for Q10. The eight-query replay retained the historical Metal control at `540fdc2` and balanced the four engine positions and within-round predecessors. Its JSON files label the current build `candidate`. The Q6 and Q9 replays tested all six permutations of the three requested engines and label the current build `metal`.

The machine also ran four long-running CPU jobs and desktop/media services. Host-load snapshots accompany the results. These measurements reflect that shared-machine load. [Run schedule, build hashes and host snapshots](run.json)

## Engine paths and correctness

Metal Arrow used its explicit pandas operations with `execution="gpu", output="pandas"`. Every measured call recorded fresh imports and GPU dispatches. Some grouped operations finish float64 reductions on the CPU. DuckDB used a registered pandas scan and returned `.df()`. PyArrow converted the frame to an Arrow table and returned `.to_pandas()`. [Eight-query harness](../../h2o_suite_pandas.py)

Q6 used exact medians and sample standard deviations in all engines. PyArrow's exact path grouped lists and standard deviations, then applied its linear quantile kernel to each list. That final stage used two workers at 10M and eight at 100M. The reference tables were regenerated with Polars. [Q6 harness](../../h2o_q6_pandas.py) · [10M reference](q6-10m-polars.feather) · [100M reference](q6-100m-polars.feather)

Q8 used Metal's grouped top-two operation, DuckDB's grouped top-two aggregate and PyArrow's two grouped maxima with ties preserved. Q9 used Metal's fused integer moments, DuckDB's native correlation squared and PyArrow's streamed Acero integer-moment aggregation. Q9 input bounds were checked before running the integer expressions. Each group was also checked against an exact-rational reference. [Q9 harness](../../h2o_q9_pandas.py) · [10M reference](q9-10m-polars.feather) · [100M reference](q9-100m-polars.feather)

Every warm-up and timed output was checked against the full Polars reference, with output order normalized for comparison. Keys, integer results, Q6 medians and Q8 top-two values matched exactly. Floating aggregates used relative and absolute tolerances of 10⁻¹¹. Q9 compared |r| with relative tolerance 10⁻¹¹ and absolute tolerance 2 × 10⁻¹⁴.

For Q10, the verifier checked all six keys, sums and counts across every output row and confirmed that every reference group was visited. The two fixtures produced one group per input row, including a 100M-row result at the larger scale. This exercises Metal Arrow's unique-group path, which detects distinct key tuples and returns each input value with a count of one. The saved manifests identify every reference shard and dictionary by SHA-256. [Full-result verifier](../../h2o_suite_oracle.py) · [10M manifest](q10-oracle-10m.json) · [100M manifest](q10-oracle-100m.json)

In the 100M Q10 case, Metal Arrow's median was 3,983.10 ms with a range of 3.10–4.23 s. DuckDB's median was 7,244.57 ms with a range of 6.11–9.27 s. PyArrow's median was 16,148.39 ms with a range of 13.87–19.45 s. Metal Arrow finished first in all four rounds. [100M Q10 samples](q10-100m.json)

## Reproduce

Check out `9736954`, use the package versions above, and generate the canonical fixtures and Polars references with the earlier full-suite replay commands. Set `PY` to that interpreter, `DATA` to the fixture directory, `CHECKS` to the reference directory, and `OUT` to a fresh result directory. Set `BASELINE` to the clean `540fdc2` checkout and `BASE_LIB` to its verified library. For a verified rebuild of that historical library, pass its digest through `BASE_LIB_SHA256`. [Fixture and reference preparation](../h2o-full-pandas-m1-ultra-2026-11-06/README.md#reproduce)

```bash
cmake -S . -B .build/all10 -DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build .build/all10 --target macore -j 8
LIB="$PWD/.build/all10/libmetalarrow.dylib"
export PYTHONPATH="$PWD/python" MA_MEMORY_LIMIT=51539607552 POLARS_MAX_THREADS=20
baseline_flags=()
if [[ -n "${BASE_LIB_SHA256:-}" ]]; then baseline_flags=(--baseline-sha256 "$BASE_LIB_SHA256"); fi
for tier in 10m 100m; do
  if [[ "$tier" == 10m ]]; then scale=1e7; else scale=1e8; fi
  input="$DATA/G1_${scale}_1e2_0_0.feather"
  for query in q1 q2 q3 q4 q5 q6 q7 q8 q9 q10; do
    if [[ "$query" == q6 || "$query" == q9 ]]; then
      "$PY" -B -m "bench.h2o_${query}_pandas" --tier "$tier" \
        --input "$input" --library "$LIB" --cycles 1 --seed 20261106 \
        --out "$OUT/$query-$tier.json" || exit
    else
      cycles=2
      if [[ "$query" == q10 ]]; then cycles=1; fi
      "$PY" -B -m bench.h2o_suite_pandas --query "$query" --tier "$tier" \
        --input "$input" --scratch "$CHECKS" --baseline-checkout "$BASELINE" \
        --baseline-library "$BASE_LIB" "${baseline_flags[@]}" --library "$LIB" \
        --cycles "$cycles" --seed 20261106 --out "$OUT/$query-$tier.json" || exit
    fi
  done
done
```
