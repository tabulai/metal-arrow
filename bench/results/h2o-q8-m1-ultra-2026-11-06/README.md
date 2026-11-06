# H2O Q8 grouped top two on Apple M1 Ultra

The direct Metal Arrow operator returned both largest values for each of one million groups in **58.43 ms** from 100 million resident rows. This was 15.60× as fast as the previous Metal sort-based path and 15.15× as fast as DuckDB on this machine.

## Four-engine comparison

Median elapsed milliseconds after one warm-up for each engine. Each four-round block places each engine once in every position and each ordered pair once in adjacent positions. The 10M tier has eight rounds and the 100M tier has four. Each speedup divides a comparator’s median by direct Metal’s median.

| Rows | Output rows | Previous Metal (ms) | Direct Metal (ms) | DuckDB (ms) | PyArrow (ms) | vs previous | vs DuckDB | vs PyArrow |
|---|---|---|---|---|---|---|---|---|
| 10M | 200,000 | 76.51 | 11.78 | 69.23 | 1,475.78 | 6.50× | 5.88× | 125.33× |
| 100M | 2,000,000 | 911.40 | 58.43 | 885.02 | 35,413.95 | 15.60× | 15.15× | 606.14× |

The four 100M direct Metal observations ranged from 21.28 to 104.53 ms. Their median describes this run on a shared workstation. A long-run latency distribution would require more blocks.

All engines started from resident inputs and produced complete key and value columns. Both Metal arms include the final gather. PyArrow filtered, sorted by key ascending and value descending, and retained up to two rows per key. DuckDB used `CREATE OR REPLACE TEMP TABLE answer AS SELECT id6, unnest(max(v3, 2)) AS v3 FROM x WHERE v3 IS NOT NULL GROUP BY id6`, including materialization and replacement on the same connection. Its conversion of that completed table to Arrow for verification was timed separately. The median conversion costs were 0.55 ms at 10M and 1.17 ms at 100M. [10M raw samples](10m.json) · [100M raw samples](100m.json)

The previous path sorted row positions by value, gathered values and keys, stably sorted by key, then used group boundaries to gather the two leading members. The direct path indexes a small state table by integer group code. Its first GPU pass finds the two highest 32-bit prefixes of the ordered float64 bit patterns. A second pass compares full 64-bit ranks for qualifying rows, breaking ties by original row position. Counts and a prefix scan compact the winning positions, then an indexed table gather materializes both output columns. Tied values retain their multiplicity. [GPU selection](../../../src/kernels/group_top2.metal) · [Native dispatch and compaction](../../../src/runtime/gpu_group_top2.cpp) · [Public operation](../../../python/metal_arrow/relational.py)

| Rows | Previous dispatches | Previous GPU ms | Previous peak MiB | Direct dispatches | Direct GPU ms | Direct peak MiB |
|---|---|---|---|---|---|---|
| 10M | 70 | 59.95 | 620.5 | 10 | 2.15 | 121.4 |
| 100M | 70 | 813.60 | 6,203.2 | 10 | 27.56 | 1,213.3 |

GPU time sums command-buffer execution intervals within each query. Peak memory is the native context’s high-water mark through the sampled calls, including its charged cache. Inputs to each Metal arm occupied 12 bytes per row. The resident timer excludes snapshot creation, reading Feather, setup, the first query, and correctness checks. Setup and first-query timings for every arm are recorded in the raw JSON.

## Consecutive Metal calls

In six additional paired rounds per size, each Metal route ran twice in immediate
succession. The timer covered the second complete call. Both routes used the same
inputs, binaries and Polars reference as the four-engine comparison. The order
of the two routes alternated each round. All measured results matched the
reference, and the direct path won all six pairs at each size.

| Rows | Previous Metal median | Direct Metal median | Direct range | Speedup |
|---:|---:|---:|---:|---:|
| 10M | 59.87 ms | 2.89 ms | 2.79–3.49 ms | 20.74× |
| 100M | 819.73 ms | 23.80 ms | 22.17–29.84 ms | 34.44× |

In the four-engine run, a CPU query and result verification could intervene
between GPU calls. These consecutive-call timings describe repeated use of
one Metal route. [10M pairs](10m-warm.json) · [100M pairs](100m-warm.json)

## From pandas input to pandas output

A separate diagnostic started from a prepared pandas DataFrame, called `metal_arrow.group_top_two(frame, 'id6', 'v3', execution='gpu')`, and returned a pandas DataFrame. Each call included Arrow stream conversion, deriving the group-code bound from the keys, importing the two foreign columns, running the GPU selection and gather, and converting the result back to pandas. The table separates initial frame and context setup from the first call and subsequent median.

| Rows | Build frame (ms) | Metal context (ms) | First call (ms) | Timed calls | Median (ms) | Imported MB per call |
|---|---|---|---|---|---|---|
| 10M | 25.75 | 0.64 | 40.12 | 3 | 31.29 | 120 |
| 100M | 261.96 | 0.64 | 439.43 | 3 | 290.46 | 1,200 |

## Inputs, validation and provenance

Mac Studio with an Apple M1 Ultra, 20 CPU cores, 64 GPU cores and 128 GiB of unified memory. Both DuckDB and PyArrow used 20 threads. The recorded environment was `macOS-26.5.1-arm64-arm-64bit-Mach-O`, Python 3.14.2, NumPy 2.3.5, PyArrow 23.0.0, DuckDB 2.0.0, pandas 2.3.3 and Polars 1.40.0.

These were the H2O group-by generator’s K=100, unsorted, no-NA fixtures. The int32 key `id6` ranges from 1 to N/100 and the float64 value is `v3`. The resident native run received the generator’s exclusive bound N/100 + 1 after checking the actual key range. Every timed and warm-up output, including the pandas output, matched the complete Polars reference after sorting by both columns. The comparison checks exact values and multiplicities. The direct operation allows nonnegative int32 codes below a declared bound up to 2²⁰ and fewer than 2³² rows. Null keys, null values and NaNs are skipped. Equal values retain original input order, and a singleton contributes one result. The timing fixtures contain finite nonnegative values. [Oracle hashes and independent checks](oracles.json) · [Fixture generator](../../h2o_input.py)

<details>
<summary>Recorded SHA-256 digests</summary>

| Artifact | SHA-256 |
|---|---|
| Previous native library | `ad911ec1735c20570d8bedabd6b3cd339c850ae916291f53dd64f72f58c9d80f` |
| Direct native library | `96f9c238628339f2debaa5d3def97e4b29e65c8c454dc1b8afbbe42b9166f09c` |
| Q8 harness | `51beeeb4c94d7dbe536413e7df135e1452679fd0399456ec9de0118f5e677696` |
| 10M Feather input | `ad0a5577fc1d5f44597732f7074e261724b7f962239c622f581a520a44f40d6f` |
| 10M Polars reference | `0bb98143af64c5a7c9c1165a0581417fca8a0dfbfccd3c2d048ad3813afd4f64` |
| 100M Feather input | `a8bf3248447b07767f81dff200839ec886bbefae940f4616e2cfe96419831f4d` |
| 100M Polars reference | `20a9f489d128ee14136d060dc52e31ce419edb62beab059f884da757cbc2ea5a` |

</details>

## Reproduce

Run from the candidate checkout. Set `BENCH_PYTHON` to the interpreter with the versions above, `H2O_DATA` to the fixture directory, `H2O_CHECKS` to a scratch directory for Polars references, `BASELINE_LIBRARY` and `CANDIDATE_LIBRARY` to the corresponding native libraries, and `RUN_OUT` to a fresh output directory. Generate the Feather inputs using the pinned instructions in the input helper. Build both libraries with Metal enabled. When rebuilding the baseline from the documented source, set `BASELINE_SHA256` to its verified build digest. With that variable unset the harness checks the archived baseline digest. [Q8 harness](../../h2o_q8_paired.py) · [Input helper](../../h2o_input.py)

```bash
export PYTHONPATH="$PWD/python"
mkdir -p "$H2O_CHECKS" "$RUN_OUT"
baseline_opt=()
if [[ -n "${BASELINE_SHA256:-}" ]]; then baseline_opt=(--baseline-sha256 "$BASELINE_SHA256"); fi
for tier in 10m 100m; do
  if [[ "$tier" == 10m ]]; then scale=1e7; cycles=2; else scale=1e8; cycles=1; fi
  input="$H2O_DATA/G1_${scale}_1e2_0_0.feather"
  "$BENCH_PYTHON" -B -m bench.h2o_run --engine polars --queries q8 --repeat 1 \
    --input "$input" --scratch "$H2O_CHECKS" --out "$RUN_OUT/$tier-polars.json"
  "$BENCH_PYTHON" -B -m bench.h2o_q8_paired --input "$input" --scratch "$H2O_CHECKS" \
    --baseline-library "$BASELINE_LIBRARY" "${baseline_opt[@]}" --library "$CANDIDATE_LIBRARY" \
    --cycles "$cycles" --pandas-repeats 3 --out "$RUN_OUT/$tier.json"
  "$BENCH_PYTHON" -B -m bench.h2o_q8_warm --primary "$RUN_OUT/$tier.json" \
    --scratch "$H2O_CHECKS" --pairs 6 --out "$RUN_OUT/$tier-warm.json"
done
```
<!-- end generated Q8 report -->

The baseline source was `de83e26b80d4dd5df234fa65faba057b125d7cc9` and the
implementation was `d5987ae20c327c6321697950c1a3903a4c24f439`. Both native
builds used `-DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo`. The
candidate passed all 43 CTest cases and 40 Python tests across native group
operations, the public relational API and ABI coverage. Native group tests ran
with Metal API and shader validation and poisoned output buffers. Additional
tests ran against the CPU-only build. Both timed fixtures contained distinct
first and second values within every group. Separate tests checked duplicate
maxima, signed zeros, neighboring float64 values, infinities, nulls and NaNs.
