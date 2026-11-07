# H2O joins from pandas on the M1 Ultra

The November 7, 2026 suite compares Metal Arrow, DuckDB and PyArrow from common pandas inputs through complete pandas results. The measured source is commit 95b3e7e295495b6b8c1e7d3549ca9a31d1ea4682. This run uses optimized categorical adapters for both peers, with all per-call preparation and output reconstruction included in timing.

<!-- h2o-join-results:start -->
All 210 warm-up and timed outputs passed exact full-payload validation across the ten cases. Each engine had one warm-up and six timed calls per case.

Metal Arrow had the lowest median in 2 of ten cases, DuckDB in 1, and PyArrow in 7. Across 60 paired rounds, Metal Arrow finished sole fastest 14 times, DuckDB 7 times, and PyArrow 39 times.

Median wall-clock times are milliseconds. Bold marks the lowest unrounded median at each size.

| Case | 10M Metal Arrow | 10M DuckDB | 10M PyArrow | 100M Metal Arrow | 100M DuckDB | 100M PyArrow |
|---|---:|---:|---:|---:|---:|---:|
| J1 | 196.71 | 255.73 | **125.57** | 2,155.49 | 5,082.57 | **1,101.62** |
| J2 | 230.39 | 290.55 | **137.42** | 2,968.25 | 7,298.82 | **1,421.86** |
| J3 | **73.39** | 478.13 | 177.31 | **1,051.47** | 11,009.86 | 2,114.65 |
| J4 | 326.07 | 320.60 | **140.65** | 3,726.13 | 5,243.63 | **3,520.10** |
| J5 | 673.74 | **416.75** | 500.67 | 10,222.41 | 10,599.77 | **7,749.30** |

The ranges cover all six timed calls in milliseconds. Round wins count the sole fastest of the three engines within each interleaved round, in Metal Arrow / DuckDB / PyArrow order.

| Case | Metal Arrow min–max | DuckDB min–max | PyArrow min–max | Lowest median | Round wins |
|---|---:|---:|---:|---|---:|
| [J1 · 10M](j1-10m.json) | 156.56–200.52 | 232.25–271.00 | 103.88–128.42 | PyArrow | 0 / 0 / 6 |
| [J2 · 10M](j2-10m.json) | 209.91–252.10 | 280.32–324.30 | 114.81–151.17 | PyArrow | 0 / 0 / 6 |
| [J3 · 10M](j3-10m.json) | 71.54–77.19 | 468.16–505.07 | 153.50–186.86 | Metal Arrow | 6 / 0 / 0 |
| [J4 · 10M](j4-10m.json) | 289.11–346.19 | 282.98–336.31 | 117.91–154.12 | PyArrow | 0 / 0 / 6 |
| [J5 · 10M](j5-10m.json) | 647.69–713.81 | 372.68–425.21 | 469.40–506.68 | DuckDB | 0 / 6 / 0 |
| [J1 · 100M](j1-100m.json) | 1,772.04–2,380.83 | 4,432.25–5,925.92 | 1,054.35–1,166.44 | PyArrow | 0 / 0 / 6 |
| [J2 · 100M](j2-100m.json) | 2,506.92–3,471.03 | 6,546.89–9,597.69 | 1,332.88–1,557.55 | PyArrow | 0 / 0 / 6 |
| [J3 · 100M](j3-100m.json) | 736.66–1,109.63 | 8,661.26–11,909.81 | 1,746.72–2,353.07 | Metal Arrow | 6 / 0 / 0 |
| [J4 · 100M](j4-100m.json) | 3,006.99–4,402.20 | 3,468.69–6,782.72 | 1,260.26–5,839.66 | PyArrow | 2 / 1 / 3 |
| [J5 · 100M](j5-100m.json) | 9,807.66–10,591.07 | 8,910.52–12,139.24 | 5,638.35–9,987.25 | PyArrow | 0 / 0 / 6 |

The 100M J4 samples overlap substantially: Metal Arrow beat PyArrow in three of six rounds despite a slightly higher median. PyArrow's variation occurred in the join and numeric-to-pandas stages; Arrow input conversion stayed at 218–220 ms. The 100M J5 Metal–DuckDB median gap was 3.7%, with Metal winning four of six rounds. The raw ranges and round counts give the scope of these close comparisons.

The measurements ran on a shared machine. Recorded one-minute load averages ranged from 10.06 to 12.08, and swap reported in use ranged from 13.36 to 25.99 GiB. These are point-in-time host readings. [Load and swap snapshots](run.json)
<!-- h2o-join-results:end -->

The five upstream questions join a left table of 10 million or 100 million rows with a small, medium, or equally large right table. Each right join key is unique. J1, J2, and J4 are inner joins from repeated left keys to one right row. J3 retains every left row. J5 joins two tables with unique integer join keys on both sides. Every question returns all input payload columns, coalesces the join key, and uses pandas suffixes _x and _y for overlapping non-key columns. [Pinned pandas definitions](https://github.com/duckdblabs/db-benchmark/blob/2f05a6fca95116ab65e9cf8af53f9dc144a8023f/pandas/join-pandas.py)

| Case | Upstream pandas operation | Right rows, 10M / 100M | Output width | Output rows, 10M | Output rows, 100M |
|---|---|---:|---:|---:|---:|
| J1 | x.merge(small, on="id1") | 10 / 100 | 9 | 8,998,860 | 89,997,128 |
| J2 | x.merge(medium, on="id2") | 10,000 / 100,000 | 11 | 8,998,412 | 89,995,511 |
| J3 | x.merge(medium, on="id2", how="left") | 10,000 / 100,000 | 11 | 10,000,000 | 100,000,000 |
| J4 | x.merge(medium, on="id5") | 10,000 / 100,000 | 11 | 8,998,412 | 89,995,511 |
| J5 | x.merge(big, on="id3") | 10,000,000 / 100,000,000 | 13 | 9,000,000 | 90,000,000 |

The upstream label “medium outer on int” for J3 corresponds to a left join in the executable pandas definition. It creates 1,001,588 unmatched right rows at 10M and 10,004,489 at 100M. Each right payload field is missing in these rows. J2 and J4 have identical match counts because id5 is the string encoding of id2.

The left table contains id1,id2,id3,id4,id5,id6,v1. The small right table contains id1,id4,v2, medium contains id1,id2,id4,id5,v2, and big contains id1,id2,id3,id4,id5,id6,v2. The three numeric IDs are int32. Their string counterparts are respectively "id" + id1, "id" + id2, and "id" + id3. The measures are float64. Every output retains the original payload, including overlapping fields from both sides.

The unchanged generator is pinned at 2f05a6fca95116ab65e9cf8af53f9dc144a8023f. It ran with seed 108, unsorted order, and zero missing values, using Rscript --vanilla join-datagen.R 1e7 0 0 0 and the same command with 1e8. The shared key domain is 90% of each side's domain, with 10% of keys exclusive to each side. Its SHA-256 is d59ddc78df4d6114ccc784fa8a3f9678b1977cfd83680767357877fa062dab9d. The saved pandas query source SHA-256 is ec3fe4c078288579ea6e5256705638d39a4d4ee5c3ad64cfa5d0dcf4f9d4e63d. [Pinned generator](https://github.com/duckdblabs/db-benchmark/blob/2f05a6fca95116ab65e9cf8af53f9dc144a8023f/_data/join-datagen.R)

Generation used R 4.2.2, data.table 1.18.6.1 with OpenMP and 20 threads, and Mersenne-Twister/Inversion/Rejection RNG settings. The data.table binary digest is 8fbac8f8a0204bb1a6512f10e10e4c60232d2120369c10535ca34a283f5b3622. The helper converted CSVs into uncompressed Arrow IPC/Feather V2 with 64 MiB CSV read blocks and explicit original types. It checked every value for missingness, numeric key bounds, distinct key counts, each derived string label, and finite measure bounds. Membership bitmaps established all match counts, RHS uniqueness, and the 90% common key domains. [Preparation helper](../../h2o_join_input.py)

Both source manifests include CSV hashes, Feather hashes, complete schemas, commands, runtime/package identity, and row/cardinality checks. Independent rehashing of both upstream scripts and all sixteen CSV/Feather files confirmed their consistency. The complete local manifests and their hashes follow.

- [10M source manifest](10m-manifest.json) — 68bdc53c23328b03dac8d623cf3e5768460502baa6ff2cf89f5a0f42f4d3ff34
- [100M source manifest](100m-manifest.json) — 59ec05de98d761839e5fe57dc6b3c822e183c18b929e5e85b3ce0745cf3e0ee6

| Tier | Table | Feather file | SHA-256 |
|---|---|---|---|
| 10M | left | J1_1e7_NA_0_0.feather | 626fc6e84c18a13d2638873a3cacb81ffba6f1a9361054de2211f5c6a8ccce87 |
| 10M | small | J1_1e7_1e1_0_0.feather | 14c03b82a6344a9af1368f5e0d4823007f3b61fc7dfc043e383ae601bd7e5479 |
| 10M | medium | J1_1e7_1e4_0_0.feather | 8586fa83c2c3647f39719c3440d49168ec3d036e774de5ae657eeac7825b97d6 |
| 10M | big | J1_1e7_1e7_0_0.feather | 5e93e592a3dd424ad0082b2f1c7444f2c7eb9591e619914fb9ccb07f2cac6b1b |
| 100M | left | J1_1e8_NA_0_0.feather | 697cc63653513d423385eaafe76b25e4972554c04cd0de019f5c2ab10a554742 |
| 100M | small | J1_1e8_1e2_0_0.feather | 485db02c2e5878e57af1f8eb564a18678974cc204c0c249b99b6f1f965df82e9 |
| 100M | medium | J1_1e8_1e5_0_0.feather | 3bb5253f9a99bd8645ae1b78b8df9bac9fb2d5669d66b310c06c45f16388d42b |
| 100M | big | J1_1e8_1e8_0_0.feather | 7f2ccbce06e602dafc76ccde0a3de7cf9b159d9510ec1eb788fc6e593b73569d |

The host is a Mac Studio with an M1 Ultra, 20 CPU cores, 64 GPU cores, and 128 GiB unified memory, running macOS 26.5.1. The common environment is Python 3.14.2, pandas 3.0.5, NumPy 2.3.5, PyArrow 23.0.0, DuckDB 2.0.0, and Polars 1.40.0. DuckDB and PyArrow each use 20 compute threads. The Metal-enabled native library was built as RelWithDebInfo. Each Metal Arrow context has a 48 GiB memory budget. The native library SHA-256 is b704b8e88d63526c0bd4c6c3e06055620140ff8b28dae654a13c80a80cbadb50. The metallib SHA-256 is 998238ccfb278f7c2e1afec584117e6654eb80e511ee9a640de53a677f27a8f4. The run manifest records the serial process commands, source identity, build hashes and shared-machine snapshots. [Run manifest](run.json)

Both complete inputs are prepared as pandas DataFrames before timing and shared by the three engines. Numeric IDs remain NumPy int32, measures are float64, and string columns are categoricals with separate per-side dictionaries. The dictionaries include side-only labels, which matters for J4. Input encoding and category creation are recorded as setup. Every timed query builds its own join state and constructs the complete output columns. The return value is an eager pandas DataFrame with a fresh RangeIndex. String columns retain categorical storage, numeric columns retain int32, and measures are float64. In J3, missing right integer payloads promote to float64/NaN in all three engines. J4 retains the left categorical key dictionary. Validation compares logical labels and permits equivalent dictionary representations.

The timer includes each engine's per-call input preparation or conversion, join execution, suffix/column projection and complete pandas output. Fixture reads, common frame setup, reusable native context and DuckDB connection creation, independent reference preparation, garbage collection and correctness checking occur outside timing. DuckDB creates a dry plan during setup for EXPLAIN; every measured call repeats its actual code projection, categorical key alignment and registration inside the timer.

Metal Arrow calls ma.join_unique(left, right, on=key, how=how, suffixes=("_x", "_y"), execution="gpu", output="pandas"). It aligns categorical join dictionaries, takes fresh int32 snapshots of both join keys, runs the native GPU lookup, and gathers payload with pandas CPU operations. Inner joins select matching left rows. A left join can share unchanged left blocks under pandas copy-on-write. Import counters cover key snapshots totaling 4 * (left_rows + right_rows) bytes. Payload selection, category dictionaries, and output storage also consume memory. Every sample records GPU operations/dispatches, imports/cache hits, and native allocator peaks. The allocator peak covers native storage accounting; process RSS has a broader scope.

Both peers use the same public category-code adapter inside every timed call. It creates pandas views of all numeric columns and categorical codes, then aligns J4's right join-key codes by exact Arrow label lookup. Distinct right-only labels receive distinct codes beyond the left dictionary domain. All payload columns remain in the numeric frames. The result adapter reconstructs writable categorical pandas columns with the original dictionaries and promotes missing int32 payloads to float64/NaN. The final result keeps the common column names, order and logical labels.

PyArrow converts both numeric pandas frames with Table.from_pandas, executes native Table.join with all payload columns, converts the numeric result with .to_pandas(), and reconstructs the categorical result. Every step is inside the timer. Per-sample diagnostics also record input preparation, Arrow conversion, the join, numeric pandas conversion and categorical assembly.

DuckDB registers both numeric frames inside each timed call, executes the full SQL join and suffix projection, exports the numeric result with .df(), and reconstructs the categorical result. Its input preparation, registration, query/fetch and pandas assembly intervals are recorded separately as components of the end-to-end measurement. [Shared categorical adapters](../../h2o_join_materialize.py)

The earlier dictionary-table Arrow route and a small paired adapter probe exposed a substantial materialization/representation cost. Those completed diagnostic receipts are preserved with their own source identities. The final comparison uses the common numeric category-code path above, selected before the complete replacement suite started. [Adapter selection diagnostics](diagnostics/README.md)

The harness runs one query and size per process. The selected --cycles 1 setting gives each engine one warm-up and six timed calls, covering every permutation of the three engines once. The completed schedule produced 21 checked outputs per case and 210 across all ten cases. Benchmark processes run sequentially after data preparation. [Harness](../../h2o_join_pandas.py)

The independent Polars reference joins the original key columns and records each existing unique left id3 plus its matched right row position. The synthetic right position belongs to the external reference only; the timed tables keep all original upstream columns. Polars checks RHS key uniqueness. Reference row counts and unmatched counts must match the manifest before samples run.

After every warm-up and timed call, verification covers all payloads in 262,144-row batches. It maps each original left id3 to the left and independently matched right rows, then compares every key and payload against the input. Checks include exact names/column order, row count, RangeIndex, logical labels, missing-value masks, and integer/float values. Categorical codes are compared directly only after dictionary equality; otherwise labels are decoded within the bounded batch. For J3, every promoted numeric payload and its missing-value mask are checked exactly. Full left-ID coverage rejects missing, repeated, and unexpected rows. Engine output order is reconciled through these identities. The scope is full output equality for the canonical finite inputs. [Validator](../../h2o_join_oracle.py)

This suite covers unique-right inner joins and a unique-right left join on unsorted inputs without missing source values. All five cases materialize most or all left rows, including 90 million J5 rows and 100 million J3 rows at the larger scale. Those full result sizes and categorical materialization are part of the workload. The comparison measures the frozen optimized categorical adapters described above.

Before the final two-line signed-int32-key validation guard, the full native CTest suite passed 43/43 with Metal and 22/22 in the CPU-only build. The Python suites ran 303 tests with 9 skips on Metal and 300 tests with 41 skips on CPU. After the guard, the focused native join suite passed 13 tests with one opt-in test skipped in each build. The final six benchmark-adapter tests passed, and all five small harness cases passed 105 full-output validations. These software checks are separate from the 210 full-size benchmark validations. [Public API tests](../../../tests/s1/test_join_unique.py) · [Native join tests](../../../tests/s1/test_native_relational_join.py) · [Benchmark adapter tests](../../../tests/s1/test_h2o_join_benchmark.py)

For reproduction, check out commit 95b3e7e and use the package versions above. Set PY to that interpreter, DATA to a fresh external data directory, CHECKS to an external reference directory, OUT to fresh results, and R_LIB to the isolated data.table library. Data preparation completes before timings begin. [Benchmark harness](../../h2o_join_pandas.py)

~~~bash
mkdir -p "$DATA" "$CHECKS" "$OUT"
curl -fSLo "$DATA/join-datagen.R" https://raw.githubusercontent.com/duckdblabs/db-benchmark/2f05a6fca95116ab65e9cf8af53f9dc144a8023f/_data/join-datagen.R
curl -fSLo "$DATA/join-pandas.py" https://raw.githubusercontent.com/duckdblabs/db-benchmark/2f05a6fca95116ab65e9cf8af53f9dc144a8023f/pandas/join-pandas.py
export PYTHONPATH="$PWD/python" POLARS_MAX_THREADS=20 MA_MEMORY_LIMIT=51539607552
"$PY" -B -m bench.h2o_join_input --directory "$DATA" --rows 10000000 --generate --r-library "$R_LIB"
"$PY" -B -m bench.h2o_join_input --directory "$DATA" --rows 100000000 --generate --r-library "$R_LIB"
cmake -S . -B .build/h2o-joins -DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build .build/h2o-joins --target macore -j 8
LIB="$PWD/.build/h2o-joins/libmetalarrow.dylib"
for tier in 10m 100m; do
  for query in j1 j2 j3 j4 j5; do
    "$PY" -B -m bench.h2o_join_pandas --manifest "$DATA/$tier-manifest.json" --query "$query" --library "$LIB" --scratch "$CHECKS" --cycles 1 --seed 20261107 --out "$OUT/$query-$tier.json" || exit
  done
done
~~~

For existing canonical CSVs, omit --generate; the helper checks and converts them. A newly generated manifest can have a different digest because it records local paths and timestamps. Compare the CSV and Feather content digests to reproduce the data. Both source manifests accompany this report. The run and query receipts record all reference hashes. Large row-index reference files can be regenerated with the recorded Polars version.
