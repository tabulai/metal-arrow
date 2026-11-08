# H2O group-by results on M4 Max — November 8, 2026

Measured merged source: `2b931173d73b14ff437ff680ba8146436f4524f3`. Fresh M4 builds and validation precede this run.

Apple M4 Max: 16 CPU cores, 40 GPU cores, 128 GiB RAM, macOS 26.6.2. Python 3.14.2, NumPy 2.3.5, pandas 3.0.5, DuckDB 2.0.0, PyArrow 23.0.0 and Polars oracle 1.40.0. DuckDB, PyArrow and Polars use 16 threads; Metal has a 48 GiB native memory budget.

Run interval (UTC): 2026-11-08T20:45:43.657173+00:00 through 2026-11-08T20:51:50.754225+00:00.

Metal Arrow includes fresh pandas input snapshots, native execution and fully materialized pandas output. PyArrow includes pandas-to-Arrow conversion and pandas output. **DuckDB registration is outside the timer**; the timed call executes the registered pandas scan and returns `.df()`. Shared input loading, frame/context setup, garbage collection, oracle preparation and validation are outside timing.

Q1–Q5, Q7 and Q8 use eight balanced timed rounds; Q10 uses four; Q6 and Q9 use all six three-engine permutations. One separately recorded warmup per arm is excluded from medians. The original schedules retain a historical Metal `540fdc2` arm for eight queries, built afresh on the M4 and excluded from the displayed results and winner counts. All **492 outputs from the three reported engines** passed full validation; **136 historical outputs** also passed (**628 total**). All samples are retained.

The same canonical unsorted fixtures use seed 108, K=100 and no source missing values. Q10 has one distinct six-key tuple per input row and materializes all 10M/100M rows. Keys, integer results, Q8 top-two values and Q6 medians are exact; other floating aggregates use the existing tolerances. Q9 is checked against Polars and exact rational centered moments.

Q6 uses GPU grouping with a native CPU exact-median/sample-standard-deviation finisher. PyArrow Q6 uses grouped lists and per-group exact quantiles (2 workers at 10M, 8 at 100M); Q8 retains its top-two adapter, and Q9 its streaming Acero integer-moment composition. An archived, checked shim changes only CPU thread settings and related diagnostic messages from 20 to 16; the Q6 quantile task partitioning follows that setting. Query logic, timing boundaries, validation and execution order are unchanged. Production Metal Arrow source is unmodified.

Lowest case medians, including ties: Metal Arrow 20/20; DuckDB 0/20; PyArrow 0/20. Sole-fastest timed rounds: Metal Arrow 142/144; DuckDB 2/144; PyArrow 0/144. Tied cases: 0; tied rounds: 0.

Times below are milliseconds: median [minimum, maximum]. Historical-arm samples remain in the raw receipts.

| Query | Rows | Metal Arrow ms | DuckDB ms | PyArrow ms | DuckDB / Metal | PyArrow / Metal |
|---|---|---:|---:|---:|---:|---:|
| Q1 | 10M | 2.287 [2.140, 2.437] | 3.027 [2.966, 3.319] | 19.017 [18.901, 20.989] | 1.324× | 8.316× |
| Q2 | 10M | 4.606 [4.453, 4.896] | 9.190 [9.036, 9.449] | 22.437 [22.289, 22.657] | 1.995× | 4.871× |
| Q3 | 10M | 36.942 [31.912, 42.829] | 71.222 [70.407, 74.895] | 54.536 [53.731, 57.709] | 1.928× | 1.476× |
| Q4 | 10M | 5.150 [4.968, 5.503] | 7.062 [7.018, 7.546] | 23.431 [22.865, 24.088] | 1.371× | 4.550× |
| Q5 | 10M | 9.070 [7.610, 13.262] | 33.754 [32.729, 34.992] | 49.904 [49.367, 53.869] | 3.721× | 5.502× |
| Q6 | 10M | 24.480 [23.732, 25.471] | 40.225 [38.885, 43.498] | 147.255 [143.782, 151.596] | 1.643× | 6.015× |
| Q7 | 10M | 9.205 [8.221, 10.165] | 68.907 [65.909, 70.434] | 49.183 [48.669, 50.845] | 7.486× | 5.343× |
| Q8 | 10M | 8.968 [6.778, 9.379] | 44.152 [42.710, 48.451] | 92.605 [90.188, 95.371] | 4.923× | 10.326× |
| Q9 | 10M | 9.775 [6.192, 12.703] | 12.030 [11.894, 12.412] | 27.471 [27.215, 27.786] | 1.231× | 2.810× |
| Q10 | 10M | 95.255 [82.407, 101.786] | 196.904 [191.732, 215.168] | 603.524 [589.245, 621.932] | 2.067× | 6.336× |
| Q1 | 100M | 9.382 [9.197, 9.997] | 21.156 [21.027, 26.314] | 181.012 [179.760, 184.889] | 2.255× | 19.294× |
| Q2 | 100M | 20.995 [16.213, 29.282] | 71.226 [69.979, 73.322] | 206.642 [203.211, 208.715] | 3.393× | 9.843× |
| Q3 | 100M | 373.566 [317.786, 397.745] | 800.104 [786.319, 916.419] | 1,090.771 [1,082.045, 1,118.116] | 2.142× | 2.920× |
| Q4 | 100M | 25.549 [24.513, 32.451] | 59.358 [58.233, 64.169] | 227.467 [226.570, 230.243] | 2.323× | 8.903× |
| Q5 | 100M | 131.587 [72.190, 160.835] | 334.322 [325.933, 346.895] | 933.150 [925.969, 941.019] | 2.541× | 7.092× |
| Q6 | 100M | 199.136 [162.273, 205.388] | 375.181 [363.403, 398.839] | 1,225.910 [1,215.726, 1,324.009] | 1.884× | 6.156× |
| Q7 | 100M | 100.309 [79.139, 106.657] | 773.579 [763.761, 831.471] | 1,029.503 [1,022.591, 1,037.691] | 7.712× | 10.263× |
| Q8 | 100M | 60.297 [37.167, 73.050] | 517.522 [513.255, 530.751] | 1,573.882 [1,562.218, 1,589.318] | 8.583× | 26.102× |
| Q9 | 100M | 44.523 [31.760, 50.255] | 110.999 [107.272, 112.849] | 257.041 [252.594, 261.344] | 2.493× | 5.773× |
| Q10 | 100M | 909.949 [796.277, 1,311.407] | 1,888.687 [1,788.526, 1,973.117] | 7,361.937 [7,103.856, 8,408.920] | 2.076× | 8.090× |

Ratios above 1 favor Metal Arrow.

This was a shared, unisolated machine. The M1 and M4 tables are separate measurements with host-specific CPU thread counts (20 and 16); their differences do not isolate hardware effects. Raw timings, ranges and host load/power/GPU/swap snapshots are retained in the report.

Fresh qualification: ctest-metal: 45 passed, 0 skipped; s1-metal: 336 passed, 2 skipped; baseline-ctest-metal: 43 passed, 0 skipped. See [checks and build provenance](qualification/checks.json). No M1 qualification is substituted for M4 testing.

The [independent audit](audit.json) recomputes statistics and checks all recorded full-output validations, source/native identities, imported input bytes, CPU thread settings and execution schedules. The query workers performed full output validation during the run; the audit checks the receipts rather than claiming to rerun saved output arrays.

| Evidence | SHA-256 |
|---|---|
| Run receipt | `904a953a2660446a0bf7f64d5051c9348ba433912a9819eb4a7ba36aa4c020c3` |
| Audit receipt | `9636a8d11f5c1f24d92a92296a4106d06c835b826d1b1be2724b09c8ce74411e` |
| Fresh qualification | `22ced77bdbeee7180d30c4e6fa3b6f58a54c35436bf9e453eb2883736e4772e6` |
| Current native library | `919eeb406351b9604998840306dd959bbb9a17334aa66c263a4d26f1b2226698` |
| Current Metal shaders | `93c2189339cce279016b1e3b2bf31411a302404ea6a7c29372da20109b0b2783` |

Replay uses [run_suite.py](run_suite.py), [config.json](config.json), the archived source/thread shim and the exact commands in [run.json](run.json). Paths refer to the isolated M4 checkout, fresh builds and canonical staged fixtures. Use a fresh output directory; restore and verify the pinned source, package versions, fixture hashes and native/qualification identities before executing. The runner rejects a different host, dirty source, mismatched artifacts or active diagnostic instrumentation.

```sh
python -B run_suite.py --config config.json --out /absolute/path/to/new-report
```

The [thread shim manifest](worker-port/manifest.json) records original/executed hashes and exact differences. See [write_report.py](write_report.py) for deterministic rendering; `--check --main-readme /absolute/path/to/README.md` verifies the documents without editing them.
