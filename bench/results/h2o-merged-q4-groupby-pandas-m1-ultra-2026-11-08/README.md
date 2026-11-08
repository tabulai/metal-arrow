H2O group-by rerun — merged main on M1 Ultra, November 8, 2026

Source `7021e1fc45a7b486a63607ccf591273e83dd8e9f` completed all ten queries at 10M and 100M rows. The three requested engines produced **492 validated outputs**, including 60 warmups, across **144 timed rounds**. The unchanged four-arm schedules also produced **136 historical Metal outputs**, for 628 validations in total. Current Metal Arrow led 20/20 medians and was sole fastest in 144/144 rounds. Case-median ties: 0; timed-round ties: 0.

Lowest case medians, including ties: Metal Arrow 20/20, DuckDB 0/20, PyArrow 0/20; 0 tied cases. Sole-fastest timed rounds: Metal Arrow 144/144, DuckDB 0/144, PyArrow 0/144; 0 tied rounds.

Every table below compares only measured Metal Arrow, DuckDB and PyArrow. The historical before arm is preserved in raw receipts to retain the original execution schedule; it is from commit 540fdc2, not the immediately previous suite. Times are complete-call wall milliseconds; brackets contain minimum and maximum. All timed calls are retained and warmups are separate.

| Query | Rows | Metal Arrow ms | DuckDB ms | PyArrow ms | DuckDB/Metal medians | PyArrow/Metal medians |
|:---:|:---:|---:|---:|---:|---:|---:|
| Q1 | 10M | 2.959 [2.354, 3.865] | 5.387 [5.016, 5.759] | 32.131 [31.328, 35.555] | 1.821× | 10.860× |
| Q2 | 10M | 6.998 [6.291, 8.512] | 14.750 [14.134, 15.746] | 38.177 [36.838, 38.881] | 2.108× | 5.455× |
| Q3 | 10M | 65.323 [63.751, 68.265] | 123.838 [121.639, 127.922] | 88.911 [82.964, 98.097] | 1.896× | 1.361× |
| Q4 | 10M | 8.030 [7.291, 9.211] | 11.560 [10.998, 12.283] | 31.891 [30.920, 32.792] | 1.439× | 3.971× |
| Q5 | 10M | 21.854 [20.153, 22.434] | 50.953 [46.863, 52.749] | 73.173 [68.623, 89.454] | 2.332× | 3.348× |
| Q6 | 10M | 39.896 [38.785, 40.423] | 62.774 [59.135, 64.758] | 233.777 [224.529, 253.662] | 1.573× | 5.860× |
| Q7 | 10M | 13.008 [11.799, 13.722] | 118.059 [115.926, 120.058] | 84.042 [82.618, 93.396] | 9.076× | 6.461× |
| Q8 | 10M | 8.024 [7.913, 8.948] | 74.224 [71.353, 77.079] | 133.933 [132.110, 142.907] | 9.250× | 16.691× |
| Q9 | 10M | 12.801 [12.420, 14.232] | 19.514 [19.306, 20.604] | 44.265 [43.884, 55.532] | 1.524× | 3.458× |
| Q10 | 10M | 192.730 [180.576, 203.929] | 351.039 [329.182, 372.306] | 967.250 [953.900, 989.730] | 1.821× | 5.019× |
| Q1 | 100M | 9.990 [9.042, 17.864] | 34.613 [31.337, 37.183] | 283.202 [279.536, 284.428] | 3.465× | 28.347× |
| Q2 | 100M | 36.634 [32.424, 39.950] | 107.596 [100.820, 111.110] | 306.848 [304.097, 316.407] | 2.937× | 8.376× |
| Q3 | 100M | 919.192 [865.067, 960.529] | 1454.387 [1442.194, 1651.643] | 1974.693 [1946.017, 2018.721] | 1.582× | 2.148× |
| Q4 | 100M | 52.476 [35.432, 56.998] | 85.314 [81.761, 88.749] | 277.088 [269.663, 281.593] | 1.626× | 5.280× |
| Q5 | 100M | 337.395 [303.047, 403.045] | 563.835 [551.093, 629.842] | 1676.689 [1639.857, 1696.998] | 1.671× | 4.970× |
| Q6 | 100M | 412.488 [363.860, 434.921] | 597.818 [574.202, 611.223] | 1962.694 [1871.605, 2232.676] | 1.449× | 4.758× |
| Q7 | 100M | 143.472 [122.080, 150.464] | 1381.268 [1352.252, 1488.645] | 1941.276 [1923.229, 1985.045] | 9.627× | 13.531× |
| Q8 | 100M | 83.270 [54.632, 91.889] | 932.988 [902.158, 951.275] | 3049.131 [3008.725, 3136.723] | 11.204× | 36.617× |
| Q9 | 100M | 78.099 [75.731, 102.225] | 138.191 [132.710, 146.773] | 372.043 [365.469, 379.368] | 1.769× | 4.764× |
| Q10 | 100M | 3502.088 [3152.201, 3733.523] | 4399.869 [3513.345, 6221.500] | 16535.871 [12306.109, 17023.504] | 1.256× | 4.722× |

Ratios above 1 favor Metal Arrow. Ratios of medians differ from matched-round ratios; the latter retain all ordering effects in the original schedule.

| Query | Rows | Rounds | Metal faster vs DuckDB / PyArrow | Median round ratio vs DuckDB / PyArrow | Current input snapshots / bytes | Validations: requested / historical |
|:---:|:---:|---:|---:|---:|---:|---:|
| Q1 | 10M | 8 | 8 / 8 | 1.801 / 10.919 | 2 / 50,000,000 | 27 / 9 |
| Q2 | 10M | 8 | 8 / 8 | 2.144 / 5.353 | 3 / 60,000,000 | 27 / 9 |
| Q3 | 10M | 8 | 8 / 8 | 1.894 / 1.329 | 3 / 160,000,000 | 27 / 9 |
| Q4 | 10M | 8 | 8 / 8 | 1.423 / 3.956 | 4 / 200,000,000 | 27 / 9 |
| Q5 | 10M | 8 | 8 / 8 | 2.328 / 3.376 | 4 / 200,000,000 | 27 / 9 |
| Q6 | 10M | 6 | 6 / 6 | 1.586 / 5.837 | 3 / 160,000,000 | 21 / 0 |
| Q7 | 10M | 8 | 8 / 8 | 9.110 / 6.798 | 3 / 120,000,000 | 27 / 9 |
| Q8 | 10M | 8 | 8 / 8 | 9.184 / 16.660 | 2 / 120,000,000 | 27 / 9 |
| Q9 | 10M | 6 | 6 / 6 | 1.551 / 3.478 | 4 / 130,000,000 | 21 / 0 |
| Q10 | 10M | 4 | 4 / 4 | 1.828 / 5.094 | 7 / 260,000,000 | 15 / 5 |
| Q1 | 100M | 8 | 8 / 8 | 3.346 / 28.287 | 2 / 500,000,000 | 27 / 9 |
| Q2 | 100M | 8 | 8 / 8 | 2.942 / 8.555 | 3 / 600,000,000 | 27 / 9 |
| Q3 | 100M | 8 | 8 / 8 | 1.614 / 2.167 | 3 / 1,600,000,000 | 27 / 9 |
| Q4 | 100M | 8 | 8 / 8 | 1.646 / 5.261 | 4 / 2,000,000,000 | 27 / 9 |
| Q5 | 100M | 8 | 8 / 8 | 1.671 / 4.950 | 4 / 2,000,000,000 | 27 / 9 |
| Q6 | 100M | 6 | 6 / 6 | 1.464 / 4.767 | 3 / 1,600,000,000 | 21 / 0 |
| Q7 | 100M | 8 | 8 / 8 | 9.517 / 13.494 | 3 / 1,200,000,000 | 27 / 9 |
| Q8 | 100M | 8 | 8 / 8 | 11.261 / 37.209 | 2 / 1,200,000,000 | 27 / 9 |
| Q9 | 100M | 6 | 6 / 6 | 1.757 / 4.755 | 4 / 1,300,000,000 | 21 / 0 |
| Q10 | 100M | 4 | 4 / 4 | 1.255 / 4.741 | 7 / 2,600,000,000 | 15 / 5 |

Canonical input scope: seed 108, K=100, unsorted and no source missing values. Each Q10 row has a unique six-key tuple: the 10M and 100M fixtures therefore return 10M and 100M rows and exercise the unique-group path. All Q10 timings include full output materialization; ranges appear in the main table.

Q1–Q5, Q7 and Q8 use two balanced four-arm cycles (eight rounds); Q10 uses one cycle (four). These schedules retain historical before, current candidate, DuckDB and PyArrow. Q6/Q9 use all six permutations of three arms. Every case uses one separately timed and validated warmup per arm. The original seed 20261106, exact per-case scratch paths, historical checkout/native image and committed workers are preserved. Only current native-library and output paths were substituted in the archived prior command plan.

**Timing boundary:** Metal includes fresh snapshots and fully materialized pandas output; PyArrow includes pandas-to-Arrow conversion and output materialization. DuckDB frame registration happens once outside timing; each timed call executes the query on that registered PANDAS_SCAN and returns `.df()`. This is the original group-by protocol and differs from the join benchmark’s registration boundary. Common input loading, frame/context preparation, garbage collection, oracle preparation and validation are outside timing. All three engines finish with materialized pandas outputs.

The unchanged worker verifies every result against the full Polars oracle, including keys, output rows and dtypes. Q10 checks all six key values, counts, sums and complete group coverage through 16 partitioned reference shards and three exact dictionaries. Integer/key and Q8 top-two results are exact. Floating sums/means/std use absolute and relative tolerances 1e-11; finite recorded maximum errors are retained rather than incorrectly treating absolute 1e-11 as the full tolerance. Q6 medians are exact. Q9 verifies the Pearson domain and NaN mask, compares |r| with absolute 2e-14/relative 1e-11 tolerances, and independently compares exact rational centered integer moments. The audit verifies these complete recorded checks and unchanged validator source; it does not claim to rerun output arrays from timing JSON.

All current Metal calls make the required fresh input snapshots and perform positive GPU work. Q8’s two registered temporary inputs are part of its preserved adapter, not cached pandas input values; input-value hits remain zero. Q6 performs GPU grouping and a native CPU median/std finisher. PyArrow Q6 uses grouped lists/stddev plus exact per-group quantiles (2 workers at 10M, 8 at 100M); PyArrow Q8 and Q9 retain their published top-two and streaming Acero adapters.

Host: Apple M1 Ultra, 20 CPU cores, 64 GPU cores, 128 GiB RAM, macOS 26.5.1. Native budget 48 GiB; DuckDB, PyArrow and Polars oracle threads 20. Packages: Python 3.14.2, pandas 3.0.5, NumPy 2.3.5, DuckDB 2.0.0, PyArrow 23.0.0, Polars oracle 1.40.0. UTC interval: 2026-11-08T15:36:44.123690+00:00 through 2026-11-08T15:48:41.153383+00:00.

The host was shared and unisolated. Start/end load averages, aggregate GPU utilization and swap snapshots are retained; no specific background-process counts are inferred. Ranges and all slow calls remain visible. This rerun does not isolate the cause of differences from an earlier run.

[Independent audit](audit.json): 628 complete recorded validations. Large-file policy: rehashed during audit. The [preflight](input-preflight.json) verified canonical fixture/reference/native bytes before timing. The native binaries were built and qualified from `b63bddbe0f9d8051184801a98fb2dd49804af0a8` and reused for merged `7021e1fc45a7b486a63607ccf591273e83dd8e9f`. The [reused qualification](qualification/checks.json) retains its original timestamps and records **787 passes and 95 explicit skips**, with no failures or errors, across eight CPU/Metal/native/Python/integration/compatibility scopes. No fresh build or test run from `7021e1f` is claimed. Exact protected-source Git mode/blob equality is recorded [before](source-equality-start.json) and [after](source-equality-end.json) timing; runtime, Python, workers, tests and vendored dependencies are included, while benchmark result archives are excluded. [run.json](run.json) stores exact argv, declared/inherited environment information, log/result hashes and source/native pins. Logs and raw receipts retain every warmup, round, validation and historical control.

| Identity | Commit / SHA-256 |
|:---|:---|
| Measured merged source | `7021e1fc45a7b486a63607ccf591273e83dd8e9f` |
| Native build/qualification source | `b63bddbe0f9d8051184801a98fb2dd49804af0a8` |
| Reused native | `f7ae2b7251d4715e13ab2986da4eb778609897ed55104720f17666edb32a3f26` |
| Reused shaders | `a81962de7e14510e62905467d735f153e15b720f9e6339e90ddfa3a4fdf7a0ba` |
| Reused qualification checks | `e07fa750a123252a1a02e08dc585121e1a8d6320a3a403b68a4ceea89ceb83e4` |
| Source equivalence before | `a0fc2e0d16f462bca5313c31f49b0932642731dbd501b10e0e8bf1930af8706e` |
| Source equivalence after | `a0fc2e0d16f462bca5313c31f49b0932642731dbd501b10e0e8bf1930af8706e` |
| Source manifest | `35ef1d374f886199240e2a512fcc58bac10368359029bfd4c0808b9b26fcdb86` |
| Historical source | `540fdc2bcd5f1fb0f7f5c2711a73eb98e721ca89` |
| Historical native | `d4db726ca820d0e9a974b95fdfd6bf49b2b5a34585eb708f346db672d8798ff0` |
| Prior command receipt | `dfc7edf2c9b2175a6815705ec564990c607069b45371fd0dd742d4760b336fd9` |
| Input preflight | `202d0374ba8f43bea79cdd6c123e8fce5cddc2262bc57cefbc37ed692f344724` |
| Run receipt | `bf51cbdb7c82280b9354ca03974bc0b9902f318906409bf84c15a61c37e43fc5` |
| Auditor | `5bf9edd5c5c30db6620a9006f9a25d5b407ad8b7700ebe9263461244476ad8e4` |
| Report writer | `24520ee3db0e38651275d5a0bd03c5506bfc8a7e39c343814d29dd224890b1ff` |

For replay, use the exact worker commands recorded in run.json with checked-out source `7021e1f`, verified native/fixture paths and the recorded environment, selecting fresh output paths. The archived serial runner preserves the original orchestration and requires both HEAD and origin/main to equal `7021e1f`. After a later merge advances origin/main, that historical-main guard intentionally prevents a literal runner replay; do not alter remote refs. The original orchestration and post-run audit commands, applicable while those pinned checkout conditions hold, are:

```sh
/Users/tunguz/Programming/metal-arrow/.build/h2o-import-venv/bin/python -B run_suite.py --out /absolute/path/to/fresh-report
/Users/tunguz/Programming/metal-arrow/.build/h2o-import-venv/bin/python -B audit_results.py --report-dir /absolute/path/to/fresh-report > /absolute/path/to/fresh-report/audit.json
```

The scripts retain original absolute source/build/input locations. Archive the reviewed auditor with its digest before rendering. Optional `--rehash-large` rechecks payload bytes after timing. The writer creates the report README and can replace only the H2O group-by section of the main README when explicitly invoked with `--update-main-readme`. It preserves the earlier paired Q4 evidence from the measured commit and updates only its historical framing. All join and other benchmark sections remain outside that replacement.

[Previous all-ten-query measurements](../h2o-merged-groupby-pandas-m1-ultra-2026-11-08/README.md) · [Earlier paired Q4 optimization evidence](../h2o-q4-variability-pandas-m1-ultra-2026-11-08/README.md).
