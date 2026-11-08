Merged H2O join rerun — M1 Ultra, November 7, 2026

Merged version `af42894` completed J1–J5 at 10M and 100M rows against DuckDB and PyArrow. All **210 complete outputs** passed validation. Metal Arrow had the lowest median in **10/10** cases (including ties) and was the sole fastest engine in **60/60** timed rounds. Case-median ties: 0; timed-round ties: 0.

This is a fresh measurement of the merged implementation with a newly qualified native build. The join code, committed benchmark worker, shared peer adapter, canonical fixtures and validation rules are unchanged from the preceding optimization run. The [independently reconstructed source-equality receipt](qualification/merged-source-equality.json) binds all protected file modes and Git blobs across the prior measured and merged commits. Fresh qualification binds the actual current build. Historical before/after and diagnostic evidence remains linked separately below; differences between full-suite runs do not isolate an implementation improvement or regression.

Times are complete-call wall milliseconds from prepared pandas inputs through ordinary eager pandas outputs. Every engine has six timed samples per case. Tables show median [minimum, maximum]; all slow and transition calls are retained. Ratios are peer median divided by Metal median, so a value above 1 favors Metal.

| Query | Rows | Metal Arrow ms | DuckDB ms | PyArrow ms | DuckDB/Metal medians | PyArrow/Metal medians |
|:---:|:---:|---:|---:|---:|---:|---:|
| J1 | 10M | 28.873 [12.371, 40.228] | 257.399 [231.209, 311.903] | 119.423 [99.960, 125.960] | 8.915× | 4.136× |
| J2 | 10M | 30.558 [25.433, 49.741] | 291.005 [274.585, 342.720] | 127.973 [103.714, 133.059] | 9.523× | 4.188× |
| J3 | 10M | 73.919 [71.409, 77.930] | 492.180 [471.774, 517.735] | 167.699 [138.252, 176.248] | 6.658× | 2.269× |
| J4 | 10M | 35.817 [21.671, 58.722] | 321.795 [304.692, 350.714] | 149.228 [118.121, 153.452] | 8.985× | 4.166× |
| J5 | 10M | 82.233 [79.275, 92.903] | 391.079 [363.403, 471.214] | 491.866 [482.339, 523.350] | 4.756× | 5.981× |
| J1 | 100M | 342.436 [280.591, 428.422] | 2562.888 [2262.042, 2745.788] | 1110.436 [1045.000, 2307.850] | 7.484× | 3.243× |
| J2 | 100M | 521.283 [339.080, 1311.108] | 3689.158 [3582.870, 3902.262] | 1618.852 [1349.921, 2936.259] | 7.077× | 3.106× |
| J3 | 100M | 788.048 [742.967, 896.968] | 5355.243 [5135.007, 5451.257] | 1824.352 [1635.237, 3281.955] | 6.796× | 2.315× |
| J4 | 100M | 509.889 [342.405, 1338.091] | 3661.340 [3491.610, 3862.170] | 1672.678 [1167.363, 2580.241] | 7.181× | 3.280× |
| J5 | 100M | 2853.600 [1297.983, 2993.966] | 11561.203 [7681.755, 14158.599] | 6926.351 [5341.857, 8245.573] | 4.051× | 2.427× |

Matched-round comparisons retain the effect of each round’s shared conditions. Their median ratios differ from ratios of engine medians. Faster-round counts exclude ties.

| Query | Rows | Comparator | Same-round peer/Metal ratio: median [min, max] | Metal faster | Tied |
|:---:|:---:|:---|---:|---:|---:|
| J1 | 10M | DuckDB | 8.944 [7.753, 19.988] | 6/6 | 0 |
| J1 | 10M | PyArrow | 4.024 [3.131, 9.996] | 6/6 | 0 |
| J2 | 10M | DuckDB | 9.423 [6.890, 11.185] | 6/6 | 0 |
| J2 | 10M | PyArrow | 3.884 [2.675, 5.208] | 6/6 | 0 |
| J3 | 10M | DuckDB | 6.556 [6.161, 7.250] | 6/6 | 0 |
| J3 | 10M | PyArrow | 2.159 [1.923, 2.468] | 6/6 | 0 |
| J4 | 10M | DuckDB | 9.434 [5.972, 14.526] | 6/6 | 0 |
| J4 | 10M | PyArrow | 3.728 [2.592, 6.820] | 6/6 | 0 |
| J5 | 10M | DuckDB | 4.740 [4.428, 5.133] | 6/6 | 0 |
| J5 | 10M | PyArrow | 6.041 [5.276, 6.351] | 6/6 | 0 |
| J1 | 100M | DuckDB | 7.241 [6.402, 8.774] | 6/6 | 0 |
| J1 | 100M | PyArrow | 3.325 [2.440, 8.225] | 6/6 | 0 |
| J2 | 100M | DuckDB | 7.026 [2.976, 10.895] | 6/6 | 0 |
| J2 | 100M | PyArrow | 3.308 [1.113, 8.659] | 6/6 | 0 |
| J3 | 100M | DuckDB | 6.713 [5.965, 7.287] | 6/6 | 0 |
| J3 | 100M | PyArrow | 2.324 [1.823, 4.217] | 6/6 | 0 |
| J4 | 100M | DuckDB | 7.318 [2.717, 10.374] | 6/6 | 0 |
| J4 | 100M | PyArrow | 3.468 [1.047, 7.536] | 6/6 | 0 |
| J5 | 100M | DuckDB | 4.302 [2.613, 10.174] | 6/6 | 0 |
| J5 | 100M | PyArrow | 2.531 [1.840, 5.404] | 6/6 | 0 |

| Query | Rows | Sole-fastest rounds: Metal / DuckDB / PyArrow | Tied rounds | Full validations |
|:---:|:---:|---:|---:|---:|
| J1 | 10M | 6 / 0 / 0 | 0 | 21 |
| J2 | 10M | 6 / 0 / 0 | 0 | 21 |
| J3 | 10M | 6 / 0 / 0 | 0 | 21 |
| J4 | 10M | 6 / 0 / 0 | 0 | 21 |
| J5 | 10M | 6 / 0 / 0 | 0 | 21 |
| J1 | 100M | 6 / 0 / 0 | 0 | 21 |
| J2 | 100M | 6 / 0 / 0 | 0 | 21 |
| J3 | 100M | 6 / 0 / 0 | 0 | 21 |
| J4 | 100M | 6 / 0 / 0 | 0 | 21 |
| J5 | 100M | 6 / 0 / 0 | 0 | 21 |

All outputs contain the complete join payload. The independent Polars oracle checks every value and null mask against original source rows, exact dtypes and categorical dictionaries, and complete unique left-row coverage. Output order is not compared. Warmups are separately timed and validated but excluded from reported timing statistics.

| Query | Rows | Join / key | Output rows / columns | Fresh imports / bytes | New allocations: min–max | Cached reuses: min–max |
|:---:|:---:|:---|---:|---:|---:|---:|
| J1 | 10M | inner / `id1` | 8,998,860 / 9 | 10 / 270,000,130 | 0–0 | 38–38 |
| J2 | 10M | inner / `id2` | 8,998,412 / 11 | 12 / 270,190,000 | 0–0 | 44–44 |
| J3 | 10M | left / `id2` | 10,000,000 / 11 | 2 / 40,040,000 | 0–0 | 9–9 |
| J4 | 10M | inner / `id5` | 8,998,412 / 11 | 13 / 310,210,000 | 0–0 | 45–45 |
| J5 | 10M | inner / `id3` | 9,000,000 / 13 | 14 / 540,000,000 | 0–0 | 51–51 |
| J1 | 100M | inner / `id1` | 89,997,128 / 9 | 10 / 2,900,001,300 | 0–0 | 38–38 |
| J2 | 100M | inner / `id2` | 89,995,511 / 11 | 12 / 2,902,100,000 | 0–0 | 44–44 |
| J3 | 100M | left / `id2` | 100,000,000 / 11 | 2 / 400,400,000 | 0–0 | 9–9 |
| J4 | 100M | inner / `id5` | 89,995,511 / 11 | 12 / 2,902,100,000 | 0–0 | 44–44 |
| J5 | 100M | inner / `id3` | 90,000,000 / 13 | 14 / 5,800,000,000 | 0–0 | 51–51 |

Every timed Metal call imports fresh input values with zero input-value cache hits. Allocation-cache reuse stays within the native memory budget; it does not cache values or query answers. The merged conditional policy may inspect eight interior pages of an exclusively owned idle cached Metal buffer of at least 256 MiB. A reset requires all samples to be unambiguous and at least two explicit PAGED_OUT observations. Failed/ambiguous queries skip the reset, and live outputs remain protected. All query/reset work remains inside the timed call.

The unchanged per-engine timing boundaries are:

- **Metal Arrow:** Public join_unique from complete pandas inputs through an eager pandas result, including every per-call input snapshot, native operation and output construction.
- **DuckDB:** Within every timed call: public pandas views of all numeric/category-code columns, exact categorical key-label alignment, registration of both numeric pandas frames, SQL join/full suffix projection, numeric .df(), and writable pandas categorical reconstruction from original dictionaries.
- **PyArrow:** Within every timed call: public pandas views of all numeric/category-code columns, exact categorical key-label alignment, Table.from_pandas on both numeric frames, native Table.join with full payloads, numeric .to_pandas(), and writable pandas categorical reconstruction from original dictionaries.

All engines return ordinary eager pandas results with categorical string columns, int32 numeric columns and float64 measures; missing right integers promote to float64/NaN. The explicit categorical join retains the left dictionary, unlike stock pandas with mismatched category domains.

File loading, preparing common pandas frames and contexts, garbage collection, oracle preparation, hashing and validation are outside timing. Each case uses one warmup per engine followed by all six seeded engine-order permutations: each engine occupies each position twice. DuckDB and PyArrow use 20 threads, as does the independent Polars oracle. All three engines return the same documented eager pandas representation.

Host: Apple M1 Ultra, 20 CPU cores, 64 GPU cores, 128 GiB unified memory, macOS 26.5.1; native context budget 48 GiB. Packages: pandas 3.0.5, NumPy 2.3.5, DuckDB 2.0.0, PyArrow 23.0.0, Polars 1.40.0. UTC run interval: 2026-11-08T02:17:49.377293+00:00 through 2026-11-08T02:49:08.511544+00:00.

These samples describe the observed M1 Ultra load and memory state. Their ranges preserve variability and do not establish identical latency under other conditions. Background CPU and desktop workloads remained active. The official image has no diagnostic probe APIs or trace markers; diagnostic environment flags were excluded. The instrumented policy-selection experiments are separate from this uninstrumented rerun.

The [complete independent audit](audit.json) passed all 210 output validations. Large-file verification policy: **pinned input/reference hash chains compared; large bytes not reread**. [run.json](run.json) and the raw case receipts preserve every command, sample, log hash, input/reference identity and host observation. The source checks include vendored dependencies. No new paired before/after experiment was performed in this rerun.

| Fresh qualification check | Passed | Skipped | Failed / errors |
|:---|---:|---:|---:|
| ctest-metal | 45 | 0 | 0 / 0 |
| ctest-cpu | 23 | 0 | 0 / 0 |
| s1-metal | 331 | 2 | 0 / 0 |
| s1-cpu | 271 | 59 | 0 / 0 |
| pandas-metal | 33 | 32 | 0 / 0 |
| polars-metal | 33 | 0 | 0 / 0 |
| previous-native-compat | 26 | 0 | 0 / 0 |
| pre-writable-compat | 18 | 0 | 0 / 0 |

The [fresh qualification receipt](qualification/checks.json) preserves exact commands, unfiltered discovery scopes, skip reasons, positive CPU/Metal/native-image bindings and logs. Skips are explicit and do not count as passes. Compatibility checks use their designated historical native images; the suite measures only the newly built merged Metal image.

| Evidence | Identity / SHA-256 |
|:---|:---|
| Merged source and origin/main | `af4289401eff7402d848c707bc38ab6c6828ca5e` |
| Historical fixture/adapter baseline | `c93d16a3fa183c3276f986707c9eb4062cc52a5a` |
| Fresh merged native image | `44543760c4f72be347028bd71afbe94d888835daa2b1a70b61506cafe9b32784` |
| Metal shaders | `cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294` |
| Complete measured source manifest | `398a21f4a88fe795ea87a162b529004b7e7502c4ae527120d2db19c66fbf3596` |
| Runner | `6fdd815e8ea6e320982556f8e042c4d2bb0e2f662bcf2561c98de6ca34ce6920` |
| Auditor | `4dae2086e7b682c40e15dc8073e3ca217d22a23c96aeacfd4c47632c0d11630e` |
| Qualification gate | `9434e3c081df01a785392385464cac7b4b7db578292c378c612d2cf58539852a` |
| Qualification checks receipt | `85190f55ae87e173b3af4d7ad194ea0a6bafc995db3f57f8b18f2d90923588a3` |
| Merged source-equality receipt | `f08b9fcff7eea40c9da21aecb2eaface34f686d99935bfff52f568c57dbcf8cb` |
| Shared materializer | `9540e25029d8f700773dc1ee3a42316050722b2e7a131a45bb096b938dcd4307` |
| Metal contract | `c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac` |
| Run receipt | `431d273ac01a55e640fa3259e68b8975701054b53dcc76502d94b3020bfa2839` |
| Audit receipt | `ef64345b24262ae9d59ecf4365ff273e929b2c2d333c42bfb519d4af41c7964b` |
| Report writer | `0dcb40a8e83ad2a54ea5672b544bc0f45a3f3d12918aea1cbf3ee24a0f67142d` |

Replay the archived commands with the pinned checkout, packages, native image and canonical fixtures. From this report directory on the original machine, select a new output directory:

```sh
/Users/tunguz/Programming/metal-arrow/.build/h2o-import-venv/bin/python -B run_suite.py --mode suite --out /absolute/path/to/fresh-report
/Users/tunguz/Programming/metal-arrow/.build/h2o-import-venv/bin/python -B audit_results.py --mode suite --report-dir /absolute/path/to/fresh-report --rehash-large > /absolute/path/to/fresh-report/audit.json
```

The runner retains the original absolute checkout/build/fixture paths and requires the pinned merged HEAD and origin/main. Relocation requires equivalent external path scaffolding while preserving immutable identities. Archive the frozen auditor beside a fresh run before rendering its README. Each case hashes its input and oracle files during preparation, outside the per-call timers. The optional auditor `--rehash-large` command shown above repeats byte verification after the benchmark has finished. Recreate this report with `python -B write_report.py --report-dir REPORT_DIR --out REPORT_DIR/README.md`; the writer refuses an existing output and does not execute queries or reread native/fixture bytes.

Historical evidence: [previous optimization suite](../h2o-join-input-driver-pandas-m1-ultra-2026-11-07/README.md) · [previous/candidate comparison](../h2o-join-input-driver-pandas-m1-ultra-2026-11-07-paired/README.md) · [controlled diagnostics](../h2o-join-input-driver-pandas-m1-ultra-2026-11-07/diagnostics/README.md).
