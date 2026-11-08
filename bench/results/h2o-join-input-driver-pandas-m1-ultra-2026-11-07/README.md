H2O joins — input-copy and driver optimization, M1 Ultra, 2026-11-07

The pinned production candidate completed all five H2O joins at 10M and 100M rows against DuckDB and PyArrow. All **210 complete outputs** passed validation. Metal Arrow had the lowest median in **10/10** cases (including ties) and was the sole fastest engine in **60/60** timed rounds. Case-median ties: 0; timed-round ties: 0.

The candidate checks eight interior page dispositions only when reusing an exclusively owned cached Metal buffer of at least 256 MiB. If all samples are unambiguous and at least two explicitly report PAGED_OUT, it resets that idle resource to Empty and restores NonVolatile before initializing its new contents. Failed or ambiguous queries decline the reset. This targets the cost of reusing old backing storage after CPU-peer churn while avoiding unconditional reset work for small or observed-resident buffers. All policy work remains inside the measured call.

All times are end-to-end milliseconds from complete pandas inputs through ordinary eager pandas results. Tables show median [minimum, maximum] across every timed call; warmups are validated and retained separately. Ratios divide the peer or previous-version time by Metal Arrow time: values above 1 favor the candidate. No slow or transition sample is discarded.

| Query | Rows | Metal Arrow ms | DuckDB ms | PyArrow ms | DuckDB/Metal medians | PyArrow/Metal medians |
|:---:|:---:|---:|---:|---:|---:|---:|
| J1 | 10M | 28.682 [13.357, 31.601] | 251.535 [236.312, 275.612] | 116.916 [99.617, 125.786] | 8.770× | 4.076× |
| J2 | 10M | 32.774 [25.481, 40.865] | 284.356 [278.104, 318.779] | 131.004 [109.977, 132.735] | 8.676× | 3.997× |
| J3 | 10M | 72.252 [71.407, 80.772] | 483.838 [459.636, 520.238] | 162.400 [136.498, 170.359] | 6.697× | 2.248× |
| J4 | 10M | 44.800 [21.513, 56.345] | 320.784 [293.003, 368.471] | 144.196 [119.928, 158.686] | 7.160× | 3.219× |
| J5 | 10M | 80.976 [79.697, 90.334] | 387.417 [364.402, 457.260] | 507.923 [478.717, 532.769] | 4.784× | 6.273× |
| J1 | 100M | 215.268 [182.201, 276.619] | 2133.207 [2114.823, 2745.050] | 1063.067 [1025.014, 1139.856] | 9.910× | 4.938× |
| J2 | 100M | 433.784 [338.199, 524.131] | 3563.801 [3336.759, 3764.417] | 1250.747 [1207.078, 1908.308] | 8.216× | 2.883× |
| J3 | 100M | 783.854 [764.669, 815.074] | 5120.757 [5004.985, 5271.237] | 1717.300 [1658.886, 1965.035] | 6.533× | 2.191× |
| J4 | 100M | 507.304 [334.731, 634.515] | 3425.881 [3123.456, 3590.914] | 1316.432 [1172.035, 2418.987] | 6.753× | 2.595× |
| J5 | 100M | 2927.809 [1320.393, 3026.406] | 12527.102 [9244.679, 13616.303] | 7269.745 [5478.086, 8402.086] | 4.279× | 2.483× |

A ratio of medians and the median of same-round ratios answer different questions. Both are retained; the following table uses individual matched rounds. “Faster” excludes equal times.

| Query | Rows | Comparator | Same-round ratio: median [min, max] | Candidate faster | Tied |
|:---:|:---:|:---|---:|---:|---:|
| J1 | 10M | DuckDB | 9.389 [7.891, 17.693] | 6/6 | 0 |
| J1 | 10M | PyArrow | 4.219 [3.274, 8.444] | 6/6 | 0 |
| J2 | 10M | DuckDB | 8.770 [6.976, 11.131] | 6/6 | 0 |
| J2 | 10M | PyArrow | 3.714 [3.210, 5.143] | 6/6 | 0 |
| J3 | 10M | DuckDB | 6.618 [6.169, 6.980] | 6/6 | 0 |
| J3 | 10M | PyArrow | 2.263 [1.886, 2.367] | 6/6 | 0 |
| J4 | 10M | DuckDB | 7.003 [6.298, 14.305] | 6/6 | 0 |
| J4 | 10M | PyArrow | 3.247 [2.546, 7.376] | 6/6 | 0 |
| J5 | 10M | DuckDB | 4.781 [4.496, 5.062] | 6/6 | 0 |
| J5 | 10M | PyArrow | 6.213 [5.442, 6.586] | 6/6 | 0 |
| J1 | 100M | DuckDB | 10.019 [9.604, 11.739] | 6/6 | 0 |
| J1 | 100M | PyArrow | 5.025 [3.821, 6.098] | 6/6 | 0 |
| J2 | 100M | DuckDB | 8.320 [6.663, 9.980] | 6/6 | 0 |
| J2 | 100M | PyArrow | 3.109 [2.349, 5.643] | 6/6 | 0 |
| J3 | 100M | DuckDB | 6.508 [6.396, 6.677] | 6/6 | 0 |
| J3 | 100M | PyArrow | 2.186 [2.043, 2.546] | 6/6 | 0 |
| J4 | 100M | DuckDB | 6.555 [5.659, 10.254] | 6/6 | 0 |
| J4 | 100M | PyArrow | 2.431 [2.163, 7.227] | 6/6 | 0 |
| J5 | 100M | DuckDB | 4.287 [3.104, 10.290] | 6/6 | 0 |
| J5 | 100M | PyArrow | 2.856 [1.810, 4.390] | 6/6 | 0 |

| Query | Rows | Metal Arrow sole-fastest rounds | DuckDB sole-fastest rounds | PyArrow sole-fastest rounds | Tied rounds | Complete validations |
|:---:|:---:|---:|---:|---:|---:|---:|
| J1 | 10M | 6 | 0 | 0 | 0 | 21 |
| J2 | 10M | 6 | 0 | 0 | 0 | 21 |
| J3 | 10M | 6 | 0 | 0 | 0 | 21 |
| J4 | 10M | 6 | 0 | 0 | 0 | 21 |
| J5 | 10M | 6 | 0 | 0 | 0 | 21 |
| J1 | 100M | 6 | 0 | 0 | 0 | 21 |
| J2 | 100M | 6 | 0 | 0 | 0 | 21 |
| J3 | 100M | 6 | 0 | 0 | 0 | 21 |
| J4 | 100M | 6 | 0 | 0 | 0 | 21 |
| J5 | 100M | 6 | 0 | 0 | 0 | 21 |

Every call returns the full joined payload. The independent Polars oracle verifies every output value and null mask against original source rows, all dtypes and categorical dictionaries, and complete unique left-row coverage; output order is not compared. Validation, fixture loading, oracle preparation and hashing are outside the measured call. Each measured Metal input is freshly imported, with zero input-value cache hits. Native allocation-cache reuse is allowed; it does not cache input values or query answers.

| Query | Rows | Join / key | Right rows | Output rows | Payload columns | Fresh imports / bytes per Metal call | GPU dispatches |
|:---:|:---:|:---|---:|---:|---:|---:|---:|
| J1 | 10M | inner / `id1` | 10 | 8,998,860 | 9 | 10 / 270,000,130 | 6 |
| J2 | 10M | inner / `id2` | 10,000 | 8,998,412 | 11 | 12 / 270,190,000 | 6 |
| J3 | 10M | left / `id2` | 10,000 | 10,000,000 | 11 | 2 / 40,040,000 | 3 |
| J4 | 10M | inner / `id5` | 10,000 | 8,998,412 | 11 | 13 / 310,210,000 | 6 |
| J5 | 10M | inner / `id3` | 10,000,000 | 9,000,000 | 13 | 14 / 540,000,000 | 7 |
| J1 | 100M | inner / `id1` | 100 | 89,997,128 | 9 | 10 / 2,900,001,300 | 6 |
| J2 | 100M | inner / `id2` | 100,000 | 89,995,511 | 11 | 12 / 2,902,100,000 | 6 |
| J3 | 100M | left / `id2` | 100,000 | 100,000,000 | 11 | 2 / 400,400,000 | 3 |
| J4 | 100M | inner / `id5` | 100,000 | 89,995,511 | 11 | 12 / 2,902,100,000 | 6 |
| J5 | 100M | inner / `id3` | 100,000,000 | 90,000,000 | 13 | 14 / 5,800,000,000 | 7 |

Timed native allocation counters remain visible; ranges below cover every timed call and do not include warmups.

| Query | Rows | Version | New native allocations: min–max | Cached reuses: min–max |
|:---:|:---:|:---|---:|---:|
| J1 | 10M | Metal Arrow | 0–0 | 38–38 |
| J2 | 10M | Metal Arrow | 0–0 | 44–44 |
| J3 | 10M | Metal Arrow | 0–0 | 9–9 |
| J4 | 10M | Metal Arrow | 0–0 | 45–45 |
| J5 | 10M | Metal Arrow | 0–0 | 51–51 |
| J1 | 100M | Metal Arrow | 0–0 | 38–38 |
| J2 | 100M | Metal Arrow | 0–0 | 44–44 |
| J3 | 100M | Metal Arrow | 0–0 | 9–9 |
| J4 | 100M | Metal Arrow | 0–0 | 44–44 |
| J5 | 100M | Metal Arrow | 0–0 | 51–51 |

Timing boundaries are fixed by the archived harness and shared peer adapter:

- **Metal Arrow:** Public join_unique from complete pandas inputs through an eager pandas result, including every per-call input snapshot, native operation and output construction.
- **DuckDB:** Within every timed call: public pandas views of all numeric/category-code columns, exact categorical key-label alignment, registration of both numeric pandas frames, SQL join/full suffix projection, numeric .df(), and writable pandas categorical reconstruction from original dictionaries.
- **PyArrow:** Within every timed call: public pandas views of all numeric/category-code columns, exact categorical key-label alignment, Table.from_pandas on both numeric frames, native Table.join with full payloads, numeric .to_pandas(), and writable pandas categorical reconstruction from original dictionaries.

All engines return ordinary eager pandas results with categorical string columns, int32 numeric columns and float64 measures; missing right integers promote to float64/NaN. The explicit categorical join retains the left dictionary, unlike stock pandas with mismatched category domains.

Each query uses one separately timed and validated warmup per engine, excluded from the reported statistics, followed by all six seeded permutations of the three engines. Each engine occupies each position twice. DuckDB and PyArrow use 20 threads; the independent Polars oracle uses 20 threads. Peer adapters include per-call category alignment, registration/import, native join, materialization and reconstruction of the common pandas representation. The comparison is scoped to these documented adapters and eager pandas output semantics.

Host: Apple M1 Ultra, 20 CPU cores, 64 GPU cores, 128 GiB unified memory, macOS 26.5.1. Native memory budget: 48 GiB. Packages: pandas 3.0.5, NumPy 2.3.5, DuckDB 2.0.0, PyArrow 23.0.0, Polars 1.40.0. Run interval: 2026-11-08T00:23:43.284981+00:00 through 2026-11-08T00:54:52.884991+00:00.

These results describe this M1 Ultra and its observed memory/load state. Ranges and same-round comparisons preserve variability; they do not establish identical latency on another host, OS, dataset, or memory-pressure pattern. The production image contains no diagnostic probe APIs or trace markers, and diagnostic instrumentation/environment flags were excluded. Earlier instrumented copy/prefault/reset screens explain policy selection separately; none of their samples is pooled into these tables.

The [independent audit](audit.json) passed with scope `complete ten-case suite` and 210 complete output validations. Its large-file policy was: **pinned input/reference hash chains compared; large bytes not reread**. [run.json](run.json) records every child command, result/log hash, source pin and host observation. All raw case receipts and complete logs remain in this directory; warmups and all slow calls are preserved.

Fresh production qualification passed CPU and Metal CTest, CPU and Metal S1 tests, pandas and Polars integration, current previous-native compatibility, and pre-writable-native compatibility. Exact commands, positive device/image bindings, counts and logs are in [qualification/checks.json](qualification/checks.json). The source manifest includes vendored dependencies. Build and source checks are separate from timing and full-payload correctness checks.

| Evidence | Identity / SHA-256 |
|:---|:---|
| Candidate commit | `689637981c449bf319280cfb7c12a35282078a50` |
| Merged previous commit | `c93d16a3fa183c3276f986707c9eb4062cc52a5a` |
| Candidate native image | `0f163da0c04d43f0578c089503337900cd2a22fd81c599f83a45055656eca6e3` |
| Previous native image | `8bfc141a9382b4201a24fb0a05064442ff8bca401495acd64b40e70ac2b26aaa` |
| Unchanged Metal shaders | `cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294` |
| Complete candidate source manifest | `398a21f4a88fe795ea87a162b529004b7e7502c4ae527120d2db19c66fbf3596` |
| Runner | `ba360867ca904b3bdbefb54306e98300d24a2c1386e6752d89458bd7f4376026` |
| Auditor | `605e82ed5c056bde52b23ad44cb8f7f5e29cd5e7b47cffada70a53a8fe83e5de` |
| Qualification gate | `9434e3c081df01a785392385464cac7b4b7db578292c378c612d2cf58539852a` |
| Qualification checks receipt | `1ab4d2b3591f5bd0d0c1a53203672bd9ebaf216a634ad53c0dd0102a9e01b586` |
| Materializer | `9540e25029d8f700773dc1ee3a42316050722b2e7a131a45bb096b938dcd4307` |
| Metal contract | `c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac` |
| Run receipt | `da44ab16c1cb6eb8046c46a31242b6e5d6e173c91c6515860112813246fe5bbe` |
| Audit receipt | `1072318057979d2e1531727947c0fd8837d044bd7ce4a8b8d236b1788a3511bc` |
| Report generator | `61ed77986b5a498e8e0c58cf079c520de6d88a3aec3a64d461baa00bf5c68e98` |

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

Skipped tests remain explicit and are not counted as passes; their reasons and the full unfiltered discovery scopes are preserved in the qualification logs.

Replay the recorded worker commands in `run.json` with the pinned source, Python environment, native images and canonical fixtures. For a fresh full run on the original machine, use the archived runner with a new destination directory; it refuses to overwrite an existing report. From this archived report directory on the original machine:

```sh
/Users/tunguz/Programming/metal-arrow/.build/h2o-import-venv/bin/python -B run_suite.py --mode suite --out /absolute/path/to/fresh-report
/Users/tunguz/Programming/metal-arrow/.build/h2o-import-venv/bin/python -B audit_results.py --mode suite --report-dir /absolute/path/to/fresh-report --rehash-large > /absolute/path/to/fresh-report/audit.json
```

The runner uses the original absolute checkout/build/fixture paths; relocating the experiment requires preserving the same immutable identities and updating only external path scaffolding. Archive the frozen auditor alongside a fresh run before rendering its README. Full fixture/oracle rehashing is performed only after timing. Recreate this Markdown from the complete archived run and audit with `python -B write_report.py --report-dir REPORT_DIR --out REPORT_DIR/README.md`; the generator does not execute queries or reread fixture/native bytes.

Related evidence: [the targeted previous/candidate comparison](../h2o-join-input-driver-pandas-m1-ultra-2026-11-07-paired/README.md).
