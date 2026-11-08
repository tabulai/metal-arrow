H2O joins — input-copy and driver optimization, M1 Ultra, 2026-11-07 — paired previous/candidate comparison

The pinned production candidate was compared with merged `c93d16a` on J2, J4 and J5 at 100M rows using eight balanced before/after rounds per query. All **54 complete outputs** passed validation, including one warmup for each version and query. The candidate was faster in **12/24** same-round comparisons. The per-query results below retain gains, regressions and every timing range.

The candidate checks eight interior page dispositions only when reusing an exclusively owned cached Metal buffer of at least 256 MiB. If all samples are unambiguous and at least two explicitly report PAGED_OUT, it resets that idle resource to Empty and restores NonVolatile before initializing its new contents. Failed or ambiguous queries decline the reset. This targets the cost of reusing old backing storage after CPU-peer churn while avoiding unconditional reset work for small or observed-resident buffers. All policy work remains inside the measured call.

All times are end-to-end milliseconds from complete pandas inputs through ordinary eager pandas results. Tables show median [minimum, maximum] across every timed call; warmups are validated and retained separately. Ratios divide the peer or previous-version time by Metal Arrow time: values above 1 favor the candidate. No slow or transition sample is discarded.

| Query | Rows | Previous ms: median [min, max] | Candidate ms: median [min, max] | Previous/candidate medians | Candidate latency change | Faster rounds |
|:---:|:---:|---:|---:|---:|---:|---:|
| J2 | 100M | 403.281 [384.913, 413.238] | 414.274 [407.791, 461.734] | 0.973× | 2.73% higher | 2/8 |
| J4 | 100M | 384.296 [375.499, 389.801] | 380.235 [317.785, 447.201] | 1.011× | 1.06% lower | 5/8 |
| J5 | 100M | 1690.797 [1309.558, 6540.402] | 1667.304 [1253.059, 2998.488] | 1.014× | 1.39% lower | 5/8 |

A ratio of medians and the median of same-round ratios answer different questions. Both are retained; the following table uses individual matched rounds. “Faster” excludes equal times.

| Query | Rows | Comparator | Same-round ratio: median [min, max] | Candidate faster | Tied |
|:---:|:---:|:---|---:|---:|---:|
| J2 | 100M | Previous Metal Arrow | 0.977 [0.868, 1.006] | 2/8 | 0 |
| J4 | 100M | Previous Metal Arrow | 1.021 [0.851, 1.182] | 5/8 | 0 |
| J5 | 100M | Previous Metal Arrow | 1.019 [0.437, 4.688] | 5/8 | 0 |

| Query | Rows | Previous Metal Arrow sole-fastest rounds | Metal Arrow sole-fastest rounds | Tied rounds | Complete validations |
|:---:|:---:|---:|---:|---:|---:|
| J2 | 100M | 6 | 2 | 0 | 18 |
| J4 | 100M | 3 | 5 | 0 | 18 |
| J5 | 100M | 3 | 5 | 0 | 18 |

Every call returns the full joined payload. The independent Polars oracle verifies every output value and null mask against original source rows, all dtypes and categorical dictionaries, and complete unique left-row coverage; output order is not compared. Validation, fixture loading, oracle preparation and hashing are outside the measured call. Each measured Metal input is freshly imported, with zero input-value cache hits. Native allocation-cache reuse is allowed; it does not cache input values or query answers.

| Query | Rows | Join / key | Right rows | Output rows | Payload columns | Fresh imports / bytes per Metal call | GPU dispatches |
|:---:|:---:|:---|---:|---:|---:|---:|---:|
| J2 | 100M | inner / `id2` | 100,000 | 89,995,511 | 11 | 12 / 2,902,100,000 | 6 |
| J4 | 100M | inner / `id5` | 100,000 | 89,995,511 | 11 | 12 / 2,902,100,000 | 6 |
| J5 | 100M | inner / `id3` | 100,000,000 | 90,000,000 | 13 | 14 / 5,800,000,000 | 7 |

Timed native allocation counters remain visible; ranges below cover every timed call and do not include warmups.

| Query | Rows | Version | New native allocations: min–max | Cached reuses: min–max |
|:---:|:---:|:---|---:|---:|
| J2 | 100M | Previous Metal Arrow | 0–0 | 44–44 |
| J2 | 100M | Metal Arrow | 0–0 | 44–44 |
| J4 | 100M | Previous Metal Arrow | 0–0 | 44–44 |
| J4 | 100M | Metal Arrow | 0–0 | 44–44 |
| J5 | 100M | Previous Metal Arrow | 0–0 | 51–51 |
| J5 | 100M | Metal Arrow | 0–0 | 51–51 |

Timing boundaries are fixed by the archived harness and shared peer adapter:

- **Metal Arrow:** Public join_unique from complete pandas inputs through an eager pandas result, including every per-call input snapshot, native operation and output construction.
- **Previous Metal Arrow:** the same public pandas operation, timer and full-output validation, using the pinned merged Python checkout and native library in its own context.

All engines return ordinary eager pandas results with categorical string columns, int32 numeric columns and float64 measures; missing right integers promote to float64/NaN. The explicit categorical join retains the left dictionary, unlike stock pandas with mismatched category domains.

Each query uses one separately timed and validated warmup per version, excluded from the reported statistics, followed by eight seeded rounds: four previous→candidate and four candidate→previous. The shared process keeps both version contexts alive, so this targeted experiment has a different memory environment from the three-engine suite. It measures relative behavior in that schedule; it must not be substituted for the suite’s Metal/DuckDB/PyArrow timings.

Host: Apple M1 Ultra, 20 CPU cores, 64 GPU cores, 128 GiB unified memory, macOS 26.5.1. Native memory budget: 48 GiB. Packages: pandas 3.0.5, NumPy 2.3.5, DuckDB 2.0.0, PyArrow 23.0.0, Polars 1.40.0. Run interval: 2026-11-08T00:07:40.431646+00:00 through 2026-11-08T00:22:50.736380+00:00.

These results describe this M1 Ultra and its observed memory/load state. Ranges and same-round comparisons preserve variability; they do not establish identical latency on another host, OS, dataset, or memory-pressure pattern. The production image contains no diagnostic probe APIs or trace markers, and diagnostic instrumentation/environment flags were excluded. Earlier instrumented copy/prefault/reset screens explain policy selection separately; none of their samples is pooled into these tables.

The [independent audit](audit.json) passed with scope `complete selected 3-case paired comparison` and 54 complete output validations. Its large-file policy was: **pinned input/reference hash chains compared; large bytes not reread**. [run.json](run.json) records every child command, result/log hash, source pin and host observation. All raw case receipts and complete logs remain in this directory; warmups and all slow calls are preserved.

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
| Run receipt | `e0e3208a230a74a7a91775ad5c6f8a1b69eb878dfd947b9f6b17af74cd25d83e` |
| Audit receipt | `005bdf4942e4a407f881ec473a0256fc605925a1c5f6c9d63f5a359a7498c0af` |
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
/Users/tunguz/Programming/metal-arrow/.build/h2o-import-venv/bin/python -B run_suite.py --mode paired --out /absolute/path/to/fresh-report
/Users/tunguz/Programming/metal-arrow/.build/h2o-import-venv/bin/python -B audit_results.py --mode paired --report-dir /absolute/path/to/fresh-report --rehash-large > /absolute/path/to/fresh-report/audit.json
```

The runner uses the original absolute checkout/build/fixture paths; relocating the experiment requires preserving the same immutable identities and updating only external path scaffolding. Archive the frozen auditor alongside a fresh run before rendering its README. Full fixture/oracle rehashing is performed only after timing. Recreate this Markdown from the complete archived run and audit with `python -B write_report.py --report-dir REPORT_DIR --out REPORT_DIR/README.md`; the generator does not execute queries or reread fixture/native bytes.

Related evidence: [the three-engine suite](../h2o-join-input-driver-pandas-m1-ultra-2026-11-07/README.md).
