H2O group-by rerun — current main on M1 Ultra, November 8, 2026

Source `4bf3f08f3fcaaf9dc34525d9074a8a1b949c86b9` completed all ten queries at 10M and 100M rows. The three requested engines produced **492 validated outputs**, including 60 warmups, across **144 timed rounds**. The unchanged four-arm schedules also produced **136 historical Metal outputs**, for 628 validations in total. Current Metal Arrow led 20/20 medians and was sole fastest in 142/144 rounds. Case-median ties: 0; timed-round ties: 0.

Every table below compares only current Metal Arrow, DuckDB and PyArrow. The historical before arm is preserved in raw receipts to retain the original execution schedule; it is from commit 540fdc2, not the immediately previous suite. Times are complete-call wall milliseconds; brackets contain minimum and maximum. All timed calls are retained and warmups are separate.

| Query | Rows | Metal Arrow ms | DuckDB ms | PyArrow ms | DuckDB/Metal medians | PyArrow/Metal medians |
|:---:|:---:|---:|---:|---:|---:|---:|
| Q1 | 10M | 3.081 [2.642, 3.593] | 4.839 [4.667, 5.414] | 30.785 [30.370, 31.087] | 1.571× | 9.991× |
| Q2 | 10M | 7.018 [6.654, 7.501] | 13.302 [11.929, 14.362] | 35.521 [35.383, 36.725] | 1.896× | 5.062× |
| Q3 | 10M | 64.417 [62.406, 68.737] | 119.153 [115.209, 123.348] | 85.585 [80.797, 96.057] | 1.850× | 1.329× |
| Q4 | 10M | 8.229 [7.306, 9.918] | 10.619 [10.119, 11.206] | 30.373 [29.733, 33.319] | 1.290× | 3.691× |
| Q5 | 10M | 21.544 [20.210, 22.762] | 45.504 [44.113, 49.125] | 68.428 [66.808, 87.826] | 2.112× | 3.176× |
| Q6 | 10M | 39.078 [37.306, 40.044] | 55.551 [52.513, 72.381] | 231.769 [216.505, 262.648] | 1.422× | 5.931× |
| Q7 | 10M | 12.879 [12.427, 13.510] | 116.073 [112.402, 121.771] | 79.976 [78.396, 88.479] | 9.013× | 6.210× |
| Q8 | 10M | 8.119 [7.885, 8.672] | 66.406 [64.814, 74.231] | 133.480 [129.382, 143.511] | 8.179× | 16.441× |
| Q9 | 10M | 13.075 [12.563, 13.744] | 16.739 [16.029, 17.879] | 42.914 [41.837, 54.302] | 1.280× | 3.282× |
| Q10 | 10M | 188.705 [166.187, 192.876] | 330.256 [325.952, 379.068] | 1049.677 [979.594, 1058.662] | 1.750× | 5.563× |
| Q1 | 100M | 17.053 [11.136, 22.064] | 32.938 [32.309, 36.310] | 277.944 [276.154, 281.320] | 1.932× | 16.299× |
| Q2 | 100M | 39.742 [34.943, 49.303] | 93.239 [88.039, 99.999] | 302.824 [297.610, 304.621] | 2.346× | 7.620× |
| Q3 | 100M | 942.995 [868.935, 964.228] | 1412.142 [1396.556, 1769.407] | 1910.881 [1868.079, 2055.126] | 1.498× | 2.026× |
| Q4 | 100M | 61.851 [44.405, 81.385] | 77.303 [66.126, 79.588] | 267.730 [266.093, 272.497] | 1.250× | 4.329× |
| Q5 | 100M | 433.258 [363.066, 506.430] | 508.554 [491.692, 643.188] | 1628.367 [1590.565, 1673.861] | 1.174× | 3.758× |
| Q6 | 100M | 408.434 [350.613, 434.445] | 533.159 [489.916, 547.457] | 2005.310 [1973.698, 2186.281] | 1.305× | 4.910× |
| Q7 | 100M | 155.924 [130.376, 167.170] | 1360.705 [1326.001, 1508.783] | 1846.783 [1816.706, 1889.136] | 8.727× | 11.844× |
| Q8 | 100M | 90.066 [59.371, 110.024] | 827.352 [806.068, 835.414] | 2914.145 [2887.846, 2982.558] | 9.186× | 32.356× |
| Q9 | 100M | 87.444 [85.405, 90.303] | 125.669 [120.844, 135.940] | 362.871 [351.034, 398.353] | 1.437× | 4.150× |
| Q10 | 100M | 3399.387 [2582.759, 3858.818] | 6486.637 [5892.894, 8265.717] | 16561.120 [15518.108, 19100.120] | 1.908× | 4.872× |

Ratios above 1 favor Metal Arrow. Ratios of medians differ from matched-round ratios; the latter retain all ordering effects in the original schedule.

| Query | Rows | Rounds | Metal faster vs DuckDB / PyArrow | Median round ratio vs DuckDB / PyArrow | Current input snapshots / bytes | Validations: requested / historical |
|:---:|:---:|---:|---:|---:|---:|---:|
| Q1 | 10M | 8 | 8 / 8 | 1.633 / 9.924 | 2 / 50,000,000 | 27 / 9 |
| Q2 | 10M | 8 | 8 / 8 | 1.838 / 5.049 | 3 / 60,000,000 | 27 / 9 |
| Q3 | 10M | 8 | 8 / 8 | 1.860 / 1.356 | 3 / 160,000,000 | 27 / 9 |
| Q4 | 10M | 8 | 8 / 8 | 1.307 / 3.775 | 4 / 200,000,000 | 27 / 9 |
| Q5 | 10M | 8 | 8 / 8 | 2.101 / 3.275 | 4 / 200,000,000 | 27 / 9 |
| Q6 | 10M | 6 | 6 / 6 | 1.441 / 5.895 | 3 / 160,000,000 | 21 / 0 |
| Q7 | 10M | 8 | 8 / 8 | 8.903 / 6.312 | 3 / 120,000,000 | 27 / 9 |
| Q8 | 10M | 8 | 8 / 8 | 8.109 / 16.433 | 2 / 120,000,000 | 27 / 9 |
| Q9 | 10M | 6 | 6 / 6 | 1.294 / 3.277 | 4 / 130,000,000 | 21 / 0 |
| Q10 | 10M | 4 | 4 / 4 | 1.734 / 5.541 | 7 / 260,000,000 | 15 / 5 |
| Q1 | 100M | 8 | 8 / 8 | 2.044 / 16.914 | 2 / 500,000,000 | 27 / 9 |
| Q2 | 100M | 8 | 8 / 8 | 2.305 / 7.611 | 3 / 600,000,000 | 27 / 9 |
| Q3 | 100M | 8 | 8 / 8 | 1.546 / 2.108 | 3 / 1,600,000,000 | 27 / 9 |
| Q4 | 100M | 8 | 6 / 8 | 1.204 / 4.553 | 4 / 2,000,000,000 | 27 / 9 |
| Q5 | 100M | 8 | 8 / 8 | 1.248 / 3.790 | 4 / 2,000,000,000 | 27 / 9 |
| Q6 | 100M | 6 | 6 / 6 | 1.304 / 4.893 | 3 / 1,600,000,000 | 21 / 0 |
| Q7 | 100M | 8 | 8 / 8 | 8.783 / 11.970 | 3 / 1,200,000,000 | 27 / 9 |
| Q8 | 100M | 8 | 8 / 8 | 9.289 / 32.796 | 2 / 1,200,000,000 | 27 / 9 |
| Q9 | 100M | 6 | 6 / 6 | 1.440 / 4.117 | 4 / 1,300,000,000 | 21 / 0 |
| Q10 | 100M | 4 | 4 / 4 | 1.996 / 4.878 | 7 / 2,600,000,000 | 15 / 5 |

Canonical input scope: seed 108, K=100, unsorted and no source missing values. Each Q10 row has a unique six-key tuple: the 10M and 100M fixtures therefore return 10M and 100M rows and exercise the unique-group path. All Q10 timings include full output materialization; ranges appear in the main table.

Q1–Q5, Q7 and Q8 use two balanced four-arm cycles (eight rounds); Q10 uses one cycle (four). These schedules retain historical before, current candidate, DuckDB and PyArrow. Q6/Q9 use all six permutations of three arms. Every case uses one separately timed and validated warmup per arm. The original seed 20261106, exact per-case scratch paths, historical checkout/native image and committed workers are preserved. Only current native-library and output paths were substituted in the archived prior command plan.

**Timing boundary:** Metal includes fresh snapshots and fully materialized pandas output; PyArrow includes pandas-to-Arrow conversion and output materialization. DuckDB frame registration happens once outside timing; each timed call executes the query on that registered PANDAS_SCAN and returns `.df()`. This is the original group-by protocol and differs from the join benchmark’s registration boundary. Common input loading, frame/context preparation, garbage collection, oracle preparation and validation are outside timing. All three engines finish with materialized pandas outputs.

The unchanged worker verifies every result against the full Polars oracle, including keys, output rows and dtypes. Q10 checks all six key values, counts, sums and complete group coverage through 16 partitioned reference shards and three exact dictionaries. Integer/key and Q8 top-two results are exact. Floating sums/means/std use absolute and relative tolerances 1e-11; finite recorded maximum errors are retained rather than incorrectly treating absolute 1e-11 as the full tolerance. Q6 medians are exact. Q9 verifies the Pearson domain and NaN mask, compares |r| with absolute 2e-14/relative 1e-11 tolerances, and independently compares exact rational centered integer moments. The audit verifies these complete recorded checks and unchanged validator source; it does not claim to rerun output arrays from timing JSON.

All current Metal calls make the required fresh input snapshots and perform positive GPU work. Q8’s two registered temporary inputs are part of its preserved adapter, not cached pandas input values; input-value hits remain zero. Q6 performs GPU grouping and a native CPU median/std finisher. PyArrow Q6 uses grouped lists/stddev plus exact per-group quantiles (2 workers at 10M, 8 at 100M); PyArrow Q8 and Q9 retain their published top-two and streaming Acero adapters.

Host: Apple M1 Ultra, 20 CPU cores, 64 GPU cores, 128 GiB RAM, macOS 26.5.1. Native budget 48 GiB; DuckDB, PyArrow and Polars oracle threads 20. Packages: pandas 3.0.5, NumPy 2.3.5, DuckDB 2.0.0, PyArrow 23.0.0. UTC interval: 2026-11-08T13:06:07.090483+00:00 through 2026-11-08T13:18:23.048419+00:00.

The host was shared and unisolated. Start/end load averages, aggregate GPU utilization and swap snapshots are retained; no specific background-process counts are inferred. Ranges and all slow calls remain visible. This rerun does not isolate the cause of differences from an earlier run.

[Independent audit](audit.json): 628 complete recorded validations. Large-file policy: rehashed during audit. The [preflight](input-preflight.json) verified canonical fixture/reference/native bytes before timing. The [qualification](qualification/checks.json) records fresh CPU/Metal builds, full tests, bindings and compatibility. Source snapshots at both endpoints include runtime, Python, workers, tests and vendored dependencies. [run.json](run.json) stores exact argv, declared/inherited environment information, log/result hashes and source/native pins. Logs and raw receipts retain every warmup, round, validation and historical control.

| Identity | Commit / SHA-256 |
|:---|:---|
| Current source | `4bf3f08f3fcaaf9dc34525d9074a8a1b949c86b9` |
| Current native | `c1e8826152c5a5b9cc9ff3753939702a00b70fad629761db85b8511bbe3f53cf` |
| Current shaders | `cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294` |
| Qualification checks | `5ebf948fe5e474f1d607fcf7243605852c09c1ad563e7ffd1e947f414dada519` |
| Source manifest | `83a21f3bf907b98ea1ea30d2750e33657593e468437640a8be9618d161ae186b` |
| Historical source | `540fdc2bcd5f1fb0f7f5c2711a73eb98e721ca89` |
| Historical native | `d4db726ca820d0e9a974b95fdfd6bf49b2b5a34585eb708f346db672d8798ff0` |
| Prior command receipt | `657d08fe0edb61bd1dbb4333095ef21c924fcecf6e7405592b3e12d9fbcb9c4e` |
| Input preflight | `a9cbff6b2938841184cdc03607a7373f565f9fb7e5af5529ec5392c835edb9bd` |
| Run receipt | `dfc7edf2c9b2175a6815705ec564990c607069b45371fd0dd742d4760b336fd9` |
| Auditor | `1e62574bb3da0e19aad49bd9867ee06200ccec67db7c236c418ea61b53d1baa9` |
| Report writer | `0a15903d06357e0b5f5bedeadb34f28577a3415605a91ad9c43cdf6c8c0f24d6` |

For replay, use the exact worker commands recorded in run.json with checked-out source `4bf3f08`, verified native/fixture paths and the recorded environment, selecting fresh output paths. The archived serial runner preserves the original orchestration and requires both HEAD and origin/main to equal `4bf3f08`. After a later merge advances origin/main, that historical-main guard intentionally prevents a literal runner replay; do not alter remote refs. The original orchestration and post-run audit commands, applicable while those pinned checkout conditions hold, are:

```sh
/Users/tunguz/Programming/metal-arrow/.build/h2o-import-venv/bin/python -B run_suite.py --out /absolute/path/to/fresh-report
/Users/tunguz/Programming/metal-arrow/.build/h2o-import-venv/bin/python -B audit_results.py --report-dir /absolute/path/to/fresh-report > /absolute/path/to/fresh-report/audit.json
```

The scripts retain original absolute source/build/input locations. Archive the reviewed auditor with its digest before rendering. Optional `--rehash-large` rechecks payload bytes after timing. The writer creates the report README and can replace only the H2O group-by section of the main README when explicitly invoked with `--update-main-readme`. All join and other benchmark sections remain outside that replacement.

[Previous all-ten-query measurements](../h2o-merged-m1-ultra-2026-11-07/README.md).
