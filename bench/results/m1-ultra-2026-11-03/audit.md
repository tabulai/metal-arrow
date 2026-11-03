# Evidence audit: M1 Ultra, 2026-11-03

This audit covers the completed native/S1 validation logs, all three S1 benchmark suites, and all four pandas example records. All requested checks on those records passed. The original S0 matrix finished with the preserved pandas dtype failures described below. The separate pandas 3 replay then completed with **all nine jobs passing**, including all 89 S0 tests and the affected workloads/profiles.

The audit read existing evidence, recomputed statistics and source/library hashes, and checked coverage. It did not rerun tests, execute benchmark operations, or change the measurement environment.

## Machine and environment

- Host: `BOJANs-Mac-Studio-860.local`; Apple M1 Ultra, 64 GPU cores, 128 GiB unified memory, macOS 26.5.1.
- Python 3.14.2; NumPy 2.3.5; PyArrow 23.0.0. The main environment uses pandas 2.3.3.
- Native library: `.build/s1/libmetalarrow.dylib`, SHA-256 `a0bbbc29567aad732c475c42b54e7391bf7baee3c67b2649637477be4e958390`.
- Standard S1 timings: 20 measured calls, three native warmups, one PyArrow warmup, forced GPU execution, default Metal buffer cache, baselines enabled.
- Other applications were active. The [aggregate process-load summary](process-load-summary.json) records a process at about 96% CPU before the column phase. Full process inventories are retained locally and excluded from publication. These are working-machine measurements; the audit does not establish idle or isolated-machine conditions.

## Validation logs

| Evidence | Recorded result | Scope |
| --- | --- | --- |
| [Native CTest](logs/s1-ctest.log) | 33/33 passed, 0 failed | Includes GPU primitive, GPU column and construction validation runs |
| [S1 Python](logs/s1-python.log) | 137 tests, OK | Includes graph-oracle and pandas example tests; no skipped-test summary |
| [Metal-storage Python](logs/s1-python-metal.log) | 67 tests, OK | `MA_S1_ARROW_STORAGE=metal`, `MA_S1_POISON=1`, pattern `test_native_[aest]*.py` |
| [S0 Python, original environment](logs/s0-python.log) | 89 tests, 6 failures | Preserved as failed; see the S0 section below |
| [S0 Python, separate pandas 3 environment](pandas3-replay/logs/s0-python.log) | 89 tests, OK | pandas 3.0.5; PyArrow remains 23.0.0 |

The 67-test run is an additional storage/poison configuration over a subset of the S1 tests, not 67 new independent features.

## Primitive record audit

Source: [gpu-primitives.json](s1-primitives/gpu-primitives.json), [generated benchmark table](s1-primitives/gpu-primitives.md).

- Complete unique matrix: six primitives at each of 1M, 16M and 64M rows, **18 cases**. Labels mean powers of two: 1,048,576; 16,777,216; 67,108,864 rows.
- **87 route records and 1,740 samples**. Every route has 20 finite positive samples. Recomputed medians and nearest-rank p95 values match the stored summaries.
- All 18 cases have valid SHA-256 output digests. The producer compares all three native routes byte for byte before timing and stores their common digest. This is evidence of the producer's completed equality checks; the audit did not regenerate outputs.
- Every measured GPU route reports positive dispatches and GPU time. Warm GPU calls allocate zero new native buffers and reuse 3–8 buffers per call.
- All six fresh-process first/second-call controls are present. First GPU calls range from 8.34 to 16.31 ms.
- All six 16M cases contain three after-idle samples. For example, scan after idle takes 7.62–14.22 ms, compared with a 1.67 ms warm median.
- All nine allocation controls are present: fresh Metal, reused Metal and CPU storage at 128, 512 and 1,024 MiB. Each has 20 samples with matching medians/p95 values.
- Recorded source-before/source-after hashes match. All 48 listed source files and the native library still match their recorded hashes at audit time.

All 18 recorded primitive GPU medians are below their PyArrow baselines. These are timing comparisons with explicitly different boundaries for some operations: native scan is exclusive plus total versus PyArrow inclusive; native raw sorts return keys plus positions versus PyArrow positions. The script checks native equality but does not compare primitive outputs directly with PyArrow.

The largest small-case GPU p95/median ratios are 1.68 for 32-bit sorting, 1.67 for nullable take and 1.52 for scan, all at 1M. The largest individual 1M scan sample is 3.15 times its median. These samples remain in the evidence; the audit discarded none.

## Column, chunk and table record audit

Source: [gpu-columns.json](s1-columns/gpu-columns.json), [generated benchmark table](s1-columns/gpu-columns.md).

- Complete unique matrix: 13 cases at each of the same three sizes, **39 cases**.
- **153 route records and 3,060 samples**. Every route has 20 finite positive samples. Recomputed median, nearest-rank p95 and minimum match the recorded values.
- All **36 available PyArrow comparisons explicitly record `pyarrow_agrees: true`**. There are zero false or missing agreement flags among cases with a baseline.
- The three chunked-dictionary-sort cases have no PyArrow timing in this harness and are excluded from PyArrow win counts.
- The producer compares GPU and native CPU results before timing: values/nulls, chunk lengths and accounting, with floating values compared by bits. This suite records agreement flags rather than output digests; it must not be described as carrying 39 output SHA-256 certificates.
- Every GPU case reports positive command-buffer/dispatch counts and GPU time. CPU routes report no GPU timing/dispatch fields. All warm GPU cases record zero new native allocations and 4–82 reused buffers per call.
- All 13 fresh-process first/second-call controls are present. First calls range from 11.69 to 71.42 ms; second calls range from 0.77 to 5.09 ms.
- Recorded source-before/source-after hashes match. All 48 listed source files and the native library still match their recorded hashes at audit time.

| Size | Verified PyArrow comparisons | GPU median wins | Native CPU median wins |
| --- | --- | --- | --- |
| 1M | 12 | 10 | 9 |
| 16M | 12 | 12 | 11 |
| 64M | 12 | 12 | 11 |
| Total | 36 | **34** | **31** |

Native CPU counts above use CPU storage. A win means a strictly lower recorded median; no significance threshold was applied.

The two GPU losses are at 1M: dictionary combine, GPU 0.720 ms versus PyArrow 0.140 ms; table combine, GPU 1.048 ms versus PyArrow 0.691 ms. The largest verified PyArrow/GPU ratio is 40.63× for 1M two-key table sort. At 64M, all 12 comparable GPU cases win, from 6.90× for dictionary combine to 31.64× for two-key sorting.

Tail variability is visible in the small cases and fast combines: GPU p95/median reaches 1.68 for 1M integer sorting and 1.62 for 64M dictionary combine. These are variability observations, not evidence of malformed summaries.

## CSR construction record audit

Source: [csr-build.json](s1-csr/csr-build.json), [generated benchmark table](s1-csr/csr-build.md).

- Complete unique matrix: uniform/skewed graphs, directed/undirected, and 1M/16M/64M edges, **12 cases**.
- All three native routes are present: CPU, GPU with cache and GPU without cache. Each case also has metal-graph build and incoming-orientation timing arrays: **60 timing distributions and 1,200 samples** in total.
- Every distribution contains 20 finite nonnegative samples. All actual build/native timings are strictly positive; zero incoming-orientation samples for undirected graphs are expected. Recomputed medians, nearest-rank p95 and minima match.
- The producer explicitly compares each native route's arrays byte for byte with the metal-graph oracle before timing, failing immediately on a mismatch. These completed records establish that the producer's gates passed; output hashes are not stored by this suite.
- CPU counters show zero GPU operations, command buffers and dispatches. Both GPU routes show positive operations/command buffers/dispatches. Cached GPU builds make zero new native allocations and reuse buffers; uncached builds allocate fresh buffers and record zero cache reuses.
- Source-before/source-after hashes match. All **53 source files**, the native library and the metal-graph oracle binary still match their recorded hashes. Oracle provenance names committed metal-graph revision `64a5ecf6688526a1e588a8b335bf4d6200e23a81`.

GPU build medians are below the metal-graph reference in all 12 cases, with cache-on ratios from **2.16× to 20.02×** and cache-off ratios from **1.34× to 13.45×**. These compare against metal-graph, not PyArrow. For directed graphs the reference is the sum of the build median and incoming-orientation median, not a median of paired sums. The composition also omits some metal-graph worklists; both boundaries must accompany any performance claim.

## Pandas example record audit

Sources: [Arrow 1,000,000](pandas-arrow-1000000.json), [nullable 1,000,000](pandas-nullable-1000000.json), [Arrow 1,024](pandas-arrow-1024.json), [nullable 1,024](pandas-nullable-1024.json).

- Complete matrix: both dtype backends at both sizes, with take/filter/sort in every report, **12 cases**.
- Each case has resident GPU, resident native CPU, pandas and full GPU round-trip timings: **48 timing distributions and 960 samples**. Every distribution has 20 finite positive samples; two warmups precede measurement.
- All medians match. All p95 values match **NumPy's default linear percentile interpolation**; this differs from the nearest-rank p95 used by the S1 scripts and is not a reporting error.
- All 12 records explicitly report `pandas_equal: true`. The producer checks the complete exported DataFrame, including metadata/index, against pandas for resident CPU, resident GPU and full round trip before timing.
- Both checked-call and measured-call resident GPU counters show positive completed GPU operations, command buffers and dispatches. Resident CPU counters show zero GPU work. Every measured resident GPU route records zero new native allocations. Over 20 calls, take/filter/sort reuse 460/440/1,080 buffers respectively; sort performs two completed native GPU operations per call.
- All four reports share the same 50-file source manifest and native library. Every listed source-file hash and the library hash still matches. The example's producer rechecks source/library hashes before writing its JSON; it does not store a separate `source_after` field.
- All stored pandas/full-GPU ratios match ratios recomputed from medians.

| Dtypes | Rows | Operation | pandas ms | Resident GPU ms | Full GPU round trip ms | pandas/full GPU |
| --- | --- | --- | --- | --- | --- | --- |
| Arrow | 1,000,000 | take | 8.089 | 1.963 | 47.775 | 0.169× |
| Arrow | 1,000,000 | filter | 6.548 | 1.332 | 60.544 | 0.108× |
| Arrow | 1,000,000 | sort | 137.837 | 6.176 | 54.978 | **2.507×** |
| nullable | 1,000,000 | take | 8.044 | 1.694 | 50.948 | 0.158× |
| nullable | 1,000,000 | filter | 5.604 | 1.358 | 65.477 | 0.086× |
| nullable | 1,000,000 | sort | 129.627 | 6.237 | 60.976 | **2.126×** |

All six 1,024-row cases lose to pandas for both resident GPU operations and full GPU round trips. At one million rows, resident GPU operations win in all six cases, but only the two sorting cases retain that advantage after conversion/import/export. These examples use pandas 2.3.3 and compare pandas operations, including Arrow-backed pandas where requested; they are not direct PyArrow benchmarks.

## S0 failures and separate replay scope

The original pandas 2.3.3/PyArrow 23 environment has six S0 test failures. Two diagnostic failures explicitly show Arrow-backed strings returning as Python-backed strings after `Table.to_pandas()`. The P1 smoke record reports correct logical checksum and selected rows while input/ingest dtype preservation fails. The aviation P1 test fails the same dtype-preservation requirement. The [original failure log](logs/s0-python.log) remains authoritative for this run.

In the completed original matrix, P1 and P1_REAL fail at smoke, medium and large sizes while G1, GEO1, G1_REAL and GEO1_REAL pass. The medium/large profiles likewise fail for pandas and applications while graph/geo pass. The explicit graph-CPU large run and graph-CPU medium profile both pass. See the [main run status](run-status.json) for the exact commands and preserved logs.

The repository reference environment declares pandas 3.0.5. Source inspection explains the difference: PyArrow stores the pandas dtype name `string`, and pandas 2.3.3 resolves that unqualified nullable string dtype to Python storage. Pandas 3.0.5 resolves automatic storage to PyArrow when available.

A separate environment changes only pandas to 3.0.5 while retaining NumPy 2.3.5 and PyArrow 23.0.0, plus the same MLX/geospatial packages. All **nine replay jobs pass with exit code 0**: the [89 S0 Python tests](pandas3-replay/logs/s0-python.log), pandas smoke/medium/large workloads, the application workload, and pandas/application profiles at both medium and large sizes. All four replay profile records report unchanged source identity and consistent output checksums. The [separate replay status](pandas3-replay/run-status.json) records completion at 2026-11-03 18:11:17 UTC (13:11:17 EST).

This supports the version-specific diagnosis while preserving the original pandas 2.3.3 failures as distinct evidence. None of the S1/PyArrow 23 timings above was replaced by a replay. The generated [comparison](comparison.md) has complete planned coverage, zero source/equality check issues, and exactly three missing PyArrow dictionary-sort baselines; its chart uses only the 36 explicitly verified column comparisons.

## Interpretation limits

S1 operation timers use resident imported inputs and warmed contexts/caches. They include output creation but exclude import/export; native output release occurs outside the timer, while PyArrow temporary destruction occurs inside it. Fixed seeds and fixed route order also limit generalization. The native CPU references are single-threaded. Use wall-clock medians for user-visible operation comparisons; GPU busy time is supplemental.

The pandas examples distinguish resident timings from full conversion round trips. CSR uses metal-graph as its reference. S0 measures incumbent pipelines. Their results must retain these distinct meanings in the final report.

## Audit evidence hashes

| File | SHA-256 |
| --- | --- |
| `logs/s1-ctest.log` | `e19f7122e383acf486263d123306de1d6e7a2b686b9d30c5d99115f0059b0a1b` |
| `logs/s1-python.log` | `59f05e7ae3860249b51aec8fac88ab214413bfad031bddc89d58e92eb9728705` |
| `logs/s1-python-metal.log` | `84c28920d56bfcc53f56efbfa74cb7f0166a6254a3a30a61b14f1c3e165ed9ac` |
| `s1-primitives/gpu-primitives.json` | `00fc88effb16b1c8747c48cc85d99ce90edc22aacbf72a581248c1a72de44b35` |
| `s1-columns/gpu-columns.json` | `bef77300828a31bf44f2a6678610e329071aeb3041e573e6dacbb3b0d5d49d4c` |
| `logs/s0-python.log` | `510dc1ab2c4d8298dd8546bbae0e590fa2a254c3d893bf922eae532cd5d8cbc7` |
| `s1-csr/csr-build.json` | `cef46dfafcc1ca2ee33fb1d4bb11686010771e8eb0cf12c1ab85997f7fb3194e` |
| `pandas-arrow-1000000.json` | `1d1d0669fdbcd868672de3a844402e7f38b9f4332c54f967c5495b520bcf645f` |
| `pandas-nullable-1000000.json` | `0fb74e104aad57564ae6d4dbcd45fd30d1a2e7654bc637e4e4d51738f5c06f35` |
| `pandas-arrow-1024.json` | `5e39a7736432953faa83ed66c4e87fd251ac8c4d8ba90611be67749348de73ef` |
| `pandas-nullable-1024.json` | `65e6bcdb655d8ef4173801da6b5682908cf850e9840d6a5d5d14266d6e88c3b7` |

Primitive source digest: `6350e94ae69a804574eefe29916ec1b49cf8f9f4ebbc038048c1ba30e6d224bf`.
Column source digest: `35a20b2a63945f30ec3a43c3d673647e805e28a67bee6a7f044b79eaf93de107`.
CSR source digest: `1c9065a1f022907e4ebb9b705ff1b6f70489a9dbf4a57c18a6b74570c75474b5`.
Pandas source digest: `bc73123fc5fbf81d8522ac01c6e53d0ee27c3347349d2417207b5bb52968ce61`.
These differ because each suite includes its own benchmark script and applicable helper modules in the source manifest; the measured native library is identical.
