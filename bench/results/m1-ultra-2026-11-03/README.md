# M1 Ultra benchmark run — 2026-11-03

**Metal Arrow's forced GPU route beat PyArrow in 34 of 36 directly comparable
column/table cases. All 36 results matched PyArrow.** The GPU won all cases at
16M and 64M rows; PyArrow won dictionary and table chunk combining at 1M.
The native CPU route on CPU storage also beat PyArrow in 31 of these 36 cases.
These are observed median wins on the recorded fixtures, not significance tests.

The practical limit is conversion overhead. In the 1,000,000-row pandas examples,
full GPU round trips accelerated sorting by 2.13–2.51×, but made take and filter
slower. Keeping data resident is important for the measured GPU advantage.

- [Complete comparison and methodology](comparison.md)
- [All column speedups: PNG](comparison-speedup.png) · [SVG](comparison-speedup.svg)
- [Machine-readable comparison](comparison.json)
- [Evidence audit](audit.md)
- [Exact commands, timings and exit codes](run-status.json)
- [Successful isolated S0 compatibility replay](pandas3-replay/run-status.json)

## Direct PyArrow comparison at 64M rows

Here 64M means 67,108,864 input rows. Times are median wall milliseconds over
20 calls, following three native warmups and one PyArrow warmup. Inputs were
already imported; output creation is included, while import/export is excluded.

| Operation | Metal GPU ms | PyArrow ms | PyArrow / GPU |
|---|---:|---:|---:|
| Integer column take | 77.17 | 780.79 | 10.12× |
| Chunked floating-point take | 77.95 | 852.03 | 10.93× |
| Integer column filter | 17.79 | 393.65 | 22.12× |
| Chunked Boolean filter | 17.47 | 378.49 | 21.66× |
| Dictionary chunk combine | 3.83 | 26.43 | 6.90× |
| Table take | 341.03 | 3,061.58 | 8.98× |
| Table filter | 31.13 | 614.26 | 19.73× |
| Table combine | 13.69 | 144.71 | 10.57× |
| Integer column sort indices | 656.61 | 9,595.01 | 14.61× |
| Descending floating-point sort indices | 585.72 | 12,930.73 | 22.08× |
| Two-key table sort indices | 784.39 | 24,819.93 | 31.64× |
| Chunked permutation inversion | 83.43 | 635.71 | 7.62× |

At 1M rows, PyArrow was 5.12× faster for dictionary combining and 1.52× faster
for table combining. The harness has no PyArrow dictionary-sort baseline;
a small direct check on installed PyArrow 23 also raised `ArrowNotImplementedError`
for `sort_indices` on `dictionary<int32, string>` chunked arrays. Those three
size cases are excluded from the 36 comparisons and win counts.

## Full pandas round trips at 1,000,000 rows

Each result matched pandas, including dtypes and index. Both resident GPU and
full round-trip timings are in the JSON files. These compare against pandas
operations, rather than direct `pyarrow.compute` calls.

| Dtypes | Operation | pandas ms | Full GPU ms | pandas / full GPU |
|---|---|---:|---:|---:|
| Arrow | Take | 8.09 | 47.77 | 0.17× |
| Arrow | Filter | 6.55 | 60.54 | 0.11× |
| Arrow | Sort | 137.84 | 54.98 | 2.51× |
| Nullable | Take | 8.04 | 50.95 | 0.16× |
| Nullable | Filter | 5.60 | 65.48 | 0.09× |
| Nullable | Sort | 129.63 | 60.98 | 2.13× |

The round-trip timer includes context creation, pandas/Arrow conversion, input
snapshots, GPU work, export and context close, in a warmed process. At 1,024
rows, every full GPU round trip was slower than its pandas counterpart.

## Coverage and correctness

All benchmark entry points were run sequentially. Native S1 suites used their
standard 1M/16M/64M sizes, 20 measured calls and three warmups.

| Suite | Completed coverage | Result |
|---|---|---|
| Raw primitives | 18 cases, 6 cold controls, 6 idle controls, 9 allocation cases | Native outputs agree byte for byte; GPU faster than PyArrow in all 18 timing comparisons, with semantic caveats below |
| Columns/chunks/tables | 39 cases, 13 cold controls | Native outputs agree; all 36 available PyArrow comparisons agree |
| CSR construction | 12 uniform/skewed, directed/undirected cases; CPU, cached GPU and uncached GPU | All routes match the metal-graph oracle byte for byte |
| pandas examples | 12 cases across Arrow/nullable dtypes and 1,000,000/1,024 rows; 20 repetitions | Exact pandas equality and dispatch checks pass |
| S0 incumbent workloads | All six suites at smoke/medium/large, three repetitions | pandas dtype failures in original stack; affected workloads pass isolated replay |
| S0 process/RSS profiles | All suites at medium/large, three fresh processes; graph CPU controls | pandas/application failures in original stack; affected profiles pass isolated replay |

Native Metal CTest: **33/33 pass**, including API/shader validation. Native
CPU/S0 CTest: **20/20 pass**. S1 Python tests: **137 pass**, plus **67 pass**
with Metal storage and poisoned outputs. The original S0 run had six failures
among 89 tests, all involving pandas string-storage dtype round trips. With
pandas 3.0.5, **89/89 S0 tests and all nine replay commands pass**.

CSR is compared against metal-graph, which performs additional worklist
construction; S0 measures incumbent application pipelines. Neither is a direct
PyArrow acceleration comparison. There is no separate timing script for every
exported API, such as factorization. `compare.py` and `compare_columns.py` are
report generators rather than additional workloads.

## Environment and interpretation

- Host: `BOJANs-Mac-Studio-860.local`, Apple M1 Ultra, 20 CPU cores
  (16 performance + 4 efficiency), 64 GPU cores, 128 GiB RAM, macOS 26.5.1.
- Metal Arrow commit: `bfc7c53df59cd6dcd2eb0d17053a75a5441679e8`.
- Python 3.14.2, NumPy 2.3.5, PyArrow 23.0.0, pandas 2.3.3; MLX 0.32.4.
  The compatibility replay changes only pandas to 3.0.5 in another environment.
- CMake `RelWithDebInfo`, `MA_ENABLE_METAL=ON`; build settings, compiler,
  dependency revisions and package inventory are preserved in
  [build-provenance.json](build-provenance.json), both CMake cache files,
  [benchmark-packages.txt](benchmark-packages.txt), and logs.
- The implementation and benchmark source files were not changed. Recorded
  source/library hashes are included in the benchmark JSON and checked in the audit.
- GPU execution is explicitly forced. `AUTO` still selects the CPU. There is
  no production drop-in Python adapter in this checkout.
- Timings use synchronous wall time, not just GPU busy time. The warm GPU
  contexts reuse allocated buffers. First-use and idle controls are separate;
  raw primitive first GPU calls took 8.34–16.31 ms.
- Raw scan returns an exclusive prefix plus total; the PyArrow baseline is
  inclusive. Raw sorting returns keys and positions; PyArrow returns positions.
  Primitive benchmark output equality is checked among native routes, not
  against the PyArrow baseline. The column suite is the primary direct comparison.
- PyArrow/NumPy result destruction is inside the S1 baseline timer, whereas
  native output release occurs afterward. The standard scripts use fixed
  seeds and route order. Output chunking may differ; logical equality is checked
  after combining chunks.
- This is a working desktop, with background activity recorded in the
  [aggregate load summary](process-load-summary.json). Full process snapshots
  and the unrelated global package inventory are retained locally and excluded
  from publication. Existing swap occupancy was present. A sampled interval
  during the long sort had zero page-outs/swap-outs and 16 page-ins from swap;
  this is not an idle-host or full-run memory-pressure qualification.

The S0 incompatibility was pandas 2.3.3 reconstructing Arrow-backed strings as
Python-backed strings through Arrow metadata. Logical output matched, but dtype
checks failed. The repository pins pandas 3.0.5, whose default reconstruction
preserves the expected Arrow storage. Original failed logs and reports are kept
unchanged; successful replay reports live under `pandas3-replay/`. PyArrow 23 and
the main benchmark environment were not changed.

## Reproduce or inspect

Raw samples and provenance are in each suite's JSON companion. Every executed
command, its environment overrides, timestamps and log path is in the two
`run-status.json` files. `run_all.py` runs the complete sequential matrix and
preserves failed command results; `replay_pandas3.py` creates the isolated
compatibility environment after the main run finishes; `summarize.py --chart`
regenerates the comparison and plots without running benchmarks.

To rerun without overwriting this evidence, copy those three scripts into a new
sibling directory under `bench/results/`, then run them in that order using
`.build/bench-venv/bin/python -B`. The runners reuse the built libraries,
dependencies and graph oracle in `.build/`. The saved build/configuration logs
record how those dependencies were prepared on this machine.
