# Metal Arrow

An Arrow-compatible Metal backend in development for pandas, metal-graph and
mlx-geospatial. **S1 is in progress** with an experimental native shared library:
retained CPU/Metal storage, allocation admission, native CPU take/scan,
[Arrow columns, chunks and native C import/export](docs/s1/arrow-columns.md),
[schema-preserving column/chunk take and filter](docs/s1/selection.md),
[tables over independently chunked columns](docs/s1/tables.md),
[stable sorting and permutation inversion](docs/s1/sorting.md),
[factorization with dictionary encode/decode](docs/s1/factorization.md), a
[Metal compute runtime with forced-GPU routes](docs/s1/gpu-execution.md) for the
raw take, scan, sort and inversion primitives, a
[per-context Metal buffer cache](docs/s1/buffer-cache.md) that reuses released storage,
[forced-GPU column, chunk and table routes](docs/s1/gpu-columns.md) for
selection, sorting and inversion, and
[construction and segment primitives](docs/s1/construction.md) (histogram,
stable descending positions, gather, COO symmetrization, stable COO→CSR,
segment boundaries and integer reductions on both routes; float segment sums on
the CPU), whose composition reproduces metal-graph's `Graph::build` byte for
byte.
Schemas, nested layouts, dictionaries and metadata survive owned snapshot
imports, independently retained exports, native selection and table streams.
Python packaging, GPU routes for strings, lists and factorization, measured AUTO
routing and production consumer adapters are still to come.

**S0 is complete for two reference environments**: feasibility contracts,
native interchange experiments and incumbent application baselines. The
[closure record](bench/results/s0-closure.md) preserves that evidence and its limits.

Read the [implementation plan](docs/implementation-plan-v0.1.md),
[closure scope](docs/s0/closure-scope.md),
[capability inventory](bench/workloads/s0-capabilities.json), and
[S0 decisions](docs/s0/decisions.md).

## Build and test the native foundation

The core needs CMake and a C++20 compiler. It links neither Python, libarrow
nor MLX. CPU storage is the default; add `-DMA_ENABLE_METAL=ON` on Apple Silicon
to enable owned shared Metal buffers. The metal-cpp headers are vendored in
`third_party/metal-cpp` (see its `PINNED_VERSION.md`), so a clean checkout
builds without other repositories. `CMakePresets.json` names the same
configuration (`cmake --preset metal`) plus sanitizer and CPU-only trees:
`metal-asan-ubsan`, `metal-tsan`, `cpu-only` and `cpu-asan-ubsan`.

```sh
cmake -S . -B .build/s1 -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMA_ENABLE_METAL=ON
cmake --build .build/s1 -j 6
ctest --test-dir .build/s1 --output-on-failure
python3 -B -m unittest discover -s tests/s1 -v
MA_S1_ARROW_STORAGE=metal python3 -B -m unittest discover -s tests/s1 -p "test_native_[aest]*.py" -v
```

The final command uses PyArrow as an independent oracle and ctypes to call
`libmetalarrow`. With `MA_S1_POISON=1` the Python suites create contexts that
poison unwritten output bytes; ctest registers poisoned native runs too. See the [current Arrow validation evidence](bench/results/s1-arrow/validation.md)
and the [first foundation checkpoint](bench/results/s1/validation.md).
New GPU routes follow the [kernel conventions](docs/s1/kernel-conventions.md)
and [ABI conventions](docs/s1/abi-conventions.md). Their native tests build on
`tests/native/route_harness.hpp`, which compares the CPU route with forced GPU
and also checks command-buffer counts, memory budgets and steady-state reuse.
The [mutation runner](docs/s1/mutations.md) checks that the tests notice
seeded bugs:

```sh
python3 tests/mutation/run.py --suite tests/mutation/seed.json
python3 tests/mutation/run.py --suite tests/mutation/x0.json
```
`include/ma_runtime.h` provides synchronous immutable storage, explicit import
copy policies, memory counters and checked operations. Forced GPU execution of
the raw primitives runs Metal kernels on Metal-storage contexts, matches the
native CPU route exactly and fails with an unsupported status anywhere else; AUTO
selects the CPU until measured routing constants exist. See the
[GPU execution contract](docs/s1/gpu-execution.md); ctest also runs the GPU tests
under Metal API and shader validation. Metal-storage contexts cache released
buffers for reuse by later allocations of the same capacity; cached bytes stay
charged until reused, evicted or trimmed. See the [buffer cache contract](docs/s1/buffer-cache.md).
Column, chunk and table take, filter, combine, sort_indices and inversion also
have forced-GPU routes for null, Boolean, fixed-width, struct and dictionary
layouts. They read chunked inputs through tables of GPU addresses and match the
CPU results byte for byte, including accounting and retained dictionaries. See
the [GPU column routes](docs/s1/gpu-columns.md).
The construction and segment primitives in `ma_runtime.h` have native CPU and
forced-GPU routes; float segment sums are CPU-only for now. Their composition of
metal-graph's build is compared with `Graph::build` itself by an opt-in suite
that needs an oracle linked from the metal-graph checkout:

```sh
tests/oracle/build_mg_oracle.sh   # builds .build/mg-oracle/mg_build_oracle
python3 -B -m unittest discover -s tests/s1 -p test_metal_graph_csr.py -v
```

Without the oracle that suite is skipped as unavailable. See the
[construction contract](docs/s1/construction.md).
`include/ma_arrow.h` adds columns, exact schemas, chunk collections and Arrow C
arrays/streams. Arrow imports snapshot under AUTO/ALWAYS; NEVER rejects. Exports
share native storage and outlive their original handles. See the
[Arrow contract](docs/s1/arrow-columns.md) for supported layouts and memory limits.
Column and chunk take/filter keep the values schema exactly, retain dictionaries
and validate indices before allocating; see the [selection contract](docs/s1/selection.md)
for null, chunking and dictionary rules and where they differ from PyArrow. Its
native CPU routes were rewritten for speed and are measured against PyArrow in the
[selection comparison](bench/results/s1-cpu-selection/m4/comparison.md).
Tables keep each column's chunk boundaries; aligned ranges, zero-copy record batch
streams and explicit coalescing are described in the [table contract](docs/s1/tables.md).
Stable `sort_indices` on columns, chunks and multi-key tables follows PyArrow 20's
null, NaN, signed-zero and dictionary rules; raw key/value radix sorting and exact
permutation inversion serve graph-style buffers. See the [sorting contract](docs/s1/sorting.md).
Factorization groups by sorting, not hashing, with explicit first/sorted order, null
policy and PyArrow-bitwise or pandas-numeric float equivalence; dictionary
encode/decode match PyArrow 20. See the [factorization contract](docs/s1/factorization.md).

## Pandas GPU examples

Three [runnable pandas examples](examples/README.md) demonstrate explicit GPU
take, nullable-mask filtering and stable multi-key sorting, with exact pandas
comparisons, dispatch assertions and separate resident/full-round-trip timings:

```sh
python3 -B -m examples.pandas_gpu --rows 1000000 --repeat 5 --backend arrow
python3 -B -m unittest discover -s tests/s1 -p test_pandas_gpu_examples.py -v
```

These use the experimental C ABI from this checkout. AUTO continues to select CPU.

## Transparent pandas acceleration (experimental)

`metal_arrow.pandas` speeds up existing pandas code on Arrow-backed dtypes
(`pd.ArrowDtype`, `dtype_backend="pyarrow"`) without changing it:

```python
import metal_arrow.pandas
metal_arrow.pandas.enable()
# unchanged pandas code: df[mask], df.iloc[pos], df.sort_values([...]), reindex, ...
```

`enable()` patches four pandas entry points:

- `ArrowExtensionArray.take`
- `ArrowExtensionArray.__getitem__` (Boolean mask only)
- `ArrowExtensionArray.argsort`
- `pandas.core.sorting.lexsort_indexer`

Each patched call checks its input first. A call runs natively only when its
dtype, options and size are supported; otherwise pandas' original code runs.
Native routes support fixed-width numeric, Boolean, temporal and decimal types,
plus dictionary-encoded columns for take and filter. Multi-key sorts with NaN
float keys, string keys or `Categorical` keys keep pandas' own ordering path.

Imported columns and native results stay resident between calls, so chained
operations avoid repeated conversion. Native errors fall back to the original
path unless `MA_PANDAS_STRICT=1`. `metal_arrow.pandas.status()` reports native
calls, fallback reasons, residency hits and GPU counters.

Per-operation size thresholds come from `bench/pandas_dropin/sweep.py` and are
stored per chip in `python/metal_arrow/pandas/thresholds.json`. On the recorded
M4 Max these thresholds are:

| Operation | Native from |
|---|---|
| Multi-key sort | 256K rows |
| Take | 2M rows |
| Single-key argsort | 4M rows |
| Series Boolean-mask filter | never (PyArrow was faster at every tested size) |

`MA_PANDAS_MIN_ROWS` overrides all of them. DataFrame Boolean filtering
reaches the native take route, because pandas converts the mask to positions.

```sh
pip install .            # builds libmetalarrow with Metal into the wheel
PYTHONPATH=python python3 -B -m unittest discover -s tests/pandas -v
PYTHONPATH=python python3 -B -m bench.pandas_dropin.pipeline --rows 1M,16M --repeat 5
```

The [drop-in pipeline benchmark](bench/results/pandas-dropin/m4-max-2026-11-04/README.md)
runs the same unmodified pandas code with and without `enable()`:
filter → two-key sort → `iloc` sample → timestamp sort → `head`. "Cold" clears
the residency cache before every call; "warm" keeps it. Times are median ms on
M4 Max, conversions included, outputs checked equal first:

| Rows | pandas | patched, cold | patched, warm |
|---:|---:|---:|---:|
| 1M | 86.8 ms | 36.2 ms (2.4×) | 35.7 ms (2.4×) |
| 16M | 2,054 ms | 739 ms (2.8×) | 586 ms (3.5×) |
| 64M | 13,854 ms | 1,824 ms (7.6×) | 1,105 ms (12.5×) |

Correctness evidence: pandas' own suites for Arrow and string extension arrays,
sort_values, iloc/loc and frame indexing were run with
`tests/pandas/pandas_suite_plugin.py`. The plugin sets threshold 0 and strict
mode, so every supported call goes native. The patched run gave the same
results as an unpatched run: 31,853 passed, 0 differences, with tens of
thousands of native take, filter and argsort calls. Requires pandas 3.0.x,
because the patches target its internals.

## Benchmarks against PyArrow

The [M1 Ultra run](bench/results/m1-ultra-2026-11-03/README.md) complements the
[M4 Max column measurements](bench/results/s1-cpu-selection/m4/gpu-columns.md).
Both recorded GPU runs were faster than their local PyArrow baseline in **34 of
36 comparable column/table cases**, with matching results in all 36. Each also
includes three dictionary-sort cases without a direct PyArrow baseline. The GPU
won every comparable case at 16M and 64M rows; PyArrow won dictionary and table
chunk combining at 1M.

| Recorded environment | GPU cores | RAM | NumPy | PyArrow | Column measurements |
|---|---:|---:|---|---|---|
| M4 Max, 2026-10-21 | 40 | 128 GiB | 2.5.2 | 20.0.0 | [Full results](bench/results/s1-cpu-selection/m4/gpu-columns.md) |
| M1 Ultra, 2026-11-03 | 64 | 128 GiB | 2.3.5 | 23.0.0 | [Full results](bench/results/m1-ultra-2026-11-03/comparison.md) · [Chart](bench/results/m1-ultra-2026-11-03/comparison-speedup.png) |

Selected **64M-row** results (67,108,864 rows), in median wall milliseconds:

| Operation | M4 GPU ms | M4 PyArrow ms | M4 speedup | M1 GPU ms | M1 PyArrow ms | M1 speedup |
|---|---:|---:|---:|---:|---:|---:|
| Integer column take | 28.30 | 435.19 | 15.38× | 77.17 | 780.79 | 10.12× |
| Integer column filter | 18.82 | 280.94 | 14.93× | 17.79 | 393.65 | 22.12× |
| Table take | 145.83 | 1,587.37 | 10.88× | 341.03 | 3,061.58 | 8.98× |
| Two-key table sort indices | 153.42 | 15,200.41 | 99.08× | 784.39 | 24,819.93 | 31.64× |

Each speedup is **that host's PyArrow time divided by its forced-GPU time**.
These are separate measurements with different software versions and
source/library hashes, not a controlled M1-versus-M4 hardware comparison.
Each column case uses 20 measured calls after three native warmups and one
PyArrow warmup. Inputs are already imported and output creation is timed;
import/export is excluded, and the GPU context reuses cached buffers. The
reports retain every sample, p95, equality checks and provenance. The M1 run was
on a working desktop with background activity. AUTO still selects the CPU.

**Conversion costs matter.** In the one-million-row pandas examples, complete
GPU round trips accelerated sorting by **2.13–2.51× on M1 Ultra** and
**1.99–2.33× on M4 Max**, across nullable and Arrow dtypes. Take and filter were
slower than pandas on both hosts once conversion and context setup were included;
all tested 1,024-row round trips were slower too. See the
[M4 pandas showcase](bench/results/pandas-showcase/README.md) and
[M1 round-trip results](bench/results/m1-ultra-2026-11-03/README.md#full-pandas-round-trips-at-1000000-rows).
The M4 examples use five measured calls; the M1 examples use 20, both after two
warmups. These measurements cover the documented fixtures and execution paths.

The M1 evidence also includes all 18 raw primitive cases, 12 CSR construction
cases, 12 pandas example cases, S0 workloads and process profiles. All S1 and
pandas output checks passed. Legacy S0 string-storage dtype failures with pandas
2.3.3 passed an isolated replay using the repository's pinned pandas 3.0.5;
the original failures remain recorded. See the
[audit](bench/results/m1-ultra-2026-11-03/audit.md) for validation and timing
boundaries, including raw scan/sort semantic differences and the separate
metal-graph reference used for CSR construction.

## Build and test S0

CPU-only C ABI/range checks need CMake and a C++20 compiler:

```sh
cmake -S . -B .build/s0 -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build .build/s0 -j 6
ctest --test-dir .build/s0 --output-on-failure
```

The physical Metal probe requires Apple Silicon, Xcode, nanobind and PyArrow
headers. It uses the vendored metal-cpp headers in `third_party/metal-cpp` by default.
Neither libarrow nor MLX is linked into the native probe.

```sh
cmake -S . -B .build/s0 \
  -DMA_S0_METAL_PROBE=ON \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build .build/s0 -j 6
python3 -B -m bench.s0.build_graph
python3 -B -m unittest discover -s tests/s0 -v
python3 -B -m bench.s0.run --size smoke --repeat 3 \
  --output bench/results/s0-smoke.json
```

Set `-DMA_METAL_CPP_DIR=/absolute/path/to/metal-cpp` for other header locations;
set `MA_METAL_CPP_DIR` to the same directory when recording a report. Select the
Python interpreter with CMake's `-DPython_EXECUTABLE=...` if necessary.
`requirements-s0.txt` records the tested Python versions; installation is not
performed by any probe.

The graph builder compiles the existing sibling source into a fresh directory
under `.build/s0-graph`, with a copied importable Python package and a provenance
record. It hashes source, headers, tools and configuration before/after the build,
then checks package and binary identity at import. It does not edit or install
the downstream consumer. The default verified record is selected automatically;
unverified existing extensions can support behavior checks but cannot pass the
build-provenance contract.

Consumer and native locations can be selected explicitly:

- `MA_S0_GRAPH_SOURCE`: metal-graph checkout; default `../metal-graph`.
- `MA_S0_GRAPH_PROVENANCE`: verified graph build record; default
  `.build/s0-graph/provenance.json` when present.
- `MA_S0_GEOSPATIAL_SOURCE`: mlx-geospatial checkout; default `../mlx-spatial`.
- `MA_S0_NATIVE_DIR`: built probe module directory; default `.build/s0/python`.

`--suite pandas|graph|geo|interop|memory|applications` narrows the run.
`--contracts-only` omits timed workloads. Synthetic stress fixtures have
`smoke`, `medium` and `large` sizes; the real application fixture has one fixed
size. Run performance suites sequentially. `MG_FORCE_CPU=1 ... --suite graph`
forces the incumbent graph CPU path in a fresh process; the separate descriptor
boundary check still creates controlled Metal buffers.

Every run writes JSON and a Markdown summary (`--output` must end in `.json`).
Source/package/build/workload identity is checked before and after execution.
Exit **0** means all requested
checks passed, **1** means a correctness/capability failure, and **2** means a
required dependency was unavailable. `--allow-unavailable` relaxes only exit 2.
Unittest skips for absent optional dependencies do not qualify a GPU environment.
Green unit tests alone do not establish that all closure gates passed.

## Current S0 boundaries

The [graph](docs/s0/graph-contract.md) and
[geometry](docs/s0/geospatial-contract.md) prototypes use actual retained
`ma_buffer_view` descriptors, nonzero offsets and native ownership callbacks.
They exercise existing consumer APIs through CPU/Arrow views, preserve canonical
data and record known copies. Direct graph native-buffer adoption, a production
GeoArrow adapter and complete internal-copy accounting remain later work.

An explicit Arrow compatibility helper normalizes empty sliced chunks at offset
zero while preserving values, types, metadata and imported chunk structure.
The pinned PyArrow 20 raw-import failure remains diagnostic evidence; the
contract now requires the normalized route to work. This is a local import
policy, with unsupported layouts rejected, not a dependency patch or global
monkeypatch.

**Immutable MLX inputs require an owned copy.** Experiments with MLX 0.32.2
observed input donation mutate shared producer storage during computation, even
when the NumPy view reported `writeable=False`. The initial DLPack policy is
`mx.from_dlpack(producer, copy=True)` for immutable canonical inputs. Alias and
lifetime checks do not enforce read-only access. `copy=False` is confined to
controlled exchange experiments or an explicitly mutable, exclusive allocation.
The real geometry pipeline takes a separately accounted label snapshot before
MLX feature computation.

[Frozen aviation data](docs/s0/application-workloads.md) supplies real pandas,
graph and geometry pipelines alongside synthetic stress fixtures. Source hashes,
licenses, selection rules, independent oracles, expected outputs and declared
fixture budgets are checked in. Runs use local data and perform no downloads.

The admission reference model tests reservations, alias accounting, rollback,
overflow and contention, plus a controlled physical shared allocation. It does
not intercept consumer allocations. Fresh-process profiling separately records
RSS high-water/samples and Arrow/MLX counters under
[declared observation budgets](bench/workloads/s0-profile-policy.json):

```sh
python3 -B -m bench.s0.profile --suite all --size medium --processes 3 \
  --output bench/results/s0-profile-m4-medium.json
```

RSS limits detect and terminate observed overruns; they are not GPU allocation
admission. Overlapping counters must not be summed, and unknown graph/foreign
memory remains an explicit gap.

## Closure evidence

The validated local outputs are the
[smoke](bench/results/s0-closure-m4-smoke.json),
[medium](bench/results/s0-closure-m4-medium.json) and
[large](bench/results/s0-closure-m4-large.json) reports, with separate
[medium](bench/results/s0-profile-m4-medium.json) and
[large](bench/results/s0-profile-m4-large.json) fresh-process profiles.
The [closure record](bench/results/s0-closure.json) records verified
evidence hashes and gate statuses. The [M1 Ultra evidence](bench/results/m1-ultra/validation-receipt.json)
also passes, with matching source and output checksums. macOS 15 runtime and
low-memory release qualification remain open.

No S0 benchmark establishes an accelerated-backend speedup. Reports disclose
input generation, conversion, materialization, cache/reuse, copy and memory
accounting boundaries. The S1 measurements above cover experimental resident
routes and explicit pandas examples; they do not establish general production
acceleration. The S0 probes remain separate from the new S1 core.
The complete primitive inventory, adapters and cross-allocator admission
remain S1/S2 work.
