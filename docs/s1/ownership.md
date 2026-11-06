# File ownership across the parallel lanes

The relational-operations plan runs its stages in parallel lanes. This map says
which lane owns each hot shared file and function, where each family's new code
goes, and what every merge must pass. It applies from stage X0 on. The plan's
risk list names the hot files: `src/runtime/gpu_columns.cpp`,
`src/column/selection.cpp`, `src/kernels/ma_kernels.h`,
`include/ma/detail/gpu.hpp` and `python/metal_arrow/pandas/_patch.py`. Its
mitigation is the X0 seams first, this map, family modules and the full parity
matrix on every merge.

Line references are to commit abbea92. X0 moves code out of `gpu_columns.cpp`
and `selection.cpp`, so function names are the stable reference.

## Lanes

The roadmap assigns every stage to one of six lanes. Four to five engineers
staff them (owner decision 2; the default is four lanes). Shared and reads run
first; aggregations then run in parallel with strings and filtering; joins come
last, although S-J0 and S-J1 may start early. AR1 runs in the filter lane.

| Lane | Stages | ADRs | New files it owns |
|---|---|---|---|
| shared | X0-X5, COND-X | 0009-0012, 0021 | `src/runtime/gpu_internal.hpp`, `src/runtime/device_info.cpp`, `src/kernels/{util,probe,selftest}.metal`, `src/kernels/apple9/atomics64.metal`, `src/column/selection_internal.hpp`, `include/ma_policy.h`, `include/ma/detail/options.hpp`, `python/metal_arrow/primitives.py`, `tests/native/{route_harness.hpp,device_test.cpp}`, `tests/mutation/run.py`, `tests/pandas/strict_compare.py`, `bench/s1/{_harness,baselines,relational_fixtures,device_probe,runtime_overhead}.py`, `bench/workloads/{pandas-p2,r1-capabilities}.json`, `third_party/metal-cpp/`, `docs/s1/{kernel-conventions,abi-conventions,ownership,device-capabilities,evidence}.md` |
| reads | RW0-RW6 | 0013, 0019, 0020 | `src/column/{import_validate,slice}.cpp`, `src/runtime/{host_registry,adoption}.cpp`, `src/io/file_map.cpp`, `include/ma_io.h`, `python/metal_arrow/io.py`, `python/metal_arrow/pandas/_io.py`, `tests/native/{import_reference.hpp,import_parity_test.cpp,adoption_test.cpp,slice_test.cpp}`, `bench/s1/{ingest,io_readers}.py`, `bench/workloads/io-r1.json`, `docs/s1/ingest.md` |
| filter | F0-F4, AR1, COND-F | 0015, 0018 | `src/column/{predicate,strings,arith}.cpp`, `src/runtime/gpu_predicate.cpp`, `src/kernels/{predicate,select}.metal`, `python/metal_arrow/predicates.py`, `python/metal_arrow/pandas/_predicates.py`, `tests/native/predicate_test.cpp`, `tests/pandas/test_dropin_predicates.py`, `bench/s1/gpu_predicates.py`, `bench/workloads/pandas-filter-f1.json`, `docs/s1/predicates.md` |
| agg | S-A0-S-A9 | 0016 | `src/column/group.cpp`, `src/runtime/{gpu_keys.hpp,gpu_keys.cpp,gpu_grouping.cpp,gpu_reduce.cpp}`, `src/kernels/grouping.metal`, `python/metal_arrow/aggregate.py`, `python/metal_arrow/pandas/_groupby.py`, `tests/native/{segment_ops_test,group_test}.cpp`, `tests/pandas/test_dropin_groupby.py`, `bench/s1/{gpu_aggregate,segments,factorize}.py`, `bench/workloads/pandas-agg-a1.json`, `docs/s1/{aggregations,pandas-groupby-compat}.md` |
| join | S-J0-S-J6, COND-J | 0008 (accepted in X1), 0017 | `src/column/join.cpp`, `src/runtime/gpu_join.cpp`, `src/kernels/join.metal`, `python/metal_arrow/join.py`, `python/metal_arrow/pandas/_merge.py`, `tests/native/join_test.cpp`, `tests/s1/test_pandas_merge_semantics.py`, `bench/s1/gpu_join.py`, `bench/workloads/pandas-merge-m1.json`, `docs/s1/joins.md` |
| strings | STR1, STR2 | 0014 | none named yet. STR1 and STR2 extend existing routes (below); their design rounds name any new files. |

`src/column/strings.cpp` belongs to the filter lane because it holds the CPU
reference for the string predicates (F0). The strings lane covers Binary-layout
GPU movement and string sort keys.

## Hot shared files

The shared lane owns each of these files: its layout, its section order and
everything not assigned below. A lane may change only the functions or sections
assigned to it. A change to anything another lane owns needs that lane's review.

| File | Who changes what |
|---|---|
| `src/runtime/gpu_columns.cpp` | X0 declares the chunk tables (lines 21-122), the `Out`/`Segment` planner (126-312) and `encode()` (548-618) in `src/runtime/gpu_internal.hpp` and takes their definitions out of the anonymous namespaces; the shared lane owns the header and those definitions. `gpu::take` (336-435) and `gpu::combine` (505-536): shared for X2's combine change, then strings for Binary layouts (STR1). `gpu::filter` (437-503): filter, for F2a's options on today's route and F2b's rewrite into `select.metal`; strings adds Binary to selection v2 after F2b. `gpu::sort_indices` (621-649): shared for X2's sort composition, then strings, whose STR2 lifts the `Kind::Bytes` refusal (623-625). `selectable()` (75-85, in the seam after X0): strings, when STR1 admits Binary. `gpu::invert_permutation` (653-723): shared. No new route goes into this file. |
| `src/kernels/ma_kernels.h` | Geometry, error flags, first-failure kinds, `MAChunk` and `MASortEncodeParams` (X4): shared. `MASegmentParams`, whose `op` gains new codes in S-A2 and whose `reserved` becomes flags and a sum mode in S-A4: agg. `MAFilterParams`: filter. New parameter structs: the family that adds them, in its own section at the end of the header with its binding table, plus a line in the `static_assert` of `src/runtime/metal_compute.cpp`. The first-failure kinds are one list for every route; the shared lane adds a kind on request. |
| `include/ma/detail/gpu.hpp` | Existing raw-primitive and column-route declarations: shared. `Filtered` and the filter output modes: filter (F2a). Each family appends a section for its own routes. Every declaration lands with its stub in `src/runtime/metal_disabled.cpp`. |
| `src/column/selection.cpp` | X0 moves `Chunks`, `Space` (with the types they need) and the `selection_windows` template into `src/column/selection_internal.hpp`, and declares `filter_selection`, `validate_selection`, `filter_chunked` and `gather` there, defined unchanged in this file outside the anonymous namespace. After that, the filter paths (selection windows, DROP and EMIT_NULL, the new SINGLE and ALIGNED_NONEMPTY chunking and the positions output): filter. The variable-width gather and offset rebuild (636-676, 881-908), if STR1 must change them: strings. `take_rows` (1210-1218) is read-only for agg and join. |
| `python/metal_arrow/pandas/_patch.py` | `_gate`, `_run`, `_fallback`, `_export`, `install`, `uninstall` and the X5 patch registry: shared. `_lexsort_indexer` and `_sortable`: shared for X0's signed-zero fallback, then agg, whose S-A9 admits string keys. `_take`, `_index_column` and `_memo_scope`: reads, whose RW1 memoizes the index range and passes -1 slots as nulls, then filter, whose F3 adds the memo for the one-call frame filter. `_getitem`: filter (F3 imports masks through `packbits` and emits ALIGNED_NONEMPTY output). `_movable`: shared until a stage admits a new layout, then that stage. After X5, new patches live in family modules and only register here. |
| `include/ma_arrow.h` | Existing declarations: shared. New entry points go in one section per family: predicates and filter options (filter, F0 and F2a), arithmetic (filter, AR1), group reduction, reductions and `ma_grouping` (agg, S-A1), `ma_table_join` and `ma_table_join_take` (join, S-J1 and S-J3), slices, import info and the `MA_ARROW_IMPORT_ADOPT_HOST` flag (reads, RW2 and RW3). Shared enumerations go in `include/ma_policy.h` (shared). |
| `include/ma_runtime.h` | Context options, the info structs (X0 counter names, X2 info v2), device info (X3), error info and `ma_cpu_exclusive_scan` (X4): shared. The `ma_segment_reduce_options` version bump, new operations and value types, and the raw segment and code primitives the aggregation stages add (S-A1 to S-A4): agg. Context-level storage info (RW2): reads. |
| `CMakeLists.txt` | Structure, compile flags, vendored metal-cpp, presets, the X0 test helper `ma_add_gpu_test()` and the Apple9-only metallib (X3, with `cmake/EmbedMetallib.cmake`): shared. Each family adds one line per file to `MA_METAL_SOURCES` (lines 39-40), to the Metal `target_sources` list (70-72) and to the `macore` sources (19-22), and registers its tests with `ma_add_gpu_test()`. No lane reorders or rewrites another lane's lines. |
| `src/runtime/metal_disabled.cpp` | Each lane adds the stubs for the `gpu::` routes it declares, in the same change as the declaration. |
| `python/metal_arrow/_ffi.py` | X0 binds the 42 exports that are declared but unbound and adds the ABI coverage test. Each lane adds the signatures and struct mirrors of its exports in the same change as the exports. |

Other files more than one lane touches:

| File | Who changes what |
|---|---|
| `src/runtime/gpu_construction.cpp` | X0 moves `outputs<N>` into `gpu_internal.hpp` and declares the scan helpers and `radix_order` there; `radix_order` now uses the shared radix helpers in `gpu_primitives.cpp`. `gpu::coo_to_csr` and `gpu::symmetrize_coo`: shared (X2). `gpu::segment_reduce`: shared for X2's command-buffer change, agg for new operations, the coalesced partial and the internal entry (S-A2, S-A4). These two lanes' changes to `segment_reduce` land in sequence; whichever merges second rebases on the first. |
| `src/runtime/gpu_primitives.cpp` | shared (X0 splits `sort_positions`). |
| `include/ma/detail/column.hpp` | shared: the cross-module `take_rows`, `empty_array` and `identical_array` declarations (defined in `selection.cpp`). X0 does not change it; the CPU selection seam is `src/column/selection_internal.hpp`. |
| `src/runtime/metal_compute.{hpp,cpp}` | shared (`Batch` guards and telemetry). Families add one `static_assert` line per parameter struct. |
| `src/cpu/construction.cpp` | agg (new segment operations and value types in `ma_cpu_segment_reduce`, S-A1). |
| `src/column/encode.cpp` | agg (S-A1 splits `factorize_rows`; S-A3 adds GPU routes for the existing factorize and dictionary entry points). |
| `src/column/column.cpp` | reads (RW1 rewrites import validation; RW2 adds adoption). |
| `src/runtime/storage.cpp`, `src/runtime/metal_storage.cpp`, `include/ma/detail/storage.hpp` | shared (`Fill::scratch` and scratch size classes, X2); reads (adoption accounting and wired bytes, RW2). |
| `python/metal_arrow/pandas/_routing.py`, `thresholds.json`, `bench/pandas_dropin/sweep.py` | shared (routing v2 and sweep v2, X5). Each pandas stage adds its operations to the sweep and writes its own records. |
| `docs/PROGRESS.md` | each stage adds its own entry at the top. |

## Where new family code goes

| Code | Path | Notes |
|---|---|---|
| kernels | `src/kernels/<family>.metal` | listed in `MA_METAL_SOURCES`; parameters in `ma_kernels.h` ([kernel conventions](kernel-conventions.md)) |
| GPU host routes | `src/runtime/gpu_<family>.cpp` | built only with Metal; composed through `gpu_internal.hpp`; declared in `include/ma/detail/gpu.hpp` with a stub in `metal_disabled.cpp` |
| CPU reference and C entry points | `src/column/<family>.cpp` | the oracle; checks in the order of [ABI conventions](abi-conventions.md#check-order) |
| explicit Python API | `python/metal_arrow/<family>.py` | binds through `_ffi.py` |
| pandas drop-in | `python/metal_arrow/pandas/_<family>.py` | registered through the X5 registry |
| native tests | `tests/native/<family>_test.cpp` | built on `tests/native/route_harness.hpp`; registered with `ma_add_gpu_test()` |
| Python oracle tests | `tests/s1/test_native_<family>.py` | pinned to PyArrow 20, and to pandas 3.0.5 where the consumer differs |
| benchmarks | `bench/s1/<name>.py` | run through `bench/s1/_harness.py` once X1 lands |
| contract | `docs/s1/<family>.md` and the family's ADR | before any kernel (freeze rule) |

## Merge rule

Run the full parity matrix for every merge. Stage closure requires results from
the M4 Max with Xcode 26.4 and the M1 Ultra with Xcode 16.3.
On the M1 running macOS 26.5.1, use Xcode 26.4's C/C++ compiler and matching
runtime for the sanitizer presets. Keep Xcode 16.3 selected for the SDK and
Metal compiler. In a fresh build directory, set `CC` and `CXX` to the newer
toolchain's `clang` and `clang++`, and `SDKROOT` to the output of
`xcrun --sdk macosx --show-sdk-path`. Older sanitizer runtimes can hang during
process startup on macOS 26.4 and later. [Apple's Xcode 26.4 release notes](https://developer.apple.com/documentation/xcode-release-notes/xcode-26_4-release-notes#Address-Sanitizer)

Run these checks on each host.

- ctest in the `metal`, `metal-asan-ubsan`, `metal-tsan`, `cpu-only` and
  `cpu-asan-ubsan` presets (`CMakePresets.json`, added in X0), with every GPU
  test in each variant it registers: plain, `_poisoned`, `_shared_storage`
  (Metal storage) and `_validated` (Metal API and shader validation, with
  `MA_ASSERT_INTERNAL=1`);
- the S1 Python suites against the Metal-enabled and the CPU-only library,
  plainly and on poisoned storage;
- `tests/pandas` and, when a merge touches the pandas layer, pandas' own suites
  through `tests/pandas/pandas_suite_plugin.py`, compared with an unpatched run;
- the sub-view-tail context flag (X1) and the CPU guard-page mode (RW1), once
  they land.

A stage also closes with asserted command-buffer counts and a mutation pass, and
a pandas stage with sweep records for every operation it adds, as the roadmap
requires.
