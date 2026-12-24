# Mutation testing

Every new route ships with tests that compare it with an independent reference,
and a mutation pass checks that those tests can actually fail. A mutant is one
exact text edit to a source file, chosen to be a plausible bug: an off-by-one
bound, a dropped check, an inverted null rule, a lost carry. The runner builds
each mutant in a private copy of the tree and runs the tests listed with it; a
mutant that no test notices is either a test gap or an equivalent mutant, and an
equivalent mutant needs a written argument. The plan's verification section
requires a mutation pass for every stage (at least 25 mutants per kernel family
and 10 per CPU stage). [`tests/mutation/seed.json`](../../tests/mutation/seed.json)
covers the checks that existed before the relational stages, and
[`tests/mutation/x0.json`](../../tests/mutation/x0.json) covers stage X0's
changes. [`tests/mutation/parquet_footer.json`](../../tests/mutation/parquet_footer.json)
covers the reader of Parquet footers.

## Running

    python3 tests/mutation/run.py --suite tests/mutation/seed.json [--source DIR] [--work DIR]
        [--only ID ...] [--keep] [--jobs N] [--timeout SECONDS] [--fail-fast]

The runner needs Python 3.11 or later (standard library only), CMake and
Xcode's `metal` toolchain. The Python commands in the suites also need the
package's dependencies: NumPy 2, PyArrow 20 or later and pandas 3.0.x (the
`tests/pandas` commands and the `tests/s1` selection tests import pandas).

1. **Copy.** The source tree (default: the checkout holding the script,
   uncommitted changes included) is mirrored once per run into `WORK/src` with
   `rsync -a --delete`, without `.git`, `.build/`, `.claude/` (agent worktrees),
   `bench/results/`, `__pycache__/`, `.pytest_cache/` and `.ipynb_checkpoints/`.
   `WORK` defaults to `SOURCE/.build/mutation/<suite name>`. The source tree is
   never modified. A work directory holds a `.mutation-work` marker; the runner
   refuses a non-empty directory without one, and refuses one inside the copied
   tree, because it replaces `src/`, `build/` and `logs/` on every run.
2. **Build.** One Metal build is configured from scratch in `WORK/build`
   (`RelWithDebInfo`, `MA_ENABLE_METAL=ON`). metal-cpp comes from
   `MA_METAL_CPP_DIR`, else `SOURCE/third_party/metal-cpp`, else
   `../metal-graph/third_party/metal-cpp` beside the source, else the same path
   beside the main checkout when the source is a git worktree.
3. **Baseline.** Every test and Python command the selected mutants list runs
   against the unmutated copy. Any failure stops the run (exit status 2): a test
   that already fails cannot judge a mutant. The compiled artifacts (`*.o`,
   `*.air`, `*.metallib`) are then hashed.
4. **Mutants**, one at a time: the edit is applied, the copy is rebuilt, the
   listed tests run, the file is restored and rebuilt, and the artifacts must hash
   exactly as in the baseline before the next mutant starts.

`--only` runs a subset (the baseline then covers only its tests). `--jobs`
(default 8, or the core count if lower) is the parallelism of `cmake --build`
and `ctest`. `--timeout`
bounds each ctest test and each Python command (default: the suite's
`timeout`, else 120 s); a timeout kills the mutant. `--fail-fast` stops a
mutant's tests at the first failure. `--keep` keeps `WORK/src` and `WORK/build`
after the run; otherwise only the reports and logs remain. Ctrl-C restores the
mutated file before the runner exits (status 130); a lock file keeps two runs
out of one work directory.

Progress is one line per mutant. The reports are `WORK/mutation-report.md`
(the seed results below come from one) and `WORK/mutation-report.json` (per mutant: status,
reason, build/test/restore seconds, failing tests, resolved test names, plus the
suite hash, source commit and dirtiness, host and settings). `WORK/logs/<id>.log`
holds the mutant's diff, build output, the artifacts it changed, test output and
the restore build; `logs/<id>.junit.xml` is ctest's JUnit file.

| Exit status | Meaning |
|---|---|
| 0 | every selected mutant was killed, or survived with an `equivalent` argument |
| 1 | a mutant survived without an argument, or one is `INVALID` or `BUILD_FAILED` |
| 2 | the run could not start or stopped: suite errors, copy, configure or build failures, a failing baseline, or a restore that did not reproduce the baseline build |
| 130 | interrupted |

## Suite format

A suite is a JSON object (a bare list of mutants is also accepted):

```json
{
  "schema": 1,
  "description": "what the suite covers",
  "timeout": 120,
  "mutants": [
    {
      "id": "take-check-upper-bound",
      "file": "src/kernels/take.metal",
      "find": "ulong(index) >= p.source_rows",
      "replace": "ulong(index) > p.source_rows",
      "tests": ["^gpu_primitives$"],
      "python": ["python3 -B -m unittest discover -s tests/s1 -p test_native_gpu.py"],
      "note": "Raw take range check off by one: ...",
      "equivalent": "only for a survivor: why no test can tell it apart"
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `id` | unique; letters, digits, `_`, `.` and `-` (it names the log files) |
| `file` | path relative to the source root. Symlinks in this path must resolve to a file inside the private source copy |
| `find`, `replace` | exact text; `find` must occur exactly once in `file` and differ from `replace` |
| `tests` | ctest name patterns, matched with Python `re.search` against `ctest --show-only` names (the same as `ctest -R` for ordinary patterns). Each must match at least one test; the union runs in one ctest call |
| `python` | optional commands, each a string (split like a shell would, no shell features) or an argument list. They run from `WORK/src` with `MA_LIBRARY` and `MA_S1_LIBRARY` set to the copy's library and `WORK/src/python` first on `PYTHONPATH`; a leading `python` or `python3` becomes the interpreter running the runner. Nonzero exit kills the mutant; failing unittest names are parsed from the output |
| `note` | required: what the edit breaks, in one sentence |
| `equivalent` | optional: the argument that the mutant cannot be told apart from the original |
| `compile_time` | optional: why the edit changes no compiled artifact, naming the listed test that compiles code against it. A `static_assert` emits no code, so without this field such a mutant is `INVALID` |

A mutant needs at least one of `tests` and `python`. Unknown keys are errors,
so a misspelled field cannot silently drop a test.

## Statuses

| Status | When |
|---|---|
| `KILLED` | a listed test failed, crashed or timed out, or a Python command exited nonzero |
| `SURVIVED` | everything passed. With `equivalent`, the run still passes; without it, the run fails |
| `BUILD_FAILED` | the mutant does not compile. It counts as invalid, not killed: a compile error proves nothing about the tests |
| `INVALID` | `file` is missing; `find` occurs zero or several times; a test pattern matches nothing or is not a regular expression; or the edit left the compiled artifacts unchanged and the mutant has no `compile_time` reason |

## Rules

- **Exactly one match.** `find` must occur exactly once (overlapping matches
  count), so the edit is unambiguous and stale suites fail loudly. Code that
  moves to another file makes its mutants `INVALID` until `file` is updated.
- **Every mutant must reach compiled code.** For kernel mutants (`.metal`
  files and headers under `src/kernels/`) the metallib must change; for any
  other C, C++ or header file at least one object file must change. A comment
  edit, code under a disabled preprocessor branch, or a file the Metal build does
  not compile (`src/runtime/metal_disabled.cpp`) is reported `INVALID` instead
  of surviving. Python and CMake files have no artifact check.
- **Clean rebuilds for kernel mutants.** Before building a kernel mutant, and
  again before rebuilding the restored file, the runner deletes every generated
  file under `build/kernels/` (the `.air` files, the metallib and its embedded C
  array), so the embedded metallib is always compiled from the current sources
  rather than trusted to timestamps. Host mutants rebuild incrementally; the
  runner waits until at least 1.05 s after the previous build before writing a
  file, because GNU Make 3.81 compares whole-second timestamps.
- **Restores are verified.** Object files, `.air` files and the metallib build
  deterministically (checked on this toolchain), so after each restore their
  hashes must equal the baseline's, or the run stops. The dylib is not compared:
  it does not relink byte-identically (its debug map records object file
  timestamps).
- **Equivalent mutants need a written argument**, in the suite's `equivalent`
  field and in the table below: why no input can distinguish the mutant from the
  original (for example, OR and XOR into a seen bitmap detect a repeat on the
  second visit alike, when only the repeat flag is read). A mutant marked
  equivalent that is killed prints a warning: its argument is wrong. A survivor
  without an argument is a test gap, fixed by adding a test, never by deleting
  the mutant.
- **Choosing mutants.** Prefer edits a careful author could make: bounds and
  first-failure precedence, Kleene truth-table rows, null rules, count-versus-fill
  mismatches, tile-boundary off-by-ones, carry propagation and removed checks.
  List the tests that run the mutated route: forced-GPU edits need the `--metal`,
  shared-storage or GPU tests (the plain `construction` test runs with CPU
  storage, where forced GPU is refused), and CPU edits need a test with an
  independent reference or a CPU/GPU differential test.

## Seed suite results

`tests/mutation/seed.json`: 13 mutants as first written, 7 in kernels
(including the `ma_msl.h` header), 4 in GPU host routes and 2 in CPU
references. Run on 2026-11-04 on an M4 Max (macOS 26.6.2, Apple metal
32023.883) from main (`abbea92`) plus the runner's own files: configure 0.6 s,
build 5.8 s, baseline 3.1 s, then 2.6-4.7 s per mutant plus 1.1-2.4 s for each
restore; 77 s in all. Every mutant was killed, and none is argued equivalent.
X0 added three mutants for the gaps below; on the X0 tree all 16 are killed
(95 s).

| Mutant | File | Edit | Status | Seconds | Killed by |
|---|---|---|---|---:|---|
| `take-check-upper-bound` | `src/kernels/take.metal` | take range check `>=` to `>` | KILLED | 2.6 | `gpu_primitives`; `test_native_gpu` (take test) |
| `column-take-outside-bound` | `src/kernels/columns.metal` | column take OUTSIDE check `>=` to `>` | KILLED | 3.4 | `gpu_columns` |
| `column-filter-null-rule` | `src/kernels/columns.metal` | filter null rule `emit_nulls != 0` to `== 0` | KILLED | 3.2 | `gpu_columns` |
| `scan-tile-overflow-flag` | `src/kernels/scan.metal` | tile overflow flag needs two carries | KILLED | 3.1 | `gpu_primitives` |
| `msl-add-carry` | `src/kernels/ma_msl.h` | `MAWide` carry test `<` to `<=` | KILLED | 2.9 | `gpu_primitives` |
| `invert-repeat-flag` | `src/kernels/permute.metal` | repeat flag bit replaced by 0 | KILLED | 4.2 | `gpu_primitives` |
| `segment-min-count-rule` | `src/kernels/construction.metal` | segment null rule `valid < min_count` to `<=` | KILLED | 3.1 | `construction_shared_storage` |
| `dictionary-identity-check` | `src/runtime/gpu_columns.cpp` | dictionary identity test negated | KILLED | 3.4 | `gpu_columns` |
| `take-first-failure-null` | `src/runtime/gpu_columns.cpp` | first-failure minimum drops the null row | KILLED | 3.7 | `gpu_columns` |
| `sort-key-bits-flag` | `src/runtime/gpu_primitives.cpp` | sort_pairs tests the RANGE bit, not KEY_BITS | KILLED | 3.8 | `gpu_primitives` |
| `invert-precedence-recheck` | `src/runtime/gpu_primitives.cpp` | precedence recheck covers every row | KILLED | 3.8 | `gpu_primitives` |
| `cpu-segment-sum-check` | `src/cpu/construction.cpp` | 64-bit sum check keyed to 4-byte values | KILLED | 3.2 | `construction`, `construction_shared_storage` |
| `cpu-filter-emit-tail` | `src/column/selection_internal.hpp` | EMIT_NULL mask loses `& all` on partial windows | KILLED | 4.7 | `arrow_selection`, `gpu_columns`; 6 `test_native_selection` tests |
| `cpu-symmetrize-limit` | `src/cpu/construction.cpp` | symmetrize limit `entries > max_entries` to `>=` | KILLED | 3.1 | `construction`, `construction_shared_storage` |
| `gpu-symmetrize-limit` | `src/runtime/gpu_construction.cpp` | the same edit in the GPU route | KILLED | 2.9 | `construction_shared_storage` |
| `gather-check-bound` | `src/kernels/construction.metal` | `ma_gather_check` bound `>=` to `>` | KILLED | 3.1 | `construction_shared_storage` |

X0's CPU seam moved `selection_windows` from `selection.cpp` into
`src/column/selection_internal.hpp`, so `cpu-filter-emit-tail` now edits that
header. `retain_dictionary`, which `dictionary-identity-check` edits, kept its
definition in `gpu_columns.cpp`. The last three rows are the gaps below; their
times are from the X0 run.

### Gaps found while probing (closed in X0)

Three exact-limit edits survive the C++ ctest suite and are killed only by
`tests/s1/test_native_construction.py`, which ctest does not run (scratch-suite
probes, same host and commit):

| Edit | ctest (`construction*`) | Python |
|---|---|---|
| `src/cpu/construction.cpp`: `entries > max_entries` to `>=` | survives | killed by `test_symmetrize_limits_and_rejections` |
| `src/runtime/gpu_construction.cpp`: `entries > max_entries` to `>=` | survives | killed by `test_symmetrize_limits_and_rejections` |
| `src/kernels/construction.metal`: `ma_gather_check` bound `>=` to `>` | survives | killed by `test_gather_rejections` |

`tests/native/construction_test.cpp` never calls symmetrize with
`max_entries` equal to the entry count (it uses `UINT64_MAX` and the count minus
one) and never gathers with an index equal to the source length, so none of its
ctest runs (`construction`, `construction_shared_storage`,
`construction_validated`) can see these bounds. The same
probes over the column-inversion bound and the tile-sum carry in
`ma_scan_u64_partials` were killed by `gpu_columns` and `gpu_primitives`.

X0 added both cases to `construction_test.cpp`, compared on both routes: a
symmetrize whose `max_entries` equals the entry count, and a gather whose index
equals the source length, at the first and last row and with 4- and 8-byte
indices. The three edits joined the seed as `cpu-symmetrize-limit`,
`gpu-symmetrize-limit` and `gather-check-bound`, and ctest now kills all three.

## X0 suite results

`tests/mutation/x0.json`: 24 mutants over X0's changes. They cover:

- the correctness fixes: the filter's zero total, the inversion null sum and
  seen bitmap, and the drop-in's signed-zero fallback;
- the `Batch` guards: run-time limits, the compile-time `static_assert`s
  (`compile_time` mutants, killed by the `batch_params_*` tests that build
  misuses) and the declared resource usage;
- the telemetry and the storage fill counter;
- the kernel inventory's own checks, through its fixture;
- the shared radix helpers.

The final results are below the account of the first run.

The first run left two unargued survivors, and each exposed a test gap:

- **`x0-guard-limit-constant`** (`max_bound_buffers` 30 to 31). The guard test
  sized its dispatches from the runtime's own constant, so it moved with the
  edit. `batch_guard_test.cpp` now checks the runtime's constants against
  Metal's limits (30 buffers after the parameters, 4 KiB of parameters) and
  sizes its dispatches from those literals. `batch_guards` and
  `batch_guards_validated` both fail on that check; no run encodes a 31st
  binding.
- **`x0-radix-histogram-check`** (the key-bits check removed from
  `radix_order`). No construction test passed sort positions a key above
  `key_bits`. `construction_test.cpp` now does, at the first, middle and last
  row of 1, 4,097 and 70,001 keys, and requires `MA_EINVAL` from both routes.

A read-only review of X0 then found guards that no test could fail: the
typed-dispatch `static_assert`s, the inventory's 16 KiB cap and its name rule,
and the declared resource usage. The `batch_params_*` tests and the inventory's
fixture now cover the first three. Their five mutants joined the suite, as
did the usage mutant, argued equivalent below. The final run on the X0 tree killed
22 of the 24 mutants; the other two survive as argued equivalents (136 s, same
host).

## Parquet footer suite results

`tests/mutation/parquet_footer.json`: 24 mutants of `src/parquet/footer.hpp`,
judged by the native test `parquet_footer`, which runs on the CPU only. On
2026-12-23 every mutant was killed, and none is argued equivalent (173 s, M4 Max).

## Equivalent mutants

Each surviving equivalent mutant gets a row here: suite, id, edit and the
argument, matching its `equivalent` field.

| Suite | Mutant | Edit | Argument |
|---|---|---|---|
| `x0.json` | `x0-guard-use-dedupe` | `Batch::use` no longer removes repeated resources | `useResources` accepts a resource more than once; the dedupe only shortens the declared list, which no result or counter observes. |
| `x0.json` | `x0-use-write-usage` | `Batch::use` always declares read access | Every X0 caller declares read access, the default; no route yet writes through an address table. Selection v2's output-address tables (F2b) are the first writers and must add the test that kills this mutant. |
