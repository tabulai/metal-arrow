# Pandas with explicit Metal Arrow GPU operations

[Current review](../docs/s1/pandas-review-2026-10-23.md) ·
[Measured results](../bench/results/pandas-showcase/README.md)

The current native library can accelerate selection and numeric sorting. These
three examples use its C ABI through a small checkout-only bridge. There is no
installed `metal_arrow` Python package or transparent pandas backend yet.
`DataFrame` methods continue to execute normally; every native example explicitly
requests GPU execution. Unsupported requests raise instead of falling back.

| Example | Pandas reference | Metal work |
|---|---|---|
| `take` | `df.iloc[positions]` with repeated, nonnegative positions | Validate positions and gather all columns, including physical index labels |
| `filter` | `df.loc[(df.amount_cents > 25000) & df.active]` | Compact rows using the nullable mask; pandas constructs the predicate on the CPU |
| `sort` | Stable `sort_values(['group', 'amount_cents'], ascending=[True, False])` | Numeric multi-key sort followed by a GPU table gather |

Inputs contain missing integers and Booleans, ordered categorical text payloads,
timezone-aware timestamps, ties and a nondefault named index. Use `--backend
nullable` for ordinary pandas extension dtypes, or `--backend arrow` to deliberately
convert the applicable columns to pandas Arrow dtypes. This dtype conversion is
fixture setup, not an automatic backend change.

## Run

Requirements: Apple Silicon with Metal, CMake/C++20 and the headers described in
the [root README](../README.md), plus NumPy, pandas and PyArrow. Tested versions
are NumPy 2.5.2, pandas 3.0.5 and PyArrow 20.0.0. From the repository root:

```sh
cmake -S . -B .build/s1 -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMA_ENABLE_METAL=ON
cmake --build .build/s1 -j 6

# Small correctness/dispatch demonstration; expect overhead to dominate.
python3 -B -m examples.pandas_gpu --rows 1024 --repeat 3

# Each example can also run separately with --case take|filter|sort.
python3 -B -m examples.pandas_gpu --rows 1000000 --repeat 5 --backend arrow \
  --output .build/pandas-gpu-arrow.json

python3 -B -m unittest discover -s tests/s1 -p test_pandas_gpu_examples.py -v
```

`MA_S1_LIBRARY` selects another built library. `--memory-mib` sets the native
context budget (default 2048 MiB); pandas/PyArrow allocations need additional
headroom. A CPU-only build cannot run the demonstration. Its tests still verify
GPU refusal and skip the cases requiring a physical GPU.

## Read the measurements

Every case checks the complete returned DataFrame against pandas before timing.
Native CPU and GPU results are both checked. Nonempty GPU work must increase
completed-operation, command-buffer and dispatch counters; CPU work must not
dispatch. Empty operations may legitimately dispatch nothing.

The console and optional JSON distinguish:

- **Resident GPU:** native operation only, after inputs are imported, with a
  warmed context and buffer cache. Selection masks and indices are already
  available. Sorting includes both sorting and gathering, not just indices.
- **Full GPU round trip:** fresh context creation, pandas-to-Arrow conversion,
  native snapshot imports, CPU mask construction where applicable, GPU operation,
  Arrow export, conversion back to pandas, and context close. The process and
  compiled pipelines are already warm; this is not fresh-process cold latency.
- **Pandas:** the equivalent pandas operation on the same input and dtypes,
  including mask construction for filtering.

Two warmups precede measured calls. Outputs are created inside every timer and
destroyed afterward for all routes. The JSON also includes the resident native
CPU baseline, one-time import cost, individual samples, median/p95, counters for
the checked call and the measured warm calls separately, package/hardware
details, and source/library hashes checked again at the end. A ratio below 1 in
`pandas/full GPU` means pandas won. No test asserts a speedup.

These are illustrative single-process workloads with one seed and fixed route
order. Use the samples to choose follow-up experiments; they do not establish
general pandas performance or AUTO routing thresholds.

## Semantics covered and boundaries

The [15 tests](../tests/s1/test_pandas_gpu_examples.py) cover:

- Nullable masks, exact index matching, repeated positions, independent and empty
  chunks, all-false filters and zero-row/zero-chunk results.
- Named and duplicate indices, numeric MultiIndex, nullable/Arrow dtypes,
  categorical categories/order, timestamp timezones, NaN and signed-zero bits.
- Stable ties, mixed sort directions and both null placements.
- Input snapshots, outputs surviving native teardown, CPU and AUTO doing no GPU
  work on these small inputs (AUTO switches to the GPU only above fixed row
  thresholds, see [AUTO routing](../docs/s1/gpu-execution.md#auto-routing)), and
  explicit rejection on CPU storage or unsupported string payloads.

The bridge materializes index labels with `preserve_index=True`: selecting rows
must also select those labels. A metadata-only RangeIndex would describe the
wrong rows after a reorder. It keeps empty pandas templates to preserve category
lists and index metadata when a zero-row Arrow stream has no dictionary batches.
This is an example-level fix, not a change to the native stream contract.

Numeric/temporal keys are the demonstrated sorting scope. Categorical columns
are carried as payload: pandas sorts categories by their declared order, whereas
native Arrow dictionary sorting uses its documented value-ranking rules. Raw
string columns or string indices, lists, GPU string predicates and GPU
factorization remain outside this demonstration. Negative `.iloc` positions
are not normalized by the bridge. Mask alignment must be done in pandas before
import. General `merge`, `groupby`, float64 arithmetic and automatic routing are
not supplied here.

The implementation is in [pandas_gpu.py](pandas_gpu.py); the small ownership and
metadata bridge is in [_native_pandas.py](_native_pandas.py). The latter reuses
the repository benchmark's ABI declarations and is intentionally a checkout
example, not the proposed production Python API.
