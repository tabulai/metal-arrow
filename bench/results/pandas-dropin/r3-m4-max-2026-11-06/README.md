# Unchanged pandas filter, left join and grouped sum on M4 Max

The benchmark starts with two ordinary pandas frames. It filters on a positive
amount, left-merges a shuffled customer dimension, and returns a Series of
regional totals in first-observed order. Every arm executes the same three
pandas calls in the [frozen P2 fixture](../../../pandas_dropin/p2_fixture.py).

## Results at 16M rows

With Arrow int64 inputs the complete R3 pipeline was **3.00× faster than stock
on first use** and **5.39× faster after one warmup**. The paired pointwise 95%
intervals were 2.95–3.04× and 5.33–5.52×, respectively. Each number comes
from 20 matched blocks. Times below are end-to-end milliseconds.

| Pipeline | First use median | First use p95 | Repeated median | Repeated p95 |
|---|---:|---:|---:|---:|
| Stock pandas | 619.28 | 630.07 | 583.62 | 606.09 |
| Pinned adapter | 654.42 | 669.09 | 535.35 | 548.60 |
| **R3, all routes** | **206.42** | **219.73** | **108.29** | **111.32** |
| R3 without frame filter | 208.39 | 215.15 | 112.52 | 119.57 |
| R3 without left join | 627.75 | 639.09 | 516.42 | 536.34 |
| R3 without grouped sum | 225.15 | 229.28 | 121.60 | 126.09 |

The unique-key lookup accounts for most of the gain. Removing that route
added 408 ms to the repeated median. Removing the grouped sum added 13 ms.
The frame route saved 4 ms on repeated use. Its first-use improvement was
small enough that the paired 95% interval for the disabled/enabled ratio
included parity (0.990–1.024×). Individual ablations measure the cost within
the full pipeline and can interact through later gathers and allocations.

The ratios use arm medians and a paired percentile bootstrap with 100,000
whole-block resamples, seed 20261106. A conservative 12-comparison
Bonferroni bound gives 2.91–3.06× fresh and 5.31–5.59× repeated versus
stock. The upper family size reserves both possible 3.0.5 incumbent contrasts
on the second host. The report includes the separate comparisons against
the pinned adapter and all pointwise ablations. [Raw 240 trials](16M-arrow.json.gz)
· [Latency, confidence bounds, dispatches and peaks](16M-summary.json)

Every timed all-on call issued four GPU dispatches for the frame filter,
three for the join indexer and one for the grouped sum. A legacy payload
take added four, for 12 total. The disabled route issued zero dispatches
in each ablation. After one warmup, each repeated all-on call still
reported seven unregistered imports (369,019,202 copied bytes) and one
verified native handle hit (64,932,160 bytes). Writable input buffers are
snapshotted even when the caller retains the same original frames. Candidate
peak physical footprint through the result was 1,469 MiB and peak native
charged memory was 657 MiB. The respective frozen limits are 16 GiB and
8 GiB. Native allocations are included in the process measurement.

## Smaller and default-dtype controls

| Input | First use stock / R3 (ms) | Repeated stock / R3 (ms) | Timed R3 calls |
|---|---:|---:|---|
| [1M Arrow int64](1M-arrow.json.gz) | 26.06 / 74.46 | 22.63 / 10.61 | All three routed |
| [16M default pandas dtypes](16M-default.json.gz) | 441.84 / 456.29 | 399.13 / 401.66 | All three delegated |

Each control has four paired blocks per regime. At 1M rows, a fresh process
took 48 ms longer with R3, including enablement and first GPU use. The same
workload took 12 ms less after warmup. At 16M with default dtypes, the
adapter added 3.3% to the first-use median and 0.6% to the repeated median.
The raw records contain all single-route ablations, warnings, memory peaks
and intermediate-layout checks. The pilot thresholds still need calibration
for smaller cold inputs.

At 16M Arrow rows, three additional regimes used two blocks each. With the
residency cache cleared, stock / R3 medians were 587.55 / 104.26 ms. After
at least 3.5 seconds idle they were 608.56 / 141.59 ms. With the previous
output kept alive they were 577.82 / 107.24 ms. Each timed call exercised
the expected routes. [All five arms in the three diagnostic regimes](16M-diagnostics.json.gz)

## Measurement

The 16M Arrow case has 16,777,216 fact rows and 2,097,152 unique dimension
keys. The filter keeps 8,116,520 rows. Of these, 7,214,068 match a customer
and 902,452 have a missing region. All 128 group totals and their order,
names and dtypes are checked against an independent NumPy lookup. A separate
replay compares every selected and merged row and its index against the same
oracle. The runner also compares visible Arrow chunk layouts and warnings to
the stock process. [Frozen inputs, expected sums and budgets](../../../workloads/pandas-p2.json)

Each 16M Arrow fresh or resident block runs stock pandas, the pinned adapter, R3, and R3 with each
new route switched off separately in randomized order. Each arm gets its own
process. The stock process never imports Metal Arrow. The ablations keep all
four pre-existing selection and sort routes enabled, including any native
`take` pandas uses during frame selection or merge assembly. All settings
use ordinary release routing. The pinned adapter is the clean R0 baseline at
`3eb13c4ff2f2a02b1b101ccc595ec685948c988e`. The separate
[R0/R1 report](../r0-r1-2026-11-06/README.md) retains the R1-only timings.

The fresh timer includes adapter import and enablement. The resident timer
starts after one ordinary warmup on the same writable input frames.
Both stop at the materialized Series and include the scalar comparison,
mask conversion, row-index construction, build-key uniqueness check, payload
gathers, grouping and pandas assembly. Process startup, frame creation and
verification are timed separately. The raw files record source, package,
native library and workload hashes. The local stack was Apple M4 Max,
macOS 26.6.2, Python 3.13.3, pandas 3.0.5, PyArrow 20.0.0 and NumPy 2.5.2.

## How each call runs

| pandas 3.0.5 entry point | Native work | Work retained by pandas |
|---|---|---|
| `DataFrame._getitem_bool_array(self, key)` | Gathers all Arrow int64 payloads in one table call using the same positions as the row index. | Evaluates `amount > 0` eagerly, normalizes the aligned Arrow Boolean mask and handles all-selected shallow copies, label realignment, duplicate columns and unsupported indexes. |
| `_MergeOperation._get_join_indexers(self)` | Checks build-key uniqueness on the current values and produces right positions for a one-column, unsorted int64 left merge. | Applies validation, suffixes and missing-value fill, gathers payloads and builds the output index. Duplicate right keys or repeated right nulls take the pandas path. |
| `SeriesGroupBy.sum(self, numeric_only=False, min_count=0, skipna=True, engine=None, engine_kwargs=None)` | Sums int64 values for each observed int64 key, skips missing values and uses pandas-compatible integer wraparound. | Owns group order, result index and cached row codes for retained GroupBy objects. Previously factorized groupings, other options, and unsupported dtypes use the original reduction. |

The adapter validates the dependency versions, hook signature and owning
module, and native symbol before installing each hook. `disable(restore=True)`
restores its original methods, including inherited ones. If a writable alias
changes a bitmap after Arrow caches its null count, pandas interprets the
original input even in strict mode. The [explicit R2 measurements](../r2-speedup-m4-max-2026-11-06/README.md)
cover a separate API and timer.

## Correctness checks

All 50 repository pandas tests passed with the M4 Metal library. On the
same Mac with the CPU-only library, 49 passed and the GPU-only test skipped.
Focused tests exercise native calls, strict-mode bitmap and duplicate-key
fallbacks, nullable and sliced arrays, overflow, label realignment,
copy-on-write, mutation of retained groupings, and installation and restore.

Across six upstream pandas 3.0.5 modules, each of 31,962 test cases had the
same outcome on stock and the candidate. The runs each had 29,506 passes,
1,930 skips and 526 expected failures. The modules were
`pandas.tests.frame.indexing.test_getitem`, `pandas.tests.reshape.merge.test_merge`,
`pandas.tests.groupby.test_reductions`, `pandas.tests.groupby.test_groupby_dropna`,
`pandas.tests.extension.test_arrow` and `pandas.tests.copy_view.test_indexing`.
These upstream inputs exercised the R3 fallbacks. The repository tests
and P2 trial counters cover native dispatch on qualifying inputs.
The [upstream test plugin](../../../../tests/pandas/pandas_suite_plugin.py)
enabled strict routing with a zero threshold for this correctness comparison.

## Reproduction

From the repository root, set `P2_BASELINE` to a clean checkout of the pinned
adapter with its Metal library in `.build/s1`, and `P2_LIBRARY` to the
candidate Metal library. Run with the M4 Max dependency versions above.

```sh
python3 -B -m bench.pandas_dropin.p2 --sizes 16M --variants arrow \
  --arms stock,baseline,candidate,no-frame-filter,no-left-join,no-group-sum \
  --regimes fresh,resident --repeat 20 --baseline-root "$P2_BASELINE" \
  --candidate-library "$P2_LIBRARY" --out 16M-arrow.json
python3 -B -m bench.pandas_dropin.p2_ablation_summary 16M-arrow.json --simultaneous
```

The smaller Arrow and default-dtype controls use four blocks, the same regimes
and the five arms from stock, R3 and the three R3 ablations. The full release
protocol also covers pandas 3.1.1, a second host, and additional fallback,
memory-pressure and latency controls. This run covers the M4 Max with pandas
3.0.5.
