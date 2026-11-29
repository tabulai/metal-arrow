# ADR 0011 — Accelerator mode and NumPy-backed sorting for pandas

Status: proposed, 2026-11-23. Amends decision 2 of
[ADR 0010](0010-pandas-zero-hack-rescope.md). Nothing here patches private
relational or `BlockManager` internals; [ADR 0012](0012-accelerator-mode-private-hooks.md)
later allows that for accelerator mode alone.

## Context

The owner's stated goal is that unchanged pandas code runs faster. Two gaps
kept `metal_arrow.pandas.enable()` from serving it.

1. **It reached only `pd.ArrowDtype` columns.** pandas 3.0.5 builds integer,
   float and datetime columns as NumPy-backed arrays by default. On a
   4,000,000-row default frame, none of twelve everyday operations (sorts, a
   Boolean filter, a merge, two group-bys, `value_counts`, `drop_duplicates`,
   `nunique`, `isin`) ran natively.
2. **There was no way to switch it on without editing the program.** A script
   or notebook had to import the module and call `enable()`.

On that frame sorting was the slowest work by a wide margin: 0.25 s to 1.3 s
per `sort_values`, against about 0.1 s for the merge and the larger group-by.
pandas sends every single-key sort of NumPy-backed, masked and datetime-like
values through `pandas.core.sorting.nargsort`, the sibling of the
`lexsort_indexer` function that ADR 0010 kept.

## Decision

1. **Add `pandas.core.sorting.nargsort` as a fifth signature-verified entry
   point**, rebinding the names pandas modules imported from it. The wrapper
   routes one-dimensional NumPy integer, unsigned, `float32`, `float64`,
   Boolean, `datetime64` and `timedelta64` values, with the missing-value mask
   pandas passes for masked and datetime-like arrays. In a plain float array
   NaN is missing, as it is for pandas. Everything else calls the original.
2. **Extend the `lexsort_indexer` wrapper to NumPy-backed keys**, alone or
   mixed with Arrow-backed keys.
3. **Return a stable order for every `kind`.** Rows with equal keys keep their
   original order. pandas promises that only for `mergesort` and `stable`; with
   its default `quicksort` the order of equal keys is unspecified and already
   differs between NumPy builds. A stable order satisfies every `kind`, and it
   is exactly pandas' result whenever pandas is stable.
4. **Give the NumPy-backed sorts their own operations and thresholds**,
   `numpy_argsort` and `numpy_lexsort`. pandas' own path is slower there than
   PyArrow's, so the crossover is far lower than for `argsort` and `lexsort`.
   `status()["operations"]` reports subsets of
   `{"argsort", "filter", "lexsort", "take", "numpy_argsort", "numpy_lexsort"}`.
5. **Keep multi-key sorts whose keys all have few distinct values on pandas.**
   pandas orders several keys through per-key categories, which is fast at
   them: with two small-integer keys it beat the native sort below about four
   million rows. Once one key has 100,000 or more distinct values the native
   sort was 4 to 42 times faster. The wrapper samples 1,024 values of each NumPy key
   and routes the sort when one sample is nearly all distinct (1,000 of 1,024,
   about 20,000 distinct values in the key). A zero row threshold bypasses the
   rule, so conformance runs still route every supported sort.
6. **Add accelerator mode as the way in**, with no change to what is patched:
   - `metal_arrow.pandas.install()` and `uninstall()` (when this record was
     written, the same calls as `enable()` and `disable(restore=True)`. Since
     [ADR 0012](0012-accelerator-mode-private-hooks.md), `install()` also
     adds the private hooks, which `enable()` neither installs nor removes);
   - `%load_ext metal_arrow.pandas` in IPython and Jupyter;
   - `python -m metal_arrow.pandas [--report] script.py`, `-m module` or
     `-c code`;
   - `report()`, `--report` and `%metal_arrow.pandas.report`: how many sort,
     take and filter calls ran on metal-arrow, how many pandas ran and why, and
     the time spent in each.

## Consequences

- **Sorts on default frames are faster.** On the M4 Max at 16,777,216 rows and
  five columns, with these entry points alone, `sort_values` went from 1.98 s
  to 0.59 s with one integer key and from 9.15 s to 0.62 s with two keys.
  `Series.argsort` went from 1.46 s to 33 ms.
- **The gather after a sort is then most of the time.** Of the 0.59 s above,
  the native sort is 39 ms. The rest is pandas reordering the five columns.
  Making that faster means routing the gather on NumPy-backed blocks, which
  ADR 0010 does not allow.
- **Merges, group-bys and filters on default frames still run on pandas.**
  Routing them without code changes needs hooks of the kind ADR 0010 retired.
  The owner decided that question in ADR 0012.
- **Tie order can differ from stock pandas under an unstable `kind`.** Code
  that depended on which of several equal-key rows came first under
  `quicksort` sees the original order instead.
- **Thresholds on the M4 Max** are 131,072 rows for `numpy_argsort` and 65,536
  for `numpy_lexsort`. They were measured with the main thread busy for 200 ms
  before every timed call, so that the GPU had gone idle while pandas' own
  path was warm. Each is the larger of two runs. Other chips use the defaults
  until measured. Since 2026-11-28 those defaults are conservative: for each
  operation the highest threshold any measured chip needed (ADR 0012,
  amendment).
- **Verification.** `tests/pandas/test_accelerator.py` covers the sorts, the
  three ways in and the report. 11,800 randomized sorts over mixed dtypes
  matched stock pandas, 9,353 of them on the native route. pandas' own test suite was
  not run: it needs `hypothesis`, which no Python environment on the
  development machine has.
