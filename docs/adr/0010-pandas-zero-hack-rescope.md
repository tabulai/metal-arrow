# ADR 0010 — Zero-hack pandas integration across pandas 2.x and 3.x

Status: accepted, 2026-11-09. Supersedes [ADR 0008](0008-pandas-p2-relational-pilot.md)
(`0008-pandas-p2-relational-pilot.md` is retained unmodified as historical record).
Preserves the buffer-ownership and own-export re-import rules of
[ADR 0002](0002-arrow-snapshot-ownership.md) and
[ADR 0007](0007-own-export-reimport.md).

## Context

The staged relational pilot in [ADR 0008](0008-pandas-p2-relational-pilot.md)
intercepted ordinary pandas `DataFrame[mask]`, `DataFrame.merge` and
`SeriesGroupBy.sum` calls by monkeypatching private pandas internals:

- `pandas.core.frame.DataFrame._getitem_bool_array`
- `pandas.core.reshape.merge._MergeOperation._get_join_indexers`
- `pandas.core.groupby.generic.SeriesGroupBy.sum` (inspecting `Grouping._cache`)
- `pandas.core.internals.managers.BaseBlockManager.take`

While these private hooks allowed measuring implicit interception on pinned
pandas 3.0.5 / 3.1.1 builds behind `MA_PANDAS_R4_PILOT=1`, they carried severe
architectural drawbacks:

1. **Fragile version coupling**: Private manager, merge and groupby methods
   change signatures, attribute layouts and copy-on-write invariants across
   pandas minor and major releases, preventing clean support across pandas 2.2+
   and pandas 3.x.
2. **Materialization overhead between steps**: Intercepting individual pandas
   calls still forced pandas `DataFrame` / `Index` / `BlockManager` construction
   at every step instead of keeping intermediate tables resident in Metal shared
   memory.
3. **Narrow operator coverage**: Only narrow special cases (aligned int64 frames,
   single-key unique left merges, single-column int64 sums) could safely bypass
   pandas' internal manager and index machinery, whereas `ABI v1` already
   provides general multi-column projection, expression filtering, joins,
   grouped aggregations, sorting and top-k over resident `metal_arrow.Table`s.

## Decision

1. **Retire all private relational and `BlockManager` monkeypatches**:
   - Remove monkeypatches on `BaseBlockManager.take`,
     `DataFrame._getitem_bool_array`, `_MergeOperation._get_join_indexers`,
     `SeriesGroupBy.sum` and `Grouping._cache`.
   - Retire `MA_PANDAS_R4_PILOT`, `frame_filter`, `left_join`, `group_sum`
     drop-in switches and `status()["relational_hooks"]`.

2. **Scope `metal_arrow.pandas.enable()` to signature-verified extension hooks across pandas 2.2+ and 3.x**:
   - `enable()` installs wrappers only on the four `ArrowExtensionArray` and
     sorting entry points after verifying expected parameter signatures via
     `inspect.signature`:
     - `ArrowExtensionArray.take`
     - `ArrowExtensionArray.__getitem__` (1D Boolean mask)
     - `ArrowExtensionArray.argsort`
     - `pandas.core.sorting.lexsort_indexer` (and its binding on `pandas.core.frame` when present)
   - `status()["operations"]` reports subsets of `{"argsort", "filter", "lexsort", "take"}`.
   - Unsupported dtypes, options, sizes or mismatched signatures delegate cleanly
     to pandas without altering behavior.

3. **Provide explicit zero-copy resident relational pipelines via `ma.from_pandas` and public `df.ma` / `s.ma` accessors**:
   - Register `df.ma` and `s.ma` through the public
     `pandas.api.extensions.register_dataframe_accessor` and
     `register_series_accessor` APIs.
   - `ma.from_pandas(df, preserve_index=False | True | None)` and `df.ma` /
     `s.ma` import pandas `DataFrame` and `Series` inputs into resident
     `ma.Table` and `ma.Column` handles, extracting `ArrowExtensionArray._pa_array`
     directly to preserve multi-chunk layout and hit `_residency` /
     `ExportRegistry` zero-copy.
   - Chained `.filter(...)`, `.with_columns(...)`, `.project(...)`, `.join(...)`,
     `.groupby(...).agg(...)`, `.sort_by(...)` and `.top_k(...)` execute
     entirely on resident `ma.Table` handles without materializing intermediate
     pandas frames.
   - `.to_pandas(arrow_dtypes=True)` exports `pd.ArrowDtype` columns via
     `_residency.export` so subsequent `ma.from_pandas(...)` and
     `metal_arrow.pandas.enable()` calls reuse native Metal storage zero-copy.

## Consequences

- **Multi-version compatibility**: Both `ma.from_pandas` / `df.ma` / `s.ma` and
  `metal_arrow.pandas.enable()` work identically across pandas 2.2+ (including
  2.3.x) and pandas 3.x without private `BlockManager`, merge or groupby
  coupled code.
- **Zero intermediate pandas overhead**: Multi-step relational pipelines stay
  resident in Metal/CPU memory end-to-end and support the full `ABI v1`
  relational surface across `"gpu"`, `"cpu"` and `"auto"` execution routes.
- **Historical reproducibility preserved**: `0008-pandas-p2-relational-pilot.md`
  and its archived benchmark records remain intact for auditability.
