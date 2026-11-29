# ADR 0023: ABI v1 replaced the specialized relational entry points

Status: accepted. Recorded on 2026-11-28 for a change made on 2026-11-09 in
f578b4e ("Complete Phases 1-7 relational ABI, Metal/CPU engines, and ecosystem
bridges"). The last commit with the removed entry points is 5035ed0.

## Context

Before f578b4e, each H2O and pandas-pilot workload had its own exported C
function: grouped sums for one or two category codes, a top-two selector, a
fused max-minus-min, Q6 and Q9 helpers in `ma_runtime.h`, and unique-key join
lookups and gathers. Phase 1 of f578b4e folded them into eight orthogonal table
operators ("ABI v1"): `ma_table_project`, `ma_table_filter_expr`,
`ma_table_count_expr`, `ma_table_top_k`, `ma_table_group_aggregate`,
`ma_table_join`, `ma_table_join_indexers` and `ma_table_join_writable`.

The commit removed 16 exported functions, 2 structs and 5 limit macros. It kept
`MA_ARROW_ABI_VERSION` at `1u` and the package version at `0.1.0.dev0`, and it
deleted the `ma_group_sum_options` pins from `tests/native/abi_layout.c`. No
ADR recorded the removals, although
[ABI conventions](../s1/abi-conventions.md) says existing entry points keep
their behaviour. The C ABI is experimental, so this records the change rather
than reverting it.

## Decision

The specialized entry points stay removed. Callers use the ABI v1 operators,
or the Python wrappers that lower onto them. The Python wrappers kept their
names and behaviour. A differential run of 25 README-documented calls on the CPU
and GPU routes, 5035ed0 against c5c8274, found two differences: `group_corr_squared`
now returns a nullable key field, and one CPU error message changed
("categorical code outside declared domain" became "group key code outside
declared domain").

### Removed functions

| Removed function | Header at 5035ed0 | ABI v1 replacement | Python call |
|---|---|---|---|
| `ma_chunked_group_sum_i64` | `ma_arrow.h` | `ma_table_group_aggregate` with `MA_AGG_SUM` | `ma.group_sum` (int64 key), `ma.group_aggregate` |
| `ma_chunked_group_sum_codes_i32` | `ma_arrow.h` | `ma_table_group_aggregate` with `MA_AGG_SUM` | `ma.group_sum(frame, "id1", "v1")` |
| `ma_chunked_group_sum_codes2_i32` | `ma_arrow.h` | `ma_table_group_aggregate` with two keys | `ma.group_sum(frame, ["id1", "id2"], "v1")` |
| `ma_chunked_group_top2_positions_f64` | `ma_arrow.h` | `ma_table_top_k`, `k = 2`, one group key | `ma.group_top_two` |
| `ma_chunked_group_max_minus_min_i32` | `ma_arrow.h` | `ma_table_group_aggregate` (`MA_AGG_MAX`, `MA_AGG_MIN`), then `ma_table_project` | `ma.group_max_minus_min` |
| `ma_group_reduce_i32x2_f64` | `ma_runtime.h` | `ma_table_group_aggregate` | `ma.group_aggregate` |
| `ma_group_layout_codes2` | `ma_runtime.h` | `ma_table_group_aggregate` (grouping is internal) | `ma.group_aggregate` |
| `ma_cpu_segment_median_stddev` | `ma_runtime.h` | `ma_table_group_aggregate` with `MA_AGG_MEDIAN`, `MA_AGG_STD_SAMP` | `ma.group_aggregate(..., "median" / "std")` |
| `ma_group_corr_squared_i32` | `ma_runtime.h` | `ma_table_group_aggregate` with `MA_AGG_REGR_R2` | `ma.group_corr_squared` |
| `ma_cpu_segment_corr_squared_i32` | `ma_runtime.h` | `ma_table_group_aggregate` with `MA_AGG_REGR_R2` | `ma.group_corr_squared` |
| `ma_chunked_left_lookup_i64` | `ma_arrow.h` | `ma_table_join_indexers` | `ma.left_join_unique`, `ma.join` |
| `ma_chunked_left_lookup_i32` | `ma_arrow.h` | `ma_table_join_indexers` | `ma.join_unique`, `ma.join` |
| `ma_chunked_left_gather_i64` | `ma_arrow.h` | `ma_table_join` | `ma.left_join_unique` |
| `ma_chunked_inner_gather_i32` | `ma_arrow.h` | `ma_table_join` | `ma.join_unique`, `ma.join` |
| `ma_chunked_inner_gather_i32_writable` | `ma_arrow.h` | `ma_table_join_writable` | `ma.join_unique(..., output="pandas")` |
| `ma_chunked_count_where_many` | `ma_arrow.h` | none: `ma_chunked_count_where` and `ma_table_count_expr` count one predicate per call | none (`PreparedCountWhere.count_where_many` was removed) |

Whether to restore a fused multi-predicate count is a separate, open decision.
This ADR only records that f578b4e removed it.

### Removed structs

| Removed struct | Header at 5035ed0 | Replacement |
|---|---|---|
| `ma_group_sum_options` (32 bytes: `struct_size`, `abi_version`, `overflow_mode`, `flags`, `reserved[2]`) | `ma_arrow.h` | `ma_group_aggregate_options` (`overflow_mode` among its fields) |
| `ma_group_reduce_slot` (`first`, `count`, `sum_a`, `sum_b`, `sum_v`) | `ma_runtime.h` | none: `ma_table_group_aggregate` returns an Arrow table |

### Removed macros

| Removed macro | Value | Replacement |
|---|---:|---|
| `MA_GROUP_CODES2_MAX_PAIRS` | 65,536 | none: the two-key dense path is an internal choice of `ma_table_group_aggregate` |
| `MA_GROUP_CODE_MAX_GROUPS` | 256 | none: internal to `ma_table_group_aggregate` |
| `MA_GROUP_TOP2_MAX_GROUPS` | 1,048,576 | `max_cardinality` in `ma_top_k_options`; `ma.group_top_two` still accepts `cardinality` up to 1,048,576 |
| `MA_GROUP_MAX_MINUS_MIN_MAX_GROUPS` | 1,048,576 | `max_cardinality` in `ma_group_aggregate_options` |
| `MA_COUNT_WHERE_MAX_PREDICATES` | 1,024 | none (see `ma_chunked_count_where_many`) |

The kernels behind the removed functions mostly survive as internal routes of
the ABI v1 operators. On 2^20-row H2O inputs, Q1, Q2, Q6, Q8 and Q9 issue the
same GPU dispatches and command buffers as before. Q7 went from 6 dispatches in
2 command buffers to 7 in 3.

## Consequences

- Binaries and ctypes callers linked against the removed symbols fail to load
  or to resolve them. `MA_ARROW_ABI_VERSION` does not tell them apart, because it
  stayed at `1u`.
- Benchmark harnesses that bound the removed symbols cannot measure current
  code. `bench/h2o_suite_pandas.py` now runs all ten H2O group-by queries on the
  public wrappers, as do `bench/h2o_q6_pandas.py`, `bench/h2o_q9_pandas.py`,
  `bench/h2o_q2_pandas.py` and `bench/h2o_group_sum_replay.py`. Harnesses that
  compared the removed entry points with each other or with pinned
  pre-f578b4e libraries exit with a message naming the removed symbol
  (`require_symbols` in `bench/h2o_group_sum_replay.py`). Replay those from
  5035ed0 or earlier. The H2O join harnesses have not been ported yet.
- The README H2O tables were measured before f578b4e and are labelled as such
  until someone re-measures them with the canonical fixtures.
- Future removals of exported entry points should get an ADR and, once the ABI
  is no longer experimental, a version bump.

f578b4e also changed `MA_EXECUTION_AUTO` from "always the CPU" to fixed row
thresholds. [AUTO routing](../s1/gpu-execution.md#auto-routing) describes that
policy, and [ADR 0003](0003-synchronous-gpu-routes.md) notes the change.
