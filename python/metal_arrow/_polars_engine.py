"""Opt-in execution of the fused star query through Polars' lazy Engine API."""

from contextlib import ExitStack
import ctypes as c
from dataclasses import replace
import os
from threading import local

import polars as pl
import pyarrow as pa

from . import _ffi
from ._context import NativeError, get_context
from ._polars_join_validation import install_groups, install_join_inputs, left_keys_are_unique
from ._polars_star_plan import StarExprPlan, UnsupportedPlan, match_star


def _gpu_unfiltered_keys_unique(key_col):
    """Return True if unfiltered non-null Int64 keys in [0, N) are proven unique via 1 GPU dispatch."""
    n = len(key_col)
    if n <= 1 or n >= (1 << 32):
        return n <= 1
    if key_col.dtype != pl.Int64:
        return False
    context = get_context()
    if not context.metal:
        return False
    min_k = key_col.min()
    if min_k is None:
        return True
    max_k = key_col.max()
    if min_k < 0 or max_k >= n:
        return False
    lookup = getattr(context.lib, "ma_table_join_indexers", None)
    if lookup is None:
        return False
    from . import relational
    with context.borrow() as ctx_h, ExitStack() as resources:
        empty_probe = relational._acquire(context, resources, pa.chunked_array([], type=pa.int64()))
        build_h = relational._acquire_by_buffer(context, resources, pa.chunked_array(key_col))
        l_tbl = context.table_create([empty_probe], 0)
        resources.callback(context.release, "table", l_tbl)
        r_tbl = context.table_create([build_h], n)
        resources.callback(context.release, "table", r_tbl)
        key_idx = c.c_int64(0)
        opts = _ffi.JoinOptions(
            struct_size=c.sizeof(_ffi.JoinOptions),
            abi_version=_ffi.ARROW_ABI_VERSION,
            kind=_ffi.JOIN_LEFT,
            null_keys=_ffi.NULL_KEYS_NEVER,
            uniqueness=_ffi.JOIN_BUILD_UNIQUE,
            flags=0,
            max_output_rows=0,
        )
        out = _ffi.JoinIndexersResult()
        try:
            context.check(lookup(ctx_h, l_tbl, r_tbl, c.byref(key_idx), c.byref(key_idx), 1,
                                 c.byref(opts), _ffi.GPU, c.byref(out)))
        except NativeError as error:
            if error.status in (_ffi.ENOTSUP, _ffi.EOOM, _ffi.EBACKEND, _ffi.ETIMEOUT):
                return False
            raise
        if out.left_indices:
            context.release("column", out.left_indices)
        if out.right_indices:
            context.release("column", out.right_indices)
        return True


def _plan_filtered_keys(frame, plan, *, fact_filtered):
    if isinstance(plan, StarExprPlan):
        if fact_filtered or plan.pred_polars_expr is None:
            return frame.get_column(plan.on)
        return frame.filter(plan.pred_polars_expr).get_column(plan.on)
    keys = frame.get_column(plan.on)
    if not fact_filtered:
        keys = keys.filter(frame.get_column(plan.amount) > plan.threshold)
    return keys


def _fast_left_keys_are_unique(plan, *, fact_filtered):
    """Fast left-key uniqueness check avoiding full 16M Polars hash tables when possible."""
    height = plan.fact.height
    sample_size = 4096
    if height <= sample_size:
        if isinstance(plan, StarExprPlan):
            keys = _plan_filtered_keys(plan.fact, plan, fact_filtered=fact_filtered).drop_nulls()
            return keys.n_unique() == len(keys)
        return left_keys_are_unique(plan, fact_filtered=fact_filtered)
    head = plan.fact.head(sample_size)
    head_keys = _plan_filtered_keys(head, plan, fact_filtered=fact_filtered).drop_nulls()
    if head_keys.n_unique() != len(head_keys):
        return False

    key_col = plan.fact.get_column(plan.on)
    if key_col.null_count() == height:
        return True
    # If unfiltered non-null keys are unique, every filtered subset is also unique.
    if key_col.flags.get("SORTED_ASC") or key_col.flags.get("SORTED_DESC"):
        nn = key_col.drop_nulls()
        if len(nn) <= 1 or not (nn.slice(1) == nn.slice(0, len(nn) - 1)).any():
            return True
    if _gpu_unfiltered_keys_unique(key_col):
        return True
    if isinstance(plan, StarExprPlan):
        keys = _plan_filtered_keys(plan.fact, plan, fact_filtered=fact_filtered).drop_nulls()
        return keys.n_unique() == len(keys)
    return left_keys_are_unique(plan, fact_filtered=fact_filtered)


def _sort_groups_ascending_nulls_last(groups, region):
    """Sort star aggregation output by region ascending, nulls last, skipping already-sorted frames."""
    n = groups.height
    if n <= 1:
        return groups
    col = groups.get_column(region)
    if col.flags.get("SORTED_ASC"):
        nc = col.null_count()
        if nc == 0 or (nc == 1 and col[-1] is None):
            return groups
    return groups.sort(region, nulls_last=True)


def _cast_star_expr_column(series, agg_op, target_dtype):
    """Cast native ma_table_star_expr_aggregate output column to exact Polars dtype."""
    if series.dtype == target_dtype:
        return series
    if agg_op == _ffi.AGG_SUM:
        if target_dtype == pl.Int32:
            # Exact modulo-2^32 wrap matching Polars Int32 sum.
            return (series.reinterpret(signed=False) & 0xFFFFFFFF).cast(pl.UInt32).reinterpret(signed=True)
        if target_dtype == pl.UInt32:
            return (series & 0xFFFFFFFF).cast(pl.UInt32)
    return series.cast(target_dtype)


def _execute_star_expr_plan(plan: StarExprPlan) -> pl.DataFrame:
    """Run a generalized StarExprPlan via ma_table_star_expr_aggregate on GPU."""
    context = get_context()
    if not context.metal:
        raise NativeError(_ffi.ENOTSUP, "Metal storage context is required for generalized star aggregation")
    fn = getattr(context.lib, "ma_table_star_expr_aggregate", None)
    if fn is None:
        raise NativeError(_ffi.ENOTSUP, "ma_table_star_expr_aggregate is unavailable in native core")

    from . import relational
    with context.borrow() as ctx_h, ExitStack() as resources:
        fact_handles = [
            relational._acquire_by_buffer(context, resources, pa.chunked_array(plan.fact.get_column(name)))
            for name in plan.fact_cols
        ]
        dim_handles = [
            relational._acquire_by_buffer(context, resources, pa.chunked_array(plan.dimension.get_column(name)))
            for name in plan.dim_cols
        ]
        fact_tbl = context.table_create(fact_handles, plan.fact.height)
        resources.callback(context.release, "table", fact_tbl)
        dim_tbl = context.table_create(dim_handles, plan.dimension.height)
        resources.callback(context.release, "table", dim_tbl)

        fk_idx = plan.fact_cols.index(plan.on)
        dk_idx = plan.dim_cols.index(plan.dim_on)
        dr_idx = plan.dim_cols.index(plan.region)

        num_nodes = len(plan.nodes)
        if num_nodes > 0:
            node_arr = (_ffi.ExprNode * num_nodes)()
            for i, (op, lhs, rhs, sbits) in enumerate(plan.nodes):
                node_arr[i] = _ffi.ExprNode(
                    struct_size=c.sizeof(_ffi.ExprNode),
                    abi_version=_ffi.ARROW_ABI_VERSION,
                    op=op, flags=0, lhs=lhs, rhs=rhs, scalar_bits=sbits,
                )
            node_ptr = node_arr
        else:
            node_ptr = None

        num_aggs = len(plan.aggs)
        agg_arr = (_ffi.AggSpec * num_aggs)()
        name_bytes = [alias.encode("utf-8") for _, _, alias, _ in plan.aggs]
        name_arr = (c.c_char_p * num_aggs)(*name_bytes)
        for i, (aop, nidx, _, _) in enumerate(plan.aggs):
            agg_arr[i] = _ffi.AggSpec(
                struct_size=c.sizeof(_ffi.AggSpec),
                abi_version=_ffi.ARROW_ABI_VERSION,
                op=aop, flags=0, column=nidx, aux_column=-1,
            )

        jopts = _ffi.JoinOptions(
            struct_size=c.sizeof(_ffi.JoinOptions),
            abi_version=_ffi.ARROW_ABI_VERSION,
            kind=_ffi.JOIN_LEFT if plan.how == "left" else _ffi.JOIN_INNER,
            null_keys=_ffi.NULL_KEYS_NEVER,
            uniqueness=_ffi.JOIN_BUILD_UNIQUE,
            flags=0, max_output_rows=0,
        )
        eopts = _ffi.ProjectOptions(
            struct_size=c.sizeof(_ffi.ProjectOptions),
            abi_version=_ffi.ARROW_ABI_VERSION,
            overflow_mode=_ffi.OVERFLOW_WRAP,
            flags=0,
        )
        aopts = _ffi.GroupAggregateOptions(
            struct_size=c.sizeof(_ffi.GroupAggregateOptions),
            abi_version=_ffi.ARROW_ABI_VERSION,
            order=_ffi.FACTORIZE_SORTED if plan.finish == "sort" else _ffi.FACTORIZE_FIRST,
            overflow_mode=_ffi.OVERFLOW_WRAP,
            float_equivalence=_ffi.EQUIVALENCE_NUMERIC,
            flags=0, max_cardinality=0,
        )
        out_tbl = c.c_void_p()
        context.check(fn(
            ctx_h, fact_tbl, dim_tbl,
            fk_idx, dk_idx, dr_idx, plan.region_output_name.encode("utf-8"),
            node_ptr, num_nodes, plan.predicate_node,
            agg_arr, name_arr, num_aggs,
            c.byref(jopts), c.byref(eopts), c.byref(aopts),
            _ffi.GPU, c.byref(out_tbl),
        ))
        resources.callback(context.release, "table", out_tbl.value)

        stream = _ffi.ArrowArrayStream()
        context.check(context.lib.ma_table_export_stream(out_tbl.value, c.byref(stream)))
        pa_table = pa.RecordBatchReader._import_from_c(c.addressof(stream)).read_all()

    df = pl.from_arrow(pa_table)
    cols = [df.get_column(plan.region_output_name)]
    for aop, _, alias, target_dt in plan.aggs:
        cols.append(_cast_star_expr_column(df.get_column(alias), aop, target_dt).alias(alias))
    return pl.DataFrame(cols)


class MetalEngine(getattr(pl, "InMemoryEngine", object)):
    """Collect ordinary lazy queries with selective Metal execution on Polars 1.44.2.

    Pass an instance to `lf.collect(engine=engine)` or set it once with
    `pl.Config.set_engine_affinity(engine)`. Qualified filter/join/grouped
    aggregation plans are accelerated on GPU. Polars executes operations that
    follow the aggregation.
    """

    # Rust's "auto" preserves stock execution for unclaimed plans, sinks,
    # async and batch APIs. Eager operations already bypass engine affinity.
    _name = "auto"

    def __init__(self):
        if pl.__version__ != "1.44.2":
            raise ImportError(f"MetalEngine requires Polars 1.44.2 (installed {pl.__version__})")
        super().__init__()
        self._reports = local()

    @property
    def last_execution(self):
        """Backend and reason for the last synchronous collect on this thread."""
        return getattr(self._reports, "last", None)

    def collect(self, lf, *, optimizations, background=False, post_opt_callback=None):
        from polars._utils.monitoring import monitoring_enabled_globally

        if background:
            return super().collect(lf, optimizations=optimizations, background=background,
                                   post_opt_callback=post_opt_callback)

        self._reports.last = None
        pyopt = optimizations._pyoptflags
        if (post_opt_callback is not None or pyopt.eager or monitoring_enabled_globally()
                or not pyopt.predicate_pushdown or not pyopt.projection_pushdown):
            # Keep external plan hooks, per-operator monitoring, and unoptimized
            # stock plans (e.g. QueryOptFlags.none()) on Polars.
            frame = super().collect(lf, optimizations=optimizations, post_opt_callback=post_opt_callback)
            self._reports.last = {"backend": "polars", "reason": "Polars execution or observation requested"}
            return frame

        witness_result = scan_error = optimistic_plan = None
        backend, reason = "polars", "Polars executed the query"

        def route(traverser, duration_since_start):
            nonlocal witness_result, scan_error, optimistic_plan, backend, reason
            if duration_since_start is not None:
                # Polars passes a duration only when it times every node for a
                # profile. Leave that run alone: the readers installed below
                # never report timings, and a profile should show what ran.
                reason = "Polars is profiling the query"
                return
            try:
                plan = match_star(traverser, lf)
            except UnsupportedPlan as error:
                reason = str(error)
                return
            if os.environ.get("POLARS_PANIC_ON_ERR") == "1":
                reason = "POLARS_PANIC_ON_ERR=1 requests stock error handling"
                return

            is_expr_plan = isinstance(plan, StarExprPlan)
            from_parquet = (not is_expr_plan) and isinstance(plan.fact, pl.LazyFrame)
            if from_parquet:
                try:
                    fact, dimension = pl.collect_all([plan.fact, plan.dimension], engine="in-memory",
                                                     optimizations=optimizations)
                except (OSError, pl.exceptions.PolarsError) as error:
                    scan_error = error
                    raise
                plan = replace(plan, fact=fact, dimension=dimension)

            unique_left = None
            if plan.finish == "polars":
                unique_left = _fast_left_keys_are_unique(plan, fact_filtered=from_parquet)
                if not unique_left:
                    reason = "repeated fact keys require the original Polars join for this ending"
                    return

            if is_expr_plan:
                try:
                    groups = _execute_star_expr_plan(plan)
                except (NativeError, OSError) as error:
                    if isinstance(error, NativeError) and error.status not in (
                            _ffi.ENOTSUP, _ffi.EOOM, _ffi.EOVERFLOW, _ffi.EBACKEND, _ffi.ETIMEOUT):
                        raise
                    reason = str(error)
                    return
                if plan.group_slice is not None:
                    groups = groups.slice(*plan.group_slice)
                reason = "fused star expression aggregation"
                already_sorted = (plan.finish == "sort")
                region_col_name = plan.region_output_name
            else:
                from .polars import fused_star_agg
                try:
                    fused = fused_star_agg(plan.fact, plan.dimension, on=plan.on,
                                           amount=plan.amount, region=plan.region, threshold=plan.threshold)
                except (NativeError, OSError) as error:
                    if isinstance(error, NativeError) and error.status not in (
                            _ffi.ENOTSUP, _ffi.EOOM, _ffi.EOVERFLOW, _ffi.EBACKEND, _ffi.ETIMEOUT):
                        raise
                    reason = str(error)
                    if from_parquet:
                        install_join_inputs(traverser, plan, validation_only=False)
                    return

                columns = [fused.get_column(plan.region)]
                for source, alias in plan.aggregate_outputs:
                    columns.append(fused.get_column(source).alias(alias))
                groups = pl.DataFrame(columns)
                if plan.group_slice is not None:
                    groups = groups.slice(*plan.group_slice)
                reason = "fused star aggregation over Parquet" if from_parquet else "fused star aggregation"
                already_sorted = False
                region_col_name = plan.region

            backend = "metal"
            if unique_left:
                install_groups(traverser, plan, groups)
                if plan.finish == "polars":
                    reason += "; Polars executed the steps after it"
            else:
                install_join_inputs(traverser, plan, validation_only=True)
                if plan.finish == "sort" and not already_sorted:
                    witness_result = _sort_groups_ascending_nulls_last(groups, region_col_name)
                else:
                    witness_result = groups
                if unique_left is None:
                    optimistic_plan = (plan, from_parquet)

        try:
            result = super().collect(lf, optimizations=optimizations, post_opt_callback=route)
        except (pl.exceptions.ComputeError, pl.exceptions.PanicException) as error:
            if scan_error is not None and isinstance(error, pl.exceptions.ComputeError):
                raise scan_error from None
            if (optimistic_plan is not None and witness_result is not None
                    and "join keys did not fulfill" in str(error)
                    and _fast_left_keys_are_unique(optimistic_plan[0], fact_filtered=optimistic_plan[1])):
                self._reports.last = {"backend": backend, "reason": reason}
                return witness_result
            raise
        self._reports.last = {"backend": backend, "reason": reason}
        return result if witness_result is None else witness_result
