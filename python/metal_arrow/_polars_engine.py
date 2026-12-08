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
from ._polars_star_plan import UnsupportedPlan, match_star


def _gpu_unfiltered_keys_unique(key_col):
    """Return True if unfiltered non-null Int64 keys in [0, N) are proven unique via 1 GPU dispatch."""
    n = len(key_col)
    if n <= 1 or n >= (1 << 32):
        return n <= 1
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


def _fast_left_keys_are_unique(plan, *, fact_filtered):
    """Fast left-key uniqueness check avoiding full 16M Polars hash tables when possible."""
    height = plan.fact.height
    sample_size = 4096
    if height <= sample_size:
        return left_keys_are_unique(plan, fact_filtered=fact_filtered)
    head = plan.fact.head(sample_size)
    head_keys = head.get_column(plan.on)
    if not fact_filtered:
        head_keys = head_keys.filter(head.get_column(plan.amount) > plan.threshold)
    head_keys = head_keys.drop_nulls()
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


class MetalEngine(getattr(pl, "InMemoryEngine", object)):
    """Collect ordinary lazy queries with selective Metal execution on Polars 1.44.2.

    Pass an instance to `lf.collect(engine=engine)` or set it once with
    `pl.Config.set_engine_affinity(engine)`. Only a qualified
    filter/left join/grouped aggregation is accelerated. Polars executes
    the operations that follow the aggregation.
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
        if post_opt_callback is not None or optimizations._pyoptflags.eager or monitoring_enabled_globally():
            # Keep external plan hooks and Polars' per-operator monitoring on
            # the actual inputs; the Metal path uses synthetic join inputs.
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

            from_parquet = isinstance(plan.fact, pl.LazyFrame)
            if from_parquet:
                try:
                    fact, dimension = pl.collect_all([plan.fact, plan.dimension], engine="in-memory",
                                                     optimizations=optimizations)
                except (OSError, pl.exceptions.PolarsError) as error:
                    # The Rust plan hook wraps Python exceptions in a ComputeError.
                    # Abort immediately and restore the original scan error outside it.
                    scan_error = error
                    raise
                plan = replace(plan, fact=fact, dimension=dimension)

            # For direct "return" / "sort" endings, skip the expensive full-frame
            # left_keys_are_unique scan up front: install the 2-row ([1, 1], [1])
            # validation witness and only verify left uniqueness if Polars actually
            # rejects the witness (i.e. validate="1:1" or "1:m").
            unique_left = None
            if plan.finish == "polars":
                unique_left = _fast_left_keys_are_unique(plan, fact_filtered=from_parquet)
                if not unique_left:
                    # The visitor hides validate=. Only the original join can
                    # decide whether these duplicates are allowed, and running it
                    # on witness rows would give the later operators false inputs.
                    reason = "repeated fact keys require the original Polars join for this ending"
                    return

            from .polars import fused_star_agg
            try:
                fused = fused_star_agg(plan.fact, plan.dimension, on=plan.on,
                                       amount=plan.amount, region=plan.region, threshold=plan.threshold)
            except (NativeError, OSError) as error:
                # Inputs are read-only and no plan nodes have been modified.
                # Stock Polars still owns the full query, including validation.
                if isinstance(error, NativeError) and error.status not in (
                        _ffi.ENOTSUP, _ffi.EOOM, _ffi.EOVERFLOW, _ffi.EBACKEND, _ffi.ETIMEOUT):
                    raise
                reason = str(error)
                if from_parquet:
                    # Continue the original Polars join on the exact snapshots
                    # already read, including duplicate matches and validation.
                    install_join_inputs(traverser, plan, validation_only=False)
                return

            columns = [fused.get_column(plan.region)]
            for source, alias in plan.aggregate_outputs:
                columns.append(fused.get_column(source).alias(alias))
            groups = pl.DataFrame(columns)
            if plan.group_slice is not None:
                # Polars does not define which groups a limit without a sort keeps.
                groups = groups.slice(*plan.group_slice)
            reason = "fused star aggregation over Parquet" if from_parquet else "fused star aggregation"
            backend = "metal"
            if unique_left:
                # The fused operation checked uniqueness on the right. With
                # both sides unique, all four join validation modes accept.
                install_groups(traverser, plan, groups)
                if plan.finish == "polars":
                    reason += "; Polars executed the steps after it"
            else:
                # Only the aggregation and possibly a simple sort will see
                # the small validation witness ([1, 1] vs [1]). Under m:m / m:1
                # it passes directly in ~0.01 ms; under 1:1 / 1:m the ComputeError
                # handler below verifies whether real filtered left keys are unique.
                install_join_inputs(traverser, plan, validation_only=True)
                witness_result = (_sort_groups_ascending_nulls_last(groups, plan.region)
                                  if plan.finish == "sort" else groups)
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
