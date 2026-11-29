"""Opt-in execution of the fused star query through Polars' lazy Engine API."""

from dataclasses import replace
import os
from threading import local

import polars as pl

from . import _ffi
from ._context import NativeError
from ._polars_join_validation import install_groups, install_join_inputs, left_keys_are_unique
from ._polars_star_plan import UnsupportedPlan, match_star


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

        witness_result = scan_error = None
        backend, reason = "polars", "Polars executed the query"

        def route(traverser, duration_since_start):
            nonlocal witness_result, scan_error, backend, reason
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

            unique_left = left_keys_are_unique(plan, fact_filtered=from_parquet)
            if not unique_left and plan.finish == "polars":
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
                # the small validation witness, which has the actual cardinality.
                # Its validation fails only if it would fail on the real keys.
                install_join_inputs(traverser, plan, validation_only=True)
                witness_result = groups.sort(plan.region, nulls_last=True) if plan.finish == "sort" else groups

        try:
            result = super().collect(lf, optimizations=optimizations, post_opt_callback=route)
        except pl.exceptions.ComputeError as error:
            if scan_error is not None:
                raise scan_error from None
            raise
        self._reports.last = {"backend": backend, "reason": reason}
        return result if witness_result is None else witness_result
