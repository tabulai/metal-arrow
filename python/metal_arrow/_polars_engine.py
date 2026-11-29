"""Opt-in execution of the fused star query through Polars' lazy Engine API."""

from dataclasses import replace
import os
from threading import local

import polars as pl

from . import _ffi
from ._context import NativeError
from ._polars_join_validation import install_groups, install_join_inputs, left_keys_are_unique
from ._polars_star_plan import UnsupportedPlan, match_star

# A join declared 1:1 or 1:m rejects the two equal left keys of the witness.
_UNIQUE_LEFT_KEYS_REQUIRED = ("join keys did not fulfill 1:1 validation",
                              "join keys did not fulfill 1:m validation")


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

        plan = groups = scan_error = None
        reason = "Polars executed the query"

        def route(traverser, duration_since_start):
            nonlocal plan, groups, reason, scan_error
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
                # The join validation check below can end in a Polars error on
                # purpose: 1:1 and 1:m reject the witness rows, and for endings
                # that Polars finishes, the projection above the join fails.
                # The IR hides validate=, so no ending can skip the check.
                reason = "POLARS_PANIC_ON_ERR=1 would turn the join validation check into a panic"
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
            # This collection now only validates the join, on witness rows. When
            # Polars has more to do above the aggregation, it must stop at the
            # join: those operations may run user code or reject a witness row.
            install_join_inputs(traverser, plan, validation_only=True, stop_after_join=plan.finish == "polars")
            reason = "fused star aggregation over Parquet" if from_parquet else "fused star aggregation"

        try:
            stock = super().collect(lf, optimizations=optimizations, post_opt_callback=route)
        except pl.exceptions.ColumnNotFoundError:
            # The join accepted the witness and its region column is missing.
            if groups is None or plan.finish != "polars":
                raise
        except pl.exceptions.ComputeError as error:
            if scan_error is not None:
                raise scan_error from None
            # Polars 1.44.2 hides JoinValidation in its Python IR. The original
            # join sees two equal left keys in the witness. If it requires a
            # unique left side, check the real filtered keys before accepting.
            if groups is None or not str(error).startswith(_UNIQUE_LEFT_KEYS_REQUIRED):
                raise
            if not left_keys_are_unique(plan):
                raise
        else:
            if groups is None:
                self._reports.last = {"backend": "polars", "reason": reason}
                return stock

        if plan.finish == "polars":
            # Plan the same query again and let Polars run it from the groups up.
            # Polars converts the query to a plan once more, so plan-time
            # callbacks such as pipe_with_schema run again; the steps after the
            # aggregation come from this second plan.
            installed = False

            def resume(traverser, _duration_since_start):
                nonlocal installed
                try:
                    again = match_star(traverser)
                except UnsupportedPlan:
                    return
                if again.signature == plan.signature:
                    install_groups(traverser, again, groups)
                    installed = True

            result = super().collect(lf, optimizations=optimizations, post_opt_callback=resume)
            if not installed:
                # A plan-time callback returned another query. Polars ran that one in full.
                self._reports.last = {"backend": "polars", "reason": "the second planning pass found another query"}
                return result
            reason += "; Polars executed the steps after it"
        elif plan.finish == "sort":
            result = groups.sort(plan.region, nulls_last=True)
        else:
            result = groups
        self._reports.last = {"backend": "metal", "reason": reason}
        return result
