"""Opt-in execution of the fused star query through Polars' lazy Engine API."""

from threading import local

import polars as pl

from . import _ffi
from ._context import NativeError
from ._polars_join_validation import install_join_witness, left_keys_are_unique
from ._polars_star_plan import UnsupportedPlan, match_star


class MetalEngine(getattr(pl, "InMemoryEngine", object)):
    """Collect ordinary lazy queries with selective Metal execution on Polars 1.44.2.

    Pass an instance to `lf.collect(engine=engine)` or set it once with
    `pl.Config.set_engine_affinity(engine)`. Only a qualified in-memory
    filter/left join/grouped aggregation/sort is accelerated.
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

        plan = result = None
        reason = "Polars executed the query"

        def route(traverser, _duration):
            nonlocal plan, result, reason
            try:
                plan = match_star(traverser)
            except UnsupportedPlan as error:
                reason = str(error)
                return

            from .polars import fused_star_agg
            try:
                groups = fused_star_agg(plan.fact, plan.dimension, on=plan.on,
                                        amount=plan.amount, region=plan.region, threshold=plan.threshold)
            except (NativeError, OSError) as error:
                # Inputs are read-only and no plan nodes have been modified.
                # Stock Polars still owns the full query, including validation.
                if isinstance(error, NativeError) and error.status not in (
                        _ffi.ENOTSUP, _ffi.EOOM, _ffi.EOVERFLOW, _ffi.EBACKEND, _ffi.ETIMEOUT):
                    raise
                reason = str(error)
                return

            columns = [groups.get_column(plan.region)]
            for source, alias in plan.aggregate_outputs:
                columns.append(groups.get_column(source).alias(alias))
            result = pl.DataFrame(columns).sort(plan.region, nulls_last=True)
            install_join_witness(traverser, plan)

        try:
            stock = super().collect(lf, optimizations=optimizations, post_opt_callback=route)
        except pl.exceptions.ComputeError as error:
            # Polars 1.44.2 hides JoinValidation in its Python IR. The original
            # join sees two equal left keys in the witness. If it requires a
            # unique left side, check the real filtered keys before accepting.
            if result is None or str(error) not in (
                    "join keys did not fulfill 1:1 validation",
                    "join keys did not fulfill 1:m validation"):
                raise
            if not left_keys_are_unique(plan):
                raise

        if result is not None:
            self._reports.last = {"backend": "metal", "reason": "fused star aggregation"}
            return result
        self._reports.last = {"backend": "polars", "reason": reason}
        return stock
