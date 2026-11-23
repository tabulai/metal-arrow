"""Stock Polars expressions shared by the timed runs and stage diagnostics."""

from inspect import signature
from time import perf_counter_ns

import polars as pl

WORKLOADS = ("star", "enriched", "drop_null", "revenue", "orders_revenue")

# 1.3 left joins guarantee left input order. Newer versions expose a switch.
_LEFT_ORDER = {"maintain_order": "left"} if "maintain_order" in signature(pl.DataFrame.join).parameters else {}


def aggregate_star(enriched):
    """The unsorted aggregation, also exercised with nulls in the measure."""
    return enriched.group_by("region_id").agg(
        pl.len().alias("rows"),
        pl.col("amount").count().alias("valid"),
        pl.col("amount").sum().alias("revenue"),
    )


def _query(fact, dim, workload, mark):
    if workload not in WORKLOADS:
        raise ValueError(f"unknown stock workload: {workload}")
    frame = fact
    if workload == "drop_null":
        frame = frame.with_row_index("_source_row")
        mark("source_ordinal")
    frame = frame.filter(pl.col("amount") > 0)
    mark("filter")
    join_options = _LEFT_ORDER if workload == "enriched" else {}
    frame = frame.join(dim, on="customer_id", how="left", **join_options)
    mark("left_join")
    if workload == "enriched":
        return frame

    if workload in ("star", "revenue", "orders_revenue"):
        if workload == "star":
            frame = aggregate_star(frame)
        else:
            aggregates = [pl.col("amount").sum().alias("revenue")]
            if workload == "orders_revenue":
                aggregates.insert(0, pl.len().alias("orders"))
            frame = frame.group_by("region_id").agg(aggregates)
        mark("group")
        frame = frame.sort("region_id", nulls_last=True)
        mark("sort")
    else:
        frame = frame.filter(pl.col("region_id").is_not_null())
        mark("drop_null_region")
        frame = frame.group_by("region_id").agg(
            pl.col("amount").sum().alias("revenue"),
            pl.col("_source_row").min().alias("_first"),
        )
        mark("group")
        frame = frame.sort("_first").drop("_first")
        mark("order_and_project")
    return frame


def _no_timing(_stage):
    pass


def lazy_query(fact, dim, workload):
    """Build one lazy plan with stock optimizer settings."""
    return _query(fact.lazy(), dim.lazy(), workload, _no_timing)


def run_stock(fact, dim, workload, mode):
    """Start from ordinary DataFrames and always deliver a materialized result."""
    if mode == "lazy":
        return lazy_query(fact, dim, workload).collect()
    if mode == "eager":
        return _query(fact, dim, workload, _no_timing)
    raise ValueError(f"unknown stock execution mode: {mode}")


def eager_phases(fact, dim, workload):
    """Replay the eager expression once, returning elapsed milliseconds per step."""
    phases = {}
    previous = perf_counter_ns()

    def mark(stage):
        nonlocal previous
        end = perf_counter_ns()
        phases[stage] = (end - previous) / 1_000_000
        previous = end

    return _query(fact, dim, workload, mark), phases
