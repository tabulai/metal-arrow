"""Recover local native Parquet readers from Polars 1.44.2's original logical plan."""

from io import BytesIO
import json
from pathlib import Path

import polars as pl

from ._polars_star_plan import UnsupportedPlan


def _unproject(plan):
    """Skip only selections of unmodified columns that the optimizer traversed."""
    while set(plan) == {"Select"}:
        select = plan["Select"]
        if not all(set(expr) == {"Column"} for expr in select["expr"]):
            raise UnsupportedPlan("expected a plain scan projection")
        plan = select["input"]
    return plan


def _scan(plan, paths):
    scan_plan = _unproject(plan)
    if set(scan_plan) != {"Scan"}:
        raise UnsupportedPlan("expected a native Parquet scan")
    scan = scan_plan["Scan"]
    options = scan["unified_scan_args"]
    cloud = options["cloud_options"] or {}
    if (set(scan["scan_type"]) != {"Parquet"} or set(scan["sources"]) != {"Paths"}
            or cloud.get("credential_provider") is not None
            or any(options[name] is not None for name in
                   ("column_mapping", "default_values", "deletion_files", "row_index", "include_file_paths", "pre_slice"))
            or options["hive_options"]["schema"] is not None
            or any("://" in p["inner"] for p in scan["sources"]["Paths"])
            or any("://" in p or any("=" in piece for piece in Path(p).parts[:-1]) for p in paths)):
        raise UnsupportedPlan("unsupported Parquet source options")

    # Reuse this collection's expanded file list without rediscovering a glob.
    # Only the native Scan leaf is deserialized. All schema, cast, missing/extra
    # column, statistics, and parallel-reader policies travel with that leaf.
    scan["sources"]["Paths"] = [{"inner": path} for path in paths]
    options["glob"] = False
    return pl.LazyFrame.deserialize(json.dumps(scan_plan).encode(), format="json")


def parquet_inputs(lf, left, right, left_columns, right_columns, amount, threshold):
    # The optimized visitor omits some reader policies. Serialize only after
    # the pinned IR has matched two local Parquet leaves and the entire query.
    # Restrict the original join inputs as well. Never deserialize a Python
    # scan, UDF, join, or callback from the surrounding plan.
    if lf is None or lf._ldf._node_name() != "Sort":
        raise UnsupportedPlan("expected a directly sorted Parquet star query")
    try:
        buf = BytesIO()
        lf._ldf.serialize_json(buf)
        group = json.loads(buf.getvalue())["Sort"]["input"]["GroupBy"]
        join = _unproject(group["input"])["Join"]
        fact_input = _unproject(join["input_left"])["Filter"]["input"]
        fact = _scan(fact_input, left.paths)
        dimension = _scan(join["input_right"], right.paths)
    except (KeyError, TypeError, pl.exceptions.PolarsError, NotImplementedError) as error:
        raise UnsupportedPlan("cannot recover the original Parquet readers") from error

    # Keep reading, projection, row-group pruning and errors inside Polars.
    fact = fact.filter(pl.col(amount) > threshold).select(left_columns)
    return fact, dimension.select(right_columns)
