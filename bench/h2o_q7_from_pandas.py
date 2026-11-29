"""Compare H2O Q7 from one prepared categorical pandas frame through eager pandas output.

The completed primary Q7 result pins the input, native library and full Polars
oracle. A cycle contains all six orders of the three engines. DuckDB registers
the frame once and scans it on every query; no physical input table is built.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import platform
from statistics import median

import duckdb
import metal_arrow as ma
from metal_arrow import _residency
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather

from bench.h2o_group_sum_replay import loaded_library, require_symbols
from bench.h2o_input import sha256
from bench.h2o_q2_paired import orders
from bench.h2o_q7_paired import COLS, DIFF, FUSED
from bench.h2o_run import canonical, timed


SQL = f"SELECT id3, CAST(max(v1) AS BIGINT) - min(v2) AS {DIFF} FROM q7_input GROUP BY id3"


def matched_file(path, digest):
    path = path.resolve(strict=True)
    if sha256(path) != digest:
        raise ValueError(f"SHA-256 differs from the primary Q7 run: {path}")
    return path


def queries(frame, con):
    def metal():
        return ma.group_max_minus_min(frame, "id3", "v1", "v2", result_name=DIFF, execution="gpu").to_pandas()

    def arrow():
        table = pa.Table.from_pandas(frame, preserve_index=False)
        groups = table.group_by("id3").aggregate([("v1", "max"), ("v2", "min")])
        diff = pc.subtract(pc.cast(groups["v1_max"], pa.int64()), groups["v2_min"])
        return groups.select(["id3"]).append_column(DIFF, diff).to_pandas()

    def duck():
        return con.execute(SQL).df()

    return {"metal": metal, "pyarrow": arrow, "duckdb": duck}


def sample(arm, call, expected, ctx, snapshot_bytes):
    gc.collect()
    if arm == "metal":
        before = ctx.counters()
        stats = dict(_residency.stats)
    ms, answer = timed(call)
    data = {"ms": ms}
    if arm == "metal":
        counters = {k: v - before[k] for k, v in ctx.counters().items()}
        residency = {k: v - stats[k] for k, v in _residency.stats.items()}
        if counters["gpu_operations"] != 1 or counters["gpu_dispatches"] <= 0:
            raise AssertionError(f"Expected one fused GPU operation: {counters}")
        if residency["imported_bytes"] != snapshot_bytes or residency["unregistered_imports"] != 3:
            raise AssertionError(f"Expected three fresh input snapshots totaling {snapshot_bytes} bytes: {residency}")
        data.update(counters=counters, residency=residency)
    if not isinstance(answer, pd.DataFrame) or list(answer.columns) != ["id3", DIFF]:
        raise AssertionError(f"{arm} did not produce the requested two-column pandas frame")
    actual = pa.Table.from_pandas(answer, preserve_index=False)
    key = actual["id3"].type
    label_type = key.value_type if pa.types.is_dictionary(key) else key
    if not (pa.types.is_string(label_type) or pa.types.is_large_string(label_type)) or actual[DIFF].type != pa.int64():
        raise AssertionError(f"Expected string labels and widened differences from {arm}: {actual.schema}")
    if not canonical(actual, "q7").equals(expected):
        raise AssertionError(f"{arm} pandas result differs from the complete primary Q7 Polars oracle")
    data["validation"] = {"matches": "polars", "rows": len(answer), "key_dtype": str(answer["id3"].dtype),
                          "difference_dtype": str(answer[DIFF].dtype)}
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True, help="Completed Q7 10m.json or 100m.json")
    parser.add_argument("--scratch", type=Path, required=True, help="Existing canonical Polars oracle directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--input", type=Path, help="Alternate path to the exact primary fixture")
    parser.add_argument("--library", type=Path, help="Alternate path to the exact primary candidate library")
    parser.add_argument("--cycles", type=int, default=1, help="Six balanced permutations per cycle")
    parser.add_argument("--seed", type=int, default=20261106)
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    primary = json.loads(args.primary.read_text())
    if ("median_ms" not in primary or len(primary["rounds"]) != 4 * primary["cycles"] or
            primary["harness_sha256"] != sha256(Path(__file__).with_name("h2o_q7_paired.py"))):
        raise ValueError("Expected a completed result from the matching primary Q7 harness")
    source = Path(primary["input"])
    path = matched_file(args.input or source, primary["input_sha256"])
    reference = matched_file(args.scratch / f"{source.stem}-q7-polars.feather", primary["polars_oracle_sha256"])
    direct = primary["setup"]["direct"]
    library = matched_file(args.library or Path(direct["library"]), direct["library_sha256"])
    staging = args.out.with_suffix(".partial")
    protected = {args.primary.resolve(), path, reference, library}
    if staging.resolve() in protected or args.out.resolve() in protected:
        parser.error("Select a new output file separate from the source evidence")
    os.environ["MA_LIBRARY"] = str(library)
    if (primary["pyarrow"] != pa.__version__ or primary["duckdb"] != duckdb.__version__ or
            primary.get("pandas_input", {}).get("pandas", pd.__version__) != pd.__version__):
        raise ValueError("Engine versions differ from the primary Q7 run")
    if primary["pyarrow_threads"] != 20 or primary["duckdb_threads"] != 20:
        raise ValueError("Expected the pinned primary 20-thread settings")
    pa.set_cpu_count(20)
    expected = feather.read_table(reference, memory_map=True)
    load_ms, table = timed(lambda: feather.read_table(path, columns=list(COLS), memory_map=True))
    frame_ms, frame = timed(lambda: table.to_pandas(categories=["id3"]))
    del table
    if (len(frame) != primary["input_rows"] or len(expected) != direct["cardinality"] or
            not isinstance(frame["id3"].dtype, pd.CategoricalDtype) or frame["id3"].cat.codes.dtype != "int32" or
            len(frame["id3"].cat.categories) != len(expected) or any(frame[c].dtype != "int32" for c in ("v1", "v2"))):
        raise ValueError("Unexpected pandas input types, row count or categorical domain")
    ctx_ms, ctx = timed(ma.get_context)
    require_symbols(ctx.lib, [FUSED])
    if not ctx.metal or loaded_library(getattr(ctx.lib, FUSED)) != library:
        raise RuntimeError("Public Q7 must use the pinned Metal GPU library")

    report = {
        "query": "H2O Q7 from pandas frame through pandas output", "primary": str(args.primary.resolve()),
        "primary_sha256": sha256(args.primary), "harness_sha256": sha256(Path(__file__)),
        "input": str(path), "input_rows": len(frame), "input_sha256": primary["input_sha256"],
        "polars_oracle": str(reference), "polars_oracle_sha256": primary["polars_oracle_sha256"],
        "output_rows": len(expected), "library": str(library), "library_sha256": direct["library_sha256"],
        "pandas": pd.__version__, "duckdb": duckdb.__version__, "pyarrow": pa.__version__,
        "python": platform.python_version(), "platform": platform.platform(),
        "input_dtypes": {c: str(t) for c, t in frame.dtypes.items()}, "category_codes_dtype": str(frame.id3.cat.codes.dtype),
        "setup": {"load_feather_ms": load_ms, "pandas_frame_ms": frame_ms, "metal_context_ms": ctx_ms},
        "timing": {"metal": "Public GPU group_max_minus_min including input snapshots and to_pandas()",
                   "pyarrow": "Table.from_pandas, threaded group_by, int64 subtraction and to_pandas()",
                   "duckdb": "Execute GROUP BY against a registered pandas scan and materialize .df()"},
        "pyarrow_threads": pa.cpu_count(), "cycles": args.cycles, "seed": args.seed, "warmups": {}, "rounds": [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        staging.write_text(json.dumps(report, indent=2) + "\n")

    connection_ms, con = timed(lambda: duckdb.connect(":memory:", config={"threads": "20"}))
    try:
        register_ms, _ = timed(lambda: con.register("q7_input", frame))
        threads = con.execute("SELECT current_setting('threads')").fetchone()[0]
        plan = "\n".join(row[1] for row in con.execute("EXPLAIN " + SQL).fetchall())
        if threads != 20 or "PANDAS_SCAN" not in plan:
            raise AssertionError(f"Expected a 20-thread DuckDB query on the registered pandas frame: {plan}")
        report["setup"].update(duckdb_connect_ms=connection_ms, duckdb_register_frame_ms=register_ms,
                               duckdb_plan=plan, duckdb_sql=SQL)
        report["duckdb_threads"] = threads
        calls = queries(frame, con)
        for arm, call in calls.items():
            report["warmups"][arm] = sample(arm, call, expected, ctx, direct["snapshot_bytes"])
            print(f"warm-up {arm}: {report['warmups'][arm]['ms']:.2f} ms", flush=True)
        save()
        for order in orders(args.cycles, args.seed, calls):
            rows = {arm: sample(arm, calls[arm], expected, ctx, direct["snapshot_bytes"]) for arm in order}
            report["rounds"].append({"order": order, "arms": rows})
            print("  ".join(f"{arm} {rows[arm]['ms']:.2f} ms" for arm in order), flush=True)
            save()
        report["median_ms"] = {arm: median(r["arms"][arm]["ms"] for r in report["rounds"]) for arm in calls}
        save()
        staging.replace(args.out)
        print(json.dumps(report["median_ms"]), flush=True)
    finally:
        con.close()


if __name__ == "__main__":
    main()
