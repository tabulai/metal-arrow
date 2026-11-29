"""Time complete H2O Q2/Q8 queries from one pandas frame to eager pandas output.

Before and candidate use their genuine Python packages in isolated namespaces
and separate contexts with the same native image. Each Williams cycle includes
four balanced rounds. Input preparation and full Polars checks are untimed.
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
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather

from bench.h2o_arrow_top_two import grouped_top_two
from bench.h2o_group_sum_replay import loaded_library, require_symbols
from bench.h2o_input import sha256
from bench.h2o_peers import _arrow_top_two
from bench.h2o_q2_pandas import queries as q2_pandas_queries
from bench.h2o_q7_from_pandas import matched_file
from bench.h2o_q7_import_paired import ARMS, ROOT, load_baseline, python_identity
from bench.h2o_q8_paired import schedule
from bench.h2o_run import canonical, timed

BASELINE = "8edaf9a659613fa7f08a52a8d2c1bfe8989b0617"
RESULTS = ROOT / "bench/results"
NATIVE_RECEIPT = RESULTS / "h2o-q7-import-m1-ultra-2026-11-06/pandas305-10m.json"
COLS = {"q2": ["id1", "id2", "v1"], "q8": ["id6", "v3"]}
SQL = {
    "q2": "SELECT id1, id2, CAST(sum(v1) AS BIGINT) AS v1 FROM h2o GROUP BY id1, id2",
    "q8": "SELECT id6, unnest(max(v3, 2)) AS v3 FROM h2o WHERE v3 IS NOT NULL GROUP BY id6",
}
SYMBOL = {"q2": "ma_chunked_group_sum_codes2_i32", "q8": "ma_chunked_group_top2_positions_f64"}


def source_receipt(query, tier):
    if query == "q2":
        return RESULTS / "h2o-two-key-m1-ultra-2026-11-06" / tier / "q2-pandas.json"
    return RESULTS / "h2o-q8-m1-ultra-2026-11-06" / f"{tier}.json"


def prepare_calls(query, frame, con, before):
    if query == "q2":
        def previous():
            return before.group_sum(frame, ["id1", "id2"], "v1", execution="gpu").to_pandas()

        def candidate():
            return ma.group_sum(frame, ["id1", "id2"], "v1", execution="gpu", output="pandas")

        arrow = q2_pandas_queries(frame)["pyarrow"]
    else:
        def previous():
            return before.group_top_two(frame, "id6", "v3", execution="gpu").to_pandas()

        def candidate():
            return ma.group_top_two(frame, "id6", "v3", execution="gpu", output="pandas")

        def arrow():
            return grouped_top_two(pa.Table.from_pandas(frame, preserve_index=False)).to_pandas()

    return {"before": previous, "candidate": candidate, "duckdb": lambda: con.execute(SQL[query]).df(),
            "pyarrow": arrow}


def verify(answer, query, expected):
    if (not isinstance(answer, pd.DataFrame) or list(answer.columns) != COLS[query]
            or not isinstance(answer.index, pd.RangeIndex)):
        raise AssertionError(f"Expected a complete {query} pandas DataFrame with a RangeIndex")
    if query == "q2":
        if not all(isinstance(answer[k].dtype, pd.CategoricalDtype) for k in ("id1", "id2")) or answer.v1.dtype != "int64":
            raise AssertionError(f"Expected two categorical labels and int64 sums: {answer.dtypes}")
    elif answer.id6.dtype != "int32" or answer.v3.dtype != "float64":
        raise AssertionError(f"Expected int32 keys and float64 winners: {answer.dtypes}")
    # Q8 canonicalization sorts both columns; equality preserves duplicate winners.
    if not canonical(pa.Table.from_pandas(answer, preserve_index=False), query).equals(expected):
        raise AssertionError(f"{query} differs from the complete Polars oracle")
    return {"matches": "polars", "rows": len(answer), "dtypes": {k: str(t) for k, t in answer.dtypes.items()}}


def record(query, call, expected, module, snapshot_bytes):
    gc.collect()
    if module:
        ctx = module.get_context()
        before, imports = ctx.counters(), dict(module._residency.stats)
    elapsed, answer = timed(call)
    row = {"ms": elapsed}
    if module:
        delta = {k: v - before[k] for k, v in ctx.counters().items()}
        residency = {k: v - imports[k] for k, v in module._residency.stats.items()}
        operations = 1 if query == "q2" else 2  # Q8 selection plus gather
        if delta["gpu_operations"] != operations or delta["gpu_dispatches"] <= 0:
            raise AssertionError(f"Expected the complete GPU query: {delta}")
        if residency["imported_bytes"] != snapshot_bytes or residency["unregistered_imports"] != len(COLS[query]):
            raise AssertionError(f"Expected independent native snapshots of all inputs: {residency}")
        row.update(counters=delta, residency=residency)
    row["validation"] = verify(answer, query, expected)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", choices=COLS, required=True)
    parser.add_argument("--tier", choices=("10m", "100m"), required=True)
    parser.add_argument("--input", type=Path, help="Alternate location of the archived Feather input")
    parser.add_argument("--scratch", type=Path, required=True, help="Full Polars reference directory")
    parser.add_argument("--baseline-checkout", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True, help="Shared native Q7 import build")
    parser.add_argument("--arrow-output-repeats", type=int, default=0, help="Extra candidate default-output timings after primary rounds")
    parser.add_argument("--q8-pyarrow-sort-repeats", type=int, default=0, help="Extra historical PyArrow sort timings on Q8")
    parser.add_argument("--library-sha256", help="Digest of a verified native rebuild from 8edaf9a; default checks the archived binary")
    parser.add_argument("--cycles", type=int, default=2, help="Four balanced rounds per cycle")
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cycles < 1 or min(args.arrow_output_repeats, args.q8_pyarrow_sort_repeats) < 0:
        parser.error("Cycles must be positive and supplemental repeats nonnegative")
    if args.query == "q2" and args.q8_pyarrow_sort_repeats:
        parser.error("PyArrow sort timing applies to Q8 only")
    query = args.query
    receipt_path = source_receipt(query, args.tier)
    receipt = json.loads(receipt_path.read_text())
    native_receipt = json.loads(NATIVE_RECEIPT.read_text())
    source = Path(receipt["input"])
    path = matched_file(args.input or source, receipt["input_sha256"])
    expected_digest = receipt["reference_sha256" if query == "q2" else "polars_oracle_sha256"]
    reference = matched_file(args.scratch / f"{source.stem}-{query}-polars.feather", expected_digest)
    library_digest = args.library_sha256 or native_receipt["library_sha256"]
    library = matched_file(args.library, library_digest)
    staging = args.out.with_suffix(".partial")
    if {args.out.resolve(), staging.resolve()} & {path, reference, receipt_path, library, NATIVE_RECEIPT}:
        parser.error("Use a new output path separate from the source evidence")
    if Path(ma.__file__).resolve().parent != ROOT / "python/metal_arrow":
        raise RuntimeError("Set PYTHONPATH to the candidate checkout's python directory")
    baseline = args.baseline_checkout.resolve(strict=True)
    sources = {"before": python_identity(baseline), "candidate": python_identity(ROOT)}
    prior = sources["before"]
    if (prior["commit"] != BASELINE or prior["source_status"] or
            prior["python_sha256"] != native_receipt["python_sources"]["candidate"]["python_sha256"]):
        raise ValueError("Baseline Python package differs from the pinned 8edaf9a checkout")
    before = load_baseline(baseline)
    os.environ["MA_LIBRARY"] = str(library)
    pa.set_cpu_count(20)
    packages = {"before": before, "candidate": ma}
    setup = {}
    for arm, pkg in packages.items():
        setup[arm + "_context_ms"], ctx = timed(pkg.get_context)
        require_symbols(ctx.lib, [SYMBOL[query]])
        if not ctx.metal or loaded_library(getattr(ctx.lib, SYMBOL[query])) != library:
            raise ValueError(f"{arm} did not load the pinned GPU library")
    if ma.get_context().handle == before.get_context().handle:
        raise ValueError("Expected independent native contexts")
    expected = feather.read_table(reference, memory_map=True)
    setup["load_feather_ms"], table = timed(lambda: feather.read_table(path, columns=COLS[query], memory_map=True))
    cats = ["id1", "id2"] if query == "q2" else []
    setup["frame_ms"], frame = timed(lambda: table.to_pandas(categories=cats))
    del table
    if len(frame) != receipt["input_rows"]:
        raise ValueError("Unexpected input rows")
    if query == "q2":
        if any(frame[k].cat.codes.dtype != "int8" for k in cats) or frame.v1.dtype != "int32":
            raise ValueError("Expected two int8 categorical codes and an int32 measure")
        snapshot_bytes = 6 * len(frame)
    else:
        if frame.id6.dtype != "int32" or frame.v3.dtype != "float64":
            raise ValueError("Expected an int32 key and float64 measure")
        snapshot_bytes = 12 * len(frame)
    report = {"query": query, "tier": args.tier, "input": str(path), "input_sha256": receipt["input_sha256"],
              "input_rows": len(frame), "output_rows": len(expected), "polars_oracle": str(reference),
              "polars_oracle_sha256": expected_digest, "original_result": str(receipt_path.relative_to(ROOT)),
              "original_result_sha256": sha256(receipt_path), "harness_sha256": sha256(Path(__file__)),
              "native_receipt": str(NATIVE_RECEIPT.relative_to(ROOT)), "native_receipt_sha256": sha256(NATIVE_RECEIPT),
              "library": str(library), "library_sha256": library_digest, "native_digest_override": args.library_sha256 is not None,
              "python_sources": sources,
              "platform": platform.platform(), "python": platform.python_version(), "pandas": pd.__version__,
              "duckdb": duckdb.__version__, "pyarrow": pa.__version__, "pyarrow_threads": pa.cpu_count(),
              "input_dtypes": {k: str(t) for k, t in frame.dtypes.items()}, "snapshot_bytes": snapshot_bytes,
              "category_code_dtypes": {k: str(frame[k].cat.codes.dtype) for k in cats},
              "seed": args.seed, "cycles": args.cycles, "setup": setup, "warmups": {}, "rounds": []}
    if query == "q8":
        report["pyarrow_grouped_top_two_sha256"] = sha256(Path(__file__).with_name("h2o_arrow_top_two.py"))
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        staging.write_text(json.dumps(report, indent=2) + "\n")

    setup["duckdb_connect_ms"], con = timed(lambda: duckdb.connect(":memory:", config={"threads": "20"}))
    try:
        setup["duckdb_register_frame_ms"], _ = timed(lambda: con.register("h2o", frame))
        report["duckdb_threads"] = con.execute("SELECT current_setting('threads')").fetchone()[0]
        setup["duckdb_sql"] = SQL[query]
        setup["duckdb_plan"] = "\n".join(r[1] for r in con.execute("EXPLAIN " + SQL[query]).fetchall())
        if report["duckdb_threads"] != 20 or "PANDAS_SCAN" not in setup["duckdb_plan"]:
            raise AssertionError("Expected a 20-thread DuckDB scan of the registered frame")
        calls = prepare_calls(query, frame, con, before)

        def measure(arm):
            return record(query, calls[arm], expected, packages.get(arm), snapshot_bytes)

        for arm in calls:
            report["warmups"][arm] = measure(arm)
            print(f"warm-up {arm}: {report['warmups'][arm]['ms']:.2f} ms", flush=True)
        save()
        for pattern in schedule(args.cycles, args.seed):
            order = [ARMS[name] for name in pattern]
            rows = {a: measure(a) for a in order}
            report["rounds"].append({"order": order, "arms": rows})
            print("  ".join(f"{a} {rows[a]['ms']:.2f} ms" for a in order), flush=True)
            save()
        report["median_ms"] = {a: median(r["arms"][a]["ms"] for r in report["rounds"]) for a in calls}
        save()
        extra = {}
        if args.arrow_output_repeats:
            if query == "q2":
                default_call = lambda: ma.group_sum(frame, ["id1", "id2"], "v1", execution="gpu").to_pandas()
            else:
                default_call = lambda: ma.group_top_two(frame, "id6", "v3", execution="gpu").to_pandas()
            extra["candidate_arrow_output"] = (args.arrow_output_repeats, default_call, ma)
        if args.q8_pyarrow_sort_repeats:
            def historical_arrow():
                return _arrow_top_two(pa.Table.from_pandas(frame, preserve_index=False)).to_pandas()
            extra["pyarrow_sort"] = (args.q8_pyarrow_sort_repeats, historical_arrow, None)
        for name, (repeats, call, module) in extra.items():
            warmup = record(query, call, expected, module, snapshot_bytes)
            rows = [record(query, call, expected, module, snapshot_bytes) for _ in range(repeats)]
            report[name] = {"warmup": warmup, "samples": rows, "median_ms": median(r["ms"] for r in rows)}
            print(f"{name} ({repeats} calls) {report[name]['median_ms']:.2f} ms", flush=True)
            save()
        staging.replace(args.out)
    finally:
        con.close()
    print(json.dumps(report["median_ms"]), flush=True)


if __name__ == "__main__":
    main()
