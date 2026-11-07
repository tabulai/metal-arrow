"""H2O J1--J5: full-payload pandas-to-pandas unique-right joins.

Each query/tier is a separate process. Timed calls include input conversion or
native snapshots, join execution, suffix projection and eager pandas output.
Both peers' code projection and key alignment repeat inside timing, as does
DuckDB registration or Arrow conversion to numeric tables.
File reads, common input frames, connection/native context, independent Polars
reference, garbage collection and full validation are outside timing.
"""
import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import platform
from statistics import median

import duckdb
import metal_arrow as ma
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.feather as feather

from bench.h2o_group_sum_replay import loaded_library, memory
from bench.h2o_input import sha256
from bench.h2o_join_materialize import arrow_to_pandas, code_frames, codes_to_pandas
from bench.h2o_join_oracle import JoinOracle, output_fields, polars_index_reference, write_reference
from bench.h2o_q2_paired import orders
from bench.h2o_q6_pandas import THREADS, build_info
from bench.h2o_q7_import_paired import ROOT, python_identity
from bench.h2o_run import timed


ARMS = ("metal", "duckdb", "pyarrow")
QUERIES = {"j1": ("small", "id1", "inner"), "j2": ("medium", "id2", "inner"),
           "j3": ("medium", "id2", "left"), "j4": ("medium", "id5", "inner"),
           "j5": ("big", "id3", "inner")}
SYMBOLS = ("ma_chunked_left_lookup_i32", "ma_chunked_left_lookup_i64")
SUFFIXES = ("_x", "_y")
VERSION_RECEIPT = ROOT / "bench/results/h2o-merged-m1-ultra-2026-11-07/q6-10m.json"


def prepare_frame(table):
    categories = [f.name for f in table.schema if pa.types.is_string(f.type) or pa.types.is_large_string(f.type)]
    frame = table.to_pandas(categories=categories)
    for name in frame:
        dtype = frame[name].dtype
        expected = "category" if name in categories else "float64" if name in ("v1", "v2") else "int32"
        if str(dtype) != expected:
            raise ValueError(f"Unexpected prepared dtype {name}: {dtype}, expected {expected}")
    return frame


def identifier(name):
    return '"' + name.replace('"', '""') + '"'


def duck_sql(left, right, key, how):
    fields = output_fields(left, right, key, SUFFIXES)
    projections = [f'{"l" if side == "left" else "r"}.{identifier(source)} AS {identifier(out)}'
                   for out, side, source in fields]
    return (f'SELECT {", ".join(projections)} FROM h2o_join_left l {how.upper()} JOIN h2o_join_right r '
            f'ON l.{identifier(key)} = r.{identifier(key)}')


def result_sources(left, right, key):
    return {out: (left if side == "left" else right)[name]
            for out, side, name in output_fields(left, right, key, SUFFIXES)}


def arrow_query(left, right, key, how, sources=None, diagnostics=None):
    """Original dictionary-table route, retained for diagnostic reproduction."""
    probe = pa.Table.from_pandas(left, preserve_index=False)
    build = pa.Table.from_pandas(right, preserve_index=False)
    result = probe.join(build, keys=key, join_type="inner" if how == "inner" else "left outer",
                        left_suffix=SUFFIXES[0], right_suffix=SUFFIXES[1], coalesce_keys=True, use_threads=True)
    return arrow_to_pandas(result, sources or result_sources(left, right, key), diagnostics)


def arrow_code_query(left, right, key, how, sources=None, diagnostics=None):
    prepare_ms, frames = timed(lambda: code_frames(left, right, key))
    conversion_ms, (probe, build) = timed(lambda: tuple(
        pa.Table.from_pandas(frame, preserve_index=False) for frame in frames))
    join_ms, result = timed(lambda: probe.join(
        build, keys=key, join_type="inner" if how == "inner" else "left outer",
        left_suffix=SUFFIXES[0], right_suffix=SUFFIXES[1], coalesce_keys=True, use_threads=True))
    fetch_ms, result = timed(result.to_pandas)
    output_ms, result = timed(lambda: codes_to_pandas(
        result, sources or result_sources(left, right, key), diagnostics))
    if diagnostics is not None:
        diagnostics.update(route="aligned-categorical-code-arrow", input_preparation_ms=prepare_ms,
                           arrow_conversion_ms=conversion_ms, join_ms=join_ms,
                           numeric_to_pandas_ms=fetch_ms, pandas_assembly_ms=output_ms)
    return result


def duck_code_query(connection, left, right, key, how, sources=None, diagnostics=None, sql=None):
    prepare_ms, (probe, build) = timed(lambda: code_frames(left, right, key))
    def register():
        connection.register("h2o_join_left", probe)
        connection.register("h2o_join_right", build)
    register_ms, _ = timed(register)
    query_ms, result = timed(lambda: connection.execute(sql or duck_sql(left, right, key, how)).df())
    output_ms, result = timed(lambda: codes_to_pandas(result, sources or result_sources(left, right, key), diagnostics))
    if diagnostics is not None:
        diagnostics.update(input_preparation_ms=prepare_ms, registration_ms=register_ms,
                           query_and_fetch_ms=query_ms, pandas_assembly_ms=output_ms)
    return result


def sample(name, call, context, oracle, diagnostics=None):
    gc.collect()
    if name == "metal":
        before, imports = context.counters(), dict(ma._residency.stats)
    elapsed, answer = timed(call)
    result = {"ms": elapsed}
    if diagnostics is not None:
        result["materialization"] = dict(diagnostics)
    if name == "metal":
        counters = {k: v - before[k] for k, v in context.counters().items()}
        residency = {k: v - imports[k] for k, v in ma._residency.stats.items()}
        if (counters["gpu_operations"] != 1 or
                any(counters[k] <= 0 for k in ("gpu_dispatches", "gpu_command_buffers"))):
            raise AssertionError(f"Join performed no native GPU work: {counters}")
        if (residency["unregistered_imports"] != 2
                or residency["imported_bytes"] != 4 * (len(oracle.left) + len(oracle.right))
                or residency["hits"] or residency["native_hit_bytes"]):
            raise AssertionError(f"Expected fresh int32 snapshots of both join keys: {residency}")
        result.update(counters=counters, residency=residency, native_peak_bytes=memory(context)["peak_bytes"])
    result["validation_ms"], result["validation"] = timed(lambda: oracle.verify(answer))
    return result


def _path(value, base):
    path = Path(value)
    return (path if path.is_absolute() else base / path).resolve(strict=True)


def main():
    started = datetime.now(timezone.utc).isoformat()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Pinned h2o_join_input manifest")
    parser.add_argument("--query", choices=tuple(QUERIES), required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True, help="External directory for large Polars row-index references")
    parser.add_argument("--cycles", type=int, default=1, help="Six balanced permutations per cycle")
    parser.add_argument("--seed", type=int, default=20261107)
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("Expected at least one six-permutation cycle")
    versions = {"pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pa.__version__,
                "duckdb": duckdb.__version__, "python": platform.python_version(), "polars": pl.__version__}
    previous = json.loads(VERSION_RECEIPT.read_text())
    if any(previous[name] != value for name, value in versions.items()):
        raise ValueError(f"Peer versions differ from the merged group-by suite: {versions}")
    manifest_path = args.manifest.resolve(strict=True)
    manifest = json.loads(manifest_path.read_text())
    manifest_sha = sha256(manifest_path)
    q = args.query
    right_name, key, how = QUERIES[q]
    spec = manifest["queries"][q]
    if (spec["right"], spec["key"], spec["how"]) != (right_name, key, how):
        raise ValueError("Fixture manifest query differs from the pinned upstream definition")
    paths = {side: _path(manifest["tables"][name]["feather"], manifest_path.parent)
             for side, name in (("left", "left"), ("right", right_name))}
    inputs = {side: manifest["tables"][name] for side, name in (("left", "left"), ("right", right_name))}
    for side, path in paths.items():
        if sha256(path) != inputs[side]["feather_sha256"]:
            raise ValueError(f"{side} fixture SHA-256 differs from its manifest")
    library = args.library.resolve(strict=True)
    out = args.out.resolve()
    reference_path = args.scratch.resolve() / (out.stem + "-polars-index.feather")
    stage = out.with_suffix(".partial")
    if (len({out, stage, reference_path}) != 3 or
            {out, stage, reference_path} & {manifest_path, library, VERSION_RECEIPT, *paths.values()}):
        parser.error("Choose outputs separate from input evidence")
    if Path(ma.__file__).resolve().parent != ROOT / "python/metal_arrow":
        raise ValueError("Set PYTHONPATH to the candidate checkout's python directory")
    os.environ["MA_LIBRARY"] = str(library)
    pa.set_cpu_count(THREADS)
    setup = {}
    setup["metal_context_ms"], context = timed(ma.get_context)
    if not context.metal:
        raise RuntimeError("Expected Metal-backed native storage")
    for symbol in SYMBOLS:
        function = getattr(context.lib, symbol)
        if not function.argtypes or loaded_library(function) != library:
            raise RuntimeError(f"{symbol} does not bind to the selected native library")
    tables, frames = {}, {}
    for side, path in paths.items():
        setup[f"read_{side}_feather_ms"], table = timed(lambda path=path: feather.read_table(path, memory_map=True))
        if len(table) != inputs[side]["rows"] or any(c.null_count for c in table.columns):
            raise ValueError(f"Unexpected row count or nulls in {side} fixture")
        tables[side] = table
        setup[f"prepare_{side}_pandas_ms"], frames[side] = timed(lambda table=table: prepare_frame(table))
    left, right = frames["left"], frames["right"]
    if len(left) != manifest["input_rows"]:
        raise ValueError("Left input differs from the manifest tier")
    setup["polars_reference_ms"], reference = timed(lambda: polars_index_reference(tables["left"], tables["right"], key, how))
    setup["write_reference_ms"], _ = timed(lambda: write_reference(reference, reference_path, manifest_sha, q))
    setup["validation_index_ms"], oracle = timed(lambda: JoinOracle(left, right, key, how, reference,
                                                                  expected_rows=spec["output_rows"]))
    if oracle.null_right_rows != spec["null_right_rows"]:
        raise ValueError("Reference unmatched rows differ from the manifest")
    if [name for name, _, _ in oracle.fields] != spec["output_columns"]:
        raise ValueError("Output projection differs from the manifest")
    del reference, tables, table
    sql = duck_sql(left, right, key, how)
    report = {"query": q, "tier": manifest["tier"], "started_at_utc": started,
              "fixture_manifest": str(manifest_path), "fixture_manifest_sha256": manifest_sha,
              "upstream_commit": manifest["upstream_commit"], "input_rows": len(left), "right_rows": len(right),
              "inputs": {side: {"path": str(paths[side]), "sha256": inputs[side]["feather_sha256"]} for side in paths},
              "input_dtypes": {side: {name: str(dtype) for name, dtype in frame.dtypes.items()} for side, frame in frames.items()},
              "category_code_dtypes": {side: {name: str(frame[name].cat.codes.dtype) for name in frame
                                              if isinstance(frame[name].dtype, pd.CategoricalDtype)} for side, frame in frames.items()},
              "key": key, "how": how, "suffixes": list(SUFFIXES), "output_rows": oracle.rows,
              "output_columns": spec["output_columns"], "null_right_rows": oracle.null_right_rows,
              "polars_reference": str(reference_path), "reference_sha256": sha256(reference_path),
              "peer_version_receipt": str(VERSION_RECEIPT.relative_to(ROOT)),
              "peer_version_receipt_sha256": sha256(VERSION_RECEIPT),
              "polars": pl.__version__, "polars_oracle_threads": pl.thread_pool_size(),
              "pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pa.__version__,
              "duckdb": duckdb.__version__, "python": platform.python_version(), "platform": platform.platform(),
              "python_source": python_identity(ROOT), "harness_sha256": sha256(Path(__file__)),
              "oracle_source_sha256": sha256(Path(__file__).with_name("h2o_join_oracle.py")),
              "materializer_source_sha256": sha256(Path(__file__).with_name("h2o_join_materialize.py")),
              "library": str(library), "library_sha256": sha256(library), "build": build_info(library),
              "native_symbols": list(SYMBOLS), "memory_limit_setting": os.environ.get("MA_MEMORY_LIMIT"),
              "pyarrow_threads": pa.cpu_count(), "duckdb_threads": THREADS, "seed": args.seed,
              "cycles": args.cycles, "setup": setup, "duckdb_sql": sql,
              "timing": {"metal": "Public join_unique on both full pandas frames; fresh int32 key snapshots, one GPU lookup, then pandas CPU payload gathering and eager pandas result (left join may share unchanged left blocks through pandas copy-on-write)",
                         "duckdb": "Within every timed call: public pandas views of all numeric/category-code columns, exact categorical key-label alignment, registration of both numeric pandas frames, SQL join/full suffix projection, numeric .df(), and writable pandas categorical reconstruction from original dictionaries",
                         "pyarrow": "Within every timed call: public pandas views of all numeric/category-code columns, exact categorical key-label alignment, Table.from_pandas on both numeric frames, native Table.join with full payloads, numeric .to_pandas(), and writable pandas categorical reconstruction from original dictionaries"},
              "diagnostic_routes": {"pyarrow_dictionary": "bench.h2o_join_pandas.arrow_query retains the original dictionary Table.join and exact output-dictionary verification; excluded from the primary three-arm schedule"},
              "dtype_policy": "All engines return ordinary eager pandas results with categorical string columns, int32 numeric columns and float64 measures; missing right integers promote to float64/NaN. The explicit categorical join retains the left dictionary, unlike stock pandas with mismatched category domains.",
              "validation": "Independent Polars key join to original left id3 and right row positions; verify every output payload and null mask against source rows and require complete unique left-id coverage. Order is not compared.",
              "warmups": {}, "rounds": []}
    out.parent.mkdir(parents=True, exist_ok=True)
    def save():
        stage.write_text(json.dumps(report, indent=2) + "\n")
    setup["duckdb_connect_ms"], connection = timed(lambda: duckdb.connect(":memory:", config={"threads": str(THREADS)}))
    try:
        # A dry conversion is only for EXPLAIN. Every actual call repeats the
        # conversion and registration inside its timer; no prepared code frame
        # is reused by the measured callable.
        setup["duckdb_plan_input_preparation_ms"], plan_frames = timed(lambda: code_frames(left, right, key))
        report["duckdb_scan_dtypes"] = {side: {name: str(dtype) for name, dtype in frame.dtypes.items()}
                                       for side, frame in zip(("left", "right"), plan_frames)}
        for side, frame in zip(("left", "right"), plan_frames):
            setup[f"duckdb_plan_register_{side}_ms"], _ = timed(lambda side=side, frame=frame: connection.register("h2o_join_" + side, frame))
        plan = "\n".join(row[1] for row in connection.execute("EXPLAIN " + sql).fetchall())
        if connection.execute("SELECT current_setting('threads')").fetchall()[0][0] != THREADS or plan.count("PANDAS_SCAN") < 2:
            raise RuntimeError("Expected two registered pandas scans and 20 DuckDB threads")
        report["duckdb_plan"] = plan
        sources = result_sources(left, right, key)
        diagnostics = {"duckdb": {}, "pyarrow": {}}
        calls = {"metal": lambda: ma.join_unique(left, right, on=key, how=how, suffixes=SUFFIXES,
                                                 execution="gpu", output="pandas"),
                 "duckdb": lambda: duck_code_query(connection, left, right, key, how, sources, diagnostics["duckdb"], sql),
                 "pyarrow": lambda: arrow_code_query(left, right, key, how, sources, diagnostics["pyarrow"])}
        save()
        for name in ARMS:
            report["warmups"][name] = sample(name, calls[name], context, oracle, diagnostics.get(name))
            print(f"warm-up {name}: {report['warmups'][name]['ms']:.2f} ms", flush=True)
            save()
        for order in orders(args.cycles, args.seed, ARMS):
            row = {"order": list(order), "arms": {}}
            report["rounds"].append(row)
            for name in order:
                row["arms"][name] = sample(name, calls[name], context, oracle, diagnostics.get(name))
                if name == "metal":
                    for key_name in ("gpu_operations", "gpu_dispatches", "gpu_command_buffers"):
                        if row["arms"][name]["counters"][key_name] != report["warmups"][name]["counters"][key_name]:
                            raise AssertionError(f"Native route changed after warm-up: {key_name}")
                save()
            print("  ".join(f"{name} {row['arms'][name]['ms']:.2f} ms" for name in order), flush=True)
        report["median_ms"] = {name: median(row["arms"][name]["ms"] for row in report["rounds"]) for name in ARMS}
        report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        save()
        stage.replace(out)
        print(json.dumps(report["median_ms"]), flush=True)
    finally:
        connection.close()


if __name__ == "__main__":
    main()
