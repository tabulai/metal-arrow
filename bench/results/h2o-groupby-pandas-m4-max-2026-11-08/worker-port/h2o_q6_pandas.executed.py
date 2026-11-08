"""H2O Q6: exact median and sample standard deviation from pandas to pandas.

Run each pinned tier in its own process. One balanced cycle measures every
permutation of Metal Arrow, DuckDB and PyArrow after one warm-up per arm.
Every result is checked against the complete independently grouped Polars table.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import platform
from statistics import median
from unittest.mock import patch

import duckdb
import metal_arrow as ma
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather

from bench.h2o_group_sum_replay import loaded_library, memory
from bench.h2o_input import sha256
from bench.h2o_q2_paired import orders
from bench.h2o_q7_import_paired import ROOT, python_identity
from bench.h2o_run import timed


THREADS = 16
QUANTILE = pc.get_function("quantile")
LINEAR_MEDIAN = pc.QuantileOptions(q=.5, interpolation="linear")
KEYS = ["id4", "id5"]
INPUT = [*KEYS, "v3"]
OUTPUT = [*KEYS, "v3_median", "v3_std"]
SPEC = {"v3_median": ("v3", "median"), "v3_std": ("v3", "std")}
SYMBOL = "ma_cpu_segment_median_stddev"
LAYOUT = "ma_group_layout_codes2"
SQL = """SELECT id4, id5, median(v3) AS v3_median, stddev_samp(v3) AS v3_std
FROM h2o_q6 GROUP BY id4, id5"""
PRIOR = ROOT / "bench/results/h2o-merged-m1-ultra-2026-11-06"


def polars_reference(source):
    return (pl.from_arrow(source).group_by(KEYS)
            .agg(pl.col("v3").median().alias("v3_median"), pl.col("v3").std(ddof=1).alias("v3_std"))
            .sort(KEYS).to_arrow())


def quantile_workers(mean_group_size):
    # Short lists spend most of their time crossing the Python/Arrow API.
    # Longer lists amortize that cost and benefit from parallel nth-element.
    if mean_group_size < 512:
        return 1
    return 2 if mean_group_size < 4096 else 8


def arrow_medians(lists, workers):
    # No grouped exact median in PyArrow 23. Its native quantile kernel uses
    # the contiguous per-group Arrow values directly. Batching the calls
    # avoids launching one Python task for every group.
    medians = np.empty(len(lists), dtype=np.float64)

    def reduce_range(task):
        base, values, offsets, start, end = task
        for group in range(start, end):
            lo, hi = int(offsets[group]), int(offsets[group + 1])
            q = QUANTILE.call([values.slice(lo, hi - lo)], options=LINEAR_MEDIAN)
            medians[base + group] = q[0].as_py()

    tasks = []
    base = 0
    for chunk in lists.chunks:
        offsets = chunk.offsets.to_numpy()
        batch = max(1, (len(chunk) + THREADS * 2 - 1) // (THREADS * 2))
        for start in range(0, len(chunk), batch):
            tasks.append((base, chunk.values, offsets, start, min(start + batch, len(chunk))))
        base += len(chunk)
    if workers is None:
        for task in tasks:
            reduce_range(task)
    else:
        list(workers.map(reduce_range, tasks))
    return pa.array(medians, from_pandas=True)


def arrow_query(frame, workers):
    source = pa.Table.from_pandas(frame, preserve_index=False)
    grouped = source.group_by(KEYS).aggregate([("v3", "list"), ("v3", "stddev", pc.VarianceOptions(ddof=1))])
    return pa.table([grouped["id4"], grouped["id5"], arrow_medians(grouped["v3_list"], workers),
                     grouped["v3_stddev"]], names=OUTPUT).to_pandas()


def validate(answer, expected):
    if not isinstance(answer, pd.DataFrame) or list(answer.columns) != OUTPUT or not isinstance(answer.index, pd.RangeIndex):
        raise AssertionError("Expected a materialized pandas Q6 result with its four named columns and a RangeIndex")
    dtypes = {k: str(answer[k].dtype) for k in OUTPUT}
    if list(dtypes.values()) != ["int32", "int32", "float64", "float64"] or len(answer) != len(expected):
        raise AssertionError(f"Unexpected output types or row count: {dtypes}, {len(answer)}")
    actual = answer.sort_values(KEYS, ignore_index=True)
    for name in [*KEYS, "v3_median"]:
        np.testing.assert_array_equal(actual[name].to_numpy(), expected[name].to_numpy(), err_msg=name)
    std = actual["v3_std"].to_numpy()
    reference_std = expected["v3_std"].to_numpy()
    np.testing.assert_allclose(std, reference_std, rtol=1e-11, atol=1e-11, equal_nan=True, err_msg="sample std")
    valid = np.isfinite(reference_std)
    return {"matches": "polars", "rows": len(answer), "dtypes": dtypes, "max_abs_median_error": 0.,
            "max_abs_std_error": float(np.max(np.abs(std[valid] - reference_std[valid]), initial=0))}


def sample(name, call, ctx, expected, rows):
    gc.collect()
    if name == "metal":
        before, imports = ctx.counters(), dict(ma._residency.stats)
    elapsed, answer = timed(call)
    result = {"ms": elapsed}
    if name == "metal":
        counters = {k: v - before[k] for k, v in ctx.counters().items()}
        stats = {k: v - imports[k] for k, v in ma._residency.stats.items()}
        if counters["gpu_operations"] <= 0 or counters["gpu_dispatches"] <= 0:
            raise AssertionError(f"No GPU work during the Metal arm: {counters}")
        if stats["unregistered_imports"] != 3 or stats["imported_bytes"] != rows * 16:
            raise AssertionError(f"Expected fresh snapshots of all three inputs, 16 bytes per row: {stats}")
        result.update(counters=counters, residency=stats, native_peak_bytes=memory(ctx)["peak_bytes"])
    result["validation"] = validate(answer, expected)
    return result


def build_info(library):
    result = {}
    cache = library.parent / "CMakeCache.txt"
    fields = {"CMAKE_BUILD_TYPE", "MA_ENABLE_METAL", "CMAKE_CXX_COMPILER", "CMAKE_OSX_DEPLOYMENT_TARGET",
              "CMAKE_OSX_ARCHITECTURES"}
    if cache.is_file():
        for line in cache.read_text().splitlines():
            key, sep, value = line.partition("=")
            name = key.split(":", 1)[0]
            if sep and name in fields:
                result[name] = value
    metallib = library.parent / "kernels/metal_arrow.metallib"
    if metallib.is_file():
        result["metallib_sha256"] = sha256(metallib)
    return result


def main():
    started_at = datetime.now(timezone.utc).isoformat()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=("10m", "100m"), required=True)
    parser.add_argument("--input", type=Path, help="Alternate path to the exact pinned Feather file")
    parser.add_argument("--library", type=Path, required=True, help="Candidate native Metal dylib")
    parser.add_argument("--out", type=Path, required=True, help="Output timing JSON; the full Polars Feather is saved beside it")
    parser.add_argument("--cycles", type=int, default=1, help="Six balanced permutations per cycle")
    parser.add_argument("--seed", type=int, default=20261106)
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("Expected at least one cycle")
    receipt_path = PRIOR / f"q4-{args.tier}.json"
    prior = json.loads(receipt_path.read_text())
    path = (args.input or Path(prior["input"])).resolve(strict=True)
    library = args.library.resolve(strict=True)
    versions = {"pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pa.__version__,
                "duckdb": duckdb.__version__, "python": platform.python_version()}
    if any(prior[k] != val for k, val in versions.items()) or pl.__version__ != "1.40.0":
        raise ValueError("Benchmark package versions differ from the pinned environment")
    if sha256(path) != prior["input_sha256"]:
        raise ValueError(f"Unexpected input file digest for {args.tier}")
    if Path(ma.__file__).resolve().parent != ROOT / "python/metal_arrow":
        raise ValueError("Set PYTHONPATH to the candidate checkout's python directory")
    oracle_path = args.out.with_name(args.out.stem + "-polars.feather")
    stage = args.out.with_suffix(".partial")
    oracle_stage = oracle_path.with_suffix(".partial")
    outputs = {p.resolve() for p in (args.out, stage, oracle_path, oracle_stage)}
    if len(outputs) != 4 or outputs & {path, library, receipt_path.resolve()}:
        parser.error("Choose output paths distinct from the input, receipt and native library")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    os.environ["MA_LIBRARY"] = str(library)
    pa.set_cpu_count(THREADS)
    setup = {}
    setup["metal_context_ms"], ctx = timed(ma.get_context)
    for symbol in (SYMBOL, LAYOUT):
        fn = getattr(ctx.lib, symbol)
        if not ctx.metal or not fn.argtypes or loaded_library(fn) != library:
            raise ValueError(f"Q6 requires a Metal context with {symbol} bound in the selected native library")
    setup["read_feather_ms"], source = timed(lambda: feather.read_table(path, columns=INPUT, memory_map=True))
    if source.schema.types != [pa.int32(), pa.int32(), pa.float64()] or len(source) != prior["input_rows"]:
        raise ValueError("Unexpected canonical fixture dimensions or types")
    setup["polars_oracle_ms"], reference = timed(lambda: polars_reference(source))
    if reference.schema.types != [pa.int32(), pa.int32(), pa.float64(), pa.float64()] or len(reference) != 10_000:
        raise ValueError("Expected all 100 × 100 key pairs from the canonical H2O fixture")
    feather.write_feather(reference, oracle_stage, compression="uncompressed")
    oracle_stage.replace(oracle_path)
    expected = reference.to_pandas()
    setup["pandas_frame_ms"], frame = timed(source.to_pandas)
    del reference, source
    # The fixed H2O fixture has exactly 100 × 100 groups at both tiers.
    nworkers = quantile_workers(len(frame) / 10_000)
    report = {"query": "q6", "tier": args.tier, "started_at_utc": started_at, "input": str(path), "input_sha256": prior["input_sha256"],
              "input_rows": len(frame), "output_rows": len(expected), "prior_input_receipt": str(receipt_path.relative_to(ROOT)),
              "prior_input_receipt_sha256": sha256(receipt_path), "input_dtypes": {k: str(v) for k, v in frame.dtypes.items()},
              "polars_reference": oracle_path.name, "reference_sha256": sha256(oracle_path), "polars": pl.__version__,
              "polars_oracle_threads": pl.thread_pool_size(), **versions, "platform": platform.platform(),
              "python_source": python_identity(ROOT), "harness_sha256": sha256(Path(__file__)), "library": str(library),
              "library_sha256": sha256(library), "build": build_info(library), "native_segment_symbol": SYMBOL,
              "native_layout_symbol": LAYOUT, "memory_limit_setting": os.getenv("MA_MEMORY_LIMIT"),
              "pyarrow_threads": pa.cpu_count(), "arrow_quantile_workers": nworkers, "duckdb_threads": THREADS,
              "seed": args.seed, "cycles": args.cycles, "setup": setup, "duckdb_sql": SQL,
              "timing": {"metal": "Public group_aggregate with GPU grouping, native CPU median/std finisher and pandas output",
                         "duckdb": "Registered PANDAS_SCAN, median/stddev_samp and .df()",
                         "pyarrow": "Table.from_pandas, grouped list/stddev(ddof=1), parallel per-list exact linear quantile and to_pandas()"},
              "warmups": {}, "rounds": []}

    def save():
        stage.write_text(json.dumps(report, indent=2) + "\n")

    setup["duckdb_connect_ms"], con = timed(lambda: duckdb.connect(":memory:", config={"threads": str(THREADS)}))
    try:
        setup["duckdb_register_ms"], _ = timed(lambda: con.register("h2o_q6", frame))
        plan = "\n".join(row[1] for row in con.execute("EXPLAIN " + SQL).fetchall())
        if con.execute("SELECT current_setting('threads')").fetchone()[0] != THREADS or "PANDAS_SCAN" not in plan:
            raise AssertionError("Expected a 16-thread DuckDB pandas scan")
        report["duckdb_plan"] = plan
        with ThreadPoolExecutor(max_workers=nworkers) as workers:
            calls = {"metal": lambda: ma.group_aggregate(frame, KEYS, SPEC, execution="gpu", output="pandas"),
                     "duckdb": lambda: con.execute(SQL).df(), "pyarrow": lambda: arrow_query(frame, workers if nworkers > 1 else None)}
            save()
            for name, call in calls.items():
                if name == "metal":
                    with patch("metal_arrow._aggregate._group_order", side_effect=AssertionError("unexpected fallback")):
                        report["warmups"][name] = sample(name, call, ctx, expected, len(frame))
                else:
                    report["warmups"][name] = sample(name, call, ctx, expected, len(frame))
                print(f"warm-up {name}: {report['warmups'][name]['ms']:.2f} ms", flush=True)
                save()
            for order in orders(args.cycles, args.seed, calls):
                data = {}
                report["rounds"].append({"order": order, "arms": data})
                for name in order:
                    data[name] = sample(name, calls[name], ctx, expected, len(frame))
                    if name == "metal":
                        warm = report["warmups"][name]["counters"]
                        if any(data[name]["counters"][k] != warm[k] for k in ("gpu_operations", "gpu_dispatches",
                                                                               "gpu_command_buffers")):
                            raise AssertionError("GPU work differed from the verified dense-layout warm-up")
                    save()
                print("  ".join(f"{name} {data[name]['ms']:.2f} ms" for name in order), flush=True)
        report["median_ms"] = {name: median(r["arms"][name]["ms"] for r in report["rounds"]) for name in calls}
        report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        save()
        stage.replace(args.out)
        print(json.dumps(report["median_ms"]), flush=True)
    finally:
        con.close()


if __name__ == "__main__":
    main()
