"""H2O Q9: squared Pearson correlation by two keys, from pandas to pandas."""
import argparse
from datetime import datetime, timezone
from fractions import Fraction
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
import pyarrow.acero as ac
import pyarrow.compute as pc
import pyarrow.feather as feather

from bench.h2o_group_sum_replay import loaded_library, memory
from bench.h2o_input import sha256
from bench.h2o_q2_paired import orders
from bench.h2o_q6_pandas import build_info, PRIOR, THREADS
from bench.h2o_q7_import_paired import ROOT, python_identity
from bench.h2o_run import timed


KEYS = ["id2", "id4"]
INPUT = [*KEYS, "v1", "v2"]
OUTPUT = [*KEYS, "r2"]
SYMBOL = "ma_group_corr_squared_i32"
SQL = "SELECT id2, id4, power(corr(v1, v2), 2) AS r2 FROM h2o_q9 GROUP BY id2, id4"
# Apply the absolute tolerance to |r| so a small nonzero R² cannot pass
# merely because it is below a blanket tolerance such as 1e-11 on R².
CORR_RTOL, CORR_ATOL = 1e-11, 2e-14
MOMENTS = ["x", "y", "xx", "xy", "yy"]


def bounds(source):
    if any(col.null_count for col in source.columns):
        raise ValueError("Q9 requires the canonical no-NA fixture")
    limits = {k: pc.min_max(source[k]).as_py() for k in ("v1", "v2")}
    m = max(abs(v) for limit in limits.values() for v in limit.values())
    if m * m > np.iinfo(np.int32).max or 2 * (len(source) * m)**2 > np.iinfo(np.int64).max:
        raise ValueError("Input bounds exceed the exact integer moment representation")
    return limits


def rational_r2(row):
    # Python integers have arbitrary precision. Round the exact rational
    # only when it is converted to a binary64 comparison value.
    n, sx, sy, sxx, sxy, syy = row
    vx, vy, cov = n*sxx - sx*sx, n*syy - sy*sy, n*sxy - sx*sy
    return float(Fraction(cov * cov, vx * vy)) if vx and vy else np.nan


def polars_reference(source):
    x, y = pl.col("v1").cast(pl.Int64), pl.col("v2").cast(pl.Int64)
    fields = [x, y, x*x, x*y, y*y]
    grouped = (pl.from_arrow(source).group_by(KEYS)
               .agg((pl.corr("v1", "v2", method="pearson")**2).alias("r2"), pl.len().alias("n"),
                    *(field.sum().alias(name) for name, field in zip(MOMENTS, fields)))
               .sort(KEYS))
    exact = np.fromiter((rational_r2(row) for row in grouped.select("n", *MOMENTS).iter_rows()),
                        dtype=np.float64, count=len(grouped))
    return grouped.select(OUTPUT).to_arrow(), exact


def finish_arrow(g):
    # The full fixture bound checked at startup guarantees that both products
    # and each centered difference fit int64. Cast only after subtraction to
    # preserve even an extremely small integer covariance numerator.
    n, sx, sy, sxx, sxy, syy = (pc.field(k) for k in ("n", *MOMENTS))
    cov = (n*sxy - sx*sy).cast(pa.float64())
    vx = (n*sxx - sx*sx).cast(pa.float64())
    vy = (n*syy - sy*sy).cast(pa.float64())
    # Acero arithmetic expressions normally use checked floating division.
    # A singleton or constant group has undefined correlation.
    denom = vx * vy
    safe = pc.if_else(denom > 0, denom, pc.scalar(pa.scalar(None, pa.float64())))
    proj = ac.ProjectNodeOptions([pc.field(k) for k in KEYS] + [(cov*cov) / safe], OUTPUT)
    return ac.Declaration("project", proj, inputs=[g]).to_table(use_threads=True).to_pandas()


def arrow_query(frame):
    t = pa.Table.from_pandas(frame, preserve_index=False)
    t = pa.Table.from_batches(t.to_batches(max_chunksize=32768), schema=t.schema)
    x, y = pc.field("v1"), pc.field("v2")
    # Values are 1..5 and 1..15 in the generator; the validated int32
    # products feed widening int64 hash sums. All products stream in batches.
    products = [pc.multiply(x, x), pc.multiply(x, y), pc.multiply(y, y)]
    projection = ac.ProjectNodeOptions([pc.field(k) for k in KEYS] + [x, y, *products], KEYS + MOMENTS)
    aggregates = [([], "hash_count_all", None, "n"), *[(k, "hash_sum", None, k) for k in MOMENTS]]
    grouped = ac.Declaration.from_sequence([ac.Declaration("table_source", ac.TableSourceNodeOptions(t)),
              ac.Declaration("project", projection), ac.Declaration("aggregate", ac.AggregateNodeOptions(aggregates, keys=KEYS))])
    return finish_arrow(grouped)


def compare_values(actual, ref):
    if not np.array_equal(np.isnan(actual), np.isnan(ref)):
        raise AssertionError("Undefined squared correlations differ")
    valid = ~np.isnan(ref)
    got, want = actual[valid], ref[valid]
    if not np.isfinite(got).all() or np.any(got < 0) or np.any(got > 1 + 2e-14):
        raise AssertionError("Squared correlation outside the Pearson domain")
    magnitudes, expected = np.sqrt(got), np.sqrt(want)
    np.testing.assert_allclose(magnitudes, expected, rtol=CORR_RTOL, atol=CORR_ATOL, err_msg="|Pearson r|")
    return {"max_abs_r2_error": float(np.max(np.abs(got - want), initial=0)),
            "max_abs_r_magnitude_error": float(np.max(np.abs(magnitudes - expected), initial=0))}


def validate(answer, oracle, exact):
    if not isinstance(answer, pd.DataFrame) or list(answer.columns) != OUTPUT or not isinstance(answer.index, pd.RangeIndex):
        raise AssertionError("Expected the materialized Q9 pandas result with a RangeIndex")
    if (not isinstance(answer.id2.dtype, pd.CategoricalDtype) or answer.id4.dtype != "int32" or
            answer.r2.dtype != "float64" or len(answer) != len(oracle)):
        raise AssertionError(f"Unexpected Q9 output shape or dtypes: {answer.shape}, {answer.dtypes}")
    actual = answer.assign(id2=answer.id2.astype("string")).sort_values(KEYS, ignore_index=True)
    np.testing.assert_array_equal(actual.id2.to_numpy(), oracle.id2.to_numpy(), err_msg="id2 labels")
    np.testing.assert_array_equal(actual.id4.to_numpy(), oracle.id4.to_numpy(), err_msg="id4")
    values = actual.r2.to_numpy()
    return {"matches": "polars", "rows": len(answer), "dtypes": {k: str(answer[k].dtype) for k in OUTPUT},
            **compare_values(values, oracle.r2.to_numpy()), "vs_exact_rational": compare_values(values, exact)}


def sample(name, call, ctx, expected, exact, rows):
    gc.collect()
    if name == "metal":
        before, imports = ctx.counters(), dict(ma._residency.stats)
    ms, result = timed(call)
    sample_data = {"ms": ms}
    if name == "metal":
        counters = {k: v - before[k] for k, v in ctx.counters().items()}
        stats = {k: v - imports[k] for k, v in ma._residency.stats.items()}
        if counters["gpu_operations"] <= 0 or counters["gpu_dispatches"] <= 0:
            raise AssertionError(f"Metal arm performed no GPU work: {counters}")
        if stats["unregistered_imports"] != 4 or stats["imported_bytes"] != 13 * rows:
            raise AssertionError(f"Expected four fresh snapshots, 13 bytes per input row: {stats}")
        sample_data.update(counters=counters, residency=stats, native_peak_bytes=memory(ctx)["peak_bytes"])
    sample_data["validation"] = validate(result, expected, exact)
    return sample_data


def main():
    started_at = datetime.now(timezone.utc).isoformat()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=("10m", "100m"), required=True)
    parser.add_argument("--input", type=Path, help="Alternate path to the canonical no-NA H2O Feather")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="JSON receipt; the full oracle is saved beside it")
    parser.add_argument("--cycles", type=int, default=1, help="Six balanced permutations per cycle")
    parser.add_argument("--seed", type=int, default=20261106)
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("Expected at least one six-permutation cycle")
    prior_path = PRIOR / f"q2-{args.tier}.json"
    prior = json.loads(prior_path.read_text())
    path = (args.input or Path(prior["input"])).resolve(strict=True)
    library = args.library.resolve(strict=True)
    versions = {"pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pa.__version__,
                "duckdb": duckdb.__version__, "python": platform.python_version()}
    if any(prior[k] != v for k, v in versions.items()) or pl.__version__ != "1.40.0":
        raise ValueError("Expected benchmark environment pinned by the earlier suite")
    if sha256(path) != prior["input_sha256"] or Path(ma.__file__).resolve().parent != ROOT / "python/metal_arrow":
        raise ValueError("Expected the pinned H2O fixture and current checkout's Python package")
    oracle_path = args.out.with_name(args.out.stem + "-polars.feather")
    stage = args.out.with_suffix(".partial")
    oracle_stage = oracle_path.with_suffix(".partial")
    outputs = {p.resolve() for p in (args.out, stage, oracle_path, oracle_stage)}
    if len(outputs) != 4 or outputs & {path, library, prior_path.resolve()}:
        parser.error("Choose outputs distinct from the input, native library and prior receipt")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    os.environ["MA_LIBRARY"] = str(library)
    pa.set_cpu_count(THREADS)
    setup = {}
    setup["metal_context_ms"], ctx = timed(ma.get_context)
    fn = getattr(ctx.lib, SYMBOL)
    if not ctx.metal or not fn.argtypes or loaded_library(fn) != library:
        raise RuntimeError(f"Expected the current Metal binary to provide the bound {SYMBOL}")
    setup["read_feather_ms"], source = timed(lambda: feather.read_table(path, columns=INPUT, memory_map=True))
    if source.schema.types != [pa.string(), pa.int32(), pa.int32(), pa.int32()] or len(source) != prior["input_rows"]:
        raise ValueError("Unexpected Q9 input types or row count")
    limits = bounds(source)
    setup["polars_oracle_ms"], (reference, exact) = timed(lambda: polars_reference(source))
    if len(reference) != 10_000 or not np.isfinite(exact).all():
        raise AssertionError("Expected 10,000 defined correlations on this canonical fixture")
    expected = reference.to_pandas()
    oracle_error = compare_values(expected.r2.to_numpy(), exact)
    # Also store the independently evaluated exact-rational R² rounded to binary64.
    feather.write_feather(reference.append_column("r2_exact", pa.array(exact)), oracle_stage, compression="uncompressed")
    oracle_stage.replace(oracle_path)
    setup["pandas_frame_ms"], frame = timed(lambda: source.to_pandas(categories=["id2"]))
    del source, reference
    if (not isinstance(frame.id2.dtype, pd.CategoricalDtype) or len(frame.id2.cat.categories) != 100
            or frame.id2.cat.codes.dtype != "int8" or any(frame[k].dtype != "int32" for k in INPUT[1:])):
        raise AssertionError("Expected one 100-category int8 code and three int32 columns")
    report = {
        "query": "q9", "tier": args.tier, "started_at_utc": started_at, "input": str(path),
        "input_sha256": prior["input_sha256"], "input_rows": len(frame), "input_dtypes": dict(frame.dtypes.astype(str)),
        "category_code_dtype": str(frame.id2.cat.codes.dtype), "integer_measure_bounds": limits,
        "prior_input_receipt": str(prior_path.relative_to(ROOT)), "prior_input_receipt_sha256": sha256(prior_path),
        "output_rows": len(expected), "polars_reference": oracle_path.name, "reference_sha256": sha256(oracle_path),
        "reference_check": {"polars_vs_exact_rational": oracle_error, "exact_zero_r2_groups": int(np.sum(exact == 0)),
                            "smallest_positive_r2": float(exact[exact > 0].min()),
                            "absolute_r_tolerance": CORR_ATOL, "relative_r_tolerance": CORR_RTOL},
        "polars": pl.__version__, "polars_oracle_threads": pl.thread_pool_size(), **versions, "platform": platform.platform(),
        "python_source": python_identity(ROOT), "harness_sha256": sha256(Path(__file__)), "library": str(library),
        "library_sha256": sha256(library), "build": build_info(library), "candidate_symbol": SYMBOL,
        "memory_limit_setting": os.getenv("MA_MEMORY_LIMIT"), "pyarrow_threads": pa.cpu_count(), "duckdb_threads": THREADS,
        "seed": args.seed, "cycles": args.cycles, "setup": setup, "duckdb_sql": SQL,
        "timing": {"metal": "Public group_corr_squared on pandas with native snapshots and pandas output",
                   "duckdb": "Registered PANDAS_SCAN, native corr(v1,v2) squared, then .df()",
                   "pyarrow": "Table.from_pandas, zero-copy 32K batches, Acero streaming integer products and one hash aggregation, centered moments and to_pandas()"},
        "warmups": {}, "rounds": [],
    }

    def save():
        stage.write_text(json.dumps(report, indent=2) + "\n")

    setup["duckdb_connect_ms"], con = timed(lambda: duckdb.connect(":memory:", config={"threads": str(THREADS)}))
    try:
        setup["duckdb_register_ms"], _ = timed(lambda: con.register("h2o_q9", frame))
        plan = "\n".join(row[1] for row in con.execute("EXPLAIN " + SQL).fetchall())
        if con.execute("SELECT current_setting('threads')").fetchone()[0] != THREADS or "PANDAS_SCAN" not in plan:
            raise AssertionError("Expected 20-thread DuckDB query on the registered pandas frame")
        report["duckdb_plan"] = plan
        calls = {"metal": lambda: ma.group_corr_squared(frame, KEYS, "v1", "v2", result_name="r2",
                                                        execution="gpu", output="pandas"),
                 "duckdb": lambda: con.execute(SQL).df(), "pyarrow": lambda: arrow_query(frame)}
        save()
        for name, call in calls.items():
            if name == "metal":
                with patch("metal_arrow._correlation._segmented_correlation", side_effect=AssertionError("unexpected fallback")):
                    report["warmups"][name] = sample(name, call, ctx, expected, exact, len(frame))
            else:
                report["warmups"][name] = sample(name, call, ctx, expected, exact, len(frame))
            print(f"warm-up {name}: {report['warmups'][name]['ms']:.2f} ms", flush=True)
            save()
        for order in orders(args.cycles, args.seed, calls):
            data = {}
            report["rounds"].append({"order": order, "arms": data})
            for name in order:
                data[name] = sample(name, calls[name], ctx, expected, exact, len(frame))
                if name == "metal":
                    warm = report["warmups"][name]["counters"]
                    if any(data[name]["counters"][k] != warm[k] for k in ("gpu_operations", "gpu_command_buffers", "gpu_dispatches")):
                        raise AssertionError("Timed GPU route differs from its guarded warm-up")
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
