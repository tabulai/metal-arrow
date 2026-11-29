"""Compare Q7 from the same pandas frame through eager pandas output.

The archived and optimized Python packages run in separate module namespaces
with independent Metal contexts and explicitly selected native binaries. The baseline
uses the public Arrow result with to_pandas(); the candidate requests pandas
output directly. DuckDB and PyArrow reuse the original pandas-input queries.
"""
import argparse
import cProfile
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import pstats
from statistics import median
import subprocess
import sys

import duckdb
import metal_arrow as ma
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather

from bench.h2o_group_sum_replay import loaded_library, require_symbols
from bench.h2o_input import sha256
from bench.h2o_q7_from_pandas import SQL, matched_file, queries
from bench.h2o_q7_paired import COLS, DIFF, FUSED
from bench.h2o_q8_paired import schedule
from bench.h2o_run import canonical, timed

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "a0a48e6f532499a33f4f90266ced7f2ac4d91b6f"
ARMS = {"sort": "before", "direct": "candidate", "duckdb": "duckdb", "pyarrow": "pyarrow"}


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def python_identity(root, baseline=False):
    package = root / "python/metal_arrow"
    commit = git(root, "rev-parse", "HEAD")
    files = sorted(package.rglob("*.py"))
    # Include untracked candidate Python inputs in the digest. For the baseline,
    # require exactly the archived file set and compare each source to its blob.
    if baseline:
        tracked = git(root, "ls-tree", "-r", "--name-only", BASELINE, "--", "python/metal_arrow").splitlines()
        expected = sorted(p for p in tracked if p.endswith(".py"))
        if commit != BASELINE or [str(p.relative_to(root)) for p in files] != expected:
            raise ValueError(f"Expected the exact Python package from {BASELINE}")
    digest = hashlib.sha256()
    for path in files:
        name = str(path.relative_to(root))
        data = path.read_bytes()
        if baseline and data != subprocess.check_output(["git", "-C", str(root), "show", f"{BASELINE}:{name}"]):
            raise ValueError(f"Baseline Python source differs from the archived blob: {name}")
        digest.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    return {"checkout": str(root), "commit": commit, "python_files": len(files), "python_sha256": digest.hexdigest(),
            "source_status": git(root, "status", "--short", "--untracked-files=all", "--", "python/metal_arrow")}


def load_baseline(root):
    package = root / "python/metal_arrow"
    name = "metal_arrow_before"
    spec = importlib.util.spec_from_file_location(name, package / "__init__.py", submodule_search_locations=[str(package)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    for attr in ("_context", "_residency", "_ffi", "relational"):
        sub = getattr(module, attr)
        if sub is getattr(ma, attr) or Path(sub.__file__).resolve().parent != package:
            raise RuntimeError(f"Baseline submodule {attr} was not isolated")
    return module


def check_frame(result, expected):
    if (not isinstance(result, pd.DataFrame) or list(result.columns) != ["id3", DIFF]
            or not isinstance(result["id3"].dtype, pd.CategoricalDtype) or str(result[DIFF].dtype) != "int64"
            or not result.index.equals(pd.RangeIndex(len(result)))):
        raise AssertionError("Expected an eager pandas frame with categorical id3 and int64 differences")
    actual = pa.Table.from_pandas(result, preserve_index=False)
    if not canonical(actual, "q7").equals(expected):
        raise AssertionError("Output differs from the full Polars oracle")
    return {"matches": "polars", "rows": len(result), "key_dtype": str(result.id3.dtype), "difference_dtype": "int64"}


def sample(call, expected, module=None, profile=False):
    gc.collect()
    if module:
        ctx = module.get_context()
        before, imports = ctx.counters(), dict(module._residency.stats)
    if profile:
        profiler = cProfile.Profile()
        ms, result = timed(lambda: profiler.runcall(call))
    else:
        ms, result = timed(call)
    row = {"ms": ms}
    if module:
        counters = {k: v - before[k] for k, v in ctx.counters().items()}
        residency = {k: v - imports[k] for k, v in module._residency.stats.items()}
        if counters["gpu_operations"] != 1 or counters["gpu_dispatches"] < 1:
            raise AssertionError(f"Expected one fused GPU operation: {counters}")
        row.update(counters=counters, residency=residency)
    row["validation"] = check_frame(result, expected)
    if profile:
        stats = pstats.Stats(profiler)
        entries = sorted(stats.stats.items(), key=lambda item: item[1][3], reverse=True)
        row["profile"] = {"total_seconds": stats.total_tt, "top_cumulative": [
            {"function": f"{Path(file).name}:{line}:{name}", "ncalls": calls, "self_s": own, "cumulative_s": cum}
            for (file, line, name), (_, calls, own, cum, _) in entries[:20]]}
        row["profile"]["import_array_ms"] = 1000 * sum(
            cum for (file, _, name), (_, _, _, cum, _) in entries
            if Path(file).name == "_context.py" and name == "import_array")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True, help="Prior resident Q7 result, 10m.json or 100m.json")
    parser.add_argument("--scratch", type=Path, required=True, help="Directory holding canonical Polars oracle")
    parser.add_argument("--baseline-checkout", type=Path, required=True, help=f"Unmodified checkout of {BASELINE}")
    parser.add_argument("--baseline-library", type=Path, help="Alternate location of the archived native Q7 dylib")
    parser.add_argument("--baseline-sha256", help="Digest of a verified rebuild from the pinned baseline source")
    parser.add_argument("--library", type=Path, required=True, help="Candidate dylib")
    parser.add_argument("--allow-pandas-version-change", action="store_true",
                        help="Run all four arms with a different pandas than the archived primary input")
    parser.add_argument("--input", type=Path, help="Alternate location of the pinned Feather fixture")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cycles", type=int, default=2, help="Four balanced rounds per cycle")
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--arrow-output-repeats", type=int, default=0, help="Extra candidate default-output timings")
    parser.add_argument("--profile", action="store_true", help="Profile one extra full public call per Metal arm")
    args = parser.parse_args()
    if args.cycles < 1 or args.arrow_output_repeats < 0:
        parser.error("Cycles must be positive and repeats nonnegative")
    primary = json.loads(args.primary.read_text())
    if "median_ms" not in primary or not all(primary[k] == 20 for k in ("duckdb_threads", "pyarrow_threads")):
        raise ValueError("Expected completed 20-thread Q7 primary results")
    if (primary["pyarrow"], primary["duckdb"]) != (pa.__version__, duckdb.__version__):
        raise ValueError("DuckDB/PyArrow versions differ from the original Q7 comparison")
    original_pandas = primary["pandas_input"]["pandas"]
    if pd.__version__ != original_pandas and not args.allow_pandas_version_change:
        raise ValueError("Pass --allow-pandas-version-change for a new same-interpreter comparison")
    source = Path(primary["input"])
    path = matched_file(args.input or source, primary["input_sha256"])
    reference = matched_file(args.scratch / f"{source.stem}-q7-polars.feather", primary["polars_oracle_sha256"])
    original = primary["setup"]["direct"]
    baseline_library = matched_file(args.baseline_library or Path(original["library"]),
                                    args.baseline_sha256 or original["library_sha256"])
    library = args.library.resolve(strict=True)
    libraries = {"before": baseline_library, "candidate": library}
    staging = args.out.with_suffix(".partial")
    if {staging.resolve(), args.out.resolve()} & {args.primary.resolve(), path, reference, library, baseline_library}:
        parser.error("Choose an output file separate from the original evidence")
    if Path(ma.__file__).resolve().parent != ROOT / "python/metal_arrow":
        raise RuntimeError("Set PYTHONPATH to the candidate checkout's python directory")
    baseline_root = args.baseline_checkout.resolve(strict=True)
    sources = {"before": python_identity(baseline_root, baseline=True), "candidate": python_identity(ROOT)}
    before_pkg = load_baseline(baseline_root)
    pa.set_cpu_count(20)
    packages = {"before": before_pkg, "candidate": ma}
    setup = {}
    for arm, pkg in packages.items():
        os.environ["MA_LIBRARY"] = str(libraries[arm])
        ms, ctx = timed(pkg.get_context)
        require_symbols(ctx.lib, [FUSED])
        if not ctx.metal or loaded_library(getattr(ctx.lib, FUSED)) != libraries[arm]:
            raise RuntimeError(f"{arm} did not load the pinned GPU image")
        setup[arm + "_context_ms"] = ms
    if ma.get_context().handle == before_pkg.get_context().handle:
        raise AssertionError("Baseline and candidate contexts must be distinct")
    expected = feather.read_table(reference, memory_map=True)
    setup["load_feather_ms"], table = timed(lambda: feather.read_table(path, columns=list(COLS), memory_map=True))
    setup["pandas_frame_ms"], frame = timed(lambda: table.to_pandas(categories=["id3"]))
    del table
    if (len(frame) != primary["input_rows"] or len(expected) != original["cardinality"]
            or not isinstance(frame.id3.dtype, pd.CategoricalDtype) or frame.id3.cat.codes.dtype != "int32"
            or len(frame.id3.cat.categories) != len(expected) or any(frame[k].dtype != "int32" for k in ("v1", "v2"))):
        raise ValueError("Unexpected fixture shape or pandas input types")
    report = {"query": "H2O Q7 paired pandas input and output, before and optimized",
              "primary": str(args.primary.resolve()), "primary_sha256": sha256(args.primary),
              "harness_sha256": sha256(Path(__file__)), "input": str(path), "input_rows": len(frame),
              "input_sha256": primary["input_sha256"], "output_rows": len(expected), "polars_oracle": str(reference),
              "polars_oracle_sha256": primary["polars_oracle_sha256"], "library": str(library),
              "library_sha256": sha256(library), "baseline_library": str(baseline_library),
              "baseline_library_sha256": sha256(baseline_library), "python_sources": sources, "setup": setup,
              "original_pandas": original_pandas, "pandas_change_authorized": args.allow_pandas_version_change,
              "python": platform.python_version(), "platform": platform.platform(), "pandas": pd.__version__,
              "pyarrow": pa.__version__, "duckdb": duckdb.__version__, "pyarrow_threads": pa.cpu_count(),
              "input_dtypes": {k: str(t) for k, t in frame.dtypes.items()}, "category_codes_dtype": str(frame.id3.cat.codes.dtype),
              "seed": args.seed, "cycles": args.cycles, "warmups": {}, "rounds": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        staging.write_text(json.dumps(report, indent=2) + "\n")

    def record(arm, call, profile=False):
        row = sample(call, expected, packages.get(arm), profile)
        if arm in packages:
            stats = row["residency"]
            if stats["imported_bytes"] != 12 * len(frame) or stats["unregistered_imports"] != 3:
                raise AssertionError(f"{arm} must take three independent snapshots totaling 12 bytes per row: {stats}")
        return row

    kwargs = {"execution": "gpu", "result_name": DIFF}
    def baseline_call():
        return before_pkg.group_max_minus_min(frame, "id3", "v1", "v2", **kwargs).to_pandas()

    def candidate_call():
        return ma.group_max_minus_min(frame, "id3", "v1", "v2", output="pandas", **kwargs)

    def arrow_output_call():
        return ma.group_max_minus_min(frame, "id3", "v1", "v2", **kwargs).to_pandas()

    setup["duckdb_connect_ms"], con = timed(lambda: duckdb.connect(":memory:", config={"threads": "20"}))
    try:
        setup["duckdb_register_frame_ms"], _ = timed(lambda: con.register("q7_input", frame))
        report["duckdb_threads"] = con.execute("SELECT current_setting('threads')").fetchone()[0]
        setup["duckdb_plan"] = "\n".join(r[1] for r in con.execute("EXPLAIN " + SQL).fetchall())
        if report["duckdb_threads"] != 20 or "PANDAS_SCAN" not in setup["duckdb_plan"]:
            raise ValueError("Expected a 20-thread DuckDB pandas scan")
        setup["duckdb_sql"] = SQL
        peers = queries(frame, con)
        calls = {"before": baseline_call, "candidate": candidate_call, "duckdb": peers["duckdb"], "pyarrow": peers["pyarrow"]}
        for arm, call in calls.items():
            report["warmups"][arm] = record(arm, call)
            print(f"warm-up {arm}: {report['warmups'][arm]['ms']:.2f} ms", flush=True)
        save()
        for pattern in schedule(args.cycles, args.seed):
            order = [ARMS[a] for a in pattern]
            rows = {a: record(a, calls[a]) for a in order}
            report["rounds"].append({"order": order, "arms": rows})
            print("  ".join(f"{a} {rows[a]['ms']:.2f} ms" for a in order), flush=True)
            save()
        report["median_ms"] = {a: median(r["arms"][a]["ms"] for r in report["rounds"]) for a in calls}
        if args.arrow_output_repeats:
            warmup = record("candidate", arrow_output_call)
            rows = [record("candidate", arrow_output_call) for _ in range(args.arrow_output_repeats)]
            report["candidate_arrow_output"] = {"warmup": warmup, "samples": rows, "median_ms": median(r["ms"] for r in rows)}
        if args.profile:
            report["profiled_calls"] = {arm: record(arm, calls[arm], profile=True) for arm in packages}
        save()
        staging.replace(args.out)
    finally:
        con.close()
    print(json.dumps(report["median_ms"]), flush=True)


if __name__ == "__main__":
    main()
