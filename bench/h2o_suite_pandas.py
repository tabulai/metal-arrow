"""Paired H2O group-by replay: eight supported queries, pandas input through pandas output.

Run one query and input size per process. Every arm sees the same projected
categorical/numeric frame. Old and current public functions own independent
native contexts. On queries without an old public function the baseline runs
the archived raw-buffer MetalGroupby composition, including input import.
"""
import argparse
import ctypes as c
import gc
import importlib.util
import json
import os
from pathlib import Path
import platform
from statistics import median

import duckdb
import metal_arrow as ma
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather

from bench.h2o_arrow_top_two import grouped_top_two
from bench.h2o_group_sum_replay import loaded_library
from bench.h2o_input import sha256
from bench.h2o_peers import KEYS
from bench.h2o_q7_from_pandas import matched_file, queries as q7_calls
from bench.h2o_q7_import_paired import ARMS, ROOT, load_baseline, python_identity
from bench.h2o_q8_paired import schedule
from bench.h2o_run import timed

BASE = "540fdc2bcd5f1fb0f7f5c2711a73eb98e721ca89"
FUSED_BASE = "cca2cc25c9535828c6210bb78ebdf6ca03eae3b0"
FULL_SUITE = ROOT / "bench/results/h2o-full-pandas-m1-ultra-2026-11-06"
PRIOR = ROOT / "bench/results/h2o-q2-q8-pandas-m1-ultra-2026-11-06"
SPECIAL = ("q2", "q7", "q8")
AGGS = {
    "q1": {"v1": ("v1", "sum")},
    "q2": {"v1": ("v1", "sum")},
    "q3": {"v1": ("v1", "sum"), "v3": ("v3", "mean")},
    "q4": {k: (k, "mean") for k in ("v1", "v2", "v3")},
    "q5": {k: (k, "sum") for k in ("v1", "v2", "v3")},
    "q7": {"range_v1_v2": ("v1", "max")},  # specialized expression also consumes v2
    "q8": {"v3": ("v3", "top2")},
    "q10": {"v3": ("v3", "sum"), "count": ("v3", "size")},
}
SQL_AGG = {"sum": "sum", "mean": "avg", "size": "count"}
CAT = ("id1", "id2", "id3")


def columns(query):
    names = KEYS[query] + [name for name, _ in AGGS[query].values()]
    return list(dict.fromkeys(names + (["v2"] if query == "q7" else [])))


def duck_sql(query):
    if query == "q7":
        aggregates = ["CAST(max(v1) AS BIGINT) - min(v2) AS range_v1_v2"]
    elif query == "q8":
        aggregates = ["unnest(max(v3, 2)) AS v3"]
    else:
        aggregates = []
        for out, (source, op) in AGGS[query].items():
            fn = SQL_AGG[op]
            expr = f"{fn}({'*' if op == 'size' else source})"
            if op == "sum" and source != "v3":
                expr = f"CAST({expr} AS BIGINT)"
            aggregates.append(f"{expr} AS {out}")
    keys = ", ".join(KEYS[query])
    where = " WHERE v3 IS NOT NULL" if query == "q8" else ""
    return f"SELECT {keys}, {', '.join(aggregates)} FROM h2o{where} GROUP BY {keys}"


def arrow_call(query, frame):
    if query == "q7":
        return q7_calls(frame, None)["pyarrow"]
    groups = KEYS[query]
    operations = [([], "count_all") if op == "size" else (source, op) for source, op in AGGS[query].values()]
    def run():
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if query == "q8":
            return grouped_top_two(table).to_pandas()
        result = table.group_by(groups).aggregate(operations)
        return result.rename_columns(groups + list(AGGS[query])).to_pandas()
    return run


def public_call(pkg, query, frame):
    options = {"execution": "gpu", "output": "pandas"}
    keys = KEYS[query]
    if query in ("q1", "q2"):
        by = keys[0] if query == "q1" else list(keys)
        return lambda: pkg.group_sum(frame, by, "v1", **options)
    if query == "q7":
        return lambda: pkg.group_max_minus_min(frame, "id3", "v1", "v2", result_name="range_v1_v2", **options)
    if query == "q8":
        return lambda: pkg.group_top_two(frame, "id6", "v3", **options)
    by = keys[0] if len(keys) == 1 else list(keys)
    return lambda: pkg.group_aggregate(frame, by, AGGS[query], **options)


def historical_adapter(root, library, ctx, frame, query):
    # Load the archive's query code, verify its imported raw ctypes binding,
    # and bind the actual native library before creating the shared GPU context.
    os.environ["MA_S1_LIBRARY"] = str(library)
    path = root / "bench/h2o_metal.py"
    spec = importlib.util.spec_from_file_location("h2o_suite_legacy", path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    abi_path = root / "bench/s1/gpu_primitives.py"
    if sha256(Path(old.abi.__file__)) != sha256(abi_path):
        raise ValueError("Historical raw-buffer ABI source mismatch")
    lib = old.load()
    if loaded_library(lib.ma_cpu_sort_pairs) != library:
        raise ValueError("Old sort loaded the wrong native image")
    adapter = old.MetalGroupby.__new__(old.MetalGroupby)
    adapter.native, adapter.ctx, adapter.lib, adapter.mode = ctx, ctx.handle, lib, old.abi.GPU
    adapter.columns, adapter.dictionaries = {}, {}
    names = columns(query)
    snapshot_bytes = len(frame) * sum(8 if k == "v3" else 4 for k in names)

    def run():
        # Same type checks, raw uploads and key widths as the archived
        # constructor. Project away unused columns, and keep context creation
        # outside all engines' timers. run() below is the unmodified old query.
        source = pa.Table.from_pandas(frame, preserve_index=False)
        try:
            for name in names:
                chunks = source[name]
                col = chunks.chunk(0) if chunks.num_chunks == 1 else chunks.combine_chunks()
                if col.null_count:
                    raise ValueError("Historical H2O raw buffers require the no-NA fixture")
                if name in CAT:
                    col = col if pa.types.is_dictionary(col.type) else col.dictionary_encode()
                    adapter.dictionaries[name] = col.dictionary
                    col = col.indices
                values = col.to_numpy(zero_copy_only=True)
                if name == "v3":
                    if values.dtype != np.float64 or not np.isfinite(values).all() or np.signbit(values).any():
                        raise ValueError("Historical v3 must be finite, nonnegative float64")
                else:
                    if values.dtype.kind not in "iu" or values.min(initial=0) < 0 or values.max(initial=0) > 2**31 - 1:
                        raise ValueError(f"Expected nonnegative int32 range: {name}")
                    values = values.astype(np.int32, copy=False)
                adapter.columns[name] = adapter.upload(values)
            return adapter.run(query).to_pandas()
        finally:
            adapter.columns.clear()
            adapter.dictionaries.clear()

    return run, {"file_sha256": sha256(path), "abi_sha256": sha256(abi_path), "input_snapshot_bytes": snapshot_bytes}


def validate_types(answer, query):
    keys = KEYS[query]
    if not isinstance(answer, pd.DataFrame) or list(answer.columns) != keys + list(AGGS[query]):
        raise AssertionError(f"Expected materialized pandas keys and outputs for {query}")
    if not isinstance(answer.index, pd.RangeIndex):
        raise AssertionError("Expected a fresh RangeIndex")
    for key in keys:
        dtype = answer[key].dtype
        if not (isinstance(dtype, pd.CategoricalDtype) if key in CAT else dtype == "int32"):
            raise AssertionError(f"Unexpected result key type for {key}: {dtype}")
    for name, (source, op) in AGGS[query].items():
        floating = op == "mean" or source == "v3" and op != "size"
        want = "float64" if floating else "int64"
        if answer[name].dtype != want:
            raise AssertionError(f"Unexpected {query} {name} dtype {answer[name].dtype}, expected {want}")
    return {k: str(v) for k, v in answer.dtypes.items()}


def record(call, query, oracle, pkg=None, legacy=None):
    gc.collect()
    if pkg:
        ctx = pkg.get_context()
        before, imports = ctx.counters(), dict(pkg._residency.stats)
    elapsed, answer = timed(call)
    row = {"ms": elapsed}
    if pkg:
        counters = {k: v - before[k] for k, v in ctx.counters().items()}
        residency = {k: v - imports[k] for k, v in pkg._residency.stats.items()}
        if counters["gpu_operations"] < 1 or counters["gpu_dispatches"] < 1:
            raise AssertionError(f"Zero GPU work: {counters}")
        if not legacy and residency["unregistered_imports"] < 1:
            raise AssertionError("Expected fresh snapshots from the pandas source")
        info = pkg._ffi.MemoryInfo(c.sizeof(pkg._ffi.MemoryInfo), pkg._ffi.RUNTIME_ABI_VERSION)
        ctx.check(ctx.lib.ma_context_memory_info(ctx.handle, c.byref(info)))
        row.update(counters=counters, residency=residency, native_peak_bytes=info.peak_bytes,
                   input_snapshot_bytes=legacy["input_snapshot_bytes"] if legacy else residency["imported_bytes"])
    row["output_dtypes"] = validate_types(answer, query)
    row["validation"] = oracle.verify(answer)
    return row


def fused_q1_before(pkg, frame):
    # Reproduce the published Q1 fused ABI on its original int64 operands.
    # Prepare the categorical codes in this call, and restore the labels before
    # pandas materialization, as both end-to-end measurements require.
    source = pa.Table.from_pandas(frame, preserve_index=False)
    cat = source["id1"].chunk(0)
    if source["id1"].num_chunks != 1 or not pa.types.is_dictionary(cat.type):
        raise ValueError("Expected one projected categorical pandas column")
    native_inputs = pa.table({"id1": cat.indices.cast(pa.int64()), "v1": source["v1"].cast(pa.int64())})
    result = pkg.group_sum(native_inputs, "id1", "v1", execution="gpu")
    keys = pa.DictionaryArray.from_arrays(result["id1"].chunk(0), cat.dictionary)
    return pa.table({"id1": keys, "v1": result["v1"]}).to_pandas()


def main():
    from bench.h2o_suite_oracle import SuiteOracle
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", choices=("full-suite", "fused-q1-q4-q5"), default="full-suite")
    parser.add_argument("--query", choices=AGGS, required=True)
    parser.add_argument("--tier", choices=("10m", "100m"), required=True)
    parser.add_argument("--input", type=Path, help="Alternate location of the canonical H2O Feather file")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Override the usual Polars file or Q10 partition directory")
    parser.add_argument("--baseline-checkout", type=Path, required=True)
    parser.add_argument("--baseline-library", type=Path, required=True)
    parser.add_argument("--baseline-sha256", help="Digest of a verified baseline native rebuild")
    parser.add_argument("--library", type=Path, required=True, help="Candidate native dylib")
    parser.add_argument("--cycles", type=int, help="Four balanced rounds per cycle (full suite default 1, fused default 2)")
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    q = args.query
    fused = args.comparison == "fused-q1-q4-q5"
    if fused and q not in ("q1", "q4", "q5"):
        parser.error("The fused comparison covers Q1, Q4 and Q5")
    if args.cycles is None:
        args.cycles = 2 if fused else 1
    if args.cycles < 1:
        parser.error("Cycles must be positive")
    receipt_path = (FULL_SUITE / f"{q}-{args.tier}.json" if fused
                    else PRIOR / f"pandas305-q2-{args.tier}.json")
    receipt = json.loads(receipt_path.read_text())
    if fused:
        for key, actual in (("pyarrow", pa.__version__), ("duckdb", duckdb.__version__),
                            ("pandas", pd.__version__), ("numpy", np.__version__)):
            if actual != receipt[key]:
                raise ValueError(f"{key} version differs from full-suite receipt: {actual} vs {receipt[key]}")
        if receipt["query"] != q or receipt["tier"] != args.tier or not receipt.get("median_ms"):
            raise ValueError("Expected the completed matching full-suite result")
    source = Path(receipt["input"])
    path = matched_file(args.input or source, receipt["input_sha256"])
    stem = f"{source.stem}-{q}-polars"
    ref = (args.reference or args.scratch / (stem if q == "q10" else stem + ".feather")).resolve(strict=True)
    ref_digest_file = ref / "manifest.json" if ref.is_dir() else ref
    if fused:
        matched_file(ref_digest_file, receipt["reference_sha256"])
    archived_library = receipt["candidate_library_sha256" if fused else "library_sha256"]
    baseline_lib = matched_file(args.baseline_library, args.baseline_sha256 or archived_library)
    candidate_lib = args.library.resolve(strict=True)
    baseline = args.baseline_checkout.resolve(strict=True)
    identity = {"before": python_identity(baseline), "candidate": python_identity(ROOT)}
    before_source = identity["before"]
    revision = FUSED_BASE if fused else BASE
    if (before_source["commit"] != revision or before_source["source_status"] or
            before_source["python_sha256"] != receipt["python_sources"]["candidate"]["python_sha256"]):
        raise ValueError(f"Baseline Python source differs from the {revision[:7]} benchmark checkout")
    if Path(ma.__file__).resolve().parent != ROOT / "python/metal_arrow":
        raise ValueError("Set PYTHONPATH to the candidate checkout's python directory")
    before = load_baseline(baseline)
    stage = args.out.with_suffix(".partial")
    if {stage.resolve(), args.out.resolve()} & {path, ref_digest_file, baseline_lib, candidate_lib, receipt_path}:
        parser.error("Choose an output path separate from the source evidence")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    setup = {}
    pa.set_cpu_count(20)
    pkgs = {"before": before, "candidate": ma}
    for arm, lib in (("before", baseline_lib), ("candidate", candidate_lib)):
        os.environ["MA_LIBRARY"] = str(lib)
        setup[arm + "_context_ms"], ctx = timed(pkgs[arm].get_context)
        if not ctx.metal or loaded_library(ctx.lib.ma_chunked_group_sum_i64) != lib:
            raise RuntimeError(f"{arm} did not create a context on the selected Metal library")
    if before.get_context().handle == ma.get_context().handle:
        raise RuntimeError("Expected isolated native contexts")
    if fused:
        symbol = "ma_chunked_group_sum_codes_i32" if q == "q1" else "ma_group_reduce_i32x2_f64"
        if hasattr(before.get_context().lib, symbol):
            raise ValueError(f"Baseline library already provides candidate symbol {symbol}")
        native = getattr(ma.get_context().lib, symbol)
        if not native.argtypes or loaded_library(native) != candidate_lib:
            raise ValueError(f"Candidate binding for {symbol} does not resolve to the selected dylib")
    setup["oracle_ms"], oracle = timed(lambda: SuiteOracle(q, ref))
    names = columns(q)
    setup["read_feather_ms"], table = timed(lambda: feather.read_table(path, columns=names, memory_map=True))
    cats = [k for k in names if k in CAT]
    setup["frame_ms"], frame = timed(lambda: table.to_pandas(categories=cats))
    del table
    if len(frame) != receipt["input_rows"]:
        raise ValueError("Unexpected fixture size")
    for name in names:
        if name in CAT:
            valid = isinstance(frame[name].dtype, pd.CategoricalDtype)
        else:
            valid = frame[name].dtype == ("float64" if name == "v3" else "int32")
        if not valid:
            raise ValueError(f"Unexpected input dtype for {name}: {frame[name].dtype}")
    legacy = None
    if fused or q in SPECIAL:
        old, route = public_call(before, q, frame), "previous public pandas API"
    elif q == "q1":
        old, route = lambda: fused_q1_before(before, frame), "previous fused int64 grouped sum plus categorical adapters"
    else:
        from bench.h2o_q7_import_paired import git
        for filename in ("bench/h2o_metal.py", "bench/s1/gpu_primitives.py"):
            if git(baseline, "status", "--short", "--", filename):
                raise ValueError(f"Modified historical source: {filename}")
        old, legacy = historical_adapter(baseline, baseline_lib, before.get_context(), frame, q)
        route = "previous raw-buffer MetalGroupby composition on projected columns"
    sql = duck_sql(q)
    setup["duckdb_connect_ms"], con = timed(lambda: duckdb.connect(":memory:", config={"threads": "20"}))
    try:
        setup["duckdb_register_ms"], _ = timed(lambda: con.register("h2o", frame))
        threads = con.execute("SELECT current_setting('threads')").fetchone()[0]
        plan = "\n".join(r[1] for r in con.execute("EXPLAIN " + sql).fetchall())
        if threads != 20 or "PANDAS_SCAN" not in plan:
            raise ValueError("Expected a 20-thread DuckDB pandas scan")
        calls = {"before": old, "candidate": public_call(ma, q, frame),
                 "duckdb": lambda: con.execute(sql).df(), "pyarrow": arrow_call(q, frame)}
        report = {"query": q, "tier": args.tier, "input": str(path), "input_sha256": receipt["input_sha256"],
                  "input_rows": len(frame), "output_rows": oracle.rows, "columns": names, "polars_reference": str(ref),
                  "reference_sha256": sha256(ref_digest_file), "reference_digest_file": ref_digest_file.name,
                  "python_sources": identity, "baseline_library": str(baseline_lib), "baseline_library_sha256": sha256(baseline_lib),
                  "candidate_library": str(candidate_lib), "candidate_library_sha256": sha256(candidate_lib),
                  "harness_sha256": sha256(Path(__file__)), "oracle_source_sha256": sha256(Path(__file__).with_name("h2o_suite_oracle.py")),
                  "baseline_route": route, "legacy": legacy, "python": platform.python_version(), "platform": platform.platform(),
                  "numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pa.__version__, "duckdb": duckdb.__version__,
                  "pyarrow_threads": pa.cpu_count(), "duckdb_threads": threads, "duckdb_sql": sql, "duckdb_plan": plan,
                  "input_dtypes": {k: str(v) for k, v in frame.dtypes.items()},
                  "categorical_code_width": {k: str(frame[k].cat.codes.dtype) for k in cats},
                  "memory_limit_setting": os.environ.get("MA_MEMORY_LIMIT"), "seed": args.seed, "cycles": args.cycles,
                  "setup": setup, "warmups": {}, "rounds": []}

        if fused:
            report.update(comparison=args.comparison, candidate_symbol=symbol, prior_result=str(receipt_path.relative_to(ROOT)),
                          prior_result_sha256=sha256(receipt_path), baseline_digest_override=args.baseline_sha256 is not None)
            if oracle.rows != receipt["output_rows"]:
                raise ValueError("Oracle row count differs from the prior result")

        def save():
            stage.write_text(json.dumps(report, indent=2) + "\n")

        def measure(arm):
            sample = record(calls[arm], q, oracle, pkgs.get(arm), legacy if arm == "before" else None)
            if fused and arm == "candidate" and sample["counters"]["gpu_operations"] != 1:
                raise AssertionError("Expected one fused native GPU operation")
            if fused and arm in pkgs:
                nbytes = len(frame) * (5 if q == "q1" else 20)
                if (sample["input_snapshot_bytes"] != nbytes or
                        sample["residency"]["unregistered_imports"] != len(names)):
                    raise AssertionError(f"{arm}: expected fresh snapshots of {len(names)} inputs totaling {nbytes} bytes")
            return sample

        save()
        for arm in calls:
            report["warmups"][arm] = measure(arm)
            print(f"warm-up {arm}: {report['warmups'][arm]['ms']:.2f} ms", flush=True)
            save()
        for pattern in schedule(args.cycles, args.seed):
            order = [ARMS[a] for a in pattern]
            rows = {}
            report["rounds"].append({"order": order, "arms": rows})
            for arm in order:
                rows[arm] = measure(arm)
                save()
            print("  ".join(f"{a} {rows[a]['ms']:.2f} ms" for a in order), flush=True)
        report["median_ms"] = {a: median(r["arms"][a]["ms"] for r in report["rounds"]) for a in calls}
        save()
        stage.replace(args.out)
        print(json.dumps(report["median_ms"]), flush=True)
    finally:
        con.close()


if __name__ == "__main__":
    main()
