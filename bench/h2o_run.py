"""Measure resident H2O group-by queries and compare their complete outputs.

First run --engine polars to save an independent reference in --scratch, then
run each remaining engine against the same input and scratch directory. Raw
results are written after each verified query. See the run report for commands.
"""
import argparse
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.feather as feather

QUERIES = ("q1", "q2", "q3", "q4", "q5", "q7", "q8", "q10")
ENGINES = ("polars", "metal", "metal-cpu", "duckdb", "pyarrow", "pandas", "data.table")
KEYS = {
    "q1": ["id1"], "q2": ["id1", "id2"], "q3": ["id3"], "q4": ["id4"],
    "q5": ["id6"], "q7": ["id3"], "q8": ["id6"], "q10": [f"id{i}" for i in range(1, 7)],
}
FLOAT_MEASURES = {"q3": {"v3"}, "q4": {"v1", "v2", "v3"}, "q5": {"v3"},
                  "q8": {"v3"}, "q10": {"v3"}}


def canonical(table, query):
    """Sort all rows, decoding categorical keys so code assignments can differ."""
    fields = {}
    for name in table.column_names:
        target = pa.int64()
        if name in ("id1", "id2", "id3"):
            target = pa.string()
        elif name in FLOAT_MEASURES.get(query, set()):
            target = pa.float64()
        fields[name] = pc.cast(table[name], target, safe=True)
    if any(col.null_count for col in fields.values()):
        raise ValueError("unexpected null in default no-null fixture results")
    keys = KEYS[query]
    if query == "q8":
        keys = keys + ["v3"]  # order within a group is irrelevant, multiplicity matters
    return pa.table(fields).sort_by([(name, "ascending") for name in keys])


def verify(table, query, reference_file, create_reference):
    actual = canonical(table, query)
    if create_reference:
        feather.write_feather(actual, reference_file, compression="uncompressed")
        return {"reference": True, "rows": actual.num_rows, "columns": actual.column_names}
    expected = feather.read_table(reference_file, memory_map=True)
    if actual.schema != expected.schema or actual.shape != expected.shape:
        raise AssertionError(f"output differs: {actual.schema} {actual.shape} vs {expected.schema} {expected.shape}")
    errors = {}
    for name in expected.column_names:
        a, b = actual[name], expected[name]
        if pa.types.is_floating(a.type) and query != "q8":
            aa, bb = a.to_numpy(), b.to_numpy()
            np.testing.assert_allclose(aa, bb, rtol=1e-11, atol=1e-11, equal_nan=False)
            errors[name] = float(np.max(np.abs(aa - bb), initial=0))
        elif not a.equals(b):
            raise AssertionError(f"{query} {name} differs from Polars reference")
    return {"matches": "polars", "rows": actual.num_rows, "columns": actual.column_names,
            "max_abs_float_error": errors}


def timed(call):
    start = time.perf_counter_ns()
    result = call()
    return (time.perf_counter_ns() - start) / 1e6, result


def measure(call, repeat, counters=None):
    warmup, answer = timed(call)
    del answer
    samples, dispatches = [], []
    for i in range(repeat):
        gc.collect()
        before = counters() if counters else {}
        elapsed, answer = timed(call)
        samples.append(elapsed)
        if counters:
            after = counters()
            delta = {k: after[k] - v for k, v in before.items()}
            if delta["gpu_dispatches"] <= 0:
                raise AssertionError("Metal query dispatched no kernels")
            dispatches.append(delta)
        if i + 1 != repeat:
            del answer
    row = {"warmup_ms": warmup, "samples_ms": samples}
    if dispatches:
        row["metal_counters_per_sample"] = dispatches
    return row, answer


def run_one(args, table, query, metal):
    if args.engine == "data.table":
        raw = args.scratch / f"{args.input.stem}-{query}-r-output.csv"
        cmd = ["Rscript", "--vanilla", str(Path(__file__).with_name("h2o_dt.R")),
               str(args.input.with_suffix(".csv")), query, str(args.repeat), str(raw)]
        proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, check=True)
        row = json.loads(proc.stdout.strip().splitlines()[-1])
        result = csv.read_csv(raw)
        raw.unlink()
    elif metal is not None:
        counter = metal.counters if args.engine == "metal" else None
        row, result = measure(lambda: metal.run(query), args.repeat, counter)
    else:
        from bench.h2o_peers import prepare_peer, peer_to_arrow
        setup, call = timed(lambda: prepare_peer(args.engine, table, query))
        row, native = measure(call, args.repeat)
        result = peer_to_arrow(args.engine, native, query)
        row["adapter_setup_ms"] = setup
    reference = args.scratch / f"{args.input.stem}-{query}-polars.feather"
    row["validation"] = verify(result, query, reference, args.engine == "polars")
    row["median_ms"] = statistics.median(row["samples_ms"])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=ENGINES, required=True)
    parser.add_argument("--input", type=Path, required=True, help="Feather table with source CSV beside it")
    parser.add_argument("--queries", nargs="+", choices=QUERIES, default=QUERIES)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="per-engine JSON destination")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    args.scratch.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table = feather.read_table(args.input, memory_map=True)
    info = {"engine": args.engine, "dataset": args.input.name, "input_rows": table.num_rows,
            "python": platform.python_version(), "os": platform.platform(), "cpu_count": os.cpu_count(),
            "packages": {k: importlib.metadata.version(k) for k in ("pandas", "numpy", "pyarrow", "polars", "duckdb")},
            "results": {}}
    if args.engine == "polars":
        import polars as pl
        info["threads"] = pl.thread_pool_size()
    if args.engine == "pyarrow":
        info["threads"] = pa.cpu_count()
    if args.engine == "duckdb":
        import duckdb
        info["threads"] = duckdb.sql("SELECT current_setting('threads')").fetchall()[0][0]
    metal = None
    if args.engine in ("metal", "metal-cpu"):
        from bench.h2o_metal import MetalGroupby
        execution = "gpu" if args.engine == "metal" else "cpu"
        info["adapter_setup_ms"], metal = timed(lambda: MetalGroupby(table, execution))
    try:
        for query in args.queries:
            row = run_one(args, table, query, metal)
            info["results"][query] = row
            print(f"{args.engine:10s} {query:3s} {row['median_ms']:10.2f} ms   {row['validation']['rows']:,} rows", flush=True)
            tmp = args.out.with_suffix(".partial")
            tmp.write_text(json.dumps(info, indent=2) + "\n")
            tmp.replace(args.out)
            gc.collect()
    finally:
        if metal:
            metal.close()


if __name__ == "__main__":
    main()
