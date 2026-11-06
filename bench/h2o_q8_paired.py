"""Resident H2O Q8: previous sort, direct top-two, DuckDB and PyArrow.

One cycle runs four rounds in a Williams design. Each arm occupies every
position once, and every ordered pair occurs once as adjacent arms within a
round. Inputs, native outputs and observations are validated outside timing.
"""
import argparse
from contextlib import ExitStack
import gc
import json
import os
from pathlib import Path
import platform
import random
import statistics

import duckdb
import metal_arrow as ma
from metal_arrow import _ffi as f, _residency, relational
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather

from bench.h2o_group_sum_replay import loaded_library, memory
from bench.h2o_input import sha256
from bench.h2o_peers import prepare_peer
from bench.h2o_q2_paired import open_context
from bench.h2o_run import canonical, timed


ARMS = ("sort", "direct", "duckdb", "pyarrow")
COLS = ("id6", "v3")
TOP = "ma_chunked_group_top2_positions_f64"
ROOT = Path(__file__).resolve().parents[1]


def schedule(cycles, seed):
    rng = random.Random(seed)
    for _ in range(cycles):
        treatments = list(ARMS)
        rng.shuffle(treatments)
        shifts = list(range(4))
        rng.shuffle(shifts)
        for shift in shifts:
            yield [treatments[(i + shift) % 4] for i in (0, 1, 3, 2)]


def contiguous(column):
    return column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()


def old_sort(table, ctx, library, resources):
    # gpu_primitives reads MA_S1_LIBRARY at import time. Verify the actual image
    # for both the contextual C ABI and this historical raw-buffer binding.
    os.environ["MA_S1_LIBRARY"] = str(library)
    from bench import h2o_metal as old

    class Q8Sort(old.MetalGroupby):
        def __init__(self):
            self.native, self.ctx, self.lib, self.mode = ctx, ctx.handle, old.load(), old.abi.GPU
            if loaded_library(self.lib.ma_cpu_sort_positions) != library:
                raise ValueError("Historical raw sort binding loaded a different library")
            self.columns = {}
            resources.callback(self.columns.clear)
            for name in COLS:
                self.columns[name] = self.upload(contiguous(table[name]).to_numpy(zero_copy_only=True))

    return Q8Sort().top_two


def direct_top_two(table, ctx, bound, resources):
    handles, copied = [], 0
    for name in COLS:
        chunks = pa.chunked_array([contiguous(table[name])])
        handle, nbytes = ctx.import_chunked(chunks)
        resources.callback(ctx.release, "chunked", handle)
        handles.append(handle)
        copied += nbytes
    schema = pa.schema([field.with_nullable(False) for field in table.schema])
    return lambda: relational._group_top_two(ctx, *handles, bound, f.GPU, len(table), schema), copied


def duck_query(table, threads, resources):
    con = duckdb.connect(":memory:", config={"threads": str(threads)})
    resources.callback(con.close)
    actual_threads = con.sql("SELECT current_setting('threads')").fetchall()[0][0]
    if actual_threads != threads:
        raise RuntimeError(f"DuckDB selected {actual_threads} threads")
    con.register("source", table)
    con.execute("CREATE TABLE x AS SELECT id6, v3 FROM source")
    con.unregister("source")

    def run():
        # Same resident SQL and result materialization as h2o_peers._duckdb.
        # Keep the answer table across calls; retain no previous relation or
        # Arrow result in Python, so repeated calls replace the committed table.
        con.execute("CREATE OR REPLACE TEMP TABLE answer AS "
                    "SELECT id6, unnest(max(v3, 2)) AS v3 FROM x WHERE v3 IS NOT NULL GROUP BY id6")
        return con.table("answer")

    return run, actual_threads


def check_result(result, expected):
    if tuple(result.column_names) != COLS or result["id6"].type != pa.int32() or result["v3"].type != pa.float64():
        raise AssertionError(f"Unexpected Q8 schema: {result.schema}")
    # The shared Q8 canonicalization sorts by both id6 and v3. Arrow equality
    # checks the complete key/value multiset including multiplicity.
    actual = canonical(result, "q8")
    if not actual.equals(expected):
        raise AssertionError(f"Q8 output differs from Polars oracle ({len(actual):,} vs {len(expected):,} rows)")
    return {"matches": "polars", "rows": len(result), "logical_output_bytes": result.nbytes}


def recorded_call(arm, call, contexts, expected):
    gc.collect()
    ctx = contexts.get(arm)
    before = ctx.counters() if ctx else {}
    elapsed, result = timed(call)
    row = {"ms": elapsed}
    if ctx:
        counters = {k: v - before[k] for k, v in ctx.counters().items()}
        if counters["gpu_operations"] < 1 or counters["gpu_dispatches"] < 1:
            raise AssertionError(f"{arm} omitted GPU execution")
        row["counters"] = counters
        row["native_memory_with_result"] = memory(ctx)
    if arm == "duckdb":
        row["arrow_export_ms"], result = timed(result.to_arrow_table)
    row["validation"] = check_result(result, expected)
    return row


def pandas_diagnostic(table, expected, library, repeats):
    if not repeats:
        return None
    import pandas as pd
    frame_setup, frame = timed(table.to_pandas)
    ctx_ms, ctx = timed(ma.get_context)
    if not ctx.metal or loaded_library(getattr(ctx.lib, TOP)) != library:
        raise RuntimeError("Public Q8 API must run on the candidate Metal library")
    data = {"pandas": pd.__version__, "frame_setup_ms": frame_setup, "context_setup_ms": ctx_ms,
            "input_dtypes": {k: str(t) for k, t in frame.dtypes.items()}, "samples": []}
    for n in range(repeats + 1):
        gc.collect()
        before, imports = ctx.counters(), dict(_residency.stats)
        ms, answer = timed(lambda: ma.group_top_two(frame, "id6", "v3", execution="gpu").to_pandas())
        counters = {k: v - before[k] for k, v in ctx.counters().items()}
        if counters["gpu_operations"] < 1 or counters["gpu_dispatches"] < 1:
            raise AssertionError("No GPU work in pandas diagnostic")
        row = {"ms": ms, "counters": counters, "residency": {k: v - imports[k] for k, v in _residency.stats.items()},
               "validation": check_result(pa.Table.from_pandas(answer, preserve_index=False), expected)}
        if n == 0:
            data["warmup"] = row
        else:
            data["samples"].append(row)
        del answer
    data["median_ms"] = statistics.median(r["ms"] for r in data["samples"])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True, help="Existing full Q8 Polars reference directory")
    parser.add_argument("--baseline-library", type=Path, required=True)
    parser.add_argument("--baseline-sha256", help="Override archived de83e26 native digest if rebuilt from source")
    parser.add_argument("--library", type=Path, required=True, help="Candidate dylib")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cardinality", type=int, help="Exclusive bound; canonical generator uses rows // 100 + 1")
    parser.add_argument("--cycles", type=int, default=1, help="Four balanced rounds per cycle")
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--pandas-repeats", type=int, default=0, help="Additional timed public calls after native rounds")
    args = parser.parse_args()
    if args.cycles < 1 or args.pandas_repeats < 0:
        parser.error("Cycles must be positive and pandas repeats nonnegative")
    library, baseline = args.library.resolve(strict=True), args.baseline_library.resolve(strict=True)
    os.environ["MA_LIBRARY"] = str(library)
    pa.set_cpu_count(20)
    reference = args.scratch / f"{args.input.stem}-q8-polars.feather"
    expected = feather.read_table(reference, memory_map=True)
    load_ms, table = timed(lambda: feather.read_table(args.input, columns=list(COLS), memory_map=True))
    bound = args.cardinality if args.cardinality is not None else len(table) // 100 + 1
    if not 1 <= bound <= 2**20 or table["id6"].type != pa.int32() or table["v3"].type != pa.float64():
        raise ValueError("Invalid H2O Q8 input types or dense-key bound")
    # The historical sort compares raw bits. Restrict to its original fixture
    # domain, including positive zero, so the exact same four-arm task applies.
    for name in COLS:
        if table[name].null_count:
            raise ValueError("Expected the no-NA H2O fixture")
    bounds = pc.min_max(table["id6"]).as_py()
    if len(table) and not 0 <= bounds["min"] <= bounds["max"] < bound:
        raise ValueError(f"Key range {bounds} violates declared cardinality {bound}")
    for chunk in table["v3"].chunks:
        values = chunk.to_numpy(zero_copy_only=True)
        if not np.isfinite(values).all() or np.signbit(values).any():
            raise ValueError("Historical sort requires nonnegative finite input")
    report = {
        "query": "H2O Q8, two largest v3 values per id6", "input_rows": len(table), "input": str(args.input.resolve()),
        "cardinality": bound, "key_bounds": bounds, "input_bytes": table.nbytes, "load_ms": load_ms,
        "input_chunks": {k: table[k].num_chunks for k in COLS}, "input_sha256": sha256(args.input),
        "polars_oracle_sha256": sha256(reference), "harness_sha256": sha256(Path(__file__)),
        "python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
        "pyarrow": pa.__version__, "duckdb": duckdb.__version__, "pyarrow_threads": pa.cpu_count(),
        "seed": args.seed, "cycles": args.cycles, "warmups": {}, "rounds": [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    staging = args.out.with_suffix(".partial")
    def checkpoint():
        staging.write_text(json.dumps(report, indent=2) + "\n")

    with ExitStack() as resources:
        old_ctx, old_info = open_context(baseline, "ma_cpu_sort_positions", resources)
        new_ctx, new_info = open_context(library, TOP, resources)
        if args.baseline_sha256 is None:
            archive = ROOT / "bench/results/h2o-two-key-m1-ultra-2026-11-06/10m/q2-resident.json"
            wanted_digest = json.loads(archive.read_text())["setup"]["direct"]["library_sha256"]
        else:
            wanted_digest = args.baseline_sha256
        if old_info["library_sha256"] != wanted_digest or hasattr(old_ctx.lib, TOP):
            raise ValueError("Baseline is not the requested pre-Q8 native build")
        if old_info["library_sha256"] == new_info["library_sha256"]:
            raise ValueError("Q8 candidate and baseline are identical")
        sort_ms, sort = timed(lambda: old_sort(table, old_ctx, baseline, resources))
        direct_ms, (direct, snapshots) = timed(lambda: direct_top_two(table, new_ctx, bound, resources))
        duck_ms, (sql, threads) = timed(lambda: duck_query(table, 20, resources))
        arrow_ms, arrow = timed(lambda: prepare_peer("pyarrow", table, "q8"))
        report["duckdb_threads"] = threads
        report["setup"] = {
            "sort": {**old_info, "ms": sort_ms, "snapshot_bytes": table.nbytes, "native_memory": memory(old_ctx)},
            "direct": {**new_info, "ms": direct_ms, "snapshot_bytes": snapshots, "native_memory": memory(new_ctx)},
            "duckdb": {"ms": duck_ms}, "pyarrow": {"ms": arrow_ms},
        }
        calls = {"sort": sort, "direct": direct, "duckdb": sql, "pyarrow": arrow}
        contexts = {"sort": old_ctx, "direct": new_ctx}
        for arm in ARMS:
            report["warmups"][arm] = recorded_call(arm, calls[arm], contexts, expected)
            print(f"warm-up {arm}: {report['warmups'][arm]['ms']:.2f} ms", flush=True)
        checkpoint()
        for order in schedule(args.cycles, args.seed):
            samples = {arm: recorded_call(arm, calls[arm], contexts, expected) for arm in order}
            report["rounds"].append({"order": order, "arms": samples})
            print("  ".join(f"{arm} {samples[arm]['ms']:.2f} ms" for arm in order), flush=True)
            checkpoint()
        report["median_ms"] = {arm: statistics.median(r["arms"][arm]["ms"] for r in report["rounds"])
                               for arm in ARMS}
    if args.pandas_repeats:
        report["pandas_input"] = pandas_diagnostic(table, expected, library, args.pandas_repeats)
    checkpoint()
    staging.replace(args.out)
    print(json.dumps(report["median_ms"]), flush=True)


if __name__ == "__main__":
    main()
