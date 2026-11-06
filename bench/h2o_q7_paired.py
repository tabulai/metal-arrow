"""Replay H2O Q7 on the historical Metal sort, fused Metal, DuckDB and PyArrow.

Every query materializes the string group labels and max(v1) - min(v2).
One cycle is a four-round Williams design. Times exclude input preparation and
full exact checks against an independent Polars oracle. DuckDB materializes a
temporary table inside the timer; Arrow export is timed separately.
"""
import argparse
from contextlib import ExitStack
import gc
import json
import os
from pathlib import Path
import platform
from statistics import median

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
from bench.h2o_q8_paired import ARMS, contiguous, schedule
from bench.h2o_run import canonical, timed

COLS = ("id3", "v1", "v2")
DIFF = "range_v1_v2"
FUSED = "ma_chunked_group_max_minus_min_i32"
# Direct library from the archived Q8 run, before the fused Q7 operator.
BASELINE_SHA256 = "96f9c238628339f2debaa5d3def97e4b29e65c8c454dc1b8afbbe42b9166f09c"


def native_columns(table):
    encoded = contiguous(table["id3"]).dictionary_encode()
    if encoded.indices.type != pa.int32() or not 1 <= len(encoded.dictionary) <= 1 << 20:
        raise ValueError("Expected a bounded int32 dictionary for H2O id3")
    return encoded.dictionary, [encoded.indices, contiguous(table["v1"]), contiguous(table["v2"])]


def old_sort(table, ctx, library, resources):
    os.environ["MA_S1_LIBRARY"] = str(library)
    from bench import h2o_metal as old

    labels, inputs = native_columns(table)

    class Q7Sort(old.MetalGroupby):
        def __init__(self):
            self.native, self.ctx, self.lib, self.mode = ctx, ctx.handle, old.load(), old.abi.GPU
            if loaded_library(self.lib.ma_cpu_sort_pairs) != library:
                raise RuntimeError("Historical raw-buffer sort came from another image")
            self.dictionaries = {"id3": labels}
            self.columns = {}
            resources.callback(self.columns.clear)
            for name, column in zip(COLS, inputs, strict=True):
                self.columns[name] = self.upload(column.to_numpy(zero_copy_only=True))

    operation = Q7Sort()
    return lambda: operation.run("q7"), native_info(labels, inputs)


def native_info(labels, inputs):
    return {"cardinality": len(labels), "dictionary_bytes": labels.nbytes,
            "snapshot_bytes": sum(col.nbytes for col in inputs), "chunks_per_native_input": 1}


def fused(table, ctx, resources):
    labels, inputs = native_columns(table)
    handles, copied = [], 0
    for col in inputs:
        handle, size = ctx.import_chunked(pa.chunked_array([col]))
        resources.callback(ctx.release, "chunked", handle)
        handles.append(handle)
        copied += size
    field = pa.field("id3", pa.dictionary(pa.int32(), labels.type))
    info = native_info(labels, inputs)
    if copied != info["snapshot_bytes"]:
        raise ValueError("Unexpected native snapshot size for the no-NA fixture")
    return lambda: relational._group_max_minus_min(ctx, *handles, len(labels), f.GPU, field, DIFF, labels), info


def duck_query(table, resources):
    con = duckdb.connect(":memory:", config={"threads": "20"})
    resources.callback(con.close)
    threads = con.sql("SELECT current_setting('threads')").fetchall()[0][0]
    if threads != 20:
        raise ValueError("Expected a 20-thread DuckDB connection")
    con.register("source", table)
    con.execute("CREATE TABLE x AS SELECT id3, v1, v2 FROM source")
    con.unregister("source")
    sql = ("CREATE OR REPLACE TEMP TABLE answer AS SELECT id3, "
           "max(v1) - min(v2) AS range_v1_v2 FROM x GROUP BY id3")

    def run():
        con.execute(sql)
        return con.table("answer")

    return run, {"sql": sql, "threads": threads, "key_type": "VARCHAR"}


def verify_output(answer, expected, arm):
    if answer.column_names != ["id3", DIFF] or answer[DIFF].type not in (pa.int32(), pa.int64()):
        raise AssertionError(f"Unexpected Q7 output schema from {arm}: {answer.schema}")
    key_type = answer["id3"].type
    labeled = pa.types.is_dictionary(key_type)
    if (arm != "duckdb") != labeled or not pa.types.is_string(key_type.value_type if labeled else key_type):
        raise AssertionError(f"Expected materialized string labels from {arm}, found {key_type}")
    if arm in ("direct", "pandas_input") and answer[DIFF].type != pa.int64():
        raise AssertionError("Fused Q7 must return an int64 difference")
    if not canonical(answer, "q7").equals(expected):
        raise AssertionError(f"Q7 output differs from the complete Polars reference for {arm}")
    return {"matches": "polars", "rows": len(answer), "logical_output_bytes": answer.nbytes,
            "key_type": str(key_type), "difference_type": str(answer[DIFF].type)}


def measured(arm, call, expected, ctx=None):
    gc.collect()
    before = ctx.counters() if ctx else {}
    elapsed, answer = timed(call)
    row = {"ms": elapsed}
    if ctx:
        delta = {k: v - before[k] for k, v in ctx.counters().items()}
        if delta["gpu_dispatches"] < 1 or delta["gpu_operations"] < 1:
            raise AssertionError(f"No GPU execution in {arm}")
        if arm in ("direct", "pandas_input") and delta["gpu_operations"] != 1:
            raise AssertionError(f"Expected a single fused native operation: {delta}")
        row.update(counters=delta, native_memory_with_result=memory(ctx))
    if arm == "duckdb":
        row["arrow_export_ms"], answer = timed(answer.to_arrow_table)
    elif arm == "pandas_input":
        answer = pa.Table.from_pandas(answer, preserve_index=False)
    row["validation"] = verify_output(answer, expected, arm)
    return row


def pandas_diagnostic(table, expected, library, repeats):
    import pandas as pd
    setup_ms, frame = timed(lambda: table.to_pandas(categories=["id3"]))
    ctx_ms, ctx = timed(ma.get_context)
    if not ctx.metal or loaded_library(getattr(ctx.lib, FUSED)) != library:
        raise ValueError("Public Q7 must use the candidate GPU library")
    data = {"pandas": pd.__version__, "frame_setup_ms": setup_ms, "context_setup_ms": ctx_ms,
            "input_dtypes": {name: str(dtype) for name, dtype in frame.dtypes.items()}, "samples": []}

    def run():
        return ma.group_max_minus_min(frame, "id3", "v1", "v2", result_name=DIFF, execution="gpu").to_pandas()

    for i in range(repeats + 1):
        before = dict(_residency.stats)
        row = measured("pandas_input", run, expected, ctx)
        row["residency"] = {k: v - before[k] for k, v in _residency.stats.items()}
        if i == 0:
            data["warmup"] = row
        else:
            data["samples"].append(row)
    data["median_ms"] = median(s["ms"] for s in data["samples"])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True, help="Directory holding canonical Q7 Polars outputs")
    parser.add_argument("--baseline-library", type=Path, required=True)
    parser.add_argument("--baseline-sha256", default=BASELINE_SHA256, help="Override only for a verified pre-Q7 rebuild")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cycles", type=int, default=2, help="Four balanced rounds per cycle")
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--pandas-repeats", type=int, default=0)
    args = parser.parse_args()
    if args.cycles < 1 or args.pandas_repeats < 0:
        parser.error("Cycles must be positive and pandas repeats nonnegative")
    library = args.library.resolve(strict=True)
    baseline = args.baseline_library.resolve(strict=True)
    os.environ["MA_LIBRARY"] = str(library)
    pa.set_cpu_count(20)
    path = args.input.resolve(strict=True)
    reference = args.scratch / f"{path.stem}-q7-polars.feather"
    expected = feather.read_table(reference, memory_map=True)
    load_ms, table = timed(lambda: feather.read_table(path, columns=list(COLS), memory_map=True))
    if table.schema.types != [pa.string(), pa.int32(), pa.int32()] or any(c.null_count for c in table.columns):
        raise ValueError("Expected the original no-NA H2O string id3, int32 v1/v2 fixture")
    bounds = {name: pc.min_max(table[name]).as_py() for name in ("v1", "v2")}
    if any(b["min"] is None or b["min"] < 0 for b in bounds.values()):
        raise ValueError("The historical composition requires nonnegative int32 measures")
    report = {"query": "H2O Q7: max(v1) - min(v2) by id3", "input": str(path), "input_rows": len(table),
              "input_bytes": table.nbytes, "input_sha256": sha256(path), "load_ms": load_ms, "value_bounds": bounds,
              "input_chunks": {k: table[k].num_chunks for k in COLS}, "polars_oracle_sha256": sha256(reference),
              "harness_sha256": sha256(Path(__file__)), "python": platform.python_version(), "platform": platform.platform(),
              "numpy": np.__version__, "duckdb": duckdb.__version__, "pyarrow": pa.__version__, "pyarrow_threads": pa.cpu_count(),
              "seed": args.seed, "cycles": args.cycles, "warmups": {}, "setup": {}, "rounds": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    staging = args.out.with_suffix(".partial")

    def checkpoint():
        staging.write_text(json.dumps(report, indent=2) + "\n")

    with ExitStack() as stack:
        old, old_info = open_context(baseline, "ma_cpu_sort_pairs", stack)
        new, new_info = open_context(library, FUSED, stack)
        if old_info["library_sha256"] != args.baseline_sha256 or hasattr(old.lib, FUSED):
            raise ValueError("Wrong baseline: expected the pinned pre-Q7 library")
        calls, contexts = {}, {"sort": old, "direct": new}
        for arm, setup, info in (
            ("sort", lambda: old_sort(table, old, baseline, stack), old_info),
            ("direct", lambda: fused(table, new, stack), new_info),
            ("duckdb", lambda: duck_query(table, stack), {}),
        ):
            ms, (calls[arm], details) = timed(setup)
            report["setup"][arm] = {**info, **details, "ms": ms}
            if arm in contexts:
                report["setup"][arm]["native_memory"] = memory(contexts[arm])
        ms, calls["pyarrow"] = timed(lambda: prepare_peer("pyarrow", table, "q7"))
        report["setup"]["pyarrow"] = {"ms": ms, "key_type": "dictionary<int32,string>"}
        report["duckdb_threads"] = report["setup"]["duckdb"]["threads"]
        if report["setup"]["sort"]["cardinality"] != report["setup"]["direct"]["cardinality"]:
            raise AssertionError("Native arms encoded different group counts")
        for arm in ARMS:
            report["warmups"][arm] = measured(arm, calls[arm], expected, contexts.get(arm))
            print(f"warm-up {arm}: {report['warmups'][arm]['ms']:.2f} ms", flush=True)
        checkpoint()
        for order in schedule(args.cycles, args.seed):
            samples = {a: measured(a, calls[a], expected, contexts.get(a)) for a in order}
            report["rounds"].append({"order": order, "arms": samples})
            print("  ".join(f"{a} {samples[a]['ms']:.2f} ms" for a in order), flush=True)
            checkpoint()
        report["median_ms"] = {a: median(r["arms"][a]["ms"] for r in report["rounds"]) for a in ARMS}
    if args.pandas_repeats:
        report["pandas_input"] = pandas_diagnostic(table, expected, library, args.pandas_repeats)
    checkpoint()
    staging.replace(args.out)
    print(json.dumps(report["median_ms"]), flush=True)


if __name__ == "__main__":
    main()
