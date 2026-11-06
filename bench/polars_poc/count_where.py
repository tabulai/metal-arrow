"""Compare end-to-end counts of an integer predicate on an eager Polars frame.

    PYTHONPATH=python .build/polars-venv/bin/python -B -m bench.polars_poc.count_where \
        --rows 1M,4M,16M --density 0.5 --repeat 15 --out .build/count-where.json
"""
import argparse
import json
from pathlib import Path
import random
import statistics
import time
from unittest.mock import patch

import polars as pl
import pyarrow as pa
import pyarrow.compute as pc

import metal_arrow.polars as mp
from metal_arrow._context import get_context
from bench.polars_poc.predicate import make_frame
from bench.polars_poc.selection import ROOT, digest, provenance, size


def measure(rows, threshold, args):
    frame = make_frame(rows, args.seed + rows)
    key = "i64"
    arrow_key = pa.chunked_array(frame[key])
    matches = pc.greater_equal(arrow_key, pa.scalar(threshold, type=pa.int64()))
    expected = pc.sum(matches, min_count=0).as_py()
    del matches

    # Expressions can be reused. Their evaluation, including the creation of
    # any Series mask, must happen afresh inside every measured call.
    predicate = pl.col(key) >= threshold
    aggregate = predicate.sum()
    calls = {
        "polars_expr_sum": lambda: frame.select(aggregate).item(),
        "polars_series_sum": lambda: (frame[key] >= threshold).sum(),
        "polars_filter_height": lambda: frame.filter(predicate).height,
        "metal_filter_where_height": lambda: mp.filter_where(frame, key, ">=", threshold, execution="gpu").height,
        "polars_mask_metal_count": lambda: mp.filter_count(frame, frame[key] >= threshold, execution="gpu"),
        "cpu_count_where": lambda: mp.count_where(frame, key, ">=", threshold, execution="cpu"),
        "metal_count_where": lambda: mp.count_where(frame, key, ">=", threshold, execution="gpu"),
    }
    ctx = get_context()
    with (patch.object(ctx, "import_chunked", wraps=ctx.import_chunked) as imports,
          patch.object(ctx, "export_chunked", wraps=ctx.export_chunked) as exports):
        count = calls["metal_count_where"]()
        if count != expected or imports.call_count != 1 or not imports.call_args.args[0].equals(arrow_key) or exports.called:
            raise RuntimeError("count_where preflight expected only the integer key import and a correct scalar")

    samples = {name: [] for name in calls}
    gpu_routes = {"metal_filter_where_height", "polars_mask_metal_count", "metal_count_where"}
    rng = random.Random(args.seed + rows)
    for iteration in range(args.warmup + args.repeat):
        order = list(calls)
        rng.shuffle(order)
        for name in order:
            before = ctx.counters()
            start = time.perf_counter_ns()
            count = calls[name]()
            elapsed = time.perf_counter_ns() - start
            after = ctx.counters()
            if count != expected:
                raise RuntimeError(f"{name} returned {count}, expected {expected}")
            delta = {k: after[k] - before[k] for k in
                     ("gpu_operations", "gpu_command_buffers", "gpu_dispatches", "gpu_time_ns", "host_wait_ns")}
            if bool(delta["gpu_dispatches"]) != (name in gpu_routes):
                raise RuntimeError(f"unexpected GPU execution for {name}: {delta}")
            if name == "metal_count_where" and any(delta[k] != 1 for k in
                                                   ("gpu_operations", "gpu_command_buffers", "gpu_dispatches")):
                raise RuntimeError(f"count_where expected one GPU dispatch in one command buffer: {delta}")
            if iteration >= args.warmup:
                samples[name].append({"wall_ms": elapsed / 1e6, **delta})
    return {"rows": rows, "key_nulls": arrow_key.null_count, "matching_rows": expected, "samples": samples,
            "median_ms": {k: statistics.median(s["wall_ms"] for s in v) for k, v in samples.items()}}


def markdown(report):
    p = report["provenance"]
    labels = {"polars_expr_sum": "Polars expression sum", "polars_series_sum": "Polars Series sum",
              "polars_filter_height": "Polars filter + height", "metal_filter_where_height": "Metal filter_where + height",
              "polars_mask_metal_count": "Polars mask + Metal count", "cpu_count_where": "CPU count_where",
              "metal_count_where": "Metal count_where"}
    lines = [f"# Direct integer predicate counts on {p['machine']}", "",
             f"Median end-to-end time in milliseconds over {report['repeat']} calls per route after "
             f"{report['warmup']} warmups. The predicate is `i64 >= {report['threshold']}` on a four-column "
             f"single-chunk numeric DataFrame, targeting {report['density']:.1%} of non-null Int64 keys. "
             "Each column has about 5% independently placed nulls. Null keys contribute zero.", "",
             "| Input rows | Matches | " + " | ".join(labels.values()) + " |",
             "|" + "---:|" * (2 + len(labels))]
    for row in report["results"]:
        values = " | ".join(f"{row['median_ms'][k]:.3f}" for k in labels)
        lines.append(f"| {row['rows']:,} | {row['matching_rows']:,} | {values} |")
    lines += ["", "Each call starts with the same prebuilt frame, evaluates the predicate and returns a Python "
              "integer. Polars expression sum runs `frame.select((pl.col('i64') >= t).sum()).item()` using a "
              "prebuilt expression. Series sum computes `(frame['i64'] >= t).sum()` on each call. "
              "Both filter-and-height routes include creating and releasing the filtered frame. "
              "The Polars mask + Metal count route computes its Boolean mask inside the timer.", "",
              "The direct adapter routes snapshot only the key. Timings include the native call, GPU completion "
              "and scalar readback where applicable. An untimed preflight checks the direct GPU route imports "
              "only the key and exports zero chunked results. Every count is checked against PyArrow compute. "
              "Each repetition shuffles routes within one warmed process. GPU counters are checked outside "
              "the timer, including one dispatch in one command buffer for each direct Metal count.", "",
              f"Polars {p['polars']} with {p['polars_threads']} threads, PyArrow {p['pyarrow']}, "
              f"Python {p['python']}, macOS {p['macos']}. The JSON includes raw samples, GPU-counter "
              "deltas, workload settings, source hashes and the loaded library hash.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default="1M,4M,16M", help="comma-separated sizes, M = 2^20")
    parser.add_argument("--density", type=float, default=0.5, help="target fraction of non-null keys selected")
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--out", type=Path, help="write JSON and companion Markdown")
    args = parser.parse_args()
    try:
        sizes = [size(n) for n in args.rows.split(",")]
    except ValueError as error:
        parser.error(str(error))
    if not 0 <= args.density <= 1 or min(args.repeat, args.warmup) < 1 or args.seed < 0:
        parser.error("density must be in [0, 1], repeat/warmup positive and seed nonnegative")
    if args.out and args.out.suffix != ".json":
        parser.error("--out must end in .json")
    if not get_context().metal:
        parser.error("a Metal-enabled library and GPU are required")
    threshold = 1_000_000 - round(2_000_000 * args.density)
    results = [measure(n, threshold, args) for n in sizes]
    env = provenance()
    for path in ("bench/polars_poc/count_where.py", "bench/polars_poc/predicate.py",
                 "include/ma_arrow.h", "include/ma_policy.h", "include/ma/detail/options.hpp", "include/ma/detail/gpu.hpp",
                 "python/metal_arrow/_context.py", "python/metal_arrow/_ffi.py", "src/column/predicate.cpp",
                 "src/column/selection.cpp", "src/column/selection_internal.hpp", "src/kernels/ma_msl.h",
                 "src/kernels/predicate.metal", "src/runtime/gpu_filter_count.cpp", "src/runtime/metal_compute.cpp"):
        env["source_sha256"][path] = digest(ROOT / path)
    report = {"threshold": threshold, "density": args.density, "seed": args.seed, "repeat": args.repeat,
              "warmup": args.warmup, "provenance": env, "results": results}
    summary = markdown(report)
    print(summary)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        args.out.with_suffix(".md").write_text(summary)


if __name__ == "__main__":
    main()
