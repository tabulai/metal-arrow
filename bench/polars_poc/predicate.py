"""Benchmark a fresh integer predicate and eager Polars result on each call.

    PYTHONPATH=python .build/polars-venv/bin/python -B -m bench.polars_poc.predicate \
        --rows 16M --density 0.5 --repeat 15 --out .build/predicate.json
"""
import argparse
import json
from pathlib import Path
import random
import statistics
import time

import numpy as np
import polars as pl
import pyarrow as pa

from bench.polars_poc.selection import ROOT, check_equal, digest, provenance, size
import metal_arrow.polars as mp
from metal_arrow._context import get_context


def make_frame(rows, seed):
    rng = np.random.default_rng(seed)

    def nullable(array):
        missing = rng.integers(0, 20, rows, dtype=np.uint8) == 0
        return pa.array(array, mask=missing)

    return pl.from_arrow(pa.table({
        "i64": nullable(rng.integers(-1_000_000, 1_000_000, rows, dtype=np.int64)),
        "f64": nullable(rng.standard_normal(rows)),
        "i32": nullable(rng.integers(-1_000_000, 1_000_000, rows, dtype=np.int32)),
        "u32": nullable(rng.integers(0, 1_000_000, rows, dtype=np.uint32)),
    }), rechunk=False)


def measure(values, threshold, args):
    is_series = isinstance(values, pl.Series)
    if is_series:
        native = lambda: values.filter(values >= threshold)
        mask = lambda: values >= threshold
    else:
        native = lambda: values.filter(pl.col("i64") >= threshold)
        mask = lambda: values["i64"] >= threshold
    calls = {
        "polars": native,
        "mask_then_metal": lambda: mp.filter(values, mask(), execution="gpu"),
        "fused_metal": lambda: mp.filter_where(values, "i64", ">=", threshold, execution="gpu"),
    }
    expected = native()
    output_rows = len(expected)
    for name in ("mask_then_metal", "fused_metal"):
        check_equal(calls[name](), expected)
    del expected

    rng = random.Random(args.seed)
    ctx = get_context()
    samples = {name: [] for name in calls}
    for iteration in range(args.warmup + args.repeat):
        order = list(calls)
        rng.shuffle(order)
        for name in order:
            before = ctx.counters()
            start = time.perf_counter_ns()
            result = calls[name]()
            wall_ns = time.perf_counter_ns() - start
            after = ctx.counters()
            del result
            deltas = {key: after[key] - before[key] for key in (
                "gpu_operations", "gpu_dispatches", "gpu_command_buffers", "gpu_time_ns", "host_wait_ns")}
            if name != "polars" and (deltas["gpu_dispatches"] < 1 or deltas["gpu_operations"] < 1):
                raise RuntimeError(f"{name} failed to dispatch on the GPU")
            if iteration >= args.warmup:
                samples[name].append({"wall_ms": wall_ns / 1e6, **deltas})
    return {"shape": "Series" if is_series else "Four-column DataFrame", "output_rows": output_rows,
            "median_ms": {name: statistics.median(s["wall_ms"] for s in raw) for name, raw in samples.items()},
            "samples": samples}


def markdown(report):
    p = report["provenance"]
    lines = [f"# Fused integer predicate and filter on {p['machine']}", "",
             f"Median end-to-end time for {report['rows']:,} rows, with {report['repeat']} timed calls "
             f"per route after {report['warmup']} warmups. The predicate is `i64 >= {report['threshold']}`. "
             "Null predicate values drop the row. Each input column has about 5% independently placed nulls.", "",
             "| Input | Rows kept | Polars (ms) | Polars mask + Metal (ms) | Fused Metal (ms) |",
             "|---|---:|---:|---:|---:|"]
    for row in report["results"]:
        t = row["median_ms"]
        lines.append(f"| {row['shape']} | {row['output_rows']:,} | {t['polars']:.2f} | "
                     f"{t['mask_then_metal']:.2f} | {t['fused_metal']:.2f} |")
    lines += ["", "Each route recomputes the comparison from the same prebuilt input and returns a "
              "materialized Polars result. Native Polars uses a Series comparison or a DataFrame expression. "
              "The mask route builds the mask in Polars and imports it into the existing Metal filter. "
              "The fused route evaluates the comparison inside the Metal filter. Timings include input "
              "snapshots and result conversion. Result destruction happens after the timer stops.", "",
              "All routes run in one warmed process, in shuffled order per repetition and shape. "
              "Both Metal results are checked against native Polars, including row order, names, "
              "types and null positions. GPU dispatch is checked on each Metal call.", "",
              f"Polars {p['polars']}, {p['polars_threads']} Polars threads, PyArrow {p['pyarrow']}, "
              f"Python {p['python']}, macOS {p['macos']}. The companion JSON records each wall time "
              "and GPU counter delta, the seed, and source and library hashes.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=size, default=1 << 24, help="integer or binary M suffix")
    parser.add_argument("--density", type=float, default=0.5,
                        help="target fraction of non-null keys matching the comparison")
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--out", type=Path, help="write JSON and a companion .md file")
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 1 or args.seed < 0 or not 0 <= args.density <= 1:
        parser.error("repeat and warmup must be positive, seed nonnegative, and density between 0 and 1")
    if args.out and args.out.suffix != ".json":
        parser.error("--out must end in .json")
    if not get_context().metal:
        parser.error("this benchmark needs a Metal-enabled library and GPU")
    threshold = 1_000_000 - round(2_000_000 * args.density)
    frame = make_frame(args.rows, args.seed)
    results = [measure(values, threshold, args) for values in (frame["i64"], frame)]
    environment = provenance()
    for path in ("bench/polars_poc/predicate.py", "include/ma_arrow.h", "include/ma_policy.h",
                 "include/ma/detail/gpu.hpp", "include/ma/detail/options.hpp",
                 "python/metal_arrow/_ffi.py", "src/column/predicate.cpp", "src/column/selection.cpp",
                 "src/column/selection_internal.hpp", "src/kernels/ma_msl.h",
                 "src/kernels/predicate.metal", "src/runtime/metal_compute.cpp"):
        environment["source_sha256"][path] = digest(ROOT / path)
    report = {"rows": args.rows, "density": args.density, "threshold": threshold,
              "seed": args.seed, "warmup": args.warmup, "repeat": args.repeat,
              "null_counts": frame.null_count().row(0, named=True),
              "results": results, "provenance": environment}
    summary = markdown(report)
    print(summary)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        args.out.with_suffix(".md").write_text(summary)


if __name__ == "__main__":
    main()
