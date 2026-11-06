"""End-to-end row counts for the same prebuilt Polars frame and nullable mask.

    PYTHONPATH=python .build/polars-venv/bin/python -B -m bench.polars_poc.filter_count \
        --rows 1M,4M,16M --density 0.5 --repeat 15 --out .build/filter-count.json
"""
import argparse
import json
from pathlib import Path
import random
import statistics
import time
from unittest.mock import patch

import numpy as np
import polars as pl
import pyarrow as pa

import metal_arrow.polars as mp
from metal_arrow._context import get_context
from bench.polars_poc.predicate import make_frame
from bench.polars_poc.selection import ROOT, digest, provenance, size


def measure(rows, args):
    frame = make_frame(rows, args.seed + rows)
    rng = np.random.default_rng(args.seed + rows + 1)
    selected = rng.random(rows, dtype=np.float32) < args.density
    missing = rng.integers(0, 50, rows, dtype=np.uint8) == 0
    packed = pa.array(selected, mask=missing)
    shared_mask = pl.from_arrow(packed)
    expected = int(np.count_nonzero(selected & ~missing))
    del selected, missing

    calls = {
        "polars_filter_height": lambda mask: frame.filter(mask).height,
        "polars_mask_sum": lambda mask: mask.sum(),
        "metal_filter_height": lambda mask: mp.filter(frame, mask, execution="gpu").height,
        "cpu_filter_count": lambda mask: mp.filter_count(frame, mask, execution="cpu"),
        "metal_filter_count": lambda mask: mp.filter_count(frame, mask, execution="gpu"),
    }
    ctx = get_context()
    # Inspect the Python/native boundary separately, outside the timed calls.
    with (patch.object(ctx, "import_chunked", wraps=ctx.import_chunked) as imports,
          patch.object(ctx, "export_chunked", wraps=ctx.export_chunked) as exports):
        if calls["metal_filter_count"](shared_mask) != expected:
            raise RuntimeError("incorrect count in the GPU preflight")
        if (imports.call_count != 1 or imports.call_args.args[0].type != pa.bool_()
                or exports.call_count != 0):
            raise RuntimeError("GPU filter_count must import only the mask and return a scalar")

    samples = {name: [] for name in calls}
    order_rng = random.Random(args.seed + rows)
    for iteration in range(args.warmup + args.repeat):
        order = list(calls)
        order_rng.shuffle(order)
        for name in order:
            mask = pl.from_arrow(packed) if args.fresh_mask else shared_mask
            before = ctx.counters()
            start = time.perf_counter_ns()
            count = calls[name](mask)
            elapsed = time.perf_counter_ns() - start
            after = ctx.counters()
            if count != expected:
                raise RuntimeError(f"{name} returned {count}, expected {expected}")
            delta = {key: after[key] - before[key] for key in
                     ("gpu_operations", "gpu_command_buffers", "gpu_dispatches", "gpu_time_ns", "host_wait_ns")}
            if bool(delta["gpu_dispatches"]) != name.startswith("metal_"):
                raise RuntimeError(f"unexpected GPU dispatch count for {name}: {delta}")
            if name == "metal_filter_count" and (delta["gpu_command_buffers"] != 1 or delta["gpu_operations"] != 1):
                raise RuntimeError(f"fused filter_count did not complete in one GPU operation and command buffer: {delta}")
            if iteration >= args.warmup:
                samples[name].append({"wall_ms": elapsed / 1e6, **delta})
    medians = {name: statistics.median(s["wall_ms"] for s in raw) for name, raw in samples.items()}
    return {"rows": rows, "selected_rows": expected, "mask_nulls": packed.null_count,
            "median_ms": medians, "samples": samples}


def markdown(report):
    p = report["provenance"]
    mask_setup = ("Each call receives a fresh Polars Series wrapping the same packed Arrow buffers. "
                  "Series creation is outside the timer." if report["fresh_mask"] else
                  "All warmups and timed calls reuse the same Polars mask Series, including any cached metadata.")
    lines = [f"# Filter and count on {p['machine']}", "",
             f"Median end-to-end wall time in milliseconds for {report['repeat']} calls per route after "
             f"{report['warmup']} warmups. The prebuilt Boolean mask has about 2% nulls and selects "
             f"about {report['density']:.0%} of non-null rows. Each of the four numeric payload columns "
             "has about 5% independently placed nulls.", "", mask_setup, "",
             "| Input rows | Rows kept | Polars filter + height | Polars mask.sum() | Metal filter + height | "
             "Adapter CPU count | Fused Metal count |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["results"]:
        t = row["median_ms"]
        lines.append(f"| {row['rows']:,} | {row['selected_rows']:,} | {t['polars_filter_height']:.3f} | "
                     f"{t['polars_mask_sum']:.3f} | {t['metal_filter_height']:.3f} | "
                     f"{t['cpu_filter_count']:.3f} | {t['metal_filter_count']:.3f} |")
    lines += ["", "Every route returns a scalar count from the same single-chunk mask. The two filter-and-height "
              "routes build a four-column DataFrame, read its height and release the temporary inside the timed "
              "call. Polars Boolean sum and the adapter count routes read only the mask. Adapter timings include "
              "fresh snapshots of each requested input. GPU timings extend through completion and scalar readback.",
              "", "Input generation and validation are outside the timer. Routes run in shuffled order within "
              "each repetition in one warmed process. Every scalar is checked against the generated mask, and "
              "GPU dispatch is checked on every call. A separate preflight checks that the fused adapter imports "
              "just the Boolean mask and exports zero chunked results.", "",
              f"Polars {p['polars']} with {p['polars_threads']} threads, PyArrow {p['pyarrow']}, "
              f"Python {p['python']}, macOS {p['macos']}. Raw timings, GPU counters, the random seed, "
              "source hashes and the loaded library hash accompany this report in JSON.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default="1M,4M,16M", help="comma-separated sizes, M = 2^20")
    parser.add_argument("--density", type=float, default=0.5, help="fraction true among non-null mask rows")
    parser.add_argument("--fresh-mask", action="store_true",
                        help="wrap the same Arrow buffers in a new Polars mask Series before each call")
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--out", type=Path, help="write JSON and a companion Markdown file")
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
        parser.error("a Metal-enabled library and physical GPU are required")
    results = [measure(n, args) for n in sizes]
    environment = provenance()
    for path in ("bench/polars_poc/filter_count.py", "bench/polars_poc/predicate.py",
                 "include/ma_arrow.h", "include/ma/detail/gpu.hpp", "python/metal_arrow/_context.py",
                 "python/metal_arrow/_ffi.py", "src/column/selection.cpp", "src/kernels/ma_msl.h",
                 "src/runtime/gpu_filter_count.cpp", "src/runtime/metal_compute.cpp"):
        environment["source_sha256"][path] = digest(ROOT / path)
    report = {"results": results, "provenance": environment, "seed": args.seed,
              "density": args.density, "fresh_mask": args.fresh_mask, "repeat": args.repeat, "warmup": args.warmup}
    summary = markdown(report)
    print(summary)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        args.out.with_suffix(".md").write_text(summary)


if __name__ == "__main__":
    main()
