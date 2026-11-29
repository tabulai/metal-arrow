"""Find the measured break-even batch size for prepared integer predicate counts.

    PYTHONPATH=python .build/polars-venv/bin/python -B -m bench.polars_poc.prepared_count_where \
        --rows 1M,4M,16M --predicates 1,2,3,4,5,6,7,8,16,32,64 --repeat 15 --out .build/prepared.json
"""
import argparse
import json
import operator
from pathlib import Path
import random
import statistics
import time
from unittest.mock import patch

import polars as pl
import pyarrow as pa
import pyarrow.compute as pc

from bench.polars_poc.predicate import make_frame
from bench.polars_poc.selection import ROOT, digest, provenance, size
import metal_arrow.polars as mp
from metal_arrow._context import get_context


OPERATORS = {
    ">=": (operator.ge, pc.greater_equal), "<": (operator.lt, pc.less),
    ">": (operator.gt, pc.greater), "<=": (operator.le, pc.less_equal),
    "==": (operator.eq, pc.equal), "!=": (operator.ne, pc.not_equal),
}
ROUTES = ("metal_prepared", "polars_series", "polars_select", "metal_one_shot")
FUSED_ROUTES = ("metal_fused", "polars_select", "metal_prepared")
GPU_COUNTS = ("gpu_operations", "gpu_command_buffers", "gpu_dispatches")


def predicates(n):
    # Coprime step gives distinct Int64 thresholds over the entire key range.
    # Every batch size takes a prefix, also identical across separate runs.
    ops = tuple(OPERATORS)
    return [(ops[i % len(ops)], (1_000_000 + i * 618_033) % 2_000_000 - 1_000_000)
            for i in range(n)]


def measure(rows, counts, args):
    frame = make_frame(rows, args.seed + rows)
    if args.hot_key:
        key = pl.col("i64")
        frame = frame.with_columns(pl.when(key % 20 != 0).then(pl.lit(0, dtype=pl.Int64))
                                   .otherwise(key).alias("i64"))
    arrow_key = pa.chunked_array(frame["i64"])
    specs = predicates(max(counts))
    expected = tuple(pc.sum(OPERATORS[op][1](arrow_key, value), min_count=0).as_py() for op, value in specs)
    expressions = [OPERATORS[op][0](pl.col("i64"), value).sum().alias(f"p{i}")
                   for i, (op, value) in enumerate(specs)]
    batches = {n: (specs[:n], expressions[:n]) for n in counts}
    ctx = get_context()
    # Outside timing, confirm repeated calls snapshot only the intended column.
    with (patch.object(ctx, "import_chunked", wraps=ctx.import_chunked) as imports,
          patch.object(ctx, "export_chunked", wraps=ctx.export_chunked) as exports):
        with mp.prepare_count_where(frame, "i64", execution="gpu") as key:
            if args.fused:
                if key.count_where_many(specs) != expected:
                    raise RuntimeError("fused count failed preflight")
            else:
                for (op, value), count in zip(specs[:2], expected):
                    if key.count_where(op, value) != count:
                        raise RuntimeError("prepared count failed preflight")
        if imports.call_count != 1 or not imports.call_args.args[0].equals(arrow_key) or exports.called:
            raise RuntimeError("prepared count must import exactly the key once and export zero columns")

    active_routes = FUSED_ROUTES if args.fused else ROUTES
    samples = {n: {name: [] for name in active_routes} for n in counts}
    rng = random.Random(args.seed + rows)
    for iteration in range(args.warmup + args.repeat):
        order = list(counts)
        rng.shuffle(order)
        for n in order:
            subset, exprs = batches[n]
            routes = list(active_routes)
            rng.shuffle(routes)
            for name in routes:
                prepared_at = None
                before = ctx.counters()
                start = time.perf_counter_ns()
                if name in ("metal_fused", "metal_prepared"):
                    with mp.prepare_count_where(frame, "i64", execution="gpu") as key:
                        prepared_at = time.perf_counter_ns()
                        if name == "metal_fused":
                            result = key.count_where_many(subset)
                        else:
                            result = tuple(key.count_where(op, value) for op, value in subset)
                elif name == "metal_one_shot":
                    result = tuple(mp.count_where(frame, "i64", op, value, execution="gpu") for op, value in subset)
                elif name == "polars_series":
                    series = frame["i64"]
                    result = tuple(OPERATORS[op][0](series, value).sum() for op, value in subset)
                else:
                    result = frame.select(exprs).row(0)
                end = time.perf_counter_ns()
                after = ctx.counters()
                if result != expected[:n]:
                    raise RuntimeError(f"{name} differs from PyArrow for {rows} rows, {n} predicates")
                deltas = {k: after[k] - before[k] for k in (*GPU_COUNTS, "gpu_time_ns", "host_wait_ns")}
                dispatches = {"metal_fused": 1, "metal_prepared": n, "metal_one_shot": n}.get(name, 0)
                if any(deltas[k] != dispatches for k in GPU_COUNTS):
                    raise RuntimeError(f"{name} expected {dispatches} GPU dispatches: {deltas}")
                if iteration >= args.warmup:
                    sample = {"wall_ms": (end - start) / 1e6, **deltas}
                    if prepared_at is not None:
                        sample.update(prepare_ms=(prepared_at - start) / 1e6,
                                      counts_and_close_ms=(end - prepared_at) / 1e6)
                    samples[n][name].append(sample)
    batches = []
    for n in counts:
        routes = samples[n]
        medians = {name: statistics.median(s["wall_ms"] for s in runs) for name, runs in routes.items()}
        subject = "metal_fused" if args.fused else "metal_prepared"
        batches.append({"predicates": n, "median_ms": medians, "samples": routes,
                        "median_prepare_ms": statistics.median(s["prepare_ms"] for s in routes[subject])})
    return {"rows": rows, "key_nulls": arrow_key.null_count, "matching_rows": expected, "batches": batches}


def crossover(batches, baselines, subject="metal_prepared"):
    wins = [b["median_ms"][subject] < min(b["median_ms"][name] for name in baselines) for b in batches]
    first = next((b["predicates"] for b, win in zip(batches, wins) if win), None)
    last_loss = max((i for i, win in enumerate(wins) if not win), default=-1)
    sustained = batches[last_loss + 1]["predicates"] if last_loss + 1 < len(wins) else None
    return f"{first or '—'} / {sustained or '—'}"


def fused_markdown(report):
    env = report["provenance"]
    distribution = ("About 95% of valid keys are zero, with the rest uniform multiples of 20 in "
                    "[-1,000,000, 1,000,000)." if report["hot_key"] else
                    "Valid keys are uniform integers in [-1,000,000, 1,000,000).")
    lines = [f"# Fused integer predicate counts on {env['machine']}", "",
             f"Median end-to-end milliseconds over {report['repeat']} measured batches per route after "
             f"{report['warmup']} warmups. Both Metal routes start with a fresh key import and finish after "
             "the ordered tuple of counts is available and the snapshot is released.", "",
             "| Rows | Predicates | Fused Metal | Import portion | Single Polars query | Separate Metal calls |",
             "|---:|---:|---:|---:|---:|---:|"]
    for group in report["results"]:
        for batch in group["batches"]:
            times = batch["median_ms"]
            lines.append(f"| {group['rows']:,} | {batch['predicates']} | {times['metal_fused']:.3f} "
                         f"| {batch['median_prepare_ms']:.3f} | {times['polars_select']:.3f} "
                         f"| {times['metal_prepared']:.3f} |")
    lines += ["", "The crossover uses unrounded medians. The first number is the first tested win over "
              "the single Polars query. The second is the first size that won at all remaining sampled sizes. "
              "A dash indicates no such size in this run.", "",
              "| Rows | First win / win at every larger tested size |", "|---:|---:|"]
    for group in report["results"]:
        boundary = crossover(group["batches"], ["polars_select"], "metal_fused")
        lines.append(f"| {group['rows']:,} | {boundary} |")
    lines += ["", f"The four-column Polars frame has a single-chunk Int64 key with about 5% nulls. {distribution} "
              "Each batch uses a prefix of the same distinct "
              "thresholds cycling through `>=`, `<`, `>`, `<=`, `==`, and `!=`. Null keys are skipped. "
              "The input, predicate specifications and Polars expressions are prepared outside the timer. "
              "The process, GPU pipeline and allocator are warm. Route and batch-size order are shuffled "
              "each repetition.", "",
              "Polars evaluates all expressions in one `frame.select(exprs).row(0)` call. Metal imports only "
              "the integer key. Fused Metal constructs the native predicate batch inside the timer. Separate "
              "Metal calls share the same fresh snapshot, counting each predicate synchronously. An untimed "
              "preflight verifies exactly one key import and zero exported columns. Each ordered tuple is checked "
              "against PyArrow, and counters verify one GPU dispatch in one command buffer for every fused batch.",
              "", f"Polars {env['polars']} ({env['polars_threads']} threads), PyArrow {env['pyarrow']}, "
              f"Python {env['python']}, macOS {env['macos']}. The companion JSON contains samples, import times, "
              "GPU counters, expected counts, thresholds and library/source hashes.", ""]
    return "\n".join(lines)


def markdown(report):
    if report.get("fused"):
        return fused_markdown(report)
    env = report["provenance"]
    lines = [f"# Prepared integer count break-even on {env['machine']}", "",
             f"Median total milliseconds for a batch of distinct integer predicates, from an eager Polars frame "
             f"to an ordered tuple of Python counts. {report['repeat']} shuffled repetitions per workload "
             f"after {report['warmup']} warmups. Each Metal batch includes a fresh key snapshot and release.", "",
             "| Rows | Predicates | Prepared Metal | Prepare portion | Polars Series loop | Polars one query | One-shot Metal loop |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for group in report["results"]:
        for b in group["batches"]:
            m = b["median_ms"]
            lines.append(f"| {group['rows']:,} | {b['predicates']} | {m['metal_prepared']:.3f} "
                         f"| {b['median_prepare_ms']:.3f} | {m['polars_series']:.3f} "
                         f"| {m['polars_select']:.3f} | {m['metal_one_shot']:.3f} |")
    lines += ["", "Each cell below gives the first tested batch size where prepared Metal had a lower median, "
              "followed by the first size where it won at every remaining tested size. A dash means no such "
              "size was observed. Comparisons use unrounded medians.", "",
              "| Rows | Versus Series loop | Versus one query | Versus both |",
              "|---:|---:|---:|---:|"]
    for group in report["results"]:
        cells = [crossover(group["batches"], routes) for routes in
                 (("polars_series",), ("polars_select",), ("polars_series", "polars_select"))]
        lines.append(f"| {group['rows']:,} | " + " | ".join(cells) + " |")
    lines += ["", "The four-column input has a single-chunk Int64 key with about 5% nulls and uniform integers in "
              "[-1,000,000, 1,000,000). Every route receives the same prefix of a fixed sequence of comparisons "
              "cycling through `>=`, `<`, `>`, `<=`, `==`, and `!=` with a different threshold for each. "
              "The first predicate is `i64 >= 0`. Null keys contribute zero. PyArrow independently verifies each count.", "",
              "Prepared Metal synchronously returns one scalar per predicate. Preflight checks the single key import "
              "and zero column exports. Device counters verify one dispatch and command buffer per predicate for both "
              "Metal routes. The prepare portion is timed inside the same prepared call. The Series loop selects the "
              "key once inside the timer and sums each Boolean comparison. The single Polars query evaluates prebuilt "
              "aliased sum expressions together. All routes build their tuple of scalar results inside the timer.", "",
              f"Polars {env['polars']} with {env['polars_threads']} threads, PyArrow {env['pyarrow']}, "
              f"Python {env['python']}, macOS {env['macos']}. The JSON includes raw samples, GPU counters, "
              "thresholds, expected counts, source and loaded library hashes.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default="1M,4M,16M", help="comma-separated row counts, M = 2^20")
    parser.add_argument("--predicates", default="1,2,4,8,16,32,64", help="comma-separated batch sizes")
    parser.add_argument("--fused", action="store_true", help="compare a fused batch, a single Polars query and separate prepared counts")
    parser.add_argument("--hot-key", action="store_true", help="for the fused benchmark, set about 95%% of valid keys to zero")
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--out", type=Path, help="write JSON and companion Markdown")
    args = parser.parse_args()
    try:
        sizes = [size(n) for n in args.rows.split(",")]
        counts = sorted({int(n) for n in args.predicates.split(",")})
    except ValueError as error:
        parser.error(str(error))
    if counts[0] < 1 or counts[-1] > 2_000_000 or min(args.repeat, args.warmup) < 1 or args.seed < 0:
        parser.error("use 1–2,000,000 predicates, positive repeat and warmup counts, and a nonnegative seed")
    if args.fused and not hasattr(mp.PreparedCountWhere, "count_where_many"):
        parser.error("PreparedCountWhere.count_where_many is not available in this metal_arrow build; "
                     "f578b4e removed it. Run this benchmark from a checkout of 5035ed0 or earlier.")
    if args.fused and counts[-1] > 1024:
        parser.error("fused count supports up to 1024 predicates")
    if args.hot_key and not args.fused:
        parser.error("--hot-key requires --fused")
    if args.out and args.out.suffix != ".json":
        parser.error("--out must end in .json")
    if not get_context().metal:
        parser.error("a Metal-enabled library and GPU are required")
    results = [measure(rows, counts, args) for rows in sizes]
    env = provenance()
    for path in ("bench/polars_poc/prepared_count_where.py", "bench/polars_poc/predicate.py",
                 "include/ma_arrow.h", "include/ma/detail/gpu.hpp", "python/metal_arrow/_context.py",
                 "python/metal_arrow/_ffi.py", "src/column/predicate.cpp", "src/kernels/ma_msl.h",
                 "src/kernels/predicate.metal", "src/runtime/gpu_filter_count.cpp", "src/runtime/metal_compute.cpp"):
        env["source_sha256"][path] = digest(ROOT / path)
    if args.fused:
        for path in ("include/ma/detail/predicate_bins.hpp", "include/ma/detail/options.hpp", "include/ma_policy.h"):
            env["source_sha256"][path] = digest(ROOT / path)
    report = {"repeat": args.repeat, "warmup": args.warmup, "seed": args.seed, "batch_sizes": counts,
              "predicates": predicates(max(counts)), "provenance": env, "results": results}
    if args.fused:
        report["fused"] = True
        report["hot_key"] = args.hot_key
    summary = markdown(report)
    print(summary)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        args.out.with_suffix(".md").write_text(summary)


if __name__ == "__main__":
    main()
